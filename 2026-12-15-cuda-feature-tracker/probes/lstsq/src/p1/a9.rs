//! A9: rcond / rank contracts.
//!
//! Pure helper checks for the clamp, strict descending prefix, invalid `S`
//! and rank-only diagnostics, plus hardware graded-diagonal cells at
//! `m = 8, n = 5` covering default and explicit `rcond` values, all dtypes and
//! both storage orders.

use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::*;

use super::dtypes::{C32Dtype, C64Dtype, F32Dtype, F64Dtype, ProbeDtype};
use super::mirror::{default_rcond, effective_rcond, host_flat, rank_from_host_s, rank_prefix_from_s};
use super::*;

/* #region diagonal fixture */

/// A = P diag(s, 0) Q^H with P (m x m) and Q (n x n) complex Hadamard
/// factors; `scales` gives the n singular values (n <= m).
fn graded_a(m: usize, n: usize, scales: &[f64], complex: bool) -> Vec<C> {
    assert!(n <= m && scales.len() == n);
    let r = n;
    let ph = |i: usize, j: usize, salt: usize| {
        if complex {
            phase(i, j, salt)
        } else {
            (1.0, 0.0)
        }
    };
    let p = |i: usize, kk: usize| cscale(ph(i, kk, 1), hadamard(i, kk, m));
    let q = |j: usize, kk: usize| cscale(ph(j, kk, 2), hadamard(j, kk, n));
    let mut a = vec![(0.0, 0.0); m * n];
    for i in 0..m {
        for j in 0..n {
            let mut v = (0.0, 0.0);
            for kk in 0..r {
                v = cadd(v, cscale(cmul(p(i, kk), cconj(q(j, kk))), scales[kk]));
            }
            a[i * n + j] = v;
        }
    }
    a
}

fn graded_b(m: usize, k: usize, complex: bool) -> Vec<C> {
    (0..m * k)
        .map(|idx| {
            let re = 0.25 + ((idx * 3 + 1) % 7) as f64 / 5.0;
            let im = if complex { ((idx * 5 + 2) % 6) as f64 / 7.0 - 0.4 } else { 0.0 };
            (re, im)
        })
        .collect()
}

struct GridCell {
    expected_rank: usize,
    rank: usize,
    s: Vec<f64>,
    s_ok: bool,
    x_finite: bool,
    res_ok: bool,
    shapes_ok: bool,
}

fn expected_rank(scales: &[f64], rcond: f64, eps: f64) -> usize {
    let rc = if rcond <= 0.0 || rcond >= 1.0 { eps } else { rcond };
    let cutoff = rc * scales[0];
    scales.iter().take_while(|&&s| s > cutoff).count()
}

fn expected_default_rank(scales: &[f64], m: usize, n: usize, eps: f64) -> usize {
    let rc = eps * m.max(n) as f64;
    let cutoff = rc * scales[0];
    scales.iter().take_while(|&&s| s > cutoff).count()
}

/// Run one tall graded-diagonal cell; returns the observed fields.
fn run_graded_cell<D: ProbeDtype>(
    dev: &DeviceCuda,
    order: FlagOrder,
    a_data: &[C],
    b_data: &[C],
    m: usize,
    n: usize,
    k: usize,
    is_vec: bool,
    rcond: Option<f64>,
    want_rank: usize,
) -> std::result::Result<GridCell, Box<dyn std::error::Error>> {
    let b_shape = if is_vec { vec![m] } else { vec![m, k] };
    let plan = lstsq_plan(&[m, n], &b_shape, order, "lstsq")?;
    let mut a = upload_2d::<D>(a_data, m, n, order, dev).into_dim::<IxD>();
    let mut b = if is_vec {
        upload_vec::<D>(b_data, dev).into_dim::<IxD>()
    } else {
        upload_2d::<D>(b_data, m, k, order, dev).into_dim::<IxD>()
    };
    let rcond_r = rcond.map(|r| <D::R as num::NumCast>::from(r).unwrap());
    let out = D::mirror(TensorReference::from(a.view_mut()), TensorReference::from(b.view()), rcond_r)?;
    let shapes_ok = out.x.shape() == plan.x_shape(order).as_slice()
        && out.s.shape() == plan.s_shape(order).as_slice()
        && out.rank.shape() == plan.rank_shape().as_slice()
        && out.residuals.shape() == plan.residual_shape(order).as_slice();
    let ranks = host_rank(&out.rank);
    let rank = if is_vec { ranks[0] } else { ranks[0] };
    let s: Vec<f64> = host_flat(&out.s).iter().map(|v| D::real_r(*v)).collect();
    let s_ok = s.len() == n && s.iter().all(|v| v.is_finite()) && s.windows(2).all(|w| w[0] >= w[1]);
    let x: Vec<C> = host_flat(&out.x).iter().map(|v| D::parts_t(*v)).collect();
    let x_finite = x.iter().all(|v| v.0.is_finite() && v.1.is_finite());
    let res: Vec<f64> = host_flat(&out.residuals).iter().map(|v| D::real_r(*v)).collect();
    let res_ok = if want_rank == n {
        if m > n {
            let want = if is_vec { 1 } else { k };
            res.len() == want && res.iter().all(|v| v.is_finite() && *v >= 0.0)
        } else {
            res.is_empty()
        }
    } else if m > n {
        let want = if is_vec { 1 } else { k };
        res.len() == want && res.iter().all(|v| v.is_nan())
    } else {
        res.is_empty()
    };
    Ok(GridCell {
        expected_rank: want_rank,
        rank,
        s,
        s_ok,
        x_finite,
        res_ok,
        shapes_ok,
    })
}

fn fmt_cells(scales: &[f64], rconds: &[f64], cells: &[GridCell]) -> (bool, String) {
    let mut ok = true;
    let mut parts = Vec::new();
    for (r, c) in rconds.iter().zip(cells) {
        let good = c.shapes_ok && c.s_ok && c.x_finite && c.res_ok && c.rank == c.expected_rank;
        ok &= good;
        parts.push(format!("{r:e}->{}/{}", c.rank, c.expected_rank));
    }
    let _ = scales;
    (ok, parts.join(" "))
}

/* #endregion */

/* #region pure helpers */

fn helper_lines(rep: &mut Report) {
    // effective_rcond clamp
    let eps64 = f64::EPSILON;
    let cases64 = [
        ("0", 0.0, eps64),
        ("-0.0", -0.0, eps64),
        ("-1", -1.0, eps64),
        ("1", 1.0, eps64),
        ("2", 2.0, eps64),
        ("+inf", f64::INFINITY, eps64),
        ("-inf", f64::NEG_INFINITY, eps64),
        ("1e-3", 1e-3, 1e-3),
        ("eps", eps64, eps64),
    ];
    let mut ok = true;
    let mut parts = Vec::new();
    for (name, r, want) in cases64 {
        let got = effective_rcond::<f64>(r);
        let good = got == want;
        ok &= good;
        parts.push(format!("{name}:{got:e}{}", if good { "" } else { "!" }));
    }
    let nan_got = effective_rcond::<f64>(f64::NAN);
    let nan_ok = nan_got.is_nan();
    ok &= nan_ok;
    parts.push(format!("NaN:is_nan={nan_ok}"));
    let f32_cases = [(0.0f32, f32::EPSILON), (1.0, f32::EPSILON), (1e-3, 1e-3)];
    for (r, want) in f32_cases {
        let got = effective_rcond::<f32>(r);
        let good = got == want;
        ok &= good;
        parts.push(format!("f32 {r:e}:{got:e}{}", if good { "" } else { "!" }));
    }
    rep.line(ok, &format!("A9-helpers-effective-rcond clamp_to_eps_or_identity_clamp=[{}]", parts.join(" ")));

    // rank_prefix_from_s: finite/order guard + strict descending prefix
    let rank_cases: Vec<(&str, Vec<f64>, f64, Option<usize>)> = vec![
        ("desc-4-2-1.5-0.5@0.2", vec![4.0, 2.0, 1.5, 0.5], 0.2, Some(3)),
        ("strict-cutoff-4-2-0.8-0.1@0.2", vec![4.0, 2.0, 0.8, 0.1], 0.2, Some(2)),
        ("equal-s-4-4-1@0.5", vec![4.0, 4.0, 1.0], 0.5, Some(2)),
        ("clamp0@0", vec![4.0, 2.0, 1.0], 0.0, Some(3)),
        ("clamp1@1", vec![4.0, 2.0, 1.0], 1.0, Some(3)),
        ("clamp-inf@inf", vec![4.0, 2.0, 1.0], f64::INFINITY, Some(3)),
        ("empty", vec![], 0.3, Some(0)),
        ("nan-rcond", vec![4.0, 2.0, 1.0], f64::NAN, Some(0)),
        ("increasing", vec![1.0, 2.0], 0.2, None),
        ("negative", vec![2.0, -0.1], 0.2, None),
        ("nan-s", vec![2.0, f64::NAN], 0.2, None),
        ("pos-inf-s", vec![2.0, f64::INFINITY], 0.2, None),
        ("neg-inf-s", vec![2.0, f64::NEG_INFINITY], 0.2, None),
    ];
    let mut ok = true;
    let mut parts = Vec::new();
    for (name, s, r, want) in &rank_cases {
        let got = rank_prefix_from_s::<f64>(s, *r);
        let good = got == *want;
        ok &= good;
        parts.push(format!("{name}:{got:?}{}", if good { "" } else { "!" }));
    }
    rep.line(ok, &format!("A9-helpers-rank-prefix strict_prefix_guard=[{}]", parts.join(" ")));

    // rank_from_host_s (probe diagnostic helper)
    let diag_cases: Vec<(&str, Vec<f64>, f64, usize)> = vec![
        ("empty", vec![], 0.2, 0),
        ("desc", vec![3.0, 2.0, 1.0], 0.0, 3),
        ("cut-1.5", vec![3.0, 2.0, 1.0], 0.5, 2),
        ("cut-0.8", vec![3.0, 2.0, 0.8], 0.3, 2),
        ("nan-first", vec![f64::NAN, 2.0, 1.0], 0.2, 0),
        ("nan-middle", vec![3.0, f64::NAN, 1.0], 0.2, 1),
        ("nan-rcond", vec![3.0, 2.0, 1.0], f64::NAN, 0),
        ("clamp1", vec![3.0, 2.0, 1.0], 1.0, 3),
    ];
    let mut ok = true;
    let mut parts = Vec::new();
    for (name, s, r, want) in &diag_cases {
        let got = rank_from_host_s(s, *r);
        let good = got == *want;
        ok &= good;
        parts.push(format!("{name}:{got}{}", if good { "" } else { "!" }));
    }
    rep.line(ok, &format!("A9-helpers-rank-only diagnostic_helper=[{}]", parts.join(" ")));

    // default_rcond = eps * max(m, n): exact literals (not computed from the
    // same formula) plus a rank-prefix check that separates eps*max from eps.
    let d32_1024: f32 = default_rcond::<f32>(1024, 512);
    let d32_8x5: f32 = default_rcond::<f32>(8, 5);
    let d64_1024: f64 = default_rcond::<f64>(1024, 512);
    let d64_8x5: f64 = default_rcond::<f64>(8, 5);
    let d64_12x5: f64 = default_rcond::<f64>(12, 5);
    let mut ok = d32_1024 == 1.220703125e-4_f32
        && d32_8x5 == 9.5367431640625e-7_f32
        && d64_1024 == 2.2737367544323206e-13_f64
        && d64_8x5 == 1.7763568394002505e-15_f64
        && d64_12x5 == 2.6645352591003757e-15_f64
        && d64_1024 != f64::EPSILON
        && d64_1024 == 1024.0 * f64::EPSILON;
    let mut parts = vec![
        format!("f32-1024x512:{d32_1024:.9e}"),
        format!("f32-8x5:{d32_8x5:.9e}"),
        format!("f64-1024x512:{d64_1024:.16e}"),
        format!("f64-8x5:{d64_8x5:.16e}"),
        format!("f64-12x5:{d64_12x5:.16e}"),
    ];
    let disc32: [f32; 5] = [1.0, 4.0 * f32::EPSILON, 0.25 * f32::EPSILON, 0.05 * f32::EPSILON, 0.01 * f32::EPSILON];
    let disc64: [f64; 5] = [1.0, 4.0 * f64::EPSILON, 0.25 * f64::EPSILON, 0.05 * f64::EPSILON, 0.01 * f64::EPSILON];
    let r32_def = rank_prefix_from_s(&disc32, default_rcond::<f32>(8, 5));
    let r32_eps = rank_prefix_from_s(&disc32, f32::EPSILON);
    let r64_def = rank_prefix_from_s(&disc64, default_rcond::<f64>(8, 5));
    let r64_eps = rank_prefix_from_s(&disc64, f64::EPSILON);
    let disc_ok = r32_def == Some(1) && r32_eps == Some(2) && r64_def == Some(1) && r64_eps == Some(2);
    ok &= disc_ok;
    parts.push(format!("disc-f32:default->{r32_def:?}/eps->{r32_eps:?}"));
    parts.push(format!("disc-f64:default->{r64_def:?}/eps->{r64_eps:?}"));
    rep.line(
        ok,
        &format!("A9-helpers-default-rcond exact_literals_and_rank_prefix=[{}]", parts.join(" ")),
    );
}

/* #endregion */

/* #region graded hardware */

fn graded_dtype<D: ProbeDtype>(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let (m, n) = (8usize, 5usize);
    let scales = [1.0, 0.3, 0.05, 0.004, 0.0002];
    let a_data = graded_a(m, n, &scales, D::IS_COMPLEX);
    let eps = D::EPS;
    let mut rconds: Vec<f64> = vec![1e-6, 0.01, 0.02, 0.1, 0.5, 0.0, -1.0, 1.0, 2.0, eps * (m.max(n) as f64), f64::INFINITY, f64::NEG_INFINITY, -0.0];
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        for is_vec in [false, true] {
            let k = if is_vec { 1 } else { 2 };
            let b_data = graded_b(m, k, D::IS_COMPLEX);
            let mut cells = Vec::new();
            for &r in &rconds {
                let want = expected_rank(&scales, r, eps);
                cells.push(run_graded_cell::<D>(&dev, order, &a_data, &b_data, m, n, k, is_vec, Some(r), want)?);
            }
            let mut ok = true;
            let mut parts = Vec::new();
            for (r, c) in rconds.iter().zip(&cells) {
                let good = c.shapes_ok && c.s_ok && c.x_finite && c.res_ok && c.rank == c.expected_rank;
                ok &= good;
                parts.push(format!("{r:e}->{}/{}", c.rank, c.expected_rank));
            }
            rep.line(
                ok,
                &format!(
                    "A9-graded dtype={} order={} form={} shape=8x5 scales=[{}] ranks=[{}]",
                    D::LABEL,
                    order_name(order),
                    if is_vec { "vector" } else { "matrix" },
                    scales.iter().map(|s| format!("{s:e}")).collect::<Vec<_>>().join(","),
                    parts.join(" ")
                ),
            );
            // A few explicit residual/finiteness checks on selected rconds.
            let checks = [
                ("rcond-1e-6", 0usize),
                ("rcond-0.01", 1),
                ("rcond-0.1", 3),
                ("rcond-0.5", 4),
                ("rcond-0", 5),
                ("rcond-1", 7),
            ];
            let mut ok2 = true;
            let mut parts2 = Vec::new();
            for (name, idx) in checks {
                let c = &cells[idx];
                let good = c.shapes_ok && c.s_ok && c.x_finite && c.res_ok && c.rank == c.expected_rank;
                ok2 &= good;
                parts2.push(format!("{name}:{}", if good { "ok" } else { "FAIL" }));
            }
            let _ = ok2;
            let _ = parts2;
        }
    }
    Ok(())
}

fn near_cutoff_dtype<D: ProbeDtype>(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let (m, n) = (8usize, 4usize);
    let scales = [1.0, 0.25, 0.06, 0.015];
    let a_data = graded_a(m, n, &scales, D::IS_COMPLEX);
    let eps = D::EPS;
    // 0.07 cuts between 0.25 and 0.06; 0.05 cuts between 0.06 and 0.015; 0.01 accepts all.
    let rconds = [0.07, 0.05, 0.01];
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        for is_vec in [false, true] {
            let k = if is_vec { 1 } else { 2 };
            let b_data = graded_b(m, k, D::IS_COMPLEX);
            let mut cells = Vec::new();
            for &r in &rconds {
                let want = expected_rank(&scales, r, eps);
                cells.push(run_graded_cell::<D>(&dev, order, &a_data, &b_data, m, n, k, is_vec, Some(r), want)?);
            }
            let (ok, parts) = fmt_cells(&scales, &rconds, &cells);
            rep.line(
                ok,
                &format!(
                    "A9-near-cutoff dtype={} order={} form={} shape=8x4 scales=[{}] ranks=[{parts}]",
                    D::LABEL,
                    order_name(order),
                    if is_vec { "vector" } else { "matrix" },
                    scales.iter().map(|s| format!("{s:e}")).collect::<Vec<_>>().join(",")
                ),
            );
        }
    }
    Ok(())
}

fn default_rcond_dtype<D: ProbeDtype>(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let (m, n) = (8usize, 5usize);
    let scales = [1.0, 1e-4, 1e-8, 1e-10, 1e-12];
    let a_data = graded_a(m, n, &scales, D::IS_COMPLEX);
    let eps = D::EPS;
    let want = expected_default_rank(&scales, m, n, eps);
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        let k = 2usize;
        let b_data = graded_b(m, k, D::IS_COMPLEX);
        let c = run_graded_cell::<D>(&dev, order, &a_data, &b_data, m, n, k, false, None, want)?;
        let cut = eps * (m.max(n) as f64);
        let ok = c.shapes_ok && c.s_ok && c.x_finite && c.res_ok && c.rank == want;
        rep.line(
            ok,
            &format!(
                "A9-default-rcond dtype={} order={} shape=8x5 scales=[1e0,1e-4,1e-8,1e-10,1e-12] eps*max_mn={cut:.6e} rank={}/{} res_contract={} s_ok={} x_finite={}",
                D::LABEL,
                order_name(order),
                c.rank,
                c.expected_rank,
                c.res_ok,
                c.s_ok,
                c.x_finite
            ),
        );
    }
    // Discriminating fixture: s2 lies strictly between eps and eps*max(m,n),
    // so default (eps*max) and explicit eps give different ranks.
    let disc_scales = [1.0, 4.0 * eps, 0.25 * eps, 0.05 * eps, 0.01 * eps];
    let a_disc = graded_a(m, n, &disc_scales, D::IS_COMPLEX);
    let cut = eps * (m.max(n) as f64);
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        let k = 2usize;
        let b_data = graded_b(m, k, D::IS_COMPLEX);
        let default_want = expected_default_rank(&disc_scales, m, n, eps);
        let eps_want = expected_rank(&disc_scales, eps, eps);
        let c_def = run_graded_cell::<D>(&dev, order, &a_disc, &b_data, m, n, k, false, None, default_want)?;
        let c_eps = run_graded_cell::<D>(&dev, order, &a_disc, &b_data, m, n, k, false, Some(eps), eps_want)?;
        let disc = default_want == 1 && eps_want == 2 && c_def.rank == default_want && c_eps.rank == eps_want;
        let cell_ok = |c: &GridCell| c.shapes_ok && c.s_ok && c.x_finite && c.res_ok && c.rank == c.expected_rank;
        let ok = disc && cell_ok(&c_def) && cell_ok(&c_eps);
        let s_actual = c_def.s.iter().map(|v| format!("{v:.6e}")).collect::<Vec<_>>().join(",");
        rep.line(
            ok,
            &format!(
                "A9-default-rcond-discriminating dtype={} order={} shape=8x5 scales=[{}] s_actual=[{s_actual}] eps*max_mn={cut:.6e} default_rank={}/{} explicit_eps_rank={}/{} clamp_eps_would_rank={eps_want} discriminates={disc} default_s_ok={} explicit_s_ok={}",
                D::LABEL,
                order_name(order),
                disc_scales.iter().map(|s| format!("{s:.6e}")).collect::<Vec<_>>().join(","),
                c_def.rank,
                c_def.expected_rank,
                c_eps.rank,
                c_eps.expected_rank,
                c_def.s_ok,
                c_eps.s_ok
            ),
        );
    }
    Ok(())
}

fn run_graded_all(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    graded_dtype::<F32Dtype>(rep)?;
    graded_dtype::<F64Dtype>(rep)?;
    graded_dtype::<C32Dtype>(rep)?;
    graded_dtype::<C64Dtype>(rep)?;
    Ok(())
}

fn run_near_cutoff_all(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    near_cutoff_dtype::<F32Dtype>(rep)?;
    near_cutoff_dtype::<F64Dtype>(rep)?;
    near_cutoff_dtype::<C32Dtype>(rep)?;
    near_cutoff_dtype::<C64Dtype>(rep)?;
    Ok(())
}

fn run_default_rcond_all(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    default_rcond_dtype::<F32Dtype>(rep)?;
    default_rcond_dtype::<F64Dtype>(rep)?;
    default_rcond_dtype::<C32Dtype>(rep)?;
    default_rcond_dtype::<C64Dtype>(rep)?;
    Ok(())
}

/* #endregion */

pub fn run(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    rep.begin("A9-HELPERS");
    helper_lines(rep);
    rep.section_counts("A9-HELPERS");

    rep.begin("A9-GRADED-DIAGONAL");
    run_graded_all(rep)?;
    rep.section_counts("A9-GRADED-DIAGONAL");

    rep.begin("A9-NEAR-CUTOFF");
    run_near_cutoff_all(rep)?;
    rep.section_counts("A9-NEAR-CUTOFF");

    rep.begin("A9-DEFAULT-RCOND");
    run_default_rcond_all(rep)?;
    rep.section_counts("A9-DEFAULT-RCOND");
    Ok(())
}

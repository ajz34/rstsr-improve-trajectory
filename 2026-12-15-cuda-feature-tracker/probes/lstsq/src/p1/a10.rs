//! A10: shared-manifest fixtures (1024x512 tall, 512x1024 wide, rank-deficient,
//! 128x64 well-conditioned) for f64 and c64, with hardcoded shared
//! fingerprints, run timing and device memory deltas.

use num::Complex;
use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::*;

use super::dtypes::{C64Dtype, F64Dtype, ProbeDtype};
use super::mirror::host_flat;
use super::*;

struct Run {
    x: Vec<C>,
    s: Vec<f64>,
    res: Vec<f64>,
    rank: usize,
    shapes_ok: bool,
    ms: f64,
    free_before: usize,
    free_after: usize,
    total: usize,
}

fn run_case<D: ProbeDtype>(
    dev: &DeviceCuda,
    a_data: &[C],
    b_data: &[C],
    m: usize,
    n: usize,
    k: usize,
    is_vec: bool,
    rcond: Option<D::R>,
) -> std::result::Result<Run, Box<dyn std::error::Error>> {
    let b_shape = if is_vec { vec![m] } else { vec![m, k] };
    let plan = lstsq_plan(&[m, n], &b_shape, dev.default_order(), "lstsq")?;
    let mut a = upload_2d::<D>(a_data, m, n, dev.default_order(), dev).into_dim::<IxD>();
    let mut b = if is_vec {
        upload_vec::<D>(b_data, dev).into_dim::<IxD>()
    } else {
        upload_2d::<D>(b_data, m, k, dev.default_order(), dev).into_dim::<IxD>()
    };
    let (free_before, total) = dev.memory_info();
    let t0 = std::time::Instant::now();
    let out = D::mirror(TensorReference::from(a.view_mut()), TensorReference::from(b.view()), rcond)?;
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let (free_after, _) = dev.memory_info();
    let shapes_ok = out.x.shape() == plan.x_shape(dev.default_order()).as_slice()
        && out.s.shape() == plan.s_shape(dev.default_order()).as_slice()
        && out.rank.shape() == plan.rank_shape().as_slice()
        && out.residuals.shape() == plan.residual_shape(dev.default_order()).as_slice();
    Ok(Run {
        x: host_flat(&out.x).iter().map(|v| D::parts_t(*v)).collect(),
        s: host_flat(&out.s).iter().map(|v| D::real_r(*v)).collect(),
        res: host_flat(&out.residuals).iter().map(|v| D::real_r(*v)).collect(),
        rank: host_rank(&out.rank).first().copied().unwrap_or(0),
        shapes_ok,
        ms,
        free_before,
        free_after,
        total,
    })
}

fn fp_f64(v: &[f64]) -> f64 {
    v.iter().enumerate().map(|(i, &x)| x * (i as f64).cos()).sum()
}

fn fp_abs(v: &[C]) -> f64 {
    v.iter().enumerate().map(|(i, &z)| cabs(z) * (i as f64).cos()).sum()
}

fn real_v(v: &[C]) -> Vec<f64> {
    v.iter().map(|c| c.0).collect()
}

fn from_f64(v: &[f64]) -> Vec<C> {
    v.iter().map(|&x| (x, 0.0)).collect()
}

fn from_c64(v: &[Complex<f64>]) -> Vec<C> {
    v.iter().map(|z| (z.re, z.im)).collect()
}

struct SharedCase {
    name: &'static str,
    dtype_label: &'static str,
    m: usize,
    n: usize,
    k: usize,
    is_vec: bool,
    rank: usize,
    exp_x: f64,
    exp_s: f64,
    exp_res: f64,
    res_kind: &'static str, // "finite", "nan", "empty"
    rcond: Option<f64>,
    x_abs_fp: bool,
}

fn fp_dev<D: ProbeDtype>(run: &Run, c: &SharedCase) -> (f64, f64, f64) {
    let _ = D::LABEL;
    let fx = if c.x_abs_fp { fp_abs(&run.x) } else { fp_f64(&real_v(&run.x)) };
    let fs = fp_f64(&run.s);
    let fr = fp_f64(&run.res);
    (fx, fs, fr)
}

fn check_case<D: ProbeDtype>(
    rep: &mut Report,
    dev: &DeviceCuda,
    a_data: &[C],
    b_data: &[C],
    c: &SharedCase,
) -> std::result::Result<f64, Box<dyn std::error::Error>> {
    let rcond_r = c.rcond.map(|r| <D::R as num::NumCast>::from(r).unwrap());
    let run = run_case::<D>(dev, a_data, b_data, c.m, c.n, c.k, c.is_vec, rcond_r)?;
    let (fx, fs, fr) = fp_dev::<D>(&run, c);
    let dx = (fx - c.exp_x).abs();
    let ds = (fs - c.exp_s).abs();
    let dr = (fr - c.exp_res).abs();
    let max_dev = dx.max(ds).max(dr);
    let tol = 1e-8f64;
    let rank_ok = run.rank == c.rank;
    let shape_ok = run.shapes_ok;
    let x_ok = run.x.iter().all(|v| v.0.is_finite() && v.1.is_finite());
    let s_ok = run.s.iter().all(|v| v.is_finite()) && run.s.windows(2).all(|w| w[0] >= w[1]);
    let res_ok = match c.res_kind {
        "empty" => run.res.is_empty(),
        "nan" => !run.res.is_empty() && run.res.iter().all(|v| v.is_nan()),
        "finite" => !run.res.is_empty() && run.res.iter().all(|v| v.is_finite() && *v >= 0.0),
        _ => false,
    };
    let ok = rank_ok && shape_ok && x_ok && s_ok && res_ok && max_dev <= tol;
    let mem_delta = run.free_before.saturating_sub(run.free_after);
    rep.line(
        ok,
        &format!(
            "A10-shared dtype={} case={} shape={}x{} k={} form={} rank={}/{} fp_dev=[x={fx:.12},s={fs:.12},res={fr:.12}] fp_exp=[x={:.12},s={:.12},res={:.12}] max_dev={max_dev:.3e} shape_ok={shape_ok} s_ok={s_ok} x_finite={x_ok} res_contract={res_ok} time_ms={:.2} mem_free_before={} mem_free_after={} mem_delta={mem_delta} mem_total={} rcond={:?}",
            c.dtype_label,
            c.name,
            c.m,
            c.n,
            c.k,
            if c.is_vec { "vector" } else { "matrix" },
            run.rank,
            c.rank,
            c.exp_x,
            c.exp_s,
            c.exp_res,
            run.ms,
            run.free_before,
            run.free_after,
            run.total,
            c.rcond
        ),
    );
    Ok(max_dev)
}

fn f64_cases() -> Vec<SharedCase> {
    vec![
        SharedCase {
            name: "tall-vector",
            dtype_label: "f64",
            m: 1024,
            n: 512,
            k: 1,
            is_vec: true,
            rank: 512,
            exp_x: 0.6714195293796388,
            exp_s: 33.96933907104208,
            exp_res: 495.06381572902126,
            res_kind: "finite",
            rcond: None,
            x_abs_fp: false,
        },
        SharedCase {
            name: "tall-matrix-k3",
            dtype_label: "f64",
            m: 1024,
            n: 512,
            k: 3,
            is_vec: false,
            rank: 512,
            exp_x: -2.417996890572109,
            exp_s: 33.96933907104208,
            exp_res: 544.9834618414125,
            res_kind: "finite",
            rcond: None,
            x_abs_fp: false,
        },
        SharedCase {
            name: "wide-vector",
            dtype_label: "f64",
            m: 512,
            n: 1024,
            k: 1,
            is_vec: true,
            rank: 512,
            exp_x: 0.1316952775202293,
            exp_s: 32.27742168207754,
            exp_res: 0.0,
            res_kind: "empty",
            rcond: None,
            x_abs_fp: false,
        },
        SharedCase {
            name: "deficient-vector",
            dtype_label: "f64",
            m: 1024,
            n: 512,
            k: 1,
            is_vec: true,
            rank: 511,
            exp_x: 0.6203201140848792,
            exp_s: 46.463897960241695,
            exp_res: f64::NAN,
            res_kind: "nan",
            rcond: None,
            x_abs_fp: false,
        },
        SharedCase {
            name: "deficient-matrix-k3",
            dtype_label: "f64",
            m: 1024,
            n: 512,
            k: 3,
            is_vec: false,
            rank: 511,
            exp_x: -2.475933070459636,
            exp_s: 46.463897960241695,
            exp_res: f64::NAN,
            res_kind: "nan",
            rcond: None,
            x_abs_fp: false,
        },
        SharedCase {
            name: "well-conditioned-128x64",
            dtype_label: "f64",
            m: 128,
            n: 64,
            k: 1,
            is_vec: true,
            rank: 64,
            exp_x: 5.51687243065502,
            exp_s: 2.711544870405721,
            exp_res: 350.6999231608634,
            res_kind: "finite",
            rcond: None,
            x_abs_fp: false,
        },
    ]
}

fn c64_cases() -> Vec<SharedCase> {
    vec![
        SharedCase {
            name: "tall-k1",
            dtype_label: "c64",
            m: 1024,
            n: 512,
            k: 1,
            is_vec: false,
            rank: 512,
            exp_x: 0.46834637017620495,
            exp_s: 46.603434059217975,
            exp_res: 1062.17917639187,
            res_kind: "finite",
            rcond: None,
            x_abs_fp: true,
        },
        SharedCase {
            name: "tall-k2",
            dtype_label: "c64",
            m: 1024,
            n: 512,
            k: 2,
            is_vec: false,
            rank: 512,
            exp_x: 0.10730347392277714,
            exp_s: 46.603434059217975,
            exp_res: 1613.436740523908,
            res_kind: "finite",
            rcond: None,
            x_abs_fp: true,
        },
        SharedCase {
            name: "wide-k1",
            dtype_label: "c64",
            m: 512,
            n: 1024,
            k: 1,
            is_vec: false,
            rank: 512,
            exp_x: 0.7685570101997597,
            exp_s: 47.59927483588676,
            exp_res: 0.0,
            res_kind: "empty",
            rcond: None,
            x_abs_fp: true,
        },
        SharedCase {
            name: "well-conditioned-128x64",
            dtype_label: "c64",
            m: 128,
            n: 64,
            k: 1,
            is_vec: false,
            rank: 64,
            exp_x: 4.922034656461529,
            exp_s: 3.6730682489789257,
            exp_res: 834.4584094783997,
            res_kind: "finite",
            rcond: None,
            x_abs_fp: true,
        },
    ]
}

fn a10_f64(rep: &mut Report) -> std::result::Result<f64, Box<dyn std::error::Error>> {
    let a_full = rstsr_test_manifest::get_vec::<f64>('a');
    let b_full = rstsr_test_manifest::get_vec::<f64>('b');
    let a_tall = from_f64(&a_full[..1024 * 512]);
    let a_wide = from_f64(&a_full[..512 * 1024]);
    let b_vec = from_f64(&b_full[..1024]);
    let b_mat3 = from_f64(&b_full[..1024 * 3]);
    let b_wide = from_f64(&b_full[..512]);
    let mut a_def = a_tall.clone();
    for i in 0..1024 {
        a_def[i * 512 + 2] = cadd(a_def[i * 512], a_def[i * 512 + 1]);
    }
    let b_def_all = from_f64(&b_full[..1024 * 3]);
    let b_def_vec = from_f64(&b_full[..1024]);
    // well-conditioned 128x64: diag 1 + 0.2 * base
    let base = &a_full[..128 * 64];
    let mut a_wc = vec![(0.0, 0.0); 128 * 64];
    for i in 0..128 {
        for j in 0..64 {
            a_wc[i * 64 + j] = (0.2 * base[i * 64 + j] + if i == j { 1.0 } else { 0.0 }, 0.0);
        }
    }
    let b_wc = from_f64(&b_full[..128]);

    let mut dev = DeviceCuda::new(0);
    dev.set_default_order(RowMajor);
    let cases = f64_cases();
    let mut worst = 0.0f64;
    for c in &cases {
        let (a, b) = match c.name {
            "tall-vector" => (&a_tall, &b_vec),
            "tall-matrix-k3" => (&a_tall, &b_mat3),
            "wide-vector" => (&a_wide, &b_wide),
            "deficient-vector" => (&a_def, &b_def_vec),
            "deficient-matrix-k3" => (&a_def, &b_def_all),
            "well-conditioned-128x64" => (&a_wc, &b_wc),
            _ => unreachable!(),
        };
        worst = worst.max(check_case::<F64Dtype>(rep, &dev, a, b, c)?);
    }
    // rank-def with rcond = 1.0 (clamped to eps; shared test accepts 511 or 512)
    let rcond_case = SharedCase {
        name: "deficient-vector-rcond1",
        dtype_label: "f64",
        m: 1024,
        n: 512,
        k: 1,
        is_vec: true,
        rank: 511,
        exp_x: f64::NAN,
        exp_s: f64::NAN,
        exp_res: f64::NAN,
        res_kind: "any",
        rcond: Some(1.0),
        x_abs_fp: false,
    };
    let run = run_case::<F64Dtype>(&dev, &a_def, &b_def_vec, 1024, 512, 1, true, Some(1.0))?;
    let ok = (511..=512).contains(&run.rank) && run.x.iter().all(|v| v.0.is_finite()) && run.shapes_ok;
    rep.line(
        ok,
        &format!(
            "A10-shared dtype=f64 case=deficient-vector-rcond1 rank={} accepted_range=511..=512 x_finite={} shape_ok={} time_ms={:.2} note=shared-test-allows-511-or-512",
            run.rank,
            run.x.iter().all(|v| v.0.is_finite()),
            run.shapes_ok,
            run.ms
        ),
    );
    let _ = rcond_case;

    // ColMajor subset: tall vector and wide vector, compare to hardcoded fingerprints.
    let mut dev_cm = DeviceCuda::new(0);
    dev_cm.set_default_order(ColMajor);
    for name in ["tall-vector", "wide-vector"] {
        let c = cases.iter().find(|c| c.name == name).unwrap();
        let (a, b) = if name == "tall-vector" { (&a_tall, &b_vec) } else { (&a_wide, &b_wide) };
        let run = run_case::<F64Dtype>(&dev_cm, a, b, c.m, c.n, c.k, c.is_vec, None)?;
        let (fx, fs, fr) = fp_dev::<F64Dtype>(&run, c);
        let max_dev = (fx - c.exp_x).abs().max((fs - c.exp_s).abs()).max(if c.res_kind == "empty" { 0.0 } else { (fr - c.exp_res).abs() });
        let ok = run.rank == c.rank && max_dev <= 1e-8 && run.shapes_ok && run.x.iter().all(|v| v.0.is_finite());
        rep.line(
            ok,
            &format!(
                "A10-shared-order dtype=f64 case={name} order=ColMajor rank={}/{} max_dev={max_dev:.3e} shape_ok={} time_ms={:.2}",
                run.rank, c.rank, run.shapes_ok, run.ms
            ),
        );
        worst = worst.max(max_dev);
    }
    Ok(worst)
}

fn a10_c64(rep: &mut Report) -> std::result::Result<f64, Box<dyn std::error::Error>> {
    let a_full = rstsr_test_manifest::get_vec::<Complex<f64>>('a');
    let b_full = rstsr_test_manifest::get_vec::<Complex<f64>>('b');
    let a_tall = from_c64(&a_full[..1024 * 512]);
    let a_wide = from_c64(&a_full[..512 * 1024]);
    let b_tall1 = from_c64(&b_full[..1024]);
    let b_tall2 = from_c64(&b_full[..1024 * 2]);
    let b_wide = from_c64(&b_full[..512]);
    let base = &a_full[..128 * 64];
    let mut a_wc = vec![(0.0, 0.0); 128 * 64];
    for i in 0..128 {
        for j in 0..64 {
            let z = base[i * 64 + j];
            let mut v = (0.2 * z.re, 0.2 * z.im);
            if i == j {
                v.0 += 1.0;
            }
            a_wc[i * 64 + j] = v;
        }
    }
    let b_wc = from_c64(&b_full[..128]);

    let mut dev = DeviceCuda::new(0);
    dev.set_default_order(RowMajor);
    let cases = c64_cases();
    let mut worst = 0.0f64;
    for c in &cases {
        let (a, b) = match c.name {
            "tall-k1" => (&a_tall, &b_tall1),
            "tall-k2" => (&a_tall, &b_tall2),
            "wide-k1" => (&a_wide, &b_wide),
            "well-conditioned-128x64" => (&a_wc, &b_wc),
            _ => unreachable!(),
        };
        worst = worst.max(check_case::<C64Dtype>(rep, &dev, a, b, c)?);
    }
    // ColMajor subset for tall K=1.
    let mut dev_cm = DeviceCuda::new(0);
    dev_cm.set_default_order(ColMajor);
    let c = &cases[0];
    let run = run_case::<C64Dtype>(&dev_cm, &a_tall, &b_tall1, c.m, c.n, c.k, c.is_vec, None)?;
    let (fx, fs, fr) = fp_dev::<C64Dtype>(&run, c);
    let max_dev = (fx - c.exp_x).abs().max((fs - c.exp_s).abs()).max((fr - c.exp_res).abs());
    let ok = run.rank == c.rank && max_dev <= 1e-8 && run.shapes_ok && run.x.iter().all(|v| nonfinite_c(*v) == false);
    rep.line(
        ok,
        &format!(
            "A10-shared-order dtype=c64 case=tall-k1 order=ColMajor rank={}/{} max_dev={max_dev:.3e} shape_ok={} time_ms={:.2}",
            run.rank, c.rank, run.shapes_ok, run.ms
        ),
    );
    worst = worst.max(max_dev);
    Ok(worst)
}

/// Exact shared `test_lstsq_rcond` diagonal fixture: m=8, n=5, k=2,
/// scales [1, 1e-1, 1e-2, 1e-3, 1e-4], shared b formula, default plus the
/// shared explicit rcond list. Actual S is logged for every cell.
fn a10_shared_rcond(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let m = 8usize;
    let n = 5usize;
    let k = 2usize;
    let scales = [1.0f64, 1e-1, 1e-2, 1e-3, 1e-4];
    let mut a_data = vec![(0.0, 0.0); m * n];
    for i in 0..m {
        for j in 0..n {
            if i == j {
                a_data[i * n + j] = (scales[i], 0.0);
            }
        }
    }
    let b_data: Vec<C> = (0..m * k).map(|j| ((((j * 7 + 3) % 11) as f64 - 5.0) / 3.0, 0.0)).collect();
    let mut dev = DeviceCuda::new(0);
    dev.set_default_order(RowMajor);
    let fmt_s = |s: &[f64]| s.iter().map(|v| format!("{v:.6e}")).collect::<Vec<_>>().join(",");
    let scales_s = fmt_s(&scales);
    let s_rel_of = |s: &[f64]| -> f64 {
        s.iter().zip(scales.iter()).map(|(g, e)| if *e > 0.0 { (g - e).abs() / e } else { g.abs() }).fold(0.0f64, f64::max)
    };
    let s_ok_of = |s: &[f64]| -> bool {
        s.len() == n && s.iter().all(|v| v.is_finite()) && s.windows(2).all(|w| w[0] >= w[1]) && s_rel_of(s) <= 2e-12
    };
    let res_ok_of = |run: &Run, expected: usize| -> bool {
        if expected < n {
            run.res.len() == k && run.res.iter().all(|v| v.is_nan())
        } else {
            run.res.len() == k && run.res.iter().all(|v| v.is_finite() && *v >= 0.0)
        }
    };

    // Default rcond = eps * max(m, n); shared test expects rank 5.
    let run_def = run_case::<F64Dtype>(&dev, &a_data, &b_data, m, n, k, false, None)?;
    let def_s_rel = s_rel_of(&run_def.s);
    let def_x_finite = run_def.x.iter().all(|v| v.0.is_finite() && v.1.is_finite());
    let def_s_ok = s_ok_of(&run_def.s);
    let def_res_ok = res_ok_of(&run_def, 5);
    let def_ok = run_def.rank == 5 && run_def.shapes_ok && def_s_ok && def_x_finite && def_res_ok;
    rep.line(
        def_ok,
        &format!(
            "A10-shared-rcond dtype=f64 case=diagonal-8x5 form=matrix rcond=None rank={}/5 expected_rank=5 s_actual=[{}] scales=[{scales_s}] s_max_rel_err={def_s_rel:.3e} shape_ok={} x_finite={def_x_finite} res_contract={def_res_ok} time_ms={:.2} mem_free_before={} mem_free_after={} mem_free_delta={}",
            run_def.rank,
            fmt_s(&run_def.s),
            run_def.shapes_ok,
            run_def.ms,
            run_def.free_before,
            run_def.free_after,
            run_def.free_before.saturating_sub(run_def.free_after)
        ),
    );

    // Exact shared explicit rcond list.
    let rconds = [1e-6, 3e-2, 1e-1, 0.0, -1.0, 1.0, 2.0, f64::EPSILON * m as f64];
    for &rc in &rconds {
        let clamped = if rc <= 0.0 || rc >= 1.0 { f64::EPSILON } else { rc };
        let expected = scales.iter().filter(|&&s| s > clamped * scales[0]).count();
        let run = run_case::<F64Dtype>(&dev, &a_data, &b_data, m, n, k, false, Some(rc))?;
        let s_rel = s_rel_of(&run.s);
        let s_ok = s_ok_of(&run.s);
        let x_finite = run.x.iter().all(|v| v.0.is_finite() && v.1.is_finite());
        let is_clamped = rc <= 0.0 || rc >= 1.0;
        let xdiff = if is_clamped {
            run.x.iter().zip(&run_def.x).map(|(g, d)| (g.0 - d.0).abs().max((g.1 - d.1).abs())).fold(0.0f64, f64::max)
        } else {
            f64::NAN
        };
        let x_ok = x_finite && (!is_clamped || xdiff <= 1e-12);
        let rank_ok = run.rank == expected;
        let res_ok = res_ok_of(&run, expected);
        let ok = rank_ok && run.shapes_ok && s_ok && x_ok && res_ok;
        let xdiff_s = if is_clamped { format!("{xdiff:.3e}") } else { "n/a".to_string() };
        rep.line(
            ok,
            &format!(
                "A10-shared-rcond dtype=f64 case=diagonal-8x5 form=matrix rcond={rc:e} clamped_to_eps={} rank={}/{} expected_rank={expected} s_actual=[{}] scales=[{scales_s}] s_max_rel_err={s_rel:.3e} shape_ok={} x_finite={x_finite} x_diff_vs_default={xdiff_s} res_contract={res_ok} time_ms={:.2} mem_free_before={} mem_free_after={} mem_free_delta={}",
                is_clamped,
                run.rank,
                expected,
                fmt_s(&run.s),
                run.shapes_ok,
                run.ms,
                run.free_before,
                run.free_after,
                run.free_before.saturating_sub(run.free_after)
            ),
        );
    }
    Ok(())
}

fn nonfinite_c(v: C) -> bool {
    !v.0.is_finite() || !v.1.is_finite()
}

pub fn run(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    rep.begin("A10-SHARED-MANIFEST");
    let w64 = a10_f64(rep)?;
    a10_shared_rcond(rep)?;
    let wc64 = a10_c64(rep)?;
    rep.note(&format!(
        "shared-manifest worst fingerprint deviation vs hardcoded shared values: f64={w64:.3e}, c64={wc64:.3e} (tolerance 1e-8)"
    ));
    rep.note("shared rcond fixture: exact shared test_lstsq_rcond diagonal (m=8,n=5,k=2, scales=[1,1e-1,1e-2,1e-3,1e-4], shared b formula), actual S logged per cell; default rank 5 and shared rcond ranks/residual contracts checked.");
    rep.note("timing and memory: time_ms covers only the mirror call after input upload (includes first-call lazy library/workspace setup); mem_free_before/after are memory_info() free bytes immediately before/after the call; mem_delta and mem_free_delta are reported free-memory decreases = mem_free_before.saturating_sub(mem_free_after) (0 if free rose), not signed net changes and not isolated workspace allocations (allocator/caching/load effects included).");
    rep.section_counts("A10-SHARED-MANIFEST");
    Ok(())
}

//! A7: residual accuracy/cancellation (near-consistent fixture + exact f64
//! oracle of the quantized uploaded data), `n = 0 < m` direct-sum bound, and
//! the separate negative control.

use std::fmt::Write as _;

use num::Complex;
use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::*;
use rstsr_linalg_traits::stack::lstsq_plan;

use super::dtypes::{C32Dtype, C64Dtype, F32Dtype, F64Dtype, ProbeDtype};
use super::mirror::host_flat;
use super::*;

/* #region near-consistent fixture and exact f64 oracle */

/// Ideal near-consistent well-conditioned tall fixture (8x4): A = P diag(s) Q^H,
/// s = [0.7, 1.01, 1.32, 1.63] (cond ~2.33), b = A x* + alpha * ||A x*_j|| * u_null_j.
/// Returns `(a, b, alpha_realized_max)`.
pub fn near_ideal(m: usize, n: usize, k: usize, alpha: f64, complex: bool) -> (Vec<C>, Vec<C>, f64) {
    let r = m.min(n);
    let s: Vec<f64> = (0..r).map(|i| 0.7 + 0.31 * i as f64).collect();
    let ph = |i: usize, j: usize, salt: usize| {
        let p = phase(i, j, salt);
        if complex { p } else { (1.0, 0.0) }
    };
    let p = |i: usize, kk: usize| cscale(ph(i, kk, 1), hadamard(i, kk, m));
    let q = |j: usize, kk: usize| cscale(ph(j, kk, 2), hadamard(j, kk, n));
    let mut a = vec![(0.0, 0.0); m * n];
    for i in 0..m {
        for j in 0..n {
            let mut v = (0.0, 0.0);
            for kk in 0..r {
                v = cadd(v, cscale(cmul(p(i, kk), rstsr_conj(q(j, kk))), s[kk]));
            }
            a[i * n + j] = v;
        }
    }
    let xstar: Vec<C> = (0..n)
        .flat_map(|j| {
            (0..k).map(move |col| {
                let re = 0.4 + ((j * 3 + col * 5) % 7) as f64 / 9.0;
                let im = if complex { ((j * 5 + col * 2) % 6) as f64 / 11.0 - 0.2 } else { 0.0 };
                (re, im)
            })
        })
        .collect();
    let mut ax = vec![(0.0, 0.0); m * k];
    for i in 0..m {
        for col in 0..k {
            let mut v = (0.0, 0.0);
            for j in 0..n {
                v = cadd(v, cmul(a[i * n + j], xstar[j * k + col]));
            }
            ax[i * k + col] = v;
        }
    }
    let mut b = ax.clone();
    let mut alpha_realized_max = 0.0f64;
    for col in 0..k {
        let ax_norm = (0..m).map(|i| cnorm2(ax[i * k + col])).sum::<f64>().sqrt();
        let null_kk = r + (col % (m - r));
        let mut r0_norm2 = 0.0f64;
        for i in 0..m {
            let u = p(i, null_kk);
            let r0 = cscale(u, alpha * ax_norm);
            r0_norm2 += cnorm2(r0);
            b[i * k + col] = cadd(b[i * k + col], r0);
        }
        let r0_norm = r0_norm2.sqrt();
        let b_norm = (0..m).map(|i| cnorm2(b[i * k + col])).sum::<f64>().sqrt();
        if b_norm > 0.0 {
            alpha_realized_max = alpha_realized_max.max(r0_norm / b_norm);
        }
    }
    (a, b, alpha_realized_max)
}

fn rstsr_conj(a: C) -> C {
    (a.0, -a.1)
}

fn quantize<D: ProbeDtype>(data: &[C]) -> Vec<C> {
    data.iter().map(|c| D::parts_t(D::make_t(*c))).collect()
}

fn matvec_c(a: &[C], x: &[C], m: usize, n: usize, k: usize) -> Vec<C> {
    let mut y = vec![(0.0, 0.0); m * k];
    for i in 0..m {
        for col in 0..k {
            let mut v = (0.0, 0.0);
            for j in 0..n {
                v = cadd(v, cmul(a[i * n + j], x[j * k + col]));
            }
            y[i * k + col] = v;
        }
    }
    y
}

/// Complex solve `G X = RHS` by Gaussian elimination with partial pivoting.
/// `g` is n x n row-major, `rhs` is n x k row-major; returns x (n x k) or None.
fn solve_c(g: &mut [C], rhs: &mut [C], n: usize, k: usize) -> Option<Vec<C>> {
    for col in 0..n {
        let mut piv = col;
        let mut best = cabs(g[col * n + col]);
        for row in col + 1..n {
            let v = cabs(g[row * n + col]);
            if v > best {
                best = v;
                piv = row;
            }
        }
        if best == 0.0 || !best.is_finite() {
            return None;
        }
        if piv != col {
            for j in 0..n {
                g.swap(col * n + j, piv * n + j);
            }
            for j in 0..k {
                rhs.swap(col * k + j, piv * k + j);
            }
        }
        let d = g[col * n + col];
        for row in col + 1..n {
            let factor = cdiv(g[row * n + col], d);
            if factor.0 == 0.0 && factor.1 == 0.0 {
                continue;
            }
            for j in col..n {
                let v = g[row * n + j];
                g[row * n + j] = (v.0 - factor.0 * g[col * n + j].0 + factor.1 * g[col * n + j].1,
                                  v.1 - factor.0 * g[col * n + j].1 - factor.1 * g[col * n + j].0);
            }
            for j in 0..k {
                let v = rhs[row * k + j];
                rhs[row * k + j] = (v.0 - factor.0 * rhs[col * k + j].0 + factor.1 * rhs[col * k + j].1,
                                    v.1 - factor.0 * rhs[col * k + j].1 - factor.1 * rhs[col * k + j].0);
            }
        }
    }
    let mut x = vec![(0.0, 0.0); n * k];
    for col in (0..n).rev() {
        let d = g[col * n + col];
        for q in 0..k {
            let mut v = rhs[col * k + q];
            for j in col + 1..n {
                v = (v.0 - g[col * n + j].0 * x[j * k + q].0 + g[col * n + j].1 * x[j * k + q].1,
                     v.1 - g[col * n + j].0 * x[j * k + q].1 - g[col * n + j].1 * x[j * k + q].0);
            }
            x[col * k + q] = cdiv(v, d);
        }
    }
    Some(x)
}

/// Exact f64 least-squares solution of `(a_q, b_q)` via normal equations, and
/// its residual column sums of squares.
pub fn exact_ls_oracle(a_q: &[C], b_q: &[C], m: usize, n: usize, k: usize) -> Option<(Vec<C>, Vec<f64>)> {
    // G = A^H A, rhs = A^H b
    let mut g = vec![(0.0, 0.0); n * n];
    let mut rhs = vec![(0.0, 0.0); n * k];
    for i in 0..m {
        for p in 0..n {
            let aip = rstsr_conj(a_q[i * n + p]);
            for q in 0..n {
                g[p * n + q] = cadd(g[p * n + q], cmul(aip, a_q[i * n + q]));
            }
            for col in 0..k {
                rhs[p * k + col] = cadd(rhs[p * k + col], cmul(aip, b_q[i * k + col]));
            }
        }
    }
    let x = solve_c(&mut g, &mut rhs, n, k)?;
    let ax = matvec_c(a_q, &x, m, n, k);
    let mut res = vec![0.0; k];
    for i in 0..m {
        for col in 0..k {
            res[col] += cnorm2(csub_c(b_q[i * k + col], ax[i * k + col]));
        }
    }
    Some((x, res))
}

fn csub_c(a: C, b: C) -> C {
    (a.0 - b.0, a.1 - b.1)
}

/// Direct `||b - A x||^2` column sums for a host solution `x` (n x k row-major).
fn direct_residual_sums(a_q: &[C], b_q: &[C], x: &[C], m: usize, n: usize, k: usize) -> Vec<f64> {
    let ax = matvec_c(a_q, x, m, n, k);
    let mut res = vec![0.0; k];
    for i in 0..m {
        for col in 0..k {
            res[col] += cnorm2(csub_c(b_q[i * k + col], ax[i * k + col]));
        }
    }
    res
}

fn eps_of<D: ProbeDtype>() -> f64 {
    D::EPS
}

/* #endregion */

/* #region A7 run */

pub fn run(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    rep.begin("A7-NEAR-CONSISTENT");
    let mut tsv_rows: Vec<String> = Vec::new();
    let mut worst_bound_ratio = 0.0f64;
    let mut worst_floor_ratio = 0.0f64;
    near_all_dtypes::<F32Dtype>(rep, &mut tsv_rows, &mut worst_bound_ratio, &mut worst_floor_ratio)?;
    near_all_dtypes::<F64Dtype>(rep, &mut tsv_rows, &mut worst_bound_ratio, &mut worst_floor_ratio)?;
    near_all_dtypes::<C32Dtype>(rep, &mut tsv_rows, &mut worst_bound_ratio, &mut worst_floor_ratio)?;
    near_all_dtypes::<C64Dtype>(rep, &mut tsv_rows, &mut worst_bound_ratio, &mut worst_floor_ratio)?;
    rep.note(&format!(
        "near-consistent total max bound ratio={worst_bound_ratio:.3e}, alpha=0 res_got/floor max ratio={worst_floor_ratio:.3e} (F=64*m*eps^2*||b||^2)"
    ));
    rep.note("A7 alpha=0 consistent case: Q4 requires res_got finite/nonnegative and res_got <= F=64*m*eps^2*||b||^2; that floor is gated on every alpha=0 cell in addition to the general Q4 bound (which is gated for all alpha). Quantization leaves alpha=0 res_true zero or tiny rather than exactly zero; res_true and alpha0_consistent_floor_ok (res_true<=F and res_got<=F) are logged as diagnostics, and max_floor_ratio is the observed res_got/F.");
    std::fs::create_dir_all("data")?;
    let mut payload = String::from(
        "# columns: dtype\torder\tform\talpha\tm\tn\tk\talpha_realized\tres_true\tres_got\tx_got\tA_q\tb_q\n",
    );
    for row in &tsv_rows {
        payload.push_str(row);
        payload.push('\n');
    }
    std::fs::write("data/p1-near-consistent.tsv", payload)?;
    rep.note("dumped near-consistent quantized fixtures to data/p1-near-consistent.tsv for CPU GELSD diagnostic");
    rep.section_counts("A7-NEAR-CONSISTENT");

    rep.begin("A7-N0-DIRECT-SUM-BOUND");
    n0_all_dtypes::<F32Dtype>(rep)?;
    n0_all_dtypes::<F64Dtype>(rep)?;
    n0_all_dtypes::<C32Dtype>(rep)?;
    n0_all_dtypes::<C64Dtype>(rep)?;
    rep.section_counts("A7-N0-DIRECT-SUM-BOUND");
    Ok(())
}

fn near_all_dtypes<D: ProbeDtype>(
    rep: &mut Report,
    tsv_rows: &mut Vec<String>,
    worst_bound_ratio: &mut f64,
    worst_floor_ratio: &mut f64,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let alphas: &[f64] = if D::LABEL.contains("64") { &[0.0, 1e-8, 1e-4, 1e-2] } else { &[0.0, 1e-4, 1e-2] };
    let (m, n) = (8usize, 4usize);
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        for &alpha in alphas {
            for is_vec in [false, true] {
                let k = if is_vec { 1 } else { 2 };
                let (a_ideal, b_ideal, alpha_realized) = near_ideal(m, n, k, alpha, D::IS_COMPLEX);
                let a_q = quantize::<D>(&a_ideal);
                let b_q = quantize::<D>(&b_ideal);
                let (x_ls, res_true) = match exact_ls_oracle(&a_q, &b_q, m, n, k) {
                    Some(v) => v,
                    None => {
                        rep.line(false, &format!("A7-near dtype={} order={} form={} alpha={alpha:e} oracle_singular", D::LABEL, super::order_name(order), if is_vec { "vector" } else { "matrix" }));
                        continue;
                    },
                };
                let b_shape = if is_vec { vec![m] } else { vec![m, k] };
                let plan = lstsq_plan(&[m, n], &b_shape, order, "lstsq")?;
                let mut a = upload_2d::<D>(&a_q, m, n, order, &dev).into_dim::<IxD>();
                let mut b = if is_vec {
                    upload_vec::<D>(&b_q, &dev).into_dim::<IxD>()
                } else {
                    upload_2d::<D>(&b_q, m, k, order, &dev).into_dim::<IxD>()
                };
                let out = match D::mirror(TensorReference::from(a.view_mut()), TensorReference::from(b.view()), None) {
                    Ok(o) => o,
                    Err(e) => {
                        rep.line(false, &format!("A7-near dtype={} order={} form={} alpha={alpha:e} mirror_err={e}", D::LABEL, super::order_name(order), if is_vec { "vector" } else { "matrix" }));
                        continue;
                    },
                };
                let shapes_ok = out.x.shape() == plan.x_shape(order).as_slice()
                    && out.s.shape() == plan.s_shape(order).as_slice()
                    && out.rank.shape() == plan.rank_shape().as_slice()
                    && out.residuals.shape() == plan.residual_shape(order).as_slice();
                let x_got: Vec<C> = host_flat(&out.x).iter().map(|v| D::parts_t(*v)).collect();
                let s_h: Vec<f64> = host_flat(&out.s).iter().map(|v| D::real_r(*v)).collect();
                let ranks = host_rank(&out.rank);
                let res_got: Vec<f64> = host_flat(&out.residuals).iter().map(|v| D::real_r(*v)).collect();
                let x_finite = x_got.iter().all(|v| v.0.is_finite() && v.1.is_finite());
                let s_finite = s_h.iter().all(|v| v.is_finite());
                let s_ordered = s_h.windows(2).all(|w| w[0] >= w[1]);
                let res_finite = res_got.iter().all(|v| v.is_finite()) && res_got.iter().all(|v| *v >= 0.0);

                let eps = eps_of::<D>();
                let mut ratios = Vec::new();
                let mut floor_ratios = Vec::new();
                let mut alpha0_floor_ok = true;
                let mut ok = shapes_ok && x_finite && s_finite && s_ordered && res_finite && ranks == vec![n] && res_got.len() == k;
                for col in 0..k {
                    let bnorm2: f64 = (0..m).map(|i| cnorm2(b_q[i * k + col])).sum();
                    let rt = res_true[col];
                    let rg = if col < res_got.len() { res_got[col] } else { f64::NAN };
                    let bound = 8.0 * eps * (m as f64).sqrt() * bnorm2.sqrt() * rt.sqrt() + 64.0 * m as f64 * eps * eps * bnorm2;
                    let ratio = if bound > 0.0 { (rg - rt).abs() / bound } else { 0.0 };
                    ratios.push(ratio);
                    *worst_bound_ratio = worst_bound_ratio.max(ratio);
                    if alpha == 0.0 {
                        let floor = 64.0 * m as f64 * eps * eps * bnorm2;
                        let fr = if floor > 0.0 { rg / floor } else { 0.0 };
                        floor_ratios.push(fr);
                        *worst_floor_ratio = worst_floor_ratio.max(fr);
                        // Q4 alpha=0 consistent-case floor: res_got <= F.
                        // Quantization leaves res_true zero or tiny; it is
                        // logged, not assumed exactly zero.
                        alpha0_floor_ok &= rt <= floor && rg <= floor;
                        if !(rg <= floor) {
                            ok = false;
                        }
                    }
                    if !(ratio <= 1.0) || !(rg >= 0.0) || !rg.is_finite() {
                        ok = false;
                    }
                    let _ = x_ls.len();
                }
                let res_direct = direct_residual_sums(&a_q, &b_q, &x_got, m, n, k);
                let direct_rel = res_direct
                    .iter()
                    .zip(&res_true)
                    .map(|(g, t)| if *t > 0.0 { (g - t).abs() / t } else { g.abs() })
                    .fold(0.0f64, f64::max);
                let max_ratio = ratios.iter().copied().fold(0.0f64, f64::max);
                let max_floor = floor_ratios.iter().copied().fold(0.0f64, f64::max);
                let floor_note = if alpha == 0.0 {
                    format!("alpha0_consistent_floor_ok={alpha0_floor_ok}")
                } else {
                    "alpha0_consistent_floor_ok=n/a".to_string()
                };
                rep.line(
                    ok,
                    &format!(
                        "A7-near dtype={} order={} form={} alpha={alpha:.0e} alpha_realized={alpha_realized:.3e} shapes_ok={shapes_ok} rank={ranks:?} res_true={res_true:?} res_got={res_got:?} max_bound_ratio={max_ratio:.3e} max_floor_ratio={max_floor:.3e} {floor_note} res_direct_rel={direct_rel:.3e}",
                        D::LABEL,
                        super::order_name(order),
                        if is_vec { "vector" } else { "matrix" }
                    ),
                );
                // Dump for Python CPU GELSD diagnostic.
                let cstr = |v: &[C]| v.iter().map(|c| format!("{:.17e},{:.17e}", c.0, c.1)).collect::<Vec<_>>().join(" ");
                let fstr = |v: &[f64]| v.iter().map(|x| format!("{:.17e}", x)).collect::<Vec<_>>().join(" ");
                tsv_rows.push(format!(
                    "{}\t{}\t{}\t{:.17e}\t{}\t{}\t{}\t{:.17e}\t{}\t{}\t{}\t{}\t{}",
                    D::LABEL,
                    super::order_name(order),
                    if is_vec { "vector" } else { "matrix" },
                    alpha,
                    m,
                    n,
                    k,
                    alpha_realized,
                    fstr(&res_true),
                    fstr(&res_got),
                    cstr(&x_got),
                    cstr(&a_q),
                    cstr(&b_q)
                ));
            }
        }
    }
    Ok(())
}

fn n0_all_dtypes<D: ProbeDtype>(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let eps = eps_of::<D>();
    let (m, n) = (4usize, 0usize);
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        // matrix b, padded (sentinel padding) and vector b strided/offset
        for (is_vec, k) in [(false, 2usize), (true, 1usize)] {
            let mut ratios: Vec<f64> = Vec::new();
            let f = fixture_k("", m, n, k, 1.0, D::EPS, Kind::Full, Nonfinite::None, D::IS_COMPLEX);
            let b_q: Vec<C> = quantize::<D>(&f.b);
            let b_shape = if is_vec { vec![m] } else { vec![m, k] };
            let plan = lstsq_plan(&[m, n], &b_shape, order, "lstsq")?;
            let mut a = upload_2d::<D>(&f.a, m, n, order, &dev).into_dim::<IxD>();
            let (b, b_raw_saved) = if is_vec {
                // 1-D strided view: offset 1, stride 2 in a 2*m buffer
                let sentinel = sentinel::<D>();
                let mut raw_vals = vec![sentinel; 2 * m];
                for i in 0..m {
                    raw_vals[2 * i + 1] = D::make_t(b_q[i]);
                }
                let raw_t: Vec<D::T> = raw_vals;
                let layout = Layout::<Ix1>::new([m], [2isize], 1).rstsr_unwrap();
                let b_t = rt::asarray((raw_t.clone(), layout, &dev)).into_dim::<Ix1>();
                let saved = mirror::host_raw(&b_t);
                let b_dyn = b_t.into_dim::<IxD>();
                (b_dyn, saved)
            } else {
                let ld = match order {
                    RowMajor => k + 4,
                    ColMajor => m + 4,
                };
                let (b_pad, _expected_raw, _mask) = make_padded::<D>(&b_q, &[m, k], order, ld, &dev);
                let saved = mirror::host_raw(&b_pad);
                (b_pad.into_dim::<IxD>(), saved)
            };
            let mut b = b;
            let out = D::mirror(TensorReference::from(a.view_mut()), TensorReference::from(b.view()), None)?;
            let unchanged = mirror::host_raw(&b) == b_raw_saved;
            let shapes_ok = out.x.shape() == plan.x_shape(order).as_slice()
                && out.s.shape() == plan.s_shape(order).as_slice()
                && out.rank.shape() == plan.rank_shape().as_slice()
                && out.residuals.shape() == plan.residual_shape(order).as_slice();
            let res_got: Vec<f64> = host_flat(&out.residuals).iter().map(|v| D::real_r(*v)).collect();
            let ranks = host_rank(&out.rank);
            let mut cell_ok = shapes_ok && unchanged && ranks == vec![0] && res_got.len() == k;
            // oracle: column sums of |b_q|^2
            let res_true: Vec<f64> = (0..k)
                .map(|col| (0..m).map(|i| cnorm2(b_q[i * k + col])).sum::<f64>())
                .collect();
            for col in 0..k {
                let rt = res_true[col];
                let rg = if col < res_got.len() { res_got[col] } else { f64::NAN };
                let bound = 8.0 * m as f64 * eps * rt;
                let ratio = if bound > 0.0 { (rg - rt).abs() / bound } else { 0.0 };
                ratios.push(ratio);
                if !(ratio <= 1.0) || !rg.is_finite() {
                    cell_ok = false;
                }
            }
            rep.line(
                cell_ok,
                &format!(
                    "A7-n0 dtype={} order={} form={} expanded_n0_direct_sum_bound={} bound_ratios={:?} shapes_ok={shapes_ok} b_unchanged={unchanged} ranks={ranks:?} res_true={res_true:?} res_got={res_got:?}",
                    D::LABEL,
                    super::order_name(order),
                    if is_vec { "vector-strided" } else { "matrix-padded" },
                    cell_ok,
                    ratios,
                ),
            );
        }
        // k=0 matrix: residual empty
        let f = fixture_k("", m, n, 0, 1.0, D::EPS, Kind::Full, Nonfinite::None, D::IS_COMPLEX);
        let a = upload_2d::<D>(&f.a, m, n, order, &dev);
        let b_shape = vec![m, 0];
        let plan = lstsq_plan(&[m, n], &b_shape, order, "lstsq")?;
        let b = upload_2d::<D>(&f.b, m, 0, order, &dev);
        let mut a_dyn = a.into_dim::<IxD>();
        let mut b_dyn = b.into_dim::<IxD>();
        let out = D::mirror(TensorReference::from(a_dyn.view_mut()), TensorReference::from(b_dyn.view()), None)?;
        let shapes_ok = out.residuals.shape() == plan.residual_shape(order).as_slice();
        let res_empty = host_flat(&out.residuals).is_empty();
        let rank0 = host_rank(&out.rank) == vec![0];
        let ok = shapes_ok && res_empty && rank0;
        rep.line(
            ok,
            &format!(
                "A7-n0 dtype={} order={} form=matrix-k0 residual_empty={res_empty} shapes_ok={shapes_ok} rank0={rank0}",
                D::LABEL,
                super::order_name(order)
            ),
        );
    }
    Ok(())
}

/* #endregion */

/* #region negative control (separate mode) */

pub fn run_negative_control() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut log = String::new();
    writeln!(log, "A7 negative control: projection residual with z_scaled = z_raw / s (wrong) vs unscaled z_raw (correct)")?;
    writeln!(log, "host computation from direct GESVD factors and quantized b; not part of Gate A")?;
    writeln!(log, "dtype\torder\tform\talpha\tres_true\tres_correct\tres_wrong\twrong_bound_ratio\tcorrect_bound_ratio")?;
    let (m, n) = (8usize, 4usize);
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        negctl_dtype::<F32Dtype>(&mut log, &dev, order)?;
        negctl_dtype::<F64Dtype>(&mut log, &dev, order)?;
        negctl_dtype::<C32Dtype>(&mut log, &dev, order)?;
        negctl_dtype::<C64Dtype>(&mut log, &dev, order)?;
    }
    print!("{log}");
    Ok(())
}

fn negctl_dtype<D: ProbeDtype>(log: &mut String, dev: &DeviceCuda, order: FlagOrder) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let alphas: &[f64] = if D::LABEL.contains("64") { &[0.0, 1e-8, 1e-2] } else { &[0.0, 1e-4, 1e-2] };
    let (m, n) = (8usize, 4usize);
    let k = 2usize;
    let eps = D::EPS;
    for &alpha in alphas {
        let (a_ideal, b_ideal, _) = near_ideal(m, n, k, alpha, D::IS_COMPLEX);
        let a_q = quantize::<D>(&a_ideal);
        let b_q = quantize::<D>(&b_ideal);
        let (_x_ls, res_true) = match exact_ls_oracle(&a_q, &b_q, m, n, k) {
            Some(v) => v,
            None => continue,
        };
        // direct GESVD on the ideal fixture (quantization applied by upload)
        let fx = fixture_k("", m, n, k, 1.0, D::EPS, Kind::Full, Nonfinite::None, D::IS_COMPLEX);
        // gesvd_check uses f.a; replace with near A for this call
        let mut near_f = fx;
        near_f.a = a_ideal.clone();
        let gc = D::gesvd_check(dev, &near_f, order)?;
        let r = m.min(n);
        // host factors: U (m x r), s (r), VT (r x n)
        let mut res_correct = vec![0.0; k];
        let mut res_wrong = vec![0.0; k];
        for col in 0..k {
            let mut z_raw = vec![(0.0, 0.0); r];
            for i in 0..r {
                let mut v = (0.0, 0.0);
                for row in 0..m {
                    v = cadd(v, cmul(rstsr_conj(gc.u[row * r + i]), b_q[row * k + col]));
                }
                z_raw[i] = v;
            }
            // correct: r = b - U_n z_raw
            for row in 0..m {
                let mut proj = (0.0, 0.0);
                for i in 0..r {
                    proj = cadd(proj, cmul(gc.u[row * r + i], z_raw[i]));
                }
                res_correct[col] += cnorm2(csub_c(b_q[row * k + col], proj));
            }
            // wrong: treat z_scaled = z_raw/s as if it were z_raw
            let z_scaled: Vec<C> = (0..r).map(|i| cdiv(z_raw[i], (gc.s[i], 0.0))).collect();
            for row in 0..m {
                let mut proj = (0.0, 0.0);
                for i in 0..r {
                    proj = cadd(proj, cmul(gc.u[row * r + i], z_scaled[i]));
                }
                res_wrong[col] += cnorm2(csub_c(b_q[row * k + col], proj));
            }
        }
        for col in 0..k {
            let bnorm2: f64 = (0..m).map(|i| cnorm2(b_q[i * k + col])).sum();
            let rt = res_true[col];
            let bound = 8.0 * eps * (m as f64).sqrt() * bnorm2.sqrt() * rt.sqrt() + 64.0 * m as f64 * eps * eps * bnorm2;
            let rc = res_correct[col];
            let rw = res_wrong[col];
            writeln!(
                log,
                "{} {} matrix alpha={alpha:.0e} col={col} res_true={rt:.6e} res_correct={rc:.6e} res_wrong={rw:.6e} wrong_bound_ratio={:.3e} correct_bound_ratio={:.3e}",
                D::LABEL,
                super::order_name(order),
                if bound > 0.0 { (rw - rt).abs() / bound } else { 0.0 },
                if bound > 0.0 { (rc - rt).abs() / bound } else { 0.0 },
            )?;
        }
    }
    Ok(())
}

/* #endregion */

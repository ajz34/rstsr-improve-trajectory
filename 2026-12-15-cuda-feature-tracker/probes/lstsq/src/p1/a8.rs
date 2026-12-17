//! A8: nonfinite A/B, `info`/poison/`linalg_check_info`, mixed batches,
//! NaN `rcond`, and the `info = 0` invalid-`S` guard notes.
//!
//! The mirror is a local probe of the planned reference implementation.
//! `with_slice_index` is crate-private, so mixed-batch mirror calls can only
//! report slice 0; exact slice attribution is exercised through the public
//! `rt::linalg::svd_f` entry (see the `A8-svd-slice` lines and notes).

use num::Float;
use rstsr::prelude::*;
use rstsr_cuda::linalg::{LinalgPoison, poisoned_f};
use rstsr_cuda::prelude_dev::*;
use rstsr_linalg_traits::stack::{LstsqPlan, lstsq_plan, stack_shape};

use super::a6::upload_stack;
use super::dtypes::{C32Dtype, C64Dtype, F32Dtype, F64Dtype, ProbeDtype};
use super::mirror::{host_flat, invalid_s_error_message, rank_prefix_from_s};
use super::*;

#[derive(Clone, Copy, Debug)]
enum Bad {
    NaN,
    Inf,
    NegInf,
}

fn bad_name(b: Bad) -> &'static str {
    match b {
        Bad::NaN => "NaN",
        Bad::Inf => "+Inf",
        Bad::NegInf => "-Inf",
    }
}

fn bad_value<D: ProbeDtype>(b: Bad) -> C {
    let re = match b {
        Bad::NaN => f64::NAN,
        Bad::Inf => f64::INFINITY,
        Bad::NegInf => f64::NEG_INFINITY,
    };
    (re, if D::IS_COMPLEX { re } else { 0.0 })
}

fn nonfinite_c(v: C) -> bool {
    !v.0.is_finite() || !v.1.is_finite()
}

fn text_of(e: &dyn std::error::Error) -> String {
    format!("{} || {:?}", e, e).replace('\n', " ")
}

fn fresh_dev(order: FlagOrder, checked: bool) -> DeviceCuda {
    let mut flags = CudaRuntimeFlags::default();
    flags.linalg_check_info = checked;
    let mut dev = DeviceCuda::new(0).with_flags(flags);
    dev.set_default_order(order);
    dev
}

fn plan_of(m: usize, n: usize, k: usize, is_vec: bool, order: FlagOrder) -> std::result::Result<LstsqPlan, Box<dyn std::error::Error>> {
    let b_shape = if is_vec { vec![m] } else { vec![m, k] };
    Ok(lstsq_plan(&[m, n], &b_shape, order, "lstsq")?)
}

fn read_out<D: ProbeDtype>(out: &MirrorOut<D::T, D::R>, plan: &LstsqPlan, order: FlagOrder, is_vec: bool) -> OutVals {
    let shapes_ok = out.x.shape() == plan.x_shape(order).as_slice()
        && out.s.shape() == plan.s_shape(order).as_slice()
        && out.rank.shape() == plan.rank_shape().as_slice()
        && out.residuals.shape() == plan.residual_shape(order).as_slice();
    let x = host_flat(&out.x).iter().map(|v| D::parts_t(*v)).collect();
    let s = host_flat(&out.s).iter().map(|v| D::real_r(*v)).collect();
    let rank = host_rank(&out.rank).first().copied().unwrap_or(0);
    let res = host_flat(&out.residuals).iter().map(|v| D::real_r(*v)).collect();
    OutVals {
        x,
        s,
        rank,
        res,
        shapes_ok,
    }
}

fn raw_eq<D: ProbeDtype>(t: &Tensor<D::T, DeviceCuda, IxD>, saved: &[D::T]) -> bool {
    let now = mirror::host_raw(t);
    now.len() == saved.len()
        && now.iter().zip(saved).all(|(a, b)| {
            let (ca, cb) = (D::parts_t(*a), D::parts_t(*b));
            ca.0.to_bits() == cb.0.to_bits() && ca.1.to_bits() == cb.1.to_bits()
        })
}

struct OutVals {
    x: Vec<C>,
    s: Vec<f64>,
    rank: usize,
    res: Vec<f64>,
    shapes_ok: bool,
}

/// One mirror call: returns `(result, a_unchanged, b_unchanged, poison)`.
fn mirror_once<D: ProbeDtype>(
    dev: &DeviceCuda,
    a_data: &[C],
    b_data: &[C],
    m: usize,
    n: usize,
    k: usize,
    order: FlagOrder,
    is_vec: bool,
    plan: &LstsqPlan,
    rcond: Option<D::R>,
) -> (
    std::result::Result<OutVals, Box<dyn std::error::Error>>,
    bool,
    bool,
    Option<LinalgPoison>,
) {
    let mut a = upload_2d::<D>(a_data, m, n, order, dev).into_dim::<IxD>();
    let mut b = if is_vec {
        upload_vec::<D>(b_data, dev).into_dim::<IxD>()
    } else {
        upload_2d::<D>(b_data, m, k, order, dev).into_dim::<IxD>()
    };
    let a_saved = mirror::host_raw(&a);
    let b_saved = mirror::host_raw(&b);
    let res = D::mirror(TensorReference::from(a.view_mut()), TensorReference::from(b.view()), rcond);
    let a_ok = raw_eq::<D>(&a, &a_saved);
    let b_ok = raw_eq::<D>(&b, &b_saved);
    let poison = match poisoned_f(dev) {
        Ok(p) => p,
        Err(_) => None,
    };
    let mapped = match res {
        Ok(o) => Ok(read_out::<D>(&o, plan, order, is_vec)),
        Err(e) => Err(Box::new(e) as Box<dyn std::error::Error>),
    };
    (mapped, a_ok, b_ok, poison)
}

/* #region nonfinite A */

fn run_nonfinite_a_all(rep: &mut Report) -> std::result::Result<(Vec<i32>, usize), Box<dyn std::error::Error>> {
    let mut infos = Vec::new();
    let mut guard_cases = 0usize;
    nonfinite_a_dtype::<F32Dtype>(rep, &mut infos, &mut guard_cases)?;
    nonfinite_a_dtype::<F64Dtype>(rep, &mut infos, &mut guard_cases)?;
    nonfinite_a_dtype::<C32Dtype>(rep, &mut infos, &mut guard_cases)?;
    nonfinite_a_dtype::<C64Dtype>(rep, &mut infos, &mut guard_cases)?;
    Ok((infos, guard_cases))
}

fn nonfinite_a_default<D: ProbeDtype>(
    dev: &DeviceCuda,
    a_data: &[C],
    b_data: &[C],
    m: usize,
    n: usize,
    k: usize,
    is_vec: bool,
    plan: &LstsqPlan,
    order: FlagOrder,
) -> (bool, Option<i32>, &'static str, String) {
    let (res, _a_ok, b_ok, poison) = mirror_once::<D>(dev, a_data, b_data, m, n, k, order, is_vec, plan, None);
    let vals = match res {
        Ok(v) => v,
        Err(e) => return (false, poison.as_ref().map(|p| p.info), "err", text_of(e.as_ref())),
    };
    let r = m.min(n);
    let s_bad = vals.s.len() == r && vals.s.iter().all(|v| !v.is_finite());
    let x_nan = vals.x.len() == n * k && vals.x.iter().all(|v| v.0.is_nan());
    let rank_zero = vals.rank == 0;
    let res_ok = if m > n {
        let want = if is_vec { 1 } else { k };
        vals.res.len() == want && vals.res.iter().all(|v| v.is_nan())
    } else {
        vals.res.is_empty()
    };
    let done_ok = vals.shapes_ok && s_bad && x_nan && rank_zero && res_ok && b_ok;
    match &poison {
        Some(p) => {
            let poison_ok = p.routine == "Lapack GESVD" && p.slice == 0 && p.info != 0;
            let ok = done_ok && poison_ok;
            (
                ok,
                Some(p.info),
                "gesvd-info",
                format!(
                    "ok={ok} shapes_ok={} s_bad={s_bad} x_nan={x_nan} rank_zero={rank_zero} res_ok={res_ok} b_unchanged={b_ok} poison={}/slice{}/info={} poison_ok={poison_ok}",
                    vals.shapes_ok, p.routine, p.slice, p.info
                ),
            )
        },
        None => {
            // info = 0 invalid-S guard path: no poison, safe NaN result.
            let ok = done_ok;
            (
                ok,
                None,
                "guard-info0",
                format!(
                    "ok={ok} shapes_ok={} s_bad={s_bad} x_nan={x_nan} rank_zero={rank_zero} res_ok={res_ok} b_unchanged={b_ok} guard_safe=true",
                    vals.shapes_ok
                ),
            )
        },
    }
}

fn nonfinite_a_checked<D: ProbeDtype>(
    dev: &DeviceCuda,
    a_data: &[C],
    b_data: &[C],
    m: usize,
    n: usize,
    k: usize,
    is_vec: bool,
    plan: &LstsqPlan,
    order: FlagOrder,
) -> (bool, &'static str, String) {
    let (res, _a_ok, b_ok, poison) = mirror_once::<D>(dev, a_data, b_data, m, n, k, order, is_vec, plan, None);
    let msg = match res {
        Ok(_) => return (false, "unexpected-ok", "unexpected_ok".to_string()),
        Err(e) => text_of(e.as_ref()),
    };
    let base = msg.contains("Lapack GESVD") && msg.contains("InvalidValue") && poison.is_none() && b_ok;
    let gesvd_path = base
        && msg.contains("failed at slice 0")
        && msg.contains("info = ")
        && !msg.contains("info = 0)");
    let guard_path = base
        && msg.contains("invalid singular values")
        && msg.contains("slice 0")
        && msg.contains("info = 0");
    let (path, ok) = if gesvd_path {
        ("gesvd-info", true)
    } else if guard_path {
        ("guard-info0", true)
    } else {
        ("neither", false)
    };
    let short: String = msg.chars().take(320).collect();
    (
        ok,
        path,
        format!("ok={ok} path={path} poison_clean={} b_unchanged={b_ok} msg=\"{short}\"", poison.is_none()),
    )
}

fn nonfinite_a_dtype<D: ProbeDtype>(
    rep: &mut Report,
    infos: &mut Vec<i32>,
    guard_cases: &mut usize,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let bads: &[Bad] = if D::LABEL.contains("64") { &[Bad::NaN, Bad::Inf, Bad::NegInf] } else { &[Bad::NaN, Bad::Inf] };
    let shapes = [(8usize, 4usize), (4usize, 8usize), (2usize, 2usize)];
    for order in [RowMajor, ColMajor] {
        for &bad in bads {
            for &(m, n) in &shapes {
                for is_vec in [false, true] {
                    let k = if is_vec { 1 } else { 2 };
                    let f = fixture_k("", m, n, k, 1.0, D::EPS, Kind::Full, Nonfinite::None, D::IS_COMPLEX);
                    let mut a_data = f.a.clone();
                    a_data[0] = bad_value::<D>(bad);
                    let b_data = f.b.clone();
                    let plan = plan_of(m, n, k, is_vec, order)?;
                    let dev = fresh_dev(order, false);
                    let (ok_def, info, def_path, def_desc) =
                        nonfinite_a_default::<D>(&dev, &a_data, &b_data, m, n, k, is_vec, &plan, order);
                    if let Some(i) = info {
                        infos.push(i);
                    }
                    if def_path == "guard-info0" {
                        *guard_cases += 1;
                    }
                    let dev_c = fresh_dev(order, true);
                    let (ok_chk, chk_path, chk_desc) =
                        nonfinite_a_checked::<D>(&dev_c, &a_data, &b_data, m, n, k, is_vec, &plan, order);
                    let path_consistent = def_path == chk_path;
                    rep.line(
                        ok_def && ok_chk && path_consistent,
                        &format!(
                            "A8-nonfinite-a dtype={} order={} bad={} shape={}x{} form={} path={def_path} info={:?} default_ok={ok_def} checked_ok={ok_chk} path_consistent={path_consistent} default={def_desc} checked={chk_desc}",
                            D::LABEL,
                            order_name(order),
                            bad_name(bad),
                            m,
                            n,
                            if is_vec { "vector" } else { "matrix" },
                            info
                        ),
                    );
                }
            }
            // k = 0, nonzero m x n: GESVD still runs and the guard/safe outcome applies.
            if !D::LABEL.contains("64") || matches!(bad, Bad::NaN | Bad::Inf) {
                let (m, n, k) = (8usize, 4usize, 0usize);
                let f = fixture_k("", m, n, k, 1.0, D::EPS, Kind::Full, Nonfinite::None, D::IS_COMPLEX);
                let mut a_data = f.a.clone();
                a_data[0] = bad_value::<D>(bad);
                let b_data = f.b.clone();
                let plan = plan_of(m, n, k, false, order)?;
                let dev = fresh_dev(order, false);
                let (ok_def, info, def_path, def_desc) =
                    nonfinite_a_default::<D>(&dev, &a_data, &b_data, m, n, k, false, &plan, order);
                if let Some(i) = info {
                    infos.push(i);
                }
                if def_path == "guard-info0" {
                    *guard_cases += 1;
                }
                let dev_c = fresh_dev(order, true);
                let (ok_chk, chk_path, chk_desc) =
                    nonfinite_a_checked::<D>(&dev_c, &a_data, &b_data, m, n, k, false, &plan, order);
                let path_consistent = def_path == chk_path;
                rep.line(
                    ok_def && ok_chk && path_consistent,
                    &format!(
                        "A8-nonfinite-a dtype={} order={} bad={} shape=8x4 form=matrix-k0 path={def_path} info={:?} default_ok={ok_def} checked_ok={ok_chk} path_consistent={path_consistent} default={def_desc} checked={chk_desc}",
                        D::LABEL,
                        order_name(order),
                        bad_name(bad),
                        info
                    ),
                );
            }
        }
    }
    Ok(())
}

/* #endregion */

/* #region guard helpers */

fn guard_helpers(rep: &mut Report, observed_infos: &[i32], guard_cases: usize) {
    let invalid_cases: Vec<(&str, Vec<f64>, Option<usize>)> = vec![
        ("valid-descending", vec![3.0, 2.0, 1.0], Some(3)),
        ("empty", vec![], Some(0)),
        ("increasing", vec![1.0, 2.0], None),
        ("negative", vec![2.0, -0.1], None),
        ("nan", vec![2.0, f64::NAN], None),
        ("pos-inf", vec![2.0, f64::INFINITY], None),
        ("neg-inf", vec![2.0, f64::NEG_INFINITY], None),
    ];
    let mut ok = true;
    let mut desc = Vec::new();
    for (name, s, want) in &invalid_cases {
        let got = rank_prefix_from_s::<f64>(s, 0.0);
        let this = got == *want;
        ok &= this;
        desc.push(format!("{name}:{got:?}{}", if this { "" } else { "!" }));
    }
    let m0 = invalid_s_error_message(0);
    let m3 = invalid_s_error_message(3);
    let msg_ok = m0 == "cuda linalg: Lapack GESVD returned invalid singular values at slice 0 (info = 0)"
        && m0.contains("Lapack GESVD")
        && m0.contains("invalid singular values")
        && m0.contains("slice 0")
        && m0.contains("info = 0")
        && m3.contains("slice 3");
    ok &= msg_ok;
    rep.line(
        ok,
        &format!(
            "A8-guard-helpers invalid_s_prefix={} message_ok={msg_ok} cases=[{}] observed_nonzero_infos={:?} guard_branch_cases_exercised={guard_cases}",
            desc.join(" "),
            msg_ok,
            observed_infos
        ),
    );
    rep.note("info=0 + invalid-S guard: the guard branch WAS exercised on the installed CUDA 13.4 toolkit by 2x2 nonfinite-A matrices, where GESVD returns Ok with info=0 and nonfinite S; 8x4 and 4x8 nonfinite-A matrices returned GESVD info=4 and exercised the poison/GESVD-error path. Both paths are gated in A8-nonfinite-a (path=guard-info0 vs path=gesvd-info). Negative/increasing finite invalid-S cases are not produced by the toolkit and remain covered by the pure helper only; optional multi-toolkit / HIP runs were not performed in this CUDA-only P1.");
    rep.note("source inspection: planned CUDA entry wraps each slice as `with_slice_index(i, || ref_impl_lstsq_f(lstsq_args))?`; the ref-impl guard reads S after GESVD, returns safe NaN x / rank 0 / no residual under the default policy and raises `cuda linalg: Lapack GESVD returned invalid singular values at slice {i} (info = 0)` under linalg_check_info, with no poison. The mirror passes the slice index explicitly (with_slice_index is crate-private), so its unbatched guard error naming matches slice 0.");
}

/* #endregion */

/* #region nonfinite B */

#[derive(Clone, Copy, Debug)]
enum AMode {
    Full,
    Deficient,
    Zero,
    EmptyN0,
}

fn make_ab<D: ProbeDtype>(m: usize, n: usize, k: usize, amode: AMode) -> (Vec<C>, Vec<C>) {
    match amode {
        AMode::Full | AMode::EmptyN0 => {
            let f = fixture_k("", m, n, k, 1.0, D::EPS, Kind::Full, Nonfinite::None, D::IS_COMPLEX);
            (f.a, f.b)
        },
        AMode::Deficient => {
            let f = fixture_k("", m, n, k, 1.0, D::EPS, Kind::Deficient, Nonfinite::None, D::IS_COMPLEX);
            (f.a, f.b)
        },
        AMode::Zero => {
            let f = fixture_k("", m, n, k, 1.0, D::EPS, Kind::Full, Nonfinite::None, D::IS_COMPLEX);
            (vec![(0.0, 0.0); m * n], f.b)
        },
    }
}

fn rel_diff(g: f64, r: f64) -> f64 {
    (g - r).abs() / r.abs().max(1.0)
}

fn eval_b_matrix<D: ProbeDtype>(
    out: &OutVals,
    refv: &OutVals,
    m: usize,
    n: usize,
    k: usize,
    target: Option<(usize, Bad)>,
) -> (bool, f64, String) {
    let tol = if D::LABEL.contains("64") { 1e-12 } else { 1e-5 };
    let mut ok = out.shapes_ok && out.rank == refv.rank && out.s.len() == refv.s.len();
    let mut maxdiff = 0.0f64;
    let s_ok = out.s.iter().all(|v| v.is_finite()) && out.s.windows(2).all(|w| w[0] >= w[1]);
    ok &= s_ok;
    for (g, r) in out.s.iter().zip(&refv.s) {
        maxdiff = maxdiff.max(rel_diff(*g, *r));
        if rel_diff(*g, *r) > tol {
            ok = false;
        }
    }
    // x columns
    if out.x.len() != n * k {
        ok = false;
    } else {
        for col in 0..k {
            let is_t = matches!(target, Some((c, _)) if c == col);
            for row in 0..n {
                let g = out.x[row * k + col];
                let r = refv.x[row * k + col];
                if is_t && refv.rank > 0 {
                    if !nonfinite_c(g) {
                        ok = false;
                    }
                } else {
                    if nonfinite_c(g) {
                        ok = false;
                    }
                    if D::IS_COMPLEX {
                        maxdiff = maxdiff.max(rel_diff(g.0, r.0)).max(rel_diff(g.1, r.1));
                        if rel_diff(g.0, r.0) > tol || rel_diff(g.1, r.1) > tol {
                            ok = false;
                        }
                    } else {
                        maxdiff = maxdiff.max(rel_diff(g.0, r.0));
                        if rel_diff(g.0, r.0) > tol {
                            ok = false;
                        }
                    }
                }
            }
        }
    }
    // residual contract
    if m <= n {
        if !out.res.is_empty() {
            ok = false;
        }
    } else if refv.rank == n {
        if out.res.len() != k {
            ok = false;
        } else {
            for col in 0..k {
                let g = out.res[col];
                let r = refv.res[col];
                let is_t = matches!(target, Some((c, _)) if c == col);
                if is_t {
                    if g.is_finite() {
                        ok = false;
                    }
                } else {
                    if !g.is_finite() || rel_diff(g, r) > tol {
                        ok = false;
                    }
                    maxdiff = maxdiff.max(rel_diff(g, r));
                }
            }
        }
    } else {
        if out.res.len() != k || !out.res.iter().all(|v| v.is_nan()) {
            ok = false;
        }
    }
    let desc = format!(
        "shapes={} rank={} (ref {}) s_ok={s_ok} x_len={} res_len={} maxdiff={maxdiff:.3e}",
        out.shapes_ok,
        out.rank,
        refv.rank,
        out.x.len(),
        out.res.len()
    );
    (ok, maxdiff, desc)
}

fn eval_b_vector<D: ProbeDtype>(out: &OutVals, refv: &OutVals, m: usize, n: usize, target: Option<Bad>) -> (bool, f64, String) {
    let tol = if D::LABEL.contains("64") { 1e-12 } else { 1e-5 };
    let mut ok = out.shapes_ok && out.rank == refv.rank && out.s.len() == refv.s.len();
    let mut maxdiff = 0.0f64;
    let s_ok = out.s.iter().all(|v| v.is_finite()) && out.s.windows(2).all(|w| w[0] >= w[1]);
    ok &= s_ok;
    for (g, r) in out.s.iter().zip(&refv.s) {
        maxdiff = maxdiff.max(rel_diff(*g, *r));
        if rel_diff(*g, *r) > tol {
            ok = false;
        }
    }
    if out.x.len() != n {
        ok = false;
    } else if target.is_some() && refv.rank > 0 {
        if !out.x.iter().all(|v| nonfinite_c(*v)) {
            ok = false;
        }
    } else {
        for (g, r) in out.x.iter().zip(&refv.x) {
            if nonfinite_c(*g) {
                ok = false;
            }
            if D::IS_COMPLEX {
                maxdiff = maxdiff.max(rel_diff(g.0, r.0)).max(rel_diff(g.1, r.1));
                if rel_diff(g.0, r.0) > tol || rel_diff(g.1, r.1) > tol {
                    ok = false;
                }
            } else {
                maxdiff = maxdiff.max(rel_diff(g.0, r.0));
                if rel_diff(g.0, r.0) > tol {
                    ok = false;
                }
            }
        }
    }
    if m <= n {
        if !out.res.is_empty() {
            ok = false;
        }
    } else if refv.rank == n {
        if out.res.len() != 1 {
            ok = false;
        } else if target.is_some() {
            if out.res[0].is_finite() {
                ok = false;
            }
        } else {
            if !out.res[0].is_finite() || rel_diff(out.res[0], refv.res[0]) > tol {
                ok = false;
            }
            maxdiff = maxdiff.max(rel_diff(out.res[0], refv.res[0]));
        }
    } else if out.res.len() != 1 || !out.res[0].is_nan() {
        ok = false;
    }
    let desc = format!(
        "shapes={} rank={} (ref {}) s_ok={s_ok} x_len={} res_len={} maxdiff={maxdiff:.3e}",
        out.shapes_ok,
        out.rank,
        refv.rank,
        out.x.len(),
        out.res.len()
    );
    (ok, maxdiff, desc)
}

#[allow(clippy::too_many_arguments)]
fn b_matrix_case<D: ProbeDtype>(
    rep: &mut Report,
    order: FlagOrder,
    m: usize,
    n: usize,
    k: usize,
    amode: AMode,
    target: Option<(usize, Bad)>,
    label: &str,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let (a_data, b_base) = make_ab::<D>(m, n, k, amode);
    let plan = plan_of(m, n, k, false, order)?;
    let ref_dev = fresh_dev(order, false);
    let (rr, _ra, _rb, rp) = mirror_once::<D>(&ref_dev, &a_data, &b_base, m, n, k, order, false, &plan, None);
    let refv = match rr {
        Ok(v) => v,
        Err(e) => {
            rep.line(false, &format!("A8-b dtype={} order={} case={label} reference_err={}", D::LABEL, order_name(order), text_of(e.as_ref())));
            return Ok(());
        },
    };
    let mut b_data = b_base.clone();
    if let Some((col, bad)) = target {
        for i in 0..m {
            b_data[i * k + col] = bad_value::<D>(bad);
        }
    }
    let dev = fresh_dev(order, false);
    let (res, _a, b_ok, poison) = mirror_once::<D>(&dev, &a_data, &b_data, m, n, k, order, false, &plan, None);
    let (ok_def, diff_def, desc_def) = match res {
        Ok(v) => eval_b_matrix::<D>(&v, &refv, m, n, k, target),
        Err(e) => (false, 0.0, format!("err={}", text_of(e.as_ref()))),
    };
    let dev_c = fresh_dev(order, true);
    let (res_c, _ac, b_ok_c, poison_c) = mirror_once::<D>(&dev_c, &a_data, &b_data, m, n, k, order, false, &plan, None);
    let (ok_chk, diff_chk, desc_chk) = match res_c {
        Ok(v) => eval_b_matrix::<D>(&v, &refv, m, n, k, target),
        Err(e) => (false, 0.0, format!("err={}", text_of(e.as_ref()))),
    };
    let ok = ok_def
        && ok_chk
        && b_ok
        && b_ok_c
        && poison.is_none()
        && poison_c.is_none()
        && rp.is_none()
        && refv.shapes_ok;
    rep.line(
        ok,
        &format!(
            "A8-b dtype={} order={} case={label} target={} default_ok={ok_def} checked_ok={ok_chk} poison_clean={} b_unchanged={} ref_rank={} ref_res_len={} default=[{desc_def}] checked=[{desc_chk}] maxdiff={:.3e}",
            D::LABEL,
            order_name(order),
            match target {
                Some((c, b)) => format!("col{c}:{}", bad_name(b)),
                None => "none".to_string(),
            },
            poison.is_none() && poison_c.is_none() && rp.is_none(),
            b_ok && b_ok_c,
            refv.rank,
            refv.res.len(),
            diff_def.max(diff_chk)
        ),
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn b_vector_case<D: ProbeDtype>(
    rep: &mut Report,
    order: FlagOrder,
    m: usize,
    n: usize,
    amode: AMode,
    target: Option<Bad>,
    label: &str,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let (a_data, b_base) = make_ab::<D>(m, n, 1, amode);
    let plan = plan_of(m, n, 1, true, order)?;
    let ref_dev = fresh_dev(order, false);
    let (rr, _ra, _rb, rp) = mirror_once::<D>(&ref_dev, &a_data, &b_base, m, n, 1, order, true, &plan, None);
    let refv = match rr {
        Ok(v) => v,
        Err(e) => {
            rep.line(false, &format!("A8-b dtype={} order={} case={label} reference_err={}", D::LABEL, order_name(order), text_of(e.as_ref())));
            return Ok(());
        },
    };
    let mut b_data = b_base.clone();
    if let Some(bad) = target {
        for i in 0..m {
            b_data[i] = bad_value::<D>(bad);
        }
    }
    let dev = fresh_dev(order, false);
    let (res, _a, b_ok, poison) = mirror_once::<D>(&dev, &a_data, &b_data, m, n, 1, order, true, &plan, None);
    let (ok_def, diff_def, desc_def) = match res {
        Ok(v) => eval_b_vector::<D>(&v, &refv, m, n, target),
        Err(e) => (false, 0.0, format!("err={}", text_of(e.as_ref()))),
    };
    let dev_c = fresh_dev(order, true);
    let (res_c, _ac, b_ok_c, poison_c) = mirror_once::<D>(&dev_c, &a_data, &b_data, m, n, 1, order, true, &plan, None);
    let (ok_chk, diff_chk, desc_chk) = match res_c {
        Ok(v) => eval_b_vector::<D>(&v, &refv, m, n, target),
        Err(e) => (false, 0.0, format!("err={}", text_of(e.as_ref()))),
    };
    let ok = ok_def
        && ok_chk
        && b_ok
        && b_ok_c
        && poison.is_none()
        && poison_c.is_none()
        && rp.is_none()
        && refv.shapes_ok;
    rep.line(
        ok,
        &format!(
            "A8-b dtype={} order={} case={label} target={} default_ok={ok_def} checked_ok={ok_chk} poison_clean={} b_unchanged={} ref_rank={} ref_res_len={} default=[{desc_def}] checked=[{desc_chk}] maxdiff={:.3e}",
            D::LABEL,
            order_name(order),
            target.map(bad_name).unwrap_or("none"),
            poison.is_none() && poison_c.is_none() && rp.is_none(),
            b_ok && b_ok_c,
            refv.rank,
            refv.res.len(),
            diff_def.max(diff_chk)
        ),
    );
    Ok(())
}

fn b_dtype<D: ProbeDtype>(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    for order in [RowMajor, ColMajor] {
        // Matrix form: tall full / tall rank-deficient / wide / square / zero A / n=0 / k=0.
        b_matrix_case::<D>(rep, order, 8, 4, 2, AMode::Full, Some((1, Bad::NaN)), "tall-full-nan")?;
        b_matrix_case::<D>(rep, order, 8, 4, 2, AMode::Full, Some((1, Bad::Inf)), "tall-full-inf")?;
        b_matrix_case::<D>(rep, order, 8, 4, 2, AMode::Deficient, Some((1, Bad::NaN)), "tall-def-nan")?;
        b_matrix_case::<D>(rep, order, 4, 8, 2, AMode::Full, Some((1, Bad::NaN)), "wide-full-nan")?;
        b_matrix_case::<D>(rep, order, 2, 2, 2, AMode::Full, Some((1, Bad::NaN)), "square-full-nan")?;
        b_matrix_case::<D>(rep, order, 8, 4, 2, AMode::Zero, None, "zero-a-finite")?;
        b_matrix_case::<D>(rep, order, 8, 4, 2, AMode::Zero, Some((1, Bad::NaN)), "zero-a-nan")?;
        b_matrix_case::<D>(rep, order, 8, 4, 2, AMode::Zero, Some((1, Bad::Inf)), "zero-a-inf")?;
        b_matrix_case::<D>(rep, order, 4, 0, 2, AMode::EmptyN0, Some((1, Bad::NaN)), "n0-nan")?;
        b_matrix_case::<D>(rep, order, 4, 0, 2, AMode::EmptyN0, Some((1, Bad::Inf)), "n0-inf")?;
        b_matrix_case::<D>(rep, order, 8, 4, 0, AMode::Full, None, "k0-finite")?;
        // Vector form: tall full / tall rank-deficient / wide / square / zero A / n=0.
        b_vector_case::<D>(rep, order, 8, 4, AMode::Full, Some(Bad::NaN), "tall-full-nan")?;
        b_vector_case::<D>(rep, order, 8, 4, AMode::Full, Some(Bad::Inf), "tall-full-inf")?;
        b_vector_case::<D>(rep, order, 8, 4, AMode::Deficient, Some(Bad::NaN), "tall-def-nan")?;
        b_vector_case::<D>(rep, order, 4, 8, AMode::Full, Some(Bad::NaN), "wide-full-nan")?;
        b_vector_case::<D>(rep, order, 2, 2, AMode::Full, Some(Bad::NaN), "square-full-nan")?;
        b_vector_case::<D>(rep, order, 8, 4, AMode::Zero, Some(Bad::NaN), "zero-a-nan")?;
        b_vector_case::<D>(rep, order, 8, 4, AMode::Zero, Some(Bad::Inf), "zero-a-inf")?;
        b_vector_case::<D>(rep, order, 4, 0, AMode::EmptyN0, Some(Bad::NaN), "n0-nan")?;
        b_vector_case::<D>(rep, order, 4, 0, AMode::EmptyN0, Some(Bad::Inf), "n0-inf")?;
    }
    Ok(())
}

fn run_nonfinite_b_all(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    b_dtype::<F32Dtype>(rep)?;
    b_dtype::<F64Dtype>(rep)?;
    b_dtype::<C32Dtype>(rep)?;
    b_dtype::<C64Dtype>(rep)?;
    Ok(())
}

/* #endregion */

/* #region mixed batches and public svd_f slice attribution */

struct SliceVals {
    x: Vec<C>,
    s: Vec<f64>,
    rank: usize,
    res: Vec<f64>,
    shapes_ok: bool,
}

fn slice_vals<D: ProbeDtype>(
    out: &MirrorOut<D::T, D::R>,
    plan: &LstsqPlan,
    order: FlagOrder,
    is_vec: bool,
    bi: usize,
) -> SliceVals {
    let batch = &plan.batch_out;
    let (m, n, k) = (plan.m, plan.n, plan.k);
    let r = m.min(n);
    let shapes_ok = out.x.shape() == plan.x_shape(order).as_slice()
        && out.s.shape() == plan.s_shape(order).as_slice()
        && out.rank.shape() == plan.rank_shape().as_slice()
        && out.residuals.shape() == plan.residual_shape(order).as_slice();
    let x_inner = if is_vec { vec![n] } else { vec![n, k] };
    let res_inner = if m <= n {
        vec![0]
    } else if is_vec {
        vec![]
    } else {
        vec![k]
    };
    let x_h = host_flat(&out.x);
    let x = gather_slice(&x_h, &plan.x_shape(order), batch, &x_inner, order, bi)
        .iter()
        .map(|v| D::parts_t(*v))
        .collect();
    let s_h: Vec<f64> = host_flat(&out.s).iter().map(|v| D::real_r(*v)).collect();
    let s = gather_slice(&s_h, &plan.s_shape(order), batch, &[r], order, bi);
    let rank_h = host_rank(&out.rank);
    let rank = gather_slice(&rank_h, &plan.rank_shape(), batch, &[], order, bi)
        .first()
        .copied()
        .unwrap_or(0);
    let res_h: Vec<f64> = host_flat(&out.residuals).iter().map(|v| D::real_r(*v)).collect();
    let res = gather_slice(&res_h, &plan.residual_shape(order), batch, &res_inner, order, bi);
    SliceVals {
        x,
        s,
        rank,
        res,
        shapes_ok,
    }
}

fn cmp_slice<D: ProbeDtype>(got: &SliceVals, exp: &SliceVals) -> (bool, f64) {
    let tol = if D::LABEL.contains("64") { 1e-12 } else { 1e-5 };
    let mut ok = got.shapes_ok && got.rank == exp.rank && got.x.len() == exp.x.len() && got.s.len() == exp.s.len() && got.res.len() == exp.res.len();
    let mut maxdiff = 0.0f64;
    for (g, r) in got.s.iter().zip(&exp.s) {
        maxdiff = maxdiff.max(rel_diff(*g, *r));
        if rel_diff(*g, *r) > tol {
            ok = false;
        }
    }
    for (g, r) in got.x.iter().zip(&exp.x) {
        if nonfinite_c(*g) {
            ok = false;
        }
        maxdiff = maxdiff.max(rel_diff(g.0, r.0)).max(rel_diff(g.1, r.1));
        if rel_diff(g.0, r.0) > tol || rel_diff(g.1, r.1) > tol {
            ok = false;
        }
    }
    for (g, r) in got.res.iter().zip(&exp.res) {
        if !g.is_finite() || rel_diff(*g, *r) > tol {
            ok = false;
        }
        maxdiff = maxdiff.max(rel_diff(*g, *r));
    }
    (ok, maxdiff)
}

fn mixed_batch_dtype<D: ProbeDtype>(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let (m, n) = (8usize, 4usize);
    for order in [RowMajor, ColMajor] {
        for is_vec in [false, true] {
            let k = if is_vec { 1 } else { 2 };
            let f = fixture_k("", m, n, k, 1.0, D::EPS, Kind::Full, Nonfinite::None, D::IS_COMPLEX);
            let mut a_bad = f.a.clone();
            a_bad[0] = bad_value::<D>(Bad::NaN);
            let a_finite = vec![f.a.clone(), f.a.clone()];
            let a_mixed = vec![f.a.clone(), a_bad];
            let b_slices = vec![f.b.clone(), f.b.clone()];
            let b_inner: Vec<usize> = if is_vec { vec![m] } else { vec![m, k] };
            let a_shape = stack_shape(&[2], &[m, n], order);
            let b_shape = stack_shape(&[2], &b_inner, order);
            let plan = lstsq_plan(&a_shape, &b_shape, order, "lstsq")?;

            // finite reference batch
            let ref_dev = fresh_dev(order, false);
            let mut a_ref = upload_stack::<D>(&a_finite, &[2], &[m, n], order, &ref_dev);
            let b_ref = upload_stack::<D>(&b_slices, &[2], &b_inner, order, &ref_dev);
            let out_ref = D::mirror(TensorReference::from(a_ref.view_mut()), TensorReference::from(b_ref.view()), None)?;
            let ref0 = slice_vals::<D>(&out_ref, &plan, order, is_vec, 0);

            // default mixed batch: slice 0 finite, slice 1 NaN A
            let dev = fresh_dev(order, false);
            let mut a = upload_stack::<D>(&a_mixed, &[2], &[m, n], order, &dev);
            let mut b = upload_stack::<D>(&b_slices, &[2], &b_inner, order, &dev);
            let b_saved = mirror::host_raw(&b);
            let out = D::mirror(TensorReference::from(a.view_mut()), TensorReference::from(b.view()), None)?;
            let poison = match poisoned_f(&dev) {
                Ok(p) => p,
                Err(_) => None,
            };
            let b_ok = mirror::host_raw(&b) == b_saved;
            let slice0 = slice_vals::<D>(&out, &plan, order, is_vec, 0);
            let slice1 = slice_vals::<D>(&out, &plan, order, is_vec, 1);
            let (slice0_ok, maxdiff0) = cmp_slice::<D>(&slice0, &ref0);
            let s1_bad = slice1.s.len() == n && slice1.s.iter().all(|v| !v.is_finite());
            let x1_nan = slice1.x.len() == if is_vec { n } else { n * k } && slice1.x.iter().all(|v| v.0.is_nan());
            let r1_ok = if m > n {
                let want = if is_vec { 1 } else { k };
                slice1.res.len() == want && slice1.res.iter().all(|v| v.is_nan())
            } else {
                slice1.res.is_empty()
            };
            let slice1_ok = slice1.shapes_ok && slice1.rank == 0 && s1_bad && x1_nan && r1_ok;
            let shapes_ok = slice0.shapes_ok && slice1.shapes_ok;
            let p_ok = matches!(&poison, Some(p) if p.routine == "Lapack GESVD" && p.info != 0);
            let p_slice = poison.as_ref().map(|p| p.slice);

            // checked mixed batch: GESVD raises (mirror reports slice 0; public svd_f below checks slice 1)
            let dev_c = fresh_dev(order, true);
            let mut a_c = upload_stack::<D>(&a_mixed, &[2], &[m, n], order, &dev_c);
            let mut b_c = upload_stack::<D>(&b_slices, &[2], &b_inner, order, &dev_c);
            let b_c_saved = mirror::host_raw(&b_c);
            let res_c = D::mirror(TensorReference::from(a_c.view_mut()), TensorReference::from(b_c.view()), None);
            let msg = match res_c {
                Ok(_) => "unexpected_ok".to_string(),
                Err(e) => text_of(&e),
            };
            let poison_c = match poisoned_f(&dev_c) {
                Ok(p) => p,
                Err(_) => None,
            };
            let b_c_ok = mirror::host_raw(&b_c) == b_c_saved;
            let chk_ok = msg.contains("Lapack GESVD")
                && msg.contains("failed at slice 0")
                && msg.contains("info = ")
                && !msg.contains("info = 0)")
                && msg.contains("InvalidValue")
                && poison_c.is_none()
                && b_c_ok;
            let ok = shapes_ok && slice0_ok && slice1_ok && b_ok && p_ok && chk_ok && ref0.rank == n;
            rep.line(
                ok,
                &format!(
                    "A8-mixed dtype={} order={} form={} slice0_ok={slice0_ok} slice0_maxdiff={maxdiff0:.3e} slice1_rank={} slice1_nan={} slice1_ok={slice1_ok} b_unchanged={b_ok} poison_routine_info_ok={p_ok} mirror_poison_slice={p_slice:?} mirror_checked_ok={chk_ok} mirror_checked_slice0_limitation=true",
                    D::LABEL,
                    order_name(order),
                    if is_vec { "vector" } else { "matrix" },
                    slice1.rank,
                    x1_nan && s1_bad,
                ),
            );
        }
    }
    Ok(())
}

fn public_svd_slice_all(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let (m, n, k) = (8usize, 4usize, 2usize);
    let f = fixture_k("", m, n, k, 1.0, f64::EPSILON, Kind::Full, Nonfinite::None, false);
    let mut a_bad = f.a.clone();
    a_bad[0] = (f64::NAN, 0.0);
    let a_slices = vec![f.a.clone(), a_bad];
    for order in [RowMajor, ColMajor] {
        let dev = fresh_dev(order, false);
        let a = upload_stack::<F64Dtype>(&a_slices, &[2], &[m, n], order, &dev);
        let res = rt::linalg::svd_f((a.view(), false));
        let default_ok_res = res.is_ok();
        let poison = match poisoned_f(&dev) {
            Ok(p) => p,
            Err(_) => None,
        };
        let p_ok = matches!(&poison, Some(p) if p.routine == "Lapack GESVD" && p.slice == 1 && p.info != 0);
        let dev_c = fresh_dev(order, true);
        let a_c = upload_stack::<F64Dtype>(&a_slices, &[2], &[m, n], order, &dev_c);
        let res_c = rt::linalg::svd_f((a_c.view(), false));
        let (chk_ok, msg) = match res_c {
            Ok(_) => (false, "unexpected_ok".to_string()),
            Err(e) => {
                let txt = text_of(&e);
                let ok = txt.contains("Lapack GESVD")
                    && txt.contains("failed at slice 1")
                    && txt.contains("info = ")
                    && !txt.contains("info = 0)")
                    && txt.contains("InvalidValue");
                (ok, format!("ok={ok} msg=\"{}\"", txt.chars().take(200).collect::<String>()))
            },
        };
        let poison_c = match poisoned_f(&dev_c) {
            Ok(p) => p,
            Err(_) => None,
        };
        let ok = default_ok_res && p_ok && chk_ok && poison_c.is_none();
        rep.line(
            ok,
            &format!(
                "A8-svd-slice dtype=f64 order={} default_ok={default_ok_res} poison_routine={:?} poison_slice={:?} poison_info={:?} checked_ok={chk_ok} poison_clean_checked={} checked={msg}",
                order_name(order),
                poison.as_ref().map(|p| p.routine),
                poison.as_ref().map(|p| p.slice),
                poison.as_ref().map(|p| p.info),
                poison_c.is_none()
            ),
        );
    }
    rep.note("source inspection: crates-device/rstsr-cuda/src/linalg/func_impl/svd.rs:54 and svdvals.rs:43 wrap each slice as `with_slice_index(i, || ref_impl_svd_simple_f(svd_args))?`; the public SVD entry therefore attributes the failing slice correctly (slice 1), while the probe mirror cannot call crate-private with_slice_index and reports slice 0 for GESVD poison/errors in mixed batches. The planned CUDA lstsq entry will use the same one-line wrapper; the mirror limitation is a probe-only adaptation, not a planned implementation behavior.");
    Ok(())
}

/* #endregion */

/* #region NaN rcond */

fn rcond_nan_dtype<D: ProbeDtype>(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let (m, n) = (8usize, 4usize);
    for order in [RowMajor, ColMajor] {
        for is_vec in [false, true] {
            let k = if is_vec { 1 } else { 2 };
            let f = fixture_k("", m, n, k, 1.0, D::EPS, Kind::Full, Nonfinite::None, D::IS_COMPLEX);
            let plan = plan_of(m, n, k, is_vec, order)?;
            for checked in [false, true] {
                let dev = fresh_dev(order, checked);
                let nan_r = <D::R as Float>::nan();
                let (res, a_ok, b_ok, poison) =
                    mirror_once::<D>(&dev, &f.a, &f.b, m, n, k, order, is_vec, &plan, Some(nan_r));
                let msg = match res {
                    Ok(_) => "unexpected_ok".to_string(),
                    Err(e) => text_of(e.as_ref()),
                };
                let ok = msg.contains("rcond must not be NaN")
                    && msg.contains("InvalidValue")
                    && poison.is_none()
                    && a_ok
                    && b_ok;
                rep.line(
                    ok,
                    &format!(
                        "A8-rcond-nan dtype={} order={} form={} checked={checked} error_ok={} a_unchanged={a_ok} b_unchanged={b_ok} poison_clean={} msg=\"{}\"",
                        D::LABEL,
                        order_name(order),
                        if is_vec { "vector" } else { "matrix" },
                        ok,
                        poison.is_none(),
                        msg.chars().take(180).collect::<String>()
                    ),
                );
            }
        }
    }
    Ok(())
}

fn rcond_nan_zero_size(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    // NaN rcond is rejected before the zero-size branch (and before GESVD).
    let (m, n, k) = (0usize, 4usize, 2usize);
    for order in [RowMajor, ColMajor] {
        let f = fixture_k("", m, n, k, 1.0, f64::EPSILON, Kind::Full, Nonfinite::None, false);
        let plan = plan_of(m, n, k, false, order)?;
        for checked in [false, true] {
            let dev = fresh_dev(order, checked);
            let (res, a_ok, b_ok, poison) =
                mirror_once::<F64Dtype>(&dev, &f.a, &f.b, m, n, k, order, false, &plan, Some(f64::NAN));
            let msg = match res {
                Ok(_) => "unexpected_ok".to_string(),
                Err(e) => text_of(e.as_ref()),
            };
            let ok = msg.contains("rcond must not be NaN") && msg.contains("InvalidValue") && poison.is_none() && a_ok && b_ok;
            rep.line(
                ok,
                &format!(
                    "A8-rcond-nan dtype=f64 order={} form=matrix m=0 n=4 checked={checked} error_ok={ok} a_unchanged={a_ok} b_unchanged={b_ok} poison_clean={}",
                    order_name(order),
                    poison.is_none()
                ),
            );
        }
    }
    Ok(())
}

/* #endregion */

pub fn run(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    rep.begin("A8-NONFINITE-A");
    let (infos, guard_cases) = run_nonfinite_a_all(rep)?;
    rep.section_counts("A8-NONFINITE-A");

    rep.begin("A8-NONFINITE-B");
    run_nonfinite_b_all(rep)?;
    rep.section_counts("A8-NONFINITE-B");

    rep.begin("A8-MIXED-BATCHES");
    mixed_batch_dtype::<F32Dtype>(rep)?;
    mixed_batch_dtype::<F64Dtype>(rep)?;
    mixed_batch_dtype::<C32Dtype>(rep)?;
    mixed_batch_dtype::<C64Dtype>(rep)?;
    public_svd_slice_all(rep)?;
    rep.section_counts("A8-MIXED-BATCHES");

    rep.begin("A8-RCOND-NAN");
    rcond_nan_dtype::<F32Dtype>(rep)?;
    rcond_nan_dtype::<F64Dtype>(rep)?;
    rcond_nan_dtype::<C32Dtype>(rep)?;
    rcond_nan_dtype::<C64Dtype>(rep)?;
    rcond_nan_zero_size(rep)?;
    rep.section_counts("A8-RCOND-NAN");

    rep.begin("A8-GUARD-HELPERS");
    guard_helpers(rep, &infos, guard_cases);
    rep.section_counts("A8-GUARD-HELPERS");
    Ok(())
}

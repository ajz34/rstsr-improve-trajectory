//! A11: composite compute-policy and partial-failure behavior of the planned
//! GESVD + matmul composition, including allocation-trace witnesses.

use rstsr::prelude::*;
use rstsr_cuda::buffer::alloc_trace_delta;
use rstsr_cuda::linalg::poisoned_f;
use rstsr_cuda::prelude_dev::*;

use super::dtypes::{F32Dtype, F64Dtype, ProbeDtype};
use super::gate_a::rel_err_c;
use super::mirror::host_flat;
use super::*;

fn fresh_dev(order: FlagOrder, edit: impl FnOnce(&mut CudaRuntimeFlags)) -> DeviceCuda {
    let mut flags = CudaRuntimeFlags::default();
    edit(&mut flags);
    let mut dev = DeviceCuda::new(0).with_flags(flags);
    dev.set_default_order(order);
    dev
}

fn rule<T: CudaDType>(policy: impl Into<ComputeMode>) -> Vec<ComputeRule> {
    vec![ComputeRule::for_dtype_f::<T>(policy).rstsr_unwrap()]
}

fn rules<T: CudaDType>(first: impl Into<ComputeMode>, second: impl Into<ComputeMode>) -> Vec<ComputeRule> {
    vec![
        ComputeRule::for_dtype_f::<T>(first).rstsr_unwrap(),
        ComputeRule::for_dtype_f::<T>(second).rstsr_unwrap(),
    ]
}

fn err_text(e: &dyn std::error::Error) -> String {
    format!("{} || {:?}", e, e).replace('\n', " ")
}

fn parts_eq<D: ProbeDtype>(a: D::T, b: D::T) -> bool {
    let (ca, cb) = (D::parts_t(a), D::parts_t(b));
    ca.0.to_bits() == cb.0.to_bits() && ca.1.to_bits() == cb.1.to_bits()
}

struct Outcome {
    is_ok: bool,
    err: String,
    poison: Option<String>,
    b_unchanged: bool,
    a_unchanged: bool,
    a_diff: usize,
    padding_untouched: bool,
    shapes_ok: bool,
    rank_ok: bool,
    x_rel: f64,
    s_rel: f64,
    res_rel: f64,
    x_finite: bool,
    s_finite_ordered: bool,
    trace_in: isize,
    trace_live: isize,
    trace_after: isize,
}

fn run_outcome<D: ProbeDtype>(
    order: FlagOrder,
    edit: impl FnOnce(&mut CudaRuntimeFlags),
    padded: bool,
) -> Outcome {
    let m = 8usize;
    let n = 4usize;
    let k = 2usize;
    let f = fixture_k("", m, n, k, 1.0, D::EPS, Kind::Full, Nonfinite::None, D::IS_COMPLEX);
    let dev = fresh_dev(order, edit);
    let base_trace = alloc_trace_delta();
    let (a, expected_raw, mask) = if padded {
        let ld = match order {
            RowMajor => n + 4,
            ColMajor => m + 4,
        };
        let (a, expected_raw, mask) = make_padded::<D>(&f.a, &[m, n], order, ld, &dev);
        let mut raw = mirror::host_raw(&a);
        raw.truncate(expected_raw.len());
        let _ = raw;
        (a, expected_raw, mask)
    } else {
        let a = upload_2d::<D>(&f.a, m, n, order, &dev);
        let raw = mirror::host_raw(&a);
        let mask = vec![true; raw.len()];
        (a, raw, mask)
    };
    let a_before_raw = mirror::host_raw(&a);
    let logical_offsets = logical_offsets_from_tensor(&a);
    let a_logical_before: Vec<D::T> = logical_offsets.iter().map(|&o| a_before_raw[o]).collect();
    let mut a_dyn = a.into_dim::<IxD>();
    let mut b = upload_2d::<D>(&f.b, m, k, order, &dev).into_dim::<IxD>();
    let b_before = mirror::host_raw(&b);
    let trace_in = alloc_trace_delta() - base_trace;
    let plan = lstsq_plan(&[m, n], &[m, k], order, "lstsq").rstsr_unwrap();
    let res = D::mirror(TensorReference::from(a_dyn.view_mut()), TensorReference::from(b.view()), None);
    let trace_live = alloc_trace_delta() - base_trace;
    let a_after_raw = mirror::host_raw(&a_dyn);
    let b_unchanged = raw_eq_any::<D>(&mirror::host_raw(&b), &b_before);
    let poison = match poisoned_f(&dev) {
        Ok(p) => p,
        Err(_) => None,
    };
    let poison_str = poison.map(|p| format!("{}/slice{}/info={}", p.routine, p.slice, p.info));
    let (is_ok, err, out) = match res {
        Ok(o) => (true, String::new(), Some(o)),
        Err(e) => (false, err_text(&e), None),
    };
    let a_unchanged = raw_eq_any::<D>(&a_after_raw, &a_before_raw);
    let a_diff = logical_offsets
        .iter()
        .enumerate()
        .filter(|(ci, &off)| !parts_eq::<D>(a_after_raw[off], a_logical_before[*ci]))
        .count();
    let padding_untouched = a_after_raw
        .iter()
        .enumerate()
        .all(|(i, &v)| mask.get(i).copied().unwrap_or(false) || parts_eq::<D>(v, expected_raw[i]));
    let (shapes_ok, rank_ok, x_rel, s_rel, res_rel, x_finite, s_finite_ordered) = match &out {
        Some(o) => {
            let shapes_ok = o.x.shape() == plan.x_shape(order).as_slice()
                && o.s.shape() == plan.s_shape(order).as_slice()
                && o.rank.shape() == plan.rank_shape().as_slice()
                && o.residuals.shape() == plan.residual_shape(order).as_slice();
            let x: Vec<C> = host_flat(&o.x).iter().map(|v| D::parts_t(*v)).collect();
            let s: Vec<f64> = host_flat(&o.s).iter().map(|v| D::real_r(*v)).collect();
            let res: Vec<f64> = host_flat(&o.residuals).iter().map(|v| D::real_r(*v)).collect();
            let ranks = host_rank(&o.rank);
            let rank_ok = ranks == vec![f.rank_expected];
            let x_rel = rel_err_c(&x, &f.x_expected);
            let s0 = f.singular_ideal.first().copied().unwrap_or(1.0).max(1.0);
            let s_rel = s
                .iter()
                .zip(&f.singular_ideal)
                .map(|(g, e)| (g - e).abs() / s0)
                .fold(0.0f64, f64::max);
            let res_rel = if res.is_empty() {
                0.0
            } else {
                res.iter()
                    .zip(&f.residual_expected)
                    .map(|(g, e)| (g - e).abs() / e.abs().max(1e-300))
                    .fold(0.0f64, f64::max)
            };
            let x_finite = x.iter().all(|v| v.0.is_finite() && v.1.is_finite());
            let s_finite_ordered = s.iter().all(|v| v.is_finite()) && s.windows(2).all(|w| w[0] >= w[1]);
            (shapes_ok, rank_ok, x_rel, s_rel, res_rel, x_finite, s_finite_ordered)
        },
        None => (false, false, f64::NAN, f64::NAN, f64::NAN, false, false),
    };
    drop(out);
    drop(a_dyn);
    drop(b);
    drop(dev);
    let trace_after = alloc_trace_delta() - base_trace;
    Outcome {
        is_ok,
        err,
        poison: poison_str,
        b_unchanged,
        a_unchanged,
        a_diff,
        padding_untouched,
        shapes_ok,
        rank_ok,
        x_rel,
        s_rel,
        res_rel,
        x_finite,
        s_finite_ordered,
        trace_in,
        trace_live,
        trace_after,
    }
}

fn raw_eq_any<D: ProbeDtype>(now: &[D::T], saved: &[D::T]) -> bool {
    now.len() == saved.len() && now.iter().zip(saved).all(|(&a, &b)| parts_eq::<D>(a, b))
}

fn logical_offsets_from_tensor<T>(t: &Tensor<T, DeviceCuda, Ix2>) -> Vec<usize>
where
    T: CudaDType + Clone + Send + Sync + 'static,
{
    let shape = *t.shape();
    let strides = *t.layout().stride();
    let n = shape[1];
    let m = shape[0];
    let mut out = Vec::with_capacity(m * n);
    for i in 0..m {
        for j in 0..n {
            out.push((i as isize * strides[0] + j as isize * strides[1]) as usize);
        }
    }
    out
}

fn recon_summary(o: &Outcome, tol: f64) -> (bool, String) {
    let finite = o.x_finite && o.s_finite_ordered && o.rank_ok && o.shapes_ok;
    let ok = finite && o.x_rel <= tol && o.s_rel <= tol && o.res_rel <= tol;
    (
        ok,
        format!(
            "recon_ok={ok} x_rel={:.3e} s_rel={:.3e} res_rel={:.3e} rank_ok={} shapes_ok={} x_finite={} s_ok={} tol={tol:.1e}",
            o.x_rel, o.s_rel, o.res_rel, o.rank_ok, o.shapes_ok, o.x_finite, o.s_finite_ordered
        ),
    )
}

fn err_has_all(err: &str, needed: &[&str]) -> bool {
    needed.iter().all(|s| err.contains(s))
}

fn err_has_any(err: &str, options: &[&str]) -> bool {
    options.iter().any(|s| err.contains(s))
}

fn trace_ok(o: &Outcome, require_leak_free: bool) -> bool {
    o.trace_in > 0 && o.trace_live >= o.trace_in && (!require_leak_free || o.trace_after == 0)
}

fn short_err(err: &str) -> String {
    err.chars().take(420).collect()
}

fn err_has_gesvd(err: &str) -> bool {
    err.to_ascii_lowercase().contains("gesvd")
}

fn run_f64(rep: &mut Report, caps: &ComputeCapabilities) -> std::result::Result<(), Box<dyn std::error::Error>> {
    for order in [RowMajor, ColMajor] {
        // 1. Reduced(Tf32) only: GESVD declines, naming the routine, rule and Effective.
        let o = run_outcome::<F64Dtype>(order, |f| f.compute_fallback = rule::<f64>(ComputePolicy::Reduced(Reduction::Tf32)), false);
        let chk = !o.is_ok
            && err_has_gesvd(&o.err)
            && err_has_all(&o.err, &["rule#0", "ComputePolicy::Effective"])
            && err_has_any(&o.err, &["reduced-precision", "no compute rule serves"])
            && o.a_unchanged
            && o.b_unchanged
            && o.poison.is_none()
            && o.trace_after == 0;
        rep.line(
            chk,
            &format!(
                "A11-f64 order={} case=reduced-tf32 want_err is_err={} a_unchanged={} b_unchanged={} poison={:?} trace=[in={},live={},after={}] err=\"{}\"",
                order_name(order), !o.is_ok, o.a_unchanged, o.b_unchanged, o.poison, o.trace_in, o.trace_live, o.trace_after, short_err(&o.err)
            ),
        );

        // 2. [Reduced, Effective] rescue.
        let o = run_outcome::<F64Dtype>(order, |f| f.compute_fallback = rules::<f64>(ComputePolicy::Reduced(Reduction::Tf32), ComputePolicy::Effective), false);
        let (r_ok, r_desc) = recon_summary(&o, 1e-8);
        let chk = o.is_ok && r_ok && o.a_diff > 0 && o.b_unchanged && o.poison.is_none() && trace_ok(&o, true);
        rep.line(
            chk,
            &format!(
                "A11-f64 order={} case=reduced-tf32-then-effective is_ok={} {r_desc} a_destroyed_cells={} b_unchanged={} poison={:?} trace=[in={},live={},after={}]",
                order_name(order), o.is_ok, o.a_diff, o.b_unchanged, o.poison, o.trace_in, o.trace_live, o.trace_after
            ),
        );

        // 3. Emulated + verify_compute: cuSOLVER refuses before the driver.
        let o = run_outcome::<F64Dtype>(order, |f| { f.compute_fallback = rule::<f64>(ComputePolicy::Emulated); f.verify_compute = true; }, false);
        let chk = !o.is_ok
            && err_has_gesvd(&o.err)
            && err_has_all(&o.err, &["verify_compute", "rule#0", "ComputePolicy::Effective"])
            && o.a_unchanged
            && o.b_unchanged
            && o.poison.is_none()
            && o.trace_after == 0;
        rep.line(
            chk,
            &format!(
                "A11-f64 order={} case=emulated-verify want_err is_err={} a_unchanged={} b_unchanged={} poison={:?} trace_after={} err=\"{}\"",
                order_name(order), !o.is_ok, o.a_unchanged, o.b_unchanged, o.poison, o.trace_after, short_err(&o.err)
            ),
        );

        // 4. [Emulated, Effective] + verify_compute rescue.
        let o = run_outcome::<F64Dtype>(order, |f| { f.compute_fallback = rules::<f64>(ComputePolicy::Emulated, ComputePolicy::Effective); f.verify_compute = true; }, false);
        let (r_ok, r_desc) = recon_summary(&o, 1e-8);
        let chk = o.is_ok && r_ok && o.a_diff > 0 && o.b_unchanged && o.poison.is_none();
        rep.line(
            chk,
            &format!(
                "A11-f64 order={} case=emulated-then-effective-verify is_ok={} {r_desc} a_destroyed_cells={} b_unchanged={} poison={:?}",
                order_name(order), o.is_ok, o.a_diff, o.b_unchanged, o.poison
            ),
        );

        // 5. Emulated alone with default workspace: succeeds (cuSOLVER fixed-point + matmul emulation).
        let emu_supported = caps.supports(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Emulated);
        let o = run_outcome::<F64Dtype>(order, |f| f.compute_fallback = rule::<f64>(ComputePolicy::Emulated), false);
        if emu_supported {
            let (r_ok, r_desc) = recon_summary(&o, 1e-8);
            let chk = o.is_ok && r_ok && o.a_diff > 0 && o.b_unchanged && o.poison.is_none();
            rep.line(
                chk,
                &format!(
                    "A11-f64 order={} case=emulated-default caps_support=true is_ok={} {r_desc} a_destroyed_cells={} b_unchanged={} poison={:?}",
                    order_name(order), o.is_ok, o.a_diff, o.b_unchanged, o.poison
                ),
            );
        } else {
            let chk = !o.is_ok && o.a_unchanged && o.b_unchanged && o.poison.is_none() && err_has_any(&o.err, &["fixed-point", "compute capability", "rule#0"]);
            rep.line(
                chk,
                &format!(
                    "A11-f64 order={} case=emulated-default caps_support=false is_err={} a_unchanged={} b_unchanged={} poison={:?} err=\"{}\"",
                    order_name(order), !o.is_ok, o.a_unchanged, o.b_unchanged, o.poison, short_err(&o.err)
                ),
            );
        }

        // 6. Emulated + WorkspacePolicy::None + CUBLAS-only matmul: GESVD consumes a, then matmul fails.
        let o = run_outcome::<F64Dtype>(order, |f| {
            f.compute_fallback = rule::<f64>(ComputePolicy::Emulated);
            f.workspace_policy = WorkspacePolicy::None;
            f.matmul_drivers = MatMulDrivers::CUBLAS;
        }, true);
        let matmul_fail_text = err_has_all(&o.err, &["rule#0", "ComputePolicy::Effective"])
            && err_has_any(&o.err, &["workspace", "cublasLt", "CUBLAS", "Gemm", "gemm"])
            && !o.err.contains("GESVD");
        let chk = !o.is_ok && matmul_fail_text && o.a_diff > 0 && o.padding_untouched && o.b_unchanged && o.poison.is_none() && o.trace_after == 0;
        rep.line(
            chk,
            &format!(
                "A11-f64 order={} case=emulated-none-cublas want_err is_err={} failed_at_matmul={} a_destroyed_cells={} padding_untouched={} b_unchanged={} poison={:?} no_rollback=true trace=[in={},live={},after={}] err=\"{}\"",
                order_name(order), !o.is_ok, matmul_fail_text, o.a_diff, o.padding_untouched, o.b_unchanged, o.poison, o.trace_in, o.trace_live, o.trace_after, short_err(&o.err)
            ),
        );

        // 7. [Emulated, Effective] + None + CUBLAS: rescue at the matmul.
        let o = run_outcome::<F64Dtype>(order, |f| {
            f.compute_fallback = rules::<f64>(ComputePolicy::Emulated, ComputePolicy::Effective);
            f.workspace_policy = WorkspacePolicy::None;
            f.matmul_drivers = MatMulDrivers::CUBLAS;
        }, true);
        let (r_ok, r_desc) = recon_summary(&o, 1e-8);
        let chk = o.is_ok && r_ok && o.a_diff > 0 && o.padding_untouched && o.b_unchanged && o.poison.is_none() && trace_ok(&o, true);
        rep.line(
            chk,
            &format!(
                "A11-f64 order={} case=emulated-then-effective-none-cublas is_ok={} {r_desc} a_destroyed_cells={} padding_untouched={} b_unchanged={} poison={:?} trace=[in={},live={},after={}]",
                order_name(order), o.is_ok, o.a_diff, o.padding_untouched, o.b_unchanged, o.poison, o.trace_in, o.trace_live, o.trace_after
            ),
        );

        // 8. Emulated + None with default drivers: record whether another matmul driver rescues or not.
        let o = run_outcome::<F64Dtype>(order, |f| {
            f.compute_fallback = rule::<f64>(ComputePolicy::Emulated);
            f.workspace_policy = WorkspacePolicy::None;
        }, true);
        let (chk, d) = if o.is_ok {
            let (r_ok, r_desc) = recon_summary(&o, 1e-8);
            (r_ok && o.a_diff > 0 && o.padding_untouched && o.b_unchanged && o.poison.is_none(), format!("outcome=ok {r_desc}"))
        } else {
            let partial = err_has_any(&o.err, &["workspace", "cublasLt", "CUBLAS"]) && err_has_all(&o.err, &["rule#0", "ComputePolicy::Effective"]);
            let ok = partial && o.a_diff > 0 && o.padding_untouched && o.b_unchanged && o.poison.is_none();
            (ok, format!("outcome=err_matmul failed_at_matmul={partial} err=\"{}\"", short_err(&o.err)))
        };
        let chk = chk && o.trace_after == 0;
        rep.line(
            chk,
            &format!(
                "A11-f64 order={} case=emulated-none-defaultdrivers {d} a_destroyed_cells={} padding_untouched={} b_unchanged={} poison={:?} trace_after={}",
                order_name(order), o.a_diff, o.padding_untouched, o.b_unchanged, o.poison, o.trace_after
            ),
        );

        // 9. Pedantic, Effective, Performant single rules.
        for (name, pol) in [("pedantic", ComputePolicy::Pedantic), ("effective", ComputePolicy::Effective)] {
            let o = run_outcome::<F64Dtype>(order, |f| f.compute_fallback = rule::<f64>(pol), false);
            let (r_ok, r_desc) = recon_summary(&o, 1e-8);
            let chk = o.is_ok && r_ok && o.a_diff > 0 && o.b_unchanged && o.poison.is_none();
            rep.line(
                chk,
                &format!(
                    "A11-f64 order={} case={name} is_ok={} {r_desc} a_destroyed_cells={} b_unchanged={} poison={:?}",
                    order_name(order), o.is_ok, o.a_diff, o.b_unchanged, o.poison
                ),
            );
        }
        // Performant is capability-dependent; record single-rule outcome and rescue when declined.
        let o = run_outcome::<F64Dtype>(order, |f| f.compute_fallback = rule::<f64>(ComputePolicy::Performant), false);
        let (chk, d) = if o.is_ok {
            let (r_ok, r_desc) = recon_summary(&o, 1e-8);
            (r_ok && o.a_diff > 0 && o.b_unchanged && o.poison.is_none(), format!("single=ok {r_desc}"))
        } else {
            let declined = err_has_all(&o.err, &["rule#0", "ComputePolicy::Effective"]) && o.a_unchanged && o.b_unchanged && o.poison.is_none();
            let o2 = run_outcome::<F64Dtype>(order, |f| f.compute_fallback = rules::<f64>(ComputePolicy::Performant, ComputePolicy::Effective), false);
            let (r2_ok, r2_desc) = recon_summary(&o2, 1e-8);
            let rescue_ok = o2.is_ok && r2_ok && o2.a_diff > 0 && o2.b_unchanged && o2.poison.is_none();
            (
                declined && rescue_ok,
                format!("single=declined err=\"{}\" rescue=ok {r2_desc}", short_err(&o.err)),
            )
        };
        rep.line(
            chk,
            &format!(
                "A11-f64 order={} case=performant {d} a_destroyed_cells={} b_unchanged={} poison={:?}",
                order_name(order), o.a_diff, o.b_unchanged, o.poison
            ),
        );
    }
    Ok(())
}

fn run_f32(rep: &mut Report, caps: &ComputeCapabilities) -> std::result::Result<(), Box<dyn std::error::Error>> {
    for order in [RowMajor, ColMajor] {
        // 1. Reduced(Tf32): cuSOLVER has no reduced-precision mode.
        let o = run_outcome::<F32Dtype>(order, |f| f.compute_fallback = rule::<f32>(ComputePolicy::Reduced(Reduction::Tf32)), false);
        let chk = !o.is_ok
            && err_has_gesvd(&o.err)
            && err_has_all(&o.err, &["rule#0", "ComputePolicy::Effective"])
            && err_has_any(&o.err, &["reduced-precision", "no compute rule serves"])
            && o.a_unchanged
            && o.b_unchanged
            && o.poison.is_none();
        rep.line(
            chk,
            &format!(
                "A11-f32 order={} case=reduced-tf32 want_err is_err={} a_unchanged={} b_unchanged={} poison={:?} err=\"{}\"",
                order_name(order), !o.is_ok, o.a_unchanged, o.b_unchanged, o.poison, short_err(&o.err)
            ),
        );

        // 2. [Reduced, Effective]: GESVD Effective, matmul TF32 (rule#0 fits f32).
        let o = run_outcome::<F32Dtype>(order, |f| f.compute_fallback = rules::<f32>(ComputePolicy::Reduced(Reduction::Tf32), ComputePolicy::Effective), false);
        let (r_ok, r_desc) = recon_summary(&o, 5e-3);
        let chk = o.is_ok && r_ok && o.a_diff > 0 && o.b_unchanged && o.poison.is_none();
        rep.line(
            chk,
            &format!(
                "A11-f32 order={} case=reduced-tf32-then-effective is_ok={} {r_desc} a_destroyed_cells={} b_unchanged={} poison={:?}",
                order_name(order), o.is_ok, o.a_diff, o.b_unchanged, o.poison
            ),
        );

        // 3. Emulated + verify_compute: refusal (verify or capability).
        let o = run_outcome::<F32Dtype>(order, |f| { f.compute_fallback = rule::<f32>(ComputePolicy::Emulated); f.verify_compute = true; }, false);
        let chk = !o.is_ok
            && err_has_gesvd(&o.err)
            && err_has_all(&o.err, &["rule#0", "ComputePolicy::Effective"])
            && err_has_any(&o.err, &["verify_compute", "BF16x9", "compute capability", "fixed-point"])
            && o.a_unchanged
            && o.b_unchanged
            && o.poison.is_none();
        rep.line(
            chk,
            &format!(
                "A11-f32 order={} case=emulated-verify want_err is_err={} a_unchanged={} b_unchanged={} poison={:?} err=\"{}\"",
                order_name(order), !o.is_ok, o.a_unchanged, o.b_unchanged, o.poison, short_err(&o.err)
            ),
        );

        // 4. Emulated default: record outcome; if support, expect success; else decline + rescue.
        let emu_supported = caps.supports(ComputeOpFamily::Cusolver, OutputType::F32, ComputePolicy::Emulated);
        let o = run_outcome::<F32Dtype>(order, |f| f.compute_fallback = rule::<f32>(ComputePolicy::Emulated), false);
        let (chk, d) = if o.is_ok {
            let (r_ok, r_desc) = recon_summary(&o, 3e-3);
            (r_ok && o.a_diff > 0 && o.b_unchanged && o.poison.is_none(), format!("caps_support={emu_supported} outcome=ok {r_desc}"))
        } else {
            let declined = o.a_unchanged && o.b_unchanged && o.poison.is_none();
            let o2 = run_outcome::<F32Dtype>(order, |f| { f.compute_fallback = rules::<f32>(ComputePolicy::Emulated, ComputePolicy::Effective); f.verify_compute = true; }, false);
            let (r2_ok, r2_desc) = recon_summary(&o2, 5e-3);
            let rescue_ok = o2.is_ok && r2_ok && o2.a_diff > 0 && o2.b_unchanged && o2.poison.is_none();
            (declined && rescue_ok, format!("caps_support={emu_supported} outcome=err err=\"{}\" rescue=ok {r2_desc}", short_err(&o.err)))
        };
        rep.line(
            chk,
            &format!(
                "A11-f32 order={} case=emulated-default {d} a_destroyed_cells={} b_unchanged={} poison={:?}",
                order_name(order), o.a_diff, o.b_unchanged, o.poison
            ),
        );

        // 5. [Emulated, Effective] + verify_compute rescue.
        let o = run_outcome::<F32Dtype>(order, |f| { f.compute_fallback = rules::<f32>(ComputePolicy::Emulated, ComputePolicy::Effective); f.verify_compute = true; }, false);
        let (r_ok, r_desc) = recon_summary(&o, 5e-3);
        let chk = o.is_ok && r_ok && o.a_diff > 0 && o.b_unchanged && o.poison.is_none();
        rep.line(
            chk,
            &format!(
                "A11-f32 order={} case=emulated-then-effective-verify is_ok={} {r_desc} a_destroyed_cells={} b_unchanged={} poison={:?}",
                order_name(order), o.is_ok, o.a_diff, o.b_unchanged, o.poison
            ),
        );
    }
    Ok(())
}

pub fn run(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    rep.begin("A11-POLICY-COMPOSITE");
    let caps = DeviceCuda::new(0).compute_capabilities();
    let cap_summary = format!(
        "caps: Cusolver/f64 Emulated={} Performant={} Pedantic={} | Cusolver/f32 Emulated={} Performant={} | Gemm/f64 Emulated={} Performant={} | Blas3/f64 Emulated={}",
        caps.supports(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Emulated),
        caps.supports(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Performant),
        caps.supports(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Pedantic),
        caps.supports(ComputeOpFamily::Cusolver, OutputType::F32, ComputePolicy::Emulated),
        caps.supports(ComputeOpFamily::Cusolver, OutputType::F32, ComputePolicy::Performant),
        caps.supports(ComputeOpFamily::Gemm, OutputType::F64, ComputePolicy::Emulated),
        caps.supports(ComputeOpFamily::Gemm, OutputType::F64, ComputePolicy::Performant),
        caps.supports(ComputeOpFamily::Blas3, OutputType::F64, ComputePolicy::Emulated),
    );
    rep.note(&format!("{cap_summary}"));
    run_f64(rep, &caps)?;
    run_f32(rep, &caps)?;
    rep.section_counts("A11-POLICY-COMPOSITE");
    Ok(())
}

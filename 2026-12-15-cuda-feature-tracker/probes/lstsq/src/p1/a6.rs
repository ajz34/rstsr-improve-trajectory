//! A6: batch / broadcast / layout / ownership / residual-shape cells.

use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::*;
use rstsr_linalg_traits::stack::{LstsqPlan, lstsq_plan, stack_shape};

use super::dtypes::{C32Dtype, C64Dtype, F32Dtype, F64Dtype, ProbeDtype};
use super::gate_a::{rel_err_c, residual_metrics};
use super::mirror::host_flat;
use super::*;

pub fn run(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    rep.begin("A6-STACKED-BATCH");
    run_stacked_all(rep)?;
    rep.section_counts("A6-STACKED-BATCH");

    rep.begin("A6-BROADCAST");
    run_broadcast_all(rep)?;
    rep.section_counts("A6-BROADCAST");

    rep.begin("A6-PADDED-OWNERSHIP");
    run_padded_all(rep)?;
    rep.section_counts("A6-PADDED-OWNERSHIP");

    rep.begin("A6-INPLACE-SHARED-TEST");
    run_shared_inplace(rep)?;
    rep.section_counts("A6-INPLACE-SHARED-TEST");

    rep.begin("A6-OWNERSHIP-ROUTES");
    run_ownership_routes_all(rep)?;
    rep.section_counts("A6-OWNERSHIP-ROUTES");
    rep.note("A6 ownership: an in-order tall mutable `a` and an owned local in-order `a` entering through the same `TensorReference::from(a.view_mut())` conversion are consumed; off-order mutable, off-order owned-local, wide and immutable inputs are untouched. The public owned trait overload itself is not called by the mirror (it takes `TensorReference`), and a moved owned buffer is not observable after an ownership transfer; owned-overload end-to-end remains for tracked tests.");

    rep.begin("A6-WIDE-MUTABLE");
    run_wide_all(rep)?;
    rep.section_counts("A6-WIDE-MUTABLE");

    rep.begin("A6-ZERO-SIZE");
    run_zero_size_all(rep)?;
    rep.section_counts("A6-ZERO-SIZE");
    rep.note("A6 zero-size witness: compute_fallback=[Emulated] for f32/f64/c32/c64, verify_compute=true and linalg_check_info=true make any GESVD call fail (f64/c64 by verify_compute refusal; f32/c32 because Emulated is unsupported on this runtime, as verified in A11). The Ok + poison-clean results on all m=0/n=0/empty-batch cells therefore show the zero-size early return was taken; nonzero m,n k=0 cells live in A3 and do call GESVD.");

    rep.begin("A6-RESIDUAL-HELPERS-AND-B");
    run_residual_helpers_all(rep)?;
    run_b_layout_all(rep)?;
    rep.section_counts("A6-RESIDUAL-HELPERS-AND-B");
    Ok(())
}

/* #region shared stack helpers */

pub(super) fn build_stack_data(per_slice: &[Vec<C>], batch: &[usize], inner: &[usize], order: FlagOrder) -> Vec<C> {
    let shape = stack_shape(batch, inner, order);
    let batch_len = shape_size(batch);
    let inner_len = shape_size(inner);
    assert_eq!(per_slice.len(), batch_len, "slice count must match batch");
    let strides = c_strides(&shape);
    let mut out = vec![(0.0, 0.0); shape_size(&shape)];
    for bi in 0..batch_len {
        let bc = decode_c(bi, batch);
        assert_eq!(per_slice[bi].len(), inner_len);
        for ii in 0..inner_len {
            let ic = decode_c(ii, inner);
            let coords: Vec<usize> = match order {
                RowMajor => bc.iter().chain(ic.iter()).copied().collect(),
                ColMajor => ic.iter().chain(bc.iter()).copied().collect(),
            };
            let mut idx = 0isize;
            for d in 0..shape.len() {
                idx += coords[d] as isize * strides[d];
            }
            out[idx as usize] = per_slice[bi][ii];
        }
    }
    out
}

pub(super) fn upload_stack<D: ProbeDtype>(
    per_slice: &[Vec<C>],
    batch: &[usize],
    inner: &[usize],
    order: FlagOrder,
    dev: &DeviceCuda,
) -> Tensor<D::T, DeviceCuda, IxD> {
    let data_c = build_stack_data(per_slice, batch, inner, order);
    let shape = stack_shape(batch, inner, order);
    upload_logical::<D>(&data_c, &shape, order, dev)
}

struct StackEval {
    ok: bool,
    shapes_ok: bool,
    x_rel: f64,
    s_rel: f64,
    res_ok: bool,
    res_rel: f64,
    ranks_ok: bool,
    ranks: Vec<usize>,
    exp_ranks: Vec<usize>,
    all_finite_s: bool,
    all_ordered_s: bool,
    all_finite_x: bool,
}

fn evaluate_stack<D: ProbeDtype>(
    out: &MirrorOut<D::T, D::R>,
    plan: &LstsqPlan,
    order: FlagOrder,
    batch: &[usize],
    is_vec: bool,
    fixtures: &[Fixture],
) -> StackEval {
    let batch_out = &plan.batch_out;
    let n = plan.n;
    let k = plan.k;
    let r = plan.m.min(plan.n);
    let shapes_ok = out.x.shape() == plan.x_shape(order).as_slice()
        && out.s.shape() == plan.s_shape(order).as_slice()
        && out.rank.shape() == plan.rank_shape().as_slice()
        && out.residuals.shape() == plan.residual_shape(order).as_slice();

    let x_inner = if is_vec { vec![n] } else { vec![n, k] };
    let s_inner = vec![r];
    let res_inner: Vec<usize> = if plan.m <= plan.n {
        vec![0]
    } else if is_vec {
        vec![]
    } else {
        vec![k]
    };
    let x_shape = plan.x_shape(order);
    let s_shape = plan.s_shape(order);
    let rank_shape = plan.rank_shape();
    let res_shape = plan.residual_shape(order);

    let x_host = host_flat(&out.x);
    let s_host: Vec<f64> = host_flat(&out.s).iter().map(|v| D::real_r(*v)).collect();
    let rank_host = host_rank(&out.rank);
    let res_host: Vec<f64> = host_flat(&out.residuals).iter().map(|v| D::real_r(*v)).collect();

    let mut x_rel = 0.0f64;
    let mut s_rel = 0.0f64;
    let mut res_rel = 0.0f64;
    let mut res_ok = true;
    let mut all_finite_s = true;
    let mut all_ordered_s = true;
    let mut all_finite_x = true;
    let mut ranks = Vec::new();
    let mut exp_ranks = Vec::new();

    for bi in 0..shape_size(batch_out) {
        let f = &fixtures[bi];
        let x_c: Vec<C> = gather_slice(&x_host, &x_shape, batch_out, &x_inner, order, bi)
            .iter()
            .map(|v| D::parts_t(*v))
            .collect();
        all_finite_x &= x_c.iter().all(|v| v.0.is_finite() && v.1.is_finite());
        x_rel = x_rel.max(rel_err_c(&x_c, &f.x_expected));

        let s_c = gather_slice(&s_host, &s_shape, batch_out, &s_inner, order, bi);
        all_finite_s &= s_c.iter().all(|v| v.is_finite());
        all_ordered_s &= s_c.windows(2).all(|w| w[0] >= w[1]);
        let s0 = f.singular_ideal.first().copied().unwrap_or(0.0).max(0.0);
        let sscale = if s0 > 0.0 { s0 } else { 1.0 };
        s_rel = s_rel.max(
            s_c.iter().zip(&f.singular_ideal).map(|(g, e)| (g - e).abs() / sscale).fold(0.0, f64::max),
        );

        let rv = gather_slice(&rank_host, &rank_shape, batch_out, &[], order, bi);
        ranks.push(rv[0]);
        exp_ranks.push(f.rank_expected);

        let res_c = gather_slice(&res_host, &res_shape, batch_out, &res_inner, order, bi);
        let (ok_i, rel_i) = residual_metrics(f, &res_c);
        res_ok &= ok_i;
        res_rel = res_rel.max(rel_i);
    }
    let ranks_ok = ranks == exp_ranks;
    let ok = shapes_ok && res_ok && ranks_ok && all_finite_s && all_ordered_s && all_finite_x;
    StackEval {
        ok,
        shapes_ok,
        x_rel,
        s_rel,
        res_ok,
        res_rel,
        ranks_ok,
        ranks,
        exp_ranks,
        all_finite_s,
        all_ordered_s,
        all_finite_x,
    }
}

fn raw_unchanged<T: CudaDType + PartialEq + Clone + Send + Sync + 'static, Dim: DimAPI>(
    t: &Tensor<T, DeviceCuda, Dim>,
    saved: &[T],
) -> bool {
    mirror::host_raw(t) == saved
}

fn row(x_rel: f64, s_rel: f64, res_rel: f64, ranks: &[usize], exp: &[usize]) -> String {
    format!(
        "x_rel={x_rel:.3e} s_rel={s_rel:.3e} res_rel={res_rel:.3e} ranks={ranks:?} exp_ranks={exp:?}",
        ranks = ranks,
        exp = exp
    )
}

/* #endregion */

/* #region stacked batches */

fn run_stacked_all(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    macro_rules! dispatch {
        ($fnname:ident) => {{
            $fnname::<F32Dtype>(rep)?;
            $fnname::<F64Dtype>(rep)?;
            $fnname::<C32Dtype>(rep)?;
            $fnname::<C64Dtype>(rep)?;
        }};
    }
    dispatch!(stacked_all_dtypes);
    Ok(())
}

fn stacked_all_dtypes<D: ProbeDtype>(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let xtol = if D::LABEL.contains("64") { 2e-11 } else { 2e-4 };
    let stol = if D::LABEL.contains("64") { 2e-12 } else { 2e-6 };
    let rtol = if D::LABEL.contains("64") { 2e-10 } else { 2e-3 };
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        // [3] mixed full / deficient / zero (matrix, tall)
        let kinds3 = [Kind::Full, Kind::Deficient, Kind::Zero];
        let m = 8;
        let n = 4;
        let k = 2;
        let fixtures: Vec<Fixture> = kinds3
            .iter()
            .map(|kind| fixture_k("", m, n, k, 1.0, D::EPS, *kind, Nonfinite::None, D::IS_COMPLEX))
            .collect();
        let a_data: Vec<Vec<C>> = fixtures.iter().map(|f| f.a.clone()).collect();
        let b_data: Vec<Vec<C>> = fixtures.iter().map(|f| f.b.clone()).collect();
        let batch = [3usize];
        let a_shape = stack_shape(&batch, &[m, n], order);
        let b_shape = stack_shape(&batch, &[m, k], order);
        let plan = lstsq_plan(&a_shape, &b_shape, order, "lstsq")?;
        let mut a = upload_stack::<D>(&a_data, &batch, &[m, n], order, &dev);
        let b = upload_stack::<D>(&b_data, &batch, &[m, k], order, &dev);
        let b_saved = mirror::host_raw(&b);
        let out = D::mirror(TensorReference::from(a.view_mut()), TensorReference::from(b.view()), None)?;
        let ev = evaluate_stack::<D>(&out, &plan, order, &batch, false, &fixtures);
        let b_ok = raw_unchanged(&b, &b_saved);
        let ok = ev.ok && b_ok && ev.x_rel <= xtol && ev.s_rel <= stol && (!ev.res_ok || ev.res_rel <= rtol);
        rep.line(
            ok,
            &format!(
                "A6-stack dtype={} batch=[3] form=matrix shape=8x4 kinds=Full,Deficient,Zero order={} shapes_ok={} b_unchanged={b_ok} {}",
                D::LABEL,
                order_name(order),
                ev.shapes_ok,
                row(ev.x_rel, ev.s_rel, ev.res_rel, &ev.ranks, &ev.exp_ranks)
            ),
        );

        // [2,3] batch-rank-2, 6 mixed slices
        let kinds6 = [Kind::Full, Kind::Deficient, Kind::Zero, Kind::Full, Kind::Deficient, Kind::Zero];
        let fixtures: Vec<Fixture> = kinds6
            .iter()
            .map(|kind| fixture_k("", m, n, k, 1.0, D::EPS, *kind, Nonfinite::None, D::IS_COMPLEX))
            .collect();
        let a_data: Vec<Vec<C>> = fixtures.iter().map(|f| f.a.clone()).collect();
        let b_data: Vec<Vec<C>> = fixtures.iter().map(|f| f.b.clone()).collect();
        let batch2 = [2usize, 3];
        let a_shape = stack_shape(&batch2, &[m, n], order);
        let b_shape = stack_shape(&batch2, &[m, k], order);
        let plan = lstsq_plan(&a_shape, &b_shape, order, "lstsq")?;
        let mut a = upload_stack::<D>(&a_data, &batch2, &[m, n], order, &dev);
        let b = upload_stack::<D>(&b_data, &batch2, &[m, k], order, &dev);
        let b_saved = mirror::host_raw(&b);
        let out = D::mirror(TensorReference::from(a.view_mut()), TensorReference::from(b.view()), None)?;
        let ev = evaluate_stack::<D>(&out, &plan, order, &batch2, false, &fixtures);
        let b_ok = raw_unchanged(&b, &b_saved);
        let ok = ev.ok && b_ok && ev.x_rel <= xtol && ev.s_rel <= stol && (!ev.res_ok || ev.res_rel <= rtol);
        rep.line(
            ok,
            &format!(
                "A6-stack dtype={} batch=[2,3] form=matrix shape=8x4 kinds=mixed6 order={} shapes_ok={} b_unchanged={b_ok} {}",
                D::LABEL,
                order_name(order),
                ev.shapes_ok,
                row(ev.x_rel, ev.s_rel, ev.res_rel, &ev.ranks, &ev.exp_ranks)
            ),
        );

        // [2,2,2] batch-rank-3, 8 mixed slices
        let kinds8 = [
            Kind::Full,
            Kind::Deficient,
            Kind::Zero,
            Kind::Full,
            Kind::Deficient,
            Kind::Zero,
            Kind::Full,
            Kind::Deficient,
        ];
        let fixtures: Vec<Fixture> = kinds8
            .iter()
            .map(|kind| fixture_k("", m, n, k, 1.0, D::EPS, *kind, Nonfinite::None, D::IS_COMPLEX))
            .collect();
        let a_data: Vec<Vec<C>> = fixtures.iter().map(|f| f.a.clone()).collect();
        let b_data: Vec<Vec<C>> = fixtures.iter().map(|f| f.b.clone()).collect();
        let batch3 = [2usize, 2, 2];
        let a_shape = stack_shape(&batch3, &[m, n], order);
        let b_shape = stack_shape(&batch3, &[m, k], order);
        let plan = lstsq_plan(&a_shape, &b_shape, order, "lstsq")?;
        let mut a = upload_stack::<D>(&a_data, &batch3, &[m, n], order, &dev);
        let b = upload_stack::<D>(&b_data, &batch3, &[m, k], order, &dev);
        let b_saved = mirror::host_raw(&b);
        let out = D::mirror(TensorReference::from(a.view_mut()), TensorReference::from(b.view()), None)?;
        let ev = evaluate_stack::<D>(&out, &plan, order, &batch3, false, &fixtures);
        let b_ok = raw_unchanged(&b, &b_saved);
        let ok = ev.ok && b_ok && ev.x_rel <= xtol && ev.s_rel <= stol && (!ev.res_ok || ev.res_rel <= rtol);
        rep.line(
            ok,
            &format!(
                "A6-stack dtype={} batch=[2,2,2] form=matrix shape=8x4 kinds=mixed8 order={} shapes_ok={} b_unchanged={b_ok} {}",
                D::LABEL,
                order_name(order),
                ev.shapes_ok,
                row(ev.x_rel, ev.s_rel, ev.res_rel, &ev.ranks, &ev.exp_ranks)
            ),
        );

        // vector b, batch [3] mixed
        let fixtures: Vec<Fixture> = kinds3
            .iter()
            .map(|kind| fixture_k("", m, n, 1, 1.0, D::EPS, *kind, Nonfinite::None, D::IS_COMPLEX))
            .collect();
        let a_data: Vec<Vec<C>> = fixtures.iter().map(|f| f.a.clone()).collect();
        let b_data: Vec<Vec<C>> = fixtures.iter().map(|f| f.b.clone()).collect();
        let a_shape = stack_shape(&batch, &[m, n], order);
        let b_shape = stack_shape(&batch, &[m], order);
        let plan = lstsq_plan(&a_shape, &b_shape, order, "lstsq")?;
        let mut a = upload_stack::<D>(&a_data, &batch, &[m, n], order, &dev);
        let b = upload_stack::<D>(&b_data, &batch, &[m], order, &dev);
        let b_saved = mirror::host_raw(&b);
        let out = D::mirror(TensorReference::from(a.view_mut()), TensorReference::from(b.view()), None)?;
        let ev = evaluate_stack::<D>(&out, &plan, order, &batch, true, &fixtures);
        let b_ok = raw_unchanged(&b, &b_saved);
        let ok = ev.ok && b_ok && ev.x_rel <= xtol && ev.s_rel <= stol && (!ev.res_ok || ev.res_rel <= rtol);
        rep.line(
            ok,
            &format!(
                "A6-stack dtype={} batch=[3] form=vector shape=8x4 kinds=Full,Deficient,Zero order={} shapes_ok={} b_unchanged={b_ok} {}",
                D::LABEL,
                order_name(order),
                ev.shapes_ok,
                row(ev.x_rel, ev.s_rel, ev.res_rel, &ev.ranks, &ev.exp_ranks)
            ),
        );

        // wide matrix batch [2] mixed full / deficient; residual empty
        let mw = 4;
        let nw = 8;
        let kinds2 = [Kind::Full, Kind::Deficient];
        let fixtures: Vec<Fixture> = kinds2
            .iter()
            .map(|kind| fixture_k("", mw, nw, k, 1.0, D::EPS, *kind, Nonfinite::None, D::IS_COMPLEX))
            .collect();
        let a_data: Vec<Vec<C>> = fixtures.iter().map(|f| f.a.clone()).collect();
        let b_data: Vec<Vec<C>> = fixtures.iter().map(|f| f.b.clone()).collect();
        let batchw = [2usize];
        let a_shape = stack_shape(&batchw, &[mw, nw], order);
        let b_shape = stack_shape(&batchw, &[mw, k], order);
        let plan = lstsq_plan(&a_shape, &b_shape, order, "lstsq")?;
        let mut a = upload_stack::<D>(&a_data, &batchw, &[mw, nw], order, &dev);
        let b = upload_stack::<D>(&b_data, &batchw, &[mw, k], order, &dev);
        let b_saved = mirror::host_raw(&b);
        let out = D::mirror(TensorReference::from(a.view_mut()), TensorReference::from(b.view()), None)?;
        let ev = evaluate_stack::<D>(&out, &plan, order, &batchw, false, &fixtures);
        let b_ok = raw_unchanged(&b, &b_saved);
        let ok = ev.ok && b_ok && ev.x_rel <= xtol && ev.s_rel <= stol;
        rep.line(
            ok,
            &format!(
                "A6-stack dtype={} batch=[2] form=matrix shape=4x8 kinds=Full,Deficient order={} shapes_ok={} b_unchanged={b_ok} {}",
                D::LABEL,
                order_name(order),
                ev.shapes_ok,
                row(ev.x_rel, ev.s_rel, ev.res_rel, &ev.ranks, &ev.exp_ranks)
            ),
        );
    }
    Ok(())
}

/* #endregion */

/* #region broadcast */

fn run_broadcast_all(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    macro_rules! dispatch {
        ($fnname:ident) => {{
            $fnname::<F32Dtype>(rep)?;
            $fnname::<F64Dtype>(rep)?;
            $fnname::<C32Dtype>(rep)?;
            $fnname::<C64Dtype>(rep)?;
        }};
    }
    dispatch!(broadcast_all_dtypes);
    Ok(())
}

fn broadcast_case<D: ProbeDtype>(
    rep: &mut Report,
    dev: &DeviceCuda,
    order: FlagOrder,
    a_batch: &[usize],
    b_batch: &[usize],
    is_vec: bool,
    tag: &str,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let xtol = if D::LABEL.contains("64") { 2e-11 } else { 2e-4 };
    let stol = if D::LABEL.contains("64") { 2e-12 } else { 2e-6 };
    let rtol = if D::LABEL.contains("64") { 2e-10 } else { 2e-3 };
    let m = 8;
    let n = 4;
    let k = if is_vec { 1 } else { 2 };
    let f = fixture_k("", m, n, k, 1.0, D::EPS, Kind::Full, Nonfinite::None, D::IS_COMPLEX);
    let a_len = shape_size(a_batch);
    let b_len = shape_size(b_batch);
    let a_data = vec![f.a.clone(); a_len];
    let b_data = vec![f.b.clone(); b_len];
    let a_inner = [m, n];
    let b_inner = if is_vec { vec![m] } else { vec![m, k] };
    let a_shape = stack_shape(a_batch, &a_inner, order);
    let b_shape = stack_shape(b_batch, &b_inner, order);
    let plan = lstsq_plan(&a_shape, &b_shape, order, "lstsq")?;
    let mut a = upload_stack::<D>(&a_data, a_batch, &a_inner, order, dev);
    let b = upload_stack::<D>(&b_data, b_batch, &b_inner, order, dev);
    let a_saved = mirror::host_raw(&a);
    let b_saved = mirror::host_raw(&b);
    let out = match D::mirror(TensorReference::from(a.view_mut()), TensorReference::from(b.view()), None) {
        Ok(o) => o,
        Err(e) => {
            rep.line(false, &format!("{tag} order={} mirror_err={e}", order_name(order)));
            return Ok(());
        },
    };
    let fixtures = vec![f; shape_size(&plan.batch_out)];
    let ev = evaluate_stack::<D>(&out, &plan, order, &plan.batch_out, is_vec, &fixtures);
    let a_broadcast = a_batch != plan.batch_out.as_slice();
    let b_broadcast = b_batch != plan.batch_out.as_slice();
    let a_unchanged = raw_unchanged(&a, &a_saved);
    let b_unchanged = raw_unchanged(&b, &b_saved);
    let a_ok = if a_broadcast { a_unchanged } else { true };
    let ok = ev.ok
        && ev.x_rel <= xtol
        && ev.s_rel <= stol
        && (!ev.res_ok || ev.res_rel <= rtol)
        && a_ok
        && b_unchanged;
    let _ = b_broadcast;
    rep.line(
        ok,
        &format!(
            "A6-broadcast dtype={} a_batch={:?} b_batch={:?} form={} order={} shapes_ok={} a_broadcast={a_broadcast} a_unchanged={a_unchanged} b_unchanged={b_unchanged} {}",
            D::LABEL,
            a_batch,
            b_batch,
            if is_vec { "vector" } else { "matrix" },
            order_name(order),
            ev.shapes_ok,
            row(ev.x_rel, ev.s_rel, ev.res_rel, &ev.ranks, &ev.exp_ranks)
        ),
    );
    Ok(())
}

fn broadcast_all_dtypes<D: ProbeDtype>(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        let cases: [(&[usize], &[usize], bool); 4] = [
            (&[1], &[2], false),
            (&[2], &[1], false),
            (&[1], &[2], true),
            (&[2], &[1], true),
        ];
        for (a_batch, b_batch, is_vec) in cases {
            let tag = format!("A6-broadcast dtype={}", D::LABEL);
            broadcast_case::<D>(rep, &dev, order, a_batch, b_batch, is_vec, &tag)?;
        }
    }
    Ok(())
}

/* #endregion */


/* #region padded matching-order ownership */

fn padded_case<D: ProbeDtype>(
    rep: &mut Report,
    dev: &DeviceCuda,
    order: FlagOrder,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let xtol = if D::LABEL.contains("64") { 2e-11 } else { 2e-4 };
    let stol = if D::LABEL.contains("64") { 2e-12 } else { 2e-6 };
    let rtol = if D::LABEL.contains("64") { 2e-10 } else { 2e-3 };
    let (m, n, k) = (8usize, 4usize, 2usize);
    let ld = match order {
        RowMajor => n + 4,
        ColMajor => m + 4,
    };
    let f = fixture_k("", m, n, k, 1.0, D::EPS, Kind::Full, Nonfinite::None, D::IS_COMPLEX);
    let (mut a, expected_raw, mask) = make_padded::<D>(&f.a, &[m, n], order, ld, dev);
    let before_logical = host_flat(&a);
    let offsets = padded_logical_offsets(&[m, n], order, ld);
    let b = upload_2d::<D>(&f.b, m, k, order, dev);
    let b_saved = mirror::host_raw(&b);
    let plan = lstsq_plan(&[m, n], &[m, k], order, "lstsq")?;
    let out = match D::mirror(
        TensorReference::from(a.view_mut().into_dim::<IxD>()),
        TensorReference::from(b.view().into_dim::<IxD>()),
        None,
    ) {
        Ok(o) => o,
        Err(e) => {
            rep.line(false, &format!("A6-padded dtype={} order={} mirror_err={e}", D::LABEL, order_name(order)));
            return Ok(());
        },
    };
    let raw_after = mirror::host_raw(&a);
    let padding_untouched = mask
        .iter()
        .enumerate()
        .all(|(i, &is_logical)| is_logical || raw_after[i] == expected_raw[i]);
    let mut diff_count = 0usize;
    for (ci, &off) in offsets.iter().enumerate() {
        if raw_after[off] != before_logical[ci] {
            diff_count += 1;
        }
    }
    let destroyed = diff_count > 0;
    let b_ok = raw_unchanged(&b, &b_saved);
    let ev = evaluate_stack::<D>(&out, &plan, order, &[], false, std::slice::from_ref(&f));
    let ok = ev.ok && padding_untouched && destroyed && b_ok && ev.x_rel <= xtol && ev.s_rel <= stol && (!ev.res_ok || ev.res_rel <= rtol);
    rep.line(
        ok,
        &format!(
            "A6-padded dtype={} order={} shape=8x4 ld={ld} padding_untouched={padding_untouched} logical_destroyed={destroyed} diff_cells={diff_count} b_unchanged={b_ok} shapes_ok={} {}",
            D::LABEL,
            order_name(order),
            ev.shapes_ok,
            row(ev.x_rel, ev.s_rel, ev.res_rel, &ev.ranks, &ev.exp_ranks)
        ),
    );
    Ok(())
}

fn padded_logical_offsets(shape: &[usize], order: FlagOrder, ld: usize) -> Vec<usize> {
    let strides = match order {
        RowMajor => vec![ld as isize, 1],
        ColMajor => vec![1, ld as isize],
    };
    (0..shape_size(shape))
        .map(|ci| {
            let coords = decode_c(ci, shape);
            let mut off = 0isize;
            for d in 0..shape.len() {
                off += coords[d] as isize * strides[d];
            }
            off as usize
        })
        .collect()
}

fn run_padded_all(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    macro_rules! dispatch {
        ($fnname:ident) => {{
            $fnname::<F32Dtype>(rep)?;
            $fnname::<F64Dtype>(rep)?;
            $fnname::<C32Dtype>(rep)?;
            $fnname::<C64Dtype>(rep)?;
        }};
    }
    dispatch!(padded_all_dtypes);
    Ok(())
}

fn padded_all_dtypes<D: ProbeDtype>(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        padded_case::<D>(rep, &dev, order)?;
    }
    Ok(())
}

/// Replicate the shared `test_lstsq_inplace` padded row-major vs column-major
/// destroyed-logical-region comparison on the exact shared data.
fn run_shared_inplace(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    use super::dtypes::F64Dtype;
    let (m, n, k) = (6usize, 4usize, 2usize);
    let a_data: Vec<C> = (0..m * n).map(|j| (((j * 7 + 3) % 11) as f64 / 3.0 - 1.5, 0.0)).collect();
    let b_data: Vec<C> = (0..m * k).map(|j| (((j * 5 + 1) % 7) as f64 / 2.0 - 1.5, 0.0)).collect();

    let mut dev_ro = DeviceCuda::new(0);
    dev_ro.set_default_order(RowMajor);
    let mut dev_cm = DeviceCuda::new(0);
    dev_cm.set_default_order(ColMajor);

    // Row-major padded buffer [m+4, n+4], sliced to the leading m x n logical block.
    let mut buf_ro = upload_2d::<F64Dtype>(&vec![(0.0, 0.0); (m + 4) * (n + 4)], m + 4, n + 4, RowMajor, &dev_ro);
    let a_ro = upload_2d::<F64Dtype>(&a_data, m, n, RowMajor, &dev_ro);
    buf_ro.i_mut((0..m, 0..n)).assign_f(a_ro.view())?;
    let mut a_pad_ro = buf_ro.i((0..m, 0..n)).into_owned_keep_layout().into_dim::<Ix2>();
    let b_ro = upload_2d::<F64Dtype>(&b_data, m, k, RowMajor, &dev_ro);
    let out_ro = F64Dtype::mirror(
        TensorReference::from(a_pad_ro.view_mut().into_dim::<IxD>()),
        TensorReference::from(b_ro.view().into_dim::<IxD>()),
        None,
    )?;
    let raw_ro = mirror::host_raw(&a_pad_ro);
    let offs_ro = logical_offsets_from_view(&a_pad_ro);
    let ro_destroyed: Vec<f64> = offs_ro.iter().map(|&o| raw_ro[o]).collect();
    let pad_mask_ro = offsets_mask(raw_ro.len(), &offs_ro);
    let pad_ro_untouched = pad_mask_ro
        .iter()
        .enumerate()
        .all(|(i, &is_log)| is_log || raw_ro[i] == 0.0);

    // Column-major F-order direct tensor, matching shared test's `a_cm`.
    let mut a_cm = upload_2d::<F64Dtype>(&a_data, m, n, ColMajor, &dev_cm);
    let b_cm = upload_2d::<F64Dtype>(&b_data, m, k, ColMajor, &dev_cm);
    let out_cm = F64Dtype::mirror(
        TensorReference::from(a_cm.view_mut().into_dim::<IxD>()),
        TensorReference::from(b_cm.view().into_dim::<IxD>()),
        None,
    )?;
    let cm_destroyed = host_flat(&a_cm);
    let ro_vs_cm = ro_destroyed
        .iter()
        .zip(&cm_destroyed)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);

    // Column-major padded buffer, sliced leading m x n; compare destroyed logical region to row-major.
    let mut buf_cm = upload_2d::<F64Dtype>(&vec![(0.0, 0.0); (m + 4) * (n + 4)], m + 4, n + 4, ColMajor, &dev_cm);
    let a_cm_log = upload_2d::<F64Dtype>(&a_data, m, n, ColMajor, &dev_cm);
    buf_cm.i_mut((0..m, 0..n)).assign_f(a_cm_log.view())?;
    let mut a_pad_cm = buf_cm.i((0..m, 0..n)).into_owned_keep_layout().into_dim::<Ix2>();
    let b_cm2 = upload_2d::<F64Dtype>(&b_data, m, k, ColMajor, &dev_cm);
    let out_cm_pad = F64Dtype::mirror(
        TensorReference::from(a_pad_cm.view_mut().into_dim::<IxD>()),
        TensorReference::from(b_cm2.view().into_dim::<IxD>()),
        None,
    )?;
    let raw_cm_pad = mirror::host_raw(&a_pad_cm);
    let offs_cm = logical_offsets_from_view(&a_pad_cm);
    let cm_pad_destroyed: Vec<f64> = offs_cm.iter().map(|&o| raw_cm_pad[o]).collect();
    let pad_mask_cm = offsets_mask(raw_cm_pad.len(), &offs_cm);
    let pad_cm_untouched = pad_mask_cm
        .iter()
        .enumerate()
        .all(|(i, &is_log)| is_log || raw_cm_pad[i] == 0.0);
    let cm_pad_vs_ro = cm_pad_destroyed
        .iter()
        .zip(&ro_destroyed)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);

    // Immutable reference call for value agreement (shared test's `reference`).
    let a_ref = upload_2d::<F64Dtype>(&a_data, m, n, RowMajor, &dev_ro);
    let b_ref = upload_2d::<F64Dtype>(&b_data, m, k, RowMajor, &dev_ro);
    let out_ref = F64Dtype::mirror(
        TensorReference::from(a_ref.view().into_dim::<IxD>()),
        TensorReference::from(b_ref.view().into_dim::<IxD>()),
        None,
    )?;
    let x_ref = host_flat(&out_ref.x);
    let s_ref = host_flat(&out_ref.s);
    let res_ref = host_flat(&out_ref.residuals);
    let rank_ref = host_rank(&out_ref.rank);
    let values_match = |out: &MirrorOut<f64, f64>| -> bool {
        let x = host_flat(&out.x);
        let s = host_flat(&out.s);
        let r = host_flat(&out.residuals);
        let rk = host_rank(&out.rank);
        x.iter().zip(&x_ref).all(|(a, b)| (a - b).abs() <= 1e-10)
            && s.iter().zip(&s_ref).all(|(a, b)| (a - b).abs() <= 1e-10)
            && r.iter().zip(&res_ref).all(|(a, b)| (a - b).abs() <= 1e-10)
            && rk == rank_ref
    };
    let values_ok = values_match(&out_ro) && values_match(&out_cm) && values_match(&out_cm_pad);
    let shared_assert_ok = ro_vs_cm <= 1e-10;
    rep.line(
        shared_assert_ok,
        &format!(
            "A6-shared-inplace dtype=f64 shape=6x4 k=2 case=rowmajor-padded-vs-colmajor-cm shared_assertion_would_pass={shared_assert_ok} ro_padded_vs_cm_maxdiff={ro_vs_cm:.3e} pad_ro_untouched={pad_ro_untouched} values_match={values_ok}"
        ),
    );
    rep.line(
        cm_pad_vs_ro <= 1e-10 && pad_cm_untouched && values_ok,
        &format!(
            "A6-shared-inplace dtype=f64 shape=6x4 k=2 case=colmajor-padded-vs-rowmajor-measurement cm_padded_vs_ro_maxdiff={cm_pad_vs_ro:.3e} pad_cm_untouched={pad_cm_untouched} values_match={values_ok}"
        ),
    );
    Ok(())
}

fn offsets_mask(len: usize, offsets: &[usize]) -> Vec<bool> {
    let mut mask = vec![false; len];
    for &o in offsets {
        mask[o] = true;
    }
    mask
}

fn logical_offsets_from_view<T>(t: &Tensor<T, DeviceCuda, Ix2>) -> Vec<usize>
where
    T: CudaDType + Clone + Send + Sync + 'static,
{
    let shape = *t.shape();
    let strides = *t.layout().stride();
    let mut out = Vec::with_capacity(shape_size(&shape));
    for ci in 0..shape_size(&shape) {
        let coords = decode_c(ci, &shape);
        let mut off = 0isize;
        for d in 0..2 {
            off += coords[d] as isize * strides[d];
        }
        out.push(off as usize);
    }
    out
}

/* #endregion */

/* #region ownership routes */

fn ownership_routes_case<D: ProbeDtype>(
    rep: &mut Report,
    dev: &DeviceCuda,
    order: FlagOrder,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let xtol = if D::LABEL.contains("64") { 2e-11 } else { 2e-4 };
    let stol = if D::LABEL.contains("64") { 2e-12 } else { 2e-6 };
    let rtol = if D::LABEL.contains("64") { 2e-10 } else { 2e-3 };
    let other = match order {
        RowMajor => ColMajor,
        ColMajor => RowMajor,
    };
    let (m, n, k) = (8usize, 4usize, 2usize);
    let f = fixture_k("", m, n, k, 1.0, D::EPS, Kind::Full, Nonfinite::None, D::IS_COMPLEX);
    let b = upload_2d::<D>(&f.b, m, k, order, dev);
    let b_saved = mirror::host_raw(&b);
    let plan = lstsq_plan(&[m, n], &[m, k], order, "lstsq")?;
    let eval_out = |out: &MirrorOut<D::T, D::R>| {
        let ev = evaluate_stack::<D>(out, &plan, order, &[], false, std::slice::from_ref(&f));
        ev.ok && ev.x_rel <= xtol && ev.s_rel <= stol && (!ev.res_ok || ev.res_rel <= rtol)
    };

    // in-order tall mutable: consumed
    let mut a_in = upload_2d::<D>(&f.a, m, n, order, dev);
    let a_in_before = mirror::host_raw(&a_in);
    let out_in = D::mirror(
        TensorReference::from(a_in.view_mut().into_dim::<IxD>()),
        TensorReference::from(b.view().into_dim::<IxD>()),
        None,
    )?;
    let a_in_after = mirror::host_raw(&a_in);
    let inorder_consumed = a_in_after != a_in_before;
    let inorder_ok = eval_out(&out_in);

    // off-order mutable: untouched
    let mut a_off = upload_2d::<D>(&f.a, m, n, other, dev);
    let a_off_saved = mirror::host_raw(&a_off);
    let out_off = D::mirror(
        TensorReference::from(a_off.view_mut().into_dim::<IxD>()),
        TensorReference::from(b.view().into_dim::<IxD>()),
        None,
    )?;
    let offorder_unchanged = raw_unchanged(&a_off, &a_off_saved);
    let offorder_ok = eval_out(&out_off);

    // immutable in-order view: untouched
    let a_imm = upload_2d::<D>(&f.a, m, n, order, dev);
    let a_imm_saved = mirror::host_raw(&a_imm);
    let out_imm = D::mirror(
        TensorReference::from(a_imm.view().into_dim::<IxD>()),
        TensorReference::from(b.view().into_dim::<IxD>()),
        None,
    )?;
    let immutable_unchanged = raw_unchanged(&a_imm, &a_imm_saved);
    let immutable_ok = eval_out(&out_imm);

    // local owned in-order tensor entering through the same mutable-view
    // conversion as the public owned overload: consumed in place.
    let mut a_own_in = upload_2d::<D>(&f.a, m, n, order, dev);
    let a_own_in_before = mirror::host_raw(&a_own_in);
    let out_own_in = D::mirror(
        TensorReference::from(a_own_in.view_mut().into_dim::<IxD>()),
        TensorReference::from(b.view().into_dim::<IxD>()),
        None,
    )?;
    let a_own_in_after = mirror::host_raw(&a_own_in);
    let owned_inorder_consumed = a_own_in_after != a_own_in_before;
    let owned_inorder_ok = eval_out(&out_own_in);

    // local owned off-order tensor entering through a mutable view: untouched
    // (copied because the layout is not the call order).
    let mut a_own_off = upload_2d::<D>(&f.a, m, n, other, dev);
    let a_own_off_saved = mirror::host_raw(&a_own_off);
    let out_own_off = D::mirror(
        TensorReference::from(a_own_off.view_mut().into_dim::<IxD>()),
        TensorReference::from(b.view().into_dim::<IxD>()),
        None,
    )?;
    let offorder_local_unchanged = raw_unchanged(&a_own_off, &a_own_off_saved);
    let offorder_local_ok = eval_out(&out_own_off);

    let b_ok = raw_unchanged(&b, &b_saved);
    let ok = inorder_ok
        && offorder_ok
        && immutable_ok
        && owned_inorder_ok
        && offorder_local_ok
        && inorder_consumed
        && owned_inorder_consumed
        && offorder_unchanged
        && immutable_unchanged
        && offorder_local_unchanged
        && b_ok;
    rep.line(
        ok,
        &format!(
            "A6-owner dtype={} order={} inorder_consumed={inorder_consumed} owned_inorder_local_consumed={owned_inorder_consumed} offorder_mut_unchanged={offorder_unchanged} offorder_local_unchanged={offorder_local_unchanged} immutable_unchanged={immutable_unchanged} b_unchanged={b_ok} results_ok={}",
            D::LABEL,
            order_name(order),
            inorder_ok && offorder_ok && immutable_ok && owned_inorder_ok && offorder_local_ok
        ),
    );
    Ok(())
}

fn run_ownership_routes_all(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    macro_rules! dispatch {
        ($fnname:ident) => {{
            $fnname::<F32Dtype>(rep)?;
            $fnname::<F64Dtype>(rep)?;
            $fnname::<C32Dtype>(rep)?;
            $fnname::<C64Dtype>(rep)?;
        }};
    }
    dispatch!(ownership_routes_all_dtypes);
    Ok(())
}

fn ownership_routes_all_dtypes<D: ProbeDtype>(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        ownership_routes_case::<D>(rep, &dev, order)?;
    }
    Ok(())
}

/* #endregion */

/* #region wide mutable a untouched */

fn wide_case<D: ProbeDtype>(
    rep: &mut Report,
    dev: &DeviceCuda,
    order: FlagOrder,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let xtol = if D::LABEL.contains("64") { 2e-11 } else { 2e-4 };
    let stol = if D::LABEL.contains("64") { 2e-12 } else { 2e-6 };
    let (m, n, k) = (4usize, 8usize, 2usize);
    let other = match order {
        RowMajor => ColMajor,
        ColMajor => RowMajor,
    };
    let f = fixture_k("", m, n, k, 1.0, D::EPS, Kind::Full, Nonfinite::None, D::IS_COMPLEX);
    let b = upload_2d::<D>(&f.b, m, k, order, dev);
    let b_saved = mirror::host_raw(&b);
    let plan = lstsq_plan(&[m, n], &[m, k], order, "lstsq")?;
    let eval_out = |out: &MirrorOut<D::T, D::R>| {
        let ev = evaluate_stack::<D>(out, &plan, order, &[], false, std::slice::from_ref(&f));
        ev.ok && ev.x_rel <= xtol && ev.s_rel <= stol
    };

    // in-order wide mutable a
    let mut a_in = upload_2d::<D>(&f.a, m, n, order, dev);
    let a_in_saved = mirror::host_raw(&a_in);
    let out_in = D::mirror(
        TensorReference::from(a_in.view_mut().into_dim::<IxD>()),
        TensorReference::from(b.view().into_dim::<IxD>()),
        None,
    )?;
    let inorder_untouched = raw_unchanged(&a_in, &a_in_saved);

    // padded wide mutable a
    let ld = match order {
        RowMajor => n + 4,
        ColMajor => m + 4,
    };
    let (mut a_pad, expected_raw, _mask) = make_padded::<D>(&f.a, &[m, n], order, ld, dev);
    let out_pad = D::mirror(
        TensorReference::from(a_pad.view_mut().into_dim::<IxD>()),
        TensorReference::from(b.view().into_dim::<IxD>()),
        None,
    )?;
    let padded_untouched = mirror::host_raw(&a_pad) == expected_raw;

    // off-order wide mutable a
    let mut a_off = upload_2d::<D>(&f.a, m, n, other, dev);
    let a_off_saved = mirror::host_raw(&a_off);
    let out_off = D::mirror(
        TensorReference::from(a_off.view_mut().into_dim::<IxD>()),
        TensorReference::from(b.view().into_dim::<IxD>()),
        None,
    )?;
    let offorder_untouched = raw_unchanged(&a_off, &a_off_saved);

    let b_ok = raw_unchanged(&b, &b_saved);
    let results_ok = eval_out(&out_in) && eval_out(&out_pad) && eval_out(&out_off);
    let ok = inorder_untouched && padded_untouched && offorder_untouched && b_ok && results_ok;
    rep.line(
        ok,
        &format!(
            "A6-wide dtype={} order={} inorder_mut_untouched={inorder_untouched} padded_mut_untouched={padded_untouched} offorder_mut_untouched={offorder_untouched} b_unchanged={b_ok} results_ok={results_ok}",
            D::LABEL,
            order_name(order)
        ),
    );
    Ok(())
}

fn run_wide_all(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    macro_rules! dispatch {
        ($fnname:ident) => {{
            $fnname::<F32Dtype>(rep)?;
            $fnname::<F64Dtype>(rep)?;
            $fnname::<C32Dtype>(rep)?;
            $fnname::<C64Dtype>(rep)?;
        }};
    }
    dispatch!(wide_all_dtypes);
    Ok(())
}

fn wide_all_dtypes<D: ProbeDtype>(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        wide_case::<D>(rep, &dev, order)?;
    }
    Ok(())
}

/* #endregion */

/* #region zero-size and empty batch */

fn no_gesvd_device(order: FlagOrder) -> DeviceCuda {
    let mut flags = CudaRuntimeFlags::default();
    flags.compute_fallback = vec![
        ComputeRule::for_dtype_f::<f32>(ComputePolicy::Emulated).unwrap(),
        ComputeRule::for_dtype_f::<f64>(ComputePolicy::Emulated).unwrap(),
        ComputeRule::for_dtype_f::<num::Complex<f32>>(ComputePolicy::Emulated).unwrap(),
        ComputeRule::for_dtype_f::<num::Complex<f64>>(ComputePolicy::Emulated).unwrap(),
    ];
    flags.verify_compute = true;
    flags.linalg_check_info = true;
    let mut dev = DeviceCuda::new(0).with_flags(flags);
    dev.set_default_order(order);
    dev
}

fn zero_size_all_dtypes<D: ProbeDtype>(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let xtol = if D::LABEL.contains("64") { 2e-11 } else { 2e-4 };
    let rtol = if D::LABEL.contains("64") { 2e-10 } else { 2e-3 };
    let _ = xtol;
    for order in [RowMajor, ColMajor] {
        let dev = no_gesvd_device(order);
        // m=0, n=4: x zeros [n,k], s empty, rank 0, residual empty.
        for (is_vec, k) in [(false, 2usize), (true, 1usize)] {
            let m = 0usize;
            let n = 4usize;
            let f = fixture_k("", m, n, k, 1.0, D::EPS, Kind::Full, Nonfinite::None, D::IS_COMPLEX);
            let a_shape = stack_shape(&[], &[m, n], order);
            let b_shape = if is_vec { vec![m] } else { vec![m, k] };
            let plan = lstsq_plan(&a_shape, &b_shape, order, "lstsq")?;
            let mut a = upload_2d::<D>(&f.a, m, n, order, &dev).into_dim::<IxD>();
            let b_data: Vec<C> = if is_vec { f.b[..m].to_vec() } else { f.b.clone() };
            let mut b = if is_vec {
                upload_vec::<D>(&b_data, &dev).into_dim::<IxD>()
            } else {
                upload_2d::<D>(&b_data, m, k, order, &dev).into_dim::<IxD>()
            };
            let _ = &mut a;
            let out = D::mirror(TensorReference::from(a.view_mut()), TensorReference::from(b.view()), None)?;
            let poison = rstsr_cuda::linalg::poisoned_f(&dev)?;
            let shapes_ok = out.x.shape() == plan.x_shape(order).as_slice()
                && out.s.shape() == plan.s_shape(order).as_slice()
                && out.rank.shape() == plan.rank_shape().as_slice()
                && out.residuals.shape() == plan.residual_shape(order).as_slice();
            let x_h: Vec<C> = host_flat(&out.x).iter().map(|v| D::parts_t(*v)).collect();
            let x_zero = x_h.iter().all(|v| v.0 == 0.0 && v.1 == 0.0);
            let ranks = host_rank(&out.rank);
            let s_empty = host_flat(&out.s).is_empty();
            let res_empty = host_flat(&out.residuals).is_empty();
            let ok = shapes_ok && x_zero && s_empty && ranks == vec![0] && res_empty && poison.is_none();
            rep.line(
                ok,
                &format!(
                    "A6-zero dtype={} order={} m=0 n=4 form={} shapes_ok={shapes_ok} x_zero={x_zero} s_empty={s_empty} rank={ranks:?} res_empty={res_empty} no_gesvd_witness_clean={}",
                    D::LABEL,
                    order_name(order),
                    if is_vec { "vector" } else { "matrix" },
                    poison.is_none()
                ),
            );
        }

        // n=0, m=4: residual sums |b|^2; x empty n x k; s empty; rank 0.
        for (is_vec, k) in [(false, 2usize), (true, 1usize)] {
            let m = 4usize;
            let n = 0usize;
            let f = fixture_k("", m, n, k, 1.0, D::EPS, Kind::Full, Nonfinite::None, D::IS_COMPLEX);
            let a_shape = stack_shape(&[], &[m, n], order);
            let b_shape = if is_vec { vec![m] } else { vec![m, k] };
            let plan = lstsq_plan(&a_shape, &b_shape, order, "lstsq")?;
            let mut a = upload_2d::<D>(&f.a, m, n, order, &dev).into_dim::<IxD>();
            let b_data: Vec<C> = if is_vec { f.b[..m].to_vec() } else { f.b.clone() };
            let mut b = if is_vec {
                upload_vec::<D>(&b_data, &dev).into_dim::<IxD>()
            } else {
                upload_2d::<D>(&b_data, m, k, order, &dev).into_dim::<IxD>()
            };
            let _ = &mut a;
            let out = D::mirror(TensorReference::from(a.view_mut()), TensorReference::from(b.view()), None)?;
            let poison = rstsr_cuda::linalg::poisoned_f(&dev)?;
            let shapes_ok = out.x.shape() == plan.x_shape(order).as_slice()
                && out.s.shape() == plan.s_shape(order).as_slice()
                && out.rank.shape() == plan.rank_shape().as_slice()
                && out.residuals.shape() == plan.residual_shape(order).as_slice();
            let ranks = host_rank(&out.rank);
            let x_empty = host_flat(&out.x).is_empty();
            let s_empty = host_flat(&out.s).is_empty();
            let res_h: Vec<f64> = host_flat(&out.residuals).iter().map(|v| D::real_r(*v)).collect();
            let res_ok = if is_vec {
                res_h.len() == 1 && (res_h[0] - f.residual_expected[0]).abs() <= rtol * f.residual_expected[0].abs().max(1e-300)
            } else {
                res_h.len() == k
                    && res_h
                        .iter()
                        .zip(&f.residual_expected)
                        .all(|(g, e)| (g - e).abs() <= rtol * e.abs().max(1e-300))
            };
            let ok = shapes_ok && x_empty && s_empty && ranks == vec![0] && res_ok && poison.is_none();
            rep.line(
                ok,
                &format!(
                    "A6-zero dtype={} order={} m=4 n=0 form={} shapes_ok={shapes_ok} x_empty={x_empty} s_empty={s_empty} rank={ranks:?} residual_sums={res_ok} no_gesvd_witness_clean={}",
                    D::LABEL,
                    order_name(order),
                    if is_vec { "vector" } else { "matrix" },
                    poison.is_none()
                ),
            );
        }

        // both zero: m=0, n=0; matrix and vector.
        for (is_vec, k) in [(false, 2usize), (true, 1usize)] {
            let (m, n) = (0usize, 0usize);
            let f = fixture_k("", m, n, k, 1.0, D::EPS, Kind::Zero, Nonfinite::None, D::IS_COMPLEX);
            let a_shape = stack_shape(&[], &[m, n], order);
            let b_shape = if is_vec { vec![m] } else { vec![m, k] };
            let plan = lstsq_plan(&a_shape, &b_shape, order, "lstsq")?;
            let mut a = upload_2d::<D>(&f.a, m, n, order, &dev).into_dim::<IxD>();
            let b_data: Vec<C> = if is_vec { f.b[..m].to_vec() } else { f.b.clone() };
            let mut b = if is_vec {
                upload_vec::<D>(&b_data, &dev).into_dim::<IxD>()
            } else {
                upload_2d::<D>(&b_data, m, k, order, &dev).into_dim::<IxD>()
            };
            let _ = &mut a;
            let out = D::mirror(TensorReference::from(a.view_mut()), TensorReference::from(b.view()), None)?;
            let poison = rstsr_cuda::linalg::poisoned_f(&dev)?;
            let shapes_ok = out.x.shape() == plan.x_shape(order).as_slice()
                && out.s.shape() == plan.s_shape(order).as_slice()
                && out.rank.shape() == plan.rank_shape().as_slice()
                && out.residuals.shape() == plan.residual_shape(order).as_slice();
            let ranks = host_rank(&out.rank);
            let empty = host_flat(&out.x).is_empty()
                && host_flat(&out.s).is_empty()
                && host_flat(&out.residuals).is_empty()
                && ranks == vec![0];
            let ok = shapes_ok && empty && poison.is_none();
            rep.line(
                ok,
                &format!(
                    "A6-zero dtype={} order={} m=0 n=0 form={} shapes_ok={shapes_ok} all_empty={empty} no_gesvd_witness_clean={}",
                    D::LABEL,
                    order_name(order),
                    if is_vec { "vector" } else { "matrix" },
                    poison.is_none()
                ),
            );
        }

        // empty batch [0]: matrix, vector, k=0, and n=0 residual-shape.
        for (is_vec, k, m, n, label) in [
            (false, 2usize, 4usize, 4usize, "batch0-matrix"),
            (true, 1usize, 6usize, 4usize, "batch0-vector"),
            (false, 0usize, 4usize, 4usize, "batch0-k0"),
            (false, 2usize, 4usize, 0usize, "batch0-n0"),
        ] {
            let batch = [0usize];
            let a_shape = stack_shape(&batch, &[m, n], order);
            let b_inner = if is_vec { vec![m] } else { vec![m, k] };
            let b_shape = stack_shape(&batch, &b_inner, order);
            let plan = lstsq_plan(&a_shape, &b_shape, order, "lstsq")?;
            let mut a = upload_logical::<D>(&[], &a_shape, order, &dev);
            let mut b = upload_logical::<D>(&[], &b_shape, order, &dev);
            let out = D::mirror(TensorReference::from(a.view_mut()), TensorReference::from(b.view()), None)?;
            let poison = rstsr_cuda::linalg::poisoned_f(&dev)?;
            let shapes_ok = out.x.shape() == plan.x_shape(order).as_slice()
                && out.s.shape() == plan.s_shape(order).as_slice()
                && out.rank.shape() == plan.rank_shape().as_slice()
                && out.residuals.shape() == plan.residual_shape(order).as_slice();
            let empty = host_flat(&out.x).is_empty()
                && host_flat(&out.s).is_empty()
                && host_flat(&out.rank).is_empty()
                && host_flat(&out.residuals).is_empty();
            let ok = shapes_ok && empty && poison.is_none();
            rep.line(
                ok,
                &format!(
                    "A6-zero dtype={} order={} empty_batch={label} shapes_ok={shapes_ok} all_empty={empty} no_gesvd_witness_clean={}",
                    D::LABEL,
                    order_name(order),
                    poison.is_none()
                ),
            );
        }
    }
    Ok(())
}

fn run_zero_size_all(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    macro_rules! dispatch {
        ($fnname:ident) => {{
            $fnname::<F32Dtype>(rep)?;
            $fnname::<F64Dtype>(rep)?;
            $fnname::<C32Dtype>(rep)?;
            $fnname::<C64Dtype>(rep)?;
        }};
    }
    dispatch!(zero_size_all_dtypes);
    Ok(())
}

/* #endregion */

/* #region residual helpers and b layouts */

fn residual_helper_all_dtypes<D: ProbeDtype>(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let rtol = if D::LABEL.contains("64") { 2e-10 } else { 2e-3 };
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        let other = match order {
            RowMajor => ColMajor,
            ColMajor => RowMajor,
        };

        // 1. strided submatrix (neither c- nor f-contiguous): slice of 6x10 buffer
        let (rows, cols) = (6usize, 10usize);
        let big: Vec<C> = (0..rows * cols)
            .map(|idx| {
                let re = ((idx * 5 + 1) % 13) as f64 / 3.0 - 2.0;
                let im = if D::IS_COMPLEX { ((idx * 7 + 3) % 9) as f64 / 4.0 - 1.0 } else { 0.0 };
                (re, im)
            })
            .collect();
        let big_t = upload_2d::<D>(&big, rows, cols, RowMajor, &dev);
        let big_view = big_t.view();
        let sub = big_view.i((0..4, 1..9)).into_dim::<Ix2>();
        let got = D::residual_sums(sub, &dev)?;
        let got_h: Vec<f64> = host_flat(&got).iter().map(|v| D::real_r(*v)).collect();
        let sub_owned = big_view.i((0..4, 1..9)).into_dim::<Ix2>().into_owned();
        let sub_host: Vec<C> = host_flat(&sub_owned).iter().map(|v| D::parts_t(*v)).collect();
        let mut exp = vec![0.0; 8];
        for i in 0..4 {
            for j in 0..8 {
                exp[j] += cnorm2(sub_host[i * 8 + j]);
            }
        }
        let rel = max_rel(&got_h, &exp);
        rep.line(
            rel <= rtol,
            &format!(
                "A6-residual-helper dtype={} order={} case=strided-noncontig rel={rel:.3e}",
                D::LABEL,
                order_name(order)
            ),
        );

        // 2. padded residual [4,8] with padding sentinel
        let data: Vec<C> = (0..32)
            .map(|idx| {
                let re = ((idx * 3 + 2) % 11) as f64 / 2.0 - 2.0;
                let im = if D::IS_COMPLEX { ((idx * 5 + 1) % 7) as f64 / 3.0 - 1.0 } else { 0.0 };
                (re, im)
            })
            .collect();
        let ld = match order {
            RowMajor => 12,
            ColMajor => 8,
        };
        let (pad, _raw, _mask) = make_padded::<D>(&data, &[4, 8], order, ld, &dev);
        let got = D::residual_sums(pad.view(), &dev)?;
        let got_h: Vec<f64> = host_flat(&got).iter().map(|v| D::real_r(*v)).collect();
        let pad_host: Vec<C> = host_flat(&pad).iter().map(|v| D::parts_t(*v)).collect();
        let mut exp = vec![0.0; 8];
        for i in 0..4 {
            for j in 0..8 {
                exp[j] += cnorm2(pad_host[i * 8 + j]);
            }
        }
        let rel = max_rel(&got_h, &exp);
        rep.line(
            rel <= rtol,
            &format!(
                "A6-residual-helper dtype={} order={} case=padded rel={rel:.3e}",
                D::LABEL,
                order_name(order)
            ),
        );

        // 3. broadcast residual [4,1] -> [4,8]
        let col: Vec<C> = (0..4)
            .map(|i| {
                let re = (i as f64 + 1.0) / 2.0;
                let im = if D::IS_COMPLEX { (i as f64) / 3.0 } else { 0.0 };
                (re, im)
            })
            .collect();
        let col_t = upload_2d::<D>(&col, 4, 1, order, &dev);
        let bcast = col_t.broadcast_to([4, 8]);
        let got = D::residual_sums(bcast.view(), &dev)?;
        let got_h: Vec<f64> = host_flat(&got).iter().map(|v| D::real_r(*v)).collect();
        let col_host: Vec<C> = host_flat(&col_t).iter().map(|v| D::parts_t(*v)).collect();
        let sum: f64 = col_host.iter().map(|v| cnorm2(*v)).sum();
        let exp = vec![sum; 8];
        let rel = max_rel(&got_h, &exp);
        rep.line(
            rel <= rtol,
            &format!(
                "A6-residual-helper dtype={} order={} case=broadcast rel={rel:.3e}",
                D::LABEL,
                order_name(order)
            ),
        );

        // 4. off-order contiguous residual (c_contig on ColMajor, f_contig on RowMajor)
        let off_t = upload_2d::<D>(&data, 4, 8, other, &dev);
        let got = D::residual_sums(off_t.view(), &dev)?;
        let got_h: Vec<f64> = host_flat(&got).iter().map(|v| D::real_r(*v)).collect();
        let off_host: Vec<C> = host_flat(&off_t).iter().map(|v| D::parts_t(*v)).collect();
        let mut exp = vec![0.0; 8];
        for i in 0..4 {
            for j in 0..8 {
                exp[j] += cnorm2(off_host[i * 8 + j]);
            }
        }
        let rel = max_rel(&got_h, &exp);
        rep.line(
            rel <= rtol,
            &format!(
                "A6-residual-helper dtype={} order={} case=off-order-contig rel={rel:.3e}",
                D::LABEL,
                order_name(order)
            ),
        );
    }
    Ok(())
}

fn max_rel(got: &[f64], exp: &[f64]) -> f64 {
    got.iter()
        .zip(exp)
        .map(|(g, e)| if e.abs() > 0.0 { (g - e).abs() / e.abs() } else { g.abs() })
        .fold(0.0, f64::max)
}

fn run_residual_helpers_all(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    macro_rules! dispatch {
        ($fnname:ident) => {{
            $fnname::<F32Dtype>(rep)?;
            $fnname::<F64Dtype>(rep)?;
            $fnname::<C32Dtype>(rep)?;
            $fnname::<C64Dtype>(rep)?;
        }};
    }
    dispatch!(residual_helper_all_dtypes);
    Ok(())
}

/* #endregion */


/* #region b layout / broadcast at mirror level */

fn b_layout_all_dtypes<D: ProbeDtype>(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let xtol = if D::LABEL.contains("64") { 2e-11 } else { 2e-4 };
    let stol = if D::LABEL.contains("64") { 2e-12 } else { 2e-6 };
    let rtol = if D::LABEL.contains("64") { 2e-10 } else { 2e-3 };
    let (m, n, k) = (8usize, 4usize, 2usize);
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        let other = match order {
            RowMajor => ColMajor,
            ColMajor => RowMajor,
        };
        let f = fixture_k("", m, n, k, 1.0, D::EPS, Kind::Full, Nonfinite::None, D::IS_COMPLEX);
        let plan = lstsq_plan(&[m, n], &[m, k], order, "lstsq")?;
        let eval_ok = |out: &MirrorOut<D::T, D::R>| {
            let ev = evaluate_stack::<D>(out, &plan, order, &[], false, std::slice::from_ref(&f));
            ev.ok && ev.x_rel <= xtol && ev.s_rel <= stol && (!ev.res_ok || ev.res_rel <= rtol)
        };

        // padded read-only b
        let ld = match order {
            RowMajor => k + 4,
            ColMajor => m + 4,
        };
        let (b_pad, _b_expected_raw, b_mask) = make_padded::<D>(&f.b, &[m, k], order, ld, &dev);
        let b_pad_saved = mirror::host_raw(&b_pad);
        let mut a = upload_2d::<D>(&f.a, m, n, order, &dev);
        let out = D::mirror(
            TensorReference::from(a.view_mut().into_dim::<IxD>()),
            TensorReference::from(b_pad.view().into_dim::<IxD>()),
            None,
        )?;
        let b_pad_after = mirror::host_raw(&b_pad);
        let b_pad_ok = b_pad_after == b_pad_saved
            && b_mask.iter().enumerate().all(|(i, &is_log)| is_log || b_pad_after[i] == b_pad_saved[i]);
        rep.line(
            b_pad_ok && eval_ok(&out),
            &format!(
                "A6-b-layout dtype={} order={} case=padded b_unchanged={b_pad_ok} results_ok={}",
                D::LABEL,
                order_name(order),
                eval_ok(&out)
            ),
        );

        // off-order read-only b
        let b_off = upload_2d::<D>(&f.b, m, k, other, &dev);
        let b_off_saved = mirror::host_raw(&b_off);
        let mut a = upload_2d::<D>(&f.a, m, n, order, &dev);
        let out = D::mirror(
            TensorReference::from(a.view_mut().into_dim::<IxD>()),
            TensorReference::from(b_off.view().into_dim::<IxD>()),
            None,
        )?;
        let b_off_ok = raw_unchanged(&b_off, &b_off_saved);
        rep.line(
            b_off_ok && eval_ok(&out),
            &format!(
                "A6-b-layout dtype={} order={} case=off-order b_unchanged={b_off_ok} results_ok={}",
                D::LABEL,
                order_name(order),
                eval_ok(&out)
            ),
        );

        // strided, offset b view: inner block of a larger padded buffer
        let big_rows = m + 2;
        let big_cols = k + 2;
        let mut big_data = vec![(0.0, 0.0); big_rows * big_cols];
        for i in 0..m {
            for j in 0..k {
                big_data[(i + 1) * big_cols + (j + 1)] = f.b[i * k + j];
            }
        }
        let big_ld = match order {
            RowMajor => big_cols + 3,
            ColMajor => big_rows + 3,
        };
        let (b_big, b_big_expected, _mask) = make_padded::<D>(&big_data, &[big_rows, big_cols], order, big_ld, &dev);
        let big_view = b_big.view();
        let b_sub = big_view.i((1..m + 1, 1..k + 1)).into_dim::<Ix2>();
        let mut a = upload_2d::<D>(&f.a, m, n, order, &dev);
        let out = D::mirror(
            TensorReference::from(a.view_mut().into_dim::<IxD>()),
            TensorReference::from(b_sub.into_dim::<IxD>()),
            None,
        )?;
        let b_big_ok = mirror::host_raw(&b_big) == b_big_expected;
        rep.line(
            b_big_ok && eval_ok(&out),
            &format!(
                "A6-b-layout dtype={} order={} case=strided-offset b_unchanged={b_big_ok} results_ok={}",
                D::LABEL,
                order_name(order),
                eval_ok(&out)
            ),
        );
    }
    Ok(())
}

fn run_b_layout_all(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    macro_rules! dispatch {
        ($fnname:ident) => {{
            $fnname::<F32Dtype>(rep)?;
            $fnname::<F64Dtype>(rep)?;
            $fnname::<C32Dtype>(rep)?;
            $fnname::<C64Dtype>(rep)?;
        }};
    }
    dispatch!(b_layout_all_dtypes);
    Ok(())
}

/* #endregion */

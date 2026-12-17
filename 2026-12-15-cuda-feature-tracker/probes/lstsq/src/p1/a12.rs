//! A12: isolated micro-checks for the risky constructs the planned entry uses,
//! plus an evidence ledger for constructs exercised in earlier Gate A sections.

use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::*;
use rstsr_linalg_traits::stack::{StackLayout, stack_slice_at, stack_slice_at_mut};

use super::dtypes::F64Dtype;
use super::mirror::host_flat;
use super::*;

fn check_layout_contig(c: &Tensor<f64, DeviceCuda, IxD>, shape: &[usize], order: FlagOrder) -> bool {
    let exp = contiguous_strides(shape, order);
    let got = c.layout().stride();
    c.layout().offset() == 0 && c.shape() == shape && got.len() == exp.len() && got.iter().zip(&exp).all(|(a, b)| a == b)
}

fn to_c(v: &[f64]) -> Vec<C> {
    v.iter().map(|&x| (x, 0.0)).collect()
}

fn float_slice_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn micro_stack_writes(rep: &mut Report, order: FlagOrder) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let dev = {
        let mut d = DeviceCuda::new(0);
        d.set_default_order(order);
        d
    };
    let b = 2usize;
    let n = 2usize;
    let k = 2usize;
    // matrix-form outputs: x [n,k] per slice, s [n], rank scalar, residuals [k]
    // RowMajor batch-first shapes: [b,n,k], [b,n], [b], [b,k]
    // ColMajor batch-last shapes: [n,k,b], [n,b], [b], [k,b]
    let matrix_shapes: Vec<Vec<usize>> = match order {
        RowMajor => vec![vec![b, n, k], vec![b, n], vec![b], vec![b, k]],
        ColMajor => vec![vec![n, k, b], vec![n, b], vec![b], vec![k, b]],
    };
    let mut x: Tensor<f64, DeviceCuda, IxD> = zeros_f((matrix_shapes[0].clone(), &dev))?.into_dim::<IxD>();
    let mut s: Tensor<f64, DeviceCuda, IxD> = zeros_f((matrix_shapes[1].clone(), &dev))?.into_dim::<IxD>();
    let mut rank: Tensor<usize, DeviceCuda, IxD> = zeros_f((matrix_shapes[2].clone(), &dev))?.into_dim::<IxD>();
    let mut res: Tensor<f64, DeviceCuda, IxD> = zeros_f((matrix_shapes[3].clone(), &dev))?.into_dim::<IxD>();
    let x_stack = StackLayout::new(x.view().layout(), 2, order)?;
    let s_stack = StackLayout::new(s.view().layout(), 1, order)?;
    let rank_stack = StackLayout::new(rank.view().layout(), 0, order)?;
    let res_stack = StackLayout::new(res.view().layout(), 1, order)?;

    let xs = [
        vec![1.0, 2.0, 3.0, 4.0],
        vec![-1.0, 0.5, 2.5, -3.5],
    ];
    let ss = [vec![9.0, 8.0], vec![7.0, 6.0]];
    let rs = [vec![11.0, -12.0], vec![13.0, -14.0]];
    let ranks = [2usize, 1usize];
    for i in 0..b {
        let x_slice = stack_slice_at_mut(x.view_mut(), &x_stack, i)?;
        let x_i = upload_2d::<F64Dtype>(&to_c(&xs[i]), n, k, RowMajor, &dev);
        x_slice.into_dim::<Ix2>().assign_f(x_i.view())?;
        let mut s_slice = stack_slice_at_mut(s.view_mut(), &s_stack, i)?.into_dim::<Ix1>();
        let s_i = upload_vec::<F64Dtype>(&to_c(&ss[i]), &dev);
        s_slice.assign_f(s_i.view())?;
        let mut rank_slice = stack_slice_at_mut(rank.view_mut(), &rank_stack, i)?;
        rank_slice.fill_f(ranks[i])?;
        let mut res_slice = stack_slice_at_mut(res.view_mut(), &res_stack, i)?.into_dim::<Ix1>();
        let r_i = upload_vec::<F64Dtype>(&to_c(&rs[i]), &dev);
        res_slice.assign_f(r_i.view())?;
    }
    let mut ok = true;
    for i in 0..b {
        let xi = host_flat(&stack_slice_at(x.view(), &x_stack, i)?.into_dim::<Ix2>().to_owned());
        let si = host_flat(&stack_slice_at(s.view(), &s_stack, i)?.into_dim::<Ix1>().to_owned());
        let ri = host_flat(&stack_slice_at(res.view(), &res_stack, i)?.into_dim::<Ix1>().to_owned());
        let rki = host_flat(&stack_slice_at(rank.view(), &rank_stack, i)?.to_owned());
        ok &= float_slice_eq(&xi, &xs[i])
            && float_slice_eq(&si, &ss[i])
            && float_slice_eq(&ri, &rs[i])
            && rki == vec![ranks[i]];
    }
    // vector form: x [n] per slice, 0-D residual per slice, 0-D rank.
    let vec_shapes: Vec<Vec<usize>> = match order {
        RowMajor => vec![vec![b, n], vec![b]],
        ColMajor => vec![vec![n, b], vec![b]],
    };
    let mut xv: Tensor<f64, DeviceCuda, IxD> = zeros_f((vec_shapes[0].clone(), &dev))?.into_dim::<IxD>();
    let mut rv: Tensor<f64, DeviceCuda, IxD> = zeros_f((vec_shapes[1].clone(), &dev))?.into_dim::<IxD>();
    let mut rankv: Tensor<usize, DeviceCuda, IxD> = zeros_f(([b], &dev))?.into_dim::<IxD>();
    let xv_stack = StackLayout::new(xv.view().layout(), 1, order)?;
    let rv_stack = StackLayout::new(rv.view().layout(), 0, order)?;
    let rankv_stack = StackLayout::new(rankv.view().layout(), 0, order)?;
    let xvs = [vec![21.0, 22.0], vec![-23.0, 24.0]];
    let rvs = [31.0, -32.0];
    for i in 0..b {
        let x_slice = stack_slice_at_mut(xv.view_mut(), &xv_stack, i)?;
        let x_i = upload_2d::<F64Dtype>(&to_c(&xvs[i]), n, 1, RowMajor, &dev);
        x_slice.into_dim::<Ix1>().assign_f(x_i.i((.., 0)))?;
        let mut res_slice = stack_slice_at_mut(rv.view_mut(), &rv_stack, i)?;
        let r_i = upload_vec::<F64Dtype>(&to_c(&[rvs[i]]), &dev);
        res_slice.assign_f(r_i.i(0))?;
        let mut rank_slice = stack_slice_at_mut(rankv.view_mut(), &rankv_stack, i)?;
        rank_slice.fill_f(ranks[i])?;
    }
    let mut vok = true;
    for i in 0..b {
        let xi = host_flat(&stack_slice_at(xv.view(), &xv_stack, i)?.into_dim::<Ix1>().to_owned());
        let ri = host_flat(&stack_slice_at(rv.view(), &rv_stack, i)?.to_owned());
        let rki = host_flat(&stack_slice_at(rankv.view(), &rankv_stack, i)?.to_owned());
        vok &= float_slice_eq(&xi, &xvs[i]) && float_slice_eq(&ri, &[rvs[i]]) && rki == vec![ranks[i]];
    }
    rep.line(
        ok && vok,
        &format!(
            "A12-micro-stack order={} matrix_x_slice_write={} matrix_s_slice_write={} rank_fill_0d={} matrix_res_slice_write={} vector_x_slice_write={} vector_0d_res_write={} vector_rank_fill_0d={}",
            order_name(order), ok, ok, ok, ok, vok, vok, vok
        ),
    );
    let _ = (x, s, rank, res, xv, rv, rankv);
    Ok(())
}

fn micro_to_contig(rep: &mut Report, order: FlagOrder) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let dev = {
        let mut d = DeviceCuda::new(0);
        d.set_default_order(order);
        d
    };
    let m = 4usize;
    let n = 3usize;
    let ld = 7usize;
    let data: Vec<C> = (0..m * n).map(|i| (i as f64 + 0.25, 0.0)).collect();
    let (padded, _, _) = make_padded::<F64Dtype>(&data, &[m, n], RowMajor, ld, &dev);
    // offset + strided view: rows 1..m, all columns
    let pv = padded.view();
    let sub = pv.i((1..m, 0..n));
    let exp: Vec<f64> = data[n..].iter().map(|c| c.0).collect();
    let mut ok = true;
    let mut parts = String::new();
    for ord in [RowMajor, ColMajor] {
        let c = to_contig_f(&sub, ord)?.into_owned();
        let good = check_layout_contig(&c, &[m - 1, n], ord) && float_slice_eq(&host_flat(&c), &exp);
        ok &= good;
        parts.push_str(&format!(" strided_{:?}={}", ord, good));
    }
    // true stride-0 broadcast view: base [1, m, n] broadcast to [3, m, n].
    let exp_b: Vec<f64> = data.iter().map(|c| c.0).collect();
    let exp_b3: Vec<f64> = exp_b.iter().chain(exp_b.iter()).chain(exp_b.iter()).copied().collect();
    let mut stride_zero_all = true;
    for ord in [RowMajor, ColMajor] {
        let base = upload_logical::<F64Dtype>(&data, &[1, m, n], order, &dev);
        let base_view = base.view();
        let bc = base_view.broadcast_to(vec![3usize, m, n]);
        let stride_zero = bc.layout().stride().iter().any(|&s| s == 0);
        stride_zero_all &= stride_zero;
        let c = to_contig_f(&bc, ord)?.into_owned();
        let good = check_layout_contig(&c, &[3, m, n], ord) && float_slice_eq(&host_flat(&c), &exp_b3) && stride_zero;
        ok &= good;
        parts.push_str(&format!(" broadcast_{:?}={}", ord, good));
    }
    // offset subview sliced from a broadcast (batch index fixed): offset-only
    // materialization; the stride-0 batch dim is gone after indexing.
    let b = upload_logical::<F64Dtype>(&data, &[1, m, n], RowMajor, &dev);
    let bv = b.view();
    let bc = bv.broadcast_to(vec![3usize, m, n]);
    let bc_view = bc.view();
    let bsub = bc_view.i((2, .., ..));
    for ord in [RowMajor, ColMajor] {
        let c = to_contig_f(&bsub, ord)?.into_owned();
        let good = check_layout_contig(&c, &[m, n], ord) && float_slice_eq(&host_flat(&c), &exp_b);
        ok &= good;
        parts.push_str(&format!(" broadcast_offset_subview_{:?}={}", ord, good));
    }
    rep.line(
        ok,
        &format!(
            "A12-micro-to-contig order={} padded_view_ld={ld} true_stride0_detected={stride_zero_all}{parts}",
            order_name(order)
        ),
    );
    Ok(())
}

pub fn run(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    rep.begin("A12-RISKY-CONSTRUCTS");
    for order in [RowMajor, ColMajor] {
        micro_stack_writes(rep, order)?;
        micro_to_contig(rep, order)?;
    }
    // Evidence ledger for constructs exercised in earlier Gate A sections.
    // The 10 ledger rows are printed as LEDGER (not PASS/FAIL); one executable
    // A12-ledger-index check verifies every referenced section exists and is
    // green in this same Gate A invocation.
    let ledger: [(&str, &str, &[&str], &str); 10] = [
        (
            "direct-gesvd-mutable-and-padded-ownership",
            "covered",
            &["A6-PADDED-OWNERSHIP", "A6-INPLACE-SHARED-TEST", "A6-OWNERSHIP-ROUTES", "A6-WIDE-MUTABLE"],
            "direct GESVD consumes in-order tall mutable a (padded logical region destroyed, padding sentinel untouched), wide a untouched, shared in-place comparison passes; owned-local in-order/off-order views covered, public owned overload not called directly",
        ),
        (
            "with_slice_index-attribution",
            "covered-with-gap",
            &["A8-MIXED-BATCHES"],
            "A8-MIXED-BATCHES / A8-svd-slice lines via public rt::linalg::svd_f (slice 1 poison/checked attribution); planned source func_impl/svd.rs:54 and svdvals.rs:43; gap: mirror cannot call crate-private with_slice_index, so the lstsq entry wrapper itself is source-inspected only",
        ),
        (
            "mixed-complex-real-division",
            "covered",
            &["A1-MATRIX", "A2-VECTOR", "A5-INDEPENDENT-A-B", "A7-NEAR-CONSISTENT", "A10-SHARED-MANIFEST"],
            "c32/c64 exercised through A1/A2/A5/A7/A10 (z_raw / s and scaling by real s): all complex cells pass with finite correct x; mirror expression is exactly T / R",
        ),
        (
            "residual-helpers-strided-padded-broadcast",
            "covered",
            &["A6-RESIDUAL-HELPERS-AND-B"],
            "direct residual_sums on strided, padded, broadcast and off-order views; mirror b unchanged",
        ),
        (
            "vector-0d-residual-and-rank-fill",
            "covered",
            &["A12-RISKY-CONSTRUCTS", "A1-MATRIX", "A2-VECTOR", "A5-INDEPENDENT-A-B", "A6-STACKED-BATCH", "A8-MIXED-BATCHES"],
            "A12-micro-stack vector_0d_res_write=true rank_fill_0d=true; A1/A2/A5/A6/A8 vector residuals and batch ranks exercise the same writes end-to-end",
        ),
        (
            "to_contig-materialization",
            "covered",
            &["A12-RISKY-CONSTRUCTS", "A6-RESIDUAL-HELPERS-AND-B"],
            "A12-micro-to-contig offset/strided/padded views, a true stride-0 [3,m,n] broadcast tensor, and a broadcast offset subview, both orders; A6 residual helper path uses to_contig_f on padded/off-order inputs",
        ),
        (
            "linalg_check_info-error-path",
            "covered",
            &["A8-NONFINITE-A", "A8-NONFINITE-B", "A8-MIXED-BATCHES", "A8-GUARD-HELPERS"],
            "checked errors and poison records",
        ),
        (
            "rcond-nan-before-gesvd",
            "covered",
            &["A8-RCOND-NAN"],
            "all dtypes/orders/forms rejected before GESVD, a/b unchanged, poison clean",
        ),
        (
            "info0-invalid-s-guard",
            "covered",
            &["A8-NONFINITE-A"],
            "nonfinite A at 2x2 triggers GESVD info=0 + nonfinite S on CUDA 13.4 and takes the guard path; 8x4/4x8 trigger info=4 poison path",
        ),
        (
            "wide-a-untouched",
            "covered",
            &["A6-WIDE-MUTABLE"],
            "wide mutable a untouched both orders/padded/off-order",
        ),
    ];
    let mut index_ok = true;
    let mut index_parts = Vec::new();
    for (item, _status, sections, _evidence) in ledger {
        let green = sections.iter().all(|name| rep.sections.iter().any(|s| s.name == *name && s.fail == 0 && s.pass > 0));
        index_ok &= green;
        index_parts.push(format!("{item}:{}", if green { "green" } else { "MISSING_OR_RED" }));
    }
    rep.line(
        index_ok,
        &format!("A12-ledger-index ledger_rows=10 referenced_sections=[{}]", index_parts.join(" ")),
    );
    for (item, status, sections, evidence) in ledger {
        rep.raw(&format!(
            "LEDGER item={item} status={status} sections=[{}] evidence=\"{evidence}\"",
            sections.join(",")
        ));
    }
    rep.note("A12 evidence ledger: 10 items are printed as LEDGER rows (non-executable evidence index, excluded from Gate A pass/fail totals); the single executable A12-ledger-index check verifies every referenced section exists with pass>0 and fail=0 in this invocation.");
    rep.note("A12 NOT RUN: HIP/AMD host (hipSOLVER) and multi-toolkit CUDA 12.8.2/13.1/13.2/13.5 sweeps are not executed by this CUDA P1 probe; they remain merge gates (Q8) before merge.");
    rep.note("A12 residual gaps: (1) lstsq entry's own with_slice_index wrapper is source-inspected only (mirror passes slice index explicitly); (2) GESVD mutable destruction is proven through the mirror plus direct GESVD call, not a separately compiled production entry; (3) nonfinite A shape dependence (2x2 guard vs 8x4/4x8 info=4) is recorded on this CUDA 13.4/driver 595.112.07 runtime only; (4) the public owned overload is not called directly because the mirror takes TensorReference (owned-local views are covered in A6).");
    rep.section_counts("A12-RISKY-CONSTRUCTS");
    Ok(())
}

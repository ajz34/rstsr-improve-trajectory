//! Local route-neutral mirror of the planned CUDA `lstsq` reference
//! implementation and entry write loop.
//!
//! This module is probe-only. It deliberately mirrors the planned shape:
//! direct thin `GESVD` from a `TensorReference` (mutable inputs stay mutable,
//! so `GESVD` consumes them in place), one host read of `S`, the adopted
//! reference-LAPACK rank fold, unscaled `z_raw = U^H B`, `x = V_r (z_r / s_r)`,
//! projection residual `||b - U_n z_raw||^2`, and the CPU entry's stack-write
//! loop (with the planned CUDA deviations: `stack_slice_at_mut` + `fill_f` for
//! rank, and a 0-D write for the vector residual).
//!
//! It uses only public `rstsr` / `rstsr-cuda` / `rstsr-linalg-traits` APIs.
//! The one crate-private piece the mirror cannot call from outside
//! `rstsr-cuda` is `with_slice_index`; slice indices are passed explicitly to
//! the slice routine for diagnostics, and actual slice-index attribution is
//! exercised through the public `rt::linalg::svd_f` entry in Gate A.

use num::{Complex, Float};
use rstsr::prelude::*;
use rstsr_cuda::cusolver_wrap::scalar::CusolverScalar;
use rstsr_cuda::dtype::{CudaArith, CudaBlasFloat, CudaDType, CudaReal};
use rstsr_cuda::linalg::lapack_svd::gesvd::GESVD;
use rstsr_cuda::prelude_dev::*;
use rstsr_linalg_traits::stack::{StackLayout, lstsq_plan, stack_slice_at, stack_slice_at_mut};

/// Outputs of one mirror `lstsq` call, with the planned entry's shapes.
pub struct MirrorOut<T, R> {
    pub x: Tensor<T, DeviceCuda, IxD>,
    pub s: Tensor<R, DeviceCuda, IxD>,
    pub rank: Tensor<usize, DeviceCuda, IxD>,
    pub residuals: Tensor<R, DeviceCuda, IxD>,
}

/// Reference-LAPACK clamp used by the adopted rank contract:
/// `rcond <= 0` or `rcond >= 1` becomes `eps`. NaN is rejected before this.
pub fn effective_rcond<R: Float + Copy>(rcond: R) -> R {
    if rcond <= R::zero() || rcond >= R::one() { R::epsilon() } else { rcond }
}

/// Finite/nonnegative/nonincreasing `S` guard plus strict descending prefix
/// `s_i > rcond * s_max` on the effective cutoff. `None` means invalid `S`.
pub fn rank_prefix_from_s<R: Float + Copy>(s: &[R], rcond: R) -> Option<usize> {
    if s.iter().any(|v| !v.is_finite() || *v < R::zero()) {
        return None;
    }
    if s.windows(2).any(|w| w[0] < w[1]) {
        return None;
    }
    if s.is_empty() {
        return Some(0);
    }
    let rc = effective_rcond(rcond);
    let cutoff = rc * s[0];
    Some(s.iter().take_while(|v| **v > cutoff).count())
}

/// Checked-mode error text for the `info = 0` invalid-`S` guard, kept in one
/// place so pure helper tests can assert the exact wording.
pub fn invalid_s_error_message(slice_idx: usize) -> String {
    format!("cuda linalg: Lapack GESVD returned invalid singular values at slice {slice_idx} (info = 0)")
}

/// Host-side rank-only helper used by the probe's own metrics/diagnostics.
pub fn rank_from_host_s(s: &[f64], rcond: f64) -> usize {
    if s.is_empty() || !s[0].is_finite() {
        return 0;
    }
    let rc = if rcond <= 0.0 || rcond >= 1.0 { f64::EPSILON } else { rcond };
    let cutoff = rc * s[0];
    s.iter().take_while(|v| v.is_finite() && **v > cutoff).count()
}

/// Planned default cutoff: `eps * max(m, n)` in the scalar precision.
pub fn default_rcond<R: Float>(m: usize, n: usize) -> R {
    R::from(m.max(n)).unwrap() * R::epsilon()
}

type ResidualFn<T, R> = for<'a> fn(
    TensorView<'a, T, DeviceCuda, Ix2>,
    &DeviceCuda,
) -> Result<Tensor<R, DeviceCuda, Ix1>>;

macro_rules! residual_fn {
    ($name:ident, $t:ty, $r:ty) => {
        /// Projection-residual column sums: `sum_i |r[i, j]|^2`, materializing
        /// a value not contiguous in either order before the reduction.
        pub fn $name(
            x: TensorView<'_, $t, DeviceCuda, Ix2>,
            device: &DeviceCuda,
        ) -> Result<Tensor<$r, DeviceCuda, Ix1>> {
            let owned = if x.layout().c_contig() || x.layout().f_contig() {
                None
            } else {
                Some(to_contig_f(&x, device.default_order())?.into_owned())
            };
            let x = match &owned {
                Some(t) => t.view(),
                None => x,
            };
            let abs = abs_f(&x)?;
            let sq = mul_f(&abs, &abs)?;
            let sums = sum_with_args_f(&sq, (0, false))?;
            Ok(sums.into_dim::<Ix1>())
        }
    };
}

residual_fn!(residual_sums_f32, f32, f32);
residual_fn!(residual_sums_f64, f64, f64);
residual_fn!(residual_sums_c32, Complex<f32>, f32);
residual_fn!(residual_sums_c64, Complex<f64>, f64);

/// Apply the adopted `S` guard and pack a single-slice result.
#[allow(clippy::type_complexity)]
fn finish_slice<T, R>(
    n: usize,
    k: usize,
    m: usize,
    rank: usize,
    s: Tensor<R, DeviceCuda, Ix1>,
    x_opt: Option<Tensor<T, DeviceCuda, Ix2>>,
    residuals: Option<Tensor<R, DeviceCuda, Ix1>>,
    nan_t: fn() -> T,
    device: &DeviceCuda,
) -> Result<(Tensor<T, DeviceCuda, Ix2>, Tensor<R, DeviceCuda, Ix1>, usize, Option<Tensor<R, DeviceCuda, Ix1>>)>
where
    T: CudaBlasFloat<Real = R> + CudaDType + CusolverScalar + Clone + Send + Sync + 'static,
    R: CudaBlasFloat + CudaReal + CudaDType + CudaArith + Float + Clone + Send + Sync + 'static,
{
    let x = match x_opt {
        Some(x) => x,
        None => {
            let mut x: Tensor<T, DeviceCuda, Ix2> = zeros_f(([n, k], device))?.into_dim::<Ix2>();
            if n * k > 0 {
                x.fill_f(nan_t())?;
            }
            x
        },
    };
    let _ = m;
    Ok((x, s, rank, residuals))
}

/// The local mirror of the planned per-slice `ref_impl_lstsq_f`.
#[allow(clippy::type_complexity)]
fn mirror_slice<T, R>(
    a_ref: TensorReference<'_, T, DeviceCuda, Ix2>,
    b: TensorView<'_, T, DeviceCuda, Ix2>,
    rcond: R,
    slice_idx: usize,
    checked: bool,
    residual_sums: ResidualFn<T, R>,
    nan_t: fn() -> T,
) -> Result<(Tensor<T, DeviceCuda, Ix2>, Tensor<R, DeviceCuda, Ix1>, usize, Option<Tensor<R, DeviceCuda, Ix1>>)>
where
    T: CudaBlasFloat<Real = R> + CudaDType + CusolverScalar + Clone + Send + Sync + 'static,
    R: CudaBlasFloat + CudaReal + CudaDType + CudaArith + Float + Clone + Send + Sync + 'static + DTypeCastAPI<T>,
{
    let device = a_ref.device().clone();
    let [m, n] = *a_ref.shape();
    let [b_rows, k] = *b.shape();
    rstsr_assert_eq!(
        b_rows,
        m,
        InvalidLayout,
        "lstsq: b must have the same number of rows as a, got {} vs {m}",
        b_rows
    )?;
    if num::Float::is_nan(rcond) {
        return Err(rstsr_error!(InvalidValue, "lstsq: rcond must not be NaN"));
    }

    // zero-size: synthesize without GESVD, matching CPU GELSD.
    if m == 0 || n == 0 {
        let x: Tensor<T, DeviceCuda, Ix2> = zeros_f(([n, k], &device))?.into_dim::<Ix2>();
        let s: Tensor<R, DeviceCuda, Ix1> = zeros_f(([0], &device))?.into_dim::<Ix1>();
        let residuals = if n == 0 && m > 0 {
            if k == 0 {
                Some(zeros_f(([0], &device))?.into_dim::<Ix1>())
            } else {
                Some(residual_sums(b, &device)?)
            }
        } else {
            None
        };
        return finish_slice(n, k, m, 0, s, Some(x), residuals, nan_t, &device);
    }

    // direct thin GESVD from the TensorReference; `.a` consumes it without
    // `.view()`, preserving mutable ownership.
    let (s, u, vt, _superb) =
        GESVD::default().a(a_ref).full_matrices(false).compute_uv(true).build()?.run()?;
    let u = u.expect("thin GESVD must return U");
    let vt = vt.expect("thin GESVD must return VT");

    // one host read of S; the finite/order guard is folded on the host.
    let s_host: Vec<R> = host_flat(&s);
    let rank = match rank_prefix_from_s(&s_host, rcond) {
        Some(rank) => rank,
        None => {
            if checked {
                let msg = invalid_s_error_message(slice_idx);
                return Err(rstsr_error!(InvalidValue, "{}", msg));
            }
            return finish_slice(n, k, m, 0, s, None, None, nan_t, &device);
        },
    };

    if k == 0 {
        let x: Tensor<T, DeviceCuda, Ix2> = zeros_f(([n, 0], &device))?.into_dim::<Ix2>();
        let residuals = if m > n && rank == n {
            Some(zeros_f(([0], &device))?.into_dim::<Ix1>())
        } else {
            None
        };
        return finish_slice(n, k, m, rank, s, Some(x), residuals, nan_t, &device);
    }
    if rank == 0 {
        let x: Tensor<T, DeviceCuda, Ix2> = zeros_f(([n, k], &device))?.into_dim::<Ix2>();
        return finish_slice(n, k, m, rank, s, Some(x), None, nan_t, &device);
    }

    // z_raw = U^H b; z_scaled = z_raw[:rank] / s[:rank]; x = V_r z_scaled.
    let z_raw = matmul_f(u.view().into_reverse_axes().conj(), b.view())?;
    let z_scaled = z_raw.view().i((..rank, ..)) / s.view().i((..rank, None));
    let x = matmul_f(vt.view().i((..rank, ..)).into_reverse_axes().conj(), z_scaled)?.into_dim::<Ix2>();

    let residuals = if m > n && rank == n {
        let u_view = u.view();
        let un = u_view.i((.., ..rank));
        let r = b.view() - matmul_f(un, z_raw.view().i((..rank, ..)))?;
        Some(residual_sums(r.view().into_dim::<Ix2>(), &device)?)
    } else {
        None
    };
    finish_slice(n, k, m, rank, s, Some(x), residuals, nan_t, &device)
}

/// Local mirror of the planned entry (`blas_impl_lstsq_f`): shape/broadcast
/// planning, `overwritable_convert_with_order`, output allocation, the stack
/// write loop (rank `fill_f`, 0-D vector residual write, matrix residual
/// slice write), and one `mirror_slice` call per batch element.
pub fn mirror_lstsq_entry<T, R>(
    a: TensorReference<'_, T, DeviceCuda, IxD>,
    b: TensorReference<'_, T, DeviceCuda, IxD>,
    rcond: Option<R>,
    residual_sums: ResidualFn<T, R>,
    nan_t: fn() -> T,
) -> Result<MirrorOut<T, R>>
where
    T: CudaBlasFloat<Real = R> + CudaDType + CusolverScalar + Clone + Send + Sync + 'static,
    R: CudaBlasFloat + CudaReal + CudaDType + CudaArith + Float + Clone + Send + Sync + 'static + DTypeCastAPI<T>,
{
    let device = a.device().clone();
    let order = device.default_order();
    let plan = lstsq_plan(a.shape(), b.shape(), order, "lstsq")?;

    let rcond = rcond.unwrap_or_else(|| default_rcond::<R>(plan.m, plan.n));
    if num::Float::is_nan(rcond) {
        return Err(rstsr_error!(InvalidValue, "lstsq: rcond must not be NaN"));
    }

    let a_shape = plan.a_shape(order);
    let mut a_conv = if a.shape() == a_shape.as_slice() {
        overwritable_convert_with_order(a, order)?
    } else {
        overwritable_convert_with_order(TensorReference::from(a.broadcast_to(a_shape)), order)?
    };
    let b_bcast = b.broadcast_to(plan.b_shape(order));

    let mut x: Tensor<T, DeviceCuda, IxD> = zeros_f((plan.x_shape(order), &device))?.into_dim::<IxD>();
    let mut s: Tensor<R, DeviceCuda, IxD> = zeros_f((plan.s_shape(order), &device))?.into_dim::<IxD>();
    let mut rank: Tensor<usize, DeviceCuda, IxD> = zeros_f((plan.rank_shape(), &device))?.into_dim::<IxD>();
    let mut residuals: Tensor<R, DeviceCuda, IxD> = zeros_f((plan.residual_shape(order), &device))?.into_dim::<IxD>();

    let a_stack = StackLayout::new(a_conv.view().layout(), 2, order)?;
    let b_stack = StackLayout::new(b_bcast.layout(), if plan.is_vec { 1 } else { 2 }, order)?;
    let x_stack = StackLayout::new(x.layout(), if plan.is_vec { 1 } else { 2 }, order)?;
    let s_stack = StackLayout::new(s.layout(), 1, order)?;
    let rank_stack = StackLayout::new(rank.layout(), 0, order)?;
    let res_stack = StackLayout::new(residuals.layout(), if plan.is_vec { 0 } else { 1 }, order)?;

    for i in 0..a_stack.len() {
        let a_i = stack_slice_at_mut(a_conv.view_mut(), &a_stack, i)?.into_dim::<Ix2>();
        let b_i = stack_slice_at(b_bcast.view(), &b_stack, i)?;
        let b_i = if plan.is_vec { b_i.i((.., None)).into_dim::<Ix2>() } else { b_i.into_dim::<Ix2>() };
        // Planned wrapper: with_slice_index(i, || mirror_slice(...)). The
        // mirror passes `i` explicitly because with_slice_index is crate-private.
        let (x_i, s_i, rank_i, res_i) =
            mirror_slice(TensorReference::from(a_i), b_i.view(), rcond, i, device.flags().linalg_check_info, residual_sums, nan_t)?;

        let x_slice = stack_slice_at_mut(x.view_mut(), &x_stack, i)?;
        if plan.is_vec {
            x_slice.into_dim::<Ix1>().assign_f(x_i.i((.., 0)))?;
        } else {
            x_slice.into_dim::<Ix2>().assign_f(x_i)?;
        }
        let mut s_slice = stack_slice_at_mut(s.view_mut(), &s_stack, i)?.into_dim::<Ix1>();
        s_slice.assign_f(s_i.into_dim::<Ix1>())?;
        let mut rank_slice = stack_slice_at_mut(rank.view_mut(), &rank_stack, i)?;
        rank_slice.fill_f(rank_i)?;

        if plan.is_vec {
            if plan.m > plan.n {
                let mut res_slice = stack_slice_at_mut(residuals.view_mut(), &res_stack, i)?;
                match res_i {
                    Some(res_i) => res_slice.assign_f(res_i.i(0))?,
                    None => res_slice.fill_f(R::nan())?,
                }
            }
        } else {
            let mut res_slice = stack_slice_at_mut(residuals.view_mut(), &res_stack, i)?.into_dim::<Ix1>();
            match res_i {
                Some(res_i) => res_slice.assign_f(res_i)?,
                None => res_slice.fill_f(R::nan())?,
            }
        }
    }
    Ok(MirrorOut { x, s, rank, residuals })
}

/// Generic host read of a device tensor's logical values in C order.
pub fn host_flat<T, D>(t: &Tensor<T, DeviceCuda, D>) -> Vec<T>
where
    T: CudaDType + Clone + Send + Sync + 'static,
    D: DimAPI,
{
    let contig = t.to_contig(RowMajor);
    let v = DeviceToCpuAPI::<T>::to_cpu_vec(contig.storage()).rstsr_unwrap();
    let offset = contig.layout().offset();
    let size = contig.layout().size();
    v[offset..offset + size].to_vec()
}

/// Host read of the full underlying buffer of a device tensor (padding included).
pub fn host_raw<T, D>(t: &Tensor<T, DeviceCuda, D>) -> Vec<T>
where
    T: CudaDType + Clone + Send + Sync + 'static,
    D: DimAPI,
{
    DeviceToCpuAPI::<T>::to_cpu_vec(t.storage()).rstsr_unwrap()
}

/// Generic host read of a 2-D/other-rank tensor in C order.
pub fn host_nd<T, D>(t: &Tensor<T, DeviceCuda, D>) -> Vec<T>
where
    T: CudaDType + Clone + Send + Sync + 'static,
    D: DimAPI,
{
    let contig = t.to_contig(RowMajor);
    let v = DeviceToCpuAPI::<T>::to_cpu_vec(contig.storage()).rstsr_unwrap();
    let offset = contig.layout().offset();
    let size = contig.layout().size();
    v[offset..offset + size].to_vec()
}

/// Concrete helper: host rank vector of a `usize` CUDA tensor.
pub fn host_usize(t: &Tensor<usize, DeviceCuda, IxD>) -> Vec<usize> {
    let contig = t.to_contig(RowMajor);
    let v = DeviceToCpuAPI::<usize>::to_cpu_vec(contig.storage()).rstsr_unwrap();
    let offset = contig.layout().offset();
    let size = contig.layout().size();
    v[offset..offset + size].to_vec()
}

/// Concrete helper: `-0.0`/NaN-free copy of a rank vector for 0-D cells.
pub fn host_one_r<R: CudaDType + Clone + Send + Sync + 'static>(t: &Tensor<R, DeviceCuda, IxD>) -> Vec<R> {
    host_flat(t)
}

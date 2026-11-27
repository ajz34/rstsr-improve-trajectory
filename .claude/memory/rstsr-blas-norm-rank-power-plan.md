---
name: rstsr-blas-norm-rank-power-plan
description: "2026-11-27 campaign state: matrix_norm / vector_norm / matrix_rank / matrix_power on the BLAS devices PLANNED (DECISIONS D1-D15, PLAN B0-B5 in 2026-11-27-blas-norm-rank-power/), NOT implemented by the owner's instruction — wait for the go. Pure composition over existing blas_impl svdvals (GESDD compute_uv=false) + inv + batched matmul + core reductions; singular base with n<0 errors on BLAS (keep); MatrixRankRtol order notice is inverted (fix en route)."
metadata:
  type: project
---

Task directory: `2026-11-27-blas-norm-rank-power/` (`README.md`,
`DECISIONS.md`, `PLAN.md`; no grill — three inline questions, answers
transcribed in DECISIONS.md). rstsr base `2a19a51` (`main`, #174 merged;
`main` moved from `1c9ae54` *during* the survey, so rebase before the PR).
Branch to create on the go: `261127/blas-norm-rank-power`. Owner: "Not
start now." **Nothing edited in rstsr.**

## Decided shape (2026-11-27)

- One PR, five commits: B1 `blas_impl/norm.rs` (both norms), B2
  `blas_impl/{matrix_rank, matrix_power}.rs`, B3 the two order-notice doc
  fixes, B4 six test files + validator sections + 30 test symlinks, B5 one
  cheatsheet backend-notes bullet.
- Port verbatim from `faer_impl/` (owner's choice over a device-generic
  helper; consolidation is a follow-up). Bounds `T: BlasFloat`, `TR =
  T::Real`; `NormReal` is faer-gated and unusable from `blas_impl`.
- Norms / rank: read-only kinds, body on `TensorView`, output `IxD`
  (`usize` for the rank). `matrix_power`: `TensorReference` →
  `TensorMutable`, in place for owned / `TensorMut` (the `inv` rule):
  one `overwritable_convert_with_order`, `n < 0` inverted by
  `blas_impl_inv_f(converted.view_mut().into())?.clone_to_mut()`, the
  squaring reads `converted.view()`, result `assign_f`'d back.
- Singular base with `n < 0`: keep the BLAS `Err(InvalidValue)` (`GETRF`
  `info > 0` via `map_lapack_info`); faer returns NaN, NumPy raises.
  `[[1,2],[2,4]]` is the deterministic test (exact zero pivot).
- No `?LANGE` / `?NRM2` acceleration (follow-up), no f16/bf16.

## Findings worth keeping

- Every dependency exists: `blas_impl_svdvals_f` = GESDD with
  `compute_uv = false` (cheap, one call per slice); `blas_impl_inv_f`;
  device `matmul` batches with gemm per slice and reverses axes under
  ColMajor; `OpSumBoolAPI<D>` + generic `DeviceCreationAnyAPI<T>` give the
  `usize` rank. KML already symlinks `svdvals` / `inv` → all five devices.
- `blas_impl/` is compiled **per device crate** (`src/linalg_auto_impl/`
  symlinks, `crate::DeviceBLAS` alias); `rstsr-linalg-traits/src/lib.rs`
  never declares it. Inside those files `crate::` is the device crate —
  helpers come from `rstsr_linalg_traits::prelude_dev::*` (re-exports
  `stack::*`, `ref_impl_blas::*`, `traits_def::*`), siblings from
  `super::<entry>::`.
- **Doc bug**: `MatrixRankRtol`'s "Order notice" (`traits_def.rs:1036–1043`)
  and `faer_impl/matrix_rank.rs:12–16` say matrix axes are *leading* under
  row-major; the code (`batch_and_matrix_shape`, `stack_split_shape`), the
  `norm.rs` doc and the col-major tests say trailing under row-major /
  leading under col-major.
- Faer tests to port: `rstsr-linalg-traits/tests/test_faer_func/func_f64.rs:630–1041`.

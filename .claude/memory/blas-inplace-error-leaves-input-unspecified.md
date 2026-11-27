---
name: blas-inplace-error-leaves-input-unspecified
description: "BLAS in-place entries (inv; matrix_power with n<0) leave a `TensorMutable::Mut` input unspecified on error: GETRF overwrites the slice before info>0 is reported and the slices before the failing one are already processed; `ToBeCloned` inputs stay untouched (clone_to_mut is not reached). Document it, lock it with a test, tell users to pass a view."
metadata:
  type: reference
---

`ref_impl_inv_f` runs `GETRF` into the caller's buffer; on `info > 0`
(`map_lapack_info` -> `InvalidValue "Lapack GETRF (info = k)"`) the slice
holds its LU factors. `blas_impl_inv_f` / `blas_impl_matrix_power_f` loop
slice by slice and return the error before the call site's `clone_to_mut()`.

Observed on OpenBLAS (2026-11-27): stack `[[2,0],[0,2] | [1,2],[2,4]]`,
`matrix_power((a.view_mut(), -1))` -> `Err(InvalidValue)`, and afterwards
`[0.5, 0, 0, 0.5 | 2, 4, 0.5, 0]` (slot 0 inverted, slot 1 LU factors). A
view input (`Owned` work buffer) and a strided or off-order `view_mut`
(`ToBeCloned`) are left untouched.

- Documented in the `blas_impl/matrix_power.rs` module doc and the
  cheatsheet bullet; locked by the in-place cell of
  `test_matrix_power_singular_negative`.
- The same holds for `inv` itself (pre-existing, undocumented there).
- Assert the variant with
  `matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::InvalidValue(_))`
  (import `rstsr_core::prelude_dev::RSTSRError` in the test file).

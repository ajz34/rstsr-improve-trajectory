---
name: rstsr-blas-norm-rank-power
description: "2026-11-27: matrix_norm / vector_norm / matrix_rank / matrix_power IMPLEMENTED on the five BLAS devices — branch 261127/blas-norm-rank-power, five commits a729ed7..84e04f6, not pushed; 49 new tests green on OpenBLAS lapack+lapacke / MKL / AOCL, faer suite 70/70, clippy -D clean. Key mechanics: pinned TOut/Raw device-op bounds, in-place matrix_power via TensorMutable, singular base n<0 errors (GETRF info>0)."
metadata:
  type: project
---

Implemented 2026-11-27 (Asia/Shanghai). rstsr branch `261127/blas-norm-rank-power`
off `main` @ `2a19a51`, five commits `a729ed7` (norm entries),
`1c3d511` (rank + power entries), `9e3bc22` (order-notice doc fixes),
`ea1c43c` (tests + validators), `84e04f6` (cheatsheet bullet + lint). **Not
pushed**; PR `RESTGroup/rstsr` on the owner's word. Plan: see
[[rstsr-blas-norm-rank-power-plan]], task dir `2026-11-27-blas-norm-rank-power/`.

## What landed

- `blas_impl/{norm, matrix_rank, matrix_power}.rs` (verbatim port of the faer
  glue; svd path = `blas_impl_svdvals_f` GESDD no-UV; rank output
  `Tensor<usize, ..>`; `matrix_power` on `TensorMutable`: one
  `overwritable_convert_with_order`, `n < 0` inverted by
  `blas_impl_inv_f(converted.view_mut().into())?.clone_to_mut()`, squaring on
  `converted.view().into_owned()`, result `assign_f`'d back → owned/mutable
  inputs raised **in place**). 15 impl symlinks + 30 test symlinks.
- Semantics: faer parity everywhere except the decided divergence — singular
  base with `n < 0` errors (`GETRF` `info > 0` → `InvalidValue`; faer NaN,
  NumPy raises), locked by the `[[1,2],[2,4]]` test; a nearly singular base
  succeeds.
- Tests 49/49 on OpenBLAS lapack + lapacke, MKL, AOCL; faer suite 70/70
  (`cargo test -p rstsr-linalg-traits --features faer --test mod` — the
  target is named `mod`, a bare `cargo test` runs nothing). Fingerprints from
  new validator sections; the NumPy 4×4 `matrix_power` constants equal the
  faer tests' exactly (same manifest data).

## Gotchas that cost rounds (details in the task README)

- Device-op bounds for core ops on `DeviceBLAS` need **pinned assoc types**:
  `DeviceAPI<T::Real, Raw = Vec<T::Real>>` + `OpXxxAPI<.., TOut = T::Real>`
  (reductions/unaries/pow/greater) vs `OpMulAPI<TA, TB, TC, D>` (arithmetic
  family, output as generic). Written up as
  [[rstsr-core-op-trait-bounds]].
- Col-device stacked fixtures: batch axis is LAST — index slots with
  `i((.., .., k))`, place data at C-positions `r·nc·nb + c·nb + k`
  ([[rstsr-asarray-consumes-vec-in-memory-order]] re-learned); the strided
  cells need order-dependent shapes ([4,n,n] row / [n,n,4] col).
- `rt::eye` needs a result-type annotation (the `Inp` marker does not
  infer); `allclose` args are a bare `(rtol, atol)` tuple, not `Some(..)`;
  an in-place consumed input must not be re-asserted against the original.
- Reduction-sum fingerprints over 1e6 elements: `1e-6` tolerance where NumPy
  folds differently; SVD-based goldens stay at `1e-8`.

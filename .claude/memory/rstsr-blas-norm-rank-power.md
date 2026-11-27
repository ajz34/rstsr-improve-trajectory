---
name: rstsr-blas-norm-rank-power
description: "2026-11-27: matrix_norm / vector_norm / matrix_rank / matrix_power IMPLEMENTED on the five BLAS devices — branch 261127/blas-norm-rank-power, twelve commits a729ed7..db10133, pushed to ajz34, PR RESTGroup/rstsr#175 open with CI 12/12 (51 tests green on OpenBLAS lapack+lapacke / MKL / AOCL, faer 70/70). Key mechanics: pinned TOut/Raw device-op bounds, in-place matrix_power via TensorMutable, singular base n<0 errors (GETRF info>0) and leaves an in-place input unspecified; first CI head failed clippy's --all-targets --all-features build on a bare &[] shape assert."
metadata:
  type: project
---

Implemented 2026-11-27 (Asia/Shanghai). rstsr branch `261127/blas-norm-rank-power`
off `main` @ `2a19a51`, five commits `a729ed7` (norm entries),
`1c3d511` (rank + power entries), `9e3bc22` (order-notice doc fixes),
`ea1c43c` (tests + validators), `84e04f6` (cheatsheet bullet + lint), then
six review follow-ups `c5bb45a..234c183` and the CI fix `db10133`. Pushed to
`ajz34`; PR `RESTGroup/rstsr#175` open (CI 12/12 on `db10133`), not merged by
the agent. Plan: see
[[rstsr-blas-norm-rank-power-plan]], task dir `2026-11-27-blas-norm-rank-power/`.

## What landed

- `blas_impl/{norm, matrix_rank, matrix_power}.rs` (verbatim port of the faer
  glue; svd path = `blas_impl_svdvals_f` GESDD no-UV; rank output
  `Tensor<usize, ..>`; `matrix_power` on `TensorMutable`: one
  `overwritable_convert_with_order`, `n < 0` inverted by
  `blas_impl_inv_f(converted.view_mut().into())?.clone_to_mut()`, squaring on
  `converted.view()` (a `TensorView`; the base is copied only for odd
  `|n| >= 5`), result `assign_f`'d back → owned/mutable inputs raised
  **in place**). 15 impl symlinks + 30 test symlinks.
- Semantics: faer parity everywhere except the decided divergence — singular
  base with `n < 0` errors (`GETRF` `info > 0` → `InvalidValue`; faer NaN,
  NumPy raises), locked by the `[[1,2],[2,4]]` test; a nearly singular base
  succeeds. The error leaves an in-place input unspecified
  ([[blas-inplace-error-leaves-input-unspecified]]).
- Tests 48/48 (the "49" first recorded was off by one) on OpenBLAS lapack +
  lapacke, MKL, AOCL; faer suite 70/70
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

## Review follow-up (2026-11-27, six commits `c5bb45a..234c183`)

Owner: "fix all the parts you feel confident; not auto commit", then
"You can git commit" (six commits: rank validation, `power_of` view, docs,
cheatsheet, tests + validators, c64 Hermitian-rank + `(1+i)·I` power
cells). No
wrong-number/panic/aliasing bug; fixes (table in the task README): in-place
failure semantics documented + tested; `matrix_rank` rtol shape asserted to
equal the batch shape before the SVD; the on-order "off-order" in-place cells
replaced by real off-order + strided cells
([[blas-off-order-fixture-vs-device-order]]); cheatsheet bullet moved out of
the `cho_solve` sub-list; NumPy empty-norm sentence corrected in both
`norm.rs` module docs ([[numpy-empty-norm-orders]]); validators assert their
goldens; `test_matrix_rank_overloads` / `_rtol_shape` added
([[rstsr-linalg-dynamic-dim-outputs]]); `power_of` takes a view. Gate: fmt,
clippy `-D warnings` ×10 configs, OpenBLAS 248/248 full, 51/51 new subsets on
lapacke/MKL/AOCL, faer 70/70, cheatsheet 13/13. `cargo doc --deny warnings`
fails only on pre-existing `main` lints (`pinv` redundant link,
`rayon_auto_impl` `DeviceFaer` links). Open: same rtol-shape gap in
`faer_impl/matrix_rank.rs`.

## PR and CI (2026-11-27)

PR `RESTGroup/rstsr#175` (owner: "make PR, do not auto merge, track CI").
First head `234c183`: clippy red, `E0282` on the bare `&[]` shape asserts in
`test_norm_overloads`, on all five devices — CI clippy is
`--all-targets --all-features` ([[rstsr-ci-clippy-all-targets-all-features]]).
Fix `db10133` (`&[] as &[usize]`) → 12/12 green, merge state `CLEAN`, no
auto-merge. Bisect side effect: a stash/pop pair in the rstsr clone released
an old owner stash (recovered, rule in [[no-git-stash-in-rstsr]]).

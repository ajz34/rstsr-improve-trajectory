---
name: rstsr-blas-lu
description: "lu / lu_factor / lu_solve on the BLAS devices implemented (branch 261126/blas-lu, 2026-11-26, commits 0ab8e69..b5bf5dd, not pushed): SciPy semantics with p_indices=True, GETRF::run_with_info, packed + explicit factor forms of lu_solve incl. the nested ((lu, piv), b) form; green on OpenBLAS lapack/lapacke, MKL, AOCL"
metadata:
  type: project
---

2026-11-26. `lu`, `lu_factor`, `lu_solve` implemented in
`/home/a/rstsr_pack/rstsr` on branch `261126/blas-lu` (off `68f4891`), committed
on the owner's instruction as `0ab8e69..b5bf5dd` (driver, types/traits,
entries, tests, docs — each builds alone); not pushed, no PR yet. Decisions
D1–D23 and the plan are in
`2026-11-26-blas-lu/DECISIONS.md` / `PLAN.md`; what landed, the verification
matrix and the deviations in `2026-11-26-blas-lu/README.md`.

Surface: `rt::linalg::lu(a)` / `lu((a, permute_l))` →
`LuResult { p: Option<Tensor<usize, _>>, l, u }` with `A = L[P] @ U`
(SciPy `p_indices=True`; `permute_l` gives `p = None`, `l = P L`);
`lu_factor(a)` → `LuFactorResult { lu, piv }` (packed, 0-based LAPACK
pivots); `lu_solve((lu, piv, b[, FlagTrans]))`, the nested SciPy form
`lu_solve(((lu, piv), b[, FlagTrans]))`, `lu_solve((lu_factor(a), b))`,
`lu_solve((&factors, b))`, and `lu_solve((&lu_result, b))` for the explicit
factors of `lu` (must be unpermuted). Composition is `GETRF::run_with_info` +
row swaps + two `TRSM` (no `?GETRS`).

Facts worth keeping:
- `GETRF_::run()` still errors on a singular matrix (`info > 0`), by
  decision, because `det` / `slogdet` / `inv` rely on it; `lu` and
  `lu_factor` call `run_with_info()` and hand out the complete factors.
- The row-major LAPACKE bridge must write back for `info >= 0`; netlib
  `LAPACKE_dgetrf_work` writes back unconditionally.
- Per-slice `?GETRF` pivots → `p`: apply the swaps in reverse to `0..M`
  (`lu_ipiv_to_perm`); the inverse is `lu_perm_to_ipiv` (tail identity).
- An in-order owned / `TensorMut` input of `lu` and `lu_factor` is destroyed
  in place; an off-order mutable `lu` input is left untouched, an off-order
  mutable `lu_factor` input is written back; `lu_solve` solves an owned or
  mutable `b` in place when its batch needs no broadcast.

Verification: OpenBLAS `lapack` and `lapacke` 94 / 136 / 26 green; MKL 2026.1
and AOCL 5.3.0 LU subsets green under `lapack` and `lapacke` (MKL); BLIS /
KML / OpenBLAS `ilp64` compile-checked; clippy, fmt, docs and the rstsr
umbrella tests clean. The per-device symlinks are tracked files (mode
120000), staged like sources.

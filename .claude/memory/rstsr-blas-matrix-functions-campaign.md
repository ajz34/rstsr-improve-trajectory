---
name: rstsr-blas-matrix-functions-campaign
description: "2026-11-28 campaign: matrix functions on the BLAS devices on branch 261128/blas-matrix-functions (from main e1edfc8); task 1 = unsorted `schur` COMMITTED (`5463541..62292e5`, not pushed); task 2 = Schur family DECIDED (D1–D26 + D27/D28 from B1) and B1 `?TRSYL` driver IMPLEMENTED (uncommitted, gate green), B2–B6 pending; records in 2026-11-28-blas-matrix-functions/{schur,schur-family}/. No PR until the campaign's matrix functions are implemented; commits on the owner's word."
metadata:
  type: project
---

Task directory `2026-11-28-blas-matrix-functions/`; one grill subfolder per
task (`schur/` done; `schur-family/` round 1 issued; `expm/`, `funm/` to
open). Pre-grill record: `DISCUSSION.md` (+ addendum). Owner rules: BLAS devices only, no
faer; **no PR until the matrix functions are implemented** — commits, pushes
and PRs are the owner's call at each step; no rstsr edit before the word.

## `schur` (unsorted) — COMMITTED 2026-11-28 on the owner's word (six commits `5463541..62292e5` on `261128/blas-matrix-functions`, not pushed, no PR)

- Batches B1–B5 per `schur/PLAN.md`; verification matrix green: OpenBLAS
  lapack 110+260+28, lapacke 110+260, MKL lapack 110+260 (lapacke gees 7),
  AOCL 110+260, BLIS/KML/ilp64 check, validators, clippy/fmt/doc/cheatsheet.
- **Reviewed 2026-11-28** (two-axis) and fixed where confident — see
  `schur/PLAN.md` § "Review follow-up" and memory
  `rstsr-schur-review-followup`: the "clippy clean" above did NOT cover the
  `lapacke` feature (6 CI-breaking errors, now fixed); driver tests 7 → 18
  (layout matrix), linalg D19/D20 gaps closed. Committed after the owner's
  word (fix commit first, then driver / types / entry / tests / docs). D17
  settled by the owner (`clone_to_mut()` is the rule; GEES, POTRF and
  TRSM's empty-B path fixed, D18 erratum recorded).
- Fingerprint gotcha: the validator sorts each quantity ascending
  independently (`np.sort`); sorting eigenvalues by (re, im) then taking
  `|im|` gives a different fingerprint. `w` is read from T: 2x2 blocks give
  `a ± sqrt(-b·c) i`.
- LAPACKE `?gees_work` checks `ldvs >= n` unconditionally (jobvs-independent,
  unlike GEEV): with `vectors = false` the lapacke passthrough hands a
  scratch VS of `n × n` and `ldvs = MAX(1, n)`. `LAPACKE_dgees` writes
  through `sdim` — never pass null.
- ~~`vec![]` inside a `duplicate_item` body breaks the macro~~ disproven:
  the real trigger was deferred init (`let mut x;` + branch assignment);
  `x.is_null().then(|| vec![..])` is fine.

- rstsr branch `261128/blas-matrix-functions` from `main` `e1edfc8` (#176,
  the bounds refactor — so builders use `BlasDriverBaseAPI<T> +
  XxxDriverAPI<T>` and entries `LapackDriverAPI<T>` alone). Not pushed.
- Name `schur` (not `schur_unsorted`): SciPy default `output` and no
  `sort`, returns `T`, `Z` only; real input → real quasi-triangular form,
  complex input → complex form. `SchurResult<T, Z, S>` with `S =
  Option<usize>` (`sdim` always `None`, slot for a sorted form);
  `From<(T, Z)>` / `Into<(T, Z)>`.
- Driver: `GEESDriverAPI<T>` + `GEES_` builder (`vectors: bool`, keeps `w`
  the complex spectrum in its result) in `lapack_eig/gees.rs`; thunk
  `driver_impl/lapack/eig/gees.rs` (LAPACKE-translation with the RowMajor
  bridge) and passthrough `driver_impl/lapacke/eig/gees.rs` (high-level
  `LAPACKE_?gees`). `SORT='N'`, `select = None` are constants inside.
- Records: `schur/DECISIONS.md` (D1–D24), `schur/PLAN.md`, grill R1/R2.

## Facts worth keeping (measured, ctypes one library per process)

- `?GEES` with `SORT='N'` and a **NULL `select`** is bitwise identical to a
  dummy callback on system OpenBLAS 0.3.32, conda 0.3.34, MKL 2026.1
  (`MKL_THREADING_LAYER=GNU` needed for ctypes in this python env) and AOCL
  5.3.0. `n = 0` needs `lda = ldvs = 1`.
- Schur factors do **not** fingerprint across builds: real `T`/`Z` agree
  with SciPy only up to `n ≈ 7`, complex `T`/`Z` differ already at `n = 3`.
  Portable: the sorted spectrum (`≤ 8e-12`), `A = Z T Zᴴ`, unitary `Z`, the
  SciPy docstring 3×3 example (`fp(T) = 5.344552916503`,
  `fp(Z) = -0.119518079348`). So the 1024 fingerprints of `schur` are the
  spectrum values read from `T` (owner: "usual fingerprints at 1024, 1–4
  values"), never `fp(T)`/`fp(Z)`.
- MKL's optimal `lwork` for `gees` is `3n` at small `n`, OpenBLAS `34n` —
  query, never a formula.

## Owner notes given in the grill (record in module docs)

- Slices are `(..., N, N)` under row-major and `(N, N, ...)` under
  column-major devices; SciPy's `overwrite_a=True` ↔ `Tensor`/`TensorMut`
  (consumed), `False` ↔ `&TensorAny`/`TensorView` (read-only).

## Schur family (`sqrtm` / `logm` / `fractional_matrix_power` / `funm`) — DECIDED 2026-11-28 (D1–D26), B1 `?TRSYL` driver IMPLEMENTED 2026-11-28 (uncommitted in rstsr; D16 corrected: RowMajor checks `lda>=m`, `ldb>=n`, `ldc>=n` → `-7/-9/-11`; D27 `C` written back for `info >= 0`; D28 make_case padded variants carry different logical matrices — per-case logical references; TRSYL tests need triangular operands + pre-call `C` snapshot). Gate green: OpenBLAS lapack/lapacke, MKL, AOCL (129 each), zero-size, BLIS/KML/ilp64 check, clippy/fmt/doc/validators.

Record: `2026-11-28-blas-matrix-functions/schur-family/DECISIONS.md`
(D1–D26), `PLAN.md` (six batches). Owner's calls: **(B) the
`#[non_exhaustive]` `MatrixFunctionResult<Real, Complex>` enum for a real
input** (plain tensor for a complex input; `into_complex()` /
`into_real()` convenience; one variant per batch); **`funm` in this round**
(four entries; `signm` deferred); errors where no value exists (`logm`
singular → `InvalidValue`, no SciPy `1e-20` fudge), the value where one
exists (`sqrtm` singular → `inf` as SciPy); silent accuracy channel
("re-check `logm` once `expm` exists"); `rsf2csf` internal, raw in-order
buffers only (owner: "be careful on matrix/tensor stride"). Kernels in a
new `rstsr-blas-traits/src/matfun/` + tensor plumbing in
`rstsr-linalg-traits`; `TRSYL` driver/builder with the `GETRF`
`run_with_info` / `run` pair (`info > 0` valid); no `?LANV2` (closed form
`a ± sqrt(-bc) i`); triangular-input shortcuts; exact 1-norm instead of
SciPy's estimator; fingerprints 4 (f64) + 2 (c64), the complex-branch 1024
case self-validated; portability of the six values to be **measured on the
kernels** across the four libraries before fixing tolerances.

- Bindings: `[sdcz]trsyl_` everywhere; `[sd]lanv2_` **only** in the MKL and
  AOCL ffi crates (netlib `lapack.h` is generated from LAPACKE wrappers, no
  `dlanv2`); exported by OpenBLAS 0.3.32 / MKL / AOCL libflame.
- Probes: `?TRSYL` residual `1.4–1.7e-13` on 4 libs but its result is not
  build-portable (fed by build-dependent Schur forms); `?LANV2` identical
  on 4 libs. SciPy dtype rule: negative real eigenvalue → complex for all
  three; 2x2 blocks alone → complex **only for `fractional_matrix_power`**
  (via `rsf2csf`); batch promotes as a whole. `logm((0,0))` raises in SciPy
  (its own argmax bug). Candidate fingerprints: f64 `b-f64` (SPD, real
  branch) `sqrtm -4.459635448230355`, `logm -3.1371817220735885`; docstring
  2x2 `sqrtm -0.659624506145561`, `logm -1.217333263132545`; c64 `a-c64`
  `sqrtm 56.186398698750224 - 310.4350579856976i`, `logm 80.04527596449307
  - 213.45771536075338i`.
- ctypes gotcha: declare `argtypes` (scalars as `POINTER(c_int)` / `c_void_p`
  for `select`), or the Fortran ABI is mis-called (SIGSEGV).
- `funm` facts: the callable sees **complex** scalars for a real input
  (`rsf2csf` always, then `_maybe_real` with tol `eps·1e6` for f64); the
  Parlett recurrence gives a silently **wrong** value on defective matrices
  (`funm([[1,1],[0,1]], exp)` → `e·I`); value agrees with `expm` to `6e-15`.
  `fractional_matrix_power`'s `funm` fallback (singular, `t > 0`) exists
  from day one.
- Driver test env etc. as for schur. `?TRSYL` Fortran ld checks: `lda < m`
  → `-7`, `ldb < n` → `-9`, `ldc < m` → `-11` (LAPACKE RowMajor also
  `ldc < n` → `-12`); no workspace, no query.

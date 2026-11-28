---
name: rstsr-blas-matrix-functions-campaign
description: "2026-11-28 campaign: matrix functions on the BLAS devices on branch 261128/blas-matrix-functions (from main e1edfc8); task 1 = unsorted `schur` (SciPy default, name `schur`, no output/sort) DECIDED (D1–D24), IMPLEMENTED, REVIEWED and COMMITTED (six commits, not pushed); records in 2026-11-28-blas-matrix-functions/schur/. No PR until the campaign's matrix functions are implemented; commits on the owner's word."
metadata:
  type: project
---

Task directory `2026-11-28-blas-matrix-functions/`; one grill subfolder per
task (`schur/` done; `expm/`, the Schur family, `funm/` to open). Pre-grill
record: `DISCUSSION.md` (+ addendum). Owner rules: BLAS devices only, no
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

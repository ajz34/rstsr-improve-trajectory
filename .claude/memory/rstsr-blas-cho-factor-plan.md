---
name: rstsr-blas-cho-factor-plan
description: "2026-11-27 campaign state: cho_factor / cho_solve on the BLAS devices GRILLED AND PLANNED (DECISIONS D1-D25, PLAN B0-B5), NOT implemented by the owner's instruction — wait for the go. Key findings: POTRF's row-major thunk transposes twice; the uplo flip on the transposed view is zero-copy (real and complex); TRSM's one remaining copy is ConjTrans on an off-order factor (conj-b rewrite optional); ?POTRS is literally two ?TRSM."
metadata:
  type: project
---

Task directory: `2026-11-27-blas-cho-factor-solve/` (`GRILL-R1/R2-QUESTIONS.md`,
`DECISIONS.md`, `PLAN.md`). rstsr base `1c9ae54` (`main`, LU + LDL #173
merged). Branch to create on the go: `261127/blas-cho-factor-solve`.

## State (2026-11-27)

- Grill closed after R2. The owner: "if you are closing grill, please not
  proceed to implementation." **Nothing edited in rstsr / rstsr-agents.**
- Decided shape: `cho_factor(&a)` / `(a, Lower|Upper)` →
  `ChoFactorResult { c, uplo: FlagUpLo }` (default triangle = device order,
  the `cholesky` rule); other triangle zero for a read-only input, the
  input's values for a consumed one (SciPy's `clean` rule via ownership).
  `cho_solve((c, uplo, b))` core, nested `((c, uplo), b)`, the result struct,
  any triangular matrix + flag; `b` read-only → fresh, consumed → in place
  (the `lu_solve` tables). BLAS-only. Composition = `?POTRS` = two `TRSM`
  through a shared `trsm_in_place` extracted from `lu_solve_in_place`.
- Fingerprints (SciPy 1.18.1, `A = b` manifest, rhs `a`): f64 factor
  `43.219044785561486` / `-25.92565512481678`, solve `K=1`
  `19.90125411229037`, `K=3` `-27.244637228833668`, upper `K=1`
  `19.90125411229034`; c64 factor `62.894940653939656-73.4705544337455j` /
  `13.720509103164034-1.8066465348487615j`, solve `fp(abs)` lower
  `5.093725636509232`, upper `5.093725636509143`. Port ≤ `4.4e-13` on
  system OpenBLAS, conda OpenBLAS, MKL, AOCL.

## Findings worth keeping

- **`POTRF` copies on row-major today**: the `lapack` thunk's RowMajor
  branch transposes the whole matrix in and out (serial ix2 r2c / c2r);
  `LAPACKE_?potrf` RowMajor does `?po_trans`. The builder picks RowMajor for
  any c-prefer input, so `cholesky` pays it. Fix decided (D16): the builder
  calls `driver_potrf(ColMajor, uplo.flip(), n, ptr, lda)` on the same
  pointer — the F view of a C buffer is the (conjugate-)transposed Hermitian
  matrix, and the flipped uplo puts `L` / `U` into the requested triangle
  (probed real + complex, 7×7 and 1024²). Thunks stay LAPACKE-literal
  (owner's explicit note). Skill §2b gains one sentence (edit on
  contradiction, applied at implementation time). Same flip possible for
  `?SYTRF` / `?HETRF` — follow-up.
- **`TRSM_::run()` flips by view** (`flip_trans`, reversed axes, `side` /
  `uplo` flips): zero-copy for c-prefer / f-prefer factors in `NoTrans` /
  `Trans` steps; the only copy is `ConjTrans` on an *off-order* factor
  (`conj(aᵀ)` materialized). Rewrite `Lᴴx = y ⟺ x = conj((Lᵀ)⁻¹ conj(y))`
  is bit-identical and `4NK` bytes; owner: optional, not enforced. The call
  order follows `b`'s preference (the `(N, 1)` vector slice may be
  f-prefer on a row-major device), not the device.
- Owner rules heard in this grill: `FlagUpLo` over `bool` for triangles;
  default triangle follows the device order for `cholesky`-like entries;
  TRSM is not LAPACKE and gets no skill row (no cblas translation skill is
  planned); fingerprint cases 2–5 per function and dtype; the LAPACKE
  translation files stay literal even when the driver call avoids them.
- Status update (same day): implemented on `261127/blas-cho-factor-solve` (uncommitted); see `rstsr-blas-cho-factor-solve.md`.

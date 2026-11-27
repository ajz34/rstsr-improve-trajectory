---
name: rstsr-blas-cho-factor-solve
description: "cho_factor/cho_solve IMPLEMENTED on rstsr 261127/blas-cho-factor-solve, PR RESTGroup/rstsr#174 opened 2026-11-27 (five commits + three review fix-ups, pushed to fork ajz34): POTRF zero-copy flip also fixed cholesky (row-major 7.2->2.2 ms @8T), D15 conj rewrite applied and bit-exact on OpenBLAS/MKL/AOCL, tests + validators green on 4 libraries; rstsr-agents 7b46224 unpushed; ColMajor test-fixture and allclose-rtol gotchas recorded"
metadata:
  type: project
---

# cho_factor / cho_solve campaign state (2026-11-27)

Implemented on rstsr branch `261127/blas-cho-factor-solve` off `1c9ae54`,
committed as five commits `9ee7906..4c7f305` (each boundary stash-checked)
plus three review fix-up commits `29c4674`/`8966b0b`/`3ebd2aa`; pushed to
the fork `ajz34`, PR `RESTGroup/rstsr#174` opened 2026-11-27 against `main`.
rstsr-agents: `7b46224` on `main` (ADR-0009 Amendment + skill §2b), **not
pushed** — `main` is also ahead with the LU session's `664995f`.
Grill + decisions + plan in `2026-11-27-blas-cho-factor-solve/`; README records
results, timings, gotchas.

- **B1 POTRF zero-copy flip**: builder calls the driver ColMajor always
  (c-prefer buffer → transposed view, `uplo.flip()`, same pointer/lda).
  `cholesky` inherits it: row-major 1024² 7.18→2.19 ms @8T, 8.81→4.90 ms @1T;
  col-major control unchanged. Skill `lapacke-translation` §2b sentence added
  (rstsr-agents, uncommitted).
- **D15 conj rewrite APPLIED** (owner said "surely try"): `trsm_in_place`
  (extracted from `lu_solve_in_place`, shared with lu_solve) conjugates `y`
  in place and runs `Trans` for an off-order factor with the ConjTrans step.
  **Bit-exact on OpenBLAS 0.3.32, conda 0.3.34, MKL 2026.1 and AOCL 5.3.0**
  (the situations test asserts bit-equality and passes on all four).
- Verification: full linalg suite 197/197 (OpenBLAS lapack); cho 26/26 on
  lapacke/MKL/AOCL; validators exit 0; BLIS/KML/ilp64 checks clean;
  fmt/clippy/doc/cheatsheet green.
- D24 `cho_solve` 1024² K=1024: off-order ≈ in-order (2.9 vs 2.9 ms row-major)
  — the zero-copy flip table confirmed by timing.
- **Review fix-up 2026-11-27** (`29c4674`/`8966b0b`/`3ebd2aa`, in PR #174):
  no bug found; docs
  corrected (ref-impl docstring, `.into()` note, cheatsheet non-PD sentence),
  relations tests build in the device order (the `.c()` buffer took the
  write-back path on col-major devices), explicit `(rtol, atol)` allclose,
  dead loads/duplicate call removed, driver "transposed" cell now an offset
  window of a padded Fortran buffer; ADR-0009 Amendment + skill §2b
  committed in rstsr-agents as `7b46224` (unpushed). POTRF driver 5/5 +
  cho 31/31 on OpenBLAS lapack/lapacke, MKL, AOCL; clippy clean.

Gotchas learned (see task README):
- **ColMajor-order test fixtures**: slot data must be placed at the C-order
  positions of shape `[inner, batch]`; slot-major data builds transposed
  non-Hermitian slots and `?POTRF` fails with info > 0 (looks like a code
  bug, is a fixture bug). `test_cholesky_nd` covers RowMajor devices only.
  Underlying rule: `rt::asarray` consumes the Vec in **memory order**, so an
  `.f()` creation of row-major data is the transpose (see
  `rstsr-asarray-consumes-vec-in-memory-order`).
- `rt::allclose(a, b, Some(x))` sets **rtol** (atol stays 1e-8), not atol.
- `TensorView::conj()` takes self by value; heterogeneous-device calls do not
  type-check (device mismatch is not testable in Rust).
- `TensorMutable::view()` on `ToBeCloned` returns the work buffer;
  `into_dyn`/`into_dim` consume their receiver (avoid E0716 on temporaries).

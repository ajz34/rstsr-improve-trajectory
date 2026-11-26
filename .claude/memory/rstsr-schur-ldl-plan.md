---
name: rstsr-schur-ldl-plan
description: "2026-11-26 campaign state: ldl is planned (DECISIONS.md D1-D25, PLAN.md B0-B5, five commits stacked on 261126/blas-lu) but NOT implemented; schur is deferred by the owner before any decision, its R1 questions and cross-build findings kept in BACKUP-GRILL-R1-QUESTIONS-schur-ldl.md."
metadata:
  type: project
---

Task directory: `2026-11-26-blas-schur-ldl/` (the name predates the
deferral). State at the end of the planning session, 2026-11-26:

## `ldl` — planned, not implemented

- `DECISIONS.md` (D1–D25) and `PLAN.md` (B0–B5) are complete; the owner
  accepted all nine round-1 questions ("I feel no problem, all accepted")
  and asked for a plan only: **no rstsr file was touched**.
- Start from `PLAN.md` when the owner gives the go: branch
  `261126/blas-ldl` stacked on `261126/blas-lu` @ `287e78e` (LU unmerged),
  five commits, no auto-commit in rstsr.
- Decided shape: `ldl(a)`, `ldl((a, Lower))`, `ldl((a, hermitian))`,
  `ldl((a, hermitian, Lower))`; default `Lower` on both device orders
  (SciPy parity — unlike `cholesky` / `solve_symmetric`); result
  `LdlResult { lu, d, perm }`; `SYTRFDriverAPI<T, HERMI>` + `SYTRF_`
  builder with `run_with_info` (raw signed `ipiv`, the `SYSV` convention);
  `info > 0` is a result; SciPy's three helper functions are ported, no
  `?SYCONV`; BLAS-only (no faer entry).
- Reference fingerprints (SciPy 1.18.1, 9 decimals) and ground truth for
  the pivot-decoder unit test are inside `PLAN.md` B2 / B4.

## `schur` — deferred, findings kept

- The owner deferred it in the same session ("schur can be difficult"),
  before any question was answered. Nothing about it is decided.
- `BACKUP-GRILL-R1-QUESTIONS-schur-ldl.md` keeps the combined round 1 (12
  questions) with the Schur design (output marker `ComplexSchur`, sort
  presets through `?GEES` callbacks, driver-tier sketch, fingerprint
  plan). One wording of its Q8 is wrong: the builder method for a valid
  `info > 0` follows `GETRF_::run_with_info`, not `GEEV`.
- Key measured facts: `T` / `Z` of a 1024 random matrix are **not**
  portable across LAPACK builds (2×2 block orientation flips from n = 32,
  eigenvalue order differs from n ≈ 256); portable quantities are the
  sorted spectrum (1e-11), `sdim` (exact), the sorted leading eigenvalues,
  the projector `Z[:, :sdim] Z[:, :sdim]ᴴ` (1e-12) and SciPy's 3×3 docstring
  example. `?GEES` callbacks with the LAPACKE ABI reproduce SciPy's `sdim`
  on system OpenBLAS 0.3.32, conda OpenBLAS 0.3.34, MKL 2026.1 and AOCL
  5.3.0. A 1024 `dgees` takes ≈ 0.6 s single-threaded.
- faer 0.24.4 has no public Schur decomposition; `ldlt` / `lblt` there are
  unpivoted and not SciPy's `ldl`.

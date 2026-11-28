# Grilling init prompt — `schur` (unsorted) on the BLAS devices

Recorded 2026-11-28 (Asia/Shanghai). Human prompt (verbatim):

> You can create a new branch on matrix-functions. This task will involve 3-4
> kinds of tasks in one branch: schur (no sort), expm-like, schur-related
> matrix functions, and `funcm` implementation.
> This grill session related to schur. We only implemnet the scipy schur and
> output=None case. The function name to be `schur`, not `schur_unsorted` that
> previously discussed.
> This task should be similar to previous commits that introduce ldl/lu/qr/...,
> and may be simpilier. You are going to still plan in
> 2026-11-28-blas-matrix-functions, but record grill session in a proper
> subfolder.

Session constraints: a new rstsr branch may be created (one branch for the
whole matrix-functions campaign: `schur`, the expm family, the Schur-family
matrix functions, `funm`); the plan stays in this task directory; this grill
session is recorded in the subfolder `schur/` (this file). No rstsr source is
edited until the grill closes; no commit in rstsr without the owner's word
(the scratch-repo auto-commit rule does not apply to rstsr).

## State at the start of the grill

- rstsr: `261128/blas-base-trait-bounds` @ `2428d3f` — that is `origin/main`
  `6f99053` (#175, matrix_norm / matrix_rank / matrix_power) plus one
  unmerged refactor commit (`2428d3f`: the linalg-tier device bounds absorbed
  into `BlasDriverBaseAPI<T>`), pushed to `ajz34`. Local `main` is `2a19a51`
  (#174, behind `origin/main` by one). Clean tree. The matrix-functions
  branch is **not created yet** (its base is round 1).
- rstsr-ffi: `main` @ `83efe50` (AOCL 5.3.0), clean.
- rstsr-improve-trajectory: `main` @ `696ec46`, clean.
- Pre-grill record: [`../DISCUSSION.md`](../DISCUSSION.md) (and its addendum on
  the Schur form the matrix functions need); memory note
  `.claude/memory/rstsr-blas-matrix-functions-pregrill.md`.
- Previous `schur` material: `2026-11-26-blas-schur-ldl/BACKUP-GRILL-R1-QUESTIONS-schur-ldl.md`
  — the deferred first round (output marker, `sort`, `sdim`, the
  cross-build portability probe, the driver-tier sketch). The owner deferred
  `schur` there because it "can be difficult"; this session is the restart,
  narrowed.

## What the prompt already settles

1. One rstsr branch for 3–4 tasks; `schur` is the first of them and the only
   subject of this grill.
2. The function is `schur`, on the BLAS devices (no faer entry), SciPy
   semantics: `scipy.linalg.schur` with its default `output` (real form for
   real input, complex form for complex input) and no `sort` — returns
   `(T, Z)` only. No `output` option, no `sort`, no `sdim`, no callable
   predicate, no `ComplexSchur` marker. The earlier name `schur_unsorted` is
   dropped.
3. Process: the ldl / lu / qr line — driver tier in `rstsr-blas-traits`,
   entry in `rstsr-linalg-traits`, reached by the five device crates through
   the symlinks; simpler than those (one output shape, no options).
4. Planning stays in `2026-11-28-blas-matrix-functions/`; each grill session
   gets its own subfolder (`schur/` now; `expm/`, the Schur-family matrix
   functions and `funm/` as they open).

## Facts checked before round 1 (no user questions asked for these)

- SciPy 1.18.1 `schur(a, output='real', sort=None)`: batched
  (`@_apply_over_batch(('a', 2))`); integer input → float64; `output` is
  ignored for complex input; `(0, 0)` → two empty arrays; `lwork` deprecated;
  `info > 0` → `LinAlgError` (with `sort` out of scope only "the QR algorithm
  failed to compute all the eigenvalues" can occur, `1 <= info <= N`).
- Portability (ctypes, one library per process, SciPy 1.18.1 as the
  reference; system OpenBLAS 0.3.32, conda OpenBLAS 0.3.34, MKL 2026.1 with
  `MKL_THREADING_LAYER=GNU`, AOCL 5.3.0): `?GEES` with `JOBVS='V'`,
  `SORT='N'` and a **NULL `select`** returns `info = 0` on all four and is
  **bitwise identical** to a dummy callback (the callback is never invoked).
  `n = 0` needs `lda = ldvs = 1` (`-6` / `-11` otherwise, the LAPACK rule).
  Probe: `/tmp/gees_null_select_probe.py` (scratch).
- The Schur factors themselves **do not fingerprint across builds** (the
  2026-11-26 finding, re-measured today): the real `T`, `Z` agree with SciPy
  up to `n = 7` on all four libraries (max `8.9e-15`) and diverge by `n = 64`
  (eigenvalue order, 2x2 block orientation); the **complex** `T`, `Z` differ
  already at `n = 3` (eigenvalue order: `3.7e-1` on OpenBLAS, `1.7` on MKL).
  What ports is the spectrum, `A = Z T Zᴴ`, the orthogonality / unitarity of
  `Z`, the structure of `T`, and the SciPy docstring 3x3 example (real).
- LAPACKE `?gees_work` RowMajor (source read): `lda_t = ldvs_t = MAX(1, n)`;
  `lda < n` → LAPACKE `-7` (Fortran `-6`); `ldvs < n` → LAPACKE `-12`
  (Fortran `-11`; complex Fortran `-10`); the query runs with the real
  col-major lds; `a` is bridged in and **both `a` and `vs`** are bridged back
  (unconditionally in LAPACKE); `vs_t` is allocated only for `jobvs='V'`.
  The high-level `?gees` allocates `rwork = MAX(1, n)` (complex) before the
  query and `bwork` only when sorted. Workspace: real `work`, complex `work`
  + `rwork(N)`, `lwork = -1` query, `MAX(1, ·)` clamps.
- Skill `lapacke-translation`: §3a has no row for `gees` (gap notice →
  round 1); §1 has no rule for a callback argument (here always `None`);
  §6 says "no Schur/QZ family" — a wording that needs the owner's word once
  `schur` exists.
- The previous `schur` round-2 items that the narrowing removes: the
  `ComplexSchur` marker, `SchurSort`, `sdim` in the result, the callback
  presets. What remains: the result type, the driver-tier shape, the test
  design under non-portable factors, docs and delivery.

## Amendment after round 1 (2026-11-28, on screen; verbatim)

> Q1: Pull from main, and fork from main.

- `origin/main` had moved to `e1edfc8` (#176: the bounds refactor, squash).
  `main` fast-forwarded; **`261128/blas-matrix-functions` created from `main`
  @ `e1edfc8`**, not pushed. The R1/Q1 stacking cost is gone: the new code
  uses the short bounds from the start. `261128/blas-base-trait-bounds` @
  `2428d3f` is merged upstream and left for the owner to delete.
- Answers: `GRILL-R2-QUESTIONS.md` (transcribed there).

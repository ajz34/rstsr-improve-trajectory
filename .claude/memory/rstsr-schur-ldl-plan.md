---
name: rstsr-schur-ldl-plan
description: "2026-11-26 campaign state: ldl IMPLEMENTED on branch 261126/blas-ldl (commits ff2aaf1..7144eed, green on OpenBLAS lapack+lapacke/MKL/AOCL, code-reviewed both axes); schur remains deferred by the owner, its R1 questions and cross-build findings kept in BACKUP-GRILL-R1-QUESTIONS-schur-ldl.md."
metadata:
  type: project
---

Task directory: `2026-11-26-blas-schur-ldl/` (the name predates the
deferral). `README.md` there records the commit list, the verification
matrix, the code-review outcome and the gotchas.

## `ldl` — implemented (2026-11-26 evening)

- Branch `261126/blas-ldl` stacked on `261126/blas-lu` @ `287e78e`, commits
  `ff2aaf1` (SYTRF/HETRF driver) → `f85a20b` (LdlAPI/LdlResult + SciPy
  helper ports) → `57d7674` (entry + five-device wiring) → `5a01612` (tests,
  validators, in-place fix) → `4419290` (docs, fmt/clippy) → `7144eed`
  (review hardening). Nothing pushed, PR pending owner instruction.
- Shape as decided: `ldl(a)`, `ldl((a, Lower/Upper))`, `ldl((a, hermitian))`,
  `ldl((a, hermitian, Lower/Upper))`; default `Lower` on both device orders;
  `LdlResult { lu, d, perm }` with `perm: usize`; `SYTRFDriverAPI<T, HERMI>`
  + `SYTRF_` with `run_with_info` (raw signed `ipiv`, `info > 0` is a
  result); SciPy's three helpers ported, no `?SYCONV`; BLAS-only.
- Fingerprint values (SciPy 1.18.1) and the pivot-decoder ground truth live
  in `func_validation_{f64,c64}.py` sections `# ### ldl` and the
  `ldl_sanitize_ipiv_matches_scipy` unit test.

## Key lessons (details in the task README)

- **`TensorReference` carries mut-ness**: `.a(a.view())` inside a ref_impl
  silently turns an in-place builder call into a copy; pass `.a(a)`.
- **`rt::asarray` interprets flat data, never permutes values**: an
  f-contig copy of the same values is `to_contig_f(ColMajor)`, not
  `asarray((raw, shape.f()))` (that reinterprets, = transpose; harmless for
  real symmetric input, wrong for complex Hermitian).
- **Driver tier writes back for every mutable layout** (`run_with_info`
  calls `clone_to_mut` internally, the `GETRF` shape); the *entry* tier
  leaves off-order mutable inputs untouched because it never calls
  `clone_to_mut` on the converted stack.
- Pivot-array decoder needs bounds guards (`cur_val > n` /
  `-cur_val > n` → `InvalidValue`) or a corrupt vendor `ipiv` panics.

## `schur` — deferred, findings kept

- The owner deferred it before any question was answered. Nothing decided.
- `BACKUP-GRILL-R1-QUESTIONS-schur-ldl.md` keeps the combined round 1 (12
  questions) with the Schur design (output marker `ComplexSchur`, sort
  presets through `?GEES` callbacks, driver-tier sketch, fingerprint plan).
  One wording of its Q8 is wrong: the builder method for a valid `info > 0`
  follows `GETRF_::run_with_info`, not `GEEV`.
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

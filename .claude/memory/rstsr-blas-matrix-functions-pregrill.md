---
name: rstsr-blas-matrix-functions-pregrill
description: "2026-11-28 pre-grill discussion on expm/logm/sqrtm/funm... for the BLAS devices (faer excluded by the owner): two families (expm family = GEMM+LU only, unblocked by the deferred schur; Schur family = unsorted ?GEES + rsf2csf + ?TRSyl/?LANV2 + own numerics), layering options, data-dependent dtype question; record in 2026-11-28-blas-matrix-functions/DISCUSSION.md; nothing decided."
metadata:
  type: project
---

Task directory: `2026-11-28-blas-matrix-functions/` (`DISCUSSION.md` is the
record; README points to it). Owner framing: BLAS devices only, **not faer**;
pre-grill sharing of understanding, no decisions.

## Facts established (SciPy 1.18.1 source, `~/Git-Others/scipy/scipy/linalg`)

- 14 names: `expm`, `expm_frechet`, `expm_cond`, `cosm/sinm/tanm`,
  `coshm/sinhm/tanhm`, `sqrtm`, `logm`, `signm`, `funm`,
  `fractional_matrix_power`. None in rstsr or faer; none in the array API.
- `expm` and `sqrtm` are **C kernels** (`src/_matfuncs_expm.c`,
  `src/_matfuncs_sqrtm.c`); `logm` / `funm` / `signm` are Python
  (`_matfuncs_inv_ssq.py`, `_matfuncs.py`).
- expm family needs only GEMM, one LU (`getrf` + `getrs`), exact/estimated
  1-norms, `abs`/`exp` — all on the BLAS devices already (`matmul_f`,
  `lu_factor`/`lu_solve`, core ops). Includes diagonal/triangular shortcuts
  (AH2009 `exp_sinch` accuracy fix) and the `?LACN2` estimator for `n >= 400`.
- Schur family needs the **unsorted** `?GEES` (no callbacks), `rsf2csf`
  (SciPy Python helper), `?TRSYL` + `?LANV2` (sqrtm recursion), Gauss–Legendre
  nodes (logm Padé in partial-fraction form, `m <= 16`), Parlett recurrence
  (funm). `logm` calls `expm` a second time for its error estimate.
- **Data-dependent dtype**: `sqrtm`/`logm`/`fractional_matrix_power` return
  complex for real input iff negative real eigenvalues (sqrtm) / 2x2 blocks or
  negatives (logm) exist; `funm` uses `_maybe_real`. Not expressible as one
  `Out` type — the main API question.
- rstsr-ffi binds `?gees`, `?trsen`, `?trsyl(3)`, `?trevc(3)`, `?lacn2`,
  `?gecon`; **`?lanv2` is not bound** (netlib has it; OpenBLAS and MKL export
  it) — the only FFI addition the family would need.
- Portability expectation: expm-family fingerprints port across libraries
  (GEMM/LU only); Schur-family *values* port (~1e-10), error estimates and
  near-axis real/complex decisions do not.

## Leanings recorded (not decisions)

Family A first; hybrid layering (buffer kernels in rstsr-blas-traits + tensor
plumbing in the linalg entry); per-slice `(m, s)`; exact 1-norm first; include
the triangular shortcuts; hard-fail only on non-existence; no Newton-type
Schur-free alternatives as default; no Hermitian overloads (document the
`eigh` composition instead).

## Owner direction (discussion, 2026-11-28)

- No full `schur` now: an **unsorted `?GEES` ("`schur_unsorted`")** serves
  Family B; the sorted user-facing entry stays deferred (additive later on the
  same builder).
- `output='real'|'complex'` question answered from the SciPy source: Family B
  never uses the complexify-first `output='complex'` path. It needs the
  **dtype-preserving real form for both dtypes** (real `?GEES` for real input,
  complex `?GEES` for complex input) **plus `rsf2csf`**: `logm` / `funm` /
  fractional power convert iff 2×2 blocks exist (funm: always); `sqrtm`
  converts in-kernel only on a negative real eigenvalue and needs `wr, wi`
  from the driver. Keep the eigenvalues in the builder's raw result.
- Public `schur_unsorted` (= SciPy default `schur(a)` minus `sort`) vs `schur`
  now vs internal: not decided (owner's naming/sequence call).

# Grilling init prompt — `cho_factor` and `cho_solve` on the BLAS devices

Recorded 2026-11-27 (Asia/Shanghai). Human prompt (verbatim):

> You are going to review full grilling session log in blas-qr / blas-eig /
> blas-lstsq / ldl/lu in rstsr-improve-trajectory. Then you are going to
> implement cho_factor and cho_solve.
> You are going to plan or discuss with me on this implementation. If
> necessary, can grill me.
> Note that cho_solve is very similar to solve_triangular, and you see how to
> implement this properly. Note try to use BLAS triangular solve TRSM, instead
> of using lapack's, which is not functionality superior than BLAS.

Session constraints: none stated. All facts were looked up in the main
session (no sub-agent).

## State at the start of the grill

- rstsr: `1c9ae54` on `main` (= `origin/main`): LU + LDL merged as #173 on
  top of lstsq #172, thunk-return #171, eig #170, QR #169, stacked linalg
  #168, gemv #167. Clean tree, workspace version 0.10.4.
- rstsr-ffi: `83efe50` (`main`). rstsr-agents `6375962` plus the
  uncommitted `lapacke-translation` edits recorded by the LU / lstsq sessions.
- rstsr-improve-trajectory: `9a74b8a`, clean before this directory.
- **No rstsr file has been edited.** This is a planning session.

## What the prompt already settles

1. Two entries, `cho_factor` and `cho_solve`, through the shared trees of
   `rstsr-blas-traits` / `rstsr-linalg-traits`, in the line of the earlier
   campaigns (all five device crates by symlink).
2. `cho_solve` is a composition over the BLAS triangular solve `TRSM`
   (the `lu_solve` pattern), **not** a translation of LAPACK `?POTRS`.
3. The process is the established one: grill (`GRILL-R<N>-QUESTIONS.md`),
   `DECISIONS.md`, `PLAN.md`, then implementation on a new branch with no
   auto-commit in rstsr.

## Facts checked before round 1 (no user questions asked for these)

- Neither `cho_factor` nor `cho_solve` exists anywhere in rstsr (the
  `2026-11-25-blas-linalg-gap` survey lists both as absent). SciPy is the
  only reference (NumPy and the array API have neither). faer's `llt` is
  behind `cholesky` on the faer device; no faer `cho_solve`.
- Driver tier: `POTRF_` (`lapack_solve/potrf.rs`, `cholesky`'s builder) and
  `TRSM_` (`blas3/trsm.rs`, carries `uplo`, `transa`, `diag`) exist on all
  five devices. **No driver-tier change and no FFI change** are needed.
- `?POTRS` is literally two `?TRSM` calls (`SRC/dpotrs.f` / `zpotrs.f` read):
  upper → `TRSM(Upper, T|C)` then `TRSM(Upper, N)`; lower → `TRSM(Lower, N)`
  then `TRSM(Lower, T|C)`. Probed with SciPy's own BLAS on one library: the
  two-`trsm` composition is **bit-identical** to `cho_solve` (f64 and c128,
  lower and upper).
- SciPy 1.18.1 semantics (`_decomp_cholesky.py` + `_linalg_cholesky.hh` read,
  probe `/tmp/cho_probe/semantics.py`):
  `cho_factor(a, lower)` without `overwrite_a` returns the **cleaned** factor
  (`c == cholesky(a, lower)`, other triangle zero); with `overwrite_a=True`
  the other triangle keeps the input's values. `cho_factor` is batched and
  returns `lower` broadcast to the batch shape (all entries equal).
  `cho_solve((c, lower), b)` reads only the selected triangle (garbage in the
  other one changes nothing) and equals `solve(a, b)`.
- Fingerprint portability (ctypes, one library per process, probe
  `/tmp/cho_probe/portability.py`; SciPy as reference, manifest `b` 1024 SPD,
  rhs from manifest `a`): `L`, `U` and the two-TRSM solutions `K = 1`, `K = 3`
  agree with SciPy within `4.4e-13` on system OpenBLAS 0.3.32, conda
  OpenBLAS 0.3.34, MKL 2026.1 and AOCL 5.3.0 (house tolerance `1e-8`).
  Values: `fp(L) = 43.219044786` (= the existing `cholesky` constant),
  `fp(U) = -25.925655125`, `fp(x, K=1) = 19.901254112`,
  `fp(x, K=3) = -27.244637229`.

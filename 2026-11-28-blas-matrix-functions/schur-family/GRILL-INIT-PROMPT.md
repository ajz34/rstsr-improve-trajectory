# Grilling init prompt — the Schur-family matrix functions on the BLAS devices

Recorded 2026-11-28 (Asia/Shanghai). Human prompt (verbatim):

> /grill-me Now on the functions of logm/sqrtm and something like fractional
> power, which matrix functions related to schur implementation.

Session constraints, unchanged from the `schur` grill: rstsr branch
`261128/blas-matrix-functions` @ `62292e5` (clean, six commits over `main`
`e1edfc8`, not pushed); BLAS devices only (no faer entry); no rstsr edit
before the grill closes; no commit / push / PR without the owner's word (no
PR until the campaign's matrix functions are implemented). This grill is
recorded in the subfolder `schur-family/` (this file); the plan stays in the
task directory. `expm` (family A) and `funm` / `signm` get their own grills
in sibling subfolders; `funm` is only touched here where `fractional
matrix power` depends on it.

## What the prompt settles

- Subject: `sqrtm`, `logm`, `fractional_matrix_power` — the three SciPy
  matrix functions whose only external building blocks beyond GEMM / LU are
  the unsorted `?GEES` (now `rt::linalg::schur`), `rsf2csf`, `?TRSYL` and
  `?LANV2`, plus own numerics (the triangular square root, inverse scaling
  and squaring, the Padé evaluations, Gauss–Legendre nodes).
- Campaign task 2 of 3–4 (after `schur`; `expm` family and `funm` remain).

## State at the start of the grill

- rstsr `261128/blas-matrix-functions` @ `62292e5`, clean. `rt::linalg::schur`
  exists on the five BLAS devices (D1–D24 of `../schur/DECISIONS.md`); the
  `GEES_` builder keeps the complex spectrum `w` in its result (D12), which
  `sqrtm` reads.
- rstsr-ffi `main` @ `83efe50`: `[sdcz]trsyl_` bound in all six crates,
  `LAPACKE_[sdcz]trsyl` in lapack / mkl / aocl / openblas(lapacke);
  **`[sd]lanv2_` is bound only in the MKL and AOCL crates** — not in
  `rstsr-lapack-ffi` (the netlib `lapack.h` is generated from the LAPACKE
  wrappers and has no `dlanv2` declaration, so the generator never saw it),
  which the OpenBLAS, KML and BLIS crates symlink. The symbol is exported by
  system OpenBLAS 0.3.32 (`dlanv2_`), MKL 2026.1 and AOCL 5.3.0 libflame.
- Pre-grill material: `../DISCUSSION.md` §2 (Family B), §4.2, §4.5, §4.6,
  §4.7, the addendum on the Schur form Family B needs; memory notes
  `rstsr-blas-matrix-functions-{campaign,pregrill}.md`.

## Facts checked before round 1 (no user questions asked for these)

### SciPy 1.18.1 behaviour (source read; probes with the `torch` env)

| case | `sqrtm` | `logm` | `fractional_matrix_power(A, t)` |
|--|--|--|--|
| real input, all eigenvalues "safe" | real result | real result | real result |
| real input, a real negative eigenvalue (`wi == 0`, `wr < 0`) | **complex** | **complex** | **complex** |
| real input, complex-pair eigenvalues (2x2 blocks) only | real | real | **complex** (`_remainder_matrix_power` casts a real triangular form iff `min(diag) < 0`; a rotation matrix (2x2 block, no negative) goes through `rsf2csf` and is complex too) |
| real input, eigenvalue exactly 0 | `inf` entry, `LinAlgWarning` "singular" | zero diagonal replaced by `1e-20`, `LogmExactlySingularWarning`, result `-46.05` on that entry | singular: `p < 0` → all-NaN, `p >= 0` → `funm` fallback |
| 1x1 | `emath.sqrt` (complex for a negative entry) | complex for negative / zero entry | — |
| `(0, 0)` | empty, dtype of `sqrtm(eye(2, dtype))` (real for real input) | **raises `ValueError`** (argmax of empty) | — |
| batch with one complex slice | whole output complex | whole output complex | whole output complex |
| accuracy channel | `LinAlgWarning` singular / ill-conditioned (`?TRSYL` info) | `RuntimeWarning` when `errest >= 1000 eps` | none |
| int input | → float64 | → float | integer `t` → `matrix_power`; else Schur–Padé |

- `logm` of `a-f64` (1024 manifest, 13 negative real eigenvalues) is
  **complex** and warns (`errest 2.8e-13`); `logm` of `b-f64` (SPD) is real.
  `sqrtm` of `b-f64` is real, `fp = -4.459635448230355`; of `a-f64`
  complex.
- The `sqrtm` C kernel: per slice — `dgees` unsorted with vectors, or the
  triangular-input shortcut (`isschur`: `(quasi-)upper triangular` → no
  Schur, eigenvalues from the diagonal / `dlanv2` on 2x2 blocks); negative
  real eigenvalue → the quasi-triangular form is rotated in place to complex
  triangular (closed-form Givens-like rotation using `wr`/`wi`), then the
  complex recursion; else the real recursion (2x2 blocks by the closed form,
  verified above to `8e-16`); off-diagonal blocks by `?TRSYL` (`info > 0` →
  ill-conditioned flag, `inf` entries); the 2x2 Schur blocks of the real
  recursion are never split (`halfn++` when the subdiagonal is nonzero);
  a singular 2x2 pair `(a = d = 0, b != 0)` gives `inf`.
- The `logm` path: Schur (`rsf2csf` iff 2x2 blocks), `_logm_force_nonsingular`
  (zero diagonal → `1e-20`), triangular input shortcut, inverse scaling and
  squaring: `s0` diagonal-only square roots until `max|diag - 1| <=
  theta[7]`, then `_onenormest`-driven extra roots (`_sqrtm_triu`, blocked
  with block size 64, `?TRSYL`), then the Padé of degree `m <= 16` in
  partial-fraction form over the Gauss–Legendre nodes (`m` triangular
  solves `(I + beta R)^-1 (alpha R)`), `x 2^s`, then diagonal and
  superdiagonal recomputed exactly (`log` and the `_logm_superdiag_entry`
  closed form), `Z U Zᴴ`. Errors inside become an **all-NaN result**, not
  an exception. `SqrtmError` / `LogmError` inside `logm` → NaN fill.
- `fractional_matrix_power`: `p == int(p)` → `matrix_power`; `svdvals` to
  decide floor/ceil of `p` (condition-based); `_remainder_matrix_power`:
  triangular shortcut, Schur + `rsf2csf` iff 2x2 blocks, singular →
  `FractionalMatrixPowerError`, negative real diagonal → complex cast,
  inverse scaling and squaring with the fractional-power `theta` table,
  Padé by the continued fraction (2m triangular solves); fallback
  `Q @ funm(A, x^b)` for non-negative `p` when the ISS fails; `p < 0` and
  singular → all-NaN.
- Gauss–Legendre nodes/weights for `m = 1..16` by the standard Newton
  iteration on `P_m` reproduce `scipy.special.p_roots` to `5e-15` — a
  self-contained ~20-line generator, no table needed.

### rstsr facts

- `trsm_in_place` (private in `ref_impl_blas.rs`) is the triangular solve
  primitive; `TRSM_` builder and `GEMM_` builder exist; `matmul_f` for the
  products; `overwritable_convert_with_order`, `StackLayout`,
  `stack_slice_at[_mut]` for the stack walk. No `is_triu` helper (a raw
  scan). `lu_factor` / `lu_solve` exist. `EigSide` / `Homogeneous` are the
  marker-type precedents for optional arguments.
- No hand-written `extern "C"` block anywhere in rstsr: all FFI goes
  through the rstsr-ffi crates (the convention a missing binding must
  respect).
- The cheat-sheet parity suite is faer-backed (no rows for BLAS-only
  entries — the LU / ldl / schur precedent).

## Open questions the grill must settle (the seed list)

Result dtype for the data-dependent real→complex cases; which entries exist
and under what names / signatures; layering of the algorithms (tensor
composition vs buffer kernels); the `?LANV2` binding; `rsf2csf` public or
internal; the accuracy channel (warnings → error / result / silent);
singular and non-existent cases; batching of a dtype-changing computation;
in-place policy; the triangular-input shortcuts; the 1-norm estimator;
`fractional_matrix_power`'s `funm` fallback; tests and fingerprints; docs;
delivery.

### Addendum (facts found while writing round 1)

- `?TRSYL` and `?LANV2` probed by ctypes (one library per process; system
  OpenBLAS 0.3.32, conda 0.3.34, MKL 2026.1, AOCL 5.3.0): every build
  returns `info = 0` and solves the same Sylvester equation to a residual of
  `1.4–1.7e-13`, but the **result `X` is not build-portable** (`fp(X)` =
  `-122.0`, `-166.4`, `-88.8`, `284.6`) because the Schur forms `T1`, `T2`
  fed to it differ between builds. `?LANV2` on a standardized 2x2 block
  returns `rt = 0.3 ± 4.0i`, `cs = 1`, `sn = 0` identically on all four.
- Consequence for tests: the function *values* are expected to port (a
  matrix function is a function of `A`; the Schur basis recombines in
  `Z U Zᴴ`; an eig-based cross-check of `sqrtm(a-f64)` agrees to
  `2.8e-13 · |S|max`, and the SPD `b-f64` case agrees with the `eigh`
  recipe to `2.4e-14`), but this must be **measured on the Rust kernels**
  across the four libraries in the plan — until then the 1024
  fingerprints are "expected portable", not "probed portable".
- Candidate 1024 fingerprints (SciPy 1.18.1, validator formula):
  f64 `b-f64` (SPD, real path): `sqrtm -4.459635448230355`,
  `logm -3.1371817220735885`, `fmp(0.5) -4.459635448230226`,
  `fmp(0.3) -1.4424924621183783`; f64 `a-f64` (complex path, 13 negative
  real eigenvalues): `sqrtm -162.53721592588363 + 234.08782597473368i`,
  `logm -299.0662540702193 + 231.47021427866218i`; c64 `a-c64`:
  `sqrtm 56.186398698750224 - 310.4350579856976i`,
  `logm 80.04527596449307 - 213.45771536075338i`.
- `signm` (for the later `funm` grill, recorded here because the Schur
  plumbing is shared): a defective matrix takes the Newton fallback and
  returns without a message even when the estimate stays large.

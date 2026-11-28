# 2026-11-28 — Matrix functions (`expm` / `logm` / ...) on the BLAS devices

**Pre-grill discussion notes.** The purpose is to build a shared picture of the
problem before any decision is made: what the `...` covers, how the functions
depend on each other and on LAPACK, which design axes exist, and where my
current leanings are. Nothing here is a decision; the numbered items in §7 are
the seed list for the real grill.

- rstsr: `main` @ `2428d3f` (2026-11-28, v0.10.x), branch `261128/blas-base-trait-bounds`
- Reference: SciPy 1.18.1 source, `~/Git-Others/scipy/scipy/linalg/`
  (`_matfuncs.py`, `_matfuncs_inv_ssq.py`, `_matfuncs_sqrtm.py`,
  `src/_matfuncs_expm.c`, `src/_matfuncs_sqrtm.c`, `_expm_frechet.py`)
- Related records: `2026-11-25-blas-linalg-gap/` (all 14 names `absent`),
  `2026-11-26-blas-schur-ldl/BACKUP-GRILL-R1-QUESTIONS-schur-ldl.md`
  (`schur` deferred by the owner)
- Scope stated by the owner: BLAS devices only, no faer entry.

---

## 1. What the `...` covers

SciPy has 14 matrix functions; none exists in rstsr (not on faer either), and
the array API standard has none of them, so SciPy is the only reference — the
`lstsq` / `lu` / `ldl` / `cho_factor` situation.

| function | SciPy 1.18.1 implementation | needs Schur? | result dtype for real input |
|--|--|--|--|
| `expm` | Al-Mohy & Higham 2009 scaling-and-squaring, C kernel; diagonal and triangular shortcuts | no | real |
| `expm_frechet` | SPS (Higham 2008) or `blockEnlarge`; one Padé kernel on `[A E; 0 A]` | no | real |
| `expm_cond` | `expm_frechet` + 1-norm estimate of `L(A)` | no | real |
| `cosm` / `sinm` / `tanm` | `expm(±iA)`; real input uses `.real` / `.imag`; `tanm = _maybe_real(solve(cosm, sinm))` | no | real |
| `coshm` / `sinhm` / `tanhm` | `expm(A)`, `expm(-A)`; `_maybe_real` | no | real |
| `signm` | `funm(A, rounded_sign)`; Newton iteration fallback for defective matrices | yes | real |
| `funm` | real Schur → `rsf2csf` → Parlett recurrence (Golub & Van Loan alg. 11.1.1) | yes | `_maybe_real` |
| `sqrtm` | real / complex Schur → recursive blocked triangular square root (Deadman–Higham–Ralha 2013), `?TRSYL` + `?LANV2` | yes | **real or complex (data dependent)** |
| `logm` | Schur → `rsf2csf` if needed → inverse scaling and squaring (triangular `sqrtm`) → Padé in partial-fraction form (Gauss–Legendre nodes, triangular solves) | yes | **real or complex (data dependent)** |
| `fractional_matrix_power` | Schur–Padé (Higham & Lin 2011) + `expm` | yes | **real or complex (data dependent)** |

`_maybe_real(A, B)`: if `A` is real and `B` complex with negligible imaginary
part, return `B.real` — a data-dependent dtype decision.

---

## 2. The structural fact: two families with different dependencies

### Family A — the `expm` family (no Schur)

`expm` is scaling and squaring: compute `A², A⁴, A⁶` by GEMM, norms, pick a
Padé degree `m ∈ {3, 5, 7, 9, 13}` and a scaling `s`, evaluate `U, V` by GEMM,
for `m = 13` solve `(V − U) X = (V + U)` by one LU (`?GETRF` + `?GETRS`), then
`X ← 2X` and square `s` times. It needs exactly:

- GEMM (device `matmul_f`), one LU factor + solve (`lu_factor` / `lu_solve`
  exist on the BLAS devices since 2026-11-26),
- `abs`, `exp`, `sign`, scalar `pow`/`log2` elementwise (core unary ops),
- 1-norms (core reductions: `abs().sum(axis)` + `max`),
- an O(n²) bandwidth scan for the diagonal / triangular shortcuts.

**No new LAPACK routine, no Schur, nothing that is not on the five BLAS
devices today.** `expm_frechet`, `expm_cond`, the trigonometric and hyperbolic
variants are thin layers on top (complex GEMM for the trig family on real
input). This family is *not* blocked by the deferred `schur`.

### Family B — the Schur family

`sqrtm`, `logm`, `funm`, `signm`, `fractional_matrix_power` all start from a
Schur form. What they need *internally* is the boring half of `schur`:

- `?GEES` **unsorted**, `jobvs = 'V'` (real for `sqrtm` of real input; complex
  for complex input; `logm` / `funm` convert real forms with 2×2 blocks), —
  no `sort`, no callbacks, no `sdim`,
- `rsf2csf` — SciPy's ~20-line Python helper (Givens rotations eliminating the
  subdiagonal of each 2×2 block from the bottom); the shelved `schur` grill
  listed it as out of scope, here it is a required internal helper,
- small LAPACK pieces for the triangular stages: `?TRSYL` (Sylvester
  equations, the blocked `sqrtm` recursion), `?LANV2` (2×2 blocks of the real
  recursion), optionally `?TRSEN` if a `funm` with eigenvalue reordering is
  ever wanted (SciPy does not reorder),
- non-LAPACK numerics: `rsf2csf`-style 2×2 rotations, Gauss–Legendre nodes
  and weights for the `logm` Padé (`m ≤ 16`), the Parlett recurrence for
  `funm` — scalar / O(n²)–O(n³) loops that are Rust code of our own, not
  translations,
- and `expm` itself for `logm` (its error estimate computes `expm(F) − A`)
  and `fractional_matrix_power`.

So Family B has a strict order: `expm` → (unsorted) `?GEES` + `rsf2csf` →
`sqrtm` → `logm` → the rest. It also inherits the portability finding of the
schur probe: `T` / `Z` of a 1024 random matrix do not fingerprint across
LAPACK builds, but the *matrix function* is a function of `A` and does (to
about `1e-10`); what does not port are the error estimates (`funm`'s `minden`,
`sqrtm`'s ill-conditioning flag) and the real-vs-complex decision for matrices
with eigenvalues near the negative real axis.

### Binding status (rstsr-ffi)

`[sdcz]gees`, `[sdcz]trsen`, `[sdcz]trsyl`, `[sdcz]trsyl3`, `[sdcz]trevc(3)`,
`[sdcz]lacn2`, `[sdcz]gecon`, `LAPACKE_[sdcz]gees` / `dtrsen` / `dtrsyl` are
bound. **`?lanv2` is not** (netlib has it, OpenBLAS and MKL export it) — a
small rstsr-ffi addition, and the only one Family B needs beyond `?GEES`
which is already bound.

---

## 3. Where the code would live

The four layers (survey §"The four layers") assume one LAPACK routine per
driver / builder file. A matrix function is a *multi-step algorithm with
scalar control flow* (degree selection, squaring loops, per-block recursion),
not a routine translation. Three placements:

| option | shape | pros | cons |
|--|--|--|--|
| (a) linalg-tier composition | `blas_impl/expm.rs` built from `matmul_f`, `lu_factor_f`, core ops — the `norm` / `matrix_rank` / `matrix_power` precedent | no new module kind; symlinked into the five devices; tensor plumbing reused | per-slice scalar control flow over tensors reads awkwardly; many tensor temporaries (SciPy uses one 6n² buffer); hard to port SciPy's C 1:1 |
| (b) buffer-level kernels in `rstsr-blas-traits` | a new `matfun/` module of safe functions over column-major `&mut [T]`, calling `LapackDriverAPI` thunks (`gemm`, `getrf`, `getrs`, `gees`, `trsyl`) | 1:1 port of SciPy's C kernels (easy to verify against SciPy); one workspace; batch loop inside; `util/util_eig.rs` is a small precedent of "assembly code next to the drivers" | a new kind of content in the traits crate (algorithms, not translations); `unsafe` at the buffer level; review burden |
| (c) hybrid | kernels as in (b); the linalg entry does the tensor / layout / batch / in-place plumbing and calls a kernel per slice | each layer does what it already does elsewhere | two crates touched per function |

My leaning today is (c): the tensor plumbing (stack walk, device order,
overwritable conversion, dtype promotion for the real→complex cases) is
exactly what the entries already do for every driver, and the kernels are
where the numerical review should focus. A throwaway prototype in this repo
can settle (a) vs (b) on real code before the grill.

---

## 4. Design axes (with leanings, not decisions)

### 4.1 Scope and order

Family A first (`expm`, then `expm_frechet` / `expm_cond`, then
`cosm` / `sinm` / `tanm` and the hyperbolic trio as thin layers), Family B
after the Schur question is settled. Leaning: yes — it gives a self-contained
campaign with SciPy fingerprints that port across all four local libraries.

Open: is the trig / hyperbolic set wanted at all, or only `expm` (+ Fréchet)?
They are 3-line compositions in SciPy; in rstsr each is a trait row, an
entry file, tests and docstrings.

### 4.2 Data-dependent result dtype (Family B)

SciPy's `sqrtm` of a real matrix is real unless a real negative eigenvalue
exists, complex otherwise (`logm`: additionally whenever 2×2 blocks exist;
`funm`: by `_maybe_real`). `Out` is a type — a runtime dtype decision is not
expressible. Candidates:

1. always complex for real input (the `eig` rule; the shelved `schur` grill
   rejected it for `schur` because it loses the real form and pays the
   complex iteration);
2. two entries / a marker: real path that **errors** when no real result
   exists, and a complex path (`eig`-style marker `ComplexSchur` was the
   schur proposal);
3. always compute in complex and return complex, with the real case costing
   2× memory and ~3× time.

For `sqrtm` specifically the check "any negative real eigenvalue" is known
only *after* the Schur form — so option 2 doubles the work in the complex
case, option 1 doubles nothing but loses the common real case. No leaning
yet; this is the single most consequential API question of Family B.

### 4.3 Batch parameters

`expm` chooses `(m, s)` per slice from the slice norm. Per-slice `(m, s)` is
SciPy parity (identical values per slice); a batch-uniform `(m, s)` (max over
the stack) would allow whole-stack GEMM calls but changes values and wastes
work when norms differ. The BLAS device matmul issues one GEMM per slice
anyway (to be confirmed in the prototype), so per-slice costs nothing.
Leaning: per-slice, SciPy parity.

### 4.4 Structured shortcuts in `expm`

SciPy shortcuts diagonal (`exp(d)`) and triangular input (AH2009 §"triangular
matrices": exact first super/subdiagonal during squaring via
`exp_sinch`) — it is an *accuracy* fix, not a speed fix: for
`diag(100, 1)`-like triangular matrices the generic path loses relative
accuracy in the off-diagonal. Including it: O(n²) bandwidth scan, more code;
excluding it: triangular fixtures will not fingerprint against SciPy at
tight tolerance. Lean: include (parity and accuracy), but it can be a second
batch.

### 4.5 Warnings

SciPy *warns*: `logm` when `‖expm(F) − A‖₁ / ‖A‖₁ ≥ 1000ε`, `sqrtm` when
singular or ill-conditioned (`?TRSYL` info), `funm` **prints** (not warns)
when `disp=True`. rstsr has no warning channel; candidates: return an error
(`InvalidValue`) for "no result exists" cases only and stay silent on
accuracy; or add a `_with_errest` form returning `(F, errest)` as `funm(disp=False)`
does. Leaning: hard-fail only on non-existence (`logm` of singular? see 4.6),
plus a separate accuracy-estimate entry if wanted — but this is exactly the
kind of thing the owner should rule on.

### 4.6 Edge and singular cases

- `logm` of a singular matrix: no logarithm exists; SciPy replaces zero
  diagonal entries by an ad-hoc tiny positive value and warns ("in the
  interest of returning something more useful than NaN"). Error, or SciPy's
  fudge?
- `sqrtm` of `[[0, 1], [0, 0]]` (no square root exists): SciPy warns
  "singular"; `sqrtm` of a singular PSD matrix (e.g. `diag(1, 0, 0)`) is fine.
- `signm` of a defective or singular matrix: Newton fallback with shift.
- 1×1 (`exp(a)`, `sqrt` with complex for negative), 0×0 (empty), integer
  input (SciPy → float64), `float16` (n/a), 1-D / 0-d (SciPy quirks:
  `expm(1-D of size 1)` → `[[exp]]`; else error).

### 4.7 1-norm estimator

SciPy uses the exact 1-norm for `n < 400` and the `?LACN2` + GEMV estimator
above (its scalar-loop exact norm is slow). In rstsr the exact norm is a core
reduction (two passes over n² elements, negligible next to the GEMMs), so no
estimator is needed for correctness; a `?LACN2` driver is only a performance
question at very large `n` and multi-threaded GEMM. Leaning: exact norm first,
estimator later if measured.

### 4.8 In-place rule

`expm` preserves dtype and shape → the `inv` rule (owned / mutable input
consumed as scratch) applies naturally. For Family B with real→complex
promotion it cannot. Leaning: follow the carried-over contract per entry.

### 4.9 Newton-type alternatives without Schur

Denman–Beavers (or product-form, or cyclic reduction) for `sqrtm`, Newton
iteration for `signm`, Newton square roots inside the inverse scaling and
squaring for `logm`: Tier-0 algorithms (GEMM + `inv` only, no Schur). Pros:
Family B without waiting for Schur. Cons: no SciPy parity, lower accuracy
(quadratically convergent iterations, error ≈ `sqrt(ε)·κ` unless scaled),
convergence not guaranteed for singular or highly non-normal matrices.
Leaning: not as the default path; at most a documented `method` option much
later — or never.

### 4.10 Hermitian / SPD shortcuts

`expm` / `logm` / `sqrtm` of a Hermitian (PSD) matrix are best done as
`eigh` + scalar function + back-transform: cheaper and more accurate than any
generic algorithm. SciPy has no such option (it documents the recipe in the
`funm` docstring). Leaning: document the composition, do not add
`(a, Hermitian)` overloads now.

### 4.11 Naming and signatures

SciPy names throughout (`expm`, `cosm`, ...), `fractional_matrix_power(a, t)`
separate from the existing `matrix_power(a, isize)`. `funm(a, f)` takes a
closure on scalars — `impl Fn(T) -> T` for complex `T`, and the real→complex
case needs the `eig`-like promotion rules (`funm` of a real matrix with a
function producing complex values...). `signm`'s `rounded_sign` needs
`amax(A)` inside — a SciPy-internal detail that determines its
"eigenvalues near the imaginary axis" behaviour.

### 4.12 faer

Excluded by the owner. Structurally that is the `lstsq` / `lu` / `ldl`
precedent: new `LinalgAPI` rows with BLAS-only impls. Worth noting that
Family A is device-generic *in principle* (it is pure `matmul` + `solve`), so
a faer `expm` would be possible later without Schur; Family B is not (faer
0.24.4 has no public Schur).

---

## 5. Facts worth carrying into the grill

- **SciPy's `expm` is a C kernel** (`_matfuncs_expm.c`, four dtype copies):
  workspace `6n² + 4n`; powers `A², A⁴, A⁶` by GEMM; the AH2009 `ell(A)`
  bounds via `|A|` GEMV spins (so the `s` is usually smaller than Higham
  2005's); `m = 13` uses one `getrf` + one `getrs` (`"T"` — the row-major
  flip of a column-major LAPACK call on a numpy buffer; the rstsr driver
  layer hides that); result `× 2`; `s` squarings by GEMM.
- **SciPy's `sqrtm` is a C kernel**: real `dgees` unsorted; `wr < 0 && wi == 0`
  → complex path (the quasi-triangular form is rotated to complex upper
  triangular in place, then the complex recursion); otherwise the real
  recursion with 2×2 blocks via `dlanv2`; off-diagonal blocks via `?TRSYL`
  (`info > 0` → ill-conditioned); the output buffer is allocated complex and
  *viewed* as real when no slice needed complex — a batch where one slice is
  complex makes the whole output complex.
- **`logm`**: Schur (`rsf2csf` if 2×2 blocks), triangular input shortcut
  (no Schur), `_logm_triu` = inverse scaling and squaring with `_sqrtm_triu`
  (Cython, block size 64) until `‖T − I‖` is below a degree-dependent
  `theta[m]`, then the Padé logarithm in **partial-fraction form**: `m`
  triangular solves `(I + β R)⁻¹ (α R)` over the degree-`m` **Gauss–Legendre
  nodes and weights** (`scipy.special.p_roots`, `m ≤ 16` — a
  special-function input rstsr has no source for; a small
  Newton-on-Legendre helper or a table for `m = 1..16`), then `× 2^s`; and
  a **second `expm`** for the error estimate. Errors (`SqrtmError`,
  `LogmError`) inside become an all-NaN result, not an exception.
- **`funm`**: Parlett recursion in Python loops, `minden` error estimate,
  `_maybe_real`. `signm` = `funm` then Newton (≤ 100 iterations) if the
  estimate is too large.
- **Portability**: Family A touches only GEMM / LU → fingerprints against
  SciPy should port across OpenBLAS / MKL / AOCL (LU pivot ties at the last
  digits aside). Family B: the function value ports, the error estimates and
  the near-axis real-vs-complex decisions do not.
- **Cost**: Schur of a 1024 matrix ≈ 0.6 s single-threaded (schur probe);
  `expm(1024)` ≈ 6 + s GEMMs + 1 LU + 1 solve. The `sqrtm` triangular
  recursion (GEMM-light, TRSYL-heavy) is likely the part that scales worst
  with threads — to be measured.
- **Tests**: the campaign pattern (SciPy 1.18.1 fingerprints generated from
  Python, `func_validation_{f64,c64}.py`, docstring examples, edge cells,
  2–5 fingerprints per function / dtype) applies unchanged; the identity
  checks (`X @ X ≈ A`, `expm(logm(A)) ≈ A`, `cosm² + sinm² = I`) are
  library-independent oracles.

---

## 6. What a scratch prototype could settle before the grill

1. (a) vs (b) vs (c) of §3 on real code: port `matrix_exponential_d` as a
   buffer kernel over `rstsr-lapack-ffi` and compare the ergonomics with a
   `matmul_f` / `lu_factor_f` composition on the `261128` branch.
2. Timings vs SciPy at `n = 64 … 2048`, 1 and 8 threads, OpenBLAS and MKL;
   whether the exact 1-norm vs `?LACN2` matters.
3. Whether the triangular shortcuts (§4.4) change any fingerprint that
   matters (run both paths on triangular fixtures against SciPy).
4. For Family B later: the thread-scaling of the `sqrtm` recursion.

---

## 7. Seed questions for the real grill

1. Scope: Family A only for now (`expm` + Fréchet / cond + trig?) or A + B
   with `schur` un-deferred for the internal unsorted form?
2. Layering: composition (a), kernels (b), or hybrid (c)? Does a new
   "algorithm module" kind in `rstsr-blas-traits` need its own rule in
   `rules/code-concepts.md` / the `lapacke-translation` skill?
3. Result dtype for the real→complex functions (§4.2): always complex,
   erroring real path + complex path, or a marker?
4. Warnings and accuracy estimates (§4.5): silent, error, or an `errest`
   output form? Singular `logm` (§4.6): error or SciPy's fudge?
5. Per-slice `(m, s)` (SciPy parity) — confirm, or batch-uniform for
   performance?
6. Structured shortcuts (§4.4) in scope?
7. Which of the 14 names exactly, and the hyperbolic trig names in rstsr
   style (`coshm`?).
8. Test policy additions: identity-check oracles, fixture sets for
   triangular / nilpotent / defective / singular, the non-portable error
   estimates.
9. Does any of this need a rstsr-ffi change now (`?lanv2` only for Family B)
   or later?

---

## Addendum (same day) — which Schur form Family B needs

Owner direction in the discussion: no full `schur` for now; an unsorted
`?GEES` ("`schur_unsorted`") serves Family B. Question: beyond `sort`,
SciPy's `schur` has `output = 'real' | 'complex'` — do we need only the
real form, or also the complex one? Answer from the source: **the
dtype-preserving real form for both dtypes, plus `rsf2csf`; never the
complexify-first `output='complex'` path.**

| function | real input | complex input | real → complex triangular |
|--|--|--|--|
| `sqrtm` (C kernel) | real `?GEES`, unsorted, `jobvs='V'` → quasi-triangular `T`, `Z`, **`wr`, `wi`**; if some `wr < 0 && wi == 0`, the kernel rotates the 2×2 blocks in place and runs the complex recursion; otherwise the real recursion (2×2 blocks by `?LANV2`) | complex `?GEES` | in-kernel, only when needed |
| `logm` (`_logm`) | `schur(A)` real → `rsf2csf(T, Z)` iff `T` has 2×2 blocks | `schur(A, output='complex')` — `output` is ignored for complex input, so this is just the complex `?GEES` | `rsf2csf` |
| `funm` / `signm` | `schur(A)` real → `rsf2csf` always | complex `?GEES` | `rsf2csf` |
| `fractional_matrix_power` (`_remainder_matrix_power`) | `schur(A)` real → `rsf2csf` iff 2×2 blocks | complex `?GEES` | `rsf2csf` |

- `schur(a, output='complex')` on a real `a` casts to complex and runs the
  complex `?GEES` (`_decomp_schur.py`); no Family B function takes that path.
  They keep the QR iteration in real arithmetic for real input and convert
  the *form* through `rsf2csf` only when the data requires it.
- `schur_unsorted` contract implied: `?GEES(JOBVS='V', SORT='N')`, real and
  complex; returns `T`, `Z`, and the eigenvalues (`wr, wi` / `w` — the
  `sqrtm` check needs them; keep them in the builder's raw result); plus a
  `rsf2csf` helper (Givens rotations, O(n²); SciPy's version calls `eigvals`
  per 2×2 block, the C kernel uses a closed-form rotation). No callbacks,
  no `sdim`, no `BWORK` logic.
- This is the `?GEES` translation minus the sort thunks; a later user-facing
  `schur` with `SchurSort` is additive on the same builder. `sort=None` is
  SciPy's default, so a public `schur_unsorted(a)` equals `scipy.linalg.schur(a)`
  without the option; expose it as `schur_unsorted`, as `schur` now (sort
  overloads later), or keep it internal — a naming / sequence choice. Exposing
  `schur` early would commit the result type before shelved Q2 / Q4 are
  answered.

---

## References

- Al-Mohy & Higham (2009), *A new scaling and squaring algorithm for the
  matrix exponential*, SIAM J. Matrix Anal. Appl. 31(3):970–989.- Higham (2005), *The scaling and squaring method for the matrix exponential
  revisited*, SIAM J. Matrix Anal. Appl. 26(4):1179–1193.
- Higham (2008), *Functions of Matrices: Theory and Computation*, SIAM.
- Higham & Al-Mohy (2010), *Computing matrix functions and the Fréchet
  derivative* (`expm_frechet`, `expm_cond`).
- Deadman, Higham & Ralha (2013), *Blocked Schur algorithms for computing the
  matrix square root*, LNCS 7782:171–182.
- Higham (1987), *Computing real square roots of a real matrix*, LAA 88/89.
- Al-Mohy & Higham (2012), *Improved inverse scaling and squaring algorithms
  for the matrix logarithm*, SIAM J. Sci. Comput. 34(4):C152–C169.
- Higham & Lin (2011), *A Schur–Padé algorithm for fractional powers of a
  matrix*, SIAM J. Matrix Anal. Appl. 32(3):1056–1078.
- Golub & Van Loan, *Matrix Computations*, algorithm 11.1.1 (Parlett
  recurrence, SciPy's `funm`).

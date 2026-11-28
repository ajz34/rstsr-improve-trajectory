# Grill R1 — the Schur-family matrix functions (`sqrtm` / `logm` / `fractional_matrix_power`) on the BLAS devices

rstsr `261128/blas-matrix-functions` @ `62292e5`, rstsr-ffi `main` @ `83efe50`; clean trees; **no rstsr file edited**. Facts verified 2026-11-28 (Asia/Shanghai) against the SciPy 1.18.1 source (`_matfuncs.py`, `_matfuncs_inv_ssq.py`, `_matfuncs_sqrtm.py`, `src/_matfuncs_sqrtm.c`, `_decomp_schur.py`), the rstsr / rstsr-ffi trees, and probes (the `torch` env; ctypes into the four local LAPACK libraries, one per process). Recommended answers are marked ➡️; "yes" accepts the recommendation. The init record with the full fact tables is `GRILL-INIT-PROMPT.md` in this folder; the pre-grill picture is `../DISCUSSION.md` §2 and §4.

---

## Factual baseline (agent-authored)

### 0. What the prompt settles, and what this round does not re-ask

- Subject: `sqrtm`, `logm`, `fractional_matrix_power` (the owner's
  "something like fractional power"); SciPy semantics; BLAS devices only;
  campaign task 2 on the same branch, after `schur`. The names are SciPy's.
- Not in this grill: `expm` (family A, its own grill), `funm` / `signm`
  (their own grill; `fractional_matrix_power` depends on `funm` only through
  its singular-input fallback — Q11 below).

### 1. The three algorithms in one table (SciPy 1.18.1, source read)

| step | `sqrtm` (C kernel) | `logm` (Python + Cython) | `fractional_matrix_power(A, t)` |
|--|--|--|--|
| integer `t` | — | — | `matrix_power(A, int(t))` (NumPy path) |
| triangular-input shortcut | yes (`isschur`: `(quasi-)upper triangular` → no Schur) | yes (`A == triu(A)`) | yes |
| Schur form | real `?GEES` for real input; negative real eigenvalue → rotate the 2x2 blocks to complex triangular in place, then the complex recursion; else the real recursion | Schur; `rsf2csf` iff 2x2 blocks; **zero diagonal → `1e-20` + `LogmExactlySingularWarning`** | Schur; `rsf2csf` iff 2x2 blocks; singular → `FractionalMatrixPowerError` |
| kernel | recursive blocked square root: 1x1 `sqrt`, 2x2 closed forms (real block with `b·c < 0`: `alpha = sqrt((θ + hypot(θ, μ))/2)`), `?TRSYL` for the off-diagonal blocks; a Schur 2x2 block is never split; `?TRSYL` `info > 0` → `inf` + "ill-conditioned" | inverse scaling and squaring: diagonal-only roots until `max|diag − 1| ≤ θ₇`, then norm-driven extra roots (`_sqrtm_triu`, block size 64, `?TRSYL`); Padé degree `m ≤ 16` as `Σ α (I + β R)⁻¹ (α R)` over Gauss–Legendre nodes (m triangular solves); `× 2ˢ`; exact diagonal and superdiagonal | same inverse scaling and squaring with its own `θ` table (`m ≤ 7`), Padé by a continued fraction (`2m` triangular solves) |
| back-transform | `Z U Zᴴ` | `Z U Zᴴ` | `Z U Zᴴ` |
| floor/ceil of `t` | — | — | `svdvals(A)` condition estimate picks `A^a · A^b` with `a = ⌊t⌋` or `⌈t⌉`, `b ∈ (−1, 1)` |
| errors inside | — | `SqrtmError` / `LogmError` → **all-NaN result** (no exception) | LinAlgError inside → `funm` fallback for `t ≥ 0`, all-NaN for `t < 0` |
| accuracy channel | `LinAlgWarning` "singular" (eigenvalue 0) / "ill-conditioned" | `RuntimeWarning` when `‖expm(F) − A‖₁ / ‖A‖₁ ≥ 1000 ε` | none |

`?LANV2` is used by the C kernel only on the **triangular-input shortcut**
(eigenvalues of 2x2 blocks of an already triangular matrix); the recursion
itself uses closed forms.

### 2. The dtype rule, probed (SciPy 1.18.1)

| real input | `sqrtm` | `logm` | `fractional_matrix_power` |
|--|--|--|--|
| real positive spectrum (or `λ > 0` for `logm`) | real | real | real |
| one negative real eigenvalue (`wi == 0`, `wr < 0`) | complex | complex | complex |
| complex pairs only (2x2 blocks, no negative) | real | real | **complex** (via `rsf2csf`) |
| SPD `b-f64` @1024 | real | real | real |
| `a-f64` @1024 (13 negative real eigenvalues) | complex | complex (warns) | complex |

A batch with one complex slice makes the **whole** output complex. The
1x1, `(0, 0)`, and error cells are in the init record (`logm` of `(0, 0)`
raises in SciPy; `sqrtm` of `(0, 0)` is empty).

**This is the central API question of the family (Q1–Q3).** The decision is
data dependent — known only after the Schur form — so one `type Out` cannot
express it.

### 3. rstsr facts

- `rt::linalg::schur` exists (D1–D24); the `GEES_` builder returns
  `(T-buffer, w: Complex<T::Real>, Option<Z>)` — exactly what `sqrtm`'s
  negative-eigenvalue test needs (no `wr`/`wi` plumbing).
- Triangular solves: `TRSM_` builder + the private `trsm_in_place` in
  `ref_impl_blas.rs`; products: `GEMM_` / `matmul_f`; stack walk:
  `StackLayout`, `stack_slice_at[_mut]`, `overwritable_convert_with_order`.
- **Bindings**: `[sdcz]trsyl_` bound in all six ffi crates and
  `LAPACKE_[sdcz]trsyl` in lapack / mkl / aocl / openblas(`lapacke`).
  **`[sd]lanv2_` is bound only in the MKL and AOCL crates** (the netlib
  `lapack.h` is generated from the LAPACKE wrappers and does not declare
  `dlanv2`; the OpenBLAS / KML / BLIS crates symlink the netlib files). The
  symbol is exported by system OpenBLAS 0.3.32, MKL 2026.1 and AOCL 5.3.0
  libflame. No hand-written `extern "C"` block exists anywhere in rstsr —
  FFI lives in rstsr-ffi only.
- Portability probed by ctypes: `?TRSYL` solves to `1.4–1.7e-13` residual on
  all four libraries, but its result is **not build-portable** (fed by
  build-dependent Schur forms); `?LANV2` is identical on all four. The
  function values are *expected* to port (eig-based cross-check of
  `sqrtm(a-f64)` agrees to `2.8e-13 · |S|max`; the SPD case agrees with the
  `eigh` recipe to `2.4e-14`) — to be measured on the Rust kernels in the
  plan.
- Precedents: marker types for optional arguments (`EigSide`,
  `Homogeneous`, `MatrixRankRtol`); one-sentence rustdoc titles; the
  error-variant matching convention (`RSTSRError::InvalidValue(_)`);
  BLAS-only entries get a bullet in `cheatsheet_linalg.md` and
  `array_api_standard_extension.md` (no cheat-sheet row: that suite is
  faer-backed).

### 4. Portability — what shapes the tests

| quantity | expectation |
|--|--|
| function value, `n ≤ 64` fixtures | build-portable (a function of `A`; different rounding paths only) |
| 1024 fingerprints | expected portable (cross-checks above); **measure on the kernels across the four libraries before fixing the tolerances** |
| error estimates (`errest` of `logm`, `sqrtm`'s TRSYL flag) | **not** build-portable (depend on the Schur basis) |
| real-vs-complex decision near the negative axis | not build-portable (`wi == 0` tests on rounded values) |

### 5. Skill gaps (the `lapacke-translation` gap-notice rule)

The recipe covers translating **one** LAPACK routine into a driver; the
matrix functions are multi-step algorithms with per-slice scalar control
flow and own numerics. The recipe has no rule for (a) where such an
algorithm lives, (b) a routine (`?TRSYL`) with a `scale` out-parameter and
`info > 0` as a *valid* result, (c) a missing binding (`?LANV2`) whose
  symbol the vendor libraries export but the netlib-generated header
  lacks. Recorded in Q9; the skill is left untouched.

---

## Round 1 — the frontier

❓ **Q1 - Result type: `Tensor<Complex<T::Real>>` for real input, always** —
the `eig` rule ("the result is complex in every case; SciPy and NumPy
return real-typed … when a real input has a real spectrum").

- `sqrtm(&a)`, `logm(&a)`, `fractional_matrix_power((&a, t))` of an `f32` /
  `f64` input return `Tensor<Complex<f32|f64>, DeviceBLAS, D>`; a complex
  input keeps its dtype. Static dims typed by `a`.
- Why: the dtype is a **runtime** property of the data, and a matrix
  function is a function of `A` — so the value is unique and the complex
  result is exact where SciPy's real one is (the imaginary part is
  `O(ε)` noise there, like `eig`'s). No second entry, no marker, no
  "errors when complex" path. The common real case does **not** pay the
  complex iteration: the kernels run the real branch internally (the real
  Schur form, the real recursion) and only the **final result is written
  into a complex output tensor** (`im = 0`): the extra cost is one `n²`
  pass, not `2×` memory for the work or `3×` time.
- Rejected: (a) two entries / a marker (`sqrtm` erroring when no real result
  exists + a complex form) — doubles the API for every function and the
  check is only known after the Schur form; (b) an `enum` result — no
  precedent, every consumer matches; (c) always computing in complex —
  pays the complex QR iteration for the common case.

➡️ Yes.

---

❓ **Q2 - The three entries and their signatures**:

- `sqrtm(a)` — SciPy's `sqrtm(A)`: the principal square root if it exists.
- `logm(a)` — SciPy's `logm(A)`: the principal logarithm.
- `fractional_matrix_power((a, t))` with `t: T::Real` — SciPy's
  `fractional_matrix_power(A, t)`: `A^t`; integer-valued `t` goes through
  `matrix_power` (SciPy's path) and returns the input's dtype (`Tensor<T>`),
  a truly fractional `t` returns complex for real input (Q1). The exponent
  is a scalar of the input's real type (a bare `2.0` with an `f32` input
  must be `2.0_f32`, the `matrix_rank` rtol rule).
- Four input kinds each (`&TensorAny`, `TensorView`, `Tensor`, `TensorMut`),
  per-matrix-slice of an n-dim stack (matrix axes last under `RowMajor`,
  first under `ColMajor` — the `StackLayout` rule). `[SqrtmAPI] [sqrtm]
  [sqrtm_f]`, `[LogmAPI] [logm] [logm_f]`,
  `[FractionalMatrixPowerAPI] [fractional_matrix_power]
  [fractional_matrix_power_f]` rows in the three `duplicate_item` tables;
  functions in `rt::linalg` through the prelude (no `rstsr` facade edit).
- Names: SciPy's throughout (the owner's prompt: "logm/sqrtm … fractional
  power"). `matrix_power(a, isize)` stays the integer-power entry; no
  `matrix_sqrt` / `matrix_log` renames.

➡️ Yes.

---

❓ **Q3 - Errors, singular and non-existent cases: error where no value
exists, the value where one exists; no fudge**:

- `logm` of an exactly singular matrix: SciPy replaces a zero diagonal by
  `1e-20` and warns ("in the interest of returning something more useful
  than NaN"). **rstsr errors** (`InvalidValue`: the matrix is singular; no
  logarithm exists) — the `lu_factor` / `matrix_power` precedent of a
  singular base.
- `sqrtm` with a zero eigenvalue: a root **exists** for a singular PSD
  matrix (SciPy returns it, warns "singular") and **does not** for
  `[[0, 1], [0, 0]]` (SciPy returns `[[0, inf], [0, 0]]`, warns). rstsr
  returns the value in both cases, `inf` entries included (the `inv` /
  `lu_solve` rule: "a singular `U` gives `inf`/`NaN`"); the docstring says
  so, and `X @ X` vs `A` is the caller's check.
- `fractional_matrix_power` of a singular matrix with a fractional `t`:
  `t < 0` → no value exists → `InvalidValue` (SciPy: all-NaN); `t > 0` →
  a value exists (`0^t = 0` on the null space; SciPy computes it through
  its `funm` fallback) → `InvalidValue` **until `funm` exists** (Q11), then
  the fallback; `t == 0` is the integer path (`matrix_power`, the identity).
- Non-square / `ndim < 2` → `InvalidLayout`; a NaN / `inf` input is not
  pre-checked (the skill §6 rule) and gives LAPACK's own failure
  (`info > 0` → `InvalidValue`) or `inf`/`NaN` entries.

Alternatives: (i) also error on the `sqrtm` cases (a non-existent root is an
error, not `inf`) — diverges from SciPy on the PSD case, which is common
and well-defined; (ii) full SciPy parity with the fudge (`1e-20`) and no
warnings — returns a made-up value silently; (iii) as above.

➡️ Yes (alternative iii): error where no value exists; the value, `inf`
included, where one exists; the `funm` fallback deferred to Q11.

---

❓ **Q4 - The accuracy channel: silent, no `_with_errest` form**: rstsr has
no warning channel; the SciPy warnings carry no value the caller can act on
in a `Result` API.

- No error-estimate output now: `sqrtm`'s "ill-conditioned" is `?TRSYL`
  `info > 0` → the entry puts `inf` where SciPy does and stays silent; the
  docstring tells the caller to check `is_finite` (or `X @ X` vs `A`).
- `logm`'s `errest` needs a **second `expm`** — `expm` does not exist yet
  (family A grill). Silent anyway.
- Alternative: a `logm_with_errest` / `sqrtm_with_info` form now — an extra
  trait row, entry, tests for each; or a `(F, errest)` result struct.

➡️ Yes (silent, documented).

---

❓ **Q5 - Layering: the `matrix_power` / `norm` precedent — tensor-level
composition in `rstsr-linalg-traits`, with the numerics in a new
`matfun/` module of `rstsr-blas-traits`** (the hybrid (c) of the
pre-grill, with the kernels placed in the traits crate):

- **`rstsr-blas-traits/src/matfun/`** (new; shared by the five devices,
  no symlink needed — the crate is compiled once): safe functions over
  column-major slices — `sqrtm_recursion_<T>(&mut [T], n, ld) -> info`,
  `rsf2csf`, `sqrtm_triu` (the blocked triangular square root for `logm`
  / `fmp`), `logm_triu`, the Padé helpers, Gauss–Legendre nodes — calling
  the `?TRSYL` driver trait (Q9) and pure scalar math; 1:1 ports of the
  SciPy kernels, unit-tested on raw buffers.
- **`rstsr-linalg-traits`**: `blas_impl/{sqrtm,logm,fractional_matrix_power}.rs`
  (symlink ×5) do the tensor plumbing — `StackLayout`, device order, the
  one `overwritable_convert_with_order`, fresh output stacks, per-slice
  `GEES` → kernel → `GEMM` back-transform → `assign` into the complex
  output — and nothing numeric.
- Why not pure tensor composition (option (a)): per-slice scalar control
  flow (degree choice, recursion, root counts) over tensors reads
  awkwardly, allocates many temporaries, and cannot be checked 1:1 against
  SciPy's C kernels; the kernels are where numerical review should focus.
  Why not drivers (option (b)): they are not a routine translation.

➡️ Yes.

---

❓ **Q6 - `?LANV2`: not needed — the closed form of the standardized 2x2
block replaces it; the campaign needs no FFI change**:

- SciPy's `sqrtm` kernel calls `?LANV2` in **one** place only: the
  triangular-input shortcut, to get the eigenvalues of the 2x2 diagonal
  blocks of an already `(quasi-)upper triangular` matrix. For a
  standardized block `[a b; c a]` (`b·c < 0`) the eigenvalues are the
  closed form `a ± sqrt(-b·c) i` — the formula the schur validator and the
  schur tests already use (`spectrum_from_real_t`) — and `?LANV2` on such a
  block returns exactly those numbers (probed: `0.3 ± 4.0i` on all four
  libraries). The recursion's own 2x2 cases are closed forms in SciPy too.
- Why not bind it: `[sd]lanv2_` is missing from the netlib `rstsr-lapack-ffi`
  (the netlib `lapack.h` is generated from the LAPACKE wrappers and no
  `LAPACKE_dlanv2` exists), which OpenBLAS / KML / BLIS symlink; binding it
  is a generator patch + regeneration + rstsr-ffi commit for a routine a
  two-line formula replaces.
- Alternative A: a hand-written `extern "C" dlanv2_` in the thunk — breaks
  the "FFI lives in rstsr-ffi only" convention and the `ilp64` /
  `dynamic_loading` stories.
- Alternative B: bind `[sd]lanv2_` through a generator patch of
  `rstsr-lapack-ffi` (an asserted append of the two declarations to
  `header/lapack.h`, regeneration, its own rstsr-ffi PR) and use it as
  SciPy does.

➡️ Yes (closed form). Say "bind `lanv2`" for alternative B.

---

❓ **Q7 - `rsf2csf`: an internal helper, not an entry** — a kernel in
`matfun/` (`rsf2csf(&mut T, &mut Z, n)` over column-major buffers, SciPy's
bottom-up Givens loop) used by `logm` / `fractional_matrix_power` when the
real Schur form has 2x2 blocks.

- Not public in this task: a public `rsf2csf(T, Z)` would need its own
  entry, four input kinds, layout tests and docs — and the complexify-first
  `output = 'complex'` form of `schur` was already dropped in the schur
  grill (D2). Carried to the "later" list.
- Alternative: a public `rt::linalg::rsf2csf` now (SciPy's signature
  `(T, Z) -> (T, Z)` of a real quasi-triangular `T`).

➡️ Yes (internal).

---

❓ **Q8 - The triangular-input shortcuts: in scope**, SciPy parity.

- Each entry first tests whether the slice is `(quasi-)upper triangular`
  (an O(n²) scan below the first subdiagonal; 2x2 blocks allowed for the
  real form) and skips `?GEES` for such slices, taking eigenvalues from the
  diagonal (real: 1x1 and standardized 2x2 blocks by the closed form).
- Why: parity (SciPy does it: its C kernel's `isschur`, `_logm`'s
  `array_equal(A, triu(A))`), accuracy (the Schur form of an already
  triangular matrix is the matrix), and it is the only place the "real
  triangular with negative diagonal" branch of `logm` is exercised cheaply.
- Alternative: always Schur — simpler, one path, small accuracy cost,
  values would differ from SciPy's on triangular inputs (different rounding
  path), the tests would need triangular fixtures pinned to our own values.

➡️ Yes.

---

❓ **Q9 - `?TRSYL` driver: a builder in the `GEEV`/`GEES` shape**, for the
blocked square-root recursion and the inverse scaling and squaring.

- `pub trait TRSYLDriverAPI<T>` in `src/lapack_eig/trsyl.rs` (next to
  `gees.rs`; `?TRSYL` lives in the eig chapter of LAPACK): `unsafe fn
  driver_trsyl(order, trana: char, tranb: char, isgn: i32, m, n, a: *const
  T, lda, b: *const T, ldb, c: *mut T, ldc, scale: *mut T::Real) ->
  blas_int` (`info > 0` is a **valid result** — the equation is singular /
  ill-conditioned; the builder returns it, `internal_run` style).
- Builder `TRSYL_<'a, 'b, 'c, B, T> { a: TensorView, b: TensorView, c:
  TensorReference }` → `(TensorMutable2<'c, T, B>` (the solution in `c`),
  `T::Real` (the `scale`))`; `run()` = `internal_run()`; the caller scales
  (`X = scale · C`) — the recursion applies the scale only to the block
  it solved for, which a builder that pre-scaled would hide.
- Aliases `TRSYL` / `STRSYL` / `DTRSYL` / `CTRSYL` / `ZTRSYL`; thunk
  `driver_impl/lapack/eig/trsyl.rs` (LAPACKE translation: no workspace, no
  query — the `getrf` shape; RowMajor → the three matrices transposed:
  `Cᵀ = Aᵀ`-solved … the LAPACKE `?trsyl_work` RowMajor branch transposes
  `A`, `B` in and `C` back) and passthrough `driver_impl/lapacke/eig/trsyl.rs`
  (high-level `LAPACKE_?trsyl`); registered `+ TRSYLDriverAPI<T>` in the
  `LapackDriverAPI` bundle; `pub mod trsyl;` ×3.
- Alternative: no driver — call `LAPACKE_?trsyl` (or `lapack_ffi::lapack::?trsyl_`)
  directly from the kernels — breaks the layering (FFI outside
  `driver_impl`), no `lapacke` passthrough parity, no layout handling.

➡️ Yes.

---

❓ **Q10 - Tests: fingerprints + identities, no portable error estimates**:

- Driver `blas_tests_impl/driver_impl/f64/trsyl.rs` (new; symlink ×5;
  validator section `# ### trsyl`): layout matrix of the three operands ×
  `n ∈ {1, 2, 3, 5, 6}`: parity against the f-contig run, the Sylvester
  residual `A X + X B = scale·C` (the ctypes probe's check), `scale`
  read-back, zero-size (m = 0 or n = 0: `info = 0`, `C` untouched —
  the zero-size synthesis), `info > 0` on a singular pair (the `sqrtm`
  recursion's `n == 3` garbage case: `?TRSYL` returns `info > 0` and the
  kernel puts `inf`), non-square-ish rejects (`lda < m` → Fortran `-8` /
  `-10`).
- Linalg `linalg_func/func_{f64,c64}/{sqrtm,logm,fractional_matrix_power}.rs`
  (symlink ×5 each), validator sections `# ### sqrtm` / `# ### logm` / `# ###
  fractional_matrix_power` in both scripts:
  - **f64 fingerprints** (SciPy 1.18.1, tolerance `1e-8`), 4 values: the
    SciPy docstring 2x2 example `A = [[1, 3], [1, 4]]` (`sqrtm` and
    `logm`; the validator prints the two fingerprints — `fmp(A, 0.5)`
    equals the `sqrtm` value, asserted, not counted), and the 1024
    `b-f64` manifest (SPD, the real branch): `fp(sqrtm) =
    -4.459635448230355`, `fp(logm) = -3.1371817220735885`. The 1024
    `a-f64` case (complex branch, 13 negative real eigenvalues; SciPy
    `fp(sqrtm) = -162.53721592588363 + 234.08782597473368i`, `fp(logm) =
    -299.0662540702193 + 231.47021427866218i`) is **self-validated**
    (dtype complex, finite, `X @ X ≈ A` for `sqrtm`), not fingerprinted:
    the complex branch carries the largest cross-build rounding spread
    (the in-kernel rotation of the 2x2 blocks), and the 1–4 rule leaves
    no room.
  - **c64 fingerprints**, 2 values: 1024 `a-c64` manifest, `fp(sqrtm) =
    56.186398698750224 - 310.4350579856976i`, `fp(logm) =
    80.04527596449307 - 213.45771536075338i` (real and imaginary parts
    compared separately, the c64 convention). `fractional_matrix_power`
    has no c64 fingerprint: its `t = 0.5` value equals `sqrtm`'s.
  - **Self-validation at 1024 and small sizes**: `sqrtm`: `X @ X ≈ A` on
    both 1024 manifests (library-independent oracle); `logm` has no
    `expm`-free identity — its 1024 cases assert the fingerprints, the
    dtype branch and finite-ness, and the `expm(logm(A)) ≈ A` test is a
    plan item of the `expm` grill (added there, or here when `expm`
    lands). `fractional_matrix_power`: `fmp(0.5) @ fmp(0.5) ≈ A`, and
    `fmp(a, 0.5) ≈ sqrtm(a)` (the same value on the SPD manifest, an
    internal consistency check).
  - **Small sizes**: batch parity, both device orders, layouts, the four
    input kinds (an owned / mutable input is consumed as the Schur
    scratch — the `schur` rule), zero-size (`(0, 0)` and an empty batch:
    the three entries return empty outputs and make no driver call —
    SciPy's `logm((0, 0))` raises `ValueError` on an empty `argmax`, an
    internal accident, not a semantics to copy; documented divergence),
    `ndim < 2`, non-square, the error cells of Q3, the dtype-branch cells
    (`diag(1, -2, 3)`, the rotation matrix, a real positive-spectrum
    non-symmetric matrix).
  - Fixture cells (SciPy values at full precision go into the validator
    sections; probed today: `logm` of the triangular `[[1, 1], [0, -1]]`
    is complex with `fp ≈ -3.959i`; `fmp(·, 0.5)` of the rotation matrix
    is complex with `fp = 0.6834` — the `rsf2csf` branch — while its
    `sqrtm` and `logm` stay real; `fp(fmp([[1,3],[1,4]], 0.5)) =
    -0.6596245061455617` vs `fp(sqrtm) = -0.659624506145561`, the two
    algorithms agree to `5e-16`): the triangular-input shortcut (an upper
    triangular matrix with a negative diagonal for `logm` — the cheap
    real→complex branch; the rotation matrix, whose Schur form is its own
    2x2 block),
    the 1x1 cases (`sqrtm([[-4]]) = 2i`, `logm([[-1]]) = iπ`,
    `logm([[0]])` errors), the singular cells of Q3, batch dtype
    promotion (one negative-eigenvalue slice makes the batch's output
    complex).
  - Verification matrix: OpenBLAS `lapack` (system 0.3.32) and `lapacke`
    (conda 0.3.34), MKL 2026.1 and AOCL 5.3.0 (the three entries'
    subsets), BLIS / KML `cargo check --all-targets`, ilp64 `cargo
    check`, clippy `-D warnings` (the CI command `--all-targets
    --all-features`), `cargo fmt --check`, `cargo doc`, the cheat-sheet
    test.

➡️ Yes, with the 1–4-values trim.

---

❓ **Q11 - `fractional_matrix_power`'s `funm` fallback: not now** — a
singular matrix with `t > 0` errors (`InvalidValue`), as (iii) of Q3; the
`funm` / `signm` grill decides later whether a `funm` exists and the
fallback is added.

➡️ Yes. Say "pull `funm` forward" to open its grill next (before `expm`).

---

❓ **Q12 - Docs, delivery, skill**: the `schur` set.

- Rustdoc on the three module docs (one-sentence titles; Matrix slices,
  The inputs are consumed as scratch, Result dtype, Overloads, See also);
  bullets in `cheatsheet_linalg.md` ("DeviceFaer backend notes") and
  `array_api_standard_extension.md`; no cheat-sheet row (faer-backed
  suite), no new page.
- Delivery: own commits on `261128/blas-matrix-functions` (driver `?TRSYL`
  → kernels → types / composition → entries + wiring → tests + validators →
  docs), each building and passing on its own; no commit in rstsr without
  the owner's word; no push; **no PR** until the campaign's matrix
  functions are implemented.
- Skill: the three gaps of §5 recorded here, the skill left untouched.

➡️ Yes.

---

❓ **Q13 - Recording**: this session lives in
`2026-11-28-blas-matrix-functions/schur-family/` (`GRILL-INIT-PROMPT.md`,
this file, your `GRILL-R1-ANSWERS.md`; `DECISIONS.md` and `PLAN.md` land in
the same subfolder), the task-dir README gets the subfolder row, and a
memory note records the state.

➡️ Yes.

---

## Carried to the plan (not decisions)

- The exact kernel inventory and signatures of `matfun/` (which helper is
  `pub`, which module-private), the `?TRSYL` RowMajor bridge details, the
  per-slice flow of the three entries (where the `w` of `GEES` is read for
  the branch, how a complex output of a real computation is written).
- The fingerprint list and tolerance, the fixture list (which cells are
  asserted at which tolerance), the validator sections.
- Which small-size cells become `zero_size` harness cells (OpenBLAS
  `tests/zero_size/lapack.rs`).
- Whether `logm`'s error estimate needs `expm` first (it does) and the
  order of the later grills (`expm` → `funm`; see Q11).
- The rustdoc text of the three entries and the two doc bullets.

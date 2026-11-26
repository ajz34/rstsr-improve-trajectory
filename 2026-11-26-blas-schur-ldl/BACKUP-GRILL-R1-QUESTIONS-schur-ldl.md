# Grill R1 — `schur` and `ldl` on the BLAS devices

rstsr `261126/blas-lu` @ `287e78e` (7 commits over `main` `68f4891`), rstsr-ffi
`83efe50`; clean trees; **no rstsr file edited**. Facts verified 2026-11-26
(Asia/Shanghai) against the SciPy 1.18.1 source and runtime, the LAPACK 3.12.x
and LAPACKE sources, the local faer 0.24.4 checkout, the rstsr / rstsr-ffi
trees, and the four local LAPACK libraries called through ctypes.
Recommended answers are marked ➡️; "yes" accepts the recommendation.

---

## Factual baseline (agent-authored)

### 0. What the QR, eig, lstsq and LU sessions settle for this campaign

Read in full: `2026-11-24-blas-qr/`, `2026-11-24-blas-eig/`,
`2026-11-25-blas-lstsq/`, `2026-11-26-blas-lu/`. Carried over without re-asking:

- **Layers**: driver tier (`rstsr-blas-traits/src/lapack_*` + shared
  `driver_impl/{lapack,lapacke}`), composition `ref_impl_*` in
  `ref_impl_blas.rs`, entry `blas_impl/<fn>.rs` symlinked as
  `linalg_auto_impl/<fn>.rs` into the five device crates, tests in
  `blas_tests_impl/{driver_impl,linalg_func}` symlinked the same way.
- **Signature style**: SciPy-shaped; a result struct with tuple `From`/`Into`;
  runtime options are tuple elements; an option that changes the output arity
  or dtype is a type-level marker (`Homogeneous`) or a separate form.
- **Stacking**: n-dim via `StackLayout`, matrix axes last under `RowMajor` and
  first under `ColMajor`; outputs keep the batch shape.
- **Input policy**: an in-order owned / `TensorMut` input is consumed and
  destroyed; an immutable or off-order one is only read; no `overwrite_*` /
  `check_finite` flags, no NaN pre-check.
- **Tests**: Python validators generate the fingerprints (2–5 large 2-D cases
  per function and dtype); overload / parameter / layout tests at small
  sizes; OpenBLAS under `lapack` and `lapacke`, MKL / AOCL subsets, BLIS / KML
  `cargo check`.
- **Owner decisions on record**: thunks follow LAPACKE literally; plain
  `rows * ld` spans; a failed call skips the write-back, except that a routine
  whose `info > 0` is a valid result writes back for `info >= 0` (LU);
  separate commits; no decision ids in rstsr code; one-sentence docstring
  titles; skill edits only on a contradiction.
- **Scope and shape precedents**: `lstsq` and `lu` are BLAS-only (no faer
  entry, no cheat-sheet row, a "DeviceFaer backend notes" bullet); one result
  struct for every form with an `Option` field (`LuResult`); plain `bool`
  options where no type is needed (`permute_l`, the `hermi` of
  `solve_symmetric`).

### 1. What exists today

- **No `schur`, no `ldl` anywhere**: no entry, no builder, no driver trait,
  no doc mention; not on the faer device. NumPy and the array API have
  neither name, so SciPy is the only reference.
- faer 0.24.4 has **no public Schur decomposition**: only the `#[doc(hidden)]`
  low-level `linalg::evd::schur::multishift_qr` / `lahqr`. Its
  `MatRef::ldlt` and `lblt` are other factorizations: an unpivoted `L D Lᴴ`
  (errors on a zero pivot) and a block `L B Lᴴ` **without row permutation**;
  neither is SciPy's `ldl` object.
- rstsr pieces to reuse:
  - `SYSV` (`lapack_solve/sysv.rs`, thunks `solve/sysv.rs`): `SYTRF` is its
    factorization half — same `uplo`, `ipiv` and `lwork` query; the complex
    form splits into a symmetric / Hermitian twin (`HERMI` column).
  - `GEEV` builder: square check, zero-size synthesis, scratch consumption,
    `internal_run` carrying raw results.
  - `LuResult` (one struct, `Option` field), `solve_symmetric`'s
    `(a, b, hermi, uplo)` argument table, `GETRF_::run_with_info`.

### 2. Reference semantics (SciPy 1.18.1, source read and probed)

**`scipy.linalg.schur(a, output='real', sort=None)`** → `T, Z` with
`A = Z T Zᴴ`, batched `(..., M, M)`.

| aspect | behaviour |
|--|--|
| real `a`, `output='real'` (default) | `?GEES` real: `T` real, upper **quasi**-triangular (standardized 2x2 blocks `[a b; c a]`, `b·c < 0`), `Z` real orthogonal |
| real `a`, `output='complex'` | casts `a` to complex and runs the **complex** `?GEES`: the complex iteration on a complex copy, not a conversion of the real form (`rsf2csf` is a separate SciPy function) |
| complex `a` | complex Schur form; `output` is ignored |
| `sort` | `None`, a callable, or `'lhp'` / `'rhp'` / `'iuc'` / `'ouc'`: selected eigenvalues move to the top-left of `T`; adds a third output `sdim` (number of selected eigenvalues; a conjugate pair counts 2), batch-shaped |
| empty `(0, 0)` | `(empty_like(a), empty_like(a))`; with `sort`, `sdim` is the Python `int 0` for an unbatched input (a quirk) and batch-shaped for a stack |
| errors | `ValueError: expected square matrix` for non-square / 1-D; `LinAlgError` for `info = N+1` (eigenvalues too close to reorder), `N+2` (leading eigenvalues no longer satisfy the condition), other `info > 0` (QR failed to converge); `ValueError` for `info < 0` |
| other | integer input → float64; `lwork` is deprecated and unused; `check_finite` |

Docstring example (3x3, `A = [[0, 2, 2], [0, 1, 2], [1, 0, 1]]`): `T` and `Z`
to 8 digits.

**`scipy.linalg.ldl(a, lower=True, hermitian=True)`** → `lu, d, perm`,
batched `(..., N, N)`; `A = lu @ d @ luᴴ` and `lu[perm, :]` is unit lower (or
upper) triangular.

| aspect | behaviour |
|--|--|
| routine | complex and `hermitian` → `?HETRF` (`A = U D Uᴴ` or `L D Lᴴ`); otherwise `?SYTRF` (complex **symmetric**: `A = L D Lᵀ`) |
| `lower` | selects the triangle of `a` that is read **and** the outer factor (`lu` is lower for `True`) |
| `d` | the dense `(N, N)` block-diagonal matrix with 1x1 and 2x2 blocks (Hermitian, or symmetric for `hermitian=False`), input dtype |
| `perm` | int64, 0-based; `lu[perm]` is triangular |
| `info > 0` | **not raised** (LAPACK: factorization completed, `D(i,i)` exactly zero). Probe: `ldl(zeros((3, 3)))` → `lu = I`, `d = 0`, `perm = [0, 1, 2]` |
| `info < 0` | `ValueError` |
| only one triangle | the other triangle of `a` is never referenced (probed with garbage there) |
| complex diagonal, `hermitian` | imaginary parts ignored; SciPy emits a `ComplexWarning` |
| empty `(0, 0)` | `(empty_like(a), empty_like(a), array([], int))` |
| other | integer input → float64; non-square → `ValueError` |

Docstring example (`A = [[2, -1, 3], [0, 2, 0], [0, 0, 1]]`, `lower=0`):
`lu = [[0, 0, 1], [0, 1, -0.5], [1, 1, 1.5]]`, `d = diag(-5, 1.5, 2)`,
`perm = [2, 1, 0]`.

SciPy builds `d` and the permuted `lu` itself, in three O(n²) Python helpers
(`_ldl_sanitize_ipiv`, `_ldl_get_d_and_l`, `_ldl_construct_tri_factor`); it
does not call `?SYCONV`.

### 3. LAPACK / LAPACKE facts

- **`?GEES(JOBVS, SORT, SELECT, N, A, LDA, SDIM, WR, WI, VS, LDVS, WORK,
  LWORK, BWORK, INFO)`**; the complex form has `W` and an extra `RWORK(N)`.
  `A` is overwritten by `T`; `VS` holds `Z`. Real `LWORK >= max(1, 3N)`,
  complex `>= max(1, 2N)`, both by query; `BWORK(N)` is used only with
  `SORT = 'S'`. `SELECT` is an external `LOGICAL` function — real
  `SELECT(WR, WI)`, complex `SELECT(W)` — and is not referenced when unsorted.
- rstsr-ffi binds the callback as `LAPACK_D_SELECT2 = Option<extern "C"
  fn(*const f64, *const f64) -> lapack_int>` and `LAPACK_Z_SELECT1` likewise:
  the LAPACKE ABI (`lapack_logical = lapack_int`, arguments by reference).
- `INFO`: `<= N` QR failure; `N+1` reordering failed; `N+2` condition violated
  after reordering.
- LAPACKE bridges: RowMajor `dgees_work` checks `lda < n` (LAPACKE `-7`,
  Fortran `-6`) and `ldvs < n` (`-12`, Fortran `-11`; complex `-10`), queries
  with the real lds `MAX(1, n)`, transposes `a` in and **both** `a` and `vs`
  back, unconditionally. The high-level `cgees` allocates `bwork` (when
  sorted) and `rwork = MAX(1, n)` **before** the query.
- **`?SYTRF` / `?HETRF(UPLO, N, A, LDA, IPIV, WORK, LWORK, INFO)`**: plain
  `lwork` query (`LQUERY` confirmed in the source; the header omits it), no
  `rwork`. `IPIV(k) > 0`: rows / columns `k` and `IPIV(k)` interchanged,
  1x1 block; a negative entry repeated on both rows of a 2x2 block carries
  the interchanged row as `-IPIV(k)`. `INFO > 0`: `D(i,i)` exactly zero,
  factorization completed.
- LAPACKE `dsytrf_work` / `zhetrf_work` RowMajor: `lda < n` (LAPACKE `-5`,
  Fortran `-4`), **triangle-only** `dsy_trans` / `zhe_trans` bridges — which
  the rstsr policy replaces by full-matrix bridges (skill §2b).
- FFI: `[sdcz]gees_`, `[sdcz]sytrf_`, `[cz]hetrf_` and
  `LAPACKE_[sdcz]gees` / `[sdcz]sytrf` / `[cz]hetrf` are bound in all six
  crates; the system OpenBLAS 0.3.32 exports the Fortran names.
  `checonv_` / `zheconv_` are **not** bound (not needed, see §2).

### 4. Portability across LAPACK builds — the fact that shapes the tests

ctypes into the four local libraries, SciPy 1.18.1 (scipy-openblas 0.3.34,
ILP64) as the reference, manifest data `a-f64` / `a-c64` at 1024.

**`ldl` ports.** For `a + aᵀ` (f64), `a + aᴴ` (Hermitian c64) and `a + aᵀ`
(symmetric c64), lower and upper: `perm` **identical** on all five builds;
fingerprint deltas of `lu` and `d` against SciPy at most `9e-11` and
`5e-10` (fingerprint magnitudes 35 … 5300). Direct fingerprints work.

**`schur` factors do not port.** `fp(T)` of the real Schur form of `a-f64`:

| build | `fp(T)` | `fp(Z)` |
|--|--|--|
| SciPy (scipy-openblas64 0.3.34) | −1075.345961 | — |
| system OpenBLAS 0.3.32 | 754.350325 | 2.592829 |
| conda OpenBLAS 0.3.34 | −81.580739 | −18.928667 |
| conda OpenBLAS 0.3.30 | −934.694639 | — |
| MKL 2026.1 | −102.099283 | −13.639056 |
| AOCL 5.3.0 (libflame) | −76.843348 | 5.471250 |

Every one of them reconstructs `A` to `1e-13` with an orthogonal `Z`
(`3e-14`). Two independent causes, measured on the OpenBLAS pair:

1. from n = 32 on, the **orientation of a 2x2 block** (its two basis vectors
   swapped, the block transposed) flips on rounding differences between
   builds — the Schur form is unique only up to that;
2. from n ≈ 256 on, the **eigenvalue order along the diagonal** itself
   differs. The order is whatever the QR iteration deflates first; that it
   is build-dependent is measured, which step makes it so is not.

A canonicalized comparison (block swap + sign normalization per column) still
differs by O(1) from n = 64, on every library. So `T` and `Z` of a large
random matrix cannot be fingerprinted against SciPy.

**What ports for `schur`** (deltas against SciPy, all four libraries):

| quantity | agreement |
|--|--|
| sorted spectrum, real and imaginary parts sorted separately | `≤ 8e-12` |
| `sdim` for `lhp` / `iuc` | exact: 513 / 3 (real `a`), 512 / 0 (complex `a`) |
| sorted leading eigenvalues (real parts) after sorting | identical to 9 digits |
| projector `Z[:, :sdim] Z[:, :sdim]ᴴ` of the selected invariant subspace | `≤ 1e-12` |
| SciPy docstring 3x3 example, `fp(T)` / `fp(Z)` | `5.344552916503` / `-0.119518079348`: exact on OpenBLAS, `2e-16` on MKL / AOCL |

**Callbacks work on all four libraries** (ctypes `int (*)(const double*,
const double*)`): `sdim` equals SciPy's for every preset, including a
predicate true for one member of a conjugate pair (`sdim = 2`).

Cost: a 1024 `dgees` takes about 0.6 s single-threaded on each library.

Side observation: the system (amd64v3) OpenBLAS returns a sound complex Schur
form at 1024 (`zgees`: residual `1.1e-13`, unitary `2.5e-14`) although the
same build's `zgeev` eigenvectors are defective.

### 5. Skill coverage (`lapacke-translation`)

- §3a has **no workspace rows** for `gees` and for `sytrf` / `hetrf`.
- The recipe has **no rule for callback arguments** (`SELECT`-style function
  pointers) — a situation it does not cover.
- §6 lists "no Schur/QZ family" as a deviation of the `eig` campaign; it
  reads as a blanket ban and needs a word once `schur` exists.
- The skill file carries an uncommitted edit in rstsr-agents (LU's `info > 0`
  exception).

### 6. Repository state relevant to delivery

- The LU branch is unmerged: the new entries edit the same shared files
  (`traits_def.rs` tables, preludes, `LapackDriverAPI`, the validator
  scripts, the shared test `mod.rs` lists, and the five per-device
  `src/linalg_auto_impl/mod.rs` lists, which are real files).

---

## Round 1 — the frontier

❓ **Q1 - Scope: `schur` + `ldl`, BLAS devices only, SciPy semantics**:
two entries on the five BLAS devices through the shared trees, in the line of
the earlier campaigns.

- `schur` = SciPy `schur`: the standard Schur decomposition `A = Z T Zᴴ`
  (`?GEES`), real and complex input.
- `ldl` = SciPy `ldl`: the Bunch–Kaufman factorization with row permutation
  (`?SYTRF` for real and complex-symmetric, `?HETRF` for Hermitian), in
  SciPy's `(lu, d, perm)` form.
- No faer entry for either (faer has no public Schur decomposition; its
  `ldlt` / `lblt` are unpivoted and of another shape). A "DeviceFaer
  backend notes" bullet, no cheat-sheet row — the `lstsq` / `lu` precedent.
- Out of scope: QZ / generalized Schur (`qz`, `ordqz`, `?GGES`), `rsf2csf`,
  `hessenberg`, the expert `?GEESX`, banded forms, a solve from an `ldl`
  result (SciPy has none; `solve_symmetric` covers the use case), and
  callable eigenvalue predicates.

➡️ Yes. Say so if you want any of the excluded items in this campaign; the
two entries themselves are what the prompt names.

---

❓ **Q2 - `schur` output forms: real form by default, a marker for the
complex form**: `Out` is fixed per argument type, so SciPy's `output` option
becomes type-level.

- `schur(a)` — bare, with the four input kinds — is SciPy's default. For a
  real `a` it gives the **real Schur form**: `T` real and upper
  quasi-triangular (standardized 2x2 blocks), `Z` real orthogonal. For a
  complex `a` it gives the complex Schur form (`T` upper triangular, `Z`
  unitary), since SciPy ignores `output` there.
- `schur((a, ComplexSchur))` gives the **complex Schur form of a real `a`**,
  with `T` and `Z` of `Complex<T>`: SciPy's `output='complex'`, computed by
  the complex `?GEES` on a complex copy — the path SciPy takes, with its own
  values. On complex input the marker is accepted and changes nothing.
- No `RealSchur` marker and no `&str` output form: a runtime value cannot
  select a dtype.

Rejected: an always-complex result (the `eig` rule) — it loses SciPy's
default real form and pays the complex iteration for real input.

➡️ Yes.

---

❓ **Q3 - `sort`: the four SciPy presets, through `?GEES` callbacks; no
callable predicate**: SciPy's `sort` moves the selected eigenvalues to the
top-left of `T` and adds `sdim` as a third output.

- `#[non_exhaustive] enum SchurSort { Lhp, Rhp, Iuc, Ouc }` with
  `TryFrom<&str>` (`"lhp"` …, the `EigSide` style), used as a tuple element:
  `schur((a, SchurSort::Lhp))`, `schur((a, "lhp"))`. Semantics are SciPy's:
  left-half / right-half plane (`re < 0` / `re >= 0`), inside / outside the
  unit circle (`abs <= 1` / `abs > 1`).
- Driver: `?GEES` with `SORT = 'S'` and one preset callback per variant —
  the path SciPy takes, so the values are SciPy's. The four callbacks are
  `extern "C" fn` items in the thunk files; the driver trait carries the
  preset as an enum, never a function pointer, and no user closure crosses
  the FFI (that would need a thread-local trampoline). Fact (§4): the
  callback ABI reproduced SciPy's `sdim` on all four local libraries.
  BLIS / KML would be compile-checked only.
- Callable predicates stay out: not expressible in the tuple-argument style.

Alternative: `?GEES` unsorted + `?TRSEN` with a boolean selection array — no
callback ABI, but a second routine (trait, two thunk trees, driver tests)
for the same arithmetic.

Either way the skill has no rule for callbacks (§5): a gap notice (Q12).

➡️ Yes, the presets through callbacks. The alternative is my fallback if you
do not want function pointers in the driver layer.

---

❓ **Q4 - `schur` result contents: SciPy's outputs only**: `T` and `Z`, plus
`sdim` exactly when `sort` is given (Q3).

- No eigenvalues in the result: SciPy returns none; they sit on the diagonal
  of `T` and `eigvals` computes them.
- No "`T` only" form (`?GEES` with `jobvs = 'N'`; SciPy has none). The driver
  builder keeps the `jobvs` knob, as `GEEV` keeps `left` / `right`.

The result type and the overload tables — how `sdim` sits in one struct for
every form — are round 2, once Q2 and Q3 stand.

➡️ Yes.

---

❓ **Q5 - `schur` entry contract**: the carried-over contract, with the
routine's own error codes.

- Stacked n-dim input, square slices; outputs keep the batch shape.
- Input consumed as scratch: an in-order owned / `TensorMut` input is
  destroyed by `?GEES`; every other input is only read.
- Zero size: `N == 0` makes no driver call (`T`, `Z` empty, `sdim = 0`); an
  empty batch gives empty outputs. SciPy's Python `int 0` for an unbatched
  empty `sdim` is a quirk and is not copied.
- Errors: `ndim < 2` or non-square → `InvalidLayout`; `info < 0` → the
  internal-bug message; `-1010` / `-1011` → `MemoryError`; `info > 0` →
  `InvalidValue` with the routine's message — `N+1` "eigenvalues could not
  be separated for reordering", `N+2` "leading eigenvalues no longer satisfy
  the sort condition", otherwise "the QR algorithm failed to compute all
  eigenvalues". One failing slice fails the call.
- No NaN pre-check and no `overwrite_*` / `check_finite` / `lwork` flags.

➡️ Yes.

---

❓ **Q6 - `ldl` option encoding: `FlagUpLo` and a plain `bool`**: SciPy's
`lower` and `hermitian` do not change `Out`, so they are tuple elements —
the `solve_symmetric` `(a, b, hermi, uplo)` shape.

| form | meaning |
|--|--|
| `ldl(a)` | lower, Hermitian (SciPy's defaults) |
| `ldl((a, Lower))` / `ldl((a, Upper))` | the triangle of `a` that is read and the outer factor |
| `ldl((a, hermitian))` | plain `bool`; `false` means complex **symmetric** (`A = L D Lᵀ`, `?SYTRF`); no effect on real input |
| `ldl((a, hermitian, Lower))` | both |

Each with the four input kinds.

- `FlagUpLo`, not a `lower: bool`: it is the rstsr triangle selector
  (`cholesky((a, Lower))`, `eigh`, `solve_symmetric`) and reads at the call
  site.
- Default `Lower` under **both** device orders (SciPy parity). This differs
  from `cholesky` / `solve_symmetric`, whose default follows the device
  order (`RowMajor => Lower`, `ColMajor => Upper` in the `POTRF` / `SYSV`
  builders): there the flag only picks which copy of a symmetric triangle is
  read, while for `ldl` it selects the result (`L` or `U`).
  Alternative: follow the sibling entries and let the default follow the
  device order.

➡️ Yes, with the SciPy default.

---

❓ **Q7 - `ldl` result: SciPy's three outputs**:
`pub struct LdlResult<LU, D, Perm> { pub lu, pub d, pub perm }` with
type-preserving `(LU, D, Perm)` conversions both ways.

- `lu` `(…, N, N)`: the possibly permuted unit lower (or upper) triangular
  outer factor — unit diagonal, and the cross-diagonal entry of a 2x2 block
  zero.
- `d` `(…, N, N)`: the dense block-diagonal matrix with 1x1 and 2x2 blocks
  (Hermitian, or symmetric for `hermitian = false`), input dtype. No
  compact form.
- `perm` `(…, N)`, dtype `usize` (0-based): `lu[perm, :]` is triangular and
  `A = lu @ d @ luᴴ` (or `luᵀ` for `hermitian = false`).
- Static dims typed by `a` for all four input kinds (the `lu` rule):
  `LdlResult<Tensor<T, B, D>, Tensor<T, B, D>, Tensor<usize, B,
  D::SmallerOne>>`.

➡️ Yes.

---

❓ **Q8 - `ldl` driver tier: `SYTRF` / `HETRF` in the `SYSV` shape**:

- `SYTRFDriverAPI<T, const HERMI: bool>` — the `SYSVDriverAPI` twin: real
  and complex-symmetric map to `?sytrf`, Hermitian to `?hetrf`. Both `HERMI`
  values join `LapackDriverAPI<T>`.
- Builder `SYTRF_<'a, B, T, const HERMI: bool> { a, uplo }` → the compact
  factor (`TensorMutable2`) and `ipiv: Tensor<blas_int, Ix1>`. `ipiv` keeps
  **LAPACK's raw encoding** (signed, 1-based): the `SYSV` convention; the
  0-based shift of `GETRF` does not fit a signed code. Aliases `SSYTRF` …
  `ZHETRF`.
- `info > 0` is a valid result: `internal_run` returns the raw `info` as a
  third element (the `GEEV` shape) and `run` maps it to an error; the entry
  calls `internal_run`.
- Thunks `driver_impl/{lapack,lapacke}/solve/sytrf.rs`: both routines in one
  file through the `HERMI` column; RowMajor full-matrix bridge (house
  policy, not LAPACKE's triangle-only `?sy_trans` / `?he_trans`) with
  write-back for `info >= 0` (the LU exception); plain `lwork` query, no
  `rwork`.
- No `?SYCONV` / `?HECONV`: SciPy's three helpers are ported into
  `ref_impl_blas.rs` (`checonv` / `zheconv` are not bound anyway).
- Gap notice: no §3a rows for `sytrf` / `hetrf`.

➡️ Yes.

---

❓ **Q9 - `ldl` entry contract**:

- `info > 0` is a result, not an error (SciPy raises only for `info < 0`):
  a slice with an exactly-zero pivot returns its factors with a visibly
  singular `d`.
- Only the `uplo` triangle of `a` is read; the other one is never referenced.
- Hermitian with a complex diagonal: the imaginary parts are ignored. SciPy
  warns; rstsr has no warning facility, so this is stated in the rustdoc
  and nothing is emitted.
- Input consumed as scratch: an in-order owned / `TensorMut` input is
  destroyed; an off-order mutable input is only read (the `lu` rule — the
  outputs are fresh, nothing is written back).
- Zero size: `N == 0` makes no driver call (`lu`, `d`, `perm` empty); an
  empty batch likewise.
- Errors: `ndim < 2` or non-square → `InvalidLayout`; `info < 0` → the
  internal-bug message; `-1010` / `-1011` → `MemoryError`.

➡️ Yes.

---

❓ **Q10 - `ldl` tests**: direct fingerprints (§4: permutation identical,
`lu` / `d` within `5e-10` on four libraries).

- Linalg `linalg_func/func_f64/ldl.rs`: fingerprints of `lu`, `d`, `perm`
  for `a + aᵀ` (1024) with `Lower` and with `Upper` — two large cases.
- `linalg_func/func_c64/ldl.rs`: Hermitian `a + aᴴ` with `Lower` and
  `Upper`, symmetric `a + aᵀ` with `hermitian = false` — three large cases.
  Validator sections `# ### ldl` in both scripts.
- Self-validation at small sizes: `lu @ d @ luᴴ ≈ A` (and `luᵀ` for the
  symmetric form), `lu[perm]` triangular with unit diagonal, `d` block
  diagonal and Hermitian / symmetric as requested, 2x2 blocks really
  exercised, batch parity against per-slice 2-D calls, both device orders,
  layouts, consumed inputs, zero-size, a singular `d`, garbage in the
  unreferenced triangle changing nothing, the overload matrix, `ndim < 2`,
  and the SciPy docstring example.
- Driver `driver_impl/f64/sytrf.rs`: layout matrix (six layouts × two device
  orders × small shapes), `ipiv` parity against the f-contig run, in-place
  identity and padding integrity, `info > 0` returned, zero-size. The
  Hermitian / symmetric split is covered through the c64 linalg suite (there
  is no `driver_impl/c64`).

➡️ Yes.

---

❓ **Q11 - Delivery: one branch stacked on the LU branch**: both entries edit
the same shared files as the unmerged LU work.

- One branch `261126/blas-schur-ldl` **stacked on `261126/blas-lu`**
  (`287e78e`), rebased onto `main` once the LU PR merges (adjacent-line
  insertions). Alternative: branch off `main` — independent of LU's fate,
  but a textual conflict in every shared file.
- Separate commits per entry (driver, types / traits / composition, entry and
  device wiring, tests and validators, docs), each building on its own.
  Implementation order: `ldl` first (self-contained, no callback question),
  then `schur`.
- One PR for both, or two on your instruction. No auto-commit: I commit only
  on your word, as in the LU session. No FFI change.

➡️ Yes.

---

❓ **Q12 - Skill gaps: recorded here, the skill left untouched**: three
situations the `lapacke-translation` recipe does not cover (§5): the missing
workspace rows, the callback rule (if Q3 stands), and the §6 "no Schur/QZ
family" wording. Proposal: gap notices in `DECISIONS.md`, with the proposed
rows spelled out ready to paste — the QR precedent ("prefer not edit unless
contradiction occurs"). The LU session's uncommitted skill edit stays yours
to commit or drop.

➡️ Yes. Say "edit the skill" and I add the rows in rstsr-agents instead.

---

## Carried to round 2 (they wait on Q2 / Q3)

- The `schur` result type and overload tables: one struct for every form
  with `sdim` as an `Option` field (the `LuResult` rule), the dtype of
  `sdim` for stacks, the positional order of `SchurSort` and `ComplexSchur`.
- The `GEES` driver-tier shape: trait signature, output slots, where the
  preset callbacks live, the workspace rows.
- `schur` tests: which portable quantities are fingerprinted, and what the
  identities in Rust check.
- Docs, then `DECISIONS.md` and `PLAN.md`.

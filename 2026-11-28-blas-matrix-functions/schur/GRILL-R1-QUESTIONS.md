# Grill R1 — `schur` (unsorted) on the BLAS devices

rstsr `261128/blas-base-trait-bounds` @ `2428d3f` (`origin/main` `6f99053` +
the unmerged bounds refactor), rstsr-ffi `main` @ `83efe50`; clean trees; the
campaign branch is not created yet; **no rstsr file edited**. Facts verified
2026-11-28 (Asia/Shanghai) against the SciPy 1.18.1 source, the LAPACKE /
LAPACK sources, the rstsr / rstsr-ffi trees at `2428d3f` / `83efe50`, and
ctypes probes into the four local LAPACK libraries. Recommended answers are
marked ➡️; "yes" accepts the recommendation. The init record is
`GRILL-INIT-PROMPT.md` in this folder.

---

## Factual baseline (agent-authored)

### 0. What the prompt settles, and what this round does not re-ask

- Name `schur`; BLAS devices only (no faer entry); SciPy semantics with the
  default `output` (real form for real input, complex form for complex input)
  and no `sort`; returns `T`, `Z` only. No `output` option, `sort`, `sdim`,
  callable predicate or `ComplexSchur` marker. The 2026-11-26 questions on
  those (backup file, Q2–Q4) are closed by the narrowing, not answered.
- The process is the ldl / lu / qr line; one campaign branch for the 3–4
  tasks, `schur` first.
- What remains to decide: the branch base, the entry contract, the result
  type, the driver-tier shape, the test design (the factors do not
  fingerprint across builds), docs, commit / PR shape, and the skill gaps the
  `lapacke-translation` gap-notice rule obliges me to report.

### 1. Repository state

- `origin/main` = `6f99053` (#175); the working checkout is
  `261128/blas-base-trait-bounds` @ `2428d3f` = `origin/main` + one commit
  (the linalg-tier device bounds absorbed into `BlasDriverBaseAPI<T>`;
  pushed to `ajz34`, unmerged). At `2428d3f` an entry bounds itself with
  `DeviceBLAS: LapackDriverAPI<T>` alone (`blas_impl/qr.rs`), a builder with
  `BlasDriverBaseAPI<T> + XxxDriverAPI<T>` (`lapack_eig/geev.rs`).
- Local `main` is stale (`2a19a51`, #174).
- No `schur` / `gees` / `rsf2csf` anywhere in rstsr (driver, builder, entry,
  tests, docs); faer has no public Schur decomposition either. The only
  "schur" strings in rstsr-ffi are `ilschur` argument names of `trsen`.
- No FFI change: `[sdcz]gees_` is bound in all six crates with
  `select: Option<extern "C" fn(...) -> lapack_int>` (nullable by `None`)
  and `bwork: *mut lapack_int`; `LAPACKE_[sdcz]gees` in lapack / mkl / aocl /
  openblas `lapacke` modules. Exported by system OpenBLAS 0.3.32, MKL 2026.1
  and AOCL 5.3.0 `libflame` (BLIS carries no LAPACK symbols — check-only, as
  today).

### 2. Reference semantics (SciPy 1.18.1, source read and probed)

`scipy.linalg.schur(a, output='real', sort=None)` → `T, Z`, batched
(`@_apply_over_batch(('a', 2))`), `A = Z T Zᴴ`.

| aspect | behaviour |
|--|--|
| real `a` | `?GEES` real: `T` real, upper **quasi**-triangular (standardized 2x2 blocks `[a b; c a]`, `b·c < 0`, for complex-conjugate pairs), `Z` real orthogonal; `A = Z T Zᵀ` |
| complex `a` | `?GEES` complex: `T` upper triangular, `Z` unitary; `output` ignored |
| `(0, 0)` | two empty arrays, no LAPACK call |
| errors | `ValueError: expected square matrix` for non-square / 1-D; `LinAlgError` for `info > 0` (with no `sort`: only "QR algorithm failed to compute all the eigenvalues", `1 <= info <= N`); `ValueError` for `info < 0` |
| other | integer input → float64; `lwork` deprecated and unused; `check_finite`; eigenvalues are **not** returned |

### 3. LAPACK / LAPACKE facts

- `?GEES(JOBVS, SORT, SELECT, N, A, LDA, SDIM, WR, WI, VS, LDVS, WORK, LWORK, BWORK, INFO)`;
  the complex form has `W` and an extra `RWORK(max(1, N))`. `A` is
  overwritten by `T`, `VS` holds `Z`. `SELECT` is not referenced when
  `SORT = 'N'`; `BWORK` is used only with `SORT = 'S'`.
- **NULL `select` with `SORT = 'N'` probed on all four local libraries**
  (system OpenBLAS 0.3.32, conda OpenBLAS 0.3.34, MKL 2026.1, AOCL 5.3.0;
  one library per process): `info = 0` for `n ∈ {0, 1, 2, 3, 7, 64}`, and
  **bitwise identical** to a dummy callback — the callback is never
  invoked. `n = 0` needs `lda = ldvs = 1` (Fortran `-6` / `-11` otherwise).
- LAPACKE `?gees_work` RowMajor (source read): `lda_t = ldvs_t = MAX(1, n)`;
  `lda < n` → LAPACKE `-7` (Fortran `-6`); `ldvs < n` → LAPACKE `-12`
  (Fortran `-11`; complex Fortran `-10`); the query runs with the real
  col-major lds; `a` is bridged in, **both `a` and `vs`** are bridged back
  (unconditionally in LAPACKE); `vs_t` is allocated only for `jobvs = 'V'`.
  The high-level `?gees` allocates `rwork = MAX(1, n)` (complex) **before**
  the query, `bwork` only when sorted, and NaN-checks `a` (LAPACKE `-6`).
- Optimal `lwork` differs by library (MKL `3n` at small `n`, OpenBLAS
  `34n`): the query is mandatory, never a formula.

### 4. Portability across LAPACK builds — what shapes the tests

ctypes against SciPy 1.18.1 (scipy-openblas 0.3.34), today and on 2026-11-26:

| quantity | agreement with SciPy |
|--|--|
| real `T`, `Z`, random `n <= 7` | `<= 8.9e-15` on all four libraries |
| real `T`, `Z`, random `n = 64 … 1024` | **differs**: eigenvalue order (from `n ≈ 256`), 2x2 block orientation (from `n = 32`) |
| complex `T`, `Z`, random `n >= 3` | **differs** (`3.7e-1` at `n = 3` on OpenBLAS, `1.7` on MKL): eigenvalue order |
| SciPy docstring 3x3 example (real) | exact on OpenBLAS, `2e-16` on MKL / AOCL: `fp(T) = 5.344552916503`, `fp(Z) = -0.119518079348` |
| spectrum (sorted), `n = 1024` | `<= 8e-12` real and complex |
| `A = Z T Zᴴ`, `Zᴴ Z = I` | `1e-14` on every library |

Consequence: the house rule "one large fingerprinted case per dtype" can
hold for the **spectrum** only; the factors `T`, `Z` are fingerprinted only
for the real 3x3 example and self-validated at large sizes. Direct
precedent: `eig`'s 1024 complex eigenvectors are not reproducible either —
`test_eig` / `test_zgeev` pin the spectrum and column norms, relations at
`70` / `129`.

### 5. Precedents read (rstsr @ `2428d3f`)

- **Layers and files** of the QR / eig / LU / ldl commits: builders in
  `rstsr-blas-traits/src/<lapack_family>/<routine>.rs` (+ `mod.rs`, the
  driver trait added to the `LapackDriverAPI` bundle in `trait_def.rs`);
  thunks `driver_impl/lapack/<family>/<routine>.rs` (the LAPACKE translation:
  `xxx_work` two-tier thunk with the RowMajor bridge + the trait impl doing
  the query, hardened read-back, allocation, assembly) and
  `driver_impl/lapacke/<family>/<routine>.rs` (**passthrough**: a thin call to
  the high-level `LAPACKE_xxx` with `order as _`, no bridge, no query;
  OpenBLAS and MKL only); both trees symlinked per family into the five
  device crates. Entries `rstsr-linalg-traits/src/blas_impl/<fn>.rs`
  (symlinked into `linalg_auto_impl/` ×5 + a `mod.rs` line each),
  composition `ref_impl_*_simple_f` in `ref_impl_blas.rs`, rows
  `[XxxAPI] [xxx] [xxx_f]` in the three `duplicate_item` tables, prelude
  blocks `rstsr_traits` / `rstsr_funcs` / `rstsr_structs`.
- **Entry anatomy** (`blas_impl/qr.rs`): `StackLayout` → one
  `overwritable_convert_with_order` for the stack → fresh output stacks →
  per-slice `ref_impl_qr_simple_f` → `assign_f`; the per-slice call is
  wrapped in `device.with_blas_num_threads(nthreads, …)` inside the
  `ref_impl_*` (every entry does). `type Out = QrResult<Tensor<T,
  DeviceBLAS, D>, Tensor<T, DeviceBLAS, D>>` for the four input kinds.
  Module doc: one-sentence title, then named paragraphs (Matrix slices, The
  inputs are consumed as scratch, Overloads, See also). `ndim < 2` →
  `InvalidLayout`.
- **Result structs**: every multi-output entry is a named struct with tuple
  `From` / `Into` (`QrResult<Q, R>`, `EigResult<W, VL, VR>`, `LuResult`,
  `LuFactorResult`, `LdlResult`, `ChoFactorResult`).
- **Builder anatomy** (`lapack_eig/geev.rs`): `GEEVDriverAPI<T>` (`order,
  jobvl, jobvr, n, a, lda, w: *mut Complex<T::Real>, vl, ldvl, vr, ldvr ->
  blas_int`; the real thunk assembles `w` from `WR` / `WI` through
  `util_eig::pack_eigenvalues`); `GEEV_<'a, B, T> { a: TensorReference<Ix2>,
  left, right }`, `internal_run` = `run` → `(w, Option<vl>, Option<vr>)`;
  `get_output_order` → `overwritable_convert_with_order` → square check →
  zero-size synthesis → `testify_ld` → driver → `map_lapack_info(info,
  "Lapack GEEV")` (`info > 0` → `InvalidValue` "Lapack GEEV (info = i)",
  generic). Aliases `GEEV` / `SGEEV` / `DGEEV` / `CGEEV` / `ZGEEV`.
- **Driver-tier write-back** (ldl README gotcha): the builder converts
  through `clone_to_mut()`, so a mutable input is written through for
  **every** layout at the driver tier; the entry adds no second one, so its
  off-order mutable input stays untouched.
- **Tests**: `blas_tests_impl/driver_impl/f64/<routine>.rs` (one file per
  routine, real **and** complex cases inside — `test_dgeev` …
  `test_zgeev_relations`; symlink ×5; driver fingerprints from
  `driver_validation_f64.py`), `linalg_func/func_{f64,c64}/<fn>.rs` (symlink
  ×5 each; `test_<fn>`, `_relations`, `_batch`, `_layouts`, `_inplace`,
  `_overloads`, `_zero_size`, `_errors`; validator sections `# ### <fn>` in
  `func_validation_{f64,c64}.py`), `tests/zero_size/lapack.rs` on OpenBLAS.
  The only dedicated-file exception is KML's `gesvd.rs`.
- **Docs of a BLAS-only entry** (LU / ldl precedent): a "DeviceFaer backend
  notes" bullet in `rstsr/src/docs/cheatsheet_linalg.md`, a bullet in
  `array_api_standard_extension.md`, no cheat-sheet test / parity row (that
  suite is faer-backed), no new page; umbrella `rstsr` crate untouched
  (`rt::linalg` globs the prelude).

---

## Round 1 — the frontier

❓ **Q1 - Branch: `261128/blas-matrix-functions`, stacked on the bounds
refactor**: the campaign branch is created from `261128/blas-base-trait-bounds`
@ `2428d3f` (the working checkout, pushed to `ajz34`, one commit over
`origin/main`), not from `origin/main` `6f99053`.

- Why: at `2428d3f` the new builder and entry are written with the short
  bounds (`BlasDriverBaseAPI<T> + GEESDriverAPI<T>`, `LapackDriverAPI<T>`);
  based on `origin/main` they would carry the long chains the refactor
  deletes, and the refactor PR would then collide with them.
- Cost: stacked on an unmerged branch — rebased onto `main` once the
  refactor merges (the LU → ldl precedent; adjacent-line insertions only).
- Local `main` is left alone (stale by one commit; not used as a base).

➡️ Yes. Alternative: base on `origin/main` and rewrite the new code's bounds
when the refactor merges.

---

❓ **Q2 - What `schur(a)` computes and returns**: SciPy's default, dtype
preserving, on every square matrix slice of an n-dim stack.

- `schur(a)` for the four input kinds (owned `Tensor`, `&Tensor`,
  `TensorView`, `TensorMut`), no tuple forms (there is no option).
- Per slice `(..., N, N)`: real input → the **real Schur form**, `T`
  upper quasi-triangular with standardized 2x2 blocks, `Z` orthogonal,
  `A = Z T Zᵀ`; complex input → the **complex Schur form**, `T` upper
  triangular, `Z` unitary, `A = Z T Zᴴ`. Both outputs keep the batch shape
  and the dtype of `a`.
- No eigenvalues in the result (SciPy returns none; they are on the diagonal
  of `T`, and the builder keeps them — Q5). No `output`, `sort`, `sdim`,
  `overwrite_*`, `check_finite`, `lwork` flags. No NaN pre-check.
- Dtypes: the four `BlasFloat` (f32 / f64 / c32 / c64), as every entry;
  integer input is not accepted (SciPy's int → float64 cast is not copied).

➡️ Yes.

---

❓ **Q3 - Result type and table rows**: the `QrResult` rule.

- `pub struct SchurResult<T, Z> { pub t: T, pub z: Z }` with
  `From<(T, Z)>` and `Into<(T, Z)>`, in `traits_def.rs` (`#region schur`,
  after the qr region); rustdoc title "Schur decomposition result".
- `SchurAPI`, `schur`, `schur_f` rows in the three `duplicate_item` tables
  (after `QrAPI`); the trait in `rstsr_traits`, the functions in
  `rstsr_funcs`, the struct in `rstsr_structs` — the `LdlResult` placement.
- Every BLAS form returns `SchurResult<Tensor<T, DeviceBLAS, D>, Tensor<T,
  DeviceBLAS, D>>`: static dims typed by `a` for all four input kinds.
- `rt::linalg` globs the prelude, so the `rstsr` facade needs no edit.

Rejected: a plain tuple `(Tensor, Tensor)` — no multi-output entry returns
one.

➡️ Yes.

---

❓ **Q4 - Entry contract**: the carried-over contract, with the routine's own
codes.

- Composition `ref_impl_schur_simple_f` in `ref_impl_blas.rs` (one 2-D
  call through the builder, under `with_blas_num_threads`), entry
  `blas_impl/schur.rs` in the `qr.rs` shape: `StackLayout` (matrix axes last
  under `RowMajor`, first under `ColMajor`), one
  `overwritable_convert_with_order` for the stack, fresh `t` / `z` stacks in
  the device order, per-slice `assign_f`.
- Input consumed as scratch: an in-order owned / `TensorMut` input is
  destroyed by `?GEES`; an immutable or off-order input is only read (the
  `lu` rule — the outputs are fresh, nothing is written back).
- Zero size: `N == 0` makes no driver call (`T`, `Z` empty `(..., 0, 0)`);
  an empty batch gives empty outputs.
- Errors: `ndim < 2` or a non-square slice → `InvalidLayout`; `info < 0` →
  `map_lapack_info`'s internal-bug message; `-1010` / `-1011` →
  `MemoryError`; `info > 0` → `InvalidValue` "Lapack GEES (info = i)" —
  the generic GEEV message, no routine-specific text. One failing slice
  fails the call.
- Rejected for now: a zero-copy path (decompose directly inside the `t`
  output slice instead of `assign_f` from the consumed buffer) — deviates
  from the `qr` composition for one `n²` copy per slice.

➡️ Yes.

---

❓ **Q5 - Driver tier: `GEES` in the `GEEV` shape**:

- `pub trait GEESDriverAPI<T>` in `src/lapack_eig/gees.rs` (next to
  `geev.rs`): `unsafe fn driver_gees(order: FlagOrder, jobvs: char, n:
  usize, a: *mut T, lda: usize, w: *mut Complex<T::Real>, vs: *mut T, ldvs:
  usize) -> blas_int`. `a` is destroyed (holds `T`); `w` is the complex
  spectrum slot for either dtype (a real thunk assembles it from `WR` /
  `WI` with `pack_eigenvalues`, the GEEV rule); `vs` is not referenced when
  `jobvs = 'N'`. The routine's fixed parts (`SORT = 'N'`, `SELECT = NULL`,
  `SDIM`, `BWORK`) are **not** parameters of the trait — constants inside
  the thunk, which keeps the Fortran argument order for the arguments it
  has.
- Builder `GEES_<'a, B, T> { a: TensorReference<'a, T, B, Ix2>, vectors:
  bool }` (`vectors` defaults to `true`; the GEEV `left` / `right` knob),
  aliases `GEES` / `SGEES` / `DGEES` / `CGEES` / `ZGEES`; `run()` (and
  `internal_run()`, identical — there is no "valid `info > 0`" case) →
  `(TensorMutable2<'a, T, B>` (the consumed buffer holding `T`),
  `ComplexEigvals<B, T>`, `Option<Tensor<T, B, Ix2>>` (`Z`; `None` for
  `vectors = false`)`)`; `get_output_order` → `overwritable_convert_with_order`
  → square check → zero-size synthesis (`w` empty, `vs` `(0, 0)`, driver not
  called) → `testify_ld` → driver → `map_lapack_info(info, "Lapack GEES")`.
  The eigenvalues stay in the builder result: the Schur-family matrix
  functions (`sqrtm`'s negative-real-eigenvalue test) and the tests read
  them; the entry discards them.
- Thunk `driver_impl/lapack/eig/gees.rs` (symlinked into the five crates):
  the LAPACKE-translation shape — `dgees_work` / `zgees_work` (`ColMajor` →
  direct FFI; `RowMajor` → `lda < n` → Fortran `-6`, `ldvs < n` → Fortran
  `-11` (real) / `-10` (complex), the `lwork = -1` query with the real lds
  `MAX(1, n)`, temps `a_t` and — only for `jobvs = 'V'` — `vs_t`, full-matrix
  `orderchange_out_r2c_ix2_cpu_serial` in, back-transposes of `a` and `vs`
  only for `info == 0`, `-1010` / `-1011` on failure) + the trait impl
  (query, `lwork_from_query`, workspace allocation, separate compute call,
  `pack_eigenvalues` in the real block; the complex block allocates
  `rwork = MAX(1, n)` **before** the query; returns each thunk value). Two
  `duplicate_item` blocks (real / complex). `select = None`, `bwork` null.
- Passthrough `driver_impl/lapacke/eig/gees.rs` (OpenBLAS and MKL): a thin
  call to the high-level `LAPACKE_dgees` / `LAPACKE_zgees` with `order as _`
  and `select = None`, the real block still assembling `w` from `wr` /
  `wi` — the `lapacke/eig/geev.rs` shape (28–100 lines).
- Registered: `+ GEESDriverAPI<T>` in the `LapackDriverAPI` bundle
  (`trait_def.rs`, under `// lapack_eig`); `pub mod gees;` in
  `lapack_eig/mod.rs` and in `driver_impl/{lapack,lapacke}/eig/mod.rs`.
  `lib.rs` / `prelude.rs` already glob `lapack_eig::*`.

➡️ Yes. Say "no `vectors` knob" to drop the `jobvs = 'N'` path (always
`'V'`, no `Option` in the builder result).

---

❓ **Q6 - Tests: fingerprints where they port, self-validation where they do
not** (the §4 consequence — the `eig` precedent, not a new deviation):

- Driver `blas_tests_impl/driver_impl/f64/gees.rs` (new; symlink ×5;
  `dgees` and `zgees` cases in the file, the `geev.rs` precedent;
  validator section `# ### gees` in `driver_validation_f64.py`): layout
  matrix (f-contig, f-padded, c-contig, c-padded, non-contiguous,
  transposed) × two device orders × `n ∈ {1, 2, 3, 5, 6}`: parity of `T`,
  `Z`, `w` against the f-contig run; `Z T Zᵀ = A`, `Zᵀ Z = I`, `det(A)` =
  `∏ wᵢ` (permutation-free), `T` quasi-triangular with standardized 2x2
  blocks (real), triangular (complex); in place exactly when the layout is
  in order, input untouched otherwise, padding integrity; `vectors = false`
  gives no `Z` and the same `T`, `w`; zero-size; non-square rejected; one
  1024 case per dtype with the **spectrum fingerprint** and the relations.
  `gees_empty` in the OpenBLAS `tests/zero_size/lapack.rs` harness. No
  `info > 0` case (QR non-convergence is not reachable from test input).
- Linalg `linalg_func/func_f64/schur.rs` and `func_c64/schur.rs` (symlink
  ×5 each), validator sections `# ### schur` in both scripts:
  - **f64 fingerprints**: the SciPy docstring 3x3 example (`fp(T) =
    5.344552916503`, `fp(Z) = -0.119518079348`, at `1e-8`); the 1024
    manifest case `a-f64`: **spectrum fingerprint only** — the sorted
    eigenvalues read from `T` (1x1 and 2x2 blocks), SciPy-referenced,
    portable (`<= 8e-12` measured on four libraries).
  - **c64 fingerprints**: the 1024 manifest case `a-c64`: spectrum
    fingerprint only (`fp(abs ·)`, the c64 convention); no `T` / `Z`
    fingerprint (complex factors differ at `n = 3` already).
  - **Self-validation at 1024 for both dtypes**: `Z T Zᴴ ≈ A`, `Zᴴ Z ≈ I`,
    `T` quasi-triangular / triangular, 2x2 blocks really exercised.
  - **Small sizes**: batch parity against per-slice 2-D calls, both device
    orders, layouts, consumed inputs, zero-size (`(0, 0)`, empty batch),
    `ndim < 2`, non-square, the four input kinds, the docstring example
    reconstructed from `T`, `Z`.
- Verification matrix: OpenBLAS `lapack` (system 0.3.32) and `lapacke`
  (conda 0.3.34), MKL 2026.1 and AOCL 5.3.0 (the schur subsets), BLIS / KML
  `cargo check --all-targets`, ilp64 `cargo check`, clippy `-D warnings`,
  `cargo fmt --check`, `cargo doc`, the cheat-sheet test.

➡️ Yes. Say so if you want a `T` / `Z` fingerprint on the 1024 case pinned to
system OpenBLAS only (it would fail on every other library).

---

❓ **Q7 - Docs**: the LU / ldl set, no new page.

- Rustdoc on `SchurResult` (one-sentence title; the real vs complex form
  stated); the module doc on `blas_impl/schur.rs` in the eig / lu wording
  (one-sentence title; Matrix slices, consumed-as-scratch, Overloads, See
  also).
- One "DeviceFaer backend notes" bullet in `cheatsheet_linalg.md` (no table
  row and no cheat-sheet test / parity row: that suite is faer-backed and
  faer has no `schur` — the LU / ldl precedent); a bullet in
  `array_api_standard_extension.md`.

➡️ Yes.

---

❓ **Q8 - Commit and PR shape on the campaign branch**: the ldl rule, per
task.

- For `schur`, five commits in the D24 order (driver → types / traits /
  composition → entry and device wiring → tests and validators → docs),
  each building and passing on its own; the later tasks (expm family,
  Schur family, `funm`) follow as their own series on top.
- No commit in rstsr without your word; no push to `origin`; PR only on
  instruction.
- PR shape: one PR per task, `schur` first (branch off the campaign head
  when `schur` is done), rather than one campaign PR at the end — each is
  independently useful and reviewable. Alternative: a single PR for the
  whole branch.

➡️ Yes. The PR shape can stay open until `schur` is done.

---

❓ **Q9 - Skill gaps: recorded here, the skill left untouched**: the
`lapacke-translation` gap-notice rule — four places the recipe does not
cover `gees`:

1. §3a has no workspace row. Proposed row: *`gees` — workspace `work` of
   the routine's dtype; `lwork = -1` query, optimum from `work[0]`,
   `MAX(1, ·)` clamp; complex: `rwork` formula `MAX(1, n)` **before** the
   query; `bwork` only with `SORT = 'S'` (never in the unsorted entry).*
2. §1 has no rule for callback arguments. Proposed wording: *a `SELECT`-
   style callback of a routine run unsorted is passed as `None` (LAPACKE
   passes the user's pointer through; `SORT = 'N'` never invokes it —
   probed bitwise-identical on OpenBLAS, MKL and AOCL).*
3. §6 reads "eig means GEEV/GGEV only … and no Schur/QZ family" — a blanket
   ban that now contradicts the entry. Proposed wording: *… no `?GEEVX` /
   `?GGEVX` (balancing, condition numbers), no QZ / `?GGES` family, no
   expert `?GEESX`; `schur` is the unsorted `?GEES` entry, the sorted form
   and `rsf2csf` are separate tasks.*
4. §4 says "a SciPy/NumPy fingerprint test runs one large solve (256 or
   1024) per routine and dtype" — for `gees` the factors are not unique
   across builds. Proposed wording: *a routine whose factors are not unique
   across builds (`geev` eigenvectors, `gees` factors) fingerprints the
   portable quantities (the spectrum) and self-validates the rest.*

Proposal: gap notices with these rows ready to paste in `DECISIONS.md` (the
QR / ldl precedent — "prefer not edit unless contradiction occurs"; the §6
wording is such a contradiction).

➡️ Yes. Say "edit the skill" and I add the rows in rstsr-agents instead
(in its own branch, on your word).

---

❓ **Q10 - Recording**: this session lives in `2026-11-28-blas-matrix-functions/schur/`
(`GRILL-INIT-PROMPT.md`, this file, your `GRILL-R1-ANSWERS.md`; `DECISIONS.md`
and `PLAN.md` land in the same subfolder), the task-dir README gets the branch
name and the subfolder layout, and a memory note records the campaign state.

➡️ Yes.

---

## Carried to the plan (not decisions)

- The rustdoc text of `SchurResult` and the module doc of `blas_impl/schur.rs`.
- The validator details (how the spectrum fingerprint is canonicalized and
  read from `T`), the test names and sizes.
- Whether `expm` & co. get their grills in sibling subfolders — asked when
  each opens.

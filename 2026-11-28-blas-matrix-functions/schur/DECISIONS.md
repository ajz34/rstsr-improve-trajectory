# DECISIONS — `schur` (unsorted) on the BLAS devices

Recorded 2026-11-28 (Asia/Shanghai). rstsr branch `261128/blas-matrix-functions`
@ `e1edfc8` (= `main`, #176), rstsr-ffi `main` @ `83efe50`; clean trees.
Grill: two rounds — `GRILL-R1-QUESTIONS.md` (Q1–Q10) and
`GRILL-R2-QUESTIONS.md` (Q11–Q12; the R1 answers are transcribed there).
The owner's closing word, on screen:

> Q11: Okay. This is sound.
> Q12: Yes.
> Okay. write to rstsr-improve-trajectory, no rstsr edit now.

So Q1–Q12 stand as recommended, with the R1 amendments (branch from `main`;
the two Q2 notes; the `sdim` slot; the 1024 fingerprints). Nothing is
implemented; `PLAN.md` is the hand-off.

## Scope

- **D1** One entry on the five BLAS devices (OpenBLAS, MKL, AOCL, BLIS, KML),
  through the shared trees: `rt::linalg::schur`, the SciPy `schur` object
  with its default `output` and no `sort` — the standard Schur decomposition
  `A = Z T Zᴴ` by `?GEES(JOBVS = 'V', SORT = 'N')`, dtype-preserving (real
  form for real input, complex form for complex input). First task of the
  matrix-functions campaign branch `261128/blas-matrix-functions` (the expm
  family, the Schur family and `funm` follow, each with its own grill in a
  sibling subfolder). No faer entry (faer has no public Schur decomposition).
  No FFI change (`[sdcz]gees_` and `LAPACKE_[sdcz]gees` are bound in every
  crate that needs them). No rstsr edit until the owner's word.
- **D2** Out of scope: the complexify-first `output = 'complex'` path and any
  `output` option; `sort` (presets or callable) and a computed `sdim`;
  `rsf2csf`; QZ / `?GGES`; the expert `?GEESX`; `hessenberg`; a "`T` only"
  entry form; eigenvalues in the entry result (the builder keeps them, D12);
  integer input (SciPy's int → float64 cast); `overwrite_*` / `check_finite`
  / `lwork` flags; a NaN pre-check; a zero-copy entry path (D10).

## Semantics (SciPy 1.18.1, source read and probed)

- **D3** `schur(a)` for the four input kinds (owned `Tensor`, `&Tensor`,
  `TensorView`, `TensorMut`); no tuple forms (there is no option). Per
  matrix slice of an n-dim stack — the slices are `(..., N, N)` under a
  row-major device and `(N, N, ...)` under a column-major one (owner note,
  the `StackLayout` rule): real input → the **real Schur form**, `T` upper
  quasi-triangular with standardized 2x2 blocks `[a b; c a]` (`b·c < 0`) for
  complex-conjugate pairs, `Z` real orthogonal, `A = Z T Zᵀ`; complex input
  → the **complex Schur form**, `T` upper triangular, `Z` unitary, `A = Z T
  Zᴴ`. Both outputs keep the batch shape and the dtype of `a` (f32 / f64 /
  c32 / c64).
- **D4** SciPy's `overwrite_a` is expressed by ownership (owner note):
  `overwrite_a = True` ↔ `Tensor` / `TensorMut` input — consumed as scratch
  and destroyed by `?GEES`; `overwrite_a = False` ↔ `&TensorAny` /
  `TensorView` input — factored from a copy and left intact. An off-order
  mutable input is also only read (the `lu` rule: the outputs are fresh,
  nothing is written back). The module doc states the mapping.
- **D5** Zero size: `N == 0` makes no driver call (`T`, `Z` empty
  `(..., 0, 0)`); an empty batch gives empty outputs.
- **D6** Errors: `ndim < 2` or a non-square slice → `InvalidLayout`;
  `info < 0` → the `map_lapack_info` internal-bug message; `-1010` / `-1011`
  → `MemoryError`; `info > 0` (with no `sort`: only "the QR algorithm failed
  to compute all the eigenvalues", `1 <= info <= N`) → `InvalidValue`
  "Lapack GEES (info = i)" — the generic GEEV message, no routine-specific
  text. One failing slice fails the call. No NaN pre-check (the skill §6
  deviation; under the `lapacke` feature LAPACKE's own NaN check may answer
  with a negative `info`, as for GEEV — nothing special is mapped).

## Result type and table rows

- **D7** `pub struct SchurResult<T, Z, S> { pub t: T, pub z: Z, pub sdim: S }`
  in `traits_def.rs` (`#region schur`, after the qr region), the
  `LuResult<P, L, U>` / `EigResult<W, VL, VR>` rule: three generic slots.
  Rustdoc title "Schur decomposition result", stating that `sdim` is `None`
  unless eigenvalues are sorted. Every current form returns
  `SchurResult<Tensor<T, DeviceBLAS, D>, Tensor<T, DeviceBLAS, D>,
  Option<usize>>` with `sdim = None` — static dims typed by `a` for all four
  input kinds. Conversions: `From<(T, Z)> for SchurResult<T, Z, Option<usize>>`
  (sets `sdim = None`); `From<SchurResult<T, Z, S>> for (T, Z)` for any `S`
  (drops `sdim`; the owner's `SchurResult -> (T, Z)`); the generic
  `From<(T, Z, S)>` / `Into<(T, Z, S)>` pair. The generic slot exists for a
  later sorted form on stacks (batch-shaped `sdim`).
- **D8** `SchurAPI`, `schur`, `schur_f` rows in the three `duplicate_item`
  tables of `traits_def.rs` (after `QrAPI`); the trait in `rstsr_traits`, the
  functions in `rstsr_funcs`, the struct in `rstsr_structs` (`prelude.rs`).
  `rt::linalg` globs the prelude, so the `rstsr` facade needs no edit.

## Entry and composition (`rstsr-linalg-traits`)

- **D9** `ref_impl_schur_simple_f(a: TensorReference<T, B, Ix2>) ->
  Result<(Tensor<T, B, Ix2>, Tensor<T, B, Ix2>)>` in `ref_impl_blas.rs`: one
  `GEES` builder call under `device.with_blas_num_threads(nthreads, ..)`.
  `blas_impl_schur_f` and the `SchurAPI` impls in `blas_impl/schur.rs`, the
  `qr.rs` shape: `StackLayout` (matrix axes last under `RowMajor`, first
  under `ColMajor`), one `overwritable_convert_with_order` for the stack,
  fresh `t` / `z` stacks in the device order, per-slice `assign_f`; the
  four-input-kinds `duplicate_item` tables. Module doc: one-sentence title,
  then Matrix slices (D3), The inputs are consumed as scratch (D4), Overloads,
  See also.
- **D10** The composition copies the consumed buffer into the `t` stack (one
  `n²` copy per slice) — the `qr` composition, not a zero-copy path.

## Driver tier (`rstsr-blas-traits`)

- **D11** `pub trait GEESDriverAPI<T>` in `src/lapack_eig/gees.rs` (next to
  `geev.rs`): `unsafe fn driver_gees(order: FlagOrder, jobvs: char, n:
  usize, a: *mut T, lda: usize, w: *mut Complex<T::Real>, vs: *mut T, ldvs:
  usize) -> blas_int`. `a` is destroyed (holds `T`); `w` is the complex
  spectrum slot for either dtype (a real thunk packs it from `WR` / `WI`
  with `pack_eigenvalues`, the GEEV rule); `vs` is not referenced when
  `jobvs = 'N'`. The routine's fixed parts (`SORT = 'N'`, `SELECT = NULL`,
  `SDIM`, `BWORK`) are constants inside the thunk, not parameters; the thunk
  keeps the Fortran argument order for the arguments it has.
- **D12** Builder `GEES_<'a, B, T> { a: TensorReference<'a, T, B, Ix2>,
  vectors: bool }` (`vectors` defaults to `true` — the GEEV `left` / `right`
  knob), aliases `GEES` / `SGEES` / `DGEES` / `CGEES` / `ZGEES`; `run()` =
  `internal_run()` (no "valid `info > 0`" case) →
  `(TensorMutable2<'a, T, B>` (the consumed buffer holding `T`),
  `ComplexEigvals<B, T>`, `Option<Tensor<T, B, Ix2>>` (`Z`; `None` for
  `vectors = false`)`)`. Steps: `get_output_order` →
  `overwritable_convert_with_order` → square check (`InvalidLayout`) →
  zero-size synthesis (`w` empty, `vs` `(0, 0)`, driver not called) →
  `testify_ld` → driver → `map_lapack_info(info, "Lapack GEES")`. The
  eigenvalues stay in the builder result: the Schur-family matrix functions
  (`sqrtm`'s negative-real-eigenvalue test) and the tests read them; the
  entry discards them.
- **D13** Thunk `driver_impl/lapack/eig/gees.rs` (symlinked into the five
  crates), the LAPACKE-translation shape: `dgees_work` / `zgees_work`
  (`ColMajor` → direct FFI with the caller's lds; `RowMajor` → `lda < n` →
  Fortran `-6`, `ldvs < n` → Fortran `-11` (real) / `-10` (complex), the
  `lwork = -1` query with the real lds `MAX(1, n)`, temps `a_t` and — only
  for `jobvs = 'V'` — `vs_t` of `n × n`, full-matrix
  `orderchange_out_r2c_ix2_cpu_serial` in, back-transposes of `a` and `vs`
  only for `info == 0`, `-1010` / `-1011` on allocation or bridge failure) +
  the trait impl (query, `lwork_from_query`, workspace allocation, a
  textually separate compute call, `pack_eigenvalues` in the real block; the
  complex block allocates `rwork = MAX(1, n)` **before** the query; returns
  each thunk value). Two `duplicate_item` blocks (real / complex).
  `select = None` (probed: bitwise identical to a dummy callback on OpenBLAS,
  MKL and AOCL — `SORT = 'N'` never invokes it), `bwork` null.
- **D14** Passthrough `driver_impl/lapacke/eig/gees.rs` (OpenBLAS and MKL
  only): a thin call to the high-level `LAPACKE_dgees` / `LAPACKE_zgees`
  with `order as _` and `select = None`; the real block still allocates
  `wr` / `wi` and assembles `w` — the `lapacke/eig/geev.rs` shape.
- **D15** Registration: `+ GEESDriverAPI<T>` in the `LapackDriverAPI` bundle
  (`src/trait_def.rs`, the `// lapack_eig` group); `pub mod gees;` in
  `src/lapack_eig/mod.rs`, `driver_impl/lapack/eig/mod.rs` and
  `driver_impl/lapacke/eig/mod.rs`. `lib.rs` / `prelude.rs` already glob
  `lapack_eig::*`.
- **D16** Workspace row (the skill gap, D23): `work` of the routine's dtype;
  `lwork = -1` query, optimum from `work[0]`, `MAX(1, ·)` clamp; complex
  `rwork` formula `MAX(1, n)` allocated before the query; `bwork` never.
- **D17** Driver-tier write-back: the builder converts through
  `clone_to_mut()`, so a mutable input is written through for **every**
  layout at the driver tier (the `GETRF` / `SYTRF` shape); the entry adds no
  second one, so its off-order mutable input stays untouched (D4).

## Tests

- **D18** Driver `blas_tests_impl/driver_impl/f64/gees.rs` (new; symlink ×5;
  `dgees` and `zgees` cases in the file, the `geev.rs` precedent; validator
  section `# ### gees` in `driver_validation_f64.py`): layout matrix
  (f-contig, f-padded, c-contig, c-padded, non-contiguous, transposed) × two
  device orders × `n ∈ {1, 2, 3, 5, 6}`: parity of `T`, `Z`, `w` against the
  f-contig run; `Z T Zᵀ = A` (real) / `Z T Zᴴ = A` (complex), `Zᵀ Z = I` /
  `Zᴴ Z = I`, `det(A) = ∏ wᵢ` (permutation-free), `T` quasi-triangular with
  standardized 2x2 blocks (real) / triangular (complex); in place exactly
  when the layout is in order, input untouched otherwise, padding integrity;
  `vectors = false` gives no `Z` and the same `T`, `w`; zero-size synthesis;
  non-square rejected; one 1024 case per dtype with the spectrum
  fingerprints (D19) and the relations. No `info > 0` case (QR
  non-convergence is not reachable from test input). `gees_empty` in the
  OpenBLAS `tests/zero_size/lapack.rs` harness.
  - *Erratum (2026-11-28, after review, owner's word):* "in place exactly
    when the layout is in order, input untouched otherwise" copied the GEEV
    test shape; D17 is the rule — a mutable input is written through for
    **every** layout (off-order from a work buffer) and the result is the
    caller's buffer. The builder and the driver test follow D17 now; see
    `PLAN.md` § "D17 settled" (the same omission was found and fixed in
    `POTRF`, plus `TRSM`'s empty-`B` return).
- **D19** Linalg fingerprints — the usual `test_schur` with SciPy-referenced
  values, **build-portable because they are the spectrum** (the only
  quantity of the factors that agrees across OpenBLAS / MKL / AOCL,
  `<= 8e-12` measured; the factors `T`, `Z` differ from `n = 64` (real) and
  `n = 3` (complex) on). Files `linalg_func/func_f64/schur.rs` and
  `func_c64/schur.rs` (symlink ×5 each), validator sections `# ### schur` in
  `func_validation_{f64,c64}.py`, SciPy 1.18.1 at full precision, tolerance
  `1e-8`:
  - f64: manifest `a-f64` at 1024 → `fp(sort(re w))`, `fp(sort(|im w|))`
    (`w` read from `T` in the test: 1x1 blocks and the standardized 2x2
    blocks `a ± b i`, `b = sqrt(-t · t')`); the SciPy docstring 3x3 example
    → `fp(T) = 5.344552916503`, `fp(Z) = -0.119518079348` (portable to
    `2e-16`; the only fingerprint of the factors themselves). 4 values.
  - c64: manifest `a-c64` at 1024 → `fp(sort(|w|))`, `fp(sort(re w))`,
    `fp(sort(im w))` (`w` = diagonal of `T`). 3 values. No `T` / `Z`
    fingerprint.
  - The driver-level 1024 cases take the same spectrum values from the
    builder's `w`.
- **D20** Self-validation: `test_schur_relations` at 1024 (`Z T Zᴴ ≈ A`,
  `Zᴴ Z ≈ I`, structure of `T`, 2x2 blocks really exercised) and at small
  sizes (batch parity against per-slice 2-D calls, both device orders,
  layouts, consumed inputs, zero-size `(0, 0)` and empty batch, `ndim < 2`,
  non-square, the four input kinds, the docstring example reconstructed from
  `T`, `Z`). Verification matrix: OpenBLAS `lapack` (system 0.3.32) and
  `lapacke` (conda 0.3.34), MKL 2026.1 and AOCL 5.3.0 (the schur subsets),
  BLIS / KML `cargo check --all-targets`, ilp64 `cargo check`, clippy
  `-D warnings`, `cargo fmt --check`, `cargo doc`, the cheat-sheet test.

## Docs, delivery, skill

- **D21** Docs: rustdoc on `SchurResult`; the module doc on
  `blas_impl/schur.rs` (D9); one "DeviceFaer backend notes" bullet in
  `rstsr/src/docs/cheatsheet_linalg.md` (no table row and no cheat-sheet test
  / parity row: that suite is faer-backed and faer has no `schur` — the
  `lstsq` / `lu` / `ldl` precedent); a bullet in
  `array_api_standard_extension.md`. No new page.
- **D22** Delivery: branch `261128/blas-matrix-functions` from `main`
  `e1edfc8` (#176 in). For `schur`, five commits in the ldl order (driver →
  types / traits / composition → entry and device wiring → tests and
  validators → docs), each building and passing on its own; the later
  campaign tasks follow as their own series on top. No commit in rstsr
  without the owner's word; no push to `origin`; **no PR** until the
  campaign's matrix functions are implemented — commits and PRs are the
  owner's call at each step.
- **D23** Skill gap notices (the `lapacke-translation` gap-notice rule; the
  skill is left untouched, the QR / ldl precedent). Four rows, ready to
  paste:
  1. §3a: *`gees` — workspace `work` of the routine's dtype; `lwork = -1`
     query, optimum from `work[0]`, `MAX(1, ·)` clamp; complex: `rwork`
     formula `MAX(1, n)` **before** the query; `bwork` only with
     `SORT = 'S'` (never in the unsorted entry).*
  2. §1: *a `SELECT`-style callback of a routine run unsorted is passed as
     `None` (LAPACKE passes the user's pointer through; `SORT = 'N'` never
     invokes it — probed bitwise-identical on OpenBLAS, MKL and AOCL).*
  3. §6: *… no `?GEEVX` / `?GGEVX` (balancing, condition numbers), no QZ /
     `?GGES` family, no expert `?GEESX`; `schur` is the unsorted `?GEES`
     entry, the sorted form and `rsf2csf` are separate tasks.*
  4. §4: *a routine whose factors are not unique across builds (`geev`
     eigenvectors, `gees` factors) fingerprints the portable quantities (the
     spectrum) and self-validates the rest.*
- **D24** Carried over without a decision number: the QR / eig / lstsq / LU /
  ldl conventions (layers, stacking, input policy, test matrix, thunk policy,
  one-sentence docstring titles, no decision ids in rstsr code).

## Carried to the later grills

- Public sorted `schur` on the same builder (presets through callbacks,
  batch-shaped `sdim` in the `S` slot), `rsf2csf`: when a Schur-family matrix
  function needs them — their own grills.
- How the Schur-family entries consume `GEES_` directly (`T` buffer, `w`,
  `Z`) rather than through `schur`: the `sqrtm` / `logm` / `funm` grills.

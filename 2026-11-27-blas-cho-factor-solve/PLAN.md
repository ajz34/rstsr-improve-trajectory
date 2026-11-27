# PLAN — `cho_factor` / `cho_solve` on the BLAS devices, zero-copy `?POTRF`

Decisions: `DECISIONS.md` (D1–D25). **Nothing is implemented**: the owner
closed the grill with "please not proceed to implementation"; this plan is
the hand-off for when the go is given. Branch `261127/blas-cho-factor-solve`
off `main` @ `1c9ae54`. Batches in dependency order; each batch is one
commit and ends with its own verification. **No commit in the rstsr repo
until the owner says so** (PR on instruction only).

**Shared sources.** The five device crates consume `rstsr-blas-traits` /
`rstsr-linalg-traits` through tracked symlinks: `driver_impl/{lapack,lapacke}`
are directory symlinks (a new file there reaches every device at once),
`linalg_auto_impl/<fn>.rs` → `rstsr-linalg-traits/src/blas_impl/`, and
`tests/{driver_impl,linalg_func}/**` → `rstsr-blas-traits/src/blas_tests_impl/`
(per-file symlinks). Per-device work is new symlinks plus `mod.rs` lines.
`rt::linalg` globs the linalg-traits prelude, so the `rstsr` facade needs
no code edit.

**Reading order for the implementer.** `DECISIONS.md` (the two flip tables
of D19 first); this file; the templates: `rstsr-blas-traits/src/lapack_solve/
potrf.rs`, `rstsr-blas-traits/src/blas3/trsm.rs` (`run()` is the flip),
`rstsr-linalg-traits/src/ref_impl_blas.rs` (`#region cholesky`, `#region lu`:
`lu_solve_in_place`), `rstsr-linalg-traits/src/blas_impl/{cholesky,
lu_factor,lu_solve}.rs`, `blas_tests_impl/driver_impl/f64/getrf.rs` and
`linalg_func/func_f64/{lu_factor,lu_solve}.rs` (test shapes), SciPy
`scipy/linalg/_decomp_cholesky.py` and `src/_linalg_cholesky.hh`
(`~/Git-Others/scipy`).

## B0 — branch

```bash
cd ~/rstsr_pack/rstsr
git checkout main && git pull --ff-only origin main            # -> 1c9ae54
git checkout -b 261127/blas-cho-factor-solve
git status --short                                             # expect empty
```

## B1 — zero-copy `?POTRF` (`rstsr-blas-traits`) — commit 1

File: `src/lapack_solve/potrf.rs`, `POTRF_::internal_run` only. Everything
before the call stays (`uplo` default by device order, `overwritable_convert`,
square check, `n == 0` synthesis); the call changes (D16):

```rust
// a Hermitian matrix needs no row-major bridge: the transposed view of a
// c-prefer buffer is the same matrix, and ?POTRF with the flipped uplo
// writes the factor into the requested triangle of the buffer
let layout_order = get_output_order(&[], &[(a.c_prefer(), a.f_prefer())], device.default_order());
let uplo_call = match layout_order { ColMajor => uplo, RowMajor => uplo.flip() };
let lda = a.view().testify_ld(layout_order, "A")?;
let ptr_a = a.view_mut().as_mut_ptr();
let info = unsafe { B::driver_potrf(ColMajor, uplo_call, n, ptr_a, lda) };
```

- The thunks `driver_impl/{lapack,lapacke}/solve/potrf.rs` are **not**
  edited (D17): their RowMajor branches stay the LAPACKE translation.
- Rustdoc on `internal_run` / `run`: one sentence that a c-prefer input is
  factored through its transposed view, so the call is column-major in both
  storage orders.
- Tests: `blas_tests_impl/driver_impl/f64/potrf.rs` (already symlinked into
  the five crates) — keep `test_dpotrf`, add `test_dpotrf_layout` in the
  `getrf.rs` shape: the six layouts of its helper (f-contig, f-padded,
  c-contig, c-padded, non-contiguous, transposed view) × two device orders ×
  `n ∈ {1, 2, 3, 5, 6}` × `Lower` / `Upper`; per cell: the triangle equals
  the f-contig run's (values, `1e-13`), the other triangle is untouched for
  an in-place input, in place exactly when `c_prefer() || f_prefer()` (the
  result borrows the input storage), NaN padding intact after an in-place
  call; `test_dpotrf_relations` (`L Lᵀ ≈ A` / `Uᵀ U ≈ A` for the whole
  matrix), non-PD (`run` errors with `info = 2` in the message; `info > 0`
  leaves the leading minor factored — assert the error only), zero size.
- Skill: `~/rstsr_pack/rstsr-agents/skills/lapacke-translation/SKILL.md` §2b,
  the D18 sentence. **Edit only, no commit** (rstsr-agents is under the
  no-auto-commit rule; the LU session's uncommitted §3 edit stays).

Verify (env per the `blas-lapacke-mkl-test-env` memory; `RSTSR_DEV=1`,
`-- --test-threads=1`):

```bash
export RSTSR_DEV=1 RUST_BACKTRACE=1
LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu cargo test -p rstsr-openblas --features "rstsr/backtrace openmp" \
  --test tests_driver_impl -- --test-threads=1 potrf
LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu cargo test -p rstsr-openblas --features "rstsr/backtrace openmp" \
  --test tests_linalg_func -- --test-threads=1 cholesky          # unchanged values
LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu cargo test -p rstsr-openblas --features "rstsr/backtrace openmp" \
  --test tests_zero_size  -- --test-threads=1 potrf
```

Before/after for the README (D24): a release-build timing of `cholesky` at
1024² on the row-major device, `main` vs this commit (best of 5) — the
thunk's two serial `n²` transposes are what disappears.

Commit 1: `rstsr-blas-traits: factor a c-prefer input through its transposed view in POTRF`.

## B2 — shared types, trait surface, composition (`rstsr-linalg-traits`) — commit 2

Files:

- `src/traits_def.rs`, new `#region cholesky_factor` (after `#region lu`):
  - `#[derive(Debug, Clone)] pub struct ChoFactorResult<C> { pub c: C, pub uplo: FlagUpLo }`
    — rustdoc: SciPy `cho_factor` object, shapes under both device orders,
    the other-triangle rule (D8), what `cho_solve` reads;
  - `impl<C> From<(C, FlagUpLo)> for ChoFactorResult<C>` and the reverse;
  - the three `duplicate_item` tables: `[ChoFactorAPI] [cho_factor]
    [cho_factor_f]` and `[ChoSolveAPI] [cho_solve] [cho_solve_f]` before the
    `CholeskyAPI` rows (ASCII order; rustfmt does not touch the tables).
- `src/prelude.rs`: the two traits in `rstsr_traits`, the four functions in
  `rstsr_funcs`, `ChoFactorResult` in `rstsr_structs`.
- `src/ref_impl_blas.rs`:
  - `#region lu`: extract the `step` closure of `lu_solve_in_place` into the
    private `fn trsm_in_place<T, B>(tri: TensorView<'_, T, B, Ix2>, uplo:
    FlagUpLo, transa: FlagTrans, diag: FlagDiag, y: TensorViewMut<'_, T, B,
    Ix2>) -> Result<()>` (TRSM on `TensorReference::from(y.view_mut())`,
    `clone_to_mut`, `with_blas_num_threads`); `lu_solve_in_place` calls it
    twice — no behaviour change;
  - new `#region cholesky_factor`:
    - `pub fn ref_impl_cho_factor_f<T, B>(a: TensorReference<T, B, Ix2>,
      uplo: FlagUpLo, clean: bool) -> Result<TensorMutable<T, B, Ix2>>` —
      `POTRF::default().a(a).uplo(uplo)` under `with_blas_num_threads`
      (the `ref_impl_cholesky_f` call), then `tril` / `triu` on the result
      when `clean`;
    - `pub fn ref_impl_cho_solve_f<'b, T, B>(c: TensorView<'_, T, B, Ix2>,
      uplo: FlagUpLo, b: TensorReference<'b, T, B, Ix2>) ->
      Result<TensorMutable<'b, T, B, Ix2>>` — the `ref_impl_lu_solve_f`
      shape: device check, `N == 0 || K == 0` → `overwritable_convert(b)`,
      `y = overwritable_convert_with_order(b, device order)`, then by
      `uplo` (`Lower`: `trsm_in_place(c, Lower, NoTrans, NonUnit, y)`,
      `trsm_in_place(c, Lower, ConjTrans, NonUnit, y)`; `Upper`:
      `ConjTrans` then `NoTrans`), `y.clone_to_mut()`;
    - **D15, optional**: the conj rewrite inside `trsm_in_place` — only if
      it lands in ~15 lines and the bit-equality tests of B4 pass; the
      call order computed as the builder does
      (`get_output_order(&[None, Some((y.c_prefer(), y.f_prefer()))], &[], y.device().default_order())`),
      in-place conjugation through `op_muta_func(y.view_mut(), &mut |x|
      unsafe { *x.assume_init_mut() = x.assume_init().conj() })`
      (`B: Op_MutA_API<T, Ix2, F>`). If it grows larger, leave the copy and
      record the follow-up in the README.

Verify:

```bash
cargo check -p rstsr-linalg-traits
cargo test  -p rstsr-linalg-traits --lib
cargo check -p rstsr-openblas --all-targets --features "rstsr/backtrace openmp"
LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu cargo test -p rstsr-openblas --features "rstsr/backtrace openmp" \
  --test tests_linalg_func -- --test-threads=1 lu_solve             # helper extraction
```

Commit 2: `rstsr-linalg-traits: add ChoFactorResult, ChoFactorAPI, ChoSolveAPI and the POTRF/TRSM compositions`.

## B3 — entries (`rstsr-linalg-traits/src/blas_impl/`, compiled per device) — commit 3

- `blas_impl/cho_factor.rs`:
  - `pub fn blas_impl_cho_factor_f<T>(a: TensorReference<'_, T, DeviceBLAS,
    IxD>, uplo: Option<FlagUpLo>) -> Result<(TensorMutable<'_, T,
    DeviceBLAS, IxD>, FlagUpLo>)>` — the `blas_impl_lu_factor_f` shape:
    `StackLayout::new(a.layout(), 2, order)`, square check (`"cho_factor:
    the matrix must be square"`), `clean = a.is_ref()` **before**
    `overwritable_convert_with_order(a, order)`, per slice
    `ref_impl_cho_factor_f(slice.into(), uplo, clean)` + `clone_to_mut()`,
    the loop under `device.with_blas_num_threads(nthreads, task)`;
  - `//!` module doc (D23);
  - tables: core `(Tr, Option<FlagUpLo>)` for the four kinds (read-only →
    `ChoFactorResult<Tensor<T, DeviceBLAS, D>>`, consumed →
    `ChoFactorResult<Tr>`), `(Tr, FlagUpLo)` and bare `Tr` delegations
    (`(a, None)` = the device-order default).
- `blas_impl/cho_solve.rs`:
  - `pub fn blas_impl_cho_solve_f<'b, T>(c: TensorView<'_, T, DeviceBLAS,
    IxD>, uplo: FlagUpLo, b: TensorReference<'b, T, DeviceBLAS, IxD>) ->
    Result<TensorMutable<'b, T, DeviceBLAS, IxD>>` — the
    `blas_impl_solve_triangular_f` shape: square / `ndim` checks with the
    `cho_solve` message, `solve_plan(c.shape(), b.shape(), order,
    "cho_solve")`, `solve_stack_f(c, b, &plan, order, |c_slice, b_slice|
    { ref_impl_cho_solve_f(c_slice, uplo, b_slice.into())?; Ok(()) })`;
  - `//!` module doc (D23) — shapes `(…, N, N)` / `(N, N, …)`, `b` forms,
    the overload list, the policy (one triangle read; a factor in either
    storage order is solved without copying it; in-place `b`);
  - tables: core flat `(TrC, FlagUpLo, TrB)` — read-only `b` table (6 rows:
    `c` ∈ {`&TensorAny`, `TensorView`, `Tensor`} × `b` ∈ {`&TensorAny`,
    `TensorView`} → `Tensor<T, DeviceBLAS, IxD>`), consumed-`b` table (8
    rows: `c` ∈ four kinds × `b` ∈ {`TensorMut`, `Tensor`} → `TrB`);
    generic delegations: `((TrC, FlagUpLo), TrB)`, `(ChoFactorResult<TrC>,
    TrB)`, `(&'x ChoFactorResult<TrC>, TrB)` → `(TrC, FlagUpLo, TrB)`
    (the LU nested / result-struct impls, `FlagTrans` replaced by
    `FlagUpLo`). `duplicate_item` rules: cells in brackets, no local named
    like an item, `'a` only in rows whose `Tr` carries one.
- Device wiring (×5: openblas, mkl, blis, aocl, kml):
  `src/linalg_auto_impl/cho_factor.rs` and `cho_solve.rs` symlinks →
  `../../../../rstsr-linalg-traits/src/blas_impl/<fn>.rs`; `pub mod
  cho_factor; pub mod cho_solve;` in `linalg_auto_impl/mod.rs` (rustfmt
  sorts them before `cholesky`).

Verify:

```bash
for d in rstsr-openblas rstsr-mkl rstsr-blis rstsr-aocl rstsr-kml; do cargo check -p $d --all-targets --features "rstsr/backtrace"; done
cargo check -p rstsr-openblas --all-targets --features "rstsr/backtrace openmp ilp64"
```

Commit 3: `rstsr-linalg-traits: add cho_factor and cho_solve entries for the BLAS devices`.

## B4 — tests and validators (`rstsr-blas-traits/src/blas_tests_impl/`) — commit 4

- `linalg_func/func_f64/{cho_factor,cho_solve}.rs` and
  `func_c64/{cho_factor,cho_solve}.rs` (new; `mod` lines in the two
  `mod.rs`; per-file symlinks in the five `tests/linalg_func/func_*/`
  directories). Use the `stacked` / `stack_tensor` helpers of `func_f64` for
  the storage-order cells (c64 has its own copies — mirror).
  - `func_f64/cho_factor.rs`: `test_cho_factor` (fingerprints lower /
    upper, the flag, `c` cleaned for a read-only input, the SciPy docstring
    example), `test_cho_factor_relations` (`L Lᵀ ≈ A`, `Uᵀ U ≈ A`, the other
    triangle per D8 for read-only / owned / `TensorMut` in-place /
    off-order `TensorMut` write-back / strided / padded with NaN padding
    intact; over device order × storage order × `Lower` / `Upper`),
    `test_cho_factor_nd` (batch parity against per-slice 2-D calls, both
    device orders × both storage orders, the default flag per device order,
    `cho_factor(&a).c` equals `cholesky(&a)` on the same device),
    `test_cho_factor_overloads` (every form on a 4×4 block, result types),
    `test_cho_factor_errors_zero` (1-D, non-square, non-PD message,
    `(0, 0)`, empty batch).
  - `func_f64/cho_solve.rs`: `test_cho_solve` (fingerprints `K = 1`, `K = 3`,
    upper factor; the docstring example), `test_cho_solve_relations` (`A x ≈
    b` vector / matrix, agreement with `solve_general` and
    `solve_symmetric`, from a `cholesky` result + manual flag, garbage in
    the other triangle changes nothing, result struct / nested / flat forms
    agree), **`test_cho_solve_situations`** (D21: 2 × 2 × 2 × 2 cells for
    f64 against `solve_general`, the off-order cells bit-equal to the
    in-order call), `test_cho_solve_nd` (batch parity, `c` vs `b`
    broadcast incl. the explicit size-1 batch axis, vector and matrix `b`),
    `test_cho_solve_inplace` (`TensorMut` / owned `b` same buffer,
    off-order write-back, padded), `test_cho_solve_overloads`,
    `test_cho_solve_errors_zero` (non-square `c`, bad `b`, 1-D `c`,
    device mismatch, `(0, 0)` factor, `K = 0`, empty batch).
  - `func_c64/*`: the same situation cells (Hermitian matrices), the c64
    fingerprints, `ConjTrans` correctness (a complex factor with a
    non-real triangle).
- Validators: `# ### cho_factor` / `# ### cho_solve` sections appended to
  `func_validation_{f64,c64}.py` (after `# ### ldl`) with the D20 literals;
  both scripts must exit 0.

Verify:

```bash
export RSTSR_DEV=1 RUST_BACKTRACE=1
LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu cargo test -p rstsr-openblas --features "rstsr/backtrace openmp" \
  --test tests_linalg_func -- --test-threads=1 --report-time cho      # cho_factor, cho_solve, cholesky
LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu cargo test -p rstsr-openblas --features "rstsr/backtrace openmp" \
  --test tests_linalg_func -- --test-threads=1                         # full suite
# lapacke (conda 0.3.34 symlink dir first on LD_LIBRARY_PATH), MKL (MKLROOT, MKL_THREADING_LAYER=GNU), AOCL (AOCL_ROOT + lib_LP64): the cho subsets
~/miniconda3/envs/torch/bin/python rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_validation_f64.py
~/miniconda3/envs/torch/bin/python rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_validation_c64.py
```

Time: five 1024 POTRF / TRSM calls per dtype (one full-size call each) —
LU's 1024 `GETRF` is ≈ 70 ms; the subset should stay within a few seconds
per device.

Commit 4: `rstsr-blas-traits: add linalg tests for cho_factor and cho_solve`.

## B5 — docs, lint, close-out — commit 5

- `rstsr/src/docs/cheatsheet_linalg.md`, one "DeviceFaer backend notes"
  bullet after the `lu` bullet (no table row — the page's test is
  faer-backed): the pair is **BLAS-only** (SciPy `cho_factor` /
  `cho_solve`, `POTRF` + two `TRSM`), `cho_factor(&a)` → `ChoFactorResult
  { c, uplo }` (destructurable as a 2-tuple; default triangle by device
  order; the other triangle zero for a read-only input, the input's values
  for a consumed one), `cho_solve((&factors, &b))`, the nested SciPy form,
  a `cholesky` result + `Lower` / `Upper`, read-only vs in-place `b`,
  in-order owned / mutable `a` consumed (pass `a.view()` to keep it).
- `rstsr/src/docs/array_api_standard_extension.md`, one note after the LU
  note: `rt::linalg::cho_factor` / `cho_solve` (SciPy) are RSTSR extensions
  beyond the Array API and NumPy; BLAS devices only.
- Lint / docs:

  ```bash
  cargo fmt --all -- --check
  cargo clippy -p rstsr-blas-traits   --all-targets -- -D warnings
  cargo clippy -p rstsr-linalg-traits --all-targets -- -D warnings
  cargo clippy -p rstsr-openblas      --all-targets --features "rstsr/backtrace openmp" -- -D warnings
  cargo clippy -p rstsr-mkl           --all-targets --features "rstsr/backtrace" -- -D warnings
  cargo clippy -p rstsr               --all-targets --features "rstsr/backtrace row_major linalg" -- -D warnings
  cargo doc --no-deps -p rstsr --features linalg
  cargo test -p rstsr --features linalg --test cheatsheet_linalg
  ```

  (`clippy --all-targets` stops at the first failing test target: fix
  `tests_linalg_func` lints before `tests_driver_impl` ones show. rustfmt
  follows the device symlinks and sorts the `mod` lines; the
  `duplicate_item` tables are not formatted — generate them.)
- Close-out here: `README.md` (what landed, results table, the D24 timings,
  gotchas, deviations), `.claude/memory/rstsr-blas-cho-factor.md` + index
  line; commit this repository.

Commit 5: `rstsr: document cho_factor and cho_solve in the linalg notes`.

## Risk register

- **The POTRF flip is a call-order change under both features**: the
  `lapacke` config must make the same `LAPACKE_?potrf(COL_MAJOR, …)` call —
  run the driver layout test under `lapacke` too (conda OpenBLAS), not only
  under `lapack`.
- `testify_ld(layout_order)` is taken on the buffer's own order; the
  transposed view's leading dimension is the same number. A c-prefer buffer
  that is *also* f-prefer (1×1) takes the no-flip arm.
- `TensorReference` carries mut-ness: `clean` is `a.is_ref()` on the
  **original** reference, before `overwritable_convert_with_order` (the LDL
  gotcha: `.a(a.view())` silently turned in-place into a copy).
- `TensorMutable::ToBeCloned(view, buffer)`: `clone_to_mut()` after the
  per-slice call is what writes the off-order mutable input back; never
  compute in the `view` field.
- The situation cells must build the factor **in both storage orders**: use
  `stack_tensor(.., stored)` / `to_contig_f(order)` on the reference tensor,
  never reinterpret the same bytes with the other layout flag (a complex
  Hermitian matrix becomes its conjugate; the LDL gotcha).
- The vector form `(N, 1)` may be f-prefer on a row-major device: the
  in-order / off-order classification of the factor must follow the
  builder's `get_output_order`, not the device (D15).
- Fingerprints: `1e-8` house tolerance, measured portability `4.4e-13`
  (D20). The c64 conventions differ per output (`fp(c)` for the factor,
  `fp(abs ·)` for the solution).
- Test time: 256 / 1024 sizes only in the fingerprint tests, one full-size
  call each; everything else at n ≤ 6 (the BLAS test size policy).
- `/tmp` quota: build with `TMPDIR=$HOME/.cache/tmp-cargo` if the quota
  bites.

## Verification checklist (all before the PR)

1. B1: `potrf` driver tests green under OpenBLAS `lapack` **and** `lapacke`;
   `cholesky` linalg tests unchanged; zero-size harness green.
2. B2: `cargo check -p rstsr-linalg-traits` clean; `lu_solve` tests green
   after the helper extraction.
3. B3: six `cargo check --all-targets` configurations clean (five devices +
   `ilp64`).
4. B4: fingerprints green on OpenBLAS (both features), MKL, AOCL; validators
   exit 0; timings recorded.
5. B5: clippy / fmt / doc / cheatsheet test green; README + memory written.
6. Five commits, each `cargo check`-able on its own; nothing pushed; no
   commit made before the owner's word.

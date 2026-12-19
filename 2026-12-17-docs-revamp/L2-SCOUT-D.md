# L2-SCOUT-D — code-comprehension report for `schur` / `SchurResult`, and the L2 eight-family device/form availability matrix

- Scope, primary: `schur` and `SchurResult` on every device that implements them (only the six CPU BLAS devices do), with exact call forms, ownership, shapes, order rules, errors, numerical conventions, references, and tests.
- Scope, secondary: a device/form availability matrix for `eig`, `eigvals`, `svd`, `svdvals`, `lstsq`, `matrix_rank`, `pinv`, `schur` across `DeviceFaer`, the six CPU BLAS devices (`DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`, `DeviceAccelerate`, `DeviceKML`), `DeviceCuda`, `DeviceHip`, and `DeviceCpuSerial`, including facade feature gates and compile-time vs run-time distinctions.
- Checkout: `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp`, **HEAD `0ae9b9151f43bfe2543644e4a001514a5026fa98`**.
- Method: static reading only. No edit, build, test, format, or git-mutating command was run in `rstsr` (only `git status`, `git diff`, `git show`, `git rev-parse`, `git log`). Line numbers are 1-based and paths are relative to the `rstsr` checkout root.
- Reference checkouts read: SciPy `~/Git-Others/scipy` at `dcd143708cd1229024e659dad3e2f6449e9f20d9` (`git describe`: `v0.17pre-24605-gdcd143708c`), NumPy `~/Git-Others/numpy` at `48fecee5453aa1d31e6b79dcb3969dc1a6d1a891` (tag `v2.5.2`), Netlib LAPACK `~/Git-Others/lapack` at `6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca` (tag `v3.12.1`), Array API `~/Git-Others/array-api` at `ff497ed83220372eb689a4fb0878c831470f93bc` (`2023.12-103-gff497ed8`), and faer `0.24.4` from the cargo registry (`~/.cargo/registry/src/*/faer-0.24.4`).
- Path abbreviations used below: `L2/` = `rstsr-linalg-traits/src/`, `BT/` = `rstsr-blas-traits/src/`, `SHARED/` = `BT/blas_tests_impl/linalg_func/`, `CUDA/` = `crates-device/rstsr-cuda/`, `HIP/` = `crates-device/rstsr-hip/`, `ENTRY/` = `crates-device/rstsr-cuda/tests/entry_develop/`. Reference shorthands: `_decomp_schur.py` = `~/Git-Others/scipy/scipy/linalg/_decomp_schur.py`; `_util.py` = `~/Git-Others/scipy/scipy/_lib/_util.py`; `_linalg.py` = `~/Git-Others/numpy/numpy/linalg/_linalg.py`; `SRC/*.f` = `~/Git-Others/lapack/SRC/`; bare `dgees.f`/`zgees.f`/`dlanv2.f` also mean files under `~/Git-Others/lapack/SRC/`; `func_validation_*.py` = `SHARED/func_validation_*.py`; `faer-0.24.4/...` = the faer 0.24.4 source under the cargo registry.
- **Concurrent-edit warning.** While this report was being written, the L2 writer was actively editing `rstsr-linalg-traits/src/traits_def.rs` and adding untracked `src/docs/{eig,eigvals}.md` and `tests/doc_draft/{eig,eigvals,lstsq,matrix_rank,pinv,schur,svd,svdvals}.rs`. Snapshot taken `2026-12-18T17:24Z`: `git status --short` showed `M rstsr-linalg-traits/src/traits_def.rs` plus those untracked files. By the time this report was finalized (`2026-12-19T01:30+08:00`), `git status --short` additionally showed `M rstsr-linalg-traits/tests/doc_draft.rs` and untracked `src/docs/{eig,eigvals,lstsq,matrix_rank,pinv,schur,svd,svdvals}.md` (the other family writers had landed their drafts; `schur.md` was still untracked); none of those in-progress files is evidence for this report. Therefore:
  - for `traits_def.rs` I cite **HEAD `0ae9b915` line numbers** as `traits_def.rs (HEAD):...`; the current working-tree line numbers in that file are drifting. The three `duplicate!` tables start at lines 34, 89, 140 and the `schur` rows were still at lines **62, 117, 168** at the snapshot (they are above the edited regions).
  - untracked `src/docs/*.md` and `tests/doc_draft/*.rs`, including `rstsr-linalg-traits/tests/doc_draft/schur.rs`, are in-progress writer files and are **not** treated as tracked evidence here.
  - `tests/tmp_l2b.rs` was observed transiently during scouting (a writer scratch file) and disappeared; it is not evidence.
- The report uses the same nine-item skeleton as the L1 scouts (call forms/impls → ownership → shapes → order → errors → device/features → numerical conventions → references → tests), followed by the availability matrix, the runtime-unverified list, and adjacent notes.
- "Derived" marks a conclusion reached by reading code paths but not covered by a tracked test; "uncertain" marks a point not fully resolved. Every runtime claim not backed by a tracked test is collected again in §11.

## Headline facts

1. **SciPy is the model; NumPy is not.** NumPy v2.5.2 has **no** `numpy.linalg.schur` (only two docstring pointers from `eig` to SciPy; the linalg export list has no `schur`), and the Array API has no `schur`. RSTSR's own extension doc already classifies `rt::linalg::schur` as "SciPy `schur` with its default `output` and no `sort` … an RSTSR extension beyond the Array API and NumPy" (`rstsr/src/docs/array_api_standard_extension.md:70-74`; NumPy absence: `~/Git-Others/numpy/numpy/linalg/__init__.pyi:1-57`, `~/Git-Others/numpy/numpy/linalg/_linalg.py:1408,1431-1433`).
2. **`schur` exists on the six CPU BLAS devices only.** There is no `SchurAPI` impl for `DeviceFaer`, `DeviceCuda`, `DeviceHip`, or `DeviceCpuSerial`; the only impl file is `L2/blas_impl/schur.rs`, symlinked into the six CPU device crates. CUDA's docs state it plainly: "the `rt::linalg` surface beyond the twenty-six entries above (`schur`, the matrix functions): not translated yet … cuSOLVER has no Schur form" (`CUDA/src/lib.rs:224-228`; entry list without schur `CUDA/src/linalg/doc.md:479-486`; ratchet row `ENTRY/test_path_parity.rs:110`, `ENTRY/test_statement_parity.rs:47-51`).
3. **There is exactly one semantic call form: `schur(a)`.** The impl is one `#[duplicate_item]` block with four input spellings: `&TensorAny<R, T, DeviceBLAS, D>`, `TensorView<'a, T, DeviceBLAS, D>`, `Tensor<T, DeviceBLAS, D>`, and `TensorMut<'a, T, DeviceBLAS, D>` (`L2/blas_impl/schur.rs:72-93`). There is no tuple form, no `sort`, no `output`, no `output` selector, no builder, no args record, and no eigenvalue return. `Out` is `SchurResult<Tensor<T, DeviceBLAS, D>, Tensor<T, DeviceBLAS, D>, Option<usize>>` (`L2/blas_impl/schur.rs:85`).
4. **`sdim` is always `None`.** Every impl sets `sdim: None`; `SchurResult` stays generic in `Sdim` so it can carry a future count, and `(T, Z, Sdim)` converts both ways, but no current form sorts or sets it (`L2/blas_impl/schur.rs:85,91`; `traits_def.rs (HEAD):1119-1131`; struct at `traits_def.rs (HEAD):1132-1136`).
5. **`schur` currently has no docs at all; `SchurResult` has a pre-existing struct doc.** `src/docs/schur.md` does not exist at HEAD (a writer draft appeared untracked during finalization; not evidence); all three `duplicate!` rows for `schur`/`schur_f`/`SchurAPI` carry `[]` (`traits_def.rs (HEAD):62,117,168`), so the generated trait, fallible function, and anchor are undocumented. `SchurResult` has struct-level prose but **no per-field docs and no derives** (`traits_def.rs (HEAD):1117-1162`). Tracker: `family:schur,todo` (`rstsr-linalg-traits/tests/tracking/doc_coverage.csv:48`), `type:SchurResult,partial` (`:84`).
6. **Real input gives the real Schur form; complex input gives the complex Schur form.** Real: `T` is upper quasi-triangular (1×1 and standardized 2×2 blocks `[a b; c a]` with `b*c < 0`), `Z` is real orthogonal, `A = Z T Zᵀ`. Complex: `T` is upper triangular, `Z` is unitary, `A = Z T Zᴴ` (`L2/blas_impl/schur.rs:1-15`; LAPACK `SRC/dgees.f:41-60`, `SRC/zgees.f:44-53`). `f32`/`f64`/`c32`/`c64` only; `f16`/`bf16` fail the `LapackDriverAPI` bound at compile time.
7. **Eigenvalues are not returned and are not all on the diagonal in the real form.** For complex `T`, `diag(T)` is the spectrum. For real `T`, 1×1 blocks give real eigenvalues, while each 2×2 block `[a b; c a]` gives `a ± i√(-b·c)` (`b·c < 0`); `a` is the (equal) diagonal entry but the pair is not literally on the diagonal. The driver's spectrum `w` is computed and discarded (`L2/ref_impl_blas.rs:622`), and the test helper reads the spectrum from `T` exactly this way (`SHARED/func_f64/schur.rs:7-26`; LAPACK `dgees.f:53-59`). The module doc's phrase "they sit on the diagonal of T (1x1 blocks and 2x2 blocks)" (`L2/blas_impl/schur.rs:14-15`) should not be copied verbatim without this qualification.
8. **Stacked input follows device order; output has the input's shape.** Under `RowMajor` the matrix axes are the last two; under `ColMajor` the first two; the rest is batch (`L2/stack.rs:17-34`; `L2/blas_impl/schur.rs:46-57`). For square slices, `t.shape() == z.shape() == a.shape()`; a 2-D `n×n` gives `[n,n]`, `[b,n,n]` RowMajor gives `[b,n,n]`, `[n,n,b]` ColMajor gives `[n,n,b]`. There is no broadcasting (single input). Outputs are fresh tensors in the device default order (`L2/blas_impl/schur.rs:54-55`; `rstsr-core/src/tensor/creation.rs:2738-2751`).
9. **Ownership is deterministic, not a hint.** `&TensorAny` / `TensorView` are read-only; owned `Tensor` is consumed; an in-order `TensorMut` (`c_prefer` for RowMajor, `f_prefer` for ColMajor) is overwritten in place and destroyed; an **off-order** `TensorMut` is copied to a compact device-order buffer and the caller's tensor is left untouched; outputs `t`/`z` never alias input or each other (`L2/blas_impl/schur.rs:52,59-66`; `rstsr-core/src/tensor/tensor_mutable.rs:227-247`; tests `SHARED/func_f64/schur.rs:182-218`, `SHARED/func_c64/schur.rs:144-180`).
10. **Zero-size slices and empty batches are synthesized without a driver call.** `[0,0]`, `[2,0,0]`, and `[0,3,3]` (RowMajor) all return empty `t`/`z` of the input shape (`SHARED/func_f64/schur.rs:221-237`; `SHARED/func_c64/schur.rs:183-198`; GEES short-circuit `BT/lapack_eig/gees.rs:60-65`). Non-square inner slices still error even when the batch is empty (derived: square check precedes the loop, `L2/blas_impl/schur.rs:49-50`).
11. **Errors.** Fewer than two axes → `InvalidLayout` from `stack_split_layout` (`L2/stack.rs:43`, the path reached via `StackLayout::new`; the same text is in `stack_split_shape` at `:21`); non-square slice → `InvalidLayout` with text `schur: the matrix must be square, got {n}x{m}` (`L2/blas_impl/schur.rs:50`); GEES `INFO > 0` → `InvalidValue` with text `Lapack GEES (info = i)` (`BT/util/util_error.rs:31`); GEES `INFO < 0` → `InvalidValue` internal-bug text (`:25-29`); workspace sentinels `-1010/-1011` → `MemoryError` (`:20-22`). The anchor `schur` unwraps and panics (`panic!("RSTSR Error: {:?}", inner)`; `rstsr-common/src/error.rs:107-124`); `schur_f` returns `Result<SchurResult<...>, Error>`. There is no host finite check and no singularity error.
12. **Do not compare `t`/`z` entrywise across builds/devices; compare invariants and the sorted spectrum.** LAPACK guarantees only the standard forms, not uniqueness/order/sign/phase. The 128×128 tests pin only build-portable spectrum fingerprints and call the factors non-portable (`SHARED/func_f64/schur.rs:76,84`; `SHARED/func_c64/schur.rs:57-65`); the GEES driver tests say the same (`BT/blas_tests_impl/driver_impl/f64/gees.rs:1-4`). On one backend, the 3×3 SciPy docstring example's `T`/`Z` match SciPy's via a position-weighted fingerprint (`SHARED/func_f64/schur.rs:95-103`; `func_validation_f64.py:615-621`), and the GEES layout matrix asserts entrywise factor parity across input layouts/device orders within 1e-10 for small fixtures (`BT/blas_tests_impl/driver_impl/f64/gees.rs:11,282-352`). Neither fact is a cross-vendor uniqueness guarantee.
13. **Tests: f64 and c64 only, six CPU BLAS devices only.** The shared conformance bodies are `SHARED/func_f64/schur.rs` and `SHARED/func_c64/schur.rs`, wired at `SHARED/func_f64/mod.rs:45` and `SHARED/func_c64/mod.rs:55`, and symlinked into all six CPU devices' `tests/linalg_func/`. CUDA/HIP `tests/linalg_func/func_f64/mod.rs` are real files that omit `mod schur;` and have no `schur.rs`; no Faer tests; no f32/c32 tests.
14. **Availability matrix summary:** `DeviceFaer` implements 6/8 families (`eig`, `eigvals`, `svd`, `svdvals`, `matrix_rank`, `pinv`; **no** `lstsq`, **no** `schur`); the six CPU BLAS devices implement 8/8; `DeviceCuda` and `DeviceHip` implement 7/8 (**no** `schur`), with run-time `UnImplemented` refusals for generalized `eig`/`eigvals` and left/both-sided `eig`, and a run-time availability requirement for cuSOLVER/hipSOLVER `Xgeev`; `DeviceCpuSerial` implements 0/8.
15. **Two adjacent documentation hazards found while building the matrix.** (a) `PinvRtol`'s docs claim `pinv((x, 1e-8))`, `pinv((x, rtol_array))` and `pinv((x, None))` "all resolve" (`traits_def.rs (HEAD):549-553`), but only `DeviceFaer` has the `(Tr, A)` impl (`L2/faer_impl/pinv.rs:199`); CPU BLAS and CUDA/HIP have only bare `pinv(a)` and `pinv((a, atol, rtol))` (`L2/blas_impl/pinv.rs:56,73,95,115`; `CUDA/src/linalg/func_impl/pinv.rs:68,85,107,127`). (b) `PinvResult` is missing from `rstsr_linalg_traits::prelude::rstsr_structs` (`L2/prelude.rs:24-30`), so `rt::linalg::PinvResult` is not a nameable path even though the function returns one; `SchurResult` **is** exported (`L2/prelude.rs:28`). Details and evidence in §10.9 and §12.

---

## 1. Call forms, impl blocks, and the `SchurResult` surface

### 1.1 Generated public surface and current documentation state

`schur` is one of 38 generated linalg dispatch families (`traits_def.rs (HEAD):1-24`). Three `duplicate!` tables generate, from one row list, the dispatch trait, the fallible free function, and the panic anchor (`traits_def.rs (HEAD):34-87, 89-138, 140-189`):

| Table | Generated item | `schur` row | Current docs cell |
|---|---|---|---|
| 1 (`:34-87`) | `pub trait SchurAPI<Inp> { type Out; fn schur_f(self) -> Result<Self::Out>; fn schur(self) -> Self::Out where Self: Sized { Self::schur_f(self).rstsr_unwrap() } }` | `:62` | `[]` |
| 2 (`:89-138`) | `pub fn schur_f<Args, Inp>(args: Args) -> Result<<Args as SchurAPI<Inp>>::Out> where Args: SchurAPI<Inp>` | `:117` | `[]` |
| 3 (`:140-189`) | `pub fn schur<Args, Inp>(args: Args) -> <Args as SchurAPI<Inp>>::Out where Args: SchurAPI<Inp> { Args::schur(args) }` | `:168` | `[]` |

- The docs-attachment rule is documented in the module header: the anchor of a documented family gets `#[doc = include_str!("docs/<family>.md")]`, the trait and `_f` get minimal inline docs, all other rows get `[]` (`traits_def.rs (HEAD):8-23`). For `schur` all three are still `[]`, and `L2/docs/` contains no `schur.md` at HEAD (the directory had 18 `.md` files at HEAD; at the snapshot it had 20, with untracked `eig.md`/`eigvals.md` added by the L2 writer). So currently `rt::linalg::schur`, `rt::linalg::schur_f`, and `rt::linalg::SchurAPI` render without generated doc prose; the only user-facing prose today is in the unrendered `blas_impl/schur.rs` module doc and the `SchurResult` struct doc.
- Prelude exposure: `SchurAPI` at `L2/prelude.rs:5`; `schur`/`schur_f` at `L2/prelude.rs:17`; `SchurResult` at `L2/prelude.rs:28`; the facade exposes them under `rt::linalg` / `rstsr::prelude::linalg` gated on facade feature `linalg` (`rstsr/src/prelude.rs:172-177`, `:239-240`; `rt` re-exports at `:228-240`). The f64 test imports `rstsr::prelude::linalg::SchurResult` (`SHARED/func_f64/schur.rs:3`).
- Tracker rows: `family:schur,family,full,todo,G3c,"anchor schur; _f schur_f; trait SchurAPI; result SchurResult"` (`rstsr-linalg-traits/tests/tracking/doc_coverage.csv:48`); `type:SchurResult,type,floor,partial,G3c,"pre-existing result doc; review fields, conversions, order, and family links"` (`:84`).
- Existing user-facing mentions (all consistent with CPU-BLAS-only and SciPy-modeled): `rstsr/src/docs/array_api_standard_extension.md:70-74`; backend notes `rstsr/src/docs/cheatsheet_linalg.md:100-116`; book row `book/docs/numpy-cheatsheet.mdx:914`; release note `CHANGELOG.md:39-42`.

### 1.2 The only `SchurAPI` impls in the workspace

A workspace-wide grep for `SchurAPI` returns only: `L2/traits_def.rs` (tables), `L2/prelude.rs`, `L2/blas_impl/schur.rs`, and `doc_coverage.csv`. The impl is one `#[duplicate_item]` at `L2/blas_impl/schur.rs:72-93`; in each of the six CPU device crates, `src/linalg_auto_impl/schur.rs` is a symlink to `../../../../rstsr-linalg-traits/src/blas_impl/schur.rs` (verified for all six; example: `crates-device/rstsr-openblas/src/linalg_auto_impl/schur.rs` → `rstsr-linalg-traits/src/blas_impl/schur.rs`, also listed in `crates-device/rstsr-openblas/src/linalg_auto_impl/mod.rs:26`).

The four rows of that block (`L2/blas_impl/schur.rs:73-77`), all under `impl<ImplType> SchurAPI<DeviceBLAS> for Tr` (`:79`) with `T: BlasFloat, D: DimAPI, DeviceBLAS: LapackDriverAPI<T>` (`:80-84`), `type Out = SchurResult<Tensor<T, DeviceBLAS, D>, Tensor<T, DeviceBLAS, D>, Option<usize>>` (`:85`), and `schur_f` body at `:88-92`:

| # | `Self` (`Tr`) | Input conversion (`ToRef`) | Lines |
|---|---|---|---|
| 1 | `&TensorAny<R, T, DeviceBLAS, D>` where `R: DataAPI<Data = Vec<T>>` | `a.view().to_dyn().into()` | `:74` (impl `:79`) |
| 2 | `TensorView<'a, T, DeviceBLAS, D>` | `a.to_dyn().into()` | `:75` (impl `:79`) |
| 3 | `Tensor<T, DeviceBLAS, D>` | `a.view_mut().into_dim::<IxD>().into()` | `:76` (impl `:79`) |
| 4 | `TensorMut<'a, T, DeviceBLAS, D>` | `a.view_mut().into_dim::<IxD>().into()` | `:77` (impl `:79`) |

Consequences:

- The semantic operation is `schur(a)` (one operand). The four rows differ only in how the caller spells the same matrix/tensor; they are input-kind implementations, not separate overload forms.
- The first arm's `R: DataAPI<Data = Vec<T>>` is the CPU storage abstraction; `DataOwned`, `DataRef`, `DataMut`, `DataCow`, `DataArc`, `DataReference` all implement `DataAPI` (`rstsr-core/src/storage/data.rs:336, 357, 390, 423, 456, 485`), so shared references to CPU-owned tensors, cows, arcs and views all match arm 1. See §2 for the reference-spelling caveat.
- `TensorMut` is the by-value mutable view; the intended scratch spellings are `a` (owned) or `a.view_mut()` (by value), not `&mut a`.
- `D: DimAPI` preserves static dimensions; `D` is used directly for both outputs (`into_dim::<D>()` at `:91`), so static-dimension tensors work and a 1-D tensor compiles (`D = Ix1`) then fails at run time in the stack split (see §5).
- `Out`'s `sdim` is `Option<usize>` and always `None` (`:91`); `t` and `z` are `Tensor<T, DeviceBLAS, D>` (same dtype and same dim type as input). The result conversions are on `SchurResult` (§1.3).
- No other device has an impl: no `SchurAPI<DeviceFaer>` (absent; `faer_impl/` has no `schur.rs`), no `SchurAPI<DeviceCuda>`/`<DeviceHip>` (`CUDA/src/linalg/func_impl/` has no `schur.rs`; HIP uses the same tree), no `SchurAPI<DeviceCpuSerial>` (grep across the workspace finds none). This is a compile-time absence, not a run-time `UnImplemented` (§6).

### 1.3 `SchurResult<T, Z, Sdim>`

Declared at `traits_def.rs (HEAD):1132-1136` in the `/* #region schur */` block (`traits_def.rs (HEAD):1117-1162`; in the working tree at the snapshot the region marker was at line 1289 and the struct at 1322, still drifting):

```rust
pub struct SchurResult<T, Z, Sdim> {
    pub t: T,
    pub z: Z,
    pub sdim: Sdim,
}
```

- Struct doc (`traits_def.rs (HEAD):1119-1131`): "Schur decomposition result: the Schur form `t` and the Schur vectors `z`, with `A = z t zᴴ` (or `A = z t zᵀ` for a real input's real form)." It also states: real form upper quasi-triangular with standardized 2×2 blocks, `z` real orthogonal; complex form upper triangular, `z` unitary; "`sdim` is `None` unless eigenvalues are sorted (no current form sorts)"; "fields are public; `(T, Z)` converts both ways (`sdim` is dropped / set to `None`), as does `(T, Z, Sdim)`"; "See also [`schur`]".
- **No derives** (no `Debug`, `Clone`, `PartialEq`, `Default`), **no per-field doc comments** (`traits_def.rs (HEAD):1132-1136`), and the "order" and "shape" details are not yet in the struct doc; the CSV asks for "fields, conversions, order, and family links" (`rstsr-linalg-traits/tests/tracking/doc_coverage.csv:84`). The struct is exported in the linalg structs (`L2/prelude.rs:28`) and therefore nameable as `rt::linalg::SchurResult`.
- Generic parameter roles: `T` = type of `t`, `Z` = type of `z`, `Sdim` = type of `sdim`. All four `schur` impls fix `t` and `z` to `Tensor<T, DeviceBLAS, D>` and `Sdim` to `Option<usize>`. `SchurResult` itself is generic and can hold any three types.
- Conversions (all `From` impls, infallible, no panic; `traits_def.rs (HEAD):1138-1160`):
  - `From<(T, Z, Sdim)> for SchurResult<T, Z, Sdim>` (`:1138-1142`): builds all three fields, preserving `sdim`.
  - `From<SchurResult<T, Z, Sdim>> for (T, Z, Sdim)` (`:1144-1148`): drops to the three-tuple, preserving `sdim`.
  - `From<(T, Z)> for SchurResult<T, Z, Option<usize>>` (`:1150-1154`): sets `sdim: None`; note this conversion exists **only** when `Sdim = Option<usize>`, not for general `Sdim`.
  - `From<SchurResult<T, Z, Sdim>> for (T, Z)` (`:1156-1160`): drops `sdim` for any `Sdim`.
  - There is no conversion between `SchurResult<T, Z, Option<usize>>` and `SchurResult<T, Z, usize>`; constructing a `Some(k)` result is only possible by hand via the 3-tuple conversion or struct literal.
- Existing tests use both directions: `let (t, z): (_, _) = result.into();` and `let rebuilt: SchurResult<_, _, Option<usize>> = (t, z).into();`; the doc_draft writer's in-progress file also exercises 3-tuple both ways (`rstsr-linalg-traits/tests/doc_draft/schur.rs:118-140`, untracked, not evidence).
- No alias or alternative name (`SchurArgs`, `SchurMode`, `SchurSide`, `Sort` etc. do not exist; grep of `traits_def.rs` finds only `SchurAPI`, `schur`, `schur_f`, `SchurResult` for this family).

### 1.4 Supporting call chain (what the single form actually runs)

1. `SchurAPI::schur_f` calls `blas_impl_schur_f(ToRef)` and wraps `(t, z)` into `SchurResult { t: t.into_dim::<D>(), z: z.into_dim::<D>(), sdim: None }` (`L2/blas_impl/schur.rs:88-92`).
2. `blas_impl_schur_f` (`L2/blas_impl/schur.rs:38-68`): reads `order = device.default_order()` (`:46`), builds `StackLayout::new(a.layout(), 2, order)?` (`:47`), extracts the inner `[n, m]` (`:48-49`), asserts `n == m` (`:50`), converts the input with `overwritable_convert_with_order(a, order)?` (`:52`), allocates fresh `t` and `z` with `zeros_f` in device order and full stack shape (`:54-55`), then for each batch index gets the converted 2-D slice (`:60`), calls `ref_impl_schur_simple_f(TensorReference::from(slice))?` (`:61`), and assigns the returned 2-D `t_i`/`z_i` into the stack outputs (`:62-65`). It returns `(t, z)` (`:67`).
3. `ref_impl_schur_simple_f` (`L2/ref_impl_blas.rs:612-631`) calls the GEES builder `GEES::default().a(a).build()?.run()?` (`:622`). The driver result is `(t_buf, _w, vs)`; `_w` (the spectrum) is discarded; `vs` must be `Some` or it returns `InvalidValue("schur: the Schur vectors are required")` (`:623-626`, unreachable from the public API because `vectors` defaults to `true`); then a fresh `t` is allocated (`:627`) and filled from `t_buf` (`:628`); `(t, z)` is returned (`:629-630`).
4. `GEES` is the public builder twin of `?GEES` (`BT/lapack_eig/gees.rs:5-6, 7-24, 26-38`); `vectors: bool` defaults to `true` (`:35-37`); `internal_run` (`:50-83`) computes its own order from slice preferences (`:54`), converts, re-checks square (`:58`), short-circuits `n == 0` without a driver call (`:60-65`), computes leading dimensions (`:67,73`), calls `B::driver_gees(order, if vectors {'V'} else {'N'}, ...)` (`:78-79`), maps `info` (`:80`), and returns `(t_buf, w, vs)` (`:82`).
5. Each CPU device implements `GEESDriverAPI<T>` in `crates-device/rstsr-<device>/src/driver_impl/lapack/eig/gees.rs`; the fixed parts are `const SORT: char = 'N'` with no selection callback (`:17`; e.g. `crates-device/rstsr-openblas/src/driver_impl/lapack/eig/gees.rs:15-17`), and the `?GEES` call passes `SORT` (`:43-61` for the native column-major path; `:63-154` for the row-major bridge, which converts the caller's row-major operand to column-major, calls the Fortran routine, and converts `T`/`VS` back; the `-6`/`-11` checks at `:68-73` are leading-dimension guards). All six device crates have an identical-size (12,857-byte) GEES driver file containing `const SORT: char = 'N'` (verified per device).
6. Therefore the public path always runs **unsorted** `?GEES` with `JOBVS='V'`, discards `w`, and never uses `SORT='S'`, the selection callback, or `SDIM` (LAPACK `dgees.f:94-98, 114-122`; `zgees.f:85-108`). LAPACK's `N+1`/`N+2` reorder failures are unreachable in RSTSR because `SORT='N'` (`dgees.f:194-200`).

### 1.5 Call forms and surface summary

- Only `schur(a)` (and its fallible `schur_f(a)` and trait methods `SchurAPI::schur`/`schur_f`). No `schur((a, ...))`, no `schur(a, sort=...)`, no `schur(a, output=...)`, no `SchurArgs`/builder, no `w`/eigenvalues return, no `rsf2csf`.
- Accepted input spellings: `&TensorAny`, `TensorView`, `Tensor`, `TensorMut` (§1.2). In doctests/examples, pass `&a` for a read-only call, `a` to consume, or `a.view_mut()` for in-place scratch.
- The anchor panics on failure; use `schur_f` for a `Result`. Panic formatting and error variants are in §5.
- No documentation currently attaches to the generated items; `SchurResult` is documented separately in `traits_def.rs` (§1.1, §1.3).

---

## 2. Ownership and scratch

### 2.1 The deterministic rule

`blas_impl_schur_f` sets `order = device.default_order()` and converts the input exactly once via `overwritable_convert_with_order(a, order)?` (`L2/blas_impl/schur.rs:46,52`). That function (`rstsr-core/src/tensor/tensor_mutable.rs:227-247`) has three outcomes:

- **Immutable reference** (`a.is_ref()`; `TensorReference` from `TensorView`): `TensorMutable::Owned(overwritable_copy(...))` (`:235-236`) — a fresh compact buffer in `order`; caller's tensor untouched.
- **Mutable and already in `order`** (`(order == ColMajor && a.f_prefer()) || (order == RowMajor && a.c_prefer())`): `TensorMutable::Mut(a)` (`:238-240`) — the caller's buffer is the scratch; it is written through and destroyed by GEES.
- **Mutable but off-order**: `TensorMutable::ToBeCloned(a, compact_copy)` (`:242-243`); `view_mut()` on that variant returns the **compact buffer** (`:57-62`), and `blas_impl_schur_f` never calls `clone_to_mut` (the write-back method at `:88-96`), so the caller's tensor is left untouched.

For the public `schur` call, the four input spellings map to:

| Caller spelling | Arm | Layout vs device order | What happens to caller's `a` | Tracked-test evidence |
|---|---|---|---|---|
| `&a` (`a: Tensor`) / `&TensorAny` | 1 | any | copied to compact buffer; untouched | `SHARED/func_f64/schur.rs:201-207`; `:198-201` c64 |
| `a.view()` (`TensorView`) | 2 | any | copied; untouched | `SHARED/func_f64/schur.rs:209-215`; c64 `:162-168` |
| `a` (owned `Tensor`) | 3 | in-order | buffer used in place and consumed; caller cannot use `a` again | f64 `:191-200` (reconstruction from snapshot; owned input moved) |
| `a` (owned `Tensor`) | 3 | off-order | compact copy used; original buffer consumed with the value (unobservable) | source: `rstsr-core/src/tensor/tensor_mutable.rs:238-244`; no test can observe owned-after-move |
| `a.view_mut()` (`TensorMut`) | 4 | in-order (`c_prefer` on RowMajor, `f_prefer` on ColMajor) | overwritten in place and destroyed; the caller can inspect it after the call | f64 `:185-190` (RowMajor); c64 `:147-152` (RowMajor) |
| `a.view_mut()` (`TensorMut`) | 4 | off-order (F-contig on RowMajor, etc.) | compact copy used; caller's tensor untouched | f64 `:217-223` (F-contig on RowMajor); c64 `:178-180` |
| `&a`, `&mut a`, `&a.view_mut()` where a reference reaches arm 1/2 | 1/2 | any | read-only (a reference to an owned tensor or mutable view matches the generic `&TensorAny<R,...>`/view arms; no scratch) | **derived** from the impl list and Rust reborrow coercion; not compiled/tested |

Notes and nuances:

- **SciPy mapping.** The `blas_impl/schur.rs` module doc maps SciPy's `overwrite_a` as "`True` ↔ an owned / mutable input, `False` ↔ a view or reference" (`:17-21`). The precise rule is stronger: only a mutable input **already in the device order** is actually destroyed; an off-order mutable input behaves like a read-only input. An owned input is consumed regardless of layout (its buffer may or may not be reused internally; it is unobservable after the move). SciPy's `overwrite_a` is a performance hint (`_decomp_schur.py:62-64,198`); RSTSR's behavior is deterministic by spelling and layout.
- **GEES builder vs public `schur` on off-order mutable inputs.** At the GEES-builder level, an off-order mutable input **is** written back from a work buffer: the GEES doc says so (`BT/lapack_eig/gees.rs:45-49`), and the GEES layout matrix test asserts it for every layout case and both device orders (`BT/blas_tests_impl/driver_impl/f64/gees.rs:282-352`, including buffer identity at `:349`). The public `schur` path never exposes that behavior, because `blas_impl_schur_f` converts to the compact device-order buffer first and never calls `clone_to_mut`. So a doc statement about the public API must say off-order mutable input is **only read**; do not copy the GEES builder doc.
- **`TensorMut` destroyed only if in order.** `c_prefer`/`f_prefer` treat both-prefer layouts (e.g. `n = 1`, size-0, single-row/column dense layouts) as neutral, so `order` falls back to the device default (`rstsr-core/src/tensor/layout/layoutbase.rs` via `c_prefer`/`f_prefer`; GEES's `get_output_order` at `rstsr-core/src/tensor/manipulation/output_order.rs:42-52`). For those degenerate shapes, a `TensorMut` is treated as in-order and (if it has any elements) written through. This is derived; the tests use 4×4/5×5 matrices.
- **Outputs are fresh and never alias.** `t` and `z` are created with `zeros_f` (`L2/blas_impl/schur.rs:54-55`) and `ref_impl_schur_simple_f` allocates a fresh `t` (`L2/ref_impl_blas.rs:627`) and gets a fresh `z` from GEES (`BT/lapack_eig/gees.rs:71`); they are separate buffers from each other and from the input. There is no write-back of `t`/`z` into the input. (Derived from allocation sites; the tests check content/ownership but do not directly assert pointer inequality of `t`/`z` vs `a`.)
- **Input destroyed only if the call reaches GEES.** For zero-size slices GEES returns before the driver (`BT/lapack_eig/gees.rs:60-65`), so an in-order `TensorMut` is not overwritten by the driver (for `n = 0` there are no elements to observe; for an empty batch the loop does not run at all). See §3.
- **Empty batch and `TensorMut`.** With `stack.len() == 0` (`L2/blas_impl/schur.rs:59`), the loop body never runs, so no per-slice conversion/driver occurs; `converted` is dropped. For a non-empty batch, each slice receives its own GEES call.
- **No `TensorMut` in the other `SchurResult` producers**: there is no other producer.

### 2.2 Tests that pin ownership

- f64 `test_schur_owned_inputs` (`SHARED/func_f64/schur.rs:182-218`), on a **RowMajor** device (`:183`):
  - `schur(a.view_mut())` on a C-contig 4×4 input must leave `a` different from a snapshot (`:185-190`, "an in-order TensorMut input must be destroyed");
  - owned input: destructure `sdim == None`, reconstruct `A = Z T Zᵀ` from a snapshot (`:191-200`);
  - `schur(&a)` leaves `a` untouched (`:201-207`);
  - `schur(a.view())` leaves `a` untouched (`:209-215`);
  - `schur(a.view_mut())` on an F-contig (`[4,4].f()`) input on the RowMajor device leaves `a` untouched (`:217-223`, "an off-order mutable input must be untouched").
- c64 `test_schur_owned_inputs` (`SHARED/func_c64/schur.rs:144-180`) repeats the same five cells with `A = Z T Zᴴ` (`:162-168` reconstruction).
- GEES driver `test_dgees_in_place` (`BT/blas_tests_impl/driver_impl/f64/gees.rs:209-233`) checks the driver-level rule for **both device orders**: owned in-order mutable is destroyed; a view is untouched (`:226-232`). The GEES layout matrix (`:282-352`) extends this to f-/c-contig, padded, and non-contig layouts, asserting buffer identity (`:349`) and destroyed content for `n >= 3` (`:351`).
- The f64/c64 schur ownership tests only run the **RowMajor** configuration; the ColMajor behavior at the `schur` level is derived from the order parameter and from the GEES driver tests.

---

## 3. Shapes, stack, `sdim`, dtypes, and outputs

### 3.1 Matrix axes, batch, and output shape

- Matrix axes: last two under `RowMajor`, first two under `ColMajor` (`L2/stack.rs:17-26`, `:56-85`; `L2/blas_impl/schur.rs:4-10,47-49`). The remaining axes are the batch. This comes from `device.default_order()`, not from the input tensor's own C/F/strided layout.
- A single input is decomposed per matrix slice; there is no broadcasting of a second operand and no batch reduction. `stack.len()` is the product of batch axes (`L2/stack.rs:66-69,83-85`).
- For a square input slice, output shape equals input shape: `t` and `z` are built with `stack_shape(stack.batch_shape(), &[n, n], order)` (`L2/blas_impl/schur.rs:54-55`), and the per-slice results are assigned into that stack (`:62-65`). So:
  - 2-D `[n, n]` → `t,z: [n, n]`;
  - RowMajor `[b1, b2, n, n]` → `t,z: [b1, b2, n, n]`;
  - ColMajor `[n, n, b1, b2]` → `t,z: [n, n, b1, b2]`.
  - The tests verify `stacked_res.t.shape() == stack.shape()` and per-slice equality for a 3×5×5 stack in both orders (`SHARED/func_f64/schur.rs:126-179`; c64 `:88-141`).
- A matrix slice must be square; the check is on the inner two axes (`L2/blas_impl/schur.rs:48-50`). The batch may be empty, and `n` may be 0. Broadcasting is not accepted because there is only one input.
- Inputs with fewer than two axes fail at `StackLayout::new` → `stack_split_layout` (`L2/stack.rs:37-54`; assertion at `:43`; the same message exists in `stack_split_shape` at `:21`), before any conversion. (Note the assertion line is `:43`, not `:21`; the test only checks that the error's `Debug`/`Display` string contains `InvalidLayout`, `SHARED/func_f64/schur.rs:244-247`.)

### 3.2 Zero-size and empty-batch behavior

`blas_impl_schur_f` allocates `t`/`z` first and loops over the batch; for `n == 0`, GEES short-circuits without calling the driver (`BT/lapack_eig/gees.rs:60-65`); for an empty batch (`stack.len() == 0`) the loop does not run (`L2/blas_impl/schur.rs:59`). Outputs are then zero-size `t`/`z` of the expected stack shape, `sdim` is still `None`, and there is no `InvalidLayout` for `n == 0`.

| RowMajor input shape | Matrix `[n, m]` | Result |
|---|---|---|
| `[0, 0]` | `[0, 0]` | `t,z: [0, 0]`; no driver; tested f64 `:224-227`, c64 `:186-189` |
| `[2, 0, 0]` | `[0, 0]`, batch `[2]` | `t,z: [2, 0, 0]`; no driver (two GEES `n=0` short-circuits); tested f64 `:228-232`, c64 `:190-193` |
| `[0, 3, 3]` | `[3, 3]`, batch `[0]` | `t,z: [0, 3, 3]`; no driver (loop not entered); tested f64 `:233-237`, c64 `:194-198` |
| `[1, 0, 0]` / any empty batch with square inner | e.g. `[3, 3]`, batch empty | `[1, 0, 0]` etc.; derived |
| `[0, 3, 4]` | `[3, 4]` | **`InvalidLayout` square error even though the batch is empty** (square check at `:50` runs before the loop); derived |
| `[3, 3, 0]` | RowMajor: `[3, 0]` (non-square) | error; ColMajor: `[3, 3]` inner, empty batch → works; derived (both orders) |

- The zero-size tests use the device default order (RowMajor in a standard build; `FlagOrder::default()` is C unless `col_major` is enabled, `rstsr-common/src/flags.rs:57-64`), so ColMajor zero-size/empty-batch shapes are source-derived, not tested.
- GEES's own zero-size tests separately assert `t_buf: [0,0]`, `w: [0]`, `vs: Some([0,0])`, and `vectors(false)` behavior (`BT/blas_tests_impl/driver_impl/f64/gees.rs:355-373`).

### 3.3 `sdim`

- Every `SchurResult` produced by `schur` has `sdim = None` (`L2/blas_impl/schur.rs:85,91`). There is no sorting form and no way to get a count. `SchurResult`'s doc says "`sdim` is `None` unless eigenvalues are sorted (no current form sorts)" (`traits_def.rs (HEAD):1123-1126`).
- The `Sdim` type parameter permits a future count; `(t, z, sdim)` and `SchurResult` convert both ways for any `Sdim` (`traits_def.rs (HEAD):1138-1148, 1156-1160`), and `(t, z)` sets `sdim: None` only for `Sdim = Option<usize>` (`:1150-1154`). A caller can store `Some(k)` in a `SchurResult` by hand, but no RSTSR decomposition produces it.
- SciPy returns a 2-tuple with `sort=None` and a 3-tuple with `sdim` only when sorting is requested (`_decomp_schur.py:23-25, 244-247`); RSTSR never sorts (§8).

### 3.4 Dtypes and scalar types

- The impl bound is `T: BlasFloat` plus `DeviceBLAS: LapackDriverAPI<T>` (`L2/blas_impl/schur.rs:80-84`). `BlasFloat` includes `f16` and `bf16` (`BT/blas_scalar.rs:43-61`), but each CPU device implements `LapackDriverAPI<T>` only for `f32`, `f64`, `Complex<f32>`, `Complex<f64>` (`crates-device/rstsr-openblas/src/driver_impl/mod.rs:18-19`; same four for `mkl`, `blis`, `aocl`, `accelerate`, `kml` — verified in each `src/driver_impl/mod.rs`). Therefore **`schur` compiles only for `f32`, `f64`, `c32`, `c64`**; `f16`/`bf16` fail at compile time; integers/`f128`/custom scalars fail at compile time.
- Output dtype is exactly `T`: real form for real `T`, complex form for complex `T`. `t` and `z` have the same scalar type as the input (module doc `L2/blas_impl/schur.rs:10-11`; impl Out `:85`).
- Tests cover only `f64` and `c64` (`SHARED/func_f64/schur.rs`, `SHARED/func_c64/schur.rs`). There are no `f32`/`c32` conformance tests for `schur` in the tree; `func_f64`/`func_c64` are the only dtype suites under the CPU devices' `tests/linalg_func/` (e.g. `crates-device/rstsr-openblas/tests/linalg_func/` contains only `func_f64`, `func_c64`, `mod.rs`).

### 3.5 Outputs and what they satisfy

- `t`: Schur form; `z`: Schur vectors; both freshly allocated, in the device default order, with the same shape and dtype as the input (§2, §3.1).
- Real input: `A = Z T Zᵀ`, `ZᵀZ = I`, `T` upper quasi-triangular, 2×2 blocks standardized (`b*c < 0`, equal diagonals). Complex input: `A = Z T Zᴴ`, `ZᴴZ = I`, `T` upper triangular. Tests assert the below-subdiagonal/strictly-lower zeros exactly and the relations to `1e-11`/`1e-12` (`SHARED/func_f64/schur.rs:38-71`; `SHARED/func_c64/schur.rs:21-45`).
- Spectrum extraction: `test_schur` (f64) reads the spectrum from `T` and matches fingerprint values; `test_schur` (c64) uses `t.view().diag()` and compares sorted eigenvalues with `rt::linalg::eigvals` within `1e-8` (`SHARED/func_c64/schur.rs:68-76`). There is no returned `w`; see §7.

---

## 4. Device order and matrix-axis placement

- **Source of truth:** `device.default_order()` inside `blas_impl_schur_f` (`L2/blas_impl/schur.rs:46`). The input tensor's own layout (C-contig, F-contig, padded, strided) does **not** choose the matrix axes. The device order is set on the device (e.g. `device.set_default_order(RowMajor)` in tests) and defaults to RowMajor in a standard build (`rstsr-common/src/flags.rs:57-64`; facade feature `row_major`/`col_major` at `rstsr/Cargo.toml:47-48`).
- **RowMajor:** inner matrix axes are the last two; batch axes precede. **ColMajor:** inner axes are the first two; batch axes follow (`L2/stack.rs:17-26`). Example: a `5×5` matrix with batch 3 is `[3, 5, 5]` under RowMajor and `[5, 5, 3]` under ColMajor. The tests exercise exactly these shapes (`SHARED/func_f64/schur.rs:133-142`; c64 `:95-104`).
- **Outputs follow the same order:** `t` and `z` are allocated via `zeros_f((stack_shape(...), &device))` (`L2/blas_impl/schur.rs:54-55`), and `zeros_f((D, &B))` builds a layout contiguous in `device.default_order()` (`rstsr-core/src/tensor/creation.rs:2738-2751`). The per-slice copies use `StackLayout` with the same order (`:56-57,62-65`).
- **Within a slice:** the GEES builder recomputes its own order from slice preferences (`BT/lapack_eig/gees.rs:54`) and the device order; after conversion the slice is compact in the device order, so the chosen order matches. For `n = 1`/size-0 both preferences are true and `get_output_order` falls back to the device default (`rstsr-core/src/tensor/manipulation/output_order.rs:28-53`). The driver bridge for RowMajor converts to column-major for Fortran and converts `T`/`VS` back (`crates-device/rstsr-openblas/src/driver_impl/lapack/eig/gees.rs:63-154`), so LAPACK always sees the same logical matrix in column-major; see §7 for factor parity evidence.
- **Strided/padded inputs:** the public path never requires the input to be contiguous; `overwritable_convert_with_order` either copies to compact device-order storage (immutable or off-order mutable) or uses an in-order layout in place (which may be padded: `c_prefer`/`f_prefer` accept padded dense layouts; the GEES builder handles padded operands through `testify_ld`, `BT/lapack_eig/gees.rs:67,73`, and the driver test's padded cases, `BT/blas_tests_impl/driver_impl/f64/gees.rs:292-294, 302-352`). The f64/c64 `schur` tests include a strided/non-contiguous 5×5 view (`SHARED/func_f64/schur.rs:144-149`; c64 `:106-111`) and an F-contig 4×4 mutable/immutable case (`:217-223`).
- **Batch parity:** for both orders, a 3×5×5 stacked call agrees slice-for-slice with three separate 2-D calls (`t` and `z` within `1e-13`; `SHARED/func_f64/schur.rs:151-179`; c64 `:113-140`). This verifies that the stack loop is per-slice and that the ordering/placement is consistent.
- **ColMajor caveats:** the f64/c64 ownership, zero-size and ndim-error tests all run under the default RowMajor order except the explicit both-order stack loop; ColMajor ownership/zero-size/error behavior is derived from the shared order parameter (`L2/blas_impl/schur.rs:46,52,54-57`) and from the GEES driver tests, which do cover both orders (`BT/blas_tests_impl/driver_impl/f64/gees.rs:295-352`). See §11.

---

## 5. Panics, errors, validation order, and edge inputs

### 5.1 Validation order on the `schur_f` path

1. **Compile time (not a runtime error):** device must be one of the six CPU BLAS devices with `LapackDriverAPI<T>`; `T` must be one of `f32`/`f64`/`c32`/`c64`; the input spelling must match one of the four impls. An unsupported device or dtype does not compile; there is no `UnImplemented` fallback for `schur` (§6).
2. **N-D split:** `StackLayout::new(a.layout(), 2, order)?` (`L2/blas_impl/schur.rs:47`). `ndim < 2` (0-D or 1-D) → `InvalidLayout` from `L2/stack.rs:43` with text `linalg: expected at least 2 dimensions, got {ndim}` (the same text is also emitted by `stack_split_shape` at `L2/stack.rs:21`). Prefix by macro: `rstsr-linalg-traits/src/stack.rs:43: Error::InvalidLayout : linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim`.
3. **Square check:** `n == m` (`L2/blas_impl/schur.rs:48-50`) → `InvalidLayout` with text `schur: the matrix must be square, got {n}x{m}`, prefix `rstsr-linalg-traits/src/blas_impl/schur.rs:50: Error::InvalidLayout : ... : n == m`. This runs **before** input conversion, allocation, and the empty-batch loop, so `[0, 3, 4]` RowMajor (empty batch, non-square inner) and `[4, 3, 0]` ColMajor (non-square inner, empty batch) fail here even though nothing would be computed.
4. **Input conversion/allocation:** `overwritable_convert_with_order` (`L2/blas_impl/schur.rs:52`) and `zeros_f` (`:54-55`) can fail with `MemoryError`/`LayoutError` on allocation or layout failure (shared infrastructure; not `schur`-specific; no dedicated test).
5. **Per slice:** for `i in 0..stack.len()` the loop calls `ref_impl_schur_simple_f` (`:59-66`); inside GEES, `n == 0` returns before the driver (`BT/lapack_eig/gees.rs:60-65`), the builder re-checks square (`:58`, unreachable from the public path), computes leading dimensions (`:67,73`), and calls the device driver (`:78-79`). A GEES driver call can fail only via `map_lapack_info` (`:80`).
6. **After success:** outputs are assembled; no post-validation.

### 5.2 Error table (public `schur_f`; `schur` panics on the same errors)

| Trigger | Variant | Message text (after the automatic `file:line: Error::<Variant> : ` prefix) | Source | Public-path reachable? | Test evidence |
|---|---|---|---|---|---|
| Input ndim < 2 (0-D, 1-D) | `InvalidLayout` | `linalg: expected at least 2 dimensions, got {ndim}` | `L2/stack.rs:43` (via `StackLayout::new` `L2/stack.rs:66-69`) | yes | f64 `SHARED/func_f64/schur.rs:239-246` (only checks the string contains `InvalidLayout`); c64 `:201-208` |
| Inner matrix non-square, including inside an empty batch | `InvalidLayout` | `schur: the matrix must be square, got {n}x{m}` | `L2/blas_impl/schur.rs:50` | yes | f64 `:238-246` (checks `InvalidLayout` and `square`); c64 `:200-208` |
| GEES `INFO > 0` (QR iteration failed to converge, etc.) | `InvalidValue` | `Lapack GEES (info = {info})` | `L2/blas_impl/schur.rs:61` → `L2/ref_impl_blas.rs:622` → `BT/lapack_eig/gees.rs:80` → `BT/util/util_error.rs:31` | yes | no tracked test for a non-converging matrix; derived from `map_lapack_info` |
| GEES `INFO < 0` (illegal Fortran argument) | `InvalidValue` | `Lapack GEES: illegal argument in argument {k} (internal bug, please report)` | `BT/util/util_error.rs:25-29` | only via internal bug or bad leading dimension | no test; derived |
| GEES tier-internal allocation sentinel `-1010`/`-1011` | `MemoryError` | `Lapack GEES: workspace allocation failed` | `BT/util/util_error.rs:20-22` | only if driver workspace allocation fails | no test; derived |
| GEES builder re-check non-square | `InvalidLayout` | `Lapack GEES: A must be square, got {n} x {m}` | `BT/lapack_eig/gees.rs:58` | no for `schur` (public check first); driver tests hit it directly (`BT/blas_tests_impl/driver_impl/f64/gees.rs:374-383`, checks `square`) | driver test |
| `vs` missing from GEES (vectors off) | `InvalidValue` | `schur: the Schur vectors are required` | `L2/ref_impl_blas.rs:625` | no (`GEES::default()` has `vectors = true`) | none; derived |
| No legal leading dimension | `InvalidLayout` | `no legal leading dimension for operand {operand}: {:?}` | `rstsr-core/src/tensor/tensor2_impl.rs:90-94`; GEES calls `testify_ld` for `A`/`VS` at `BT/lapack_eig/gees.rs:67,73` | no for the public path: the converted slice is compact 2-D with a valid ld; driver tests cover padded cases where padding still yields a legal ld | driver layout tests `BT/blas_tests_impl/driver_impl/f64/gees.rs:282-352` |
| Allocation failure in `overwritable_copy`/`zeros_f` | `MemoryError` | shared allocation/layout error text | `rstsr-core/src/tensor/tensor_mutable.rs:180-201`; `rstsr-core/src/tensor/creation.rs:2738-2751` | yes (OOM) | none |

Additional facts about the error objects:

- `Error` is `{ inner: RSTSRError, backtrace: Option<RSTSRBacktrace> }` (`rstsr-common/src/error.rs:71-75`); `RSTSRError` variants include `InvalidValue`, `InvalidLayout`, `MemoryError`, `UnImplemented`, etc. (`:13-48`); `Result<T> = core::result::Result<T, Error>` (`:99`). `Display` delegates to `Debug` of the whole `Error` (`:90-94`), so `format!("{err}")` prints `Error { inner: InvalidLayout("..."), backtrace: ... }`; tests only use `contains("InvalidLayout")`/`contains("square")`, not exact equality.
- The automatic prefix of `rstsr_assert!`/`rstsr_assert_eq!`/`rstsr_error!` is `concat!(file!(), ":", line!(), ": Error::", variant, " : ")` (`rstsr-common/src/error.rs:183-210, 234-260, 303-330`). Therefore messages exposed through `schur_f` start with paths such as `rstsr-linalg-traits/src/blas_impl/schur.rs:50: Error::InvalidLayout : ...` or `rstsr-blas-traits/src/util/util_error.rs:31: Error::InvalidValue : ...`. Docs should quote the human-readable tail, not promise an exact full string (paths can change with refactors); tests only match substrings.
- GEES `INFO > 0` for `?GEES` (`SORT='N'`) can only mean the QR iteration failed to converge (`dgees.f:176-200`; `INFO` range documented at `:94-98`). For complex `?ZGEES`, `INFO > 0` means the QR iteration failed (`zgees.f:165-180`). Because `SORT='N'`, the reordering failures `N+1`/`N+2` (`dgees.f:194-200`) cannot occur. RSTSR maps all `info > 0` uniformly to `InvalidValue`; there is no `LinAlgError` equivalent (`BT/util/util_error.rs:30-32`). SciPy maps `info > 0` to `LinAlgError` and `info < 0` to `ValueError` (`_decomp_schur.py:234-242`).
- `Error` carries `UnImplemented` (`rstsr-common/src/error.rs:34`), but the `schur` path never constructs it; unsupported devices are compile-time absences.

### 5.3 Anchor vs fallible API

- `schur_f(a)` returns `Result<SchurResult<...>, Error>` (`L2/traits_def.rs (HEAD):117`; trait method at `:77-86`). This is the only fallible spelling.
- `schur(a)` calls `Self::schur_f(self).rstsr_unwrap()` (`traits_def.rs (HEAD):77-86`; free anchor forwards to the trait method at `:168`). `rstsr_unwrap` prints the backtrace to stderr when the default `backtrace` feature is on, then panics with either `"RSTSR Error: {:?}", inner` (backtrace enabled) or `"RSTSR Error (backtrace disabled): {:?}", inner` (`rstsr-common/src/error.rs:105-126`). The panic payload therefore starts with `RSTSR Error: ` and contains the `RSTSRError` Debug, e.g. `RSTSR Error: InvalidLayout("rstsr-linalg-traits/src/blas_impl/schur.rs:50: Error::InvalidLayout : schur: the matrix must be square, got 3x4 : n == m")`. Do not teach users to parse panic text; point them to `schur_f`.
- Tests use the anchor for success paths (`SHARED/func_f64/schur.rs` throughout) and the fallible form for error tests? The f64 ndim test uses `rt::linalg::schur_f(...).unwrap_err()` (`:240-246`; c64 `:202-208`), confirming the error does not panic.

### 5.4 Unreachable / internal-only errors

- `"Lapack GEES: A must be square, got ..."` (`BT/lapack_eig/gees.rs:58`) is unreachable through `schur` because `blas_impl_schur_f:50` checks first; only direct `GEES` builder use hits it.
- `"schur: the Schur vectors are required"` (`L2/ref_impl_blas.rs:625`) is unreachable because `GEES_::vectors` defaults to `true` (`BT/lapack_eig/gees.rs:35-37`) and `schur` never sets it false; the driver tests exercise `vectors(false)` only at the GEES level (`BT/blas_tests_impl/driver_impl/f64/gees.rs:252-280`).
- `testify_ld`'s "no legal leading dimension" (`rstsr-core/src/tensor/tensor2_impl.rs:90-94`) is unreachable for public `schur` because the converted slice is a compact 2-D layout in the chosen order; the GEES builder also checks the caller's padded layouts, which still have a legal ld (driver layout tests incl. padded cases).
- `-1010`/`-1011` workspace sentinels are only emitted by the device driver wrappers when their workspace allocation fails.

### 5.5 Non-finite values, singular matrices, and other numerical edges

- **No finite-input check.** Neither `blas_impl_schur_f`, `ref_impl_schur_simple_f`, GEES, nor the CPU GEES driver scans for NaN/Inf; the input is passed to LAPACK as is. This differs from SciPy's default `check_finite=True` (`_decomp_schur.py:83-86, 162-165`). Behaviour on NaN/Inf is whatever the vendor LAPACK does (commonly NaN propagation; may set `INFO > 0`); not tested, not promised. The scouting summary's source-only conclusion: RSTSR does not reject non-finite input; an `InvalidValue`/`LinAlgError` for NaN is not guaranteed (`L2/blas_impl/schur.rs:38-68`; `CUDA/src/linalg/doc.md:678-682` is the CUDA non-finite statement for its entries, not a CPU schur guarantee).
- **No singularity concept.** `schur` has no `A`-invertibility requirement; singular matrices have a perfectly good Schur form (e.g. `T` with a zero eigenvalue). LAPACK `?GEES` has no singularity check or error. No tracked test uses a singular matrix for `schur`, but there is no code path that would reject one (derived).
- **No Hermitian/symmetric special case.** `schur` always runs `?GEES`; it never dispatches to `?HSEIN`/`?HEEV` or exploits symmetry. A symmetric input still produces a general real Schur form where 2×2 blocks may appear only if the algorithm produces them (for exact symmetric data, standard form typically yields 1×1 blocks up to roundoff); docs should not promise a diagonal `T` for symmetric input (derived; no test).
- **`n = 1`:** with a 1×1 matrix the square check passes; the GEES builder's `n == 0` special case is skipped; `testify_ld`/driver are called; `T` is the scalar and `Z` is `1` up to sign (`?GEES` for `n=1` returns `VS=1`; see `dgees.f`); not directly tested for public `schur` (GEES layout tests include `n = 1`, `BT/blas_tests_impl/driver_impl/f64/gees.rs:306`). Derived.
- **`n = 0`:** see §3.2; no driver call, no error.
- **Repeated/defective eigenvalues, near-defective matrices:** no special handling or tests; `T` blocks depend on the LAPACK algorithm; convergence failure maps to `InvalidValue` (see above).
- **Overflow/underflow/ill-conditioning:** no RSTSR scaling or checking; vendor LAPACK semantics. 2×2 standardization `b*c < 0` is guaranteed by LAPACK (`dlanv2.f:37-47`) but `T` may have entries of any magnitude consistent with `A`; no RSTSR guarantee on `Z` conditioning.
- **f32/c32:** no conformance tests; the same generic code runs with `sgees`/`cgees`; tolerances in docs should be dtype-appropriate (the existing tests' 1e-11/1e-12/1e-13 thresholds are for f64/c64 only).

### 5.6 What the two negative/error tests actually assert

- f64 `test_schur_ndim_error` (`SHARED/func_f64/schur.rs:239-246`): 1-D input through `schur_f(...).unwrap_err()`, `format!("{err}").contains("InvalidLayout")`; 3×4 input through `schur_f(...).unwrap_err()`, asserts `contains("InvalidLayout")` **and** `contains("square")`. It does not assert the exact `got 3x4` text or the macro prefix.
- c64 `test_schur_ndim_error` (`SHARED/func_c64/schur.rs:201-208`) mirrors it.
- There is no test asserting `UnImplemented` (impossible at compile time), `MemoryError`, or `INFO > 0` for `schur`.

---

## 6. Device support, feature gates, and compile-time vs run-time

### 6.1 Device availability of `schur`

| Device | `SchurAPI` impl | How to reach it | Evidence |
|---|---|---|---|
| `DeviceOpenBLAS` | yes | facade features `linalg` + `openblas`; `rt::linalg::schur` or `rstsr_linalg_traits::traits_def::schur` | `L2/blas_impl/schur.rs:72-93`; symlink `crates-device/rstsr-openblas/src/linalg_auto_impl/schur.rs`; gate `crates-device/rstsr-openblas/src/lib.rs:14-15`; device feature `crates-device/rstsr-openblas/Cargo.toml:38`; `LapackDriverAPI` at `crates-device/rstsr-openblas/src/driver_impl/mod.rs:18-19`; GEES driver `crates-device/rstsr-openblas/src/driver_impl/lapack/eig/gees.rs:17` |
| `DeviceMKL` | yes | `linalg` + `mkl` | same shared impl via symlink; `crates-device/rstsr-mkl/src/lib.rs:14-15`; `crates-device/rstsr-mkl/Cargo.toml:35`; `crates-device/rstsr-mkl/src/driver_impl/mod.rs:18-19`; GEES driver `crates-device/rstsr-mkl/src/driver_impl/lapack/eig/gees.rs:17` |
| `DeviceBLIS` | yes | `linalg` + `blis` | `crates-device/rstsr-blis/src/lib.rs:14-15`; `crates-device/rstsr-blis/Cargo.toml:35`; `crates-device/rstsr-blis/src/driver_impl/mod.rs:14-15`; GEES driver `crates-device/rstsr-blis/src/driver_impl/lapack/eig/gees.rs:17` |
| `DeviceAOCL` | yes | `linalg` + `aocl` | `crates-device/rstsr-aocl/src/lib.rs:14-15`; `crates-device/rstsr-aocl/Cargo.toml:35`; `crates-device/rstsr-aocl/src/driver_impl/mod.rs:14-15`; GEES driver `crates-device/rstsr-aocl/src/driver_impl/lapack/eig/gees.rs:17` |
| `DeviceAccelerate` | yes | `linalg` + `accelerate` | `crates-device/rstsr-accelerate/src/lib.rs:14-15`; `crates-device/rstsr-accelerate/Cargo.toml:35`; `crates-device/rstsr-accelerate/src/driver_impl/mod.rs:14-15`; GEES driver `crates-device/rstsr-accelerate/src/driver_impl/lapack/eig/gees.rs:17` |
| `DeviceKML` | yes | `linalg` + `kml` | `crates-device/rstsr-kml/src/lib.rs:14-15`; `crates-device/rstsr-kml/Cargo.toml:35`; `crates-device/rstsr-kml/src/driver_impl/mod.rs:14-15`; GEES driver `crates-device/rstsr-kml/src/driver_impl/lapack/eig/gees.rs:17` |
| `DeviceFaer` | **no** | — | no `SchurAPI` impl; `L2/faer_impl/` has no `schur.rs`; workspace grep for `SchurAPI` finds no Faer impl |
| `DeviceCuda` | **no** | — | no `SchurAPI` impl and no `CUDA/src/linalg/func_impl/schur.rs`; docs say `schur` is not translated and cuSOLVER has no Schur form (`CUDA/src/lib.rs:224-228`; entry list `CUDA/src/linalg/doc.md:479-486`; ratchet rows `ENTRY/test_path_parity.rs:110`, `ENTRY/test_statement_parity.rs:47-51`) |
| `DeviceHip` | **no** | — | `HIP/src/linalg` is a symlink to the CUDA linalg tree (`HIP/src/linalg -> ../../rstsr-cuda/src/linalg`), so the absent CUDA `schur.rs` is absent here too; HIP's supported surface is the CUDA surface one-to-one (`HIP/support.md:91-94`) |
| `DeviceCpuSerial` | **no** | — | no impl in the workspace; the existing `qr` docs precedent states `qr` is absent on `DeviceCpuSerial` because `rstsr-linalg-traits` has no impl (`L2/docs/qr.md:62`) |

For the six CPU devices the implementation is literally the same source file via symlink: `crates-device/rstsr-<dev>/src/linalg_auto_impl/schur.rs -> ../../../../rstsr-linalg-traits/src/blas_impl/schur.rs`, and every crate's `linalg_auto_impl/mod.rs` lists `pub mod schur;` (e.g. `crates-device/rstsr-openblas/src/linalg_auto_impl/mod.rs:26`). The per-device differences are the BLAS/LAPACK library linked and its numerical output; the RSTSR-level call surface is identical.

### 6.2 Feature gates

- **Facade (`rstsr`)**: `rt::linalg` / `rstsr::prelude::linalg` exist only with facade feature `linalg` (`rstsr/src/prelude.rs:172-177, 239-240`). `linalg` enables `dep:rstsr-linalg-traits` and forwards `?/linalg` to the six CPU device crates that are already enabled; it does **not** enable any CPU device by itself (`rstsr/Cargo.toml:97-105`). So a caller needs `linalg` **and** one of `openblas`, `mkl`, `blis`, `aocl`, `accelerate`, `kml` (`rstsr/Cargo.toml:54-59`). The default feature set contains `faer`, `faer_as_default`, etc., but **not** `linalg` and no CPU BLAS device (`rstsr/Cargo.toml:39`). Thus with default features, `schur` is not compiled at all; with `faer` only, it is also not compiled (Faer has no `schur`).
- **CPU device crate**: `#[cfg(feature = "linalg")] pub mod linalg_auto_impl;` at `crates-device/rstsr-<dev>/src/lib.rs:14-15` for each of the six devices; device feature `linalg = ["dep:rstsr-linalg-traits"]` at `crates-device/rstsr-openblas/Cargo.toml:38` and `crates-device/rstsr-<other-five>/Cargo.toml:35`. Without the device's `linalg` feature, the shared impls (including `schur`) are not compiled into that device.
- **Faer**: `faer_impl` is compiled with `rstsr-linalg-traits` feature `faer` (`L2/lib.rs:10-11`; `rstsr-linalg-traits/Cargo.toml:28-29`); the facade's `faer` feature turns on both `rstsr-core/faer` and `rstsr-linalg-traits?/faer` (`rstsr/Cargo.toml:45`). This is irrelevant for `schur` (no Faer impl) but matters for the matrix: the Faer forms are reached via facade `linalg` + `faer` (the facade `faer` pulls in `rstsr-linalg-traits?/faer` only if the optional linalg dependency is on, i.e. `linalg` is also enabled).
- **CUDA/HIP**: facade `linalg` is still required for `rt::linalg`; the device crates compile their `linalg` module unconditionally (`CUDA/src/lib.rs:955`; `HIP/src/lib.rs:56`) and depend on `rstsr-linalg-traits` unconditionally (`CUDA/Cargo.toml:18`; `HIP/Cargo.toml:19`). So the linalg forms on CUDA/HIP need facade features `linalg` + `cuda`/`hip`; `schur` remains absent.
- **`rt::cuda::linalg` / `rt::hip::linalg`** are not the generic linalg surface: each re-exports only `crate::linalg::{poisoned, poisoned_f}` (`CUDA/src/prelude.rs:96-98`; `HIP/src/prelude.rs:96-98`); generic entries are called through `rt::linalg::*` with a `DeviceCuda`/`DeviceHip` tensor. `rstsr/src/prelude.rs:206-208, 220-222` re-exports those modules under `rt::cuda::linalg`/`rt::hip::linalg`.
- **`rstsr-linalg-traits` dev-dependencies** enable `rstsr` with `["linalg", "faer", "openblas"]` (`rstsr-linalg-traits/Cargo.toml:24`), so doctests, `doc_draft` tests and `tests/tracking` run with `DeviceOpenBLAS` and `DeviceFaer` available; `rstsr` with `linalg` alone would not provide a device.

### 6.3 Compile-time vs run-time, and how the docs should phrase it

- **`schur` on unsupported devices is a compile-time failure**, typically "the trait bound `...: SchurAPI<...>` is not satisfied" or "no method named `schur`". There is no `UnImplemented` runtime error to mention for Faer/CUDA/HIP/CpuSerial, and no fallback to CPU. `DeviceCpu` is `DeviceFaer` when `faer_as_default` is on, otherwise `DeviceCpuSerial` (`rstsr-core/src/lib.rs:45-49`); either way `schur` is unavailable on `DeviceCpu`.
- **`schur` on unsupported dtypes** (`f16`, `bf16`, integers, `f128`) is also a compile-time failure (`LapackDriverAPI` bound; §3.4).
- **Available-device statement for the docs:** "Implemented on the six CPU BLAS devices (`DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`, `DeviceAccelerate`, `DeviceKML`); not implemented on `DeviceFaer`, `DeviceCuda`, `DeviceHip`, or `DeviceCpuSerial`." Avoid "BLAS devices" unqualified (Faer is not a BLAS device; CUDA/HIP have BLAS), and avoid "SciPy default is available on all devices".
- **Run-time failures on supported devices** are only the validation failures in §5 and vendor LAPACK failures; there is no form-level refusal (unlike CUDA/HIP `eig` generalized or `svd` `"gesdd"`).
- **Examples/doctests**: `rstsr-linalg-traits` docs use `DeviceOpenBLAS` in the established families (e.g. `L2/docs/lu.md:10-35`, `L2/docs/qr.md:12-34`); `doc_coverage.csv` for `svd` records examples needing a CPU BLAS device (`:59`). `rstsr-linalg-traits/tests/doc_draft.rs:1` is `#![cfg(feature = "faer")]`; at HEAD its module list has no `schur`, and the writer's untracked `rstsr-linalg-traits/tests/doc_draft/schur.rs` (in progress) targets `DeviceOpenBLAS` (`:1-6`). Any `schur` doc example must use `DeviceOpenBLAS` (or another CPU BLAS device enabled in the doctest run), **not** `DeviceFaer`/`DeviceCpu`; the `rstsr` dev-dependency enables `openblas` (`rstsr-linalg-traits/Cargo.toml:24`). The writer must also add `mod schur;` to `tests/doc_draft.rs` if the doc_draft test is to run; at the snapshot `rstsr-linalg-traits/tests/doc_draft.rs` had not been modified (`git status` showed it clean).
- **Docs must not link `schur` from `DeviceFaer`/CUDA/HIP as if implemented there**; cross-family links (e.g. to `SchurResult`, `QrResult`) are fine. The family is a SciPy extension, not Array API/NumPy (`rstsr/src/docs/array_api_standard_extension.md:70-74`).

### 6.4 Evidence of absence (for reviewers)

- Faer: `L2/faer_impl/` contains `eig.rs`, `eigvals.rs`, `svd.rs`, `svdvals.rs`, `matrix_rank.rs`, `pinv.rs` and no `schur.rs` or `lstsq.rs`; the `faer_impl/mod.rs` list matches.
- CUDA: `CUDA/src/linalg/func_impl/` has 26 entries, no `schur.rs` (`CUDA/src/linalg/doc.md:479-486`); `CUDA/src/lib.rs:224-228` explains why; the linalg entry parity ratchet lists `("schur.rs", "declared absent: no Schur decomposition on the device")` (`ENTRY/test_path_parity.rs:110`) and the statement-parity ratchet names `schur` among the CPU-only routines (`ENTRY/test_statement_parity.rs:47-51`). CUDA's test module `crates-device/rstsr-cuda/tests/linalg_func/func_f64/mod.rs` is a real file (not a symlink) without `mod schur`.
- HIP: `crates-device/rstsr-hip/src/linalg` is a relative symlink to `../../rstsr-cuda/src/linalg` (verified with `readlink`); `HIP/support.md:91-94` states the one-to-one port; HIP's test `func_f64/mod.rs` also omits `schur`.
- `DeviceCpuSerial`: no `SchurAPI` impl anywhere; the only impls of the eight families on `DeviceCpuSerial` are none (grep for `for DeviceCpuSerial` across the eight families' impl files finds no matches; see §10.1).

---

## 7. Numerical conventions, guarantees, and non-uniqueness

### 7.1 Real input: real Schur form

For `f32`/`f64` input, RSTSR calls `?GEES` with `JOBVS='V'`, `SORT='N'` and returns real `t` and `z` (`L2/blas_impl/schur.rs:10-11`; `BT/lapack_eig/gees.rs:35-37, 78-80`; `crates-device/rstsr-openblas/src/driver_impl/lapack/eig/gees.rs:17, 43-61`). Guarantees (from LAPACK `dgees.f:41-60, 130-151`, restated in the RSTSR module doc `L2/blas_impl/schur.rs:4-10`):

- `T` is upper quasi-triangular: entries below the first subdiagonal are zero; the diagonal consists of 1×1 blocks and 2×2 blocks; a 2×2 block is standardized as `[[a, b], [c, a]]` with `b*c < 0` (so its eigenvalues are `a ± i√(-b·c)`). `dlanv2.f:37-47` defines the standard form; `dgees.f:53-59` documents it.
- `Z` is real orthogonal: `Zᵀ Z = I` (LAPACK returns `VS` orthogonal; `dgees.f:144-151`).
- `A = Z T Zᵀ` (`dgees.f:44-48`; module doc `L2/blas_impl/schur.rs:4-5`).
- Entries of `T` below the subdiagonal: the tests assert exact zero (`SHARED/func_f64/schur.rs:53-56`), and the GEES driver's real relation helper checks `T[i,j] == 0` for `i > j+1` (separate driver helper). The docs can say "zero below the first subdiagonal"; exact bitwise zero is a LAPACK-side property confirmed by the tests for these fixtures, not an RSTSR post-processing step (RSTSR copies `T` verbatim from LAPACK, `L2/ref_impl_blas.rs:627-629`).
- A 2×2 block may be rotated/transposed into the standard form; the chosen representative is not unique (`dlanv2.f` picks one). `T`'s block order is whatever the QR iteration produced.

**Eigenvalues from real `T`:** for each block, 1×1 `[a]` → `a`; 2×2 `[a b; c a]` with `b*c < 0` → `a ± i√(-b·c)`. The printed formula `a ± i√(b*c)` is wrong for the sign; use `a ± i√(-b·c)` or "eigenvalues `a ± i√(|b·c|)`". The test helper `spectrum_from_real_t` (`SHARED/func_f64/schur.rs:7-26`) implements: `if j+1 < n && t[j+1,j] != 0` → pair `a ± i√(-b*c)` with `b = t[j,j+1]`, `c = t[j+1,j]`; else real `t[j,j]`. The driver's `gees.rs` has a parallel helper in its tests (`BT/blas_tests_impl/driver_impl/f64/gees.rs:19-38`). RSTSR's own GEES `w` (computed by the driver from LAPACK's `WR`/`WI`) is discarded by `schur`, so users must reconstruct the spectrum from `T` if they need it.

### 7.2 Complex input: complex Schur form

For `c32`/`c64` input, RSTSR calls `?ZGEES` with `JOBVS='V'`, `SORT='N'` and returns complex `t` and `z` (`zgees.f:44-53`; module doc `L2/blas_impl/schur.rs:9-10`):

- `T` is upper triangular; strictly lower entries are zero (test asserts exact zero, `SHARED/func_c64/schur.rs:40-44`).
- `Z` is unitary: `Zᴴ Z = I` (`zgees.f:122`).
- `A = Z T Zᴴ` (`zgees.f:44-48`; module doc `L2/blas_impl/schur.rs:1-5`).
- `diag(T)` is the spectrum; the c64 test compares `t.view().diag()` (rounded to 1e-10? no: `mapv(|x| ...)`; see test) sorted with `eigvals` sorted within `1e-8` (`SHARED/func_c64/schur.rs:68-76`).
- No 2×2 blocks and no real-conjugate structure in the complex form; conjugate pairs of a real matrix become separate triangular entries in the complex form, and their order follow LAPACK's output.

### 7.3 What is *not* guaranteed: ordering and non-uniqueness

- **No ordering guarantee.** RSTSR never sorts (`SORT='N'`; `SDIM` is not read). LAPACK's `dgees.f`/`zgees.f` output order is that of the QR algorithm; for real input, complex-conjugate pairs come out consecutively with the positive imaginary part first in `WR`/`WI` (`dgees.f:130-143`; tested on the driver side for a 2×2 pair and computed from `T` in `SHARED/func_f64/schur.rs:109-123`). The c64 test sorts eigenvalues before comparing to `eigvals` (`SHARED/func_c64/schur.rs:68-74`), explicitly acknowledging order differences. SciPy with `sort=None` also returns unsorted factors in LAPACK's order (`_decomp_schur.py:65-82, 205-229`), so RSTSR matches SciPy's *default* behavior; SciPy's `sort='lhp'/'rhp'/'iuc'/'ouc'` or a callable is not available in RSTSR.
- **`T` is not unique.** Any permutation of the diagonal blocks (with the corresponding orthogonal/unitary transformation) is a valid Schur form; similarity by diagonal unitary/phase scalings changes `Z`'s phases and `T`'s off-diagonals; rotation inside a 2×2 block can alter the standardized representative while preserving the pair of eigenvalues.
- **`Z` is not unique.** Signs of real columns, phases of complex columns, and rotations among equal-eigenvalue subspaces are free; even `1×1` trivial cases have sign/phase freedom. The tests only check orthogonality/unitarity and reconstruction, not sign conventions (`SHARED/func_f64/schur.rs:38-71`; c64 `:21-45`).
- **The order/identity of 2×2 blocks can differ** between LAPACK vendors/builds and even between paths (e.g. a real 2×2 block could be split differently if a different algorithm orders things); LAPACK only promises a standardized real Schur form.
- **`T`/`Z` entrywise equality across devices/builds is not promised.** The 128×128 f64/c64 tests deliberately pin only the *spectrum* fingerprint and comment that the factor fingerprint is not portable across builds (`SHARED/func_f64/schur.rs:76-85`; `SHARED/func_c64/schur.rs:57-65`); the driver test repeats this for the 1024 GEES run (`BT/blas_tests_impl/driver_impl/f64/gees.rs:1-4, 155-177`). A change in LAPACK version, BLAS derivative, threading, or device order can change `T`/`Z` while keeping the invariants.
- **What the existing pins actually are:**
  - f64 3×3 SciPy docstring example: `T`/`Z` fingerprints `5.3445529165032655` / `-0.11951807934842779` match SciPy's for that example (`SHARED/func_f64/schur.rs:87-103`; `func_validation_f64.py:615-621`; SciPy docstring factors `_decomp_schur.py:122-131`). This is evidence of close agreement for one small real example, not a uniqueness promise.
  - f64 128×128: spectrum fingerprints `re = 6.778490790868409`, `|im| = 11.875732647594008` (`SHARED/func_f64/schur.rs:76-85`; SciPy golden `func_validation_f64.py:957-971`).
  - c64 128×128: diagonal fingerprints `|w| = 16.678222920881478`, `re = 5.307330133498439`, `im = 10.527929101732498` (`SHARED/func_c64/schur.rs:57-65`; `func_validation_c64.py:861-867`).
  - GEES driver 1024: spectrum fingerprints `re = -36.38065213199079`, `im = -19.62391280169458` (`BT/blas_tests_impl/driver_impl/f64/gees.rs:155-177`; `func_validation_f64.py:592-609`).
  - The fingerprint function is a position-weighted cosine/linspace dot product (`rstsr-core/src/dev_utilities/mod.rs:48-67`); it is build-portable for spectra and used as a cheap checksum, not as an entrywise comparison.
- **Same-backend order/layout parity is separately tested (GEES level).** The GEES layout matrix test runs every layout case (f-/c-contig, padded, non-contig) under both `RowMajor` and `ColMajor` device orders, for `n ∈ {1,2,3,5,6}`, and asserts the returned `T`, `Z`, `w` match the reference run on a ColMajor device within `ATOL = 1e-10` (`BT/blas_tests_impl/driver_impl/f64/gees.rs:11, 282-352`, factor loop `:68-110`). Because the RowMajor bridge and the column-major device feed LAPACK the same logical column-major matrix (`crates-device/rstsr-openblas/src/driver_impl/lapack/eig/gees.rs:43-154`), the factors agree on a fixed backend for these fixtures. This supports saying "the caller's storage layout/device order does not change the result on a fixed build for typical inputs", while still not promising cross-build entrywise equality. (The public `schur` f64/c64 stack test also asserts per-slice equality, `1e-13`, between stacked and separate 2-D calls: `SHARED/func_f64/schur.rs:151-179`.)

### 7.4 How users should compare two Schur decompositions

Recommended invariants (all directly implied by LAPACK's guarantees and mirrored in RSTSR tests):

1. `T` shape/type equals input shape/type; `Z` same; for real: zero entries with `i > j+1`; for complex: zero entries with `i > j`.
2. Reconstruction: `‖A − Z T Zᵀ‖` (real) or `‖A − Z T Zᴴ‖` (complex) small relative to `‖A‖` (tests use 1e-11 absolute on 128×128/3×3 fixtures; `SHARED/func_f64/schur.rs:38-41, 101`; c64 `:21-24`).
3. Orthogonality: `‖Zᵀ Z − I‖` (real) or `‖Zᴴ Z − I‖` (complex) small (tests use 1e-12; f64 `:40-42`; c64 `:25-27`).
4. Real standard form: for each 2×2 block at `(j, j+1)`, `T[j,j] ≈ T[j+1,j+1]` (tests `1e-10`) and `T[j,j+1]*T[j+1,j] < 0` (strict sign check; f64 `:58-67`); block locations detected by `T[j+1,j] != 0`.
5. Spectrum: extract from `T` (1×1/2×2 for real, diagonal for complex), sort both spectra by (real, imaginary), compare as a multiset within a dtype-appropriate tolerance (c64 test uses `1e-8` against `eigvals`; `SHARED/func_c64/schur.rs:68-76`).
6. Do **not** require `T`/`Z` equality across builds/devices; do not require input order preservation (no sort); do not assume `Z`'s sign/phase or block order.

### 7.5 Dtype and tolerance notes

- The tests' 1e-11/1e-12/1e-13/1e-14 thresholds are f64/c64 values; no f32/c32 tests exist. Docs should avoid presenting these as universal tolerances; describe them as "on the order of machine precision relative to the matrix norm" or leave exact numbers to examples.
- The 128×128 tests use matrices generated from `get_vec('a')` (a deterministic data vector), and the 3×3 example is SciPy's docstring matrix `[[0, 2, 2], [0, 1, 2], [1, 0, 1]]` (`SHARED/func_f64/schur.rs:88-94`; SciPy `_decomp_schur.py:120-131`).
- The GEES driver's `w` (spectrum) is the LAPACK `WR`/`WI` (real) or `W` (complex) converted to `Complex<T::Real>`; it is not returned by `schur` (`L2/ref_impl_blas.rs:622`).
- `T` and `Z` are produced in the device's default memory order. For RowMajor, `T` is row-major in the returned tensor, which means the *matrix entries* still follow the row/column convention of the logical matrix; the GEES bridge handles the column-major LAPACK layout (`crates-device/rstsr-openblas/src/driver_impl/lapack/eig/gees.rs:63-154`). Docs should state the logical `T`/`Z` definitions and note the layout only via "returned tensors are in the device's default order" (§4).

### 7.6 Edge numerics summary

| Input | Behaviour |
|---|---|
| `0×0` slice, empty batch | empty outputs, no driver (§3.2) |
| `1×1` | normal GEES call; `T = [a]`, `Z = [±1]` (derived; GEES layout test covers n=1 at driver level) |
| singular matrix | no error from RSTSR; LAPACK returns its Schur form (derived; no test) |
| symmetric/Hermitian | general `?GEES` path, no diagonal promise (derived; no test) |
| NaN/Inf | no RSTSR check; vendor-dependent; not promised (derived; no test) |
| repeated/defective eigenvalues | vendor-dependent block structure; convergence failure → `InvalidValue("Lapack GEES (info = i)")` |
| `f32`/`c32` | same code, `sgees`/`cgees`; no conformance tests |

---

## 8. Reference counterparts and provable differences

### 8.1 Reference versions

- **SciPy** `~/Git-Others/scipy`, commit `dcd143708cd1229024e659dad3e2f6449e9f20d9` (`v0.17pre-24605-gdcd143708c`), file `scipy/linalg/_decomp_schur.py` (247 lines).
- **NumPy** `~/Git-Others/numpy`, commit `48fecee5453aa1d31e6b79dcb3969dc1a6d1a891` (tag `v2.5.2`).
- **LAPACK** `~/Git-Others/lapack`, commit `6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca` (`v3.12.1`); `SRC/dgees.f`, `SRC/zgees.f`, `SRC/dlanv2.f`.
- **Array API** `~/Git-Others/array-api`, commit `ff497ed83220372eb689a4fb0878c831470f93bc` (`2023.12-103-gff497ed8`); no `schur` entry.
- **faer** `0.24.4` registry source.
- **RSTSR's own SciPy-extension doc**: `rstsr/src/docs/array_api_standard_extension.md:70-74`.

### 8.2 SciPy `scipy.linalg.schur` → RSTSR `rt::linalg::schur`

SciPy signature (`_decomp_schur.py:23-33`): `schur(a, output='real', lwork=_NoValue, overwrite_a=False, sort=None, check_finite=True)`; the decorators at `:28-31` apply over trailing batch axes (`_apply_over_batch(('a',2), ...)`; `~/Git-Others/scipy/scipy/_lib/_util.py:1228-1268`) with `zero_size_fill=0.0`, and mark it CPU-only/`jax_jit=False`/`allow_dask_compute=True`.

| SciPy aspect | SciPy behaviour (`_decomp_schur.py`) | RSTSR `schur` | Evidence |
|---|---|---|---|
| call form | `schur(a, output=..., lwork=..., overwrite_a=..., sort=..., check_finite=...)` | `schur(a)` only | `L2/blas_impl/schur.rs:72-93`; `L2/docs/schur.md` absent |
| `output` | `'real'` (default) or `'complex'`; ignored for complex input; real input with `'complex'` casts to complex and returns complex `T`, `Z` | no `output`; real input always returns the real form, complex always complex | `:32-33, 50-54, 160-161, 182-186`; RSTSR real/complex forms `L2/blas_impl/schur.rs:4-11` |
| `lwork` | size hint; deprecated since SciPy 2.0, warns if given | no workspace argument; driver chooses workspace | `:55-60, 171-179`; `BT/lapack_eig/gees.rs:7-24` |
| `overwrite_a` | boolean hint; `overwrite_a or _datacopied(a1, a)`; in-place if allowed | deterministic ownership by spelling/layout (§2); no `overwrite_a` argument | `:62-64, 198`; `L2/blas_impl/schur.rs:52`; `rstsr-core/src/tensor/tensor_mutable.rs:227-247` |
| `sort` | `None` (default) or `'lhp'`, `'rhp'`, `'iuc'`, `'ouc'`, or callable; requires `output='complex'`; maps to LAPACK `SORT='S'`/`'N'` and a selection callback | no sorting; always `SORT='N'` | `:65-82, 205-229, 231-232`; `BT/lapack_eig/gees.rs:5-6`; `crates-device/rstsr-openblas/src/driver_impl/lapack/eig/gees.rs:17` |
| `check_finite` | default `True`; checks finite input and raises `ValueError` | no finite check | `:83-86, 162-165`; no check in `L2/blas_impl/schur.rs:38-68` |
| returns | `(T, Z)` or `(T, Z, sdim)` when sorted; `T`/`Z` arrays; batch axes leading | `SchurResult { t, z, sdim }`; `sdim` always `None`; conversions to `(t,z,sdim)` and `(t,z)` | `:88-99, 244-247`; `traits_def.rs (HEAD):1119-1160`; `L2/blas_impl/schur.rs:91` |
| dtype | accepts integer/float/complex; integers cast to long → float; `output='complex'` promotes real | `f32`, `f64`, `c32`, `c64` only; real input stays real; no integer cast | `:166-167, 182-186`; `L2/blas_impl/schur.rs:80-84`; `LapackDriverAPI` impls |
| batch | trailing two axes per slice; leading batch axes broadcast across broadcastable shapes | matrix axes last two (RowMajor) or first two (ColMajor); no broadcasting (single input); output shape == input shape | `:28-31`; `_apply_over_batch`; `L2/stack.rs:3-5`; `L2/blas_impl/schur.rs:46-55` |
| empty inputs | special-cases empty arrays: probes `schur(eye(2, dtype))` for output dtype and returns empty `T`/`Z` (or `(T, Z, 0)` with sort) | `0×0`/empty-batch produce empty outputs without any driver call; dtype is the input's dtype | `:188-196`; `SHARED/func_f64/schur.rs:221-237`; `BT/lapack_eig/gees.rs:60-65` |
| shape validation | `a.ndim != 2` or non-square → `ValueError('expected square matrix')` | ndim < 2 → `InvalidLayout`; non-square → `InvalidLayout` with `schur: the matrix must be square, got {n}x{m}` | `:168-169`; `L2/stack.rs:43`; `L2/blas_impl/schur.rs:50` |
| LAPACK failure | `info < 0` → `ValueError`; `info > 0` → `LinAlgError("Schur form not found. Possibly ill-conditioned.")`; reorder codes `N+1` → `LinAlgError("Eigenvalues could not be separated for reordering.")`, `N+2` → `LinAlgError("Leading eigenvalues do not satisfy sort condition.")` | `info < 0` → `InvalidValue(internal bug...)`; `info > 0` → `InvalidValue("Lapack GEES (info = i)")`; no reorder codes (`SORT='N'`); anchor panics, `_f` returns `Result` | `:234-242`; `BT/util/util_error.rs:15-33`; `L2/blas_impl/schur.rs:50` |
| eigenvector (`rsf2csf`) helpers | `scipy.linalg.rsf2csf(T, Z, ...)` at `:285` exists | no counterpart in RSTSR | grep; `_decomp_schur.py:285` |
| `eigvals` integration | SciPy's `eigvals` uses `_decomp_schur` internals (`eig`/`eigvals` docs point to `schur` in NumPy too) | RSTSR `eigvals` is a separate LAPACK `?GEEV` entry; `schur` does not call it, and `eigvals` does not call `schur` | `L2/blas_impl/eigvals.rs`; `L2/blas_impl/schur.rs`; NumPy `_linalg.py:1408,1431-1433` |

### 8.3 Other reference surfaces

- **NumPy v2.5.2 has no `numpy.linalg.schur`.** The linalg module exports no `schur`; the only occurrences in `numpy/linalg/` are two docstring pointers in `eig`: "The Schur decomposition can be obtained using `scipy.linalg.schur`" (`~/Git-Others/numpy/numpy/linalg/_linalg.py:1408` and `:1431-1433`). Therefore RSTSR's `schur` cannot be described as a NumPy counterpart; the right reference is SciPy, and the Array API has no `schur` either (grep for `schur` in `~/Git-Others/array-api` returns no spec entry). RSTSR's own extension doc says this (`rstsr/src/docs/array_api_standard_extension.md:70-74`).
- **LAPACK** is the direct provider: `?GEES` with `JOBVS='V'`, `SORT='N'`; no RSTSR-side reordering, no `?HSEIN`, no `?TRSEN`. The RSTSR real/complex forms and normalization match `DGEES`/`ZGEES` (`dgees.f:41-60, 130-151`; `zgees.f:44-53, 122`).
- **faer 0.24.4**: Schur machinery exists only as internal/hidden implementation detail: `faer::linalg::evd::schur` (`real_schur.rs`, `complex_schur.rs`, `mod.rs`) is under `#[doc(hidden)] pub mod schur;` and `pub use schur::SchurParams` in `faer::linalg::evd` (`faer-0.24.4/src/linalg/evd/mod.rs:23-26`); faer's `eig` uses it internally (`faer-0.24.4/src/operator/eigen/mod.rs`), but there is no public high-level `schur` function in faer and RSTSR has no Faer `SchurAPI` impl. So no faer-based docs example or fallback is possible.
- **Existing RSTSR mentions** are consistent on the model/scope: `rstsr/src/docs/array_api_standard_extension.md:70-74` ("SciPy `schur` with its default `output` and no `sort`; CPU BLAS devices only"); `rstsr/src/docs/cheatsheet_linalg.md:100-116` ("CPU BLAS devices only: `schur` …"); `book/docs/numpy-cheatsheet.mdx:914` (`scipy.linalg.schur(a)` ↔ `rt::linalg::schur(&a)`, `SchurResult { t, z, sdim }`, sdim always None, no output/sort). Note the book row writes `A = z t zᴴ` without distinguishing the real case's `A = z t zᵀ`; for real input `Zᴴ = Zᵀ`, so it is true but less precise.

### 8.4 How the SciPy golden numbers were produced (evidence of provenance)

`rstsr-linalg-traits/tests/tracking/` contains Python scripts that call NumPy/SciPy and print the values embedded in the Rust tests:

- `func_validation_f64.py:592-621`: 1024 GEES spectrum fingerprints (`re = -36.38065213199079`, `im = -19.62391280169458`) and the 3×3 SciPy docstring example's `T`/`Z` fingerprints (`5.3445529165032655`, `-0.11951807934842779`), plus `‖A − Z T Zᵀ‖`.
- `func_validation_f64.py:957-971`: 128×128 `schur` spectrum fingerprints (`6.778490790868409`, `11.875732647594008`).
- `func_validation_c64.py:656-664`: 1024 complex GEES fingerprints; `:861-867`: 128×128 `schur` diagonal fingerprints (`16.678222920881478`, `5.307330133498439`, `10.527929101732498`).

These scripts are the provenance for the golden values in `SHARED/func_f64/schur.rs:76-105`, `SHARED/func_c64/schur.rs:57-65`, and the driver GEES test. The 3×3 example is literally SciPy's documented example (`_decomp_schur.py:120-131`).

### 8.5 Wording cautions for the writer

1. **`A = Z T Zᴴ` vs `A = Z T Zᵀ`:** state both: real input → `A = Z T Zᵀ` with real orthogonal `Z`; complex input → `A = Z T Zᴴ` with unitary `Z`. The module doc does both (`L2/blas_impl/schur.rs:1-11`); the extension doc and book use only `Zᴴ`.
2. **"Eigenvalues on the diagonal":** qualify the real form: 1×1 blocks give diagonal eigenvalues; 2×2 blocks `[a b; c a]` with `b*c < 0` give `a ± i√(-b·c)`. `diag(T)` is the spectrum only in the complex form.
3. **`sdim`:** always `None`; no sorting form; `SchurResult` is generic in `Sdim` but no current call produces `Some`; the 3-tuple conversion is only a cargo-cult of SciPy's `sort` return; `(t, z)` sets `None` only for `Option<usize>`.
4. **`output`:** real input always returns the real form; there is no way to request SciPy's `output='complex'` for a real input.
5. **Input ownership:** state the deterministic rule of §2; do not call `overwrite_a` a hint. Emphasize "off-order mutable input is left untouched", and mention the mutable in-place spelling is `a.view_mut()` (by value), not `&mut a`.
6. **Errors:** state that `schur` panics and `schur_f` returns `Result`; errors are `InvalidLayout` for shape and `InvalidValue`/`MemoryError` from LAPACK. Don't claim `LinAlgError`; don't promise exact full messages (use the key text).
7. **Non-finite:** do not claim finite validation; SciPy's `check_finite` has no counterpart.
8. **Device scope:** six CPU BLAS only; not Faer/CUDA/HIP/CpuSerial; SciPy's `output`/`sort` are absent *for all devices*, not device-dependent.
9. **Order:** explain matrix axes depend on the device's default order (last-two RowMajor, first-two ColMajor), output shape equals input shape, and inputs are not required to be contiguous; a 3-D `[3,5,5]` example is RowMajor, `[5,5,3]` is ColMajor.
10. **Docs placement:** attach `src/docs/schur.md` via the table-3 `docs` cell at `traits_def.rs` row 168 (currently `[]`); give minimal inline text to the trait row 62 and `_f` row 117 (pattern in `traits_def.rs (HEAD):8-23`); revise the `SchurResult` doc at the region anchored by `/* #region schur */` (HEAD `1117-1162`) for fields, conversions, order, and family links; do not rely on `blas_impl/schur.rs`'s module doc being rendered (it is per-device internal; `L2/lib.rs:1-11` does not include `blas_impl` as a module).

---

## 9. Existing tests evidencing behaviour

### 9.1 Test files and wiring

All tracked tracked-tree schur tests are shared between the six CPU BLAS devices:

| File | Role | Wiring |
|---|---|---|
| `SHARED/func_f64/schur.rs` (247 lines) | f64 conformance, layout/stack, ownership, zero-size, ndim errors | symlinked as `crates-device/rstsr-<dev>/tests/linalg_func/func_f64/schur.rs` in all six CPU devices; `pub mod schur;` at `SHARED/func_f64/mod.rs:45` (the device `func_f64/mod.rs` is a symlink to the shared mod) |
| `SHARED/func_c64/schur.rs` (209 lines) | c64 conformance, relations, ownership, zero-size, ndim errors | symlinked in all six; `pub mod schur;` at `SHARED/func_c64/mod.rs:55` |
| `BT/blas_tests_impl/driver_impl/f64/gees.rs` | GEES driver conformance: 1024 spectrum, relations, in-place both orders, layout matrix, vectors off, zero size, non-square | driver test suite for the f64 CPU BLAS devices; runs on all six via the shared `driver_impl` tree |
| `rstsr-linalg-traits/tests/tracking/func_validation_f64.py`, `func_validation_c64.py` | SciPy golden-generation scripts (above) | tracking scripts, not Rust tests |

CUDA/HIP do **not** have a `schur.rs` test: `crates-device/rstsr-cuda/tests/linalg_func/func_f64/mod.rs` (a real file) and the HIP counterpart omit `mod schur;`; the CUDA/HIP `func_impl/` directories have no `schur.rs`. `tests/doc_draft.rs` at HEAD has no `mod schur`; the writer's `rstsr-linalg-traits/tests/doc_draft/schur.rs` is untracked at the snapshot. No Faer test references `schur` (grep over `test_faer_func` and `faer_impl`).

### 9.2 f64: what is asserted

Helpers: `assert_schur_correct` (shape, `sdim`, `ZᵀZ ≈ I` at 1e-12, `Z T Zᵀ ≈ A` at 1e-11, exact-zero entries below the subdiagonal, 2×2 blocks equal-diagonal within 1e-10 and `b*c < 0`; `SHARED/func_f64/schur.rs:38-71`); `spectrum_from_real_t` (`:7-26`); `fingerprint` imported from `rstsr_core::dev_utilities` (`rstsr-core/src/dev_utilities/mod.rs:48-67`).

| Test (`SHARED/func_f64/schur.rs`) | Inputs / checks |
|---|---|
| `test_schur` `:74-106` | 128×128 real matrix: `t/z` shapes; `sdim == None`; spectrum fingerprint (1e-8); `assert_schur_correct`; then 3×3 SciPy docstring example: `T`/`Z` fingerprints at 1e-8 (values match SciPy; `func_validation_f64.py:615-621`), reconstruct `A = Z T Zᵀ` within 1e-14, `(t,z)` → `SchurResult` → `(t,z)` round trip; `sdim` None |
| `test_schur_relations` `:109-123` | 2×2 rotation-like matrix with eigenvalues `1 ± 2i`: one 2×2 block, `im > 1.9`; 12×12 deterministic matrix: reconstruction/orthogonality/standard-form checks |
| `test_schur_layout_and_stack` `:126-179` | both device orders; C-contig, F-contig and strided 5×5 views; two order configurations; 3×5×5 stack equals three 2-D calls (`t` and `z` within 1e-13); output shape equals input shape |
| `test_schur_owned_inputs` `:182-218` | RowMajor ownership matrix: in-order `TensorMut` destroyed; owned consumed; `&a` untouched; `TensorView` untouched; off-order (F-contig) `TensorMut` untouched |
| `test_schur_zero_size` `:221-237` | `[0,0]`, `[2,0,0]`, `[0,3,3]` zero shapes, `sdim == None` |
| `test_schur_ndim_error` `:239-246` | 1-D → `InvalidLayout`; 3×4 → `InvalidLayout` + `square` |

### 9.3 c64: what is asserted

`assert_schur_correct` (`SHARED/func_c64/schur.rs:21-45`): shapes, `sdim`, `ZᴴZ ≈ I` at 1e-12, `Z T Zᴴ ≈ A` at 1e-11, exact-zero strict lower triangle. `test_schur` `:48-77`: 128×128; diag and fingerprints at 1e-8; compares `diag(T)` sorted against `eigvals` sorted within `1e-8`; `assert_schur_correct`. `test_schur_relations` `:80-85`: 6×6 deterministic matrix. `test_schur_layout_and_stack` `:88-141`: both orders, C/F/strided, 3×5×5 stack parity at 1e-13. `test_schur_owned_inputs` `:144-180`: same five ownership checks with `Z T Zᴴ` reconstruction. `test_schur_zero_size` `:183-198`; `test_schur_ndim_error` `:201-208`.

### 9.4 GEES driver tests (basis for the builder/driver behavior)

- `test_dgees` (`BT/blas_tests_impl/driver_impl/f64/gees.rs:155-178`): 1024 matrix; spectrum fingerprint (matches `func_validation_f64.py:592-609`); `w` matches the spectrum read from `T`; relations.
- `test_dgees_relations` (`:180-206`): conjugate pairs are consecutive in `w` with positive imaginary part first (LAPACK's convention); determinant; relations.
- `test_dgees_in_place` (`:209-233`): owned in-place mutable is destroyed; view untouched; both device orders.
- Layout matrix (`:282-352`): f-/c-contig, padded, non-contig × both device orders × `n ∈ {1,2,3,5,6}`; factor parity with the column-major reference within 1e-10 (`assert_same_factors` at `:68-110`, `ATOL` at `:11`); consumed-buffer identity (`:349`); destroyed content when `n >= 3` (`:351`); padded inputs preserved.
- `test_zgees` (`:235-251`); `vectors(false)` gives no `Z` and identical `T`/`w` (`:252-280`); zero size (`:355-373`); non-square rejection (`:374-385`).
- These driver tests are why the public `schur` path can rely on the GEES builder for empty short-circuit, square re-check, layout conversion, and info mapping. They also demonstrate the GEES-level off-order write-back that the public `schur` path avoids (§2.1).

### 9.5 What is *not* covered (gaps)

- No `f32`/`c32` schur tests (only `f64`/`c64`).
- No `schur` test on `DeviceFaer`, `DeviceCuda`, `DeviceHip`, or `DeviceCpuSerial` (first three are compile-time absent; `DeviceCpuSerial` absent).
- No ColMajor-specific `schur` tests for ownership, zero-size, or ndim errors (the stack test covers ColMajor shapes and values; the ownership/zero/error tests run under the default order). GEES driver tests do cover both orders.
- No test for non-finite inputs, singular inputs, `n = 1`, or a non-converging matrix (`INFO > 0`).
- No test for `(t, z, sdim)` conversion with a non-`Option` `Sdim`, or for constructing `SchurResult` with `Some`; the doc_draft writer's in-progress file exercises the 3-tuple `Some` round trip (untracked).
- No doc test yet for `schur` at HEAD; the writer's `rstsr-linalg-traits/tests/doc_draft/schur.rs` is in progress and not in `tests/doc_draft.rs`.
- No test of the public API through a non-RowMajor-default build (`--features col_major`), nor on a non-OpenBLAS vendor for schur factors (the shared tests run on whichever CPU device crate is under test).
- No `linalg_differences.md` row for `schur` (0 matches in `rstsr-linalg-traits/tests/tracking/linalg_differences.md`), so the differences in §8 are not yet tracked there.

---

## 10. Eight-family device/form availability matrix

### 10.0 Legend and shared evidence

- **Y** = an impl exists and the normal path is implemented; **C** = an impl exists but that form is refused at run time (probe-dependent or always-`UnImplemented`); **—** = no impl, so the call is a compile-time error. No impl for `DeviceCpuSerial` exists for any of the eight families, so its column is `—` throughout and is shown only in the at-a-glance table.
- **CPU ×6** = `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`, `DeviceAccelerate`, `DeviceKML`. All six share the same source files via `src/linalg_auto_impl/<family>.rs -> ../../../../rstsr-linalg-traits/src/blas_impl/<family>.rs`; per-device plumbing evidence is in §10.2. Citations in the CPU cells give the shared source lines, which are identical for all six; the per-device differences are the linked vendor LAPACK (numerical output) and nothing in the Rust call surface.
- **CUDA** = `DeviceCuda`; **HIP** = `DeviceHip` (`pub use crate::device::DeviceCuda as DeviceHip`, `HIP/src/lib.rs:81`). `HIP/src/linalg` is a symlink to `../../rstsr-cuda/src/linalg`, so every `HIP/src/linalg/func_impl/<family>.rs` and `HIP/src/linalg/ref_impl_blas.rs` is literally the CUDA file; CUDA line citations therefore identify the HIP source too. HIP-specific run-time behavior is cited from `HIP/support.md` and `HIP/tests/...`. `HIP/src/linalg` is compiled unconditionally (`HIP/src/lib.rs:56`), as is CUDA's (`CUDA/src/lib.rs:955`).
- **Faer** = `DeviceFaer`; impl sources are `L2/faer_impl/<family>.rs`.
- **Feature gates for all three remote devices:** facade feature `linalg` is required to reach `rt::linalg` (`rstsr/src/prelude.rs:172-177, 239-240`); plus `faer` or `cuda` or `hip` for the device (`rstsr/Cargo.toml:45,64,66`; the `faer` facade feature forwards `rstsr-linalg-traits?/faer`, `rstsr/Cargo.toml:45`; CUDA/HIP device crates always compile their linalg source and always depend on `rstsr-linalg-traits`, `CUDA/Cargo.toml:18`, `HIP/Cargo.toml:19`). CPU ×6 need `linalg` + one of `openblas`/`mkl`/`blis`/`aocl`/`accelerate`/`kml` (`rstsr/Cargo.toml:54-59, 97-105`).
- **Dtypes:** CPU ×6 are limited to `f32`, `f64`, `c32`, `c64` for these families: the impls bound `T: BlasFloat` and the device's `LapackDriverAPI<T>` only covers those four (`L2/blas_impl/schur.rs:80-84`; device `crates-device/rstsr-<dev>/src/driver_impl/mod.rs:18-19` or `:14-15`, §10.2). CUDA/HIP impls bound `T: CudaBlasFloat` / `CudaGeevFloat`; `CudaBlasFloat` is implemented only for `f32`, `f64`, `Complex<f32>`, `Complex<f64>` (`CUDA/src/dtype.rs:262-279`). Faer impls bound `T: ComplexField` (plus `Num` for some entries), i.e. `f32`/`f64`/`c32`/`c64` in practice. No `f16`/`bf16` impls exist for any of the eight. Tests are `f64`/`c64` for most entries, with CUDA/HIP also covering `f32`/`c32` in entry tests (e.g. `CUDA/tests/entry_develop/test_linalg_eig.rs:87-93`).
- **Evidence scope:** this matrix is static source + tracked test reading; no test was executed. Run-time refusal lines are cited where tests exist (`test_linalg_eig.rs`, `test_linalg_entries.rs`), otherwise they are source-derived and listed in §11.

### 10.1 At-a-glance matrix (number of call forms)

Counts are `impl ...API<...>` entry counts (including the `&TensorAny` / `TensorView` / `Tensor` / `TensorMut` spelling variants); the cell lists the semantic forms they cover. Run-time refusals/conditions are marked inside the cell.

| Family | Faer | CPU ×6 | CUDA | HIP | CpuSerial |
|---|---|---|---|---|---|
| `eig` | 1 impl: bare right-only (`L2/faer_impl/eig.rs:107`; module doc `:1-17`) | 16 impls: bare, side (3 spellings), homogeneous, side+homogeneous; and the same 8 for generalized; all Y (`L2/blas_impl/eig.rs:82,113,147,166,185,204,223,242,277,321,369,401,433,465,497,529`) | 16 impls; standard bare/right/none/homogeneous Y only if Xgeev probe passes; left/both and all generalized forms C (`CUDA/src/linalg/func_impl/eig.rs:46…502`; refusal `CUDA/src/linalg/ref_impl_blas.rs:210-215`; probe `CUDA/src/linalg/doc.md:662-667`) | same source; same conditions; HIP dynamic-linking build refuses standard eig/eigvals (`HIP/support.md:753-760`) | — |
| `eigvals` | 1 impl: bare (`L2/faer_impl/eigvals.rs:57`) | 4 impls: bare, homogeneous, generalized, generalized+homogeneous; all Y (`L2/blas_impl/eigvals.rs:60,82,119,155`) | 4 impls; bare/`Homogeneous` Y if Xgeev probe passes; generalized C (`CUDA/src/linalg/func_impl/eigvals.rs:39,61,98,133`; same refusal `CUDA/src/linalg/ref_impl_blas.rs:210-215`) | same source/conditions | — |
| `svd` | 2 impls: bare and `(a, bool)` (`L2/faer_impl/svd.rs:79,104`) | 5 impls: bare (2 spellings), `(a, bool)` (2), `SVDArgs`/`SVDArgs_` (`L2/blas_impl/svd.rs:61,81,106,123,134`) | 5 impls; builder driver defaults/refusals differ (`CUDA/src/linalg/func_impl/svd.rs:67,87,112,129,140`; `CUDA/src/linalg/ref_impl_blas.rs:832-845`) | same source/conditions | — |
| `svdvals` | 1 impl: bare (`L2/faer_impl/svdvals.rs:44`) | 4 impls: bare (2 spellings), `SVDArgs`/`SVDArgs_` (`L2/blas_impl/svdvals.rs:46,63,81,92`) | 4 impls; builder requires `full_matrices(None)`; driver defaults/refusals differ (`CUDA/src/linalg/func_impl/svdvals.rs:52,69,87,98`) | same source/conditions | — |
| `lstsq` | — (no impl; `L2/faer_impl/` has no `lstsq.rs`) | 2 impls × 16 input-kind combos (`L2/blas_impl/lstsq.rs:147,187`; combos `:130-145,170-185`) | 2 impls × 16 combos; composite thin-GESVD + matmul, not GELSD (`CUDA/src/linalg/func_impl/lstsq.rs:160,200`; `CUDA/src/linalg/doc.md:490-493,565-586`) | same source/composite (`HIP/support.md:773-818`) | — |
| `matrix_rank` | 2 impls: bare, `(a, rtol)` (`L2/faer_impl/matrix_rank.rs:99,124`) | 2 impls (`L2/blas_impl/matrix_rank.rs:99,117`) | 2 impls (`CUDA/src/linalg/func_impl/matrix_rank.rs:118,137`) | same source | — |
| `pinv` | 3 impls: bare, `(a, atol, rtol)`, `(a, PinvRtol)` (`L2/faer_impl/pinv.rs:159,179,199`) | 4 impls: bare (2), `(a, atol, rtol)` (2) (`L2/blas_impl/pinv.rs:56,73,95,115`); **no** `(a, rtol)` | 4 impls: bare (2), `(a, atol, rtol)` (2) (`CUDA/src/linalg/func_impl/pinv.rs:68,85,107,127`); **no** `(a, rtol)` | same source; **no** `(a, rtol)` | — |
| `schur` | — | 1 impl × 4 input spellings, all Y (`L2/blas_impl/schur.rs:72-93`) | — (no `CUDA/src/linalg/func_impl/schur.rs`; `CUDA/src/lib.rs:224-228`) | — (symlinked tree) | — |

### 10.2 Per-device plumbing evidence

CPU BLAS devices (all six run the same `L2/blas_impl/*.rs` sources):

| Device | `linalg_auto_impl` gate | Device `linalg` feature | `LapackDriverAPI` impl (four scalars) | Per-device GEES driver (for `schur`) |
|---|---|---|---|---|
| `DeviceOpenBLAS` | `crates-device/rstsr-openblas/src/lib.rs:14-15` | `crates-device/rstsr-openblas/Cargo.toml:38` | `crates-device/rstsr-openblas/src/driver_impl/mod.rs:18-19` | `crates-device/rstsr-openblas/src/driver_impl/lapack/eig/gees.rs:17` |
| `DeviceMKL` | `crates-device/rstsr-mkl/src/lib.rs:14-15` | `crates-device/rstsr-mkl/Cargo.toml:35` | `crates-device/rstsr-mkl/src/driver_impl/mod.rs:18-19` | `crates-device/rstsr-mkl/src/driver_impl/lapack/eig/gees.rs:17` |
| `DeviceBLIS` | `crates-device/rstsr-blis/src/lib.rs:14-15` | `crates-device/rstsr-blis/Cargo.toml:35` | `crates-device/rstsr-blis/src/driver_impl/mod.rs:14-15` | `crates-device/rstsr-blis/src/driver_impl/lapack/eig/gees.rs:17` |
| `DeviceAOCL` | `crates-device/rstsr-aocl/src/lib.rs:14-15` | `crates-device/rstsr-aocl/Cargo.toml:35` | `crates-device/rstsr-aocl/src/driver_impl/mod.rs:14-15` | `crates-device/rstsr-aocl/src/driver_impl/lapack/eig/gees.rs:17` |
| `DeviceAccelerate` | `crates-device/rstsr-accelerate/src/lib.rs:14-15` | `crates-device/rstsr-accelerate/Cargo.toml:35` | `crates-device/rstsr-accelerate/src/driver_impl/mod.rs:14-15` | `crates-device/rstsr-accelerate/src/driver_impl/lapack/eig/gees.rs:17` |
| `DeviceKML` | `crates-device/rstsr-kml/src/lib.rs:14-15` | `crates-device/rstsr-kml/Cargo.toml:35` | `crates-device/rstsr-kml/src/driver_impl/mod.rs:14-15` | `crates-device/rstsr-kml/src/driver_impl/lapack/eig/gees.rs:17` |

- The eight shared impl files are symlinked into every CPU device under `src/linalg_auto_impl/`: `eig.rs`, `eigvals.rs`, `svd.rs`, `svdvals.rs`, `lstsq.rs`, `matrix_rank.rs`, `pinv.rs`, `schur.rs`; each device's `src/linalg_auto_impl/mod.rs` declares them (e.g. `crates-device/rstsr-openblas/src/linalg_auto_impl/mod.rs:20-27`, `pub mod schur;` at `:26`). Verified for all six devices; the symlink target is `../../../../rstsr-linalg-traits/src/blas_impl/<name>.rs`.
- `LapackDriverAPI<T>` is implemented for exactly `f32`, `f64`, `Complex<f32>`, `Complex<f64>` in every device's `driver_impl/mod.rs` (the impl line is `18-19` on OpenBLAS/MKL and `14-15` on BLIS/AOCL/Accelerate/KML, followed by four impl lines).
- `schur`'s GEES driver exists in all six device crates with `const SORT: char = 'N'` at line 17 (e.g. `crates-device/rstsr-openblas/src/driver_impl/lapack/eig/gees.rs:15-17`), so there is no device where `schur` lacks a driver.
- Faer: `L2/faer_impl/{eig,eigvals,svd,svdvals,matrix_rank,pinv}.rs`; no `lstsq.rs`, no `schur.rs`. `DeviceFaer` exists only with `rstsr-core/faer` (`rstsr-core/src/lib.rs:38-39`); `L2/lib.rs:10-11` gates `pub mod faer_impl` on `feature = "faer"`; `rstsr-linalg-traits/Cargo.toml:28-29` defines `faer = ["rstsr-core/faer", "dep:faer", "dep:faer-ext"]`; the facade `faer` feature forwards `rstsr-linalg-traits?/faer` (`rstsr/Cargo.toml:45`).
- CUDA: `CUDA/src/linalg/func_impl/{eig,eigvals,svd,svdvals,lstsq,matrix_rank,pinv}.rs`; no `schur.rs`; `CUDA/linalg` is unconditional (`CUDA/src/lib.rs:955`) and the crate always depends on `rstsr-linalg-traits` (`CUDA/Cargo.toml:18`). CUDA's own linalg docs enumerate the 26 entries and exclude `schur` (`CUDA/src/linalg/doc.md:479-486`); `CUDA/src/lib.rs:224-228` states the scope gap and that cuSOLVER has no Schur form.
- HIP: `HIP/src/linalg -> ../../rstsr-cuda/src/linalg`; `HIP/src/lib.rs:56,81`; `HIP/Cargo.toml:19`; supported surface is the CUDA surface one-to-one (`HIP/support.md:91-94`).
- `DeviceCpuSerial`: no impl of any of the eight traits in the workspace; all eight impl lists use `DeviceBLAS` (CPU BLAS) or `DeviceFaer` or `DeviceCuda`/`DeviceHip`. The `qr` docs already state this device family is absent for a same-tier entry (`L2/docs/qr.md:59-62`).

### 10.3 `eig`

Call forms: standard `eig(a)`, `(a, side)` with `EigSide`/`&str`/`FlagSide`, and the `Homogeneous` variants; generalized `(a, b)` with optional side and/or `Homogeneous`. `EigSide` is `None`/`Left`/`Right`/`Both` with `Right` the default; strings are `"none"`, `"left"`, `"right"`, `"both"`, and anything else is `InvalidValue("invalid eig side '{s}'")` (`traits_def.rs (HEAD):281-316`; `FlagSide` is `L`/`R` at `rstsr-common/src/flags.rs:226-233`). The bare form is `(a, EigSide::Right)` (`L2/blas_impl/eig.rs:147-155`). `Homogeneous` is the marker struct at `traits_def.rs (HEAD):346-363`; `EigResult` at `(HEAD):211` (fields `eigenvalues`, `left`, `right`). Eigenvalues are complex `Complex<T::Real>` with dim `D::SmallerOne` for the plain form; for `Homogeneous` the spectrum has shape `(batch, 2, n)`, i.e. dim `D` (`L2/blas_impl/eig.rs:88-98, 120-124`; `L2/ref_impl_blas.rs:340`). Vectors use `D`.

| Form | Faer | CPU ×6 | CUDA | HIP | CpuSerial | Evidence |
|---|---|---|---|---|---|---|
| `eig(a)` (bare, right vectors) | Y (right only) | Y | Y, probe-dependent | Y, probe-dependent; HIP dynamic-linking refuses | — | Faer `L2/faer_impl/eig.rs:107`, doc `:1-17`; CPU `L2/blas_impl/eig.rs:147`; CUDA `CUDA/src/linalg/func_impl/eig.rs:111`; probe `cuda/tests/linalg_func/func_f64/mod.rs:93-98`, `CUDA/src/linalg/doc.md:662-667`, `CUDA/src/driver_impl/cusolver/eig/xgeev.rs:355-358`; HIP `HIP/support.md:753-760`, `hip/tests/linalg_func/func_f64/mod.rs:94-97` |
| standard `eig((a, side))`, side right or none (`EigSide::Right/None`, `"right"/"none"`, `FlagSide::R`) | — | Y | Y, probe-dependent | Y, probe-dependent | — | CPU `L2/blas_impl/eig.rs:82` (`EigSide`), `:166` (`&str`), `:185` (`FlagSide`); CUDA `CUDA/src/linalg/func_impl/eig.rs:46,131,151`; Faer has no side forms (`L2/faer_impl/eig.rs:1-17` only bare) |
| standard `eig((a, side))`, side left or both (`EigSide::Left/Both`, `"left"/"both"`, `FlagSide::L`) | — | Y (GEEV computes the requested blocks) | **C**: compile-time impl exists, run-time `UnImplemented` before conversion/shape checks | **C**: same | — | CPU `L2/blas_impl/eig.rs:82,166,185` + `L2/ref_impl_blas.rs:384-404` (`left`/`right` derived from `side` at `:399`); CUDA impls `CUDA/src/linalg/func_impl/eig.rs:46,131,151` + refusal `CUDA/src/linalg/ref_impl_blas.rs:210-215`; tests `ENTRY/test_linalg_eig.rs:77-82,105-110` (including empty input); HIP `HIP/support.md:759-760`; Faer absent |
| standard + `Homogeneous`, side none/right (`(a, Homogeneous)`, `(a, side, Homogeneous)`, `(a, side_str, Homogeneous)`, `(a, FlagSide, Homogeneous)`) | — | Y | Y for none/right if probe passes; `beta = 1` | Y for none/right; `beta = 1` | — | CPU `L2/blas_impl/eig.rs:204,223,242`; CPU beta fill `L2/ref_impl_blas.rs:463-475`; CUDA `CUDA/src/linalg/func_impl/eig.rs:171,191,211`; beta fill `CUDA/src/linalg/ref_impl_blas.rs:246-250`; CUDA doc `:668-669` |
| standard + `Homogeneous`, side left/both | — | Y | **C** (`UnImplemented`) | **C** (`UnImplemented`) | — | CUDA refusal `CUDA/src/linalg/ref_impl_blas.rs:210-215`; HIP `HIP/support.md:759-760` |
| generalized `(a, b)` and with side / `Homogeneous` (`(a,b)`, `(a,b,EigSide)`, `(a,b,&str)`, `(a,b,FlagSide)`, `(a,b,Homogeneous)`, `(a,b,EigSide,Homogeneous)`, `(a,b,&str,Homogeneous)`, `(a,b,FlagSide,Homogeneous)`) | — | Y (QZ via `GGEV`) | **C**: impls compile, all run-time `UnImplemented` | **C**: same | — | CPU `L2/blas_impl/eig.rs:277,321,369,401,433,465,497,529`; CPU `ref_impl_eig_generalized_simple_f` `L2/ref_impl_blas.rs:217-247` (GGEV); CUDA `CUDA/src/linalg/func_impl/eig.rs:247,290,337,370,403,436,469,502`; refusal `CUDA/src/linalg/ref_impl_blas.rs:210-215`; tests `ENTRY/test_linalg_eig.rs:77-82,105-110`; HIP `HIP/support.md:759-760` |

Run-time notes:

- CUDA/HIP refusal is `UnImplemented` (`RSTSRError::UnImplemented`) with text `"{entry}: generalized and left/both-sided problems are not implemented on {BACKEND}"`, where `entry` is `"eig"` and `BACKEND` is the backend name (`CUDA/src/linalg/ref_impl_blas.rs:210-215`); it runs **before** input conversion and before ndim/square validation, so even empty or malformed inputs with `b`/left/both are refused first (explicitly documented `CUDA/src/linalg/doc.md:664-667`; tested on empty inputs `ENTRY/test_linalg_eig.rs:75-82`). On CUDA/HIP, the shared `eig` test asserts that the infallible anchors panic for left/both (and left/both homogeneous) when `eig_left_supported()` is false (`SHARED/func_f64/eig.rs:413-416, 429-432`), and skips all generalized forms (`:459-467`); the entry tests assert the `eig_f` `UnImplemented` results (`ENTRY/test_linalg_eig.rs:75-82, 105-110`).
- Standard CUDA/HIP `eig`/`eigvals` require the generic `Xgeev` route: CUDA 12.6 Update 2 (cuSOLVER 11.7) or newer at run time (`CUDA/src/linalg/doc.md:662-667`; `CUDA/src/lib.rs:200-204`; xgeev availability `CUDA/src/driver_impl/cusolver/eig/xgeev.rs:355-358`); the test helpers call `geev_available()` (`cuda/tests/linalg_func/func_f64/mod.rs:93-98`; `hip/tests/linalg_func/func_f64/mod.rs:94-97`). HIP's default build probes the loaded hipSOLVER for the symbol; a HIP `dynamic-linking` build refuses standard `eig`/`eigvals` (`HIP/support.md:753-759`).
- Eigenvalues are unsorted library order on all devices (`CUDA/src/linalg/doc.md:668`; Faer doc `L2/faer_impl/eig.rs:7-10` says faer's LAPACK-like order, no sorting; CPU/first-pair ordering is LAPACK's).
- HIP's `hipsolverDnXgeev` leaves an in-order mutable `A` intact; the input is still scratch and must be treated as destroyed, and no result is written back (`HIP/support.md:763-766`; helper `hip/tests/linalg_func/func_f64/mod.rs:98-101` returns `false` for `eig_mutable_input_destroyed()`). CPU and CUDA helpers return `true` (`cuda/tests/linalg_func/func_f64/mod.rs:99-102`); the shared test asserts destruction only when the helper is true (`SHARED/func_f64/eig.rs:470-475, 613-617`).
- Faer `eig` returns **complex** output for every input dtype and right vectors only; left is always `None`; each right eigenvector column is rescaled to unit 2-norm by RSTSR (faer itself does not normalize) (`L2/faer_impl/eig.rs:1-17`). Faer's generalized, left/both and homogeneous forms are BLAS-device forms; they do not exist on `DeviceFaer` (`L2/faer_impl/eig.rs:12-16`).
- Input kinds: CPU/CUDA/HIP accept `&TensorAny`, `TensorView`, `Tensor`, `TensorMut` for `a` (and 16 combos for `(a,b)`); Faer accepts `&TensorAny`, `TensorView`, `Tensor` only (`L2/faer_impl/eig.rs:101-107` and the duplicate rows in `L2/blas_impl/eig.rs:76-80, 141-145`, `CUDA/src/linalg/func_impl/eig.rs:39-45, 104-110`). An in-order owned/mutable `a` is consumed as scratch by the CPU/CUDA `eig` call (`SHARED/func_f64/eig.rs:470-481`; `L2/blas_impl/eig.rs:150-153` → `L2/ref_impl_blas.rs:403-404`; CUDA `CUDA/src/linalg/ref_impl_blas.rs:219`).
- Invalid side string through `eig_f` → `InvalidValue` (`traits_def.rs (HEAD):305-315`); through the anchor it panics (`SHARED/func_f64/eig.rs:486-492`).

### 10.4 `eigvals`

Forms: `eigvals(a)`, `(a, Homogeneous)`, `(a, b)`, `(a, b, Homogeneous)` (`L2/blas_impl/eigvals.rs:60,82,119,155`; CUDA `CUDA/src/linalg/func_impl/eigvals.rs:39,61,98,133`). Output is `Tensor<Complex<T::Real>, ..., D::SmallerOne>` for the plain form; for `(a, Homogeneous)` the output has dim `D` and shape `(batch, 2, n)` (the matrix axes are replaced by `[2, n]`; `L2/blas_impl/eigvals.rs:82-90`; `L2/ref_impl_blas.rs:340`; tests `ENTRY/test_linalg_eig.rs:69-74`). The entry passes `EigSide::None` to the shared eig implementation (`L2/blas_impl/eigvals.rs:34-36`; `CUDA/src/linalg/func_impl/eigvals.rs:24-27`), so it inherits the same input-kind and refusal logic.

| Form | Faer | CPU ×6 | CUDA | HIP | CpuSerial | Evidence |
|---|---|---|---|---|---|---|
| `eigvals(a)` | Y | Y | Y, probe-dependent | Y, probe-dependent; dynamic-linking refuses | — | Faer `L2/faer_impl/eigvals.rs:57`, doc `:1-8`; CPU `L2/blas_impl/eigvals.rs:60`; CUDA `CUDA/src/linalg/func_impl/eigvals.rs:39`; probe as §10.3; HIP `HIP/support.md:753-760` |
| `eigvals((a, Homogeneous))` | — | Y; `beta = 1`, axis `[2, n]` shape | Y, probe-dependent; `beta = 1` | Y; `beta = 1` | — | CPU `L2/blas_impl/eigvals.rs:82`, `L2/ref_impl_blas.rs:463-475`; CUDA `CUDA/src/linalg/func_impl/eigvals.rs:61`, `CUDA/src/linalg/ref_impl_blas.rs:246-250`; test `ENTRY/test_linalg_eig.rs:69-74` |
| generalized `(a,b)` and `(a,b,Homogeneous)` | — | Y | **C** (`UnImplemented` always) | **C** | — | CPU `L2/blas_impl/eigvals.rs:119,155`; CUDA `CUDA/src/linalg/func_impl/eigvals.rs:98,133`; refusal `CUDA/src/linalg/ref_impl_blas.rs:210-215`; tests `ENTRY/test_linalg_eig.rs:79-80` (empty generalized) |

Notes: CPU/CUDA/HIP accept `&TensorAny`/`TensorView`/`Tensor`/`TensorMut` (`L2/blas_impl/eigvals.rs:54-58`; `CUDA/src/linalg/func_impl/eigvals.rs:33-37`); Faer accepts the three non-mutable spellings only (`L2/faer_impl/eigvals.rs:53-57`). The CUDA/HIP generalized refusal applies before input conversion, including empty inputs; standard homogeneous is implemented with `beta=1`; eigenvalues are unsorted. Faer returns complex output for real inputs and no side/homogeneous/generalized forms (`L2/faer_impl/eigvals.rs:1-8`).

### 10.5 `svd`

Forms: `svd(a)` (full matrices), `svd((a, full_matrices: bool))`, and the 2-D builder `svd(SVDArgs / SVDArgs_)`. `SVDArgs_` has `a: TensorReference<'a, T, B, Ix2>` (2-D only), `full_matrices: Option<bool>` default `Some(true)`, `driver: Option<&'static str>` default `None` (`traits_def.rs (HEAD):1003-1017`). `SVDArgs` is the generated builder alias (`HEAD:1017`). `SVDResult { u, s, vt }` at `HEAD:985-1001` (no doc at HEAD; conversions both ways).

| Form | Faer | CPU ×6 | CUDA | HIP | CpuSerial | Evidence |
|---|---|---|---|---|---|---|
| `svd(a)` bare | Y (full) | Y (full) | Y (full) | Y (full) | — | Faer `L2/faer_impl/svd.rs:104-115` (delegates `(self, true)`); CPU `L2/blas_impl/svd.rs:106-117`; CUDA `CUDA/src/linalg/func_impl/svd.rs:112-127` |
| `svd((a, full_matrices))` | Y | Y | Y | Y | — | Faer `L2/faer_impl/svd.rs:73-91`; CPU `L2/blas_impl/svd.rs:55-88`; CUDA `CUDA/src/linalg/func_impl/svd.rs:66-97` |
| `svd(SVDArgs/SVDArgs_)` | — | Y; `full_matrices=None` → `InvalidValue("`svd` must compute UV. Refer to `svdvals` if UV is not required.")`; driver default `"gesdd"`, `"gesvd"` accepted, unknown `InvalidValue` | Y; same `full_matrices` refusal; driver default `"gesvd"`, `"gesdd"` → `UnImplemented("... has no divide-and-conquer `gesdd`; ask for `gesvd`")`, unknown `InvalidValue` | Y; same as CUDA | — | CPU `L2/blas_impl/svd.rs:123-153`; CPU refusal `:142-146`; CPU driver `L2/ref_impl_blas.rs:2030-2045`; CUDA `CUDA/src/linalg/func_impl/svd.rs:129-158`; CUDA refusal `:148-152`; CUDA driver `CUDA/src/linalg/ref_impl_blas.rs:832-845`; driver/args field `traits_def.rs (HEAD):1013-1014` |

Notes:

- Input kinds: bare/tuple forms accept `&TensorAny`, `TensorView`, `Tensor` on CPU/CUDA/HIP/Faer; **no `TensorMut` spelling** for bare/tuple (`L2/blas_impl/svd.rs:100-104`; `CUDA/src/linalg/func_impl/svd.rs:107-110`; `L2/faer_impl/svd.rs:72-77`). The builder's `a` is a `TensorReference` (2-D), which can be built from a `TensorMut` view (`SVDArgs_` field `traits_def.rs (HEAD):1009-1010`), and from owned `Tensor`/views/refs; its exact overwrite semantics belong to the SVD builder docs, not scoped here.
- The builder is **2-D only**: `a: TensorReference<..., Ix2>` (`traits_def.rs (HEAD):1005-1010`), so stacks must use bare/tuple forms. This is also stated in the existing cheatsheet (`rstsr/src/docs/cheatsheet_linalg.md:113-116`) and comments in `L2/blas_impl/svd.rs:1-13`.
- Driver semantics differ: CPU has both `GESDD` and `GESVD` and defaults to `GESDD`; CUDA/HIP have no `gesdd` driver (`CUDA/src/driver_impl/cusolver/svd/mod.rs:1-2`; ratchet row `ENTRY/test_path_parity.rs:50`) and default to `GESVD`, refusing `"gesdd"` with `UnImplemented`; an unknown driver name is `InvalidValue` on all three. CUDA/HIP `Xgesvd` refuses a wide operand (`m < n`), so the driver factors the conjugate transpose and relays the factors back (`CUDA/src/linalg/doc.md:548-553`).
- Faer has only the bare/tuple forms (no args builder and no driver selection) (`L2/faer_impl/svd.rs:72-115`).
- The `SVDArgs` docs at HEAD are currently minimal/no docs (the L2 writer was editing them); the driver facts here are the source-of-truth for the svd writer to cite.

### 10.6 `svdvals`

Forms: `svdvals(a)` and 2-D builder `svdvals(SVDArgs / SVDArgs_)`; there is **no** `(a, bool)` form in any device.

| Form | Faer | CPU ×6 | CUDA | HIP | CpuSerial | Evidence |
|---|---|---|---|---|---|---|
| `svdvals(a)` | Y | Y | Y | Y | — | Faer `L2/faer_impl/svdvals.rs:40-44`; CPU `L2/blas_impl/svdvals.rs:46-78`; CUDA `CUDA/src/linalg/func_impl/svdvals.rs:52-85` |
| `svdvals(SVDArgs/SVDArgs_)` | — | Y; requires `full_matrices(None)`, otherwise `InvalidValue("`svdvals` must not compute UV. Refer to `svd` if UV is required.")`; same driver selection as `svd` (`"gesdd"` default, `"gesvd"` accepted) | Y; same `full_matrices` requirement; driver default `"gesvd"`, `"gesdd"` → `UnImplemented`, unknown `InvalidValue` | Y; same as CUDA | — | CPU `L2/blas_impl/svdvals.rs:81-108`, refusal `:100-104`, driver `L2/ref_impl_blas.rs:2030-2045`; CUDA `CUDA/src/linalg/func_impl/svdvals.rs:87-116`, refusal `:105-112`, driver `CUDA/src/linalg/ref_impl_blas.rs:832-845` |

Notes: `SVDArgs` defaults to `full_matrices = Some(true)` (`traits_def.rs (HEAD):1011-1012`), so `svdvals(SVDArgs::default().a(a).build()?)` fails until `.full_matrices(None)` is set; `svdvals(a)` avoids the builder. Input kinds are the same three non-mutable spellings as `svd` bare/tuple; the builder accepts `TensorReference` (2-D). Faer has no builder (`L2/faer_impl/svdvals.rs:1-12, 40-57`). Output is `Tensor<T::Real, ..., D::SmallerOne>` for the bare form (`L2/blas_impl/svdvals.rs:54,70`) and `Tensor<T::Real, ..., Ix1>` for the 2-D builder (`:86`).

### 10.7 `lstsq`

Forms: `lstsq((a, b))` and `lstsq((a, b, rcond: T::Real))`, each with 16 combinations of `a`-kind × `b`-kind from `{&TensorAny, TensorView, TensorMut, Tensor}` (`L2/blas_impl/lstsq.rs:130-145, 170-185`; CUDA `CUDA/src/linalg/func_impl/lstsq.rs:160, 200`). Output is `LstsqResult { x, residuals, rank, s }` (`traits_def.rs (HEAD):657-662`; tuple conversion order `(x, residuals, rank, s)` at `:664-674`); shapes: `x: (batch, N, K)`, `s: (batch, min(M, N))`, `rank: (batch)`, `residuals: (batch, K)` (vector form: `(batch, N)`, `(batch, min(M,N))`, `(batch)`, `(batch)`), with the matrix axes placed in device order (`L2/blas_impl/lstsq.rs:12-20`).

| Form | Faer | CPU ×6 | CUDA | HIP | CpuSerial | Evidence |
|---|---|---|---|---|---|---|
| `lstsq((a, b))` | — | Y: LAPACK `GELSD`; 16 input-kind combos; `rcond` default `eps * max(M, N)` | Y: **composite** thin `GESVD` (`full_matrices=false, compute_uv=true`) + device matmul, not `GELSD`; normal-range contract | Y: same shared composite | — | CPU `L2/blas_impl/lstsq.rs:147-168`, `L2/ref_impl_blas.rs:2054-2065`; CUDA `CUDA/src/linalg/func_impl/lstsq.rs:160-198`, `CUDA/src/linalg/doc.md:490-493, 565-586`; HIP `HIP/support.md:773-780` |
| `lstsq((a, b, rcond))` | — | Y; NaN → `InvalidValue("lstsq: rcond must not be NaN")` before conversion; `rcond <= 0`/`>= 1` behavior vendor-dependent | Y; default and explicit rcond are clamped to `eps` when out of range; NaN → same `InvalidValue` before conversion/GESVD/allocation | Y; same as CUDA | — | CPU `L2/blas_impl/lstsq.rs:187-206`, `:58-64`, policy doc `:24-27`; CUDA `CUDA/src/linalg/func_impl/lstsq.rs:200-212`, `CUDA/src/linalg/doc.md:597-604`, `CUDA/src/linalg/ref_impl_blas.rs:894-899, 972-985`; HIP `HIP/support.md:780-787` |

Run-time notes:

- **CPU route:** `GELSD` via `ref_impl_lstsq_f` (`L2/ref_impl_blas.rs:2054-2065`); the module doc states the normal behaviour: tall minimizes `‖a x − b‖`, wide gives the minimum-norm solution, zero-size slices synthesize `x = 0`, `rank = 0`, empty `s`; `rcond` default `eps * max(M, N)`; singular values at or below `rcond * s_max` count as zero; NaN is an error; `rcond <= 0`/`>= 1` are clamped by reference LAPACK but some vendor builds count every non-zero singular value for those degenerate values (`L2/blas_impl/lstsq.rs:12-27`).
- **CUDA/HIP route:** composite (`CUDA/src/linalg/doc.md:565-586`): thin `GESVD` (`full_matrices=false, compute_uv=true`) then device matmul; it reuses the shared `GELSD_` argument container but has no GELSD builder/driver (`ENTRY/test_path_parity.rs:45-49`). The contract is restricted to finite inputs in the normal range with the rank decision separated from the cutoff; tested tolerances are recorded there. Default cutoff `eps * max(M, N)` is clamped to `eps` when it reaches 1; explicit `rcond <= 0` or `>= 1` is clamped to `eps`; `rcond = NaN` is rejected with `InvalidValue` before any conversion, GESVD call, or allocation (`CUDA/src/linalg/doc.md:597-604`; implementation `CUDA/src/linalg/ref_impl_blas.rs:894-899, 972-985`). Rank is the strict descending prefix with `s_i > effective_rcond * s_0` (`CUDA/src/linalg/doc.md:604`).
- **Ownership:** CPU: an owned or mutable `a` whose batch needs no broadcast and whose layout is the call order is consumed in place and destroyed; every other `a`, and `b`, is only read (`L2/blas_impl/lstsq.rs:31-34, 66-74`). Note "owned or mutable `a`" includes a **wide** `a` (the CPU route consumes an in-order wide owned/mutable `a` too; no tall-only condition in `:66-73`). CUDA/HIP: only a **tall** matching-order mutable `a` (including padded: logical cells only) is consumed in place; a wide or mismatched-order `a`, an immutable operand and a broadcast input are copied and left untouched; `b` is only read (`CUDA/src/linalg/doc.md:616-619`; shared cells `ENTRY/test_linalg_lstsq.rs:988` (`ownership_and_inplace_routes`; all four dtypes) and the f32/c32 copies in `ENTRY/test_linalg_entries.rs:1901-1955` check padded tall `a` destroyed/logical cells changed, padding sentinel intact, off-order/immutable `a` untouched, wide mutable `a` untouched, `b` untouched, both orders).
- **NaN rcond leaves inputs untouched:** CUDA/HIP shared test `ENTRY/test_linalg_lstsq.rs:1548-1575` (`nan_rcond_rejected_before_gesvd`) and f32/c32 `ENTRY/test_linalg_entries.rs:1957-1968`; CPU check precedes conversion (`L2/blas_impl/lstsq.rs:58-64`).
- **No rollback on CUDA:** if GESVD succeeds and writes a tall in-place `a` and the following matmul fails, the call returns the matmul error with `a` already destroyed and no poison recorded (`CUDA/src/linalg/doc.md:623-627`). HIP makes no runtime no-rollback claim: the deterministic partial-failure cell requires f64 `Emulated`, which HIP lacks; the shared entry has no rollback path, and tall in-place `a` is still passed through (`HIP/support.md:789-793`).
- **Compute policy / workspace:** `compute_fallback` is resolved per driver call; `WorkspacePolicy` applies only to the matmul (GESVD workspace is cuSOLVER-owned) (`CUDA/src/linalg/doc.md:626-631`). HIP: hipSOLVER accepts only `Effective`; a `Reduced`, `Emulated`, `Performant` or `Pedantic` head is refused at the GESVD rule gate unless rescued by `Effective` (`HIP/support.md:786-789`).
- **Other CUDA/HIP conditions:** a row-major GESVD operand taller than the `relayout2d` bridge limit (`65535 · 32 = 2_097_120` rows) is refused with `InvalidLayout` (`CUDA/src/linalg/doc.md:594-596`); non-finite `A` takes the GESVD guard/poison path, non-finite `b` propagates without an error (`:604-614`); zero-size slices and empty batches perform no GESVD, matmul, or host copy (`:619-621`; HIP `:793-794`).
- **Input kinds and scratch:** all 16 combos compile on CPU/CUDA/HIP; `TensorMut` for `b` is still only read (the impls convert `b` with `b.view().to_dyn()` at `L2/blas_impl/lstsq.rs:164`); `TensorMut` for `a` is scratch only under the conditions above. Faer has no `lstsq` at all (hence no ownership question there).
- **Tests:** CPU `SHARED/func_f64/lstsq.rs` (forms/overloads `:226-297`, in-place `:300-412`, errors `:415-457`, rcond `:460-488`, zero-size `:491-603`, batch ranks `:606-739`); CUDA/HIP shared `ENTRY/test_linalg_lstsq.rs` (normal-range, `ownership_and_inplace_routes` at `:988`, `nan_rcond_rejected_before_gesvd` at `:1548`, zero-size at `:922`) and the f32/c32 copies in `ENTRY/test_linalg_entries.rs:1648-2034` plus test `lstsq_normal_range_and_ownership_f32_c32` at `:2061`; the tests were read, not run.

### 10.8 `matrix_rank`

Forms: `matrix_rank(a)` and `matrix_rank((a, rtol))`, where `rtol` accepts anything convertible into `MatrixRankRtol<T::Real, Device>`: `()`/`None` (default `max(M, N) * eps`), a scalar of the input's real type (e.g. `1e-8_f64`), a real tensor tolerance, or the enum itself (`traits_def.rs (HEAD):1538-1629`; enum at `:1558`; impl bounds `L2/blas_impl/matrix_rank.rs:114-116`; CPU `L2/faer_impl/matrix_rank.rs:120-124`; CUDA `CUDA/src/linalg/func_impl/matrix_rank.rs:133-140`). Output is a `usize` tensor of the batch shape (one rank per matrix; `Tensor<usize, ..., IxD>`).

| Form | Faer | CPU ×6 | CUDA | HIP | CpuSerial | Evidence |
|---|---|---|---|---|---|---|
| `matrix_rank(a)` | Y | Y | Y | Y | — | Faer `L2/faer_impl/matrix_rank.rs:99-118`; CPU `L2/blas_impl/matrix_rank.rs:99-111`; CUDA `CUDA/src/linalg/func_impl/matrix_rank.rs:118-131` |
| `matrix_rank((a, rtol))` (`()`, `None`, scalar, tensor, enum) | Y | Y | Y | Y | — | Faer `L2/faer_impl/matrix_rank.rs:120-144`; CPU `L2/blas_impl/matrix_rank.rs:117-130`; CUDA `CUDA/src/linalg/func_impl/matrix_rank.rs:133-151` |

Run-time notes:

- **Rank rule:** rank = number of singular values strictly greater than `rtol * s_max`; default `max(M, N) * eps`; no Hermitian fast path (every matrix is ranked from its SVD) (`L2/blas_impl/matrix_rank.rs:1-11`; Faer `L2/faer_impl/matrix_rank.rs:1-13`).
- **Tolerance validation runs before the empty-input short-circuit** on CPU: an array tolerance's device must match (`DeviceMismatch`, `"matrix_rank: rtol is on a different device"`), and its shape must broadcast to the batch shape in device order (`InvalidLayout`, `"matrix_rank: rtol shape {:?} must broadcast to the batch shape {:?}"`) (`L2/blas_impl/matrix_rank.rs:44-57`); the doc comment restates this (`:22-30`). Faer validates the device with the same message at `L2/faer_impl/matrix_rank.rs:53` and the shape via `broadcast_shapes_f` at `:54` (order/broadcast rule in its doc `:14-19`; the shape-error text may differ from CPU's explicit message). CUDA has its own twin (`CUDA/src/linalg/func_impl/matrix_rank.rs:38-64`), repeating the same validation at `:51-64`, with the host-fold noted at `:10-13, 55-58` and `CUDA/src/linalg/doc.md:553-554`.
- **Zero-size:** a zero-size matrix axis gives rank 0 per matrix; an empty batch stays empty (`L2/blas_impl/matrix_rank.rs:59-61`; Faer doc `:18-19`).
- **SVD source:** CPU calls `svdvals` (GESDD, no U/Vᵀ) (`L2/blas_impl/matrix_rank.rs:10, 20`); CUDA builds on the `gesvd` seam and folds the singular-value mask on the host (one read for the stack) (`CUDA/src/linalg/doc.md:549-554`); Faer uses `faer_impl_svdvals_f` (`L2/faer_impl/matrix_rank.rs:11-13`).
- **Input kinds:** `&TensorAny`, `TensorView`, `Tensor` only (no `TensorMut`); input is read-only (CPU `L2/blas_impl/matrix_rank.rs:91-97`; Faer `L2/faer_impl/matrix_rank.rs:93-99`; CUDA `CUDA/src/linalg/func_impl/matrix_rank.rs:110-116`).
- **Tests:** CPU `SHARED/func_f64/matrix_rank.rs`; CUDA entry tests include empty-batch/empty-slice shapes (`ENTRY/test_linalg_entries.rs:1498, 1586`); read only.

### 10.9 `pinv`

Forms on CPU/CUDA/HIP: bare `pinv(a)` and `pinv((a, atol, rtol))` with scalar tolerances; Faer additionally has `pinv((a, rtol))` taking a `PinvRtol` (scalar, tensor, `()`, or `None`). Output is `PinvResult { pinv, rank }` (`traits_def.rs (HEAD):518-535`; conversions to/from `(T, usize)` at `:523-533`). `pinv` shape is the transposed `(N, M)` per matrix with batch axes in device order; `rank` is the **largest** per-matrix rank in the stack (`L2/blas_impl/pinv.rs:7-11`; CUDA `CUDA/src/linalg/func_impl/pinv.rs:45-65`; Faer `L2/faer_impl/pinv.rs:48-56`). A zero-size matrix axis gives zero pinv of shape `(n, m)` and rank 0 (`L2/blas_impl/pinv.rs:33-39`; `CUDA/src/linalg/func_impl/pinv.rs:45-51`; Faer `L2/faer_impl/pinv.rs:103-108`).

| Form | Faer | CPU ×6 | CUDA | HIP | CpuSerial | Evidence |
|---|---|---|---|---|---|---|
| `pinv(a)` | Y | Y | Y | Y | — | Faer `L2/faer_impl/pinv.rs:179-197`; CPU `L2/blas_impl/pinv.rs:73-93, 115-133`; CUDA `CUDA/src/linalg/func_impl/pinv.rs:85-105, 127-145` |
| `pinv((a, atol, rtol))` | Y | Y | Y | Y | — | Faer `L2/faer_impl/pinv.rs:159-177`; CPU `L2/blas_impl/pinv.rs:56-71, 95-113`; CUDA `CUDA/src/linalg/func_impl/pinv.rs:68-83, 107-125` |
| `pinv((a, rtol))` via `PinvRtol` (`1e-8`, tensor, `()`, `None`) | Y | **—** (no impl) | **—** (no impl) | **—** (no impl) | — | Faer `L2/faer_impl/pinv.rs:199-213`; Faer tests `rstsr-linalg-traits/tests/test_faer_func/func_f64.rs:179-203, 207-228`; CPU impl list `L2/blas_impl/pinv.rs:56,73,95,115` only; CUDA impl list `CUDA/src/linalg/func_impl/pinv.rs:68,85,107,127` only; HIP same source |

Run-time notes:

- **No input write-through:** CPU: "the input is never written through: the whole stack goes through `overwritable_convert` once, and each slice is factored from a fresh contiguous buffer" (`L2/blas_impl/pinv.rs:13-15`); inputs are `&TensorAny`/`TensorView`/`Tensor` only (CPU impls `L2/blas_impl/pinv.rs:56,73,95,115`; CUDA `CUDA/src/linalg/func_impl/pinv.rs:68,85,107,127`; Faer `L2/faer_impl/pinv.rs:159,179,199`), so no mutable spelling exists. Accordingly `pinv` cannot be used to request in-place scratch.
- **Device/dtype support:** CPU/CUDA/HIP `f32`/`f64`/`c32`/`c64`; Faer `ComplexField + DivAssign<T::Real> + Num` (`L2/faer_impl/pinv.rs:64-65`).
- **Tolerance semantics:** `PinvRtol::None` uses default `max(M, N) * eps`; `Float` is one scalar for every matrix; `Array` is one tolerance per matrix broadcast to the batch in device order with device match checked (`traits_def.rs (HEAD):535-565`). On CPU/CUDA/HIP, the `(a, atol, rtol)` impls take both tolerances as concrete `T::Real` values (CPU `L2/blas_impl/pinv.rs:56,95`; CUDA `CUDA/src/linalg/func_impl/pinv.rs:68,107`), and the bare form passes `None, None` internally (`L2/blas_impl/pinv.rs:73-86`; CUDA `:85-97`). So the CPU/CUDA API exposes both `atol` and `rtol`, while Faer's `(a, rtol)` is an rtol-only convenience form; Faer also has the `(a, atol, rtol)` form (`L2/faer_impl/pinv.rs:159`).
- **`PinvRtol` doc overclaims for non-Faer devices:** the enum doc says "`From` converts the scalar, array, `()`, and `None` forms, so `pinv((x, 1e-8))` (an `f64` input), `pinv((x, rtol_array))`, and `pinv((x, None))` all resolve" (`traits_def.rs (HEAD):549-553`). That is true only on `DeviceFaer` (the only `(Tr, A)` impl); on the six CPU BLAS devices and CUDA/HIP those calls do not compile. The Faer forms are exercised in `rstsr-linalg-traits/tests/test_faer_func/func_f64.rs:179-203, 207-228`; CPU/CUDA tests exercise only bare and 3-tuple `(a, atol, rtol)` (CPU `SHARED/func_f64/pinv.rs:11,37-56`).
- **`PinvResult` is not exported by the linalg prelude:** `rstsr_structs` lists `PinvRtol` but not `PinvResult` (`L2/prelude.rs:24-30`), so `rt::linalg::PinvResult` is not nameable; users infer the return type or import `rstsr_linalg_traits::traits_def::PinvResult`. The CSV marks `type:PinvResult` as `floor,todo` (`rstsr-linalg-traits/tests/tracking/doc_coverage.csv:70`) and `family:pinv` mentions the result type (`:46`). This is a writer/thin-API issue, not a `schur` issue; flag to the pinv writer/lead.
- **Zero-size/rank:** CPU, CUDA and Faer all return a zero pinv of shape `(n, m)` and rank 0 when a matrix axis is zero (`L2/blas_impl/pinv.rs:33-39`; `CUDA/src/linalg/func_impl/pinv.rs:45-51`; `L2/faer_impl/pinv.rs:103-108`); Faer's array-tolerance validation also runs before that short-circuit (`L2/faer_impl/pinv.rs:97-100`). These are source-derived; the f64 CPU tests do not show a zero-size cell (they cover stack/rank at `SHARED/func_f64/pinv.rs:37-56`).
- **Faer dtypes/forms:** Faer pinv uses `thin_svd()` (`L2/faer_impl/pinv.rs:33`) and computes `A⁺` from the rank-prefix singular values (`:42-52`); it has the three forms above and no `TensorMut` input (`:153-159, 195-199`).

### 10.10 `schur`

| Form | Faer | CPU ×6 | CUDA | HIP | CpuSerial | Evidence |
|---|---|---|---|---|---|---|
| `schur(a)` (with `&TensorAny`, `TensorView`, `Tensor`, `TensorMut` spellings) | — | Y | — | — | — | `L2/blas_impl/schur.rs:72-93`; symlink into all six CPU devices (`crates-device/rstsr-openblas/src/linalg_auto_impl/schur.rs`); no `faer_impl/schur.rs`; no `CUDA/src/linalg/func_impl/schur.rs`; CUDA docs `CUDA/src/lib.rs:224-228` and `CUDA/src/linalg/doc.md:479-486`; ratchet `ENTRY/test_path_parity.rs:110`; HIP symlink tree |

There are no run-time form refusals for `schur`; the only failures are the validation/error cases in §5 (and OOM). See §1–§9 for the complete family report.

### 10.11 Run-time requirements and refusals (quick reference)

| Condition | CPU ×6 | Faer | CUDA | HIP | Error / evidence |
|---|---|---|---|---|---|
| `eig`/`eigvals` generalized `(a, b)` | implemented (QZ) | compile-time absent | `UnImplemented` | `UnImplemented` | `CUDA/src/linalg/ref_impl_blas.rs:210-215`; tests `ENTRY/test_linalg_eig.rs:79-80,105-110`; `HIP/support.md:759-760` |
| `eig` left or both sides | implemented | compile-time absent | `UnImplemented` | `UnImplemented` | same refusal; tests `ENTRY/test_linalg_eig.rs:77-82,105-110` |
| standard `eig`/`eigvals` when `Xgeev` is unavailable | n/a | n/a | `UnImplemented` | `UnImplemented` (probe); dynamic-linking build refuses | `CUDA/src/linalg/doc.md:662-667`; `CUDA/src/lib.rs:200-204`; `HIP/support.md:753-759`; helper `cuda/tests/linalg_func/func_f64/mod.rs:93-98` |
| `svd` builder `driver = "gesdd"` | works (default) | builder absent | `UnImplemented("... has no divide-and-conquer `gesdd`; ask for `gesvd`")` | same | `CUDA/src/linalg/ref_impl_blas.rs:839-843`; ratchet `ENTRY/test_path_parity.rs:50` |
| `svd`/`svdvals` builder unknown driver | `InvalidValue` | builder absent | `InvalidValue` | `InvalidValue` | `L2/ref_impl_blas.rs:2044`; `CUDA/src/linalg/ref_impl_blas.rs:844` |
| `svd` builder `full_matrices = None` | `InvalidValue` | builder absent | `InvalidValue` | `InvalidValue` | CPU `L2/blas_impl/svd.rs:142-146`; CUDA `CUDA/src/linalg/func_impl/svd.rs:148-152` |
| `svdvals` builder `full_matrices = Some(_)` | `InvalidValue` | builder absent | `InvalidValue` | `InvalidValue` | CPU `L2/blas_impl/svdvals.rs:100-104`; CUDA `CUDA/src/linalg/func_impl/svdvals.rs:106-110` |
| `lstsq` `rcond = NaN` | `InvalidValue("lstsq: rcond must not be NaN")` | compile-time absent | same | same | CPU `L2/blas_impl/lstsq.rs:62-64`; CUDA `CUDA/src/linalg/ref_impl_blas.rs:983-985`, `CUDA/src/linalg/doc.md:601-604`; tests `ENTRY/test_linalg_lstsq.rs:1548`, `ENTRY/test_linalg_entries.rs:1957-1968` |
| `lstsq` degenerate `rcond` (`<= 0` or `>= 1`) | vendor-dependent (reference LAPACK clamps to `eps`, some vendors count all non-zero `s`) | — | clamped to `eps` | clamped to `eps` | CPU doc `L2/blas_impl/lstsq.rs:24-27`; CUDA `CUDA/src/linalg/doc.md:597-604`; HIP `HIP/support.md:780-783` |
| `lstsq` HIP compute policy not `Effective` | n/a | n/a | n/a | refused at the GESVD gate unless rescued by `Effective` | `HIP/support.md:786-789` |
| `matrix_rank` array tolerance on another device | `DeviceMismatch` | same validation/message | same | same | CPU `L2/blas_impl/matrix_rank.rs:46-47`; CUDA `CUDA/src/linalg/func_impl/matrix_rank.rs:52`; Faer `L2/faer_impl/matrix_rank.rs:53` |
| `matrix_rank` array tolerance wrong batch shape | `InvalidLayout` | same rule, via `broadcast_shapes_f`; error text may differ from CPU's explicit message | same as CPU | same as CPU | CPU `L2/blas_impl/matrix_rank.rs:48-56`; CUDA `CUDA/src/linalg/func_impl/matrix_rank.rs:53-64`; Faer `L2/faer_impl/matrix_rank.rs:54` |
| `pinv((a, rtol))` scalar/tensor/`()`/`None` | compile-time absent | works | compile-time absent | compile-time absent | Faer `L2/faer_impl/pinv.rs:199`; CPU `L2/blas_impl/pinv.rs:56,73,95,115`; CUDA `CUDA/src/linalg/func_impl/pinv.rs:68,85,107,127` |
| `schur` shape errors (`ndim < 2`, non-square) | `InvalidLayout` | compile-time absent | compile-time absent | compile-time absent | §5; `L2/stack.rs:43`; `L2/blas_impl/schur.rs:50` |
| unsupported dtype for any of the eight | compile-time absent | compile-time absent | compile-time absent | compile-time absent | §10.0 |

### 10.12 Input-kind and scratch surface (cross-family overview)

This is the compile surface of the input spellings; ownership details for `lstsq`, `pinv`, `matrix_rank` are in their rows above, and `schur`'s own rule is in §2.

| Family | Accepted spellings for the main operand(s) | `TensorMut` accepted? | Scratch / input mutation (where verified) |
|---|---|---|---|
| `eig` | `&TensorAny`, `TensorView`, `Tensor`, `TensorMut` (CPU/CUDA/HIP); three non-mutable spellings on Faer | yes (CPU/CUDA/HIP) | `a` consumed as scratch if owned/in-order mutable; HIP leaves in-order `A` intact but still treats it as scratch (`HIP/support.md:763-766`); CUDA `UnImplemented` forms are refused before conversion |
| `eigvals` | same as `eig` | yes (CPU/CUDA/HIP) | same shared eig implementation; same HIP caveat |
| `svd` | bare/tuple: `&TensorAny`, `TensorView`, `Tensor` (all devices); builder: `TensorReference` (2-D, can be built from a `TensorMut` view) | builder only | SVD builder ownership not scoped here; see the SVD writer's docs |
| `svdvals` | bare: three non-mutable spellings; builder: `TensorReference` (2-D) | builder only | as `svd` |
| `lstsq` | 16 combos of `{&TensorAny, TensorView, TensorMut, Tensor}` for both `a` and `b` (CPU/CUDA/HIP) | yes, for both `a` and `b` | `b` always read; `a` scratch per §10.7; CPU (owned/in-order mutable, no broadcast, any shape) vs CUDA/HIP (tall matching-order mutable only) |
| `matrix_rank` | `&TensorAny`, `TensorView`, `Tensor` | no | read-only |
| `pinv` | `&TensorAny` plus `TensorView`/`Tensor`; no `TensorMut` | no | input never written through (`L2/blas_impl/pinv.rs:13-15`) |
| `schur` | `&TensorAny`, `TensorView`, `Tensor`, `TensorMut` | yes | §2: owned consumed; in-order `TensorMut` destroyed; off-order `TensorMut`/refs/views untouched; outputs fresh |

---

## 11. Runtime-unverified / source-derived list

Nothing in this report was compiled or executed. The following claims are **not** backed by a tracked test run in this session; the evidence column says whether a tracked test exists (which I read but did not run) or whether the claim is purely source-derived/derived by reading.

| # | Claim | Status | How to verify |
|---|---|---|---|
| 1 | GEES `INFO > 0` on a non-converging `schur` maps to `InvalidValue("Lapack GEES (info = i)")`; `INFO < 0` and `-1010/-1011` map as in §5.2 | source-only (no test constructs a failing GEES) | Force `INFO` in a driver test or find a non-converging matrix; inspect `BT/util/util_error.rs:15-33` |
| 2 | No host finite check; NaN/Inf behaviour is vendor-dependent and not promised | source-only | Feed NaN/Inf to `schur_f` on a CPU device; compare with SciPy `check_finite=False`; see §5.5 |
| 3 | Singular and symmetric/Hermitian inputs are not special-cased and are not errors | source-only | Run `schur` on singular/symmetric matrices; confirm no `InvalidValue` from RSTSR itself |
| 4 | Public `schur` for `n = 1` works and returns `T = [a]`, `Z = [±1]` | derived from GEES (`n=1` covered in GEES layout test `BT/blas_tests_impl/driver_impl/f64/gees.rs:306`) | Run `schur` on `[[2.0]]` |
| 5 | ColMajor `schur` ownership/zero-size/ndim behavior follows §2–§5 | derived (schur tests run under default RowMajor; GEES driver tests cover both orders) | Run the schur tests with `col_major` feature / a ColMajor device |
| 6 | `[0, 3, 4]` RowMajor (empty batch, non-square inner) errors with `InvalidLayout`; `[3, 3, 0]` ColMajor works | derived (square check `L2/blas_impl/schur.rs:50` before loop `:59`) | Call `schur_f` with those shapes under both orders |
| 7 | Reference spellings `&mut a` and `&a.view_mut()` match the read-only arm, not the mutable arm | derived from impl list + reborrow coercion; not compiled | Write a small compile test; inspect which impl is selected |
| 8 | `schur_f` error full strings include the `rstsr-linalg-traits/src/...:line: Error::<Variant> : ` prefix; tests match substrings only | source + tracked tests | Print `format!("{err:?}")` for the two error tests (`SHARED/func_f64/schur.rs:239-246`) |
| 9 | General `SchurResult<T, Z, Sdim>` conversions compile for all `Sdim`; `(t, z) → SchurResult<_, _, Option<usize>>` is the only `From<(T,Z)>` | source; 2-tuple round-trip tested (`SHARED/func_f64/schur.rs:100-105`); `Some` 3-tuple only in untracked `rstsr-linalg-traits/tests/doc_draft/schur.rs` | Compile a small test with `Sdim = usize` and with `Some(1)` |
| 10 | `schur` factors (`T`,`Z`) are not portable across builds/devices; only spectra are pinned at 128×128, while the 3×3 example's factors and the GEES 1e-10 layout parity match on this tree | tracked tests/document comments; cross-device/vendor equality was **not** run here | Run the shared schur tests on each CPU vendor and compare; inspect `SHARED/func_f64/schur.rs:76-105`, `BT/blas_tests_impl/driver_impl/f64/gees.rs:1-4,68-110` |
| 11 | `f32`/`c32` `schur` correctness | source-only (no dtypes tests) | Run f32/c32 conformance tests against SciPy or invariants; only `f64`/`c64` are tested |
| 12 | CUDA/HIP `svd`/`svdvals` builder refusals (`"gesdd"` → `UnImplemented`, unknown → `InvalidValue`, `full_matrices` errors) and CUDA/HIP `Xgeev` probe failure path | source-only; device entry tests for eig refusals exist (`ENTRY/test_linalg_eig.rs`) and HIP symlinks them, but were not run; no tracked test for the SVD driver refusals found by grep | Read `CUDA/src/linalg/ref_impl_blas.rs:832-845`; write/execute a CUDA/HIP entry test with `SVDArgs::driver("gesdd")` |
| 13 | CUDA/HIP `lstsq` composite contract/ownership and HIP `Effective`-only policy | docs + tests present (`ENTRY/test_linalg_lstsq.rs`, `ENTRY/test_linalg_entries.rs:1648-2034`, HIP symlink), not run; numeric tolerances are from the docs' recorded measurements | Run the lstsq entry tests on CUDA and HIP |
| 14 | `eig` on HIP leaves in-order mutable `A` intact; CUDA destroys it; CPU destroys it | HIP doc + helper; shared test only asserts destruction when the helper is true; not run | Run `SHARED/func_f64/eig.rs` `test_eig_...` on HIP/CUDA and inspect `a` values; `HIP/support.md:763-766` |
| 15 | `svd`/`svdvals` builder accepts a `TensorMut` view via `TensorReference`; bare/tuple forms do not accept `TensorMut` | source (impl lists + `From<TensorViewMut> for TensorReference`, `rstsr-core/src/tensorbase.rs:282-293`) | Compile `SVDArgs::default().a(a.view_mut())` and `svd(a.view_mut())` (the latter should fail) |
| 16 | `matrix_rank` CPU/Faer/CUDA zero-size rank 0 and tolerance validation order | source (CPU `L2/blas_impl/matrix_rank.rs:44-61`, Faer `L2/faer_impl/matrix_rank.rs:14-19`) + CUDA entry shape tests (`ENTRY/test_linalg_entries.rs:1498, 1586`); not run | Run `matrix_rank` with empty slices and mismatched `rtol` arrays |
| 17 | `pinv` zero-size shape/rank on CPU and CUDA/HIP, and Faer zero-size/array-tolerance order | source: CPU `L2/blas_impl/pinv.rs:33-39`, CUDA `CUDA/src/linalg/func_impl/pinv.rs:45-51`, Faer `L2/faer_impl/pinv.rs:97-108`; not shown in the f64 CPU tests (`SHARED/func_f64/pinv.rs`) | Run `pinv` on `[0, n]` / `[m, 0]` / empty batches on each device |
| 18 | `DeviceCpuSerial` has no impls for the eight families; unsupported devices/dtypes fail at compile time | source inventory (`impl` lists, no `DeviceCpuSerial` matches; no `schur.rs` in Faer/CUDA trees) | `cargo check` negative tests; not run |
| 19 | `PinvRtol` doc overclaims non-Faer forms; `PinvResult` is not in the linalg prelude | source inventory (`L2/faer_impl/pinv.rs:199`; CPU/CUDA impl lists; `L2/prelude.rs:24-30`), not compile-checked | Compile `pinv((a, 1e-8f64))` on `DeviceOpenBLAS` (expected fail); try `rt::linalg::PinvResult` |
| 20 | The `rstsr-linalg-traits/tests/doc_draft/schur.rs` and `L2/docs/{eig,eigvals}.md` state of the writer's files | snapshot `git status`; untracked and changing; **not** evidence | Re-check `git status`; writer to wire `mod schur;` into `rstsr-linalg-traits/tests/doc_draft.rs` |
| 21 | No existing tracked `linalg_differences.md` entry for `schur`; no Faer/CUDA/HIP tests | grep / file inventory | `grep -n schur` in the tracking files; `cargo test` on device crates |

---

## 12. Adjacent findings and cautions for the L2 writer

These are outside the `schur` family proper but came up while building the matrix; they are for the writer/lead to route to the relevant family writers.

1. **`PinvRtol` doc vs implementation (high priority for the `pinv` writer).** `PinvRtol`'s doc states that `pinv((x, 1e-8))`, `pinv((x, rtol_array))` and `pinv((x, None))` "all resolve" (`traits_def.rs (HEAD):549-553`). Only `DeviceFaer` has the `(Tr, A)` impl (`L2/faer_impl/pinv.rs:199`); CPU BLAS and CUDA/HIP implement only bare `pinv(a)` and `pinv((a, atol, rtol))` (`L2/blas_impl/pinv.rs:56,73,95,115`; `CUDA/src/linalg/func_impl/pinv.rs:68,85,107,127`). The Faer forms are tested (`rstsr-linalg-traits/tests/test_faer_func/func_f64.rs:179-203, 207-228`); no CPU/CUDA test uses them. Either the docs must scope the tolerance-tuple forms to `DeviceFaer`, or the missing CPU/CUDA forms must be added (a code change, outside this docs campaign's read-only scout scope). Do not copy that paragraph into `src/docs/pinv.md` without correction.
2. **`PinvResult` is not nameable from `rt::linalg`.** `L2/prelude.rs:24-30` exports `PinvRtol` but not `PinvResult`, although `pinv` returns `PinvResult<Tensor<...>>` and the CSV has a `type:PinvResult` row (`rstsr-linalg-traits/tests/tracking/doc_coverage.csv:70`). `SchurResult` **is** exported (`L2/prelude.rs:28`), so `schur` docs can link it; `pinv` docs cannot link `rt::linalg::PinvResult` until the prelude gains it. Flag to the pinv writer/lead; it is a one-line prelude addition if the maintainer approves.
3. **`schur` family docs-state summary for the writer:** no tracked `L2/docs/schur.md` at HEAD (an untracked draft existed at finalization; not evidence); rows `62`/`117`/`168` were `[]` at HEAD; `SchurResult` has a pre-existing struct doc at `traits_def.rs` region `/* #region schur */` (HEAD `1117-1162`, struct `1132-1136`) with no field docs and no derives; CSV rows `48` and `84`; the `L2/blas_impl/schur.rs` module doc is not rendered in `rstsr-linalg-traits` (`L2/lib.rs:1-11` has no `blas_impl` module; the module is only compiled per device via symlink). Attach `L2/docs/schur.md` via the table-3 row, minimal inline docs to table-1/table-2 rows with a "See also [`schur`]" link, and revise `SchurResult` docs (fields, order, conversions, family link). Precedent for a similar family: `L2/docs/qr.md:1-63` plus the `qr` rows in `traits_def.rs`.
4. **`schur` example device:** use `DeviceOpenBLAS` in any doc example (or another CPU BLAS device enabled for doctests). `rstsr-linalg-traits`'s dev-dependency enables `rstsr` with `["linalg", "faer", "openblas"]` (`rstsr-linalg-traits/Cargo.toml:24`), and the existing docs use `DeviceOpenBLAS` (`L2/docs/lu.md:10-35`; `L2/docs/qr.md:12-34`). Do **not** use `DeviceFaer`/`DeviceCpu` for `schur` examples: `schur` is not implemented there and a default-feature `rstsr` would not even enable `linalg` (`rstsr/Cargo.toml:39`). `rstsr-linalg-traits/tests/doc_draft.rs:1` is gated `#![cfg(feature = "faer")]`; at the snapshot its module list had no `mod schur` (the untracked `rstsr-linalg-traits/tests/doc_draft/schur.rs` is in progress). Add `mod schur;` and run with `--features faer` (which also exposes `DeviceOpenBLAS` via the dev-dependency). Note `--test doc_draft` is a single test binary; do not create a second one. **Status at finalization (`2026-12-19T01:34+08:00`):** the writer has since added `mod schur;` at `rstsr-linalg-traits/tests/doc_draft.rs:43` and an untracked `L2/docs/schur.md` exists; the snapshot statements above describe the state while this report was being written.
5. **Do not copy the `L2/blas_impl/schur.rs` module doc's simplifications verbatim.** In particular:
   - "SciPy's overwrite_a: True ↔ an owned / mutable input, False ↔ a view or reference" (`:17-21`) hides the off-order mutable case (untouched) and the fact that an owned input is consumed regardless of layout; use the precise table in §2.
   - "they sit on the diagonal of T (1x1 blocks and 2x2 blocks)" (`:14-15`) is misleading for real 2×2 blocks; give the `a ± i√(-b·c)` extraction (§7.1).
   - "`sdim = None`, so it destructures as `(t, z)`" (`:13-14`) is fine but mention the 3-tuple conversion and that `sdim` is `Option<usize>` and always `None` today.
   - The module doc's "Zero-size slices are synthesized without a driver call" (`:21-22`) is accurate; keep it.
6. **Existing user-facing docs to keep consistent (not all in L2 scope):** `rstsr/src/docs/array_api_standard_extension.md:70-74` (SciPy default output/no sort; CPU BLAS only; beyond Array API/NumPy), `rstsr/src/docs/cheatsheet_linalg.md:100-116` (backend notes), `book/docs/numpy-cheatsheet.mdx:914` (row says `A = z t zᴴ`; for real input it is `z t zᵀ`, though `Zᴴ = Zᵀ` for real `Z`), `CHANGELOG.md:40-42` (release note; not to be edited in this campaign per repo policy). The book row also says "no `output`/`sort`" and "sdim always None", which matches the implementation.
7. **Matrix summary for other writers:** `eig`/`eigvals` generalized and left/both are compile-available but `UnImplemented` at run time on CUDA/HIP (before conversion, including empty inputs); standard `eig`/`eigvals` need the `Xgeev` probe (CUDA ≥ 12.6 Update 2 / cuSOLVER 11.7; HIP default build probe; HIP dynamic-linking refuses); HIP leaves in-order mutable `A` intact for `eig`; `svd` builder driver defaults differ (`gesdd` on CPU, `gesvd` on CUDA/HIP, `gesdd` refused there); `svdvals` builder requires `full_matrices(None)`; `lstsq` is GPU-side a normal-range composite with tall-only in-place `a` and clamped `rcond`, versus CPU `GELSD` and wider in-place consumption; `pinv((a, rtol))` is Faer-only; `matrix_rank` has the same forms everywhere but CUDA folds the mask on the host. Each is evidenced in §10.
8. **Concurrent-write hazards for the writer:** `traits_def.rs` is being edited concurrently; use the `/* #region schur */` marker and the fixed table rows (62/117/168) when patching, and re-read before editing. `rstsr-linalg-traits/tests/doc_draft/schur.rs`, `src/docs/eig.md`, `src/docs/eigvals.md`, and the other `tests/doc_draft/*.rs` were untracked in-progress files at the snapshot; do not treat them as evidence or overwrite another writer's files without coordination. `tests/tmp_l2b.rs` appeared and disappeared during scouting; ignore it.

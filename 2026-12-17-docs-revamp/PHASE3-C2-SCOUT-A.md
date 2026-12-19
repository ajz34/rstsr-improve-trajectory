# PHASE3-C2-SCOUT-A: source/doc evidence for `tensor/indexing.rs` (basic indexing)

Read-only evidence scout, 2026-12-19. Scope: `rstsr-core/src/tensor/indexing.rs` (all public items), `rstsr-core/src/docs/basic_indexing.md` (`include_str!` anchor body), `rstsr-core/tests/doc_draft/indexing/{mod.rs,test_indexing_doc.rs}`, declaration/export in `rstsr-core/src/tensor/mod.rs`, referenced indexer types (`AxesIndex`, `Indexer`, `NewAxis`, `Ellipsis`, `SliceI`, `s!`, `slice!`), and tracking/policy files.

Method: file reads and grep only, plus NumPy spot-checks (installed NumPy 2.5.4; local checkout `~/Git-Others/numpy` is v2.5.2). No cargo/build/doctest/doc_draft runs; no edits under `rstsr/`. All paths are repo-relative unless stated.

**Line citations are to HEAD `6bec0214`** (the stated reference). The writer modified `rstsr-core/src/docs/basic_indexing.md` and `rstsr-core/src/tensor/indexing.rs` while this scout ran (mtimes 05:26:34 / 05:26:49); §0 records the observed worktree delta. `git show HEAD:<path>` reproduces every cited line.

Policy baseline used: SKILL `api-doc-conventions` §1.2, §2, §3, §4, §5.1, §6, §7, §8, §10; `references/overload-patterns.md` (O0-O5).

## 0. Worktree state observed (coordination note)

`git status --short` at 05:28 showed modified: `rstsr-core/src/docs/basic_indexing.md`, `rstsr-core/src/tensor/indexing.rs`, plus `adv_indexing.rs` and `array_indexing.rs` (out of this scope). Delta in the two in-scope files:

- `basic_indexing.md`: `# Overloads Table` replaced by `# Call forms`; per-axis indexer table moved under `# Parameters`; `# Overload List` and its example removed. Current heading order: `# Call forms` (34), `# Parameters` (53), `# Returns` (68), `# Examples` (76), `# Elaborated examples` (159), `# Ownership Semantics...` (451), `# Tips...` (461), `# Notes of API accordance` (572), `# Panics` (594), `# See also` (609).
- `indexing.rs`: `diagonal` gained `# Call forms` (current line 311), Parameters now delegates, `# Overload List` + its example removed; `index_uncheck`/`index_mut_uncheck` gained a summary line and expanded `# Safety` (current 695-760).
- **Two WIP defects still present** (current numbering): `indexing.rs:317` and `:209` repeat the overbroad "any mix of `isize`/`usize`/`i32`/`i64`" claim (see §2.2); `:322` says "TryInto [`DiagonalArgs`]" while the signature is `impl Into<DiagonalArgs>` (HEAD `indexing.rs:435, 258, 277, 291, 479, 498, 512, 528`). Remaining gaps in §2.2/§2.4 were not addressed by the WIP diff.

## 1. Public item inventory (HEAD `6bec0214`)

Conventions: **M** = minimal (one-line title + `See also [anchor]`; no `#` sections; 0 examples). **U** = no docstring on the method. `# Safety` exists only where stated. Counts are visible `rust` fences; compile-fail/text fences are separate. `slice`/`diagonal` include `include_str!`.

**Module** (`indexing.rs:1-7`): `//!` header; describes slicing (`slice`, `slice_mut`, operator `[]`) and diagonal extraction (`diagonal`), and points to `array_index` / (crate::tensor::adv_indexing). Declared `pub mod indexing;` (`tensor/mod.rs:17`) and re-exported via `pub use indexing::*;` (`tensor/mod.rs:51`). `array_index` is at `tensor/array_indexing.rs:889`; `adv_indexing` module at `tensor/adv_indexing.rs`. The module does **not** use `array_indexer.rs` (`ArrayIndexer` is for advanced indexing only); its index helpers are `AxesIndex`/`Indexer` from `rstsr-common`.

### 1.1 Free functions (14)

| # | Signature (exact) | Heading list / doc state | Ex. | Safety |
|---|---|---|---|---|
| 1 | `pub fn into_slice_f<S, D, I>(tensor: TensorBase<S, D>, index: I) -> Result<TensorBase<S, IxD>>` (`:18-30`) | title "Basic slicing of a tensor."; `See also [into_slice]` — **M**, but see-also targets a variant, not the anchor | 0 | – |
| 2 | `pub fn into_slice<S, D, I>(tensor: TensorBase<S, D>, index: I) -> TensorBase<S, IxD>` (`:35-41`) | title; `See also [slice]` — M | 0 | – |
| 3 | `pub fn slice_f<R, T, B, D, I>(tensor: &TensorAny<R, T, B, D>, index: I) -> Result<TensorView<'_, T, B, IxD>>` (`:46-54`) | title "Basic slicing of a tensor, returning a view."; `See also [slice]` — M | 0 | – |
| 4 | `pub fn slice<R, T, B, D, I>(tensor: &TensorAny<R, T, B, D>, index: I) -> TensorView<'_, T, B, IxD>` (`:56-66`) | **anchor**; `#[doc = include_str!("../docs/basic_indexing.md")]` (`:57`). HEAD headings in order: prose intro + **intro example**; order one-liner (`:32`); `# Overloads Table` (`:34`, with `## Per-axis indexers` `:40`, `## Whole-index forms` `:53`); `# Parameters` (`:67`); `# Returns` (`:73`); `# Examples` (`:81`); `# Overload List` (`:164`); `# Elaborated examples` (`:216`, 9 `##` subsections: `:218, 247, 270, 297, 320, 340, 410, 444, 477`); `# Ownership Semantics between [slice], [slice_mut] and [into_slice]` (`:508`); `# Tips on common compilation errors` (`:518`); `# Notes of API accordance` (`:629`); `# Panics` (`:651`); `# See also` (`:666`, with `## Similar function...` `:668`, `## Related functions in RSTSR` `:674`, `## Variants of this function` `:684`) | **21 runnable `rust`** + 4 `compile_fail` + 4 `text` (1 intro + 4 Examples + 1 Overload List + 13 Elaborated + 2 working tips) | – |
| 5 | `pub fn slice_mut_f<R, T, B, D, I>(tensor: &mut TensorAny<R, T, B, D>, index: I) -> Result<TensorMut<'_, T, B, IxD>>` (`:129-140`) | title "Mutable basic slicing of a tensor, returning a mutable view."; `See also [slice]` — M | 0 | – |
| 6 | `pub fn slice_mut<R, T, B, D, I>(tensor: &mut TensorAny<R, T, B, D>, index: I) -> TensorMut<'_, T, B, IxD>` (`:142-153`) | same as #5 — M | 0 | – |
| 7 | `pub fn into_diagonal_f<S, D>(tensor: TensorBase<S, D>, diagonal_args: impl Into<DiagonalArgs>) -> Result<TensorBase<S, D::SmallerOne>>` (`:253-270`) | title "Return specified diagonal views of a tensor."; `See also [diagonal]` — M | 0 | – |
| 8 | `pub fn into_diagonal<S, D>(tensor: TensorBase<S, D>, diagonal_args: impl Into<DiagonalArgs>) -> TensorBase<S, D::SmallerOne>` (`:272-284`) | title; `See also [diagonal]` — M | 0 | – |
| 9 | `pub fn diagonal_f<R, T, B, D>(tensor: &TensorAny<R, T, B, D>, diagonal_args: impl Into<DiagonalArgs>) -> Result<TensorView<'_, T, B, D::SmallerOne>>` (`:286-300`) | title; `See also [diagonal]` — M | 0 | – |
| 10 | `pub fn diagonal<R, T, B, D>(tensor: &TensorAny<R, T, B, D>, diagonal_args: impl Into<DiagonalArgs>) -> TensorView<'_, T, B, D::SmallerOne>` (`:302-444`) | **anchor**. HEAD headings in order: title (`:302`); prose (`:303-307`, incl. result-shape rule); order one-liner (`:309`); `# Parameters` (`:311`); `# Returns` (`:317`); `# Examples` (`:322`); `# Overload List` (`:369`); `# Notes of API accordance` (`:397`); `# Panics` (`:403`); `# See also` (`:410`, with `## Similar function from other crates/libraries` `:412`, `## Related functions in RSTSR` `:417`, `## Variants of this function` `:423`) | **4 runnable `rust`** (3 Examples + 1 Overload List) | – |
| 11 | `pub fn into_diagonal_mut_f<S, D>(tensor: TensorBase<S, D>, diagonal_args: impl Into<DiagonalArgs>) -> Result<TensorBase<S, D::SmallerOne>>` (`:474-491`) | title "Mutable diagonal views of a tensor."; `See also [diagonal]` — M | 0 | – |
| 12 | `pub fn into_diagonal_mut<S, D>(tensor: TensorBase<S, D>, diagonal_args: impl Into<DiagonalArgs>) -> TensorBase<S, D::SmallerOne>` (`:493-505`) | same — M | 0 | – |
| 13 | `pub fn diagonal_mut_f<R, T, B, D>(tensor: &mut TensorAny<R, T, B, D>, diagonal_args: impl Into<DiagonalArgs>) -> Result<TensorMut<'_, T, B, D::SmallerOne>>` (`:507-521`) | same — M | 0 | – |
| 14 | `pub fn diagonal_mut<R, T, B, D>(tensor: &mut TensorAny<R, T, B, D>, diagonal_args: impl Into<DiagonalArgs>) -> TensorMut<'_, T, B, D::SmallerOne>` (`:523-537`) | same — M | 0 | – |

### 1.2 Public type (1)

- `pub struct DiagonalArgs { pub offset: Option<isize>, pub axis1: Option<isize>, pub axis2: Option<isize> }` (`:200-215`). Type-floor doc: title ("Arguments of the diagonal operation ..."), 2 field bullets (offset default 0; axis1/axis2 default (`0`, `1`)), construction prose. No `#` headings, 0 examples, no Safety. Trait impls (undocumented, `:217-251`): `From<(S0,S1,S2)>` for `(isize,isize,isize)`, `(usize,isize,isize)`, `(usize,usize,usize)`, `(i32,i32,i32)`, `(i64,i64,i64)`; `From<S>` for `isize | usize | i32 | i64`; `From<()>`; `From<Option<isize>>`. **Trait doc claim is wrong** — see §2.2.

### 1.3 Associated methods on `TensorAny` (20 safe + 2 unsafe)

`TensorAny` slice group (`impl` bounds `R: DataAPI<Data=B::Raw>, B: DeviceAPI<T>, D: DimAPI`, `I: TryInto<AxesIndex<Indexer>, Error: Into<Error>>`, `:68-123`):

| Signature | Doc state |
|---|---|
| `pub fn into_slice_f<I>(self, index: I) -> Result<TensorAny<R, T, B, IxD>>` (`:74-79`) | **U** |
| `pub fn into_slice<I>(self, index: I) -> TensorAny<R, T, B, IxD>` (`:81-86`) | **U** |
| `pub fn slice_f<I>(&self, index: I) -> Result<TensorView<'_, T, B, IxD>>` (`:88-93`) | **U** |
| `pub fn slice<I>(&self, index: I) -> TensorView<'_, T, B, IxD>` (`:95-100`) | **U** |
| `pub fn i_f<I>(&self, index: I) -> Result<TensorView<'_, T, B, IxD>>` (`:105-110`) | M: "Basic slicing (alias of [`TensorAny::slice`])." + `See also [slice]` (`:102-104`) |
| `pub fn i<I>(&self, index: I) -> TensorView<'_, T, B, IxD>` (`:117-122`) | title + "This is the recommended way to perform basic slicing." + `See also [slice]` (`:112-116`) — not strictly minimal |

`TensorAny` slice-mut group (`R: DataMutAPI<Data=B::Raw>`, `:155-194`):

| Signature | Doc state |
|---|---|
| `pub fn slice_mut_f<I>(&mut self, index: I) -> Result<TensorMut<'_, T, B, IxD>>` (`:161-166`) | **U** |
| `pub fn slice_mut<I>(&mut self, index: I) -> TensorMut<'_, T, B, IxD>` (`:168-173`) | **U** |
| `pub fn i_mut_f<I>(&mut self, index: I) -> Result<TensorMut<'_, T, B, IxD>>` (`:178-183`) | M: "Mutable basic slicing (alias of [`TensorAny::slice_mut`])." + `See also [slice_mut]` (`:175-177`) |
| `pub fn i_mut<I>(&mut self, index: I) -> TensorMut<'_, T, B, IxD>` (`:188-193`) | M: same title + `See also [slice_mut]` (`:185-187`) |

`TensorAny` diagonal group (`D: DimAPI + DimSmallerOneAPI, D::SmallerOne: DimAPI`; borrow group `R: DataAPI`, `:446-468`; mut group `R: DataMutAPI`, `:539-567`):

| Signature | Doc state |
|---|---|
| `pub fn into_diagonal_f(self, diagonal_args: impl Into<DiagonalArgs>) -> Result<TensorAny<R, T, B, D::SmallerOne>>` (`:453-455`) | **U** |
| `pub fn into_diagonal(self, diagonal_args: impl Into<DiagonalArgs>) -> TensorAny<R, T, B, D::SmallerOne>` (`:457-459`) | **U** |
| `pub fn diagonal_f(&self, diagonal_args: impl Into<DiagonalArgs>) -> Result<TensorView<'_, T, B, D::SmallerOne>>` (`:461-463`) | **U** |
| `pub fn diagonal(&self, diagonal_args: impl Into<DiagonalArgs>) -> TensorView<'_, T, B, D::SmallerOne>` (`:465-467`) | **U** |
| `pub fn into_diagonal_mut_f(self, ...) -> Result<TensorAny<R, T, B, D::SmallerOne>>` (`:546-551`) | **U** |
| `pub fn into_diagonal_mut(self, ...) -> TensorAny<R, T, B, D::SmallerOne>` (`:553-555`) | **U** |
| `pub fn diagonal_mut_f(&mut self, ...) -> Result<TensorMut<'_, T, B, D::SmallerOne>>` (`:557-562`) | **U** |
| `pub fn diagonal_mut(&mut self, ...) -> TensorMut<'_, T, B, D::SmallerOne>` (`:564-566`) | **U** |

`TensorAny` element access (`R: DataAPI, T: Clone, D: DimAPI, B: DeviceAPI<T>`, `:573-646`):

| Signature | Doc state |
|---|---|
| `pub fn get_index_f<I: AsRef<[usize]>>(&self, index: I) -> Result<T>` (`:586-590`) | title + error prose + "For the panicking version, use [`TensorAny::get_index`]." (`:580-585`); no `#` headings, 0 examples |
| `pub fn get_index<I: AsRef<[usize]>>(&self, index: I) -> T` (`:643-645`) | headings: title; prose + order one-liner (`:598`); `# Parameters` (`:600`); `# Returns` (`:604`); `# Examples` (`:608`); `# Notes of API accordance` (`:620`); `# Panics` (`:625`); `# See also` (`:632`, with `## Related functions in RSTSR` `:634`, `## Variants of this function` `:640`); **1 example**; no Safety |

Unsafe unchecked access (host `B: DeviceAPI<T, Raw = Vec<T>>`, `T: Clone`, `D: DimAPI`):

| Signature | Doc state |
|---|---|
| `pub unsafe fn index_uncheck<I>(&self, index: I) -> &T where I: AsRef<[usize]>` (`:715-730`; on `Tensor`, `TensorView`, `TensorViewMut`, `TensorCow`, `:702-731`) | HEAD: `# Safety` only ("unsafe because it does not check the validity of the index", `:715-718`); WIP adds summary + expanded Safety + `get_index` pointer |
| `pub unsafe fn index_mut_uncheck<I>(&mut self, index: I) -> &mut T where I: AsRef<[usize]>` (`:744-759`; on `Tensor`, `TensorViewMut`, `:733-760`) | same (`:744-747`); **`# Safety` present** |

### 1.4 Trait impls (no docstrings; not "anchors")

- `Index<I> for Tensor<T,B,D> | TensorView | TensorViewMut | TensorCow` (`:652-675`): `type Output = T`; bounds `T: Clone, D: DimAPI, B: DeviceAPI<T, Raw = Vec<T>>, I: AsRef<[usize]>`; uses `layout().index(...)` + `raw().index(i)`.
- `IndexMut<I> for Tensor<T,B,D> | TensorViewMut` (`:677-696`): same bounds; `raw_mut().index_mut(i)`. No `IndexMut` for `TensorCow`.
- No macros are defined in `indexing.rs`; it consumes `s!` and `slice!` (from `rstsr-common/src/layout/indexer.rs:494-515`, re-exported in `rstsr-common/src/prelude_dev.rs:32-35`).

### 1.5 Private tests

`#[cfg(test)] mod test` (`:764-823`) exercises slice traces and `diagonal(1)` — not public docs.

## 2. Existing duplication and drift

### 2.1 `slice` anchor (HEAD `basic_indexing.md`)

- **Two canonical enumerations of the same whole-index forms**: `# Overloads Table > ## Whole-index forms` (`:53-65`) and `# Overload List` (`:164-178`). The per-axis indexer table (`:40-51`) is a third layer. Policy §3/§6: one canonical presentation; `# Overloads Table` is for exact signatures, and `# Call forms` must not coexist with `# Overload List`.
- **Overload List example** (`:180-214`) repeats syntax already shown in `# Examples` (`:87-162`) and `# Elaborated examples`: `a.i(2)` (`:96`), `a.i(1..4)` (`:92`), `a.i(slice!(1,7,2))` (`:154`), `m.i((1..3,..))` (`:118`), `b.i((None,1))` (`:132`/`:312`), `b.i((Ellipsis,2))` (`:332`). Only `m.i(s![1,2])` (`:196`) is a literal `s!` case not elsewhere visible; elaborated runtime-values uses `m.i(s![p,q])` (`:497`) instead. The `[1,2]` array form is mentioned inline (`:63`) but never shown visibly (doc_draft has it, §4).
- **Intro example** (`:9-22`) overlaps Examples 1-3 for `m.i(1)` and `m.i((..,None))`; `m.i((0..2,2..4))` and `m.i((Ellipsis,-1))` are unique to the intro.
- **Verification placement**: policy §5 skeleton uses hidden `#` verification; HEAD has visible verification lines `assert_eq!(b.i((1,2,3)).to_scalar(), 23)` / `assert_eq!(b[[1,2,3]], 23)` (`:293-294`) and visible `assert!`/`assert_eq!` (`:373-376`), while most blocks hide them.
- **Example count**: 21 runnable examples + 4 compile-fail pairs. After the WIP removal of `# Overload List` the count drops to 20; each remaining block teaches a distinct behavior except the overlap noted above. `# Examples` (4 blocks) vs `# Elaborated examples` (13 blocks) split is otherwise faithful to §5.
- **Heading order**: `# Notes of API accordance` (`:629`) and `# Tips...`/`# Ownership Semantics...` appear before `# Panics` (`:651`). Policy §3 puts `# Panics` before `# Examples` (legacy `# Examples` before `# Panics` is grandfathered); `# Notes` (#10) before `# Panics` (#7) is out of order.
- **Missing `# Device support`**: `slice`/`slice_mut`/`into_slice` are layout+storage-wrapper operations with no host restriction (`indexing.rs:23-29, 46-66`); a statement of uniform device availability is absent. `# Notes` (Array-API/NumPy/RSTSR triple) is present; `# See also` repeats the NumPy link (`:631-632` vs `:670`) — same pattern as the done `trace` exemplar (`trace.rs:151-175`), so low priority.
- **Other checks clean**: `# See also` lowercase, links backticked, no `# Arguments`/`# Errors`/`# See Also`, warning/order notice uses the (a) one-liner in the required position (`:32`). Array-API link is the versioned 2024.12 URL (`:631`), allowed as grandfathered (§7) though touched docs should prefer `/latest/`.
- **WIP already resolves**: both overload tables and Overload List; per-axis table under Parameters; `# Call forms` used. Not yet addressed: Panics/Notes order, intro overlap, visible asserts, missing `# Device support`, `Some(n)`/integer-type imprecision (§2.3), `[]` semantics (§6).

### 2.2 `diagonal` anchor (HEAD `indexing.rs:302-444`) and `DiagonalArgs`

- **Four enumerate the same `diagonal_args` forms**: `DiagonalArgs` doc (`:208-210`), `# Parameters` (`:314-315`), `# Overload List` (`:369-377`), and the Overload List example (`:379-395`). The type doc is the right owner for fields/defaults (§1.2 detail ownership); the anchor should have one call-form presentation.
- **Overload List example repeats Examples**: `a.diagonal(None)`/`a.diagonal(1)` (`:384-387`) duplicate block 1 (`:324-334`); `b.diagonal((0,0,1)).shape()` (`:390-391`) duplicates block 2's `b.diagonal((0,0,1))` (`:344-350`). No distinct behavior is lost by removing it (WIP did).
- **`# Panics` incomplete**: `:405-406` covers axis range/equality and zero-length offset, but omits the actual `ndim >= 2` requirement (`layoutbase.rs:367`, `rstsr_assert!(self.ndim() >= 2, InvalidLayout)`); `# Parameters` also omits the "at least 2-D" input requirement.
- **`# Notes of API accordance` is a 2-bullet listing** (NumPy + RSTSR, `:399-401`) while a real Array-API counterpart exists (`linalg.diagonal`; §6); together with the wrong See-also claim below this violates §7's triple requirement.
- **Wrong counterpart in `# See also`**: `:415` says "Python Array API standard: `diag` (extract, via `__getitem__`)". The Array API extension provides `linalg.diagonal` (last two axes, `offset` only), not `diag`/`__getitem__` (§6).
- **`# See also`/`# Notes` duplicate the NumPy link** (`:399` vs `:414`) — same tree convention as `trace`, low priority.
- **`DiagonalArgs` claim is false**: `:208-210` and Overload List `:376-377` say a tuple may be "any mix of `isize`/`usize`, `i32`, or `i64`"; the impls are only five homogeneous shapes (`:217-231`): `(isize,isize,isize)`, `(usize,isize,isize)`, `(usize,usize,usize)`, `(i32,i32,i32)`, `(i64,i64,i64)`. `(0_i32, 0_isize, 1_isize)` has no impl. The same false claim is in current WIP `indexing.rs:209, 317`.
- **`DiagonalArgs` doc omits `Option<isize>`** (`:247-251`): `Some(offset)` is an accepted form equivalent to the single integer; only `()` and `None` are mentioned.
- WIP `# Parameters` says "TryInto [`DiagonalArgs`]" (`indexing.rs:322`) — actual bound is `impl Into<DiagonalArgs>` (`:435` etc.); `DiagonalArgs` is infallible.
- `# See also` variants listing (`:423-432`) matches all 7 function variants and 8 methods; correct. Order one-liner (`:309`) is accurate; (a) placement is correct.
- **Ownership contract gap**: unlike `slice` (Ownership Semantics table `:508-516`), `diagonal` does not state that `into_diagonal*` consume/reuse storage and `diagonal_mut*` write through; `into_diagonal*` minimal docs (`:274, 495`) only say "See also [diagonal]". The behavior is implemented (same storage reused, `:264-269, 485-490`).

### 2.3 Family-wide / other drift

- **14 associated methods have no docstring** (table §1.3: all `TensorAny::{into_slice,into_slice_f,slice,slice_f,slice_mut,slice_mut_f,into_diagonal,into_diagonal_f,diagonal,diagonal_f,into_diagonal_mut,into_diagonal_mut_f,diagonal_mut,diagonal_mut_f}`). Under §2 associated methods are minimal variants; these render undocumented. The 6 documented ones (`i`, `i_f`, `i_mut`, `i_mut_f`, `get_index`, `get_index_f`) are fine.
- **`i` preference duplicated**: `TensorAny::i` ("recommended way", `:114`) and `basic_indexing.md:6,57` ("preferred call form"/"preferred form") state the same recommendation twice.
- **`into_slice_f` see-also targets `into_slice`** (`:17`) rather than the anchor `slice`, unlike all other `_f` variants (`:34`, `:131`, `:144`, `:255`, `:477`, `:507` target `slice`/`diagonal`).
- **Variant titles differ from anchor**: `slice_f`/`slice_mut*` say ", returning a view"/"mutable view" (`:43, 129, 142`); legacy form acceptable (§2), new variants must reuse anchor title.
- **`into_slice_f`/`into_diagonal*_f`** are fallible variants with no `# Errors`; the anchor's `# Panics` closes with "For a fallible version, use [`<f>`]" (`basic_indexing.md:664`, `indexing.rs:408`, `:630`), so §2 is satisfied at the anchor.
- **`Some(n)` nuance**: `basic_indexing.md:646-647, 660` and `numpy_differences.md:349-350` say "`Some(n)` compiles but always panics". Only `Option<usize>` is convertible: `From<Option<usize>> for Indexer` panics on `Some` (`indexer.rs:32-39`), and `TryFrom<Option<usize>> for AxesIndex<Indexer>` is the only Option impl (`indexer.rs:92`). `Some(2_isize)` does not compile. `None` infers `Option<usize>` (works).
- **"any integer type"** (`basic_indexing.md:479-480`) overbroad: supported integer types are `usize, isize, u32, i32, u64, i64` (`indexer.rs:53`); `u8/i8/u16/i16/u128/i128` have no impl.
- **`[]` host caveat**: `Index`/`IndexMut` require `B: DeviceAPI<T, Raw = Vec<T>>` (`:663, 686`); only CPU serial/faer set `Raw = Vec<T>` (`device_cpu_serial/device.rs:25`, `device_faer/device.rs:63`) — CUDA uses buffers (`crates-device/rstsr-cuda/src/device.rs:720`). `get_index`'s See also states "host devices only" (`:636`); `basic_indexing.md:679` does not.
- **Module header** (`:1-7`) is accurate but omits `get_index`, `i`, `into_slice`, `diagonal_mut`, `index_uncheck`; §1.2 only requires one line, so not a defect.
- **No `# Device support` on any anchor here** (`slice`, `diagonal`, `get_index`); for `get_index` the device distinction is meaningful (`DeviceStorageAPI::get_index`, `device.rs:53-58`; `storage/device.rs:168-174`), since `[]` is host-only.

## 3. Semantics verified from source

### 3.A Index acceptance and conversion (`slice` family)

- **Per-axis indexer `Indexer`** (`rstsr-common/src/layout/indexer.rs:5-16`): `Slice(SliceI)`, `Select(isize)`, `Insert` (re-exported as `NewAxis`, `:19`), `Ellipsis` (`:18`).
- **Rust ranges**: `Range`, `RangeFrom`, `RangeTo` for `isize`, `usize`, `i32`, and `RangeFull` convert into `Indexer`/`AxesIndex<Indexer>` via `Into<SliceI>` (`indexer.rs:23-30, 93-105`; `slice.rs:56-90`). `RangeInclusive` is unsupported (no impl; compile-fail tip `basic_indexing.md:523-551`). `i64`/`u64` ranges are not impl'd either (doc does not claim them).
- **Stepped slices**: `slice!(start, stop, step)`/`slice!(stop)` build `Slice<isize>` (`indexer.rs:494-507`); `SliceI = Slice<isize>` (`slice.rs:15`). `step == 0` raises `InvalidValue` at `dim_narrow` (`indexer.rs:138`).
- **Integers**: `usize, isize, u32, i32, u64, i64` -> `Select(index as isize)` (`indexer.rs:41-53`).
- **`None`**: `Option<usize>` -> `Insert` for `None`, panics for `Some` (`indexer.rs:32-39`); `Some(_)` accepts only `Option<usize>` as above. `NewAxis` is `Indexer::Insert`.
- **Ellipsis**: `Indexer::Ellipsis`; at most one (`indexer.rs:383-386`), replaced by required `Slice(None,None,None)` full slices (`:395-411`), removed when 0 axes remain (`:396-399`).
- **Whole-index containers** (`AxesIndex<Indexer>`): bare single indexer (via `TryFrom<T>`/`From<T>`); 1- to 10-tuples of per-axis indexers, mixed types (`axis_index.rs:181-375`; `impl_from_tuple_to_axes_index!(Indexer)` at `indexer.rs:107`); arrays `[T; N]` and `Vec<T>` of one homogeneous type (`indexer.rs:70-86`); `s!` array of mixed indexers coerced to `&[Indexer]` (`indexer.rs:510-515`; `From<&[T]>` at `axis_index.rs:62-69`).
- **Rejected**: `&Vec<T>` (no `TryFrom<&Vec<usize>>` for `AxesIndex<Indexer>`; only generic `From<&Vec<T>> for AxesIndex<T>` at `axis_index.rs:53-60`, which yields `AxesIndex<T>`, not `AxesIndex<Indexer>`); `()` as an index (only `From<()> for AxesIndex<usize|isize>` at `axis_index.rs:80-85`, no `Indexer` impl); tuple arity >10; 0-tuples (`impl_from_tuple_to_axes_index!` starts at `(F1,)`, `:182-191`). Doc `basic_indexing.md:55,173` says "1 to 10", consistent; empty tuple is not documented as rejected.
- **`dim_slice` algorithm** (`indexer.rs:366-437`): counts slice+select indexers and rejects `count > ndim` (`InvalidValue`-class `ValueOutOfRange`, `:392`); expands Ellipsis to fill missing axes, or appends trailing full slices when no Ellipsis (`:395-411`); processes indexers in reverse tracking `cur_dim` (`:415-431`): `Slice` -> `dim_narrow`, `Select` -> `dim_select`, `Insert` -> `dim_insert` (position `cur_dim`); final internal assert `cur_dim == 0` (`:434`).

### 3.B `slice` / `slice_f` / `slice_mut` / `into_slice` behavior

- **View semantics**: `slice` = `slice_f(...).rstsr_unwrap()` (`:58-66`); `slice_f` = `into_slice_f(tensor.view(), index)` (`:46-54`); `into_slice_f` takes `into_raw_parts()`, computes `layout.dim_slice(index.as_ref())`, and returns `TensorBase::new_unchecked(data, layout)` (`:23-29`). No data copy. `into_slice` reuses the same storage/ownership kind (`TensorBase<S, IxD>`, `:35-41`); `slice_mut` returns `TensorMut` on `&mut` (`:139-152`).
- **Result dimension**: always `IxD` (`:58, 132, 46`) regardless of static `D`; `dim_slice` returns `Layout<IxD>` (`indexer.rs:349, 366`).
- **Axis rules**: range -> `dim_narrow` keeps axis, changes shape/stride/offset (`indexer.rs:120-207`); integer -> `dim_select` normalizes negative (`len + index`), bounds-checks `0..d` (`IndexError`), adds `stride*idx` to offset, drops axis (`:234-262`); `None`/`NewAxis` -> `dim_insert` inserts size-1 axis (`:316-344`); Ellipsis -> full slices; trailing axes untouched if fewer indexers (`:407-410`).
- **Negative/clamping/reverse** (`dim_narrow`, `:120-207`): fast return for `Slice(None,None,None)` (`:129-131`), zero-length axis (`:141-143`); positive step: defaults start 0, stop `len`; negative bounds `max(len+start, 0)`; `start > len` -> empty; `stop > len` -> clamp; formula `(stop-start+step-1)/step`; empty resets start to 0 (`:145-179`). Negative step: default start `len-1`, default stop `-1` sentinel; negative bounds `max(len+start, -1)`; positive start `min(len-1)`; formula `(start-stop-1)/(-step)+1` (`:180-206`). Spot-checked against NumPy 2.5.4: `a[1:4]`, `a[-3:]`, `a[7:20]`->[7,8,9], `a[3:3]` empty, `a[::-1]`, `a[-1::-2]`->[9,7,5,3,1], and on len 5 `a[-6::-1]`->[] / `a[-4::-1]`->[1,0] / `a[4:-1:-1]`->[] match the repo's regression tests (`core_func/indexing/test_indexing.rs:130-150`).
- **Errors/panics** (panic versions via `rstsr_unwrap`, `rstsr-common/src/error.rs:104-115`): non-convertible input = compile error; `step == 0` (`indexer.rs:138`); `>1 Ellipsis` (`:384`); slice+select count `> ndim` (`:392`); integer out of bounds (`:250`); `Some(_)` (`:35`); internal `cur_dim` assert (`:434`). `slice_f` returns those as `Err`; `slice` panics.
- **`Insert` stride depends on input layout, not device order**: `dim_insert` uses `self.f_prefer()` and inserts a stride copied from the neighbouring axis (`indexer.rs:321-340`). Shape/values are unchanged; only a view's stride differs for F-prefer inputs.
- **Order classification: 4(a)**. Values and shape are identical under `RowMajor`/`ColMajor`; the result is a view whose strides follow the *input* layout (not a freshly allocated default-order result). The one-liner at `basic_indexing.md:32` is accurate. Evidence: view implementation `:23-29, 46-54`; layout-only stride math `indexer.rs:176-205, 316-344`; doc tests on F-contiguous input (`doc_slice_views:320-323`); F-contiguous `diagonal` check `numpy_differences_resolved.md:176-180`.

### 3.C `diagonal` / `diagonal_mut` / `into_diagonal*` behavior

- **Arguments**: `diagonal_args: impl Into<DiagonalArgs>` (`:433-444`); conversions as §1.2. `()` -> all `None`; `None`/`Some(offset)` -> offset only; single integer -> offset only; 3-tuple -> all three (`indexing.rs:217-251`). Tuple type combos are only the five listed; "any mix" is false.
- **Defaults**: `offset.unwrap_or(0)`, `axis1.unwrap_or(0)`, `axis2.unwrap_or(1)` (`layoutbase.rs:369-371`) — fixed first-two axes, **not** device-order dependent (contrast `trace`, which overrides unset axes to `(-2,-1)` under RowMajor and `(0,1)` under ColMajor, `trace.rs:20-27`).
- **Preconditions** (`layoutbase.rs:357-376`): `ndim >= 2` (`InvalidLayout`); negative axes normalized (`rstsr_check_axis!`); `axis1 != axis2` (`InvalidValue`).
- **Offset selection** (`:388-399`): negative offsets `-d1+1 .. 0` -> start shifted by `stride1*(-offset)`, length `min(d1+offset, d2)`; non-negative offsets `0 .. d2` -> start shifted by `stride2*offset`, length `min(d2-offset, d1)`; otherwise length 0 at original offset (no panic). Matches NumPy (`item_selection.c:2347-2360`) including offsets past the end.
- **Result shape**: the two selected axes are removed, the other axes kept in original order, and the diagonal (length `d_diag`, stride `t1+t2`) appended as the **last** axis (`:401-414`). 2-D -> 1-D; 3-D `[2,3,4]` with `(0,0,1)` -> `[4,2]` (`doc_diagonal_overloads:513-522`; spot-checked NumPy 2.5.4: same shape and `[[0,16],[1,17],[2,18],[3,19]]`). `# Returns` "dimensionality is one less" is net (2 removed + 1 appended) and correct.
- **View/ownership**: `into_diagonal_f`/`into_diagonal_mut_f` use `into_raw_parts()` + `new_unchecked` (`:264-269, 485-490`); borrowed forms wrap `view()`/`view_mut()` (`:299, 520`). No copy; `diagonal_mut` writes through (`diagonal_mut:526-537, 564-566`; test `doc_diagonal:403-411`).
- **Panics**: ndim<2 (missing from doc), axis out of range, axis1==axis2, conversion failures (none for supported types). `diagonal_f` returns these errors; `diagonal` unwraps.
- **Order classification: 4(a)**. Defaults are fixed `(0,1)`; logical shape/values independent of device order; result is a view whose strides follow the input layout; F-contiguous input/output covered in `doc_diagonal:413-429`; resolved note states the class was checked and found order-independent (`numpy_differences_resolved.md:176-180`). Note: `trace` is (b) because of `trace.rs:20-27`; do not infer `diagonal` order behavior from `trace`.

### 3.D `get_index` / `get_index_f`

- Signature `[usize]` per axis (`:586, 643`); converts to `isize` and calls `layout().index_f` (`:587-589`); `index_f` requires `index.len() == ndim` (`InvalidLayout`, `layoutbase.rs:211`), normalizes negative indices (unreachable from `[usize]`), bounds-checks each axis (`IndexError`, `:217-218`), and checks final offset `>= 0` (`ValueOutOfRange`, `:221`).
- Reads by value via `storage().get_index(i)` (`:589`; trait `DeviceStorageAPI::get_index`, `device.rs:53-58`; `Storage::get_index`, `storage/device.rs:168-174`) — device-generic. Contrast `Index` (`:652-696`) which needs host `Raw = Vec<T>` and returns `&T`.
- `T: Clone` required (`:575-578`); returns `T` (`:586, 643`). Negative coordinates and short index lists are not accepted at this API; use `i()`/`[]` or full-rank unsigned indices.
- **Order classification: 4(a)**. Element selection is by logical axis order; no allocation or order-dependent interpretation; one-liner `:598` accurate. `basic_indexing` `get_index` doc passes `[1,2]` on `[2,3]` -> `5` (`:614-617`), matching `test_get_index_f` (`core_func/indexing/test_indexing.rs:86-106`).

### 3.E Operator `[]`/`[]=` and unchecked access

- `Index<I>` takes one `I: AsRef<[usize]>` (e.g. `[1,2]`, `[1]`), requires length == ndim (`layoutbase.rs:211`), bounds-checks and panics on violation (`layoutbase.rs:229-231`), then checked `Vec` index (`:669-674`). `IndexMut` same for `Tensor`/`TensorViewMut` (`:690-695`). Host-only (`Raw = Vec<T>`). `TensorCow` supports `Index` only.
- **Order: 4(a)** logically (axis-order scalar access); no docstring/order notice of its own (trait impls; §9 exempts trait files from per-trait docs, but these impls are hand-written and not listed in the anchor's Variants — only Related `basic_indexing.md:679`).
- `index_uncheck`/`index_mut_uncheck` (`:715-760`): call `layout.index_uncheck` (no rank/bounds check; `layoutbase.rs:569-594`; panics for shorter index on ndim 0-4, silent zip for ndim>4) then checked `raw.index(i)`/`raw_mut().index_mut(i)` (`:727-729, 756-758`). The in-code comments (`:725-726, 754-755`) state misuse panics rather than corrupts memory; HEAD `# Safety` only says "does not check the validity of the index", WIP's expanded text matches the comments. Both are `pub unsafe fn`; §10 requires `# Safety` (present). Neither is linked from the anchor's See also/Variants.
- **Order: 4(a)** logically; unchecked index is still axis-order.

### 3.F Classification summary

| Anchor / item | Class | Evidence |
|---|---|---|
| `slice` (and `slice_f`, `slice_mut`, `into_slice`, `i`, `i_mut`) | **4(a)** order-independent | view; shape/values from logical indexers; strides follow input layout; no allocation (`indexing.rs:23-29, 46-66`; `indexer.rs:176-205, 316-344`) |
| `diagonal` (and `_f`, `_mut`, `into_*`) | **4(a)** order-independent | fixed defaults (0,1); view; strides follow input; F-contiguous test (`layoutbase.rs:357-415`; `doc_diagonal:413-429`; resolved note :176-180) |
| `get_index`/`get_index_f` | **4(a)** order-independent | axis-order element read; no allocation (`indexing.rs:586-590, 643-645`; `layoutbase.rs:210-223`) |
| `Index`/`IndexMut` | **4(a)** logically (no docstring) | `layout.index` axis-order (`indexing.rs:659-696`; `layoutbase.rs:210-231`) |
| `index_uncheck`/`index_mut_uncheck` | **4(a)** logically (unsafe) | same plus unchecked layout math (`indexing.rs:715-760`; `layoutbase.rs:569-594`) |

**No 4(b) or 4(c) anchor exists in this scope**: none of these functions allocates a new tensor, and none interprets axes by device order (`diagonal` explicitly differs from `trace` here).

## 4. doc_draft twin status

Wiring: `tests/doc_draft/indexing/mod.rs` declares 4 modules (`test_adv_indexing_doc`, `test_array_index_assign_doc`, `test_array_index_doc`, `test_indexing_doc`); `test_indexing_doc.rs` header: "slice twins rewritten (model glm-5.3[1m], 2026-10-06)". All modules run under `cargo test -p rstsr-core --test entry_row_cpu ... -- doc_*`; RowMajor device in every module except `doc_diagonal`'s extra ColMajor sub-case.

| Module (test_indexing_doc.rs) | Covers visible content | Output-string assertions |
|---|---|---|
| `doc_indexing` `:8-43` | older general twin: `m.i(1)`, `m.i((.., slice!(1,3)))`, `m.i((..,None))`, plus `index_select` (advanced indexing; other scout) | value asserts + shape; no `format!` assert |
| `doc_slice` `:45-140` | Examples 1-4 + intro calls (`:93-103`, `second_row`, `top_right`, `last_column`, `expanded`), `None` outer sum, stepped slice | all printed outputs format-asserted except `a.i(2)` (`:66-70` only shape; string is asserted in `doc_slice_overloads:448`) |
| `doc_slice_nd` `:142-183` | 3-D slice, integer drop, 0-dim view, `[]` operator, `i_mut` write-through | `b.i((1..2,...))`, `b.i(1)`, mutable output format-asserted; `b.i((1,2,3))` (`:166-168`) and `b[[1,2,3]]` (`:171-173`) asserted by value only (docstring prints `23` at `:292, :294`) |
| `doc_slice_indexers` `:185-273` | all four range forms, clamping/empty, negative step/reversal, integer axis-drop shapes, `None`, `Ellipsis`, `NewAxis`, placement | every printed output format-asserted (`:201-271`) |
| `doc_slice_views` `:275-340` | view layout asserts (`:289-292`), Debug print (`:295-296`), views-of-views, combined tuple, strided view + `to_contig`, ColMajor input, mutable write-through, `into_slice` | `c` (`:307`), combined (`:311`), mutable parent (`:331`), `into_slice` (`:338`), ColMajor (`:323`) format-asserted; **Debug prints `:295-296` have no string assertion**, yet docstring displays that Debug block (`basic_indexing.md:346-361`) |
| `doc_slice_dynamic` `:342-376` | runtime tuple values, `s![p,q]`, owned `Vec` of 3 axes | all three use `to_scalar()` only (`:359, :366, :374`); docstring displays `8`, `6`, `22` (`:492-503`); no string assertions |
| `doc_slice_overloads` `:433-487` | all HEAD Overload List example snippets + `[1_usize, 2]` array form (`:484-485`) | format-asserted except `b.i(idx.clone())` (`:481-483`, `to_scalar`); array form has no print |
| `doc_diagonal` `:378-431` | Examples 1-3 + ColMajor input and ColMajor-default device (`:413-429`) | `a.diagonal(None/1)`, mutable `c`, F-contiguous, `c_c` format-asserted; `d` (3-D) printed `:399` with shape assert only (`:401`); same output format-asserted in `doc_diagonal_overloads:521` |
| `doc_diagonal_overloads` `:489-524` | `()`, `None`, `±1`, `(0,0,1)` | all format-asserted |
| `doc_adv_indexing` `:526-567` | `index_select`/`take`/`bool_select` | other scope |

Gaps against SKILL §5.1 ("output-string equality is the MUST for output displayed in the docstring"): the Debug block (`doc_slice_views`), runtime-values block (`doc_slice_dynamic`), 0-dim `23` displays (`doc_slice_nd`), and `doc_diagonal`'s 3-D `d` display lack local format assertions (two are covered by another module). These matter if those visible blocks are kept/changed.

If the writer changes examples, update in this order (doc_draft-first):
- Any changed slice example: `doc_slice` / `doc_slice_indexers` / `doc_slice_nd` / `doc_slice_views` / `doc_slice_dynamic`; `doc_slice_overloads` already covers the removed Overload List snippets and may stay as broader executable coverage (policy allows doc_draft > visible).
- Any changed diagonal example: `doc_diagonal` / `doc_diagonal_overloads`.
- **New tests needed if new visible examples are added**: ndim<2 `diagonal` panic (or `diagonal_f` error) and invalid/equal axes; `Some(n)` panic; `diagonal(Some(offset))`; empty-tuple rejection (compile_fail, not doc_draft); `[1,2]` array form as a visible example; `a[[1,2]]` vs `a.i((1,2))` demonstration; Array-API last-two-axes difference example; any device-backend claim (tests run CPU only). Overload-List removal itself requires **no** doc_draft edits.

## 5. Recommended O-classification and consolidation

| Anchor / family | Primary (secondary) | Justification | Consolidation proposals |
|---|---|---|---|
| `slice` (family incl. `_f`, `_mut`, `into_slice`, `i`/`i_mut`) | **O4** (secondary O5) | Behavior-heavy indexing: outer containers (single, 1-10 tuple, `s!`, array/Vec) × per-axis kinds (range, stepped slice, integer, `None`/`NewAxis`, Ellipsis) with nonlocal axis drop/insert/expand/clamp rules (`overload-patterns.md` O4 row; core assignment names indexing APIs O4). Ownership forms (`_mut`, `into_*`) are variants handled on the anchor. | One `# Call forms` for outer containers only; per-axis indexer kinds in `# Parameters` (WIP already does this); delete `# Overload List` + its example (WIP done). Keep `# Examples` 4 blocks (1-D range/int/negative; 2-D tuple + integer drop; `None` + outer-sum broadcasting; stepped slice). Keep elaborated blocks that teach distinct behavior: ranges/clamping, stepped/reverse (negative step), integer-drop vs length-one range + 0-dim + `[]`, `NewAxis` placement, Ellipsis composition, Debug view layout, strided view → `to_contig`, `into_slice` ownership, ColMajor input, chaining + combined tuple, mutable write-through + place-expression, runtime `s!`/`Vec`. Keep the 4 compile_fail+text pairs (inclusive range, `&Vec`, compound-assign place, chained temporaries — four different errors). Merge/trim candidates: intro example overlaps Examples 1-3 (keep if treated as quick tour, otherwise only `m.i((0..2,2..4))`/`m.i((Ellipsis,-1))` are unique); combined-tuple block (`:434-442`, no output) duplicates chaining; Debug block (`:346-361`) and `to_contig` block (`:367-377`) can share one "view/layout" subsection; `into_slice` is shown both elaborated (`:384-392`) and in the ownership table (`:508-516`). Keep ownership table (distinct contract). Consider a `# Device support` sentence (slice is uniform over `DeviceAPI`; `[]` is host-only). |
| `diagonal` (family incl. `_f`, `_mut`, `into_*`) | **O2** (secondary O5) | Three argument-group forms (`()`/`None`, integer offset, `(offset,axis1,axis2)` tuple) select behavior; same `DiagonalArgs` mechanism as `trace`, which is O2 in the core assignments. O1 would also be defensible if reviewed as mild offset/axis variation, but `# Overload List` exists and `trace` precedent favors `# Call forms`. | Keep WIP `# Call forms` (3 forms); `# Parameters` delegates to forms + `DiagonalArgs`; delete `# Overload List` + its example (WIP done). Keep all 3 Example blocks: main diagonal + offset; 3-D `(0,0,1)` shape/values + append-last rule; `diagonal_mut` write-through. Do not drop block 2 — it teaches the remove-two/append-last shape rule. Fix: add Array-API bullet to `# Notes of API accordance`; fix See-also `diag` claim; add ndim<2 panic; fix "any mix" (two places + WIP); fix `TryInto`→`Into`; consider mentioning `Some(offset)` as an accepted form; state (or link) ownership behavior of `into_diagonal*` if kept minimal. Keep order one-liner (a). |
| `get_index` / `get_index_f` | **O0** | One semantic form (one unsigned index per axis); `_f` differs only in failure mode; no tuple/parameter overload. | No overload section; Parameters/Returns suffice (current). Keep single example. Add Array-API bullet to `# Notes` (currently NumPy + RSTSR only) and state the host-vs-device relation to `[]` (`get_index` works on device backends via `DeviceStorageAPI`; `[]` requires `Raw = Vec<T>`). Optionally note that negative indices are not accepted by `get_index` (use `i()`). |
| `DiagonalArgs` | type floor (no O) | Owning type for fields/defaults/conversions; its accepted forms are part of `diagonal`'s O2 call forms. | Fix the "any mix" claim; add `Option<isize>`/`Some(offset)` conversion; keep defaults/fields here (do not repeat in Parameters beyond delegation). |
| `Index`/`IndexMut` impls | not an overload anchor | Trait impls; §9/§1.3 handle operator surfaces via anchors; behavior is scalar multi-index access. | Keep behavior described via anchor Related/elaborated; clarify host-only caveat and the `a[[1,2]]` multi-index semantics (see §6). |
| `index_uncheck`/`index_mut_uncheck` | not an overload anchor (O0 if listed) | Unsafe low-level helpers; `# Safety` mandatory. | Keep WIP Safety text; optionally cross-reference from the anchor (currently unlinked) if treated as public docs; not required by §1.1. |

For the review test in `overload-patterns.md`: after rework, each accepted semantic form should appear exactly once (U4 outer forms in `# Call forms`, per-axis kinds in Parameters, defaults/fields on `DiagonalArgs`), and no visible example should exist only to show bracket/argument syntax (the removed Overload List example is the main one; `s![1,2]` survives in elaborated runtime form).

## 6. NumPy / Array-API counterpart evidence

### 6.1 `slice` (basic indexing)

- **Counterparts**: NumPy `numpy basics.indexing` / `numpy.ndarray.__getitem__` (doc links `basic_indexing.md:632`); Array API `__getitem__` basic indexing (`spec/2024.12/API_specification/indexing.rst`; doc link `:631`).
- **Parity confirmed from NumPy source/docs and spot-checks (NumPy 2.5.4 installed; v2.5.2 checkout)**:
  - negative integer counts from back, valid `[-n, -1]`: `numpy/doc/source/user/basics.indexing.rst:46`; `spec/2024.12/API_specification/indexing.rst:27-37`; rstsr `indexer.rs:249-250`.
  - integer index reduces rank by 1: `indexing.rst:146`; rstsr `indexer.rs:234-262`.
  - `None`/`newaxis` inserts a size-1 axis at its tuple position: `basics.indexing.rst:250-254`; `indexing.rst:166`; rstsr `indexer.rs:316-344`.
  - Ellipsis expands to needed `:` and at most one allowed: `basics.indexing.rst:234`; `indexing.rst:153-155`; rstsr `indexer.rs:383-411`.
  - fewer indexers than axes takes trailing axes whole: NumPy `x[1]` on 2-D returns a row (verified 2.5.4); rstsr `indexer.rs:407-410`. Note: this **matches NumPy but not the strict Array-API rule** at `indexing.rst:168` (index count must equal N except a single ellipsis). If Array-API parity is discussed, state this divergence inline.
  - slicing bounds/clamping and negative steps follow Python: `basics.indexing.rst`; verified cases in §3.B; the repo's regression test comments align with NumPy (`test_indexing.rs:130-150`).
  - `step == 0` invalid: `indexing.rst:47`; rstsr `indexer.rs:138`.
  - out-of-bounds integer: rstsr panics (`IndexError` under `rstsr_unwrap`); NumPy raises `IndexError`; error-taxonomy difference is already registered (`numpy_differences.md:75-92`).
- **Confirmed divergences to consider adding to `numpy_differences.md`**:
  1. **`[]` operator semantics**: rstsr `a[[1, 2]]` is a single multi-index scalar access requiring `len(index) == ndim` (`indexing.rs:652-675`, `layoutbase.rs:210-231`), whereas NumPy `a[[1, 2]]` is fancy indexing selecting rows 1 and 2 (spot-checked 2.5.4: 2x4 result for 3x4 input). `basic_indexing.md:679` cites `a[[1, 2]]` under "scalar element access" without the NumPy contrast; the existing "Basic indexing surface" entry (`numpy_differences.md:343-359`) does not mention it. This is the clearest registry gap in scope.
  2. **Empty tuple index**: rstsr `tensor.i(())` does not compile (no `TryFrom<()>` for `AxesIndex<Indexer>`; `axis_index.rs:80-85` covers only `AxesIndex<usize|isize>`); NumPy `x[()]` is valid (`np.array(5)[()] == 5`; `np.arange(3)[()]` returns the array; spot-checked 2.5.4), and Array API requires empty tuple/ellipsis on rank-0 (`indexing.rst:155`). Not mentioned in the basics entry.
  3. **`get_index` scope**: rstsr takes exactly one unsigned `usize` per axis (`indexing.rs:586, 643`), while the cited NumPy `a[i, j]` accepts negative indices and fewer indices yield subarrays. If Notes keeps `a[i, j]` as the counterpart, the unsigned/full-rank restriction should be stated; it is also a surface-difference candidate for the basics entry.
  4. **`Some(n)` precision**: `numpy_differences.md:349-350` and `basic_indexing.md:646-647, 660` say `Some(n)` compiles; only `Option<usize>` does (`indexer.rs:32-39, 92`). Not a NumPy divergence but overbroad as written; suggest tightening both (doc + registry, though I did not edit).
  5. **`[]` host-only**: `Index`/`IndexMut` require `B::Raw = Vec<T>` (`indexing.rs:663, 686`; `device_cpu_serial/device.rs:25`, `device_faer/device.rs:63`; CUDA `crates-device/rstsr-cuda/src/device.rs:720`); `basic_indexing.md:679` omits this while `get_index` See also states it (`indexing.rs:636`).
- **Claim "every rule verified against NumPy 2.5.2 matches"** (`basic_indexing.md:636-638`): the version is stated (good per §7), and the pinned NumPy is v2.5.2 (`numpy_coverage.csv:2`). However, tracked NumPy parity coverage for `TestIndexing` is only `test_single_int_index` and `test_ellipsis_index` (`numpy_coverage.csv:204-205`) plus array-indexing rows (`:206-209`); the remaining rules are covered by rstsr-authored `custom_indexing` tests (`core_func/indexing/test_indexing.rs:44-150`) and `doc_draft` twins, not a NumPy oracle. I could not confirm "every rule" from a systematic test; the sampled rules I re-ran against NumPy 2.5.4 matched. Recommend either keeping the claim scoped to tested rules or citing the tests; evidence owner for the pin is `numpy_coverage.csv`.
- **Navigation**: Array-API link uses `2024.12` (`basic_indexing.md:631`); grandfathered per §7. If the anchor is touched, `/latest/` is the canonical navigation target; pin semantics remain owned by `numpy_coverage.csv` (v2.5.2).

### 6.2 `diagonal`

- **Counterparts**: NumPy `numpy.diagonal(a, offset=0, axis1=0, axis2=1)` (`numpy/_core/fromnumeric.py:1709`); Array API **`linalg.diagonal(x, /, *, offset=0)`** — an extension (`spec/2024.12/extensions/linear_algebra_functions.rst:48, 97`; same in 2022.12-2025.12), tested with last-two-axes semantics in `array-api-tests/array_api_tests/test_linalg.py:243-271`; migration guide maps `np.diagonal(x)` -> `xp.linalg.diagonal(x)` (`spec/draft/migration_guide.md:291`).
- **NumPy parity confirmed from v2.5.2 source** (`numpy/_core/src/multiarray/item_selection.c:2316-2408`): ndim<2 -> ValueError "diag requires an array of at least two dimensions" (`:2321-2325`); negative axes adjusted (`:2328-2334`); `axis1 == axis2` -> ValueError (`:2335-2338`); offset<=/>= formulas (`:2347-2360`); result removes axis1/axis2 and appends diagonal at the end (`:2378-2385`); out-of-range offset yields length 0 (`:2357-2359`); returned view is read-only (`:2404-2407`; test `test_multiarray.py:3972-3977`). RSTSR implements the same selection (`layoutbase.rs:357-415`), defaults `(0,1)` matching NumPy (`:369-371`), and appends last (`:411-412`). Shape/value spot-check `[2,3,4]` with `(0,0,1)` -> `[4,2]` matches (`numpy 2.5.4` and `doc_diagonal_overloads:513-522`).
- **Writeability**: both `rt::diagonal` (immutable `TensorView`) and `np.diagonal` (read-only view) are read-only. RSTSR additionally offers `diagonal_mut`/`into_diagonal_mut` write-through (`indexing.rs:523-566`) with no `np.diagonal` counterpart (NumPy uses `fill_diagonal`). This is an extension, not a contradiction for the mapped read operation; mention only if `diagonal_mut` is mapped to NumPy.
- **Doc defects confirmed**:
  - `# See also` `:415` "Python Array API standard: `diag` (extract, via `__getitem__`)" is wrong: the counterpart is the linalg extension `linalg.diagonal`; no `diag` function exists in the spec (grep 2022.12-2025.12).
  - `# Notes of API accordance` `:397-401` omits Array-API, although a counterpart exists; §7 requires the triple. Differences to state: Array-API `linalg.diagonal` has no `axis1`/`axis2` and operates on the **last two** axes, whereas RSTSR defaults to the **first two** (like NumPy); pass an explicit `(offset, axis1, axis2)` to align for ndim>2. RSTSR also packs `(offset, axis1, axis2)` into one argument rather than three positional parameters. Array-API offset-out-of-range -> last-axis size 0 (`test_linalg.py:249-260`), matching RSTSR.
- **Registry/coverage gaps (no edits made)**:
  - No `## diagonal` / `## diag` entry for `np.diagonal` in `numpy_differences.md` (grep finds only `diag` mentions in resolved notes). `diag`'s parity is tracked via `TestDiag` (`numpy_coverage.csv:133`), but NumPy's `test_diagonal`, `test_diagonal_view_notwriteable`, `test_diagonal_memleak` (`numpy/_core/tests/test_multiarray.py:3949-3984`) have **no** `numpy_coverage.csv` row, and no `core_func` parity test calls `.diagonal` (grep: only `test_tri.rs:72` uses "diagonal" in a test name; `test_diag.rs` tests `rt::diag`). RSTSR `diagonal` coverage is doc_draft twins only.
  - Resolved notes record two past `Layout::diagonal` parity bugs (negative-offset range `:143-160`; super-diagonal gated on rows `:300-316`) and state `diag`/`diagonal` were checked order-independent with F-contiguous twins (`:176-180`). Current source contains the fixed gates `(-d1+1..0)` and `(0..d2)` (`layoutbase.rs:388, 393`). No behavior divergence remains for the mapped read function.
- **Unconfirmed claim**: "the diagonal axis is appended as the last axis, as in NumPy" — confirmed. `diagonal`'s Panics "as in NumPy" for zero-length offset — confirmed.

### 6.3 `get_index`

- Counterpart cited: NumPy `a[i, j]` (`__getitem__`, `arrays.indexing.html`, `indexing.rs:622`). Array API counterpart exists (`indexing.rst:140-149`: integer index reduces rank by 1; rank-1 integer on 1-D returns rank-0), but no Array-API bullet is present. `get_index` returns `T` by value, analogous to NumPy scalar extraction (`a[i, j]`), not to Array API's rank-0 array rule. Differences: full-rank/unsigned requirement (§6.1 item 3); host/device availability vs `[]`; no negative indices at the API even though `layout.index_f` supports them (`layoutbase.rs:217`). `# Panics` (`:625-628`) matches `index_f` (`InvalidLayout`, `IndexError`) and `rstsr_unwrap` panic.

### 6.4 `DiagonalArgs`

No external counterpart; it is the RSTSR argument record for `diagonal` (and used by `trace` too, `trace.rs:20-30`). Note for consistency: `trace` overrides unset axes by device order (`trace.rs:20-27`), while `DiagonalArgs`' own doc says defaults `(0, 1)` (`indexing.rs:205-206`); this is accurate for `diagonal` (which uses `layout.diagonal` defaults directly; `indexing.rs:265-266, 433-444`) but not for `trace`'s unset axes. The C1 scout already flagged the same type-doc wording (PHASE3-C1-SCOUT-D §0.A).

## 7. Open uncertainties (with missing evidence)

1. **No build/doctest/doc_draft run** (read-only constraint). Doctest compile/pass status of HEAD and WIP examples, and rustdoc warnings for intra-doc links (`[`s!`]`, `[`slice!`]`, `[`Ellipsis`]`, `[`NewAxis`]`, `[#Call forms](#call-forms)` etc.) are unverified. Supporting source: macros re-exported at `rstsr-common/src/prelude_dev.rs:32-35` and `prelude.rs:24`; `Ellipsis`/`NewAxis` at `prelude.rs:17`; heading-anchor links already existed at HEAD. Missing: `cargo test -p rstsr-core --doc`, `cargo doc -p rstsr-core` output, and the entry-binary `doc_*` run.
2. **Displayed output not re-executed**: Debug string at `basic_indexing.md:352-358` was not reproduced; `doc_slice_views:295-296` does not string-assert it. Other outputs were cross-checked by reading assertions/tests and spot-checking NumPy; they were not run here.
3. **Compile-time acceptance inferred, not compiled**: `m.i(s![...])`, `m.i([1,2])`, `m.i(Ellipsis)`/`m.i(NewAxis)` single forms, `a.i(())` rejection, `Some(2)` inference to `Option<usize>`, `(i32,isize,isize)` tuple rejection for `DiagonalArgs`. Evidence is the impl lists (`indexer.rs:32-107, 510-515`; `axis_index.rs:23-27, 80-85, 181-375`; `indexing.rs:217-251`); no compile probe was run.
4. **`Option<usize>` inference**: whether bare `None` in all argument positions (`a.i(None)`, `a.diagonal(None)`) unambiguously resolves is inferred from the examples/tests; not compiled here.
5. **Error variants observed by panic**: `rstsr_unwrap` panics (`rstsr-common/src/error.rs:104-115`); exact codes (`InvalidLayout` for rank mismatch/ndim<2, `InvalidValue` for step 0/equal axes/multiple ellipsis, `ValueOutOfRange` for too many indexers, `IndexError` for integer OOB) come from `rstsr_assert!`/`rstsr_pattern!` sites (`layoutbase.rs:211, 367, 376`; `indexer.rs:138, 250, 384, 392`); not exercised.
6. **Array API `linalg.diagonal` generated page URL**: local `~/Git-Others/array-api` has the autosummary entry but not generated pages in `spec/2024.12`; signature/last-two-axes semantics were taken from conformance tests (`array_api_tests/test_linalg.py:243-271`) and the migration guide. Exact semantic-pin version for the claim should be chosen and verified when writing the link.
7. **NumPy version mixing**: pinned evidence is v2.5.2 (`numpy_coverage.csv:2`; checkout tag v2.5.2); the Python spot-checks used installed 2.5.4. Sampled rules agreed; not an exhaustive 2.5.2 re-run.
8. **Writer is mid-edit**: worktree changed during scouting (05:26-05:28) and may change again. All inventory/line numbers are HEAD; re-check the working tree before applying §2/§5 recommendations. The two WIP defects quoted in §0 (§2.2) were current at 05:28.
9. **Intended `Index` coverage**: `Index` for `TensorCow` but no `IndexMut` (`:652-696`); whether a gap or intentional is undocumented; no tests cover `[]` on `TensorCow` in scope.
10. **Device-backend behavior**: `slice`/`diagonal`/`get_index` are device-generic by trait bounds and storage-wrapper construction, but I did not verify a non-host backend implementation or test; `[]` host-only is supported by `Raw = Vec<T>` bounds and known CPU/CUDA `Raw` types. Any `# Device support` statement should be checked against the device crates before claiming uniform coverage.
11. **Unchecked-access memory safety**: inferred from `layoutbase.rs:554-594` and checked `Vec` indexing (`raw.index`), plus in-code comments (`indexing.rs:725-726, 754-755`); no miri/UB audit. WIP Safety text is consistent with this reading.
12. **`diagonal` ownership table**: `into_diagonal*` reuse of storage is inferred from `into_raw_parts` + `new_unchecked`; whether the anchor should state ownership (as `slice` does) is a policy/design decision left to the writer.

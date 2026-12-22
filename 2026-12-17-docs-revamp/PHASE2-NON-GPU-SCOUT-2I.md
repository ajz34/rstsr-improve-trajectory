# PHASE2-NON-GPU-SCOUT-2I

Date: 2026-12-19
Scope: Phase 2 non-GPU package 2I (Rust buffers, logical views, raw pointers,
lifetimes, FFI checks, and the bounded DLPack interop subsection).
Repository: `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp` (HEAD `3fcb06a4`).
Working-tree version: `0.11.0-alpha.1` plus post-release documentation commits.
Listing execution version: `rstsr` / `rstsr-core` `0.10.4` from crates.io
(`book/Cargo.lock`), `rstsr-openblas` `0.10.4`, `DeviceFaer` (CPU default),
`rstsr-core` feature `row_major`.

Files touched (only these):
- appended to `book/listings/features-default/tests/tensor_rust_conversion.rs`
  (4 new tests, 4 new anchors; the 304-line diff is a pure append after the
  pre-existing 308 lines; no existing anchor or test was modified);
- this report.

No `.mdx`, `sidebars.js`, `book/Cargo.toml`, or `book/Cargo.lock` was touched.
`cargo fmt` was not run. No commits, pushes, fetches, rebases, or worktrees were
made.

Registry abbreviation used below: `reg/` =
`~/.cargo/registry/src/rsproxy.cn-e3de039b2554c837/`. Line numbers without a
version prefix are the working tree (HEAD `3fcb06a4`). References to `reg/...`
are the crate sources Cargo actually compiled for the listings.

## 0. Result summary

Test command (from `book/`):

```
RUST_BACKTRACE=1 RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 \
RUSTFLAGS="-l openblas -l gomp -l lapack" \
cargo test -p features-default --test tensor_rust_conversion \
  -- --nocapture --test-threads=1
```

Result: `15 passed; 0 failed; 0 ignored` (11 pre-existing tests + 4 new tests).

New anchors (test function, anchor line range):

| Anchor | Test | Anchor lines |
| --- | --- | --- |
| `raw_storage_01` | `example_raw_storage` | `tensor_rust_conversion.rs:312-377` |
| `raw_select_01` | `example_raw_select` | `tensor_rust_conversion.rs:382-418` |
| `raw_ffi_check_01` | `example_raw_ffi_check` | `tensor_rust_conversion.rs:423-518` |
| `raw_lifetime_01` | `example_raw_lifetime` | `tensor_rust_conversion.rs:523-611` |

`dlpack_interop_01` was **not** added: no executable path exists in the listing
crate's standard configuration. Verdict and crate facts are in section 6.

Checks run:
- Scripted hard-rule check over the four new anchors: each has all its
  assertions before its first `println!` (assert counts: 17, 8, 35, 22; zero
  assertions after the first print in any new anchor).
- Scripted stdout-comment check: every `// output:` block matches the captured
  stdout exactly, including leading spaces in matrix rows.
- `git diff --check`: clean. No em dash, en dash, absolute local path, or
  trajectory/benchmark reference in the added lines.

## 1. Source evidence

### 1.1 Backing storage versus logical tensor

- `rstsr-core/src/tensorbase.rs:27-35` (`TensorBase { storage, layout }`) and
  `:43-80` (`Tensor`, `TensorView`, `TensorViewMut`, `TensorCow`, `TensorArc`):
  the tensor is a storage plus a `Layout`; only the layout carries shape,
  stride, and offset.
- `rstsr-core/src/tensorbase.rs:150-165`: `offset()`, `ndim()`, `size()`;
  `:180-188`: `c_contig()`, `f_contig()`, `c_prefer()`, `f_prefer()`.
- `rstsr-common/src/layout/layoutbase.rs:153-206`: `ndim_of_f_contig`,
  `ndim_of_c_contig`, `f_contig`, `c_contig`. The `*_contig` predicates require
  each non-singleton stride to equal the accumulated element count in that
  order (exactly packed, NumPy-style flags; singleton-axis strides are ignored).
  `c_prefer`/`f_prefer` (`:90-146`) are weaker preference tests and are not a
  substitute for a packed-buffer check.
- `rstsr-core/src/tensor/manipulation/transpose.rs:172-190`: `into_transpose`
  permutes shape and stride only; `:146-160` `transpose` returns a view. No data
  movement. On the listing's 2x3 row-major tensor, `into_transpose([1, 0])`
  gives shape `[3, 2]`, stride `[1, 3]`, offset `0`, while the Vec stays
  `[1, 2, 3, 4, 5, 6]`.
- `rstsr-core/src/tensor/indexing.rs:129` (`i`) and `:691-706` (`Index<I>` for
  `Tensor`, `TensorView`, `TensorViewMut`, `TensorCow`): indexing maps the
  logical index through `self.layout().index(...)` and then reads
  `raw.index(i)`. This is the logical-order element access; it is not a raw
  slice read.
- `rstsr-core/src/tensorbase.rs:237-257`: `data()` returns `&R`, `raw()` returns
  `&B::Raw`, `raw_mut()` returns `&mut B::Raw` (requires `DataMutAPI`). On CPU
  devices `B::Raw = Vec<T>` (`rstsr-core/src/device_faer/device.rs:65`,
  `device_cpu_serial/device.rs:26`, `crates-device/rstsr-openblas/src/device.rs:56`),
  so `raw()`/`raw_mut()` are storage-order accesses.
- `rstsr-core/src/storage/data.rs:130-152`: `DataRef<'a, Vec<T>>::as_slice_ref`
  returns `&'a [T]` over the backing buffer (for `TrueRef`) or over the fabricated
  `Vec` (for `ManuallyDropOwned`) without any layout traversal. It is implemented
  only for `DataRef<'a, Vec<T>>`; an owned tensor's `data()` is
  `DataOwned<Vec<T>>` and has no `as_slice_ref`. `raw().as_slice()` or
  `view().data().as_slice_ref()` are the slice-access forms. The anchor uses
  `tensor.view().data().as_slice_ref()` for the owned tensor.
- `rstsr-core/src/tensor/ownership_conversion.rs:833-895`: `as_ptr()` returns the
  storage base advanced by `layout.offset()`, not a logical gather; `as_mut_ptr()`
  likewise. HEAD documents that on device-memory backends this is a device
  address that must not be host-dereferenced; 0.10.4 only exposes `as_ptr` /
  `as_mut_ptr` when `Raw = Vec<T>` (`reg/rstsr-core-0.10.4/src/tensor/ownership_conversion.rs:664-684`).
  Empty storage yields a dangling aligned pointer; an empty layout over non-empty
  storage returns the address at the layout offset.
- `rstsr-common/src/layout/layoutbase.rs:238-261`: `bounds_index()` returns the
  half-open addressed span `[min, max)`; errors if the minimum is negative.
  `Layout::new` (`:432-447`) validates both bounds and strides. `new_f`
  (`tensorbase.rs:210-219`) checks strides and `idx_max <= storage.len()`;
  `new_unchecked` (`tensorbase.rs:106-117`) explicitly skips these checks.

Anchor `raw_storage_01` therefore asserts, for a transposed tensor:
storage `[1, 2, 3, 4, 5, 6]` versus logical row-major traversal
`[1, 4, 2, 5, 3, 6]`; that `raw()`, `data().as_slice_ref()`, and `as_ptr()`
agree on the storage/base pointer; that logical `(0, 1) = 4` lives at
`base + stride[1] = base + 3`; that an offset slice has offset 1, the same
storage, and pointer `base + 1`; and that `raw_mut()[1] = 20` shows up as logical
element `(1, 0)` while logical `(0, 1) = 4` is untouched.

### 1.2 Safe selection: element access, iterators, to_vec/into_vec, raw

- Element access: `Index<I>` as above (`indexing.rs:691-706`).
- Iterators: `rstsr-core/src/tensor/iterator_elem.rs:13-26` (`IterVecView`
  yields `&'a T`), `:64-100` (`iter_with_order_f`, `iter_with_order`, `iter_f`),
  and `:112-186` (`iter` documentation). Iterators traverse the layout in the
  requested order (`TensorIterOrder::C`/`F`/`A`/`K`/`G`), using
  `self.data().as_slice_ref()` (`:80`) plus `IterLayout`; they yield logical
  elements, not address order. `iter()` uses the device default order, so the
  anchor pins `iter_with_order(TensorIterOrder::C)` for order-independent output.
  Direct `iter()`/`indexed_iter()` forms exist on owned tensors (`:207-213`),
  and `TensorView::iter()` carries the owner lifetime `'a` (`:64-110`).
  - `to_vec` / `into_vec`: both accept 1-D only and raise `InvalidLayout` for
  higher dimensions (`reg/rstsr-core-0.10.4/src/tensor/ownership_conversion.rs:447-448`,
  `:510-511`, `:534-535`; working tree `ownership_conversion.rs:475`, `:542`,
  `:637`, `:652`, `:736`).
  Executable 0.10.4:
  - `TensorAny::to_vec(&self) -> <B as DeviceRawAPI<T>>::Raw` (`reg/.../ownership_conversion.rs:499`)
    copies via `to_raw_f` (`:447-461`); on CPU this is `Vec<T>`.
  - `Tensor::into_vec(self) -> Vec<T>` (`:586`) moves the buffer when layout
    covers the storage (`idx_min == 0 && idx_max == storage.len() && idx_max ==
    size && stride[0] > 0`, `:538`), otherwise gathers (`:540-546`).
  - 0.10.4 has no `TensorView::into_vec`; only `Tensor` has `into_vec` (verified
    by searching the 0.10.4 source for `fn into_vec`).
  Working tree HEAD:
  - `TensorAny::to_vec(&self) -> Vec<T>` (`ownership_conversion.rs:575-636`);
    `to_raw`/`to_raw_f` own the raw-returning forms (`:474`, `:527`).
  - `Tensor::into_vec` (`:651-725`) and `TensorView::into_vec` (`:726-750`) both
    return host `Vec<T>`; they require `DeviceToCpuAPI` (`:580`, `:728`).
  In both versions the 1-D flipped tensor `[6, 5, 4, 3, 2, 1]` with stride `-1`
  and offset `5` yields logical order, while `raw()` still yields storage order
  `[1, 2, 3, 4, 5, 6]`.
- Anchor `raw_select_01` pinpoints one case each: element access
  (`[[0, 1]] == 4`), iterator (`[1, 4, 2, 5, 3, 6]`), `to_vec` and `into_vec`
  (`[6, 5, 4, 3, 2, 1]` on the flipped 1-D tensor), and raw (`[1, 2, 3, 4, 5, 6]`).

### 1.3 Checks before handing a pointer to FFI

- Predicates: `c_contig` / `f_contig` (`tensorbase.rs:180-188`, exact packed
  layouts; see 1.1), `offset()` (`:150`), `size()` (`:162`), `stride()`.
- Storage length: `Storage::len()` (`rstsr-core/src/storage/device.rs:119`,
  device-generic element count); `raw().len()` (`Vec<T>` length on CPU). The
  anchors are CPU-only and use `raw().len()`; prose should avoid implying that
  `raw().len()` is the element count for non-CPU `Raw` types.
- Pointer: `as_ptr()` is storage base + layout offset; `raw().as_ptr()` is the
  storage base. Passing `raw_mut()` directly to C uses base 0 and ignores both
  the layout offset and the stride, which is the bug shown by existing
  `example_raw_error_usage_3`.
- Length checks: for a packed layout, the span from the offset is
  `offset + size` elements (so `offset + size <= storage_len`); for a strided
  layout the reachable span is
  `offset + sum((shape[d] - 1) * stride[d] for positive strides)` plus the
  negative-stride lower bound, which can be larger than `size`. The anchor
  computes the upper index explicitly for the padded 2x2 submatrix.
- Leading dimension: for a column-major (F) callee, the column lead is
  `stride[1]`, not `shape[0]`; for a row-major (C) callee, the row lead is
  `stride[0]`, not `shape[1]`. For the 2x2 submatrix `shape [2, 2]`, `stride
  [1, 3]`, `lda = 3`.
- `to_contig(order)` (`rstsr-core/src/tensor/manipulation/to_contig.rs:11-45`,
  `:168-178`, `:247-250`): if the requested order is already contiguous by the
  NumPy-style flags, it returns a view with singleton strides normalized and the
  same offset; otherwise it copies into a fresh packed layout with offset 0. It
  never silently keeps a nonzero offset for the non-contiguous copy path. The
  anchor's `sub.to_contig(ColMajor)` copies and yields `f_contig = true`,
  offset 0, `raw().len() = size() = 4`, stride `[1, 2]`.

Anchor `raw_ffi_check_01` checks, on a column-major 3x3 tensor:
- parent: `f_contig=true`, `c_contig=false`, `offset=0`, `raw_len=9`,
  `as_ptr() == raw().as_ptr()`;
- column slice `i((.., 1..3))`: `shape=[3, 2]`, `stride=[1, 3]`,
  `f_contig=true` (packed, correctly offset), `offset=3`, `size=6`,
  `offset + size == raw_len`, `as_ptr() == base + 3`;
- strided submatrix `i((1..3, 1..3))`: neither C nor F contiguous, `offset=4`,
  `stride=[1, 3]`, `lda=stride[1]=3`, last reachable index 8 < 9, span from
  offset 5, `as_ptr() == base + 4`;
- copy fallback: `to_contig(ColMajor)` yields packed F-order with offset 0 and
  base pointer, same logical values.

### 1.4 Manual construction, `ManuallyDrop` views, ownership and lifetimes

- `rstsr-core/src/storage/data.rs:18-22`: `DataRef` is either
  `TrueRef(&'a C)` or `ManuallyDropOwned(ManuallyDrop<C>)`; `DataMut` has the
  mutable analog (`:24-27`).
- `:82-100`: `DataRef::from_manually_drop` contract says the wrapped data must
  remain valid for the declared `'a`; the `ManuallyDrop` wrapper guarantees it is
  never freed here. `:102-127`: `is_true_ref`, `is_manually_drop_owned`, and
  `try_as_true_ref` (returns `Some(&'a C)` only for `TrueRef`; `None` for the
  fabricated variant). `:130-152`: `as_slice_ref` re-derives `&'a [T]` from the
  fabricated Vec's pointer and length; it is documented sound for both variants
  under the contract.
- `:359-369`: `DataAPI::raw` for `DataRef` returns `&Self::Data` tied to the
  `&self` borrow; only `as_slice_ref` and `try_as_true_ref` carry the longer `'a`.
- `:164-176`: `DataMut::from_manually_drop` has the analogous contract (valid
  and exclusively borrowable for `'a`); `:208-230` `into_slice_mut` re-derives
  `&'a mut [T]`.
- `:371-388`: `DataCloneAPI` for `DataRef`: `into_owned` / `into_shared` clone
  `C` (`TrueRef`) or `ManuallyDrop::into_inner(raw.clone())` (fabricated
  variant), i.e. an owned copy is allocated, never the borrowed buffer. `DataRef`
  itself implements neither `Drop` nor `Clone`; the `ManuallyDrop` field means
  dropping a view never frees the wrapped buffer.
- `rstsr-core/src/tensor/asarray.rs:577-600`: `asarray` for `(&'a [T], Layout,
  &B)` fabricates `Vec::from_raw_parts(ptr, len, len)`, wraps it in
  `DataRef::from_manually_drop(ManuallyDrop::new(raw))`, and constructs
  `TensorView<'a, T, B, IxD>` through `TensorView::new_f`, which validates the
  layout against `len`. `:601-618` is the shape overload; `:748-775` and
  `:777-794` are the mutable-slice analogs. 0.10.4 has the same body
  (`reg/rstsr-core-0.10.4/src/tensor/asarray.rs:515-544`, `:546-562`,
  `:693-720`, `:722-738`).
- `rstsr-core/src/tensorbase.rs:106-117`: `new_unchecked` is unsafe and skips
  storage and layout validation; `:210-226`: `new_f` checks strides and
  `bounds_index <= storage.len()`, `new` unwraps it.
- `rstsr-core/src/tensor/ownership_conversion.rs:60-67`: `view()` wraps
  `self.data().as_ref()` (default `DataAPI::as_ref` builds `DataRef::TrueRef`)
  and uses `new_unchecked` because the source tensor was already validated. A
  view of an owned tensor is therefore the `TrueRef` variant; `asarray` over a
  slice is the `ManuallyDropOwned` variant.
- `:285-292`: `into_owned` moves/clones when the layout covers the storage and
  gathers otherwise; `:375-377`: `to_owned` is `view().into_owned()`. For the
  fabricated view with a covering layout, `to_owned` reaches
  `DataRef::ManuallyDropOwned(raw) => DataOwned::from(ManuallyDrop::into_inner(raw.clone()))`,
  a fresh allocation. In the anchor, the copy pointer differs from the source
  pointer and the original Vec is unchanged after all views and copies are
  dropped.
- `:452-461`: `force_mut` is an unsafe escape hatch that aliases data behind a
  shared reference; caller must guarantee unique access while the returned
  `TensorMut` is alive.
- `rstsr-core/src/device_faer/conversion.rs:10-27` and `:53-80`: third-party
  conversions use the same non-owning fabricated-Vec approach (`MatRef` ->
  `TensorView` uses `Vec::from_raw_parts` + `ManuallyDrop` + `new_unchecked`
  after a manual `bounds_index` check); the owned `Mat` conversion copies
  (`:111-140`, with the allocation-layout rationale at `:85-99`).
- Anchor `raw_lifetime_01` asserts:
  - the slice-backed `asarray` view is `ManuallyDropOwned` (not `TrueRef`),
    `try_as_true_ref().is_none()`, and its `as_slice_ref()`/`raw()` point at the
    source Vec's buffer;
  - `as_slice_ref()` returns a slice that outlives the temporary view value
    (`&'a [T]` carries the owner borrow);
  - manual construction with `DataRef::from_manually_drop` + `TensorView::new`
    matches the source pointer and logical values;
  - a layout exceeding the buffer is rejected by `new_f` (the comparison used in
    the anchor fails: offset 3 with shape `[2, 3]`, stride `[3, 1]` has
    `idx_max = 9 > 6`);
  - `to_owned` gives an independent pointer and the original Vec survives;
  - a view of an owned tensor is `TrueRef` with the same pointer;
  - the source buffer still has its original values and pointer after drops.

What is required / what is unsound (for prose):
- Required for a `ManuallyDrop`-based view: (1) the underlying allocation is
  valid, initialized, and unmodified for the full declared lifetime `'a` (the
  owner outlives the view and every reference obtained from it); (2) the
  fabricated Vec is never dropped, resized, or grown, which `ManuallyDrop` and
  the source's drop/ownership paths satisfy; (3) the layout is within the
  buffer bounds, which `new`/`new_f` check and `new_unchecked` does not;
  (4) for manual `Vec::from_raw_parts`, the pointer must actually satisfy
  `Vec`'s safety preconditions (global-allocator allocation, capacity matching
  the allocation). The source comment at `asarray.rs:587-590` states the
  never-deallocated/never-resized guarantee and the `new_f` check; it does not
  verify allocator origin or the original owner's capacity.
- Unsound: using a view after the owner is dropped, reallocated, or mutated;
  constructing `TensorView<'static, ...>` over a shorter-lived buffer (the
  fabricated variant does not carry the borrow, so the compiler cannot enforce
  `'a`); calling `new_unchecked` with an unverified layout or storage; using
  `force_mut` while other references are live.
- Current source guarantees: `asarray(&[T])` returns a `TensorView<'a, ...>`
  borrowing the input slice and validates layout bounds; `ManuallyDropOwned` is
  never freed; `as_slice_ref` only re-derives pointer/length; `try_as_true_ref`
  refuses to hand out a persistent `&'a Vec` for the fabricated variant; copying
  out (`to_owned`/`into_owned`) clones rather than steals; `raw()`/`raw_mut()`
  touch storage order, not logical order.

### 1.5 DLPack crate (details in section 6)

- `crates-interop/rstsr-cpu-dlpack/src/lib.rs:1-52`: pure-Rust CPU DLPack
  interchange; host owns PyCapsule boxing; export directions (`into_dlpack`,
  `to_dlpack_shared`, `to_dlpack_shared_view`, `to_dlpack_copy`), import
  (`from_dlpack_versioned_f`, `from_dlpack_legacy_f` -> read-only `TensorDlpack`
  owning producer lifetime); DLPack 1.0 subset, `kDLCPU` mapping.
- Implementation evidence is listed with the verdict in section 6.

## 2. Final anchors and exact printed output

All four anchors live in `book/listings/features-default/tests/tensor_rust_conversion.rs`
and each test has all assertions before its first `println!`.

### 2.1 `raw_storage_01` (`example_raw_storage`, lines 312-377)

Prints (exact stdout, harness prefix omitted):

```
logical order = [1, 4, 2, 5, 3, 6]
offset view logical = [2, 5, 3, 6]
raw before = [1, 2, 3, 4, 5, 6]
data slice before = [1, 2, 3, 4, 5, 6]
[[ 1 4]
 [ 20 5]
 [ 3 6]]
raw after = [1, 20, 3, 4, 5, 6]
```

### 2.2 `raw_select_01` (`example_raw_select`, lines 382-418)

Prints:

```
element [0, 1] = 4
iterator (C order) = [1, 4, 2, 5, 3, 6]
to_vec = [6, 5, 4, 3, 2, 1]
into_vec = [6, 5, 4, 3, 2, 1]
raw = [1, 2, 3, 4, 5, 6]
```

### 2.3 `raw_ffi_check_01` (`example_raw_ffi_check`, lines 423-518)

Prints:

```
parent: f_contig=true, c_contig=false, offset=0, raw_len=9
cols: f_contig=true, c_contig=false, offset=3, size=6, raw_len=9
sub: f_contig=false, c_contig=false, offset=4, stride=[1, 3], lda=3, last=8
packed: f_contig=true, offset=0, size=4, raw_len=4, stride=[1, 2]
sub = [[ 5 8]
 [ 6 9]]
packed = [[ 5 8]
 [ 6 9]]
```

### 2.4 `raw_lifetime_01` (`example_raw_lifetime`, lines 523-611)

Prints:

```
slice view: fabricated=true, true_ref=false
as_slice_ref slice = [1, 2, 3, 4, 5, 6]
out-of-bounds layout rejected = true
owned copy pointer differs = true
owned view: true_ref=true, same_pointer=true
owned raw = [10, 20, 30, 40, 50, 60]
source after drops = [1, 2, 3, 4, 5, 6]
```

## 3. Working tree (HEAD) versus executable 0.10.4

Cargo actually compiled the crates.io `0.10.4` versions. The working tree is
`0.11.0-alpha.1` plus post-release documentation commits. The following
differences matter for this page; all other behavior used by the anchors is
identical in both versions.

| Topic | 0.10.4 (executed) | HEAD (0.11.0-alpha.1 + docs) | Evidence |
| --- | --- | --- | --- |
| `to_vec` | `-> <B as DeviceRawAPI<T>>::Raw`; available on `TensorAny`; no `DeviceToCpuAPI` bound; on CPU returns `Vec<T>`; 1-D only | `-> Vec<T>` (host); requires `DeviceToCpuAPI`; 1-D only; `to_raw`/`to_raw_f` added for backend raw | 0.10.4 `ownership_conversion.rs:438-500`; HEAD `:474`, `:527`, `:575-636` |
| `to_raw` / `into_raw` | no `to_raw`; `to_raw_f`/`into_raw_f` exist; `into_raw` returns raw; `to_vec` is the raw-returning copy | `to_raw`/`to_raw_f` are the raw forms; `to_vec` is host-vector | commit `678f4fdf` (#185), in `v0.11.0-alpha.1` |
| `TensorView::into_vec` | absent (only `Tensor::into_vec`) | present (`TensorView::into_vec_f`/`into_vec`) | 0.10.4 grep `fn into_vec`; HEAD `ownership_conversion.rs:726-750` |
| `into_vec` no-copy condition | owned tensor, layout covers storage, positive unit stride; otherwise gather | same condition | 0.10.4 `:534-547`; HEAD `:651-675` |
| `as_ptr` / `as_mut_ptr` | only when `B: DeviceAPI<T, Raw = Vec<T>>`; `raw().as_ptr().add(offset)` | any `B`; `storage().as_ptr().wrapping_add(offset)`; docs state device-memory addresses are not host-dereferenceable; `Storage::as_ptr`/`as_mut_ptr` added | 0.10.4 `:664-684`; HEAD `:833-895`, `storage/device.rs:133-152` |
| `asarray(&[T])` | same fabricated `Vec` + `ManuallyDrop` + `new_f` path | same implementation (doc changes only) | 0.10.4 `asarray.rs:523-540`; HEAD `:577-600` |
| `DataRef`, `as_slice_ref`, `from_manually_drop`, `try_as_true_ref` | identical behavior and docs | identical (only module-level doc line added) | `storage/data.rs`, HEAD vs 0.10.4 diff is the module doc |
| `c_contig`/`f_contig`, `bounds_index`, `check_strides`, `Layout::new` | identical | identical | `rstsr-common/src/layout/layoutbase.rs`; no v0.10.4..HEAD behavioral diff |
| iterators (`iter_with_order`, `iter`, `indexed_iter`) | present with same behavior | same (doc additions only) | 0.10.4 `iterator_elem.rs`; HEAD diff has no non-doc changes |
| `to_contig`/`into_contig` | present with same behavior | same (doc additions only) | 0.10.4 `to_contig.rs`; HEAD diff has no non-doc changes |
| indexing (`Index`) | maps logical index through layout | same; `get_index`/`get_index_f` added | 0.10.4 `indexing.rs:584-602`; HEAD `:618-677`, `:691-706`, `:714-726` |
| DLPack crate source | `rstsr-cpu-dlpack` 0.10.4 source | identical source (`diff -rq` reports no differences), version 0.11.0-alpha.1 | section 6 |
| Book manifest/lock | `rstsr` features `linalg`, `faer`, `openblas`; no `dlpack`; no `rstsr-cpu-dlpack`/`dlpark` in `book/Cargo.lock` | same working-tree manifest | section 6 |

Implications for the page: the anchors deliberately use only APIs whose visible
behavior is the same in both versions (`raw`, `raw_mut`, `data().as_slice_ref()`,
`as_ptr`, indexing, `iter_with_order`, 1-D `to_vec`/`into_vec` on CPU,
`to_contig`, `from_manually_drop`, `new_f`). Prose that mentions `to_raw`,
`TensorView::into_vec`, or device-agnostic `as_ptr` must qualify that those are
0.11/HEAD forms; prose about `to_vec` as a host `Vec<T>` on every device is not
true of the executable 0.10.4 signature.

## 4. Existing `03-tensor_rust_conversion.mdx` claims audited

I read `book/docs/fundamentals/03-tensor_rust_conversion.mdx` (181 lines,
read-only). No file was edited. Findings:

### 4.1 Contradicted by executable 0.10.4 source

1. **Lines 21, 43, 64, 84: `to_vec` / `into_vec` host-vector and view claims.**
   - Line 21: "Operations available where host copying is supported: `into_vec`
     and `to_vec` gather a 1-D tensor into a host `Vec<T>` on any device that
     can copy its buffer to host memory."
     In 0.10.4, `to_vec` returns `<B as DeviceRawAPI<T>>::Raw` and has no
     `DeviceToCpuAPI` bound (`reg/rstsr-core-0.10.4/src/tensor/ownership_conversion.rs:438-500`).
     On CPU that is `Vec<T>`; on a device-memory backend it is the backend raw
     buffer, not a host `Vec<T>`. Only HEAD's `to_vec` has the host-vector
     contract and `DeviceToCpuAPI` bound. `into_vec` has the host bound in both
     versions, but only for owned `Tensor` in 0.10.4.
   - Line 64: "For reference types (e.g., `TensorView<'_, T, B, D>`), this
     function will copy data." In 0.10.4, `into_vec` is not implemented for
     `TensorView` at all (only `Tensor`); `TensorView::into_vec` exists in HEAD
     (`ownership_conversion.rs:726-750`). A view can call `to_vec` in 0.10.4,
     which returns the raw buffer (CPU: `Vec<T>`), not `Vec<T>` by signature.
   - Line 84: "`to_vec` is essentially the same as `into_vec`, including its
     usage and side effects." The 1-D restriction and logical gather agree, but
     in 0.10.4 `to_vec` is available on views while `into_vec` is not; and the
     0.10.4 return type is `B::Raw`, not always `Vec<T>`. The "does not consume,
     always copies" part is accurate.
   Suggested correction: describe the 0.11 forms (`to_vec`/`into_vec` gather to
   host `Vec<T>`; `to_raw`/`into_raw` keep the backend buffer; `TensorView::into_vec`
   exists in 0.11), and note that the 0.10.4 listing crate exposes `to_vec` as
   the raw-returning form on CPU. Do not claim `to_vec` is a host copy on
   non-CPU devices for 0.10.4.

2. **Lines 101 and 127-129: "always processes reference types as `&Vec<T>`",
   "first convert `&[T]` into `Vec<T>` using ManuallyDrop (to avoid double
   free)", and the destructor caveat.**
   Current source evidence:
   - The storage wrapper still stores `DataRef<'a, Vec<T>>` on CPU, and `raw()`
     returns `&Vec<T>`; but the read API is not limited to `&Vec<T>`:
     `DataRef::as_slice_ref()` returns `&'a [T]` (`storage/data.rs:130-152`) and
     both element iterators use it (`iterator_elem.rs:80`, `:507`).
     `try_as_true_ref()` returns `None` for fabricated views (`data.rs:113-127`).
   - `asarray(&[T])` does fabricate a `Vec` via `Vec::from_raw_parts(ptr, len,
     len)` inside `ManuallyDrop`/`DataRef::from_manually_drop` and validates the
     layout through `new_f` (`asarray.rs:577-600`). The returned value is
     `TensorView<'a, ...>`; the fabricated `Vec` is not exposed.
   - The requirement is not just "avoid double free": the owner buffer must stay
     valid and unmodified for `'a`, the fabricated Vec must never be dropped or
     resized, and the layout must fit the buffer. For manual `Vec::from_raw_parts`,
     the allocation-origin and capacity preconditions of `Vec` also apply (the
     source cannot verify them from `&[T]`). This is stricter than the footnote's
     "using ManuallyDrop (to avoid double free)".
   - For the ManuallyDrop variant, the declared `'a` is a type-level contract,
     not a borrow enforced by a containing `&'a` field; caller code must not
     fabricate a longer-lived view over a shorter-lived buffer. Copying out
     (`to_owned`/`into_owned`) clones; dropping a view never runs element
     destructors because the fabricated Vec is in `ManuallyDrop`.
   - The sentence "For common data types (e.g., `f64`, `Complex<f64>`), this
     typically has no impact. However, for types with destructors, users may
     need to be more careful" is vague and misleading as the main boundary:
     lifetime and ownership rules apply to all `T`; destructor-bearing types add
     that dropping the fabricated Vec would run destructors, which the contract
     forbids, and that the owner still owns element destruction. Use
     `raw_lifetime_01` and the contract of `DataRef::from_manually_drop` to
     replace this with explicit requirements/unsound list (section 1.4).
   Suggested correction: keep the useful explanation of the `DataRef` enum, but
   replace "must first convert ... using ManuallyDrop (to avoid double free)"
   with "the source wraps the borrow in a `ManuallyDrop` Vec inside `DataRef`;
   the fabricated Vec must never be freed or resized, the buffer must stay valid
   for the view's lifetime, and layouts are validated by `new_f`; manual
   construction with `DataRef::from_manually_drop` must uphold the same contract."
   Mention `as_slice_ref`, `try_as_true_ref`, and the fact that `asarray` already
   implements this path.

3. **Lines 146-150 and 162: the `raw` / `raw_mut` warning and FFI offset.**
   The warning that `raw` returns storage order and does not verify contiguity
   or first-element offset is still true, but the current source now provides
   the predicates and pointer helpers needed for the checks:
   `c_contig`/`f_contig` (`tensorbase.rs:180-188`), `offset()`, `size()`,
   `stride()`, and `as_ptr()`/`as_mut_ptr()` (offset-adjusted pointer,
   `ownership_conversion.rs:833-895`). `raw_mut()` returns the whole storage,
   while `as_ptr()` equals `storage base + offset`; passing `raw_mut()` directly
   ignores both offset and strides (existing `example_raw_error_usage_3`).
   "whether the first element corresponds" can be made concrete with
   `offset()` and `as_ptr()`, plus the span checks in `raw_ffi_check_01`.
   For non-CPU backends, HEAD's `as_ptr` is a device address and must not be
   dereferenced on the host (`ownership_conversion.rs:836-844`); 0.10.4 only
   exposes `as_ptr` for `Raw = Vec<T>`. Keep the Cholesky example CPU-specific
   and do not imply that a pointer into a device buffer is host-readable.
   "Since it does not involve memory safety, the function is not marked as
   unsafe" is true for the safe `raw()` accessor itself; passing a pointer to
   FFI still requires unsafe caller checks (contiguity, offset, length, layout).

### 4.2 Consistent with source (no change needed for source correctness)

- Lines 18-20: CPU documentation scope and CPU-specific `Vec<T>` raw buffers;
  `raw`/`raw_mut` return the backend's raw buffer type. Accurate.
- Lines 43-52: `into_vec` host-copy availability on devices implementing
  `DeviceToCpuAPI`, 1-D-only restriction (panics for 2-D), and suggestion to use
  `into_shape`/`into_contig` first. Accurate for owned tensors in both versions;
  for views see 4.1.
- Lines 54-62: `into_vec` moves the buffer when layout covers the whole storage
  with offset 0, positive unit stride, and size == storage length; otherwise it
  copies. Matches `into_vec_f` conditions in 0.10.4 (`:534-547`) and HEAD
  (`:651-675`). The listed "offset non-zero, stride not one, or data length does
  not match" conditions are correct.
- Lines 66-80: top-down deconstruction via two `into_raw_parts` and one
  `into_raw`; storage-order caveat; correct.
- Lines 88-97: slice/pointer similarity and `asarray` returning a `TensorView`;
  `&[T]`/`&mut [T]` overloads exist (`asarray.rs:577-600`, `:751-775`).
- Lines 133-143: `raw` returns `&Vec<T>`; `raw_mut` for owning/mutable views;
  same basic idea as top-down deconstruction; accurate for CPU.
- Lines 152-170: the Cholesky example's f-order layout, offset 4 for the
  `(1..3, 1..3)` submatrix, wrong base pointer behavior, and correct
  `&mut raw_mut()[offset..]` behavior; all consistent with source and the
  previously existing passing tests. (An alternative using `as_mut_ptr()` is
  possible; if mentioned, state that FFI still needs the contiguity/length
  checks.)
- Lines 176-181: `MatRef` conversion is zero-copy and non-owning (`IntoFaer` and
  `IntoRSTSR for MatRef`), while owned `Mat` copies; the page's `MatRef`
  statement is consistent (`device_faer/conversion.rs:10-27`, `:57-79`).

## 5. Existing anchors modified

**None.** The diff to `tensor_rust_conversion.rs` is a pure append (`+304` lines,
0 deletions); all 15 pre-existing anchors are byte-identical to HEAD. Existing
anchors such as `example_from_ref_by_scratch` still use the lower-level
`DataRef::ManuallyDropOwned(ManuallyDrop::new(Vec::from_raw_parts(...)))` recipe
and have no assertions before their first `println!`; I did not modify them
because the new `raw_lifetime_01` anchor covers the current contract with
assertions, and the prose writer can either keep the old anchor as the
step-by-step recipe or point to the new anchor. If the writer decides to modify
`example_from_ref_by_scratch` (for example to switch to
`DataRef::from_manually_drop`), the hard rule requires adding the missing
assertions before its first `println!`, and `raw_lifetime_01` shows the checks
to reuse.

## 6. DLPack availability verdict and crate facts

### 6.1 Verdict

**`dlpack_interop_01` is not executable in the listing crate's standard
configuration; no code anchor was added and no dependency was added.**

Evidence:

- `book/Cargo.toml:13` declares `rstsr = { version = ">=0.7.9", features =
  ["linalg", "faer", "openblas"] }`. The feature list does not include
  `dlpack`.
- `book/listings/features-default/Cargo.toml:6` uses `rstsr = { workspace =
  true }`; it adds no `rstsr` feature and does not depend on
  `rstsr-cpu-dlpack`.
- `rstsr`'s `dlpack` feature is optional and off by default:
  `rstsr/Cargo.toml:34` (`rstsr-cpu-dlpack = { workspace = true, optional = true }`)
  and `:116` (`dlpack = ["dep:rstsr-cpu-dlpack", "rstsr-cpu-dlpack?/half"]`);
  default features (`book/Cargo.toml` output from `cargo tree`, and
  `rstsr/Cargo.toml:38-47`) contain no `dlpack`.
- `book/Cargo.lock` contains no `rstsr-cpu-dlpack` and no `dlpark` entries
  (grep count 0 across the 158 packages). `rstsr`'s lock entry lists only the
  non-dlpack dependencies (`book/Cargo.lock:1003-1016`).
- The working-tree facade exposes the crate only behind
  `#[cfg(feature = "dlpack")]`: `rstsr/src/prelude.rs:23-26`, `:121-124`,
  `:156-159`, `:203-208`, `:260-261`; and `rstsr/src/lib.rs:103-116` has the
  feature-gated prelude test. 0.10.4 has the same gate and namespaces
  (`reg/rstsr-0.10.4/src/prelude.rs:18-20`, `:88-90`, `:111-113`, `:147-151`,
  `:174-175`; `reg/rstsr-0.10.4/src/lib.rs:98-111`).
- Therefore the standard test command, which builds `features-default` with its
  manifest features, cannot compile code using `rt::dlpack::*`.
- Offline resolution check: `rstsr-cpu-dlpack-0.10.4` and `dlpark-0.9.1` are
  present in the local cargo registry/cache (and `dlpark-0.9.0`), so they are
  not the blocker. An experiment `cargo test -p features-default --test
  tensor_rust_conversion --no-run --offline --locked --features rstsr/dlpack`
  succeeded (and did not modify `book/Cargo.lock`) before the new anchors were
  added; it required a nonstandard CLI feature flag. The standard listing
  command does not pass that flag, and enabling the feature in the normal build
  would require editing `book/Cargo.toml` / lock resolution, which is outside
  this worker's scope (and the task forbids adding dependencies).
- Per the task instruction, the prose should instead describe the interop crate
  and link to its documentation (for example
  `https://docs.rs/rstsr-cpu-dlpack/latest/rstsr_cpu_dlpack/` and
  `crates-interop/rstsr-cpu-dlpack/readme.md`), rather than embed an anchor
  that cannot run here.

### 6.2 What `rstsr-cpu-dlpack` provides (source evidence)

Scope and packaging:
- Pure Rust, no Python bindings; host does PyCapsule boxing; the crate works on
  raw `DLManagedTensorVersioned` / `DLManagedTensor` pointers
  (`crates-interop/rstsr-cpu-dlpack/src/lib.rs:1-52`;
  `readme.md:1-26`).
- DLPack 1.0 interchange subset (`version = {1, 0}`), all CPU devices
  (`Raw = Vec<T>`) map to `kDLCPU` (`lib.rs:29-35`; `device.rs:19-25`).
  `DeviceDlpackAPI<T>` is blanket-implemented for every `B: DeviceAPI<T, Raw =
  Vec<T>>`; non-CPU device descriptors are rejected on import
  (`device.rs:36-47`). An accelerator bridge would provide its own trait impl in
  its own crate (`device.rs:9-15`).
- Exposed through the `rstsr` facade as `rt::dlpack::*` when the `dlpack`
  feature is on (`rstsr/src/prelude.rs:23-26`, `:121-124`, `:156-159`,
  `:203-208`; `rstsr/src/lib.rs:103-116`). The 0.10.4 crate source is identical
  to HEAD (`diff -rq` between `crates-interop/rstsr-cpu-dlpack/src` and
  `reg/rstsr-cpu-dlpack-0.10.4/src` reports no differences); `reg/rstsr-cpu-dlpack-0.10.4/Cargo.toml`
  pins `dlpark = 0.9`, `rstsr-core = 0.10.4`, `half = 2.7`, and declares
  `rust-version = 1.88.0`.

Zero-copy ownership handoff (export, move):
- `into_dlpack` / `into_dlpack_f` move an owned `Tensor` into a
  `DlpackExport`/`DLManagedTensorVersioned`: the data pointer is the tensor
  storage base plus layout offset (or NULL for zero-size), with shape and
  strides copied into the managed allocation, and the storage moved into the
  keep-alive context; no element data is copied
  (`export.rs:66-108`, `:114-155`). The export is marked `IS_COPIED` because
  the consumer becomes the sole owner and may treat the buffer as writable
  (`export.rs:100-102`, `:127`, `:147-154`); this is an ownership transfer, not
  a byte copy. The test `owned_export_transfers_and_marks_sole_ownership`
  checks `IS_COPIED` and that the consumer's pointer equals the original base
  (`tests/export.rs:108-122`).
- `DlpackExport` owns the managed tensor until handoff. Dropping the guard
  without handoff frees the export; after `into_raw()` or `into_managed()`,
  the consumer must call the stored deleter exactly once
  (`export.rs:20-58`; test `dropped_export_frees_without_handoff`,
  `tests/export.rs:133-139`).
- `to_dlpack_copy` / `_f` is the safe fallback for arbitrary views: it gathers
  the visible elements with `to_owned()` into a fresh contiguous buffer and
  marks `IS_COPIED` (`export.rs:200-245`; test
  `copy_export_gathers_views`, `tests/export.rs:96-106`).

Read-only sharing (export, shared):
- `into_shared_dlpack_f` moves an owned tensor into `TensorDlpackShared`
  (a `DataDlpack<Vec<T>, Arc<Vec<T>>>`), an `Arc`-backed owner
  (`repr.rs:144-169`).
- `to_dlpack_shared` / `_f` export a `&TensorDlpackShared` without giving up
  access: each call clones the representation (bumping the `Arc`, no data copy)
  into a fresh managed tensor, flags `READ_ONLY`, and keeps the owner alive in
  the export; multiple exports of the same shared tensor are supported
  (`export.rs:158-198`; test `shared_export_is_zero_copy_and_read_only`,
  `tests/export.rs:48-72`).
- `to_dlpack_shared_view` / `_f` exports a basic-indexed `TensorView` of a
  shared base (`TensorDlpackShared` or core `TensorArc`) zero-copy: the data
  pointer is base + view offset, the view's shape/strides are exported as-is,
  flags are `READ_ONLY`, and the base's owner is cloned into the export.
  After handoff, both the base handle and the view value may be dropped; the
  export's cloned owner keeps the buffer alive (`export.rs:250-406`; tests
  `shared_view_export_keeps_the_view_layout` at `tests/export.rs:141-167`,
  `shared_view_export_outlives_base_and_view` at `:168-184`, and
  `tensor_arc_view_export_shares_core_buffer_and_detaches_on_write` at
  `:196+`). The view must point into the base buffer (test at `:186-195`).
- `DlpackSharedBaseAPI` (`export.rs:250-290`) is the safe extension point for
  exporting views of another representation; implementors must return a live
  buffer base, its element length, and a keep-alive owner clone. The trait is
  safe to implement, but `to_dlpack_shared_view` is safe code trusting those
  values to fabricate a span, so an incorrect implementation is a soundness bug
  (`export.rs:264-283`).

Import and keep-alive:
- `from_dlpack_versioned_f` / `from_dlpack_legacy_f` import a foreign managed
  tensor as a read-only zero-copy `TensorDlpack` (`repr.rs:139-150`):
  - Versioned import validates major version 1, CPU device, dtype, `ndim <= 64`,
    shape/strides, alignment, `data + byte_offset` overflow, index bounds, and
    `kDLBool` payloads (every element 0 or 1) before taking ownership
    (`import.rs:36-127`, `:129-171`, `:190-245`).
  - On success the returned tensor owns the producer lifetime: the last handle
    drop calls the producer's deleter exactly once (via dlpark's
    `AllocationDeleter` in `DlpackForeignOwner`) (`repr.rs:101-137`,
    `import.rs:205-243`; tests `contiguous_import_reads_and_frees_once` and
    `view_outlives_nothing_it_should_not` at `tests/import.rs:160-177`,
    `:369-379`). On any validation error nothing is freed and the caller keeps
    ownership (test `error_matrix`, `tests/import.rs:300-365`; documented at
    `import.rs:190-200`).
  - Safety contract for the caller: `ptr` must be a valid pointer from a
    conforming producer, and the caller must not hand it elsewhere or call its
    deleter afterwards (`import.rs:196-204`).
  - Legacy import has the same validation and ownership transfer; missing
    strides mean compact row-major, and legacy tensors are treated as read-only
    (`import.rs:246-274`; test `legacy_import_null_strides_are_row_major`,
    `tests/import.rs:251-264`).
- `DataDlpack` stores a `ManuallyDrop<Vec<T>>` span plus an owner; it only ever
  hands out shared access (`DataAPI`/`DataCloneAPI`), clones share the owner and
  rebuild the span without copying data, and `to_owned` deep-copies
  (`repr.rs:18-98`; test `owned_copy_of_a_negative_stride_import_preserves_order`,
  `tests/import.rs:196-220`). `force_mut` on an imported tensor is unsafe and
  writes through to the producer's buffer, so the caller must guarantee unique
  access (`repr.rs:172-190`).
- Export keep-alive mirrors this: the managed tensor's context holds the moved
  storage or cloned owner, so dropping the Rust tensor/base after `into_raw()`
  does not invalidate the consumer's buffer (`export.rs:90-108`, `:187-198`,
  `:361-400`).

## 7. Uncertainties, caveats, and prose cautions

1. **`Vec::from_raw_parts` preconditions versus the non-owning fabricated Vec.**
   The source builds `Vec::from_raw_parts(ptr, len, len)` over borrowed buffers
   in `asarray` (`asarray.rs:588-594`), in `IntoRSTSR for MatRef`
   (`device_faer/conversion.rs:72-77`), and over foreign DLPack buffers
   (`repr.rs:29-34`, `:172-190`). Its comments guarantee that these Vecs are
   never deallocated or resized (`asarray.rs:587-590`). Standard `Vec` safety
   docs also require the pointer to come from the global allocator with a
   matching capacity/layout. A `&[T]` from a static/array/stack buffer, or from
   a `Vec` whose capacity exceeds its length, cannot satisfy that precondition.
   The current source cannot verify this from a slice alone. The prose should
   state the requirement (the buffer must be a live allocation suitable for the
   fabricated span; the wrapper is never freed/resized) and avoid claiming that
   any arbitrary `&[T]` is automatically sound. This is also why the new anchor
   asserts `vec.capacity() == vec.len()` for its manual construction and uses a
   Vec literal. If the maintainers want a strict soundness statement, the
   current `DataRef::from_manually_drop` contract and the `asarray` safety
   comment are the authoritative source text.
2. **`'a` is not enforced for the ManuallyDrop variant.** `DataRef::ManuallyDropOwned`
   contains no reference carrying `'a`, and `TensorBase::new_unchecked` accepts
   any layout; therefore user code can fabricate `TensorView<'static, ...>` over
   a shorter-lived buffer and the compiler will not reject it. `asarray(&[T])`
   returns `TensorView<'a, ...>` with `'a` tied to the input borrow, so its safe
   path is protected, and `as_slice_ref` carries `'a`; manual construction must
   uphold the declared lifetime. Prose should not say the borrow checker alone
   enforces the lifetime of a manually fabricated view.
3. **`new_unchecked` and `check_strides`.** `new_f` checks `check_strides(true)`
   and `bounds_index <= storage.len()`; `Layout::new` also validates. The
   `check_strides` docs still carry a "Correctness of this function is not fully
   ensured" TODO (`layoutbase.rs:283-285`), although the anchor layouts are
   simple 2-D cases. Do not present `new_unchecked` as a safe performance
   shortcut; it is only for code that has already validated storage and layout
   (for example `view()`, `IntoRSTSR for MatRef` after its bounds check).
4. **`DataRef::try_as_true_ref` wording.** The doc comment says the fabricated
   variant's "data lives inside the wrapper value itself"; for a fabricated Vec
   over a borrowed slice the Vec struct lives in the wrapper while the element
   buffer is external. The behavior is clear: `try_as_true_ref` returns `None`,
   and `as_slice_ref` re-derives the slice for both variants. Use the API
   behavior, not the wording, in prose.
5. **`as_ptr` semantics on non-CPU backends.** HEAD documents `as_ptr` as a
   backend address that must not be host-dereferenced for device memory;
   0.10.4 only exposes it for `Raw = Vec<T>`. The anchors are CPU-only and the
   one pointer dereference (`raw_storage_01`) is over a CPU Vec. Any prose
   implying that a device pointer is host-readable would contradict HEAD's
   contract; qualify CPU-only examples.
6. **Cursor on `storage().len()` versus `raw().len()`.** For CPU, `raw().len()`
   is the Vec length and equals the element count; for non-CPU raw buffers it
   is backend-specific. If prose generalizes the FFI checks, use
   `storage().len()` (`storage/device.rs:119`) for the element count and keep
   `raw().len()` in CPU examples.
7. **`f_contig`/`c_contig` are exact packed checks, not "can be traversed
   contiguously".** They ignore singleton-axis strides, and a padded
   column-major view with `lda > rows` is not `f_contig` (the anchor's `sub`
   case). `c_prefer`/`f_prefer` are weaker and must not be used as FFI
   contiguity checks. Also, a packed F-order view with a nonzero offset is
   `f_contig` (anchor's `cols` case), so a contiguity check alone does not prove
   the pointer is the storage base; combine it with `offset()`/`as_ptr()`.
8. **`to_vec`/`into_vec` version wording.** The page metadata says
   `rstsr_version: "0.11.0-alpha.1"`, but the listing crate resolves `0.10.4`.
   The safest prose choice is to use `raw`, `data().as_slice_ref()`, indexing,
   iterators, `to_contig`, and 1-D `to_vec`/`into_vec` on CPU devices, and to
   qualify 0.11-only forms (`to_raw`, `TensorView::into_vec`, device-agnostic
   `as_ptr`). The anchors follow this rule.
9. **Additional DLPack dependencies.** The DLPack source is present in the
   working tree and release `rstsr-cpu-dlpack 0.10.4` plus `dlpark 0.9.1` are in
   the local cache; the blocker for an anchor is the listing crate's feature
   configuration (section 6.1), not offline availability. Enabling it would
   require a manifest/lock change outside this worker's scope; do not add a
   dependency or feature to the listing crate for the book.
10. **Other agents' changes in the same checkout.** `git status` shows other
    features-default listing files modified or added by other workers
    (`arithmetics_and_broadcasting.rs`, `indexing.rs`,
    `structure_and_ownership.rs`, `cpu_threading.rs`, `device_order_interop.rs`,
    `efficient_workflows.rs`, `ownership_techniques.rs`). I did not touch them.
    My `tensor_rust_conversion.rs` diff is a pure append.

## 8. Validation actually run

From `/home/a/rstsr_pack/rstsr/book`:

```
RUST_BACKTRACE=1 RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 \
RUSTFLAGS="-l openblas -l gomp -l lapack" \
cargo test -p features-default --test tensor_rust_conversion \
  -- --nocapture --test-threads=1
```

Observed final line:

```
test result: ok. 15 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.06s
```

Additional checks:
- `cargo tree -p features-default --offline --locked -f '{p} {f}' --depth 1`
  reported `rstsr v0.10.4` with features `backtrace,default,faer,faer_as_default,linalg,openblas,std,use_blas_traits`,
  `rstsr-core v0.10.4` with `row_major` (not `col_major`), and no `dlpack`.
- `cargo test -p features-default --test tensor_rust_conversion --no-run
  --offline --locked --features rstsr/dlpack` built successfully offline before
  the anchors were appended (nonstandard feature flag; `book/Cargo.lock`
  unchanged). The standard command remains without `dlpack`; the final test run
  above used the standard command.
- `git diff --check`: clean. Diff to the test file: `304 0` (pure append).
- Scripted checks: hard-rule assertions-before-first-println and exact
  `// output:` stdout comparison both passed for all four new anchors.

## 9. Reproduce exact anchor stdout

From `book/`:

```
RUST_BACKTRACE=1 RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 \
RUSTFLAGS="-l openblas -l gomp -l lapack" \
cargo test -p features-default --test tensor_rust_conversion \
  -- --nocapture --test-threads=1
```

The `// output:` comments omit the test harness prefix (`test <name> ... `)
and the trailing `ok`; everything else matches the captured stdout byte for
byte, including matrix-row indentation.

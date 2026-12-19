# Phase 3 group C2: independent semantic review

Reviewer: `phase3-c2-glm` (GLM-5.4). Read-only review of `/home/a/rstsr_pack/rstsr`
at base `6bec0214` plus the uncommitted C2 changes on `261217/docs-revamp`
(20 modified files, +950/-594). No source edit, commit, fetch, cargo run, GPU
run or nested writer was performed. The writer's gates (`doc_draft`, doctests,
`cargo doc`, `cargo fmt --check`, `git diff --check`) are quoted from
`PHASE3-C2-NOTES.md` §8 and were not re-run here. Every changed file was read
in its current state and compared with its base diff, the runtime source
(`rstsr-core`, `rstsr-common`, `rstsr-native-impl`, `rstsr-cuda`), the local
references (NumPy `v2.5.2` source, Array API stubs 2024.12/2025.12, both under
`~/Git-Others`), the live NumPy/Array-API pages (for link fragments), and
NumPy 2.5.4 probes for the NumPy-side claims.

Mechanical check: the 14 changed `.rs` files under `rstsr-core/src/` contain
**zero** changed lines that are not `///`/`//!` doc comments or blank lines
(`git diff -U0` filtered); the two `.md` files are `include_str!`'d rustdoc
pages. The change is documentation-only as declared. The two `doc_draft` test
files only gain tests (`doc_mask_fill` new, `doc_index_put` duplicate case,
`doc_iter` ColMajor case); no test logic was removed.

## 1. Verdict

**Commit-ready after five bounded Medium fixes; no Critical or Major finding.**
The contract corrections are right against source on every item the lead
listed (§3). The five Medium items to fix before the commit are all bounded
doc-comment edits (one or two sentences each, a short `# Panics` block for
M5): one stale exact-match mask sentence left in the
`array_index` anchor (M1), the missing order notice on the device-order
dependent `indexed_axes_iter*` (M2), the missing CUDA cross-ordinal exception
in the device-conversion contract (M3), one wrong shape number in the
`put_along_axis` lead-in (M4), and the undocumented broadcast panic of the
mutable iterators (M5). A sixth Medium (M6, the stale one-liners of
`src/docs/api_specification.md`, deferred by U7) is five one-line edits and
should ride the same commit or be recorded in `PHASE3-DECISIONS.md`. Runtime
items R1-R6 need no documentation change.

## 2. What was read

- Policy: `api-doc-conventions` SKILL.md (§1 tiers, §2 anchors/variants, §3
  structure, §4 (a)/(b)/(c), §3.1 device support),
  `references/overload-patterns.md` (O0-O5, review test),
  `PHASE3-API-REVAMP.md`, `PHASE3-DECISIONS.md`, `PHASE3-C2-NOTES.md`,
  `PHASE3-C1-SEMANTIC-REVIEW.md` (severity calibration).
- Scout reports: `PHASE3-C2-SCOUT-A..E.md` section inventories, and in full
  the sections bearing on the findings: D §3.3 device-pair table and notes
  (rows 185-192, 220, 332), E §0 critical findings and §4 order table.
- Full current text of every changed file: `tensor/{indexing, adv_indexing,
  array_indexing, array_indexer, ownership_conversion, device_conversion,
  ext_conversion, pack_array, iterator_elem, iterator_axes, assignment,
  tensor2_impl, tensor_mutable, tensor_view_list}.rs`,
  `src/docs/{basic_indexing, order_semantics}.md`,
  `tests/tracking/{doc_coverage.csv, numpy_differences.md}`, the two
  `doc_draft` files; plus the full base diff of each.
- Source checked against: `rstsr-common/src/{axis_index.rs, flags.rs,
  layout/{indexer, layoutbase, iterator, broadcast, slice}.rs}`;
  `rstsr-core/src/prelude.rs` (exports), `storage/data.rs` (`DataArc`
  `into_owned`/`into_cow`/`raw_mut`), `storage/conversion.rs`
  (`DeviceChangeAPI`), `device_cpu_serial/{conversion, device, adv_indexing,
  take_along_axis}.rs`, `device_faer/conversion.rs`;
  `rstsr-native-impl/src/cpu_serial/{adv_indexing, adv_indexing_take_along}.rs`;
  `crates-device/rstsr-cuda/src/{conversion, adv_index_ops}.rs`,
  `rstsr-cuda/src/pinned/conversion.rs`.
- References: NumPy `doc/source/user/basics.indexing.rst` (anchors),
  `numpy/lib/_shape_base_impl.py` (`take_along_axis`/`put_along_axis`
  `axis=None`), Array API `_2024_12`/`_2025_12` stubs (`take`,
  `take_along_axis`, `linalg.diagonal`); live pages for `#anchor` fragments
  and for the three versioned URLs; NumPy 2.5.4 probes for `a[...] = b`
  acceptance, `put_along_axis` broadcasting and duplicate winner,
  `take_along_axis` empty output, nested-tuple keys, `z[()] = [1]`, and
  zero-size mask axes.
- Not re-verified at runtime: any CUDA/HIP path (R5); the writer's wording is
  source-derived and makes no GPU-run claim.

## 3. Verified-correct corrections (lead's checklist)

| Item | Verdict | Evidence |
|--|--|--|
| Outer indexer forms, per-axis kinds (`slice` O4, `array_index` O4) | correct | `AxesIndex<Indexer>` conversions (`indexer.rs:23-107`), tuple arity 1-10 (`axis_index.rs:182-252`), `&Vec` not accepted for `AxesIndex<Indexer>` (`axis_index.rs:142` only for usize/isize); `ArrayIndexArgs` tuple arity 1-6, `()`, `Vec<ArrayIndexer<B>>`, `AxesIndex::None` rejected (`array_indexer.rs:55-68, 538-578`) |
| `None` / `Some(n)` / `Ellipsis` / 0-d bool | correct | `From<Option<usize>>` panics on `Some` (`indexer.rs:32-39`); `n_ellipsis <= 1` (`array_indexing.rs:312`); 0-d bool `UnImplemented` (`array_indexing.rs:266`); `Some(n)` and `AxesIndex::None` are errors (`InvalidValue`) |
| `diagonal` args, panics, Array-API counterpart | correct, see L1 | `DiagonalArgs` tuple spellings; `Layout::diagonal` errors for ndim<2 / axis range / equal axes, empty diagonal for out-of-range offset (`layoutbase.rs:357-415`); `linalg.diagonal(x, /, *, offset=0)` 2025.12 stub, last two axes; URL 200 |
| `axis=None` semantics | correct | `AxisIndex::None` -> `-1` (`axis_index.rs:458-464`); NumPy flattens and requires 1-d indices (`_shape_base_impl.py:169-174, 259-264`) |
| Mask zero axes | correct in Parameters/Panics, stale in one sentence (M1) | `check_mask_axes` `m == x \|\| m == 0` (`adv_indexing.rs:760`); `mask_shape[j] == axis_size \|\| == 0` (`array_indexing.rs:358`); NumPy probe accepts a zero-size mask axis |
| Duplicate-write rules | correct | CPU `index_put` in `indices` order (`adv_indexing.rs:95-99`), `put_along_axis` ascending `j` (`adv_indexing_take_along.rs:164-172`); CUDA last-occurrence winner plan (`adv_index_ops.rs:307-322`), axis visited serially (`:456-458`); `array_index_assign` in device order |
| Destination-bound broadcast, frontier stripping | correct | `assign_f` excess-unit stripping at the order frontier; `array_index_assign_f` basic route -> `assign_f`, array route strict equality (`array_indexing.rs:945-963`); `broadcast_layout_to_first` aligns last/first axis by order (`broadcast.rs:191-250`); NumPy probes `(2,3)<-(1,2,3)` OK, `<-(2,3,1)` and `(2,1)<-(2,2)` errors |
| `index_put` / `put_along_axis` order independence | correct | winner independent of device order (sources above); NumPy duplicate probe `[[20 0 30]]` |
| Owned / view / Cow / Arc / raw / scalar / Vec moves | correct | `DataArc::into_owned` `Arc::try_unwrap` else clone, `into_cow` -> owned, `raw_mut` `Arc::make_mut` (`data.rs:465-483, 539-547, 625-633`); coverage predicate `idx_min==0 && idx_max==len && == size` (`ownership_conversion.rs:283, 331, 541, 649`); CPU `into_cpu_vec` moves the owned `Vec` (`device_cpu_serial/device.rs:78-84`) |
| `as_ptr` dangling only for empty storage | correct | `wrapping_add(offset)` (`ownership_conversion.rs:863-883`) |
| Copy / contiguity / coverage predicates | correct | transposed and negative-stride full layouts cover storage via `bounds_index` |
| Device-pair conversions, `same_device` | correct for host, pinned and CUDA pairs except one gap (M3) | `same_device` compares `default_order` on CPU serial (`device.rs:11-13`), Faer (`:47-52`), CUDA (`device.rs:704-708`); CUDA same-ordinal re-label vs cross-ordinal copy/reject (`rstsr-cuda/src/conversion.rs:188-262`) |
| Iterator defaults, lifetimes, `update_offset` | correct, with M2/M5 | `axes_iter_f` -> `TensorIterOrder::default()` (`iterator_axes.rs:191`), process-wide `AtomicU8` initialised to `K` (`flags.rs:120`); `iter_f` -> C/F by device order; C/F `IterLayout::new` infallible (U3); `update_offset` doc states no validation (R2) |
| `assign` / `fill` availability | correct | free functions live in `tensor::assignment` only; `rt::` re-exports `rstsr_funcs`, which does not include them (`prelude.rs:80-110, 243-255`) |
| Pack/unpack, `TensorViewListAPI` claims | correct, see L3 | `into_pack_array_f` checks unit stride, length `N`, `offset % N` (`pack_array.rs:139-170`); slice/array/`Vec` forms require `IxD`, tuples up to 9 convert (`tensor_view_list.rs:29-39, 50-219`) |
| Minimal variants | acceptable, see L5/L8 | `_f` and method forms are summary + see-also; a few stale pre-existing ones listed under L5 |
| Safety sections | correct | `index_uncheck` / `index_mut_uncheck`: unchecked logical index, `Vec` indexing panics on out-of-range offset (`indexing.rs:745-810`, `layoutbase.rs:569-590`); `force_mut` aliasing contract |
| Examples / output | correct | outputs re-derived for `diagonal`, `index_select`, `bool_select`, `take_along_axis`, `put_along_axis` (both orders and duplicate case), `index_put`, `mask_fill`, `mask_select`, `mask_assign`, `array_index(_assign)` (placement and both duplicate winners), `assign` (both orders), `iter` ColMajor, `axes_iter`, ownership examples |
| Registry entries | correct, see L7 | NumPy manual has no "last wins" guarantee (section text checked); nested tuple key reads as one array (probe shape `(2,2,3,3)`); `z[()] = [1]` rejected by NumPy; `numpy_coverage.csv` pins v2.5.2 and the docs say "match NumPy 2.5.2" |
| CSV completeness | complete | 16 `P3-C2` rows = 14 `.rs` modules + `indexing.rs#mod` + `order_semantics.md`; every changed source file has a row; `basic_indexing.md` is covered by the `indexing.rs` row (`include_str`) |

## 4. Findings

### Critical

None.

### Major

None.

### Medium (fix before commit)

**M1 - `array_index` anchor keeps a stale exact-match mask sentence.**
`rstsr-core/src/tensor/array_indexing.rs:738-739`: "it consumes as many axes
as its own rank (they must match those axes exactly)". The Parameters
(`:675-676`) and Panics (`:824`) of the same anchor state the corrected rule
"equal the indexed axis size **or be zero**", which is what the source
accepts (`:354-365`). Fix: replace the parenthetical with "(each of those
axes must equal the indexed axis size or be zero)".

**M2 - `indexed_axes_iter*` are device-order dependent but say so nowhere.**
`rstsr-core/src/tensor/iterator_axes.rs:836-847` (`TensorView::indexed_axes_iter`)
and `:1062-1069` (`TensorMut::indexed_axes_iter_mut`) traverse in the device
default order (C under `RowMajor`, F under `ColMajor`; `indexed_axes_iter_f`
`:819`, `indexed_axes_iter_mut_f` `:1045`), unlike `axes_iter`,
whose K-order traversal is device-independent (`:191`, `:219`). Both docs
delegate to `axes_iter` ("see [`TensorView::axes_iter`]"), i.e. to a page
declaring "behaves identically under [`RowMajor`] and [`ColMajor`]" (`:219`).
Only the module header (`:9`) has the right statement. Scout E §4 asked for
"an explicit order sentence/See-also note or a (b) div"; it was not added.
Fix: add to both docs one sentence, e.g. "Traversal follows the device
default order (C under [`RowMajor`], F under [`ColMajor`]), unlike
[`axes_iter`]; use [`indexed_axes_iter_with_order`] to pin it." The direct
`Tensor`/`TensorArc` forms (`:330-337, 355-357, 380-382, 1101-1103`) delegate
to these and need no change. Also qualify
`rstsr-core/src/docs/order_semantics.md:41` ("Axis iteration | row-major |
column-major"), which does not hold for `axes_iter`: "Axis iteration
(`indexed_axes_iter*`; `axes_iter` uses the process-wide
`TensorIterOrder::default()`, initially K)".

**M3 - device conversion: "inside one device family re-homes the same buffer"
is false for CUDA across GPU ordinals.**
`rstsr-core/src/tensor/device_conversion.rs:26-30` (trait doc), `:61-63`
(`change_device`), `:96-99` (`to_device`). For `DeviceCuda` -> `DeviceCuda`
with a different ordinal, `change_device` returns
`Err(DeviceMismatch, "change_device across ordinals ... use into_device")`,
and `into_device` / `to_device` allocate a `CudaBuffer` and `dtod_full`-copy
(`crates-device/rstsr-cuda/src/conversion.rs:188-262`). Scout D row 188
recorded this and said "must be stated per pair"; the final prose
generalized. Fix: add after the same-family clause, e.g. "(CUDA
`change_device` across GPU ordinals is rejected because the representation
cannot be kept; use `into_device`, which copies)".

**M4 - `put_along_axis` lead-in states the wrong index shape.**
`rstsr-core/src/tensor/adv_indexing.rs:1307`: "With indices of shape
`[2, 4]`" - the example's `idx` is `[[0, 1, 2], [1, 2, 3]]`, shape `[2, 3]`;
the `[2, 4]` is the destination `a`. Pre-existing text in a reworked anchor.
Fix: "With indices of shape `[2, 3]` into a `[2, 4]` destination, ...".

**M5 - mutable iterators panic on broadcasted layouts without a `# Panics`.**
`rstsr-core/src/tensor/iterator_elem.rs:361-395` (`TensorMut::iter_mut`),
`:341-345` (`iter_mut_with_order`), `:632-660` (`indexed_iter_mut*`);
`rstsr-core/src/tensor/iterator_axes.rs:589-615` (`axes_iter_mut`),
`:578-582`, `:1051-1055` (`*_with_order`). Each returns
`InvalidLayout` for a broadcasted layout (`iterator_elem.rs:329, 620`;
`iterator_axes.rs:545, 1013` - broadcasted *iterated* axes), so the panicking
form panics; there is a unit test (`iterator_elem.rs:866`) but no doc. After
U3 removed the vacuous `# Panics` from `iter`, `iter_mut` points at an anchor
with no panic section, so the reader infers infallibility. Scout E §4
recommended "add Panics" for `iter_mut`; not done. Fix: add to each mutable
anchor-form doc a `# Panics` section: "Panics if the layout is broadcasted
(stride 0), because successive `&mut` items would alias one element." closing
with "For a fallible version, use [`TensorMut::iter_mut_f`]." (resp.
`iter_mut_with_order_f`, `indexed_iter_mut_f`, `axes_iter_mut_f`,
`indexed_axes_iter_mut_f`); the `axes_iter_mut` one may also carry the
ManuallyDrop-backed `UnImplemented` panic that `axes_iter` already lists
(`:276`).

### Medium (fix in the same commit or record in PHASE3-DECISIONS.md)

**M6 - `src/docs/api_specification.md` one-liners contradict the corrected
contracts (U7 deferred it).** `:172` `axes_iter` "by default ordering
(c-prefer or f-prefer)" (actual: process-wide `TensorIterOrder::default()`,
initially K, not device order); `:167` `iter` and `:169` `indexed_iter`
"default ordering (c-prefer or f-prefer)" (actual: device default order, C or
F strictly); `:174` `indexed_axes_iter` same wording; `:160` `to_device`
"(borrowing form, cloning to target device)" (inside one device family it is
a view; CUDA same-ordinal a `DataCow::Ref`). The page is a public rustdoc
module (`lib.rs:64`). Fix: five one-line edits, or log the deferral.

### Low

- **L1** `rstsr-core/src/tensor/indexing.rs:74-76` (`DiagonalArgs` doc): "a
  mixed tuple of different integer types is not accepted" contradicts the
  accepted `(usize, isize, isize)` spelling listed just before. Fix: "other
  mixed tuples are not accepted".
- **L2** `rstsr-core/src/docs/basic_indexing.md:576, 619`: fragment
  `#basic-slicing-and-indexing` does not exist on the live NumPy page
  (sections are `#basic-indexing`, `#slicing-and-striding`,
  `#single-element-indexing`). U8 verified only the boolean/advanced anchors,
  yet the `indexing.rs` CSV row says "dead NumPy links fixed". Fix: use
  `#basic-indexing`.
- **L3** `rstsr-core/src/tensor/pack_array.rs:8`: "Only `Vec`-backed storage
  kinds support packing and unpacking" - `DataArc<Vec<T>>` (`TensorArc`) and
  `DataReference` are `Vec`-backed but have no `PackArrayAPI` /
  `UnpackArrayAPI` impl (only Owned / Ref / Mut / Cow, `:17-120`). Fix: name
  the four kinds and say `TensorArc` is not supported.
- **L4** `rstsr-core/src/tensor/array_indexing.rs:668-670`: the
  "[`Ellipsis`]: the ellipsis;" bullet is indented inside the `None` /
  `NewAxis` bullet. Fix: dedent to a sibling bullet (pre-existing).
- **L5** stale minimal variants in `rstsr-core/src/tensor/adv_indexing.rs`:
  `:623, 642` use `array-api/latest/...take_along_axis.html` inside the
  reworked anchor (versioned URL
  `2024.12/API_specification/generated/array_api.take_along_axis.html` exists,
  HTTP 200; policy requires versioned links on touch); `:274-279`
  (`TensorAny::index_select`) has a stale "`# See also` This function should
  be similar to PyTorch's ..."; `:297-301` (`TensorAny::take`) uses a
  `latest` link. Fix: version the links, reduce both to the two-line variant
  form.
- **L6** `rstsr-core/src/tensor/device_conversion.rs:13-14` defers copy
  semantics to [`DeviceChangeAPI`], but
  `rstsr-core/src/storage/conversion.rs:3-10` documents neither `Repr` /
  `ReprTo` nor copy behaviour (a dead-end pointer). Fix: two lines on the
  associated types there, or drop the parenthetical.
- **L7** `rstsr-core/tests/tracking/numpy_differences.md:365` says
  "`Index` / `IndexMut` for `TensorAny`"; the impls are on `Tensor` /
  `TensorView` / `TensorViewMut` / `TensorCow` with `B::Raw = Vec<T>`
  (`indexing.rs:676-700`), i.e. host devices only.
  `basic_indexing.md:595` also omits the host-only restriction (the
  `get_index` doc states it). Fix: name the four aliases and "host devices".
- **L8** `rstsr-core/src/tensor/iterator_axes.rs:276-277`: "(see
  [`TensorView::axes_iter_f`])" immediately followed by "For a fallible
  version, use [`TensorView::axes_iter_f`]" is redundant, and R3 makes
  `axes_iter_f` only partially fallible. Fix: drop the parenthetical.
- **L9** (optional) `iter_with_order*` / `axes_iter_with_order*` accept
  `C/F/A/K/G` (`B` is `InvalidValue`, `G` currently equals `K`, U4) and the
  `indexed_*_with_order*` accept `C | F` only (`iterator_elem.rs:472-475`,
  `iterator_axes.rs:734-737`); none of the `_with_order` docs states its
  accepted set. One clause each would close U4's gap.

## 5. U-items and R-items (runtime-only, no fix requested)

- **U1** unsigned `as isize` wrap: not documented as a contract anywhere in
  the C2 text; agree, runtime-only.
- **U2** `axes_iter` order: documented as the process-wide default (initially
  K); correct. The missing piece is on the *indexed* twins (M2).
- **U3** `iter_f` cannot fail: confirmed (`IterLayout::new` C/F arms call
  infallible constructors, `iterator.rs:672-700, 73, 396`). The mutable
  forms can fail, and that is M5.
- **U4** `G` == `K`: confirmed (`iterator.rs:693-696`); no doc claims
  otherwise (L9 optional).
- **U5** pack/unpack stride division, `N = 0`, `into_dim().rstsr_unwrap()`:
  the docs state only checked preconditions; agree, runtime-only.
- **U6** `TensorChangeFromDevice` has no impl: confirmed (only the definition
  and the prelude re-export).
- **U7** stale book / `api_specification.md` wording: the book is out of
  scope; `api_specification.md` is an in-crate public page and is M6.
- **U8** NumPy links: boolean (`#boolean-array-indexing`) and advanced
  (`#advanced-indexing`) anchors exist on the live page; the basic one was
  missed (L2).
- **R1-R6**: R1 (stale `index_start` in `next_back`) is visible at
  `iterator_elem.rs:426-437, 556-567` and `iterator_axes.rs:673-690, 899-915`; no doc
  claims matching reverse pairs. R2 doc note present (`iterator_axes.rs:31-34`).
  R3, R4 (`tensor_mutable.rs:94-102`, no broadcast guard at `:241-261`),
  R5, R6: no doc claim depends on them. All runtime-only; agree.

## 6. Commit verdict

Commit after M1-M5 are applied (about 30 changed lines in total, all inside
doc comments or `include_str!` pages; no code change). M6 should ride the
same commit or be recorded as a decision. L1-L8 are cheap polish that can go
in the same commit or the final mechanical cleanup. Re-run after the fixes:
`doc_draft` filter, `cargo test -p rstsr-core --doc -- --test-threads=1`,
`cargo doc -p rstsr-core --no-deps`, `cargo fmt --all -- --check`,
`git diff --check`. Nothing in this review asks for a runtime, API, export or
Cargo change.

## 7. Delta re-review (round 2, after the writer's fix pass)

Scope: only what changed since round 1 (per-file diffs compared against the
round-1 snapshots; 21 modified files, `src/docs/api_specification.md` newly
touched). Read-only, no cargo run; the writer's gates (207 `doc_draft`, 346
doctests) are quoted. The mechanical check still holds: 0 changed lines that
are not doc comments or blank in any `.rs` file under `rstsr-core/src/`.

### 7.1 Round-1 items: all resolved and verified

| Item | Where verified | Result |
|--|--|--|
| M1 | `array_indexing.rs:739-740` | "each of those axes must equal the indexed axis size or be zero" |
| M2 | `iterator_axes.rs:866-958` (`indexed_axes_iter`), `:1190-1281` (`indexed_axes_iter_mut`), `order_semantics.md:41-42` | (b) div, contrast with `axes_iter`, `TensorIterOrder::default` link; per-order examples correct: C `[0,0] [0,1] [0,2] [1,0] ...`, F `[0,0] [1,0] [0,1] [1,1] [0,2] [1,2]`, ColMajor writes `[[0 2 4],[1 3 5]]`; twins `doc_indexed_axes_iter{,_mut}` assert the same strings |
| M3 | `device_conversion.rs:30-34, 70-71, 91, 112` | CUDA cross-ordinal exception stated in the trait doc and all three methods |
| M4 | `adv_indexing.rs` `put_along_axis` lead-in | "indices of shape `[2, 3]` into a `[2, 4]` destination" |
| M5 | `iterator_elem.rs` (`iter_mut`, `iter_mut_with_order`, `indexed_iter_mut*`), `iterator_axes.rs` (`axes_iter_mut`, `axes_iter_mut_with_order`, `indexed_axes_iter_mut*`) | `# Panics` for the stride-0 broadcast rejection with the correct `_f` twin each; `iter_mut` has no other panic path |
| M6 | `api_specification.md:160, 167-175` | `to_device`, `iter*`, `indexed_iter*`, `axes_iter*` rows now match the contracts (see N1 for one row) |
| L1-L9 | `indexing.rs:76`; `basic_indexing.md` (`#basic-indexing` x2, host-only `[]` note); `pack_array.rs:8-10`; `array_indexing.rs` Ellipsis bullet; `adv_indexing.rs` versioned `2024.12` links (HTTP 200) and two-line `TensorAny::index_select`/`take`; `device_conversion.rs` dead-end pointer removed; registry and `basic_indexing.md` name the four aliases; `axes_iter_f` parenthetical removed; accepted-order sets on every `_with_order` | resolved |

New text checked against source and found sound:

- `TensorDeviceChangeAPI` `(a)` on all three forms and "the result layout
  never follows the target device default order": every pair impl (CPU, Faer,
  CUDA, pinned) carries `layout` over unchanged
  (`rstsr-cuda/src/conversion.rs:188-262`, `rstsr-cuda/src/pinned/conversion.rs`),
  the only gather is the tensor-level `into_owned` with explicit
  `TensorIterOrder::K` (`ownership_conversion.rs:290, 338`), and no impl reads
  `default_order`. Sound.
- `(a)` added to the ownership family: `to_raw_f` gathers through an explicit
  `[size].c()` destination (`ownership_conversion.rs:474-486`), so it does not
  consult the device order either. Sound.
- `index_put` new accordance paragraph: NumPy 2.5.4 probe accepts
  `(1,2,3)` and `(1,1,2,3)` for an advanced assignment into `(2,3)` and
  rejects `(2,1,3)`; duplicate rows leave the last write. Matches the text.
- New intra-doc links resolve: [`TensorIterOrder`] in `api_specification`
  (via `use crate::prelude::*`), [`TensorAny::get_index`] / [`array_index`] in
  `basic_indexing.md` (module scope `tensor::indexing`, `prelude_dev::*`);
  `get_index` is defined for every backend (`indexing.rs:614, 671`), so "use
  `get_index` on other backends" is right.

### 7.2 New findings from this pass

**N1 - Medium, introduced in this round; blocks the commit until reworded.**
`rstsr-core/src/tensor/iterator_axes.rs:1066` (`indexed_axes_iter_mut_with_order_f`)
and `:1173` (`indexed_axes_iter_mut_with_order`) say "Only the orders `C` and
`F` are accepted", and `src/docs/api_specification.md` gives the
`indexed_axes_iter_mut_with_order` row "(`C` or `F`)". This constructor has no
such guard: `order` goes straight to `IterLayout::new` (`:1136`), which
accepts `A`, `K`, `G` and rejects only `B`
(`rstsr-common/src/layout/iterator.rs:671-698`). For `K`/`G` the layout is
permuted by `greedy_layout` (`rearrangement.rs`, `K` arm) before
`index_start()` is read (`iterator_axes.rs:1022-1023`), so the yielded
positions come out in a permuted axis order whenever two or more iterated
axes are not already K-sorted. The three sibling constructors do guard
(`iterator_axes.rs:761-765`, `iterator_elem.rs:499-503, 645-649`). The
sentence describes the intended contract, not the code. Fix (three places,
one sentence each): "Only `C` and `F` report positions in the iterated-axes
order; unlike [`TensorView::indexed_axes_iter_with_order_f`], this
constructor does not reject the other orders (`A`, `K`, `G` are accepted, and
`K`/`G` report positions in a permuted axis order)." Table row: "(`C` or `F`
for correct positions; other orders are not rejected)". Log the missing guard
as runtime item **R7** in the notes (no code change in this campaign).

**N2 - Low.** The new `# Panics` of `axes_iter_mut` (`:642` doc),
`axes_iter_mut_with_order` (`:495` doc) and `indexed_axes_iter_mut_with_order`
(`:1175-1178`) list only the broadcast and ManuallyDrop panics, but the same
functions also panic for an out-of-range or repeated axis and for
`axes = None` (shared validation, `:505-520`, `:1079-1097`), which the
immutable twins list (`:281`, `:942`). Fix: add "if any axis is out of range
or repeated, or if `axes` is `None`" to those three lists.

### 7.3 Round-2 verdict

No Critical or Major. One Medium blocker (N1), a three-sentence reword plus
one R7 log entry; N2 is optional polish. After N1 the delta is commit-ready.

### 7.4 Round-3 confirmation (narrow, N1/N2/R7 only)

Read-only check of the four spots; no broad review repeated.

- **N1 resolved.** `iterator_axes.rs:1068-1071` and `:1178-1181` now say the
  constructor does not reject `A`, `K`, `G`, that `K`/`G` can report positions
  in a permuted axis order when two or more axes are iterated, and that `B`
  is rejected - each clause matches `IterLayout::new`
  (`rstsr-common/src/layout/iterator.rs:671-698`) and the unguarded call at
  `:1141`. The remaining "Only the orders `C` and `F` are accepted" lines
  (`:751`, `:858`) sit on the two view constructors that do guard.
  `api_specification.md:175` carries the same statement.
- **R7 logged.** `PHASE3-C2-NOTES.md:184-190`, accurate.
- **N2 resolved.** `axes_iter_mut`, `axes_iter_mut_with_order` and
  `indexed_axes_iter_mut_with_order` now list the out-of-range / repeated /
  `None` panics next to broadcast and ManuallyDrop.
- Mechanical check unchanged: 21 modified files, 0 non-doc changed lines in
  `rstsr-core/src/**/*.rs`.

One non-blocking Low nit: both N1 texts lump `A` with `K`/`G` ("only `C` and
`F` report the axis positions in the iterated-axes order"; "also accepts `A`,
`K`, and `G`, which can report positions in a permuted axis order"). `A`
resolves to `C` or `F` on the un-translated layout
(`iterator.rs:681-689`), so it also keeps the axis order. The text errs
conservative (it promises nothing for `A`), so it need not block; a future
polish can say "`A` follows the build's default order and keeps the axis
order; `K` and `G` can report ...".

**Round-3 verdict: no remaining blocker; commit-ready.**

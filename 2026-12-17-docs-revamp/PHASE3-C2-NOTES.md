# Phase 3 C2 notes: indexing, ownership/device conversion, iterators, assignment

Writer: `phase3-c2-writer` (MiniMax-M4, authored prose). Branch
`261217/docs-revamp`, base HEAD `6bec0214`, existing checkout
`/home/a/rstsr_pack/rstsr`. No commit, push, rebase, or worktree; no runtime,
signature, export, Cargo, or CI change.

## 1. Method and nested agents

Sub-batches (all inside group C2):

- **SB1 basic indexing** - `tensor/indexing.rs`, `src/docs/basic_indexing.md`.
- **SB2 advanced indexing** - `tensor/adv_indexing.rs`.
- **SB3 array indexing** - `tensor/array_indexing.rs`, `tensor/array_indexer.rs`.
- **SB4 ownership and device conversion** - `tensor/ownership_conversion.rs`,
  `device_conversion.rs`, `ext_conversion.rs`, `pack_array.rs`.
- **SB5 iterators, assignment, utility types** - `tensor/iterator_elem.rs`,
  `iterator_axes.rs`, `assignment.rs`, `tensor2_impl.rs`, `tensor_mutable.rs`,
  `tensor_view_list.rs`.

Nested DeepSeek-Flash agents at reasoning effort `high` (writer-owned):

| Agent | Role | Report |
| --- | --- | --- |
| `c2-scout-a` | basic indexing inventory, semantics, NumPy/Array-API evidence | `PHASE3-C2-SCOUT-A.md` |
| `c2-scout-b` | advanced indexing inventory, order/duplicate rules, device evidence | `PHASE3-C2-SCOUT-B.md` |
| `c2-scout-c` | array indexing O4 inventory, duplicate-write rule, registry evidence | `PHASE3-C2-SCOUT-C.md` |
| `c2-scout-d` | ownership/device/ext/pack copy predicates and device pairs | `PHASE3-C2-SCOUT-D.md` |
| `c2-scout-e` | iterators, assignment, utility types | `PHASE3-C2-SCOUT-E.md` |
| `c2-doccode-a` | doc_draft support code in `tests/doc_draft/indexing/test_adv_indexing_doc.rs` | final message (no report file) |

The writer retained all authored prose; the doc-code worker only added
`doc_mask_fill`, the `doc_index_put` duplicate case, and a header reword in its
one test file. The writer itself added the `doc_iter` ColMajor case in
`tests/doc_draft/utility/test_iterator_doc.rs`.

## 2. Overload classification and consolidation applied

- `slice` (basic indexing): **O4** - outer containers in `# Call forms`,
  per-axis indexer kinds as a table under `# Parameters`; the former
  `# Overloads Table` + `# Overload List` pair is gone.
- `diagonal`: **O2** - the three `DiagonalArgs` forms in `# Call forms`; the
  `# Overload List` and its syntax-only example are gone.
- `index_select` / `take` / `bool_select`: **O1** - parameter-level
  `Overloads:` bullets under `indices` / `mask`; Overload Lists removed.
- `take_along_axis` / `put_along_axis`: **O1** on `axis`; `# Device support`
  owns the index read-back and the CUDA/HIP destination check.
- `index_put`: **O1** on `indices`.
- `mask_select` / `mask_fill` / `mask_assign`: **O0**; the duplicated RowMajor
  example in `mask_select` and the vacuous duplicate-write sentence in
  `mask_assign` are removed.
- `array_index` / `array_index_assign`: **O4** (assignment secondary **O5**) -
  outer containers (including `()`) in `# Call forms`, per-axis kinds in
  `# Parameters`, Overloads Table + Overload List removed.
- Ownership conversions: **O5** family, no call-form section; trait pages are
  floors.
- `TensorDeviceChangeAPI`: **O5** primary with three semantic forms.
- `axes_iter`: **O1** on `axes`; `iter`: **O0**; `assign` / `fill`: **O1** on
  the source argument.

Order notices: the four gather anchors of `adv_indexing` now carry the exact
policy 4(c) sentence; `iter` gained the 4(b) warning div plus a ColMajor
example (doc_draft-first); `axes_iter` keeps 4(a) but now states that its
traversal order is the process-wide `TensorIterOrder::default()`.

## 3. Contract corrections (source-verified)

- `DiagonalArgs` accepts only `(isize, isize, isize)`, `(usize, isize, isize)`,
  `(usize, usize, usize)`, `(i32, i32, i32)`, `(i64, i64, i64)` tuples, not
  "any mix"; `diagonal` panics for fewer than two dimensions.
- Array-API counterpart of `diagonal` is the 2025.12 linear-algebra extension
  `linalg.diagonal(x, /, *, offset=0)` (last two axes, offset only), not `diag`.
- Basic indexing: integer indexers accept `usize`, `isize`, `u32`, `i32`,
  `u64`, `i64`; `Some(n)` is an `Option<usize>`; the `[]` operator is scalar
  multi-index access, while NumPy's `a[[1, 2]]` selects rows.
- Advanced indexing: `None` is not an accepted index-list form for
  `index_select` / `take` / `index_put` (it panics in `AxesIndex::as_ref`);
  `take` does not expand n-dimensional indices; `None` / `()` means the last
  axis for the along-axis pair, not NumPy's flatten; `take_along_axis`
  validates every index entry even for an empty output.
- `mask_select` / `mask_fill` panic on a device mismatch; `mask_fill` gained
  its Related section; `bool_select`'s out-of-range wording is precise.
- Array indexing: a mask axis may equal the indexed axis size **or be zero**;
  `Some(n)`, `AxesIndex::None`, a second `Ellipsis`, and a 0-d boolean are
  panics; an empty selection never resolves index entries; the placement
  wording no longer claims the shape always differs between orders; the
  nested-tuple claim is corrected (RSTSR: compile-time type error; NumPy: one
  multi-dimensional index array); the all-unit RHS note is qualified to 0-d.
- Ownership: `into_owned` / `into_shared` / `to_owned` preserve the layout and
  move or clone the whole buffer when the layout covers the storage (coverage,
  not contiguity), and gather only otherwise; shared `TensorArc` clones at
  `into_cow` and detaches at `view_mut` / `as_mut_ptr`; the keep-layout advice
  is no longer reversed; `into_raw` / `into_vec` decide by length coverage,
  not spare capacity; `as_ptr` is dangling only for an empty storage.
- Device conversion: representation and copy semantics are stated per device
  pair (same family re-homes, cross-family copies into an owned target buffer);
  `same_device` compares the default order, so it is not a copy predicate.
- Iterators/assignment: `axes_iter` yields N minus the number of iterated
  axes; the owned-form equivalence typo is fixed; `assign` / `fill` free
  functions are not re-exported in the prelude; `ld_row` / `ld_col` report the
  minimal leading dimension only for a row/column count of 0 or 1;
  `TensorViewListAPI` slice forms require `IxD`; `TensorMutable::ToBeCloned`
  working-buffer semantics and `clone_to_mut` are documented.

## 4. Registry changes (`tests/tracking/numpy_differences.md`)

Added (confirmed by source plus NumPy probes; probes ran on 2.5.4, the pinned
checkout is v2.5.2):

- `[]` operator is scalar multi-index access, not an index array.
- `axis=None` means the last axis in the along-axis pair, not NumPy's flatten.
- `take` requires an axis and one-dimensional host indices.
- Empty selections: RSTSR resolves or skips index entries deterministically.

Corrected in place:

- "Array indexing: no grouped index tuples" became "nested index tuples are
  not a spelling" (no `UnImplemented` path exists in the source).
- The write-order entry no longer claims NumPy's C order as a contract (the
  NumPy manual gives no guarantee; the RowMajor match is an observation).
- The gathering entry no longer claims the shape always differs under
  `ColMajor`.
- `src/docs/order_semantics.md` carries the same narrowed placement claim
  (direct correction; its CSV row moved to batch `P3-C2`).

## 5. Tracking

`rstsr-core/tests/tracking/doc_coverage.csv`: the 15 C2 rows (14 modules plus
the `tensor/indexing.rs#mod` module row) now carry batch `P3-C2`, status
`done`, and `adaptive; overload=O?` notes. No new row was added: every public
surface found by the scouts lives inside an existing module row.

## 6. Open uncertainties (U-items)

- **U1** Unsigned indexer values are cast with `as isize`
  (`array_indexer.rs`, `rstsr-common` `Indexer`): a value above `isize::MAX`
  wraps negative and resolves as a negative index. Not documented as a
  contract; left to runtime triage.
- **U2** `axes_iter` order: the process-wide `TensorIterOrder::default()`
  (initially K) is documented as such; if the global default is changed at
  runtime, `axes_iter` changes with it. No per-order example was added because
  the function is order-independent with respect to the device.
- **U3** `iter_f` / `indexed_iter_f` cannot fail today, so the vacuous
  `# Panics` on `iter` was removed rather than restated. If a fallible path is
  added later, the section must return.
- **U4** `TensorIterOrder::G` is silently identical to `K` in every iterator
  constructor; no doc claims broadcast elimination for `G`.
- **U5** Pack/unpack: `into_pack_array_f` divides the remaining strides by `N`
  without checking divisibility, `N = 0` divides by zero, and
  `into_unpack_array_f` can still panic through `into_dim().rstsr_unwrap()`.
  The docs state only the checked preconditions; no claim of arbitrary-layout
  soundness is made.
- **U6** `TensorChangeFromDevice` has no implementation in this workspace. It is
  documented as an unimplemented mirror, and each of its six methods now carries
  a summary plus a `See also` link to the corresponding `TensorDeviceChangeAPI`
  method (resolved by the review pass).
- **U7** `src/docs/api_specification.md` one-liners were corrected in the review
  pass (ownership rows, `to_device` cloning, iterator default orders, accepted
  order sets); its row stays `done`. Book pages still carry stale ownership
  wording (reported by scout D) and remain out of C2 scope.
- **U8** NumPy links were corrected from the dead `reference/arrays.indexing`
  path to `user/basics.indexing`; the boolean and advanced anchors were
  verified against the live page.

## 7. Runtime findings (R-items, not changed by Phase 3)

- **R1** All four indexed `DoubleEndedIterator::next_back` implementations
  return a stale front index with the correct back element
  (`iterator_elem.rs`, `iterator_axes.rs`, `rstsr-common` `layout/iterator.rs`).
  No doc claims matching reverse `(index, item)` pairs.
- **R2** The public safe `update_offset` wraps the unsafe `Layout::set_offset`
  without validation; the new doc comment states that the offset is not
  validated.
- **R3** `axes_iter*_f` is only partially fallible: positive out-of-range
  axes, later too-negative axes, `None`, and tuple conversions still panic.
- **R4** `overwritable_convert` accepts a broadcasted mutable view and the
  later `clone_to_mut` write-back panics in `assign`.
- **R5** `put_along_axis` / `index_put` / `mask_assign` device paths were read
  from source only; no GPU run was performed, and no doc claims GPU runtime
  verification.
- **R6** `array_index` resolves device index tensors element by element
  (`get_index`), which the CUDA source marks as debug-grade; no efficiency
  claim is made.
- **R7** `indexed_axes_iter_mut_with_order_f` lacks the `C | F` order guard that
  `indexed_axes_iter_with_order_f` and both element-level
  `indexed_iter*_with_order_f` constructors have, so `A`, `K`, and `G` are
  accepted; `K` and `G` build the iterated-axes iterator on the K-translated
  layout, so the reported axis positions can follow a permuted axis order when
  two or more axes are iterated. The docs state this difference instead of
  claiming a `C | F` restriction; the missing guard is runtime/API triage.

## 8. Validation

See the writer's final report for the exact counts of the final gate run
(`doc_draft` filter, `cargo test -p rstsr-core --doc -- --test-threads=1`,
`cargo doc -p rstsr-core --no-deps`, `cargo fmt --all -- --check`,
`git diff --check`).


## 9. Review pass (GLM semantic + Kimi readability) and fixes

Both reviews found no Critical issue. Every finding was fixed in this pass; no
runtime, API, export, or Cargo change.

Semantic review (medium): M1 stale exact-match mask sentence in the
`array_index` elaborated example; M2 `indexed_axes_iter*` device-order
dependence (new (b) anchors with per-mode doc_draft-first examples, plus the
`order_semantics.md` table row split); M3 CUDA cross-ordinal exception in the
device-conversion contract; M4 wrong index shape in the `put_along_axis`
lead-in; M5 `# Panics` on every mutable iterator anchor and `_with_order` twin
(broadcasted layout / broadcasted iterated axes, with the fallible pointer);
M6 `api_specification.md` one-liners.

Semantic review (low): L1 `DiagonalArgs` wording; L2 dead `#basic-slicing-and-indexing`
fragment; L3 pack/unpack supported storage kinds; L4 dedented `Ellipsis` bullet;
L5 versioned `take_along_axis` links and two-line `TensorAny::index_select` /
`TensorAny::take` variant docs; L6 removed the dead-end `DeviceChangeAPI`
pointer; L7 registry and `basic_indexing.md` host-only `[]` operator; L8 dropped
the redundant `axes_iter_f` parenthetical; L9 accepted order sets on every
`_with_order` variant.

Readability review: M1 full `index_put` accordance (Array-API, NumPy, RSTSR,
local differences, one registry blob link); M2 order classifications added to
the three `TensorDeviceChangeAPI` forms, the two keep-layout anchors, `into_raw`,
and the pack/unpack anchors (all (a): the result layout never follows the target
device order); N1 (same as semantic M1); N2 `index_put` `None` rejection in
Parameters and Panics; N3 `change_device` titles; N4 six mirror-trait methods;
N5 `ArrayIndexArgs` and module header de-duplicated against the anchor Call
forms; N6 `to_owned` title; N7 registry `order_semantics` link organization.

Nested doc-code worker for this pass: `c2-doccode-b` (DeepSeek-Flash, `high`)
added `doc_indexed_axes_iter` and `doc_indexed_axes_iter_mut` twins; the visible
examples of the two new (b) anchors were written from its real outputs.

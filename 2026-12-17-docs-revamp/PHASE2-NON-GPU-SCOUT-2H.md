# PHASE2-NON-GPU-SCOUT-2H

Date: 2026-12-19
Scope: Phase 2 non-GPU package, task 2H
(`book/docs/fundamentals/05-arithmetics_and_broadcasting.mdx` and its listing).
Repository: `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp`
(HEAD `3fcb06a4`, `book (docs): expand fundamentals sidebar`).
Working-tree version: `0.11.0-alpha.1` plus documentation commits.
Listing execution version: `rstsr` / `rstsr-core` `0.10.4` from crates.io
(`book/Cargo.lock`).
Run host/toolchain: MSI (16 cores), stable toolchain, `rustc 1.100.1`,
`RUST_BACKTRACE=1`, `RSTSR_DEV=1`,
`RUSTFLAGS="-l openblas -l gomp -l lapack"`.

Files touched (only these):
- appended to `book/listings/features-default/tests/arithmetics_and_broadcasting.rs`
  (8 new tests and 8 new anchors, +326 lines, single append hunk after line 220;
  file now 546 lines; the pre-existing 220 lines and all old anchors are
  byte-identical);
- this report.

No `.mdx`, `sidebars.js`, `book/Cargo.toml`, `book/Cargo.lock`, other listing,
or `rstsr-*` source file was touched by this worker. `cargo fmt` was not run.
No commits, pushes, fetches, rebases, or worktrees were made.

## 0. Result summary

Command (from `book/`):

```
RUST_BACKTRACE=1 RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 \
RUSTFLAGS="-l openblas -l gomp -l lapack" \
cargo test -p features-default --test arithmetics_and_broadcasting \
  -- --nocapture --test-threads=1
```

Result: **14 passed; 0 failed** (6 pre-existing + 8 new). The new tests/anchors:

| Anchor | Test function | Lines in listing | Role |
| --- | --- | --- | --- |
| `bcast_shape_01` | `example_bcast_shape` | 223-246 (anchor 224-245) | Shape broadcasting rules under both orders |
| `bcast_rowmajor_01` | `example_bcast_rowmajor` | 249-286 (anchor 250-285) | RowMajor alignment, values, layout |
| `bcast_colmajor_01` | `example_bcast_colmajor` | 289-326 (anchor 290-325) | ColMajor alignment, values, layout |
| `bcast_api_01` | `example_bcast_api` | 329-380 (anchor 330-379) | `broadcast_to` / `broadcast_arrays` views and owned outputs |
| `bcast_explicit_01` | `example_bcast_explicit` | 383-437 (anchor 384-436) | New-axis and reshape used explicitly |
| `bcast_error_01` | `example_bcast_error` | 439-460 (anchor 442-459) | Runtime broadcast failure, fallible and panicking forms |
| `bcast_stacked_01` | `example_bcast_stacked` | 463-504 (anchor 464-503) | `stack` plus leading-axis broadcast matmul |
| `bcast_dedicated_01` | `example_bcast_dedicated` | 507-546 (anchor 508-545) | Dedicated `rt::matmul` versus an element loop |

Verification of the new anchors:
- All seven stdout anchors have `// output:` comments equal to the executed
  stdout, checked by a parser that reassembles the comments and compares them
  with the test output (all MATCH).
- `bcast_error_01` is `#[should_panic(expected = "Broadcasting failed.")]`;
  its assertions are before the panicking expression, and its `// panics:`
  comment matches the observed payload except for the intentionally abbreviated
  registry path prefix.
- Every assertion in every new anchor appears before that anchor's first
  `println!` (scripted check: zero assertions after the first print).
- `git diff --check` is clean; the diff is one append hunk
  (`@@ -220,0 +221,326 @@`), so no existing anchor was modified.
- No em dash/en dash, absolute local path, or trajectory/local reference was
  added in the new section.
- The six pre-existing tests still pass with their existing output.

Temporary layout probes (not part of the diff) were appended and removed while
checking the alignment and result-layout rules; the result-layout outputs are
recorded in 1.4.

## 1. Source evidence

Registry path abbreviation: `reg/` =
`~/.cargo/registry/src/rsproxy.cn-e3de039b2554c837/`. Unless prefixed
`0.10.4`, line numbers are from the working tree. The 0.10.4 files cited
live under `reg/rstsr-common-0.10.4/` and `reg/rstsr-core-0.10.4/`.

### 1.1 Shape broadcasting and the alignment side

Working tree (`rstsr-common/src/layout/broadcast.rs`):
- `:21-95` `broadcast_shape(shape1, shape2, order) -> Result<(D, tp1, tp2)>`.
- `:34-37` for `ColMajor`, both input shapes are reversed before alignment;
  RowMajor uses them as-is.
- `:46-83` alignment loop: the lower-rank operand receives implicit size-1
  axes for missing positions (`:50-51`), and every missing axis is then marked
  `BroadcastType::Expand` (`:77-82`).
- `:70` incompatible non-1 extents return
  `InvalidLayout` with message `"Broadcasting failed."`.
- `:85-89` for `ColMajor`, result shape and broadcast types are reversed back.
- Consequently, RowMajor prepends missing leading size-1 axes (aligns from the
  last axis), while ColMajor appends missing trailing size-1 axes (aligns from
  the first axis).
- `:290-303` unit test is exactly the `bcast_shape_01` RowMajor example:
  `[8, 1, 6, 1]` and `[7, 1, 5]` produce `[8, 7, 6, 5]` with broadcast types
  `[Preserve, Upcast, Preserve, Upcast]` / `[Expand, Preserve, Upcast, Preserve]`.
- 0.10.4: `reg/rstsr-common-0.10.4/src/layout/broadcast.rs` is identical
  (byte-for-byte; same line numbers).

`rstsr-core/src/tensor/manipulation/broadcast.rs`:
- `:106-108` `broadcast_shapes(shapes: &[IxD], order: FlagOrder) -> IxD`;
  `:113` `broadcast_shapes_f`. These fold `broadcast_shape` over the list.
- 0.10.4: `:104` and `:111` (same bodies).

Operational consequences used by the new anchors:
- Same rank with compatible extents: the broadcast shape is the same under both
  orders, and for a given result index the elementwise multiplication selects
  the same logical elements. Order still matters for layout (1.4).
- Lower rank: the single axis of a 1-D operand aligns with the last axis under
  RowMajor and with the first axis under ColMajor. Thus `(2, 3)` with `(3,)` is
  accepted under RowMajor but rejected under ColMajor (`bcast_error_01`);
  `(2, 3)` with `(2,)` is rejected under RowMajor but accepted under ColMajor
  (asserted for shapes in `bcast_shape_01`; the general acceptance difference is
  stated in the HEAD arithmetic docs at `op_binary_arithmetic.rs:446`, with a
  concrete `(2, 3)` with `(2,)` example at `:491-493`).

### 1.2 Broadcast layout, zero strides, and returned types

Layout update (`rstsr-common/src/layout/broadcast.rs`):
- `:155-182` `broadcast_layout(layout1, layout2, order)` calls
  `broadcast_shape` and then `update_layout_by_shape` for both operands. Its
  docs (`:157-161`) state that upcast/expanded dimensions get stride zero.
- `:207-250` `update_layout_by_shape`: under `ColMajor` (`:218-229`) it reverses
  the target shape and broadcast types, reverses the input layout, recurses in
  RowMajor, then reverses back. Under RowMajor (`:231-243`) it copies the old
  strides into the trailing positions (`stride[n - n_old..n]`) and sets zero
  for `Expand` and `Upcast` axes.
- This directly explains `bcast_rowmajor_01` / `bcast_colmajor_01`:
  `v` has shape `(2,)` and stride `[1]`; broadcasting to `(2, 2)` yields
  `[0, 1]` under RowMajor (new leading axis has stride 0) and `[1, 0]` under
  ColMajor (new trailing axis has stride 0). Both are printed and asserted.
- 0.10.4: unchanged.

Public broadcast APIs (`rstsr-core/src/tensor/manipulation/broadcast.rs`):
- `:285-290` `broadcast_arrays`, `:295-300` `broadcast_arrays_f`; trait
  `BroadcastArraysAPI` at `:303-313`. The panicking form unwraps at `:311`.
- Implementation types:
  - `Vec<TensorAny<...>>` (owned inputs): `:315-344`, `type Out =
    Vec<TensorAny<R, T, B, IxD>>`; each moved input is passed to
    `into_broadcast_f` (`:339`).
  - `Vec<&TensorAny<...>>`: `:346-365`, returns `Vec<TensorView<...>>`; the
    comment at `:354-355` states the core implementation is layout-only and
    no data is copied.
  - `[&TensorAny<...>; N]`: `:380-390`, returns `Vec<TensorView<...>>`;
    this is the form used by `rt::broadcast_arrays([&a, &b])`.
  - `[TensorAny<...>; N]`: `:393-403`, returns `Vec<TensorAny<...>>`.
- `:611-619` `to_broadcast` returns `TensorView<'_, T, B, D2>` by calling
  `into_broadcast_f(tensor.view(), shape)`; `:624` `to_broadcast_f`.
- `:637-645` `into_broadcast` returns an owned `TensorAny<...>`; `:647-650`
  aliases: `broadcast_into = into_broadcast`, `broadcast_to = to_broadcast`
  (likewise `_f`).
- Methods on `TensorAny`: `:661` `to_broadcast`, `:672` `broadcast_to`,
  `:683` `to_broadcast_f`, `:694` `into_broadcast`, `:705`
  `into_broadcast_f`.
- 0.10.4 lines: `broadcast_arrays` `:312`, `_f` `:322`; impls start at `:342`,
  `:373`, `:407`, `:420`; `to_broadcast` `:759`; `into_broadcast` `:785`;
  aliases `:795-798`; methods `:809`, `:820`, `:842`, `:853`.
- `bcast_api_01` verifies both return categories by pointer identity: view
  results share the input address (`views[0].as_ptr() == a.as_ptr()`, etc.),
  and owned results keep the moved buffers' addresses (`owned[0].as_ptr() ==
  ptr_a`, etc.). The returned strides (`[0, 1]`, `[1, 0]`) and shapes
  (`[2, 3]`) are asserted.
- `as_ptr` is storage base plus layout offset
  (`rstsr-core/src/tensor/ownership_conversion.rs:869-873`; 0.10.4 `:668-673`),
  so pointer identity is meaningful for these offset-zero broadcast views.

### 1.3 Explicit new axis and reshape

- `NewAxis` is the re-export `Indexer::Insert`:
  `rstsr-common/src/layout/indexer.rs:19`; exported in
  `rstsr-common/src/prelude.rs:17`. `None` lowers to `Insert` at
  `indexer.rs:36`.
- Basic indexing on `(NewAxis, ..)` applies `dim_insert` (docs at
  `rstsr-common/src/layout/indexer.rs:304-306`, implementation at `:316-342`). In
  the f-prefer branch, insertion at axis 0 inserts shape 1 and stride 1
  (`:326-329`); the observed
  layout for `v` of shape `(2,)`, stride `[1]` was shape `[1, 2]`,
  stride `[1, 1]`, printed as `CcFf` (that layout print was removed from the
  final anchor to keep its output focused; the shape is asserted).
- `rstsr-common/src/layout/indexer.rs` and `rstsr-common/src/prelude.rs` are
  identical between 0.10.4 and HEAD.
- `.reshape([1, 2])` uses the reshape API (`rstsr-core/src/tensor/manipulation/reshape.rs:1383`
  in HEAD; 0.10.4 `:1341`) and returns a `TensorCow`; it yields the same
  logical result in `bcast_explicit_01`.
- Why the explicit shape is order-independent here: `(1, 2)` has two axes, so
  it aligns against both axes of the `(2, 2)` matrix under either order. With
  `v = [10, 20]`, both RowMajor and ColMajor explicit `(1, 2)` multiplications
  scale columns and produce `[[10, 40], [30, 80]]`. The RowMajor implicit
  `(2,)` does the same only because RowMajor aligns it with the last axis.
- `bcast_explicit_01` asserts the shapes and strides of
  `implicit`/`explicit`/`explicit_reshape` (`[2, 2]`, `[2, 1]`), asserts all
  four cells of the three explicit variants against `implicit`, asserts the
  ColMajor `explicit_col` shape/stride (`[2, 2]`, `[2, 1]`), and asserts the
  specific value `[0, 1] == 40`.

### 1.4 Result layout for elementwise binary operators

This is the main source nuance behind the pair and explicit anchors.

Call path for `&a * &v` (`rstsr-core/src/tensor/operators/op_binary_arithmetic.rs`):
- `:1499-1542` generated `impl_core_ops`: `core::ops::Mul` for
  `&TensorBase` calls `TensorMulAPI::op` (`:1515-1523`); owned/view forms at
  `:1529-1538`.
- The generated `TensorMulAPI` impl for `&TensorAny` and `&TensorAny` is
  `:1559-1606` (0.10.4 `:277-324`). The body is byte-identical to 0.10.4.
  - `:1586` same-device guard.
  - `:1588-1590` `broadcast_layout(la, lb, default_order)`.
  - `:1592-1595` result layout selection:
    `TensorIterOrder::default()`; explicit `C`/`F` force
    `la_b.shape().c()`/`.f()`, otherwise
    `get_layout_for_binary_op(&la_b, &lb_b, default_order)`.
  - `:1598-1605` allocate, write with `op_mutc_refa_refb`, return.
- `TensorIterOrder` is a process-wide atomic default initialized to `K`
  (greedy) at `rstsr-common/src/flags.rs:120`; `Default` reads it at `:149-152`;
  `K` is documented at `:95-101`. The listing never changes it, so `K` applies.
  If an application changes it to `C` or `F`, the branch above forces the
  result layout to C or F regardless of operand layouts.
- `get_layout_for_binary_op` is `rstsr-common/src/layout/rearrangement.rs:404-473`
  (rules at `:384-403`): it takes the axes whose strides form the common
  contiguous prefix (`ac_o`), then remaining axes (`ad_o`) ordered by the
  device order, preserves stride zero on broadcast axes, and assigns singleton
  strides near neighbors. It is not a plain "allocate in device default order".
- 0.10.4: `rstsr-common/src/layout/rearrangement.rs` is identical; the operator
  body is identical; line sites in 0.10.4 are `:304` guard, `:308`
  `broadcast_layout`, `:310-313` layout choice.

Observed layouts in the final anchors:
- `bcast_rowmajor_01`: `out = &a * &v` is C-contiguous, stride `[2, 1]`.
  Why: `a` is C `[2, 1]`; the RowMajor broadcast view of `v` is `[0, 1]`
  (axis 1 contiguous); both share contiguous axis 1, so `get_layout_for_binary_op`
  keeps that axis first and orders the remaining axis 0 (RowMajor): C `[2, 1]`.
- `bcast_colmajor_01`: same expression/storage on a ColMajor device is
  F-contiguous, stride `[1, 2]`. Here `v`'s broadcast view is `[1, 0]` (axis 0
  contiguous, axis 1 broadcast), which conflicts with `a`'s C layout; common
  contiguous axes are empty, remaining axes stay in ColMajor order, giving F
  `[1, 2]`.
- `bcast_explicit_01` ColMajor explicit case: `a_col` is C `[2, 1]`;
  `v_col_row` has shape `[1, 2]`, stride `[1, 1]`; its ColMajor broadcast to
  `[2, 2]` is `[0, 1]` (axis 1 contiguous). The two operands share contiguous
  axis 1, so the result is C `[2, 1]`, even though the device is ColMajor.
  The anchor asserts this stride but does not print the result layout; only the
  values are printed.

Temporary probe (0.10.4, removed from the listing; code paths identical in
HEAD) confirmed the rule on a ColMajor device:
- `C + C` -> C `[2, 1]`
- `F + F` -> F `[1, 2]`
- `zeros([2, 2])` -> F `[1, 2]`
- `arange(4).into_shape([2, 2])` -> F `[1, 2]`
- `C + broadcast_to(C)` -> C `[2, 1]`

So creation functions (`zeros`, shape-based `asarray`, the reshape fallback)
follow the device default order, while elementwise binary result layout is
derived from the operand layouts; the device order only orders the remaining
axes. HEAD's arithmetic docs now state exactly this at
`op_binary_arithmetic.rs:202` and, for `mul`, `:457` (also repeated per op):
"The result layout keeps the contiguous axes of the operands, and the
remaining axes follow the device default order." 0.10.4's arithmetic docs do
not contain that sentence (docs-only difference; behavior is the same).

### 1.5 Runtime failure, error value, and panic payload

- The broadcast failure is raised in `broadcast_shape`
  (`rstsr-common/src/layout/broadcast.rs:70`) through `rstsr_assert_eq!`
  (`rstsr-common/src/error.rs:213-256`). The macro formats
  `file!():line!(): Error::<Variant> : <message> : <cond>` (custom-message
  arm `:234-255`), so inserting the concrete values yields the message used by
  `bcast_error_01`.
- Panicking call path: `let _ = &a * &v;` enters `TensorMulAPI::op` at
  `op_binary_arithmetic.rs:135-140`, which calls `mul_f` and then
  `rstsr_unwrap()`. `rstsr_unwrap` is `rstsr-common/src/error.rs:101-127`:
  with feature `backtrace` it prints the `====== RSTSR Backtrace ======`
  block to stderr (`:116`) and then panics with
  `RSTSR Error: {:?}` (`:118`); without the feature it panics with
  `RSTSR Error (backtrace disabled): {:?}` (`:122`). The book build has the
  `backtrace` feature on (the `rstsr` default features include `backtrace`).
- Fallible call path: `rt::mul_f(&a, &v)` returns the same `InvalidLayout`
  error as `Err`; `bcast_error_01` asserts its `Debug` text contains both
  `"InvalidLayout"` and `"Broadcasting failed."`.
- Observed panic payload in the final run (registry path abbreviated here;
  the real run contains the absolute registry path):

  ```
  RSTSR Error: InvalidLayout("reg/rstsr-common-0.10.4/src/layout/broadcast.rs:70: Error::InvalidLayout : Broadcasting failed. : d1 = 2 not equal to d2 = 3")
  ```

  The panic is raised at `reg/rstsr-common-0.10.4/src/error.rs:118:21`.
  With `RUST_BACKTRACE=1`, a `====== RSTSR Backtrace ======` section and the
  standard Rust backtrace are printed before/around this line; stdout is
  empty. The anchor's comment uses `".../broadcast.rs:70: ..."` so it does not
  embed an absolute host path or depend on the registry directory name.
- Why the message is `d1 = 2` vs `d2 = 3`: under ColMajor, alignment starts at
  axis 0; `a` has first-axis extent 2, while `v` has extent 3. Under RowMajor
  the same call would align `v`'s 3 with `a`'s last axis and be accepted.
  The `#[should_panic(expected = "Broadcasting failed.")]` match and the
  `Debug` substring checks are the stable tests; the path, line and crate
  version inside the payload are build-specific.

### 1.6 Stacking, default stack axis, and dedicated matmul

`rstsr-core/src/tensor/creation_from_tensor.rs`:
- `:1306-1315` `stack`; `:1316-1324` `stack_f`; core impl
  `:1325-1364`. It checks same shape/device, expands each input at the requested
  axis (`:1359`), and calls `ConcatAPI::concat_f` (`:1362`).
- The array/vector overload without an explicit axis is at `:1413-1429`; it
  fixes `axis = 0` (`:1425`). Hence `rt::stack([&m0, &m1])` creates a new
  leading axis and produces shape `(2, 2, 3)`.
- `:745-764` `concat`; concat impl `:765-...`; the result layout is
  `new_shape.new_contig(None, device.default_order())` (`:821`). Thus stack and
  concat results are contiguous in the device default order: on the RowMajor
  device in `bcast_stacked_01`, `stacked` has stride `[6, 3, 1]` (asserted).
  This differs from the operand-derived layout rule for elementwise ops.
- 0.10.4: `concat` `:805`; layout line `:881`; `stack` `:1410`; `stack_f`
  `:1420`; bodies identical.

`rstsr-core/src/tensor/linalg/matmul.rs`:
- Docs `:9-26` state the rule: last two axes are matrix dimensions, leading
  axes broadcast; under ColMajor all axes are reversed (first two are matrix
  dimensions, trailing axes broadcast); "The result is an owned tensor,
  contiguous in the device default order." Shape table follows at `:28+`.
- `:156-173` `matmul` calls `op_refa_refb_matmul` and unwraps; `:546-566`
  `Rem` for `%` calls the same path.
- Layout rules: `rstsr-common/src/layout/matmul.rs:5-27`; row-major routine
  `:122`, col-major routine `:425` (via reversed and swapped inputs). Both
  files' code are identical in 0.10.4.
- `bcast_dedicated_01` uses rule 6, `(..., M, K)` with `(K, N)` -> `(..., M, N)`:
  `a` is `(2, 2, 3)`, `b` is `(3, 2)`, result is `(2, 2, 2)` with stride
  `[4, 2, 1]`; the manual triple loop matches element for element.

### 1.7 Device order defaults and layout pinning

- `FlagOrder::default()` is `RowMajor` unless the `col_major` feature is
  enabled (`rstsr-common/src/flags.rs:58-64`). `DeviceCpuSerial` derives
  `Default` with a `default_order: FlagOrder` field
  (`rstsr-core/src/device_cpu_serial/device.rs:5-8`), and
  `set_default_order`/`default_order` are at `:16-22`.
- The book's feature set does not enable `col_major`; therefore the existing
  anchors, which create `DeviceCpuSerial::default()` and never call
  `set_default_order`, run under RowMajor. The new anchors set the order
  explicitly, so their behavior is independent of the process default order
  (apart from `TensorIterOrder`, which is K in both cases).
- `asarray` with an explicit `Layout` preserves that layout:
  `rstsr-core/src/tensor/asarray.rs:503-516`. The shape-only form
  `(input, shape, &device)` constructs the layout from
  `device.default_order()` (`:518-533`). That is why
  `rt::asarray((vec![1, 2, 3, 4], [2, 2].c(), &device))` gives the same C
  storage and logical matrix on both the RowMajor and ColMajor devices in the
  pair anchors.
- 0.10.4: `asarray` explicit-layout impl at `:448`; `DeviceCpuSerial` and
  `FlagOrder` behavior identical.

### 1.8 Existing page claims checked against source

The page file was read only; none of these were edited here. No existing
anchor in `arithmetics_and_broadcasting.rs` has a claim contradicted by the
source: the six old tests still pass, and their RowMajor behavior is correct
under the default order. The page-level statements that need qualification in
the rewrite are:

1. `05-arithmetics_and_broadcasting.mdx:16-22`:
   "Broadcasting behavior differs between row-major and column-major. The
   examples in this section assume a row-major device default; results may
   differ under column-major."
   - True direction, but underspecified. The difference is first the alignment
     side (last vs first axis) and the resulting acceptance/rejection of a call
     with unequal rank (1.1). For equal-rank compatible operands the same
     expression yields the same logical element selection. Result layout also
     differs, but not simply as "device default order" for elementwise ops (1.4).
   - The claim that the examples assume RowMajor is accurate for the old
     anchors: they rely on `FlagOrder::default()` (RowMajor) and do not set an
     order. `col_major` is not enabled in the book build.
   - The warning also misses the case where a call is *rejected* under one
     order and accepted under the other; the new error anchor is that case.
2. `05-arithmetics_and_broadcasting.mdx:89-91`:
   "RSTSR applies most broadcasting rules from numpy or Python Array API."
   - The shape compatibility rules match; the alignment direction is
     device-order-dependent. NumPy-style trailing alignment holds under
     RowMajor; under ColMajor RSTSR aligns from the first axis. The revised page
     should state the device-order condition rather than leaving "NumPy rules"
     unqualified.
3. `05-arithmetics_and_broadcasting.mdx:117-119`:
   "By numpy's definition of broadcasting rule, it will always add ellipsis at
   the first dimension. So any operation that inserts axis at the first
   dimension can be removed", followed by `lt_os_mp2_02`/`lt_os_mp2_03`.
   - This simplification is RowMajor-specific. Under ColMajor, missing axes are
     added at the trailing side, so a leading size-1 axis cannot be dropped:
     `ea` (shape `(4,)`) aligns with the first axis instead of the last, and
     the removed-axis form would fail or select a different axis. Existing
     `lt_os_mp2_*`, `ao2mo_vo_*`, and `star_as_elem_mult` remain valid RowMajor
     illustrations; if the page keeps them, they should be labelled as RowMajor
     examples (or the section should say so) and linked to the two new
     order-aware examples.
4. Related docs outside 2H scope (flag for the lead / 2C):
   - `rstsr-core/src/docs/order_semantics.md:59-61` says "Element-wise
     computations are unaffected in their results. Only the memory arrangement
     of newly allocated results follows the default order." The first sentence
     is fine for equal-rank operations, but the second is overbroad: elementwise
     binary results keep operand contiguous axes and only remaining axes follow
     device order (1.4). HEAD's own arithmetic docs at
     `op_binary_arithmetic.rs:202`/`:457` state the accurate rule.
   - `book/docs/fundamentals/07-device_selection.mdx:87` similarly says the
     default order decides "the memory arrangement of newly created results";
     for elementwise ops this is only true for the non-common axes. This is
     outside my file scope; 2C/2G may want to adjust it.
   - `order-issue.mdx` is being corrected by 2C; its existing over-broad
     prohibition is not repeated here.

## 2. Final anchors and exact executed output

All outputs below are from the final command in section 0, captured with
`--nocapture --test-threads=1`. In `bcast_error_01` there is no stdout; the
panic payload is shown instead. The `// output:` comment blocks in the listing
are exactly these strings (verified by script).

### 2.1 `bcast_shape_01` (`example_bcast_shape`, lines 223-246)

Shows the shape rule, why the RowMajor and ColMajor answers differ for the
array-API rectangular example, and the two acceptance checks for a 1-D operand.
Assertions precede prints. Source: 1.1; the RowMajor example matches the unit
test at `rstsr-common/src/layout/broadcast.rs:290-303`.

Executed stdout:

```text
[8, 7, 6, 5]
[5, 6, 7, 8]
```

### 2.2 `bcast_rowmajor_01` (`example_bcast_rowmajor`, lines 249-286)

Pins the same C storage for `a = [[1, 2], [3, 4]]` and `v = [10, 20]` on a
RowMajor device, shows where `v` aligns (broadcast stride `[0, 1]`), asserts
shape/values/stride of `&a * &v`, and prints the broadcast view layout, result
layout and result. Source: 1.1, 1.2, 1.4, 1.7.

Executed stdout:

```text
2-Dim (dyn), contiguous: Custom
shape: [2, 2], stride: [0, 1], offset: 0
2-Dim (dyn), contiguous: Cc
shape: [2, 2], stride: [2, 1], offset: 0
[[ 10 40]
 [ 30 80]]
```

### 2.3 `bcast_colmajor_01` (`example_bcast_colmajor`, lines 289-326)

The same expression and storage as 2.2 on a ColMajor device. The broadcast
view's stride is `[1, 0]`; `v` scales rows rather than columns; the result
layout is F `[1, 2]`. Assertions cover the layout and all four values. Source:
1.1, 1.2, 1.4.

Executed stdout:

```text
2-Dim (dyn), contiguous: Custom
shape: [2, 2], stride: [1, 0], offset: 0
2-Dim (dyn), contiguous: Ff
shape: [2, 2], stride: [1, 2], offset: 0
[[ 10 20]
 [ 60 80]]
```

### 2.4 `bcast_api_01` (`example_bcast_api`, lines 329-380)

Demonstrates the real API names: `rt::broadcast_to` (alias of `to_broadcast`,
returns a view) and `rt::broadcast_arrays`. The reference-input array form
yields `Vec<TensorView>`; the owned `vec![a2, b2]` form yields owned
`Vec<TensorAny<...>>`; pointer identity proves no copy in both cases. Source:
1.2.

Executed stdout:

```text
2-Dim (dyn), contiguous: Custom
shape: [2, 3], stride: [0, 1], offset: 0
[[ 0 0 0]
 [ 1 1 1]]
[[ 0 1 2]
 [ 0 1 2]]
```

The first block is `a_b.layout()` (`a` broadcast from `(3,)` to `(2, 3)`), the
second is `views[1]` (`b` broadcast from `(2, 1)`), and the third is
`owned[0]` (the owned broadcast of the same `(3,)` vector).

### 2.5 `bcast_explicit_01` (`example_bcast_explicit`, lines 383-437)

Shows the explicit `(1, 2)` form via `v.i((NewAxis, ..))` and via
`v.reshape([1, 2])`, compared with the RowMajor implicit `(2,)` form, and
checks the explicit form on a ColMajor device as well. All assertions are
before the two prints. Source: 1.3, 1.4.

Executed stdout (RowMajor explicit, then ColMajor explicit):

```text
[[ 10 40]
 [ 30 80]]
[[ 10 40]
 [ 30 80]]
```

The anchor also asserts (not printed) that `implicit`, `explicit`,
`explicit_reshape`, and `explicit_col` have shape `[2, 2]` and stride
`[2, 1]`, and that every cell of the explicit variants equals the RowMajor
implicit result. The ColMajor explicit result keeps a C layout `[2, 1]`
because both operands share the contiguous axis; see 1.4 and section 5.

### 2.6 `bcast_error_01` (`example_bcast_error`, lines 439-460)

`#[should_panic(expected = "Broadcasting failed.")]`. On a ColMajor device,
`a` is `(2, 3)` and `v` is `(3,)`. The fallible `rt::mul_f(&a, &v)` returns an
`InvalidLayout` error whose `Debug` text is checked to contain
`"InvalidLayout"` and `"Broadcasting failed."`; then `let _ = &a * &v;`
triggers the panicking form on the same check. Source: 1.1, 1.5.

Executed stdout: empty. Observed panic payload (registry path abbreviated):

```text
RSTSR Error: InvalidLayout("reg/rstsr-common-0.10.4/src/layout/broadcast.rs:70: Error::InvalidLayout : Broadcasting failed. : d1 = 2 not equal to d2 = 3")
```

The listing comment uses a `...` prefix in place of the registry path. In the
actual run, the panic location is `reg/rstsr-common-0.10.4/src/error.rs:118:21`,
and with `RUST_BACKTRACE=1` the RSTSR backtrace and standard backtrace blocks
are also printed to stderr. The payload's path and line are build-specific; the
semantic substring `Broadcasting failed.` and the error variant are the stable
parts.

### 2.7 `bcast_stacked_01` (`example_bcast_stacked`, lines 463-504)

Stacks two `2 x 3` matrices into `(2, 2, 3)` via `rt::stack([&m0, &m1])`
(default new axis 0), asserts the stacked stride `[6, 3, 1]`, then multiplies
by a `3 x 2` matrix with `%`. The right-hand side has no leading axis, so it is
broadcast across both stacked matrices. The result layout (C, `[4, 2, 1]`) and
each output block are asserted against the corresponding per-matrix products.
Source: 1.6.

Executed stdout:

```text
3-Dim (dyn), contiguous: Cc
shape: [2, 2, 2], stride: [4, 2, 1], offset: 0
[[[  2  3]
  [  8  9]]

 [[ 22 23]
  [ 28 29]]]
```

### 2.8 `bcast_dedicated_01` (`example_bcast_dedicated`, lines 507-546)

Uses a dedicated contraction, `rt::matmul(&a, &b)` (`a` is `(2, 2, 3)`, `b` is
`(3, 2)`), and compares the result to an explicitly written triple loop. The
manual loop is intended as the baseline the page argues against; no timing
claims are made. Shape, stride `[4, 2, 1]`, and flattened values are asserted.
Source: 1.6.

Executed stdout:

```text
[[[  2  3]
  [  8  9]]

 [[ 14 15]
  [ 20 21]]]
```

## 3. HEAD vs 0.10.4 differences

The book executes the registry 0.10.4 crates (`book/Cargo.lock`); HEAD is
`0.11.0-alpha.1` plus documentation commits. No scratch crate was created
outside the repository because this task's only allowed paths are the listing
and this report. The comparison was therefore done by source inspection and
normalized code diffs.

### 3.1 Used APIs and code equivalence

| Area / API | HEAD | 0.10.4 | Behaviour |
| --- | --- | --- | --- |
| `broadcast_shape`, `broadcast_layout`, `update_layout_by_shape` (`rstsr-common/src/layout/broadcast.rs`) | 21-95, 166-182, 207-250 | same lines, identical file | identical |
| `broadcast_shapes` / `_f` | 106, 113 | 104, 111 | identical |
| `broadcast_arrays` / `_f` and impls | 285/295; impls 315, 346, 380, 393 | 312/322; impls 342, 373, 407, 420 | identical |
| `to_broadcast` / `into_broadcast` / aliases / methods | 611/637/647-650/661, 672 | 759/785/795-798/809, 820 | identical |
| `get_layout_for_binary_op`, `layout_for_array_copy`, `greedy_layout` (`rearrangement.rs`) | 404-473, 129+, 36-117 | identical file | identical |
| `TensorIterOrder` default / `FlagOrder` default (`flags.rs`) | 120, 149-152, 58-64 | identical file | identical |
| `TensorMulAPI` impl and `Mul` operator (`op_binary_arithmetic.rs`) | 1559-1606, 1499-1542 | 277-324, 221-258 | body byte-identical; layout sites 1586/1590/1592-1595 vs 304/308/310-313 |
| `TensorOpAPI::op` unwrap | 135-140 | 123-128 | identical |
| `NewAxis` / `dim_insert` (`indexer.rs`, `prelude.rs`) | 19, 316-342, prelude 17 | identical files | identical |
| `reshape` method | 1383 | 1341 | code identical |
| `stack` / `concat` (`creation_from_tensor.rs`) | 1306 / 745; layout 821 | 1410 / 805; layout 881 | identical |
| `matmul` / `Rem` (`linalg/matmul.rs`) | 156 / 546 | 133 / 473 | identical |
| `asarray` explicit layout (`asarray.rs`) | 503-516 | 448-461 | identical |
| `rstsr_unwrap` / assertion macro (`error.rs`) | 101-127, 213-256 | same lines | identical |
| tensor/layout formatting (`format_tensor.rs`, `format_layout.rs`) | no code changes | no code changes | identical |
| `as_ptr` (`ownership_conversion.rs`) | 869-873 | 668-673 | equivalent (base + offset; HEAD uses `wrapping_add`) |

Normalized code diffs (comments and `#[doc]` removed) were empty for
`manipulation/broadcast.rs`, `layout/broadcast.rs`, `layout/rearrangement.rs`,
`layout/matmul.rs`, `linalg/matmul.rs`, `creation_from_tensor.rs`,
`asarray.rs`, `creation.rs`, `format/format_tensor.rs`,
`format_layout.rs`, `flags.rs`, `iterator_elem.rs`, `layout/indexer.rs`,
`layout/reshape.rs`, `prelude.rs` (common), and `error.rs`.

### 3.2 Documentation-only changes

- `rstsr-core/src/tensor/operators/op_binary_arithmetic.rs`: HEAD adds large
  per-operation docstrings (including the Row/Column Major notice and the
  "result layout keeps the contiguous axes..." paragraph at `:202`, `:457`
  etc.) and an `anchor` column in the `with_output` macro. The generated
  `TensorMulAPI` body and the layout selection code are unchanged. 0.10.4
  lacks those per-op docs.
- `rstsr-core/src/tensor/operators/op_binary_common.rs`: HEAD adds
  `order_fixture!`/`order_example!` doc macros and expanded docs; the behavior
  sites correspond 1:1 (`:190-192` vs 0.10.4 `:168-170`).
- `manipulation/broadcast.rs`, `creation_from_tensor.rs`, `linalg/matmul.rs`,
  `ownership_conversion.rs`: docs expanded and line numbers shifted; code
  bodies match.
- `rstsr-common/src/layout/matmul.rs` docs already state the RowMajor and
  reversed-ColMajor rule in both versions; `rstsr-core/src/tensor/linalg/matmul.rs`
  docs in 0.10.4 already state the owned/default-order-contiguous result.
- `order_semantics.md` and some doc strings differ in wording; see 1.8 for the
  one overbroad statement that matters here.

### 3.3 Unrelated changes in HEAD

- `rstsr-core/src/tensor/array_indexing.rs`: advanced-indexing error-message
  wording changes, a value-shape check for assignment, and helper refactors.
  The basic indexing path used by `NewAxis` (`Indexer::Insert` and
  `dim_insert`) is unchanged.
- `rstsr-core/src/tensor/indexing.rs`: adds `get_index`/`get_index_f`; existing
  indexing is unchanged.
- `rstsr-core/src/tensor/ownership_conversion.rs`: changes `to_vec` to the
  typed CPU-vector form (with a new `to_vec_f`), adds `to_raw`, and adds
  `TensorView::into_vec`; `as_ptr`/`as_mut_ptr` use `wrapping_add`; existing
  pointer semantics for non-empty host storage are equivalent.
- `rstsr-core/src/prelude.rs`: adds `overwritable_convert`/`TensorMutable1/2`
  exports; no used API was removed.

### 3.4 Conclusion for 0.10.4 vs HEAD

For the APIs and code paths used by all eight anchors, HEAD and 0.10.4 are
code-identical; the only differences are documentation, line shifts, and
unrelated additions. Therefore the 0.10.4-executed outputs in section 2 are
expected to be identical on HEAD. The exact panic path prefix and line numbers
inside the payload are build/version-specific (the `...` placeholder in the
anchor avoids hard-coding them). This is a source-level equivalence check, not
a HEAD execution: the book lockfile remains 0.10.4 and no scratch build was
performed within this task's scope.

## 4. Existing anchors modified

**None.** The diff against HEAD is one append hunk after line 220; all
pre-existing lines and anchors are untouched. Reasons:

- None of the existing anchors makes a statement contradicted by the source:
  they are arithmetic, `%`/`rem`, LT-OS-MP2, AO-to-MO, and memory-aspect
  examples, and they pass under the default RowMajor order.
- Their RowMajor reliance is a page-level framing matter. Rewriting the
  warning/prose in `05-arithmetics_and_broadcasting.mdx` is the writer's task
  and is not done here. Two minimal consequences for the writer:
  - If the page keeps `lt_os_mp2_*`, `ao2mo_vo_*`, and `star_as_elem_mult` as
    RowMajor illustrations, the text should continue to say so (as the old
    warning did); the new 2H anchors set the order explicitly.
  - The old anchors have no assertions before their output, and `ao2mo_vo_02`
    prints layouts without `// output:` comments. This is pre-existing and was
    left unchanged because it is outside the append-only scope for 2H. If the
    revised page needs those examples to meet the new listing rules, they would
    need a separate change; I did not make one.
- Adding explicit `set_default_order(RowMajor)` to the old anchors would make
  them robust if the book were ever built with the `col_major` feature, but it
  would alter existing anchors and outputs. Not done; reported here.

## 5. Uncertainties and notes for the page writer

1. **Pair interpretation (`bcast_rowmajor_01` / `bcast_colmajor_01`).**
   The pair uses the same expression `&a * &v`, the same shapes `(2, 2)` and
   `(2,)`, and the same C-pinned storage on both devices. The elementwise
   multiplication operation is unchanged, but the implicit lower-rank
   alignment differs: `v` scales columns under RowMajor (`[[10, 40],
   [30, 80]]`) and rows under ColMajor (`[[10, 20], [60, 80]]`). This matches
   the requirement to show where operands align and how result values/layout
   differ. If the page instead wants the *same intended axis mapping* on both
   devices, that is what `bcast_explicit_01` demonstrates with `(1, 2)`; the
   implicit pairs intentionally do not produce equal values. The writer should
   not claim the two implicit pairs perform the same axis mapping.
2. **Result layout is not simply "device order" for elementwise ops.**
   In the pair, RowMajor yields C and ColMajor yields F, but in the explicit
   ColMajor case the result keeps C `[2, 1]` because both operands share a
   contiguous axis. Source and probe results are in 1.4. A safe page statement
   is: "The pair examples show C and F result layouts; in general an elementwise
   result keeps the operands' shared contiguous axes and the device default
   order orders the remaining axes." Avoid saying all elementwise results are
   F-contiguous under ColMajor. If the page does not want to teach this detail,
   it can simply narrate the pair layouts and avoid a general claim; the
   explicit anchor does not print its result layout (it only asserts the
   stride).
3. **`order_semantics.md` and `07-device_selection.mdx` overstatements.**
   These are outside 2H's file scope (1.8). The HEAD arithmetic rustdoc already
   has the accurate rule; the lead/2C may want to align those docs before the
   book page links to them.
4. **Explicit anchor and `NewAxis`.**
   `v.i((NewAxis, ..))` gives shape `[1, 2]`; its internal layout is
   `CcFf` with stride `[1, 1]` on both devices in this case, because
   `dim_insert` chooses stride 1 (or a neighbor stride), not a zero stride.
   I removed the layout print from the explicit anchor so the snippet does not
   need to explain `CcFf`; the shape assertion and the resulting matrices carry
   the teaching point. If the writer wants that layout visible, it can be
   restored; the earlier run printed `2-Dim (dyn), contiguous: CcFf` and
   `shape: [1, 2], stride: [1, 1], offset: 0`.
5. **Error anchor message and tests.**
   The full panic payload contains a host-specific registry path and a
   version-specific line (`.../rstsr-common-0.10.4/src/layout/broadcast.rs:70`),
   plus optional backtrace blocks. The listing comment intentionally uses
   `.../broadcast.rs:70`; the executable checks use the stable substring
   `Broadcasting failed.` and the `InvalidLayout` variant. If the page shows
   the full payload, it should either omit the path or label it as an example
   from this build; do not hard-code the absolute registry path in tracked
   content.
6. **Error shape choice.**
   `(2, 3) * (3,)` is the ColMajor trap, while `(2, 3) * (2,)` is the
   RowMajor trap (accepted under ColMajor). The error anchor uses the former
   because it is the NumPy-shaped case readers are likely to write. The page
   can mention the symmetric case using the shape assertion in `bcast_shape_01`
   and the HEAD arithmetic docs example; it is not separately executed in this
   listing.
7. **Scope and portability of the outputs.**
   All new anchors use `DeviceCpuSerial` and explicit order settings; the
   layout names printed by the anchors (`Cc`, `Ff`, `Custom`) and the `CcFf`
   seen in the removed layout probe are CPU-serial/0.10.4 display output. No
   timing, speedup, or GPU claim is made anywhere in the new code.
   `bcast_dedicated_01` compares values only; `%` is matrix multiplication as
   documented on the page.
8. **Existing RowMajor examples.**
   The old anchors rely on the default RowMajor order. If the writer decides to
   present them as order-independent or to add assertions/comments to them,
   that is a separate edit beyond this append-only work. The new anchors are
   self-contained and set the order themselves.

## 6. Validation actually run

1. Final targeted test command (exact command in section 0), run from `book/`:
   - exit code 0;
   - `test result: ok. 14 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out`;
   - all eight new tests and all six existing tests ran with
     `--nocapture --test-threads=1`.
2. Output-comment verification script:
   - extracted each new anchor's `println!` output comments and compared them
     with the captured stdout;
   - results: `bcast_shape_01`, `bcast_rowmajor_01`, `bcast_colmajor_01`,
     `bcast_api_01`, `bcast_explicit_01`, `bcast_stacked_01`,
     `bcast_dedicated_01` all MATCH; `bcast_error_01` has no stdout and was
     checked via its panic payload and `#[should_panic]` match.
3. Assertions-before-print check: every new anchor has zero assertions after
   its first `println!`; `bcast_error_01` has no `println!`.
4. Hygiene checks on the appended section:
   - `git diff --check` clean;
   - single append hunk `@@ -220,0 +221,326 @@`;
   - no em dash/en dash, no absolute local path, no trajectory/local reference
     in the appended code/comments.
5. Temporary probes (appended and removed; not in the final diff):
   - a layout probe on 0.10.4 established the C/F result-layout behavior in
     1.4 (C+C, F+F, zeros, arange+reshape, C+broadcast(C));
   - the final probe's first compile failed only because `rt::zeros` needed a
     type annotation; it was corrected and then removed. No test failures or
     warnings remain in the final run.
6. No `cargo fmt`, no book build (`npm run build`), no full `cargo test`, no
   HEAD build/scratch crate, and no commit/push/fetch/rebase were executed in
   this worker; the focused listing test and the checks above are the extent of
   validation here.

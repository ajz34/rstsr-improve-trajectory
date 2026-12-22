# PHASE2-NON-GPU-SCOUT-2A: advanced indexing anchors (`indexing.rs`)

## Scope and verification basis

- Worker: `phase2-nongpu-writer/w-2a-indexing`.
- Owned files:
  - `book/listings/features-default/tests/indexing.rs`: append-only, block at lines 267-412 (+146 lines, 0 removed; no existing line changed).
  - This report.
- No commits, pushes, fetches, worktrees, `cargo fmt`, or edits to any other file. Other changes under `book/listings/features-default/tests/` come from other workers and were not modified or inspected for this report.
- Runtime baseline: the book listings compile against crates.io `rstsr 0.10.4` / `rstsr-core 0.10.4` (`book/Cargo.lock:999-1002`). `book/Cargo.toml:14` enables `linalg`, `faer` and `openblas`; `DeviceCpu` is `DeviceFaer` (`rstsr-core-0.10.4/src/lib.rs:46`, HEAD `rstsr-core/src/lib.rs:49`). Paths prefixed `rstsr-core-0.10.4/` are the cargo registry source for the pinned version; unprefixed `rstsr-core/...` paths are the working tree.
- Source-check baseline: workspace `rstsr/` at `3fcb06a4` on `261217/docs-revamp`, crate version `0.11.0-alpha.1` (HEAD).
- Exact command used for the final run:

```text
cd book && RUST_BACKTRACE=1 RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 RUSTFLAGS="-l openblas -l gomp -l lapack" cargo test -p features-default --test indexing -- --nocapture --test-threads=1
```

  Result: `test result: ok. 16 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out` (11 pre-existing tests + 5 new tests).
- Every new `// output:` comment block was compared byte-for-byte against the captured stdout of its test: all 5 match. Every `assert...` line in the five new anchors precedes the first `println!` of its anchor.
- HEAD was source-checked only, not compiled or executed: the book lockfile pins 0.10.4 and was not modified. Any statement below marked source-derived comes from reading the HEAD code.

## 1. Source evidence

### 1.1 API inventory: all relevant APIs exist in both 0.10.4 and HEAD

All functions requested for this check exist in both versions. Methods are listed as `free fn / _f`; the `method` columns give the associated `TensorAny` method line numbers.

| API | 0.10.4 free fn / `_f` | 0.10.4 methods | HEAD free fn / `_f` | HEAD methods | Form and result |
| --- | --- | --- | --- | --- | --- |
| `array_index` | `array_indexing.rs:841` / `:490` | `:890` / `:880` | `:857` / `:538` | `:906` / `:896` | Gather; returns `TensorCow`; owned when any array/mask indexer, view for basic only |
| `array_index_assign` | `array_indexing.rs:1113` / `:901` | `:1167` / `:1145` | `:1213` / `:917` | `:1267` / `:1245` | Scatter in place; returns `()` |
| `mask_select` | `adv_indexing.rs:912` / `:797` | `:1045` / `:1034` | `:927` / `:770` | `:1092` / `:1078` | Owned `Tensor`; boolean mask tensor, whole-tensor selection |
| `mask_fill` | `adv_indexing.rs:1009` / `:935` | `:1073` / `:1061` | `:1050` / `:950` | `:1126` / `:1111` | In-place scalar fill through a boolean mask tensor |
| `bool_select` | `adv_indexing.rs:456` / `:350` | `:483` / `:474` | `:403` / `:314` | `:436` / `:425` | Owned `Tensor`; host bool list (or a single bool) along one axis |
| `index_select` | `adv_indexing.rs:169` / `:15` | `:315` / `:302` | `:151` / `:19` | `:278` / `:267` | Owned `Tensor`; host integer list along one axis |
| `take` | `adv_indexing.rs:283` / `:183` | `:334` / `:322` | `:248` / `:165` | `:298` / `:288` | Owned `Tensor`; host integer list along one axis |
| `take_along_axis` | `adv_indexing.rs:687` / `:498` | `:741` / `:720` | `:652` / `:451` | `:712` / `:689` | Owned `Tensor`; `isize` index tensor of the same rank as the input |
| `put_along_axis` | `adv_indexing.rs:1240` / `:1089` | `:1576` / `:1554` | `:1390` / `:1142` | `:1854` / `:1830` | In-place scatter; `isize` index tensor |
| `index_put` | `adv_indexing.rs:1395` / `:1264` | `:1610` / `:1597` | `:1618` / `:1416` | `:1890` / `:1877` | In-place scatter; host integer list along one axis |
| `mask_assign` | `adv_indexing.rs:1515` / `:1412` | `:1653` / `:1623` | `:1791` / `:1635` | `:1933` / `:1903` | In-place array-valued mask write; routes through `array_index_assign` |

`array_indexer.rs` and `nonzero.rs` have zero non-comment production-code differences between 0.10.4 and HEAD; their documentation comments differ. `array_indexing.rs` and `adv_indexing.rs` have the production-code differences listed in section 3.

### 1.2 How index arrays are passed (identical conversion surface in both versions)

`ArrayIndexer` variants are `Basic(Indexer)`, `ArrayIndex(Tensor<isize, B, IxD>)`, `ArrayBool(Tensor<bool, B, IxD>)`, `OneDimIndex(Vec<isize>)` and `OneDimBool(Vec<bool>)` (0.10.4 `array_indexer.rs:34,40,43,46`; HEAD `:31,37,40,43`).

- Per-axis arrays are supplied as a tuple of up to six indexers (`impl_from_tuple_to_array_index_args`, 0.10.4 `array_indexer.rs:550,568-573`; HEAD `:538,556-561`), as an explicit `Vec<ArrayIndexer<B>>`, or as one indexer.
- A bare host list/vector is one index array on axis 0, not a tuple of integer selects. A tuple is required for several axes. Current docs state this at HEAD `array_indexing.rs:645-656` and 0.10.4 `:595-610`.
- Host integer lists are accepted as `Vec`, `&Vec`, `&[T]`, `[T; N]`, `&[T; N]` for `isize`, `usize`, `u32`, `i32`, `u64`, `i64` (0.10.4 `array_indexer.rs:297`; HEAD `:285`). Host scalar integers use the same six types (0.10.4 `:195`; HEAD `:183`).
- Integer tensor index arrays must have element type `isize`, either owned or borrowed (`From<TensorAny<R, isize, B, IxD>>` / `From<&TensorAny<R, isize, B, IxD>>`: 0.10.4 `array_indexer.rs:369,385`; HEAD `:357,373`). An `i32` tensor is not accepted as an index array.
- Boolean tensor index arrays must have element type `bool` (0.10.4 `array_indexer.rs:401,417`; HEAD `:389,405`). Host boolean lists are accepted as `Vec<bool>`, `&Vec<bool>`, `&[bool]`, `[bool; N]`, `&[bool; N]` (0.10.4 `ArrayIndexer` impls at `:323,324,342`, `ArrayIndexArgs` at `:351`; HEAD `:311,312,330` and `:339`).
- Tensor index arrays and boolean mask tensors must be on the same device as the source. The check is inside lowering: 0.10.4 `array_indexing.rs:213-217` (mask) and `:233-237` (integer array); HEAD `:261-265` and `:281-285`. Host lists have no device restriction.
- `None` is accepted as a new axis and `NewAxis` is `Indexer::Insert`; `Some(n)` is rejected with `InvalidValue` (0.10.4 `array_indexer.rs:143-156`; HEAD `:131-144`).
- Ranges, slices, `SliceI`, `Ellipsis` and `Indexer` values are accepted through `From<Indexer>` and the slice macro (0.10.4 `array_indexer.rs:108,122,131`; HEAD `:96,110,119`). At most one `Ellipsis` is allowed (0.10.4 `array_indexing.rs:264`; HEAD `:312`).
- Boolean mask contract inside `array_index`: a mask consumes as many source axes as its own rank; each mask axis size must equal the corresponding source axis size or be 0 (0.10.4 `array_indexing.rs:306-320`, check at `:310`; HEAD `:354-368`, check at `:358`). A zero-dimensional boolean tensor is rejected with `UnImplemented` (`bool_scalar_declined`: 0.10.4 `:13-24` and `:218-220`; HEAD `:13-24` and `:266-268`). A zero-dimensional integer tensor is lowered to a scalar `Select` and therefore acts as basic indexing (0.10.4 `:238-243`; HEAD `:286-291`).
- `array_index_assign` value: any tensor or tensor view (no scalar), broadcast to the selection and cast to the destination dtype (0.10.4 `array_indexing.rs:1049-1050`; HEAD `:1176-1178`). The destination must not be a broadcasted view in both versions (0.10.4 `:926`; HEAD `:942`). HEAD additionally requires the broadcast value shape to equal the selection shape (see section 3).
- Errors relevant to the anchors: a basic integer `Select` out of range raises `Integer index out of range along axis N.` (0.10.4 `array_indexing.rs:370`; HEAD `:418`); an index-array entry out of range raises `Array index out of range along axis N.` (0.10.4 `:108`; HEAD `:107`, called with `"Array"`).

### 1.3 Ownership and view rules

- `array_index` / `array_index_f` return `TensorCow<'a, T, B, IxD>` (0.10.4 `array_indexing.rs:490,841`; HEAD `:538,857`).
- Basic-only path: when no integer array, boolean mask or host index list is present, `resolve_array_index` returns `ResolvedArrayIndex::Basic`, and `array_index_f` returns `into_slice_f(tensor.view(), ...).into_cow()`, a borrowed view (0.10.4 `:513-515`; HEAD `:561-563`).
- Array path: a fresh device buffer is allocated (`uninit_impl`), written by `device.array_index`, wrapped in `Tensor::new_f`, and returned via `into_cow()`; this is an owned `TensorCow` (0.10.4 `:517-535`; HEAD `:565-583`).
- `TensorCow::is_owned` distinguishes the two (0.10.4 `tensorbase.rs:238-243`; HEAD `:260-266`). The 0.10.4 unit tests confirm `!d.is_owned()` for basic slicing and a zero-dimensional integer tensor (`array_indexing.rs:1207-1210`, `:1263-1268`); positive ownership for array indexing follows from the array branch constructing `Tensor::new_f` and `into_cow()` (0.10.4 `:534-535`; HEAD `:582-583`). HEAD has the same zero-dimensional integer test at `:1363`.
- A boolean mask is an array path, so it always returns an owned tensor; an empty index array still returns an owned empty tensor. A zero-dimensional integer tensor is the only tensor index that returns a view.
- Helpers: `index_select`, `take`, `bool_select`, `take_along_axis` and `mask_select` return owned `Tensor<T, B, IxD>` objects (allocation sites: `index_select_f` 0.10.4 `adv_indexing.rs:15-...`, `take_f :183-...`, `bool_select_f :350-...`, `take_along_axis_f :498-...`, `mask_select_f :797-841`; HEAD `:19`, `:165`, `:314`, `:451`, `:770-820`). `mask_fill`, `put_along_axis`, `index_put` and `mask_assign` modify the destination in place and return `()`.
- `array_index_assign` modifies the destination in place and returns `()`; the basic path assigns through a mutable slice view (0.10.4 `:928-931`; HEAD `:945-947`), and the array path passes the original storage to `device.array_index_assign` (0.10.4 `:934-...`; HEAD `:949-...`).

Anchor 1 (`adv_index_gather_01`) relies on: the tuple conversion, `isize` tensor conversion, `TensorCow` return, the `is_owned()` result for the array path, non-aliasing (`a.raw().as_ptr() != b.raw().as_ptr()`), and source immutability.

### 1.4 Broadcast and placement per device default order

The same algorithm runs in both versions (0.10.4 `array_indexing.rs:335-467`; HEAD `:383-515`):

1. Lower indexers: host integer lists become array entries, masks become one coordinate array per consumed axis, zero-dimensional integer tensors become `Select`, and a zero-width ellipsis becomes `Noop` (0.10.4 `:197-250`; HEAD `:245-298`).
2. Expand the ellipsis and check each mask axis against the source axis; mask axes must match or be 0 (0.10.4 `:289-333`; HEAD `:337-376`).
3. Walk entries and classify placement (0.10.4 `:335-356`; HEAD `:383-404`):
   - `advanced = matches!(Select(_) | Array{..})` (0.10.4 `:345`; HEAD `:393`). A plain integer `Select` counts as advanced for grouping.
   - `consec_status`: `-1` before any advanced entry, `0` inside an advanced run, `1` after a non-advanced entry that follows an advanced run, `2` if an advanced entry appears again after that.
   - `consec` is set to the current result-axis count at the first advanced entry; a later separated advanced entry sets `consec = 0` and `consec_status = 2`.
4. Build the non-array subspace layout from slices, inserted axes and integer selects, with integer selects folded into the offset (0.10.4 `:360-410`; HEAD `:405-466`). Let `base_layout.ndim()` be this subspace rank.
5. Broadcast all index-array shapes trailing-aligned (align from the last axis): for each index array of rank `d` and each axis `d'`, the target slot is `fancy_ndim - d + d'`; a dimension of 1 does not contribute, and a clash raises `IndexError` (0.10.4 `:421-455`; HEAD `:468-497`). This applies to all array entries, including each axis produced by a mask.
6. Placement of the broadcast block (0.10.4 `:457-467`; HEAD `:505-515`):
   - `consec = if order == ColMajor && consec_status == 2 { base_layout.ndim() } else { consec }` (0.10.4 `:461`; HEAD `:509`).
   - Output shape is `base_shape[..consec] + bulk_shape + base_shape[consec..]` (0.10.4 `:465-467`; HEAD `:513-515`).

Consequences for the two device orders:

- RowMajor: a displaced advanced run goes to the front; a run that stays together keeps its in-place position. This matches NumPy's placement rule.
- ColMajor: a displaced advanced run goes to the back (after all non-array subspace axes); a run that stays together keeps its position. A leading together run is still placed at position 0 in both orders.
- Equal extents can make the shape vector coincide even when the run is displaced; the logical positions of the values can still differ (HEAD docs `array_indexing.rs:630-640`; 0.10.4 docs at `:576-588` stated the older, overstrong "shape differs exactly when advanced indexers are apart").
- The result buffer is allocated contiguously in the device default order (`out_shape.new_contig(None, order)`: 0.10.4 `:518`; HEAD `:566`). The logical values of integer gathers and of `mask_fill` are order-independent (documented at HEAD `adv_indexing.rs:68,181,340,568,977`; 0.10.4 docs state "behaves identically under RowMajor and ColMajor"), while the memory arrangement follows the device order. `mask_select` and rank-2-or-more boolean masks inside `array_index` are the exceptions that also reorder the count dimension, as described next.
- The entries of an index array are resolved in the device default order (0.10.4 `array_indexing.rs:478`; HEAD `:526`). For gathers this order does not change the logical values, because each output position is a fixed gather; for a boolean mask, whose coordinate arrays are generated in `nonzero` visit order, it does change the order along the count dimension for rank-2-or-more masks.

Anchor 2 (`adv_index_mixed_01`) relies on trailing-aligned broadcasting of shapes `[2, 1]` and `[1, 3]` to `[2, 3]`, and on the together run being placed in place after the leading `1..3` range, producing shape `[2, 2, 3]`.

Anchor 5 (`adv_index_order_01`) relies on the walk treating the two index arrays separated by `..` as a displaced run, on `consec_status == 2` causing `consec = base_layout.ndim()` under ColMajor, and on `to_device` re-homing the same logical tensor to a second device with a different default order.

### 1.5 Boolean masks and mask helpers

- Inside `array_index`, a host bool list becomes a mask with one coordinate array; a bool tensor mask is converted with `nonzero_f` in the device default order (`nonzero.rs:8-47` in both versions). A mask consumes its rank's worth of axes and contributes one broadcast dimension per mask axis, of length equal to the number of true entries (the count). For a 2-D mask on a 2-D tensor this yields one count dimension; for a 1-D mask on a 2-D tensor it yields `[count, trailing]` under RowMajor (0.10.4 `array_indexing.rs:202-230,306-319`; HEAD `:250-278,354-367`).
- `mask_select` takes a boolean mask tensor covering a leading subset of axes and returns `(count,) + x.shape[mask.ndim()..]`; each mask axis must match or be 0 (0.10.4 `adv_indexing.rs:767-841`; HEAD `:740-820`). The selection sequence is the mask's nonzero visit order, and the result is allocated contiguously in the device default order. HEAD documents explicitly that a 0-d mask selects all or nothing and adds a count axis of length 0 or 1 (`:840`); its implementation body is the same as 0.10.4. The deliberate departure from the Python Array API row-major rule is documented at HEAD `:812-830` and 0.10.4 `:852-865`.
- `mask_fill` writes a scalar `T` into every true position of a mask tensor; `bool_select` is different: it takes a host bool list and selects positions along one axis via `AxesIndex<bool>`, returning an owned tensor (0.10.4 `adv_indexing.rs:350-370,456`; HEAD `:314-332,403`). `bool_select` is not a boolean-tensor-mask helper.
- `check_mask_axes` (0.10.4 `adv_indexing.rs:767-795`; HEAD `:740-764`) is shared by `mask_select`/`mask_fill` and matches the `array_index` mask check.
- Anchor 3 (`adv_index_bool_01`) relies on: 1-D host mask through `array_index` keeping rows; 2-D bool tensor mask consuming both axes and producing a one-dimensional count result in nonzero row-major order; `mask_select` selecting the same positions.

### 1.6 Scatter with `array_index_assign`

- The indexer surface, placement and broadcast shape are shared with `array_index` (0.10.4 `array_indexing.rs:962-973`; HEAD `:995-1012`).
- Values are cast to the destination dtype and broadcast to the selection shape; duplicate selected positions write last in device default order (0.10.4 `:973`; HEAD `:1001-1003`). Scalars are not accepted as the value tensor (0.10.4 `:1050`; HEAD `:1176-1178`).
- The destination must not be a broadcasted view in both versions (0.10.4 `:926`; HEAD `:942`).
- The basic path assigns through `slice_mut_f`; the array path writes the destination storage in place (0.10.4 `:928-960`; HEAD `:945-980`).
- Anchor 4 (`adv_index_assign_01`) uses a tuple of two host index lists zipped pairwise, with a value tensor of shape `[2]` matching the selection shape `[2]`. It relies on the scalar-free tensor value, the in-place write, and distinct target positions.

### 1.7 Evidence map for the five anchors

| Anchor | Behavior asserted in the test | 0.10.4 evidence | HEAD evidence |
| --- | --- | --- | --- |
| `adv_index_gather_01` | Tuple of one `isize` tensor and one host list; result shape `[2, 2]`; `is_owned()` true; source pointer distinct; source unchanged | `array_indexer.rs:369,297`; `array_indexing.rs:490,517-535`; `tensorbase.rs:243` | `array_indexer.rs:357,285`; `array_indexing.rs:538,565-583`; `tensorbase.rs:266` |
| `adv_index_mixed_01` | Range `1..3` plus shapes `[2, 1]` and `[1, 3]` broadcast trailing-aligned to `[2, 3]`; output shape `[2, 2, 3]`; values in layout order | `array_indexing.rs:345,421-455,457-467`; `array_indexer.rs:119` | `array_indexing.rs:393,468-497,505-515`; `array_indexer.rs:107` |
| `adv_index_bool_01` | Host 1-D mask; bool tensor 2-D mask consumes both axes; count dimension; `mask_select` agrees | `array_indexer.rs:323,401`; `array_indexing.rs:224,260,310`; `adv_indexing.rs:797-841`; `nonzero.rs:8-47` | `array_indexer.rs:311,389`; `array_indexing.rs:272,308,358`; `adv_indexing.rs:770-820`; `nonzero.rs:8-47` |
| `adv_index_assign_01` | Zipped tuple assignment; value shape equals selection shape; destination flat values updated | `array_indexing.rs:1113,940,962-973` | `array_indexing.rs:1213,956-963,995-1012` |
| `adv_index_order_01` | RowMajor and ColMajor device default orders; same named index arrays and same `..` expression; shapes `[2, 3]` and `[3, 2]`; all 12 values | `array_indexing.rs:345,461,465-467,518`; `device_conversion.rs:40` | `array_indexing.rs:393,509,513-515,566`; `device_conversion.rs:121` |

### 1.8 Claims in `book/docs/fundamentals/04-indexing.mdx` checked against source

| Line | Claim | Verdict |
| --- | --- | --- |
| 38 | Advanced indexing is provided by `rt::array_index` (gather) and `rt::array_index_assign` (scatter). | Confirmed in both versions (section 1.1). |
| 40 | Index arrays are per indexed axis, as host lists or integer tensors; they broadcast trailing-aligned and mix with basic indexers (integers, ranges, `slice!`, `None`/`NewAxis`, `Ellipsis`). | Confirmed. Precision gaps: integer tensors must be `isize`; a bare host list is one index array on axis 0 and a tuple is needed for multiple axes; tensor index arrays must be on the same device as the source; `Some(n)` is rejected while `None` is accepted. |
| 41 | A boolean mask in `array_index` consumes as many axes as its rank and contributes one count dimension. | Confirmed (section 1.5). Omitted detail: each mask axis must match the source axis size or be 0 (0.10.4 `array_indexing.rs:310`; HEAD `:358`), and a 0-d boolean is rejected. |
| 42 | Boolean-mask helpers are `rt::mask_select` / `rt::mask_fill` and `rt::bool_select`. | Confirmed; all three exist in both versions. Precision: `mask_select`/`mask_fill` take boolean tensors; `bool_select` takes a host boolean list (or single bool) along one axis. |
| 43 | `rt::index_select`, `rt::take` and `rt::take_along_axis` operate along one axis. | Confirmed. Precision: `index_select`/`take` take host integer lists; `take_along_axis` takes an `isize` index tensor of the same rank as the input; all require an explicit axis. |
| 44 | Advanced indexing requires a copy and returns an owned tensor; a view is returned only when no index array is present. | Confirmed. Precision: a zero-dimensional integer tensor is accepted as a tensor index but lowers to a scalar `Select` and returns a view (0.10.4 `array_indexing.rs:238-243`, `:1263-1268`; HEAD `:286-291`, `:1363`); an empty index array still returns an owned empty tensor. |
| 45 | Grouped ("parenthesized") index tuples and zero-dimensional boolean indices are unsupported; use a 1-D mask, `mask_select` or `bool_select`. | Confirmed: no nested tuple conversion exists in `array_indexer.rs`, and a 0-d bool tensor raises `UnImplemented` (0.10.4 `array_indexing.rs:218-220`; HEAD `:266-268`). `mask_select` accepts a 0-d mask by source inspection (HEAD documents it at `adv_indexing.rs:840`); `bool_select` with a single bool selects axis position 0 when true. |
| 46 | `rt::take` requires an axis; NumPy's `axis = None` is not implemented. | Confirmed: `take` takes `axis: isize` (0.10.4 `adv_indexing.rs:283`; HEAD `:248`), so `None` does not type-check. |
| 47 | On RowMajor, broadcast dimensions follow NumPy's placement rule; on ColMajor, a run of integer index arrays separated by a basic indexer is placed at the back instead of the front, so the shape may differ. | Confirmed for the common case, but the wording is imprecise on three points (see below). |
| 48 | Element and block order follows the device default order; boolean index arrays deliberately differ from the Python Array API row-major rule. | Confirmed (section 1.5). Note: the linked `book/docs/order-issue.mdx` currently has no advanced-indexing section (its text only covers basic indexing and broadcasting). |

Line 47 precision gaps, all source-derived:

1. A plain integer `Select` counts as advanced for grouping (`advanced = Select(_) | Array{..}`: 0.10.4 `array_indexing.rs:345`; HEAD `:393`), and both versions' rustdoc state this explicitly. For example, on a 4-D tensor, `([0, 1], 2, [0, 1], ..)` keeps the whole block together because the integer between the two arrays is itself advanced; the broadcast dimensions stay in place under ColMajor rather than moving to the back. Reading "a run of integer index arrays separated by a basic indexer" as including an integer separator would predict the back placement and therefore a different shape. This counterexample was derived from the walk at 0.10.4 `:345-356` / HEAD `:393-404`; it was not executed.
2. A run that stays together keeps its position in both orders; only a displaced run moves to the back. The page only describes the displaced case, which is safe but incomplete.
3. The shape vector can coincide even when the run is displaced if the moved block and the axes it moves past have equal extents, though the logical positions differ (HEAD doc `array_indexing.rs:630-640`). The page's "may differ" is compatible with this, unlike the older 0.10.4 rustdoc wording "shape differs exactly when apart".

No claim in the page was found to be directly contradicted by the source. The items above are omissions or wording precision gaps for the prose writer.

## 2. Final anchors and exact printed output

All five anchors were appended after the existing last test in `book/listings/features-default/tests/indexing.rs` (new lines 267-412). Existing anchors and tests were left untouched.

| Anchor | Test function | Lines | Shows | Key assertions before `println!` |
| --- | --- | --- | --- | --- |
| `adv_index_gather_01` | `example_adv_index_gather` | 270-286 | Per-axis gather: one `isize` index tensor on axis 0, one host list on axis 1; result shape; owned result; source untouched | shape `[2, 2]`; `b.is_owned()`; source and result pointers differ; `a.shape() == [4, 3, 2]`; `a.to_shape([-1]).to_vec() == 0..24` |
| `adv_index_mixed_01` | `example_adv_index_mixed` | 291-309 | Range on axis 0 plus two index arrays broadcasting `[2, 1]` and `[1, 3]` to `[2, 3]`; broadcast block lands after the slice | shape `[2, 2, 3]`; flattened values `[10, 9, 11, 16, 15, 17, 19, 18, 20, 25, 24, 26]` |
| `adv_index_bool_01` | `example_adv_index_bool` | 314-344 | 1-D host mask keeps rows; 2-D bool tensor mask consumes both axes and adds a count dimension; `mask_select` gives the same positions | rows shape `[2, 4]` and values `[0, 1, 2, 3, 8, 9, 10, 11]`; 2-D mask shape `[4]` and values `[0, 2, 7, 10]`; `mask_select` the same |
| `adv_index_assign_01` | `example_adv_index_assign` | 349-361 | Zipped tuple assignment of two values through `rt::array_index_assign`; target values checked | target shape `[3, 4]`; flat target `[0, 10, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20]` |
| `adv_index_order_01` | `example_adv_index_order` | 366-411 | Same logical tensor on RowMajor and ColMajor devices; same named index arrays separated by `..`; shapes and all 12 logical values asserted | both device default orders; shapes `[2, 3]` and `[3, 2]`; all 12 row and column values |

Exact printed output of each anchor (captured from the 0.10.4 test run; identical to each `// output:` comment block):

### `adv_index_gather_01` (`example_adv_index_gather`)

```text
[2, 2]
[[ 22 23]
 [ 6 7]]
```

### `adv_index_mixed_01` (`example_adv_index_mixed`)

```text
[2, 2, 3]
[[[ 10 9 11]
  [ 16 15 17]]

 [[ 19 18 20]
  [ 25 24 26]]]
```

### `adv_index_bool_01` (`example_adv_index_bool`)

```text
[2, 4]
[[ 0 1 2 3]
 [ 8 9 10 11]]
[4]
[ 0 2 7 10]
```

### `adv_index_assign_01` (`example_adv_index_assign`)

```text
[[ 0 10 2 3]
 [ 4 5 6 7]
 [ 8 9 10 20]]
```

### `adv_index_order_01` (`example_adv_index_order`)

```text
RowMajor: [2, 3]
[[ 15 19 23]
 [ 2 6 10]]
ColMajor: [3, 2]
[[ 15 2]
 [ 19 6]
 [ 23 10]]
```

Test counts: 16 passed, 0 failed. The 11 pre-existing tests still pass. Verification of the output comments and assertion ordering was mechanical: an extraction script parsed each new anchor's `// output:` block and compared it with test stdout line by line, and checked that every line containing `assert` in each new anchor occurs before the anchor's first `println!`.

## 3. 0.10.4 executable behavior vs HEAD source differences

None of the differences below changes the five demonstrated behaviors. They are recorded because the prose and any future re-run of the listings may encounter them.

| Area | 0.10.4 | HEAD | Effect on these anchors |
| --- | --- | --- | --- |
| `to_vec` API (`ownership_conversion.rs`) | `to_vec()` returned the device raw buffer (`<B as DeviceRawAPI<T>>::Raw`); on `DeviceFaer` this is `Vec<T>`. Refactor renamed the raw accessors to `to_raw`/`to_raw_f`. | `to_vec()` returns a host `Vec<T>` (requires `DeviceToCpuAPI<T>`); the raw accessors are `to_raw`/`to_raw_f`. `DeviceFaer` implements `DeviceToCpuAPI` (`device_faer/device.rs:110`). | The anchors call `to_vec()` on 1-D CPU tensors; both versions return the same `Vec<i32>` values. Output and assertions unchanged. |
| `array_index_assign` value shape | Broadcasts value against the selection via `broadcast_layout_to_first`; no post-broadcast exact-equality assertion (`array_indexing.rs:940`). | Adds `lvalue.shape() == out_layout.shape()` before any write (`:956-963`); a value that would enlarge the selection is rejected. Docs at `:1004-1012`. | Anchor 4 uses a value of shape `[2]` for a selection of shape `[2]`, so the strict check passes identically. |
| `mask_fill` broadcasted destination | Docs say the destination must not be a broadcasted view, but `mask_fill_f` has no `is_broadcasted` guard (`adv_indexing.rs:935-950`). | Adds `rstsr_assert!(!tensor.layout().is_broadcasted(), ...)` (`:965`). | Not used by the anchors. |
| `take_along_axis` index resolution | Resolves indices with `IndexedIterLayout::new(..., RowMajor)` and reads `indices.raw()[off]`; requires `Raw = Vec<usize>`/`Vec<isize>`; empty results are not special-cased (`adv_indexing.rs:498-560`). | Resolves through `resolve_host_index_buffer_into` (reads through index storage and layout), moves resolved entries into device storage via `outof_cpu_vec`, and returns early for empty output (`array_indexing.rs:140-160`; `adv_indexing.rs:537`). | Not used by the anchors. For the CPU `Vec` devices and non-empty inputs, both paths resolve the same values in RowMajor order; HEAD additionally supports non-`Vec` raw backends. |
| `put_along_axis` | No exact value-shape assertion; no empty-index early return; reads `indices.raw()[off]` (`adv_indexing.rs:1089-1150`, `:1240`). | Adds `lvalues.shape() == lidx.shape()` (`:1212-1217`), an empty-index early return (`:1219`), storage-based index resolution, and device-generic bounds (`:1142-...`). | Not used by the anchors. |
| `mask_assign` | Delegates to `array_index_assign` (`adv_indexing.rs:1412-1435`). | Same routing, so inherits HEAD's strict value-shape check; otherwise unchanged (`:1635-1665`). | Not used by the anchors. |
| `mask_select` 0-d mask | Implementation body supports a 0-d mask by inspection (the `check_mask_axes` loop runs zero times; `nonzero_count`/mask kernel iterate the 0-d layout), but docs do not mention it. Not executed here. | Docs state the 0-d mask behavior explicitly (`adv_indexing.rs:840`); implementation body is unchanged (`:770-820`). | Not used by the anchors. |
| Placement docs | 0.10.4 rustdoc says the shape differs "exactly when the advanced indexers are apart" (`array_indexing.rs:576-588`). | HEAD notes that the shape can still coincide when the moved block and the axes it moves past have equal extents, though logical positions can differ (`:630-640`). Code is the same walk (`:505-509`). | Anchor 5 uses extents 2 and 3, so the shapes differ visibly (`[2, 3]` vs `[3, 2]`) and the docs' caveat does not apply. |
| Error-message helper | `resolve_one` hardcodes `Array index out of range` (`array_indexing.rs:106-112`). | Refactor to `resolve_one_what(..., what)`; `array_index` passes `"Array"`, so the message text is unchanged (`:105-112`, `:246-...`, `:280-...`). | No message is asserted by the anchors. |
| Module docs and overload tables | `# Overloads Table` sections; older wording. | Reorganized into `# Call forms` and updated Row/Column Major notices (`array_indexing.rs:645-656`, `adv_indexing.rs` module docs). No behavioral change. | None. |
| Device bounds in `adv_indexing.rs` | Requires `DeviceAPI<usize, Raw = Vec<usize>>` and `DeviceAPI<isize, Raw = Vec<isize>>` in helper signatures. | Requires `DeviceAPI<usize>` + `DeviceAPI<isize>` + `DeviceToCpuAPI<isize>` + `DeviceCreationAnyAPI<usize>`; used by `resolve_host_index_buffer_into` and `outof_cpu_vec`. | No CPU behavior change for the anchors. |

Additional unchanged facts checked: `array_indexer.rs` conversion surface and `nonzero.rs` production code have zero non-comment differences; `format` module production code has zero non-comment differences, so the printed layout format is the same; `array_index` ownership and placement code paths are the same except for helpers and the scatter strictness above; `mask_select` body is the same.

## 4. Uncertainties and notes

1. **HEAD not executed.** The 0.10.4 book build was executed and verified. HEAD behavior is source-derived. `to_shape`, `to_vec` and `DeviceCpu`/`DeviceFaer` usage in the anchors was checked against HEAD signatures, but no HEAD compile was run because the book lockfile pins 0.10.4 and was out of scope.
2. **Pre-existing output comment mismatch in `indexing.rs`.** The pre-existing anchors `example_index_by_range_01`, `example_index_by_range_02` and `example_index_by_range_05` contain column-aligned `// output:` comments (for example `[[[ 6  7]`, `//   [10 11]]`), while the actual 0.10.4 stdout uses the current single-space Display format (`[[[ 6 7]`, `  [ 10 11]]`). `example_ellipsis_01` matches because it prints with `{:2}`. I did not touch these existing comments (out of scope and append-only). If the prose writer quotes those anchors, its text may not match a fresh run.
3. **`04-indexing.mdx` version metadata.** The page declares `rstsr_version: "0.11.0-alpha.1"` (line 5), while the listings execute against `rstsr-core 0.10.4` through `book/Cargo.lock`. All source-checked behaviors are present in both versions, but a reader who compares runner output with the declared version should know this.
4. **Empty and edge inputs not exercised.** The anchors do not test empty index arrays, zero-size masks, out-of-range indices, shape-mismatched index arrays, `Some(n)` rejection, duplicate scatter targets, broadcasted destinations or `take_along_axis` with non-contiguous/offset index tensors. `mask_select` with a 0-d mask and the integer-between-arrays placement counterexample are source-derived and untested.
5. **`order-issue.mdx` link target.** The page's line 48 points to `../order-issue` for the boolean-order discussion, but `book/docs/order-issue.mdx` currently contains no advanced-indexing or mask section (only basic indexing and broadcasting text). This is a docs-consistency gap for the prose writer, not a source contradiction.
6. **Pre-existing `indexing.rs` comments and test helper duplication.** The file already has tests with `#[should_panic]` and some anchors that intentionally print only the second of two displayed tensors (`example_index_by_num_01`). None of these were modified; the five new tests are ordinary non-panicking tests.

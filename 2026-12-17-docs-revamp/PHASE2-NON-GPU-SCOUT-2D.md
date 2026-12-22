# PHASE2-NON-GPU-SCOUT-2D

Date: 2026-12-19
Scope: Phase 2 non-GPU package, task 2D (ownership, views, shape changes,
allocation, and call forms for the ownership techniques page).
Repository: `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp` (HEAD `3fcb06a4`).
Working-tree version: `0.11.0-alpha.1` plus doc commits.
Listing execution version: `rstsr` / `rstsr-core` `0.10.4` from crates.io
(`book/Cargo.lock:999-1002` and `:1111-1114`).

Files touched (only these):
- new `book/listings/features-default/tests/ownership_techniques.rs`
  (8 tests, 8 new anchors);
- this report.

No `.mdx`, `sidebars.js`, `book/Cargo.toml`, `book/Cargo.lock`, or other listing
file was touched. `cargo fmt` was not run. No commits, pushes, fetches, rebases,
or worktrees were made.

## 0. Result summary

Test command (run from `rstsr/book/`):

```
RUST_BACKTRACE=1 RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 \
RUSTFLAGS="-l openblas -l gomp -l lapack" \
cargo test -p features-default --test ownership_techniques \
  -- --nocapture --test-threads=1
```

Observed result:

```
test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out;
finished in 0.01s
```

- All 8 anchors satisfy the hard rule: every assertion appears before the first
  `println!` of that anchor. A scripted check over the anchors found zero
  assertions after the first print.
- A scripted check compared the exact stdout of each test binary invocation
  against the `// output:` comments in the anchor; all 8 matched.
- The listing contains no non-ASCII characters, no em/en dashes, and no local
  or trajectory paths.
- Every API and behavior used was source-checked in the working tree (HEAD) and
  in the executable 0.10.4 source; the only behavioral divergence relevant to
  this page is the `to_vec` / `to_raw` / `into_vec` surface described in
  section 3.

## 1. Source evidence (working tree and 0.10.4)

Registry path abbreviation below: `reg/` =
`~/.cargo/registry/src/rsproxy.cn-e3de039b2554c837/`. Line numbers for 0.10.4
refer to `reg/rstsr-core-0.10.4/src/...`, `reg/rstsr-dtype-traits-0.10.4/src/...`,
and so on. Working-tree paths are relative to `rstsr/`.

### 1.1 Ownership types, aliases, accessors, and conversions

Type aliases (`rstsr-core/src/tensorbase.rs`, identical lines in 0.10.4 unless
noted):

- `:43` `Tensor` = `TensorBase<Storage<DataOwned<Raw>, T, B>, D>`.
- `:53` `TensorView<'a, ...>` = `TensorBase<Storage<DataRef<'a, Raw>, T, B>, D>`.
- `:62` `TensorViewMut<'a, ...>` = `TensorBase<Storage<DataMut<'a, Raw>, T, B>, D>`.
- `:73` `TensorCow<'a, ...>` = `TensorBase<Storage<DataCow<'a, Raw>, T, B>, D>`.
- `:82` `TensorArc`; `:86` `TensorReference`; `:98` `TensorAny`;
  `:99-100` `TensorRef` / `TensorMut` aliases.
- `TensorCow` methods `is_owned` / `is_ref` at `tensorbase.rs:266` / `:271`
  (0.10.4 `:243` / `:247`); they delegate to the `DataCow` state.

Accessors used by the listing (`rstsr-core/src/tensorbase.rs`):

- `shape` `:138`, `stride` `:144`, `offset` `:150`, `raw` `:247`
  (0.10.4 `:134`, `:139`, `:144`, `:226`).

Ownership conversions (`rstsr-core/src/tensor/ownership_conversion.rs`):

- `view` `:60` (0.10.4 `:56`); `view_mut` `:108` (`:102`); `into_cow` `:152`
  (`:145`); `to_owned` `:375` (`:351`); `into_owned_keep_layout` `:178` (`:167`).
- `into_owned` `:285-293` (`:264-272`): if the layout covers the storage
  (`idx_min == 0`, `idx_max == storage.len()`, `idx_max == layout.size()`), it
  moves/clones via `into_owned_keep_layout`; otherwise it gathers with
  `asarray((&self, TensorIterOrder::K))`. The logic is line-for-line identical
  in HEAD and 0.10.4.
- `to_owned` `:375-377` (`:351-353`) is `self.view().into_owned()`: it copies the
  whole buffer for a full-layout view and gathers otherwise. This is the source
  of the extra copy in the wasteful examples.
- `DataRef::into_owned` / `DataCow::into_owned` (`rstsr-core/src/storage/data.rs`):
  HEAD `:371-388` and `:437-446` (0.10.4 `:369-386` and `:435-444`). `DataCow`
  moves `Owned` and clones `Ref`; `DataRef` always clones.
- `as_ptr` HEAD `:869-873` (`:668-672` in 0.10.4): the tensor pointer includes
  `layout().offset()`. HEAD switched from `raw().as_ptr().add(offset)` to
  `storage().as_ptr().wrapping_add(offset)`; the result is the same for the
  non-empty CPU tensors in the listing.
- `to_scalar_f` HEAD `:768-782` (`:602-614`): asserts size one and reads
  `storage().get_index(layout.offset())`; it is safe on 0-d views at a nonzero
  offset. The listing uses `to_scalar()` on sliced views.

Traits and impls (`ownership_conversion.rs`):

- `TensorViewAPI` `:899` (`:689`), impls for `TensorAny` `:911` (`:701`),
  `&TensorAny` `:931` (`:721`), `&mut TensorAny` `:946` (`:736`).
- `TensorViewMutAPI` `:965` (`:751`), impls for `TensorAny` `:978` (`:764`),
  `&mut TensorAny` `:999` (`:785`).
- `TensorIntoOwnedAPI` `:1017` (`:800`).

The impls for `&TensorAny` are what make `row_means(&a)` (a borrowed owner passed
by value) legal; the impl for `TensorAny` is what makes `row_means(view)` and
`row_means(a.view())` legal.

No `reborrow` method exists in either version. `TensorView` is not `Clone` or
`Copy`; to keep reading after a helper consumes a view, the listing either calls
`a.view()` again (rebuilds the view from the owner) or passes `&a` (the
reference itself implements `TensorViewAPI`).

### 1.2 Layout-only views: transpose, swapaxes, basic indexing

- `rstsr-core/src/tensor/manipulation/transpose.rs`:
  - `transpose` returns `TensorView<'_, T, B, D>` at HEAD `:146-154`
    (0.10.4 `:194-202`); `swapaxes` returns `TensorView` at HEAD `:542-550`
    (0.10.4 `:635-643`).
  - `into_transpose` keeps the storage and changes only the layout: HEAD
    `:172-178` (0.10.4 `:220-226`), implemented via `into_transpose_f` at HEAD
    `:11` (0.10.4 `:8`). Used in `own_shape_change_01` and
    `own_no_redundant_to_owned_01` to create a copy-forcing layout.
- `rstsr-core/src/tensor/indexing.rs`:
  - `into_slice_f` `:18` (`:18`) returns the same storage with a new layout;
    `slice` `:58` (`:58`) and `i` `:129` (`:117`) return `TensorView`.
  - `a.i((0..2,))` is a 1-tuple indexing the first axis; fewer indexers than axes
    take trailing axes in full (`rstsr-core/src/docs/basic_indexing.md:42-46`,
    and the 1-tuple example at `:89`; 0.10.4 `:59` / `:94`).
- Empirical anchors assert `as_ptr` / `raw().as_ptr()` equality for the
  leading-axis slice and the transposes, and `raw().as_ptr()` plus
  `offset()`/`as_ptr() == base + 2` for the trailing slice. All pass against
  0.10.4; the same layout arithmetic is unchanged at HEAD.

### 1.3 Shape changes and the copy decision

All line numbers below are `rstsr-core/src/tensor/manipulation/reshape.rs`;
0.10.4 line numbers follow in parentheses.

- `ReshapeArgs` at `:10` (`:7`); `reshapeable_without_copy` at `:74` (`:71`).
- `change_shape_with_args_f` at `:116` (`:113`):
  - compatible layout: returns a view-backed `TensorCow` via
    `TensorBase::new_unchecked(storage, layout).into_cow()` at `:139` (`:136`);
  - incompatible layout: allocates a fresh storage and gathers by
    `assign_arbitary` (`:152-173`; 0.10.4 `:149-170`), returning an owned Cow.
- `into_shape_with_args_f` at `:197` (`:194`) delegates to
  `change_shape_with_args_f(tensor, shape, args).map(|v| v.into_owned())` at
  `:213` (`:210`), so it always returns an owned `Tensor`.
- `reshape_with_args_f` at `:243` (`:240`) calls
  `change_shape_with_args_f(tensor.view(), shape, args)` at `:253` (`:250`), so
  `reshape` borrows and returns a `TensorCow` that may be a view (compatible) or
  owned (copy-forcing).
- Associated methods: `change_shape` `:1327` (`:1285`), `into_shape` `:1345`
  (`:1303`), `reshape` `:1383` (`:1341`), `to_shape` `:1366` (`:1324`, an alias
  of `reshape`), `to_shape_f` `:1356` (`:1314`).
- Free functions: `change_shape` `:714` (`:694`), `into_shape` `:907` (`:857`),
  `reshape` `:1289` (`:1247`).
- `to_shape` also exists as a function-name alias (`to_shape_with_args` at
  `:552`; 0.10.4 `:581`). The listing uses `reshape` only; prose may mention
  `to_shape` as the alias, but the anchor does not use it.

The listing demonstrates: `into_shape` on a C-contiguous owned tensor moves the
buffer; `reshape` on a transposed owned tensor returns an owned Cow copy
(pointer differs, `is_owned()` true); `change_shape` on a C-contiguous owned
tensor returns an owned Cow and `into_owned` moves it without a copy.

### 1.4 Allocation: stack, concat, and arithmetic

- `rstsr-core/src/tensor/creation_from_tensor.rs`:
  - `ConcatAPI<()> for (Vec<TensorAny<...>>, isize)` at HEAD `:765`
    (0.10.4 `:825`); implementation allocates `device.uninit_impl(idx_max)` at
    `:825` (`:885`) and returns `Tensor::new_f(storage, layout_c)` at `:841`
    (`:901`). Result type is `Tensor<T, B, IxD>`.
  - `StackAPI<()> for (Vec<TensorAny<...>>, isize)` at HEAD `:1323`
    (0.10.4 `:1427`); `stack_f` expands each input and delegates to
    `ConcatAPI::concat_f` at `:1361-1362` (`:1465-1466`). Stack therefore also
    allocates a fresh result buffer.
  - The duplicate-item overload lists below each impl cover arrays and vectors
    of owned tensors and references, plus `isize`/`usize`/`i32` axes. That is
    why `rt::stack([&a, &b])` and `rt::concat(([&m, &n], 1))` resolve.
- `rstsr-core/src/tensor/operators/op_binary_arithmetic.rs`:
  - Reference + reference (`&TensorAny + &TensorAny`) at HEAD `:1563`
    (0.10.4 `:281`) computes into a newly allocated `Tensor`.
  - Owned `Tensor` + `&TensorAny` at HEAD `:1655` (0.10.4 `:373`); when the
    output layout equals the owned left operand, it reuses `a`'s buffer
    (`// reuse a as c` at HEAD `:1692`, 0.10.4 `:410`).
  - `&TensorAny` + owned `Tensor` at HEAD `:1705` (0.10.4 `:423`); reuses `b`'s
    buffer (`// reuse b as c` at HEAD `:1744`, 0.10.4 `:462`).
  - Owned + owned at HEAD `:1806` (0.10.4 `:524`); tries to reuse the first
    compatible operand and otherwise allocates.
  - Inherent method block: HEAD `:1470-1493` (0.10.4 `:195-209`), with
    `pub fn op<TrB>(&self, b: TrB)` at HEAD `:1487` (0.10.4 `:205`). The
    associated method is the borrowing counterpart of `rt::<op>`; see the
    receiver caveat in section 4.
- `rstsr-core/src/tensor/operators/op_binary_assign.rs`:
  - The duplicate-item macro at HEAD `:1363-1382` (0.10.4 `:120-138`) generates
    `impl AddAssign<TRB> for TensorAny<...>` (and the other assign operators);
    the scalar/ref RHS paths for `&mut TensorAny` are at HEAD `:1408`, `:1438`,
    `:1459` (0.10.4 `:161`, `:191`, `:212`). This is what makes
    `view_mut += 1` in `own_kinds_01` and `view += 1` in the `bump_inplace`
    helper of `own_signature_01` work in place on `TensorMut`.
- Creation helpers used: `rt::arange` tuple impls at
  `rstsr-core/src/tensor/creation.rs:207` `(T, T, T)`, `:220` `(T, T)`, `:233`
  `T` at HEAD (0.10.4 `:226`, `:239`, `:252`); `rt::full` at HEAD `:1111`
  (0.10.4 `:1161`); `full`/`arange` overloads and `rt::stack`/`rt::concat`
  signatures are unchanged at HEAD.

### 1.5 Signature conventions and call forms

- `rstsr-agents/rules/code-concepts.md:70-83`: free functions reading tensors
  take them by value through `TensorViewAPI` (views/references implement it);
  tuple-style API traits implement `TensorView`; naming reflects consumption.
  `:96-107`: argument groups travel as one tuple parameter, and `()`/`None`
  overloads must be supported when valid. `:115`: read-only tensor arguments in
  free functions are passed by value, not `&TensorView`.
- `rstsr-core/src/docs/api_specification.md:6-7` ("assoc"/"assoc/fn" meanings),
  `:15-31` (pass-by-value/reference, `TensorCow` output variants, argument
  groups), `:318` and `:336` (warning that trait/operator forms like
  `tensor.rem(&other)` are not recommended as associated-method calls).
- `rstsr-core/src/docs/basic_indexing.md:42-46` (fewer indexers than axes; a
  single indexer is the same as a 1-tuple) and `:89`.
- `mean_axes` in `rstsr-core/src/tensor/reduction.rs` is generated by the
  reduction macro: the axes function is at `:587-596` (0.10.4 `:600-609`), with
  `mean_axes` registered at `:794` (0.10.4 `:745`). It accepts
  `impl TensorViewAPI<Type = T, Backend = B, Dim = D>` by value and returns
  `Tensor<B::TOut, B, IxD>`; for `f64` / `DeviceCpu`, `B::TOut = f64`.
- The listing's `row_means` helper mirrors that signature
  (`impl TensorViewAPI<Type = f64, Backend = DeviceCpu, Dim = IxD>`);
  `bump_inplace` mirrors `TensorViewMutAPI`; `into_rows` takes owned
  `Tensor<i32>` for ownership transfer. These helper definitions are placed
  inside the `own_signature_01` anchor so the rendered snippet is
  self-contained (see section 4).

### 1.6 `allclose` and `None` default tolerances

- `rstsr-core/src/tensor/reduction.rs`: `allclose` at HEAD `:2802-2814`
  (0.10.4 `:2644-2656`); default-tolerance documentation at HEAD `:2662-2665`
  (0.10.4 `:2541-2544`): for `f64`, `rtol = 1.0e-5`, `atol = 1.0e-8`,
  `equal_nan = false`.
- `rstsr-dtype-traits/src/isclose.rs`: `IsCloseArgs` `:21`, default
  `rtol`/`atol` at `:33` / `:45`, `impl Default for IsCloseArgs<f64>` at `:57`,
  `impl From<Option<f64>> for IsCloseArgs<f64>` at `:146`; and the same lines in
  `reg/rstsr-dtype-traits-0.10.4/src/isclose.rs`.
- In `own_call_forms_01`, `rt::allclose(&x, &approx, None)` uses the default
  tolerances. The perturbation is `1.0e-9`, which is below the absolute
  tolerance `1.0e-8` (and far below the relative tolerance for values 0..5), so
  the call is true. The listing calls `allclose` with `f64` operands so `None`
  infers `TE = f64` and selects those defaults.
- `mapv` (element-wise map into a new owned tensor) is at
  `rstsr-core/src/tensor/map_elementwise.rs:415` (0.10.4 `:404`);
  `own_call_forms_01` uses it to build the perturbed tensor.

### 1.7 Existing book material and overlap

`book/listings/features-default/tests/structure_and_ownership.rs` already has
anchors for the basics: `tensor_ownership` (`:5-28`, move vs view vs copy),
`to_vec` (`:33-53`), `as_ptr_additional` (`:55-73`, pointer offset), and
`to_scalar` (`:78-96`). The new page can build on these; in particular, the new
`own_view_only_01` extends the pointer-offset lesson to transpose/swapaxes and
1-tuple indexing, and `own_no_redundant_to_owned_01` extends the move-vs-copy
lesson to `Cow` and `to_owned` choices. The new file does not modify
`structure_and_ownership.rs`; that file is concurrently receiving the
`device_conv_*` anchors from another worker.

## 2. Final anchor list and exact printed output

All outputs below are the exact stdout produced by the compiled test binary
(`--nocapture --test-threads=1`), excluding the test harness's
`test <name> ... ` prefix and `ok` line. The listing comments reproduce these
lines after `// output:`. Each anchor is in
`book/listings/features-default/tests/ownership_techniques.rs`.

| Anchor | Test fn | Lines | Output summary |
| --- | --- | --- | --- |
| `own_view_only_01` | `example_view_only` | 5-57 | transpose/swapaxes/1-tuple/trailing-slice layouts, offset, values |
| `own_shape_change_01` | `example_shape_change` | 62-104 | into_shape reuse, reshape copy, change_shape/into_owned move |
| `own_allocating_01` | `example_allocating` | 109-151 | stack, concat, borrowed arithmetic allocate; shapes/values |
| `own_kinds_01` | `example_kinds` | 156-206 | Tensor, TensorView, TensorMut, TensorCow in one sequence |
| `own_signature_01` | `example_signature` | 211-263 | by-value view helper, mutable helper, owned helper, rebuild/borrow |
| `own_no_redundant_to_owned_01` | `example_no_redundant_to_owned` | 268-320 | good Cow chain, wasteful clone chain, required copy, owned Cow move |
| `own_call_forms_01` | `example_call_forms` | 325-366 | borrowed/consuming operators, method vs rt::, tuple arg, None tolerance |
| `own_wasteful_01` | `example_wasteful` | 371-422 | wasteful pointer ladder and final allclose against the good chain |

### `own_view_only_01`

Layout-only operations: `a.transpose([1, 0])` and `a.swapaxes(0, 1)` return
`TensorView`s sharing the data pointer; `a.i((0..2,))` is a 1-tuple leading
slice and keeps the pointer; `a.i((.., 2..4))` keeps the raw base pointer but
moves the tensor pointer/offset by 2. All shapes, strides, offset, and selected
values are asserted before printing.

```
transpose: shape [4, 3], stride [1, 4]
swapaxes: stride [1, 4]
rows: shape [2, 4], stride [4, 1]
block: offset 2, stride [4, 1]
[[ 0 4 8]
 [ 1 5 9]
 [ 2 6 10]
 [ 3 7 11]]
[[ 2 3]
 [ 6 7]
 [ 10 11]]
```

### `own_shape_change_01`

`into_shape` on a 1-D owned tensor keeps its buffer; `into_transpose([1, 0])`
gives a non-C layout `[4, 3]`/`[1, 4]`, and `reshape([2, 6])` then returns an
owned Cow copy (pointer differs, `is_owned()`); `change_shape([3, 4])` on an
owned C tensor returns an owned Cow whose buffer is moved by `into_owned`.

```
into_shape reuses buffer: true
transpose: shape [4, 3], stride [1, 4]
reshape copies: true
[[ 0 4 8 1 5 9]
 [ 2 6 10 3 7 11]]
change_shape -> into_owned keeps buffer: true
```

### `own_allocating_01`

`rt::stack([&a, &b])` and `rt::concat(([&m, &n], 1))` allocate fresh buffers;
`&a + &b` allocates a third. Inputs are only read and remain usable (the same
`a`/`b` are used for the arithmetic after the stack). The result types are
annotated `Tensor<i32>` and the pointers are checked against both inputs.

```
stack: shape [2, 4], stride [4, 1]
[[ 0 1 2 3]
 [ 9 9 9 9]]
concat: shape [2, 5], stride [5, 1]
[[ 0 1 2 9 9]
 [ 3 4 5 9 9]]
sum: [9, 10, 11, 12]
```

### `own_kinds_01`

One concrete example per ownership kind, with explicit type annotations:

- `Tensor<i32>`: owned buffer, `into_shape` moves it (same pointer).
- `TensorView<'_, i32>`: `owned.view()` shares the buffer; `to_owned` allocates.
- `TensorMut<'_, i32>`: `view_mut()` writes in place (`+= 1`) through the
  owner's buffer; the owner sees `[1, 2, 3, 4]`.
- `TensorCow<'_, i32>`: compatible `reshape([3, 2])` is a ref Cow; the
  copy-forcing `reshape([2, 3])` of a transposed tensor is an owned Cow.

```
view shares buffer: true
to_owned copies: true
in-place result: [1, 2, 3, 4]
cow from compatible shape is_ref: true
cow from incompatible shape is_owned: true
[[ 0 3 1]
 [ 4 2 5]]
```

### `own_signature_01`

Three helper shapes inside the anchor:

- `row_means(a: impl TensorViewAPI<Type = f64, Backend = DeviceCpu, Dim = IxD>)`
  takes a view-like value by value. The anchor calls it with a consumed
  `a.view()`, a rebuilt `a.view()`, and `&a`; all agree.
- `bump_inplace(mut a: impl TensorViewMutAPI<Type = i32, Backend = DeviceCpu, Dim = IxD>)`
  takes a mutable view by value and writes through it (`view += 1`).
- `into_rows(a: Tensor<i32>) -> Tensor<i32>` is the ownership-transfer case; the
  caller gives up the owned tensor and the buffer is reused (`into_shape`).

```
row means: [1.0, 4.0]
rebuilt/borrowed equal: true
in-place result: [1, 2, 3, 4]
owned rows shape [2, 3], buffer reused: true
```

### `own_no_redundant_to_owned_01`

- Good: `sum = &a + &b` is already owned; `sum.reshape([2, 6])` yields a
  view-backed `TensorCow` without copying; keep it as a Cow.
- Wasteful: `sum.to_owned()` copies the owned sum, then
  `cloned.reshape([2, 6]).into_owned()` copies the Cow view.
- Required: `sum.reshape([2, 6]).into_owned()` is one copy when the result must
  outlive `sum`.
- Owned Cow: a copy-forcing `transposed.reshape([2, 3])` is already owned;
  `into_owned` moves it, while calling `to_owned` on another such Cow copies it
  again.

```
good keeps sum buffer: true
wasteful allocates: true true
good == wasteful: true
required owned copy: true
owned cow moved without copy: true
to_owned on owned cow copies: true
```

### `own_call_forms_01`

- `&a + &b` allocates a new tensor; `a + &b` consumes the owned `a` and reuses
  its buffer.
- `x.reshape([3, 2])` and `rt::reshape(&x, [3, 2])` are the associated-method
  and free-function forms of the same operation; both return a view-backed
  `TensorCow` and compare equal by `allclose`.
- `rt::arange((0, 6, 2))` is the argument-group tuple form.
- `rt::allclose(&x, &approx, None)` uses the default `f64` tolerances.

```
borrowed allocates: true
consumed reuses buffer: true
method == function: true
arange tuple: [0, 2, 4]
None tolerances close: true
```

### `own_wasteful_01`

The good chain borrows the inputs, computes the sum once, and moves it through
`into_shape` (the result keeps the sum buffer). The wasteful chain clones both
inputs, computes a fresh sum, clones the sum with `to_owned`, reshapes it (the
reshape moves the duplicate), and clones again with `to_owned` to produce the
final tensor. Pointer identity at every step and the final values are asserted.

```
good: shape [2, 6], stride [6, 1]
good reuses sum buffer: true
wasteful copies inputs: true true
wasteful copies sum and result: true true
values match: true
```

## 3. HEAD-vs-0.10.4 differences

1. **`to_vec` / `to_raw` / `into_vec` surface (most important).**
   - 0.10.4 (`reg/rstsr-core-0.10.4/src/tensor/ownership_conversion.rs`):
     `to_raw_f` `:447`; `to_vec(&self) -> <B as DeviceRawAPI<T>>::Raw` `:499`
     (the old name for the raw-buffer getter); `into_raw_f` `:510`; `into_raw`
     `:523`; `into_vec_f` `:534`; `into_vec` `:586`. There is no `to_raw` and no
     `TensorView::into_vec`.
   - HEAD: `to_raw_f` `:474`; `to_raw(&self) -> Raw` `:527`;
     `into_raw_f` `:541`; `into_raw` `:566`; `to_vec(&self) -> Vec<T>` `:629`
     (host `Vec<T>` via `DeviceToCpuAPI`); `to_vec_f` `:636`; `into_vec_f` on
     owned `Tensor` `:651`; `into_vec` on owned `Tensor` `:721`;
     `TensorView::into_vec_f` `:735`; `TensorView::into_vec` `:745`.
   - Consequence: the listing calls `to_vec()` only on 1-D CPU tensors. On CPU
     the raw buffer and the host vector are both `Vec<T>`, so the printed values
     are identical in 0.10.4 and HEAD. On a device-memory backend, 0.10.4's
     `to_vec` would return the raw type while HEAD's would gather to a host
     `Vec<T>`. The prose should avoid saying 0.10.4's `to_vec` is a host gather,
     and should mention `to_raw` if it describes the current API.
2. **Guard messages renamed.** 0.10.4 `to_vec`/`into_vec` guard messages say
   "to_vec currently only support 1-D tensor"; HEAD uses "to_raw" / "to_vec" /
   "into_vec" wording. No listing triggers these errors.
3. **`as_ptr` implementation and bounds.** HEAD `:869-873` uses
   `self.storage().as_ptr().wrapping_add(offset)` with a general `B: DeviceAPI<T>`;
   0.10.4 `:668-672` uses `self.raw().as_ptr().add(offset)` with
   `B: DeviceAPI<T, Raw = Vec<T>>`. Results match on the non-empty CPU tensors
   used here; HEAD supports non-CPU devices and empty storages more broadly.
4. **No semantic code changes in the reshape/transpose/creation paths.**
   Non-doc diffs between 0.10.4 and HEAD are empty for
   `tensor/manipulation/reshape.rs`, `tensor/manipulation/transpose.rs`,
   `tensor/creation_from_tensor.rs`, `tensor/creation.rs`, and `tensorbase.rs`
   (only blank-line/doc changes). `indexing.rs` adds `get_index_f`/`get_index`
   in HEAD; `op_binary_assign.rs` and `reduction.rs` gained extensive doc-macro
   text (and an optional correction parameter in var/std reductions), but the
   `stack`, `concat`, `reshape`, `transpose`, `swapaxes`, `i`, `+=`, and
   `mean_axes` paths used by the listing are the same algorithms. Formatting
   code (`format/format_tensor.rs`, `format/mod.rs`) has no non-doc diff, so the
   printed tensor layouts agree.
5. **`into_owned` / `to_owned` and `TensorCow`.** The implementations are
   identical in both versions; HEAD expands the docs to describe "the layout
   covers the whole storage" rather than the older "compact" wording. `is_owned`
   / `is_ref` on `TensorCow` are identical.
6. **`op_binary_arithmetic.rs`.** HEAD's file is much larger because per-op
   docs are generated by `#[doc = ...]`; the impl set and reuse branches are the
   same, with new line numbers (for example, `&a + &b` at 1563 vs 281, reuse of
   owned left at 1692 vs 410). The probe in section 4 confirms the inherent
   method and the operator forms at 0.10.4; the HEAD impls at the lines above
   show the same consuming behavior.
7. **`reborrow` still does not exist.** Neither version has a `reborrow` API;
   `&TensorAny` implementing `TensorViewAPI` and `a.view()` are the available
   mechanisms. HEAD's `view_mut` / `into_cow` docs additionally mention COW
   detachment for `TensorArc`; that is not exercised by this CPU-only listing.
8. **Documentation-only additions.** HEAD's `ownership_conversion.rs` adds
   detailed variants/device notes and the `into_raw` docs; `api_specification`
   and `basic_indexing` docs are expanded. The anchors rely on no behavior new
   in HEAD beyond the `to_vec` / `to_raw` compatibility note.

## 4. Uncertainties and caveats

1. **Helper placement in `own_signature_01`.** The three helper functions are
   nested inside the anchor, not at file top level. This is intentional: the
   anchor extractor takes only lines between the markers, so top-level helpers
   would be invisible in the rendered snippet. If the prose writer prefers
   top-level helpers, the anchor must be changed to include them or the page must
   show them separately; flag this before restructuring.
2. **Receiver method `.add` caveat.** While probing call forms I found that on
   an owned `x`, `x.add(&y)` resolves to `std::ops::Add::add` (by-value
   `self`), moving `x`; a following use of `x` then fails. The inherent
   borrowing method is at `op_binary_arithmetic.rs:1487` (HEAD) / `:205`
   (0.10.4), while the consuming `Tensor + &Tensor` impl is at `:1655` / `:373`.
   Writing `(&x).add(&y)` calls the inherent method; it compiled and matched
   `rt::add(&x, &y)` in a temporary probe, which was then reverted (source shows
   the `&Self` impl allocates a new result). The listing avoids
   this ambiguity by using `x.reshape` versus `rt::reshape` for the
   associated-method example. If prose says "`x.add(&y)` is the same as
   `rt::add(&x, &y)`", qualify it: on an owned `x`, `x.add(&y)` is the
   consuming `Add` operator form, and `(&x).add(&y)` is the borrowing method.
3. **Interpretation of "one-tuple argument form".** Two related forms appear:
   - a 1-tuple indexer, `a.i((0..2,))` in `own_view_only_01` (one indexer for
     the first axis; documented at `basic_indexing.md:42-46,89`), and
   - an argument-group tuple, `rt::arange((0, 6, 2))` in `own_call_forms_01`
     and `rt::concat(([&m, &n], 1))` in `own_allocating_01` (documented at
     `api_specification.md:28` and `code-concepts.md:96-107`).
   Both are covered; prose should pick the wording that matches the intended
   lesson and avoid implying that `rt::arange((0, 6, 2))` is itself a 1-tuple
   indexer.
4. **`to_vec` compatibility if the book later bumps.** The listing is compiled
   against 0.10.4, where `to_vec` returns `Raw` (a `Vec` on CPU). If the book
   later bumps the execution version to 0.11, the same calls still return
   `Vec<T>` on CPU and the printed output stays the same, but the prose should
   be updated for the `to_vec` / `to_raw` split. `to_vec` is the only API in the
   listing whose documented route changed between versions.
5. **`to_owned` and `into_owned` on Cow.** `TensorCow::to_owned` is a borrowing
   copy (`view().into_owned()`); `into_owned` moves an owned Cow and gathers/
   clones a view-backed Cow. `own_no_redundant_to_owned_01` shows both an owned
   Cow moved by `into_owned` and an owned Cow copied by `to_owned`. The names
   are easy to conflate; the printed booleans and pointer assertions are the
   evidence for the prose.
6. **`allclose(None)` dtype inference.** `None` is converted to
   `IsCloseArgs<f64>` by the `From<Option<f64>>` impl. The operands are `f64`
   tensors; if the prose reuses this example with another dtype, `None` may
   need a typed argument or a tuple tolerance to pin `TE`. Also note that the
   perturbation in the anchor is `1.0e-9` (below `atol`), not a demonstration of
   the relative tolerance boundary.
7. **`rt::stack` vs. `rt::concat` argument forms.** `stack([&a, &b])` takes the
   array as its single argument (default axis 0); `concat(([&m, &n], 1))` takes
   the tuple group (sequence, axis). Both are source-supported overloads; the
   prose should not imply that `concat` accepts a bare array without an axis
   unless that specific overload is cited.
8. **Existing anchors overlap.** As noted in 1.7, `structure_and_ownership.rs`
   already teaches move/view/copy, pointer offsets, and `to_scalar`. The new
   anchors extend these ideas; the writer may cross-reference or consolidate.
   The sibling 2BC worker owns `structure_and_ownership.rs`; this file is
   independent and does not modify it.
9. **No GPU or performance claims.** The listing is CPU-only, uses no timing or
   device memory, and makes no claim about CUDA/HIP. `TensorCow` COW notes for
   `TensorArc` are not exercised.
10. **No `.mdx` page was created.** The writer should embed anchors via the
    standard `file=... anchor=...` mechanism. Anchor names and line ranges are
    listed in section 2.

## 5. Reproduction and verification

Full test command used (from `/home/a/rstsr_pack/rstsr/book`):

```
RUST_BACKTRACE=1 RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 \
RUSTFLAGS="-l openblas -l gomp -l lapack" \
cargo test -p features-default --test ownership_techniques \
  -- --nocapture --test-threads=1
```

Observed:

```
running 8 tests
...
test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out;
finished in 0.01s
```

To verify the comments without the harness prefix, the compiled test binary can
be run per test:

```
target/debug/build/features-default/<hash>/out/ownership_techniques-<hash> \
  example_view_only --exact --nocapture --test-threads=1
```

The scripted verification used in this session:
- parsed each anchor's `// output:` comment block and compared it with the
  binary's exact stdout for the corresponding test;
- checked that no `assert` occurs after the first `println!` inside any anchor;
- scanned the listing for non-ASCII characters, em/en dashes, and local paths.

All checks passed. The other modified/untracked files in `git status` belong to
other workers; they were not touched.

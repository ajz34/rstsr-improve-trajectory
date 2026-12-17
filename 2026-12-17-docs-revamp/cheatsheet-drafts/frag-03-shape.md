# Fragment 03: Shape, layout, and broadcasting (group 3, 42 rows)

Draft fragment for the NumPy/SciPy cheatsheet revamp. Columns follow the outline: `NumPy/SciPy | RSTSR | Status | Ref`.
`Ref` is internal only and must be stripped before publication. Status is optional and stays blank when no caveat is needed.
Spot checks were read against `rstsr` at `7e88c4fc`; no RSTSR build or test was run.

## 3.1 Reshape and flatten (9)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a.reshape(3, 4)` | `a.reshape((3, 4))` | different: default order is the device default order, not `C` | core 3.2 / BC-10; src: `reshape.rs` |
| `a.reshape(-1)`, `np.ravel(a)` | `a.reshape(-1)` | different: returns `TensorCow`, a view when the layout is compatible, else a copy | core 3.2 / BC-10; src: `reshape.rs` |
| `a.flatten()` | `a.into_shape([-1])`<br/>`a.to_owned().into_shape([-1])` | different: no `flatten` name; `reshape(-1)` may view, `to_owned()` copies first | core 3.2 / BC-10; src: `reshape.rs`, `ownership_conversion.rs` |
| `np.reshape(a, shape, order="F")` | `a.reshape_with_args([3, 4], ColMajor)`<br/>`a.to_layout([3, 4].f())` | different: no `order=`; `reshape_with_args` reads and writes in `ColMajor`, `to_layout` keeps the logical order and only changes storage | core 3.2 / BC-10; src: `reshape.rs`, `to_layout.rs`; numpy check |
| `np.reshape(a, shape, copy=False)` | `a.to_compatible_shape([3, 4], RowMajor)`<br/>`rt::to_compatible_shape(&a, [3, 4], None)` | different: always a view, panics when the layout is incompatible; `order` argument is required | core 3.2 / BC-10; src: `into_compatible_shape.rs` |
| reshape with keyword-like options | `a.reshape_with_args([3, 4], (ColMajor, false))`<br/>`rt::reshape_with_args(&a, [3, 4], true)` | different: `(order, copy)` argument group; `copy = false` panics when a copy is needed | core 3.2; src: `reshape.rs` |
| ownership prefixes | `a.to_shape(shape)`, `a.change_shape(shape)`, `a.into_shape(shape)` | RSTSR extra: `to_shape` borrows (`TensorCow`), `change_shape` consumes (`TensorCow`), `into_shape` consumes (owned `Tensor`) | core 3.2 / BC-10; src: `reshape.rs` |
| view-reshape predicate | `a.reshapeable_without_copy([3, 4], None)` | RSTSR extra: returns `Result<Option<Layout>>` (`None` means a copy is needed), not a bool | core 3.2; src: `reshape.rs` |
| `np.ravel(a, order="A")`, `order="K"` | (none) | not available: only `RowMajor` / `ColMajor` | core 3.2 |

Device note: omit.

Links: rustdoc for `rt::reshape`, `rt::reshape_with_args`, `rt::to_layout`, `rt::to_compatible_shape`, `rt::reshapeable_without_copy`; order semantics in API docs.

## 3.2 Axis moves (8)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a.T` | `a.t()`, `a.reverse_axes()` | different: view reversing all axes | core 3.2 / BC-12; src: `transpose.rs` |
| `np.transpose(a, axes)` | `a.transpose([1, 0, 2])`, `rt::transpose(&a, [1, 0, 2])` | different: view; `None` reverses all axes | core 3.2 / BC-12; src: `transpose.rs` |
| `np.permute_dims(a, axes)` | `a.permute_dims(axes)`, `rt::permute_dims(&a, axes)` | different: alias of `transpose` | core 3.2 / BC-12; src: `transpose.rs` |
| `np.swapaxes(a, 1, 2)` | `a.swapaxes(1, 2)`, `rt::swapaxes(&a, 1, 2)` | | core 3.2 / BC-12; src: `transpose.rs` |
| `np.moveaxis(a, 0, 2)` | `a.moveaxis(0, 2)`, `rt::moveaxis(&a, 0, 2)` | | core 3.2 / BC-12; src: `moveaxis.rs` |
| `np.squeeze(a, axis)` | `a.squeeze(2)`, `a.squeeze(None)` | different: the axis argument is required; `None` squeezes all size-1 axes | core 3.2 / BC-12; src: `squeeze.rs` |
| `np.expand_dims(a, 2)` | `a.expand_dims(2)`, `a.unsqueeze(2)` | different: `unsqueeze` is an alias | core 3.2 / BC-12; src: `expand_dims.rs` |
| `np.flip(a, axis)` | `a.flip(2)`, `a.flip(None)` | different: the axis argument is required; `None` flips all axes | core 3.2 / BC-12; src: `flip.rs` |

Device note: omit.

Links: rustdoc for `rt::transpose`, `rt::reverse_axes`, `rt::swapaxes`, `rt::moveaxis`, `rt::squeeze`, `rt::expand_dims`, `rt::flip`.

## 3.3 Layout and contiguity (6)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.ascontiguousarray(a)` | `rt::to_contig(&a, RowMajor)`, `a.to_contig(RowMajor)` | different: `TensorCow`, copies only when needed | core 3.2 / BC-10; src: `to_contig.rs` |
| `np.asfortranarray(a)` | `rt::to_contig(&a, ColMajor)` | different: `TensorCow`, copies only when needed | core 3.2 / BC-10; src: `to_contig.rs` |
| contiguity with consume | `rt::change_contig(a, order)`, `rt::into_contig(a, order)` | RSTSR extra: `change_` consumes and returns `TensorCow`, `into_` consumes and returns an owned `Tensor` | core 3.2; src: `to_contig.rs` |
| preferred contiguous layout | `rt::to_prefer(&a, order)` | RSTSR extra: view when the strides are already order-preferred (`c_prefer` / `f_prefer`), else copy | core 3.2; src: `to_contig.rs` |
| explicit layout | `a.to_layout([3, 4].f())` | different: `Layout` value (shape, strides, offset) instead of `order=`; logical element order is kept | core 3.2 / BC-10; src: `to_layout.rs` |
| dimension marker change | `a.to_dim::<Ix2>()`, `a.to_dyn()`, `a.into_dim::<Ix2>()`, `a.into_dyn()` | RSTSR extra: `to_` borrows (view), `into_` consumes | core 3.2; src: `into_dim.rs` |

Device note: omit.

Links: rustdoc for `rt::to_contig`, `rt::to_prefer`, `rt::to_layout`, `rt::to_dim`, `rt::to_dyn`; contiguity and preferred-layout flags in API docs.

## 3.4 Broadcasting (5)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.broadcast_to(a, shape)` | `a.to_broadcast(vec![2, 3])`, `rt::broadcast_to(&a, vec![2, 3])` | different: stride-0 view; the shape is a `Dim` value, so it has no negative entries | core 3.2 / BC-11; src: `broadcast.rs`, `dim.rs` |
| owned broadcast | `a.into_broadcast(vec![2, 3])` | RSTSR extra: consumes the tensor and keeps its storage | core 3.2; src: `broadcast.rs` |
| `np.broadcast_arrays(a, b)` | `rt::broadcast_arrays([&a, &b])`<br/>`rt::broadcast_arrays(vec![a, b])` | different: returns `Vec`; reference inputs give views, owned inputs give owned stride-0 tensors; `IxD` inputs only | core 3.2 / BC-11; src: `broadcast.rs` |
| `np.broadcast_shapes(*shapes)` | `rt::broadcast_shapes(&[vec![2, 3], vec![3]], RowMajor)` | different: explicit order, no varargs; `ColMajor` aligns from the left | core 3.2 / BC-11; src: `broadcast.rs` |
| `np.broadcast` object | (none) | not available: nearest `broadcast_shapes` + `to_broadcast` | core 3.2 |

Device note: omit.

Links: rustdoc for `rt::to_broadcast`, `rt::broadcast_arrays`, `rt::broadcast_shapes`; broadcasting rules and order semantics in API docs.

## 3.5 Joining and repeating (10)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.concatenate([a, b], axis)` | `rt::concat([&a, &b])`, `rt::concat(([&a, &b], 1))` | different: axis defaults to `0`, no `axis=None` flatten; owned result | core 3.2 / BC-13; src: `creation_from_tensor.rs` |
| `np.concatenate` (alias spelling) | `rt::concatenate(([&a, &b], 1))` | different: alias of `concat` | core 3.2; src: `creation_from_tensor.rs` |
| `np.stack([a, b], axis)` | `rt::stack([&a, &b])`, `rt::stack(([&a, &b], 1))` | different: axis defaults to `0`; owned result | core 3.2 / BC-13; src: `creation_from_tensor.rs` |
| `np.hstack([a, b])` | `rt::hstack([&a, &b])` | different: one sequence argument | core 3.2 / BC-13; src: `creation_from_tensor.rs` |
| `np.vstack([a, b])` | `rt::vstack([&a, &b])` | different: one sequence argument | core 3.2 / BC-13; src: `creation_from_tensor.rs` |
| `np.unstack(a, axis)` | `rt::unstack(&a)`, `rt::unstack((&a, 1))` | different: returns `Vec` of views sharing the input; axis defaults to `0` | core 3.2 / BC-13; src: `creation_from_tensor.rs` |
| `np.repeat(a, repeats, axis)` | `a.repeat((2, None))`, `rt::repeat(&a, ([2, 1], 0))` | different: `(repeats, axis)` tuple; `None` flattens in the device default order; owned result | core 3.2 / BC-13; src: `repeat.rs` |
| `np.tile(a, reps)` | `a.tile([2, 2])`, `rt::tile(&a, [2, 2])` | different: owned copy | core 3.2 / BC-13; src: `tile.rs` |
| `np.roll(a, shift, axis)` | `a.roll((2, None))`, `rt::roll(&a, (2, 0))` | different: `(shift, axis)` tuple; `None` flattens in the device default order; owned result | core 3.2 / BC-13; src: `roll.rs` |
| `np.atleast_1d(a)`, `atleast_2d`, `atleast_3d` | `rt::atleast_1d(&a)`, `a.atleast_2d()`, `a.into_atleast_3d()` | different: borrowing forms are views, `into_` forms consume | core 3.2; src: `creation_from_tensor.rs` |

Device note: omit.

Links: rustdoc for `rt::concat`, `rt::stack`, `rt::hstack`, `rt::vstack`, `rt::unstack`, `rt::repeat`, `rt::tile`, `rt::roll`, `rt::atleast_1d`.

## 3.6 Missing shape helpers (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.split`, `np.array_split`, `np.hsplit`, `np.vsplit`, `np.dsplit` | (none) | not available: nearest `unstack`, or `i` / `slice` + `into_shape` | core 3.2 |
| `np.pad(a, pad_width)` | (none) | not available: nearest `concat` with `zeros` / `full`, or slice assignment | core 3.2 |
| `np.rot90(a)` | (none) | not available: nearest `transpose` + `flip` composition | core 3.2 |
| `np.resize(a, shape)` | (none) | not available: nearest `tile` + slice, or `repeat` + `reshape` | core 3.2 |

Device note: not applicable.

Links: none (no RSTSR rows).

## Verify notes (focused semantic review)

1. **Source corrections against the outline.**
   - `to_compatible_shape` takes a required `order` argument (`impl Into<Option<FlagOrder>>`); the outline cell omitted it. Doc example: `a.to_compatible_shape([2, 2, 6], RowMajor)`.
   - `reshapeable_without_copy` takes a required `order: Option<TensorOrder>` argument and returns `Result<Option<Layout<IxD>>>` (`Ok(None)` means a copy is needed, `Err` means shape mismatch); the outline cell showed a one-argument predicate.
   - `reshape_with_args` / `to_shape_with_args` take `(shape, args)`; the outline cell showed only the argument group.
   - `a.to_layout([3, 4].f())` is not the general `order="F"` reshape. `to_layout` copies element-wise by logical index into the requested layout, so its values equal a default-order reshape; NumPy `reshape(order="F")` reads in F order and reorders. Checked with NumPy: `a = [[0, 1, 2], [3, 4, 5]]`, `a.reshape((3, 2), order="F")` is `[[0, 4], [3, 2], [1, 5]]`, which is what the `reshape.rs` doc example shows for `a.reshape_with_args([3, 2], (ColMajor, true))`, while a C-order reshape (same values as `to_layout([3, 2].f())`) is `[[0, 1], [2, 3], [4, 5]]`. The two agree only for F-contiguous input. The outline row, BC-10, and the inventory row all map `order="F"` to `to_layout` alone.
   - `into_dim` needs a turbofish (`a.into_dim::<Ix2>()`); `D2` is otherwise unconstrained.
   - `to_broadcast` / `broadcast_to` take the shape as a `Dim` type `D2` with `D: DimMaxAPI<D2, Max = D2>`; for a dynamic (`IxD`) tensor the shape must be `vec![2, 3]`, not `[2, 3]` (`DimMaxAPI<Ix<2>> for IxD` has `Max = IxD`). The outline and BC-11 cell used `[2, 3]`.
   - `broadcast_arrays` accepts only dynamic-dim tensors in every overload; the outline status did not say so.
   - `unstack` returns `Vec<TensorView<'_, T, B, D::SmallerOne>>` (views, no copy) and takes one argument: `rt::unstack(&a)` or `rt::unstack((&a, 1))`. The outline cell `rt::unstack(a, axis)` and the inventory note "owned tensors" are both stale; `numpy_differences.md` ("`unstack` returns `Vec`, not a tuple") agrees with the views.
   - `a.flatten()` row: `into_shape` returns an owned tensor but may reuse the input buffer, so it is not an always-copy form; `a.to_owned().into_shape([-1])` is the independent copy. `a.to_owned().reshape(-1)` does not bind in a `let` (the temporary is dropped while borrowed, see the `compile_fail` example in `reshape.rs`).
2. **Device notes.** `omit` for 3.1 to 3.5 is based on entry-row test sources, not on preludes: `core_func/manipulation/test_{reshape,transpose,to_contig,to_layout,broadcast,broadcast_shapes,repeat,roll,tile,squeeze,expand_dims,flip,moveaxis}.rs` and `core_func/creation_from_tensor/test_{concat,stack,hstack,vstack,unstack,atleast}.rs` exist in `rstsr-core/tests` (CPU serial and faer entry rows) and in all eight `crates-device/*/tests` trees (six BLAS crates, CUDA, HIP). These operations are layout-level and go through generic device APIs; no device-specific kernel was found. Nothing was executed.
3. **Not compile-checked.** Every cell is read from rustdoc examples, signatures, or tests; none was compiled. Calls most worth a compile probe: `a.reshape_with_args([3, 4], (ColMajor, false))`, `a.reshapeable_without_copy([3, 4], None)`, `a.to_broadcast(vec![2, 3])`, `rt::broadcast_shapes(&[vec![2, 3], vec![3]], RowMajor)`, `a.to_owned().into_shape([-1])`, `rt::unstack((&a, 1))`.
4. **Folded rows kept as in the outline.** 3.5 row 10 folds `atleast_1d` / `atleast_2d` / `atleast_3d`, and 3.6 row 1 folds five `split` names. The outline's distinct-row rule would split them; the row count was kept and the decision is left to the integrator.
5. **`concatenate` alias row.** Kept as its own row to preserve the outline count; it has no distinct NumPy function behind it.

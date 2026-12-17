# frag-02: Indexing and assignment

Status: draft fragment for the approved comprehensive cheatsheet, 2026-12-17. 32 rows across five subgroups. The Ref column is
internal for reviewers and will be stripped before publication. Device notes follow the outline: no per-row backend tags and no
global backend baseline.

## Indexing and assignment

### Element and slice indexing

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a[1, 4]` | `a[[1, 4]]` | different: `[]` takes a multi-index, no slice syntax | core 3.3 / BC-08; src `indexing.rs:659` |
| `a[1, 4] = 3` | `a[[1, 4]] = 3` | different | core 3.3 / BC-08; src `indexing.rs:682` |
| `a[2]` | `a.i(2)` | different: view, never copies | core 3.3 / BC-07; src `indexing.rs:117` |
| `a[:, 3]` | `a.i((.., 3))` | different | core 3.3 / BC-07 |
| `a[2:6]` | `a.i(2..6)` | different: exclusive Rust ranges | core 3.3 / BC-07 |
| `a[0:2, 2:4]` | `a.i((0..2, 2..4))` | different | core 3.3 / BC-07 |
| `a[..., -1]` | `a.i((Ellipsis, -1))` | different | core 3.3 / BC-07; src `indexer.rs:15` |
| `a[:, None]` | `a.i((.., None))` | different: `None` inserts an axis | core 3.3 / BC-07 |
| `a[2:10:2]` | `a.i(slice!(2, 10, 2))` | different: a step needs `slice!` | core 3.3 / BC-07; src `indexer.rs:494` |
| `a[::-1]` | `a.i(slice!(None, None, -1))` | different: a negative step needs `slice!` | core 3.3 / BC-07 |
| `np.s_[...]` style helpers | `rt::slice(&a, indexer)`, `rt::slice_mut(&mut a, indexer)`, `rt::into_slice(a, indexer)` | RSTSR extra: free-function forms of `i` and `i_mut` | core 3.3; src `indexing.rs:58,145,35` |

Device coverage: verify before omitting. Gather order and duplicate-index winners follow device default order, which is an order
caveat rather than a coverage claim.

Links: rustdoc for `TensorAny::i`, `TensorAny::i_mut`, `rt::slice`, `rt::slice_mut`, `rt::into_slice`, the `slice!` macro, and
`Ellipsis`.

### Advanced and array indexing

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a[idx_array]` | `a.array_index([2, 0])` | different: copy (`TensorCow`) | core 3.3 / BC-09; src `array_indexing.rs:890` |
| `a[idx1, idx2]` | `a.array_index(([2, 0], [1, 3]))` | different | core 3.3 / BC-09 |
| `a[:, idx]` | `a.array_index((.., [3, 1]))` | different | core 3.3 / BC-09 |
| `np.take(a, idx, axis)` | `rt::take(&a, idx, axis)`, `a.index_select(axis, idx)` | different: axis is required, result is a copy | core 3.3; src `adv_indexing.rs:283,169` |
| `np.take_along_axis(a, idx, axis)` | `a.take_along_axis(&idx, -1)` | | core 3.3 / BC-09; src `adv_indexing.rs:687` |
| `a[mask]` (whole tensor) | `a.mask_select(&mask)` | different: flattened copy in device order | core 3.3 / BC-09; src `adv_indexing.rs:1097` |
| `a[:, mask]` | `a.bool_select(1, mask)` | different: mask along one axis | core 3.3 / BC-09; src `adv_indexing.rs:483` |

Device coverage: verify before omitting.

Links: rustdoc for `array_index`, `rt::take`, `index_select`, `take_along_axis`, `mask_select`, and `bool_select`; indexer rules in
API docs.

### Assignment and scatter

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a[:, 3] = b` | `a.i_mut((.., 3)).assign(&b)` | different: assign through a mutable view | core 3.3 / BC-07; src `assignment.rs:161` |
| `a[2:] += b` | `a.i_mut(2..).add_assign(&b)` | different: resolves through `core::ops` | core 3.3 / BC-07 |
| `a[...] = v` | `a.i_mut(..).fill(v)` | different: fill through a view | core 3.3; src `assignment.rs:274` |
| `a[idx] = value` | `a.array_index_assign(indexer, value)` | different: last-write-wins in device order | core 3.3; src `array_indexing.rs:1221` |
| `np.put_along_axis(a, idx, v, axis)` | `a.put_along_axis(&idx, &v, axis)` | different: argument order is indices, values, axis | core 3.3; src `adv_indexing.rs:1746` |
| `np.put(a, idx, v)` | `a.index_put(axis, indices, value)` | different: axis-indexed scatter, no flat `put` | core 3.3; src `adv_indexing.rs:1514` |
| `a[mask] = value` | `a.mask_assign(&mask, value)` | different: strict post-broadcast shape | core 3.3; src `adv_indexing.rs:1685` |
| `a[mask] = scalar` | `a.mask_fill(&mask, scalar)` | different | core 3.3; src `adv_indexing.rs:1125` |

Device coverage: verify before omitting.

Links: rustdoc for `assign`, `fill`, `array_index_assign`, `put_along_axis`, `index_put`, `mask_assign`, and `mask_fill`.

### Diagonal views

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.diagonal(a, offset, axis1, axis2)` | `a.diagonal(0)`, `a.diagonal((offset, axis1, axis2))` | different: view, not copy | core 3.3; src `indexing.rs:465` |
| write to a diagonal | `a.diagonal_mut(0)` | RSTSR extra: mutable diagonal view | core 3.3; src `indexing.rs:564` |
| `np.fill_diagonal(a, d)` | `a.diagonal_mut(0).assign(&d)` | different: the NumPy form is 2-D only | core 3.3 |
| consuming diagonal | `a.into_diagonal(...)` | RSTSR extra | core 3.3; src `indexing.rs:457` |

Device coverage: verify before omitting.

Links: rustdoc for `diagonal`, `diagonal_mut`, `into_diagonal`, and `DiagonalArgs`.

### Missing indexing helpers

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.compress`, `np.extract`, `np.choose`, `np.select`, `np.place` | (none) | not available: nearest `bool_select`/`mask_select` with `array_index`, or `r#where` | core 3.3 |
| `np.ix_`, `np.indices`, `np.unravel_index`, `np.ravel_multi_index`, `np.argwhere`, `np.flatnonzero` | (none) | not available: nearest `nonzero()` per-axis indices, `meshgrid`, `unraveled_arg*` | core 3.3 |

Device coverage: not applicable, since these rows have no RSTSR call.

Links: rustdoc for `nonzero`, `meshgrid`, `unraveled_argmin`, and `unraveled_argmax`.

## Focused semantic review for this fragment

1. `put_along_axis` row: confirm the method order `(indices, values, axis)` and the NumPy order `(arr, indices, values, axis)`
   before publication.
2. `array_index` rows: confirm which indexer combinations are accepted and that grouped index tuples stay out of the cells.
3. `mask_select` row: confirm the flattening order statement, which follows device default order.
4. `a[2:] += b` row: confirm that `add_assign` resolves through `core::ops` rather than a prelude RSTSR trait.
5. `diagonal_mut` row: confirm that the mutable view exists for the tensor types shown.
6. Device notes: confirm each `verify before omitting` subgroup against entry-row test sources before dropping the note.

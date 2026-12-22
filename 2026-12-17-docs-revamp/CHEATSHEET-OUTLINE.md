# Cheatsheet implementation outline: complete grouped rows

Status: **internal implementation outline for the approved comprehensive cheatsheet revamp, 2026-12-17.** This is not a book
page and no book rewrite has occurred. Design direction: [CHEATSHEET-REDESIGN.md](CHEATSHEET-REDESIGN.md). Style exemplar:
[CHEATSHEET-MOCK.md](CHEATSHEET-MOCK.md). Evidence: [cheatsheet-inventory/README.md](cheatsheet-inventory/README.md) with
`core-idiom.md` (165 family rows, 25 candidates) and `linalg-idiom.md` (38 families, 20 candidates).

## 0. How to use this outline

- **Target pages.** `book/docs/numpy-cheatsheet.mdx` and its zh-hans counterpart, written together.
- **Columns.** Outline tables use `NumPy/SciPy | RSTSR | Status | Ref`. `Ref` is INTERNAL ONLY for fragment review; the integrator
  must strip it from public book tables, which use `NumPy/SciPy | RSTSR | Status`. Status is optional and stays blank when the
  mapping needs no caveat. Use `<br/>` when a call or status wraps naturally.
- **Status vocabulary.** `direct`, `different`, `conditional`, `not available`, `RSTSR extra` (approved in the brief).
- **Row rules.** One row per distinct reference function. Variants (`_f`, `_axes`, `_all`, `_with_args`, `_with_dtype`,
  `_with_output`, `into_`/`to_`/`change_`, `ext_`, `_from`, aliases) fold into the base row or a subgroup note. Distinct functions
  never share a row, including `zeros` vs `ones` and `fromfunction` vs `frombuffer`. No shared "missing function" rows.
- **Device notes.** No global backend baseline and no per-row backend tags. Each subgroup carries one recommendation:
  `omit` (only where the inventory supports uniform support), `Device coverage: some/mixed.` (short note, details linked to API
  docs), or `verify before omitting` (prelude presence alone does not establish uniformity).
- **Ref notation.** `core 3.x` = `cheatsheet-inventory/core-idiom.md` §3.x; `linalg 4.x` = `linalg-idiom.md` §4.x; `BC-nn` and
  `Cnn` are candidate ids; `src:` marks a spot check against current RSTSR source performed for this outline.
- **Not decided here.** Row selection may be tuned during implementation; the outline fixes grouping, coverage, and the exact
  call spelling to draft from.

## 1. Final table of contents

| # | Group | Subgroups | Rows |
| --- | --- | --- | --- |
| 1 | Creation | 1.1 Rust data and buffers (8), 1.2 Special constructors (8), 1.3 Sequences and grids (3), 1.4 From existing tensors (6), 1.5 Index grids and function/IO constructors (3) | 28 |
| 2 | Indexing and assignment | 2.1 Element and slice indexing (11), 2.2 Advanced and array indexing (7), 2.3 Assignment and scatter (8), 2.4 Diagonal views (4), 2.5 Missing indexing helpers (2) | 32 |
| 3 | Shape, layout, and broadcasting | 3.1 Reshape and flatten (9), 3.2 Axis moves (8), 3.3 Layout and contiguity (6), 3.4 Broadcasting (5), 3.5 Joining and repeating (10), 3.6 Missing shape helpers (4) | 42 |
| 4 | Elementwise math, comparison, and selection | 4.1 Arithmetic (9), 4.2 Mixed-dtype promotion (3), 4.3 Unary math (37), 4.4 Comparison and logical (8), 4.5 Selection (5), 4.6 Bitwise and shifts (5), 4.7 Two-argument math (5), 4.8 Missing elementwise (4) | 76 |
| 5 | Reductions and scans | 5.1 Basic reductions (9), 5.2 Arg reductions (6), 5.3 Boolean reductions (3), 5.4 Cumulative scans (2), 5.5 Custom folds (3), 5.6 Missing reductions (2), 5.7 Tensor comparison (5) | 30 |
| 6 | Sorting, searching, and set | 6.1 Sorting (6), 6.2 Searching (3), 6.3 Unique and set (5), 6.4 Missing sorting and set (2) | 16 |
| 7 | Iteration and mapping | 7.1 Element iterators (6), 7.2 Axis iterators (3), 7.3 Mapping (7) | 16 |
| 8 | Ownership, views, and device conversion | 8.1 View and owned types (4), 8.2 Copy and ownership conversion (4), 8.3 Raw buffers and host data (7), 8.4 Device conversion and device types (6), 8.5 Mutable and overwritable views (4) | 25 |
| 9 | Dtype, inspection, and printing | 9.1 Dtype and casting (5), 9.2 Shape and layout inspection (12), 9.3 Printing (5), 9.4 Missing dtype helpers (4) | 26 |
| 10 | Core array-API linear algebra | 10.1 Matrix product and transpose (4), 10.2 Contractions and trace (6), 10.3 Norm boundary (1), 10.4 Missing contractions (1) | 12 |
| 11 | Einsum (separate concise group) | 11.1 TBLIS einsum and tensordot (4) | 4 |
| 12 | Dense linear algebra (`rt::linalg`) | 12.1 Hermitian eigen (5), 12.2 General eigen (6), 12.3 Cholesky, QR, SVD (8), 12.4 Solvers, inverse, pseudoinverse (7), 12.5 Determinant, rank, power, norms (6), 12.6 LU, LDL, Schur, least squares (6), 12.7 Matrix functions (11), 12.8 Builders (2), 12.9 Result structs (2) | 53 |
| 13 | Miscellaneous and optional surfaces | 13.1 `rt::sci` (4), 13.2 `rt::dlpack` (3), 13.3 Core extensions without a NumPy counterpart (4), 13.4 Device-specific extras (3) | 14 |
| | **Total** | **65 subgroups** | **374** |

Page intro (not rows): assumptions block, three NumPy surprises, status legend, per-group API links. Draft from the approved
[CHEATSHEET-MOCK.md](CHEATSHEET-MOCK.md) §2-§4; keep it short.

## 2. Global conventions to state once

- `use rstsr::prelude::*;` is in scope; `rt::` is the facade alias; dense linear algebra rows use `rt::linalg::*`.
- Examples pass `&device` where the call requires it; device-optional forms are marked in the row.
- Examples assume device default order `RowMajor`.
- Most functions have a fallible twin: `foo` panics, `foo_f` returns `rt::Result`. Rows show the infallible form only.

## 3. Rows by group

### 3.1 Creation (28)

#### 1.1 Rust data and buffers (8)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.array(l)`, `np.asarray(l)` (owned) | `rt::asarray((l, &device))` | different: explicit `&device` | core 3.1 / BC-01 |
| `np.array(l)` (device optional) | `rt::asarray(vec)` | conditional: uses `DeviceCpu` | core 3.1 / BC-01 |
| `np.asarray(&l)` (view) | `rt::asarray((&l, &device))` | different: returns a view | core 3.1 / BC-01 |
| `np.array(l)` (mutable) | `rt::asarray((&mut l, &device))` | different: mutable view | core 3.1 / BC-01 |
| `np.array(l).reshape(shape)` | `rt::asarray((l, [2, 3], &device))` | different: shape inside the tuple | core 3.1 / BC-01; src: `asarray.rs:463,546` |
| `np.array(3)` | `rt::from_scalar(3.0, &device)` | different: takes a scalar and `&device`; `rt::asarray((3.0, &device))` also yields 0-d | core 3.1; src: `creation.rs:1353` |
| `np.frombuffer(buf, dtype)` | `rt::asarray((&v, [n], &device))` with `v: &[T]` | different: caller views the buffer as `T`; verify | core 3.1; src: `asarray.rs:546` |
| nested lists `np.array([[1, 2], [3, 4]])` | `rt::tensor_from_nested!([[1, 2], [3, 4]], &device)` | different: prototyping aid, limit use unless very necessary; row-major, at most 6 dims | core 3.1 / BC-02 |

Device note: `Device coverage: some/mixed.` (device-optional forms and `tensor_from_nested!` bind to `DeviceCpu`; details in API docs).

#### 1.2 Special constructors (8)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.zeros(shape)` | `rt::zeros(([2, 3], &device))` | | core 3.1 / BC-04 |
| `np.ones(shape)` | `rt::ones(([2, 3], &device))` | | core 3.1 / BC-04 |
| `np.full(shape, 7)` | `rt::full(([2, 3], 7, &device))` | | core 3.1 / BC-04 |
| `np.zeros(shape, order="F")` | `rt::zeros(([2, 3].f(), &device))` | different: layout literal instead of `order=` | core 3.1 / BC-04 |
| `np.eye(3)` | `rt::eye((3, &device))`, `rt::eye((r, c, k, &device))` | different: `k` defaults to `0`; a nonzero offset needs `(r, c, k, &device)` | core 3.1 / BC-04; src: `creation.rs:942-972` |
| `np.identity(3)` | `rt::eye((3, &device))` | different: no separate `identity` name | core 3.1 |
| `np.empty(shape)` | `rt::empty(([2, 3], &device))` | conditional: `unsafe`; see API docs | core 3.1 / BC-04 |
| `np.empty_like(a)`, uninitialized | `rt::empty_like(&a)`, `rt::uninit(...)`, `assume_init` | conditional: `empty_like` and `assume_init` are `unsafe` | core 3.1 / BC-04 |

Device note: verify before omitting (prelude presence only; entry rows exist for cpu/faer and device crates).

#### 1.3 Sequences and grids (3)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.arange(6.0)` | `rt::arange((6.0, &device))`, `rt::arange((start, stop, step, &device))` | half-open `[0, stop)`; full form is `(start, stop, step, &device)` | core 3.1 / BC-03; src: `creation.rs:178-252` |
| `np.linspace(0.0, 1.0, 5)` | `rt::linspace((0.0, 1.0, 5, &device))` | different: `num` is required | core 3.1 / BC-03; src: `creation.rs:1740-1784` |
| `np.meshgrid(x, y)` | `rt::meshgrid((tensors, indexing, copy))` | different: `indexing` is `"ij"`/`"xy"`, returns `Vec` | core 3.1; src: `creation_from_tensor.rs:399` |

Device note: verify before omitting.

#### 1.4 From existing tensors (6)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.zeros_like(a)` | `a.zeros_like()`, `rt::zeros_like(&a)` | different: free function takes `&a` | core 3.1 / BC-05 |
| `np.ones_like(a)` | `a.ones_like()`, `rt::ones_like(&a)` | different | core 3.1 / BC-05 |
| `np.full_like(a, v)` | `a.full_like(v)`, `rt::full_like((&a, v))` | different | core 3.1 / BC-05 |
| `np.tril(a)` | `a.tril()`, `rt::tril(&a)` | different: owned input is masked in place, borrowed input copies | core 3.1 / BC-05 |
| `np.triu(a)` | `a.triu()`, `rt::triu(&a)` | different: same ownership rule | core 3.1 / BC-05 |
| `np.diag(a)` | `a.diag()`, `rt::diag((&a, k))` | offset via `a.diag(k)` | core 3.1 / BC-05 |

Device note: verify before omitting.

#### 1.5 Index grids and function/IO constructors (3)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.fromfunction(f, shape)` | `rt::arange((n, &device)).into_shape(shape).mapv(f)` | different: value-based composition; index-based form needs verification | core 3.1; src: `reshape.rs:1303`, `map_elementwise.rs:404` |
| `np.fromiter(it, dtype)`, `np.loadtxt(path)` | (none) | not available: build a `Vec` then `rt::asarray((v, &device))` | core 3.1 |
| `np.triu_indices(n)`, `np.tril_indices(n)` | (none) | not available: nearest `pack_tri`/`pack_tril`, or mask + `nonzero` | core 3.1 |

Device note: verify before omitting.

### 3.2 Indexing and assignment (32)

#### 2.1 Element and slice indexing (11)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a[1, 4]` | `a[[1, 4]]` | different: `[]` takes a multi-index, no slice syntax | core 3.3 / BC-08 |
| `a[1, 4] = 3` | `a[[1, 4]] = 3` | different | core 3.3 / BC-08 |
| `a[2]` | `a.i(2)` | different: view, never copies | core 3.3 / BC-07 |
| `a[:, 3]` | `a.i((.., 3))` | different | core 3.3 / BC-07 |
| `a[2:6]` | `a.i(2..6)` | different: exclusive Rust ranges | core 3.3 / BC-07 |
| `a[0:2, 2:4]` | `a.i((0..2, 2..4))` | different | core 3.3 / BC-07 |
| `a[..., -1]` | `a.i((Ellipsis, -1))` | different | core 3.3 / BC-07 |
| `a[:, None]` | `a.i((.., None))` | different: `None` is the only meaningful `Option` indexer | core 3.3 / BC-07 |
| `a[2:10:2]` | `a.i(slice!(2, 10, 2))` | different: step needs `slice!` | core 3.3 / BC-07 |
| `a[::-1]` | `a.i(slice!(None, None, -1))` | different: negative step needs `slice!` | core 3.3 / BC-07 |
| `np.s_[...]` style slicing helpers | `rt::slice(&a, indexer)`, `rt::slice_mut`, `rt::into_slice` | RSTSR extra: free-function forms of `i`/`i_mut` | core 3.3 |

Device note: verify before omitting (gather and duplicate-index order follow device default order; that is an order caveat, not a
coverage claim).

#### 2.2 Advanced and array indexing (7)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a[idx_array]` | `a.array_index([2, 0])` | different: copy (`TensorCow`) | core 3.3 / BC-09 |
| `a[idx1, idx2]` | `a.array_index(([2, 0], [1, 3]))` | different | core 3.3 / BC-09 |
| `a[:, idx]` | `a.array_index((.., [3, 1]))` | different | core 3.3 / BC-09 |
| `np.take(a, idx, axis)` | `rt::take(&a, idx, axis)`, `a.index_select(axis, idx)` | different: axis required, copy | core 3.3 |
| `np.take_along_axis(a, idx, axis)` | `a.take_along_axis(&idx, -1)` | | core 3.3 / BC-09 |
| `a[mask]` (whole tensor) | `a.mask_select(&mask)` | different: flattened copy in device order | core 3.3 / BC-09 |
| `a[:, mask]` | `a.bool_select(1, mask)` | different: mask along one axis | core 3.3 / BC-09 |

Device note: verify before omitting.

#### 2.3 Assignment and scatter (8)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a[:, 3] = b` | `a.i_mut((.., 3)).assign(&b)` | different: assign through a mutable view | core 3.3 / BC-07 |
| `a[2:] += b` | `a.i_mut(2..).add_assign(&b)` | different: resolves through `core::ops` | core 3.3 / BC-07 |
| `a[...] = v` (fill) | `a.i_mut(..).fill(v)` | different: fill through a view | core 3.3 |
| `a[idx] = value` | `a.array_index_assign(indexer, value)` | different: last-write-wins in device order | core 3.3 |
| `np.put_along_axis(a, idx, axis, v)` | `a.put_along_axis(&idx, axis, value)` | different | core 3.3 |
| `np.put(a, idx, v)` | `a.index_put(axis, indices, value)` | different: axis-indexed scatter, no flat `put` | core 3.3 |
| `a[mask] = value` | `a.mask_assign(&mask, value)` | different: strict post-broadcast shape | core 3.3 |
| `a[mask] = scalar` | `a.mask_fill(&mask, scalar)` | different | core 3.3 |

Device note: verify before omitting.

#### 2.4 Diagonal views (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.diagonal(a, offset, axis1, axis2)` | `a.diagonal(0)`, `a.diagonal((offset, axis1, axis2))` | different: view, not copy | core 3.3 |
| write to a diagonal | `a.diagonal_mut(0)` | RSTSR extra: mutable diagonal view | core 3.3 |
| `np.fill_diagonal(a, d)` | `a.diagonal_mut(0).assign(&d)` | different: NumPy form is 2-D only | core 3.3 |
| consuming diagonal | `a.into_diagonal(...)` | RSTSR extra | core 3.3 |

Device note: verify before omitting.

#### 2.5 Missing indexing helpers (2)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.compress`, `np.extract`, `np.choose`, `np.select`, `np.place` | (none) | not available: nearest `bool_select`/`mask_select` + `array_index`, `r#where` | core 3.3 |
| `np.ix_`, `np.indices`, `np.unravel_index`, `np.ravel_multi_index`, `np.argwhere`, `np.flatnonzero` | (none) | not available: nearest `nonzero()` per-axis indices, `meshgrid`, `unraveled_arg*` | core 3.3 |

Device note: not applicable (no RSTSR rows).

### 3.3 Shape, layout, and broadcasting (42)

#### 3.1 Reshape and flatten (9)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a.reshape(3, 4)` | `a.reshape((3, 4))` | different: default order is the device order | core 3.2 / BC-10 |
| `a.reshape(-1)`, `np.ravel(a)` | `a.reshape(-1)` | different: may return a view (`TensorCow`) | core 3.2 / BC-10 |
| `a.flatten()` | `a.into_shape([-1])`, `a.to_owned().reshape(-1)` | different: NumPy `flatten` always copies | core 3.2 / BC-10 |
| `np.reshape(a, shape, order="F")` | `a.to_layout([3, 4].f())` | different: order expressed as a `Layout` | core 3.2 / BC-10 |
| `np.reshape(a, shape, copy=False)` | `rt::to_compatible_shape(&a, shape)` | different: block-compatible view reshape | core 3.2 / BC-10 |
| reshape with keyword-like options | `a.to_shape_with_args(ReshapeArgs)`, `a.reshape_with_args(...)` | different: argument group | core 3.2 |
| ownership prefixes | `a.to_shape(shape)`, `a.change_shape(shape)`, `a.into_shape(shape)` | RSTSR extra: borrow vs consume | core 3.2 / BC-10 |
| view-reshape predicate | `a.reshapeable_without_copy(shape)` | RSTSR extra | core 3.2 |
| `np.ravel(a, order="A")`, `order="K"` | (none) | not available: order A/K unsupported | core 3.2 |

Device note: verify before omitting (order behavior is a caveat, not a coverage claim).

#### 3.2 Axis moves (8)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a.T` | `a.t()`, `a.reverse_axes()` | different: view reversing all axes | core 3.2 / BC-12 |
| `np.transpose(a, axes)` | `a.transpose((1, 0, 2))`, `rt::transpose(&a, axes)` | different: view; `None` reverses all | core 3.2 / BC-12 |
| `np.permute_dims(a, axes)` | `a.transpose(axes)` | different: `permute_dims` is an alias | core 3.2 / BC-12 |
| `np.swapaxes(a, 1, 2)` | `a.swapaxes(1, 2)` | | core 3.2 / BC-12 |
| `np.moveaxis(a, 0, 2)` | `a.moveaxis(0, 2)` | | core 3.2 / BC-12 |
| `np.squeeze(a, axis)` | `a.squeeze(2)`, `a.squeeze(None)` | different: axes explicit | core 3.2 / BC-12 |
| `np.expand_dims(a, 2)` | `a.expand_dims(2)`, `a.unsqueeze(2)` | different: `unsqueeze` alias | core 3.2 / BC-12 |
| `np.flip(a, axis)` | `a.flip(2)`, `a.flip(None)` | different: axes explicit, `None` flips all | core 3.2 / BC-12 |

Device note: verify before omitting.

#### 3.3 Layout and contiguity (6)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.ascontiguousarray(a)` | `rt::to_contig(&a, RowMajor)` | different: `TensorCow`, copies only if needed | core 3.2 / BC-10 |
| `np.asfortranarray(a)` | `rt::to_contig(&a, ColMajor)` | different | core 3.2 / BC-10 |
| contiguity with consume | `rt::change_contig(a, order)`, `rt::into_contig(a, order)` | RSTSR extra | core 3.2 |
| preferred contiguous layout | `rt::to_prefer(&a, order)` | RSTSR extra | core 3.2 |
| explicit layout | `a.to_layout([3, 4].f())` | different: `Layout` value instead of `order=` | core 3.2 / BC-10 |
| dimension marker change | `a.to_dim::<Ix2>()`, `a.to_dyn()`, `a.into_dim()`, `a.into_dyn()` | RSTSR extra | core 3.2 |

Device note: verify before omitting.

#### 3.4 Broadcasting (5)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.broadcast_to(a, shape)` | `a.to_broadcast([2, 3])`, `rt::broadcast_to(&a, shape)` | different: view; negative shapes unsupported | core 3.2 / BC-11 |
| owned broadcast | `a.into_broadcast(shape)` | RSTSR extra | core 3.2 |
| `np.broadcast_arrays(a, b)` | `rt::broadcast_arrays([&a, &b])` | different: returns `Vec`; owned forms accepted | core 3.2 / BC-11 |
| `np.broadcast_shapes(*shapes)` | `rt::broadcast_shapes(&[s1, s2], RowMajor)` | different: explicit order, no varargs | core 3.2 / BC-11 |
| `np.broadcast` object | (none) | not available: nearest `broadcast_shapes` + `to_broadcast` | core 3.2 |

Device note: verify before omitting (ColMajor broadcasts from the left, an order caveat).

#### 3.5 Joining and repeating (10)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.concatenate([a, b], axis)` | `rt::concat([&a, &b])`, `rt::concat(([&a, &b], 1))` | different: no `axis=None` flatten | core 3.2 / BC-13 |
| `np.concatenate` alias spelling | `rt::concatenate(...)` | different: alias of `concat` | core 3.2 |
| `np.stack([a, b], axis)` | `rt::stack([&a, &b])`, `rt::stack(([&a, &b], 1))` | different: axis defaults to 0 | core 3.2 / BC-13 |
| `np.hstack([a, b])` | `rt::hstack([&a, &b])` | different: sequence argument | core 3.2 / BC-13 |
| `np.vstack([a, b])` | `rt::vstack([&a, &b])` | different | core 3.2 / BC-13 |
| `np.unstack(a, axis)` | `rt::unstack(a, axis)` | different: returns `Vec` of owned tensors | core 3.2 / BC-13 |
| `np.repeat(a, repeats, axis)` | `a.repeat((2, None))`, `rt::repeat(&a, args)` | different: `RepeatArgs` tuple | core 3.2 / BC-13 |
| `np.tile(a, reps)` | `a.tile([2, 2])`, `rt::tile(&a, reps)` | different: copy, owned result | core 3.2 / BC-13 |
| `np.roll(a, shift, axis)` | `a.roll((2, None))`, `rt::roll(&a, args)` | different: `RollArgs` tuple | core 3.2 / BC-13 |
| `np.atleast_1d(a)`, `atleast_2d`, `atleast_3d` | `rt::atleast_1d(&a)`, `a.atleast_2d()`, `into_atleast_*` | different: methods and `into_` forms | core 3.2 |

Device note: verify before omitting.

#### 3.6 Missing shape helpers (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.split`, `np.array_split`, `np.hsplit`, `np.vsplit`, `np.dsplit` | (none) | not available: nearest `unstack`, or `i`/`slice` + `into_shape` | core 3.2 |
| `np.pad(a, pad_width)` | (none) | not available: nearest `concat` with zeros/full, or slice assignment | core 3.2 |
| `np.rot90(a)` | (none) | not available: nearest `transpose` + `flip` composition | core 3.2 |
| `np.resize(a, shape)` | (none) | not available: nearest `tile` + slice, or `repeat` + `reshape` | core 3.2 |

Device note: not applicable.

### 3.4 Elementwise math, comparison, and selection (76)

#### 4.1 Arithmetic (9)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a + b`, `a - b`, `a * b`, `a / b` | `&a + &b`, `a - &b`, `a * &b`, `a / &b` | different: operator forms are same-dtype only | core 3.4 / BC-14 |
| `np.add(a, b)`, `np.subtract`, `np.multiply`, `np.divide` | `rt::add(&a, &b)`, `rt::sub`, `rt::mul`, `rt::div` | different: free functions with `_f` twins | core 3.4 / BC-14 |
| `np.add(a, b, out=c)` | `rt::add_with_output(&a, &b, &mut c)` | different: free function only | core 3.4 / BC-14 |
| `a + 1` | `&a + 1`, `a * 2.0` | different: scalars are strong (`f32` + `0.5` promotes to `f64`) | core 3.4 / BC-14 |
| `a ** b`, `np.power(a, b)` | `rt::pow(&a, &b)`, `a.pow(&b)` | different: no `**` operator | core 3.4 / BC-15 |
| `np.floor_divide(a, b)`, `a // b` | `rt::floor_divide(&a, &b)` | different: no `//`; integer `/` truncates | core 3.4 / BC-14 |
| `np.remainder(a, b)`, `np.mod(a, b)` | `rt::rem(&a, &b)` | different: `%` is matmul, `%=` is elementwise remainder | core 3.4 / BC-14 |
| `a += b`, `a %= b` | `a.i_mut(..).add_assign(&b)`, `rem_assign` | different: assignment through views | core 3.4 / BC-14 |
| `np.divmod`, `np.modf`, `np.frexp`, `np.ldexp` | (none) | not available: nearest `floor_divide` + `rem`, `floor`/`trunc` + subtraction | core 3.4 |

Device note: `Device coverage: some/mixed.` (remainder semantics and integer zero handling differ between CPU and CUDA/HIP;
details in API docs).

#### 4.2 Mixed-dtype promotion (3)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.add(a, b)` with mixed dtypes | `rt::ext_add(&a, &b)`, `ext_sub`, `ext_mul`, `ext_div` | different: explicit promotion, non-idiomatic in Rust | core 3.4 / BC-23 |
| `np.bitwise_and(a, b)` with mixed dtypes | `rt::ext_bitand`, `ext_bitor`, `ext_bitxor`, `ext_shl`, `ext_shr` | different | core 3.4 / BC-23 |
| unsigned negation | `rt::ext_neg(&a)` | different | core 3.4 / BC-23 |

Device note: verify before omitting.

#### 4.3 Unary math (37)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.negative(a)` | `-a`, `rt::neg(&a)` | | core 3.4 / BC-15 |
| `np.positive(a)` | `rt::positive(&a)` | different: no unary `+` operator | core 3.4 / BC-15 |
| `np.invert(a)`, `~a` | `!a`, `rt::not(&a)` | different: bitwise NOT for ints, logical for bool | core 3.4 / BC-15 |
| `np.abs(a)` | `a.abs()` | | core 3.4 / BC-15 |
| `np.sign(a)` | `a.sign()` | | core 3.4 / BC-15 |
| `np.signbit(a)` | `a.signbit()` | | core 3.4 / BC-15 |
| `np.ceil(a)` | `a.ceil()` | | core 3.4 / BC-15 |
| `np.floor(a)` | `a.floor()` | | core 3.4 / BC-15 |
| `np.trunc(a)` | `a.trunc()` | | core 3.4 / BC-15 |
| `np.round(a)` | `a.round()` | | core 3.4 / BC-15 |
| `np.exp(a)` | `a.exp()` | | core 3.4 / BC-15 |
| `np.expm1(a)` | `a.expm1()` | | core 3.4 / BC-15 |
| `np.log(a)` | `a.log()` | | core 3.4 / BC-15 |
| `np.log2(a)` | `a.log2()` | | core 3.4 / BC-15 |
| `np.log10(a)` | `a.log10()` | | core 3.4 / BC-15 |
| `np.log1p(a)` | `a.log1p()` | | core 3.4 / BC-15 |
| `np.sqrt(a)` | `a.sqrt()` | | core 3.4 / BC-15 |
| `np.square(a)` | `a.square()` | | core 3.4 / BC-15 |
| `np.sin(a)` | `a.sin()` | | core 3.4 / BC-15 |
| `np.cos(a)` | `a.cos()` | | core 3.4 / BC-15 |
| `np.tan(a)` | `a.tan()` | | core 3.4 / BC-15 |
| `np.arcsin(a)` | `a.asin()` | different: spelling | core 3.4 / BC-15; src: `prelude.rs` |
| `np.arccos(a)` | `a.acos()` | different: spelling | core 3.4 / BC-15; src: `prelude.rs` |
| `np.arctan(a)` | `a.atan()` | different: spelling | core 3.4 / BC-15; src: `prelude.rs` |
| `np.sinh(a)` | `a.sinh()` | | core 3.4 / BC-15 |
| `np.cosh(a)` | `a.cosh()` | | core 3.4 / BC-15 |
| `np.tanh(a)` | `a.tanh()` | | core 3.4 / BC-15 |
| `np.arcsinh(a)` | `a.asinh()` | different: spelling | core 3.4 / BC-15; src: `prelude.rs` |
| `np.arccosh(a)` | `a.acosh()` | different: spelling | core 3.4 / BC-15; src: `prelude.rs` |
| `np.arctanh(a)` | `a.atanh()` | different: spelling | core 3.4 / BC-15; src: `prelude.rs` |
| `np.real(a)` | `a.real()` | | core 3.4 / BC-15 |
| `np.imag(a)` | `a.imag()` | | core 3.4 / BC-15 |
| `np.conj(a)` | `a.conj()` | | core 3.4 / BC-15 |
| `np.isnan(a)` | `a.is_nan()` | different: name | core 3.4 / BC-15 |
| `np.isinf(a)` | `a.is_inf()` | different: name | core 3.4 / BC-15 |
| `np.isfinite(a)` | `a.is_finite()` | different: name | core 3.4 / BC-15 |
| `np.reciprocal(a)`, `1 / a` | `rt::reciprocal(&a)`, `rt::inv(&a)` | different: elementwise; matrix inverse is `rt::linalg::inv` | core 3.4 |

Device note: verify before omitting (unary family is device-provided; verify method availability per name against the prelude trait
list).

#### 4.4 Comparison and logical (8)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a > b` | `a.greater(&b)`, `a.gt(&b)` | different: no `PartialOrd` on tensors | core 3.4 / BC-15 |
| `a >= b` | `a.greater_equal(&b)`, `a.ge(&b)` | different | core 3.4 |
| `a < b` | `a.less(&b)`, `a.lt(&b)` | different | core 3.4 |
| `a <= b` | `a.less_equal(&b)`, `a.le(&b)` | different | core 3.4 |
| `a == b` | `a.equal(&b)`, `a.eq(&b)` | different: `a == b` does not compile | core 3.4 / BC-15 |
| `a != b` | `a.not_equal(&b)`, `a.ne(&b)` | different | core 3.4 |
| `np.logical_and`, `np.logical_or`, `np.logical_xor`, `np.logical_not` | `&a & &b`, `&a \| &b`, `&a ^ &b`, `!a` on bool tensors | different: bitwise operators serve logical ops | core 3.4 |
| `np.array_equal(a, b)`, `np.array_equiv(a, b)` | (none) | not available: compare `to_vec()`, or `allclose` with zero tolerances | core 3.4 / BC-18 |

Device note: verify before omitting.

#### 4.5 Selection (5)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.where(c, x, y)` | `c.r#where(&x, &y)`, `rt::r#where(&c, &x, &y)` | different: raw identifier, `Tensor<bool>` condition | core 3.4 / BC-15 |
| `np.where(c)` (indices) | `a.nonzero()` | different: one-argument form absent | core 3.4 |
| `np.clip(a, lo, hi)` | `a.clip((lo, hi))`, `rt::clip(&a, (lo, hi))` | different: tuple bounds, `None` wildcard | core 3.4 / BC-15 |
| `np.maximum(a, b)` | `a.maximum(&b)`, `rt::maximum(&a, &b)` | different: elementwise, NaN-propagating | core 3.4 |
| `np.minimum(a, b)` | `a.minimum(&b)`, `rt::minimum(&a, &b)` | different | core 3.4 |

Device note: verify before omitting.

#### 4.6 Bitwise and shifts (5)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.bitwise_and(a, b)` | `&a & &b`, `rt::bitand(&a, &b)` | | core 3.4 |
| `np.bitwise_or(a, b)` | `&a \| &b`, `rt::bitor(&a, &b)` | | core 3.4 |
| `np.bitwise_xor(a, b)` | `&a ^ &b`, `rt::bitxor(&a, &b)` | | core 3.4 |
| `np.left_shift(a, b)` | `&a << &b`, `rt::shl(&a, &b)` | different: Rust shift semantics | core 3.4 |
| `np.right_shift(a, b)` | `&a >> &b`, `rt::shr(&a, &b)` | different | core 3.4 |

Device note: `Device coverage: some/mixed.` (native operator surface is documented and source-backed only; promotion and shift-edge
rules are pinned by in-source unit tests; details in API docs).

#### 4.7 Two-argument math (5)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.hypot(a, b)` | `rt::hypot(&a, &b)` | | core 3.4 |
| `np.arctan2(a, b)` | `rt::atan2(&a, &b)` | | core 3.4 |
| `np.copysign(a, b)` | `rt::copysign(&a, &b)` | | core 3.4 |
| `np.nextafter(a, b)` | `rt::nextafter(&a, &b)` | different: free function only, trait not in prelude | core 3.4 |
| `np.logaddexp(a, b)` | `rt::log_add_exp(&a, &b)` | different: name | core 3.4 |

Device note: verify before omitting (`log_add_exp` has no test found).

#### 4.8 Missing elementwise (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.exp2`, `np.cbrt`, `np.deg2rad`, `np.rad2deg`, `np.fix`, `np.gcd`, `np.lcm`, `np.heaviside`, `np.sinc`, `np.i0`, `np.spacing`, `np.angle`, `np.bitwise_count` | (none) | not available: nearest `pow`, `sqrt`, arithmetic, `is_nan` + `r#where` | core 3.4 |
| `np.nan_to_num(a)` | (none) | not available: nearest `is_nan` + `r#where` + `clip` | core 3.4 |
| `np.fmax(a, b)`, `np.fmin(a, b)` | (none) | not available: nearest `maximum`/`minimum` (NaN-propagating) | core 3.4 |
| `np.float_power(a, b)` | `rt::pow(&a, &b)` | different: no distinct `float_power` | core 3.4 |

Device note: not applicable for the three not-available rows.

### 3.5 Reductions and scans (30)

#### 5.1 Basic reductions (9)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a.sum()` | `a.sum()`, `a.sum_all()` | different: undecorated form reduces all elements | core 3.5 / BC-16 |
| `a.sum(axis=-1)` | `a.sum_axes(-1)` | different | core 3.5 / BC-16 |
| `a.sum(axis=-1, keepdims=True)` | `a.sum_with_args((-1, true))` | different: `ReduceArgs` tuple | core 3.5 / BC-16 |
| `a.sum(dtype=...)` | `a.sum_with_dtype::<T>(...)` | RSTSR extra: accumulator dtype | core 3.5 / BC-16 |
| `a.prod()` | `a.prod()`, `a.prod_axes(..)`, `a.prod_all()` | different | core 3.5 / BC-16 |
| `a.mean()` | `a.mean()` | conditional: requires `Float` input | core 3.5 / BC-16 |
| `a.var(ddof=1)`, `a.std(ddof=1)` | `a.var()`, `a.std()`, `a.var_with_args(VarArgs)` | conditional: `Float` input; correction in `VarArgs` | core 3.5 / BC-16 |
| `a.min()`, `a.max()` | `a.min()`, `a.max()`, `a.min_axes(..)`, `a.max_axes(..)` | different | core 3.5 / BC-16 |
| `np.linalg.norm(a)` (vector) | `a.l2_norm()` | different: vector 2-norm only; matrix norms in `rt::linalg` | core 3.5 / BC-16 |

Device note: `Device coverage: some/mixed.` (CUDA entry rows declare skips for NaN arg reductions on non-contiguous operands and
gapped multi-axis reductions; details in API docs).

#### 5.2 Arg reductions (6)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a.argmin()` | `a.argmin()`, `a.argmin_axes(..)` | | core 3.5 / BC-16 |
| `a.argmax()` | `a.argmax()`, `a.argmax_axes(..)` | | core 3.5 / BC-16 |
| `np.nanargmin(a)` | `a.nanargmin()` | different: NaN-skipping | core 3.5 |
| `np.nanargmax(a)` | `a.nanargmax()` | different | core 3.5 |
| `np.unravel_index(np.argmin(a))` | `a.unraveled_argmin()` | RSTSR extra: coordinates instead of a flat index | core 3.5 |
| `np.unravel_index(np.argmax(a))` | `a.unraveled_argmax()` | RSTSR extra | core 3.5 |

Device note: `Device coverage: some/mixed.` (same declared CUDA skips as 5.1).

#### 5.3 Boolean reductions (3)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.all(a)` | `a.all()`, `a.all_axes(..)` | conditional: requires `Tensor<bool>` | core 3.5 / BC-16 |
| `np.any(a)` | `a.any()`, `a.any_axes(..)` | conditional: requires `Tensor<bool>` | core 3.5 / BC-16 |
| `np.count_nonzero(a)` | `a.count_nonzero()`, `a.count_nonzero_axes(..)` | different: all-element form returns `usize` | core 3.5 / BC-16 |

Device note: verify before omitting.

#### 5.4 Cumulative scans (2)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.cumsum(a)` | `a.cumulative_sum(axis)`, `a.cumulative_sum(None)` | different: `None` valid only for 1-D; input dtype kept | core 3.5 / BC-17 |
| `np.cumprod(a)` | `a.cumulative_prod(axis)` | different: same axis and dtype rule | core 3.5 / BC-17 |

Device note: verify before omitting.

#### 5.5 Custom folds (3)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `ufunc.reduce` (all elements) | `rt::reduce_all(f)` | RSTSR extra: user fold closure | core 3.5 |
| `ufunc.reduce` (axes) | `rt::reduce_axes(f, axes)` | RSTSR extra | core 3.5 |
| `ufunc.reduce` (with args) | `rt::reduce_with_args(f, args)` | RSTSR extra | core 3.5 |

Device note: verify before omitting.

#### 5.6 Missing reductions (2)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.nanmin`, `np.nanmax`, `np.nansum`, `np.nanmean`, `np.nanstd`, `np.nanvar`, `np.nanprod` | (none) | not available: nearest `is_nan` mask + `r#where`/`mask_select` | core 3.5 |
| `np.median`, `np.percentile`, `np.quantile`, `np.ptp`, `np.average` | (none) | not available: nearest `max - min`, sort + index, `mean` | core 3.5 |

Device note: not applicable.

#### 5.7 Tensor comparison (5)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.allclose(a, b)` | `a.allclose(&b, None)`, `rt::allclose(&a, &b, None)` | different: tolerances via `IsCloseArgs` | core 3.5 / BC-18 |
| `np.allclose(a, b, rtol, atol, equal_nan)` | `a.allclose(&b, (rtol, atol, equal_nan))` | different | core 3.5 / BC-18 |
| explicit all-element form | `a.allclose_all(&b, None)` | RSTSR extra | core 3.5 |
| `assert np.allclose(a, b)` | `allclose!(a, b, tol)` | RSTSR extra: asserting macro | core 3.5 |
| `np.isclose(a, b)` | (none) | not available: nearest `(a - b).abs() <= atol + rtol * b.abs()` | core 3.5 / BC-18 |

Device note: verify before omitting (`allclose` requires same dtype and device).

### 3.6 Sorting, searching, and set (16)

#### 6.1 Sorting (6)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.sort(a, axis)` | `a.sort(None)`, `a.sort((axis, descending, stable))` | different: `SortArgs` tuple; complex declined | core 3.6 / BC-19 |
| `np.argsort(a, axis)` | `a.argsort(None)`, `rt::argsort(&a, true)` | different: axis-local positions, `usize` | core 3.6 / BC-19 |
| `np.sort(a, kind=...)` | `a.sort_custom(cmp)` | different: no `kind=`; comparator form | core 3.6 |
| `np.argsort(a, kind=...)` | `a.argsort_custom(cmp)` | different | core 3.6 |
| `np.sort_complex(a)` | `a.sort_custom(ExtSortCmp)` | different: no dedicated name | core 3.6 |
| `a.sort()` in place | (none) | not available: reassign `a = a.sort(args)` | core 3.6 |

Device note: verify before omitting.

#### 6.2 Searching (3)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.searchsorted(a, v, side)` | `a.searchsorted(&v, None)`, `rt::searchsorted(&x1, &x2, args)` | different: `SearchSortedArgs`; scalar `x2` wrapped | core 3.6 / BC-19 |
| `np.nonzero(a)` | `a.nonzero()` | different: `Vec` of per-axis index tensors | core 3.6 / BC-19 |
| `np.diff(a, n, axis)` | `a.diff(-1, 1, None, None)`, `rt::diff(&x, axis, n, prepend, append)` | different: positional order | core 3.6 / BC-19 |

Device note: verify before omitting.

#### 6.3 Unique and set (5)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.unique(a)` | `a.unique_values()` | different: NaNs stay distinct; no `axis=`/`return_*` | core 3.6 / BC-19 |
| `np.unique(a, return_counts=True)` | `a.unique_counts()` | different: `UniqueCounts { values, counts }` | core 3.6 |
| `np.unique(a, return_inverse=True)` | `a.unique_inverse()` | different: `UniqueInverse { values, inverse_indices }` | core 3.6 |
| `np.unique(a, return_index=True, ...)` | `a.unique_all()` | different: `UniqueAll { values, indices, inverse_indices, counts }` | core 3.6 |
| `np.isin(a, b)` | `a.isin(&b, false)` | different: `invert` is positional | core 3.6 / BC-19 |

Device note: verify before omitting.

#### 6.4 Missing sorting and set (2)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.partition`, `np.argpartition`, `np.lexsort`, `np.msort` | (none) | not available: nearest `sort`/`argsort` with a comparator | core 3.6 |
| `np.intersect1d`, `np.union1d`, `np.setdiff1d`, `np.setxor1d`, `np.in1d` | (none) | not available: nearest `isin` + `unique_values` + `concat` | core 3.6 |

Device note: not applicable.

### 3.7 Iteration and mapping (16)

#### 7.1 Element iterators (6)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.nditer(a)` | `a.iter()`, `a.iter_f()` | RSTSR extra | core 3.7 / BC-20 |
| `np.nditer(a, order=...)` | `a.iter_with_order(TensorIterOrder)` | RSTSR extra | core 3.7 / BC-20 |
| `np.ndenumerate(a)` | `a.indexed_iter()`, `a.indexed_iter_with_order(..)` | RSTSR extra | core 3.7 / BC-20 |
| `a.flat` (mutable) | `a.iter_mut()`, `a.iter_mut_with_order(..)` | RSTSR extra | core 3.7 / BC-20 |
| mutable indexed iteration | `a.indexed_iter_mut()` | RSTSR extra | core 3.7 |
| iteration order values | `TensorIterOrder` (C/F/A/K/B; `RowMajor`/`ColMajor`) | RSTSR extra | core 3.7 |

Device note: verify before omitting.

#### 7.2 Axis iterators (3)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| slices along an axis | `a.axes_iter()`, `a.axes_iter_with_order(..)` | RSTSR extra: yields views | core 3.7 / BC-20 |
| mutable axis views | `a.axes_iter_mut()` | RSTSR extra | core 3.7 |
| indexed axis views | `a.indexed_axes_iter()` | RSTSR extra | core 3.7 |

Device note: verify before omitting.

#### 7.3 Mapping (7)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.vectorize(f)` | `a.map(f)` | RSTSR extra: `Fn(&T) -> TOut` | core 3.7 / BC-20 |
| `np.vectorize(f)` by value | `a.mapv(f)` | RSTSR extra: `Fn(T) -> TOut` | core 3.7 / BC-20; src: `map_elementwise.rs:404` |
| in-place mapping | `a.mapi(f)`, `a.mapvi(f)` | RSTSR extra | core 3.7 |
| binary mapping | `a.mapb(&b, f)`, `a.mapvb(&b, f)` | RSTSR extra: broadcasts operands | core 3.7 / BC-20 |
| non-`Send` closures | `a.map_fnmut(f)`, `a.mapv_fnmut(f)` | RSTSR extra: single-threaded | core 3.7 |
| fallible mapping | `a.map_f(f)`, `a.mapv_f(f)` | RSTSR extra | core 3.7 |
| `np.apply_along_axis(f, axis, a)` | (none) | not available: nearest `axes_iter()` + `map`/`mapv` | core 3.7 |

Device note: verify before omitting.

### 3.8 Ownership, views, and device conversion (25)

#### 8.1 View and owned types (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a.view()` | `a.view()` | RSTSR extra: `TensorView` | core 3.8 / BC-21 |
| mutable view | `a.view_mut()` | RSTSR extra: `TensorMut` | core 3.8 / BC-21 |
| view-or-owned | `a.into_cow()` | RSTSR extra: `TensorCow` | core 3.8 / BC-21 |
| ownership vocabulary | `Tensor`, `TensorView`, `TensorMut`, `TensorCow`, `TensorArc`, `TensorMutable` | RSTSR extra: type names | core 3.8 / BC-21 |

Device note: verify before omitting.

#### 8.2 Copy and ownership conversion (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a.copy()`, `np.copy(a)` | `a.to_owned()` | different: clone, no standalone `copy` function | core 3.8 / BC-21 |
| `np.asarray(a)` no-copy | `a.into_owned()` | different: moves or gathers visible elements | core 3.8 / BC-21 |
| copy keeping layout | `a.into_owned_keep_layout()` | RSTSR extra | core 3.8 |
| shared ownership | `a.into_shared()`, `a.into_shared_keep_layout()` | RSTSR extra: `TensorArc`, copy-on-write | core 3.8 |

Device note: verify before omitting.

#### 8.3 Raw buffers and host data (7)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a.ctypes.data` | `a.as_ptr()`, `a.as_mut_ptr()` | different: pointer includes the layout offset | core 3.8 / BC-21 |
| raw buffer access | `a.raw()`, `a.raw_mut()`, `a.data()`, `a.data_mut()` | RSTSR extra | core 3.8 |
| to raw buffer | `a.to_raw()`, `a.into_raw()` | different: 1-D only, `_f` twins | core 3.8 / BC-21 |
| `a.tolist()` | `a.to_vec()`, `a.into_vec()` | different: 1-D only | core 3.8 / BC-21 |
| `a.item()` | `a.to_scalar()`, `a.to_scalar_f()` | different: single element | core 3.8 |
| force mutable access | `a.force_mut()` | conditional: `unsafe` escape hatch | core 3.8 |
| storage raw parts | `Storage::into_raw_parts`, `DataOwned::into_raw` | RSTSR extra: module path only | core 3.8 |

Device note: `Device coverage: some/mixed.` (raw-buffer and host-data routes depend on the backend storage kind; details in API
docs).

#### 8.4 Device conversion and device types (6)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.asarray(a, device=...)` | `a.to_device(&dev)` | different: borrowing, copies to the target | core 3.8 / BC-22 |
| consuming device move | `a.into_device(&dev)` | different: consuming, owned result | core 3.8 / BC-22 |
| device change keeping representation | `a.change_device(&dev)` | different | core 3.8 / BC-22 |
| default CPU devices | `DeviceFaer`, `DeviceCpu`, `DeviceCpuSerial` | conditional: `DeviceCpu` alias depends on `faer_as_default` | core 3.8 / BC-22 |
| threaded CPU device | `DeviceCpuRayon` | conditional: `rayon` feature, module path | core 3.8 / BC-22 |
| BLAS and GPU devices | `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`, `DeviceKML`, `DeviceAccelerate`, `DeviceCuda`, `DeviceHip` | conditional: feature-gated; `DeviceBLAS` alias is mutually exclusive | core 3.8 / BC-22 |

Device note: `Device coverage: some/mixed.` (device types and conversion are inherently backend-dependent; details in API docs).

#### 8.5 Mutable and overwritable views (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| writable view | `rt::overwritable_convert(a)` | RSTSR extra | core 3.8 / BC-21 |
| writable view with order | `rt::overwritable_convert_with_order(a, order)` | RSTSR extra | core 3.8 |
| mutable view kinds | `TensorMutable::Owned`, `TensorMutable::Mut`, `TensorMutable::ToBeCloned` | RSTSR extra | core 3.8 |
| clone to mutable | `clone_to_mut` | RSTSR extra | core 3.8 |

Device note: verify before omitting.

### 3.9 Dtype, inspection, and printing (26)

#### 9.1 Dtype and casting (5)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a.dtype` | (none) | different: dtype is the generic parameter `T`; no runtime dtype method | core 3.9 / BC-06 |
| `a.astype(np.float32)` | `a.astype::<f32>()`, `rt::astype(&a)` | different: `TensorCow`; no `copy`/`order`/`casting` | core 3.9 / BC-23 |
| fallible cast | `a.astype_f::<f32>()` | RSTSR extra | core 3.9 |
| complex to real | `a.mapv(\|z\| z.real())` | different: `astype` declines complex to real | core 3.9 / BC-23 |
| element cast trait | `DTypeCastAPI::into_cast` | RSTSR extra: `rstsr-dtype-traits`, module path | core 3.9 / BC-23 |

Device note: verify before omitting.

#### 9.2 Shape and layout inspection (12)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a.shape` | `a.shape()` | | core 3.9 / BC-06 |
| `a.strides` | `a.stride()` | different: element strides, not bytes | core 3.9 / BC-06 |
| `a.ndim` | `a.ndim()` | | core 3.9 / BC-06 |
| `a.size` | `a.size()` | | core 3.9 / BC-06 |
| `a.flags.c_contiguous` | `a.c_contig()` | | core 3.9 / BC-06 |
| `a.flags.f_contiguous` | `a.f_contig()` | | core 3.9 / BC-06 |
| (no equivalent) | `a.c_prefer()` | RSTSR extra: strided continuity | core 3.9 / BC-06 |
| (no equivalent) | `a.f_prefer()` | RSTSR extra | core 3.9 / BC-06 |
| (no equivalent) | `a.offset()` | RSTSR extra: element offset | core 3.9 / BC-06 |
| (no equivalent) | `a.layout()` | RSTSR extra: full layout | core 3.9 / BC-06 |
| `a.shape[0]`, `a.shape[1]` (2-D) | `a.nrow()`, `a.ncol()` | RSTSR extra | core 3.9 |
| leading dimension | `a.ld_row()`, `a.ld_col()`, `a.ld(order)`, `a.testify_ld(order, operand)` | RSTSR extra: BLAS-style operands | core 3.9 |

Device note: verify before omitting.

#### 9.3 Printing (5)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `print(a)` | `println!("{a}")` | different: `Display`, elides large axes | core 3.9 / BC-25 |
| `print(a)` with layout | `println!("{a:?}")` | different: `Debug` adds layout, device, type | core 3.9 / BC-25 |
| formatted print | `println!("{a:8.3}")` | different: width and precision; verify | core 3.9 / BC-25 |
| exponential print | `println!("{a:e}")`, `println!("{a:E}")` | RSTSR extra: `LowerExp`/`UpperExp` | core 3.9 / BC-25 |
| print thresholds | `rstsr_core::format::format_tensor::MIN_PRINT`, `MAX_PRINT` | RSTSR extra: statics, not in prelude | core 3.9 / BC-25; src: `numpy_cheatsheet.rs:12` |

Device note: `Device coverage: some/mixed.` (formatting is device-provided through `DeviceFormatAPI`; details in API docs).

#### 9.4 Missing dtype helpers (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a.itemsize` | (none) | not available: use `core::mem::size_of::<T>()` | core 3.9 |
| `np.result_type`, `np.promote_types`, `np.can_cast`, `np.issubdtype` | (none) | not available: nearest `DTypePromoteAPI`/`DTypeCastAPI` in `rstsr-dtype-traits` | core 3.9 / BC-23 |
| `np.finfo`, `np.iinfo` | (none) | not available: use Rust numeric limits | core 3.9 |
| `type(a)` | `{a:?}` prints the concrete type | different: type-level dtype | core 3.9 / BC-06 |

Device note: not applicable for the not-available rows.

### 3.10 Core array-API linear algebra (12)

#### 10.1 Matrix product and transpose (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a @ b`, `np.matmul(a, b)` | `&a % &b`, `a.matmul(&b)`, `rt::matmul(&a, &b)` | different: `%` is matmul; stacked axes follow device order | core 3.10 / BC-24 |
| GEMM-style accumulate | `rt::matmul_from(...)` | RSTSR extra: `c = beta*c + alpha*(a@b)`; verify argument order | core 3.10 / BC-24 |
| `np.matmul(a, b, out=c)` | `rt::matmul_with_output(&a, &b, &mut c)` | different: writes into a caller buffer | core 3.10 / BC-24 |
| `np.matrix_transpose(a)` | `rt::matrix_transpose(&a)`, `a.into_matrix_transpose()` | different: view and consuming forms | core 3.10 / BC-24 |

Device note: `Device coverage: some/mixed.` (CUDA/HIP matmul dtype validation and error precedence, no batch-rank cap, `cross`
fallback, and negative-stride refusal differ from CPU; details in API docs).

#### 10.2 Contractions and trace (6)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.trace(a)` | `a.trace(())`, `rt::trace(&a, args)` | different: 0-d result; default axes follow device order | core 3.10 / BC-24 |
| `np.trace(a, dtype=...)` | `a.trace_with_dtype::<T>(args)` | RSTSR extra | core 3.10 |
| `np.outer(a, b)` | `rt::outer(&a, &b)` | different: both operands must be 1-D | core 3.10 / BC-24 |
| `np.tensordot(a, b, axes)` | `rt::tensordot(&a, &b, axes)` | different: bare `[0, 1]` means the same axes on both sides | core 3.10 / BC-24 |
| `np.cross(a, b, axisa, axisb, axisc)` | `rt::cross(&a, &b, axis)` | different: one shared axis of size 3 | core 3.10 / BC-24 |
| `np.vdot(a, b)`, `np.inner(a, b)` | `rt::vecdot(&a, &b, axis)` | different: conjugate contraction along a named axis | core 3.10 / BC-24 |

Subgroup note: `ext_matmul`, `ext_outer`, `ext_tensordot`, `ext_cross`, `ext_vecdot`, and the `*_from` forms fold into the rows
above as variants; keep them out of separate rows.

Device note: `Device coverage: some/mixed.` (same CUDA/HIP matmul and `cross` behavior as 10.1).

#### 10.3 Norm boundary (1)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.linalg.norm(a)` (matrix) | `rt::linalg::matrix_norm`, `rt::linalg::vector_norm` | different: core `l2_norm` is the vector 2-norm only | core 3.10 / BC-16; linalg 4.5 |

Device note: see 12.5.

#### 10.4 Missing contractions (1)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.kron(a, b)`, `np.dot(a, b)`, `np.inner(a, b)` | (none) | not available: nearest `tensordot`, `matmul`, `vecdot` | core 3.10 |

Device note: not applicable.

### 3.11 Einsum (separate concise group, 4)

#### 11.1 TBLIS einsum and tensordot (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.einsum("ij,jk->ik", a, b)` | `rt::tblis::einsum("ij,jk->ik", [&a, &b], true, None)` | conditional: `tblis` feature plus a user-built TBLIS library; operands as one list | linalg 4.x / C19; src: `einsum_impl.rs:65` |
| fallible einsum | `rt::tblis::einsum_f("ij,jk->ik", [&a, &b], true, None)` | different: the plain form panics | linalg C19; src: `einsum_impl.rs:202` |
| `np.einsum(..., out=c)` | `rt::tblis::einsum_with_output(subscripts, operands, optimize, memory_limit, c)` | different: returns `Result<()>` | linalg C19; src: `einsum_impl.rs:81` |
| `np.tensordot(a, b, axes)` (TBLIS path) | `rt::tblis::tensordot(&a, &b, axes)` | conditional: TBLIS conversion to einsum; core `rt::tensordot` is the native path | linalg C19 |

Subgroup note: negative-stride operands are refused by the descriptor path, with no dedicated materialization; entries normally
return `UnImplemented`. Keep this as one line linking to API docs.

Device note: `Device coverage: some/mixed.` (TBLIS plugin only; not on `DeviceCpuSerial`, CUDA, or HIP; details in API docs).

### 3.12 Dense linear algebra (53)

Group note: one `Device coverage: some/mixed.` line at group level, with details linked to API docs. No per-row backend tags.
Subgroups 12.6 and 12.7 carry the same note because their availability is narrower.

#### 12.1 Hermitian eigen (5)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.linalg.eigh(a)` | `rt::linalg::eigh(&a)` | different: default uplo follows device order | linalg 4.1 / C01 |
| `scipy.linalg.eigh(a, lower=False)` | `rt::linalg::eigh((&a, Upper))` | different | linalg 4.1 / C01 |
| `scipy.linalg.eigh(a, b, type=...)` | `rt::linalg::eigh((&a, &b, uplo, type))` | conditional: generalized tuple | linalg 4.1 / C01 |
| `np.linalg.eigvalsh(a)` | `rt::linalg::eigvalsh(&a)`, `rt::linalg::eigvalsh((&a, uplo))` | different | linalg 4.1 / C01 |
| `scipy.linalg.eigh(a, b, eigvals_only=True)` | `rt::linalg::eigvalsh((&a, &b, ...))` | conditional: generalized form is narrower than `eigh` | linalg 4.1 / C01 |

#### 12.2 General eigen (6)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.linalg.eig(a)` | `rt::linalg::eig(&a)` | different: always complex, unsorted | linalg 4.2 / C02 |
| `scipy.linalg.eig(a, left=True)` | `rt::linalg::eig((&a, EigSide::Left))` | conditional | linalg 4.2 / C02 |
| `scipy.linalg.eig(a, b)` | `rt::linalg::eig((&a, &b, side))` | conditional | linalg 4.2 / C02 |
| `np.linalg.eigvals(a)` | `rt::linalg::eigvals(&a)` | different: returns the tensor directly | linalg 4.2 / C02 |
| `scipy.linalg.eigvals(a, b)` | `rt::linalg::eigvals((&a, &b))` | conditional | linalg 4.2 / C02 |
| homogeneous eigenproblem | `rt::linalg::eigvals((&a, Homogeneous))` | conditional | linalg 4.2 / C02 |

#### 12.3 Cholesky, QR, SVD (8)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.linalg.cholesky(a)` | `rt::linalg::cholesky(&a)` | different: default `Lower`; SciPy defaults to upper | linalg 4.3 / C03 |
| `scipy.linalg.cholesky(a, lower=False)` | `rt::linalg::cholesky((&a, Upper))` | different | linalg 4.3 / C03 |
| `scipy.linalg.cho_factor(a)` | `rt::linalg::cho_factor((&a, Lower))` | conditional: returns `ChoFactorResult` | linalg 4.3 / C04 |
| `scipy.linalg.cho_solve((c, lower), b)` | `rt::linalg::cho_solve(((&c, Lower), &b))` | conditional | linalg 4.3 / C04 |
| `np.linalg.qr(a)` (reduced) | `rt::linalg::qr(&a)` | different: RSTSR default is `Reduced` | linalg 4.3 / C05 |
| `scipy.linalg.qr(a, mode="full")` | `rt::linalg::qr((&a, QrMode::Complete))` | different | linalg 4.3 / C05 |
| `np.linalg.svd(a)`, `np.linalg.svd(a, full_matrices=False)` | `rt::linalg::svd(&a)`, `rt::linalg::svd((&a, false))` | different: `SVDResult` converts to `(u, s, vt)` | linalg 4.3 / C06 |
| `np.linalg.svdvals(a)` | `rt::linalg::svdvals(&a)` | | linalg 4.3 / C06 |

#### 12.4 Solvers, inverse, pseudoinverse (7)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.linalg.solve(a, b)` | `rt::linalg::solve_general((&a, &b))` | different: `A` first, no structure detection | linalg 4.4 / C07 |
| `scipy.linalg.solve_triangular(a, b, lower=True)` | `rt::linalg::solve_triangular((&a, &b, Lower))` | different: default `Lower`; no `trans`/`unit_diagonal` | linalg 4.4 / C07 |
| `scipy.linalg.solve(a, b, assume_a="sym")` | `rt::linalg::solve_symmetric((&a, &b, hermi, uplo))` | conditional | linalg 4.4 / C07 |
| `np.linalg.inv(a)` | `rt::linalg::inv(&a)` | | linalg 4.4 / C08 |
| `scipy.linalg.inv(a, overwrite_a=True)` | `rt::linalg::inv(a.view_mut())` | conditional: in-place writeback | linalg 4.4 / C08 |
| `np.linalg.pinv(a)` | `rt::linalg::pinv(&a).pinv` | different: returns `PinvResult { pinv, rank }` | linalg 4.4 / C09 |
| `scipy.linalg.pinv(a, atol=..., rtol=...)` | `rt::linalg::pinv((&a, atol, rtol))` | different: tolerance forms vary; verify | linalg 4.4 / C09 |

#### 12.5 Determinant, rank, power, norms (6)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.linalg.det(a)` | `rt::linalg::det(&a)` | conditional: singular handling differs by backend | linalg 4.5 / C10 |
| `np.linalg.slogdet(a)` | `rt::linalg::slogdet(&a)` | different: `SLogDetResult { sign, logabsdet }` | linalg 4.5 / C10 |
| `np.linalg.matrix_power(a, n)` | `rt::linalg::matrix_power((&a, n))` | different: negative `n` inverts | linalg 4.5 / C11 |
| `np.linalg.matrix_rank(a, rtol=...)` | `rt::linalg::matrix_rank(&a)`, `rt::linalg::matrix_rank((&a, rtol))` | different: default `rtol = max(M,N)*eps` | linalg 4.5 / C11 |
| `np.linalg.matrix_norm(a, ord)` | `rt::linalg::matrix_norm((&a, ord))` | different: last two axes only; `"inf"` string rejected | linalg 4.5 / C12 |
| `np.linalg.norm(a, ord)` (vector) | `rt::linalg::vector_norm((&a, ord))` | different: any real `p`; `NormOrd` | linalg 4.5 / C12 |

#### 12.6 LU, LDL, Schur, least squares (6)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `scipy.linalg.lu(a)` | `rt::linalg::lu(&a)`, `rt::linalg::lu((&a, true))` | conditional: `LuResult { p, l, u }`; `p` is 0-based indices | linalg 4.6 / C13 |
| `scipy.linalg.lu_factor(a)` | `rt::linalg::lu_factor(&a)` | conditional: `LuFactorResult { lu, piv }` | linalg 4.6 / C13 |
| `scipy.linalg.lu_solve((lu, piv), b)` | `rt::linalg::lu_solve(((&lu, &piv), &b))` | conditional | linalg 4.6 / C13 |
| `scipy.linalg.ldl(a)` | `rt::linalg::ldl(&a)`, `rt::linalg::ldl((&a, false))` | conditional: `LdlResult { lu, d, perm }` | linalg 4.6 / secondary |
| `scipy.linalg.schur(a)` | `rt::linalg::schur(&a)` | conditional: `SchurResult { t, z, sdim }` | linalg 4.6 / secondary |
| `np.linalg.lstsq(a, b, rcond=...)` | `rt::linalg::lstsq((&a, &b))`, `rt::linalg::lstsq((&a, &b, rcond))` | conditional: `LstsqResult` tuple order | linalg 4.6 / C14 |

Device note: `Device coverage: some/mixed.` (this subgroup is narrower than 12.1-12.5; details in API docs).

#### 12.7 Matrix functions (11)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `scipy.linalg.sqrtm(a)` | `rt::linalg::sqrtm(&a)` | conditional: `MatrixFunctionResult` | linalg 4.7 / C15 |
| `scipy.linalg.logm(a)` | `rt::linalg::logm(&a)` | conditional | linalg 4.7 / C15 |
| `scipy.linalg.funm(a, f)` | `rt::linalg::funm((&a, f))` | conditional | linalg 4.7 / C15 |
| `scipy.linalg.fractional_matrix_power(a, p)` | `rt::linalg::fractional_matrix_power((&a, p))` | conditional | linalg 4.7 / C15 |
| `scipy.linalg.expm(a)` | `rt::linalg::expm(&a)` | conditional: plain tensor | linalg 4.7 / C15 |
| `scipy.linalg.cosm(a)` | `rt::linalg::cosm(&a)` | conditional | linalg 4.7 / C15 |
| `scipy.linalg.sinm(a)` | `rt::linalg::sinm(&a)` | conditional | linalg 4.7 / C15 |
| `scipy.linalg.tanm(a)` | `rt::linalg::tanm(&a)` | conditional | linalg 4.7 / C15 |
| `scipy.linalg.coshm(a)` | `rt::linalg::coshm(&a)` | conditional | linalg 4.7 / C15 |
| `scipy.linalg.sinhm(a)` | `rt::linalg::sinhm(&a)` | conditional | linalg 4.7 / C15 |
| `scipy.linalg.tanhm(a)` | `rt::linalg::tanhm(&a)` | conditional | linalg 4.7 / C15 |

Device note: `Device coverage: some/mixed.` (narrower than 12.1-12.5; details in API docs).

#### 12.8 Builders (2)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| (no NumPy/SciPy equivalent) | `rt::linalg::EighArgs` builder with `eigh`/`eigvalsh` | conditional: `eigvals_only` must match the function; subsets always refused | linalg 4.x / C16 |
| (no NumPy/SciPy equivalent) | `rt::linalg::SVDArgs` builder with `svd`/`svdvals` | conditional: `full_matrices` required for `svd`, `None` for `svdvals` | linalg 4.x / C16 |

Device note: `Device coverage: some/mixed.` (builders are not available on every backend; details in API docs).

#### 12.9 Result structs (2)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| tuple returns | `EighResult`, `SVDResult`, `QrResult`, `LuResult`, `LuFactorResult`, `ChoFactorResult`, `LdlResult`, `SchurResult`, `LstsqResult`, `SLogDetResult`, `PinvResult` | different: structs convert to tuples with `.into()` | linalg 3.1 |
| matrix-function result arms | `MatrixFunctionResult::into_real()`, `into_complex()` | different: `into_real` errors on the complex arm | linalg 4.7 |

Device note: not applicable.

### 3.13 Miscellaneous and optional surfaces (14)

#### 13.1 `rt::sci` (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `scipy.spatial.distance.cdist(xa, xb, metric)` | `rt::sci::cdist((&xa, &xb, metric))` | conditional: `sci` feature, CPU only, 2-D inputs, metric subset | linalg C17 |
| fallible cdist | `rt::sci::cdist_f((&xa, &xb, metric))` | RSTSR extra | linalg C17 |
| `scipy.integrate.lebedev_rule(n)` | `rt::sci::lebedev_rule(n, &device)` | different: `n` is the order, not the degree; `LebedevQuad` layout differs | linalg C18; src: `lebedev.rs:75` |
| (no SciPy equivalent) | `rt::sci::lebedev_rule_from_degree(deg, &device)` | RSTSR extra | linalg C18 |

Device note: `Device coverage: some/mixed.` (CPU devices only; details in API docs).

#### 13.2 `rt::dlpack` (3)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.from_dlpack(capsule)` | `rt::dlpack` import (raw `DlpackExport`/`DLManagedTensor` handles) | conditional: `dlpack` feature, CPU only, host boxes the capsule | linalg C20 |
| `a.__dlpack__()` | `rt::dlpack` export | conditional: DLPack 1.0 export subset | linalg C20 |
| mutating an imported tensor | `force_mut` on imported tensors | conditional: `unsafe` escape hatch | linalg C20 |

Device note: `Device coverage: some/mixed.` (CPU only; details in API docs).

#### 13.3 Core extensions without a NumPy counterpart (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| (no equivalent) | `rt::pack_tri(a, uplo)`, `rt::pack_tril(a)`, `rt::pack_triu(a)` | RSTSR extra: LAPACK-style packing | core 3.2 |
| (no equivalent) | `rt::unpack_tri(a, uplo, symm)`, `rt::unpack_tril(a, symm)`, `rt::unpack_triu(a, symm)` | RSTSR extra | core 3.2 |
| (no equivalent) | `a.unraveled_argmin()`, `a.unraveled_argmax()` | RSTSR extra: coordinate-returning arg reductions | core 3.5 |
| (no equivalent) | `_all`, `_with_args`, `_with_dtype`, `_with_output` conventions | RSTSR extra: argument-group and accumulator-dtype conventions | core 3.11 |

Device note: verify before omitting.

#### 13.4 Device-specific extras (3)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| (no equivalent) | `rt::cuda::*`, `rt::hip::*` namespaces | conditional: device-crate APIs | core 3.8; linalg 3.2 |
| (no equivalent) | `LinalgPoison`, `poisoned`, `poisoned_f` | conditional: CUDA/HIP linalg error policy | linalg 3.2 |
| (no equivalent) | `CudaRuntimeFlags`, `default_flags`, `set_default_flags` | conditional: CUDA runtime flags | linalg 3.2 |

Device note: `Device coverage: some/mixed.` (device-crate surfaces; details in API docs).

## 4. Rows needing focused semantic verification during implementation

Review tasks for the drafting and review stages. They are not maintainer design decisions and not runtime fixes.

1. **`fromfunction` composition (1.5).** Confirm that `rt::arange((n, &device)).into_shape(shape).mapv(f)` compiles for the intended
   element type, and decide whether an index-based variant (`meshgrid` + `mapb`, or `indexed_iter`) is worth showing. Mark the
   chosen form in the row; do not invent an index-based call.
2. **`frombuffer` equivalent (1.1).** Confirm `rt::asarray((&v, [n], &device))` for a typed slice, and state that byte
   reinterpretation is the caller's responsibility.
3. **Unary method spellings (4.3).** Confirm method availability per name against the prelude trait list, especially
   `expm1`, `log1p`, `square`, `trunc`, `sign`, `signbit`, and the `asin`/`acos`/`atan`/`asinh`/`acosh`/`atanh` spellings.
4. **`matmul_from` argument order (10.1).** Confirm the exact parameter order before writing the cell.
5. **`pinv` return field (12.4).** Confirm `.pinv` and `.rank` field names and whether `PinvResult` can be named from
   `rt::linalg`; keep the cell to `.pinv` if the type is not nameable.
6. **Norm arguments (12.5).** Confirm accepted `ord` values and the `NormOrd` spelling for infinity, and that the string `"inf"`
   is rejected.
7. **Builder forms (12.8).** Confirm `EighArgs`/`SVDArgs` method names and the `full_matrices` requirement for `svd` versus
   `svdvals`.
8. **Device coverage notes.** For every subgroup marked `verify before omitting`, confirm against entry-row test sources before
   dropping the note; do not infer uniformity from preludes.
9. **`tril`/`triu` ownership behavior (1.4).** Confirm the in-place masking for owned input versus copy for borrowed input.
10. **Printing thresholds (9.3).** Confirm the static path and that `{a:8.3}` precision formatting behaves as documented.
11. **`allclose` tolerance forms (5.7).** Confirm the accepted `IsCloseArgs` shapes and defaults.
12. **`cdist` and `lebedev_rule` argument forms (13.1).** Confirm the exact tuple form for `cdist` and the order range for
    `lebedev_rule`.

## 5. Suggested writing splits

Draft in disjoint fragment files under a trajectory working directory, then assemble. One integrator writes the final English
page and the zh-hans counterpart so that shared headings, links, and ordering stay consistent.

| Fragment | Groups | Rows | Notes |
| --- | --- | --- | --- |
| `frag-00-intro.md` | intro, assumptions, surprises, legend, TOC skeleton | 0 | Integrator-owned; other fragments must not edit it |
| `frag-01-creation.md` | 1.1-1.5 | 28 | Includes the two verification rows |
| `frag-02-indexing.md` | 2.1-2.5 | 32 | |
| `frag-03-shape.md` | 3.1-3.6 | 42 | |
| `frag-04a-elementwise-arith.md` | 4.1, 4.2, 4.4-4.8 | 39 | Arithmetic, promotion, comparison, selection, bitwise, two-argument, missing |
| `frag-04b-unary.md` | 4.3 | 37 | Mechanical rows; verify spellings first |
| `frag-05-reductions.md` | 5.1-5.7 | 30 | |
| `frag-06-sorting-set.md` | 6.1-6.4 | 16 | |
| `frag-07-iteration.md` | 7.1-7.3 | 16 | |
| `frag-08-ownership-device.md` | 8.1-8.5 | 25 | |
| `frag-09-dtype-inspect.md` | 9.1-9.4 | 26 | |
| `frag-10-core-linalg.md` | 10.1-10.4 | 12 | |
| `frag-11-einsum.md` | 11.1 | 4 | Keep concise |
| `frag-12a-linalg-eigen-svd.md` | 12.1-12.3 | 19 | |
| `frag-12b-linalg-solvers-norms.md` | 12.4, 12.5, 12.9 | 15 | |
| `frag-12c-linalg-lu-matrixfn.md` | 12.6-12.8 | 19 | |
| `frag-13-misc.md` | 13.1-13.4 | 14 | Optional surfaces |

Rules for parallel drafting: one writer per fragment file, no cross-fragment edits, each fragment carries its own subgroup
headings and device notes, and each writer records any new verification item in a `verify` note at the end of the fragment rather
than editing this outline. The integrator resolves link targets, deduplicates cross-references, and writes EN and ZH together.

## 6. Old content and listings

| Old element | Recommendation | Reason |
| --- | --- | --- |
| `example_print_set_max_print` anchor | relocate | Keep the executable snippet behind a link from the printing rows; the table cell stays one line |
| `example_asarray_nested` anchor | drop or replace | It demonstrates an unwanted 1-D result for nested `Vec<Vec<_>>`; replace with the `tensor_from_nested!` row plus the flatten workaround if the maintainer wants one |
| `example_asarray_nested_flatten` anchor | retain as optional | Useful only if the nested-list row keeps a workaround note |
| `example_reshape_order_f_01`, `example_reshape_order_f_02` anchors | relocate | Order-F reshaping is covered by the `to_layout` row; keep one anchor behind a link if executable evidence is wanted |
| `example_blas_dgemm` anchor | drop | It uses `rstsr_blas_traits` directly on `DeviceOpenBLAS`, which is outside a `rt::` migration table and outside the new page's scope |
| Inline `rust` and `toml` fences | drop, except one device-construction snippet | Table-first page; device construction belongs in the assumptions block or a link |
| Old "Operation Coverage and Current Capabilities" section | drop | Its content is replaced by the group tables and API links |
| Old extension rows (`a.offset()`, `a.layout()`, `a.c_prefer()`, `a.f_prefer()`) | retain as rows | They move into 9.2 as RSTSR extras |
| Old footnote prose (stride units, pointer offset, strided continuity) | relocate | Keep the facts in API docs; a one-line caveat in the relevant cell is enough |

Listing-file note: any anchor dropped from the page should be removed from
`book/listings/features-default/tests/numpy_cheatsheet.rs` in the same change, or the listing keeps an unused anchor. That is an
implementation decision for the integrator, not a design decision.

## 7. Counts and open questions

Row counts per group: Creation 28, Indexing and assignment 32, Shape/layout/broadcasting 42, Elementwise 76, Reductions and scans
30, Sorting/searching/set 16, Iteration and mapping 16, Ownership/views/device 25, Dtype/inspection/printing 26, Core array-API
linalg 12, Einsum 4, Dense linalg 53, Miscellaneous 14. Total 374 rows across 65 subgroups.

Unresolved mapping questions that need maintainer input: none identified. The remaining uncertainties are code facts and are
listed as review tasks in §4.

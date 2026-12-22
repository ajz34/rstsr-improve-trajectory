# Fragment 07: Iteration and mapping (16 rows)

Internal draft fragment for the comprehensive cheatsheet, drafted from [CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) 3.7.
Columns: `NumPy/SciPy | RSTSR | Status | Ref`. `Ref` is internal only and must be stripped from the public page.
Rows: 16 (7.1 six, 7.2 three, 7.3 seven).

## 7.1 Element iterators (6)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.nditer(a)` | `a.iter()`, `a.iter_f()` | RSTSR extra: yields `&T` in device default order; `iter_f` returns `rt::Result` | core 3.7 / BC-20; src: `iterator_elem.rs:151`, `:81` |
| `np.nditer(a, order=...)` | `a.iter_with_order(TensorIterOrder::C)`, `a.iter_with_order_f(..)` | RSTSR extra: explicit traversal order | core 3.7 / BC-20; src: `iterator_elem.rs:77`, `:67` |
| `np.ndenumerate(a)` | `a.indexed_iter()`, `a.indexed_iter_with_order(TensorIterOrder::C)` | RSTSR extra: yields `(index, &T)`; `_with_order` accepts `C` or `F` only | core 3.7 / BC-20; src: `iterator_elem.rs:472`, `:426`, `:431` |
| `a.flat` (mutable) | `a.iter_mut()`, `a.iter_mut_with_order(..)` | RSTSR extra: `&mut self` on owned tensors, consumes a `TensorMut`<br/>rejects broadcast layouts | core 3.7 / BC-20; src: `iterator_elem.rs:354`, `:620`, `:297` |
| mutable indexed iteration | `a.indexed_iter_mut()`, `a.indexed_iter_mut_with_order(..)` | RSTSR extra: yields `(index, &mut T)`; `_with_order` accepts `C` or `F` only | core 3.7; src: `iterator_elem.rs:598`, `:626`, `:562` |
| iteration order values | `TensorIterOrder::{C, F, A, K, G, B}` | RSTSR extra: policy enum; `RowMajor`/`ColMajor` are `FlagOrder` device-order constants, not iterator orders | core 3.7; src: `rstsr-common/src/flags.rs:75`, `:53` |

Device note: `Device coverage: some/mixed.` (element iterators are bounded on `B: DeviceAPI<T, Raw = Vec<T>>`, that is host-buffer devices; details in API docs).

Subgroup note: owned, arc, and cow tensors expose direct `iter`/`indexed_iter`/`iter_mut` forms equal to the view route; the iterator borrows the data owner and cannot outlive it.

## 7.2 Axis iterators (3)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| slices along an axis | `a.axes_iter(0)`, `a.axes_iter([0, 1])`<br/>`a.axes_iter_with_order(axes, order)` | RSTSR extra: `axes` is required; yields `TensorView` with the iterated axes removed<br/>`()` yields one whole-tensor view | core 3.7 / BC-20; src: `iterator_axes.rs:285`, `:182` |
| mutable axis views | `a.axes_iter_mut(0)`, `a.axes_iter_mut_with_order(axes, order)` | RSTSR extra: `&mut self` on owned tensors, consumes a `TensorMut` | core 3.7; src: `iterator_axes.rs:586`, `:1032` |
| indexed axis views | `a.indexed_axes_iter(0)`, `a.indexed_axes_iter_with_order(axes, order)` | RSTSR extra: yields `(position, view)`; `_with_order` accepts `C` or `F` only | core 3.7; src: `iterator_axes.rs:796`, `:783`, `:698` |

Device note: `Device coverage: some/mixed.` (axis iterators carry the same `Raw = Vec<T>` bound as element iterators; details in API docs).

Subgroup note: `a.indexed_axes_iter_mut(axes)` is also available; every form has an `_f` twin. `axes_iter*` is unsupported on ManuallyDrop-backed views, for example views from `asarray` over a raw slice.

## 7.3 Mapping (7)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.vectorize(f)` | `a.map(f)` | RSTSR extra: `Fn(&T) -> TOut + Send + Sync`, new tensor of the closure's dtype | core 3.7 / BC-20; src: `map_elementwise.rs:365`, `:297` |
| `np.vectorize(f)` by value | `a.mapv(f)` | RSTSR extra: `Fn(T) -> TOut + Send + Sync`, needs `T: Clone` | core 3.7 / BC-20; src: `map_elementwise.rs:404` |
| in-place mapping | `a.mapi(f)`, `a.mapvi(f)` | RSTSR extra: `&mut self`, returns `()`; `Fn(&mut T)` and `Fn(T) -> T`<br/>rejects broadcast layouts | core 3.7; src: `map_elementwise.rs:458`, `:483`, `:421` |
| binary mapping | `a.mapb(&b, f)`, `a.mapvb(&b, f)` | RSTSR extra: broadcasts operands, same device required | core 3.7 / BC-20; src: `map_elementwise.rs:550`, `:590`, `:519` |
| non-`Send` closures | `a.map_fnmut(f)`, `a.mapv_fnmut(f)` | RSTSR extra: `FnMut`, documented as single-threaded devices only | core 3.7; src: `map_elementwise.rs:53`, `:81` |
| fallible mapping | `a.map_f(f)`, `a.mapv_f(f)` | RSTSR extra: return `rt::Result` | core 3.7; src: `map_elementwise.rs:297`, `:375` |
| `np.apply_along_axis(f, axis, a)` | (none) | not available: nearest `a.axes_iter(axis)` with `map`/`mapv` | core 3.7 |

Device note: `Device coverage: some/mixed.` (closure-mapping kernels are implemented for host CPU devices; no GPU implementation was found; details in API docs).

Subgroup note: `_fnmut` twins also exist for `mapi`, `mapvi`, `mapb`, and `mapvb`; every row has an `_f` twin.

## Group link

> Iteration and mapping: signatures and variants in rustdoc for `TensorAny::map*`, `TensorView::iter*`, and `TensorView::axes_iter*`; traversal order in `order_semantics`.

## Verify notes

1. `axes_iter` takes an `axes` argument: the outline's `a.axes_iter()` and `a.axes_iter_with_order(..)` were corrected to `a.axes_iter(0)` / `a.axes_iter([0, 1])` / `a.axes_iter_with_order(axes, order)`. Accepted forms are a single axis, a sequence of axes, or an empty sequence (`iterator_axes.rs:98`, `:206`, `:233`).
2. `indexed_iter_with_order`, `indexed_iter_mut_with_order`, and `indexed_axes_iter_with_order` reject every order except `TensorIterOrder::C` and `TensorIterOrder::F` (`iterator_elem.rs:431`, `:562`; `iterator_axes.rs:698`). Plain `iter_with_order` has no such restriction.
3. `mapi`/`mapvi` take `Fn(&mut T)` and `Fn(T) -> T` with `Send + Sync`, not `FnMut` (`map_elementwise.rs:415`, `:468`); the inventory note "in-place `FnMut(&mut T)`" is wrong for the non-`_fnmut` forms.
4. `map`/`mapv` require `Send + Sync` closures; `_fnmut` forms take `FnMut` and their docstrings say single-threaded devices only (`map_elementwise.rs:44`, `:72`).
5. `TensorIterOrder` has six variants `C`, `F`, `A`, `K`, `G`, `B` (`rstsr-common/src/flags.rs:75`); the outline's "C/F/A/K/B" omitted `G`, and `RowMajor`/`ColMajor` are `FlagOrder` constants (`flags.rs:53`), not `TensorIterOrder` aliases.
6. Device notes for 7.1, 7.2, and 7.3 were changed from "verify before omitting" to `Device coverage: some/mixed.` on source evidence: iterator impls require `B: DeviceAPI<T, Raw = Vec<T>>` (`iterator_elem.rs:65`, `:424`, `:555`; `iterator_axes.rs:96`, `:461`, `:684`), and no `Op_MutA_RefB_API` / `Op_MutC_RefA_RefB_API` / `Op_MutA_API` impl exists under `crates-device/` (closure kernels are implemented for `DeviceCpuSerial` and the rayon auto-impl devices). Nothing was executed; this is a source-bound reading, not a runtime check.
7. `np.apply_along_axis` has no counterpart in `rstsr-core` or the facade (searched `rstsr-core/src` and `rstsr/src`).

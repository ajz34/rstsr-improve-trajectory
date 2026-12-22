# Fragment 05: Reductions and scans (30 rows)

Source: [CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) §3.5, subgroups 5.1 to 5.7. Design:
[CHEATSHEET-REDESIGN.md](../CHEATSHEET-REDESIGN.md). `Ref` is INTERNAL ONLY and must be stripped from public book tables. `src:` marks a
spot check against current RSTSR source (`/home/a/rstsr_pack/rstsr`, workspace version 0.11.0-alpha.1). Unless a path is absolute, `src:`
paths are relative to `rstsr-core/src/`.

#### 5.1 Basic reductions (9)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a.sum()` | `a.sum()`, `a.sum_all()` | different: undecorated form reduces all elements to a scalar | core 3.5 / BC-16; src: `tensor/reduction.rs:580-695, 765` |
| `a.sum(axis=-1)` | `a.sum_axes(-1)` | different | core 3.5 / BC-16; src: `tensor/reduction.rs:591-633, 765` |
| `a.sum(axis=-1, keepdims=True)` | `a.sum_with_args((-1, true))` | different: `ReduceArgs` tuple `(axes, keepdims)` | core 3.5 / BC-16; src: `tensor/reduction.rs:161-260, 701-760` |
| `a.sum(dtype=...)` | `a.sum_with_dtype::<T>(args)` | RSTSR extra: accumulator dtype | core 3.5 / BC-16; src: `tensor/reduction.rs:785-957` |
| `a.prod()` | `a.prod()`, `a.prod_axes(-1)`, `a.prod_all()` | different | core 3.5 / BC-16; src: `tensor/reduction.rs:768` |
| `a.mean()` | `a.mean()`, `a.mean_axes(-1)` | conditional: float or complex input; integers do not promote | core 3.5 / BC-16; src: `tensor/reduction.rs:769`; `device_cpu_serial/reduction.rs:152-186` |
| `a.var(ddof=1)`, `a.std(ddof=1)` | `a.var()`, `a.std()`,<br/>`a.var_with_args(VarArgs { correction: Some(1.0), ..Default::default() })` | conditional: float or complex input; `correction` in `VarArgs`; result is the real type | core 3.5 / BC-16; src: `tensor/reduction.rs:370-428, 770-771, 1083-1281`; `device_cpu_serial/reduction.rs:188-310` |
| `a.min()`, `a.max()` | `a.min()`, `a.max()`, `a.min_axes(-1)`, `a.max_axes(-1)` | different | core 3.5 / BC-16; src: `tensor/reduction.rs:766-767` |
| `np.linalg.norm(a)` (vector) | `a.l2_norm()`, `a.l2_norm_axes(-1)` | different: vector 2-norm only; matrix norms in `rt::linalg` | core 3.5 / BC-16; src: `tensor/reduction.rs:772`; `device_cpu_serial/reduction.rs:312-345` |

Device note: `Device coverage: some/mixed.` (CUDA entry rows declare skips for NaN arg reductions on non-contiguous operands and gapped
multi-axis reductions; details in API docs).

#### 5.2 Arg reductions (6)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a.argmin()` | `a.argmin()`, `a.argmin_axes(-1)` | | core 3.5 / BC-16; src: `tensor/reduction.rs:773`; `device_cpu_serial/reduction.rs:347-368` |
| `a.argmax()` | `a.argmax()`, `a.argmax_axes(-1)` | | core 3.5 / BC-16; src: `tensor/reduction.rs:774`; `device_cpu_serial/reduction.rs:370-391` |
| `np.nanargmin(a)` | `a.nanargmin()`, `a.nanargmin_axes(-1)` | direct: NaN-skipping; all-NaN input raises | core 3.5; src: `tensor/reduction.rs:80-83, 775`; `device_cpu_serial/reduction.rs:393-414` |
| `np.nanargmax(a)` | `a.nanargmax()`, `a.nanargmax_axes(-1)` | direct: NaN-skipping; all-NaN input raises | core 3.5; src: `tensor/reduction.rs:80-83, 776`; `device_cpu_serial/reduction.rs:416-437` |
| `np.unravel_index(np.argmin(a))` | `a.unraveled_argmin()`,<br/>`a.unraveled_argmin_axes(-1)` | RSTSR extra: all-element form returns a host coordinate; `_axes` returns one `usize` tensor per reduced axis | core 3.5; src: `tensor/reduction.rs:37-59, 2069-2255` |
| `np.unravel_index(np.argmax(a))` | `a.unraveled_argmax()`,<br/>`a.unraveled_argmax_axes(-1)` | RSTSR extra | core 3.5; src: `tensor/reduction.rs:37-59, 2256-2267` |

Device note: `Device coverage: some/mixed.` (same declared CUDA skips as 5.1).

#### 5.3 Boolean reductions (3)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.all(a)` | `a.all()`, `a.all_axes(-1)` | conditional: requires `Tensor<bool>` | core 3.5 / BC-16; src: `tensor/reduction.rs:777`; `device_cpu_serial/reduction.rs:439-469` |
| `np.any(a)` | `a.any()`, `a.any_axes(-1)` | conditional: requires `Tensor<bool>` | core 3.5 / BC-16; src: `tensor/reduction.rs:778`; `device_cpu_serial/reduction.rs:470-500` |
| `np.count_nonzero(a)` | `a.count_nonzero()`, `a.count_nonzero_axes(-1)` | different: all-element form returns `usize` | core 3.5 / BC-16; src: `tensor/reduction.rs:779`; `device_cpu_serial/reduction.rs:501-531` |

Device note: verify before omitting.

#### 5.4 Cumulative scans (2)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.cumsum(a)` | `a.cumulative_sum(axis)`, `a.cumulative_sum(None)`,<br/>`a.cumulative_sum((axis, include_initial))` | different: `None` valid only for 1-D, 0-D rejected; input dtype kept; no `_axes`/`_with_args` forms | core 3.5 / BC-17; src: `tensor/reduction.rs:432-540, 1565-1578, 1737-1750, 1999-2031` |
| `np.cumprod(a)` | `a.cumulative_prod(axis)`,<br/>`a.cumulative_prod((axis, include_initial))` | different: same axis and dtype rule | core 3.5 / BC-17; src: `tensor/reduction.rs:1751-1915, 2036-2065` |

Device note: verify before omitting.

#### 5.5 Custom folds (3)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `ufunc.reduce` (all elements) | `rt::reduce_all(&a, f_init, f, f_sum, f_out)`,<br/>`a.reduce_all(f_init, f, f_sum, f_out)` | RSTSR extra: four-closure fold (init, fold, combine, finalize) | core 3.5; src: `tensor/reduction.rs:1286-1414, 2540-2577` |
| `ufunc.reduce` (axes) | `rt::reduce_axes(&a, axes, f_init, f, f_sum, f_out)` | RSTSR extra | core 3.5; src: `tensor/reduction.rs:1419-1486, 2579-2625` |
| `ufunc.reduce` (with args) | `rt::reduce_with_args(&a, args, f_init, f, f_sum, f_out)` | RSTSR extra | core 3.5; src: `tensor/reduction.rs:1491-1559, 2627-2679` |

Device note: verify before omitting.

#### 5.6 Missing reductions (2)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.nanmin`, `np.nanmax`, `np.nansum`, `np.nanmean`, `np.nanstd`, `np.nanvar`, `np.nanprod` | (none) | not available: nearest `is_nan` mask + `r#where`/`mask_select` | core 3.5; src: no `nan*` reduction beyond `nanargmin`/`nanargmax` in `rstsr-core/src` |
| `np.median`, `np.percentile`, `np.quantile`, `np.ptp`, `np.average` | (none) | not available: nearest `max - min`, sort + index, `mean` | core 3.5; src: no matching name in `rstsr-core/src` |

Device note: not applicable (no RSTSR rows).

#### 5.7 Tensor comparison (5)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.allclose(a, b)` | `a.allclose(&b, None)`, `rt::allclose(&a, &b, None)` | different: tolerances via `IsCloseArgs`; zero-size input raises | core 3.5 / BC-18; src: `tensor/reduction.rs:2389-2522, 2716-2745`; `device_cpu_serial/reduction.rs:779-810` |
| `np.allclose(a, b, rtol, atol, equal_nan)` | `a.allclose(&b, (rtol, atol, equal_nan))` | different | core 3.5 / BC-18; src: `tensor/reduction.rs:2442-2452` |
| explicit all-element form | `a.allclose_all(&b, None)`, `rt::allclose_all(&a, &b, None)` | RSTSR extra | core 3.5; src: `tensor/reduction.rs:2339-2384, 2681-2712` |
| `assert np.allclose(a, b)` | `allclose!(a, b, tol)`, `allclose!(a, b)` | RSTSR extra: macro form; it returns `bool`, wrap it in `assert!` | core 3.5; src: `tensor/reduction.rs:2524-2534` |
| `np.isclose(a, b)` | (none) | not available: nearest `(a - b).abs() <= atol + rtol * b.abs()` | core 3.5 / BC-18; src: no tensor-level `isclose` in `rstsr-core/src`; scalar `isclose` is in `rstsr-dtype-traits` |

Device note: verify before omitting (`allclose` requires the same device; operands promote through the device `DTypePromoteAPI` path;
details in API docs).

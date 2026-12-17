# Fragment 06: Sorting, searching, and set (16 rows)

Source: [CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) §3.6, subgroups 6.1 to 6.4. Design:
[CHEATSHEET-REDESIGN.md](../CHEATSHEET-REDESIGN.md). `Ref` is INTERNAL ONLY and must be stripped from public book tables. `src:` marks a
spot check against current RSTSR source (`/home/a/rstsr_pack/rstsr`, workspace version 0.11.0-alpha.1). Unless a path is absolute, `src:`
paths are relative to `rstsr-core/src/`.

#### 6.1 Sorting (6)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.sort(a, axis)` | `a.sort(None)`, `a.sort((axis, descending, stable))` | different: `SortArgs` tuple; complex declined | core 3.6 / BC-19; src: `tensor/sorting.rs:218-395`; `operators/sorting.rs:12-65` |
| `np.argsort(a, axis)` | `a.argsort(None)`, `rt::argsort(&a, true)` | different: axis-local positions, `usize` | core 3.6 / BC-19; src: `tensor/sorting.rs:15-208` |
| `np.sort(a, kind=...)` | `a.sort_custom(args, cmp)`,<br/>`rt::sort_custom(&a, None, cmp)` | different: no `kind=`; comparator `Fn(&T, &T) -> Ordering`, always stable | core 3.6; src: `tensor/sorting.rs:404-528, 646-673` |
| `np.argsort(a, kind=...)` | `a.argsort_custom(args, cmp)`,<br/>`rt::argsort_custom(&a, None, cmp)` | different: same comparator rule | core 3.6; src: `tensor/sorting.rs:533-708` |
| `np.sort_complex(a)` | `a.sort_custom(None, cmp)` | different: no dedicated name; `sort` declines complex, a comparator is required | core 3.6; src: `tensor/sorting.rs:41-51, 326-330`; `rstsr-dtype-traits/src/ext_sort_cmp.rs:18-89` |
| `a.sort()` in place | (none) | not available: reassign `a = a.sort(args)` | core 3.6; src: no `sort_mut` or in-place sort in `rstsr-core/src` |

Device note: verify before omitting.

#### 6.2 Searching (3)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.searchsorted(a, v, side)` | `a.searchsorted(&v, None)`, `rt::searchsorted(&x1, &x2, args)` | different: `SearchSortedArgs`; scalar `x2` wrapped; `x1` must be 1-D | core 3.6 / BC-19; src: `tensor/searching.rs:10-249` |
| `np.nonzero(a)` | `a.nonzero()` | different: `Vec` of per-axis index tensors; needs `ndim > 0` | core 3.6 / BC-19; src: `tensor/nonzero.rs:8-90` |
| `np.diff(a, n, axis)` | `a.diff(-1, 1, None, None)`, `rt::diff(&x, axis, n, prepend, append)` | different: positional order | core 3.6 / BC-19; src: `tensor/diff.rs:8-299` |

Device note: verify before omitting.

#### 6.3 Unique and set (5)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.unique(a)` | `a.unique_values()` | different: NaNs stay distinct; no `axis=`/`return_*` | core 3.6 / BC-19; src: `tensor/set.rs:214-355` |
| `np.unique(a, return_counts=True)` | `a.unique_counts()` | different: `UniqueCounts { values, counts }` | core 3.6; src: `tensor/set.rs:8-39, 451-495` |
| `np.unique(a, return_inverse=True)` | `a.unique_inverse()` | different: `UniqueInverse { values, inverse_indices }` | core 3.6; src: `tensor/set.rs:41-73, 586-630` |
| `np.unique(a, return_index=True, ...)` | `a.unique_all()` | different: `UniqueAll { values, indices, inverse_indices, counts }` | core 3.6; src: `tensor/set.rs:75-115, 736-780` |
| `np.isin(a, b)` | `a.isin(&b, false)`, `rt::isin(&a, &b, invert)` | different: `invert` is positional | core 3.6 / BC-19; src: `tensor/set.rs:783-935` |

Device note: verify before omitting.

#### 6.4 Missing sorting and set (2)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.partition`, `np.argpartition`, `np.lexsort`, `np.msort` | (none) | not available: nearest `sort`/`argsort` with a comparator | core 3.6; src: no matching name in `rstsr-core/src` |
| `np.intersect1d`, `np.union1d`, `np.setdiff1d`, `np.setxor1d`, `np.in1d` | (none) | not available: nearest `isin` + `unique_values` + `concat` | core 3.6; src: no matching name in `rstsr-core/src` |

Device note: not applicable (no RSTSR rows).

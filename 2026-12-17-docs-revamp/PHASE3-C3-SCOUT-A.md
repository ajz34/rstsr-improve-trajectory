# Phase 3 C3 scout A: `tensor/reduction.rs` and its device layer

- Scout: `phase3-c3-writer/c3-scout-a` (read-only)
- Checkout: `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp`, HEAD `1f5c49fc`
- Target: `rstsr-core/src/tensor/reduction.rs` (3344 lines), its macro-generated families, the argument types, the device implementations behind them, Array-API/NumPy counterparts, `doc_draft` coverage, and the tracking rows
- Report written: 2026-12-19
- Adjacent items that share the file but are out of this scout's scope: the hand-written custom-fold family (`reduce_all`, `reduce_axes`, `reduce_with_args`), `allclose`, and the internal `#[cfg(test)] mod tests`. These are inventoried in section 1.6 and flagged where they affect a module-level rewrite or the order notice.

**Snapshot note (line numbers and live edits).** Every `file:line` citation in this report refers to **HEAD `1f5c49fc`** (the clean checkout state in which the scout work was done). While this report was being finished, the writer's own edits began landing in `rstsr-core/src/tensor/reduction.rs`, `rstsr-core/tests/doc_draft/reduction/`, and `rstsr-core/tests/tracking/numpy_differences.md` (the files were dirty by 06:57 on 2026-12-19). Several findings below were already being addressed in those edits (the `allclose` order notice, the `var_with_args`/`std_with_args` `# Call forms` and Overload List removal, the custom-fold order prose, and new registry entries). The report is therefore a **pre-edit defect list against HEAD**, not a description of the current working tree; re-check current lines before applying a fix, and do not duplicate an edit that is already in flight.

## Evidence rules used below

- No RSTSR build or runtime test was run by this scout. Every RSTSR behavioral claim is derived from source or from in-tree test assertions and is identified as such. A CPU or device run is still needed before behavior that no existing test covers is documented as verified.
- NumPy probes were run with the installed `numpy` 2.5.4; the pinned reference checkout `~/Git-Others/numpy` is at tag `v2.5.2`. Probe outputs are summarized in sections 4 and 7.
- No GPU is available here. All CUDA and HIP claims are source-derived only.
- `rstsr-core/src/tensor/reduction.rs`, `rstsr-core/tests/doc_draft/reduction/`, and `rstsr-core/tests/tracking/` had no working-tree modifications when this report was written. Other C3 workers have modified unrelated files in the same checkout; this scout did not modify any tracked file.

## Notation

- `R:<line>` = `rstsr-core/src/tensor/reduction.rs`
- `N:<line>` = `rstsr-native-impl/src/cpu_serial/reduction.rs`
- `NR:<line>` = `rstsr-native-impl/src/cpu_rayon/reduction.rs`
- `C:<line>` = `rstsr-core/src/device_cpu_serial/reduction.rs`
- `FA:<line>` = `rstsr-core/src/feature_rayon/auto_impl/reduction.rs`
- `OP:<line>` = `rstsr-core/src/operators/reduction.rs`
- `AX:<line>` = `rstsr-common/src/axis_index.rs`
- `CU-R:<line>` = `crates-device/rstsr-cuda/src/reduce_ops.rs`
- `CU-A:<line>` = `crates-device/rstsr-cuda/src/arg_ops.rs`
- `CU-S:<line>` = `crates-device/rstsr-cuda/src/scan_ops.rs`
- `CU-L:<line>` = `crates-device/rstsr-cuda/src/lib.rs`
- `CU-T:<line>` = `crates-device/rstsr-cuda/src/dtype.rs`
- `CU-K:<line>` = `crates-device/rstsr-cuda/src/kernels/reduce_arg.rs`
- `CU-P:<line>` = `crates-device/rstsr-cuda/src/kernels/reduce_plan.rs`
- `DD/...` = `rstsr-core/tests/doc_draft/reduction/...`
- `CF/...` = `rstsr-core/tests/core_func/reduction/...`
- `API/...` = `~/Git-Others/array-api/src/array_api_stubs/_2024_12/...`
- `NP/...` = `~/Git-Others/numpy/...`

---

## 1. Inventory

### 1.1 Module header (`R:1-160`)

Headings and blocks:

| Lines | Content | Notes |
| --- | --- | --- |
| 1 | `//! Reduction functions: aggregate a tensor into a scalar or along axes.` | module title |
| 3-6 | family list: `sum`, `prod`, `mean`, `var`, `std`, `min`, `max`, `argmin`, `argmax`, `nanargmin`, `nanargmax`, `count_nonzero`, `all`, `any`, `l2_norm` from `trait_reduction!`; `allclose` hand-written | omits `unraveled_argmin`/`unraveled_argmax` and bool `.sum()` |
| 8-18 | six form bullets: `<fam>`, `<fam>_all`, `<fam>_axes`, `<fam>_with_args`, `<fam>_with_dtype`, `_f` | claims `<fam>_with_args` for all, then notes var/std take `VarArgs`; does not say which families have `_with_dtype` in the bullet list beyond 15 |
| 20-23 | expert `reduce_all`/`reduce_axes`/`reduce_with_args` | out of scope |
| 25-30 | cumulative scans, `CumulativeArgs`, `*_with_dtype` | |
| 32-35 | arg families and "their `unraveled_` variants from the `trait_reduction_arg!` macro" | inaccurate, see 6.2 |
| 37-59 | unraveled semantics, empty/0-D rules, ties/NaN, CPU layouts, CUDA/HIP caller-order gate, read-back notes | most detailed block in the header |
| 61-67 | warning div: `<div class="warning">`, `**Row/Column Major Notice**`, (b) sentence `This function behaves differently on default orders ([RowMajor] and [ColMajor]) of device.` | contradicts 69-84 and child anchors; see section 3 |
| 69-84 | qualification "The note above concerns the memory arrangement ..."; layout inheritance, order independence, arg flat index, whole-array visit order, nanarg policy, `order_semantics` link | contains three imprecise or wrong statements, see 6.2 |
| 86-155 | four examples: value/arg/with_args/with_dtype; layout example for RowMajor and ColMajor | layout example creates a new input after each `set_default_order` |
| 157 | `use crate::prelude_dev::*;` | |

Present sections in `//!`: only `# Examples` (line 86) and the raw warning div (61-67). Missing at module level: `# Notes of API accordance` triples, `# Device support`, `# Panics`/error summary, dtype matrix, empty-identity table, and a per-family call-form table. There is no `#![doc]` attribute or `include_str!`; the module docs are plain `//!` lines.

### 1.2 Argument types

| Item | Kind | Definition | Docs | Headings present | `From` impls and notes |
| --- | --- | --- | --- | --- | --- |
| `ReduceArgs` | public struct, `rstsr_core::tensor::reduction::ReduceArgs`, prelude `R:78` of `rstsr-core/src/prelude.rs` | `R:199-203`; derives `Debug, Clone, PartialEq, Eq`; fields `axes: AxesIndex<isize>`, `keepdims: bool` | `R:161-198` | `# Parameters` 166, `# Notes of API accordance` 178, `# Examples` 183 | `Default` 205-209; `From<()>` 211; `From<bool>` 217-222; `From<AxesIndex<isize>>` 224; `From<Option<AxesIndex<isize>>>` 230; `From<Vec<isize>>` 236; `From<[isize; N]>` 242; int macro 252-266 invoked at 294 for `i32, i64, usize`; `From<isize>` 270; `From<(isize, bool)>` 276; `From<(AxesIndex, bool)>` 297; `From<([isize; N], bool)>` 303; `From<(Vec<isize>, bool)>` 309; container macro 319-345 invoked at 347 for `i32, i64, u32, u64, usize` (`Vec<T>`, `[T; N]`, `(Vec<T>, bool)`, `([T; N], bool)`) |
| `VarArgs` | public struct, prelude line 78 | `R:377-386`; derives `Debug, Clone, PartialEq` (no `Eq`); fields `axes: AxesIndex<isize>`, `keepdims: bool`, `correction: Option<f64>`; only `correction` has a field doc, `R:381-384` | `R:372-376` | none (free-form summary and correction field doc only) | `Default` 388-392 (`correction: None`); same accepted set as `ReduceArgs`: `From<()>` 394; `From<AxesIndex<isize>>` 400; `From<Vec<isize>>` 406; `From<[isize; N]>` 410; `From<(AxesIndex, bool)>` 416; `From<([isize; N], bool)>` 422; `From<isize>` 282; `From<(isize, bool)>` 288; int macro 295; container macro 348; `From<bool>` 350; `From<Option<AxesIndex<isize>>>` 356; `From<(Vec<isize>, bool)>` 362 |
| `CumulativeArgs` | public struct, prelude line 78 | `R:477-480`; derives `Debug, Clone, PartialEq, Eq, Default` (`R:476`); fields `axis: Option<isize>`, `include_initial: bool` | `R:434-475` | `# Parameters` 441, `# Notes of API accordance` 449, `# Examples` 455 | `From<()>` 482; `From<bool>` 488-493; `From<isize>` 495; `From<Option<isize>>` 501; `From<(isize, bool)>` 507; `From<(Option<isize>, bool)>` 513; int macro 522-538 (`i32, i64, usize` single axis and `(axis, bool)` pair). No list, `AxesIndex`, `u32`, `u64`, or container forms |

The comments at `R:248-251` and `R:315-318` claim `as isize` values that are out of range are "rejected later by the axes validation". That is false when the cast wraps into the valid negative range; see section 7 Q1.

### 1.3 Macro-generated items

All generated items currently have **zero doc comments**. The macro bodies contain no `///` lines and the file has no `#[doc = ...]` or `include_str!` anywhere (checked by search). The only documentation a reader sees on these items is the module header and, for hand-written families, the hand-written anchors.

Macro definitions and invocations:

| Macro | Template | Invocation / expansion | Generated items |
| --- | --- | --- | --- |
| `trait_reduction!` | `R:580-695` | `R:765-779` for 15 families (`sum`, `min`, `max`, `prod`, `mean`, `var`, `std`, `l2_norm`, `argmin`, `argmax`, `nanargmin`, `nanargmax`, `all`, `any`, `count_nonzero`) | for `[with_args]` families: 8 free fns `<fam>`, `<fam>_f`, `<fam>_all`, `<fam>_all_f`, `<fam>_axes`, `<fam>_axes_f`, `<fam>_with_args`, `<fam>_with_args_f` plus the same 8 methods on `TensorAny`; for `[]` families (`var`, `std`): 6 free fns (`var`/`std`, `_f`, `_all`, `_all_f`, `_axes`, `_axes_f`) and 6 methods; `_with_args` for var/std is hand-written |
| `trait_reduction_with_args!` | `R:701-741` | called from `trait_reduction!` at 651 | free fns `<fam>_with_args_f` (`R:703-727`) and `<fam>_with_args` (`R:729-738`) for the 13 `[with_args]` families |
| `trait_reduction_with_args_methods!` | `R:743-760` | called at 692 | methods `with_args_f` (`R:745-750`) and `with_args` (`R:752-757`) |
| `reduce_dispatch_output!` | `R:797-828` | used by `_with_args` impls and `TensorSumBoolAPI::sum_with_args_f` (`R:2327`) | not an item; dispatches `AxesIndex::None` to a whole-array kernel with keepdims layout and other axes to the axes kernel with keepdims |
| `trait_reduction_dtype!` | `R:835-883` | `R:951-953` for `sum_with_dtype`, `prod_with_dtype`, `mean_with_dtype` | 2 free fns (`<fam>_with_dtype_f` `R:837-849`, `<fam>_with_dtype` `R:851-860`) and 2 methods (`R:868-880`) each; args are `ReduceArgs`; `@axes_kernel` arm routes `AxesIndex::None` through the axes kernel with all axes |
| `trait_reduction_dtype_varstd!` | `R:894-946` | `R:954-955` for `var_with_dtype`, `std_with_dtype` | 2 free fns (`R:896-912`, `R:914-923`) and 2 methods (`R:931-942`) each; args are `VarArgs`; `$is_std` parameter is unused (`R:895`, documented-note at `R:885-893`) |
| `trait_reduction_arg!` | `R:2069-2182` | `R:2244-2267` for `unraveled_argmin`, `unraveled_argmax` | 8 free fns and 8 methods each: `<fam>`, `_f`, `_all`, `_all_f`, `_axes`, `_axes_f`, `_with_args`, `_with_args_f` |
| `trait_reduction_arg_with_args!` | `R:2205-2242` | called at 2138 | free fns `<fam>_with_args_f` (`R:2207-2228`), `<fam>_with_args` (`R:2230-2239`) |
| `trait_reduction_arg_with_args_methods!` | `R:2185-2202` | called at 2179 | methods `with_args_f` (`R:2187-2192`), `with_args` (`R:2194-2199`) |
| `TensorSumBoolAPI` | `R:2271-2294`; impl `R:2296-2329` | not macro-generated; public trait for `TensorAny<R, bool, B, D>` | 8 methods, no free functions: `sum_all_f` 2276, `sum_all` 2277, `sum_f` 2280, `sum` 2283, `sum_axes_f` 2286, `sum_axes` 2287, `sum_with_args_f` 2290, `sum_with_args` 2291; **no doc comments** |

Exact generated names by family (all are `pub` in `rstsr_core::tensor::reduction` and re-exported in `rstsr_core::prelude` at `rstsr-core/src/prelude.rs:173-198` and `rstsr_core::prelude::rt` at `rstsr-core/src/prelude.rs:243`):

- `sum`: `sum`, `sum_f`, `sum_all`, `sum_all_f`, `sum_axes`, `sum_axes_f`, `sum_with_args`, `sum_with_args_f` (same 8 methods on `TensorAny`)
- `prod`: `prod`, `prod_f`, `prod_all`, `prod_all_f`, `prod_axes`, `prod_axes_f`, `prod_with_args`, `prod_with_args_f`
- `mean`: `mean`, `mean_f`, `mean_all`, `mean_all_f`, `mean_axes`, `mean_axes_f`, `mean_with_args`, `mean_with_args_f`
- `min`: `min`, `min_f`, `min_all`, `min_all_f`, `min_axes`, `min_axes_f`, `min_with_args`, `min_with_args_f`
- `max`: `max`, `max_f`, `max_all`, `max_all_f`, `max_axes`, `max_axes_f`, `max_with_args`, `max_with_args_f`
- `l2_norm`: `l2_norm`, `l2_norm_f`, `l2_norm_all`, `l2_norm_all_f`, `l2_norm_axes`, `l2_norm_axes_f`, `l2_norm_with_args`, `l2_norm_with_args_f`
- `argmin`: `argmin`, `argmin_f`, `argmin_all`, `argmin_all_f`, `argmin_axes`, `argmin_axes_f`, `argmin_with_args`, `argmin_with_args_f`
- `argmax`: `argmax`, `argmax_f`, `argmax_all`, `argmax_all_f`, `argmax_axes`, `argmax_axes_f`, `argmax_with_args`, `argmax_with_args_f`
- `nanargmin`: `nanargmin`, `nanargmin_f`, `nanargmin_all`, `nanargmin_all_f`, `nanargmin_axes`, `nanargmin_axes_f`, `nanargmin_with_args`, `nanargmin_with_args_f`
- `nanargmax`: `nanargmax`, `nanargmax_f`, `nanargmax_all`, `nanargmax_all_f`, `nanargmax_axes`, `nanargmax_axes_f`, `nanargmax_with_args`, `nanargmax_with_args_f`
- `all`: `all`, `all_f`, `all_all`, `all_all_f`, `all_axes`, `all_axes_f`, `all_with_args`, `all_with_args_f`
- `any`: `any`, `any_f`, `any_all`, `any_all_f`, `any_axes`, `any_axes_f`, `any_with_args`, `any_with_args_f`
- `count_nonzero`: `count_nonzero`, `count_nonzero_f`, `count_nonzero_all`, `count_nonzero_all_f`, `count_nonzero_axes`, `count_nonzero_axes_f`, `count_nonzero_with_args`, `count_nonzero_with_args_f`
- `var`: `var`, `var_f`, `var_all`, `var_all_f`, `var_axes`, `var_axes_f` (macro) plus hand-written `var_with_args` (`R:1092`) and `var_with_args_f` (`R:966`), and the 4 matching methods (`R:1243-1255`); `var_with_dtype`, `var_with_dtype_f` and methods (`R:894-946`)
- `std`: `std`, `std_f`, `std_all`, `std_all_f`, `std_axes`, `std_axes_f` (macro) plus hand-written `std_with_args` (`R:1226`) and `std_with_args_f` (`R:1106`), and 4 methods (`R:1264-1276`); `std_with_dtype`, `std_with_dtype_f` and methods
- `unraveled_argmin`: `unraveled_argmin`, `unraveled_argmin_f`, `unraveled_argmin_all`, `unraveled_argmin_all_f`, `unraveled_argmin_axes`, `unraveled_argmin_axes_f`, `unraveled_argmin_with_args`, `unraveled_argmin_with_args_f` and 8 methods
- `unraveled_argmax`: same 8 free fns and 8 methods with `argmax`
- dtype families: `sum_with_dtype`, `sum_with_dtype_f` (plus methods `sum_with_dtype`, `sum_with_dtype_f`); `prod_with_dtype`, `prod_with_dtype_f` (+ methods); `mean_with_dtype`, `mean_with_dtype_f` (+ methods); `var_with_dtype`, `var_with_dtype_f` (+ methods); `std_with_dtype`, `std_with_dtype_f` (+ methods)
- cumulative: `cumulative_sum`, `cumulative_sum_f`, `cumulative_sum_with_dtype`, `cumulative_sum_with_dtype_f`, `cumulative_prod`, `cumulative_prod_f`, `cumulative_prod_with_dtype`, `cumulative_prod_with_dtype_f`; 8 matching methods (`R:1999-2068`)

Template signature lines (the generated items expand these):

| Generated form | Free function signature line(s) | Method signature line(s) |
| --- | --- | --- |
| `<fam>_all_f` | `R:582-589` | `R:659-661` |
| `<fam>_axes_f` | `R:591-614` (signature 591-594; `None` branch 602-608; axes branch 609-612) | `R:667-675` |
| `<fam>_all` | `R:616-622` | `R:663-665` |
| `<fam>_axes` | `R:624-633` | `R:677-682` |
| `<fam>_f` | `R:635-641` | `R:684-686` |
| `<fam>` | `R:643-649` | `R:688-690` |
| `<fam>_with_args_f` / `<fam>_with_args` | `R:703-727` / `R:729-738` | `R:745-750` / `R:752-757` |
| `<fam>_with_dtype_f` / `<fam>_with_dtype` (sum/prod/mean) | `R:837-849` / `R:851-860` | `R:868-873` / `R:875-880` |
| `<fam>_with_dtype_f` / `<fam>_with_dtype` (var/std) | `R:896-912` / `R:914-923` | `R:931-936` / `R:938-943` |
| unraveled `<fam>_all_f` / `_axes_f` / `_all` / `_axes` / `_f` / `<fam>` | `R:2071-2078` / `R:2080-2101` / `R:2103-2109` / `R:2111-2120` / `R:2122-2128` / `R:2130-2136` | `R:2146-2148` / `R:2154-2162` / `R:2150-2152` / `R:2164-2169` / `R:2171-2173` / `R:2175-2177` |
| unraveled `_with_args_f` / `_with_args` | `R:2207-2228` / `R:2230-2239` | `R:2187-2192` / `R:2194-2199` |

Important signature facts:

- Tensor inputs are `impl TensorViewAPI<Type = T, Backend = B, Dim = D>` on free functions and `&self` on `TensorAny` methods, so owned tensors, views, and references are accepted.
- `_axes` arguments are `impl TryInto<AxesIndex<isize>, Error: Into<Error>>`; `_with_args` arguments are `impl Into<ReduceArgs>` (value/arg/l2_norm/all/any/count_nonzero families and dtype sum/prod/mean) or `impl Into<VarArgs>` (var/std and their `_with_dtype` variants).
- `_with_dtype` free functions have generics `<T, TOut, B, D>`; methods have `<TOut>` only. The method form `a.sum_with_dtype::<f64>(1)` is the practical call; the free form needs the output type inferable (e.g. `let s: Tensor<u64, _> = rt::sum_with_dtype_f(&a, ())` in `CF/test_reduce_dtype.rs:33`) or a full turbofish.
- `_all`/plain scalar forms have no `DeviceCreationAnyAPI` bound; `_axes`/`_with_args` tensor forms require `DeviceCreationAnyAPI<B::TOut>`; arg/raveled and unraveled tensor forms require `DeviceAPI<usize>`; `TensorSumBoolAPI` impl requires `DeviceAPI<bool> + DeviceAPI<usize> + OpSumBoolAPI<D> + DeviceCreationAnyAPI<usize>` (`R:2296-2301`).
- `#[rustfmt::skip] mod impl_trait_reduction` (`R:762-780`), `mod impl_trait_reduction_dtype` (`R:947-957`), and the `pub use` re-exports at `R:781` and `R:957` are how the generated free functions become public at module scope.

### 1.4 Hand-written anchors in scope

| Item | Signature line(s) | Docs | Headings present | Tier today |
| --- | --- | --- | --- | --- |
| `var_with_args_f` | `R:966-978` | `R:963-965` minimal (title + See also) | none | minimal variant |
| `var_with_args` | `R:1092-1104` | `R:980-1090` | `# Parameters` 990 (with inline `Overloads:` 995-997), `# Returns` 999, `# Examples` 1004, `# Overload List` 1021, `# Notes of API accordance` 1058, `# Panics` 1067, `# See also` 1073 (subsections Similar 1075, Related 1080, Variants 1086) | full-tier anchor plus legacy list |
| `std_with_args_f` | `R:1106-1124` | `R:1103-1105` minimal | none | minimal variant |
| `std_with_args` | `R:1226-1234` | `R:1126-1224` | `# Parameters` 1128, `# Returns` 1137, `# Examples` 1142, `# Overload List` 1159, `# Notes of API accordance` 1192, `# Panics` 1201, `# See also` 1207 (Similar 1209, Related 1214, Variants 1220) | full-tier anchor plus legacy list |
| `var_with_args` / `std_with_args` methods | `R:1243`, `R:1250`, `R:1264`, `R:1271` | none | none | hand-written method impl blocks `R:1237-1277` with no doc comments |
| `cumulative_sum_f` | `R:1584-1595` | `R:1581-1583` minimal | none | minimal variant |
| `cumulative_sum` | `R:1737-1745` | `R:1597-1735` | `# Parameters` 1607 (with inline `Overloads:` 1610-1612), `# Returns` 1614, `# Examples` 1619, `# Overload List` 1655, `# Notes of API accordance` 1693, `# Panics` 1710, `# See also` 1718 (Similar 1720, Related 1726, Variants 1731) | full-tier anchor plus legacy list; order one-liner at 1605 |
| `cumulative_prod_f` | `R:1751-1763` | `R:1748-1750` minimal | none | minimal variant |
| `cumulative_prod` | `R:1903-1912` | `R:1764-1901` | `# Parameters` 1774, `# Returns` 1781, `# Examples` 1786, `# Overload List` 1822, `# Notes of API accordance` 1860, `# Panics` 1876, `# See also` 1884 (Similar 1886, Related 1892, Variants 1897) | full-tier anchor plus legacy list; order one-liner at 1772 |
| `cumulative_sum_with_dtype_f` | `R:1918-1932` | `R:1914-1917` minimal | none | minimal variant, no Panics |
| `cumulative_sum_with_dtype` | `R:1941-1951` | `R:1933-1940` minimal summary + See also + fallible pointer | none | minimal variant, no Panics/accordance/order |
| `cumulative_prod_with_dtype_f` | `R:1957-1971` | `R:1953-1956` minimal | none | minimal variant |
| `cumulative_prod_with_dtype` | `R:1981-1991` | `R:1972-1980` minimal summary + See also + fallible pointer | none | minimal variant |
| cumulative methods | `R:1999`, `R:2006`, `R:2013`, `R:2021`, `R:2036`, `R:2043`, `R:2050`, `R:2058` | none | none | no docs |
| `TensorSumBoolAPI` | `R:2271-2294`; impl `R:2296-2329` | none | none | no docs |

`cumulative_sum_with_dtype` and `cumulative_prod_with_dtype` are distinct public anchors in the dtype form, but the current style treats them as minimal variants that point to the full `cumulative_sum`/`cumulative_prod` pages (the same way C1 treated `trace_with_dtype` as minimal; `PHASE3-C1-NOTES.md:138`).

### 1.5 Adjacent items in the same file (out of scope, shared module)

| Item | Lines | Docs today | Why it matters to this module |
| --- | --- | --- | --- |
| `reduce_all_f`, `reduce_all`, `reduce_axes_f`, `reduce_axes`, `reduce_with_args_f`, `reduce_with_args` | `R:1286-1559` | full-tier docs with (a) order one-liner at 1313; `reduce_all_f` is minimal; methods at `R:2549-2669` undocumented | prose at `R:1281-1285` and `# Panics` at 1377-1383; the "elements visit `f` in row-major order" wording is inaccurate for the 8-lane unrolled and parallel folds |
| `allclose_all_f`, `allclose_all`, `allclose_f`, `allclose`, macro `allclose!` | `R:2339-2535`; methods `R:2681-2741` | full-tier docs; `# Overload List` at `R:2442`; order one-liner at `R:2410` | the implementation calls `broadcast_layout(&la, &lb, device.default_order())` at `R:2362-2363`, so the order one-liner is not true for operands of different broadcastable shapes; see 3.4 |
| internal `#[cfg(test)] mod tests` | `R:2750-3344` | n/a | tests for reduction helpers; not API |

### 1.6 Current documentation coverage summary

- Module header: present, but states the wrong order class (see section 3) and lacks accordance/device/panics/dtype/empty tables.
- All macro-generated free functions and `TensorAny` methods: no docs at all. This includes every primary anchor for `sum`, `prod`, `mean`, `min`, `max`, `l2_norm`, `argmin`, `argmax`, `nanargmin`, `nanargmax`, `all`, `any`, `count_nonzero`, `unraveled_argmin`, `unraveled_argmax`, plus every `_all`, `_axes`, `_with_args`, `_f` variant and every dtype shortcut for `sum`, `prod`, `mean`, `var`, `std`.
- Hand-written full-tier docs: `var_with_args`, `std_with_args`, `cumulative_sum`, `cumulative_prod`; all four carry `# Overload List` plus a parameter-level `Overloads:` bullet.
- Hand-written minimal docs: `var_with_args_f`, `std_with_args_f`, `cumulative_*_with_dtype`, `cumulative_*_with_dtype_f`; all 4 `var_with_args`/`std_with_args` methods and all 8 cumulative methods are undocumented.
- `TensorSumBoolAPI` (public trait plus 8 methods) is entirely undocumented.
- Tracking row `rstsr-core/tests/tracking/doc_coverage.csv:57` records batch `6`, status `done`, with notes "module docs carry family table + order notice + examples; allclose anchor full; twins extended (argmax/allclose/count_nonzero); Overload Lists on allclose/cumulative_sum/cumulative_prod/var_with_args/std_with_args; module order notice fixed". Row 77 records the `#mod` row. Row 57 must move to batch `P3-C3` when C3 lands.

---

## 2. Semantics from source

### 2.1 Call surface and generic rules

- Free functions accept `impl TensorViewAPI<Type = T, Backend = B, Dim = D>` (`R:582`, `R:592-593`, `R:625-626`, `R:703-705`, `R:730-731`, `R:837-838`, `R:851-852`, `R:896-897`, `R:914-915`, `R:2071`, `R:2081-2082`, `R:2112-2113`, `R:2207-2209`, `R:2230-2232`); methods are on `&self` for `TensorAny<R, T, B, D>` with `R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>`.
- `_f` forms return `Result<...>`; non-`_f` forms call `.rstsr_unwrap()` (`R:621`, `R:632`, `R:648`, `R:737`, `R:2108`, `R:2119`, `R:2238`, `R:1110`, `R:1230`, `R:1741`, `R:1907`, `R:1949`, `R:1989`). Any device error (axis error, duplicate axes, empty reduction, all-NaN, CUDA gate refusal) therefore panics on the non-`_f` form.
- Value families (`sum`, `prod`, `mean`, `min`, `max`, `l2_norm`, `all`, `any`, `count_nonzero`) and arg families share the same macro template. `_all` and plain forms return `B::TOut`; `_axes` and `_with_args` return `Tensor<B::TOut, B, IxD>`.
  - `sum`/`prod`/`min`/`max`/`mean`: `B::TOut = T`.
  - `l2_norm`: `B::TOut = T::Real` (`C:312-345`, `CU-R:357-386`).
  - `var`/`std`: `B::TOut = T::Real` (`C:188-310`, `CU-R:728-770`).
  - `argmin`/`argmax`/`nanargmin`/`nanargmax`: `B::TOut = usize` (`C:347-437`, `CU-A:191-232`).
  - `all`/`any`: `B::TOut = bool`; only `bool` input is implemented (`C:439-500`; `CU-R:528-575`).
  - `count_nonzero`: `B::TOut = usize`; CPU bound `T: Clone + PartialEq + Zero` (`C:501-531`), so bool is excluded and complex is included.
  - unraveled `_all`/plain: host coordinate `D`; `_axes`/`_with_args`: `Vec<Tensor<usize, B, IxD>>` (`R:2071`, `R:2080-2083`, `R:2111-2114`, `R:2207-2210`, `R:2230-2233`).
  - `TensorSumBoolAPI`: `sum`/`sum_all`/`sum_f`/`sum_all_f` return `usize`; `sum_axes`/`sum_with_args` return `Tensor<usize, B, IxD>` (`R:2276-2293`).
- First form argument appears (in the current docs) as `_axes`; its type is `TryInto<AxesIndex<isize>, Error: Into<Error>>`, which accepts much more than an integer list (see 2.2). If a caller passes a type that does not implement `TryInto<AxesIndex<isize>>` (for example `0u16`, `true`, or a tuple containing `bool`), it is a compile-time error.

### 2.2 Accepted argument forms

#### 2.2.1 `_axes` argument (`TryInto<AxesIndex<isize>, Error: Into<Error>>`)

From `AX:19-379` and the generated `_axes` signatures (`R:591-594`, `R:2080-2083`):

| Spelling | Result | Cite |
| --- | --- | --- |
| `axes: AxesIndex<isize>` (`Val`, `Vec`, `None`) | used directly | `AX:19-24`; `R:599` |
| `()` | `AxesIndex::Vec(vec![])`, i.e. reduce nothing | `AX:84-89` |
| `isize` | single axis | `AX:86-91`; `AX:164` |
| `usize`, `u32`, `u64`, `i32`, `i64` | single axis, converted by `TryFrom` (overflow returns `Err`, not a wrap) | `AX:100-170` |
| `Option<isize>`: `None` or `Some(axis)` | `None` becomes `AxesIndex::None` (reduce all axes into a 0-D tensor), `Some(axis)` a single axis | `AX:107-117` |
| `&isize`, `&usize`, `&u32`, `&u64`, `&i32`, `&i64` | single axis | `AX:96-102` |
| `Vec<T>`, `[T; N]`, `&Vec<T>`, `&[T]`, `&[T; N]` for `T` in `{isize, usize, u32, u64, i32, i64}` | axis list in the given order | `AX:42-77`, `AX:119-160` |
| tuples of 1 to 10 integers from `{isize, usize, u32, u64, i32, i64}` (also `&` forms inside the tuple) | axis list in tuple order | `AX:187-379`; see the panic hazard in 2.9 Q2 |
| `None` (inferred as `Option<isize>`) | reduce all axes into a 0-D tensor | `AX:107-117`; `R:602-608` |
| `bool`, `f32`, `f64`, `u8`, `u16`, `i8`, `i16`, `u128`, `i128`, `(isize, bool)` | **not accepted**, compile error (no `TryInto<AxesIndex<isize>>` impl) | `AX:100-171`, `AX:187-379` |

Semantics of the three special states:

- `_axes(None)` calls the whole-array kernel and wraps the scalar into a 0-D tensor (`R:602-608`), so `sum_axes(&a, None)` is a 0-D tensor even for a 3-D input.
- `_axes(())` and `_axes([])` reduce no axes: they go to the device axes kernel with an empty axes slice (`R:609-612`). On CPU serial and Rayon this returns the same shape (the axes layout has size 1, so each output cell folds one element; `N:180-236`). Per family: `sum`/`prod`/`mean`/`min`/`max` copy the element; `all`/`any` copy the bool element; `var`/`std` give 0 except when `M - correction <= 0` for the one-element cell (for example `correction >= 1.0`), when they give NaN; `l2_norm` gives the magnitude `|x|` (a real value, not a copy of a signed or complex input); `count_nonzero` gives a 0/1 mask; bool `sum` gives a 0/1 mask; raveled `arg*` gives a zero tensor of the input shape; unraveled returns an empty `Vec` because the wrapper early-returns (`R:2095-2097`). `_axes(())` for value and raveled arg families is **not covered by core_func tests** in the reduction directory (only unraveled empty axes are: `CF/test_unraveled_arg.rs:253-262`); CUDA behavior for empty axes is source-supported but untested. See section 7 Q4 and F6.
- `_axes(tuple)` is a list of axes, not a `(axis, keepdims)` pair. `sum_axes(&a, (0, 1))` reduces axes 0 and 1; `sum_with_args(&a, (0, 1))` does **not compile** because no `(int, int)` `Into<ReduceArgs>` exists.

#### 2.2.2 `_with_args` argument for `ReduceArgs` and `VarArgs`

`ReduceArgs` is the `args` type for `sum`, `prod`, `mean`, `min`, `max`, `l2_norm`, `argmin`, `argmax`, `nanargmin`, `nanargmax`, `all`, `any`, `count_nonzero`, and for `sum_with_dtype`, `prod_with_dtype`, `mean_with_dtype`. `VarArgs` is the `args` type for `var`, `std`, `var_with_args`, `std_with_args`, `var_with_dtype`, `std_with_dtype`.

Accepted `Into<ReduceArgs>` / `Into<VarArgs>` forms (same set for both, from `R:211-348`, `R:350-366`, `R:394-428`):

| Form | Meaning | Cite |
| --- | --- | --- |
| `()` or `ReduceArgs::default()` / `VarArgs::default()` | all axes, `keepdims = false`, no correction | `R:205-215`, `R:388-398` |
| `bool` | `keepdims` shorthand with all axes | `R:217-222`, `R:350-354` |
| `isize` / `i32` / `i64` / `usize` | single axis | `R:270-274`, `R:282-286`, `R:294-295` |
| `(axis, true/false)` for `axis` in `isize` / `i32` / `i64` / `usize` | single axis plus `keepdims` | `R:276-280`, `R:288-292`, `R:294-295` |
| `AxesIndex<isize>` | axes in the enum; `None` means all axes | `R:224-228`, `R:400-404` |
| `Option<AxesIndex<isize>>` (`None` or `Some(AxesIndex::...)`) | `None` means all axes; `Some` uses the value | `R:230-234`, `R:356-360` |
| `Vec<isize>` / `[isize; N]` | axis list | `R:236-246`, `R:406-414` |
| `Vec<T>` / `[T; N]` for `T` in `{i32, i64, u32, u64, usize}` | axis list (each element cast `as isize`) | `R:319-347` |
| `(AxesIndex<isize>, bool)` | axes plus `keepdims` | `R:297-301`, `R:416-420` |
| `(Vec<isize>, bool)` / `([isize; N], bool)` | axes plus `keepdims` | `R:303-313`, `R:422-427` |
| `(Vec<T>, bool)` / `([T; N], bool)` for `T` in `{i32, i64, u32, u64, usize}` | axes plus `keepdims` | `R:319-348` |
| `VarArgs { axes, keepdims, correction }` | only way to set `correction` | `R:377-386`, `R:1092-1104` |

Not accepted (compile error): `Option<isize>` and `(Option<isize>, bool)` (except for `CumulativeArgs`); `(0, 1)` as an axes tuple; `(None, true)`; `(Some(0), false)`; `&[isize]` / `&Vec<isize>` / references; a bare `AxesIndex<usize>`; tuples of `u32`/`u64` axes; `(u32, bool)` / `(u64, bool)` pairs (only `(Vec<u32>, bool)` and `([u32; N], bool)` containers exist). `VarArgs` has no `From` for `Option<isize>`; `ReduceArgs` has no `From<Option<isize>>`. For `_with_args` with all axes and keepdims, pass `true`, `(AxesIndex::None, true)`, or a `ReduceArgs` literal; `(None, true)` does not compile.

`correction` details (`R:372-386`, `OP:66-84`):

- `correction: Option<f64>`; `None` (default) means population statistics (`M` divisor). `Some(c)` uses `M - c`; the factor is `M / (M - c)` for `var` and `sqrt(M / (M - c))` for `std`, computed in `f64` once and converted to the output real type.
- If `M - correction <= 0`, the factor is NaN and the result is NaN (`OP:66-84`; `C:188-310`; `CU-R:728-770`). This is the Array-API rule (`API/statistical_functions.py:355`, `:449` in 2025.12 under `_2025_12/statistical_functions.py`). NumPy can return `inf` instead; see section 4.
- `VarArgs` docs at `R:374-376` say "default `0`", but the field default is `None`; `Some(0.0)` and `None` produce the same result for finite `M`; the docs should state the field type and the `None` default.
- Because `correction` is `f64`, a `VarArgs` literal is needed to set it for `var_with_args`/`std_with_args`; the `_with_args` overloads never set it (`R:1058-1066`, `R:1192-1199`).

#### 2.2.3 `cumulative_*` argument (`CumulativeArgs`)

From `R:482-538`:

| Form | Meaning | Cite |
| --- | --- | --- |
| `()` or `CumulativeArgs::default()` | `axis = None` (1-D input only), `include_initial = false` | `R:482-486` |
| `bool` | `include_initial` shorthand with `axis = None` | `R:488-493` |
| `isize` / `i32` / `i64` / `usize` | scan axis, `include_initial = false` | `R:495-499`, `R:522-538` |
| `Option<isize>` | `None` (1-D only) or `Some(axis)` | `R:501-505` |
| `(isize, bool)` / `(i32, bool)` / `(i64, bool)` / `(usize, bool)` | axis plus `include_initial` | `R:507-511`, `R:522-538` |
| `(Option<isize>, bool)` | `None` or axis plus `include_initial` | `R:513-517` |

Not accepted: axis lists, `AxesIndex`, `u32`/`u64` (single or pair), `(None, true)` works because `Option<isize>` is a valid first tuple element (`None` infers `Option<isize>`). `CumulativeArgs::default()` is derived (`R:474-476`).

Axis rules (`R:1565-1579`):

- `ndim == 0` always fails with `InvalidValue`, message "zero-dimensional input is not supported for cumulative functions" (`R:1565-1567`), regardless of whether an explicit axis was supplied.
- `axis = None` is only valid for 1-D input; for `ndim != 1` it fails with `InvalidValue`, message "axis is required for cumulative functions when input is not one-dimensional" (`R:1568-1572`).
- Out-of-range explicit axis fails with `AxisError` (`R:1573-1575`).
- Negative axes count from the back; `axis = -1` on 1-D is equivalent to `None`/`0` (`CF/test_cumulative.rs:104-123`).

### 2.3 Result shape, `keepdims`, and layout

Value and arg families:

- Plain/`_all`: scalar `B::TOut` (or host coordinate `D` for unraveled, or `usize` for raveled arg). No layout.
- `_axes` with `AxesIndex::None`: 0-D tensor (shape `[]`, one element). This includes a 0-D input (`R:602-608`; for arg: `CF/test_argmax.rs:140-165` uses `_with_args`, same dispatch).
- `_axes` with explicit axes: output shape is the input shape with reduced axes dropped, in the original relative order of the kept axes; layout is the input layout restricted to kept axes and re-expressed in the input's K order (`N:217-219`, `NR:217-219`, `CU-P:317-329`, `R:609-611`). Empty reduced axes on a nonempty input leave the input shape unchanged (`N:180-236`).
- `_with_args` with `AxesIndex::None`: 0-D unless `keepdims`, in which case shape `(1,) * ndim`; a 0-D input stays 0-D under `keepdims` (`reduce_layout_whole`, `R:545-553`, called at `R:718`, `R:604-608` is only the non-keepdims path). Note `R:604-608` is `_axes_f`'s `None` branch and always produces 0-D.
- `_with_args` with explicit axes: kept axes in the output layout, plus size-1 dims inserted at the normalized (sorted, non-negative) positions of the reduced axes when `keepdims` is true (`reduce_layout_keepdims`, `R:561-576`, called at `R:723`). The output shape when reduced axes are `[a_0, ..., a_{k-1}]` and `keepdims` is true is the input shape with each `a_i` set to 1.
- Empty axes with `keepdims` leave the shape unchanged (`R:561-576`; no reduction).
- 0-D input with explicit axis: AxisError (`AX:390-423`, `N:180-236`); `_all`/plain and `_axes(None)`/`_with_args(())` work on 0-D input for value and raveled arg families (source-derived; 0-D tests located for unraveled at `CF/test_unraveled_arg.rs:267-276`; see 5.3 for the missing value-family twins).
- Layout: output layout is `layout_for_array_copy(&lm, TensorIterOrder::K)` in the CPU serial (`N:217-218`, `N:379-391`), Rayon (`NR:217-218`), and CUDA (`CU-P:317-329`, `CU-R:163-166`, `CU-R:220`, `CU-A:81`) implementations. This means the result keeps the input's axis arrangement, independent of `device.default_order()`. For a row-major input the result is C-contiguous in the kept-axes space; for a column-major input it is F-contiguous in the kept-axes space. See section 3.
- Cumulative: output shape equals the input shape except the scan axis is `M` (normal) or `M + 1` (`include_initial`); layout is the input's K arrangement with the scan axis grown (`N:403-466` calls `layout_for_array_copy(..., K)`; `CU-S` same rule, documented at `CU-S:1-26`). `M = 0` leaves an empty scan axis empty; with `include_initial` it produces axis size 1 filled with the identity (`CF/test_cumulative.rs:226-243`).

Unraveled shapes/coordinates:

- `_all`/plain on an `n`-D input returns a host coordinate `D` of length `n` in ascending input-axis order; on a 0-D input it returns the empty coordinate (`CF/test_unraveled_arg.rs:267-276`).
- `_axes`/`_with_args` return one dense `usize` tensor per reduced axis, in caller axis order; all share the raveled `arg*_axes` output shape/stride rule with `keepdims` applied (`R:39-47`, `R:2098-2100`, `R:2225-2227`). `_all`/`_axes(None)`/`_with_args(())` reduce all axes, so a 1-D input gives one 0-D coordinate tensor; an `n`-D input gives `n` tensors of shape `[]`, each holding a coordinate; a 0-D input gives the empty `Vec`.
- Explicit empty axes (`_axes(())`, `_axes([])`, `_with_args(([], _))`) return an empty `Vec`, because the coordinate list cannot carry the result shape (`R:42-45`, `R:2095-2097`, `R:2222-2224`; `CF/test_unraveled_arg.rs:253-262`).
- Empty kept axes with nonempty reduced axes return one empty coordinate tensor per reduced axis; an empty reduced axis raises `InvalidLayout` (`R:46-47`; `CF/test_unraveled_arg.rs:281-296`).

### 2.4 Per-family value semantics

Empty reduced set (all-element forms on a zero-size input, or `_axes` with a zero-size reduced axis) and `_axes(())` behavior:

| Family | Empty identity / behavior | `_axes(())` behavior | Cite |
| --- | --- | --- | --- |
| `sum` | `0` | copy of input | `C:7-37` (`T::zero`); `N:224-236` fill = `f_out(init())` |
| `prod` | `1` | copy of input | `C:120-150` (`T::one`); `N:224-236` |
| `mean` | `NaN` (`0/0` in `T`) | copy of input | `C:152-186` (`T::zero / T::from_usize(0)`); `N:180-236`, `N:224-236`; source only, no empty-mean test located in `CF/` |
| `var` / `std` | `NaN` (`0/0` mean and factor, `M = 0`) | `0` for a one-element cell when `correction` is `None` or `M - c > 0`; `NaN` if `M - correction <= 0` (for example `correction >= 1.0`); `std` is `sqrt` of the same | `C:188-310`; `OP:66-84`; `N:224-236`, `N:180-236`; source for `_axes(())` |
| `l2_norm` | `0` | magnitude `|x|` as a real value (`sqrt(|x|^2)`); for complex input this is the modulus, for negative real input it is the absolute value | `C:312-345`; `N:224-236`; empty fill = `T::Real::zero()` |
| `min` / `max` | `InvalidValue` ("zero-size array is not supported for min" / "... for max") | copy of input | `C:39-58`, `C:79-98`; `R:586-590`; `C:60-77`, `C:99-118`; `N` checks in wrapper |
| `argmin` / `argmax` | `InvalidLayout` ("empty sequence is not allowed for reduce_arg.") | `usize` zero tensor of input shape | `C:347-391`; `N:763-816` (`la.size()>0` assert at 776), `N:923-963`; `R:586`; source for `_axes(())` |
| `nanargmin` / `nanargmax` | `InvalidLayout` (empty checked before NaN) | `usize` zero tensor of input shape | `C:393-437`; `N:842-863`; `N:939-963` |
| `all` | `true` | copy of the bool elements (one-element all) | `C:439-469`; `N:224-236` |
| `any` | `false` | copy of the bool elements (one-element any) | `C:470-500`; `N:224-236` |
| `count_nonzero` | `0` | 0/1 mask | `C:501-531`; `N:224-236` |
| bool `sum` | `0` | 0/1 mask (`true` counted as 1) | `OP:160-173`; `C:744-777`; `N:224-236` |
| unraveled `arg*` | `InvalidLayout` | empty `Vec` | `C:678-743`; `R:2095-2097`, `R:2222-2224` |
| `cumulative_*` | empty scan axis: empty output, or axis size 1 with identity when `include_initial` | n/a (no axes list) | `CF/test_cumulative.rs:226-243`; `N:403-466` |

Additional value-family notes:

- `mean`/`var`/`std`/`l2_norm` are implemented only for `ComplexFloat + FromPrimitive` (CPU) or `ComplexFloat + CudaDType` (CUDA); integers do not compile (`C:152`, `C:188-248`, `C:312`, `CU-R:330-386`, `CU-R:728-770`). `var`/`std` output `T::Real`; a complex input gives a real variance/std.
- `mean` empty is `0 / 0` in the output type; for an integer output this cannot happen because integers cannot be input, and `_with_dtype` mean requires a real float output dtype (`TOut: Float` at `C:577-599`; CUDA `TOut: CudaDType + CudaReal + ReduceAcc + num::Float` at `CU-R:502-526`); so the empty mean is NaN.
- `var`/`std` use a one-pass formula (`Σ|x|² / M - |Σx / M|²` style) rather than a two-pass mean-centered sum; the module comment at `R:885-893` warns that a narrower accumulator can produce negative variance or NaN std. Plain `var`/`std` accumulate `acc_2` in `T::Real`, so e.g. `f32` input accumulates sum-of-squares in `f32`; `_with_dtype::<f64>` accumulates in `f64`. This is a numerical-accuracy caveat, not an API difference; the docs already say "No input-sized intermediate is created" (`R:986`).
- `min`/`max` require CPU `T: ExtReal` (`C:39-119`, `FA:43-119`), which includes integers, floats, half/bf16, and `f64` aliases; CUDA requires `T: CudaDType + CudaReal + ReduceAcc + Zero` (`CU-R:389-460`), which excludes half/bf16 and complex and i128/u128. On CPU, `bool` and complex are excluded from `min`/`max` (`ExtReal` is not implemented for them); CUDA likewise excludes complex and bool (`CudaReal` excludes both).
- `sum`/`prod` CPU bounds are `Zero + Add + Clone` and `One + Mul + Clone` (`C:7-37`, `C:120-150`); bool is excluded (no `Zero`/`Add`) and complex is included. CUDA bounds are `CudaDType + ReduceAcc + Zero/One` (`CU-R:273-329`), so integers, floats, and complex work, but half/bf16 and i128/u128 do not compile.
- `count_nonzero` CPU uses `T: Clone + PartialEq + Zero` (`C:501-531`); integers, floats, and complex work; half/bf16 support depends on whether `Zero` is implemented for them (not verified here); bool does not compile (`bool: Zero` is not implemented). CUDA uses `T: CudaDType + CudaEqCmp + num::Zero` (`CU-R:577-585`), excluding bool and including complex and half/bf16.
- `all`/`any` are bool-only on all devices (`C:439-500`; `CU-R:528-575`).
- `sum`/`prod` plain do not add a `dtype` argument; the `_with_dtype` families are the only explicit-accumulator forms. The cast matrix is `DTypeCastAPI` in `rstsr-dtype-traits/src/promotion.rs`: real to real (including float to int), bool to numeric, real to complex, and complex to complex; there is no complex-to-real cast. `mean`/`var`/`std` `_with_dtype` require `TOut: Float` (real float), so complex inputs cannot use those `_with_dtype` forms even though plain `mean`/`var`/`std` support complex. `sum`/`prod` `_with_dtype` accept any cast pair.

### 2.5 NaN and tie policy

| Family | NaN policy | Ties | Cite |
| --- | --- | --- | --- |
| `sum`, `prod`, `mean`, `var`, `std`, `l2_norm` | NaN propagates naturally (any NaN contributes NaN to its output cell); no special NaN handling | n/a | `C:7-345`; `CU-R:273-386`, `CU-R:728-770` |
| `min`, `max` | NaN propagates: `ext_min`/`ext_max` treat NaN as absorbing (`ExtReal` docs at `rstsr-dtype-traits/src/ext_real.rs:1-200`; CPU `C:39-119`; CUDA module doc `CU-R:1-55`; tests `CF/test_min.rs:43-72`, `CF/test_max.rs:43-72`) | equal numeric values, including `+0.0` vs `-0.0`, return the operand that comes second in the fold (`ext_real.rs:24-56`); which operand that is can depend on layout and parallel chunking. Do not promise IEEE 754-2019 `minimum` behavior; do promise NaN propagation and that the result is one of the tied values | `ext_real.rs:24-56`; `N:144-178`; `NR` parallel combine |
| `argmin`, `argmax` (plain) | NaN never wins an update: a NaN at the first scanned position poisons the result to index `0`, a later NaN is ignored, all-NaN gives `0`. Tests: `CF/test_argmin.rs:87-120`, `CF/test_argmax.rs:88-124`; comments in `CF/test_argmax.rs:90-95` and `N:523-560` (`ArgCmp` docs) | first occurrence in row-major traversal of the reduced axes (caller order for `_axes`); strict comparison (`>`/`<`) leaves the earlier index on equality | `N:523-560`, `N:698-752`, `N:591-622`; `CF/test_unraveled_arg_cpu.rs:35-80` |
| `nanargmin`, `nanargmax` | NaN is skipped; the first non-NaN seeds and wins on ties; an all-NaN reduced slice raises `InvalidValue` "All-NaN slice encountered"; an empty reduced set raises `InvalidLayout` first | first occurrence in the same traversal as plain arg | `N:523-562`, `N:591-604`; `CF/test_nanargmin.rs:82-121`, `CF/test_nanargmax.rs:82-121`; `R:80-83` |
| `unraveled_argmin`, `unraveled_argmax` | same as plain `argmin`/`argmax` (no NaN-skipping variant); all-NaN gives coordinate `0`; empty gives `InvalidLayout` | first occurrence; `_all` coordinates are in ascending input-axis order; `_axes` coordinates are in caller axis order; the flat index used internally for `_axes` is raveled over the caller's reduced-axis shapes | `R:49-56`; `N:763-816`, `N:842-863`, `N:939-963`; `CF/test_unraveled_arg.rs:192-241`; `CF/test_unraveled_arg_cpu.rs:35-134` |
| `all`, `any` | bool-only; no NaN | n/a | `C:439-500` |
| `count_nonzero` | NaN compares unequal to zero, so a NaN counts as nonzero (consistent with NumPy); `-0.0` is equal to zero and is not counted | n/a | `C:501-531` (`PartialEq + Zero`); NumPy probe not separately run; source-derived |
| `cumulative_*` | CPU accumulates left to right: a NaN at position `k` makes outputs at `k` and later NaN; outputs before `k` are unaffected. CUDA uses grouped Hillis-Steele/warp scans; its module docs state floating scans are tolerance-based rather than CPU left-to-right order (`CU-S:1-26`); exact NaN placement on CUDA is not separately tested | n/a | `N:403-466`; `CU-S:1-26` |
| bool `sum` | n/a | n/a | `C:744-777`; `CU-R:603-624` |

The plain `argmin`/`argmax` NaN policy deliberately differs from NumPy; see section 4. The module header currently mentions only the `nanarg*` policy (`R:80-83`), not the plain policy (except the short tie/NaN sentence at `R:49-51` inside the unraveled block). The plain policy must be stated on the `argmin`/`argmax` anchors.

### 2.6 Cumulative semantics

- `cumulative_sum`/`cumulative_prod` are scans along a single axis: `out[..., k, ...] = fold(x[..., 0..=k, ...])` for `include_initial = false`, with the accumulator starting at the additive identity `0` (`cumulative_sum`) or multiplicative identity `1` (`cumulative_prod`) (`R:1599-1603`; `C:873-917`; `N:403-466`).
- `include_initial = true` prepends the identity: output scan-axis length `M + 1`, with position 0 equal to the identity (`R:1602-1603`; `C:873-917`; `N:403-466`; `CF/test_cumulative.rs:69-103`).
- `M = 0`: empty scan axis remains empty; with `include_initial` it becomes size 1 filled with the identity (`CF/test_cumulative.rs:226-243`).
- Output dtype: plain `*_sum`/`*_prod` keep `T`; `*_with_dtype::<TOut>` cast each element to `TOut` inside the scan and accumulate in `TOut` (`C:919-960`; `R:1933-1938`, `R:1972-1978`; `CF/test_cumulative_dtype.rs:15`).
- `_with_dtype` free functions have generics `<T, TOut, B, D>`, methods `<TOut>`; the free form requires the output type inferable or a full turbofish.
- No `out=` argument; no list axis; no `axis=None` for n-D; no 0-D; no `nan` scan variants.
- 0-D input always errors (`InvalidValue`), even with an explicit axis (`R:1565-1567`; `CF/test_cumulative.rs:124-139`).
- Broadcast/strided/negative-stride inputs: the CPU scan uses K-order layout traversal; tests cover transposed scan lines (`CF/test_cumulative.rs:141-154`), broadcast input (`:155-167`), negative stride with `include_initial` (`:168-225`), and zero-size (`:226-243`). CUDA scan docs state output layout follows the input K arrangement and grouped scans; test coverage is in CUDA shared tests (`crates-device/rstsr-cuda/tests/`; no GPU run here).
- Integer scans do not widen: narrow integer overflow wraps in release or panics in debug on CPU; CUDA/HIP wrap in every build profile (`CU-S:1-26`; `CU-L:259-267`; `CF/test_cumulative_dtype.rs:15` comment).

### 2.7 Bool sum (`TensorSumBoolAPI`)

- `TensorSumBoolAPI<B, D>` is a public trait implemented only for `TensorAny<R, bool, B, D>` (`R:2271-2329`); it is re-exported in `rstsr_core::prelude` (`rstsr-core/src/prelude.rs:45`). It exists because the generic `sum` family requires numeric `T` and has no `bool` implementation.
- `sum_all`/`sum`/`sum_all_f`/`sum_f` count `true` and return `usize`; `sum_axes`/`sum_with_args` return a `Tensor<usize, B, IxD>`; empty input gives `0`; `sum_axes(None)` gives a 0-D tensor; `sum_axes(())` gives a 0/1 mask of the input shape; `sum_with_args` uses `reduce_dispatch_output!` (`R:2324-2328`), so `None` with keepdims gives shape `(1,) * ndim`.
- There is no free `rt::sum` overload for bool (`R:765` generates the generic `sum`; `OpSumAPI<bool, D>` is not implemented). A bool tensor's `.sum()` resolves to this trait's method only if `TensorSumBoolAPI` is in scope (it is in the prelude). A bool tensor can also use `sum_with_dtype::<TOut>` via the dtype family (`CF/test_reduce_dtype.rs:94-107`).
- No docs exist on the trait or any method; this is the largest single documentation gap in the file.

### 2.8 Errors and panics

The exact error kinds/messages and where they arise:

| Condition | Kind / message | Source |
| --- | --- | --- |
| Axis out of range (`axis < -ndim` or `axis >= ndim`) | `AxisError { axis, ndim }` (via `rstsr_check_axis!` / `normalize_axes_index`) | `AX:390-423`; `N:1010-1016`; `R:1573-1575` |
| Duplicate axes in a list | `InvalidValue("Duplicate axes are not allowed.")` | `AX:390-423` (`normalize_axes_index`) |
| `min`/`max` with empty whole input or empty reduced axes | `InvalidValue("zero-size array is not supported for min")` / `InvalidValue("zero-size array is not supported for max")` | `C:48`, `C:66`, `C:88`, `C:107`; `CU-R:402`, `417`, `436`, `450`; Rayon `FA:51`, `95` |
| `argmin`/`argmax`/`nanarg*`/unraveled with empty reduced axes or empty whole input | `InvalidLayout("empty sequence is not allowed for reduce_arg.")` | `N:776`, `N:847`; `CU-A:78`, `CU-A:126`; `R:586`; `CF/test_argmax.rs:126-165`; `CF/test_unraveled_arg.rs:243-296` |
| All-NaN slice in `nanargmin`/`nanargmax` | `InvalidValue("All-NaN slice encountered")` | `N:562`, `N:603`; `CU-A:105`; `CF/test_nanargmin.rs:82-121` |
| Cumulative 0-D input | `InvalidValue("zero-dimensional input is not supported for cumulative functions")` | `R:1565-1567`; `CF/test_cumulative.rs:124-139` |
| Cumulative n-D input with `axis = None` | `InvalidValue("axis is required for cumulative functions when input is not one-dimensional")` | `R:1568-1572`; `CF/test_cumulative.rs:124-139` |
| CUDA/HIP raveled or unraveled arg with multiple reduced axes not forming a C-order block in caller order | `UnImplemented(... "the contracted axes are not contiguous in C-order ... call `to_contig` on the operand first")` | `CU-K:365-383`; `CU-A:1-50`; `R:52-59` |
| `allclose` with zero-size input | `InvalidValue("zero-size array is not supported for allclose")` | `C:798`; `CU-R:852` (adjacent) |
| `_axes` tuple element that overflows `isize` (e.g. `(usize::MAX,)`) | **panic** inside `AxesIndex` tuple conversion: `.ok().unwrap()` on `TryFromIntError` | `AX:187-190` and the rest of `AX:187-379`; see 7 Q2 |
| `_with_args` unsigned value that wraps into `[-ndim, ndim)` | no error; silently treated as the wrapped negative axis | `R:248-257`, `R:315-343`; see 7 Q1 |
| For `_axes` single `usize`/`Vec<usize>` out of range | `TryFromIntError` converted to `Error` (not a wrap) | `AX:100-157`; see 7 Q2 |
| Any error in a non-`_f` call | panic from `.rstsr_unwrap()` | all non-`_f` wrappers, e.g. `R:621`, `R:632`, `R:737`, `R:2108`, `R:2119`, `R:2238` |

The `# Panics` sections on `var_with_args` (`R:1067-1071`) and `std_with_args` (`R:1201-1205`) say only "Panics if an axis is out of range." They do not mention duplicate axes (also a panic on the non-`_f` form), nor that the `_f` forms return `Err` for all device errors. `cumulative_sum`/`cumulative_prod` `# Panics` sections (`R:1710-1716`, `R:1876-1882`) correctly list 0-D, n-D `axis = None`, and out-of-range axis. `cumulative_*_with_dtype` minimal pages have no `# Panics` section at all, although they panic on the same conditions (they call the `_f` form and unwrap). `TensorSumBoolAPI` has no `# Panics` or fallible/error documentation, though `sum_*` (provided methods) unwrap errors from `sum_*_f`.

### 2.9 Device support

All device claims are source-derived; no GPU run was performed. "CPU serial" = `DeviceCpuSerial`, default when `faer_as_default` is off. "CPU Rayon/faer" = `DeviceFaer` (alias `DeviceRayonAutoImpl`), the default `DeviceCpu` under default features (`rstsr-core/Cargo.toml:37`; `rstsr-core/src/lib.rs:46-49`). The six CPU BLAS device crates reuse the same Rayon auto-impl reduction file (symlinked `rayon_auto_impl/reduction.rs`). "CUDA" = `DeviceCuda`; "HIP" = `DeviceHip`, an alias of the same `DeviceCuda` implementation, with `arg_ops.rs`, `reduce_ops.rs`, and `scan_ops.rs` symlinked from CUDA (`crates-device/rstsr-hip/src/lib.rs:81`; `crates-device/rstsr-hip/src/arg_ops.rs`, `reduce_ops.rs`, `scan_ops.rs` are symlinks).

| Feature / family | CPU serial | CPU Rayon/faer | CUDA | HIP | Source |
| --- | --- | --- | --- | --- | --- |
| `sum`, `prod`, `mean`, `min`, `max`, `l2_norm` | yes | yes | yes | yes (same impl) | `C:7-345`; `FA:7-345`; `CU-R:273-460` |
| `var`, `std` (plain and `_with_args`) | yes | yes | yes | yes | `C:188-310`; `CU-R:728-770` |
| `sum/prod/mean/var/std_with_dtype` | yes | yes | yes | yes | `C:533-677`; `FA`; `CU-R:462-526`, `CU-R:772-829` |
| `argmin`, `argmax`, `nanargmin`, `nanargmax` | yes | yes | yes (with caller-order gate) | yes (same) | `C:347-437`; `CU-A:191-232` |
| `unraveled_argmin`, `unraveled_argmax` | yes (general strided/offset layouts) | yes | yes (with caller-order gate) | yes (same) | `C:678-743`; `CU-A:234-261`; `R:52-59` |
| `all`, `any` | bool only | bool only | bool only | bool only | `C:439-500`; `CU-R:528-575` |
| `count_nonzero` | yes (non-bool) | yes | yes (non-bool) | yes | `C:501-531`; `CU-R:577-601` |
| bool sum (`TensorSumBoolAPI`) | yes | yes | yes | yes | `C:744-777`; `CU-R:603-624` |
| `cumulative_sum`, `cumulative_prod` (+ `_with_dtype`) | yes | yes | yes (grouped scan, half excluded) | yes | `C:873-960`; `CU-S:86-168` |
| custom fold (`reduce_all`, `reduce_axes`, `reduce_with_args`) | yes | yes | **no** `OpReduceCustomAPI` | no | `C:825-871`; `FA`; `OP:199-244`; CUDA has no impl |
| `allclose_all` | yes | yes | yes | yes | `C:779-810`; `CU-R:830-870` |
| `allclose_axes` | `unimplemented!()` | `unimplemented!()` | `unimplemented!()` | `unimplemented!()` | `C:811-823`; `CU-R:871-880`; `R:2525-2535` |
| `l2_norm` ord | ord=2 only | ord=2 only | ord=2 only | ord=2 only | `R:772`; `CU-R:357-386` |
| `reduce_all/axes/with_args` readback or custom ops | n/a | n/a | unavailable | unavailable | |

Device-visible dtype differences:

- `sum`/`prod` CPU: generic `Zero + Add` / `One + Mul`, so integers (including i128/u128), floats, and complex compile; half/bf16 compile only if the `num` traits are enabled for them (not verified here). CUDA: `CudaDType + ReduceAcc + Zero/One`. `CudaDType` (`CU-T:18-59`) excludes i128/u128 and includes bool, i8-i64, isize, u8-u64, usize, f32/f64, f16/bf16; `ReduceAcc` (`crates-device/rstsr-cuda/src/kernels/reduce_unary.rs:140-220`) covers i8-i64, u8-u64, isize, usize, f32/f64, and complex, but not half/bf16 or i128/u128. So CUDA/HIP reject i128/u128 and half/bf16 for sum/prod. CPU tests include `i128` for unraveled args (`CF/test_unraveled_arg_cpu.rs:201-222`).
- `min`/`max` CPU: `ExtReal` includes the ten integers (including i128/u128), f32/f64, and half/bf16, and excludes bool/complex (`rstsr-dtype-traits/src/ext_real.rs:77-78`, `:108-109`, `:194-195`). CUDA: `CudaReal` (`CU-T:178-190`) is the ten 64-bit-or-smaller integers plus f32/f64 only; no half/bf16, no i128/u128, no complex, no bool. So min/max on half/bf16 or i128/u128 work only on CPU (compile-time trait bound).
- `mean`/`var`/`std`/`l2_norm`: CPU bounds are `T: ComplexFloat + FromPrimitive` (plus `T::Real: ComplexFloat + FromPrimitive` for var/std/l2_norm); CUDA bounds are `T: CudaDType + ComplexFloat` (mean adds `ReduceAcc`; var/std add `T::Real: CudaDType + CudaArith + num::Float`; see `CU-R:330-386`, `CU-R:673-729`). Integer, bool, and half/bf16 inputs do not compile on either (half is not `ComplexFloat`/`ReduceAcc`); complex is supported on both for plain forms and var/std output real (`T::Real`).
- `count_nonzero`: CPU `Clone + PartialEq + Zero`; CUDA `CudaDType + CudaEqCmp + num::Zero` (includes half/bf16 and complex); bool excluded on both. Half on CPU depends on `Zero` for half (not verified).
- `arg*`/unraveled: CPU `Clone + PartialOrd` (`C:347-437`), which admits bool, integers (including i128/u128), f32/f64, and half/bf16, and excludes complex. CUDA `CudaDType + CudaCmp` (`CU-A:199-216`; `CudaCmp` at `CU-T:101-110` includes bool, the ten integers, f32/f64, f16/bf16; excludes complex and i128/u128). So bool argmin/argmax works on both; i128/u128 arg works only on CPU.
- `allclose`: CPU/CUDA dtype promotion through `IsCloseArgs` and `DTypePromoteAPI`; zero-size input raises; `allclose_axes` unimplemented everywhere.
- `TensorSumBoolAPI`: bool sum on every device; output `usize`.

Other device-visible differences (source-derived):

- **Integer overflow**: CPU `sum`/`prod` use Rust `+`/`*` (`N:144-178`; `C:7-37`, `C:120-150`), so in debug builds (default dev profile, no `overflow-checks` override in workspace `Cargo.toml`; `rstsr-core`/root profile comments at `Cargo.toml:122-152`) overflow panics, while release builds wrap. CUDA documents integer sum/prod wrapping modulo the type width in every build profile (`CU-R:1-55`, especially `CU-L:259-267`). The cumulative entry in `numpy_differences.md:282-296` already notes the debug-panic behavior for `u8` cumulative; sum/prod have no equivalent registry entry or test.
- **Floating accumulation order**: CPU serial `reduce_all_cpu_serial` uses an 8-lane unrolled fold for contiguous layouts (`N:144-178`); Rayon uses chunked tree combination and parallel outer iteration when `size >= 1024` (`NR:13-130`; `PARALLEL_SWITCH = 1024` at `NR:13` and the comment at `NR:8-12`); CUDA uses a device reduction plan with FMA enabled by default (`CU-L:233-280`). Results for floating sums/prods/means/variances/l2 norms are therefore tolerant, not bit-identical, across devices and layouts. `CU-L:233-280` also says reductions are deterministic but differently ordered from CPU. Benchmark/parity docs should say "compare with tolerance".
- **CUDA/HIP arg caller-order gate**: the raveled and unraveled arg families require the reduced axes to form a C-order block in the caller's axis order when more than one axis is reduced. A single reduced axis is always accepted for any stride (`CU-K:328-339`, `CU-A:1-50`, `R:52-59`). For an F-order `[2, 3]` operand, axes `[1, 0]` are accepted, while `[0, 1]`, `_all`, and `_axes(None)` are refused; `to_contig` makes a full reduction answerable but does not sort caller axes. CPU accepts general strided/offset layouts, including unsorted and gapped caller axes (`CF/test_unraveled_arg_cpu.rs:35-200`).
- **CUDA nanarg readback**: `nanargmin`/`nanargmax` read the output back to detect the all-NaN sentinel (`CU-A:14-50`, `CU-A:103-108`), so they pay an output-sized device-to-host copy per call; plain arg rows do not. Unraveled `_all` pays one scalar readback; `_axes` pays none (`CU-A:42-50`, `R:56-59`).
- **CUDA output layout**: `layout_for_array_copy(&lm, K)` in `CU-P:317-329`, `CU-R:163-166`, `CU-R:220`, `CU-A:81`, and the scans, matching CPU. The CUDA module statement at `CU-L:249-253` that the plan is a "pure function of shape, strides and device default order" is not true for reductions: no reduction, arg, or scan kernel reads `default_order` (only `allclose` at `R:2362-2363` does). Do not copy that sentence into reduction docs.
- **`allclose_axes`** is `unimplemented!()` on every device (`C:811-823`, `CU-R:871-880`); it is out of scope but adjacent; do not advertise it.
- **Custom fold** (`reduce_all`/`reduce_axes`/`reduce_with_args`) is CPU-only; CUDA/HIP do not implement `OpReduceCustomAPI`. It is out of scope; if the module `//!` says "the expert-level functions expose the underlying fold machinery", qualifying the CPU-only support would be accurate, but leave it unless the writer touches the module text.

### 2.10 Caller hazards worth documenting (concise list)

1. `()` means different things for `_with_args` and `_axes`: `sum_with_args(&a, ())` reduces all axes (0-D), while `sum_axes(&a, ())` reduces nothing (same shape). Same for `unraveled_argmin_with_args(&a, ())` (all axes, `ndim` coordinate tensors) vs `unraveled_argmin_axes(&a, ())` (empty `Vec`). This is the most important call-form trap in the module.
2. `sum_axes(&a, (0, 1))` is a two-axis reduction; `sum_with_args(&a, (0, 1))` does not compile. Use `([0, 1], false)` or `[0, 1]` for `_with_args`. `(0, true)` means axis 0 with keepdims for `_with_args`, but does not compile for `_axes` (bool is not an axis).
3. `_axes(None)` is all axes into 0-D; `_axes(())` is no axes into the same shape. `_with_args(true)` is all axes plus keepdims; `_with_args(())` is all axes without keepdims.
4. `_axes` accepts `Some(axis)` (`Option<isize>`); `_with_args` does not. `_with_args` accepts `None` (as `Option<AxesIndex<isize>>`) but not `(None, true)`.
5. `_with_args` unsigned axes are cast with `as isize` and can wrap into a valid negative axis; `_axes` unsigned single/list axes use `TryFrom` and return an error. `_axes` tuple conversions panic on overflow. See section 7.
6. `arg*_axes` with multiple axes returns a flat index raveled over the caller's axis order, not over sorted axis order and not over the full tensor order; `argmin_axes(&a, [1, 0])` differs from `argmin_axes(&a, [0, 1])` when both axes have the same shape but values differ. Unraveled `_axes` coordinates are in caller order. `_all` coordinates are in ascending input-axis order.
7. `argmin`/`argmax` flat index is row-major (C-order) over the logical values even for F-order tensors and ColMajor devices (`R:77-78`; CPU passes `RowMajor` at `C:360-365`, `C:383-388`, `C:406-411`, `C:429-434`; CUDA logical C-order at `CU-A:1-50`). The memory layout does not change the index convention.
8. On CUDA/HIP, a multi-axis arg reduction whose caller axes are not a C-order block in caller order fails with `UnImplemented`; pass axes in C-order (e.g. use `to_contig` or reorder the axes). Single-axis reductions work for any stride.
9. `min`/`max` and `arg*` on an empty reduced set error; an empty output with nonempty reduced axes is legal and returns an empty tensor (`CF/test_argmax.rs:140-165`; `CF/test_unraveled_arg.rs:281-296`).
10. `mean`/`var`/`std`/`l2_norm` do not accept integer inputs; `min`/`max` do not accept bool/complex; `all`/`any` accept only bool; `count_nonzero` does not accept bool; bool sum is the trait method `.sum()` and returns `usize`.
11. `sum_with_dtype`/`var_with_dtype` etc. cast each element inside the accumulation (no materialized cast copy); `mean`/`var`/`std` `_with_dtype` require a real float output, so complex inputs cannot use them; `sum`/`prod` `_with_dtype` accept any `DTypeCastAPI` pair.
12. `var`/`std` with `M - correction <= 0` gives NaN by design (Array API); NumPy can give `inf`. `correction` is set only through a `VarArgs` literal.
13. `cumulative_*` reject 0-D input and n-D input with `axis = None`; `axis = None` works only for 1-D. No `out=`; no narrowing/widening: narrow integers keep their type and can overflow (debug panic on CPU; wrap on CUDA).
14. `TensorSumBoolAPI` methods require the trait in scope (it is in the prelude); `.sum()` on `Tensor<bool>` returns `usize`, not `T`; `rt::sum(&bool_tensor)` does not compile; `sum_with_dtype::<TOut>` does compile for bool.

---

## 3. Order class

### 3.1 Determination per anchor

Recommended class for every in-scope reduction, scan, and arg anchor is **(a)**, the exact one-liner:

`This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.`

| Anchor / group | Current order text | Recommended class | Evidence |
| --- | --- | --- | --- |
| Module header (`R:61-84`) | (b) warning div at 61-67, immediately qualified at 69-84 | Replace with an (a) family statement plus layout-inheritance prose; no warning div | Kernels never read `device.default_order()`; only `allclose` does, `R:2362-2363` |
| `sum`, `prod`, `mean`, `var`, `std`, `min`, `max`, `l2_norm`, `all`, `any`, `count_nonzero`, `argmin`, `argmax`, `nanargmin`, `nanargmax` (plain, `_all`, `_axes`, `_with_args`, `_with_dtype`, `_f`) | none (macro-generated pages are blank) | **(a)** on each full-tier anchor; variants minimal | CPU kernels take only layout and axes (`N:144-240`, `N:403-466`); CUDA kernels take only layout and axes (`CU-R`, `CU-A`, `CU-S`); `layout_for_array_copy(..., K)` in `N:217`, `NR:154`, `CU-P:317-329`, `CU-R:220`, `CU-A:81` |
| `unraveled_argmin`, `unraveled_argmax` (all forms) | module-level description only (`R:52-59`), no per-item text | **(a)**; flat-index/coordinate conventions are fixed by traversal rule, not by device order | `C:678-743`; `CF/test_unraveled_arg_cpu.rs:223-274` tests ColMajor parity; `R:52-59` |
| `var_with_args`, `std_with_args` | (a) one-liner at `R:988` and `R:1126` | keep (a) | Same kernels as plain var/std; `C:188-310` |
| `cumulative_sum`, `cumulative_prod` | (a) one-liner at `R:1605` and `R:1772` | keep (a) | CPU `N:403-466`; CUDA `CU-S:1-26`; no order input |
| `cumulative_sum_with_dtype`, `cumulative_prod_with_dtype` | none (minimal variant) | minimal variant; may omit the order line and point to the anchor, or repeat (a) if made full-tier | Same kernels; `C:919-960` |
| `TensorSumBoolAPI` methods | none | (a) in the trait doc; methods are minimal | `C:744-777`; `CU-R:603-624`; no default-order read |
| `reduce_all`, `reduce_axes`, `reduce_with_args` (adjacent, B owns) | `reduce_all` has (a) at `R:1313`; `reduce_axes`/`reduce_with_args` have no order statement at HEAD; all three are minimal/partial | **(b)** at the anchor level (warning div + per-order example + `order_semantics`), as the writer's in-flight edit does: a custom fold follows the input's K order and may reassociate partials, so a non-associative closure can differ for the same logical tensor created under the two orders | `R:1299-1316`, `R:1456-1476`; K-order fold and chunking (`N:144-178`, `NR:8-130`); no `default_order` read; CPU serial/Rayon implement `OpReduceCustomAPI` (`C:825-871`, `FA:910-959`), CUDA/HIP do not (`CU-R` has no custom row); the writer's in-flight edit adds `# Device support` (CPU-only) |
| `allclose` (adjacent, B owns) | (a) one-liner at `R:2410`; no per-function (b) div or per-order example at HEAD | **(b)**: broadcast uses the device default order; (a) only for equal-shape operands | `broadcast_layout(&la, &lb, device.default_order())` at `R:2362-2363`; row-major aligns from the last axis, column-major from the first (policy `SKILL.md:293-297`); the writer's in-flight edit adds the (b) div and a per-order example |

### 3.2 Why (a) holds

1. **No built-in reduction, scan, or arg kernel reads the device default order.** A search over `R`, `C`, `FA`, `N`, `NR`, `OP`, and `crates-device/rstsr-cuda/src/{reduce_ops,arg_ops,scan_ops,kernels/reduce_plan,kernels/reduce_arg,kernels/reduce_unary}.rs` finds `default_order` only at `R:2362-2363` (inside `allclose_all_f`). The device default order is a per-device field (`rstsr-core/src/device_cpu_serial/device.rs:6-21`). Custom folds do not read it either, but their non-associative results depend on the input's K order, which is why they are (b) at the anchor level.
2. **Traversal and output layout use K / the input layout, not the device order.** CPU whole-array reduction re-aligns with `TensorIterOrder::K` (`N:161`, `NR:47`); CPU axes reduction builds the output with `layout_for_array_copy(&lm, TensorIterOrder::K)` (`N:217-218`, `NR:154`); CUDA builds it with `layout_for_array_copy(&lm, TensorIterOrder::K)` (`CU-P:317-329`, `CU-R:163-166`, `CU-R:220`, `CU-A:81`), and the scans follow the same rule (`CU-S:1-26`). The module itself states that a newly allocated result keeps the input's axis arrangement (`R:137-139`, `R:69-73`) and `order_semantics` is linked at `R:84`.
3. **Arg flat indices use a fixed logical C-order, not the device order.** CPU `argmin_all`/`argmin_axes` pass `RowMajor` explicitly (`C:360-365`, `C:383-388`; max twins at `C:371-376`, `C:394-399`; nan twins at `C:401-437`), and `reduce_axes_arg_cmp_cpu_serial` ravels with `pseudo_shape.c()` when `order == RowMajor` (`N:939-963`). CUDA documents and implements logical C-order raveling (`CU-A:1-50`, `CU-K:328-383`). `CF/test_unraveled_arg_cpu.rs:223-274` confirms the flat index and coordinates for a ColMajor tensor. Unraveled `_all` coordinates are in ascending input-axis order; `_axes` coordinates are in caller axis order (`R:39-41`, `R:49-56`).
4. **The doc_draft layout example does not test a fixed input.** `DD/test_reduction.rs:347-373` creates the input with `arange(...).into_shape([2, 3, 4])` after `device.set_default_order(RowMajor)` and again after `set_default_order(ColMajor)`. Those are two different inputs: the first row-major, the second column-major. The test therefore demonstrates input-layout inheritance, not a behavior change of the reduction itself. The first output line (`2-Dim (dyn), contiguous: Cc` / `Ff`) is asserted with `starts_with` (`:363`, `:371`); the displayed second line (`shape: [2, 4], stride: [4, 1]` / `[1, 2]`) is not asserted.
5. **`tensor_from_nested!` always builds row-major input** (`rstsr-core/src/tensor/creation.rs:3572-3602`; policy `SKILL.md:299-300`). A reduction on such a tensor keeps C-order even when the device default order is ColMajor. This is the concrete counterexample to the module's current parenthetical claim that outputs are "C-contiguous under [`RowMajor`], F-contiguous under [`ColMajor`]" (`R:72-73`): that holds only when the input itself was created under that order (for example by `arange().into_shape(...)`), not for a fixed row-major input under ColMajor.

### 3.3 What actually changes when the default order changes

- For a fixed input and fixed device state, nothing changes in reduction/scan values, arg indices, tie resolution, empty behavior, or output layout. Switching `device.default_order()` alone leaves all in-scope results identical.
- What can change is the **input** produced by an order-dependent creator (`arange`, `zeros`, `ones`, `into_shape`, and similar; `tensor_from_nested!` is the exception because it is always row-major). Reductions then keep that input's arrangement: a C-order input yields a C-contiguous result in the kept-axes space, and an F-order input yields an F-contiguous result, on every device and under either device default order.
- `allclose` is different because it broadcasts its two operands using `device.default_order()` (`R:2362-2363`). With equal-shape operands the result is order-independent; with operands that need broadcasting, a shape that broadcasts under RowMajor may fail or broadcast differently under ColMajor. This is an adjacent item, but the module order notice must not claim that every function in the module is order-independent without qualifying `allclose`.
- Custom folds (`reduce_all`/`reduce_axes`/`reduce_with_args`) are adjacent and B's scope; they fold in the input's K order and may chunk/reassociate, so a non-associative closure can give different values for the same logical tensor when the input was created under a different order. They should carry (b) notices at the anchor level, as the in-flight edit does.
- A separate process-wide iterator knob exists: `TensorIterOrder::default()` is initialized to `K` (`rstsr-common/src/flags.rs:106-160`) and is unrelated to `device.default_order()`. CPU serial and Rayon `_axes` reductions re-lay the output to `TensorIterOrder::default()` if it is not `K` (`N:379-391`, `NR:351-352`), and the unraveled/arg kernels use `TensorIterOrder::default()` for their output layout (`N:883-886`, `N:1013-1016`), while CUDA always uses `K`. Under the documented default (`K`) this is invisible. The policy (a) statement concerns device default orders and remains true; the writer should not imply that the process-wide iterator order is the device order.

### 3.4 Recommended wording approach

- Module `//!`: remove the (b) div at `R:61-67`. Keep a short order paragraph that (i) states the (a) behavior for reductions and scans, (ii) states that a newly allocated result keeps the input's axis arrangement (C-contiguous over the kept axes for a row-major input, F-contiguous for a column-major input) independent of the device default order, (iii) explains that the C/F layout example arises from creating the input under each order (or replace it with a fixed row-major `tensor_from_nested!` example), (iv) says arg flat indices are row-major logical C-order on every device/order, and (v) links `order_semantics` and qualifies `allclose` for broadcast operands. This replaces both the contradictory (b) div and the imprecise "same tensor created under the two device default orders" sentence (`R:71-73`).
- Each full-tier anchor: add the exact (a) one-liner. For anchors documented by the writer (or by generated docs), place it after the summary as in `var_with_args` (`R:988`), `cumulative_sum` (`R:1605`), and the C1/C2 exemplars.
- `# Returns`: state the output layout rule (input axis arrangement, C/F by input layout, independent of device default order) and the shape/keepdims rule. Policy §4 says the Returns section owns the concrete layout contract, so the order one-liner alone is not enough for a reader who needs the layout.
- Do not use the exact (c) sentence anywhere in this module. It says "the memory layout of a newly allocated result follows the device default order", which is false for `tensor_from_nested!` and for any fixed row-major input under ColMajor.
- If the layout example remains, extend `DD/doc_reduction_order` to assert both displayed lines with `format!("{:?}", layout)` equality (not only `starts_with`), and add a fixed-input case: create `a = tensor_from_nested!` once, reduce under RowMajor and under ColMajor, and assert both outputs have the same C layout. If the writer keeps a sentence about "a newly allocated result keeps the input's axis arrangement", the test should show both the inherited C output and the inherited F output.

---

## 4. Counterparts

### 4.1 Array API (2024.12 and 2025.12 stubs)

All signatures below are identical in `_2024_12` and `_2025_12` (verified by comparing the stub files; only line numbers changed). Existing links in `var_with_args`, `std_with_args`, `cumulative_sum`, and `cumulative_prod` use `2024.12` and are grandfathered. New or rewritten accordance sections should use `/latest/` per policy (`SKILL.md:447-453`). Citations are to the 2024.12 files where each signature/rule was read. Use `https://data-apis.org/array-api/latest/API_specification/generated/array_api.<name>.html` for new links, and the 2024.12 URL only when preserving an existing grandfathered anchor.

| Function | Array API signature (2024.12) | File:line | Semantics relevant to RSTSR |
| --- | --- | --- | --- |
| `sum` | `sum(x, /, *, axis=None, dtype=None, keepdims=False)` | `API/statistical_functions.py:362-369` | numeric `x`; axis int or tuple; empty sum 0 (`:403`); small-int widening when `dtype=None` (`:381-384`); complex supported (`:406-408`) |
| `prod` | `prod(x, /, *, axis=None, dtype=None, keepdims=False)` | `API/statistical_functions.py:267-274` | numeric `x`; empty product 1 (`:308`); same widening rule as sum (`:286-289`) |
| `mean` | `mean(x, /, *, axis=None, keepdims=False)` | `API/statistical_functions.py:172-178` | `x` floating; integers may be accepted with default float output (`:196-197` note); empty mean NaN (`:206`); NaN propagates (`:207`); complex NaN rules (`:209-216`); **no `dtype` parameter** |
| `std` | `std(x, /, *, axis=None, correction=0.0, keepdims=False)` | `API/statistical_functions.py:320-327` | `x` real-valued floating (integers may be accepted, `:344-346` note); `N - correction <= 0` gives NaN (`:357`); NaN propagates (`:358`); returned dtype same as `x` (`:345`) |
| `var` | `var(x, /, *, axis=None, correction=0.0, keepdims=False)` | `API/statistical_functions.py:415-422` | real-valued floating input; `N - correction <= 0` gives NaN (`:453`); NaN propagates (`:454`); no `dtype` |
| `min` | `min(x, /, *, axis=None, keepdims=False)` | `API/statistical_functions.py:223-229` | real-valued; NaN propagates (`:260`); empty is implementation-defined, may raise (`:250`); signed-zero order is implementation-defined (`:252`) |
| `max` | `max(x, /, *, axis=None, keepdims=False)` | `API/statistical_functions.py:128-134` | real-valued; NaN propagates (`:165`); empty implementation-defined, may raise (`:155`); signed-zero order implementation-defined (`:157`) |
| `argmin` | `argmin(x, /, *, axis: Optional[int] = None, keepdims=False)` | `API/searching_functions.py:32` | real-valued `x`; axis single int only; first occurrence on ties (`:36`); no NaN rule; no multi-axis; empty unspecified; returns default index dtype |
| `argmax` | `argmax(x, /, *, axis: Optional[int] = None, keepdims=False)` | `API/searching_functions.py:7` | same, first occurrence (`:11`) |
| `count_nonzero` | `count_nonzero(x, /, *, axis=None, keepdims=False)` | `API/searching_functions.py:57-63` | axis int or tuple; complex nonzero if either component is nonzero (`:84`); bool True counted (`:85`); empty count 0; returns default index dtype |
| `all` | `all(x, /, *, axis=None, keepdims=False)` | `API/utility_functions.py:7-13` | truthiness: inf, -inf, NaN must be True (`:12`); complex nonzero truthy (`:15`); empty True (`:24`); bool output |
| `any` | `any(x, /, *, axis=None, keepdims=False)` | `API/utility_functions.py:48-54` | truthiness; empty False (`:65`); bool output |
| `cumulative_sum` | `cumulative_sum(x, /, *, axis=None, dtype=None, include_initial=False)` | `API/statistical_functions.py:71-77` | `x` one or more dims; 0-D behavior unspecified (`:115`); axis None only 1-D (`:90`); shape/initial rule (`:105-109`); small-int widening with `dtype=None` (`:92-97`) |
| `cumulative_prod` | `cumulative_prod(x, /, *, axis=None, dtype=None, include_initial=False)` | `API/statistical_functions.py:17-23` | same, multiplicative identity |
| `vector_norm` | `vector_norm(x, /, *, axis=None, keepdims=False, ord=2)` | `API/linalg.py:791-798` | floating `x`; `ord` supports 2, 1, inf, -inf, p-norms; complex output real; axis int or tuple. RSTSR `l2_norm` covers only `ord = 2` and rejects integer input |

URLs: `https://data-apis.org/array-api/latest/API_specification/generated/array_api.<fn>.html`, and for the norm `.../array_api.linalg.vector_norm.html`.

### 4.2 NumPy (pinned checkout v2.5.2; probes on 2.5.4)

| Function | NumPy signature (pinned source) | File:line | URL |
| --- | --- | --- | --- |
| `sum` | `sum(a, axis=None, dtype=None, out=None, keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue)` | `NP/numpy/_core/fromnumeric.py:2343` | `https://numpy.org/doc/stable/reference/generated/numpy.sum.html` |
| `prod` | `prod(a, axis=None, dtype=None, out=None, keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue)` | `NP/numpy/_core/fromnumeric.py:3326` | `numpy.prod.html` |
| `mean` | `mean(a, axis=None, dtype=None, out=None, keepdims=np._NoValue, *, where=np._NoValue)` | `NP/numpy/_core/fromnumeric.py:3738` | `numpy.mean.html` |
| `std` | `std(a, axis=None, dtype=None, out=None, ddof=0, keepdims=np._NoValue, *, where=np._NoValue, mean=np._NoValue, correction=np._NoValue)` | `NP/numpy/_core/fromnumeric.py:3872` | `numpy.std.html` |
| `var` | `var(a, axis=None, dtype=None, out=None, ddof=0, keepdims=np._NoValue, *, where=np._NoValue, mean=np._NoValue, correction=np._NoValue)` | `NP/numpy/_core/fromnumeric.py:4076` | `numpy.var.html` |
| `min` | `min(a, axis=None, out=None, keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue)` | `NP/numpy/_core/fromnumeric.py:3188` | `numpy.min.html` |
| `max` | `max(a, axis=None, out=None, keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue)` | `NP/numpy/_core/fromnumeric.py:3051` | `numpy.max.html` |
| `argmin` | `argmin(a, axis=None, out=None, *, keepdims=np._NoValue)` | `NP/numpy/_core/fromnumeric.py:1360` | `numpy.argmin.html` |
| `argmax` | `argmax(a, axis=None, out=None, *, keepdims=np._NoValue)` | `NP/numpy/_core/fromnumeric.py:1260` | `numpy.argmax.html` |
| `nanargmin` | `nanargmin(a, axis=None, out=None, *, keepdims=np._NoValue)` | `NP/numpy/lib/_nanfunctions_impl.py:511` | `numpy.nanargmin.html` |
| `nanargmax` | `nanargmax(a, axis=None, out=None, *, keepdims=np._NoValue)` | `NP/numpy/lib/_nanfunctions_impl.py:572` | `numpy.nanargmax.html` |
| `count_nonzero` | `count_nonzero(a, axis=None, *, keepdims=False)` | `NP/numpy/_core/numeric.py:484` | `numpy.count_nonzero.html` |
| `all` | `all(a, axis=None, out=None, keepdims=np._NoValue, *, where=np._NoValue)` | `NP/numpy/_core/fromnumeric.py:2587` | `numpy.all.html` |
| `any` | `any(a, axis=None, out=None, keepdims=np._NoValue, *, where=np._NoValue)` | `NP/numpy/_core/fromnumeric.py:2475` | `numpy.any.html` |
| `cumulative_sum` | `cumulative_sum(x, /, *, axis=None, dtype=None, out=None, include_initial=False)` | `NP/numpy/_core/fromnumeric.py:2788` | `numpy.cumulative_sum.html` |
| `cumulative_prod` | `cumulative_prod(x, /, *, axis=None, dtype=None, out=None, include_initial=False)` | `NP/numpy/_core/fromnumeric.py:2711` | `numpy.cumulative_prod.html` |
| `cumsum` (legacy) | `cumsum(a, axis=None, dtype=None, out=None)` | `NP/numpy/_core/fromnumeric.py:2877` | `numpy.cumsum.html` |
| `cumprod` (legacy) | `cumprod(a, axis=None, dtype=None, out=None)` | `NP/numpy/_core/fromnumeric.py:3451` | `numpy.cumprod.html` |
| `linalg.norm` | `norm(x, ord=None, axis=None, keepdims=False)` | `NP/numpy/linalg/_linalg.py:2599` | `numpy.linalg.norm.html` |

NumPy has no `unraveled_argmin`/`unraveled_argmax`; the closest composition is `np.unravel_index(np.argmin(x), x.shape)` for a full reduction only. NumPy has no `l2_norm` under that name; map to `np.linalg.norm` with `ord=2`. NumPy has no bool-sum trait returning `usize`; `np.sum(bool_array)` returns `int64`.

### 4.3 Confirmed differences

Each row is `confirmed` by a probe (numpy 2.5.4, warnings suppressed) and/or by RSTSR source. The last column is the recommended registry treatment in `rstsr-core/tests/tracking/numpy_differences.md` (format per `:11-24`: `##` heading and `intentional` / `bug` / `col-major-transfer` tag).

| ID | Difference | NumPy / Array API behavior | RSTSR behavior | Evidence | Tag / registry action |
| --- | --- | --- | --- | --- | --- |
| D1 | Plain `argmin`/`argmax` NaN policy | NumPy: the first NaN at any position wins (`argmin([3, nan, 1]) = 1`, `argmin([4, 2, nan, 5]) = 2`, `argmax([1, nan, 3]) = 1`, `argmax([1, 5, nan, 2]) = 2`); all-NaN returns 0. Array API does not specify NaN for argmin/argmax | A leading NaN poisons the result to 0; a later NaN is ignored (`argmin([3, nan, 1]) = 2`, `argmin([4, 2, nan, 5]) = 1`, `argmax([1, nan, 3]) = 2`, `argmax([1, 5, nan, 2]) = 1`); all-NaN returns 0; `nanargmin`/`nanargmax` are the NaN-skipping forms | Probe + `CF/test_argmin.rs:87-120`, `CF/test_argmax.rs:88-124`; `N:523-560`, `N:698-752`; `R:80-83` | **New entry.** The test comment calls the divergence deliberate (`CF/test_argmax.rs:92-95`), so `intentional`; if the maintainer wants NumPy parity, it is a `bug`. State prominently on the argmin/argmax anchors and in `# Notes of API accordance` |
| D2 | `var`/`std` when `M - correction <= 0` | NumPy: `var([1,2], ddof=2) = inf`, `std = inf`, `var([1,2], correction=2) = inf`, `var([1,2,3], ddof=3) = inf`; `var([2,2], ddof=2) = nan` (0/0). Array API: must be NaN | Always NaN (`var_correction_factor` returns NaN when `M - c <= 0`) | Probe + `OP:66-84`; `API/statistical_functions.py:357`, `:453` | **New entry**, `intentional` (Array API compliant) |
| D3 | `sum`/`prod` small-integer widening and `dtype` | NumPy: `sum(int8[100,100,100]) = 300` (int64), `prod(int16[200,200]) = 40000` (int64). Array API: small ints widen to default int when `dtype=None`; `dtype` is a keyword | No widening; plain forms return `T` and have no `dtype` keyword; `_with_dtype::<TOut>` is the explicit form (`sum_with_dtype`, `prod_with_dtype`); uint8 overflow wraps in release or panics in debug on CPU | Probe + `C:7-37`, `C:120-150`, `R:837-860`; `API/statistical_functions.py:381-384` | **New entry** for sum/prod, `intentional` (the existing cumulative entry `numpy_differences.md:282-296` covers only scans) |
| D4 | `cumulative_*` on 0-D input | NumPy: `cumulative_sum(np.array(3), axis=None)` and `cumsum` return shape `(1,)` with value 3. Array API: 0-D behavior unspecified/implementation-defined | `InvalidValue("zero-dimensional input is not supported for cumulative functions")` | Probe + `R:1565-1567`; `CF/test_cumulative.rs:124-139`; `API/statistical_functions.py:115` | **New entry** or extend the existing cumulative entry `numpy_differences.md:267-281`, `intentional` (Array API allows the rejection) |
| D5 | `count_nonzero` on bool | NumPy: counts `True` (`count_nonzero(bool[2]) = 2`). Array API: bool supported and counted (`API/searching_functions.py:85`) | Compile error: CPU/CUDA bounds exclude bool (`C:501-531`, `CU-R:577-601`); use `TensorSumBoolAPI::sum()` or `sum_with_dtype::<TOut>` instead | Source; probe for NumPy | **New entry**, tag decision needed: `bug` for the Array API conformance gap, or `intentional` if the trait sum is the sanctioned substitute. Record the bool alternative in the docs either way |
| D6 | bool `sum` surface | NumPy: `np.sum(bool)` returns int64; Array API `sum` expects numeric input and does not cover bool; RSTSR's generic `sum` is not implemented for bool | `.sum()`/`.sum_all()`/`.sum_axes()`/`.sum_with_args()` via `TensorSumBoolAPI` return `usize`/`Tensor<usize>`; no `rt::sum(bool)`; `sum_with_dtype::<TOut>` works | Source `R:2271-2333`; `CF/test_reduce_args.rs:163-177`; `CF/test_reduce_dtype.rs:94-107`; probe for NumPy | Record together with D5 or as an "RSTSR extension" note; `intentional` |
| D7 | `argmin`/`argmax` multiple axes and index raveling | NumPy: `axis` must be an integer; `argmax(x, axis=(0,1))` raises TypeError. Array API: `axis: Optional[int]` only | `_axes`/`_with_args` accept multi-axis lists/tuples; the flat index is raveled over the caller's reduced axes in caller order (`argmin_axes(&a, [1, 0])` uses ravel shape `[shape1, shape0]`); single-axis results match | Probe (`TypeError`) + `R:624-633`, `R:701-738`; `N:939-963`; `CF/test_unraveled_arg_cpu.rs:35-134` | **New entry**, `intentional` (extension; clarify caller-order raveling and the CUDA C-order gate) |
| D8 | `nanargmin`/`nanargmax` and `unraveled_arg*` are extensions | NumPy has `nanargmin`/`nanargmax` (axis int only) but no unraveled arg family; Array API has neither | `nanarg*` match NumPy's NaN-skipping and all-NaN message; RSTSR additionally accepts multi-axis; `unraveled_*` are RSTSR-only with coordinate outputs | `R:37-59`, `R:2069-2267`; `CF/test_nanargmin.rs:82-121`; probe for NumPy `nanargmin` | Document as RSTSR extensions; add an "unraveled argument reductions" extension note if the registry has a convention for extensions (D7 covers the multi-axis part) |
| D9 | `l2_norm` scope | NumPy `linalg.norm` supports `ord`, axis, integer input promotion; Array API `vector_norm` supports `ord` and requires floating input | `l2_norm` is fixed `ord = 2` only; input must be float/complex (`C:312-345`; `CU-R:357-386`); integers do not compile; empty norm is 0 | Source; probe (`np.linalg.norm([3,4]) = 5.0` for int input) | Map in `# Notes of API accordance`; optional registry entry only if `l2_norm` is treated as the counterpart of `linalg.norm` (`intentional` for the narrower surface) |
| D10 | Explicit axis on 0-D input | NumPy quirk (probe): `sum`, `min`, `max`, `all`, `any`, `argmin`, `argmax` accept `axis=0` or `axis=-1` on a 0-D array and return the scalar; `mean(0-D, axis=0)` raises AxisError. Array API leaves several 0-D cases unspecified | RSTSR uniformly raises AxisError for any explicit axis on a 0-D input; `_all`/`_axes(None)` work | Source `AX:390-423`; `N:180-236`; `CF/test_unraveled_arg.rs:267-276`; probe | Minor; either a short accordance note or a low-priority registry entry (`intentional`: uniform rule) |
| D11 | `mean`/`var`/`std`/`l2_norm` require float or complex input (no integer promotion) | NumPy promotes integer inputs to float (probe: mean/var/std on int lists work; norm on int works). Array API allows libraries to accept integers for mean/var/std (implementation-defined, default float output) but recommends floating input; vector_norm requires floating input | Integer inputs do not compile for `mean`/`var`/`std`/`l2_norm` (`C:152`, `C:188-248`, `C:312`; `CU-R:330-386`, `CU-R:728-770`); complex is supported by all four; `var`/`std` return `T::Real`; **update the existing entry `numpy_differences.md:190-203`**, which still says `Float`/`FloatConst`, to `ComplexFloat` and mention complex support and the real output for var/std | Source + probe | **Update existing entry**, `intentional`; note complex support is an RSTSR extension relative to the Array API's real-valued `std`/`var` input requirement but aligns with NumPy |
| D12 | `all`/`any` require a bool tensor | NumPy accepts truthy ints/floats; `all([nan, 1]) = True`, `any([nan, 0]) = True`. Array API also requires truthiness of numeric values (`API/utility_functions.py:11-18`) | Only `Tensor<bool>` compiles (`C:439-500`; `CU-R:528-575`) | Source + probe | **Update existing entry `numpy_differences.md:204-216`** to mention Array API as well as NumPy; `intentional` |
| D13 | Error kinds/messages for empty or all-NaN reductions | NumPy raises `ValueError` (messages `attempt to get argmin of an empty sequence`, `All-NaN slice encountered`, `zero-size array to reduction operation minimum which has no identity`); Array API min/max empty is implementation-defined, other empty cases vary | `InvalidValue` ("zero-size array is not supported for min/max", "All-NaN slice encountered") or `InvalidLayout` ("empty sequence is not allowed for reduce_arg.") | Probe + `C:48`, `C:66`, `C:88`, `C:107`; `N:776`, `N:847`, `N:562`; `CU-A:78`, `CU-A:126` | Covered generically by the error-taxonomy entry `numpy_differences.md:75-92`; add the specific phrases in each family's accordance prose where useful |
| D14 | `mean_with_dtype`, `var_with_dtype`, `std_with_dtype` are RSTSR extras | Array API `mean`, `var`, `std` have no `dtype` parameter; NumPy supports `dtype` for all three | RSTSR provides `*_with_dtype::<TOut>` (`R:835-946`); `mean`/`var`/`std` `_with_dtype` require a real-float `TOut`; `var`/`std` `_with_dtype` take a `VarArgs` (so correction is available) | Source; `API/statistical_functions.py:172-178`, `:320-327`, `:415-422`; `NP/numpy/_core/fromnumeric.py:3738`, `:3872`, `:4076` | State in accordance prose ("RSTSR extra relative to the Array API; NumPy's `dtype=` is the analogue"); no separate registry entry needed unless maintainers want one |
| D15 | `cumulative_*` dtype and `axis=None` for n-D | NumPy `cumsum`/`cumprod` flatten n-D when `axis=None`; `cumulative_sum`/`cumulative_prod` require axis for n-D; narrow ints widen when `dtype=None`; `out=` exists. Array API requires axis for n-D, widens small ints when `dtype=None`, has no `out` | RSTSR matches `cumulative_sum`/Array API on axis; no widening and no `out`; `_with_dtype` is the explicit form | Already documented at `R:1700-1708`, `R:1867-1875`; registry entries `numpy_differences.md:267-281` and `:282-296`; probe | Keep existing entries; add the 0-D point (D4) and mention Array API's widening rule explicitly (already in docs) |
| D16 | Signed-zero tie for `min`/`max` | Array API says the order of signed zeros is implementation-defined (`API/statistical_functions.py:157`, `:252`). NumPy probe: `min([-0.0, 0.0]) = +0.0`, `min([0.0, -0.0]) = -0.0` (later equal operand wins in that traversal) | `ext_min`/`ext_max` also return the second operand on equality (`ext_real.rs:24-56`), so the serial C-order result matches NumPy; with parallel/rayon chunking or F-order/other layouts the winning operand can differ; CUDA tie handling is not documented | Source + probe + Array API note | No primary registry entry recommended (behavior is traversal-dependent in both libraries and the spec leaves it open); docs should promise NaN propagation and "one of the tied values", not a sign |

### 4.4 Suspected or unverified differences

| Item | Status | Why |
| --- | --- | --- |
| CUDA/HIP reductions vs CPU on floats | **Suspected** (source-derived, no GPU run) | `CU-L:233-280` documents deterministic but differently ordered reductions, FMA default on, tolerance-based comparison; exact last-bit differences on real arrays not measured here. Docs must say "compare with tolerance; not guaranteed bit-identical to CPU" |
| CUDA/HIP cumulative floating NaN placement | **Suspected** | `CU-S:1-26` says grouped scans are tolerance-based, not CPU left-to-right order; no NaN-position test. CPU left-to-right behavior is source/test-derived (`N:403-466`) |
| CUDA min/max signed-zero tie | **Suspected** | Kernel tie handling is not documented; do not promise a sign |
| `count_nonzero` NaN counts as nonzero | **Suspected** (source logic `x != 0` with NaN, no dedicated probe) | Matches NumPy semantics in principle; no test in `CF/test_count_nonzero.rs` for NaN |
| `_axes(())` / `_with_args` empty-axes behavior on CUDA | **Suspected** | CPU logic supports it; CUDA plan supports empty axes via the `n_axes`/`n_contract` path but no CUDA test located; see 7 Q4 |
| `mean`/`var`/`std` `_with_dtype` on CUDA for complex inputs | **Confirmed no** (source): TOut must be `Float` and no complex-to-real cast exists (`CU-R:502-526`, `CU-R:772-829`; `rstsr-dtype-traits/src/promotion.rs`) | Document in device/dtype wording |

### 4.5 Unsupported NumPy/Array API parameters (for accordance prose)

- RSTSR has no `out=`, `where=`, `initial=`, `ddof=` (use `VarArgs.correction`), `mean=` (for std), or `correction=` on mean.
- NumPy `axis` semantics match RSTSR for value reductions, scans (with the n-D `axis=None` exception), and `count_nonzero`; for argmin/argmax RSTSR extends axis to lists/tuples.
- NumPy `keepdims` is supported through `ReduceArgs`/`VarArgs` (`_with_args`), not through the plain or `_axes` forms.
- NumPy `dtype=` is split into `_with_dtype::<TOut>` on the method/free-function surface; the plain forms always use `T` (or `T::Real` for var/std/l2_norm).
- Array API has no `nanarg*`, `unraveled_arg*`, `_all`, `_axes`, `_with_args`, `_f`, or `TensorSumBoolAPI`; map its keyword calls to RSTSR forms as in 4.6.

### 4.6 Mapping RSTSR forms to counterpart calls (for accordance examples)

| RSTSR form | NumPy equivalent | Array API equivalent |
| --- | --- | --- |
| `rt::sum(&a)` / `a.sum()` (scalar) | `np.sum(a)` (0-D/scalar result) | `sum(x)` |
| `rt::sum_axes(&a, axes)` | `np.sum(a, axis=axes)` | `sum(x, axis=axes)` |
| `rt::sum_with_args(&a, (axes, keepdims))` | `np.sum(a, axis=axes, keepdims=keepdims)` | `sum(x, axis=axes, keepdims=keepdims)` |
| `rt::sum_axes(&a, None)` / `rt::sum_with_args(&a, ())` | `np.sum(a)` (0-D result) | `sum(x)` |
| `a.sum_with_dtype::<TOut>(args)` | `np.sum(a, dtype=TOut, ...)` | `sum(x, dtype=TOut, ...)` |
| `rt::var_with_args(&a, VarArgs { correction: Some(c), .. })` | `np.var(a, ddof=c)` or `np.var(a, correction=c)` | `var(x, correction=c)` |
| `rt::cumulative_sum(&a, (axis, include_initial))` | `np.cumulative_sum(a, axis=axis, include_initial=include_initial)` (legacy `np.cumsum`) | `cumulative_sum(x, axis=axis, include_initial=include_initial)` |
| `rt::argmin_axes(&a, axis)` | `np.argmin(a, axis=axis)` (single axis) | `argmin(x, axis=axis)` |
| `rt::argmin(&a)` | `np.argmin(a)` | `argmin(x)` |
| `rt::unraveled_argmin(&a)` | `np.unravel_index(np.argmin(a), a.shape)` (full reduction only) | none |
| `rt::l2_norm(&a)` | `np.linalg.norm(a, ord=2)` | `vector_norm(x, ord=2)` |
| `a.sum()` on `Tensor<bool>` | `np.sum(a)` (int64) | `sum(x)` on numeric input (bool not covered) |

---

## 5. doc_draft status

### 5.1 Harness facts

- Entry binaries: `rstsr-core/tests/entry_row_cpu.rs` (uses `DeviceCpuSerial`, sets `RowMajor`) and `rstsr-core/tests/entry_row_faer.rs` (uses `DeviceFaer`, sets `RowMajor`); `rstsr-core/Cargo.toml:66-72` requires `row_major` and `faer` for the doc_draft test target. There is no ColMajor entry binary; tests that need ColMajor call `device.set_default_order(ColMajor)` inside the test and restore/use a cloned device.
- `rstsr-core/tests/doc_draft/mod.rs` declares `pub mod reduction;`; `DD/reduction/mod.rs` declares `pub mod test_cumulative;`, `pub mod test_reduce_custom;`, `pub mod test_reduction;` and `CATEGORY = "reduction"`.
- Tests use `use super::*;`, `use crate::TESTCFG;`, `static FUNC`, `crate::specify_test!`, and clone `TESTCFG.device`. All examples in `doc_draft` are compiled by the test target, so they must not use features outside the default feature set of that target.
- String-assertion convention: displayed doc output should be asserted with `format!("{}", value)` (or `format!("{:?}", layout)` for layouts); numeric/tolerance assertions alone are weaker and may not catch display drift. Existing modules mix both styles; the gaps below call out every displayed output that is not string-asserted.

### 5.2 Current coverage per anchor

| Anchor / doc item | doc_draft module and lines | What is shown/asserted today | Gaps relevant to the adaptive version |
| --- | --- | --- | --- |
| Module `//!` value example (`R:88-103`) | `DD/test_reduction.rs:7-39` (`doc_sum`) | `a.sum_axes(1)` printed `[ 6 15]`, to_vec and format asserted (`:20-21`); `a.sum_all()` printed `21`, numeric assert (`:24`); `rt::sum_axes(&a, 0)` printed `[ 5 7 9]`, format asserted (`:32`); `rt::sum(&a)` printed `21`, numeric assert (`:31`); `count_nonzero_axes(0)` printed `[ 2 2 2]`, format asserted (`:37`) | The displayed `// 21` for `rt::sum(&a)` has no `format!` assertion; add one if the module line is kept. No 0-D `_axes(None)`, no empty identity, no `_with_dtype` overflow, no bool sum |
| Module `//!` arg example (`R:107-118`) | `DD/test_reduction.rs:198-231` (`doc_argmax_allclose`) | `rt::argmax(&a)` printed `1`, numeric assert (`:213`); `rt::argmax_axes(&a, 0)` printed `[ 1 0 0]`, format assert (`:218`) | `rt::argmax(&a)` displayed `1` lacks a `format!` assertion. No NaN-policy, tie, multi-axis raveling, `_with_args` keepdims, or unraveled examples |
| Module `//!` with_args/with_dtype example (`R:122-135`) | `DD/test_reduction.rs:41-63` (`doc_with_args`) | `rt::sum_with_args(&a, ([0], true))` format-asserted (`:55`); `a.sum_with_dtype::<f64>(1)` format-asserted (`:59`) plus element asserts (`:60-61`) | Covered for these two calls; add `sum_with_args(())` and `sum_with_dtype` on an empty/narrow input if documented |
| Module `//!` layout example (`R:141-155`) | `DD/test_reduction.rs:347-373` (`doc_reduction_order`) | RowMajor input (created by `arange().into_shape` after `set_default_order`) printed with `starts_with("2-Dim (dyn), contiguous: Cc")` (`:363`); ColMajor input (created after `set_default_order(ColMajor)`) printed with `starts_with("... Ff")` (`:371`) | Second displayed line (`shape: [2, 4], stride: [4, 1], offset: 0`, and the Ff twin `[1, 2]`) is not asserted; no fixed-input invariance case; no explanation in the test comments that these are two different inputs |
| `ReduceArgs` example (`R:183-198`) | `DD/test_reduction.rs:65-84` (`doc_reduce_args`) | Shapes and `format!("{}", s)` for `([0], true)` asserted (`:78-82`); `true` gives shape `[1,1]`, scalar 21 asserted (`:77-79`) | No displayed outputs in the doc example; no `(None, true)` rejection (compile-fail, cannot be a doc test), no `AxesIndex`/`Vec`/array forms |
| `CumulativeArgs` example (`R:455-473`) | `DD/test_cumulative.rs:7-28` (`doc_cumulative_args`) | `cumulative_sum(&a, None)`/`true`, `(1, true)` shape and element checks (numeric) | No format assertions; if the type doc gains displayed output, add string asserts |
| `var_with_args` example and Overload List (`R:1004-1057`) | `DD/test_reduction.rs:277-318` (`doc_var_with_args`) | Formats asserted for `None` `"2.916666666666666"` (`:294`), `true` `"[[ 2.916666666666666]]"` (`:297`), `0` `"[ 2.25 2.25 2.25]"` (`:303`), `[0,1]` scalar format (`:307`), `(0,true)` `"[[ 2.25 2.25 2.25]]"` (`:310`), `VarArgs` correction `"3.499999999999999"` (`:316`) | No `AxesIndex`/`Some(axis)`/`(Vec<u32>, bool)` cases; no `M - correction <= 0` NaN case; no displayed layout/order example; no `_f` error case |
| `std_with_args` example and Overload List (`R:1142-1189`) | `DD/test_reduction.rs:320-345` (`doc_std_with_args`) | Formats asserted for `None` `"1.707825127659933"` (`:335`), `0` `"[ 1.5 1.5 1.5]"` (`:339`), correction `"1.8708286933869704"` (`:343`) | Same gaps; no `true` keepdims output shown/asserted |
| `cumulative_sum` example (`R:1619-1691`) | `DD/test_cumulative.rs:30-64` (`doc_cumulative_sum`) | All displayed forms format-asserted: `None`, `true`, axis `1`, `with_dtype`, `(0, true)`, `Some(0)` (`:36-64`) | No 0-D/n-D `axis=None` error case, no empty scan axis, no negative stride/broadcast example; comments still say `# Overload List` (`:55`) |
| `cumulative_prod` example (`R:1786-1858`) | `DD/test_cumulative.rs:66-100` (`doc_cumulative_prod`) | All displayed forms format-asserted (`:72-99`) | Same; comments still say `# Overload List` (`:89`) |
| `cumulative_*_with_dtype` anchors (`R:1914-1980`) | `DD/test_cumulative.rs:50-52`, `:86-88` (inside `doc_cumulative_sum`/`doc_cumulative_prod`) | `cumulative_sum_with_dtype::<f64>(0)` and `cumulative_prod_with_dtype::<f64>(0)` format-asserted | No module named after the anchors; no `_f` or error case; minimal docs may not need more than the parent example |
| `sum` family | `DD/test_reduction.rs` doc_sum/doc_with_args; `DD/test_cumulative.rs`; `CF/test_reduce_args.rs`, `CF/test_reduce_dtype.rs`, `CF/test_reduce_stride0.rs` | Basic `_axes`, `_all`, `rt::sum`, `_with_args`, `_with_dtype` | No doc_draft for empty sum, `_axes(None)` 0-D, `_axes(())` reduce-nothing, `sum_with_args(())`, bool `.sum()`, `_f` error |
| `prod` family | none | n/a | **No doc_draft module.** New `doc_prod` needed if documented |
| `mean` family | `DD/test_reduction.rs:86-101` (`doc_mean`) | `a.mean_axes(0)` printed `[ 2.5 3.5 4.5]`; only `mean_all() == 3.5` numeric (`:99`) | Displayed `[ 2.5 3.5 4.5]` not format-asserted; no empty NaN, complex input, `_with_dtype`, `_with_args` keepdims |
| `min`/`max` family | `DD/test_reduction.rs:103-119` (`doc_min_max`) | `a.max_axes(1)` printed `[ 9 10 8]`, to_vec asserted (`:114`); `min_all()==2.0` numeric (`:115`) | No format assertions; no NaN propagation, empty error (`_f`), `±0` tie, or keepdims |
| `var`/`std` plain family | `DD/test_reduction.rs:121-141` (`doc_std_var`) | `std_axes(None)`/`var_axes(None)` printed; tolerance asserts only (`:138-139`) | No format assertions; no empty NaN, keepdims, `_with_dtype`; `var_axes(None)` 0-D documented as scalar display |
| `all`/`any` family | `DD/test_reduction.rs:143-161` (`doc_all_any`) | prints `any_axes(1)` `[ true true true]`, `all_axes(1)` `[ false false true]`; to_vec asserts (`:152`, `:158`) | No format assertions; no empty identities, 0-D, bool-only restriction, `_with_args` |
| `count_nonzero` family | `DD/test_reduction.rs:163-178` (`doc_count_nonzero`); also `doc_sum` (`:35-37`) | prints `count_nonzero_axes(1)` `[ 2 3]`, to_vec assert (`:175`); `count_nonzero_axes(0)` format-asserted in `doc_sum` (`:37`) | No format assert in its own module; no empty 0, complex input, bool-unsupported note/test |
| `argmin`/`argmax` family | `DD/test_reduction.rs:180-196` (`doc_argmax`), `:198-231` (`doc_argmax_allclose`) | `argmax_all()` printed `7`, numeric (`:190`); `argmax` `1`, numeric (`:213`); `argmax_axes(0)` format-asserted (`:218`) | No plain-NaN-policy example, ties, flat-index-vs-F-order, multi-axis raveling, `_with_args` keepdims, `_f` empty error, or order test |
| `nanargmin`/`nanargmax` family | none | n/a | **No doc_draft module.** New `doc_nanarg` needed (NaN skipping, all-NaN `_f` error message, empty error, keepdims) |
| `l2_norm` family | none | n/a | **No doc_draft module.** New `doc_l2_norm` needed (real and complex, empty 0, `_axes`, keepdims) |
| `unraveled_argmin`/`unraveled_argmax` family | none | n/a | **No doc_draft module.** New `doc_unraveled_arg` needed (all forms, caller order `[1,0]` vs ascending, `_all` coordinate order, 0-D, empty axes to empty Vec, empty input error, ties/NaN, F-order full reduction on CPU) |
| `sum/prod/mean/var/std_with_dtype` | `DD/test_reduction.rs:57-61` (sum only); `DD/test_cumulative.rs:50-52`, `:86-88` (cumulative) | Only `sum_with_dtype::<f64>(1)` in doc_draft | New `doc_reduce_dtype` (or extend `doc_with_args`) for prod/mean/var/std, overflow anti-example (`u8` 200 x 300), correction, keepdims, bool sum with dtype |
| `TensorSumBoolAPI` | none in doc_draft | n/a | **No doc_draft module.** New `doc_bool_sum` (`sum()`, `sum_all()`, `sum_axes`, `sum_with_args`, `sum_with_dtype`) |
| `_f` fallible variants | none in doc_draft by design | n/a | If docs list exact error messages in `# Panics`, add `_f` assertions for the shown conditions (empty min/max, empty arg, all-NaN, cumulative 0-D/n-D) in the corresponding new modules; these also compile-check the error API |

### 5.3 New and extended doc_draft tests recommended

Each name is a proposed `mod` in the relevant `test_*.rs` file (or a new file registered in `DD/reduction/mod.rs`); every displayed `println!` output line in the new docs must have a matching `assert_eq!(format!(...), ...)` (or layout `format!("{:?}")`) here.

1. `test_reduction.rs` extend `doc_sum`: empty `sum` (`sum_all == 0`, `_axes` over an empty axis), `_axes(None)` 0-D shape `[]`, `_axes(())` same-shape copy, `sum_with_args(())` 0-D, `sum_with_args(true)` shape `(1, 1)`, `u8` anti-overflow `sum_with_dtype::<u64>(())` (mirror `CF/test_reduce_dtype.rs:22-25`), and displayed strings for each. If module docs state `sum_axes(())` reduce-nothing, this is the test that verifies it on both entry devices.
2. New `doc_prod` in `test_reduction.rs` (or `test_prod.rs`): empty product `1`, `_axes`, `_with_args` keepdims, `_with_dtype::<f64>` on narrow integers.
3. Extend `doc_mean`: format assertion `"[ 2.5 3.5 4.5]"` for `mean_axes(0)`; empty mean printed as `NaN`; `mean_with_dtype::<f64>` on an integer tensor; complex input maybe in a separate test if complex display is stable.
4. Extend `doc_min_max`: format assertions for `max_axes(1)`/`max_all`/`min_all`; NaN propagation display; empty `_f` returns `InvalidValue` (assert error kind/message only if docs quote it); `±0` tie warning case only if docs mention it.
5. Extend `doc_all_any`: format assertions for bool outputs (check actual display such as `[ true true true]`), empty identities for `all`/`any` on zero-size input, 0-D input, and `all_axes(None)` 0-D shape.
6. Extend `doc_std_var`: format assertions for `std_axes(None)`/`var_axes(None)`; empty NaN; keepdims; `_with_dtype`; complex input output real; correction via `var_with_args` covered by `doc_var_with_args` already.
7. Extend `doc_count_nonzero`: own-module format assertion `"[ 2 3]"`; empty count `0`; complex counting; a doc-level note that bool is not supported (cannot compile-fail in a doc test; a prose note suffices).
8. New `doc_arg_policy` (or extend `doc_argmax`): plain NaN behavior (e.g. `argmin([3.0, NaN, 1.0]) == 2`, `argmax([1.0, NaN, 3.0]) == 2`, leading NaN to 0, all-NaN to 0), ties first occurrence, multi-axis caller-order raveling (`argmin_axes(&a, [1, 0])` vs `[0, 1]`), `_with_args` keepdims shape, empty `_f` error message, 0-D 0.
9. New `doc_nanarg` (or `test_nanarg.rs`): `nanargmin([1.0, NaN, 0.0]) == 2`; all-NaN `_f` error `InvalidValue("All-NaN slice encountered")`; empty `_f` error `InvalidLayout("empty sequence is not allowed for reduce_arg.")`; `_axes` and `_with_args` keepdims.
10. New `doc_unraveled_arg` (or `test_unraveled_arg.rs`): all forms for a 2-D/3-D input; `_all` coordinate order; `_axes` caller order `[1, 0]` vs `[0, 1]`; `_with_args(())` means all axes vs `_with_args(([], false))` empty; `_axes(())` empty Vec; 0-D `_all` empty coordinate and 0-D all-axes empty Vec; empty reduced axis `_f` error; ties and plain NaN policy; F-order input full reduction on CPU; keepdims shapes. This is the largest new module.
11. New `doc_l2_norm`: real and complex input, empty 0, `_axes`/`_with_args`, keepdims, `T::Real` output type.
12. New `doc_reduce_dtype` (or extend `test_reduction.rs` via `doc_with_args`): `prod_with_dtype`, `mean_with_dtype`, `var_with_dtype` (with `VarArgs` correction), `std_with_dtype`, overflow anti-example, keepdims, bool `sum_with_dtype`, and free-function call with annotated return type (mirror `CF/test_reduce_dtype.rs:33`).
13. New `doc_bool_sum`: `b.sum()`/`b.sum_all()` scalar `usize`, `b.sum_axes`, `b.sum_with_args` (keepdims), `b.sum_with_dtype::<usize>`; empty bool tensor `0`; `sum_axes(None)` 0-D.
14. Extend `doc_cumulative_sum`/`doc_cumulative_prod`: 0-D `_f` error, n-D `axis=None` `_f` error, out-of-range axis `_f` error, empty scan axis with/without `include_initial`, negative axis, negative-stride input; remove stale `# Overload List` comments or rename them to "extra call forms".
15. Extend `doc_reduction_order`: assert the full displayed layout line (both `shape`/`stride` lines), and add a fixed-input case using `tensor_from_nested!` (or `to_contig(RowMajor)` then reduce under ColMajor) showing that the output layout stays C under both device default orders. If module text keeps an F-order example, also show an F-order input reduced under RowMajor yielding F output.
16. Extend `doc_var_with_args`/`doc_std_with_args`: `M - correction <= 0` gives NaN; keepdims output; `(Vec<u32>, bool)` or `AxesIndex` form if documented; no need to test non-compiling forms.

---

## 6. Doc defects

### 6.1 Macro-generated surface has no docs

The largest defect: every function generated by `trait_reduction!`, `trait_reduction_with_args!`, `trait_reduction_dtype!`, `trait_reduction_dtype_varstd!`, `trait_reduction_arg!`, `trait_reduction_arg_with_args!`, and every method they emit, plus `TensorSumBoolAPI`, have zero doc comments (`R:580-760`, `R:835-957`, `R:2069-2267`, `R:2271-2329`). Only the module `//!` and the hand-written `var_with_args`/`std_with_args`/cumulative anchors carry prose. Consequences: rustdoc pages for `rt::sum`, `TensorAny::sum`, `rt::argmin`, `rt::unraveled_argmin`, `rt::var_with_dtype`, `Tensor<bool>::sum`, etc. show no summary, no order statement, no Parameters/Returns/Examples/accordance/device/panics. The module family list at `R:3-18` only omits some of these; a reader landing on a blank page cannot discover the contract. Policy §9 requires `rt::` free fns and `TensorAny` methods as full-tier anchors, and §1.3 exempts only macro-generated operator traits, not these free functions. The operator-module precedent (`doc_coverage.csv:63`, `tensor/operators/` module docs) does not by itself cover the `rt::` surface.

### 6.2 Module header statements contradicted by source

1. **Contradictory order notice.** `R:61-67` emits the (b) warning div ("This function behaves differently ...") and `R:69-84` immediately says it concerns memory arrangement only and "The values themselves do not depend on the order". The child anchors `R:988`, `R:1126`, `R:1605`, `R:1772` use the (a) one-liner. Reductions and scans have no order-dependent values or arg indices; see section 3.
2. **Wrong layout parenthetical.** `R:72-73`: "so the same tensor created under the two device default orders yields outputs with matching layouts (C-contiguous under [`RowMajor`], F-contiguous under [`ColMajor`])". A fixed row-major input yields a C-contiguous result under ColMajor too (`N:217-218`; `tensor_from_nested!` is always row-major, `creation.rs:3572-3602`). Only inputs created by an order-dependent constructor (`arange`, `into_shape`) differ. `R:137-139` repeats the same conflation ("keeps the input's axis arrangement, so it inherits the input's memory order (C-contiguous under RowMajor, F-contiguous under ColMajor)") without saying that the example created a new input under each order.
3. **Wrong macro attribution.** `R:32-35` says "`argmin`, `argmax`, and their `unraveled_` variants from the `trait_reduction_arg!` macro". `argmin`/`argmax` come from `trait_reduction!` (`R:773-774`); only `unraveled_argmin`/`unraveled_argmax` come from `trait_reduction_arg!` (`R:2244-2267`).
4. **Incomplete family list.** `R:3-6` omits `unraveled_argmin`/`unraveled_argmax` and bool `.sum()`; `R:15-17` names the dtype families in parentheses but does not state that `_with_args` is absent for var/std in the macro and hand-written instead (it says "var/std take `VarArgs`" at 13-14, which is correct for the with_args form but the preceding sentence "`<fam>_with_args(tensor, args)`: the same" reads as generated for all).
5. **Overstated traversal description.** `R:78-80`: "Reductions over `axis = None` ... visit the elements in the flattened order of the input." The kernels re-align to K order (`N:161`) and use an 8-lane unrolled fold for contiguous slices (`N:144-178`), Rayon chunks (`NR:8-130`), and a CUDA reduction plan with FMA (`CU-L:233-280`). Mathematical results are order-independent; floating rounding and signed-zero ties are not guaranteed to match a literal left-to-right visit. Do not promise a traversal order in prose meant to be a contract.
6. **No distinction between device default order and global iterator order.** The module implies only device order matters; the process-wide `TensorIterOrder::default()` also affects CPU `_axes` output layout if changed from `K` (`N:379-391`, `NR:351-352`). Under standard settings (`K`) this is invisible; if the writer keeps "K order" wording, qualify it as the process-wide default iterator order (initially `K`), not the device default order.
7. **Missing empty-input, dtype, and NaN contracts.** The module lists forms but not the empty identities (`sum` 0, `prod` 1, `mean`/`var`/`std` NaN, `min`/`max` and arg error), not the dtype requirements (float/complex only for mean/var/std/l2_norm; bool-only all/any; non-bool count_nonzero; no int promotion), not the plain argmin/argmax NaN rule, and not the `M - correction <= 0` NaN rule. These are the facts a caller most often gets wrong.
8. **No Panics/error summary.** The module does not state that non-`_f` forms panic on device errors, nor the error kinds for empty min/max/arg, all-NaN nanarg, duplicate axes, or cumulative 0-D/n-D `axis=None`.
9. **No device support.** Nothing in `//!` says that custom folds are CPU-only, `allclose_axes` is unimplemented, CUDA/HIP exclude i128/u128/half in reductions, integer overflow differs by device/build, or that CUDA/HIP arg multi-axis caller-order gate applies (the gate is mentioned only for unraveled at `R:52-59`, not for raveled arg).
10. **No `# Notes of API accordance`.** The module has no Array-API/NumPy/RSTSR mapping for the families; only hand-written anchors have them.
11. **Duplicate/overlapping prose inside the header.** The arg paragraph (`R:32-35`), unraveled paragraph (`R:37-59`), and order paragraph (`R:69-84`) overlap on ties/NaN/order; once anchor docs exist, the module should orient and link rather than restate.
12. **Examples are not fully test-pinned.** The module example line `// 21` for `rt::sum(&a)` (R:96) lacks a format assertion in `doc_sum`; the arg example `// 1` (R:113) lacks a format assertion; the layout example's second line (R:148, R:154) is not asserted. The layout example's two inputs are created under different orders; the split should be explained.

### 6.3 Argument type docs

**`ReduceArgs` (`R:161-198`)**
- `# Notes of API accordance` (178-181) cites only `array-api`; no NumPy triple, no link to Array API/NumPy signatures; the policy triple format is not met (it is a type, so the strict anchor requirement may not apply, but a cross-reference to the family anchors and NumPy `axis`/`keepdims` is useful).
- Accepted forms are undocumented on the type page. Only the `()` vs `AxesIndex::from(())` note (174-176) exists; there is no list of `From` impls, so readers cannot discover `bool` shorthand, integer/list forms, `(axes, keepdims)`, or accepted integer types without reading source. `# Parameters` says only "axes: axes to reduce; `AxesIndex::None` reduces everything. Negative values count from the back." It does not mention `Vec`, arrays, `Option<AxesIndex>`, or that `(0, 1)` is not an axes pair.
- The default is stated three times (163-164, 168, 174-176) and the `keepdims` rule is repeated in the module header (12-13) and anchors.
- The example (183-198) shows only `true` and `([0], true)`; no `()` vs empty-axes contrast, no `AxesIndex` or `Vec` form, no `keepdims` shape explanation beyond comments.
- No `# See also` to `sum_with_args`, `var_with_args`, `var`, etc.; no mention that `VarArgs` repeats these forms plus `correction`.
- No warning that unsigned `From` impls use `as isize` and can wrap (see 7 Q1); no warning that `_with_args` tuple axes are not accepted.
- Doc quality: summary and Parameters are accurate as far as they go; the `AxesIndex::from(())` note is valuable and should be kept (corrected/expanded to mention `(AxesIndex::from(()), false)` and `([], false)` for `_with_args`).

**`VarArgs` (`R:372-392`)**
- No `# Parameters`, `# Returns`, `# Examples`, or `# See also`; only a five-line summary and a field doc on `correction`. The fields `axes` and `keepdims` have no field docs on `VarArgs` (they inherit meaning from `ReduceArgs` but the type does not link it).
- "default `0`" (R:375) conflicts with the source default `correction: None` (R:388-392). `Some(0.0)` and `None` are equivalent for finite `M`, but the field type and default should be stated accurately.
- `correction` doc (381-384) explains the f64 choice but not the `M - correction <= 0` NaN rule (that is in the summary) nor the NumPy `inf` divergence; no note that correction is set only via a `VarArgs` literal.
- Does not state input restrictions (`T: ComplexFloat + FromPrimitive`, complex allowed, integers do not compile) or output type (`T::Real`) or the `var`/`std` mapping to NumPy `ddof`/`correction`.
- `Default` manual impl (388-392) is not mentioned in docs (unlike `CumulativeArgs`, where the derived default is explained in a comment at 474).
- No mention of `Default` vs `Option<AxesIndex>` in `From`; accepted forms list missing (same set as `ReduceArgs`).

**`CumulativeArgs` (`R:434-538`)**
- Top prose (436-439), `axis` parameter (443-444), and the cumulative anchors (`R:1607-1612`, `R:1774-1779`) repeat the 1-D/0-D rules; consolidate into one canonical place (type owns rules; anchors state Panics).
- `# Notes of API accordance` (449-453) cites only `array-api`, no NumPy, no difference prose beyond "spells both as keyword arguments".
- No accepted-forms list; the anchors carry duplicate Overload Lists and inconsistent inline bullets (e.g., `cumulative_sum` inline bullet at 1610-1612 omits `Option<isize>` and `(Option<isize>, bool)`, while its Overload List at 1655-1664 includes them).
- Does not state that `include_initial` prepends the identity for empty `M` (axis size 1) or that `axis = None` requires 1-D (top prose says it, but the field doc at 443 does not cross-reference the Panics).
- No `# See also` to `cumulative_sum`/`cumulative_prod`, no mention of `_with_dtype` or `out=` absence.
- `axis: Option<isize>` accepted forms (`Option<isize>` and pairs) are not listed; the `bool` shorthand is explained at 489 only in an impl comment, not in the type doc (it appears in examples).
- Minor: the type doc uses lowercase "array-api" (R:451) while other docs use "Array-API" (R:1060, R:1695); normalize to the policy label.

### 6.4 `var_with_args` and `std_with_args`

- **Legacy `# Overload List`** at `R:1021-1057` and `R:1159-1191` duplicates the parameter-level `Overloads:` bullets (`R:995-997`, `R:1133-1135`) and the type docs. Policy §6 requires one canonical presentation; remove both lists (the executable coverage in `doc_var_with_args`/`doc_std_with_args` can remain).
- **Incomplete and inconsistent overload descriptions.** The inline bullet says "an integer or integer list (the reduced axes), or an `(axes, keepdims)` pair" without naming accepted types; the Overload List adds `isize`/`i32`/`i64`/`usize` and container variants, but still omits standalone `AxesIndex<isize>`, `Option<AxesIndex<isize>>`/`None`, and `Some(axis)` (not accepted), and does not list `(Vec<u32>, bool)` containers. It lists `()` or `None` correctly. Consolidate into one bullet under `args` plus a pointer to the `VarArgs` doc, and put the full accepted-form table on `VarArgs`.
- **`# Returns` incomplete.** `R:999-1002` and `R:1137-1140` say only "A new owned tensor `Tensor<B::TOut, B, IxD>`; the input is not consumed and no view of it is kept." They do not state `B::TOut = T::Real`, the shape rule (reduced axes dropped or kept as size-1), or the layout rule (input axis arrangement; C/F by input layout). The user cannot tell from Returns what dtype or layout they get.
- **No `# Device support`.** CPU serial, CPU Rayon/faer (same dtype rules plus `Send + Sync`), CUDA/HIP (same families, half/i128/u128 exclusions, no `_with_dtype` complex input), floating accumulation tolerance, and overflow behavior are absent. This matters because `var`/`std` are used for large reductions and the docs currently promise "No input-sized intermediate is created" (good) but not reproducibility.
- **No input dtype statement.** Both anchors are generic over `T` in the signature but the bounds require `ComplexFloat + FromPrimitive` (`C:188-310`; `R:888-893` block); integers do not compile, complex is accepted with real output (`T::Real`). The docs do not say this anywhere.
- **`# Panics` incomplete.** `R:1067-1071` and `R:1201-1205` say only "Panics if an axis is out of range." Duplicate axes raise `InvalidValue` (`dim_split_axes` → `normalize_axes_index`, `AX:390-423`) on the non-`_f` form; `_f` forms return `Err` for all device errors. State "Panics if an axis is out of range or duplicated" and point to `var_with_args_f`/`std_with_args_f` (already present).
- **Accordance differences missing.** The `# Notes of API accordance` sections do not mention: (i) `M - correction <= 0` is NaN in RSTSR/Array API but can be `inf` in NumPy (`D2`); (ii) integer inputs are rejected rather than promoted (`D11`); (iii) complex inputs yield real output, while the Array API stubs describe real-valued input and NumPy accepts complex (`D11`); (iv) `correction` is `f64` `Option` and is not a keyword; (v) `dtype` is absent on this form but available as `var_with_dtype`/`std_with_dtype` (the sentence "There is no `dtype` / `out` / `where` parameter" at `R:1063-1064` can be read as "no dtype anywhere"; add "on this form; use [`var_with_dtype`]").
- **`std_with_args` duplicates the entire Parameters/Overload block** of `var_with_args` (`R:1128-1135` repeats `R:990-997`; `R:1192-1199` repeats `R:1058-1066`). Keep the square-root/correction formula and a pointer to `var_with_args` for shared args, or clearly mark the block as identical; current duplication violates the consolidation goal.
- **Dead-end See-also references.** `# See also` links `[`var`]`, `[`var_all`]`, `[`var_axes`]`, `[`var_with_dtype`]`, `TensorAny::var_with_args` etc. (`R:1080-1090`); these links resolve in rustdoc but target currently blank pages. They become useful only after generated docs land; note this dependency in the C3 plan.

### 6.5 `cumulative_sum` and `cumulative_prod`

- **Legacy `# Overload List`** at `R:1655-1692` and `R:1822-1859` duplicates the inline `Overloads:` bullet (`R:1610-1612`, `R:1777-1779`) and `CumulativeArgs`; remove.
- **Inline Overloads bullet incomplete.** `R:1610-1612` and `R:1777-1779` omit the `Option<isize>` and `(Option<isize>, bool)` forms that the Overload List includes, and do not list accepted integer types. Make one canonical bullet under `args` (or move accepted forms to `CumulativeArgs`) and keep the example coverage in doc_draft.
- **No `# Device support`.** CPU serial/Rayon, CUDA/HIP grouped scans (floating tolerance, half excluded, integer wrap in every build profile), output layout, and zero-size behavior are absent. The module comment at `CU-S:1-26` is the only device description.
- **`# Returns` lacks layout.** `R:1614-1617` and `R:1781-1784` state `B::TOut = T` and the shape change for `include_initial`, but not that the result layout is the input's K arrangement with the scan axis grown (independent of device default order). Add the layout statement.
- **Accordance omissions.** The 2024.12 links are grandfathered; if the sections are rewritten, use `/latest/` per policy. The differences section at `R:1700-1708`/`R:1867-1875` is good (narrow int no widening, n-D `axis=None`, no `out`), but does not state the 0-D difference (NumPy returns shape `(1,)`, RSTSR rejects; Array API leaves 0-D behavior unspecified) or that narrow ints also do not widen relative to the Array API `dtype=None` rule (it says "NumPy and array-api" so it does; keep). It also should mention that `cumulative_sum`/`cumulative_prod` have no `out=` (present) and that only a single axis is accepted (present through Parameters).
- **`_with_dtype` minimal pages.** `R:1914-1980` give a summary and See-also, but no `# Panics` (they panic on the same 0-D/n-D/out-of-range conditions via `_f`), no input/output dtype statement (`T: DTypeCastAPI<TOut>`), and no device statement. If kept minimal, add the fallible pointer (present on non-`_f`) and a link to the parent anchor (present); if full, mirror the parent's sections.
- **Cumulative methods** (`R:1999-2068`, 8 methods) have no docs; minimal docs per policy (title + See also anchor) are missing.
- **Overload List comments in doc_draft** (`DD/test_cumulative.rs:55`, `:89`) refer to a heading that will disappear; rename to "extra call forms" or similar.

### 6.6 `TensorSumBoolAPI`

- Entirely undocumented (`R:2271-2329`): no trait summary, no explanation of why bool sum is separate from generic `sum`, no Parameters/Returns/Examples, no Panics/fallible pointers, no device support, no accordance (NumPy `sum(bool)`→int64; Array API numeric-only), no See also to `sum`, `count_nonzero`, `sum_with_dtype`.
- Methods are a mix of required and provided (`sum_all_f`, `sum_axes_f`, `sum_with_args_f` required; others provided); docs should state that implementations exist for `Tensor<bool>` on CPU serial, CPU Rayon/faer, CUDA, and HIP.
- No `doc_draft` coverage. `CF/test_reduce_args.rs:163-177` covers keepdims; `CF/test_reduce_dtype.rs:94-107` covers `sum_with_dtype::<usize>`.
- The module header does not mention bool sum at all; a reader of `R:3-6` would not know `.sum()` exists on bool.

### 6.7 Adjacent `allclose` (out of scope, but in the same module and order notice)

- `allclose` has both a parameter-level `Overloads:` bullet (`R:2418-2419`) and `# Overload List` (`R:2442-2478`); the latter duplicates the former and should be removed if the writer touches `allclose` or if the C3 batch includes it (row 57 currently lists `allclose` Overload List as a known item). The `doc_allclose` test comments (`DD/test_reduction.rs:246`, `:289`) refer to it.
- The (a) one-liner at `R:2410` is inaccurate for broadcast operands because `allclose_all_f` calls `broadcast_layout(&la, &lb, device.default_order())` (`R:2362-2363`). For equal-shape operands it is fine. If the module order paragraph is rewritten, either qualify `allclose` or classify it separately.
- `allclose_axes_f`/`allclose_axes` are `unimplemented!()` on every device (`C:811-823`, `CU-R:871-880`); docs should not suggest they work. `allclose_f` rejects zero-size input with `InvalidValue` (`C:798`, `CU-R:852`), which is documented in its Panics; good.
- `allclose` has no `# Device support`; it requires operands on the same device (`R:2356-2357`), zero-size raises, broadcast order asymmetry applies.

### 6.8 Adjacent custom-fold anchors (out of scope)

- `reduce_all` prose (`R:1306-1315`, `R:1315-1325`) says "within one output cell, elements visit `f` in row-major order"; the kernel uses K-order traversal, an 8-lane unrolled fold for contiguous slices (`N:144-178`), Rayon chunk combining (`NR:8-130`), so the visit order is not literally row-major and is not stable under parallelism. This is a doc defect but outside the C3 reduction-family scope; flag to the writer only if module prose is rewritten.
- `reduce_all` `# Panics` (`R:1377-1383`) mentions device-level closure requirements and a poisoned Rayon pool, but the non-`_f` form also unwraps any device error (e.g., invalid layout) into a panic. The custom family is CPU-only (`OpReduceCustomAPI` is implemented only by CPU devices; CUDA/HIP do not implement it), and at HEAD `reduce_all` has no `# Device support` section; the writer's in-flight edit adds one. Also check the related `reduce_axes`/`reduce_with_args` minimal pages: at HEAD they carry no order notice and no CPU-only statement.
- Methods at `R:2549-2669` are undocumented (`reduce_all` family). Again out of scope; do not silently claim the whole file is done if only reductions are touched. Update `doc_coverage.csv` row 57 notes to state exactly which anchors were reworked and which remain (or split rows by sub-item if the campaign allows).

### 6.9 Smaller wording/style issues

- Module header uses "arg* families" (`R:32`) and "the arg* families" (`R:75`); other docs use `argmin`/`argmax`; acceptable shorthand, but `# See also`/link names should use real item names.
- `R:78-79`: "Reductions over `axis = None`" uses a NumPy keyword not present in RSTSR's plain API; prefer "whole-array forms" or "`_all`/`_axes(None)`/`_with_args(())`" so readers do not look for an `axis` argument.
- `R:80-83` says `nanargmin`/`nanargmax` "follow NumPy's `nanarg*`", which is true, but the module does not state that plain `argmin`/`argmax` deliberately do not; add the contrast.
- `var_with_args`/`std_with_args` use `Array-API` while `ReduceArgs`/`CumulativeArgs` use lowercase `array-api` at `R:180`/`R:451`; normalize the label.
- `var_with_args` comment `R:1030` describes a pair `(axes, keepdims)` with axes an integer, a list, or an `AxesIndex`; the existing text uses an em dash, which new prose must not copy (policy; this report avoids em/en dashes).
- `ReduceArgs` `R:190`/`R:193` comments say "reduce all axes, keep dimensions" and show `true`; fine.
- `CumulativeArgs` comment at `R:474` mentions `ReduceArgs`/`VarArgs` default; fine but internal. If the doc says "Default (`CumulativeArgs::default()` or `()`)" (436), ensure it also mentions `CumulativeArgs { .. }` struct literal usage in examples (455-473 shows `()`/`None`/`true`/`(1,true)`; okay).

---

## 7. Runtime findings

### 7.1 What was actually executed

- **No RSTSR build, test, doctest, or binary was run.** `rustc`/`cargo` were not invoked for RSTSR. All RSTSR behavior below is source-derived or quoted from in-tree tests; where no in-tree test covers a case, that is stated.
- **NumPy probes** were executed with the installed `numpy` 2.5.4 (Python, warnings suppressed) for the cases listed in section 4.3 and 4.4: plain arg NaN/tie/all-NaN, `nanarg*` all-NaN/empty, empty identities and errors, `var`/`std` correction edges, integer widening, bool sum and `count_nonzero`, cumulative 0-D and n-D `axis=None`, 0-D explicit-axis quirks, F-order flat arg index, signed-zero min, norm on integer input, and `all`/`any` truthiness. The pinned source checkout `~/Git-Others/numpy` is v2.5.2; signatures and doc lines were read there.
- **No GPU is available.** All CUDA/HIP statements are from `crates-device/rstsr-cuda/src/` source and its module comments; they are not runtime-verified.
- **No `doc_draft` or `core_func` test was executed.** Test coverage statements in sections 4 to 6 are read from the test files.

### 7.2 Findings

**F1. `_with_args` / `_axes` disagree on unsigned out-of-range axes; the source comment promises validation that does not always happen.**
`impl_reduce_args_from_int!` and the container macro cast with `as isize` (`R:252-266`, `R:319-345`, and `R:522-538` for `CumulativeArgs`). Their comments claim "Widened/negative values are rejected later by the axes validation" (`R:248-251`, `R:316-318`, `R:523-525`), but for a 64-bit platform `usize::MAX as isize == -1`, `u64::MAX as isize == -1`, and `(usize::MAX - k) as isize == -(k + 1)`; the wrapped value is a valid negative axis. Example: on a 2-D tensor, `sum_with_args(&a, usize::MAX)` reaches axis validation with `-1`, which is accepted and sums the last axis. `sum_axes(&a, usize::MAX)` behaves differently: `AxesIndex`'s `TryFrom<usize>` uses `try_into()?` (`AX:104-114`), so `usize::MAX` fails with `TryFromIntError` and `sum_axes_f` returns `Err`. The `_f` forms of `_with_args` therefore do **not** reliably reject out-of-range unsigned axes.
Docs treatment: do not promise "out-of-range axes return an error" for unsigned arguments on the args path. Either (i) state that unsigned scalars/containers passed to `_with_args` are cast with `as isize` and values above `isize::MAX` wrap, so callers should pass signed axes when they want range checking; or (ii) recommend the `_axes` forms for unsigned axes if strict checking matters. A runtime fix is out of scope for docs.

**F2. Tuple axes passed to `_axes` panic on failed element conversion, even in `_f` forms.**
`AxesIndex` tuple conversions unwrap each element conversion (`AX:182-230`, e.g. `value.0.try_into().ok().unwrap()` at `AX:189`, `:200`, `:212-214`). Consequences:
- `sum_axes(&a, (usize::MAX,))` or `sum_axes(&a, (0usize, 1usize))` on a 2-D tensor: `usize::MAX` fails `TryFrom<usize> for isize` and panics inside conversion; `sum_axes_f` also panics rather than returning `Err`.
- `sum_axes(&a, (0, true))` panics because `bool` does not convert to `isize`.
- `sum_axes(&a, (0, 1))` is **valid** and means axes `[0, 1]`, because `(F1, F2)` converts to a two-element `AxesIndex::Vec`. This differs from `_with_args`, where `(0, 1)` fails to compile (the pair form is `(axes, keepdims)` with a `bool` second element) and `(0usize, 1usize)` is not an axes pair.
- Single-axis and container forms (`sum_axes(&a, usize::MAX)`, `sum_axes(&a, [usize::MAX, 0])`, `sum_axes(&a, vec![usize::MAX])`) use fallible conversions and return `Err` (or panic in the non-`_f` form), not a conversion panic. This applies to all scalar types accepted by `_axes` (`usize`, `isize`, `u32`, `u64`, `i32`, `i64`; see `AX:100-164`), and to container forms of those integer types. The panic is specific to the tuple path: tuple elements are converted with `.ok().unwrap()`.
Docs treatment: document that tuple axes on `_axes` are a list of axes (not `(axes, keepdims)`), and that malformed tuple elements are a caller bug that panics before device validation. Do not claim that `_f` returns `Err` for every malformed axes spelling. The `ReduceArgs` note that "`(0, 1)` is not an axes pair" applies to `_with_args` only; state the contrast.

**F3. Floating-point reductions are not bit-identical across devices, layouts, or paths.**
CPU serial uses an 8-lane unrolled fold on contiguous reductions (`N:144-178`) and a different path for strided layouts; CPU Rayon splits into chunks and combines at `size >= 1024` (`NR:8-130`, threshold at `NR:13`); CUDA/HIP use a shuffle tree and enable FMA by default, with `RSTSR_CUDA_STRICT_FP=1` only narrowing the gap (`CU-L:233-280`). For `sum`/`mean`/`var`/`std`/`l2_norm`, the mathematical result is order-independent, but the last bits depend on the accumulation tree. `mean`/`var`/`std` also use the one-pass formula (`C:152-186`, `C:188-310`) and `var` can suffer cancellation when `TOut` is narrower than the input (`R:886-894`). CUDA/HIP are documented as deterministic for a fixed plan (same shape/strides/device order) but not bit-identical to CPU (`CU-L:240-275`); CUDA `l2_norm`/`var`/`std`/`mean` may use FMA (`CU-L:270-274`).
Docs treatment: keep the (a) order class (for a fixed input and device, switching default order changes nothing), but add a tolerance/reproducibility note under `# Device support`: "Floating-point reductions are deterministic for a given device and input layout, but the summation order differs between CPU serial, CPU Rayon, and CUDA/HIP; compare across devices with a tolerance, not bitwise equality." For integer `sum`/`prod`, results are exact modulo the output width on CUDA (wrap in all profiles), while CPU debug builds panic on overflow and release builds wrap; state this split.

**F4. `var`/`std` use a one-pass formula and are NaN when `M - correction <= 0`; compare with NumPy accordingly.**
`var_correction_factor` returns NaN when `M - correction <= 0` (`OP:66-84`); `None` means correction 0 (`R:372-392`). This matches the Array API rule (`API/statistical_functions.py:357`, `:453`) and differs from NumPy's `inf` in the nonzero-numerator case (probe: `var([1,2], ddof=2) = inf`, `var([2,2], ddof=2) = nan`). Empty reductions (`M = 0`) compute `0/0` for mean and variance, yielding NaN for `mean`/`var`/`std` (source `C:152-310`); with `_axes(())` (`M = 1`), variance is 0 when correction is None or `M - c > 0`, but becomes NaN if `correction >= 1.0` because NaN multiplies the zero variance. Do not document `_axes(())` as unconditionally zero for `var`/`std` without that caveat.

**F5. `l2_norm` `_axes(())` is an elementwise magnitude, not a copy.**
`l2_norm` folds `|x|^2` and takes `sqrt` (`C:312-345`); with empty axes the fold covers one element per output cell, so the result is `sqrt(|x|^2) = |x|` (for complex input, the real magnitude). Empty `l2_norm` (`M = 0`) is 0. State this if `_axes(())` reduce-nothing behavior is documented.

**F6. Empty-axes behavior on the axes kernel is supported on CPU but only partly tested and not verified on CUDA/HIP.**
CPU value reductions with `_axes(())` pass empty axes through `dim_split_axes` and `reduce_axes_cpu_serial` (`N:180-260`), producing a same-shape result with each cell `f_out(init())` plus the single element (for `sum`: copy; `prod`: copy; `mean`: copy; `min`/`max`: copy; `var`/`std`: 0 except the correction caveat above; `l2_norm`: `|x|`; `count_nonzero`: 0/1 mask; `arg*`: all zeros). CPU tests cover empty axes for unraveled args (`CF/test_unraveled_arg.rs:253-262`), but I found no core test for value-family `_axes(())`; CUDA `arg_ops` documents `k = 0` returns an empty `Vec` before any device call for unraveled, and `CU-A` supports the path, but no CUDA test was located; value-family CUDA empty-axes behavior is inferred from the plan code (`CU-P:317-329`) and is unverified here.
Docs treatment: if the writer documents `sum_axes(())`-style reduce-nothing behavior, add a `doc_draft` test (and ideally a core test) for the value families; for CUDA, either add a device test or keep the claim to CPU. Note the critical contrast: `_with_args(())` is **not** empty axes; `()` converts to `ReduceArgs::default()` (all axes), while empty axes requires `(AxesIndex::from(()), false)`, `([], false)`, or `_with_args_args` with an empty `Vec`; `AxesIndex::from(())` in `_axes` is empty axes (`AX:81-86`; `R:211-216` for `ReduceArgs::from(())`).

**F7. Stale source comment about the axes kernel; do not copy it into docs.**
`R:830-834` says the whole-array kernel "unlike the axes kernel, supports broadcast and zero-size inputs". That is false: the axes kernel handles zero-size inputs via `f_out(init())` fill (`N:222-236`, `N:180-260`) and broadcast/strided layouts via `layout_axes`; `CF/test_reduce_stride0.rs:17-85` exercises zero-size axes reductions and `:114-...` broadcast. The module's own example uses `ReduceArgs`; the writer should not repeat this claim. This is a source-comment defect; a one-line fix could be suggested to the code owner, but this scout does not edit `reduction.rs`.

**F8. `trait_reduction_dtype_varstd!` has an unused `$is_std` parameter.**
`R:894-898` declares `$is_std: literal`, and the two invocations at `R:958-959` pass `false`/`true` (HEAD: `R:954-955`), but the macro body never references `$is_std`; the generated `var_with_dtype`/`std_with_dtype` distinction lives in the device trait impls (`OpVarDtypeAPI` vs `OpStdDtypeAPI`), not in this macro. No runtime or doc-visible effect; low-priority code hygiene only. Do not mention it in user docs.

**F9. `tensor_from_nested!` is always row-major; order-of-creation is the real variable.**
`rstsr-core/src/tensor/creation.rs:3572-3602` builds nested data in row-major order regardless of `device.default_order()`; `SKILL.md:299-300` states the same. A reduction on a `tensor_from_nested!` input therefore yields a C-contiguous output even under ColMajor. The only way the module's "C under RowMajor, F under ColMajor" outcome occurs is to create the input under each default order (as `DD/doc_reduction_order` does with `arange().into_shape`). This is the core correction for section 3 and 6.2.

**F10. Arg semantics and error edges.**
- Plain `argmin`/`argmax`: a NaN at the first scanned position seeds the accumulator and poisons the result to that position's index; a later NaN never wins; ties keep the earlier index; all-NaN gives 0 (source `N:523-560`, `:842-860`; tests `CF/test_argmax.rs:88-124`, `CF/test_argmin.rs:87-120`). CUDA/HIP `arg_ops` documents the same policy (`CU-A:4-6`). The `ArgCmp` doc says this "is not a stable contract and may change toward NumPy conformance in a future version" (`N:525-531`), while the test comments call the divergence deliberate for vectorization (`CF/test_argmax.rs:92-95`). Docs should state the current rule clearly and mark it as subject to change; the registry entry should be `intentional` with that caveat (or `bug` if the maintainer decides NumPy parity is required).
- `nanargmin`/`nanargmax`: NaN elements skipped; all-NaN raises `InvalidValue` with the exact reason "All-NaN slice encountered" (`N:560-562`, `ARG_ALL_NAN_MSG`); CPU and CUDA read back/raise for all-NaN (`CU-A:42-50`). Empty reduced axes raise `InvalidLayout("empty sequence is not allowed for reduce_arg.")`; an empty kept-axis output with nonempty reduced axes is legal (`CF/test_argmax.rs:140-165`, `N:878-880`).
- `unraveled_argmin`/`unraveled_argmax`: `_all` returns coordinates in ascending input-axis order; `_axes` returns one tensor per normalized reduced axis in caller order; empty axes return an empty `Vec`; 0-D `_all` is an empty coordinate; 0-D tensor forms return empty; explicit axis on 0-D is `AxisError`; empty removed axes error; CPU accepts general strided/offset layouts and F-order parity is tested (`CF/test_unraveled_arg_cpu.rs:223-274`). CUDA/HIP gate as in F11.
- 0-D explicit axis: RSTSR rejects via `rstsr_check_axis!` (`AX:390-423`); NumPy's quirk accepts axis 0/-1 for several scalar-producing functions (probe). This is a minor divergence; document the uniform RSTSR rule.

**F11. CUDA/HIP arg caller-order gate and `to_contig`.**
On CUDA/HIP, raveled and unraveled arg reductions require the reduced axes to be enumerated in logical C-order by the plan: a single reduced axis is always accepted for any stride; several reduced axes must form one contiguous C-order block in caller order; the plan is refused with `InvalidLayout` (hint to `to_contig`) otherwise (`CU-A:15-31`, `CU-K:58-62`, `:328-390`). An F-order operand accepts axes `[1, 0]` but refuses sorted `[0, 1]`, `_all`, and `_axes(None)` (`R:52-59`). CPU has no such gate. This gate applies to raveled `argmin`/`argmax`/`nanarg*` multi-axis forms too, not only unraveled; the module currently mentions it only in the unraveled paragraph. `to_contig` makes an operand row-major C-order for full reductions but does not sort caller axes (`CU-A:27-29`).

**F12. CUDA/HIP dtype gaps and integer overflow differ from CPU.**
`CudaDType` covers bool, i8/i16/i32/i64/isize, u8/u16/u32/u64/usize, f32/f64, f16/bf16; `i128`/`u128` have no CUDA C type and no impl (`CU-T:16-59`). `ReduceAcc` (the accumulation bound for the arithmetic reductions: sum, prod, mean, l2_norm, var, std, and their `_with_dtype` variants; `crates-device/rstsr-cuda/src/kernels/reduce_unary.rs:142-220`) covers the ten integers, f32/f64, and complex f32/f64, but **not** half/bf16 or i128/u128; `CudaArith` has the same exclusions for the elementwise arithmetic ops (`CU-T:75-82`). `CudaReal` (used by min/max) covers the ten integers and f32/f64 only; bool, half, bf16, and complex are excluded (`CU-T:178-190`). `CudaEqCmp` (used by count_nonzero) includes half/bf16 and complex (`CU-T:144-153`; `CU-R:577-585`). CPU serial's generic impls accept `i128`/`u128` (for example `C:7-37` for sum and `C:120-150` for prod) and `ExtReal` includes i128/u128 and half/bf16 for min/max, so some families compile on CPU but not CUDA. `reduce_ops` documents integer `sum`/`prod` overflow wrapping in every CUDA build profile (`CU-L:259-267`, `CU-R:1-55`), while CPU debug builds panic on overflow and release builds wrap (`C:7-37` plus `N` arithmetic). State these as source-derived, device-specific caveats; do not claim CUDA/HIP parity for i128/u128/half or for overflow.

**F13. `allclose` (adjacent) uses device order for broadcasting and is not order-independent for broadcast operands.**
`broadcast_layout(&la, &lb, device.default_order())` at `R:2362-2363`; the one-liner at `R:2410` says "behaves identically"; that is only true when the two operands already have the same shape. `allclose_axes` is `unimplemented!()` on CPU serial (`C:811-823`) and CUDA (`CU-R:871-880`); `allclose_f` rejects zero-size inputs (`C:798`, `CU-R:852`). If the writer keeps "all close" in the module order notice, qualify this; otherwise leave the adjacent item for its own batch and record the finding.

**F14. The order/iterator nuance: process-wide `TensorIterOrder::default()` vs device default order.**
CPU serial `reduce_axes...` and Rayon relayout output to `TensorIterOrder::default()` if it is not `K` (`N:379-391`, `NR:351-352`); arg `_axes` output layout uses `TensorIterOrder::default()` directly (`N:883`), and raveled arg flat indexing always uses `RowMajor` (logical C-order) for raveling (`N:939-963`, `C:360-399`). CUDA uses `K` for value outputs and its own plan; no `TensorIterOrder::default()` read in the CUDA reduction kernels. Under the standard `K` default (`flags.rs:106-160`) these coincide; a user changing the process-wide iterator default would see CPU output layouts change while CUDA stays K. The (a) order-class statement is about device default orders and remains true; do not describe the process-wide iterator order as "device order".

**F15. Dtype/parameter surface gaps to keep out of false promises.**
- `count_nonzero` is implemented for `T: PartialEq + Zero` on CPU (`C:501-505`) and `CudaDType + CudaEqCmp + num::Zero` on CUDA (`CU-R:577-585`); bool has no `Zero` impl, so `count_nonzero` on `Tensor<bool>` does not compile. NumPy and the Array API both count bool (`D5`). Use `TensorSumBoolAPI` or `sum_with_dtype::<TOut>`; if documenting the gap, state it and register it.
- `mean`/`var`/`std`/`l2_norm` reject integer inputs at compile time (`C:152`, `C:188-248`, `C:312-345`; CUDA `CU-R:330-386`, `:728-770`), while NumPy promotes and the Array API permits integer input for mean/var/std. `var`/`std` accept complex input and return `T::Real`; the Array API stubs describe real-valued input, and NumPy accepts complex, so state the compatibility precisely.
- `_with_dtype` on mean/var/std requires a real float `TOut` (`R:835-946`; `CU-R:502-526`); complex inputs cannot use those variants on CUDA; `sum`/`prod` `_with_dtype` accept any `DTypeCastAPI` pair. `var`/`std` `_with_dtype` fold `(sum, sum-of-squares)` in `TOut` and can suffer cancellation with a narrower accumulator (`R:886-894`).
- `all`/`any` accept only bool on CPU and CUDA (`C:439-500`, `CU-R:528-575`); Array API requires truthiness for numeric/inf/NaN inputs (`API/utility_functions.py:11-18`), and NumPy is truthy for them.
- Bool sum is only the trait surface (`TensorSumBoolAPI`); `rt::sum` on bool does not compile; the trait returns `usize` counts, whereas NumPy `np.sum(bool)` returns int64 and the Array API `sum` does not cover bool.
- No `out`/`where`/`initial`/`ddof`/`mean`/`correction` keyword on mean; correction only via `VarArgs`; no `dtype` on plain forms; `dtype` is `_with_dtype::<TOut>`.
- `cumulative_*` reject 0-D and n-D `axis=None`; NumPy accepts 0-D and returns shape `(1,)` for both `cumulative_sum` and `cumsum`; Array API leaves 0-D unspecified (`D4`). No `out=`; no widening; negative axes and `include_initial` supported.

### 7.3 Residual uncertainties for the writer

1. **Doc surface decision**: whether macro-generated anchors get full docs (section 8, Option A/B) changes what `# Panics`, `# Device support`, and `# Notes of API accordance` must cover and how much doc_draft work is needed.
2. **Registry tags**: plain arg NaN divergence (`intentional` vs `bug`, given "not a stable contract"), `count_nonzero(bool)` gap (`bug` vs `intentional`), and `l2_norm` scope (registry vs accordance only) need a decision. I recommend `intentional` for plain arg (performance tradeoff, documented as subject to change), and either `bug` or an explicit "known Array-API gap" for `count_nonzero(bool)`; do not leave it undocumented.
3. **Empty-axes and CUDA claims**: document `_axes(())` for value families only after adding a test; for CUDA/HIP, avoid claiming empty-axes or multi-axis arg behavior beyond what `CU-A`/`CU-P` state unless a device run confirms it.
4. **Var/std accumulator caveat**: whether to mention the cancellation risk of a narrower `TOut` in user docs (the macro comment already warns); if omitted, a reader may use `var_with_dtype::<f32>` on f64 data expecting better precision. I recommend a short `# Device support`/`# Notes` sentence.
5. **`allclose` scope**: if only `tensor/reduction.rs` reduction families are in C3, `allclose`'s legacy Overload List and order one-liner remain; the module order notice must either qualify `allclose` or explicitly defer it. Decide with the lead.
6. **`_f` vs panic guarantee**: because of F2, docs must not say "`_f` returns `Err` for all invalid axes"; say "returns `Err` for validation/device errors" and describe malformed tuple conversion as a panic only if the writer wants to expose that detail.

---

## 8. Recommended O-label and consolidation

### 8.0 Scope note and relation to SCOUT-B

`PHASE3-C3-SCOUT-B.md` covers the hand-written surfaces (`var_with_args`, `std_with_args`, `reduce_*` custom folds, `cumulative_*`, `allclose`, and the argument types). This report covers the **macro-generated reduction families**, the module header, the type/overload mechanics, the order-class determination, and the doc_draft/tracking plan. The two reports overlap on `ReduceArgs`/`VarArgs`/`CumulativeArgs`, the module order notice, and the var/std/cumulative order wording; the writer should reconcile from both. Where they differ, the evidence in section 3 is the reason for my order-class recommendation in 8.6.

### 8.1 Recommended shape in one paragraph

Document the **panic-version plain free function of each generated family** as the full-tier anchor (`sum`, `prod`, `mean`, `min`, `max`, `l2_norm`, `argmin`, `argmax`, `nanargmin`, `nanargmax`, `all`, `any`, `count_nonzero`, `unraveled_argmin`, `unraveled_argmax`), put one `# Call forms` section on that anchor that lists every semantic form of the family (plain/scalar, `_all`, `_axes`, `_with_args`, `_with_dtype` where it exists, `_f`) with links to the minimal variant pages, let `ReduceArgs`/`VarArgs`/`CumulativeArgs` own the full accepted-spelling tables, and auto-generate minimal docs for the variants and methods from the macros. Keep the hand-written `var_with_args`/`std_with_args`/`cumulative_sum`/`cumulative_prod` as the full-tier pages that B recommends (O2), and have the plain `var`/`std`/`cumulative` pages link them instead of duplicating the form lists.

This is the only treatment I found that satisfies all of: (i) §9's rule that `rt::` free functions and methods are full-tier anchors, (ii) §2's one-anchor-plus-minimal-variants rule, (iii) the brief's "macro-generated operator traits keep the module `//!` exemption" (which deliberately does not extend to these free functions), and (iv) a realistic prose budget. The alternative of making every `_axes`/`_with_args` page a full anchor (about 45 extra full pages) is policy-defensible as a reshape-style exception but is too heavy for this batch and would duplicate the family contract across pages.

### 8.2 Recommended O-label per family

Primary labels follow `references/overload-patterns.md` (O0 simple, O1 parameter-level, O2 semantic call forms, O3 signature table, O5 ownership). `T` marks type floors; `M` marks minimal variants/methods. The primary label is recorded in `doc_coverage.csv` notes; secondary labels are parenthetical.

| Family / anchor | Recommended primary label | Canonical presentation | Variants and notes |
| --- | --- | --- | --- |
| `sum` (`sum`, `_all`, `_axes`, `_with_args`, `_with_dtype`, `_f`) | **O2** (family call forms); secondary O1 on axes/args | `# Call forms` on `sum`: all-element scalar (`sum`, `sum_all`, `sum_f`), axes (`sum_axes`), keepdims/args (`sum_with_args`), explicit accumulator (`sum_with_dtype`), empty axes and `()`/None contrast, 0-D axis None; links [`ReduceArgs`], [`AxesIndex`], variants | `_all`, `_axes`, `_with_args`, `_with_dtype`, `_f` minimal; methods minimal/short summary + See also. Call forms cover empty identity 0, bool sum redirect, no widening (`_with_dtype` only), CUDA/CPU overflow note |
| `prod` | **O2** (family); secondary O1 | Mirror `sum`: empty product 1, no widening, `prod_with_dtype` | Same variant pattern; no extra anchor |
| `mean` | **O2** (family); secondary O1 | Mirror `sum`: empty NaN, complex support, `mean_with_dtype` is an RSTSR extra over the Array API; no `correction`; float/complex input only | `mean_with_args`/`mean_with_dtype` minimal; note `mean_with_args` accepts ReduceArgs (keepdims) |
| `min` / `max` | **O2** each | Each anchor owns NaN propagation, empty error, signed-zero tie unspecified, no dtype variants, `_axes(())` copy, `_with_args` keepdims | Separate `min`/`max` anchors; variants minimal; see also each other |
| `l2_norm` | **O2** (family); secondary O1 | Fixed `ord = 2` only, float/complex input, `T::Real` output, empty 0, `_axes(())` is `|x|`; no dtype variants | `l2_norm_with_args` minimal; note CUDA/HIP FMA/tolerance and `_axes(())` semantics |
| `argmin` / `argmax` | **O2** each (family call forms); secondary O1 (`_axes` axes) | `# Call forms` on each anchor: flat all-element index (`argmin`/`argmin_all`), `_axes` (single or multi-axis; caller-order raveling; 0-D; empty axes returns zeros / empty output; empty reduced axis raises), `_with_args` keepdims, `_f`; ties first occurrence; **plain NaN policy**; multi-axis is an RSTSR extension; CUDA/HIP caller-order gate | `_axes`/`_with_args` minimal; avoid a duplicate family page; `nanarg*` separate anchors below |
| `nanargmin` / `nanargmax` | **O2** each (family); secondary O1 | `# Call forms` as argmin plus NaN-skipping/all-NaN `InvalidValue("All-NaN slice encountered")`, empty error, NumPy parity, read-back cost on CUDA | Variants minimal; doc_draft `doc_nanarg` |
| `all` / `any` | **O2** each (family); secondary O1 | Bool-only, empty identities (all true, any false), `_axes`/`_with_args`, multi-axis axes, Array API truthiness divergence, NumPy truthiness divergence; `_f` | Variants minimal; format-assert bool display |
| `count_nonzero` | **O2** (family); secondary O1 | Axes int or int list/tuple (multi-axis allowed), returns `usize`, complex counts if either component nonzero, NaN counts (source), empty 0, bool unsupported (D5) and workaround, ties to NumPy/Array API | Variants minimal; format assertion `[ 2 3]`; own module currently only to_vec |
| `var` / `std` (plain) | **O0** on each plain anchor; family primary **O2** on `var_with_args`/`std_with_args` (B's recommendation) | `var`/`std` pages: summary, formula, `T::Real` output, `_all`/`_axes` forms, link [`var_with_args`] for axes/keepdims/correction forms and [`var_with_dtype`] for dtype; do not duplicate the full `Call forms` list | `var_all`/`var_axes`/`var_f` minimal; `var_with_args`/`std_with_args` O2 full per B (remove Overload Lists, one `# Call forms`, link `VarArgs`); `var_with_dtype`/`std_with_dtype` minimal S |
| `cumulative_sum` / `cumulative_prod` | **O2** (B's recommendation) | `# Call forms` on each hand-written anchor: `()`, bool (`include_initial`), integer axis, `(axis, include_initial)`, 1-D `axis=None`; link `CumulativeArgs`; note 0-D/n-D rejection, empty scan, no widening, `_with_dtype` variant | `cumulative_*_with_dtype` minimal S; methods minimal |
| `unraveled_argmin` / `unraveled_argmax` | **O2** each (family); secondary O1 (`_axes` caller axes) | `# Call forms` on each anchor: `_all` host coordinate `D` in ascending axis order; `_axes`/`_with_args` return `Vec` of coordinate tensors in caller order (all sharing raveled output layout, keepdims applied); empty axes returns empty `Vec`; 0-D behavior; explicit axis on 0-D is `AxisError`; empty reduced axis raises; ties/NaN policy; CUDA/HIP gate; CPU general strided layouts | `_axes`/`_with_args` minimal but the family Call forms must state the `Vec`/caller-order/empty-axis contract, since these differ from the raveled family; module paragraph can be shortened once anchor owns it |
| `TensorSumBoolAPI` | **O1** (delegates axes/args to `ReduceArgs`; method list) or **O2** if a `# Call forms` list is added | Full trait page (currently zero docs): purpose, why bool-specific, `.sum()` returns `usize`, forms (`sum`, `sum_all`, `sum_axes`, `sum_with_args`, `sum_with_dtype`, `_f`), empty 0, keepdims, device support, accordance (NumPy int64 vs RSTSR usize; Array API numeric-only), See also [`sum`], [`count_nonzero`] | Methods minimal/short with See also; or full trait page plus short methods; no free-function anchors |
| `ReduceArgs` / `VarArgs` / `CumulativeArgs` | **T** (type floors, no O label) | Own accepted `From` forms/defaults/conversion hazards/fields; anchors list semantic forms and link here for spellings. ReduceArgs: full accepted table, `()` vs empty, `(0,1)` trap, unsigned wrap warning, `_axes` tuple contrast; VarArgs: fields link ReduceArgs + correction formula/NaN/NumPy; CumulativeArgs: axis/include_initial/0-D/n-D rules, accepted forms | Avoid repeating the same table in anchors; anchors may list the semantic bullets with a "full spelling table in `ReduceArgs`" pointer. Methods and `_f` variants M |
| `_f` variants | **M** (or S if a fallible-specific note is needed) | Minimal title + `See also [anchor]`; fallible pointer lives in the anchor's `# Panics`; no separate Panics/accordance | Existing hand-written `_f` pages have longer docs; per policy they may stay minimal. Do not add full docs to generated `_f` pages |
| `_all` variants | **M** | Title + `See also [anchor]`; the anchor Call forms states that `_all` returns the scalar/coordinate | For `unraveled_*_all`, the coordinate-return type is non-obvious; a short S variant may be justified, but keep the family contract on the anchor |

### 8.3 Macro-generated doc strategy

**Option A (recommended): full anchor docs via macro doc parameters, auto-minimal variant docs.**
- Extend `trait_reduction!` (and `trait_reduction_arg!`) so the invocation supplies the anchor doc (a string literal or `include_str!`, attached via `#[doc = $doc]` to the `$fn` free function). The method for `$fn` gets a short summary plus a `# See also` link to the free function, matching the C1 `transpose` method pattern (`transpose.rs:185-204`), rather than duplicating the full text.
- Have the macro emit minimal docs for `$fn_all`, `$fn_all_f`, `$fn_axes`, `$fn_axes_f`, `$fn_with_args`, `$fn_with_args_f`, `$fn`, `$fn_f`, and the methods: a one-line role (`Reduces along the given axes.` / `Whole-array reduction.` / `Fallible version of [fn].`) plus `See also [anchor]`, using `concat!` and `stringify!` if possible or a small per-variant doc argument list. The existing `_with_args` and `reduction_dtype` macros can emit similar minimal docs. The `var`/`std` plain forms come from the same `trait_reduction!`; `var_with_args`/`std_with_args` remain hand-written.
- The full anchor docs live in the family's `# Call forms`, Parameters, Returns, Examples, Notes of API accordance, Panics, Device support, See also; the prose can be kept in `reduction.rs` as raw string literals or in dedicated doc files under `rstsr-core/src/` only if the writer's file scope permits new files. If new files are not permitted, inline raw string literals in the macro invocations are the safe route; if `#[doc = include_str!("...")]` through `$doc:expr` proves problematic, pass `$(#[$anchor_doc:meta])*` and write `#[doc = include_str!("...")]` at each invocation. This is a documentation-wiring change (no runtime change), so confirm with the lead that editing the macro definitions is within the C3 doc-only scope.
- `TensorSumBoolAPI` is hand-written; give the trait the full docs and the methods short summary + See also, or keep the trait as the anchor page.
- Budget: 17 full anchor docs (one per family; `sum`, `prod`, `mean`, `min`, `max`, `l2_norm`, `argmin`, `argmax`, `nanargmin`, `nanargmax`, `all`, `any`, `count_nonzero`, `var`, `std`, `unraveled_argmin`, `unraveled_argmax`) plus the 4 hand-written anchors B covers. That is large but is the actual full-tier assignment for this module; if the writer's budget cannot absorb all 17, prioritize `sum`, `mean`, `var`/`std`, `min`/`max`, `argmin`/`argmax`, `nanarg*`, `all`/`any`, `count_nonzero` and record the remaining generated families explicitly in `doc_coverage.csv` as not yet full-tier rather than marking the module done.

**Option B (fallback): secondary full anchors for `_axes`/`_with_args`.**
- Add a second/third full anchor per high-traffic family (`sum_axes`, `sum_with_args`; perhaps `mean`/`var`/`arg` family) and keep the rest minimal. This is the reshape-style multi-anchor exception; it gives axes/keepdims their own Parameters/Returns sections without overloading the scalar anchor page. Cost: roughly 2 to 3 times the anchor prose and more doc_draft modules; use only if the review rejects a family `# Call forms` list on a scalar anchor as a stretch of O2.

**Option C (not recommended alone): module-only docs.**
- Keep the module `//!` family table and hand-write only the existing hand-written anchors plus `TensorSumBoolAPI`, leaving generated free functions with no per-item docs. This matches the operators module precedent but conflicts with the brief's explicit carrier that only macro-generated **operator traits** keep the §1.3 exemption, and leaves `rt::sum`/`TensorAny::sum` blank in rustdoc. Use only as a last-resort budget fallback, with an explicit gap note and lead approval.

### 8.4 Consolidation plan, in order

1. **Resolve order class and tier strategy with the lead first.** Read 8.6; decide whether the reduction anchors carry the exact (a) one-liner plus Returns layout (my recommendation) or the hybrid wording currently in flight; and whether Option A/B/C above is authorized.
2. **Reconcile with SCOUT-B** so var/std, custom folds, cumulative, and allclose are not edited twice. B owns their full prose; this report supplies the module/type order-class and the generated families. Do not duplicate `VarArgs`/`CumulativeArgs` tables across B's anchors and your family Call forms.
3. **Rewrite the module header** (`R:1-155`):
   - Remove the (b) warning div at `R:61-67`; write an explanatory paragraph that reductions/scans are order-independent (a) with layout inherited from the input (C/F by input layout), that custom folds and `allclose` carry their own (b) notices, and link `order_semantics`.
   - Fix `R:72-73` (same tensor under two orders), `R:137-139` (layout inheritance example), `R:32-35` (`argmin`/`argmax` are from `trait_reduction!`), `R:3-18` (add unraveled families and bool sum), `R:78-80` (storage K order and reassociation, not a flat visit), and `R:69-84` (qualify `_all`/`_axes(None)`/`_with_args(())`, not `axis = None`).
   - Add a compact family table: anchor, axes form, with_args form, dtype form, result/return type, key notes (empty, NaN, bool, extension). Keep it as orientation; each anchor owns its detail.
   - State the `tensor_from_nested!` always-row-major rule in the layout/order discussion so the example is not misread.
   - Replace the module's layout example or keep it with a fixed-input companion; if kept, assert both layout lines in `doc_reduction_order`.
   - Add a module-level device/dtype/empty summary or a short table linking `# Device support` sections; add the `tensor_from_nested!`/order note and argument-flat-index note.
   - Normalize "axis=None" wording and "array-api" vs "Array-API"; no em/en dashes.
4. **Types**:
   - `ReduceArgs`: add the full accepted-forms table (scalars `isize`, `i32`, `i64`, `usize`; containers `Vec`/array of `isize`, `i32`, `i64`, `u32`, `u64`, `usize`; `Array`/`AxesIndex`/`Option<AxesIndex>`; `()`/bool/`(axes, keepdims)` pairs; no `(0, 1)`; no `Some(axis)`), the `()` vs `AxesIndex::from(())`/`None` trap, and the `_with_args` vs `_axes` tuple contrast. Trim the triple default statement. Add See also to `sum_with_args`/`var_with_args`/`ReduceArgs` users. Add a conservative warning about unsigned `as isize` wrapping (F1) and, if desired, the tuple conversion panic (F2).
   - `VarArgs`: add field docs for `axes`/`keepdims` (link `ReduceArgs`), change "default 0" to "default `None` (no correction; equivalent to 0 for finite M)", state the `M - correction <= 0` NaN rule, add `# Parameters`/`# Examples`/`# See also`, link to the `_axes`/`_with_args` forms, and add the NumPy `inf` difference.
   - `CumulativeArgs`: consolidate the 1-D/0-D rules in one place, add the accepted-forms table, correct the `Option<isize>`/pair coverage, add See also, and link the anchor's Call forms; keep the `Default` derivation note.
   - Do not put full form tables in both the type and the anchor; type = spelling/defaults, anchor = semantic mapping and result.
5. **Generated family anchors** (Option A): add full docs to the 17 anchors and macro-minimal docs to variants/methods. Each full anchor follows policy §3 order: summary/prose, exact (a) one-liner (see 8.6), `# Call forms`, `# Parameters`, `# Returns` (shape, dtype, layout inheritance, keepdims), `# Examples` (one common plus at most one behavior-specific; doc_draft-first), `# Notes of API accordance` (Array API / NumPy / RSTSR triple with inline differences and links), `# Panics` (exact conditions and `_f` pointer), `# Device support` (CPU serial, CPU Rayon/faer, CUDA/HIP with dtype/overflow/arg-gate/tolerance caveats), `# See also` (variants, types, related families).
6. **Per-family `# Call forms` content** (minimal, covering all semantic forms exactly once):
   - Common value families: whole/all-element; `_axes` with `None` (all axes to 0-D tensor), empty axes (reduce nothing; see 8.5 cautions), integer/list/tuple axes, negative axes; `_with_args` with `()`/`None` (all, keepdims false), `bool` (all, keepdims), integer/list axes, `(axes, keepdims)` pairs, args struct, empty axes via `AxesIndex::from(())`/`([], false)`; `_with_dtype::<TOut>` with same args; `_f` fallible counterparts. State the `_with_args(())` vs `_axes(())` contrast prominently.
   - Arg families: add flat-index ravel = logical C-order over caller axes for `_axes`, single-axis parity with NumPy, multi-axis extension and caller-order rule, ties/NaN, empty reduced-axis error, empty output legal, 0-D, CUDA gate; `unraveled_*` add coordinate order/caller order/empty axes `Vec`/0-D.
   - `all`/`any` and `count_nonzero`: state bool/truthiness and complex/NaN rules; count_nonzero bool workaround.
   - `var`/`std`/`cumulative`: let B's hand-written pages own the full Call forms; generated plain anchors link them.
7. **Examples budget**: one common example per full anchor; add only forms that teach non-obvious behavior (empty identity, empty axes, keepdims shape, correction, dtype accumulation, multi-axis ravel, layout/order). Every displayed line must have a doc_draft twin; do not display outputs from unexecuted code. Doctests in doc comments must compile under default features (no CUDA/feature-gated calls).
8. **doc_draft**: extend/add the modules listed in 5.3, register new files in `DD/reduction/mod.rs`, and assert strings for every displayed output (including the layout's second lines). Keep all current executable coverage; renaming stale `# Overload List` comments is optional cleanup. Run both `entry_row_cpu` and `entry_row_faer`; for ColMajor examples flip the cloned device inside the test and restore if needed. Add a fixed-row-major-input order-invariance test and a `tensor_from_nested!` C-output-under-ColMajor test.
9. **Tracking**: update `doc_coverage.csv` row 57 and row 77; add the registry entries in 8.5; update `PHASE3-C3-NOTES`/`PHASE3-DECISIONS` with order-class, macro-doc, and registry-tag decisions.
10. **Verification**: run doc_draft entries, doctests, rustdoc doc-build checks (if available), `cargo fmt --check`; check no em/en dashes in new prose; confirm no runtime/signature/export/Cargo/CI edits; review the full diff against the brief and SCOUT-B.

### 8.5 Tracking and registry updates recommended

**`rstsr-core/tests/tracking/doc_coverage.csv`**
- Row 57 (`tensor/reduction.rs`): batch `6` to `P3-C3`; replace the stale note with the reworked state, e.g.:

  `adaptive; overload=O2 family call forms (sum, prod, mean, min, max, l2_norm, argmin, argmax, nanargmin, nanargmax, all, any, count_nonzero, unraveled_argmin, unraveled_argmax) + O2 var_with_args/std_with_args/cumulative_*; O0 plain var/std; types T; Overload Lists removed; module order notice fixed ((a) reductions/scans with input-layout inheritance, (b) custom and allclose); macro-generated anchors documented via macro docs; minimal variants/methods; device/panic/accordance sections added; empty-axes and order twins extended; registry entries added`

  If some families are left without full docs (Option B/C or budget), list them explicitly in the note instead of marking the row fully complete; do not leave "module order notice fixed" unless the (b) div and the wrong layout/traversal sentences are actually fixed.
- Row 77 (`tensor/reduction.rs#mod`): batch `0` to `P3-C3`; note the module header rewrite: family table, order paragraph, layout input-creation note, removed (b) div, examples updated, `# Examples` strings asserted.

**`rstsr-core/tests/tracking/numpy_differences.md`** (append at the end; format per header lines 11-24):
- **New entries**:
  1. Plain `argmin`/`argmax` NaN policy (D1): `tag: intentional` (performance tradeoff; the source says it is not a stable contract and may change toward NumPy conformance; test comments call it deliberate). State NumPy behavior (`argmin([3, nan, 1]) = 1`, leading NaN wins), RSTSR behavior (`= 2`, leading NaN poisons, later NaN ignored, all-NaN 0), `nanarg*` alternative; refs `CF/test_argmin.rs:87-120`, `CF/test_argmax.rs:88-124`.
  2. `var`/`std` when `M - correction <= 0` (D2): `tag: intentional` (Array API compliant); NumPy `inf` vs RSTSR/Array API NaN; refs `CF/test_std.rs`/`CF/test_var.rs` if a test exists or add the doc_draft twin; source `OP:66-84`.
  3. `sum`/`prod` narrow-integer no widening and no `dtype` on plain forms (D3): `tag: intentional`; mention `*_with_dtype` and overflow; NumPy int64, Array API widening; refs existing reduction tests.
  4. `cumulative_*` 0-D rejection (D4): `tag: intentional` (Array API allows; NumPy returns shape `(1,)`); can fold into the existing cumulative `axis=None` entry or be a new entry; refs `CF/test_cumulative.rs:124-139`.
  5. `count_nonzero` on bool unsupported (D5): decide `bug` (Array API requires bool; issue link needed) or `intentional` (bool sum alternative). If `bug`, file/link an issue per the registry header; if no issue can be created in this docs batch, mark `intentional` only with an explicit rationale and list it as a known gap in the notes/decisions. Either way, document the workaround.
  6. `argmin`/`argmax` multi-axis and caller-order raveling extension (D7): `tag: intentional`; NumPy/Array API single-axis only; RSTSR multi-axis extension plus CUDA gate. Combine with the `unraveled_*` extension note if desired.
  7. Optionally: `l2_norm` fixed `ord = 2` / no int promotion (D9) and 0-D explicit-axis uniform `AxisError` (D10), both `intentional`; do not add if the accordance prose covers them and the lead prefers a shorter registry.
- **Update existing entries**:
  - `numpy_differences.md:190-203` "Statistical reductions require a `Float` input": current bounds are `ComplexFloat + FromPrimitive`; state complex support for `mean`/`var`/`std`/`l2_norm`, `T::Real` output for var/std, integer non-promotion, `sum`/`prod`/`min`/`max`/arg integer support; note Array API's real-valued `std`/`var` input recommendation and RSTSR's complex extension.
  - `numpy_differences.md:204-216` `all`/`any` bool-only: add that the Array API also requires truthiness (`API/utility_functions.py:11-18`); keep NumPy examples.
  - `numpy_differences.md:267-281` and `:282-296` cumulative: add the 0-D behavior (if not a separate entry) and ensure the existing `axis=None` and dtype texts match the new docs.
  - Error-taxonomy entry around `numpy_differences.md:75-92`: add or reference the specific reduction messages (`zero-size array is not supported for min/max`, `empty sequence is not allowed for reduce_arg.`, `All-NaN slice encountered`, duplicate axes) if the docs quote them.
- Every registry entry must point to a real test (`entry_row_cpu::core_func::reduction::...` or a `doc_draft` test added in this batch) and have the four header fields. `numpy_coverage.csv` needs updating only if new core test references are added.

### 8.6 Order-class reconciliation (important)

SCOUT-B's §8 recommends order class **(c)** and a `# Call forms` for `var_with_args`, `std_with_args`, `cumulative_sum`, and `cumulative_prod` (see `PHASE3-C3-SCOUT-B.md:456-475`). I recommend **exact (a)** plus an input-layout statement in `# Returns` instead, for these reasons:

- Policy §4(c)'s exact sentence is: "Logical values are identical under [`RowMajor`] and [`ColMajor`]; the memory layout of a newly allocated result follows the device default order." For reductions and scans, the result layout follows the **input's axis arrangement** (`layout_for_array_copy(..., K)` at `N:217-218`, `NR:154`, `CU-P:317-329`, `CU-S:1-26`, and the re-layout of CPU `_axes` outputs to `TensorIterOrder::default()` at `N:379-391`/`NR:351-352`). A fixed row-major input gives a C-contiguous result under ColMajor; a fixed F-order input gives F-contiguous under RowMajor. The output layout does **not** follow the device default order, so the exact (c) sentence would be false.
- Policy §4(a)'s exact one-liner ("This function behaves identically under RowMajor and ColMajor device default orders") is true for reductions/scans: switch the device default order with the same input and device and every value, arg index, shape, and output layout is unchanged. The layout inheritance fact belongs in `# Returns` (policy: "Returns owns the concrete layout contract").
- The hybrid wording currently in flight in the writer's edits ("Logical values are identical ...; the memory layout of a newly allocated result follows the axis arrangement of the input ...") is truthful and readable, and it is closer to the writer's intent than exact (c). However, it matches neither the exact (a) sentence nor the exact (c) sentence, and the C3 brief explicitly demands one of the exact forms. **Recommendation:** use the exact (a) one-liner on every reduction/scan anchor and put the input-arrangement layout sentence in `# Returns` and the module note. If the writer prefers to keep the hybrid sentence, get an explicit lead/policy decision and record it in `PHASE3-DECISIONS.md`; do not label it (c) in the coverage notes or in the notes file.
- The module-level (b) div at HEAD (`R:61-67`) should not be replaced by a module-level (a) one-liner either; the module is not one function. Make it explanatory prose; each anchor carries its own class. `allclose` and the custom folds are (b) at the anchor level (HEAD `allclose` has an (a) one-liner at `R:2410` that is wrong for broadcast operands; B already flags this, and the writer's edits at 06:57 appear to have replaced it with the (b) div and a per-order example).
- If the lead decides reductions should be (c) despite the layout-inheritance fact, then the (c) sentence must be changed to say the result follows the input's axis arrangement; that is a policy amendment, not a per-file choice.

### 8.7 Open decisions for the writer/lead

1. **Order class for reductions/scans**: exact (a) + Returns layout (recommended) vs hybrid wording vs policy amendment to (c). This blocks consistent wording across the module and the hand-written anchors; SCOUT-B recommends (c). Resolve before bulk prose.
2. **Tier strategy**: Option A (macro doc params, full anchors for generated families, minimal variants), Option B (secondary full anchors for `_axes`/`_with_args`), or Option C (module-only fallback). Also whether editing `trait_reduction!`/`trait_reduction_arg!` to accept doc strings is authorized as documentation wiring.
3. **Where full anchor docs live**: inline raw strings in `reduction.rs` (safe within the named file) vs new per-family doc files under `rstsr-core/src/` (requires scope permission). The latter would be cleaner but is a new-file edit.
4. **Registry tags**: `count_nonzero(bool)` (`bug` vs `intentional`; issue link requirement) and plain arg NaN (`intentional` with "may change" caveat vs `bug`). Decide and record in `PHASE3-DECISIONS.md`.
5. **Adjacent scope**: whether `allclose`/`reduce_*`/var/std/cumulative are finalized by B's plan in this batch; the module notice must qualify allclose/custom regardless. If they are deferred, do not claim the module is complete.
6. **`_axes(())` and CUDA claims**: add a core/doc test before documenting value-family empty-axes; otherwise keep the claim to CPU/source or omit; do not claim CUDA/HIP empty-axes behavior without a device run.
7. **Overflow/unsigned axes wording**: document F1/F2 as caller hazards (recommended) or fix runtime (out of scope); do not promise uniform error checking in `_f` forms until fixed.
8. **`_f` tuple panic**: F2 means malformed tuple axes panic during conversion even in `_f` forms; docs can mention "tuple axes are converted eagerly; malformed elements panic" or stay silent. If silent, do not state that `_f` returns `Err` for all invalid axes.

### 8.8 Status of the writer's in-flight decisions (as observed at 06:57-07:00)

The writer's working-tree edits already answer two of the open questions; the answers conflict with parts of this report, so they are recorded here for the lead's attention.

1. **Generated families: module-level only (Option C), currently claimed under §1.3/§9.** The working-tree `doc_coverage.csv` row 57 now says: "macro-generated families (trait_reduction! / trait_reduction_arg! / trait_reduction_dtype!) stay documented at module level per the §1.3/§9 exemption". This is the Option C fallback in 8.3. Risk: §1.3's wording is "Macro-generated operator traits (`OpAddAPI`, `OpSinAPI`, ... ~200 items from `#[duplicate_item]` / `trait_reduction!` / `trait_unary!`)", so the text does name `trait_reduction!`; however, in this checkout `trait_reduction!` generates **free functions and methods on `TensorAny`**, not operator traits (`R:584-699`), while the operator traits live in `rstsr-core/src/operators/reduction.rs` and are generated by `#[duplicate_item]`. §9 separately says "Anchors are the `rt::` free functions and `TensorAny` methods ... documented full-tier like any other anchor", and §1.1 assigns `tensor/reduction.rs` full tier. The module-level exemption is therefore defensible only if the lead reads §1.3's `trait_reduction!` mention as covering these generated families (a policy clarification), not by the current text alone. If the lead approves Option C, record the decision and rationale in `PHASE3-DECISIONS.md` and make sure `doc_coverage.csv` says which families remain without per-item docs; the reviewer will likely test `rt::sum` / `TensorAny::sum` pages. If not approved, Option A is the policy-faithful path. `TensorSumBoolAPI` is hand-written and is being documented; that is good and consistent with either decision.
2. **Order class recorded as (c) for var/std/cumulative, with a hybrid sentence.** Row 57 says "order (c)" and the current anchor prose uses the hybrid "Logical values are identical under RowMajor and ColMajor; the memory layout of a newly allocated result follows the axis arrangement of the input ...". This is not the exact (c) sentence (which says "follows the device default order") and not the exact (a) one-liner; see 8.6. The lead should either (i) approve a small policy refinement for input-layout inheritance (a new "logically order-independent, layout inherits input arrangement" wording) and record it, or (ii) switch to the exact (a) one-liner plus Returns layout. Do not leave the coverage note saying "(c)" while the doc uses a different sentence without a recorded decision.
3. **Module header still has the (b) div at `R:61-67`.** The working tree has re-scoped the order paragraph and claims in row 77 that the blanket claim is fixed, but the warning div remains. Since the module is not a function and its built-in families are (a)/(c) while custom/allclose are (b), remove the module-level div and use explanatory prose; the per-anchor notices handle (b).
4. **The writer's edits have already removed the Overload Lists** from `var_with_args`/`std_with_args`/`cumulative_sum`/`cumulative_prod` (now `# Call forms`), added Returns dtype/layout, and converted custom folds to (b); treat the corresponding defects in 6.4, 6.5, and 6.7/6.8 as "check the current diff" rather than "still open". The doc_draft tests are being extended (`test_reduction.rs`, `test_reduce_custom.rs`).
5. **Current row 57 note says "12 previously undocumented TensorAny methods given minimal docs"**; that is consistent with the minimal-variant treatment in 8.2, provided the methods are correctly linked to their anchors and `TensorSumBoolAPI` is documented.

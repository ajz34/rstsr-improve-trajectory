# Phase 3 C3 Scout C — sorting, searching, diff, nonzero

## Snapshot and method

- **Repo / revision:** `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp`, HEAD `1f5c49fc`.
- **Snapshot time:** 2026-12-19 **06:53 CST**. `phase3-c3-writer` edited the scoped anchors concurrently while this scout ran; this report is refreshed to the working tree as of the edits at **06:50:13** (sorting/searching 06:49:48, diff 06:50:02, nonzero 06:50:13; registry 06:50:28). `doc_coverage.csv` was still at its pre-C3 state (06:17:37) at snapshot. **Re-check line numbers and exact wording before editing**; the writer may have continued.
- **Read-only:** no file under `rstsr/` was edited by this scout. No `cargo`, `rustc`, doctest, rustdoc, or GPU run was performed. Runtime behavior below is source-derived unless marked "NumPy probe". `doc_draft` tests were inspected, not run.
- **Counterpart evidence:** NumPy pinned source 2.5.2 at `~/Git-Others/numpy` (`numpy/_core/fromnumeric.py`, `numpy/lib/_function_base_impl.py`); probes against installed NumPy **2.5.4** (from `/tmp`; pinned 2.5.2 not built), marked "NumPy probe". Array API 2025.12 spec pages fetched from `https://data-apis.org/array-api/latest/API_specification/generated/` (`array_api.diff.html`, `array_api.nonzero.html`, `array_api.searchsorted.html`); conformance tests at `~/Git-Others/array-api-tests/array_api_tests/test_searching_functions.py`.
- **Citation keys (relative to `rstsr/rstsr-core` unless absolute):** `sort` = `src/tensor/sorting.rs`; `opsort` = `src/operators/sorting.rs`; `search` = `src/tensor/searching.rs`; `opsearch` = `src/operators/searching.rs`; `diff` = `src/tensor/diff.rs`; `nz` = `src/tensor/nonzero.rs`; `dds` = `tests/doc_draft/sorting/`; `ddm` = `tests/doc_draft/manipulation/`; `nimpl` = `../rstsr-native-impl/src`; `cuda` = `../crates-device/rstsr-cuda/src`; `registry` = `tests/tracking/numpy_differences.md`; `coverage` = `tests/tracking/doc_coverage.csv`.
- **Important:** an earlier 06:44 scan of these files found several defects (old `# Overload List`, `DeviceRayonAutoImpl`, stale NumPy signatures, wrong `# Panics`, wrong searchsorted complex advice, wrong diff shape claim, missing `# Notes` differences, etc.). **The writer fixed all of those between 06:45 and 06:50**; §6 lists what remains, and §6.0 lists what was verified fixed so it is not re-reported.

---

## 1. Inventory

### 1.1 Sorting family (`sort`, `argsort`, `sort_custom`, `argsort_custom`)

- Module header `sort:1-2`: "Sorting tensor API: `sort`, `argsort`, and the `_custom` comparator variants, with argument type `SortArgs`." (`SortArgs` defined in `opsort`).
- `opsort:1-2`: "Sorting operator traits: `OpSortAPI`, `OpArgSortAPI`, and `OpSortCustomAPI` (user comparator)."
- Types/traits: `SortArgs` (`opsort:15-24`; docs `8-13`; default `26-30`; `From` impls `32-67`: `()`, `Option<()>`, `isize`, `bool`, `(isize, bool)`, `(isize, bool, bool)`); `OpSortAPI` (`opsort:108`), `OpArgSortAPI` (`opsort:141`), `OpSortCustomAPI` (`opsort:166`).

| Item | Lines | Role / current doc shape |
|---|---|---|
| `argsort_f` | 15 | minimal (`See also [argsort]`) |
| `argsort` | 161 (doc 53-160) | anchor: prose 53-63; `# Parameters` 65 (Overloads 70-78); `# Returns` 80; `# Device support` 85; `# Examples` 94 (1-D 96-104, NaN/descending 105-119); `# Notes` 121; `# Panics` 135; `# See also` 143 |
| `TensorAny::argsort_f`, `::argsort` | 191, 201 | minimal |
| `sort_f` | 216 | minimal |
| `sort` | 358 (doc 234-357) | anchor: prose 234-242; `# Parameters` 244 (Overloads 249-257); `# Returns` 259; `# Device support` 264; `# Examples` 273 (1-D 275-283, 2-D 285-299, NaN 300-315); `# Notes` 317; `# Panics` 332; `# See also` 340 |
| `TensorAny::sort_f`, `::sort` | 380, 390 | minimal |
| `sort_custom_f` | 405 | minimal |
| `sort_custom` | 514 (doc 427-513) | anchor: prose 427-435; `# Parameters` 437; `# Returns` 445; `# Device support` 450; `# Examples` 456; `# Panics` 494; `# See also` 502 |
| `TensorAny::sort_custom_f`, `::sort_custom` | 655, 666 | minimal |
| `argsort_custom_f` | 530 | minimal |
| `argsort_custom` | 629 (doc 556-628) | anchor: prose 556-560; `# Parameters` 562; `# Returns` 570; `# Device support` 575; `# Examples` 581; `# Panics` 609; `# See also` 617 |
| `TensorAny::argsort_custom_f`, `::argsort_custom` | 689, 701 | minimal |

- **Overload presentation (current):** no `# Overload List`; parameter-level `Overloads:` under `args` in `argsort` (`sort:70-78`) and `sort` (`sort:249-257`), including `()`, `None`, `isize`, `bool`, tuples, and a `SortArgs` value (`sort:77`, `sort:256`). `sort_custom`/`argsort_custom` link to `sort`/`argsort` for the forms (`sort:439`, `sort:564`) and describe only `args`/`f`. No table, no duplicate enumeration.
- **No `# Call forms` on top**; this is the O1 shape (see §8).

### 1.2 Searchsorted

- Module header `search:1`: "Searchsorted tensor API: `searchsorted` with `SearchSortedArgs`."
- Types/traits in `opsearch` (unmodified at 22:07): `SearchSide` (`opsearch:18-23`, docs `7-16`, `From<SearchSide> for bool` `25-29`, `From<bool>` `166-177`, `TryFrom<&str>` `145-155`, `FromStr` `157-164`); `SearchSortedArgs` (`opsearch:48-53`, docs `31-46`, default `55-59`; conversions `61-143` for `()`, `Option<()>`, `SearchSide`, `&str`/`String`/`&String`, `Vec<T: Into<usize>>`, `&Vec<...>`, `(SearchSide, Vec<usize>)`, `(&str, Vec<usize>)`); `OpSearchSortedAPI` (`opsearch:285-306`, full contract `179-279`); `OpNonzeroAPI` (`opsearch:308-325`).
- Module header `opsearch:1` is **stale** (says only "Searchsorted operator trait and argument types." though the module also owns `OpNonzeroAPI` and `SearchSide`); see §6.1.

| Item | Lines | Role / current doc shape |
|---|---|---|
| `searchsorted_f` | 10 | minimal |
| `searchsorted` | 194 (doc 51-193) | anchor: prose 51-69; `# Parameters` 71 (Overloads 81-87; side/sorter semantics 88-93); `# Returns` 95; `# Device support` 101; `# Examples` 112 (default 114-123, left/right 125-139, sorter 141-154); `# Notes` 156; `# Panics` 167; `# See also` 175 |
| `TensorAny::searchsorted_f`, `::searchsorted` | 221, 241 | minimal |

- Current prose covers: `x1` sorted order (`ExtSortCmp`), NaN/complex order rules, real `sort`/`argsort` advice with `.to_vec()`, complex needing `argsort_custom`, `x2` any shape/layout. The old wrong "sort complex x1 with sort" and "`SearchSortedArgs` owns the order" claims are gone.

### 1.3 Diff

- Module header `diff:1`: "diff tensor API: n-th order discrete differences along an axis."
- `slice_pair_view` private (`diff:113-135`).

| Item | Lines | Role / current doc shape |
|---|---|---|
| `diff_f` | 8 | minimal |
| `diff` | 251 (doc 137-250) | anchor: prose 137-145; `# Parameters` 147 (Overloads 153-156; `n` 157-159; `prepend`/`append` 160-163); `# Returns` 165; `# Device support` 174; `# Examples` 181 (two blocks 183-212); `# Notes` 214 (signature triples 216-218; deviation paragraph 220-225); `# Panics` 227; `# See also` 235 (related functions 242-244) |
| `TensorAny::diff_f`, `::diff` | 292, 308 | minimal |

- Current prose: shape formula now includes `prepend`/`append`; `n = 0` semantics stated (validates axis/sides, concatenates, returns copy); axis overloads list the six integer types + `None`/`()`; same-storage-`R` + no scalar/broadcast stated; CUDA/HIP dtype limits stated; `# Notes` has a deviation paragraph; `# See also` lists `concat`/`slice`.
- The previous 2-D `[[1,3,6]] → [[2 3]]` docstring example was **removed** at 06:50, which resolves the earlier missing-`doc_draft` gap.

### 1.4 Nonzero

- Module header `nz:1`: "Nonzero tensor API: `nonzero` returning one index tensor per dimension."
- `nonzero_f` 8; `nonzero` 157; associated `nonzero_f` 182, `nonzero` 189.

| Item | Lines | Role / current doc shape |
|---|---|---|
| `nonzero` | 157 (doc 45-156) | prose 45-54; warning div 56-62; explanation + `order_semantics` link 64-69; `# Parameters` 71; `# Returns` 76; `# Device support` 81; `# Examples` 89; `## Difference between [RowMajor] and [ColMajor]` 105; `# Notes` 124; `# Panics` 135; `# See also` 141 |

- Current state: O0 shape (no overload section); verbatim (b) div; RowMajor example in main `# Examples` and **only** ColMajor in the difference subsection (duplication removed); dtype/device support and `# Notes` deviation paragraph added; NumPy inline link present; 0-D error and all-zero/empty behavior stated; returns link fixed.

---

## 2. Semantics from source

Source code was not changed by the doc rework; source line references below are current.

### 2.1 Sorting

**Accepted forms** (`opsort:32-67`; `args: impl Into<SortArgs>`): `SortArgs` value (fields, or `default()`), `()`, `None` (`Option<()>`), `isize`, `bool` (= descending on last axis), `(isize, bool)`, `(isize, bool, bool)`. **No** other integer types, `Option<isize>`, `Option<bool>`, `&SortArgs`, or `&isize`; unsuffixed integer literals resolve to `isize` because it is the only integer impl, but `Some(0)`/`0usize`/`0i32` do not compile. `None` infers `Option<()>`; it means defaults and never flattens.

**Axis, ordering, ties, NaN, stability**

- `axis` normalized with `rstsr_check_axis!` (`rstsr-common/src/error.rs:351-365`); negative counts from the back; 0-D always `AxisError`; static `Ix0` compiles and fails at runtime (unlike `diff`).
- Built-in order: `ExtSortCmp::ext_total_cmp` (`rstsr-dtype-traits/src/ext_sort_cmp.rs:18-31`): ints/bools by `Ord`; floats with NaN greater than everything and NaN==NaN, `-0.0 == 0.0`; complex with every finite value before every NaN-bearing value, NaN-bearing values part-wise lexicographic with NaN components last; `half` under the `half` feature.
- CPU kernel `sort_line_cpu_serial` (`nimpl/cpu_serial/sorting.rs:13-39`): ascending sorts `(value, logical position)` pairs; ties by original position; descending special-cases NaN (NaN class remains **last**; only non-NaN comparison is reversed; NaN ties keep input position). Result: ties stable and NaN last in both directions.
- `stable` is accepted and ignored: CPU serial `_stable` (`device_cpu_serial/sorting.rs:16,45`), rayon `_stable` (`feature_rayon/auto_impl/sorting.rs:17,55`), CUDA `let _ = stable` (`cuda/sort_ops.rs:268-270,291-293`; module doc `cuda/sort_ops.rs:55`). Kernels are always stable.
- Complex gate: `sort_f`/`argsort_f` call `decline_complex_sort::<T>()` **after** axis normalization and before device dispatch (`sort:31-32,229-230`; helper `sort:37-51`), raising `UnImplemented` for `Complex<f32>`/`Complex<f64>`. Message names `sort_custom` even on the `argsort` path (minor runtime wording, §7). Other dtypes/devices fail at compile time (no `ExtSortCmp` / missing device trait); not a runtime panic.
- Direct device-trait calls (`OpSortAPI`) accept complex on CPU and CUDA/HIP (`opsort:82-85`; `cuda/sort_ops.rs:3-5`); only the public wrappers decline it.

**Custom comparator**

- `f: Fn(&T, &T) -> Ordering + Send + Sync` (`sort:405-418`, `sort:530-543`); no `ExtSortCmp` or `'static` bound; ties keep input order (kernel documented stable); an inconsistent comparator is UB-free but unspecified.
- `descending = true` reverses `f`: wrapper `if descending { f(a,b).reverse() }` (`sort:417-424`, `sort:538-545`); custom kernel is called with `descending=false` and `is_nan=&|_| false` on CPU (`device_cpu_serial/sorting.rs:80,100`). **No NaN class handling in the custom path**: a comparator that orders NaN last (e.g. `ext_total_cmp`) puts NaN **first** when descending. Now documented on `sort_custom`/`argsort_custom` (`sort:439-441`, `sort:564-566`) and in `sort`/`argsort` Notes (`sort:130-133`, `sort:327-330`).
- Available only where `OpSortCustomAPI` is implemented: `DeviceCpuSerial` (`device_cpu_serial/sorting.rs:61`) and its rayon/Faer counterpart (`feature_rayon/auto_impl/sorting.rs:81`). CUDA/HIP do not implement it (host closure), so calls are compile-time absent (`opsort:159-165`).

**Result / errors / device matrix**

- `sort` → fresh owned `Tensor<T, B, IxD>`; `argsort` → `Tensor<usize, B, IxD>`; same shape; axis-local positions. Result layout `shape.new_contig(None, device.default_order())`, offset 0, independent of input strides (`opsort:101-107,136-140`). 0-D errors; empty/zero-length axes return empty tensors of the same shape (no panic).
- `_f` returns `Err` for axis/0-D (`AxisError`), complex (`UnImplemented`), device/allocation errors; infallible wrappers panic via `rstsr_unwrap`.
- Device matrix: `DeviceCpuSerial` (`device_cpu_serial/sorting.rs:5,34,61`), `DeviceFaer` via rayon impls (`feature_rayon/auto_impl/sorting.rs:6,44,81`), CUDA/HIP (`cuda/sort_ops.rs:254,276`; HIP symlink). Built-in dtypes CPU: `ExtSortCmp` set = bool, ten ints incl. i128/u128, f32/f64, f16/bf16 (enabled for `rstsr-core` via `half`), complex (declined at wrapper). CUDA/HIP: `CudaSortCmp` = bool, ints through 64 bits, f32/f64, f16/bf16, complex; no i128/u128 (`cuda/dtype.rs:121-133`). Custom: CPU devices only.
- Public device names: `DeviceCpuSerial`, `DeviceFaer`, `DeviceCpu` (alias = `DeviceFaer` iff `faer_as_default` is enabled; `rstsr-core/src/lib.rs:45-49`; default features include `faer`, `faer_as_default`; `rstsr-core/Cargo.toml:37`), `DeviceCuda`/`DeviceHip`.

**Caller pitfalls**

- `stable=false` does nothing; `None` never flattens; complex needs custom comparator (`ExtSortCmp` is not in `rstsr::prelude`; it is `rstsr_dtype_traits::ExtSortCmp`, re-exported by `prelude_dev`); `argsort` returns a tensor, not a host `Vec` (use `.to_vec()` for a sorter); free functions accept owned/ref/view through `impl TensorViewAPI`, associated methods borrow `&self`.

### 2.2 Searchsorted

**Accepted forms** (`args: AArg`, `AArg: TryInto<SearchSortedArgs, Error: Into<Error>>`; `opsearch:31-59,61-177`): `SearchSortedArgs { side, sorter }` / `default()`; `()`; `None`; `SearchSide`; `"left"`/`"right"` `&str`; `String`/`&String`; `Vec<T: Into<usize>>` / `&Vec<T: Into<usize> + Clone>` (resolves only for `usize`, `u8`, `u16`; no `u32`/`u64`/`i32`); `(SearchSide, Vec<usize>)`; `(&str, Vec<usize>)`; `FromStr`; `SearchSide::from(bool)` (`false`=left, `true`=right; NumPy rejects bool). A bare `bool` is **not** accepted as `args`; no `Option<side>`/`Option<Vec>`, no slice/array sorter, no `(side, &Vec)`, no `&SearchSortedArgs`.

**Validation order (`search:25-48`)**: args conversion (`InvalidValue` for bad side string) → same device instance (`DeviceMismatch`) → sorter length (`InvalidValue`) → each sorter entry `< x1.size()` (`InvalidValue`) → `x1` rank 1 (`InvalidLayout`) → device call. Sorter validation runs before rank check and even when `x2` is empty. No uniqueness/permutation/sortedness check; in-range duplicates are accepted but outside the precondition.

**Semantics**

- `x1` sorted ascending under `ExtSortCmp`; sortedness not validated. `left`: first `i` with `x1[i] >= v`; `right`: first `i` with `x1[i] > v`. NaN==NaN, NaN after every finite value; complex: finite class before NaN-bearing class, part-wise lexicographic with NaN part last (`nimpl/cpu_serial/searching.rs:16-55`; parity tests `tests/core_func/searching/test_searchsorted.rs:29-43,321-378,381-404`; NumPy probe: x1 `[0,1,nan,nan]`, keys `[nan,0.5,2.0]` → left `[2,1,2]`, right `[4,1,2]`).
- `sorter`: searched sequence is `x1[sorter[j]]`; positions index the permuted sequence (NumPy parity; parity test `test_searchsorted_with_sorter`). Host `Vec` data; CUDA/HIP upload a nonempty sorter with blocking upload/sync before launch (`opsearch:205-213`); no device-tensor sorter.
- `x2` any shape/layout (0-D, transposed, negative stride, offset, broadcast); output is fresh `Tensor<usize, B, IxD>` with shape of `x2`, layout `new_contig(None, device.default_order())`, offset 0; no aliasing (`opsearch:215-225`; CPU output config `device_cpu_serial/searching.rs:18-23`; test `test_output_layout_default_order`).
- Empty: empty `x1` → all 0; empty `x2` → empty output with `x2` shape, sorter validation still runs; nonempty sorter with empty `x1` fails length check. 0-D `x2` → 0-D output.
- Device matrix: CPU serial `T: Clone + ExtSortCmp` (`device_cpu_serial/searching.rs:7`); rayon `+ Send + Sync` (`feature_rayon/auto_impl/searching.rs:8`); CUDA/HIP `T: CudaSortCmp` (`cuda/search_ops.rs:381`; HIP symlink). CPU: bool, all ints incl. i128/u128, f32/f64, f16/bf16, complex. CUDA/HIP: bool, ints through 64 bits, f32/f64, f16/bf16, complex; no i128/u128 (`cuda/dtype.rs:121-133`).
- Errors: `InvalidValue` (bad side/sorter), `DeviceMismatch`, `InvalidLayout` (x1 rank), device/allocation errors; `_f` returns `Err`, infallible form panics. `OpSearchSortedAPI` owns direct-call validation order and CUDA/HIP stream details (`opsearch:179-279`).

**Pitfalls** (now documented): complex `x1` cannot use `sort`/`argsort` (use `argsort_custom` or hand sorter; `argsort` result needs `.to_vec()`); same dtype `T` required for `x1`/`x2` (NumPy promotes); scalar key must be a 0-D tensor; output dtype `usize`; sorter must be a host `Vec` (or `&Vec`).

### 2.3 Diff

**Signature** (`diff:8-27`): `diff_f<R, T, B, D>(x: &TensorAny<R, T, B, D>, axis: impl TryInto<AxisIndex<isize>, Error: Into<Error>>, n: usize, prepend: Option<&TensorAny<R, T, B, D>>, append: Option<&TensorAny<R, T, B, D>>) -> Result<Tensor<T, B, IxD>>`; `diff` unwraps (`diff:251-...`). `x` and sides share `R`, `T`, `B`, `D`; sides require the same storage representation `R` as `x` (owned `x` needs owned sides, view `x` needs view sides); no scalar/list/broadcast form.

**Axis**: `usize, isize, u32, u64, i32, i64` and references, `AxisIndex<isize>`/`<usize>`, `Option<isize>`/`None`, `()` (`rstsr-common/src/axis_index.rs:435-541`). Not accepted: `i8/i16/u8/u16/i128/u128`, `Option<i32/u32/u64>`, bool, tuples/slices. `axis` is required positionally; `None`/`()` selects the **last** axis (`AxisIndex::None` → `-1`, `axis_index.rs:458-464`), not a flatten. 0-D: `AxisError` at runtime for dynamic dims; with static `Ix0`, `D: DimSmallerOneAPI` makes the call compile-time absent (`rstsr-common/src/layout/dim.rs:113,134-138`). NumPy rejects `axis=None` (probe TypeError) and defaults to `-1`.

**Validation**: axis first, then sides: same device instance (`DeviceMismatch`), same `ndim` (`InvalidLayout`), same shape outside `axis` (`InvalidLayout`); any side length along `axis` is allowed (including 0 by the predicate). Checks run even when `n = 0`.

**Algorithm and results** (`diff:59-110`):

- parts = `[prepend?, x, append?]`; if one part, `into_owned(x)`; else `concat_f((parts, axis))`. Then `n` passes: break if current axis size is 0; else slice `[0..size-1]` and `[1..size]`, allocate `shape_out` with `axis = size - 1` in `device.default_order()`, subtract via `op_mutc_refa_refb`, continue.
- Result shape: axis length `max(0, len(x) + len(prepend) + len(append) - n)`; other axes unchanged; dtype `T`.
- Layout: for `n >= 1`, each pass allocates default-order contiguous, so final result is default-order contiguous; for any `prepend`/`append` concat (`n = 0` or more), `concat_f` returns default-order contiguous (`creation_from_tensor.rs:650-660,821`). **Exception:** `n = 0` with neither side takes `into_owned` (`diff:66-69`), which preserves `x`'s layout when it covers the whole storage and otherwise gathers visible elements in `TensorIterOrder::K` (`ownership_conversion.rs:257-269`; `asarray.rs:266`); this is not necessarily default-order contiguous and may preserve non-contiguous strides. The docstring currently says "keeps its layout" (see §6.2).
- `n = 0` with sides: validates axis/sides, concatenates, returns copy of concatenation. NumPy's `n = 0` returns `a` itself before any validation, ignores `axis`/`prepend`/`append`, and accepts 0-D (`numpy/lib/_function_base_impl.py:1497-1498`; probes: `np.diff(x, n=0, prepend=[9]) is x` True; `axis=99` ignored; `np.diff(np.array(3), n=0)` → `array(3)`). Current docs state this.
- Dtypes / arithmetic: `T: Clone + Default + Sub<Output = T>` (`diff:19`); CPU subtract generic `a - b` (`device_cpu_serial/operators/op_ternary_arithmetic.rs:9,19-25`; rayon `feature_rayon/auto_impl/op_ternary_arithmetic.rs:9,19-25`), assignment via `DTypeCastAPI` (`device_cpu_serial/assignment.rs:27-35`). CPU therefore excludes bool (no `Sub`) and supports ints/floats/complex/half in principle, including i128/u128. CUDA/HIP: `CudaArith` + `CudaDType` assignment (`cuda/operators.rs:14-27`; `cuda/assignment.rs:84-92`; `cuda/dtype.rs:75-92`) = ints through 64 bits, f32/f64, complex; no bool/half/bf16/i128/u128.
- **Unsigned hazard:** CPU `a - b` uses Rust arithmetic; when `lo > hi` for unsigned types, debug builds panic ("attempt to subtract with overflow"), release wraps; NumPy wraps always (probe: `np.diff(np.array([0,1], dtype=np.uint8))` → `[1]`; `np.diff(np.int8([-128,127]))` → `[-1]`). CUDA uses native arithmetic. No unsigned diff test exists; docs currently do not mention overflow behavior (§6.2, §7).
- `bool`: NumPy uses `not_equal`/XOR (`numpy/lib/_function_base_impl.py:1538`); RSTSR excludes bool; current docs state this.
- Errors: `_f` (`AxisError`, `DeviceMismatch`, `InvalidLayout`, device/allocation/sub errors); debug overflow panics even in `_f`; `diff` unwraps. No dedicated `OpDiffAPI`; composed of concat/slice/`OpSubAPI`.
- Symmetry: `diff` `n >= 2` with sides uses concat then passes; `n` > combined axis length → empty axis (probe NumPy same).

### 2.4 Nonzero

- `nonzero_f<T, B, D>(tensor: impl TensorViewAPI<Type=T, Backend=B, Dim=D>) -> Result<Vec<Tensor<usize, B, IxD>>>` (`nz:8-43`); `nonzero` unwraps (`nz:157-...`). One call form (O0); accepts owned/ref/view/`&mut`; static or dynamic dims.
- Two passes: count elements `a[off] != ExtZero::ext_zero()`, then fill coordinates; both use `IndexedIterLayout::new(&la.to_dim()?, self.default_order())` (`nimpl/cpu_serial/nonzero.rs:16,40`; CPU impl `device_cpu_serial/nonzero.rs:7-21`; rayon `feature_rayon/auto_impl/nonzero.rs:10-24`; CUDA/HIP `cuda/adv_index_ops.rs:629-676`).
- **Visit order (b):** coordinate sequence follows the device default order (row-major under `RowMajor`, column-major under `ColMajor`); the input's own strides/offset do not change logical order (only logical indices matter). RowMajor matches NumPy/Array API C-order; ColMajor differs from both. The 1-D output buffers are always contiguous `usize` tensors (offset 0), one per dimension; each has length `count` (`nz:24-42`).
- Zero test: `bool` true; ints ≠ 0; floats: `±0.0` zero, NaN nonzero; complex: nonzero if either component nonzero; half under `half` feature (`ExtZero` `rstsr-dtype-traits/src/ext_zero.rs:7-47`). All-zero or empty input → `ndim` empty tensors. 0-D → `InvalidLayout` "nonzero requires ndim > 0." before device call (`nz:22`); static `Ix0` compiles and errors at runtime (`D: DimAPI`). NumPy raises `ValueError`; Array API must raise.
- Device matrix: CPU `T: ExtZero + PartialEq` (+Send+Sync rayon), i.e. bool, all ints incl. i128/u128, floats, half, complex (`device_cpu_serial/nonzero.rs:7-11`; `feature_rayon/auto_impl/nonzero.rs:10-14`); CUDA/HIP `CudaDType + CudaEqCmp` = bool, ints through 64 bits, f32/f64, f16/bf16, complex; no i128/u128 (`cuda/adv_index_ops.rs:629-635`; `cuda/dtype.rs:144-155`).
- Errors: `_f` → `InvalidLayout` (0-D), device/allocation errors (CUDA direct-call validation at `cuda/adv_index_ops.rs:636-676`); `nonzero` panics.

### 2.5 Type/trait/prelude facts

- `SortArgs`/`SearchSide`/`SearchSortedArgs` are exported by `rstsr-core/src/prelude.rs:75-76`; `ExtSortCmp` is not in public prelude (available as `rstsr_dtype_traits::ExtSortCmp` and `rstsr_core::prelude_dev::ExtSortCmp`, `prelude_dev.rs:23-26`), so Notes that mention `ext_total_cmp` correctly say "trait of `rstsr-dtype-traits`". `prelude_dev` re-exports operators (incl. `OpSearchSortedAPI`), so intra-doc links resolve.
- `Tensor<T,B,D>` = `TensorAny<Storage<T,B>, T, B, D>` (`tensorbase.rs:43`); `TensorAny<R,...>` (`:98`); `TensorView` (`:53`); `TensorViewAPI` impls for `TensorAny`, `&TensorAny`, `&mut TensorAny` (`ownership_conversion.rs:911,931,946`), so free functions accepting `impl TensorViewAPI` take owned/ref/view/mut; `diff` instead requires `&TensorAny<R,...>`.
- `half`: `rstsr-dtype-traits/Cargo.toml:11-13` has the typo `defaults = ["half"]` (no `default`), while `rstsr-core/Cargo.toml:15` enables `half` unconditionally; current docs say "enabled for rstsr-core through the `half` feature of `rstsr-dtype-traits`", which is accurate. Avoid "default-enabled `half` feature" (the old wording was fixed).

---

## 3. Order class

| Anchor | Class | Current evidence | Per-mode examples |
|---|---|---|---|
| `argsort` | (c) | (c) sentence `sort:62-63`; result default-order contiguous (`opsort:136-140`). | none needed |
| `sort` | (c) | (c) sentence `sort:241-242`; allocation default order (`opsort:101-107`). | none needed |
| `sort_custom` / `argsort_custom` | (c) | (c) sentences `sort:434-435`, `sort:559-560`; comparator is order-independent, layout default order. | none needed |
| `searchsorted` | (c) | (c) sentence `search:68-69`; result layout default order (`opsearch:215-225`; test `test_output_layout_default_order`). | none needed |
| `diff` | (c) **with `n = 0` exception** | (c) sentence `diff:143-145` currently appends "except for `n = 0` without `prepend` or `append`, where the result is an owned copy of `x` that keeps its layout." `n >= 1`/sides are default-order (`diff:88-92,66-73`); `n = 0` no-sides uses `into_owned` (`diff:66-69`), which preserves covering layouts (possibly non-contiguous) or gathers in K order (`ownership_conversion.rs:257-269`). | none needed; exception belongs in `# Returns` (see §6.2) |
| `nonzero` | **(b)** | verbatim warning div `nz:56-62`; explanation + `order_semantics` link `nz:64-69`; coordinate sequence follows `default_order()` (`nimpl/cpu_serial/nonzero.rs:16,40`). | RowMajor in main `# Examples` (`nz:89-103`); ColMajor-only in `## Difference...` (`nz:105-122`); twin has both (`dds/test_nonzero.rs`). |

- `nonzero` is the only (b) anchor in scope and the only one whose **values** change under `ColMajor`. It must be tagged `col-major-transfer` in the registry (already added, `registry:917-930`).
- Policy §4 for (c) says the sentence is "the last line of prose before the first `#` section" and "Returns owns the concrete layout contract". The `diff` (c) sentence is currently not the verbatim sentence (an exception is appended). Recommendation: restore the exact (c) sentence at `diff:143-144` and state the `n = 0` layout exception in `# Returns` (currently `diff:167-170` already implies it).
- `search` (b)-like? The `order_semantics` link may be useful, but no (b) values change; (c) is right.

---

## 4. Counterparts

### 4.1 Sort / argsort

**References**

- NumPy 2.5.2: `numpy.sort(a, axis=-1, kind=None, order=None, *, stable=None, descending=np._NoValue)` (`numpy/_core/fromnumeric.py:942`); `numpy.argsort(...)` (`:1116`); `axis=None` flattens (`:950-952,1128-1130`); `kind` `:953-957,1131-1135`; `order` `:958-963,1136-1141`; `stable` `:964-970,1142-1148` (default None/not guaranteed); `descending` `:971-978,1149-1156` (versionadded 2.5.0; NaN to end for both orders `:974-975,1152-1153`). URL `https://numpy.org/doc/stable/reference/generated/numpy.sort.html` / `numpy.argsort.html`.
- Array API 2025.12: `sort(x, /, *, axis=-1, descending=False, stable=True)`, `argsort(...)`; real-valued dtypes; NaN ordering implementation-defined. URLs `https://data-apis.org/array-api/latest/API_specification/generated/array_api.sort.html` / `...argsort.html`.

**Differences (current doc status in brackets)**

| # | Difference | Evidence | Status |
|---|---|---|---|
| 1 | Complex declined by public wrappers; NumPy accepts/sorts lexicographically; Array API scopes to real. Escape: custom comparator + `ext_total_cmp`; with `descending=true` the comparator is reversed so NaN-bearing values come first. | `sort:37-51,229-233,31-32`; `opsort:82-85`; registry 378-394; probes. | confirmed; documented in Notes (`sort:128-133,323-330`) |
| 2 | `kind`/`order` selectors absent; always stable; `stable` accepted/ignored, default true; NumPy default `stable=None` not guaranteed. | `opsort:20-23`; kernel `_stable`/`let _ = stable`; registry 397-408. | confirmed; notes say "`kind`, `order`, and `stable` are not supported" (see §6.3 for wording) |
| 3 | `axis=None` does not flatten; `None` as `args` = defaults. | `opsort:38-43`; NumPy `:950-952,1128-1130`; probe. | documented in Notes (`sort:128,324`) |
| 4 | `descending`: RSTSR reverses non-NaN and keeps NaN last; NumPy 2.5+ same for NaN; pre-2.5 NumPy has no `descending`. | `nimpl/cpu_serial/sorting.rs:20-35`; NumPy `:971-978`; probe `np.sort([3,nan,1], descending=True)` → `[3,1,nan]`. | documented ("matches NumPy 2.5 and later", `sort:324-325`) |
| 5 | `argsort` index dtype `usize` vs NumPy `intp`; 0-D `argsort`: RSTSR `AxisError`, NumPy 2.5.4 returns shape `(1,)` `[0]` (pinned 2.5.2 has no special case before dispatch; expected same, not built). | `sort:80-82,135-139`; probes. | **not documented**; see §6.3 |
| 6 | Input representations: free fns accept `impl TensorViewAPI`; NumPy array-likes; `args` is positional `Into<SortArgs>`. | signatures; `opsort:32-67`. | accepted convention |
| 7 | Result layout: device default order (under ColMajor column-major contiguous) vs NumPy C-order; (c) notice. | `opsort:101-107`; test `test_output_layout_default_order`. | (c) |

### 4.2 Searchsorted

**References**

- Array API 2025.12: `searchsorted(x1, x2, /, *, side='left', sorter=None) → array`; `x1` 1-D, `x1`/`x2` "should" real, `sorter` "array of indices", scalar `x2` accepted since 2025.12 and returns 0-D. Fetched page `https://data-apis.org/array-api/latest/API_specification/generated/array_api.searchsorted.html`; conformance `test_searchsorted` (`array-api-tests/.../test_searching_functions.py:241-292`) passes `sorter = xp.argsort(x1)` (array); `test_searchsorted_with_scalars` (`:294-343`) expects `out.shape == ()`.
- NumPy 2.5.2: `numpy.searchsorted(a, v, side='left', sorter=None)` (`fromnumeric.py:1460`); `a` 1-D sorted (`1479-1482`); side table (`1470-1475,1485-1488`); sorter array-like (`1489-1491`); returns scalar `int` for scalar `v`, array with `v`'s shape otherwise (`1493-1497`); real/complex NaN supported (`1508-1509`). URL `https://numpy.org/doc/stable/reference/generated/numpy.searchsorted.html`.

**Differences (current doc status)**

| # | Difference | Evidence | Status |
|---|---|---|---|
| 1 | Same dtype `T`/backend/device instance required; NumPy promotes mixed dtypes; scalar `v` must be 0-D tensor, returns 0-D `usize` tensor (NumPy returns `intp` scalar; Array API 2025.12 accepts scalar and returns 0-D array). | `search:10-18,25-48`; probe `np.searchsorted(int32, float64)`; `np.searchsorted([1,2,3], 2)` → `int64`. | mostly documented; Notes says "Deviation from NumPy" only; Array API scalar/real-value/sorter differences not called out (§6.4) |
| 2 | Index dtype `usize` vs NumPy `intp`; Array API default indexing dtype implementation-defined. | `search:14`; probes; Array API tests `:277-281`. | documented (`search:165`) |
| 3 | `sorter` is a host `Vec<T: Into<usize>>`/`&Vec` (practically `usize`, also `u8`/`u16`); NumPy array-like; Array API array. No device-tensor or slice sorter. | `opsearch:113-127,205-213`; `search:82-87`; standalone `rustc` trait-bound check. | documented as "host `Vec<usize>`, not a tensor"; Array API array form not explicitly contrasted |
| 4 | Complex `x1`/`x2` accepted (NumPy parity); Array API says real-valued "should"; public `sort`/`argsort` decline complex, so complex sorter comes from `argsort_custom`/manual. | `search:62-66,73-75`; `ext_sort_cmp.rs:59-92`; parity tests `:321-378`; `sort:37-51`. | documented (acceptance + custom advice); Array API real-value deviation not noted |
| 5 | NaN/signed-zero ordering matches NumPy 2.x (NaN last both sides, NaN==NaN, ±0 equal); Array API leaves NaN/signed-zero order unspecified. | `nimpl/cpu_serial/searching.rs:16-55`; tests `:29-43,381-404`; probes; Array API page notes. | documented |
| 6 | Error taxonomy: `InvalidValue`/`DeviceMismatch`/`InvalidLayout` vs NumPy `ValueError`/`TypeError`; `x1` rank runtime-checked; static types don't encode rank. | `search:25-48`; probes (2-D a → ValueError; bool sorter → TypeError). | documented |
| 7 | Sorter validation checks length/range only, before rank check and even when `x2` empty; duplicates accepted (NumPy also accepts duplicates); no sortedness check. | `search:33-45,90-92`; `opsearch:205-213`; probe `np.searchsorted([1,3,5],[4], sorter=[0,1,1])` → 3. | documented |
| 8 | Multi-dim/0-D `x2` handling; output shape = `x2` shape; 0-D output for 0-D `x2`. | `search:97-99`; tests `:160-184,406-442`. | documented |
| 9 | Side spellings extend NumPy (`SearchSide`, `"left"`/`"right"` case-sensitive, `String`/`&String`, `SearchSide::from(bool)`); bare bool not accepted. | `opsearch:18-29,61-177`; NumPy `:1485-1488`. | documented |
| 10 | Output layout default order vs NumPy C-order; (c). | `opsearch:215-225`; test `:445-484`. | (c) |

### 4.3 Diff

**References**

- Array API 2025.12: `diff(x, /, *, axis=-1, n=1, prepend=None, append=None) → array` (fetched page: `https://data-apis.org/array-api/latest/API_specification/generated/array_api.diff.html`); output size `M+N1+N2-n`, prepend/append arrays same shape except axis; new in 2024.12. Conformance `test_diff` (`array-api-tests/.../test_utility_functions.py:84-117`) and `test_diff_append_prepend` (`:118-162`, `min_version("2024.12")`).
- NumPy 2.5.2: `numpy.diff(a, n=1, axis=-1, prepend=np._NoValue, append=np._NoValue)` (`numpy/lib/_function_base_impl.py:1414`); implementation `1497-1543`: `n==0` early return `1497-1498`; `n<0` ValueError `1499-1502`; 0-D ValueError `1505-1506`; scalar prepend/append broadcast `1509-1525`; concat `1528-1529`; bool `not_equal` `1538`; loop `1539-1542`. URL `https://numpy.org/doc/stable/reference/generated/numpy.diff.html`.

**Differences (current doc status)**

| # | Difference | Evidence | Status |
|---|---|---|---|
| 1 | `prepend`/`append` must be tensors of the same storage representation `R`, dtype, and device, matching rank and shape outside `axis`; no scalar expansion/broadcast/list. NumPy expands scalars; Array API takes arrays with same shape except axis (no scalar expansion). | `diff:8-14,33-57`; NumPy `1509-1525`; Array API page; registry 410-432; parity tests `tests/core_func/manipulation/test_diff.rs:112-144`. | documented (`diff:160-163,220-222`) |
| 2 | `n = 0`: RSTSR validates axis and concatenates sides then returns a copy of the concatenation; NumPy returns `a` itself before any validation and ignores sides/axis; 0-D accepted by NumPy for n=0. | `diff:28-74`; NumPy `1497-1498`; probes. | documented in `n` bullet and Notes (`diff:157-159,224-225`) |
| 3 | `n: usize`; negative order unrepresentable (NumPy ValueError). | `diff:11`; NumPy `1499-1502`. | documented |
| 4 | `axis` required positionally; `None`/`()` = last axis; NumPy rejects `axis=None` and defaults to -1. | `diff:10,31,150-156`; probe. | documented |
| 5 | `bool` unsupported (NumPy XOR); Array API numeric "should" also excludes bool. | `diff:19`; NumPy `1538`; registry 410-432. | documented |
| 6 | Unsigned underflow: CPU Rust `a - b` debug panic / release wrap; NumPy wraps consistently; CUDA native. No unsigned test. | `device_cpu_serial/operators/op_ternary_arithmetic.rs:9`; probes `np.diff(uint8 [0,1])`→`[1]`, `np.diff(int8 [-128,127])`→`[-1]`. | **not documented**; hazard (§6.2, §7) |
| 7 | Device/dtype coverage: CPU generic over `Sub`; CUDA/HIP only `CudaArith` (ints through 64 bits, f32/f64, complex; no bool/half/i128/u128). | `diff:19-27`; `cuda/operators.rs:14-27`; `cuda/dtype.rs:75-92`. | documented (`diff:174-179`) |
| 8 | Result layout: default-order contiguous for `n >= 1` or with sides; `n = 0` no sides preserves a covering layout or gathers in K order; NumPy except n=0 identity returns C-order result. | `diff:66-92`; `ownership_conversion.rs:257-269`; `asarray.rs:266`. | partly documented; "keeps its layout" is imprecise (§6.2) |
| 9 | 0-D: both error (NumPy ValueError; RSTSR `AxisError`); static `Ix0` compile-time absent. | `diff:17`; `dim.rs:113,134-138`; NumPy `1505-1506`. | documented in Panics (`diff:229`) |
| 10 | Error kinds/fallibility: `_f` `Result` vs NumPy exceptions; debug overflow panic not converted to `Err`. | `diff:28-57`; source. | Panics extended; overflow not mentioned (§6.2) |
| 11 | Array API `prepend`/`append` since 2024.12; registry text updated (no longer claims absent). | Array API page; registry 410-432. | registry fixed |

### 4.4 Nonzero

**References**

- Array API 2025.12: `nonzero(x, /) → Tuple[array, ...]`; `x` must have ≥1 dim, 0-D must raise; indices **must** be in row-major C-style order; returned array must use default index dtype; complex/bool rules (fetched page `https://data-apis.org/array-api/latest/API_specification/generated/array_api.nonzero.html`); conformance `test_nonzero` (`array-api-tests/.../test_searching_functions.py:160-193`) asserts `idx == indices[i]` in `sh.ndindex(x.shape)` order (`185-192`).
- NumPy 2.5.2: `numpy.nonzero(a)` (`fromnumeric.py:2032`); "always tested and returned in row-major, C-style order" (`2036-2039`); tuple of arrays (`2036-2039,2049-2052`); 0-D error (`numpy/_core/src/multiarray/item_selection.c:2896`; test `test_numeric.py:1652`). URL `https://numpy.org/doc/stable/reference/generated/numpy.nonzero.html`.

**Differences (current doc status)**

| # | Difference | Evidence | Status |
|---|---|---|---|
| 1 | Coordinate sequence follows device default order: RowMajor = NumPy/Array API C-order; **ColMajor = column-major visit**, diverging from NumPy and from Array API's mandated C-order. | `nimpl/cpu_serial/nonzero.rs:16,40`; `nz:64-69`; parity tests `tests/core_func/searching/test_nonzero.rs:144-159,222-285`; probes; Array API page. | documented vs NumPy; **Array API deviation not stated** (§6.5); registry 917-930 |
| 2 | Return `Vec` of `usize` tensors vs NumPy tuple of `intp` arrays and Array API tuple of default-index arrays. | `nz:8-10,157`; probes; registry 917-927. | documented vs NumPy; Array API tuple not stated |
| 3 | 0-D: both NumPy and Array API raise; RSTSR `InvalidLayout`/panic; static `Ix0` compiles. | `nz:22`; NumPy `item_selection.c:2896`; Array API page. | documented |
| 4 | Value predicate matches NumPy/Array API: NaN nonzero, ±0 zero, bool true, complex any component, empty/all-zero → empty index tensors. | `ext_zero.rs:7-47`; tests `:29-46,161-215`. | documented in prose (`nz:48-54`) |
| 5 | Output buffers freshly allocated 1-D `usize`, offset 0, count length. | `nz:67-69`; `opsearch:308-325`. | documented |
| 6 | Error kinds/fallibility: `InvalidLayout`/panic vs NumPy/Array API exceptions. | `nz:22,135-139`; probe. | documented |

---

## 5. `doc_draft` status

- Twins live in `rstsr-core/tests/doc_draft/`; they run in `entry_row_cpu` and `entry_row_faer` (both RowMajor; `tests/entry_row_cpu.rs`, `tests/entry_row_faer.rs`). Run pattern: `cargo test -p rstsr-core --test entry_row_cpu --features "backtrace row_major" --no-default-features -- doc_<func> -- --nocapture`. **Not run by this scout.**
- Every currently displayed anchor example has a string-asserted twin. Verified at snapshot:

| Anchor | Twin | Coverage and outputs | Alignment |
|---|---|---|---|
| `sort` | `dds/test_sort.rs` (`doc_sort`) | `test_doc`: `[3,1,2]` None→`[ 1 2 3]`; 2-D axis 0/None→`[[ 2 1 3]\n [ 9 8 5]]`/`[[ 1 5 9]\n [ 2 3 8]]`; overload block None/0/true/(0,true)/(0,true,true). `test_doc_nan` (new 06:43): `[3.0, NAN, 1.0]` None→`[ 1 3 NaN]`, true→`[ 3 1 NaN]`. All `format!` string-asserted. | matches current `# Examples` (`sort` 275-315). |
| `argsort` | `dds/test_argsort.rs` (`doc_argsort`) | `test_doc`: None→`[ 1 2 0]`, 0→`[ 1 2 0]`, true→`[ 0 2 1]`, (0,true)→`[ 0 2 1]`, (0,false,true)→`[ 1 2 0]`. `test_doc_nan`: None→`[ 2 0 1]`, true→`[ 0 2 1]`. String-asserted. | matches current `# Examples` (`argsort` 96-119). |
| `sort_custom` | `dds/test_sort_custom.rs` | by_norm complex→`[ 1+1i 0+2i 3+0i]`; mod3 None→`[ 3 1 4 5 2]`; mod2 axis 0→`[[ 6 4 2]\n [ 3 1 5]]`; `(0,true)`→`[[ 3 1 5]\n [ 6 4 2]]`. String-asserted. | matches current examples (by_norm + `(0,true)`); extra axis-0/mod3 coverage. |
| `argsort_custom` | `dds/test_argsort_custom.rs` | mod2 None→`[ 2 3 0 1]`; 0→`[ 2 3 0 1]`; `(0,true)`→`[ 0 1 2 3]`. String-asserted. | matches current examples. |
| `searchsorted` | `dds/test_searchsorted.rs` | default→`[ 0 2 5]`; left/right→`[ 1]`/`[ 2]`; `SearchSide::Right`→`[ 2]`; sorter→`[ 2]`; tuple→`[ 2]`. String-asserted. | matches current `# Examples`; extra enum/tuple coverage. |
| `nonzero` | `dds/test_nonzero.rs` | RowMajor →`[ 0 0 1]`/`[ 0 2 1]`; ColMajor →`[ 0 1 0]`/`[ 0 1 2]`. `format!` string-asserted. | matches current main + ColMajor example (RowMajor duplication removed from docstring). |
| `diff` | `ddm/test_diff.rs` (`doc_diff`) | `[1,4,6,7,12]` axis 0→`[ 3 2 1 5]`; prepend `[[ 0 1]\n [ 2 1]]`; `[1,4,9,16]` -1/0/None→`[ 3 5 7]`; append n=2→`[ 2 2 2]`. String-asserted. | matches current `# Examples` (the earlier `[[1,3,6]]` docstring example was removed at 06:50, so no missing twin). |

- **Remaining `doc_draft` notes (minor):**
  1. Comment labels still read `# Overload List` / `# Examples` / `# Elaborated examples` in twins (`test_sort.rs:38`, `test_argsort.rs:29`, `test_searchsorted.rs:42`, `test_diff.rs:37`, `test_nonzero.rs:29`, `test_sort_custom.rs:35`, `test_argsort_custom.rs:30`); update to the adaptive section names for provenance (not policy-blocking).
  2. The new `SortArgs { axis: 0, ..Default::default() }` inline form (`sort:77,256`) and `A SearchSortedArgs value` (`search:87`) have no `doc_draft` call-form case yet; adding one assertion each would keep doc_draft-first coverage of all displayed forms (optional; parity tests cover some forms: `tests/core_func/sorting/test_sort.rs`, `tests/core_func/searching/test_searchsorted.rs:545-585`).
  3. `diff` docstring hidden asserts now use `format!` string comparisons for all displayed outputs (`diff:190,211,212`); good.
  4. `nonzero` docstring hidden asserts still use `.to_vec()` (`nz:100-101,118-121`); policy SHOULD string-assert displayed outputs, and the twin already uses `format!`; consider switching to `assert_eq!(format!("{}", coords[0]), "[ 0 0 1]")` for parity with other anchors.
- The twins import `TESTCFG.device`; the ColMajor nonzero case switches the cloned device order. `sort_custom`/`argsort_custom` run on both CPU entries; CUDA/HIP device crates do not run these twins (custom trait absent).

---

## 6. Doc defects

### 6.0 Resolved since the initial 06:44 scan (verified current, no need to re-report)

- `# Overload List` removed from all four anchors; parameter-level `Overloads:` under `args` (sort/argsort/searchsorted) and `axis` (diff); `SortArgs` literal bullet added; searchsorted form list completed.
- `DeviceRayonAutoImpl` replaced by public device names; device dtype coverage added; custom anchors' CUDA/HIP compile-time absence stated; `half` wording corrected.
- sort/argsort: stale NumPy signature replaced with full 2.5 signature; `kind`/`order`/`axis=None` deviations added; `NaN`/descending examples added (`sort:300-315`, `argsort:105-119`) and matched by `test_doc_nan` twins; `# Panics` corrected (axis/0-D, complex, device error, compile-time absent); complex `ext_total_cmp` closure and descending-reversal caveat added on Notes and custom anchors; em dashes removed from sorting prose.
- searchsorted: wrong complex advice and `SearchSortedArgs`-owns-order claim fixed; order rules (complex class rule) and host-`.to_vec()` points added; `x1`/`x2` type wording fixed; 0-D/empty semantics; Notes expanded (scalar wrap, same dtype, host sorter, usize dtype); `# Panics` device error added; `OpSearchSortedAPI` linked.
- diff: shape formula corrected for `prepend`/`append`; axis accepted forms listed; `n = 0` behavior and no-scalar/no-broadcast sides documented; `# Notes` deviation paragraph added; `# Panics` extended; `# See also` `concat`/`slice` added; 2-D `[[1,3,6]]` docstring example removed (so no missing `doc_draft` twin).
- nonzero: verbatim (b) warning div; explanation + `order_semantics`; all-zero/empty and 0-D behavior; dtype/device support with public names; duplication of RowMajor example removed; `Vec`/link style fixed; NumPy inline link and deviation paragraph added; `# Panics` device error added.
- Registry updated at 06:16-06:50 for sort complex, sort stability (now "accepted but ignored"), diff (`n=0`/`axis=None`/Array API prepend/append), nonzero coordinate sequence (`registry:917-930`), and searchsorted host sorter/dtype (`registry:932-945`).

### 6.1 Cross-cutting / tracking

1. **REQUIRED — `coverage` rows 58 (`tensor/sorting.rs`), 59 (`tensor/searching.rs`), 60 (`tensor/diff.rs`), 62 (`tensor/nonzero.rs`) are still batch `na` and their notes describe the removed `Overload List`.** Update to `P3-C3` with adaptive notes, e.g.:
   - row 58: `adaptive; overload=O1 (args: () / None / isize / bool / tuples / SortArgs in Parameters; Overload List removed); device support; complex & descending caveats; twins doc_sort/doc_argsort incl. test_doc_nan`
   - row 59: `adaptive; overload=O1 (args: defaults / side / host sorter / tuple / SearchSortedArgs in Parameters; Overload List removed); order & complex rules; sorter upload delegated to OpSearchSortedAPI; twin doc_searchsorted`
   - row 60: `adaptive; overload=O1 (axis: ints / None / ()); n=0 & prepend/append differences; layout caveat; twin doc_diff`
   - row 62: `adaptive; overload=O0 (audit-only; no overload); col-major coordinate sequence difference; twin doc_nonzero`
2. **MEDIUM (precision) — `# Device support` says "`DeviceFaer` (the default `DeviceCpu` when the `faer` feature is on)" in six places:** `sort:87-88,266-267,452-453,577-578`, `search:103-104`, `nz:83-84`. `DeviceCpu` is `DeviceFaer` only when `faer_as_default` is enabled (default features include both; `rstsr-core/Cargo.toml:37`, `src/lib.rs:45-49`); with `--no-default-features --features faer,...`, `DeviceCpu` remains `DeviceCpuSerial`. Use "the default `DeviceCpu` when the `faer_as_default` feature is enabled (on by default)".
3. **LOW — `opsearch:1` module header stale:** "Searchsorted operator trait and argument types." The module also owns `OpNonzeroAPI` (`opsearch:308`), `SearchSide`, and `SearchSortedArgs`. Update to mention nonzero/search types (if operator modules are in C3 scope).
4. **LOW — `opsearch:31-46` `SearchSortedArgs` doc duplicates the anchor's call-form list** and says "a sorter sequence" although only `Vec`/`&Vec` are accepted. Consider a short pointer ("accepted spellings are enumerated on [`searchsorted`]; this type owns fields and defaults", parallel to `SortArgs`) and say `Vec`.
5. **LOW — `opsort:8-13` `SortArgs` doc** says "Mirrors `ReduceArgs`-style conversion ergonomics ... tuples override individual fields"; `ReduceArgs`'s second tuple component is `keepdims` while `SortArgs`'s is `descending`. Drop the analogy or spell out the difference.
6. **LOW/OPTIONAL — registry additions:** confirmed but unregistered: sort/argsort `axis=None` no-flatten, `argsort` `usize` vs `intp`, 0-D argsort (probe 2.5.4; pinned source untested); diff unsigned overflow (see §6.2); nonzero entry could state the Array API C-order requirement and list `test_visit_order_strided_input_both_orders` / `test_visit_order_empty_and_full_col_major`; searchsorted entry could note complex acceptance. `numpy_differences.md` was updated at 06:50 but these are not present.
7. **LOW — `ExtSortCmp` trait doc (`rstsr-dtype-traits/src/ext_sort_cmp.rs:24,28-30`)** says NaN orders last "including in descending sorts"/"regardless of sort direction"; true for built-in kernels, but custom wrappers reverse the comparator. The anchors now document the caveat; optionally scope the trait sentence (out of C3 file scope).
8. **No em/en dashes or `DeviceRayonAutoImpl` remain** in the six scoped files (checked). No `# Overload List` remains in the four anchors. Broken intra-doc links were not checked by rustdoc; targets appear to resolve via `prelude_dev` (`ExtSortCmp`, `OpSearchSortedAPI`, `concat`, `slice`, `asarray`, `AxisIndex`, `SortArgs`, `SearchSide`, `SearchSortedArgs`).

### 6.2 Diff

1. **MEDIUM (factual precision) — `diff:143-145` overstates the `n = 0` layout exception.** "where the result is an owned copy of `x` that keeps its layout" is true only when `x`'s layout covers the whole storage (`into_owned_keep_layout`); for sliced/broadcast/offset views the visible elements are gathered in `TensorIterOrder::K` (`ownership_conversion.rs:257-269`; `asarray.rs:266`; source comment `diff:66-69`). Also policy §4 wants the exact (c) sentence as the last prose line, with Returns owning the layout contract. Suggest:
   - Restore the verbatim sentence at `diff:143-144`: "Logical values are identical under [`RowMajor`] and [`ColMajor`]; the memory layout of a newly allocated result follows the device default order."
   - In `# Returns` (`diff:167-170`), after the sentence about `n >= 1`/sides, add: "The exception is `n = 0` with neither `prepend` nor `append`: the result is an owned copy of `x`; its layout is kept only when the layout covers the whole storage, and non-covering layouts are gathered in K order (so the result is not necessarily default-order contiguous)."
2. **MEDIUM (runtime hazard not documented) — unsigned subtraction overflow.** CPU uses Rust `a - b` (`device_cpu_serial/operators/op_ternary_arithmetic.rs:9`): debug builds panic on underflow (e.g. `rt::diff(&[1u8, 0u8], -1, 1, None, None)`), release builds wrap; NumPy wraps consistently (probes). CUDA/HIP use native arithmetic. Current docs say only that the element type must implement `Sub`; `# Notes` lists deviations but omits this. Recommend adding to `# Notes` (and, if the lead classifies it, to the registry): "Integer subtraction follows Rust arithmetic: in debug builds an unsigned underflow panics; in release builds it wraps. NumPy wraps in all builds." Optionally add the debug-panic note to `# Panics` (`diff:227-233`).
3. **LOW — NumPy signature in `# Notes` (`diff:216`)**: `numpy.diff(a, n=1, axis=-1, prepend=None, append=None)` simplifies NumPy's actual `prepend=np._NoValue, append=np._NoValue` (passing `None` is not the same as omitting). Sort/argsort/searchsorted entries use exact signatures; use `prepend=np._NoValue, append=np._NoValue` or add "(omitted by default)".
4. **LOW — `# Panics` (`diff:227-233`)**: lists axis/side/device errors, but not the debug integer-overflow panic (see item 2), and does not mention that static `Ix0` is compile-time absent while dynamic 0-D reaches the axis error. Optional clarifications.
5. **LOW — `x` bullet (`diff:149`) "owned or borrowed":** signature takes `&TensorAny`; "owned or borrowed" means an owned tensor or view passed by reference. Rewording to "an owned tensor or view, by reference" avoids implying by-value passing. Also sides require the *same device instance* (`same_device`), not merely same device type; current "device" wording is acceptable but could say "same device".
6. **No issue now:** shape formula (`diff:167-170`), `n`/axis/side semantics, `# Notes` difference paragraph (`diff:220-225`), `# Device support` (`diff:176-179`), `# Examples` vs `doc_draft` (all present), `# See also` related functions.

### 6.3 Sorting family

1. **MEDIUM (contradiction) — `# Notes` says `stable` "is not supported" while the API accepts it.** `argsort` Notes `sort:127-129` and `sort` Notes `sort:323-324`: "`kind`, `order`, and `stable` are not supported (the sort is always stable)". Meanwhile the overloads document `(axis, descending, stable)` as accepted (`sort:73-75,252-254`), `SortArgs.stable` defaults to `true` and says "accepted but does not select unstable" (`opsort:20-23`), and the registry entry (`registry:397-408`) says "accepted but ignored". Change to, e.g.: "`kind` and `order` are not supported; `stable` is accepted for parity with NumPy/Array API but ignored, because the sort is always stable." Optionally state that `stable = false` does nothing.
2. **LOW — `argsort` Notes do not state the index-dtype difference.** The returned indices are `usize` (`sort:80-82`), NumPy returns `intp` (probe `int64` here; Array API indexing dtype implementation-defined). Add one clause: "The index dtype is `usize` (NumPy `intp`)." Optionally note 0-D `argsort`: RSTSR raises `AxisError`; NumPy 2.5.4 returns shape `(1,)` `[0]` (pinned 2.5.2 source has no 0-D special case, not built; state only if verified on 2.5.2).
3. **LOW — Notes phrase "`axis = None` does not flatten the input here"** (`sort:128,324`) is slightly confusing because `axis` is not a parameter; RSTSR has no flattening form, and passing `None` as `args` selects defaults. Suggested: "passing `None` as `args` selects the default arguments; it does not flatten the input (NumPy's `axis=None` does)."
4. **LOW — `doc_draft` coverage of the `SortArgs` literal form** (`sort:77,256`): add a call-form assertion to `doc_sort`/`doc_argsort` twins (e.g. `rt::sort(&a, SortArgs { axis: 0, ..Default::default() })`) so every displayed form has a twin.
5. **OPTIONAL — `ExtSortCmp` trait doc caveat** (see §6.1.7): anchors and registry now cover custom descending reversal; a cross-reference from the trait doc would prevent a reader from over-generalizing "regardless of sort direction".
6. **Verified good:** `# Panics` for all four anchors (`sort:137-139,334-336,496-498,611-613`) now correctly state axis/0-D, complex, device error, and compile-time absence; custom comparator panics/unspecified-order caveat; complex closure form; descending NaN caveat; device matrices; `SortArgs` struct form; `# See also` related/variants; `(c)` sentences for all four.

### 6.4 Searchsorted

1. **MEDIUM (API-accordance completeness) — `# Notes` says "Deviation from NumPy" only.** Several statements are equally deviations from the Array API 2025.12: scalar `x2` (Array API accepts a scalar and returns a 0-D array; RSTSR requires a 0-D tensor), `sorter` (Array API index array; RSTSR host `Vec`), and complex `x1`/`x2` (Array API says "should have a real-valued data type"; RSTSR accepts complex like NumPy). Suggest renaming the paragraph to "Deviation from NumPy and the Array API standard:" and covering:
   - scalar `x2` wrapped in a 0-D tensor and returned as 0-D tensor;
   - host `Vec` sorter, not a tensor;
   - complex accepted (NumPy parity, beyond Array API's real-valued guidance);
   - same-dtype operands with no promotion (NumPy promotes; Array API has no promotion).
2. **LOW (formatting) — blank line at `search:78`** between the `x2` bullet (`:76-77`) and the `args` bullet (`:79`) splits the Parameters list into a loose list (the `Overloads` block still attaches, but it reads as a separate list in rendered Markdown). Remove the blank line for consistency.
3. **LOW — `args` bullet type text** "TryInto [`SearchSortedArgs`]" (`search:79`): could link `TryInto` (`[`TryInto`]`) or say "any type converting into [`SearchSortedArgs`]". Cosmetic.
4. **LOW — `SearchSide::from(bool)`** is documented in Parameters (`search:93`) and `SearchSide` (`opsearch:7-16`); the `# Overloads` list does not list it as a call form (it is a side constructor, not an `args` form). Current wording is accurate; no change needed unless the form list should mention `true`/`false` explicitly.
5. **LOW — Notes index dtype**: "the returned index dtype is `usize`" (`search:165`) is clear; adding "(NumPy `intp`; Array API default indexing dtype)" would parallel sort/argsort. Optional.
6. **Verified good:** complex/NaN order prose, real/complex sorter advice, `x1`/`x2` params, 0-D/empty returns, device dtype matrix + `half` wording, `OpSearchSortedAPI` link (`search:109-110,187`), `# Panics`, `# See also`.

### 6.5 Nonzero

1. **MEDIUM (API-accordance completeness) — `# Notes` says "Deviation from NumPy" only.** Array API 2025.12 explicitly requires indices in **row-major, C-style order** and a **tuple** of default-index arrays. Under `ColMajor`, RSTSR's coordinate sequence violates the Array API requirement, and `Vec` differs from both NumPy's tuple and Array API's tuple. Update the paragraph to "Deviation from NumPy and the Array API standard:" and state both points (the `ColMajor` difference is already registered as `col-major-transfer`, `registry:917-930`).
2. **LOW — hidden assertions use `.to_vec()` (`nz:100-101,118-121`)** instead of asserting the printed strings; the twin (`test_nonzero.rs`) uses `format!` string assertions. Switch to `assert_eq!(format!("{}", coords[0]), "[ 0 0 1]")` for consistency with the example output (policy SHOULD for displayed examples).
3. **LOW — module header `nz:1`** is fine; `# Returns` and `# Parameters` now correct; `# Panics` includes device errors; no duplicate RowMajor example remains.
4. **Verified good:** (b) warning div verbatim (`nz:56-62`), explanation + `order_semantics` link (`nz:64-69`), RowMajor/ColMajor examples (`nz:89-122`), all-zero/empty and 0-D prose, device dtype list, `Vec`/link style, inline NumPy link and deviation paragraph (`nz:124-133`), `# See also` `count_nonzero`.

---

## 7. Runtime findings / hazards (not to fix in this doc pass unless lead directs)

1. **`diff` `n = 0` is not NumPy's identity early-return** (intentional-looking divergence; now documented `diff:157-159,224-225`, registry 410-432): RSTSR validates `axis` and sides and applies `prepend`/`append` even for `n=0` (e.g. `rt::diff(&x, 99, 0, None, None)` errors with an axis error, unlike NumPy's n=0 early return); NumPy returns `a` itself, ignoring all arguments including 0-D/invalid axis/prepend (probes). Also the RSTSR `n=0` result is a new owned tensor (layout preserved for covering layouts, K-gather otherwise), not `x` aliased.
2. **`diff` unsigned underflow:** CPU Rust `a - b` (`device_cpu_serial/operators/op_ternary_arithmetic.rs:9`) panics in debug / wraps in release for unsigned `lo > hi`; NumPy wraps consistently (probes `uint8 [0,1]`→`[1]`, `int8 [-128,127]`→`[-1]`); CUDA uses native arithmetic; no unsigned test. Docs should state Rust semantics rather than imply NumPy wrap parity (see §6.2). Also not converted to `Err` in `diff_f`.
3. **Custom descending + `ExtSortCmp` NaN reversal** (`sort:417-424,538-545`; `device_cpu_serial/sorting.rs:80,100`): `|a,b| a.ext_total_cmp(b)` with `(axis, true, _)` puts NaN-bearing values first, unlike built-in sort and unlike `ExtSortCmp`'s own "regardless of sort direction" doc (`ext_sort_cmp.rs:24,28-30`). Now documented on both custom anchors and in Notes/registry; no direct test of `sort_custom` with `ExtSortCmp` exists (complex order is tested only via `searchsorted` and the custom by-norm example). If desired, add a `doc_draft`/core test for this combination (doc_draft-first).
4. **Complex decline error message says `sort_custom` even from `argsort`** (`sort:37-51`): an `argsort` caller is told to use `sort_custom`; `argsort_custom` is the correct one. Minor runtime wording; anchors name both.
5. **`argsort` 0-D vs NumPy:** RSTSR raises `AxisError`; NumPy 2.5.4 probe returns shape `(1,)` `[0]` (while `np.sort(0-D)` raises); pinned 2.5.2 source has no ndim-0 special case before dispatch, so expected same, but not built/run. Keep any doc claim conservative.
6. **`searchsorted` sorter validation accepts invalid permutations:** length/range only (`search:33-43`); duplicates/non-bijective entries are accepted but outside the precondition; NumPy also accepts in-range duplicates (probe sorter `[0,1,1]`), so not a NumPy difference, but docs correctly state both the validation and the permutation precondition.
7. **`searchsorted` CPU vs CUDA/HIP direct-call contracts:** CPU kernels keep unchecked direct-call behavior; CUDA/HIP validate on host (`opsearch:227-279`; `cuda/search_ops.rs`); wrapper validation is common. Docs delegate to `OpSearchSortedAPI`; direct trait callers only.
8. **`nonzero` ColMajor value divergence** is a real `col-major-transfer` for both NumPy and Array API (the latter explicitly mandates C-order; fetched page). Under RowMajor it matches both. Registry entry exists; docs now state NumPy difference but not Array API difference (§6.5).
9. **`half` feature/Cargo typo:** `rstsr-dtype-traits/Cargo.toml:11-13` uses `defaults = ["half"]` (typo), while `rstsr-core/Cargo.toml:15` enables `half` unconditionally. Docs now say "enabled for rstsr-core through the `half` feature of `rstsr-dtype-traits`" (accurate); do not revert to "default-enabled".
10. **`DeviceFaer` default alias:** `DeviceCpu = DeviceFaer` iff `faer_as_default` (default features on); `faer` alone only compiles `DeviceFaer`. Fix six doc instances (§6.1.2).
11. **`sort`/`argsort` free functions require `T: 'static`** (TypeId complex gate, `sort:21,167,222,364`); custom variants do not. No doc claim should imply arbitrary non-`'static` element types; no user-facing issue likely.
12. **`diff` static `Ix0` compile-time absence** via `DimSmallerOneAPI` (`dim.rs:113,134-138`); dynamic 0-D compiles and errors (`AxisError`). Nonzero static `Ix0` compiles and errors at runtime (`D: DimAPI`). Docs say 0-D raises; optionally note compile-time absence for diff.
13. **No GPU run possible here**; CUDA/HIP claims are source-derived from `crates-device/rstsr-cuda` and `rstsr-hip` symlinks (`sort_ops.rs`, `search_ops.rs`, `adv_index_ops.rs`). If CI GPU tests are added, run with `--test-threads=1` per local policy.

---

## 8. Recommended O-label and consolidation

| Family / anchors | Label | Rationale | Current status |
|---|---|---|---|
| `sort`, `argsort`, `sort_custom`, `argsort_custom` | **O1** (parameter-level) | One operation; `SortArgs` adds axis/direction/stability variation; no result-kind change; matches `ReduceArgs`-style conversion and the overload reference's O1 row. | Implemented: no `# Overload List`; `Overloads:` under `args` (`sort:70-78,249-257`); custom anchors point to `sort`/`argsort`; `SortArgs` literal bullet added. |
| `searchsorted` | **O1** (primary); O2 defensible only if the reviewer treats the sorter-permuted mode as a separate semantic mode | Single result kind; `side`/`sorter` are independent fields of `SearchSortedArgs`; tuple forms are convenience bundles. If converted to O2, use a compact `# Call forms` with two semantic bullets (plain vs sorter-permuted) and remove the `Overloads:` list; never both. | Implemented: no `# Overload List`; `Overloads:` under `args` (`search:81-87`); host sorter/semantics under the same `args` bullet; detail contract on `OpSearchSortedAPI`. |
| `diff` | **O1** | Only `axis` is overloaded (`AxisIndex` conversion); `n`, `prepend`, `append` are plain positional parameters; no result-kind change. | Implemented: no `# Overload List`; `Overloads:` under `axis` (`diff:153-156`). |
| `nonzero` | **O0** (audit-only) | One semantic form; only the input tensor; Rust generics accept owned/ref/view without a call-form difference. | Implemented: no overload section; (b) notice + per-mode examples. |

**Remaining work checklist (priority order)**

1. **Tracking (required for batch close):** update `coverage` rows 58, 59, 60, 62 to `P3-C3` with `overload=O1/O1/O1/O0`, removed-Overload-List, device-support and difference notes (see §6.1.1).
2. **Global wording fix:** replace "default `DeviceCpu` when the `faer` feature is on" by `faer_as_default` phrasing in six `# Device support` sections (`sort:87-88,266-267,452-453,577-578`, `search:103-104`, `nz:83-84`).
3. **Sorting:** fix Notes `stable` contradiction (`sort:127-129,323-324`); add `argsort` index-dtype note (and 0-D argsort only if verified on 2.5.2); clarify "`None` as args" wording; optionally add `SortArgs` literal twin.
4. **Diff:** restore exact (c) sentence and move the `n = 0` layout exception to `# Returns`; qualify "keeps its layout"; document unsigned overflow semantics; fix NumPy signature `_NoValue`; optionally clarify `x`/device wording.
5. **Searchsorted:** recast `# Notes` deviation paragraph as NumPy + Array API (scalar `x2`, host `sorter`, complex acceptance, same dtype); remove blank line at `search:78`; optional `TryInto` link.
6. **Nonzero:** recast `# Notes` deviation as NumPy + Array API (C-order requirement and tuple), switch hidden example asserts to string `format!` comparisons.
7. **Operators/registry (optional):** `opsearch:1` module header; `SearchSortedArgs` docs pointer; `SortArgs` ReduceArgs analogy; add registry entries for sort axis=None/index dtype/0-D and diff overflow; extend nonzero/searchsorted registry notes if lead requires.
8. **Verification (not done by scout):** run `doc_draft` twins (`cargo test -p rstsr-core --test entry_row_cpu --features "backtrace row_major" --no-default-features -- doc_sort`, etc.), `cargo test -p rstsr-core --doc`, and rustdoc link checks; GPU claims remain source-derived. `doc_draft` comments still say `# Overload List`; align for provenance.

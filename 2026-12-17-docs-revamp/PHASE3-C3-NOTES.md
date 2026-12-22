# Phase 3 C3 notes: reductions, sorting/searching/set/nonzero/diff, operators, elementwise maps

Writer: `phase3-c3-writer` (MiniMax-M4, authored prose). Branch `261217/docs-revamp`,
base HEAD `1f5c49fc`, existing checkout `/home/a/rstsr_pack/rstsr`. No commit, push,
rebase, fetch, or worktree; no runtime, signature, export, Cargo, CI, book, or facade
change.

## 1. Method and nested agents

Sub-batches (all inside group C3):

- **SB1 reductions** - `tensor/reduction.rs` and `tests/doc_draft/reduction/`.
- **SB2 sorting / searching / diff / nonzero** - `tensor/{sorting,searching,diff,nonzero}.rs`
  and `tests/doc_draft/sorting/`, `tests/doc_draft/manipulation/test_diff.rs`.
- **SB3 set operations** - `tensor/set.rs` and `tests/doc_draft/sorting/test_unique_*.rs`.
- **SB4 operators** - `tensor/operators/{op_clip,op_where,op_tri}.rs` and
  `tests/doc_draft/operators/`.
- **SB5 elementwise maps** - `tensor/map_elementwise.rs` and `tests/doc_draft/utility/test_map_doc.rs`.
- **SB6 coverage audit and tracking** - `tests/tracking/doc_coverage.csv`,
  `tests/tracking/numpy_differences.md`.
- **SB7 final mechanical cleanup** - `rstsr-linalg-traits/tests/doc_draft/**` clippy style,
  comment-only stale source in `rstsr-linalg-traits/src/blas_impl/` and two
  `rstsr-blas-traits` test comments.

Nested `deepseek-account/deepseek-flash` agents at reasoning effort `high` (writer-owned):

| Agent | Role | Report |
| --- | --- | --- |
| `c3-scout-a` | macro-generated reduction families, argument types, device impls | `PHASE3-C3-SCOUT-A.md` |
| `c3-scout-b` | hand-written reduction anchors, order classes, defects | `PHASE3-C3-SCOUT-B.md` |
| `c3-scout-c` | sorting, searchsorted, diff, nonzero | `PHASE3-C3-SCOUT-C.md` |
| `c3-scout-d` | set operations | `PHASE3-C3-SCOUT-D.md` |
| `c3-scout-e` | operators and map_elementwise | `PHASE3-C3-SCOUT-E.md` |
| `c3-scout-f` | final core coverage audit | `PHASE3-C3-SCOUT-F.md` |
| `c3-doccode-a` | `doc_map::test_doc_dtype`, `doc_mapb::test_doc_orders`, `doc_sort`/`doc_argsort` `test_doc_nan` | final message |
| `c3-doccode-b` | `doc_unique_{counts,inverse,all}::test_doc_orders` | final message |
| `c3-doccode-c` | `doc_clip::test_doc_orders`, `doc_tri::test_doc_unpack_orders` | final message |
| `c3-doccode-linalg` | 66 doc_draft clippy style errors in `rstsr-linalg-traits` | final message |
| `c3-doccode-comments` | comment-only stale source cleanup | final message |

The writer authored every docstring, module header, tracker row, and registry entry.
The doc-code workers produced tests, asserted outputs, and evidence only; the writer
added `doc_reduce_all::test_doc_orders` and `doc_allclose::test_doc_orders` itself.

## 2. Overload classification and consolidation applied

- `sort`, `argsort`, `sort_custom`, `argsort_custom`: **O1** - `Overloads:` under `args`;
  the four `# Overload List` sections and their syntax-only examples are gone.
- `searchsorted`: **O1** - `Overloads:` under `args`; `# Overload List` removed; the sorter
  example is kept because it teaches the permuted-sequence semantics.
- `diff`: **O1** - `Overloads:` under `axis`; `# Overload List` removed.
- `nonzero`: **O0**.
- `unique_values`, `unique_counts`, `unique_inverse`, `unique_all`, `isin`: **O0**; the
  non-canonical sections (`# Shapes, dtypes and backends`, `# Costs and synchronization`,
  `# Fields and layout`, `# Ordering and backends`, `# Value semantics`, `# Dtypes`,
  `# Layouts and aliasing`, `# Validation and device behavior`, `# Route, costs and streams`)
  were consolidated into prose plus `# Parameters` / `# Returns` / `# Device support`, with the
  direct-call route, validation order, and cost detail left to `OpUniqueAPI` / `OpIsinAPI`.
- `var_with_args`, `std_with_args`: **O2** - one `# Call forms`; `# Overload List` removed and
  its example reduced to the keepdims/correction behavior example.
- `cumulative_sum`, `cumulative_prod`: **O2** - one `# Call forms`; `# Overload List` removed.
- `allclose`: **O2** - one `# Call forms` (the previous Parameters `Overloads:` and
  `# Overload List` were both wrong about the accepted tolerance forms); `# Overload List` removed.
- `reduce_all`: **O0**; `reduce_axes` / `reduce_with_args`: **O2**-shaped but kept short, with
  the order notice and the empty-axes note added instead of a full promotion (see U3).
- `clip`, `r#where`: **O1** - parameter-level `Overloads:`; `# Overload List` removed.
- `pack_tri` / `unpack_tri` family: **O1** on `uplo` / `symm`, no overload section existed.
- `map` / `mapi` / `mapb`: **O0**; `mapv` / `mapvi` / `mapvb` and every `_f` / `_fnmut` form
  are minimal variants.

Order notices: `sort`/`argsort`/`sort_custom`/`argsort_custom`/`searchsorted`/`diff`/`isin` use
the exact policy (c) sentence, because their result layout is
`shape.new_contig(None, device.default_order())`; `nonzero`, the four `unique_*` anchors,
`allclose`, `reduce_all`, `reduce_axes`, `reduce_with_args`, `clip`, `r#where`, `pack_tri`,
`unpack_tri`, and `mapb` use the verbatim (b) div with a per-mode example; `var_with_args`,
`std_with_args`, `cumulative_sum`, `cumulative_prod`, `map`, and `mapi` use the exact (a)
one-liner, because their result layout follows the axis arrangement of the input and not the
device default order (scout A finding; the earlier (c) label was wrong). The reduction module
header no longer carries a module-level (b) div, and its blanket order claim is scoped to the
value-aggregation families.

## 3. Contract corrections (source-verified)

- Sorting: the `# Panics` wording no longer claims a device-level dtype failure (a missing
  `ExtSortCmp` impl is a compile error, and complex is declined by the wrapper with
  `UnImplemented`); the NumPy signature lines are the 2.5 ones; the complex escape hatch now
  names the closure `|a, b| a.ext_total_cmp(b)` and states that `descending = true` reverses it,
  so NaN-bearing values come first; `SortArgs` literal added to the forms; the dtype set is
  stated.
- Searchsorted: the advice to sort complex `x1` with `sort`/`argsort` (which decline complex)
  is replaced; `argsort` needs `.to_vec()` to become a sorter; the comparison order is owned by
  `ExtSortCmp`, not by `SearchSortedArgs`; the parameter types are tensor views; the accepted
  forms include `&String`, `Vec<T: Into<usize>>`, and a `SearchSortedArgs` value; the device
  dtype matrix and the `half` feature wording are corrected.
- Diff: the result-shape rule now accounts for `prepend`/`append`; `n = 0` keeps the input
  layout only when the layout covers the storage and still concatenates the sides; the sides
  must share the storage representation, dtype, and device; scalars and broadcasting are not
  accepted; the 2-D example without a doc_draft twin was removed; inline NumPy differences added.
- Nonzero: the coordinate sequence (not the memory arrangement) is the order-dependent part;
  the duplicated RowMajor example is gone; an all-zero or empty input returns one empty tensor
  per dimension; the inline NumPy difference and the `col-major-transfer` registry entry added.
- Set: `f16`/`bf16` return first-occurrence order on **every** CPU device except
  `DeviceCpuSerial` (`DeviceFaer` and the six CPU BLAS crates share the rayon-backed
  implementation), and custom `PartialEq` types do so on every CPU device; the "complex has no
  ascending order" wording became "`unique_*` does not sort complex"; the stale NumPy claims
  (inverse flattening, `return_index` referring to the sorted sequence) are corrected; `# Panics`
  added to the four `unique_*` anchors; type docs no longer present the returned alignment as an
  invariant; variant and method titles match their anchors; `isin` `x2` is typed with its own
  rank, the Array-API operand wording follows the spec, and the "measured hardware behavior"
  claim is replaced by a source-derived statement.
- Reductions: the false "elements visit `f` in row-major order" and "`f_init` called once per
  output cell" claims are replaced by the storage (K) order and the "may be called any number of
  times" contract; `f_sum` must be associative with `f_init()` as its identity; the closures must
  be `Send + Sync`; the erroneous "Common reductions expressed via this function" table was
  removed because several rows did not match the closure signatures; the custom reductions are
  documented as CPU-only; `allclose` gained the broadcast gotcha, the zero-size panic, the
  non-finite formula note, and the corrected tolerance forms; `allclose!`, `TensorSumBoolAPI`, and
  twelve previously undocumented `TensorAny` methods are documented.
- Operators: the false "NumPy's bound-less `clip(a)` raises `ValueError`" claim is removed from
  the docstring, the registry, and (as a comment) it is superseded in the docstring; `clip`
  gained the dtype limits and the per-mode example; `where` gained `# Device support`, the
  bool-scalar and two-scalar limits, and the promotion order; `pack_tri` / `unpack_tri` gained
  `# Notes of API accordance` (no counterpart) and `# Device support`, and the false "for a 1-D
  input both orders give the same matrix" claim is corrected.
- Map: `map`, `mapi`, and `mapb` are full anchors; the output layout of `map` follows the
  process-wide `TensorIterOrder::default()` copy rule; `mapb` is (b) with a per-mode example;
  the four previously undocumented methods are documented; the `_fnmut` forms are documented as
  compile-time absent on the parallel devices.

## 4. Registry changes (`tests/tracking/numpy_differences.md`)

Corrected in place:

- "Sort/argsort decline complex dtypes": the escape hatch is the closure form, with the
  descending-reversal caveat.
- "`np.sort` `kind=` stability knob absent": `SortArgs.stable` is accepted and ignored.
- "`diff` `prepend`/`append` must match shape": the Array-API now has `prepend`/`append`, and the
  `n = 0` and `axis=None` differences are recorded.
- "`clip` takes an `(lo, hi)` group": the bound-less case matches NumPy 2.1+ and the Array API.

Added:

- `nonzero` coordinate sequence follows the device default order (`col-major-transfer`).
- `searchsorted` takes a host `sorter` and one dtype.
- `allclose` refuses a zero-size input.
- `allclose` non-finite pairs follow the tolerance formula.
- `var`/`std` give NaN when `correction` reaches the element count.
- `cumulative_sum`/`cumulative_prod` reject a 0-D input.

## 5. Tracking

`rstsr-core/tests/tracking/doc_coverage.csv`: rows 57-64 moved to batch `P3-C3` with the
adaptive notes and the `overload=O?` labels; row 77 (module header) and rows 80/81 and 86-90
(module floors) now state the parent-only status. Nine new rows were added with source evidence:
`operators/sorting.rs`, `operators/searching.rs`, `tensor/reduction.rs#macro`,
`tensor/operators/op_clip.rs`, `tensor/operators/op_where.rs`, `tensor/operators/op_tri.rs`
(all `done`), and `lib.rs`, `tensorbase.rs#methods`, `tensor/creation.rs#api-traits` (`todo`,
minimal tier).

## 6. Open uncertainties (U-items)

- **U1** The macro-generated reduction families (`trait_reduction!` and friends) generate the
  `rt::` free functions and `TensorAny` methods, not only operator traits, so the §1.3 exemption
  is an interpretation; the module header is the contract and the decision is recorded here for
  the lead (scout A, item 3). (`trait_reduction!`, `trait_reduction_arg!`,
  `trait_reduction_dtype!`) still have no per-item docstrings; the module header is the contract.
  This follows the §1.3/§9 exemption and is recorded in the CSV row.
- **U2** The macro-generated operator free functions (`add`, `sin`, comparisons, ...) likewise
  carry module-level documentation only; the hand-written anchors are now full tier.
- **U3** `reduce_axes` and `reduce_with_args` were not promoted to full anchors; they carry the
  order notice, the empty-axes note, and the closure pointer, and the axes forms stay owned by
  `reduce_all` plus `ReduceArgs`. A promotion would duplicate the closure contract.
- **U4** `allclose` non-finite behavior is tagged `intentional` in the registry; whether a
  finiteness guard should be added is a runtime question.
- **U5** The custom-reduction per-mode example shows that the fold follows the storage order of
  the input; the device default order matters only through the layout of freshly created
  tensors. The notice therefore says so explicitly.
- **U6** `doc_mapb`'s `[1, 3]` case in the doc_draft test broadcasts the same axis under both
  orders; the visible docstring example uses the `[2, 3]` vs `[3]` pair, which is refused under
  one order and accepted under the other.
- **U7** Three minimal-tier gaps are tracked as `todo` rows rather than fixed in this group:
  the `DeviceCpu` alias, the `TensorBase` accessors, and the creation API traits.
- **U8** The module-floor gaps (9 re-export/prelude modules, 9 operator-trait modules, 4 storage
  submodules, 35 device/format submodules) are recorded in the CSV notes and in scout F; no
  header was added in this group because those modules are outside the C3 file scope.

## 7. Runtime findings (R-items, not changed by Phase 3)

- **R1** `sort_custom` / `argsort_custom` reverse the comparator when `descending = true`, so a
  comparator that orders NaN last puts NaN first; the anchors now state it.
- **R2** `diff` with `n = 0` validates the axis and concatenates the sides, unlike NumPy's
  identity early return; unsigned subtraction follows Rust arithmetic semantics.
- **R3** `nonzero`, `unique_*`, and `allclose` broadcast or visit by the device default order,
  which is the registered `col-major-transfer` behavior.
- **R4** `allclose` refuses zero-size inputs on every device and evaluates the raw formula for
  infinities.
- **R5** `f16`/`bf16` and custom `PartialEq` types take the naive first-occurrence path in the
  unique kernels on all CPU devices except `DeviceCpuSerial`.
- **R6** The CUDA/HIP claims in the touched pages are source-derived; no GPU run was performed.
- **R7** The custom-reduction closure fold is reassociated by the unrolled and rayon paths, so a
  non-associative closure is not portable across devices.

## 8. Final mechanical cleanup

- `rstsr-linalg-traits/tests/doc_draft/**`: 66 clippy errors -> 0 (style-only; no assertion,
  output, name, or gating change; no `#[allow]`). Test counts unchanged: 402 doc_draft + 70
  integration, 108 doctests.
- `rstsr-linalg-traits/src/blas_impl/{det,qr}.rs`: two device-facing `///` ownership statements
  corrected (they claimed an immutable input is destroyed); the `ldl`, `lu`, `lu_factor`,
  `schur`, `cho_factor`, `cholesky`, `eigh`, `eigvalsh`, `inv`, `pinv`, `matrix_power`, `lstsq`,
  `solve_general`, `solve_triangular`, `cho_solve`, `lu_solve`, and `solve_symmetric` comments
  were checked and left unchanged because they are accurate.
- `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/solve_symmetric.rs:87` and
  `cho_solve.rs:537-539`: two stale test comments corrected, comment lines only.

## 9. Validation

See the writer's final report for the exact counts of the final gate run (core `doc_draft`
filter, `cargo test -p rstsr-core --doc`, `cargo doc -p rstsr-core --no-deps`, the linalg
doc_draft/integration/doctest runs, `cargo clippy -p rstsr-linalg-traits --all-targets
--features faer -- -D warnings`, `cargo fmt --all -- --check`, and `git diff --check`).


## 10. Review-fix and completion pass (2026-12-19, base `7379bf99`)

The lead's policy clarification (`7379bf99`) states that the macro-generated exemption covers the
generated traits only; generated public free functions and associated methods need full anchors and
minimal variants. This pass implements that.

### 10.1 CI blockers

- `doc_clip::test_doc_orders` now asserts `contains("InvalidLayout")` instead of a `starts_with`
  prefix, so it passes under the default feature set as well as with `backtrace`.
- `tests/doc_draft/creation/test_asarray.rs:98` (a C1-era file) compared a device-free
  `rt::asarray` tensor with a device-bound one; it now compares two device-free tensors. Both
  default CI entry configurations compile and pass: `entry_row_cpu` and `entry_row_faer` with
  default features, plus the previous `backtrace row_major` / `backtrace` gates.

### 10.2 Generated public API (no module-only fallback)

- Reductions: `trait_reduction!`, `trait_reduction_arg!`, `trait_reduction_dtype!`, and
  `trait_reduction_dtype_varstd!` now take per-family documentation parameters. Every family has one
  full anchor (the whole-tensor free function, or the `*_with_dtype` function for the dtype
  families) with Parameters, Returns, Device support, a doc_draft-first example, API accordance, and
  Panics; the `_f`, `_all`, `_axes`, `_with_args` forms and every `TensorAny` method carry the
  minimal two-line shape. Covered families: `sum`, `min`, `max`, `prod`, `mean`, `var`, `std`,
  `l2_norm`, `argmin`, `argmax`, `nanargmin`, `nanargmax`, `all`, `any`, `count_nonzero`,
  `unraveled_argmin`, `unraveled_argmax`, and the five `*_with_dtype` families.
- Operators: delegated to two nested doc-code workers (`c3-doccode-ops-bin` for
  `op_binary_arithmetic.rs` and `op_binary_assign.rs`, `c3-doccode-ops-unary` for
  `op_binary_common.rs`, `op_unary_arithmetic.rs`, and `op_unary_common.rs`); the writer reviews
  their diffs and owns the final tracker state.

### 10.3 Floors

- 57 missing public module `//!` headers added (9 re-export/prelude modules, 9 operator-trait
  modules, 4 storage submodules, 35 device/format submodules).
- `DeviceCpu` (both cfg arms), 26 `TensorBase`/`TensorAny` accessors and the
  `TensorCow`/`TensorReference` predicates, and the 14 creation API traits now carry minimal docs.
- The three `todo` rows are now `done`; no `todo` or `partial` public row remains in the core CSV.
  The directory rollup rows now record the exact child counts.

### 10.4 Other review fixes

- `diff`: the verbatim (c) sentence restored; the `n = 0` layout qualifier moved into `# Returns`
  with the storage-covering condition.
- Device support: the CPU BLAS device crates added to sorting, searching, nonzero, clip, and
  where; the false "only devices" statement removed from the three map anchors; the stale
  `DeviceFaer`/`DeviceOpenBLAS` half/bf16 pair corrected in `set.rs`, `operators/set.rs`, and the
  registry; `# Device support` added to `var_with_args` and `std_with_args`.
- Twin gaps closed: `doc_std_with_args` now asserts the `keepdims` output and
  `doc_reduce_all::test_doc_orders` asserts the RowMajor fold; the var/std call forms list the
  unsigned list variants; `allclose` states that the tuple forms are `f64`-only; the `std` formula
  is written unambiguously.
- Readability minors: `unique_values` de-duplicated (order paragraph, half/bf16 fallback, input
  contract placement); `unique_counts` NumPy link; tri titles no longer say "trailing"; map anchors
  list their by-value variants; `TensorSumBoolAPI` retitled and its eight methods documented;
  `operators/searching.rs` header and `SearchSortedArgs` prose fixed; the local overload
  inventories on `std_with_args`, `sort_custom`, and `argsort_custom` plus the bare `AxesIndex`
  form on `var_with_args`.
- `reduce_axes` / `reduce_with_args` are now explicit minimal variants of `reduce_all`, which owns
  the closure contract and the order (b) notice.
- Per-mode examples restored on `unique_counts`, `unique_inverse`, and `unique_all`, and added to
  `pack_tri_with_output` and `unpack_tri_with_output`, all doc_draft-first with new twins.

### 10.5 Runtime findings from this pass

- Arg-reduction ties resolve identically on `DeviceCpuSerial` and `DeviceFaer` (checked on a tie
  tensor); the first-occurrence claim in the anchors holds on both.
- `rt::any` over `[[true, false], [false, false]]` is `true`; the earlier writer expectation was
  wrong and the twin and docstring now assert the real value.


### 10.6 Final gate results of this pass

- Core `doc_draft`: 274 passed, 0 failed on `entry_row_cpu` and on `entry_row_faer`, both with
  default features and with the previous `backtrace row_major` / `backtrace` gates.
- Core doctests: 491 passed, 0 failed, 2 ignored.
- Core rustdoc with `RUSTDOCFLAGS="-D warnings"`: clean.
- `RUSTFLAGS="-W missing_docs"` scoped audit: zero remaining missing documentation in the C3
  files (`tensor/{reduction,sorting,searching,set,nonzero,diff,map_elementwise}.rs` and
  `tensor/operators/*`); the remaining workspace warnings are in `rstsr-common`,
  `rstsr-native-impl`, `rstsr-dtype-traits`, storage internals, and device trait modules, which are
  outside this group.
- Linalg: doc_draft 402 passed, integration 70 passed, doctests 108 passed,
  `cargo clippy -p rstsr-linalg-traits --all-targets --features faer -- -D warnings` clean.
- `cargo fmt --all -- --check` and `git diff --check` clean.

### 10.7 Remaining surfaces and follow-ups

- The worker-reported candidate registry entries for operator divergences (CUDA/HIP mixed-dtype
  comparison conversions, `conj`/`inv`/`reciprocal` integer widening, `log_add_exp` stability,
  `is_finite`/`is_inf`/`is_nan` integer rejection, `ext_div` integer result, `floor_divide`
  zero-divisor panic, strong scalar promotion, `ext_*` boundary rules, CUDA/HIP dtype exclusions)
  were not added in this pass: they need a source-confirmed registry pass of their own and are
  logged here for the lead.
- The binary-common anchors carry the order div, the link, and the alignment sentence, with the
  per-mode examples covered centrally by `doc_binary_orders`; per-anchor paired examples for all 24
  anchors are not duplicated.
- GPU statements in the operator pages are source-derived; no GPU run was possible.


## 11. Final comprehensive correction pass (2026-12-19, base `7379bf99`)

Driven by `PHASE3-C3-FINAL-SEMANTIC-REVIEW.md` (MA1-MA3, ME1-ME5, L1-L8) and
`PHASE3-C3-FINAL-READABILITY-REVIEW.md` (M1-M4, N1-N7). Documentation, tracker, and doc_draft only;
no runtime, signature, export, Cargo, or CI change; no commit.

### 11.1 Majors

- **MA1 `count_nonzero` boolean claim removed.** Verified by compilation: `rt::count_nonzero(&b)`
  fails with `the trait bound bool: num_traits::identities::Zero is not satisfied`, and
  `rt::sum(&b)` fails on `Zero + Add`. The anchor now says boolean tensors are not accepted and
  points to the method form `TensorSumBoolAPI::sum`, which was verified at runtime
  (`[true, false, true].sum() == 2`, `usize`). The `sum` anchor carries the same sentence and the
  NumPy difference is in the accordance note plus registry entry 9.
- **MA2 per-mode examples on all 24 binary-common anchors.** `func_binary!` now takes a
  per-family order block (`order_fixture!` / `order_example!` helpers) and emits a
  `## Difference between [RowMajor] and [ColMajor]` subsection on every anchor. 24 new
  `doc_common_orders_*` twins were written first and run on both `entry_row_cpu` and
  `entry_row_faer`; every displayed line in the docstrings is one of their asserted strings.
- **MA3 arg-family CUDA/HIP gate.** The six arg anchors (`argmin`, `argmax`, `nanargmin`,
  `nanargmax`, `unraveled_argmin`, `unraveled_argmax`) now carry a Device support sentence derived
  from `crates-device/rstsr-cuda/src/kernels/reduce_arg.rs:367-381` and `arg_ops.rs:20-27`: a
  multi-axis contraction must be one contiguous C-order block in caller order or the call raises
  `UnImplemented` (call `to_contig` first), a single reduced axis is accepted for any stride, and a
  freshly allocated tensor under a `ColMajor` default is F-contiguous so the whole-tensor forms
  raise there. The CPU claims (row-major flat index, first-occurrence ties) were verified on both
  CPU devices. The anchors stay class (a) for the logical contract; no GPU run was possible.

### 11.2 Mediums

- **ME1 unary layout wording.** All 39 occurrences (36 `op_unary_common.rs`, 3
  `op_unary_arithmetic.rs`) now say the result is a fresh dense tensor in the greedy `K` copy
  layout of the input (`TensorIterOrder::K`), matching the hard-coded
  `layout_for_array_copy(lb, TensorIterOrder::K)`. The `process-wide TensorIterOrder::default`
  phrase is gone from both files.
- **ME2 one-pass variance.** `var`, `std`, `var_with_args`, `std_with_args`, `var_with_dtype`, and
  `std_with_dtype` now state the one-pass `E[x^2] - E[x]^2` fold and that it can lose precision or
  give a negative variance (NaN for `std`) when the mean is large relative to the spread, at any
  accumulator width. The false macro comment "(one-pass formula, same as NumPy)" is corrected.
  Registry entry 12 records the divergence, tagged `intentional` with the runtime question open.
- **ME3 registry.** 12 source-confirmed entries were appended to
  `tests/tracking/numpy_differences.md` (div integer dtype, floor_divide CPU panics, log_add_exp
  overflow, ext_div integer result, shl/shr vs ext boundary rule, neg unsigned rejection, not vs
  logical_not/invert, is_finite/is_inf/is_nan integer rejection, count_nonzero bool rejection,
  argmin/argmax NaN policy, conj/inv/reciprocal integer widening, one-pass var/std). The worker
  corrected two task premises against NumPy 2.5.2 source: NumPy `floor_divide` returns the type
  minimum (not `0`) for `MIN / -1`, and NumPy `negative` raises `TypeError` for booleans.
- **ME4 ext admonition.** All nine binary `ext_` anchors and `ext_neg` now open with the verbatim
  Type Promotion Extension div immediately after the title; the base/ext cross-links live under
  `## Variants of this function` on both sides (`op_binary_common.rs` by the worker,
  `op_binary_arithmetic.rs` and `ext_neg` by the writer). For `ext_neg` one clarifying sentence
  follows the div, because that family's parity is dtype acceptance rather than a promotion table.
- **ME5 unraveled anchors self-contained.** Both unraveled anchors now state the `_axes` contract
  locally: `Vec<Tensor<usize, B, IxD>>`, one tensor per contracted axis in the caller order of
  `axes`, each carrying the output layout of the matching `arg*_axes` call (including `keepdims`),
  and an explicit empty `axes` list returning an empty vector.

### 11.3 Lows and readability minors

- L1 / N4: the See-also template takes an `$args_ty` parameter, so `var`/`std` link
  [`VarArgs`] and the other families link [`ReduceArgs`].
- L2: `min` accordance now reads "As in NumPy, an empty input raises".
- L3: `l2_norm` cites Array-API `linalg.vector_norm(x, /, *, axis=None, keepdims=False, ord=2)`
  and `rstsr_linalg_traits::vector_norm`, and states the floating-point/complex bound.
- L4 / L5 / L6: public residue documented (`MIN_PRINT`, `MAX_PRINT`, the four formatting trait
  methods, `print_vec_with_layout_debug`, `DiagonalArgs` fields, `from_nested_array`), facade
  prelude and its five inline modules got `//!` headers, and the linalg residue (three prelude
  inline modules, `LinalgAPI` members, `SolvePlan`/`LstsqPlan` fields) is documented.
- L8: eight new CSV rows for `operators/{adv_indexing,assignment,combined_trait,ext_linalg,
  linalg,matmul,reduction,set}.rs`.
- M1: the set per-mode blocks were relocated to their own anchors. `unique_counts` demonstrates
  counts, `unique_inverse` demonstrates `inverse_indices`, and `unique_all` demonstrates the
  order-dependent `indices` (`[ 0 1 2]` under `RowMajor`, `[ 0 2 1]` under `ColMajor`). The earlier
  misplacement (counts block on `unique_inverse`, inverse block on `unique_all`, all block on
  `isin`) is gone.
- M4: the five `*_with_dtype` anchors carry a local `# Call forms` inventory emitted by the macro
  (`ReduceArgs` forms for sum/prod/mean, `VarArgs` forms plus "a `VarArgs` literal: the only way to
  set `correction`" for var/std).
- N1: `pack_tri_with_output` and `unpack_tri_with_output` now carry `# Device support` and
  `# Notes of API accordance`.
- N3: every generated minimal doc now starts with the anchor title and adds its role sentence
  ("Sums all elements of a tensor. Axes form. See also `sum`."), and `reduce_axes` /
  `reduce_with_args` are true two-line minimal variants with the empty-axes rule on `reduce_all`.
- N5: the duplicated module example gallery (sum / argmax / with-args) was removed; the layout
  example stays.
- N6: the unverified `atan2` ULP claim is deleted.
- N7: the binary-common pages no longer repeat the dtype inventory in three sections.
- Registry follow-ups taken: the arg anchors now repeat the kernel's "not a stable contract"
  caveat for the plain-NaN policy, and the `floor_divide` accordance note states NumPy's
  `MIN / -1` result.

### 11.4 Rejected finding (with evidence)

Kimi N2 asked to add `dtype=None` to the Array-API `mean` signature and to delete the "rstsr
extension" sentence. The pinned Array-API stubs were checked directly:
`~/Git-Others/array-api/src/array_api_stubs/_2021_12`, `_2022_12`, `_2023_12`, `_2024_12`,
`_2025_12`, and `_draft` all declare `mean(x, /, *, axis=None, keepdims=False)` with no `dtype`
parameter. The existing sentence is therefore correct and was kept, with NumPy's `dtype=` noted as
the counterpart. No other finding was rejected.

### 11.5 Gate results of this pass

- Core `doc_draft`: 298 passed, 0 failed on `entry_row_cpu` and `entry_row_faer`, both with
  default features and with the explicit `backtrace row_major` / `backtrace` gates.
- Core doctests: 512 passed, 0 failed, 2 ignored.
- Core, facade, and linalg rustdoc with `RUSTDOCFLAGS="-D warnings"`: clean.
- `RUSTFLAGS="-W missing_docs"` scoped audit: zero remaining missing documentation in the C3
  files, `format/`, and `tensor/indexing.rs`; 604 warnings remain workspace-wide in
  `rstsr-common`, `rstsr-native-impl`, `rstsr-dtype-traits`, storage internals, device trait
  modules, and backing creation/broadcast/conversion trait members, all outside this group.
- Linalg: doc_draft 402, integration 70, doctests 108 passed; clippy
  `-p rstsr-linalg-traits --all-targets --features faer -- -D warnings` clean.
- `cargo fmt --all -- --check` and `git diff --check` clean; no em or en dash in any added line.
- `doc_coverage.csv`: 96 rows, 93 `done` and 3 `na`, no `todo`, `partial`, or `postfix` row.

### 11.6 Remaining out-of-scope items

- L7 (module-header examples without an input-identical twin) was left as is: the displayed lines
  are asserted by the doctests, and policy section 5.1 binds docstring examples.
- The registry entries are all tagged `intentional` because no filed issue covers them; the natural
  `bug` triage candidates are entries 2, 4, 8, 9, and 12, which is a maintainer decision.
- GPU statements remain source-derived; no GPU run was possible.


## 12. Last bounded delta before commit (2026-12-19, addendum R1-R6)

### 12.1 R5.1 one-pass caveat on the two `correction` forms

`var_with_args` and `std_with_args` now carry the same sentence as `var` / `std` /
`var_with_dtype` / `std_with_dtype`: the device folds the sum and the sum of squares in one pass
and evaluates `E[x^2] - E[x]^2`, and unlike NumPy's two-pass algorithm this can lose precision, or
give a negative variance (and therefore NaN for `std`), when the mean is large relative to the
spread. ME2 is now closed on all eight anchors.

### 12.2 R5.2 CUDA/HIP `ColMajor` wording

The device sentence on the six arg anchors now reads "a freshly allocated tensor of rank 2 or more
with at least two non-unit extents is F-contiguous only, so the whole-tensor forms raise there
unless the operand is made C-contiguous; a tensor with fewer than two non-unit extents is both C-
and F-contiguous and is accepted."

### 12.3 R5.3 num-traits `std` / `libm` feature split (pre-existing, outside Phase 3)

**Prominent record.** The workspace pins `num = { default-features = false, features = ["alloc",
"libm"] }` (`Cargo.toml:99`) and the crates' `std` features do not enable `num-traits/std`. Two
configurations therefore exist:

- a downstream build of the facade with default features resolves `num-traits` with `libm` only
  (verified here: `cargo tree -e features -i num-traits` in a fresh probe crate lists
  `num-traits feature "libm"` and `num-traits feature "i128"`, no `std`), so `num::Float` methods
  use the pure-Rust `libm 0.2.16`;
- the workspace's own tests resolve `num-traits/std`, because the dev-dependency `criterion`
  enables `num-traits/default`, so CI exercises the platform libm.

Measured differences (all confirmed in this pass with a two-crate probe comparing `f64::exp` /
`f64::atan2` against `num::Float::exp` / `num::Float::atan2` under `libm` and against
`libm::exp` / `libm::atan2`):

- `exp(1.0)`: platform `2.718281828459045`, libm `2.7182818284590455`.
- `atan2(1.0, 10.0)`: platform `0.09966865249116202`, libm `0.09966865249116204`.
- `atan2(2.0, 10.0)`: platform `0.19739555984988075`, libm `0.19739555984988078`.
- `atan2(4.0, 20.0)`: platform `0.19739555984988075`, libm `0.19739555984988078`.
- `log(3.0)`: platform `1.0986122886681098`, libm `1.0986122886681096` (not displayed anywhere in
  the C3 docstrings).

This is a build-feature decision outside Phase 3 (whether the `std` features should pull
`num-traits/std`, or whether a test configuration without `criterion` should exist). No Cargo,
runtime, or build change was made.

**Doc-side mitigation, verified.** Three displayed examples were moved to inputs whose printed
output is identical under both configurations, doc_draft-first (twin updated and run before the
docstring):

- `exp` anchor example: `[0.0, 1.0]` -> `[0.0, 2.0]`, now `[ 1 7.38905609893065]`.
- `op_unary_common` module-header example: `rt::linspace((0.0, 1.0, 3, ..))` ->
  `rt::linspace((0.0, 4.0, 3, ..))`, now `[ 1 7.38905609893065 54.598150033144236]`.
- `atan2` per-mode example: new `order_fixture!` arm `float_atan2` with `b = [1.0, 2.0]`, now
  `[[ 0 0.7853981633974483 1.1071487177940904]` / `[ 0.982793723247329 1.1071487177940904
  1.1902899496825317]]`.

**Verification procedure and result.** A probe crate outside the workspace (`/tmp/c3docprobe`,
path dependency on the facade, `num` with the same `default-features = false` spec, confirmed
`num-traits` `libm`-only) ran every machine-runnable docstring block of the five operator files
(123 literal blocks) plus the 24 macro-generated order examples (24 checks) regenerated from the
`func_binary!` triples: **0 assertion mismatches, "ALL BLOCKS OK"**. The same blocks pass in the
workspace `std` configuration through the doctests. The other C3 files were scanned for
transcendental calls in their examples (`rt::exp`, `rt::log`, `rt::atan2`, `rt::pow`, `.exp()`,
`.ln()`, `.powf(`, ...) and contain none, so no further displayed output in C3 depends on this
split.

### 12.4 Gates of this delta

- Core `doc_draft`: 298 passed, 0 failed on all four configurations.
- Core doctests: 512 passed, 0 failed, 2 ignored.
- Core rustdoc with `RUSTDOCFLAGS="-D warnings"`: clean.
- `cargo fmt --all -- --check` and `git diff --check`: clean; no em or en dash added.

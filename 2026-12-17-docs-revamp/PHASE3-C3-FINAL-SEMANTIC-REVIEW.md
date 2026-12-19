# Phase 3 C3 FINAL independent semantic review (expanded C3)

Reviewer: `phase3-c3-final-glm` (GLM-5.4, independent semantic review). Read-only on
`/home/a/rstsr_pack/rstsr` at HEAD `7379bf99` plus the 113 uncommitted files on
`261217/docs-revamp` (+11592/-1387). No edit, commit, fetch, GPU run, or nested
writer; the only file written is this report. The tree was re-checked after all
gates: still 113 modified files, same HEAD.

Policy read in full: skill `api-doc-conventions` (SKILL.md 1-604, including the
`7379bf99` clarification: generated public functions and methods are not exempt),
`references/overload-patterns.md`, `rstsr-agents/CONTEXT.md`,
`PHASE3-API-REVAMP.md`, `PHASE3-DECISIONS.md`, `PHASE3-C3-SCOUT-BRIEF.md`,
`PHASE3-C3-NOTES.md` (all of section 10), the prior
`PHASE3-C3-SEMANTIC-REVIEW.md` and `PHASE3-C3-READABILITY-REVIEW.md`.
References: pinned NumPy 2.5.2 (`numpy/_core/_methods.py`, `fromnumeric.py`),
Array API 2024.12 stubs (`array-api/src/array_api_stubs/_2024_12/linalg.py`),
rstsr source, `rstsr-native-impl`, `rstsr-dtype-traits`, and the CUDA/HIP
device crates (HIP source files are symlinks to the CUDA ones).

## 1. Verdict

| Severity | Count | Blocking? |
| --- | --- | --- |
| Critical | 0 | - |
| Major | 3 | yes |
| Medium | 5 | ME1, ME4, ME5 fix in the same commit; ME2, ME3 need a lead decision |
| Low | 8 | optional / follow-up |

**Not ready to commit as the final C3 ("all core full-tier done") commit.**
Three Major items remain, all documentation-only and bounded (estimated well
under one hour of doc work, no code change):

- MA1: one generated anchor documents a call that does not compile
  (`count_nonzero` on a boolean tensor), compile-verified.
- MA2: the 24 `op_binary_common` anchors are class (b) but show no per-mode
  example; the "central `doc_binary_orders`" twin is invisible on docs.rs and
  covers 2 of the 24 families.
- MA3: the six arg-family anchors claim order independence and plain CUDA/HIP
  availability, while CUDA/HIP refuse non-C-order contractions at run time
  (source-derived).

The rest of the delta is in good shape: every gate is green under four feature
sets, the delta is proven runtime-free, all 83 operator anchors and all 22
generated reduction anchors carry the full-tier section set, every displayed
tensor output (206 of 206) is present verbatim in a `doc_draft` twin, and the
operator families are differentiated per family (not by name substitution):
`rem`, `shl`/`shr`, `floor_divide`, `pow`, `log_add_exp`, `conj`, `real`/`imag`,
`ext_neg` and the comparison groups each carry source-accurate, family-specific
contracts that I verified against the kernels.

The whole-Phase3 "comprehensive coverage complete" claim should additionally wait
for ME3 (registry pass for the operator divergences the writer deferred in
notes section 10.7), because policy section 8 makes the registry the source of
truth for every difference that a docstring states inline.

## 2. Gates run by this review

| Gate | Command | Result |
| --- | --- | --- |
| Format / whitespace | `cargo fmt --all -- --check`; `git diff --check` | clean |
| Core doctests | `cargo test -p rstsr-core --doc` | 491 passed, 0 failed, 2 ignored |
| Core doc_draft, serial entry, default features | `cargo test -p rstsr-core --test entry_row_cpu -- doc_draft` | 274 passed, 0 failed |
| Core doc_draft, faer entry, default features (CI set) | `cargo test -p rstsr-core --test entry_row_faer -- doc_draft` | 274 passed, 0 failed |
| Core doc_draft, serial entry, explicit set | `--no-default-features --features "backtrace row_major" --test entry_row_cpu -- doc_draft` | 274 passed, 0 failed |
| Core doc_draft, faer entry, explicit set | `--features backtrace --test entry_row_faer -- doc_draft` | 274 passed, 0 failed |
| Core rustdoc | `RUSTDOCFLAGS="-D warnings" cargo doc -p rstsr-core --no-deps` | clean |
| Linalg clippy | `RSTSR_DEV=1 cargo clippy -p rstsr-linalg-traits --all-targets --features faer -- -D warnings` | clean |
| Linalg doc_draft | `RSTSR_DEV=1 cargo test -p rstsr-linalg-traits --features faer --test doc_draft -- --test-threads=1` | 402 passed, 0 failed |
| Linalg doctests | `RSTSR_DEV=1 cargo test -p rstsr-linalg-traits --features faer --doc -- --test-threads=1` | 108 passed, 0 failed |

The prior M1 (`doc_clip::test_doc_orders` failing under the default feature
set) and the prior environment note (`test_asarray.rs` not compiling under
default features) are both fixed: the four doc_draft runs above are green,
including the CI feature set.

### 2.1 Runtime-free proof (stronger than the prior comment-strip check)

For every changed `.rs` file under `src/`, HEAD and the working tree were
tokenized (comments dropped, every string and raw string blanked, balanced
`#[doc = ...]` attributes removed, whitespace collapsed) and compared:

- 73 files are identical after a simple whole-line comment strip; the remaining
  non-test source files differ only by the token-level insertions listed here.
- `tensor/reduction.rs`: only new macro documentation parameters
  (`; $title, $summary, $returns, $example, $accord, $panics`), a `$fn: ident`
  threaded into `trait_reduction_with_args[_methods]!` and
  `trait_reduction_arg_with_args[_methods]!` (used only inside `#[doc]`), and
  `; "", ...` doc columns at the invocations.
- The five operator macro files: only new doc parameters (`docstr`, `anchor`,
  `f_doc`, `anchor_doc`, `method_doc`, `method_f_doc`, `$f_summary`, `$doc`),
  `[""]`/`[r#"..."#]` columns in the `#[duplicate_item]` lists, and one
  `#[rustfmt::skip]`. No code token was deleted or replaced.
- `tensorbase.rs`, `tensor/creation.rs`, `lib.rs`, `prelude.rs`, storage,
  device, `format/`, `operators/` and `operators/ops/` files: comment-only.

No runtime, signature, export, Cargo, CI, book, or facade change exists in the
delta.

### 2.2 Linalg "clippy-only" claim

For the 22 `rstsr-linalg-traits/tests/doc_draft/*.rs` files, the two
`rstsr-blas-traits` test files and `blas_impl/{det,qr}.rs`: the multiset of
string literals (every asserted output and message) is unchanged; identifier
deltas are clippy refactors (`for k in 0..n` to `enumerate`, type aliases such
as `OpenF64IxD`/`FaerC`/`SLogDetCase`, `2.0 * f64::EPSILON` hoisted to a
`let`). Two changes deserve a note and are semantically neutral:
`Homogeneous::default() == h` to `Homogeneous == h` is equivalent because
`Homogeneous` is a unit struct with derived `Default`
(`traits_def.rs:396-397`); `0.6931471805599453` to `std::f64::consts::LN_2` is
the same `f64`. The corrected test comment about device mismatch is accurate:
`DeviceBLAS::same_device` compares thread count and default order
(`rstsr-blas-traits/device_impl/device.rs:40-44`).

### 2.3 doc_draft-first output

All 206 displayed tensor outputs in the operator, reduction, set, sorting,
searching, nonzero, diff and map docstrings (multi-line joined,
whitespace-insensitive) occur verbatim in the `doc_draft` tree. The only
non-match is a macro list line, not an output.

### 2.4 Out-of-tree runtime probe

A throwaway crate in `/tmp` depending on the facade by path was run against the
current tree (DeviceFaer, default features) to obtain the runtime evidence
quoted below. Nothing was written into the repository.

## 3. Major findings

### MA1. `count_nonzero` promises boolean input that does not compile

- Claim: `rstsr-core/src/tensor/reduction.rs:866`, summary "An element counts
  when it compares unequal to zero, so NaN counts as nonzero and booleans count
  their `true` entries."
- Source: the trait is implemented only for `T: num::Zero` on every device:
  `device_cpu_serial/reduction.rs:505`, `feature_rayon/auto_impl/reduction.rs:562`,
  `crates-device/rstsr-cuda/src/reduce_ops.rs:585` (`CudaEqCmp + num::Zero`;
  HIP is the same file). `bool` does not implement `num::Zero`.
- Evidence: `rt::count_nonzero(&bool_tensor)` fails type-check with E0277
  "the trait bound `bool: num_traits::identities::Zero` is not satisfied ...
  required for `DeviceFaer` to implement `OpCountNonZeroAPI<bool, ...>`".
  The boolean count is served only by the method form
  [`TensorSumBoolAPI::sum`] (`reduction.rs:2531-2613`); probe:
  `[true, false, true].sum() == 2`. Neither `count_nonzero` nor `sum`
  (`reduction.rs:837`) mentions this method specialization, and the `sum`
  anchor says the result "keeps the input dtype (`B::TOut = T`)", which is
  `usize` for the bool method.
- NumPy difference not registered: `np.count_nonzero([True, False])` is `1`.
- Fix (doc-only): at `reduction.rs:866` replace the boolean clause with
  "Boolean tensors are not accepted by this function (`bool` has no zero);
  a boolean tensor counts its `true` elements through the method form
  [`TensorSumBoolAPI::sum`] (`a.sum()`, `usize` result)", and add the NumPy
  difference to the accordance note; at `reduction.rs:837` add one sentence to
  `sum`: "For a boolean tensor the method `a.sum()` ([`TensorSumBoolAPI::sum`])
  counts `true` elements into `usize`; the free function is unavailable for
  `bool`."

### MA2. The 24 binary-common anchors have no visible per-mode example

- Policy: section 4(b) requires, on every order-dependent full-tier anchor,
  the warning div **plus at least one example per affected mode** in
  `# Examples`/`# Elaborated examples` plus the `order_semantics` link.
- State: `tensor/operators/op_binary_common.rs` carries the div, the link and
  the alignment sentence on all 24 anchors and zero
  `## Difference between [RowMajor] and [ColMajor]` subsections (anchors at
  lines 364, 444, 524, 604, 684, 764, 845, 925, 1005, 1086, 1167, 1248, 1329,
  1410, 1491, 1571, 1652, 1733, 1814, 1895, 1976, 2057, 2138, 2219). Every
  visible example in the file is RowMajor.
- The central approach does not satisfy the policy: `doc_binary_orders`
  (`tests/doc_draft/operators/test_operators.rs:1064-1090`) is a test, so it is
  invisible on docs.rs, and it exercises only `ext_add` and `maximum`. The other
  20 families have per-family `test_doc_orders` twins with string-asserted
  ColMajor outputs (20 modules), so the material exists and only the docstring
  block is missing. The 10 arithmetic and 10 assign anchors already carry the
  block (`op_binary_arithmetic.rs:236` ff., `op_binary_assign.rs:186` ff.), so
  the file is inconsistent with its siblings.
- Fix (doc-only, doc_draft-first): add to each of the 24 anchors the same
  compact block the arithmetic anchors use (RowMajor refusal via `_f`, then
  ColMajor acceptance with the twin's pasted output), under
  `## Difference between [RowMajor] and [ColMajor]`. The comparison and
  `ext_*` families need family-appropriate outputs (`[ false ...]` for the
  comparisons), taken from their twins.

### MA3. Arg families: CUDA/HIP reject non-C-order contractions, undocumented

Source-derived (no GPU run was possible, as agreed):

- `crates-device/rstsr-cuda/src/kernels/reduce_arg.rs:367-381`: when more than
  one element is contracted and the contracted axes are not one C-order
  contiguous block (`contracted_is_logical`, `:328-338`), the launcher raises
  `UnImplemented` with "the contracted axes are not contiguous in C-order ...
  call `to_contig` on the operand first". `arg_ops.rs:20-27` adds that a
  multi-axis caller order different from C-order is refused, not reordered.
  HIP shares the file by symlink. `_all` goes through the same launcher
  (`arg_ops.rs:111-131`), so on a ColMajor-default CUDA/HIP device a freshly
  allocated F-contiguous tensor makes `rt::argmin(&a)` / `rt::argmax(&a)` /
  `nanarg*` / `unraveled_arg*` raise; under RowMajor the same happens for
  transposed or sliced operands that CPU devices accept.
- The six anchors (`reduction.rs:853, 855, 857, 859, 2505, 2519`) state the
  (a) sentence "behaves identically under [`RowMajor`] and [`ColMajor`] device
  default orders" and the uniform Device support "Implemented by ...
  and by the CUDA and HIP device crates" with no exception. On CPU devices the
  claims hold and were verified: the device passes `RowMajor` to the kernel
  (`device_cpu_serial/reduction.rs:362-436`, `auto_impl/reduction.rs:396-481`),
  and the probe confirmed row-major ties on an F-contiguous tensor under a
  ColMajor device (`argmin == 0/2`, `argmax == 1/0`, `unraveled_argmin == [0, 0]`).
- Policy section 3.1 requires listing device-specific conditions that change
  caller behavior; the module header records the gate only inside the
  unraveled paragraph (`reduction.rs:52-60`), and `7379bf99` says module
  headers do not replace item documentation.
- Fix (doc-only, source-derived wording): add one Device support sentence to
  the four raveled and two unraveled anchors: "On CUDA and HIP the contracted
  axes must form one contiguous C-order block in caller order; otherwise the
  call raises `UnImplemented` (call `to_contig` on the operand first). A
  single reduced axis is accepted for any stride." Keep the (a) sentence for
  the logical contract but scope the device sentence right after it.

## 4. Medium findings

### ME1. Unary anchors misstate what controls the output layout (runtime-verified)

- Claim (39 occurrences): "A borrowed or view input produces a fresh dense
  tensor in the copy layout of the process-wide [`TensorIterOrder::default`]
  order (initially `K`)" - `op_unary_arithmetic.rs:96, 159, 232` and
  `op_unary_common.rs:126, 190, 254, ... 2379` (36 lines).
- Source: the unary code hard-codes the variant `K`, not the process default:
  `op_unary_arithmetic.rs:396, 466`, `op_unary_common.rs:2491`
  (`layout_for_array_copy(lb, TensorIterOrder::K)`). Binary and map code do
  use `TensorIterOrder::default()` (`op_binary_arithmetic.rs:1592`,
  `op_binary_common.rs:191`, `map_elementwise.rs:36`), so the phrase was
  copied from a true binary statement.
- Evidence: after `TensorIterOrder::change_default(TensorIterOrder::C)` with an
  F-contiguous `[3, 2]` input, `neg`/`sin`/`abs` still return `Ff` layouts,
  while `add`/`maximum`/`map` return `Cc`.
- Fix (doc-only): replace the phrase in the 39 unary lines with "in the greedy
  `K` copy layout of the input ([`TensorIterOrder::K`]: strides ordered like
  the input)". Binary and map anchors are correct as written.

### ME2. One-pass variance is presented as NumPy-equivalent (runtime-verified)

- Kernel: `var`/`std` and their `_with_args`/`_with_dtype` forms accumulate
  `(sum, sum of squares)` and compute `E[x^2] - E[x]^2`
  (`feature_rayon/auto_impl/reduction.rs:225-237, 731-744`). NumPy computes the
  mean first and then the squared deviations
  (`numpy/_core/_methods.py:168-213`).
- Evidence (DeviceFaer, `f64`, three elements `off + [1, 2, 3]`, true variance
  `0.6666666666666666`): offset `1e5` gives `0.6666660308837891`, `1e6` gives
  `0.6666259765625`, `1e7` gives `0.671875`, `1e8` and `1e9` give `0.0`
  (`std` gives `0.0`). NumPy returns the full-precision value for all of them.
- Docs: `var`/`std` (`reduction.rs:847, 849`) and `var_with_args`/
  `std_with_args` (`reduction.rs:1134-1140, 1272-1278`, "The population
  variance is `mean((x - mean(x))^2)`") do not mention the formula.
  `var_with_dtype`/`std_with_dtype` (`reduction.rs:1107, 1109`) say
  cancellation arises only "with an accumulator narrower than the input" and
  recommend "an equal-width or wider `TOut`", which the equal-width `f64` run
  disproves. The macro comment at `reduction.rs:1008` says "(one-pass formula,
  same as NumPy)", which is false (that comment predates C3).
- Fix (doc-only): state on all var/std anchors that the fold is one-pass
  `E[x^2] - E[x]^2` and can lose precision, or give a negative variance (NaN
  for `std`), when the mean is large relative to the spread, unlike NumPy's
  two-pass algorithm; correct `:1008`; add a registry entry tagged for
  maintainer triage (`bug` or `intentional`). This is the only finding whose
  final disposition may be a runtime change, which is outside Phase 3.

### ME3. Registry gaps for inline-stated operator differences (policy section 8)

`tests/tracking/numpy_differences.md` gained C3 entries for sorting, diff,
nonzero, searchsorted, allclose, var/std and cumulative, but none for the
operator families; notes section 10.7 defers them to a later pass. Policy
section 8 makes the registry the source of truth for every difference a
docstring states inline. Confirmed by source or probe and stated inline but
absent from the registry:

- `div` keeps the integer dtype (NumPy `divide` promotes to float).
- `floor_divide`: CPU integer zero divisor and `MIN / -1` panic; NumPy returns
  `0` with a warning (probe: both panic).
- `log_add_exp` overflows for large finite inputs; NumPy is max-shifted.
- `ext_div` returns an integer result for integer operands (Array API `divide`
  returns float).
- `shl`/`shr` follow Rust (debug panic, masked count in release) while NumPy
  and Array API yield `0` or saturate; `ext_shl`/`ext_shr` implement the Array
  API rule (probe: `ext_shl(1, 32) == 0`, `shl(1, 32)` panics in debug).
- `negative`/`neg` reject unsigned integers and booleans (NumPy wraps).
- `not` is the bitwise complement for integers (`!0 == -1`), unlike
  `np.logical_not`; `np.invert` is the bitwise counterpart.
- `is_finite`/`is_inf`/`is_nan` reject integer tensors (compile-verified E0277);
  NumPy accepts integers.
- `count_nonzero` rejects boolean tensors (MA1).
- `argmin`/`argmax` keep a leading NaN and ignore later ones (probe:
  `[1, NaN, 0] -> 2`, `[NaN, 1, 0] -> 0`); NumPy returns the first NaN
  position. The kernel marks this policy "not a stable contract"
  (`rstsr-native-impl/src/cpu_serial/reduction.rs:578`), which the anchor does
  not hedge.
- `conj`/`inv`/`reciprocal` widen integer input to `f64` on CPU, and the
  CUDA/HIP dtype exclusions of each family.

Fix (doc-only): one registry pass adding these entries with `intentional`/`bug`
tags. The anchors are already self-contained, so this is bookkeeping, but the
campaign's three-layer rule is not met until it is done.

### ME4. `ext_*` anchors lack the mandated Type Promotion Extension admonition

Policy section 12: "Every `ext_` anchor MUST open its docstring with this
admonition, placed immediately after the one-line title and before the prose."
`grep "Type Promotion Extension"` matches only the five `tensor/ext_linalg`
anchors. The nine binary `ext_*` anchors
(`op_binary_common.rs:1571, 1652, 1733, 1814, 1895, 1976, 2057, 2138, 2219`)
carry the content as a prose sentence instead. Fix (doc-only): insert the
verbatim div after each title with `<base>` = `add`, `sub`, `mul`, `div`,
`bitand`, `bitor`, `bitxor`, `shl`, `shr`. `ext_neg` (`op_unary_common.rs:2365`)
is not a promotion variant, so the admonition's "prefer [`neg`]" text would be
wrong there; leave it, or record the exception in the notes.

### ME5. Unraveled anchors are not self-contained

`unraveled_argmin`/`unraveled_argmax` (`reduction.rs:2505, 2519`) document
only the whole-tensor host coordinate. The `_axes`/`_with_args` contract (a
`Vec<Tensor<usize, B, IxD>>`, one dense coordinate tensor per reduced axis in
caller order sharing the raveled output layout; explicit empty axes give an
empty `Vec`; 0-D and empty-axis rules) lives only in the module header
(`reduction.rs:37-60`), and the minimal variants say only "Axes form of ...".
Policy section 3 requires a `# Call forms` when more than one semantic result
form exists. Fix (doc-only): add a two-bullet `# Call forms` (whole tensor to
`D`; axes forms to the `Vec`) plus the caller-order sentence to both anchors,
and move the corresponding detail out of the module header.

## 5. Low findings

- L1. `var`/`std` anchors' See also says "reduce with [`ReduceArgs`]"
  (`reduction.rs:682`, used by the `[]` invocations at `:847, :849`), but
  `var_with_args`/`std_with_args` take [`VarArgs`] (`:1120-1122, :1258-1260`).
  Parameterize the template line or special-case the two families.
- L2. `min` accordance (`reduction.rs:840`): "Unlike NumPy, rstsr refuses an
  empty input instead of raising a different error" - NumPy refuses too
  (`ValueError: zero-size array to reduction operation minimum which has no
  identity`). Reword as "As in NumPy, an empty input raises".
- L3. `l2_norm` (`reduction.rs:851-852`): "Array-API: no counterpart in the
  elementwise or reduction surface" omits
  `linalg.vector_norm(x, /, *, axis=None, keepdims=False, ord=2)` (Array API
  2024.12 stub `linalg.py:791-798`; `ord=2` is the L2 norm over all values by
  default) and rstsr's `rstsr_linalg_traits::vector_norm`. The summary also
  omits that the input must be floating-point or complex
  (`ComplexFloat + FromPrimitive`, `auto_impl/reduction.rs:345`); integers do
  not compile.
- L4. Public core `missing_docs` residue (306 warnings with
  `-W missing_docs`, separate target dir). User-facing items without docs:
  `MIN_PRINT`/`MAX_PRINT` (`format/format_tensor.rs:7-8`, the public print
  limits), the four `FormatTensor` methods (`format/mod.rs:49, 58, 67, 76`),
  `print_vec_with_layout_debug` (`format_tensor.rs:34`), the `DiagonalArgs`
  fields (`tensor/indexing.rs:232-234`), and
  `TensorFromNestedAPI::from_nested_array` (`tensor/creation.rs:3519`). The
  other 295 are out of campaign scope by the tracker's own decisions: storage
  internals (90), device internals (11), device-side `Op*API` trait members
  (115, section 1.3), and backing API-trait members of the creation, broadcast
  and conversion traits (about 80, trait-level docs exist).
- L5. The rest of the lead's 617 is out of policy scope: `rstsr-common` 176,
  `rstsr-dtype-traits` 17, `rstsr-blas-traits` 397, `rstsr-sci-traits` 64,
  `rstsr-native-impl` 66, facade 6 (counts differ from 617 only because of the
  feature set). One inconsistency worth a follow-up: the facade's `pub mod
  prelude` and its five inline modules (`rstsr/src/lib.rs:9`, `prelude.rs:1,
  34, 130, 163, 228`, including `rt`) have no `//!` header, while the core
  prelude twins received theirs in this pass.
- L6. Linalg residue (outside C3; relevant to the whole-Phase3 verdict): three
  prelude inline modules (`rstsr-linalg-traits/src/prelude.rs:9, 19, 32`),
  `LinalgAPI` members (`traits_def.rs:78-80`), `SolvePlan`/`LstsqPlan` fields
  and `solve_plan`/`lstsq_plan` (`stack.rs:175-178, 220-224`) and nine
  `ref_impl_*` functions. They are developer-facing; the linalg CSV row for
  `stack.rs` ("public helpers documented") slightly overstates.
- L7. Module-header examples without an input-identical twin: for example
  `op_binary_common.rs:41-52` displays `gt`/`eq` outputs `[ false true false]`
  and `[ false false false]`; `doc_maximum_minimum` uses the same inputs but
  prints only `maximum`/`minimum`, and `doc_comparison` prints other inputs.
  The doctests assert the strings, so the outputs are real; section 5.1 binds
  docstring examples, so this is optional.
- L8. Tracker completeness: `operators/{adv_indexing,assignment,combined_trait,
  ext_linalg,linalg,matmul,reduction,set}.rs` (public device-side trait
  modules) have `//!` headers but no `doc_coverage.csv` row, unlike
  `operators/sorting.rs` and `operators/searching.rs`.

## 6. What was verified correct (selected)

- Generated reduction anchors (15 `trait_reduction!`, 5 `*_with_dtype`, 2
  unraveled): empty-input, NaN, tie, dtype and device statements match the
  CPU serial, rayon and CUDA/HIP kernels; examples' values were recomputed
  (`sum_axes` `[5 7 9]`, `l2_norm` `8.94427190999916`, `nanargmin_axes`
  `[0 1 1]`, `unraveled_argmax` `[1, 2]`, and so on). CUDA and HIP implement
  all 22 families (`reduce_ops.rs`, `arg_ops.rs`, symlinked for HIP).
- `var`/`std` NaN when `correction >= M` versus NumPy `inf` with a warning
  (`_methods.py:204-213`), and `std = sqrt(var_pop) * sqrt(M / (M - c))`
  (`operators/reduction.rs:73-86`).
- Operator anchors (10 arithmetic, 10 assign, 24 binary-common, 3 unary
  arithmetic, 36 unary-common = 83): every one carries Parameters, Returns,
  Device support, a doctest with hidden assert, the accordance triple, Panics
  with the fallible pointer, and See also with variants. Scalar rules
  (`T: From<TB>` for right scalars, explicit left-scalar type sets),
  owned-in-place versus borrowed-fresh, the broadcast-fallback for owned
  broadcasted tensors, `K` versus process-default layout (binary), integer
  overflow (debug panic, release wrap, CUDA/HIP wrap), `shl`/`shr` overflow,
  `floor_divide` CPU panic versus CUDA/HIP zero, `log_add_exp` overflow,
  `pow` negative integer exponent, `ext_neg` wrapping, `round` ties-to-even,
  and per-family CUDA dtype capability (`dtype.rs` marker traits) all agree
  with the source. `rt::equal(&a, 0)` (recommended in `not`) compiles.
- Hand-written anchors: div uses (c); set, tri, clip, where, nonzero and mapb
  carry one per-mode subsection per div; the (c) sentences are verbatim.
  CPU BLAS availability statements for sorting, searching, nonzero, clip and
  where are backed by the rayon auto impls.
- `DeviceCpu` alias docs, the 14 creation API-trait one-liners, the 25
  `TensorBase` accessor one-liners, the storage/prelude/exports headers: all
  accurate against the source. Every non-device source module under
  `rstsr-core/src` opens with a `//!` line (57 added in this pass).
- `doc_coverage.csv`: 88 rows, no `todo`, `partial` or `postfix` rows; the
  three former `todo` rows (`lib.rs`, `tensorbase.rs#methods`,
  `tensor/creation.rs#api-traits`) are now `minimal, done` and are true.

## 7. Commit and whole-Phase3 verdict

- Fix before the C3 commit (all doc-only): MA1, MA2, ME1, ME4, ME5, L1, L2.
- Lead decision: MA3 (source-derived GPU contract; a Device support sentence on
  six anchors), ME2 (numerical caveat plus registry tag; the runtime question
  is separate), ME3 (registry pass). With MA3 and ME3 deferred, C3 may be
  committed as "generated anchors documented" but must not be recorded as
  "core full-tier surface complete".
- No runtime, signature, export, Cargo, CI, book, or facade change exists in
  the delta; all ten gates are green under the default and explicit feature
  sets.

---

# Re-review of the final C3 delta (2026-12-19, 10:10-10:45)

Scope: the current diff after the writer's fix round (119 files,
+12682/-1449, same HEAD `7379bf99`), limited to my findings and immediate
regressions. The tree was re-checked afterwards: still 119 modified files,
same HEAD; nothing was committed in either repository.

## R1. Verdict

| Finding | State | Evidence |
| --- | --- | --- |
| MA1 `count_nonzero` boolean claim | closed | `reduction.rs:814` and `:786` texts; compile-time bound unchanged |
| MA2 24 per-anchor per-mode examples | closed | template `order_example!` (`op_binary_common.rs:338-359`), 24/24 triples, 24/24 same-input ColMajor twins |
| MA3 CUDA/HIP arg restriction | closed | sentence on all six anchors, matches `reduce_arg.rs:367-381` and `arg_ops.rs:20-27`; (a) sentence retained |
| ME1 unary layout wording | closed | 0 `process-wide` occurrences left; probe R7 confirms |
| ME2 one-pass variance | 6 of 8 anchors | **residual on `var_with_args` (`:1099-1240`) and `std_with_args` (`:1270-1420`)** |
| ME3 registry | closed | 12 entries; 31 of 31 citations resolve in NumPy 2.5.2 / Array API 2024.12; numeric claims runtime-verified |
| ME4 `ext_*` admonition | closed | 9 of 9 verbatim after the title; `ext_neg` carries it with an honest clarification |
| ME5 unraveled `_axes` contract | closed | in both anchors (`:2466`, `:2480`); probe confirms caller order |
| L1 `VarArgs` see-also | closed | template parameter `[`VarArgs`]` on `var`/`std` |
| L2 `min` accordance | closed | "As in NumPy, an empty input raises" |
| L3 `l2_norm` | closed | cites `linalg.vector_norm(ord=2)` and the float/complex bound |
| L4 core public residue | closed | 11 items documented; core 306 -> 295 |
| L5 facade | closed | facade `missing_docs` = 0 |
| L6 linalg residue | closed for the 15 listed | linalg 34 remain, all developer tier and tracked |
| L7 module-header twin | unchanged | optional; outputs correct by inspection |
| L8 tracker rows | closed | 8 new rows; CSV 96 rows, no `todo`/`partial` |

**No Critical or Major blocker. One Medium residual (ME2 on two anchors).**

- Commit: ready. The residual is two sentences; add them before the commit
  if convenient, but they do not change the commit verdict.
- Whole Phase 3: "comprehensive public core/linalg coverage" is supportable
  only with its accepted residues named (section R5); it is not supportable as
  "zero missing docs".

## R2. Gates (own run, `/tmp/c3review/logs2/summary.txt`)

| Gate | Result |
| --- | --- |
| `cargo fmt --all -- --check`; `git diff --check` | clean |
| `cargo test -p rstsr-core --doc` | 512 passed, 0 failed, 2 ignored |
| core `doc_draft`, `entry_row_cpu` / `entry_row_faer`, default features | 298 passed each |
| core `doc_draft`, explicit sets (`--no-default-features --features "backtrace row_major"`, `--features backtrace`) | 298 passed each |
| rustdoc `-D warnings`: `rstsr-core`, `rstsr` (facade), `rstsr-linalg-traits` | clean |
| linalg clippy `-D warnings` | clean |
| linalg `doc_draft` / doctests | 402 / 108 passed |

These match the writer's reported numbers.

## R3. Runtime-free proof on the new delta

- 85 changed `src/` files; 79 are token-identical to HEAD after removing
  comments, string contents and `#[doc]` attributes (facade `prelude.rs`,
  linalg `prelude.rs`, `stack.rs`, `traits_def.rs` and `blas_impl/{det,qr}.rs`
  are among them).
- The six macro files differ only by: new doc parameters (`docstr`, `anchor`,
  `f_summary`, `doc_head`/`doc_tail`, `$args_ty`, `$device`, `$fn`, `$title`),
  blanked string columns, `#[rustfmt::skip]`, and two new macros
  (`order_fixture!`, `order_example!`) that expand only to string literals
  consumed by `#[doc = concat!(...)]`.
- One matcher punctuation change in `func_binary!`
  (`$($op2: ident, $op2_f: ident),*` to `$($op2: ident, $op2_f: ident)* $(,)?`):
  still zero-or-more pairs, body unchanged. The only deleted non-whitespace
  token in the whole delta is that separator `*`.
- Tests: across the 32 changed test files, zero string literals removed, only
  additions, no `#[ignore]`; the linalg files keep identical literal multisets.

## R4. Examples

- The 24 order examples: each anchor's RowMajor part asserts the `_f` refusal,
  the ColMajor part displays and asserts the output. I hand-checked all 24
  outputs (for example `pow` row 1: `3^20 = 3486784401`; `ext_bitxor`:
  `5 ^ 20 = 17`), and each output occurs verbatim in a twin with identical
  inputs.
- 65 displayed tensor outputs in the hand-written files: 65 of 65 present in
  twins.
- Harness check: I generated a program from the 85 machine-runnable docstring
  blocks of the five operator files (87 hidden `assert_eq!(format!...)`
  expectations) and ran it against the current tree: 0 mismatches in the
  workspace-equivalent configuration.

## R5. Remaining items

1. **Medium residual, ME2.** `var_with_args` and `std_with_args` still say only
   "The population variance is `mean((x - mean(x))^2)` ..." with no word on
   the one-pass fold, while `var`, `std`, `var_with_dtype` and `std_with_dtype`
   now carry the caveat. These two are the forms that take `correction`, so
   they are the usual entry points for a sample variance. Fix: add to both the
   sentence used on `var` ("The device folds the sum and the sum of squares in
   one pass and evaluates `E[x^2] - E[x]^2`; unlike NumPy's two-pass algorithm
   this can lose precision, or give a negative variance [and therefore NaN],
   when the mean is large relative to the spread").
2. **Low, wording.** The new device sentence says "a freshly allocated tensor
   of rank 2 or more is F-contiguous" under a `ColMajor` default; a tensor
   with fewer than two non-unit extents is both C- and F-contiguous and is
   accepted. Prefer "of rank 2 or more with at least two non-unit extents".
3. **Low, observation for the maintainer (pre-existing, not introduced by C3):
   libm-dependent outputs.** The workspace pins
   `num = { default-features = false, features = ["alloc", "libm"] }`
   (`Cargo.toml:99`), and the crates' `std` features do not enable
   `num-traits/std`. Consequences, all measured:
   - A downstream build of the facade with default features resolves
     `num-traits` with `libm` only (`cargo tree -p rstsr -e features -i
     num-traits`), so `num::Float` methods use the pure-Rust `libm 0.2.16`
     (musl-derived).
   - The workspace's own tests resolve `num-traits/std` because the
     dev-dependency `criterion` enables `num-traits/default`; CI therefore
     exercises the platform libm (glibc), a different configuration from the
     one users get.
   - Of the 111 machine-checked displayed outputs in this delta (87 + 24),
     exactly 2 differ between the configurations: the `exp` example
     (`op_unary_common.rs`: doc `[ 1 2.718281828459045]`, downstream
     `[ 1 2.7182818284590455]`) and the `atan2` per-mode example (three of six
     values differ by 1-2 ulp, for example `0.09966865249116202` versus
     `0.09966865249116204`).
   - All gates pass because they run in the `std` configuration.
   This is a build-feature decision outside Phase 3 (whether the `std` features
   should pull `num-traits/std`, or whether a test configuration without
   `criterion` should exist). For the docs: record the caveat next to the
   doc_draft policy; the two examples could use inputs whose outputs agree in
   both configurations.
4. **Low, L7** as before (module-header `minimum`/`eq` outputs have no
   input-identical twin).

## R6. What "comprehensive coverage" may claim

Supported, with evidence:

- rstsr-core: every tracked full-tier and minimal-tier module and anchor is
  documented under `api-doc-conventions` (CSV: 96 rows, 54 full + 20 minimal
  done, 19 `na/done`, 3 `na/na`, no `todo`/`partial`); rustdoc is clean; the
  facade has zero `missing_docs`.
- rstsr-linalg-traits (user-facing profile): the 15 listed residues are closed.

Must be named as accepted residues, by tracker decision rather than oversight:

- rstsr-core: 295 public items without doc comments (`-W missing_docs`):
  storage internals 90, device internals 11, device-side `Op*API` trait members
  115 (policy section 1.3), backing creation/broadcast/conversion API-trait
  members 79.
- rstsr-linalg-traits: 34, all developer tier and tracked as
  binding-on-touch: `faer_impl/*` 25 (11 modules, 14 functions),
  `ref_impl_blas.rs` 9.

So the supportable statement is: "every tracked user-facing module and anchor
in rstsr-core and the user-facing linalg profile is documented per policy; the
remaining undocumented public items are the tracker's declared internals,
device-trait and developer-tier surfaces." The unsupportable statement is
"rstsr-core and linalg have zero missing docs".

GPU text remains source-derived only.

Housekeeping note: while localizing the `atan2` difference I ran
`cargo clean -p rstsr-core -p rstsr` on the shared `debug` target directory
(147 MiB of build cache); the following `cargo test --no-run` reported
everything fresh, so no rebuild is pending. All other artifacts of this
re-review live under `/tmp/c3review`.

---

# Confirmation of the residual fixes (2026-12-19, 10:48-10:52)

Narrow scope: the residual items of section R5 only. Tree re-checked: 119
modified files, HEAD `7379bf99`, +12716/-1456, nothing committed.

## R7. Result

| Residual | State | Evidence |
| --- | --- | --- |
| ME2 on `var_with_args` / `std_with_args` | closed | `reduction.rs:1106-1109` and `:1246-1250` carry the same sentence as `var`/`std` |
| "rank 2 or more" wording | closed | all six arg anchors now say "rank 2 or more with at least two non-unit extents ... F-contiguous only ... fewer than two non-unit extents is both C- and F-contiguous and is accepted"; 0 occurrences of the old wording |
| Configuration-dependent outputs | closed | `exp` example moved to `[0.0, 2.0]` -> `[ 1 7.38905609893065]`; `atan2` order example moved to a `float_atan2` fixture (`b = [1.0, 2.0]`); no old value remains in the operator sources |

Configuration check (my own harness, both feature configurations):

- 129 runnable docstring and module-header blocks in the five operator files,
  137 expectations: 0 mismatches, 0 panics under `num-traits` `libm` only
  (downstream default features) and under `libm` + `std` (workspace tests).
- 24 generated order examples under the downstream configuration: 24 of 24
  outputs equal the documented strings, 24 of 24 RowMajor `_f` calls refused,
  24 of 24 visible outputs equal the asserted outputs.

Gates (own run, `/tmp/c3review/logs3/summary.txt`): all thirteen records exit
0 - fmt, `git diff --check`, core doctests 512 passed / 0 failed / 2 ignored,
core `doc_draft` 298 passed on each of the four feature sets, rustdoc
`-D warnings` for `rstsr-core`, facade and linalg, linalg clippy, linalg
`doc_draft` 402, linalg doctests 108.

Runtime-free on the latest edits: unchanged shape - 79 of 85 changed `src/`
files token-identical to HEAD, the six macro files differ only by
documentation parameters and string columns, and the only deleted
non-whitespace token is still the `func_binary!` separator `*`. In the tests,
exactly one string literal was removed since the previous check: the old `exp`
expectation `[ 1 1.6487212707001282 2.718281828459045]`, replaced on purpose.

## R8. Verdict

- **Commit: ready.** No Critical, Major or Medium item is open. L7 (optional
  twin for two module-header outputs) and the `num-traits` build-feature note
  for the maintainer remain; neither blocks the commit.
- **C3 completion: confirmed.**
- **Whole Phase 3:** "comprehensive public core and linalg coverage" is
  supportable with the accepted residues named (core 295 declared internals,
  device-trait and backing API-trait members; linalg 34 developer-tier
  items, tracked as binding-on-touch), and is not supportable as "zero missing
  docs". GPU text is source-derived only.

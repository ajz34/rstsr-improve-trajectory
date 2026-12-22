# Phase 3 C3 final readability review

Reviewer: `phase3-c3-final-kimi` (Kimi K3.1 Pro), fresh final writing-style review.
RSTSR was read-only: no edits, commits, nested agents, or test/build runs.

## Scope and method

Reviewed the complete uncommitted diff at HEAD `7379bf99` (113 files, +11592/-1387), including the generated reduction and operator anchors, minimal methods, hand-written C3 pages, doc_draft twins, module/accessor/trait floors, trackers, registry, and the small linalg/BLAS cleanup. Read the current `api-doc-conventions` skill, `CONTEXT.md`, and `references/overload-patterns.md`, plus `PHASE3-C3-NOTES.md`, the earlier readability and semantic reviews, and the scout brief.

This was a writing-style, adaptive-overload, example-placement, accordance, device/link consistency, and coverage-claim review, not an independent numerical audit. `git diff --check` passes. A scan of added diff lines found zero em dash or en dash additions. Reported writer test counts were not rerun.

## Verdict

| Severity | Count |
| --- | ---: |
| Critical | 0 |
| Major | 4 |
| Minor | 7 |

**Revision needed before a final `done` verdict.** The expansion now provides real per-family item documentation instead of relying on module headers, and most of it is purposeful and well sourced. The remaining blockers are nevertheless explicit policy failures on many public pages: the set order examples are pasted onto the wrong anchors, all 24 binary-common `(b)` pages lack visible per-mode examples, ten `ext_` anchors omit the mandatory extension admonition, and five explicit-dtype reduction anchors have no local canonical call-form inventory. Tracker rows 57, 61, 63, and 96 should not be treated as accurate completion claims until the corresponding fixes land.

## Critical

None.

## Major

### M1. The three set order-example fixes are shifted onto the wrong pages, and `unique_counts` still has none

This is a new final-state defect, not merely the old missing-test issue:

- `rstsr-core/src/tensor/set.rs:488-509`: `unique_counts` has only its RowMajor example. Its `# Examples` section goes directly to accordance at line 511.
- `rstsr-core/src/tensor/set.rs:672-701`: the per-mode block on **`unique_inverse`** calls `rt::unique_counts` at lines 684 and 694 and prints `counts`. It never demonstrates `unique_inverse` or `inverse_indices`.
- `rstsr-core/src/tensor/set.rs:876-907`: the per-mode block on **`unique_all`** calls `rt::unique_inverse` at lines 888 and 899 and prints only `values` and `inverse_indices`. It never demonstrates `unique_all`, especially the order-dependent `indices` field.

Thus two pages compile examples for the wrong operation, while the page lacking an example remains uncovered. Central doc_draft success cannot make these visible anchor examples valid. This also falsifies the all-four-anchors claim in `rstsr-core/tests/tracking/doc_coverage.csv:61` and the restoration claim in `PHASE3-C3-NOTES.md:283-284`.

**Exact fix:** move the existing counts block from `set.rs:672-701` to `unique_counts` after line 509; move the inverse block from `set.rs:876-907` to `unique_inverse` after line 670; then add a real `unique_all` paired-order block after line 874 using the already string-asserted integer fixture in `rstsr-core/tests/doc_draft/sorting/test_unique_all.rs:45-106`. That fixture is the best one because `indices` changes from `[0, 1, 2]` to `[0, 2, 1]`. Keep the changes doc_draft-first; no new prose gallery is needed.

### M2. All 24 binary-common `(b)` anchors still lack a visible per-mode example on their own pages

`rstsr-core/src/tensor/operators/op_binary_common.rs` contains 24 order warnings (lines 372, 452, 532, 612, 692, 772, 853, 933, 1013, 1094, 1175, 1256, 1337, 1418, 1499, 1579, 1660, 1741, 1822, 1903, 1984, 2065, 2146, 2227), but no `Difference between RowMajor and ColMajor` example anywhere in the file. Every `# Examples` section proceeds directly to `# Notes of API accordance`; representative ranges are `atan2` at lines 394-407 and `ext_shr` at lines 2249-2263.

The central test `rstsr-core/tests/doc_draft/operators/test_operators.rs:1064-1090` checks only `ext_add` and `maximum`, and `PHASE3-C3-NOTES.md:317-319` explicitly relies on that central coverage. Skill section 4(b) requires at least one example per affected mode **on each full-tier anchor**. A central test is not a visible per-anchor example, and a reader opening any of these 24 pages currently sees only RowMajor usage. `doc_coverage.csv:63` is therefore premature as `full,done`.

**Exact fix:** extend `func_binary!` at `op_binary_common.rs:316-355` to accept a compact paired-order example and emit it after the common example on every invocation at lines 361-2288. Generate each example from its doc_draft twin, with the operation-specific call and asserted output/error. Reusing one shared broadcast fixture and shared explanatory wording is appropriate because the broadcast semantics really are common; duplicating the operation-specific visible example is required by the per-anchor rule. Do not create 24 new long prose sections.

### M3. Ten `ext_` anchors omit the mandatory Type Promotion Extension admonition

Current skill section 12 requires the warning div immediately after the title on every `ext_` anchor. None exists in the operator sources. Affected titles are:

- `rstsr-core/src/tensor/operators/op_binary_common.rs:1571` (`ext_add`), `:1652` (`ext_sub`), `:1733` (`ext_mul`), `:1814` (`ext_div`), `:1895` (`ext_bitand`), `:1976` (`ext_bitor`), `:2057` (`ext_bitxor`), `:2138` (`ext_shl`), and `:2219` (`ext_shr`).
- `rstsr-core/src/tensor/operators/op_unary_common.rs:2367` (`ext_neg`).

The later prose saying that the family serves Array-API promotion does not replace the required, uniform early warning. In particular, `ext_add` starts its general contract at line 1573 and reaches its order div at line 1575 without ever showing the extension admonition.

**Exact fix:** insert the verbatim **Type Promotion Extension** div immediately after each listed title, linking the corresponding base operation (`add`, `sub`, `mul`, `div`, the bitwise bases, `shl`/`shr`, and `neg`). While editing those See-also lists, put the base/ext cross-links under Variants rather than only Related functions, as section 12 recommends. If `ext_neg` is intended to be exempt because it does not promote, that needs a canonical policy clarification; the current text says every `ext_` anchor and permits no local exemption.

### M4. The five explicit-dtype reduction anchors have no canonical inventory of their overloaded `args`

The full anchors generated at `rstsr-core/src/tensor/reduction.rs:1100-1109` (`sum_with_dtype`, `prod_with_dtype`, `mean_with_dtype`, `var_with_dtype`, `std_with_dtype`) all accept `impl Into<ReduceArgs>` or `impl Into<VarArgs>`. Their entire presentation is one Parameters sentence from the macro templates:

- `reduction.rs:946`: "any [`ReduceArgs`] conversion ...; `()` reduces all axes."
- `reduction.rs:1040`: "any [`VarArgs`] conversion ...; `()` reduces all axes without correction."

That is not an enumeration of the accepted semantic forms. It omits `None`, the `keepdims` bool shorthand, integer and list axes, `(axes, keepdims)`, bare `AxesIndex`, and the argument-struct form needed for `correction`. These are separate full overloaded anchors, so they cannot leave their only inventory implicit in a type link. This is the same local-canonical-presentation rule that the earlier review applied to `std_with_args` and the custom sorting anchors.

**Exact fix:** add one `# Call forms` before Parameters in `trait_reduction_dtype!` at lines 941-962 and `trait_reduction_dtype_varstd!` at lines 1035-1056, or a complete parameter-local `Overloads:` list. Reuse a shared macro string so all five pages present the same accepted forms exactly once. Keep the existing single example on each page; no example per overload is required. Update `doc_coverage.csv:57` only after the generated anchors have that local inventory.

## Minor

### N1. The two triangular `_with_output` full anchors still lack Device support and accordance, contrary to the tracker

`pack_tri_with_output` at `rstsr-core/src/tensor/operators/op_tri.rs:329-418` and `unpack_tri_with_output` at `op_tri.rs:789-893` now have good per-mode examples, but neither page has `# Device support` or `# Notes of API accordance`. Only the allocating anchors carry those sections (lines 197/207 and 640/650). `doc_coverage.csv:96` claims those sections for all four anchors.

**Fix:** add concise sections after Returns at lines 358 and 820. Link the allocating anchor for shared dtype/device and no-counterpart semantics instead of duplicating its prose, and retain only output-specific device/difference conditions locally.

### N2. `mean_with_dtype` falsely says Array-API `mean` has no `dtype` parameter

`rstsr-core/src/tensor/reduction.rs:1105` says: "the array-api `mean` has no `dtype` parameter, so this is an rstsr extension." Array-API `mean` has `dtype=None`; the same generated page's summary correctly calls this the array-API `dtype=` form. The base `mean` accordance signature at `reduction.rs:846` also omits that parameter.

**Fix:** use `mean(x, /, *, axis=None, dtype=None, keepdims=False)` at both locations and delete the "rstsr extension" sentence. State any actual dtype restriction or promotion difference instead.

### N3. Generated minimal docs use generic form labels instead of the anchor title, and the custom reduce variants remain between tiers

The minimal rule is an operation summary matching the anchor plus See also. Instead, `trait_reduction!` emits labels such as "Fallible whole-tensor form" and "Axes form" at `rstsr-core/src/tensor/reduction.rs:584-652`, and "Whole-tensor method" at lines 701-748. The dtype and unraveled templates repeat this at lines 924-992, 1014-1086, and 2250-2409. These are concise, but a rustdoc method list full of "Method of ..." does not give the per-family operation summary requested by the minimal-tier policy.

Separately, `reduce_axes` at `reduction.rs:1651-1657` and `reduce_with_args` at lines 1725-1730 are now called minimal in `doc_coverage.csv:57`, but still carry extra argument/validation paragraphs rather than the two-line minimal shape. This is much improved over the earlier missing order notices, but it is still an intermediate tier.

**Fix:** pass `$title` into the generated variant/method docs and use the anchor's operation summary before See also. For the two custom variants, keep the closure contract on `reduce_all` and reduce them to the minimal form; preserve their empty-axes distinction once in the owning `ReduceArgs`/anchor variant text rather than promoting them into duplicate full pages.

### N4. `var` and `std` link their `*_with_args` variants as `ReduceArgs`, although they take `VarArgs`

The shared See-also template at `rstsr-core/src/tensor/reduction.rs:682` labels every `*_with_args` pair "reduce with [`ReduceArgs`]". That is wrong for the `var` and `std` invocations at lines 847-850, whose hand-written forms take `VarArgs` with `correction`.

**Fix:** parameterize the argument-type label/link in the macro, or use a conditional arm for var/std. This is a one-fact link correction, not a request for more prose.

### N5. The reduction module header still duplicates the new per-anchor example galleries

`rstsr-core/src/tensor/reduction.rs:81-150` retains three module examples for sum, argmax, and with-args/with-dtype calls, plus the order-layout example. The generated anchors now repeat the same basic examples on their own pages. The header also retains the detailed shared unraveled contract at lines 32-59, so it remains a long reference page rather than a concise module floor.

**Fix:** remove the duplicated module example gallery at lines 81-130 and keep at most the layout example if it serves a module-wide teaching purpose. Keep the genuinely shared unraveled rules in one place and link them from the two unraveled anchors rather than copying them twice. The per-family anchors, not the module header, should carry the basic usage examples.

### N6. `atan2` makes an unverified numerical-parity claim while disclaiming runtime verification

`rstsr-core/src/tensor/operators/op_binary_common.rs:392` says the CUDA/HIP kernel "matches CPU `libm` within a small ULP bound on tested inputs", then says the statements are source-derived and not runtime verification. `PHASE3-C3-NOTES.md:320` confirms no GPU run was possible. Kernel source alone does not establish that tested-input ULP claim.

**Fix:** delete the ULP/tested-input clause. Keep the source-supported statement that the implementation calls vendor libdevice `atan2`, and do not assert a numerical accuracy bound without evidence.

### N7. Binary-common pages repeat complete dtype contracts in three sections

The operation-specific math is useful and distinguishes the families well, but the pages are unnecessarily repetitive. For example, `atan2` gives the full promotion/dtype set in its opening at `rstsr-core/src/tensor/operators/op_binary_common.rs:366`, repeats it in Parameters at lines 380-384, and repeats the CPU set again in Device support at line 392. `copysign` does the same at lines 446, 460-464, and 472. Similar repetition appears throughout the 24 pages.

**Fix:** keep opening prose focused on the operation's mathematical and special-value behavior. Parameters should own accepted operand forms and the common promotion rule; Device support should own only device-specific availability and exceptions. Remove duplicate CPU dtype inventories from Device support when Parameters already states them. Preserve family-specific exceptions such as `floor_divide` zero handling and `pow` negative exponents; do not collapse different operations into a falsely identical template.

## Checks and earlier fixes that passed

- **Generated surfaces are now real item docs.** The 15 ordinary reduction families, two unraveled families, five explicit-dtype families, and 83 operator anchors have family-specific titles, Parameters, Returns, Device support, examples, accordance, and Panics. This resolves the earlier module-only M1 structurally. The findings above concern completeness and presentation, not a request to undo that work.
- **Generated examples have doc_draft evidence.** The new reduction twins at `tests/doc_draft/reduction/test_reduction.rs:399-620` and the grouped operator twins provide actual calls and output-string assertions for the visible common examples. The `any` example now correctly prints `true`.
- **Binary arithmetic and assignment order examples are present.** All ten anchors in each of `op_binary_arithmetic.rs` and `op_binary_assign.rs` have a visible paired-order block. M2 is specific to binary-common.
- **Previous sort fixes hold.** `sort_custom` and `argsort_custom` have local O1 inventories at `tensor/sorting.rs:445-456` and `:580-591`; device lists include the CPU BLAS crates; the descending comparator caveat is explicit.
- **Previous map fixes hold.** The three anchors name the CPU BLAS crates without the false "only devices" claim, and `mapv`, `mapvi`, and `mapvb` appear in their respective variant lists (`map_elementwise.rs:384-388`, `:500-504`, `:688-692`). `mapb` retains a useful visible per-mode example.
- **Previous diff and hand-written reduction fixes hold.** `diff.rs:143-172` has the canonical `(c)` sentence and the storage-covering `n = 0` qualifier in Returns. `std_with_args` has a local complete Call forms section and the keepdims twin assertion. `allclose` documents f64-only tuple forms and has its paired-order example.
- **Tri order examples are now present on all four pages.** N1 concerns only the remaining Device support/accordance sections.
- **Hand-written overload consolidation remains clean.** No `# Overload List` remains in C3 source, and no page combines it with a second canonical `# Call forms` presentation.
- **Floors are mostly concise and accurate.** The added re-export, operator-trait, storage, device, and format `//!` headers are short. The new `DeviceCpu`, `TensorBase`/`TensorAny` accessor, and creation API-trait docs are appropriately minimal. N5 is the remaining module-level verbosity exception.
- **Registry and small cleanup changes are coherent.** The NumPy-difference edits and the linalg/BLAS comment/test-only cleanup introduce no additional writing-style finding.
- **Mechanical style:** `git diff --check` passes; no em dash or en dash was added by the diff.

## Final recommendation

Keep the generated-anchor architecture and the successful hand-written consolidation. Before declaring C3 complete, fix M1-M4, correct the associated tracker claims, and make the localized N1/N2 contract corrections. N3-N7 are bounded readability and consistency cleanup that should follow in the same finalization pass where practical. No Critical issue was found, but the current tree does not yet support an honest comprehensive `full,done` verdict.

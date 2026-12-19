# Phase 3 C1 readability review

Scope: the complete C1 diff at base `0d6024fa` plus the current uncommitted changes, including all changed source docstrings, the `doc_coverage.csv` notes, and the C1 coverage/uncertainty notes. RSTSR was read-only. This was a writing-style, adaptive-overload, and cross-page coherence review, not an independent numerical audit or test rerun. The writer reports 193 doc_draft tests, 336 doctests, clean rustdoc, formatting, and diff checks.

Policy references below are `rstsr-agents/skills/api-doc-conventions/SKILL.md` and `references/overload-patterns.md`.

## Critical

None.

## Major

### M1. The main `reshape` page contradicts its own new shape contract

`rstsr-core/src/tensor/manipulation/reshape.rs:867-873` still says that negative shape values count dimensions from the back. The new Panics section at `reshape.rs:886-890` correctly says that only `-1` is special and every other negative value is invalid. The three related pages already use the correct wording at `reshape.rs:279-288`, `reshape.rs:591-599`, and `reshape.rs:702-710`, so this is a localized contradiction in the most important O5 anchor, not a family-wide policy choice.

**Fix direction:** replace `reshape.rs:868-869` with the same `-1` inference rule used by the related pages. While there, change `shape-not-compatible` to `layout-not-compatible` at `reshape.rs:883` and `Clone-on-Write` to `copy-on-write` at `reshape.rs:884`, matching the ownership table and the rest of the family. Preserve the ownership table, compile-fail guidance, cloning examples, and paired-order examples; they remain useful and comprehensive.

### M2. `ext_vecdot` and `ext_tensordot` lost their canonical overload inventories

The old Overload Lists were removed, but their replacements only say:

- `rstsr-core/src/tensor/ext_linalg/vecdot.rs:53-54`: see `vecdot` for the overloads.
- `rstsr-core/src/tensor/ext_linalg/tensordot.rs:49-50`: see `tensordot` for the overloads.

Thus these two full-tier, overloaded anchors have no canonical call-form presentation of their own. A reader cannot discover the accepted `None`/`()`, integer, pair, and bare-collection forms on the page being called. This conflicts with the one-presentation-per-anchor rule in skill §6 and with the new tracker header at `rstsr-core/tests/tracking/doc_coverage.csv:15`. The tracker entries at `doc_coverage.csv:41-42` explicitly record the same delegation, so the notes do not match the policy they assert.

**Fix direction:** restore the accepted forms as concise parameter-local `Overloads:` sub-bullets on each extension page, matching the corresponding base-page inventory and retaining the bare-collection/pair distinction. Do not restore the old example gallery. Keep the mixed-dtype example as the one visible common example. Update the two tracker notes to say that the forms are presented locally rather than owned by another anchor.

### M3. Nine order-dependent full-tier pages still lack the required example for each affected mode

Skill §4 requires an example per affected mode for every full-tier page carrying the order-dependent warning. The following pages have a warning but only RowMajor behavior is demonstrated, or no order example at all:

- `rstsr-core/src/tensor/ext_linalg/vecdot.rs:35-74`: new order warning, only a RowMajor mixed-dtype scalar example.
- `rstsr-core/src/tensor/ext_linalg/cross.rs:35-83`: new order warning, only a RowMajor one-dimensional example.
- `rstsr-core/src/tensor/manipulation/reshape.rs:256-380` (`reshape_with_args`): all examples are RowMajor.
- `rstsr-core/src/tensor/manipulation/reshape.rs:567-644` (`change_shape`): the sole example is RowMajor.
- `rstsr-core/src/tensor/manipulation/reshape.rs:682-805` (`into_shape`): its elaborated section explicitly says all examples are RowMajor at `reshape.rs:754-757`.
- `rstsr-core/src/tensor/manipulation/into_compatible_shape.rs:71-153`: both examples use RowMajor and explicit `RowMajor` arguments.
- `rstsr-core/src/tensor/linalg/matmul.rs:176-224` (`matmul_from`): the sole example is RowMajor.
- `rstsr-core/src/tensor/linalg/matmul.rs:337-398` (`matmul_with_output`): the sole example is RowMajor.
- `rstsr-core/src/tensor/creation.rs:2202-2290` (`uninit`): the default-order example is RowMajor; the later `ColMajor` argument only overrides order on a RowMajor device and does not demonstrate the ColMajor device-default case.

The main `reshape`, `matmul`, `vecdot`, `cross`, `trace`, `repeat`, `roll`, and `to_layout` pages show that the intended paired-order teaching is useful and need not be long. The extension pages cannot rely on the base pages' examples while carrying their own full-tier warnings.

**Fix direction:** add one compact behavior-bearing ColMajor example, or a paired RowMajor/ColMajor block, to each listed page. Reuse the base-page scenarios with mixed dtypes for `ext_vecdot` and `ext_cross`; use shape/stride or successful-versus-rejected assertions for the reshape and output-writing forms. Keep the ownership examples already present. Do not add syntax-only galleries.

### M4. `asarray` is marked done without the mandatory API-accordance section

`rstsr-core/src/tensor/asarray.rs:315-335` goes from Panics directly to See also. There is no `# Notes of API accordance` anywhere in the file, although the page links NumPy in See also and has clear NumPy and Array-API counterparts. Skill §7 makes this section mandatory when a counterpart exists. The signature table itself is comprehensive, but it does not replace the accordance signature triple and differences.

The warning at `asarray.rs:28-38` also still uses only a shape-specific layout sentence rather than the required general order-dependent sentence from the §4(b) template.

**Fix direction:** add `# Notes of API accordance` after Examples, with linked Array-API `asarray`, NumPy `asarray`, and representative RSTSR forms. State the important differences already documented on the page: tuple overloads, inferred dtype, raw-data versus tensor-input dimensionality, view/mutable-view results, and `TensorIterOrder` rather than NumPy's exact `order`/`copy` controls. Add the verbatim general warning sentence at `asarray.rs:32-34`, then retain the shape-specific explanation and `order_semantics` link.

### M5. U15 needs an explicit policy amendment and one group-wide application

The new qualified wording says that element values are identical while the new result's memory layout follows device order. Examples include:

- `rstsr-core/src/tensor/creation.rs:2939-2941` and `creation.rs:3248-3250` (`tril`/`triu`).
- `rstsr-core/src/tensor/creation_from_tensor.rs:34-36` (`diag`), `:221-223` (`meshgrid`), `:664-666` (`concat`), `:933-935` (`hstack`), `:1085-1087` (`vstack`), and `:1242-1244` (`stack`).

This is clearer than an unqualified claim of identical behavior, and artificial per-order value examples would add nothing. However, current skill §4 admits only the exact order-independent one-liner or the order-dependent warning plus per-mode examples. The qualified statement is therefore not yet a policy-sanctioned third form.

The same semantics are also presented inconsistently elsewhere in C1. `tile` says that memory arrangement follows device order and then immediately says the function behaves identically (`rstsr-core/src/tensor/manipulation/tile.rs:87-92`). `outer`, `ext_outer`, `tensordot`, and `ext_tensordot` retain the unqualified one-liner while Returns says the fresh result is contiguous in device order (`rstsr-core/src/tensor/linalg/outer.rs:13-15,27-36`; `rstsr-core/src/tensor/ext_linalg/outer.rs:29-43`; `rstsr-core/src/tensor/linalg/tensordot.rs:64-71,108-116`; `rstsr-core/src/tensor/ext_linalg/tensordot.rs:27-30,52-55`).

**Fix direction:** main should amend skill §4 to define this values-independent/result-layout-dependent case explicitly, including a canonical sentence shape and whether result-layout detail belongs in Returns. The amendment should also explain its boundary with shape-input creation functions currently listed under §4(b). Then apply one form consistently to the U15 pages and to `tile`, `outer`/`ext_outer`, and `tensordot`/`ext_tensordot`. If no amendment is made, the current pages must instead be converted to the existing §4(a) or §4(b) forms; leaving U15 as a local exception is not sufficient for a `done` row.

## Minor

### N1. The coverage-file header contains contradictory old and new instructions

`rstsr-core/tests/tracking/doc_coverage.csv:14-16` first says every overloaded full-tier anchor carries an Overload List, then inserts the Phase-3 exactly-one-presentation rule before the old rule's continuation about bullets and minimal snippets. The continuation now reads as though it belongs to the adaptive rule.

**Fix direction:** replace all three lines with one coherent adaptive header: exactly one canonical presentation, behavior-based visible examples, and broader doc_draft coverage as useful. If the historical pass is retained, label it explicitly as superseded history rather than a current requirement.

### N2. The new `uninit` ColMajor example was placed on the `empty` page

`rstsr-core/src/tensor/creation.rs:366-378` demonstrates `rt::uninit` inside `empty`'s Examples, immediately after `empty` already has a complete paired-order example at `creation.rs:324-342`. This is irrelevant repetition on `empty`, while `uninit` still lacks the required device-default ColMajor case. The coverage note at `rstsr-core/tests/tracking/doc_coverage.csv:49` says an uninit per-order example was added, but does not reveal that it landed on the wrong anchor.

**Fix direction:** delete `creation.rs:366-378` from `empty` and move/adapt that block to `uninit`'s Examples after `creation.rs:2268`. Keep the explicit-order/exact-layout example separate.

### N3. Five public core-linalg modules still have no module header

The following touched public modules start directly with `use crate::prelude_dev::*;` at line 1:

- `rstsr-core/src/tensor/linalg/matrix_transpose.rs:1`
- `rstsr-core/src/tensor/linalg/outer.rs:1`
- `rstsr-core/src/tensor/linalg/tensordot.rs:1`
- `rstsr-core/src/tensor/linalg/trace.rs:1`
- `rstsr-core/src/tensor/linalg/vecdot.rs:1`

Skill §1.2 requires every public module to have at least a one-line `//!` header. The parent `linalg/mod.rs` header is good, but does not replace the submodule floors.

**Fix direction:** add a concise one-line purpose header to each file, following the already good `cross.rs` and `matmul.rs` pattern.

### N4. Five one-form anchors use unnecessary O3 tables and repeat the same detail in Parameters

`hstack` and `vstack` each have one semantic form and a one-row Overloads Table (`rstsr-core/src/tensor/creation_from_tensor.rs:937-948` and `:1089-1100`). `atleast_1d`, `atleast_2d`, and `atleast_3d` likewise have one form, then repeat the ownership and promotion behavior in Parameters (`creation_from_tensor.rs:1763-1776`, `:1865-1878`, and `:1972-1986`). O0 explicitly covers one semantic form even when Rust generics accept several data representations. These tables add a structural layer rather than signature information comparable to `asarray` or `meshgrid`.

**Fix direction:** remove these five Overloads Table headings and signature-only rows. Keep the accepted container or ownership representations and shape-promotion rules in Parameters/Returns. In the module-level tracker note at `doc_coverage.csv:50`, record that the family uses O3 for genuinely signature-heavy anchors and O0/O3 as appropriate for the simple and optional-axis anchors, rather than implying every anchor is O3.

### N5. `ext_cross` accordance omits the shared-axis difference stated on the base page

`rstsr-core/src/tensor/ext_linalg/cross.rs:87-90` lists the NumPy signature but not the caller-relevant difference that NumPy supports independent input/output axes while RSTSR accepts one shared axis. The base page states this clearly at `rstsr-core/src/tensor/linalg/cross.rs:129-132`.

**Fix direction:** add that same concise qualification to the `ext_cross` NumPy accordance entry. No additional external citation is needed.

### N6. The BLAS accordance entry for `matmul_from` is not linked

`rstsr-core/src/tensor/linalg/matmul.rs:226-230` names `GEMM`/`GEMV` in accordance but provides no inline external link, unlike the other touched external accordance entries.

**Fix direction:** make the `GEMM`/`GEMV` label an inline link to the appropriate Netlib BLAS documentation or a suitable BLAS reference landing page. Retain the exact update formula.

## Checks that passed

- **Concise O1/O2 migrations:** `repeat`, `roll`, `trace`, and `tile` each now have one canonical presentation. The accepted forms and their behavior differences remain discoverable, Parameters no longer repeat a second gallery, and the remaining examples teach flattened order, axis behavior, shifted diagonals, or rank promotion. Apart from the U15 consistency issue on `tile`, these are good exemplars of the intended reduction.
- **Simple manipulation anchors:** `transpose`, `expand_dims`, `flip`, `squeeze`, and `moveaxis` use parameter-local O1 inventories without dropping `None`, `()`, integer, or collection forms. The removed negative-index and per-spelling snippets were genuinely syntax-only. The remaining multi-axis and `None`-versus-`()` examples teach useful distinctions.
- **`asarray` O3/O5 substance:** the table remains grouped by owned, view, and mutable-view results and includes raw, scalar, tensor, device, shape, and layout forms. The examples retain row/column layout behavior, mutable aliasing, custom-layout views, scalar creation, and K/C/F conversion. This is comprehensive representative coverage rather than a syntax-per-signature gallery. M4 concerns the missing accordance/notice polish, not a request to expand the examples.
- **`reshape` O5 substance:** separate ownership contracts, the cloning table, compile-fail transcript, working alternative, paired-order examples, and layout-compatible cloning cases remain. The necessary changes are the M1 contradiction and M3 per-mode gaps on related full-tier pages, not wholesale shortening.
- **Behavior-heavy examples retained:** `broadcast_arrays` keeps ownership/view and per-order broadcasting cases; `to_broadcast` keeps per-order behavior and compile-error guidance; `to_contig`/`to_prefer` keep the useful singleton-stride and padded-layout distinctions; `to_layout` has a clear paired-order shape-changing example. The removed duplicate tables/lists did not erase these teaching examples.
- **Progressive disclosure and result detail:** common calls generally precede advanced ownership, layout, and efficiency material. Returns sections name local ownership/layout/dtype contracts without inventing separate result-field inventories. The `tensordot` pair-order example is behavior-relevant and worth retaining.
- **`ext_` warnings and variants:** all five extension anchors have the required Type Promotion Extension warning in the correct position. Base and extension pages cross-list one another. `ext_matmul` is the strongest complete extension exemplar, with concise local shape rules and paired-order examples.
- **Headings, links, and module additions:** new Call forms, Parameters, Returns, Panics, Examples, Elaborated examples, and See also headings use the expected sentence case. The new manipulation and extension module/export headers are concise and accurate. Apart from the noted accordance gaps, external references use the established inline-link style.
- **Dash check:** no em dash or en dash was added by the C1 diff.

## Overall style verdict

**Revision needed. No Critical issue, but the group is not ready for a `done`/commit verdict while M1-M5 remain.** The adaptive migration is substantially successful: duplicate syntax galleries are shorter, the key O2/O3/O5 pages retain their useful teaching material, and the group is more coherent than the base. The remaining work is bounded rather than a broad rewrite: repair one central `reshape` contradiction, restore two local extension overload inventories, close the per-mode example gaps, add `asarray` accordance, and settle U15 in canonical policy with consistent application. The Minor fixes then align the tracker, module floors, simple-anchor pattern labels, and remaining accordance details with that result.

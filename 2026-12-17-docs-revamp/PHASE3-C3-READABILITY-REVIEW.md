# Phase 3 C3 readability review

Scope: the complete C3 diff at base `1f5c49fc` plus the current uncommitted changes, including all changed core source documentation, the doc_draft additions, `doc_coverage.csv`, `numpy_differences.md`, and `PHASE3-C3-NOTES.md`. The small linalg and BLAS comment-only changes were also checked. RSTSR was read-only. This was a writing-style, adaptive-overload, coverage-claim, and cross-page coherence review, not an independent numerical audit or test rerun. `git diff --check 1f5c49fc` passes.

Policy references below are `rstsr-agents/skills/api-doc-conventions/SKILL.md` and `references/overload-patterns.md`.

## Critical

None.

## Major

### M1. Module headers cannot stand in for the undocumented public reduction and operator functions

The C3 notes U1/U2 and tracker row 57 extend the macro-generated trait exemption to public free functions and methods. Current policy does not. Skill §1.3 exempts macro-generated operator traits, while §9 explicitly names the `rt::` free functions and `TensorAny` methods as full-tier anchors. The exemption therefore covers `OpSumAPI`-style traits, not `rt::sum`, `rt::add`, or their methods.

The gap is substantial:

- `rstsr-core/src/tensor/reduction.rs:575-775` generates the public `sum`, `prod`, `mean`, `min`, `max`, `argmin`, `argmax`, `nanarg*`, `all`, `any`, `count_nonzero`, and `l2_norm` families without item docs. The plain anchors and all `_all`, `_axes`, `_with_args`, `_f`, and method forms have no rustdoc of their own.
- `reduction.rs:830-952` and `:2080-2278` do the same for explicit-dtype and unraveled-arg families.
- The operator survey recorded in `PHASE3-C3-SCOUT-E.md:35-48` remains current: generated operator free functions and methods still have no docs or only a generic shared paragraph. Module docs do not provide per-function accordance, dtype, panic, ownership, and order contracts.

The 150-line reduction header at `reduction.rs:1-150` illustrates why this is not a sufficient substitute. It mixes family navigation, detailed unraveled layout rules, CUDA caller-order restrictions, readback costs, order semantics, and examples, while a reader opening `rt::sum` or `rt::argmin` still gets no item contract. It is both too much for a module overview and too little for the individual API pages.

**Fix direction:** document each public family anchor in the macro template, with family-specific summary, dtype/result, order, panic, and accordance text, and generate minimal title-plus-See-also docs for its variants and methods. Do the same for operator free-function anchors and methods. Reuse shared prose through macro parameters rather than creating a second documentation generator. Move family-specific unraveled and device detail from the module header to those anchors, leaving a concise module overview. If the project instead wants module-only docs for generated functions, that requires an explicit amendment to canonical skill §§1.3 and 9, not a C3-local interpretation. Until one path is implemented, change tracker rows 57 and 63 from `done` to `partial` and keep U1/U2 open. A comprehensive campaign cannot call these surfaces done.

### M2. Five order-dependent set/tri anchors have doc_draft coverage but no visible per-mode example

Skill §4(b) requires an example for each affected mode on every full-tier page. The following pages carry the warning but show only RowMajor usage:

- `rstsr-core/src/tensor/set.rs:459-517` (`unique_counts`), `:624-678` (`unique_inverse`), and `:788-851` (`unique_all`). Tracker row 61 says all four unique anchors have per-mode examples, but only `unique_values` does.
- `rstsr-core/src/tensor/operators/op_tri.rs:335-372` (`pack_tri_with_output`) and `:769-810` (`unpack_tri_with_output`). Tracker row 96 names these as anchors, so they cannot borrow the allocating anchors' examples silently.

The set examples already exist and are string-asserted in `tests/doc_draft/sorting/test_unique_counts.rs:42-68`, `test_unique_inverse.rs:38-66`, and `test_unique_all.rs:45-106`. They were simply not copied to the docstrings. This is a presentation gap, not a request for more test coverage.

**Fix direction:** add one compact paired-order block to each of the three set pages using the existing twins. For `unique_all`, the ordinary integer fixture is preferable because it shows `indices` changing from `[0, 1, 2]` to `[0, 2, 1]` even while values and counts stay fixed. Add paired-order shape/output examples to both `_with_output` pages, doc_draft-first. Also add concise Device support and no-counterpart accordance sections to those two full pages, or explicitly reclassify them as minimal variants if that is the intended family design. Update tracker rows 61 and 96 to describe visible examples, not only test existence.

### M3. `reduce_axes` and `reduce_with_args` are left between tiers, and the notes overstate their order coverage

`rstsr-core/src/tensor/reduction.rs:1470-1508` gives `reduce_axes` a warning and a few semantics sentences, but no Parameters, Returns, Panics, example, accordance, or Device support. It also has no per-mode example despite its new (b) warning. `reduce_with_args` at `reduction.rs:1557-1581` is shorter still and has no order classification at all. This contradicts `PHASE3-C3-NOTES.md:64-65,170-172` and tracker row 57, which say both carry the (b) notice and describe them as O2-shaped.

These functions have different call forms and result kinds from `reduce_all`: one accepts `AxesIndex`, the other `ReduceArgs`, and both return tensors rather than a bare `TO`. A pointer to `reduce_all` does not make those distinctions discoverable. Conversely, their current expanded prose is more than the required minimal-variant shape without being a complete anchor.

**Fix direction:** keep `reduce_all` as the closure-contract owner, but promote `reduce_axes` and `reduce_with_args` to concise O2 full anchors. Enumerate `None`, `()`, integer, list, and argument-struct forms locally; explain the empty-axes distinction; give Returns, Panics, Device support, and accordance; and add one paired-order fold example to each. The closure details can remain on `reduce_all`. If they are intentionally minimal variants instead, reduce them to summary plus See also and record that explicit family decision, but do not mark the current intermediate pages done.

### M4. Three full overloaded anchors delegate their only canonical inventory to another page

The adaptive migration removes duplicate lists but goes too far where the remaining section contains only a pointer:

- `rstsr-core/src/tensor/reduction.rs:1113-1115`: `std_with_args` says its `VarArgs` conversions are listed on `var_with_args`.
- `rstsr-core/src/tensor/sorting.rs:442-445` and `:567-570`: `sort_custom` and `argsort_custom` send readers to `sort` and `argsort` for every accepted `SortArgs` form.

These are separate full-tier, overloaded anchors. Skill §6 requires one canonical presentation on each anchor, as the C1 review already established for the extension functions. A heading containing only a cross-reference is not a local call-form enumeration.

**Fix direction:** copy the concise O1 `Overloads:` inventory under `args` on both custom sorting pages, retaining their local comparator-reversal caveat. Put the full `VarArgs` inventory in `std_with_args`'s existing Call forms section. No new syntax-only example gallery is needed. Also add bare `AxesIndex` to the `var_with_args` inventory at `reduction.rs:989-994`; the implementation accepts it at `reduction.rs:395-399`, but the current list mentions it only inside a pair.

### M5. Device-support prose is inconsistent and, for maps, falsely exclusive

Several C3 pages omit the CPU BLAS devices even though they use the same rayon-backed implementations that the set and hand-written reduction pages correctly include. The affected sections are:

- `rstsr-core/src/tensor/sorting.rs:85-92,266-273,453-457,578-582`
- `rstsr-core/src/tensor/searching.rs:101-110`
- `rstsr-core/src/tensor/nonzero.rs:81-87`
- `rstsr-core/src/tensor/operators/op_clip.rs:451-457`
- `rstsr-core/src/tensor/operators/op_where.rs:257-262`
- `rstsr-core/src/tensor/map_elementwise.rs:334-339,465-470,626-631`

The map wording is strongest and explicitly says `DeviceCpuSerial` and `DeviceFaer` "are the only devices implementing" the closure-carrying operator. That conflicts with `rstsr-core/src/feature_rayon/auto_impl/op_with_func.rs:72-88` and with the C3 set/reduction prose, which correctly treats the rayon implementation as shared by `DeviceFaer` and the CPU BLAS crates. The other pages are incomplete rather than explicitly exclusive, but the result is inconsistent availability documentation across one batch.

`var_with_args` and `std_with_args` also have no Device support section at all: their pages go from Returns directly to Examples at `reduction.rs:1001-1013` and `:1122-1134`, despite having real CPU/CUDA/HIP and dtype availability contracts.

**Fix direction:** use the same concise availability sentence throughout: name `DeviceCpuSerial`, `DeviceFaer` plus the CPU BLAS device crates, and CUDA/HIP where implemented; name host-closure restrictions only where relevant. Remove the false "only devices" statement from all three map anchors. Add Device support to `var_with_args` and `std_with_args`, including the real/complex float-input and real-output rule already stated in Returns. Do not expand these sections with route-cost detail; one availability statement plus exceptions is enough.

## Minor

### N1. `diff` modifies the canonical (c) sentence and still overstates the `n = 0` layout rule

`rstsr-core/src/tensor/diff.rs:143-145` appends an exception to the policy sentence and says an `n = 0` copy "keeps its layout." That is true only when the input layout covers its storage. Non-covering inputs are gathered. The exception belongs in Returns, not inside the canonical notice.

**Fix direction:** restore the verbatim (c) sentence as the last prose line. In Returns at `diff.rs:165-170`, state that `n = 0` with neither side preserves the layout only for a storage-covering input and otherwise gathers visible elements in K order. Update tracker row 60's "n = 0 exception in Returns" claim only after the text actually lives there.

### N2. Two small accordance and title inconsistencies remain

- `rstsr-core/src/tensor/set.rs:521-523`: the `unique_counts` NumPy accordance entry lacks the inline link required for every signature-triple entry. Link `numpy.unique` to the same canonical NumPy page used in See also.
- `rstsr-core/src/tensor/operators/op_tri.rs:92,126,238,252,264,278` and related method summaries call the matrices "trailing" even though the page correctly says they are leading under ColMajor. Use "square matrices" in the common titles and reserve trailing/leading detail for the order paragraph.

### N3. The map anchors omit their by-value forms from Variants

`rstsr-core/src/tensor/map_elementwise.rs:375-387` discusses `mapv` under Related functions but does not list it under Variants. `mapi` at `:493-502` omits `mapvi` entirely, and `mapb` at `:680-689` omits `mapvb`. Tracker row 64 calls all three minimal variants, so the anchor variant inventories should expose them.

**Fix direction:** add `mapv`/`mapv_f`, `mapvi`/`mapvi_f`, and `mapvb`/`mapvb_f` to the corresponding Variants lists. Keep their current short Clone-specific docs; no new examples are needed.

### N4. `TensorSumBoolAPI`'s new summary promises a caller-selected result type, and its methods remain undocumented

`rstsr-core/src/tensor/reduction.rs:2282-2287` says the result type is chosen by the caller, but the trait methods at `:2293-2310` return `usize` or `Tensor<usize, ...>` and offer no result-type parameter. The trait-level paragraph is useful, but the eight public methods still have no minimal docs despite tracker row 57 saying `TensorSumBoolAPI` is documented.

**Fix direction:** retitle it as counting `true` values into `usize` results. Add standard minimal summary-plus-anchor docs to the eight methods, or add an explicit `todo` item for them rather than treating the trait paragraph as complete method coverage.

### N5. The new minimal `todo` rows are honest, but parent-only `done` rows must not become a module-floor completion claim

Tracker rows 97-99 correctly record the `DeviceCpu` alias, TensorBase accessors, and creation API traits as `todo`. Keep them open. By contrast, rows 80-81 and 86-90 are marked `done` while their notes list pending child headers. That is defensible only as a literal parent-module status, not as coverage of the named directory or module tree.

**Fix direction:** add child `todo` rows or change directory rollups to `partial`, while retaining the parent-header `done` fact in notes. The final campaign summary should state explicitly that six operator-trait child modules and the listed storage/device/format child modules remain open. `PHASE3-C3-NOTES.md:181-185` already acknowledges this; the tracker status vocabulary should make it equally visible.

### N6. `operators/searching.rs` has a stale module summary and a second call-form inventory

`rstsr-core/src/operators/searching.rs:1` says only "Searchsorted operator trait and argument types," although the module also owns `OpNonzeroAPI`. Its `SearchSortedArgs` docs at `:31-46` repeat accepted call spellings already owned by `searchsorted`, recreating the duplication that `SortArgs` avoids.

**Fix direction:** mention searching and nonzero in the module header. Reduce the type-level prose to fields, defaults, and sorter semantics, with a link to `searchsorted` for accepted spellings. This also makes tracker row 92's claim that call forms have a single owner accurate.

## Checks that passed

- **O1/O2 consolidation on the hand-written anchors:** `sort`, `argsort`, `searchsorted`, `diff`, `clip`, `where`, `var_with_args`, the cumulative pair, and `allclose` now have one visible canonical presentation. The removed galleries were largely syntax repetition. The remaining NaN, descending, sorter, prepend/append, keepdims/correction, initial-value, tolerance, and broadcasting examples teach behavior and should stay.
- **O0/O1 labels are otherwise sensible:** `nonzero`, the unique family, `isin`, and maps have no hidden tuple overload that needs a new section. The `clip` and `where` parameter-local inventories include scalar/tensor/`None` distinctions without duplicating a second list.
- **Behavior examples on the strongest pages:** `nonzero`, `allclose`, `clip`, `where`, `mapb`, `reduce_all`, `pack_tri`, and `unpack_tri` now provide useful per-mode behavior. The M2/M3 gaps are localized pages, not a reason to remove these good examples.
- **Set result-type detail:** `UniqueCounts`, `UniqueInverse`, and `UniqueAll` accurately own field layouts, tuple conversions, alignment, and the fact that hand-built values are not validated. The anchor pages link to those owners rather than recreating full field inventories.
- **Minimal hand-written variants:** the set, sorting, cumulative, map, and tri `_f`/method docs generally use the intended short title plus See-also shape. M1 concerns generated surfaces and N4 the bool-sum methods, not these completed hand-written variants.
- **Accordance and registry:** the hand-written sort/search/diff/nonzero/set/clip/where/reduction pages generally contain the expected signature triples and self-contained differences. New registry entries for nonzero, searchsorted, allclose, var/std, and cumulative scans are visible and appropriately separated from runtime follow-up questions. N2 is the remaining link-only exception.
- **Concise hand-written device detail:** the stronger set and reduction sections state availability and caller-relevant synchronization exceptions without tables of repository paths or test logs. M5 asks for consistent availability, not more prose.
- **Tracking additions:** the three new minimal `todo` rows are appropriately honest. No finding here recommends silently marking them done.
- **Small non-core edits:** the `det`, `qr`, `cho_solve`, and `solve_symmetric` comment corrections are clear and internally consistent. The linalg doc_draft cleanup does not introduce documentation-style concerns.
- **Mechanical checks:** no em dash or en dash occurs in any added diff line. `git diff --check 1f5c49fc` passes.

## Overall style verdict

**Revision needed. No Critical issue, but C3 is not ready for a `done` or comprehensive-coverage verdict while M1-M5 remain.** The hand-written overload migration is substantially successful and should be preserved: duplicate syntax galleries are shorter, the important behavior examples mostly survived, and the registry/type ownership is clearer. The largest unresolved issue is not wording polish. Public generated reduction and operator functions still lack the item docs that current policy requires, and the tracker currently turns an open interpretation into a done claim. The remaining work is bounded and concrete: decide and implement that generated-surface policy, expose the already-written set order examples, complete the custom-reduction and `_with_output` pages, restore local overload inventories, and align device availability. The new minimal `todo` rows and pending module floors must remain visible as open work.

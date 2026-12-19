# Phase 3 C2 readability review

Scope: the complete C2 diff at base `6bec0214` plus the current uncommitted changes, including every changed source doc file, the two doc_draft files, `doc_coverage.csv`, `numpy_differences.md`, and the C2 coverage/uncertainty notes. RSTSR was read-only. This was a writing-style, adaptive-overload, and cross-page coherence review, not an independent numerical audit or test rerun. `git diff --check 6bec0214` passes.

Policy references below are `rstsr-agents/skills/api-doc-conventions/SKILL.md` and `references/overload-patterns.md`.

## Critical

None.

## Major

### M1. `index_put` lacks the mandatory API-accordance content

`rstsr-core/src/tensor/adv_indexing.rs:1587-1590` has a `# Notes of API accordance` section containing only the RSTSR signature. The function has an obvious NumPy advanced-assignment counterpart, and the page already documents order-specific broadcasting and duplicate-write behavior. The registry explicitly treats `index_put` as a derived setter with the array-valued assignment differences (`rstsr-core/tests/tracking/numpy_differences.md:510-515,605-609`). Omitting the NumPy/Array-API entries and their differences leaves the docs.rs page non-self-contained and does not satisfy skill §7, despite the module's `done` row at `doc_coverage.csv:54`.

**Fix direction:** add linked Array-API and NumPy `x[indices] = value` entries before the RSTSR entry. State locally that RSTSR requires the post-broadcast value shape to equal the selection shape without NumPy's rank-adding leading-unit normalization, that lower-rank alignment follows device order, and that the last repeated index wins. Link the sanctioned GitHub registry blob once, as `assign` and `array_index_assign` already do. No new example gallery is needed; the existing common, per-order, and duplicate examples are sufficient.

### M2. Materially reworked conversion anchors still omit the required order classification

Skill §4 requires every full-tier function to use exactly one of the (a), (b), or (c) forms. Several C2-reworked ownership/device anchors have no such statement:

- `rstsr-core/src/tensor/device_conversion.rs:11-33,43-106`: all three `TensorDeviceChangeAPI` forms. This is especially visible because layout preservation and default-order identity are discussed without saying which policy order form applies. The tracker explicitly classifies this module as O5/O2 and `done` at `doc_coverage.csv:72`.
- `rstsr-core/src/tensor/ownership_conversion.rs:164-201`: `into_owned_keep_layout` and `into_shared_keep_layout`, whose copy/layout prose was rewritten without the order statement used by the neighboring anchors.
- `rstsr-core/src/tensor/ownership_conversion.rs:550-559`: `into_raw`, whose move/gather contract was rewritten; `into_vec` has the (a) statement, but this twin does not.
- `rstsr-core/src/tensor/pack_array.rs:142-150,197-200,223-230,265-267`: the pack/unpack method pair and their fallible twins. At least the panicking anchors need the classification while their module is marked full/`done` at `doc_coverage.csv:74`.

**Fix direction:** add the exact (a) sentence to the keep-layout, raw-extraction, and pack/unpack anchors if their confirmed behavior is device-order independent. On `TensorDeviceChangeAPI`, state the applicable policy form explicitly for each form; account for same-family layout preservation versus newly allocated cross-family results rather than inferring (a) from value preservation alone. If the actual cross-device behavior is (b), add the required per-mode examples. Keep the fallible variants minimal. Update the tracker notes to record the chosen classifications.

## Minor

### N1. The array-index boolean example contradicts the new zero-size-mask contract

`rstsr-core/src/tensor/array_indexing.rs:736-741` says mask axes “must match those axes exactly,” but Parameters at `:674-677`, Panics at `:821-825`, and `array_indexer.rs:36-40` correctly allow either the indexed extent or zero. This is a localized leftover inside an otherwise strong O4 example set.

**Fix direction:** change the elaborated-example sentence to “each mask axis must equal the indexed axis size or be zero.” Retain the example itself; it teaches mask rank and count-axis placement, not redundant syntax.

### N2. `index_put` omits the documented `None` rejection claimed by the C2 notes

`rstsr-core/src/tensor/adv_indexing.rs:1502-1516` lists the accepted `indices` forms but, unlike `index_select` and `take`, never says that `None` is rejected. Its Panics section at `:1591-1595` also omits that failure. `PHASE3-C2-NOTES.md:76-77` explicitly groups `index_put` with the other two functions for this contract.

**Fix direction:** add the concise sentence “`None` is not an accepted form (it panics); `Some(n)` is a single index” under `indices`, and include `indices is None` in Panics, matching `index_select`. Alternatively, if the notes are wrong, correct the notes instead; the source currently routes all three through `AxesIndex` in the same way.

### N3. `change_device` summaries promise representation preservation that the page itself qualifies away

`rstsr-core/src/tensor/device_conversion.rs:43` and `:58` say “keeping its representation kind,” while the detailed text at `:16-18` and `:60-63` says a cross-family transfer returns an owned target buffer rather than the input representation kind. The detail is useful; the summary is misleading in precisely the cross-device case the page is meant to explain.

**Fix direction:** retitle both forms as “Changes the device using the device pair's result representation” (and “...(fallible)”), leaving the fuller same-family/cross-family explanation intact.

### N4. The mirror device trait's six public methods remain undocumented

`rstsr-core/src/tensor/device_conversion.rs:147-166` gives no summary or See also link on any `TensorChangeFromDevice` method, although the corresponding `TensorDeviceChangeAPI` methods now have the intended minimal/full split. The trait-level sentence at `:136` does not document the individual variants, and `PHASE3-C2-NOTES.md:153-154` overstates this as a “documented mirror.”

**Fix direction:** add the standard summary plus `See also [`TensorDeviceChangeAPI::<method>`]` to each of the six methods, without copying the main trait's paragraphs. No implementation claim is needed for this currently unimplemented mirror.

### N5. `ArrayIndexArgs` repeats the O4 outer-container inventory outside its canonical home

The anchor correctly owns outer containers in `# Call forms` at `rstsr-core/src/tensor/array_indexing.rs:645-657`, but the same inventory is repeated in the module header at `rstsr-core/src/tensor/array_indexer.rs:9-14` and again, in more detail, on `ArrayIndexArgs` at `:50-68`. C2 adds `Vec<ArrayIndexer<B>>` and `()` to both type-side copies. This recreates the multi-inventory drift that the O4 migration is intended to remove, even though the old anchor table/list duplication is gone.

**Fix direction:** keep the anchor's Call forms as canonical. Reduce the module header to a one-sentence role summary, and let the type describe its `indexers` field and link to `array_index` for accepted call forms rather than maintaining another complete list. Keep the useful list-versus-tuple and `None`-versus-`()` warning exactly once, with the canonical forms.

### N6. `to_owned`'s title still says it clones only visible elements

`rstsr-core/src/tensor/ownership_conversion.rs:338-343` now correctly explains that a storage-covering layout clones the whole buffer, while only the non-covering case gathers visible elements. The title “Clone the visible elements” still asserts the narrower old contract.

**Fix direction:** use “Clone the tensor into a new owned tensor” or “Create an independent owned copy of the tensor.” Preserve the new body, which carries the necessary distinction clearly.

### N7. A touched registry entry retains a link to the wrong GitHub repository

`rstsr-core/tests/tracking/numpy_differences.md:758` links `order_semantics` under `RESTGroup/rstsr-core`, but that source file lives in `RESTGroup/rstsr`. C2 edits the surrounding gathering entry, so this dead navigation link is worth correcting with the registry update rather than leaving a broken evidence trail.

**Fix direction:** replace the URL with `https://github.com/RESTGroup/rstsr/blob/main/rstsr-core/src/docs/order_semantics.md`.

## Checks that passed

- **Basic indexing O4:** `src/docs/basic_indexing.md:34-67` now has one outer-container presentation and one per-axis indexer table. The removed Overload List was a syntax gallery; the retained range, reversal, new-axis, ellipsis, view, mutable-write, runtime-index, and compile-error examples teach distinct behavior. No further shortening is warranted merely for length.
- **Array indexing O4/O5:** `array_indexing.rs:645-679` and `:1025-1052` enumerate every outer form, including `()`, exactly once on each anchor. The assignment page links the gather's per-axis kinds instead of copying that table. Ownership, mutation, broadcasting, and result differences remain in their owning sections.
- **Behavior-heavy examples survived gallery removal:** host-list versus tuple behavior, mixed basic/advanced indexers, masks, broadcast-dimension placement, paired-order placement, duplicate-write winners, and basic-versus-array assignment normalization all remain. These are necessary advanced-indexing details, not taste-only expansion targets. N1 is only a contract wording correction.
- **Other overload migrations:** `diagonal`, `index_select`, `take`, `bool_select`, the along-axis pair, `index_put`, `axes_iter`, and `assign` each have one local adaptive presentation. The removed syntax-only snippets did not erase accepted forms or behavioral examples.
- **Order behavior on indexing and iterators:** the four allocation-only gather anchors use the exact 4(c) sentence; order-dependent gather/scatter pages carry the warning and substantive per-mode examples; `iter` gained the required ColMajor behavior; `axes_iter` clearly distinguishes process-wide traversal default from device order. The corresponding order-semantics narrowing at `order_semantics.md:78-92` is consistent with the anchor prose.
- **Ownership progressive disclosure:** common view/owned/shared calls precede coverage, move-versus-gather, TensorArc detachment, raw-buffer, pointer, and trait detail. Returns sections name result ownership without inventing redundant field inventories. Apart from M2/N6, the revised move/copy explanation is clearer and more precise than the base.
- **Device result detail:** the trait distinguishes `Repr`, `ReprTo`, and always-owned `into_device`, with the device pair owning transfer mechanics. Repeating the short local method contract is useful; it should not be replaced by a bare status table. M2/N3/N4 concern classification, wording, and the undocumented mirror, not a request to remove this detail.
- **Minimal docs and Safety:** the new iterator/view/assignment variant docs are concise and point to their anchors. `index_uncheck` and `index_mut_uncheck` now expose their Safety obligations, checked host-vec downstream behavior, and wrong-element risk. The lifetime discussion on iterators is visible where callers need it.
- **Registry and accordance generally:** corrected NumPy indexing URLs, new `diagonal` Array-API accordance, inline scalar/0-d and advanced-assignment differences, and sanctioned registry blob links follow the C1 pattern. M1 and N7 are localized exceptions.
- **Module and tracker floors:** all touched source modules have concise `//!` headers. The 15 C2 tracker rows consistently use batch `P3-C2`, and the adaptive labels otherwise match the visible presentations. The C2 notes' U/R items appropriately separate uncertain/runtime findings from authored contracts.
- **Dash check:** no em dash or en dash was added by the C2 diff.

## Overall style verdict

**Revision needed. No Critical issue, but the group is not ready for a `done`/commit verdict while M1-M2 remain.** The central O4 consolidation is successful and should be preserved: duplicate table/list galleries disappeared from the anchors while the advanced indexing contract and behavior examples became more precise. The remaining work is bounded: complete `index_put` accordance, settle the missing conversion order classifications, then apply the localized mask, `None`, mirror-method, wording, inventory, and link fixes. No broad rewrite or removal of necessary advanced-indexing detail is recommended.

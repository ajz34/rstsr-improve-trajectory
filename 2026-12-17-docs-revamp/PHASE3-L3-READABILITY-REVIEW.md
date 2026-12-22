# Phase 3 L3 readability review

Scope: all eleven new matrix-function anchors, `MatrixFunctionResult`, the generated trait and `_f` docs, the five new module headers, and the two bounded facade corrections at base `9b967262` plus the current uncommitted changes. RSTSR was read-only. This was a writing-style and coherence review, not an independent numerical audit or test rerun. The writer's recorded validation is 402 doc_draft tests, 70 integration tests, 108 doctests, 14 facade linalg cheat-sheet tests, 12 core cheat-sheet tests, and clean targeted rustdoc, formatting, and diff checks.

## Critical

None.

## Major

### M1. `MatrixFunctionResult` says its arms always differ in dtype, then documents the opposite for complex input

`rstsr-linalg-traits/src/traits_def.rs:1411-1415` states without qualification that the two arms differ in dtype. For a complex input, both payload types are the input's complex tensor type and only the `Complex` arm is reachable, as the same document correctly explains at `traits_def.rs:1434-1435` and `traits_def.rs:1456-1457`. The variant summaries at `traits_def.rs:1470-1475` also describe `Real` as carrying "the real dtype of the input" and `Complex` as carrying its "complex counterpart dtype," which does not describe the complex-input instantiation clearly.

This is a central result-contract contradiction on the type that owns the shared detail. The four anchors consistently say that complex input always produces `Complex`, so the defect is localized to the enum documentation rather than a family-wide disagreement.

**Fix direction:** qualify the opening dtype rule by input dtype. For example: "For real input, `Real` carries the input dtype and `Complex` carries its complex counterpart. For complex input, both payload types have the input dtype and only `Complex` is produced." Adjust the two variant summaries with the same qualification. Retain the later conversion discussion; it correctly explains why the conversion methods exist only for real-input results.

## Minor

### N1. The prelude header names `ExpmAPI` as an export example, but that trait is absent from the export list

`rstsr-linalg-traits/src/prelude.rs:4` gives `ExpmAPI` as an example of the traits exported by `rstsr_traits`. The actual list at `prelude.rs:10-16` omits `ExpmAPI`, although it exports the other dispatch traits. A reader following the new module header would therefore try a name that this surface does not provide.

**Fix direction:** in this documentation-only package, replace `ExpmAPI` in the example with an actually exported trait such as `CosmAPI` or `SinmAPI`. Adding the missing public export is a separate API change and is not required to repair the module floor.

## Checks that passed

- **Shared family pattern and O0:** all eleven anchors have one semantic form and correctly avoid a separate overload section. The plain-tensor families use `name(a)`; `fractional_matrix_power` and `funm` make their tuple calls explicit. The four Rust argument representations are described as representations of the same operation, not promoted to semantic overloads. There are no duplicate call-form tables or legacy overload lists.
- **Generated variants:** the eleven dispatch traits and `_f` functions use the same title-plus-anchor minimal documentation as L1 and L2. The panic anchors consistently close their failure sections with the matching fallible pointer.
- **Order behavior and per-mode examples:** every anchor carries the warning, states the matrix-axis consequence locally, links `order_semantics`, and includes a visible paired RowMajor/ColMajor stack example. The examples expose changed axis placement or slicing, not merely a changed device setting.
- **Progressive disclosure and examples:** common calls appear before advanced numerical material. The examples teach useful result or dtype behavior, and the longer numerical notes remain after the examples. Repetition across sine, cosine, tangent, and their hyperbolic counterparts is proportionate to their shared call, ownership, device, and order contracts; the family-specific formulas, identities, and failure conditions remain visible. No uniform shortening pass is warranted.
- **Result detail ownership:** the four enum-returning anchors retain their local branch or closure contracts and link `MatrixFunctionResult` for the shared arm, whole-stack, conversion, and matching rules. Their short Returns paragraphs do not reproduce a field-by-field inventory. Apart from M1, the anchor and type descriptions are coherent.
- **Device and failure prose:** availability is direct and concise, with CPU BLAS implementation and compile-time absence on Faer/CUDA/HIP distinguished from runtime failures. Panics sections avoid error-message transcription and keep shared driver failures brief.
- **Headings, links, and accordance:** section order and sentence-case headings are consistent. SciPy accordance entries use inline links, name only applicable counterparts, and keep differences self-contained. The related-function and variant lists follow the established L1/L2 pattern. No em dash or en dash occurs in the eleven new anchors.
- **Module floors:** the crate root, developer modules, and prelude modules otherwise provide brief, accurate purpose statements without turning module floors into full user guides.
- **Facade cheat-sheet triad:** `rstsr/src/docs/cheatsheet_linalg.md:58` uses SciPy's correct `mode="full"` spelling while retaining the exact RSTSR call. `rstsr/tests/cheatsheet_linalg.rs:118-128` defines `qr_complete` with that same call and checks complete-QR shapes and invariants. `rstsr/tests/cheatsheet/parity.py:145-146` uses the same stable id and SciPy mode. The explanatory sentence at `cheatsheet_linalg.md:62-63` clearly distinguishes SciPy's `full` spelling from NumPy/Array-API `complete` and RSTSR's `QrMode::Complete`.
- **Facade extension note:** `rstsr/src/docs/array_api_standard_extension.md:66-70` makes the `ldl`/`solve_symmetric` ownership of `Xhetrf` and `Xhetrs` clear in one bounded edit, without adding a device matrix or implementation inventory.

## Overall style verdict

**Revision needed for one localized Major result-type contradiction; otherwise strong, cohesive, and consistent with the finalized L1/L2 style.** The eleven pages form one clear O0 family, preserve per-mode teaching examples, keep repetition proportionate, and delegate shared result behavior effectively. Correct the complex-input dtype wording on `MatrixFunctionResult` and the single nonexistent prelude example. No broad rewrite of the anchors or facade edits is needed.

## Delta re-review

Both findings are resolved in the current uncommitted changes:

- **M1 resolved:** `traits_def.rs:1414-1417` now scopes the different-dtype rule to real input and states that complex input gives both payload types the input dtype and produces only `Complex`. The `Real` variant at `traits_def.rs:1472-1474` now says it is never produced for complex input, and the `Complex` variant at `traits_def.rs:1476-1479` distinguishes the real-input counterpart dtype from the complex-input dtype. This is consistent with the conversion text at `traits_def.rs:1449-1459` and all four anchors.
- **N1 resolved:** `prelude.rs:4` now uses `SVDAPI`, which is present in the `rstsr_traits` export list at `prelude.rs:15`. The header no longer names an unavailable trait.
- **Immediate regression check:** the edits are localized doc comments. They introduce no new contradiction, repetition, heading problem, or unclear qualification. The surrounding whole-stack, conversion, and non-exhaustive matching contracts remain intact.

**Delta verdict: PASS. No Critical or Major readability blocker remains, and no new Minor finding is required.** The reported gates remain 402 doc_draft tests, 70 integration tests, 108 doctests, and green facade checks; this targeted read-only re-review did not rerun them.

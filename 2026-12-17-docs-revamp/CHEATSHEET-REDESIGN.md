# NumPy/SciPy cheatsheet redesign brief

Status: **implementation direction approved by the maintainer, 2026-12-17**. No book rewrite has occurred.
Completed core and linalg inventory artifacts are stored under `cheatsheet-inventory/`.

G1 implementation is complete, but formal G1 acceptance remains a separate pending gate.
Approval or rejection of this brief must not be recorded as G1 acceptance.

## 1. Purpose

Rebuild the book's NumPy cheatsheet as an xtensor-like quick reference with broad function coverage and terse cells.
Help users find RSTSR spellings, recognize important differences, and follow links to detailed documentation.

The book quick reference and the canonical rustdoc test/parity triad are different document types.
The book is not a lightweight-parity document, and it must not become a second prose API reference.
Canonical rustdoc artifacts may provide useful examples and links, but they are not the book's source-of-truth contract.

## 2. Current state and presentation inputs

The design scout measured the current book page at 519 lines, 19 tables, 14 code fences, and 6 listing anchors.
Its organization and repeated detail make the quick-reference path difficult to scan.

Useful presentation inputs:

- [xtensor's NumPy comparison](https://xtensor.readthedocs.io/en/latest/numpy.html)
  contributes broad quick-reference organization, grouped tables, and exact-call cells.
- [NumSharp](https://github.com/SciSharp/NumSharp) contributes concise syntax facts,
  separation of presence, behavior, and backend concerns, and links to detailed coverage.

These are presentation references, not sources for RSTSR semantic claims.
RSTSR behavior still requires repository documentation, tests, inventories, or reference evidence.

## 3. Book format and organization

### Coverage and cells

- Make the cheatsheet as comprehensive as useful. There is no fixed row limit.
- Prefer the columns **NumPy/SciPy | RSTSR | Status/caveat**, with the third cell used only when helpful.
- Use terse, exact-call cells. Add a short caveat only when it clarifies a meaningful difference.
- Link to API documentation for detailed semantics instead of expanding cells into tutorials.
- Do not require a status or caveat on every row.
- Give distinct functions distinct rows: `zeros` and `ones` separately, and `fromfunction` and `frombuffer` separately.
- When a call or status needs wrapping and is naturally separable, use `<br/>` or another working line separator.
- For `fromfunction`, show a useful composition such as `arange`/`into_shape`/`mapv`, subject to semantic verification.
  For `frombuffer`, show `asarray((buf, shape, &device))`, also subject to semantic verification. Do not use a shared
  missing-function row or a `not available` claim for these useful equivalents.
- Include `tensor_from_nested!`, but guide users to limit its use unless very necessary. It is not the preferred general constructor.

### Table of contents and groups

Put a table of contents at the top and use flexible groups and subgroups. There is no fixed group count.
Initial candidate areas include:

1. Creation
2. Indexing & assignment
3. Shape/layout/broadcasting
4. Elementwise math & reductions
5. Joining/sorting/searching
6. Dense linear algebra
7. Conditional extras/boundaries

These candidates are starting points, not a prescribed taxonomy. Put optional `sci`, `dlpack`, and similar surfaces in a
miscellaneous special group. Give `einsum` its own separate concise group.

### Introductory content

Keep a short assumptions block linking installation, ownership, order, conventions, and API documentation.

Limit the introduction to three surprises for NumPy users:

1. RSTSR uses tuple-based overloading for many calls.
2. `%` performs matrix multiplication; `rem` performs remainder.
3. Ownership, layout, and device can change validity, cost, or result behavior.

## 4. Status and device-coverage model

Short text status is optional. Where it improves scanning, possible labels include:

- `direct` for an available correspondence that needs no caveat;
- `different` for an important spelling or behavioral difference;
- `conditional` for a feature, backend, layout, dtype, or other condition;
- `not available` when no supported equivalent is established;
- `RSTSR extra` for a useful RSTSR operation without a selected reference counterpart.

Do not create a coverage dashboard or force rows into a uniform status scheme.

Do not use a global DeviceFaer/backend presentation. If a group or subgroup is implemented on all devices, say nothing about
device coverage. Otherwise, use only a short group/subgroup footnote or content note saying coverage is some/mixed, with details
left to API docs. Do not add per-row backend tags or backend columns.

Record reference versions used for inventory consistency and semantic spot-checks in the internal artifacts.
Export presence alone is not semantic support.

## 5. Relationship to canonical artifacts

Select book content according to quick-reference usefulness, not as a canonical-rustdoc subset.
Canonical cheatsheet pages, tests, and parity blocks may be useful references, but book rows need not originate there.

There is no requirement to add a canonical Markdown row, Rust test, or Python parity block before adding a book row.
No per-row test evidence is required for book publication. If canonical artifacts are independently changed, their owning
conventions apply to that separate work.

Do not create semantic claims without any supporting evidence. Use the internal inventory, API documentation, targeted source
or test inspection, and semantic spot-checks to establish the selected statements. Do not generate MDX initially;
authored organization and concise caveats are part of this design.

## 6. Internal inventory and evidence aids

Build a complete mechanical export inventory and NumPy/SciPy idiom map before comprehensive implementation.
Keep raw inventories and evidence tables in this trajectory task, not in public prose.

The inventory may use these internal evidence levels:

| Level | Internal meaning |
| --- | --- |
| E0 | Export or symbol presence |
| E1 | Documented behavior |
| E2 | RSTSR test evidence |
| E3 | Python reference or conformance evidence |
| E4 | Backend-specific test evidence |

These labels are internal aids only. Readers must not see E0-E4 labels or evidence badges in the book.
The levels identify available evidence, not automatic subsumption. E0 never proves semantic equivalence.
Record backend and conditions with E4 rather than generalizing it to all devices.

The two read-only inventory agents produced core and linalg evidence artifacts under `cheatsheet-inventory/`.
Their output supports organization, selection, consistency checks, and review. The complete grouped outline is its next use.

## 7. Existing content and listings

The maintainer permits old tables, prose, fences, listing anchors, and extension rows to be freely adapted or replaced for
the new table-first page. Reuse accurate content when useful, link detailed behavior to API documentation, and prioritize a
coherent quick reference over preserving the old structure. Agents may handle extraction, deduplication, cell normalization,
and replacement mechanics within the approved direction.

## 8. Staged execution and gates

### Stage A: complete grouped outline

- Build a complete grouped outline from the 165 core and 38 linalg family maps.
- Put the TOC at the top and use flexible groups and subgroups.
- Include the miscellaneous special group for optional surfaces and the separate concise `einsum` group.
- Apply the approved device-coverage notes, optional statuses, distinct-row rules, and `tensor_from_nested!` guidance.
- Keep raw inventories and E0-E4 labels in the internal artifacts.

The implementation direction and Creation style are approved. The outline turns the family maps into the implementation plan;
it is not a row-budget or per-row-evidence exercise.

### Stage B: comprehensive bilingual implementation

- Apply the accepted style across the complete TOC, with broad useful function coverage.
- Work group by group while retaining flexible subgroups and cross-links.
- Implement the English and zh-hans pages together.
- Use inventory consistency checks and semantic spot-checks rather than per-row parity work.

### Stage C: grouped review, delta, and validation

- Obtain independent grouped semantic and readability review.
- Apply the resulting delta edits without expanding into per-row parity work.
- Check semantic fidelity, translation parity, useful coverage, and duplication of API detail.
- Run the required bilingual build and other documentation checks.

Stop and correct the presentation if cells expand into prose documentation or the organization stops supporting quick lookup.

## 9. Approved maintainer decisions

The maintainer approved:

1. A miscellaneous special group for optional `sci`/`dlpack`/similar surfaces, plus a separate concise `einsum` group.
2. No global backend presentation; silent all-device coverage and short some/mixed group notes otherwise, without per-row
   backend tags or columns.
3. Inclusion of `tensor_from_nested!` with guidance to limit its use unless very necessary.
4. Optional concise status text, working line separators, distinct rows for distinct functions, and useful verified equivalents
   for `fromfunction` and `frombuffer`.
5. Freedom to adapt or replace old tables, prose, fences, listing anchors, and extension rows for the table-first page.

Agents may organize the family maps and handle extraction, deduplication, and cell normalization. They may not turn the
internal evidence system into a public badge or parity contract.

## 10. Validation and non-goals

For the book work, require inventory consistency checks, semantic spot-checks, English and zh-hans parity,
independent semantic and readability review, and a passing bilingual book build. Check links,
group coverage notes, organization, and coverage against the complete grouped outline.

No per-row Rust test or Python parity evidence is required for publication. Validation is based on the inventory,
spot-checks, i18n/build checks, and review.

Non-goals:

- no second prose API reference;
- no coverage dashboard;
- no new parity harness;
- no initial MDX generation pipeline;
- no public evidence labels or badges;
- no claim that export presence establishes semantic support;
- no comprehensive implementation before the complete grouped outline.

## 11. Immediate next action

G1 acceptance remains separately pending. For the redesign, build the complete grouped outline from the 165 core and 38
linalg family maps, then implement comprehensively in English and zh-hans, obtain independent grouped review, apply delta
edits, and run validation. The implementation direction is approved; no book rewrite has occurred yet.

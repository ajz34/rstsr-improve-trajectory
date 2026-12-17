# NumPy/SciPy cheatsheet redesign brief

Status: **revised from the maintainer's direct corrections, 2026-12-17**. No book rewrite is authorized yet.
Two read-only inventory agents have been asked to produce core and linalg evidence artifacts under `cheatsheet-inventory/`.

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

### Table of contents and groups

Provide a table of contents and use flexible groups and subgroups. There is no fixed group count.
Initial candidate areas include:

1. Creation
2. Indexing & assignment
3. Shape/layout/broadcasting
4. Elementwise math & reductions
5. Joining/sorting/searching
6. Dense linear algebra
7. Conditional extras/boundaries

These candidates are starting points, not a prescribed taxonomy. Grouping and TOC structure remain subject to approval.

### Introductory content

Keep a short assumptions block naming the presentation baseline and linking installation, ownership, order, and API documentation.

Limit the introduction to three surprises for NumPy users:

1. RSTSR uses tuple-based overloading for many calls.
2. `%` performs matrix multiplication; `rem` performs remainder.
3. Ownership, layout, and device can change validity, cost, or result behavior.

## 4. Status and baseline model

Short text status is optional. Where it improves scanning, possible labels include:

- `direct` for an available correspondence that needs no caveat;
- `different` for an important spelling or behavioral difference;
- `conditional` for a feature, backend, layout, dtype, or other condition;
- `not available` when no supported equivalent is established;
- `RSTSR extra` for a useful RSTSR operation without a selected reference counterpart.

Use compact feature or backend tags where needed. Do not create a coverage dashboard or force rows into a uniform status scheme.
The proposed presentation baseline is **DeviceFaer + linalg + row-major**. The maintainer should decide its final wording and whether
BLAS, CUDA, HIP, and other optional cases receive tagged cells, separate rows, or omission.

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

The two read-only inventory agents are producing core and linalg evidence artifacts under `cheatsheet-inventory/`.
Their output supports organization, selection, consistency checks, and review; it does not authorize a book rewrite.

## 7. Existing content and listings

The current page's 19 tables, prose, 14 fences, and 6 listing anchors need an explicit disposition during design approval.
Default to the following:

- Reuse accurate content when it fits the quick-reference format.
- Link detailed call and behavior material to API documentation.
- Preserve a listing when it teaches an important difference or remains useful executable documentation.
- Do not silently discard an existing example whose behavior is not represented elsewhere.

The maintainer decides how much old prose and which listings remain. Agents may handle extraction, deduplication,
cell normalization, and mock mechanics without making that editorial decision.

## 8. Staged execution and gates

### Stage A: inventory, organization, and style mock

- Complete the core and linalg inventory artifacts.
- Propose the TOC, groups, and subgroups from the inventory.
- Prepare one Creation style mock with terse cells and optional status/caveat usage.
- Inventory, organization, and mock preparation may proceed in parallel after this brief is approved.
- Keep these outputs in the trajectory task for review.

**Gate A:** the maintainer approves or amends the organization, presentation baseline, status style,
`tensor_from_nested!` treatment, and old-content/listing approach. The mock demonstrates style only;
it is not a coverage target or a template for limiting the page.

### Stage B: comprehensive implementation by groups

- Apply the accepted style across the approved TOC, with broad useful function coverage.
- Work group by group while retaining flexible subgroups and cross-links.
- Use inventory consistency checks and semantic spot-checks rather than per-row parity work.
- Review the groups for semantic fidelity, translation parity, useful coverage, and duplication of API detail.
- Run the required bilingual build and other documentation checks.

Stop and correct the presentation if cells expand into prose documentation or the organization stops supporting quick lookup.

## 9. Maintainer decisions requested

Approve or amend:

1. Grouping, subgroups, and TOC organization.
2. Presentation baseline and optional-backend treatment.
3. The status and presentation of `tensor_from_nested!`.
4. Concise optional status/caveat style.
5. Old-content disposition and retention of existing listing anchors.

Agents may propose grouping and handle extraction, deduplication, cell normalization, and mock mechanics.
They may not turn the internal evidence system into a public badge or parity contract.

## 10. Validation and non-goals

For the book work, require inventory consistency checks, semantic spot-checks, English and zh-hans parity,
independent semantic and readability review, and a passing bilingual book build. Check links, baseline tags,
organization, and coverage against the approved TOC.

No per-row Rust test or Python parity evidence is required for publication. Validation is based on the inventory,
spot-checks, i18n/build checks, and review.

Non-goals:

- no second prose API reference;
- no coverage dashboard;
- no new parity harness;
- no initial MDX generation pipeline;
- no public evidence labels or badges;
- no claim that export presence establishes semantic support;
- no comprehensive implementation before the organization and style-mock gate.

## 11. Immediate next action

The maintainer should review this revised brief and decide the items in §9 while G1 acceptance remains separately pending.
The existing read-only core and linalg inventory work may finish its evidence artifacts.
Next are TOC/grouping and the Creation style mock for approval, followed by comprehensive implementation by groups.
No book rewrite is authorized yet.

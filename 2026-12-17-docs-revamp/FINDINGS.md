# Findings from the first documentation-harness attempt

## Scope and evidence

The review compared old branch `261216/docs-revamp` (`3db63496`) with its
merge-base `00977b77`. The four task commits changed 102 files and added 29,522
lines. This new task deliberately starts instead from `1034c73e`, the fetched
`origin/main` on 2026-12-17.

The complete external comparison is in
[REVIEW-EXTERNAL-PATTERNS.md](../2026-12-16-doc-harness-research/REVIEW-EXTERNAL-PATTERNS.md).
The original research and accepted decisions are in
[SYNTHESIS.md](../2026-12-16-doc-harness-research/SYNTHESIS.md) and
[GRILL-OUTCOME.md](../2026-12-16-doc-harness-research/GRILL-OUTCOME.md).

## What is worth preserving

- The stale device/API corrections are useful raw material.
- Including authored Markdown from the macro-generated linalg functions fills
  a real rustdoc gap.
- Full panic-version anchors and minimal `_f`/trait variants are the right
  structure.
- The `doc_draft` tests use real output, deterministic eigenvalues, exact output
  assertions, and residual/orthogonality checks instead of unstable eigenvector
  output.
- A checked-in capability ledger can drive concise rustdoc, book, and JSON
  projections and prevent hand-maintained mirrors.
- Deterministic generation, freshness checks, and English/zh-hans parity checks
  are useful when kept proportional.
- The first attempt correctly did not add `llms-full`, a parallel AI prose
  corpus, or an early `llms.txt`.

## Main findings

### 1. The pilot became a documentation platform

The final harness commit alone added about 25,700 lines. A 6,095-line curated
ledger and a 7,000-line generated JSON describe 99 records. A 2,749-line
validator mixes schema checks, source scanning, metadata, workflow text checks,
output parsing, and current-function expectations. This is disproportionate to
learning whether one operation family's model works.

**Direction:** restart with a compact schema, explicit exceptions, a small
renderer, and composable checks. Defer broad release and exact-text validation
until several families prove the model.

### 2. The claimed single source of truth is not single

Current Faer/KML/CUDA/Accelerate behavior is repeated in ledger data, locale
prose, ADR text, documentation skills, renderer expectations, and exact-text
tests. A legitimate capability change would require coordinated edits in many
places.

**Direction:** policy contains stable semantics only. Function/device facts
live in the ledger. Tests validate invariants and selected examples, not a full
second copy of the current documentation.

### 3. CPU BLAS verification is ambiguous in the public summary

The old facade shows CPU BLAS as `implemented | runtime-CI`, while its notes
say MKL/BLIS/AOCL/KML and Accelerate builders are compile-only. A row extracted
from rustdoc JSON can therefore overclaim verification.

**Direction:** never emit an unqualified class-level runtime claim when only
some concrete backends have runtime evidence. Use qualified text, a small
backend breakdown, or omit aggregate verification and link the detail.

### 4. The Reference frame is incomplete and the page depth does not scale

The old Reference category contains only the two-function device subtree, with
no Reference landing/API map. Six English device pages total 1,113 lines. The
Serial page spends 122 lines repeating that all nine forms are unimplemented.
Device titles do not consistently say that the pages cover only
`eigh`/`eigvalsh`.

**Direction:** create the Reference/API-map landing first. Make function-first
capability lookup primary. Device pages cover concepts and exceptions in
proportion to actual variation. Put audit evidence in one page or JSON.

### 5. API pages are well tested but repetitive

The Overloads Table, Parameters, Overload List, and repeated examples state the
same forms and ownership rules several times. `eigvalsh` repeats much of
`eigh`. Hidden doctests are valuable, but they do not require multiple visible
example suites.

**Direction:** one canonical overload presentation; ownership primarily in
Parameters/Returns; builder detail on `EighArgs`; common examples on anchors;
advanced examples on the builder type or in elaborated examples.

Concrete corrections to apply when rewriting:

- "Trailing batch axis" must be "leading batch axis" in both documents.
- `eigenvalues[..., j]` is RowMajor-only notation; use order-neutral wording or
  distinguish ColMajor `eigenvalues[j, ...]`.
- Qualify `eig_type` validation: standard calls without `b` ignore it.
- NumPy defaults to `UPLO='L'`; it does not fix that value.
- State eigenvector non-uniqueness across hardware/software.
- Document complex-diagonal behavior, including HIP canonicalization where
  relevant.
- Where useful, note SciPy's 2-D scope and its different default standard
  driver.

### 6. Trust repair is incomplete

The old branch updates many stale claims but leaves the README's "Full support
of Python array API standard" claim. Some AI-edited pages retain
`ai_generated: false`. Exact-version links and unreleased targets need an
explicit publication policy rather than hard-coded assumptions.

**Direction:** begin with a trust inventory and repair, not with new generated
structure. Metadata updates by an agent count as AI edits under the adopted
provenance policy.

### 7. Automated reconciliation is only partial

The old source scan checks whether a device has any relevant implementor; it
does not establish each form or runtime-verification level. Other validators
hard-code the expected current forms to compensate.

**Direction:** trait/test inventories are review seeds, not semantic proof.
Record the actual evidence and require independent semantic review. Add stronger
inventory reconciliation only when it answers a real maintenance need.

## External lessons to carry forward

- NumPy and SciPy separate learning from complete API reference. A Reference
  category must not contain only a narrow pilot.
- SciPy uses one capability declaration for compact function documentation and
  test selection. Borrow shared declarations and explicit partial scope.
- NumSharp separates API presence, behavioral evidence, and optional-backend
  need in a coverage surface rather than exhaustive per-item CI reports.
- PyTorch, CuPy, and ndarray use targeted behavior-changing caveats on API
  pages and broader device explanations elsewhere.
- CuPy's inconsistent ROCm `eigh` statements demonstrate why generated capability
  facts are valuable; they do not justify duplicating every fact on every page.

## Decisions retained from the grill outcome

- The program covers book, rustdoc, and machine surfaces in stages.
- Documentation work does not change public APIs or runtime behavior.
- GitHub Pages carries one current-main book; old URLs need redirects when pages
  move.
- AI-assisted prose is allowed with truthful provenance, independent semantic
  review, and final maintainer acceptance.
- English and mapped zh-hans pages change together.
- The ledger's factual unit is semantic form × concrete device type;
  implementation, route, verification, conditions, and lifecycle remain
  separate.
- "Officially supported" is not an unqualified substitute for those facts.
- The first delivery is an `eigh`/`eigvalsh` vertical slice followed by a hard
  review pause.
- AI routing comes after stable content/data/versioning, not in the first slice.

## Amendments for the reset

- Use function-first capability views rather than exhaustive device-first
  tables as the primary public lookup.
- Keep only caller-facing availability and behavior-changing caveats in rustdoc;
  full routes/evidence live in the linked detail or JSON.
- Keep device pages conceptual and delta-only until broader coverage justifies
  richer pages.
- Bind generated device blocks only to adopted, recorded API surfaces; do not
  make every full-tier anchor depend on a not-yet-written ledger.
- Do not encode current KML/Faer/CUDA behavior in permanent policy or renderer
  expectations.
- Re-check publication/version assumptions, including HIP docs availability,
  against the release that is actually current when work resumes.

## Salvage guide for the old commits

| Old commit | Treatment |
| --- | --- |
| `f3b1e3da` — capability policy | Do not cherry-pick. Replace with a short, stable policy after the API template and pilot clarify the model. |
| `424a1366` — `eigh`/`eigvalsh` docs | Mine the macro wiring, `doc_draft` tests, and verified examples. Rewrite the authored Markdown for correctness and progressive disclosure. |
| `1e67506d` — stale book/API corrections | Salvage selectively. Remove pilot advertisements, repair metadata, and re-audit remaining claims against the new base. |
| `3db63496` — harness and generated views | Do not import wholesale. Reuse only ideas and small checks that survive the compact G4 design review. |

## Validation on the old branch only

The following passed at old HEAD `3db63496`: `git diff --check`, `docs:check`,
31 harness tests, translation parity for 23 changed English pages, bilingual
Docusaurus build without warnings, 29 linalg `doc_draft` tests, and 13 linalg
doctests. These establish internal consistency and executable examples, not
semantic truth or good information architecture.

No tests have been run for this reset at `1034c73e`; there is no RSTSR diff to
test. Re-audit source, evidence, reference versions, and stale claims when work
starts because upstream has advanced since the old review.

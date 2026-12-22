# Grilling outcome — RSTSR documentation harness

Agent-authored decision record. Rounds: `GRILL-R1-QUESTIONS.md`,
`GRILL-R2-QUESTIONS.md`, `GRILL-R3-QUESTIONS.md`. All answers were given on
screen, so no `GRILL-R<N>-ANSWERS.md` exists. Round 1 answers were transcribed
into the round 2 file, round 2 answers into the round 3 file, and the closing
answer is transcribed below.

The research and recommendations behind these decisions are in
[SYNTHESIS.md](SYNTHESIS.md), with the decision proposals in §12 and the
vertical-slice pilot in §11.6.

## Closing answer, transcribed verbatim

> Accept all recommendations of your question.

This accepts the seven round-3 recommendations and closes the policy frontier.
The record below consolidates all three rounds. The report's target remains the
baseline except where these answers modify it.

## Program, authority, and boundaries

- The program is the report's full, staged three-surface effort: the Docusaurus
  book, the rustdoc/docs.rs API surface, and machine-readable/AI entry points,
  driven by one capability ledger. The first autonomous delivery is the
  vertical slice; the rest follows family by family and surface by surface.
- The campaign may add or change documentation tooling, schema/ledger data,
  documentation tests and checks, CI wiring, and tests that establish existing
  runtime behavior, including platform evidence. It may not change public APIs
  or runtime behavior; a discovered runtime defect is split out as a separate
  change.
- AI generation and AI editing of book and documentation prose are now
  generally allowed. The book documentation guide's blanket prohibition is
  removed. Provenance in `ai_generated`, `reviewed`, `date`, and
  `rstsr_version` must be truthful; semantic claims get independent agent
  review in this campaign, and the maintainer keeps final acceptance.
- For this first rollout, agents implement, review, commit, push, open the PR,
  and repair CI without interactive questions. The maintainer retains final
  acceptance and merge; automatic merge is not authorized. Once the gates have
  a track record, automatic merge can be authorized separately.
- The automated workflow has not started. Starting it requires a separate
  explicit user request.
- The implementation base is recorded before work. Before final review and
  acceptance it is reconciled with current `main`; if API or documentation
  sources moved, affected facts and checks are re-run. A semantic conflict is
  surfaced rather than silently resolved with stale assumptions.
- The API-doc policy becomes surface-neutral in principle: start with
  `rstsr-core` and `rt::linalg`, then bring device-crate public docs in as the
  program reaches them. Update the canonical policy/ADR before generated
  device-support sections become normative.

## Version and publication

- The documented line is current `main` (the 0.11 line; `0.11.0-alpha.1` at
  decision time, and the next release), not a backfill of 0.10.4. The public
  series is recorded as 0.11; exact version strings are generated from the
  workspace, not hand-maintained.
- Keep one always-main book on GitHub Pages. Do not create versioned book
  archives for now. A generated notice marks the book as development/
  pre-release while `main` is ahead of a published release.
- API links use the exact version derived from the workspace, never
  `/latest`. If that target version is not published for a crate, label it
  unavailable/unreleased rather than silently linking another version. The
  release gate re-checks version labels, docs.rs links, and targeted API
  content.
- Current facts behind that rule: docs.rs `/latest` showed 0.10.4, while
  `0.11.0-alpha.1` docs existed but predated current `main` (its published
  readme/dependencies did not include the HIP content now on `main`). An
  automatic label alone cannot guarantee that its target docs match the source.
- GitHub Pages is the sole canonical current book host. Read the Docs is
  non-canonical: redirect, clearly archive, or otherwise retire the parallel
  current copy where the repository/project settings allow; a setting only the
  maintainer can change is recorded as a manual cleanup step. Existing GitHub
  Pages book URLs are preserved with redirects when pages move.
- Historical docs.rs versions (such as 0.10.4) cannot be rewritten. Current and
  future versions point at the canonical book site.

## Device support and the capability ledger

- The capability ledger is the source of truth for device support. Keep its
  factual unit at the concrete backend (semantic API form × concrete device
  type), with route, implementation, verification/evidence, requirements,
  lifecycle, reason, and snapshot metadata. CPU BLAS grouping is presentation,
  not a loss of per-backend facts.
- The public device classes are **Serial, Faer, CPU BLAS, CUDA, HIP**. Normal
  function and device tables show one CPU BLAS row, not separate rows per
  library. Per-backend evidence and backend-specific exceptions live in the
  ledger and a single CPU BLAS detail page; behavior that differs for one
  backend is recorded on the affected function and that page.
- "Officially supported" is evaluated for the concrete backend under the
  accepted definition: implemented for the documented forms, conditions and
  failure modes documented, and runtime evidence at a stated level. CI runtime
  evidence is stronger. Recorded manual verification counts only with
  host/device, backend/library version, date, commit, and reproduction command,
  and is visibly labelled manual. Compile-only and host-CI-only evidence is not
  runtime verification. A class row must never imply that all CPU BLAS
  libraries are officially supported when some are only implemented or not
  runtime-verified.
- The evidence notes from the grilling (expected tests on ROCm/CUDA/Faer/
  OpenBLAS; MKL, AOCL and Accelerate at tier 2/manual hardware verification;
  BLIS and KML code-only) are inputs to check and record, not facts to publish
  unverified. The ledger records the evidence actually found.
- HIP is the public class and ROCm is the current runtime/platform. Do not
  advertise DTK/Hygon support until it is verified.
- Public status vocabulary: `implemented`, `conditional`, `not implemented`,
  and `not applicable`, with route, verification, and conditions as separate
  fields. Prefer splitting form-specific rows over a vague `partial` status.
  Verification uses `runtime-CI`, `runtime-manual`, `host-CI-only`,
  `compile-only`, or `not verified`; do not use "not tested" for absent
  evidence. Do not use an unqualified "supported" token. "Officially
  supported" is a policy-derived statement for a concrete device/form, not a
  replacement for the facts.
- Do not invent a new `preview` support state. Version banner and, where
  needed, a separate stability facet carry pre-release/stability information;
  the real implementation and verification facts remain visible.
- The user-facing support material eventually covers all published API
  families, staged by family; the first linalg slice does not imply the rest is
  hand-written. The capability JSON is generated data from the ledger.

## API documentation

- The canonical `# Device support` section appears after the row/column-major
  notice and before the overloads table/parameters. Uniform support is a
  one-line form; genuine variation uses a compact table or list. The section is
  generated from the ledger, checked in, and freshness-checked; it is not
  resolved at docs.rs build time.
- The generated block must state the full device list, not just the devices
  compiled into a particular docs.rs build. Do not label a device "not
  implemented" merely because it is absent from the docs.rs feature set. Device
  API details link to the device-crate docs where appropriate.
- `rstsr` is the documentation entry for device material, especially CUDA and
  HIP. The first facade entry is a generated, feature-independent docs
  page/module listing the five classes, capabilities/conditions, and links to
  the separately built device-crate API docs. Detailed device APIs remain owned
  by the device crates. Adding docs-only facade features that compile the full
  CUDA/HIP modules into `rstsr` docs is a later option, not first-slice scope.
- Keep the API-doc policy conceptually surface-neutral; implement it first in
  `rstsr-core` and `rt::linalg`, with device-crate public docs brought in as
  the program reaches them. The canonical policy/ADR is amended before
  generated sections become normative.

## Book and translation

- Adopt the report's target book IA and table/style contracts as the target,
  implemented incrementally: Start here / Learn / How-to / Explanation /
  Reference / Development, a docs landing page, quickstart, top-level API map,
  per-device pages with per-device views primary, a small function × device
  index as a secondary view, generated known-gaps, stable anchors, and the
  documented table and style contracts. Do not turn the book into a second API
  reference.
- The public usage page is titled **Usage notes**. It uses neutral,
  descriptive wording and headings, not "pitfall" or "gotcha" in the public
  surface. Its candidates come from the RUAA usage experience but must be
  verified against current RSTSR behavior, and RSTSR-specific conventions are
  not imported wholesale. Do not create a separate general agent-usage skill
  for now; keep the small machine entry point instead.
- **Translation rule:** English is the canonical source. Every new or changed
  English book page must have its zh-hans counterpart created or updated in the
  same change/PR. This applies to pages in the published book, including
  developer pages when touched; untouched pages that never had a translation
  are not retroactively required by this rule. Chinese may be machine-produced
  and its wording need not be fully polished, but it must be in parity and must
  not lag the English source.
- Add a new `book-doc-conventions` skill to `rstsr-agents/skills` as the
  operational book-editing skill, and wire a docs-harness check that detects a
  changed English page with a missing or unchanged zh-hans counterpart. The
  skill points to the existing doc guide and build checks; semantic translation
  review remains a review responsibility. English is authored first, then
  translated in the same change.
- Version and provenance metadata on book pages is truthful and generated or
  checked from the single version source; the stale 0.3.5 labels are a
  correctness defect to fix, not a hand-maintained value.

## Machine surfaces and data ownership

- The `llms.txt` routing surface and the rest of the AI-facing presentation are
  a later stage, after data and versioning are stable, not first-slice scope.
  Publish a small versioned `llms.txt` routing to the book, docs.rs, rustdoc
  JSON, and capability JSON; do not publish `llms-full`, a second API prose
  corpus, or hand-maintained duplicate tables. Optional Markdown siblings come
  only from resolved source.
- The capability JSON required by the first slice is still generated from the
  ledger; the later stage is the AI routing/public presentation layer.
- Co-version the ledger, schema, generators, and checked-in generated artifacts
  in `rstsr`; the trajectory remains research only. Generation is deterministic
  and freshness-checked. Ledger entries are maintained with the affected
  API/device family, with the docs harness and CI as the validation gate; no
  separate manual owner is required for each table.

## First delivery

- Use the `eigh` family for the first vertical slice: standard and generalized
  forms, seeded for Serial, Faer, CPU BLAS as one public class with at least one
  real backend-specific exception where the evidence supports it, CUDA, HIP,
  and the transfer-endpoint role where relevant.
- Produce the ledger records, generated `# Device support` block, per-device
  book view, small function × device index, capability JSON, and validation/
  freshness checks for that family. Include the format/legend and one
  self-describing table used to prove the format.
- Pause for review at the end of that slice. Do not expand to the whole linalg
  surface, all public API families, the full book IA, or the AI surface in the
  first run.

## Implementation-level follow-ups

Not policy questions; these are to be settled in the implementation plan:
exact ledger schema and field names, exact table columns, page prose and
headings, generator/code layout, test names and evidence mapping, CI wiring,
and the maintainer-only cross-references or Read the Docs settings that cannot
be changed from the repository. These must not weaken the decisions above.

## State

- RSTSR `main` was `78c4c311` when this record was written; no RSTSR tracked
  file has been modified.
- No implementation branch, prototype, or automated workflow has been started.
- No `GRILL-R<N>-ANSWERS.md` exists; the screen answers are recorded in
  `GRILL-R3-QUESTIONS.md` (rounds 1–2) and here (round 3).
- The next artifact is the implementation plan. The automated workflow itself
  still requires its own explicit request.

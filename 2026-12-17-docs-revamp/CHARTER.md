# RSTSR documentation revamp — WP0 charter (G0)

Status: **G0 generally accepted by the maintainer on 2026-12-17; dynamic adjustments remain allowed.
This acceptance authorizes no RSTSR edit.** Prepared for WP0 / gate G0 of [ROADMAP.md](ROADMAP.md).
**The G1 inventory (`G1-BASELINE.md`) was accepted on 2026-12-17 with the maintainer adjustments in §5.4; that is
decision recording only and authorizes no RSTSR implementation.**

Task-local charter, not canonical RSTSR policy: tracked RSTSR code, ADRs, rules, skills, and book pages
must not cite it, and any change to tracked policy needs its own separately reviewed RSTSR diff.
Charter-specific operational details below are **proposals for this campaign**; retained grill decisions remain
in force unless amended in §5.2. G0 acceptance adopts campaign-local choices only, not tracked RSTSR policy.
Inputs: [README.md](README.md), [FINDINGS.md](FINDINGS.md), [SUBAGENT-POLICY.md](SUBAGENT-POLICY.md), the
[grill outcome](../2026-12-16-doc-harness-research/GRILL-OUTCOME.md), [synthesis](../2026-12-16-doc-harness-research/SYNTHESIS.md),
and [external-pattern review](../2026-12-16-doc-harness-research/REVIEW-EXTERNAL-PATTERNS.md).

## 0.1 Direction amendment accepted on 2026-12-18

The maintainer accepted the broader direction in
[DOCUMENTATION-DIRECTION-MAIN.md](DOCUMENTATION-DIRECTION-MAIN.md) and authorized
its jobs 1-3, without per-step commits and without starting the exemplar rework.
This amendment supersedes every earlier requirement for a capability ledger,
generated device projections, a public capability/audit page, capability JSON,
or the one-fact ledger exercise:

- the book teaches tasks and concepts; rustdoc owns the exact local contract;
  device guides support choices; contributor/CI surfaces own execution evidence;
- device availability and behavior-changing exceptions are concise, authored,
  source-reviewed parts of an item docstring, not a generated status matrix;
- an API page is self-contained for normal correct use, while argument/result
  types and concept pages own advanced detail delegated to them;
- generation requires a genuinely structured fact, a named consumer, repeated
  surfaces or demonstrated drift, output simpler than its machinery, and a safer
  one-fact update than authored editing. Validation before generation is the
  default; no capability JSON or public audit page has a current consumer;
- G4 becomes a direction reset: remove the rejected prototype, record the hard-
  pause decision, and amend tracked API policy. The `eigh`/`eigvalsh` rework is
  the next separate package and has not started.

Accepted G1, G2, and G3 work remains intact. Current `eigh`/`eigvalsh` docs are
accepted history, not a frozen template for later families. References elsewhere
in this charter to the retired capability model are historical unless they are
consistent with this amendment.

## 1. Objective

Each surface answers one reader question and each fact has one editable home: the book teaches, orients,
and routes; rustdoc / docs.rs states each item's exact contract; a compact capability ledger supplies
structured device facts; generated projections are concise, deterministic, and freshness-checked; machine
entry points, later, route to canonical material instead of duplicating it. The first proof stays small —
`eigh`/`eigvalsh` as an API template and a compact capability slice — and starts only after existing
documentation is trustworthy.

## 2. Non-goals and proportional limits

- No public-API or runtime-behavior change; discovered runtime defects are split into separate changes.
  Documentation tests that establish existing behavior are allowed.
- Not a documentation platform: no second prose API reference, no large validator, no release-validation
  layer without a demonstrated consumer, no MCP server, no `llms-full`, no parallel AI corpus, no early
  `llms.txt`.
- No exhaustive per-device page set in G4; no volatile per-function or per-device facts in permanent
  policy, renderer expectations, or exact-text tests; no new IA, pages, harness, ledger, JSON, API
  template, or machine surface in the first RSTSR diff.
- This charter stays a few pages. G0 acceptance authorizes only §7 planning (§8); no RSTSR edit, automated
  workflow, commit, push, PR, or merge without the applicable explicit request/authorization.

## 3. Authority and boundaries

- Tracked RSTSR policy is authoritative: `rstsr-agents/` rules, ADRs, and skills (including
  `api-doc-conventions`, currently `rstsr-core`-only), plus `book/dev/doc-guide.mdx`; trajectory research
  and this charter are decision input only.
- Adopting a policy change requires its own reviewed RSTSR diff — notably extending the API-doc policy
  beyond `rstsr-core` (needed before G3 linalg work) and amending the doc guide's AI-prose and metadata
  wording.
- The archived branch `261216/docs-revamp` is banned as a work source: no inspection, diff, merge,
  cherry-pick, or dispatch against it. Its `include_str!` wiring and `doc_draft` discipline are ideas to
  re-derive from current source, not code to import.
- "Salvage" now means only re-verifying the historical findings in [FINDINGS.md](FINDINGS.md) against
  current source and re-applying what holds.
- Baseline: branch `261217/docs-revamp` at `1034c73e`, advanced by the lead to `3be5e4e0` (merged PR #217) for the accepted G1
  inventory; upstream movement is recorded, not silently rebased. Dispatch follows [SUBAGENT-POLICY.md](SUBAGENT-POLICY.md); a
  writer never performs the final independent semantic review of their own draft.

## 4. Surface ownership and detail budgets

One canonical home means one editable authoritative source for a fact; generated projections may repeat
it, hand-edited copies may not. A projection designed to carry a fact must change when the fact changes.

| Surface | Reader's job | Owns | Detail budget | Must not become the home of |
| --- | --- | --- | --- | --- |
| Book — learning, concept, task pages | learn and decide | mental model, orientation, recipes, migration guidance, curated entry points | one page answers one question; tested listings | exhaustive per-item contracts; a second API reference |
| Book — function-first reference (API map, capability lookup, known gaps) | "does this form work here, and what must I know?" | curated API map plus generated semantic-form × concrete-device lookup for adopted families | compact status and conditions per form; scope stated at the point of use | audit evidence, command logs, per-backend verification registers |
| Book — device pages (concept and delta only) | "what is this device, and how does it differ?" | identity, requirements, device-level semantics, deltas and exceptions | proportional to actual variation; a device with no deltas gets a short statement plus a link | restating the universal API contract; exhaustive per-device capability tables; audit payloads |
| Rustdoc / docs.rs item pages | look up one item's exact contract | signature, bounds, parameters, returns, ownership, order behavior, panics/errors, examples, API accordance, concise `# Device support` | summary-first; caller-facing availability and behavior-changing caveats only | full routes, evidence registers, CI tiers, manual logs, tutorial progression |
| Capability ledger and tracking sources | supply facts to the surfaces above | semantic form × concrete device records with separate implementation, route, verification, conditions, evidence, and lifecycle fields; device register; snapshot metadata | compact schema with explicit exceptions; curated and reviewable | unreviewed prose; a second copy of rendered pages |
| Audit page and capability JSON | "what is the evidence, exactly?" | full routes, per-backend breakdown, verification records with host, version, date, commit, command; expanded machine records | detail is allowed here | user-facing teaching; hand-edited facts |
| Machine / agent routing (later stage) | find canonical material | small versioned `llms.txt` routing to book, docs.rs, rustdoc JSON, capability JSON | routing only | a second prose corpus, copied signatures, `llms-full` |

Rules: rustdoc device blocks are generated from the ledger, checked in, and freshness-checked, never
resolved at docs.rs build time. For adopted API surfaces with reviewed records, they state caller-facing
availability across the full relevant public device list, not merely docs.rs-built devices, and link out
for detail; a docs.rs feature omission never means "not implemented". An API without ledger records is not
implied unimplemented; scope statements say so at the point of use. Permanent policy, renderer expectations,
and exact-text tests carry stable semantics only.

## 5. Retained decisions and reset amendments

### 5.1 Retained from the grill outcome

All grill decisions not amended in §5.2 remain in force, including those not repeated below; concrete facts are re-checked at G1.

- Staged three-surface program (book, rustdoc/docs.rs, machine entry points) driven by one capability ledger;
  work may add documentation tooling, schema/ledger data, tests/checks, CI wiring, and behavior-establishing tests.
- Capability facts use the consolidated model in §6.
- Vocabulary: status `implemented` / `conditional` / `not implemented` / `not applicable`; verification
  `runtime-CI` / `runtime-manual` / `host-CI-only` / `compile-only` / `not verified` (not "not tested").
  Manual verification is visibly labelled and records host/device, backend version, date, commit, and command.
  No unqualified "supported", aggregate runtime claim from partial evidence, or new `preview` state.
- "Officially supported" is per semantic form × concrete backend: implemented for documented forms, with
  conditions/failure modes documented and stated runtime evidence; it never replaces the underlying facts.
- Public classes Serial, Faer, CPU BLAS, CUDA, HIP; HIP's current runtime/platform is ROCm, with no
  DTK/Hygon claim until verified. The register is built and verified in G4.
- AI-assisted prose allowed with independent semantic review and maintainer acceptance; an agent edit counts as an AI edit.
  Per-page provenance metadata is **superseded by D2 (§5.4)**: documents are assumed AI-generated, and `ai_generated` /
  `translated` fields are removed rather than mapped.
- English canonical; changed English pages and mapped zh-hans counterparts land together.
- One always-main GitHub Pages book, no version archives, and a generated pre-release notice while `main`
  is ahead; workspace-generated version labels; redirects for moves; non-canonical Read the Docs, with maintainer-only
  settings recorded as manual steps. The exact-version docs.rs link rule ("never `/latest`", unreleased targets labelled) is
  **superseded for this campaign by D5 (§5.4)**: unversioned docs.rs links and temporarily broken URLs are allowed.
- Ledger, schema, generators, and checked-in generated artifacts are co-versioned in `rstsr`; generation
  is deterministic and freshness-checked, and the trajectory remains research only.
- Machine routing after content, data, and versions stabilize; first delivery is an `eigh`/`eigvalsh`
  vertical slice followed by a hard pause.

### 5.2 Amendments: where earlier wording is superseded

| Earlier wording | Source | Superseded by this charter |
| --- | --- | --- |
| Per-device book views primary, function × device index secondary; per-device pages in the first slice | grill outcome, "Book and translation" and "First delivery"; synthesis §7.5 | Function-first capability lookup is the primary public view; device pages are concept-and-delta only and secondary; no exhaustive per-device set in G4 |
| The API device table carries full route and verification columns | synthesis §6.2 | The block stays concise and caller-facing: availability plus behavior-changing caveats; full routes, evidence, CI tiers, and logs live on the audit page or in JSON. The grill's full relevant public device-list rule remains in §4, not merely docs.rs-built devices |
| Current device behavior encoded in policy or renderer expectations | first attempt, [FINDINGS.md](FINDINGS.md) §2 | Policy and renderer expectations carry stable semantics only; volatile facts live in ledger data |
| Concrete publication facts (0.11 line, `0.11.0-alpha.1`, docs.rs `/latest` at 0.10.4, HIP docs availability, Read the Docs state) | grill outcome, "Version and publication" | Decisions retained; the concrete facts were re-checked in the G1 inventory (2026-12-17) and are recorded in `G1-BASELINE.md` §4 |
| Exact-version docs.rs links, never `/latest`; labelled unreleased targets | grill outcome, "Version and publication" | Superseded for this campaign by D5 (§5.4): unversioned docs.rs links and broken URLs are allowed on this issue |
| Truthful per-page provenance in `ai_generated`, `translated`, `reviewed` | grill outcome, "Program, authority, and boundaries"; doc-guide metadata schema | Superseded by D2 (§5.4): documents are assumed AI-generated; `ai_generated` / `translated` are removed, not mapped; `reviewed` stays only when truthful; no new tracking |
| Add a `book-doc-conventions` skill and automated zh-hans parity-check wiring in this rollout | grill outcome, "Book and translation" | Both deferred: no new tracked skill or check wiring in G0 or the first diff; propose only with separately authorized tracked changes. Translation parity remains mandatory and review-enforced meanwhile |
| Preserve the old branch's `include_str!` implementation; "salvage" the old commits | [FINDINGS.md](FINDINGS.md) salvage table and guide | Nothing is imported from the archived branch; salvage means re-verifying documented historical findings against current source |

### 5.3 Historical findings are leads, not a patch queue

The concrete corrections in [FINDINGS.md](FINDINGS.md) — leading batch axis, order-neutral eigenvalue
notation, `eig_type` validation qualification, the NumPy `UPLO='L'` default, eigenvector non-uniqueness,
complex-diagonal behavior, SciPy scope and driver differences, the README Array API overclaim, stale
version labels — are re-verified against current source at G1 or G3 and dropped where they no longer hold.
This supersedes stale "salvage/remove pilot advertisements" wording: current-source inventory, not archived-attempt presence, determines action.

### 5.4 G1 maintainer adjustments (2026-12-17)

Recorded from the maintainer's decisions on the accepted G1 inventory. They govern this campaign only and do not amend tracked
RSTSR policy; no RSTSR implementation is authorized by them.

- **D1 — Version labels.** Touched-page `rstsr_version` and install text use `0.11.0-alpha.1`, with valid prerelease dependency
  text; the generated-label policy and the book-listing test target (§11.3) remain later decisions.
- **D2 — Provenance.** Documents are assumed AI-generated; `ai_generated` and `translated` are removed rather than mapped per page;
  an existing `reviewed` may stay only when truthful, and agent review is not human review; no new tracking system. The tracked
  doc-guide amendment stays a separate later change.
- **D3 — Distinct crate-facing README.** A distinct `rstsr/readme.md` may be introduced so agent-only material need not render on
  docs.rs; root and crate READMEs need not stay byte-identical, and `PYPI-README.md` synchronization is coordinated in the
  implementation plan. This records the maintainer's "introduce readme.md" as an interpretation that may be corrected.
- **D4 — Backend status wording.** Maintainer statement: BLAS backends share very similar code and are under active development;
  OpenBLAS is the most consistently CI-tested; Accelerate/MKL/AOCL are also well tested; BLIS/KML should work but are lower-tier
  maintenance. It is not a CI evidence claim.
- **D5 — docs.rs links.** Unversioned docs.rs links and broken URLs are allowed on this issue, superseding the exact-version /
  no-`/latest` rule for this campaign.
- **D6 — Generalized-eigh / `EighArgs` wording.** The corrected wording is accepted, including CUDA and shared HIP for generalized
  `eigh` with the `EighArgs` builder on BLAS and CUDA/shared HIP but not Faer; the G3 rustdoc sync is planned.
- **D7 — Performance claims.** Existing performance sentences stay; benchmarks are outside this revamp; no new benchmark claims.
- **D8 — G1 closure.** The `numpy-cheatsheet` repair ships as a separate follow-up, and G1 does not close until accepted
  trust-repair change(s), including that package, resolve all in-scope rows or the scope is amended.

## 6. Capability fact model (retained)

One record per semantic form × concrete device type, fields kept separate: implementation status, route,
verification level with evidence, conditions and requirements, lifecycle, reason for gaps, snapshot
metadata (crate version, commit, date, feature set, reference pins, generator, schema version).
Presentation may group CPU BLAS backends into one row, but grouping never erases per-backend facts and a
class row never implies that every backend shares the strongest evidence in the group. Trait-impl and test
inventories are review seeds, not semantic proof; a candidate row is not published until reviewed.
Records are curated with the affected API/device family and reviewed like code; no separate owner per table.

## 7. G1 — baseline and trust inventory (plan; executed as `G1-BASELINE.md`, accepted 2026-12-17)

Execution starts only after G0 acceptance, remains in this trajectory directory, and authorizes no RSTSR edit. Proposed bounded scope:

- Source baseline: branch, HEAD, upstream movement since the pin, workspace versions, feature sets,
  reference pins, CI tiers, and what each tier actually runs.
- Claims: audited-page claim, evidence, verdict, and action; audited and unaudited scope stated
  explicitly; historical correction leads from §5.3 re-verified against current source.
- Metadata/provenance on touched pages: `rstsr_version`, `date`, `ai_generated`, `reviewed`, known stale labels. The inventory
  records the current state of those fields; D2 (§5.4) removes `ai_generated` / `translated` from touched pages rather than mapping
  them.
- Translation, URLs, navigation, and publication: zh-hans mapping, existing URLs, redirect needs (none
  expected while no page moves), hosts, and current version and link facts.
- Evidence and unknowns: levels available per surface, what CI does not run, and unknowns recorded with a
  reason rather than filled by inference.

Proposed output: **one** baseline and inventory report in this task directory, with sections, plus a
bounded first-diff plan (§9). No new tracking system, no validator, no ledger.

## 8. Gates

- **G0 — charter acceptance.** The maintainer accepts this charter, including the surface budgets (§4),
  amendments (§5.2), and first-diff boundary (§9). Acceptance authorizes only the trajectory-only §7 inventory/report and
  read-only planning agents under SUBAGENT-POLICY; no RSTSR edit or later-gate implementation. The first diff still needs
  a separate explicit request.
- **G1 — trustworthy baseline.** The §7 inventory is complete and reviewed and the trust-repair diff
  (§9) is accepted: no known stale capability claim remains in scope, touched-page metadata is truthful, the
  bilingual book build passes, and the source baseline and current publication/version facts are recorded.
  The inventory was accepted on 2026-12-17 with the §5.4 adjustments; G1 does not close until accepted trust-repair change(s),
  including the separate `numpy-cheatsheet` follow-up, resolve every in-scope row or the scope is explicitly amended.
- **G2 — minimal IA.** `/docs` landing, Reference and API-map landing, top-level API navigation, one
  tested quickstart, stable anchors, redirects for any moved page. A new user can go installation → first
  result → next concept, and a reference reader reaches the full API rather than a pilot. Both locales
  build without broken links or warnings.
- **G3 — API template.** `eigh` and `eigvalsh` as the two-anchor template under `api-doc-conventions` as
  extended to linalg by the separately reviewed G3 policy adoption: §5.3 corrections where still true,
  one canonical overload presentation, ownership in Parameters and Returns, builder detail on `EighArgs`,
  `eigvalsh` focused on differences from `eigh`, minimal `_f`/trait variants, `doc_draft`-first examples
  with real output. Run relevant `doc_draft`, doctest, and rustdoc checks; accept before generalizing.
- **G4 — compact capability vertical slice, then hard pause.** Only: device register and compact schema;
  explicit `eigh`/`eigvalsh` semantic-form × concrete-device records; concise generated API blocks; one
  function-first capability page; one audit page; capability JSON; deterministic generation and
  freshness checks. No exhaustive per-device set, no aggregate runtime claims, no volatile facts in
  policy or renderer expectations. The pause requires semantic review of every record, passing generation
  and documentation checks, a successful one-fact exercise, and maintainer acceptance of the presentation
  and its maintenance cost.

### One-fact maintenance exercise (G4)

In a scratch worktree with a clean generated baseline, change one atomic ledger fact for one semantic
form × concrete device; edit no policy, renderer, template, schema, or test expectation; regenerate;
verify that every projection designed to carry that fact changes (API block, function-first page, audit
page, JSON as applicable); run the relevant checks; revert and regenerate clean. Passing requires
deterministic generation and no exact-text, policy, renderer, or hand projection change. The projection
map records intentional omissions; projections are never hand-edited to compensate for them.

## 9. First proposed RSTSR diff boundary

Preconditions: G0 acceptance **and** a separate explicit implementation request from the user. The first
diff is **G1 trust repair only**, prepared after the trajectory-only baseline inventory of §7.

In scope: bounded corrections to existing book pages and crate-facing README text in the audited scope, including Array API
overclaims; touched-page `date` and `rstsr_version: "0.11.0-alpha.1"` with valid prerelease install text (D1); removal of
`ai_generated` / `translated` on touched pages, with `reviewed` kept only when truthful (D2); a distinct crate-facing
`rstsr/readme.md` so agent-only material need not render on docs.rs, with `PYPI-README.md` synchronization coordinated in the
implementation plan (D3); unversioned docs.rs links and temporarily broken URLs where useful (D5); and matching zh-hans updates for
touched English pages.

Out of scope: new IA, new pages, page moves (hence no new redirects unless separately justified),
harness, ledger, JSON, API template, or machine surface; tracked policy, guide, skill, or CI amendments,
always split into their own separately reviewed changes; rustdoc/docstring edits except crate-facing
README text (linalg API corrections belong to G3); exact-version link enforcement (D5); per-page provenance mapping or new
provenance tracking (D2); benchmark work and new performance claims (D7); and any runtime or public-API change.

## 10. Responsibilities

- **Semantic review**, independent of the writer: does the documentation state what the implementation,
  tests, and accepted specification actually establish? It covers claims, examples, preconditions,
  ownership, order behavior, failure modes, and external comparisons, and is required for factual API and
  capability changes.
- **Readability review**: clarity and progressive disclosure without new semantic claims.
- **Delta triage**: accept, reject, or defer each finding with a short reason; settled presentation
  decisions are not reopened without new evidence.
- **Translation**: English first; the zh-hans counterpart is created or updated in the same change;
  machine-produced Chinese is acceptable but must be in parity and must not lag; semantic translation
  review stays a review duty.
- **Provenance**: documents are assumed AI-generated (D2); touched pages drop `ai_generated` and `translated` rather than carrying a
  per-page mapping, an existing `reviewed` stays only when truthful, and agent review is never recorded as human review; no new
  provenance tracking system is built. Version and date metadata on touched pages must still be truthful (D1).
- **Maintainer**: accepts this charter, the first-diff boundary, each gate, and any tracked policy
  amendment; owns maintainer-only publication settings.

## 11. Ambiguities and deferred decisions

Only genuine choices are deferred here; retained rules and required gate verification continue to apply.

1. **Provenance badges (resolved by D2).** Documents are assumed AI-generated and `ai_generated` / `translated` are removed rather
   than mapped, so no per-page or generated-table badge question remains for this campaign; `reviewed` stays only when truthful.
2. **AI-prose wording in `book/dev/doc-guide.mdx`.** The guide still says direct AI generation is "not
   recommended" while the grill outcome allows it. Retained review rules govern campaign edits
   now; this is no G0 blocker. Only the tracked guide amendment's wording/timing awaits its own reviewed change, and it must
   accommodate D2 (no per-page `ai_generated` / `translated` mapping).
3. **Book-listing test target.** Current `main` versus the latest released crate; decide before G2. D1 fixed page labels, not this
   target.
4. **PR build-check CI wiring.** Whether and when to wire PR book-build checks is deferred to a separately
   authorized tracked CI change. G1 still runs the full bilingual book build locally.
5. **Device register contents.** The five public classes are retained; which concrete device types and
   backends enter the register is settled in G4.
6. **G3 policy-adoption route.** Skill amendment or separate rule; chosen when G3 is authorized.
7. **Concrete ledger/generator layout.** Co-versioning in `rstsr` is retained; only concrete module,
   schema, and file layout are settled at G4.

## 12. G0 acceptance checklist and next action

- [x] Objective and non-goals (§1–§2) match intent, including no runtime or API change and the
      proportional limits.
- [x] Surface ownership and detail budgets (§4) are accepted: function-first reference, delta-only device
      pages, concise rustdoc blocks, audit detail kept off user pages.
- [x] Retained decisions and the §5.2 supersessions are accepted.
- [x] The retained capability fact model (§6) and vocabulary (§5.1) are accepted.
- [x] The G1 inventory scope and single-report output (§7) are accepted.
- [x] Gates G0–G4 and the one-fact exercise (§8) are accepted.
- [x] The first-diff boundary (§9) bounds the first RSTSR change.
- [x] The deferred decisions (§11) are acknowledged, and any that must be settled now are named.

Next action: the §7 inventory is accepted (`G1-BASELINE.md`, 2026-12-17) with the §5.4 adjustments; the initial trust-repair package
(groups A–J, L, M) is ready to request, with the `numpy-cheatsheet` repair as a separate follow-up (D8). No RSTSR file is edited and
no branch is created until the user separately and explicitly requests implementation; no automated workflow, commit, push, PR, or
merge without required authorization.

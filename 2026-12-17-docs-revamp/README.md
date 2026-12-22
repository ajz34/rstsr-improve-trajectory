# RSTSR full documentation revamp

Status: **Phases 1, 2, and 3 are COMPLETE. Phase 5 pre-publication work is
COMPLETE at `abb55132`, `27a22ae5`, and `75c1dff1`. Upstream RSTSR `main` now
contains the complete documentation branch through `4b63928c`, plus the README
follow-up `207b3954`; local `261217/docs-revamp` and `origin/main` both resolve
to `207b3954`, 31 commits above the `34914659` documentation pin. The push was
observed at 2026-12-19 22:53 +08:00; no documentation-branch PR exists, so no
empty duplicate PR will be opened. The resulting CI repair is COMPLETE at
[PR #226](https://github.com/RESTGroup/rstsr/pull/226): commits `3500c71b` and
`7ea5e593`, 19/19 checks green, open and unmerged with auto-merge off. The
bounded publication evidence and transport-limited live-route check are recorded
in [CI-REPAIR-2026-12-19.md](CI-REPAIR-2026-12-19.md). Phase 4 is conditional and unstarted. The
maintainer-requested API-policy maintenance follow-up is also COMPLETE and
committed as `91cb48c8`. A separate lightweight ExpmAPI/PinvResult prelude
follow-up is committed as `4b63928c`; see
[API-POLICY-MAINTENANCE.md](API-POLICY-MAINTENANCE.md). The
maintainer clarified future downstream consumers; `75c1dff1` adds the curated
`llms.txt` with repository-relative source comments. No docs.rs symlink is
needed. No release or publication-setting change occurred. The
authoritative current plan
is [ROADMAP.md](ROADMAP.md), and the Phase 5 evidence/checklist is
[PHASE5-ROUTING-RELEASE.md](PHASE5-ROUTING-RELEASE.md). Older pinned states,
next-action blocks, and the chronological log below are historical where they
conflict with this current summary.**

Created: 2026-12-17.

This directory is the long-lived coordination point for revamping RSTSR's
Docusaurus book, rustdoc/docs.rs API documentation, and machine-readable
documentation surfaces. It is not a second source of policy. RSTSR's current
tracked code, ADRs, rules, and skills remain authoritative; the older research
and this task's findings are decision inputs.

## Pinned implementation state

- **Phase 5 snapshot and later follow-ups (2026-12-19):** Phase 5 pre-publication is complete and
  committed as `abb55132` (book GPU evidence) and `27a22ae5` (core rustdoc
  link), plus `75c1dff1` (future-facing llms routing). The later API-policy
  maintenance package is committed as `91cb48c8`, and the separate lightweight
  linalg prelude follow-up is committed as `4b63928c`, 30 commits above `34914659`.
  All subsequent historical bullets retain their original dates and are not
  current HEAD instructions.

- **Main integration (2026-12-19):** an external push updated `origin/main`
  directly from `34914659` to `207b3954`, including all 30 documentation and
  prelude commits through `4b63928c`. The maintainer-authored `207b3954`
  (`readme: we are not early stage any more now`) is the additional 31st commit.
  Neither the fork nor upstream has a `261217/docs-revamp` ref and the upstream
  PR inventory has no PR for this branch. The resulting main Clippy failure and
  the subsequently exposed host-dependent linalg assertions are repaired by PR
  #226. Earlier no-push statements below are historical.

- RSTSR work branch: `261217/docs-revamp`.
- Current state after the separately authorized 2026-12-18 main update: local
  `main`, `origin/main`, and the new documentation pin are `34914659`. Local
  `main` fast-forwarded `78c4c311..34914659`; the ten documentation commits were
  rebased onto it; conflict resolutions are in `f7183466`. The two EN/ZH NumPy
  cheatsheet corrections were then committed as `ea8329d9`. Current HEAD is
  `ea8329d96d7bcf26953c357c5660498d37ea0424`, with eleven commits above the new
  pin and a clean worktree. The bilingual book build, 67 listing tests,
  core/facade doctests, facade cheat-sheet tests, rustdoc, formatting, and diff
  checks pass. See `MAIN-UPDATE-2026-12-18.md`. Earlier pins and HEADs below are
  historical fixed points, not current state.
- Roadmap maintenance (2026-12-18): `ROADMAP.md` is now a clean forward-looking
  plan with five phases: device guide, required book teaching gaps, selective
  API-family expansion, conditional generation reassessment, and final routing/
  release verification. The former detailed roadmap is preserved as
  `ROADMAP-HISTORICAL-2026-12-18.md` and is not current authorization.
- Automatic Phase 3 (2026-12-18): the maintainer authorized no-stop comprehensive
  linalg + core API docstring work and automatic commits on this branch. Writers
  are MiniMax-M4 and own nested DeepSeek scouts/doc-code generators. Main runs
  independent review, validation, decision logging, and group commits. Overload
  patterns O0-O5 are committed as `55147886`; L1 is active. No push or PR.
- Pinned base and initial HEAD: `1034c73e618f697f800379491b0f395e35d7ddcf`.
- That commit was `origin/main` when fetched on 2026-12-17.
- Audit source baseline: `3be5e4e095237fb44b789d3ed0d3520e3e025f1b`, reached
  after PR #217 merged into `origin/main`.
- Pinned local branch baseline: `bc55b5b4e8efd75be1b99155d507ed85d8c31d7e`
  (`rstsr-core (feat): add device-ready unraveled arg reductions`), with no
  overlap in the 22 documentation paths. This is not current `origin/main`;
  the maintainer explicitly wants no current rebase or `main` integration
  because CUDA behavior changes are ongoing, with future integration and
  affected doc updates separate.
- Initial package: `bac97ba6` (`book: repair user documentation trust
  baseline`), rebased from the original commit `ecced772` with the same
  22-path diff; included in formal G1 acceptance on 2026-12-18.
- K/metadata follow-up: `7e88c4fc` (`book: complete cheatsheet and metadata
  trust repairs`), also included in formal G1 acceptance on 2026-12-18.
- Current HEAD: `39cecef0` (`docs: repair canonical reference claims`) on top
  of `64150070` (`book: rebuild NumPy cheatsheet quick reference`), which is on
  top of `7e88c4fc`. The trust-repair commit was authorized with
  `Okay. You can commit that.` and contains the 9 reviewed files, 21 insertions
  and 19 deletions. The cheatsheet commit was authorized with `Good. You can git
  commit, and tell me on the next step.` Initial cheatsheet commit `426ebd30`
  was immediately amended before any push solely to fix a body typo
  (`multilinear` -> `multiline`); `64150070addb0ab4723dec35672a1fcea85c6f1f` is
  authoritative.
- Cheatsheet commit `64150070`: exactly the three reviewed files
  (`book/docs/numpy-cheatsheet.mdx`, its zh-hans counterpart, and
  `book/listings/features-default/tests/numpy_cheatsheet.rs`), 1794 insertions
  and 824 deletions, 1009 lines and about 75-76 KB per language. Validation
  remains: final EN+ZH `npm run build` clean with no warnings or broken anchors;
  67/67 listing tests passed with the validated environment; `git diff --check`
  passed. No runtime code changed.
- Historical pre-main-update state: HEAD was `a0002a4d`, with eight commits on
  top of pinned local baseline `bc55b5b4`. G3a, G3b, G3c, and G2 were committed,
  and the worktree was clean when G4 began.
  The uncommitted G4 prototype was removed after exact path verification. RSTSR
  returned to clean HEAD `a0002a4d` before the authorized policy edit. Jobs 1-3
  are complete and committed as `6c9d958c`; the worktree was clean when task 4
  began. Task 4 was accepted and committed as `919bf70e` before the rebase; its
  current rebased hash is `b330cd72`. The branch has ten commits above the new
  `34914659` pin and no behind count. The authorized main update is complete;
  no push or PR occurred. Do not perform another rebase, pull, push, or PR
  without explicit maintainer authorization.
- Formal G1 acceptance (2026-12-18): maintainer instruction `Accept G1. You are
  going to do the trust repair.` The formal G1 gate is CLOSED/ACCEPTED for the
  audited trust baseline through `bac97ba6` and `7e88c4fc`; this is not
  acceptance of the entire documentation campaign.
- Canonical documentation trust repair (2026-12-18, COMPLETE and COMMITTED as
  `39cecef0`, `docs: repair canonical reference claims`): maintainer
  authorization was `Okay. You can commit that.` The commit contains exactly the
  reviewed 9 files, 21 insertions and 19 deletions:
  `rstsr/src/docs/cheatsheet.md`,
  `rstsr-core/src/docs/api_specification.md`,
  `rstsr/src/docs/cheatsheet_linalg.md`,
  `rstsr-linalg-traits/src/blas_impl/eig.rs` and
  `rstsr-linalg-traits/src/blas_impl/eigvals.rs`,
  `rstsr-sci-traits/src/integrate/lebedev.rs`,
  `rstsr-core/src/docs/array_api_standard.md`,
  `rstsr/tests/cheatsheet_linalg.rs`, and
  `rstsr/tests/cheatsheet/parity.py`. No book, zh-hans, runtime, API behavior,
  backend/CUDA claims, or symlink changes.
- Trust-repair fixes and validation remain as recorded (2026-12-18): invalid
  `dtype()`/`a==b` rows replaced with non-callable honest `(none)` rows; `Error`
  struct and `Result<T>`; numeric `f64::INFINITY` vector norm instead of
  `'inf'`; false NumPy/SciPy real-spectrum claims removed/corrected; Lebedev
  call signature and `5810`; TBLIS `tensordot_impl` link. Existing
  `matrix_power_rank_norm` test adds infinity norm assertion and parity prints
  `vector_norm_inf=4.0`; no new ids. Validation by the single implementation
  agent (lightweight workflow, no independent review cycle) remains as recorded:
  13/13 debug and release canonical linalg tests, parity clean, targeted rustdoc
  and diff/format checks passed. Detailed commands remain in the status log
  below. The main session inspected the full 9-file diff and accepted scope
  without another review cycle.
- G3a API-documentation regulation (2026-12-18): ACCEPTED and committed as
  `64458bd8`. It extends `api-doc-conventions` to a bounded
  user-facing linalg profile, separates navigation references from semantic
  evidence pins, adds a 69-row checklist covering all 38 linalg families and
  associated floors, and records the G3b exemplar gate. Semantic review found no
  Critical/Major issue; all four minor semantic and six readability findings were
  resolved by delta review. Main validation passed. See
  [G3A-API-POLICY.md](G3A-API-POLICY.md).
- G3b linalg exemplar (2026-12-18): `eigh`/`eigvalsh`, `EighResult`, `EighArgs`,
  per-family `duplicate!` doc attachment, real Faer/OpenBLAS examples,
  `doc_draft`/doctest CI, and the differences registry are implemented. GLM
  semantic review found two Major device-behavior issues; those and all other
  semantic/readability findings were fixed by Kimi delta. Main validation passed
  16 `doc_draft`, 16 doctests, and 86 integration tests. The package is ACCEPTED
  and committed as `e3827d62`. See [G3B-EIGH-EXEMPLAR.md](G3B-EIGH-EXEMPLAR.md).
- G3c-initial core/facade polish (2026-12-18): implementation, independent
  semantic/readability review, Kimi delta finalization, and final validation are
  complete. The six-file diff synchronizes backend/builder/generalized-form
  wording, states the Array API 2025.12 target and evidence owner, fixes
  `PinvRtol`, removes four redundant-link warnings, and reduces the linalg
  backend notes from 163 lines to a compact section. Removed detail is preserved
  in trajectory staging. The package is ACCEPTED and committed as `ed90ff85`. See
  [G3C-CORE-FACADE.md](G3C-CORE-FACADE.md).
- G2 IA skeleton (2026-12-18): the 14-path bilingual package adds `/docs`,
  `/docs/quickstart`, `/docs/reference`, API navigation, stable anchors, and one
  asserted quickstart listing. Fundamentals keeps its route without the duplicate
  welcome program. Independent semantic and translation reviews found no
  Critical/Major issue; all raised findings were resolved by Kimi delta. Cleaned
  EN/ZH builds, 67 listing tests, current-source facade doctest, and static route/
  link/sidebar checks pass. The package is ACCEPTED and committed as `a0002a4d`.
  See [G2-IA-SKELETON.md](G2-IA-SKELETON.md).
- Historical next action (2026-12-18, superseded): Phase 3 was selected before
  the user-guide phases. Its comprehensive linalg + core revamp has since been
  completed; see `PHASE3-API-REVAMP.md`.
- Archived local stub (do not inspect): `261216/docs-revamp`, previously
  reviewed at `3db63496090091c176836ef975bc1e2845ac5f19`.

The maintainer's current instruction supersedes the historical salvage guidance:
do not inspect, diff, merge, cherry-pick, or dispatch agents against the archived
implementation branch. The existing findings remain historical decision input;
the branch itself is not a work source.

## Documents

- [API-POLICY-MAINTENANCE.md](API-POLICY-MAINTENANCE.md): completed and validated
  post-revamp API policy audit, change-routing checklist, review disposition,
  tracking-integrity repair, authorized policy commit, scoped prelude follow-up,
  and remaining separately scoped anomalies.
- [CHARTER.md](CHARTER.md): the reviewed WP0 / G0 charter, generally accepted by
  the maintainer with dynamic adjustments allowed.
- [G1-BASELINE.md](G1-BASELINE.md): self-contained source, claim, metadata,
  translation, CI/evidence, publication, and first-diff inventory audited at
  `3be5e4e0`, with implementation committed as `bac97ba6` and `7e88c4fc` on
  `bc55b5b4`, the cheatsheet rebuild committed as `64150070`, and the trust
  repair committed as `39cecef0`; formal G1 gate CLOSED/ACCEPTED on 2026-12-18,
  with the acceptance and trust-repair record in §13 and §16.
- [CHEATSHEET-REDESIGN.md](CHEATSHEET-REDESIGN.md): approved book/rustdoc split,
  comprehensive quick-reference organization, internal evidence aids,
  maintainer decisions, staged gates, and completed implementation, validation,
  and commit status for the separate cheatsheet redesign.
- [CHEATSHEET-OUTLINE.md](CHEATSHEET-OUTLINE.md): complete grouped 374-row
  implementation outline (65 subgroups), committed at `a724748c`; a historical
  implementation plan, not a public page.
- [CHEATSHEET-MOCK.md](CHEATSHEET-MOCK.md): reviewed 14-row Creation style
  example, used as presentation input rather than a coverage target.
- [cheatsheet-drafts/](cheatsheet-drafts/): 17 source-verified English fragments
  and [REVIEW-ISSUES.md](cheatsheet-drafts/REVIEW-ISSUES.md), the internal
  integration review notes committed at `c5350538`. Those notes are a snapshot
  from before grouped review; final counts and outcomes are in the status log
  below.
- [Inventory index](cheatsheet-inventory/README.md): neutral index of the
  completed core and linalg export/functionality evidence artifacts, committed
  at `1d054368`.
- [FINDINGS.md](FINDINGS.md): what the branch review established, what to
  salvage, and what to change.
- [ROADMAP.md](ROADMAP.md): the staged program, acceptance gates, and the first
  work package.
- [PHASE5-ROUTING-RELEASE.md](PHASE5-ROUTING-RELEASE.md): current routing
  decision, complete offline release-candidate evidence, CUDA/HIP runtime runs,
  review links, and the remaining post-publication checklist.
- [PHASE5-LLMS-ROUTING.md](PHASE5-LLMS-ROUTING.md): maintainer's future-consumer
  clarification, source-comment convention, docs.rs decision, and final curated
  routing validation.
- [G3A-API-POLICY.md](G3A-API-POLICY.md): current API-doc regulation, audit,
  linalg profile rationale, 38-family inventory, review dispositions, validation,
  and G3b boundary.
- [G3B-EIGH-EXEMPLAR.md](G3B-EIGH-EXEMPLAR.md): final exemplar routes, every
  semantic/readability disposition, test counts, rendered-link checks, and known
  environment diagnostics.
- [G3C-CORE-FACADE.md](G3C-CORE-FACADE.md): accepted core/facade package,
  source evidence links, simplification decision, review routes, dispositions,
  and final validation.
- [G3C-CHEATSHEET-DETAILS.md](G3C-CHEATSHEET-DETAILS.md): temporary staging of
  removed backend detail for later per-family doc batches, not public policy or
  canonical documentation.
- [G2-IA-SKELETON.md](G2-IA-SKELETON.md): bilingual IA package, source evidence,
  integrated route/quickstart plan, independent reviews, delta dispositions, and
  final validation.
- [G3C-CORE-FACADE.md](G3C-CORE-FACADE.md): authorized core/facade package,
  source evidence links, simplification decision, review routes, dispositions,
  and final validation.
- [G3C-CHEATSHEET-DETAILS.md](G3C-CHEATSHEET-DETAILS.md): temporary staging of
  removed backend detail for later per-family doc batches, not public policy or
  canonical documentation.
- [SUBAGENT-POLICY.md](SUBAGENT-POLICY.md): adjustable documentation-specific
  model routing, batch-scoped agent reuse, review stages, and automation gates.
- [Research synthesis](../2026-12-16-doc-harness-research/SYNTHESIS.md):
  external research and the original target model.
- [Grill outcome](../2026-12-16-doc-harness-research/GRILL-OUTCOME.md):
  decisions accepted before the first implementation.
- [External-pattern review](../2026-12-16-doc-harness-research/REVIEW-EXTERNAL-PATTERNS.md):
  primary-source comparison behind the revised presentation recommendation.
- [Old implementation plan](../2026-12-16-doc-harness-research/IMPLEMENTATION-PLAN.md):
  historical plan for the reviewed vertical slice, not the plan for this reset.

## How a future session starts

1. Read this file, `FINDINGS.md`, and `ROADMAP.md` before inspecting code.
2. Read the current workspace and repository instructions, including
   `AGENTS.local.md`, the trajectory `CLAUDE.md`, and the trajectory memory
   index. Instructions may have changed since this handoff.
3. From this task directory, verify the RSTSR checkout:

   ```bash
   cd ../../rstsr
   git status --short --branch
   git branch --show-current
   git rev-parse HEAD
   ```

   Expected branch: `261217/docs-revamp`. Expected current HEAD: `75c1dff1`,
   with 28 commits above the documentation pin `34914659` and a clean worktree.
   Upstream ahead/behind counts may change and do not update the pin. Any dirty
   paths or another HEAD need inspection. The historical initial pin was
   `1034c73e618f697f800379491b0f395e35d7ddcf`. If current state differs, inspect
   the intervening session history rather than resetting or switching branches.
4. Fetch `origin main` only to record upstream movement and re-check affected
   facts. Do not rebase, pull, merge, or update the pin without an explicit
   maintainer instruction. The maintainer explicitly wants no current rebase or
   `main` integration while CUDA behavior changes are ongoing; future `main`
   integration and affected doc updates are separate.
5. Start at the current **Immediate next action** below. Do not start with the
   capability harness, per-device pages, or an `llms.txt`.
6. Load the current skills relevant to the actual work. For linalg API work, use
   the current working-tree `api-doc-conventions` skill and its
   `references/linalg-traits.md` profile. The old `book-doc-conventions` skill is
   not current policy.

## Immediate next action

Phases 1-3 and the Phase 5 pre-publication package are complete. Phase 4 remains
conditional. No new implementation package is selected.

Immediate next action: after the maintainer explicitly publishes/merges the
branch and releases the corresponding crates, run only the bounded external
synchronization, deployed-book, and exact-docs.rs checklist in
[PHASE5-ROUTING-RELEASE.md](PHASE5-ROUTING-RELEASE.md). Do not push, open a PR,
release, or alter publication settings without explicit authorization for that
action.

## Working rules

- Do not change public API or runtime behavior in the documentation campaign.
  Split discovered runtime defects into separate changes.
- Keep the book, rustdoc, ledger, and machine JSON responsibilities distinct.
  Do not create a second prose API reference.
- Use function-first capability lookup. Device pages explain device concepts
  and deltas; they are not exhaustive audit reports by default.
- Keep API device blocks concise and locally unambiguous. Move full evidence,
  route detail, CI commands, and manual logs to an audit page or JSON.
- One fact has one canonical home. Permanent policy must not repeat volatile
  per-function or per-device facts.
- Generate only what has a named consumer. Prefer a compact ledger and small,
  composable checks over a large documentation platform.
- English is canonical; changed English book pages and their zh-hans
  counterparts land together with independent semantic and translation review.
- Documents are assumed AI-generated (D2). Remove `ai_generated` and
  `translated` from touched pages rather than maintaining per-page mappings;
  retain `reviewed` only when truthful and never infer human review from agent
  review. Independent semantic review and maintainer acceptance remain required.
- Unversioned docs.rs links and temporarily broken URLs are allowed for this
  campaign (D5), superseding the earlier exact-version / no-`/latest` rule.
- Limit em dashes (`—`) in new or changed prose; prefer short sentences, commas,
  colons, or parentheses. Writers apply this and readability reviewers check it.
- Keep prominent surfaces positive and accurate without amplifying minor
  weaknesses. Leave detailed limitations in API documentation, while retaining
  any material qualification needed to avoid an overclaim. `rstsr-faer-py` has
  near-full Array API conformance, with Rust-specific remaining differences
  documented there rather than emphasized in the README.
- Do not add an AI routing surface until content, data, and versions are stable.
- Do not start an automated workflow, commit or push RSTSR, open a PR, or merge
  without the user's explicit authorization for that action.
- Do not reference this trajectory repository from tracked RSTSR code or docs.
- For this documentation campaign, use `SUBAGENT-POLICY.md` instead of the
  general code-implementation routing in `AGENTS.local.md`, including the general
  MiniMax/Kimi prohibition. The maintainer restored this documentation-only
  authority on 2026-12-18; the supersession recorded in `f6d18642` was not
  authorized. Code feature/bug-fix, runtime, numerical, device, and performance
  tasks still follow the current general `AGENTS.local.md` routing. Prefer
  batch-scoped reuse for useful scouts/writers and fresh reviewers when
  independence or context freshness matters; do not make every specialist
  permanent.
- The main session coordinates and integrates rather than doing heavy delegated
  work. Keep the charter, templates, first exemplars, and stage gates
  human-adjusted before expanding automation.
- Delta review is the finishing stage: its agent reviews only the reviewers'
  outputs and raised findings, rejects false alarms, and applies final code or
  documentation edits. It does not independently re-review the artifact or seek
  new issues. The main session then checks only scope and authorization drift,
  validation evidence, and project status; no further review cycle runs by default.
- Update this README's status and next action after every work session.

## Current status log

> **Reading note:** entries are chronological. The final three 2026-12-18
> entries record formal G1 acceptance, completion of the canonical documentation
> trust repair, and the trust-repair commit `39cecef0`; the final entry records
> the current G2 clarification next action. They supersede earlier statements
> that formal G1 acceptance was pending, that the trust repair was in progress or
> uncommitted, that a trust-repair commit was not authorized, and the earlier
> maintainer-review/rebase next step. Implementation and validation history is
> preserved in place.

### 2026-12-17 — initialization

- Fetched `origin/main` and created `261217/docs-revamp` at `1034c73e`.
- Created this task directory and recorded the review findings and roadmap.
- No implementation, RSTSR diff, tests, commit, push, or PR followed.
- Previous review validation applies only to old HEAD `3db63496`, not to the
  new base; see `FINDINGS.md` for details.

### 2026-12-17 — documentation orchestration policy

- Read the reset plan, retained decisions, API-doc policy, and external research
  synthesis. Verified that RSTSR remains on `261217/docs-revamp` at the pinned
  `1034c73e` with a clean worktree.
- Recorded the maintainer's documentation-specific subagent routing in
  `SUBAGENT-POLICY.md`; all requested routes and reasoning efforts were live when
  checked. This task-local policy explicitly overrides the general
  code-implementation routing for this campaign only.
- Added long-lived specialist reuse, independent semantic review, readability
  review, and delta triage. Semantic review explicitly covers both code and
  whether documentation reflects actual code behavior. Template-driven automation
  remains gated on accepted human-adjusted charters, templates, and exemplars.
- Marked the other implementation branch as an archived local stub that must not
  be inspected. No subagents were dispatched and no RSTSR files were changed.
- Next action remains **WP0 / G0 only**: prepare `CHARTER.md` here for maintainer
  review; do not edit RSTSR before charter acceptance and an explicit request.

### 2026-12-17 — WP0 / G0 charter ready for acceptance

- Created [CHARTER.md](CHARTER.md) through the documentation-specific pipeline:
  DeepSeek-V4.1-Flash (`high`) scouting, MiniMax-M4 (`high`) drafting,
  GLM-5.4 (`high`) documentation-to-code/spec semantic review, Kimi K3.1 Pro
  (`low`) readability review, and Kimi K3.1 Pro (`high`) delta triage and final
  revision.
- Semantic review found no authority or safety blocker and identified five
  correctness/internal-consistency fixes plus optional improvements. Readability
  review requested five focused improvements. The delta finisher accepted and
  addressed all findings proportionately, rejected none as false alarms, and
  deferred only genuine later-stage choices. No further review cycle was run.
- The maintainer clarified that delta review may apply final writing revisions
  and finishes the task; `SUBAGENT-POLICY.md` now records that responsibility.
- Final charter: 252 lines. The delta finisher completed an end-to-end
  consistency read and `git diff --check`; the lead verified scope and
  authorization boundaries only. No code tests were needed for this planning
  artifact.
- RSTSR remains clean on `261217/docs-revamp` at pinned `1034c73e`. No RSTSR
  file was edited, no implementation or trust inventory was started, and no
  commit, push, PR, merge, or automated workflow occurred.
- Next action: maintainer review and G0 acceptance of `CHARTER.md`. After
  acceptance, produce only its §7 baseline/trust inventory here; a separate
  explicit implementation request remains necessary for any RSTSR diff.

### 2026-12-17 — G0 accepted and agent-lifetime policy adjusted

- The maintainer generally accepted `CHARTER.md`, permitting dynamic adjustments
  when needed. Marked its checklist accepted and moved the next action to the
  trajectory-only §7 baseline/trust inventory. No RSTSR implementation was
  authorized.
- Checked installed DSH 0.3.0-rc.2 documentation for subagent continuation and
  compaction. Local continuable agents can resume through `send_message`; the
  exposed parent controls cannot manually compact a selected child. `/compact`
  targets its invoking agent and automatic pressure compaction remains per-Session.
- Adjusted `SUBAGENT-POLICY.md` from blanket long-lived specialists to selective
  batch-scoped reuse. Scouts/writers may retain stable context; fresh reviewers
  are preferred for new gates, independent decisions, stale baselines, or context
  drift. Durable evidence belongs in task artifacts rather than only child history.

### 2026-12-17 — G1 baseline and trust inventory finalized

- Re-fetched `origin/main` and incorporated merged PR #217. Fast-forwarded the
  clean RSTSR branch from initial `1034c73e` to `3be5e4e0`; no book, README,
  linalg/core, CI, policy, or manifest paths changed in that merge.
- Collected disjoint read-only evidence with DeepSeek-V4.1-Flash (`high`) scouts
  for API/reference pins, book/README claims and translations, and
  infrastructure/publication/CI. A targeted delta scout re-checked PR #217's
  documentation and manual-evidence effects at the merged baseline.
- Reused MiniMax-M4 (`high`) to draft one consolidated report, then ran fresh
  GLM-5.4 (`high`) semantic review and Kimi K3.1 Pro (`low`) readability review.
  Fresh Kimi K3.1 Pro (`high`) delta review finalized the report with no further
  review cycle. One citation suggestion was rejected after source verification;
  all other material findings were addressed or explicitly retained as decisions.
- Final `G1-BASELINE.md`: 489 lines and self-contained. It records 37 claims (31
  stale/unknown), metadata/provenance and translation baselines, CI/evidence
  distinctions, live publication facts, PR #217 changes, G3 reference leads,
  D1–D8 dispositions, and bounded trust-repair groups. Temporary scout packs were
  removed after the report ceased to depend on them.
- No RSTSR tracked source was edited and no builds or tests were run for this
  inventory. RSTSR remains clean at `3be5e4e0`, equal to `origin/main`. No commit,
  push, PR, or automated workflow followed the inventory.
- Next action: maintainer acceptance/amendment of the inventory and D1–D8
  dispositions. Trust-repair edits require a separate explicit implementation
  request; split packages and held rows do not close G1.

### 2026-12-17 — G1 decisions resolved and delta policy clarified

- The maintainer resolved D1–D8: use `0.11.0-alpha.1`; assume future documents
  are AI-generated and remove `ai_generated`/`translated` rather than mapping
  them; introduce a distinct crate-facing `rstsr/readme.md` (recorded as the D3
  interpretation); apply the maintainer's BLAS backend status wording; allow
  unversioned docs.rs links and broken URLs; accept generalized-eigh corrections;
  retain performance sentences for later benchmarks; and ship K separately.
- Updated `G1-BASELINE.md` (509 lines) and `CHARTER.md` (290 lines) to apply all
  decisions consistently. The initial package is A–J, L, M; K is a separate
  follow-up. No row waits on a maintainer decision, but no RSTSR implementation
  is authorized until a separate explicit request.
- Clarified future delta review: review only the reviewers' outputs and raised
  findings, reject false alarms, and apply final code/documentation edits. Delta
  review does not independently re-review the artifact or search for new issues.
  Updated `SUBAGENT-POLICY.md`, this README, and trajectory memory.
- No builds/tests, RSTSR edits, commits, pushes, PRs, or automated workflow
  followed this decision-recording step. RSTSR remains clean at `3be5e4e0`.

### 2026-12-17 — Initial G1 trust-repair implementation validated

- The maintainer explicitly authorized implementation of A–J, L, M. Three
  MiniMax-M4 (`high`) writers implemented disjoint README, core-book, and
  fundamentals scopes. The lead replaced `rstsr/readme.md`'s symlink with a
  regular crate-facing file before writing, preserving the root README.
- Fresh GLM-5.4 (`high`) semantic review found two introduced regressions
  (the C35 link and `into_contig` flattening advice) and verified the remaining
  behavior/source fidelity. Kimi K3.1 Pro (`low`) readability review suggested
  targeted restructuring. Fresh Kimi K3.1 Pro (`high`) delta review applied all
  raised findings without an independent re-review or another review cycle.
- Final scoped diff: 22 paths, 421 insertions, 132 deletions. K, runtime/API,
  manifests, CI, policy, `01-tensor_creation`, `order-issue`, and
  `fundamentals/index` are unchanged. `git diff --check` and the out-of-scope
  guard pass.
- Validation passed: bilingual Docusaurus production build; 67 book-listing
  tests with zero failures (released 0.10.4 dependencies, not current-main
  evidence); and crate-facing rustdoc for workspace 0.11.0-alpha.1. `npm ci`
  emitted only locked-dependency deprecation warnings.
- G1 remains open for the separate K follow-up and a disposition for old
  metadata on `order-issue`, `fundamentals/index`, and `01-tensor_creation`
  (approved sweep or scope amendment). No RSTSR commit, push, or PR occurred.

### 2026-12-17 — Presentation rules and small follow-up

- The maintainer clarified that `rstsr-faer-py` has near-full Array API
  conformance, with a few remaining differences including Rust language and
  type-system constraints. Updated the root/crate/PYPI README statement and
  removed detailed minor indexing limitations from the prominent feature list.
- Added writing rules to `SUBAGENT-POLICY.md`, this README, and memory: limit
  em dashes in changed prose, and do not amplify minor weaknesses on prominent
  surfaces. Writers apply these rules and readability reviewers check changed
  content. Detailed constraints remain in API documentation without hiding
  material caveats.
- Re-activated the review-implementator for the small edits rather than starting
  another review cycle. No added line in the final 22-path diff contains an em
  dash. Root and crate README content stays aligned except for the intentional
  agent section, and the PYPI body remains synchronized.
- Re-ran the bilingual book build and crate-facing rustdoc successfully. The 67
  book-listing tests required no rerun because only prose changed. Final diff:
  22 paths, 421 insertions, 132 deletions; still uncommitted.

### 2026-12-17 — Advanced-indexing demos deferred to future work

- The maintainer clarified that advanced indexing is already implemented and
  that `04-indexing` already contains many basic-indexing examples. Because
  indexing is important and NumPy teaches advanced indexing through examples,
  the book still needs real advanced-indexing demos rather than rules alone.
- Recorded a required G6 item for a dedicated `Advanced indexing` section in
  the English and zh-hans `04-indexing` pages. Deterministic runnable listings
  must use real output and assertions for `array_index` gather (shape and owned
  result), mixed basic + advanced broadcast/result placement, a boolean mask,
  and `array_index_assign` scatter. Helpers are optional only for distinct
  teaching behavior.
- Detailed limitations remain in API docs. Order-dependent examples must be
  tested in each affected mode or left to API docs. The work requires the
  adopted listings target, listings and bilingual-book validation, independent
  shape/order/ownership semantic review, and translation parity. Consider a
  focused follow-up after G1/K if the maintainer prioritizes indexing.
- Planning records only: no advanced-indexing demo or RSTSR file was changed,
  and no commit followed.

### 2026-12-17 — Tensor/device conversion deferred to G6

- The maintainer requested a `Tensor and device conversion` subsection in the
  English and zh-hans `02-structure_and_ownership` pages, placed between the
  `Vec<T>` and scalar conversion sections. A cross-link from the existing
  non-CPU-utilities sentence will distinguish host gathers from device moves;
  no standalone page is planned yet.
- Recorded future-writer requirements for the extension methods,
  target-dependent ownership/copy behavior, layout/order qualifications,
  `same_device` caveat, supported device edges, and distinctions among host
  `Vec` gathers, backend buffers, pointers, and any-rank device transfers. The
  existing order-switching example should be reused rather than duplicated.
- New examples require the adopted listings target, real output, assertions,
  bilingual parity, and independent semantic review. Prefer CPU-only tested
  examples and require device-gated evidence for GPU runtime claims. See
  [ROADMAP.md](ROADMAP.md) G6 for details.
- Planning records only: no prose/example implementation or RSTSR file change
  occurred, and no commit followed.

### 2026-12-17 — Device-transfer acknowledgment added

- At the maintainer's request, the English and zh-hans `02` info blocks now
  acknowledge device transfer without waiting for G6. The lead identifies the
  existing utilities as host-conversion/raw-buffer utilities. One added bullet
  names `to_device`, `into_device`, and `change_device` for device-to-device
  moves, including host-to-device and device-to-host, and states that shape and
  element type are preserved while ownership and copying depend on the source
  and target devices. Equivalent ZH wording was added; existing conversion
  bullets remain unchanged.
- The full ownership/device-edge lesson remains deferred to G6. Bilingual
  `npm run build` passed afterward. No listing tests required rerunning because
  no example code changed. Final diff: 22 paths, 421 insertions, 132 deletions;
  no commit occurred.

### 2026-12-17 — Initial G1 package committed and rebased

- The maintainer authorized `git commit and proceed`. After the recorded
  validation, the initial 22-path package was committed as `ecced772` (`book:
  repair user documentation trust baseline`).
- Before commit, `origin/main` advanced to `bc55b5b4e8efd75be1b99155d507ed85d8c31d7e`
  (`rstsr-core (feat): add device-ready unraveled arg reductions`), without
  overlapping the documentation paths. The commit rebased cleanly onto that
  baseline; final commit `bac97ba6` retains the same diff of 22 paths, 421
  insertions, and 132 deletions.
- RSTSR is clean on `261217/docs-revamp`, ahead 1 of `origin/main`, with no
  push. The initial package is implemented, validated, accepted, and committed.
- The lead explicitly told the maintainer the next sequence: separate K
  `numpy-cheatsheet` repair, then a separate small metadata-only batch for
  `order-issue`, `fundamentals/index`, and `01-tensor_creation`. Neither is
  done; G1 remains open until those changes are accepted.

### 2026-12-17: K and metadata repairs committed

- K completed exactly the English and zh-hans `numpy-cheatsheet` files. Fresh
  GLM-5.4 semantic review found no blocker and two minor wording issues:
  overbroad `_axes`/`_with_args` coverage for cumulative-scan families and a
  link to nonexistent advanced-indexing examples. Kimi readability suggested
  concise positive wording. Fresh Kimi delta applied only those findings,
  including concise indexing text, positive `EighArgs`/`expm` scopes,
  reduction-family qualification, and clearer offset endpoints. C35 was a
  verified false alarm and stayed unchanged, as did C29.
- The separate metadata batch changed only `rstsr_meta` on `order-issue`,
  `fundamentals/index`, and `01-tensor_creation` in English and zh-hans, with
  every content byte preserved.
- The combined follow-up is 8 paths, 48 insertions, and 46 deletions. Bilingual
  `npm run build` and `git diff --check` passed. All 13 English and 13 zh-hans
  user pages now have the current date/version metadata, no
  `ai_generated`/`translated`, and no old `0.3.5` metadata. No listing anchors
  changed, so the previous 67-test result remains applicable.
- Committed as `7e88c4fc` (`book: complete cheatsheet and metadata trust
  repairs`) on `bac97ba6`. RSTSR is clean, ahead 2 of `origin/main` at
  `bc55b5b4`, and unpushed. G1 implementation is complete; formal closure is
  pending maintainer acceptance.
- The maintainer acknowledged the major NumPy-cheatsheet redesign as a separate
  dedicated work package. A design scout is researching the full
  export/functionality inventory, NumPy/SciPy mapping, and a concise table
  format inspired by xtensor/NumSharp. It is not part of K, and no redesign
  implementation was authorized by this commit. See ROADMAP.

### 2026-12-17: Cheatsheet design brief ready for approval

- Revised [CHEATSHEET-REDESIGN.md](CHEATSHEET-REDESIGN.md) from the maintainer's
  direct corrections. The book is an xtensor-like quick reference with broad
  function coverage and terse cells, not a lightweight-parity document. The
  canonical rustdoc test/parity triad is a different document type and a useful
  reference, not the book's source-of-truth contract. No second prose API
  reference, dashboard, new parity harness, or initial MDX generation is
  proposed.
- Removed the fixed row limit, fixed group count, canonical-subset rule, and
  canonical-first Markdown/Rust/Python requirements. Use a TOC with flexible
  groups/subgroups. Status/caveat text is optional and only for meaningful
  differences. E0-E4 remain internal inventory aids, never public badges;
  publication requires no per-row test or parity evidence. Validation uses
  inventory consistency, semantic spot-checks, i18n/build checks, and review.
- Staged work is inventory, TOC/grouping and one Creation style-mock approval,
  then comprehensive implementation by groups. The mock demonstrates style
  only. Remaining maintainer choices are organization, baseline/optional
  backends, `tensor_from_nested!`, concise status style, and old-content/listing
  handling. API docs own detailed semantics.
- Two read-only inventory agents were already asked for core and linalg
  artifacts under `cheatsheet-inventory/`. No book rewrite is authorized, and
  pending G1 acceptance remains separate. This planning update did not edit
  RSTSR or create a commit.

### 2026-12-17: Inventory and Creation style mock reviewed

- Completed both inventory efforts: core has 1062 export rows, 165 families,
  and 25 candidates; linalg has 388 rows, 38 families, and 20 candidates. The
  [inventory index](cheatsheet-inventory/README.md) is concise and neutral.
- [CHEATSHEET-MOCK.md](CHEATSHEET-MOCK.md) now contains a 14-row Creation style
  example following the corrected comprehensive, terse, xtensor-like model.
  It has no row cap or fixed grouping contract, no canonical-subset or per-row
  parity/evidence requirement, and uses optional concise status only where
  useful.
- Fresh GLM-5.4 semantic review found all 14 calls valid and five wording
  corrections. Kimi readability found the mock suitable and suggested baseline
  and cleanup changes. Fresh Kimi delta applied all findings: blank-status
  legend, `eye`/`diag`/`tril`/`triu`/`from_scalar`/`arange` caveats, proposed
  DeviceFaer + linalg + RowMajor baseline, and removal of the distracting defect
  catalogue. No builds or tests were needed for this planning mock.
- Next is maintainer approval of the mock and the five presentation choices
  listed in Immediate next action. No book rewrite is authorized. G1 formal
  acceptance remains separately pending, and no commit occurred.

### 2026-12-17: Comprehensive-cheatsheet direction approved

- The maintainer approved five presentation decisions: optional `sci`/`dlpack`
  and similar surfaces belong in a miscellaneous special group, with `einsum`
  in its own concise group; no global DeviceFaer/backend presentation, per-row
  backend tags, or backend columns; `tensor_from_nested!` is included with
  limited-use guidance; optional concise status text and working line
  separators are accepted; and old tables, prose, fences, listing anchors, and
  extension rows may be freely adapted or replaced.
- Device coverage needs no note when a group/subgroup works on all devices.
  Otherwise use only a short some/mixed group or subgroup note and leave detail
  to API docs. Distinct functions receive distinct rows, including `zeros` versus
  `ones` and `fromfunction` versus `frombuffer`. Show useful equivalents for the
  latter two, using `arange`/`into_shape`/`mapv` composition and
  `asarray((buf, shape, &device))` respectively, subject to semantic
  verification rather than claiming `not available`.
- The implementation direction is approved. Next is a complete grouped outline
  from the 165 core and 38 linalg family maps, followed by comprehensive EN+ZH
  implementation, independent grouped review, delta edits, and validation. Keep
  the TOC at the top, cells terse, raw inventory/E0-E4 internal, and no row cap
  or per-row parity/evidence requirement. No book rewrite has occurred, and G1
  acceptance remains separately pending.

### 2026-12-17: Comprehensive cheatsheet implemented, reviewed, and validated

> **Superseded for RSTSR state:** the uncommitted worktree state recorded in
> this entry was later committed as `64150070`; see the 2026-12-18 commit entry
> at the end of this log. The implementation, review, and validation history
> remains valid.

- Trajectory artifacts: inventories and Creation mock were committed at
  `1d054368`; the approved 374-row outline and design updates at `a724748c`;
  the 17 English fragments and internal integration notes at `c5350538`; this
  completion status record was committed at `f6d18642`. `REVIEW-ISSUES.md` is
  a pre-grouped-review integration snapshot; the final outcome is recorded here.
- English pipeline: 17 source-verified fragments were integrated into
  `book/docs/numpy-cheatsheet.mdx`. Splitting bundled distinct functions
  produced 453 rows. Four fresh GLM-5.4 (`high`) grouped semantic reviews plus
  readability review found 13 must-fix items and optional findings. The
  must-fix set covered `frombuffer`/`fromfunction`/`fill_diagonal`/`from_scalar`,
  integer division, `std`, inherent `add`, remainder, missing device behavior,
  iterator receivers and orders, and the `PinvResult` path. A
  DeepSeek-V4.1-Flash (`max`) delta pass applied them and concise readability
  changes, reaching 457 rows. It rejected the generalized SciPy `eig` both-sides
  suggestion as a false alarm, added the 13 explicit stable TOC heading ids, and
  made the listing snippets self-contained. The real English build then passed
  clean.
- Final public page (English and zh-hans): 457 operation rows in 13 groups and
  65 subgroups; top TOC with 13 explicit stable ids; three columns
  `NumPy/SciPy | RSTSR | Status`; separate concise Einsum and Miscellaneous
  groups; device notes only at group or subgroup level; no global backend
  baseline, evidence badges, canonical-subset rule, or per-row parity
  requirement; distinct functions split into distinct rows; `tensor_from_nested!`
  included with restrained-use guidance.
- Listings: `book/listings/features-default/tests/numpy_cheatsheet.rs` retains
  the three used anchors (`example_asarray_nested_flatten`,
  `example_reshape_order_f_01`, `example_print_set_max_print`) and drops the
  unused nested, second order-F, and direct-BLAS anchors. Test function bodies
  are retained.
- ZH pipeline: DeepSeek-V4.1-Flash (`max`) translated the page with exact
  457-row/call/link/anchor parity. A fresh GLM-5.4 (`high`) translation review
  found two semantic terminology fixes (`不可失败` and `DLPack 宿主`) plus polish;
  a DeepSeek (`max`) delta pass applied them. Final ZH has exact call-cell parity
  and reviewed Chinese prose.
- Validation: `npm run build` in `book/` passed for English and zh-hans with no
  broken-anchor warnings. In `book/`,
  `RUST_BACKTRACE=1 RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 cargo test -- --test-threads=1`
  passed all 67 tests (0 failed). An initial plain `cargo test` failed at
  OpenBLAS/LAPACK link time because the validated environment was omitted; the
  retry with the known environment passed. Listings use released `rstsr` 0.10.4,
  not current main. No runtime or device tests were run and no runtime code
  changed.
- RSTSR state: branch `261217/docs-revamp` at HEAD `7e88c4fc`, ahead 2 and behind
  2 of `origin/main` because origin advanced. Exactly three files are dirty:
  `book/docs/numpy-cheatsheet.mdx`, its zh-hans current counterpart, and
  `book/listings/features-default/tests/numpy_cheatsheet.rs`. The diff is 1780
  insertions and 868 deletions; each language is 980 lines and about 72 KB, not a
  large-file-policy issue; `git diff --check` passed. The package is uncommitted
  pending explicit maintainer commit authorization for this new work package. Do
  not rebase or pull. No push or PR.
- Separate triage: potential runtime/API defects and stale canonical rustdoc
  claims noted in the inventory and review notes remain separate work; they were
  not fixed or asserted as runtime findings in this docs-only workstream.
- Routing: the current `AGENTS.local.md` supersedes the earlier MiniMax/Kimi
  routes and disables Kimi and MiniMax subagents. Planning, writing, translation,
  and delta work use `deepseek-account/deepseek-flash` at `max`; independent
  review uses `zai-coding-cn/glm-5.4` at `high`; re-review and triage use
  DeepSeek at `max`. The earlier cheatsheet fragments and mock used the old
  routes before this override arrived; do not dispatch them now. Formal G1
  acceptance remains separately pending.
- Next action: maintainer review and an explicit commit instruction for this
  package; rebase or pull only if the maintainer also requests it. Keep the
  no-push/no-PR policy. G1 formal acceptance remains separate.

### 2026-12-18: Targeted cheatsheet revisions applied and validated

> **Superseded for RSTSR state:** the uncommitted worktree state recorded in
> this entry was later committed as `64150070`; see the commit entry below. The
> revision details remain valid.

- The maintainer requested seven targeted revisions to the cheatsheet; all seven
  were applied in English and zh-hans on top of the uncommitted comprehensive
  rewrite, in the same three dirty RSTSR files. This supersedes the 2026-12-17
  counts above where they differ.
- Revisions:
  1. Clear independent multi-call RSTSR cells now use `<br/>` lines. The pass
     made 141 separator-only conversions plus later target cells; each file now
     contains 215 `<br/>` occurrences.
  2. The slice row prefers `a.i`/`a.i_mut` with `into_slice` as the consuming
     exception. A post-table note explains the associated/free aliases and that
     `slice!` constructs an indexer, not the slice function.
  3. The `mask_select`/`bool_select` rows add source-valid `array_index`
     alternatives plus axis and carrier caveats (`bool_select` takes a host
     `bool` array or `Vec`, `mask_select` a `bool` tensor, and `array_index`
     either).
  4. The reshape note explains the per-device `RowMajor`/`ColMajor` default and
     different value orders, and directs NumPy `order` semantics to explicit
     `reshape_with_args`.
  5. The Einsum note adds `rt::cuda::einsum`/`rt::hip::einsum`,
     cuTENSOR/hipTensor availability and linking, the HIP baseline f32 probe,
     fallible `UnImplemented` behavior, and the trait-in-scope requirement for
     in-place `einsum_from`.
  6. The dense-linalg Builders table was replaced by four list items with
     multiline Rust fences, preserving `eigh`/`eigvalsh`/`svd`/`svdvals` and
     caveats including the optional `EighArgs` `.b` generalized problem.
  7. The DLPack code shows direct calls without literal `unsafe` blocks while
     retaining the unsafe pointer, unique-access, and deleter-exactly-once
     prose. The ownership `force_mut` row outside DLPack is unchanged in that
     pass; its status wording is refined in the terminology addendum below.
- Review and delta: a fresh GLM-5.4 (`high`) targeted review confirmed all call
  forms and found builder `.b` and mask-carrier clarifications plus optional
  HIP/einsum_from/DLPack deleter/slice-annotation and zh-hans terminology
  fixes. A DeepSeek (`max`) delta pass applied all of them.
- Final pages: 1009 lines each; 64 operation tables with 455 operation rows
  across 13 groups and 65 subgroups (the former 2-row Builders table was
  intentionally removed); four builder list items with multiline Rust fences,
  seven total fences, 13 heading anchors, and 3 listing references; exact
  English/zh-hans code parity; no em or en dashes; `git diff --check` clean.
- Validation: `npm run build` in `book/` passed for English and zh-hans with no
  broken-anchor warnings. The listing file is unchanged since all 67 listing
  tests previously passed, so no rerun was necessary. No runtime or device tests
  were run and no runtime code changed.
- RSTSR state: branch `261217/docs-revamp` at HEAD `7e88c4fc`, ahead 2 and
  behind 3 of `origin/main`; no pull or rebase. The same three files are dirty
  only; the diff is 1794 insertions and 824 deletions, and each page is 1009
  lines (about 75-76 KB). No RSTSR commit, push, or PR; the package remains
  pending explicit maintainer authorization. Formal G1 acceptance remains
  separately pending.
- Trajectory status: the 2026-12-17 status record was committed at `f6d18642`;
  these 2026-12-18 targeted-revision status updates are uncommitted in the
  trajectory worktree.
- Next action: maintainer review and an explicit commit/rebase instruction if
  desired. Keep the no-push/no-PR policy and the separate G1 acceptance gate.

### 2026-12-18: Ownership and DLPack terminology refinement (addendum)

> **Partially superseded:** the terminology and validation results below remain
> current, but the uncommitted-worktree state in the last sentence was
> superseded by commit `64150070`; see the commit entry below.

- The maintainer rejected `逃生舱` as uncommon technical language. The final
  English ownership status is
  `conditional: unsafe forced mutable access; the caller must guarantee unique access`;
  the zh-hans status is
  `有条件：通过 unsafe 强制获取可变访问；调用者必须保证独占访问`. The DLPack note now
  says mutating an imported tensor requires `a.force_mut()`, which unsafely
  provides mutable access, and that the caller must guarantee unique access; the
  zh-hans note says the equivalent. The pages contain no `escape hatch` or
  `逃生舱` wording, and the wording deliberately avoids inaccurate lifetime or
  ownership-transfer framing.
- Structure and counts are unchanged: 1009 lines each, 64 operation tables, 455
  operation rows, 13 groups, 65 subgroups, four builder list items, seven total
  fences, 13 heading anchors, and 3 listing references. The final
  post-terminology `npm run build` in `book/` completed successfully for EN and
  zh-hans with no warnings or broken anchors. The listing file and 67-test
  result are unchanged, and no runtime or device tests were run. RSTSR state is
  unchanged: ahead 2 and behind 3 of `origin/main`, the same three dirty files,
  and no commit, push, or PR; next action remains maintainer review and an
  explicit commit/rebase instruction if desired.

### 2026-12-18: Cheatsheet committed as 64150070

> **Next-step superseded:** the maintainer-review/rebase next step recorded
> below was superseded by the formal G1 acceptance and the subsequent canonical
> trust-repair completion and commit entries; the commit and validation facts
> remain current.

- The maintainer authorized the commit with `Good. You can git commit, and tell
  me on the next step.` The exact three reviewed RSTSR files were committed on
  branch `261217/docs-revamp`: `book/docs/numpy-cheatsheet.mdx`, its zh-hans
  counterpart, and `book/listings/features-default/tests/numpy_cheatsheet.rs`.
- Initial commit `426ebd30` was immediately amended before any push solely to
  fix a body typo (`multilinear` -> `multiline`). The authoritative commit is
  `64150070addb0ab4723dec35672a1fcea85c6f1f` (`book: rebuild NumPy cheatsheet
  quick reference`), with 3 files changed, 1794 insertions, and 824 deletions.
- RSTSR state: the worktree is clean at `64150070` on `261217/docs-revamp`. The
  branch has three commits on top of the `bc55b5b4` baseline (`bac97ba6`,
  `7e88c4fc`, `64150070`) and reports ahead 3 and behind 3 of `origin/main`.
  No rebase, pull, push, or PR occurred. The earlier uncommitted-state entries
  above are historical and superseded by `64150070`.
- Validation remains: the final post-terminology `npm run build` in `book/`
  passed for English and zh-hans with no warnings or broken anchors; all 67
  listing tests passed with the validated environment; `git diff --check`
  passed. No runtime or device tests were run and no runtime code changed.
- Immediate next step: maintainer review of commit `64150070`, then explicit
  authorization/instruction to rebase the three-commit branch onto the advanced
  `origin/main` (or otherwise integrate it). Push to the `ajz34` fork and PR
  creation remain separate actions requiring explicit authorization.
- Trajectory status: these handoff updates remain uncommitted in the trajectory
  worktree.

### 2026-12-18: Formal G1 accepted; trust repair in progress

> **Trust-repair and next-action status superseded:** the in-progress
> trust-repair state recorded below was completed and committed as `39cecef0` in
> later entries; the G1 acceptance and preserved history remain current.

- The maintainer formally accepted G1 on 2026-12-18: `Accept G1. You are going
  to do the trust repair.` The formal G1 gate is CLOSED/ACCEPTED for the audited
  trust baseline, including the K/metadata commit `7e88c4fc`. This acceptance is
  only for the audited trust baseline, not the entire documentation campaign.
  The implementation and validation history and commits `bac97ba6` and
  `7e88c4fc` are preserved.
- Current RSTSR state: at the time of this record the worktree is clean at
  `64150070addb0ab4723dec35672a1fcea85c6f1f` on `261217/docs-revamp`, pinned to
  local baseline `bc55b5b4e8efd75be1b99155d507ed85d8c31d7e`, ahead 3 and behind 3
  of `origin/main`. No rebase, pull, push, or PR occurred. The maintainer
  explicitly wants no current rebase or `main` integration because CUDA behavior
  changes are ongoing; future `main` integration and affected doc updates are
  separate.
- Next task in progress: a lightweight bounded canonical documentation trust
  repair, delegated to one implementation subagent with no heavy review cycle.
  It is not complete, and its RSTSR changes are not authorized for commit yet.
  After it, the next formal roadmap phase is G2 (IA skeleton); required G6
  advanced-indexing demos follow G2, while device-conversion, linalg, and
  device-capability documentation waits for runtime integration as appropriate.
- This entry supersedes the earlier `maintainer review then rebase` next action
  and earlier statements that formal G1 acceptance was pending. The preserved
  implementation and validation history above remains intact.
- Trajectory status: these handoff updates remain uncommitted in the trajectory
  worktree.

### 2026-12-18: Canonical trust repair complete (uncommitted)

> **Commit status superseded:** the trust repair recorded below as uncommitted
> was committed as `39cecef0` (`docs: repair canonical reference claims`) in the
> final entry; its scope, fixes, validation, and main-session review remain
> current.

- The lightweight bounded canonical documentation trust repair is COMPLETE,
  uncommitted on pinned RSTSR HEAD `64150070` (`book: rebuild NumPy cheatsheet
  quick reference`). Exactly 9 modified files, 21 insertions and 19 deletions:
  `rstsr/src/docs/cheatsheet.md`,
  `rstsr-core/src/docs/api_specification.md`,
  `rstsr/src/docs/cheatsheet_linalg.md`,
  `rstsr-linalg-traits/src/blas_impl/eig.rs` and
  `rstsr-linalg-traits/src/blas_impl/eigvals.rs`,
  `rstsr-sci-traits/src/integrate/lebedev.rs`,
  `rstsr-core/src/docs/array_api_standard.md`,
  `rstsr/tests/cheatsheet_linalg.rs`, and `rstsr/tests/cheatsheet/parity.py`.
  No book, zh-hans, runtime, API behavior, backend/CUDA claims, or symlink
  changes.
- Fixes: invalid `dtype()`/`a==b` rows replaced with non-callable honest `(none)`
  rows; `Error` struct and `Result<T>`; numeric `f64::INFINITY` vector norm
  instead of `'inf'`; false NumPy/SciPy real-spectrum claims removed/corrected;
  Lebedev call signature and `5810`; TBLIS `tensordot_impl` link. The existing
  `matrix_power_rank_norm` test adds infinity norm assertion and parity prints
  `vector_norm_inf=4.0`; no new ids.
- Validation by the single implementation agent (lightweight workflow, no
  independent review cycle): `git diff --check` clean;
  `cargo test -p rstsr --test cheatsheet_linalg --features linalg` passed 13/13
  and the same test in release mode passed 13/13;
  `python3 rstsr/tests/cheatsheet/parity.py` clean; `cargo doc --no-deps` for
  `rstsr` with `linalg` clean with no warnings; `rstsr-core`,
  `rstsr-linalg-traits`, `rstsr-sci-traits`, and `rstsr-openblas` docs succeeded
  with only recorded pre-existing warnings unrelated to the edits; `rustfmt`
  check passed; rendered HTML spot-checked. The main session inspected the full
  9-file diff and accepted scope without another review cycle.
- RSTSR state: no RSTSR commit is authorized for this trust repair yet. The
  branch remains pinned at `64150070` on `261217/docs-revamp`, with three commits
  on top of local baseline `bc55b5b4` (`bac97ba6`, `7e88c4fc`, `64150070`),
  ahead 3 and behind 3 of `origin/main`; no rebase, pull, push, or PR occurred.
  The maintainer explicitly wants no current rebase or `main` integration
  because CUDA behavior changes are ongoing; future integration and affected doc
  updates are separate.
- Immediate next action: maintainer review of the 9-file trust-repair diff and
  an explicit commit instruction if desired. Then G2 (IA skeleton) is the next
  formal documentation package; required G6 advanced-indexing demos follow G2,
  while device-conversion, linalg, and device-capability documentation waits for
  runtime integration as appropriate. G1 remains formally CLOSED/ACCEPTED, while
  the overall documentation campaign stays open.
- Trajectory status: these handoff updates remain uncommitted in the trajectory
  worktree.

### 2026-12-18: Canonical trust repair committed as 39cecef0; G2 clarification next

- The maintainer authorized the commit with `Okay. You can commit that.` The
  trust repair is committed on `261217/docs-revamp` as
  `39cecef01a61916a3d120e21faedaade8985f74c` (`docs: repair canonical reference
  claims`), exactly the reviewed 9 files listed in the preceding entry, with 21
  insertions and 19 deletions.
- RSTSR state: the worktree is clean on `261217/docs-revamp` at HEAD `39cecef0`,
  with four commits on top of pinned local baseline `bc55b5b4` (`bac97ba6`,
  `7e88c4fc`, `64150070`, `39cecef0`), now ahead 4 and behind 3 of `origin/main`.
  No rebase, pull, push, or PR occurred. The maintainer explicitly wants no
  current rebase or `main` integration because CUDA behavior changes are
  ongoing; future integration and affected doc updates are separate.
- Validation remains as recorded: 13/13 debug and release canonical linalg
  tests, parity clean, targeted rustdoc and diff/format checks passed. The single
  implementation agent ran the verification under the lightweight workflow
  without an independent review cycle, and the main session inspected the full
  9-file diff and accepted scope.
- G1 remains formally CLOSED/ACCEPTED for the audited trust baseline, while the
  overall documentation campaign stays open.
- Immediate next action: the maintainer is asking for clarification of the full
  G2 specification versus a minimal first implementation slice. No G2
  implementation is authorized yet, and G2 is not accepted or started. Explain
  the full G2 objective/scope and the proposed bounded first slice for maintainer
  adjustment/approval. Required G6 advanced-indexing demos follow G2, while
  device-conversion, linalg, and device-capability documentation waits for
  runtime integration as appropriate.
- Trajectory status: these handoff updates remain uncommitted in the trajectory
  worktree.

### 2026-12-18: G3a API regulation reviewed and ready for maintainer acceptance

- The maintainer authorized G3a and confirmed API work precedes G2. The sequence
  is G3a -> G3b -> G3c-initial -> G2 -> G4 -> G5; later G3c linalg-family batches
  are part of G5, and G6 follows G2.
- Two reusable DeepSeek scouts audited core/facade and linalg. A DeepSeek writer
  implemented the policy package. Fresh GLM-5.4 semantic review found no
  Critical/Major issue and four minor findings; DeepSeek readability review found
  six issues. The reusable DeepSeek delta/finalizer accepted and resolved all ten
  findings. No further review cycle ran.
- Tracked G3a changes extend `api-doc-conventions` to the bounded user-facing
  linalg profile, update its router/index pointers and terminology, and add the
  linalg coverage checklist. The checklist has 69 rows: all 38 generated families
  plus module, developer-surface, result/argument, and builder floors. `eigh` and
  `eigvalsh` are the only G3b family rows.
- The reference policy separates navigation URLs from semantic evidence pins.
  NumPy `/stable/` and Array API `/latest/` are navigation defaults for new or
  touched docs. Existing versioned links are grandfathered. Core NumPy v2.5.2,
  faer-py Array API 2025.12 and its separate NumPy 2.5.1 baseline remain owned by
  their evidence files. SciPy remains globally unpinned and version-sensitive
  claims name their actual source/version.
- G3a changes no Rust source, public API docstring content, exports, manifest,
  CI, book, facade content, or core tracker. Export anomalies `ExpmAPI` and
  `PinvResult`, and the known-wrong `PinvRtol` order notice, are recorded for
  separate later work rather than fixed here.
- Validation: three baseline rustdoc builds passed with four recorded
  pre-existing redundant-link warnings. Final CSV/source comparison passed for
  all 38 families and 69 unique rows. `git diff --check` and the scoped
  no-implementation-diff checks passed in both repositories. No cargo rerun was
  needed for the policy-only final diff.
- Current state: RSTSR HEAD remains `39cecef0`, with the reviewed G3a working-tree
  diff uncommitted. No rebase, pull, push, PR, or commit occurred. G3a awaits
  maintainer acceptance; G3b is not authorized. The task-local handoff,
  `SUBAGENT-POLICY.md` amendment, and memory updates are uncommitted.

### 2026-12-18: G3a committed; G3b exemplar ready for maintainer acceptance

- The maintainer accepted G3a with `Okay. Git commit and proceed.` G3a is commit
  `64458bd8` (`rstsr-agents (docs): regulate core and linalg API docs`), exactly
  seven files with 467 insertions and 40 deletions. No push or PR occurred.
- The maintainer restored the original documentation-specific routing authority
  after discovering that the `f6d18642` general-policy supersession had not been
  authorized. `SUBAGENT-POLICY.md` again overrides general routing for docs only;
  `AGENTS.local.md` records the exception. Code features, bug fixes, runtime,
  numerical, device, and performance tasks remain under general routing.
- The initial DeepSeek G3b writer was stopped. Its exploratory probes were
  preserved for inspection and replaced by MiniMax-M4's final `doc_draft` tests.
  The final routes were MiniMax-M4 high writing, GLM-5.4 high semantic review,
  Kimi K3.1 Pro low readability, and Kimi K3.1 Pro high delta/finalization.
- G3b implements the two authored anchors, result/builder docs, per-family
  `duplicate!` attachment, real Faer/OpenBLAS examples, doctest CI, and the
  differences registry. The other 36 generated families receive no docs.
- GLM found two Major issues: CUDA/HIP availability had been called BLAS-only,
  and CUDA/HIP poison-and-continue failure behavior was missing. It also found
  five Medium and five Low issues. Kimi readability found seven issues. Kimi
  delta fixed all findings; none were rejected or deferred. No further review ran.
- Main-session final validation: 16 `doc_draft` tests, 16 doctests, and 86
  integration tests passed serially. Rustdoc, formatting, diff, scope, tracker,
  and rendered-link checks passed. One unrelated pre-existing `pinv` rustdoc
  warning remains. The known OpenBLAS library-path warning and intentional
  DSYGVD invalid-argument diagnostic are recorded in `G3B-EIGH-EXEMPLAR.md`.
- Current state: HEAD `64458bd8`; G3b is the reviewed uncommitted linalg-only
  diff. No runtime/helper, facade/book, export, G4, rebase, pull, push, PR, or
  G3b commit occurred. Next is maintainer acceptance of G3b; define and authorize
  G3c-initial at that acceptance. G2 remains blocked.

### 2026-12-18: G3b exemplar committed as e3827d62

- The maintainer accepted G3b with `Good. You can commit.` The final package is
  commit `e3827d62` (`rstsr-linalg-traits (docs): add eigh and eigvalsh
  exemplars`), exactly ten files with 1738 insertions and 152 deletions. No push
  or PR occurred, and the RSTSR worktree is clean.
- The commit includes the maintainer's final small edits: explicit RowMajor
  `[..., N, N]` and ColMajor `[N, N, ...]` shapes with corresponding outputs,
  Array API 2025.12 accordance, and removal of the artificial refusal printouts.
  Kimi's finalizer verified them with 16 `doc_draft` tests and 16 doctests.
  The previously validated full integration result remains 86 tests passed.
- Next is the proposed, not-yet-authorized G3c-initial core/facade package:
  synchronize canonical builder/generalized-eigenproblem availability wording,
  state the Array API 2025.12 conformance target and evidence owner, and repair
  the known `PinvRtol` order notice plus recorded redundant rustdoc links. No
  export/runtime changes, new linalg-family batch, G4 matrix, or G2 work is
  authorized. Its complete proposed gate is in `ROADMAP.md`; G2 starts only
  after G3c-initial is accepted.

### 2026-12-19: Phase 5 pre-publication complete

- The maintainer selected Phase 5 and reported the NVIDIA host available. The
  deferred CUDA listings ran from an exact be7710d8 archive on `a-Revomech`:
  11 stream/event + 8 shared compute-policy tests passed serially on stable
  Rust 1.100.0, one RTX 5070 Laptop GPU, driver 595.112.07. The two-device
  listing returned early on the one-GPU host. HIP reran at 11 + 10 passed on
  MSI; all 21 displayed-output blocks matched. The English/zh-hans evidence
  text records these limits and distinguishes backend-specific captures.
- The routing gate was re-evaluated by a fresh DeepSeek-V4.1-Flash high scout.
  Docusaurus could deploy a static llms.txt, but no real consumer was
  demonstrated. The initial unintegrated MiniMax draft was removed and its
  shared task deleted; no llms.txt, llms-full, capability generation, CI, or
  publication configuration was added.
- Offline release evidence includes 123 default book listings; 298 core
  doc_draft tests in each of four configurations; 512 core doctests; full core
  entries at 919 + 919; 402 linalg doc_draft + 70 integration + 108 doctests;
  facade tests/doctest/parity; strict docs.rs-style rustdoc; linalg clippy;
  formatting; README/PyPI and all 19 ADR mirrors; and zero-warning RTD and
  GitHub Pages builds. Each book build resolved 23 English + 23 zh-hans user
  routes.
- GLM-5.4 semantic review found no blocker and two Minor wording/style items.
  Kimi K3.1 Pro writing/translation review found no issue. A fresh Kimi high
  delta finalizer applied only those two items; final rustdoc and both book
  builds passed again.
- The maintainer selected split commits. `abb55132` contains the four bilingual
  GPU evidence pages; `27a22ae5` contains the core rustdoc-link repair. RSTSR is
  clean on `261217/docs-revamp`, 27 commits above the `34914659` pin. No push,
  PR, release, runtime/API change, or publication-setting change occurred.
- Current next action: only the post-publication external synchronization,
  deployed-book, and exact-docs.rs checks in `PHASE5-ROUTING-RELEASE.md` remain.
  They require explicit maintainer-controlled publication first. Phase 4 stays
  conditional and no new implementation package is selected.

### 2026-12-19: Phase 5 future-facing llms follow-up committed

- The maintainer named the downstream RUAA/REST ecosystems as potential
  consumers and explicitly clarified that llms.txt is for future consumers. This
  supersedes the initial no-current-consumer deferral recorded immediately above.
- `75c1dff1` (`book (docs): add future-facing llms routing`) adds one 49-line
  curated file with 25 entries and a repository-relative source comment on each.
  Both deployment builds copy it unchanged and resolve all 13 curated canonical
  book destinations. No docs.rs symlink is needed; docs.rs already provides
  versioned rustdoc JSON.
- At maintainer request this one-file follow-up used lightweight review: Kimi's
  two writing findings were applied directly, with source/path/link validation.
  The running GLM reviewer was stopped and later confirmed no blocker without
  editing; no further review cycle ran.
- Final RSTSR HEAD is `75c1dff1`, clean, 28 commits above `34914659`. No push,
  PR, release, runtime/API change, or publication-setting change occurred. Only
  the documented post-publication checks remain.

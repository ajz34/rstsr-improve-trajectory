# RSTSR full documentation revamp

Status: **G0 accepted; the trajectory-only G1 baseline/trust inventory is next;
RSTSR implementation has not started**.

Created: 2026-12-17.

This directory is the long-lived coordination point for revamping RSTSR's
Docusaurus book, rustdoc/docs.rs API documentation, and machine-readable
documentation surfaces. It is not a second source of policy. RSTSR's current
tracked code, ADRs, rules, and skills remain authoritative; the older research
and this task's findings are decision inputs.

## Pinned implementation state

- RSTSR work branch: `261217/docs-revamp`.
- Pinned base and initial HEAD: `1034c73e618f697f800379491b0f395e35d7ddcf`.
- That commit was `origin/main` when fetched on 2026-12-17.
- The branch currently has no task commits and a clean worktree.
- No push, PR, or implementation has been authorized by this handoff.
- Archived local stub (do not inspect): `261216/docs-revamp`, previously
  reviewed at `3db63496090091c176836ef975bc1e2845ac5f19`.

The maintainer's current instruction supersedes the historical salvage guidance:
do not inspect, diff, merge, cherry-pick, or dispatch agents against the archived
implementation branch. The existing findings remain historical decision input;
the branch itself is not a work source.

## Documents

- [CHARTER.md](CHARTER.md): the reviewed WP0 / G0 charter, generally accepted by
  the maintainer with dynamic adjustments allowed.
- [FINDINGS.md](FINDINGS.md): what the branch review established, what to
  salvage, and what to change.
- [ROADMAP.md](ROADMAP.md): the staged program, acceptance gates, and the first
  work package.
- [SUBAGENT-POLICY.md](SUBAGENT-POLICY.md): adjustable documentation-specific
  model routing, long-lived agent reuse, review stages, and automation gates.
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

   Expected branch: `261217/docs-revamp`. Expected initial HEAD:
   `1034c73e618f697f800379491b0f395e35d7ddcf`. If either differs, inspect the
   intervening session history rather than resetting or switching branches.
4. Before implementation, fetch `origin main` and compare it with the pinned
   base. Record upstream movement and re-check affected facts. Do not silently
   rebase, merge, or update the pin.
5. Start at the current **Immediate next action** below. After G0 acceptance,
   produce only the charter §7 baseline/trust inventory in this directory. Do
   not start with RSTSR edits, the capability harness, per-device pages, or an
   `llms.txt`.
6. Load the current skills relevant to the actual work. In particular, use the
   API-doc policy from the checked-out base, not the expanded policy on the old
   review branch. The old `book-doc-conventions` skill is not current main
   policy.

## Immediate next action

Produce the [CHARTER.md](CHARTER.md) §7 baseline/trust inventory and report in
this trajectory directory, with read-only planning agents under
`SUBAGENT-POLICY.md`. G0 acceptance does not authorize RSTSR edits or later-gate
implementation. The first RSTSR diff still requires a separate explicit
implementation request.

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
- AI-assisted prose is allowed under the grill outcome's provenance,
  independent-review, and maintainer-acceptance requirements.
- Do not add an AI routing surface until content, data, and versions are stable.
- Do not start an automated workflow, commit or push RSTSR, open a PR, or merge
  without the user's explicit authorization for that action.
- Do not reference this trajectory repository from tracked RSTSR code or docs.
- For this documentation campaign, use `SUBAGENT-POLICY.md` instead of the
  general code-implementation routing in `AGENTS.local.md`. Prefer batch-scoped
  reuse for useful scouts/writers and fresh reviewers when independence or context
  freshness matters; do not make every specialist permanent.
- The main session coordinates and integrates rather than doing heavy delegated
  work. Keep the charter, templates, first exemplars, and stage gates
  human-adjusted before expanding automation.
- Delta review is the finishing stage: its agent triages findings and may apply
  the final writing revisions. The main session then checks only scope and
  authorization drift, validation evidence, and project status; no further
  review cycle runs by default.
- Update this README's status and next action after every work session.

## Current status log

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

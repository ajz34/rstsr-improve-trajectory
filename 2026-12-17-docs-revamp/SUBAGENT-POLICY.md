# Documentation-campaign subagent routing

Status: **task-local working heuristic, adjustable by the maintainer**.
Recorded and live-route checked on 2026-12-17. The original documentation-only
authority was restored by the maintainer on 2026-12-18; the later general-policy
supersession in `f6d18642` was not authorized.

This file records the maintainer's documentation-specific dispatch policy. It
overrides the general subagent routing in `AGENTS.local.md` for this
documentation campaign, including its general MiniMax/Kimi prohibition. It does
not apply to code feature/bug-fix implementation, runtime or numerical work,
amend canonical RSTSR policy, start an automated workflow, or authorize commits,
pushes, PRs, or merges. Those non-documentation tasks follow the current general
routing in `AGENTS.local.md`.

The maintainer may change this routing at any time. The main session may propose
changes when evidence supports them. Record accepted changes as dated amendments
here rather than silently treating the table as fixed.

## Orchestration posture

- The main session coordinates, integrates, validates, and prepares maintainer
  decisions. It should not perform heavy scouting, drafting, or review work that
  can be delegated effectively.
- Early steps remain human-adjusted: the G0 charter, source-of-truth boundaries,
  API template, first exemplars, and stage-gate acceptance. Automation expands
  only after those patterns are accepted.
- Prefer batch-scoped reuse over indefinite agent lifetimes. Continue a useful
  scout or writer with `send_message` across closely related batches while the
  source baseline and accepted template remain stable. Do not repeatedly rebuild
  context that is still current, but do not retain every specialist by default.
- Reuse is not a substitute for independence. A writer does not perform the
  final independent semantic review of their own draft. Use a fresh reviewer for
  a new work package, gate, or independence-sensitive decision when prior-draft
  familiarity would anchor the review. Refresh or replace any agent when the
  source baseline, accepted template, or review question changes materially.
- Give each writer an explicit batch and file-ownership boundary. The main
  session reviews the integrated diff and runs or coordinates validation.
- When a documentation package needs substantial support code, the authored-doc
  writer keeps ownership of the prose and may spawn a nested DeepSeek-Flash code
  worker for `doc_draft` tests, example assertions, or documentation-generation
  wiring. Give the writer and code worker disjoint file scopes and have the main
  session integrate their validation. This is limited to documentation-support
  code; a runtime feature or bug fix returns to the main session and the general
  code-routing policy.

## Model routing

Restored on 2026-12-18 to the original documentation-specific routes in
`76a1e093`, while retaining the separately accepted delta-review, writing, and
agent-lifetime amendments. Discover live routes before a new dispatch wave.
MiniMax-M4 and Kimi K3.1 Pro routes were live when this authority was restored.

| Role | Preferred route and effort | Fallback route and effort |
| --- | --- | --- |
| Code-comprehension scout | `deepseek-account/deepseek-flash`, `high` | No standing fallback; propose one if needed |
| Documentation-support code (`doc_draft`, examples, generation wiring) | `deepseek-account/deepseek-flash`, `high` | No standing fallback; propose one if needed |
| Authored API/user-document writing | `minimax-cn/MiniMax-M4`, `medium` for routine batches or `high` for difficult semantics | `kimi-coding/k3.1-pro`, `low` for routine wording or `high` for difficult semantics |
| Template-driven batch writing for future automation | `zai-coding-cn/glm-5.3-flash`, `max` | `deepseek-account/deepseek-flash`, `high` |
| Documentation-to-code/spec semantic review | `zai-coding-cn/glm-5.4`, `high` | `minimax-cn/MiniMax-M4`, `high`; then `kimi-coding/k3.1-pro`, `high` |
| Readability and wording review | `kimi-coding/k3.1-pro`, `low` | No standing fallback; propose one if needed |
| Delta review of reviewer output and final code/documentation edits | `kimi-coding/k3.1-pro`, `high` | No standing fallback; propose one if needed |

Maintainer amendment (2026-12-19): every newly spawned DeepSeek-Flash agent or
nested agent uses reasoning effort `high`, including documentation-support code
and every fallback. Do not select `max`. Agents already running when this policy
arrived continue unchanged; the writer must apply `high` to its next nested
spawns.

Maintainer amendment (2026-12-18): mapped zh-hans translation review belongs to
the Kimi readability/writing-style reviewer, using the same low-effort route.
Do not create a separate GLM translation reviewer by default. The independent
semantic reviewer still owns factual fidelity when a translated claim needs
source verification; Kimi owns translation completeness, terminology, natural
Chinese, and writing style.

If a preferred route fails operationally, retry once or use the next listed
fallback. Report repeated failure and do not silently omit the required review.
For roles without a recorded fallback, ask or propose a routing amendment rather
than silently substituting a model.

## Agent lifetime and context compaction

Adjusted on 2026-12-17 after checking the installed DSH 0.3.0-rc.2 runtime and
package documentation.

- **Reusable by default:** a code scout working in the same source area and a
  writer applying the same accepted template to a related batch. A readability
  reviewer may also be reused when consistent voice across pages is useful.
  Amended on 2026-12-18 by the maintainer: the delta reviewer/finalizer may be
  long-lived across related batches as well, while the source baseline, accepted
  template, and review protocol remain stable. Each pass remains limited to the
  current reviewers' outputs and raised findings, with final edits and
  proportionate validation; reuse does not turn delta review into an independent
  re-review.
- **Fresh by default:** one-off investigations and independent semantic review at
  a new gate. Reuse within one work package is fine when the same question and
  review evidence remain current.
- Start fresh after a source/template baseline change, an unrelated task, an
  operational failure, visible quality drift, or whenever accumulated context is
  less reliable than a concise current fact pack. A fresh agent with a good handoff
  is preferable to preserving context for its own sake.
- Local continuable children can become inactive and later resume through
  `send_message`; they are not continuously running while inactive. Persisted
  children remain discoverable, so indiscriminate permanent agents also create
  catalog and coordination noise.
- The exposed parent tools have no operation to manually compact a selected
  child. `/compact` is argument-free and targets its invoking agent; the subagent
  control surface provides messaging, interruption, listing, and waiting, not
  compaction. Automatic pressure compaction still applies to each child Session.
  Do not make parent-controlled manual compaction part of this workflow.
- Keep durable facts in task documents, source-cited fact packs, and review logs,
  not only in a child's history. Compaction summaries and old agent memory must
  not become the sole record of accepted decisions or semantic evidence.

Semantic review is not limited to reviewing code or a code diff. Its central
question is whether the documentation faithfully describes the behavior
established by the implementation, tests, and accepted specification. Reviewers
must inspect implementation evidence where needed and check the documentation's
semantic claims, examples, preconditions, ownership, order behavior, failure
modes, and external-library comparisons.

## Writing and presentation rules

- Limit em dashes (`—`) in new or changed user-facing prose. Prefer short
  sentences, commas, colons, or parentheses where they read naturally. Do not
  mechanically rewrite code, quoted external text, or unrelated legacy prose.
  Writers apply this rule and readability reviewers check it in changed content.
- On prominent surfaces such as README files, landing pages, and quickstarts,
  state capabilities positively and accurately without amplifying minor or
  unimportant weaknesses. Keep detailed limitations in the API documentation.
  Do not hide a material limitation needed to prevent an overclaim; adjust the
  level of detail rather than replacing honest documentation with marketing.
- `rstsr-faer-py` has near-full Array API conformance. Remaining differences are
  few and include cases that do not map naturally to Rust's language and type
  system; describe them in the API documentation rather than leading the README
  with a broad-coverage or substantial-missing-functionality caveat.

## Standard documentation pipeline

1. **Scope and authority.** The main session identifies the work package, stage
   gate, current source baseline, canonical policies, accepted templates, and
   explicit non-goals. Trajectory research is decision input, not current RSTSR
   policy.
2. **Scout.** The code-comprehension scout produces a bounded fact pack with
   source locations: public signature and anchor/variant relationships, actual
   behavior, ownership, order dependence, panics/errors, device facts when in
   scope, external counterparts, and existing tests/examples. Trait or test
   inventories are review seeds, not semantic proof.
3. **Write.** The writer uses the accepted template and the scout's evidence.
   For API examples, follow `doc_draft` first and docstring second; never invent
   output or semantic claims. For book pages, respect page-type voice and the
   writing/presentation rules above, and update English and mapped zh-hans
   counterparts together.
4. **Semantic review.** An independent reviewer checks both the relevant code
   and whether the draft correctly reflects actual code behavior, tests,
   specifications, and the work-package boundary. This review owns factual
   correctness and documentation-to-behavior fidelity, not stylistic preference.
5. **Readability, writing style, and translation.** The Kimi wording reviewer
   improves clarity, flow, progressive disclosure, consistency, and mapped
   zh-hans translation without introducing new semantic claims. It also checks
   the em-dash and prominent-surface detail rules in changed content. Semantic
   disagreements return to the semantic reviewer. No separate GLM translation
   reviewer is created by default.
6. **Delta review of reviewer output and final edits.** The delta reviewer
   reviews only the reviewers' outputs and the findings they raised; it does not
   independently re-review the artifact or code or search for new issues. It may
   inspect the source and delta only to confirm or reject a raised finding and to
   locate the requested edits. Accept, reject, or defer each finding with a short
   reason, apply accepted code or documentation edits, then run or coordinate
   proportionate validation. Do not reopen settled decisions, manufacture
   findings, or expand scope without evidence.
7. **Finish and report.** The task is considered finished when the delta reviewer
   completes this revision/triage pass; do not start another review cycle by
   default. The main session only checks that the result stayed within the
   requested scope and authorization boundaries, inspects validation evidence,
   and records the project status. Any genuine blocker is reported rather than
   hidden by another automatic review loop.
8. **Maintainer gate.** Record human acceptance where the roadmap requires it.
   Do not generalize a template or scale a batch process before its gate passes.

Not every small edit needs every stage. The main session may proportionally
combine or skip readability/delta passes for trivial wording, but factual API or
capability changes retain independent semantic review.

## Promoting API writing to template-driven automation

Use the template-driven writing row only after an accepted exemplar and concrete
instructions exist. Each batch should receive a structured input pack containing:

- the canonical policy version and accepted exemplar;
- the anchor, variants, signatures, and intended documentation tier;
- the scout's verified behavior and source citations;
- the selected overload presentation and ownership/order statements;
- device-support input only when that surface and ledger stage are adopted;
- NumPy/Array API accordance and pinned reference versions;
- `doc_draft` examples, actual output, assertions, and validation commands;
- explicit non-goals and details that belong on another surface.

Automation may compose and normalize documentation from those inputs. It must
not infer unsupported device verification, manufacture examples or output,
duplicate a second prose API reference, or turn current per-function facts into
permanent policy.

## Session records

For each non-trivial work package, record the scout/writer/reviewer routes,
material findings and their disposition, validation performed, and maintainer
decisions in the work package or this task's status log. Keep bulky logs out of
the main handoff. Update the README status and next action after every session.

## Archived implementation branch

The maintainer's latest instruction supersedes historical salvage guidance: the
other documentation implementation branch is an archived local stub. Do not
inspect, diff, merge, cherry-pick, or dispatch subagents against it. Existing
review findings may remain as historical decision input, but the branch itself
is not a work source for this campaign.

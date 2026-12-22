# Grilling round 1 — program scope, version truth, evidence, and authority

Date: 2026-12-16. Agent-authored. Answers go in `GRILL-R1-ANSWERS.md`
(user-owned; the agent never creates or edits that file). Answer `yes` to accept
a recommendation; edit inline for a different answer.

Grilled: the transition from the completed documentation research to an
autonomous RSTSR documentation enhancement. The technical target is the system
described in [SYNTHESIS.md](SYNTHESIS.md) and its pilot in §11.6. The questions
below settle the first layer of product/policy decisions; details that depend
on those answers are parked for later rounds.

## State

- Nothing outside this directory has been modified; no RSTSR documentation
  implementation has started and no implementation branch has been created.
- The grilling is not the start of the automated workflow. Launching that
  workflow is a separate explicit request.
- RSTSR `main` is now `78c4c311` (2026-12-16), seven commits after the research
  snapshot `ee3caaab`; the new commits include the HIP/ROCm backend. The readme
  now has CUDA/HIP material; the book does not. Facts below are current as of
  this round.

## Facts established for this round

- **Version truth is currently split.** Research snapshot: user-book metadata
  `0.3.5`, docs.rs "latest" `0.10.4`, workspace `0.11.0-alpha.1`. Current main
  is still `0.11.0-alpha.1`.
- **The current book guide discourages direct AI generation.**
  `book/dev/doc-guide.mdx` says that, except for translation, it is not
  recommended to use AI to directly generate documentation, and it defines an
  `ai_generated` metadata field. The same guide already uses
  `ai_generated: translated`.
- **API docstrings have a different policy.** The canonical
  `rstsr-agents/skills/api-doc-conventions/SKILL.md` policy is scoped to
  `rstsr-core` only. It says API docstrings are assumed AI-writable and are
  exempt from per-file generation notes; attribution lives in commit/PR
  messages. Its review posture still expects human review of semantic claims.
- **`rt::linalg` does not currently carry the core docstring policy.** The
  research found signature-only linalg documentation in the published surface;
  this is why the report's device-support section cannot be attached without a
  policy-scope decision.
- **The automated workflow's local authorization exists but is not active
  here.** The pack's `AGENTS.local.md` permits autonomous commits, pushes,
  PRs, CI repair, and squash merges when an automated session is explicitly
  requested. This session has only been asked to grill.
- **The RUAA references were inspected as weak calibration.** The
  `rstsr-usage` skill is pointer-first, records pitfalls not obvious from the
  upstream tables, and is pinned to RSTSR 0.10; the RUAA agent guidance says
  it is mostly for human-propose/agent-implement work and is not suitable for
  agent-automatic work. Its detailed content is not a source of RSTSR policy.

---

❓ **Q1 — Program shape and first autonomous delivery**: Should the accepted
target be the report's full, staged three-surface program (Docusaurus book +
rustdoc/docs.rs + machine-readable/AI entry points, all driven by a capability
ledger), with the first autonomous delivery being the §11.6 vertical slice?

The alternative readings are: (a) a content-only cleanup of existing pages and
docstrings, with the harness deferred; (b) a harness-only delivery, with no
book/API rewrite yet; or (c) the whole site/API campaign in one autonomous
run. The report's recommended first slice is one linalg form family with the
minimal ledger, generated API block, per-device book view, machine JSON, and
checks needed to prove the architecture.

➡️ Yes. Adopt the report's target as the program, but authorize only the
vertical slice as the first autonomous delivery: one linalg form family and
the minimum ledger/generation/validation needed to produce its API
`# Device support` block, its book view, and its machine JSON. Do not combine a
site-wide rewrite, all API families, and the full AI surface in the first run.
Expand by family and surface after the slice has been reviewed.

---

❓ **Q2 — Target version and source of truth**: Should this program document
the current `main` line (`0.11.0-alpha.1` and the next released version) and
treat docs.rs `0.10.4` as historical, rather than backfilling `0.10.4` or
leaving the user book labelled `0.3.5`?

Concretely, the book pages, metadata, API cross-links, and generated tables
must all state the version they document. Current main now includes the HIP
backend, which is absent from the very old book. The alternative is to target
the latest published release first and bring the 0.11 content in later, or to
maintain two simultaneous versions from the outset.

➡️ Yes — target the 0.11 line from current main, re-baseline facts at dispatch,
and make the book state `0.11` (development/pre-release labels where needed)
instead of `0.3.5`. Do not backfill `0.10.4`. API links must resolve to the
matching version when 0.11 is published. The host, versioned-book mechanics,
and old-URL preservation are a separate later question.

---

❓ **Q3 — Meaning of "officially supported"**: Do you accept the report's
multi-fact model (implementation/callability, route, verification,
conditions/requirements, lifecycle) and reserve "officially supported" for:
implemented + documented conditions/failure behavior + runtime evidence?

Runtime evidence could be CI evidence or a recorded manual hardware/backend
verification. The alternatives are: (a) implementation/compilation alone means
supported; (b) only CI runtime evidence counts, never a manual record; or
(c) avoid the word "supported" entirely and display only the per-axis facts.

➡️ Yes. Use the separate facts; reserve unqualified "supported" (especially
"officially supported") for implemented + documented conditions/failure +
runtime evidence. CI is the stronger evidence tier. A recorded manual
verification counts only with host/device, backend/library version, date,
commit, and reproduction command, and it must be visibly labelled as manual.
Without runtime evidence, use "implemented, not runtime-verified" or the
equivalent per-axis statement. Compilation or implementation alone must not
become "supported". The public status vocabulary, CPU-BLAS grouping, and
HIP/ROCm representation are later rounds.

---

❓ **Q4 — AI authorship of book and documentation prose**: The current book
guide says direct AI generation of documentation is not recommended except for
translation, while API docstrings are already assumed AI-writable. An
autonomous documentation enhancement will need to write or rewrite explanatory
prose in the book and documentation pages.

Should this campaign explicitly authorize AI-drafted/edited book prose under
the automated workflow, with truthful existing metadata, independent agent
review, and the final acceptance in Q5? Or should AI stay limited to tables,
metadata, restructuring existing text, and translation, leaving new
explanation to humans?

➡️ Yes — authorize AI-drafted/edited book and docs prose for this campaign.
Amend the book documentation guide to say so explicitly, use the existing
`ai_generated`/`reviewed`/`date`/`rstsr_version` metadata truthfully, require
independent agent review of semantic claims, and make the final acceptance
gate in Q5 apply. Do not silently violate the current "no direct AI
generation" recommendation. If you prefer the stricter policy, the automated
scope must shrink to mechanical content and translations; say so here.

---

❓ **Q5 — The "no human-in-the-loop" boundary and final acceptance**: Does "no
human-in-loop at implementation" mean that agents perform implementation,
agent-to-agent review, commits, PRs, and CI repair without interactive
questions, while the maintainer retains final acceptance/merge for this first
rollout? Or should the first rollout also auto-merge once the workflow's gates
pass?

➡️ Yes to the first reading. For this first rollout, authorize the automated
workflow to implement, review, push, open the PR, and repair CI without
interrupting the maintainer; keep final acceptance and merge with the
maintainer. Do not enable auto-merge for this first documentation rollout.
Once the gates have a track record, automatic merge can be authorized as its
own explicit change. This grilling does not activate the automated workflow.

---

❓ **Q6 — Scope of the API-doc policy**: Should the documentation policy's
scope be widened from `rstsr-core` only to every published public API surface,
starting with `rstsr-core` and the `rt::linalg` functions, with device-crate
public docs brought in as the program reaches them?

The alternative is to keep the canonical API docstring policy
`rstsr-core`-only and treat linalg/device docs as a separate ad hoc effort.
Without the extension, the same "single source of truth" policy cannot put a
device-support section on the linalg forms that need it.

➡️ Yes. Make the API-doc policy surface-neutral in principle and extend its
implementation starting with `rstsr-core` and `rt::linalg`; bring device-crate
public docs under it as the program reaches them. The first slice need not
retrofit every surface, but it must not preserve a permanent core-only
exception. Update the canonical policy/ADR as part of the program before
generated device sections become normative. The exact section placement and
table form will be grilled after Q3.

---

❓ **Q7 — Code, tests, and CI boundary**: May this documentation campaign add
or modify non-runtime repository code needed for the harness—ledger data and
schema, generators, documentation tests/checks, and CI wiring—and tests that
observe existing runtime behavior (including tests used to establish platform
evidence)? Or is the campaign documentation-only, with all code/CI work
separate?

Public API and runtime behavior changes are outside the documentation
enhancement. The question is whether the campaign may create the tooling and
evidence needed to support truthful generated docs.

➡️ Yes. Allow documentation tooling/data/schema, documentation checks, CI
wiring, and tests that establish existing behavior, including platform
evidence. Do not change public APIs or runtime behavior in this campaign; if
an evidence test exposes a runtime defect, report it and split the fix into a
separate change rather than patching it here. Do not mark a claim
runtime-verified when the relevant test could not run.

---

## Parked for later rounds

- Device identity and grouping: CPU BLAS types as separate official devices vs
  one family; KML-like exceptions; HIP/ROCm representation; dtype/layout scope.
- Public status vocabulary and table forms; the exact placement and shape of
  `# Device support`; whether manual evidence labels appear in tables, prose,
  or both.
- Book IA, anchors, API navigation, versioned-book/host mechanics, and
  old-URL/redirect policy.
- The AI surface (`llms.txt`, capability JSON, Markdown siblings), provenance
  fields, and which artifacts may be generated and checked in.
- A public pitfalls/known-gaps surface informed by the RUAA usage experience,
  and whether any agent-specific usage guidance should live in RSTSR rather
  than in consumer repositories.
- Ledger/generator ownership and location, first linalg family and device set,
  CI gates, and the Simplified Chinese translation scope.

## Answering

Write answers in `GRILL-R1-ANSWERS.md`. "Yes" accepts a recommendation; write
the alternative or a modification where it differs. If you answer on screen
instead, the agent will transcribe that answer into the next round's questions
file as agent-authored background and will never create or edit an answers
file.

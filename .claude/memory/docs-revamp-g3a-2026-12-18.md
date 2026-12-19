---
name: docs-revamp-g3a-2026-12-18
description: G3a policy and routing-correction history; superseded for current status by docs-revamp-g3b-2026-12-18.md, which records the reviewed uncommitted G3b exemplar awaiting maintainer acceptance.
metadata:
  type: project
---

# Documentation revamp G3a (2026-12-18)

Current-status pointer: read `docs-revamp-g3b-2026-12-18.md` for the final G3b
package and next action. The in-progress statements below are historical.

- RSTSR remains on `261217/docs-revamp` at HEAD `39cecef0`, pinned to baseline
  `bc55b5b4`. No rebase, pull, push, PR, or commit occurred. Upstream movement,
  including CUDA work, does not change this pin.
- G3a is ACCEPTED and committed as `64458bd8`. G3b is authorized and in progress.
  Read
  `2026-12-17-docs-revamp/G3A-API-POLICY.md` and `ROADMAP.md` first.
- The approved sequence is G3a -> G3b `eigh`/`eigvalsh` exemplar -> G3c-initial
  core/facade polish -> G2 IA -> G4 compact device-capability pilot -> G5 scaling.
  G3c-initial scope/gate are fixed at G3b acceptance. Later G3c linalg-family
  batches are part of G5. G6 follows G2; G7 is last. G2 is not authorized.
- Tracked G3a changes extend `api-doc-conventions` with a skill-owned user-facing
  linalg profile, update CONTEXT/router/index pointers, and add
  `rstsr-linalg-traits/tests/tracking/doc_coverage.csv`. The checklist has 69
  rows, including all 38 generated linalg families. Only `eigh` and `eigvalsh`
  are G3b family rows. No Rust source, API docstring content, export, manifest,
  CI, book, facade content, or core tracker changed.
- Navigation references are separate from semantic evidence pins. NumPy
  `/stable/` and Array API `/latest/` are new/touched-doc navigation defaults;
  versioned links are grandfathered. Evidence owners hold core NumPy v2.5.2,
  faer-py Array API 2025.12 and its separate NumPy 2.5.1 baseline. SciPy is
  globally unpinned; version-sensitive claims name the actual source/version.
- Semantic review used GLM-5.4 high and found no Critical/Major issue. Four minor
  semantic and six DeepSeek readability findings were all resolved by the
  DeepSeek delta/finalizer. Final source/CSV comparison and diff/scope checks
  passed. Baseline core, linalg, and facade rustdoc builds passed with four
  recorded pre-existing redundant-link warnings.
- Separate later triage: `ExpmAPI` and `PinvResult` prelude omissions, plus the
  known-wrong pre-existing `PinvRtol` matrix-axis order notice. G3a records but
  does not fix them.
- Subagent policy: scouts/writers and readability reviewers may be reused while
  source/template context stays stable. The maintainer also approved long-lived
  delta reviewer/finalizer reuse across related batches. Each delta pass still
  addresses only current reviewer findings and final edits. Independent semantic
  review remains fresh at new gates.
- Routing correction (2026-12-18): the maintainer did not authorize
  `AGENTS.local.md` to supersede the documentation-specific policy. The original
  task-local authority and MiniMax/Kimi routes are restored in
  `SUBAGENT-POLICY.md`, and a documentation-only exception is recorded in
  `AGENTS.local.md`. MiniMax-M4 is the initial authored-doc writer, GLM-5.4 the
  semantic reviewer, and Kimi K3.1 Pro the readability/delta reviewer. Code
  feature/bug-fix and runtime work remains under the general routing.
- For code-heavy documentation packages, the MiniMax authored-doc writer may
  spawn a nested DeepSeek-Flash worker at `max` for documentation-support code
  such as `doc_draft` tests, example assertions, and generation wiring. Keep
  prose with the writer, assign disjoint file scopes, and integrate validation
  in the main session. Runtime features and bug fixes still use general routing.

---
name: docs-revamp-direction-2026-12-18
description: Phase 3 comprehensive public linalg+core API revamp active before user docs; SVD first; main pin 34914659 and clean HEAD ea8329d9; Kimi owns Chinese writing-style review.
metadata:
  type: feedback
---

# Documentation direction feedback (2026-12-18)

- Do not treat the existing roadmap or a capability ledger as self-justifying.
  The maintainer explicitly said G4 had clearly drifted and asked the main
  session to think beyond the existing plan about future API-docstring and user
  documentation style.
- All G4 reviewers/research agents are stopped. After reviewing the broader
  proposal, the maintainer authorized jobs 1-3 without per-step commits. The
  exact 18 new G4 files were removed and four tracked edits restored; RSTSR
  returned to clean HEAD `a0002a4d`. No commit is authorized.
- Ecosystem research found no close precedent for the current long-cell
  form-by-device matrices duplicated into book and rustdoc. NumPy/CuPy use
  targeted prose; SciPy has compact capability notes and separate coverage
  tables. Semantic review covered all 60 records and found five Major issues.
- Main proposal: `2026-12-17-docs-revamp/DOCUMENTATION-DIRECTION-MAIN.md`.
  Favor adaptive, concise authored API contracts; delegate builder/result detail
  to their types; use the book for reader journeys, tasks, concepts, and device
  selection; keep CI evidence out of routine status cells; generate only after a
  named consumer and demonstrated maintenance benefit.
- Jobs 1-3 are complete. Only `CONTEXT.md`, `api-doc-conventions/SKILL.md`, and
  `references/linalg-traits.md` are modified in RSTSR. Static, whitespace,
  migration, and repository-isolation checks pass. The maintainer explicitly
  authorized their commit, `6c9d958c`, and task 4. Follow
  `G4B-CONCISE-EXEMPLAR.md`; no exemplar commit is authorized.
- Special exception: when the task-4 writer finishes, stop for maintainer
  inspection before main code/write-style review or independent semantic/
  readability review. Do not start reviewers/finalization without an explicit
  resume instruction.
- Maintainer inspection and revision are complete. Main validation is 16
  doc_draft + 70 integration + 6 doctests, with rustdoc/fmt/diff checks green.
  GLM and Kimi re-reviews found no remaining Critical/Major issue after
  finalization. The four-file exemplar is ready for maintainer acceptance, not
  committed.
- Final update: the maintainer accepted and authorized the exemplar commit,
  `919bf70e`; RSTSR is clean with ten commits above baseline. Next proposal only:
  a bilingual choose-and-configure-a-device book guide. No next implementation,
  API-family generalization, push, or PR is authorized. A later explicit request
  authorized the main-update side job below.
- Routing amendment: mapped Chinese translation and writing-style review belong
  to Kimi (`kimi-coding/k3.1-pro`, low), not a separate GLM translation reviewer.
  Semantic review still owns source fidelity. The main-update side job has an
  explicit maintainer waiver of independent reviewers.
- Main-update result: local `main`, `origin/main`, and the new pin are
  `34914659`; ten documentation commits were rebased and current HEAD is
  `ea8329d9` after the authorized two-file correction commit. Conflict
  resolutions live in `f7183466`; EN/ZH cheatsheet corrections are in
  `ea8329d9` and the worktree is clean with eleven commits above the pin. Book build,
  67 listings, 376 core doctests (2 ignored), facade doctest (1 passed/3
  ignored), 12+13 facade cheat-sheet tests, rustdoc/fmt/diff all pass. No push.
  Details: `MAIN-UPDATE-2026-12-18.md`.
- At maintainer request, `ROADMAP.md` was reorganized as the sole current forward
  plan. The old detailed roadmap is `ROADMAP-HISTORICAL-2026-12-18.md`, retained
  only for provenance. The maintainer then selected API docstrings before user
  docs and clarified that the end state is a total public linalg + core
  docstring revamp, including mechanical batches. Bounded family selection is
  not a permanent subset. SVD is first; `PHASE3-API-REVAMP.md` is active and the
  scope/SVD scouts are running. No Phase-3 RSTSR edits or commits yet, and no
  commit authorization is implied. Device guide and required book teaching are
  deferred; generation remains conditional on consumer and maintenance benefit.
- Automatic Phase-3 amendment: the maintainer authorized a no-stop run and auto
  commits on `261217/docs-revamp`, with no push/PR. Use three linalg and three
  core groups, not one-function rounds. Main dispatches MiniMax writers; writers
  own nested DeepSeek scouts/doc-code generators. Main reviews, validates, logs
  uncertainty without stopping, and commits each accepted group. Existing
  `/home/a/rstsr_pack/rstsr` is the single implementation checkout; no new
  worktree. O0-O5 overload policy commit `55147886`; L1 is active.
- Routing amendment (2026-12-19): every future DeepSeek-Flash subagent and
  nested subagent uses reasoning effort `high`, never `max`, including doc-code
  and review fallback. Existing running agents were not interrupted. The L1
  writer was notified for its future nested spawns.
- L1 complete and auto-committed `0ae9b915` (17 families, 10 types, 38 files).
  Main gates 172 doc_draft + 70 integration + 48 doctests plus rustdoc/fmt/diff.
  GLM/Kimi reviews and delta re-reviews resolved; final LDL unit-diagonal clause
  fixed before commit. L2 sole MiniMax writer is active; every new nested
  DeepSeek uses high. Current branch ahead 13, clean, no push.
- L2 auto-committed `9b967262` (8 spectral/SVD/rank families, 20 files). Main
  gates 294 doc_draft + 70 integration + 75 doctests. All GLM/Kimi findings and
  delta reviews resolved. Runtime issues logged separately: Faer complex vt,
  Faer pinv_f NaN panic, PinvResult export omission. L3 sole MiniMax writer is
  active for 11 matrix functions, module floors, and two bounded facade fixes;
  all nested DeepSeek high. Branch ahead 14, clean, no push.
- L3 auto-committed `0d6024fa`; all 38 linalg families now done. Main gates 402
  doc_draft + 70 integration + 108 doctests, facade14+12/parity/rustdoc/fmt/diff.
  GLM/Kimi reviews resolved; final comment leftovers fixed. Runtime/export issues
  logged, 66 doc_draft clippy style errors assigned final mechanical cleanup.
  Core C1 sole MiniMax writer active for manipulation/creation/core-linalg/ext;
  nested DeepSeek high. Branch ahead 15, clean, no push.
- Policy(c) allocation-order commit `00492a46`; C1 auto-committed `6bec0214`
  (34 rows, 57 files). Main gates 204 doc_draft + 349 doctests (2 ignored),
  rustdoc/fmt/diff. All GLM/Kimi findings and delta reviews resolved; runtime
  issues logged. C2 sole MiniMax writer active for indexing/ownership/device
  conversion/iterators/assignment; nested DeepSeek high. Branch ahead 17, clean,
  no push.
- C2 auto-committed `1f5c49fc` (16 rows, 21 files). Main gates 207 doc_draft +
  346 doctests (2 ignored), rustdoc/fmt/diff. All GLM/Kimi reviews and repeated
  delta checks resolved; mutable with_order guard logged R7. C3 sole MiniMax
  writer active for remaining numeric/operator core APIs, final coverage audit,
  and 66 linalg doc_draft clippy style fixes; nested DeepSeek high. Branch ahead
  18, clean, no push.
- Phase 3 COMPLETE 2026-12-19. Final HEAD `16139361`, branch ahead 20, clean, no
  push/PR. All six groups and policy clarifications committed. Generated public
  functions explicitly covered (23 reduction + 83 operator full anchors), core
  CSV 96 rows with no todo/partial, all 38 linalg families done. Final gates core
  298 doc_draft x4 + 512 doctests; linalg 402+70+108 and clippy zero; rustdoc
  core/facade/linalg, fmt/diff green. Final GLM/Kimi reviews no open blocker.
  Remaining internal/device/developer missing docs and runtime/build findings are
  explicitly logged; num-traits std/libm split is outside Phase 3 and examples
  are stable under both. User-book phases remain deferred.
- Phase 1 COMPLETE 2026-12-19 as one-shot commit `b9deb151`; final branch ahead
  21, clean, no push/PR. New EN/ZH `fundamentals/07-device_selection.mdx`, five
  CPU-tested listings, minimal Installation/Reference navigation. All 72 book
  listing tests and bilingual builds pass; new tests independently pass on
  published 0.10.4 and 0.11.0-alpha.1 with HEAD source equivalence. GLM/Kimi
  final reviews no blocker. HIP release caveat and broader order-issue wording
  remain separate follow-ups; Phase 2 not started.
- Phase 1 Installation linking follow-up committed `f9519031`, branch ahead 22,
  clean, no push. Two bilingual Installation files now contain actionable
  OpenBLAS/other-BLAS/CUDA/HIP Cargo features, build.rs/link/runtime-loading,
  version-pin, cuTENSOR, OpenMP, rpath and loader guidance. Route was MiniMax-M4
  writer + nested DeepSeek high scout + one DeepSeek high review/finalizer; all
  findings resolved. Bilingual build and 72 listing tests with required link
  flags pass; no GPU runtime claim. Phase 2 remains not started.
- Phase 2 COMPLETE 2026-12-19 with exactly two commits: non-GPU `527386d5` (32
  files, all 2A-D/2G-J, 123 CPU listing tests) and GPU `be7710d8` (15 files, 2E/2F
  CUDA+HIP execution and compute policy, independent gpu-current listing
  workspace, 21 HIP runtime tests, CUDA compile-only). Separate sidebar commit
  `3fcb06a4` expands Fundamentals by default. Final GLM/Kimi delta reviews no
  blocker; bilingual builds and all gates green. HEAD be7710d8, branch ahead 25,
  clean, no push/PR. NVIDIA host offline, README book links await deployment;
  stale CUDA same_device comments and core order_semantics wording remain logged
  follow-ups. Phase 4 conditional, Phase 5 later.

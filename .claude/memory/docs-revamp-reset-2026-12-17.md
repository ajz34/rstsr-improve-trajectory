---
name: docs-revamp-reset-2026-12-17
description: Fresh documentation-revamp task, pinned RSTSR branch/base, and future-session handoff.
metadata:
  type: project
---

# Documentation revamp reset (2026-12-17)

The long task is coordinated in
[`2026-12-17-docs-revamp/`](../../2026-12-17-docs-revamp/README.md). Read its
README, FINDINGS, and ROADMAP before implementation.

- RSTSR branch: `261217/docs-revamp`.
- Pinned base and initial HEAD: `1034c73e618f697f800379491b0f395e35d7ddcf`,
  fetched from `origin/main` on 2026-12-17.
- Status at creation: planning only, no RSTSR diff, commits, push, or PR.
- G0: the maintainer generally accepted the reviewed `CHARTER.md`, with dynamic
  adjustments allowed.
- Current status: initial package A–J, L, M is implemented, validated, accepted,
  and committed as `bac97ba6` (`book: repair user documentation trust
  baseline`). It was originally committed as `ecced772`, then rebased cleanly
  onto `bc55b5b4e8efd75be1b99155d507ed85d8c31d7e` (`rstsr-core (feat): add
  device-ready unraveled arg reductions`) with the same 22-path, 421-insertion,
  132-deletion documentation diff. The reviewed K/metadata follow-up adds
  `7e88c4fc` (`book: complete cheatsheet and metadata trust repairs`) on top of
  it. RSTSR is clean on `261217/docs-revamp`, ahead 2 of `origin/main`, with no
  push. The audit source baseline remains `3be5e4e0`; the current rebase
  baseline is `bc55b5b4`. G1 implementation is complete, but formal gate
  closure remains pending maintainer acceptance of the completed work.
- Next: keep G1 acceptance separate. The comprehensive-cheatsheet
  implementation direction is approved. Build a complete grouped outline from
  the 165 core and 38 linalg family maps, then implement comprehensively in
  English and zh-hans, obtain independent grouped review, apply delta edits,
  and validate. No book rewrite has occurred yet.
- Validation: bilingual book build passed, 67 listings tests passed (released
  0.10.4, not main evidence), crate-facing rustdoc passed, and `git diff --check`
  plus the out-of-scope guard passed. The initial package made no runtime/API,
  manifest, CI, policy, or K edits.
- G1 decisions: use `0.11.0-alpha.1`; assume AI-generated docs and remove
  `ai_generated`/`translated` mappings; introduce a distinct crate-facing
  `rstsr/readme.md`; apply the maintainer's BLAS status wording; allow unversioned
  docs.rs links/broken URLs; accept generalized-eigh corrections; retain current
  performance sentences for later benchmarks; ship the cheatsheet repair as K.
- Old branch `261216/docs-revamp` at `3db63496` is an archived local stub, not
  the new ancestry; do not inspect or salvage from it. Historical findings are
  decision input only.
- Reset presentation: function-first capability lookup, conceptual/delta-only
  device pages, concise API device facts, and audit detail outside API pages.
- Documentation-specific subagent routing and batch-scoped agent reuse are
  recorded in the task's `SUBAGENT-POLICY.md`; this overrides the general
  code-implementation routing for this campaign only and remains adjustable.
- Delta review is the finishing stage: the delta agent reviews only reviewer
  outputs and their raised findings, rejects false alarms, and applies final
  code/documentation edits. It does not independently re-review the artifact or
  search for new issues; the main session checks scope/status only rather than
  starting another review cycle.
- Agent reuse is batch-scoped, not blanket-permanent. Reuse scouts/writers while
  source/template context stays stable; prefer fresh reviewers for new gates or
  independence/context concerns. DSH 0.3.0-rc.2 exposes no parent-targeted child
  compaction control; use concise handoffs and fresh agents rather than relying
  on manual child compaction.
- Writing feedback: limit em dashes in changed prose. Writers apply this and the
  readability reviewer checks it. README/prominent content must not amplify
  minor weaknesses; leave details in API docs without hiding material caveats.
  `rstsr-faer-py` has near-full Array API conformance, with a few remaining
  differences due to Rust language/type-system constraints. Small follow-up edits
  may re-activate the review-implementator directly rather than a review cycle.
- The presentation follow-up is implemented: near-full Array API wording and
  concise prominent feature text, no em dashes in added lines, synchronized
  crate/PYPI README bodies, and successful bilingual book and rustdoc rebuilds.
- Advanced-indexing demos are maintainer-requested future work (2026-12-17),
  required in G6 and recorded in the task ROADMAP. Add a dedicated
  `Advanced indexing` section to `04-indexing` in English and zh-hans, not a new
  page or exhaustive API reference. Use deterministic runnable listings with
  real output and assertions for `array_index` gather (shape and owned result),
  mixed basic + advanced broadcast/result placement, a boolean mask, and
  `array_index_assign` scatter; helpers are optional only for distinct teaching
  behavior. Keep limitations in API docs, test each affected order mode or leave
  order-dependent examples to API docs, use the adopted listings target, and
  never invent output. Require listings and bilingual-book validation,
  independent shape/order/ownership semantic review, and translation parity.
  Consider a focused follow-up after G1/K if indexing is prioritized. Recording
  this decision did not change RSTSR or implement the demo.
- Tensor/device conversion is maintainer-requested future work (2026-12-17),
  required in G6 and detailed in the task ROADMAP. Add a `Tensor and device
  conversion` subsection to `02-structure_and_ownership` in English and zh-hans,
  between the `Vec<T>` and scalar sections, with a cross-link from the existing
  non-CPU-utilities sentence; do not create a standalone page or duplicate it
  in a later device guide. Teach `to_device`/`into_device`/`change_device` and
  their `_f` forms as extension methods with target-dependent ownership/copy
  behavior, not simplistic clone or representation-preserving rules. Preserve
  shape/dtype/dimension/logical values while documenting layout exceptions and
  that target default order is metadata, not a transpose. Record the CPU/GPU
  ownership distinctions, supported edges and CpuSerial/Faer routing, and that
  `same_device` is not the copy predicate. Distinguish any-rank device transfer
  from 1-D host `Vec` gathers, backend raw buffers, and possibly-device pointers;
  host `Vec` to GPU uses `rt::asarray((vec, &gpu))`. Reuse the existing CPU
  order-switching listing. Require adopted-target listings with real output and
  assertions, bilingual parity, and independent semantic review; prefer
  CPU-only examples and do not claim GPU runtime behavior without device-gated
  evidence. Recording this decision did not change RSTSR or implement content.
- The maintainer later requested and received a small device-transfer
  acknowledgment in English/zh-hans `02` without waiting for G6. The lead now
  identifies host-conversion/raw-buffer utilities, and one bullet names
  `to_device`, `into_device`, and `change_device` for device-to-device moves,
  including host-to-device and device-to-host. It states that shape and element
  type are preserved and that return ownership and copying depend on the source
  and target devices. Existing conversion bullets are unchanged; the full
  ownership/device-edge lesson remains in G6. Bilingual `npm run build` passed,
  no listing-test rerun was needed because no example code changed, and the
  resulting pre-commit G1 diff was 22 paths, 421 insertions and 132 deletions.
- K and metadata follow-up: K changed exactly the English/zh-hans
  `numpy-cheatsheet` files. Fresh GLM-5.4 semantic review found no blocker and
  minor issues in cumulative-scan family qualification and a nonexistent
  advanced-indexing-example link; Kimi readability and fresh delta resolved all
  raised findings only, with C35 rejected as a false alarm and C29 unchanged.
  The separate six-file metadata batch touched only `rstsr_meta` on
  `order-issue`, `fundamentals/index`, and `01-tensor_creation` EN+ZH, preserving
  all content bytes. The combined 8-path diff has 48 insertions and 46
  deletions; bilingual build and `git diff --check` passed. All 13 EN and 13 ZH
  pages now have the current date/version, no `ai_generated`/`translated`, and
  no old `0.3.5` metadata. Listing anchors stayed unchanged, so the 67-test
  result still applies. Commit `7e88c4fc` is on `bac97ba6`; the branch is clean,
  ahead 2, and unpushed. Implementation is complete, but G1 acceptance is not
  yet granted.
- Cheatsheet redesign brief: the maintainer directly corrected
  `CHEATSHEET-REDESIGN.md`. The book is an xtensor-like quick reference with
  broad useful coverage and terse cells, not a lightweight-parity document.
  Canonical rustdoc test/parity artifacts are different document types and
  useful references, not the book's source-of-truth contract. Use a TOC and
  flexible groups/subgroups with no row or group limit. Status/caveat text is
  optional and only for meaningful differences; API docs own detailed
  semantics. There is no canonical-subset or canonical-first
  Markdown/Rust/Python requirement, and no per-row test/parity requirement.
  E0-E4 labels are internal inventory aids only and never appear to readers.
  Validation uses inventory consistency, semantic spot-checks, i18n/build
  checks, and review. Remaining choices are grouping/TOC, baseline and optional
  backends, `tensor_from_nested!`, concise status style, and old-content/listing
  handling. No dashboard, new parity harness, initial MDX generation, or book
  rewrite is authorized.
- Inventory/mock completion: core inventory has 1062 export rows, 165 families,
  and 25 candidates; linalg has 388 rows, 38 families, and 20 candidates. The
  inventory README is concise and neutral. The 14-row Creation mock follows the
  corrected comprehensive terse model with optional status and no row cap,
  canonical-subset, or per-row parity/evidence requirement. Fresh GLM-5.4
  semantic review validated all 14 calls and found five wording corrections;
  Kimi readability found it suitable. Fresh Kimi delta applied all findings:
  blank-status legend, `eye`/`diag`/`tril`/`triu`/`from_scalar`/`arange`
  caveats, proposed DeviceFaer + linalg + RowMajor baseline, and removal of the
  distracting defect catalogue. No builds/tests were needed. That review stage
  preceded the maintainer approval recorded below.
- Approved cheatsheet decisions: miscellaneous special group for optional
  `sci`/`dlpack`/similar surfaces and separate concise `einsum` group; reject
  global DeviceFaer/backend presentation, per-row backend tags, and backend
  columns. Say nothing when a group works on all devices; otherwise use a short
  some/mixed group/subgroup note and leave details to API docs. Include
  `tensor_from_nested!` but advise limiting its use unless very necessary.
  Optional concise status is accepted; use `<br/>` or a working separator for
  naturally separable wrapping. Give distinct functions distinct rows, including
  `zeros`/`ones` and `fromfunction`/`frombuffer`. For the latter, provide useful
  equivalents (`arange`/`into_shape`/`mapv` and `asarray((buf, shape, &device))`)
  subject to semantic verification, not `not available`. Old tables, prose,
  fences, listing anchors, and extension rows may be freely adapted or replaced.
  Raw inventory and E0-E4 remain internal, with no row cap or per-row
  parity/evidence requirement.

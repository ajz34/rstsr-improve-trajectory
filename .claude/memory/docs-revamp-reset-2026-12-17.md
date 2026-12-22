---
name: docs-revamp-reset-2026-12-17
description: Documentation-revamp task state through G1 and the canonical trust repair; superseded for current work by docs-revamp-g3a-2026-12-18.md, which records reviewed uncommitted G3a, G3b next but unauthorized, G2 blocked, and reusable delta/finalizer routing.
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
- Current status: formal G1 gate is **CLOSED/ACCEPTED by the maintainer on
  2026-12-18**: `Accept G1. You are going to do the trust repair.` Acceptance
  covers the audited trust baseline through initial package `bac97ba6` (`book:
  repair user documentation trust baseline`) and K/metadata follow-up
  `7e88c4fc` (`book: complete cheatsheet and metadata trust repairs`), not the
  entire documentation campaign, which remains open; implementation/validation
  history and both commits are preserved. The comprehensive bilingual
  cheatsheet, including seven targeted revisions and the ownership/DLPack
  terminology refinement applied on 2026-12-18, is **committed as `64150070`**
  (`book: rebuild NumPy cheatsheet quick reference`) on `261217/docs-revamp`:
  exactly three files, 1794 insertions and 824 deletions, 1009 lines and about
  75-76 KB per language.
  Initial commit `426ebd30` was immediately amended before any push solely to fix
  a body typo (`multilinear` -> `multiline`); `64150070addb0ab4723dec35672a1fcea85c6f1f`
  is authoritative. The lightweight bounded canonical documentation trust repair
  is COMPLETE and COMMITTED as `39cecef0` (`docs: repair canonical reference
  claims`) after the maintainer said `Okay. You can commit that.` The commit
  contains exactly the reviewed 9 files, 21 insertions and 19 deletions. RSTSR is
  clean on `261217/docs-revamp` at HEAD `39cecef0`, with four commits on top of
  pinned local baseline `bc55b5b4` (`bac97ba6`, `7e88c4fc`, `64150070`,
  `39cecef0`), now ahead 4 and behind 3 of `origin/main`. No rebase, pull, push,
  or PR. The maintainer explicitly wants no current rebase or `main` integration
  because CUDA behavior changes are ongoing; future `main` integration and
  affected doc updates are separate. The audit source baseline remains
  `3be5e4e0`; the pinned local baseline is `bc55b5b4`.
- Next: explain the full G2 objective/scope and proposed bounded first
  implementation slice for maintainer adjustment/approval. The maintainer is
  currently asking for clarification of the full G2 specification versus that
  minimal first slice; no G2 implementation is authorized yet, and G2 is not
  accepted or started. Required G6 advanced-indexing demos follow G2, while
  device-conversion, linalg, and device-capability documentation waits for
  runtime integration as appropriate. Push to the `ajz34` fork and PR creation
  require separate explicit authorization. Do not rebase, pull, push, or open a
  PR proactively; the maintainer wants no current rebase or `main` integration
  while CUDA behavior changes are ongoing.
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
  recorded in the task's `SUBAGENT-POLICY.md`. On 2026-12-18 the maintainer
  restored its original authority over general `AGENTS.local.md` routing,
  including the MiniMax/Kimi prohibition; the supersession in `f6d18642` was not
  authorized. MiniMax-M4 writes authored API/user docs, GLM-5.4 performs semantic
  review, Kimi K3.1 Pro handles readability and delta/finalization, and DeepSeek
  performs code scouting. This exception is documentation-only: code features,
  bug fixes, runtime, numerical, device, and performance work use the current
  general `AGENTS.local.md` routing.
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
  handling. No dashboard, new parity harness, or initial MDX generation is
  authorized, and no book rewrite had occurred at that time.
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
- Historical records below (2026-12-17 and 2026-12-18): the
  uncommitted/dirty-worktree, earlier ahead/behind, pending-G1, in-progress, and
  uncommitted trust-repair statements, and their next-action statements in
  these entries are historical. The commit/state statements are superseded by
  the `64150070` commit entry, formal G1 acceptance is recorded in the later
  entry, and trust-repair completion and the commit `39cecef0` are recorded in
  the final entries; implementation, review, terminology, and validation
  details remain historical input.
- Comprehensive cheatsheet implementation (2026-12-17): 17 source-verified
  fragments from the approved 374-row outline were integrated into
  `book/docs/numpy-cheatsheet.mdx`; splitting bundled distinct functions
  produced 453 rows. Four fresh GLM-5.4 (`high`) grouped semantic reviews plus
  readability review found 13 must-fix items (frombuffer/fromfunction/
  fill_diagonal/from_scalar; integer division, std, inherent add, remainder,
  missing device behavior; iterator receivers and orders; PinvResult path) and
  optional findings. A DeepSeek-V4.1-Flash (`max`) delta pass applied them and
  concise readability edits, reaching 457 rows; it rejected the generalized
  SciPy `eig` both-sides suggestion as a false alarm, added 13 explicit stable
  TOC heading ids, and made the listing snippets self-contained. The real
  English build then passed clean.
- 2026-12-17 public page (English and zh-hans; before the 2026-12-18 targeted
  revisions): 457 operation rows in 13 groups and 65 subgroups; top TOC with 13
  explicit stable ids; three columns
  `NumPy/SciPy | RSTSR | Status`; separate concise Einsum and Miscellaneous
  groups; group/subgroup device notes only; no global backend baseline,
  evidence badges, canonical-subset rule, or per-row parity requirement; distinct
  functions split; `tensor_from_nested!` included with restrained-use guidance.
  Three listing anchors are retained (`example_asarray_nested_flatten`,
  `example_reshape_order_f_01`, `example_print_set_max_print`); three old
  anchors were dropped (nested, second order-F, direct BLAS); test function
  bodies are retained.
- ZH pipeline: DeepSeek-V4.1-Flash (`max`) translation preserved exact
  457-row/call/link/anchor parity. A fresh GLM-5.4 (`high`) translation review
  found two semantic terminology fixes (`不可失败` and `DLPack 宿主`) plus
  polish; a DeepSeek (`max`) delta pass applied them. Final ZH has exact
  call-cell parity and reviewed Chinese prose.
- 2026-12-17 validation (before the 2026-12-18 targeted revisions): bilingual
  `npm run build` in `book/` succeeded for en and zh-hans with no broken-anchor
  warnings. In `book/`,
  `RUST_BACKTRACE=1 RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 cargo test -- --test-threads=1`
  passed all 67 tests, 0 failed. An initial plain `cargo test` failed at
  OpenBLAS/LAPACK link time because the validated environment was omitted; the
  retry with the known environment passed. Listings use released `rstsr` 0.10.4,
  not current main. No runtime or device tests were run and no runtime code
  changed.
- Trajectory artifacts: inventories, design brief, and Creation mock were
  committed at `1d054368`; the approved outline and design updates at
  `a724748c`; the 17 fragments and `REVIEW-ISSUES.md` at `c5350538`; the
  2026-12-17 completion status record at `f6d18642`. The 2026-12-18 status
  updates, including the commit, acceptance, trust-repair completion, and
  trust-repair commit records, are uncommitted in the trajectory worktree.
  `REVIEW-ISSUES.md` is the pre-grouped-review integration snapshot; final
  outcomes are in the task README status log.
- Separate triage: potential runtime/API defects and stale canonical rustdoc
  claims noted in the cheatsheet inventory and review notes remain separate
  triage. They were not fixed or asserted as runtime findings in this docs-only
  workstream.
- Targeted cheatsheet revisions (2026-12-18): all seven maintainer-requested
  revisions were applied in EN and zh-hans on top of the uncommitted
  comprehensive rewrite, in the same three dirty RSTSR files. (1) Clear
  independent multi-call RSTSR cells use `<br/>` lines; 141 separator-only
  conversions plus later target cells brought each file to 215 `<br/>`
  occurrences. (2) The slice row prefers `a.i`/`a.i_mut` with `into_slice` as
  the consuming exception; a post-table note explains the associated/free
  aliases and that `slice!` constructs an indexer, not the slice function. (3)
  `mask_select`/`bool_select` rows add source-valid `array_index` alternatives
  plus axis and carrier caveats (`bool_select` takes a host `bool` array or
  `Vec`, `mask_select` a `bool` tensor, and `array_index` either). (4) The
  reshape note explains the per-device `RowMajor`/`ColMajor` default and
  different value orders, and directs NumPy `order` semantics to explicit
  `reshape_with_args`. (5) The Einsum note adds
  `rt::cuda::einsum`/`rt::hip::einsum`, cuTENSOR/hipTensor availability and
  linking, the HIP baseline f32 probe, fallible `UnImplemented` behavior, and
  the trait-in-scope requirement for in-place `einsum_from`. (6) The
  dense-linalg Builders table became four list items with multiline Rust
  fences, preserving `eigh`/`eigvalsh`/`svd`/`svdvals` and caveats including
  the optional `EighArgs` `.b` generalized problem. (7) DLPack code shows direct
  calls without literal `unsafe` blocks while retaining the unsafe pointer,
  unique-access, and deleter-exactly-once prose; the ownership `force_mut` row
  outside DLPack is unchanged in that pass; its status wording is refined in the
  addendum below.
- Targeted review and validation (2026-12-18): a fresh GLM-5.4 (`high`)
  targeted review confirmed all call forms and found builder `.b` and
  mask-carrier clarifications plus optional HIP/einsum_from/DLPack
  deleter/slice-annotation and ZH terminology fixes; a DeepSeek (`max`) delta
  pass applied all of them. Final pages are 1009 lines each: 64 operation
  tables with 455 operation rows (the former 2-row Builders table was
  intentionally removed), four builder list items with multiline Rust fences,
  seven total fences, 13 heading anchors, 3 listing refs, exact EN/ZH code
  parity, no em/en dashes, and clean `git diff --check`. `npm run build` in
  `book/` passed EN+ZH with no broken-anchor warnings. The listing file is
  unchanged since all 67 listing tests previously passed, so no rerun was
  needed. No runtime/device tests were run and no runtime code changed.
- RSTSR state after targeted revisions: branch `261217/docs-revamp` at
  `7e88c4fc`, ahead 2 and behind 3 of `origin/main`; no pull/rebase. The same
  three dirty files are the only changes; the diff is 1794 insertions and 824
  deletions. No RSTSR commit/push/PR; pending explicit maintainer authorization.
  Formal G1 acceptance remains separately pending. Next action remains
  maintainer review and an explicit commit/rebase instruction if desired; keep
  the no-push/no-PR policy.
- Ownership/DLPack terminology refinement addendum (2026-12-18): the maintainer
  rejected `逃生舱` as uncommon technical language. The final English ownership
  status is `conditional: unsafe forced mutable access; the caller must
  guarantee unique access`; the zh-hans status is
  `有条件：通过 unsafe 强制获取可变访问；调用者必须保证独占访问`. The DLPack note now
  says mutating an imported tensor requires `a.force_mut()`, which unsafely
  provides mutable access, and that the caller must guarantee unique access; the
  zh-hans note says the equivalent. The pages contain no `escape hatch` or
  `逃生舱` wording, and the wording deliberately avoids inaccurate lifetime or
  ownership-transfer framing. Structure/counts are unchanged (1009 lines each,
  64 operation tables, 455 operation rows, 13 groups, 65 subgroups, four builder
  list items, seven total fences, 13 heading anchors, 3 listing refs). The final
  post-terminology `npm run build` in `book/` completed successfully for EN and
  zh-hans with no warnings or broken anchors. RSTSR state is unchanged (ahead 2,
  behind 3; same three dirty files; no commit/push/PR); next action remains
  maintainer review and an explicit commit/rebase instruction if desired.
- Cheatsheet committed as `64150070` (2026-12-18): the maintainer authorized the
  commit with `Good. You can git commit, and tell me on the next step.` The
  exact three reviewed RSTSR files were committed on branch `261217/docs-revamp`.
  Initial commit `426ebd30` was immediately amended before any push solely to fix
  a body typo (`multilinear` -> `multiline`). Authoritative commit
  `64150070addb0ab4723dec35672a1fcea85c6f1f` (`book: rebuild NumPy cheatsheet
  quick reference`) changes exactly three files, with 1794 insertions and 824
  deletions, 1009 lines and about 75-76 KB per language. RSTSR worktree is clean;
  the branch has three commits on top of the `bc55b5b4` baseline (`bac97ba6`,
  `7e88c4fc`, `64150070`) and reports ahead 3 and behind 3 of `origin/main`. No
  rebase, pull, push, or PR. Validation remains: final post-terminology EN+ZH
  `npm run build` clean with no warnings or broken anchors; 67/67 listing tests
  passed with the validated environment; `git diff --check` passed. The earlier
  uncommitted-state statements above are historical and superseded by
  `64150070`.
- Next after commit: maintainer review of `64150070`, then explicit
  authorization/instruction to rebase the three-commit branch onto the advanced
  `origin/main` (or otherwise integrate it); push to the `ajz34` fork and PR
  creation require separate explicit authorization. Formal G1 acceptance remains
  separately pending. Trajectory status edits, including this record, remain
  uncommitted.
- Formal G1 accepted; trust repair and next-task pin (2026-12-18): the maintainer
  said `Accept G1. You are going to do the trust repair.` The formal G1 gate is
  CLOSED/ACCEPTED for the audited trust baseline through `bac97ba6` and
  `7e88c4fc`, not the entire documentation campaign. At the time of this
  record, RSTSR remains clean at `64150070` on `261217/docs-revamp`, pinned to
  local baseline `bc55b5b4`, ahead 3 and behind 3 of `origin/main`; the
  maintainer explicitly wants no current rebase or `main` integration because
  CUDA behavior changes are ongoing, with future integration and affected doc
  updates separate. A lightweight bounded canonical documentation trust repair
  is now in progress, delegated to one implementation subagent with no heavy
  review cycle; it is not complete, and its RSTSR changes are not authorized
  for commit yet. After it, the next formal roadmap phase is G2 (IA skeleton);
  required G6
  advanced-indexing demos follow G2, while device-conversion, linalg, and
  device-capability documentation waits for runtime integration as appropriate.
  This supersedes the pending-G1 and maintainer-review/rebase statements above;
  their implementation and validation history remains preserved. Trajectory
  status edits, including this record, remain uncommitted.
- Canonical documentation trust repair complete (2026-12-18): the lightweight
  bounded repair is COMPLETE and uncommitted on pinned RSTSR HEAD `64150070`.
  Exactly 9 modified files, 21 insertions and 19 deletions:
  `rstsr/src/docs/cheatsheet.md`,
  `rstsr-core/src/docs/api_specification.md`,
  `rstsr/src/docs/cheatsheet_linalg.md`,
  `rstsr-linalg-traits/src/blas_impl/eig.rs` and
  `rstsr-linalg-traits/src/blas_impl/eigvals.rs`,
  `rstsr-sci-traits/src/integrate/lebedev.rs`,
  `rstsr-core/src/docs/array_api_standard.md`,
  `rstsr/tests/cheatsheet_linalg.rs`, and `rstsr/tests/cheatsheet/parity.py`.
  No book, zh-hans, runtime, API behavior, backend/CUDA claims, or symlink
  changes. Fixes: invalid `dtype()`/`a==b` rows replaced with non-callable
  honest `(none)` rows; `Error` struct and `Result<T>`; numeric
  `f64::INFINITY` vector norm instead of `'inf'`; false NumPy/SciPy
  real-spectrum claims removed/corrected; Lebedev call signature and `5810`;
  TBLIS `tensordot_impl` link. Existing `matrix_power_rank_norm` test adds
  infinity norm assertion and parity prints `vector_norm_inf=4.0`; no new ids.
  Validation by the single implementation agent (lightweight workflow, no
  independent review cycle): `git diff --check` clean;
  `cargo test -p rstsr --test cheatsheet_linalg --features linalg` 13/13 passed
  and the same test in release mode passed 13/13;
  `python3 rstsr/tests/cheatsheet/parity.py` clean; `cargo doc --no-deps` for
  `rstsr` with `linalg` clean with no warnings; `rstsr-core`,
  `rstsr-linalg-traits`, `rstsr-sci-traits`, and `rstsr-openblas` docs succeeded
  with only recorded pre-existing warnings unrelated to the edits; `rustfmt`
  check passed; rendered HTML spot-checked. The main session inspected the full
  9-file diff and accepted scope without another review cycle. No RSTSR commit
  is authorized for this trust repair yet. The branch remains pinned at
  `64150070` on `261217/docs-revamp`, with three commits on top of local
  baseline `bc55b5b4` (`bac97ba6`, `7e88c4fc`, `64150070`), ahead 3 and behind 3
  of `origin/main`; no rebase, pull, push, or PR occurred. Immediate next
  action: maintainer review of the 9-file trust-repair diff and an explicit
  commit instruction if desired; then G2 (IA skeleton) is the next formal
  documentation package, with required G6 advanced-indexing demos following G2
  and device-conversion, linalg, and device-capability documentation waiting for
  runtime integration as appropriate. G1 remains formally CLOSED/ACCEPTED while
  the overall documentation campaign stays open. This supersedes the in-progress
  trust-repair statements above; implementation and validation history remains
  preserved. Trajectory status edits, including this record, remain uncommitted.
- Canonical documentation trust repair committed as 39cecef0; G2 clarification
  next (2026-12-18): the maintainer authorized the commit with
  `Okay. You can commit that.` The repair is committed on `261217/docs-revamp` as
  `39cecef01a61916a3d120e21faedaade8985f74c` (`docs: repair canonical reference
  claims`), exactly the reviewed 9 files, 21 insertions and 19 deletions. RSTSR
  is clean at HEAD `39cecef0`, with four commits on top of pinned local baseline
  `bc55b5b4` (`bac97ba6`, `7e88c4fc`, `64150070`, `39cecef0`), now ahead 4 and
  behind 3 of `origin/main`; no rebase, pull, push, or PR occurred. The
  maintainer explicitly wants no current rebase or `main` integration because
  CUDA behavior changes are ongoing; future `main` integration and affected doc
  updates are separate. Validation remains as recorded: 13/13 debug and release
  canonical linalg tests, parity clean, targeted rustdoc and diff/format checks
  passed; the single implementation agent ran verification under the lightweight
  workflow without an independent review cycle, and the main session inspected
  the full 9-file diff and accepted scope. G1 remains formally CLOSED/ACCEPTED
  for the audited trust baseline, while the overall documentation campaign stays
  open. The next formal documentation package remains G2 (IA skeleton), but no
  G2 implementation is authorized yet and G2 is not accepted or started. The
  maintainer is currently asking for clarification of the full G2 specification
  versus a minimal first implementation slice; immediate next action is to
  explain the full G2 objective/scope and proposed bounded first slice for
  maintainer adjustment/approval. Required G6 advanced-indexing demos follow G2,
  while device-conversion, linalg, and device-capability documentation waits for
  runtime integration as appropriate. This supersedes the uncommitted
  trust-repair status and next-action statements above; scope, fixes, and
  validation history remains preserved. Trajectory status edits, including this
  record, remain uncommitted.
- G3a current-state pointer (2026-12-18): the maintainer authorized API regulation
  before G2 and later allowed the delta reviewer/finalizer to be reused across
  related batches. G3a is implemented, independently reviewed, delta-finalized,
  and main-validated in the uncommitted RSTSR working tree at HEAD `39cecef0`.
  G3b is next after maintainer acceptance but is not authorized; G2 is blocked.
  Read `docs-revamp-g3a-2026-12-18.md` and the task's `G3A-API-POLICY.md` for the
  current package, validation, file manifest, and sequencing. This entry
  supersedes the preceding G2-clarification next action.

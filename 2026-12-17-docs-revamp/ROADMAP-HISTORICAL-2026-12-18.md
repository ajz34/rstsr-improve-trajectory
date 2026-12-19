# Historical documentation-revamp roadmap

> Archived on 2026-12-18. Superseded by `ROADMAP.md`. This file preserves the
> detailed decisions, rejected capability scope, old pins, and historical status
> for provenance. It is not current work authorization.

## Original archived content

## Objective

Build a trustworthy documentation system in which:

- the book teaches and orients;
- docs.rs states each item's exact contract;
- a capability ledger supplies structured device facts;
- generated views are concise, versioned, and freshness-checked;
- machine entry points route to canonical material instead of duplicating it.

The campaign does not change public API or runtime behavior. Runtime defects
are separate changes.

## Critical path

`G0 charter -> G1 trust -> G3a API regulation -> G3b exemplar -> G3c-initial
core/facade polish -> G2 IA skeleton -> G4 direction reset -> concise authored
exemplar -> later scaling`

Later G3c linalg-family batches form part of G5 scaling and may continue after
G2; G2 is not gated on documenting every remaining linalg family. Book concepts
and tasks (G6) can proceed in parallel after G2. Machine/agent entry points and
publication gates (G7) come last.

## Current sequencing amendment (2026-12-18)

Status: maintainer-approved. G3a is ACCEPTED and committed as `64458bd8`
(`rstsr-agents (docs): regulate core and linalg API docs`). G3b is ACCEPTED and
committed as `e3827d62` (`rstsr-linalg-traits (docs): add eigh and eigvalsh
exemplars`). G3c-initial is ACCEPTED and committed as `ed90ff85`. G2
is ACCEPTED and committed as `a0002a4d`. The capability prototype was REJECTED
at the G4 hard pause and removed without a commit. The maintainer authorized
jobs 1-3 of [DOCUMENTATION-DIRECTION-MAIN.md](DOCUMENTATION-DIRECTION-MAIN.md);
the exemplar rework is now authorized after jobs 1-3 were committed as
`6c9d958c`.

Current order:

1. **G3a - API docstring regulation (ACCEPTED; committed as `64458bd8`).**
   Policy, terminology, linalg
   profile, family inventory, and audit. Deliverables are recorded in
   [G3A-API-POLICY.md](G3A-API-POLICY.md).
2. **G3b - linalg API-docstring exemplar (ACCEPTED; committed as `e3827d62`).**
   Its complete scope and gate are
   the single list in the G3b section below. See
   [G3B-EIGH-EXEMPLAR.md](G3B-EIGH-EXEMPLAR.md).
3. **G3c-initial - bounded core/facade polish (ACCEPTED; committed as `ed90ff85`).**
   Its authorized scope and acceptance gate are defined in the G3c-initial section
   below. It does not include the later linalg-family
   batches and does not require finishing every remaining linalg family before
   G2.
4. **G2 - IA skeleton (ACCEPTED; committed as `a0002a4d`).** Authorized by the
   maintainer's G3c acceptance and instruction to proceed to the next task.
5. **G4 - direction reset (JOBS 1-3 COMMITTED as `6c9d958c`).** The rejected
   capability prototype is removed and API policy now targets concise authored
   contracts.
6. **G5 - scaling.** Post-G2 G3c linalg-family batches form part of G5 scaling;
   broader scaling remains G5.
7. **G6 after G2; G7 last.**

The current package is the separate concise `eigh`/`eigvalsh`/`EighArgs`
exemplar, authorized by the maintainer after the `6c9d958c` policy commit. It is
accepted and committed as `919bf70e`. It is not G5 scaling.

The 2026-12-18 main update rebased that commit to `b330cd72` on new pin
`34914659`; its required EN/ZH follow-up is committed as `ea8329d9`. Current
HEAD is `ea8329d9` and the worktree is clean. See `MAIN-UPDATE-2026-12-18.md`.

Next proposal only: one bilingual, tested "choose and configure a device" book
page covering device type vs value, the five public classes, enabling features,
default/order/same-device consequences, and concise links into the revised API
docs. No capability database, per-function matrix, CI dashboard, or further
linalg-family batch is part of that proposal. No work has started.

This amendment supersedes earlier "G2 next" and "G3 next" sequencing statements
for current work. The historical G1 acceptance and the status paragraphs below
are retained; their stale operational next-step sentences are explicitly
labelled superseded in place.

## G0 — Reset and charter

Deliver a short charter containing:

- book/rustdoc/ledger/machine surface ownership;
- a detail budget for API pages, book reference pages, concept pages, and the
  audit/JSON surface;
- retained grill decisions and the amendments in `FINDINGS.md`;
- no-runtime-change and defect-splitting rules;
- review, translation, provenance, and maintainer-acceptance responsibilities;
- explicit non-goals and proportional implementation limits.

**Gate G0:** the maintainer accepts the charter before RSTSR edits. The charter
is a few pages, not another documentation platform.

## G1 — Repair the trustworthy baseline

- Re-audit current `origin/main` and record the implementation snapshot.
- Salvage stale corrections selectively; remove pilot advertisements from
  unrelated pages.
- Correct remaining overclaims, including Array API wording.
- Repair touched-page provenance and translation metadata.
- Implement the current-main/exact-version/unreleased-link policy deliberately.
- Inventory URLs and add redirects before moving pages.
- Record NumPy/Array API pins, CI tiers, and available evidence.
- Keep GitHub Pages canonical; record maintainer-only Read the Docs cleanup.

**Gate G1:** no known stale capability claims remain in the audited pages;
metadata and bilingual builds pass; the source baseline is recorded.

**G1 status (2026-12-18):** CLOSED/ACCEPTED by the maintainer with `Accept G1.
You are going to do the trust repair.` The acceptance covers the audited trust
baseline through `bac97ba6` and `7e88c4fc`, not the entire documentation
campaign, which remains open; implementation/validation history and those
commits are preserved. See [G1-BASELINE.md](G1-BASELINE.md) §13 and §16.

**Pinned next-task state (2026-12-18):** the lightweight bounded canonical
documentation trust repair is COMPLETE and COMMITTED as `39cecef0` (`docs:
repair canonical reference claims`) after the maintainer said
`Okay. You can commit that.` The commit contains exactly the reviewed 9 files,
21 insertions and 19 deletions. RSTSR is clean on `261217/docs-revamp` at HEAD
`39cecef0`, with four commits on top of pinned local baseline `bc55b5b4`
(`bac97ba6`, `7e88c4fc`,
`64150070`, `39cecef0`), now ahead 4 and behind 3 of `origin/main`; no rebase,
pull, push, or PR occurred. The maintainer explicitly wants no current rebase or
`main` integration because CUDA behavior changes are ongoing; future `main`
integration and affected doc updates are separate. **Superseded by the Current
sequencing amendment (2026-12-18):** the next formal documentation package was
then recorded as G2 (IA skeleton), no G2 implementation was authorized, and the
maintainer was asking for clarification of the full G2 specification versus a
minimal first implementation slice; the immediate next action was to explain
that scope. G2 remains blocked. Required G6 advanced-indexing demos follow G2;
device-conversion, linalg, and device-capability documentation waits for runtime
integration as appropriate.

## G2 — Establish the information-architecture skeleton

Status (2026-12-18): ACCEPTED and committed as `a0002a4d`. The 14-path G2
package is complete. See [G2-IA-SKELETON.md](G2-IA-SKELETON.md).
**Superseded pre-amendment record:** the maintainer was then asking for
clarification of the full G2 specification versus a minimal first implementation
slice; the immediate next action was to explain the full G2 objective/scope and
proposed bounded first slice for maintainer adjustment/approval.

Create the minimum useful structure:

- Start here: fit, limitations, installation, and a tested quickstart.
- Learn: a short sequential first-hour path.
- How-to: task-oriented recipes.
- Explanation: ownership, order, devices, numerics, and execution.
- Reference: API map, cheat sheet, Array API status, device support, known gaps.
- Development: existing contributor documentation and ADRs.

Initially add only the `/docs` landing, Reference/API-map landing, top-level API
navigation, one complete tested quickstart, stable anchors, and redirects.

**Gate G2:** a new user can complete installation -> first result -> next
concept; a reference reader can reach the full API, not only the pilot. Both
locales build without broken links or warnings.

## G3b — Validate the linalg API-docstring exemplar

This section is the single complete scope and gate list for G3b.

Use `eigh` and `eigvalsh` as the two-anchor linalg exemplar:

- preserve the `include_str!` `doc_draft` discipline and apply the factual
  corrections in `FINDINGS.md`;
- document `EighResult` (fields, tuple conversions, panic conditions, order,
  and family links);
- document the `EighArgs` builder under its user-facing alias, identify the
  generated `EighArgs_Builder`, and keep the `EighArgs_` built record separate;
- add the per-family authored-doc attachment route for the generated dispatch
  family (anchor, `_f`, and dispatch trait);
- consolidate overload presentation, keep ownership in Parameters/Returns,
  make `eigvalsh` focus on differences from `eigh`, keep common examples and
  move advanced material outward, and include numerical and behavioral facts
  callers need;
- select and name explicit example devices/features, add `doc_draft` examples,
  and wire the linalg `--doc` validation command plus CI validation;
- make the necessary API-accordance and linalg-differences records (no empty
  registry); and
- keep `_f` and dispatch-trait variants minimal.

**Gate G3b:** both `eigh`/`eigvalsh` anchors, `EighResult`, and the
`EighArgs`/`EighArgs_` docs are correct, source/test-verified, and concise; the
authored per-family doc route is wired; the wired linalg `--doc` check passes
and its CI validation is present; necessary accordance and differences records
are complete; independent semantic review is complete; and the maintainer
accepts the exemplar. Do not generalize the template yet.

## G3c-initial — Polish the canonical core and facade API pages

Status: ACCEPTED on 2026-12-18 with "Okay. Accept. Proceed on next task."
Originally authorized with "just follow original
roadmap. You are going to move forward to next step". Implementation, validation,
independent review, and delta finalization completed before acceptance. The
six-file RSTSR diff is committed as `ed90ff85`. See
[G3C-CORE-FACADE.md](G3C-CORE-FACADE.md).

Maintainer refinement during review: the linalg cheat sheet's backend notes
must remain a compact availability guide, not a second detailed backend
reference. Detailed ownership, numerical, runtime, and failure behavior belongs
in the deferred per-function documentation. Until those family batches exist,
preserve the current source-derived details in this trajectory task's staging
record. The Array API extension page remains a concise status/reference surface.

Use the accepted G3a/G3b policies to make one bounded canonical-content pass:

- synchronize `rstsr/src/docs/cheatsheet_linalg.md` and
  `array_api_standard_extension.md` with the verified generalized-eigenproblem,
  builder, and availability rules, including the CPU BLAS/CUDA/HIP/Faer
  distinction rather than the stale blanket BLAS-only wording;
- keep the cheat sheet's backend notes compact and preserve removed detail in
  the trajectory staging record rather than reorganizing the same verbosity;
- state the Array API 2025.12 conformance target and its evidence owner in the
  canonical conformance introduction without a mass rewrite of existing
  navigation links;
- repair the known-wrong `PinvRtol` matrix-axis notice and the small set of
  recorded redundant rustdoc links in core/linalg docs, without opening a new
  linalg-family documentation batch; and
- keep `ExpmAPI`/`PinvResult` export anomalies as separate API triage, not part
  of this documentation package.

Do not add a generated device-support matrix, capability ledger, remaining
linalg-family docs, G2 pages, runtime changes, or export changes.

**Gate G3c-initial:** touched claims match current source and the accepted
exemplar; conformance and builder wording has no known stale claim; relevant
core/linalg/facade doctests, canonical cheat-sheet/parity tests, rustdoc,
formatting, and diff checks pass; independent semantic and readability review
plus delta finalization complete; the maintainer accepts the bounded diff. G2
starts only after this acceptance.

## G4 — Reset around concise authored documentation

Status (2026-12-18): the capability pilot was REJECTED at its hard pause. The
maintainer did not accept its presentation or maintenance cost and authorized
jobs 1-3 of [DOCUMENTATION-DIRECTION-MAIN.md](DOCUMENTATION-DIRECTION-MAIN.md),
without per-step commits. See [G4-CAPABILITY-PILOT.md](G4-CAPABILITY-PILOT.md).

Completed job 1: verified and removed exactly 18 new prototype files, removed
empty prototype directories, and restored four tracked G4 edits. RSTSR returned
to clean HEAD `a0002a4d`; all eight accepted commits remain.

Completed job 2: preserved the semantic, readability, and ecosystem reports and
recorded the rejection in this roadmap, the charter's direction amendment, G4
history, and memory. No capability ledger, audit page, capability JSON, or
one-fact ledger exercise remains an active requirement.

Completed job 3: amended `CONTEXT.md`, `api-doc-conventions/SKILL.md`, and
`references/linalg-traits.md` with an adaptive item structure, one canonical
call-form presentation, detail ownership, concise authored device notes,
separation from CI evidence, and generation preconditions. The three-file diff
has 181 insertions and 138 deletions. `git diff --check`, Markdown/fence checks,
migration consistency checks, and added-line repository-isolation checks pass.
A cleaned bilingual book build and linalg rustdoc build also pass; retired
routes/sections are absent from the refreshed outputs and Reference remains.

### Rejected historical capability scope

The following scope and gate are retained only to explain the rejection. They
are superseded by the charter's 2026-12-18 direction amendment and MUST NOT be
used as implementation instructions.

Implement only:

- the device register and compact capability schema;
- explicit `eigh`/`eigvalsh` semantic forms and concrete-device records;
- generated concise API `# Device support` blocks;
- one function-first public capability page;
- one evidence/audit page and the expanded capability JSON;
- deterministic generation and freshness checks.

Constraints:

- no exhaustive per-device page set;
- no unqualified aggregate runtime-verification claims;
- no volatile current-device facts in policy or renderer expectations;
- source/test inventories seed review but do not prove semantic support;
- no large release-validation layer before it has a demonstrated consumer.

**Gate G4 — hard pause:**

1. Every record receives semantic review against source/tests/evidence.
2. Generation and all relevant documentation checks pass.
3. A one-fact maintenance exercise succeeds: change one ledger fact, regenerate,
   and update every projection without editing policy, renderer expectations,
   or exact-text tests.
4. The maintainer accepts the presentation and the maintenance cost.

Do not expand before this gate.

### G4-reset gate

Main reviewed the final policy diff and checked formatting and stale capability
references. The maintainer reviews jobs 1-3 together. Only a separate following
instruction starts the shorter `eigh`/`eigvalsh`/`EighArgs` exemplar rework. No
commit is currently authorized.

## G5 — Prove scalability with contrasting families

Add two or three different families, for example a mostly uniform linalg
family, a driver-heavy family such as SVD, and a non-linalg family with
ownership/layout variation.

Expand authored API docs in independent batches: remaining linalg anchors,
rstsr-core campaign batches, then device-crate public docs as those surfaces
adopt the policy. Add per-device pages only when distinct content justifies
them. Generate known-gaps views from the same records.

**Gate G5:** the schema is stable; a routine family normally needs only data,
docs, evidence, and review rather than renderer/policy changes; pages remain
concise; no duplicate prose API reference appears; maintenance is cheaper than
handwritten mirrors. Redesign rather than scale if these conditions fail.

## G6 — Complete the book's concepts and task paths

Sequencing note (2026-12-18): required G6 advanced-indexing demos follow G2,
after the completed and committed trust repair (`39cecef0`); device-conversion,
linalg, and device-capability documentation waits for runtime integration as
appropriate because CUDA behavior changes are ongoing. Future `main` integration
and affected doc updates are separate.

After G2, and independently of full ledger coverage:

- Learn: creation, indexing, arithmetic, ownership/views/Cow, dimensions, dtype
  promotion, eager execution, fallibility, and trait overloads.
- How-to: choose/configure devices, transfer data, handle failures, migrate from
  NumPy, use interop/DLPack, and diagnose common ownership/layout errors.
- Explanation: devices/classes/backend libraries/dispatch, device identity and
  `same_device`, order semantics, numerical behavior, routes/fallback/emulation.
- Reference and language: glossary, Usage notes, NumPy-difference mirror, known
  gaps, and per-page voice/table contracts.
- **Advanced indexing (maintainer-requested on 2026-12-17; required):** add a
  dedicated `Advanced indexing` teaching section inside
  `book/docs/fundamentals/04-indexing.mdx` and its zh-hans counterpart, not a
  new page or exhaustive API reference. Advanced indexing is already implemented
  and basic indexing already has many code examples; teach advanced indexing
  through real examples, as NumPy does. Add deterministic, runnable
  book/listings anchors with real output and assertions for:
  1. per-axis integer-index gather with `array_index`, showing shape and an
     owned result;
  2. one mixed basic + advanced indexing example showing broadcast/result
     placement;
  3. a boolean-mask example;
  4. `array_index_assign` scatter.
  Additional helpers such as `take`/`take_along_axis` are optional only when
  they teach distinct behavior. Keep detailed limitations in API documentation.
  Test any ColMajor/order-dependent teaching example in each affected mode or
  leave it to API docs. Use the adopted book-listing target and never invent
  output. Validate the listings and bilingual book build, with independent
  semantic review of shape/order/ownership and translation parity. This
  required item follows G2, after the completed and committed trust repair,
  rather than being lost in the broader G6 backlog.
- **Tensor and device conversion (maintainer-requested on 2026-12-17;
  required):** add a `Tensor and device conversion` subsection inside
  `book/docs/fundamentals/02-structure_and_ownership.mdx` and its zh-hans
  counterpart, after Tensor and `Vec<T>` and before Tensor and scalar
  conversion. Do not create a standalone page yet. Cross-link from the existing
  sentence `The utilities mentioned above are not restricted to CPU devices.`
  so readers can distinguish host gathers from tensor-to-tensor device moves.
  A later broader device guide should link to this subsection rather than
  duplicate it. The future writer must:
  - Cover `to_device`/`to_device_f`, `into_device`/`into_device_f`, and
    `change_device`/`change_device_f` as public extension methods, not free
    functions. Explain that return ownership and copy behavior are
    target-dependent; do not use oversimplified `to_device = clone` or universal
    representation-preserving summaries.
  - State that shape, dtype, dimension, and logical values are preserved, while
    layout details have exceptions such as CPU-to-CPU `into_device` gathering
    noncompact inputs. Target default order is metadata, not a transpose.
  - Describe the required ownership distinctions: CPU-to-CPU `to_device`
    returns a view, `into_device` returns owned, and `change_device` preserves
    representation kind. CPU-to/from-GPU returns owned and copies. Same-ordinal
    GPU `to`/`change` can relabel without data movement; different-ordinal GPU
    `into`/`to` copies, while `change_device` errors and directs to
    `into_device`. HIP shares the CUDA implementation.
  - State explicitly that `same_device` is not the copy predicate.
  - Explain supported device edges and bounds: there is no direct
    BLAS-to/from-CUDA/HIP or cross-vendor BLAS-to/from-BLAS implementation;
    route through CpuSerial/Faer. Keep async pinned-host pipelines out of this
    basic section.
  - Distinguish `to_vec`/`into_vec` as 1-D host `Vec` gathers, not device
    transfers; `to_raw`/`into_raw` return backend buffers (`Vec` on CPU,
    `CudaBuffer` on CUDA/HIP); and `as_ptr`/`as_mut_ptr` return addresses that
    may be device addresses. Device transfer is any-rank. Host `Vec` to GPU can
    use `rt::asarray((vec, &gpu))`; existing host tensors use the transfer
    methods.
  - Reuse or link the existing order-issue page/listing that demonstrates CPU
    `change_device` order switching instead of duplicating it.

  New examples must use the adopted book-listing target, real output,
  assertions, English/zh-hans parity, and independent semantic review. Prefer
  CPU-only tested examples; do not assert GPU runtime behavior in a book example
  without device-gated evidence.

Examples that teach differences must be tested. English and zh-hans land
together with semantic and translation review.

**Gate G6:** walk through the new-user, NumPy-user, advanced-Rust,
backend-author, and contributor paths. Each is complete without turning the
book into a second API reference.

## G7 — Add machine/agent entry points and release gates

After content, data, and versions stabilize:

- publish versioned capability JSON;
- add a small curated `llms.txt` routing to quickstart, concepts, docs.rs,
  rustdoc JSON, device support, capability JSON, differences, and version policy;
- do not add `llms-full` or a second prose corpus;
- add Markdown siblings only for a real consumer and only from resolved source.

Keep release verification separate:

- pre-merge: deterministic generation, freshness, schema, tests, translations,
  doctests, listings, and bilingual builds;
- post-publication: exact docs.rs targets/content, deployed book links, and
  deployed JSON/checksum;
- maintainer-only: Read the Docs and external publication settings.

**Gate G7:** an offline release candidate passes, followed by successful
post-publication verification and explicit maintainer acceptance.

## Separate NumPy-cheatsheet redesign workstream

The proposed surface split, flexible organization, internal evidence aids, and
staged gates are recorded in [CHEATSHEET-REDESIGN.md](CHEATSHEET-REDESIGN.md),
whose implementation direction is now maintainer-approved.

The dedicated design and inventory workstream, separate from the audited G1
trust baseline, uses:

- Build a full export/functionality inventory and its NumPy/SciPy mapping.
- Design an xtensor-like quick reference with broad coverage, terse cells, a
  TOC, and flexible groups/subgroups, using NumSharp as additional input.
- Keep this separate from the completed K trust repair and from the G6
  advanced-indexing and tensor/device-conversion teaching items.
- Treat the design scout's research as input to a separately reviewed plan. The
  K commit does not authorize redesign implementation.

Current state: the workstream is implementation-complete, validated, and
committed as `64150070` (`book: rebuild NumPy cheatsheet quick reference`) in
English and zh-hans, including seven targeted revisions and an ownership/DLPack
terminology refinement applied on 2026-12-18. At the time of this record,
RSTSR HEAD is at `39cecef0` (`docs: repair canonical reference claims`) on
`261217/docs-revamp`, clean, with four commits on top of pinned local baseline
`bc55b5b4` and ahead 4 and behind 3 of `origin/main`; the trust repair is
committed as `39cecef0` (9 files, 21 insertions and 19 deletions). The maintainer
explicitly wants no current rebase or `main` integration because CUDA behavior
changes are ongoing, with future integration and affected doc updates separate.
Formal G1 was accepted on 2026-12-18 and remains formally CLOSED/ACCEPTED; the
overall documentation campaign stays open. **Superseded by the Current
sequencing amendment (2026-12-18):** the next formal roadmap phase was then
recorded as G2 (IA skeleton), no G2 implementation was authorized, and the
maintainer was asking for clarification of the full G2 specification versus a
minimal first implementation slice; the immediate next action was to explain
that scope. G2 remains blocked. Both inventory efforts are complete, with 1062
core export rows and 388 linalg rows indexed in
[cheatsheet-inventory/README.md](cheatsheet-inventory/README.md), and the
374-row grouped outline is in [CHEATSHEET-OUTLINE.md](CHEATSHEET-OUTLINE.md).
The reviewed 14-row [CHEATSHEET-MOCK.md](CHEATSHEET-MOCK.md) remains a style
example only, not a coverage target.

The maintainer approved the implementation direction: miscellaneous optional
surfaces and separate concise `einsum` groups; no global backend presentation
or per-row backend tags; limited-use `tensor_from_nested!` guidance; optional
concise statuses with working line separators and distinct rows for distinct
functions; useful verified `fromfunction`/`frombuffer` equivalents; and freedom
to adapt or replace old content and listings.

The final bilingual pages are committed in `64150070` and contain 455 operation
rows in 64 operation tables across 13 groups and 65 subgroups, a top TOC with 13
explicit stable ids, three columns (`NumPy/SciPy | RSTSR | Status`), and only
group/subgroup device notes. Grouped review and delta passes fixed 13 must-fix
semantic items; the 2026-12-18 targeted revisions added `<br/>` multi-call cells
(215 per file), slice method aliases and the `slice!` note, mask `array_index`
alternatives with carrier caveats, the per-device reshape-order note, expanded
Einsum CUDA/HIP notes, four Builders list items with multiline Rust fences, and
direct DLPack calls with retained unsafe prose. A follow-up terminology
refinement reworded the ownership status and DLPack note to `unsafe` forced
mutable access with unique-access requirements. The pages are 1009 lines each,
with seven total fences, 13 heading anchors, 3 listing references, exact
English/zh-hans code parity, no em or en dashes, and a clean `git diff --check`;
see the [README status log](README.md) for review and validation detail. The
final post-terminology `npm run build` passed for English and zh-hans with no
warnings or broken anchors; all 67 listing tests passed with the validated
environment using released `rstsr` 0.10.4, not current main. No runtime/device
tests were run and no runtime code changed.

RSTSR state: branch `261217/docs-revamp` at HEAD `39cecef0` (`docs: repair
canonical reference claims`), clean, pinned to local baseline `bc55b5b4`, with
four commits on top of it (`bac97ba6`, `7e88c4fc`, `64150070`, `39cecef0`) and
ahead 4 and behind 3 of `origin/main`. Commit `39cecef0` changes exactly the
reviewed 9 trust-repair files (21 insertions and 19 deletions; see the [README
status log](README.md) for file list, fixes, and validation) and was authorized
by the maintainer with `Okay. You can commit that.` Commit `64150070` changes
exactly the three reviewed files
(`book/docs/numpy-cheatsheet.mdx`, its zh-hans counterpart, and the listing
test), with 1794 insertions and 824 deletions, 1009 lines and about 75-76 KB per
language; `git diff --check` passed. Initial commit `426ebd30` was immediately
amended before any push solely to fix a body typo (`multilinear` -> `multiline`);
`64150070addb0ab4723dec35672a1fcea85c6f1f` is authoritative. No rebase, pull,
push, or PR occurred. The maintainer explicitly wants no current rebase or
`main` integration because CUDA behavior changes are ongoing; future `main`
integration and affected doc updates are separate. Do not rebase, pull, push, or
open a PR without explicit maintainer authorization.

**Pre-amendment next action (historical; superseded by the Current sequencing
amendment):** G1 remains formally CLOSED/ACCEPTED for the audited trust
baseline, while the overall documentation campaign stays open. The lightweight
bounded canonical documentation trust repair is COMPLETE and COMMITTED as
`39cecef0` (`docs: repair canonical reference claims`) on `261217/docs-revamp`,
exactly the reviewed 9 files with 21 insertions and 19 deletions, validated and
scope-accepted after full-diff inspection. RSTSR is clean at HEAD `39cecef0`,
with four commits on top of pinned `bc55b5b4`, ahead 4 and behind 3 of
`origin/main`; no rebase, pull, push, or PR occurred. The next formal
documentation package was then recorded as G2 (IA skeleton), but no G2
implementation was authorized and G2 was not accepted or started. The
maintainer was asking for clarification of the full G2 specification versus a
minimal first implementation slice; the immediate next action was to explain
the full G2 objective/scope and proposed bounded first slice for maintainer
adjustment/approval. G2 remains blocked. Required G6 advanced-indexing demos
follow G2, while device-conversion, linalg, and device-capability documentation
waits for runtime integration as appropriate. Push to the `ajz34` fork and PR
creation require separate explicit authorization. Potential runtime/API defects
remain separate triage.

## WP0: initial work package (historical)

This completed planning step is retained for history. The current next-task
state is the G1 acceptance, committed trust repair, and G2 clarification/sequence
above and in the README Immediate next action.

Create `CHARTER.md` in this trajectory directory with:

1. the program objective and non-goals;
2. the surface-ownership/detail-budget table;
3. retained grill decisions and reset amendments;
4. the G1 trust-inventory checklist;
5. acceptance gates G0-G4 and the one-fact maintenance exercise;
6. the first proposed RSTSR diff boundary after G0 acceptance.

Review WP0 with the maintainer before editing RSTSR. Later work packages must
be separately reviewable and mergeable; avoid another all-at-once branch.

## Definition of done for every implementation change

- The change stays within its stage and does not alter runtime/API behavior.
- Factual claims have source/test evidence and independent semantic review.
- English and zh-hans counterparts change together and receive translation
  review.
- Relevant examples, doctests, listings, generation, freshness, and builds pass.
- Capability changes update ledger data and generated projections together.
- The diff is proportional to the reader/maintenance problem it solves.
- This task's README status, validation, and next action are updated.

# G4 compact device-capability pilot

Status: REJECTED AT THE HARD PAUSE and REMOVED on 2026-12-18. The maintainer
said G4 had clearly drifted, did not accept its presentation or maintenance cost,
and then authorized removal plus the replacement direction's jobs 1-3. No commit
was created for the prototype or its removal.

The main session verified the exact 22 G4 paths, removed the 18 new files and
empty directories, and restored the four tracked files to `a0002a4d`. RSTSR was
clean after removal; all eight accepted commits remain intact. The remaining
text below is the historical implementation/review record, not an active plan.
The replacement direction is
[`DOCUMENTATION-DIRECTION-MAIN.md`](DOCUMENTATION-DIRECTION-MAIN.md).

Job 3 is also complete: only `rstsr-agents/CONTEXT.md`,
`rstsr-agents/skills/api-doc-conventions/SKILL.md`, and
`rstsr-agents/skills/api-doc-conventions/references/linalg-traits.md` are
modified. The policy now has adaptive structure, one canonical call-form
presentation, explicit detail ownership, concise authored device notes, and five
generation preconditions. `git diff --check`, Markdown/fence checks, migration
consistency checks, and added-line repository-isolation checks pass. No Rust or
book source changed in job 3. A final cleaned EN/ZH book build and linalg rustdoc
build refreshed ignored outputs: both Reference routes remain, both retired book
routes are absent, and neither function rustdoc page contains the retired
generated section. Jobs 1-3 await maintainer review; no exemplar rework or commit
has started.

Final update: the maintainer explicitly authorized the jobs 1-3 commit, created
as `6c9d958c` (`rstsr-agents (docs): adopt adaptive API doc structure`), and
authorized task 4. The exemplar work is tracked separately in
`G4B-CONCISE-EXEMPLAR.md` and remains uncommitted.

## Authorization and baseline

The maintainer accepted G2 and explicitly authorized its commit and the next
task with "Okay. You can commit this and proceed to next task." G2 is committed
as `a0002a4d` (`book: add information architecture skeleton`). G4 starts from
that clean HEAD on `261217/docs-revamp`.

No rebase, pull, newer-`main` integration, push, PR, or G4 commit is authorized.

## Bounded scope

Implement only:

- the device register and compact capability schema;
- explicit `eigh`/`eigvalsh` semantic-form × concrete-device records;
- generated concise API `# Device support` blocks;
- one function-first public capability page covering the pilot;
- one evidence/audit page and expanded capability JSON;
- deterministic generation and freshness checks.

Constraints: no exhaustive per-device page set, aggregate runtime-verification
claim, volatile current-device facts in policy/renderer expectations, or large
release-validation layer. Source/test inventories seed review but do not prove
semantic support. No G5/G6/G7 work.

The hard pause requires semantic review of every record, passing generation and
documentation checks, a one-fact scratch-worktree maintenance exercise, and
maintainer acceptance of presentation and maintenance cost.

## Routing and preparation

Two fresh DeepSeek-V4.1-Flash high read-only scouts are running:

1. `g4-generation-scout`: co-versioned schema/generator/artifact layout,
   deterministic freshness, CI, and scratch-worktree exercise mechanics;
2. `g4-evidence-scout`: concrete device register, semantic forms, per-record
   implementation/conditions/routes, and exact verification evidence.

The main session will integrate both before implementation. Documentation-support
generation code may use DeepSeek-Flash max with a disjoint file scope; MiniMax-M4
high owns authored prose and record content. Final review requires fresh GLM-5.4
semantic review of every record, separate zh-hans translation review, Kimi low
readability, reusable Kimi high delta finalization, and the maintenance exercise.

## Integrated design, findings, and validation

The scouts' durable reports are `G4-GENERATION-FACTS.md` and
`G4-EVIDENCE-FACTS.md`. The integrated decisions are:

- Use root `capability/` because records span the linalg crate, every device
  crate, and the book. Use Python 3.11+ stdlib `tomllib`/`json`, no new Cargo
  package or third-party dependency.
- Use the compact three-form model: `standard`, `generalized`, and `builder` for
  each family. Ownership/read/mutable/owned availability and write-back/scratch
  behavior are explicit per-record conditions. This gives 2 families × 3 forms ×
  10 concrete devices = 60 records, rather than splitting ownership into 100
  records. `uplo` and `eig_type` remain parameters, not separate forms.
- Register `DeviceCpuSerial`, `DeviceFaer`, six CPU BLAS devices, `DeviceCuda`,
  and `DeviceHip`. Do not register aliases (`DeviceCpu`, `DeviceBLAS`) or
  non-compute rayon/pinned types as capability devices.
- Keep implementation status separate from verification. Faer/OpenBLAS have T1
  runtime-CI wiring; Accelerate has context-gated T2 wiring; MKL/BLIS/AOCL/KML
  are not runtime-verified; CUDA/HIP are host-CI-only. KML `eigvalsh` tuple forms
  are conditional 2-D-only. No aggregate support/runtime claim.
- Generated artifacts: two concise rustdoc blocks, one EN/ZH function-first page
  `reference/device-capabilities`, one EN/ZH `reference/capability-audit`, and
  root `capability/device-capability.json`. Keep JSON in the repository in G4;
  versioned static publication and machine routing remain G7.
- Attach rustdoc through a second `include_str!` attribute in the two anchor rows
  only. Leave authored `eigh.md`/`eigvalsh.md`, `_f`, and dispatch-trait docs
  unchanged. Accepted narrative caveats remain contract documentation; the
  maintenance exercise will change a ledger status that is not contradicted by
  them.
- `generate.py` validates schema/references/evidence/locale parity, renders in
  deterministic declaration order, writes LF-terminated artifacts, and provides
  a write-free byte-comparing `--check`. Tests use structural invariants and
  synthetic in-memory/temp fixtures, never exact current-device expectations.
- Add one small capability job to existing `tier1-linalg-traits.yml` for
  `--check` and stdlib tests. This is the reviewed G4 freshness wiring, not a new
  workflow or release-validation layer. Local bilingual builds remain required.
- Add only stable links from the existing Reference index to the two child
  pages. The Reference index route does not move. Verify the localized category
  label in the build before considering any current.json change.
- The one-fact exercise uses a detached scratch worktree and the actual G4 diff.
  Change KML `eigvalsh` standard `conditional` to `implemented` while retaining
  its 2-D condition, prove freshness failure and propagation, then restore and
  regenerate byte-identical baselines. Do not mutate the main worktree/index.

### Write separation

DeepSeek-Flash max owns only `capability/generate.py`,
`capability/tests/test_capability.py`, and the existing tier-1 workflow. The
MiniMax-M4 high writer owns the TOML records/locale catalogs, capability README,
the two generated-doc attachment lines, and EN/ZH Reference index links. Only the
main session runs the generator during integration, so generated outputs have one
writer. Both agents must leave all other files untouched.

## Integration and review checkpoint

Main generated all seven artifacts. Initial results:

- 16 stdlib capability tests pass; deterministic `--check` passes;
- 16 `doc_draft` tests and 70 Faer integration tests pass;
- 16 linalg doctests pass and crate rustdoc builds;
- cleaned EN and zh-hans book builds pass without warnings;
- both new routes, the preserved Reference route, localized labels, and both
  rustdoc `# Device support` sections are present in built HTML.

The generator is 996 lines and its test module 498 lines after an explicit
compaction pass. Generated sizes are 5.5/4.8 KB for rustdoc additions, 13.2 KB
per public page, 37.8/37.1 KB per audit page, and 60.8 KB normalized JSON.

The live Kimi provider route changed: fresh `g4-kimi-readability` uses
`kimi-coding/k3.1-pro` after `list_subagent_models` discovery. Its report is
`G4-READABILITY-REVIEW.md`: three Major presentation findings, no Critical. It
recommends retaining three semantic forms, making matrices status-plus-exception
only, moving common conditions to form notes, and making audit evidence-first.
It also identifies untranslated evidence explanations and awkward ZH terms.

Fresh `g4-glm-semantic` is reviewing every one of the 60 records. The maintainer
has separately raised concern that the API reference may be too large. Fresh
DeepSeek `g4-doc-size-research` is comparing complete NumPy/CuPy per-function
entries, API indexes, and separate compatibility tables, and writing
`G4-ECOSYSTEM-DOC-SIZE.md`. Presentation remains under revision; G4 is not ready
for acceptance or commit.

## Maintainer redirection and main-session proposal

The maintainer first questioned API-reference size, then questioned whether the
capability system itself matched the original 2026-12-16 synthesis. Research is
recorded in `G4-ECOSYSTEM-DOC-SIZE.md`; independent semantic review of all 60
records is in `G4-SEMANTIC-REVIEW.md`; readability is in
`G4-READABILITY-REVIEW.md`.

The main session's broader proposal is
[`DOCUMENTATION-DIRECTION-MAIN.md`](DOCUMENTATION-DIRECTION-MAIN.md). It favors
concise authored per-item device contracts, adaptive rustdoc sections,
reader-centered book tasks/concepts, and generation only after a named consumer
and demonstrated maintenance benefit. It does not authorize deleting the current
prototype or amending the accepted roadmap. The next action is maintainer review
of that direction.

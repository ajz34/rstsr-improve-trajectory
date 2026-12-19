# G3c-initial core/facade documentation polish

Status: ACCEPTED by the maintainer on 2026-12-18 with "Okay. Accept. Proceed on
next task", then committed as `ed90ff85` (`docs: polish core and facade API
pages`) after the explicit "You can commit." G2 is the next authorized package.

## Authorization and boundary

The maintainer authorized the original roadmap's next step with "just follow
original roadmap. You are going to move forward to next step." This package is
the bounded G3c-initial scope in `ROADMAP.md`, not the deferred 36-family linalg
API-docstring campaign.

- RSTSR baseline: branch `261217/docs-revamp`, HEAD `e3827d62`, clean at start.
- No rebase, pull, newer-`main` integration, push, PR, or RSTSR commit is
  authorized.
- No runtime/API/export changes, new linalg-family batch, G2 pages, G4 ledger,
  or generated device-support matrix.
- `ExpmAPI` and `PinvResult` export omissions remain separate API triage.

### Maintainer simplification refinement

During review, the maintainer identified the cheat sheet's backend notes as too
verbose and authorized simplification. The main session agreed for this page
type: a cheat sheet should provide fast API mapping, not duplicate a backend
reference. Splitting dense bullets into more sub-bullets would not fix that
ownership problem.

The qualification is evidence preservation. Most detailed per-family public
docstrings do not exist yet, so the current detailed notes are preserved in
`G3C-CHEATSHEET-DETAILS.md` and the source-cited fact packs for later family
batches. The public cheat sheet retains only concise availability and a clear
statement that implementation presence does not imply every dtype, form, or
runtime. The extension page remains a separate concise status/reference
surface. No trajectory path is referenced from tracked public documentation.

The writer reduced the backend section from 163 lines to 24 lines and preserved
all 161 removed content lines verbatim in
[G3C-CHEATSHEET-DETAILS.md](G3C-CHEATSHEET-DETAILS.md). The section now has a
short framing paragraph and four bullets covering additional backend entries,
CPU-only entries, generalized eigenproblems, and builders. It no longer carries
the per-family result, ownership, numerical, runtime, or failure essays. The
lead corrected one framing sentence so it does not imply that the deferred
per-function docstrings already exist.

## Routing and work packages

The current `SUBAGENT-POLICY.md` and live model routes were inspected before
dispatch. DeepSeek-V4.1-Flash at `high` performs two disjoint read-only scouts:

1. facade generalized-eigenproblem, builder, and device/form availability;
2. `PinvRtol`, redundant rustdoc links, and Array API evidence ownership.

The planned remaining routes are MiniMax-M4 at `high` for authored edits,
because the availability corrections include difficult cross-device semantics,
fresh GLM-5.4 at `high` for independent semantic review, Kimi K3.1 Pro at `low`
for readability, and the reusable Kimi K3.1 Pro at `high` for delta finalization.
The main session integrates, checks scope, and runs final validation.

## Scout findings

### Targeted repairs and conformance evidence

DeepSeek-V4.1-Flash (`g3c-repair-scout`, high) completed a read-only inspection
and ran the three baseline rustdoc commands successfully. It reproduced exactly
three redundant-link warnings in `rstsr-core/src/format/mod.rs` and one in
`rstsr-linalg-traits/src/traits_def.rs`; the facade had none.

- `PinvRtol` currently reverses the matrix-axis rule. The verified rule is last
  two matrix axes under `RowMajor` and first two under `ColMajor`. Batch shapes
  are respectively `shape(x)[:-2]` and `shape(x)[2:]`; an array tolerance
  broadcasts to that batch shape with trailing alignment under `RowMajor` and
  leading alignment under `ColMajor`. Evidence: `rstsr-linalg-traits/src/stack.rs`,
  `faer_impl/{batch,pinv}.rs`, `rstsr-common/src/layout/broadcast.rs`, and the
  existing Faer/stack tests. There is no direct ColMajor pinv batch/rtol test;
  the rule follows from shared source and shared order tests, so this package
  does not expand into new runtime tests.
- Remove redundant explicit targets from [`pinv`] in `PinvRtol` and from
  `Display`, `LowerExp`, and `UpperExp` in the core format module. Rustdoc and
  rendered HTML confirm that the shortcut links preserve the same destinations.
  Leave the accepted G3b `EighResult`/`EighArgs_` scoped lint allows unchanged.
- The Array API conformance target is 2025.12. Evidence is the faer-backed
  `rstsr_faer.api` namespace and the `rstsr-faer-py-tests` harness, which owns
  the exact official suite/spec pins and a separate NumPy baseline. Evidence:
  `rstsr-agents/skills/rstsr-faer-py-tests/SKILL.md` and
  `crates-interop/rstsr-faer-py/binding/python/rstsr_faer/api.py`.
- Replace the introduction's unqualified "compliance is testified" wording with
  the target, evidence owner, partial-conformance qualification, and a statement
  that `/latest/` table URLs are navigation references, not the semantic pin.
  Do not copy volatile suite revisions or dated counts into the public page and
  do not mass-rewrite links.
- Update the `PinvRtol` tracker note after repair so it no longer calls the
  notice known-wrong or cites its pre-G3b line numbers. This tracker maintenance
  does not mark the `pinv` family done or open its full documentation batch.

### Facade availability

DeepSeek-V4.1-Flash (`g3c-facade-scout`, high) completed a read-only source
audit. Its availability findings are source-level implementation evidence, not
claims of runtime verification.

- `solve_symmetric`, `lu`/`lu_factor`/`lu_solve`, `ldl`, and
  `cho_factor`/`cho_solve` are implemented on CPU BLAS devices and CUDA/HIP,
  not Faer. The existing blanket "BLAS-only" label is therefore stale.
- `lstsq`, `schur`, and the listed matrix functions are CPU-BLAS-only, with no
  Faer or CUDA/HIP entry. Replace ambiguous "BLAS-only" with that explicit
  scope rather than implying GPU support.
- Generalized `eigh` exists on Faer, CPU BLAS, and CUDA/HIP. Generalized
  `eigvalsh` exists on CPU BLAS and CUDA/HIP, not Faer; DeviceKML is 2-D only.
  Generalized `eig`/`eigvals` are CPU-BLAS-only; CUDA/HIP refuse those forms.
- `EighArgs` and `SVDArgs` are available on CPU BLAS and CUDA/HIP, not Faer,
  and take 2-D operands. SVD builder details are source-verified but do not yet
  have accepted authored API docs.
- The initial draft added concise semantic qualifications where broader
  availability labels required them. The maintainer's later simplification
  removes those essays from the cheat sheet and preserves them in staging.
  The extension page retains only its status/reference notes. Do not turn either
  page into a generated support matrix or full family reference.
- The canonical Faer-only table rows and executable tests remain unchanged.
  The corrections belong in introductory and backend-note prose, plus the
  extension page's availability notes. No new cheat-sheet row is added, so the
  artifact-triad rule does not require new Rust or Python parity blocks.

Primary group evidence includes `rstsr-linalg-traits/src/faer_impl/mod.rs`,
the CPU device `linalg_auto_impl/mod.rs` sets, CUDA/HIP
`linalg/func_impl/mod.rs`, the shared `blas_impl` and CUDA/HIP `func_impl`
entries, and the accepted G3b `eigh`/`eigvalsh` docs. The scout's complete
source-cited report is preserved in [G3C-FACADE-FACTS.md](G3C-FACADE-FACTS.md).
The targeted-repair report is preserved in
[G3C-REPAIR-FACTS.md](G3C-REPAIR-FACTS.md).

## Edits, review, and validation

MiniMax-M4 (`g3c-minimax-writer`, high) owns the six authorized RSTSR files:
the two facade pages, the core conformance introduction, the core format module,
`traits_def.rs`, and the linalg documentation tracker. No nested support-code
worker is needed because this package adds no examples or generation wiring.

Main-session baseline validation at `e3827d62`:
`cheatsheet_core` 12 passed, `cheatsheet_linalg` 13 passed, and
`python3 rstsr/tests/cheatsheet/parity.py` exited 0. The Rust tests used release
mode, `--features linalg`, `RUST_BACKTRACE=1`, and serial test threads.

The writer completed exactly the six authorized files. Its initial integrated
diff was 142 insertions and 84 deletions, including line wrapping. The main session
inspected the complete diff: Faer-only tables/tests are unchanged, all blanket
availability labels are replaced with explicit backend scopes, the builder and
generalized-form notes are synchronized, and the targeted repairs remain small.
`git diff --check` passes. CSV parsing confirms 69 data rows, unique surfaces,
`type:PinvRtol` still `partial,G3c`, and `family:pinv` still `todo,G3c`.

Fresh GLM-5.4 (`g3c-glm-semantic`, high) completed an interrupted initial review
before the simplification scope change. It found no Critical/Major issue and two
Minor extension-page wording issues: KML's 2-D limit applies to standard and
generalized `eigvalsh`, and `eigvals` must not be described as returning right
eigenvectors. See
[G3C-SEMANTIC-REVIEW-INITIAL.md](G3C-SEMANTIC-REVIEW-INITIAL.md).

Fresh GLM-5.4 (`g3c-glm-semantic-final`, high) then completed the independent
review of the simplified artifact. It found no Critical/Major issue and confirmed
all current availability claims. Its report retains S1/S2 and adds N1: avoid the
word "duplicate" where it could imply that deferred per-function docs already
exist. See [G3C-SEMANTIC-REVIEW-FINAL.md](G3C-SEMANTIC-REVIEW-FINAL.md).

Kimi K3.1 Pro (`g3b-kimi-readability`, low, reused for consistent voice)
completed the wording review with three actionable findings: split the Array API
introduction, separate dense backend availability/behavior/limitation prose, and
remove repeated axis wording in `PinvRtol`. The complete report is
[G3C-READABILITY-REVIEW.md](G3C-READABILITY-REVIEW.md). The maintainer's
simplification refinement supersedes R2's proposed reorganization: remove the
cheat-sheet detail rather than splitting it into more prose. R1 and R3 remain
applicable to their separate surfaces.

The same readability reviewer inspected the compact replacement and reported no
new actionable issue. It confirmed that the section is clear, appropriately
qualified, does not imply deferred docs exist, and resolves R2 by removal.

Kimi K3.1 Pro (`docs-kimi-finalizer`, high, reused) triaged only S1, S2, N1, R1,
R2, and R3 and applied the accepted final edits. No additional review cycle or
new-issue search occurred.

Delta finalization is complete. S1, S2, N1, R1, and R3 were fixed; R2 was
already resolved by the maintainer-approved simplification. See
[G3C-DELTA-FINALIZATION.md](G3C-DELTA-FINALIZATION.md). No finding remains
open, rejected, or deferred from the raised review outputs.

Initial main-session validation of the writer's diff:

| Check | Result |
| --- | --- |
| `cargo test -p rstsr-core --doc` | 369 passed, 0 failed, 2 ignored |
| Linalg `--doc --release --features faer` | 16 passed, 0 failed |
| Linalg `--test '*' --release --features faer` | 16 `doc_draft` + 70 other = 86 passed, 0 failed |
| Facade `cheatsheet_core` without linalg | 12 passed, 0 failed |
| Facade `--test '*' --release --features linalg` | 12 core + 13 linalg passed, 0 failed |
| `python3 rstsr/tests/cheatsheet/parity.py` | exit 0 |
| Rustdoc: core; linalg+faer; facade default; facade documented full features | all exit 0, no warnings; the four recorded redundant-link warnings are gone |
| `cargo fmt` check for the three crates; `git diff --check` | pass |

All linalg test commands used `RSTSR_DEV=1`, `RUST_BACKTRACE=1`, release mode,
and `--test-threads=1`. The known OpenBLAS library-path warning and intentional
invalid-`eig_type` DSYGVD diagnostic remain expected environment/test output.

The cheat-sheet skill's literal no-linalg `cargo test -p rstsr --test '*'`
command exits 101 because Cargo expands the wildcard to `cheatsheet_linalg`,
whose target declares `required-features = ["linalg"]`. This is command/target
selection, not a source regression. The no-linalg check therefore names
`cheatsheet_core` explicitly; the documented wildcard remains valid with
`--features linalg` and passes.

## Final main-session result

The final RSTSR diff contains exactly six documentation files, 98 insertions and
169 deletions:

- `rstsr/src/docs/cheatsheet_linalg.md`
- `rstsr/src/docs/array_api_standard_extension.md`
- `rstsr-core/src/docs/array_api_standard.md`
- `rstsr-core/src/format/mod.rs`
- `rstsr-linalg-traits/src/traits_def.rs`
- `rstsr-linalg-traits/tests/tracking/doc_coverage.csv`

The main session inspected the final content and delta. It reran the complete
test gate after finalization: 369 core doctests passed with 2 ignored; 16 linalg
doctests passed; 86 linalg integration tests passed; 12 core and 13 linalg
cheat-sheet tests passed in the required feature combinations; Python parity,
formatting, and `git diff --check` passed. The finalizer's three rustdoc builds
also passed with zero warnings and preserved rendered link destinations. The
four recorded baseline redundant-link warnings are eliminated.

The known OpenBLAS library-path warning and intentional invalid-`eig_type`
DSYGVD diagnostic remain expected test output. No direct ColMajor pinv
array-tolerance test was added; that source-backed statement remains documented
without expanding this documentation-only package into runtime test work.

G3c's six-file diff was committed as `ed90ff85`; the commit contains exactly the
accepted 98 insertions and 169 deletions. The RSTSR worktree was clean after the
commit. No rebase, pull, push, or PR occurred. All G3c agents and background jobs
finished. The maintainer's acceptance unblocks and authorizes G2.

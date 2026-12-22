# Concise eigh/eigvalsh/EighArgs exemplar

Status: ACCEPTED and committed as `919bf70e` (`rstsr-linalg-traits (docs):
streamline eigen API exemplars`) on 2026-12-18 after the maintainer said "Okay.
Can git commit." Exactly the four accepted files were committed. The worktree is
clean. The maintainer's inspection gate and targeted revision feedback are
resolved.

## Authorization and baseline

The maintainer explicitly authorized jobs 1-3's commit and this fourth task:
"Okay and commit. Now proceed on the 4th task of exemplar rework." Jobs 1-3 are
committed as `6c9d958c` (`rstsr-agents (docs): adopt adaptive API doc structure`).
The exemplar starts from that clean HEAD on `261217/docs-revamp`.

No exemplar commit, rebase, pull, newer-main integration, push, or PR is
authorized. Do not start G5/G6/G7 or generalize the exemplar to other families.

## Goal

Demonstrate the accepted adaptive API style while preserving every
caller-relevant contract:

- one canonical `# Call forms` presentation, replacing rather than duplicating
  the existing `# Overload List` on these substantially reworked anchors;
- ownership and mutation in Parameters/Returns, without a second enumeration;
- advanced builder fields/options/examples on `EighArgs` and built-record detail
  on `EighArgs_`;
- result fields/conversions on `EighResult`, with anchors linking rather than
  repeating them;
- concise authored `# Device support` notes with exact form availability and
  real device-specific exceptions, without a matrix, CI register, or capability
  JSON;
- one common tested example per anchor, with additional examples only when they
  resolve a distinct caller question;
- `eigvalsh` owns eigenvalues-only and availability differences and links shared
  Hermitian/generalized semantics to `eigh`;
- no arbitrary byte target. Judge completeness, duplication, and readability.

Current authored sources are 361 lines for `eigh.md` and 290 for `eigvalsh.md`.
The ecosystem review shows that G3b's visible authored layer, not only the
retired G4 block, is larger than the sampled NumPy/CuPy/SciPy counterparts.
Reduction must come from ownership and repetition, not dropping necessary
shape/order/numerical/error facts.

## Authorized source scope

Only these existing files may change:

- `rstsr-linalg-traits/src/docs/eigh.md`;
- `rstsr-linalg-traits/src/docs/eigvalsh.md`;
- `rstsr-linalg-traits/src/traits_def.rs`, limited to user-facing `EighArgs`,
  `EighArgs_`, `EighResult`, and directly related linalg doc comments;
- `rstsr-linalg-traits/tests/doc_draft/eigh.rs` and `eigvalsh.rs`, only when a
  visible example changes or moves.

No public API, runtime code, dispatch behavior, export, feature, Cargo/CI,
book/page, translation, generated capability data, or unrelated family edit.
Rustdoc remains English-only, so a separate zh-hans book review is not applicable
unless the scope is later amended.

## Evidence and process

Use current source/tests as authority. `G4-EVIDENCE-FACTS.md`,
`G4-SEMANTIC-REVIEW.md`, `G4-ECOSYSTEM-DOC-SIZE.md`, and G3b records are inputs,
not replacements for current-source review. In particular, verify Faer ownership
and availability, KML's 2-D eigvalsh tuple restriction, CUDA/HIP builder drivers,
failure behavior, complex diagonal wording, and generalized forms.

Follow the newly committed `api-doc-conventions` skill and linalg profile. Any
new or changed visible example must be doc_draft-first, run, deterministic, and
asserted. Existing doc_draft examples may be reused in their moved location
without inventing output.

MiniMax-M4 high authors the bounded source diff. Main reviews and integrates it.
Fresh GLM-5.4 high performs semantic review; fresh Kimi K3.1 Pro low performs
readability review. Reusable Kimi high handles bounded finalization if needed.
No translation review is applicable to English-only rustdoc.

Special exception added by the maintainer on 2026-12-18: after the writer
finishes, STOP for maintainer inspection before any main-session code/write-style
review or independent semantic/readability review. Do not start reviewers or
finalization until the maintainer explicitly resumes them. The writer may finish
its own implementation validation; the handoff must distinguish writer-reported
results from main-session checks.

## Validation gate

- Relevant `doc_draft` tests and the complete linalg integration suite pass
  serially with the existing feature setup;
- linalg doctests and rustdoc pass;
- generated dispatch traits and `_f` variants remain minimal;
- all moved/removed facts retain a clear canonical home and link;
- independent semantic and readability reviews resolve every Critical/Major
  finding;
- `git diff --check` and final main-session diff review pass;
- maintainer accepts the exemplar before any generalization or commit.

## Findings and validation

The special maintainer-inspection gate precedes the review and main-validation
steps below.

### Writer handoff

The MiniMax writer reports exactly four changed files:

- `rstsr-linalg-traits/src/docs/eigh.md`: 361 -> 262 lines; visible bytes
  14,628 -> 12,299;
- `rstsr-linalg-traits/src/docs/eigvalsh.md`: 290 -> 235 lines; visible bytes
  11,577 -> 10,611;
- `rstsr-linalg-traits/src/traits_def.rs`: doc comments only for
  `EighArgs_`/`EighArgs`; no code or `EighResult` change;
- `rstsr-linalg-traits/tests/doc_draft/eigh.rs`: module-header comment only.

Both anchors now use `# Call forms` and concise authored `# Device support`, with
the old `# Overload List` removed. Builder details moved to the argument types.
The writer reports three examples per anchor and one on `EighArgs`, all reused
from existing doc_draft examples.

Writer-run checks, not independently rerun by main: 16 doc_draft tests passed;
7 doctests passed; cargo doc passed without broken-link warnings; diff check
passed. The complete integration suite and main validation remain pending after
maintainer inspection.

The writer left semantic questions for later review, notably Faer's complex
diagonal behavior before tridiagonal reduction and a possible CUDA/HIP mutable
`b` write-back contradiction between source and a builder docstring. KML's shared
n-D standard eigvalsh test mismatch remains explicitly out of scope. These have
not been reviewed or resolved by main.

STOP HERE under the maintainer's special exception. Reviewers and finalization
start only after an explicit resume instruction.

### Maintainer inspection feedback and revision

The maintainer said the result is generally good and supplied revision feedback,
which resumes main review and a bounded writer/scout revision:

- fact-check the comparison between RSTSR's `a` ownership forms and SciPy's
  `overwrite_a`; preserve the stronger Rust mutation/write-back distinctions;
- split the three `a` ownership cases and independent Row/Column Major Notice
  rules into lists, and apply the same treatment to other long independent
  clauses where useful;
- use a DeepSeek source scout for the remaining semantic questions and coordinate
  its findings with the writer;
- check whether mutable generalized `b` should have the conservative contract
  "scratch; contents unspecified after the call", without promising a Cholesky
  factor or preservation;
- let `eigh` carry shared/generalized examples for `eigvalsh`; retain the
  existing `eigh` link and remove eigvalsh's redundant builder example;
- leave the KML shared-test mismatch as-is and spend no further time on it.

Fresh `eigen-semantics-scout` is checking SciPy overwrite semantics, Faer's
complex diagonal path, and CPU/CUDA/HIP mutable-`b` behavior. No independent
semantic/readability reviewer starts until the bounded revision is integrated.

### Revision integration and main validation

The writer completed the bounded revision. Main reviewed the current four-file
diff and ran the full local gate:

- 16 doc_draft tests passed;
- 70 Faer integration tests passed serially;
- 6 doctests passed (three eigh, two eigvalsh, one EighArgs);
- crate rustdoc built successfully;
- `git diff --check` passed;
- exactly the four reported files changed, with 260 insertions and 380
  deletions; doc_draft logic is unchanged apart from its header comment.

The revision adds the requested nested ownership/order lists, cautious SciPy
overwrite comparison, source-derived Faer diagonal wording, conservative mutable
`b` scratch contract, and eigvalsh example delegation. No KML investigation or
out-of-scope CUDA/HIP source edit occurred.

Fresh `concise-glm-semantic` and `concise-kimi-readability` are now reviewing the
integrated result. Main explicitly asked semantic review to check whether the
shared EighArgs ownership prose distinguishes eigvalsh's scratch-only `a` from
eigh's eigenvector write-back. No reviewer has edited files.

### Final review and acceptance handoff

Reports: `G4B-SEMANTIC-SCOUT.md`, `G4B-SEMANTIC-REVIEW.md`, and
`G4B-READABILITY-REVIEW.md`.

GLM initially found one Major blocker: shared EighArgs ownership prose implied
that eigvalsh returned eigenvectors. Kimi finalization corrected EighArgs_ and
EighArgs to distinguish successful eigh write-through from eigvalsh scratch. It
also fixed the tuple-only off-order qualifier, HIP legacy-route wording, Returns
paragraph structure, direct OpenBLAS feature wording, and the standalone general
Hermitian advice. Targeted GLM and Kimi re-reviews found no remaining Critical or
Major finding. Main added the final disambiguating "before" in the HIP sentence.

Final main-run checks after finalization:

- 16 doc_draft and 70 integration tests passed serially;
- 6 doctests passed;
- rustdoc, `cargo fmt --all -- --check`, and `git diff --check` passed;
- final rustdoc was rebuilt again after the last HIP wording clarification;
- all agents are stopped;
- exactly four files changed: the two anchors, `traits_def.rs` doc comments, and
  the doc_draft header comment. Final diff: 275 insertions, 388 deletions.
  `eigh.md` is 284 lines and `eigvalsh.md` 238 lines.

No runtime/public API/book/translation/Cargo/CI change is included. The KML
shared-test mismatch is deliberately unchanged. The CUDA/HIP internal mutable-b
comment discrepancy is recorded in the scout report and remains outside this
package. The OpenBLAS doc_draft test still checks an implementation-specific
post-state without making it a public contract.

Accepted and committed. The maintainer asked for the next proposed job before any
further work. The proposal is a bounded bilingual device-selection guide; it is
not authorized or started. No generalization to another family has occurred.

Post-acceptance main update: the original `919bf70e` commit was rebased onto
`34914659` and is now `b330cd72`; its four-file content is unchanged. See
`MAIN-UPDATE-2026-12-18.md`.

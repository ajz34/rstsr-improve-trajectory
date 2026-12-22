# Implementation plan — eigh documentation vertical slice

Date: 2026-12-16. Research context: `GRILL-OUTCOME.md` and `SYNTHESIS.md`.
Implementation repository: `rstsr`; base `78c4c3115bfd9fa350a9b7b2fc81af32306278b6`;
branch `261216/docs-eigh-vertical-slice`.

This is human-in-the-loop delegation, not an automated-workflow session. Workers
may edit their assigned scope and run checks. No commit, push, PR, or merge is
authorized by this plan. Pause with the complete diff for maintainer review at
the end of the slice.

## 1. Scope and design ownership

The first slice covers the four public free functions `eigh`, `eigh_f`,
`eigvalsh`, and `eigvalsh_f`. The two panic-version functions are full anchors;
the `_f` functions are minimal variants. It includes standard and generalized
forms, stacked forms, mutable/owned behavior where it differs, builder entry
forms where they differ, five public device classes, and pinned-host transfer
endpoints. It does not change runtime behavior or public function signatures.

The planning worker's proposed exclusion of `eigvalsh` is rejected: the accepted
outcome calls for a real backend exception, and KML's 2-D-only `eigvalsh` is the
best-documented exception. The full slice therefore covers both anchors rather
than only `eigh`.

The harness uses Node.js 22 and JSON under `book/docs-harness/`, with no new npm
dependencies, no network at generation/build time, deterministic checked-in
outputs, and `--check` freshness verification. The exact workspace version is
read from root `Cargo.toml`; dates and source/evidence commits are curated
snapshot facts, never wall-clock or ambient-HEAD output.

Non-goals for this slice: the rest of linalg/core, the full book IA/quickstart,
`llms.txt` and other AI presentation surfaces, a runtime change, automatic merge,
and a parallel canonical Read the Docs publication redesign. Read the Docs
settings that only the maintainer can change remain a manual follow-up.

## 2. Example-first gate

Before generated docs, add `rstsr-linalg-traits` `doc_draft` tests and run them.
Examples cover:

- standard `eigh` with default and explicit `UPLO`;
- generalized `eigh`, including an explicit `eig_type`;
- standard and generalized `eigvalsh` (OpenBLAS for the generalized form);
- successful and non-square-error `_f` calls;
- BLAS mutable/owned write-back;
- default-`UPLO` behavior under RowMajor and ColMajor.

Display only deterministic eigenvalues. Verify eigenvectors by shape, residual,
and orthogonality rather than sign-dependent output. Paste real `--nocapture`
output and assert displayed strings byte-for-byte. Doctest wiring comes after the
doc_draft tests pass.

## 3. Ledger and public vocabulary

Source files:

- `book/docs-harness/data/snapshot.json`: schema version, source commit/date,
  included scope, NumPy `2.5.2` and Array API `2024.12` reference pins;
- `book/docs-harness/data/devices.json`: official device register and concrete
  CPU BLAS backends, crate/feature/runtime/docs metadata and source references;
- `book/docs-harness/data/eigh.json`: semantic forms and one record per form ×
  concrete device type;
- `book/docs-harness/schema.json` and `README.md`: closed vocabulary and editing
  contract.

Every record carries stable ID, API/form, exact device type, status, route,
verification, structured conditions, evidence, lifecycle, and gap/condition
reason. CPU BLAS grouping is derived presentation only. `DeviceCpu` and
`DeviceBLAS` are aliases, not ledger devices. Pinned host endpoints are
`not applicable` for compute, not `not implemented`.

Status tokens are `implemented`, `conditional`, `not implemented`, and
`not applicable`. Verification tokens are `runtime-CI`, `runtime-manual`,
`host-CI-only`, `compile-only`, and `not verified`. Verification is never folded
into implementation status and no unqualified `supported` token is emitted.
Grouped CPU BLAS summaries link to concrete backend details rather than implying
uniform evidence.

Split forms where behavior differs. In particular, distinguish single-matrix and
stacked `eigvalsh`: KML implements the 2-D route but not stacked standard or
generalized `eigvalsh`. Faer implements standard `eigh`/`eigvalsh` and generalized
`eigh`, but not generalized `eigvalsh` or mutable write-back. Record the KML
vector-computing `eigvalsh` route and GPU driver/policy restrictions without
turning implementation details into vague `partial` labels.

Validation includes schema/types/enums, unique IDs, device/API references,
per-backend coverage, mandatory reasons, evidence path existence, CI-vs-runtime
rules, complete manual-run metadata, no `/latest`, no workspace-local paths, and
source scans for unledgered `EighAPI`/`EigvalshAPI` implementors. Node renderer
tests prove determinism and failure cases.

## 4. Evidence adopted for this snapshot

Implementation facts are backed by source and test references in the ledger.
Existing CI supports runtime-CI for Faer, OpenBLAS, and conditionally triggered
Accelerate; MKL/BLIS/AOCL/KML have no runtime CI at this base. CUDA/HIP CI is
host-only/compile-only.

New manual hardware evidence, all at source commit `78c4c311` on 2026-12-16:

- CUDA host `a-Revomech`, NVIDIA GeForce RTX 5070 Laptop GPU, driver
  `595.112.07`, CUDA runtime `13010`, cuSOLVER `cusolverGetVersion = 12007`,
  cudarc ABI pin `13040`: 7 filtered `eigh` and 5 filtered `eigvalsh`
  `entry_linalg_cuda` tests passed, plus all 26 `test_linalg_entries` behavior
  tests. Commands use `--test-threads=1` and are recorded verbatim in evidence.
- HIP host `MSI`, AMD Radeon RX 9070 (`gfx1201`), HIP `7.17.26434`, hipSOLVER
  `3.8.0`, rocSOLVER `3.38.0`: 7 filtered `eigh` and 5 filtered `eigvalsh`
  `entry_linalg_hip` tests passed, plus 2 `test_eigh_manifest` complex regression
  tests and all 26 `test_linalg_entries` behavior tests. Commands use
  `LD_LIBRARY_PATH=/opt/rocm/lib` and `--test-threads=1`.

Manual evidence states its actual test/dtype scope; it is not promoted to
runtime-CI and does not claim unexecuted configurations. HIP's exact-version
docs.rs URL is used as the intended release target per the maintainer's explicit
2026-12-16 instruction that HIP will be released soon and may be assumed
released for this documentation work.

## 5. Generated surfaces

The generator owns and checks:

- `rstsr-linalg-traits/src/docs/generated/eigh-device-support.md` and the
  corresponding `eigvalsh` fragment, starting with `# Device support`;
- full authored anchor Markdown with the generated block after the row/column
  notice and before overloads/parameters; minimal `_f` docs link to the anchor;
- feature-independent `rstsr::device_support` facade documentation listing all
  five classes and linking exact workspace-version API docs, never `/latest`;
- bilingual `book/docs/reference/device-support/` pages: index, Serial, Faer,
  CPU BLAS, CUDA, HIP, with explicit stable anchors;
- `book/static/data/capabilities.json`, the resolved machine record with version,
  snapshot, legends, counts and checksum.

The index is a small status-only function × device-class table. Per-device pages
are primary and expose form, call forms, status, route, verification, conditions,
and evidence. CPU BLAS adds concrete backend rows and its KML exception. Every
capability table has a caption/lead-in, explicit row key, version/snapshot/scope,
local legend, no blank or glyph-only semantics, declared completeness, source
and machine-record provenance.

Book English is canonical; the generator emits zh-hans counterparts in the same
change. A diff-based translation checker requires a changed English docs/dev page
to have its mapped zh-hans counterpart added or changed in the same diff. It does
not retroactively require untouched legacy translations. Semantic translation
review remains a review gate.

## 6. Policy, versioning, and trust repairs

Before generated sections become normative:

- amend `api-doc-conventions` for conceptual surface neutrality, implemented
  rstsr-core + rstsr-linalg-traits scope, canonical device-block placement,
  generated checked-in blocks, and linalg doc_draft/doctest enforcement;
- append a dated ADR-0007 amendment for linalg doc_draft scope;
- add ADR-0019 for the capability-ledger architecture, with book symlink and
  zh-hans translation;
- add `book-doc-conventions`, register it, and update the bilingual book guide;
  remove the blanket AI-prose prohibition and document truthful provenance,
  generation, parity, tables, and review.

A localized banner reports the exact workspace version and whether the source is
at its `rstsr-v<version>` release tag. Generated pages use the workspace version
and curated snapshot date. Existing stale user-page `0.3.5` labels are fixed by a
checked codemod in both locales; the guide defines version as documented source
baseline, with `date`/`reviewed` carrying content-review truth separately. No
historical ADR version is rewritten.

Correct the directly identified stale eigh/device statements and incorrect
non-tuple calls in touched user pages in both languages. Keep broader book
rewrites out of this slice. Make existing readme/device lists point to the
generated facade/book views rather than presenting themselves as the capability
ledger.

## 7. Ordered work and write ownership

1. Example worker: linalg `Cargo.toml` + `doc_draft` tests only. Lead inspects and
   runs the examples before harness scaling.
2. Rustdoc worker: macro/doc slot and authored anchor/type docs, using the passed
   doc_draft outputs; no ledger or generated file hand-editing.
3. Harness worker: Node schema/validator/renderers/tests/data and generated
   outputs, including the supplied manual evidence.
4. Policy/book worker: skills, ADRs/translations, guide, version/banner, targeted
   stale-claim corrections. Disjoint scopes may be delegated separately, but only
   one writer per checkout at a time unless separate worktrees are used.
5. Lead integrates, runs generation, and resolves cross-surface links.
6. CI worker: docs-harness PR/main checks, linalg doctest/doc_draft steps with
   OpenBLAS, and deploy freshness gate. Device test commands stay single-threaded.
7. Independent proposal and re-review workers inspect semantic claims, standards,
   translation parity, and the complete diff. Accepted fixes are revalidated.

## 8. Acceptance checks

At minimum:

```bash
node book/docs-harness/generate.mjs --validate
node book/docs-harness/generate.mjs --check
node --test book/docs-harness/test
node book/docs-harness/check-translations.mjs --base 78c4c3115bfd9fa350a9b7b2fc81af32306278b6

RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --test doc_draft \
  --release --features faer -- --test-threads=1 --nocapture
RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --doc \
  --release --features faer -- --test-threads=1
RUSTDOCFLAGS="-D warnings" cargo doc -p rstsr-linalg-traits --no-deps --features faer
RUSTDOCFLAGS="-D warnings" cargo doc -p rstsr --no-deps --features linalg
(cd book && npm ci && npm run build)
```

Also run targeted facade tests, rustfmt/clippy warranted by touched Rust files,
and confirm generated output remains unchanged after a second generation. Review
the complete diff, reconcile with current `main`, and report any unexecuted
backend checks or maintainer-only publication cleanup explicitly. Stop before
commit/push/PR for maintainer acceptance.

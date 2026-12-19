# Phase 2: required book teaching gaps

Status: COMPLETE on 2026-12-19. Initial base `f9519031` on
`261217/docs-revamp`, clean existing checkout `/home/a/rstsr_pack/rstsr`.
The authoritative content plan is `ROADMAP.md` §5, packages 2A-2J.

Phase 5 addendum (2026-12-19): the deferred CUDA run is now complete on the
available NVIDIA host. CUDA reports 11 stream/event tests + 8 shared policy
tests passed; the optional two-device path returned early on the one-GPU host.
HIP was rerun at 11 + 10 passed. See `PHASE5-ROUTING-RELEASE.md` for exact
evidence and the bilingual evidence-text updates. This supersedes the residual
"no CUDA runtime evidence" sentence below; the publication and unrelated
follow-ups remain.

## Delivery boundaries

Sidebar side commit completed separately as `3fcb06a4`. The first Phase 2
non-GPU commit is `527386d5` (32 files, 123 listing tests, bilingual build,
GLM/Kimi review and final delta corrections). The GPU writer is active.

Exactly two Phase 2 commits, in this order:

1. **Non-GPU package**: 2A advanced indexing, 2B tensor/device conversion, 2C
   device-order interoperability, 2D ownership/manipulation/signatures, 2G CPU
   threading/parallel BLAS, 2H broadcasting/stacked operations, 2I Rust buffers
   and interop, and 2J efficient tensor workflows.
2. **GPU package**: 2E CUDA/HIP streams/events/pinned memory and 2F CUDA/HIP
   GEMM/linalg compute policy.

A separate no-review DeepSeek-Flash high scout commit handles only the
Docusaurus Fundamentals default-expanded sidebar behavior. It is not a Phase 2
commit and must not touch Phase 2 paths.

Each Phase 2 package has one MiniMax-M4 authored-doc writer, which owns any
nested DeepSeek-Flash high source scouts/listing workers. Main integrates,
runs independent semantic and writing/translation review, returns consolidated
findings to the writer, validates the delta, and commits once. No push/PR,
runtime change, public API change, or user-visible reference to trajectory/RUAA.

## Shared requirements

- Land English and natural zh-hans together with matching listings/anchors.
- Real executed output and assertions before visible output; identify the
  tested crate/version/feature/device configuration.
- Book prose teaches reader decisions and techniques; API docs own exact local
  contracts. Useful overlap is allowed, especially compute policy and
  broadcasting.
- Revalidate every downstream-inspired technique against current RSTSR. Do not
  copy RUAA-specific aliases, process policy, domain kernels, or benchmark
  claims.
- No article per tip, capability database, exhaustive runtime matrix, or
  unverified hardware claim.
- Record bounded paths, source evidence, review dispositions, and residual
  uncertainty in package notes under this trajectory directory.

## Completion

Final Phase 2 commits:

- `527386d5` `book (docs): add non-GPU tensor teaching guides`: 32 files,
  packages 2A-D and 2G-J, 123 default CPU listing tests.
- `be7710d8` `book (docs): add CUDA and HIP technique guides`: 15 files,
  packages 2E/2F, independent current-source GPU listing workspace, 21 HIP
  runtime tests and CUDA compile-only checks.

Separate sidebar commit: `3fcb06a4` expands Fundamentals by default in both
locales, one metadata file, no review by maintainer request.

Final gates on the settled tree: default book 16 binaries / 123 tests, HIP 11
stream/event/pinned + 10 compute-policy tests with displayed outputs asserted,
CUDA compile-only with explicit toolkit pin, no-feature GPU listing build,
bilingual production builds, scoped rustfmt, link/anchor and diff checks clean.
Final GLM semantic and Kimi writing/translation delta reviews have no open
Critical/Major/Medium blocker. No push, PR, runtime, or public API change.

Residual evidence/follow-ups at Phase 2 completion: the NVIDIA host was offline,
so CUDA had no runtime evidence and all such claims were source-derived/labeled.
This gap was closed within the stated one-GPU limit by the Phase 5 addendum
above. Device README book links
are forward references until merge and redeployment. Stale CUDA comments about
streams in `same_device`, the pre-existing core `order_semantics` overstatement,
and unrelated old listing output/formatting issues remain separate follow-ups.

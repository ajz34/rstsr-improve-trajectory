# Phase 2 GPU package (2E, 2F): writer notes

Phase 5 addendum (2026-12-19): the historical compile-only CUDA limitation in
this writer report is superseded by `PHASE5-ROUTING-RELEASE.md`. The exact
be7710d8 listings subsequently passed 11 stream/event + 8 shared policy tests on
the NVIDIA host; its one visible GPU returned the two-device test early. HIP
was rerun at 11 + 10 passed, with all 21 displayed-output blocks matched.

Author: MiniMax-M4 authored-doc writer (`phase2-gpu-writer`), working directly in
`/home/a/rstsr_pack/rstsr` on branch `261217/docs-revamp`, base HEAD `527386d5`.
No commit, push, rebase, fetch, or worktree was performed by this writer; the
lead reviews, validates, and makes the single GPU Phase 2 commit.

Status: both GPU pages are authored in EN and zh-hans, the listings are wired and
executed on HIP, and every gate below was re-run by this writer after the last
edit.

## 1. Bounded paths (exact)

Tracked files this package created or edited (nothing else):

English book pages (`book/docs/`):

| Path | Package | Action |
| --- | --- | --- |
| `fundamentals/12-gpu_streams_events_and_pinned_memory.mdx` | 2E | new page |
| `fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx` | 2F | new page |
| `fundamentals/07-device_selection.mdx` | 2E, 2F | two entries in `## Where to look next {#next-steps}` |
| `fundamentals/00-installation.mdx` | 2E, 2F | one paragraph after the HIP support-document link, inside the GPU setup section |
| `reference/index.mdx` | 2E, 2F | two entries under `## Book reference {#book-reference}` |

zh-hans mirrors, same relative paths under
`book/i18n/zh-hans/docusaurus-plugin-content-docs/current/`.

Listing sources (`book/listings/gpu-current/`, a NEW independent Cargo workspace):

| Path | Package | Action |
| --- | --- | --- |
| `Cargo.toml` | 2E, 2F | new file; own `[workspace]` table, path dependency on the in-tree `rstsr` facade, features `cuda` and `hip` |
| `tests/gpu_streams_events.rs` | 2E | new file, 12 anchors (1 alias + 11 tests) |
| `tests/gpu_compute_policy.rs` | 2F | new file, 11 anchors (1 alias + 10 tests) |

Device-crate documentation readmes (added by the review-fix round, because roadmap
2E requires the execution page to be linked from both device crates):

| Path | Package | Action |
| --- | --- | --- |
| `crates-device/rstsr-cuda/readme.md` | 2E, 2F | new `## Book guides` section, two published-book links |
| `crates-device/rstsr-hip/readme.md` | 2E, 2F | new `## Book guides` section, two published-book links |

Neither readme is included in rustdoc (`rstsr-cuda/src/lib.rs` and
`rstsr-hip/src/lib.rs` include only `support.md` or their own module docs), so
the edit reaches crates.io and GitHub rendering only. **Publication timing:** the
two links point at `https://restgroup.github.io/rstsr/docs/fundamentals/...`,
which becomes live only after this branch is merged and the book is rebuilt and
deployed; until then they are forward references from the readmes.

`git status --porcelain -uall` shows exactly these 15 paths (10 modified or new
`.mdx`, 1 `Cargo.toml`, 2 listing files, 2 readmes).
`book/listings/gpu-current/Cargo.lock` and `book/listings/gpu-current/target/`
are ignored by the existing `book/.gitignore` patterns (`Cargo.lock`, `target/`).

Explicitly out of scope and untouched: every `rstsr-*` crate source, rustdoc,
`Cargo.toml`, and CI file (the two readmes above are documentation files, not
crate sources); `book/Cargo.toml` and `book/Cargo.lock` (both byte-identical;
the lock file is git-ignored in any case); `book/sidebars.js` and
`book/sidebars-dev.js` (reserved for the separate sidebar scout); the nine
non-GPU pages of the first Phase 2 commit.

## 2. Version and test approach

The default book listing workspace resolves `rstsr` **0.10.4** from crates.io,
which predates the current CUDA/HIP surface. The GPU listings therefore live in
their own workspace that path-depends on the in-tree sources:

- `book/listings/gpu-current/Cargo.toml` has its own `[workspace]` table, so it is
  not a member of `book/Cargo.toml` (`members = ["listings/features*"]` does not
  match `listings/gpu-current`), and the default CPU-only book build and its
  123-test suite never see a GPU dependency. No `book/Cargo.lock` change was
  needed or made.
- Dependency: `rstsr = { path = "../../../rstsr", default-features = false }` with
  features `cuda = ["rstsr/cuda", "rstsr/linalg"]` and
  `hip = ["rstsr/hip", "rstsr/linalg"]`. Every displayed behavior is therefore
  executed against the working tree (0.11.0-alpha.1 at HEAD `527386d5`), which is
  also the version the page front matter declares.
- The remark plugin resolves `file=<stem>` by searching the whole `listings/`
  directory for a unique file stem; the two new stems are unique.
- Backend-neutral listings: each anchor is written once against a two-line alias
  block (`gpu` and `Dev`), because both preludes export the shared `Cuda*` names
  as well as the canonical `Hip*` aliases. Anchors whose behavior is genuinely
  backend-specific are gated per backend and carry a backend-specific anchor
  name (`policy_ordered_fallback_hip_01`, `policy_exhaustion_hip_01`).
- The 2E listing additionally carries a file-level
  `#![cfg(any(feature = "cuda", feature = "hip"))]` so the package also builds
  with no feature selected; the 2F listing gates each test the same way.

Evidence level per backend:

- **HIP: executed.** Host `MSI`, two AMD Radeon RX 9070 (`gfx1201`), ROCm with
  hipBLAS/hipBLASLt/hipSOLVER, stable toolchain, `--test-threads=1`.
- **CUDA: compile-only.** The NVIDIA host `tailscale-revomech` was offline for the
  whole session (`tailscale status`: "offline, last seen 5h ago"; `tailscale ping`
  and `ssh` time out), so **no CUDA runtime run happened and none is claimed**.
  The CUDA configuration is compiled with `CUDARC_CUDA_VERSION=12060` and
  `--no-run`; both listing files build under it.

Commands (from `book/listings/gpu-current/`):

```
RUSTUP_TOOLCHAIN=stable cargo test --features hip --test gpu_streams_events -- --nocapture --test-threads=1
RUSTUP_TOOLCHAIN=stable cargo test --features hip --test gpu_compute_policy -- --nocapture --test-threads=1
RUSTUP_TOOLCHAIN=stable CUDARC_CUDA_VERSION=12060 cargo test --features cuda --test <stem> --no-run
```

## 3. Nested workers

All nested agents were `deepseek-account/deepseek-flash` at reasoning effort
`high`; none used `max`. The two scouts were read-only against the repository;
the two listing workers wrote one listing file each and no `.mdx`.

| Worker | Role | Report |
| --- | --- | --- |
| `w-2e-scout` | read-only source scout, streams/events/pinned | `PHASE2-GPU-SCOUT-2E.md` (317 lines) |
| `w-2f-scout` | read-only source scout, compute policy | `PHASE2-GPU-SCOUT-2F.md` (501 lines) |
| `w-2e-listing` | `tests/gpu_streams_events.rs` | `PHASE2-GPU-LISTING-2E.md` (156 lines) |
| `w-2f-listing` | `tests/gpu_compute_policy.rs` | `PHASE2-GPU-LISTING-2F.md` (193 lines) |

This writer read both fact packs and both listing reports, then authored all
prose, the page structure, the navigation, and the EN/zh-hans text, and made the
final listing edit (the file-level `cfg` in the 2E listing).

## 4. Sources, corrections, and facts that shaped the prose

1. **`same_device` does not compare the stream, and the existing book sentence is
   correct.** `crates-device/rstsr-cuda/src/device.rs:700-708` compares the
   `Arc` identity of the per-ordinal object, the flags as stored, and the default
   order. The device guide (`07-device_selection.mdx:95`) was therefore left
   unchanged. The contradictory sentence is a **stale comment** at
   `crates-device/rstsr-cuda/src/stream.rs:24-25` (and an ambiguous phrase at
   `src/lib.rs:10`); see open item 1.
2. **`ComputeMode` and `ComputeRule` are structs, not enums.** The page teaches
   `ComputeMode { policy, precision }` and `ComputeRule { output, mode }`
   accordingly (`compute_mode.rs:421-428`, `:510-516`).
3. **The ordered fallback never appends `Effective`.** A non-empty matching list
   that is exhausted produces `RSTSRError::UnImplemented` naming every attempted
   rule and reason; the executed HIP message is quoted in the listing.
   `geev` keys on the input scalar type, which is the one exception to the
   output-type key.
4. **HIP refuses `Reduced` and `Emulated` per family.** The executed HIP run
   shows the exact reason strings (`hipBLASLt has no floating-point emulation
   controls`, `hipBLAS has no floating-point emulation controls`), and the
   capability report on this host shows `cusolver_version: None` with
   `cusolver_available: true`, which the page does not misread as "no solver".
5. **The pinned transfer free functions are not in the facade prelude.**
   `h2d_pinned_async` and `d2h_pinned_async` need the backend crate, so the
   listings use the conversion methods instead and the page links the two
   functions in rustdoc. No direct dependency on `rstsr-cuda`/`rstsr-hip` was
   added to the listing package.
6. **Pinned consuming conversions block.** `into_device`/`change_device` from a
   pinned tensor wait at the pinned source's `Drop`; only the borrowing
   `to_device` returns after enqueue. A device-to-pinned result is host-ready
   only after an accessor or `synchronize` syncs the buffer event.
7. **Errors carry a location prefix.** The listings compare the variant and the
   cleaned message tail rather than raw `Debug`, so no absolute path appears in
   any displayed output.
8. **docs.rs has no `rstsr-hip`.** Every HIP link on both pages points at GitHub
   (crate directory and support statement). The `rstsr-cuda` links were verified
   individually against docs.rs, which serves `0.11.0-alpha.1`; the item paths
   that 404 were corrected (`device/struct.DeviceCuda.html`,
   `pinned/device/struct.DeviceCudaPinned.html`,
   `pinned/buffer/struct.PinnedBuffer.html`,
   `matmul/tensor/trait.TensorCudaMatMulAPI.html`).
9. **Two GPUs are visible on the HIP host**, so the optional two-ordinal listing
   was kept and executed; it returns early when `device_count() < 2`.
10. **No performance or accuracy claim was written.** The 2E listing asserts
    values, ordering, and pointer identity only; the 2F listing asserts exact
    small-integer products, resolution verdicts, and error text only. The pages
    state explicitly what they do not promise.

## 5. Validation actually run (by this writer, after the last edit)

- HIP, focused: `gpu_streams_events` **11 passed, 0 failed**; `gpu_compute_policy`
  **10 passed, 0 failed**; every `// output:` block matches the executed stdout
  (verified by the listing workers and re-run here).
- CUDA, compile-only: both listing files build with
  `CUDARC_CUDA_VERSION=12060 ... --no-run` (exit 0). No CUDA test was executed.
- No-feature build of the listing package: exit 0 for both files.
- `rustfmt --edition 2021 --config wrap_comments=false --check` on both listing
  files, nightly toolchain: clean.
- Default CPU-only book suite, unchanged command from the non-GPU notes:
  **16 test binaries, 123 tests, 0 failures** (arithmetics_and_broadcasting 14,
  common_functions 4, cpu_threading 7, device_order_interop 7, device_selection 5,
  efficient_workflows 6, indexing 16, installation 2, numpy_cheatsheet 5,
  order_issue 7, ownership_techniques 8, structure_and_ownership 10,
  tensor_creation 15, tensor_rust_conversion 15, welcome 1, why_rstsr 1). The
  new workspace does not join it, so there is no CPU regression.
- `npm run clear && npm run build` in `book/`: `[SUCCESS] Generated static files
  in "build"` and `[SUCCESS] Generated static files in "build/zh-hans"`, no
  warning or error line. Both new pages render in both locales, the listing
  blocks are present in the rendered HTML (including the executed HIP refusal
  message), and no page reports a missing listing reference.
- Anchor cross-check: every `file=`/`anchor=` reference in both locales of both
  new pages resolves to exactly one `// ANCHOR:`/`// ANCHOR_END:` pair in the
  listing files (12 references per locale on page 12, 11 on page 13).
- `git diff --check`: clean. New files have no trailing whitespace and end with
  a newline. No em dash or en dash in any new or changed file. No local,
  trajectory, or RUAA reference in any new or changed line.

## 6. Open items and unresolved limits for the lead

1. **Stale source comment, outside this package's file scope.**
   `crates-device/rstsr-cuda/src/stream.rs:24-25` says the device value's stream
   participates in `same_device` "strictly", and `src/lib.rs:10` calls
   `CudaStreamObj` "user-visible, strictly compared". Both are contradicted by
   `device.rs:700-708` and by the shared tests (`test_device_basic.rs:58-79`,
   `test_kernels.rs:241-256`). The book is correct; the rustdoc comments are a
   separate follow-up.
2. **No CUDA runtime evidence.** The NVIDIA host was offline for the whole
   session. If it returns, the two listing files can be run there unchanged with
   `--features cuda`; the CUDA-only behavior described on the pages is
   source-level and capability-gated, and no CUDA output is quoted anywhere.
3. **No positive `verify_compute` readback was demonstrated.** The 2F listing
   enables the flag with an `Effective` policy and shows `verified: None`; no
   emulated route ran on this host, so the page describes the readback from
   source and says what it does not cover.
4. **No non-zero HIP GEMM workspace was observed.** The probed f32 cases report
   `0 B, none` on this host; the page states the workspace policy semantics and
   the cuSOLVER independence without claiming a measured budget.
5. **Linalg policy execution is not in the listings.** The 2F listing exercises
   GEMM resolution, per-call entries, the capability report, and the error
   paths; cuSOLVER and cuTENSOR appear only as capability rows. The HIP
   per-family refusal summary on page 13 comes from the source and the HIP
   support statement.
6. **`pinned_host_view_01` strides are row-major specific.** The printed
   `[1, 4]` stride reflects this build's default order and must not be
   generalized to a `col_major` build.
7. **The 2E listing needs the trait imports that sit outside the anchors**
   (`use gpu::{CudaSyncAPI, TensorPinnedHostViewAPI, TensorPinnedHostViewMutAPI};`).
   The page says so in prose next to the alias block instead of duplicating an
   import inside every anchor.

## 7. Review-fix round: finding-by-finding dispositions

Both reviews (`PHASE2-GPU-SEMANTIC-REVIEW.md`, `PHASE2-GPU-READABILITY-REVIEW.md`)
were read in full and every finding was applied in EN and zh-hans. The listing
edits were made by this writer directly (four small, comment-and-anchor changes),
then re-executed. No nested agent was needed for this round.

| Finding | Disposition | What changed |
| --- | --- | --- |
| Semantic M1 (cuTENSOR `Performant`) | applied | Page 13 family table, CUDA cell of the cuTENSOR row now reads "`Effective`, `Pedantic`, `Reduced`, and `Emulated`, gated by capability; `Performant` never fits" (ZH mirror), matching the policy table on the same page and `C/einsum/flags.rs:129-131`. |
| Semantic Me1 (`out::<TC>()`) | applied | Page 13 now says the builder does nothing until `out::<TC>()` (or `out_f`) names the output storage type, and names the mixed-storage case as the reason. |
| Semantic Me2 (CUDA cross-ordinal events) | applied | Page 12 now says CUDA has no RSTSR pre-check and passes the request to the binding, that by the binding's source `record` on another context is rejected before the driver call while `wait` is left to the driver, and that this CUDA path was not executed. No `DeviceError` prediction remains. |
| Semantic Me3 (`eig` input) | applied | Page 13 now says the input is still scratch and must be treated as destroyed. |
| Semantic L1 (campaign-notes pointer) | applied | Both info boxes now name the workspace, the version, the exact commands, the executed counts, and what is source-derived. The campaign-notes sentence is gone from all four pages. |
| Semantic L2 (one HIP-specific listing) | applied | Page 13 says "two HIP-only listings" in the info box and "the next two listings" where they appear. |
| Semantic L3 (listing headers) | applied | Both listing headers now read "Build with `--features hip` or `--features cuda`; run with `-- --test-threads=1`." No session state remains in tracked code. |
| Semantic L4 (scalar transfers) | applied | Page 12 transfer table now says "single-element host reads and writes (`get_index`, `set_index`, `to_scalar`)"; the limits bullet matches. |
| Semantic L5 (HIP `Pedantic` gate) | applied | Page 13 states that HIP acceptance is also subject to the loaded libraries, with the `hipblasSetMathMode` example. |
| Semantic L6 / Readability M4 (`MatMulResolution`) | applied | Page 13 now describes one resolution of the current call (selected or final attempted rule, route, workspace requirement, one verdict), names `resolve_matmul_shapes`, and points at `trace_matmul` / the exhaustion message for per-attempt lines plus `MatMulResolution::trace_line(m, k, n, batch)`. The "before and after the call" bullet now says preflight plus traces. |
| Semantic L7 (stride comment) | applied | The listing comment now says "(row-major default order)". |
| Semantic L8 / Readability m6 (event example) | applied | Page 12 states that the tensor operations in the example are ordered by RSTSR even without the event, so the listing demonstrates the event API and not a case only an event can fix; the listing carries the same comment. The pipeline paragraph is now an operation order (producer, record/wait when explicit raw-work ordering is needed, consumer). |
| Semantic L9 / Readability M5 (device-crate links) | applied | `crates-device/rstsr-cuda/readme.md` and `crates-device/rstsr-hip/readme.md` gained a `## Book guides` section with the two published book URLs. Bounded scope expanded by exactly these two documentation files; see section 1. |
| Readability M1 (evidence boxes) | applied | Page 12 box: 11 executed HIP tests on this page, CUDA compile-only, no HIP-only anchor, backend differences source-derived. Page 13 box: 10 executed HIP tests on this page, 21 across both pages, two HIP-only listings, CUDA compile-only, and the CUDA / BLAS-3 / cuSOLVER / cuTENSOR / HIP-numerical statements marked as source-derived. |
| Readability M2 (`Performant`) | applied | The main definition now carries the family distinction (GEMM plain outcome, handle-mode families need the emulation capability, cuTENSOR never fits); the blanket "does not fit where none exists" sentence is gone, and the refusal sentence was rewritten accordingly. |
| Readability M3 (`WorkspacePolicy::None`) | applied | `None` is now "provides no RSTSR user workspace, so a route that requires one declines"; the section opening says emulated GEMM and Lt routes "can require" scratch space and that the resolved route reports its actual requirement; the emulated-GEMM paragraph says the rule declines under `None`. |
| Readability M6 ("only the spellings differ") | applied | Page 12 now says the caller-visible API is shared and that most same-ordinal recipes differ only in spelling, with the behavioral exceptions listed as source-derived and not exercised by the listings. |
| Readability m1 (hidden preamble) | applied | Page 12 discloses `rstsr::prelude::*`, `std::sync::Arc`, and the three traits, and states that the listings select exactly one backend feature at a time (a harness restriction, not an RSTSR one). Page 13 carries the same one-feature sentence; its anchors already import inside themselves. |
| Readability m2 (linalg half) | applied | Page 13 states after the introduction that the worked calls use GEMM while the same device-level rules apply per linalg driver call. |
| Readability m3 (test machinery) | applied | `policy_vocabulary_01` no longer displays `ComputePolicy::ALL` or the all-output-type expansion (still asserted after the anchor); `policy_exhaustion_hip_01` prints the message head and the first decline while the full message stays asserted; the three-stream pipeline listing is now inside a `<details>` block on the page. |
| Readability m4 (Chinese wording) | applied | `不契合` and `不愿` are gone from page 13: the arithmetic-policy sentence, the refusal sentence, the two table cells, and the exhaustion sentence now use "不满足该策略" / "该策略适用" / "无法提供该算术". |
| Readability m5 (performance wording) | applied | `WRITE_COMBINED` is described as a driver allocation flag with uncached host reads, and the listing's narrow evidence is stated; the pinned-memory opening now says a host/device transfer; the installation transition reads "Once your GPU setup is working" / "GPU 环境可以运行之后". |

Validation re-run after the round (same host, same commands as section 5):

- HIP focused: `gpu_streams_events` 11 passed, `gpu_compute_policy` 10 passed, 21
  runtime tests, 0 failures; all 21 `// output:` blocks machine-checked against
  the executed stdout (0 mismatches).
- CUDA compile-only: both listing files build with `--no-run`, exit 0.
- No-feature build of the listing package: exit 0.
- Nightly `rustfmt --edition 2021 --config wrap_comments=false --check` on both
  listing files: clean.
- Bilingual book build: `[SUCCESS]` for `build` and `build/zh-hans`.
- Default CPU-only book suite re-run as a final check: 16 binaries, 123 tests, 0
  failures, identical to the non-GPU baseline. No test wiring changed in this
  round; the only non-book files touched are two documentation readmes.
- `git diff --check` clean; no em or en dash added by this round (the five in
  `rstsr-hip/readme.md` are pre-existing lines the diff does not touch).

## 8. Final bounded delta (after the second review round)

Two remaining findings were fixed; nothing else changed.

| Finding | Disposition | What changed |
| --- | --- | --- |
| Kimi Major, page 12 pipeline recipe | applied | EN line 162 and ZH line 162 now state the recipe unambiguously: enqueue the producer work, record an event on the **producer's** stream, wait for that event on the **consuming** stream, then enqueue the consumer work. The previous English was ambiguous and the Chinese said the event was recorded on the consuming stream. |
| Kimi Minor, long exhaustion fixture inside the visible anchor | applied | In `gpu_compute_policy.rs`, the full expected-message literal and the full-message assertions (`declined == expected`, the `debug.ends_with(...)` tail check, and the two `cannot serve:` contains checks) now sit **after** `// ANCHOR_END: policy_exhaustion_hip_01`. The visible anchor keeps the setup, the resolution assertions, the `UnImplemented` variant check, the no-implicit-`Effective` check, and now derives the displayed head and first decline from the returned error message itself instead of from the hidden fixture. |

The event-ordering comments in `gpu_streams_events.rs` were checked against the
corrected recipe and needed no change: the anchor records on stream B (the
producer) and waits on stream A (the consumer).

Validation for this delta, same host and commands as section 5:

- HIP focused: `gpu_compute_policy` 10 passed, `gpu_streams_events` 11 passed,
  21 runtime tests, 0 failures; all 21 `// output:` blocks machine-checked
  against the executed stdout, 0 mismatches.
- CUDA compile-only: both listing files build with `--no-run`, exit 0; the
  no-feature build also exits 0.
- Nightly `rustfmt --edition 2021 --config wrap_comments=false --check` on both
  listing files: clean.
- Bilingual book build re-run after the edits; `git diff --check` clean; the
  working tree still holds exactly the 15 paths of section 1.

# Phase 2 GPU writing-style and translation review

Reviewer: fresh Kimi K3.1 Pro readability/translation pass

Scope: the complete GPU Phase 2 worktree relative to `527386d5`: all 13 changed/new files, including both new pages in English and zh-hans, all six full navigation pages in both languages, `gpu-current/Cargo.toml`, and both complete listing files. `ROADMAP.md`, `DOCUMENTATION-DIRECTION-MAIN.md`, `PHASE2-GPU-NOTES.md`, both scout reports, and both listing reports were read. RSTSR remained read-only; no tests or builds were rerun in this pass.

## Verdict: CHANGES REQUESTED

No Critical finding. Six Major issues should be fixed before acceptance.

The package has two recognizably different and potentially useful journeys: execution/ordering/ownership on page 12, and arithmetic selection/refusal/inspection on page 13. The API overlap is mostly justified by teaching, the concise CUDA/HIP comparison tables are useful rather than a capability ledger, and the Chinese is generally careful and complete. Acceptance should nevertheless wait for correction of several central policy statements, clearer evidence boundaries, and the missing device-crate navigation required by 2E.

## Critical

None.

## Major

### M1. The evidence boxes contradict themselves and do not bound the source-derived backend claims

- Stream evidence: EN `book/docs/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:14-16`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:14-16`
- Compute evidence: EN `book/docs/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:14-16`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:14-16`
- HIP-only listings introduced at EN `book/docs/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:73-81`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:73-81`
- Source-derived stream differences: EN `book/docs/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:184-189`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:184-189`
- Source-derived HIP numerical differences: EN `book/docs/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:180-187`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:180-187`

"Every listing runs" is immediately qualified by "CUDA ... compiled but not executed"; Chinese uses the still stronger `运行`. Page 13 then says "The one listing" / `唯一 ... 示例` is HIP-specific, but both `policy_ordered_fallback_hip_01` and `policy_exhaustion_hip_01` are HIP-only. In addition, the cross-ordinal CUDA behavior, HIP peer-copy behavior, and HIP linalg numerical differences are not exercised by these listings. The notes correctly record those evidence gaps, but the public pages currently read as if the listing evidence covers more than it does.

**Fix:** Say "All listing sources compile in their respective configurations; the HIP listings were executed on the named AMD host, while CUDA was compile-only." On page 13, say "two HIP-only listings." Add an explicit evidence sentence to the backend-difference sections: these are source-derived implementation contracts, not behaviors observed in this package's runtime listings. In particular, label the CUDA cross-ordinal error mapping as source-derived/untested, or remove that runtime prediction and link to the device contract. On page 13, distinguish executed HIP GEMM refusal behavior from source-derived BLAS-3/cuSOLVER/cuTENSOR and numerical behavior. Keep the exact toolkit version with the named HIP evidence if the page retains the claim of a tested configuration.

### M2. `Performant` is given two incompatible rules

- General procedure-policy explanation: EN `book/docs/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:55-57`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:55-57`
- Correct family-specific qualification in the table: EN `book/docs/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:109`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:109`
- Supporting canonical API wording: `crates-device/rstsr-cuda/src/compute_mode.rs:169-174`

The prose says `Performant` "does not fit where the backend offers no such strategy." The table later says GEMM may run plainly where no vendor strategy exists, which is also what the HIP GEMM behavior requires. A reader cannot use the first statement to predict the HIP result.

**Fix:** Put the family distinction in the main definition, not only in the later table: `Performant` explicitly selects the strategy where offered; GEMM permits a non-emulated/plain outcome, handle-mode BLAS-3/cuSOLVER need the emulation capability to which that strategy applies, and cuTENSOR declines it. Remove the blanket no-strategy statement in both languages.

### M3. `WorkspacePolicy::None` first sounds universal and is then contradicted by emulated GEMM

- EN `book/docs/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:124-131`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:124-131`

Line 129 says `None` "runs every route with no user buffer" / `让所有路径都在没有用户缓冲区的情况下运行`; line 131 correctly says emulated GEMM requires nonzero workspace and therefore cannot run under that policy. Line 124 likewise says emulation and Lt routes "need" a buffer without acknowledging the observed zero-workspace HIP cases shown immediately above it.

**Fix:** Define `None` as "provide no RSTSR user workspace; a route that requires one declines." Retain the separate statement that cuSOLVER work buffers are independent and that emulated GEMM declines. Change line 124 to "Emulated GEMM and Lt-based routes can require scratch space; the resolved route reports the actual requirement." Apply the same distinctions in Chinese.

### M4. The inspection section promises per-attempt history and after-call facts that `MatMulResolution` does not contain

- General inspection promise: EN `book/docs/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:26-28`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:26-28`
- Detailed resolution claim: EN `book/docs/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:158-160`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:158-160`
- Actual single-result structure: `crates-device/rstsr-cuda/src/compute_mode.rs:749-783`
- Single-line formatting, not an attempt list: `crates-device/rstsr-cuda/src/compute_mode.rs:792-822`

A `MatMulResolution` contains one selected or final attempted rule/route and one verdict. It does not contain "the verdict of each attempt." Nor does resolving after a call automatically retrieve what that earlier call did. The actual per-attempt record is emitted only when tracing is enabled. These statements blur the otherwise useful distinction between preflight resolution and execution traces.

**Fix:** At lines 26-28, say readers can preflight a resolution and inspect attempts through enabled traces. At line 158, say the value reports the selected/final rule, route, workspace requirement, and verdict; refer to `trace_matmul`/`trace_linalg` for every attempt. Do not imply that a fresh resolution is a recording of a previous launch.

### M5. The required inbound links from both device crates are absent

- Requirement: `ROADMAP.md:190-208`, especially `:192-194`
- CUDA crate root has the relevant module overview but no book link: `crates-device/rstsr-cuda/src/lib.rs:1-23`
- HIP crate root delegates to CUDA's execution-model overview but has no book link: `crates-device/rstsr-hip/src/lib.rs:14-26`
- CUDA readme's usage ending: `crates-device/rstsr-cuda/readme.md:28-29`
- HIP readme's compute-policy section: `crates-device/rstsr-hip/readme.md:59-72`

Installation, the device guide, Reference, and the two new pages link to one another well, but 2E explicitly requires the execution page to be linked from both device crates. There are no such links anywhere under either crate. Readers starting at the backend documentation therefore cannot discover the new execution guide.

**Fix:** Add a short "Book guides" link pair in the CUDA and HIP crate-root documentation or readmes, covering both the execution guide and the compute-policy guide. Use stable published book URLs appropriate to rustdoc/readme contexts. This requires a deliberate, minimal scope expansion beyond the writer's current 13-file list; record it in the task notes.

### M6. "Only the spellings differ" contradicts the backend-difference section that follows

- Claim: EN `book/docs/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:167-182`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:167-182`
- Behavioral differences: EN `book/docs/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:184-189`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:184-189`

The page first establishes shared implementation, then overstates translation as "Only the spellings differ" / `差别只在拼写`, and immediately lists event errors and peer-copy synchronization differences. This weakens the central CUDA/HIP mental model: shared source and caller-visible aliases do not imply identical behavior.

**Fix:** Say "Most same-ordinal recipes differ only in spelling; the behavioral exceptions follow." Keep the alias table, then introduce the exceptions as source-derived behavior with the evidence qualification from M1. Apply the same wording in Chinese.

## Minor

### m1. Disclose the whole shared listing preamble and the one-feature-at-a-time requirement

- EN `book/docs/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:20-25`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:20-25`
- Hidden imports: `book/listings/gpu-current/tests/gpu_streams_events.rs:16-20`
- Alias definitions: both listing files at their `*_backend_alias` anchors

The required trait-import disclosure is present, which is good. However, the stream anchors also rely on hidden `use rstsr::prelude::*;` and `use std::sync::Arc;`. The two alias blocks define the same names under both features, so enabling `cuda` and `hip` together does not compile even though the device guide correctly says the real backends can coexist.

**Fix:** Put all shared imports in the visible preamble or disclose them together with the traits. State that these teaching listings select exactly one backend feature at a time; this restriction belongs to the listing harness, not to RSTSR itself.

### m2. Give the linalg half of the compute-policy journey one worked call or an explicit GEMM-only boundary

- Page title and promise: EN `book/docs/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:8-12`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:8-12`
- Worked calls: `book/listings/gpu-current/tests/gpu_compute_policy.rs:95-553`
- Existing prose-only linalg material: EN `book/docs/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:83,163-187`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:83,163-187`

Every worked numerical call is GEMM. Linalg appears through the `geev` exception, a family table, and source-derived differences. The conceptual transfer is explained, but the page title promises a GEMM-and-linalg journey that the examples never quite complete.

**Fix:** Prefer one small, device-wide-policy linalg example with an explicit HIP-executed/CUDA-compile-only label, or state near the introduction that the worked calls use GEMM while the same device-level fallback rules apply per linalg driver call. Do not add a driver matrix to solve this.

### m3. Shorten visible test machinery; retain the checks outside the teaching anchors

- Vocabulary listing and full variant output: EN `book/docs/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:30-47`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:30-47`; `book/listings/gpu-current/tests/gpu_compute_policy.rs:17-92`
- Long HIP error payload: EN `book/docs/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:73-81`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:73-81`; `book/listings/gpu-current/tests/gpu_compute_policy.rs:194-250`
- Large stream pipeline: EN `book/docs/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:158-165`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:158-165`; `book/listings/gpu-current/tests/gpu_streams_events.rs:438-504`

Neither prose page is an exhaustive rustdoc duplicate, but the expanded listings make the compute page read partly like a conformance suite. `ComputePolicy::ALL`, every constructor's display text, exact assertion-internal error tails, and the full pipeline implementation obscure the decisions the prose is teaching.

**Fix:** Keep the strong assertions in the test files, but narrow the visible anchors to the smallest complete teaching fragment and a few meaningful output lines. Move exhaustive variant/output checks and exact long error matching outside the displayed anchor. Consider a short pipeline helper or an advanced collapsible section rather than presenting the whole pipeline at the first reading.

### m4. Replace the Chinese `不契合` calque and anthropomorphic refusal wording

- `不契合`: `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:53-57,107-109`
- `设备为什么不愿提供`: `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:78`

The translation is semantically aligned overall, but `不契合` is an awkward repeated calque for a policy "not fitting," and `不愿` makes the device sound intentional.

**Fix:** Use "无法满足该策略"/"该策略不适用" and "设备为什么无法提供该算术" respectively. Keep identifiers and policy names unchanged.

### m5. Remove the remaining unqualified performance wording and narrow two introductory claims

- `WRITE_COMBINED`: EN `book/docs/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:140-145`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:140-145`
- Pinned-memory opening: EN `book/docs/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:10`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:10`
- Installation transition: EN `book/docs/fundamentals/00-installation.mdx:289`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/00-installation.mdx:285`

"Fast device writes" is a performance characterization on a page that otherwise carefully disclaims performance evidence; the listing checks only flag values and allocation lengths. Pinned memory also does not decide whether every transfer can be asynchronous, only host-side transfer behavior. "Once a GPU build runs" is an unnatural English transition.

**Fix:** Describe `WRITE_COMBINED` as a driver allocation flag with uncached host reads and state the listing's narrow evidence. Change the opening to "whether a host/device transfer can be asynchronous." Change installation to "Once your GPU setup is working" / "GPU 环境可以运行之后".

### m6. Clarify what the explicit-event example adds and repair the pipeline ordering sentence

- Event motivation versus example: EN `book/docs/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:79-88`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:79-88`; `book/listings/gpu-current/tests/gpu_streams_events.rs:160-192`
- Pipeline wording: EN `book/docs/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:165`; ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:165`

The event example uses ordinary RSTSR tensor operations, which the page has just said already receive automatic foreign-stream ordering. It demonstrates event syntax but not the motivating raw-driver-work case. The later instruction that a chunk "must be enqueued after the event or the automatic ordering" is not an actionable sequence.

**Fix:** Explicitly say the example makes an already-supported tensor dependency visible for teaching, while events become necessary for raw driver work outside RSTSR's knowledge. Rewrite the pipeline sentence as an operation order: enqueue producer work, record/wait for an event when explicit raw-work ordering is needed, then enqueue consumer work; ordinary RSTSR tensor operations perform their own input/output ordering.

## Reader-journey and parity assessment

- **2E execution journey:** Strong sequence from stream ownership to `same_device`, events, synchronization scopes, transfer blocking, pinned ownership, host views, and a pipeline. The safety qualifications are unusually useful. M1/M6 and m6 affect clarity, not a missing topic.
- **2F policy journey:** Good progression from vocabulary to arithmetic/procedure policies, ordered fallback, per-call replacement, configuration errors, workspace, verification, and preflight inspection. M2-M4 affect central decision rules and must be corrected. m2 and m3 would make the journey less GEMM-heavy and less test-like.
- **CUDA/HIP clarity:** The shared-source explanation and compact spelling/family tables are appropriate. They do not constitute the rejected exhaustive capability matrix. The needed correction is to separate aliases/shared design from actual backend differences and runtime evidence.
- **Performance/runtime claims:** No benchmark numbers or speed promises are present. The remaining `WRITE_COMBINED` wording is covered by m5. HIP execution versus CUDA compilation is a good explicit distinction, but M1 must correct its scope and listing count.
- **API overlap:** Appropriate in principle. The book explains the decision model while linking exact definitions and exhaustive conditions to rustdoc. Narrowing visible listings per m3 preserves that relationship without making the pages rustdoc duplicates.
- **EN/ZH structural parity:** Both pairs have identical explicit heading IDs, ordered listing anchors, link targets, admonition structure, and metadata. Page 12 has 12 matching listing references per language; page 13 has 11. All references resolve to unique, correctly paired listing anchors.
- **Navigation/metadata:** Filename prefixes 12/13 work with the autogenerated sidebar, and the installation/device/Reference additions are semantically matched in both languages. Current date/version metadata is present. M5 is the remaining navigation gap.
- **Hygiene:** The diff contains exactly the declared 13 paths. `git diff --check 527386d5` passed. No package-local absolute path, trajectory path, or stale translation metadata was found. The independent listing workspace is correctly excluded from the CPU-only book workspace. Validation results above are read from the writer/listing reports; this read-only review did not rerun GPU tests or the bilingual build.

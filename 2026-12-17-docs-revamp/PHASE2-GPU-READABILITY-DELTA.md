# Phase 2 GPU readability/translation delta review

Reviewer: fresh Kimi K3.1 Pro delta pass

Scope: targeted read-only re-review of the current GPU Phase 2 worktree against all six Major and six Minor findings in `PHASE2-GPU-READABILITY-REVIEW.md`, including the current EN/ZH pages, edited listing regions, device-crate readmes, navigation diff, and updated writer notes. No tests or builds were rerun; the writer reports 21 HIP tests passed, CUDA compile-only passed, and the bilingual build passed after the edits.

## Verdict: CHANGES REQUESTED; DO NOT COMMIT YET

No Critical finding. One new Major bilingual ordering error blocks commit. One residual Minor progressive-disclosure issue remains. All other original findings are resolved.

## Major blocker

### D-M1. The revised pipeline sentence assigns event recording to the wrong stream in Chinese

- English: `book/docs/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:162`
- Chinese: `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx:162`
- Correct listing sequence: `book/listings/gpu-current/tests/gpu_streams_events.rs:168-176`

Chinese says `在消费流上记录事件并等待它`: record the event on the consuming stream and wait for it. That event would not capture the producer's prior work, so it does not establish the intended dependency. English leaves the recording stream unstated in "record an event and wait for it on the consuming stream," which permits the same misreading. This is an immediate regression in the m6 rewrite.

**Fix in both languages:** enqueue producer work; **record the event on the producer stream**; make the consuming stream wait for that event when explicit raw-work ordering is needed; then enqueue consumer work. For Chinese, use `在生产者流上记录事件，并让消费者流等待该事件`. After this localized correction, no broader re-review is needed.

## Residual Minor

### D-m1. The full exhaustion-error fixture is still inside the visible anchor

- Display reference: EN/ZH `book/docs/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:84` and `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx:84`
- Visible anchor: `book/listings/gpu-current/tests/gpu_compute_policy.rs:193-252`
- Full expected payload and raw-debug matching still visible: `book/listings/gpu-current/tests/gpu_compute_policy.rs:207-213,232-239`

The displayed output is successfully shortened, but original m3 also asked to move the exact long error fixture/matching outside the displayed anchor. That part remains only partially applied and makes the excerpt longer and more test-like than necessary.

**Fix:** Keep the concise message head/first decline visible, but move the full `expected` payload and exact raw-debug comparisons after `ANCHOR_END` or into a non-displayed helper. This is nonblocking.

## Verified resolutions and regression checks

- **Original M1 resolved:** evidence boxes now give exact workspaces, versions, commands, counts, HIP execution versus CUDA compile-only status, two HIP-only compute listings, and source-derived behavior boundaries.
- **Original M2 resolved:** `Performant` now distinguishes GEMM plain outcomes, handle-mode emulation capability, and cuTENSOR refusal in both languages.
- **Original M3 resolved:** `WorkspacePolicy::None` now means no RSTSR user workspace with required-workspace routes declining; the opening says routes can require scratch space.
- **Original M4 resolved:** one current `MatMulResolution` is distinguished from per-attempt trace/error output and from earlier calls.
- **Original M5 resolved:** both `crates-device/rstsr-cuda/readme.md:31-40` and `crates-device/rstsr-hip/readme.md:74-83` link both book guides. Their pre-deployment forward-reference status is documented in the task notes.
- **Original M6 resolved:** the shared alias recipe is now qualified by behavioral exceptions.
- **Original m1, m2, m4, m5, and the event part of m6 resolved.** The pipeline part of m6 is superseded by D-M1 above.
- **Original m3 mostly resolved:** vocabulary/output trimming and the pipeline `<details>` disclosure are present; D-m1 records the remaining error-fixture placement.
- EN/ZH explicit heading IDs, link targets, listing sequences, and metadata still match exactly: 12/12 stream listing references and 11/11 compute references. All listing anchors remain unique and correctly paired.
- `git diff --check 527386d5` passed. The scope is now the documented 15 files, with only two device-readme additions beyond the original package.

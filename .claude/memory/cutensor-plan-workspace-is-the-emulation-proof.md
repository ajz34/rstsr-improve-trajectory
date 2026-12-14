---
name: cutensor-plan-workspace-is-the-emulation-proof
description: Measured/learned 2026-12-14 (cuTENSOR 2.8.1, CUDA 13.4, sm_120) — cuTENSOR 8XINT8 FP64 emulation SILENTLY runs native 64F when the workspace offered is too small (f64 needs ~308 MiB, c64 ~600 MiB at 2048^2), returns SUCCESS, and the ONLY observable is CUTENSOR_PLAN_REQUIRED_WORKSPACE == 0; so `Emulated` fits only when the plan asks for a positive workspace, checked BEFORE enqueueing, and the workspace slot must grow lazily after planning (the plan depends on the workspace offered)
metadata:
  type: reference
---

Learned while unifying the cuTENSOR compute policy onto `compute_fallback`
(rstsr branch `261214/cuda-linalg-compute-policy`, commits `9da6d58d`,
`26e4014f`).

- **The proof is the plan, not the status.** `cutensorCreatePlan` with the
  `8XINT8` descriptor returns `CUTENSOR_STATUS_SUCCESS` for any workspace
  preference; whether the library will actually emulate is decided by the
  workspace it is *offered* at planning time. A plan whose
  `cutensorPlanGetAttribute(CUTENSOR_PLAN_REQUIRED_WORKSPACE)` is `0` is the
  native-64F fallback (0 bytes needed = no emulation scratch). Check it
  before `cutensorContract`: a declined rule then leaves the output buffer
  untouched and the rule list advances; the earlier subagent version
  enqueued first and read the requirement afterwards, which would have
  overwritten `d` with native results under an `Emulated` rule.
- **Workspace is an input to planning, not just to execution.** The plan is
  created at the cap (`WorkspacePolicy::cap_bytes()`), the requirement is
  read, and only then is the per-stream slot grown to exactly that size
  (`acquire_cutensor_workspace(required, ceiling, grow_with_headroom)`).
  Planning at a 0-byte cap makes every `Emulated` plan fall back, which is
  why `WorkspacePolicy::None` refuses `Emulated` in the gate before any plan
  is made. `WorkspaceOom::Shrink` replans at smaller budgets through the
  plan cache (keyed at the cap) and must ALSO treat a zero-requirement
  replan as a native fallback, not as a happy zero-workspace plan.
- **Sizes on this card (2048^2 f64 / c64):** 308 MiB / 600 MiB for the
  emulation — far above the old fixed 32 MiB default, which is exactly why
  the old `cutensor_compute_64f = INT8x8` flag never emulated anything.
- **Gate facts kept as rules:** `9X16BF`/`4X16F` silently run TF32 on
  Blackwell (CC 12.0) → never mapped; `16F`/`16BF` have no complex row →
  `Reduced(Fp16 | Bf16)` is an `f32`-output policy; `8XINT8` is
  vendor-documented Hopper+ (CC 9.0) with no runtime query → a CC check is
  the only admissible proof, and cuTENSOR has no `PERFORMANT` constant →
  `Performant` never fits on cuTENSOR.
- **Doctest/link trap:** a `doc.md` included with `#![doc = include_str!]`
  resolves `[\`Type\`]` links only through a footer of reference
  definitions (`[\`Type\`]: crate::path::Type`); `matmul/doc.md` has one,
  `linalg/doc.md` did not — copy the pattern rather than hoping the type is
  in scope.

---
name: pinned-gate-arm-must-not-fall-back
description: Owner decision (2026-12-15) — RSTSR_CUDA_GATE pins an arm; a pinned generic arm the loaded library cannot serve must fail by name, never silently degrade to the legacy route.
metadata:
  type: feedback
---

Owner decision, 2026-12-15, on the last open item of the 5f code review of branch
`261214/cuda-linalg-compute-policy`: **`RSTSR_CUDA_GATE` pins an arm, and a pin
must not silently fall back.**

- `indefinite_available`, `hermitian_solve_available` and `sygvd_available` now
  all answer the pin before probing — `Legacy → false`, `Generic → true`,
  `Auto → probe` (`cusolver_wrap/x_symbol.rs`, `37f99448`). Under `Generic` a
  missing entry surfaces the resolve error ("this cuSOLVER library does not
  export `cusolverDnXsytrf` (CUDA 13.4 or newer is required)") instead of quietly
  running the legacy typed route.
- Why: a test that pins `generic` to exercise that arm (`sysv.rs`, `sygvd.rs`)
  could otherwise measure the legacy arm — coverage it appears to have but does
  not; and for a caller, a pin that falls back is not a pin.
- The step-3b lead decision (`sygvd_available` honouring `Generic`) was the right
  one; the siblings were the ones out of line. `a_pinned_arm_answers_without_probing`
  pins both arms on all three predicates.

Behaviour change to remember: `RSTSR_CUDA_GATE=generic` on a toolkit without the
generic entry (e.g. `dynamic-linking` with a pre-13.4 pin) now errors instead of
falling back.

---
name: cuda-feature-tracker-owner-scope
description: Maintainer scope limits for the living CUDA feature tracker
metadata:
  type: feedback
---

On 2026-12-16 the maintainer directed that tracker F40-F44 and F46 are probably
permanent deferrals: do not actively implement Schur, its dependent matrix
functions, or optional sci. S7 is documentation-only; never auto-split
`NoOptimize` einsum, because automatic splitting belongs to optimized einsum.
The living record is `2026-12-15-cuda-feature-tracker/TRACKER.md`.

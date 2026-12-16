---
name: Owner prefers coherent feature batches
description: Group related CUDA/BLAS gaps into substantial shared-design batches; reuse answer/review context without weakening gates.
metadata: type: feedback
---

2026-12-17 owner direction: after small operator/workflow PRs, do a bunch of similar work rather than a tiny task. Select a larger coherent family with shared representation, semantics and tests; split only for real independence or merge risk. First application delivered F13-F16 plus C3 as one indexing PR #216, excluding the separate Vec<usize> and sort-dependent work. The owner also approved continuing a bounded grill-answer worker into implementation after main adoption and using one proposal reviewer with separate Standards and Spec sections; re-review/triage/delta remain independent. These workflow mechanics are canonical in rstsr-agents, not a substitute for hardware or CI gates.

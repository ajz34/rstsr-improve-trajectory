---
name: cuda-compute-policy-rule-based
description: OWNER REQUIREMENT (2026-12-14) — CUDA compute policy must be rule-based, not fitted to the probed GeForce; probe timings are evidence a rule is needed, never thresholds/allowlists/CC lists; HIP backend planned; vocabulary stays vendor-neutral; status-success is not engagement (three proof classes)
metadata:
  type: feedback
---

Owner direction given while grilling `2026-12-14-cuda-linalg-compute-policy/`
(round 2, revision 2):

> "the performance probe will not be valid to scientific computation cards
> like H100; also, we are going to let hip framework into (you are now not
> going to consider that, but it is a factor that I hope you not overfit the
> compute-policy to this current device). I may hope a rule-based (consider a
> bit on performance, but mostly derived by rule) is better."

What this means in practice (rules R-a..R-e of `GRILL-R2-QUESTIONS.md` rev 2):

- **Vocabulary is vendor-neutral**: `ComputePolicy`, `OutputType`,
  `compute_fallback`, strict exhaustion and the cuSOLVER `XWorkspace`
  independence live above any vendor symbol, version or architecture
  (`compute_mode.rs` names none). A future HIP backend answers the same
  "what can serve this policy" seam with its own probes (today hipBLASLt /
  hipSOLVER export none of the cuBLAS/cuSOLVER emulation controls).
- **No per-card tables in code**: no shape thresholds, per-routine allowlists
  or `compute capability == (x, y)` lists derived from measurements. A CC
  check appears only as the vendor-documented architecture requirement of a
  feature, and only while the vendor offers no runtime query.
- **Fit is a positive vendor fact, and status success is not engagement**:
  cuSOLVER `SetMathMode(FP32_EMULATED_BF16X9)` returns SUCCESS on sm_120 and
  runs native FP32; cuTENSOR `9X16BF`/`4X16F` return SUCCESS on sm_120 and
  execute TF32; cuTENSOR `8XINT8` silently runs native `64F` when the plan
  workspace is too small. Three proof classes: provably engaging (capability
  bit / readback / nonzero plan workspace) → served; provably native →
  declined; unobservable → "asked", and refused under `verify_compute`.
- **Performance is not a correctness input**: never call a policy
  "recommended" from this card's timings; rstsr only asks the vendor, which
  decides per shape (e.g. `Strsm` ignores TF32 at N=256 and honors it from
  N=1024).
- The RTX 5070 Laptop (sm_120) is a **consumer** card; numbers are
  illustrations for docs, always labelled with the card.

Trap met while writing rev 2: a long `write` of the questions file came out
with duplicated/garbled fragments after the eighth question (it had been
shown corrupted on screen). Restored the committed revision from git and
rewrote the whole file from scratch; **always re-read or grep-count a long
written file (`grep -c '^❓'` vs `grep -c '^➡️'`) before presenting it.**

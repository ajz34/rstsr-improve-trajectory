---
name: performant-fallback-belongs-to-the-caller
description: Owner decision (2026-12-15) on CUDA compute policy — when a policy does not fit a family, the fallback belongs in the caller's rule vector; never an implicit native answer.
metadata:
  type: feedback
---

Owner decision, 2026-12-15, on the D1 question of the 5f code review of branch
`261214/cuda-linalg-compute-policy`: `Performant` keeps **two strengths** under
one name, and that is intended.

- The GEMM routes fit `Performant` on every output type (they ask the vendor's
  `PERFORMANT` strategy and accept a native answer, `cublas_lt::controls` falls
  back to `plain()`).
- BLAS-3 (`trsm`) and the cuSOLVER drivers set an *emulated* math mode with that
  strategy, so the rule fits only where the emulation does (BF16x9: CC 10.0/10.3;
  fixed-point: CC 8.0+ with cuSOLVER 12.2+). On a CC 12.0 card an `f64`
  factorization fits and an `f32` one does not.

So `compute_fallback = [Performant]` runs a matmul and raises `UnImplemented` for
an `f32` `cholesky` — **by design**. The remedy is the caller's: name the
fallback in the rule vector (`[Performant, Effective]`, or `[Performant,
Pedantic]` for a pinned default math mode), exactly the rescued spelling cuTENSOR
already needed for its unconditional `Performant` refusal. Nothing is appended to
a non-empty list; an exhausted list raises naming every attempt.

Rejected alternative (recorded in ADR-0017 "Considered"): fitting `Performant` on
the handle-mode families by answering with native arithmetic — that is the silent
downgrade the vocabulary exists to prevent.

Precision worth keeping when writing about this: the refusal is a **capability**
fact ("does not fit on this device"), not "cuSOLVER has no `Performant`" — the
strategy constant exists there. And on cuSOLVER `Pedantic` needs
`cusolverDnSetMathMode` (declines without it), so `Effective` is the fallback that
always serves; BLAS-3 `Pedantic` now takes `CUBLAS_PEDANTIC_MATH` and declines
without `cublasSetMathMode` (see `pedantic-must-be-the-exact-policy.md`).

Docs: `crates-device/rstsr-cuda/src/linalg/doc.md` sections "The rule vector names
the fallback" and "Common issues" (the doubt and its resolution, `b05c7068`).

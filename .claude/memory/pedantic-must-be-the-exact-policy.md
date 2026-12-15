---
name: pedantic-must-be-the-exact-policy
description: Owner decision (2026-12-15) — ComputePolicy::Pedantic must set the vendor's pedantic mode where the family names one and decline when it cannot be set; never a silent default.
metadata:
  type: feedback
---

Owner decision, 2026-12-15, on D2 of the 5f code review of branch
`261214/cuda-linalg-compute-policy`: **`Pedantic` must be the exact policy.**

- Where a family names a pedantic mode, `Pedantic` sets it: the GEMM routes take
  the `*_PEDANTIC` compute types (cuBLASLt and `cublasGemmEx`) or
  `CUBLAS_PEDANTIC_MATH` on the handle (the classic typed `?gemm`); BLAS-3
  (`trsm`) takes `CUBLAS_PEDANTIC_MATH`, which `cublas_api.h` documents as "same
  as using matching `_PEDANTIC` compute type when using `cublas<T>routine` calls".
- Where it cannot be set, the rule **declines** — no silent default controls:
  `math_only` refuses when the loaded libcublas has no `cublasSetMathMode`, and
  the cuSOLVER gate refuses without `cusolverDnSetMathMode`. The classic GEMM
  route already behaved this way, so BLAS-3 now matches it.
- cuSOLVER names no pedantic mode at all (`cusolverMathMode_t` has only
  DEFAULT / BF16x9 / fixed-point / both), so its `Pedantic` pins
  `CUSOLVER_DEFAULT_MATH`; cuTENSOR has no pedantic descriptor, so its
  `Pedantic` is the strict `32F`/`64F` descriptor, identical to `Effective`.

Why it was open: the branch left BLAS-3 `Pedantic` a no-op on the recorded
reason "the vendor names nothing stricter", which was false for typed calls; the
public `ComputePolicy::Pedantic` rustdoc already promised `CUBLAS_PEDANTIC_MATH`
on every family.

Cost, as a labelled illustration and not a rule (measured sm_120, CUDA 13.4):
`CUBLAS_PEDANTIC_MATH` is inert for `Strsm`/`Dtrsm` and slower for `Ctrsm`;
engagement stays per routine and per toolkit (ADR-0017 §9).

Implemented in `aaabb7df` (`cublas_wrap/gate.rs` `blas3_controls` +
`math_only`, the gate's unit test, `linalg/doc.md`, `cublas_wrap/doc.md`, the
`ComputePolicy::Pedantic` rustdoc, ADR-0017 §2).

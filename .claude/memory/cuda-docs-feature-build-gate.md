---
name: cuda-docs-feature-build-gate
description: rstsr-cuda `--features docs` builds cudarc at the 12.6 pin; bindings that exist from 12.9/13.0 on must be cfg-gated (`cublas_math_mode`, `cublas_fixedpoint_math`) or the docs.rs build fails
metadata:
  type: project
---

`cargo check -p rstsr-cuda --features docs` emulates docs.rs: no toolkit,
`cudarc/cuda-12060`. Everything the build.rs derives from
`CUDARC_CUDA_VERSION`/nvcc is absent there: `cublasSetMathMode` and the
cuSOLVER math-mode API (`cusolverMathMode_t`, `cusolverDn{Set,Get}MathMode`)
are bound from 12.9 on, the FP64 fixed-point constant from 13.0.

It bit on 2026-12-05: phase 3b's `cusolver_wrap/math.rs` referenced
`cusolverMathMode_t` unguarded; committed as `ee0fdb4`, the docs build was
broken until `patches/0009` gated the two functions by `cublas_math_mode`
(no-op setters / `MathMode::Default` getters below 12.9).

Rule: after touching `cublas_wrap`/`cusolver_wrap`, run
`cargo check -p rstsr-cuda --features docs` next to the hardware build.

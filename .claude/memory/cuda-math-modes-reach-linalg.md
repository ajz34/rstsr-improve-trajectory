---
name: cuda-math-modes-reach-linalg
description: Measured 2026-12-03 on the RTX 5070 Laptop (CUDA 13.2) — cuBLAS trsm inherits the shared handle's TF32 math mode (11-25% faster, residual 1e-7 -> 1e-4), cuSOLVER 13.x has no TF32 knob and f32 potrf is plain FP32 under CUSOLVER_DEFAULT_MATH, and the legacy cusolverDnDpotrf entry ignores the f64 emulation modes; SUPERSEDED 2026-12-14 — X API emulation engagement IS measured (per-routine, see cuda-cusolver-trsm-emulation-engagement) and the trsm pedantic pin / cuSOLVER-default policy is replaced by the shared compute_fallback wiring
metadata:
  type: reference
---

Full write-up with tables and scripts: `2026-12-03-cuda-linalg/COMPUTE-MODES.md`.

- **API surface (CUDA 13.2 headers; cudarc 0.19.10 binds both):** cuBLAS
  `cublasMath_t` = `DEFAULT_MATH=0, TENSOR_OP_MATH=1, PEDANTIC_MATH=2,
  TF32_TENSOR_OP_MATH=3, FP32_EMULATED_BF16X9_MATH=4,
  FP64_EMULATED_FIXEDPOINT_MATH=8, DISALLOW_REDUCED_PRECISION_REDUCTION=16`
  (handle state, shared with the matmul driver's `with_math_mode`, which
  restores the previous mode before unlocking). cuSOLVER
  `cusolverMathMode_t` = `CUSOLVER_DEFAULT_MATH=1,
  FP32_EMULATED_BF16X9_MATH=2, FP64_EMULATED_FIXEDPOINT_MATH=4,
  FP32_FP64_EMULATED_MATH=6` — **no TF32 member**; `*_bufferSize` depends
  on the math mode (size cache must be keyed by mode). The two libraries'
  handles are independent (cuSOLVER docs: cuBLAS env vars do not affect
  cuSOLVER's internal cuBLAS handles).
- **cuBLAS `Strsm` (N=4096, 32 RHS / 4096 RHS):** `DEFAULT_MATH` 0.937 /
  10.87 ms, residual 1.1e-7 / 1.6e-7; `TF32_TENSOR_OP_MATH` 0.837 / 8.19
  ms (−11 % / −25 %), residual 9.9e-5. PyTorch's `allow_tf32` sets the
  cuBLAS handle math mode (`CublasHandlePool.cpp:649-654`) — so PyTorch's
  `solve_triangular` silently loses precision under `allow_tf32`.
- **cuSOLVER f32 `potrf` under the default mode:** 4.46 ms (≈5 TFLOP/s),
  residual 1.8e-7, factor deviation from f64 1.4e-7 → plain FP32, no TF32.
  f64 `potrf` 70.8 ms (≈0.3 TFLOP/s, the GeForce FP64 rate).
- **cuSOLVER f64 emulation via the legacy `cusolverDnDpotrf`** (ctypes on
  CuPy's handle, `SetMathMode` 4 / 2): bit-identical result to the default,
  time within noise → the legacy entry does not engage emulation; whether
  `cusolverDnXpotrf` does on sm_120 is unmeasured (probe P8).
- **Policy adopted (grill round 2 Q6):** `trsm` pins `CUBLAS_PEDANTIC_MATH`
  inside the handle lock; cuSOLVER handle at `CUSOLVER_DEFAULT_MATH`;
  emulation/TF32 opt-ins are wave-2 items behind P8.
- **SUPERSEDED 2026-12-14** (`2026-12-14-cuda-linalg-compute-policy/`): the
  pedantic pin was dropped as inert (P15), `trsm` and the cuSOLVER drivers
  are being wired to the shared `compute_fallback` instead; X API emulation
  engagement is per-routine (see
  `cuda-cusolver-trsm-emulation-engagement`); `Xpotrf(Lower)` staying native
  explains the earlier "legacy Dpotrf ignores emulation" only in part — on
  CUDA 13.4 `Xpotrf` engages on `UPPER` but not `LOWER`.
- **How to measure without bindings:** cuBLAS — PyTorch with
  `torch.backends.cuda.matmul.allow_tf32`; cuSOLVER — `ctypes.CDLL('libcusolver.so').cusolverDnSetMathMode(cupy.cuda.device.get_cusolver_handle(), mode)`
  (CuPy exposes no binding).

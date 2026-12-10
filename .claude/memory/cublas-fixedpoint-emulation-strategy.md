---
name: cublas-fixedpoint-emulation-strategy
description: Measured 2026-12-10 (RTX 5070 sm_120, CUDA 13.4, libcublas 13.x): a fresh cuBLAS handle reports emulation strategy DEFAULT(0); the classic fixed-point math mode and the cublasGemmEx emulated-fixedpoint compute type both already emulate under DEFAULT/PERFORMANT on this GPU (4.5e-12 max rel err, ~3 TF/s at 2048^3 vs native ~0.34 TF/s), while EAGER changes the arithmetic to 1.5e-11 at no measurable speed cost — so pinning EAGER to honour the "no native fallback" promise is cheap but is a spec ruling, and R2-19's guard needs a two-sided accuracy band, not a 1e-9 tolerance
metadata:
  type: reference
---

- **Context:** rstsr-cuda's F-1 feature (`ComputeType64F::EmulatedFixedPoint`,
  `matmul/mode.rs`) promises fixed-point emulation and "no reference fallback:
  native FP64 is a different arithmetic". `with_math_mode` sets the classic
  handle's `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH`; the `cublasGemmEx` driver
  passes `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT`; neither sets
  `cublasSetEmulationStrategy`, and the handle default is
  `CUBLAS_EMULATION_STRATEGY_DEFAULT` (0). Round-2 finding `R2-04` asked whether
  the library may therefore run native FP64.
- **Probe** (`2026-12-09-cuda-linalg-rest/review/probe-entry/probe_emu_strategy.cu`):
  512x512 host-FP64 reference, max relative error; 2048^3 for speed.
  - DEFAULT: classic 4.53e-12 / 3.41 TF/s; Ex 4.53e-12 / 3.10 TF/s.
  - PERFORMANT: classic 4.53e-12; Ex 4.53e-12.
  - EAGER: classic 1.50e-11 / 3.30 TF/s; Ex 1.50e-11 / 3.10 TF/s.
  - Native FP64 GEMM on this GPU is ~0.34 TF/s (round-2 review), so **all three
    strategies emulate here**; EAGER is the always-emulate path (different
    splitting/accuracy, 1.5e-11) and costs nothing measurable.
- **Consequences:** (1) the silent-native failure mode is not reproducible on
  this GPU, so a fix is a contract decision, not a proven bug fix; (2) pinning
  EAGER around the emulated call (save/set/restore next to the math mode, gated
  like `cublas_fixedpoint_math`) makes the promise enforceable and costs no
  measured performance; (3) any regression guard must use a **two-sided** error
  band (native ~1e-15, emulated >=1e-12 on a fixed shape), because the current
  "compare to CPU at 1e-9" passes for a native fallback too.
- **cudarc bindings:** `cublasGet/SetEmulationStrategy` and
  `cublasEmulationStrategy_t` exist from the `cuda-12090` feature onward
  (cudarc 0.19.10), so a `cublas_fixedpoint_math` (>=13.0) gate covers them.

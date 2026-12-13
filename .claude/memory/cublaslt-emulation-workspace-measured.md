---
name: cublaslt-emulation-workspace-measured
description: Measured 2026-12-13 (RTX 5070 Laptop sm_120, CUDA 13.4, libcublas/cuBLASLt 13.8) — cuBLASLt FP64 fixed-point emulation needs 75-1232 MiB of workspace depending on shape and budget, silently runs native FP64 when the budget is too small, leaves the mantissa-count pointer untouched instead of writing -1, and complex FP64 emulation is reachable on both cublasGemmEx and cuBLASLt
metadata:
  type: reference
---

Probe: `2026-12-11-gemm-computetype-route/probe/` (`probe.cu`, `RESULTS.md`, `results.txt`; ~1.3 s run).

- **Header names** (`/usr/local/cuda/include`): `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` = 79
  (compute type) and `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH` = 8 (`cublasMath_t` flag) — there is
  **no** `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT_MATH`. Lt attributes:
  `CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR` = 38, `CUBLASLT_EMULATION_DESC_STRATEGY` = 0,
  `..._SPECIAL_VALUES_SUPPORT` = 1, `..._FIXEDPOINT_MANTISSA_CONTROL` = 2,
  `..._FIXEDPOINT_MAX_MANTISSA_BIT_COUNT` = 3, `..._FIXEDPOINT_MANTISSA_BIT_OFFSET` = 4,
  `..._FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER` = 5, capability
  `CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT` = 22. A fresh emulation descriptor reads
  strategy 0, mantissa control 0 (dynamic), max bits 0, special values 0xffff.
- **Workspace requirement is budget-driven, with no constant floor.** Eager descriptor, real
  `CUDA_R_64F`: 512^3 74.76 MiB, 1024^3 91.01 MiB, 2048^3 308.01 MiB (244.01 MiB when the budget is
  only 256 MiB), 4096x2048x1024 376.01 MiB, 2048^3 batch 4 481.06 MiB, complex `CUDA_C_64F` 2048^3
  504.01 MiB; 4096^3 needs 976.02 MiB at a 1 GiB budget and 1232.02 MiB at >= 2 GiB. **No
  emulation-capable algorithm is returned at 32 MiB or 128 MiB for any probed shape.**
- **Silent native fallback.** With the emulated compute type and an insufficient budget the heuristic
  returns native algorithms with the emulation capability bit clear, `cublasLtMatmul` returns
  `CUBLAS_STATUS_SUCCESS`, and the result is bit-identical to native FP64 at native speed. Nothing
  errors — the capability bit on the selected algorithm is the only production-side signal.
- **Descriptor semantics.** The emulated compute type alone already offers an emulation-capable
  algorithm ranked first (5 algos, 1 emu-capable); an **eager** descriptor narrows the list to
  emulation algorithms only (1 algo). A **plain** compute type with an emulation descriptor is
  rejected by the heuristic with `CUBLAS_STATUS_INVALID_VALUE` (7).
- **Mantissa readback.** `CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER` takes an
  8-byte **device** pointer; `cublasSetFixedPointEmulationMantissaBitCountPointer` works on the
  handle route too. Values when emulation ran are positive counts (61/62 dynamic; 55 / 40 / 8 / 31
  with fixed control or an offset). The documented `-1` was **never** produced: when no emulation
  algorithm runs the pointer is left **untouched**, so a caller must pre-initialize a sentinel and
  treat "unchanged" as "not emulated". The **dynamic** mantissa control silently ignores a max-bit
  cap (8 or 20 bits still wrote 61 and ran at native speed with 87 % bit-identical output).
- **Complex FP64 emulation is reachable on both routes.** `cublasGemmEx` with `CUDA_C_64F` + compute
  type 79 succeeds and engages (62 bits, rel 4.3e-16 vs native `cublasZgemm`, 512^3); cuBLASLt
  returns an emulation-capable algorithm for `CUDA_C_64F` (504 MiB at 2048^3, 15.5 ms vs 161.4 ms
  native complex). There is no complex-specific emulated compute type — complex reuses 79 with
  `CUDA_C_64F` scale type.
- **FP32 emulation is not exercisable here.** `CUDA_C_32F` + `CUBLAS_COMPUTE_32F_EMULATED_16BFX9`
  returns 3 algorithms, **none** emulation-capable, while `cublasGemmEx` accepts compute type 78
  without error — acceptance is not engagement.
- **Sizing estimate caveat.** NVIDIA's sample helper (`cuBLAS/utils/cublas_utils.h`,
  `getFixedPointWorkspaceSizeInBytes`) overestimates at small shapes and **underestimates at 4096^3**
  (408 MiB estimated vs 976-1232 MiB measured on the Lt route), so it must not size the classic
  route at large shapes.

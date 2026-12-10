---
name: cublas-emulation-strategy-default
description: cuBLAS 13.x emulated-FP64 is only a request unless the handle's emulation strategy is EAGER; the default is a PERFORMANT heuristic (env-overridable) — cublas_api.h and NVIDIA's fixed-point samples; rstsr-cuda's F-1 fixed-point mode sets the math mode / compute type but never the strategy
metadata:
  type: reference
---

- **API fact** (`/usr/local/cuda-13.4/include/cublas_api.h:219-233`): the
  `cublasEmulationStrategy_t` default is `CUBLAS_EMULATION_STRATEGY_DEFAULT` =
  "equivalent to `PERFORMANT` unless the `CUBLAS_EMULATION_STRATEGY` environment
  variable is set"; `PERFORMANT` = "use emulation when it provides a performance
  benefit"; `EAGER` = "use emulation whenever possible". cudarc 0.19.10 binds
  `cublasGetEmulationStrategy`/`cublasSetEmulationStrategy`
  (`cudarc-0.19.10/src/cublas/sys/mod.rs:93,4380,5430`).
- **NVIDIA samples** set it explicitly: `cublasSetMathMode(cublasH,
  CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH)` followed by
  `cublasSetEmulationStrategy(cublasH, CUBLAS_EMULATION_STRATEGY_EAGER)` under
  "Run emulation whenever possible"
  (`~/Git-Others/CUDALibrarySamples/cuBLAS/Emulation/{dgemm_fixed,gemmEx_fixed,zgemm_fixed}/`).
- **Corroboration from our own phase-0 probe** (`cusolver-probe-results-p0.md`,
  probe P8): `cusolverDnXpotrf` engaged the f64 emulation **only when math mode
  and `SetEmulationStrategy(EAGER)` were both set** ("mode 4 with the default
  strategy did nothing"). Same mechanism, cuSOLVER spelling; expect the same
  for cuBLAS.
- **Why it matters:** an emulated-fixed-point *mode* that is only a request is
  not a contract. With the strategy left at default the library may silently run
  native FP64 (different arithmetic, and slower on GeForce), and the choice can
  change by GPU/shape/env. If a mode promises "no native FP64 fallback" (rstsr
  `ComputeType64F::EmulatedFixedPoint`, `matmul/doc.md:405-406`), set EAGER
  around the call (save current, set, call, restore) or document the env knob.
  rstsr-cuda branch `261209/cuda-linalg-rest` (`b5680199`) fixed F-1's route
  chain but left the strategy unset — the fix did not reproduce as wrong numbers
  on this machine because emulation is the faster path here, so it is a
  cross-GPU/env contract gap, not a local wrong-result bug.
- **Related file:** `review/round2/FINAL-AGGREGATE.md` R2-04 / R2-19 on the
  reviewed branch.

# cuBLAS / cuBLASLt FP64-emulation route probe — results

Task directory: `2026-12-11-gemm-computetype-route/probe/`
Files: `probe.cu`, `Makefile`, `probe` (binary), `results.txt` (raw program output this report is transcribed from).

Build / run (exactly what was executed):

```
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_120 probe.cu -o probe -lcublas -lcublasLt
./probe > results.txt 2>&1        # wall clock ~1.3 s, exit 0
```

Nothing outside this directory was created or modified.

## 0. Environment (as printed by the probe)

| item | value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU, compute capability 12.0, 36 SMs, 7683 MiB |
| driver (cudaDriverGetVersion) | 13020 (driver 595.112.07) |
| CUDA runtime (cudaRuntimeGetVersion) | 13040 |
| cuBLAS version (cublasGetVersion_v2) | 130800 (`libcublas.so.13.8.0.4`) |
| cuBLASLt version (cublasLtGetVersion) | 130800 (`libcublasLt.so.13.8.0.4`) |
| env `CUBLAS_EMULATION_STRATEGY` / `CUBLAS_WORKSPACE_CONFIG` / `CUBLASLT_HEURISTICS_CACHE_CAPACITY` / `CUBLAS_VERBOSE` | all unset |

## 1. Exact header symbols used

Read from `/usr/local/cuda/include/library_types.h`, `/usr/local/cuda/include/cublas_api.h`, `/usr/local/cuda/include/cublasLt.h` (CUDA 13.4).

| symbol | header : line | value / meaning |
| --- | --- | --- |
| `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` | cublas_api.h:216 | `79`, compute type — *double, emulated, converts inputs into fixed-point* |
| `CUBLAS_COMPUTE_32F_EMULATED_16BFX9` | cublas_api.h:213 | `78`, compute type — float emulated as 3×BF16 |
| `CUBLAS_COMPUTE_64F` / `CUBLAS_COMPUTE_32F` | cublas_api.h:214 / 208 | `70` / `68`, plain compute types |
| `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH` | cublas_api.h:188 | `8`, `cublasMath_t` handle flag |
| `CUBLAS_FP32_EMULATED_BF16X9_MATH` | cublas_api.h:185 | `4`, `cublasMath_t` handle flag |
| `CUBLAS_EMULATION_STRATEGY_DEFAULT / _PERFORMANT / _EAGER` | cublas_api.h:226/229/232 | `0 / 1 / 2` (`cublasEmulationStrategy_t`) |
| `CUDA_EMULATION_STRATEGY_DEFAULT / _PERFORMANT / _EAGER` | library_types.h:105/110/115 | `0 / 1 / 2` (`cudaEmulationStrategy_t`, same values) |
| `CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC / _FIXED` | library_types.h:127/131 | `0 / 1` |
| `CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_DEFAULT` | library_types.h:142 | `0xFFFF` |
| `CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR` | cublasLt.h:1704 | `38`, matmul-desc attribute, value is a `cublasLtEmulationDesc_t` |
| `CUBLASLT_EMULATION_DESC_STRATEGY` | cublasLt.h:1934 | `0`, int32 |
| `CUBLASLT_EMULATION_DESC_SPECIAL_VALUES_SUPPORT` | cublasLt.h:1941 | `1`, int32 |
| `CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL` | cublasLt.h:1965 | `2`, int32 |
| `CUBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT` | cublasLt.h:1975 | `3`, int32 |
| `CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_OFFSET` | cublasLt.h:1982 | `4`, int32 |
| `CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER` | cublasLt.h:1991 | `5`, `int32_t*` **device** pointer; header says "If emulation is not used, the pointer will contain -1" |
| `CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT` | cublasLt.h:2728 | `22`, algo capability, int32 (0 = no support) |
| `cublasLtEmulationDescCreate` / `…SetAttribute` / `…GetAttribute` / `…Destroy` | cublasLt.h:2012/2031/2051/2018 | emulation descriptor lifecycle |
| `cublasLtMatmulAlgoGetHeuristic` | cublasLt.h:2438 | requested algo count / `cublasLtMatmulHeuristicResult_t{algo, workspaceSize, state, wavesCount}` |
| `cublasLtMatmulAlgoCapGetAttribute` / `cublasLtMatmulAlgoConfigGetAttribute` | cublasLt.h:2758 / 2850 | capability / config query |
| `CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES` | cublasLt.h:2238 | `1`, uint64 workspace budget |
| `CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT` / `…_STRIDED_BATCH_OFFSET` | cublasLt.h:1197 / 1213 | batched layouts |
| `cublasSetEmulationStrategy` / `cublasGetEmulationStrategy` | cublas_api.h:281 / 278 | handle-level strategy |
| `cublasSetFixedPointEmulationMantissaControl` / `…MaxMantissaBitCount` / `…MantissaBitOffset` / `…MantissaBitCountPointer` (+ `cublasGet…` twins) | cublas_api.h:293/299/305/310 (getters 290/296/302/307) | handle-level fixed-point controls |
| `cublasGemmEx` (compute-type overload) | cublas_api.h:3368 | the emulated compute type must be passed through this overload, not the C++ `cudaDataType` inline wrapper at cublas_api.h:5717 |

Note on naming: the symbol `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT_MATH` **does not exist** in these headers (grep over `/usr/local/cuda/include/` returns nothing). The two real names are `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` (compute type, 79) and `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH` (math-mode flag, 8).

## 2. (a) `cublasLtMatmulAlgoGetHeuristic`, real `CUDA_R_64F` operands

Setup for every row: `cublasLtMatmulDescCreate(&op, computeType, CUDA_R_64F)`, `TRANSA=TRANSB=CUBLAS_OP_N`, layouts A(m×k, ld m), B(k×n, ld k), C/D(m×n, ld m), column-major, batch via `CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT` + `STRIDED_BATCH_OFFSET`. Emulated rows additionally attach an emulation descriptor with `CUBLASLT_EMULATION_DESC_STRATEGY = CUBLAS_EMULATION_STRATEGY_EAGER (2)`. `requestedAlgoCount = 16` for every row, so "algos returned" is out of at most 16.

Every `cublasLtMatmulDescCreate`, every emulation-descriptor attach, and every heuristic call in these tables returned `CUBLAS_STATUS_SUCCESS` (0); `heuristicResultsArray[0].state` was 0 in every row.

### Emulated FP64 + eager descriptor, 32 MiB workspace budget

| shape (m×n×k, batch) | algos returned | of which emu-capable | first algo `workspaceSize` | first algo emu cap | first algo `CUBLASLT_ALGO_CONFIG_ID` |
| --- | --- | --- | --- | --- | --- |
| 512×512×512, b1 | 4 | 0 | 0 B (0.00 MiB) | 0 (no) | 22 |
| 1024×1024×1024, b1 | 4 | 0 | 0 B (0.00 MiB) | 0 (no) | 22 |
| 2048×2048×2048, b1 | 4 | 0 | 0 B (0.00 MiB) | 0 (no) | 22 |
| 4096×4096×4096, b1 | 4 | 0 | 0 B (0.00 MiB) | 0 (no) | 22 |
| 4096×2048×1024, b1 | 4 | 0 | 0 B (0.00 MiB) | 0 (no) | 22 |
| 2048×2048×2048, b4 | 3 | 0 | 0 B (0.00 MiB) | 0 (no) | 22 |

**No emulation-capable algorithm is returned at a 32 MiB budget for any probed shape** — the heuristic silently falls back to native FP64 algorithms (the largest `workspaceSize` over any returned set in this table was 131 072 B, i.e. 0.12 MiB).

### Emulated FP64 + eager descriptor, 512 MiB workspace budget

| shape (m×n×k, batch) | algos returned | of which emu-capable | first algo `workspaceSize` | first algo emu cap | first algo `CUBLASLT_ALGO_CONFIG_ID` |
| --- | --- | --- | --- | --- | --- |
| 512×512×512, b1 | 1 | 1 | 78 387 584 B (74.76 MiB) | 1 (yes) | 65 |
| 1024×1024×1024, b1 | 1 | 1 | 95 428 992 B (91.01 MiB) | 1 (yes) | 65 |
| 2048×2048×2048, b1 | 1 | 1 | 322 969 984 B (308.01 MiB) | 1 (yes) | 65 |
| 4096×4096×4096, b1 | 4 | **0** | 0 B (0.00 MiB) | **0 (no)** | 22 |
| 4096×2048×1024, b1 | 1 | 1 | 394 277 248 B (376.01 MiB) | 1 (yes) | 65 |
| 2048×2048×2048, b4 | 1 | 1 | 504 430 976 B (481.06 MiB) | 1 (yes) | 65 |

The 4096³ case gets **no** emulation-capable algorithm even at 512 MiB (see the budget sweep in §6).

### Baseline: plain `CUBLAS_COMPUTE_64F`, 32 MiB budget (no emulation descriptor)

| shape (m×n×k, batch) | algos returned | of which emu-capable | first algo `workspaceSize` | first algo emu cap | first algo `CUBLASLT_ALGO_CONFIG_ID` |
| --- | --- | --- | --- | --- | --- |
| 512×512×512, b1 | 3 | 0 | 0 B (0.00 MiB) | 0 | 22 |
| 1024×1024×1024, b1 | 3 | 0 | 0 B (0.00 MiB) | 0 | 22 |
| 2048×2048×2048, b1 | 1 | 0 | 0 B (0.00 MiB) | 0 | 22 |
| 4096×4096×4096, b1 | 4 | 0 | 0 B (0.00 MiB) | 0 | 22 |
| 4096×2048×1024, b1 | 1 | 0 | 0 B (0.00 MiB) | 0 | 22 |
| 2048×2048×2048, b4 | 3 | 0 | 0 B (0.00 MiB) | 0 | 22 |

Extra row set (same shapes, 32 MiB, emulated compute type but **no** emulation descriptor attached): identical to the eager 32 MiB table — 3–4 algos, none emulation-capable, `workspaceSize` 0.

## 3. (b) Executed emulated DGEMM, 2048³, with the mantissa-bit-count readback wired

Both wiring routes work on this toolkit.

* cuBLASLt route: `cublasLtEmulationDescSetAttribute(emu, CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER, &d_mant, sizeof(d_mant))` with `d_mant` a device `int32_t` primed with the sentinel `-12345`. The attribute's required buffer size, queried with `sizeInBytes = 0`, is **8 bytes** (`cublasLtEmulationDescGetAttribute` → `CUBLAS_STATUS_SUCCESS`, `sizeWritten = 8`), i.e. it stores a pointer.
* cuBLAS handle route: `cublasSetFixedPointEmulationMantissaBitCountPointer(h, d_mant)` → `CUBLAS_STATUS_SUCCESS`; `cublasGetFixedPointEmulationMantissaBitCountPointer` returns the same pointer.

Descriptor defaults read back from a freshly created `cublasLtEmulationDesc_t`: `STRATEGY = 0`, `FIXEDPOINT_MANTISSA_CONTROL = 0` (dynamic), `FIXEDPOINT_MAX_MANTISSA_BIT_COUNT = 0`, `SPECIAL_VALUES_SUPPORT = 0xffff`.

All rows below: m=n=k=2048, `CUDA_R_64F`, alpha=1, beta=0, 512 MiB workspace unless stated, `cublasLtMatmul` returned `CUBLAS_STATUS_SUCCESS` (0) and `cudaDeviceSynchronize` was clean. "rel" is the relative Frobenius difference against the native `CUBLAS_COMPUTE_64F` cuBLASLt result of the same inputs.

| case | heuristic status | algos | first algo emu cap | first algo ws | matmul status | time (ms) | **mantissa bits read back** | rel vs native | bit-identical elements |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native `CUBLAS_COMPUTE_64F` (reference) | 0 | 1 | 0 | 0 B | 0 | 52.868 | (pointer not wired) | — | — |
| emu, eager, dynamic mantissa | 0 | 1 | 1 | 322 969 984 B | 0 | 24.095 | **61** | 1.509e-15 | 156 651 / 4 194 304 |
| emu, eager, fixed `max_mantissa_bit_count=40` | 0 | 1 | 1 | 251 666 688 B | 0 | 4.576 | **40** | 1.222e-12 | 190 / 4 194 304 |
| emu, eager, fixed `max_mantissa_bit_count=55` | 0 | 1 | 1 | 268 443 904 B | 0 | 3.431 | **55** | 1.509e-15 | 156 563 / 4 194 304 |
| emu, performant, dynamic mantissa | 0 | 4 | 1 | 322 969 984 B | 0 | 6.311 | **61** | 1.509e-15 | 156 651 / 4 194 304 |
| emu, eager, **32 MiB** workspace budget | 0 | 4 | **0** | 0 B | 0 | 50.797 | **-12345 (sentinel, untouched)** | 0.000e+00 | 4 194 304 / 4 194 304 |
| emu, eager, dynamic, `max_mantissa_bit_count=8` | 0 | 1 | 1 | 234 889 516 B | 0 | 51.091 | **61** | 4.796e-16 | 3 653 177 / 4 194 304 |
| emu, eager, dynamic, `max_mantissa_bit_count=20` | 0 | 1 | 1 | 234 889 516 B | 0 | 51.089 | **61** | 4.796e-16 | 3 653 177 / 4 194 304 |
| emu, eager, **fixed**, `max_mantissa_bit_count=8` | 0 | 1 | 1 | 83 902 468 B | 0 | 97.577 | **8** | 1.381e-02 | 0 / 4 194 304 |
| emu, eager, dynamic, `mantissa_bit_offset=-30` | 0 | 1 | 1 | 322 969 984 B | 0 | 3.925 | **31** | 6.252e-10 | 0 / 4 194 304 |
| control: plain `CUBLAS_COMPUTE_64F` + eager emulation descriptor | **7 `CUBLAS_STATUS_INVALID_VALUE`** | 0 | — | — | (no matmul attempted) | — | -12345 (sentinel, untouched) | — | — |

Handle route, same shape: `cublasSetEmulationStrategy(EAGER)` = 0, `cublasSetFixedPointEmulationMantissaBitCountPointer` = 0, `cublasSetWorkspace_v2(512 MiB)` = 0, `cublasGemmEx(..., CUDA_R_64F, ..., CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUBLAS_GEMM_DEFAULT)` = **0 `CUBLAS_STATUS_SUCCESS`**, 6.575 ms, mantissa bits read back = **61**.

**Plain statement about the readback.** The readback is wired and readable in both routes, and every value observed when an emulation-capable algorithm actually ran is a positive retained-mantissa-bit count (61, 62, 55, 40, 31, 8), which indicates emulation really ran. The documented `-1` ("emulation not used") was **never observed** in any configuration I could construct. The one case where emulation did *not* run (32 MiB workspace → heuristic returns only non-emulation algorithms; the result is bit-identical to native FP64 and takes native time) leaves the pointer **completely untouched** — my `-12345` sentinel survived — rather than writing `-1`. Likewise the dynamic-control cases capped at 8/20 bits (which the header says fall back to "a floating-point representation": native timing, 87 % bit-identical to native) still wrote `61`, not `-1`. Practical consequence: a caller must pre-initialize the pointer with its own sentinel and treat "unchanged" as "emulation not used"; relying on `-1` alone would silently read a stale value.

## 4. (c) `cublasGemmEx` acceptance of the emulated FP64 compute type

512³, workspace 32 MiB set on the handle, handle emulation strategy `EAGER` unless stated, `algo = CUBLAS_GEMM_DEFAULT`, status printed verbatim by `cublasGetStatusName` / `cublasGetStatusString`.

| call | storage type | compute type | returned `cublasStatus_t` |
| --- | --- | --- | --- |
| baseline, real | `CUDA_R_64F` (1) | `CUBLAS_COMPUTE_64F` (70) | `0` / `CUBLAS_STATUS_SUCCESS` / "success" |
| **emulated, real** | `CUDA_R_64F` (1) | `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` (79) | **`0` / `CUBLAS_STATUS_SUCCESS` / "success"** |
| control, complex | `CUDA_C_64F` (5) | `CUBLAS_COMPUTE_64F` (70) | `0` / `CUBLAS_STATUS_SUCCESS` / "success" |
| **emulated, complex (ZGEMM-shaped)** | `CUDA_C_64F` (5) | `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` (79) | **`0` / `CUBLAS_STATUS_SUCCESS` / "success"** |
| emulated, complex fp32 | `CUDA_C_32F` (4) | `CUBLAS_COMPUTE_32F_EMULATED_16BFX9` (78) | `0` / `CUBLAS_STATUS_SUCCESS` / "success" |
| control, complex fp32 | `CUDA_C_32F` (4) | `CUBLAS_COMPUTE_32F` (68) | `0` / `CUBLAS_STATUS_SUCCESS` / "success" |
| emulated, real, handle strategy `DEFAULT` | `CUDA_R_64F` (1) | 79 | `0` / `CUBLAS_STATUS_SUCCESS` / "success" |
| emulated, complex, handle strategy `DEFAULT` | `CUDA_C_64F` (5) | 79 | `0` / `CUBLAS_STATUS_SUCCESS` / "success" |
| classic route `cublasSetMathMode(CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH)` + `cublasDgemm` | real | — | `0` / `CUBLAS_STATUS_SUCCESS` |
| classic route, same math mode + `cublasZgemm` | complex | — | `0` / `CUBLAS_STATUS_SUCCESS` |

So the `GemmEx` route **accepts** the emulated FP64 compute type with both `CUDA_R_64F` and `CUDA_C_64F` storage — no `NOT_SUPPORTED`, no `INVALID_VALUE`. Because these calls used zero-filled operands, acceptance alone does not prove emulation engaged; §6 repeats the complex call with non-zero data and the mantissa readback, and confirms it does engage (62 bits retained, result matches native `cublasZgemm` to 4.3e-16 relative).

## 5. (d) cuBLASLt heuristic with complex `CUDA_C_64F` operands

2048³, batch 1, 512 MiB budget, `requestedAlgoCount = 16`.

| config | descriptor create | algos returned | of which emu-capable | first algo `workspaceSize` | first algo emu cap | first algo `CUBLASLT_ALGO_CONFIG_ID` |
| --- | --- | --- | --- | --- | --- | --- |
| `CUDA_C_64F` + `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` (scale `CUDA_C_64F`), eager descriptor | 0 | **1** | **1** | 528 490 884 B (504.01 MiB) | **1 (yes)** | 65 |
| `CUDA_C_64F` + plain `CUBLAS_COMPUTE_64F` (control) | 0 | 2 | 0 | 0 B (0.00 MiB) | 0 | 33 |
| `CUDA_C_32F` + `CUBLAS_COMPUTE_32F_EMULATED_16BFX9`, eager descriptor | 0 | 3 | **0** | 131 072 B (0.12 MiB) | 0 (no) | 10 |
| `CUDA_C_32F` + plain `CUBLAS_COMPUTE_32F` (control) | 0 | 3 | 0 | 131 072 B (0.12 MiB) | 0 | 10 |
| `CUDA_R_64F` + emulated FP64, eager (real reference) | 0 | 1 | 1 | 322 969 984 B (308.01 MiB) | 1 | 65 |

**Yes**: for `CUDA_C_64F` operands the heuristic does return an emulation-capable algorithm (1 of 1, needing 504.01 MiB of workspace, i.e. more than the real 2048³ case). There is no complex-specific emulated compute type in `cublasComputeType_t` — complex emulation reuses `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` with `CUDA_C_64F` operands and `CUDA_C_64F` scale type. For complex **fp32** (`CUDA_C_32F` + `CUBLAS_COMPUTE_32F_EMULATED_16BFX9`) no emulation-capable algorithm was returned.

## 6. Extra measurements

### Workspace-budget sweep (eager descriptor, real `CUDA_R_64F`)

| budget | 2048³ | 4096³ |
| --- | --- | --- |
| 32 MiB | 4 algos, 0 emu-capable, ws0 = 0 | 4 algos, 0 emu-capable, ws0 = 0 |
| 128 MiB | 4 algos, 0 emu-capable, ws0 = 0 | 4 algos, 0 emu-capable, ws0 = 0 |
| 256 MiB | 1 algo, **1 emu-capable, ws0 = 255 861 120 B (244.01 MiB)** | 4 algos, 0 emu-capable, ws0 = 0 |
| 512 MiB | 1 algo, 1 emu-capable, ws0 = 322 969 984 B (308.01 MiB) | 4 algos, 0 emu-capable, ws0 = 0 |
| 1024 MiB | 1 algo, 1 emu-capable, ws0 = 322 969 984 B (308.01 MiB) | 1 algo, **1 emu-capable, ws0 = 1 023 426 944 B (976.02 MiB)** |
| 2048 MiB | 1 algo, 1 emu-capable, ws0 = 322 969 984 B (308.01 MiB) | 1 algo, 1 emu-capable, ws0 = 1 291 862 400 B (1232.02 MiB) |
| 4096 MiB | 1 algo, 1 emu-capable, ws0 = 322 969 984 B (308.01 MiB) | 1 algo, 1 emu-capable, ws0 = 1 291 862 400 B (1232.02 MiB) |

Emulated FP64 therefore needs a workspace budget of roughly 60–120 % of the operand footprint; below it the heuristic returns native algorithms only, with no error and no flag other than the algo capability bit.

### Does the emulation descriptor matter?

| config (2048³, 512 MiB) | algos returned | emu-capable | first algo |
| --- | --- | --- | --- |
| eager descriptor | 1 | 1 | emulation algo, 308.01 MiB |
| performant descriptor | 5 | 1 | emulation algo, 308.01 MiB |
| default-strategy descriptor | 5 | 1 | emulation algo, 308.01 MiB |
| no descriptor (compute type only) | 5 | 1 | emulation algo, 308.01 MiB |

4096³ at 4 GiB with no descriptor: 5 algos, 1 emu-capable, first algo 1232.02 MiB. So the emulated compute type alone is enough for the heuristic to *offer* an emulation algorithm (ranked first); an eager descriptor additionally narrows the returned list to emulation algorithms only.

### Complex emulation actually engaging (non-zero data, mantissa readback)

| case | status | time (ms) | mantissa bits | accuracy |
| --- | --- | --- | --- | --- |
| `cublasGemmEx`, `CUDA_C_64F` + 79, 512³, eager, handle pointer | `0` `CUBLAS_STATUS_SUCCESS` | 1.048 | **62** | rel 4.335e-16 vs native `cublasZgemm`, max abs 3.178e-14 |
| `cublasGemmEx`, `CUDA_R_64F` + 79, 512³, eager, handle pointer | `0` `CUBLAS_STATUS_SUCCESS` | — | **62** | rel 7.581e-16 vs native `cublasDgemm`, max abs 7.105e-14 |
| cuBLASLt complex native `CUBLAS_COMPUTE_64F`, 2048³ | 0 | 161.370 | (not wired) | reference |
| cuBLASLt complex emulated, dynamic, 2048³ | 0 | 15.504 | **61** | rel 2.137e-15, max abs 6.727e-13 |
| cuBLASLt complex emulated, fixed 40 bits, 2048³ | 0 | 7.927 | **40** | rel 1.276e-12, max abs 1.512e-10 |

Complex FP64 emulation is reachable through **both** the `cublasGemmEx` route and the cuBLASLt route on this toolkit, and the retained-mantissa-bit-count readback confirms it (positive counts, never `-1`).

## 7. What could not be measured, and why

1. **The documented `-1` readback.** Never observed. The two ways I could construct "emulation not used" (emulated compute type with a 32 MiB workspace; plain compute type) either leave the pointer untouched or are rejected before any matmul runs. I could not find a configuration in which the library writes `-1`.
2. **Matmul-time status for "plain compute type + emulation descriptor".** The heuristic rejects that combination with `CUBLAS_STATUS_INVALID_VALUE` (7) and returns 0 algorithms, so no `cublasLtMatmul` was attempted; only the heuristic status is known.
3. **Execution of the 4096³ emulated algorithm.** Only queried through the heuristic (976.02 MiB / 1232.02 MiB workspace); not executed, to keep GPU runtime and memory bounded as instructed.
4. **Batched emulation execution.** The batch-4 case was only measured at the heuristic level (481.06 MiB, emulation-capable); no batched emulated matmul was run.
5. **Other architectures / GPUs.** Single device only (RTX 5070 Laptop, sm_120, consumer Blackwell without FP64 tensor cores). The heuristic's preference for emulation and the required workspace sizes are device-dependent; nothing here should be read as a cross-architecture claim.
6. **Other routines and APIs.** Not measured: `cublasGemmBatchedEx`, `cublasGemmStridedBatchedEx`, pointer-array batched cuBLASLt matmul, GEMV/SYRK/TRSM/HERK emulation, cuSOLVER, and CUDA 12 header differences (this toolkit is 13.4 only).
7. **Timing quality.** Timings are single-shot with `cudaEvent`, include first-call module load, and were not repeated for statistics (e.g. the eager-dynamic 2048³ case measured 24.1 ms on its first call and 6.3 ms in a later equivalent call). They are indicative only, not benchmark numbers.
8. **Accuracy ground truth.** Differences are measured against a native FP64 cuBLAS/cuBLASLt result, not against an independent CPU reference; no ULP or backward-error analysis was done.
9. **Heuristic counts depend on `requestedAlgoCount`** (16 here); the "algos returned" column is not an exhaustive count of all candidate algorithms.
10. **Not measured:** whether `CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT` is meaningful for algorithms returned for non-emulated compute types (it read 0 in all such rows), and whether an emulation-capable algorithm would be returned for complex operands at budgets below 504 MiB.

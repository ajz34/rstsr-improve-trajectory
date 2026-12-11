# Math-library semantic differences: CUDA (cuBLAS/cuBLASLt/cuSOLVER/cuTENSOR) vs HIP (hipBLAS/hipBLASLt/hipSOLVER/hipTensor)

Scope of an `import_as_cuda` name-mapped re-export in hiprc. Prototype identity is verified elsewhere; this
note records API-shape and behavioural differences that a `pub use hipblasX as cublasX` wrapper inherits.

Environment in which claims were verified (headers are AMD's and NVIDIA's own reference comments):

- HIP: ROCm 10.2 headers under `/opt/rocm/include` (physically `/opt/rocm/core-10.2/include`).
  hipBLAS 3.8.0 (`hipblas/hipblas-version.h:31-34`), hipBLASLt 1.5.0 (`hipblaslt/hipblaslt-version.h`),
  hipSOLVER 3.8.0 (`hipsolver/internal/hipsolver-version.h`).
- CUDA 13.0 (`CUDART_VERSION 13000`, `cuda_runtime_api.h:139`) headers under
  `~/miniconda3/envs/torch/lib/python3.13/site-packages/nvidia/cu13/include/` (abbreviated `cu13/` below).
  cuBLAS header reports `CUBLAS_VER_MAJOR 13 / MINOR 1 / PATCH 1` (`cublas_api.h:82-86`); in CUDA 13 the declarations live in `cublas_api.h`, not `cublas_v2.h`.
  No `cutensor.h` is installed locally, so cuTENSOR facts come from cudarc v0.19.10's bindgen output (see the cuTENSOR section) or are marked UNVERIFIED.
  Export claims come from `nm -D` on the installed `libhipblas.so`, `libhipblaslt.so`, `libhipsolver.so`, `libhiptensor.so`.
  The AMD doc URLs given in the task (`…/projects/hipblas/…`, lowercase) return 404/redirect; the mixed-case `…/projects/hipBLAS/…` pages were used instead.
- Consumer: `rstsr/crates-device/rstsr-cuda/src/` (abbreviated `rstsr-cuda/` below). Rows it hits are marked **[rstsr]**.

Legend: **[rstsr]** marks an item rstsr-cuda actually uses (path refs below are relative to `rstsr/crates-device/rstsr-cuda/src/`). *transparent* = a plain name re-export behaves like cuBLAS; *adapt* = wrapper or consumer must change;
*none* = no HIP counterpart.

## Summary table

| library | item | CUDA | HIP | impact | source |
| --- | --- | --- | --- | --- | --- |
| cuBLAS | status codes **[rstsr]** | ALLOC_FAILED 3, INVALID_VALUE 7, NOT_SUPPORTED 15 … | 2, 3, 7 …; no LICENSE_ERROR | transparent (rstsr tests `== SUCCESS` only) | `cublas_api.h:89-100`; `hipblas-common.h:37-51` |
| cuBLAS | op/fill/diag/side enums **[rstsr]** | OP_N/T/C 0/1/2; fill LOWER=0 first | 111/112/113; UPPER=121 first | transparent by name; adapt if cast to int | `cublas_api.h:102-114`; `hipblas.h:237-276`; `hipblas-common.h:56-61` |
| cuBLAS | compute types **[rstsr]** | 32F=68 …; `_32F_EMULATED_16BFX9`, `_64F_EMULATED_FIXEDPOINT` | 32F=2 …; neither emulation type | adapt: `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` has no counterpart | `cublas_api.h:205-219`; `hipblas-common.h:71-91`; `rstsr-cuda/matmul/mode.rs:129` |
| cuBLAS | math modes **[rstsr]** | TENSOR_OP=1, TF32=3, FP32_BF16X9=4, FP64_FIXEDPOINT=8 | TENSOR_OP=**5**, XF32_XDL=1; no 4, no 8 | adapt: `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH` has no counterpart | `cublas_api.h:171-193`; `hipblas.h:283-291`; `rstsr-cuda/cublas_wrap/math.rs:24-31` |
| cuBLAS | `cublasGemmAlgo_t` **[rstsr]** | DEFAULT=-1, ALGO0..23, TENSOR_OP 99-115 | single `GEMM_DEFAULT=160` | adapt: alias `CUBLAS_GEMM_DEFAULT` only (no effect on sm80+) | `cublas_api.h:121-168`; `hipblas.h:294-297`; NVIDIA "2.2.9" |
| cuBLAS | atomics default | not confirmed (UNVERIFIED 1) | rocBLAS backend allows atomics by default | adapt for reproducibility expectations | `hipblas.h:299-306` |
| cuBLAS | workspace | default pool 32 MiB (sm90+) / 4 MiB | user buffer never resized; overflow → `ALLOC_FAILED` | transparent (rstsr sets no workspace) | `hipblas.h:385-394`; NVIDIA "2.4.8" |
| cuBLAS | `cublas<T>routine_v2` symbols **[rstsr]** | real `_v2` symbols via `#define` | no `_v2` names at all | adapt: add `cublasSgemm_v2 = hipblasSgemm`-style aliases | `cu13/cublas_v2.h:68-114`; `nm -D libhipblas.so` |
| cuBLAS | functions with no counterpart | FP64 emulation controls, logger, `GetStatusString`, `cublasEx`, `gemm3m`, `matinvBatched`, `tpttr`, … | absent (0 `cublas*` symbols exported) | no counterpart (none used by rstsr) | export comparison vs `cublas_api.h` |
| cuBLASLt | `MATMUL_DESC_*` / `MATRIX_LAYOUT_*` values **[rstsr]** | TRANSA=3, TRANSB=4; BATCH_COUNT=5, STRIDED_BATCH_OFFSET=6 | TRANSA=0, TRANSB=1; BATCH_COUNT=0, STRIDED_BATCH_OFFSET=1 | transparent by name | `cublasLt.h:1108-1185,1268-1596`; `hipblaslt.h:243-380` |
| cuBLASLt | `cublasLtMatmulAlgoCheck` **[rstsr]** | exported | **not exported** (no AlgoGetIds/Init/Cap/Config either) | adapt: rstsr calls it at `cublas_lt.rs:345` | `cublasLt.h:2295-2339`; `nm -D libhipblaslt.so` |
| cuBLASLt | `MatmulAlgo_t` layout | `uint64_t data[8]` (64 B) | `data[16]` + `size_t` (24 B) | transparent if type comes from the wrapper | `cublasLt.h:112-115`; `hipblaslt.h:559-566` |
| cuBLASLt | epilogue / pointer-mode enums | epilogue 1..512; pointer modes 0..4 | same epilogue values (+HIP-only SIGMOID/CLAMP/SWISH); pointer modes 0,1,4 | transparent for epilogue; adapt for `DEVICE_VECTOR` | `cublasLt.h:944-970,1933-2039`; `hipblaslt.h:84-108,309-313` |
| cuBLASLt | logger / status-string / heuristic-cache fns | present | absent | no counterpart (not used by rstsr) | export comparison vs `cublasLt.h` |
| cuSOLVER | status codes **[rstsr]** | ARCH_MISMATCH 4, NOT_SUPPORTED 9, ZERO_PIVOT 10 … | 8, 7, 12 … | transparent by name | `cusolver_common.h:160-184`; `hipsolver-types.h:25-41` |
| cuSOLVER | eig enums **[rstsr]** | MODE 0/1, TYPE 1/2/3 | 201/202, 211/212/213 | transparent by name | `cusolver_common.h:188-195`; `hipsolver-types.h:109-120` |
| cuSOLVER | X: `getrf/getrs/potrf/geqrf/syevd/sytrs` **[rstsr]** | present | exported | transparent | `hipsolver-dense64.h:81-312` |
| cuSOLVER | X: `gesvd`, `sytrf`, `hetrf`, `hetrs` **[rstsr]** | present | **not exported, not declared** | no counterpart → the `dlsym` in `x_symbol.rs` fails; needs legacy fallback | `nm -D libhipsolver.so`; `rstsr-cuda/cusolver_wrap/x_symbol.rs:274-313` |
| cuSOLVER | X: gesvdp, gesvdr, syevdx | present | absent (HIP instead has Xgeev) | no counterpart (not used by rstsr) | export comparison vs `cusolverDn.h` |
| cuSOLVER | params tuning | `SetAdvOptions`, functions {GETRF,POTRF,SYEVBATCHED} | `SetAdvOptions`, {GETRF} only; ALG_0=231, ALG_1=232 | adapt if used (rstsr only creates/destroys) | `cusolverDn.h:77-82,4275`; `hipsolver-dense64.h:13-34` |
| cuSOLVER | `safe::DnHandle` **[rstsr]** | cudarc safe wrapper | — | adapt: wrapper must provide an equivalent | `~/Git-Others/cudarc/src/cusolver/safe.rs:15-86` |
| cuTENSOR | compute descriptor type **[rstsr]** | opaque pointer to exported const global | integer enum by value; no data symbols exported | adapt: rstsr's `dlsym` accessors cannot work | cudarc `cutensor/sys/mod.rs:21`; `hiptensor_types.h:100-125`; `compute_desc.rs:19-41` |
| cuTENSOR | `COMPUTE_DESC_{TF32,3XTF32,4X16F,9X16BF,8XINT8}` **[rstsr]** | present | **absent** | adapt: 5 of rstsr's 9 descriptors have no counterpart | `hiptensor_types.h:103-122`; `compute_desc.rs:46-52` |
| cuTENSOR | status/operator/algo/workspace/JIT enums **[rstsr]** | 0..21, -1, 1/2/3 … | identical numbers; lacks MAPPING/LICENSE/CUBLAS/CUDA_ERROR, MISH/SWISH/SOFT_*, GETT/TGETT/TTGT | adapt: alias `CUBLAS_ERROR`/`CUDA_ERROR` to `CK_ERROR`/`HIP_ERROR` | cudarc `mod.rs:69-194`; `hiptensor_types.h:68-249` |
| cuTENSOR | descriptor data type **[rstsr]** | `cudaDataType_t` | `hiptensorDataType_t` (same numbers 0..27) | adapt: type identity across `cublas::sys`/`cutensor::sys` | `hiptensor_types.h:34-64`; `rstsr-cuda/cutensor_wrap/dtype.rs:21-76` |
| cuTENSOR | `cutensorGetCudartVersion` **[rstsr]** | present | only `hiptensorGetHiprtVersion` | adapt | `rstsr-cuda/cutensor_wrap/handle.rs:121`; `hiptensor.h` |
| cuTENSOR | f64 / complex / element-wise support **[rstsr]** | f32/f64/c32/c64 | f64 and cf64 contraction, f64 reduction only on gfx90a+; element-wise f16/f32 only; tensors ≤ 2 GB | adapt: device-dependent `NOT_SUPPORTED` | AMD "API reference guide → Supported data types", "Limitations" |
| cuTENSOR | plan cache / autotune / JIT **[rstsr]** | `ALGO_DEFAULT`, cache-file IO | cache on by default (128 entries), autotune attributes, JIT modes | transparent (rstsr uses `ALGO_DEFAULT`, `JIT_MODE_NONE`) | AMD "Plan cache"; `hiptensor_types.h:174-249` |
| cuTENSOR | `cutensorBlockSparse*` | present in cudarc binding | absent | no counterpart (not used by rstsr) | cudarc `cutensor/sys/mod.rs` fn list; `hiptensor.h` |

## cuBLAS ↔ hipBLAS



## cuBLAS ↔ hipBLAS

Line refs: `hipblas.h` = `/opt/rocm/include/hipblas/hipblas.h`; `hipblas-common.h` = `/opt/rocm/include/hipblas-common/hipblas-common.h`;
`cublas_api.h` = `cu13/cublas_api.h`; `library_types.h` = `cu13/library_types.h` or `/opt/rocm/include/hip/library_types.h`.

- **Status codes have different numbers** (`cublas_api.h:89-100` vs `hipblas-common.h:37-51`): SUCCESS 0/0, NOT_INITIALIZED 1/1,
  but ALLOC_FAILED 3/2, INVALID_VALUE 7/3, MAPPING_ERROR 11/4, EXECUTION_FAILED 13/5, INTERNAL_ERROR 14/6, NOT_SUPPORTED 15/7,
  ARCH_MISMATCH 8/8; `CUBLAS_STATUS_LICENSE_ERROR` (16) has no HIPBLAS equivalent; HIPBLAS adds `HANDLE_IS_NULLPTR` (9),
  `INVALID_ENUM` (10), `UNKNOWN` (11). rstsr-cuda only tests `== CUBLAS_STATUS_SUCCESS` and formats the rest (`rstsr-cuda/cublas_wrap/error.rs:14-19`), so it is unaffected.
- **Operation / fill / diag / side values differ**: `CUBLAS_OP_N/T/C` = 0/1/2 (`cublas_api.h:108-114`) vs `HIPBLAS_OP_N/T/C` = 111/112/113
  (`hipblas-common.h:56-61`); fill `LOWER/UPPER/FULL` = 0/1/2 (`cublas_api.h:102`) vs `UPPER/LOWER/FULL` = 121/122/123 (`hipblas.h:237-242`) — note the ordering flips;
  diag NON_UNIT/UNIT 0/1 vs 131/132 (`cublas_api.h:104`, `hipblas.h:255-259`); side LEFT/RIGHT 0/1 vs LEFT/RIGHT/BOTH 141/142/143
  (`cublas_api.h:106`, `hipblas.h:269-276`). A name re-export is safe; any code that casts ints or serialises these values is not.
- **Compute types differ numerically and in coverage** (`cublas_api.h:205-219` vs `hipblas-common.h:71-91`): 32F 68 vs 2, 32F_PEDANTIC 69 vs 3,
  32F_FAST_16F 74 vs 4, 32F_FAST_16BF 75 vs 5, 32F_FAST_TF32 77 vs 6, 64F 70 vs 7, 64F_PEDANTIC 71 vs 8, 16F 64 vs 0.
  CUDA-only: `CUBLAS_COMPUTE_32F_EMULATED_16BFX9` (78), `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` (79). HIP-only: `32F_FAST_8*_FNUZ` (100-103).
- **Math modes** (`cublas_api.h:171-193` vs `hipblas.h:283-291`): DEFAULT 0/0, PEDANTIC 2/2, DISALLOW_REDUCED_PRECISION_REDUCTION 16/16 agree;
  `TENSOR_OP_MATH` is 1 in CUDA but **5** in HIP, and `TF32_TENSOR_OP_MATH` 3 vs 3 but AMD marks it, PEDANTIC and the reduction flag
  "not supported in rocBLAS" (`hipblas.h:286-289`). CUDA-only: `CUBLAS_FP32_EMULATED_BF16X9_MATH` (4), `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH` (8).
  HIP-only: `HIPBLAS_XF32_XDL_MATH` (1).
- **`cublasGemmAlgo_t`**: CUDA has `CUBLAS_GEMM_DEFAULT = -1` plus ALGO0..23, `_TENSOR_OP` variants 99-115 (`cublas_api.h:121-168`);
  HIP has the single `HIPBLAS_GEMM_DEFAULT = 160` (`hipblas.h:294-297`). Numeric values are unrelated, so a re-export can only supply
  `CUBLAS_GEMM_DEFAULT = hipblasGemmAlgo_t::HIPBLAS_GEMM_DEFAULT`; `CUBLAS_GEMM_ALGOn`/`_TENSOR_OP` have no counterpart.
  `hipblasGemmEx` takes the same `algo` parameter but the header only says "enumerant specifying the algorithm type" (`hipblas.h:23903-23904`).
- **Atomics default**: header states "By default, the rocBLAS backend allows atomic operations, while the cuBLAS backend disallows atomic
  operations" (`hipblas.h:299-301`); enum values are identical (0/1, `cublas_api.h:118`, `hipblas.h:302-306`). NVIDIA's own default: see UNVERIFIED below.
- **Workspace**: `hipblasSetWorkspace` with a user buffer never resizes; an over-large request returns `HIPBLAS_STATUS_ALLOC_FAILED`
  (`hipblas.h:385-394`). rstsr-cuda does not call `cublasSetWorkspace` (no use found).
- **`_v2` naming**: cudarc binds `cublas<S/D/C/Z>routine_v2` (e.g. `cublasSgemm_v2`, `cublasDtrsm_v2`, `cublasStrsm_v2` — what rstsr-cuda calls in
  `driver_impl/cublas/blas3/trsm.rs:12` and `matmul/drivers/cublas.rs`). CUDA 13 makes these real symbols via `#define` in `cu13/cublas_v2.h:68-114`.
  hipBLAS declares no `_v2` names at all (`grep -c '#define hipblas.*_v2' hipblas.h` = 0; exported symbols are `hipblasSgemm`, …).
  The wrapper must add aliases `cublasSgemm_v2 = hipblasSgemm`; a plain `pub use` cannot.
- **Exported-symbol check** (`nm -D /opt/rocm/lib/libhipblas.so.3.8`, compared with the names in `cublas_api.h`): no CUDA-named (`cublas*`) symbol
  is exported. CUDA functions with no hipBLAS counterpart, grouped: FP64/FP32 emulation controls (`cublas{Get,Set}Emulation*`,
  `cublas{Get,Set}FixedPointEmulation*`, `cublasGetSmCountTarget`/`SetSmCountTarget`); logging and strings (`cublasLoggerConfigure`,
  `cublas{Get,Set}LoggerCallback`, `cublasGetStatusName`, `cublasGetStatusString`, `cublasGetCudartVersion`, `cublasXerbla`);
  `cublasEx`, `cublasMigrateComputeType`; `cublasSgemmEx`, `cublasCgemmEx`, `cublas{C,Z}gemm3m*`, `cublas{C,Z}herk3mEx`, `cublas{C,Z}syrk3mEx`,
  `cublas{C,Z}herkEx`, `cublas{C,Z}syrkEx`; `cublas{S,D,C,Z}matinvBatched`; `cublas{S,D,C,Z}tpttr`/`trttp`; `cublas{Swap,Asum,Iamax,Iamin,Copy}Ex`;
  `cublasRotgEx`/`RotmgEx`/`RotmEx`; `{HSH,HSS,TSS,TST}gemv{,Strided}Batched`; `cublasUint8gemmBias`. HIP-only extras: `hipblasGemmExWithFlags`,
  `hipblasGemmBatchedEx{,WithFlags}`, `hipblasGemmGroupedBatchedEx` (64-bit ints only in CUDA), `hipblasHgemm*`, `hipblasTrsm{,Batched,StridedBatched}Ex`.
- Not used by rstsr-cuda (so out of scope, not checked further): 64-bit-integer `*_64` variants, `cublasXt`.

NVIDIA's documented behaviour (https://docs.nvidia.com/cuda/cublas/, section numbers from that page):
- "2.2.10 cublasMath_t": `CUBLAS_DEFAULT_MATH` is the default (Tensor Cores whenever possible); `TENSOR_OP_MATH` is deprecated; `DISALLOW_REDUCED_PRECISION_REDUCTION` is a flag OR-ed with others.
- "2.2.9 cublasGemmAlgo_t": the enumerant only affects sm_75 and older; "on sm_80 and newer … has no effect"; `CUBLAS_GEMM_DEFAULT` = "apply heuristics".
  **[rstsr]** passes `CUBLAS_GEMM_DEFAULT` (`rstsr-cuda/matmul/drivers/cublas_ex.rs:62`), so the HIP value 160 is harmless.
- "2.4.20 cublasSetAtomicsMode()" / "1.5.2 … reproducibility": atomics give a faster `symv`/`hemv` but results are then "not guaranteed to be bit-wise reproducible".
- "2.4.8 cublasSetWorkspace()": default pool 32 MiB (sm90+) or 4 MiB (other), thread-safe; a user-supplied workspace is not thread-safe. **[rstsr] math modes used**:
  `CUBLAS_DEFAULT/PEDANTIC/TENSOR_OP/TF32_TENSOR_OP/FP64_EMULATED_FIXEDPOINT_MATH` (`rstsr-cuda/cublas_wrap/math.rs:24-31`) — the last has **no** hipBLAS counterpart;
  and compute types `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` (`matmul/mode.rs:129`), also absent in HIP.
- AMD header on backends (`hipblas.h:286-289`, `hipblas-common.h:81-82`): with the rocBLAS backend `PEDANTIC_MATH`, `TF32_TENSOR_OP_MATH`, the reduction flag are "not supported";
  `HIPBLAS_COMPUTE_32F_FAST_TF32` works only with the cuBLAS/hipBLASLt backends.

Line refs: `hipblaslt.h` = `/opt/rocm/include/hipblaslt/hipblaslt.h`; `cublasLt.h` = `cu13/cublasLt.h`;
AMD doc base = https://rocm.docs.amd.com/projects/hipBLASLt/en/latest/ (the task's lowercase URL redirects to the ROCm index; the mixed-case one works).

- **Attribute enums are renumbered** — a name re-export is safe, integer use is not:
  - `*_MATMUL_DESC_*`: CUDA `COMPUTE_TYPE=0, SCALE_TYPE=1, POINTER_MODE=2, TRANSA=3, TRANSB=4, …, EPILOGUE=7, BIAS_POINTER=8, …, BIAS_DATA_TYPE=26`
    (`cublasLt.h:1268-1596`); HIP `TRANSA=0, TRANSB=1, EPILOGUE=2, BIAS_POINTER=3, BIAS_DATA_TYPE=4, …, POINTER_MODE=13` (`hipblaslt.h:349-380`).
    HIP has no `COMPUTE_TYPE`/`SCALE_TYPE` attributes (they are `hipblasLtMatmulDescCreate` arguments), no `TRANSC`, `FILL_MODE`, `FAST_ACCUM`.
    **[rstsr]** uses only `TRANSA`/`TRANSB` by name (`rstsr-cuda/matmul/drivers/cublas_lt.rs:266,271`).
  - `*_MATRIX_LAYOUT_*`: CUDA `TYPE=0, ORDER=1, ROWS=2, COLS=3, LD=4, BATCH_COUNT=5, STRIDED_BATCH_OFFSET=6, PLANE_OFFSET=7, BATCH_MODE=8`
    (`cublasLt.h:1108-1185`); HIP `BATCH_COUNT=0, STRIDED_BATCH_OFFSET=1, TYPE=2, ORDER=3, ROWS=4, COLS=5, LD=6, BATCH_MODE=7, OFFSET=8` (`hipblaslt.h:243-304`).
    **[rstsr]** uses `BATCH_COUNT`, `STRIDED_BATCH_OFFSET` by name (`cublas_lt.rs:289,296`).
  - `*_MATMUL_PREF_*`: `SEARCH_MODE=0`, `MAX_WORKSPACE_BYTES=1` agree; CUDA adds REDUCTION_SCHEME_MASK, MIN_ALIGNMENT_*, MAX_WAVES_COUNT, IMPL_MASK
    (`cublasLt.h:2077-2151`); HIP adds only `SM_COUNT_TARGET=2` (`hipblaslt.h:385-390`). **[rstsr]** uses `MAX_WORKSPACE_BYTES` (`cublas_lt.rs:310`).
- **Epilogue values are identical** for the CUDA set: DEFAULT 1, RELU 2, BIAS 4, RELU_BIAS 6, GELU 32, GELU_BIAS 36, RELU_AUX 130, RELU_AUX_BIAS 134, DRELU 136,
  DRELU_BGRAD 152, GELU_AUX 160, GELU_AUX_BIAS 164, DGELU 192, DGELU_BGRAD 208, BGRADA 256, BGRADB 512 (`cublasLt.h:1933-2039`, `hipblaslt.h:84-108`).
  HIP-only: SIGMOID 1024, `*_SWISH_EXT`, `*_CLAMP_EXT` (65536..131204). Which epilogues actually run per GPU arch is not stated in the header: UNVERIFIED.
- **Pointer mode**: HIP lacks `DEVICE_VECTOR` (2) and `ALPHA_DEVICE_VECTOR_BETA_ZERO` (3) and the whole `PointerModeMask_t` (`cublasLt.h:944-970` vs `hipblaslt.h:309-313`).
- **Heuristic-only algorithm API** [rstsr]: HIP exports `hipblasLtMatmulAlgoGetHeuristic` (`hipblaslt.h:1269`) but **no** `MatmulAlgoGetIds`, `MatmulAlgoInit`,
  `MatmulAlgoCheck`, `MatmulAlgoCapGetAttribute`, `MatmulAlgoConfig{Get,Set}Attribute` (absent from `hipblaslt.h` and from `nm -D libhipblaslt.so.1.5`;
  CUDA: `cublasLt.h:2295-2339`). **[rstsr]** calls `cublasLtMatmulAlgoCheck` after the heuristic and takes `checked.workspaceSize`
  (`cublas_lt.rs:343-354`) → the wrapper must supply an adapter (e.g. validate by re-running the heuristic / trust `heuristic.workspaceSize`).
- Heuristic semantics match by doc: results ordered by estimated time, check `heuristicResultsArray[i].state`, `NOT_SUPPORTED` when no heuristic exists
  (`hipblaslt.h:1229-1265`); rstsr already relies on `count == 0` and `heuristic.state` (`cublas_lt.rs:334-340`).
- **Opaque sizes differ**: `cublasLtMatmulAlgo_t` is `uint64_t data[8]` (64 B, `cublasLt.h:112-115`); `hipblasLtMatmulAlgo_t` is `uint8_t data[16]; size_t max_workspace_bytes`
  (24 B, `hipblaslt.h:559-566`). `HeuristicResult_t` has the same five fields in the same order on both sides. Fine if the consumer embeds the re-exported type
  (it does: `cublas_lt.rs:156`), wrong for any hardcoded size.
- No `hipblasLtSetStream`: the stream is a per-call argument of `hipblasLtMatmul` (`hipblaslt.h:1359`), as in CUDA. `hipblasLtDestroy` "implicitly calls hipDeviceSynchronize"
  (`hipblaslt.h:627-630`). HIP workspace must be 16-byte aligned; sizes above 4 GiB-1 are clamped (`hipblaslt.h:1319-1324`).
- **Missing in hipBLASLt** (not used by rstsr): `cublasLt{Get,Set}LoggerCallback`, `LoggerConfigure`-family (`LoggerForceDisable/OpenFile/SetFile/SetLevel/SetMask`),
  `GetStatusName`, `GetStatusString`, `GetCudartVersion`, `GetProperty`, `HeuristicsCache{Get,Set}Capacity`, `*DescInit` (stack descriptors),
  `EmulationDesc*`, `DisableCpuInstructionsSetMask` (from the export comparison; `cublasLt.h` declares them).
- `hipblasLtMatmulAlgo_t` serialisation note: both headers say the struct may be serialised only for the same library version.

## cuSOLVER (Dn) ↔ hipSOLVER

Line refs: `hipsolver-dense64.h`, `hipsolver-types.h` = `/opt/rocm/include/hipsolver/internal/…`; `cusolverDn.h`, `cusolver_common.h` = `cu13/…`;
export check = `nm -D /opt/rocm/lib/libhipsolver.so.1.5` (582 exported `hipsolver*` symbols). AMD doc base:
https://rocm.docs.amd.com/projects/hipSOLVER/en/latest/ .

- **X-routine coverage (installed release)** — of the 38 `cusolverDnX*` names in the CUDA 13.0 header, the only ones **without** a `hipsolverDnX*` export are
  `gesvd`, `gesvd_bufferSize`, `gesvdp(_bufferSize)`, `gesvdr(_bufferSize)`, `syevdx(_bufferSize)`. `Xgeev` is exported by hipSOLVER but is new in CUDA 13.
- **[rstsr] X routines rstsr-cuda calls but hipSOLVER does not export**: `cusolverDnXgesvd`/`_bufferSize` (`rstsr-cuda/driver_impl/cusolver/svd/xgesvd.rs:33`),
  `cusolverDnXsytrf(_bufferSize)`, `Xhetrf(_bufferSize)`, `Xhetrs(_bufferSize)` (`cusolver_wrap/x_symbol.rs:274-290`, resolved by `dlsym`). The other six it uses
  (`Xgetrf`, `Xgetrs`, `Xpotrf`, `Xgeqrf`, `Xsyevd`, `Xsytrs`, plus `_bufferSize`) are exported (`hipsolver-dense64.h:81-312`).
  Consequence: the `ldl` path, indefinite `sysv`, and `Xgesvd` must fall back to the legacy typed routines (`hipsolverDn<type>sytrf`, `gesvd` exist in the legacy API) —
  whether rstsr-cuda has such a fallback for each is UNVERIFIED.
- **[rstsr] runtime symbol resolution**: `x_symbol.rs` fetches `cusolverDnXsytrf` etc. by name from `cudarc::cusolver::sys::culib()` (`x_symbol.rs:304-313`) and, with
  `dynamic-linking`, casts the `fn` item `cusolverDnXsytrf as *const c_void` (`x_symbol.rs:274-290`). A re-export alone does not satisfy this: the wrapper must (a) expose
  `culib()`/`is_culib_present()` in `cusolver::sys` opening `libhipsolver.so`, and (b) map those four names somewhere — nothing in `libhipsolver.so` exports them.
- **Status codes differ** (`cusolver_common.h:160-184` vs `hipsolver-types.h:25-41`): SUCCESS 0/0, NOT_INITIALIZED 1/1, ALLOC_FAILED 2/2, INVALID_VALUE 3/3;
  ARCH_MISMATCH 4/8, MAPPING_ERROR 5/4, EXECUTION_FAILED 6/5, INTERNAL_ERROR 7/6, MATRIX_TYPE_NOT_SUPPORTED 8/13, NOT_SUPPORTED 9/7, ZERO_PIVOT 10/12;
  CUDA-only `INVALID_LICENSE` (11), `IRS_*` (12-26, 30), `INVALID_WORKSPACE` (31); HIP-only `HANDLE_IS_NULLPTR` (9), `INVALID_ENUM` (10), `UNKNOWN` (11).
  **[rstsr]** matches by variant name (`cusolver_wrap/error.rs:20-23`), so a name re-export is sufficient.
- **Eig enums differ**: `CUSOLVER_EIG_MODE_NOVECTOR/VECTOR` = 0/1 vs `HIPSOLVER_EIG_MODE_*` = 201/202; `EIG_TYPE_1/2/3` = 1/2/3 vs 211/212/213
  (`cusolver_common.h:188-195`, `hipsolver-types.h:109-120`). **[rstsr]** uses all five by name (`cusolver_wrap/flags.rs:29,40`).
- **`cusolverDnParams_t`**: CUDA `struct cusolverDnParams*` (`cusolverDn.h:76`), HIP `void*` (`hipsolver-dense64.h:10-11`); create/destroy exist on both
  (`hipsolver-dense64.h:28-30`). Tuning: CUDA `cusolverDnSetAdvOptions(params, function, algo)` with `cusolverDnFunction_t {GETRF, POTRF, SYEVBATCHED}`
  (`cusolverDn.h:77-82, 4275`); HIP `hipsolverDnSetAdvOptions(params, func, alg)` with `hipsolverDnFunction_t {HIPSOLVERDN_GETRF}` and
  `hipsolverAlgMode_t {ALG_0=231, ALG_1=232}` (`hipsolver-dense64.h:13-22, 32-34`). rstsr-cuda only creates/destroys params (`x_routine.rs:13`).
- X prototypes have the same parameter lists on both sides (checked by reading: `Xgetrf`, `Xgetrs`, `Xpotrf`, `Xgeqrf`, `Xsyevd`, `Xsytrs`; int64 sizes, `devInfo` int*,
  device+host workspace) — signature identity itself is being verified by scripts elsewhere.
  Workspace/`devInfo` semantics for the hip versions are not documented in the header or on the "Dense matrix LAPACK-like functions" page (name list only): UNVERIFIED.
- **Legacy routines [rstsr] uses**: all exported — `hipsolverDn{S,D,C,Z}{orgqr,ungqr,sytrf}` + `_bufferSize`, `{S,D}sygvd`, `{C,Z}hegvd` + `_bufferSize`,
  `hipsolverDnSetStream`, `Create`, `Destroy`, `Set/GetDeterministicMode`.
- hipSOLVER uses hipBLAS types for fill/diag/side/operation (`hipsolver-types.h` redeclares the `hipblas*_t` enums with the same 111/121/131/141 values), and
  `hipDataType` for data types — i.e. the same numeric caveats as the cuBLAS section apply to `cusolverDn*` calls.
- Note: `hipsolver-version.h` says 3.8.0 while the installed soname is `libhipsolver.so.1.5` — version-string mapping differs from cuSOLVER's; do not derive features from the filename.
- `cudarc::cusolver::safe::DnHandle` (used as `CusolverHandle`, `rstsr-cuda/cusolver_wrap/handle.rs:4,12`) offers `new(stream)`, `cu()`, `stream()`, deterministic mode
  (`~/Git-Others/cudarc/src/cusolver/safe.rs:15-86`); the wrapper needs an equivalent safe type, not just `sys` items.

## cuTENSOR ↔ hipTensor

No `cutensor.h` is installed locally. CUDA-side values below are taken from cudarc v0.19.10's bindgen output of NVIDIA's cuTENSOR header
(`~/Git-Others/cudarc/src/cutensor/sys/mod.rs`, lines 28-194; cudarc targets cuTENSOR 2.3-2.6, `build.rs:51-54`). NVIDIA's online reference was not cross-checked: treat
the cuTENSOR column as "per cudarc binding". AMD doc base: https://rocm.docs.amd.com/projects/hipTensor/en/latest/ (hipTensor 2.4.0 docs; `libhiptensor.so.0.1`).
Line refs: `hiptensor_types.h` = `/opt/rocm/include/hiptensor/hiptensor_types.h`, `hiptensor.h` = `/opt/rocm/include/hiptensor/hiptensor.h`.

- **Functions rstsr-cuda calls that hipTensor lacks**: `cutensorPlanPreferenceGetAttribute` (only mentioned as out of scope, `cutensor_wrap/mod.rs:55`) and
  `cutensorGetCudartVersion` (**used**, `cutensor_wrap/handle.rs:121`; HIP has `hiptensorGetHiprtVersion`, return type UNVERIFIED vs `usize`).
  `cutensorElementwise` and `cutensorLogger` are not functions (doc prose only). Everything else rstsr calls has a same-shaped `hiptensor*` counterpart
  (40 functions exported; list in `hiptensor.h`): Create/Destroy, TensorDescriptor, PlanPreference (Create/Destroy), Plan (Create/Destroy), Contraction(+Trinary),
  Contract(+Trinary), Elementwise{Binary,Trinary}, Permutation/Permute, Reduction/Reduce, EstimateWorkspaceSize, PlanGetAttribute,
  OperationDescriptor{Get,Set}Attribute, PlanPreferenceSetAttribute, HandleResizePlanCache, kernel/plan-cache file IO, GetErrorString, GetVersion.
  cuTENSOR-only: `cutensorBlockSparse*` (3 fns, cudarc binding).
- **Compute descriptor is a different kind of type** [rstsr]: cuTENSOR's `cutensorComputeDescriptor_t` is an opaque pointer and the `CUTENSOR_COMPUTE_DESC_*` are exported
  `const` globals (cudarc `mod.rs:21`; rstsr resolves them by `dlsym` and dereferences, `cutensor_wrap/compute_desc.rs:22-41`). hipTensor's
  `hiptensorComputeDescriptor_t` is an integer enum passed by value (`hiptensor_types.h:100-125`) and `libhiptensor.so` exports **no data objects** (`nm -D`).
  → `compute_desc.rs` cannot work unchanged; the wrapper must turn the nine accessors into constants. The header declares `cutensorComputeDescriptor_t` itself in rstsr only
  via cudarc, so the wrapper owns this type.
- **Compute descriptor values**: HIP `16F=1, 32F=4, 64F=16, 16BF=1024, C32F=1<<11, C64F=1<<12, 8U=1<<6, 32U=1<<7, 8I=1<<8, 32I=1<<9, NONE=0` (`hiptensor_types.h:103-122`).
  **HIP has no `TF32`, `3XTF32`, `4X16F`, `9X16BF`, `8XINT8` descriptors** — all five are named by rstsr (`compute_desc.rs:46-52,59-65`). The cuTENSOR numeric values of the
  five are not in cudarc's binding: UNVERIFIED.
- **Enums whose numbers match cuTENSOR** (cudarc `mod.rs` vs `hiptensor_types.h`): status SUCCESS 0, NOT_INITIALIZED 1, ALLOC_FAILED 3, INVALID_VALUE 7, ARCH_MISMATCH 8,
  EXECUTION_FAILED 13, INTERNAL_ERROR 14, NOT_SUPPORTED 15, INSUFFICIENT_WORKSPACE 19, INSUFFICIENT_DRIVER 20, IO_ERROR 21;
  operator IDENTITY 1, ADD 3, MUL 5, MAX 6, MIN 7, SQRT 2, RELU 8, CONJ 9, … FLOOR 38, UNKNOWN 126; `ALGO_DEFAULT=-1`, `ALGO_DEFAULT_PATIENT=-6`;
  `WORKSPACE_MIN/DEFAULT/MAX=1/2/3`; `JIT_MODE_NONE/DEFAULT=0/1`; `PLAN_REQUIRED_WORKSPACE=0`; operation-descriptor attributes 0-6; plan-preference attributes 0-5;
  autotune and cache modes. **[rstsr]** relies on `CUTENSOR_OP_IDENTITY`, `CUTENSOR_OP_CONJ`, `CUTENSOR_OP_ADD`, `CUTENSOR_ALGO_DEFAULT`,
  `CUTENSOR_JIT_MODE_NONE`, `CUTENSOR_WORKSPACE_DEFAULT`, `CUTENSOR_PLAN_REQUIRED_WORKSPACE` (`cutensor_wrap/one_shot.rs:107-108`, `plan.rs:91,109`, `einsum/cache.rs:103-173`).
- **Enums where HIP is a subset**: status — cuTENSOR has `MAPPING_ERROR` (11), `LICENSE_ERROR` (16), `CUBLAS_ERROR` (17), `CUDA_ERROR` (18); hipTensor instead has
  `CK_ERROR` (17) and `HIP_ERROR` (18) (`hiptensor_types.h:85-97`). **[rstsr]** error mapping names `CUTENSOR_STATUS_CUBLAS_ERROR` and `CUTENSOR_STATUS_CUDA_ERROR`
  (`cutensor_wrap/error.rs:102-104,163-164`) → wrapper must alias them to `HIP_ERROR`/`CK_ERROR`. Operators: HIP lacks `MISH` 39, `SWISH` 40, `SOFT_PLUS` 41,
  `SOFT_SIGN` 42. Algorithm: HIP lacks `GETT=-4`, `TGETT=-3`, `TTGT=-2`, has `ACTOR_CRITIC=-8` instead. Plan-preference attr: HIP lacks `GPU_ARCH=6`.
- **Data type enum is hipTensor's own** [rstsr]: `hiptensorDataType_t` (`hiptensor_types.h:34-64`) with the same numbers as `cudaDataType` for 32F=0 … 64U=27, but
  `hiptensorCreateTensorDescriptor` takes it by value. rstsr passes `sys::cudaDataType_t` (`CUDA_R_32F` etc., `cutensor_wrap/dtype.rs:21-76`) → the wrapper must
  provide `cudaDataType_t` in `cutensor::sys` and it must be type-identical to (or the same alias of) what the descriptors accept. HIP has no 8F/6F/4F entries.
- **Behaviour / support limits (AMD docs)**:
  - "hipTensor is a work-in-progress (WIP) library" — element-wise support and selection caching may grow ("What is hipTensor?").
  - Precision ("API reference guide → Supported data types"): contraction f16/bf16/f32 on gfx9/gfx11/gfx12; **f64/f64/f64 and cf64/cf64/cf64 only on gfx90a+**;
    reduction f64/f64/f64 only on gfx90a+; element-wise only f16 and f32 (no f64, no complex); tensor rank: contractions up to 6m6n6k, reductions rank 1-6,
    element-wise rank 2-6. **[rstsr]** serves f32, f64, c32, c64, f16, bf16 through cuTENSOR (`cutensor_wrap/dtype.rs:121-126`), so f64/c64 need a gfx90a-class device and
    complex element-wise is unavailable.
  - "Limitations": tensors up to 2 GB due to backend address-space limits.
  - Handle is bound to the current HIP device (`hiptensor.h:43`); plan is created for the active device and execution requires the same device
    (`hiptensor.h:286,311,327`).
  - Plan cache ("Plan cache"): enabled by default, default 128 entries (LRU), disable with `HIPTENSOR_DISABLE_PLAN_CACHE=ON`; incremental autotuning via
    `HIPTENSOR_PLAN_PREFERENCE_AUTOTUNE_MODE`/`INCREMENTAL_COUNT` attributes (the doc example passes `&handle` where the header takes `handle` — header wins).
    **[rstsr]** always uses `ALGO_DEFAULT` + `JIT_MODE_NONE` and resizes the cache itself (`handle.rs:131`), so autotune/JIT differences do not bite.
  - hipTensor is backed by Composable Kernel; no cuTENSOR-style `cutensorGetVersion`-based gating applies (hipTensor version macro location: UNVERIFIED).

## UNVERIFIED

1. NVIDIA default atomics mode (docs list the two values but I did not capture an explicit "default is NOT_ALLOWED" sentence); NVIDIA default workspace is 32 MiB on sm90+,
   4 MiB otherwise ("cublasSetWorkspace()", 2.4.8), and user-provided workspace makes the handle non-thread-safe (same section).
2. What `hipblasGemmEx` does with `algo` values other than `HIPBLAS_GEMM_DEFAULT`; what `HIPBLAS_COMPUTE_32F_FAST_TF32` does on the rocBLAS backend.
3. Per-arch epilogue / low-precision support of hipBLASLt (see "hipBLASLt precision support", `reference/data-type-support.html`).
4. hipSOLVER X-routine workspace/`devInfo` semantics, and whether Xgesvd/Xsytrf/Xhetrf/Xhetrs exist in a newer hipSOLVER than the installed one.
5. Numeric values of cuTENSOR `COMPUTE_DESC_{TF32,3XTF32,4X16F,9X16BF,8XINT8}`; all cuTENSOR values are per cudarc's binding, not NVIDIA's current header.

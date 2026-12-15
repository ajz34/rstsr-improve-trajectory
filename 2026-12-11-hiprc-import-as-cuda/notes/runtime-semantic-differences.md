# HIP vs CUDA runtime API: behavioural and API-shape differences

Scope: what a `pub use hipX as cudaX` name-mapped module in hiprc would inherit.
Signature identity is verified elsewhere; this file records *same name, different
behaviour / shape*, and *no counterpart*. Everything below was read from the headers or the
cited AMD doc page; anything else is marked UNVERIFIED.

Sources (abbreviations):

- `HRA` = `/opt/rocm/include/hip/hip_runtime_api.h` (ROCm 10.2, HIP 7.17.26434,
  `/opt/rocm/include/hip/hip_version.h:6-8`)
- `HDT` = `/opt/rocm/include/hip/driver_types.h`
- `HLT` = `/opt/rocm/include/hip/linker_types.h`
- `CRA` = `~/miniconda3/envs/torch/lib/python3.13/site-packages/nvidia/cu13/include/cuda_runtime_api.h`
  (CUDART_VERSION 13000, `CRA:139`)
- `CDT`, `CH` = same directory, `driver_types.h`, `cuda.h` (CUDA_VERSION 13000, `CH:263`)
- Docs: `PG` = https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_porting_guide.html,
  `ASYNC` = .../how-to/hip_runtime_api/asynchronous.html (section "Managing streams")

## Summary table

Impact legend: **transparent** (name mapping suffices) / **adapt** (wrapper must change
behaviour or shape) / **none** (no HIP counterpart).

| topic | CUDA behaviour | HIP behaviour | impact | source |
| --- | --- | --- | --- | --- |
| Stream priority | `cudaStreamCreateWithPriority` honours priority | Priority accepted but "disabled"; all streams normal priority; range query is a stub | adapt (silently ignored) | `HRA:3220-3235`, `HRA:3166-3168`, `ASYNC` |
| Null stream / `*StreamPerThread` | NULL = legacy stream; `cudaStreamPerThread`=2, `cudaStreamLegacy`=1 | Same constants (`hipStreamPerThread`=2, `hipStreamLegacy`=1); header describes standard null-stream semantics; actual AMD runtime synchronicity UNVERIFIED | transparent on paper; test needed | `HRA:1225-1227`, `HRA:3301`, `CDT:119-121` |
| `hipStreamWaitEvent` | waits for event | Same, plus AMD-only `hipEventWaitExternal` flag; doc says it does not wait for default-stream commands even for blocking streams | transparent | `HRA:3313-3339` |
| Event timing | `cudaEventDefault` events record timing | Same (default = timing + active sync); AMD-only flags `hipEventDisableSystemFence` 0x20000000, `hipEventReleaseToDevice` 0x40000000, `hipEventReleaseToSystem` 0x80000000 | transparent | `HRA:903-944`, `HRA:3725-3746`, `CDT:126` |
| `hipEventQuery` | returns `cudaErrorInvalidResourceHandle` for never-recorded event (`\note_null_event`) | returns `hipSuccess` if `hipEventRecord` was never called | adapt (poll loop on fresh event exits early) | `HRA:3905-3913`, `CRA` cudaEventQuery doc |
| `hipFree` | `cudaFree` may sync | Doc: "performs an implicit hipDeviceSynchronize()" | adapt (perf) | `HRA:5182-5196`, `CRA:4752` |
| `hipMalloc` size 0 | returns NULL ptr? (not checked) | size 0 → `*ptr=nullptr`, `hipSuccess` | transparent | `HRA:4135-4148` |
| Stream-ordered allocator | GA since 11.2; `cudaDevAttrMemoryPoolsSupported` | "Beta", Linux only; `hipMemPool_t`/release threshold/reuse attrs exist with same values; `hipMemPoolAttrReservedMem*` 5/6 | adapt (feature-gate) | `HRA:2560-2615`, `HRA:4615-4749`, `HDT:368` |
| Driver-style alloc names | `cuMemAllocAsync`, `cuMemAllocManaged`, `cuMemHostAlloc`, `cuMemFreeHost` | No `hipMemAlloc*Async`/`hipMemAllocManaged`/`hipMemHost*` names; only `hipMallocAsync`/`hipMallocManaged`/`hipHostMalloc` | none under the `cu*` name | `HRA` (grep, 0 hits) |
| Pinned host memory | `cudaHostAlloc` flags portable/mapped/writecombined | `hipHostMalloc` memory is always mapped into *all* GPUs; `hipHostAllocWriteCombined` "not functional within HIP runtime"; AMD-only Uncached/NumaUser/Coherent/NonCoherent flags | adapt | `HRA:952-1040`, `HRA:4205-4246`, `CDT:87-90` |
| `hipHostRegister` | `cudaHostRegisterReadOnly` effective | `hipHostRegisterReadOnly` "ignored On AMD devices"; `hipExtHostRegisterCoarseGrained` 0x8 collides with ReadOnly 0x08; warning against multi-GB registrations | adapt | `HRA:1049-1070`, `HRA:5080-5130` |
| Managed memory | full unified memory | Linux only; `hipMallocManaged` falls back to `hipMallocHost` without HMM; `hipMemAdvise`/`hipMemRangeGetAttribute` take `hipMemLocation` (v2 form) when `HIP_FORCE_API_VERSION>=800` | adapt | `HRA:4252-4310`, `HRA:4440-4500`, `hip_common.h:76-79` |
| `hipMemcpyAsync` | async w.r.t. host (pageable staged) | "If host or dst are not pinned, the memory copy will be performed synchronously" | adapt (perf) | `HRA:5625-5658`, `HRA:6135-6151`, `CRA:6286-6332` |
| `hipMemcpyDefault` | needs UVA | value 4 both; extra HIP-only `hipMemcpyDeviceToDeviceNoCU`=1024 | transparent | `HDT:357-365`, `CDT:1247-1251` |
| Context model | primary context per device, `cuDevicePrimaryCtxRetain` | One context per device; `hipDevicePrimaryCtxRetain/Release` deprecated, Release "doesn't release the primaryCtx by design"; no `hipCtxSetLimit/GetLimit/SetFlags/GetStreamPriorityRange`; `hipCtx*` deprecated | adapt / none | `HRA:7062-7094`, `PG` "cuCtx and hipCtx" |
| `hipSetDevice` | per-thread device binding | Same (thread-local default device, no sync) | transparent | `HRA:2454-2486`, `CRA:1627-1659` |
| Module input | PTX / cubin / fatbin, JIT by driver | code object (.hsaco/.co) or fat binary only; `hipModuleLoadDataEx` "Options are not used", calls `hipModuleLoadData`; no PTX JIT | adapt | `HRA:7460-7498`, `PG` "Compilation options for hipModuleLoadDataEx", "Module formats" |
| Launch entry points | `cuLaunchKernel`, `cuLaunchKernelEx` | `hipLaunchKernel`, `hipModuleLaunchKernel`, `hipExtLaunchKernel` (start/stop events + flags), `hipLaunchKernelExC`; no `hipModuleLaunchKernelExt` in this header | adapt | `HRA:8054`, `HRA:7607`, `HRA:8116`, `HRA:7727`, `CH:17820` |
| Grid size limit | x-dimension of grid up to 2^31-1 | "gridDim * blockDim < 2^32" per dimension | adapt | `HRA:7600-7603` |
| Occupancy | `cuOccupancyMaxPotentialBlockSize(..., CUoccupancyB2DSize)` | HIP variants have **no** block-size-to-dynamic-smem callback; `// TODO - Match CUoccupancyB2DSize`; `WithFlags` "only default supported" | adapt | `HRA:7770-7845`, `CH:21730` |
| Func attributes | `CUfunc_attribute` 0..15 | `hipFunction_attribute` (HDT) 0..15 same order; but `hipFuncAttribute` (HRA, used by `hipFuncSetAttribute`) has only 8..15 and warns hints "are ignored on AMD devices"; stack-size unit 256 dwords | adapt | `HDT:604-629`, `HRA:1406-1418`, `HRA:2699-2719` |
| Device props | `cudaDeviceProp` | `hipDeviceProp_t` differs in field set *and order* (layout not interchangeable); HIP-only `gcnArchName`, `arch`, `asicRevision`, `memoryClockRate`, `isLargeBar`, ... | adapt (never transmute) | `HRA:263-406`, `HRA:2632-2634`, `CDT:2467-2575` |
| Error codes | `cudaError_t` | Values shared by both names agree (0,1,2,600,700,701,702,705,719,720,801,900-908,910,999); 12 same-value/different-name codes; many CUDA codes absent; 911/912 mean something else | adapt (translation table) | `HRA:113-224`, `CDT:205-1123` |
| Graphs | conditional nodes, device graph launch, `cuGraphAddDependency`, `cuGraphNodeGetParams` | user objects, mem alloc/free nodes, capture modes, instantiate flags present; no conditional-handle/conditional-node API, no device-launch API, no `hipGraphAddDependency` (plural only) | adapt / none | `HRA:1889-1980`, `HRA:9041`, `HRA:9939-9996` |
| JIT options | `CUjit_option` 0..34 | `hipJitOption` 0..24 same, then diverges (PIC=25, MinCTAPerSM=26, MaxThreadsPerBlock=27, OverrideDirectiveValues=28, NumOptions=29, IRtoISAOptExt=10000); `hipJitInputType` 0..5 same, HIP-only 100..103 | adapt | `HLT:32-90`, `CH:1159-1648` |
| Profiler | `cudaProfilerStart/Stop` | deprecated, documented `@returns #hipErrorNotSupported`; use roctracer/rocTX | none | `HRA:7935-7951` |
| Peer access | `cudaDeviceEnablePeerAccess` | Same API; `hipIpcMemLazyEnablePeerAccess` 0x01 exists | transparent | `HRA:831`, `HRA:6490-6515` |

## Details

### 1. Streams and events

- Stream flags: `hipStreamDefault` 0x00, `hipStreamNonBlocking` 0x01 (`HRA:896-899`), identical to
  `CDT:100-101`. Special streams `hipStreamLegacy`=1, `hipStreamPerThread`=2 (`HRA:1225-1227`),
  identical to `CDT:121` / `CH:440,450`.
- **Priority is a no-op**: `hipStreamCreateWithPriority` doc says "Stream priority is disabled at
  this time" and warns it is "currently disabled to avoid queue-priority-related issues in KFD"
  (`HRA:3219-3232`). The Stream section header lists `hipDeviceGetStreamPriorityRange` as returning
  `hipSuccess` only (`HRA:3166-3168`). The online doc repeats: "stream priority is currently
  disabled, so the runtime treats all streams as normal priority" (`ASYNC`, "Managing streams").
- `hipStreamWaitEvent(stream, event, flags __dparm(0))` (`HRA:3339`): flags `hipEventWaitDefault` 0,
  `hipEventWaitExternal` 1 (`HRA:923-926`). Doc: "does not implicitly wait for commands in the
  default stream to complete, even if the specified stream is created with hipStreamNonBlocking=0"
  (`HRA:3333-3335`).
- Events: default flag 0 → "active synchronization and will support timing" (`HRA:3727-3729`), so
  timing is on by default as in CUDA. `hipEventBlockingSync` 1, `hipEventDisableTiming` 2,
  `hipEventInterprocess` 4 (`HRA:903-912`) match `CDT:126`. Three AMD-only record flags exist
  (`HRA:934-944`); they have no CUDA equivalent and should not be exposed under a `cuda` name.
- **`hipEventQuery` on a never-recorded event returns `hipSuccess`** (`HRA:3909`), whereas CUDA's
  `cudaEventQuery` documents `cudaErrorInvalidResourceHandle` via `\note_null_event`
  (CUDA doc text for that note: UNVERIFIED here). A wait loop `while query()==NotReady` on a fresh
  event terminates immediately on HIP.
- Whether the AMD null stream synchronises with other blocking streams at runtime: UNVERIFIED
  (header text `HRA:3301`, `HRA:3880` claims standard semantics; needs an empirical test).

### 2. Memory

- `hipMalloc(ptr, size)`: size 0 → `*ptr=nullptr`, success (`HRA:4141`). `hipFree`:
  "performs an implicit hipDeviceSynchronize()" (`HRA:5183`).
- Stream-ordered allocator: `hipMallocAsync`/`hipFreeAsync`/`hipMemPool{Create,TrimTo,SetAttribute,
  GetAttribute}`/`hipDevice{Get,Set}MemPool` all carry "Beta" and "implemented on Linux, under
  development on Windows" notes (`HRA:4629-4637`, `HRA:4654-4662`, `HRA:4680-4690`,
  `HRA:4722-4729`). Release threshold default 0 and the three reuse attributes have the same
  values as CUDA (`HRA:1293-1326` vs `CDT:2074-2100`). Support flag is
  `hipDeviceAttributeMemoryPoolsSupported` (`HDT:368`).
- There are no `hipMemAlloc`, `hipMemAllocManaged`, `hipMemAllocAsync`, `hipMemAllocFromPoolAsync`,
  `hipMemFreeAsync`, `hipMemHostAlloc`, `hipMemFreeHost`, `hipMemHostRegister`,
  `hipMemHostGetDevicePointer` declarations in `HRA` (grep, 0 hits) — cudarc's `cuMem*` driver
  names for these have no same-shaped HIP counterpart.
- **Pinned memory is always device-mapped**: "allocates pinned host memory which is mapped into
  the address space of all GPUs" (`HRA:4208-4210`). `hipHostAllocWriteCombined` is "only for CUDA
  source compatibility but not functional within HIP runtime" (`HRA:976-983`). AMD-only flags:
  `hipHostMallocUncached` 0x10000000, `NumaUser` 0x20000000, `Coherent` 0x40000000,
  `NonCoherent` 0x80000000 (`HRA:1001-1040`). Allocation granularity 4 KB (`HRA:4219`).
- `hipHostRegister`: `hipHostRegisterReadOnly` 0x08 "is ignored On AMD devices" (`HRA:1058-1059`),
  and `hipExtHostRegisterCoarseGrained` is also 0x8 (`HRA:1062`). The doc warns against
  registering multi-GB buffers because unpinning can trigger kernel soft-lockups
  (`HRA:5111-5122`).
- Managed memory: Linux only (`HRA:4252-4255`); without HMM `hipMallocManaged` "behaves the same
  as hipMallocHost" (`HRA:4264-4265`). With the default `HIP_FORCE_API_VERSION` (= HIP_API_VERSION
  = major*100+minor ≥ 800, `/opt/rocm/include/hip/hip_common.h:76-79`) the visible declarations are
  `hipMemAdvise_v2(..., hipMemLocation location)` (`HRA:4495`) and
  `hipMemPrefetchAsync_v2(..., hipMemLocation, ...)` (`HRA:4310`); the `int device` forms exist
  only under `HIP_FORCE_API_VERSION < 800` (`HRA:4467-4490`).

### 3. Copies

- `hipMemcpyKind` (`HDT:357-365`): 0..4 as CUDA (`CDT:1247-1251`) plus `hipMemcpyDeviceToDeviceNoCU`
  = 1024. No `hipMemcpyUKind`.
- "If host or dst are not pinned, the memory copy will be performed synchronously" — stated for
  `hipMemcpyAsync` (`HRA:5647-5648`) and `hipMemcpy2DAsync` (`HRA:6144-6145`). CUDA's
  `cudaMemcpyAsync` doc (`CRA:6286-6332`) has no such statement.
- Peer copies without `hipDeviceEnablePeerAccess` go through a host staging buffer
  (`HRA:5641-5645`).

### 4. Device / context model

- `hipSetDevice` (`HRA:2454-2486`): per-thread default device, no synchronisation — same as
  `cudaSetDevice` (`CRA:1627-1659`).
- `hipDevicePrimaryCtxRetain`/`Release` are `HIP_DEPRECATED`; Release "returns hipSuccess though
  doesn't release the primaryCtx by design on HIP/HIP-CLANG path"; both are "only for equivalent
  driver API on the NVIDIA platform" (`HRA:7062-7094`). Porting guide: "HIP only supports one
  context" and "hipCtx API is deprecated" (`PG`, sections "cuCtx and hipCtx", `HRA:5090-5091`).
- No `hipCtxSetLimit`, `hipCtxGetLimit`, `hipCtxSetFlags`, `hipCtxGetStreamPriorityRange` in `HRA`
  (grep, 0 hits). Resource limits exist only as `hipDeviceGetLimit`/`hipDeviceSetLimit`
  (`HRA:2699-2719`) and accept only stack size and malloc heap — `hipLimitPrintfFifoSize` is
  defined (`HRA:876`) but the doc says any other input returns `hipErrorUnsupportedLimit`
  (`HRA:2691-2692`). Stack size "in units of 256 dwords" (`HRA:2705-2706`).

### 5. Module loading and launch

- `hipModuleLoadData` accepts "a single code object or a fat binary" (`HRA:7462-7464`). The
  porting guide table "Module formats" lists code object (.hsaco) via `hipModuleLoad/
  hipModuleLoadData` and fat binary (.hip_fatbin) via `hipModuleLoadFatBin` (`PG`).
  `hipModuleLoadDataEx`: "Options are not used. hipModuleLoadData is called" (`HRA:7489`); the guide
  explains code objects "don't require additional compilation as part of the load step"
  (`PG`, "Compilation options for hipModuleLoadDataEx"). **PTX is not an accepted input.**
- Launch prototypes (all take `void** kernelParams`, `extra` only on `hipModuleLaunchKernel`):
  - `hipLaunchKernel(const void* f, dim3 grid, dim3 block, void** args, size_t shmem, stream)`
    (`HRA:8054`) — host-stub address, like `cudaLaunchKernel`.
  - `hipModuleLaunchKernel(hipFunction_t, gx,gy,gz, bx,by,bz, shmem, stream, void**, void** extra)`
    (`HRA:7607`) — mirrors `cuLaunchKernel`.
  - `hipLaunchKernelExC(const hipLaunchConfig_t*, const void* f, void** args)` (`HRA:7727`) —
    nearest analogue of `cuLaunchKernelEx` (`CH:17820`) but takes a host stub, not a
    `hipFunction_t`.
  - `hipExtLaunchKernel(..., hipEvent_t start, hipEvent_t stop, int flags)` (`HRA:8116`).
  - `hipModuleLaunchKernelExt` does not exist in this header (grep, 0 hits).
- Work-size limit: "gridDim × blockDim < 2^32" in every dimension (`HRA:7600-7603`).
- Occupancy: `hipModuleOccupancyMaxPotentialBlockSize(grid, block, f, dynSmem, blockSizeLimit)`
  has no `CUoccupancyB2DSize` callback; the source carries `// TODO - Match CUoccupancyB2DSize`
  (`HRA:7790-7794`). `...WithFlags` supports "only default" flags (`HRA:7802`).
- `hipFuncSetAttribute(const void* func, hipFuncAttribute, int)` (`HRA:2985`) takes a host stub;
  `hipFuncGetAttribute(int*, hipFunction_attribute, hipFunction_t)` (`HRA:7427`) takes a function
  handle. `hipFuncAttribute` covers only 8..15 (`HRA:1411-1418`) and the enum is prefaced by
  "On AMD devices ... these hints and controls are ignored" (`HRA:1408`). What
  `HIP_FUNC_ATTRIBUTE_PTX_VERSION` / `BINARY_VERSION` report on HIP: UNVERIFIED.
- Cooperative launch: `hipLaunchCooperativeKernel` (`HRA:7681`) and
  `hipModuleLaunchCooperativeKernel` (`HRA:7640`) exist; no `_Ext` / attribute form.
- `hipModuleGetGlobal` returns `hipErrorNotFound` for a missing or compiler-dropped global
  (`HRA:5494-5500`). Kernel-name lookup uses the mangled name in the code object — exact
  mangling scheme for a given kernel: UNVERIFIED here.

### 6. Device properties

- Field diff by name (`HRA:263-406` vs `CDT:2467-2575`), computed with grep:
  HIP-only: `arch`, `asicRevision`, `clockInstructionRate`, `memoryClockRate`,
  `singleToDoublePrecisionPerfRatio`, `gcnArchName`, `isLargeBar`, `kernelExecTimeoutEnabled`,
  `deviceOverlap`, `computeMode`, `maxSharedMemoryPerMultiProcessor`,
  `cooperativeMultiDevice{Launch,UnmatchedFunc,UnmatchedGridDim,UnmatchedBlockDim,
  UnmatchedSharedMem}`, `hipReserved`, `deferredMappingHipArraySupported`,
  `sparseHipArraySupported`, `maxTexture1DLinear`.
  CUDA-only: `l2CacheSize`? — present in HIP as well (it appears in neither diff list);
  genuinely CUDA-only: `deviceNumaConfig`, `deviceNumaId`, `hostNumaId`,
  `hostNumaMultinodeIpcSupported`, `gpuPciDeviceID`, `gpuPciSubsystemID`, `mpsEnabled`.
- Shared fields are declared in a **different order**, so the structs are not layout-compatible.
- `hipGetDeviceProperties` doc carries `@bug HIP-Clang always returns 0` for
  `maxThreadsPerMultiProcessor`, `regsPerBlock` and `l2CacheSize` (`HRA:2632-2634`). Treat those
  three fields as unreliable (which of them are correct in ROCm 10.2 runtime: UNVERIFIED).
- `warpSize` is a runtime value and "can differ between different architectures" (`PG`, "warpSize").
  `major`/`minor` on HIP are gfx architecture levels, not CUDA compute capability
  (`HRA:283-291`).

### 7. Error codes

Numeric comparison of every `name = value` in `HRA:113-224` against `CDT:205-1123`:

- Same name-suffix and value: 0, 1, 2 (`OutOfMemory`/`MemoryAllocation`), 3, 5-9, 12, 13, 17, 21,
  35, 52, 53, 98, 100, 101, 205, 207, 208, 210-213, 215, 217, 219, 300-304, 401, 600, 700, 701,
  702, 704, 705, 708-710, 712, 713, 719, 720, 800, 801, 900-908, 914, 915, 999.
- Same value, different name: 4 `Deinitialized`/`CudartUnloading`; 200 `InvalidImage`/
  `InvalidKernelImage`; 201 `InvalidContext`/`DeviceUninitialized`; 206 `UnmapFailed`/
  `UnmapBufferObjectFailed`; 209 `NoBinaryForGpu`/`NoKernelImageForDevice`; 214
  `ECCNotCorrectable`/`ECCUncorrectable`; 216 `ContextAlreadyInUse`/`DeviceAlreadyInUse`; 218
  `InvalidKernelFile`/`InvalidPtx`; 500 `NotFound`/`SymbolNotFound`; 702 `LaunchTimeOut`/
  `LaunchTimeout`; **911 `InvalidChannelDescriptor`/`ExternalDevice`**; **912 `InvalidTexture`/
  `InvalidClusterSize`**.
- CUDA-only values (no HIP constant): 16, 18-20, 22-28, 31, 32, 34, 36, 37, 43-46, 49, 65-69,
  102, 103, 127, 220-226, 402, 703, 711, 714-718, 721, 802-812, 909, 913. Notably there is no
  `hipErrorIllegalInstruction`/`MisalignedAddress`/`InvalidPc`/`Timeout`/`FunctionNotLoaded`.
- HIP-only values: 202 `ContextAlreadyCurrent`, 916 `StreamDetached`, 1052 `RuntimeMemory`,
  1053 `RuntimeOther`, 1054 `InvalidClusterSize`.
- `hipErrorInvalidClusterSize` is 1054 on HIP but `cudaErrorInvalidClusterSize` is 912: a wrapper
  that re-exports the HIP constant under the CUDA name changes its numeric value.
- `hipErrorNotReady`=600 (`HRA:168`) is returned by `hipEventQuery` and `hipStreamQuery` only.

### 8. Graphs

- Present with CUDA-like shape: capture modes `Global/ThreadLocal/Relaxed` = 0/1/2
  (`HRA:1890-1894`), instantiate flags 1/2/4/8 (`HRA:1925-1934`), `hipGraphInstantiateWithParams`
  (`HRA:9222`), `hipGraphUpload` (`HRA:9242`), `hipGraphExecUpdate` (`HRA:9315`), mem-alloc/free
  nodes (`HRA:9858-9883`), `hipUserObjectCreate/Retain/Release` (`HRA:9939-9960`),
  `hipGraphDebugDotPrint` (`HRA:9996`), programmatic dependency type (`HRA:2181-2182`).
- Absent from `HRA` (grep, 0 hits): `hipGraphConditionalHandleCreate`,
  `hipGraphAddConditionalNode`, `hipGraphSetConditional`, device-graph launch entry points,
  `hipGraphAddDependency` (singular; only `hipGraphAddDependencies`, `HRA:9041`),
  `hipGraphNodeGetParams`, `hipGraphGetId`.
- `hipStreamBatchMemOpParams.flushRemoteWrites` and `.memoryBarrier` are "Currently not supported
  on AMD" (`HRA:1166-1173`).

### 9. JIT options

`hipJitOption` (`HLT:31-70`) tracks `CU_jit_option` (`CH:1159-1513`) for 0..24, then:
PIC=25, MinCTAPerSM=26, MaxThreadsPerBlock=27, OverrideDirectiveValues=28, NumOptions=29,
IRtoISAOptExt=10000 — versus CUDA PIC=30, MinCTAPerSM=31, MaxThreadsPerBlock=32,
OverrideDirectiveValues=33, NumOptions=35. `hipJitInputType` 0..5 = `CUjitInputType` 0..5, plus
HIP-only LLVM bitcode 100..102 and SPIR-V 103 (`HLT:76-90`). Most `hipJitOption` members are
commented "CUDA Only" and, per §5, are ignored by `hipModuleLoadDataEx` on AMD anyway.

### 10. Profiler, peer access

- `hipProfilerStart`/`hipProfilerStop`: `HIP_DEPRECATED`, doc `@returns #hipErrorNotSupported`,
  "use roctracer/rocTX instead" (`HRA:7935-7951`). No `hipProfilerInitialize`.
- Peer access: `hipDeviceCanAccessPeer` / `hipDeviceEnablePeerAccess` / `DisablePeerAccess`
  (`HRA:6490-6530`); `hipIpcMemLazyEnablePeerAccess` 0x01 (`HRA:831`). `hipFlushGPUDirectRDMAWrites`
  exists but returns `hipErrorNotSupported` unless the device reports the option
  (`HRA:2540-2556`). Whether large-BAR/unified addressing is universal on this machine's GPUs:
  UNVERIFIED (query `hipDeviceProp_t::isLargeBar`, `HRA` field list).

# hipRTC vs NVRTC, CUDA kernel-source portability, and other AMD libraries

Feasibility note for an `import_as_cuda` module in `hiprc`. Read-only research, 2026-12-11.
Environment: ROCm/HIP **7.17.0** at `/opt/rocm` (`hiprtcVersion` -> 9.0, `/opt/rocm/lib/libhiprtc.so.7`),
NVIDIA CUDA **13** headers at `~/miniconda3/envs/torch/lib/python3.13/site-packages/nvidia/cu13/include/`
(abbreviated `cu13/include/` below), GPU present: AMD Radeon RX 9070 (`gfx1201`).
Method: header/doc reading plus a ctypes probe against `libhiprtc.so.7` / `libamdhip64.so`
(probe scripts were scratch files in `/tmp`, not kept). Anything not backed by a line number or a
probe result is marked **UNVERIFIED**.

## Executive summary

- API shape: hipRTC has the same create/destroy/compile/log/name-expression/version entry points
  with identical signatures; the only NVRTC functions without a hipRTC counterpart are the
  architecture queries (`nvrtcGetNumSupportedArchs`, `nvrtcGetSupportedArchs`), `nvrtcGetLTOIR*`,
  `nvrtcGetOptiXIR*`, the PCH functions, `nvrtcSetFlowCallback` and (Windows-only) `nvrtcGetTypeName`.
- hipRTC extras with no NVRTC counterpart: `hiprtcGetBitcode(Size)` and a link API
  (`hiprtcLinkCreate/AddData/AddFile/Complete/Destroy`).
- `nvrtcGetPTX*` and `nvrtcGetCUBIN*` both map onto the single `hiprtcGetCode(Size)`, which returned
  an **ELF code object** for `gfx90a`, `gfx942` and `gfx1201`; no SPIR-V path was seen, and
  `hiprtcGetLowLevelCode` does not exist here.
- Compile options are Clang options, not nvcc options: `--gpu-architecture=`, `-D`, `-I`, `-std=`,
  `-ffp-contract=` are accepted; `--fmad=true|false`, `--use_fast_math`, `--raw` are rejected.
- HIP defines are pre-set by the compiler: `__HIP_PLATFORM_AMD__`, `__HIP__`, `__HIP_DEVICE_COMPILE__`
  are defined; `__CUDACC__` and `__HIP_ROCCLR__` are not.
- Kernel lookup is by mangled name (`hipModuleGetFunction(module, "tmpl_kernel")` -> error 500);
  rstsr-cuda kernels are `extern "C"`, so that part needs no change. Its kernel text does use `__shfl_*_sync(__activemask(), ...)`, `__syncwarp()`, `warpSize`,
  `__umul[64]hi`, `__fadd_rn`/`__fmul_rn`, `__half`/`__nv_bfloat16` conversions and `atomicExch`.
- Probe-compile of those constructs through hipRTC: shuffles, `warpSize`, `__syncwarp`,
  `__syncthreads*`, `__umul*hi`, `__f*_rn`, libm, `atomicAdd(double)`, `printf`, `__ldg` compile
  unchanged; `__nv_bfloat16`, a 32-bit shuffle mask literal (`0xffffffffu`) and `cuda_fp16.h` /
  `cuda_bf16.h` includes do not.
- `--include-path=DIR` (NVRTC spelling, used by rstsr-cuda and cudarc) is mis-parsed by hipRTC
  (treated as `-include` of a file named `-path=DIR`); use `-I`.
- The main required changes for gfx targets are the architecture string, the cubin/PTX option
  list, the include-path spelling, the 32-bit mask literals, the bf16 type name and the include
  file names (Parts 1 and 3).

## Part 1 - hipRTC vs NVRTC API shape and semantics

### 1.1 Function-by-function mapping

hipRTC header: `/opt/rocm/include/hip/hiprtc.h` (H). NVRTC header: `cu13/include/nvrtc.h` (N).

| Purpose | NVRTC (N line) | hipRTC (H line) | Note |
| --- | --- | --- | --- |
| Error string | `nvrtcGetErrorString` | `hiprtcGetErrorString` (H 182) | H 177-180: returns the *name* of the error, else "Invalid HIPRTC error code" |
| Version | `nvrtcVersion` (N 98) | `hiprtcVersion` (H 198) | same signature; returns 9.0 here (probe) |
| Supported archs | `nvrtcGetNumSupportedArchs` (N 115), `nvrtcGetSupportedArchs` (N 132) | **none** | use `hipGetDeviceProperties`/`hipDeviceGetAttribute` instead |
| Program handle | `nvrtcProgram` (N 153) | `hiprtcProgram` (H 204) | both opaque `struct*` |
| Create | `nvrtcCreateProgram` (N 186) | `hiprtcCreateProgram` (H 256-258) | same 6-arg signature |
| Destroy | `nvrtcDestroyProgram` (N 205) | `hiprtcDestroyProgram` (H 270) | same |
| Compile | `nvrtcCompileProgram` (N 230) | `hiprtcCompileProgram` (H 234) | same; options are Clang options |
| PTX | `nvrtcGetPTXSize`/`nvrtcGetPTX` (N 250, 267) | `hiprtcGetCodeSize`/`hiprtcGetCode` (H 334, 323) | content is not PTX (1.3) |
| CUBIN | `nvrtcGetCUBINSize`/`nvrtcGetCUBIN` (N 286, 305) | `hiprtcGetCodeSize`/`hiprtcGetCode` | same pair as PTX |
| LTO IR | `nvrtcGetLTOIRSize`/`nvrtcGetLTOIR` (N 323, 341) | **none** | nearest: `-fgpu-rdc` + `hiprtcGetBitcode*` |
| OptiX IR | `nvrtcGetOptiXIRSize`/`nvrtcGetOptiXIR` (N 360, 378) | **none** | |
| Log | `nvrtcGetProgramLogSize`/`nvrtcGetProgramLog` (N 399, 416) | `hiprtcGetProgramLogSize`/`hiprtcGetProgramLog` (H 312, 301) | same |
| Name expression | `nvrtcAddNameExpression` (N 438), `nvrtcGetLoweredName` (N 466) | `hiprtcAddNameExpression` (H 218), `hiprtcGetLoweredName` (H 289-290) | same semantics (1.4) |
| Bitcode | **none** | `hiprtcGetBitcode`/`hiprtcGetBitcodeSize` (H 345, 357) | only with `-fgpu-rdc`; returned error 4 (`HIPRTC_ERROR_INVALID_INPUT` per H 39-55) otherwise (probe) |
| Link | **none** (NVRTC has no link API) | `hiprtcLinkCreate` (H 371), `hiprtcLinkAddFile` (H 392), `hiprtcLinkAddData` (H 416), `hiprtcLinkComplete` (H 435), `hiprtcLinkDestroy` (H 446) | links bitcode; output loaded with `hipModuleLoadData` |
| PCH | `nvrtcGetPCHHeapSize` (N 491), `nvrtcSetPCHHeapSize` (N 506), `nvrtcGetPCHCreateStatus` (N 535), `nvrtcGetPCHHeapSizeRequired` (N 553) | **none** | |
| Flow callback | `nvrtcSetFlowCallback` (N 591) | **none** | |
| Type name (Windows) | `nvrtcGetTypeName` (N 1129) | **none** | Windows only |
| Low-level code | n/a | `hiprtcGetLowLevelCode` **not declared** | not in H, not an exported symbol of `libhiprtc.so.7` |

Result/option enums: hipRTC reuses the CUDA-style enumerators (`hiprtcResult`, H 39-55;
`hiprtcJIT_option` -> `hipJitOption`, H 57-136; `hiprtcJITInputType`, H 142-163). Many option
constants are commented "CUDA Only" (H 63, 83-84, 87, 90-92) and the legacy input types "Cuda only"
(H 143-145); only `HIPRTC_JIT_INPUT_LLVM_BITCODE`, `..._LLVM_BUNDLED_BITCODE` and
`..._LLVM_ARCHIVES_OF_BUNDLED_BITCODE` are supported linker inputs
(https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_rtc.html, "Input Types").

### 1.2 Compile options

| Option | NVRTC | hipRTC (probe, `--gpu-architecture=gfx90a`) | Source |
| --- | --- | --- | --- |
| Target | `--gpu-architecture=compute_XX[f|a]` / `sm_XX[f|a]` (N 616-665), default `compute_75` (N 665) | `--gpu-architecture=gfx90a` / `gfx942` / `gfx1201` all compiled; accepted without value only when a GPU is present, otherwise compulsory | hip_rtc "HIPRTC specific options" |
| Alt. spelling | n/a | `--offload-arch=gfx90a` accepted (rc 0) | probe; doc: "equivalent to `--offload-arch`" |
| `-std` | `--std={c++03..c++20}` (N 857), default `c++17` (N 860) | `-std=c++17` and `--std=c++17` accepted (rc 0) | probe |
| `-D` / `-I` | N 823, 840 | accepted (rc 0) | probe |
| `--fmad` | N 752-757 | **rejected**: `error: unknown argument: '--fmad=true'` | probe |
| `--use_fast_math` | N 759-763 | **rejected**: `unknown argument` | probe |
| `-ffast-math`, `-ffp-contract=fast` | not NVRTC spellings | accepted (rc 0) | probe |
| `-default-device` | n/a (NVRTC: `--device-as-default-execution-space`, N 927) | accepted but "argument unused during compilation" | probe |
| `-fgpu-rdc` | n/a (`-rdc` N 674) | accepted; `hiprtcGetCode` then returns 0 bytes, use `hiprtcGetBitcode*` | probe; hip_rtc "Bitcode" |
| `-mcumode` | n/a | accepted; selects CU mode on RDNA (default WGP) | probe; hip_rtc "CU mode vs WGP mode" |
| `--raw` | n/a | **rejected**: `unknown argument` | probe |
| `-nocudalib`, `-x hip`, denormal flags, `-save-temps` | n/a | accepted (rc 0) | probe |

Pre-defined macros (probe, `#warning` test): `__HIP_PLATFORM_AMD__`, `__HIP__`,
`__HIP_DEVICE_COMPILE__` defined; `__CUDACC__` not defined; `__HIP_ROCCLR__` not defined by
hipRTC in this configuration. Note: `__HIP_ROCclr__` is normally set by the hip-clang driver
(https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_porting_guide.html, "HIP and CUDA
defines") - **UNVERIFIED** for the hipRTC path on other ROCm versions; not set here.

NVRTC-only options with no hipRTC equivalent: everything nvcc-specific in N 666-820
(`--ptxas-options`, `--maxrregcount`, `--ftz`, `--prec-sqrt`, `--prec-div`, `-dopt`, `-dlto`,
`--optix-ir`, ...), the PCH block (N 875-911), `--device-int128`, `--device-float128` (N 931-934).
Whether `--ftz`/`--prec-div`/`--prec-sqrt` equivalents exist as Clang flags in hipRTC: **UNVERIFIED**.
Full Clang option list: link "Supported Clang Options" -> `clang_options.md` in the same doc tree
(not fetched).

### 1.3 Output format of `hiprtcGetCode`

| Target | Observed first bytes | Format |
| --- | --- | --- |
| `gfx90a` | `7f 45 4c 46 02 01 01 40` | ELF64 code object (COFF) |
| `gfx942` | same | ELF64 code object |
| `gfx1201` (explicit and default device) | same | ELF64 code object; `readelf -n` shows `NT_AMDGPU_METADATA`, `amdhsa.target = gfx1201`, `"language":"OpenCL C"` |

So on ROCm 7.17 every family tested yields a native code object; `hiprtcGetCode` is the analogue of
`nvrtcGetCUBIN` only. The output is loadable by `hipModuleLoadData` (hip_rtc "Compilation APIs";
probe: load rc 0). SPIR-V for `gfx90a` and a change in ROCm 7.x: **UNVERIFIED** - not observed
here, and the page fetched has no statement about it. Bitcode is available only through
`-fgpu-rdc` + `hiprtcGetBitcode*` and is not loadable until linked (`hiprtcLinkComplete`, hip_rtc
"Linker APIs"). Bitcode/IR is only compatible with the ROCm version that produced it (hip_rtc
"Backward Compatibility of LLVM Bitcode/IR").

### 1.4 Kernel name mangling

- hipRTC mangles `__global__`, `__device__` and `__constant__` names; `hiprtcAddNameExpression`
  before compile and `hiprtcGetLoweredName` after compile map source expression to lowered name
  (hip_rtc "Lowered Names (Mangled Names)"; H 289-290).
- Probe (gfx1201): `extern "C" void kern_name` -> lowered `kern_name`; `void tmpl_kernel(const float*, float*)`
  -> `_Z11tmpl_kernelPKfPf`; `tk<float>` -> `_Z2tkIfEvPKT_PS0_`.
- `hipModuleGetFunction` lookup on the same code object: `kern_name` rc 0, `tmpl_kernel` **rc 500**,
  `tk<float>` **rc 500**, `tk` **rc 500**, mangled names rc 0. Plain-name lookup is **not tolerated**
  on ROCm 7.17.
- Tolerance on older ROCm versions: **UNVERIFIED**. `--raw` is not an hipRTC option here (rejected), so
  it plays no role; the doc example passes the plain name only because the kernel is `extern "C"`
  (hip_rtc "Compilation APIs").

## Part 2 - CUDA device-language constructs under HIP C++

Sources: `https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_porting_guide.html` (PG),
`.../how-to/hip_cpp_language_extensions.html` (LE, section "warpSize"), `.../how-to/kernel_language_cpp_support.html`
(CPP); headers under `/opt/rocm/include/hip/amd_detail/` (`amd_warp_functions.h` = WF,
`amd_warp_sync_functions.h` = WS, `amd_device_functions.h` = DF, `amd_hip_atomic.h` = AT,
`amd_hip_runtime.h` = RT, `hip_ldg.h` = LG). "Probe" = compiled with hipRTC 7.17 for `gfx1201`
and `gfx90a` through `libhiprtc.so.7`; rc 0 means the construct compiled, not that it was run.

| CUDA construct | HIP status | Evidence |
| --- | --- | --- |
| `__shfl_down_sync` / `_up_` / `__shfl_sync` / `_xor_` | **drop-in name, different mask type**: mask must be a 64-bit integer; `0xffffffffu` fails, `0xffffffffull` and `__activemask()` pass (probe, both archs) | WS 176-178, 187-189, 238-239, 264-265, 276-278, 286-288 (`static_assert ... sizeof(MaskT) == 8`) |
| `__activemask()` | drop-in; returns `unsigned long long`, defined as `__ballot(true)`; "always returns the exact active mask" | WF 133-136; probe rc 0 |
| `__ballot_sync(mask, pred)` | same name; returns `unsigned long long`, 64-bit mask required | WS 187-189; probe: `ull` mask rc 0 |
| `__syncwarp()` | drop-in; overloaded on mask (64-bit) | WS 167, 176-181; probe rc 0 |
| `warpSize` | drop-in name, **different value**: 64 on gfx9 (CDNA), 32 on gfx10+; not a compile-time constant since ROCm 7.0; code assuming 32 "only utilizes half of" a wave-64 device | WF 112-117 (`__builtin_amdgcn_wavefrontsize`); LE "warpSize" (lines 353-360 of the .rst); PG "warpSize" |
| `__syncthreads`, `_count`, `_and`, `_or` | drop-in | DF 720, 724, 728, 732; probe rc 0 for `_count`, `_and` |
| `__threadfence`, `__threadfence_block` | drop-in | probe rc 0; PG lists `__HIP_ARCH_HAS_THREAD_FENCE_SYSTEM__` |
| `__ldg` | drop-in name; plain dereference (no cache hint) | LG 14-73 |
| `__umulhi`, `__umul64hi` | drop-in | DF 237-239, 306, 320; probe rc 0 |
| `__fadd_rn`, `__fmul_rn`, `__dadd_rn`, `__dmul_rn` (float, double, `__half` args) | drop-in | probe rc 0 |
| `__fdiv_rn`, `__frcp_rn`, `__fsqrt_rn` | drop-in (rc 0 up to the first error) | probe |
| `__drsqrt_rn` | **none** | probe: `use of undeclared identifier '__drsqrt_rn'` |
| `fmaf`, `fma` | drop-in | probe rc 0 |
| `__expf`, `__sinf`, `__cosf`, `__logf`, `rsqrtf`, `__fdividef`, `__powf`, `__log2f`, `__log10f`, `__tanf` | names exist (probe rc 0); **accuracy/speed vs NVIDIA's versions UNVERIFIED** | probe |
| `sqrtf`, `expf`, `sinhf`, `atan2f`, `hypotf`, `log1pf`, `cbrtf`, `nanf`, `isfinite`, and double counterparts | drop-in, no header needed in hipRTC | probe rc 0; hip_rtc "HIP header support" |
| `std::sqrt`, `std::exp`, `std::complex` | **none** in hipRTC: device code uses the `__hip_internal` namespace, not `std` | probe: `no member named 'sqrt' in namespace 'std'`, `no member named 'complex' in namespace 'std'`; hip_rtc "Programming for HIP runtime compiler (RTC)" note |
| `__half`, `__half2`, `__float2half`, `__half2float`, `__floats2half2_rn`, `__low2float` | drop-in **only via `#include <hip/hip_fp16.h>`**; `cuda_fp16.h` is not on the HIP include path | probe; `find /opt/rocm -name cuda_fp16.h` -> none |
| `__half` arithmetic operators (`h*h + h`) | drop-in | probe rc 0 |
| `hmax`, `hexp`, `hsqrt` | **not all available** | probe: `use of undeclared identifier 'hmax'` (combined test with `hexp`) |
| `__nv_bfloat16` | **renamed**: `__hip_bfloat16` | probe: `unknown type name '__nv_bfloat16'; did you mean '__hip_bfloat16'?` |
| `__float2bfloat16`, `__bfloat162float` | drop-in names (return/take `__hip_bfloat16`), via `hip/hip_bf16.h` | probe rc 0 |
| `atomicAdd(float*)`, `(double*)`, `(unsigned long long*)`, `atomicMax`, `atomicCAS`, `atomicExch` | drop-in | AT 183, 195, 216; probe rc 0 |
| `atomicAdd(__half*)`, `(__half2*)` | drop-in | probe rc 0 |
| `atomicAdd(__nv_bfloat16*)`, `(__nv_bfloat162*)` | needs rename to `__hip_bfloat16[2]` | probe: fails on the type name only |
| `__shared__` (static and `extern __shared__`) | drop-in | probe rc 0 |
| `__launch_bounds__(maxThreads, minBlocks)` | drop-in name, **different 2nd-parameter meaning**: second arg is min warps per execution unit (`amdgpu_waves_per_eu`), not min blocks per multiprocessor; must be on the function, not in the body | RT 143-151; PG "Porting from CUDA __launch_bounds__"; probe |
| `--maxrregcount` | **none** | PG "maxregcount" |
| `printf` | drop-in | CPP "printf"; probe rc 0 |
| cooperative groups (`cooperative_groups.h`) | needs `#include <hip/hip_cooperative_groups.h>` | probe: `'cooperative_groups.h' file not found`; PG "Scanning CUDA source..." mapping lines 125, 146 |
| dynamic parallelism | feature-gated: `__HIP_ARCH_HAS_DYNAMIC_PARALLEL__` / `hasDynamicParallelism` | PG "Feature macros and properties"; runtime support on a given target **UNVERIFIED** |
| `__int128` | drop-in | probe rc 0 |
| Exceptions, `std::function` | **none** in device code | CPP "Exception handling", "C++11 support" |
| C++14 / C++17 / C++20 | language features all (C++14, C++17) / mostly (C++20, no coroutines) supported | CPP "C++14 support", "C++17 support", "C++20 support" |

## Part 3 - what rstsr-cuda actually uses

Consumer: `/home/a/rstsr_pack/rstsr/crates-device/rstsr-cuda/src/` at rstsr commit `03c3af30`
(2026-12-10). Kernel text lives in Rust string literals in `kernels/*.rs`, `kernels_ops.rs`,
`kernel.rs` and the header `kernels/rstsr_complex.cuh`. Line numbers are the Rust lines.

### 3.1 CUDA-specific constructs in the kernel text

| Construct | Where used (file:line) | HIP C++ status | Source |
| --- | --- | --- | --- |
| `__shfl_down_sync` | `kernels/reduce.rs:17,101,118`; `reduce_arg.rs:12,193-194,216-217,281-282`; `reduce_pair.rs:134,274`; `reduce_unary.rs:105,112,312,416`; `reduce_plan.rs:37`; `scan.rs` (`_up_`) 126, 129; `isclose.rs:32`; `rstsr_complex.cuh:137-138` | drop-in; 64-bit mask required | WS 238-239; probe |
| `__shfl_sync` | `kernels/reduce_plan.rs:190` with mask `0xffffffffu` | **needs change**: mask literal must be `ull` | probe; WS 276-278 |
| `__shfl_down_sync(0xffffffffu, ...)` | `kernels/isclose.rs:32` | **needs change**: same | probe |
| `__activemask()` as mask | `reduce.rs:47,95,101,118`; `reduce_arg.rs:193-194,216-217`; `reduce_pair.rs:214-234`; `reduce_unary.rs:381-401` | drop-in | WF 136 |
| `__syncwarp()` | `reduce.rs:49,93,98`; `reduce_arg.rs:189`; `reduce_pair.rs:211`; `reduce_unary.rs:380,382`; `isclose.rs:29` | drop-in | WS 167 |
| `warpSize` | `reduce.rs:24,61,90-99`; `reduce_arg.rs:190`; `reduce_pair.rs:52,212`; `reduce_plan.rs:185`; `reduce_unary.rs:65,383`; `isclose.rs:20,30-33` | drop-in; value is 64 on gfx9 - see 3.3 | WF 112-117 |
| `__syncthreads()` | `reduce.rs:112`; `reduce_arg.rs:204`; `reduce_pair.rs:227`; `reduce_plan.rs:59`; `reduce_unary.rs:396`; `scan.rs:118-155,274`; `transpose.rs:42`; `elementwise.rs:1053` | drop-in | DF 720 |
| `__shared__` (static only; no `extern __shared__`) | `reduce.rs:108`; `reduce_arg.rs:200`; `reduce_pair.rs:222-223`; `reduce_unary.rs:392`; `scan.rs:110-111`; `transpose.rs:33,157`; `elementwise.rs:1044` | drop-in | probe |
| `__umulhi`, `__umul64hi` | `kernels/plan.rs:73,228`; `elementwise.rs:25,36,58` | drop-in | DF 237-239, 320 |
| `__fadd_rn`, `__fmul_rn` (float args) | `kernels_ops.rs:418,428,434,506`; `__dadd_rn`/`__dmul_rn` at `kernels_ops.rs` (`"double"` branch, same block) | drop-in | probe |
| `__half`, `__half2float`, `__float2half` | `kernels/exprs.rs:18,26,35,283,385-395`; `kernels_ops.rs:213,234,240,425-428`; type name in `exprs.rs:18` | drop-in with `hip/hip_fp16.h` | probe |
| `__nv_bfloat16`, `__bfloat162float`, `__float2bfloat16` | `kernels/exprs.rs:18,27,36,284`; `kernels_ops.rs:214,235,241,431-434` | type **renamed** `__hip_bfloat16`; conversion functions keep their names | probe |
| `#include <cuda_fp16.h>`, `<cuda_bf16.h>` | `kernel.rs:97,228,246` (include dirs located by `cuda_fp16.h` at `kernel.rs:230-252`) | **needs change**: files absent; `hip/hip_fp16.h`, `hip/hip_bf16.h` | probe; `find /opt/rocm` |
| `atomicExch` | `kernels/poison.rs:24` | drop-in | probe |
| `rsqrt`, `sqrtf`, `expf` ... (libm, no `__` fast intrinsics) | `kernels/rstsr_complex.cuh:26-27` and the rest of the `rstsr_r*` overload block | drop-in | probe |
| `nanf`, `isnan`, `isfinite` | `kernel.rs:100-131`; `kernels/exprs.rs:167-168`; `rstsr_complex.cuh` | drop-in | probe |
| `__restrict__` | `kernels/adv_index.rs` (6 uses), `reduce*.rs`, `scan.rs` | drop-in **UNVERIFIED** (not compiled in the probe; standard Clang attribute) | - |
| Not used | `__ldg`, `__ballot_sync`, `__syncthreads_count/and/or`, `__launch_bounds__`, cooperative groups, `extern __shared__`, atomics on f16/bf16/f64, `printf`, dynamic parallelism, fast-math intrinsics (`__expf`, `__fdividef`, ...), `std::` | - | grep over all kernel-text files |

`rstsr_complex.cuh:136` wraps the shuffle as
`rstsr_cshfl_down(unsigned mask, rstsr_complex<T> v, unsigned off)`; the `unsigned` parameter is
fine only because every caller passes `__activemask()` (`reduce_pair.rs:135,275`, `reduce_unary.rs:313,417`),
which converts to the 64-bit mask. Passing a `0xffffffffu` literal through that parameter would fail.

### 3.2 Architecture and output-format selection (what must change for gfx)

| Step | Current behaviour | Where |
| --- | --- | --- |
| Device arch | `compute_capability_f()` -> `10*major + minor`; `KernelArch::Cubin(n)` -> `sm_{n}`, `Ptx(n)` -> `compute_{n}` | `kernel.rs:300-304`, `610-614`; `registry.rs:81-83` |
| NVRTC support query | `nvrtcGetNumSupportedArchs` / `nvrtcGetSupportedArchs` | `kernel/compile.rs:26-40` |
| Resolution | `auto` -> native CUBIN if NVRTC supports it, else PTX of the highest NVRTC arch; `cubin` / `ptx` / `sm_XY` / `compute_XY` via `RSTSR_CUDA_ARCH` | `kernel.rs:327-440` |
| Options | `--std=c++17`, `--include-path=<dir>` per dir, optional `--fmad=false` (`RSTSR_CUDA_STRICT_FP=1`), `-lineinfo` in debug | `kernel.rs:269-279` |
| CUBIN path | raw `nvrtcCreateProgram`/`nvrtcCompileProgram`/`nvrtcGetCUBINSize`/`nvrtcGetCUBIN` | `kernel/compile.rs:57-79` |
| PTX path | `cudarc::nvrtc::compile_ptx_with_opts` with `CompileOptions { arch, options }` (cudarc `src/nvrtc/safe.rs:116-122`, 276-277) | `kernel.rs:568-572` |
| Cache | disk file `k_<hash>.{cubin|ptx}`, hash includes source, options, arch, `nvrtc_version()` | `kernel.rs:189-197`, 542-545, 313-316 |
| Kernel lookup | all `__global__` definitions in the kernel text are `extern "C"` (grep: every `__global__` line outside tests carries `extern "C"`) | `kernels/*.rs`, `kernels_ops.rs` |

Required changes for gfx targets (derived from Parts 1-2; none implemented here):

1. Arch string: `sm_NN`/`compute_NN` has no gfx equivalent; use `--gpu-architecture=<gcnArch>`
   (or no arch option on a machine with a GPU, hip_rtc "HIPRTC specific options"). The
   `10*major+minor` number, the `nvrtcGetSupportedArchs` call and the "cap to highest arch, emit PTX"
   fallback have no hipRTC counterpart.
2. Options: `--include-path=` -> `-I`; `--fmad=false` -> `-ffp-contract=off` (accepted, rc 0; its
   numerical effect **UNVERIFIED**); `--std=c++17` accepted; `-lineinfo` accepted with the warning
   "'linker' input unused when '-c' is present"; `-rdc=true` and `--dopt=on` rejected (probe).
3. Artifact: there is no PTX path; `hiprtcGetCode` returns an ELF code object for every target, so
   the `Ptx` variant, the driver-JIT path and the `.ptx` cache files have no analogue.
4. Source text: include `hip/hip_fp16.h` / `hip/hip_bf16.h`, rename `__nv_bfloat16` ->
   `__hip_bfloat16`, change `0xffffffffu` masks to `0xffffffffull`.
5. Kernel lookup needs no change because kernels are `extern "C"` (Part 1.4).

### 3.3 Semantic caveat for gfx90a / gfx94x (CDNA)

`warpSize` is 64 on gfx9 (LE "warpSize"). rstsr-cuda's reduction tree treats `warpSize` correctly as a
runtime value (`reduce.rs:24-27, 61, 90-99`), but `kernels/isclose.rs:20` fixes `BLOCK: u32 = 32`
with the comment "assumes `blockDim.x == warpSize`", and the trees split at `@LANES@ > 32`
(`reduce.rs:26, 61, 108`; `reduce_unary.rs:65`). On a wave-64 device such a block is half a
wavefront; whether the results stay correct there is **UNVERIFIED** (no gfx9 device available).

## Part 4 - other AMD libraries: do they keep CUDA names?

Declaration-level comparison only. `cu13/include/` = `~/miniconda3/envs/torch/lib/python3.13/site-packages/nvidia/cu13/include/`;
"NVIDIA nccl" = `.../nvidia/nccl/include/nccl.h` (NCCL 2.30, `NCCL_VERSION_CODE 23007`, line 25).

| Library | Verdict | Same names | Renamed | Different shape / missing |
| --- | --- | --- | --- | --- |
| RCCL (`/opt/rocm/include/rccl/rccl.h`, 2.32.3) vs NCCL | **same names, superset** | all 105 NCCL functions (`ncclResult_t ncclXxx(`) are present in RCCL; types `ncclComm_t`, `ncclUniqueId`, `ncclResult_t` | none (`/opt/rocm/include/nccl.h` is byte-identical to `rccl/rccl.h`) | RCCL adds 27: `ncclAllToAll[v]`, `ncclAllToAllv`, `ncclAllReduceWithBias`, `nccl*Config` collectives, `ncclCommDump`, `ncclSetEncryption` + `pnccl*` twins (`rccl.h:447-449`); `ncclConfig_t` is `ncclConfig_v23100` (`rccl.h:122`) vs `ncclConfig_v23000` in NCCL - a longer struct |
| hipRAND (`/opt/rocm/include/hiprand/hiprand.h`) vs cuRAND (`cu13/include/curand.h`) | **renamed** (`cu` -> `hip` prefix), types too (`hiprandGenerator_t`, `hiprandStatus_t`, `hiprandRngType_t`) | function names otherwise identical: `CreateGenerator`, `DestroyGenerator`, `Generate`, `GenerateUniform[Double]`, `GenerateNormal[Double]`, `GenerateLogNormal[Double]`, `GeneratePoisson`, `GenerateSeeds`, `GenerateLongLong`, `SetStream`, `SetPseudoRandomGeneratorSeed`, `SetGeneratorOffset`, `SetGeneratorOrdering`, `SetQuasiRandomGeneratorDimensions`, `GetDirectionVectors32/64`, `GetScrambleConstants32/64`, `GetVersion`, `CreateGeneratorHost`, `CreatePoissonDistribution`, `DestroyDistribution` (`hiprand.h:224-703`) | whole prefix | hipRAND extras: `hiprandGenerateChar`, `hiprandGenerateShort`, `hiprandGenerate{Uniform,Normal,LogNormal}Half` (`hiprand.h:317,338,437,505,574`); cuRAND-only: `curandGenerateBinomial[Method]`, `curandGeneratePoissonMethod`, `curandGetProperty`. The header contains no `curand` spelling (0 matches) |
| hipFFT (`/opt/rocm/include/hipfft/hipfft.h`) vs cuFFT (`cu13/include/cufft.h`) | **renamed** (`cu` -> `hip`) | all 35 cuFFT functions of `cufft.h:154-331` have an `hipfftXxx` twin with the same rest of the name (Plan1d/2d/3d/Many, MakePlan*, GetSize*, Estimate*, Exec{C2C,R2C,C2R,Z2Z,D2Z,Z2D}, Create, Destroy, SetStream, SetWorkArea, SetAutoAllocation, GetVersion, GetProperty, `*Many64`, `XtSetWorkArea`) | prefix; enums `HIPFFT_R2C`, `HIPFFT_C2R`, ... (`hipfft.h:117-131`), `hipfftResult` (78), `hipfftType` (131) | cuFFT-only: `cufftSetPlanPropertyInt64`, `cufftGetPlanPropertyInt64`, `cufftResetPlanProperty` (`cufft.h:323-331`); hipFFT extras: `hipfftExtPlanScaleFactor`, `hipfftSetCompatibilityMode`; `hipfftHandle` is `int` only `#ifdef __HIP_PLATFORM_NVIDIA__`, else `struct hipfftHandle_t*`, `hipfft.h:147-150`) |
| ROCTX (`/opt/rocm/include/rocprofiler-sdk-roctx/roctx.h`) vs NVTX (cudarc `src/nvtx/sys/mod.rs:14-703`) | **renamed and reduced** | concept twins only: `roctxMark[A]` <-> `nvtxMark[A]` (`roctx.h:93`), `roctxRangePushA`/`roctxRangePop` <-> `nvtxRangePushA`/`nvtxRangePop` (121, 134), `roctxRangeStartA`/`roctxRangeStop` <-> `nvtxRangeStartA`/`nvtxRangeEnd` (147, 155), `roctxNameOsThread` <-> `nvtxNameOsThreadA` (224) | `nvtx` -> `roctx`; id type `roctx_range_id_t` = `uint64_t` (`rocprofiler-sdk-roctx/types.h:47`) vs `nvtxRangeId_t` = `u64`; return types match too (`roctx.h:120-147`) | no NVTX-equivalent for: domains (`nvtxDomain*`), `nvtxEventAttributes_t`/`*Ex`/payload, `*W` wide entry points, `nvtxNameCuda*`/`nvtxNameCu*`, registered strings, resources, categories; ROCTX extras: `roctxNameHipDevice`, `roctxNameHipStream`, `roctxNameHsaAgent`, `roctxGetThreadId`, `roctxProfilerPause/Resume` (`roctx.h:181-291`) |

`/opt/rocm/include/hip/amd_detail/hip_prof_str.h` is not an NVTX analogue: it is the HIP API-trace
table (`HIP_API_ID_hipProfilerStart = 183` at line 205, name strings at 962-963); `hipProfilerStart`
itself is deprecated "use roctracer/rocTX instead" (`hip_runtime_api.h:7938-7948`).

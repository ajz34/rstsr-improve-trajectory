---
name: hiprc-import-as-cuda-feasibility
description: 2026-12-11 feasibility of a hiprc module aliasing cudarc names — verdict (yes, generator + adapters), coverage numbers, the 12 residual rstsr-cuda errors and where the record lives
metadata:
  type: reference
---

Study record: `rstsr-improve-trajectory/2026-12-11-hiprc-import-as-cuda/`
(README, prototype patch, rstsr-cuda port sketch, evidence, `notes/`).

Verdict: cudarc names can be mapped onto hiprc with `use … as …` only in part —
- FFI tier: 3441 public cudarc `sys` items (cudarc 0.19.10 `cuda-13040` vs hiprc
  `rocm-10020`): 74 % have a hiprc counterpart, 69 % are drop-in aliases. Best
  `cusparse` 92 %, `cublas` 83 %; worst `cublaslt` 40 %, `driver` 51 % (CUDA
  12.4+/13-only entry points). `nvtx`/`cupti` are different APIs.
- safe tier: 164/197 `driver` methods, 20/20 structs identical under `Cuda*→Hip*`.
- result tier: 35/92 `driver` functions identical; the rest need adapters.
- Prototype (6.2k lines, 5.7k generated) compiles in hiprc; `rstsr-cuda` compiles
  with 12 errors unchanged, 0 after a 9-file sketch; a cudarc-shaped smoke binary
  ran on the RX 9070 (hipRTC compile, launch, cublas/cusolver handles).
- The module must live **inside hiprc** (inherent impls: variant consts,
  `.result()`, raw accessors). Residual work is consumer-side or hiprc API
  decisions: `hipDeviceptr_t = *mut c_void` vs cudarc `u64` (6 rstsr sites),
  `new_event(Option<u32>)` vs flag enum (2), missing `cusolverDnXgesvd` /
  `cublasLtMatmulAlgoCheck`, descriptors-by-pointer, no PTX-JIT error code,
  `dlsym` by CUDA symbol names (not redirectable by Rust aliases).
- Device-pointer translation, measured 2026-12-12 (rstsr-cuda, no source
  change): plain pointer alias 7 sites; integer `CUdeviceptr` alone 6 sites
  (no gain, the sites move to hiprc's safe-tier boundaries); integer alias plus
  cudarc-shaped `DevicePtr`/`DevicePtrMut` traits with blanket impls over
  hiprc's 2 sites (inherent `leak`/`upgrade_device_ptr` stay pointer-typed).
  Scale of the type: 57 hiprc `hip::sys` functions and 13 structs, 82 cudarc
  functions and 19 structs; evidence in `evidence/deviceptr-translation-*`.

# DTK 26.10 × hiprc compatibility report

Status: **evaluation only — no hiprc code changed.**
Subject: `hiprc` `main` at `ddd08c2` (2026-12-10).
Author: agent session, 2026-12-10.

The question was whether hiprc can grow a DTK line analogous to
`rocm-10020`, for example `dtk-26040` or `dtk-26100`, and how much of DTK is
"just another ROCm version". The short answer is: it is a **toolkit fork**,
not another ROCm version, but its HIP ABI is close enough that a bounded port
is realistic. This report records what was measured, what breaks, and the
design options.

## 1. What DTK 26.10 actually is

DTK (DCU Toolkit) is Hygon's software stack for DCU accelerators. It presents
a HIP/ROCm-compatible API, but the package is a Hygon repackaging with its own
runtime and a mixture of upstream library versions. The 26.10 release note
describes it as a **ROCm 7.2 and CUDA 12.9 adaptation**, with DCU-specific
optimizations for the BW series and support for Z100/K100/K100_AI
([release note](http://mp.weixin.qq.com/s?__biz=MzYyMzU4OTQwNg==&mid=2247484313&idx=1&sn=2be12f4f4ce4fd39506b4e31803be31f)).
Hygon's install manual (the 25.04.3 example) explains the version scheme: the
`YY.MM` prefix is the release year/month, not a ROCm version
([install manual](https://download.sourcefind.cn:65024/file/1/DTK-25.04.3/Document/DTK%2025.04.3%20%E5%BC%80%E5%8F%91%E7%8E%AF%E5%A2%83%E5%AE%89%E8%A3%85%E9%83%A8%E7%BD%B2%E6%89%8B%E5%86%8C.pdf)).

Measured identity of the local package
(`/home/a/dtk/dtk-26.10/dtk-26.10`, from
`DTK-26.10-Ubuntu24.04-x86_64.tar.gz`, 3.5 GB compressed / 16 GB unpacked):

| marker | value |
| --- | --- |
| `.dtk_version` | `DTK-26.10-release` |
| `.info/rocm_version` | `26.10` |
| `.info/version-dev`, `version-libs`, `version-utils` | `26.10` |
| `include/hip/hip_version.h` | HIP `7.2.26365`, githash `0599bcb4`, git branch `dtk-26.04.2` |
| `include/rocm-core/rocm_version.h` | ROCm `7.2.3` |
| `hipconfig --version` | `7.2.26365` (no trailing newline) |
| `hipconfig --path` | `<DTK>/hip` |
| `hipconfig --rocmpath` | `<DTK>` |

The public download mirror (checked 2026-12-10) lists `DTK-26.04/` and
`DTK-26.04.1/`, but not `DTK-26.04.2/` in the DTK tree; a direct request for
that directory returns `no such file or directory`. The `dtk-26.04.2` string
is a source branch, not a public full-toolkit release. The separate
`compiler/` tree does publish packages labelled
`DTK-26.04.2-DCC_26.04` and `DTK-26.04.2-DCC_26.06`; those are DCC compiler
packages, and a 130 MiB prefix of the DCC 26.06 tarball shows HIP
`6.3.26332` (githash `9b6a210c`), not the `7.2.26365` HIP of DTK 26.10.

The HIP runtime is a fork: the package version is 26.10, the HIP branch says
26.04.2, and the HIP patch number is 26365 (ROCm 7.2.4's own HIP is 7.2.53211).
The githash `0599bcb4` does not resolve in public ROCm repositories, while
the official 7.2.3/7.2.4 hashes `c2d9476115`/`97f5574fe2` resolve in
`ROCm/rocm-systems`. The rocm-core build hash `18d184d` is also non-public.
This is a Hygon-built fork, not an official 7.2.3 build; the API additions,
including the `_spt` and green-context functions, are a Hygon/backport
surface not present in ROCm 7.2.4.

### 1.1 Library versions are mixed

The HIP runtime tracks ROCm 7.2, but the math libraries do not all do so:

| component | DTK 26.10 | ROCm 7.2.4 |
| --- | ---: | ---: |
| HIP | 7.2.26365 | 7.2.53211 |
| hipBLAS | 3.2.0 | 3.2.0 |
| hipBLASLt | 0.10.0 | 1.2.2 |
| hipFFT | 1.0.22 | 1.0.22 |
| hipRAND | 3.1.0 | 3.1.0 |
| hipSOLVER | 1.6.0 | 3.2.0 |
| hipSPARSE | 4.2.0 | 4.2.0 |
| rocBLAS | 5.2.0 | 5.2.0 |
| rocSOLVER | 3.20.0 | 3.32.0 |
| MIOpen | 2.19.0 | 3.5.1 |
| RCCL | 2.27.7 | 2.27.7 |
| rocRAND | 4.2.0 | 4.2.0 |

So "DTK 26.10 ≈ ROCm 7.2.4" is true for the HIP ABI node and for the
BLAS/FFT/SPARSE/RAND headers, and false for hipBLASLt, hipSOLVER,
rocSOLVER, and MIOpen. This is the central reason a plain
`dtk-26100 = ["rocm-07020"]` alias is not a real support story.

### 1.2 Layout

The tarball installs a single prefix (normally `/opt/dtk`; the extracted
tree here is not at `/opt/dtk`, so its embedded `RUNPATH` does not help) and
requires `env.sh`:

- `$DTK/lib` — all public libraries and unversioned symlinks;
- `$DTK/hip/lib` — HIP runtime (`libamdhip64.so`, `libhiprtc.so`) only;
- `$DTK/hip/include` — HIP headers; `$DTK/include` has symlinks to the
  per-component include trees;
- `$DTK/.hyhal`, `$DTK/dcc`, `$DTK/hsa` — driver/runtime/compiler support
  libraries that the math libraries need at load time;
- `$DTK/env.sh` sets `ROCM_PATH=$DTKROOT`, `HIP_PATH=$DTKROOT/hip`, and the
  `LD_LIBRARY_PATH` entries for `lib`, `hip/lib`, `.hyhal`, `dcc`, etc.

`libgalaxyhip.so.5.2.26365...` is the real HIP runtime; `libamdhip64.so` and
`libhiprtc.so` are symlinks to it. `libgalaxyhip.so`'s SONAME is
`libgalaxyhip.so.5`, and its `RUNPATH` is `/opt/dtk/lib:/opt/dtk/lib64:/opt/hyhal/lib`.
The HIP symbols are versioned with a single `HIP` version, **not** with
upstream `hip_7.2`/`hip_10.1` ELF nodes:

```
00000000002313f0 g DF .text ... HIP hipGetDeviceProperties
0000000000232ec0 g DF .text ... HIP hipGetDeviceProperties_v2
```

That matters for hiprc's design: the `rocm-*` features are named after the
HIP ELF ABI nodes. DTK has no such nodes, so a `dtk-*` feature would be a
**toolkit version**, not an ABI node.

### 1.3 Module availability

Present in DTK: `hip`, `hiprtc`, `hipblas`, `hipblaslt`, `hipfft`,
`hiprand`, `hipsolver`, `hipsparse`, `rocblas`, `rocsolver`, `miopen`,
`rccl`, `roctx` (under `roctracer/include/roctx.h`).

Absent: `hiptensor`, `hipfile`, `hipsparselt`, `rocprofiler-sdk`, and the
`hipblas-common` headers. `hipdnn`, `hipcomp`, `hipcub`, `hipdnn`,
`rocprofiler` (old), and other ROCm projects are also in the package but are
not hiprc modules.

## 2. How the evaluation was done

No DCU is installed. The evaluation therefore used three independent checks:

1. **Header ingest + bindgen.** The DTK `include/` tree was exposed as a
   header snapshot through a one-line manifest
   (`7.2.4<TAB>/home/a/dtk/dtk-26.10/dtk-26.10/include`) in
   `/home/a/dtk/hiprc-dtk-headers/`. The generator was run module by module.
   The label `7.2.4` is a trick to reuse the existing `rocm-07020` feature
   gates; it is not a proposed mapping.
2. **Compile the real hiprc code against the DTK-generated `sys` layers.**
   A scratch copy of hiprc at `/home/a/dtk/hiprc-dtk-eval` was used; the real
   checkout was not touched. Two generator reuse entries and two
   compile-only shims were needed (Section 4).
3. **Symbol and runtime probes.** `nm -D` compared declared functions with
   the exports of DTK libraries; a Python `ctypes` probe loaded every library
   and called `hipInit`/`hipGetDeviceCount`; `readelf`/`objdump` checked
   SONAMEs, `RUNPATH`, and symbol versions.

The local ROCm 10.2 installation was never used as the DTK runtime. The DTK
libraries were loaded with an `env.sh`-shaped `LD_LIBRARY_PATH`.

## 3. Header and API differences

### 3.1 Generated-binding volume

Raw bindgen output for each DTK module versus the existing ROCm 7.2.4
snapshot (same generator, same flags except the include root):

| module | DTK lines | ROCm lines | diff lines | DTK `fn` | ROCm `fn` | only DTK | only ROCm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hip | 8530 | 6802 | 4458 | 768 | 581 | 191 | 4 |
| hiprtc | 200 | 189 | 20 | 19 | 18 | 1 | 0 |
| hipblas | 18665 | 17693 | 1055 | 1254 | 1194 | 60 | 0 |
| hipblaslt | 650 | 449 | 362 | 36 | 24 | 12 | 0 |
| hipfft | 817 | 727 | 133 | 60 | 53 | 7 | 0 |
| hiprand | 282 | 282 | 0 | 30 | 30 | 0 | 0 |
| hipsolver | 11722 | 7501 | 5857 | 805 | 531 | 274 | 0 |
| hipsparse | 8173 | 7910 | 381 | 566 | 549 | 17 | 0 |
| rocblas | 18611 | 17856 | 852 | 1243 | 1206 | 37 | 0 |
| rocsolver | 13851 | 13603 | 339 | 927 | 913 | 14 | 0 |
| miopen | 2954 | 2772 | 810 | 228 | 222 | 18 | 12 |
| rccl | 419 | 419 | 0 | 42 | 42 | 0 | 0 |
| roctx | 24 | 24 | 0 | 7 | 7 | 0 | 0 |

The `fn` counts include bindgen bitfield accessors and type methods; the
per-module API-name lists are in [data/api-diff.md](data/api-diff.md).
`hiprand`, `rccl`, and `roctx` are byte-for-byte identical.

### 3.2 HIP

DTK's HIP is a near-superset of ROCm 7.2.4, with two different ABI shapes:

- **Device properties.** DTK declares the legacy `hipDeviceProp_t`
  (55 fields) and `hipDeviceProp_t_v2` (108 fields), with
  `hipGetDeviceProperties` and `hipGetDeviceProperties_v2`. ROCm 7.2.4's
  modern names are `hipDeviceProp_tR0600` (107 fields) and
  `hipGetDevicePropertiesR0600`; DTK does **not** export the `R0600` names.
  `hipDeviceProp_t_v2` is the 107-field layout with a trailing `int gcnArch`
  field appended, so the common prefix has the same layout, but the struct is
  8 bytes larger in C (1480 vs 1472 bytes). A caller must allocate the DTK
  size.
- **API extension.** 183 `hip*` functions exist only in DTK (191 raw `fn`
  items including bitfield helpers). 78 are `_spt` variants (e.g.
  `hipMallocAsync_spt`, `hipMemcpyHtoDAsync_spt`, `hipLaunchKernelEx_spt`),
  plus green-context/dev-resource APIs (`hipGreenCtx*`, `hipCtxFromGreenCtx`,
  `hipDevResource*`), `hipGetGalaxyVersion`, `hipDeviceGetAttribute_v2`,
  `hipChooseDevice_v2`, surface/texture helpers, and `hasDp4x` bitfields.
  These are the DCU/backport API surface hiprc currently does not expose.
- **API removals.** Only four ROCm 7.2.4 names are absent:
  `hipChooseDeviceR0600`, `hipGetDevicePropertiesR0600`,
  `hipOccupancyAvailableDynamicSMemPerBlock`, and
  `hipTexRefGetMipMappedArray` (DTK has the differently capitalised
  `hipTexRefGetMipmappedArray`).
- **Signedness.** `hipCtxGetApiVersion` takes `int*` in DTK and `unsigned
  int*` in ROCm 7.2.4. This is ABI-equivalent but trips hiprc's
  shape-regression test.
- **Struct differences.** Besides the device-properties pair:
  `HIP_MEMCPY3D.srcXInBytes` is `unsigned int` in DTK and `size_t` in ROCm;
  `textureReference` has two extra fields; `hipArray` is transparent in DTK;
  `hipLaunchAttribute_st`/`hipPointerAttribute_t` differ only in how bindgen
  renders unions/padding. Most of these are not used by hiprc's hand-written
  code, but they are real ABI differences for raw `sys` users.
- **Symbols.** DTK's headers expose 678 `hip*` API functions (768 raw `fn`
  items including bitfield helpers); the library exports all but 16, all
  OpenGL/graphics/surface helpers or the inline `hip_impl_hip_init`:
  `hipCreateSurfaceObject`, `hipDestroySurfaceObject`, `hipGLGetDevices`,
  `hipGraphicsGLRegisterBuffer`, `hipGraphicsGLRegisterImage`,
  `hipGraphicsMapResources`, `hipGraphicsMapResources_spt`,
  `hipGraphicsResourceGetMappedPointer`, `hipGraphicsSubResourceGetMappedArray`,
  `hipGraphicsUnmapResources`, `hipGraphicsUnmapResources_spt`,
  `hipGraphicsUnregisterResource`, `hipSurfObjectCreate`,
  `hipSurfObjectDestroy`, `hipSurfObjectGetResourceDesc`. hiprc uses 101 HIP
  functions; 100 are exported, and the only missing one is
  `hipGetDevicePropertiesR0600`.

### 3.3 Math libraries

- **hipBLAS 3.2.0** is the same upstream version. DTK's header declares 60
  functions that ROCm 7.2.4's does not: `*gemm3m`, `*Ex`, `*_64`,
  grouped-batched, `*trttp`/`*tpttr`, and matinv-batched variants. `hipblasComputeType_t` in DTK's own header lacks
  the FP8 values 100–103 that ROCm 7.2.4 defines in `hipblas-common.h`; the
  shared enum has the same base values 0–10. No layout change.
- **hipBLASLt 0.10.0** is older than ROCm's 1.2.2, but DTK's header declares
  12 functions that ROCm 7.2.4's does not: the old init/attribute helpers
  (`hipblasLtMatmulAlgoInit`, `*AlgoCheck`, `*AlgoGetIds`, `*DescInit`,
  `*PreferenceInit`, `*MatrixLayoutInit`, `*MatrixTransformDescInit`) and
  `hipblasLtGemmExQ`, `hipblasLtStridedBatchedGemmExQ`. The structs are the
  same layout; only the FP8 wrapper field names differ (`data` vs `__x`).
  `hipblasOperation_t` and the common hipBLAS types are declared inline, so
  the generator needs a DTK-aware reuse owner rather than the ROCm
  `hipblas_common` module.
- **hipFFT 1.0.22** is the same version, but the extended descriptor
  `hipXtDesc_t` has an extra `outsize: [usize; 64]` field before
  `hipXtState` in DTK, so the Xt descriptor ABI differs. The non-Xt API is
  unchanged. hiprc's safe hipFFT layer does not dereference the descriptor
  fields; only the result-level pass-through API is affected.
- **hipSOLVER 1.6.0** declares 274 functions that ROCm 7.2.4's 3.2.0 does
  not (generic-type and 64-bit variants). The handle/status types are
  hipsolver-owned in both toolkits (`void*` and an enum), and the shared
  struct layouts match. All 802 functions hiprc uses are exported.
- **hipSPARSE 4.2.0** is the same version; 17 DTK-only functions and one
  `hipLibraryPropertyType` ownership difference. All 563 used functions are
  exported.
- **rocBLAS 5.2.0** is the same version; 37 DTK-only functions. DTK does **not**
  export `rocblas_dgemm_kernel_name`, `rocblas_hgemm_kernel_name`, or
  `rocblas_sgemm_kernel_name`, which hiprc's generated result layer declares
  and would call if a user reaches those wrappers.
- **rocSOLVER 3.20.0** is older than 3.32.0 but declares 14 functions that
  ROCm 7.2.4's does not. All 927 used functions are exported.
- **MIOpen 2.19.0** is much older than 3.5.1. DTK lacks 12 ROCm 7.2.4
  functions (batch-norm activation variants, `_V2` batch normalization,
  `miopenExecuteFusionPlan_v2`, convolution find-mode, tuning policy,
  `miopenSetFindOptionAttachBinaries`) and adds 18 DTK-specific ones. The 24
  shared descriptor structs have identical layouts; all 228 functions hiprc
  uses are exported. The missing 12 are only referenced by generated
  `result.rs`, not by the safe layer.
- **RCCL 2.27.7** is unchanged, and **ROCTX** is a standalone header/library.

### 3.4 Module gaps

| hiprc feature | DTK |
| --- | --- |
| `hiptensor` | absent |
| `hipfile` | absent |
| `hipsparselt` | absent |
| `rocprofiler` (SDK) | absent |
| `hipblas_common` (internal) | absent; types are inline in hipBLAS/hipBLASLt headers |
| `roctx` | present (`roctracer/include/roctx.h`) |

A DTK build therefore has to reject those four features with a clear error,
or omit them from the DTK feature closure.

### 3.5 ROCm 7.2.3 vs 7.2.4 header delta (follow-up)

DTK's HIP fork calls its base `dtk-26.04.2`, so the natural question is how
much of the DTK delta is just ROCm 7.2.3 → 7.2.4. The official ROCm 7.2.3
headers were fetched with the project script (`scripts/fetch-rocm-headers.sh
7.2.3`) and compared with the 7.2.4 snapshot. No additional DTK package was
downloaded.

- Both snapshots contain 307 header files. Only three differ:
  `hip/hip_version.h` (git hash only; `HIP_VERSION_PATCH` is `53211` in both),
  `miopen/config.h` (installed compiler paths), and
  `roctracer/hsa_prof_str.h` (union member order, same layout).
- Raw bindgen output for all 13 hiprc modules is **byte-for-byte identical**
  between 7.2.3 and 7.2.4; every module has 0 functions only in one side.
- Therefore there is **no 7.2.3 → 7.2.4 API/ABI delta** for hiprc. The
  existing `rocm-07020` gate covers both patch releases; do not add
  `rocm-07023`.
- DTK's HIP is not vanilla 7.2.3: its version is `7.2.26365` vs official
  `7.2.53211`, its githash `0599bcb4` is not a public ROCm commit, and its
  branch is `dtk-26.04.2`. The deltas recorded in this report are therefore
  Hygon-specific, not an upstream patch delta.

The detailed comparison is in
[data/rocm-7.2.3-vs-7.2.4.md](data/rocm-7.2.3-vs-7.2.4.md); the header diff
is [data/rocm-7.2.3-7.2.4-header.diff](data/rocm-7.2.3-7.2.4-header.diff).
The generator at `ddd08c2` currently rejects both snapshots on an imported
hipSOLVER reuse type; the comparison used a throwaway validation relaxation
that does not affect emitted declarations.

### 3.6 Header-only download

There is no official header-only DTK package. Two workarounds were verified:

- **HIP headers from a partial download.** The HIP directory is early in the
  monolithic tarball. A 130 MiB range request of DTK 26.10 yields all 105
  `hip/include/hip` files, byte-identical to the full extraction. This gets
  HIP/HIPRTC only, not the math headers.
- **A 5.2 MB header bundle from the existing extraction.** For hiprc work the
  merged `include/` tree plus `roctracer/include/` is enough; it is at
  `/home/a/dtk/dtk-26.10-hiprc-headers.tar.gz` (see the note for checksum and
  contents).

The merged `include/` tree sits at the very end of the 3.65 GB gzip stream
(offset 3,649,306,634), and a tail-only range cannot be inflated on its own.
There is no directory zip/tar-on-demand and no per-file endpoint. The full
recipe, offsets, and the 26.04.2 DCC caveat are in
[data/header-only-download.md](data/header-only-download.md).

## 4. Generator and compile results

### 4.1 What the generator needed

With the DTK tree as the `7.2.4` snapshot, generation succeeded for all 13
present modules after two reuse fixes in `bindings_generator/src/modules.rs`:

- add `hipblasOperation_t` to the `hipblas_common` reuse list for hipBLASLt;
- add `hipLibraryPropertyType` to the `hip` reuse list for hipSPARSE.

Without them, generation hard-errors:

```
Error: hipblaslt: 'hipblasOperation_t' duplicates a type owned by 'hipblas_common';
       add it to the reuse table or exclude it from the bindings
Error: hipsparse: 'hipLibraryPropertyType' duplicates a type owned by 'hip';
       add it to the reuse table or exclude it from the bindings
```

These are evaluation-only changes, not a proposed permanent config. A real
DTK variant still needs to decide **which module owns** `hipblasOperation_t`,
`hipblasComputeType_t`, and `hipLibraryPropertyType`, because DTK has no
`hipblas-common` headers and declares those types in different files than
ROCm. Reusing the ROCm-generated `hipblas_common` types works for the base
enum values but cannot represent the DTK-specific FP8 absence.

### 4.2 Compile result

The scratch copy's DTK-generated `sys` layers plus two shims:

```rust
// evaluation-only, src/hip/sys/mod.rs
pub type hipDeviceProp_tR0600 = hipDeviceProp_t_v2;
pub unsafe fn hipGetDevicePropertiesR0600(
    prop: *mut hipDeviceProp_tR0600,
    deviceId: c_int,
) -> hipError_t {
    unsafe { hipGetDeviceProperties_v2(prop, deviceId) }
}
```

then:

```text
cargo check --lib --examples \
  -F rocm-07020,hipfft,hipsolver,hipsparse,rocblas,rocsolver,miopen,rccl,roctx
  -> exit 0
```

The lib and examples compile for all 13 DTK-present modules. The remaining
failure is only the shape-regression test:

```text
cargo check --all-targets -F rocm-07020
  -> 5 errors in tests/pre_v7_ffi_types.rs
     hipCtxGetApiVersion: expected *mut u32, found *mut i32
     hipblaslt_f8      { __x: 0 } -> field is named `data`
     hipblaslt_f8_fnuz { __x: 0 } -> field is named `data`
     hipblaslt_bf8     { __x: 0 } -> field is named `data`
     hipblaslt_bf8_fnuz{ __x: 0 } -> field is named `data`
```

Those are exactly the kind of ABI-equivalent shape differences the generator
already normalizes for pre-7.0 snapshots. A DTK port should add the same
normalization (signedness and field aliases), or gate the test on `dtk-*`.
The shim is not a runtime proof: it only shows that the modern-name mapping
is type-correct. On real hardware it would need to be exercised.

### 4.3 What the generator does **not** do today

- `parse_version` sees only `major.minor.patch`; a `dtk-26.10` label is not a
  version it can order.
- `gate_for` / `features_from` assume one monotonic ROCm line. DTK's HIP 7.2
  is older than the existing ROCm 10.2 node, so appending it to `ABI_NODES`
  would make it "newest" and break the monotonic gates.
- `fetch-rocm-headers.sh --from-install` assumes a ROCm install root. On the
  DTK root it **succeeds but produces an unusable snapshot**: it labels it
  `rocm-7.2.26365`, copies `hip` and `roctracer` as dangling symlinks, and
  writes checksums for only 204 files (14 MB) instead of the 49 MB
  dereferenced tree. This was measured; do not use it for DTK without a
  DTK-aware import path.
- `snapshot_install` has no way to read `.dtk_version` or to distinguish
  `26.10` from a ROCm release.

## 5. Build detection and runtime loading

### 5.1 Detection today

With `HIP_PATH=<DTK>/hip`, `ROCM_PATH=<DTK>`, and DTK's `hipconfig` first in
`PATH`, hiprc's `build.rs` selects:

```text
HIPRC_ABI_NODE=rocm-07020
HIPRC_DETECTED_VERSION=7.2.26365
HIPRC_DETECTED_ROOT=<DTK>/hip
HIPRC_BUILD_LIB_DIR=<DTK>/hip/lib
```

That is the "least bad" outcome: it picks the right HIP ABI node, but the
root is the HIP subdirectory, so `HIPRC_BUILD_LIB_DIR` contains only
`libamdhip64`/`libhiprtc`, not hipBLAS/rocBLAS/etc. The dynamic loader then
falls through to bare sonames and relies on `LD_LIBRARY_PATH`. If the user
sourced `env.sh`, `$DTK/lib` is on that path and the DTK libraries load; if
not, an installed ROCm's `/opt/rocm/lib` can satisfy the same sonames first
and the process mixes a DTK HIP runtime with ROCm math libraries. That is a
silent, dangerous mix.

Related traps:

- `HIPRC_ROCM_ROOT=<DTK>` alone is **ignored** for detection because
  `install_version()` only knows `.info/version`, `share/rocm-core/rocm_version`,
  and `core-*`; it does not know `.dtk_version` or `.info/rocm_version`.
  A usable explicit override today is `HIPRC_ROCM_ROOT=<DTK>
  HIPRC_ROCM_VERSION=7.2` (the version env supplies the node, the root
  supplies the path).
- `HIPRC_ROCM_VERSION=26.10` is parsed as a ROCm version and selects the
  newest node (`rocm-10020`), i.e. ROCm 10.2 bindings against a DTK runtime.
  This must be rejected or mapped by a DTK-aware path.
- `hipconfig --path` returns `<DTK>/hip`; the install root is only available
  from `hipconfig --rocmpath` or `$ROCM_PATH`.
- hiprc's detector scans `/opt/rocm` and `/opt/rocm-*`; DTK normally installs
  at `/opt/dtk`, which is invisible to it.

### 5.2 Library names and SONAMEs

DTK's unversioned `.so` symlinks save most of the soname candidates:

| library | DTK file | hiprc candidates | resolves? |
| --- | --- | --- | --- |
| HIP | `libamdhip64.so -> .4 -> libgalaxyhip.so.5` | `.7`, `.6`, `.so` | `.so` |
| HIPRTC | `libhiprtc.so -> .1 -> libgalaxyhip` | `.7`, `.6`, `.so` | `.so` |
| hipBLAS | `libhipblas.so.3` | `.3`, `.2`, `.so` | `.3` |
| hipBLASLt | `libhipblaslt.so.0` | `.1`, `.0`, `.so` | `.0` |
| hipFFT | `libhipfft.so.0` | `.0`, `.so` | `.0` |
| hipRAND | `libhiprand.so.1` | `.1`, `.so` | `.1` |
| hipSOLVER | `libhipsolver.so.0` | `.1`, `.0`, `.so` | `.0` |
| hipSPARSE | `libhipsparse.so.1` | `.4`, `.3`, `.so` | `.so` only |
| rocBLAS | `librocblas.so.5` | `.5`, `.4`, `.0`, `.so` | `.5` |
| rocSOLVER | `librocsolver.so.0` | `.0`, `.so` | `.0` |
| MIOpen | `libMIOpen.so.1` | `.1`, `.so` | `.1` |
| RCCL | `librccl.so.1` | `.1`, `.so` | `.1` |
| ROCTX | `libroctx64.so.1` | `.4`, `.so` | `.so` only |

Adding `.5`/`.4` for HIP, `.1` for hipSPARSE, and `.1` for ROCTX would make
the intent explicit, but the `.so` fallback already loads on a normal
install. Dynamic linking is different: `-lamdhip64` links through the
symlink, the recorded `NEEDED` is `libgalaxyhip.so.5`, and the loader needs
`$DTK/lib` (or `$DTK/hip/lib` plus the transitive paths) at run time.

### 5.3 Runtime probe

With an `env.sh`-like path:

```
LD_LIBRARY_PATH=$DTK/lib:$DTK/hip/lib:$DTK/.hyhal/lib:$DTK/.hyhal/lib64:
                $DTK/.hyhal/rocm_smi/lib:$DTK/dcc/lib:$DTK/dcc/gcvm/lib:$DTK/hsa/lib
HYHAL_PATH=$DTK/.hyhal
```

all 12 tested libraries load (`hipblas`, `hipblaslt`, `hipfft`, `hiprand`,
`hipsolver`, `hipsparse`, `rocblas`, `rocsolver`, `MIOpen`, `rccl`,
`roctx64`, `galaxyhip`). Without `$DTK/dcc/lib` and
`$DTK/.hyhal/rocm_smi/lib`, `libhipblas`, `libhipsolver`, `librocsolver`,
and `librccl` fail with missing `libomp.so` / `librocm_smi64.so.2`. This is
simply DTK's `env.sh` requirement, but hiprc cannot infer it.

The device probe is negative, as expected on this AMD host:

```
hipInit -> 100 (hipErrorNoDevice)
hipGetDeviceCount -> 100, count 0
stderr: get hyhal driver version error!
```

So there is no functional DTK test here. The evaluation can prove compile
compatibility, symbol coverage, and ABI shape; it cannot prove a kernel runs,
that hipBLASLt 0.10 accepts hiprc's descriptors, or that the DCU driver
matches the library's expectations.

## 6. The `dtk-*` feature question

### 6.1 Version spelling

hiprc's arithmetic is `major * 1000 + minor * 10`:

- DTK 26.10 → `dtk-26100`;
- DTK 26.04 → `dtk-26040`.

The local package is 26.10, so `dtk-26100` is the matching feature. Its HIP
branch is `dtk-26.04.2`, so a 26.04 package may be the same HIP base; without
that tarball we cannot confirm. Do not name the feature after the HIP branch
(`dtk-26040`) if it is meant to identify the installed toolkit, and do not
name it `rocm-26100` — it is not a ROCm release.

### 6.2 Option A — alias plus overlay (spike)

```toml
dtk-26100 = ["rocm-07020"]
```

- Build detection maps DTK to `rocm-07020` and root `<DTK>`.
- Add a small DTK overlay for `hipDeviceProp_t_v2`/`hipGetDeviceProperties_v2`
  and, if wanted, the Hygon-only functions.
- Keep the ROCm 7.2.4 generated bindings for everything else.

Pros: ~2–3 days, no generator merge changes, enough to smoke-test a DCU.

Cons: the ROCm 7.2.4 header contract is wrong for hipBLASLt 0.10,
hipSOLVER 1.6, rocSOLVER 3.20, and MIOpen 2.19; the ROCm-generated
`rocblas_*_kernel_name` wrappers can panic; `hipXtDesc_t` has the wrong
layout; FP8 compute values 100–103 do not exist in DTK. It is not a support
claim and should be marked experimental. It also needs an overlay mechanism
that does not collide with the `rocm-07020` gates.

### 6.3 Option B — separate DTK binding variant (recommended)

Generate a second, DTK-only set of `sys` modules from the DTK headers and
select it with the `dtk-*` feature, leaving the ROCm generated tree untouched.

Shape:

- header snapshot `dtk-26.10` with its own manifest label and dereferenced
  include tree;
- generator mode `--toolkit dtk` (or a `kind` column in the manifest) that
  emits `src/<module>/sys/dtk.rs` and a `sys/mod.rs` selector, or an
  equivalent per-module cfg;
- DTK modules gated by `dtk-26100`, not by `rocm-*`;
- result generation either per variant or with cfg gates for the small
  number of missing functions;
- `build.rs` recognizes `.dtk_version` and `.info/rocm_version` first,
  maps DTK 26.10 to the HIP 7.2 ABI, uses `hipconfig --rocmpath`/`$ROCM_PATH`
  as the root, and rejects `hiptensor`/`hipfile`/`hipsparselt`/`rocprofiler`;
- normalize `hipDeviceProp_t_v2`/`hipGetDeviceProperties_v2` to the existing
  `R0600` names, or add a cfg branch in `hip::safe`/`hip::result`;
- add DTK `sonames` (or rely on `.so`) and document the `env.sh` requirement.

Pros: faithful ABI per DTK header, no risk to the ROCm path, easy to keep
the DTK tree experimental. Cons: duplicate generated source, generator
plumbing, and a second result-generation path; maintenance per DTK release.

Rough effort: **2–3 weeks** for an experimental path over the 13 present
modules, assuming a compile-only CI and a cooperative DCU lab. A narrower
core (hip, hiprtc, hipblas, rocblas, rocsolver) is closer to **1–2 weeks**.

### 6.4 Option C — second ABI line in the union (not recommended now)

Extend `ABI_NODES`/`gate_for` with a toolkit dimension, merge DTK and ROCm
declarations in one union, and gate shared declarations across two lines.
This is the most elegant long-term model if DTK becomes a first-class target,
but it requires rewriting the merge's monotonic assumptions, normalizing
cross-line declarations, and adding a matrix of union tests. It is the
highest-risk option and is not justified by one DTK release.

### 6.5 What not to do

- Do not append `dtk-26100` to `ABI_NODES` with `rocm: (26, 10)`; it sorts
  after 10.2 and becomes the "latest" node.
- Do not pass DTK `26.10` to `node_for_rocm`; it silently selects
  `rocm-10020`.
- Do not ship the alias as "DTK support" without a DCU test; the device
  properties call is a guaranteed runtime failure on DTK today.

## 7. Effort and risk

| work item | estimate | risk |
| --- | ---: | --- |
| DTK header snapshot + manifest (dereference symlinks, version label) | 1 day | low |
| generator `dtk` mode + reuse/ownership + normalizations | 3–5 days | medium |
| `dtk-26100` feature, build detection, root/link/runtime paths | 2–3 days | medium |
| device-properties mapping + shape-test gating | 1 day | low |
| result-layer variants for missing funcs (rocBLAS/MIOpen) | 1–2 days | low |
| compile-only CI leg + docs | 2–3 days | medium |
| DCU lab validation (gfx906/928) | external | **blocking** |

Main risks:

1. **No DCU hardware here.** The whole runtime contract — kernel launch,
   memory, hipBLASLt 0.10 descriptors, MIOpen 2.19, RCCL — is unverified.
2. **DTK is not publicly fetchable like ROCm.** Download is via Hygon's
   developer portal; a GitHub Actions job cannot regenerate the snapshot
   without credentials. Either commit a DTK header snapshot (size/licence
   review) or keep DTK regeneration manual.
3. **ABI drift inside DTK.** The DTK package mixes ROCm 6.x-era math
   libraries with a 7.2 HIP fork. A future DTK 26.04/27.x may move any of
   those independently.
4. **Maintenance.** A second generated tree doubles regeneration and review
   work; a DTK release can change Hygon-specific APIs.
5. **Licensing/provenance.** The HIP headers are AMD MIT-style; the Hygon
   additions need a licence/provenance check before vendoring a snapshot in
   the hiprc repository.

## 8. Suggested acceptance plan (when hardware exists)

1. Compile-only CI: generate DTK bindings, `cargo check --lib --examples`
   for the DTK-present module set, `cargo test --no-run` where the shape test
   is gated, and a negative test for `hiptensor`/`hipfile`/`hipsparselt`/
   `rocprofiler`.
2. On gfx906/928: `hipInit`, device count, `device_properties()` (compare
   name, memory, warp size, grid limits), stream/event, `hipMalloc`/
   `hipMemcpy`, `hiprtc` compile+launch.
3. Math: hipBLAS GEMM, hipBLASLt matmul, rocBLAS GEMM, rocSOLVER GETRF,
   hipSOLVER POTRF, hipSPARSE SpMV, hipFFT C2C, RCCL all-reduce.
4. ABI probes: struct sizes (`hipDeviceProp_t_v2`, `hipXtDesc_t`), enum
   round-trips, and symbol-presence checks against the DTK libraries.
5. Compare numerical output and errors with the same hiprc test on ROCm
   7.2.4.

## 9. Open questions for the owner

1. Is the target DTK 26.10, the 26.04 line, or both? The 26.10 package is
   what was evaluated; 26.04 may share the HIP base but is a different
   package.
2. Which hiprc modules are actually needed on DCU? A core
   (hip/hiprtc/hipblas/rocblas/rocsolver) port is much cheaper than the full
   surface.
3. Should the Hygon-specific API (`_spt`, green contexts,
   `hipGetGalaxyVersion`, `GemmExQ`) be exposed, or is source compatibility
   for existing hiprc users enough?
4. Is there DCU hardware available for validation, and which gfx target?
5. Can a DTK header snapshot be committed (licence/size), or must generation
   stay a local/manual step?

## 10. Reproduction

The exact commands and observed outputs are in
[data/commands.md](data/commands.md). The per-module table is
[data/modules.tsv](data/modules.tsv). The evaluation-only diffs are in
[patches/](patches/).

## 11. Conclusion

DTK 26.10 is a credible HIP 7.2 target: bindgen handles its headers, hiprc's
library and examples compile against them after small, well-understood
adjustments, and almost every symbol hiprc uses is exported. It is not a
drop-in ROCm release: the device-properties ABI, the older math libraries,
the missing modules, the version/detection scheme, and the lack of
`hip_*` ELF nodes all need explicit handling. The follow-up ROCm 7.2.3 vs
7.2.4 comparison shows that patch level is not the source of those deltas:
the official headers are effectively identical, while DTK's HIP fork is
`7.2.26365` on branch `dtk-26.04.2`.

The recommended next step is a **separate experimental DTK binding variant**
behind `dtk-26100`, with a DTK-aware header import and build detection, and
with the core module set first. The alias option is a useful one-day spike,
not a support claim. No hiprc change should land until a DCU run validates
the runtime path.

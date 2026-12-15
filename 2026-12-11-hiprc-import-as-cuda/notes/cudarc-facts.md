# cudarc: releases, generator, non-bindgen items, tiers (facts for the grilling)

Subagent report (`cudarc-facts`, model `zai-coding-cn/glm-5.4`), 2026-12-12,
read-only survey of `~/Git-Others/cudarc` (v0.19.10) and
`/home/a/rstsr_pack/rstsr`, plus crates.io/GitHub release data. Lightly
shortened by the lead; web sources: crates.io API
`/api/v1/crates/cudarc/versions`, GitHub API
`/repos/chelsea0x3b/cudarc/releases`.

### 1. Release history (0.17.0 → latest) and local checkout

- **Latest published: `0.19.10`** (2026-09-24) on crates.io and GitHub;
  `main` HEAD is `ec1cac71` (no post-release commits). Local checkout:
  `git describe --tags` → `v0.19.10`.
- **Timeline**: 0.17.0 (2025-07-28), 0.17.1 (08-06), 0.17.2 (08-07), 0.17.3
  (08-29), 0.17.4 (10-27, yanked), 0.17.5 (10-29), 0.17.6 (10-30), 0.17.7
  (11-02), 0.17.8 (11-11); 0.18.0 (2025-11-15), 0.18.1 (11-17), 0.18.2
  (12-11); 0.19.0 (2026-01-21), 0.19.1 (02-04), 0.19.2 (02-09), 0.19.3
  (02-25), 0.19.4 (03-23), 0.19.5 (05-11, yanked/unyanked same day), 0.19.6
  (05-11), 0.19.7 (05-15), 0.19.8 (06-19), 0.19.9 (08-11), 0.19.10 (09-24).
- **Notable breaking changes by minor**:
  - 0.16 → 0.17.0: `CudaSlice::as_view_mut` requires `&mut self` (#437). Within
    0.17.x: `0.17.4` removed bindgen `Default` impls (#466); `0.17.5` removed
    `nvrtc` from `driver` feature deps (#468). Additive: `cusolver`/
    `cusolvermg` safe+result (0.17.1), `cutensor` sys+result (0.17.8).
  - 0.17 → 0.18.0: soundness fix (#495) tightened lifetimes on `CudaViewMut`
    and `UnifiedViewMut`; deprecated `memcpy_stod`/`memcpy_dtov` (#493). No
    breaking changes in `cublas`, `cusolver`, `nvrtc`, `nccl`, `runtime`,
    `cutensor` (0.18.2 added `cublas::GroupedGemm`, `nvrtc::Ptx::from_binary`/
    `as_bytes`).
  - 0.18 → 0.19.0: `CudaModule::get_global` returns `CudaViewMut<'a, u8>`
    (#517); default feature `dynamic-loading` → `fallback-dynamic-loading`
    (#518); `memcpy_dtod` unified with peer copy (#522). No breaking changes
    in safe `cublas`, `cusolver`, `nvrtc`, `nccl`, `runtime`/`cutensor` result
    (0.19.7 added `nccl::Group`).
  - **Within 0.19.x (`sys`/type breaks in patch releases)**: `0.19.5` changed
    `sys::culib()` from `&'static Lib` to `&'static ::libloading::Library` with
    lazy `OnceLock` loading (#573), split NCCL/cuDNN/cuTENSOR into versioned
    features (#564), and turned `CUmemAllocationHandleType_enum` into a
    `bitfield_enum` newtype (#563/#567); `0.19.10` did the same for
    `CUgraphInstantiate_flags_enum`, affecting `CudaStream::end_capture` (#600).

### 2. Consumer `rstsr-cuda` pin and forwarded features

- `rstsr-cuda/Cargo.toml:26–35`:
  `cudarc = { version = "0.19", default-features = false, features = ["std",
  "driver", "nvrtc", "cublas", "cublaslt", "cusolver", "cutensor",
  "fallback-dynamic-loading"] }`.
- `rstsr-cuda/Cargo.toml:66–97`: `default = ["cuda-version-from-build-system"]`;
  forwards 19 `cuda-XXXXX` features (`cuda-11040..11080`, `12000..12060`,
  `12080`, `12090`, `13000..13040`) → `cudarc/cuda-*`, and
  `dynamic-linking` → `cudarc/dynamic-linking` (`docs = ["cuda-12060"]`).
- `rstsr/Cargo.lock:308–315`: resolved `cudarc 0.19.10` (libloading 0.9.1).

### 3. How `src/*/sys/mod.rs` and the safe/result tiers are produced

- **Generator**: standalone Rust binary crate `bindings_generator/` (edition
  2024; `bindgen 0.71.1`, `syn 2.0`, `quote`, `reqwest`, `rayon`).
- **Inputs**: live NVIDIA redistrib C headers fetched from
  `developer.download.nvidia.com/compute/{cuda,cudnn,cutensor}/redist/`
  manifests and `redist/nccl/` (`download.rs`, `main.rs:554–790`), per-module
  `src/<mod>/sys/wrapper.h`, two vendored profiler headers, and
  `src/cupti/sys/{struct_sizes.h,string}`.
- **Feature-gate derivation**: `main.rs:418–532` runs `bindgen` per version
  across 19 CUDA versions (`11.4`–`13.4`) or `lib_versions` (NCCL/cuDNN/cuTENSOR)
  into `out/<mod>/sys/linked/sys_<ver>.rs`; `BindingMerger` (`merge.rs:124–363`)
  parses with `syn`, stores declarations per symbol in `BTreeMap<Version, T>`,
  splits runs whenever consecutive ASTs differ, and emits
  `#[cfg(any(feature = "..."))]` unless identical across all versions.
- **`safe` and `result` tiers**: entirely hand-written; `bindings_generator`
  writes only `../src/<mod>/sys/mod.rs`.

### 4. Non-bindgen and special items inside `src/<mod>/sys/mod.rs` (11 modules)

- **Hand-written items inside `sys/mod.rs`: 0** — every file is wholly
  overwritten by `bindings_generator`.
- **Injected by the generator's merge step** (not bindgen output), in all 11
  modules: private `fn load<F: Copy>(name: &str) -> F`;
  `pub unsafe fn is_culib_present() -> bool`;
  `pub unsafe fn culib() -> &'static ::libloading::Library` (e.g.
  `driver/sys/mod.rs:16868`, `:16879`); unified `pub unsafe fn` wrappers
  replacing bindgen `extern "C"` blocks.
- **`result()` methods: 0 in `sys`** (hand-written in `src/<mod>/result.rs`).
- **Versioned-function `pub use` renames (`cuCtxDestroy_v2 as cuCtxDestroy`):
  0** in all 11 modules — bindgen emits post-preprocessor names directly
  (94 `_vN` fns in `driver`, 19 in `runtime`, 164 in `cublas`, 0 elsewhere).
- **Bindgen-emitted alias/impl patterns an alias generator must handle**
  (enum aliases use `pub use self::A as B;`, never `pub type B = A;`):

| Module | injected (`load`+`culib`+`is_culib_present` / fn wrappers) | `pub use` enum/typedef aliases | inherent `impl` assoc consts / trait `impl`s |
| --- | --- | --- | --- |
| `driver` | 3 / 515 | 118 (114 enum + 2 bitfield + 2 chained) | 19 blocks (19 consts) / 8 bitop trait impls |
| `runtime` | 3 / 393 | 9 | 4 blocks (4 consts) / 0 |
| `cublas` | 3 / 507 | 5 (4 enum + 1 chained) | 4 blocks (4 consts) / 0 |
| `cublaslt` | 3 / 53 | 2 | 1 block (1 const) / 0 |
| `cusolver` | 3 / 499 | 2 | 2 blocks (2 consts) / 0 |
| `cusparse` | 3 / 558 | 2 | 11 blocks (11 consts) / 0 |
| `curand` | 3 / 27 | 6 | 0 / 0 |
| `cufft` | 3 / 35 | 5 | 0 / 0 |
| `cutensor` | 3 / 45 | 1 | 1 block (1 const) / 0 |
| `nvrtc` | 3 / 24 | 0 | 0 / 0 |
| `nccl` | 3 / 64 | 0 | 5 blocks (5 consts) / 0 |

- **Examples**: `pub use` enum/chained aliases — `driver/sys/mod.rs:14`
  (`cudaError_enum as CUresult`), `:45` (`CUevent_flags_enum as CUevent_flags`),
  `:89` (`CUlaunchAttributeID as CUkernelNodeAttrID`);
  `cublas/sys/mod.rs:14` (`cudaDataType as cublasDataType_t`); inherent `impl`
  assoc consts for C duplicate enumerators — `driver/sys/mod.rs:7918`
  (`CUctx_flags_enum::CU_CTX_BLOCKING_SYNC`), `cublas/sys/mod.rs:461`
  (`cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT`), `nccl/sys/mod.rs:292`
  (`ncclDataType_t::ncclChar`), `cutensor/sys/mod.rs:284`
  (`cudaDataType_t::CUDA_R_8F_UE4M3`).
- **`bitfield_enum` newtypes with `BitOr`/`BitAnd` impls (`driver` only)**:
  `CUgraphInstantiate_flags_enum` (`driver/sys/mod.rs:7942–7956`) and
  `CUmemAllocationHandleType_enum` (`:7957–7975`), trait impls at `:7980–8030`.

### 5. Module tiers, top-level features, `libloading`

- **Tiers** (`src/lib.rs:127–196`):
  - `sys` + `result` + `safe` (12, all `pub use safe::*`): `cublas`,
    `cublaslt`, `cudnn`, `cufft`, `cufile`, `curand`, `cusolver`,
    `cusolvermg`, `driver`, `nccl`, `nvrtc`, `nvtx`.
  - `sys` + `result` only (4): `cupti`, `cusparse`, `cutensor` (the lib.rs doc
    table lists `cutensor::safe` in error), `runtime`.
  - Utility (untiered): `types`.
- **Cargo features** (`Cargo.toml:42–128`): `default = ["std", "cublas",
  "cublaslt", "curand", "driver", "runtime", "nvrtc",
  "fallback-dynamic-loading"]`; linking `fallback-dynamic-loading`,
  `dynamic-loading`, `dynamic-linking`, `static-linking`; CUDA versions
  `fallback-latest`, `cuda-version-from-build-system`,
  `cuda-{11040..11080, 12000..12060, 12080, 12090, 13000..13040}`;
  modules `driver`, `nvrtc`, `cublas`, `cublaslt`, `runtime`, `curand`,
  `cusparse`, `cusolver`, `cusolvermg`, `cufile`, `nvtx`, `cupti`, `cufft`;
  library-versioned `nccl` (= `nccl-02030`), `nccl-version-from-build-system`,
  `nccl-{02018..02022, 02024..02030}`; `cudnn` (= `cudnn-09021`),
  `cudnn-{08009, 09010, 09021}`; `cutensor` (= `cutensor-02006`),
  `cutensor-{02003..02006}`; `std`, `no-std`, `f16`, `f8`, `f4`.
- **`libloading`**: `"0.9.0"` (`Cargo.toml:138`; 0.9.1 in the rstsr lockfile).

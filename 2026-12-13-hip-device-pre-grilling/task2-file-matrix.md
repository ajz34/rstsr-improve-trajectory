# Task 2 - file-by-file symlink classification for `crates-device/rstsr-hip`

Prototype state: `rstsr-hip` sits beside `rstsr-cuda` in the rstsr workspace.
**315 files / 64,916 lines (99.0 %) reach rstsr-hip through symlinks into
`rstsr-cuda`**; 9 files / 635 lines (1.0 %) are crate-owned. The seam that
makes one physical tree compile for both backends:

- every shared file keeps its `use cudarc::…` spellings and gets, at module
  top (and inside nested modules that need it),
  `#[cfg(feature = "hip")] #[allow(unused_imports)] use hiprc::import_as_cuda as cudarc;`
  (60 insertion sites) — the alias is per-module by Rust's uniform-path rules,
  which is exactly the recipe `hiprc::import_as_cuda`'s own docs prescribe;
- backend behavior switches are `#[cfg(feature = "hip")]` blocks inside the
  shared files — `hip` is a rstsr-hip feature rstsr-cuda never declares
  (declared to the cfg checker via `rustc-check-cfg`), so rstsr-cuda compiles
  byte-identical semantics with its original cudarc dependency;
- `RuntimeFlags`-style differences that are pure values (event flag enum vs
  raw bits, pointer-shaped vs integer device handles) go through tiny
  same-named helper functions selected by cfg.

## Directory symlinks (10) — no file inside needed rstsr-hip-specific edits

| link (`rstsr-hip/src/…`) | target | contents | notes |
|---|---|---|---|
| `cublas_wrap` | `../../rstsr-cuda/src/cublas_wrap` | 7 files | `flags.rs`/`scalar.rs` carry only the per-module alias |
| `cusolver_wrap` | `../../rstsr-cuda/src/cusolver_wrap` | 10 files | `x_routine.rs` tests: the Xgesvd workspace probe is `#[cfg(not(feature = "hip"))]`; `error.rs`/`scalar.rs` alias only |
| `cutensor_wrap` | `../../rstsr-cuda/src/cutensor_wrap` | 11 files | `compute_desc.rs`: dual descriptor resolution (dlsym of exported globals on CUDA, enum constants on hipTensor); `error.rs` test table cfg'd |
| `driver_impl` | `../../rstsr-cuda/src/driver_impl` | 25 files | `svd/xgesvd.rs` carries the one real dual FFI tier (see below); the other 24 alias only |
| `einsum` | `../../rstsr-cuda/src/einsum` | 10 files | `flags.rs`: `descriptor_name` split into two cfg'd bodies (hipTensor lacks 5 descriptors); `flags.rs` identity check unified to `==` (works for pointers and enum values, zero cost) |
| `kernels` | `../../rstsr-cuda/src/kernels` | 15 `.rs` + `rstsr_complex.cuh` | shuffle masks go through the spliced `RSTSR_WARP_MASK` define (64-bit on HIP, 32-bit on CUDA); `include_str!("rstsr_complex.cuh")` resolves through the directory symlink (verified by compilation) |
| `linalg` | `../../rstsr-cuda/src/linalg` | ~60 files | alias only |
| `matmul` | `../../rstsr-cuda/src/matmul` | 15 files | `drivers/cublas_lt.rs`: the `cublasLtMatmulAlgoCheck` validation block is `#[cfg(not(feature = "hip"))]` (hipBLASLt has no AlgoCheck; the heuristic result is the only validation) |
| `pinned` | `../../rstsr-cuda/src/pinned` | 7 files | `buffer.rs`: nested `pinned_flags` module gets its own alias (uniform paths) |
| `kernel` | `../../rstsr-cuda/src/kernel` | `compile.rs` | see below |

## Top-level file symlinks (24) — one line of divergence marked `[HIP]`

`adv_index_ops.rs`, `arg_ops.rs`, `assignment.rs`, `buffer.rs`¹,
`conversion.rs`, `cpu.rs`, `creation.rs`¹, `device.rs`, `dtype.rs`¹, `error.rs`,
`event.rs`¹, `flags.rs`, `format.rs`, `kernel.rs`², `kernels_ops.rs`,
`prelude.rs`, `prelude_dev.rs`, `operators.rs`, `reduce_ops.rs`, `registry.rs`,
`scan_ops.rs`, `stream.rs`, `sync.rs`, `transfer.rs` — superscripts mark files
with behavior switches:

- **`kernel.rs`** (the one substantial seam, 33 cfg sites): `KernelArch` gains
  a shared `Gfx(u32)` variant (HIP target spelling `gfx<N>`, artifact
  `.hsaco`); the CUDA NVRTC policy (`auto_target`/`cubin_target`/`resolve_arch`
  and their tests) is `#[cfg(not(feature = "hip"))]`; HIP resolves the target
  from the device properties' `gcnArchName` (`gfx_arch_number`, 1201 for
  gfx1201), refuses `sm_N/compute_N/ptx` overrides with a HIP-specific
  message, and accepts a `gfx<N>` override; `compile_now` has two cfg'd arms
  (raw NVRTC + PTX/CUBIN on CUDA, structured `CompileOptions` +
  `--offload-arch=gfx…` + binary code object on HIP); the PTX-version load
  refusal and its message are CUDA-only; `KernelImage::Ptx` is never
  constructed on HIP; `nvrtc_include_dirs` probes `hip/hip_fp16.h` and
  searches `/opt/rocm/include`; `RSTSR_CUDA_ARCH=gfx1201` and
  `RSTSR_CUDA_STRICT_FP` work on both.
- **`kernel/compile.rs`**: CUDA-only below the version query (`#[cfg(not(feature = "hip"))]`
  on the raw-NVRTC machinery); HIP keeps `nvrtc_version` (the hipRTC
  supported-arch query and `nvrtcGetCUBIN*` do not exist).
- **`dtype.rs`**: two cfg'd `duplicate_item` tables — same `CNAME` strings on
  both backends (`__half`; `__nv_bfloat16` stays the CNAME on HIP via a
  one-line `typedef __hip_bfloat16 __nv_bfloat16;` inside the include string,
  so cache keys and codegen arms are identical) — only the `#include <…>`
  line differs.
- **`event.rs`** / **`pinned/buffer.rs`**: `new_event_flags` helper (enum on
  cudarc, raw bits on hiprc).
- **`buffer.rs`** / **`creation.rs`**: pointer↔integer shim for the two safe
  wrappers hiprc keeps pointer-typed (`leak`, `upgrade_device_ptr`).

## Dedicated files (9, 635 lines)

| file | why dedicated | content origin |
|---|---|---|
| `Cargo.toml` | hiprc instead of cudarc; `hip` default feature; no CUDA version axis (`cuda-XXXXX` features do not exist); facade dev-dep features `hip, cutensor_hip, linalg` | adapted from rstsr-cuda |
| `build.rs` | the CUDA version resolution has no HIP meaning; the cfg map is constant (`cublas_math_mode` + `cutensor_bindings` + `cutensor_dynamic_loading` on; `cublas_fixedpoint_math`/`cusolver_x_symbols` unset) | adapted |
| `src/lib.rs` | crate name, `pub use hiprc::import_as_cuda as cudarc;`, `pub use crate::device::DeviceCuda as DeviceHip;`, module list mirror | hand-written (~90 lines) |
| `tests/entry_row_hip.rs` | ADR-0012 entry binary; `DeviceType = rstsr::hip::DeviceHip` | copy of the CUDA entry (one line differs) |
| `tests/entry_linalg_hip.rs` | ADR-0012 linalg entry | copy (one line differs) |
| `tests/tests_issues.rs` | entry for the issues module | 3 lines |
| `tests/issues/issue_189.rs` | regression test names the crate | copy with `rstsr_hip` |
| `tests/linalg_func/func_f64/mod.rs` | ADR-0012: per-crate entry lists are real files | copy with `rstsr_hip` |
| `tests/linalg_func/func_c64/mod.rs` | same | copy |

Shared test bodies link exactly as the BLAS devices do:
`tests/core_func`, `tests/test_utils`, `tests/test_issues` → `rstsr-core`;
`tests/linalg_func/{mod.rs, func_*/*.rs}` → `rstsr-blas-traits/src/blas_tests_impl`.

## What could NOT be symlinked, and why (measured, not estimated)

- crate roots (`Cargo.toml`, `build.rs`, `lib.rs`): different dependency
  (cudarc vs hiprc), different cfg facts, different public names — 635 lines.
- the CUDA version axis: rstsr-cuda's public `cuda-XXXXX` features have no HIP
  counterpart; rstsr-hip carries none (hiprc auto-detects the toolkit). A
  published rstsr-hip would need this surfaced in its docs.
- `entry_develop/` (21 files, ~5k lines) stays rstsr-cuda-only in the
  prototype: those development tests hard-code `rstsr_cuda::` (they are the
  CUDA crate's own dev harness, per its header comment). Making them shared
  needs a crate-name seam (entry re-exported `pub use … as dev;` plus body
  edits) — recorded as an open question, not done here.

## Cost accounting (the "is it zero-cost" answer)

- **Runtime: zero.** Every seam is a compile-time selection — `cfg` blocks,
  `duplicate_item` tables, type aliases (`DeviceHip` is `pub use … as`, not a
  wrapper), and two one-line helper fns that LLVM inlines within the crate.
  No trait objects, no dynamic dispatch, no extra allocations, no vtables; the
  device struct, buffers and launch paths are the same types in both crates.
- **Compile time: two full backend builds** (the price of two crates in one
  workspace; the shared tree is parsed twice). No `build.rs` codegen was
  introduced.
- **Maintenance: one physical tree.** A change to a shared file edits
  rstsr-cuda's copy; rstsr-hip sees it through the link. The cfg switches
  place the HIP facts (`[HIP]`-commented) next to the CUDA code they replace,
  so review sees both arms.

## Verified empirically (this machine, RX 9070)

- `cargo check -p rstsr-hip --tests --features cutensor`: **0 errors, 0 warnings**;
- `cargo test -p rstsr-hip` on the GPU: `entry_row_hip` **249 passed / 0 failed**,
  `entry_linalg_hip` 190/16, `tests_issues` 1/0 — byte-identical results to
  the Task-1 direct-swap device (the 16 documented hipSOLVER quirks);
- `cargo check -p rstsr-cuda --tests --no-default-features --features "cuda-12060 cutensor"`
  (original cudarc dependency): **0 errors, 0 warnings** — the seam refactor
  leaves the CUDA crate untouched semantically (cudarc with `dynamic-loading`
  checks fine without nvcc **only when a version feature is pinned**; the
  default `cuda-version-from-build-system` panics in cudarc's build script on
  this machine — `nvcc --version failed: NotFound` — a pre-existing machine
  fact, unchanged by the seams);
- coexistence: both crates compile in the same workspace, and a downstream
  probe crate depending on **both** (`rstsr-cuda` + `rstsr-hip`) compiles;
  the two `cudarc` re-exports name different backend trees
  (`rstsr_cuda::cudarc` = cudarc, `rstsr_hip::cudarc` = `hiprc::import_as_cuda`)
  and the two device types are distinct nominal types;
- `cargo package -p rstsr-hip --list`: all 327 package files listed as
  ordinary files (relative symlinks dereferenced), matching the
  `rstsr-openblas`/`rstsr-ffi` precedent;
- `include_str!` through symlinks: `src/kernels/mod.rs` (directory symlink)
  resolves `include_str!("rstsr_complex.cuh")` and the `doc.md` includes
  resolve — proven by the successful compilation.

# HIP device pre-grilling: `rstsr-hip` on this machine's hardware

Engineering spike, 2026-12-13. Two experiments, executed and measured:

- **Task 1** — swap `cudarc` for `hiprc::import_as_cuda` *inside*
  `rstsr-cuda`: what breaks, at what code effort do tests run on the AMD GPU?
- **Task 2** — prototype a sibling crate `crates-device/rstsr-hip` that shares
  rstsr-cuda's tree **by symlink** (like the BLAS devices do), with the
  minimal seams that let one physical source compile for both backends.

All experiments ran on this machine's hardware; `rstsr/` was left untouched at
the end (git-clean), `hiprc/` was **not edited at all** (zero upstream changes
needed for the spike), and every patch/log lives in this directory.

## Environment

| | |
|---|---|
| GPU | 2x AMD Radeon RX 9070 (`gfx1201`, RDNA4); device 0 is an RX 9070 (rocm-smi) |
| ROCm | `/opt/rocm` core-10.2 — HIP runtime 7.17.26434 (`libamdhip64.so.7`), hipRTC reports 9.0, `libhipblas.so.3`, `libhipblaslt.so.1.5`, `libhipsolver.so.1.5`, `librocsolver.so.0.13`, `libhiprtc.so.7`, `libhiprand.so.1`, `librocrand.so.1`, `libhiptensor.so.0.1` |
| toolchain | rstsr nightly (`cargo 1.100.1`); hiprc 0.2.0 compiles under it as a path dep; no nvcc anywhere |
| repos | rstsr `03c3af30` (`rstsr-cuda: serve the linalg surface on cuSOLVER (#197)`), hiprc `ed18fe6` (release 0.2.0, `import-as-cuda`), rstsr-ffi `25e3e5e`, rstsr-improve-trajectory `1f5b0f72` |
| run env | `LD_LIBRARY_PATH=/opt/rocm/lib`, `RSTSR_DEV=1`, `--test-threads=1`, `TMPDIR=~/.cache/tmp-cargo`, shared `rstsr/target` |

Prior art this spike builds on: `2026-12-11-hiprc-import-as-cuda/`
(feasibility: 69 % drop-in FFI aliases, prototype shim, 12 residual errors)
— hiprc 0.2.0 then shipped the real generated `import_as_cuda` (#5), which is
what Task 1 exercises for the first time end to end.

## Task 1 — direct swap inside `rstsr-cuda`

**The mechanical swap**: `Cargo.toml` dep swap (hiprc features
`hip, hiprtc, hipblas, hipblaslt, hipsolver, hiptensor, import-as-cuda,
fallback-dynamic-loading`); one mechanical rewrite
`s/\bcudarc::/hiprc::import_as_cuda::/g` over 64 files; `pub use hiprc::import_as_cuda as cudarc;`
keeps the public `rstsr_cuda::cudarc` path. With the build script forced to
the maximal cfg surface (`CUDARC_CUDA_VERSION=13040`), the **first** check
produces **14 errors** (full catalog with sites and root causes:
`task1-initial-errors.txt`) — matching the feasibility study's 12-residual
prediction, and *better* in one respect: hiprc 0.2.0 translated `CUdeviceptr`
to an integer with `DevicePtr`/`DevicePtrMut` bridge traits, so the 6
pointer-shape sites collapsed to 2.

**Effort to green** (`patches/task1-rstsr-cuda-swap.patch`, 74 files,
+554/−958):

| bucket | files | what |
|---|---:|---|
| hiprc effort | **0** | no edit was needed; nothing to save (`patches/hiprc-edits.patch` absent on purpose) |
| mechanical (path rewrite) | 59 | ≤12 changed lines each, one sed |
| real rstsr fixes | 15 | `kernel.rs` (+124/−280: gfx arch target, hipRTC compile path, binary-only artifacts, no PTX gate), `svd/xgesvd.rs` (+166/−107: hipSOLVER has no `Xgesvd` → typed legacy `?gesvd` twin with a `duplicate_item` per-dtype FFI tier), `build.rs` (version axis gone → fixed HIP cfg map), `kernel/compile.rs` (NVRTC CUBIN machinery is CUDA-only), `compute_desc.rs` (hipTensor descriptors are enum values), `cublas_lt.rs` (no `AlgoCheck`), `dtype.rs` (hip_fp16/hip_bf16 includes + one typedef keeps `__nv_bfloat16` as the CNAME), `event.rs`/`pinned/buffer.rs` (event flags as raw bits), `buffer.rs`/`creation.rs` (2 pointer-shape shims), `x_routine.rs` (CUDA-only test helper), `issue_189.rs`, `lib.rs`, `Cargo.toml` |

**Test results on the RX 9070** (`task1-test-results.txt`): core conformance
`entry_row_cuda` **249/249 PASS**, `tests_issues` 1/1, `entry_develop`
207/58, `entry_linalg_cuda` 190/16 — **647 passed / 74 failed** (721 total), and every
failure is attributed:

1. **52 — hipTensor ships no gfx1201 kernels** (`HIPTENSOR_STATUS_ARCH_MISMATCH`
   at plan creation; `strings libhiptensor.so.0` shows gfx1030 + RDNA3 only).
   All of `cutensor_wrap` + `einsum`/`tensordot`. Hardware limit; the engine
   would work on CDNA parts.
2. **7 — matmul compute modes** hipBLAS does not serve on RDNA4 (TF32/16F/16BF
   modes, complex GemmEx compute types → `NOT_SUPPORTED`/`INVALID_VALUE`).
   Default-mode matmul passes for every served dtype including f16/bf16.
3. **13 — Hermitian (complex) indefinite factorization**: documented
   `UnImplemented` — hipSOLVER has no `Xhetrf`/`Xsytrf` (nm-verified);
   identical to a CUDA 12.x pin, not an HIP regression.
4. **~4 — complex-LAPACK value quirks at n = 1024**: c64 potrf
   (device-lower arm), c64 syevd/sygvd return plausible-but-wrong values;
   probed c64 potrf is correct at n = 3 both triangles. Needs upstream
   (rocSOLVER) investigation; f64 potrf/syevd/qr/svd/solve all pass.

Runtime quirks found (all in `task1-test-results.txt`): HIP's
`__shfl_*_sync` requires a **64-bit** mask type on RDNA4 (fixed via a spliced
`RSTSR_WARP_MASK` define; `__activemask()` already returns `u64`), hipRTC
emits ELF code objects only (no PTX JIT — the whole PTX/CUBIN duality,
supported-arch query, and PTX-version refusal disappear), `#pragma once`
warning in the spliced complex header, and GPU enumeration here has device 0
= RX 9070.

## Task 2 — `rstsr-hip` beside `rstsr-cuda`, by symlink

**Verdict: yes — the symlink approach works for ~99 % of the tree**, better
than the BLAS-device precedent in one direction: here *one physical source
compiles for both backends*, because `hiprc::import_as_cuda` serves every
`use cudarc::…` line through a per-module
`#[cfg(feature = "hip")] use hiprc::import_as_cuda as cudarc;` alias (60
insertion sites), and the genuinely divergent behavior is ~16 files of small
`#[cfg(feature = "hip")]` switches next to the CUDA code they replace.

Numbers (`task2-file-matrix.md` has the full per-file table):

| | files | lines |
|---|---:|---:|
| shared through symlinks (10 directory + 74 file links) | 315 | 64,916 (99.0 %) |
| crate-owned (`Cargo.toml`, `build.rs`, `lib.rs`, 6 test files) | 9 | 635 (1.0 %) |

The only shared file with real surgery is `kernel.rs` (33 cfg sites: `Gfx`
target from `gcnArchName`, dual compile path, CUDA-only PTX policy) plus
`kernel/compile.rs` (CUDA-only below `nvrtc_version`), `dtype.rs` (two
cfg'd include tables, identical CNAMEs/cache keys), and the single-file dual
FFI tier `driver_impl/cusolver/svd/xgesvd.rs` (X API vs legacy `?gesvd`).

**Everything verified** (details in `task2-file-matrix.md`):

- `rstsr-hip` compiles with **0 errors / 0 warnings** and passes the GPU
  suites: `entry_row_hip` **249/0**, `entry_linalg_hip` 190/16 (the same
  documented hipSOLVER quirks), `tests_issues` 1/1 — byte-identical to the
  Task-1 device;
- `rstsr-cuda` still checks **0 errors / 0 warnings with its original cudarc
  dependency** (`--no-default-features --features "cuda-12060 cutensor"`).
  Machine fact re-confirmed: without nvcc, cudarc's default
  `cuda-version-from-build-system` panics (`nvcc --version failed`);
  a pin is required. hiprc needs no pin (auto-detects `/opt/rocm`) — a small
  developer-experience win for the HIP device;
- coexistence: both crates compile in one workspace, and a downstream probe
  crate depending on **both** compiles (`probe/downstream/`) — distinct
  nominal device types, two independent `cudarc` re-export trees;
- `include_str!` resolves through directory symlinks (`rstsr_complex.cuh`,
  `doc.md`), proven by compilation;
- `cargo package -p rstsr-hip --list` lists all 327 files as ordinary files
  (relative symlinks dereferenced) — the `rstsr-openblas`/`rstsr-ffi`
  precedent holds for directory symlinks too;
- zero runtime cost by construction: cfg selection, type aliases, and two
  one-line inlined helpers; no dyn dispatch, no extra allocations.

`patches/task2-rstsr-hip-symlink-prototype.patch` (167 files, +1630/−180,
includes the rstsr-hip tree with symlinks as gitlinks-to-be and the
`Cargo.toml`/facade wiring) + `task2-symlink-manifest.md` (every link with
its exact target).

## Pre-grilling summary

**Effort estimate for a real `rstsr-hip`.** The spike's numbers:
the *binding* work is essentially done by hiprc's `import_as_cuda` (0 hiprc
edits needed); the device is **~600 lines of crate-owned files + a ~300-line
reviewable cfg-seam diff over rstsr-cuda** to reach a fully compiling, GPU-
tested HIP twin of the CUDA device — call it **2–4 focused working sessions**
to reproduce from these patches (the seams are mechanical), **plus** whatever
the two open hardware gaps cost: the einsum/tensordot engine is dead on
gfx1201 until hipTensor ships RDNA4 kernels (nothing rstsr can do), and the
c64 n=1024 rocSOLVER quirks need upstream investigation (or documented
skip-lists).

**Recommended upstream (hiprc) fixes vs rstsr changes.**

- hiprc candidates (nice-to-have, none were blockers): cudarc-shaped integer
  wrappers for safe-tier `leak()`/`upgrade_device_ptr()`; `nvrtcGetCUBIN*` →
  `hiprtcGetCode*` aliases (fits the module's "cudarc names, HIP behavior"
  contract) or a documented absence; a `nvrtcGet(Supported|NumSupported)Archs`
  stub returning empty/None; expose the gcn arch name on the safe context
  (rstsr currently reads device properties directly).
- rstsr-side (needed regardless): the cfg-seam diff itself; the legacy
  `?gesvd` twin for hipSOLVER (also useful for CUDA < 13 pins); the
  `RSTSR_WARP_MASK` splice; the `RSTSR_CUDA_ARCH` gfx spelling; HIP include
  dirs; the `__nv_bfloat16` typedef trick.

**Design questions surfaced for the grilling.**

1. **Public naming**: the prototype aliases the shared struct as
   `rstsr_hip::DeviceHip` (and keeps `DeviceCuda` public). Should the HIP
   crate rename the type (and every `Cuda*`-spelled item: `CudaBuffer`,
   `CudaOrdinalObj`, `CudaFunction`...) — forcing a rename seam through the
   shared tree — or accept CUDA-spelled internals with HIP aliases (what the
   prototype does, precedent: every BLAS crate names its device `DeviceBLAS`)?
2. **Feature axis**: rstsr-hip has one feature (`hip`) where rstsr-cuda has a
   `cuda-XXXXX` matrix. Does the facade want `hip` + `cutensor_hip` features
   (prototype) or should the facade's `cutensor` unify both devices?
3. **Sharing depth**: keep `tests/entry_develop/` rstsr-cuda-only (prototype)
   or invest in a crate-name seam to share the 21 dev-test files?
4. **The einsum engine on HIP**: dead on RDNA4 (hipTensor). Ship
   `rstsr-hip/cutensor` as a no-op-with-decline on unsupported arches (it
   already declines by name), or cfg it out entirely for RDNA4 targets?
5. **rocSOLVER c64 quirks at n = 1024**: document as known failures, add
   skip-gates keyed on a HIP capability probe, or chase upstream first?
6. **`cusolver_x_symbols`-class cfgs**: rstsr-cuda's build script resolves
   CUDA-version-gated surface; rstsr-hip's is constant. Should the shared
   build.rs seam be a single script with a backend parameter instead of two
   files?

## Files in this directory

| path | content |
|---|---|
| `task1-initial-errors.txt` | the 14 first-pass errors, categorized, with the mechanical-swap recipe |
| `task1-test-results.txt` | GPU suite numbers + the 74-failure decomposition + runtime quirks |
| `task2-file-matrix.md` | per-file symlink classification, seam inventory, verification results |
| `task2-symlink-manifest.md` | every rstsr-hip symlink with its exact target |
| `patches/task1-rstsr-cuda-swap.patch` | the direct-swap patch (74 files, applies on `03c3af30`) |
| `patches/task2-rstsr-hip-symlink-prototype.patch` | the seam refactor + full rstsr-hip tree + workspace/facade wiring |
| `probe/downstream/` | the both-devices coexistence probe crate |
| `logs/` | raw compile/test logs (first-pass errors, suite runs) |

## Reproduction notes

Task 1: apply `patches/task1-rstsr-cuda-swap.patch` on clean `03c3af30`, then
`LD_LIBRARY_PATH=/opt/rocm/lib RSTSR_DEV=1 cargo test -p rstsr-cuda --features cutensor -- --test-threads=1`.
Task 2: reset, apply `patches/task2-…patch`, then the same commands with
`-p rstsr-hip` (tests) and `-p rstsr-cuda --no-default-features --features "cuda-12060 cutensor"`
(check). Both patches are mutually exclusive starting points from the same
commit.

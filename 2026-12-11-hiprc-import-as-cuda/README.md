# hiprc `import_as_cuda`: CUDA-named aliases of hiprc for cudarc consumers

Pre-research / feasibility study, 2026-12-11. Question (from the hiprc feature request): can hiprc
gain a module `import_as_cuda` that maps cudarc's names onto hiprc's bindings *with `use … as …`*
(not by regenerating a CUDA FFI binding), for both the safe and the FFI tier, so that a crate which
depends on cudarc (rstsr-cuda being the real consumer) can switch between them with a cargo feature
or macro, without duplicating code? Deliverable: a verdict and the difficulty. Nothing was changed
in `hiprc` or `rstsr`; all work is in this directory (throwaway git worktrees, see
[Files & reproduction](#files--reproduction)).

## Verdict

**Yes for the idea, with a clear division of labour — and it is not one module but three kinds of
work.**

| tier | share of cudarc's public surface that `use hiprc::… as <cudarc name>` covers unchanged | what is needed |
| --- | --- | --- |
| FFI (`::sys`) | 69 % of 3441 public items are drop-in aliases, 74 % have a counterpart at all | a **generator** inside hiprc (name map = AMD HIPIFY table + ~35 overrides), plus a rebuilt shape for cudarc's flag enums |
| safe (`::safe`) | 164 of 197 `driver`/`runtime` methods and 20/20 structs are identical under `Cuda* → Hip*` renaming | aliases for types and traits; the ~20 missing members are hiprc API decisions, not renaming problems |
| result (`::result`) | 35 of 92 `driver`/`runtime` functions are identical | hand-written adapters for the rest (~60 lines for what rstsr-cuda uses) |

Evidence, not estimation: a 6.2k-line prototype (5.7k generated, ~0.5k hand-written) compiles clean
inside hiprc, and

- `rstsr-cuda` (40k lines, 62 files referencing cudarc) **compiles against it with 12 errors and no
  source change** (from 148 with the first naive alias list), and compiles completely after a
  9-file, +77/−22 port sketch whose bulk is a stub for one missing hipSOLVER routine;
- a cudarc-shaped program **runs on the AMD GPU** through it (context, alloc, copies, hipRTC
  compile, module load, kernel launch, event flags, cuBLAS/cuSOLVER handles).

What the aliasing **cannot** do, by construction: rename enum *variants* (needs associated consts,
see below), redirect symbol lookups by CUDA name string (`dlsym`), change a type's shape
(`CUdeviceptr = u64` vs `hipDeviceptr_t = *mut c_void`), override a method hiprc already defines
(`new_event` flags), or supply routines HIP does not export (`cusolverDnXgesvd`,
`cublasLtMatmulAlgoCheck`, …). Those are the residual work, and they are consumer work or hiprc
API decisions — not binding work.

Difficulty, in one line: the FFI tier is a few days of generator work plus an override table that
must be maintained against cudarc releases; the safe tier is cheap as long as hiprc keeps mirroring
cudarc's API (already its design goal); the result tier and the "HIP is not CUDA" semantics are the
part that needs judgement and testing, per consumer.

## Setup

| | |
| --- | --- |
| hiprc | `main` @ `6563bde` (0.1.1 plus PRs #3 and #4; the study was first made at `14e5284` and refreshed on 2026-12-12), ABI node `rocm-10020` (one node; see limitations) |
| cudarc | 0.19.10, features `cuda-13040` (the full binding set; cudarc gates every item by CUDA version) |
| rstsr | `main` @ `03c3af30` (`rstsr-cuda`, `cuda-12060` and `cuda-13040` configurations) |
| machine | AMD Radeon RX 9070 (`gfx1201`), ROCm 7.17 at `/opt/rocm` (HIP runtime 7.17.26434, hipRTC 9.0), stable Rust for hiprc, nightly for rstsr |

## What the prototype is

`proto/hiprc-wt/src/import_as_cuda/` — one module in hiprc, feature-gated by hiprc's own module
features (`driver` ↔ `hip`, `cublas` ↔ `hipblas`, …):

- `<module>/sys_gen.rs` (generated): `pub use crate::<hip>::sys::<hipName> as <cuName>;` for
  functions, types, enums and consts; `pub const <CU_VARIANT>: E = E::<HIP_VARIANT>;` for the
  cudarc module-level constants; `#[repr(u32)] enum` rebuilds of cudarc's flag enums
  (`CUevent_flags`, `CUmem_attach_flags`, …) whose discriminants are hiprc's integer constants;
  `pub type X = i32;` for the few primitive aliases.
- `variant_consts.rs` (generated, `#[doc(hidden)]`, one `#[cfg]` per block): `impl <hip enum>
  { pub const <CU_VARIANT>: Self = Self::<HIP_VARIANT>; }` — 974 constants in 147 blocks. This is
  what makes `sys::CUresult::CUDA_ERROR_NOT_INITIALIZED` and `match status { CUDA_ERROR_X => … }`
  work although enum variants cannot be renamed.
- hand-written (~530 lines): the type/trait aliases of the safe tier, the result-tier adapters
  whose signatures differ (`memcpy_*_async<T>`, `event::create/record/destroy`,
  `stream::wait_event/destroy`, nvrtc `create/compile/destroy_program`, `get_program_log`,
  `Ptx` methods), `culib()`/`is_culib_present()` wrappers, cudarc-style inherent `.result()` on
  the status enums, `Debug` on the cusolver handle, emulated `nvrtcGet(Supported|NumSupported)Archs`,
  `cutensorGetCudartVersion`.

Size: 2408 aliases, 1475 module consts, 974 associated consts, 13 rebuilt enums, 18 functions.

`proto/shim/` — a crate *named* `cudarc` (version 0.19.10, same feature names) that is
`pub use hiprc::import_as_cuda::*;`. With `[patch.crates-io] cudarc = { path = "../shim" }` the
consumer's source and `Cargo.toml` are untouched — the zero-change variant of the idea, used here
as the measurement instrument.

## Evidence

### 1. FFI tier coverage (`tools/out/ffi_summary.md`, `ffi_diff.tsv`, `ffi_plan.json`)

One row per public cudarc `sys` item, signature-compared after name mapping
(`identical` = same signature; `near-identical` = pointer constness / `T*` vs `void*`;
`variants-renamed`/`subset`/`values-differ` = enums; `missing` = no hiprc item under the mapped name).

| cudarc module | items | name-mapped | drop-in by alias | missing |
| --- | ---: | ---: | ---: | ---: |
| `cublas::sys` | 541 | 85 % | 83 % | 76 |
| `cusparse::sys` | 486 | 94 % | 92 % | 26 |
| `runtime::sys` | 607 | 80 % | 74 % | 116 |
| `cufft::sys` | 58 | 87 % | 84 % | 7 |
| `cutensor::sys` | 72 | 84 % | 80 % | 11 |
| `curand::sys` | 52 | 80 % | 76 % | 10 |
| `cusolver::sys` | 541 | 61 % | 59 % | 207 |
| `nccl::sys` | 85 | 61 % | 60 % | 33 |
| `nvrtc::sys` | 29 | 58 % | 58 % | 12 |
| `driver::sys` | 868 | 63 % | 51 % | 321 |
| `cublaslt::sys` | 102 | 50 % | 40 % | 51 |
| **same-shaped total** | **3441** | **74 %** | **69 %** | **870** |
| `cufile::sys` | 112 | 68 % | 59 % | 35 |
| `cudnn::sys` | 331 | 38 % | 26 % | 202 |
| `nvtx::sys` | 128 | 4 % | 3 % | 122 |
| `cupti::sys` | 1798 | 0 % | 0 % | 1791 |

Reading: the math libraries map well (names are HIPIFY's, signatures match); `driver` is dragged
down by CUDA-12.4+/13-only entry points (logs, coredump, checkpoints, conditional graph nodes,
VMM extras, texture flags); `cusolver` by the `Xgesvd`/`Xsytrf`/`Xhetrf`/`Xhetrs` family and
CUDA-13-only routines; `cublaslt` by `AlgoCheck`/`AlgoGetIds`/`AlgoInit`. `nvtx`↔`roctx` and
`cupti`↔`rocprofiler` are different APIs, not candidates for aliasing. 143 items (4 %) have a
counterpart with a different Rust signature (the generator skips them; the hand-written layer
covers the ones a consumer needs).

### 2. Safe and result tiers (`tools/out/safe_summary.md`, `safe_diff.tsv`)

| `cudarc::driver`/`runtime` ↔ `hiprc::hip` | items | identical | differs | missing |
| --- | ---: | ---: | ---: | ---: |
| structs | 20 | 20 | 0 | 0 |
| traits | 7 | 6 | 0 | 1 |
| methods | 197 | 164 | 13 | 20 |
| result functions | 92 | 35 | 16 | 41 |
| trait impls | 112 | 74 | 0 | 38 |

The 13 differing methods are real API differences, not renames: `new_stream_with_priority`
(HIP ignores priorities), `uuid` (`hipUUID` vs `hipUUID_t`), `occupancy_max_potential_block_size`
(callback vs fixed size), `set_attribute` (different attribute enum), `end_capture` (argc),
`CudaSlice::{leak, upgrade_device_ptr, view_ptr*}` (`CUdeviceptr` shape), `PinnedHostSlice::as_slice`
(safe vs `unsafe`), `UnifiedSlice::attach_mode`. The 20 missing ones are mostly raw accessors
(`cu_ctx`, `cu_device`, `cu_stream`, `cu_event`, …) — three of which the prototype adds as inherent
methods — and context concepts HIP does not have (`from_raw_context`, `is_primary`, `cu_ctx`).
For the other library pairs (`cublas`, `curand`, `cufft`, `nvrtc`, `nccl`) the matcher reports
identical types/traits but few identical functions: those tiers need adapters, and were reviewed
only as far as rstsr-cuda uses them.

### 3. `rstsr-cuda` compile experiment (`evidence/`)

`cargo check -p rstsr-cuda --lib` against the shim, no change to rstsr source:

| pass | errors | what the pass fixed (all inside the compat module/generator) |
| --- | ---: | --- |
| 1 | 148 | first alias list |
| 2 | 23 | `_v2` function names are public C names; `cudaDataType` ↔ `hipDataType` identity; `c_void` compare; all CUDA domains in every module |
| 3 | 23 | cutensor status names, cudarc's own `impl E { const }` aliases, `Ptx::to_src/from_file` (11 new ones: hipTensor's `HIPTENSOR_R_*` prefix) |
| 4 | **12** | per-module type identity (`cudaDataType_t` → `hiptensorDataType_t` in `cutensor`), inherent `.result()`, `Debug` on `DnHandle` |

The 12 residual errors, classified:

| class | n | sites | where it is fixable |
| --- | ---: | --- | --- |
| `CUdeviceptr` is `u64` in cudarc, `*mut c_void` in hiprc (`hipDeviceptr_t`) | 6 | `transfer.rs` ×3, `assignment.rs`, `kernels_ops.rs` ×2 | consumer: `wrapping_byte_add`, casts — or a hiprc generator decision |
| `new_event(Option<u32>)` vs cudarc's `Option<CUevent_flags>` | 2 | `event.rs`, `pinned/buffer.rs` | consumer `as u32`, or hiprc API (an existing method cannot be overridden) |
| `cusolverDnXgesvd`/`_bufferSize`: hipSOLVER exports none | 1 | `driver_impl/cusolver/svd/xgesvd.rs` | real gap — needs a legacy `?gesvd` fallback |
| `cublasLtMatmulAlgoCheck`: not exported by hipBLASLt | 1 | `matmul/drivers/cublas_lt.rs` | real gap — heuristic result is the only check |
| `std::ptr::eq` on compute descriptors | 1 | `einsum/flags.rs` | consumer: hipTensor descriptors are values |
| `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` | 1 | `kernel.rs` | real gap — HIP has no PTX JIT |

With the port sketch `proto/rstsr-cuda-hip-port-sketch.diff` (9 files, +77/−22; 60 of the lines are
the `Xgesvd` stub, which is *not* a working fallback): **0 errors** at `cuda-12060`, and **2** at
`cuda-13040` — `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` and
`CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH`, two CUDA-13 features without HIP counterpart. (The
`cusolver_x_symbols` path compiles but resolves CUDA symbol names at run time; see below.)

### 4. Runtime smoke test (`proto/smoke`, `evidence/smoke-run.txt`)

A binary that uses only cudarc spellings — `CudaContext::new`, `CudaStream::{alloc_zeros,
memcpy_htod, memcpy_dtoh}`, `nvrtc::compile_ptx_with_opts`, `load_module`, `load_function`,
`driver::result::launch_kernel`, `driver::result::event::create(CUevent_flags::…)`,
`cublas::CudaBlas::new`, `cusolver::safe::DnHandle::new`, `nvrtc::sys::nvrtcVersion(..).result()` —
through the shim: compiles, allocates, uploads, compiles an `axpy` kernel with hipRTC, launches it
(max abs error 0), and creates the library handles, on the RX 9070. The only HIP-specific spelling
in the program is the architecture string (`gfx1201`).

## Rust rules the design depends on (all verified by compiling)

1. **Enum variants cannot be renamed** by any `use`. `Enum::CU_VARIANT` paths are restored with
   associated constants; `match` on them works (constant patterns).
2. **Associated constants cannot be `use`-imported** (E0432), so every cudarc *module-level*
   constant needs a real `pub const CU_X: E = E::HIP_X;` as well.
3. **Associated constants belong to the type, crate-wide**: one `impl` per hiprc enum, shared by all
   cudarc modules that re-declare the enum (cudarc duplicates e.g. `cudaDataType_t` per module), and
   it must not collide with constants hiprc already defines — bindgen itself emits such
   blocks for duplicate-discriminant C enum aliases (the RCCL binding carries
   `ncclChar`/`ncclDouble` that way), so they can already exist on a type.
4. **Inherent methods** can be added only inside the defining crate (→ the module must live in
   hiprc, not in a facade crate) and only under names the type does not have.
5. `include!`d files may not contain inner doc comments or inner attributes.
6. Same-named enum constants with **different numeric values** alias type-safely; hard-coded
   integers do not (hipBLAS `HIPBLAS_OP_N = 111` vs `CUBLAS_OP_N = 0`, compute types 2.. vs 68..,
   `HIPBLAS_GEMM_DEFAULT = 160` vs `-1`; see `notes/mathlib-semantic-differences.md`).
7. cudarc's flag "enums" (`enum CUevent_flags_enum {..} + type CUevent_flags`) vs hiprc's plain
   integer constants: the enum has to be rebuilt from hiprc's constants.
8. **Rust aliases cannot redirect lookups by symbol name**: rstsr-cuda resolves the cusolver
   `Xsytrf`/`Xhetrf`/`Xhetrs` and the cutensor compute-descriptor symbols itself, by CUDA name
   strings; those sites must learn HIP names.

## Facts aliasing cannot change (details with header line numbers in `notes/`)

Driver/runtime (`notes/runtime-semantic-differences.md`): one context per device, no `cuCtx*`;
`hipFree` synchronizes implicitly; `hipMemcpyAsync` is synchronous for unpinned memory; event query
on an unrecorded event succeeds; stream priority disabled; no PTX JIT (code objects/fatbins only);
`hipDeviceptr_t` is a pointer; `double2` is `#[repr(transparent)] __m128d` (x86_64-only type, private
field) vs `{x, y}`; CUDA-12.4+/13 entry points absent.
Math libraries (`notes/mathlib-semantic-differences.md`): hipSOLVER lacks `Xgesvd`, `Xsytrf`,
`Xhetrf`, `Xhetrs`; hipBLASLt lacks `AlgoCheck`/`AlgoGetIds`/`AlgoInit`, `cublasLtMatmulAlgo_t`
is 16 bytes vs 8×`u64`; hipTensor lacks 5 compute descriptors, descriptors are values, data types
are `hiptensorDataType_t`; enum values differ everywhere (safe by name only).
RTC/kernels (`notes/rtc-kernel-and-other-libs.md`): `nvrtcGetPTX*/GetCUBIN*` → one
`hiprtcGetCode*` (ELF code object), no `nvrtcGetSupportedArchs`, Clang options instead of nvcc's
(`--include-path=` is mis-parsed), `__nv_bfloat16` → `__hip_bfloat16`, no `cuda_fp16.h`/
`cuda_bf16.h`, mangled kernel names unless `extern "C"`; nvtx/cupti/cudnn/cufile are different
APIs.
Tooling: cudarc uses libloading 0.9, hiprc 0.8 — `Symbol<T>` derefs to `T` in both (checked in the
sources), so `culib().get::<T>()` consumers are unaffected unless they name the `Library` type.

## Design options

| | how | consumer change | verdict |
| --- | --- | --- | --- |
| (a) module in hiprc | `hiprc::import_as_cuda::<module>::{sys, safe, result}` behind a hiprc feature | `#[cfg]`-switched `use cudarc::…` / `use hiprc::import_as_cuda::…` | **required core**: only here can inherent impls be added |
| (b) facade crate | re-exports (a) or cudarc | one dependency, no `cfg` in `use` lines | fine as thin sugar on top of (a) |
| (c) `[patch]` shim named `cudarc` | crate with cudarc's name/version/features | none | works (used here to measure); a local/experimental tool, not something to publish |
| (d) macro | generates the `use` lines | macro at the top of each file | no advantage over (a)+(b) |

Recommended: (a) + (b). Consumer-side pattern:

```rust
#[cfg(feature = "cuda")]
use cudarc::{driver, cublas, nvrtc};
#[cfg(feature = "hip")]
use hiprc::import_as_cuda::{driver, cublas, nvrtc};
```

## Difficulty, and what a real implementation must add over the prototype

1. **Generator in hiprc's build** (`tools/gen_compat.py` is the sketch, 250 lines): inputs are
   hiprc's own inventory, a pinned cudarc API snapshot (the `tools/api_scan` scanner), the HIPIFY
   name map and the override table. CI: regenerate on hiprc binding changes, and re-run the
   comparison whenever a cudarc release changes the snapshot, so drift is a diff to review.
2. **Version gating.** cudarc gates every item by `cuda-XXXXX`; HIP has no such axis. The prototype
   binds one ABI node and emits no version `cfg`. A real module needs (i) per-node `#[cfg]` from
   hiprc's existing node features (hiprc's generator already knows the availability), and
   (ii) variant-level `cfg` inside the rebuilt flag enums (one node per variant), which the
   prototype does not handle. A `CUDA_VERSION`-style constant cannot be emulated meaningfully
   (prototype: `0`); consumers must stop branching on it.
3. **Override table discipline** (~35 entries today): HIPIFY gaps (`cudaDataType_t`, `CUuuid`,
   `CU_EVENT_WAIT_*`, `CU_EVENT_SCHED_*`, `cusolver_int_t`, cutensor status names, hipTensor data
   type prefix) and the per-module type identity rules. Each entry is a documented HIP fact.
4. **Result-tier adapters**: ~1/3 of the `driver`/`runtime` functions and most of the other
   libraries' result tiers; mechanical, but each is a signature to read.
5. **hiprc API decisions** the consumer cannot work around cleanly: `hipDeviceptr_t` as a pointer
   (6 rstsr sites; an integer type would match cudarc and make pointer arithmetic a `u64` add), and
   `new_event` taking `u32` bits instead of a flag type (2 sites).
6. **Consumer work that remains**: `dlsym`-by-CUDA-name sites, the gaps listed in the table, kernel
   sources (bf16 type, includes, arch string, `extern "C"`), and *testing* — identical signatures do
   not imply identical behaviour (the `notes/` lists).

## Open questions for the hiprc maintainers

- Scope: FFI tier only (the generator's natural output), or also the safe/result aliases, which
  tie hiprc's public API to cudarc's release by release?
- Where the generator runs: hiprc's build (always current) vs a checked-in snapshot plus CI drift
  report (reviewable, but can lag).
- `hipDeviceptr_t`: keep `*mut c_void` or move to an integer — affects every consumer doing
  pointer arithmetic, not just cudarc emigrants.
- Multi-node policy: which ABI nodes the compat module promises, and how a variant missing on a node
  is reported (compile error on that node, or a run-time `unsupported` status?).
- DTK: the compat module must follow whatever node/variant split hiprc chooses for DTK (see the
  2026-12-10 studies); nothing was tested on DTK here.

## Files & reproduction

| path | content |
| --- | --- |
| `tools/api_scan/` | Rust scanner (syn 2) that dumps every public item of a crate tree to JSONL |
| `tools/apilib.py` | loader with cfg evaluation (`cargo check`-equivalent feature model) |
| `tools/match_ffi.py` | FFI-tier matcher → `tools/out/ffi_{summary.md,diff.tsv,plan.json}` |
| `tools/match_safe.py` | safe/result-tier matcher → `tools/out/safe_{summary.md,diff.tsv,plan.json}` |
| `tools/gen_compat.py` | generator for the `sys` tier and `variant_consts.rs` |
| `tools/data/hipify_map.tsv` | name map extracted from AMD's HIPIFY tables |
| `tools/README.md` | how to regenerate the scans, the comparisons and the module (scans and `*_plan.json` are not committed) |
| `proto-template/src/import_as_cuda/` | hand-written template the generator completes |
| `proto/apply.sh`, `proto/setup.sh`, `proto/check.sh` | rebuild the prototype; recreate the worktrees; run the three checks |
| `proto/shim/`, `proto/smoke/` | the crate named `cudarc`; the runtime smoke test |
| `proto/hiprc-import_as_cuda-proto.diff` | complete prototype as a patch on hiprc `6563bde` |
| `proto/rstsr-cuda-hip-port-sketch.diff` | consumer-side port sketch on rstsr `03c3af30` |
| `evidence/` | error lists of each compile pass, smoke-test output |
| `notes/*.md` | three subagent reports on HIP vs CUDA semantics (header line references) |

`proto/setup.sh && proto/check.sh` reproduces everything (uses `TMPDIR=$HOME/.cache/tmp-cargo`
because of the `/tmp` quota, and the target directories of the main checkouts to avoid rebuilding).
The worktrees are not committed; the main checkouts of hiprc and rstsr were left untouched.

Limitations of the study: one ABI node; FFI statistics are for cudarc's `cuda-13040` feature set
only; safe-tier "differs" rows for the non-driver pairs were not reviewed item by item; the
runtime test covers the driver, nvrtc and handle creation, not cuBLAS/cuSOLVER/tensor math;
no rstsr-cuda test was run on the GPU.

## Subagents

Three research subagents (runtime semantics, math libraries, RTC/kernels/other libraries) ran on
`zai-coding-cn/glm-5.4`; their reports are `notes/*.md`. Their line-referenced claims that matter
here were spot-checked against the headers/bindings; the compile and runtime experiments above are
first-hand.

## Follow-up findings (2026-12-12, architecture grilling)

Recorded in `GRILL-INIT-PROMPT.md`, `GRILL-R1-QUESTIONS.md`,
`GRILL-R2-QUESTIONS.md`; the round-1 answers arrived on screen and are
transcribed into round 2. New since the study:

- **hiprc's `double2` was wrong for by-value calls on x86_64** — fixed by
  hiprc PR #3 (`0e84021`, 2026-12-12) before this feature (subagent finding,
  compiler probes plus disassembly of `librocsparse.so`; not re-run by the
  lead): C++ `double2` travels in `xmm0`/`xmm1` on every ROCm and DTK snapshot,
  while hiprc's `#[repr(transparent)] double2(__m128d)` sends it packed in
  `xmm0`. Affected: 4 hipSPARSE functions and 8 DTK-only hipSOLVER functions;
  the ~1,800 pointer uses are fine. A portable
  `#[repr(C, align(16))] struct double2 { pub x, pub y }` matches on every
  node and is what cudarc binds. hiprc did not compile for aarch64
  (`__m128d`; `i8` where aarch64 has `c_char = u8`) before the same PR. Details:
  `notes/hiprc-arch-independence-facts.md`.
- **Device-pointer translation, measured on rstsr-cuda**: plain alias 7
  statements; integer `CUdeviceptr` alone 6; integer plus cudarc-shaped
  `DevicePtr`/`DevicePtrMut` traits 2 (hiprc's inherent `leak()` and
  `upgrade_device_ptr()` stay pointer-typed). Evidence:
  `evidence/deviceptr-translation-*`.
- **`use hiprc::import_as_cuda as cudarc;`** renames the path only inside the
  module where it is written; a cfg-gated alias per importing module keeps
  existing `use cudarc::…` lines unchanged. `evidence/alias-scope-probes.txt`.

## Refresh at hiprc `main` @ `6563bde` (2026-12-12)

Two commits reached hiprc `main` after the study; both were read and the
prototype was rebuilt on top of them:

- `0e84021` (PR #3): the portable `double2`, bitfield enums
  (`hipMemAllocationHandleType`, `hipblasGemmFlags_t`), `c_char`, the
  multiarch library directory in `build.rs`, regenerated bindings. The
  `double2` prerequisite of the plan is therefore met; the record is
  `docs/decisions/2026-12-12-ffi-bindgen-fixes.md`.
- `6563bde` (PR #4): hiprc is a standalone single-package crate and
  `bindings_generator` is its own workspace, invoked with
  `--manifest-path bindings_generator/Cargo.toml`. The plan's commands follow
  that form.

Results on the new baseline: the prototype compiles with every module
feature on `rocm-10020` (exit 0; one pre-existing warning in
`hip::safe::profile`); rstsr-cuda shows the same 12 errors for `cuda-12060`
and 14 for `cuda-13040` as before; the FFI comparison counts moved slightly
(3441 cudarc `sys` items: 2120 identical, 62 near-identical, 113
variants-renamed, 143 with a different signature, 870 missing). Evidence:
`evidence/*hiprc-6563bde*`.

## Plan and drafts (2026-12-12)

The grilling closed with the design agreed. Nothing is implemented; the plan
and the texts to move into hiprc are in `plan/`:

| file | content |
| --- | --- |
| `plan/DECISION-2026-12-12-cudarc-compat-layer.md` | the decision record, in hiprc's record format |
| `plan/decision-wiring.md` | index row, amendment paragraphs, `AGENTS.md` rule |
| `plan/README-section.md` | README section for the feature |
| `plan/lib-and-module-docs.md` | crate-doc section and generated module header |
| `plan/IMPLEMENTATION-PLAN.md` | steps, files, rules, acceptance checklist, risks |

`GRILL-OUTCOME.md` records the closing answers. Three defaults in the plan go
beyond the agreed wording and are listed in its section 10.

Both scratch worktrees (`proto/hiprc-wt`, `proto/rstsr-wt`) were removed
after the refresh, leaving the main repositories untouched; `proto/setup.sh`
recreates them (hiprc `6563bde`, rstsr `03c3af30`).

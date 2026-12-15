# Grill round 2 — architecture of hiprc's cudarc-compatible wrapper

Status: **stabilized 2026-12-12.** Answer in `GRILL-R2-ANSWERS.md`; one line per
question is enough (`Q1: B`, `Q5/7/8: okay`). **"Yes" accepts the
recommendation**; where a question offers lettered options, "okay" means the
recommended option. This file is final for this round; nothing will be
appended to it.

## Your round-1 answers (background, written by the agent)

The answers arrived on screen, so no `GRILL-R1-ANSWERS.md` exists.
Transcribed here so the record is complete.

| Q | Your answer | Settled as |
| --- | --- | --- |
| Q1 | General purpose; motivated by rstsr, but hiprc is a standalone project | the generated tier covers the whole pinned cudarc surface; rstsr is the first customer and the integration test |
| Q2 | S-a | the compat safe tier is a set of aliases; differences are listed |
| Q3 | Yes | inside the hiprc crate, feature `import-as-cuda`, sub-gated by module features |
| Q4 | A pass after bindgen and after the safe/result wrappers exist; Rust preferred, Python if it does the job better; **build-time codegen not allowed** | never codegen in `build.rs` (implementation: Q3) |
| Q5 | Okay; pin 0.19.10; add the rule that `import_as_cuda` promises no semver compatibility and follows cudarc's version, so the pin may move without a hiprc minor bump | pin and no-semver rule (wording: Q9) |
| Q6, Q7 | Okay | HIPIFY-derived mapping plus overrides; no version axis, no version constants |
| Q8, Q9 | Asked back: is specialized translation better for the exception types and functions? | answered by the experiment below; decided in Q1 and Q2 |
| Q10, Q11 | Okay | all ten ABI nodes; eleven module pairs plus `types` |
| Q12 | Accept | no FFI change for the wrapper's sake |
| Q13 | Yes | `hiprc::import_as_cuda` |
| Q14 | Yes, approximately; could it be `use hiprc::import_as_cuda as cudarc;`? | answered below; recipe in Q9 |
| side | Re-check "x86_64-only today" and whether an architecture-independent refactor is possible, valid and sound | findings below; decision in Q10 |
| side | libloading can be updated to 0.9 without a minor version bump | settled; ordering in Q10 |

## New facts since round 1

Reports: `notes/hiprc-arch-independence-facts.md`,
`notes/hiprc-generator-and-ci-facts.md`, `notes/cudarc-facts.md`. Evidence:
`evidence/deviceptr-translation-*`, `evidence/alias-scope-probes.txt`.

**1. `use hiprc::import_as_cuda as cudarc;`** (rustc probes). It renames the
path only inside the module where it is written. A crate-root alias does not
reach submodules at all, not even for expression paths (`E0433`); imports are
module-scoped. A cfg-gated alias at the top of each module that imports cudarc
keeps every existing `use cudarc::…` line working unchanged (in rstsr-cuda:
62 files, one line each).

**2. The device pointer, measured** (rstsr-cuda, no source change, first
compiler pass; "L1"/"L2" are scratch edits saved in
`evidence/deviceptr-translation-experiment.diff`):

| Level | What the compat layer does | Statements to adapt in rstsr-cuda |
| --- | --- | --- |
| alias | `CUdeviceptr` is hiprc's pointer everywhere | 6 shown, 7 in total |
| L1, integer only | `CUdeviceptr` is `u64`; result adapters convert | 6 (the same count, at other places: hiprc's safe tier hands out raw pointers) |
| L2, integer plus traits | L1 plus cudarc-shaped `DevicePtr`/`DevicePtrMut` traits, blanket-implemented over hiprc's | **2** |

- The two left under L2 are hiprc's inherent `CudaSlice::leak()` and
  `CudaStream::upgrade_device_ptr()`, which return and take a raw pointer and
  cannot be re-shaped outside hiprc.
- cudarc: `DevicePtr::device_ptr` and `DevicePtrMut::device_ptr_mut` return
  `(CUdeviceptr, SyncOnDrop)`; hiprc's return `(*mut c_void, SyncOnDrop)`.
- Scale of the type: 82 cudarc functions and 19 structs in
  `driver`/`runtime::sys`; 57 functions and 13 structs in hiprc's `hip::sys`.
  Of the 82 cudarc functions, 35 are alias-able today and would become
  generated wrappers.
- Translating the type alone buys nothing (L1); the gain is in the traits.

**3. hiprc and architectures.**

- The claim stands: with `hip` on, hiprc does not compile for
  `aarch64-unknown-linux-gnu` (15 errors, confirmed by `cargo check`): 6 from
  `double2(__m128d)`, 9 from `i8` used where aarch64 has `c_char = u8`
  (`hip/result.rs`, `hiprtc/result.rs`). `build.rs` also searches only
  `lib/x86_64-linux-gnu`.
- **The current `double2` is wrong for by-value calls on x86_64.** The
  2026-12-10 decision assumed C++ `double2` travels in one SSE register. It
  travels in two (`xmm0`, `xmm1`) on every ROCm and DTK snapshot: shown with
  `clang++`, `g++`, and the disassembly of `librocsparse.so`. Rust's
  `#[repr(transparent)] double2(__m128d)` sends it packed in `xmm0`, so a
  callee reads `y` from `xmm1` and gets garbage. Affected: 4 hipSPARSE
  functions (`hipsparse{C,Z}{csr2csr_compress,nnz_compress}`, the tolerance
  argument) and 8 DTK-only hipSOLVER ones. The other ~1,800 uses are through
  pointers and unaffected. This is the subagent's finding (compiler probes and
  disassembly; it also follows from the SysV classification); the agent has not
  re-run it.
- A portable `#[repr(C, align(16))] struct double2 { pub x: f64, pub y: f64 }`
  matches the C++ ABI on x86_64 for every node, matches on aarch64 for ROCm
  7.0+, and is what cudarc binds (in `cublas`, `cufft`, `cusolver`,
  `cusparse`; cudarc's `driver` has no `double2`). It is a generator change
  (`normalize_vector_types`) plus regeneration; `new`/`x()`/`y()` can stay
  next to the public fields. Residual: pre-7.0 and DTK headers on aarch64
  would pass the value in integer registers (moot: ROCm publishes x86_64 only
  through 10.2; DTK on aarch64 is unverified for the bound versions).
- Platforms: MI300A is an x86_64 APU, not Arm; Instinct GPUs target x86_64
  hosts today, with an Arm host bring-up underway upstream.

## Questions

❓ **Q1** - **The device pointer: translate or alias?** Round-1 Q8/Q9 left this
open. Two designs.
- **A, alias only**: `CUdeviceptr` is hiprc's pointer in `sys`, `result` and
  `safe`. No extra code. Every cudarc idiom `ptr + offset`, `ptr as u64` is a
  compile error for the consumer (7 statements in rstsr-cuda), fixed with
  `wrapping_byte_add` and `.addr()`.
- **B, translate**: (i) `CUdeviceptr` is `c_ulonglong` in the compat `sys`
  tier, as in cudarc; (ii) the generator emits a wrapper for each provided
  `sys` function that carries `hipDeviceptr_t` (35 today), converting at the
  call; (iii) the compat `safe` tier owns cudarc-shaped `DevicePtr` and
  `DevicePtrMut` traits that return `CUdeviceptr`, blanket-implemented over
  hiprc's (two short hand-written traits). rstsr-cuda: 2 statements left.
  Necessarily still pointer-typed and listed in the report: hiprc's inherent
  `leak()`, `upgrade_device_ptr()`, `view_ptr*`, and the 13 structs with a
  device-pointer field (for example `CUDA_MEMCPY2D`).

➡️ B. `ptr + offset` on a device pointer is the idiom every cudarc consumer
writes, the cost is one generated wrapper family plus two small traits, and
the residue is explicit. A is the fallback if you want the FFI tier to stay
pure aliases.

---

❓ **Q2** - **Policy for exceptions**: Specialized translation exists only
through an explicit table in the generator. Each entry names the cudarc type,
the shape it is translated to, and the functions or traits affected; the
report lists every entry; a new entry needs a measured benefit like the one
above. Today the table has exactly one entry: `CUdeviceptr` with its two
traits. Everything else stays alias-or-report: the rebuilt flag types (round-1
Q8), `cublasLtMatmulAlgo_t`, `cutensorComputeDescriptor_t`, the handle
typedefs, the per-module `cudaDataType_t`. Structs with a device-pointer field
are not translated now; they can become a table entry if a consumer needs them.

➡️ Yes.

---

❓ **Q3** - **Generator implementation**: A second subcommand of
`bindings_generator`, in Rust (`cargo run -p bindings_generator -- compat`,
final name open), run after the bindings and the generated result tiers exist.
It reads the checked-in bindings with `syn` (the parser the result-tier
generator already uses), the fetched cudarc source at the pin, and the
name-map data. The study's Python tools stay the reference implementation and
do not enter hiprc. Mapping rules and table entries get unit tests in the
`generator` CI job.

➡️ Yes: Rust, one tool, no build-time codegen.

---

❓ **Q4** - **Safe-tier aliases: generated or hand-written?** The type and
trait alias list is generated from the snapshot plus a type-pair table in the
generator (about 30 pairs, such as `CudaContext` → `HipContext`,
`DnHandle` → `HipsolverHandle`), so the aliases and the parity report cannot
drift apart. The only hand-written code in the compat safe tier is the two
translated pointer traits of Q1.

➡️ Yes: generated aliases; hand-written only where translation needs judgement.

---

❓ **Q5** - **The parity check and its report**: For every public item of the
pinned cudarc surface, in the covered modules and all three tiers, the
generator writes one line with a status: `aliased`, `renamed-variant`,
`rebuilt-flag-type`, `translated`, `signature-differs`, `shape-differs`,
`missing`, the last three with the reason. Output is a generated markdown
report checked in under `docs/compat/cudarc-0.19.10.md`. CI regenerates the
module and the report and fails on any diff. That is the strictness: no
thresholds; the committed report is the baseline, and a new deviation can only
enter through a reviewed diff.

➡️ Yes, with the report under `docs/compat/`.

---

❓ **Q6** - **Where a safe-tier gap is closed**: Three places are possible.
(1) hiprc's native safe wrapper grows — only where HIP has a portable
equivalent that hiprc lacks, which is the 2026-12-09 parity policy, found by
the report, decided case by case and never just for the wrapper.
(2) The compat module adds inherent methods on hiprc types, feature-gated, for
CUDA-named raw accessors only: `cu_stream()`, `cu_event()`, `cu_function()`
(rstsr-cuda needs `cu_stream()`). The 2026-12-09 record says "HIP-native raw
accessors rather than CUDA-named aliases"; the new decision record narrows
that to `hip::safe` itself. Note the consequence: inherent methods are
crate-wide, so with the feature on they are callable from native code and show
up in completion.
(3) Inherent methods whose signatures differ from cudarc's are listed and
never wrapped: `new_event` flag type, `occupancy_max_potential_block_size`,
`set_attribute`, `end_capture`, `leak`, `upgrade_device_ptr`,
`PinnedHostSlice::as_slice`, ….

➡️ (1) case by case, (2) allowed for raw accessors, (3) listed only.

---

❓ **Q7** - **Result tier**: Generated aliases where the function is identical
after renaming. cudarc's `driver::result` and hiprc's `hip::result` share most
names (`malloc`, `memcpy_dtoh_async`, `launch_kernel`); cudarc's
`runtime::result` has its own names (`malloc_sync`, `memcpy_htod_sync`,
`get_mem_info`) and takes raw pointers, so it gets aliases only where a name
maps. Hand-written adapters only where a known consumer needs one: a dozen in
`driver::result` (memcpy/memset with `CUdeviceptr`, event and stream helpers)
and four in `nvrtc::result`, plus the emulations (`nvrtcGetSupportedArchs`)
that round-1 Q9 kept out of the `sys` tier. They are ordinary reviewed code,
and the report lists each with its reason. Everything else is `missing`;
`cublas`, `cusolver` and `cutensor` result tiers get no adapters until asked.

➡️ Yes.

---

❓ **Q8** - **Tests and CI**: Five additions.
1. `import-as-cuda` in the existing `check` matrix, so the module compiles on
   every ABI node with clippy and docs at `-D warnings`.
2. A compile-only test `tests/import_as_cuda_types.rs`: sizes and alignments,
   type identity (`import_as_cuda::driver::safe::CudaContext` is
   `HipContext`), a constant renamed on an enum.
3. A cudarc-shaped GPU test `tests/import_as_cuda_gpu.rs`, self-skipping
   without a GPU, like the existing ones: context, allocation, copies, event
   flags, hipRTC compile, module load, kernel launch, library handles. Run
   locally on your GPUs only.
4. The regeneration drift job of Q5.
5. `bindings_generator` unit tests for the mapping rules and the table.

➡️ Yes to all five.

---

❓ **Q9** - **Stability rule, version constant, consumer recipe**: The rule is
stated in the module docs, the crate docs and the README: `import_as_cuda`
follows the pinned cudarc version and promises no API stability across hiprc
releases, not even patch releases; the pin may move without a hiprc minor bump;
everything outside the module keeps normal semver. The module root exports
`pub const CUDARC_VERSION: &str = "0.19.10";` for consumers and diagnostics.
The documented consumer recipe is the cfg-gated alias in each module that
imports cudarc:

```rust
#[cfg(feature = "cuda")]
use cudarc;
#[cfg(not(feature = "cuda"))]
use hiprc::import_as_cuda as cudarc;
// every existing `use cudarc::…` line below stays unchanged
```

with explicit `use hiprc::import_as_cuda::…` lines as the alternative. No
facade crate and no macro from hiprc.

➡️ Yes.

---

❓ **Q10** - **hiprc-native follow-ups you raised** (outside the wrapper):
- **(a) libloading 0.9**, as its own small change before the wrapper, so
  `culib()` stops differing in the report.
- **(b) `double2` and architectures**: change `normalize_vector_types` to the
  portable `#[repr(C, align(16))] struct double2 { pub x, pub y }`, keeping
  `new`/`x()`/`y()`; regenerate; add the layout and field test; replace the
  hardcoded `i8` by `c_char` in `hip/result.rs` and `hiprtc/result.rs`; add
  `lib/aarch64-linux-gnu` in `build.rs`; add a compile-only
  `aarch64-unknown-linux-gnu` check job. Do it as a separate hiprc change
  before the wrapper: it fixes the by-value ABI mismatch and removes a shape
  difference from the report. Supporting aarch64 as a *tested* platform is not
  claimed.

➡️ Yes to both, in that order (a, b, then the wrapper).

---

❓ **Q11** - **Phasing**:
0. hiprc prerequisites: libloading 0.9; the `double2`/`c_char` change (Q10).
1. The decision record in `docs/decisions/`, with the code that implements it.
2. Generator `compat` pass: FFI tier for the eleven pairs plus `types`, the
   device-pointer entry, the report, the drift job, the compile matrix and the
   type tests.
3. Safe aliases, the translated pointer traits, the safe and result parity
   lines, and the `driver`/`nvrtc` result adapters.
4. The cudarc-shaped GPU test (local runs).
5. The rstsr-cuda port, in the rstsr repository: the per-module alias header
   and the HIP adaptations (with Q1 = B: 2 device-pointer statements, the
   `Xgesvd` fallback, `cublasLtMatmulAlgoCheck`, the descriptor comparison, the
   PTX error code, 2 event-flag casts).

➡️ Yes: steps 0 and 1 first, step 2 is the first wrapper change.

---

❓ **Q12** - **The decision record**: The outcome becomes
`docs/decisions/<date>-cudarc-compat-layer.md` in hiprc (immutable, newest
wins), superseding the positioning bullet of 2026-10-19 ("trait-level cudarc
compatibility is rstsr's job") and narrowing the raw-accessor wording of
2026-12-09. The agent does not write into hiprc unasked, so: (a) the agent
drafts the record and the README and lib.rs wording as files in this task
directory, and you move them; or (b) the agent writes them on a hiprc branch,
uncommitted.

➡️ (a), unless you say (b).

---

## Held for later

Nothing is expected to remain after these answers; what is left (subcommand
name, report layout) is settled in the implementing change.

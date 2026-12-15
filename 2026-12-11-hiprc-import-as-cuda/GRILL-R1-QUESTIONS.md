# Grill round 1 — architecture of hiprc's cudarc-compatible wrapper

Status: **stabilized 2026-12-12.** This file supersedes the on-screen version
and its addendum. Numbering Q1–Q14 is unchanged, so terse answers by number
work.

Answers go in `GRILL-R1-ANSWERS.md`; one line per question is enough
(`Q3: yes`, `Q1: <your words>`, ranges such as `Q2/4/6: okay`). **"Yes"
accepts the recommendation.** Questions that depend on these answers are held
for round 2 (list at the end).

## Given (your constraints)

- Native FFI (`src/*/sys/mod.rs`): frozen; changes only in "very important"
  situations.
- Native safe wrappers: not reworked; may grow.
- Compat wrapper, FFI tier: `use … as …` usual; must be auto-generated.
- Compat wrapper, safe tier: differences allowed; a parity check, strictness
  preferred but not required.

## Fact base (condensed)

Full reports: `README.md`, `notes/hiprc-generator-and-ci-facts.md`,
`notes/cudarc-facts.md`.

**Study (hiprc `14e5284`, cudarc 0.19.10, node `rocm-10020`)**

- FFI tier: 3441 public cudarc `sys` items in the eleven same-shaped modules;
  74 % have a hiprc counterpart under the mapped name, 69 % are drop-in
  aliases (`cublas` 83 %, `cusparse` 92 %, `driver` 51 %, `cublaslt` 40 %).
- Safe tier (`driver`/`runtime` ↔ `hip`): 164 of 197 methods and 20 of 20
  structs identical under renaming; 13 methods differ in signature, 20 are
  missing (mostly raw accessors and CUDA-context concepts).
- Result tier (`driver`/`runtime` ↔ `hip`): 35 of 92 functions identical.
- Prototype: 6.2k lines (5.7k generated). rstsr-cuda compiles against it with
  12 errors and no source change (62 of its 170 files import cudarc); 0 after a
  9-file port sketch. A cudarc-shaped smoke binary ran on the local GPU.

**hiprc pipeline**

- `bindings_generator` (Rust; bindgen 0.73 + syn + quote) runs bindgen per
  header snapshot into `target/bindings/<lib>-<node>.rs`, merges with `syn`
  into `src/<lib>/sys/mod.rs`, and emits **item-level** `#[cfg]` only. Ten ABI
  nodes: seven `rocm-*`, three `dtk-*`. It also generates `result.rs` for the
  uniform-status libraries. It needs no ROCm install; header snapshots are
  fetched by a script into an external directory.
- Edition 2024, MSRV 1.88, `libloading 0.8` (cudarc: 0.9). CI is compile-only
  on `ubuntu-latest` across all nodes (fmt, clippy `-D warnings`, doc
  `-D warnings`, CPU tests, generator tests); no GPU runner. Local machine:
  two `gfx1201` GPUs; your recorded strategy is "test locally with real GPUs;
  no GPU CI expected (compile-only CI is fine)".
- DTK nodes have no `hiptensor`, `hipfile`, `hipsparselt`, `rocprofiler`.
- hiprc is x86_64-only today (`double2` is an unconditional `__m128d`
  newtype; a decision record assumes x86_64 ROCm hosts).

**Existing hiprc decisions the wrapper touches**

- `2026-10-19-initial-design`: general-purpose crate — "rstsr is the
  motivating consumer but does not gate design"; "no vendor-abstraction trait
  layer inside hiprc — cudarc naming/shape kinship only"; "trait-level cudarc
  compatibility (rstsr's job, not hiprc's)"; unified `hip` module, no
  driver/runtime split.
- `2026-12-09-safe-wrapper-parity` (`hip::safe` only): mirror cudarc's safe
  names and semantics where HIP has a portable equivalent; no CUDA-context-only
  concepts; keep HIP-native raw accessors (`hip_stream`, `hip_event`,
  `hip_function`) "rather than CUDA-named aliases"; cudarc is **not pinned**
  for those audits ("each parity pass compares against the cudarc revision in
  use").
- `docs/decisions/`: immutable dated records, newest wins. The wrapper needs a
  new record and supersedes part of the initial design.

**cudarc**

- Latest release `0.19.10` (2026-09-24); rstsr-cuda requires `^0.19`, lockfile
  0.19.10. Breaking `sys` changes arrive **inside** the 0.19 line: 0.19.5
  changed the `culib()` return type, turned `CUmemAllocationHandleType` into a
  bitfield newtype and introduced library-version features; 0.19.10 did the
  same to `CUgraphInstantiate_flags`.
- Its generator has the same architecture as hiprc's (bindgen per version over
  downloaded NVIDIA headers, `syn` merge, `cfg` gates). `safe` and `result`
  are hand-written. `sys` files contain no hand-written items; the merge
  injects `culib`, `is_culib_present` and the function wrappers.
- Version axes: `cuda-XXXXX` (19) and library-version features
  (`cutensor-02006`, `nccl-02030`, `cudnn-09021`).
- Tiers: `sys + result + safe` for `cublas`, `cublaslt`, `cudnn`, `cufft`,
  `cufile`, `curand`, `cusolver`, `cusolvermg`, `driver`, `nccl`, `nvrtc`,
  `nvtx`; `sys + result` only for `cupti`, `cusparse`, `cutensor`, `runtime`;
  plus an untiered `types` module.

## Rust rules the design depends on (verified by compiling)

- Enum variants cannot be renamed by `use`; `Enum::CU_X` paths need associated
  constants, which also work as `match` patterns.
- Associated constants cannot be `use`-imported, and they belong to the type
  crate-wide (one `impl` per hiprc enum; must not collide with existing ones —
  bindgen emits such blocks for duplicate-discriminant C enum aliases).
- Inherent methods can be added only inside the defining crate and only under
  names the type lacks.
- Aliases cannot redirect lookups by symbol name (rstsr-cuda resolves some
  cusolver and cutensor symbols by CUDA name string).
- Same-named enum constants with different numeric values alias type-safely;
  hard-coded integers do not.

---

## Questions

❓ **Q1** - **Goal and scope**: Is the wrapper general-purpose rather than
rstsr-gated? hiprc's initial design positions the crate as general-purpose and
lists "trait-level cudarc compatibility" as rstsr's job; the wrapper takes over
the name-level half of that job.

➡️ Yes. The generated FFI tier covers the whole pinned cudarc surface wherever
a HIP counterpart exists, because generation does not care who consumes. The
hand-written tiers grow on demand with rstsr as the first customer, and
rstsr-cuda is the integration test: it must compile with cfg-switched `use`
lines plus a short, listed set of HIP adaptations. We do not promise that
arbitrary cudarc-dependent crates compile unchanged; what is not covered is
reported, not chased.

---

❓ **Q2** - **What "safe wrapper = parity check" means concretely**: Three
readings, differing in where the `use … as …` lines live.
- **S-b, consumer holds the aliases**: no compat code for the safe tier; the
  parity check guards hiprc's own safe API, and the consumer writes
  `use hiprc::hip::safe::HipContext as CudaContext;` for every cudarc-named
  import (in rstsr-cuda: 62 files).
- **S-a, hiprc holds the aliases**: a compat `safe` tier with the alias list
  for types and traits (`HipContext as CudaContext`, `HipSlice as CudaSlice`,
  `HipsolverHandle as DnHandle`); the consumer's
  `use cudarc::driver::{…}` becomes `use hiprc::import_as_cuda::driver::{…}`
  with identical item names. Member and signature differences are allowed and
  listed. A CI parity check compares hiprc's safe tier with the pinned cudarc
  API.
- **S-c, translation layer**: S-a plus hand-written adapters that erase
  signature differences (cudarc's `new_event(Option<CUevent_flags>)`, the
  `CUdeviceptr` shape, …).

➡️ S-a: aliases for names only; every member or signature difference is
listed, never hidden by an adapter inside the safe tier.

---

❓ **Q3** - **Placement, feature, and side effects**: One module tree inside
the hiprc crate — the only place where inherent impls on hiprc types are
legal — and no separate crate, no new dependency. One cargo feature,
`import-as-cuda`, off by default. Each sub-module is gated by the hiprc module
feature it needs (`driver` → `hip`, `cublas` → `hipblas`, `cublaslt` →
`hipblaslt`, `cusolver` → `hipsolver`, which already implies `hip`, `hipblas`,
`hipblaslt`, `hipsparse`; `cutensor` → `hiptensor`; `nccl` → `rccl`; …). Two
side effects to accept: (1) the renaming constants are inherent impls on
hiprc's own enums, so with the feature on, `hiprc::hip::sys::hipError_t::CUDA_ERROR_X`
is valid too; they are `#[doc(hidden)]` and listed in the compat report.
(2) No native file changes: `src/*/sys/mod.rs`, generated `result.rs`, and the
safe wrappers stay untouched.

➡️ Yes.

---

❓ **Q4** - **How and when the FFI tier is generated**: A pass of
`bindings_generator` that reads the **checked-in** merged bindings with `syn`
(`src/*/sys/mod.rs`), so it needs neither header
snapshots nor bindgen nor a ROCm install. Its output is checked in under
`src/import_as_cuda/`, marked generated, and under the same "never hand-edit"
rule as the bindings. A CI job regenerates it and fails on a diff (it needs
only the fetched cudarc source). Alternatives: build-time codegen in `build.rs`
(cudarc source must ship in the crate; rustdoc and IDEs see the code late), or
a tool outside `bindings_generator`.

➡️ Yes: a `bindings_generator` pass over the checked-in bindings, output
checked in, drift-checked in CI.

---

❓ **Q5** - **The cudarc pin and where its source comes from**: Pin the exact
patch version `0.19.10`, recorded once in the repo (as the ABI nodes are),
because cudarc ships breaking `sys` changes inside the 0.19 line. The generator
reads the cudarc crate source from the external snapshot directory, fetched by
a script like the ROCm headers (version and checksum recorded; nothing large
committed). Strict mirror: the generated tier provides exactly the pinned
surface, nothing added for convenience (the prototype's ~1.5k extra module-level
constants, which cudarc does not have, would go). Moving the pin is an explicit
change with its own diff to review.

➡️ Yes: pin `0.19.10`, fetched source with recorded provenance, strict mirror.

---

❓ **Q6** - **Source of the CUDA→HIP name mapping**: The name pairs come from
AMD's HIPIFY name tables, vendored as a data file with recorded provenance, plus
a small override table in the generator for what HIPIFY does not map (about 35
entries today: `cudaDataType_t`, `CUuuid`, `CU_EVENT_WAIT_*`, cutensor status
names, hipTensor data types, …). Alternative: a name table written from
scratch.

➡️ Yes: HIPIFY-derived data plus an override table; every override is a
documented HIP fact.

---

❓ **Q7** - **Version gating and version constants**: The wrapper has no cudarc
version axis of any kind — neither `cuda-XXXXX` nor the library-version
features (`cutensor-02006`, `nccl-02030`). An item exists exactly when its HIP
counterpart exists on the selected ABI node, with the node `cfg` copied from
the hiprc binding. No version constant is provided (`CUDA_VERSION`, `ncclVersion`,
…), so consumer code that branches on a cudarc version is re-gated by the
consumer on HIP.

➡️ Yes: availability by ABI node only; no version constants.

---

❓ **Q8** - **Items whose type shape differs** (`CUdeviceptr` integer vs
`hipDeviceptr_t` pointer, `double2`, `cublasLtMatmulAlgo_t` layout,
`cutensorComputeDescriptor_t` pointer vs value, handle typedefs, `culib()`'s
`libloading` version): Three rules. (1) Always alias hiprc's type and never
redefine a shape; the compat report lists each such item. (2) The alias target
is the type the module's hiprc functions take, even when that differs per
module (cudarc re-declares `cudaDataType_t` per module; hiprc's `cublas` and
`cusolver` take `hipDataType`, its `hiptensor` takes `hiptensorDataType_t`).
(3) Exception where the tier creates types, all generated: cudarc's flag
enums (`CUevent_flags`, `CUevent_wait_flags`, `CUmem_attach_flags`, about a
dozen), which hiprc binds as integer constants, are rebuilt as `#[repr(u32)]`
enums with those constants as discriminants; the two `bitfield_enum` newtypes
with `BitOr`/`BitAnd` (`CUgraphInstantiate_flags`,
`CUmemAllocationHandleType`) are rebuilt the same way, so
`sys::CUevent_flags::CU_EVENT_DISABLE_TIMING` keeps working.

➡️ Yes: alias to hiprc's shape, per-module targets, rebuild only the flag
types.

---

❓ **Q9** - **Purity of the generated FFI tier**: It contains only `pub use`
aliases (types, functions, constants, `culib`/`is_culib_present`), the
renaming constants (associated, plus module-level ones wherever cudarc itself
has them), the rebuilt flag types, and primitive type aliases. No wrapper
functions and no hand-written code, even for emulations the prototype wrote by
hand (`nvrtcGetSupportedArchs`, `cutensorGetCudartVersion`). A cudarc item
whose HIP counterpart needs a different signature is not provided in the `sys`
tier and appears in the report; if a consumer needs it, it is written once in
the compat `result` tier (round 2).

➡️ Yes: pure aliases in `sys`; signature-changing code lives in the higher
tiers or nowhere.

---

❓ **Q10** - **ABI-node coverage**: Generated for all ten nodes hiprc binds,
with item-level `cfg`s copied from the hiprc bindings. Inside the rebuilt flag
types the pass emits variant-level `cfg`s, a new capability of the compat pass
only; the bindings merge stays item-level. Module availability follows hiprc:
no compat `cutensor` on DTK nodes, floor versions as in `build.rs`.

➡️ Yes: all nodes, per-item and per-variant `cfg`s in the compat pass.

---

❓ **Q11** - **Module scope**: The eleven same-shaped pairs — `driver`,
`runtime`, `cublas`, `cublaslt`, `cusolver`, `cusparse`, `curand`, `cufft`,
`cutensor`, `nvrtc`, `nccl` — plus the untiered `types` module
(`CudaTypeName` ↔ `HipTypeName`). `runtime` is a second alias set over the same
`hip` types as `driver` (one type identity, as in hiprc). Tiers per module
follow cudarc (`cutensor`, `cusparse`, `runtime` have no `safe` tier). Out of
scope: the API-different pairs (`cudnn`↔`miopen`, `nvtx`↔`roctx`,
`cufile`↔`hipfile`, `cupti`↔`rocprofiler`) and `cusolvermg` (no counterpart).

➡️ Yes: eleven pairs plus `types`; the rest explicitly not covered.

---

❓ **Q12** - **Does anything qualify as a "very important" reason to touch the
native FFI?** The candidates are `hipDeviceptr_t` being a pointer while
cudarc's `CUdeviceptr` is an integer (6 adaptation sites in rstsr-cuda) and the
`double2` shape. Recommendation: no. `double2` is not a wrapper question (hiprc
is x86_64-only today); the device-pointer shape is adapted by consumers.

➡️ Yes: no FFI change for the wrapper's sake.

---

❓ **Q13** - **Naming**: Module `hiprc::import_as_cuda` (the name of the
feature request), feature `import-as-cuda`, inner module names and tiers as in
cudarc (`driver`, `runtime`, `cublas`, …; `sys`, `safe`, `result`), so that a
`use` line switches by changing only the crate path.

➡️ Yes.

---

❓ **Q14** - **How consumers switch**: hiprc documents this pattern and ships
nothing else for it: no facade crate, no macro, and the `[patch]` shim named
`cudarc` stays an evaluation tool.

```rust
#[cfg(feature = "cuda")]
use cudarc::{cublas, driver, nvrtc};
#[cfg(feature = "hip")]
use hiprc::import_as_cuda::{cublas, driver, nvrtc};
```

➡️ Yes: cfg-switched `use` lines in the consumer; no facade crate or macro
from hiprc.

---

## Held for round 2 (each depends on answers above)

1. Safe aliases generated from the snapshot plus a type-pair table, or
   hand-written (Q2, Q5).
2. The parity check: what is compared (names, signatures), where the baseline
   lives, the CI gate, and the generated compat report (Q2, Q4, Q5).
3. Where a safe-tier gap is closed: hiprc's native safe wrapper (growth),
   compat-only inherent methods, or listed only. Includes CUDA-named raw
   accessors (`cu_stream()`) against the 2026-12-09 record (Q2, Q3).
4. Result tier: aliases plus hand-written adapters, for which modules (Q2, Q9).
5. Tests and CI: compile matrix, a cudarc-shaped in-repo test, GPU runs local
   only (Q4, Q10).
6. Stability policy and the cudarc bump workflow (Q5).
7. Phasing of the delivery (Q1, Q11).
8. The decision record in hiprc `docs/decisions/`, and whether the agent may
   draft it there (all of the above).

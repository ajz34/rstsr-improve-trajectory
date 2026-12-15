# Implementation plan — `import-as-cuda` for hiprc

Agent-authored plan, 2026-12-12. **Nothing in it is implemented.** It records
what was agreed in the grilling (`GRILL-*.md` in this directory), what the
study verified, and how to build the feature step by step. Whoever implements
it should read the decision record draft first.

| item | value |
| --- | --- |
| hiprc baseline | `main` @ `6563bde` (0.1.1 plus PRs #3 and #4) |
| cudarc pin | 0.19.10 (tag `v0.19.10`, commit `ec1cac7`; the local checkout used by the study is exactly at this tag) |
| rstsr baseline (consumer) | `main` @ `03c3af30` |
| ABI node used for checks | `rocm-10020`; cudarc side `cuda-13040` |
| decision record draft | `DECISION-2026-12-12-cudarc-compat-layer.md` |
| doc drafts | `decision-wiring.md`, `README-section.md`, `lib-and-module-docs.md` |

## 1. Prerequisites

| prerequisite | status at 2026-12-12 |
| --- | --- |
| Portable `double2`, `c_char`, multiarch library directory (aarch64 compile) | **landed**: hiprc PR #3, commit `0e84021`; record `docs/decisions/2026-12-12-ffi-bindgen-fixes.md` |
| hiprc a standalone crate; `bindings_generator` its own workspace | **landed**: hiprc PR #4, commit `6563bde`. All commands below use `--manifest-path bindings_generator/Cargo.toml` |
| libloading 0.9 | **open**. hiprc still has `libloading = "0.8"`; cudarc uses 0.9. Needed only so that `culib()` returns cudarc's `Library` type. A small separate change; owner to assign; check MSRV 1.88 and the two link modes |

After PR #3 the study was repeated on the new baseline: the prototype compiles
with every module feature on `rocm-10020` (exit 0), and rstsr-cuda shows the
same errors as before (12 at `cuda-12060`, 14 at `cuda-13040`). Evidence:
`evidence/*hiprc-6563bde*`.

## 2. Order of work

| step | change | size | depends on |
| --- | --- | --- | --- |
| 0 | libloading 0.9 (prerequisite, owner to assign) | small | — |
| 1 | decision record, index row, amendment paragraphs, `AGENTS.md` rule | about 250 lines of docs | — |
| 2 | fetch script, generator pass, FFI tier, translation table, report, feature and wiring, CI, type test | the bulk | 0, 1 |
| 3 | safe tier: generated aliases, pointer traits, raw accessors; result-tier adapters | about 350 lines hand-written | 2 |
| 4 | cudarc-shaped GPU test | one test file | 3 |
| 5 | rstsr-cuda port, in the rstsr repository | about 80 changed lines in 9 files | 3 |

Step 1 is small and lands first, so the code is reviewed against an accepted
record (hiprc's rule). Steps 2 and 3 can be one pull request if the reviewer
prefers; they are separated here because step 2 alone is already reviewable
and useful.

## 3. Step 2: generator pass, FFI tier, report

### 3.1 Fetch script

`scripts/fetch-cudarc-source.sh [version]` (default `0.19.10`), modelled on
`fetch-rocm-headers.sh`:

- downloads `https://static.crates.io/crates/cudarc/cudarc-<version>.crate`;
- verifies the sha256 against a table kept in the script (one line per
  version; the first entry is filled in when the tarball is first fetched);
- extracts into `${HIPRC_CUDARC_DIR:-$HOME/rocm/downloads/hiprc-cudarc}/cudarc-<version>/`
  and writes `SOURCE` and `packages.tsv` (`<sha256>\t<url>`) beside it;
- reuses a cached tarball after verifying its sidecar.

GitHub HTTPS is unreliable on the maintainer's machine for `github.com`; the
crates.io static host is not affected. CI uses the same script.

### 3.2 Where the pass lives

New directory `bindings_generator/src/compat/`:

| file | content |
| --- | --- |
| `mod.rs` | entry point; `--compat-cudarc <dir>` or `HIPRC_CUDARC_DIR`; in this mode the generator runs only this pass (no header snapshots, no bindgen); `--only` keeps working |
| `cudarc_surface.rs` | parse `<dir>/src/**` with `syn`; public items of the paired modules and tiers, with `#[cfg]` evaluated for every `cuda-*` feature of the release taken together |
| `names.rs` | name mapping: exact table, then prefix rules, then the override table |
| `table.rs` | the translation table (section 3.4) and its checks |
| `ffi.rs` | FFI tier emission |
| `safe.rs`, `result.rs` | alias emission for the higher tiers |
| `report.rs` | the parity report |
| tests | unit tests with a small synthetic cudarc tree as fixture, so no network is needed |

Data file: `bindings_generator/data/hipify_map.tsv`, the 17,493-line table
extracted from AMD's HIPIFY (copy of `tools/data/hipify_map.tsv`). The
generator finds it relative to `CARGO_MANIFEST_DIR`, as it finds `releases.rs`.

Reference implementation to port: `tools/match_ffi.py` (779 lines),
`tools/match_safe.py` (452), `tools/gen_compat.py` (206), `tools/apilib.py`
(135), and the scanner `tools/api_scan/src/main.rs` (862 lines of Rust; its
cfg evaluation and item extraction can be reused almost directly). The Python
stays out of hiprc.

### 3.3 Mapping rules (FFI tier)

1. **Item selection.** Public items of cudarc's `<module>/sys/mod.rs`.
   Excluded: bindgen tag names (`*_st`, `*_enum`, `*_union`, `*_struct`,
   `*__bindgen_ty*`), versioned type aliases (`*_v2`), opaque tags, glob
   re-exports, modules. `_v2` *functions* (`cublasSgemm_v2`) are public C
   names and count. Not renamed: cudarc keeps `_v2` names, so the alias does.
2. **Name mapping.** Exact HIPIFY entry first; then the prefix rules
   (`cuMem… → hipMem…`, `CUmem… → hipMem…`, `cuda… → hip…`,
   `cublasLt… → hipblasLt…`, `cusolver… → hipsolver…`, `cusparse… → hipsparse…`,
   `curand… → hiprand…`, `cufft… → hipfft…`, `cutensor… → hiptensor…`,
   `nvrtc… → hiprtc…`); then the override table.
3. **Override table** (today's entries, from the study):
   `cudaDataType_t`/`cudaDataType_enum → hipDataType`, and in `cutensor`
   `→ hiptensorDataType_t` with the variant rule `CUDA_(R|C)_ → HIPTENSOR_`;
   cutensor status names (`CUBLAS_ERROR → HIPTENSOR_STATUS_CK_ERROR`,
   `CUDA_ERROR → …_HIP_ERROR`); `c_void` and unresolved types compared by
   spelling; `cutensorGetCudartVersion` never provided (hand-written adapter
   only).
4. **Status order.** `identical` → `near-identical` (pointer constness,
   `T*` vs `void*`, an enum argument spelled as its integer type) →
   `variants-renamed` → `const-as-variant` → `primitive-alias` →
   `flags-as-consts` → `subset` → `values-differ` → `differs` → `missing`.
   In the report: `identical`, `near-identical`, `const-as-variant`,
   `primitive-alias`, `subset`, `values-differ` appear as `aliased` (with a
   note; `values-differ` adds one line per differing constant);
   `variants-renamed` as `renamed-variant`; `flags-as-consts` as
   `rebuilt-flag-type`; table entries as `translated`.
5. **Emission.** `aliased`: `pub use crate::<hip module>::sys::<hip name> as <cudarc name>;`
   `variants-renamed`: `impl <type> { pub const <CUDA_NAME>: <type> = <type>::<hip name>; }`
   and a module-level `pub const` of the same name (associated constants
   cannot be `use`-imported); `flags-as-consts`: rebuilt `#[repr(u32)]` enum
   with cudarc's variants; the two bitfield newtypes rebuilt as cudarc binds
   them, with `BitOr`/`BitAnd`; `primitive-alias`: `pub type`. Nothing is
   emitted for `differs` and `missing`.
6. **Collision checks.** One `impl` per hiprc enum: skip a constant that
   bindgen already emits (duplicate-discriminant aliases, as in `rccl`) and
   one that the enum already has.
7. **`cfg`.** Every alias carries the item-level `cfg` of its hiprc target,
   verbatim. The compat layer has no `cfg` of its own beyond the module
   feature gates.
8. **Constants are mapped by name.** Values are not compared for admission
   (HIP returns and expects HIP values); differing values are reported.
9. **No version constants.** cudarc's `CUDA_VERSION` and friends are
   `missing`. (The prototype exported `CUDA_VERSION = 0` as a stopgap; that
   is dropped.)

### 3.4 Translation table

One Rust table in `compat/table.rs`:

```rust
pub(crate) struct Translation {
    pub cudarc: &'static str,
    pub hip: &'static str,
    pub shape: Shape,
    pub modules: &'static [&'static str],
    pub traits: &'static [TraitBridge],
}
pub(crate) struct TraitBridge { pub cudarc: &'static str, pub hip: &'static str }
pub(crate) enum Shape { IntegerAlias }

pub(crate) const TRANSLATIONS: &[Translation] = &[Translation {
    cudarc: "CUdeviceptr",
    hip: "hipDeviceptr_t",
    shape: Shape::IntegerAlias,
    modules: &["driver"],
    traits: &[
        TraitBridge { cudarc: "DevicePtr", hip: "DevicePtr" },
        TraitBridge { cudarc: "DevicePtrMut", hip: "DevicePtrMut" },
    ],
}];
```

Rules T1–T7 are in the decision record. The generator enforces them by
failing when:

- a shape is not in the closed set, or an entry names a function;
- the hip type is not a pointer alias, or the cudarc type is not an integer
  alias, or their sizes differ (the size is also asserted in the generated
  code: `const _: () = assert!(size_of::<CUdeviceptr>() == size_of::<hipDeviceptr_t>());`);
- a bridged trait is missing on either side, or its signatures differ in more
  than the pointer type;
- a provided `sys` function mentions the hip type but has no wrapper.

Wrapper shape (generated, `cfg` copied from the hip function):

```rust
pub unsafe fn cuMemcpyHtoDAsync(
    dst: CUdeviceptr,
    src: *const c_void,
    num_bytes: usize,
    hStream: CUstream,
) -> CUresult {
    unsafe { crate::hip::sys::hipMemcpyHtoDAsync(dst as usize as *mut c_void, src, num_bytes, hStream) }
}
```

An out-parameter `*mut CUdeviceptr` goes through a local `hipDeviceptr_t` and
is written back converted. Expected volume: 35 wrappers today (the cudarc
`driver::sys` functions with `CUdeviceptr` that have an identical hip
signature; 28 more have a different signature and are not provided).

### 3.5 Output layout (all checked in)

```
src/import_as_cuda/
    mod.rs                 generated: module docs, CUDARC_VERSION, gated `pub mod`s
    types_gen.rs           generated
    variant_consts.rs      generated
    <m>/mod.rs             hand-written: docs, `pub mod` lines
    <m>/sys.rs             hand-written: wiring (`pub use` of the hip `sys` glob and of `sys_gen`)
    <m>/sys_gen.rs         generated
    <m>/result.rs          hand-written wiring; adapters only in driver and nvrtc
    <m>/result_gen.rs      generated, where items match
    <m>/safe.rs            hand-written: driver (traits, accessors), cusolver (`cu()`, `Debug`), nvrtc (adapters)
    <m>/safe_gen.rs        generated, where items match
docs/compat/cudarc-0.19.10.md              generated
```

Rule for `AGENTS.md`: files ending in `_gen.rs` are generated; everything else
is hand-written and limited to what the adapter rule admits.

### 3.6 Parity report

`docs/compat/cudarc-0.19.10.md`, generated: a header (cudarc version, sha256
of the tarball, the translation table), one table per module and tier with
columns `cudarc item | status | hiprc item or reason | nodes`, and a count per
status. No date and no commit hash in the file, so that regeneration is a
no-op diff.

### 3.7 Crate wiring

- `Cargo.toml`: `import-as-cuda = []` (no dependencies; sub-modules are gated
  by the hiprc module features).
- `src/lib.rs`: the module line and the doc section from `lib-and-module-docs.md`.
- `[package.metadata.docs.rs]`: add `import-as-cuda` so the module appears on
  docs.rs.

### 3.8 CI

| job | change |
| --- | --- |
| `check` matrix | add `import-as-cuda` to the feature list of the existing matrix, so every ABI node compiles the module; both link modes |
| `clippy`, `fmt`, `docs` | include `import-as-cuda` (docs with `-D warnings`) |
| `test-cpu` | run `--test import_as_cuda_types` with `-F import-as-cuda` and the module features |
| `generator` | unchanged commands; the new unit tests run with `cargo test --manifest-path bindings_generator/Cargo.toml` |
| new `compat-drift` | `scripts/fetch-cudarc-source.sh`; `cargo run --manifest-path bindings_generator/Cargo.toml -- --compat-cudarc ~/rocm/downloads/hiprc-cudarc/cudarc-0.19.10`; `cargo fmt --all`; `git diff --exit-code` |

### 3.9 Type test

`tests/import_as_cuda_types.rs` with `#![cfg(feature = "import-as-cuda")]`,
no GPU:

- type identity: `TypeId::of::<import_as_cuda::driver::safe::CudaContext>() == TypeId::of::<hip::safe::HipContext>()`, and the same for the other aliased types;
- `size_of::<sys::CUdeviceptr>() == 8`;
- a renamed constant exists and equals its hip constant;
- a rebuilt flag type has size 4 and supports `|`;
- every enabled compat module is reachable by `use`.

## 4. Step 3: safe tier and result adapters

Hand-written files, in total about 350 lines; all of it exists in the
prototype's `proto-template/` and is to be reviewed line by line:

| file | content | lines |
| --- | --- | --- |
| `driver/safe.rs` | `DevicePtr`/`DevicePtrMut` traits (cudarc's signatures, blanket `impl` over hiprc's traits, conversion only); `cu_stream`, `cu_event`, `cu_function` | about 60 |
| `driver/result.rs` | `DriverError`; `CUresult::result()`; `malloc_async`, `free_async`, `memset_d8_async`, `memset_d8_sync`, `memcpy_htod_async`, `memcpy_dtoh_async`, `memcpy_dtod_async`; aliases for `free_host`, `launch_cooperative_kernel`, `launch_kernel`, `malloc_host`; `event::{create, record, destroy}`; `stream::{wait_event, destroy}` | 85 |
| `nvrtc/result.rs` | `NvrtcError`; `nvrtcResult::result()`; `create_program`, `compile_program`, `destroy_program`, `get_program_log` | 62 |
| `nvrtc/safe.rs` | `Ptx = CodeObject` with `from_src`, `from_binary`, `from_file`, `to_src`, `as_bytes`; `CompileOptions`; `CompileError`; `compile_ptx_with_opts` | 113 |
| `cusolver/safe.rs` | `DnHandle::cu()`, `Debug for DnHandle` | 19 |
| `cusolver/mod.rs`, `nvrtc/mod.rs` | `culib()`, `is_culib_present()` | 17, 14 |

The pointer traits in the measured form (the L2 experiment,
`evidence/deviceptr-translation-experiment.diff`):

```rust
pub trait DevicePtr<T>: DeviceSlice<T> {
    fn device_ptr<'a>(&'a self, stream: &'a CudaStream) -> (sys::CUdeviceptr, SyncOnDrop<'a>);
}
impl<Inner: crate::hip::safe::DevicePtr<T>, T> DevicePtr<T> for Inner {
    fn device_ptr<'a>(&'a self, stream: &'a CudaStream) -> (sys::CUdeviceptr, SyncOnDrop<'a>) {
        let (p, guard) = crate::hip::safe::DevicePtr::device_ptr(self, stream);
        (p as usize as u64, guard)
    }
}
```

Generated alias files (`safe_gen.rs`, `result_gen.rs`) come from a type-pair
table in the generator. The prototype's verified pairs:

- `driver::safe`, same names: `DeviceSlice`, `ExternalMemory`, `HostSlice`,
  `LaunchArgs`, `LaunchConfig`, `MappedBuffer`, `PinnedHostSlice`, `Profiler`,
  `PushKernelArg`, `SyncOnDrop`, `UnifiedSlice`, `UnifiedView`,
  `UnifiedViewMut`, `ValidAsZeroBits`, `profiler_start`, `profiler_stop`
  (`DevicePtr` and `DevicePtrMut` become the compat-owned traits);
- `driver::safe`, renamed: `HipContext → CudaContext`,
  `HipEvent → CudaEvent`, `HipFunction → CudaFunction`,
  `HipGraph → CudaGraph`, `HipModule → CudaModule`, `HipSlice → CudaSlice`,
  `HipStream → CudaStream`, `HipView → CudaView`, `HipViewMut → CudaViewMut`;
  `types::DeviceRepr` under its own name;
- `cublas`: `HipBlas → CudaBlas`, `HipblasError → CublasError`;
  `cusolver`: `HipsolverHandle → DnHandle`,
  `HipsolverError → CusolverError`; `nvrtc`: `HipRtcError → NvrtcError`;
  `types`: `HipTypeName → CudaTypeName`.

The generator derives candidates by `Cuda → Hip` renaming and keeps what the
signature check accepts, so the final list comes from the generator. The
prototype mirrored no higher tier for `cublaslt`, `curand`, `cufft`, `nccl`,
`cusparse`, `cutensor`; the parity table (`evidence/safe_summary-hiprc-6563bde.md`)
says what will match there (for example `curand`: 3 traits, 1 struct;
`nccl`: 4 structs, 1 trait, 1 enum, 2 methods; `cufft`: 2 structs, 1 enum,
1 method).

Every adapter is reported `adapted` with its reason.

## 5. Step 4: GPU test

`tests/import_as_cuda_gpu.rs`, `#![cfg(feature = "import-as-cuda")]`,
self-skipping without a usable device, written only with `import_as_cuda`
names, in the style of cudarc's tests: context and stream, allocation and
copies (through `DevicePtr` and the result adapters), event flags,
`compile_ptx_with_opts` plus module load and kernel launch, one cuBLAS and one
cuSOLVER call. Run locally only; CI is compile-only.

## 6. Step 5: rstsr-cuda port (rstsr repository)

Baseline rstsr `03c3af30`. Sketch: `proto/rstsr-cuda-hip-port-sketch.diff`
(9 files, +77/−22), which reached 0 errors at `cuda-12060` and 2 at
`cuda-13040` against the old prototype. Work items:

1. Alias header in each of the 62 modules that import cudarc (one cfg-gated
   line each), or explicit `use hiprc::import_as_cuda::…` lines.
2. Two device-pointer statements (`buffer.rs`, `creation.rs`: `leak()` and
   `upgrade_device_ptr` keep the pointer).
3. `new_event` flag type: two `as u32` casts.
4. `cublasLtMatmulAlgoCheck`: use the heuristic result as the only check.
5. `cusolverDnXgesvd`: a real `?gesvd` fallback (the sketch's stub is not
   one), or gate the path by ABI node.
6. Compute descriptors compared by address: compare by value.
7. Error constant `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`: compiles once the
   constant is mapped by name; the PTX JIT path itself does not exist on HIP.
8. Symbol lookups by CUDA name (`cusolver_x_symbols`, cutensor descriptors
   through `dlsym`): must go through hiprc functions; aliases cannot help.
9. `cuda-13040`-only constants (`CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT`,
   `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH`): no HIP counterpart; gate.
10. Check whether rstsr-cuda reads `cudarc::driver::sys::CUDA_VERSION`; if it
    does, switch to rstsr-cuda's own feature gates.

Integration command (not committed; `[patch.crates-io] cudarc = { path = "<shim>" }`
with a shim that re-exports `hiprc::import_as_cuda`):

```text
CUDARC_CUDA_VERSION=12060 cargo check -p rstsr-cuda --lib --no-default-features --features cuda-12060
```

Expected before the port: 12 errors; after: 0 at `cuda-12060`, 2 at
`cuda-13040` (item 9).

## 7. Acceptance checklist for steps 2 and 3

From the hiprc repository root, with `<mods>` = `-F hip -F hiprtc -F hipblas -F hipblaslt -F hipsolver -F hiptensor -F hipsparse -F hiprand -F hipfft -F rccl`:

- [ ] `scripts/fetch-cudarc-source.sh` succeeds offline from the cache and verifies the sha256.
- [ ] `cargo run --manifest-path bindings_generator/Cargo.toml -- --compat-cudarc ~/rocm/downloads/hiprc-cudarc/cudarc-0.19.10` regenerates the module and the report.
- [ ] A second run leaves `git diff` empty, including after `cargo fmt --all`.
- [ ] `cargo check -F rocm-10020 -F import-as-cuda <mods>` and the same for every other `rocm-*` and `dtk-*` node pass.
- [ ] `cargo clippy --all-targets -F rocm-10020 -F import-as-cuda <mods> -- -D warnings` passes (not verified in the prototype).
- [ ] `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -F rocm-10020 -F import-as-cuda <mods>` passes (not verified in the prototype).
- [ ] `cargo test -F rocm-10020 -F import-as-cuda <mods> --test import_as_cuda_types` passes.
- [ ] `cargo test --manifest-path bindings_generator/Cargo.toml` passes, including the table tests.
- [ ] `cargo check --target aarch64-unknown-linux-gnu -F import-as-cuda <mods>` passes.
- [ ] The report has one line for every public cudarc item of the covered modules and tiers, and the counts match `evidence/ffi_summary-hiprc-6563bde.md` and `evidence/safe_summary-hiprc-6563bde.md` within a few items (the Rust pass compares types more strictly than the Python).
- [ ] The rstsr-cuda check (section 6) gives 12 errors before the port.
- [ ] GPU test passes on the local gfx1201 devices.
- [ ] `AGENTS.md`, `README.md`, `bindings_generator/README.md`, and the decision records carry the texts from `plan/`.

## 8. Risks

| risk | mitigation |
| --- | --- |
| The published crate differs from the studied git tag | the pass is written against the tarball; the report is compared with the study's numbers |
| Item-level `cfg` of hiprc and cudarc's `cuda-*` gates describe different node sets | the compat layer copies hiprc's `cfg`; `subset` status; the type test runs per node in CI |
| A wrapper converts integer and pointer unsoundly | conversions only in generated wrappers and the two traits; a unit test checks the emitted text; size assertion |
| Blanket `impl`s stop compiling when hiprc changes a trait | the `check` matrix catches it; the bridged traits are few |
| Blanket `allow` attributes hide warnings in generated code | decide each lint under `-D warnings`; none kept without a reason |
| The report churns with formatting or ordering | stable sort, no dates or hashes in the file |
| Consumers read the integer/pointer split wrong | the README and the report name the pointer-typed residue |
| Three CUDA-named methods become visible to native callers | documented in the record; feature-gated |

## 9. What the study verified, and what it did not

Verified, on hiprc `6563bde`:

- the prototype (Python-generated aliases plus hand-written adapters) passes
  `cargo check` with all module features on `rocm-10020`;
- rstsr-cuda against the prototype, unchanged: 12 errors at `cuda-12060`,
  14 at `cuda-13040`;
- with the port sketch (measured on hiprc `14e5284`, before PR #3): 0 errors at
  `cuda-12060`, 2 at `cuda-13040`;
- the device-pointer levels: 7, 6, 2 statements (hiprc `14e5284`).

Not verified:

- `cargo fmt`, `clippy -D warnings`, and `rustdoc -D warnings` over the
  prototype;
- compilation on the other ABI nodes and on DTK nodes;
- any runtime behavior on a GPU;
- the Rust generator (it does not exist); the Python reference is the only
  implementation;
- that the crates.io tarball of 0.19.10 equals the studied tag;
- the type-pair list for `safe_gen.rs` beyond the modules the prototype
  mirrored (`driver`, `cublas`, `cusolver`, `nvrtc`).

## 10. Defaults chosen while writing the plan, beyond the agreed text

These three points refine the grilling's wording. They are easy to change
before step 1 lands.

1. **Adapters in any tier, status `adapted`.** The grilling said the safe tier
   holds no hand-written code except the pointer traits, and that adapters
   live in the result tier. The prototype needs hand-written adapters in
   `nvrtc::safe` (`Ptx`, `CompileOptions`, `compile_ptx_with_opts`) and the
   module helpers `culib`/`is_culib_present`. The record therefore states one
   rule for all tiers: hand-written only where a known consumer needs it, each
   listed as `adapted`.
2. **Constants are mapped by name.** A same-named constant with a different
   value is provided and reported. The prototype withheld it, which left one
   of the 12 rstsr-cuda errors (`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`).
3. **Report baseline.** cudarc at the pin with all its `cuda-*` features
   evaluated together, hiprc with all ABI nodes together.

## 11. Details left to the implementing change

Names of the generator files; the exact report layout; whether steps 2 and 3
are one pull request; the sha256 table of the fetch script; the docs job's
feature list.

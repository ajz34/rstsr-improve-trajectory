# hiprc's generator, build script, tests and CI (facts for the grilling)

Subagent report (`hiprc-gen-facts`, model `zai-coding-cn/glm-5.4`), 2026-12-12,
read-only survey of `/home/a/rstsr_pack/hiprc` at `b6711af` (0.1.1). Paths are
relative to the hiprc checkout. Verbatim except for this header.

### 1. `bindings_generator/`
- **Language & layout**: Rust binary crate (edition 2024, `publish = false`,
  workspace member in `Cargo.toml:20–22`); deps in
  `bindings_generator/Cargo.toml:7–14`: `bindgen 0.73`, `syn 2`, `quote 1`,
  `proc-macro2 1`, `prettyplease 0.2`, `clap 4`, `anyhow 1`. Sources: `main.rs`,
  `snapshots.rs`, `modules.rs` (18 configs incl. `hipblas_common`), `merge.rs`,
  `result_gen.rs`, plus root `releases.rs` included at `main.rs:21–22`.
- **Inputs & per-node versioning**: Reads `<dir>/manifest.tsv`
  (`<label>\t<relative include dir>`) from `--headers-dir` or
  `HIPRC_HEADERS_DIR` (`main.rs:73–80`, `snapshots.rs:29–66`); default snapshot
  dir on disk is `~/rocm/downloads/hiprc-rocm-headers`
  (`scripts/fetch-rocm-headers.sh:53`, 7 ROCm + 3 DTK entries). Labels starting
  with `dtk-` map to `AbiFamily::Dtk`, others to `AbiFamily::Rocm`;
  `hip/hip_version.h` supplies `hip_version` (`snapshots.rs:53–58,108–140`).
  `select_for_module` (`snapshots.rs:93–105`) maps each snapshot containing
  `module.header` via `feature_for` (`releases.rs:35–102,136–140`) to one ABI
  node (`rocm-06040`..`rocm-10020`, `dtk-25040`..`dtk-26100`), keeping the
  newest snapshot per node interval and skipping releases lacking the header.
- **How `src/<lib>/sys/mod.rs` is produced**: `module_order`
  (`main.rs:176–214`) orders reuse owners first. For each snapshot,
  `run_bindgen` (`main.rs:216–289`) runs `bindgen` (C++17,
  `-D__HIP_PLATFORM_AMD__=1`, `EnumVariation::Rust { non_exhaustive: false }`)
  on `src/<lib>/sys/wrapper.h` into `target/bindings/<lib>-<label>.rs`, then
  applies text normalizations (`normalize_vector_types`, `normalize_pre_v7`,
  `normalize_dtk` at `main.rs:272–286,301–582`). `merge_bindings`
  (`merge.rs:502–890`) parses raw files with `syn`, unifies param names across
  identical fn ABI shapes (`merge.rs:234–262,631`), replaces reused types with
  `pub use crate::<owner>::sys::<Name>` (`merge.rs:633–729`), wraps each fn in
  a `OnceLock`+`libloading` / `extern "C"` adapter (rejecting variadics;
  honoring `#[link_name]` outside ROCm-only gates;
  `merge.rs:42–93,745–759`), appends `BINDINGS_*` consts and
  `is_lib_present`/`lib`, writes atomically, and runs
  `rustfmt --edition 2024` (`merge.rs:887–906`). If `result_status_type.is_some()`,
  `result_gen::generate_result` (`result_gen.rs:222–389`) also generates
  `src/<lib>/result.rs`.
- **Per-node `#[cfg]` gates**: **Item-level only** (whole
  struct/enum/union/type/const/static/impl/use/fn/re-export), never
  enum-variant or struct-field level (`merge.rs:277–289,546–628,705–759`).
  `runs()` groups consecutive identical token streams; `features_for()`
  (`merge.rs:126–164`) splits runs at the ROCm/DTK family boundary, extending
  any segment reaching its family's newest snapshot forward via
  `features_from()`; `gate_for()` (`merge.rs:265–274`) omits `#[cfg]` only when
  all 10 nodes across both families are covered.
- **RCCL associated-const aliases**: found at
  `src/rccl/sys/mod.rs:377–391` (`impl ncclDataType_t { pub const
  ncclChar/ncclDouble/ncclFloat/ncclHalf/ncclInt = ...; }`). **Not
  custom-generated**: `bindgen` itself emits these `impl` blocks for
  duplicate-discriminant C enum aliases under `EnumVariation::Rust` (verified
  in `target/bindings/rccl-7.2.4.rs:219–232`);
  `merge.rs:614–618,737–743` collects `Item::Impl` verbatim into
  `collected.misc` and re-emits them item-gated.
- **CUDA→HIP name mapping (HIPIFY or hand table)**: **Not found** in
  `bindings_generator/` or `src/` (`README.md:17–18` and
  `docs/decisions/2026-10-19-initial-design.md:30,82` state hiprc is not a
  compatibility layer).

### 2. `build.rs`
- **Linking mode & cfgs**: Includes `releases.rs` (`build.rs:9`).
  `require_linking_mode` (`build.rs:600–635`) enforces ≥1 linking mode when any
  module is enabled and forbids `dynamic-loading` + `dynamic-linking`
  together. `fallback-dynamic-loading` without either explicit mode emits
  `cargo:rustc-cfg=feature="dynamic-loading"` (`build.rs:343–350`). Declares
  `check-cfg` for `hiprc_family` (`"rocm"`/`"dtk"`), emits
  `cargo:rustc-cfg=feature="<node>"` and `hiprc_family="<family>"`, plus
  `HIPRC_ABI_NODE`, `HIPRC_ABI_FAMILY`, `HIPRC_ABI_MAX_HIP_NODE`,
  `HIPRC_DETECTED_VERSION`, `HIPRC_DETECTED_ROOT`, `HIPRC_BUILD_LIB_DIR` envs
  (`build.rs:367,405–441`).
- **Version detection** (`build.rs:326–403`): Rejects >1 `rocm-*`/`dtk-*`
  feature. Precedence: (1) explicit ABI feature; (2)
  `HIPRC_DTK_VERSION`/`HIPRC_DTK_ROOT`; (3) `dtk_from_hip_path`; (4)
  `HIPRC_ROCM_VERSION`/`HIP_VERSION`/`ROCM_VERSION`; (5) `hipconfig --path` or
  `/opt/rocm*` scan; (6) `/opt/dtk*` scan; (7) newest ROCm node
  (`rocm-10020`) with warning. Tracks 9 env vars via `rerun-if-env-changed`
  (`build.rs:354–366`).
- **Module compatibility checks** (`check_modules`, `build.rs:540–598`): Under
  DTK, rejects `DTK_ABSENT_MODULES` (`hiptensor`, `hipfile`, `hipsparselt`,
  `rocprofiler`, `:492`) and any module whose `src/<mod>/sys/mod.rs`
  `BINDINGS_DTK_VERSIONS` lacks the node (`:520–537`). Under ROCm, enforces
  `hiptensor >= rocm-07020`, `hipfile >= rocm-07140`,
  `rocprofiler >= rocm-07140`.
- **Library search paths**: Under `dynamic-linking` (`build.rs:637–758`),
  searches family-isolated roots, emitting `rustc-link-search=native=...` and
  `rustc-link-lib=dylib=<lib>` per enabled module. Runtime `dynamic-loading`
  lookup is in `src/lib.rs:178–234` (`HIPRC_LIB_<NAME>`,
  `HIPRC_BUILD_LIB_DIR`, `HIPRC_ROCM_LIB_PATH`/`HIPRC_DTK_LIB_PATH`, bare
  sonames).

### 3. Documented workflow for adding/updating a module
- **Sources**: `AGENTS.md:13–19`, `bindings_generator/README.md`,
  `README.md:147–156,189–261`, `scripts/fetch-rocm-headers.sh`,
  `docs/decisions/2026-12-09-pre-v7-ffi-shape-normalization.md`,
  `docs/decisions/2026-12-09-generated-result-tier.md`.
- **`AGENTS.md` rules**: Never hand-edit `src/*/sys/mod.rs` or
  `target/bindings/*.rs` (nor generated `src/*/result.rs` per
  `2026-12-09-generated-result-tier.md:23–24`); fix generator/wrapper/snapshot
  handling, regenerate, and run `cargo fmt --all`. Compare pre-7.0 vs 7.0+
  bindings and normalize only ABI-equivalent differences, keeping value/layout
  changes version-gated. Keep each committed binding file `< 10 MB`. Record
  durable decisions in `docs/decisions/`, never in `.agents/logs/`.
- **Running & environment**: **No ROCm or DTK installation required**
  (`bindings_generator/README.md:5`, `README.md:191–192`); requires Rust 1.88+,
  `libclang` (for `bindgen`), `rustfmt`, `curl`, and `dpkg-deb` (or `ar`+`tar`)
  (`README.md:149–155`). Fetch snapshots via
  `scripts/fetch-rocm-headers.sh` (official `-dev` `.deb`s for `6.4.4, 7.0.2,
  7.2.4, 7.14, 10.0, 10.1, 10.2` by default, `:797`; also `--source git`,
  `--from-install <root>`, `--dtk <ver>`), then run
  `cargo run -p bindings_generator -- --headers-dir <dir>` (optional
  `--only <mod>`, `--print-env`) and `cargo fmt --all -- --check`.

### 4. `tests/`, `examples/`, `debug/`
- **`tests/`** (18 test files + `tests/common/mod.rs`): one integration-test
  crate per library/concern, gated with `#![cfg(feature = "<lib>")]`:
  - *Compile-time/no-GPU (2)*: `hipblas_types.rs`, `pre_v7_ffi_types.rs` (plus
    unit tests in `src/hiptensor/result.rs:836–851` and `bindings_generator`).
  - *CPU/host-library (3)*: `roctx_cpu.rs`, `hipfile_cpu.rs`,
    `rocprofiler_cpu.rs` — no GPU required; self-skip if the `.so` is absent
    under `dynamic-loading`.
  - *GPU (13)*: `hip_core.rs` (also tests `hiprtc`), `hipblas_gpu.rs`,
    `hipblaslt_gpu.rs`, `hipfft_gpu.rs` (Xt test needs ≥2 GPUs),
    `hiprand_gpu.rs`, `hiptensor_gpu.rs`, `hipsolver_gpu.rs`,
    `hipsparse_gpu.rs`, `hipsparselt_gpu.rs`, `rocblas_gpu.rs`,
    `rocsolver_gpu.rs`, `miopen_gpu.rs`, `rccl_gpu.rs` (1- and 2-rank). Every
    GPU test calls `common::require_devices(N)` / `common::require_lib("<mod>")`
    (`tests/common/mod.rs:8–73`) and self-skips without a GPU or library; GPU
    runs use `-- --test-threads=1` (`README.md:168–177`).
- **`examples/`** (6 files, `Cargo.toml:110–133`): `alloc`, `streams`,
  `threading`, `unified_memory` (`hip`), `saxpy` (`hiprtc`), `fft` (`hipfft`).
  All call `HipContext::new(0)?` (require a GPU at runtime; compile-checked in
  CI).
- **`debug/`**: not tracked; gitignored (`.gitignore:31`) build artifact dir.

### 5. CI (`.github/workflows/ci.yml`, `release-plz.yml`)
- **OS & toolchain**: `ubuntu-latest` only; `dtolnay/rust-toolchain@stable`, plus
  `1.88.0` for `msrv` (`ci.yml:203–209`). No GPU, Windows, or static-linking
  jobs (no static-linking mode exists).
- **Matrix**: `check` (10 jobs, `:22–42`): all 7 `rocm-*` nodes with
  `fallback-dynamic-loading`, plus `rocm-07140` with `+f16`,
  `dynamic-loading`, and `dynamic-linking` over 14 modules; `check-hiptensor`
  (5 jobs, `:44–59`); `check-hiptensor-72` (`:61–67`); `check-hipfile`
  (`:82–88`); `check-dtk` (3 jobs, `:90–103`: `dtk-25040/26040/26100` + 13 DTK
  modules); `no-default-features` (`:130–136`); negative-rejection jobs
  (`:69–80`, `:211–222`, `:105–128`).
- **Checks**: `cargo check --all-targets` + MSRV 1.88; `fmt` (`:148–156`);
  `clippy` (`--all-targets ... -- -D warnings`, `:138–146`); `docs`
  (`RUSTDOCFLAGS=-D warnings cargo doc --no-deps`, `:158–166`); `test-cpu`
  (`cargo test --lib --tests -- --test-threads=1`, `:168–174`); `doctest`
  (`:176–182`); `generator` (`cargo test` + `clippy -D warnings` on
  `bindings_generator`, `:184–193`); `publish-dry-run` (`:195–201`);
  `link-flags` (`:224–235`). `release-plz.yml` is manual `workflow_dispatch`.

### 6. `docs/decisions/README.md`
- **Format/rules** (`docs/decisions/README.md:3–9`): immutable dated files
  `YYYY-MM-DD-<slug>.md` (never edited in place when changed; add a new dated
  record, link it from the superseded record, prepend to the newest-first
  `| Date | Record | Status |` table; newest wins). No formal template file;
  records follow `# YYYY-MM-DD — <Title>`, `Status: accepted.`, `## Context`,
  `## Decision`, `## Consequences`.
- **Existing records (23, newest-first, `docs/decisions/README.md:10–32`)**:
  2026-12-10 dtk-family-follow-ups, dtk-abi-family, abi-node-feature-names,
  review-driven-ffi-fixes; 2026-12-09 rocprofiler-module, miopen-module,
  rocblas-rocsolver-modules, hipsparse-module, hipsolver-module,
  generated-result-tier, hipsparselt-module, hipfile-module, rccl-module,
  roctx-module, hiptensor-module, shared-sys-base-types, hipfft-module,
  module-inventory, pre-v7-ffi-shape-normalization,
  pre-v7-hipblas-complex-types, safe-wrapper-parity, agent-artifacts;
  2026-10-19 initial-design.

### 7. `Cargo.toml`
- **Package**: `version = "0.1.1"` (`Cargo.toml:3`), `edition = "2024"` (`:4`),
  `rust-version = "1.88"` (`:5`), `libloading = "0.8"` (`:136`), optional
  `half = "2"` (`:135`; dev-dep `:139`).
- **Default features** (`Cargo.toml:48–55`): `hip`, `hiprtc`, `hipblas`,
  `hipblaslt`, `hiprand`, `fallback-dynamic-loading`.
- **ABI & linking features** (`Cargo.toml:61–79`): `rocm-06040`, `rocm-07000`,
  `rocm-07020`, `rocm-07140`, `rocm-10000`, `rocm-10010`, `rocm-10020`;
  `dtk-25040`, `dtk-26040`, `dtk-26100`; `fallback-dynamic-loading`,
  `dynamic-loading`, `dynamic-linking`.
- **Module & scalar features** (`Cargo.toml:82–108`): `hip = []`,
  `hiprtc = ["hip"]`, `hipblas = ["hip"]`, `hipblaslt = ["hip"]`,
  `hipfft = ["hip"]`, `hiprand = ["hip"]`, `hiptensor = ["hip"]`, `roctx = []`,
  `rccl = ["hip"]`, `hipfile = ["hip"]`, `hipsparselt = ["hip", "hipsparse"]`,
  `hipsolver = ["hip", "hipblas", "hipblaslt", "hipsparse"]`,
  `hipsparse = ["hip"]`, `rocblas = ["hip"]`, `rocsolver = ["hip", "rocblas"]`,
  `miopen = ["hip"]`,
  `rocprofiler = ["hip", "hipfile", "rccl", "roctx"]`, `f16 = ["dep:half"]`.

### 8. `src/hip/sys/mod.rs` vector types & `aarch64`
- Only `float2` (`:983–989`) and `double2` (`:979–982,6928–6947`) exist;
  `double4`/`float4`/other vector types are **not found**.
- `float2` is a portable `#[repr(C, align(8))]` `{ x: f32, y: f32 }` struct, but
  `double2` is an **unconditional**
  `#[repr(transparent)] pub struct double2(core::arch::x86_64::__m128d)` with
  `Default` and `new`/`x`/`y` using `core::arch::x86_64` intrinsics (emitted by
  `normalize_vector_types` at `main.rs:301–368`) and **zero `target_arch`
  cfgs**.
- **On `aarch64`**: compilation **fails unconditionally** whenever
  `feature = "hip"` is enabled (unresolved `core::arch::x86_64`);
  `docs/decisions/2026-12-10-review-driven-ffi-fixes.md:37–38,66–67`
  explicitly assumes x86_64 ROCm hosts.

## Addendum by the lead (read directly)

- `docs/decisions/2026-12-09-safe-wrapper-parity.md` (accepted): mirror
  cudarc's safe API names and semantics where HIP has a portable equivalent;
  do **not** add CUDA-context-only concepts; keep HIP-native raw accessors
  (`hip_stream`, `hip_event`, `hip_function`) "rather than CUDA-named
  aliases"; "cudarc is not pinned to a particular release: each parity pass
  compares against the cudarc revision in use"; scope `hip::safe` only.
- `docs/decisions/2026-12-09-generated-result-tier.md` (accepted): modules
  with `result_status_type` get a **generated** `src/<lib>/result.rs` (one
  wrapper per `sys` entry point, same name and signature, status mapped to
  `…Result<()>`), never hand-edited; hand-written `result.rs` remains the norm
  for `hip`, `hiprtc`, `hipblas`, `hipblaslt`, `hipfft`, `hiprand`,
  `hiptensor`, `hipsparselt`, `hipfile`, `roctx`.
- `docs/decisions/2026-10-19-initial-design.md` (positioning): "General-purpose
  public crate from day one (cudarc's positioning). rstsr is the motivating
  consumer but does not gate design; no vendor-abstraction trait layer inside
  hiprc — cudarc naming/shape kinship only (port-by-rename friendliness).";
  "trait-level cudarc compatibility (rstsr's job, not hiprc's)"; unified `hip`
  module (no driver/runtime split).

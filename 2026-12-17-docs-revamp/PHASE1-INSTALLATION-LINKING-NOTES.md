# Phase 1: Installation linking section (evidence and uncertainty)

Writer: MiniMax-M4 authored-doc writer (`phase1-install-link-writer`).
Repo: `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp`, HEAD `b9deb151`.
Files written (only these two, no commit):

- `book/docs/fundamentals/00-installation.mdx`
- `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/00-installation.mdx`

Scout used: one `deepseek-account/deepseek-flash` at reasoning effort `high`
(`phase1-install-link-writer/link-scout`), read-only. No other review agents.

## What was added

New H2 `## Linking a Backend into Your Project {#linking-a-backend}` at the end
of the page, with H3 subsections `{#openblas-complete-recipe}`,
`{#other-cpu-blas-backends}`, `{#cuda-linking}`, `{#hip-linking}`, and a closing
`:::info` that states the section makes no GPU runtime-validation claim.
`rstsr_meta.date` moved 2026-12-18 to 2026-12-19 in both files (the sibling page
`07-device_selection.mdx` already uses 2026-12-19). No new listings, no new
chapters, no Cargo/CI/runtime changes.

## Evidence for each claim

### Facade features

- `rstsr/Cargo.toml:39` default = `std`, `backtrace`, `rstsr-core/default`,
  `faer`, `faer_as_default`, `rstsr-openblas?/openmp`,
  `rstsr-cuda?/cuda-version-from-build-system`.
- Workspace device deps are `default-features = false` (`Cargo.toml:63-70`), so
  no facade feature turns on a device crate's own defaults.
- `openblas = ["dep:rstsr-openblas", "use_blas_traits"]` (`rstsr/Cargo.toml:54`);
  `linalg` forwards `rstsr-{openblas,mkl,blis,aocl,kml,accelerate}?/linalg`
  (`:97-105`); `dynamic_loading` and `ilp64` forward to the six CPU BLAS crates
  and tblis (`:119-135`).
- Verified by `cargo tree -e features -i rstsr-openblas`:
  - `--features openblas,linalg` gives the device crate `faer`, `linalg`, `openmp`.
  - `--no-default-features --features std,openblas,linalg` gives only `linalg`.
- `cargo check -p rstsr` passes for `--features openblas,linalg`,
  `--no-default-features --features std,openblas,linalg`, and
  `--features openblas,linalg,dynamic_loading` (compile only, no linking).

### OpenBLAS

- Link requirements and OpenMP runtime names (`gomp` Linux GNU, `omp` macOS LLVM,
  `vcomp` Windows MSVC): `crates-device/rstsr-openblas/readme.md:31-38`.
- Library file naming (`libopenblas.so` / `libopenblas.dylib`):
  `rstsr-ffi/rstsr-openblas-ffi/readme.md:163` (panic text) and the device readme.
- Versioned-only file (`libopenblas.0.dylib`) defeating `-lopenblas`: the
  repo's own build script comment, `crates-device/rstsr-openblas/build.rs:18-20`
  and `:87-118` (that script itself is dev-only and is not presented to users).
- `dynamic_loading` behavior, loader paths and `RSTSR_DYLOAD_OPENBLAS` /
  `RSTSR_DYLOAD`: `rstsr-ffi/rstsr-openblas-ffi/readme.md:14-24`,
  `src/cblas/loader.rs:33-61`; "resolve everything at runtime" including the
  OpenMP case: `crates-device/rstsr-openblas/readme.md:50`.
- Additive unification (a direct `rstsr-openblas` dependency cannot turn
  `openmp` off once the facade default enabled it): `readme.md:43-49` plus the
  weak-feature forwarding above.

### Other CPU BLAS backends

Link names come from the FFI crates' `LIB_NAME_LINK` constants in the sibling
repo `rstsr-ffi` (all six FFI crates render their readme through
`#![doc = include_str!("../readme.md")]`):

- MKL: `mkl_rt` (`rstsr-mkl-ffi/src/*/loader.rs:14`); threading-layer caveat
  (`rstsr-mkl-ffi/readme.md:52`).
- BLIS: `blis` (`src/blis_x86_64/loader.rs:14`) and `flame`
  (`src/{flame,lapack}/loader.rs:14`).
- AOCL: `blis-mt` (`src/blis/loader.rs:14`) and `flame`
  (`src/{flame,lapack,lapacke}/loader.rs:14`); `libflame` needs `libaoclutils`
  under dynamic loading (`rstsr-aocl-ffi/readme.md:27`).
- KML: `klapack_full` (`src/{blas,kblas,lapack,service}/loader.rs:14`), with
  `kblas` / `kservice` as extra dynamic-loading candidates; building
  `libklapack_full.so` is documented in `rstsr-kml-ffi/readme.md:78-159`.
- Accelerate: `#[cfg_attr(target_os = "macos", link(name = "Accelerate",
  kind = "framework"))]` in `rstsr-accelerate-ffi/src/lib.rs:5`, so no
  downstream link line; macOS 15.0+ for the default feature set
  (`rstsr-accelerate-ffi/readme.md:31-35`).
- Only `rstsr-openblas` has an `openmp` feature (grep over all device
  `Cargo.toml`), so no OpenMP line is prescribed for the others.

### CUDA

- Version precedence env > explicit feature > build system:
  `cudarc-0.19.10/build.rs:58-126, 157-181`; mirrored in
  `crates-device/rstsr-cuda/build.rs:91-124` and `Cargo.toml:55-65`.
- Multiple pins at once are a cudarc compile error: `rstsr-cuda/Cargo.toml:58-60`.
- Pin list `cuda-11040` .. `cuda-13040`: `rstsr/Cargo.toml:76-94`.
- Default loading mode `fallback-dynamic-loading` (no link-time dependency, no
  downstream build.rs): `rstsr-cuda/Cargo.toml:26-35`; cudarc emits link
  directives only under `dynamic-linking` (`cudarc/build.rs:187-250`).
- Runtime requirement wording: `rstsr-cuda/readme.md:7-13`.
- cuTENSOR: needs resolved CUDA >= 12.0 (`rstsr-cuda/build.rs:68-82`); dlopened
  at first use and the pip wheel's `libcutensor.so.2` is not probed
  (`rstsr-cuda/src/cutensor_wrap/mod.rs:58-63`, `tests/README.md:647-651`).
- `dynamic-linking` is device-crate-local (`rstsr-cuda/Cargo.toml:91-97`), not a
  facade feature.
- Cross-crate pin invisibility: `rstsr-cuda/build.rs:16-18`.
- Verified by compile: `cargo check -p rstsr --features cuda,linalg` on this
  CUDA-less host fails inside cudarc's build script with
  `` `nvcc --version` failed ``; with `CUDARC_CUDA_VERSION=12060`, with
  `--features cuda,linalg,cuda-12060`, and with
  `--features cuda,cutensor,linalg,cuda-12060` it compiles.

### HIP

- Rust 1.88 and the `=0.2.1` hiprc pin: `rstsr-hip/Cargo.toml:3-6, 29-37`;
  `readme.md:12-13`; `support.md:15-21`.
- Default runtime loading, no toolkit needed to build, loader path
  `/opt/rocm/lib`: `rstsr-hip/readme.md:15-17`, `support.md:21`;
  hiprc falls back to the newest ABI node with a warning when nothing is
  detected (`hiprc/build.rs` main, "no ROCm or DTK installation found").
- `hiptensor` optional and off by default, facade `hiptensor` implies `hip`:
  `rstsr-hip/Cargo.toml:48, 54`; `rstsr/Cargo.toml:68`.
- `dynamic-linking` not usable (final link fails on HIP):
  `rstsr-hip/support.md:66-70`.
- `docs` feature pins `rocm-07140` for toolkit-less builds, device-crate-local:
  `rstsr-hip/Cargo.toml:50-52`, `readme.md:50-57`.
- Verified by compile: `cargo check -p rstsr --features hip,linalg` and
  `--features hip,hiptensor,linalg` succeed on this host (which does have
  `hipconfig`, so this is not a toolkit-less proof).

## Deliberately not written

- No `RSTSR_DEV`, `RSTSR_OPENMP_LIB`, `REST_EXT_DIR`, `MKLROOT`/`AOCL_ROOT`
  build-script wiring, test entry binaries, `--test-threads`, or
  `RSTSR_HIP_REQUIRE_TWO_GPUS` in user-facing text.
- No claim that any GPU/driver/toolkit combination was run and validated; the
  closing admonition states this explicitly.
- No universal BLAS link name; the table is per backend and points at the FFI
  crate docs.
- The stale `book/dev/dev-install.mdx:134` claim and the `version = "0.8"`
  example in `rstsr-openblas/readme.md:46` were not used.

## Uncertainties left in the text

- The non-OpenBLAS link names are the FFI crates' link constants; which file
  provides them depends on the installation. The page says so and links the
  FFI docs rather than asserting a file layout.
- `cargo:rustc-link-arg=<absolute path>` for a versioned-only OpenBLAS mirrors
  what the repository's own build script does; it was not re-verified for a
  downstream binary here.
- HIP loader-path environment variables (`HIPRC_ROCM_LIB_PATH`, `HIPRC_LIB_<NAME>`)
  exist in hiprc but were not listed, to keep the section short; the page points
  at the support document instead.

## Finalizer pass: dispositions of `PHASE1-INSTALLATION-LINKING-REVIEW.md`

All four required findings and both optional minors were applied in EN and ZH
after re-verifying each against source. No manifest, code, CI or runtime change.

1. **Major, CUDA link-time mode also needs cuTENSOR.** Applied. Source check:
   `rstsr-cuda/Cargo.toml:26-35` always enables cudarc's `cutensor` feature and
   `:97` maps `dynamic-linking = ["cudarc/dynamic-linking"]`; cudarc 0.19.10
   `build.rs:240-249` emits `cargo:rustc-link-lib=dylib=cutensor` under
   `dynamic_linking` whenever any cutensor feature is active, and its
   `link_searches()` (`:335-402`) adds only CUDA/cuDNN locations, no cuTENSOR
   directory. The link-time bullet now states that `-lcutensor` is emitted and
   that the separate cuTENSOR library must be on the link search path and the
   runtime loader path even without the facade `cutensor` feature.
2. **Medium, CUDA support boundary and version-source wording.** Applied, all four
   sub-points. Sources: `rstsr-cuda/readme.md:9` and `rstsr/readme.md:66-67`
   ("CUDA 12.x or 13.x for the default feature set"); cudarc
   `build.rs:112-127` precedence env > explicit feature > build system, with
   `nvcc --version` only in the build-system branch; `rstsr/readme.md:54-57`
   ("With `default-features = false`, choose one of `cuda-XXXXX` or
   `cuda-version-from-build-system` explicitly"); multiple explicit pins only,
   one `CUDA_VERSION` const per pin (cudarc `src/driver/sys/mod.rs:200-237`).
   The 11.4 to 11.8 pins are now marked as outside the support statement.
3. **Medium, OpenBLAS `openmp` opt-out scope and the earlier "always".** Applied.
   Sources: `crates-device/rstsr-openblas/readme.md:50` and the matrix at
   `:54-61` (OpenMP-built + `openmp` off + no OpenMP runtime: links, threading
   API panics), matching `src/threading.rs:30-38`. The opt-out bullet is now
   scoped to a pthread-built OpenBLAS with the OpenMP-built caveat added, and
   the pre-existing `openmp` feature bullet (EN/ZH `### rstsr-openblas`) now says
   "must be linked in link-time mode ... with `dynamic_loading` it is resolved at
   run time instead".
4. **Medium, nonstandard/versioned OpenBLAS needs runtime lookup too.** Applied.
   New bullet: the search-path line and path linking fix the link step only, the
   binary records the SONAME (Linux) or install name (macOS), so the directory
   must be on `LD_LIBRARY_PATH` / `DYLD_LIBRARY_PATH` or baked in with
   `cargo:rustc-link-arg=-Wl,-rpath,<dir>` on Linux and macOS. Placeholder path
   only, no local path. Evidence for the repository's own practice:
   `crates-device/rstsr-openblas/build.rs:16-20,31-34,174-179`.
5. **Optional minor, cuTENSOR loader names.** Applied. cudarc
   `src/lib.rs:204-241` (`get_lib_name_candidates`) probes the unversioned name
   and `.{major}` variants (for example `libcutensor.so.12`), not the library's
   own `.so.2`; the bullet now says "one of the probed names" and gives the
   CUDA-major example.
6. **Optional minor, KML caveat scope.** Applied. `klapack_full` is the
   `LIB_NAME_LINK` in both modes (`rstsr-kml-ffi/src/{blas,kblas,lapack,service}/loader.rs:14`),
   so the clause moved out of the dynamic-loading bullet into its own bullet; the
   FFI readme's advice to link `libkblas` into `libklapack_full` under dynamic
   loading is kept there (`rstsr-kml-ffi/readme.md:78-84,159`).

Residual: the review's evidence-limit note stands. The book listings resolve the
published `rstsr 0.10.4` line, so the 72 listing tests are not an end-to-end link
test of the `0.11.0-alpha.1` snippets; the writer's `cargo check` runs were
compile-only, and no GPU runtime was exercised.

## Build and test results

- `cd book && npm run clear && npm run build`: success, both locales
  (`en`, `zh-hans`); new anchors `linking-a-backend`, `openblas-complete-recipe`,
  `other-cpu-blas-backends`, `cuda-linking`, `hip-linking` present in
  `build/docs/fundamentals/installation.html` and in the zh-hans output.
- `cd book && cargo test --offline -- --test-threads=1`: fails to link on this
  host without link flags (undefined `cblas_dgemm`, `dsygv_`, `dpotrf_`), which
  is the published-crate OpenBLAS link requirement and unrelated to this change.
  With `RUSTFLAGS="-l openblas -l gomp -l lapack"` the same command passes:
  12 test binaries, 72 tests, 0 failures.
- `git diff --check`: clean. `git status --short` shows only the two page files.

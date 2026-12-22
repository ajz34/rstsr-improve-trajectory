# Phase 1: Installation linking follow-up — independent review

- Reviewer: `phase1-install-link-review` (independent subagent, reasoning high)
- Date: 2026-12-19
- Repo/base: `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp`, base `b9deb151`
- Scope: `PHASE1-INSTALLATION-LINKING-NOTES.md` and the two-file diff (`book/docs/fundamentals/00-installation.mdx`, `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/00-installation.mdx`), plus targeted source/manifests.
- Read-only: no RSTSR edits, no commits, no nested agents.
- Verdict: **Request small changes before commit** — 1 Major, 3 Medium, 2 optional Minor. No Critical. No broad rewrite, new matrix, GPU test, or extra agent is needed.

## Findings

### 1. Major — CUDA link-time mode also requires the separate cuTENSOR library at link time

**Where:** `book/docs/fundamentals/00-installation.mdx:268` (EN), `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/00-installation.mdx:264` (ZH).

The bullet says the device crate's `dynamic-linking` feature "links the installed toolkit". It omits
that this mode also emits `-lcutensor`, so the separate cuTENSOR library must be available at link
time even when the facade `cutensor` feature is off. The preceding bullet (EN 267 / ZH 263)
correctly says `libcutensor` is a separate download and not part of the CUDA toolkit.

**Evidence:**

- `crates-device/rstsr-cuda/Cargo.toml:26-35` always enables cudarc's `cutensor` feature;
  `:97` maps `dynamic-linking = ["cudarc/dynamic-linking"]`. I verified with
  `cargo tree -p rstsr-cuda --features dynamic-linking -e features -i cudarc --edges normal --offline`
  that cudarc features `cutensor`, `dynamic-linking`, and `fallback-dynamic-loading` are active
  together in the normal graph.
- cudarc 0.19.10 `build.rs:240-248` emits `cargo:rustc-link-lib=dylib=cutensor` whenever any
  cutensor feature is active, under `#[cfg(feature = "dynamic-linking")]` invoked at `:150-151`.
  Its `link_searches()` (`:335-402`) only adds CUDA/CUDNN paths, not cuTENSOR.
- Therefore a user following EN 268 / ZH 264 without cuTENSOR installed (even with
  `features = ["cuda", "linalg"]` and no `cutensor` feature) gets a link failure. The pip wheel's
  versioned `.so.2` does not satisfy `-lcutensor` either (the preceding bullet notes cudarc does not
  probe that soname).

**Fix (EN 268; mirror in ZH 264):** add a sentence such as:

> `rstsr-cuda` always enables cudarc's cuTENSOR feature, so this mode also emits `-lcutensor`: the
> separate cuTENSOR library must be on the link search path as well (and on the runtime loader path),
> even without the facade `cutensor` feature.

If link-time mode is intended to work without cuTENSOR, `rstsr-cuda` would separately need to make
cudarc's `cutensor` feature optional; that is a code/manifest change outside this docs diff.

### 2. Medium — CUDA support boundary and version-source wording

**Where:** `book/docs/fundamentals/00-installation.mdx:264-266` (EN), `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/00-installation.mdx:260-262` (ZH).

Four small issues in the same block:

1. **Support boundary missing.** `crates-device/rstsr-cuda/readme.md:9`, `readme.md:66-67`, and
   `rstsr/readme.md:66-67` all say CUDA 12.x or 13.x for the default feature set. The new section
   says only "supported by `cudarc`" (EN 266 / ZH 262) and lists the 11.4–11.8 pins (EN 265 / ZH 261)
   with only the cuTENSOR compile-out caveat. A reader can infer that CUDA 11.x is supported. Carry
   the 12.x/13.x boundary into the book (or update the readmes if 11.x is now intended to be
   supported).
2. **`nvcc` wording is too absolute.** EN 264 / ZH 260 says default features make cudarc's build
   script run `nvcc --version` and need `nvcc` on `PATH`. cudarc's precedence is env var, explicit
   pin, then build system (`cudarc 0.19.10 build.rs:112-127`); setting `CUDARC_CUDA_VERSION` or naming
   a `cuda-XXXXX` pin avoids `nvcc`. The writer's own compile with `12060` / `cuda-12060` is
   consistent with that. Say `nvcc` is needed only when neither env var nor explicit pin is set.
3. **Pin-conflict scope.** "Enabling several of them at once" is true for multiple explicit
   `cuda-XXXXX` pins (one `CUDA_VERSION` const per pin, `cudarc 0.19.10`
   `src/driver/sys/mod.rs:200-237`), but the default `cuda-version-from-build-system` source does not
   conflict with one explicit pin. Say "explicit pins".
4. **`default-features = false` and version source.** The page's OpenBLAS opt-out pattern uses
   `default-features = false`; applied to CUDA, that also turns off the forwarded
   `cuda-version-from-build-system`. The root readme tells users to add
   `cuda-version-from-build-system` or a pin explicitly; the new CUDA bullets currently only say the
   build fails.

**Fix (suggested EN wording, mirror in ZH 260-262):**

- Version source: "The default features of `rstsr` forward `cuda-version-from-build-system` whenever
  `cuda` is on. `cudarc`'s precedence is `CUDARC_CUDA_VERSION` …, then an explicit `cuda-XXXXX`
  feature, then the build system; `nvcc --version` is called only by the build-system source, so
  `nvcc` must be on `PATH` only when neither of the first two is set. With none of the three
  (including `default-features = false` without a pin or `cuda-version-from-build-system`), the build
  fails inside that build script."
- Pins: "The pin features run from `cuda-11040` to `cuda-13040`; the 11.4–11.8 pins are outside the
  default 12.x/13.x support statement and compile the cudarc cutensor module out (below). Name at
  most one explicit pin: several explicit pins at once are a compile error in `cudarc` (the default
  build-system source does not conflict with a pin)."
- Loading: "A CUDA driver and toolkit supported by `cudarc` are needed at run time (CUDA 12.x or
  13.x for the default feature set, as the device readme states)."

### 3. Medium — OpenBLAS `openmp` opt-out omits the pthread/OpenMP caveat; earlier "always linked" conflicts with `dynamic_loading`

**Where:** EN `:220-227` and `:235`, plus `:159`; ZH `:216-223` and `:231`, plus `:158`.

The new opt-out bullet says "To drop the OpenMP link requirement, build the facade without its
default features". That is only valid for a pthread-built OpenBLAS. The crate readme states
(`crates-device/rstsr-openblas/readme.md:50,54-61`) that an OpenMP-built OpenBLAS with `openmp` off
still links but its threading API panics; `crates-device/rstsr-openblas/src/threading.rs:30-38` is
the matching runtime behavior. `dynamic_loading` (the next bullet) is the link-free route that also
covers an OpenMP-built OpenBLAS.

Separately, earlier EN 159 / ZH 158 still says an OpenMP runtime "must always be linked". The new
`dynamic_loading` bullet (EN 235 / ZH 231) says no link line is needed and everything including the
OpenMP symbols is resolved at run time, so "always" is no longer accurate for the page as a whole.

**Fix (both locales):**

- Qualify the opt-out bullet, e.g. "To drop the OpenMP link requirement for a pthread-built
  OpenBLAS, …"; add "with an OpenMP-built OpenBLAS, disabling `openmp` links but makes the threading
  API panic — keep `openmp` or use `dynamic_loading`".
- Qualify EN 159 / ZH 158, e.g. "must be linked in link-time mode (see the build.rs example below);
  with `dynamic_loading` it is resolved at run time".

### 4. Medium — OpenBLAS nonstandard/versioned installs: the link-time workaround does not cover runtime lookup

**Where:** EN `:203-204` and `:219`; ZH `:200-201` and `:215`.

The `rustc-link-search` line and the absolute-path `rustc-link-arg` fix the link step only. On
Linux, the resulting binary typically records the library SONAME (`libopenblas.so.0`); on macOS it
records the dylib install name (often `@rpath/libopenblas.0.dylib` for conda). For a nonstandard install, the
directory must also be on the runtime loader path (`LD_LIBRARY_PATH` / `DYLD_LIBRARY_PATH`) or baked
in as an rpath. The repository's own development build script does both link path and rpath for its
test binaries (`crates-device/rstsr-openblas/build.rs:16-20,31-34,87-118`), while the new user
recipe never mentions runtime lookup. The writer's notes also flag the absolute-path advice as not
re-verified for a downstream binary.

**Fix (EN 219; mirror in ZH 215):** add one sentence:

> Linking by path fixes the link step only: the binary records the library's SONAME (Linux) or
> install name (macOS), so keep the directory on the run-time loader path too (for example
> `println!("cargo:rustc-link-arg=-Wl,-rpath,/path/to/libdir");` on Linux/macOS, or set
> `LD_LIBRARY_PATH`/`DYLD_LIBRARY_PATH`). The `rustc-link-search` line is link-time only as well.

## Optional Minor (not blocking)

- **cuTENSOR loader wording (EN 267 / ZH 263).** The sentence says `LD_LIBRARY_PATH` "has to point
  at a directory that carries an unversioned name", while the same sentence correctly says
  CUDA-major variants are probed. cudarc's candidates include `libcutensor.so.{major}` (registry
  `src/lib.rs:218-241`), so "an unversioned name or a CUDA-major variant" is exact. The current
  advice is safe but stricter than needed.
- **KML caveat scope (EN 255 / ZH 251).** `libklapack_full` is the expected link name in both
  link-time and dynamic-loading modes, not only "under dynamic loading"; consider moving the KML
  clause out of that scope. The KML FFI readme additionally advises linking `libkblas` into
  `libklapack_full` under dynamic loading (`rstsr-ffi/rstsr-kml-ffi/readme.md:78-84,159`).

## What checked out

- **OpenBLAS:** `rstsr` default feature forwarding of `rstsr-openblas?/openmp`; workspace
  `default-features = false`; `openblas`/`linalg`/`ilp64`/`dynamic_loading` forwarding to six CPU
  BLAS crates; `openmp` only on `rstsr-openblas`; link names `openblas` + `gomp`/`omp`/`vcomp`;
  dynamic-loading search paths and `RSTSR_DYLOAD_OPENBLAS`/`RSTSR_DYLOAD` (`loader.rs:33-61`);
  versioned-only macOS file issue at link time (`build.rs:18-20,87-118`); "everything including
  OpenMP symbols resolved at run time" matches the device readme and `threading.rs` dynamic path.
- **Other CPU BLAS:** exact `LIB_NAME_LINK` values match the table — MKL `mkl_rt`, BLIS `blis` +
  `flame`, AOCL `blis-mt` + `flame`, KML `klapack_full`, Accelerate framework linked by the bindings
  (`rstsr-accelerate-ffi/src/lib.rs:5`); MKL threading-layer caveat, AOCL `libaoclutils`, KML
  `libklapack_full`, and Accelerate's macOS 15.0 requirement all match the FFI/device readmes.
- **CUDA:** default forwarding of `cuda-version-from-build-system`; env → explicit pin → build
  system precedence; pin list and multiple-explicit-pin compile error; default
  `fallback-dynamic-loading` links nothing and needs no downstream `build.rs`; `cutensor` implies
  `cuda`, requires CUDA >= 12.0, and 11.4–11.8 pins compile cudarc's cutensor module out; loader
  probes `libcutensor.so` and CUDA-major variants, not `.so.2`; `dynamic-linking` is device-crate
  local; cross-crate pin caveat matches `rstsr-cuda/build.rs:16-18`.
- **HIP:** Rust 1.88 / `hiprc =0.2.1` (workspace 1.82); `hip` and optional `hiptensor` implying
  `hip`; default hiprc `fallback-dynamic-loading` with no toolkit required to build; ABI fallback to
  newest ROCm node with warning (`hiprc 0.2.1 build.rs:392-403`, `releases.rs:35-82`); no downstream
  `build.rs`; runtime library path `/opt/rocm/lib`; `dynamic-linking` final link failure
  (`rstsr-hip/support.md:66-70`); `docs` feature pins `rocm-07140` and is not exposed by the facade.
- **Parity and policy:** EN/ZH sections have the same subsections, tables, code blocks, and info box;
  all five new anchors exist in both built HTML outputs; `rstsr_meta.date` is 2026-12-19 in both;
  no `RSTSR_DEV`, test-thread, or other test-only instructions; no GPU runtime-validation overclaim
  (the closing info box explicitly disclaims it).
- **Diff hygiene:** only the two page files are modified (date line plus appended section);
  `git diff --check` is clean.

## Evidence limits

- This was a read-only review; I did not re-run the book build, the 72 listing tests, or `cargo
  check`. I inspected the existing `book/build` HTML for both locales and the writer's evidence.
- `book/Cargo.lock` resolves published `rstsr 0.10.4` / `rstsr-openblas-ffi 0.6.1`; the listings also
  depend on the separate `lapack` crate (`book/listings/features-default/Cargo.toml`), which explains
  the `-l lapack` in the writer's RUSTFLAGS. So the 72 listing tests are not an end-to-end link test
  of the new `0.11.0-alpha.1` snippets; the writer's `cargo check` was compile-only. Source/manifest
  inspection found the recipe's link names consistent, but this remains a validation gap for the
  link step, not a newly found doc error.
- No GPU runtime was run (per the writer's evidence); the review does not ask for one.

## Commit verdict

**Do not commit the current two-file diff unchanged.** Apply findings 1–4 in both locales; all are
one- or two-sentence edits and do not require restructuring. After those edits, the diff is
commit-ready. Finding 1 is the only item that can alternatively be resolved by a separate
`rstsr-cuda` manifest change (making cudarc's `cutensor` feature optional); if that is intended, it
must land before the link-time mode described in EN 268 / ZH 264 is accurate.

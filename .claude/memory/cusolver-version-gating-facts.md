---
name: cusolver-version-gating-facts
description: How to gate a cuSOLVER routine on the CUDA version in rstsr-cuda (measured 2026-12-09, cudarc 0.19.10, toolkits 13.2 and 13.4) - cudarc::driver::sys::CUDA_VERSION is a compile-time const that follows all three version sources, but it is NOT a ceiling on what the loaded library exports (bindings declare every symbol and resolve lazily), so the authoritative gate is a per-symbol probe through cusolver::sys::culib() with the build const used only under dynamic-linking; two version features at once is a hard cudarc compile error (E0428), so `--all-features` cannot include the mirrors; cuSOLVER's own cusolverGetVersion is 12200 for toolkit 13.2, so no version number maps to a CUDA gate
metadata:
  type: reference
---

Measured on the 13.2 box, 2026-12-09 (`RSTSR_DEV=1` probe test, reverted):

| probe | result |
|---|---|
| `cudarc::driver::sys::CUDA_VERSION` | `13020` |
| `cuDriverGetVersion` | `13020` (driver 595.99.02) |
| `cusolverGetVersion`, `libcusolver.so.12.2.0.1` | `12200`, `cusolverGetProperty(MAJOR_VERSION)` = 12 |
| version `cfg`s in `cudarc/src/cusolver/sys/mod.rs` | 0 (501 `pub unsafe fn`, all unconditional, `culib().get(..)` per call, panics on a missing symbol) |
| `culib().get("cusolverDnX…")` on 13.2 | present: potrf, potrs, getrf, getrs, geqrf, larft, syevd, syevdx, gesvd, sytrs, trtri, geev, polar, stedc, sygvd, sygvdx; absent: **sytrf, hetrf, hetrs** |

Measured again after the owner installed 13.4 as `/usr/local/cuda`
(nvcc 13.4.92, `CUDA_VERSION` re-detected as `13040` after `cargo clean -p
cudarc`):

| probe | result |
|---|---|
| `libcusolver.so.12.3.4.7` exports | `Xsytrf`, `Xhetrf`, `Xhetrs` (+ their `_bufferSize`) — everything 13.2 had, plus these |
| a binary **built** against 13.2 calling `cusolverDnXhetrf` | works, right answer (`ZHESV` on a 2x2 Hermitian system) |

Why the const works: cudarc's `build.rs` prints
`cargo:rustc-cfg=feature="cuda-{major}0{minor}0"` for the env-var source and
for the nvcc probe too, so exactly one `#[cfg(feature = "cuda-…")] pub const
CUDA_VERSION` arm is active and it is the version the headers came from.
Precedence: `CUDARC_CUDA_VERSION` > explicit version feature > nvcc probe
(so `docs = ["cudarc/cuda-12060"]` pins docs.rs without a toolkit).

Consequences for gating a routine whose X entry has a CUDA floor:

- **the const is not a ceiling.** The bindings are version-independent: a
  binary built for 13.2 called a 13.4 entry and got the right answer. A
  `min <= CUDA_VERSION` test would therefore refuse working calls, so it is
  only correct where the loader resolves the symbols (`dynamic-linking`).
  Under the default `dynamic-loading` the gate must ask the loaded library:
  `cusolver::sys::is_culib_present()` + `cusolver::sys::culib().get(symbol)`,
  cached per symbol. rstsr-cuda implements this as
  `cusolver_wrap::version::generic_entry_available(min, symbol)`;
  `RSTSR_CUDA_GATE=x|legacy` pins an arm for tests and diagnostics (a
  `#[cfg(test)]` thread-local pin exists for the device suite).
- **never branch on a mirrored version feature** in code: the const also
  reflects `CUDARC_CUDA_VERSION`, which no feature can see. Features are for
  pinning (`rstsr-cuda` mirrors all 19, `cuda-version-from-build-system` by
  default; the facade forwards them).
- **two version features at once is a hard error**: cudarc defines
  `CUDA_VERSION` once per feature arm, so `cargo clippy --all-features` on
  `rstsr-cuda`/`rstsr` fails with `E0428: the name CUDA_VERSION is defined
  multiple times` (reproduced with a throwaway crate). CI must spell the
  feature sets out (`--all-features` only for the crates that do not mirror
  them).
- a version *number* is not a gate: cuSOLVER's own numbering is independent
  (12.2 for CUDA 13.2) and the driver can be newer than the toolkit.
- `cudarc::cusolver::sys::culib()` is `pub unsafe` under `dynamic-loading`,
  which rstsr-cuda's `fallback-dynamic-loading` implies; combining it with
  `dynamic-linking` is safe (dynamic linking wins, the probe compiles out).

A stale cudarc build after a toolkit swap keeps the OLD `CUDA_VERSION` (its
build-script inputs do not change): `cargo clean -p cudarc` re-detects it.

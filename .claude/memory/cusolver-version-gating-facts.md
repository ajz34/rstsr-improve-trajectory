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
| version `cfg`s in `cudarc/src/cusolver/sys/mod.rs` | **504** (corrected 2026-12-09 — the earlier "0, all unconditional" was wrong): every 13.x-gated entry is `#[cfg(any(feature = "cuda-13040"))] pub unsafe fn cusolverDnXsytrf(…)`, so the declaration itself is version-dependent |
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

- **the declaration is the first gate.** cudarc declares an entry only when
  *its* build resolved a new-enough toolkit, so
  `cudarc::cusolver::sys::cusolverDnXsytrf` is a compile error under
  `--features docs` (12.6) or any 13.2 pin — and CI builds with
  `CUDARC_CUDA_VERSION=12060`. Gating on rstsr's own mirrored features cannot
  fix it: the default `cuda-version-from-build-system` enables none of them
  while cudarc may still have declared the symbol.
- **the const is not a ceiling.** A binary built for 13.2 called a 13.4 entry
  and got the right answer, so a `min <= CUDA_VERSION` test would refuse
  working calls.
- **what rstsr-cuda does**: `cusolver_wrap/x_symbol.rs` declares the six
  affected prototypes itself (`IndefiniteBufferSize`, `IndefiniteFactorize`,
  `HermitianSolveBufferSize`, `HermitianSolve`), resolves them from the loaded
  library (`culib().get::<fn …>`, one `OnceLock` per entry) and calls through
  the pointers; `dynamic-linking` links the same prototypes instead (an old
  library is then a link error, which is that mode's contract). The pin
  `RSTSR_CUDA_GATE=x|legacy` lives in `cusolver_wrap/route.rs`, with a
  `#[cfg(test)]` thread-local override (`forced_gate`) for the device suite.
  No version number is compared anywhere in the default mode.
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

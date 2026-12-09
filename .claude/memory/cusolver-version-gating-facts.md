---
name: cusolver-version-gating-facts
description: How to gate a cuSOLVER routine on the CUDA version in rstsr-cuda (measured 2026-12-09, cudarc 0.19.10, toolkit 13.2) - cudarc::driver::sys::CUDA_VERSION is a compile-time-readable const that follows all three version sources (CUDARC_CUDA_VERSION, an explicit cuda-XXXXX feature, the nvcc probe), every cusolverDnX* symbol is declared unconditionally and resolved lazily so both routes always compile, the exact runtime gate is a symbol probe through cusolver::sys::culib() (public, dynamic-loading); cuSOLVER's own cusolverGetVersion is 12200 for toolkit 13.2 and cuDriverGetVersion can exceed the toolkit, so neither number maps to a CUDA version gate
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
| `culib().get("cusolverDnX…")` on 13.2 | present: potrf, potrs, getrf, getrs, geqrf, larft, syevd, syevdx, gesvd, sytrs, trtri, geev, polar, stedc, sygvd, sygvdx; absent: **sytrf, hetrf** |

Why the const works: cudarc's `build.rs` prints
`cargo:rustc-cfg=feature="cuda-{major}0{minor}0"` for the env-var source and
for the nvcc probe too, so exactly one `#[cfg(feature = "cuda-…")] pub const
CUDA_VERSION` arm is active and it is the version the headers came from.
Precedence: `CUDARC_CUDA_VERSION` > explicit version feature > nvcc probe
(so `docs = ["cudarc/cuda-12060"]` pins docs.rs without a toolkit).

Two consequences for gating a routine whose X entry has a CUDA floor:

- the compile-time test is `min <= cudarc::driver::sys::CUDA_VERSION`; the
  gate needs no mirrored feature, and `--all-features` stays safe;
  mirrored version features are for *pinning* (R9), and code must never
  branch on them (the const also reflects `CUDARC_CUDA_VERSION`, which a
  feature cannot see);
- the runtime test (binary built on a newer toolkit than the loaded library)
  must be a symbol probe, not a version compare: cuSOLVER's numbering is
  independent (12.2 for CUDA 13.2) and the driver can be newer than the
  toolkit. `cudarc::cusolver::sys::culib()` is `pub unsafe` under
  `dynamic-loading`, and rstsr-cuda's `fallback-dynamic-loading` makes cudarc
  emit that cfg.

Correction to the R7 record ("the version is not readable from us"): the
const is readable; only the *feature-mirroring* variant of gating is broken.

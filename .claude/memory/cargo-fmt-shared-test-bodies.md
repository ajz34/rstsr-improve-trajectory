---
name: cargo-fmt-shared-test-bodies
description: "cargo fmt -p rstsr-blas-traits never formats the shared test bodies under src/blas_tests_impl/ (not in that crate's module tree); only a device crate's fmt reaches them through the symlinked test targets (cargo fmt -p rstsr-openblas / --check), and that run also rewrites the symlinked files - so run the check through the device crates, and expect it to edit shared files"
metadata:
  type: feedback
---

The shared BLAS test bodies (`rstsr-blas-traits/src/blas_tests_impl/**`)
are compiled only inside the device crates (symlinked into their `tests/`),
so `cargo fmt -p rstsr-blas-traits` does not see them; `cargo fmt --check`
over the workspace or `cargo fmt -p rstsr-openblas` does — and the latter
**rewrites the symlinked shared files** in place (2026-12-06: it touched
`linalg_func/func_f64/mod.rs` and `func_c64/mod.rs`, a drift left by
`5cb15941` on `261203/cuda-linalg-w1` that the phase-8 gate missed because
it ran `cargo fmt -p rstsr-cuda` only — the CUDA crate did not symlink
those two files yet). Check through the workspace (`cargo fmt --check`),
and before committing, look at `git status` for files you did not mean to
touch. The two `mod.rs` files are still unformatted at `c513d2eb` (owner's
word pending).

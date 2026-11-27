---
name: rstsr-ci-clippy-all-targets-all-features
description: "rstsr CI clippy = `cargo clippy --all-targets --all-features -- -D warnings` on the current nightly: it compiles EVERY test target with the workspace-wide full feature set. Code that compiles under the per-crate default features can fail there (bare `&[]` against `.shape()` -> E0282, PR #175). Run the exact command before pushing."
metadata:
  type: reference
---

The `clippy` job (`.github/workflows/clippy.yml`) runs
`cargo clippy --all-targets --all-features -- -D warnings` at the workspace
root on the latest nightly. Two consequences a per-device gate misses:

- `--all-targets` compiles the device test binaries (`tests_linalg_func` of all
  five device crates) — `cargo clippy -p rstsr-<dev>` without it checks the lib
  only;
- `--all-features` turns on every member's features at once (the device `ilp64`
  / `lapacke` / `faer` / `sci` / `dynamic_loading` arms and every `rstsr-core`
  feature), so inference resolves against a different `PartialEq`/trait-impl
  set than the default-feature `cargo test` builds.

Case (2026-11-27, PR #175 first head `234c183`): 12/13 checks green, clippy
red with `E0282` at `assert_eq!(t.shape(), &[])` in
`blas_tests_impl/.../func_f64/norm.rs` — on **all five** devices, while the
same tests compiled and ran under the default features. No single device
feature (`ilp64`, `faer`, `lapacke`, `sci`) reproduced it; only the
workspace-wide `--all-features` did (trigger not isolated).

Rules:

- shape asserts spell an empty expected shape `&[] as &[usize]` (the core
  tests' idiom, `test_indexing.rs` / `test_tensordot.rs`); `&[2]`-style
  literals are fine (the integer literal fixes the element type);
- before a push, run the exact CI command locally (background job, ~2 min
  warm); `cargo clippy -p <crate> -- -D warnings` per device is not enough;
- see also [[rstsr-openblas-ilp64-ci]] (same job, `blas_int = i64` there).

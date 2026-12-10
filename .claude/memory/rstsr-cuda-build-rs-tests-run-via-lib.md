---
name: rstsr-cuda-build-rs-tests-run-via-lib
description: rstsr-cuda's build.rs #[cfg(test)] mod tests does run — lib.rs includes build.rs as a test module through #[path]; never call that guard inert.
metadata:
  type: project
---

`crates-device/rstsr-cuda/build.rs` ends with `#[cfg(test)] mod tests` (the cudarc
CUDA-version parser/precedence guards: `cudarc_spelling_parses`,
`other_spellings_are_refused`, `cutensor_bindings_track_the_cudarc_pin`). It looks inert,
because cargo never runs a build script's tests.

It is not: `src/lib.rs` (lines ~263-267) has

```
#[cfg(test)]
#[allow(dead_code)] // `main` and the env/nvcc resolution are the build's, not the tests'
#[path = "../build.rs"]
mod build_script;
```

so the file is compiled into the lib test target and the tests run under the ordinary
`cargo test -p rstsr-cuda --lib`. Verified 2026-12-10: `cargo test -p rstsr-cuda --lib
build_script` = 3 passed. Round-2 finding `R2-18` ("the parser guard never runs") was a
review error and was withdrawn; check `lib.rs` for the `#[path]` include before declaring a
build-script test inert.

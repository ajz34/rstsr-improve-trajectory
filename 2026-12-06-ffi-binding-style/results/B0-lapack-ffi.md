# B0 — pilot `rstsr-lapack-ffi` (results)

Branch `261206/unified-dyload-lapack` of `~/rstsr_pack/rstsr-ffi`, commit
`153a2da` (local, unpushed; PR against `RESTGroup` on the owner's word).
Base `ee7175b`. Upstream pinned at v3.12.1 (`6ec7f2bc4`); bindgen 0.73.2
(registry latest; already installed). Everything below measured 2026-12-06
evening, rustc 1.102.0-nightly, 16 threads.

## What landed

- `util_dyload.py`: new `dyload_main_unified` (one `mod.rs` per module;
  adapters per DECISIONS D3–D7; imports only what the module uses). Legacy
  `dyload_main` untouched.
- `rstsr-lapack-ffi/src/dyload.rs` (hand-written, `dyload_module!` macro ×
  5 blocks) + `src/dyload_impl.rs` (crate-independent helpers; symlink
  target from B1 on).
- `perform_bindgen.py`: emits unified + legacy, `--check` mode; legacy
  files are `rustfmt`-formatted explicitly (`cargo fmt` no longer reaches
  them outside the module tree — a gap the first `--check` run caught).
- Feature rename, readme (structure, measured profile hint with
  `incremental = false`), changelog v0.6.0, version 0.6.0, CI (per-crate
  clippy steps for both modes + `bindings-drift` job; bindgen pinned in
  the workflow only; upstream checkout at v3.12.1).
- Transition per PLAN §4 default: the five legacy files per module stay
  (symlink targets for openblas/blis/aocl/kml — verified: the linker
  crates still compile against them, e.g. `rstsr-openblas-ffi
  --features dynamic_loading` exits 0).

## Gates

- **G1 regeneration**: `perform_bindgen.py --check` → "all bindings up to
  date", run twice (idempotent). Caught and fixed the legacy-formatting gap
  on the way.
- **G2 compile matrix**: `cargo check` exits 0 for link mode (defaults),
  `dynamic-loading` (defaults), all-5-modules + `dynamic-loading` +
  `ilp64`, and + `lp64_as_int`; no warnings from generated code (the only
  cargo warnings are the pre-existing workspace-manifest ones). `cargo
  clippy --all-targets -D warnings` exits 0 in link mode and with all
  features. `cargo fmt --all -- --check` clean.
- **G3 coverage**: no `check_lapack_bindings.py` exists (erratum, below);
  substituted by `--check` plus the runtime tests and the fact that the
  extern declaration set is byte-identical (legacy files regenerated
  without content drift — only the stale `#![allow]` header of
  `dyload_initializer.rs` was refreshed).
- **G4 runtime**: `cargo test --features dynamic-loading` (default
  features): cblas and lapack playgrounds pass through the lazy lookup
  (`cblas_ddot` = 70.0, `dpotrf_` info = 0). The blas playground fails on
  `ddotsub_` **through the new diagnostic** — this machine's
  `libblas.so` alternative is OpenBLAS, which lacks netlib-only
  `ddotsub_`; today's code panics at the same call via bare
  `Option::unwrap()`, so semantics are preserved and the message is the
  improvement Q13 (i) asked for: `Missing symbol 'ddotsub_' in BLAS
  ('blas'), module 'rstsr_lapack_ffi::blas'. Loaded: ["libblas.so",
  "liblapack.so"]`. `lapacke`/`lapacke_utils` are not default features;
  this machine has no `liblapacke`, so their modules would exercise the
  no-library panic path (not forced here). Link-mode `cargo test` exits 0.
  The moved playground tests are now properly feature-gated — fixing
  lapacke's, which was ungated and broke `cargo test` in link mode before.
- **G5 numbers**: table below.
- **G6 docs**: readme + changelog + provenance (bindgen 0.73.2, upstream
  v3.12.1). **G7 review**: this branch is the review artifact; nothing
  pushed, nothing published (release-plz hold per PLAN §4 — the legacy
  files still ship in the package until B5's cleanup).

## Numbers (same script as the baseline, `probe/rstsr_ffi_build2.sh`)

| features | build s | rlib MB | incremental MB | on disk MB |
|---|---|---|---|---|
| default (link mode) | 0.4 | 0.8 | 16.1 | 17.7 |
| dynamic-loading (defaults) | 0.7 | 2.4 | 27.9 | 33.1 |
| + lapacke, lapacke_utils, dynamic-loading | 1.6 | 5.5 | 69.0 | 80.2 |
| dynamic-loading, debuginfo on | 0.8 | 6.3 | 32.1 | 45.2 |
| dynamic-loading, CARGO_INCREMENTAL=0 | 0.6 | 2.3 | 0 | 5.9 |

Against the baseline (`probe/README.md`, same commit of the bindings):

| dynamic-loading | baseline | B0 |
|---|---|---|
| build s (debuginfo off / on) | 1.9 / 2.7 | 0.7 / 0.8 |
| rlib MB | 31.7 / 108.8 | 2.4 / 6.3 |
| on disk MB | 152 / 385 | 33 / 45 |
| link mode on disk MB | 4 | 18 (+13.7, the accepted adapter cost) |

## Erratum and notes

- **Erratum**: `check_lapack_bindings.py` does not exist and never did —
  earlier rounds cited it as "the only automated checker" from a faulty
  fan-out report. The pilot gate is `--check` (G1) plus the runtime tests.
- The upstream checkout must be at the pinned revision while regenerating:
  my first run copied headers from `~/Git-Others/lapack` on master (newer
  than v3.12.1, has `lapack_xerbla_callback_t`), which failed bindgen and
  touched the vendored headers; restored, pinned to the tag, rerun clean.
  The skill's "pin the revision" step is doing real work.
- A duplicate `--locked` in the measurement script (mine) broke the first
  numbers run; fixed in `probe/rstsr_ffi_build2.sh`.
- Side observation for the CI discussion: the workspace-wide
  `cargo clippy --all-targets --all-features` job must be failing on main
  already — `rstsr-openblas-ffi --all-features` hits its own
  `compile_error!` (quad + extended precision). The new per-crate steps
  are immune to that.

# B2–B6 review fixes (decision-A pass, 2026-12-07)

The owner answered the review's open decisions: probes **A** (keep the table's
compound `probes` and the `hints` bullets), Accelerate **A** (fix on a Mac —
postponed), fixes **A** (fix everything as follow-up commits), CI matrix **A**
(explicit feature lists), branch **A** (one PR, B7 before merge). This note
records what was implemented on the Linux crates, the gates, and what waits
for the owner's Mac.

Committed 2026-12-07 as four follow-up commits on `261207/unified-dyload-rest`
(`f7c6048`, `87980d1`, `e8df86c`, `4160d4d`), on top of `a2105fb`; the B7 docs
are one commit in `rstsr-agents` (`9cd9851`). The branch was then pushed to the
`ajz34` fork and four commits from there were fast-forwarded in (Accelerate
probes and regeneration, the AOCL `immintrin` strip, probe-wording docs, the CI
split), reaching `d613865`. Consumer validation against rstsr is in
`rstsr-consumer-validation.md`. `rstsr-agents` is not pushed; no PR is opened.

## Priority-table status

| # | P | Status | Where |
|---|---|---|---|
| M1 | P0 | deferred to macOS | accelerate table: legacy probes, handover comment |
| M2a | P0 | deferred to macOS | — |
| M6 | P0 | deferred to macOS | — |
| M3 | P1 | fixed | KML `env=["RSTSR_DYLOAD_KML"]` on blas/kblas/lapack (not service, as before) |
| M5 | P1 | fixed | MKL `std::env::home_dir()` fallback restored |
| M4 | P1 | fixed | compound probes: BLIS 3, AOCL blis 3 / flame 2, KML lapack 2 / kblas 2; AOCL `libaoclutils.so` hint |
| M2b | P1 | fixed | `rstsr-mkl-ffi/tests/playground.rs`, 4 tests |
| M7a | P1 | fixed | `clippy.yml`: per-crate matrix + advisory workspace job |
| S1 | P1 | fixed | `util_dyload.py` 889 → 647 lines |
| S3a | P1 | fixed (BLIS, KML) / deferred (Accelerate) | changelog provenance |
| S9 | P1 | done in rstsr-agents (`9cd9851`) | skill + references + ADR-0013 |
| S3b | P2 | fixed | allow moved into the generated list; see correction below |
| S4 | P2 | partial | `check_generated_modules()` shared; writers still per script |
| S5 | P2 | fixed but the cfg-arm item | loader template rewritten; `plan`/`hints`/`env`; newline literal |
| S6 | P2 | fixed | all seven crate readmes + root, measured effect |
| S7 | P2 | partial | check blind spots closed; `gen_types.py` still unchecked |
| M7b | P2 | fixed | `kml_types.rs` imports gated on `kblas` |
| M2c | P2 | fixed | BLIS, AOCL, KML `tests/playground.rs` |
| N1 | P3 | fixed | accelerate PROVENANCE path |
| N2 | P3 | not done | Linux generators still need cwd = `scripts/` |
| N3 | P3 | partial | unused `util_dyload` import removed from `gen_types.py` |
| N4 | P3 | fixed | "Condition: `x` not found." / "functions `a`, `b`, and `c` …" |
| N5 | P3 | not done | `scripts/tmp/` left behind (ignored) |

## Emitter (`util_dyload.py`, the S1/S5 rewrite)

- Deleted the whole legacy path (`dyload_parse_file`, `dyload_remove_extern`,
  `dyload_get_ffi_fn`, `dyload_main`, `DYLOAD_MOD_TEMPLATE`, the
  `_symbol_lookup` helper and the stale layout comment with decision
  numbers). Kept `dyload_fn_split` for the lapack script.
- New table keys for `dyload_loader`: `probes` (a list; every entry must
  resolve in any loaded library), `env` (extra variables searched between
  `RSTSR_DYLOAD_<LIB>` and `RSTSR_DYLOAD`), `hints` (extra panic bullets),
  `plain` (the plain `lib<link>.<suffix>` candidate instead of raw Rust).
  `plain` replaces 8 hand-written snippets (AOCL 4, KML 4).
- Loader template: `PROBES: &[&str]` + a `CONDITION` string, the
  all-resolve check, the multi-library semantics kept, accurate header text
  (the "shared with the sibling crates" sentence was false for owned
  modules), and `\n` in the "Failed to load" message (the Python template is
  not raw, so the old literal spanned two lines).
- `check_generated_modules(path_generated_root, path_out, modules, shared)`:
  the one `--check` implementation for six scripts. Reports missing, stale
  and differing files, the generated-file side of a shared module, and the
  crate-owned files / symlink target of shared modules.

## Probes and hints (M4, A)

| crate | module | probes |
|---|---|---|
| blis | `blis_x86_64` | `bli_thread_set_num_threads`, `dgemm_`, `cblas_dgemm` |
| aocl | `blis` | `bli_thread_set_num_threads`, `dgemm_`, `cblas_dgemm` |
| aocl | `flame` | `FLA_Check_num_threads`, `dsyevd_` |
| aocl | `lapack` | `dsyevd_` (+ the `libaoclutils.so` hint) |
| aocl | `lapacke` | `LAPACKE_dsyevd` (+ the hint) |
| kml | `lapack` | `dsyevd_`, `dsygvd_` |
| kml | `kblas` | `BlasSetNumThreads`, `cblas_dgemm` |

Single-probe modules keep today's one-symbol message; multi-probe modules get
the old BLIS/KML wording (`functions a, b, and c must be present in the
library`). KML's old copy-paste strings (`dgemm_ functions must exist`) are
not reproduced.

## Runtime evidence (Linux stubs, KML)

An out-of-tree crate depending on `rstsr-kml-ffi` (features `kblas`, `lapack`,
`dynamic_loading`) against a fake `libfakekml.so`:

- `RSTSR_DYLOAD_KML=/tmp/kml_stub/libfakekml.so` → `ddot = 70`,
  `paths = ["/tmp/kml_stub/libfakekml.so"]` (M3 restored).
- no variable, `LD_LIBRARY_PATH` holding `libklapack_full.so` → the plain
  candidate loads (`paths = ["libklapack_full.so"]`).
- no library anywhere → candidates `["libklapack_full.so", "libkblas.so"]`
  and the "Please check" list.
- stub without `dsygvd_` → `Condition: functions \`dsyevd_\` and \`dsygvd_\`
  must be present in the library.`
- stub without `dgemm_` → `Condition: \`dgemm_\` not found.`

## CI (M7a)

`clippy.yml` now has a `clippy` matrix over the seven crates. Per crate it
runs `cargo check` + `cargo clippy --all-targets -D warnings` for: link mode
with all module features, `dynamic_loading`, `dynamic_loading,ilp64`,
`dynamic_loading,lp64_as_int`, `ilp64`; then `--all-features` (clippy only —
BLIS `flame`+`ilp64` and OpenBLAS quad+extended are exclusive outside clippy)
and `--no-default-features`. BLIS's `ilp64` modes use `x86_64,lapack` because
`flame` and `ilp64` are mutually exclusive. The workspace-wide
`--all-features` step moved to an advisory `clippy-workspace` job. The
`bindings-drift` and `test-macos` jobs are unchanged.

The same matrix was run locally: all seven crates, every mode, exit 0; rerun
for BLIS/AOCL/KML after their new tests were added, exit 0.

## Tests (M2b, M2c)

New `tests/playground.rs` in MKL (4), BLIS (2), AOCL (3), KML (3); the
lapack/openblas playgrounds are unchanged. Results locally:

| crate | command | result |
|---|---|---|
| mkl | `RSTSR_DYLOAD_MKL=…/libmkl_rt.so MKL_THREADING_LAYER=SEQUENTIAL cargo test -p rstsr-mkl-ffi --features dynamic_loading` | 4 passed + 1 doctest |
| aocl | `RSTSR_DYLOAD_AOCL_BLIS=…/libblis-mt.so RSTSR_DYLOAD_AOCL_FLAME=…/libflame.so LD_LIBRARY_PATH=… cargo test -p rstsr-aocl-ffi --features dynamic_loading,lapacke` | 3 passed |
| openblas | `cargo test -p rstsr-openblas-ffi --features dynamic_loading` | 3 passed |
| lapack | `cargo test -p rstsr-lapack-ffi --features dynamic_loading,lapacke` | 2 passed, 2 failed — environment: Debian's `libblas.so` has no `ddotsub_` (0 hits in `nm -D`) and no `liblapacke.so` is installed |
| blis, kml | `--no-run` (no library here) | compile only |

The MKL tests use the installed MKL; the AOCL run also exercises the
restored compound probes against real AOCL 6.0.1 libraries.

## Corrections to the review

- **S3b's premise was wrong**: `#![allow(improper_ctypes)]` in
  `rstsr-blis-ffi/src/lib.rs` was not dead. It fires in the `flame` module
  (`FLA_Lock_s` is not FFI-safe) in every mode that enables `flame`, which
  the old CI did (`--all-features`). The recommended remedy (move it into the
  generated list) is what the fix does: `improper_ctypes` is now in `_ALLOW`,
  the BLIS/AOCL `lib.rs` exceptions are gone.
- New observation: MKL's `lapacke` module types `LAPACK_COL_MAJOR` as `u32`
  while its `LAPACKE_*` functions take `c_int`; the LAPACK/AOCL crates have
  `c_int` constants. Pre-existing (same headers and bindgen before this
  branch); the new MKL test casts. Flagged as a follow-up, not fixed here.

## Deferred to the owner's Mac

- M1: Accelerate probes must become the looked-up `…$NEWLAPACK` /
  `…$NEWLAPACK$ILP64` names, feature-conditional (LP64/ILP64). `probes` is
  now a list, so a cfg-aware list is the missing piece in the emitter; the
  accelerate script carries a handover comment.
- M2a: Accelerate `tests/playground.rs` (the two dynamic macOS steps
  currently run 0 tests).
- M6: regenerate `rstsr-accelerate-ffi` on a Mac (drop the bindgen-stamp
  strip), then the D17 `workflow_dispatch` macOS job that regenerates and
  uploads the output; the accelerate readme's "generated, not written by
  hand" claim and changelog provenance wait for that regeneration.
- The accelerate script's `probe`→`probes` rename and the `../header`
  PROVENANCE path are the only accelerate edits made here; its generated
  files are not touched.

## Left for the cleanup after the PR

- S4: `write_module`/`write_shared`/symlink creation are still copied per
  script; only the `--check` half is shared.
- S7: `gen_types.py` (MKL types) still has no `--check`.
- N2: Linux generators still require cwd = `scripts/`.

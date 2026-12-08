---
name: ffi-binding-style-fixes
description: The 2026-12-07 decision-A fix pass on the B2–B6 review — what changed in the emitter/scripts/loaders/tests/CI, the gate results, and what still waits for a Mac
metadata:
  type: project
---

2026-12-07, after the owner answered the B2–B6 review (probes A, Accelerate A,
fixes A, CI matrix A, branch A): committed as four follow-ups on `rstsr-ffi`
branch `261207/unified-dyload-rest` (`f7c6048`, `87980d1`, `e8df86c`,
`4160d4d`, on top of `fe71fb9`..`a2105fb`), unpushed; the B7 docs are one
commit in `rstsr-agents` (`9cd9851`) on `main`, unpushed too.

What changed: `util_dyload.py` 889 → 647 lines (legacy emitter deleted, new
`dyload_loader` table keys `probes`/`env`/`hints`/`plain`, `check_generated_modules()`
for all six `--check` scripts, `condition` strings, `\n` fix); compound probes
restored for blis/aocl/kml with the AOCL `libaoclutils.so` hint; KML
`RSTSR_DYLOAD_KML` and MKL `home_dir()` restored; new playground tests in
mkl/blis/aocl/kml; CI `clippy` is now a per-crate feature matrix + an advisory
workspace job; readmes carry the measured D20 effect; the generated `_ALLOW`
gained `improper_ctypes` (see `generated-allow-list-and-feature-modes`).

Gates: `cargo fmt --all -- --check` ok; `perform_bindgen.py --check` 6/6;
the full per-crate clippy matrix (link/dynamic/ilp64/lp64_as_int/all-features/
no-default) exit 0 for all seven crates; MKL tests 4/4, AOCL 3/3 (real AOCL
6.0.1), OpenBLAS 3/3, LAPACK 2/4 (Debian's libblas has no `ddotsub_` and no
liblapacke — environmental); BLIS/KML tests compile only; a KML stub library
verified the env var, the plain candidate, and both panic texts.

Still open: the macOS session (Accelerate's cfg-aware `$NEWLAPACK` probes,
its dynamic-loading tests, the regeneration + `workflow_dispatch` job), the
P2/P3 leftovers (S4 writer dedup, S7 `gen_types.py --check`, N2 cwd), and the
owner's commit word for rstsr-ffi and rstsr-agents (the B7 skill/ADR edits are
uncommitted there too). Report: `2026-12-06-ffi-binding-style/results/B2-B6-fixes.md`.

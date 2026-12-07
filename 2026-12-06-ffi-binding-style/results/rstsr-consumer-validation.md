# Consumer validation: rstsr against the migrated bindings

Local check that the migrated `rstsr-ffi` branch still carries the three
backend crates that rstsr links or dlopens, in both linking modes. The tree
under test is the fork tip, `261207/unified-dyload-rest` @ `d613865` (my four
follow-ups plus the four commits added on the fork: Accelerate probes and
regeneration, the AOCL `immintrin` strip, probe-wording docs, and the CI
split). Accelerate, BLIS and KML were out of scope by request.

## How rstsr was pointed at the branch (local only, uncommitted)

`rstsr` (main, clean before this) needed two edits; **neither is meant for a
PR**:

1. Workspace dependencies in `Cargo.toml` switched from crates.io to local
   paths: `rstsr-openblas-ffi`, `rstsr-mkl-ffi`, `rstsr-aocl-ffi` (plus
   `rstsr-cblas-base`, see below).
2. `crates-device/rstsr-openblas/src/threading.rs`: the `dynamic_loading` arm
   of `openmp_pin::flag_addr()` used `rstsr_openblas_ffi::cblas::dyload_lib().__libraries`,
   an API the migrated loader no longer exposes. It now calls
   `rstsr_openblas_ffi::cblas::try_lookup_ptr("blas_is_num_threads_set_explicitly")`,
   which is the loader's supported way to reach a symbol by name. This is the
   only consumer use of the removed handle in rstsr.

A git dependency was tried first and did not unify: the ffi crates' own
`rstsr-cblas-base = { workspace = true }` resolves to the path member inside
the git checkout, while `rstsr-common` pulled `rstsr-cblas-base 0.1` from
crates.io, so `From<FlagUpLo> for CBLAS_UPLO` and the other flag conversions (in
`rstsr-common`) no longer applied. Published crates rewrite the path dep to the
registry version, so this is a git-checkout-only wrinkle; a consumer
validating via git must point `rstsr-cblas-base` at the same source. Path deps
sidestep it and test the identical code.

## Matrix and results

All suites ran with `--test-threads=1` (the device-test convention), full
target sets (lib, entry rows, driver conformance, linalg conformance, issues,
zero-size, doc tests), `--no-fail-fast`. "passed/failed/ignored".

| backend | variant | dynamic linking | dynamic loading |
|---|---|---|---|
| OpenBLAS | OpenMP 0.3.32 (Debian `openblas-openmp`) | 1099 / 0 / 10 | 1099 / 0 / 10 |
| OpenBLAS | pthread 0.3.34 (source, `USE_OPENMP=0`) | 1099 / 0 / 10 | 1099 / 0 / 10 |
| AOCL 6.0.1 | multithreaded (`gcc/MT`, OpenMP) | 1057 / 0 / 6 | 1057 / 0 / 6 |
| MKL 2026.2 | GNU threading layer (`gnu_thread`) | 1056 / 0 / 6 | 1056 / 0 / 6 |
| MKL 2026.2 | Intel threading layer (`intel_thread`) | 1056 / 0 / 6 | 1056 / 0 / 6 |

The ignored tests are the by-design ones (`parallel_test_*` in the lib unit
tests and the four-GiB `mem_probe_solve` suite, the latter behind
`--ignored`). No test panicked in any run.

Library identity was checked, not assumed:

- `ldd` on the OpenBLAS test binary after each link-mode build resolves
  `libopenblas.so.0` to `openblas-openmp/libopenblasp-r0.3.32.so` in the OpenMP
  build and to `/tmp/ob-pthread/lib/libopenblas.so.0` in the pthread build.
  The OpenMP library's config string is `… USE_OPENMP`, the pthread build's is
  `… SINGLE_THREADED` (OpenBLAS' version string for a non-OpenMP build) and it
  imports `pthread_create`.
- AOCL/MKL dynamic-loading runs set `RSTSR_DYLOAD_AOCL_BLIS` /
  `RSTSR_DYLOAD_AOCL_LAPACK` / `RSTSR_DYLOAD_MKL` to the exact `.so`; a wrong
  path would have panicked at the first call, so the passing suites pin the
  loaded file.
- Candidate discovery was exercised separately, with the variables unset:
  OpenBLAS found `libopenblas.so` on the system path (`test_workable`, 1
  passed), AOCL found `libblis-mt.so` + `libflame.so` via `LD_LIBRARY_PATH`
  (driver suite, 132 passed), MKL found `libmkl_rt.so` the same way (driver
  suite, 132 passed).
- `MKL_VERBOSE=1` confirms the active layer: `lp64 intel_thread`,
  `lp64 gnu_thread`, `lp64 sequential` for the three `MKL_THREADING_LAYER`
  values (the last one spot-checked, not run as a suite).

## Environment notes (not regressions)

- MKL with the default Intel layer first aborted with
  `libmkl_intel_thread.so.3: undefined symbol: omp_get_num_procs`; libiomp5
  was simply not on the loader path. Adding
  `~/intel/oneapi/compiler/2026.2/lib` to `LD_LIBRARY_PATH` fixed it. The GNU
  layer (`MKL_THREADING_LAYER=GNU`, libgomp) needs no extra path. This is the
  situation the crate's `tests/README.md` already documents.
- AOCL printed `** On entry to DLASCL, parameter number 4 had an illegal
  value` from the LAPACK error-path tests; those tests pass.

## Conclusions

- The migrated bindings are a drop-in for rstsr's three tested backends in
  both linking modes, across the threading variants that matter here.
- One consumer-visible break: `dyload_lib()` / the `__libraries` handle is
  gone. rstsr used it once (OpenBLAS thread-pin guard); the replacement is
  `try_lookup_ptr()`. Worth a sentence in the PR notes, since a downstream
  user dabbling in loader internals could notice.
- Local edits to `rstsr` (Cargo.toml, `threading.rs`) are validation-only and
  uncommitted; the real PR will use the published `0.7`/`0.4`/`0.5` crates
  and the `threading.rs` change, since that API break is permanent.

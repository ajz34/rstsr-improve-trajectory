---
name: ffi-consumer-validation
description: rstsr's device test suites run green against the migrated rstsr-ffi branch in both linking modes for OpenBLAS (pthread/OpenMP), AOCL and MKL; how the consumer was wired and what broke
metadata:
  type: project
---

2026-12-07, validation of `rstsr-ffi` `261207/unified-dyload-rest` @ `d613865`
(the fork tip: my four follow-ups + Accelerate probes/regeneration, AOCL
`immintrin` strip, probe-wording docs, CI split) against the `rstsr` workspace.
Report: `2026-12-06-ffi-binding-style/results/rstsr-consumer-validation.md`.

Results, all full device suites with `--test-threads=1`, passed/failed/ignored:
OpenBLAS OpenMP (Debian 0.3.32) 1099/0/10 link and load; OpenBLAS pthread
(source 0.3.34, `USE_OPENMP=0`) 1099/0/10 both; AOCL 6.0.1 MT 1057/0/6 both;
MKL 2026.2 GNU layer 1056/0/6 both; MKL Intel layer 1056/0/6 both. Library
identity checked via `ldd` for linkage and explicit `RSTSR_DYLOAD_*` paths for
loading; candidate discovery also exercised with the variables unset (plain
`libopenblas.so`, `libblis-mt.so`+`libflame.so`, `libmkl_rt.so`).

Consumer wiring notes (local, uncommitted):
- A **git** dependency of the ffi crates does not unify types: their internal
  `rstsr-cblas-base = { workspace = true }` is a path member of the git
  checkout, while rstsr-common pulls `rstsr-cblas-base 0.1` from crates.io, so
  rstsr-common's `From<FlagUpLo> for CBLAS_UPLO` impls no longer apply. Path
  deps to the local checkout work; published crates rewrite to the registry
  version, so this only bites pre-release git validation.
- The migrated loader removes `dyload_lib()` / the `__libraries` handle;
  `rstsr-openblas/src/threading.rs` (dynamic-loading arm of the OpenMP thread
  pin) used it to `dlsym` `blas_is_num_threads_set_explicitly`. Replace with
  `rstsr_openblas_ffi::cblas::try_lookup_ptr(name)`. That is a consumer-visible
  break worth a PR note.
- MKL's default Intel threading layer needs libiomp5 on the loader path
  (`~/intel/oneapi/compiler/2026.2/lib`); otherwise
  `libmkl_intel_thread.so.3: undefined symbol: omp_get_num_procs`. `MKL_VERBOSE=1`
  reports `lp64 intel_thread` / `gnu_thread` / `sequential`.

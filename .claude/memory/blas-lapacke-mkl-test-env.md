---
name: blas-lapacke-mkl-test-env
description: "How to run BLAS device tests on this machine: conda OpenBLAS 0.3.30 symlink dir /tmp/ob-lib on BOTH LIBRARY_PATH and LD_LIBRARY_PATH (recreate it after a tmp wipe), MKL 2026.1 env vars, RSTSR_DEV=1 -- --test-threads=1; BLIS/KML check-only; AOCL 5.3.0 no longer installed (~/aocl gone since 2026-12-06, check-only again)"
metadata:
  type: reference
---

Always `RSTSR_DEV=1` and `-- --test-threads=1`; `RUST_BACKTRACE=0` keeps
failure output short.

- `lapacke` (and `lapack`): as of 2026-12-03 the system OpenBLAS is no
  longer in `/usr/lib/x86_64-linux-gnu` and the conda 0.3.34 package is
  gone from `~/miniconda3/pkgs`. Use conda's OpenBLAS 0.3.30 (openmp):
  `mkdir -p /tmp/ob-lib && ln -sf ~/miniconda3/pkgs/libopenblas-0.3.30-openmp_hd680484_4/lib/libopenblas.so.0 /tmp/ob-lib/libopenblas.so{,.0}`
  (0.3.33 pthreads also present; both carry `LAPACKE_*`). Set **both**
  `LIBRARY_PATH=/tmp/ob-lib` (link time — `LD_LIBRARY_PATH` alone leaves
  the build script warning "libopenblas was not found") and
  `LD_LIBRARY_PATH=/tmp/ob-lib` (run time), then `cargo clean -p
  rstsr-openblas` so the build script re-scans. Linalg entry tests live in
  the target `tests_linalg_func` (403 tests, ~130 s single-threaded;
  `entry_row_openblas` has no linalg tests): `cargo test -p rstsr-openblas
  --features "lapacke rstsr/backtrace openmp" --test tests_linalg_func
  <filter> -- --test-threads=1`.
- MKL 2026.1: `MKLROOT=$HOME/intel/oneapi/mkl/2026.1`,
  `MKL_THREADING_LAYER=GNU`,
  `LD_LIBRARY_PATH=$HOME/intel/oneapi/mkl/2026.1/lib:$HOME/intel/oneapi/compiler/2026.1/lib`,
  `-p rstsr-mkl --features "rstsr/backtrace"` (optionally `+ lapacke`).
- BLIS, KML: `cargo check --all-targets --features "rstsr/backtrace"` only;
  their libraries are not on the linker path.
- `/tmp/ob-lib` is wiped with `/tmp`: recreate the two symlinks (recipe
  above) before the first OpenBLAS run of a session; without it the link
  fails `unable to find library -lopenblas` (2026-12-06).
- AOCL 5.3.0 ran tests 2026-11-26..12-05, but `~/aocl` no longer exists
  (2026-12-06; only a source libflame under /scratch/Software/source):
  AOCL is `cargo check --all-targets` only until reinstalled. Historical
  recipe, for when it is back:
  `AOCL_ROOT=$HOME/aocl/5.3.0/gcc/MT` lets the build script link, and
  `LD_LIBRARY_PATH=$AOCL_ROOT/lib_LP64` is needed at run time (the test
  binary loads `libaoclutils.so` and `libblis-mt.so` from there; without it
  exit 127 "cannot open shared object file").
- **Do not `export` these variables in a shell that also runs CUDA tests:**
  `LD_LIBRARY_PATH=/tmp/ob-lib` alone hides the ambient libcutensor path
  (`~/Software/libcutensor-2.8.1-cuda13/lib`) and three `tensordot` tests
  of `rstsr-cuda --test entry_develop` go red ("libcutensor is not
  loadable"). Prefix them to the OpenBLAS command only.
- Known pre-existing failure: MKL `lapacke`
  `driver_impl::f64::gelsd::test_dgelsd_relations`, whose
  `DGESDD(compute_uv = false)` oracle reports "illegal argument in argument
  11" (passes under MKL `lapack`).
- `/tmp` is fine for small logs; see `tmp-tmpfs-usrquota` before pointing
  cargo at it.

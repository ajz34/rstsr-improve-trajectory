---
name: cudarc-cusolver-cublas-bindings
description: cudarc 0.19.10 cusolver/cublas binding inventory for a CUDA linalg tier (read 2026-12-03 from src/cusolver/sys and src/cublas/sys) plus the cuSOLVER/cuBLAS semantics that shape a driver tier - device-side devInfo, workspace query needs no device pointer, thread-safe handle, column-major only, batched-entry restrictions, and the routines that do not exist (getri, syev/sygv, geev/gees/trsyl, gelsd, trsmStridedBatched)
metadata:
  type: reference
---

Source: `~/Git-Others/cudarc` 0.19.10 @ `ec1cac7`; NVIDIA cuSOLVER API docs
(archive 12.0.0) and cuBLAS docs (archive 12.5.1). Full table in
`2026-12-03-cuda-linalg/COVERAGE.md`.

**Bindings (ungated unless noted)**

- `cusolver` feature = `["driver", "cublas", "cublaslt", "cusparse"]`;
  `libcusolver.so` needs `libcusparse` + `libcublas` + `libcublasLt` at run
  time. All `cusolverDn*` legacy entries are ungated (any `cuda-12xxx` pin);
  `cusolverDnSetDeterministicMode` needs ≥ 12.2.
- Bound: `{S,D,C,Z}potrf/potri/potrs` (+ `_bufferSize`, + `Batched`),
  `{S,D}lauum`, `{S,D,C,Z}getrf/getrs/geqrf/sytrf/syevd/sygvd/gesvd`,
  `{S,D}orgqr/ormqr`, `{C,Z}ungqr/unmqr`, `gesvdj/syevj(+Batched)`,
  `gesvdaStridedBatched`, `{SS,DD,CC,ZZ}gesv` and `gels` (two-letter =
  compute+data type; mixed variants too), the `X` 64-bit forms
  `Xpotrf/Xpotrs/Xgetrf/Xgetrs/Xgeqrf/Xtrtri/Xsytrs/Xgesvd/Xgesvdp/Xgesvdr/
  Xsygvd`, handle `Create/Destroy/SetStream/GetStream/CreateParams/
  SetMathMode`, `cusolverGetProperty`? (not checked).
- **Not bound**: `cusolverDnSetWorkspace` (handle-attached workspace),
  `getri` (does not exist in cuSOLVER — use `getrs` with identity rhs or
  `Xtrtri`), `syev`/`sygv` (only `syevd`/`syevj`, `sygvd`/`sygvj`),
  `geev`/`ggev`/`gees`/`trsyl`/`geqrsp`... (no non-symmetric eigensolver or
  Schur form at all), `gelsd`, `gesdd`.
- cuBLAS: `{S,D,C,Z}trsm_v2` and `trsmBatched` (pointer array) bound, **no
  `trsmStridedBatched`**; `getrfBatched/getriBatched/getrsBatched/
  matinvBatched/geqrfBatched` bound; `gemv_v2/symv_v2/symm_v2/hemm_v2/
  trsv_v2/trmv_v2` bound. Complex scalars are `cuFloatComplex`/
  `cuDoubleComplex` (pointer-cast `num::Complex`).

**Semantics that shape the driver tier**

- `devInfo` is **device memory** (`int`): `0` ok, `-i` i-th parameter wrong
  (base-1, LAPACK numbering → `map_lapack_info` applies to the read-back),
  `> 0` the leading minor of that order is not PD. Observing it = D2H copy +
  stream wait → batch entries should enqueue all slices and read one info
  array per call. BLAS-3 `trsm` has no info (fully async).
- "No `cudaMalloc` inside cuSolver": the user allocates the workspace;
  `xyz_bufferSize` needs **no device pointer** ("pass null"), so the size is
  a pure host function of `(routine, dtype, n, ...)` and cacheable.
- cuSOLVER handle is **thread-safe** per the docs ("its functions can be
  called from multiple host threads") — unlike `cublasHandle_t`; but
  `cusolverDnSetStream` is handle state → one handle per stream needs no
  lock.
- Column-major only, `int` (i32) dims/lds in the legacy API (refuse over-i32,
  never clamp); `X` API takes `i64`.
- `cusolverDn<t>potrfBatched`: "the other part [triangle] is used as a
  workspace" (breaks the consumed-input "other triangle keeps its values"
  contract); PyTorch (2021, #53104) fell back to a loop of `potrf` over a NaN
  issue. `cublas<t>trsmBatched`: "works for any sizes but is intended for
  small matrices", no singularity test. `matinvBatched` n ≤ 32;
  `getrfBatched` recommended n < 256.

**CuPy 14.1.1 precedent (read from `cupy/linalg/_decomposition.py`,
`_util.py` on this machine)**

- `cupy.linalg.cholesky`: `x = a.astype(dtype, order='C', copy=True)`,
  `potrf_bufferSize(handle, CUBLAS_FILL_MODE_UPPER, n, x.data.ptr, n)`
  (size query WITH the real pointer/ld, no null), workspace
  `cupy.empty(buffersize, dtype)` **per call** (`Lwork` is an element
  count), `dev_info = cupy.empty(1, int32)`, `potrf(... UPPER, n, x, n,
  workspace, buffersize, dev_info)`, then
  `_check_cusolver_dev_info_if_synchronization_allowed(potrf, dev_info)`
  and `_util._tril(x, k=0)`. Factoring a C-order buffer with `UPPER` is the
  uplo-flip trick (zero copy).
- `_check_cusolver_dev_info_if_synchronization_allowed` returns at once
  when `cupyx._ufunc_config.get_config_linalg() == 'ignore'` — **the
  default** (`cupyx.geterr()` → `{'linalg': 'ignore', ...}`); only under
  `cupyx.errstate(linalg='raise')` it evaluates `(dev_info != 0).any()`
  (device reduction + implicit sync) and raises `LinAlgError`. The
  docstring: "may yield invalid results if input conditions are not met;
  to detect these ... set the `linalg` configuration". PyTorch
  (`_linalg_check_errors`) syncs and raises always.
- `ndim > 2` → `_potrf_batched`: `potrfBatched(handle, UPPER, n,
  _mat_ptrs(x).data.ptr, ldx, dev_info(batch), batch_size)` (pointer array
  built on device), then `cupy.tril(x)` — so the clobbered other triangle
  is irrelevant for `cholesky`.
- Conda env with CuPy is `torch-gpu4pyscf` (not `torch`): `conda activate
  torch-gpu4pyscf`.

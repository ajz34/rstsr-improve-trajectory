---
name: pytorch-cupy-gpu-linalg-batching-threading
description: How PyTorch (trunk 2026-10-19) and CuPy 14.1.1 batch GPU LAPACK/non-GEMM BLAS (library batched entries for small-n/large-batch by measured thresholds, loops otherwise, composition from batched TRSMs; potri/getri unused; PyTorch always clones to column-major, CuPy uses zero-copy flips) and how they handle CPU threading (GIL released per op, handles + current stream per CPU thread, but every op launches from one thread; no intra-op host parallelism) — read from their sources 2026-12-03
metadata:
  type: reference
---

Read 2026-12-03 from `~/Git-Others/pytorch` (`trunk` @ `ff4f371a6a11`,
2026-10-19) and `~/Git-Others/cupy` (`v14.0.0rc1-1760`) + the installed
CuPy 14.1.1 wheel. Evidence with file names is in
`2026-12-03-cuda-linalg/DISCUSSION.md` §2.8.

**Batching (PyTorch `aten/src/ATen/native/cuda/linalg/`)**

- `lu_factor`: measured 3-way selector `get_lu_factor_solver_backend`
  (H100/A100/L40/RTX5090/GB200): cuSOLVER loop when `n² > threshold`
  (pivoted batch 1 → cuSOLVER; batch 2 → `8400·batch` f32/c32,
  `2200·batch` f64/c64; batch > 2 → `18600·batch` f32/c32,
  `16600·batch·√batch` f64, `5200·batch·√batch` c64), else cuBLAS
  `getrfBatched` ("nearly O(1) in batch for fixed N; cuSOLVER is
  O(batch)"); a custom batched kernel for square m ≥ 256, batch ≥ 4.
- `solve_triangular`: `batch ≤ 8 && n ≥ 64` → loop `cublasXtrsm`, else
  `trsmBatched`. `qr`: `m ≤ 256 && batch ≥ max(2, m/16)` →
  `geqrfBatched`, else loop; `orgqr`/`ormqr` always loop.
- `cholesky`: batch > 1 → `potrfBatched`, else loop. `eigh`: always
  `syevjBatched` on CUDA. `svd` (default driver `gesvdj`): `m,n ≤ 32` →
  `gesvdjBatched`, else loop; `gesvda` → `gesvdaStridedBatched`; the
  convergence check syncs.
- Composition: `cholesky_solve` batched → two `linalg_solve_triangular`
  (`potrsBatched` "only supports nrhs == 1 and does not have good
  performance"); `cholesky_inverse` = `cholesky_solve(I)`, **no `potri`**;
  `linalg_inv_ex` = `linalg_solve_ex(A, I)`; **`getriBatched`/
  `matinvBatched` have zero callers** (wrappers exist in CUDABlas.cpp).
- Layout: `cloneBatchedColumnMajor` (`native/LinearAlgebraUtils.h`) always
  clones (`src.mT().clone(Contiguous)` then `transpose_(-2,-1)`) — a
  column-major working copy every time, no presentation tricks; the
  result keeps a column-major matrix block (transposed view).

**Batching (CuPy)**

- `cholesky`: 2-D → `potrf` with `FILL_MODE_UPPER` on a C-order copy
  (zero-copy uplo flip); `ndim > 2` → `potrfBatched`, no threshold.
- `inv`: `ndim ≥ 3` → cuBLAS `getrfBatched` + `getriBatched` (pointer
  array via `cupy.arange`); 2-D → `gesv(A, I)`. `solve`: `ndim > 2 &&
  n ≤ 256` → `batched_gesv` (`get_batched_gesv_limit` = 256), else
  Python loop of `gesv`.
- `cupyx.scipy.linalg.solve_triangular`: batched → `trsmBatched`
  unconditionally; zero-copy flips on `a` (`N → OP_T` + lower flip,
  `T → OP_N` + lower flip, complex `C` → copy to F + `OP_C`), `b` always
  copied to column-major (no role-swap); LEFT side only, no broadcast.
- `qr`, `svd` for large matrices: **Cython `nogil` loops** over
  `geqrf`+`orgqr` / `gesvd` per matrix (`cupyx/_cusolver.pyx`
  `gesvd_loop_internal`, `geqrf_loop_internal`, `orgqr_loop_internal`).
  `eigh` batched → `syevjBatched`; `svd` `m,n ≤ 32` → `gesvdjBatched`.

**CPU threading**

- GIL released per op: PyTorch generated bindings
  (`tools/autograd/templates/python_torch_functions.cpp`,
  `pybind11::gil_scoped_release no_gil;`), CuPy `with nogil`.
- Handles per (CPU thread, device): PyTorch `DeviceThreadHandlePool` +
  `thread_local myPoolWindow` (`CusolverDnHandlePool.cpp`,
  `CublasHandlePool.cpp`), `cusolverDnSetStream(handle,
  getCurrentCUDAStream())` before every call; CuPy `cupy/cuda/device.pyx`
  `_get_handle` → `threading.local()` dict keyed by device id. Current
  stream thread-local in both (`c10/cuda/CUDAStream.cpp:168`; CuPy
  `stream.pyx` `_ThreadLocal`). No handle shared across threads → no
  locks.
- No intra-op host parallelism: no `at::parallel_for` on the CUDA linalg
  path; a batch is one library launch or a loop from the calling thread.
  Multi-threading exists only as the caller's (one host thread per
  stream).

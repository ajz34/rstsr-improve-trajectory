<!-- Draft; opened only on the owner's word. Base: the PR 1 branch (9312542); head: 261203/cuda-linalg-w1 (167aebc..5959ea7, plus the phase-8 docs commit if approved). -->

Title: `rstsr-cuda: linalg wave 1 — solve_triangular, cholesky, cho_factor, cho_solve on cuBLAS and cuSOLVER`

```md
# Changes

## New features

- `rt::linalg::{solve_triangular, cholesky, cho_factor, cho_solve}` on `DeviceCuda`
  for `f32`, `f64`, `c32`, `c64` and stacks of any rank, with the CPU devices' contract
  (same tuples, ownership of results, default triangle by device order): the builders are
  line-for-line twins of the `rstsr-blas-traits` builders over cuBLAS `trsm` and cuSOLVER
  `potrf`; a mutable input in the branch order is factored in place, any other input costs
  one copy.
- `rt::cuda::poisoned_f(&device)` and `rt::cuda::poisoned(&device)`: report and clear the
  first failed factorization of a stream as `LinalgPoison { routine, slice, info }`.
- `tril` / `triu` on `DeviceCuda` (zero-only writes; one contiguous run per line for a
  unit-stride matrix, the whole stack in one launch).
- `CudaRuntimeFlags::linalg_check_info` (default off): the CPU behaviour for info-bearing
  linalg calls — the `info` value is read back and the call raises `InvalidValue`, naming
  the failed slice.
- `rstsr_cuda::buffer::alloc_trace_delta()` under the `alloc_trace` feature: the number of
  live stream allocations, as a test witness of the memory contract.

## Behavior change

- On CUDA a Cholesky factorization of a matrix that is not positive definite does not
  raise by default: the failed slice is NaN-filled, so any result computed from it is NaN,
  and the failure is recorded per stream; query it with `poisoned_f`, or set
  `linalg_check_info` for the error. The solve entries are silent on a singular factor,
  as cuBLAS `trsm` reports no info.

## Bug Fix

- `tril` / `triu` on CUDA keep or zero the right elements for an extreme `k`
  (`isize::MIN` / `isize::MAX`): `k` is clamped to the matrix extent, the CPU's
  saturating semantics.
- Reductions through `block_run` (`max_f` and the like) accept a result with size-1 axes
  of an arbitrary stride, such as an `[n, 1]` matmul result.
- The `alloc_trace` allocation witness counts a deep-copied `CudaBuffer`: its drop was
  counted, its creation was not.
- The scalar traits of a routine carry its library functions only: the FFI atom is a fact
  of the library (`CublasScalar::Atom`, the new `CusolverScalar::Atom`), and the real type
  of a scalar is `T::Real` on `CudaBlasFloat`, ready for the routines with real-valued
  outputs.

## Enhancement

- The cuBLAS machine layer (per-stream handle, scalar type facts, handle math mode,
  status mapping) moves from `matmul` into `cublas_wrap`, so non-GEMM BLAS routines share
  it; `cusolver_wrap` is its cuSOLVER twin (per-stream handle, workspace-size cache).
  `matmul` behaviour is unchanged. Each layer has a developer doc (`doc.md`), as has the
  linalg tier (layout and memory contracts, the info policy).
- `flip_trans` moves from `rstsr-blas-traits` to `rstsr-core` (re-exported at the old
  path).

# Details

- Design: CUDA shares nothing below the `LinalgAPI` traits — `DeviceCuda` implements no
  CPU `*DriverAPI` trait — and each builder and entry is a twin whose check is a
  normalized diff against the CPU file (only the driver line differs). Narrowing the CPU
  builders' bounds to share them, and a separate argument-derivation tier, were rejected.
- Failure policy: `info` lives in device memory, and reading it back per call would cost
  one synchronization per slice. The default is one fused NaN-fill-and-mark kernel per
  info-bearing call and a per-stream poison slot; the NaN fill is a guarantee, since
  cuSOLVER may leave a failed `potrf` buffer unchanged. `trsm` is pinned to pedantic math
  so that it cannot inherit a TF32 mode.
- Numbers on a GeForce RTX 5070 Laptop (CUDA 13.2, n = 4096): `matmul` and the triangular
  solves are within ±10 % of PyTorch and CuPy; `cholesky` is 1.3–1.7× behind PyTorch,
  cuSOLVER's upper-triangle path being the slow one. Stacks of small matrices are
  host-bound through the per-slice loop (16–22 µs of host time per matrix).
- `rstsr-cuda` gains `rstsr-linalg-traits` as a dependency (it pulls no BLAS library) and
  enables cudarc's `cusolver` feature.
- The shared linalg conformance body of the CPU devices runs on CUDA
  (`entry_linalg_cuda`), with the CUDA-specific failure and ownership contracts in
  `entry_develop::test_linalg_*`; the hardware suites skip without a GPU.

PR summarized by
- Agent: Deepseek Harness
- Model: glm-5.4
```

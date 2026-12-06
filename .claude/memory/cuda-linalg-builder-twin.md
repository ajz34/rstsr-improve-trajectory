---
name: cuda-linalg-builder-twin
description: How a cuSOLVER/cuBLAS linalg builder twin is written on rstsr-cuda (2026-12-06, the syevd/sygvd pair) - the CPU body with only the driver line differing, T::Real bounds on the impl, output alias to dodge clippy, two reports per two-output call, lwork queried per call, the row-major uplo flip + in-place conj-transpose of V, the itype normalizations, the witness warm-up, FlagOrder Debug printing C/F
metadata:
  type: project
---

The builder file is a twin: same doc layout, same fields (derive_builder,
owned, no_std), same `run()` as the CPU builder; only `internal_run()`
differs — the handle, the workspace query/allocation, the `InfoSlot`, the
driver call — plus, on the eigensolvers, the row-major fix-up and two
reports instead of one.

- Bounds live on the impl, not the struct: `impl where T:
  CusolverSyevdScalar, T::Real: CudaDType` — the blanket
  `DeviceCreationAnyAPI`/`NumAPI` impls then resolve; nothing else is
  needed (`CudaBlasFloat` already carries `ComplexFloat`/`CudaArith`/
  `CudaComplexFrom`/`Num`/`NumCast`).
- The return tuple gets a module-private alias (`type SyevdOutput<'a, T> =
  (Tensor<<T as ComplexFloat>::Real, DeviceCuda, Ix1>, TensorMutable2<'a,
  T, DeviceCuda>);`) — clippy `type_complexity`; `T::Real` in the alias
  body without the bound is E0220, so spell it fully qualified.
- One `InfoSlot::new_f(stream, "Lapack SYEVD")` per call, but `report` runs
  per output: `info.report(&device, a.view())?; info.report(&device,
  w.view())?;` — never on `b` (the generalized driver destroys it).
  `report` is rank-generic: a strided 2-D view keeps its strides, a fresh
  1-D `w` is one contiguous row.
- The workspace is queried per call (`*_bufferSize` is a host-only ~50 ns
  call; its result is independent of `jobz`/`uplo`/`itype`, ~4.2 n²
  elements, `sygvd` has a 2²¹ floor at small n) and the buffer is
  allocated from the stream pool. No cache.
- Row-major serving is potrf's: `overwritable_convert`, `uplo_call =
  uplo.flip()`, `testify_ld` for the branch's leading dimension; then for
  `jobz == 'V' && order == RowMajor` one in-place
  `transpose_conj_in_place` (the buffer holds `Vᵀ`/`Vᴴ`). The kernel is
  stride-aware, so a padded mutable input (`ld = n + 3`) is fixed up in
  place.
- Generalized normalizations (probe-confirmed, and the tests assert them):
  itype 1 (2) → `Vᴴ B V = I`; itype 3 → `V Vᴴ = B` (against the ORIGINAL
  B — the driver overwrites B with its Cholesky factor). Residuals:
  `A V = B V Λ` (1), `A B V = V Λ` (2), `B A V = V Λ` (3).
- The alloc witness needs one warm-up call: the first poison-mode call on a
  stream creates the stream's `PoisonSlot` (outside the per-call claim).
  Then a mutable in-branch-order input costs 1 (only `w`), a read-only one
  2 (the copy).
- `{:?}` of `FlagOrder` prints `C` for RowMajor and `F` for ColMajor —
  read assertion messages accordingly.

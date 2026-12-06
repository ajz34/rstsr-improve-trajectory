---
name: cuda-linalg-builder-twin
description: How a cuSOLVER linalg routine is translated on rstsr-cuda (2026-12-06, the syevd/sygvd pair) - the lapacke-translation two tiers in the builder file (FFI scalar trait, _work with the layout branch + pack_r2c/unpack_c2r, driver tier with query then compute), the builder verbatim, write-back only on info==0 read on device, NEVER write the info slot from the host, operands as TensorMutable not pointers, potrf/trsm have no _work tier (their CPU builders flip), T::Real bounds on the scalar trait, two reports per two-output call, the itype normalizations, the witness warm-up, FlagOrder Debug printing C/F
metadata:
  type: project
---

The builder file is a twin: same doc layout, same fields (derive_builder,
owned, no_std), same `run()` as the CPU builder; only `internal_run()`
differs — the handle, the workspace query/allocation, the `InfoSlot`, the
driver call — plus, on the eigensolvers, the row-major fix-up and two
reports instead of one.

- Bounds live on the scalar trait: `CusolverSyevdScalar: CudaBlasFloat<Real:
  CudaDType> + CusolverScalar` (the entries need `T::Real: CudaDType`
  too, so it moved from the impl onto the trait) — the blanket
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
- **Eigensolver files are the `lapacke-translation` two tiers, in the CPU
  vendor file's order** (D5 second revision; "explicit parity" on the
  owner's word): `CusolverXxxScalar` (the FFI entry = `lapack_ffi`'s
  `func_`), `xxx_work(device, order, .., a: &mut TensorMutable, w,
  workspace, lwork, info: &InfoSlot)` — the layout branch: leading-dimension
  check, `pack_r2c`, the call with `uplo` **unchanged**, `unpack_c2r(..,
  info)` — then `driver_xxx(.., info)`: query (`*_bufferSize`, no packing:
  the other-order view of a Hermitian buffer has the same workspace),
  `.max(1)`, workspace, `syevd_work(..)` as two statements. The builder is
  the CPU builder verbatim: `driver_syevd(..)?; info.report(a); info.report(w)`.
  `sygvd` packs `a` and `b`, unpacks both, reports only `a` and `w`.
- **The write-back runs only on `info == 0`** (skill §3, do not fix): the
  unpack kernel reads the slot on the device and returns early — no host
  wait. **Never write the info slot from the host** (`info.device_ptr()
  .write(..)` is an illegal host write to device memory; I shipped four
  such lines under a green suite). The CPU thunk's `-5`/`-1010` codes are
  host checks here and raise through `Result`: `InvalidLayout` / `MemoryError`.
- Operands pass as `TensorMutable`, not pointers: `relayout2d` needs each
  buffer's allocation stream for its order guards. Stack slices have
  nonzero layout offsets — `pack_r2c`/`unpack_c2r` thread them.
- **Do NOT bridge `potrf` or `trsm`**: their CPU *builders* call
  `driver(ColMajor, uplo.flip(), ..)` on the real buffer and never enter
  the driver's `RowMajor` arm — the CUDA flip there is the strict twin. A
  pack bridge on `potrf` corrupts it (only the `uplo` triangle is
  overwritten; LAPACKE needs the triangle-aware `?po_trans` there).
- The bridge kernel `kernels/transpose.rs::relayout2d` is a RELAYOUT
  (`out(r,c) ← in(r,c)`, same matrix, new storage), not a transpose — the
  CPU `orderchange_out_{r2c,c2r}` steps are layout changes. A transposing
  kernel returns `Vᵀ` and passes a symmetric round-trip test; test with a
  non-symmetric fixture (`M(i,j) = i + 10j`). ~800 µs for 4096² f64 both
  ways = the clone roof; a warp fast-axis `swap` flag bought nothing.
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

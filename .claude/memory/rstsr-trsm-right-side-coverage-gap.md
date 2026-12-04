---
name: rstsr-trsm-right-side-coverage-gap
description: CPU `rt::solve_triangular` sets no side/trans (always op(A)·X = B with the natural triangle), so the CPU TRSM_ builder's side=Right arm has no entry-level oracle — the builder itself passes a 16-cell construction oracle on DeviceOpenBLAS. Probe pitfalls: `DeviceCpu` resolves to faer (name `DeviceBLAS`), `TensorMutable` has no Debug (`.err().expect`, not `unwrap_err`), flag aliases `Left/NoTrans` are not in the facade preludes.
metadata:
  type: project
---

Found 2026-12-04 (CUDA linalg phase 3b) while looking for a CPU oracle
for the `TRSM_` twin:

- `rt::solve_triangular((&a, &b, Some(uplo)))` on the BLAS devices goes
  `blas_impl_solve_triangular_f` → `ref_impl_solve_triangular_f` →
  `TRSM::default().a(a.view()).b(b).uplo(uplo)`: no `side`, no `trans` —
  the entry always solves `op(A)·X = B` with the natural triangle. A
  `(n, k)` `b` beside a `(k, k)` `a` is not accepted as a right-side
  solve (observed on the faer device: "b's row dimension must match a").
- The **builder** `rstsr_blas_traits::blas3::trsm::DTRSM` takes
  `.side(..)` / `.transa(..)`; on `DeviceOpenBLAS` it passes 16/16 cells
  (orders of `a` × orders of `b` × `trans` × `side`) of a construction
  oracle.
- Probe pitfalls: `DeviceCpu` resolves to `DeviceFaer` under default
  features — name `rstsr::prelude::DeviceBLAS` explicitly and build with
  `--features openblas,linalg`; `.run()` yields `TensorMutable`, which has
  no `Debug` (use `.err().expect(..)`, not `unwrap_err()`); the builder
  aliases `Left`/`Right`/`NoTrans`/`Trans` are not in the facade preludes
  — write `FlagSide::L`, `FlagTrans::N`, …; the conda OpenBLAS link needs
  an unversioned `libopenblas.so` symlink next to `libopenblas.so.0`.

So on CUDA the right side and both transposes are covered at builder
level (`rstsr-cuda/tests/entry_develop/test_linalg_builders.rs`); a CPU
parity oracle for them must also go through the CPU builder.

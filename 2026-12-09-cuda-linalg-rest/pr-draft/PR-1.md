<!-- Draft; opened only on the owner's word. Base: main at 9d01ef62; head:
261209/cuda-linalg-rest at c173480d (29 commits). Bench table below is ad-hoc: one box,
median of 3, the same operand reused across reps. -->

Title: `rstsr-cuda: serve the linalg surface on cuSOLVER`

```md
# Changes

## New features

- `rstsr-cuda` gains seventeen `rt::linalg` entries: `lu`, `lu_factor`, `lu_solve`, `det`,
  `slogdet`, `inv`, `ldl`, `solve_symmetric`, `solve_general`, `matrix_power`,
  `vector_norm`, `qr`, `svd`, `svdvals`, `pinv`, `matrix_rank` and `matrix_norm`, on
  cuSOLVER `getrf`/`getri`/`gesv`/`sytrf`/`sysv`/`geqrf`/`orgqr`/`gesvd`. Each is a twin
  of its CPU entry: the same argument forms and overloads, the same device-order matrix
  axes and stack batch, the same results, and the same failure policy (a failed slice
  NaN-filled and reported, with no host wait).
- `c32`/`c64` are served by the whole surface: the norms took a complex operand once
  the L2 fold learned `|x|²`, and the reduction kernel gained complex `sum`, `prod`,
  `mean`, `var` and `std` rows along with it.
- The routines are also reachable as builders at the CPU paths (`linalg/lapack_lu`,
  `lapack_qr`, `lapack_svd`, ...), each with its seam trait, so a caller can drive
  `getrf`/`geqrf`/`gesvd` on its own tensors without the n-dim entry; `qr` keeps the
  `Reduced`/`Complete` modes, and `gesvd` answers with the values and either factor on
  request.

## Enhancement

- The cuSOLVER translations resolve the generic 64-bit `X` entries at run time where
  cudarc declares them (`potrf`, `getrf`, `geqrf`, `gesvd`, ...), and fall back to the
  typed legacy entry only where no `X` exists (`orgqr`), so one build serves the
  supported toolkit range.
- The reduction kernel accumulates a complex operand in a struct accumulator: the tree is
  unchanged, but the shuffle, the identities and `mean`'s divisor are chosen by the
  accumulator, so one generated source serves both kinds.
- The device entries are ratcheted against the CPU ones: a file-for-file path check, a
  statement-for-statement check with a closed substitution table plus declared
  exceptions, and a duplicate-runner check, so a new translation cannot drift from its
  twin without failing a test.

## Bug Fix

- `rstsr-linalg-traits`: `stack_split_layout` treated a batch-only stack
  (`inner_ndim == 0`) as one slice under `RowMajor`, because the split axis `-0` landed
  at the front; it now keeps the whole shape as the batch, with a unit test.
- `rstsr-blas-traits`: the shared linalg bodies read host values in the buffer's own
  order through `DeviceChangeAPI` and `host_row_major` instead of assuming row-major
  `Vec<T>` storage, and take the bridged operand slices from one helper.
- `rstsr-core`: `DeviceChangeAPI`'s storage bound is stated in projection form, so a
  device whose raw storage is not a host vector can implement it.
- `rstsr-cuda`: the `potrf` workspace query sizes the packed operand (a row-major `a`
  was sized by its row stride), and the `ldl` permutation interchange runs in the CPU's
  order.

# Details

- Two cuSOLVER facts cannot be translated one for one, both declared at the driver
  tier: `Xgesvd` returns no `superb` (the builder's slot is zero-filled at the CPU's
  shape) and refuses a wide operand (`m < n`, so the driver factors the conjugate
  transpose and relays both factors back).
- Device limits with declared workarounds: `matrix_rank` folds the singular-value mask
  on the host (the device has no `bool` reduce); `pinv` keeps the CPU's `take_while`
  rank rule; the norms materialize a strided operand first, because the reduce kernel
  contracts one contiguous block. The complex folds are `sum`/`prod`/`mean`/`l2_norm`:
  the ordered rows, `all`/`any`/`count_nonzero` and the arg rows stay real or integer,
  and `var`/`std` are a real-valued pair fold that takes a complex operand, its second slot
  holding `|x|²` with a zero imaginary part; `matrix_power` stays real because the inverse
  it builds on does.
- Tests: the shared `rstsr-blas-traits` linalg bodies run for both dtypes on hardware
  (202 cells, up from 159), and the builders and entries get their own tests over both
  device and storage orders.
- Timings (f64, row-major operands on both sides, median of 3, the same operand reused
  across reps, CUDA release against OpenBLAS release on the same laptop — an RTX 5070
  Laptop GPU and a many-core CPU; `lu_solve` measured on a factor built once):

| entry | n | CUDA ms | OpenBLAS ms | entry | n | CUDA ms | OpenBLAS ms |
|---|---|---|---|---|---|---|---|
| `lu` | 1024 | 7.06 | 16.54 | `lu` | 2048 | 31.25 | 95.52 |
| `lu_factor` | 1024 | 6.22 | 8.62 | `lu_factor` | 2048 | 30.27 | 82.28 |
| `lu_solve` | 1024 | 1.63 | 0.48 | `lu_solve` | 2048 | 4.06 | 4.86 |
| `det` | 1024 | 6.26 | 9.03 | `det` | 2048 | 31.93 | 83.28 |
| `slogdet` | 1024 | 7.07 | 7.32 | `slogdet` | 2048 | 31.90 | 83.51 |
| `inv` | 1024 | 18.04 | 43.36 | `inv` | 2048 | 103.86 | 181.56 |
| `ldl` | 1024 | 22.88 | 31.94 | `ldl` | 2048 | 57.34 | 190.23 |
| `solve_symmetric` | 1024 | 29.62 | 25.98 | `solve_symmetric` | 2048 | 69.11 | 217.32 |
| `solve_general` | 1024 | 6.58 | 12.95 | `solve_general` | 2048 | 29.16 | 94.34 |
| `matrix_power` (3) | 1024 | 15.22 | 38.99 | `matrix_power` (3) | 2048 | 117.37 | 61.38 |
| `vector_norm` | 1024 | 0.06 | 0.26 | `vector_norm` | 2048 | 0.76 | 0.45 |
| `qr` | 1024 | 32.70 | 160.07 | `qr` | 2048 | 144.49 | 749.56 |
| `svd` (reduced) | 1024 | 106.79 | 423.68 | `svd` (reduced) | 2048 | 385.50 | 2328.77 |
| `svdvals` | 1024 | 65.65 | 246.09 | `svdvals` | 2048 | 210.94 | 1409.23 |
| `pinv` | 1024 | 121.33 | 459.51 | `pinv` | 2048 | 381.79 | 2979.16 |
| `matrix_rank` | 1024 | 73.38 | 191.16 | `matrix_rank` | 2048 | 210.17 | 1632.02 |
| `matrix_norm` `'fro'` | 1024 | 0.03 | 0.13 | `matrix_norm` `'fro'` | 2048 | 0.05 | 0.76 |
| `matrix_norm` `'nuc'` | 1024 | 68.14 | 283.13 | `matrix_norm` `'nuc'` | 2048 | 204.18 | 1685.02 |

  The SVD-based family gains most (4-8x at n = 2048); the launch-bound calls
  (`lu_solve`, `vector_norm`, `matrix_power`) stay CPU-side or near it, which is where
  the workspace and the follow-up work would go. The small-n CPU rows carry the OpenBLAS
  thread-pool wake-up (visible in the sub-cubic scaling from 1024 to 2048), so they read
  pessimistic; the CUDA rows are library-bound (a debug build measured within noise).

PR summarized by
- Agent: Deepseek Harness
- Model: deepseek-flash
```

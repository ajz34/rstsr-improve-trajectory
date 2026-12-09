<!-- Draft; opened only on the owner's word. Base: main (e2c4589f's parent, e9b1f0d0 base);
head: 261209/cuda-linalg-rest at d585ea40 (28 commits). Benchmarks not run yet: the plan
lists them for the body, the owner decides whether to spend the time. -->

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
  rank rule; the norms are real-typed (the L2 fold is real) and materialize a strided
  operand first, because the reduce kernel contracts one contiguous block.
- Tests: the shared `rstsr-blas-traits` linalg bodies run for both dtypes on hardware
  (196 cells, up from 159), and the builders and entries get their own tests over both
  device and storage orders.

PR summarized by
- Agent: Deepseek Harness
- Model: deepseek-flash
```

# CUDA/HIP shared core test gaps — 2026-12-22

RSTSR base: `main @ db24e92f`; PR branch `261222/enable-mapv-device-tests` at `d707914d`; PR: https://github.com/RESTGroup/rstsr/pull/227.
Source paths are relative to the RSTSR checkout; test paths are under `rstsr-core/tests/core_func` unless prefixed.

## What landed

- Host-slice `asarray` on CUDA/HIP now accepts immutable `&[T]` / `&Vec<T>` inputs and copies them to an owned device tensor; CPU keeps the zero-copy view behavior, mutable host slices stay CPU-only.
- `test_cross`, `test_diff`, and `test_take_along_axis_sort` joined the CUDA/HIP row entries. `test_diff` and `test_take_along_axis_sort` no longer build their inputs with host `mapv`.
- The CUDA/HIP selected row grew from 561 to 580 tests. The attempted partial splits for tensordot/vecdot/reduction are not in this branch; those files remain excluded as a whole.

## Measured result

- Hardware: remote CUDA, RTX 5070 Laptop GPU, driver 595.112.07, CUDA 13.2, `CUDARC_CUDA_VERSION=12060`, `--test-threads=1`.
- `cargo test -p rstsr-cuda --test entry_row_cuda -- --test-threads=1`: **580 passed, 0 failed**.
- Local HIP `entry_row_hip`: **580 passed, 0 failed**; CPU `entry_row_cpu`: **919 passed, 0 failed**.
- Shared `core_func` files: 86 total, 77 selected on both CUDA and HIP, 9 unselected.
- `test_issues`: CPU has 3 files; both device rows select only `issue_83`. `issue_7` and `issue_77` are not backend-parameterized.

The 580/580 result covers only the selected files and includes three runtime-skipped cells (listed below). It must not be read as completion of the vecdot/reduce/tensordot families: the excluded files include general stride-0, stepped, and gapped layouts that the current planners reject.

## Primary blockers: planner layouts, not dtype

| Remaining shared file | Blocked cells | Real gap |
|---|---|---|
| `linalg/test_vecdot_layout.rs` | `test_vecdot_broadcast`, `test_vecdot_non_contiguous`, `test_vecdot_both_broadcast` | vecdot reuses the reduce planner. It requires one contiguous contracted block, a row-major unit-step output run, and at least one unit-stride side. Partial-broadcast outputs (stride-0 output axes) and stepped operands (no unit-stride run) are refused. `test_vecdot_empty_col_major` is not the layout blocker. |
| `reduction/test_reduce_stride0.rs` | `test_broadcast_axes`, `test_broadcast_with_dtype` | `block_run` requires the contracted axes to form one arithmetic-progression block. A stride-0 broadcast axis mixed with a stride-1 axis fails; the whole-array and mixed-axis broadcast cases are refused as “not one contiguous block”. The other two cells are device-safe. |
| `reduction/test_unraveled_arg_cpu.rs` | six caller-order/layout cells; one dtype cell | The arg reducer requires the contracted axes to be contiguous in logical C-order (`contracted_is_logical`). Unsorted caller axes, gapped/transposed full reductions, and multi-axis negative strides are refused. Only `test_i128_generality` is dtype-related. |
| `linalg/test_tensordot.rs` | file as a whole | tensordot contracts through cuTENSOR only: integer tensordot is not implemented and there is no non-cuTENSOR fallback. The nonempty 0-d f64 cell additionally requires the optional cuTENSOR library. |
| `reduction/test_associated_methods.rs`, `reduction/test_reduce_custom.rs` | custom reduction closures | `OpReduceCustomAPI` is a host-closure API and is not implemented on devices. The allclose cell in `test_associated_methods` is not the blocker, but the file is excluded as a whole. |
| `sorting/test_sort_custom.rs` | custom comparator closures | `OpSortCustomAPI` is host-closure-only; this is a separate design decision. |
| `searching/test_nonzero_custom.rs`, `set/test_set_custom.rs` | custom `ExtZero` / `PartialEq` and `i128` / `u128` | Device element bounds exclude these types. These two files are the only files blocked entirely by dtype/custom-type; they are secondary to the planner work. |

### Why the planner refuses

HIP uses the same planner sources through its CUDA symlinks, so these gates apply to both backends.

- `crates-device/rstsr-cuda/src/kernels/reduce_plan.rs`:
  - `block_run` (line 402) requires sorted contracted strides to be one arithmetic progression; mixed stride-0/stride-1 blocks and gapped blocks fail.
  - `output_step` (line 442) requires the output part to be a row-major unit-step run; broadcast output axes with stride 0 fail.
  - `classify_reduce` (line 465) enforces both and additionally refuses when neither the contracted nor the output side has a unit-stride run (line 605).
- `crates-device/rstsr-cuda/src/kernels/reduce_arg.rs`:
  - `contracted_is_logical` (line 328) requires C-order contracted axes; otherwise it raises “contracted axes are not contiguous in C-order” (line 374) and tells the caller to `to_contig`.

These refusals are visible even in the enabled row: `TESTCFG` skips the two transposed-NaN arg cells and the gapped 3-D keepdims sum (`custom_with_args::test_sum_keepdims_3d_gapped`). The skipped cells and the excluded files are the same layout problem.

## What should be fixed next

1. Widen the reduce/vecdot planner to accept stride-0 broadcast axes and non-contiguous contracted/output parts. A planner-level copy-in to C-order is the smallest general fallback; a generalized strided kernel can replace the copies later. This removes the `test_reduce_stride0` refusals and the gapped-sum runtime skip.
2. Add support for stepped operands in vecdot (or a copy-in fallback). The current no-unit-stride-run refusal is what blocks `test_vecdot_non_contiguous`; partial-broadcast output parts block the two broadcast cells.
3. Replace the arg reducer's C-order-only contracted enumeration with a layout-general index path or a copy-in. This is what blocks the six caller-order cells in `test_unraveled_arg_cpu` and the two transposed-NaN skips.
4. Add a non-cuTENSOR/integer tensordot fallback. cuTENSOR remains the fast path, but the shared tensordot file should not depend on an optional library.

## Other residuals

The host-closure custom reduction/sort tests and the custom-dtype nonzero/set tests are separate from the planner work. `issue_7` and `issue_77` are separate because they are not backend-parameterized. `i128`/`u128` accounts for the custom-dtype files and one of the seven `test_unraveled_arg_cpu` cells; it does not explain the vecdot/reduce/arg stride refusals.

Splitting these files into CPU-only and device parts can make the selected row greener, but it does not make the planner accept the layouts. The open capability work is the planner fallback/generalization above.

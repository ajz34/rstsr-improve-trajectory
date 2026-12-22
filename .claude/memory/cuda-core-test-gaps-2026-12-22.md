---
name: cuda-core-test-gaps-2026-12-22
description: 2026-12-22 CUDA/HIP shared core test gaps after host-slice asarray and mapv test enablement — 77/86 files selected; remaining blockers are reduce/vecdot/arg planner layouts, not i128/u128.
metadata:
  type: project
---

Record: `2026-12-22-cuda-core-test-gaps/README.md` at RSTSR PR #227 head `d707914d` (base `main @ db24e92f`).

- PR #227 adds host-slice `asarray` on CUDA/HIP and enables `test_cross`, `test_diff`, and `test_take_along_axis_sort`; the selected row goes 561 -> 580. CUDA hardware runs the full row 580/580 (RTX 5070 Laptop, driver 595.112.07 / CUDA 13.2, `CUDARC_CUDA_VERSION=12060`); HIP 580/580; CPU 919/919.
- 86 shared `core_func` files; CUDA and HIP select the same 77; 9 excluded. `test_issues`: 3 files, only `issue_83` selected on devices.
- The real remaining gaps are planner layout gates in `crates-device/rstsr-cuda/src/kernels/reduce_plan.rs` (`block_run`, `output_step`, no-unit-stride refusal) and `reduce_arg.rs` (`contracted_is_logical`): stride-0 broadcast, stepped/gapped blocks, and general caller-order/multi-axis negative-stride arg layouts. The same gates cause the two transposed-NaN arg skips and the gapped keepdims sum skip.
- Host-closure custom reduction/sort files and custom `ExtZero`/`PartialEq` plus `i128`/`u128` files are secondary/separate. `i128`/`u128` explains only the custom-dtype files and one of the seven `test_unraveled_arg_cpu` cells, not the vecdot/reduce/arg stride refusals. Splitting tests green does not close the capability gap.

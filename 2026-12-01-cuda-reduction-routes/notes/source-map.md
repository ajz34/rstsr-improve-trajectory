# Source map: where each reduction route lives

Pinned on 2026-12-01. Paths are outside this repository; the local checkouts
used for reading are listed so the line numbers can be re-checked.

| Project | Revision | Local path |
|---|---|---|
| rstsr (main) | `6e37343` "add the CUDA device backend" | `/scratch/rstsr_pack/rstsr` |
| CuPy | `8f7a35d16` (2026-10-19) | `/home/a/Git-Others/cupy` |
| PyTorch | `ff4f371` (2026-10-19) | `/home/a/Git-Others/pytorch` |
| PyTorch headers actually compiled against | 2.13.0+cu132 | `.../site-packages/torch/include/ATen/native/cuda/Reduce.cuh` |
| CuPy actually benchmarked | 14.1.1 wheel | `.../site-packages/cupy` |

Two version caveats that matter for the route notes:

- **CuPy 14.1.1 != the checkout.** The checkout (main) has the
  `cuda_compute` (CCCL) reduction path and a `CUB_REDUCE_SIZE_THRESHOLD = 128`
  gate; the installed wheel has neither (importing `CUPY_ACCELERATORS=cuda_compute`
  fails, and a 16-element segmented reduction is sent to CUB). The benchmark
  numbers are from the wheel; the CCCL description is read from the checkout
  and was not run.
- **PyTorch trunk vs 2.13.0.** `Reduce.cuh` differs only in ROCm fences, a
  JIT-function mutex, and `std::clamp` spelling; `setReduceConfig` is
  line-for-line the same. Line numbers below are the checkout's.

---

## rstsr-cuda

Everything is in `crates-device/rstsr-cuda/src`.

| File | Role | Anchors |
|---|---|---|
| `kernels/reduce_plan.rs` | host-only plan: turns shapes+strides into `lanes`, `outputs_per_block`, `n_contract`, `n_out`, two constant steps; or refuses | `ReducePlan` L96, `grid_blocks` L118, `block_run` L143, `output_step` L180, `classify_reduce` L203, `c_ok` L232, input keep part L303-320, lanes equation L351-355, refusals L315/L341 |
| `kernels/reduce_unary.rs` | sum/prod/mean/l2_norm/min/max/all/any/count_nonzero, one NVRTC source with `INIT/FOLD/COMB/POST` rows | op table L1-40, entry template L237-295, thread mapping L252-253, contraction loop L260-262, warp tree L267-294 |
| `kernels/reduce_pair.rs` | var/std one-pass `(Σx, Σx²)` | template L120-195, `var` post L110-120, one-pass rationale L15-18 |
| `kernels/reduce_arg.rs` | argmin/argmax `(value,index)` pair | combine L126-136, index = `m` L157-161, logical-order check L215-225 |
| `reduce_ops.rs` | trait impls; allocation, output layout, full-reduction host round trip | `reduce_all_impl` L158-183, `sum_axes` L202-209, var/std L527+ |
| `arg_ops.rs` | arg wrappers, error for empty NaN contraction | — |
| `kernels/reduce.rs` | vecdot kernel; shares the plan (not a reduction, but the same geometry) | — |
| `rstsr-native-impl/src/cpu_rayon/reduction.rs` | rayon reference: K-order normalization + axis composition | constants L8-15, `reduce_axes_cpu_rayon` L110-310, 3 regimes L189/L224/L284 |
| `rstsr-common/src/layout/rearrangement.rs` | the layout normalization used by both CPU and CUDA output allocation | `layout_for_array_copy` L129, `translate_to_col_major_unary` L169, `get_axes_composition` L345 |
| `rstsr-native-impl/src/cpu_serial/reduction.rs` | `unrolled_reduce` (8 accumulators) | L44-90 |

Key plan facts (read them before the numbers):

- `BLOCK = 256`, `WARP_LANES = 32`, `MAX_LANES = 256`, `MIN_BLOCKS = 512`.
- `lanes_free = min(next_pow2(n_contract), 32)` **only when the contracted
  part is unit-stride**; otherwise `lanes_free = 1`.
- `lanes_need = ceil(512*256 / n_out)`; `lanes = max(free, need)` rounded up,
  capped at `min(next_pow2(n_contract), 256)`.
- `grid = ceil(n_out / (256/lanes))`. **There is no split of the contraction
  across blocks**, so a full reduction (`n_out = 1`) launches one block.
- `block_run` accepts any constant-step contracted block (axis order free);
  `output_step` accepts only one row-major run **in shape order**. If neither
  side has a unit step the plan refuses (`UnImplemented`); if the output is
  not a shape-order run it refuses (`UnImplemented`/`InvalidLayout`).

## CuPy

| File | Role | Anchors |
|---|---|---|
| `cupy/_core/_reduction.pyx` | generic JIT reduction kernel and its launch geometry | template L60-100, `_get_out_shape` L160, `_set_permuted_args` L175, `_get_contiguous_size` L202, `_get_block_size` L237-246, `_sort_axis` L252 with the `len(out_axis) <= 1` guard L335-345, accelerator try order L373-393, `axis_permutes = reduce + out` L398 |
| `cupy/_core/_kernel.pyx` | `_reduce_dims`: merges adjacent axes that are contiguous in all inputs | L330-431 |
| `cupy/_core/_cub_reduction.pyx` | CUB segmented/device reduce fast path | `CUB_REDUCE_SIZE_THRESHOLD` L29, `_can_use_cub_block_reduction` L287-365, `_try_to_call_cub_reduction` L610, block/items tuning L700+ |
| `cupy/cuda/cub.pyx` | CUB eligibility by axis layout | `_cub_device_segmented_reduce_axis_compatible` L364-372, `can_use_device_segmented_reduce` L383-400 |
| `cupy/_core/_cuda_compute_reduction.pyx` | CCCL `cuda.compute` path (main only) | `_can_use_cuda_compute_reduction` L93, restrictions L187/L212, `OpKind` L265, `_try_to_call...` L341 |
| `cupy/_core/_accelerator.pyx` | default accelerator list | L16-25 names, L52-55 default `cub` |
| `cupy/_core/_routines_math.pyx` | `_sum_auto_dtype`, `_prod_*`, reduce expressions | — |
| `cupy/_core/_routines_statistics.pyx` | `_amin`, `_amax`, `_argmin`, `_argmax`, `_mean_core`, `_var_core_*`, `_std` | — |
| `cupy/_core/_routines_logic.pyx` | `_all`, `_any` | — |
| `cupy/_sorting/count.py` | `_count_nonzero` | — |

## PyTorch

| File | Role | Anchors |
|---|---|---|
| `aten/src/ATen/native/cuda/Reduce.cuh` | the whole generic reduction: plan, loop, 3-level tree, global staging | `ReduceConfig` L87-150, kernel loop L340-450, block-x/y/global calls L416-442, `setReduceConfig` L1050-1200, `mark_block_finished` L691, `global_reduce` L785-890 |
| `aten/src/ATen/native/cuda/ReduceMomentKernel.cu` | mean / var / std | `std_var_kernel_impl` L15-25 (WelfordOps, `gpu_reduce_kernel<...,2>`), `mean_kernel_impl` L41-50 (`MeanOps{factor}`) |
| `aten/src/ATen/native/cuda/ReduceSumProdKernel.cu` | sum/prod/xor_sum | sum L22, prod L54, bool variants L121/L190 |
| `aten/src/ATen/native/cuda/ReduceArgMaxKernel.cu` | argmax | L19-25 (`ArgMaxOps<acc_t>{}, pair(lower_bound,0)`) |
| `aten/src/ATen/native/cuda/ReduceArgMinKernel.cu` | argmin | L19-25 |
| `aten/src/ATen/native/cuda/ReduceLogicKernel.cu` | and/or (any/all) | — |
| `aten/src/ATen/native/SharedReduceOps.h` | functors | `WelfordOps` L86-150, `MeanOps` L152-170, `ArgReductionOps` L480, `LessOrNan`/`GreaterOrNan` L422-448, `MinMaxReductionOps` L450-478 |
| `aten/src/ATen/native/cuda/ReduceOps.cpp` | dispatch for min/max/norm/powsum | — |

## CPU-rayon reference (same repo as rstsr)

`rstsr-native-impl/src/cpu_rayon/reduction.rs` + `rstsr-common/src/layout/rearrangement.rs`.
This is the design this experiment points the GPU at; details in
`routes.md` §"CPU rayon".

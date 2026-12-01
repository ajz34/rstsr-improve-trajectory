# Reduction routes: rstsr-cuda vs CuPy vs PyTorch vs rstsr-CPU

Scope: `sum`, `mean`, `var`/`std`, `argmin`/`argmax`, `count_nonzero`,
`any`/`all`, over a subset of axes of an arbitrary-stride tensor. `prod`,
`min`/`max`, `l2_norm` share the same geometry as `sum`; they are mentioned
only where the functor changes the answer.

"Reduction" below means: contract a set of axes, keep the rest, write one
output element per keep-index. `n_contract` is the product of contracted
sizes, `n_out` the product of kept sizes. The input can be row-major,
column-major, or a sliced view; the output is always a fresh dense array (no
library here writes into a strided output for the benchmarked cases).

## 1. rstsr-cuda: one plan, one launch, one step per side

### 1.1 Classification (host)

`kernels/reduce_plan.rs::classify_reduce` splits the axis list into
`(contracted, output)` and asks two questions:

- Is the contracted part one **constant-step run**? `block_run` walks the
  contracted axes in any order and requires each next stride to equal the
  previous stride times the previous length (negative strides allowed). If so
  it returns `(n_contract, step)`.
- Is the **input's keep part** one **row-major run in shape order**?
  `output_step(&lbm)` requires `stride[i] == stride[i+1] * shape[i+1]` for
  the kept axes **in their original order** (a single keep axis may have any
  step, which is why a 2-D reduce over axis 1 still works).
- Is the **output tensor** walkable as `c[j]`? `c_ok` requires
  `output_step(lc) == Some(1)`, i.e. the output layout must be a shape-order
  row-major run with unit innermost.

If neither side has a unit step, the plan refuses. If the input keep part is
not a shape-order run, it refuses with "output part ... is not a row-major
run in shape order"; if the output tensor is not, it refuses with "output
must be a contiguous run with unit step". (The `lc` passed in is already
dense in K order by `layout_for_array_copy(&lm, K)`; for an F keep part that
K-order layout is a *column-major* block in shape order, which is exactly
the second refusal.) There is no packing pass.

The resulting `ReducePlan` carries only `lanes`, `outputs_per_block`,
`n_contract`, `n_out`, `step` (contracted), `out_step` (output). The kernel
therefore sees a flat 1-D contraction and a flat 1-D output; all stride
complexity is resolved on the host.

### 1.2 Geometry

```text
lane       = threadIdx.x & (LANES-1)
j          = blockIdx.x * OPB + (threadIdx.x >> log2(LANES))
output     = j
input base = j * out_step
for m = lane; m < n_contract; m += LANES:
    acc = fold(acc, a[base + m*step])
```

- `LANES` lanes cooperate on one output; `OPB = 256/LANES` outputs per block.
- `grid = ceil(n_out / OPB)`.
- `lanes_free = min(next_pow2(n_contract), 32)` only if `step == 1`, else 1.
- `lanes_need = ceil(512*256 / n_out)`; `lanes = max(free, need)` rounded up,
  capped at `min(next_pow2(n_contract), 256)`.

Interpretation: the plan wants at least `MIN_BLOCKS = 512` blocks. When
`n_out` is large that is automatic and `lanes` stays at the coalescing
choice (32 on a unit-stride contraction, 1 otherwise). When `n_out` is small,
the plan raises `lanes` instead of splitting the contraction, because there
is no cross-block combine. For `n_out = 1` this pins `lanes = 256` and
`grid = 1`.

### 1.3 Tree

Warp butterfly (`__shfl_down_sync`) over `LANES` lanes, masked by
`off + lane < LANES`; if `LANES > 32`, one shared-memory stage per warp then
a second shuffle. Threads past `n_out` and lanes past `n_contract` keep the
operation identity, so they participate in the shuffles (no early `return`).
The identity trick is what makes the tail safe for sum/prod/min/max/all/any;
`arg` cannot use it and carries an explicit `ARG_NONE` state instead.

### 1.4 Operator families

- `reduce_unary.rs`: `INIT/FOLD/COMB/POST` table; `@TIN@/@TACC@/@TOUT@` split
  lets `sum_axes_dtype` accumulate f32→f64 / i32→f64 and lets `all`/`any`
  fold into `int` while returning `bool`.
- `reduce_pair.rs`: one pass `(Σx, Σx²)`, `var = Σx²/n − (Σx/n)²`. Real dtypes
  only. This is the CPU's formula, not Welford.
- `reduce_arg.rs`: `(value,index)` pair; tie keeps the smaller logical index;
  `m` is the logical index only if the contracted axes are C-order contiguous
  (`contracted_is_logical`), otherwise refuse. NaN policies are copied from
  the CPU (NaN first wins for plain arg, skipped for `nanarg`).

### 1.5 Output and the full-reduction detour

`reduce_axes` allocates the output with `layout_for_array_copy(&lm, K)`, i.e.
dense in K order of the keep axes, then transposes it back to shape order for
the user. That layout is exactly a K-order flat buffer: for a K-order
enumeration `j`, the address of the logical output element is `j`, so
writing `c[j]` is correct. But the kernel's `j` is derived from the *input*
keep part in shape order, and `c_ok` rejects the K-order buffer when its
K-order-dense layout is not also shape-order row-major (F 3-D middle). Both
sides are fixed by enumerating `j` in K order; the output allocation itself
is already right.

`reduce_all_impl` (all axes) calls `sum_all` → `to_cpu_vec` (D2H) and then
`outof_cpu_vec` (H2D) for the 0-d result. The benchmark's `sum_full` goes
through `sum_axes(None)`, which does the same two transfers; each call
therefore blocks on a D2H. The 10.6 ms below is the kernel, but after a fix
the transfers would be a measurable fraction of a 0.45 ms call.

## 2. CuPy: JIT generic kernel + CUB fast path (+ CCCL on main)

### 2.1 Generic kernel

`_reduction.pyx` compiles a per-signature kernel from a template. The launch
geometry is the interesting part:

- `_get_contiguous_size` measures the largest run of contiguous axes at the
  *innermost* end of the permuted view. It is computed **after** `_sort_axis`,
  but sorting is only enabled when there is one input, the input is not
  C-contiguous, and `len(out_axis) <= 1` (a TODO in the source). For a
  multi-axis output, both `reduce_axis` and `out_axis` keep shape order.
- `block_stride` (= outputs per block) is
  `clp2(max(min(contiguous_size, 32), block_size // reduce_block_size) // 2 + 1)`,
  so it is a power of two in `[1, 32]`; `block_size = 512`,
  `reduce_block_size = in_size // out_size`.
- The output index occupies the **low** thread bits:
  `_J_offset = tid >> popc(block_stride-1)`, `_J_stride = block_size >> popc(...)`;
  the reduction lane is `tid & (block_stride-1)` effectively. So each block
  handles `block_stride` outputs and `block_size/block_stride` lanes per
  output, and the contracted loop advances by `_J_stride` in the flat
  (reduce, out) index.
- `axis_permutes = reduce_axis + out_axis`, and the transposed view's flat
  index is used for both input and output addressing; a `CIndexer`-style
  unravelling runs per element.
- Accelerators are tried in order (default `cub`); the generic kernel is the
  fallback for shapes CUB cannot take.

This is a *generic* kernel: it can handle any axis subset and any strides
(the transposed view is still a valid strided view). Its cost model is
"one element per thread per iteration, with index arithmetic", and the block
shape is chosen from the contiguous run at the innermost end.

### 2.2 CUB segmented reduce

`_can_use_cub_block_reduction` accepts only:

- 1 input, 1 output;
- input fully C- or F-contiguous;
- reduce axes compatible with CUB's segmented reduce (C: reduce axes must be
  the **last** axes, `cub_axis[-1] == ndim-1`; F: the **first** axes,
  `cub_axis[0] == 0`), so `reduce_axis + out_axis == range(ndim)` in that
  order;
- `contiguous_size = prod(shape[reduce_axis])` within limits;
- for non-full reductions, `size / contiguous_size <= INT_MAX` segments;
- on main, `contiguous_size >= 128` (this threshold is absent in 14.1.1).

Then one CUB device-segmented-reduce call handles all outputs; a full
reduction is done in two passes (partials then a second reduction). This is
why `sum_ax1_c2d` and `sum_ax0_f2d` are at roof, and why `sum_full` is at
roof: no per-output thread geometry at all. It is also why shapes that are
*not* fully contiguous (any slice) or whose reduce axes are in the middle
fall back to the generic kernel.

The threshold is a band-aid for the opposite pathology: 1M segments of 16
elements. The CUB segmented call has per-segment overhead; measured on
14.1.1 (no threshold) that case is **67.6 ms** vs 1.02 ms for the generic
kernel on the same shape. On main the `>= 128` gate sends it to the generic
kernel.

### 2.3 CCCL `cuda.compute`

Main-only (the 14.1.1 wheel has no `cuda_compute` accelerator). One input,
one output, output C-contiguous; strided output requires the input to be
C-contiguous and `out_axis + reduce_axis == range(ndim)`; ops limited to
plus/multiplies/bit-and/bit-or (so sum/prod/all/any, not var/argmax). It is
the newest route and the least general; not measured here.

### 2.4 Statistics

`var`/`std` are two-pass: mean then `Σ(x−mean)²` (or the equivalent), hence
the 2× ideal traffic. `mean` is a sum with a post-multiply. `argmax` uses a
pair `(value, index)` and does **not** go through CUB's device reduce in a
useful way (measured 2.0 ms vs 0.82 ms for the generic JIT).

## 3. PyTorch: TensorIterator + a 3-level reduction

`Reduce.cuh` is a single generic implementation, fed by a `TensorIterator`
whose reduction dims have been reordered to the front (`TensorIterator`'s
reduction reorder). The functor is a template; sum/mean/var/argmax differ
only in `reduce`/`combine`/`project`.

### 3.1 Config

`setReduceConfig`:

- `reduction_on_fastest_striding_dimension = (num_reduce_dims == ndim) ||
  strides[0] < strides[num_reduce_dims]` — a single comparison between the
  first reduce dim and the first non-reduce dim.
- If true: `block_x = reduce dim`, `block_y = output dim`; else the roles
  swap. `block_width` is a power of two capped at the warp size, and
  `block_height` fills the remaining threads up to `max_threads`; then
  `block_width` is widened if `block_height` left room.
- `values_per_thread() = div_up(n_contract, step_input)`, where `step_input`
  grows with every split; the block split is chosen so the value is at least
  16 (latency hiding) and at most 256.
- **CTA split**: when `input_mult[1] != 0` (the block already splits the
  contraction across warps), `vpt >= 256`, and `grid <= target_grid_size`,
  `ctas_per_output = clamp(div_up(target_grid, grid), div_up(vpt, 256),
  div_up(vpt, 16))`; each CTA then reduces a slice of the contraction. This
  is the cross-block split rstsr lacks. The gate is shape/occupancy only,
  not functor-specific.

### 3.2 Execution

- Warp reduce (`block.x` lanes) via shuffles.
- Block reduce (`block.y`) via shared memory.
- If `ctas_per_output > 1`: each block writes its partial to a global staging
  buffer, `__threadfence()`, sets a semaphore; the last block re-reads the
  partials and reduces them (no atomics for float, deterministic order).
- Vectorized loads: `input_vec_size = 4` (or 8 for 16-bit) when the address
  and the per-thread run allow; the loop is unrolled `vt0 = 4` accumulators,
  which is PyTorch's answer to the CPU's 8-way `unrolled_reduce`.

### 3.3 Output enumeration is the weak point

The block-x output index is the flat index over the non-reduce dims **in
iterator order**, which for reductions is the original shape order (reduce
dims moved to front, keep dims left in order). The only stride check is the
single `strides[0] < strides[num_reduce_dims]` above. Consequences:

- 2-D input: the output is 1-D, so block-x always walks its unit axis (if
  any) → fine for C and F, both axes.
- C 3-D, reduce middle: keep dims `(0,2)`, last keep axis has stride 1 →
  fine.
- F 3-D, reduce middle: keep dims `(0,2)`, last keep axis has stride 65536,
  the unit axis is keep-axis 0 → block-x walks the 65536-stride axis →
  measured 0.98 ms vs 0.45 ms for C (and `out=` with a C/F output does not
  change it).
- F 3-D, reduce last: keep dims `(0,1)`, unit axis is keep-axis 0, last is
  256 → measured 0.88 ms.
- F 3-D, reduce first: reduce dim has stride 1 → fastest-striding path →
  0.47 ms.

So PyTorch degrades exactly when the unit-stride keep axis is not the last
keep axis in shape order. It still *runs* (offset calculator), so the failure
mode is 2× time, not a refusal. This is the same structural limitation as
rstsr-cuda's shape-order output run, but rstsr refuses while PyTorch pays.

### 3.4 Functors

- `WelfordOps`: numerically stable, but `combine` has a division per merge and
  `project` another. f64 division throughput on this GPU is the bottleneck:
  measured `var` f64 3.76 ms vs 0.47 ms for the one-pass formula; f32 is at
  roof (0.232 vs 0.229), because f32 divide is cheap. The one-pass formula is
  not "better" in general (cancellation), but on this hardware the Welford
  cost is real and dtype-dependent.
- `MeanOps{factor}`: sum then multiply by `num_output_elements/numel`.
- `ArgMaxOps`: `(value, index)` pair, `at::pair`, tie to the smaller index.
- `count_nonzero`: iterator-based, measured 1.40 ms f64 / 1.19 ms f32 — much
  slower per element than sum, and slower than CuPy/rstsr.

## 4. rstsr CPU rayon: the layout normalization the GPU is missing

`reduce_axes_cpu_rayon` is the reference design:

1. Split axes into summed (`ls`) and remaining (`lm`); use the input's
   **K order** internally (`translate_to_col_major` semantics), never the
   user's shape order.
2. Allocate the output with `layout_for_array_copy(&lm, K)` — dense in K
   order. Iterate outputs in K order, so the output index is a flat counter.
3. `get_axes_composition(&ls)` and `(&lm)` split each side into
   singleton / broadcast / **contiguous** / **discontiguous** axes, sorted by
   `|stride|`.
4. Three regimes, in order:
   - contracted part has a contiguous piece (`size_sc > 1`): inner
     `unrolled_reduce` over that contiguous piece (8 accumulators, flat
     slice); the outer iteration is a rayon `par_iter`.
   - else the remaining part has a contiguous piece (`size_mc > 1`): iterate
     it in parallel, and for each output run the (small) contracted loop.
   - else: flat per-output loop over the disjoint index, still parallel over
     outputs.
5. Broadcast axes are handled by repeating the accumulator (`size_s0`), so no
   special kernel.

The GPU can copy points 1–3 almost verbatim. Point 4 is where the GPU must
differ: `par_iter` over the outer iteration maps to blocks, the 8-accumulator
unroll maps to `vt0`, and the "contiguous piece" maps to the lane run. The
per-element `IterLayoutColMajor` is affordable on the CPU (it is a few adds
per element, and the work per element is large); on the GPU it is the
difference between 0.45 ms and 2 ms, so the GPU should keep a
constant-stride run plus a small number of outer offsets instead of a full
iterator.

## 5. Route comparison at a glance

| | rstsr-cuda | CuPy generic | CuPy CUB | PyTorch | CPU rayon |
|---|---|---|---|---|---|
| axis handling | constant-step run per side; elif refuse | arbitrary, per-element flat index | fully contiguous + reduce at innermost end | TensorIterator + offset calculator | K-order + axis composition |
| output order | shape-order run only | sorted by stride | contiguous output | iterator/shape order | K order (flat) |
| cross-block split | no | no (block_stride only) | yes (CUB) | yes (`ctas_per_output`) | yes (rayon) |
| per-thread ILP | 1 accumulator | 1 | CUB internal | `vt0=4` | 8 accumulators |
| var/std | one pass `Σx,Σx²` | two pass | — | Welford | one pass (CPU formula) |
| arg | pair + logical-index check | pair | not useful (measured slow) | pair + `at::pair` | pair |
| deterministic | yes (tree order fixed) | yes | yes | yes (semaphore last-block) | yes |
| failure mode | `UnImplemented` | slow (index math) | slow (short segments) | 2× slow (wrong axis) | none |

## 6. Plan for the measured shapes

Values from the equations in §1.2 (`lanes` and `grid`), not instrumentation.

| case | n_contract | n_out | step | out_step | lanes | opb | grid | why |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `sum_full` | 16 777 216 | 1 | 1 | — | 256 | 1 | **1** | `lanes_need` huge, capped at 256; no split |
| `sum_ax1_c2d` | 8 192 | 2 048 | 1 | 8 192 | 64 | 4 | 512 | free=32, need=64 → 64 (smem stage) |
| `sum_ax0_c2d` | 2 048 | 8 192 | 8 192 | 1 | 16 | 16 | 512 | free=1, need=16 |
| `sum_ax1_f2d` | 8 192 | 2 048 | 2 048 | 1 | 64 | 4 | 512 | free=1, need=64 → 64 lanes on stride 2048 |
| `sum_ax0_f2d` | 2 048 | 8 192 | 1 | 2 048 | 32 | 8 | 1 024 | free=32, need=16 |
| `sum_ax1_c3d` | 65 536 | 65 536 | 256 | — | — | — | — | output `(0,2)` strides `(65536,1)` not a shape-order run → refuse |
| `sum_ax1_f3d` | 65 536 | 65 536 | 65 536 | — | — | — | — | output `(0,2)` strides `(1,65536)` → refuse |
| `sum_ax1_stride2` | 8 192 | 1 024 | 2 | 16 384 | — | — | — | neither side unit → refuse |
| `sum_ax0_c2d_short` | 16 | 1 048 576 | 1 048 576 | 1 | 1 | 256 | 4 096 | free=1, need=1 |
| `sum_ax1_c2d_short` | 16 | 1 048 576 | 1 | 16 | 16 | 16 | 65 536 | free=16, need=1 |
| `sum_ax1_small` | 256 | 256 | 1 | 256 | 256 | 1 | 256 | need=512 → capped 256; 1 element/lane + 256-way tree |

Two rows explain most of the f64/f32 gaps:

- `sum_ax1_c2d`: 64 lanes, so a shared-memory stage and half the
  outputs-per-block, but reads are unit-stride → near roof.
- `sum_ax0_c2d` / `sum_ax1_f2d`: `lanes` 16/64 placed on a **non-unit**
  contracted stride. Each lane touches its own 32 B sector, so a warp fetches
  16 (f64) or 32 (f32) sectors instead of the 4–8 a coalesced run would need;
  the measured cost is 1.26× (f64 C), 1.64× (f64 F) and 1.46–2.58× (f32).
  The exact traffic depends on the sector/L2 policy, so the ratio is quoted
  from the measurement, not from a byte-count model.

## 7. Why each measured anomaly happens

- **Full reduction, 22× slow.** `n_out = 1` → one block of 8 warps on one SM.
  Each lane runs a serial `for m = lane; m < 16M; m += 256` loop with a single
  dependent accumulator; 8 warps cannot hide the load-to-use latency, so the
  kernel is latency-bound at 13 GB/s. CuPy's generic has the same problem
  (16.9 ms); PyTorch and CUB split across CTAs and are at roof (0.44–0.46).
- **Strided contracted axis, 1.26× (f64) / 1.46× (f32).** `lanes_need` forces
  lanes > 1 onto a non-unit step. The lane group fetches one element per
  sector, wasting half (f64) or three quarters (f32) of each 32 B sector.
- **F 2-D axis 1, 1.64×/2.58×.** Same, with `lanes = 64`, plus a shared-memory
  stage.
- **CuPy F 3-D middle, 2.1 ms vs 0.42 ms for C.** With a multi-axis output,
  `_sort_axis` is disabled (`len(out_axis) <= 1` guard), so `axis_permutes`
  stays `(1,0,2)` and the innermost axis is original axis 2 with stride
  65536. `_get_contiguous_size` is then 1, `block_stride` is 1, and 512 lanes
  walk a stride-65536 reduce axis: one 8 B element per 32 B sector. CuPy's
  normalization is missing exactly in the multi-dimensional-output case.
- **Rank-3 middle refused.** In C order the input keep axes are not adjacent
  in shape order, so `output_step(&lbm)` refuses; in F order the K-order
  output buffer is column-major in shape order, so `c_ok` refuses. A copy
  workaround costs 3 passes; measured
  1.38 ms (f64) / 0.91 ms (f32), i.e. 3.0×/4.3× the direct torch time.
  PyTorch (0.98 ms) and CuPy (2.07 ms) also degrade here: torch walks the
  shape-order output index, CuPy loses its axis sort for multi-axis outputs.
  Neither mature library is at roof, which is the opening for a K-order
  kernel.
- **Stride-2 refused.** Neither side has a unit step. The copy workaround is
  0.80 ms vs torch's direct 0.45 ms; a direct strided kernel (no packing)
  would match torch at 2× sector waste, and packing cannot beat it.
- **var f64 8.0× faster than torch on axis 1 and 5.5× on axis 0.** One pass vs Welford; f64 division is
  the dominant Welford cost. f32 torch is at roof, so the win is dtype-bound,
  not universal.
- **argmax faster than torch/CuPy.** A single pair per lane, no 16-byte
  `at::pair` staging, no CUB segment overhead; the advantage is largest for
  f64 (0.47 vs 1.22) and disappears for f32 (0.215 vs 0.207).
- **count_nonzero much faster than torch.** Torch's iterator path is
  element-rate-bound (~12 Gelem/s); rstsr/CuPy count at 39/74 Gelem/s.
- **Short contraction (1048576×16, reduce axis 1):** rstsr 1.01 ms, CuPy
  generic 1.01 ms, torch 1.59 ms, CuPy CUB **67.1 ms**. Batching a million
  16-element segments is exactly what CUB is bad at; the 128-element
  threshold in main avoids it.
- **Short contraction, reduce axis 0 (16×1048576):** rstsr 0.46 ms (lane=1,
  256 outputs/block) vs CuPy 1.00 (512 threads per output, 16 elements each)
  vs torch 0.46. rstsr's per-output thread count is the right shape here.
- **Small 256×256:** all within 2× of launch overhead (4–7 µs). rstsr pays a
  256-way tree (lanes capped at 256, one element per lane) but it is hidden
  by launch latency.

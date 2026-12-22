# Research notes — reduction / vecdot geometry on RX 9070

> Outcome note (added after implementation): the ranked candidates in §0/§4.3
> and §3.4 were implemented and measured on the current working tree; see
> [`notes/final.md`](final.md) and [`notes/reduction_probe.md`](reduction_probe.md)
> for what landed, the final ratios, and the remaining small/stepped/1-D
> residuals. This file remains the source research and rationale.

Scope: answer the geometry and source-model questions in `README.md` and `notes/design.md`.
Snapshot: `rstsr` working tree at `main @ d5968d02` + the lead's in-progress branch
(`261222/reduce-vecdot-shape-stride`) around 12:39 2026-12-22. Line numbers in
`reduce_plan.rs` / `reduce.rs` may have moved since; re-check before acting.

Abbreviations used below:

- `plan` = `rstsr/crates-device/rstsr-cuda/src/kernels/reduce_plan.rs`
- `unary` = `rstsr/crates-device/rstsr-cuda/src/kernels/reduce_unary.rs`
- `vecdot` = `rstsr/crates-device/rstsr-cuda/src/kernels/reduce.rs`
- `torch-cuh` = `~/miniconda3/envs/torch/lib/python3.13/site-packages/torch/include/ATen/native/cuda/Reduce.cuh`
  (compiled-against headers, torch `2.14.0+rocm7.2`); torch source checkout
  `~/Git-Others/pytorch @ d3c95b8` for files not installed (TensorIterator, refs).
- `cupy-py` = `~/Git-Others/cupy @ 3988a7ca3 : cupy/_core/_reduction.pyx`

## 0. TL;DR — the actionable items

1. **`ip,ip->p` and `pi,ip->p` are the big losses** (3–5× slower than achievable) because
   `choose_lanes` picks `lanes=1` for `out_unit` or for a `con_waste == out_waste` tie
   (`plan:706-725`), and `choose_split` then either does nothing (`n_contract=512 < 1024`,
   grid 8) or splits to 128/256 with chunk 8. Lanes 8–16 make *both* operands coalesced;
   use **lanes 8–16** and a split target of ~128 blocks. (DRAM-size `pi,ip` at `lanes=1`:
   784 us vs 227 us at lanes 8.)
2. **`pi,pi->p`** currently splits to 512 blocks even when 32 lanes already gives 128–256
   blocks: `split=8/4` costs 1.3–1.5× vs `split=1` at lanes 32–64. For `con_unit` cases,
   raise lanes (up to 64–128) to fill the grid instead of `blockIdx.y` splitting.
3. **`tpi,pi->ti`** (and `tsi`) at `p=512, i=2048` are starved by the
   `n_contract < 4*BLOCK` split gate: grid 48 / 288. `tpi,pi->ti` wants lanes 1 and
   split 4 (192 blocks); `tsi` wants lanes 1 and a **cache-driven** split (below).
4. **Add cache-aware splitting for broadcast contractions.** A split is also needed when
   a reused operand slice per CTA exceeds L3: `tpi,spi->tsi` at `(2048,4096)` is
   3900 us at `split=1` vs 2089 us at `split=32`; `tpi,pi->tp` at `(2048,4096)` is
   1482 us at `split=1` vs 794 us at `split=4`. Keep per-CTA unique reused-operand bytes
   ≲ 12–16 MiB (empirical optimum). Occupancy-only splits miss this entirely.
5. **`MIN_BLOCKS=512` (`plan:80`) is ~2× PyTorch's target on this GPU.** Torch computes
   `target_grid = num_mp * (maxThreadsPerMP / block_threads)` (`torch-cuh:1145-1161`),
   which on RX 9070 is `28 * 2048/256 = 224` blocks. Our probe's sweet spot is
   128–256 blocks for L3-resident cases; 512 adds combine launch + partial traffic
   (32 KB–1 MB). Keep the policy pure but change the number, and keep an explicit
   cache split on top.
6. **Unroll is essential and already partly wired.** Current `vecdot` fast path has the
   4-accumulator loop (`vecdot:121-170`) and is what the "current" column below measures;
   the general `con_run < LANES` arm (`vecdot:177-186`) and the unary general arm
   (`unary:431-520`) still need it. Largest measured effect: f32 `tsi` 121→58 us,
   f64 `tpi,ti` (p=512) 84→34 us, `ip/pi` 80→33–40 us.
7. **PyTorch/CuPy model in one line:** both are fully general via offset
   calculators/CIndexer, but torch's performance comes from (a) reordering reduced dims
   to the front and then choosing block.x on the coalesced side, (b) vectorized loads
   (input or output up to 4 elements), (c) a 2-D block (`block_width × block_height`),
   and (d) a target grid of ~224 blocks with a semaphore-based global reduce (min 64 CTAs/output
   on ROCm). Our K-order plan can match the memory model, but currently loses on
   strided-output reductions because it splits to 512 blocks (partial buffer + combine)
   and has no vectorized loads. See §4.

## 1. Measurement setup and roofs

Host: AMD Radeon RX 9070, ROCm 7.2, 56 CUs / 28 WGPs, wave32, 2048 threads/MP
reported by torch (`multiProcessorCount=28`, `maxThreadsPerMP=2048`, L2 8 MiB),
~64 MiB L3, ~16 GiB VRAM. `amd-smi`/torch mapping confirmed: `HIP_VISIBLE_DEVICES=0`
= torch `cuda:0` = physical GPU 0; bench used GPU 1.

Roofs used in this note (lead's corrected figures; our own bounded torch probe agrees):

| regime | roof | source |
|---|---|---|
| HBM (working set ≫ L3) | **~590–620 GB/s** (GDDR6 ~640 theoretical) | lead measurement; our `torch.sum` f64 256 MiB 621 GB/s, f32 256 MiB 616 GB/s; add 518–531 GB/s; copy 497–587 GB/s |
| L3-resident (≤64 MB) | read-sum **~1.4 TB/s**, fill **~1.8 TB/s** | lead; our torch add 16 MiB/op 1.68–1.69 TB/s, copy 1.42 TB/s, sum only 0.78–0.89 TB/s (torch sum is inefficient at this size) |

**Probe caveat.** The geometry data below come from `/tmp/research_probe/geom_probe.hip`
(a faithful re-implementation of the current RSTSR vecdot kernel tree: same
`KeepMap`, LANES/OPB mapping, warp+smem reduction, split/combine, unroll; validated
against host reference, relerr 0), not from the RSTSR `bench/` binary. It templates
`LANES={1..256}`, `UNROLL={1,4}` and sweeps split; 30 reps after warmup. Early
un-pinned runs overlapped bench/other work and were noise (e.g. tsi U4 showed 2146 us);
all numbers here are from the clean re-runs pinned to physical GPU 0
(`sweep_*_b.csv`, f32 `sweep_f32_*.csv`, DRAM `sweep_f64_2048x4096.csv`). Torch numbers
are medians from a bounded probe on GPU 0 (`probe_torch3.py`, 20–30 reps) and may carry
some contention; bench's clean baseline is authoritative. Scripts live in
`/tmp/research_probe/` only; they are not part of the repo.

## 2. PyTorch / CuPy reduction model vs RSTSR K-order / CPU rayon

### 2.1 PyTorch

1. **Dimension placement.** `make_reduction` builds a TensorIterator whose output has
   stride 0 on reduced dims (`review_reduce_result`, `aten/src/ATen/native/ReduceOpsUtils.h:170-205`).
   `TensorIteratorBase::reorder_dimensions` then sorts dims so reduced dims come first
   and keep dims follow output-dense stride order (fastest first); contiguous dims are
   coalesced across operands (`aten/src/ATen/TensorIterator.cpp:227-303`, coalescing at
   `:617`). Net: iterator dim 0 is the fastest moving element, and
   `reduction_on_fastest_striding_dimension = (num_reduce_dims == ndim) ||
   input.stride[0] < input.stride[num_reduce_dims]` (`torch-cuh:1059-1062`).
2. **Block/thread geometry.** If reducing on the fastest dim, `block.x` is on the
   contraction (`dim0=inputs_per_output, dim1=num_outputs`); otherwise `block.x` is on
   outputs and `block.y` on the contraction (`torch-cuh:1069-1083`).
   `set_block_dimension` caps `block.x` at warp size, `block.y` at
   `max_threads/block_width`, max threads 512/output_vec_size (256 for complex double)
   (`torch-cuh:100-107`). Reduction tree: block.x warp shuffle then shared memory if
   `block.x > 32`; block.y shared (`torch-cuh:402-472`, `block_x_reduce`/`block_y_reduce`
   around `:680-780`).
   `split_across_warps = values_per_thread() >= min(block_height*16, 256)`
   (`torch-cuh:1142-1156`), so block.y splits the contraction when per-thread work is
   large enough.
3. **Vectorization.** Only when the fastest input stride equals `sizeof(scalar)`:
   - Case 1 “vectorize along input”: reducing on fastest, `dim0 >= 128`, exactly one
     reduce dim → `vectorize_input=true`, `dim0 /= input_vec_size` (`input_vec_size`
     default `vt0=4`), aligned 4-wide loads with scalar head/tail
     (`torch-cuh:1105-1111`, `:505-555`);
   - Case 2 “vectorize along output”: not reducing on fastest → `output_vec_size` up to
     4, vectorized loads along the output/keep dimension (`torch-cuh:1112-1115`).
   No vector stores.
4. **Global split.** `target_grid_size = num_mp * (maxThreadsPerMP / num_threads)`
   (`torch-cuh:1145-1161`; = 28×8 = **224 blocks** on this RX 9070). A CTA split is
   taken when `values_per_thread >= 256` and `grid <= target`, clamped to
   `[values/256, values/128]` (`torch-cuh:1162-1176`). Under ROCm:
   `min_values_per_thread=128` and `ctas_per_output = max(ctas_per_output, 64)`
   (`torch-cuh:1135-1138`, `:1177-1182`). Combine uses semaphores + last-block combine
   in the same launch (`global_reduce`, `torch-cuh:786-900`), not a second kernel.
5. **Arbitrary strides / broadcast.** TensorIterator's `OffsetCalculator` resolves any
   stride pattern per element (`make_input_calculator`, `torch-cuh:243`; used in
   `thread_reduce_impl` `:562-615`); broadcast operands are stride-0 inputs, moved out
   of the sorting comparison (`TensorIterator.cpp:265-267`). The output is a normal
   caller-shape tensor; reduced dims have stride 0 only inside the iterator. So torch
   never refuses a strided or broadcast reduction layout, at the cost of per-element
   offset math when dims can't coalesce.
6. **Vecdot.** `torch.linalg.vecdot` in this wheel is CompositeImplicitAutograd:
   `(x.conj() * y).sum(dim=dim)` (`torch/_refs/linalg/__init__.py:363-365`; profiler
   confirms `aten::mul` + `aten::sum`, per `README.md`). For broadcast cases this
   materializes the full broadcast product (e.g. `tpi,spi->tsi` writes a
   `(t,s,p,i)`-sized temporary — ~12× ideal bytes), which is why a fused kernel has
   such a large headroom there.

### 2.2 CuPy

- `_get_axis` normalizes and **sorts reduce axes ascending**, keep axes in caller order
  (`cupy-py:145-157`); `_set_permuted_args` transposes all inputs to
  `reduce_axis + out_axis` (`cupy-py:398-400`), so per axis the generic kernel sees
  reduce-first, keep-last shape order. It only sorts axes by `|stride|` when there is
  one input, ≤1 keep axis, and the input is not C-contiguous (`cupy-py:333-342`).
- `_reduce_dims` merges adjacent axes that are contiguous in **all** operands
  (`cupy-py:345-438`; condition `strides[ax]*vecshape[ax] == strides[last_ax]` at
  `:424`). Because permutation happens first, reduce/keep groups don't merge across the
  boundary; multi-input coalescing is limited.
- `_get_contiguous_size` only detects a contiguous **suffix of output axes** (max over
  inputs) (`cupy-py:202-225`); `_get_block_specs` sets
  `reduce_block_size = in_size/out_size`, `block_stride = max(contiguous_size,
  block_size/reduce_block_size)` rounded down by `clp2(block_stride/2+1)`
  (`cupy-py:235-249`). HIP default block is 256 (`_min_log=5`, `_max_log=8` vs 512/9
  on CUDA, `:228-232`).
- The generic kernel maps `_J_offset = tid >> popc(block_stride-1)`,
  `_J_stride = block_size >> popc(block_stride-1)` (`cupy-py:71-84`): a block-stride
  group of lanes works on the contiguous run, remaining threads walk outputs; grid
  strides over outputs; shared-memory tree every block (`:93-102`). It indexes inputs
  through `CIndexer` per element after permutation, so arbitrary strides are handled
  but gapped/multi-input layouts fall back to scalar per-element div/mod.
- No `vecdot` implementation was found in this CuPy checkout (`grep vecdot` empty, no
  `array_api` dir), so there is no fused CuPy vecdot to compare against.

### 2.3 RSTSR K-order plan and CPU rayon

- CPU rayon reduction uses K-order keep axes: sorted by input keep stride, contiguous
  run vs. outer, with three regimes (contiguous reduce, contiguous keep, both
  discontiguous) (`rstsr-native-impl/src/cpu_rayon/reduction.rs`). The CUDA plan
  intentionally mirrors this (`layout_for_array_copy(&lm, K)`, `plan:281-306`,
  `reduce_ops.rs:160-224`) and returns a **K-order output layout**; that layout is part
  of the observed contract, unlike torch's caller-order dense output. For reductions
  whose keep axes are ordered differently in memory from shape order (transposed
  input), output strides differ from torch's; benchmarks should compare each library
  on its own returned tensor and account for output bytes.
- Contracted side: `free_run` picks the longest arithmetic progression after sorting
  live axes by `|stride|` (prefer step 1, `plan:375-414`); `logical_run` only folds a
  suffix of caller order so `m` stays the C-order ravel index for arg reductions
  (`plan:421-440`). Remaining axes become outer `KeepMap`s.
- Vecdot: two keep maps + common contracted suffix (`candidate_orders` ≤4 live axes
  exhaustive, else caller/reverse/stride-sorted; `plan:534-596`), output traversal in
  `lc` storage order, `c_linear` detection or a third `out_c` map (`plan:634-654`),
  two-step split + combine (`vecdot:190-270`; combine applies `out_c` correctly).
- Geometry: `choose_lanes` (`plan:326-349`) is a binary coalescing decision; tiny
  outputs force lanes with `want = ceil(BLOCK/n_out)` (`plan:726-729`);
  `choose_split` targets `MIN_BLOCKS=512` with a hard `n_contract >= 4*BLOCK` gate and
  `max_split = n_contract/(lanes*4)`, clamp 512 (`plan:351-364`).
- Kernel: current fast arm has 4-way unroll (`vecdot:117-170`); general arm uses
  incremental outer when `con_run >= LANES` (`vecdot:131-176`), otherwise per-element
  div/mod (`vecdot:177-186`). Unary fast path has `UNROLL=4` for the single-run case;
  the general arm is scalar/no unroll (`unary:431-520`). `rstsr_keep_base` uses a warp
  shuffle even when `LANES==1` (`vecdot:105-108`).

Structural differences worth remembering when reading the data:

| | PyTorch | CuPy generic | RSTSR K-order |
|---|---|---|---|
| coalesced side | reordered dim0, 2-D block | contiguous run of permuted shape | `con_step==1` → lanes; keep fastest unit → lanes=1; else sector-waste |
| output layout | caller-shape dense | caller-shape dense | K-order dense (`layout_for_array_copy(K)`) |
| split | in-kernel semaphore, target 224, min 64 CTAs/out on ROCm | block-stride + grid-stride; tuner/hyperparams | second kernel, target 512, hard gate 1024, cap 512 |
| vector loads | up to 4 along input or output | no | no (scalar loads; unroll only) |
| arbitrary strides | OffsetCalculator, always | CIndexer, always | run + outer KeepMap, always (after this branch) |

## 3. Vecdot: measured geometry on RX 9070

### 3.1 The six required layouts

Layouts: `pi,pi->p` and `ip,ip->p` and `pi,ip->p` contract `i`; `tpi,pi->ti` and
`tpi,spi->tsi` contract `p`; `tpi,pi->tp` contracts `i`; `t=6, s=6`; f64/f32.
`ideal GB/s = (a+b+c) / time`, so L3-resident rows can exceed the HBM roof.

f64 (times µs; "cur" = current plan geometry, current fast-path kernel U4; "best" =
best measured over all lanes/split/unroll):

| case | (p,i) | cur geom L/s | cur µs | best µs (L/s/U) | best GB/s | torch µs |
|---|---|---|---|---|---|---|
| `pi,pi->p` | (512,2048) | 32/8 | 23.4 | **15.6** (128/1/U4) | 1075 | 38.0 |
| `ip,ip->p` | | 1/256 | 58.6 | **16.8** (16/1/U4) | 998 | 44.4 |
| `pi,ip->p` | | 1/256 | 69.3 | **17.4** (16/4/U1) | 965 | 89.9 |
| `tpi,pi->ti` | | 1/1 | 42.4 | **36.7** (4/1/U1) / 39.1 (1/4/U4) | 1603 | 227.6 |
| `tpi,pi->tp` | | 32/2 | 56.1 | **56.1** (32/2/U4) | 1047 | 254.4 |
| `tpi,spi->tsi` | | 1/1 | 222.0 | **188.2** (1/2/U4) | 538 | 1778.5 |
| `pi,pi->p` | (2048,512) | 32/1 | 14.3 | **14.3** (32/1/U4) | 1173 | 31.8 |
| `ip,ip->p` | | 1/1 | 39.8 | **13.3** (16/1/U1) / 14.2 (8/1/U4) | 1260 | 38.2 |
| `pi,ip->p` | | 1/1 | 39.6 | **13.9** (16/1/U1) / 14.4 (8/1/U4) | 1210 | 69.3 |
| `tpi,pi->ti` | | 1/43 | ~40–41 | **39.2** (4/4/U1) / 40.1 (1/16/U4) | 1498 | 245.5 |
| `tpi,pi->tp` | | 32/1 | 56.3 | **53.7** (8/1/U4) | 1096 | 248.7 |
| `tpi,spi->tsi` | | 1/8 | 168.7 | **168.7** (1/8/U4) | 598 | 1835.4 |
| `pi,pi->p` | (1024,1024) | 32/4 | 17.8 | **13.7** (64/1/U4) | 1228 | 29.6 |
| `ip,ip->p` | | 1/128 | 36.3 | **13.4** (16/1/U4) | 1248 | 40.0 |
| `pi,ip->p` | | 1/128 | 44.0 | **14.7** (16/1/U4) | 1138 | 58.6 |
| `tpi,pi->ti` | | 1/22 | ~39–41 | **38.4** (1/8/U4) | 1532 | 247.4 |
| `tpi,pi->tp` | | 32/1 | 53.8 | **49.7** (16/1/U4) | 1182 | 241.3 |
| `tpi,spi->tsi` | | 1/4 | 173.5 | **166.2** (1/8/U4) | 607 | 1851.2 |

f32 (times µs; ideal bytes half of f64):

| case | (p,i) | cur geom L/s | cur µs | best µs (L/s/U) | best GB/s | torch µs |
|---|---|---|---|---|---|---|
| `pi,pi->p` | (512,2048) | 32/8 | 14.1 | **9.1** (64/1/U4) | 925 | 18.7 |
| `ip,ip->p` | | 1/256 | 50.9 | **12.0** (8/4/U4) | 700 | 26.3 |
| `pi,ip->p` | | 1/256 | 61.6 | **12.6** (16/4/U4) | 664 | 43.9 |
| `tpi,pi->ti` | | 1/1 | 34.1 | **22.2** (1/4/U4) | 1325 | 67.1 |
| `tpi,pi->tp` | | 32/2 | 26.8 | **23.6** (32/1/U4) | 1243 | 64.1 |
| `tpi,spi->tsi` | | 1/1 | 68.7 | **62.7** (1/4/U4) | 808 | 610.1 |
| `pi,pi->p` | (2048,512) | 32/1 | 8.6 | **8.3** (64/1/U4) | 1015 | 18.5 |
| `ip,ip->p` | | 1/1 | 32.5 | **8.7** (8/1/U4) | 969 | 31.4 |
| `pi,ip->p` | | 1/1 | 34.1 | **9.4** (16/1/U4) | 893 | 42.1 |
| `tpi,pi->ti` | | 1/43 | ~26–29 | **24.1** (1/8/U4) | 1220 | 82.8 |
| `tpi,pi->tp` | | 32/1 | 29.4 | **25.0** (16/1/U4) | 1175 | 63.6 |
| `tpi,spi->tsi` | | 1/8 | 68.3 | **61.3** (1/16/U4) | 823 | 629.4 |
| `pi,pi->p` | (1024,1024) | 32/4 | 11.6 | **8.4** (32/1/U4) | 995 | 17.4 |
| `ip,ip->p` | | 1/128 | 30.2 | **11.0** (16/1/U4) | 762 | 29.5 |
| `pi,ip->p` | | 1/128 | 42.3 | **9.1** (16/1/U4) | 918 | 43.9 |
| `tpi,pi->ti` | | 1/22 | ~25–26 | **22.4** (1/4/U4) | 1314 | 102.3 |
| `tpi,pi->tp` | | 32/1 | 24.6 | **24.2** (16/1/U4) | 1214 | 63.7 |
| `tpi,spi->tsi` | | 1/4 | 57.6 | **57.6** (1/4/U4) | 876 | 643.7 |

Notes on the tables:
- "cur" for `tpi,pi->ti` at `(2048,512)`/`(1024,1024)` uses split 43/22, which the
  sweep's powers-of-two split list does not include; the value is the nearby measured
  U4 point (16/8) and U1 nearest split; treat as ~±2 µs.
- With the current kernel (unroll=4 fast path), RSTSR is already faster than
  composite torch on 16/18 rows at (512,2048) and (1024,1024), and roughly at parity
  on `ip,ip` (2048,512 f64) / f32 (1024,1024). **The two losses to avoid are**
  `ip,ip->p` at (512,2048) f64 (58.6 vs 44.4 torch) and f32 (50.9 vs 26.3), plus
  `pi,ip` f32 at (512,2048) (61.6 vs 43.9) and (2048,512) f32 `ip,ip` (32.5 vs 31.4).
  The geometry fixes in §3.3 turn all of those into 2–5× wins.
- When the best is an odd lane count, note the shape of the curve; the recommended
  rules below land within ~5–10% of the best on every row, not exactly on it.

### 3.2 DRAM-bound size f64 `(p,i)=(2048,4096)` (a/b up to 402 MB)

| case | ideal MiB | cur geom L/s | cur µs | best µs (L/s/U) | best GB/s | comment |
|---|---|---|---|---|---|---|
| `pi,pi->p` | 128 | 32/2 | 232.4 | **214.2** (16/1/U4) | 627 | at HBM roof; split=1 enough |
| `ip,ip->p` | 128 | 1/64 | 264.6 | **213.4** (8/1/U1) | 629 | at roof; lanes 8–16 + split 1 |
| `pi,ip->p` | 128 | 1/64 | 783.9 | **226.8** (8/1/U4) | 592 | lanes=1 leaves `a` uncoalesced (8× sector waste) |
| `tpi,pi->ti` | 448.2 | 1/6 | ~777 (s8) | **745.3** (2/1/U1) | 631 | at roof; b stays in L2 across t; cur split=6 not swept, s8 measured |
| `tpi,pi->tp` | 448.1 | 32/1 | 1482.2 | **794.2** (128/4/U4) | 592 | **cache split needed**: b slice per CTA must fit L3 |
| `tpi,spi->tsi` | 769.1 | 1/1 | 3897.7 | **2089.4** (1/32/U4) | 386 | **cache split needed**; residual L2/L3 request-bandwidth bound |

`tpi,spi->tsi` at DRAM size is the one case that cannot reach the HBM roof with this
mapping: each output reuses `a[t]` across `s` and `b[s]` across `t` (6× logical reuse
of each operand), so even when all unique bytes come from HBM once, the L2/L3 request
traffic is ~6× the logical 769 MiB, and the kernel becomes L2/L3-bandwidth bound
(~386 GB/s ideal). Still 7–9× torch. A block-level tiling over `(t,s)` with shared
memory would be the only way to approach 600 GB/s; out of scope for this branch, but
worth noting when reporting "effective bandwidth" for `tsi`.

### 3.3 Why the lanes/split values are what they are, and candidate rules

**`pi,pi->p` (`con_step==1` both; keep fastest is strided).** Lanes on the contraction
are fully coalesced for both operands (`LANES×8 B` consecutive per warp), so lanes up
to 64–128 are nearly free; raise lanes before splitting. Current rule already picks
lanes=32 (`lanes_free=32`), but `choose_split` then splits to 512 blocks when
`grid < 512` — on (512,2048) grid at L32 is 64, so split=8; measured 23.4 vs 15.6 at
L128/split=1 and 16.4 at L64/split=1 (U4). On (1024,1024) split=4 is 17.8 vs 13.7 at
L64/split=1. On (2048,512) grid is 256 ≥ 224, so split=1 and it is already optimal
(14.3). At DRAM size, lanes 16–32 + split=1 gives 627 GB/s; splitting is not needed.
*Rule:* `lanes = max(32, next_pow2 to make grid ≥ ~128))` capped at 128 (64 is a good
default; 128 wins by ~5% at p=512), `split = 1` unless grid still < ~128; U4.

**`ip,ip->p` and `pi,ip->p` (one or both sides non-unit; mixed or output-coalesced).**
The binary rule fails here in two distinct ways:

- `pi,ip->p` has `con_waste == out_waste == 4` at f64 (contracted: a step 1, b step p;
  keep: a stride p, b stride 1). The tie falls to `lanes=1` (`plan:720-724`). With
  lanes=1, each warp's 32 outputs read `a` at stride `p` (one element per 32-byte
  sector → 8× waste); 784 us vs 227 us at lanes 8 on DRAM, and 39.6 vs 13.9 us on
  (2048,512). With **lanes=8–16**, the lanes coalesce `a` (contiguous along the
  contracted run) and the multiple outputs per warp coalesce `b` (adjacent keep
  columns); both operands become fully sector-efficient. That is the structural reason
  intermediate lanes win, not any grid effect.
- `ip,ip->p` has `out_unit=true`, so `lanes_free=1`; with `n_out` small (512–2048),
  lanes=1 gives only 2–8 output groups, so either `split` explodes (256/128, chunk 8)
  or the gate stops it (grid 8). Lanes 8–16 give 32–128 blocks and the same
  sector-sharing benefit.

*Rule:* when `out_unit` and `n_out <= ~2048`, or when neither side is unit and
`con_waste >= out_waste` (tie included), use **lanes 8–16** (16 for `out_unit` +
`n_out <= 2048`; 8 for the mixed/tie family; either is within a few %). Split to reach
~128 blocks: `(512,2048)` → split 4–8; `(2048,512)` and `(1024,1024)` → split 1–2.
At DRAM sizes, lanes 8–16 with split=1 reaches 590–630 GB/s. Do **not** let the
`con_waste==out_waste` tie pick lanes=1; at minimum treat a tie as “mixed” and pick
8–16. `n_contract=512` must be allowed to split (remove the 1024 gate); with lanes=16
grid is already 128 for n_out=2048, so no split is needed, while for n_out=512 split=4
is needed.

**`tpi,pi->ti` (output-coalesced `out_unit`, n_out 3072–12288, con non-unit).** Lanes=1
is right: each warp's 32 outputs are 32 consecutive `i` columns, coalesced for both
operands; lanes would only reduce outputs per warp. At (512,2048), `n_out=12288` gives
grid 48 at lanes=1; the gate (`n_contract=512 <1024`) blocks splitting → 42.4 µs U4 vs
36.7–39.1 µs with split 4 (192 blocks). (2048,512)/(1024,1024) have n_contract 2048/1024,
so current splits to 43/22 (grid 516/528) and land ~40 µs, close to the 39–40 µs best;
splitting to ~16/8 (192 blocks) is marginally better and less partial traffic. At DRAM
size, grid=96 needs no split (all blocks resident; 745 µs = 631 GB/s, at roof).
*Rule:* lanes=1; split only to reach ~96–192 blocks (not 512); U4; no cache split
needed unless the broadcast operand itself exceeds L3 (at p=2048, i=4096, b=67 MB, it
still hit the roof because all 96 blocks run concurrently and share the current `p`
window in L2).

**`tpi,pi->tp` (`con_unit` in both, t is broadcast on b).** Lanes on the contraction
are coalesced; lanes 32 is right for L3 sizes (grid 384/768/1536, split=1); current
split=2 at (512,2048) costs ~2 µs; U4 + lanes 16–32 gets within 5–10% of best. At DRAM
size, current grid=1536 ≥512 means split=1 → 1482 µs; splitting to 4 (chunk 1024)
keeps b's slice per CTA at `p*chunk*8 = 16 MiB` so it survives in L3 across the six
`t` groups, giving 794 µs (592 GB/s). Also lanes up to 128 helps there because the
contraction is long and unit-stride; at required sizes 32 is fine.
*Rule:* lanes=32 (16 when `n_out <= 6144` and U4; both within 5%), occupancy split only
when grid < ~128, **plus cache split** below. U4.

**`tpi,spi->tsi` (both `a` and `b` broadcast across outputs, con non-unit).** Lanes=1 is
strongly best (each warp = 32 consecutive `i` columns, coalesced for both operands;
lanes 2–8 add no coalescing and multiply blocks; measured lanes 2/4/8 are 10–60%
slower). Occupancy split helps (512,2048): split 2–4 → 188–193 µs vs 222 at split=1;
(2048,512) split 8 → 168.7; (1024,1024) split 8 → 166.2; DRAM split 32 → 2089 µs.
What all optima have in common is the **per-CTA unique footprint of each reused
operand**: `s` (or `t`) keeps × `chunk` × `i` × itemsize. For (512,2048) split 2 gives
50 MiB per operand-slice? `6*256*2048*8 = 25 MiB` for `a` and 25 MiB for `b` (50 MiB
total), best; split 4 gives 12.5+12.5 MiB, ~3% slower. (2048,512) optimal split 8 gives
6+6 MiB; (1024,1024) split 8 gives 6+6 MiB; DRAM split 32 gives 12+12 MiB. A cap of
**~12–25 MiB unique bytes per reused operand per CTA** (≈L3/4–L3/2) picks split 4, 4–8,
4–8, 32 and stays within 3–5% of the measured best everywhere. *For all cases*, a
simple cap of ≈12 MiB for each operand with a broadcast keep axis gives:
(512,2048)→4 (193 vs 188), (2048,512)→4 (173.5 vs 168.7), (1024,1024)→4 (173.5 vs
166.2), DRAM→32 (exact); acceptable. Use U4.

**Strided / permuted / broadcast / gapped layouts (beyond the six):**

- `con_step==0` in both operands is a trap for the sector-waste rule: `sector_waste(0)`
  returns 0, so it looks like the cheapest side and `lanes` can become 32 while all
  lanes load the *same* address and only 8 outputs are produced per warp. Special-case
  it: if both steps are 0, set `lanes_free=1` (a constant contraction needs no lanes);
  if one is 0, base the lane decision on the non-broadcast operand and the output
  stride, not on the 0 side. For unary reductions with `con_step==0`, `keep_unit` gives
  lanes=1; if keep is also strided the 0-waste comparison would likewise put lanes=32
  on a constant run.
- Negative steps/strides: sorting by `unsigned_abs` is right for axis order, but
  `m*step` with negative `step` and a chunk `[start,end)` still visits a contiguous
  reversed range; keep `m` unsigned and cast at multiply (as the kernel does). Add
  tests with reversed and mixed-sign views; `sector_waste` already uses `unsigned_abs`.
- Gapped contractions (`con_a/con_b` non-empty): the general path is correct; watch
  performance for `con_run < LANES` (per-element div/mod arm, `vecdot:177-186`), and
  keep `chunk` aligned to `con_run` boundaries so `outer` is constant per CTA in the
  common cases (gapped 3-D middle axes). Incremental outer for `con_run >= LANES` is
  already in place.
- Non-dense output: `c_linear` requires `1, s0, s0*s1, ...` on sorted output strides;
  otherwise `out_c` maps the store. Both main and combine arms honor it
  (`vecdot:77-84`, `:205-214`, `:244-252`). The explicit refusal of a broadcast output
  layout (`plan:625-632`) should stay (tests expect the error path); shape-1 axes are
  dropped from `out_order`.
- `n_out == 1` (1-D dot or full reduction over the output): `out_unit` is false,
  `want=256`, `lanes <= min(next_pow2(con_run),256)`; `keep` maps are empty and
  `c_linear=true`; verify `j=0` path and split combine with `out_c` empty. Add a
  `(p,1)`-style 1-D dot test.
- Output pointer base for non-linear outputs: `rstsr_keep_base(j, keep_a, LANES)` is
  called unconditionally; when `LANES==1` the shuffle is dead work (minor, but easy to
  guard), and note that for `n_out` not a multiple of `OPB` inactive threads still
  participate in the tree and write nothing (`vecdot:34-36` module comment), which is
  the right invariant.

### 3.4 Split policy: concrete candidate

Replace the single `MIN_BLOCKS=512` / `n_contract>=4*BLOCK` gate with two independent
terms:

1. **Occupancy split** (`choose_split`): target ≈ **128–224 blocks** (torch's target on
   this GPU is 224; probe optima for plain L3 cases are 128–256). `n_contract >= 4*lanes`
   and `chunk >= ~32` (not `n_contract >= 1024`); cap split at 512. Keep `MIN_SPLIT_WORK`
   to avoid splitting tiny tensors. For out-coalesced long loops (`lanes=1`, n_out large)
   a target of 96–128 blocks is enough.
2. **Cache split** (new, vecdot/broadcast): for each operand that is reused across
   output axes (a keep map axis with stride 0 and shape > 1, or an output axis absent
   from that operand), estimate unique bytes per CTA =
   `(product of that operand's non-broadcast keep shapes) × chunk × contracted footprint
   × itemsize`; require ≤ ~12–24 MiB; `split_cache = ceil(unique_bytes / 12–24 MiB)`.
   Use `split = max(split_occ, split_cache)` and `chunk = ceil(n_contract/split)`.
   Formula check: `tsi`: `6 × chunk × i × item`; `tp`: `p × chunk × item` (b only);
   `ti`: `p × chunk × item` (b) — for the required sizes b fits in L3, so cache split=1
   and occupancy dominates; for `tp` at 2048×4096 it forces split≥4.

Also: `max_split = n_contract/(lanes*4)` allows chunk as low as 4/lane; for L3-resident
plain cases that produced the pathological `L1/s256/chunk8` point (58 µs vs 17 µs).
Raise the floor to `chunk >= 32–64` (or ≥32 values/thread) for occupancy splits;
cache splits may legitimately go to chunk 64 (e.g. tsi DRAM chunk 64).

## 4. K-order reduction plan vs PyTorch: evaluation, expected gaps, pitfalls

We did not get a clean runtime of the actual unary RSTSR kernel in this session (the
`sum_probe.hip` clone was compiled but not run before the lead asked to free the GPU,
and bench is producing the authoritative reduction matrix). The following is therefore
a source-level + geometry-based evaluation; the vecdot probe is used as a proxy for the
shared K-order mapping, run/outer kernel structure and split policy. Values marked
"expected" are analysis, not measurements on RSTSR.

### 4.1 Where the K-order plan should match or beat torch

- **Reduce over the last C-contiguous axis** (e.g. 2-D C axis1, 3-D axis2, Gapped
  unit-suffix): both place lanes on the unit contraction; both hit the HBM roof at
  2048×8192. RSTSR's K-order output is coalesced in the same order as input keep strides;
  for C inputs that is also caller-shape order, so writes match torch. With the current
  fast arm (unroll 4, lanes=32, split=2 to 512 blocks) our vecdot proxy at
  (2048,4096) con-unit reaches 553–574 GB/s with the current split settings and
  627 GB/s with split=1/lanes 16–64. So the reduction fast path should be near torch's
  roof, with the caveat that torch vectorizes input loads (Case 1) and RSTSR does not;
  expect parity at HBM sizes, and a **10–20% deficit at L3-resident sizes** where
  instruction issue/loop overhead matters more than DRAM.
- **`argmax`/`argmin`, `var`/`std`, `max/min`, `count_nonzero`, `any`**: prior RTX 5070
  trajectory data (`2026-12-01-cuda-reduction-routes/notes/efficiency.md`) showed RSTSR
  ahead of torch on `var`, `argmax`, `count_nonzero`, `any` and at parity on `sum`
  reduce-last. The new run+outer plan keeps K-order and adds unroll where it matters;
  no reason to expect a regression for the unit-run fast path. Arg reductions with
  transposed contractions now compute (logical suffix run) instead of refusing; expect
  them to be slotted behind the cost of the outer map (see pitfalls), not ahead of
  torch's `input_calc` path.
- **F-order reduce axis0** (contract stride 1, keep strides larger): the K-order plan
  puts lanes=32 on the unit contraction and writes K-order output; same structure as
  torch’s `reduction_on_fastest` path, should match on HBM; at L3 sizes RSTSR's split to
  512 blocks may over-split (see below).
- **Gapped multi-axis contractions** (e.g. reduce axes 0 and 2 of a C 3-D tensor):
  torch uses `OffsetCalculator` per element; RSTSR has a constant-step run plus an outer
  map, which is at least as cheap as torch's per-element div/mod when `chunk` aligns
  with the run; should match or slightly beat torch. Our probe never ran the general
  path; treat as analysis.

### 4.2 Why contracted-axis / strided-output reductions can sit ~20% below torch

These are the concrete mechanics, in order of expected impact for the required matrix:

1. **Over-splitting (`MIN_BLOCKS=512` + second kernel).** Torch's target grid is 224
   blocks on this GPU (`torch-cuh:1145-1161`) and its CTA split is gated by
   `values_per_thread >= 256` and clamped to keep ≥128 values/thread on ROCm
   (`torch-cuh:1135-1183`). Our `choose_split` targets 512 blocks and permits chunk as
   small as 4/lane. For an output-coalesced reduction such as **C 2-D reduce axis0**
   (2048×8192: n_out=8192, n_contract=2048) the current plan gives lanes=1, grid_x=32,
   split=16 → 512 blocks, partial buffer `16×8192×8 = 1 MiB`, plus a combine launch.
   Torch for the same layout picks output-vectorized block.x (up to 4 outputs/lane),
   block.y splitting the contraction, grid ~64–128 blocks, semaphore combine in the
   same kernel (global reduce). The 512-block split + 1 MiB partial round trip + launch
   is a plausible **20–40%** penalty; prior RTX 5070 data already showed RSTSR f64
   `sum_ax0_c2d` at 225 vs torch 283 GB/s and `sum_ax1_f2d` at 173 vs 284 GB/s (both
   lanes=1, output-coalesced, strided-contraction), while reduce-last C axis1 was at
   parity (296 vs 294 GB/s). Reducing split to ~128–224 blocks and raising chunk is the
   first fix, and should recover most of that gap.
2. **No vectorized loads.** Torch vectorizes 4-wide whenever the fastest moving stride
   is the scalar size: Case 1 along the contraction when `dim0>=128` and one reduce dim
   (`torch-cuh:1105-1111`), Case 2 along the output when not reducing on fastest
   (`:1112-1115`). RSTSR loads one element per instruction in all paths (unroll=4 only
   creates four scalar loads). On reduce-last C 2-D at HBM size, unrolled scalar loads
   should reach the roof; at L3 sizes and for output-coalesced/strided contractions
   (where torch vectorizes along outputs), the load-instruction and address-generation
   count is 2–4× higher for RSTSR. This is the most likely residual ~10–20% gap that
   remains after fixing split/geometry, and it is the reason the new general path may
   trail torch on L3-resident `mean`/`sum` reduce-axis0/F-order cases.
3. **`lanes=1` + large split on strided contraction with small n_out.** Same mechanism
   as `pi,ip->p` in §3.3: when `con_step != 1` and `keep_fast != 1`, a tie in
   `sector_waste` selects lanes=1, and for large output strides a warp reads 32
   separate sectors (8× waste) while an intermediate lane count could coalesce both
   operands. Our vecdot DRAM pi,ip data showed 3.5× difference at lanes 1 vs 8; the
   unary analog is a strided reduction whose keep fastest is also strided (e.g.
   transposed 2-D reduce with non-unit both sides, gapped layouts). The unary
   `choose_lanes` (`plan:326-349`) has the same tie-to-1 behaviour; for reductions the
   output-coalesced cases with keep_fast=1 are usually fine at lanes=1, but gapped or
   transposed cases can be bitten by the tie.
4. **`n_contract < 4*BLOCK` gate starves short-axis reductions.** C 2-D reduce axis0 on
   512×2048 gives n_contract=512 → split gate returns (1,512); grid_x=8 blocks. Torch
   would launch ~128 blocks (block.x on output + block.y on reduce) and/or a CTA split;
   RSTSR will be well below torch here (this is the same 8-block starvation as
   `ip,ip->p` at (2048,512): 96 µs vs 13 µs). This affects the cache-resident rows
   (`512×2048` f64, `1024×1024` axis0, etc.) strongly. Remove the gate; use the
   occupancy target + chunk floor.
5. **`con_step==0` and gapped/outer paths.** Stride-0 reductions (broadcast input):
   `sector_waste(0)=0` makes a constant contraction look free; for unary, `keep_unit`
   typically picks lanes=1, but if keep is strided, lanes go to 32 on the constant run
   and the output walk is uncoalesced. The general arm also recomputes outer offsets per
   element when `con_run < LANES`; a gapped layout with tiny run (e.g. run=8, lanes=32)
   lands there. Add a dedicated benchmark row before deciding whether to special-case.
6. **Output layout/contract.** RSTSR returns K-order-strided output (part of the
   contract, `reduce_ops.rs:160-170`); torch returns caller-shape dense output. For
   transposed inputs the memory write patterns differ, and a fair "effective GB/s"
   should count output bytes the same way. Do not attribute a layout difference to the
   kernel; report actual traffic or note the layout in the benchmark table.

### 4.3 Concrete reduction tuning candidates (ranked)

1. **`MIN_BLOCKS 512 → ~224`** (or 256) and **remove the `n_contract < 4*BLOCK` gate**;
   keep split cap 512, require `chunk >= 32` (or `>= 64` for L3) and
   `values_per_thread >= 32`; keep `MIN_SPLIT_WORK`. This should fix axis0/F-order
   over-splitting and the short-axis starvation at once. Torch's `min_values_per_thread`
   is 128 on ROCm for its CTA split; consider `chunk/lanes >= 64–128` for full
   reductions and large contractions, but don't force it on broadcast cache splits.
2. **Cache split for broadcast contractions** as in §3.4, if unary reductions also have
   broadcast keep axes (e.g. reducing a broadcasted input over the non-broadcast axis:
   stride-0 keep means many outputs share input elements; usually the input is small,
   so this is mainly a vecdot fix; verify with a unary broadcast row).
3. **Unroll the general arm** (`unary:431-520` has UNROLL only in the fast single-run
   arm): mirror the vecdot fast-arm 4-chain pattern in the general `con_run` loop; keep
   incremental outer for `con_run >= LANES`; avoid per-element div/mod for
   `con_run < LANES` by incrementing `(outer, inner)` counters with a `while` (same
   pattern as vecdot).
4. **Reduce split for output-coalesced strided contractions** (C axis0, F axis1):
   lanes=1, target grid ~128–224; chunk large (≥128); avoid the 1 MiB partial buffer /
   combine launch when grid already ≥128. This is the direct response to the ~20% gap.
5. **Vectorized loads (second phase).** For `out_unit`/output-coalesced reductions,
   process 2–4 adjacent outputs per thread (`OUT_VEC=2/4`, aligned vector loads along
   keep axis) like torch Case 2; for `con_unit` single-run reduce-last, use aligned
   `double2`/`float4` loads with head/tail like torch Case 1. Start with the output
   vectorization: it is the only structural win available on strided contractions
   where input vectorization does not apply. Require alignment and dtype support;
   keep scalar fallback.
6. **Tune `lanes` for large contractions / DRAM**: our vecdot probe showed lanes 64–128
   helping DRAM-size con-unit cases (`tpi,pi->tp` 128 lanes, `pi,pi` 16–64). Unary
   `contracted_lanes` caps at 32 except when n_out is short (`plan:320-324`); for HBM
   reduce-last 2048×8192, lanes=32 + split=2 (512 blocks) is 2× torch's target; if
   split is lowered to ~224, raise lanes to 64 so each block still has enough warps
   and the per-thread loop is ~64–128. Benchmark lanes 32 vs 64 at the new target.
7. **Broadcast/stride-0 special cases**: test `sum`/`mean` of a broadcast axis
   (`(1024,1)`→`(1024,8192)` reduce axis1); if the loop is latency-bound, special-case
   `con_step==0` (e.g. load once per outer, multiply by count for sum/mean) or lower
   split. Do not let `sector_waste(0)==0` choose lanes on a constant run.
8. **Arg/unraveled arg**: confirm the logical-order suffix run keeps `m` index-correct
   when split; combine must compare `(value, index)` with lowest-index tie-break across
   CTAs; transposed/gapped NaN tests are the ones being enabled. Arg kernel should use
   the same incremental outer and (if possible) unroll; `logical_run` with transposed
   contracted axes may leave a run of length 1 → per-element div/mod; benchmark before
   optimizing.

## 5. Pitfalls for generalizing the run + outer-map plan

1. **Pairing / index order (`common_run`):** both operands must use the same `m` and the
   same contracted axis order; `common_run` only takes axes that form an arithmetic
   progression in *both* operands (`plan:571-596`), and `candidate_orders` is
   exhaustive only for ≤4 live axes (`plan:534-560`). A shorter unit run in both is
   sometimes better than a longer non-unit run; current scoring prefers length first
   and only breaks ties by unit-both (`plan:684-695`). Add tests with permuted axes
   where the unit run is shorter, and >4-axis contractions to cover the candidate-list
   fallback. `out_order` drops shape-1 axes; maps must remain injective over outputs.
2. **Negative / zero strides.** Sort by `unsigned_abs` for order, but keep signed
   offsets in maps and cast `m*step` after unsigned enumeration. Test reversed views,
   negative keep axes, negative outer strides, and mixed-sign. Test stride-0 keep axes
   (broadcast operand) and stride-0 contracted axes (broadcast contraction). Remember
   `sector_waste(0)==0` is not "free" for lane selection.
3. **Output layout.** `c_linear` must reject stride 0, negative, permuted, or gapped
   output strides; only strictly increasing `1, s0, s0*s1, ...` is linear
   (`plan:645-654`). Non-linear output uses `out_c` in main and both combine kernels
   (`vecdot:205-214`, `:244-252`). Broadcast output layout is explicitly refused
   (`plan:625-632`) — keep that path and its tests. Check the 0-d output (`n_out=1`,
   empty keep map) and the non-dense `vecdot_result_layout` cases.
4. **Empty inputs/outputs.** `n_contract==0 || n_out==0` bypasses launch geometry
   (`plan:656-675`, `reduce_ops.rs:225-235`); ensure zero-fill and no partial/combine
   launch, and that chunk=0 cannot divide by zero in host combine. Test empty
   contraction (shape 0 in a contracted axis) and empty keep (shape 0 output).
5. **Split invariants.** `split = ceil(n_contract / chunk)`, `chunk = ceil(n_contract /
   split)` must round-trip; `blockIdx.y` covers `cta*chunk .. min(..., n_contract)`;
   partial index is `cta*n_out + j`; combine covers all `n_out` even when `n_out` is
   not a multiple of block/warp size; `split*n_out` must not overflow. Chunk floor (≥ 4
   lanes in the current max_split, proposed ≥32) must be enforced before the round-trip.
   Unit tests should assert `split * chunk >= n_contract`, `(split-1)*chunk <
   n_contract`, `grid.y <= 65535` (CUDA/HIP grid limit), and combine geometry.
6. **Kernel parameter budget.** Each `rstsr_keep_map` is 520 B (`MAX_KEEP_AXES=32`,
   `plan:96-112`); the vecdot kernel passes five maps (`keep_a`, `keep_b`, `out_c`,
   `con_a`, `con_b` = 2600 B) plus scalars, close to the 4 KiB parameter limit. Do not
   raise `MAX_KEEP_AXES` or add another map without moving maps to constant/shared
   memory. Also check `arg_bytes` unit tests count all maps; dynamic indexing into a
   by-value map may compile to local-memory spills — a compile-time `NDIM` specialization
   for ≤3 axes could pay off.
7. **`rstsr_keep_base` shuffle.** It is unconditional (`vecdot:105-108`); when `LANES==1`
   the shuffle is wasted and when `n_out` is small it may cost more than recomputing.
   Guard it or specialize.
8. **General-arm performance.** `con_run < LANES` falls back to per-element div/mod
   (`vecdot:177-186`); gapped layouts with short runs land here. `unary`'s general arm
   has no unroll. Add unroll + incremental outer (in the style of `vecdot:131-176`) and
   align split chunks to `con_run` boundaries where possible so `outer` is constant per
   CTA (gapped 3-D middle axes, 64-bit index maps).
9. **`want` for tiny n_out.** `want = ceil(256/n_out)` can force 128–256 lanes for
   `n_out=2..6` (`plan:726-729`); `cap = min(next_pow2(con_run),256)` keeps lanes valid,
   but with a broadcast/short contraction (con_run=2) and n_out=3, lanes=2 means only 2
   threads per output; verify the 3-output/5-output edge cases and the `LANES` ≤
   `next_pow2(con_run)` invariant.
10. **Arg logical index.** For `ContractOrder::Logical`, `m` must remain the caller
    C-order ravel index even with split and negative strides; the run is only a suffix
    (`plan:421-440`) and outer axes are reverse caller order fastest-first. Combine must
    break equal-value ties by smallest `m` (across CTAs and within a warp). Test
    duplicate maxima straddling split boundaries, transposed 2-D reduce, gapped 3-D
    keepdims, and negative strides. `unraveled arg` converts the winning `m` back with
    the caller shape, not K-order; test.
11. **Pair reductions (`var`/`std` etc.):** same run+outer plan; Welford/paired accumulators
    must combine in deterministic CTA order; tolerances vs CPU/naive may change slightly
    when split/order changes. Test `correction=0/1`, non-finite values, and gapped axes.
12. **Dtype/macro coverage:** `__shfl_down_sync` has no `bool` overload (macro handles
    int promotion); `i128` is CPU-only; complex conj in vecdot must be applied to `a`
    before multiply (as the template does); f16/bf16 accumulation types; integer
    division for `mean`; `count_nonzero`/`any` accumulators and empty identity.
13. **Tests to add (host, no GPU):**
    - round-trip map invariants: `map_product(keep_a)==n_out`, `map_offset` matches a
      host reference over a grid of `j`, including shape-1 axes, stride-0, negative;
    - `common_run` pairing: for each `j` and `m`, `offset_a(j,m)` and `offset_b(j,m)`
      correspond to the same logical contracted index for all candidate permutations;
    - `c_linear` detection: dense, permuted, negative, stride-0, gaps, 0-d;
    - split/chunk invariants and grid limits for the table above;
    - `sector_waste(0)` / constant-contraction lane choice;
    - `max_split`, `MIN_SPLIT_WORK`, `n_contract` boundaries (511/512/1023/1024);
    - `logical_run` vs `free_run` on transposed and mixed-sign contracted axes;
    - vecdot vs naive host reference on gapped contractions, non-dense output, broadcast
      keep/con axes, negative strides, 1-D dot, and empty contraction. The current vecdot
      tests (`vecdot:491-620`) already cover map product/offset pairing — extend them with
      the negative-stride, output-map, and gapped cases.

## 6. Suggested next measurements (for bench / lead)

1. Run the reduction matrix after changing `MIN_BLOCKS`→~224 and removing the
   `n_contract < 1024` gate, before touching vectorization; compare C axis0/F axis1 and
   short-axis rows to quantify the split/gate contribution.
2. For the six vecdot cases, test the lane/split candidates in §3.3 directly in RSTSR:
   lanes 8–16 split 1–8 for `ip/pi`, lanes 32–64 split 1 for `pi,pi`, lanes 1 + splits
   4/16/8 for `ti`, cache splits 4/8/8 for `tsi`, and `tp` split=1 (split=4 for DRAM).
3. Add one DRAM vecdot row (`2048×4096` or `2048×8192`) to expose the cache-split effect;
   required L3 rows alone do not show it.
4. Report effective GB/s for vecdot against the 590–620 GB/s HBM / 1.4–1.8 TB/s L3
   roofs, and for `tsi` note the 6× logical operand reuse makes the ideal-byte figure
   optimistic at DRAM sizes.

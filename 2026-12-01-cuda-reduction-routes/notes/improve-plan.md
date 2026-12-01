# Plan and implementation: K-order reduction kernels for rstsr-cuda

Status: **implemented** on `261201/cuda-reduce-korder`, commits `6bc956a`..`187c16a`
(review outcome in `review-261201.md`); PR RESTGroup/rstsr#181, CI not yet checked.
Pre-patch baseline numbers are the base-clock matrix in `../results/summary.md`;
the analysis is in `routes.md` / `design.md`. Measured old-versus-new numbers
below use the same idle/base-clock protocol.

## Goal and acceptance criteria

1. Every reduction the CPU-rayon path serves is served on CUDA, with the **same output
   layout**: `layout_for_array_copy(&lm, K)`, dense in K order, exactly what
   `reduce_axes_setup` already allocates. No packing, no `to_contig` workaround.
2. Contiguous reductions stay at the DRAM roof; the full reduction drops from 10.33 ms
   to ~0.45-0.50 ms (f64); the strided-keep cases drop to the contiguous time; the
   rank-3 middle and stride-2 refusals disappear.
3. The contraction path (`vecdot`) is untouched: its output is caller-provided and may
   be strided, so the K-order enumeration is a reduction-only rule.

Acceptance test: for a matrix of shapes/layouts/axes, CUDA values match CPU-rayon
values within tolerance **and** `out.stride()` matches CPU-rayon `out.stride()`.

## Status against the criteria

- Criterion 1: met for the accepted cases. `reduce_axes_setup_k` allocates
  `layout_for_array_copy(&lm, K)` and every kernel writes `c[j]` in that flat order.
  CPU strides are compared for sum, var and argmax (one per launcher family:
  unary, pair, arg) in `reduce_korder_split_and_layout_vs_cpu`; every op of a
  family shares that family's setup, so per-op stride asserts would repeat.
- Criterion 2: met except the full reduction is 0.484 ms (target 0.45-0.50) and the
  f32 short-axis row is 0.446 vs the old 0.390. Rank-3 middle, F middle and stride-2
  now run; C 3-D 0.461, F 3-D 0.451, stride-2 0.459 ms.
- Criterion 3: `classify_reduce` and `ReducePlan` are unchanged for `vecdot`; the old
  `grid_blocks` helper is now `#[cfg(test)]` only.

## Why the old plan lost

| cause | evidence | fix |
|---|---|---|
| `lanes_need` raises lanes for occupancy, putting 16/64 lanes on the strided contracted side | C ax0 0.597 vs 0.474; F ax1 0.778 vs 0.473 (f64); f32 F ax1 2.58x | lanes on the coalesced side only; occupancy from a cross-block split |
| no cross-block split | full 10.33 ms, `grid=1`, `lanes=256`; CuPy generic 17 ms has the same bug, CUB 0.45 | `split` the contracted run, two-stage combine |
| output index is shape-order, so `c_ok`/`output_step` reject any keep part whose K order differs | rank-3 C/F middle refused; stride-2 refused; copies 3.0x/1.8x | enumerate `j` in K order; write `c[j]` into the dense K-order buffer |

All three were host-plan decisions; the summation tree itself was fine. The cases
whose K order already equals shape order keep the same output strides; the K-order
rewrite adds the refused cases without changing their contract.

## Implemented geometry

### Output map

For a reduction the output buffer is dense K order. `keep_map` builds a `KeepMap` in
K order:

- axes with `shape > 1` only (shape-1 axes consume no `j`);
- order = the K-order output's stride order (`lo.stride` is strictly increasing for a
  dense K-order layout), i.e. sort by `|lo.stride|`;
- `shape[i]` from `lo`, `stride[i]` from the **input** keep layout `lm` (0 for a
  broadcast axis).

`j` is the K-order flat index, which is also the memory index of the output buffer, so
`c[j]` is correct without a permutation. This handles C, F, rank-3 middle, sliced keep
axes and stride-0 broadcast keep axes with one rule. The map is passed by value as a
`#[repr(C)]` struct (`ndim`, up to 32 `shape`, 32 `stride`, 520 bytes) via
`FlatLaunch::arg_bytes`; no per-call H2D and no shape-specialised source.

The device helper `rstsr_keep_base` avoids paying the div/mod loop once per lane:

- no keep axis -> base 0;
- one keep axis -> `j * stride[0]` (its shape is `n_out`, so no div/mod);
- more axes -> one thread per lane group runs the loop, then broadcasts with
  `__shfl_sync` (one shuffle per lane group; for `lanes > 32` one loop per warp).

This matters for the short-axis rows and for rank-3 keep maps.

### Contracted side

Kept the old `block_run` requirement: the contracted axes must be one constant-step
block `(n_contract, step)`. Every measured case satisfies it (a single axis, or all
axes of a contiguous tensor). Phase 2 (nested-loop fallback for gaps/mixed broadcast)
is **not** implemented.

### Lane placement

```
sector_elems = 32 / itemsize          // 4 for f64, 8 for f32
waste(step)  = min(|step|, sector_elems)
```

- keep is absent, or both sides have step 1: lanes on the contracted side;
  `lanes = min(MAX_LANES, max(32, next_pow2(BLOCK / n_out)))`, capped by
  `next_pow2(n_contract)`. A full reduction is one output with 256 lanes.
- contracted step > 1 and keep step == 1: `lanes = 1`, `opb = 256`; a warp covers 32
  consecutive outputs whose reads are coalesced by the keep run.
- both `> 1`: choose `argmin(waste(con.step), waste(keep.step))`; lanes 32 on the
  contracted side, 1 on the keep side.
- no `lanes_need`; `opb = BLOCK / lanes`.

`BLOCK = 256`, `MAX_LANES = 256`, `WARP_LANES = 32`.

### Split

```
groups = ceil(n_out / opb)
split  = 1  if n_contract < 4*BLOCK or n_contract*n_out < 1<<20 or groups >= MIN_BLOCKS
       = min(ceil(MIN_BLOCKS / groups), min(512, max(1, n_contract/(lanes*4))))
chunk  = ceil(n_contract / split); split = ceil(n_contract / chunk)
```

with `MIN_BLOCKS = 512`. The split is only over a single run, so each block's range is
`[cta*chunk, min(...))`; a block walks `m = start + lane; m < end; m += lanes` (times
`U` accumulators).

- split == 1: kernel writes `POST(acc)` to `c[j]` directly.
- split > 1: kernel A writes raw accumulators to `partial[cta][j]`; kernel B
  combines in CTA order and writes `c[j]`. `partial` is `[split][n_out]`; var uses
  two slots, arg two slots (value, index).
- Deterministic: kernel B iterates CTA order; arg compares the global logical index,
  so ties are stable. The warp combine is a tree, but its tie-break is the absolute
  index, so it still returns the first maximum (tested with an all-equal matrix).
- Workspace is `split * n_out * slots * itemsize`, allocated only when split > 1.
- Kernel B uses one warp per output when `n_out <= 8 && split > 32` (full reductions);
  otherwise one thread per output. The warp version removed the serial 512-CTA walk
  from the full reduction (0.523 -> 0.484 ms f64).

### ILP

`U = 4` accumulators for unary, 4+4 for the two var slots, arg stays `U = 1`. The
source is compiled with `U = 4` only when `chunk >= 4 * lanes`; otherwise `U = 1`.
The unrolled tail costs more than it saves on the 16-element short-axis case (one
element per lane): U4 gave 1.78 ms there, U1 gives 1.05 ms, the same as the old
simple-loop kernel.

## Final geometry for the measured cases (f64, BLOCK=256)

| case | n_contract / n_out | lanes | opb | groups | split | chunk | U |
|---|---:|---:|---:|---:|---:|---:|---:|
| full 16 Mi | 16Mi / 1 | 256 | 1 | 1 | 512 | 32768 | 4 |
| C 2-D ax1 | 8192 / 2048 | 32 | 8 | 256 | 2 | 4096 | 4 |
| C 2-D ax0 | 2048 / 8192 | 1 | 256 | 8 | 64 | 32 | 4 |
| F 2-D ax1 | 2048 / 8192 | 1 | 256 | 8 | 64 | 32 | 4 |
| F 2-D ax0 | 2048 / 8192 | 32 | 8 | 1024 | 1 | 2048 | 4 |
| C 3-D middle | 256 / 256 | 1 | 256 | 256 | 1 | 256 | 4 |
| F 3-D middle | 256 / 256 | 1 | 256 | 256 | 1 | 256 | 4 |
| stride-2 | 8192 / 1024 | 32 | 8 | 128 | 4 | 2048 | 4 |
| 256^2 small | 256 / 256 | 32 | 8 | 32 | 1 | 256 | 4 |
| short ax0 (16 x 1Mi) | 16 / 1Mi | 1 | 256 | 4096 | 1 | 16 | 4 |
| short ax1 (1Mi x 16) | 16 / 1Mi | 16 | 16 | 65536 | 1 | 16 | 1 |

The rank-3 rows have 65K total work, below the split gate; one CTA per output group is
enough. The plan's earlier split-2 estimate for them was pessimistic. The small case
is deliberately not split (65K elements; a second launch would cost more than it
saves).

## Measured result (base clock, median of 3 rounds, ms)

Old binary is the pre-patch release; new is this branch. Same idle protocol
(`<= 45 C`, `<= 400 MHz` before each run; runs hit 1417 MHz).

| case | old | new | speedup |
|---|---:|---:|---:|
| `sum_full` f64 | 10.552 | **0.484** | 21.8x |
| `sum_full` f32 | 4.227 | **0.250** | 16.9x |
| C ax0 / F ax1 f64 | 0.612 / 0.799 | **0.463 / 0.462** | 1.32x / 1.73x |
| C ax1 / F ax0 f64 | 0.474 / 0.450 | **0.446 / 0.442** | 1.06x / 1.02x |
| C 3-D / F 3-D middle | refused | **0.461 / 0.451** | now runs |
| stride-2 middle | refused | **0.459** | now runs |
| `var_ax0` / `var_ax1` f64 | 0.589 / 0.492 | **0.473 / 0.466** | 1.25x / 1.06x |
| `argmax_ax0` / `argmax_ax1` f64 | 0.562 / 0.511 | **0.524 / 0.479** | 1.07x / 1.07x |
| `count_nonzero_ax1` f64 | 0.452 | **0.451** | parity |
| `mean_ax1` f64 | 0.472 | **0.454** | 1.04x |
| short ax0 f64 / short ax1 f64 | 0.484 / 1.052 | **0.497 / 1.050** | 0.97x / parity |
| short ax1 f32 | 0.390 | **0.446** | 0.87x (residual) |
| F ax1 f32 | 0.563 | **0.223** | 2.52x |
| C ax0 f32 | 0.300 | **0.228** | 1.32x |
| 256^2 small f64 / f32 | 0.0076 / 0.0040 | **0.0038 / 0.0038** | 2.0x / 1.05x |
| `any_ax1_c2d` f64 / f32 | not benched | **0.0166 / 0.0163** | 4.1x / 4.2x torch |

Against the pre-patch torch/CUB table: f64 `sum_full` 0.484 vs 0.468/0.448 (3-8%
slower), C ax1 0.446 vs 0.456/0.434, C ax0 0.463 vs 0.474/0.432, F ax1 0.462 vs
0.473/0.418, C 3-D 0.461 vs 0.453/0.424, F 3-D 0.451 vs 0.978/2.143 (2.2x/4.8x
faster), stride-2 0.459 vs 0.453/0.437, and `any` 0.0166 vs torch 0.068/CUB 0.096.
The full f32 row is 0.250 vs 0.213/0.225
(11-17% behind CUB/torch); short ax1 f32 is the only regression against the old
binary.

`copy` workarounds are no longer needed: `sum_ax1_c3d_copy` 1.376 -> direct 0.461;
`sum_ax1_stride2_copy` 0.800 -> direct 0.459.

## Code map

- `crates-device/rstsr-cuda/src/kernels/reduce_plan.rs`: `KeepMap` (134),
  `KEEP_MAP_STRUCT` (159), `ReducePlanK` (207), `keep_map` (238), `choose_lanes`
  (279), `choose_split` (304), `classify_reduce_k` (323); host tests in
  `mod tests_k`.
- `crates-device/rstsr-cuda/src/reduce_ops.rs`: `reduce_axes_setup_k` (98) allocates
  the K-order output and dispatches unary/pair.
- `crates-device/rstsr-cuda/src/kernels/reduce_unary.rs`: K-order/split/U template,
  `REDUCE_UNARY_COMBINE` and `REDUCE_UNARY_COMBINE_WARP`,
  `reduce_unary_launch` (449).
- `crates-device/rstsr-cuda/src/kernels/reduce_pair.rs`: same for `var`/`std`,
  `reduce_pair_launch` (306).
- `crates-device/rstsr-cuda/src/kernels/reduce_arg.rs`: same for
  `argmin`/`argmax`/`nanarg*`, `reduce_arg_launch` (331); keeps the
  `contracted_is_logical` check.
- `crates-device/rstsr-cuda/tests/test_kernels.rs`:
  `reduce_korder_split_and_layout_vs_cpu`, plus full-arg tie test.

## Tests

- Host: 163 lib tests pass, including 10 new K-plan tests (C/F 2-D/rank-3,
  stride-2, broadcast keep, empty sides, plan invariants, K-order requirement)
  and a guard that the split combine templates carry the preamble.
- GPU: `test_kernels` 53 pass / 3 environment-only failures (`libcutensor is not
  loadable` in the tensordot rows). `test_ops_wave`, `test_device_basic` and
  `test_einsum` pass.
- New GPU coverage: full/axis split f64 and f32, f32 mean/var split, std, l2,
  rank-3 C/F all axes, a stride-2 view that splits 8 ways, keepdims, bool
  any/all/count split, broadcast contracted and keep axes, ragged split
  `[100000,32]`, output strides versus CPU, full arg ties across a split, and
  min/max past the split gate on both combine variants. (The 256^2 case is
  benchmark-only.)
- Benchmark: 21.8x full f64, 16.9x full f32, the refusals now run, and the
  remaining gap is the f32 short-axis row.

## Remaining limits (not phase 2)

- Contracted part not one constant-step block -> `UnImplemented`.
- Arg on a contracted block whose memory order is not logical C order -> refused
  (`contracted_is_logical`).
- Keep rank > 32 axes -> `UnImplemented` (by-value map limit).
- No packing pass; a fully strided input still costs what its sector waste implies.
- f32 short-axis regression (0.390 -> 0.446): the U1 kernel matches old f64 but the
  f32 variant is 0.056 ms slower; worth a lane/geometry retune, not a correctness fix.

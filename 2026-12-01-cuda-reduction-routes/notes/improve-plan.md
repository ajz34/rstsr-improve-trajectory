# Plan: K-order reduction kernel for rstsr-cuda

Status: proposed, not implemented. Baseline numbers are the base-clock matrix in
`../results/summary.md`; the analysis is in `routes.md`/`design.md`.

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

## Why the current plan loses

| cause | evidence | fix |
|---|---|---|
| `lanes_need` raises lanes for occupancy, putting 16/64 lanes on the strided contracted side | C ax0 0.597 vs 0.474; F ax1 0.778 vs 0.473 (f64); f32 F ax1 2.58x | lanes on the unit side only; occupancy from a cross-block split |
| no cross-block split | full 10.33 ms, `grid=1`, `lanes=256`; CuPy generic 17 ms has the same bug, CUB 0.45 | `split` the contracted run, two-stage combine |
| output index is shape-order, so `c_ok`/`output_step` reject any keep part whose K order differs | rank-3 C/F middle refused; stride-2 refused; copies 3.0x/1.8x | enumerate `j` in K order; write `c[j]` into the dense K-order buffer |

All three are host-plan decisions; the summation tree itself is fine. The currently
accepted cases all have K order equal to shape order, so their output layout does not
change; the K-order rewrite only adds the refused cases.

## Proposed geometry

### Output map

For a reduction, the output buffer is dense K order. Build a `KeepMap` in K order:

- axes with `shape > 1` only (shape-1 axes consume no `j`);
- order = the `greedy_layout` order (`shape=1`/`stride=0` first, then `|stride|`);
  in practice sort the keep axes by `|lo.stride|`, which is strictly increasing for a
  dense K-order output;
- `shape[i]` from `lo`, `stride[i]` from the **input** keep layout `lm` (0 for a
  broadcast axis).

Kernel mapping, per output group:

```c
rstsr_usz r = j;
rstsr_isz base = 0;
for (int i = 0; i < keep.ndim; ++i) {
    rstsr_usz idx = r % keep.shape[i];
    r /= keep.shape[i];
    base += (rstsr_isz)idx * keep.stride[i];
}
```

`j` is the K-order flat index, which is also the memory index of the output buffer, so
`c[j]` is correct without a permutation. This handles C, F, rank-3 middle, sliced keep
axes and stride-0 broadcast keep axes with one rule. The map is passed by value as a
small `#[repr(C)]` struct (`ndim`, up to 32 `shape`, 32 `stride`) via `arg_bytes`;
no per-call H2D and no shape-specialised source.

### Contracted side

Keep the current `block_run` requirement for phase 1: the contracted axes must be one
constant-step block `(n_contract, step)`. Every measured case satisfies it (a single
axis, or all axes of a contiguous tensor). This is what `m*step` already does.

Phase 2 adds a nested-loop fallback for a contracted part that is not one block
(gaps, mixed broadcast), with `lanes=1` and no split; correctness first, performance
documented as not guaranteed.

### Lane placement

Pick the side that gives the smaller sector waste, not the side that fills the grid:

```
sector_elems = 32 / itemsize          // 4 for f64, 8 for f32
waste(step)  = min(|step|, sector_elems)
```

- keep is absent, or both sides have step 1: lanes on the contracted side;
  `lanes = 32`, except when `n_out` is tiny:
  `lanes = min(256, max(32, next_pow2(BLOCK / n_out)))`, capped by
  `next_pow2(n_contract)`, so a full reduction uses 256 lanes on one output.
- contracted step > 1 and keep step == 1: `lanes = 1`, `opb = 256`; a warp covers 32
  consecutive outputs, whose reads are coalesced by the keep run.
- both `> 1`: choose `argmin(waste(con.step), waste(keep.step))`; lanes = 32 on the
  contracted side, 1 on the keep side.
- no `lanes_need`; `opb = BLOCK / lanes`.

### Split

```
groups = ceil(n_out / opb)
split  = clamp(ceil(MIN_BLOCKS / groups), 1, max_split)
chunk  = ceil(n_contract / split); split = ceil(n_contract / chunk)
```

with `MIN_BLOCKS = 512`, `max_split = max(1, n_contract / (lanes * 4))` and a small-work gate
(`n_contract < 4*BLOCK` or `n_contract*n_out < 1<<20` -> `split = 1`). The split is
only over a single run, so each block's range is `[cta*chunk, min(...))`; a block
walks `m = start + lane; m < end; m += lanes` (times `U` accumulators).

- split == 1: kernel writes `POST(acc)` to `c[j]` directly (today's path).
- split > 1: kernel A writes raw accumulators to `partial[cta][j]`; kernel B
  (one thread per output) combines in CTA order and writes `c[j]`.
  `partial` is `[split][n_out]`, so kernel A's writes are contiguous; kernel B's reads
  are coalesced per CTA. Var uses two slots, arg two slots (value, index).
- Deterministic: kernel B iterates CTA order; arg compares the global logical index
  (each CTA's partial carries the global `m`), so ties are stable.
- Workspace is `split * n_out * slots * itemsize` (max ~2 MB in the measured matrix),
  allocated only when split > 1.

Two-stage is the phase-1 choice: one extra launch (~3 us) and a tiny partial pass for
a 0.45 ms kernel, much simpler than PyTorch's semaphore last-block combine. A
single-launch semaphore variant can follow if the launch overhead matters.

### ILP

Add `U = 4` accumulators for unary, `U = 4` for each of the two var slots (8 registers),
and `U = 2` for arg, combined before the lane tree. This matters when a split leaves
each thread only 32-64 elements.

## Plan table for the measured matrix (f64, BLOCK=256)

| case | lanes | opb | groups | split | chunk |
|---|---:|---:|---:|---:|---:|
| full 16 Mi | 256 | 1 | 1 | 512 | 32768 |
| C 2-D ax1 | 32 | 8 | 256 | 2 | 4096 |
| C 2-D ax0 | 1 | 256 | 32 | 16 | 128 |
| F 2-D ax1 | 1 | 256 | 8 | 64 | 128 |
| F 2-D ax0 | 32 | 8 | 1024 | 1 | 2048 |
| C 3-D middle | 1 | 256 | 256 | 2 | 128 |
| F 3-D middle | 1 | 256 | 256 | 2 | 128 |
| stride-2 | 32 | 8 | 128 | 4 | 2048 |
| 256^2 small | 32 | 8 | 32 | 1 | 256 |

The small case is deliberately not split (65K elements; a second launch would be a
larger cost than the gain).

## Expected (base clock)

| case | now | projected |
|---|---:|---:|
| `sum_full` f64 | 10.33 | 0.46-0.50 |
| `sum_full` f32 | 4.37 | 0.22-0.24 |
| C ax0 / F ax1 f64 | 0.597 / 0.778 | 0.46-0.50 |
| F ax1 f32 | 0.545 | 0.22-0.24 |
| C/F 3-D middle | refused | 0.45-0.50 |
| stride-2 | refused | 0.45-0.50 |
| `var_ax0` f64 | 0.568 | 0.47-0.50 |
| copy workarounds | 1.376 / 0.800 | removed |
| 256^2 small | 0.007 | 0.007 |

The full reduction is the 22x row; the rest are 1.3-2.6x rows that should collapse to
the roof. `var`/`arg` follow the same geometry; `var` keeps its one-pass formula.

## Code changes

1. **Plan split**: keep `classify_reduce` (rename to `classify_vecdot`) for the
   caller-provided output; add `classify_reduce_k` returning `ReducePlanK` with
   `lanes`, `opb`, `n_contract`, `con_step`, `n_out`, `keep: KeepMap`, `split`,
   `chunk`. Reduce-only unit tests move to the new function.
2. **`KeepMap`**: build from `lm`/`lo`; pass by value via `FlatLaunch::arg_bytes`
   (`#[repr(C)]`, 8-byte fields). `MAX_KEEP_AXES = 32`; a higher-rank input raises a
   clear `UnImplemented` until a device-pointer map exists.
3. **Kernels**: `reduce_unary`, `reduce_pair`, `reduce_arg` get the K-order base loop,
   the split range, `U` accumulators, and a second combine kernel. Kernel source keys
   stay `(op, dtype, lanes, block, has_split)` - no shapes baked in, so the NVRTC cache
   stays stable.
4. **Launchers**: allocate the partial buffer only for split > 1; launch with
   `grid=(groups, split)`; kernel B with `grid=ceil(n_out/256)`.
5. **Empty/0-d**: unchanged (`n_contract == 0` fill; rank-0 keep map; no split).
6. **Contraction path**: no change; `vecdot` keeps `out_step_a/b` and shape-order `j`.

## Phases

1. Branch `261201/cuda-reduce-korder`; baseline tests. Add host-only tests for
   `KeepMap`/lane/split and a CPU-vs-CUDA layout/value matrix.
2. `classify_reduce_k` + `KeepMap` + K-order unary kernel, split == 1 only. Benchmark
   the cases that do not need split; confirm output strides match CPU.
3. Split + kernel B for unary, then pair, then arg; benchmark the full matrix.
4. Phase 2 fallback for non-run contracted parts; broadcast contracted axes; lift the
   arg logical-index restriction if feasible.
5. `U = 4` ILP and tuning (`MIN_BLOCKS`, split cap, small-work gate). Optional
   semaphore variant.

## Open decisions

- Two-stage split (recommended for phase 1) versus semaphore from the start.
- Keep the output K-order contract as public behaviour (same as CPU rayon) and document
  that users call `to_contig` if they need C order.
- Maximum keep rank 32 via the by-value map; a device-pointer map only if >32 is
  needed.
- Arg on a permuted contracted block stays refused in phase 1 (its logical index is
  not `m`); revisit in phase 2.

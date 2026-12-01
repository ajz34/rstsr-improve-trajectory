---
name: cuda-reduction-routes-facts
description: 2026-12-01 rstsr-cuda unary reduction vs CuPy/PyTorch on the RTX 5070 at base clock - contiguous reductions at roof (0.454 vs 0.456 f64; 0.226 vs 0.229 f32), but full reduction 22x/20x slower (10.33/4.37 ms vs 0.468/0.213) because n_out=1 pins one block (CuPy generic has the same 17 ms bug, CUB fixes it at 0.45); lane-occupancy raising puts 16/64 lanes on strided contracted axes (C ax0 1.26x, F ax1 1.64x f64 / 2.58x f32); rank-3 middle and stride-2 are refused while copy workarounds cost 3.0x/1.8x direct; torch and CuPy also degrade on F rank-3 middle (0.98/2.07 ms) because keep axes are not stride-sorted (CuPy disables _sort_axis when len(out_axis)>1, torch walks shape-order output); one-pass var is 8.0x torch f64 (Welford f64 divide) but a tie for f32; argmax 2.6x / count_nonzero 3.3x faster than torch f64; CuPy 14.1.1 has no 128-element CUB threshold so 1M x 16 segments cost 67 ms, main fixes it; no GPU clock lock on this laptop, base 1417 MHz short runs vs 2.4-2.6 GHz boost (full reduction scales 1.7x, bandwidth rows 1.0-1.2x)
metadata:
  type: reference
---

Experiment `2026-12-01-cuda-reduction-routes/`, rstsr `6e37343`, CuPy wheel 14.1.1 (checkout `8f7a35d16`),
PyTorch 2.13.0+cu132 (checkout `ff4f371`). Primary matrix runs from idle and stays at the 1417 MHz
base clock (`run_matrix_base.sh`, trace 95/100 samples); a boost run (`run_matrix.sh`, 20 s burn,
2.4-2.6 GHz) is only for clock sensitivity. Effective GB/s on ideal bytes; two-pass var shows half.

rstsr-cuda plan facts that explain the rows: `BLOCK=256`, `MIN_BLOCKS=512`, `lanes = max(lanes_free,
ceil(512*256/n_out))` capped at `min(next_pow2(n_contract),256)`, `grid = n_out/(256/lanes)`, no
cross-block contraction split, output must be one shape-order unit run. `sum_full` -> lanes 256,
grid 1, 8 warps on one SM, one dependent accumulator -> 13 GB/s f64. `sum_ax0_c2d` (contract step
8192) -> lanes 16 on the strided side; `sum_ax1_f2d` -> lanes 64. `C 3-D`/`F 3-D` middle refuse
with "output part ... row-major run"/"output must be ... unit step"; stride-2 refuses with "no
unit-stride run on either". Workaround `swapaxes().to_contig(RowMajor)` costs 3 passes: 1.376 /
0.800 ms vs torch direct 0.453.

Route reading: CuPy generic maps outputs to low thread bits (`_J_offset = tid >> popc(block_stride-1)`)
and chooses `block_stride` from the innermost contiguous run, but `_sort_axis` is only enabled for
`nin==1, len(out_axis)<=1, not C-contiguous`, so a F multi-axis output gets 512 lanes on a
stride-65536 reduce axis and 2.07 ms. PyTorch uses TensorIterator + `block.x` reduce vs output with
one stride comparison (`strides[0] < strides[num_reduce_dims]`) and a `ctas_per_output` split; its
output index is shape order, so the F 3-D middle case walks the wrong axis (0.978 ms) while C is
0.453. CPU rayon normalizes to K order, allocates the output with `layout_for_array_copy(&lm, K)`,
and specializes on `get_axes_composition` contiguous pieces; that is the design to port (K-order
flat output + unit run + outer offsets + cross-block split + 4-way ILP).

Key measured numbers (f64 base, ms): `sum_full` torch 0.468 / CUB 0.448 / generic 17.03 / rstsr
10.33; `sum_ax1_c2d` 0.456/0.434/0.436/0.454; `sum_ax0_c2d` 0.474/0.432/0.431/0.597;
`sum_ax1_f2d` 0.473/0.418/0.414/0.778; `sum_ax0_f2d` 0.458/0.660/0.641/0.432; C3D refused (torch
0.453); F3D refused (torch 0.978, CuPy 2.069); stride2 refused (torch 0.453); short ax0 0.461/0.997/
0.978/0.460; short ax1 1.592/67.1/1.006/1.009; var ax1 3.762/1.014/1.005/0.469; var ax0 3.117/0.918/
0.896/0.568; argmax ax1 1.215/2.062/0.805/0.468; count_nonzero 1.416/0.483/0.419/0.432; any
0.068/0.096/0.127/n-a; small 0.006/0.019/0.010/0.007. f32 full 0.213/0.225/16.24/4.368; f32 F ax1
0.211/0.247/0.247/0.545; f32 var ax1 0.232/0.605/0.617/0.226; f32 count 1.222/0.201/0.218/0.227.

Protocol pitfalls: no `nvidia-smi -lgc` permission; short configs after idle do **not** boost, so a
"cooled" matrix measures 1417 MHz, and a long burn boosts to 2.4-2.6 but drops back to 1417 during
memory-bound configs; the clock trace must be kept. A background load cannot be used (it steals SMs).
Python `make_host` originally ignored the dtype and made every "f32" row f64 - check that the
f32 benchmark actually allocates f32 host data before trusting f32 comparisons.

Follow-up committed on `261201/cuda-reduce-korder` as `6bc956a`; the same-day two-axis
review fixed `min`/`max` on the split path (see `cuda-split-combine-second-nvrtc-program.md`),
added a stride-2 GPU test and deduplicated the combine launchers (`05de2bf`..`187c16a`, -2 lines net,
`notes/review-261201.md`); pushed to `ajz34` and opened as RESTGroup/rstsr#181 (CI not tracked by agent, per owner). K-order `KeepMap` output matching
`layout_for_array_copy(lm, K)`, cross-block split with deterministic combine, warp combine for
`n_out <= 8`, lanes on the coalesced side, `U=4` only when `chunk >= 4*lanes`. Old-vs-new medians
(f64 base, 3 rounds): full 10.552 -> 0.484 (21.8x), f32 full 4.227 -> 0.250 (16.9x), C ax0 0.612 ->
0.463, F ax1 0.799 -> 0.462, C3D/F3D/stride2 refused -> 0.461/0.451/0.459, var ax0 0.589 -> 0.473,
argmax ax0 0.562 -> 0.524, small 0.0076 -> 0.0038, any 0.0166 (4.1x torch). New is 3-8% behind CUB on f64 full and 2-11% on
the roof rows; f32 full 0.250 vs CUB 0.225/torch 0.213; short ax1 f32 regressed 0.390 -> 0.446.
Full detail in `2026-12-01-cuda-reduction-routes/notes/improve-plan.md`.

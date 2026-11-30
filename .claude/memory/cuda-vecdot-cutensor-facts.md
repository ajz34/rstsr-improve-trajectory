---
name: cuda-vecdot-cutensor-facts
description: 2026-11-29 cuTENSOR vs hand reduce-kernel vecdot micro-benchmark on the RTX 5070 - at DRAM the hand kernel ties cuTENSOR for served row-major layouts (c1 356 vs 352, c3 201 vs 200 f64) and is 2.2-3.7x faster when L2-resident, but its output-tied grid (lanes capped at 256, min 8 blocks) collapses for n_out < 32 (24 GB/s at n_out=1 vs 349; 1-D dot 14x, f32 full reduction 26x slower), refuses pi,ip->p with b stored (i,p) (copy workaround 0.59x), and has no broadcast entry; cuTENSOR serves all cases at 327-356 GB/s f64 / 145-828 f32 (c3 layout-limited at 200/145, hand 1.67x faster in f32), engine one-shot front-end costs 3.3 us + 0.9 us allocation over a held plan, measured roofs: read-2 350 GB/s, 2R1W 338 f64 / 391 f32
metadata:
  type: reference
---

Bench for `2026-11-29-cuda-vecdot-cutensor/`: cases c1 `pi,pi->p`, c3 `pi,pi->i`, c4 `pi,ip->p`
with b stored `(i,p)`, c4v the same with b stored `(p,i)` viewed `.t()`, c2 `pi,tpi->p`, c2b
`pi,tpi->tp`, 1-D dot, full reduction `pi,pi->`, and an `n_out = 1..64` sweep at fixed 16 Mi
elements. Metric is effective bandwidth on ideal bytes; held `Plan` (descriptors built once) vs
`rt::cuda::einsum[_f]` vs `rt::vecdot[_f]`. p=i=2048 f64: c1 352/356 (plan/hand), c3 200/201,
c4 327/193 (copy), c4v 348/356, c2 352, c2b 352; f32 c1 626/828, c3 145/242, c4 266/181,
c4v 605/827, c2 348, c2b 353. p=i=1024 f64 hand 2.2x (c1) and 3.7x f32. `n_out` cliff at 16 Mi:
hand 24/48/93/183/307/352/356 GB/s for n_out 1/2/4/8/16/32/64 vs plan 349-357. Roofs: dot1d
350 f64 / 349 f32 at 16 Mi, triad 338 f64 / 391 f32. The hand classifier refuses c4 for every
shape (steps 1/p in, i/1 out) and rejects the c2b broadcast output; c4's copy workaround moves
1.5x traffic (193 ideal GB/s = 290 raw). Engine front-end measured 3.3 us + 0.85 us alloc at
256^2; cold per-shape einsum 0.09-1.25 ms, first-in-process 6-10 ms. Validation max normalized
error 2.6e-4 f64 / 3.8e-3 f32; per-cell spread 1.5-2.1 % (plan_build 11-18 %). All cache-resident
numbers reuse the same buffers across calls, so only the 2048^2/16 Mi cells are DRAM conclusions.

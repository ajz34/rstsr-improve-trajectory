# Efficiency: measured routes on the RTX 5070 Laptop

## Protocol

- GPU: RTX 5070 Laptop, 8 GiB, sm_120, 36 SMs, 32 MiB L2, driver 595.99.02,
  CUDA 13.2.78. Max SM clock 3090 MHz, memory 12001 MHz, power cap 115 W.
- **Primary numbers: base clock.** `nvidia-smi -lgc` is not permitted, so the
  clock cannot be pinned. Each config is therefore started from idle
  (`<= 45 C`, `<= 400 MHz`) and kept short (~1 s); the trace for the primary
  run is 95/100 samples at **1417 MHz**. This is the laptop's power-capped
  base clock, not a boost number. It is the only regime in which all four
  implementations were measured under the same conditions.
- **Secondary numbers: boost window.** A 20 s matmul burn brings the GPU to
  ~2.4–2.6 GHz / 55 C; the same matrix then runs without cooling. These are
  indicative (the clock drifts between 1.4 and 2.6 GHz) and are used only for
  the clock-sensitivity table, not for the route comparison.
- Timing: median of 2 rounds × 3 trials; each trial is the median of 3 inner
  repeats of a 20 ms budget. `RED_BENCH_TRIALS=3 RED_BENCH_TIME=0.02
  RED_BENCH_REPEAT=3`.
- Every library allocates its output on every call. No `.item()` /
  host-sync is inserted for torch or CuPy; the timer syncs the stream after
  the repeat loop. rstsr `sum_axes(None)` is the public full-reduction path,
  which internally does D2H (and H2D for the 0-d output) — this is noted where
  it matters.
- `var`/`std` use `correction=0` (torch) and `ddof=0` (CuPy); the benchmark
  uses `var`, not `std` (identical traffic).
- Effective GB/s = ideal bytes / time. `actual_bytes` in `summary.csv`
  accounts for the CuPy two-pass (+134 MB) and the rstsr copy workaround
  (3x). A two-pass var therefore shows half its real bandwidth.
- CuPy: installed 14.1.1 wheel. Its CUB path has no small-segment threshold
  (main added `CUB_REDUCE_SIZE_THRESHOLD = 128`); `cupy_cccl` is not
  available in the wheel and was not run. This matters for the two short-axis
  rows and is called out there.
- Failed rstsr launches are recorded as `refused` and excluded from ratios;
  the copy workarounds are separate rows and only exist for rstsr (the other
  libraries reduce the same view directly).

## Roofline at base clock

The fastest contiguous reduction in the primary run is 313 GB/s f64
(CuPy C axis 0) and 334 GB/s f32 (torch F axis 0); the fastest elementwise
2R1W on the same GPU is 328/330 GB/s. The practical 1R1W roof at 1417 MHz is
therefore ~310–335 GB/s. A prior session measured a ~350 GB/s read roof at
boost clocks; the gap is the clock/power state, not the code. Cases at
300–325 GB/s below are at the roof; cases at 140–180 GB/s are not.

## Tables

## f64

| case | torch | cupy_cub | cupy_generic | rstsr |
|---|---|---|---|---|
| `sum_full` | 0.468 (287) | 0.448 (300) | 17.028 (8) | 10.333 (13) |
| `sum_ax1_c2d` | 0.456 (294) | 0.434 (309) | 0.436 (308) | 0.454 (296) |
| `sum_ax0_c2d` | 0.474 (283) | 0.432 (311) | 0.431 (312) | 0.597 (225) |
| `sum_ax1_f2d` | 0.473 (284) | 0.418 (322) | 0.414 (325) | 0.778 (173) |
| `sum_ax0_f2d` | 0.458 (293) | 0.660 (203) | 0.641 (210) | 0.432 (311) |
| `sum_ax1_c3d` | 0.453 (297) | 0.424 (318) | 0.420 (321) | refused |
| `sum_ax1_f3d` | 0.978 (138) | 2.143 (63) | 2.069 (65) | refused |
| `sum_ax1_stride2` | 0.453 (148) | 0.437 (154) | 0.426 (158) | refused |
| `sum_ax0_c2d_short` | 0.461 (309) | 0.997 (143) | 0.978 (146) | 0.460 (310) |
| `sum_ax1_c2d_short` | 1.592 (90) | 67.116 (2) | 1.006 (142) | 1.009 (141) |
| `mean_ax1_c2d` | 0.452 (297) | 0.443 (303) | 0.458 (293) | 0.453 (296) |
| `var_ax1_c2d` | 3.762 (36) | 1.014 (132) | 1.005 (134) | 0.469 (286) |
| `var_ax0_c2d` | 3.117 (43) | 0.918 (146) | 0.896 (150) | 0.568 (237) |
| `argmax_ax1_c2d` | 1.215 (110) | 2.062 (65) | 0.805 (167) | 0.468 (287) |
| `argmax_ax0_c2d` | 0.868 (155) | 0.904 (149) | 0.884 (152) | 0.545 (246) |
| `count_nonzero_ax1_c2d` | 1.416 (95) | 0.483 (278) | 0.419 (321) | 0.432 (311) |
| `any_ax1_c2d` | 0.068 (245) | 0.096 (174) | 0.127 (132) | - |
| `sum_ax1_small` | 0.006 (92) | 0.019 (27) | 0.010 (53) | 0.007 (70) |

### f64: refusal workarounds (rstsr only)

| case | rstsr |
|---|---|
| `sum_ax1_c3d_copy` | 1.376 (98) |
| `sum_ax1_stride2_copy` | 0.800 (84) |

## f32

| case | torch | cupy_cub | cupy_generic | rstsr |
|---|---|---|---|---|
| `sum_full` | 0.213 (315) | 0.225 (298) | 16.238 (4) | 4.368 (15) |
| `sum_ax1_c2d` | 0.229 (293) | 0.224 (300) | 0.217 (309) | 0.226 (297) |
| `sum_ax0_c2d` | 0.209 (322) | 0.232 (290) | 0.232 (290) | 0.305 (220) |
| `sum_ax1_f2d` | 0.211 (318) | 0.247 (272) | 0.247 (272) | 0.545 (123) |
| `sum_ax0_f2d` | 0.201 (334) | 0.214 (314) | 0.291 (230) | 0.213 (316) |
| `sum_ax1_c3d` | 0.212 (317) | 0.220 (306) | 0.218 (309) | refused |
| `sum_ax1_f3d` | 0.869 (78) | 1.048 (64) | 1.039 (65) | refused |
| `sum_ax1_stride2` | 0.235 (143) | 0.213 (157) | 0.211 (159) | refused |
| `sum_ax0_c2d_short` | 0.230 (310) | 0.547 (130) | 0.541 (132) | 0.227 (315) |
| `sum_ax1_c2d_short` | 0.611 (117) | 11.213 (6) | 0.627 (114) | 0.378 (188) |
| `mean_ax1_c2d` | 0.226 (297) | 0.227 (295) | 0.219 (306) | 0.226 (297) |
| `var_ax1_c2d` | 0.232 (289) | 0.605 (111) | 0.617 (109) | 0.226 (297) |
| `var_ax0_c2d` | 0.224 (300) | 0.470 (143) | 0.470 (143) | 0.297 (226) |
| `argmax_ax1_c2d` | 0.207 (325) | 0.354 (190) | 0.246 (273) | 0.215 (312) |
| `argmax_ax0_c2d` | 0.228 (294) | 0.242 (277) | 0.242 (277) | 0.233 (289) |
| `count_nonzero_ax1_c2d` | 1.222 (55) | 0.201 (335) | 0.218 (307) | 0.227 (295) |
| `any_ax1_c2d` | 0.069 (245) | 0.096 (174) | 0.127 (132) | - |
| `sum_ax1_small` | 0.004 (75) | 0.005 (50) | 0.005 (52) | 0.004 (68) |

### f32: refusal workarounds (rstsr only)

| case | rstsr |
|---|---|
| `sum_ax1_c3d_copy` | 0.881 (76) |
| `sum_ax1_stride2_copy` | 0.362 (93) |

## Reading the numbers

### At roof: contiguous contractions

`sum_ax1_c2d` (f64 0.456/0.454 torch/rstsr; f32 0.229/0.226) and
`sum_ax0_f2d` (0.458/0.432; 0.201/0.213) are at roof for both libraries. The
plan's `lanes = 32` on a unit-stride contraction is the right choice; the
shared-memory stage (lanes 64 in the 2-D cases) costs only a few percent.
`mean` is the same kernel with a post-divide (0.452/0.453 f64).

### The full reduction collapses

`sum_full` (16 Mi elements, all axes): rstsr **10.33 ms f64 / 4.37 ms f32**
(13/15 GB/s) vs torch 0.468/0.213 and CUB 0.448/0.225. That is 22x/20x
slower. `n_out = 1` pins `lanes = 256` and `grid = 1`; 8 warps on one SM run
a serial dependent chain over 65 536 elements/lane and cannot hide load
latency. CuPy's generic path has the same failure (17.0 ms) and CUB fixes it
(0.45), which is the clearest evidence that the fix is a cross-block combine,
not a faster per-thread loop. The 1.69x speedup of this row at boost clock
is exactly the single-SM latency scaling; the bandwidth-bound rows move by
only 1.0–1.2x.

### Contracted axis is strided: 1.26x (f64), 1.46x (f32) C; 1.64x/2.58x F

`sum_ax0_c2d` (reduce axis 0) has `lanes_free = 1` because the contracted
stride is 8192, so `lanes_need = 16` puts all 16 lanes on a 64 KiB stride.
`sum_ax1_f2d` is worse (`lanes = 64` on a 2 KiB stride, plus the shared
stage). Measured 0.597 vs 0.474 (f64 C), 0.778 vs 0.473 (f64 F), 0.305 vs
0.209 (f32 C), 0.545 vs 0.211 (f32 F). The relative penalty grows for f32 F
because 32 lanes x 4 B covers only 128 B over 32 sectors. CuPy, by contrast,
puts its 32 outputs in the low thread bits (C axis 0: 0.431) — the same
total work, different assignment of threads to the strided side.

### Rank-3 middle axis: refused; the workaround is 3x worse than direct

`sum_ax1_c3d` (keep axes 0 and 2, C order) is refused with "output part is
not a row-major run in shape order"; `sum_ax1_f3d` is refused with "output
must be a contiguous run with unit step". The copy workaround
(`swapaxes(...).to_contig(RowMajor)` then reduce) reads+copies+writes 3x the
bytes: 1.38 ms f64 / 0.91 ms f32, vs torch 0.453/0.212 and CuPy
0.420/0.218 for the direct view. Torch and CuPy do run this case, but not at
roof on F order (torch 0.978 f64, CuPy 2.07 f64), because neither normalizes
the keep-axis order for a multi-axis output (torch walks the shape-order
output index; CuPy disables `_sort_axis` when `len(out_axis) > 1`). This is
the strongest case for a K-order implementation: a correct kernel would be
~0.45 ms, i.e. 2.2x faster than torch on F and 4.6x faster than CuPy,
without a copy.

### Stride-2 view: refused; the copy loses to a direct strided kernel

The 1024x8192 view of a (1024,8192,2) tensor has contracted step 2 and
output step 16384; neither is unit, so the plan refuses. The copy workaround
is 0.800 ms f64 / 0.376 ms f32, vs torch 0.453/0.235 and CuPy 0.437/0.213
direct. A direct strided kernel would fetch 2x the sectors but avoid the
third pass; the copy is 1.77x/1.60x slower than torch, so packing is the
wrong default. (The copy itself is at roof: 201 MB / 0.80 ms = 251 GB/s.)

### Short contraction

Two shapes with `n_contract = 16` and 1 Mi outputs, differing only in which
axis is contracted:

- reduce axis 0 (`16 x 1048576`): rstsr 0.460 f64 / 0.227 f32, torch
  0.461/0.230, CuPy 0.997/0.541. The plan uses `lanes = 1`, 256 outputs per
  block, one thread per output — exactly right, and 2.2x faster than CuPy.
- reduce axis 1 (`1048576 x 16`): rstsr 1.009/0.378, torch 1.592/0.611,
  CuPy generic 1.006/0.627, **CuPy CUB 67.1/11.2 ms**. The generic kernels
  are all ~1 ms; CUB's per-segment overhead with a million 16-element
  segments is catastrophic. On CuPy main the 128-element threshold removes
  this case from the CUB path; 14.1.1 has no threshold. This is a route
  selection bug, not a kernel quality issue, and it shows why a fast path
  needs a lower-bound guard as well as a shape guard.

### `var`: one pass wins for f64, ties for f32

`var_ax1_c2d` f64: rstsr 0.469 (286 GB/s ideal) vs CuPy 1.014 (two pass) vs
torch 3.762 (Welford). rstsr is **8.0x faster than torch and 2.2x faster
than CuPy**. `var_ax0_c2d`: 0.568 vs 0.918/3.117 (5.5x / 1.6x). The one-pass
formula is the CPU's, and on this GPU f64 division dominates Welford.
For f32, torch Welford is at roof (0.232 vs rstsr 0.226) and CuPy's two pass
is the loser (0.605). So the win is dtype- and hardware-dependent, not a
universal "one pass is better". Numerical caveat: `Σx²/n − mean²` cancels
for large `mean` / small variance; a shifted one-pass or two-pass fallback is
the correct hardening, and the benchmark data is standard normal (no
cancellation stress).

### `argmax`, `count_nonzero`, `any`

- `argmax_ax1_c2d` f64: rstsr 0.468 vs torch 1.215 (2.6x) vs CuPy generic
  0.805 (1.7x); CuPy CUB 2.06 is *worse* than its generic path. On axis 0
  rstsr is 0.545 vs torch 0.868 and CuPy 0.884.
- f32 argmax: rstsr 0.215 vs torch 0.207 vs CuPy 0.246 — parity, and the
  torch advantage is gone. The f64 gap is torch's 16-byte `at::pair`
  accumulator, not a fundamental difference.
- `count_nonzero` f64: rstsr 0.432 vs torch 1.416 (3.3x) vs CuPy 0.419.
  f32: 0.227 vs 1.222 (5.4x) vs 0.201. Torch's iterator path is
  element-rate-bound (~12 Gelem/s) while rstsr/CuPy count at 39/74 Gelem/s.
- `any` (not implemented in the Rust harness): torch 0.068 f64, CuPy
  0.096; both are far below a full read because the predicate path is
  cheap. rstsr's `any`/`all` go through the same unary kernel (`int`
  accumulator, `|`/`&` fold), so the plan analysis above applies unchanged;
  only the functor is cheaper.

### Small sizes

`256x256` reduce axis 1: torch 6 µs, rstsr 7 µs, CuPy 10/19 µs f64. The
launch overhead dominates; rstsr's 256-lane tree (one element per lane) is
hidden inside it. This is the only row where rstsr is slower than torch by
more than 20% at roof, and it is 1 µs.

## Clock sensitivity (boost window, indicative)

| dtype | case | impl | base ms | boost ms | speedup |
|---|---|---|---:|---:|---:|
| f64 | `sum_full` | rstsr | 10.333 | 6.117 | 1.69x |
| f64 | `sum_full` | torch | 0.468 | 0.427 | 1.10x |
| f64 | `sum_full` | cupy_cub | 0.448 | 0.381 | 1.18x |
| f64 | `sum_ax1_c2d` | rstsr | 0.454 | 0.383 | 1.18x |
| f64 | `sum_ax0_c2d` | rstsr | 0.597 | 0.604 | 0.99x |
| f64 | `sum_ax1_f2d` | rstsr | 0.778 | 0.763 | 1.02x |
| f64 | `sum_ax0_f2d` | rstsr | 0.432 | 0.377 | 1.15x |
| f64 | `var_ax1_c2d` | rstsr | 0.469 | 0.384 | 1.22x |
| f64 | `var_ax1_c2d` | torch | 3.762 | 2.940 | 1.28x |
| f64 | `argmax_ax1_c2d` | rstsr | 0.468 | 0.383 | 1.22x |
| f64 | `argmax_ax1_c2d` | torch | 1.215 | 0.945 | 1.29x |
| f64 | `argmax_ax1_c2d` | cupy_generic | 0.805 | 0.430 | 1.87x |
| f32 | `sum_full` | rstsr | 4.368 | 2.737 | 1.60x |
| f32 | `sum_ax1_f2d` | rstsr | 0.545 | 0.359 | 1.52x |
| f32 | `var_ax1_c2d` | rstsr | 0.226 | 0.193 | 1.17x |

The pattern is the expected one: the single-block full reduction scales with
SM clock (1.6–1.7x); the bandwidth-bound rows are already at the DRAM roof
and move by ~1.0–1.2x; `sum_ax0_c2d` and `sum_ax1_f2d` f64 do not move,
which is the signature of a transaction-bound kernel (the extra sectors, not
the arithmetic, are the limit). The boost run is kept in
`results/raw_boost/` and `results/boost/summary.md` but should not be used
for cross-library ratios: the clock was not stable across configs (it dips
when a config is memory-bound and rises when it is compute-bound).

## What is fair and what is not

- **Fair:** all libraries allocate a fresh output, all use the same host
  data, all read the same 134 MB, all are measured with the same timer and
  the same stream-sync point. The base-clock run holds the clock at 1417 MHz.
- **Not fair (documented):** rstsr's full reduction includes a D2H/H2D round
  trip inside `sum_axes(None)`; at 10 ms it is invisible, after a fix it
  would be a few percent. The copy workaround is a workaround, not a library
  path. CuPy's CUB numbers are from 14.1.1 without the 128-element threshold;
  main would move the short-axis row to the generic path.
- **Not measured:** `prod`/`min`/`max`/`l2_norm`/`all`/`std` as separate
  rows (same geometry as the rows above; `std` would add a sqrt, `all` is the
  `int` fold), and the CCCL path (not in the wheel).

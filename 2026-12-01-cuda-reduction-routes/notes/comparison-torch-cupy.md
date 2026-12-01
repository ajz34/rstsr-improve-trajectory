# RSTSR vs PyTorch and CuPy

The 17 float rows use the new branch `261201/cuda-reduce-korder` median of three base-clock rounds from `results/korder/` (each round is a median of three trials), and the pre-existing primary-matrix numbers in `results/summary.csv` for PyTorch and CuPy in `results/summary.csv` (median of two base-clock rounds, each three trials). The `any` row was added later by the same new harness (three base-clock rounds), against the existing torch/CuPy `any` baseline; there was no full matrix rerun. The protocol is the same (idle <= 45 C, <= 400 MHz before each config, runs at 1417 MHz), but the runs are not simultaneous; differences of a few percent are clock noise.

Units: ms. `rstsr / best` uses the fastest of torch, CuPy CUB and CuPy generic; < 1 means RSTSR is faster. All 18 rows now have an RSTSR time.

## f64

| case | rstsr new | torch | CuPy CUB | CuPy generic | rstsr / best |
|---|---:|---:|---:|---:|---:|
| `sum_full` | 0.484 | 0.468 | 0.448 | 17.028 | 1.08 |
| `sum_ax1_c2d` | 0.446 | 0.456 | 0.434 | 0.436 | 1.03 |
| `sum_ax0_c2d` | 0.463 | 0.474 | 0.432 | 0.431 | 1.07 |
| `sum_ax1_f2d` | 0.462 | 0.473 | 0.418 | 0.414 | 1.12 |
| `sum_ax0_f2d` | 0.442 | 0.458 | 0.660 | 0.641 | **0.96** |
| `sum_ax1_c3d` | 0.461 | 0.453 | 0.424 | 0.420 | 1.10 |
| `sum_ax1_f3d` | 0.450 | 0.978 | 2.143 | 2.069 | **0.46** |
| `sum_ax1_stride2` | 0.459 | 0.453 | 0.437 | 0.426 | 1.08 |
| `sum_ax0_c2d_short` | 0.497 | 0.461 | 0.997 | 0.978 | 1.08 |
| `sum_ax1_c2d_short` | 1.049 | 1.592 | 67.116 | 1.006 | 1.04 |
| `sum_ax1_small` | 0.0038 | 0.0057 | 0.019 | 0.0098 | **0.67** |
| `mean_ax1_c2d` | 0.454 | 0.452 | 0.443 | 0.458 | 1.02 |
| `var_ax1_c2d` | 0.466 | 3.762 | 1.014 | 1.005 | **0.46** |
| `var_ax0_c2d` | 0.473 | 3.117 | 0.918 | 0.896 | **0.53** |
| `argmax_ax1_c2d` | 0.479 | 1.215 | 2.062 | 0.805 | **0.59** |
| `argmax_ax0_c2d` | 0.524 | 0.868 | 0.904 | 0.884 | **0.60** |
| `count_nonzero_ax1_c2d` | 0.451 | 1.416 | 0.483 | 0.419 | 1.08 |
| `any_ax1_c2d` | 0.0166 | 0.068 | 0.096 | 0.127 | **0.24** |

Geomean `rstsr / best` = **0.783** over 18 comparable rows; RSTSR is fastest on 8/18. Worst row: 1.12x best. The f64 matrix is dominated by large wins on `any`, `var`, `argmax`, F rank-3 and the small case, balanced against the 3-12% roof-row deficit.

## f32

| case | rstsr new | torch | CuPy CUB | CuPy generic | rstsr / best |
|---|---:|---:|---:|---:|---:|
| `sum_full` | 0.250 | 0.213 | 0.225 | 16.238 | 1.17 |
| `sum_ax1_c2d` | 0.238 | 0.229 | 0.224 | 0.217 | 1.09 |
| `sum_ax0_c2d` | 0.228 | 0.209 | 0.232 | 0.232 | 1.09 |
| `sum_ax1_f2d` | 0.223 | 0.211 | 0.247 | 0.247 | 1.06 |
| `sum_ax0_f2d` | 0.236 | 0.201 | 0.214 | 0.291 | 1.17 |
| `sum_ax1_c3d` | 0.228 | 0.212 | 0.220 | 0.218 | 1.07 |
| `sum_ax1_f3d` | 0.224 | 0.869 | 1.048 | 1.039 | **0.26** |
| `sum_ax1_stride2` | 0.243 | 0.235 | 0.213 | 0.211 | 1.15 |
| `sum_ax0_c2d_short` | 0.239 | 0.230 | 0.547 | 0.541 | 1.04 |
| `sum_ax1_c2d_short` | 0.446 | 0.611 | 11.213 | 0.627 | **0.73** |
| `sum_ax1_small` | 0.0038 | 0.0035 | 0.0053 | 0.0051 | 1.07 |
| `mean_ax1_c2d` | 0.225 | 0.226 | 0.227 | 0.219 | 1.03 |
| `var_ax1_c2d` | 0.230 | 0.232 | 0.605 | 0.617 | **0.99** |
| `var_ax0_c2d` | 0.223 | 0.224 | 0.470 | 0.470 | **0.99** |
| `argmax_ax1_c2d` | 0.224 | 0.207 | 0.354 | 0.246 | 1.08 |
| `argmax_ax0_c2d` | 0.234 | 0.228 | 0.242 | 0.242 | 1.03 |
| `count_nonzero_ax1_c2d` | 0.220 | 1.222 | 0.201 | 0.218 | 1.10 |
| `any_ax1_c2d` | 0.0163 | 0.069 | 0.096 | 0.127 | **0.24** |

Geomean `rstsr / best` = **0.894** over 18 comparable rows; RSTSR is fastest on 5/18 (two of those are ~1% ties). Worst row: 1.17x best.

## Notes

- `sum_ax1_c3d`, `sum_ax1_f3d` and `sum_ax1_stride2` were refusals before this branch; their rstsr cells are new measurements, not an old baseline.
- `sum_ax1_c2d_short` f32 is the only row slower than the old rstsr binary (0.390 -> 0.446 ms); the f64 short row is at parity.
- `any` was measured after the main matrix with the same idle/base-clock protocol (three rounds, `results/korder/any_round*.csv`); its torch/CuPy baseline is from the earlier matrix, so its ratio carries the same few-percent cross-run caveat.
- `any` moves only 16 MB (bool), so it can stay L2-resident across repeats and its absolute time is not comparable to the 128 MB float rows; the ratios are what the table is for.
- The full `rstsr` f64 row is 0.484 vs CUB 0.448; the f32 full row is 0.250 vs CUB 0.225. The f64 roof rows are within 3-11% of the fastest library; the f32 roof rows are mostly 3-17% behind, with var/arg/short cases ahead.

# 2026-12-01 — CUDA reduction routes and where rstsr-cuda loses

Question: for `sum`/`mean`/`var`/`argmax`/`count_nonzero`/`any`/`all`,
how do CuPy and PyTorch implement the reduction, how does rstsr-cuda's
current plan differ, and what does that cost on this GPU?

Short answer: rstsr-cuda is at the DRAM roof on contiguous contractions
(parity with both), but it has three structural losses — **no cross-block
split of the contraction**, **lanes placed on the strided side when the
contracted axis is not unit-stride**, and **a shape-order walk requirement
on both the input keep-part and the output** (which refuses rank-3 middle
axes and any fully strided view). A fourth, positive: the one-pass `var` is 8x faster
than PyTorch's Welford for f64 (parity for f32). The fix is not a new
kernel language; it is the normalization the CPU-rayon path already does:
**enumerate the output in K order, describe each side as one unit run plus
a few outer offsets, and split the contraction when the output is short.**

## What is here

| path | contents |
|---|---|
| `notes/source-map.md` | file/line map of every route (rstsr-cuda, CuPy generic/CUB/CCCL, PyTorch, CPU rayon) |
| `notes/routes.md` | the algorithms side by side, the plan each case gets, and why each measured anomaly happens |
| `notes/efficiency.md` | protocol, full f64/f32 tables, per-case analysis, boost-clock sensitivity, fairness caveats |
| `notes/design.md` | the proposed design, expected gains, patch shape, risks, test plan |
| `bench/` | Rust harness against rstsr-cuda (release build) |
| `bench_py/` | PyTorch and CuPy harness with the identical case matrix |
| `scripts/` | `run_matrix_base.sh` (primary), `run_matrix.sh` (boost window), `analyze.py` |
| `results/` | `summary.md`/`summary.csv` (primary), `raw/`, `raw_boost/` + `boost/summary.md`, `env/` clock traces |

## Environment

- `rstsr` at `6e37343` ("rstsr-cuda (feat): add the CUDA device backend"),
  branch `main`, no local changes.
- CuPy checkout `8f7a35d16` (2026-10-19) for reading; **benchmark runs use
  the installed 14.1.1 wheel**, which has no `cuda_compute` accelerator and
  no 128-element CUB threshold. PyTorch checkout `ff4f371`; installed
  `2.13.0+cu132`.
- GPU: RTX 5070 Laptop, 8 GiB, sm_120, 36 SMs, 32 MiB L2, driver 595.99.02,
  CUDA 13.2.78. Max SM 3090 MHz / mem 12001 MHz, power cap 115 W.
- Python: `/home/a/miniconda3/envs/torch-gpu4pyscf/bin/python`.
- Rust: `cargo build --release` with `-C target-cpu=native
  -C llvm-args=-fp-contract=fast` (local `.cargo/config.toml`, gitignored).
  `bench/Cargo.toml` path-depends on `/scratch/rstsr_pack/rstsr`; edit the
  three `path = ...` entries if that checkout lives elsewhere.

## Measurement protocol (read this before the numbers)

The laptop has no clock lock (`nvidia-smi -lgc` is not permitted) and a
dynamic boost that depends on the workload. Two runs are recorded:

- **Primary (`run_matrix_base.sh`)**: every config starts from idle
  (`<= 45 C`, `<= 400 MHz`) and is short (~1 s). The trace is 95/100 samples
  at **1417 MHz** — the power-capped base clock. All four implementations
  are measured in this same state, so the ratios are comparable.
- **Boost (`run_matrix.sh`)**: a 20 s matmul burn, then the same matrix
  without cooling. The clock drifts 1.4–2.6 GHz, so this run is used only
  for the clock-sensitivity table, not for route ratios.

Timing: median of 2 rounds × 3 trials; each trial is the median of 3 inner
repeats of a 20 ms budget. Every library allocates its output per call; no
`.item()` is inserted. `var` uses `correction=0`/`ddof=0`. Effective GB/s is
ideal bytes / time (a two-pass var shows half its real bandwidth;
`actual_bytes` in `summary.csv` is the real traffic).

## Headline numbers (f64, base clock, ms)

| case | torch | cupy_cub | cupy_generic | rstsr | note |
|---|---:|---:|---:|---:|---|
| `sum_full` (16 Mi) | 0.468 | 0.448 | 17.03 | **10.33** | 22x slow; `n_out=1` → one block |
| `sum_ax1_c2d` | 0.456 | 0.434 | 0.436 | 0.454 | parity, contiguous reduce |
| `sum_ax0_c2d` | 0.474 | 0.432 | 0.431 | 0.597 | 1.26x; 16 lanes on stride 8192 |
| `sum_ax1_f2d` | 0.473 | 0.418 | 0.414 | 0.778 | 1.64x; 64 lanes on stride 2048 |
| `sum_ax0_f2d` | 0.458 | 0.660 | 0.641 | 0.432 | parity/best |
| `sum_ax1_c3d` | 0.453 | 0.424 | 0.420 | refused | keep part not a shape-order run |
| `sum_ax1_f3d` | 0.978 | 2.143 | 2.069 | refused | output not a shape-order run; libs >2x off roof |
| `sum_ax1_stride2` | 0.453 | 0.437 | 0.426 | refused | neither side unit-stride |
| `sum_ax0_c2d_short` | 0.461 | 0.997 | 0.978 | 0.460 | `lanes=1`, best |
| `sum_ax1_c2d_short` | 1.592 | **67.1** | 1.006 | 1.009 | CUB pathology (14.1.1) |
| `var_ax1_c2d` | 3.762 | 1.014 | 1.005 | **0.469** | one pass; 8.0x torch |
| `var_ax0_c2d` | 3.117 | 0.918 | 0.896 | **0.568** | 5.5x torch |
| `argmax_ax1_c2d` | 1.215 | 2.062 | 0.805 | **0.468** | 2.6x torch |
| `argmax_ax0_c2d` | 0.868 | 0.904 | 0.884 | **0.545** | 1.6x torch |
| `count_nonzero_ax1` | 1.416 | 0.483 | 0.419 | 0.432 | 3.3x torch |
| `any_ax1_c2d` | **0.068** | 0.096 | 0.127 | n/a | rstsr `any` not benched |
| `sum_ax1_small` (256²) | 0.006 | 0.019 | 0.010 | 0.007 | launch-bound |

Refusal workarounds (rstsr only): `sum_ax1_c3d_copy` 1.376 ms,
`sum_ax1_stride2_copy` 0.800 ms — 3.0x/1.8x worse than torch's direct call.

f32 headline: `sum_full` 4.37 / 0.213 (20x), `sum_ax1_c2d` 0.226/0.229
(parity), `sum_ax1_f2d` 0.545/0.211 (2.58x), `var_ax1` 0.226/0.232 (parity;
CuPy 0.605), `count_nonzero` 0.227/1.222 (5.4x faster). Full tables in
`notes/efficiency.md`.

## Conclusions

1. **Contiguous contractions are a solved problem** — 0.45 ms f64 / 0.23 ms
   f32, 294/297 GB/s, within noise of torch and CUB.
2. **The full reduction is the big regression**: 22x (f64) / 20x (f32).
   `n_out=1` pins `lanes=256`, `grid=1`; one SM runs a serial dependent
   chain. CuPy's generic kernel has the same bug (17 ms); CUB's cross-block
   split fixes it (0.45 ms). A cross-block combine is the fix, not a faster
   per-thread loop.
3. **Raising `lanes` for occupancy is counterproductive on a strided
   contraction.** C axis 0 pays 1.26x, F axis 1 pays 1.64x (f64) / 2.58x
   (f32). CuPy puts 32 outputs in the low thread bits instead, and reaches
   roof on the C case.
4. **The shape-order walk requirement causes all three refusals.** Rank-3
   middle (C and F) and stride-2 cannot be expressed; the copy workaround is
   3.0x/1.8x worse than a direct strided call. Torch and CuPy do run these,
   but neither is at roof on the F middle case (0.98 / 2.07 ms): torch walks
   the shape-order output index, CuPy disables `_sort_axis` for multi-axis
   outputs. K-order enumeration of both sides (the output buffer that
   `reduce_axes` already allocates is K-order dense) makes `c[j]` and the
   input base offset correct with one div/mod per output, and projects
   ~0.45 ms for all three — 2.2x faster than torch on F middle
   and 4.6x faster than CuPy, without a copy.
5. **`var` one-pass is a genuine win for f64** (8.0x torch, 2.2x CuPy) and a
   tie for f32 (torch's Welford is at roof). The numerical cancellation of
   `Σx²/n − mean²` is the caveat; a shifted one-pass or a two-pass fallback
   is the hardening, not a switch to Welford.
6. **`argmax`/`count_nonzero` are already competitive or better** (2.6x /
   3.3x faster than torch f64; parity with CuPy), so they should not drive
   the redesign. The short-axis case (1048576x16) is a route-selection
   lesson: CuPy CUB is 67 ms there, rstsr generic 1.0 ms.

## Reproduction

```bash
# Rust harness
cd bench
CARGO_TARGET_DIR=/scratch/rstsr_pack/rstsr/target cargo build --release
# the shell scripts expect the binary at
# /scratch/rstsr_pack/rstsr/target/release/reduce_routes

# primary (base clock, ~6 min including idle cooldowns)
./scripts/run_matrix_base.sh
python3 scripts/analyze.py          # -> results/summary.md, summary.csv

# boost window (indicative, ~2.5 min)
./scripts/run_matrix.sh
RED_RAW=$PWD/results/raw_boost RED_OUT=$PWD/results/boost python3 scripts/analyze.py
```

The Python harness can also be run per library/dtype:

```bash
python bench_py/bench_reduce.py --lib torch --dtype f64 --impl torch \
  --out results/raw/torch_f64.csv
CUPY_ACCELERATORS=cub python bench_py/bench_reduce.py --lib cupy --dtype f64 \
  --impl cupy_cub --out results/raw/cupy_cub_f64.csv
CUPY_ACCELERATORS='' python bench_py/bench_reduce.py --lib cupy --dtype f64 \
  --impl cupy_generic --out results/raw/cupy_generic_f64.csv
```

Knobs: `RED_BENCH_TIME`, `RED_BENCH_REPEAT`, `RED_BENCH_TRIALS` (Rust);
`RED_BENCH_*` and `--out` (Python). The CuPy accelerator is selected with
`CUPY_ACCELERATORS` (`cub` or empty).

## Not covered

- CCCL `cuda.compute` (not in the installed wheel; described from the main
  checkout, not measured).
- `prod`/`min`/`max`/`l2_norm`/`std`/`all` as separate rows (same geometry
  as the rows above; `std` adds a sqrt, `all` is the `int` fold).
- A patch to rstsr itself. This directory records the analysis and the
  projected design; the main repo receives a patch only with explicit
  permission.

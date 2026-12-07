# Phase 5 — the `eigh`/`eigvalsh` entries of rstsr-cuda, benchmarked

Phase 5 of [`../PLAN.md`](../PLAN.md) §8: the two eigensolver entries of
`rt::linalg` on `DeviceCuda`, against PyTorch and CuPy on the same GPU and
against the CPU OpenBLAS device of the same facade build (16 threads); the
generalized form against SciPy. The tables of the run of 2026-12-07 are in
[`results/run-2026-12-07/summary.md`](results/run-2026-12-07/summary.md); the
reading is in [`../README.md`](../README.md#numbers) and [`../PLAN.md`](../PLAN.md)
§12.

## What is measured

- Rust, criterion (`benches/eigh.rs`): every case on CUDA, then on the CPU
  OpenBLAS device, for `f32` and `f64` (and `c64` at the one order the plan
  asks).
  - `eigh` / `eigvalsh` at n ∈ {256, 1024, 4096} from a **view** — the entry
    allocates the result and, on CUDA, packs a row-major operand; this is the
    path PyTorch's and CuPy's allocating calls take. `eigvalsh` asks for the
    eigenvalues only (`jobz = 'N'`).
  - `c64` (complex Hermitian) at n = 1024, both entries.
  - 1000-matrix stacks of 16 × 16 and of 64 × 64, both entries; and a
    16-slice stack `_enqueue` case time only the loop's host work — the short
    stack keeps the launch queue from filling (criterion's `iter_custom`).
    The cuSOLVER eigensolver calls block the host (PROBES P5), so the
    `_enqueue` case is the per-matrix total cost.
  - the generalized pair `eigh((a, b))` / `eigvalsh((a, b))`, the default
    itype 1, at n = 1024.
- Python (`py/ref_gpu.py`): the same standard `eigh`/`eigvalsh` cases on
  PyTorch and CuPy (read-only, batched stacks included); the `c64` case at
  1024. PyTorch and CuPy have no generalized `eigh` (no `b` argument), so a
  third backend, `scipy` (CPU), provides the generalized reference.

## Protocol

- **Clocks.** The `-lgc` lock is deprecated on this driver (595.99.02); a 3 s
  spin (`sin` chains) brings the GPU out of idle and a 0.2 s guard runs
  before every case. `clocks.csv` has one sample per second and the summary
  quotes its range.
- **Sample counts are scaled to the call** (the one deviation from the
  phase-7 harness): `eigh` at n = 4096 costs 0.3–1.5 s on the GPU and ≈ 4 s
  on the CPU, where 100 samples would spend minutes per case. Criterion takes
  100 samples below 5 ms, 30 below 50 ms, 15 below 500 ms and 10 above
  (clamped warm-up 4 s, measurement 20 s); the Python timed loop takes the
  same counts (10 at least) after 3 warm-ups above 0.3 s, else 20. Medians
  and the median absolute deviation come from `estimates.json` (criterion)
  and from the timed samples (Python).
- **Rust.** The device is synchronized inside the timed part; inputs are
  restored outside it. Every Rust fixture is checked once before it is
  timed: `A V = V Λ` (relative residual, and `eigvalsh` against `eigh`'s
  eigenvalues), the first stack slot, and `A V = B V Λ` for the generalized
  pair; failure asserts.
- **Python.** 20 warm-up calls (3 above 0.3 s), the timed calls closed by a
  synchronize, the median. No correctness check (the references are trusted).
- `OPENBLAS_NUM_THREADS=16` is pinned for the CPU column.

## Files

| path | what it is |
|---|---|
| `Cargo.toml` | the crate: `rstsr` by path (`../../../rstsr`, branch `261203/cuda-linalg-w1`), criterion 0.8 |
| `src/lib.rs` | the Hermitian fixtures, the criterion runner, the marker and clock logs |
| `benches/eigh.rs` | the cases, one macro for both devices |
| `py/ref_gpu.py` | the PyTorch / CuPy / SciPy reference numbers (JSON) |
| `tools/run_all.sh` | the measurement chain (Rust, then Python, one GPU user at a time) |
| `tools/summarize.py` | the tables of one run |
| `results/run-2026-12-07/` | the run and its `summary.md` |

Run it with `tools/run_all.sh results/run-<date>` (needs `RSTSR_DEV=1`,
`LD_LIBRARY_PATH` to the OpenBLAS directory and the conda env's Python).

## Numbers

Medians of `results/run-2026-12-07`; the full tables are in
[`results/run-2026-12-07/summary.md`](results/run-2026-12-07/summary.md). GPU sm clock:
median 2752 MHz (range 180–2790; the idle start is in the log).

- **Single matrix, `eigh` on a view, at parity with PyTorch and CuPy** (the
  same cuSOLVER `syevd` kernels): f32 1.39 / 10.8 / 281 ms at n = 256 / 1024 /
  4096 (torch 1.4 / 10.3 / 283, ratio 0.96–1.01), f64 6.29 / 46.8 / 1490 ms
  (torch 6.24 / 45.8 / 1450), c64 at 1024 106 ms (torch 104).
- **Against the 16-thread CPU OpenBLAS device**: f32 ahead from n = 256
  (1.25×) and by 5–5.8× at 1024/4096; f64 behind at 256 (0.46×), ahead at
  1024 (1.44×) and 4096 (1.48×); c64 at 1024 ahead 1.44×. `eigvalsh` is
  cheaper on both sides (f64 4096: 853 ms CUDA, 905 ms CPU; the f32 4096 gap
  is 1.96×) — the f64 `eigvalsh` only leads at 4096.
- **Generalized `eigh((a, b))` at 1024, itype 1**: f32 12.2 ms (CPU 54.6,
  SciPy 75.1), f64 63.3 ms (CPU 128, SciPy 109) — a 2.0–4.5× win over the
  CPU over the same packing bridge.
- **1000-matrix stacks, the CPU shape's price** (wave-1 decision D50): per matrix, CUDA costs
  78 µs (f32) / 324 µs (f64) at 16 × 16 and 402 µs / 1.31 ms at 64 × 64 —
  ≈ the library's host-blocking call (the 16-stack `_enqueue` case agrees
  within 6–8 %, so the entry's own overhead is invisible). The CPU device is
  2.6–19× faster there, and the batched PyTorch/CuPy entries are 60–1800×
  faster (small n goes through `syevjBatched`): the batched entry is the
  wave-2 candidate, the entry loop stays as it is.

## Deviations of this run

- The chain was stopped after the Rust column and three references: the CuPy
  `--err ignore` column was skipped, and the CuPy column is partial (f32 full,
  f64 missing `eigvalsh` at 4096 and the stacks, c64 absent) because the
  reference processes were cut short; `—` in the tables marks that. The
  SciPy pass ran separately (generalized cases only). The Rust column is
  complete (68 cases).
- The sample counts are the adapted ones of the protocol above (100/30/15/10
  by call price), not the fixed 100 of the phase-7 harness.

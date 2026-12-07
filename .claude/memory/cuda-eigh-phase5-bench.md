---
name: cuda-eigh-phase5-bench
description: phase-5 eigh/eigvalsh numbers (2026-12-07, RTX 5070 Laptop) and the bench harness facts — parity with torch/cupy, ahead of the 16-thread CPU from n = 1024, stacks host-bound at the cuSOLVER call, batched references 60–1800× faster at small n, partial CuPy run
metadata:
  type: project
---

rstsr `261203/cuda-linalg-w1` @ `9be5c755` (phase 4); medians. Harness:
`rstsr-improve-trajectory/2026-12-06-cuda-eigh/bench/` (criterion 0.8, adapted
from the phase-7 harness); results in `bench/results/run-2026-12-07/summary.md`,
reading in the task README.

- **Single matrix, view input** (entry allocates result; CUDA packs a
  row-major operand). f32 `eigh` 1.39 / 10.8 / 281 ms at n = 256/1024/4096
  (CPU OpenBLAS 16t 1.75 / 62 / 1410); f64 6.29 / 46.8 / 1490 (CPU 2.89 /
  67.2 / 2190); f64 `eigvalsh` 5.6 / 31.9 / 853 (CPU 1.63 / 28.9 / 905);
  c64 `eigh` at 1024 106 ms (CPU 152). **PyTorch/CuPy are the same cuSOLVER
  kernels, ratio 0.96–1.01×** — the Rust entry adds nothing measurable.
  GPU ahead of the 16-thread CPU from n = 1024 for `eigh` (f32 5–5.8×, f64
  1.44–1.48×, c64 1.44×), behind at 256 (f64 0.46×) — the fixed
  host-blocking cost; f64 `eigvalsh` only leads at 4096 (1.06×).
- **Generalized `eigh((a, b))` at 1024**: f32 12.2 ms (CPU 54.6, SciPy 75.1),
  f64 63.3 ms (CPU 128, SciPy 109) — 2.0–4.5× CPU win over the same pack
  bridge.
- **Stacks = the library's host-blocking call** (P5's ≈0.3 ms/matrix f64-16
  confirmed): 78 µs f32 / 324 µs f64 per 16×16 matrix, 402 µs / 1.31 ms per
  64×64; the 1000-stack per-matrix sits within 6–8 % of a 16-stack
  `_enqueue` control, i.e. the entry's own overhead is invisible. CPU is
  2.6–19× faster; batched torch/cupy (`syevjBatched` at small n) 60–1800×
  faster — batched entry is the wave-2 candidate (D50 loop unchanged).
- Harness facts: sample counts 100/30/15/10 by call price (1.5 s call would
  spend 2.5 min per case at 100); criterion `iter_custom` sum-of-call+sync;
  CPU column needs `RSTSR_DEV=1` + OpenBLAS `LD_LIBRARY_PATH`; `OPENBLAS_NUM_THREADS=16`
  pinned. PyTorch/CuPy have **no generalized eigh** (no b argument); SciPy is
  the only reference for it. The chain was killed after the Rust column +
  torch + partial cupy (owner's "time is long"), so CuPy lacks f64
  `eigvalsh` 4096, the f64 stacks and c64; the `--err ignore` column was
  skipped.
- Pitfall: `pkill -f "<pattern>"` matches the invoking `bash -c` command line
  itself (the pattern appears in its argv) — it kills your own shell; use a
  pgrep-read PID filter instead.

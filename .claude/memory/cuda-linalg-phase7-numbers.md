---
name: cuda-linalg-phase7-numbers
description: phase-7 numbers of the rstsr CUDA linalg entries (2026-12-05, RTX 5070 Laptop) — matmul/trsm at parity with PyTorch, potrf 1.3–1.7× behind (slow triangle), the entry loop costs 16–22 µs of host per matrix and batched PyTorch is 76–350× quicker, f64 loses to a 16-core CPU
metadata:
  type: project
---

rstsr `261203/cuda-linalg-w1` @ `5959ea7`; medians; full tables in
`rstsr-improve-trajectory/2026-12-03-cuda-linalg/bench/results/run-2026-12-05/summary.md`.

- **Parity**: matmul n = 4096 10.6 ms f32 / 408 ms f64 (PyTorch 9.59 / 391);
  solve_triangular n = 4096 8.55 ms f32 (PyTorch 9.95), 223 ms f64 (228).
  The entry's own cost is invisible (< 0.5 % between in place, view, and
  off-order view at n = 4096).
- **potrf**: 7.38 ms f32 / 91.5 ms f64 at n = 4096 against PyTorch 4.48 /
  70.4 — cuSOLVER's upper triangle is the slow one (see
  `cusolver-potrf-upper-triangle-slower`); CuPy sits with us (7.4 / 88.4).
- **Stack loop**: the entry costs the host 16 µs per 16 × 16 and 22 µs per
  64 × 64 matrix (f32 = f64); host-bound at 16 × 16, device-bound at 64 × 64
  f64 (55 µs beyond the host). PyTorch batched: 0.05–1 µs per matrix.
- **CPU vs GPU on this laptop** (Ryzen 9 9955HX, OpenBLAS 16 threads): f32
  CUDA wins from n ≈ 1000 (cholesky 1.2× at 1024, 3.1× at 4096; trsm 4–17×);
  f64 the CPU wins potrf (3×) and matmul (3.4×), CUDA wins only trsm with 32
  columns (6.7×) — GeForce FP64 is 1/64 of FP32.
- Wave-2 candidates that follow: batched `potrf` (largest factor), the
  quick-triangle route (1.3–1.7×), a leaner per-slice host path (tried the
  same evening: `cuda-linalg-lean-host-path`).

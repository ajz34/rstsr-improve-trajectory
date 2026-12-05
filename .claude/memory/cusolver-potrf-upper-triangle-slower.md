---
name: cusolver-potrf-upper-triangle-slower
description: cuSOLVER potrf (12.2.0, sm_120) factors the LOWER triangle 1.26x (f64) / 1.70x (f32) faster than the UPPER one at n = 4096 — a row-major device's default cholesky (row-major lower = column-major upper) takes the slow path
metadata:
  type: reference
---

Measured 2026-12-05 with PyTorch's `linalg.cholesky(A, upper=...)` on an RTX
5070 Laptop, CUDA 13.2, cuSOLVER 12.2.0 (PyTorch's pip copy and the toolkit's
are the same version): n = 4096, lower 4.46 ms f32 / 74.1 ms f64, upper 7.57
ms / 93.1 ms. The matrix values do not matter; the two triangles also need
different workspace sizes.

Consequences:
- rstsr's row-major `DeviceCuda` factors the row-major lower triangle, which
  is the column-major *upper* one → 7.4 ms / 91.5 ms in place, equal to CuPy
  (which also computes the upper factor and transposes); PyTorch's default
  takes the quick triangle. The column-major device's default (upper) is the
  slow path too.
- A quick win for a *symmetric* input: factor the quick triangle and
  transpose the factor (≈ 1 ms at n = 4096 f64). Not for `cho_factor` of a
  matrix whose other triangle is junk — the contract reads one triangle.
- Any `potrf` timing must name the triangle.

Record: `rstsr-improve-trajectory/2026-12-03-cuda-linalg/` PROBES P11,
`bench/py/p11_triangle.py`.

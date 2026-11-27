---
name: numpy-empty-norm-orders
description: "NumPy 2.5.x linalg.norm on an empty input is shape-dependent on the min-based orders: matrix (0,N): -1 -> 0, -2/-inf raise; (M,0): -inf -> 0, -1/-2 raise; other matrix orders -> 0. Empty vector: -inf raises, -1/-3 -> inf, the rest -> 0. rstsr (faer + BLAS) returns 0 under every order by design."
metadata:
  type: reference
---

Verified with NumPy 2.5.4, `np.linalg.norm(np.zeros(shape), ord=o)`:

| input | returns 0 | raises `ValueError` | returns `inf` |
|--|--|--|--|
| matrix `(0, N)` | None / fro / nuc / 1 / 2 / inf / **-1** | -2, -inf | — |
| matrix `(M, 0)` | None / fro / nuc / 1 / 2 / inf / **-inf** | **-1**, -2 | — |
| vector `(0,)` | None / 2 / 1 / 0 / 3 / 0.5 / inf | -inf | -1, -3 |

Cause: `add.reduce(abs(x), axis=..)` leaves the reduced axis empty on one
side only, and `min` of an empty array has no identity. A stacked empty input
with an SVD order raises "Improper number of dimensions to norm"
(`np.zeros((2, 3, 0))`, `ord=2`).

rstsr's `matrix_norm` / `vector_norm` (faer and BLAS devices) return `0`
under every order — a documented divergence in the module docs of
`faer_impl/norm.rs` and `blas_impl/norm.rs`. The faer doc had the matrix `-1`
and `-inf` cases swapped until 2026-11-27; quote the table above, not memory.

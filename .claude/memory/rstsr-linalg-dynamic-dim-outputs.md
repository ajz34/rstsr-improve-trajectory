---
name: rstsr-linalg-dynamic-dim-outputs
description: "rstsr linalg entries whose output rank differs from the input rank (det, matrix_rank, matrix_norm, vector_norm) return `Tensor<_, IxD>` on both the faer and the BLAS devices; rank-preserving ones (inv, matrix_power read-only rows, pinv) keep the input dim, svdvals gives `D::SmallerOne`. Tests must annotate `IxD` and compare shapes with `shape().as_slice()`."
metadata:
  type: reference
---

`type Out` by entry (faer == BLAS): `det`, `matrix_rank`, `matrix_norm`,
`vector_norm` -> `IxD`, because the output rank is `D - 2`, `D - 2 +
2 * keepdims`, ... and not expressible statically; `inv`, `pinv`,
`matrix_power` (read-only rows) -> `D`; `svdvals` -> `D::SmallerOne`
(2-D -> `Ix1`).

Test consequence (cost one compile round on 2026-11-27):
`let r: Tensor<usize, DeviceBLAS, Ix2> = matrix_rank(&a)` is E0308.
Annotate `IxD`, index with `r[[0]]` / `to_scalar()`, and compare shapes with
`r.shape().as_slice()` (`shape()` is a `&Vec<usize>` for `IxD`).

---
name: cusolver-potrf-workspace-by-triangle
description: cuSOLVER potrf workspace size depends on uplo (lower ≠ upper at the same n) — a cache keyed without the triangle hands the wrong size to the second triangle and the call returns CUSOLVER_STATUS_INTERNAL_ERROR
metadata:
  type: reference
---

`cusolverDn<t>potrf_bufferSize(handle, uplo, n, A, lda, &lwork)` takes `uplo`
for a reason: the lower and the upper blocked paths of `cusolverDn<t>potrf`
need different workspaces (CUDA 13.2, RTX 5070, 2026-12-05).

Observed in rstsr-cuda: the 3b workspace cache was keyed
`(routine, dtype, n, math mode)`; `cholesky(a)` (row-major device →
`uplo_call = Upper`) cached one size, then `cholesky((a, Upper))`
(`uplo_call = Lower`) reused it and failed with
`CUSOLVER_STATUS_INTERNAL_ERROR` — at n = 1024 only in appearance (the
small matrices of the unit tests needed less than the wrong size gave).

Rule: anything cached from a cuSOLVER/cuBLAS size query must key on every
argument of that query. Fix: `WorkspaceKey.lower`; regression assertion in
`rstsr-cuda/tests/entry_develop/test_cusolver_wrap.rs`.
Related trap: the `'b'` manifest matrix is PD only as the 1024 × 1024
reshape — its first n² entries as an n × n matrix (n < 1024) are indefinite,
so a size sweep on it reports `info > 0` everywhere below 1024.

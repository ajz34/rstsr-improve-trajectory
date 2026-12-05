---
name: cuda-tril-triu-k-saturating
description: tril/triu `k` may be isize::MIN/MAX — the CPU saturates `i + k`; a CUDA kernel summing in `long long` wraps, so clamp `k` to `[-n, n]` on the host (n = max(nrow, ncol))
metadata:
  type: project
---

`rt::tril((&a, k))` / `rt::triu((&a, k))` take an `isize` `k` ("from a
Python `int`"); `rstsr-native-impl`'s `tril_ix2_cpu_serial` uses
`(i as isize).saturating_add(k)`. The rstsr-cuda kernels take `k` as
`long long`; with `k` at the bounds `l + kk` wrapped and
`-(k as i64)` (the column-line form) overflowed (2026-12-05, found by the
core file `creation/test_tril_triu::test_extreme_k`).

Fix: `k.clamp(-(nrow.max(ncol) as isize), nrow.max(ncol) as isize)` on the
host — outside that range every element is kept or zeroed alike, for the
row-line, column-line and generic forms (the two operand roles swap `nrow`
and `ncol`, hence the max). `test_tril_triu` is now in `entry_row_cuda`
(249 tests); `entry_develop::test_tri::tri_extreme_k_matches_cpu` covers
both device orders, both layouts and the generic floor.

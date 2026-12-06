---
name: cuda-inplace-transpose-kernel
description: The in-place a <- a^H kernel on rstsr-cuda (kernels/transpose.rs, 2026-12-06) - the tiled 32x32 pair-swap through shared memory sits on the clone roof, flat forms lose 2.5x, the existing transpose kernels cannot serve the aliased case; plus the kernel-bench pitfalls (the quarter-workload triangle enumeration bug, the interleaved timing protocol, the 48 KiB static shared limit, planned_function vs make_key on the call path)
metadata:
  type: project
---

`kernels/transpose.rs` (`transpose_conj_in_place`, `pub(crate)`) is two
entries: flat one-thread-per-element below `n = 64` (launch-bound: 1.6 vs
2.3 µs at 64) and `rstsr_linalg_conj_transpose_inplace_tiled` from there —
one 32×32 block per tile pair `(i, j), i ≤ j`, both tiles read coalesced
into `__shared__ T[32][33]` (the +1 pad is conflict-free) and written back
transposed; a diagonal block does its own tile. Plain `tiles × tiles`
grid (the lower half returns at once; a triangular grid saved nothing).
Numbers (RTX 5070 Laptop, 4096² f64): tiled 834 µs, clone 829 (roof), flat
n² 2093, flat triangle with the best grid cap 1555; c64 1654 / 1677.
Through the builder the fix-up is ≤ 8 % of an `eigh` call at 4096².

- **The existing kernels cannot do it**: `transpose2d_plan` +
  `rstsr_copy_transpose` are an out-of-place copy of a *pure* swapped view
  (padded `ld` refused by the plan), and `copy_launch` raises
  `copy source and destination alias with different layouts`. Composing a
  transposed gather + copy-back costs two full moves plus an allocation.
- **Why flat loses**: a warp reads one row coalesced but writes 32
  different rows (one line per lane, reused a row away). A grid-stride cap
  recovers some (footprint-dependent: 1 element/thread ≤ 16 MiB, ~32
  ≥ 128 MiB) but never the roof; the tiled form needs no such knob.
- **Triangle enumeration trap**: `(i, j) = (k / n, k % n)` for
  `k < n(n+1)/2` with `j ≤ i` visits only rows `i < n/2` (a quarter of
  the work) — it "won" every cell until the in-crate test caught the
  untouched diagonal. The correct closed form is
  `i = ⌊(√(8k+1) − 1)/2⌋` (+ rounding guard).
- **Bench protocol**: time every candidate once per round in ≥ 4
  interleaved rounds, min of 3 loops; a cold-to-hot one-by-one ordering
  produced a fake "cap" trend and 4× swings. Log `nvidia-smi` clocks
  alongside (this GPU stays pegged at 2700/12001 MHz, 54–58 °C).
- **Static shared limit**: two 64×65 c64 tiles = 133 KiB → `INVALID_PTX`
  at JIT (limit 48 KiB static); a 64² register-tiled variant tied the 32²
  tile anyway.
- **Call path**: use `kernels::elementwise::planned_function` (interned per
  dtype discriminator); `make_key` embeds the whole source in the key and
  re-hashes it on every `kernel_function` lookup.
- Tests: in-module `#[cfg(test)]` (the launcher is `pub(crate)`), sizes
  crossing the entry boundary (63/64/65), tile margins (257), a padded
  `ld > n` slot per entry, 2048 for the tiled regime; assert in logical
  (row-major) order via `to_contig(RowMajor)` + `to_cpu_vec`.

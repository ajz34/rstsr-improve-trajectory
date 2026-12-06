---
name: cuda-inplace-transpose-kernel
description: The 2-D relayout kernel on rstsr-cuda (kernels/transpose.rs, 2026-12-06) - rstsr_relayout2d, the tiled 32x32 shared-memory out-of-place relayout serving the row-major LAPACK bridge; its measured numbers (clone roof both ways, no gain from a warp fast-axis swap); plus the kernel-bench pitfalls (the quarter-workload triangle enumeration bug, the interleaved timing protocol, the 48 KiB static shared limit, planned_function vs make_key on the call path, the symmetric-round-trip test trap)
metadata:
  type: project
---

`kernels/transpose.rs` (`relayout2d`, `pub(crate)`) is **one** kernel,
`rstsr_relayout2d`: `out(r, c) ← in(r, c)` through each side's own
`(row, col)` strides from its own base offset — a *relayout* (same matrix,
new storage), the device twin of the CPU `orderchange_out_{r2c,c2r}_ix2`
steps of the `lapack/` row-major bridge. Consumed by `linalg/layout.rs`
(`pack_r2c` / `unpack_c2r`) for `syevd`/`sygvd`. One 32×32 block per tile:
read coalesced into `__shared__ T[32][33]` (the +1 pad is conflict-free),
write each element at its own `(r, c)` from the mirrored thread's tile
entry (`tile[tx][ty]`). Row cap `65535 · 32` (grid y), refused as
`InvalidLayout` above. **The earlier in-place `a ← aᴴ` kernel
(`transpose_conj_in_place`) is gone** — superseded when the owner
rejected the `uplo.flip()` route (D5 revised).

- Numbers (RTX 5070 Laptop, 4096² f64, 20 reps): pack (row-major →
  column-major) 801 µs, unpack 796 µs = 670–680 GB/s, the clone roof
  (829 µs). A `swap` flag putting `threadIdx.x` on each side's fast axis in
  turn measured **no gain** (796 vs 792) — the tile already makes both
  passes sector-sequential — and was removed, not shipped as a knob.
- **The symmetric round-trip trap**: a *transposing* kernel
  (`out(c,r) ← in(r,c)`) passes "pack then unpack = identity" on every
  shape and is still wrong for the bridge (it returns `Vᵀ`; the bridge
  never transposes the logical matrix). `a → aᵀ → a` is the identity for
  the *same* transform twice. A relayout test needs a **non-symmetric**
  fixture (`M(i,j) = i + 10j`) and must assert the stored matrix in each
  direction; the in-crate test does (9 shapes incl. 2×3, 3×5, 5×3, tile
  margins, a padded `ld`, c64 plain copy).
- **Offsets**: `arg_ptr(input, in_offset)` takes the element offset; the
  destination pointer is `device_ptr_mut().add(out_offset)` (it is
  written, so no read guard). Stack slices reach the bridge with nonzero
  layout offsets — a 2-D-only test will not catch a dropped offset.
- **The existing kernels could not serve this**: `transpose2d_plan` +
  `rstsr_copy_transpose` copy a *pure* swapped view (padded `ld` refused
  by the plan) and `copy_launch` raises on aliasing.
- **Why flat forms lose** (from the superseded kernel's bench): a warp
  reads one row coalesced but writes 32 different rows (one line per
  lane); a grid-stride cap recovers some but never the roof; the tiled
  form needs no knob.
- **Triangle enumeration trap** (the superseded kernel): `(i, j) =
  (k / n, k % n)` for `k < n(n+1)/2` with `j ≤ i` visits only rows
  `i < n/2` (a quarter of the work) — it "won" every cell until the
  in-crate test caught the untouched diagonal. Correct closed form:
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
- Tests: in-module `#[cfg(test)]` (the launcher is `pub(crate)`); read a
  raw `CudaBuffer` back with `transfer::d2h_full`, upload with
  `transfer::h2d_full(&device, vec)`; `rt::zeros(...)` returns a
  `Tensor` directly (no unwrap) and its `.f()`/`.c()` creation keeps the
  created order's leading dimension — allocate bridge scratches with
  `CudaBuffer::new_f(stream, n*n)` instead.

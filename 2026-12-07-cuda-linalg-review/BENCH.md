# The retrofit's cost — a quick time and memory check

P15/R02 asked whether the tier retrofit costs efficiency or memory: the tiers
moved from the builders into `rstsr-cuda/src/driver_impl/`, and the builders'
driver line became one seam call (`DeviceCuda::driver_*`). Measured
2026-12-07 on the working tree of `261203/cuda-linalg-w1` against its HEAD
`9be5c755` (the same branch before the retrofit). Answer: no measurable
change, and no new allocation on any entry path.

## Protocol

- **A/B on one binary source.** The two trees are switched by
  `git stash push -u` in `rstsr` and each arm is rebuilt; both switches
  recompiled `rstsr-cuda` (checked with `cargo build -v`), so neither arm
  reused the other's library. Rebuild cost ≈ 3 s per arm, run ≈ 1 s.
- **Runner:** `../2026-12-03-cuda-linalg/bench/src/bin/quick.rs` (the wave-1
  bench crate, not the criterion harness), `cargo run --release --bin quick`:
  5 warm-ups per case, then the fixed reps, an `Instant` around each call
  with the device synchronized inside the timed part, median reported.
- **Cases:** f64 at n = 256 (except the 1024 cholesky), deliberately below
  the wave-1 criterion orders — they are here to see a shift, not to publish
  medians. Reps: 200 for the cholesky/solve cases, 40 at n = 1024, 20–30 for
  the eigensolvers. The generalized case uses two SPD matrices (itype 1).
- **Controls:** the GPU clock is warmed 1.5 s before the cases (592–652 MHz
  before → 2767–2782 MHz after, `nvidia-smi` sampled at both ends of each
  run); two pre and three post runs, in the order pre, post, pre, post, post.
- Repro:

  ```bash
  cd /scratch/rstsr_pack/rstsr-improve-trajectory/2026-12-03-cuda-linalg/bench
  export LD_LIBRARY_PATH=/scratch/Software/OpenBLAS-0.3.28/lib RSTSR_DEV=1
  cargo run --release --bin quick          # the arm the rstsr tree currently is
  ```

## Time

Medians of the per-run medians; parentheses are the min–max over the runs of
that arm.

| case | pre (HEAD `9be5c755`) | post (retrofit) | post/pre |
| --- | --- | --- | --- |
| `cho_factor/in_place/n256` | 343.4 µs (343.4–343.5) | 343.9 µs (343.9–344.0) | 1.001 |
| `cholesky/in_place/n256` | 347.0 µs (347.0–347.0) | 347.9 µs (347.1–347.9) | 1.003 |
| `cholesky/read_only/n256` | 350.2 µs (350.2–350.2) | 351.2 µs (351.1–351.2) | 1.003 |
| `cholesky/off_order/n256` | 351.2 µs (351.2–351.2) | 351.2 µs (350.2–352.2) | 1.000 |
| `cholesky/in_place/n1024` | 2952.7 µs (2950.6–2954.8) | 2949.9 µs (2949.9–2956.8) | 0.999 |
| `solve_triangular/in_place/n256/rhs32` | 216.8 µs (216.7–216.8) | 216.8 µs (216.6–216.8) | 1.000 |
| `solve_triangular/read_only/n256/rhs32` | 220.6 µs (220.5–220.6) | 220.5 µs (220.4–220.5) | 1.000 |
| `eigh/read_only/n256` | 6364.1 µs (6349.8–6378.3) | 6380.5 µs (6271.0–6402.1) | 1.003 |
| `eigvalsh/read_only/n256` | 5632.5 µs (5578.7–5686.4) | 5680.6 µs (5581.9–5690.4) | 1.009 |
| `eigh/generalized/n256` | 7731.1 µs (7727.1–7735.1) | 7688.8 µs (7643.0–7709.7) | 0.995 |

Every ratio is within 0.995–1.009 and the arms' ranges overlap. The
`eigh`/`eigvalsh` spread **within one arm** is 2.0 % (6271–6402 µs), twice
the largest pre/post difference, so the honest reading is "no measurable
change", not "0.3 % faster/slower". That is what the code says too: the
retrofit moves the same statements to a different file and replaces the
library call with a monomorphized trait call over a `&DeviceCuda`.

## Memory

- **Same allocations on the builder path.** `potrf` allocates one workspace
  `CudaBuffer::<T>` of the queried `lwork` plus one `InfoSlot`, in
  `driver_potrf` (the same two statements HEAD's builder held); the
  eigensolvers allocate the same workspace and slot plus the result the
  entry owns; the pack bridge allocates its tight column-major scratch only
  on the row-major branch. Nothing was added.
- **The one new code path is off every entry.** `potrf`'s new `_work` tier
  carries a row-major arm with the `-4` leading-dimension check and the pack
  bridge, but the builder always passes `ColMajor`
  (`rstsr-cuda/src/linalg/lapack_solve/potrf.rs:93`), so no entry reaches
  it — HEAD's builder had no such arm either.
- **The seam is free.** `DeviceCuda::driver_*` is a trait method for one
  implementor, resolved at monomorphization; no handle lookup, allocation or
  dispatch is added relative to the inlined call.
- **The `alloc_trace` witnesses are unchanged.** `--features alloc_trace
  --lib` gives 180 tests (178 before; the two new `potrf_work` tests) and
  `--features alloc_trace --test entry_develop test_linalg` gives 31, with
  the same live-buffer assertions as before the move ("cholesky, immutable
  `a`: one buffer", "mutable `a`: in place", the `cho_solve` and
  `solve_triangular` cells) — `tests/entry_develop/test_linalg_entries.rs`.

## Conclusion

The retrofit costs neither time nor memory on the entry paths; the only new
code is off the builders' path, and the tier move is invisible in the
numbers. P15/R02's fix is free at the level the review asked about.

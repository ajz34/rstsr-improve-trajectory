<!-- tools/lean_summary.py results/run-2026-12-05-lean -->

## The floor: the bare `cusolverDn<t>potrf` call (`probes/src/bin/p13_potrf_floor.rs`)

| dtype | n | host enqueue, µs/call (median) | host min | device, µs/call (events) | loop of 1000, µs/matrix | check |
|---|---|---|---|---|---|---|
| f32 | 16 | 5.0 | 4.8 | 6.3 | 6.0 | blocker 13.0 ms vs enqueue of 200 1.0 ms |
| f32 | 64 | 9.9 | 9.3 | 24.9 | 23.7 | blocker 10.9 ms vs enqueue of 200 2.0 ms |
| f64 | 16 | 4.9 | 4.7 | 12.6 | 12.2 | blocker 14.3 ms vs enqueue of 200 1.0 ms |
| f64 | 64 | 9.8 | 9.2 | 66.8 | 65.9 | blocker 18.1 ms vs enqueue of 200 2.0 ms |


Host enqueue: 16 calls behind a sync, the launch queue never fills (median of 200). Device: 200 calls enqueued behind a 4096 × 4096 `potrf` (the blocker), CUDA events around them, median of 10. The loop is 1000 bare calls closed by a sync (median of 30).


## Where the entry's host time went (`probes/src/bin/p13b_host_pieces.rs`)

| piece | µs per call (median, stream busy) |
|---|---|
| memory pools supported (cuMemAllocAsync available) | 1 |
| empty closure (timer floor) | 0.00 |
| cuMemAllocAsync(192 B) alone | 0.39 |
| cuMemFreeAsync(192 B) alone (pre-allocated outside the timed part) | 0.31 |
| cuMemAllocAsync(192 B) + cuMemFreeAsync, same position in the stream | 2.76 |
| 2 x (cuEventCreate + cuEventDestroy) — cudarc's per-allocation tracking events | 0.12 |
| allocation as cudarc makes it: alloc + 2 events + free + 2 destroys | 2.92 |
| cuMemsetD8Async(4 B) — the info zero-fill | 1.04 |
| cuMemcpyHtoDAsync(8 B) — one offsets upload | 1.25 |
| cuEventRecord — cudarc's read/write guards | 0.09 |
| cuLaunchKernel (empty kernel, 1 thread) | 1.39 |

| the entry's per-slice model (f64, n = 16) | µs per slice (median, stream busy) |
|---|---|
| A. bare potrf | 4.77 |
| B. A + workspace alloc + free | 7.63 |
| C. B + info alloc + memset + free | 9.37 |
| D. C + the poison launch (8 B scratch: alloc + H2D + free, and one kernel) | 12.64 |
| E. D + the tril launch (8 B scratch: alloc + H2D + free, and one kernel) | 15.68 |
| F. E with the four buffers allocated once before the loop (the hoisted form) | 5.10 |


Every piece is enqueued behind the blocker (the stream is busy, as inside the entry loop): 16 calls per sample, median of 300. On an idle stream the same `cuMemAllocAsync` + `cuMemFreeAsync` pair costs 7.3 µs.


## The entry loops over stacks: before and after

Medians ± the criterion mean absolute deviation, per matrix. "enqueue" is the entry's enqueue time on a stack of 16 (the host cost per matrix; the launch queue never fills); the other rows are a stack of 1000 closed by the sync (what a caller pays per matrix). `solve_triangular` is the control: its loop was not changed.

| dtype | case | µs per matrix, before | after | before / after |
|---|---|---|---|---|
| f32 | cho_factor, stack 1000 × 16 × 16, in place | 17.18 ± 0.01 | 6.23 ± 0.13 | 2.76× |
| f32 | cho_factor, stack 1000 × 64 × 64, in place | 33.22 ± 0.04 | 25.59 ± 0.20 | 1.30× |
| f32 | cho_factor, stack 16 × 16 × 16, enqueue only | 16.61 ± 0.03 | 5.72 ± 0.01 | 2.91× |
| f32 | cho_factor, stack 16 × 64 × 64, enqueue only | 21.79 ± 0.03 | 10.58 ± 0.01 | 2.06× |
| f32 | cholesky, stack 1000 × 16 × 16, in place | 24.68 ± 0.02 | 6.26 ± 0.11 | 3.94× |
| f32 | cholesky, stack 1000 × 64 × 64, in place | 35.30 ± 0.04 | 25.38 ± 0.23 | 1.39× |
| f32 | cholesky, stack 16 × 16 × 16, enqueue only | 24.12 ± 0.05 | 6.19 ± 0.01 | 3.90× |
| f32 | cholesky, stack 16 × 64 × 64, enqueue only | 28.41 ± 0.06 | 11.00 ± 0.03 | 2.58× |
| f32 | solve_triangular, stack 1000 × 16 × 16, 8 columns, in place | 5.17 ± 0.11 | 5.11 ± 0.16 | 1.01× |
| f32 | solve_triangular, stack 1000 × 64 × 64, 8 columns, in place | 18.82 ± 0.03 | 18.68 ± 0.04 | 1.01× |
| f32 | solve_triangular, stack 16 × 16 × 16, 8 columns, enqueue only | 3.09 ± 0.00 | 3.02 ± 0.00 | 1.02× |
| f32 | solve_triangular, stack 16 × 64 × 64, 8 columns, enqueue only | 3.02 ± 0.00 | 2.98 ± 0.00 | 1.01× |
| f64 | cho_factor, stack 1000 × 16 × 16, in place | 17.69 ± 0.03 | 12.70 ± 0.04 | 1.39× |
| f64 | cho_factor, stack 1000 × 64 × 64, in place | 76.99 ± 0.06 | 69.19 ± 0.04 | 1.11× |
| f64 | cho_factor, stack 16 × 16 × 16, enqueue only | 16.42 ± 0.02 | 5.58 ± 0.01 | 2.94× |
| f64 | cho_factor, stack 16 × 64 × 64, enqueue only | 21.44 ± 0.03 | 10.38 ± 0.02 | 2.06× |
| f64 | cholesky, stack 1000 × 16 × 16, in place | 24.75 ± 0.02 | 12.73 ± 0.04 | 1.94× |
| f64 | cholesky, stack 1000 × 64 × 64, in place | 79.92 ± 0.04 | 69.12 ± 0.03 | 1.16× |
| f64 | cholesky, stack 16 × 16 × 16, enqueue only | 24.01 ± 0.04 | 6.07 ± 0.01 | 3.96× |
| f64 | cholesky, stack 16 × 64 × 64, enqueue only | 28.09 ± 0.04 | 10.86 ± 0.02 | 2.59× |
| f64 | solve_triangular, stack 1000 × 16 × 16, 8 columns, in place | 17.01 ± 0.01 | 16.82 ± 0.02 | 1.01× |
| f64 | solve_triangular, stack 1000 × 64 × 64, 8 columns, in place | 68.32 ± 0.03 | 67.37 ± 0.03 | 1.01× |
| f64 | solve_triangular, stack 16 × 16 × 16, 8 columns, enqueue only | 3.06 ± 0.01 | 2.97 ± 0.00 | 1.03× |
| f64 | solve_triangular, stack 16 × 64 × 64, 8 columns, enqueue only | 3.00 ± 0.00 | 2.95 ± 0.01 | 1.01× |

## Single matrices: before and after (the whole CUDA case set)

Medians; the same binaries as above, the phase-7 protocol.

| case | before | after | before / after |
|---|---|---|---|
| f32 | matmul, n = 4096 | 10.6 ms | 10.6 ms | 1.005× |
| f64 | matmul, n = 4096 | 407.6 ms | 407.6 ms | 1.000× |
| f32 | cho_factor, n = 256, in place | 119 µs | 118 µs | 1.008× |
| f64 | cho_factor, n = 256, in place | 345 µs | 345 µs | 1.000× |
| f32 | cho_factor, n = 1024, in place | 665 µs | 662 µs | 1.004× |
| f64 | cho_factor, n = 1024, in place | 2.97 ms | 2.94 ms | 1.009× |
| f32 | cho_factor, n = 4096, in place | 7.39 ms | 7.40 ms | 0.999× |
| f64 | cho_factor, n = 4096, in place | 92.1 ms | 88.7 ms | 1.039× |
| f32 | cholesky, n = 256, in place | 125 µs | 121 µs | 1.036× |
| f64 | cholesky, n = 256, in place | 348 µs | 348 µs | 1.001× |
| f32 | cholesky, n = 1024, in place | 670 µs | 667 µs | 1.004× |
| f64 | cholesky, n = 1024, in place | 3.11 ms | 2.95 ms | 1.057× |
| f32 | cholesky, n = 4096, in place | 7.50 ms | 7.58 ms | 0.990× |
| f64 | cholesky, n = 4096, in place | 92.4 ms | 90.0 ms | 1.026× |
| f32 | cholesky, n = 256, from a view | 125 µs | 125 µs | 1.002× |
| f64 | cholesky, n = 256, from a view | 351 µs | 351 µs | 1.000× |
| f32 | cholesky, n = 1024, from a view | 674 µs | 671 µs | 1.004× |
| f64 | cholesky, n = 1024, from a view | 2.97 ms | 2.95 ms | 1.008× |
| f32 | cholesky, n = 4096, from a view | 7.66 ms | 7.65 ms | 1.001× |
| f64 | cholesky, n = 4096, from a view | 92.7 ms | 88.4 ms | 1.049× |
| f32 | cholesky, n = 256, off-order view | 129 µs | 125 µs | 1.029× |
| f64 | cholesky, n = 256, off-order view | 364 µs | 351 µs | 1.036× |
| f32 | cholesky, n = 1024, off-order view | 684 µs | 685 µs | 0.999× |
| f64 | cholesky, n = 1024, off-order view | 3.15 ms | 2.96 ms | 1.062× |
| f32 | cholesky, n = 4096, off-order view | 7.85 ms | 7.84 ms | 1.002× |
| f64 | cholesky, n = 4096, off-order view | 92.2 ms | 88.4 ms | 1.042× |
| f32 | solve_triangular, n = 4096, 32 columns, in place | 1.10 ms | 1.07 ms | 1.028× |
| f64 | solve_triangular, n = 4096, 32 columns, in place | 5.11 ms | 4.93 ms | 1.037× |
| f32 | solve_triangular, n = 4096, 4096 columns, in place | 8.45 ms | 8.53 ms | 0.991× |
| f64 | solve_triangular, n = 4096, 4096 columns, in place | 222.6 ms | 214.5 ms | 1.038× |
| f32 | solve_triangular, n = 4096, 32 columns, from a view | 1.08 ms | 1.08 ms | 0.998× |
| f64 | solve_triangular, n = 4096, 32 columns, from a view | 5.11 ms | 4.93 ms | 1.035× |
| f32 | solve_triangular, n = 4096, 4096 columns, from a view | 8.83 ms | 8.86 ms | 0.996× |
| f64 | solve_triangular, n = 4096, 4096 columns, from a view | 223.7 ms | 215.3 ms | 1.039× |

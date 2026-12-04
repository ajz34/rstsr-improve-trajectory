---
name: cuda-builder-call-host-vs-device-cost
description: "Measured 2026-12-04 (RTX 5070 Laptop, CUDA 13.2, release): one rstsr-cuda POTRF builder call = ~19 µs HOST (poison launch 8.8, cusolverDnDpotrf enqueue 6.7, info slots 2.3, workspace 0.8) but ~54 µs DEVICE for the legacy potrf at n = 16..64; a tight loop measures the device, not the host — time enqueues behind a long in-flight copy"
metadata:
  type: reference
---

One `POTRF` builder call (rstsr-cuda, f64, column-major mutable input, the
zero-copy cell), decomposed 2026-12-04 for `2026-12-03-cuda-linalg/` O2:

| enqueued while the GPU is busy | host µs |
|---|---|
| `POTRF::run`, whole call | **19.4** (n = 64: 18.4) |
| poison kernel launch (scratch alloc + argument upload + launch) | 8.8 |
| cuSOLVER `cusolverDnDpotrf` enqueue | 6.7 |
| `InfoSlots::new_f(1)` (stream-ordered alloc + 4 B memset + free) | 2.3 |
| workspace alloc + free (`cuMemAllocAsync`/`cuMemFreeAsync`) | 0.8 |
| rstsr glue (convert, order vote, ld, handle, cache lookup, size query) | 0.2 |

Device time (events around one call): one legacy `potrf` **53.6 µs at n = 16
and 53.7 µs at n = 64** — a fixed kernel pipeline, independent of n at that
size; one poison kernel 9.3 µs; one builder call 61.7 µs. Nothing in the
path blocks on the device.

Method notes (reuse them):
- **A tight loop lies when the device is slower than the host**: "enqueue-only"
  per iteration becomes device throughput once the launch queue fills (56 µs
  here, in debug *and* release). P9 misread that as a 55 µs host floor.
- **Debug builds inflate host work ~10×** (poison launch 23.7 vs 7.1 µs); if a
  number does not drop in release, it is not host time.
- **Enqueue cost behind a busy GPU**: sync → enqueue a ~1 ms D2D copy on the
  stream → time one enqueue on the host, median of 200. A blocking call shows
  up as ≥ the copy duration.
- Device time per call: events recorded around one call after a sync.

Consequences: per-matrix builders are hidden behind the device for `potrf` at
any n; stacks of small matrices pay ≥ 54 µs of device time per matrix with the
legacy entry — only `potrfBatched` (later wave) removes that. Trimming host
work inside the builder could reach ≈ 13 µs (scalar-argument poison launch
without the scratch upload; no info memset when the driver always writes
`info`). **Not measured** (`trsm`'s profile — a single cuBLAS kernel, so its
builder may be host-bound for tiny n — and `potrf` device time for n ≥ 256).

Tooling trap: `pkill -f <binary name>` kills the calling shell (the pattern
matches its own command line); use `pgrep -f "name-with-[a]-bracket"`.

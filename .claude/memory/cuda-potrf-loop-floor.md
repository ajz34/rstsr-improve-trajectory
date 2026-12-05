---
name: cuda-potrf-loop-floor
description: The floor of any per-matrix potrf loop on the RTX 5070 Laptop (cuSOLVER 12.2.0) — the bare cusolverDn<t>potrf call costs 5 µs (n = 16) / 10 µs (n = 64) of host and 6.3 / 25 / 12.6 / 67 µs of device per call at the linalg clock; plus the host price of the driver pieces the rstsr entry's per-slice machinery is made of
metadata:
  type: reference
---

Measured 2026-12-05 (`2026-12-03-cuda-linalg/probes/src/bin/p13_potrf_floor.rs`,
`p13b_host_pieces.rs`; release build; 3 s of `potrf` 4096² before each dtype,
a 4096² `potrf` in flight ahead of every device sample).

- Bare `cusolverDn<t>potrf`, per call: host enqueue 5.0 µs (n = 16), 9.9 µs
  (n = 64), f32 = f64; **device** 6.3 µs (f32 16), 24.9 (f32 64), 12.6
  (f64 16), 66.8 (f64 64). One blocked kernel per call: a loop of bare calls
  is device-bound at every size, so the floor of a per-matrix loop is
  6–67 µs per matrix whatever the host does. PyTorch batched: 0.05–1 µs.
- This corrects P9b/P9c (47–54 µs per call): those were idle-clocked
  readings; never time a cuSOLVER kernel without a clock warm-up.
- Driver pieces, stream busy (16 calls per sample): `cuLaunchKernel` 1.4 µs,
  8-byte `cuMemcpyHtoDAsync` 1.3, 4-byte `cuMemsetD8Async` 1.0,
  `cuEventRecord` 0.09, cudarc's two tracking events per allocation 0.12.
  The stream-ordered allocation pair is 0.3 µs or 3 µs depending on the
  pool's state, and 7.3 µs on an **idle** stream — time allocations behind a
  blocker, as inside a real loop.
- Entry model (f64, n = 16, per slice): bare call 4.8; + workspace 5.2–7.6;
  + info slot 6.8–9.4; + the poison launch 10.1–12.6; + the tril launch
  13.4–15.7; everything hoisted 5.1. The rest of the measured 16.6 µs was
  rstsr host work (kernel source re-assembled and hashed per launch, locked
  lookups, slice views).

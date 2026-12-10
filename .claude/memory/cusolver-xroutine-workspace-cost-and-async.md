---
name: cusolver-xroutine-workspace-cost-and-async
description: Measured 2026-12-10 (RTX 5070 sm_120, toolkit 13.4 with libcusolver.so.12.3.4.7, cudarc 0.19.10): cusolverDnXgesvd returns with pending device work (cudaStreamQuery NotReady) while its host workspace is dead before return (poison test, 4 shapes); the rstsr-cuda XWorkspace pinned alloc/free costs ~384 us per X call and makes the new linalg entries ~630 us/call; "X calls block the host" is false
metadata:
  type: reference
---

- **Context:** rstsr-cuda branch `261209/cuda-linalg-rest` (`b5680199`) added
  `cusolver_wrap/x_routine.rs::XWorkspace` for the cuSOLVER generic (`X*`) entries:
  one `CudaBuffer` (device) + one `PinnedBuffer<u64>` (host) per call; the
  destructor frees the pinned host buffer as soon as the driver function
  returns, justified by a new doc claim "the call blocks the host" (also
  `cusolver_wrap/doc.md:62-64`, `driver_impl/cusolver/svd/xgesvd.rs:22-23`).
- **Xgesvd async / host-workspace experiment** (`review/probe-entry/xgesvd_host_ws.cu`,
  build `nvcc -O2 -ccbin /usr/bin/g++ -lcusolver -lcudart`; shapes 300x200, 200x50,
  1000x800 `S`/`S`, 120x120 `A`/`A`): right after `cusolverDnXgesvd` returns,
  `cudaStreamQuery(stream)` is `cudaErrorNotReady` (device work still pending) —
  the call does **not** block the host. Poisoning the whole pinned host workspace
  with `0xFF` immediately after return, then syncing, gives outputs bit-identical
  to a clean reference run (determinism baseline checked) → the host workspace is
  consumed before the call returns on these paths, so freeing it right after the
  call is safe here; that invariant is undocumented (NVIDIA's `Xgesvd` sample
  `malloc`s pageable host memory and `cudaStreamSynchronize`s before freeing), so
  harden with an event if it ever matters.
- **Per-call cost of the pin/query dance:** isolated `XWorkspace` sequence
  (alloc+memset+free, no other live pin) 384-386 us vs 2.1 us background / 1.2 us
  memset; end-to-end at 5x5 (lead probe, `probe_percall`): `det_f` 628 us,
  `slogdet` 633, `inv` 723, `cholesky` 637 per call, vs 17 us for `sum_f` and
  18.8 us for `solve_triangular` (no X workspace); stacked `det` on 200x5x5 pays
  624 us/slice (124.9 ms), 500 slices 314 ms. Fix direction: pass NULL/skip the
  pin when the queried host size is 0, and reuse one grow-only pinned scratch per
  handle (the query and the compute call each build their own).
- **Host sizes (follow-up, `review/probe-entry/xws_host_size.cu`):** on the same
  setup, `Xpotrf`, `Xgetrf`, `Xsytrf`, `Xsyevd`, `Xgeqrf` query **host = 0** at
  n = 5 / 300 / 1000 (device nonzero: potrf 160 B at n=5, syevd 24 MB at n=1000),
  while `Xgesvd` queries a real host workspace (4 KB at 5x2, 610 KB at 300x150).
  A NULL host pointer is accepted for potrf/getrf/syevd/geqrf at host size 0 when
  the device workspace is the queried size; the pin is thus pure waste for the
  non-SVD entries (`cudaHostAlloc(8)` 275-667 us warm vs `cudaMalloc(1 KiB)` 1-3 us
  — the 384 us XWorkspace cost is almost entirely the pin). Skipping the pin at
  host size 0 removes most of it; `Xgesvd` still needs a grow-only pinned scratch
  per handle/stream (or keep the per-call pin).
- Probe pitfall: read the two bufferSize out-params in separate statements.
  `printf(..., X_bufferSize(..., &d, &h), d, h)` reads `d`/`h` in unspecified
  argument order and printed 0 for every routine until fixed.
- **Measured before:** `RSTSR_CUDA_GATE=legacy`, `CUDARC_CUDA_VERSION=13040`;
  `tests --test-threads=1`, `RSTSR_DEV=1`.

- **Fix landed (2026-12-10, working tree):** `XWorkspace::new_f` skips the pin at
  `host_bytes == 0` and `host_ptr_mut()` returns null; the device buffer stays
  per-call. Measured with `probe-entry/src/bin/probe_percall.rs` at 5x5:
  `det_f` 628 -> ~50 us, `slogdet` 633 -> ~55, `inv` 723 -> ~80, `cholesky`
  637 -> ~25, stacked `det` 624 -> ~45 us/slice, `sum_f` unchanged at ~12 us.
  SVD unchanged (7.8 ms at 128x128, ~3.5 ms wide; its ~380 us pin is under 10%
  of the call), so the per-handle grow-only pinned scratch (stage 2) is backlog
  by measurement. The entry suites (265 + 206 + 249 tests) cover the null-host
  path for the X routines.

---
name: cuda-alloc-witness-live-count
description: rstsr-cuda `alloc_trace` witness semantics — `rstsr_cuda::buffer::alloc_trace_delta()` is a process-global LIVE-buffer count (CudaBuffer creations minus drops): read it with the result alive (0 zero-copy cell / 1 clone cell), warm up once (the first poison-mode potrf on a stream lazily allocates its PoisonSlot), run with --test-threads=1; dropping the result inside the window nets zero and proves nothing; CudaBuffer's drop is stream-ordered, no hidden sync.
metadata:
  type: project
---

`CudaBuffer::new_f` is +1 and `Drop` −1 on a static `AtomicIsize`
(`rstsr-cuda/src/buffer.rs`, feature `alloc_trace`). Path:
`rstsr_cuda::buffer::alloc_trace_delta()` — not the crate root.

Consequences for a witness test (learned 2026-12-04, phase 3b):

- It measures *ownership*, not work: a zero-copy cell's result borrows →
  delta 0; a clone cell's result owns → delta 1. Read it with the result
  alive; `drop(run())` inside the window nets 0 for both.
- Transient per-call buffers (the cuSOLVER workspace, the info slot, the
  poison kernel's scratch) do not survive `run()` and are invisible to it.
- Warm one-time resources up first: the per-stream `PoisonSlot` is a
  `OnceLock` created by the first poison-mode call (+1 on that call). A
  warm-up hides no per-call leak — a leak adds on every call.
- Process-global: other test threads allocate concurrently → run the
  witness with `--test-threads=1`.

Related machine fact: `CudaBuffer` wraps cudarc's stream-ordered
allocation (`cuMemAllocAsync` / `cuMemFreeAsync` on the stream), so
dropping a buffer right after enqueueing kernels that use it is safe
and non-blocking — no sync is hidden in a builder call. Cost of that
convenience: ≈ 55 µs of host time per `POTRF` builder call at n ≤ 64
(three alloc/free pairs, three launches; PROBES P9 in
`2026-12-03-cuda-linalg/`).

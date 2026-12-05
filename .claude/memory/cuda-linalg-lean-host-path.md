---
name: cuda-linalg-lean-host-path
description: State of the lean per-slice host path of the CUDA potrf entries (2026-12-05) — tried on the owner's word, UNCOMMITTED as patches/0010; the entry loop is at the bare-call floor (2.8–3.9× on 16 × 16 f32 stacks, 1.1–1.4× at 64 × 64); the owner has to rule on the entries' shape; trsm stacks were device-bound already
metadata:
  type: project
---

Owner's word on the phase-7 report (2026-12-05): *"A leaner host path per
slice, worth at most 16 of 17–33 µs per matrix. You can try this, note you
are not auto commit this."* Record: `2026-12-03-cuda-linalg/PROBES.md` P13,
`patches/0010-lean-host-path.diff`,
`bench/results/run-2026-12-05-lean/summary.md`.

- **State**: the rstsr working tree on `261203/cuda-linalg-w1` (HEAD
  `5959ea7`) carries the change **uncommitted**; `git checkout --
  crates-device/rstsr-cuda` drops it. Waiting for the owner: adopt or drop.
  Do not commit without the owner's word (D48).
- **What it is**: `potrf_stack` (`linalg/lapack_solve/potrf.rs`) makes the
  builder's per-call resources once per stack and enqueues one bare `potrf`
  per slice; the info policy once (one poison launch / one check);
  `tri_stack` (`linalg/ref_impl_blas.rs`) zeroes the other triangle of the
  whole stack in one launch (column-major device: matrix axes moved to the
  end). The per-slice twins of `cholesky`/`cho_factor` and the slice-index
  thread-local are gone. The poison kernel now finds the first failed slice
  by scanning in order in block 0 — the blocks of one multi-slice launch
  race, the old "first atomicExch wins" recorded slice 3 before slice 1.
- **Numbers** (µs per matrix, host = enqueue of a 16-matrix stack):
  `cho_factor` host 16.6 → 5.7 (16 × 16), 21.8 → 10.6 (64 × 64); call
  17.2 → 6.2 (f32 16), 33.2 → 25.6 (f32 64), 17.7 → 12.7 (f64 16),
  77.0 → 69.2 (f64 64). `cholesky` host 24.1 → 6.2; call 24.7 → 6.3,
  35.3 → 25.4, 24.8 → 12.7, 79.9 → 69.1. The call time now equals the bare
  call's device time (see `cuda-potrf-loop-floor`): device-bound, 68–130×
  behind PyTorch batched — only a batched `potrf` goes further.
- `solve_triangular` stacks: 3.0 µs of host per slice vs 5–68 µs of device
  — device-bound, no lean path for the `trsm` entries (closes O2's trsm
  question).
- **Shape cost**: D46/O2(a) said "the entries keep the CPU shape"; this
  departs from it (two calls instead of one builder call per slice;
  `potrf_stack` repeats the builder's 25 preparation lines). Under
  `linalg_check_info` every slice is enqueued, then one check raises.
- Tests added: `stack_forms_write_through_every_layout`
  (`tests/entry_develop/test_linalg_entries.rs`).

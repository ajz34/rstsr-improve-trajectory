---
name: cuda-linalg-lean-host-path
description: The lean per-slice host path of the CUDA potrf entries (2026-12-05) — tried on the owner's word, REVERTED on the owner's ruling (D50, the entries keep the CPU shape); the diff and numbers are kept as patches/0010 / PROBES P13 for a later wave; trsm stacks were device-bound already
metadata:
  type: project
---

Owner's word on the phase-7 report (2026-12-05): *"A leaner host path per
slice, worth at most 16 of 17–33 µs per matrix. You can try this, note you
are not auto commit this."* Record: `2026-12-03-cuda-linalg/PROBES.md` P13,
`patches/0010-lean-host-path.diff`,
`bench/results/run-2026-12-05-lean/summary.md`.

- **State: dropped and reverted.** The owner, on the report (2026-12-05
  evening): *"I think that we revert the current code, I still feel keep CPU
  shape at now is still important issue."* → D50. rstsr
  `261203/cuda-linalg-w1` is at the clean `5959ea7` again (linalg
  conformance 35, linalg develop tests 12, fmt clean). The diff lives only
  in `patches/0010-lean-host-path.diff` (made against `5959ea7`; `git
  apply` brings it back if a later wave wants it).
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
- **Why dropped — the shape cost**: D46/O2(a) says "the entries keep the
  CPU shape"; the change departed from it (two calls instead of one builder
  call per slice; `potrf_stack` repeats the builder's 25 preparation lines).
  The owner judged that price not worth 2.8–3.9× on small stacks (see
  `owner-keeps-cpu-shape-of-entries`). Under `linalg_check_info` every
  slice was enqueued, then one check raised.
- **What stays open**: through the entry loop, stacks of small matrices are
  still 76–350× behind batched PyTorch (16–22 µs of host per matrix). The
  shape-neutral routes: O2 (c), trimming *inside* the builder (≈ 13 µs of
  host estimated), or a separate batched `potrf` entry (wave 2).
- Tests added: `stack_forms_write_through_every_layout`
  (`tests/entry_develop/test_linalg_entries.rs`).

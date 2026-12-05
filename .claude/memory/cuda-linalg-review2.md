---
name: cuda-linalg-review2
description: Review round 2 of the CUDA linalg wave (2026-12-05 evening) — a NaN-fill defect for f32/c32 fixed as UNCOMMITTED patches/0013 (ready to commit on the owner's word), and a ranked simplification proposal (O4–O12: drop the cuSOLVER workspace cache and MathMode, one-slot info policy, cudarc DnHandle, pub(crate) cusolver_wrap, symlinked conformance body, ...) awaiting the owner's decisions
metadata:
  type: project
---

Owner (2026-12-05 18:31, D51): "do you think you can make refactor or
simplification without correctness change? ... parity to CPU ... still a
requirement ... all tests should still pass ... we can review the decisions."

- **Defect found (PROBES P14)**: the poison kernel's NaN fill did not hold
  for f32 (no fill at all — `nv` was a `@T@` local written through a `u64*`
  lvalue: 8 bytes into a 4-byte float, UB) nor c32 (`Complex<f32>` took the
  8-byte f64 arm of `nan_words`). Only f64/c64 failure paths had tests.
  Fix = `patches/0013-nan-fill-f32-c32.diff` (pattern per real width, keyed
  also on `T::CNAME == "rstsr_c32"`; kernel copies the two words byte by
  byte) + test `failed_f32_and_c32_slices_are_nan_in_both_components`
  (red without the fix). **UNCOMMITTED in rstsr** (tree = `afcf88c` + 0013);
  verified: lib 171, linalg 35, entry_develop 214 (217 alloc_trace),
  entry_row_cuda 249, doctests 14, clippy/fmt/docs-pin/rustdoc clean.
- **Lesson**: never build a typed kernel constant by punning through a wider
  integer lvalue; test every failure path per dtype, not only f64.
- **Proposal awaiting the owner** (DECISIONS O4–O12, PLAN §11.2): O4 drop the
  cuSOLVER workspace cache + MathMode (query is 0.02–0.15 µs; the cache was
  the P10 bug); O5 one-slot info policy (no batch axis, `d2h_full` not a
  gather, one `report()` call); O9 cudarc `DnHandle`, GemmEx via
  `with_math_mode`; O8 `cusolver_wrap` → `pub(crate)`; O10 five copied
  conformance files (2040 lines) → symlinks via per-dtype `mod.rs` seam
  (edits the shared body: needs a BLAS crate suite run); decisions: O6 drop
  `InfoRule`, O7 drop `poisoned()`, O11 `trsm` pin test-or-drop, O12 CI for
  `alloc_trace`, PR-1 prelude root-glob of `overwritable_convert*`.
  Not worth: unify flags/check/atom traits; replace tri kernels; remove the
  info memset; `default_uplo` helper.

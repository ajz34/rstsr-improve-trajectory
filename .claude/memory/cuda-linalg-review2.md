---
name: cuda-linalg-review2
description: Review round 2 of the CUDA linalg wave (2026-12-05 evening/night) — the NaN-fill defect for f32/c32 is COMMITTED (22153ad); the six recommended simplification rows are COMMITTED (03a016f sources, f750ad7 tests; head f750ad7, nothing pushed); two more rows done and UNCOMMITTED as patches/0015 (D54: InfoRule dropped; trsm pedantic pin dropped — PROBES P15 shows the pin was inert, bit-identical under default/pedantic/TF32); O7 (poisoned), O10 (symlinked conformance body), O12 (CI) and the PR 1 prelude question await the owner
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
  (red without the fix). **Committed as `22153ad`** on the owner's word
  ("You can proceed the fix and commit this.").
- **Six rows COMMITTED** (owner, 20:45: "Okay. You can git commit
  this." → D53): `03a016f` (refactor: sources + the old integration test's
  removal, 24 files +218/−524) and `f750ad7` (test: shared helpers, 5 files
  +159/−236); record `patches/0014-simplification-six-rows.diff` (28 files
  +377/−760). Head `f750ad7`, tree clean, nothing pushed. The rows: O4, O5, O8, O9, twin leftovers,
  test helpers (`require_cuda!`, `host_nd`, `witness!` once in
  `entry_develop/main.rs`). Verified: lib 172, linalg 35, entry_develop 213
  (216 alloc_trace), entry_row_cuda 249, doctests 14, clippy both feature
  sets. Only unobservable differences: cudarc `DnHandle` edge paths (leak
  on SetStream failure, unwrapping Drop); the NaN fill now uses many blocks.
- **D54 (owner: "You are going to try drop InfoRule, drop trsm pedantic
  pin. Not auto commit.") → both done, UNCOMMITTED as
  `patches/0015-o6-o11-info-rule-trsm-pin.diff` (7 files +28/−57), full gate
  green.** InfoRule gone (nonzero info = failure; the rule returns with
  getrf if ever). trsm asks for no math mode. Probe P15 (temporary test,
  deleted): solves bit-identical under no mode / Pedantic / TF32 for f64,
  f32, c32, c64 on CUDA 13.2, RTX 5070 Laptop — the pin protected nothing.
  Slip to remember: the first cut left dead CUDA source in the poison
  kernel; `cargo check`, clippy and `--lib` (172) were all green, only the
  GPU suites caught the NVRTC error.
- **Export trap (cost a false alarm):** `entry_linalg_cuda` reads the
  git-ignored `.npy` files in `rstsr-test-manifest/resources/`; a `git
  archive` export without them fails 31/35 with `NotFound` at
  `rstsr-test-manifest/src/lib.rs:78`. Copy the `.npy` files (and the
  untracked `Cargo.lock`) before trusting an export's red.
- **Lesson**: never build a typed kernel constant by punning through a wider
  integer lvalue; test every failure path per dtype, not only f64.
- **Still awaiting the owner** (PLAN §11.2): O6 drop `InfoRule`, O7 drop
  `poisoned()`, O10 five copied
  conformance files (2040 lines) → symlinks via per-dtype `mod.rs` seam
  (edits the shared body: needs a BLAS crate suite run); decisions: O6 drop
  `InfoRule`, O7 drop `poisoned()`, O11 `trsm` pin test-or-drop, O12 CI for
  `alloc_trace`, PR-1 prelude root-glob of `overwritable_convert*`.
  Not worth: unify flags/check/atom traits; replace tri kernels; remove the
  info memset; `default_uplo` helper.

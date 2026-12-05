---
name: cuda-linalg-review2
description: Review round 2 of the CUDA linalg wave (2026-12-05 evening/night) — NaN-fill defect COMMITTED (22153ad); six simplification rows COMMITTED (03a016f, f750ad7); InfoRule + trsm pin dropped COMMITTED (f6fef79, 9d2ffcd); the conformance seam (O10) COMMITTED on the owner's D61 as bc3e2ea4 (shared body device-neutral + two hooks) + 92bc4561 (CUDA symlinks the five files; 35 tests) = patches/0016 (D59 reverted the light-file shape D58; D60 kept the hooks). Branch 261203/cuda-linalg-w1 head 92bc4561, tree clean, NOTHING PUSHED (push only on his word, fork remote ajz34). O7 (poisoned), O12 (CI) and the PR 1 prelude question await the owner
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
  pin. Not auto commit.") → both done; D55 ("Okay. Proceed to git
  commit.") → COMMITTED as `f6fef79` (drop InfoRule; 4 files +15/−47) and
  `9d2ffcd` (drop the trsm pedantic pin; 4 files +13/−10); record
  `patches/0015-o6-o11-info-rule-trsm-pin.diff` (7 files +28/−57), full gate
  green on the final tree.** InfoRule gone (nonzero info = failure; the rule returns with
  getrf if ever). trsm asks for no math mode. Probe P15 (temporary test,
  deleted): solves bit-identical under no mode / Pedantic / TF32 for f64,
  f32, c32, c64 on CUDA 13.2, RTX 5070 Laptop — the pin protected nothing.
  Slip to remember: the first cut left dead CUDA source in the poison
  kernel; `cargo check`, clippy and `--lib` (172) were all green, only the
  GPU suites caught the NVRTC error.
- **D56 (owner: "the symlinked conformance body — You can try that out.")
  → tried, works, UNCOMMITTED as `patches/0016-o10-symlinked-conformance-body.diff`
  (19 files +324/−2318).** Seam: shared `linalg_func/mod.rs` defines
  `host(&t) -> Tensor<T, DeviceCpuSerial, D>` (row-major owned copy:
  `to_contig(RowMajor)` + `to_cpu_vec` + `asarray(...).into_dim::<D>()`),
  `called_triangle` / `other_triangle` (device tensor → host triangle via
  `rt::tril`/`rt::triu`); the five shared test files use them,
  `storage().as_ptr()` and owned `asarray`; per-dtype `mod.rs` hooks
  `raising_device` (BLAS: clone; CUDA: `linalg_check_info` flag) and
  `general_solve_oracle` / `symmetric_solve_oracle` (BLAS:
  `Some(rt::linalg::solve_*)`, CUDA: `None`). CUDA: 8 real files → 2
  (`func_*/mod.rs`, 141 lines), 9 symlinks; the 2×2 non-PD default-policy
  block moved to `non_pd_c64_default_policy_and_flag`.
- **D57 (owner: "convert to host (like DeviceCpuSerial) as tensor, instead of
  some `Vec<Vec<T>>`" + "see if such kind of test can be simplified in
  code") → done in shape 2 (patches/0016): `host(&t)` → row-major owned
  `DeviceCpuSerial` tensor; element loops simplified to tensor statements
  (`check_factor_triangle` = `rt::allclose` of the called triangles, ten
  other-triangle loops = one-line assertions, −70 lines). Kept in
  `patches/0016` only.**
- **D58 (owner: "since these are just one liners, is that possible not to use
  wrapper function, but simply call them? You are going to make lightweighted
  tests, not full tests") → tried as light dedicated files
  (`patches/0017`), REVERTED on D59.** Do not read "lightweight tests" as
  "replace symlinked shared tests by small dedicated files": the owner wants
  the linalg_func tests symlinked.
- **D59 (owner: "Well I think that you are going to revert last edit. Still
  let the linalg_func tests to be symlinked") → CURRENT tree = shape 2 again
  (`patches/0016`: five files symlinked, `host(&t)` tensors, simplified
  loops, hooks `raising_device` + two solve oracles).** Revert mechanics:
  `git apply -R patches/0017` lands on HEAD (0017 was a diff against HEAD),
  then `git apply patches/0016`; diff byte-identical to the patch. Verified:
  CUDA linalg 35, entry_develop 214, clippy both, fmt; OpenBLAS clippy/fmt.
  Wrapper question put to the owner (BLAS-only shared file for the four
  BLAS-only checks, or the hooks): **D60 — "Keep the two hook functions".**
  So `patches/0016` is the FINAL shape of O10 (five files symlinked, host
  tensors, simplified loops, hooks `raising_device` + two solve oracles).
- **D61 (owner: "Okay. You can commit this change.") → COMMITTED in the
  suggested two commits: `bc3e2ea4` rstsr-blas-traits (test) device-neutral
  Cholesky conformance tests (8 files +220/−194) and `92bc4561` rstsr-cuda
  (test) symlink the linalg conformance body (11 files +104/−2124).**
  `git diff 9d2ffcd 92bc4561` == patches/0016 byte for byte; tree clean;
  nothing pushed (push needs its own word; fork remote `ajz34`).
- **API traps:** `TensorAny::to_vec()` accepts **1-D only** (2-D host
  tensor → `host(&t).raw()`); `Layout`-taking `rt::asarray` returns an
  `IxD` tensor (`.into_dim::<D>()`); `FlagUpLo` has exactly `L`/`U`;
  `allclose(a, b)` = `|a−b| <= atol + rtol·|b|`; `tril`/`triu` take
  `(&tensor, k: isize)`, need `num::Num`.
- **Toolchain traps:** `cargo clippy .. -v` needs `-v` BEFORE `--` (after
  it, the flag goes to clippy-driver and cargo prints nothing verbose);
  clippy does lint symlinked shared test files through the device crate
  (proved with a deliberate unused-variable probe); nightly cargo 1.100
  keeps artifacts under `target/debug/build/<pkg>/<hash>/out` (no
  `deps/`), so warm incremental re-lints take a fraction of a second — a
  fast "Finished" is not a skipped lint.
- **Environment trap:** the OpenBLAS recipe exports
  `LD_LIBRARY_PATH=/tmp/ob-lib` — that hides the ambient libcutensor path
  (`~/Software/libcutensor-2.8.1-cuda13/lib`) and three `tensordot` tests
  of `entry_develop` go red. Prefix the variables to the OpenBLAS command
  only; never export them in a shell that runs CUDA tests.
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

# Round-2 review — `f` fresh-eyes (adversarial second pass)

- repo `/scratch/rstsr_pack/rstsr`, branch `261209/cuda-linalg-rest`, HEAD `b5680199`,
  fixed point `main` = `9d01ef62`.
- Method: static only (`read`/`grep`/`git`/`python3`); no cargo invocation and no GPU
  program run (lead owns the cargo lock and the GPU). No edits to the `rstsr` checkout.
  Round-1 record was used as an input, not as truth; every verdict below was re-read at
  HEAD. Findings about CUDA behaviour that I could only reason about statically are marked
  `likely` and say what a GPU run would have to show.
- Bottom line: the five post-review commits do what they claim for the findings I
  re-checked; I found **no wrong-result regression**. Three new issues, all small
  (bounds/spec, stale doc, unexecuted tests), plus one unverified risk (U1) that is worth a
  cheap GPU experiment because it now sits in two skill files as policy.

---

## Findings

### F1 — The explicit-dtype reduction bounds do not encode the element→accumulator cast, in either direction

- file: `crates-device/rstsr-cuda/src/reduce_ops.rs:368-375` (`OpSumDtypeAPI`), `:388-395`
  (`OpProdDtypeAPI`), `:408-415` (`OpMeanDtypeAPI`), `:646-686` (`impl_var_std_dtype!`,
  bounds at `:655`/`:659`); the cast is generated in
  `crates-device/rstsr-cuda/src/kernels/reduce_unary.rs:238-239,248` and
  `kernels/reduce_pair.rs:183-194,199` (HEAD b5680199)
- category: spec
- severity: low
- confidence: likely (bounds confirmed by reading; the NVRTC rejection is reasoned from the
  generated source, not reproduced — no cargo/GPU run)
- prior: R-12 (FIXED_INCOMPLETE)
- evidence: all five rows pin the pair separately and only on the *output* side:

  ```rust
  // reduce_ops.rs:374-375 (sum; prod :394-395, mean :414-415 are the same shape)
  T: CudaDType,
  TOut: CudaDType + CudaReal + ReduceAcc + num::Zero,
  ```

  ```rust
  // reduce_ops.rs:655,659 (var/std dtype)
  T: CudaDType,
  // ... "a complex pair has no cast from the element"
  TOut: CudaDType + CudaReal + CudaArith + ReduceAcc + num::Float,
  ```

  but the kernel does cast the element into the accumulator:

  ```c
  // reduce_unary.rs:238  (fold row; X is loaded as @TIN@, reduce_unary.rs:331/356)
  Self::Sum | Self::Mean => "((A) + (@TACC@)(X))",
  // reduce_pair.rs:183  (unrolled pair fold)
  @TACC@ x0 = (@TACC@)ap[(rstsr_isz)m * step];
  ```

  The public wrappers add nothing: `rstsr-core/src/tensor/reduction.rs:812-835` and
  `:871-898` bound only `B: Op*DtypeAPI<T, TOut, D>` (+ `DeviceCreationAnyAPI<TOut>` for the
  non-var rows), with no `T → TOut` castability bound. The CPU rows *do* carry it
  (`rstsr-core/src/device_cpu_serial/reduction.rs:531-536,553-556,583-587,599-603`: `T:
  DTypeCastAPI<TOut>`), and `rstsr-dtype-traits/src/promotion.rs` deliberately has no
  complex→real cast (only `T→T`, prim↔prim, prim→Complex at `:454/:479`, c32↔c64 at
  `:547/:554`).
- why wrong / impact: two reachable profiles, both silent at the Rust type level:
  1. **Complex operand, real accumulator** (`sum_with_dtype::<Complex<f64>, f64>` and the
     prod/mean/var/std twins): compiles for `DeviceCuda` (T: `CudaDType` accepts the complex
     scalar) and then fails when the kernel module is built — `(@TACC@)ap[...]` becomes
     `(double)cuDoubleComplex`, which is not a valid CUDA C++ conversion (the `cuComplex`
     struct has no conversion operator). The user gets an NVRTC/kernel-compilation error at
     first use, where the identical CPU call is a compile error. For `sum`/`prod`/`mean` the
     hole predates the branch (the fixed point had the same `T: CudaDType`); for
     `var_with_dtype`/`std_with_dtype` it is new, because those impls did not exist before
     this branch (`reduce_ops.rs:639-645` says so). The fix commit's comment at
     `:639-643` states the rule as "`T` may be any CUDA scalar the kernel can read, as the
     cast is inside the kernel" — the cast is inside the kernel precisely *because* it is
     not always valid.
  2. **Complex accumulator** (`sum_with_dtype::<c64, c64>`, `sum_with_dtype::<f64, c64>`,
     and the `prod` twins): accepted by the CPU tiers (`TOut: Zero + Add`, identity/real→
     complex `DTypeCastAPI` exists) and supported by the HEAD kernel (`ReduceAcc for
     Complex` exists at `kernels/reduce_unary.rs:161,172`, and the non-dtype `sum`/`prod`
     already run a complex accumulator on that kernel), but rejected on CUDA at compile
     time by the `TOut: CudaReal` bound added in `6a37562d`. So the same generic code
     compiles on `DeviceCpuSerial` and not on `DeviceCuda`, and the device tier now has the
     accumulator support but cannot reach it through the `_dtype` rows. (This is a parity
     gap, not a wrong result; R-14's doc table at `reduce_ops.rs:1-25` still advertises the
     rows as "`f32 → f64`, `i32 → f64` accumulate", which is the *narrower* documented
     contract.)
- fix (if warranted): express the actual kernel precondition instead of widening/narrowing
  single sides: add a small sealed marker (e.g. `CastInto<TOut>` implemented for
  same-type / real→real / real→complex, not complex→real) and bound the five impls with
  `T: CastInto<TOut>`; drop `CudaReal` from the sum/prod/mean `TOut` bound (keep
  `TOut: ReduceAcc + Zero/One/...`), and keep `TOut: CudaReal + ... + Float` only for
  var/std, where the output really is a real variance. If the complex-input rows are meant
  to be unsupported, at least check `T::IS_COMPLEX` in the impl and raise `UnImplemented`
  instead of building a broken kernel, and correct the comment at `reduce_ops.rs:639-659`.
- verify: on the GPU runner, (a) `let a = c64 tensor; rt::sum_with_dtype_f::<c64, f64, _>(a.view(), ())`
  currently returns an error whose text is a kernel-compile failure; after the fix it should
  be a Rust-side type error (marker bound) or an `UnImplemented` raise. (b) Add a
  `--lib` test that `rt::sum_with_dtype::<c64, c64, _>(...)` type-checks and matches
  `cpu.to_vec()`; it does not compile at HEAD. (c) A no-run compile check that
  `sum_with_dtype::<f32, Complex<f64>>` compiles on both devices.

### F2 — `candidates()`'s doc table still lists `tiled`/`naive` for the fixed-point mode

- file: `crates-device/rstsr-cuda/src/matmul/drivers/mod.rs:391` (HEAD b5680199)
- category: docs
- severity: low
- confidence: confirmed (read)
- prior: F-1 (FIXED_INCOMPLETE — doc only)
- evidence:

  ```text
  /// | `f64 -> f64` | `EmulatedFixedPoint` | cuBLAS, tiled, naive |
  ```

  while the same function's match arm (`:406-410`) and its own paragraph (`:399-402`) say
  the opposite:

  ```rust
  CublasPlan::F64(ComputeType64F::EmulatedFixedPoint) => {
      // No reference fallback: Tiled/Naive compute native FP64, a different arithmetic.
      Chain::new(&[GemmDriver::Cublas, GemmDriver::CublasEx])
  },
  ```

  and the fixed-point section of `crates-device/rstsr-cuda/src/matmul/doc.md:405`
  ("its fallback is *no candidate*") agrees with the code. The doc comment was left
  untouched by `d079abcf`, which updated `doc.md` and `flags.rs` but not this table.
- why wrong / impact: a caller reading the item docs is told that a blocked/feature-gated
  fixed-point request may fall back to `tiled`/`naive`, which is exactly the assumption F-1
  corrected (falling back would change the arithmetic). It is the doc a future contributor
  checks before adding a fallback "for robustness", so it re-opens F-1. No runtime effect.
- fix: change the row to `cuBLAS, cublasEx` and add the one-line "no reference fallback"
  reason, matching `doc.md`.
- verify: `grep -n "EmulatedFixedPoint" crates-device/rstsr-cuda/src/matmul/drivers/mod.rs`
  and compare against `candidates()` arm at `:406-410` and
  `tests/entry_develop/test_matmul_modes.rs` (which pins the error for Lt-only and the
  native-FP64 tolerance for the emulated chain).

### F3 — The `CUDARC_CUDA_VERSION` parser's regression tests are never executed by any gate

- file: `crates-device/rstsr-cuda/build.rs:185-236` (test module at `:193`), CI
  `.github/workflows/tier3-cuda.yml:42,44,60,62,64`, `.github/workflows/clippy.yml:38-41`
- category: tests
- severity: low
- confidence: confirmed (read; cargo semantics)
- prior: R-2/R-3 (FIXED — implementation correct, guard missing)
- evidence: `f45a94ee` fixed the CUDA-version-source finding by making `build.rs` resolve the
  version the way cudarc does and then added `#[cfg(test)] mod tests` next to it:

  ```rust
  // build.rs:185
  #[cfg(test)]
  mod tests {
      use super::parse_cudarc_version as parse;
      #[test]
      fn cudarc_spelling_parses() { assert_eq!(parse("13000"), Some((13, 0))); ... }
  ```

  `build.rs` is compiled by cargo as the `custom-build` target and run at build time; it is
  not compiled with `--test` by any cargo command, so those functions never run. The
  rstsr-cuda jobs are `cargo test --lib`, `--test entry_develop ...`, `--doc` and
  `--all-targets --no-run` (tier3-cuda.yml:42-64) — none of them executes a build-script
  test; `clippy.yml:40` only lints the build script. I checked the parse itself and it is
  **correct for all 19 spellings cudarc accepts** (`{major}0{minor}0`: `12060`, `13000`,
  `13040`, `11040`, …): the double-`0` minor-0 spellings (`12000`, `13000`) do parse to
  `(12,0)`/`(13,0)`, so this is a *guard* gap, not a wrong test. The cfg gate in
  tier3-cuda.yml:71 (`cargo rustc --lib -- --print cfg`) only proves the cfgs for the one
  toolkit the runner has.
- why wrong / impact: R-2/R-3 were a *resolution-precedence* bug (wrong cfgs → fixed-point
  mode and X entries silently unavailable); the only regression test for the precedence
  order and the spelling parser is inert. A later refactor of `build.rs` can reintroduce
  the same class of silent feature loss with all gates green. This is the "a fixed claim is
  not accepted because the aggregate says so" case: the evidence for R-2/R-3 is the code
  plus a test that never runs.
- fix: move the parser (and the feature-list precedence) into a small source file included
  by both `build.rs` (`include!("src/cuda_version_parse.rs")`) and `src/lib.rs` under
  `#[cfg(test)]`, so `cargo test -p rstsr-cuda --lib` runs it; or add one `#[test]` in an
  existing lib module that re-derives the precedence table from `build.rs` by parsing it
  (worse). The first variant also makes the cfg-vs-library assertions runnable.
- verify: `cargo test -p rstsr-cuda --lib` should list `build::tests::cudarc_spelling_parses`
  after the fix; at HEAD the three `build.rs` tests appear nowhere in the `--lib` output.

---

## Unverified observations (not counted in the severity list)

### U1 — "The X call blocks the host" (the premise that the pinned host workspace may be dropped on return) is not backed by any NVIDIA document

- file: `crates-device/rstsr-cuda/src/cusolver_wrap/x_routine.rs:42-77` (`XWorkspace`),
  `crates-device/rstsr-cuda/src/driver_impl/cusolver/svd/xgesvd.rs:22-23`,
  `crates-device/rstsr-cuda/src/cusolver_wrap/doc.md:60-65`,
  `rstsr-agents/skills/cuda-linalg-translation/SKILL.md:290-297` (added by `b5680199`)
- category: correctness (lifetime), severity: unverified, confidence: unverified
- evidence: the claim appears in five places, e.g.
  `xgesvd.rs:22`: "`Xgesvd`'s host workspace makes the call block the host until the routine
  returns"; `cusolver_wrap/doc.md:63-64`: "the call blocks the host (the workspace pair is a
  host output)"; and now in two skills. `XWorkspace` holds the host side as a
  `PinnedBuffer<u64>` and frees it (through `PinnedBuffer::drop`,
  `crates-device/rstsr-cuda/src/pinned/buffer.rs:235-244`, which synchronizes only *its own
  event*, never recorded by the library) as soon as the driver function returns — there is
  no stream synchronize or event wait after the X call. If the call is asynchronous, the
  `cuMemFreeHost` can free pages an in-flight library copy still reads from (`cudaFreeHost`
  is not stream-ordered; Eigen's upstream pinned-staging code has the same note). I could
  not verify the premise: the cuSOLVER 13.5 PDF says the opposite in general ("The cuSolver
  library functions prefer to keep asynchronous execution as much as possible", §1.5) and,
  for this very routine, that `CUSOLVER_ALG_0` "uses a hybrid CPU-GPU approach: Givens
  rotations are computed on the host and applied on the device in a pipelined, cache-blocked
  wavefront that **overlaps host-to-device transfers with computation**"
  (`cusolverDnXgesvd`, §2.4.5.1, Remark 3 only says pinned memory is fastest). The single
  "synchronous (blocking call)" sentence in the manual is §3.1.6 and belongs to cuSOLVER**MG**
  (multi-GPU), not cuSolverDN. NVIDIA's own `Xgesvd`/`Xgetrf` samples use pageable `malloc`
  for the host workspace and synchronize the stream afterwards, so they cannot confirm or
  refute the async case. For the eigensolvers the same doc claim (`cusolver_wrap/doc.md:42`)
  is at least plausible (hybrid `geev` is implemented as a host loop over device calls),
  but it is the same unproven sentence, not a citation.
- why it would matter: host use-after-free by the library → corrupt factors/results or crash,
  not a diagnosable Rust error; and a false invariant has now been written into the skills
  as policy for future translations.
- fix (cheap hardening regardless of the answer): before `XWorkspace` is dropped, when
  `host_bytes > 0`, either synchronize the device stream (one sync per Xgesvd/Xgeev-shaped
  call; these are host-involving routines) or record the workspace's event after the call
  and wait on it in Drop. Then the claim matters only for performance, not safety. Keep the
  doc claim only if the experiment below confirms it, and cite the experiment.
- verify (lead, GPU): (1) after a large `cusolverDnXgesvd` returns, call
  `cudaStreamQuery(stream)` immediately — `cudaErrorNotReady` falsifies "blocks the host";
  (2) stronger: immediately after the call, overwrite the whole host workspace with a poison
  pattern, then sync and compare U/VT against a second run that does not overwrite; a
  difference is the use-after-free. Either test is a few lines in the existing
  `driver_impl/cusolver/svd` test module.

---

## Prior findings re-evaluated (checked this pass)

| ID | verdict | evidence at HEAD `b5680199` |
|---|---|---|
| R-1 | FIXED_CORRECT | `linalg/func_impl/det.rs:38-75` uses one `StackLayout` for `a` and a `StackLayout::new(out.layout(), 0, order)` for the batch output, writes `stack_slice_at_mut(...).assign_f(...)` per slice, and `slogdet` mirrors it; `tests/entry_develop/test_linalg_entries.rs` `test_det_nd_batch_axes`/`test_slogdet_nd_batch_axes` cover `[2,3]` batches on both default orders with the flat-buffer index formula |
| R-2 | FIXED_CORRECT (guard gap F3) | `build.rs:57-110` resolves `CUDARC_CUDA_VERSION` → explicit feature (mirroring cudarc 0.19.10 `build.rs`'s `detect_version_from_env`/`detect_version_from_feature` precedence, highest pin first) → docs fallback → `nvcc --version`; `parse_cudarc_version` accepts all 19 `{major}0{minor}0` spellings (checked by python against the list, including `12000`/`13000`) |
| R-3 | FIXED_CORRECT | `rstsr/Cargo.toml` default = weak `rstsr-cuda?/cuda-version-from-build-system`; an explicit `cuda-XXXXX` still wins in cudarc's own build (env var and explicit pin at once do not duplicate `CUDA_VERSION` because `cuda-version-from-build-system` only runs when no pin/env is present — read cudarc `build.rs:104-125,150-175`) |
| R-4 | FIXED_CORRECT | `rstsr-blas-traits/src/util/util_eig.rs` compact extent `(n-1)*ldv+n`, `assert!(n == 0 \|\| ldv >= n)`, compact fixture sized 11 for (n=3, ldv=4) |
| R-5 | FIXED_CORRECT | `linalg/lapack_svd/gesvd.rs` reports the routine's info on `s`, then `u`/`vt` (not `a`); zero-size branch returns `eye_f((u0,u1,0isize,order))`; `superb` zero-filled |
| R-6 | FIXED_CORRECT | `linalg/poison.rs::with_slice_index` is a thread-local + `Restore` Drop guard (nesting-safe, restores the previous index); det/inv/lu/lu_factor/ldl/lu_solve/solve_general/solve_symmetric now use it (`solve_stack_enumerated_f` in the general/symmetric entries) |
| R-10 | FIXED_CORRECT | `cusolver_wrap/x_symbol.rs` gates every probe on `cfg!(cusolver_x_symbols)` before the `OnceLock` per-symbol cache; a missing symbol is a false probe (route falls back or `UnImplemented`), never a panic |
| R-11 | FIXED_CORRECT | `driver_impl/cusolver/solve/getri.rs`: identity from `eye_f((n, device))` (`fn identity`), the `getrs` solve and the `[1,lda] → [1,n]` relayout both use it, so no host-side identity buffer |
| R-12 | FIXED_INCOMPLETE | input bound correctly re-widened to `T: CudaDType`, but the pair is still not cast-constrained: see F1 (runtime kernel-compile failure for complex input; complex accumulator rejected) |
| R-14 | FIXED_CORRECT | the doc claims reviewed at HEAD match behaviour: `matrix_power` now serves complex (`linalg/func_impl/matrix_power.rs:32-131`, `blas_impl_matrix_power_f` with `CudaBlasFloat`); `var`/`std` doc table says `T::Real` (`reduce_ops.rs:1-25`); `layout.rs:110-118` says write-back is skipped on the rule's failure (`NegativeOnly` for sytrf), which is what `unpack_c2r` does |
| R-16 | FIXED_CORRECT | same file as R-10: `indefinite_available(hermitian)`/`hermitian_solve_available()` short-circuit `legacy` and the cfg before resolving, so `xhetrf` is not probed on a toolkit that cannot have it, and `sysv.rs` maps absence to `UnImplemented` |
| R-20 | FIXED_CORRECT | `cusolver_wrap/x_routine.rs:90-130`: one `# Safety` block on `factorize_indefinite`; the duplicated comments are gone |
| R-21 | FIXED_CORRECT | pointer selection is computed once per `_work` arm and passed to the single FFI call (`xgetrf.rs`, `xgeqrf.rs`, `xpotrf.rs`, `xsyevd.rs`, `xgesvd.rs`, `xgesv.rs`); no per-branch recomputation |
| R-22 | FIXED_CORRECT | `driver_impl/cusolver/solve/gesv.rs:41-52` checks `lda >= n` and `ldb >= nrhs` before any launch and for both orders; the RowMajor arm packs A, factors, and for `nrhs == 0` still unpacks A only (`unpack` after `xgetrf`) with the zero-RHS tests in the file; `sysv.rs` reports the solve on `b` and skips the solve for `nrhs == 0` (`zero_right_hand_sides_factor_only`) |
| R-23 | FIXED_CORRECT | i64 pivots from the X entries are narrowed only at the builder through `astype`/`assign_f` (`sytrf.rs`, `gesv.rs`), and the compare tests pass through the same conversion |
| R-24 | FIXED_CORRECT | `cusolver_wrap/route.rs`: unknown `RSTSR_CUDA_CUSOLVER_ROUTE` value warns once and falls back to `Auto`; `None`/empty are silent Auto |
| R-25 | FIXED_CORRECT (implementation; premise U1) | `XWorkspace` (`x_routine.rs:45-77`) is `CudaBuffer<u8>` + `PinnedBuffer<u64>` with the queried byte sizes passed through (`host_words = host_bytes.max(1).div_ceil(8)`); used by xgetrf/xpotrf/xgeqrf/xsyevd/xgesvd and `factorize_indefinite`; the device workspace's drop is stream-ordered/synchronizing through cudarc. The host side's drop safety depends on the unverified "call blocks" claim (U1) |
| R-26 | FIXED_CORRECT | the query policy is consistent in all five X drivers: row-major queries with `null` operands and the packed tight lds (`m.max(1)`/`n.max(1)`), col-major with the live caller pointer and the caller lds; the `_work` arms use exactly those lds; `x_routine.rs` `workspace_query_is_pointer_independent` pins caller/odd-offset/null equality for getrf/potrf/geqrf/syevd/gesvd |
| R-29 | FIXED_CORRECT | `rstsr-linalg-traits/src/faer_impl/batch.rs::split_inner` delegates to `stack_split_layout`; the `inner_ndim == 0` rule is shared |
| R-32 | FIXED_CORRECT | `kernels/pivots.rs:601-631`: real sign is `(d>0)?1:(d<0)?-1:(d==0)?0:(d-d)` (NaN stays NaN), complex is `(mag==0)?0:(d/mag)`; unit test `slogdet_sign_of_a_nan_diagonal_is_nan` asserts NaN for sign/log|det|/det |
| R-33 | FIXED_CORRECT (spot-check) | zero-size/empty paths re-checked only where touched by the fix: `gesvd` zero-size `eye_f` output, `gesv`/`sysv` `nrhs == 0`, `matrix_power` `(0,0)`/empty batch; no divergence found in those |
| F-1 | FIXED_CORRECT | the fixed-point chain is `[GemmDriver::Cublas, GemmDriver::CublasEx]` with no tiled/naive fallback (`matmul/drivers/mod.rs:406-410`, `doc.md:405`), `check_fixedpoint_mantissa` runs in `dispatch()` before any driver, `cublas_ex.rs::gemm_ex_unchecked` passes `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` only under the cfg (else `None`), and `tests/entry_develop/test_matmul_modes.rs` pins both the emitted error and the 1e-9 tolerance. The only residue is the stale doc table (F2) |

Not re-evaluated by this pass (owned/covered by the other round-2 reviewers, and I did not
read their files): R-7, R-8, R-9, R-13, R-15, R-17, R-18, R-19, R-27, R-28, R-30, R-31.
I also did not re-read the full statement-parity matrix (`tests/entry_develop/test_statement_parity.rs`)
beyond the rows touched by F2's chain.

## New findings

| ID | severity | category | confidence | summary |
|---|---|---|---|---|
| F1 | low | spec | likely | `_dtype` reduction bounds do not encode the element→accumulator cast: complex input + real accumulator compiles and fails in NVRTC; complex accumulator (CPU-supported) is rejected on CUDA |
| F2 | low | docs | confirmed | `candidates()` doc table still lists `cuBLAS, tiled, naive` for `EmulatedFixedPoint`, contradicting the code, `doc.md`, and F-1's ruling |
| F3 | low | tests | confirmed | the `build.rs` `CUDARC_CUDA_VERSION` parser tests are never executed by any cargo/CI gate; R-2/R-3's regression guard is inert |

## Checked, no finding

- `parse_cudarc_version` for **all** `SUPPORTED_CUDA_VERSIONS` spellings including minor-0
  (`12000`, `13000`, `13040`, `11040`): correct (python simulation of the
  `strip_suffix`/`split_once` logic — the minor-0 values are *not* rejected).
- cudarc-version precedence: `CUDARC_CUDA_VERSION` → explicit `cuda-XXXXX` (highest wins) →
  build system; the `docs`-feature `(12,6)` fallback is unreachable when the docs feature
  also pins `cuda-12060`, as the comment says. No duplicate-`CUDA_VERSION`-const break for
  the facade's weak default (`cudarc` only emits one version feature per build).
- `relayout2d` grid cap (`kernels/transpose.rs:52-140`): `nrow <= 65535*32` is asserted with
  `InvalidLayout`, `grid.x` is bounded by the column count, offsets/strides are the caller's
  own layout values, `pack_r2c`'s scratch size `lda_t * ncol.max(1)` covers the largest
  stride index, `nrow == 0` returns before the launch; no truncation or overflow path.
- `pack_r2c`/`unpack_c2r` write-back gate: the kernel reads the info slot on the device
  (`negative_only` for `NegativeOnly`), matching the CPU thunks' early return; `unpack` is
  passed `a.layout().offset()` and the caller strides, and every `_work` arm asserts the
  row-major `ld` it then repacks.
- `matrix_power`'s exponentiation-by-squaring loop (`func_impl/matrix_power.rs:38-84`):
  manually traced e = 2..=8 (all set-bit combinations), the `unreachable!` at e >= 4 is not
  reachable, n = 0 / n = 1 / negative-n paths and the in-place rule are consistent with the
  CPU entry (`clone_to_mut` for the work-buffer case).
- `DESTRUCTIVE_FAIL_IS_NAN` guard (`blas_tests_impl/linalg_func/func_{f64,c64}/mod.rs:5`,
  CUDA `tests/linalg_func/func_{f64,c64}/mod.rs:5`): the shared bodies only *suppress* the
  CPU-specific "factors are overwritten" assertion on CUDA (`matrix_power.rs:282`,
  `ldl.rs:195`), they do not suppress any numerical assertion; the CUDA side is not weaker.
- `XWorkspace` use sites: all six X tiers (`xgetrf`, `xpotrf`, `xgeqrf`, `xsyevd`, `xgesvd`,
  `factorize_indefinite`, plus `xsytrs`/`xhetrs`) take the workspace from the same type and
  pass the queried unfloored byte counts; no leftover pageable `Vec` host workspace.
- `gesv`/`getri`/`sysv` row-major bridges: the identity/scratch operands are device tensors
  (`eye_f`, `output_scratch`), the pack/unpack pair use the same lds the query/`_work` arms
  use, and the `lda`/`ldb` checks now precede every call.
- `slogdet` complex sign branch: `rstsr_cabs`/`rstsr_rexp` substitutions and `d / mag`
  follow the type-expression mechanism the same file uses for the real branch; the complex
  `det` is `sgn * exp(acc)`, matching the CPU's `sign * exp(logabsdet)` (the c64 linalg test
  corpus passes it per the lead's gate; I did not run it).
- The `rt::linalg` entry docs added by the fix commits do not reference plan/task ids or
  local paths (AGENTS.local.md's "no local paths in tracked code" rule) — the new
  `rstsr-agents/skills/*` text cited above is the only doc content I flagged (U1).

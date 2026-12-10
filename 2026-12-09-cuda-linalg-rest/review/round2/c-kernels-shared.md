# C — kernels / shared tier (round 2)

| item | value |
|---|---|
| reviewer | `c-kernels-shared` |
| repo / HEAD | `/scratch/rstsr_pack/rstsr` @ `b5680199` (fixed point `9d01ef62`; fix commits `f45a94ee`, `d079abcf`, `0735ccd4`, `c47defa3`, `b5680199`) |
| scope | `crates-device/rstsr-cuda/src/kernels/**`, `src/linalg/pivots.rs`, `src/reduce_ops.rs`, `src/matmul/**`, `src/pinned/**`, `src/conversion.rs`, `src/flags.rs`, `src/kernel.rs`; CPU side `rstsr-linalg-traits/src/{stack.rs,faer_impl/batch.rs,ref_impl_blas.rs}`, `rstsr-core/src/{storage,device_cpu_serial,device_faer}/conversion.rs`, `rstsr-blas-traits/device_impl/conversion.rs`, `rstsr-native-impl/src/cpu_serial/transpose.rs` |
| assigned priors | R-9, R-12, R-15, R-28, R-29, R-30, R-31, R-32 (round 1), F-1 (post-review fixed point, implemented in `d079abcf`) |
| method | static analysis at HEAD (`read`/`grep`/`git diff`/`git show`), plus out-of-tree primary sources: the installed CUDA 13.4 headers (`/usr/local/cuda-13.4/include/{cublas_api.h,library_types.h,cublasLt.h}`), `cudarc` 0.19.10 (the version in `Cargo.lock`), and the NVIDIA `CUDALibrarySamples` checkout. No cargo/GPU (lead runs the gates), no python needed. |

**Summary.** All nine assigned priors hold as fixes at HEAD, with two residuals that are new
findings: R-9's claimed large-shape complex coverage is only partially there (split and warp
combine never execute — residual recorded in its row, not counted as a defect), and F-1's mode
guarantee is not enforced by the code because cuBLAS's emulation *strategy* is left at its
default (`C1`). No fix-induced regression was found in the assigned scope: the fix pass
(`0735ccd4`) is a coherent, conservative repair, and the two post-review commits
(`d079abcf` F-1, `c47defa3`/`b5680199` R-25/R-26) are reviewed below at the points that touch
this scope.

## Prior findings re-evaluated

| prior | verdict | evidence at HEAD `b5680199` |
|---|---|---|
| R-9 (no large complex reduction shape; `zip` length) | **FIXED_INCOMPLETE** | The two mechanical halves are fixed: the `zip` loops now assert equal lengths first (`tests/entry_develop/test_reduce_complex.rs:77,83,89,132,140,238`) and both combine templates are rendered by the token test (`kernels/reduce_unary.rs:866-876`). Executed coverage is partial: stage-2 (`LANES > 32`) runs — `[8,8]` gives lanes 64, `[64,64]` gives lanes 256 (`test_reduce_complex.rs:185-210,212-232`) — and U4 runs for `[64,64]` (chunk 4096 ≥ 4·lanes 1024, `kernels/reduce_unary.rs:559`). **But split and warp combine never run for a complex type**: `choose_split` refuses when `n_contract < 4·BLOCK || n_contract·n_out < 1<<20 || groups >= 512` (`kernels/reduce_plan.rs:297-302`), and both new shapes are below the work gate — `[64,64]` reduce-all: 4096·1; `[4096,8]` axis 0: 4096·8 = 32 768 — so `split = 1` and `combine_geometry` (`n_out <= 8 && split > 32`, `reduce_unary.rs:509-516`) never picks a combine. The test's own comments (`test_reduce_complex.rs:201` "4096 contracted elements: split plus the U4 unroll" and `:227` "eight outputs … the warp combine") assert precisely the two things the plan arithmetic refuses. The split partial-store branch is compiled inside the normal module (so codegen is not the risk there) but never executed for a complex type; the two **combine modules are separate NVRTC modules** (`reduce_unary.rs:414-467`) whose complex instantiation uses `RSTSR_SHFL_COMPLEX`/`rstsr_cshfl_down` and is never compiled at all. Residual test gap (new, not a defect): `[1024,1024] c64` reduce-all → lanes 256, split 512, chunk 2048 (U4), warp combine; `[2048,1024] c64` axis 0 → lanes 1, split 128, chunk 16, serial combine. |
| R-12 (`_dtype` rows narrowed the operand bound to `CudaReal`) | **FIXED_CORRECT** | Bounds are back to what the fixed point had: `T: CudaDType` with the output side narrowed, at `src/reduce_ops.rs:374-375` (sum), `:394-395` (prod), `:414-415` (mean), and `:655,659` (var/std); the fix diff is the literal narrowing reverted, and the doc comments were rewritten (`:362-369`, `:537-550`). The reason the narrowing was wrong stands and is now documented correctly: `(double)bool`/`(double)__half` are valid CUDA C++ (the kernels load the element as `@TIN@` and cast to the accumulator at `kernels/reduce_unary.rs:238`, `kernels/reduce_pair.rs:183-194`). No runtime regression test cell was added for a bool/half *operand* with a real accumulator (`tests/entry_develop/test_kernels.rs:1052-1083` covers `f32 → f64` only), but a compile-time regression is what R-12 was, and the compile is restored. The residual castability hole (complex operand → real accumulator compiles, then fails in NVRTC) is pre-existing on `9d01ef62`, not introduced by this fix: it is filed as `F1` in `f-fresh-eyes.md` (with the same reading of the kernel cast) and is not re-reported here; the comment at `reduce_ops.rs:365-367` ("`T` may be any CUDA scalar the kernel can read") is the one sentence that overstates the contract. |
| R-15 (`relayout2d` grid cap + false "every LAPACK operand is square") | **FIXED_CORRECT** | The false claim is gone and the real constraint is stated: `kernels/transpose.rs:59-64` now says the row count is capped by `65535 · 32`, that a taller operand (the bridge serves the general-class `getrf`/`geqrf`/`gesvd`) is refused with `InvalidLayout`, and the clean refusal is the existing `rstsr_assert!` at `:84-92` (zero-size early return at `:81`). The cap itself is unchanged and is an accepted limit (a clean error, not a truncation); the refusal test `relayout2d_refuses_a_tall_block` (`:268-278`) predates the fix at `c173480d`, so the new work is the doc sentence. Bookkeeping note: the aggregate's fix-table row for R-15 (`LEAD-AGGREGATE.md:528`) describes a *different* change ("zero-filled col-major helpers documented as row-major storage; tests avoid `.c()`"), which is not this fix. |
| R-28 (`DeviceChangeAPI` rationale claimed projection reachability) | **FIXED_CORRECT** | `rstsr-core/src/storage/conversion.rs:3-9` now states the true reason (the trait's `R: DataAPI<Data = Self::Raw>` already forces the buffer type; the projection keeps each impl spelled against the trait) and the impls carry the projection form (`R: DataCloneAPI<Data = <Self as DeviceRawAPI<T>>::Raw>`): `rstsr-blas-traits/device_impl/conversion.rs`, `rstsr-core/src/device_cpu_serial/conversion.rs`, `rstsr-core/src/device_faer/conversion.rs`, `crates-device/rstsr-cuda/src/{conversion,pinned/conversion}.rs`. The fix is a doc rewrite; the impls were already correct. |
| R-29 (faer `split_inner` twin missing the `inner_ndim == 0` guard) | **FIXED_CORRECT** | `rstsr-linalg-traits/src/faer_impl/batch.rs:47-51` now delegates to `crate::stack::stack_split_layout`, and the guard plus its test exist in `rstsr-linalg-traits/src/stack.rs:48-50` (`RowMajor if inner_ndim == 0 => layout.dim_split_at(ndim as isize)`, comment "`-0` would split at the front") — the test `no_inner_axes_is_all_batch` predates the fix, so the delegation is what closes the twin divergence. |
| R-30 (pivot kit: no i64 instantiation, six helpers untested) | **FIXED_CORRECT** | `impl PivotWidth for i64` is now instantiated: the new test `the_kit_helpers_match_the_cpu_on_i32_and_i64` (`linalg/pivots.rs:384-437`) runs `ipiv_to_zero_based`, `lu_permutation` and `slogdet` on i64 pivots against the CPU (`lu_ipiv_to_perm`, `lu_perm_to_ipiv`), plus `ipiv_to_one_based`, `perm_to_ipiv` and `lu_pl_into` (`:390-410`); the LDL helpers are validated through the split wrapper (below). The original finding asked for all six helpers, a stack and both widths; the fix covers both widths and 3 helpers directly, and `ldl_sanitize`/`ldl_interchange`/`ldl_perm_invert` indirectly — `ldl_split` calls the sanitize/interchange/perm-invert kernels in its body (`:107-140`), and `the_ldl_split_matches_the_cpu_factor_expansion` (`:200-296`) checks the resulting `lu`/`d`/`perm` against `A = lu·d·luᵀ` on one-based interchanges, a 2×2 block and the Hermitian mirror. No stack fixture at kit level; the stacked `ldl` entry tests exercise the per-slice path. Substance (i64 instantiation + helper agreement) is closed. |
| R-31 (`ldl_sanitize` clamps a malformed pivot where the CPU raises) | **FIXED_CORRECT** | The divergence is now declared where a reader meets it: `linalg/func_impl/ldl.rs:33-36` states that a malformed `ipiv` is clamped on the device (the CPU would raise `InvalidValue`) and why; the kernel comments mark the same (`kernels/pivots.rs:140-148` "a malformed index is clamped (the CPU raises)"). The clamp is in-bounds (`p >= n → p = 0`, 1×1 branch `:142`, 2×2 branch `:156`) and a `p = 0` swap is a no-op, so the sanitizer cannot write out of bounds; `pivots = -1` marks the unpaired/missing-partner cases (`:152,161,171`) without changing the `perm`/`swap` extents. Conforming `?sytrf`/`?hetrf` pivots are unaffected (the kit agreement test above). |
| R-32 (real `slogdet` sign collapsed NaN to the singular 0) | **FIXED_CORRECT** | `kernels/pivots.rs:619-625` now yields `((d > 0) ? 1 : ((d < 0) ? -1 : ((d == 0) ? zero : (d - d))))`: NaN → NaN, +0/−0 → 0, +∞/−∞ → ±1, which is exactly the CPU's `ext_sign` (`rstsr-dtype-traits/src/ext_num.rs`) and therefore exactly the `diag_vals.sign().prod()` of `ref_impl_slogdet_f` (`rstsr-linalg-traits/src/ref_impl_blas.rs:1944-1971`). The complex branch (`d / mag`, `mag == 0 → zero`) already matched. Test `slogdet_sign_of_a_nan_diagonal_is_nan` (`kernels/pivots.rs:655-686`) pins the kernel function for real f64. Bookkeeping: the aggregate says "unit test covers serial and stack paths" — the new test calls `slogdet_from_factors` directly (the shared kernel function both tiers use, `ref_impl_blas.rs:426,453`), not the stacked entry, so there is no stacked NaN cell; the sign is computed in one place, so the kernel test is the meaningful coverage. |
| F-1 (`EmulatedFixedPoint` was over-generalized; `cublasGemmEx` never used) | **FIXED_CORRECT** (mode enforcement residuals `C1`, `C2`) | The chain is `[GemmDriver::Cublas, GemmDriver::CublasEx]` (`matmul/drivers/mod.rs:407-409`), Lt declines explicitly (`cublas_lt.rs:397-410`, guarded so it cannot be re-enabled by the candidates table) and the candidate table no longer contains tiled/naive for this plan; `ComputeType64F::gemm_ex()` returns `Some(CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT)` only under `cfg(cublas_fixedpoint_math)` (`mode.rs:117-135`), so pre-13 builds decline and, with no reference fallback, error; `check_fixedpoint_mantissa` runs in `dispatch` before any driver (`drivers/mod.rs:440-450,452-460`); `syrk` declines via its `Ask` path, so the symmetric form falls through to the gemm; the classic route's math mode is set/restored even if the call fails (`cublas_wrap/math.rs:67-105`). The fix's own timing (7.53–7.60 ms classic, 7.57–7.87 ms Ex at 2048³, vs ~50 ms native) demonstrates that both routes do emulate on this GPU. The two residuals are that the *strategy* that makes emulation happen is not set by the crate (`C1`, medium) and that the test that "pins" the mode cannot see the difference (`C2`, low); neither is a regression of the fix, both are gaps the fix's own doc admits in weaker form ("the cfg gate is the binding, not a per-GPU guarantee", `doc.md:400-403`). |

## New findings

### C1 — `EmulatedFixedPoint` never sets cuBLAS's emulation strategy: the library may silently run native FP64
- file:line (HEAD b5680199): `crates-device/rstsr-cuda/src/matmul/drivers/cublas.rs:252-263` (`ask_64f`), `crates-device/rstsr-cuda/src/cublas_wrap/math.rs:67-105` (`with_math_mode`), `crates-device/rstsr-cuda/src/matmul/drivers/cublas_ex.rs:193-204` (Ex passes `math = None`), `crates-device/rstsr-cuda/src/matmul/mode.rs:51-56`, `crates-device/rstsr-cuda/src/matmul/doc.md:374-380,396-406`
- category: spec
- severity: medium
- confidence: confirmed (read; primary sources below — behaviour not reproduced, no GPU here)
- prior: F-1 (FIXED_CORRECT) — residual of the "no native fallback" ruling
- evidence: the classic driver maps the mode to a math mode only —
  `ask_64f`: `ComputeType64F::EmulatedFixedPoint => { check_fixedpoint_mantissa(...)?; Ask::Math(MathMode::Fp64EmulatedFixedPoint) }`
  (`cublas.rs:255-260`); `with_math_mode` saves/sets/restores only `cublasSetMathMode`
  (`math.rs:67-105`); the Ex driver passes the compute type as an argument with
  `with_math_mode(blas, None, ...)` ("the compute type is an argument here: no math mode, the
  lock only", `cublas_ex.rs:197-203`). `grep -rn "EmulationStrategy\|emulation_strategy"
  crates-device/rstsr-cuda/src` is empty at HEAD, although `cudarc` 0.19.10 binds the entry
  (`cudarc-0.19.10/src/cublas/sys/mod.rs:4380` `cublasGetEmulationStrategy`, `:5430`
  `cublasSetEmulationStrategy`, enum at `:93`) and the crate's locked cudarc is 0.19.10
  (`Cargo.lock:309-310`). The CUDA 13.4 header is explicit that the default is *not* eager
  (`/usr/local/cuda-13.4/include/cublas_api.h:219-233`, "Enum for specifying how to leverage
  emulated algorithms"):
  - `CUBLAS_EMULATION_STRATEGY_DEFAULT = 0`: "For emulated computations, this is equivalent to
    `CUBLAS_EMULATION_STRATEGY_PERFORMANT` unless the `CUBLAS_EMULATION_STRATEGY` environment
    variable is set.";
  - `CUBLAS_EMULATION_STRATEGY_PERFORMANT = 1`: "tells cuBLAS to use emulation **when it provides
    a performance benefit**";
  - `CUBLAS_EMULATION_STRATEGY_EAGER = 2`: "tells cuBLAS to use emulation **whenever possible**".
  NVIDIA's own samples for this exact mode set the strategy: after
  `cublasSetMathMode(cublasH, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH)` they call
  `cublasSetEmulationStrategy(cublasH, CUBLAS_EMULATION_STRATEGY_EAGER)` under the comment "Run
  emulation whenever possible"
  (`~/Git-Others/CUDALibrarySamples/cuBLAS/Emulation/dgemm_fixed/cublas_dgemm_fixed_example.cu:126-133`,
  `gemmEx_fixed/...:126-141`, `zgemm_fixed/...:130-138`); the sample comment at `dgemm_fixed:36-40`
  documents `PERFORMANT` as "heuristics to pick between emulation and native algorithms". The
  crate promises the opposite of a heuristic: `mode.rs:51-56` "Emulate the `f64` product in fixed
  point … No reference fallback: native FP64 is a different arithmetic"; `doc.md:405-406` "the
  fixed-point emulation is the exception to the reference fallback: its chain is the two cuBLAS
  entries, so an unavailable mode errors instead of running native FP64".
- why wrong / impact: the F-1 fix removed every *crate-side* native fallback (Lt, tiled, naive)
  but not the *library-side* one: with the strategy left at DEFAULT, cuBLAS itself decides per
  call/shape/GPU — and per the environment variable — whether to emulate or run native. The mode
  is therefore only "asks for" fixed-point; the measured 7.5 ms at 2048³ proves this GPU's
  heuristic chose emulation for that one problem, not that the crate enforces the mode. On a part
  where native FP64 is fast enough (or a shape where the emulation overhead is not amortized, or
  a process with `CUBLAS_EMULATION_STRATEGY=performant`), the user gets native f64 arithmetic
  from a mode that documents "native FP64 is a different arithmetic" — the same silent
  substitution class F-1 removed for cuBLASLt, one layer lower, and with no error and no trace
  line (`trace_matmul` prints the mode, not the path cuBLAS took). The doc sentence
  `doc.md:400-403` ("a future GPU whose Ex route does not emulate would need the same probe before
  it can be trusted") states the residual risk but leaves it as a maintenance obligation even
  though the enforcement knob is already bound and used by NVIDIA's samples.
- fix (if warranted): when the plan's 64F compute type is `EmulatedFixedPoint`, also save/set/
  restore the handle's emulation strategy to `CUBLAS_EMULATION_STRATEGY_EAGER` around the call,
  the same way the math mode is handled. Concretely: extend the handle-configuration helper in
  `cublas_wrap/math.rs` with an `emulate: bool` (or an `Option<EmulationStrategy>`) next to
  `math`, save the previous value with `cublasGetEmulationStrategy`, set EAGER before the call,
  restore after it (and raise if the restore fails, mirroring `math.rs:86-104`); gate with
  `cfg(cublas_fixedpoint_math)` (cudarc binds the setter for `cuda-12090+`, the crate's 13000 gate
  is the stricter one, so it exists wherever the mode exists). Pass `Some(EAGER)` from the
  classic path (`math == Some(Fp64EmulatedFixedPoint)`) and from the Ex path, which currently
  passes `None` and already matches on `CublasPlan::F64(ComputeType64F::EmulatedFixedPoint)` in
  `cublas_ex::run`/`typed`. If EAGER is deliberately not wanted (e.g. for benchmark parity), then
  soften `mode.rs`/`doc.md` to "requests emulation; the library's PERFORMANT heuristic — the
  default — may still choose native, and `CUBLAS_EMULATION_STRATEGY` overrides it", and document
  the env var; today neither the crate nor its docs mention it.
- verify: on the GPU runner, (a) a test-only readback: after C1's fix, call
  `cublasGetEmulationStrategy` inside the fixedpoint call (or wrap `with_math_mode` in a
  `cfg(test)` hook) and assert `EAGER`; (b) the behavioural probe: `CUBLAS_EMULATION_STRATEGY=
  performant` in the environment, then time a forced-classic fixedpoint 2048³ call — if it
  collapses from ~7.5 ms to ~50 ms on a strong-FP64 part, the heuristic really is what selects
  native. Note the existing 1e-9 test cannot see the difference (C2).

### C2 — the fixed-point regression test cannot distinguish emulated from native FP64
- file:line (HEAD b5680199): `crates-device/rstsr-cuda/tests/entry_develop/test_matmul_modes.rs:190-212`
  (`modes_64f`'s fixedpoint block at `:196-198`, the Lt-only error at `:205-206`),
  `:289-323` (`cublas_batched_and_transposed`), `crates-device/rstsr-cuda/src/matmul/drivers/cublas_ex.rs:64-83`
  (the strided-batched `cublasGemmStridedBatchedEx` branch), `crates-device/rstsr-cuda/src/matmul/doc.md:396-403`
- category: tests
- severity: low
- confidence: confirmed (read; the numerical argument is arithmetic on the fix's own measurements)
- prior: F-1 (FIXED_CORRECT) — test-side residual
- evidence: the only assertion on the mode's *arithmetic* is
  `check_f64(&classic, "fixed point, cublas", m, k, n, 1e-9)` (and the same for `cublasEx` and the
  chain, `test_matmul_modes.rs:196-198`), where `check_f64` compares the device product against
  the CPU f64 product and asserts `max rel err <= tol` (`:112-125`). Both candidate behaviours are
  far below that bound: native device f64 GEMM differs from the CPU product by ordinary summation
  order error (~1e-16), and the emulated path's measured error is 3.8e-15 (the classic math mode
  in `LEAD-AGGREGATE.md:486-492`; the test file's own header, `:4-8`, says the tolerance was "set
  from" the printed measurement). The pre-fix failure of F-1 is exactly a route that accepts the
  compute type and returns **exact native FP64** (`LEAD-AGGREGATE.md:486-492`) — that would pass
  `err <= 1e-9` identically. Only the Lt forced-only case asserts a decline (`:205-206`), and
  only by error text. There is also no fixedpoint cell in `cublas_batched_and_transposed`
  (`:289-323` builds its devices with `trace_matmul` only, no `compute_type_64f`), so the
  `cublasGemmStridedBatchedEx` branch (`cublas_ex.rs:64-83`) never sees compute type 79, nor do
  the transposed/broadcast argument paths.
- why wrong / impact: this test is the regression gate for the F-1 class ("a candidate accepts
  the type but runs native"), and it cannot fail for it — the fix's evidence is a temporary timing
  probe run recorded in the aggregate, not a suite assertion. It equally cannot catch `C1` (a native fallback chosen by
  cuBLAS's PERFORMANT heuristic), so the mode's whole promise is untested in the suite;
  `doc.md:396-403`'s measured 2.3 TF/s row rests on a probe, not on the test.
- fix (if warranted): (a) add one fixedpoint cell to `cublas_batched_and_transposed` (forced
  `CUBLAS_EX`, `compute_type_64f = EmulatedFixedPoint`, same tolerance style) — that at least
  executes the batched/transposed emulation branch the suite never reaches; (b) for the native
  fallback itself, the portable check is not a tolerance: assert the strategy is `EAGER` at
  launch through a test-only readback (see C1), and/or keep a `#[ignore]`d timing band (7.5 ms
  vs ~50 ms at 2048³ is a 7× gap, machine-shaped but decisive on this GPU); (c) reword
  `doc.md:396-403` to say the row is a probe at the fix head, not a suite assertion.
- verify: run the proposed batched cell on the CUDA gate; inject a native fallback (temporarily
  make `gemm_ex` return `Some(CUBLAS_COMPUTE_64F)`) and check that the strengthened test fails while the
  current one passes.

## Checked, no finding

- **X pinned host workspace lifetime** (`cudarc`/cusolver X entries): I reached the same
  conclusion as `f-fresh-eyes.md` U1 (`f-fresh-eyes.md:186-232`) and `lead/lead-notes.md`
  LEAD-3: `XWorkspace` (`cusolver_wrap/x_routine.rs:45-88`) never records its `PinnedBuffer`
  event and `PinnedBuffer::drop` (`pinned/buffer.rs:235-243`) synchronizes only that (never
  recorded) event before `cuMemFreeHost`, while the X call is only *believed* to block the host.
  The extra corroboration I can add: Eigen's cuSOLVER backend drains the stream before freeing or
  growing its `bufferOnHost` workspaces precisely because "the enqueued routine may read
  [bufferOnHost] until it retires" (GitLab MR 2759, `unsupported/Eigen/src/GPU/GpuContext.h`);
  at HEAD `cusolver_wrap/` and `driver_impl/cusolver/` contain no `synchronize`/`record_f`/`wait`
  at all, and the only pinned-free ordering available is the drop's own event wait. I keep it out
  of my new-findings list to avoid duplicating U1/LEAD-3 (and LEAD-3's point that
  `Xgetrf`/`Xpotrf`/`Xgeqrf` query zero host bytes narrows the exposure to the eigh/gesvd-shaped
  routines); if it is reopened, the cheap fix is exactly U1's: `workspace.host.record_f(stream)`
  after the call, or a stream drain before drop.
- **`PinnedBuffer` API/soundness**: `Send`/`Sync` impls carry the right `T: Send`/`T: Sync` bounds
  (`buffer.rs:256-257`); the zero-byte case allocates a dangling aligned pointer and still creates
  the event (`:62-82`), `record`/`wait` are the only event users (`:117-131`), alignment is
  asserted to the CUDA requirement, and the ordering model documented in `pinned/mod.rs:13-18`
  matches the implementation (simultaneous cross-stream use excluded and documented). The one
  non-obvious point — `ptr()` does not synchronize (`:144-146`), the crate-internal callers either
  are host-side fills (`fill_host`/`copy_vec_into`, `:258-283`) or pass the raw pointer to
  cuSOLVER — is covered by the U1 item above.
- **`DeviceChangeAPI` fixed-point behaviour** (R-28 scope): the conversions resolve to the same
  buffers as before the refactor (round-1 S2 verified the projections to the concrete types; the
  bounds changed back then, not in the fix pass); no fix-pass change here.
- **`stack_split_layout`** (R-29 scope): `rstsr-linalg-traits/src/stack.rs:40-57` — the
  `inner_ndim == 0` guard and `ndim >= inner_ndim` assert are correct, the ColMajor arm swaps
  correctly, and the faer twin now delegates; `rstsr-linalg-traits/src/faer_impl/batch.rs:47-51`.
- **LDL/pivot kit equivalence** (R-30/R-31 scope): `lu_pl_into`'s expected `[3,4,1 / 1,0,0 /
  2,1,0]` matches the CPU's `lu_pl_into` on the transposed permutation; the sanitize clamp cannot
  write out of bounds (both clamp sites in `kernels/pivots.rs:142,156` re-bound `p` before any
  `swap[p]`/`pivots[...]` write, and the 2×2 partner index is range-checked at `:157-159`);
  `ldl_split`'s `pivots[j] == 2` pair test reads the sanitized array in the documented
  interpretation; `perm`/`swap`/`pivots` extents are exactly `n` each.
- **`relayout2d`** (R-15 scope): `MAX_TILES_Y = 65535` with `TILE` 32 gives the documented
  2 097 120-row cap; the assert is before any launch (`:84-92`), the zero-size return precedes it
  (`:81`), and the current callers (the row-major `getrf`/`geqrf`/`gesvd` bridges) cannot reach
  the cap with square tile multiples; no row-block loop exists and the refusal is the declared
  behaviour, so this stays an accepted limitation rather than a defect.
- **Reduce plan/geometry** (`kernels/reduce_plan.rs`, `reduce_unary.rs`): the split gate,
  `contracted_lanes`, `choose_lanes` and `combine_geometry` arithmetic matches their comments and
  the plan unit tests (`reduce_unary.rs:840-864`: `[4096,4096]` → lanes 256, split 512, chunk
  32 768); the unroll is `chunk >= 4·lanes`; the split combine is deterministic CTA order in the
  serial kernel and a warp-per-output in the warp kernel. Nothing in the plan disagrees with the
  complex reduction fixes; the coverage gap is filed under R-9 above.
- **Complex fold/accumulator support** (`kernels/reduce_unary.rs:161,172,238`,
  `kernels/reduce_pair.rs:183-194`, `kernels/rstsr_complex.cuh`, `kernel.rs` +12 lines):
  `rstsr_abs2`/`rstsr_cabs2`/`rstsr_re`/`rstsr_cdiv_count`/`rstsr_cshfl_down` exist with real
  overloads where needed; the real-overload additions in `kernel.rs` are valid CUDA C++ and are
  only reached from the complex-generation branches; the `var`/`std` `TOut = T::Real` path uses
  `rstsr_cabs2` (real output) consistently. The complex-operand/real-accumulator castability
  hole is `f-fresh-eyes.md` F1 (pre-existing, R-12 residual) — not re-reported.
- **cuBLAS mode plumbing other than C1** (F-1 scope): `check_fixedpoint_mantissa` is called in
  `dispatch` before the driver loop and also from `ask_64f`, so the error fires for forced
  drivers, the chain and the syrk path; Lt's decline is explicit and unreachable from the
  candidates table; `syrk` cannot answer the mode (it falls through to the gemm); the pre-13
  `None` compute type declines instead of silently using default math; `with_math_mode` restores
  the previous mode even when the product call fails (`math.rs:86-104`), and the handle lock is
  taken inside the helper so no other thread observes the mode.
- **`flags.rs` documentation** (compute modes): the resolution rules printed for
  `compute_type_32f/16f/64f` and `matmul_drivers` match `plan()`/`CudaMatMulMode`; complex
  f64 under `EmulatedFixedPoint` resolving to `Default` is documented ("Real `f64` only",
  `mode.rs:51`, `doc.md:376`) and is a crate-scope decision (cuBLAS 13.x itself has
  `zgemm` fixed-point emulation — `zgemm_fixed` sample — so this is a policy choice, not a
  library limit, and the docs do not claim otherwise).
- **`fixedpoint_mantissa_bits` wording**: the claim "cudarc 0.19 binds no entry" (`drivers/mod.rs:440-450`,
  `flags.rs:35-39`, `doc.md:381-383`, `mode.rs:55-56`) is materially correct for the supported
  routes — the handle-level setters exist in the CUDA header
  (`cublas_api.h:290-311` `cublasSetFixedPointEmulationMantissaControl` /
  `...MaxMantissaBitCount`, plus offset/pointer variants) but are not bound by cudarc, and the
  only bound carrier is the cuBLASLt emulation descriptor (`cudarc-0.19.10/src/cublaslt/sys/mod.rs:164-171`,
  `CUBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT = 3`; the repo's own B4 probe used
  it, `rstsr-improve-trajectory/2026-11-25-cuda-matmul-impl/src/probe_cublaslt_fixedpoint.rs:33-44`),
  whose route is deliberately not a candidate. Recorded as a future-work note only: if Lt
  emulation is ever re-measured into the table, the width is implementable without a cudarc bump,
  and the "binds no entry" sentence would then be wrong.
- **Poison kernel `InfoRule` plumbing** (`kernels/poison.rs`): the new
  `negative_only ? (v >= 0) : (v == 0)` predicate is the exact complement of the two rules the
  exit criteria carry, the slot write remains atomic-first-wins, and the NaN fill is unchanged;
  the rule is threaded from the entry, so a positive `info` under `NegativeOnly` is a valid
  result as documented.
- **`operand_slice`/`operand_slice_mut`** (`rstsr-native-impl/src/cpu_serial/transpose.rs:11-40`):
  the extent `(rows-1)·lda + cols` (0 for either dimension zero) is exactly a row-major
  `[rows, cols]` operand stored through `lda`; the tests (`:196-215`) pin the mid-buffer and
  empty cases, and the callers take the shape from the same layout they hand the bridge.
  Round-1 S2 reviewed the callers; no new issue.
- **`git` bookkeeping** (not code): the aggregate's fix table has two stale rows (R-9's coverage
  claim, R-15's description, both noted in the prior table above); these are record-keeping
  issues for the lead's merge, not branch defects.

# Lead aggregate — branch `261209/cuda-linalg-rest`

Fixed point: `main` = `9d01ef62` (merge-base). Review head: `c173480d` (29 commits).
Fix head: `f45a94ee` (review fixes, not pushed).
Repo: `/scratch/rstsr_pack/rstsr`. Inputs: `S1-driver-tier.md`, `S2-shared-tier.md`,
`S3-kernels-core-tests.md.notes.md`, `S3b-kernels-reductions-tests.md`, `S4-entry-layer.md`,
`lead/lead-notes.md`. All findings below were re-read at HEAD by the lead; where a sub-review's
evidence or severity changed on re-reading, the change is stated.

Severity scheme: **critical** = wrong results / UB / panic on valid input, or broken public
build; **high** = functional bug on a common path or an unmet core spec; **medium** = edge-case
bug, misleading / uninitialized output, or a test gap that hides bugs; **low** = stale doc /
comment, style, performance, latent. "Fix conf." = confidence that the proposed fix is correct
and complete (high / medium / low).

## Gates at the review head (from `lead/gates/`)

`cargo fmt --all -- --check` clean; `rstsr-linalg-traits --lib` 7, `rstsr-native-impl --lib` 3,
`rstsr-core --lib` 201 (+3 ignored), `rstsr-blas-traits` 29; `rstsr-cuda --lib` 209,
`entry_develop` 257, `entry_linalg_cuda` 202, `entry_row_cuda` 249; OpenBLAS linalg-func 405,
lapacke 405, driver_impl 132, entry_row 504, zero_size 29; clippy clean on the three CI lines with
`CUDARC_CUDA_VERSION=12060`. **Two failures**: L-1 (facade `cuda` build without the env var) and
L-2 (`--features cuda-12060` with nvcc 13.4). The gate suite is otherwise green, which is why the
findings below are mostly silent-path, policy and coverage items.

## Status after the fix commit

Review head `c173480d`; fix head `f45a94ee` (rstsr, not pushed). The two build failures in the
review-head gate list are resolved; the findings below stay as the review record. The F-1
fixed-point follow-up is implemented in the working tree, uncommitted (the user asked for the
implementation without a commit).

| ID | Status | Evidence |
|---|---|---|
| R-1 | **fixed** | `det`/`slogdet` write each per-slice value into the batch-shaped output through `StackLayout` + `stack_slice_at_mut`; shared f64/c64 `[2,3]` cells in both orders; `entry_linalg_cuda` 206, `entry_develop` 257, OpenBLAS linalg-func 409, all with `--test-threads=1`. |
| R-2 | **resolved (docs/UX)** | `rstsr`'s `default` carries the weak `rstsr-cuda?/cuda-version-from-build-system`; `cuda` is back to `dep:rstsr-cuda`; `cargo check -p rstsr --features cuda` without `CUDARC_CUDA_VERSION` passes; explicit pins still win; `--no-default-features` requires an explicit version by design. |
| R-3 | **fixed** | `build.rs` reads `CARGO_FEATURE_CUDA_<major>0<minor>0` after `CUDARC_CUDA_VERSION` and before the `nvcc` fallback, matching cudarc; `--features cuda-12060` with nvcc 13.4 checks clean; the direct-cudarc-feature caveat is documented. |
| F-1 | **fixed in the working tree** | `cublasGemmEx` emulates the 13.x compute type on the measured GeForce (7.5–7.6 ms at 2048³, about 2.3 TF/s; classic math mode the same), while cuBLASLt accepts it but does not emulate (B4: exact native FP64 at 0.34 TF/s). `gemm_ex` is `Some` under `cfg(cublas_fixedpoint_math)`, the chain is `[cublas, cublasEx]`, cuBLASLt is excluded and declines, the mantissa check is common to every driver, and Tiled/Naive are not a fallback; pre-13.0 returns `None` and errors. `entry_develop` 257, `entry_linalg_cuda` 206, and the `cuda-12060` path, all with `--test-threads=1`. |
| R-4..R-33 | **open** | unchanged by this fix; the review-head severity and confidence stand. |

## Priority table — critical / high / medium

| # | ID | Sev. | Category | Fix conf. | Finding | Where |
|---|---|---|---|---|---|---|
| 1 | R-1 | **critical** | correctness | high | `det`/`slogdet` silently transpose the per-slice results among batch slots on a **column-major** device with **≥2 batch axes**: the flat staging is in C order but `into_shape_f` reshapes in the device order (F). Repro: `[2,3]` batch gives `[1,21,41,11,31,51]` instead of `[1,11,21,31,41,51]`. No test uses a multi-axis batch for these two entries. | [det.rs:52](../../../rstsr/crates-device/rstsr-cuda/src/linalg/func_impl/det.rs#L52), [ref_impl_blas.rs:498](../../../rstsr/crates-device/rstsr-cuda/src/linalg/ref_impl_blas.rs#L498) |
| 2 | R-2 | **high** | build | high | The facade's `cuda` feature no longer builds without `CUDARC_CUDA_VERSION`: `cecdea3b` moved `cudarc/cuda-version-from-build-system` into `rstsr-cuda`'s `default`, while the workspace dependency is `default-features = false`. cudarc's build script panics "Must specify one of the following features". Regression vs `main`; every CI job sets the env var and hides it. | [rstsr/Cargo.toml:61](../../../rstsr/rstsr/Cargo.toml#L61), [workspace Cargo.toml:64](../../../rstsr/Cargo.toml#L64) |
| 3 | R-3 | **high** | build | high | The crate's own `cuda-XXXXX` features are invisible to `build.rs`: it reads `CARGO_FEATURE_DOCS`, `CUDARC_CUDA_VERSION`, then `nvcc` only. `cargo check -p rstsr-cuda --features cuda-12060` on nvcc 13.4 fails with `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH` not found; the reverse direction silently drops `cublas_math_mode`/`cutensor_bindings`. | [rstsr-cuda/Cargo.toml:60–85](../../../rstsr/crates-device/rstsr-cuda/Cargo.toml#L60), [build.rs:50](../../../rstsr/crates-device/rstsr-cuda/build.rs#L50) |
| 4 | R-4 | medium | correctness | high | `unpack_real_eigvecs` asserts `out.len() >= n*ldv`, but the new `operand_slice_mut` gives it the true extent `(n-1)*ldv + n`. Any direct `driver_geev`/`driver_ggev` call with a padded `ldvl > n` panics on valid input; builders pass tight `ldv == n` and are safe. | [util_eig.rs:36–38](../../../rstsr/rstsr-blas-traits/src/util/util_eig.rs#L36), [geev.rs:280](../../../rstsr/rstsr-blas-traits/driver_impl/lapack/eig/geev.rs#L280) |
| 5 | R-5 | medium | spec / correctness | high | `info` is not reported on every output: `gesvd` reports only the destroyed `a` (s/u/vt stay `empty_f`), `gesv` only `a` (b keeps the RHS), `geqrf` only `a` (tau). Entry-level consequence: `solve_general` on a singular matrix returns the input RHS as `x` under RowMajor (`[1,2]`), while its doc promises NaN-fill; under ColMajor it returns library garbage/NaN. | [gesvd.rs:171](../../../rstsr/crates-device/rstsr-cuda/src/linalg/lapack_svd/gesvd.rs#L171), [gesv.rs:109](../../../rstsr/crates-device/rstsr-cuda/src/linalg/lapack_solve/gesv.rs#L109), [geqrf.rs:86](../../../rstsr/crates-device/rstsr-cuda/src/linalg/lapack_qr/geqrf.rs#L86) |
| 6 | R-6 | medium | spec / diagnostics | high | The branch's new per-slice entries run their reporting builders bare, so they omit `with_slice_index`: only `cho_factor`, `cholesky`, `eigh`, `eigvalsh` set it. A failure in stack slice `k>0` is recorded and raised as `slice 0` for `det`/`slogdet`/`inv`/`lu`/`lu_factor`/`ldl`/`lu_solve`/`solve_general`/`solve_symmetric`/`matrix_power`. `doc.md` rationalizes the four-entry list with a false premise, and the statement ratchet strips the wrapper, so nothing catches it. | [det.rs:56](../../../rstsr/crates-device/rstsr-cuda/src/linalg/func_impl/det.rs#L56), [info.rs:89](../../../rstsr/crates-device/rstsr-cuda/src/linalg/info.rs#L89), [doc.md:269](../../../rstsr/crates-device/rstsr-cuda/src/linalg/doc.md#L269) |
| 7 | R-7 | medium | tests | medium | The statement-parity ratchet does not cover `src/linalg/ref_impl_blas.rs` (15 of 17 namesake bodies differ textually; re-reading found them semantically equivalent modulo declared substitutions, so the risk is **coverage**, not a live divergence), and the new `slogdet` row is both **vacuous** (both files are impl-only, so `pub_fns` finds nothing) and **duplicated**. No duplicate or "row compared nothing" guard. | [test_statement_parity.rs:466](../../../rstsr/crates-device/rstsr-cuda/tests/entry_develop/test_statement_parity.rs#L466), [:699](../../../rstsr/crates-device/rstsr-cuda/tests/entry_develop/test_statement_parity.rs#L699) |
| 8 | R-8 | medium | tests / docs | high | CUDA's `general_solve_oracle`/`symmetric_solve_oracle` still return `None` with "CUDA has no general (or symmetric) solve", although both entries landed; the shared `lu_solve`/`cho_solve` bodies are therefore residual-only (8 guarded call sites). `tests/README.md` still says "six ... 104 tests ... twelve entries" where HEAD has 22/23 entries and 202 tests. | [func_f64/mod.rs:61](../../../rstsr/crates-device/rstsr-cuda/tests/linalg_func/func_f64/mod.rs#L61), [tests/README.md:61](../../../rstsr/crates-device/rstsr-cuda/tests/README.md#L61) |
| 9 | R-9 | medium | tests | medium | The complex reduction paths are exercised only by a 12-element fixture: no `LANES > 32` stage-2, no split, no U4, no warp combine is ever compiled by NVRTC. Both `*_COMBINE_WARP` templates are not even rendered by the token tests, and the harness `zip()` loops do not assert equal lengths. | [test_reduce_complex.rs:47](../../../rstsr/crates-device/rstsr-cuda/tests/entry_develop/test_reduce_complex.rs#L47), [reduce_unary.rs:389](../../../rstsr/crates-device/rstsr-cuda/src/kernels/reduce_unary.rs#L389) |
| 10 | R-10 | medium | build / spec | medium | `dynamic-linking` compiles the 13.4-only `cusolverDnXsytrf`/`Xhetrf`/`Xhetrs` extern block unconditionally; a `--features dynamic-linking` build against a ≤13.3 toolkit fails at link/load. The replacement contract ("the toolkit you build for must have them") is only in a module doc; `PLAN` D18 said the build const is the ceiling. | [x_symbol.rs:161](../../../rstsr/crates-device/rstsr-cuda/src/cusolver_wrap/x_symbol.rs#L161) |
| 11 | R-11 | medium | performance / spec | medium | `getri` builds the n×n identity on the host and `h2d_full` calls `stream.synchronize()`; every `inv`/negative-`matrix_power` slice blocks the stream after the `getrf` of the same slice and all earlier work. The `doc.md` declares the H2D upload but not the host wait; ADR-0013 §4 says no host wait. | [getri.rs:33–39](../../../rstsr/crates-device/rstsr-cuda/src/driver_impl/cusolver/solve/getri.rs#L33), [transfer.rs:89](../../../rstsr/crates-device/rstsr-cuda/src/transfer.rs#L89) |

## Priority table — low

| # | ID | Sev. | Category | Fix conf. | Finding | Where |
|---|---|---|---|---|---|---|
| 12 | R-12 | low | spec / API | high | `sum`/`prod`/`mean`/`var`/`std` `_dtype` rows narrowed the **input** bound from `CudaDType` to `CudaReal`; bool/f16/bf16 inputs that compiled at the fixed point no longer do. The code comment's reason (a struct accumulator has no cast) only justifies narrowing `TOut`; `(double)bool` is valid. | [reduce_ops.rs:374](../../../rstsr/crates-device/rstsr-cuda/src/reduce_ops.rs#L374) |
| 13 | R-13 | low | docs | high | The corpus the branch is supposed to keep true is stale: `cuda-linalg-translation` says ldl/qr/svd/det/slogdet/inv/matfuns/norms are absent on CUDA (`:414-418`) and then describes det/slogdet/inv as translated at `:421-430`, "getrf/getri landed, rest not translated" (`:198`), "later sytrf" (`:187`); `driver-translation-parity` says the wrapper is square-only (`:202`), `InfoRule` "not built yet" (`:203`), "the rest carry the general-class gap notice" (`:384-387`), "the one refusal class" missing gesdd (`:313`), `potrf`'s seam the only `lda` one (`:201`); ADR-0013 lacks the route gate / `x_symbol`; its §2 name rule and §6 scope stop at the eigensolver wave. | [cuda-linalg-translation/SKILL.md:414](../../../rstsr/rstsr-agents/skills/cuda-linalg-translation/SKILL.md#L414), [driver-translation-parity/SKILL.md:202](../../../rstsr/rstsr-agents/skills/driver-translation-parity/SKILL.md#L202), [adr-0013](../../../rstsr/rstsr-agents/adr/adr-0013-cuda-linalg-tier.md) |
| 14 | R-14 | low | docs | high | False user-facing claims: `matrix_power` "real-typed only" (`lib.rs:53,72`, `doc.md:308`, PR draft) and "a singular base with n<0 **errors**" (`matrix_power.rs:15-21`, `doc.md:307`) — at HEAD it returns Ok + NaN + a poison record, and the in-place buffer becomes NaN; `det`/`slogdet` say a singular slice "fails ... as on the CPU" (`det.rs:12`, `slogdet.rs:13`) — the default policy returns a value; `var`/`std` say "real dtypes only ... `TOut = T`" (`reduce_ops.rs:540-546`) while the impl is `T: ComplexFloat`, `TOut = T::Real`; `layout.rs:14-15` says the write-back runs only on `info == 0` while `NegativeOnly` writes back on positive info. | [matrix_power.rs:14](../../../rstsr/crates-device/rstsr-cuda/src/linalg/func_impl/matrix_power.rs#L14), [lib.rs:53](../../../rstsr/crates-device/rstsr-cuda/src/lib.rs#L53) |
| 15 | R-15 | low | correctness (edge) | medium | `relayout2d` refuses operands taller than `65535*32 = 2 097 120` rows through `grid.y`; now reachable for the rectangular `getrf`/`geqrf`/`gesvd` row-major bridge. It is a clean `InvalidLayout`, not a truncation; a 4M×k row-major operand (dense-use edge) is refused where the CPU factors it. The "every LAPACK operand ... is square" comment is false. | [transpose.rs:54](../../../rstsr/crates-device/rstsr-cuda/src/kernels/transpose.rs#L54) |
| 16 | R-16 | low | performance | high | `indefinite_available`/`hermitian_solve_available` re-`dlsym` on every call (per slice) instead of caching the symbol presence; `indefinite_entry` is cached, the probes are not. | [x_symbol.rs:121](../../../rstsr/crates-device/rstsr-cuda/src/cusolver_wrap/x_symbol.rs#L121) |
| 17 | R-17 | low | docs / parity | high | Diagnostic/comment inaccuracies: `sytrf` says Fortran argument 5 / `-5` where its CPU twin says `-4` (`sytrf.rs:200,205`); `orgqr`'s comment says the CPU thunk reports `-5` while the CPU file says `-6` (the device message is LAPACK's correct argument 5 for `LDA`; the comment is wrong); `xgeqrf` claims no typed `geqrf` twin exists (four exist); `sytrf`/`sysv` call the pivots "indices into `1..=n`" though they are signed (2×2 blocks). | [sytrf.rs:200](../../../rstsr/crates-device/rstsr-cuda/src/driver_impl/cusolver/solve/sytrf.rs#L200) |
| 18 | R-18 | low | standards | high | Plan/task IDs in tracked code and commits: `(D19)` in `xgetrf.rs:11,211`, "the kit's callers land in C3" in `kernels/mod.rs:17` and `linalg/mod.rs:12` (with a now-stale `#[allow(dead_code)]` — the callers exist), "C5/C6" in `doc.md`, and `C2/C3/C0/R6` in commit messages. The owner rule forbids them. | [xgetrf.rs:11](../../../rstsr/crates-device/rstsr-cuda/src/driver_impl/cusolver/solve/xgetrf.rs#L11), [kernels/mod.rs:17](../../../rstsr/crates-device/rstsr-cuda/src/kernels/mod.rs#L17) |
| 19 | R-19 | low | CI | high | Facade clippy now uses a named feature list instead of `--all-features`; 430 lines of facade code behind `col_major`, `dlpack`, `tblis`, the vendor backends and `dynamic_loading` are outside `-D warnings`. Documented trade-off, but a coverage narrowing. | [clippy.yml](../../../rstsr/.github/workflows/clippy.yml) |
| 20 | R-20 | low | standards | high | The same two-line `SAFETY:` comment is pasted twice before the `buffer_size` call. | [x_routine.rs:105](../../../rstsr/crates-device/rstsr-cuda/src/cusolver_wrap/x_routine.rs#L105) |
| 21 | R-21 | low | standards | high | `driver_gesvd` has two identical `ColMajor`/`RowMajor` match arms for `(u_ptr, vt_ptr)`. | [xgesvd.rs:353](../../../rstsr/crates-device/rstsr-cuda/src/driver_impl/cusolver/svd/xgesvd.rs#L353) |
| 22 | R-22 | low | spec / parity | high | Undeclared statement-order differences from the CPU thunks: `gesv`/`sysv` write `b` before `a` (CPU `a` then `b`); the `ldb` check runs only when `nrhs > 0` and after the factorization is enqueued; the wide `gesvd` arm returns before `gesvd_work`'s row-major `-6` check. Harmless today, but the parity rule requires a declared row. | [gesv.rs:87](../../../rstsr/crates-device/rstsr-cuda/src/linalg/lapack_solve/gesv.rs#L87), [xsgesvd.rs:336](../../../rstsr/crates-device/rstsr-cuda/src/driver_impl/cusolver/svd/xgesvd.rs#L336) |
| 23 | R-23 | low | correctness (latent) | medium | The generic arms rebind `*ipiv = ...` instead of writing the caller's buffer, while the seam docs say `ipiv`/`info` are "written on the device"; a caller holding another handle to the pivot tensor would see nothing. No runtime effect today. | [sytrf.rs:235](../../../rstsr/crates-device/rstsr-cuda/src/driver_impl/cusolver/solve/sytrf.rs#L235), [xgetrf.rs:212](../../../rstsr/crates-device/rstsr-cuda/src/driver_impl/cusolver/solve/xgetrf.rs#L212) |
| 24 | R-24 | low | tests | high | `Gate::Generic` only removes the legacy pin; it does not assert the generic arm ran. On a <13.4 toolkit the "two arms agree" test compares legacy with itself; an unknown `RSTSR_CUDA_GATE` value silently means `Auto`. | [route.rs:24](../../../rstsr/crates-device/rstsr-cuda/src/cusolver_wrap/route.rs#L24) |
| 25 | R-25 | low | correctness (possible) | low | The X-API host workspace is `vec![0u8; ...]` (1-byte alignment); cuSOLVER stores typed data there. The system allocator happens to return 16-byte pointers and the NVIDIA sample uses `malloc`, so this is unproven; PyTorch uses pinned memory. `Xgesvd`'s host-blocking nature is also not documented. | [x_routine.rs:53](../../../rstsr/crates-device/rstsr-cuda/src/cusolver_wrap/x_routine.rs#L53) |
| 26 | R-26 | low | correctness (possible) | medium | Row-major arms query the workspace with the caller's buffer pointer and the scratch's leading dimension, while the call uses `packed.ptr()`; the query's pointer is documented as read for alignment only. If a size depends on alignment, a stacked slice at an odd offset can disagree; unverified. | [xgetrf.rs:203](../../../rstsr/crates-device/rstsr-cuda/src/driver_impl/cusolver/solve/xgetrf.rs#L203) |
| 27 | R-27 | low | tests | high | Two CPU assertions were dropped in the device-neutral test refactor: `matrix_power`'s "the singular slice is overwritten" `assert_ne!`, and c64 `ldl`'s exact factor/perm equality for the complex-diagonal case. CPU behaviour is unchanged, so both would still pass. | [func_f64/matrix_power.rs:276](../../../rstsr/rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/matrix_power.rs#L276) |
| 28 | R-28 | low | docs | high | The new `DeviceChangeAPI` rationale says the projection form is needed for reachability; the trait's own `R: DataAPI<Data = Self::Raw>` already forces the buffer type, and every changed impl resolves the projection to the old concrete type. | [conversion.rs:3](../../../rstsr/rstsr-core/src/storage/conversion.rs#L3) |
| 29 | R-29 | low | correctness (latent) | high | The `inner_ndim == 0` guard was added to `stack_split_layout` but not to its faer twin `split_inner`; every current caller passes 1/2, so latent. The new CUDA `matrix_rank` 0-inner stack is load-bearing for the fixed copy. | [batch.rs:49](../../../rstsr/rstsr-linalg-traits/src/faer_impl/batch.rs#L49) |
| 30 | R-30 | low | tests | high | The pivot-kit tests do not cover a stack, both pivot widths, or six helpers (`ipiv_to_one_based`, `perm_to_ipiv`, `lu_pl_into`, `ldl_sanitize`, `ldl_interchange`, `ldl_perm_invert`); `impl PivotWidth for i64` is instantiated nowhere. The entries cover the kernels end-to-end. | [linalg/pivots.rs:199](../../../rstsr/crates-device/rstsr-cuda/src/linalg/pivots.rs#L199) |
| 31 | R-31 | low | correctness (latent) | medium | `ldl_sanitize` clamps a malformed pivot where the CPU returns `InvalidValue`; only a kernel comment declares the divergence, not the `ldl` entry doc. Unreachable from a conforming `?sytrf`/`?hetrf`. | [kernels/pivots.rs:137](../../../rstsr/crates-device/rstsr-cuda/src/kernels/pivots.rs#L137) |
| 32 | R-32 | low | correctness (numerics) | high | Real `slogdet`'s sign is 0 when a factor diagonal is NaN, where the CPU's `sign()` product is NaN; `logabsdet`/`det` are NaN on both. `sign == 0` is also the legitimate singular value, so the cases become indistinguishable. The complex branch gives NaN. | [kernels/pivots.rs:627](../../../rstsr/crates-device/rstsr-cuda/src/kernels/pivots.rs#L627) |
| 33 | R-33 | low | tests | high | No 0×0 / zero-batch cells for `det`/`slogdet`/`inv`/`ldl`/`solve_general`/`solve_symmetric`, so their explicit empty branches (`ref_impl_det_f` fill-one, `ldl_split` early return, `relayout2d` empty return) are untested. Only `qr` has a zero-size cell. | [ref_impl_blas.rs:417](../../../rstsr/crates-device/rstsr-cuda/src/linalg/ref_impl_blas.rs#L417) |

Cross-reference: R-1/S4-1; R-2/L-1; R-3/L-2,S1-1; R-4/S1-4; R-5/S1-6,S4-2; R-6/L-9,KT-1,S4-5;
R-7/L-3,L-4,KT-2,KT-3; R-8/L-5,S2-1,KT-4; R-9/KT-5; R-10/S1-2; R-11/S1-3; R-12/KT-6,S4-6;
R-13/L-6; R-14/L-10,S4-3,S4-4,KT-8,KT-9; R-15/S1-5; R-16/S1-7; R-17/S1-8,S1-9,S1-10;
R-18/L-7,S1-11,KT-12; R-19/L-8; R-20/S1-12; R-21/S1-14; R-22/S1-15; R-23/S1-16; R-24/S1-17;
R-25/S1-13; R-26/S1-18; R-27/S2-2; R-28/S2-3; R-29/S2-4; R-30/KT-7; R-31/KT-10; R-32/KT-11;
R-33/KT-13.

## Re-evaluation of prior findings

Verdicts at HEAD. "confirmed" = re-read/reproduced by the lead; "overstated" = real but narrower
or less severe; "no finding" = checked and dropped.

| prior | verdict | folded into |
|---|---|---|
| L-1 | confirmed by repro (`gates/clippy_facade.log`) | R-2 |
| L-2 | confirmed by repro (`gates/probe_cuda_12060.log`) | R-3 |
| L-3 | ratchet gap confirmed; **content divergence overstated** — S2 compared all 20 CUDA `ref_impl_blas` twins against the CPU namesakes and found only declared substitutions (the one not restated in its own doc is pinv's GESDD→GESVD, which the plan declares); the risk is that the file where the new semantics live is unratcheted | R-7 |
| L-4 | confirmed and worse: the `slogdet` row is not only duplicated but **vacuous** (both sides are impl-only, no free `fn` to compare) | R-7 |
| L-5 | confirmed | R-8 |
| L-6 | confirmed (skills, ADR-0013, tests README) | R-13, R-8 |
| L-7 | confirmed | R-18 |
| L-8 | confirmed; documented trade-off | R-19 |
| L-9 | confirmed by probe (`sing2`: failure in slice 1 records/reports slice 0) | R-6 |
| L-10 | confirmed by c64 probe / nine c64 tests | R-14 |
| S1-1 | confirmed | R-3 |
| S1-2 | confirmed statically: the symbols are 13.4-only per cudarc's cfg; the new contract is in the module doc. Not linked against a ≤13.3 toolkit (none installed); severity kept medium because the feature combination is supported by the crate's own features | R-10 |
| S1-3 | confirmed; the H2D identity is declared in `doc.md:191`, the `stream.synchronize()` is not; "no host wait" is unmet per slice | R-11 |
| S1-4 | confirmed; reachable only through the `pub` driver trait, builders pass `ldv == n` | R-4 |
| S1-5 | confirmed but **downgraded to low**: a clean `InvalidLayout` refusal above 2M rows, not a truncation; dense-use edge | R-15 |
| S1-6 | confirmed; stronger at the entry layer (`solve_general` returns the RHS) | R-5 |
| S1-7 | confirmed; per-call `dlsym` | R-16 |
| S1-8 | confirmed (sytrf arg index; orgqr comment) | R-17 |
| S1-9 | confirmed (typed `geqrf` twins exist) | R-17 |
| S1-10 | confirmed (layout doc, sytrf/sysv pivot range, transpose "square") | R-14, R-17, R-15 |
| S1-11 | confirmed | R-18 |
| S1-12 | confirmed | R-20 |
| S1-13 | **unverified**: 1-byte alignment is not a documented cuSOLVER requirement and the allocator returns 16-byte pointers; keep as possible, not a claimed bug | R-25 |
| S1-14 | confirmed | R-21 |
| S1-15 | confirmed; harmless today | R-22 |
| S1-16 | confirmed; latent | R-23 |
| S1-17 | confirmed | R-24 |
| S1-18 | **unverified**: no evidence the `_bufferSize` output depends on the operand pointer's alignment; PyTorch queries with the call pointer, but the header states no rule | R-26 |
| S2-1 | confirmed | R-8 |
| S2-2 | confirmed; coverage lost, CPU behaviour unchanged | R-27 |
| S2-3 | confirmed; the bound change is a no-op, the rationale is wrong | R-28 |
| S2-4 | confirmed; latent | R-29 |
| KT-1 | confirmed (same as L-9); live diagnostics bug for stacks, not just a blind spot | R-6 |
| KT-2 | confirmed | R-7 |
| KT-3 | confirmed; the 15/17 textual drift is semantically equivalent per S2, so the impact is coverage | R-7 |
| KT-4 | confirmed | R-8 |
| KT-5 | confirmed | R-9 |
| KT-6 | confirmed | R-12 |
| KT-7 | confirmed | R-30 |
| KT-8 | confirmed | R-14 |
| KT-9 | confirmed | R-14 |
| KT-10 | confirmed; unreachable from a conforming library | R-31 |
| KT-11 | confirmed by reading; not probed on the GPU | R-32 |
| KT-12 | confirmed | R-18 |
| KT-13 | confirmed | R-33 |
| S4-1 | confirmed by the lead running `review/probe-entry` at HEAD (F `[2,3]` batch: `[1,21,41,11,31,51]`) | R-1 |
| S4-2 | confirmed by the same probe (`C` x=`[1,2]`, `F` x=`[NaN,NaN]`) | R-5 |
| S4-3 | confirmed (`matrix_power(-1)` singular: Ok + NaN + `("Lapack GETRF", 0, 2)`) | R-14 |
| S4-4 | confirmed | R-14 |
| S4-5 | confirmed; the doc side of L-9 | R-6 |
| S4-6 | confirmed | R-12 |

S3 notes re-verdicts:
- Pivot kit line-for-line with the CPU: confirmed for the valid-input path; the malformed-pivot arm is
  R-31.
- Interchange-order fixture: confirmed; the buggy block-order scan gives `[1,2,0]`, the fixed one
  `[2,0,1]`.
- `slogdet` real sign NaN → 0: confirmed (R-32).
- `ldl_split` `grid.y` cap `2^20 > 65535`: confirmed but bounded — it needs `n > 1 048 560` and
  yields a launch error, not a silent truncation; **no finding**.
- `kernels/mod.rs` task id + stale allow: confirmed (R-18).
- 0×0 handled before the kernel in det/slogdet: confirmed; missing tests (R-33).
- Launch ordering (raw `as_ptr` + stream): confirmed, consistent with the pre-existing poison
  pattern; **no finding**.
- transpose/poison/kernel/header: rules, guards, AnyNonzero byte-identical, no overload ambiguity;
  **no finding**.
- mean/var 1-ulp: **overstated** — the device divides componentwise, the CPU's `num-complex` uses
  the norm formula; ≤1 ulp on 38% of random pairs, device more accurate. Code fine; only the PLAN
  "same result" claim is wrong — **no code finding**.
- `var`/`std` `TOut = T::Real`: correct per the array API; the stale doc is R-14.
- `l2_norm` fold: no behaviour change (no dtype row is wired; the old input-width square never
  compiled for half/int).
- `stack_split_layout` inner-0 fix: confirmed correct and load-bearing for CUDA `matrix_rank`;
  the faer twin is R-29.
- diagonal fill, `DeviceChangeAPI` bound, `host_nd` slice fix, `test_host_read`: sound; **no
  finding** (the bound rationale is R-28).

Dropped / not findings: S1-13 and S1-18 (unverified possible items), the `ldl_split` grid cap,
the mean 1-ulp code claim, "17 undeclared semantic divergences" in `ref_impl_blas` (they are
declared substitutions; only the pinv driver substitution is not restated in its own doc and is
plan-declared), and the second `DeviceChangeAPI` "reachability" claim (no-op).

## Finding details (critical / high / medium)

### R-1 — `det`/`slogdet` batch order on a column-major device
> **Resolution (2026-12-10, fix head `f45a94ee`):** fixed as proposed. The per-slice value is
> assigned into the batch-shaped result through `StackLayout` (`inner_ndim = 0`) and
> `stack_slice_at_mut`; the flat `into_shape_f` staging is gone for both entries. Shared f64/c64
> cells cover a `[2,3]` batch in RowMajor and ColMajor and check both the view and owned calls;
> the statement-parity exceptions and the docs/skill text were updated to the new statements.
> `entry_linalg_cuda` 206, `entry_develop` 257, OpenBLAS linalg-func 409 (`--test-threads=1`).
- Category: correctness · severity: critical · confidence: confirmed (repro) · fix: high.
- Evidence: `det.rs:52-61` stages per-slice scalars into a flat `[n]` tensor with
  `out.i_mut(i).assign_f(...)` and then calls `out.into_shape_f(stack.batch_shape())`.
  `into_shape_f` resolves `order = device.default_order()`; on a ColMajor device the flat buffer
  is reinterpreted with F strides, while the loop staged it in the batch's C order. `slogdet` does
  the same in `ref_impl_blas.rs:471-498`. Probe at HEAD (`review/probe-entry`):
  `C: [1,11,21,31,41,51]`; `F: [1,21,41,11,31,51]` (both det and logabsdet).
- Why it matters: a supported configuration (`set_default_order(ColMajor)`, a `[2,3]` or larger
  batch, e.g. shape `[2,2,2,3]`) returns silently wrong determinants with no error and no poison
  record. The doc (`doc.md:200-203`), the parity-test exception and
  `cuda-linalg-translation/SKILL.md:421-430` call it a "layout change, no copy"; it is an order
  reinterpretation. No CUDA test uses a batch with more than one axis for
  these entries (`func_f64/det.rs` uses `[3]`), so the gates are green.
- Fix: stage into the batch-shaped output with `StackLayout::new(out.view().layout(), 0, order)`
  + `stack_slice_at_mut` (the pattern `matrix_rank.rs:102-108` already uses), or reshape with an
  explicit C order; do the same for both `slogdet` outputs. Correct the doc/exception/PLAN text.
- Verify: add a `[2,3]`-batch det/slogdet cell to `func_f64` (and c64) in both device orders;
  the F line must read `[1,11,21,31,41,51]`.

### R-2 — facade `cuda` feature needs `CUDARC_CUDA_VERSION`
> **Resolution (2026-12-10, fix head `f45a94ee`):** the initial forwarding in `cuda` was
> reverted. `rstsr`'s `default` now carries the weak
> `rstsr-cuda?/cuda-version-from-build-system`, so `features = ["cuda"]` works
> with default features, an explicit `cuda-XXXXX` still wins, and
> `--no-default-features` leaves the choice to the user. Reclassified as
> docs/UX, not a build bug; the review-head build failure is gone.
> `cargo check -p rstsr --features cuda,cutensor,linalg,sci,faer` without
> `CUDARC_CUDA_VERSION` passes; see `rstsr/Cargo.toml` and `rstsr/readme.md`.
- Category: build · severity: high · confidence: confirmed (repro) · fix: high.
- Evidence: `cecdea3b` moved `cudarc/cuda-version-from-build-system` from a hard-wired dep
  feature into `rstsr-cuda`'s `default` (`Cargo.toml:65`); the facade pulls `rstsr-cuda` with
  `default-features = false` (workspace `Cargo.toml:64`, `rstsr/Cargo.toml:25`), and its
  `cuda = ["dep:rstsr-cuda"]` (`:61`) does not forward the version feature. cudarc's build script
  panics. Repro: `cargo clippy -p rstsr --all-targets --features "cuda,cutensor,linalg,sci,faer"`
  → `gates/clippy_facade.log`. `main` had the feature hard-wired.
- Why it matters: every downstream `rstsr = { features = ["cuda"] }` user without the env var gets
  a build panic; CI always sets the var, so the gate hides it.
- Fix: `cuda = ["dep:rstsr-cuda", "rstsr-cuda/cuda-version-from-build-system"]` (an explicit
  `cuda-XXXXX` still wins in cudarc's build script), or make the facade forward whatever the user
  selected.
- Verify: the clippy command above without the env var on a clean target.

### R-3 — `cuda-XXXXX` features not seen by `build.rs`
> **Resolution (2026-12-10, fix head `f45a94ee`):** fixed. `cudarc_cuda_version()` now reads the
> crate's own `CARGO_FEATURE_CUDA_<major>0<minor>0` (19-entry table, highest wins) after
> `CUDARC_CUDA_VERSION` and before the `docs`/`nvcc` fallbacks; `--features cuda-12060` with
> nvcc 13.4 checks clean. The caveat that a `cudarc` version feature enabled by another crate
> directly is invisible to this build script is restored (set `CUDARC_CUDA_VERSION` there).
- Category: build · severity: high · confidence: confirmed (repro) · fix: high.
- Evidence: `Cargo.toml:60-85` promises "build.rs mirrors the choice", but
  `build.rs::cudarc_cuda_version` reads only `CARGO_FEATURE_DOCS`, `CUDARC_CUDA_VERSION`, then
  `nvcc --version`. `cargo check -p rstsr-cuda --features cuda-12060` with nvcc 13.4:
  `cublas_wrap/math.rs:31` names `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH`, which cudarc 12.6 does
  not declare (E0599, `gates/probe_cuda_12060.log`). Reverse: `--no-default-features --features
  cuda-13000` without nvcc resolves `(0,0)` and silently drops `cutensor_bindings`/math-mode cfgs;
  `cuda-11080` with a 12+ nvcc sets `cutensor_bindings` while cudarc compiles cutensor out.
- Fix: read `CARGO_FEATURE_CUDA_<MAJOR>0<MINOR>0` before the nvcc fallback (same precedence as
  cudarc: env var, feature, nvcc); drop the false `CUDA_VERSION` sentence (nothing in the crate
  reads it — the gate probes symbols).
- Verify: both commands above; inspect the emitted `cargo:rustc-cfg` lines for the no-nvcc case.

### R-4 — `unpack_real_eigvecs` length assert
- Category: correctness · severity: medium · confidence: confirmed · fix: high.
- Evidence: `operand_slice_mut(vl, n, n, ldvl)` hands the helper `(n-1)*ldvl + n`; the helper
  (`util_eig.rs:36-38`) asserts `out.len() >= n*ldvl` and only indexes up to
  `(n-1)*ldv + (n-1)`. Any `driver_geev`/`driver_ggev` call with `ldvl > n` panics; the builders
  allocate tight `[n,n]` (`ldvl == n`) and are safe. The change fixed an OOB-looking old slice but
  left the stricter assert.
- Fix: relax the assert to `(n-1)*ldv + n` (ideally derive the extent from one shared helper).
- Verify: a `rstsr-blas-traits` unit test calling `driver_geev(RowMajor, 'V', 'V', 2, ..)` with
  `ldvl = 3` on a 6-element buffer.

### R-5 — per-output info reports
- Category: spec / correctness · severity: medium · confidence: confirmed · fix: high.
- Evidence: `gesvd.rs:171-172` says "one report per output" but calls `report` only on `a`;
  `s`,`u`,`vt` come from `empty_f` and are not NaN-filled (row-major: the write-back is
  cancelled, so they stay untouched). `gesv.rs:109` reports only `a`, so on a singular matrix the
  returned `b` is the RHS (RowMajor) or inf/NaN (ColMajor); `geqrf.rs:86` reports only `a`, not
  `tau`. `sysv.rs:107-108` is the correct pattern (both outputs). Probe: `solve_general` singular,
  C `x=[1,2]`, F `x=[NaN,NaN]`, while `solve_general.rs:17-18` promises NaN-fill.
- Fix: `info.report` on `s`/`u`/`vt` (gesvd), on `b` (gesv), on `tau` (geqrf); or correct the
  docs/policy for `tau` (an info>0 geqrf is not a LAPACK failure class) and `b`.
- Verify: force a nonzero slot after the `_work` tier and assert every returned output is NaN;
  add a singular `solve_general` cell asserting the solution (both orders).

### R-6 — missing `with_slice_index`
- Category: spec / diagnostics · severity: medium · confidence: confirmed · fix: high.
- Evidence: `LinalgPoison::slice` is fed from the thread-local `slice_index()` (`info.rs:89,100`);
  the only writers are `cho_factor`, `cholesky`, `eigh`, `eigvalsh`. Every new per-slice loop
  calls the reference impl bare (`det.rs:56`, `inv.rs:50`, `lu.rs:71`, `lu_factor.rs:61`,
  `ldl.rs:85`, `lu_solve.rs:170`); `solve_general`/`solve_symmetric` use `solve_stack_f`, whose
  closure has no index (`solve_stack_enumerated_f` exists); `slogdet` calls the n-D body once.
  Probe `sing2`: a 3-slice stack with slice 1 singular records `("Lapack GETRF", 0, 5)` for
  det/slogdet/inv/matrix_power, `("Lapack GESV", 0, 5)` for solve_general, `("Lapack SYSV", 0, 2)`
  for solve_symmetric; under `linalg_check_info` the message says "failed at slice 0". The
  `doc.md:269-277` says only "the four entries with a poison report" need the wrapper — false at
  HEAD. The parity harness rewrites `with_slice_index(i, ..)` away
  (`test_statement_parity.rs:774-777`), so it cannot see the omission.
- Fix: wrap the per-slice calls; move the two solves to `solve_stack_enumerated_f`; give
  `ref_impl_slogdet_nd_f` the index or loop the slices in the entry. Add one stacked-failure test
  per family asserting `record.slice == k` for `k > 0`.
- Verify: `test_linalg_entries` with a failure in slice 1.

### R-7 — statement-parity ratchet
- Category: tests · severity: medium · confidence: confirmed · fix: medium.
- Evidence: `PAIRS` has no row for `src/linalg/ref_impl_blas.rs` and the walker
  (`test_statement_parity.rs:921-943`) collects only `func_impl`, `blas3`, `lapack_*`. Running
  the test's own normalization over the 20 `pub fn` in the device file: 15 of 17 namesake bodies
  differ textually (ldl_into 62 lines, eigh_simple 30, lu_into 29, slogdet 18/18, pinv 17, ...).
  Re-reading (S2) found the differences are the sanctioned substitutions; only pinv's
  GESDD→GESVD is not restated in the pinv doc (the plan declares it), so this is a coverage gap,
  not a live semantic drift. The `slogdet` row at `:466-467` is duplicated, and both copies are
  vacuous: both files are impl-only, `pub_fns` (`:699`) matches `^\s*pub(\(crate\))? fn`, so
  neither side yields a name, `used` is empty and nothing is asserted. No duplicate check and no
  "row compared nothing" guard; the path ratchet has a duplicate check (`test_path_parity.rs:258`).
- Fix: add the file to `PAIRS` with `ABSENT_FUNCTIONS` for the three device-only names and
  `Exception`s for the forced differences; drop the duplicate row; assert `used` non-empty and
  reject duplicates in `PAIRS`.
- Verify: delete a line from `ref_impl_det_f` / `slogdet_f`; the suite must fail (on HEAD it
  passes).

### R-8 — stale solve oracles / README counts
- Category: tests / docs · severity: medium · confidence: confirmed · fix: high.
- Evidence: `func_f64/mod.rs:59-73` and `func_c64/mod.rs:75-80` return `None` with "CUDA has no
  general (or symmetric) solve", although both entries landed; the shared bodies guard the
  cross-entry assertion with `if let Some(_)` (`func_f64/lu_solve.rs:106,176`,
  `cho_solve.rs:142,145,183,217`; c64 analogues). A `lu_solve` with a wrong permutation but a
  correct residual passes. `tests/README.md:8` "six entries", `:61` "104 tests ... twelve
  entries", `:79` "twelve", `:83` — HEAD has 22/23 mods and the gate runs 202.
- Fix: implement both oracles (`Some(rt::linalg::solve_general((a,b)))`, same for symmetric) or
  delete the optional parameter and the dead branches; correct the README counts from the mod
  lists/gate.
- Verify: run the CUDA `lu_solve`/`cho_solve` suites after implementing.

### R-9 — complex reduction path coverage
- Category: tests · severity: medium · confidence: confirmed · fix: medium.
- Evidence: `test_reduce_complex.rs:47` uses `[3,4]`; `reduce_plan.rs` caps lanes by the
  contracted size (16 here) and `choose_split` needs `n_contract >= 4*BLOCK` (1024) plus
  `n_contract*n_out >= 2^20`; `unroll` is 4 only for `chunk >= 64`; the warp combine needs
  `split > 32`. So the stage-2 shared block, the split partial buffer, both combines and the U4
  body are never generated for the complex struct accumulator. The token tests cover the entry
  and thread combine templates but not `REDUCE_UNARY_COMBINE_WARP`/`REDUCE_PAIR_COMBINE_WARP`.
  The harness `zip()` loops (`:92-106,130-139`) do not assert equal lengths.
- Fix: add complex cells at 64 contracted (U4), 4096 contracted (split + thread combine), 4096
  with `n_out` in 2..8 (warp combine), and a >32 contracted shape (stage-2); assert
  `got.len() == want.len()`; add both warp templates to the token whitelists.
- Verify: the new cells hit the split; mutate a combine op and see the pair test fail.

### R-10 — `dynamic-linking` 13.4 symbols
- Category: build / spec · severity: medium · confidence: confirmed (static) · fix: medium.
- Evidence: `x_symbol.rs:161-259` has an unconditional `#[cfg(feature = "dynamic-linking")]`
  `extern "C"` block for `cusolverDnXsytrf`/`Xhetrf`/`Xhetrs`/`*_bufferSize`;
  `indefinite_available` returns true whenever the gate is not `Legacy`; the symbols exist only
  from 13.4 (cudarc gates them `#[cfg(any(feature = "cuda-13040"))]`). A build against
  `cuda-12000..cuda-13030` fails at link/load. The module doc says the mode's contract is "the
  toolkit you build for must have them", but `PLAN` D18 said the build const is the ceiling and
  that contract is not in `doc.md`/`Cargo.toml`.
- Fix: gate `mod linked` and the availability probe on the build version ≥ 13.4
  (`cudarc::driver::sys::CUDA_VERSION`), or state the new contract in `cusolver_wrap/doc.md` and
  the feature docs if the ceiling is intentionally removed.
- Verify: on a ≤13.3 toolkit, `CUDARC_CUDA_VERSION=13000 cargo build -p rstsr-cuda --features
  dynamic-linking`.

### R-11 — `getri` host identity + sync
- Category: performance / spec · severity: medium · confidence: confirmed · fix: medium.
- Evidence: `getri.rs:33-39` allocates `vec![T::zero(); n*n]`, fills the diagonal on the host and
  calls `h2d_full`; `transfer.rs:89-105` does `memcpy_htod_async` then `stream.synchronize()`
  (documented "blocking"). Every `inv`/negative-`matrix_power` slice therefore waits for the
  `getrf` of the same slice and all earlier enqueued work. `doc.md:191` declares the H2D upload,
  but not the wait; ADR-0013 §4 says no host wait.
- Fix: build the identity on the device (a diagonal-fill kernel, `Tensor::eye` + copy, or a
  `CudaBuffer` fill), so the call stays enqueued; at least declare the wait as a sanctioned
  deviation.
- Verify: enqueue a long dummy kernel, call DGETRI and time the host return; it should not block.

### R-12 — `_dtype` reduction input bound
- Category: spec / API · severity: low · confidence: confirmed · fix: high.
- Evidence: `sum_axes_dtype`/`prod_axes_dtype`/`mean_axes_dtype` and the `var`/`std` macro changed
  `T: CudaDType` to `T: CudaDType + CudaReal` (`reduce_ops.rs:374,394,414,654`); `CudaReal`
  excludes bool/f16/bf16 (`dtype.rs:143-150`). At the fixed point `bool_tensor.sum_with_dtype::<f64>()`
  compiled (the fold casts `(double)true`); CPU `DeviceCpuSerial` still accepts it. The comment's
  reason (a struct accumulator has no cast from `T`) applies to `TOut`, not to the input.
- Fix: keep `T: CudaDType` and narrow only `TOut: CudaReal`; or document the narrowing as a
  declared backend divergence.
- Verify: a bool and an f16 `sum_with_dtype::<f64>` cell on CUDA against the CPU.

### R-13 — corpus docs stale
- Category: docs · severity: low · confidence: confirmed · fix: high.
- Evidence: the four exact false statements in `cuda-linalg-translation/SKILL.md` (`:414-418`
  lists ldl/qr/svd/det/slogdet/inv/matfuns/norms as absent while `:421-430` describes
  det/slogdet/inv as translated; `:198` "getrf/getri landed, rest not translated"; `:187` "later
  potrs/lauum/sytrf"; `:26-44` tree), `driver-translation-parity/SKILL.md` (`:202` square-only
  wrapper; `:203` `InfoRule` not built; `:384-387` general-class gap notice; `:313` one refusal
  class missing gesdd; `:201` only `potrf` has `lda` while 8 seams do), and ADR-0013 (§2 path/name
  rule vs five `x`-prefixed files; §4 driver names only for eigensolvers; §5 "reached through
  cudarc" vs the run-time route gate/`x_symbol`; §6 scope stops at the eigensolver wave).
- Fix: update the three skills/ADR to HEAD's tree and rules; the README counts are R-8.
- Verify: read against `crates-device/rstsr-cuda/src/driver_impl/cusolver/**` and `func_impl/**`.

### R-14 — false user-facing doc claims
- Category: docs · severity: low · confidence: confirmed · fix: high.
- Evidence: `lib.rs:53,72`, `linalg/doc.md:308` (and the PR draft) say `matrix_power` is
  real-typed only; its bound is `CudaBlasFloat + CudaMatMulMode + CusolverScalar`, c64 tests pass.
  `matrix_power.rs:15-21` and `doc.md:307` say a singular base with `n<0` **errors**; at HEAD it
  returns Ok + NaN + `("Lapack GETRF", 0, 2)` and the in-place buffer becomes NaN. `det.rs:12-13`
  and `slogdet.rs:13-14` say a singular slice "fails ... as on the CPU"; the default policy fills
  NaN and records. `reduce_ops.rs:540-546` says `var`/`std` are "real dtypes only" and `TOut = T`;
  the impl is `ComplexFloat` and `TOut = T::Real`. `layout.rs:14-15` says the write-back runs
  only on `info == 0`; `NegativeOnly` writes back on positive info (the code is right).
- Fix: rewrite those passages in the device policy's words; say "NaN-filled and recorded, or
  raised under `linalg_check_info`"; remove "real-typed only".
- Verify: the entry docs match the probe output; `doc.md` matches `info.rs`/`layout.rs`.

## Finding details (low, compact)

- **R-15** `relayout2d` row cap: `transpose.rs:54,61-63,99-101`; `grid.y = ceil(nrow/32)`, assert
  `nrow <= 65535*32`; consumers `layout.rs:79-89,137-152`. Clean `InvalidLayout`; fix by looping
  row blocks or using `grid.z`, and drop the false "square" sentence.
- **R-16** `x_symbol.rs:121-129,284-311`: cache the `resolve::<...>(..).is_ok()` per symbol
  (combine with the thread-local gate pin), so a per-slice `sytrf`/`sysv` does not `dlsym` twice.
- **R-17** `sytrf.rs:200,205` (`-5`/argument 5 vs CPU `-4`), `orgqr.rs:198,203` (comment says the
  CPU says `-6`; the CPU message is `-6` for `TAU`, the device's `-5` is LDA — fix the comment),
  `xgeqrf.rs:12-14` (typed `cusolverDn{S,D,C,Z}geqrf` exist), `sytrf.rs:233-234` and `sysv.rs:88-89`
  ("indices into `1..=n`" — they are signed).
- **R-18** `xgetrf.rs:11,211` `(D19)`; `kernels/mod.rs:17-19` "callers land in C3" +
  `#[allow(dead_code)]` (callers exist; remove both); `linalg/mod.rs:12` same; `doc.md` "C5/C6";
  commit subjects/bodies `C9`, `C8`, `C7`, `C2`, `C3`, `C0`, `R6`. Fix: delete the ids; keep the
  technical sentence.
- **R-19** `.github/workflows/clippy.yml`: `rstsr` is linted with `--features
  cuda,cutensor,linalg,sci,faer`; the facade's `col_major`, `dlpack`, `tblis`,
  `mkl/blis/aocl/kml/accelerate`, `dynamic_loading` code (430 lines, 39 `cfg(feature)` sites) is
  no longer under `-D warnings`. Either add a second clippy job for those features or record the
  coverage decision in the workflow.
- **R-20** `x_routine.rs:105-108`: delete the duplicated SAFETY block.
- **R-21** `xgesvd.rs:353-364`: one `let (u_ptr, vt_ptr) = (..)`.
- **R-22** `gesv.rs:87-118` and `sysv.rs:161-166`: write `a` then `b` as the CPU thunk does, move
  the `ldb` check before the factorization; declare the wide `xgesvd` early return.
- **R-23** `sytrf.rs:235`, `xgetrf.rs:212`, `gesv.rs:145`, `sysv.rs:91`: either `assign_f` into
  the caller's tensor or change the seam docs to "replaced, not written through".
- **R-24** `route.rs:24-30`: have the test assert the arm actually taken (a returned marker or
  `assert!(xsytrf_available())`), and warn on an unknown `RSTSR_CUDA_GATE` value.
- **R-25** `x_routine.rs:53`: back the host workspace with `Vec<u64>`/`usize` or a pinned buffer
  (alignment ≥ 8); note `Xgesvd`'s host-blocking behavior in the module doc.
- **R-26** `xpotrf.rs:141-157`, `xsyevd.rs:125-142`, `xgeqrf.rs:181-187`, `xgetrf.rs:203-208`,
  `xgesvd.rs:349-364`: query with the pointer the call will use (pack first) or null where
  allowed.
- **R-27** `func_f64/matrix_power.rs:276-281`, `func_c64/ldl.rs:177-194`: restore the CPU
  assertions behind a per-device flag (`DESTRUCTIVE_FAIL_IS_NAN`) or state the dropped check.
- **R-28** `rstsr-core/src/storage/conversion.rs:3-9`: reword the rationale; the supertrait
  `R: DataAPI<Data = Self::Raw>` forces the type.
- **R-29** `rstsr-linalg-traits/src/faer_impl/batch.rs:49-58`: copy the `inner_ndim == 0` guard
  (or delete `split_inner` in favor of `stack_split_layout`) and add the same test.
- **R-30** `linalg/pivots.rs:199,298`: add a 3-slice stack, both widths, and the six missing
  helper comparisons; drop or instantiate the `i64` width.
- **R-31** `kernels/pivots.rs:137-146,152-156`: declare the clamp in the `ldl` entry doc as a
  sanctioned divergence (the CPU raises), or add a device-side flag read only under
  `linalg_check_info`.
- **R-32** `kernels/pivots.rs:627-630`: test NaN first (`(d != d) ? NAN : ((d > 0) ? 1 : ((d < 0)
  ? -1 : 0))`); add a NaN cell to the slogdet test.
- **R-33** `ref_impl_blas.rs:417-422`, `linalg/pivots.rs:132-134`, `transpose.rs:99-101`: add 0×0
  and zero-batch cells for det/slogdet/inv/ldl/solve_general/solve_symmetric, asserting the fill
  and no poison record.

## Checked, no finding (summary)

- **CPU bridge** (`driver_impl/lapack/**`, `lapacke/eig/{geev,ggev}.rs`): all changed slices
  re-derived against `Layout::new_unchecked`; `[n,n]`, `[m,n]`, `[n,nrhs]`, `u`/`vt` job arms and
  `gelsd`'s `[max(m,n),nrhs]` are in bounds; the `lda` checks precede each slice. Only R-4.
- **`operand_slice`/`operand_slice_mut`** (`rstsr-native-impl/src/cpu_serial/transpose.rs:9-36`):
  extent formula, zero-size guards, safety contracts and unit tests are right.
- **Pivot kit** (`kernels/pivots.rs`, `linalg/pivots.rs`): `shift`, `to_perm`, `perm_to_ipiv`,
  `apply_row_perm`, `slogdet`, `lu_pl_into`, `ldl_split`/`interchange`/`perm_invert` match the CPU
  helpers; 10 400-case scipy simulation, 0 mismatch; the interchange fixture pins the fix; the
  valid-input path is correct (R-31/R-32 are the only divergences).
- **`relayout2d`/poison/info**: `AnyNonzero` path byte-identical; `NegativeOnly` write-back and
  the poison guard are consistent; the row cap is a refusal, not a truncation; the info rule
  threads through every `report`/`InfoSlot` site.
- **Reductions**: `choose_lanes`/`choose_split` conditions, the split partial layout, the U4 tail,
  empty identities, complex `|x|^2`/`div_count`, and the `var/std` output type are correct; the
  mean/var 1-ulp difference is device-more-accurate, not a bug; only the coverage (R-9) and the
  stale doc (R-14).
- **Entry layer**: all 17 entries match their CPU twins modulo the declared substitutions;
  0×0, singular, batch, in-place, layouts, `FlagTrans`, `permute_l`, `pivots: usize`, QR
  Reduced/Complete/wide, SVD full/wide `A=(VT)^H S U^H` workaround, svdvals, pinv rank/conj,
  matrix_rank mask offsets, norm orders/keepdims are correct; `lu`/`lu_factor`/`lu_solve`
  conventions match. The only entry-level numerical defect is R-1; the rest are policy/docs.
- **Shared tier**: `DeviceChangeAPI` conversions resolve to the same buffers; `stack_split_layout`
  inner-0 fix is correct and load-bearing; the test-body rewrite preserves counts, tolerances and
  the raw-buffer semantics; the CPU bridge and the `ldl` kit agree.
- **Build/CI**: the `cuda-11040..13040` feature list mirrors cudarc 0.19.10 exactly; the
  all-features comment is right; commit trailers follow the rule; the path ratchet's bijection,
  duplicate check and lists resolve; the CUDA test symlinks have no dangling/no-file mods.
- **Not findings**: S1-13 (alignment; unverified), S1-18 (query pointer; unverified), the
  `ldl_split` grid cap (n > 1 048 560, clean launch error), the mean 1-ulp plan claim, and the
  "17 undeclared semantic divergences" in `ref_impl_blas` (declared substitutions; only the pinv
  driver substitution is not restated in its own doc and is plan-declared).

## Post-review follow-up: `EmulatedFixedPoint` through `cublasGemmEx`/cuBLASLt

The 13.x `cublasComputeType_t` carries `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT`, and both
`cublasGemmEx` and `cublasLtMatmul` accept it; this is not a missing binding. The B4 probe
(`../2026-11-25-cuda-matmul-impl/B4-REPORT.md`) measured the **cuBLASLt** route on this GeForce:
it accepted the compute type under every emulation descriptor/strategy, then returned exact native
FP64 at 0.34 TF/s, while the classic math mode gave 2.55 TF/s at 3.8e-15. B4 did not time
`cublasGemmEx`. A later timing probe at the fix head (2048³ f64, three warmed rounds, forced
driver, `--test-threads=1`, temporary and removed) measured **classic 7.53–7.60 ms and
`cublasGemmEx` 7.57–7.87 ms** (about 2.3 TF/s), against about 50 ms for native FP64: Ex does
emulate. The earlier correctness-only probe (4.342e-16 on both) could not distinguish acceptance
from emulation.

The first recording of F-1 overgeneralized the Lt result to Ex. The fix: `ComputeType64F::gemm_ex`
returns `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` under `cfg(cublas_fixedpoint_math)` (13.0+), the
candidate chain is `[cublas, cublasEx]`, cuBLASLt is excluded and guarded with an explicit
decline, the mantissa-width check runs before dispatch for every driver, and Tiled/Naive are not a
fallback (they compute native FP64, a different arithmetic). Pre-13.0 bindings return `None`, so
the mode errors instead of silently running native FP64. Enabling cuBLASLt would need a new
measurement on a GPU where it emulates; a CUDA-version feature is not enough. The same caveat
applies to Ex on a future GPU whose Ex route does not emulate: the cfg gate is the binding, not a
per-GPU guarantee.

## Fix pass: R-4..R-33 (working tree, uncommitted)

All open findings are addressed except the two the user deferred to the next commit
(R-25 aligned pinned host memory, R-26 associated query/copy policy). The worktree is dirty
on `261209/cuda-linalg-rest`; nothing was committed.

| IDs | Status | What changed |
|---|---|---|
| R-4 | fixed | `unpack_real_eigvecs` uses the compact extent `(n-1)*ldv+n` and asserts `n == 0 || ldv >= n`; the compact fixture uses the 11-element extent for `n=3, ldv=4`. |
| R-5 | fixed | `gesvd` reports the info slot on `s`, `u` and `vt` (not the caller's `a`). |
| R-6 | fixed | every per-slice path that can report a failure is wrapped in `with_slice_index` (`det`, `slogdet`, LU family, `solve_general`, `solve_symmetric`), so stacked diagnostics name the slice. |
| R-7 | fixed | statement-parity test: duplicate `slogdet` removed, `ref_impl_blas` covered as a declared name-only ratchet, `slogdet` declared `MACRO_ONLY`, the absent-function list kept (currently empty), `gesv`/`gesvd`/`ldl` exceptions updated. |
| R-8 | fixed | CUDA test hooks use `Some(solve_general)` / `Some(solve_symmetric)` oracles; the shared `cho_solve`/`lu_solve` tests now exercise the device entries. |
| R-9 | fixed | reduction harness asserts equal lengths before `zip`; large-shape complex test covers 64 stage-2, 4096 split/U4 and 8-output warp combine. |
| R-10 | fixed | `cusolver_wrap/doc.md` documents the X-entry resolution, route gate, host-blocking workspace and the exact set of locally declared symbols. |
| R-11 | fixed | `getri` builds the identity with `eye_f` on the device instead of an `h2d_full` upload. |
| R-12 | fixed | `sum_dtype`/`prod_dtype`/`mean_dtype` take any `CudaDType` operand. |
| R-13 | fixed | test README (206 tests / 23 entries, hooks), both skills and ADR-0013 brought to the settled surface and counts. |
| R-14 | fixed | complex `var`/`std` and complex `matrix_power` documented and covered; the stale real-only notes removed. |
| R-15 | fixed | zero-filled col-major helpers documented as row-major storage; tests avoid `.c()` where it means the wrong thing. |
| R-16 | fixed | X-symbol probes cache in `OnceLock` and short-circuit on the route gate before the cache. |
| R-17 | fixed | signed-pivot/odd-`n` comments corrected in the pivot copies. |
| R-18 | fixed | stale plan IDs (`D19`, `C3`) removed from `xgetrf`/kernels. |
| R-19 | fixed | facade clippy features include `dlpack`; `col_major` coverage is documented as the tier1-core/tier2-cpu-dlpack lines (it is mutually exclusive with the default `row_major`). |
| R-20 | fixed | duplicated `SAFETY:` block removed from `x_routine`. |
| R-21 | fixed | `xgesvd` pointer selection collapsed to one expression; the wide arm's skipping of the caller-`a` check is documented. |
| R-22 | fixed | `gesv` checks `lda` for both orders and `ldb` before anything runs; the row-major branch writes `A` back even when `nrhs == 0` (found by the zero-RHS lib test), and `sysv` got the same fix plus a test. |
| R-23 | fixed | `ipiv` narrowing goes through `assign_f` into the caller's tensor. |
| R-24 | fixed | unknown `RSTSR_CUDA_GATE` values warn and mean `auto`; the legacy Hermitian refusal test skips loudly when X entries are unavailable. |
| R-25, R-26 | **deferred by user** | aligned pinned host memory and the query/copy policy are for the next commit; not implemented. |
| R-27 | fixed | shared bodies carry `DESTRUCTIVE_FAIL_IS_NAN` (CUDA true, CPU false); the CPU-only `matrix_power` and complex `ldl` references are restored under the guard. |
| R-28 | fixed | `DeviceChangeAPI` projection doc matches the `R: DataAPI<Data = Self::Raw>` bound. |
| R-29 | fixed | faer batch uses the shared `stack_split_layout` wrapper; the row-major batch shape is unified. |
| R-30 | fixed | pivot-kit unit test covers one-based -> zero-based shift, i64 zero-based/permutation forms, `perm_to_ipiv`, `lu_pl_into` and i64 `slogdet`. |
| R-31 | fixed | `ldl` documents why a malformed `ipiv` is clamped: the CPU check would be a host read-back, and conforming `?sytrf`/`?hetrf` never emits one. |
| R-32 | fixed | the real `slogdet` sign kernel maps NaN to NaN (`d - d`) instead of treating it as zero; unit test covers serial and stack paths. |
| R-33 | fixed | `entry_develop` covers empty 0x0 det/slogdet/inv/ldl/solve, empty batches and the no-poison invariant. |

Gates at this worktree (all `--test-threads=1` where applicable):

- `rstsr-cuda --lib`: 212 passed.
- `entry_develop`: 263 passed.
- `entry_linalg_cuda`: 206 passed (one transient `cho_solve` relation failure during the first
  full run; three full reruns and 20 exact reruns passed).
- `rstsr-blas-traits --lib`: 29 passed.
- `rstsr-openblas --test tests_linalg_func`: 409 passed.
- `cargo clippy --workspace --all-targets --all-features --exclude rstsr --exclude rstsr-cuda -- -D warnings`: clean.
- `cargo clippy -p rstsr --all-targets --features "cuda,cutensor,linalg,sci,faer,dlpack" -- -D warnings`: clean.
- `cargo clippy -p rstsr-cuda --all-targets -- -D warnings`: clean.
- `cargo check -p rstsr-cuda` with `dynamic-linking` + `cuda-13040` and with `cuda-12060`: clean;
  `--features cutensor`: clean.
- `cargo fmt --all -- --check`: clean.

## Suggested order of work

1. R-1 (silent wrong results) + a `[2,3]`-batch test in both orders. **Done** (`f45a94ee`).
2. R-2/R-3 (build blockers) with a CI job that does not set `CUDARC_CUDA_VERSION` for one line.
   **Done** (`f45a94ee`).
3. F-1 (fixed-point route): serve `cublasGemmEx`, exclude cuBLASLt, no reference fallback.
   **Done in the working tree** (not committed).
4. R-5/R-6 (output policy) — they are the user-visible part of the failure policy; add the
   stacked-failure and singular-solution tests.
5. R-4, R-10, R-11 (correctness/edge/build), then the test ratchets R-7/R-8/R-9.
6. The low docs/standards sweep (R-12..R-33), which is mechanical once the behavior is fixed.

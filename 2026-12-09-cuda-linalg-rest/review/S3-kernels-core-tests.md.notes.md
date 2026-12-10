# S3 review notes (working file; final report goes to S3-kernels-core-tests.md)

## kernels/pivots.rs + linalg/pivots.rs — read in full
- to_perm / perm_to_ipiv / apply_row_perm / ldl_sanitize / ldl_split / ldl_interchange / ldl_perm_invert: line-for-line with CPU helpers.
  Simulated the ldl chain in Python against scipy.linalg.ldl (10400 random cases, lower+upper): 0 mismatches.
- Interchange-order fixture [[1,2,0],[2,4,1],[0,1,3]]: LAPACK ipiv=[2,3,3], swap=[1,2,2]; factor order -> perm [2,0,1]; block order (bug) -> [1,2,0]. Fixture does pin the fix.
- slogdet real sign expr: NaN diag -> sign 0 on device; CPU ext_sign(NaN)=NaN (logabsdet NaN both, det NaN both). Only slogdet.sign differs.
- 0x0: det/slogdet handled in ref_impl_det_f / ref_impl_slogdet_f (fill one) before the kernel; kit returns Ok without writing.
- kernels/mod.rs: comment "the kit's callers land in C3" = task id (AGENTS.local.md); `#[allow(dead_code)]` stale (callers exist at HEAD).
- Launch ordering: raw `as_ptr()` + `device.stream()` (same pattern as pre-existing poison.rs); scratch CudaBuffers freed stream-ordered by cudarc. tri.rs uses arg_buf read guard instead; kit does not.
- ldl_split kernel: no grid-stride loop, grid.y capped at 2^20 > 65535 hardware limit (n > 1,048,560 only) — not practical.

TODO: transpose.rs, poison.rs, reduce_*.rs, reduce_ops.rs, core, stack.rs, shared tests, Cargo.toml, entry tests.

## transpose.rs / poison.rs / kernel.rs / rstsr_complex.cuh — read
- transpose.rs: relayout2d gains InfoRule; AnyNonzero path byte-identical to old; NegativeOnly writes back on info>0. No specialisation lost.
- poison.rs: negative_only arg consistent with InfoSlot::rule.
- CUDA_PRELUDE: rstsr_abs2/rstsr_cabs2/rstsr_re real overloads + rstsr_cdiv_count (float/double). Complex halves in header.
- header: rstsr_abs2, rstsr_cshfl_down, rstsr_cabs2, rstsr_re, rstsr_cdiv_count. No overload ambiguity (scalar vs template).

## reduce_unary.rs / reduce_pair.rs / reduce_ops.rs — read
- @SHFL@ substituted in entry + both combine templates (unary and pair). Partial buffer: unary typed TOut (pre-existing), pair now TAcc.
- warp-combine template token whitelist test does not cover REDUCE_UNARY_COMBINE_WARP (test gap, low).
- Complex identities function-style; `(@TACC@)(@INIT@)` = copy; fine.
- var/std: second slot im stays +0 (all producers +0.0); s2=inf makes im NaN via inf*0 but rstsr_re reads re only. OK.
- Complex mean divisor: device = Smith with (n,0) -> componentwise a/n; CPU = num-complex Complex/Complex norm formula (a.re*n)/(n*n). Differ 1 ulp (38% of random pairs). PLAN §24 "same result" is wrong. Low.
- reduce_ops.rs:536-547 stale doc: "Real dtypes only ... num::Float is what excludes it" contradicts the complex impl below. Docs, medium-low.
- BREAKING: sum/prod/mean/var/std `_dtype` rows narrowed T: CudaDType -> CudaReal: drops bool (and f16/bf16) as INPUT that compiled+ran at main ((double)(bool) is valid). CPU DeviceCpuSerial accepts bool via DTypeCastAPI. Medium-low, confirmed by reading.
- var/std TOut: T -> T::Real (same for real).
- l2_norm fold: (TACC)(X)*(TACC)(X) -> (TACC)rstsr_abs2(X): differs when TIn != TACC (square in input width); only same-type rows are wired (no dtype row), so no behaviour change. f16/bf16/int l2_norm: at main `T: Float` excluded them -> no change.

## stack.rs / core conversion / ref_impl_blas diagonal fill
- stack_split_layout: RowMajor inner_ndim==0 fix correct (dim_split_at(ndim)); ColMajor already right; caller = CUDA matrix_rank (out_stack, 0). lstsq res_stack(0) only used with inner 1. faer_impl/batch.rs split_inner twin still has `-axis` latent form (never called with 0) — pre-existing dup.
- diagonal fill: min(m,k)=k since K=min(M,N)<=M; zero-size k=0 -> d_diag=0 layout valid; same semantics.
- DeviceChangeAPI bound: Data = <Self as DeviceRawAPI<T>>::Raw identical for Vec-backed devices.

## tests
- test_reduce_complex.rs: 3x4 fixture -> lanes=16, U1, no split. Complex paths NEVER compiled in suite: stage-2 shared (LANES>32), U4 unrolled body, split combine (thread + warp) for unary and pair. zip() without length assert.
- test_host_read.rs: pins col-major operand -> row-major cpu, padded window, device order read. OK.
- entry_develop/main.rs host_nd: now slices [offset..offset+size] (fix for contiguous views borrowing a bigger storage).
- PLAN §3.1 promised kit unit tests "on both orders, on a stack, and in both pivot widths": actual test covers i32 only, no stack; perm_to_ipiv, lu_pl_into, ipiv_to_one_based have no kit-level test (indirect via entries).

# Q3 — Shape and stride permissiveness on CUDA

**Question.** Which operations that should be allowed for all shapes/strides are only partially allowed on `DeviceCuda`, compared with the BLAS device (`DeviceOpenBLAS`, not `DeviceFaer`)? Audit at `rstsr` `main @ a73ec1cd` (2026-12-15); no `rstsr` file was changed. Detailed audits: [findings/02-shape-stride-core.md](findings/02-shape-stride-core.md) (core, 687 lines) and [findings/03-shape-stride-linalg.md](findings/03-shape-stride-linalg.md) (linalg + matmul, 238 lines). Runtime evidence: [data/probe-shape-stride.log](data/probe-shape-stride.log); compile evidence: [data/probe-compile-forms.log](data/probe-compile-forms.log); recipe: [EVIDENCE.md](EVIDENCE.md).

## 1. Bottom line

**CUDA core ops are overwhelmingly shape- and stride-permissive, but not uniformly so.** No core operation requires C- or F-contiguity; the planned kernels (≤4 squashed axes) and runtime-rank generic fallbacks accept arbitrary rank, arbitrary strides, offsets, negative strides and stride-0 broadcast for elementwise, `where`/`clip`, fill/assign/copy, `astype`, layout-only manipulation, `outer`, `allclose`, `tril`/`triu`, scans (real dtypes), `index_select`/`index_put`, and arbitrary-layout views for matmul/tensordot/einsum. All 23 `rt::linalg` entries are shape/stride-equivalent to BLAS at the entry tier.

The CUDA-only restriction classes are:

1. **Unary/pair reductions**: contracted axes must form **one contiguous arithmetic block**; gapped contractions refused; >32 kept axes refused.
2. **Arg reductions**: contracted axes must enumerate in **C-order**; transposed contracted blocks refused (two shared NaN tests are runtime-skipped).
3. **`vecdot`**: broadcast keep axes, non-contiguous/stepped pairs, gapped blocks, mismatched contracted-axis memory order and non-dense destinations refused; plus empty-contraction and complex-kernel **correctness bugs**, and a conservative singleton over-refusal.
4. **`cross`**: no rank-generic plan walk; high-rank scattered views (>4 unsquashable axes) refused.
5. **`tensordot`/`einsum` (cuTENSOR)**: negative strides on any operand/output refused; `libcutensor` required with no fallback; `NoOptimize` ≤3 operands; ≤64 labels; integer/bool dtypes unsupported.
6. **Naive matmul**: batch rank >16 refused, counting singleton axes (integer/mixed dtypes and non-affine fallback paths); this is the only shape refusal in linalg (`matrix_power` inherits only for exotic rank >16 stacks; `pinv` unaffected).

BLAS/`DeviceRayonAutoImpl` has none of these layout refusals (generic kernels iterate arbitrary layouts; naive tensordot fallback; no matmul batch-rank cap). All other "refusals" that look layout-related are route/toolkit/form differences (`gesdd`, `ev`/`gv`, eigen subsets, Hermitian `Xhetrf`, compute policies) or shared parity rules (zero-size `allclose`/`min`/`max`; `allclose_axes` unimplemented; broadcast output destinations; integer `mean`).

A probe on the RTX 5070 (CUDA 13.4 vs OpenBLAS, RowMajor) confirms the main cases below; the compile probe confirms the Q2 dtype/form gaps.

---

## 2. Fully permissive (no CUDA-only shape/stride refusal found)

| Family | Evidence / notes |
|---|---|
| **Elementwise binary/unary/scalar, `where` (same dtype), `clip` (same dtype)** | Planned ≤4-axis and generic fallback kernels; arbitrary rank/strides/offsets/broadcast; negative strides tested for `test_kernels.rs:355-371`; `plan.rs:454` unit test. Dtype limits are in [FEATURE-GAPS](FEATURE-GAPS.md), not layout. |
| **Fill, assign, copy, `astype`, layout-only manipulation** | `assign_arbitary`, copy, cast handle arbitrary layouts; alias guard in `copy_launch`; offsets respected; `astype` uses K-order in input memory order. |
| **Creation, format/host read, transfers** | Creation has no layout restriction; host reads/format gather arbitrary strided/offset/negative/permuted views (`test_host_read.rs`; `test_device_basic.rs:192-325`). |
| **`outer`** | 1-D operands with arbitrary layouts; only output-shape check for `outer_from` (`linalg/outer.rs:31-34`). |
| **`allclose`** | Fused arbitrary-layout, broadcasting, promoting comparison over any strides (`reduce_ops.rs:765-825`); zero-size refused identically on BLAS. `allclose_axes` is `unimplemented!()` on both. |
| **`tril`/`triu`** | Rank ≥ 2, arbitrary strides/batch/k (`kernels/tri.rs:92`); same rank rule as core; `test_tri.rs`. |
| **Scans (`cumsum`/`cumprod`, real dtypes)** | Arbitrary single-axis steps, stride-0, transposed, strided, axis-None, zero-size (`scan_ops.rs:32-77`); dtype limits only (no complex/half; `_dtype` traits absent). |
| **`index_select`/`index_put`** | Host index slices, generic layouts, middle axes (`test_kernels.rs:1890-1985`). `index_put` refuses duplicate indices — a value/semantics divergence (C3), not layout. |
| **Matmul core** | Arbitrary batch rank, broadcast/stepped batches, offsets, negative/zero matmul-axis strides are accepted by the shape rules and served by the chain; probes `matmul_stepped_batched`, `matmul_broadcast_batch` pass; only the naive batch-rank cap and driver gates below restrict. Broadcast along matmul axes is a semantic error on both devices. |
| **`tensordot`/`einsum` non-negative views** | Offset, stepped, transposed, stride-0 broadcast inputs accepted (old-cuTENSOR declines trigger materialized operand copies); arbitrary non-broadcast output layouts, zero-extent operands short-circuited; probes `tensordot_transposed_view`, `tensordot_offset_view` pass. Negative strides are the exception (§3.5). |
| **`rt::linalg` (23 entries)** | Entry-tier shape/stride equivalent to BLAS: arbitrary batch rank, broadcast/stepped batches, padded/gapped/offset/doubly-strided views; immutable inputs copied whole-stack, mutable in-order in place, off-order via work buffer (writeback or untouched by entry), empty early returns. Square/rectangular/empty rules and messages shared with BLAS. Probes `cholesky_strided_view`, `eigh_transposed_offset`, `svd_strided_view` pass. Details findings/03 §1–§3. |

---

## 3. CUDA-only restrictions in detail

### 3.1 Unary and pair reductions

Planner: `classify_reduce_k` in `kernels/reduce_plan.rs`.

| Condition | Error | Literal / evidence | BLAS | Workaround |
|---|---|---|---|---|
| Contracted axes are **not one contiguous arithmetic block**: `block_run` (`reduce_plan.rs:396-418`) allows any axis order, any/negative constant step, one broadcast contracted axis, but rejects gaps, repeated strides, opposite directions, two broadcast contracted axes | `UnImplemented` | `cuda reduce: contracted part is not one contiguous block (shape {:?}, strides {:?})` (`reduce_plan.rs:342-356`). Probe: `[2,3,4]` axes `[0,2]` → refused; BLAS ok | accepts | `to_contig`; reshape/merge contracted axes; reduce in stages |
| More than `MAX_KEEP_AXES = 32` kept (output) axes after splitting contracted axes | `UnImplemented` | `cuda reduce: {n} keep axes exceed the by-value map limit (32)` (`reduce_plan.rs:124,235-241`); reachable with rank-33+ tensors | accepts | reduce in stages |
| Combine grid over u32 | `UnImplemented` | `cuda {op}: combine grid exceeds u32` / `grid exceeds u32` (`reduce_unary.rs:514,549`, `reduce_pair.rs:344`, `reduce_arg.rs:366`) | no cap | reduce in chunks |

**Deliberately allowed** (important for documenting the contract): keep axes may be broadcast, negative, gapped, any order (output is always dense K-order); contracted axes may be in any memory order/step/sign and a single broadcast contracted axis is allowed; rank-0 contracted part means copy; empty contraction/output are legal and filled with identities (except `vecdot`, C1); zero-size `sum`/`prod`/`mean`/`l2_norm`/`all`/`any`/`count_nonzero` match BLAS; `min`/`max` refuse zero-size on both.

Probe confirmation: `reduce_middle_axis_1` now ok on both (old B4 fixed); `reduce_broadcast_keep`/`reduce_broadcast_contract` ok; `reduce_zero_contract`/`reduce_zero_keep` ok; `reduce_gapped_axes_0_2` refused. **Stacked/diagonal `trace` is NOT refused**: probes `trace_stacked_f64` (`[-3.0, 7.0]`) and `trace_stacked_c64` match BLAS; the `no unit-stride run` refusal at `reduce_plan.rs:596-605` is in the two-operand (`vecdot`) classifier, not the unary planner. The static inference in findings/05 §3 row 5 that `test_trace` has a stacked-layout blocker is refuted; `test_trace` is blocked only because all four tests are i32. Tracker: **S1, S2, T1, T4**.

### 3.2 Arg reductions (`argmax`/`argmin`/`nanarg*`)

| Condition | Error | Literal / evidence | BLAS | Workaround |
|---|---|---|---|---|
| Contracted axes are not **logically contiguous in C-order** (e.g. transposed 2-D block `[3,2]` strides `[1,3]`, full contraction), so the flat index the kernel emits is not the index the API ravels in | `UnImplemented` | `cuda argmax: the contracted axes are not contiguous in C-order (shape {:?}, stride {:?}), so the element enumeration order is not the order the returned index is raveled in; call \`to_contig\` on the operand first` (`reduce_arg.rs:298-308,342-351`). Probe `argmax_transposed_full` refused; BLAS ok | accepts | `to_contig` |
| Empty contracted axis / all-NaN slice | shape/value preconditions | `arg_ops.rs:64,112,89,114` | same | — |
| Complex dtype | bound `CudaCmp` excludes complex | doc | complex arg unsupported on both | — |

Notes: a single contracted axis with any stride (stepped, negative) is accepted (`argmax_transposed_axis` probe ok); multi-axis C-order blocks are accepted in principle (pinned only by inference, not a hardware test). Error is raised by the shared check `contracted_is_logical`. The two runtime-skipped shared tests (`entry_row_cuda.rs:8-13`: `custom_argmax_nan::test_nan_skipped`, `custom_argmin_nan::test_nan_skipped`) are exactly this refusal. Tracker: **S3, T1, T4**.

### 3.3 `vecdot`

Planner `classify_reduce` (`reduce_plan.rs:459-617`). All refusals below are CUDA-only; BLAS's vecdot is a generic fold accepting broadcast/gapped/negative layouts and mixed operand types.

| # | Condition | Error | Evidence / probe |
|---|---|---|---|
| 1 | Contracted shapes differ; output not broadcast of remaining parts | `InvalidLayout` | `reduce_plan.rs:470-485`; also checked by core |
| 2 | Output walk not a dense unit-step row-major run in shape order | `InvalidLayout` | `reduce_plan.rs:487-499`; probe `vecdot_zero_contract_2d` hits this with zero-extent output stride 0 |
| 3 | `a` or `b` contracted part not one contiguous block | `UnImplemented` | `reduce_plan.rs:519-547`; probe `vecdot_gapped_block` |
| 4 | Operands enumerate live contracted axes in different memory orders | `UnImplemented` | `reduce_plan.rs:549-563`; probe `vecdot_enum_mismatch` |
| 5 | Operand keep part not a row-major run in shape order — **broadcast keep axes** land here (stride 0) | `UnImplemented` | `reduce_plan.rs:565-586`; probes `vecdot_broadcast_inputs`, `vecdot_shared_broadcast`; shared `test_vecdot_broadcast` would fail |
| 6 | Neither a unit-stride contracted stream nor a unit-stride output stream (e.g. both operands step 2 on both axes) | `UnImplemented` | `reduce_plan.rs:588-602`; probes `vecdot_stepped_both_axes`, `vecdot_shared_non_contig`; shared `test_vecdot_non_contiguous` would fail |
| 7 | `vecdot_from` destination must be a dense unit-step row-major run | `InvalidLayout` | `reduce_plan.rs:487-499`; BLAS writes arbitrary non-broadcast destinations; probe not run (code path) |
| 8 | Grid over u32 / malformed plan | `UnImplemented` / `InvalidLayout` | `reduce.rs:202,206` |
| 9 | Conservative `output_step` over-refusal: does not skip size-1 kept axes, so a padded singleton in the middle of a keep run may be refused even though the walk is one run | `UnImplemented` (inferred, untested) | `reduce_plan.rs:430-450` |

**Correctness bugs found in the same operation:**
- **Empty contraction (C1)**: `vecdot_launch` early-returns when `n_contract == 0` (`kernels/reduce.rs:194-196`) before writing the fresh output (`rstsr-core/src/tensor/linalg/vecdot.rs:296-305`). Probe: `rt::vecdot(zeros([0]), zeros([0]))` returned `1` on CUDA vs `0` on BLAS (three runs). `[2,0]×[2,0]→[2]` was refused by row 2. Shared `test_vecdot_empty` expects 0.
- **Complex (C2)**: `DeviceVecdotAPI` bound is `T: CudaDType` (`operators.rs:848-892`) so complex compiles in Rust; NVRTC compilation of `rstsr_vecdot` for c64 fails: `(@T@)0` has no `int -> rstsr_complex<double>` constructor and `__shfl_down_sync` has no `rstsr_c64` overload (probe caught the panic). Even after that, the kernel computes `a*b` without conjugating `a`; CPU/BLAS does `conj(a)·b` (`test_vecdot_complex` expects `10-4i` at `test_vecdot.rs:118`). A correctly working complex path needs conjugation + a complex-safe shuffle/zero or a cuTENSOR route.
- **Half/bf16 (C4)**: works — 100-element f16/bf16 contractions gave `200.0` on both devices (cross-warp stage exercised); accumulates in half precision. Not covered by shared tests. **Bool**: admitted by the bound, C++ bool ops → CUDA-only OR/AND semantics; untested; CPU bound excludes bool.
- **i32 basic**: `test_vecdot_basic` (i32, basic + transposed) compiles and the full-contraction probe (`vecdot_shared_i32_full`) matches `[70]` on both devices.

Per-test status if shared `test_vecdot` (7 tests) were enabled: `test_vecdot_basic` likely passes; `test_vecdot_broadcast_fails` likely passes; `test_vecdot_same_axes_shorthand` likely passes; `test_vecdot_broadcast` (also needs integer sum) is refused by row 5; `test_vecdot_non_contiguous` refused by row 6; `test_vecdot_complex` fails NVRTC/wrong conj; `test_vecdot_empty` uninitialised. The README's "only f32/f64 reductions" reason is therefore stale. Tracker: **C1, C2, C4, S4, T1, T4**.

### 3.4 `cross`

| Condition | Error | Literal / evidence | BLAS |
|---|---|---|---|
| Any operand's collapsed layouts need the `Generic` plan fallback (more than 4 unsquashable axes) | `UnImplemented` | `cuda cross: an operand needs the rank-generic plan walk, which this kernel does not have` (`kernels/elementwise.rs:500-551`). Probe `cross_rank_generic`: rank-6 permuted view (`base [2,2,2,2,2,3]` permuted `(1,0,3,2,5,4)`, cross axis 4) → `UnImplemented`; infallible `rt::cross` panics, `cross_f` returns Err; BLAS ok `[2,2,2,2,3,2]` | accepts |

Dense, strided, stepped-stack, broadcast, middle-axis and negative-axis cases collapse to ≤4 axes and work (`cross_vs_cpu`). The refusal is not pinned by any test. Negative-stride operands are untested. Tracker: **S5, T4**.

### 3.5 `tensordot` / `einsum` (cuTENSOR)

| Condition | Error | Evidence |
|---|---|---|
| `libcutensor` not loadable | `UnImplemented`: `cuda tensordot: libcutensor is not loadable on this machine (no fallback engine)` / einsum analog | `einsum/tensordot.rs:46-51`, `einsum/tensor.rs:53-62`; BLAS tensordot has a naive fallback and needs no external library |
| Any **negative stride** on any operand or on the output | `InvalidValue` (descriptor, propagated as `UnImplemented` "no serving compute rule ... cuTENSOR declined"): `cutensor: tensor descriptor: negative stride -4 (flip the operand into a materialized copy first; cuTENSOR has no negative strides)` | `cutensor_wrap/descriptor.rs:31-45`; probe `tensordot_negative_stride` (flipped operand) refused, BLAS ok `[3,5]`; findings/02 §3.6 |
| Output view is broadcast (stride 0, extent >1) | `InvalidLayout`: `cuda tensordot/einsum: the output must not be a broadcast view ...` | `einsum/tensordot.rs:52-57`, `tensor.rs:41-49`; core `tensordot_from` also refuses broadcast output (`tensordot.rs:296`) — shared semantics for `tensordot`; `einsum_with_output` is CUDA-only |
| Output shape mismatch; no operands; diagonal unequal extents; label extent disagreement; term rank/mode mismatch | `InvalidLayout`/`InvalidValue` | `einsum/tensordot.rs:58-68`, `tensor.rs:37-57`, `parse.rs` |
| >64 distinct labels in an operand or output | `UnImplemented` etc. | `einsum/parse.rs:120-155` |
| `NoOptimize` with >3 operands | `RuntimeError` at engine: `a step with 4 operands is not servable (at most three: a pairwise step or one trinary contraction) : n <= 3` | `einsum/engine.rs:14-16,89`; probe: 3 operands ok `[2,2]`, 4 refused; default optimizer splits into pairwise/trinary steps |
| Compute-policy exhaustion for a contraction | `UnImplemented` naming tried rules; suggests `ComputePolicy::Effective` | `einsum/engine.rs:301-307`; probe `tensordot_negative_stride` surfaced through this path with the descriptor reason |

**Accepted**: offset/stepped/transposed/stride-0 broadcast inputs (non-negative); arbitrary non-broadcast output layouts incl. transposed/offset/col-major; zero-extent operands/outputs; rank data-driven up to 64 labels; negative/unsorted `tensordot` axes normalised at tensor tier.

**Doc contradictions**: `einsum/tensordot.rs:36` and `einsum/doc.md:326-330` say "any strides"/"whatever they are" for operands/output; `einsum/parse.rs:182-184` and `einsum/doc.md:385-387` claim `Layout::new` refuses negative strides (false: `Layout` accepts them; `flip`/negative-step slices produce them). `lib.rs:53` and module docs still call tensordot "view-only tier". Tracker: **S6, S7, T3**.

### 3.6 `matmul`

- **Core shape rules** are shared with BLAS and accept arbitrary batch rank, broadcast/stepped batches, offsets. Probes `matmul_stepped_batched` and `matmul_broadcast_batch` pass on both. Broadcast along a matmul axis (stride 0, extent >1) is a semantic error on both devices.
- **Naive batch rank 16 (S8)**: `drivers/naive.rs:29,179-186` refuses `batch rank > 16`, counting singleton axes: `cuda matmul: the batch part has rank {rank}, over the limit of {16} of the naive kernel`. Probe `matmul_batch_rank17_i32` (17 singleton batch axes + `[2,4]×[4,5]`) → refused at `naive.rs:181`; probe `matmul_batch_rank17_f64` → ok (cuBLAS serves unit batch axes). Integer/mixed triples have no cuBLAS/tiled route, so they fail even with all-singleton batch; non-affine batches, matmul-axis broadcasts/negative strides, output n-stride ≠ 1, or disabled routes can also leave only naive. Empty output (`m==0 || n==0 || n_batch==0`) returns early; `k==0` still dispatches. `matrix_power` calls whole-stack matmul, so it inherits the cap only for non-affine/rank >16 stacks; `pinv` uses per-slice 2-D matmul and is unaffected. BLAS has no batch-rank cap.
- **Driver gates (S9)**: cuBLAS args decline non-affine batch, non-positive matmul-axis stride with extent >1, any stride/dim/n_batch > i32, output n-stride ≠ 1, or no unit-stride axis (`drivers/cublas_args.rs:105-140`); tiled declines non-f32/f64, dims > i32, row tiles/`n_batch` >65535, non-affine batch, no unit-stride axis (`drivers/tiled.rs:238-269`). Under default `Effective` and batch rank ≤16, tiled/naive fallback covers every admitted shape; exotic layouts fail only when routes are disabled or `Emulated` is selected, with route-named errors (`drivers/mod.rs:757-814,950-960`). The docs overstate totality (`matmul/doc.md:219,836-844`).
- **Invalid-empty validation**: `matmul_inner` calls `resolve_geom` before the empty early return (`inner.rs:35-38`), so CUDA errors on mismatched shapes with an empty output; OpenBLAS in-place drivers return before shape checks (`crates-device/rstsr-openblas/src/matmul.rs:195-199,350-354`). CUDA is stricter only for invalid inputs; allocating `rt::matmul` validates on both. Untested.
- **i32 limits**: CUDA legacy i32 drivers use `i32::try_from` and refuse; OpenBLAS raw wrappers truncate with `as` (theoretical, unallocatable sizes; generic i64 X routines unbounded). Untested.

Tracker: **S8, S9, T2, T4**.

### 3.7 `rt::linalg` (23 entries)

**No shape or stride rule where BLAS accepts and CUDA refuses, or vice versa, at the entry tier** (findings/03 §4). Both use `rstsr-linalg-traits/src/stack.rs` and the same core conversion helpers:

- Arbitrary batch rank, broadcast/stepped batches, padded/gapped/offset/doubly-strided views, transposed slices; per-slice square/rectangular/empty rules and messages identical.
- Immutable inputs: whole-stack contiguous copy in device order. Mutable in-order (`c_prefer`/`f_prefer`, including padded/gapped/offset): consumed in place. Off-order/doubly-strided mutable: work-buffer copy; **writeback** for `cholesky`, `cho_factor`, `eigh` (vectors), `inv`, `lu_factor`, `matrix_power`, and solve-`b`; **left untouched** for `det`, `qr`, `ldl`, `lu`, `eigvalsh`. `solve_symmetric` never writes `a` (shared; a shared test comment is stale). `cho_factor` cleans the unused triangle only for immutable input (shared).
- Solves: `b` rank `a_rank` or `a_rank−1`, batch broadcast; mutable `b` must already fit the broadcast batch (`solve: in-place solve cannot grow b's batch ...`); mutable `a` growth refusal in `solve_symmetric`. Shared with BLAS.
- Empty: 0×0, empty batch, 0×N/N×0, empty RHS return shape-consistent results without driver calls; covered by CUDA `empty_systems_take_the_early_returns`.
- Fresh outputs follow device-default order on both; input preference only controls in-place eligibility.
- Probes: `cholesky_strided_view` (eye 8×8 step 2 → 4×4), `eigh_transposed_offset` (eye 6×6 step 2 → 3×3 transposed), `svd_strided_view` (8×10 step 2 → 4×5) all pass on both; `ldl_complex_hermitian` c64 passes on 13.4.
- **Route/toolkit gates, not shape**: `gesdd` refused (use `gesvd`), `ev`/`gv` refused, subsets refused on both, Hermitian `Xhetrf` toolkit gate, `lu_solve` `p=None` invalid-value, compute policy. See [FEATURE-GAPS](FEATURE-GAPS.md) §3 and findings/03 §3.4.
- **Caveats**: negative-stride linalg/matmul inputs are untested and generic strided copy packs strides as `u64` (`kernels_ops.rs:25,34`) → S13. Entry-level padded/doubly-strided tests are uneven (missing for `svd`, `svdvals`, `eigh`, `eigvalsh`, `pinv`, `solve_general`, `solve_symmetric`, `solve_triangular`, `cho_solve` factors); off-order-untouched is not asserted for `det`/`qr`/`eigvalsh`; `matrix_rank` `rtol` must broadcast to batch shape (shared); `norm` materializes non-c/f-contig input (copy, declared deviation). `qr`/`det` docs say "input destroyed" without the off-order caveat; `flip_trans` comment understates copies.

Tracker: **S10, S13, S14, D9, D10, T2, T4**.

---

## 4. Same on both devices / not CUDA gaps

- Zero-size `allclose` (`InvalidValue`), zero-size `min`/`max`, `allclose_axes` `unimplemented!()`, `OpIsCloseAPI` CPU-only, integer `mean` unsupported.
- Broadcast destinations refused by core (`vecdot_from`, `tensordot_from`); `einsum_with_output` has no BLAS counterpart.
- Shape preconditions: equal contracted extents, `outer` output shape, square rules, solve `b` rank/row, matrix-rank `rtol` broadcast, etc.
- Borrowed-slice `asarray` (`&[T]`) and `mapv` are CPU-only API patterns (`Raw = Vec<T>` / host closure), not CUDA features to import; they block some shared tests (e.g. `test_cross`, parts of `test_where`, `test_diff`).
- CUDA-only extras not compared against BLAS: `cuda::einsum`, `ext_tensordot`, `CudaSyncAPI`, CUDA driver seams.

---

## 5. Test coverage and stale exclusion reasons

- Enabled shared core subset: 249 tests (`entry_row_cuda.rs:41-198`); runtime skips: only the two transposed-NaN arg tests. Excluded: 32 shared files / 256 tests (30 `core_func` + `issue_7`/`issue_77`). Findings/05 §3 audits all 29 rows: 12 accurate, 6 partial, 6 stale/misleading, 1 partly stale, 4 omitted files.
- Most important stale/imprecise reasons (details in findings/05 §3 and TRACKER T1):
  - `test_diff` ("integer diff assignment path"): integer `diff` works (our probe matches BLAS); real blocker is `mapv` at `test_diff.rs:84`.
  - `test_clip` ("integer/unsigned bounds incomplete"): same-dtype integer clip works; blockers are mixed-promotion bounds.
  - `test_arithmetic` ("integer/unsigned power and negation"): blocker is mixed-width `pow` (`i8×i16→i16`); no `rt::neg` in the file.
  - `test_cumulative` ("integer ... scan forms"): plain integer scans work; blocker is `_dtype` scans (`OpCumSum/CumProdDtypeAPI`, F19/F20; `test_with_dtype` uses u64/i64 accumulators).
  - `test_trace` / `test_vecdot` ("only f32/f64 reductions"): all four `test_trace` tests are i32 (`ReduceAcc`); stacked f64/c64 trace works (probe). Vecdot has complex/empty/layout issues (C1, C2, S4).
  - `test_where`: mixed-dtype is real; "borrowed-input where" is borrowed `asarray`; same-dtype where (incl. half/complex/views) works.
- Hardware-test gaps for permissive paths: rank>4 generic fallback (only rank-5 fill and rank-6 allclose), negative strides in reductions/args/scans/cross, broadcast keep axes, ColMajor reductions/args/scans, `vecdot` custom destination, arg multi-axis C-order acceptance, cross generic refusal, negative-stride linalg/matmul, rank>16 matmul/`matrix_power`, invalid-empty `matmul_from`, allclose/min-max zero-size. Findings/02 §6.2, findings/03 §3.6, findings/05 §5.
- Enabled shared tests are narrow (`test_matmul` i32 only, no half/complex/i128/mixed promotion/bitwise/scan/integer reductions); CUDA capability traits are covered mainly by `entry_develop` tests, not shared conformance.

---

## 6. Fix ideas and open questions

| Restriction | Fix idea | Tracker |
|---|---|---|
| Gapped reduction blocks; arg C-order | Add a generic packing/fallback path (copy contracted block or whole operand) for `classify_reduce_k`/`classify_reduce`/arg; or document exact refusal boundary. `to_contig` is the current workaround. | S1, S3 |
| `vecdot` broadcast/non-unit-stride/gapped/mismatch | General contraction kernel or route through cuTENSOR; or pack operands; also fix empty (write identity) and fix/narrow complex. | C1, C2, S4 |
| `cross` rank-generic | Add generic plan walk like `where`/`clip`; add classifier test. | S5 |
| cuTENSOR negative strides | Materialize flipped operands/output before descriptor (as done for stride-0 on old-cuTENSOR declines); add optional fallback for no-library/small cases. | S6 |
| `einsum` NoOptimize >3 operands | Auto-split into pairwise/trinary steps, or document; tests. | S7 |
| Naive matmul batch rank 16 | Loop/chunk batch in the naive kernel or raise the limit; decide singleton-axis treatment; add rank-17 tests; fix docs. | S8 |
| Negative-stride linalg/matmul | Probe first (`u64` stride packing); then add tests or fix copy. | S13 |
| Test coverage | Split multi-blocker files; add the missing hardware/classifier tests; fix exclusion reasons. | T1, T4, T5 |

Open questions for maintainers (full list in findings/02 §7, findings/03 §5, findings/05 §6):
1. Should `vecdot` convention be "pack to temporary when unplannable" or "materialize with `to_contig`" (README calls them current backend gaps; test comments call packing the eventual answer)?
2. Is the reduction contracted-block rule (one arbitrary linear run, any direction/axis order) deliberate and to be documented?
3. Should size-1 kept axes be skipped in `output_step` to remove the conservative vecdot over-refusal?
4. Should non-unit/gapped/broadcast reduction/arg layouts get a fallback, or a clear documented refusal?
5. Should `cross` get a generic floor (like `where`/`clip`)?
6. Materialize negative-stride cuTENSOR operands, or document "non-negative strides" and fix all docs/comments?
7. Should the naive matmul rank limit ignore size-1 batch axes, or should integer rank-17 singleton batches be served/refused by contract?
8. Should `matmul_from` validate before the empty return (CUDA) or keep BLAS's skip?
9. Should `vecdot` complex be supported (conjugation + complex-safe shuffle) or explicitly refused by bound?
10. Should negative-stride linalg inputs be supported/documented? Probe the `u64` stride-pack path first.

**Snapshot note:** 2026-12-15, `rstsr` `a73ec1cd`. Re-run `scripts/trait_inventory.py` and `probes/shape_stride` before reuse. Actionable checklist: [TRACKER.md](TRACKER.md).

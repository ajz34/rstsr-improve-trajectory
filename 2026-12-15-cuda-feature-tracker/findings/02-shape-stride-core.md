# 02 — Shape and stride permissiveness of CUDA core ops

**Question (Q3a).** For the CUDA core tensor surface (everything outside `linalg`'s 23
LAPACK-like entries and the `matmul` driver chain), which input shapes, ranks and memory
layouts does it accept, which does it refuse, and how does that compare with the BLAS device
(`DeviceOpenBLAS`, whose core ops are the shared `DeviceRayonAutoImpl` implementations)?

**Audit date:** 2026-12-15
**Audited state:** `rstsr` at `a73ec1cd`, working tree clean. This is a static, read-only audit
of source, docs and tests. No `cargo build`/`cargo test` and no GPU run were performed for this
work item; every statement is sourced from the code at that commit, and statements that are
inferred from the code rather than pinned by a test are marked as such.
**Scope:** CUDA core ops only — creation/manipulation, elementwise/where/clip, reductions and
arg reductions, scans, advanced indexing, assignment/casts, format/transfer, outer/cross/vecdot,
tensordot/einsum, tril/triu, allclose. `linalg` entries, matmul driver internals and
dtype-coverage details are tracked by the sibling findings; dtype bounds are mentioned only where
they gate a shape/stride path.
**Path key:** `CUDA/` = `crates-device/rstsr-cuda/src/`, `TESTS/` =
`crates-device/rstsr-cuda/tests/`, `CORE/` = `rstsr-core/src/`, `CORETESTS/` =
`rstsr-core/tests/core_func/`, `BLAS/` = `rstsr-core/src/feature_rayon/auto_impl/`, `NATIVE/` =
`rstsr-native-impl/src/`, `COMMON/` = `rstsr-common/src/`. All paths are relative to the `rstsr`
checkout root.

## Bottom line

1. **CUDA core ops are overwhelmingly shape- and stride-permissive.** Elementwise,
   `where`, `clip`, `fill`, `assign`, copies, `astype`, `outer`, `allclose`, `tril/triu`,
   `cumsum`/`cumprod`, the unary and pair reductions, `index_select`/`index_put` and all
   layout-only manipulation accept arbitrary rank, arbitrary strides, nonzero offsets, negative
   strides and stride-0 broadcast axes. Two mechanisms carry this: squashed-axis planned kernels
   for up to four axes (`CUDA/kernels/plan.rs:132-200`) and a runtime-rank, runtime-stride
   generic kernel fallback (`CUDA/kernels_ops.rs:737,786,852,1049,1202,1277,1351`) for the cases
   the plan cannot squash. No core op requires C- or F-contiguity of an operand.
2. **Layout refusals are confined to five places:** the reduction planner
   (`CUDA/kernels/reduce_plan.rs:231-240,348-356`), the arg-reduction logical-order check
   (`CUDA/kernels/reduce_arg.rs:298-308,342-351`), the vecdot planner
   (`CUDA/kernels/reduce_plan.rs:459-617`), the cross rank-generic plan refusal
   (`CUDA/kernels/elementwise.rs:547-551`), and the cuTENSOR negative-stride descriptor refusal
   (`CUDA/cutensor_wrap/descriptor.rs:31-55`). The error strings and exact trigger conditions are
   listed in §3.
3. **`tensordot`/`einsum` are the only core ops that need an external library.** They require
   loadable `libcutensor` (`CUDA/einsum/tensordot.rs:46-51`, `CUDA/einsum/tensor.rs:111-115`) and
   refuse negative-stride operands *and outputs* (`CUDA/cutensor_wrap/descriptor.rs:42-46`).
   Several docs still say outputs may have "any strides" (`CUDA/einsum/tensordot.rs:30`,
   `CUDA/einsum/tensor.rs:51,175`, `CUDA/einsum/doc.md:110,187,328-330`) and two comments give a
   false reason ("`Layout::new` refuses negative strides"):
   `CUDA/einsum/parse.rs:182-184`, `CUDA/einsum/doc.md:384-387`.
4. **Two real bugs/weak spots were found in `vecdot`:** (a) a zero-length contraction returns
   an *unwritten* result (`CUDA/kernels/reduce.rs:194-196` early-returns; fresh storage is
   uninitialised in `CORE/tensor/linalg/vecdot.rs:299-305`), whereas the CPU/BLAS kernel writes
   the zero identity (`NATIVE/cpu_serial/vecdot.rs:88-102,148-162`); (b) complex vecdot is not
   servable with the current kernel: `(@T@)0` cannot compile for the complex struct (no
   converting constructor, `CUDA/kernel.rs:65-69`), and even if it did the kernel never
   conjugates the first operand, while the CPU/BLAS implementations do
   (`NATIVE/cpu_serial/vecdot.rs:96,134,151,159`). Also, unlike the CPU/BLAS device, the CUDA
   trait impl is same-dtype only (`CUDA/operators.rs:848-894`). Details in §3.5/§5.
5. **Contrast with `DeviceOpenBLAS`:** the shared `DeviceRayonAutoImpl` core kernel bodies
   (`NATIVE/cpu_rayon/*`, wrapping `rstsr-native-impl` iterators plus
   `translate_to_col_major(..., K)`) accept arbitrary layouts for every family they implement and
   have **no** layout-planner refusals. The BLAS device additionally implements several families
   CUDA omits entirely (sort/argsort, unique/isin, nonzero, searchsorted,
   take/put_along_axis, mask index, array_index, unraveled arg, pack/unpack tri, scan `_dtype`
   variants). The genuine BLAS↔CUDA differences in shape/stride behaviour are therefore:
   vecdot's planner refusals, complex conjugation and empty identity; the cuTENSOR dependency
   and negative-stride refusal for `tensordot`/`einsum`; the absent families; and the two
   `allclose_axes` stubs (unimplemented on both).
6. **Test coverage of the permissive paths is good but not exhaustive.** The shared core test
   subset (249 tests, `TESTS/entry_row_cuda.rs:41-203`) and the heavy `entry_develop` files cover
   the common strided/transposed/offset/flipped/broadcast cases; rank>4 generic fallback is
   hardware-tested only for `fill`/`full` (rank 5) and `allclose` (rank 6); negative strides for
   reductions, args, scans and cross are not hardware-tested; several refusal messages are
   pinned only by unit tests (no GPU needed); and the README's exclusion reasons for
   `test_vecdot`, `test_trace`, `test_diff` are stale or incomplete (§6.3).

---

## 1. Layout vocabulary used below

- **Dense C/F** — unit-stride C-order or F-order block, no gaps.
- **K-order** — the axis permutation induced by a layout's memory order
  (`layout_for_array_copy(.., TensorIterOrder::K)`, `COMMON/layout/rearrangement.rs:169-221`).
  Fresh reduction/arg/scan outputs follow it so their strides match the CPU devices exactly.
- **Arbitrary / strided / offset / negative / broadcast** — a view whose strides are any
  non-negative or negative integers allowed by `Layout::new` (bounds checked against the buffer;
  negative strides with an offset that keeps the index bounds inside the allocation are valid),
  possibly with stride-0 axes (`broadcast`/`broadcast_to` views). Contrary to two stale comments
  inside the einsum module (`CUDA/einsum/parse.rs:182-184` and `CUDA/einsum/doc.md:384-387`),
  `Layout` does carry negative strides: hardware tests build them
  (`TESTS/entry_develop/test_kernels.rs:355-371` `elementwise_negative_stride`,
  `TESTS/entry_develop/test_device_basic.rs:300-305` reversed 1-D slice, and the reversed views
  in `TESTS/entry_develop/test_tri.rs`).
- **Planned vs generic.** `plan_operand` (`CUDA/kernels/plan.rs:132-200`) drops size-1 axes,
  merges adjacent axes that are contiguous with each other and has a fixed stack of four axes.
  When more than four unsquashable axes remain (`:161-163`), or when all axes are size 1 and
  `n > 1` (`:190-200`), it returns `OperandPlan::Generic` and the dispatcher chooses the
  runtime-rank kernel. Planned variants are `Flat` (step 1), `Narrow` (fits 32-bit offset
  arithmetic, `plan_variant`) and `Wide`; `plan.rs::tests::deep_rank_falls_back` (`:454`) pins
  the fallback decision on the host.
- **Errors.** `InvalidLayout` is used both for malformed call contracts and for "valid layout
  this kernel cannot serve"; `UnImplemented` is used for "this backend does not support it yet".
  The table in §3 distinguishes them, because the README describes the exclusions as "current
  backend gaps".

## 2. Operation matrix

Legend: **FULL** = arbitrary rank/strides/offset/negative/broadcast accepted (subject only to
normal shape-precondition checks such as equal contracted extents); **PARTIAL** = has documented
layout refusals; **ABSENT** = trait not implemented on `DeviceCuda`. "BLAS" = `DeviceOpenBLAS`
via `DeviceRayonAutoImpl`; "same" means it accepts the same layout space with no extra planner
refusal. "Hardware test" points to the `entry_develop` coverage discussed in §6.

| # | Family | CUDA shape/stride verdict | Refusals / caveats (see §3) | CUDA evidence | BLAS comparison | Hardware test |
|---|---|---|---|---|---|---|
| 1 | Layout-only manipulation: `transpose`/`swapaxes`/`permute_dims`/`moveaxis`, `broadcast`/`broadcast_to`/`broadcast_shapes`, `expand_dims`, `squeeze`, `atleast_1d/2d/3d`, `matrix_transpose`, `flip`, `diagonal` view | FULL (no CUDA op at all; pure `Layout` rewrite) | `Layout::new` validity only (e.g. reshape view conditions); invalid axes | `CORE/tensor/manipulation.rs`; `flip` narrows the axis with `slice!(None, None, -1)` (`CORE/tensor/manipulation/flip.rs:20`) | same; pure common layer | enabled shared `manipulation` tests (`test_broadcast`, `test_expand_dims`, `test_flip`, `test_moveaxis`, `test_squeeze`, `test_transpose`); `TESTS/entry_develop/test_kernels.rs:355-371` negative strides |
| 2 | `reshape`/`flatten` (view when possible, else copy) | FULL | View path falls back to a copy when the layout cannot be viewed; copy path is the generic assign (§5) | `CORE/tensor/manipulation/reshape.rs`; copy path `reshape.rs:149-163` through `OpAssignArbitaryAPI`; tests `TESTS/entry_develop/test_kernels.rs:398-436` (strided `swapaxes` reshape, flatten, ColMajor) | same | enabled `manipulation::test_reshape`, `test_to_contig`; hardware rank/shape-change tests |
| 3 | Creation: `zeros`/`ones`/`full`/`empty`, `arange`, `linspace`, `eye`, `from_scalar` | FULL over shapes (outputs dense in device order; `arange`/`linspace` 1-D only, as on CPU) | `arange` zero step: `InvalidValue` "arange step must be nonzero" (`CUDA/creation.rs:127`); `eye` fills a diagonal layout, accepted by `fill` | `CUDA/creation.rs`; `CORE/tensor/creation.rs:925-949` (eye); `TESTS/entry_develop/test_ops_wave.rs:506-522` (rank-5 permuted fill, rank-5 `full`) | same; CPU creation delegates to host loops/rayon | enabled `creation` tests (`test_arange`, `test_eye`, `test_full`, `test_linspace`, `test_ones`, `test_zeros`) |
| 4 | Creation-from-tensor / combining: `concat`, `stack`, `vstack`, `hstack`, `unstack`, `meshgrid`, `diag`, `from_nested_array` | FULL for all input layouts; fresh outputs dense in default order | shape rules are tensor-tier (same non-cat dims etc.); `diag` accepts 1-D/2-D only (`InvalidLayout` otherwise) | `CORE/tensor/creation_from_tensor.rs`; `diag` via assign over a diagonal view (`:166-196`); tests `TESTS/entry_develop/test_ops_wave.rs` array/assembly cases | same | enabled `creation_from_tensor` tests (`test_atleast`, `test_concat`, `test_diag`, `test_hstack`, `test_meshgrid`, `test_stack`, `test_unstack`, `test_vstack`) |
| 5 | `assign` (same shape), `assign_arbitary` (shape/rank-changing positional zip), `to_contig`, `to_layout`, `into_owned`, `into_flip`, `copy`/`clone` | FULL; any source and destination layouts (broadcast destination rejected by core; broadcast source handled by core broadcasting where allowed) | Alias guard: `InvalidValue` "copy source and destination alias with different layouts" (`CUDA/kernels/elementwise.rs:1181-1193`); shape-changing semantics follow device default order (`CUDA/assignment.rs:52-84`), matching CPU; broadcast destination refused by core (`CORE/tensor/assignment.rs:125,256`) | `CUDA/assignment.rs:37-200`; `CUDA/kernels_ops.rs:135-206` (`copy_same_dtype`, runtime-rank zip), `:253-300` (`copy_cast`), `:1049-1092` (`copy_dispatch_generic`); `CUDA/kernels/elementwise.rs:1165-1193` | same (iterators; `BLAS/assignment.rs:4-38`, `NATIVE/cpu_rayon/assignment.rs`) | enabled `to_contig`/`to_layout`; `TESTS/entry_develop/test_kernels.rs:398-490`; `test_ops_wave.rs:380-425` transpose copy, layout matrix |
| 6 | Elementwise: binary (arith/cmp/bitwise/logical/`ext_*`), unary family (abs/sign/square/floor/ceil/trunc/round/real/imag/conj/signbit/positive/isnan/etc.), scalar forms, in-place (`_mut`/`op_mutc_*`), compound-assign | FULL, all ranks, all layouts; planned ≤4-D + runtime-rank generic fallback | None for layout. Dtype bounds vary (same-type/promoting families, half/int/transcendentals are dtype rows, not layout rows; e.g. in-place `abs`/`real`/`imag` require same-type dtype: `CUDA/operators.rs:537,571,603`) | `CUDA/kernels/plan.rs:132-200`; `CUDA/kernels/elementwise.rs:417-441` (binary + generic), `:625-645` (unary), `:778-800` (scalar); generic bodies `CUDA/kernels_ops.rs:737-958`; trait impls `CUDA/operators.rs` | same layout space; BLAS promotes mixed/scalar operands via `DTypePromoteAPI` while CUDA has largely same-dtype kernels (documented at `CUDA/lib.rs:27-39`) | enabled `operators` comparison subset; `TESTS/entry_develop/test_kernels.rs:355-371`; `test_ops_wave.rs:299-377` layout matrix and regressions `:449-1085`; `test_reduce_complex.rs` |
| 7 | `where` (condition + 2 tensors, condition + tensor + scalar, condition + 2 scalars, etc.) | FULL for all three operands and condition (rank>4, stepped, flipped, offset, broadcast condition) | Same-dtype only: `impl OpWhereAPI<T, T, D>` (`CUDA/kernels/ops_ternary.rs:19-76`); mixed-dtype/broadcast-promotion `where` is a compile-time gap, not a layout gap | planned `CUDA/kernels/elementwise.rs:1680-1862`; generic floors `CUDA/kernels_ops.rs:1202-1345`; `TESTS/entry_develop/test_ops_wave.rs:351-372` (where inside the layout matrix), `:523-573` (`regression_where_strided_condition`), `:449-504` (scalar arms) | FULL, with promotion (`BLAS/op_quaternary_common.rs:22-131`, generic loop `NATIVE/cpu_rayon/op_with_func.rs:455+`) | `TESTS/entry_develop/test_ops_wave.rs`; shared `test_where` is compile-excluded for mixed-dtype/borrowed forms (§6.2/§6.3) |
| 8 | `clip` (lower/upper tensor or scalar in any combination) | FULL, all layouts; planned + generic floor; scalar bounds need not be contiguous | Same-dtype only: `impl OpClipAPI<T, T, T, D>` (`CUDA/kernels/ops_ternary.rs:78-151`); integer/unsigned bound gaps are dtype exclusions; internal `clip2s_out_launch` generic assert (`CUDA/kernels/elementwise.rs:2054`) is unreachable because generic operands are routed to `clip_generic` first | `CUDA/kernels/elementwise.rs:1867-2031`; `CUDA/kernels_ops.rs:1351-1498` (`clip_generic`); `TESTS/entry_develop/test_ops_wave.rs:373-376,574-610` | FULL with promotion (`BLAS/op_quaternary_common.rs:133-220`) | `TESTS/entry_develop/test_ops_wave.rs`; shared `test_clip` compile-excluded for dtype bounds (§6.3) |
| 9 | `allclose`/`allclose_f` | FULL: arbitrary rank (including 6-D unsquashable), broadcast operands, stepped/flipped/offset, mixed dtypes via promotion, integer magnitude; grid handled by a fixed block-cap kernel, not refused | (a) zero-size input: `InvalidValue` "zero-size array is not supported for allclose" (`CUDA/reduce_ops.rs:787`); (b) `allclose_axes` is `unimplemented!` (`CUDA/reduce_ops.rs:806-816`); (c) half tolerance: `UnImplemented` "half tolerance type is not supported for CUDA isclose" (`CUDA/kernels/exprs.rs:307`) | `CUDA/reduce_ops.rs:765-816`; `CUDA/kernels/isclose.rs:85-207`; `TESTS/entry_develop/test_allclose.rs:40-275` (tolerance, broadcast, strided/flipped, rank-6 generic fallback, grid cap, mixed dtypes, integer magnitude, zero-size refusal at `:269`) | FULL; zero-size also refused (`BLAS/reduction.rs:857`); `allclose_axes` also `unimplemented!` (`BLAS/reduction.rs:871-880`; CPU-serial `CORE/device_cpu_serial/reduction.rs:786-795`) | `TESTS/entry_develop/test_allclose.rs` |
| 10 | Unary reductions: `sum`/`prod`/`mean`/`l2_norm`/`min`/`max`/`all`/`any`/`count_nonzero`, `sum_bool`, dtype variants (`sum_dtype`, `mean_dtype`, `var_dtype`, …), `var`/`std` | **FULL for accepted layouts; PARTIAL overall**: arbitrary rank, keep axes broadcast or negative, zero-size, empty output and >4-D operand all accepted; output is dense K-order exactly as CPU | Three planner refusals (`CUDA/kernels/reduce_plan.rs:235-240,324-325,348-356`) — §3.1; grid > u32 (`CUDA/kernels/reduce_unary.rs:514,549`, `CUDA/kernels/reduce_pair.rs:344`); complex→real accumulator `UnImplemented` (`CUDA/reduce_ops.rs:372-382`); min/max zero-size `InvalidValue` (`CUDA/reduce_ops.rs:308,321,340,352`); min/max dtype `num::Float` only (`:298-303,330-335`) | `CUDA/reduce_ops.rs:1-180`; `CUDA/kernels/reduce_plan.rs:231-418,436-450`; `CUDA/kernels/reduce_unary.rs`, `reduce_pair.rs`; `TESTS/entry_develop/test_kernels.rs:820-1146,2040-2161`; `TESTS/entry_develop/test_reduce_complex.rs` | FULL, no planner refusals; zero-size min/max/allclose parity (`BLAS/reduction.rs:52,72,96,116,857`); `NATIVE/cpu_rayon/reduction.rs:120-260` handles arbitrary layouts | enabled reduction subset (all/any/argmax/argmin/count_nonzero/mean/nanarg*/std/var); CUDA develop reduce family; complex reduce tests |
| 11 | Arg reductions: `argmax`/`argmin`/`nanargmax`/`nanargmin` (all + axes, raveled index) | **FULL for accepted layouts; PARTIAL overall**: arbitrary rank, keep axes, offset/stepped/single broadcast contracted axis, C-ordered multi-axis contracted block accepted; empty *output* legal | Inherits §3.1 refusals, plus the contracted-block logical-order refusal §3.2; empty contracted axis `InvalidValue` "empty sequence is not allowed for reduce_arg" (`CUDA/arg_ops.rs:64,112`); all-NaN `InvalidValue` "All-NaN slice encountered" (`CUDA/arg_ops.rs:89,114`); complex dtype excluded by `CudaCmp` (`CUDA/dtype.rs:87-102`); `OpUnraveledArgMinAPI`/`OpUnraveledArgMaxAPI` absent (`CUDA/arg_ops.rs:24`; `CUDA/reduce_ops.rs:48`) | `CUDA/arg_ops.rs`; `CUDA/kernels/reduce_arg.rs:298-374`; `TESTS/entry_develop/test_kernels.rs:1616-1759` | FULL, no planner refusals; also implements unraveled arg (`BLAS/reduction.rs:747-772`) | enabled `argmax`/`argmin`/`nanargmax`/`nanargmin`; two runtime skips only (`TESTS/entry_row_cuda.rs:8-13`); `test_kernels.rs:1616-1759` |
| 12 | Scans: `cumsum`/`cumprod` (+`include_initial`) | FULL: any rank, any scan axis, transposed/stepped/offset/broadcast/negative scan axis accepted, zero-size handled; fresh output layout computed by the same probe + K-order rule as CPU | Grid > u32: `UnImplemented` "cuda {op}: grid exceeds u32" (`CUDA/kernels/scan.rs:226`); dtype `CudaDType + CudaReal` (integers + f32/f64; excludes bool/half/complex; `CUDA/scan_ops.rs:84,105`); `OpCumSumDtypeAPI`/`OpCumProdDtypeAPI` absent (only `OpCumSumAPI`/`OpCumProdAPI` at `CUDA/scan_ops.rs:79-119`) | `CUDA/scan_ops.rs:1-119`; `CUDA/kernels/scan.rs:83-180`; `TESTS/entry_develop/test_kernels.rs:1760-1849` | FULL; also implements `_dtype` variants (`BLAS/reduction.rs:935-1035`) | CUDA develop scans; shared `test_cumulative` compile-excluded because `_dtype` forms are absent |
| 13 | `index_select`/`index_put` (host `&[usize]` indices) | FULL: arbitrary index-array layouts for source/dest/value; axis position arbitrary; rest-shape equality checked by rank and non-axis extents | Rest rank/shape mismatch `InvalidLayout` (`CUDA/adv_index_ops.rs:50-65`); output/value axis extent mismatch `InvalidLayout` (`:86-92,134-141`); out-of-range `IndexError` (`:96-104,143-150`); `index_put` duplicate indices `InvalidValue` (`:152-164`); select allows duplicate indices and empty indices | `CUDA/adv_index_ops.rs:47-174`; `CUDA/kernels/adv_index.rs`; `TESTS/entry_develop/test_kernels.rs:1890-1991` | FULL; BLAS has the same two plus much more (below) | CUDA develop indexing tests; shared `indexing` files compile-excluded |
| 14 | `take_along_axis`/`put_along_axis`, `mask_select`/`mask_fill`, `array_index`/`array_index_assign`, `nonzero`, sort/argsort, unique/isin, searchsorted | **ABSENT** on `DeviceCuda` (traits not implemented) | Compile-time trait bound (`CUDA/lib.rs:59-79`); `get_index`/`set_index` scalar access is present | `CUDA/lib.rs:45-79`; absence verified by no impls of `DeviceTakeAlongAxisAPI`, `DeviceMaskIndexAPI`, `DeviceArrayIndexAPI`, `OpNonzeroAPI`, `OpSortAPI`, `OpUniqueAPI`, `OpIsinAPI`, `OpSearchSortedAPI` in `CUDA/` | Implemented layout-generically: `BLAS/adv_indexing.rs:23-47`, `BLAS/array_indexing.rs:6-45`, `BLAS/take_along_axis.rs:6-45`, `BLAS/nonzero.rs:10-30`, `BLAS/sorting.rs:6-130`, `BLAS/set.rs:39-170`, `BLAS/searching.rs:8-30` | shared `indexing`/`searching`/`set`/`sorting` files compile-excluded; CUDA `get_index` covered by `TESTS/entry_row_cuda.rs:21-39` |
| 15 | `outer` | FULL: arbitrary 1-D operand layouts (offset, step, negative stride, broadcast); output shape checked; operands widened to stride-0 rank-2 and routed through the binary elementwise path | Output shape `InvalidLayout` "the outer-product output should have shape (a.len, b.len)" (`CUDA/linalg/outer.rs:30-35`); operand must be 1-D (tensor tier) | `CUDA/linalg/outer.rs:12-45`; `TESTS/entry_develop/test_kernels.rs:1149-1178` (`outer_vs_cpu`); enabled shared `linalg::test_outer` | FULL (`BLAS/outer.rs:3-27` → `NATIVE/cpu_rayon/outer.rs:8-60`) | `outer_vs_cpu`; enabled `test_outer` |
| 16 | `cross` | FULL for all operands/layouts that fit the planned walk: broadcast operands, stepped/offset/negative strides, any axis including the middle one, stacked shapes; fresh output dense in device order | `UnImplemented` "cuda cross: an operand needs the rank-generic plan walk, which this kernel does not have" (`CUDA/kernels/elementwise.rs:547-551`) when any collapsed operand is `Generic` (>4 unsquashable axes); `axis` extent 3 and shared axis are tensor-tier checks; dtype `CudaArith` (no bool/half) | `CUDA/linalg/cross.rs:8-37`; `CUDA/kernels/elementwise.rs:517-620`; `TESTS/entry_develop/test_kernels.rs:1181-1228` (`cross_vs_cpu`) | FULL (`BLAS/cross.rs:4-30` → `NATIVE/cpu_rayon/cross.rs:8-70`) | `cross_vs_cpu` (not the refusal); shared `test_cross` compile-excluded for borrowed-slice `asarray` (`TESTS/README.md:125`) |
| 17 | `vecdot` | **PARTIAL**: plain dense/strided/offset/transposed and C-ordered multi-axis output work; many contract shapes are refused (§3.5) | `InvalidLayout`/`UnImplemented` planner refusals at `CUDA/kernels/reduce_plan.rs:487-602`; grid `UnImplemented` (`CUDA/kernels/reduce.rs:202`); **empty contraction leaves result unwritten** (`:194-196`); complex not workable (`(@T@)0` at `:81`; no conjugation at `:86`); half/bf16 inferred to compile but unverified; `vecdot_from` output must be dense unit-step run (`reduce_plan.rs:487-499`); same-dtype only (`CUDA/operators.rs:848-894`; `DeviceExtVecdotAPI` absent) | `CUDA/kernels/reduce_plan.rs:420-617`; `CUDA/kernels/reduce.rs:55-260`; `CUDA/operators.rs:848-894`; `CORE/tensor/linalg/vecdot.rs:201-394`; `TESTS/entry_develop/test_kernels.rs:542-795` | FULL layout space + conjugation + empty identity (`BLAS/vecdot.rs:4-29` → `NATIVE/cpu_rayon/vecdot.rs:8-190`); bound `TA: ExtNum` excludes bool; mixed-dtype `TC` via promotion is supported by CPU/BLAS | `test_kernels.rs` vecdot lane-count sweep, offset view, refusals, multi-axis output; shared `test_vecdot` compile-excluded (stale reason) |
| 18 | `tensordot`/`einsum` | **PARTIAL**: served only through cuTENSOR (no fallback engine); arbitrary non-negative-stride views (including offset views, stride-0 inputs via materialisation retry), zero-extent short-circuits, arbitrary non-broadcast output order (`RowMajor`/`ColMajor`); output views must not be broadcast | `UnImplemented` "cuda tensordot: libcutensor is not loadable on this machine (no fallback engine)" (`CUDA/einsum/tensordot.rs:46-51`; einsum `CUDA/einsum/tensor.rs:111-115`); negative stride on any operand **or the output**: `InvalidValue` from descriptor (`CUDA/cutensor_wrap/descriptor.rs:42-46`); broadcast output `InvalidLayout` (`CUDA/einsum/tensordot.rs:52-57`, `CUDA/einsum/tensor.rs:52-58`); output shape mismatch `InvalidLayout` (`CUDA/einsum/tensordot.rs:58-63`, `CUDA/einsum/tensor.rs:59-65`); label/diagonal/mode limits (`CUDA/einsum/parse.rs:103,116-124,130-142,157`), step arity ≤3 (`CUDA/einsum/engine.rs:87-93,150-153`), exhausted compute policies (`:301-307`) (§3.6) | `CUDA/einsum/{tensordot,tensor,engine,parse,cache}.rs`; `CUDA/cutensor_wrap/descriptor.rs:31-55`; `CUDA/einsum/doc.md`; `TESTS/entry_develop/test_einsum.rs`; `test_kernels.rs:1455-1560` | BLAS has no external dependency and accepts arbitrary layouts and integer dtypes: view-GEMM fast path when legal, otherwise naive fallback (`BLAS/tensordot.rs:5-43`; `NATIVE/cpu_serial/tensordot.rs:98`; `NATIVE/cpu_rayon/tensordot.rs:12`); no negative-stride refusal | `test_einsum.rs` (offset/broadcast views, strided tensordot views, output forms/refusals, zero extents, operand layouts, col-major); `test_kernels.rs` tensordot view-only / col-major / hole; shared `test_tensordot` excluded for integer dtype |
| 19 | `tril`/`triu` | FULL: any batch axes, any matrix strides, negative strides, offsets, empty dimensions, k beyond bounds; view overloads copy to contiguous first then apply in place | ndim<2 `InvalidLayout` "tril/triu requires at least 2 dimensions" (`CUDA/kernels/tri.rs:92`); `OpPackTriAPI`/`OpUnpackTriAPI` **absent** on CUDA (no impls in `CUDA/`; BLAS `BLAS/op_tri.rs:4-55`) | `CUDA/kernels/tri.rs`; `CORE/tensor/creation.rs:3190-3260` (view copy vs `TensorMut` in place); `TESTS/entry_develop/test_tri.rs`; enabled shared `creation::test_tril_triu` | FULL; also pack/unpack tri | enabled `test_tril_triu`; `TESTS/entry_develop/test_tri.rs` (C/F, strided, reversed, generic floor, stacked, complex, extreme k); shared `operators::test_tri` excluded for pack/unpack |
| 20 | Formatting, scalar read, transfers: `Display`, `to_vec`, `to_scalar`, `to_cpu_vec`, `get_index`/`set_index`, `to_device` CPU↔CUDA, CUDA↔CUDA | FULL: any layout/rank/offset/negative/broadcast gathered logically; transfers copy the **whole raw buffer** preserving layout/offset; same-ordinal CUDA↔CUDA is a zero-copy relabel; cross-ordinal is a full dtod copy | `get_index`/`set_index` perform per-element sync and assert bounds (`CUDA/device.rs:708-750`); `[]` operator is only implemented for `Raw = Vec<T>` (not CUDA); `to_vec` is 1-D only (core rule) | `CUDA/format.rs:52-99`; `CUDA/cpu.rs:42-77`; `CUDA/conversion.rs:26-93,188-253`; `TESTS/entry_develop/test_device_basic.rs:192-325`; `TESTS/entry_develop/test_host_read.rs`; `CUDA/device.rs:708-750` | Host-resident: direct iterator/indexing; `to_device` copies; no gather step needed | `format_matches_cpu`, `format_strided_views_match_cpu`; `test_host_read.rs`; `test_device_basic.rs` |
| 21 | `fill`/`full` | FULL: any destination layout incl. rank>4, stepped, offset, negative, diagonal; scalar conversion by dtype | broadcast destination rejected by core (`CORE/tensor/assignment.rs:256`); dtype cast pairs per `DTypeCastAPI` | `CUDA/kernels/elementwise.rs:915-1000`; `CUDA/kernels_ops.rs:301-420`; `CUDA/assignment.rs:113-121` | FULL | `test_ops_wave.rs:506-522` (rank-5 permuted fill/full); `test_kernels.rs:116-133` fill/strided checks |
| 22 | `astype` | FULL for all input layouts (same dtype → view; different dtype → dense K-order copy in the input's memory order, matching CPU `order='K'`) | complex→real is refused at compile time by the missing `DTypeCastAPI` impl (same as CPU); `CUDA/kernels_ops.rs:228-229` has a defensive runtime `InvalidValue` "complex-to-real cast has no kernel" branch that the trait bounds do not reach | `CORE/tensor/astype.rs:18-52`; `CUDA/assignment.rs:100-126`; `CUDA/kernels_ops.rs:228-300` | FULL; complex→real also refused via missing `DTypeCastAPI` at compile time | enabled `dtype::test_astype`; `test_kernels.rs:457-490` `assign_same_size_cast_pairs` |
| 23 | `diff`, `trace` (composed tensor-tier routines) | `trace` = diagonal view + `sum`; `diff` = `into_owned`/`concat` + `sub` + assign. Both inherit only the reduction/copy limits above, so FULL for layouts given supported dtypes | `trace` needs `sum` on the element type (`ReduceAcc`), so integer `trace` cannot compile; `diff` needs `Sub` (CudaArith) and `OpAssignAPI`; shared tests for both are compile-excluded for reasons discussed in §6.3 | `CORE/tensor/diff.rs:8-120`; `CORE` trace implementation; `TESTS/README.md:124,127`; `CORETESTS/manipulation/test_diff.rs:84` (`mapv`) | FULL (native reductions cover ints) | shared `test_trace`/`test_diff` compile-excluded; not hardware-tested in CUDA `entry_develop` |
| 24 | `allclose_axes` | ABSENT/unimplemented (`unimplemented!` panic when `OpAllCloseAPI::allclose_axes` is called; `CUDA/reduce_ops.rs:806-816`) | Same on CPU/BLAS | `CUDA/reduce_ops.rs:806-816` | `unimplemented!` (`BLAS/reduction.rs:871-880`) | not tested (would panic) |

### 2.1 What "FULL" does *not* promise

"FULL" refers to shape/stride only. The following are separate dtype/feature gaps that make a
given call unavailable or divergent even though its layouts would be accepted; they belong to the
dtype findings and are listed only so this matrix is not misread:

- same-dtype vs promoting elementwise (`where`/`clip`/`maximum`/`minimum`/`pow`/`atan2` are
  same-dtype only; `ext_*` promote) — `CUDA/lib.rs:27-33`;
- transcendental unaries take f32/f64/complex only (CPU widens integers) — `CUDA/lib.rs:32-33`;
- integer/unsigned `pow`/negation and some clip bounds are incomplete — `TESTS/README.md:128-129`;
- `min`/`max` are `Float`-only (`CUDA/reduce_ops.rs:298-303,330-335`), and `ReduceAcc` covers
  f32/f64/c32/c64 (`CUDA/kernels/reduce_unary.rs:139-176`), so integer unary reductions are
  absent;
- scan `_dtype` variants are absent; scans accept real dtypes only;
- `outer`/`cross` require `CudaArith` (no bool/half);
- `vecdot` is same-dtype only on CUDA; complex is not workable and half/bf16 is unverified
  (§3.5);
- complex→real casts fail at compile time on both CPU and CUDA via the missing `DTypeCastAPI`
  impl (the CUDA runtime branch at `CUDA/kernels_ops.rs:228-229` is defensive).

---

## 3. Refusals in detail

All messages below are literals in the source (with format placeholders expanded where the
argument is known). "Reachable" means the refusal can be triggered through a public tensor-API
call; "defensive" means the condition is prevented by an earlier check on the same call path.

### 3.1 Reduction planner (`classify_reduce_k`) — all reductions and args

Shared by unary reductions (`sum`/`prod`/`mean`/`l2_norm`/`min`/`max`/`all`/`any`/
`count_nonzero`), pair reductions (`var`/`std`) and the arg reductions. Called from
`CUDA/reduce_ops.rs:126-141` (`reduce_axes_setup_k`) and `CUDA/arg_ops.rs`.

| Condition | Error | Literal | Evidence | Reachable | Recover |
|---|---|---|---|---|---|
| More than `MAX_KEEP_AXES = 32` output (kept) axes after splitting off the contracted axes | `UnImplemented` | `cuda reduce: {n} keep axes exceed the by-value map limit (32)` | `CUDA/kernels/reduce_plan.rs:124` (`MAX_KEEP_AXES`), `keep_map` `:231-240` | yes: reduce a rank-33+ tensor over one axis, or over no axis | reduce in stages, or reduce fewer axes |
| The contracted axes are not one contiguous arithmetic block: `block_run` (`:396-418`) sorts by `abs(stride)` and requires a run with constant step, allowing any axis order, any step > 1, a single broadcast contracted axis (stride 0, shape > 1) and negative steps; it rejects gaps between strides, repeated strides (shape>1), opposite directions, and more than one stride-0 contracted axis (shape>1) | `UnImplemented` | `cuda reduce: contracted part is not one contiguous block (shape {:?}, strides {:?})` | `CUDA/kernels/reduce_plan.rs:342-356`, `block_run` `:396-418` | yes: e.g. reduce over axes 0 and 2 of a C-order `[2,3,4,5]` tensor (strides 60,4 = gap 12), or two non-adjacent broadcast axes | materialise with `to_contig` (or reshape to merge the axes) |
| Output layout is not the K-order layout the caller is expected to allocate: `lo != layout_for_array_copy(lm, K)` | `InvalidLayout` | `cuda reduce: output shape is not K-order` / `cuda reduce: output strides are not K-order` | `CUDA/kernels/reduce_plan.rs:324-325` | defensive: `reduce_axes_setup_k` allocates `lo` from `layout_for_array_copy(&lm, K)` (`CUDA/reduce_ops.rs:126-127`); only a planner/caller bug could hit it | — |
| Reduction combine grid over `u32` | `UnImplemented` | `cuda {op}: combine grid exceeds u32` / `cuda {op}: grid exceeds u32` | `CUDA/kernels/reduce_unary.rs:514,549`; `reduce_pair.rs:344`; `reduce_arg.rs:366` | yes in principle (enormous outputs) | reduce in chunks |
| Output/plan inconsistency | `InvalidLayout` | `cuda {op}: plan has lanes={lanes}, block={block}` | `CUDA/kernels/reduce_unary.rs:552`; `reduce_pair.rs:347`; `reduce_arg.rs:369` | defensive (planner invariant) | — |

**What the planner deliberately allows** (important for the "permissive" claim):

- keep axes may be broadcast (stride 0) into the output: the kernel uses signed strides and
  `rstsr_keep_base` (`CUDA/kernels/reduce_unary.rs`), and the plan does not reject stride-0 keep
  axes;
- keep axes may have negative strides, any order, and any constant gap: the output is allocated
  dense K-order, so only the contracted part needs a run;
- contracted axes may be in any memory order, stepped, negative-stepped, or a single broadcast
  axis, as long as `block_run` accepts one linear run;
- a rank-0 contracted part (reduce over no axes, or 0-d input) is legal and means "copy" — the
  planner returns step 1 (`reduce_plan.rs:345-349`);
- empty contraction and empty output are legal (`:331-340`); the caller fills the identity
  (`CUDA/reduce_ops.rs:131-141`), matching CPU semantics for `sum`/`prod`/`mean`/etc.;
- zero-size inputs are accepted by `sum`/`prod`/`mean`/`l2_norm`/`all`/`any`/`count_nonzero`
  and turned into identity fills; only `min`/`max` refuse them, matching CPU/BLAS
  (`CUDA/reduce_ops.rs:308,321,340,352`).

**Reachable-but-unpinned:** the >32 keep-axes refusal, and any negative-stride contracted or
keep-axis acceptance (the code allows negative steps in `block_run` and signed strides in the
kernel), have no test at all — neither host nor GPU. The multi-axis-contracted-block
acceptance, the column-major contracted block, the `axes == []`/rank-0 copy and the
output-shape-order requirement are pinned by host unit tests in
`CUDA/kernels/reduce_plan.rs` (`mod tests` :627-1002; `mod tests_k` :1004-1138), and broadcast
keep axes / stride-2 contracted axes are covered by `tests_k`. The hardware reduce suite
(`TESTS/entry_develop/test_kernels.rs:820-1146,2040-2161`) covers C/F-order rank-3 reduces with
broadcast contracted and keep axes, keepdims, a stride-2 contracted axis, ragged splits and
output strides against CPU.

### 3.2 Arg reductions: contracted axes must enumerate in C-order

| Condition | Error | Literal | Evidence | Reachable |
|---|---|---|---|---|
| The contracted part is *logically* contiguous but its element enumeration is not C-order (e.g. a transposed 2-D block), so the flat index the kernel produces is not the index the tensor API ravels in | `UnImplemented` | `cuda argmax: the contracted axes are not contiguous in C-order (shape {:?}, stride {:?}), so the element enumeration order is not the order the returned index is raveled in; call \`to_contig\` on the operand first` (likewise `argmin`, `nanargmax`, `nanargmin`) | `CUDA/kernels/reduce_arg.rs:298-308` (`contracted_is_logical`), `:342-351`; called from `CUDA/arg_ops.rs:82-100` | yes, e.g. `argmax_axes` on `a.t()` over both axes; pinned by `TESTS/entry_develop/test_kernels.rs:1715-1759` |
| Defensive: the plan's contracted step disagrees with the layout's innermost stride | `InvalidLayout` | `cuda {op}: plan step {} disagrees with the layout's innermost stride {}; the index would be raveled over the wrong order` | `CUDA/kernels/reduce_arg.rs:353-363` | defensive (the two checks come from the same layout; only a classifier bug could disagree) |

Notes:

- `contracted_is_logical` accepts every C-contiguous arrangement, a stepped block (constant
  step 2), size-1 axes in any position, and rank-0/single-element contractions (no order to
  check); it rejects transposed and gapped arrangements. Host tests
  `reduce_arg.rs:471-492` pin those cases (`logical_order_is_the_c_order`).
- The two runtime-skipped shared tests
  (`reduction::custom_argmax_nan::test_nan_skipped`,
  `reduction::custom_argmin_nan::test_nan_skipped`; `TESTS/entry_row_cuda.rs:8-13`,
  `TESTS/README.md:141-150`) fail exactly on this check: they call `argmax`/`argmin` on a
  transposed tensor. The README's workaround (`to_contig` first) is the one named in the error.
- Other arg-refusals are shape/value preconditions, not layout: empty contracted axis
  (`CUDA/arg_ops.rs:64,112`), all-NaN slice (`:89,114`), and the dtype bound (`CudaCmp`;
  complex excluded).
- The `OpUnraveledArgMinAPI`/`OpUnraveledArgMaxAPI` rows (multi-index output) are absent; see
  `CUDA/arg_ops.rs:24` and `CUDA/reduce_ops.rs:48-50`. BLAS implements them
  (`BLAS/reduction.rs:747-772`).

### 3.3 Cross: no rank-generic plan walk

| Condition | Error | Literal | Evidence | Reachable |
|---|---|---|---|---|
| Any of the three operands' collapsed layouts (batch axes + non-cross axis + cross-axis slicing) needs the `Generic` fallback | `UnImplemented` | `cuda cross: an operand needs the rank-generic plan walk, which this kernel does not have` | `CUDA/kernels/elementwise.rs:517-551` (refusal at `:547-551`) | yes, with a high-rank scattered view (>4 unsquashable axes); **not pinned by any test** |

The normal dense, strided, stepped-stack, broadcast and middle-axis cases collapse to ≤4 planned
axes and work (`TESTS/entry_develop/test_kernels.rs:1181-1228`); low-rank contiguous operands
collapse to at most 2 (one batch, one cross axis). The refusal is therefore narrow, but its
condition is only in source, not in tests.

### 3.4 `outer`

Not a layout refusal: operand layouts are arbitrary. The only error is the output-shape check
`the outer-product output should have shape (a.len, b.len)` (`CUDA/linalg/outer.rs:30-35`),
reachable through a bad `outer_from` destination; fresh outputs always pass. The tensor tier
already requires 1-D operands.

### 3.5 `vecdot` planner and kernel

`classify_reduce` (`CUDA/kernels/reduce_plan.rs:459-617`) is the classifier for contractions
with two operands; the unary/pair families use `classify_reduce_k`. In order, it checks:

| # | Condition | Error | Literal | Evidence | Example / reachability |
|---|---|---|---|---|---|
| 1 | Contracted shapes differ | `InvalidLayout` | `the dimensions of a and b along the contracted axis should be the same` | `reduce_plan.rs:470-476` | also checked by the tensor tier (`CORE/tensor/linalg/vecdot.rs:284-289`) |
| 2 | `c` is not a broadcast of the operands' remaining parts | `InvalidLayout` | `layout of c is not a broadcast of a/b after axis sum` | `reduce_plan.rs:478-485` | via a bad `vecdot_from` destination |
| 3 | Output walk not a dense unit-step row-major run in shape order | `InvalidLayout` | `cuda reduce: output must be a contiguous run with unit step (rank {}, strides {:?})` | `reduce_plan.rs:487-499` | `vecdot_from` into a non-contiguous destination; fresh outputs are dense |
| 4 | `a`'s contracted part not one contiguous block | `UnImplemented` | `cuda reduce: contracted part is not one contiguous block (shape {:?}, strides {:?})` | `reduce_plan.rs:525-532` | gapped contracted axes; e.g. contract axes 0 and 2 of a 4-D operand |
| 5 | Same for `b` | `UnImplemented` | `cuda reduce: contracted part of b is not one contiguous block (shape {:?}, strides {:?})` | `reduce_plan.rs:538-545` | |
| 6 | `a` and `b` enumerate their live contracted axes in different orders | `UnImplemented` | `cuda reduce: the two operands enumerate the contracted axes in different memory orders ({live_a:?} vs {live_b:?}); the kernel pairs elements by position, so their contracted blocks must agree — bring one operand to the other's order (\`to_contig\`)` | `reduce_plan.rs:549-563` | pinned by `TESTS/entry_develop/test_kernels.rs:716-741`; the same test shows two equally-ordered F-blocks work |
| 7 | Operand keep part (`lam`/`lbm`) not a row-major run in shape order — this is where broadcast keep axes land (their stride is 0 after `broadcast_layout_to_first`, so `output_step` returns `None`) | `UnImplemented` | `cuda reduce: output part is not a row-major run in shape order (shape {:?}, strides {:?})` / `... output part of b ...` | `reduce_plan.rs:565-586` | `CORETESTS/linalg/test_vecdot.rs` `test_vecdot_broadcast`: `[2,1,2] · [1,2,2]` over the last axis is refused because a keep axis is broadcast |
| 8 | Neither a unit-stride contracted stream nor a unit-stride output stream | `UnImplemented` | `cuda reduce: no unit-stride run on either the contracted or the output axis (steps {step_a}/{step_b} in, {out_step_a}/{out_step_b} out)` | `reduce_plan.rs:594-602` | pinned by `vecdot_refuses_unplannable_shapes`: both operands sliced with step 2 on both axes |
| 9 | Grid over u32 | `UnImplemented` | `cuda vecdot: grid exceeds u32` | `CUDA/kernels/reduce.rs:202` | enormous output |
| 10 | Malformed plan | `InvalidLayout` | `cuda vecdot: plan has lanes={lanes}, block={block}` | `CUDA/kernels/reduce.rs:206` | defensive |

Behavioural notes on `classify_reduce` that matter for the matrix:

- `output_step` (`reduce_plan.rs:436-450`) requires **exact** row-major density in shape order.
  It does *not* skip size-1 axes, so a kept axis of extent 1 with a non-zero stride in the
  middle of an otherwise dense run can make the operand look gapped and be refused even though
  its element walk is a single run. This is a conservative over-refusal, not a wrong answer
  (inferred from the loop; not tested).
- A *multi-axis* keep part that is dense in shape order is accepted (e.g. rank-3 input
  contracted on the last axis leaves a `[4, 8]` keep block with strides `[64, 8]`);
  `vecdot_multi_axis_output_vs_cpu` (`test_kernels.rs:758-778`) pins this, and the disused
  refusal assertion was removed from the refusal test (comment at `test_kernels.rs:742-747`).
- The kernel needs one of the two streams to be unit-stride; it uses one `m` walk for both
  operands and `j * out_step` for the output.
- Host tests `reduce_plan.rs:627-1002` pin the classifier: `block_step_ignores_axis_order`,
  `multi_axis_contraction_is_one_run`, `column_major_contraction_is_admitted`,
  `empty_axes_is_a_copy`, `rank_zero_output_is_one_block`,
  `contraction_requires_one_enumeration_order`, `gapped_contraction_is_refused`,
  `stepped_on_both_sides_is_refused`, `non_contiguous_output_is_a_layout_error`,
  `strided_multi_axis_output_is_planned`, etc.

**Kernel/kernel-adjacent issues (not planner refusals, but visible in the same operation):**

1. **Empty contraction does not write the identity.** `vecdot_launch` returns immediately when
   `n_out == 0 || n_contract == 0` (`CUDA/kernels/reduce.rs:194-196`). The tensor entry point
   allocates result storage with `device.uninit_impl` (`CORE/tensor/linalg/vecdot.rs:296-305`)
   and never touches it, so `rt::vecdot(zeros([0]), zeros([0]))` returns an uninitialised
   scalar. The CPU/BLAS implementation writes the zero identity for the empty contraction
   (`NATIVE/cpu_serial/vecdot.rs:88-102,148-162`; every branch starts from `Zero::zero()`), and
   the shared `CORETESTS/linalg/test_vecdot.rs` `custom_vecdot::test_vecdot_empty` asserts
   `to_scalar() == 0`. This is a correctness/UB issue reachable from the public API; the shared
   `test_vecdot` file is compile-excluded, which is why the shared suite does not catch it.
2. **Complex is not servable.** The kernel body uses `@T@ acc = (@T@)0;` and
   `acc + a[...] * b[...]` (`CUDA/kernels/reduce.rs:81,86`). The complex prelude defines C++
   arithmetic operators (`CUDA/kernels/rstsr_complex.cuh:640-662`), but `rstsr_complex<T>` has no
   converting constructor from a scalar (`CUDA/kernel.rs:65-69`), so `(@T@)0` is ill-formed for
   `rstsr_c64`/`rstsr_c32` — NVRTC compilation fails. Even if that cast were fixed, the kernel
   never conjugates the first operand, while the CPU/BLAS device does
   (`NATIVE/cpu_serial/vecdot.rs:96,134,151,159`; `NATIVE/cpu_rayon/vecdot.rs:107,155,172,186`),
   and `test_vecdot_complex` expects the Frobenius inner product (`10 - 4j`). The trait impl
   bound is only `T: CudaDType` (`CUDA/operators.rs:848-894`), so Rust accepts the call and the
   failure happens at kernel compile time (or in the value comparison).
3. **Half/bf16.** `(@T@)0` and `+`/`*` likely compile for `__half`/`__nv_bfloat16` via
   `cuda_fp16.h`/`cuda_bf16.h` in C++ mode, but accumulation happens in `@T@` (half precision)
   and there is no CPU/BLAS parity test; `T: CudaDType` imposes no arithmetic bound. Not verified
   without a GPU run (inferred).
4. **Same-dtype only, no ext form.** CUDA implements only `DeviceVecdotAPI<T, T, T, D, D, D>`
   (`CUDA/operators.rs:848-894`); mixed-dtype `vecdot` fails to compile on CUDA while the CPU/BLAS
   device supports `TA`, `TB`, `TC = TA::Output` via promotion. `DeviceExtVecdotAPI`,
   `DeviceExtOuterAPI`, `DeviceExtCrossAPI` are not implemented on CUDA (only
   `DeviceExtTensordotAPI` is, `CUDA/einsum/tensordot.rs:284`).
5. **bool.** `bool` compiles in the kernel and `T: CudaDType` admits it, while the CPU/BLAS
   `TA: ExtNum` bound excludes bool; bool `vecdot` is a CUDA-only extension with OR/AND
   semantics — untested.

### 3.6 `tensordot` / `einsum` (cuTENSOR)

Shape/stride refusals and preconditions, with the exact literals and locations:

| Condition | Error | Literal | Evidence |
|---|---|---|---|
| `libcutensor` not loadable | `UnImplemented` | `cuda tensordot: libcutensor is not loadable on this machine (no fallback engine)` / `cuda einsum: libcutensor is not loadable on this machine (no fallback engine)` | `CUDA/einsum/tensordot.rs:46-51`; `CUDA/einsum/tensor.rs:111-115` |
| Output view is broadcast (stride 0 with extent > 1) | `InvalidLayout` | `cuda tensordot: the output must not be a broadcast view (stride 0 with extent > 1)` / `cuda einsum: ...` | `CUDA/einsum/tensordot.rs:52-57`; `CUDA/einsum/tensor.rs:52-58` |
| Output shape differs from the contraction's free shape | `InvalidLayout` | `cuda tensordot: the output's shape does not match the contraction` / `cuda einsum: the output's shape does not match the contraction` | `CUDA/einsum/tensordot.rs:58-63`; `CUDA/einsum/tensor.rs:59-65` |
| No operands (einsum) | `InvalidValue` | `cuda einsum: at least one operand is required` | `CUDA/einsum/tensor.rs:38` |
| Operand on another device | `DeviceMismatch` | `cuda einsum: operand {i} is on another device than operand 0` | `CUDA/einsum/tensor.rs:41-47` |
| Any negative stride on any operand **or on the output** | `InvalidValue` (descriptor validation; propagated, not declined) | `cutensor: tensor descriptor: negative stride {s} (flip the operand into a materialized copy first; cuTENSOR has no negative strides)` | `CUDA/cutensor_wrap/descriptor.rs:31-55`, negative at `:42-46`; operand descriptors in `CUDA/einsum/engine.rs`, output descriptor at `CUDA/einsum/cache.rs:144` |
| Zero extent in a descriptor (defensive; public entries short-circuit zero-extent contractions first) | `InvalidValue` | `cutensor: tensor descriptor: zero extent {e} (empty operands are refused; cuTENSOR rejects them with a bare INVALID_VALUE)` | `CUDA/cutensor_wrap/descriptor.rs:47-53`; short-circuits at `CUDA/einsum/tensordot.rs:64-68` and `CUDA/einsum/tensor.rs:67-84` |
| Descriptor extent/stride length mismatch | `InvalidValue` | `cutensor: tensor descriptor: extent length {} does not match stride length {}` | `CUDA/cutensor_wrap/descriptor.rs:34-41` |
| More than 64 distinct labels in an operand or output | `InvalidValue` | `cuda einsum: operand {t} has more than {MAX_MODES} distinct labels (cuTENSOR's limit)` / `the output has more than {MAX_MODES} distinct labels` | `CUDA/einsum/parse.rs:130-142`, `MAX_MODES` at `:157` |
| Diagonal label with unequal extents in one operand | `InvalidValue` | `cuda einsum: diagonal label '{c}' in operand {t} has extents {} and {} (a diagonal requires equal extents)` | `CUDA/einsum/parse.rs:116-124` |
| Label extents disagree between terms | `InvalidValue` | `cuda einsum: label '{c}' has extent {e} in operand {t} but {existing} elsewhere` | `CUDA/einsum/parse.rs:100-104` |
| Term rank / number of modes mismatch | `InvalidValue` | parse errors | `CUDA/einsum/parse.rs` |
| A step with more than 3 operands (e.g. `NoOptimize` with 4+ operands) | `RuntimeError` | `cuda einsum: a step with {n} operands is not servable (at most three: a pairwise step or one trinary contraction)` | `CUDA/einsum/engine.rs:87-93,150-153`; documented at `CUDA/einsum/doc.md:194-196` |
| Compute-policy exhaustion for a contraction | `UnImplemented` | `cuda einsum: step '{subscripts}' with a {} output has no serving compute rule (attempted: {}); append ComputePolicy::Effective to the compute_fallback rules to run with library-default arithmetic` | `CUDA/einsum/engine.rs:301-307` |

What *is* accepted (the permissive half):

- **offset views, stepped views, transposed views, stride-0 broadcast inputs** (non-negative
  strides): the descriptor accepts stride 0; old-cuTENSOR declines on stride-0 inputs trigger a
  retry with materialised operand copies (`CUDA/einsum/engine.rs:270-300`; described in
  `CUDA/einsum/doc.md:333-340`). `TESTS/entry_develop/test_einsum.rs` exercises
  offset+broadcast views (`:228`), strided tensordot views (`:330`), and
  `einsum_operand_layouts` (`:806`).
- **output layouts**: any non-broadcast mutable view of the contraction's shape (including
  transposed, strided, or offset destinations) is accepted; fresh outputs are dense in the
  device default order; col-major output is tested (`test_einsum.rs:960-995`;
  `test_kernels.rs:1523-1544`).
- **zero-extent operands / outputs**: short-circuited (`OutputEmpty`; zero-fill); tests
  `test_einsum.rs:408,944`, and in the shared `test_tensordot` zero-shape case
  (`CORETESTS/linalg/test_tensordot.rs:41-47`).
- **rank**: operand rank is data-driven (strides array uploaded to the descriptor); there is no
  core rank cap like the planned elementwise path, only the 64-label limit.
- **tensordot axes**: negative and unsorted axes are normalised at the tensor tier; the CUDA
  `cuda::tensordot` entry accepts the axes pair `([..], [..])` and checks rank/shape at parse
  time.

**Documentation contradictions (stale claims):**

- `CUDA/einsum/tensordot.rs:30` says the output is "overwritten, any strides; a broadcast output
  is refused"; `CUDA/einsum/tensor.rs:51,175` say "any strides"; negative-stride outputs are
  refused by the descriptor. The accurate statement is "any non-broadcast, non-negative-stride
  view" (plus broadcast refusal for the output).
- `CUDA/einsum/doc.md:110,187,328-330` say outputs are written "at any strides"; negative
  strides are refused for outputs too. The layout section at `:384-387` states the actual
  restriction (non-negative strides), but its rationale is wrong: "a negative stride cannot
  exist on this crate (`Layout::new` refuses negative strides)".
- `CUDA/einsum/parse.rs:182-184` repeats the false premise ("rstsr layouts never carry a
  negative stride (`Layout::new` validates them non-negative)"); the wrapper refusing one anyway
  is true (defense in depth), but negative-stride layouts do exist (e.g. flipped views).
- `CUDA/lib.rs:53` describes `tensordot` as "(view-only tier)"; `test_kernels.rs:1446-1453`
  still calls `tensordot_views_only_vs_cpu` the "tier-0 promise" and references a
  non-existent `tensordot_refuses_a_contraction_that_needs_a_pack`. The cuTENSOR engine has
  superseded that tier and computes contractions the view-GEMM tier refused
  (`test_kernels.rs:1546-1560` `tensordot_computes_a_contraction_the_gemm_tier_refused`). By
  contrast, `CUDA/einsum/tensordot.rs:1-12` module docs are accurate ("no view-GEMM or packed
  tier on CUDA and no fallback engine").

**BLAS contrast.** `DeviceOpenBLAS`'s `tensordot` uses the shared view-GEMM fast path only when
`tensordot_gemm_layouts` returns `Some`; otherwise it falls back to
`tensordot_naive_cpu_rayon` (`BLAS/tensordot.rs:34-43`, `NATIVE/cpu_rayon/tensordot.rs:12`),
which iterates arbitrary layouts through `translate_to_col_major(..., K)`. It needs no external
library and accepts integer dtypes; negative strides are fine. So the CUDA refusals are
cuTENSOR-imposed, not "core shape/stride policy".

### 3.7 Other shape/value refusals in core ops (for completeness)

| Op | Condition | Error | Literal | Evidence |
|---|---|---|---|---|
| `allclose` | either operand has zero elements | `InvalidValue` | `zero-size array is not supported for allclose` | `CUDA/reduce_ops.rs:787`; same on CPU/BLAS (`BLAS/reduction.rs:857`) |
| `min`/`max` | input has zero elements | `InvalidValue` | `zero-size array is not supported for min` / `... max` | `CUDA/reduce_ops.rs:308,321,340,352`; same on CPU/BLAS (`BLAS/reduction.rs:52,72,96,116`) |
| `arg*` | contracted axis length 0 | `InvalidValue` | `empty sequence is not allowed for reduce_arg` | `CUDA/arg_ops.rs:64,112` |
| `arg*` | all elements NaN | `InvalidValue` | `All-NaN slice encountered` | `CUDA/arg_ops.rs:89,114` |
| `outer` | bad destination shape | `InvalidLayout` | `the outer-product output should have shape (a.len, b.len)` | `CUDA/linalg/outer.rs:30-35` |
| `index_select`/`index_put` | rest rank/shape mismatch | `InvalidLayout` | `{what}: rank mismatch {} vs {}` / `{what}: axis {ax} is {} on one side and {} on the other; only axis {axis} may differ` (`what` = `cuda index_select` / `cuda index_put`) | `CUDA/adv_index_ops.rs:50-65` |
| `index_select` | output axis extent vs index count | `InvalidLayout` | `cuda index_select: axis {axis} of the output is {} but {} indices were given` | `CUDA/adv_index_ops.rs:86-92` |
| `index_select` | index out of range | `IndexError` | `cuda index_select: index {max} is out of range for axis {axis} of extent {}` | `CUDA/adv_index_ops.rs:96-104` |
| `index_put` | value axis extent vs index count | `InvalidLayout` | `cuda index_put: the value has {} on axis {axis} but {} indices were given` | `CUDA/adv_index_ops.rs:134-141` |
| `index_put` | index out of range | `IndexError` | `cuda index_put: index {max} is out of range for axis {axis} of extent {}` | `CUDA/adv_index_ops.rs:143-150` |
| `index_put` | duplicate index | `InvalidValue` | `cuda index_put: index {} appears more than once; the CPU resolves repeats as last-write-wins, which is not expressible without an ordering between threads. Deduplicate the indices, or use the CPU device.` | `CUDA/adv_index_ops.rs:152-164` |
| `tril`/`triu` | ndim < 2 | `InvalidLayout` | `tril/triu requires at least 2 dimensions` | `CUDA/kernels/tri.rs:92` |
| `arange` | step == 0 | `InvalidValue` | `arange step must be nonzero` | `CUDA/creation.rs:127` |
| `assign`/copy | source and destination alias with different layouts | `InvalidValue` | `copy source and destination alias with different layouts` | `CUDA/kernels/elementwise.rs:1181-1193` |
| `astype` (defensive, unreachable through trait bounds) | complex→real | `InvalidValue` | `complex-to-real cast has no kernel` | `CUDA/kernels_ops.rs:228-229`; the public `assign`/`astype`/`fill` impls require `TA: DTypeCastAPI<TC>` (`CUDA/assignment.rs:87,120`), which complex→real lacks, so the call fails to compile (as on CPU) |
| `vecdot` | contracted extents differ | `InvalidLayout` | `the dimensions of a and b along the contracted axis should be the same` | `CORE/tensor/linalg/vecdot.rs:284-289` (before device) |
| `vecdot_from` | destination is a broadcast view | `InvalidLayout` | `cannot write into broadcasted tensor` | `CORE/tensor/linalg/vecdot.rs:323` |
| `allclose` | layout size mismatch after tensor-tier broadcast | `InvalidLayout` | `cuda allclose: operand layouts have different sizes` | `CUDA/kernels/isclose.rs:106` (defensive) |
| reductions | complex element with real output accumulator | `UnImplemented` | `cuda reduce: cannot accumulate a complex element into a real accumulator ({} -> {})` | `CUDA/reduce_ops.rs:372-382` |
| `isclose`/`allclose` | half tolerance | `UnImplemented` | `half tolerance type is not supported for CUDA isclose` | `CUDA/kernels/exprs.rs:307` |

---

## 4. Shape and stride semantics worth pinning (even where no refusal exists)

1. **Fresh output layouts follow device/cpu conventions.**
   - binary/unary/scalar/where/clip/copies: output layout from
     `get_layout_for_binary_op`/`layout_for_array_copy`; for fresh outputs on CUDA RowMajor →
     dense C-order, ColMajor → dense F-order (matching CPU; e.g. `test_kernels.rs:1523-1544`
     asserts `f_contig` for a ColMajor tensordot).
   - reductions/arg: output is **always dense K-order** (`layout_for_array_copy(&lm, K)`), on
   both CPU and CUDA, independent of device default order (`CUDA/reduce_ops.rs:126-127`,
     `CUDA/kernels/reduce_plan.rs:324-325`, test `reduce_korder_split_and_layout_vs_cpu`
     `test_kernels.rs:2040-2161`).
   - scans: output layout is computed by the CPU's exact rule (`shape_o` with the scan axis grown
     for `include_initial`, then `layout_for_array_copy(probe, K)`); parity is the documented
     contract (`CUDA/scan_ops.rs:7-16`).
   - `astype` different dtype: dense K-order in the input's memory order
     (`CORE/tensor/astype.rs:34-52`).
   - `tensordot`/`einsum` fresh outputs: device default order (`test_einsum.rs:960-995`).
2. **Default order participates in address generation**, not in layout acceptance:
   `plan_operand(.., device.default_order(), ..)` (`CUDA/kernels/plan.rs:132`) and the
   runtime-rank copies' `col_major` flag (`CUDA/kernels_ops.rs:135-183`, `col_major_of` at
   `:181`, used in the generic copy paths at `:172,290,1085`); both orders are tested only in
   scattered places (§6).
3. **Transfers copy the raw buffer, not the visible window.** CPU→CUDA and CUDA→CPU copy whole
   buffers and preserve the layout (`CUDA/conversion.rs:26-93`); same-ordinal CUDA↔CUDA
   `to_device`/`into_device` is a zero-copy relabel; cross-ordinal is a full dtod copy
   (`CUDA/conversion.rs:188-253`). Host reads gather via `format`/`copy`; pinned by
   `TESTS/entry_develop/test_host_read.rs` and `test_device_basic.rs:192-325`.
4. **`assign_arbitary` follows the device default order** for its positional zip (CPU matches:
   `BLAS/assignment.rs:4-27` passes `self.default_order()`); ColMajor rank/shape-change is
   hardware-tested at `test_kernels.rs:436-456`.
5. **Aliasing guard.** `copy_launch` refuses when source/destination have different layouts and
   their buffers alias (`CUDA/kernels/elementwise.rs:1181-1193`); same layout aliasing is
   allowed (element-wise self-copy).

---

## 5. BLAS comparison (family by family summary)

- **Shared layer.** `DeviceOpenBLAS` aliases the shared `DeviceRayonAutoImpl`
  (`crates-device/rstsr-openblas/src/lib.rs:38`), whose core families live in `BLAS/` and call
  `NATIVE/cpu_rayon/` kernels. Those kernels iterate via
  `translate_to_col_major(..., K)`/`layout_col_major_dim_dispatch*` and therefore accept any
  layout, including negative strides and broadcast, wherever the *tensor-level* API allows it.
  There is no shape/stride refuse list in the BLAS device for elementwise, where/clip,
  assign/copy/fill, allclose, reductions (incl. args), scans, index_select/put, outer, cross,
  vecdot, or the naive tensordot fallback.
- **Same refusals on both:** zero-size `allclose`/`min`/`max`, `allclose_axes` unimplemented,
  shape preconditions (equal contracted extents, `outer` output shape, etc.). These are device
  trait implementations shared or mirrored; CUDA matches them (identical literals at the
  CPU/BLAS lines in §3.7).
- **CUDA-only refusals:** reduction planner (§3.1), arg logical order (§3.2), vecdot planner
  (§3.5), cross rank-generic (§3.3), tensordot/einsum negative stride and library (§3.6).
  These stem from kernel design (one coalesced walk per operand), not from any CPU/reference
  policy.
- **CUDA-only correctness gaps within otherwise permissive families:** vecdot empty
  contraction; complex vecdot; same-dtype-only vecdot; bool/half untested.
- **BLAS-only families** (CUDA traits absent): `take_along_axis`/`put_along_axis`
  (`BLAS/take_along_axis.rs:6-45`), `mask_select`/`mask_fill` (`BLAS/adv_indexing.rs:23-47`),
  `array_index`/`array_index_assign` (`BLAS/array_indexing.rs:6-45`), `nonzero`
  (`BLAS/nonzero.rs:10-30`), `sort`/`argsort`/custom sort (`BLAS/sorting.rs:6-130`),
  `unique_*`/`isin` (`BLAS/set.rs:39-170`), `searchsorted` (`BLAS/searching.rs:8-30`),
  `unraveled_argmin/max` (`BLAS/reduction.rs:747-772`), `pack_tri`/`unpack_tri`
  (`BLAS/op_tri.rs:4-55`), scan `_dtype` variants (`BLAS/reduction.rs:985-1035`).
- **BLAS `tensordot` has a true fallback** (`BLAS/tensordot.rs:34-43` →
  `NATIVE/cpu_rayon/tensordot.rs:12`) that handles arbitrary layouts/dtypes; CUDA has no fallback
  and refuses negative strides.
- **`vecdot` semantics:** BLAS/CPU conjugates the first operand (both native implementations)
  and returns 0 for an empty contraction; CUDA does neither; CUDA also only compiles for
  same-dtype operands while CPU/BLAS allows mixed dtypes with a promoted output.
- **`diff`**: BLAS uses host/rayon ops and supports integer; CUDA `diff`'s device bounds
  (`CORE/tensor/diff.rs:8-30`: `Sub` + `assign`/copy) are satisfied by its `CudaArith` dtypes,
  so `diff` itself looks usable on CUDA for int/float (static reading; not compile-checked) —
  the shared test's exclusion reason is stale (§6.3).

---

## 6. Test coverage

### 6.1 Where tests live

- **Enabled shared core tests** (`TESTS/entry_row_cuda.rs:41-203`, 249 tests; README
  `TESTS/README.md:93-107`): creation, creation_from_tensor, dtype, linalg
  matmul/matrix_transpose/outer, manipulation, math, operators comparison, reduction
  (all/any/argmax/argmin/count_nonzero/mean/nanargmax/nanargmin/std/var), and one CUDA-specific
  issue regression (`issue_83` vstack, inline in `entry_row_cuda.rs`).
- **Runtime skips** (`TESTS/entry_row_cuda.rs:8-13`, README `:141-150`): only the two
  transposed-NaN arg tests (`custom_argmax_nan::test_nan_skipped`,
  `custom_argmin_nan::test_nan_skipped`) — both hit the §3.2 logical-order refusal.
- **Compile-time exclusions** (`TESTS/README.md:116-139`): assessed in §6.3.
- **Hardware "develop" tests** (`TESTS/entry_develop/`):
  - `test_kernels.rs` — the main layout/stride battery: elementwise negative stride (`:355-371`),
    assign reshape/flatten/shape-change/ColMajor/cast pairs (`:398-490`), vecdot lane counts,
    offset and refusals (`:542-795`), reduce families and layouts (`:820-1146,2040-2161`),
    arg reductions and refusal (`:1616-1759`), scans (`:1760-1849`), index_select/put
    (`:1890-1991`), outer (`:1149-1178`), cross (`:1181-1228`), tensordot (`:1455-1560`).
  - `test_ops_wave.rs` — layout matrix including where/clip (`:299-377`), transpose copy
    (`:380-425`), scalar where arms (`:449-504`), rank-5 fill/full (`:506-522`), where with
    sliced/stepped/flipped conditions (`:523-573`), clip paths (`:574-610`), and the regression
    battery (`:611-1085`).
  - `test_allclose.rs` — tolerance/broadcast/strided/flipped/rank-6 generic fallback/grid
    cap/mixed dtypes/integer magnitude/zero-size refusal (`:40-275`).
  - `test_tri.rs` — tril/triu C/F, strided, reversed, generic floor, stacked, complex, extreme k.
  - `test_einsum.rs` — offset/broadcast views (`:228`), strided tensordot views (`:330`),
    output forms/refusals (`:366-406,854-910`), zero extents (`:408,944`), operand layouts
    (`:806`), col-major outputs (`:960-995`).
  - `test_reduce_complex.rs` — complex reductions.
  - `test_device_basic.rs` — format gather (`:192-325`), `get_index` (`TESTS/entry_row_cuda.rs:21-39`).
  - `test_host_read.rs` — host reads/transfers of strided/offset/padded buffers.
  - descriptor validation tests at `CUDA/cutensor_wrap/descriptor.rs:180+`.
- **Host unit tests** (no GPU needed, runnable in `cargo test --lib`): plan fallback
  `CUDA/kernels/plan.rs:454`; reduction classifier `reduce_plan.rs:627-1002`; reduce-k
  classifier `reduce_plan.rs:1004-1138`; arg logical order `reduce_arg.rs:462-492`; index
  rest-shape validation `adv_index_ops.rs:175+`; format tests `format.rs:101+`; descriptor
  validation `cutensor_wrap/descriptor.rs:180+`. These pin several refusals at classifier level
  (see `test_kernels.rs:742-747`: the stepped, gapped and enumeration-mismatch refusals are all
  pinned in `reduce_plan::tests`).

### 6.2 Gaps: permissive paths not pinned by hardware tests

- **Rank > 4 generic fallback** for binary/unary/scalar/where/clip/copy: only the classifier
  unit test (`plan.rs:454`) and rank-5 `fill`/`full` / rank-6 `allclose` hardware tests exist;
  no hardware test drives e.g. a rank-5 stepped binary or a rank-5 copy through the generic
  kernel (`copy_dispatch_generic`, `launch_binary_generic`, `where_generic`, `clip_generic`).
- **Negative strides in reductions, arg reductions, scans, and cross**: the kernel addressing
  supports signed strides (and `scan` has `step_in` signed), and `test_tri.rs` covers reversed
  views, but no hardware test calls a reduction/arg/scan on a flipped view; the cross test
  (`cross_vs_cpu`) covers broadcast/stepped-stack/middle axis but not a negative-stride operand.
- **Broadcast keep axes in reductions**: hardware coverage exists for broadcast contracted and
  keep axes (`test_kernels.rs:2040-2161`), but negative-stride keep axes are not tested.
- **ColMajor reductions/args/scans**: `set_default_order(ColMajor)` appears in hardware tests
  only for assign shape-change (`:441`), matmul (`:1377`), tensordot (`:1526`), einsum zero
  extents (`test_einsum.rs:410`), einsum output order (`test_einsum.rs:962`), and ops-wave
  ColMajor (`test_ops_wave.rs:789`). No ColMajor reduction/arg/scan hardware test.
- **`cross` rank-generic refusal**: not tested (and not unit-tested, unlike the vecdot planner).
- **Arg multi-axis C-ordered contracted block**: the host unit test
  `reduce_arg.rs:471-492` pins acceptance of a C-order whole block, a stepped block and size-1
  axes; the single-axis strided acceptance through the device is pinned at
  `test_kernels.rs:1715-1759`. Multi-axis C-order acceptance through the device is inferred, not
  hardware-tested.
- **Vecdots**: no hardware test for empty contraction, complex, half/bf16, bool, or the
  `vecdot_from` custom-destination path; `test_vecdot_empty`/`test_vecdot_complex` are
  compile-excluded.
- **`index_select`/`index_put`**: value/destination arbitrary layouts, a transposed view and a
  strided destination are tested (`test_kernels.rs:1890-1991`), as is the duplicate-index
  refusal on `index_put` (item (7) in that test); out-of-range `IndexError`s are not observed
  there as read.
- **`allclose` zero-size** is hardware-tested (`test_allclose.rs:269+` `zero_size_refused`);
  `min`/`max` zero-size refusal is not in `test_kernels.rs` as read (it matches CPU lines, but no
  CUDA-specific hardware test pins it).
- **`tensordot`/`einsum` negative strides** are refused, so no positive test; there is no
  hardware test pinning the refusal either (it is pinned at descriptor-unit level in
  `cutensor_wrap`).
- **Alias guard** message/behaviour: no hardware test read.
- **`allclose_axes`** has no test (would panic on all devices).

### 6.3 Assessment of README's compile-time exclusion reasons

The README (`TESTS/README.md:116-139`) lists current backend gaps. Checking them against the
code:

| Shared file(s) | README reason | Assessment |
|---|---|---|
| `test_tensordot` | integer tensordot is not implemented | **Accurate**: `CORETESTS/linalg/test_tensordot.rs` mixes integer and f64 cases (`:83-84`); `CutensorDType` excludes integers. |
| `test_cross` | borrowed-slice `asarray` input is not implemented | **Accurate**: `CORETESTS/linalg/test_cross.rs:144-145` does `rt::asarray((&u[..], &device_c))`; slice-like `asarray` needs `Raw = Vec<T>` (`CORE/tensor/asarray.rs:519-594`), CUDA's raw is `CudaBuffer`. The real cross kernel is hardware-tested in `test_kernels.rs:1181-1228`. |
| `test_trace`, `test_vecdot` | only `f32`/`f64` reductions are implemented | **Stale/incorrect.** `test_trace` (`CORETESTS/linalg/test_trace.rs:14-74`) uses integer tensors (`tensor_from_nested!` i32 at `:19`; `test_trace_offsets` at `:37-48`) and thus needs integer `sum` (absent via `ReduceAcc`); f64 `trace` would work. `test_vecdot` fails for several different reasons: `test_vecdot_broadcast` (broadcast keep axis) and `test_vecdot_non_contiguous` hit planner refusals (§3.5); `test_vecdot_complex` hits missing conjugation/kernel-cast; `test_vecdot_empty` hits the unwritten output. Integer reductions are not involved in `test_vecdot_basic` (i32 vecdot is admitted by the same-dtype impl, provided the layout is planned). |
| `test_where`, `test_from_scalar` | mixed-dtype and borrowed-input `where` forms are not implemented | **Accurate**: CUDA's `where` impl is `OpWhereAPI<T, T, D>`; `CORETESTS/creation/test_from_scalar.rs:39-55` (`test_bool_where_operand`) uses a mixed-type where (bool condition, f64 tensor, bool scalar). |
| `test_clip`, `test_arithmetic` | integer/unsigned elementwise bounds incomplete | **Accurate at family level** (dtype gap, not layout). |
| `test_tri` | packed triangular pack/unpack not implemented | **Accurate**: `OpPackTriAPI`/`OpUnpackTriAPI` absent; the actual `tril`/`triu` ops are covered by enabled `test_tril_triu` and `TESTS/entry_develop/test_tri.rs`. |
| `test_cumulative` | integer/custom reductions and scan forms not covered | **Partly stale**: same-type integer scans exist (`CudaReal` includes ints), but `_dtype` forms (`OpCumSumDtypeAPI`) are absent; the shared test uses `cumulative_sum_with_dtype` with an explicit u64 accumulator, so the missing `_dtype` trait blocks compilation. The "integer" part is inaccurate for the plain forms. |
| `test_diff` | integer `diff` assignment path is not implemented | **Appears stale**: `diff` (`CORE/tensor/diff.rs:8-120`) only needs `Sub`, `into_owned`/concat and assign; `CORETESTS/manipulation/test_diff.rs:84` uses `mapv`, which is absent (`CUDA/lib.rs:78-79`), as the likely real compile blocker. Static reading only; not compile-checked. |
| `indexing`, `searching`, `set`, `sorting` | not implemented | **Accurate** (except `index_select`/`index_put` and scalar `get_index`, which are implemented and tested in `entry_develop`). |
| `test_associated_methods`, `test_max/min/prod/sum` | custom/integer reductions | **Accurate**: `ReduceAcc` covers f32/f64/c32/c64 (`reduce_unary.rs:139-176`); `test_max/min` need `num::Float` (f32/f64 only). |
| `test_issues` | not backend-parameterized | **Accurate** (`issue_77` hardcodes `DeviceCpuSerial`; `issue_7` uses device-less `asarray`). |

Also stale outside README:

- `CUDA/lib.rs:53` "tensordot (view-only tier)"; `test_kernels.rs:1446-1453` (see §3.6).
- `CUDA/einsum` negative-stride rationale comments (`CUDA/einsum/parse.rs:182-184`,
  `CUDA/einsum/doc.md:384-387`).
- `CUDA/lib.rs:59-79` absent list is otherwise consistent with the code (it names the missing
  families and `allclose_axes`; `mapv` is at `:78-79`).

### 6.4 Hardware-test gaps that are not shape/stride-specific

Covered briefly for the tracker: dtype coverage (ints/half/bool/complex across elementwise and
reductions) is patchy; `test_ops_wave` exercises "wave" operator sweeps; `launch_trace` and
`alloc_trace` features provide allocation/launch accounting (see `test_device_basic.rs` after
`:325`). None of this changes the shape/stride conclusions.

---

## 7. Open questions for the maintainers

1. **Vecdots empty contraction** — is `rt::vecdot(zeros([0]), zeros([0]))` supposed to return 0
   (the CPU does)? The current CUDA path returns uninitialised memory. Needs a small fix (write
   the zero identity in `vecdot_launch` when `n_contract == 0`, or fill in
   `CORE/tensor/linalg/vecdot.rs` for zero contractions so it matches CPU).
2. **Complex vecdot** — should the CUDA kernel conjugate the first operand and use a
   complex-safe zero initializer (e.g. a `rstsr_czero` helper or a generated-zero expression)?
   Currently `T: CudaDType` admits the call and the failure mode is a runtime NVRTC error (or
   wrong values if the cast is fixed) rather than a compile-time bound, so it violates the
   crate's stated "omit by bound" policy (`CUDA/dtype.rs:5-7`).
3. **Vecdots plan refusals** — should `vecdot` pack to a temporary when neither side has a
   unit-stride run, or is the current "materialise with `to_contig`" stance final? The README
   calls the gaps "current backend gaps"; test comments call packing "the eventual answer". Also:
   can broadcast keep axes be planned in `classify_reduce` (the keep part could use
   signed/broadcast steps rather than requiring a dense row-major run)?
4. **`output_step` over-refusal for padded singletons** — should size-1 kept axes be skipped
   before requiring dense stride progression? This affects `vecdot` on transposed operands with
   a leading singleton and on output layouts with padded singleton axes. Current behaviour is
   conservative (refusal, not wrong result).
5. **Reduction contracted-block acceptance** — is allowing any single linear run (arbitrary
   axis order, negative step, single broadcast axis) deliberate and to be documented, or should
   the docs/README say "one contiguous block in memory, in any direction"? It is permissive
   enough that a user hitting the refusal needs to know the exact rule.
6. **`cross` rank-generic refusal** — add a hardware test or a classifier unit test to pin the
   `Generic` refusal, and decide whether cross should get a generic floor like `where`/`clip`.
7. **`tensordot`/`einsum` negative strides** — the docs say "any strides" in several places;
   either relax the descriptor/engine (e.g. materialise negative-stride operands, as is already
   done for stride-0 on old cuTENSOR declines) or fix the docs to say "non-negative strides".
   Also update the stale "`Layout::new` refuses negative strides" comments.
8. **`test_diff`/`test_trace`/`test_vecdot` exclusion reasons** — re-check and update
   `TESTS/README.md`; `test_diff`'s stated reason does not match the `mapv` compile blocker,
   and `test_vecdot` states a dtype reason while the actual blockers are layout-planner
   refusals plus complex/kernel/empty issues.
9. **`allclose`/`min`/`max` zero-size** — parity is intentional (the CPU devices raise the same
   messages); confirm the docs state this explicitly for CUDA users, since it is a shape
   refusal that looks like a backend limitation.
10. **`OpPackTriAPI`/`OpUnpackTriAPI`** — absent on CUDA while `tril`/`triu` exist; should
    `test_tri`'s pack/unpack coverage be split so CUDA can enable the rest?
11. **`get_index`/`set_index`** — documented as per-element host sync (`CUDA/device.rs:708-750`);
    with arbitrary layouts they index via `layout.index_f`. Are they intended as permanent
    scalar access, or should batched gather/slice be the recommended path? (Not a shape
    limitation.)

---

## Appendix A — Key file map used for this audit

| Concern | File(s) |
|---|---|
| Plan squashing + generic fallback | `CUDA/kernels/plan.rs`; `CUDA/kernels_ops.rs`; `CUDA/kernels/elementwise.rs` |
| Reduction classifier & kernels | `CUDA/kernels/reduce_plan.rs`; `reduce_unary.rs`; `reduce_pair.rs`; `reduce_arg.rs`; `CUDA/reduce_ops.rs`; `CUDA/arg_ops.rs` |
| Vecdot | `CUDA/kernels/reduce.rs`; `CUDA/operators.rs:848-894`; `CORE/tensor/linalg/vecdot.rs`; `BLAS/vecdot.rs`; `NATIVE/cpu_{serial,rayon}/vecdot.rs` |
| Scans | `CUDA/scan_ops.rs`; `CUDA/kernels/scan.rs`; `CORE/tensor/reduction.rs` (probe/K-order logic) |
| Copy/assign/cast/fill | `CUDA/assignment.rs`; `CUDA/kernels_ops.rs:98-420,1049-1092`; `CUDA/kernels/elementwise.rs:915-1000,1165-1193` |
| Where/clip | `CUDA/kernels/ops_ternary.rs`; `CUDA/kernels/elementwise.rs:1309-1350,1680-2031`; `CUDA/kernels_ops.rs:1202-1498` |
| allclose | `CUDA/reduce_ops.rs:765-816`; `CUDA/kernels/isclose.rs:85-207`; `TESTS/entry_develop/test_allclose.rs` |
| Outer/cross | `CUDA/linalg/outer.rs`; `CUDA/linalg/cross.rs`; `CUDA/kernels/elementwise.rs:517-620`; `BLAS/outer.rs`, `BLAS/cross.rs` |
| tensordot/einsum | `CUDA/einsum/*`; `CUDA/cutensor_wrap/*`; `CUDA/einsum/doc.md` |
| Tri | `CUDA/kernels/tri.rs`; `CORE/tensor/creation.rs:3020-3360`; `BLAS/op_tri.rs` |
| Indexing | `CUDA/adv_index_ops.rs`; `CUDA/kernels/adv_index.rs`; `CUDA/device.rs:708-750`; `BLAS/{adv_indexing,array_indexing,take_along_axis,nonzero,sorting,set,searching}.rs` |
| Format/transfer | `CUDA/format.rs`; `CUDA/cpu.rs`; `CUDA/conversion.rs`; `TESTS/entry_develop/{test_device_basic,test_host_read}.rs` |
| Tests & README | `TESTS/entry_row_cuda.rs`; `TESTS/entry_develop/*`; `TESTS/README.md`; `CUDA/lib.rs:25-79` |

## Appendix B — Verification status of the claims

- All file:line references were read at `a73ec1cd` during this audit.
- Claim types:
  - **Literal/quoted**: verified verbatim in source.
  - **Behavioural acceptance/refusal**: derived from the control flow at the cited lines;
    marked "untested"/"inferred" where no hardware test exercises it.
  - **Bugs** (§3.5 items 1–2): derived from source control flow; not executed. They are
    predicted to fail the shared `test_vecdot_empty` and `test_vecdot_complex` respectively. The
    vecdot tests in `entry_develop` do not cover these two cases, so the hardware "develop"
    suite would not catch them.
- No files outside this findings document were modified.

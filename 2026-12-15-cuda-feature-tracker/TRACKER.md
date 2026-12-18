# CUDA device implementation tracker — snapshot 2026-12-15

**This is the living checklist for CUDA device parity with the BLAS device (`DeviceOpenBLAS`, not `DeviceFaer`).** Original audit baseline: `rstsr` `main @ a73ec1cd`, 2026-12-15. Current fixed point: `main @ 34914659`, 2026-12-18, including the HIP backend and all feature PRs below. No `rstsr` file was modified by the original audit.

How to maintain:
- Tick an item only when the implementation and its hardware/shared test are in the same change; update the References/notes.
- Re-run `python3 scripts/trait_inventory.py --repo /scratch/rstsr_pack/rstsr` when traits move and refresh `data/trait-diff.md` / `data/trait-impls-*.txt`; re-run the probes in `probes/` if their target behaviour changes.
- Item IDs are stable (`C` correctness, `F` feature, `S` shape/stride, `D` dtype/form, `T` tests/docs, `X` excluded/no action). Priorities: **P0** next, **P1** standard-surface, **P2** heavy/blocked/optional.
- Treat facts here as dated 2026-12-15; `lib.rs`, `tests/README.md` and old trajectory trackers contain stale statements (see [EXISTING-TRACKERS.md](EXISTING-TRACKERS.md) and [T1–T2](#t--tests-and-docs)).

## Snapshot

| Metric | Value |
|---|---|
| Trait names (OpenBLAS / CUDA / both / OpenBLAS-only / CUDA-only) | **272 / 231 / 188 / 59 / 15** at `1034c73e` |
| Real feature gaps among 59 OpenBLAS-only | **22** = 9 core + 13 `rt::linalg` (not gaps: 26 driver + 2 CPU-only + 9 host-closure) |
| `rt::linalg` entries implemented | **26** of 38 at `d93970ee`; `lstsq` is implemented under its explicit normal-range thin-GESVD contract. Remaining gaps: 7 non-Schur matrix functions and 5 indefinitely deferred Schur-dependent entries |
| Tests at current fixed point | CUDA `--lib` **447**, `entry_develop` **522**, `entry_row_cuda` **561**, linalg **256**, doctests **27** passed; HIP hardware 437/434/561/14 on lib/develop/row/doc (448 with allocation trace), linalg 241. OpenBLAS row 621 (full package 1228); CPU serial/Faer 789 each. Original audit: 307/299/206 on lib/develop/linalg ([EVIDENCE.md](EVIDENCE.md)) |
| Correctness/behaviour items found | `C1` empty `vecdot` uninitialised; `C2` complex `vecdot` NVRTC/no conjugation; `C3` `index_put` duplicate-index divergence; `C4` vecdot bool/half policy; `C5` defensive NVRTC-invalid-C guards |
| Shape/stride CUDA-only refusal classes | reduction block rule, arg C-order rule, vecdot planner, cross generic plan, cuTENSOR negative stride + limits, naive matmul batch rank >16 |
| Dtype/form gaps | half arithmetic/transcend/reductions/scans, deferred `logaddexp` mixed/complex design, half tolerance, integer tensordot, i128/u128, linalg driver options |

Generated data: [data/trait-diff.md](data/trait-diff.md) · [data/probe-shape-stride.log](data/probe-shape-stride.log) · [data/probe-compile-forms.log](data/probe-compile-forms.log) · baseline logs in `data/`.

Implementation status (2026-12-16): the initial five feature PRs and the SYSV fix are merged:
- C1/C2/C4 and F1–F12 in [RESTGroup/rstsr#201](https://github.com/RESTGroup/rstsr/pull/201) (squash `f0e87db4`);
- standard-form F30/F31 in [RESTGroup/rstsr#202](https://github.com/RESTGroup/rstsr/pull/202) (squash `12a1a076`);
- the D2 integer/count subset in [RESTGroup/rstsr#203](https://github.com/RESTGroup/rstsr/pull/203) (squash `0704889a`);
- the D5 where/clip/pow subset in [RESTGroup/rstsr#204](https://github.com/RESTGroup/rstsr/pull/204) (squash `ee3caaab`);
- the C7 SYSV/HESV pivot-ordering fix in [RESTGroup/rstsr#205](https://github.com/RESTGroup/rstsr/pull/205) (squash `2db037e2`);
- the D3 complex plain-scan subset in [RESTGroup/rstsr#206](https://github.com/RESTGroup/rstsr/pull/206) (squash `54d48b74`).

All six passed independent review and the required CI gates. The CuPy/PyTorch reference-review
findings were remediated inside those PRs before merge (vecdot layout/ordering, Xgeev availability
and seam guards, empty-output min/max, signed-zero determinism, reversed include-initial scans);
deferred non-blocking follow-ups are recorded in the workflow decisions log. D2 remains open for
half arithmetic/min/max and other explicitly separate dtype batches; D3 remains open for half
scans only; D5 remains open only for the deferred `logaddexp` mixed/complex design.
F32 merged under the maintainer-approved normal-range thin-GESVD contract, waiving unrestricted
subnormal parity rather than claiming it is fixed. Corrected route-neutral P1 evidence is 1169
executable PASS/0 FAIL plus 10 separate ledger rows. No scaling, vendor GELSD, host fallback or
subnormal support claim is included. Targeted CUDA 12.8.2/13.1/13.2/13.4 gates pass; native 13.5 is
outside the pinned cudarc support surface.

HIP PR #208 (`ea675cc4`) is also merged. Subsequent shared-source changes are reviewed and validated
for both CUDA and HIP. F19/F20+D4 merged in [RESTGroup/rstsr#209](https://github.com/RESTGroup/rstsr/pull/209)
(squash `6545bf8e`), including modular integer scan carry fixes and CPU-compatible compile-time
complex-to-real refusal. F23/F24 merged in [RESTGroup/rstsr#210](https://github.com/RESTGroup/rstsr/pull/210) (squash
`f68986bd`), including the shared CPU Hermitian-diagonal fix and CUDA/HIP arbitrary-layout,
reversed-packed, empty, all-dtype-pack and foreign-stream coverage. D5a promoting
maximum/minimum/floor_divide merged in [RESTGroup/rstsr#211](https://github.com/RESTGroup/rstsr/pull/211)
(squash `78c4c311`), including the signed `MIN/-1` floor-division guard. C8 merged in
[RESTGroup/rstsr#212](https://github.com/RESTGroup/rstsr/pull/212) (squash `1925daaf`), with
operand-computation-type guards, direct mixed-route preservation, remainder audit and CPU/C6 doc
corrections. D5b promoting `atan2`/`copysign`/`hypot`/`nextafter` merged in
[RESTGroup/rstsr#215](https://github.com/RESTGroup/rstsr/pull/215) (squash `00977b77`), including the
mixed-width CUDA copysign NaN-sign bit fix, exact CUDA/HIP gates and disclosed f64 `hypot` frontier.
`logaddexp` remains same-dtype pending its separate formula/complex contract. S3 is deferred after
grilling; the whole-tensor C-copy shortcut is explicitly rejected. The larger indexing family F13–F16
plus C3 merged in [RESTGroup/rstsr#216](https://github.com/RESTGroup/rstsr/pull/216) (squash `1034c73e`):
nonzero, integer-array indexing/assignment, mask selection/fill and host last-occurrence index_put,
plus CPU ColMajor mask_select and strict-shape/broadcast fixes. Every milestone passed combined
Standards/Spec review, independent re-review and CUDA+AMD hardware validation; the full diff passed
final review and all 19 CI checks.

[RESTGroup/rstsr#217](https://github.com/RESTGroup/rstsr/pull/217) merged as squash `3be5e4e0`, covering C5, S5, S8, complex `sign`, the intentional S6 refusal documentation, and a per-backend once-per-process mixed-dtype naive-matmul notice. The verified head was `c9c4bfa5`; the squash tree is byte-identical. Final integrated/package reviews, exact-head local/AMD matrices and all 19 GitHub checks passed. The initial package failure was fixed at the root by replacing the unpublished cross-crate helper with private per-backend gates; standalone HIP package verification remains enforced.

F21/F22 merged in [RESTGroup/rstsr#218](https://github.com/RESTGroup/rstsr/pull/218) (squash `bc55b5b4`). The pre-1.0 unraveled output is now one `usize` tensor per caller axis, with CUDA/HIP decomposition and no result-sized readback. Red/green review also fixed large Rayon caller-order/tie and negative-offset defects shared by raveled and unraveled CPU-BLAS/Faer forms. AMD passed 362 lib/365 develop/437 row/14 doc; all 19 exact-head CI checks passed. Coordinated packaged core+dtype-traits+HIP verification replaces the impossible isolated backend check without patching unchanged registry dependencies.

F17/F18 merged in [RESTGroup/rstsr#220](https://github.com/RESTGroup/rstsr/pull/220) (squash `6c737534`): dedicated CUDA/HIP take/put kernels, one fallible whole-buffer index readback, arbitrary injective layouts and deterministic last-wins. CPU take 0-vs-1 and strict put values shape were fixed without changing general/basic `assign`. AMD passed 365 lib/371 develop/459 row/380 alloc/14 doc; all 19 CI checks passed.

F32 merged in [RESTGroup/rstsr#219](https://github.com/RESTGroup/rstsr/pull/219) (squash `d93970ee`): normal-range thin-GESVD `lstsq`, strict cutoff/rank/S guards, unscaled projection residuals, ownership/sync/no-rollback documentation and shared mutation-tested coverage. Final CUDA 381 lib/473 develop/256 linalg and AMD HIP 371 lib/385 develop/395 alloc/459 row/241 linalg/14 doc passed; all 19 exact-head CI checks passed. HIP's measured nonfinite-A info>0 path is pinned and documented.

F25/F26 merged in [RESTGroup/rstsr#221](https://github.com/RESTGroup/rstsr/pull/221) (squash `d1682374`): stable 17-dtype sort/argsort, short bitonic + long merge-path, CPU pair/tie/special-bit semantics and direct complex behavior. CUDA 396 lib/486 develop/487 row/497 alloc and AMD HIP 386 lib/398 develop/409 alloc/487 row/241 linalg/14 doc passed; all 19 final CI checks passed.

F27 merged in [RESTGroup/rstsr#222](https://github.com/RESTGroup/rstsr/pull/222) (squash `b2d8e0b0`): comparator-reusing 17-dtype searchsorted, public complex support, sorter/upload and arbitrary-layout contracts. CUDA 415 lib/494 develop/507 row/506 alloc and AMD HIP 405 lib/406 develop/418 alloc/507 row/241 linalg/14 doc passed; all 19 final CI checks passed.

F29 merged in [RESTGroup/rstsr#223](https://github.com/RESTGroup/rstsr/pull/223) (squash `087eacf3`): 17-dtype isin via gather/stable-sort/lower-bound, invert/NaN/layout/stream contracts and the one-time set-test split. CUDA 430 lib/504 develop/523 row/517 alloc and AMD HIP 420 lib/416 develop/429 alloc/523 row/241 linalg/14 doc passed; all 19 final CI checks passed.

The separate broadcast-assignment bug merged in [RESTGroup/rstsr#224](https://github.com/RESTGroup/rstsr/pull/224) (squash `5abc5712`): destination-bound general/basic assignment with NumPy-preserving order-frontier unit-axis normalization, no-write/layout/storage regressions and exhaustive Python/Array-API validation. Exact AMD and all 19 CI checks passed.

F28 merged in [RESTGroup/rstsr#225](https://github.com/RESTGroup/rstsr/pull/225) (squash `34914659`): 17-dtype unique values/all/counts/inverse, CPU-authoritative orderable/complex/special-bit semantics and 27 shared rows. The final direct-final complex route fixes the AMD foreign-output allocation stall. Final combined CUDA 447 lib/522 develop/536 alloc/561 row and AMD HIP 437 lib/434 develop/448 alloc/561 row/241 linalg/14 doc passed; all 19 final CI checks passed.

---

## C — Correctness bugs (P0)

- [x] **C1 (P0)** Empty `vecdot` does not write the zero identity. `rt::vecdot(zeros([0]), zeros([0]))` returns uninitialised storage (`1` observed in three runs) where BLAS/CPU returns `0`; `[2,0] x [2,0] -> [2]` returns `InvalidLayout` because the zero-extent output layout has stride 0 (`reduce_plan.rs:487-499`). Cause: `vecdot_launch` early-returns for `n_contract == 0` (`kernels/reduce.rs:194-196`) before touching the fresh output (`rstsr-core/src/tensor/linalg/vecdot.rs:296-305`). Fix: fill the identity (or short-circuit in the core entry for zero contraction); `vecdot_from` also leaves the destination untouched when `n_contract == 0` (findings/05 §5 C1). Add tests for scalar/vector output and the `_from` form. Evidence: probe `vecdot_shared_empty_i32`, `vecdot_zero_contract_2d`; shared `test_vecdot_empty` (currently compile-excluded).
- [x] **C2 (P0)** Complex `vecdot` is admitted by the type system but cannot run. `DeviceVecdotAPI` is bound on `T: CudaDType` (`operators.rs:848-892`), which includes complex; NVRTC fails at runtime compiling `(@T@)0` (no `int -> rstsr_complex<double>` constructor) and `__shfl_down_sync` (no complex overload) for `rstsr_vecdot` (probe `vecdot_complex_conj`, panic caught). Even if the zero/shuffle issue is fixed, the kernel computes `a*b` without conjugating the first operand; CPU/BLAS uses `conj(a)·b` (`cpu_serial/vecdot.rs:96,134,151,159`). Fix: either implement conjugation + complex-safe shuffle/identity (or route complex through cuTENSOR), or narrow the bound to real types and refuse complex by name; add shared `test_vecdot_complex` to a CUDA target. Evidence: `kernels/reduce.rs:66-160`; findings/02 §3.5.
- [x] **C3 (P1)** `index_put` previously refused duplicate indices where CPU/NumPy use last-write-wins. **Fixed in #216:** the host builds a deterministic sorted `(destination, last source occurrence)` table and one paired scatter gives every destination slot one writer. Validation/error ordering, casts, exact bits, negative/offset layouts, empty cases and foreign streams are covered on CUDA/HIP; shared duplicate tests and a 20k-case randomized review check pass. `put_along_axis` remains outside scope.
- [x] **C4 (P1)** Decide the CUDA-only `vecdot` bool extension and half accumulation. `T: CudaDType` admits `bool` (C++ bool ops → OR/AND) while the CPU bound excludes bool; f16/bf16 work but accumulate in half precision. Align the bound (refuse or document) and add tests; probe confirms f16/bf16 long contraction = `200.0` on both devices. Evidence: probe `vecdot_long_f16`, `vecdot_long_bf16`; findings/02 §3.5, findings/05 §6.
- [x] **C5 (P2, defensive)** Implemented and hardware-validated in #217: shared runtime validation rejects bool and unsupported casts before empty returns, mirrored by resolution; valid mixed matmul triples retain per-element naive casts, and unsupported remainder routes fail by name instead of NVRTC. Direct/assign/consuming, error-precedence, empty and resolution tests run on CUDA and HIP.

- [x] **C6 (P1, intentional documented divergence; no action)** Audited at `3be5e4e0`. Borrowed real `rt::rem` and method routes use divisor-sign/array-API semantics on both CPU and CUDA/HIP. CPU owned-consuming and assignment routes use Rust `%`/dividend sign; CUDA/HIP retain divisor sign. Broadcast/layout fallback can return both to borrowed semantics. The distinction, signed-zero/infinity examples and integer safety exceptions are documented in core and device docs. Maintainer direction: no code or doc action when already mentioned; PR217 did not alter C6. Separate half/complex/doc observations from the audit are tracked independently only after triage.
- [x] **C7 (P0, pre-existing intermittent)** Fixed and merged in [RESTGroup/rstsr#205](https://github.com/RESTGroup/rstsr/pull/205). Generic `Xsytrf`/`Xhetrf` produces pivots on a non-blocking execution stream, while `Xsytrs`/`Xhetrs` synchronously copies them through the legacy stream. Zero-pivot direct probes reproduce the exact wrong-result/out-of-bounds-swap mechanism. Nonempty solves now drain the execution stream before entry and the context-bound legacy stream on both outcomes as an explicit sanitizer-ordering barrier. A/B controls: post-only 10/10 red under sustained load, final 20/20 green and memcheck 0; ADR-0013 records the exception and its limits. No deterministic hog-free numerical regression is claimed.

- [x] **C8 (P1, C UB)** Fixed in #212 (`1925daaf`). Ordinary `/` now classifies actual operand/output C types, guards zero and computation-width `MIN/-1` before division, and preserves direct mixed, scalar, assignment, consuming and `ext_div` roles without a broad new refusal. The remainder audit found no production gap. Host UBSan/mutation evidence plus CUDA 347/27/340/405 and HIP 337/14/340/318 passed; C6/CPU behavior is unchanged.

## F — Feature gaps (BLAS has, CUDA lacks)

### F-P0 — cheap compile holes (12 traits; ~1 day)

| ID | Trait | User-facing surface | Route / acceptance |
|---|---|---|---|
| [x] | **F1** `OpNegAPI` | `-a`, `rt::neg`, `.neg()` | impl next to `OpExtNegAPI` (`operators.rs:702-725`); `unary_launch`; test |
| [x] | **F2** `OpExtBitAndAPI` | `ext_bitand` | mirror ext-arith macro in `kernels/ops_binary_extra.rs`; `CudaBitwise` |
| [x] | **F3** `OpExtBitOrAPI` | `ext_bitor` | same |
| [x] | **F4** `OpExtBitXorAPI` | `ext_bitxor` | same |
| [x] | **F5** `OpExtShlAPI` | `ext_shl` | `CudaInt` + width rules; shl out-of-range → 0 |
| [x] | **F6** `OpExtShrAPI` | `ext_shr` | same; shr count clamped |
| [x] | **F7** `OpLConsumeRemAPI` | owned-left `a % b`, `a % x` | mirror consuming arith rows; keep `rem` expression |
| [x] | **F8** `OpRConsumeRemAPI` | `x % owned_b`, scalar-left `x % a` | same |
| [x] | **F9** `OpRConsumeShlAPI` | `&a << owned_b`, `1 << a` | mirror `impl_rconsume_int_cuda!` with roles swapped |
| [x] | **F10** `OpRConsumeShrAPI` | `&a >> owned_b`, `1 >> a` | same |
| [x] | **F11** `DeviceNumAPI` | generic bound on combined marker | marker impl in `device.rs` (no runtime code) |
| [x] | **F12** `DeviceComplexFloatAPI` | generic bound on combined marker | marker impl; all components present; old `DeviceCreationTriAPI` blocker is gone |

Borrowed forms already work (`&a % &b`, `1 % &a`, `1 << &a`, `a << &b`). `OpShl`/`OpShr` mask counts to width (documented divergence); keep consuming rows consistent. `rt::ext_add/sub/mul/div` and `ext_neg` already work on both devices (probe `promote_add` = `ext_add`).

### F-P0 — linalg entries the user called important

- [x] **F30 `EigAPI`** (P0, user-important): standard-form `eig` via `cusolverDnXgeev` (CUDA ≥ 12.6; dlsym-gated like `Xhetrf`). Start with F31. Decide and record generalized `eig((a,b))` scope (no `ggev` in cuSOLVER → refuse by name or QZ) and `Homogeneous`. Real input: complex copy (simplest) or LAPACK paired-column recombination; GEEV normalization/phase/left-vector parity; compare spectra as multisets/residuals. Route detail: findings/04 §3.2.
- [x] **F31 `EigvalsAPI`** (P0): values-only via `Xgeev`; no eigenvector conventions; natural first increment.

### F-P1 — Array API surface and reachable linalg

| ID | Trait / entry | Surface | Note |
|---|---|---|---|
| [x] | **F13** `OpNonzeroAPI` | `nonzero`, mask expansion | #216: deterministic fixed-grid count/scan/emit; device-default order, arbitrary layouts/dtypes and direct/stream tests on CUDA/HIP |
| [x] | **F14** `DeviceArrayIndexAPI` | `array_index`; integer-array indexing | #216: descriptor-table gather with arbitrary indexers/base/output, empty-broadcast and NumPy/ColMajor coverage |
| [x] | **F15** `DeviceArrayIndexAssignAPI` | `array_index_assign`; `x[int_array]=...`; `mask_assign` | #216: shared address plan; per-base parallel/bulk-serial exact last-wins, strict value shapes, casts and direct/stream coverage |
| [x] | **F16** `DeviceMaskIndexAPI` | `mask_select`, `mask_fill`; `x[mask]`, `x[mask]=scalar` | #216: shared compaction/canonical output and separate masked fill; CPU ColMajor placement and broadcast-target guard fixed; both vendors tested |
| [x] | **F17** `DeviceTakeAlongAxisAPI` | `take_along_axis` | #220: whole-buffer fallible readback plus dedicated kernel; CPU 0-vs-1 empty fix |
| [x] | **F18** `DevicePutAlongAxisAPI` | `put_along_axis` | #220: deterministic last-wins and maintainer-approved put-only strict values shape |
| [x] | **F19** `OpCumSumDtypeAPI` | `cumulative_sum_with_dtype` | #209: in-kernel TOut casts, identities/carry/layouts, CUDA/HIP hardware tests |
| [x] | **F20** `OpCumProdDtypeAPI` | `cumulative_prod_with_dtype` | same |
| [x] | **F21** `OpUnraveledArgMaxAPI` | `unraveled_argmax` family | #218: `Vec<Tensor<usize>>` per caller axis; CUDA/HIP hardware and large-Rayon bug fix |
| [x] | **F22** `OpUnraveledArgMinAPI` | `unraveled_argmin` family | same |
| [x] | **F23** `OpPackTriAPI` | `pack_tri`, `pack_tril`, `pack_triu` | #210: single-writer arbitrary-layout kernel; every CudaDType tested on CUDA/HIP |
| [x] | **F24** `OpUnpackTriAPI` | `unpack_tri`, `unpack_tril`, `unpack_triu` | #210: all Sy/He/Ay/Ah/N modes and both orders; CPU He selected-diagonal fix included |
| [x] | **F32** `LstsqAPI` | `lstsq` | #219: normal-range thin-GESVD composition; CUDA/HIP/multi-toolkit gates and explicit subnormal exclusion |
| [ ] | **F33** `ExpmAPI` | `expm` | non-Schur SciPy scaling-squaring Padé; port `matfun` kernel to CUDA buffers or a matmul/solve seam; M–L |
| [ ] | **F34** `CosmAPI` | `cosm` | expm composition at `iA`; after F33 |
| [ ] | **F35** `SinmAPI` | `sinm` | expm composition at `iA`; after F33 |
| [ ] | **F36** `TanmAPI` | `tanm` | expm/sinm/cosm + GESV solve |
| [ ] | **F37** `CoshmAPI` | `coshm` | expm at `A` |
| [ ] | **F38** `SinhmAPI` | `sinhm` | expm at `A` |
| [ ] | **F39** `TanhmAPI` | `tanhm` | expm at `A` + GESV solve |
| [ ] | **F45** scope decision | generalized `eig`/`eigvals` | no cuSOLVER `ggev`; record refusal-by-name vs QZ before promising the generalized form |

`index_select`/`index_put` (host index slices), scalar `get_index`, `bool_select` already work. `allclose_axes` is `unimplemented!` on CPU too — not a CUDA gap.

F17/F18 are not implemented. Grilling fixed generic core whole-buffer index readback/resolution plus dedicated along-axis CUDA/HIP kernels, retaining last-write-wins without rewriting through full-coordinate `array_index`; public and existing device-trait signatures remain unchanged. CPU take 0-vs-1 empty behavior and put oversized/empty values have explicit regressions planned. A separate audit found general/basic `assign` has a distinct oversized-broadcast aliasing bug and should not be silently folded into this device feature PR.

### F-P2 — heavy, blocked, optional

| ID | Trait / feature | Route / blocker |
|---|---|---|
| [x] | **F25** `OpSortAPI` | #221: stable pair bitonic/merge, special-bit and arbitrary-layout contract |
| [x] | **F26** `OpArgSortAPI` | #221: stable original-logical-axis ties; direct complex nuance and public complex refusal |
| [x] | **F27** `OpSearchSortedAPI` | #222: comparator-reusing grid-stride binary search and sorter stream contract |
| [x] | **F28** `OpUniqueAPI` | #225: unique values/all/counts/inverse; direct-final complex stream fix and exact AMD/CI gates |
| [x] | **F29** `OpIsinAPI` | #223: sorted-set membership without assuming sorted input; exact toolkit/AMD/CI gates |
| [ ] | **F40** `SchurAPI` | **deferred indefinitely** by maintainer direction (2026-12-16); no `gees`/`gehrd`/`trsyl` in cuSOLVER |
| [ ] | **F41** `LogmAPI` | **deferred indefinitely**; blocked on Schur |
| [ ] | **F42** `SqrtmAPI` | **deferred indefinitely**; blocked on Schur + `TRSYL` |
| [ ] | **F43** `FractionalMatrixPowerAPI` | **deferred indefinitely**; blocked on Schur |
| [ ] | **F44** `FunmAPI` | **deferred indefinitely**; blocked on Schur; host closure still needs eigenvalues |
| [ ] | **F46** optional `sci` | **deferred indefinitely** by maintainer direction (2026-12-16); not in the 81 |

`eig`/`eigvals` generalized remains a scope decision. F40–F44 and F46 are deferred indefinitely by maintainer direction, not active implementation candidates. Seven matrix functions (`expm`, `cosm`, `sinm`, `tanm`, `coshm`, `sinhm`, `tanhm`) do **not** wait on Schur (correcting the old "all 11 matrix functions are Schur-based" shorthand).

## S — Shape and stride restrictions (Q3)

Full conditions, literals and BLAS comparison: [SHAPE-STRIDE.md](SHAPE-STRIDE.md), [findings/02](findings/02-shape-stride-core.md) (core ops), [findings/03](findings/03-shape-stride-linalg.md) (linalg + matmul).

- [ ] **S1 (P1)** Unary/pair reductions refuse contracted axes that are not one contiguous arithmetic block (`reduce_plan.rs:342-356`; probe [2,3,4] axes [0,2]). Allowed: any axis order, any/negative step, a single-axis broadcast contraction, arbitrary keep layouts. A whole/mixed-axis contraction with strides `[1,0]` is also refused: `test_reduce_stride0` remains 2/4 on CUDA and excluded (#209 measurement). BLAS accepts these contractions. Workaround: `to_contig` / reshape-merge contracted axes / reduce in stages. Fix: generic reduction fallback or copy-in; add tests. **Not a refusal:** stacked `trace`/diagonal-view reductions work on both devices (probes `trace_stacked_f64`, `trace_stacked_c64` match BLAS); the `no unit-stride run` check at `reduce_plan.rs:596-605` is vecdot-only, so a static inference in findings/05 §3 row 5 that `test_trace` has a stacked-layout blocker is refuted. `test_trace` is blocked only by all four tests being i32 (integer `sum`).
- [ ] **S2 (P2)** Reduction planner limits: `MAX_KEEP_AXES = 32` (`reduce_plan.rs:124,235-241`) and u32 grid caps (`reduce_unary.rs:514,549`, etc.) refuse enormous ranks/outputs; BLAS has no such caps. Low practical priority; document or chunk.
- [ ] **S3 (P1)** Arg reductions (`argmax`/`argmin`/`nanarg*`) require the contracted axes to be enumerated in C-order; a transposed contracted block is refused (`reduce_arg.rs:298-308,342-351`; probe [3,2] strides [1,3]; `to_contig` workaround). Single contracted axis with any stride works. Two shared NaN tests are runtime-skipped because of this (`entry_row_cuda.rs:8-13`). Fix: generic C-order contraction path or fallback; add tests. Positive C-order multi-axis acceptance is inferred, not pinned.
  **Deferred after design grilling (2026-12-16):** do not use a whole-tensor C-copy shortcut. Caller axis-tuple order affects CPU indices, C densification can introduce gaps or change K-order output strides, and async temporary ownership needs an explicit contract. A real fix needs a pre-allocation layout classifier and input-plan/output-keep-map design; no implementation is currently recommended.
- [ ] **S4 (P1)** `vecdot` planner refusals (`reduce_plan.rs:459-617`): (a) broadcast keep axes / output part not row-major in shape order — shared `test_vecdot_broadcast` fails; (b) stepped both axes / no unit-stride run — shared `test_vecdot_non_contiguous` fails; (c) gapped contracted block; (d) operands enumerate contracted axes in different memory orders; (e) `vecdot_from` destination must be a dense unit-step row-major run (non-contiguous destination refused; BLAS writes arbitrary destinations); conservative `output_step` over-refusal for size-1 kept axes. Workaround: `to_contig` and/or materialize operands; fix: generic contraction kernel/cuTENSOR route or fallback. Probes `vecdot_*`.
- [x] **S5 (P2)** Implemented and hardware-validated in #217: a separate rank-generic `cross` kernel serves Generic plans only, preserving the planned fast path. High-rank non-affine, negative-stride, broadcast, offset, direct-device, empty and multi-block cases pass on CUDA and HIP.
- [x] **S6 (P1, intentional refusal)** Maintainer direction (2026-12-17): negative-stride `tensordot`/`einsum` need not be implemented on either CUDA or HIP. #217 adds no normalization/fallback and corrects the docs: the descriptor uses `InvalidValue`, public entries normally surface `UnImplemented` with that reason, and existing stride-0/cast incidental copies are disclosed. No AMD hipTensor execution claim is made on gfx1201; its probe refusal remains expected.
- [ ] **S7 (P2, docs only)** `einsum` limits: `NoOptimize` accepts at most 3 operands (`engine.rs:14-16,89`; probe 3 ok, 4 `RuntimeError`); >64 distinct labels per operand/output (`parse.rs:120-155`); default optimizer splits into pairwise/trinary steps. BLAS has no einsum. Maintainer direction (2026-12-16): document these limits only; **do not auto-split `NoOptimize`** — automatic splitting belongs to optimized einsum.
- [x] **S8 (P1)** Implemented and hardware-validated in #217: the rank≤16 naive fast path remains, while a runtime-rank grid-stride fallback handles higher rank and representation/grid limits with checked products and a CUDA+HIP-safe cap. Integer/mixed, negative/broadcast/noncontiguous/ColMajor, resolution and `matrix_power` cases pass on CUDA and HIP. A true second iteration beyond the enormous capped-grid threshold remains an explicit low-risk inspection-only gap.
- [ ] **S9 (P2)** Matmul driver gates and fallbacks: cuBLAS args decline non-affine batch, non-positive matmul-axis strides with extent >1, output n-stride ≠ 1, no unit-stride axis, i32 limits; tiled declines non-f32/f64, non-affine batch, row tiles/`n_batch` >65535, no unit-stride axis (`drivers/cublas_args.rs:105-140`, `drivers/tiled.rs:238-269`). Under default `Effective` and rank ≤16 the chain covers every admitted layout; failures surface under `Emulated`/disabled drivers as route-named `UnImplemented`. Broadcast along matmul axes is a semantic error on both devices. Invalid-empty `matmul_from`/`matmul_with_output` shapes are validated on CUDA but may be ignored by OpenBLAS drivers (CUDA stricter, untested); CUDA legacy i32 paths `try_from`-refuse huge dims while OpenBLAS truncates (theoretical). Add tests for the untested cases; document.
- [ ] **S10 (P2)** Linalg shape/stride: **no entry-tier shape/stride refusal** on CUDA; all 23 entries are equivalent to BLAS (shared `stack.rs` walker; arbitrary batch rank, broadcast/stepped batches, padded/gapped/offset/doubly-strided views; copy vs in-place vs work buffer, WB/NT classes per findings/03 §2–§3). Remaining linalg items: (a) negative-stride linalg/matmul inputs are unverified and the generic strided-copy packs strides as `u64` (`kernels_ops.rs:25,34`) — probe before documenting (S14); (b) entry-level padded/doubly-strided tests are uneven (missing for `svd`, `svdvals`, `eigh`, `eigvalsh`, `pinv`, `solve_general`, `solve_symmetric`, `solve_triangular`, `cho_solve` factors); (c) off-order mutable "untouched" not asserted for `det`/`qr`/`eigvalsh`; (d) `norm` materializes non-c/f-contig input (declared copy, not refusal); (e) `matrix_rank` `rtol` must broadcast to batch shape (shared rule); (f) `solve_symmetric` mutable `a` growth refusal and never-written `a` (shared; stale test comment); (g) `qr`/`det` docs say input is "destroyed" without the off-order caveat. No code fix needed for shape parity; add tests/docs.
- [ ] **S11 (P2)** Test coverage for permissive paths: rank>4 generic fallback for elementwise/where/clip/copy; negative strides in reductions/arg/scan/cross; negative-stride keep axes; ColMajor reductions/args/scans; `vecdot` custom destination; arg multi-axis C-order acceptance; `allclose`/`min`/`max` zero-size; negative-stride linalg/matmul. No known wrong values on tested paths; tests are missing.
- [ ] **S12 (P2)** Zero-size semantics: unary reductions match BLAS (`sum`/`prod` identities; `min`/`max` refuse on both); `allclose` zero-size refuses on both; linalg empty cases return early and are covered by `empty_systems_take_the_early_returns`; `vecdot` is the broken exception (C1). Document intentional parity refusals.
- [ ] **S13 (P2)** Verify negative-stride linalg/matmul input handling before claiming support (findings/03 §3.6): generic strided copy uses `u64` stride packing (`kernels_ops.rs:25,34`); no linalg or matmul test uses a negative stride. Probe an in-order mutable flipped slice and an immutable flipped operand; add tests if correct.
- [ ] **S14 (P2)** Shared-test coverage is narrow: 249 enabled tests include `test_matmul` (i32 only), no half/complex/i128/mixed-promotion/bitwise/scan/integer-reduction coverage; those live only in CUDA-specific `entry_develop` tests. Excluded 32 files / 256 tests (29 audit rows: 12 accurate, 6 partial, 6 stale/misleading, 1 partly stale, 4 omitted files). Track enabling as features land (T1, T5).

## D — Dtype and form gaps inside shared traits

Full matrix and capability ladder: [findings/05-dtype-form-gaps.md](findings/05-dtype-form-gaps.md). Root cause: CUDA narrows dtypes through capacity traits (`CudaDType`, `CudaArith`, `CudaReal`, `CudaFloat`, `CudaTranscend`, `CudaCmp`, `CudaQuery`, `ReduceAcc`, `CutensorDType`), while OpenBLAS generic bodies inherit Rust/std/`num` operator impls.

- [ ] **D1 (P1)** Half/bf16 coverage is storage-level, not arithmetic-level: `f16 + f16`, `sin(f16)`, `sum(f16)`, `min`/`max`/`mean`/`var`/`std`/`l2_norm`/`count_nonzero`/scans/`clip`/round/abs/sign/conj fail (`CudaArith`, `CudaTranscend`, `CudaReal`, `CudaFloat`, `ReduceAcc` exclude half); `isclose` half tolerance refused (`kernels/exprs.rs:307`). Half works for storage/creation/transfers/formatting/comparisons/queries/same-dtype `where`/`astype` bool↔half/matmul/tensordot/`vecdot` (probe: 100-elem f16/bf16 = 200.0 both devices, half accumulation). Probes `half_add`, `half_sin`, `half_sum`; BLAS passes. Decide policy: half as first-class elementwise/reduction dtype (promote in kernel or native sm_120 paths) or document as storage/matmul-only; add tests.
- [ ] **D2 (P1)** Integer reductions: `sum`/`prod`, `min`/`max` (also `Float`-bound), `trace` fail for integers on CUDA (`ReduceAcc` = f32/f64/c32/c64; `min`/`max` = f32/f64), while BLAS supports them; `count_nonzero` excludes complex/half/i128 (CPU `PartialEq+Zero` supports all); arg reductions on ordered integers **do** work (`CudaCmp`). Integer `mean` is unsupported on **both** devices (CPU requires `ComplexFloat`) — not a gap. Probes `int_sum`, `int_minmax`, `int_trace`; `test_sum`/`test_prod`/`test_min`/`test_max`/`test_trace` blocked. Fix: integer + half accumulators/min-max, complex/half count_nonzero; add tests. **Status (2026-12-16): integer sum/prod/min/max/trace and complex/half/integer `count_nonzero` delivered in #203; half arithmetic/min/max remain.**
- [ ] **D3 (P1)** Complex and half scans: plain `cumsum`/`cumprod` bound `CudaReal` (ints+f32/f64; no complex/half), BLAS supports complex/half. Probe `complex_cumsum`; `test_cumulative` plain cells blocked by CudaReal only for complex/half? (plain integer scans work per findings/05). **Status:** complex plain scans delivered in #206; explicit-dtype scans in #209, with modular integer carry fixes and shared dtype tests. Only half scans remain.
- [x] **D4 (P1)** Reduction `_dtype` accumulators: #209 widens sum/prod to CPU-compatible integer/real/complex output pairs, retains real-float mean/var/std, casts inside the kernel, and enables `test_reduce_dtype` on CUDA/HIP. Complex→real now matches the CPU's compile-time `DTypeCastAPI` refusal instead of runtime `UnImplemented`. `test_reduce_stride0` remains excluded only for its measured S1 mixed-axis `[1,0]` refusal (2/4).
- [ ] **D5 (P1)** Promoting forms are same-dtype-only (where CPU uses `DTypePromoteAPI`): `where`, `clip` bounds, `pow`, `maximum`/`minimum`/`floor_divide`, and real special functions. Fix: promotion/cast dispatch mirroring the common core forms; add mixed tests. **Status (2026-12-17): `where`/`clip`/`pow` delivered in #204, maximum/minimum/floor_divide in #211, and `atan2`/`copysign`/`hypot`/`nextafter` in #215. Only `logaddexp` remains same-dtype, deferred for its naive-formula/complex contract. Maintainer decision in #217: retain ordinary vendor `hypot`/`hypotf`; do not specialize a custom Borges/Alg5/f64-promotion implementation. #217 narrows and documents the measured CPU/NumPy/HIP boundaries, including both overflow directions and the f32 thresholds.**
- [ ] **D6 (P2)** Unary dtype gaps: half/i128 for `round`/`ceil`/`floor`/`trunc`/`abs`/`sign`/`signbit`/`conj`/`square`/`ext_neg`; integer transcendentals are not widened to float on CUDA (`dtype.rs:79-83` documented divergence) while BLAS widens; `i128`/`u128` excluded everywhere. Fix: share cast/promotion or document; add explicit unary dtype tests (shared `test_unary_math` doesn't cover these).
- [ ] **D7 (P2)** i128/u128 policy: no `CudaDType` impl (no portable CUDA C type). Works: `asarray`/`from_vec`/`from_scalar`/`full`/`zeros`/`ones`/`uninit`/`to_scalar`/`get_index`/`to_device`/raw `to_cpu_vec`/view-only manipulation. Fails: arithmetic/comparison/logic/unary/reductions/linalg, `astype`, `to_vec` (needs `OpAssignAPI`), `clone` of owned tensor, `to_owned`, `to_contig`, `tile`/`repeat`/`roll`/`concat`/`stack`, `eye`, `arange`, `tril`/`triu`, `Display`/`Debug` formatting. CPU supports same-type i128/u128 nearly everywhere (mixed promotion lattice excludes them). Decide: (a) make POD-gated basics (`clone`, `to_vec`, `to_contig`, format, `arange`, `eye`, `tril`) work and document storage/transfer-only, or (b) 128-bit emulation kernels (low demand). Recommend (a) + docs; probe `i128_add` fails, BLAS passes.
- [ ] **D8 (P1)** Integer/bool `tensordot`/`einsum`: `CutensorDType` excludes integers/bool; `tensordot` requires cuTENSOR with no fallback; BLAS integer tensordot works through naive fallback (shared `test_tensordot` blocked, plus f64 cells need libcutensor at runtime with no skip). `DeviceExtTensordotAPI` mixed path still requires `TC: CutensorDType`, so promoted integer pairs fail. Fix: naive fallback for non-CutensorDType/unavailable library; add tests.
- [ ] **D9 (P2)** Linalg driver options: `eigh` accepts only `"evd"`/`"gvd"` (CPU also `"ev"`/`"gv"`; probe `eigh_driver_ev` → `InvalidValue`), `svd` defaults `"gesvd"` and refuses `"gesdd"` (CPU defaults `"gesdd"`; probe `svd_driver_gesdd` → `UnImplemented`). Vectors accepted only for `"evd"`/`"gvd"` on both; `subset_by_*` refused identically on both (not a gap). Fix: map or refuse by name/document; expose CUDA driver options.
- [ ] **D10 (P2)** Complex Hermitian `ldl`/`solve_symmetric` depend on cuSOLVER `Xhetrf`/`Xsytrs`; available on CUDA 13.4 (probe `ldl_complex_hermitian` ok), refused by name on libraries without the X symbol; CPU LAPACK supports it. Document toolkit requirement.
- [ ] **D11 (P2)** Linalg dtype coverage matches on `CudaBlasFloat` (f32/f64/c32/c64) = OpenBLAS `LapackDriverAPI`; new entries should keep the bound.
- [ ] **D12 (P2)** `isclose`/`allclose`: `allclose_all` matches BLAS (promoting, arbitrary layouts, complex/half where numeric); half tolerance refused (D1); `allclose_axes` `unimplemented!()` on both; `OpIsCloseAPI` CPU-only on both. Add half-tolerance handling or document; add tests.
- [ ] **D13 (P2)** Device-trait dtype breadth beyond user calls: `DeviceMatMulAPI` lacks i128 (CPU same-type i128/half works); `DeviceOuterAPI`/`DeviceCrossAPI` use `CudaArith` (no half/i128); `DeviceVecdotAPI` is same-dtype (CPU generic mixed via `OpMul`; mixed `ext_vecdot` excluded); `DeviceMatMulAPI` bound-too-loose complex→real is C5. Decide whether to align device-trait breadth or document.
- [ ] **D14 (P2)** `vecdot` empty/complex are C1/C2; bool/half policy is C4; `OpMeanAPI` half missing (CPU supports half mean; integer mean excluded on both); `OpL2Norm`/`Var`/`Std` half missing (D1).
- [ ] **D15 (P2)** Shared tests do not exercise `rt::neg`, `ext_add/sub/mul/div` (only `ext_neg`), `ext_bit*`/`ext_shl/shr`, `logaddexp`, half, i128/u128, integer/`_dtype` scans, complex vecdot conjugation; those live only in CUDA-specific tests. The four real special functions now have shared CPU/CUDA/HIP rows from #215. Add remaining core-level parity coverage with the features (D15 overlaps T4).

## T — Tests and docs

- [ ] **T1** Update `crates-device/rstsr-cuda/tests/README.md:116-139` exclusion reasons using the row-by-row audit in findings/05 §3 (29 rows over 32 excluded files / 256 tests: 12 accurate, 6 partial, 6 stale/misleading, 1 partly stale, 4 omitted files). Highest-impact corrections:
  - `test_diff`: blocker is `.mapv(...)` at `test_diff.rs:84` (host closure), not integer `diff` (probe `diff_i32` matches BLAS).
  - `test_clip`: same-dtype int/uint clip works; blockers are mixed-promotion bounds (`test_int_out_of_range`, `test_promotion`, `test_scalar`, `test_int_bounds`).
  - `test_arithmetic`: blocker is mixed-width `pow` (`i8×i16→i16`); no `rt::neg` call in the file; `ext_neg` works.
  - `test_cumulative`: 9/10 tests should pass; `test_with_dtype` needs `OpCumSum/CumProdDtypeAPI` (F19/F20).
  - `test_trace`: all four tests are i32 → integer `sum` (D2); stacked/diagonal trace f64 and c64 work on both devices (probe). No layout blocker.
  - `test_vecdot`: complex NVRTC + no conjugation (C2), empty uninit (C1), broadcast/non-contiguous layout refusals (S4); only basic/broadcast_fails/same_axes are expected to pass as-is.
  - `test_where`: mixed-dtype is real; "borrowed-input where" is borrowed `asarray` (CPU-only), same-dtype where works incl. half/complex/views.
  - `test_tensordot`: add runtime libcutensor caveat for f64; `test_indexing` names mask/nonzero it doesn't use; `test_array_index_assign`, `test_take_along_axis`, `test_put_along_axis` are omitted rows; `test_put_along_axis` also depends on C3 duplicate policy; `test_argsort`/`test_take_along_axis` also need `mapv`; `test_searchsorted_with_sorter` needs sort/argsort; `test_associated_methods` also needs integer sum; `test_reduce_dtype`/`test_reduce_stride0`/`test_reduce_args` second blockers.
- [ ] **T2** Fix current-`main` docs that contradict code: `lib.rs:77` (`allclose` listed absent), `lib.rs:61-64` (take/put device index claim), `lib.rs:53` ("tensordot view-only"), `lib.rs:76` (`min`/`max` "real or integer"), `conversion.rs:187` ("peer copy"), `tests/README.md:133` (`ReduceAcc` only f32/f64), `.github/workflows/tier3-cuda.yml:7` ("216 tests"), `creation.rs:23` stale half/complex host-path comment; `lib.rs` divergence list omissions (`OpNegAPI` absent not narrower; `index_put` duplicates; elementwise integer overflow/pow wrap; `_dtype` accumulator limits; min/max; count_nonzero; scans; arg; vecdot; tensordot/einsum dtype/libcutensor/negative-stride; i128/u128 limits; integer pow host sync); `matmul/doc.md:219,836-844` ("total" ranks); `qr.rs:7-10`/`det.rs:7-12` off-order wording; `solve_symmetric` test comment ("a is destroyed"); `flip_trans` "only conjugated copies" comment.
- [x] **T3** Corrected in #217 for the intentional S6 refusal: negative-stride descriptor/public errors, incidental copies, zero-extent ordering and non-negative-stride wording now match the engine; the false `Layout::new` claim is removed.
- [ ] **T4** Add hardware/classifier tests for permissive and refusing paths (S11, findings/02 §6.2, findings/03 §3.6, findings/05 §5): reduction gapped refusal; arg C-order multi-axis acceptance; stacked trace f64/c64 parity (permissive, already probed); cross generic refusal; negative-stride reduction/arg/scan/cross; rank>4 generic; vecdot empty/complex/half/bool/custom dest; matmul naive rank>16 + matrix_power rank>17; invalid-empty matmul_from; tensordot negative-stride refusal; allclose/min-max zero-size; entry-level padded/doubly-strided `eigh`/`svd`/`pinv`/solve tests; off-order-untouched assertions; `rt::neg`/`ext_bit*`/half/i128/mixed-promotion tests; half `arange`/`linspace` NVRTC outcomes. Optional non-blocking #215 follow-up: host-side generated-string pins for the folding-sensitive copysign expressions (exact CUDA+HIP hardware regressions already cover them).
- [ ] **T5** Update `tests/README.md` counts/CI comment and target wiring as blockers land; split multi-blocker files (`test_vecdot`, `test_trace`, `test_reduce_args`, `test_reduce_dtype`, `test_reduce_stride0`, `test_cumulative`, `test_where`, `test_tri` pack/unpack) so CUDA can enable the passing parts and the shared suite begins covering CUDA capability traits.
- [ ] **T6** Keep old trackers as historical snapshots; note supersession (this tracker) in `.claude/memory/MEMORY.md` and update memory entries as features land; record new durable facts in memory per trajectory convention.
- [ ] **T7** `ROADMAP.md` P0-1 (`OpNegAPI`) has been open since 2026-11-24; if it lands, tick it in the historical roadmap or note the supersession.
- [ ] **T8** After D1/D7 policy decisions, document the supported dtype set at user level (half storage-only vs full; i128/u128 storage/transfer-only with exact failures; integer mean unsupported; scan/complex limits; linalg driver names and Xhetrf toolkit gate).

## X — Excluded / not gaps (no action)

| Item | Why not a gap |
|---|---|
| 26 BLAS driver traits (`*DriverAPI`, `BlasDriverBaseAPI`) | host-`Vec` driver tier; CUDA has its own driver seam; parallel by design |
| 2 CPU-only traits (`BlasThreadAPI`, `DeviceRayonAPI`) | no GPU meaning |
| 9 host-closure traits (`OpReduceCustomAPI`, `OpSortCustomAPI`, `Op_Mut*_Ref*`) | host closures cannot enter a device kernel |
| 5 `DeviceExt*` linalg traits | instruction exclusion; BLAS implements none; `DeviceExtTensordotAPI` is CUDA-only; mixed ext linalg absent on both |
| `OpExtAdd/Sub/Mul/Div/Neg` | already common; `ext_*` arithmetic at parity |
| Complex `min`/`max` | unsupported on both (no ordering); probe both fail |
| Integer `mean` | unsupported on both (CPU requires `ComplexFloat`; no integer widening) |
| `allclose_axes` | `unimplemented!` on both devices |
| `OpIsCloseAPI` | CPU-only on both devices |
| Borrowed-slice `asarray` (`&[T]`), `mapv` | CPU-only `Raw = Vec<T>` patterns, not CUDA features to import; block shared tests |
| `eigh` subset by index/value | refused identically on both devices |
| `ext_tensordot`, `cuda::einsum` | CUDA-only extras; not BLAS features (tracked only under S6/S7 for their own limits) |

## Recommended order

1. **Complete:** all requested F32/F21/F22/F17/F18/F25-F29 features and the separate broadcast-assignment fix are merged. Final main is `34914659`; PR head `9f8e99a0` is tree-identical to merged main and all local worktrees are clean.
2. **Next:** no campaign implementation remains. Maintainer follow-up is welcome; no release/publish/direct-main push occurred.
3. **Later:** F33–F39; generalized eig; remaining S/T/D policy items. General/basic `assign` oversized broadcasting is a separate confirmed bug candidate. F40–F44/F46 remain deferred indefinitely.

**Snapshot note:** 2026-12-15, `rstsr` `a73ec1cd`; regenerate data before reuse. See [README.md](README.md) for the overall answer and [EVIDENCE.md](EVIDENCE.md) for reproduction.

# CUDA device feature, shape/stride audit — 2026-12-15

Audit of the current CUDA device implementation in `rstsr`, answering:

1. **Q1** — Do existing trajectory artifacts already track CUDA device features?
2. **Q2** — Which features of the **BLAS device** (`DeviceOpenBLAS`, not `DeviceFaer`) are missing from the CUDA device?
3. **Q3** — Which operations that should accept all shapes/strides are only partially allowed on CUDA?

**Baseline:** `rstsr` `main @ a73ec1cd` (2026-12-15), clean tree. **No `rstsr` file was modified.** Environment: RTX 5070 Laptop (sm_120), CUDA 13.4, cuTENSOR 2.8.1, OpenBLAS 0.3.34. **Scope exclusions:** the `ext_` linalg device traits (`DeviceExtMatMulAPI`, `DeviceExtVecdotAPI`, `DeviceExtOuterAPI`, `DeviceExtCrossAPI`, `DeviceExtTensordotAPI`) are out of scope per instruction — OpenBLAS implements none of them (the mixed-dtype ones exist on neither BLAS device; `ext_tensordot` is CUDA-only). Optional `sci` is treated separately.

**Deliverable map**

| File | What it is |
|---|---|
| [TRACKER.md](TRACKER.md) | **Living checklist** — actionable items with priorities, routes, acceptance, IDs (`C/F/S/D/T/X`) |
| [EXISTING-TRACKERS.md](EXISTING-TRACKERS.md) | Q1 answer: old trackers, their staleness, current-doc inconsistencies |
| [FEATURE-GAPS.md](FEATURE-GAPS.md) | Q2 answer: trait diff classification, all 44 real gaps, linalg routes, E-class dtype/form summary, `sci` |
| [SHAPE-STRIDE.md](SHAPE-STRIDE.md) | Q3 answer: per-family shape/stride permissions, exact refusals, probe results, BLAS comparison |
| [EVIDENCE.md](EVIDENCE.md) | Reproduction: commands, environment, baseline tests, probe recipes/results, file:line index |
| [findings/](findings/) | Raw audit reports: `01` trackers, `02` shape/stride core, `03` shape/stride linalg+matmul, `04` feature gaps, `05` dtype/form |
| [data/](data/) | Generated trait diff, raw trait lists, baseline test logs, runtime/compile probe logs |
| [probes/](probes/) | `shape_stride` runtime probe (CUDA vs OpenBLAS), `compile_forms` compile probe, `xgeev` vendor-contract probe, and the stopped `lstsq` scaling feasibility probe |
| [scripts/](scripts/) | `trait_inventory.py` (rustdoc-JSON trait diff), `run-compile-probe.sh` |

---

## Answers at a glance

### Q1 — Existing trackers

**Yes, but only pre-merge snapshots; there is no current tracker.** Two whole-backend trackers exist:
- `2026-11-24-cuda-status-roadmap/` (broadest: 14 areas, function matrix, dtype/streaming matrices, roadmap) at `261021/cuda @ 9c7d49a`.
- `2026-11-29-cuda-openblas-parity/` (most authoritative trait-level snapshot + generated diff) at `a253e18` vs `main @ 57e07ba`.

Both predate the merge of `rstsr-cuda` (PR #178) and all later main-branch work (#181, #182, #185, #191, #194, #197, #198, #199). After 2026-11-29 there are only subsystem/campaign records (`2026-12-03-cuda-linalg`, `2026-12-06-cuda-eigh`, `2026-12-09-cuda-linalg-rest`, `2026-12-08-cuda-cubin`, `2026-12-11-gemm-computetype-route`, `2026-12-14-cuda-linalg-compute-policy`) plus `.claude/memory/` digests. Old trackers are stale on `tril`/`triu`, `allclose`, the 23-entry linalg tier, matmul dtypes/driver chain, complex reductions, B4 middle-axis reductions, `astype`, `compute_type_32f`/`RSTSR_CUDA_MATMUL`; their trait counts (`272/171/141/106/2`) are obsolete (now `272/208/166/81/14`). Still-valid gaps include `OpNegAPI`, indexing/masking/`nonzero`, sort/search/set, `pack_tri`, mixed bitwise, `_dtype` scans, host-`Vec` gates, streaming extras, `publish = false`. Details and the 7 current-`main` doc inconsistencies (e.g. `lib.rs:77` still lists `allclose` absent): [EXISTING-TRACKERS.md](EXISTING-TRACKERS.md), [findings/01](findings/01-existing-trackers.md).

### Q2 — Features BLAS has that CUDA lacks

**44 real gaps among 81 OpenBLAS-only traits**, plus E-class dtype/form gaps inside shared traits.

- **27 core traits**: 5 indexing/masking (`DeviceArrayIndex*`, `DeviceMaskIndexAPI`, `DeviceTake/PutAlongAxisAPI`) + `OpNonzeroAPI`; sort/search/set (5); scan-`_dtype`/unraveled-arg (4: `OpCumSumDtypeAPI`, `OpCumProdDtypeAPI`, `OpUnraveledArgMaxAPI`, `OpUnraveledArgMinAPI`); operators/triangular (12: `OpNegAPI`, 5 `OpExtBit*`/shift, 4 consuming `%`/`<<`/`>>`, `OpPackTriAPI`/`OpUnpackTriAPI`).
- **15 `rt::linalg` entries** (OpenBLAS 38 vs CUDA 23): `eig`, `eigvals`, `lstsq`, `expm`, `cosm`, `sinm`, `tanm`, `coshm`, `sinhm`, `tanhm`, `schur`, `logm`, `sqrtm`, `fractional_matrix_power`, `funm`. **Ten are reachable**: `eig`/`eigvals` (standard form) via `cusolverDnXgeev` (CUDA ≥ 12.6), `lstsq` via the existing SVD/pinv composition, `expm` + six trig/hyperbolic via the non-Schur `matfun` kernels. **Five are blocked** on a complex Schur form + `TRSYL` that cuSOLVER does not expose. Generalized `eig((a,b))` has no `ggev`; record scope.
- **2 aliases**: `DeviceNumAPI`, `DeviceComplexFloatAPI` (pure marker impls; all components present).
- **Not gaps (37)**: 26 BLAS driver-tier traits (host `Vec<T>`; CUDA has its own driver seams), 2 CPU-only threading, 9 host-closure traits. **Excluded per instruction:** the 5 `DeviceExt*` linalg traits (OpenBLAS lacks all; `ext_tensordot` is CUDA-only).
- **Cheapest wins (P0):** `OpNegAPI`, 5 `OpExtBit*`/shift, 4 consuming `%`/`<<`/`>>`, 2 aliases; `rt::neg`/`-a` does not compile today, while `rt::ext_neg` works.
- **E-class gaps:** half/bf16 arithmetic and reductions/transcendentals (`f16+f16`, `sin(f16)`, `sum(f16)` fail; half vecdot works), integer reductions (`sum`/`prod`/`min`/`max`/`trace`; integer `mean` is unsupported on both), `count_nonzero` (no complex/half), complex and half scans, `_dtype` scans, integer-accumulator `_dtype` reductions, promoting forms (`where`, `clip`, mixed-width `pow`, `maximum`/`minimum`/`floor_divide`, integer/half `atan2`/`copysign`/`hypot`/`nextafter`/`logaddexp`), half `isclose` tolerance, integer `tensordot`, i128/u128 (storage/transfer only; even `clone`/`to_vec`/`to_contig`/format fail), linalg driver options (`eigh` `"ev"`/`"gv"` refused; `svd` `"gesdd"` refused), `index_put` duplicate-index refusal, complex `vecdot` and empty `vecdot` (see "new findings").
- **Optional `sci`** (`CDistAPI`, `LebedevRuleAPI`): OpenBLAS has it, CUDA has no `sci` feature; P2/on-demand.

Verified with the compile probe: `neg`, `int_sum`, `int_minmax`, `int_trace`, `complex_cumsum`, `cumsum_dtype`, `half_add`, `half_sin`, `half_sum`, `i128_add`, `where_mixed`, `clip_mixed` all fail on CUDA and compile on OpenBLAS; `where_same`, `clip_i32`, `diff_i32`, `ext_add` pass on both. Details: [FEATURE-GAPS.md](FEATURE-GAPS.md), [findings/04](findings/04-feature-gaps.md), [findings/05](findings/05-dtype-form-gaps.md).

### Q3 — Shape and stride permissiveness

**Mostly permissive, but yes: six CUDA-only restriction classes and several correctness/behaviour defects.** No core operation requires C-/F-contiguity; elementwise, `where`/`clip`, fill/assign/astype/copy, manipulation, `outer`, `allclose`, `tril`/`triu`, scans (real dtypes), `index_select`/`index_put`, and arbitrary-layout matmul/tensordot views accept arbitrary strides, offsets, negative strides where tested, and stride-0 broadcast. The restrictions:

1. **Unary/pair reductions** need the contracted axes to be **one contiguous arithmetic block** (any axis order/step/negative step/single broadcast axis allowed); gapped contractions (e.g. `[2,3,4]` axes `[0,2]`) are refused with `UnImplemented` (`reduce_plan.rs:342-356`), and `>32` kept axes are refused (`MAX_KEEP_AXES`). BLAS accepts. Probe confirms; `to_contig`/reshape is the workaround.
2. **Arg reductions** need the contracted axes to enumerate in **C-order**; a transposed contracted block (`[3,2]` strides `[1,3]`) is refused (`reduce_arg.rs:342-351`; two shared NaN tests are runtime-skipped for this). Single contracted axis with any stride works. BLAS accepts.
3. **`vecdot`** refuses broadcast keep axes (shared `test_vecdot_broadcast` fails), non-contiguous/stepped-both operands (shared `test_vecdot_non_contiguous` fails), gapped contracted blocks, mismatched contracted-axis memory order, and non-dense `vecdot_from` destinations; it also has the `output_step` singleton over-refusal. BLAS accepts all these.
4. **`cross`** has no rank-generic plan walk: a high-rank scattered view (>4 unsquashable axes) is refused (`elementwise.rs:500-551`; probe rank-6 permuted view; infallible `rt::cross` panics). BLAS accepts.
5. **`tensordot`/`einsum` (cuTENSOR)**: negative strides on any operand or output are refused (`descriptor.rs:31-45`; probe flipped operand; BLAS accepts); need loadable `libcutensor` with no fallback; `NoOptimize` accepts ≤3 operands (probe 3 ok, 4 refused); ≤64 labels; integer dtypes unsupported.
6. **Naive matmul** refuses batch rank >16 (`naive.rs:181`; probe i32 rank-17 fails even with all-singleton batch axes; f64 rank-17 works via cuBLAS). This is the only shape refusal in linalg (`matrix_power` inherits it only for non-affine/rank >16 stacks; `pinv` unaffected).

**Linalg:** aside from the naive matmul rank limit, all 23 linalg entries are shape/stride-equivalent to BLAS: arbitrary batch rank, broadcast/stepped batches, padded/gapped/offset/doubly-strided views are accepted (copy vs in-place vs work buffer differs, BLAS-equivalent). cuBLAS/tiled layout gates are hidden by the fallback chain under default `Effective` and surface only under `Emulated`/disabled drivers. **Caveats:** negative-stride linalg inputs are untested and CUDA's generic strided-copy packs strides as `u64` (`kernels_ops.rs:25,34`), so support is unverified; `matmul_from`/`matmul_with_output` validate shapes before the empty early return on CUDA, while OpenBLAS drivers return early and may ignore an invalid empty shape; CUDA legacy i32 paths `try_from`-refuse huge sizes while OpenBLAS raw wrappers truncate (theoretical). Driver-name/toolkit gates (`gesdd`, `ev`/`gv`, subsets, Hermitian `Xhetrf`) are form/option differences, not layout rules. **Same refusals on both devices** (not CUDA gaps): zero-size `allclose`/`min`/`max`; `allclose_axes` unimplemented; broadcast output destinations (`*_from`/`*_with_output`); shape preconditions; integer `mean`. Details + exact literals + probe evidence: [SHAPE-STRIDE.md](SHAPE-STRIDE.md), [findings/02](findings/02-shape-stride-core.md), [findings/03](findings/03-shape-stride-linalg.md).

---

## New findings worth highlighting

1. **Empty `vecdot` returns uninitialised storage, not the zero identity.** `rt::vecdot(zeros([0]), zeros([0]))` returns `1` (observed three times) vs BLAS `0`; `[2,0]×[2,0]→[2]` refuses with `InvalidLayout`. `vecdot_launch` early-returns before writing when `n_contract == 0`; the fresh output is uninitialised. Public-API correctness bug (C1).
2. **Complex `vecdot` fails at NVRTC compile time** with a runtime panic: the kernel casts `(@T@)0` (no `int -> rstsr_complex<double>` constructor) and calls `__shfl_down_sync` on `rstsr_c64` (no overload). Even after compiling, the kernel does not conjugate the first operand, while CPU/BLAS computes `conj(a)·b` (`test_vecdot_complex` expects `10-4j`). The trait bound `T: CudaDType` admits complex, so the failure is runtime, not compile-time (C2).
3. **`vecdot` broadcast/stepped/non-contiguous refusals** mean shared `test_vecdot_broadcast` and `test_vecdot_non_contiguous` would fail; they are hidden by the file's compile-time exclusion, whose stated reason ("only f32/f64 reductions") is stale. **f16/bf16 `vecdot` does work** (100-element cross-warp probe = 200.0 on both devices; accumulates in half precision) — correcting the static guess that half would not compile.
4. **Arg reductions and gapped reductions** (Q3 #1–#2) are confirmed by runtime probes with exact error locations; the old B4 middle-axis refusal is indeed fixed.
5. **`cross` rank-generic refusal** is a new shape restriction (previously untracked); a rank-6 permuted view returns `UnImplemented` (panic through `rt::cross`) while BLAS succeeds.
6. **cuTENSOR negative-stride refusal** contradicts current docs ("any strides"); a flipped `tensordot` operand fails with `negative stride -4 ... flip the operand into a materialized copy first`, BLAS works. `einsum` NoOptimize also refuses 4 operands. **Stacked `trace` works on both devices** (probe `trace_stacked_f64`/`trace_stacked_c64` match BLAS); a static inference in findings/05 §3 row 5 that it would hit the unit-stride check was wrong — the `no unit-stride` refusal at `reduce_plan.rs:596-605` is in the two-operand (vecdot) classifier only, not the unary reduction planner.
7. **Integer matmul batch rank >16** fails only on the naive route (i32 probe); f64 rank-17 uses cuBLAS and passes. **`index_put` refuses duplicate indices by name** (`adv_index_ops.rs:20-28`) where CPU/NumPy use last-write-wins — an implemented-op behaviour divergence (`test_put_along_axis` depends on it).
8. **Test-exclusion reasons are partly stale** (29 audit rows over 32 excluded files / 256 tests vs 249 enabled tests: 12 accurate, 6 partial, 6 stale/misleading, 1 partly stale, 4 omitted files): integer `diff` now compiles and matches BLAS (real blocker is `mapv` in `test_diff.rs:84`); same-dtype integer `clip` works (real blocker is mixed-promotion bounds); `test_arithmetic`'s blocker is mixed-width `pow` (not integer power/negation; `rt::neg` is not even tested in shared tests); `test_trace`'s reason is inaccurate (all four tests are i32 → integer `sum`; stacked f64/complex trace works) and `test_vecdot`'s reason is inaccurate; `test_cumulative`'s "integer" reason is inaccurate for plain scans (`_dtype` forms are the blocker); `test_where`'s "borrowed-input where" is borrowed `asarray`, not `where`. Full row-by-row audit: findings/05 §3.
9. **Baseline re-run:** `--lib` 307, `entry_develop` 299, `entry_linalg_cuda` 206 all pass on 2026-12-15.

---

## Verification snapshot

- Trait inventory regenerated at `a73ec1cd`: `272 / 208 / 166 / 81 / 14`; exact partition of the 81 (27 + 15 + 2 + 26 + 2 + 9) script-checked.
- Tests: 307 lib + 299 `entry_develop` + 206 `entry_linalg_cuda` passed (logs in `data/`; doctests record 20 from #199).
- Runtime probe: 47 result lines (~50 cases) on RTX 5070 vs OpenBLAS, log `data/probe-shape-stride.log`.
- Compile probe: 34 bins (17 forms × CUDA/OpenBLAS), log `data/probe-compile-forms.log`.
- `rstsr` working tree clean before and after; only `rstsr/target/` build artifacts touched.

## Caveats

- This is a **dated snapshot** (`a73ec1cd`); re-run the inventory and probes before relying on it later. It is not a maintained file, though `TRACKER.md` is written to be updated.
- Old trajectory trackers are historical; current `main` docs also contain stale statements listed in [EXISTING-TRACKERS.md](EXISTING-TRACKERS.md) §2.4.
- The initial audit made no implementation. Follow-up status is maintained in [TRACKER.md](TRACKER.md), and all five feature PRs plus the SYSV fix are merged: C1/C2/C4 and F1–F12 in [RESTGroup/rstsr#201](https://github.com/RESTGroup/rstsr/pull/201) (`f0e87db4`); standard F30/F31 in [RESTGroup/rstsr#202](https://github.com/RESTGroup/rstsr/pull/202) (`12a1a076`); the D2 integer/count subset in [RESTGroup/rstsr#203](https://github.com/RESTGroup/rstsr/pull/203) (`0704889a`); the D5 where/clip/pow subset in [RESTGroup/rstsr#204](https://github.com/RESTGroup/rstsr/pull/204) (`ee3caaab`); the C7 pivot-ordering fix in [RESTGroup/rstsr#205](https://github.com/RESTGroup/rstsr/pull/205) (`2db037e2`); the D3 complex plain-scan subset in [RESTGroup/rstsr#206](https://github.com/RESTGroup/rstsr/pull/206) (`54d48b74`). All passed independent review and required CI; CuPy/PyTorch reference-review findings were folded into the branches before merge, with deferred non-blocking items recorded in the workflow decisions log. F32 was stopped at the probe stage without implementation.
- `DeviceFaer`, performance and older CUDA toolkits were not audited (except where the 12.8/13.4 headers and cudarc bindings confirm `Xgeev` availability).

---

*Task directory: `2026-12-15-cuda-feature-tracker/` on branch `261215/cuda-feature-audit`. The audit was committed locally; follow-up implementation is delivered separately through the linked `rstsr` PRs.*

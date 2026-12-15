# 05 — Dtype and API-form gaps inside shared traits (Q2b)

**Question Q2b.** Which gaps does trait *presence* fail to reveal: dtype coverage and API-form coverage *inside* traits that both devices implement (integer/complex reductions, `_dtype` forms, `where`/`clip`/promoting binaries same-dtype-only, half/bf16, `i128`, scans, complex/arg forms, layout- and driver-option refusals)? And do the compile-time exclusions in `crates-device/rstsr-cuda/tests/README.md` match the code at `main @ a73ec1cd`?

**Baseline and method.** `rstsr` at `main @ a73ec1cd` (2026-12-15), clean tree, **read-only**. Reference device: `DeviceOpenBLAS` (default features), whose elementwise/reduction bodies are the symlinked `rstsr-core/src/feature_rayon/auto_impl/` (`DeviceRayonAutoImpl`), plus `rstsr-blas-traits/device_impl/device.rs`; CPU serial checked where it differs. **No `cargo` build/test, no CUDA run, no network** — every claim below is static reading of source and installed CUDA headers. NVRTC-level consequences are marked *(inferred)* where no GPU was run.


> **Lead correction (2026-12-15, runtime probe):** the stacked-`trace` layout claim in §3 row 5 / §5 (and the corresponding `test_trace` "second blocker") is **refuted**. `trace` on `[2,3,3]` f64 and c64 matches OpenBLAS on CUDA (probe `trace_stacked_f64`, `trace_stacked_c64`); the `no unit-stride run` refusal at `reduce_plan.rs:596-605` belongs to the two-operand `classify_reduce` (vecdot), not the unary `classify_reduce_k` used by `sum`/`trace`. `test_trace` is blocked only because all four tests are i32. The lead probe also resolved the half-`vecdot` open question: 100-element f16/bf16 contractions give `200.0` on both devices (so half vecdot compiles and runs, accumulating in half precision); complex vecdot still fails NVRTC and lacks conjugation. Everything else in this report stands as written; the consolidated docs use the probe results.

**Companion reports.** `04-feature-gaps.md` owns the 81 OpenBLAS-only trait names and the 15 missing linalg entries; `01-existing-trackers.md` §3 owns old-artifact staleness and §3.5 already flags some current-doc inconsistencies. This report does **not** re-list trait absences except to separate them from gaps inside present traits. All paths below are relative to `rstsr/` unless noted.

**Answer in one paragraph.** The shared trait surface is broad, but on CUDA every kernel family narrows its dtypes through capability traits (`CudaDType`, `CudaArith`, `CudaReal`, `CudaFloat`, `CudaTranscend`, `CudaCmp`, `CudaQuery`, `CudaReal` for scans, `ReduceAcc`), while OpenBLAS's generic bodies inherit Rust/std and `num` operator impls: OpenBLAS therefore covers `i128`/`u128`, `half` (f16/bf16) arithmetic and reductions, complex `cumsum`/`cumprod`, integer `sum`/`prod`/`min`/`max`, integer and complex `_dtype` accumulators, and full `DTypePromoteAPI` promotion; CUDA covers none of those, and `i128`/`u128` cannot even be cloned, `to_contig`'d, formatted or `arange`d. `where`, `clip`, `pow`, `maximum`/`minimum`/`floor_divide` and the float promoting binaries are same-dtype-only on CUDA (CPU promotes through `DTypePromoteAPI`); `min`/`max` are f32/f64-only; `_dtype` accumulators are f32/f64-only; scans are `CudaReal` (ints+f32/f64) and lack the `_dtype` traits; `vecdot` is same-dtype-only and contains **three real defects** (no conjugation for complex, empty contraction returns uninitialized memory, complex kernel fails NVRTC), plus layout refusals for broadcast/non-unit-stride pairs; `index_put` refuses duplicate indices by name; `tensordot`/`einsum` are `CutensorDType`-only with no integer or no-cuTENSOR fallback and refuse negative strides. Across the 29 verification rows that cover the 32 excluded shared files (30 `core_func` + `issue_7/77`; 256 tests), **12 reasons are accurate**, **6 are partial** (one blocker named, another missed), **6 are stale/misleading**, **1 is partly stale** (`test_indexing`), and **4 are omitted entirely**; the "249 tests" count is verified exact.

---

## 1. The capacity ladder (the root cause of most gaps)

`crates-device/rstsr-cuda/src/dtype.rs`:

| Trait | Line | Implemented for |
|---|---|---|
| `CudaDType` | 27–55, 168–175 | `bool`, `i8/i16/i32/i64/isize`, `u8/u16/u32/u64/usize`, `f32/f64`, `f16/bf16`, `Complex<f32/f64>`. **No `i128`/`u128`** (intentional: no portable CUDA C type, lines 16–17). |
| `CudaArith` | 60–67 | ints (no `bool`), `f32/f64`, `c32/c64`. **No half.** |
| `CudaFloat` | 71–73 | `f32/f64` only. |
| `CudaTranscend` | 79–83 | `f32/f64/c32/c64`. |
| `CudaCmp` | 87–94 | `bool`, ints, `f32/f64`, `f16/bf16` (no complex, no i128/u128). |
| `CudaQuery` | 98–103 | `f32/f64/f16/bf16/c32/c64` (matches CPU `ComplexFloat`). |
| `CudaEqCmp` | 108–117 | `CudaCmp` + complex. |
| `CudaInt` | 122–128 | ints (no `bool`). |
| `CudaBitwise` | 132–138 | `bool` + ints. |
| `CudaReal` | 143–150 | ints + `f32/f64` (no `bool`, half, complex, i128/u128). |
| `CudaComplexFrom` | 154–163 | ints + `f32/f64` + complex (no `bool`, half, i128/u128). |
| `CudaBlasFloat` | 222–239 | `f32/f64/c32/c64` (linalg entries). |
| `CutensorDType` | `cutensor_wrap/dtype.rs:42–74` | `f32/f64/f16/bf16/c32/c64`. |
| `NaiveScalar` | `matmul/drivers/naive.rs:32–43` | `CudaDType + num::Zero`. |
| `ReduceAcc` | `kernels/reduce_unary.rs:159–180` | `f32/f64/c32/c64` only. |

OpenBLAS/CPU-side counterparts are Rust-operator based, so they inherit the full std/`num`/`half` set:

- Binary arithmetic: `TA: Op<TB, Output = TC>` (`feature_rayon/auto_impl/op_ternary_arithmetic.rs:4–20`) → `i128/u128`, `half`, complex all present where Rust implements the op; CPU also lacks `bool` `Add`.
- Promoting binaries: `TA: DTypePromoteAPI<TB>` (`op_ternary_common.rs:12–24, 69–100, 150–157`). The lattice (`rstsr-dtype-traits/src/promotion.rs:160–240`) is `bool`, `i8..i64`, `u8..u64`, `isize/usize`, `f32/f64`, `half`, `c32/c64`; **no `i128/u128`**, `half` promotes only with `bool` and itself. Same-type calls use the reflexive blanket (`promotion.rs:41–62`), so `i128`, `u128`, and `half` *same-type* forms do work on CPU for many ops, while *mixed* forms exclude `i128/u128` and most half pairs.
- Reductions: `OpSum` `Zero+Add`, `OpProd` `One+Mul`, `OpMin/Max` `ExtReal`, `OpMean/Var/Std/L2Norm` `ComplexFloat+FromPrimitive`, `OpCumSum/CumProd` `Zero+Add`/`One+Mul`, `OpCountNonZero` `PartialEq+Zero`, `OpArg*` `PartialOrd` (`feature_rayon/auto_impl/reduction.rs:7–172, 339–345, 556–559, 935–968`). `ExtReal`/`ExtNum` include `i128/u128`, `half`, and complex (`rstsr-dtype-traits/src/ext_real.rs:53–161`, `ext_num.rs:113–479`).
- `_dtype` reductions on CPU: `T: DTypeCastAPI<TOut>`, `TOut` only needs `Zero+Add` / `One+Mul` / `Float+FromPrimitive` (`reduction.rs:592–710`), so integer (`u64`/`i64`), complex (`sum/prod`), and f32/f64 accumulators all work; `half` accumulators are reachable only from `bool` because the cast lattice has no `half↔float` cast.
- Elementwise unaries: CPU `OpRound/ExtNeg/Abs/Real/Imag/Sign` are `ExtNum`, `OpSquare` is `Mul`, `OpCeil/Floor/Trunc/SignBit` are `ExtReal`, transcendentals are `DTypeIntoFloatAPI` (ints widen to `f64`; `half` passes through for the `ComplexFloat`-bound subset) (`op_binary_common.rs:8–48, 60–110, 135–350`).

**Practical status of the two special dtypes on CUDA:**

| dtype | Works on CUDA | Does not work on CUDA |
|---|---|---|
| `i128`/`u128` | `asarray` (owned `Vec`/scalar), `from_vec`, `from_scalar`, `full`/`zeros`/`ones` (host fill or memset), `uninit`, `to_scalar`, `get_index`, `to_device` CPU↔CUDA (`T: Copy`), raw `DeviceToCpuAPI::to_cpu_vec`, view-only manipulation (`reshape`, `transpose`, `flip`, slicing, broadcast) | `CudaDType`-gated ops (all arithmetic/comparison/logic/unary/reductions/linalg), `astype`, `to_vec` (requires `OpAssignAPI<T, Ix1>` at `ownership_conversion.rs:620`), `clone` of owned tensor (`ownership_conversion.rs:357–361`), `to_owned`, `to_contig`, `tile`/`repeat`/`roll`/`concat`/`stack`, `eye`, `arange`, `tril`/`triu`, `Display`/`Debug` formatting (`cpu.rs:84–110` has no i128/u128 impl). |
| `half` (`f16/bf16`) | storage/creation (`asarray`, `full` fill kernel, `zeros`, `ones`), transfers, formatting (`cpu.rs:116–129`), comparisons/equality/ordering, NaN queries, `where` (same dtype), `allclose`, `astype` only `bool↔half` (lattice), `arange`/`linspace` **compile by bound but NVRTC outcome unverified**, matmul (cuBLAS drivers / naive), tensordot/einsum (`CutensorDType`, computes in f32), `vecdot` **kernel likely compiles (CUDA provides `__shfl_down_sync(__half)`), untested; same accumulation width as CPU** | all `CudaArith`/`CudaReal`/`CudaFloat`/`CudaComplexFrom`/`ReduceAcc` operations: add/sub/mul/div/rem, bitwise (not meaningful), `pow`, `maximum`/`minimum`/`floor_divide`, `ext_add`/…, `clip`, `neg` (trait absent anyway), transcendentals, `round`/`ceil`/`floor`/`trunc`/`abs`/`sign`/`signbit`/`square`/`ext_neg`/`conj`, all reductions (`sum`/`prod`/`mean`/`min`/`max`/`var`/`std`/`l2_norm`/`count_nonzero`/args) and scans; `i128/u128` and mixed promotion never involve half. |

**Layout/phase-space gates that look like dtype gaps but are form gaps** (they apply equally to f32/f64):

- **Reduction/vecdot plan**: a contracted block must be a constant-stride run (`block_run`, `kernels/reduce_plan.rs:396–418`) and either the contracted part or the output part must be unit-stride (`reduce_plan.rs:596–605`); otherwise `UnImplemented`. So `sum` over gapped rows, `sum_axes` over a permuted/gapped multi-axis block, broadcast operands to `vecdot`, and non-contiguous `vecdot` pairs (both parts stride >1) are refused. Diagonal views with stride = `s1+s2` and non-trivial surviving axes (stacked `trace`) hit the same rule.
- **Arg reductions**: the contracted part must be contiguous in *logical* C order (`contracted_is_logical`, `kernels/reduce_arg.rs:298, 337–346`). This is why the two `test_nan_skipped` cells are skipped (transposed full contraction); README's runtime-skip note is correct, if terse.
- **cuTENSOR**: negative strides and zero extents are refused at descriptor validation (`cutensor_wrap/descriptor.rs:26–54`) even though `Layout` supports negative strides (`layout/indexer.rs:168–205`; `layoutbase.rs:309` uses `unsigned_abs`). `flip`/negative-step slices produce them.

---

## 2. Per-family coverage matrix (implemented traits only)

Legend: "reference" = OpenBLAS/rayon auto-impl (and CPU serial when different). Dtypes in `Cuda...` sets refer to §1.

### 2.1 Creation, transfer, assignment, formatting

| API/form | CUDA effective coverage | Reference | Gap |
|---|---|---|---|
| `DeviceCreationAnyAPI` (`asarray`, `from_vec`, scalar, `full`, `empty`, `uninit`) | Any `Copy+Send+Sync+'static` POD: bool, ints, i128/u128, floats, half, complex (`creation.rs:8–87`). `full` uses fill kernel for `is_fill_supported` (all `CudaDType` incl. half/complex; `kernels_ops.rs:960–979`), host `fill_naive` otherwise (i128/u128). | same POD set | none |
| `DeviceCreationNumAPI` (`zeros`, `ones`) | Any `T: Num + Copy` incl. i128/u128, half, complex (`creation.rs:82–102`); `zeros` memset; `ones` via `full` | same | none |
| `DeviceCreationArangeAPI` (`arange`) | `CudaDType + PartialOrd + Add + Sub + Div + ToPrimitive + Zero` (`creation.rs:90–113`): ints i8..u64/isize/usize, f32/f64, half. No bool/complex, **no i128/u128**. Host-computed `i128` ceil length. | `PartialOrd + Clone + Add + Zero + One` (`tensor/creation.rs:178–233`): adds i128/u128; also no bool/complex; half | i128/u128 |
| `DeviceCreationComplexFloatAPI` (`linspace`) | `CudaDType + ComplexFloat` (`creation.rs:188–200`): f32/f64/c32/c64 + half; kernel template `kernels_ops.rs:504–553` handles complex specially; half hits the generic `start + step * i` path | `ComplexFloat` (+`FromPrimitive` in CPU body): f32/f64/c32/c64/half | parity at bound; half CUDA kernel *(inferred risk, untested)* |
| `eye` | needs `OpAssignAPI<T, Ix1>` (tensor tier `eye_f` at `tensor/creation.rs:901`): effectively `CudaDType` → no i128/u128; bool works | `TA: DTypeCastAPI<TC>` → i128/u128 work, bool too | i128/u128 |
| `tril`/`triu` (`DeviceCreationTriAPI`) | `T: CudaDType` (`kernels/tri.rs:178`): bool+ints+floats+half+complex; no i128/u128 | `T: Num + Clone`: ints incl. i128/u128, floats, half, complex; **no bool** | i128/u128 (CUDA extra: bool) |
| `to_vec`, `into_owned`, owned `clone`, `to_contig` | require `OpAssignAPI<T, Ix1/D>` and/or `DeviceCreationAnyAPI` (`ownership_conversion.rs:357–361, 620, 697–712`): `OpAssignAPI` requires **both** dtypes `CudaDType` (`assignment.rs:81–87, 114–120`) | assign bound has no device dtype restriction (`TA: DTypeCastAPI<TC>`) | i128/u128 cannot be copied/converted at all; `TensorArc` clone still works (only `DeviceAPI`), so `asarray((vec, &cuda)).to_device(&cpu)` is the escape hatch |
| `OpAssignAPI<TC,D,TA>`, `OpAssignArbitaryAPI`, `astype` | `TC: CudaDType`, `TA: CudaDType + DTypeCastAPI<TC>` (`assignment.rs:81–120`) | `TA: DTypeCastAPI<TC>` (+ tensor-tier `OpAssignAPI` bound) | i128/u128 source or target; half↔float casts absent on both (lattice); `astype` between any two `CudaDType` where lattice exists works |
| CPU↔CUDA transfer (`DeviceChangeAPI`, `to_device`, `into_device`) | `T: Copy+Send+Sync` (`conversion.rs:25–36`), any POD incl. i128/u128/half/complex; CUDA↔CUDA at data level (`conversion.rs:188`) | same | none |
| `DeviceToCpuAPI` | `T: Copy` (`cpu.rs:19–24`), any POD | same | none |
| `to_scalar`/`get_index` | `B: DeviceAPI<T>` only (`ownership_conversion.rs:725–786`); CUDA `get_index` byte-staging (`device.rs:697–740`) | same | none (works for i128; typed `to_vec` does not) |
| `DeviceFormatAPI` (`Display`/`Debug`) | explicit impls `cpu.rs:84–129`: bool, i8..isize, u8..usize, f32/f64/f16/bf16, c32/c64; **no i128/u128** | blanket `Raw=Vec<T>` impl (`format/mod.rs:86–90`), so any `T: Display/Debug` incl. i128/u128 | i128/u128 |

### 2.2 Binary arithmetic, bitwise, shifts, compound/consume forms

| Form | CUDA | Reference | Gap |
|---|---|---|---|
| `OpAdd/Sub/Mul/DivAPI<TA,TB,TC>` | generic 3-type, all three `CudaArith` (`operators.rs:11–64`) | `TA: Op<TB,Output=TC>` (`op_ternary_arithmetic.rs:4–20`) | i128/u128, half; same-type and mixed otherwise; integer `/0` → 0 (documented) |
| `OpRemAPI` | generic 3-type `CudaArith`; helper `rstsr_fremf/frem` matches CPU `ExtReal::ext_rem`, integer `y==0 ? 0 : x%y` (`kernels/exprs.rs:71–89`; `kernel.rs:121–157`) | `%` / `ExtReal::ext_rem` | i128/u128, half; `rem` on mixed complex→real "emits an expression NVRTC rejects" (`exprs.rs:75–79`, inferred design choice) |
| `OpBitAnd/Or/XorAPI` | generic 3-type `CudaBitwise` (`kernels/ops_binary_extra.rs:118–120`) | `BitAnd/Or/Xor` (bool + ints incl. i128/u128) | i128/u128 |
| `OpShl/ShrAPI` | generic 3-type `CudaInt`; masks shift count to width (`ops_binary_extra.rs:180–181`, `115–118`) | `Shl`/`Shr`; debug overflow panics, i128/u128 | i128/u128; shift-overflow convention differs (documented in 04 §5) |
| `OpAssign*API` (`Add/Sub/Mul/Div/Rem/BitOr/BitAnd/BitXor/Shl/Shr`) | all present; arith `CudaArith`, bit `CudaBitwise`, shift `CudaInt` (`ops_binary_extra.rs:182–330`) | Rust `*Assign` | i128/u128, half (arith) |
| L-consume (`OpLConsumeAdd/Sub/Mul/Div/Bit*/Shl/Shr`) | all present, same bounds (`ops_binary_extra.rs:319–327`) | same | i128/u128, half |
| R-consume (`OpRConsumeAdd/Sub/Mul/Div/Bit*`) | present (`ops_binary_extra.rs:362–398`) | same | **`OpRConsumeRemAPI`, `OpRConsumeShl/ShrAPI` absent**; i128/u128, half |
| `OpExtAdd/Sub/Mul/DivAPI` | promoting via in-kernel casts: `TA, TB, TA::Res: CudaComplexFrom`, `TA: DTypePromoteAPI<TB>` (`ops_binary_extra.rs:405–473`) → lattice minus bool/half; same-type i8..f64/c32/c64 works | `TA: DTypePromoteAPI<TB, Res: Add/Sub/Mul/Div>` (`op_ternary_common.rs:86–89`) → lattice incl. half same-type/mixed-with-bool; i128/u128 same-type only | half (same-type works on CPU; CUDA rejects); bool (rejected by `CudaComplexFrom`; CPU bool arithmetic absent anyway) |
| `OpExtBitAnd/Or/Xor`, `OpExtShl/Shr` | **absent** (`04-feature-gaps.md` §2.1; `op_ternary_common.rs:90–92, 245–246` define the CPU rules: `ext_shl` 0 if count ≥ bits, `ext_shr` saturates at bits−1) | present CPU/OpenBLAS | whole traits; any implementation must reuse the CPU rules, not shift masking |
| `OpNegAPI` | **absent** — only `OpExtNegAPI` exists (`operators.rs:702–727`) | `Neg` closure (`op_binary_arithmetic.rs:123–130`): signed ints, floats, half, complex; i128 works; unsigned/bool excluded | whole trait; `rt::neg` fails for **every** dtype, and no shared test exercises `rt::neg` (grep empty), so the shared suite cannot see it |
| `OpExtNegAPI` | `CudaArith` (`operators.rs:702–727`), C `-b` wraps unsigned/two's-complement | `ExtNum` (ints incl. i128/u128, floats, half, complex) | i128/u128, half |
| `OpSquareAPI` | `CudaArith` (`operators.rs:677–700`) | `Mul` | i128/u128, half |
| `OpNotAPI` | `CudaBitwise` (`operators.rs:729–757`) | `Not`: bool + ints incl. i128/u128 | i128/u128 |

### 2.3 Comparisons

| Form | CUDA | Reference | Gap |
|---|---|---|---|
| `OpEqual/NotEqualAPI<TA,TB>` | generic mixed pair, both `CudaEqCmp` (`operators.rs:68–117`): bool, ints, f32/f64, half, complex | promoting `TA: DTypePromoteAPI<TB, Res: PartialEq>` (`op_ternary_common.rs:80–81`): same plus i128/u128, and mixed real↔complex via promotion | i128/u128; mixed real/complex equality compiles on CUDA (both `CudaEqCmp`) but C has only `complex==complex` (`kernels/rstsr_complex.cuh:650`), so real-vs-complex equality fails at NVRTC *(inferred)*; mixed complex widths likewise |
| `OpGreater/GreaterEqual/Less/LessEqualAPI` | mixed pair `CudaCmp` (`operators.rs:119–170`): bool, ints, f32/f64, half | `PartialOrd` via promotion: bool, ints incl. i128/u128, floats, half; no complex | i128/u128; complex rejected on both |
| `rt::eq/ne/lt/...` tensor-level with promotion | only mixed pairs whose Rust types are both in the CUDA capability set; no `DTypePromoteAPI` conversion | promotes to common type | part of the promotion gap |

### 2.4 Unary math, rounding, queries

| Op | CUDA bound (line) | Reference bound | Gap |
|---|---|---|---|
| 21 transcendentals (`sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh exp expm1 log log1p log2 log10 sqrt inv reciprocal`) | `CudaTranscend` (`operators.rs:179–228`): f32/f64/c32/c64 | `DTypeIntoFloatAPI<FloatType: ComplexFloat/ExtComplexFloat>` (`op_binary_common.rs:8–48`): ints widen to f64; f32/f64/c32/c64; half for the `ComplexFloat`-bound subset (`sin cos atan exp log log2 log10 inv reciprocal`; the `ExtComplexFloat`-bound ones exclude half) | integers (CPU widens to f64, CUDA compile error — documented); half for that subset; outputs differ in type (CPU int→f64 TOut) |
| `OpRoundAPI` | `CudaComplexFrom` (`operators.rs:485–510`): ints+f32/f64+complex (no half/i128/u128) | `ExtNum`: adds half, i128/u128 | half, i128/u128 |
| `OpCeil/Floor/TruncAPI` | `CudaReal` (`operators.rs:437–480`): ints+f32/f64 | `ExtReal`: adds half, i128/u128 | half, i128/u128 |
| `OpAbsAPI` | `CudaComplexFrom + ExtNum<AbsOut: CudaDType>` (`operators.rs:514–547`): ints+f32/f64+complex; complex→real | `ExtNum`: adds half, i128/u128 | half, i128/u128 |
| `OpReal/ImagAPI` | `ExtNum<AbsOut: CudaDType>` (`operators.rs:549–612`): ints, f32/f64, half, complex→real (`(__half)0` is valid) | `ExtNum`: adds i128/u128 | i128/u128 (half works both) |
| `OpConjAPI` | `CudaComplexFrom` (`operators.rs:615–648`): ints, f32/f64, complex | `ComplexFloat`: f32/f64/c32/c64/half; ints rejected | half on CUDA; CUDA accepts ints where CPU does not (superset) |
| `OpSignAPI` | `CudaComplexFrom` (`operators.rs:650–675`): ints+f32/f64+complex | `ExtNum`: adds half, i128/u128 | half, i128/u128 |
| `OpSignBitAPI` | `CudaReal` (`operators.rs:803–826`): ints+f32/f64 | `ExtReal`: adds half, i128/u128 | half, i128/u128 |
| `OpPositiveAPI` | `CudaDType` (`operators.rs:828–846`): everything except i128/u128 | any `T: Clone+Send+Sync` | i128/u128 |
| NaN queries (`isnan/isinf/isfinite`) | `CudaQuery` (`operators.rs:758–800`): f32/f64/half/c32/c64 | `ComplexFloat`: f32/f64/c32/c64/half | none |
| `OpIsCloseAPI` | absent on both OpenBLAS and CUDA (CPU serial only) | — | trait gap, not CUDA-vs-BLAS (see 04) |

### 2.5 Promoting binaries, `pow`, `where`, `clip`

| Op | CUDA | Reference | Gap |
|---|---|---|---|
| `OpPowAPI` | **same-dtype only** `T: CudaArith` (`operators.rs:332–395`): ints i8..u64/isize/usize, f32/f64, c32/c64; no half/i128/u128; integer exponent host check `check_int_pow_exponent[_tensor]` (`operators.rs:295–330`; one D2H + sync on the integer path); C helper `rstsr_ipow` (`kernel.rs:159–180`) matches CPU `as u32` exponent | promoting `TA: DTypePromoteAPI<TB, Res: ExtNum>` (`op_ternary_common.rs:150–157`): lattice incl. half; same-type i128/u128/pow works via reflexive + `ExtNum`; integer `ext_pow` | mixed promotion (e.g., `i8×i16→i16` in `test_arithmetic`), half; i128/u128; integer pow needs host D2H (perf note, not correctness) |
| `OpMaximum/Minimum/FloorDivideAPI` | **same-dtype** `T: CudaReal` (`operators.rs:332–395`): ints i8..u64/isize/usize, f32/f64; NaN-propagating ext_max/min helpers (`kernels/exprs.rs:125–160`) | promoting `Res: ExtReal`: lattice incl. half; same-type i128/u128 work (reflexive + `ExtReal`); mixed promotion | mixed promotion, half, i128/u128 |
| `OpATan2/CopySign/Hypot/NextAfter/LogAddExpAPI` | **same-dtype** `T: CudaFloat` (`operators.rs:332–395`): f32/f64 only | promoting `Res: DTypeIntoFloatAPI<FloatType: Float/ExtFloat/ComplexFloat>` (`op_ternary_common.rs:9–23`): ints widen to f64, half stays half, mixed promotion, complex `logaddexp` | integers (CPU→f64), half, mixed promotion, complex logaddexp; CUDA supports only f32/f64 |
| `OpWhereAPI` | **same-dtype** `OpWhereAPI<T,T,D>`, `T: CudaDType` (`kernels/ops_ternary.rs:19–76`): bool/int/half/float/complex/x; condition `bool`; scalar arms, broadcast/strided/0-d condition all supported | promoting `TX: DTypePromoteAPI<TY>` (`op_quaternary_common.rs:22–130`): mixed arms incl. bool↔number, scalar arm of different type; i128/u128 same-type works | mixed-dtype arms/scalars; i128/u128; `bool` arm promotion (`test_from_scalar`); half arms already work same-dtype |
| `OpClipAPI` | **same-dtype** `OpClipAPI<T,T,T,D>`, `T: CudaDType + CudaReal` (`kernels/ops_ternary.rs:78–125`): ints i8..u64/isize/usize, f32/f64; tensor/scalar/omitted bounds fused; NaN-propagating | promoting `(TA,TB,TC)` through `DTypePromoteAPI`, `ClipRes: ExtReal` (`op_quaternary_common.rs:133–145`); tensor-tier scalar bounds restricted to `ClipScalar` = bool,i8..i64,u8..u64,f32,f64 (`tensor/operators/op_clip.rs:79–87`) | mixed tensor/scalar bounds, half (CPU `ExtReal`), i128/u128 tensors (CPU same-type works; scalar bounds cannot be i128 on either); complex excluded both |

### 2.6 Reductions, args, scans, `allclose`

| Op | CUDA bound (file:line) | Effective CUDA dtypes | Reference | Gap |
|---|---|---|---|---|
| `OpSumAPI` / `OpProdAPI` | `CudaDType + ReduceAcc + Zero/One` (`reduce_ops.rs:179–234`) | f32/f64/c32/c64 | `Zero+Add` / `One+Mul`: ints incl. i128/u128, half, floats, complex | integers (i8..i64, u8..u64, isize/usize), bool? (CPU bool sum goes through `OpSumBoolAPI`; `Zero+Add` gives bool+bool→bool, but `rt::sum` on bool probably routes to `sum_bool`), half, i128/u128 |
| `OpMeanAPI` | `CudaDType + ReduceAcc + ComplexFloat` (`reduce_ops.rs:236–261`) | f32/f64/c32/c64 | `ComplexFloat + FromPrimitive`: f32/f64/c32/c64/half; ints excluded (no widening in `mean`) | half |
| `OpL2NormAPI` | `T: ComplexFloat`, `T::Real: ReduceAcc+Zero` (`reduce_ops.rs:263–293`) | f32/f64 (complex input → real output) | `ComplexFloat+FromPrimitive` (T and T::Real): adds half | half |
| `OpMinAPI` / `OpMaxAPI` | `CudaDType + ReduceAcc + num::Float` (`reduce_ops.rs:295–354`) | **f32/f64 only** | `ExtReal`: ints incl. i128/u128, f32/f64, half | integers, half, i128/u128 (README parenthetical "only f32/f64 reductions" is itself stale for `ReduceAcc`, but accidentally right for min/max; `lib.rs:76` is wrong) |
| `OpVarAPI` / `OpStdAPI` | `T: ReduceAcc + ComplexFloat`, `T::Real: CudaArith + Float` (`reduce_ops.rs:602–658`) | f32/f64/c32/c64 | `ComplexFloat + FromPrimitive` (T and T::Real): adds half | half |
| `OpSumDtype/ProdDtype/MeanDtypeAPI` | `T: CudaDType`, **`TOut: CudaReal + ReduceAcc (+Float)`** (`reduce_ops.rs:386–454`); complex→real rejected at runtime (`check_dtype_accumulator`, `reduce_ops.rs:374–384`) | accumulator **f32/f64 only**; input any `CudaDType` (incl. half, complex, bool, ints; casts in kernel) | `T: DTypeCastAPI<TOut>`, `TOut: Zero+Add` / `One+Mul` / `Float+FromPrimitive` (`reduction.rs:592–664`): adds integer (`u64`/`i64`) and complex (`sum`/`prod`) accumulators; refuses half→float and complex→real at compile time | integer accumulators, complex accumulators (sum/prod), bool→half accumulator; CUDA accepts half input for `_dtype` where CPU cannot cast half→float (superset, untested) |
| `OpVarDtypeAPI` / `OpStdDtypeAPI` | `TOut: CudaReal + CudaArith + ReduceAcc + Float` (`reduce_ops.rs:667–708`) | accumulator f32/f64 only | `TOut: Float + FromPrimitive` (f32/f64; half reachable only from bool input) | integer/half accumulators; complex accumulators (not meaningful; CPU bound would accept complex? `Float` excludes complex, so no) |
| `OpAll/AnyAPI` | `bool` only (`reduce_ops.rs:456–504`) | bool | `bool` only | none |
| `OpSumBoolAPI` | bool→usize (`reduce_ops.rs:532`) | bool | same | none |
| `OpCountNonZeroAPI` | `CudaDType + CudaReal` (`reduce_ops.rs:505–530`) | ints+f32/f64 (no complex, half, i128/u128) | `PartialEq + Zero`: ints incl. i128/u128, floats, half, complex | complex, half, i128/u128 |
| `OpArgMin/ArgMax/NanArgMin/NanArgMaxAPI` | `CudaDType + CudaCmp` (`arg_ops.rs:133`) | bool, ints, f32/f64, half (no complex, i128/u128) | `PartialOrd`: bool, ints incl. i128/u128, floats, half | i128/u128; complex rejected both; NaN semantics ported (leading-NaN poison, mid-stream skipped) |
| `OpUnraveledArgMin/MaxAPI` | absent (`reduce_ops.rs:48–50`) | — | present | whole traits (04 §2.1) |
| `OpCumSum/CumProdAPI` | `CudaDType + CudaReal + Zero/One` (`scan_ops.rs:79–118`) | ints i8..u64/isize/usize, f32/f64 (no complex, half, i128/u128) | `Zero+Add` / `One+Mul`: complex, half, ints incl. i128/u128 | complex, half, i128/u128 |
| `OpCumSumDtype/CumProdDtypeAPI` | absent (`reduce_ops.rs:43–44`) | — | present | whole traits (04 §2.1) |
| `OpAllCloseAPI` | `allclose_all` implemented (fused isclose kernel, `reduce_ops.rs:765`); `allclose_axes` `unimplemented!()` (`reduce_ops.rs:48–52`) | promoting `TA: DTypePromoteAPI<TB>`, `TA::Res: ExtNum<AbsOut: DTypeCastAPI<TE>>`, `TE: ExtFloat+Add+Mul+PartialOrd+CudaDType` | same; `allclose_axes` `unimplemented!()` on CPU too | none for `allclose_all`; same `allclose_axes` hole on both |

### 2.7 Linalg core (device traits shared with OpenBLAS)

| Entry/trait | CUDA | OpenBLAS/rayon | Gap |
|---|---|---|---|
| `DeviceMatMulAPI<TA,TB,TC>` | `TA,TB,TC: NaiveScalar` (any `CudaDType + Zero`) (`matmul/inner.rs:53–67`); driver chain cuBLASLt → `cublasGemmEx` → classic → tiled → naive for f32/f64/c32/c64/f16/bf16; naive for the rest; mixed triples cast in the naive kernel; **no guard against complex operand → real output** (direct device call compiles in Rust and can emit invalid C at NVRTC, inferred) | `TA: Mul<TB,Output=TC>`, `TB: Mul<TA,Output=TC>`, `TC: Mul+Add+Zero+PartialEq` (`blas-traits/device_impl/matmul.rs:396–409`): same-type i128/u128, half, complex; mixed only where Rust `Mul` exists (i.e. not mixed numeric) | i128/u128; CUDA is *wider* for mixed triples at device level (`matmul_from` works on CUDA, not OpenBLAS, because OpenBLAS lacks `DeviceExtMatMulAPI` and has the `Mul` bound); half works on CUDA naive/cuBLAS |
| `DeviceOuterAPI<TA,TB,TC>` | generic 3-type `CudaArith` (`linalg/outer.rs:12–19`): ints, f32/f64, complex | `TA: Mul<TB,Output=TC>` (`auto_impl/outer.rs:3–8`) | i128/u128, half |
| `DeviceCrossAPI<TA,TB,TC>` | generic 3-type `CudaArith` (`linalg/cross.rs:8–16`) | `TA: Mul<TB,Output=TC>`, `TC: Sub<TC>` (`auto_impl/cross.rs:4–10`) | i128/u128, half |
| `DeviceVecdotAPI` | **same-dtype** `T: CudaDType` (`operators.rs:848–886`) — bound too loose (accepts bool, complex, half); kernel `kernels/reduce.rs:64–130`: `acc = acc + a[...] * b[...]`, **no conjugation**, `(@T@)0`, raw `__shfl_down_sync`; launch returns `Ok` without writing when `n_contract == 0` or `n_out == 0` (`reduce.rs:194–196`); plan classifier refuses broadcast operands and pairs where neither contracted nor output part is unit-stride (`reduce_plan.rs:560–605`) | mixed `TA: Mul<TB,Output=TC> + ExtNum` (`auto_impl/vecdot.rs:4–14`), conjugates first arg (`cpu_rayon/vecdot.rs:107,155,172,186`), supports broadcast/gapped/negative strides via naive fold | same-dtype-only; complex **wrong result** (no conj) and **fails NVRTC** (`(rstsr_c32)0` has no converting ctor; no struct `__shfl_down_sync` overload — inferred from `cuda_fp16.h`/`sm_30_intrinsics.h`); empty contraction returns **uninitialized output**; broadcast and both-parts-strided layouts refused; bool accepted by bound but CPU rejects bool |
| `DeviceTensordotAPI` (and `rt::tensordot`) | cuTENSOR engine only: `T: CutensorDType` (`einsum/tensordot.rs:241–282`); f32/f64/f16/bf16/c32/c64, same-dtype; **no integer/bool**; no fallback engine; library absence declines at runtime; negative strides refused by descriptor (`cutensor_wrap/descriptor.rs:44–51`) | `DeviceRayonAutoImpl`/OpenBLAS same-dtype via `OpMul`+`OpSum` (naive host reduction): ints incl. i128/u128, half, complex; arbitrary strides incl. negative | integer/bool tensordot; negative-stride operands; availability hard-depends on libcutensor; `lib.rs:53` still calls it "view-only tier" while the module comment (`einsum/tensordot.rs:6,241–242`) says that tier was removed |
| `DeviceExtTensordotAPI` | CUDA-only (`einsum/tensordot.rs:284`): mixed via `DTypePromoteAPI` + cast, `TC: CutensorDType` (so i32+i32→i32 still fails) | absent on OpenBLAS/CPU | not a gap (CUDA extra); integer promoted pairs still fail because `TC` must be `CutensorDType` |
| `einsum` (`rt::cuda::einsum*`) | CUDA-specific runtime (`einsum/`), `CutensorDType` only, no integer/bool, no conjugate parameter, same-dtype operands, ext path casts; no BLAS-device trait exists (`rstsr-tblis` plugin is separate) | no shared device trait | not parity in the 81; note as CUDA-only engine restricted to f32/f64/half/complex and libcutensor presence |
| linalg entries (23) | `CudaBlasFloat`/entry `dtype` sets = f32/f64/c32/c64 (LAPACK-style), 206 shared tests; 15 entries absent (04 §2.2) | same dtype restriction (LAPACK); 38 entries | entry absence is 04's scope; **form/option differences inside shared entries** (04 §5): `eigh` CUDA accepts only `driver="evd"/"gvd"` and refuses `"ev"/"gv"`, CPU accepts all four; `svd` CUDA defaults `gesvd` and refuses `gesdd`, CPU defaults `gesdd` — args-level options, user-facing `SVDAPI` takes no driver; `subset_by_index/value` refused identically on both. Also `syrk` fast-path flag is CUDA-only (`flags.matmul_use_syrk`) |
| `DeviceComplexFloatAPI`, `DeviceNumAPI` | absent (04 §2.3) | present (aliases only used by `DeviceBlasAPI` supertrait) | not a user-facing op gap; already catalogued in 04 |

### 2.8 Indexing and advanced forms actually implemented

`adv_index_ops.rs` implements `DeviceIndexSelectAPI` and `DeviceIndexPutAPI<T: CudaDType>` with host `&[usize]` indices; `index_put` **refuses duplicate indices by name** (`adv_index_ops.rs:20–28`) whereas CPU last-write-wins. `DeviceArrayIndex`, `DeviceArrayIndexAssign`, `DeviceMaskIndex`, `take_along_axis`/`put_along_axis` are absent (04 §2.1). `get_index`/`get_index_f` work for any POD (see §2.1). This is the sole dtype-independent implemented advanced-indexing pair; `index_put` accepts any `CudaDType` (no i128/u128), and `index_select` likewise.

### 2.9 What shared tests actually exercise

Enabled shared files are narrow: creation (`test_arange` i8/i32/i64/f32/f64; `test_eye` i32/f32; `test_tril_triu` i32; `test_full/ones/zeros` i32; `test_linspace` f64), `test_astype` (f64/i64/c32/c64 subset of lattice), `test_unary_math` (ints, f64, c64 round; no half, no f32 transcendentals, complex transcendentals only in `entry_develop`), `test_comparison` (i32/f64), `test_matmul` (i32 only!), `test_outer` (i32 arange), reductions (`test_sum`/`test_prod`/`test_max`/`test_min`/`test_cumulative`/`test_reduce_*` are all excluded; enabled ones are f64/i32-free: `all/any` bool, `arg*` f64, `count_nonzero` f64, `mean/var/std` f64). Hence the enabled suite exercises almost none of the CUDA-only capability traits (complex, half, i128, mixed promotion, bitwise, `ext_*`, scan, integer reductions); those live only in `entry_develop` (`test_ops_wave.rs`, `test_reduce_complex.rs`, `test_kernels.rs`, etc.) and are not shared conformance.

---

## 3. Compile-time exclusions: verification against `main @ a73ec1cd`

Counts (verified with `grep -c '#\[test\]'`): shared `core_func` has 74 test files; with `test_issues` (3 files) 77 total. Enabled = 44 `core_func` files + `issue_83` = 45 files / **249 tests** (247 in the 44 files + 1 `issue_83` + 1 inline `core_api_get_index`), exactly matching README line 93. Excluded = 30 `core_func` files (254 tests) + `issue_7`/`issue_77` (2 tests) = 32 files / 256 tests. So the exclusion ratio is roughly half the shared body.

Verdict legend: **accurate** = README reason matches the actual compile blocker(s); **partial** = one blocker named but another missed; **stale** = named reason is not the blocker (or the claimed gap does not exist); **omitted** = actual blocker not stated.

| # | Shared file(s) | Actual compile-time blocker(s) (evidence) | README reason (line) | Verdict |
|---|---|---|---|---|
| 1 | `creation/test_from_scalar` | `test_bool_where_operand` (lines 39–55): mixed-dtype `where` (`i32` x vs `bool` arm); `from_scalar(2_i128)` in `test_basic` itself works | mixed-dtype `where` promotion (123) | accurate |
| 2 | `manipulation/test_diff` | `test_nd` line 84 `.mapv(\|v\| v % 11)` → `Op_MutA_RefB_API` host closure, absent/unimplementable (`lib.rs:78`, 04 §2.4 D3). Integer `diff` (incl. prepend/append via concat i32) works | "integer `diff` assignment path is not implemented" (124) | **stale/misleading** |
| 3 | `linalg/test_cross` | lines 144–145 `rt::asarray((&u[..], &device_c))` → borrowed-slice asarray needs `Raw=Vec<T>` (`tensor/asarray.rs:565`); `cross` itself works for `CudaArith` | borrowed-slice `asarray` (125) | accurate |
| 4 | `linalg/test_tensordot` | inferred-integer tensors (`tensor_from_nested!([1,2])`, `arange((60,..))` — i32) → `DeviceTensordotAPI` requires `CutensorDType` (`einsum/tensordot.rs:243–249`). f64 cases also need loadable libcutensor at runtime (no skip) | integer tensordot (126) | accurate; add runtime-libcutensor caveat |
| 5 | `linalg/test_trace` | all 4 tests are i32; `trace` → `OpSumAPI<T>` (`tensor/linalg/trace.rs:202–215`), `ReduceAcc` excludes i32. **Second blocker:** `test_trace_stack` (3-D) would fail at runtime even for f64: diagonal view `[2,2]` stride `[4,3]`, sum over axis −1 → contracted step 3, output step 4, neither unit → refused (`reduce_plan.rs:596–605`); 2-D trace f64 works (rank-0 output) | "only f32/f64 reductions are implemented" (127) | **stale** (complex sum exists; stacked-trace layout blocker missed) |
| 6 | `linalg/test_vecdot` | see detail below: `test_vecdot_broadcast` lines 52/60 integer `sum_axes`; complex NVRTC failure + missing conjugation; empty contraction uninit; non-contiguous and broadcast layout refusals; only `test_vecdot_basic`, `test_vecdot_broadcast_fails`, `test_vecdot_same_axes_shorthand` are expected to pass as-is | "only f32/f64 reductions are implemented" (127) | **stale/incomplete** |
| 7 | `operators/test_arithmetic` | only `custom_pow::test_int_base` (185–186: `i8 × i16 → i16`) → `OpPowAPI` same-dtype-only (`operators.rs:332–340`). Same-dtype integer/complex/f64 pow works (with host exponent check); `ext_neg` on u8/i8/i32/f64 works (C wrap); int/float `rem` uses `rstsr_frem*` helpers; **no `rt::neg` anywhere in shared tests** | "integer/unsigned power and negation bounds are incomplete" (128) | **misleading** (blocker is mixed-width pow; no negation call in the file) |
| 8 | `operators/test_clip` | same-dtype int/uint clip i8..u64/f32/f64 works; blockers are promotion cases: `test_int_out_of_range` (u8 tensor + i32 scalar bounds → i32), `test_promotion` (f32 + i64 → f64), `test_scalar`/`test_int_bounds` mixed scalar bounds → `OpClipAPI<T,T,T>` same-dtype `CudaReal` (`kernels/ops_ternary.rs:78–83`) | "integer/unsigned elementwise bounds are incomplete" (129) | **stale/misleading** |
| 9 | `operators/test_tri` | `OpPackTriAPI`/`OpUnpackTriAPI` absent (04 §2.1); `tril`/`triu` creation exists (`T: CudaDType`) | packed triangular pack/unpack (130) | accurate |
| 10 | `operators/test_where` | (a) mixed-dtype `where` (`OpWhereAPI<T,T>` vs CPU `TX: DTypePromoteAPI<TY>`); (b) borrowed `asarray((&vec, &device))` / `(&[T], &device)` in `test_large_kernels` lines 337–339, 347, 350, 370–372, 390 (needs `Raw=Vec<T>`, `asarray.rs:565,633`) | "mixed-dtype and borrowed-input `where` forms" (131) | **partial** (mixed-dtype is real; "borrowed-input where" is actually borrowed-`asarray`, not a `where` form; same-dtype where incl. views/strided/half/complex works) |
| 11 | `reduction/test_associated_methods` | `OpReduceCustomAPI` absent (host closure: impossible for **all** dtypes, 04 §2.4 D3) **plus** integer `rt::sum(&a)`; `allclose` and method forms work | "custom integer reduction is not implemented" (132) | **incomplete** |
| 12 | `reduction/test_max`, `test_min` | inferred i32 `c.max_all()/min_all()` → `CudaDType + ReduceAcc + Float` (f32/f64 only, `reduce_ops.rs:295–354`); half also missing | integer reductions not implemented (133) | accurate in substance; parenthetical at 133 is stale (`ReduceAcc` covers complex too — 01 §3.5 item 6); half gap unstated |
| 13 | `reduction/test_prod`, `test_sum` | all i32; `OpSum/ProdAPI` → `ReduceAcc`; complex sum/prod actually supported | integer reductions (133) | accurate; parenthetical stale; complex support unstated |
| 14 | `reduction/test_cumulative` | 10 tests: 9 use i32/f64 tensors and should pass (including strided/transposed, stride-0 broadcast, axis-None, zero-size, methods — `scan_impl` handles arbitrary single-axis steps, `scan_ops.rs:32–77`); blocker is `test_with_dtype` (lines 168–186: `u64`/`i64` accumulators) → absent `OpCumSumDtypeAPI`/`OpCumProdDtypeAPI` (`reduce_ops.rs:43–44`) | lumped under "integer/custom reductions and scan forms not covered" (134) | **stale** (integer scans are implemented; the missing pieces are the `_dtype` scan traits) |
| 15 | `reduction/test_reduce_args` | 8 tests: integer `sum_with_args`/`min`/`max` (i32) absent (`ReduceAcc`/`num::Float`) + `OpUnraveledArgMinAPI`/`MaxAPI` absent (`test_unraveled_argmin_keepdims`); f64 mean, bool all/any, i32 argmin, count_nonzero work | lumped (134) | **omitted/imprecise** |
| 16 | `reduction/test_reduce_custom` | `OpReduceCustomAPI` absent (all dtypes) | lumped (134) | accurate (lumped) |
| 17 | `reduction/test_reduce_dtype` | 5 tests: integer accumulators `u64`/`i64` (`TOut` only f32/f64, `reduce_ops.rs:386–447, 667–708`; complex→real rejected at runtime); integer→f64/f32 and bool→f64 `_dtype` cells work | lumped (134) | **imprecise** (the `_dtype` forms exist for f32/f64 accumulators) |
| 18 | `reduction/test_reduce_stride0` | f64 stride-0 reductions implemented/passing (`block_run` accepts constant step 0, `reduce_plan.rs:396–418`); blockers are integer `sum` (i64) and u64/i64 `_dtype` accumulators | lumped (134) | **imprecise** |
| 19 | `indexing/test_indexing` | only `array_index_f` (lines 157–158) → `DeviceArrayIndexAPI`; `get_index` and implemented `index_select`/`take` (`DeviceIndexSelectAPI`) work; the file contains **no** `mask_select`/`bool_select`/`nonzero` call (only a module-doc mention) | all indexing: "`array_index`, boolean-mask indexing, and `nonzero`" (135) | **partial/stale**: names boolean-mask indexing, which this file does not use; omits that `array_index_assign` is a separate file |
| 20 | `indexing/test_array_index` | `DeviceArrayIndexAPI` + `OpNonzeroAPI` | same row (135) | accurate |
| 21 | `indexing/test_array_index_assign` | `DeviceArrayIndexAssignAPI` (incl. boolean-mask row assignment in `test_mask_and_basic`) | **omitted** from (135) | **omitted** |
| 22 | `indexing/test_take_along_axis` | `DeviceTakeAlongAxisAPI` + `OpArgSortAPI`/`OpSortAPI` + `mapv` (`Op_MutA_RefB_API`) lines 24, 26, 127, 128 | **omitted** (135) | **omitted** |
| 23 | `indexing/test_put_along_axis` | `DevicePutAlongAxisAPI`; `test_mask_assign` needs `DeviceArrayIndexAssignAPI` + `OpNonzeroAPI<bool>` (`adv_indexing.rs:1412–1435`); `test_index_put` expects duplicate-index last-write-wins at `[2,2]` → `[0,1,2,3,3,4]`, while CUDA `index_put` refuses duplicates by name (`adv_index_ops.rs:20–28`) | **omitted** (135) | **omitted** + undocumented divergence |
| 24 | `searching/test_nonzero` | `OpNonzeroAPI` | nonzero (136) | accurate |
| 25 | `searching/test_searchsorted` | `OpSearchSortedAPI`; `test_searchsorted_with_sorter` also needs sort/argsort | nonzero + searchsorted (136) | partial (sort/argsort dependency unstated) |
| 26 | `set/test_set` | `OpUniqueAPI` + `OpIsinAPI` | unique_*, isin (137) | accurate |
| 27 | `sorting/test_sort` | `OpSortAPI` | sort/argsort kernels (138) | accurate |
| 28 | `sorting/test_argsort` | `OpArgSortAPI` + `mapv` (`Op_MutA_RefB_API`) line 153 | sort/argsort kernels (138) | partial (mapv omitted) |
| 29 | `test_issues/issue_7`, `issue_77` | not backend-parameterized (`issue_77` hardcodes `DeviceCpuSerial`; `issue_7` uses device-less `asarray`/`uninit`) | not backend-parameterized (139) | accurate |

**Detail for `test_vecdot` (7 tests)** — actual per-test status if the file were enabled:

- `test_vecdot_basic` (i32 arange, basic + transposed): compiles (`DeviceVecdotAPI<i32,i32,i32>`); likely passes. No integer reduction involved.
- `test_vecdot_broadcast`: compile error at `rt::sum_axes(&a * &b, -1)` (lines 52, 60, i32); even after integer sum lands, runtime refusal: broadcast output parts have stride 0 / gapped `output_step` (`reduce_plan.rs:560–575`).
- `test_vecdot_broadcast_fails`: expected-error cells; likely passes.
- `test_vecdot_complex`: NVRTC failure *(inferred)*: `(@T@)0` on `rstsr_complex<T>` has no matching constructor and no struct `__shfl_down_sync`; if it compiled it would return `10+4i` instead of `10−4i` because the kernel never conjugates `a` (CPU `x.ext_conj()*y`). Expected `10−4i` at line 118.
- `test_vecdot_empty`: i32 zero-length contraction; output tensor allocated uninitialized (`tensor/linalg/vecdot.rs:293–299`), device returns `Ok` without writing (`reduce.rs:194–196`), so `to_scalar()` reads uninitialized memory instead of `0`; the tensor-level SAFETY comment is violated on CUDA.
- `test_vecdot_same_axes_shorthand`: i32 2-D full contraction; likely passes.
- `test_vecdot_non_contiguous`: every-other-column views → contracted step 2, output step 4; neither unit → `UnImplemented` (`reduce_plan.rs:596–605`).

**Runtime skips.** The two `test_nan_skipped` cells are real layout refusals and the README outcome is correct; the mechanism is `contracted_is_logical` (`kernels/reduce_arg.rs:298, 337–346`), not a generic "non-C-contiguous" check. Any arg reduction over a transposed/logical-order-breaking contracted block is refused, so the skip list can grow as arg tests are added.

---

## 4. Stale or incomplete current-doc claims

Already catalogued in `01-existing-trackers.md` §3.5 (do not re-litigate): `lib.rs:53` "tensordot (view-only tier)"; `lib.rs:76` "min/max ... stay real or integer"; `tests/README.md:133` "`ReduceAcc` covers f32/f64"; `conversion.rs:187` peer-copy comment; CI test-count comment; `01` §3.5 also flagged the `index_put` duplicate-refusal omission and integer-overflow divergence where applicable. New or sharpened here:

1. **`tests/README.md` exclusion reasons** — rows 2, 5, 6, 7, 8, 10, 11, 14, 15, 17, 18, 19, 21–23, 25, 28 in §3 above are stale/partial/omitted. Most consequentially: `test_diff` (blame `mapv`, not integer diff), `test_clip` (same-dtype integer clip works; gap is promotion), `test_arithmetic` (mixed-width `pow`, not integer power/negation; `rt::neg` isn't tested at all), `test_cumulative` (integer scans work; `_dtype` scan traits are missing), `test_trace` (stacked diagonal layout is a second blocker even for f64/complex), `test_where` (borrowed issue is `asarray`, not `where`), `test_vecdot` (three kernel bugs + layout refusals beyond integer sum).
2. **`einsum/doc.md:385–386`** — "A reversed view (a negative stride) cannot exist on this crate (`Layout::new` refuses negative strides)" is **false**: `Layout` accepts negative strides (`rstsr-common/src/layout/layoutbase.rs:309` checks use `unsigned_abs`; `slice!` multiplies stride by a negative step, `rstsr-common/src/layout/indexer.rs:168–205`; `flip` is a negative-stride view). Only `cutensor_wrap/descriptor.rs:44–51` refuses them, at runtime.
3. **`src/lib.rs:25–43` divergences list is incomplete** for the gaps in §2:
   - `OpNegAPI` is not "narrower", it is **absent**; only `OpExtNegAPI` exists.
   - `index_put` duplicate-index refusal is a behaviour divergence from CPU (last-write-wins) and is not listed.
   - Elementwise integer overflow (C wrap) vs CPU debug panic is not listed (only matmul, line 38); integer pow wraps via `rstsr_ipow` `unsigned long long` accumulation and is also unlisted.
   - `_dtype` accumulators being restricted to f32/f64 (with complex→real rejected at runtime) is not listed; neither are integer/complex accumulators and the scan `_dtype` absence.
   - `min`/`max` being f32/f64-only, `count_nonzero` excluding complex/half, scans excluding complex/half, arg reductions excluding complex, and `vecdot`'s dtype/layout/conjugation/empty behaviour are not listed.
   - `tensordot`/`einsum` being `CutensorDType`-only (no integers), requiring libcutensor, and refusing negative strides is not stated in the divergence list (the linalg table mentions the engine and runtime library, not the dtype/stride refusals).
   - `i128`/`u128` being excluded from every `CudaDType`-gated operation is visible from `dtype.rs:16–17` but not from `lib.rs`; users are told they "keep host round-trip paths", which understates that `clone`, `to_vec`, `to_contig`, `astype` and formatting also fail.
   - `OpPowAPI` integer exponent requiring a host D2H sync is not mentioned.
4. **`src/lib.rs:40`** "`fill`/`ones`/`zeros` take the kernel path for every supported dtype (complex included)" is true for `CudaDType` (half and complex are in `is_fill_supported`, `kernels_ops.rs:960–979`) but not for creation-supported `i128/u128`, which take the host fallback. The internal comment `creation.rs:23` ("half, complex, i128/u128 keep the host geometric-doubling path") is stale for half/complex.
5. **`src/lib.rs:52`** reduction table row omits that `min`/`max` are f32/f64-only and that `(dtype variants)` means f32/f64 accumulators only; `cumsum/cumprod (real dtypes)` means f32/f64 (not integer, not half, not complex).
6. **`src/lib.rs:51`** elementwise row ("arithmetic, comparison, transcendentals, unary float families, where, clip (same dtype)") omits: integer transcendentals unsupported; i128/u128 excluded; `neg` absent; `where`/`clip` promotion gap (mentioned only in the divergence list).

**Not changed / verified accurate in README:** enabled-subset list matches `entry_row_cuda.rs`; "249 tests" matches `#[test]` counts; skip list matches `TESTCFG` runtime skips; the two `test_nan_skipped` cells are genuine layout refusals; the linalg "twenty-three entries / 206 tests" counts were not recounted here (04 §1 verified 23 tokens / 206 tests for the linalg body).

---

## 5. Prioritised missing forms and dtypes

Cross-reference: trait-absence items (`OpNegAPI`, `OpExtBit*`, `OpExtShl/Shr`, `OpLConsumeRem`, `OpRConsumeRem/Shl/Shr`, `OpPackTri/UnpackTri`, `DeviceArrayIndex*`, `DeviceMaskIndex`, `DeviceTake/PutAlongAxis`, `OpNonzero`, `OpSearchSorted`, sort/unique/isin, `OpCum*Dtype`, `OpUnraveledArg*`, 15 linalg entries) are 04's P0/P1 list; they are **not** repeated in detail here.

### P0 — correctness/UB bugs in traits that are already claimed implemented

| # | Issue | Evidence | Fix shape | Unblocks |
|---|---|---|---|---|
| C1 | **`vecdot` empty contraction reads uninitialized output** (UB); `vecdot_from` leaves the destination untouched instead of 0 | `operators.rs:848–886` + `kernels/reduce.rs:194–196`; `tensor/linalg/vecdot.rs:293–299` | zero-fill output when `n_contract == 0` (and when `n_out == 0` no write is needed); drop the "device wrote everything" SAFETY assumption | `test_vecdot_empty` |
| C2 | **`vecdot` complex is wrong and does not compile** (no conjugation; `(@T@)0` on a struct; struct shuffle) | kernel `reduce.rs:81,86,101,118`; CPU conj `cpu_rayon/vecdot.rs:107,155,172,186`; header `rstsr_complex.cuh:640–685`, `cuda_fp16.h:4664–4690`, `sm_30_intrinsics.h:158–213` | either conjugate in a complex-specialized kernel with a 64-bit shuffle (two 32-bit words) / scalar fallback, or restrict `DeviceVecdotAPI` to `CudaArith` real types and reject complex explicitly | `test_vecdot_complex` |
| C3 | **`index_put` duplicate-index refusal** contradicts CPU/NumPy last-write-wins; refusal is a runtime error by name | `adv_index_ops.rs:20–28` | allow duplicates (last write wins) by serializing conflicting writes or documenting as a hard divergence; also fix `test_indexing` expectations if kept | `test_indexing`, `test_put_along_axis` (partly) |
| C4 | **Layout refusals for otherwise implemented ops**: broadcast `vecdot`, non-unit-stride `vecdot` pairs, gapped reduction blocks, stacked `trace` diagonal, negative-stride `tensordot`/`einsum` | `reduce_plan.rs:396–418, 560–605`; `cutensor_wrap/descriptor.rs:44–51`; `layout/indexer.rs:168–205` | either fall back to a packing/copy path (CPU accepts these) or raise the documented refusal list; for cuTENSOR, copy flipped operands (`flip` docs already say materialize) | `test_vecdot_broadcast`, `test_vecdot_non_contiguous`, `test_trace` (stack), negative-stride tensordot/einsum |
| C5 | **`DeviceMatMulAPI` bound too loose for complex→real** (direct device call can generate invalid C, inferred); `OpRem` mixed complex→real deliberately emits NVRTC-invalid C (`exprs.rs:75–79`) | `matmul/inner.rs:53–67`; `exprs.rs:75–79` | add a runtime/bound guard (`TC` must be complex when any operand is complex; cast/real rules) and replace deliberate invalid-C emission with a real error | defensive; not covered by shared tests |

### P1 — high-value dtype/form gaps inside implemented traits

| # | Gap | Current CUDA | Target | Unblocks / user value |
|---|---|---|---|---|
| 1 | **Integer reductions** `sum`/`prod`/`min`/`max` (i8..u64/isize/usize) and complex/half `count_nonzero` | `ReduceAcc` f32/f64/c32/c64; `min/max` `num::Float`; `count_nonzero` `CudaReal` | integer accumulators + integer min/max (CPU `ExtReal`), NaN-free paths | `test_sum`, `test_prod`, `test_min`, `test_max`, `test_reduce_args`, `test_trace` (2-D), `test_vecdot_broadcast` (compile), many `test_reduce_stride0` cells |
| 2 | **`_dtype` accumulators** for reductions (`u64`/`i64`, complex for sum/prod) and scans | `OpSum/Prod/Mean/Var/StdDtypeAPI` accumulators f32/f64 only; `OpCumSum/CumProdDtypeAPI` absent | widen accumulator `TOut` to integer/complex as CPU allows; add scan dtype traits (bounded by CPU rules) | `test_reduce_dtype`, `test_reduce_stride0`, `test_cumulative`, `test_reduce_args` |
| 3 | **Promotion for `where`, `clip`, `pow`, `maximum`/`minimum`/`floor_divide`, `atan2`/`copysign`/`hypot`/`nextafter`/`logaddexp`** | same-dtype only; integer transcendentals rejected (documented); half excluded | mirror CPU through `DTypePromoteAPI`/`DTypeIntoFloatAPI` (in-kernel casts already exist for `OpExt*` at `ops_binary_extra.rs:405–432`, so there is a template) | `test_where`, `test_clip`, `test_arithmetic` (mixed pow), `test_from_scalar`, `test_reduce_args` (predicates), user promotion parity |
| 4 | **Half/bf16 arithmetic + float/unary/reduction coverage** | `CudaArith`/`CudaReal`/`CudaFloat` exclude half; half works only for storage/create/compare/query/where/matmul/tensordot; scans/min/max/transcendentals absent | either promote half to f32 in kernels (like `reduce_unary` does internally? note `ReduceAcc` also excludes half) or exclude half explicitly from documented "supported" set | `half` users; `test_astype` not affected; all half reduction/arithmetic paths |
| 5 | **Missing binary traits**: `OpNegAPI`, `OpRConsumeRem/Shl/Shr`, `OpExtBitAnd/Or/Xor`, `OpExtShl/Shr` | absent | 04 §6 cheap wins: `OpNegAPI` (`Neg` bound across all dtypes; needed for ordinary `-a`), promoted bitwise/shift (must use CPU `ext_shl`/`ext_shr` rules, not shift masking), R-consume forms | `rt::neg`; all generic user code; no shared test covers `rt::neg`/`ext_bit*` |
| 6 | **i128/u128 policy** | no `CudaDType`; storage+transfer only, and even `clone`/`to_vec`/`to_contig`/`astype`/format/`arange`/`eye`/`tril` fail; CPU covers same-type i128/u128 for nearly everything | decide: (a) keep excluded but make `clone`/`to_vec`/format/`arange`/`eye`/`tril` work via a `POD`-only path and document; or (b) add 128-bit emulation kernels (large effort, low demand). Recommend (a) + doc | clarity; `test_astype`/`test_arange`/`test_eye`/`test_tril_triu` i128 cells (none currently tested) |
| 7 | **Advanced indexing API**: `take_along_axis`/`put_along_axis`, `mask_select`/`mask_fill`, `array_index`/`array_index_assign` | only `index_select`/`index_put` | implement via gather/scatter kernels (scatter must settle duplicate rule first) | 4 indexing files + `searchsorted` sorter path |
| 8 | **`tensordot` integer/bool + no-cuTENSOR fallback** | `CutensorDType` only; library absence declines; negative strides refused | add a naive contraction fallback for non-CutensorDType or unavailable library (CPU already has one), or document unsupported | `test_tensordot` (integer cells); makes tensordot usable without cuTENSOR; negative strides |
| 9 | **Arg reductions**: unraveled arg forms + i128/u128; broaden non-contiguous accepted layouts or document | absent; `CudaCmp`; logical-order gate | implement `OpUnraveledArgMin/MaxAPI`; packing fallback for arg layout refusals | `test_reduce_args`; removes runtime-skip dependence |
| 10 | **Unary dtype gaps** (half/i128 for round/abs/sign/signbit/ceil/floor/trunc/conj; integer transcendentals) | `CudaComplexFrom`/`CudaReal`/`CudaTranscend` | share promotion/casts; integer transcendentals to f64 like CPU | several excluded cells; `test_unary_math` doesn't cover them, so add explicit tests |

### P2 — test-harness and documentation follow-ups (cheap, high leverage)

- Fix all README exclusion reasons in §3 to name the true blocker(s), and split multi-blocker files (`test_vecdot`, `test_trace`, `test_reduce_args`, `test_reduce_dtype`, `test_reduce_stride0`, `test_cumulative`, `test_where`).
- Enable files incrementally as P0/P1 items land; track new blockers that then surface (e.g. enabling `test_trace` after integer sum needs the stacked-layout decision; enabling `test_vecdot` needs C1–C4).
- **Coverage holes invisible to the shared body**: no shared test for `rt::neg`, `ext_add/sub/mul/div` (except `ext_neg`), `ext_bit*`/`ext_shl/shr`, `atan2`/`copysign`/`hypot`/`nextafter`/`logaddexp`, `half`, `i128/u128`, integer scans/`_dtype` scans, or complex `vecdot` conjugation. `test_ops_wave`/`test_reduce_complex`/`test_kernels` cover parts of this on CUDA only; consider a core-level parity test (or enabling the excluded shared files) so regressions are caught by the shared suite.
- Update `lib.rs` divergence list per §4.3, `einsum/doc.md:385–386`, `creation.rs:23` comment; consider promoting the `i128/u128` limitation into the `What is implemented` table.

---

## 6. Open questions

1. **NVRTC outcomes not verified (no GPU run):** half `arange`/`linspace` kernel arithmetic (`start + step * i` with `__half` and an integer index: float/double constructor ambiguity risk in `cuda_fp16.h:4670–4690`); half `vecdot` (shuffle and accumulation in half; CUDA provides the overload, but accumulation differs from cuBLAS-style f32); `OpReal`/`OpImag` on half (`(__half)0` valid); complex `vecdot` failure is argued from header/ctor absence, not observed.
2. **Mixed real/complex equality** on CUDA compiles at the Rust bound (`CudaEqCmp` both sides) but C has only `complex==complex`; should the impl reject it or should the kernel promote/cast? (Likely needs a bound like `TA == TB` or cast logic.)
3. **`DeviceMatMulAPI` generic triple**: is accepting any `NaiveScalar` triple (including complex→real and mixed integer/float) intentional, or should the bound carry `CudaComplexFrom`/cast rules? Direct calls with complex→real would fail at NVRTC, not at the Rust type check.
4. **Integer `mean`**: CPU `OpMeanAPI` requires `ComplexFloat` (no ints), so integer mean is unsupported on both; confirm that is intended (array-API semantics return f64 for integer mean).
5. **cuTENSOR availability**: `entry_develop` tensordot tests fail rather than skip without libcutensor, and shared `test_tensordot` has f64 cells; what is the intended CI/GPU story when the library is absent? Should a naive fallback remove the hard dependency?
6. **`vecdot` bound**: `T: CudaDType` admits bool and complex; what should the intended dtype set be (real `CudaArith` only until complex is fixed)?
7. **Half as a supported CUDA dtype**: is half meant to be storage/comparison/matmul-only, or full elementwise/reduction parity? The `dtype.rs` comments call half exclusions deliberate ("needs explicit promotion wrappers"); documenting this at the user level would avoid expectations set by `CudaDType` including half.
8. **i128/u128**: intended as storage/transfer-only (as `dtype.rs:16–17` says) or should the POD-gated basics (`clone`, `to_vec`, `to_contig`, format, `arange`) be made to work? `creation.rs:23` and `dtype.rs` disagree about what "host round-trip" includes.
9. **Layout acceptance contract**: should non-unit/gapped/broadcast reduction layouts be refused (with a clear error and README doc) or handled by a packing fallback? This affects `vecdot`, `trace` (stacked), reduction of gapped views, and arg reductions; currently the refusal boundary is implicit in `classify_reduce`/`contracted_is_logical`.
10. **Driver options (from 04 §5, restated for completeness):** `eigh` accepts only `evd`/`gvd` on CUDA vs four drivers on CPU; `svd` defaults `gesvd`/refuses `gesdd` on CUDA vs CPU default `gesdd`. These are shared-entry form/option differences, not missing traits; decide whether parity is required at the args level.

---

## 7. Evidence index (read-only; no builds/tests)

Key files/lines cited (all under `rstsr/`):

- CUDA capability traits and bounds: `crates-device/rstsr-cuda/src/dtype.rs:13–180, 222–239`.
- Elementwise ops: `crates-device/rstsr-cuda/src/operators.rs:1–887`; `kernels/ops_binary_extra.rs:118–473`; `kernels/ops_ternary.rs:1–125`; `kernels/exprs.rs:53–160`; `kernels/rstsr_complex.cuh:640–685`; `kernel.rs:57–180`.
- Reductions/args/scans: `reduce_ops.rs:1–55, 179–530, 602–780`; `arg_ops.rs`; `kernels/reduce_arg.rs:289–380`; `scan_ops.rs:32–118`; `kernels/reduce_unary.rs:139–180`; `kernels/reduce_plan.rs:396–418, 452–605`.
- Vecdot: `operators.rs:848–886`; `kernels/reduce.rs:64–230`; `rstsr-core/src/tensor/linalg/vecdot.rs:230–335`; `rstsr-native-impl/src/cpu_rayon/vecdot.rs:1–190`; `rstsr-core/src/feature_rayon/auto_impl/vecdot.rs:1–30`.
- Linalg: `matmul/inner.rs:53–67`; `matmul/drivers/naive.rs:169–200`; `linalg/outer.rs:12–20`; `linalg/cross.rs:8–17`; `einsum/tensordot.rs:1–20, 241–300`; `cutensor_wrap/descriptor.rs:26–60`; `einsum/doc.md:385–386`; `rstsr-blas-traits/device_impl/matmul.rs:396–409`; `rstsr-core/src/feature_rayon/auto_impl/{outer,cross,vecdot}.rs`.
- Creation/transfer/assign/format: `creation.rs:8–240`; `cpu.rs:16–135`; `assignment.rs:81–120`; `conversion.rs:19–55, 180–240`; `kernels_ops.rs:504–591, 960–979`; `rstsr-core/src/tensor/ownership_conversion.rs:357–361, 620, 697–712, 725–786`; `rstsr-core/src/format/mod.rs:86–90`; `rstsr-core/src/tensor/asarray.rs:519–660`; `rstsr-core/src/tensor/creation.rs:161–240`.
- Indexing: `adv_index_ops.rs:20–40`; `tests/core_func/indexing/*`.
- OpenBLAS/CPU reference: `rstsr-core/src/feature_rayon/auto_impl/{op_ternary_arithmetic,op_ternary_common,op_binary_common,op_quaternary_common,reduction}.rs`; `rstsr-dtype-traits/src/{promotion,ext_real,ext_num,ext_complex_float}.rs`; `rstsr-core/src/tensor/operators/op_clip.rs:73–87`; `rstsr-core/src/tensor/linalg/{trace,vecdot,tensordot}.rs`.
- Tests/docs: `crates-device/rstsr-cuda/tests/README.md:1–176`; `tests/entry_row_cuda.rs`; `crates-device/rstsr-cuda/src/lib.rs:25–120`; `rstsr-core/tests/core_func/**` (enabled/blocker lines listed in §3).

Verification counts (shell, read-only):

```bash
# enabled/excluded shared test files and test counts
grep -c '#\[test\]' <file>            # enabled 44 files = 247; issue_83 = 1; inline = 1 -> 249
# excluded first-table 20 files = 118 tests; indexing/searching/set/sorting = 136; issue_7/77 = 2
# binding checks
grep -n "impl<TA, TB, TC, D> OpAddAPI" -A 12 rstsr-core/src/feature_rayon/auto_impl/op_ternary_arithmetic.rs
grep -n "impl<T, D> OpMinAPI" -A 8 crates-device/rstsr-cuda/src/reduce_ops.rs
grep -n "impl<TA, TB, D> OpWhereAPI\|impl<T, D> OpClipAPI" -A 10 crates-device/rstsr-cuda/src/kernels/ops_ternary.rs
grep -n "n_contract == 0" -A 3 crates-device/rstsr-cuda/src/kernels/reduce.rs
grep -rn "rt::neg\|\.neg()" rstsr-core/tests/core_func   # empty
```

**What was not done.** No `cargo build`/`test`, no CUDA/NVRTC compile, no GPU run, no network, no edits to `rstsr/`. NVRTC/conversion failures and half kernel outcomes are inferred from installed CUDA headers and source; the "likely passes" cells for `test_vecdot` follow from the bounds and plan classifier, not from execution. Only this file was written, inside `findings/`.

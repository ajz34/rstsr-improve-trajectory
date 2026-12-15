# Q2 — Features the BLAS device has that CUDA does not

**Scope.** Compare `DeviceCuda` with the **BLAS device** (`DeviceOpenBLAS`, which aliases the shared `DeviceRayonAutoImpl`; **not** `DeviceFaer`), at `rstsr` `main @ a73ec1cd` (2026-12-15). The audit is read-only; no `rstsr` file was changed. Detailed evidence and per-trait tables are in [findings/04-feature-gaps.md](findings/04-feature-gaps.md); dtype/form details are in [findings/05-dtype-form-gaps.md](findings/05-dtype-form-gaps.md) and summarized in §4.

## 0. Answer in one paragraph

The machine-checked trait diff has **81 OpenBLAS-only trait names**: **44 are real user-facing gaps** — **27** core op/device traits, **15** `rt::linalg` entries and **2** combined aliases — while **37 are not gaps** (26 BLAS driver-tier traits whose buffers are host `Vec<T>`, 2 CPU-only threading traits, 9 host-closure/impossible traits). All 15 missing linalg entries are exactly the `LinalgAPI` vocabulary difference (OpenBLAS 38, CUDA 23). **Ten of the 15 linalg entries are reachable without a Schur form**: `eig`/`eigvals` (standard form) via the 64-bit `cusolverDnXgeev` on CUDA ≥ 12.6, `lstsq` by composing the existing SVD/pinv path, and seven matrix functions (`expm` plus six trigonometric/hyperbolic) by porting the non-Schur `matfun` kernels. Four (`logm`, `sqrtm`, `fractional_matrix_power`, `funm`) plus `schur` are blocked on a complex Schur decomposition and `TRSYL`, neither exposed by cuSOLVER. The cheapest wins are `OpNegAPI`, the five `OpExtBit*`/shift traits, the four consuming `%`/`<<`/`>>` traits, and the two combined aliases; each is a compile-time hole in ordinary Rust expressions today. In addition to the trait diff, **E-class gaps** exist inside shared traits: half/bf16 arithmetic, reductions and scans; integer reductions (`sum`/`prod`/`min`/`max`/`trace`) and `count_nonzero`; complex/half scans; promoting forms (`where`, `clip`, mixed-width `pow`, `maximum`/`minimum`/`floor_divide`, float promoting binaries); integer-accumulator `_dtype` reductions; `_dtype` scans; half tolerance in `isclose`; integer `tensordot`; i128/u128 (even clone/`to_vec`/`to_contig`/format); linalg driver options; and integer or non-`CudaBlasFloat` cuTENSOR dtypes. A fresh probe also found **correctness/behaviour defects**: empty `vecdot` returns uninitialised storage instead of the zero identity; complex `vecdot` fails at NVRTC compile time and would need conjugation; `index_put` refuses duplicate indices where CPU uses last-write-wins.

The `ext_` linalg device traits (`DeviceExtMatMulAPI`, `DeviceExtVecdotAPI`, `DeviceExtOuterAPI`, `DeviceExtCrossAPI`, `DeviceExtTensordotAPI`) are **excluded** by instruction: OpenBLAS implements none of them (the mixed-dtype ones work on neither BLAS device; `ext_tensordot` is CUDA-only). The `ext_` arithmetic/bitwise/shift **operator** traits are in scope: OpenBLAS implements `OpExtAdd/Sub/Mul/Div/Neg` (already common) and `OpExtBitAnd/Or/Xor`/`OpExtShl/Shr` (missing on CUDA — real gaps).

---

## 1. Trait diff at a glance

| group | class | count | real gap? |
|---|---|---:|---|
| A — core device/op traits with user-facing tensor functions | real gap | **27** | yes |
| B — `LinalgAPI` entries missing from `rt::linalg` | real gap | **15** | yes |
| C — combined-trait aliases (`DeviceNumAPI`, `DeviceComplexFloatAPI`) | real gap (low impact) | **2** | yes |
| D1 — BLAS driver-tier traits (`*DriverAPI`, `BlasDriverBaseAPI`) | architecture difference | 26 | no |
| D2 — CPU-only threading traits (`BlasThreadAPI`, `DeviceRayonAPI`) | CPU-only | 2 | no |
| D3 — host-closure ops and `Op_Mut*_Ref*` | impossible on GPU | 9 | no |
| **total OpenBLAS-only** | | **81** | **44 real gaps** |

Counts: OpenBLAS 272 unique traits (247 non-std/auto), CUDA 208 (180), both 166, OpenBLAS-only 81, CUDA-only 14. Regenerate with `python3 scripts/trait_inventory.py --repo /scratch/rstsr_pack/rstsr`; source of truth `data/trait-diff.md`.

**Not gaps — do not count these:**
- **26 BLAS driver traits** (`BlasDriverBaseAPI`, `BlasDriverAPI`, `LapackDriverAPI`, and 23 builders: `GEMM`, `GEMV`, `SYHEMM`, `TRSM`, `GEEV`, `GGEV`, `GEES`, `TRSYL`, `GEQRF`, `ORGQR`, `POTRF`, `GESV`, `GETRF`, `GETRI`, `SYTRF`, `SYSV`, `GELSD`, `GESVD`, `GESDD`, `SYEV`, `SYEVD`, `SYGV`, `SYGVD`). These pin the raw buffer to host `Vec<T>`; CUDA has its own driver seam (`Cublas*DriverAPI`/`Cusolver*DriverAPI` and `driver_impl/`). `GEMV` and `SYHEMM` have no CUDA builder; the user call works through GEMM/tiled routes (performance-path difference, not missing API).
- **CPU-only (2):** `BlasThreadAPI` (BLAS thread count), `DeviceRayonAPI` (rayon pool).
- **Host closures/impossible (9):** `OpReduceCustomAPI`, `OpSortCustomAPI`, seven `Op_Mut*_Ref*` traits. A host closure cannot enter a device kernel.
- **`ext_` linalg families** (instruction exclusion; verified): OpenBLAS implements `DeviceExtMatMulAPI`/`DeviceExtVecdotAPI`/`DeviceExtOuterAPI`/`DeviceExtCrossAPI`/`DeviceExtTensordotAPI` = none; four mixed-dtype ones exist on neither BLAS device; `DeviceExtTensordotAPI` is CUDA-only. This is a reverse-direction observation, not a BLAS feature to import.
- **Optional `sci` feature** (`CDistAPI`, `LebedevRuleAPI`): OpenBLAS has `sci`, CUDA does not; not in the default comparison. See §5.

**CUDA-only traits (14, not missing BLAS features):** 12 CUDA driver seams (`CublasTrsmDriverAPI`; `Cusolver{Geqrf,Orgqr,Gesv,Getrf,Getri,Potrf,Sysv,Sytrf,Gesvd,Syevd,Sygvd}DriverAPI`), `CudaSyncAPI` (CUDA stream/poison synchronisation; CPU devices are synchronous), and `DeviceExtTensordotAPI` (mixed-dtype `ext_tensordot`; OpenBLAS lacks it).

---

## 2. The 27 core gaps

All are implemented on OpenBLAS through the symlinked `rstsr-core/src/feature_rayon/auto_impl/` sources. "Surface" is the ordinary user call that fails to compile on `DeviceCuda`.

### 2.1 P0 — cheap compile holes (10 core + 2 aliases)

| Trait | User-facing surface | CUDA status | Route / note |
|---|---|---|---|
| `OpNegAPI` | `-a`, `rt::neg`, `.neg()` | absent; `rt::ext_neg` works via `OpExtNegAPI` (`operators.rs:702`) | one small impl next to `OpExtNegAPI` using `unary_launch`; add test |
| `OpExtBitAndAPI`, `OpExtBitOrAPI`, `OpExtBitXorAPI` | `ext_bitand`, `ext_bitor`, `ext_bitxor` (mixed-dtype bitwise) | absent | mirror the ext-arith macro in `kernels/ops_binary_extra.rs`; promotion table `TA::Res`, `CudaBitwise` |
| `OpExtShlAPI`, `OpExtShrAPI` | `ext_shl`, `ext_shr` (mixed-dtype shifts) | absent | same file; shift count rules as CPU (`shl` out-of-range → 0, `shr` clamped) |
| `OpLConsumeRemAPI`, `OpRConsumeRemAPI` | owned `a % b`, `a % x`, `x % a` | absent; `&a % &b` works (`OpRemAPI`) | mirror the consuming arith rows; keep CUDA's `rem` expression |
| `OpRConsumeShlAPI`, `OpRConsumeShrAPI` | `&a << owned_b`, `1 << a`, `1 >> a` | absent; borrowed and left-consuming forms exist | mirror `impl_rconsume_int_cuda!` with operand roles swapped |
| `DeviceNumAPI`, `DeviceComplexFloatAPI` | generic code bounded on combined device traits | absent though all component traits are implemented; the old stated blocker (`DeviceCreationTriAPI`) is gone | pure marker impls in `device.rs`; note this does **not** make `BlasDriverBaseAPI` available |

Borrowed forms still work on CUDA (`&a % &b`, `1 % &a`, `1 << &a`, `a << &b`); the owned/right-consuming rows are what fails. CUDA's shifts mask the count to the operand width (documented divergence from Rust debug overflow panics); the new consuming rows should follow the same convention.

### 2.2 P1 — indexing/masking, scans, arg variants, triangular pack (12)

| Trait | User-facing surface | Dependency / note |
|---|---|---|
| `DeviceArrayIndexAPI` | `array_index` / `.array_index(...)`; integer-array (fancy) indexing; also used for boolean-mask expansion | `array_index_f` also requires `OpNonzeroAPI<bool, IxD>` |
| `DeviceArrayIndexAssignAPI` | `array_index_assign`; `x[int_array, ..] = value`; `mask_assign` | requires `OpNonzeroAPI` |
| `DeviceMaskIndexAPI` | `mask_select`, `mask_fill`; `x[mask]`, `x[mask] = scalar` | `mask_select_f`/`mask_assign_f` also require `OpNonzeroAPI` |
| `DeviceTakeAlongAxisAPI` | `take_along_axis` / `.take_along_axis(...)` | core still requires `Raw = Vec<usize>` (`adv_indexing.rs:508`) — a design decision needed for a device index buffer |
| `DevicePutAlongAxisAPI` | `put_along_axis` / `.put_along_axis(...)` | same core gate |
| `OpNonzeroAPI` | `nonzero` / `.nonzero()`; shared prerequisite of three of the five above | count + coordinate fill in row-major order; deterministic compaction |
| `OpCumSumDtypeAPI` | `cumulative_sum_with_dtype` / method | plain `cumulative_sum` exists for real dtypes; extend scan kernel to accumulate in `TOut` |
| `OpCumProdDtypeAPI` | `cumulative_prod_with_dtype` / method | same |
| `OpUnraveledArgMaxAPI` | `unraveled_argmax` family | raveled `argmax` kernel is the base; multi-index output |
| `OpUnraveledArgMinAPI` | `unraveled_argmin` family | same |
| `OpPackTriAPI` | `pack_tri`, `pack_tril`, `pack_triu` | `tril`/`triu` zeroing (`DeviceCreationTriAPI`) exists; triangular index math + gather |
| `OpUnpackTriAPI` | `unpack_tri`, `unpack_tril`, `unpack_triu` | same |

`index_select`/`index_put` (host index slices) and scalar `get_index` already work on CUDA; `bool_select` works by lowering a host mask to an index list through `index_select`. The missing part is indexing by **device** index arrays, mask compaction/fill, and the `along_axis` pair.

### 2.3 P2 — sort/search/set (5)

`OpSortAPI` (`sort`, `.sort(...)`, `sort_custom`), `OpArgSortAPI` (`argsort`, `.argsort(...)`, `argsort_custom`), `OpSearchSortedAPI` (`searchsorted`), `OpUniqueAPI` (`unique_values`/`all`/`counts`/`inverse`), `OpIsinAPI` (`isin`). All are Array API standard "Y" entries with no internal linalg caller. `searchsorted` needs only binary search on an already-sorted input and can be delivered independently of a sort kernel.

---

## 3. The 15 missing `rt::linalg` entries

CUDA implements **23** entries (`linalg/func_impl/mod.rs:5-28`): `cho_factor`, `cho_solve`, `cholesky`, `det`, `eigh`, `eigvalsh`, `inv`, `ldl`, `lu`, `lu_factor`, `lu_solve`, `matrix_power`, `matrix_rank`, `norm` (matrix and vector), `pinv`, `qr`, `slogdet`, `solve_general`, `solve_symmetric`, `solve_triangular`, `svd`, `svdvals`. The 15 missing are exactly the `LinalgAPI` vocabulary difference.

| Missing entry | Route | Blocked? | Size / notes |
|---|---|---|---|
| `eig` | `cusolverDnXgeev` (64-bit, CUDA ≥ 12.6; dlsym-gated like `Xhetrf`, `cusolver_wrap/x_symbol.rs`); start with `eigvals` | **Reachable** for standard form | M (`eigvals`) + L (`eig`) **— user-stated important** (2026-12-09 R1). Generalized `eig((a, b))`/`eigvals((a, b))` has no `ggev` in cuSOLVER: refuse by name or write QZ; `Homogeneous` with `b` otherwise. Real input: pass a complex copy (simplest) or recombine LAPACK paired columns; normalization/phase and left vectors need GEEV parity checks; compare spectra as multisets/residuals, not order. |
| `eigvals` | same via `Xgeev` (values only; avoids eigenvector conventions) | **Reachable** for standard form | M; natural first increment |
| `lstsq` | compose existing SVD/pinv: `x = V diag(1/s for s > rcond·s_max) U^H b`, host rank fold, residuals; shared `lstsq_plan`/packing already in `rstsr-linalg-traits/src/blas_impl/lstsq.rs` | **Reachable** (no rank-revealing `gelsd`/`gesdd`; `Xgesvd` exists; typed `?gels` lacks rcond/residual semantics) | M–L; complex/NaN `rcond`, vector-vs-matrix packing, residual/rank parity |
| `expm` | port SciPy scaling-and-squaring Padé `matfun_kernel::expm_kernel` onto CUDA buffers or a matmul/solve seam; CUDA has `DeviceMatMulAPI` and `GESV` | **Reachable** (not Schur-based) | M–L; real input needs complex expm for the trig family; fallback: host-stage via CPU implementation |
| `cosm`, `sinm`, `coshm`, `sinhm` | compositions of `expm` at `iA` / `A` (SciPy); share the `expm` kernel | **Reachable** | M–L each, after `expm`; need complex `expm` for real input |
| `tanm`, `tanhm` | add a `GESV` solve to the expm compositions | **Reachable** | M–L each, after `expm`/`sinm`/`cosm` |
| `schur` | `GEES` absent from cuSOLVER (also no `gehrd`/`trsyl`); would need a device/host-staged QR/QZ implementation | **Blocked** | research-scale |
| `logm`, `sqrtm`, `fractional_matrix_power`, `funm` | Schur form + host triangular kernels + `TRSYL` (`sqrtm`); `funm` takes a host closure | **Blocked** on Schur/TRSYL | research-scale; `funm` closure evaluation still needs host eigenvalues |

Corrections to common shorthand:
- **Not all 11 matrix functions are Schur-based.** Only `logm`, `sqrtm`, `fractional_matrix_power`, `funm` need Schur; `expm` and the six trig/hyperbolic functions do not. So **10 of the 15** (`eig`, `eigvals`, `lstsq`, and the seven non-Schur matrix functions) wait only on composition or the `Xgeev` route; **5** (`schur` + the four Schur-based matrix functions) wait on Schur/TRSYL.
- `Xpolar` (CUDA 13.2+) and `Xgesvdp`/`Xgesvdr` do not remove the Schur or `gelsd` blockers.
- **Dtype coverage matches** on linalg entries: CUDA linalg bounds on `CudaBlasFloat` = f32/f64/c32/c64; OpenBLAS's `LapackDriverAPI` is implemented for exactly those four (`crates-device/rstsr-openblas/src/driver_impl/mod.rs:18-21`).

Driver-option differences (not missing entries; see §4):
- `eigh` driver: CUDA accepts only `"evd"`/`"gvd"`; CPU accepts `"ev"`, `"gv"`, `"evd"`, `"gv"` (`ref_impl_blas.rs:160-163` vs `rstsr-linalg-traits/src/ref_impl_blas.rs:128-155`). Probe: `eigh_driver_ev` → CUDA `InvalidValue`, BLAS ok.
- `svd`: CUDA defaults to `"gesvd"` and refuses `"gesdd"`; CPU defaults to `"gesdd"` (`ref_impl_blas.rs:698-706`; `rstsr-linalg-traits/src/ref_impl_blas.rs:2027`). Probe: `svd_driver_gesdd` → CUDA `UnImplemented`, BLAS ok. The user-facing `svd` takes no driver argument; this is an internal-route/numerics difference.
- `eigh` `subset_by_index`/`subset_by_value` are refused **identically on both**; not a CUDA gap.
- Complex Hermitian `ldl`/`solve_symmetric` use the `Xhetrf` route, available on CUDA 13.4 here; on libraries without the X symbol they are refused by name (gate pattern `lapack_solve/sytrf.rs:17`). Probe: `ldl_complex_hermitian` both ok.

---

## 4. E-class gaps inside shared traits (dtype/form)

These traits are common, so they do not appear in the 81, but the CUDA implementation is observably narrower than OpenBLAS. The full table is in [findings/05-dtype-form-gaps.md](findings/05-dtype-form-gaps.md); the main items:

| Area | What CUDA does | BLAS | Evidence |
|---|---|---|---|
| **Half/bf16 coverage** | storage/creation/transfers/format/compare/query/same-dtype `where`/`astype` bool↔half/matmul/tensordot/`vecdot` work; `f16+f16`, `sin(f16)`, `sum(f16)`, min/max/mean/var/std/l2_norm/count_nonzero/scans/clip/unary and half `isclose` tolerance fail (`CudaArith`, `CudaTranscend`, `CudaReal`, `CudaFloat`, `ReduceAcc` exclude half) | CPU supports half arithmetic, transcendentals (widening), reductions where `Add/Zero` hold | probes `half_add`, `half_sin`, `half_sum`; `dtype.rs:60-85`; findings/05 §1 |
| **i128/u128** | no `CudaDType`; storage/creation/transfer/`get_index`/view-only manipulation work; arithmetic/bitwise/comparison/astype/`to_vec`/`clone`/`to_owned`/`to_contig`/concat/tile/eye/arange/tril/format fail | CPU same-type i128/u128 works nearly everywhere (mixed promotion lattice excludes them) | probe `i128_add`; `dtype.rs:16-18`; findings/05 §1 |
| **Integer reductions** | `sum`/`prod` require `ReduceAcc` (f32/f64/c32/c64); `min`/`max` additionally require `num::Float` → integers fail; `trace` on i32 fails (`ReduceAcc`); `count_nonzero` excludes complex/half/i128; `argmax`/`argmin`/`nanarg*` do work for ordered integers; integer `mean` is unsupported on **both** devices | integer `sum`/`prod`/`min`/`max`/`trace` work; `count_nonzero` supports complex/half/i128 | probes `int_sum`, `int_minmax`, `int_trace`; `reduce_unary.rs:135-180`, `reduce_ops.rs:295-334,505-530`; findings/05 §2.6 |
| **Complex semantics** | `sum`/`prod`/`mean`/`l2_norm`/`var`/`std` work (complex); `min`/`max` are not supported on **either** device; complex→real accumulator explicitly refused (`UnImplemented`) | same (`min`/`max` complex unsupported) | probe `complex_minmax` both fail; `reduce_ops.rs:372-382` |
| **Complex/half scans** | plain `cumulative_sum`/`cumulative_prod` bound `CudaReal` (ints+f32/f64; no complex, no half); `_dtype` scans absent (F19/F20) | CPU scans accept `Clone + Zero + Add` / `One + Mul` (complex, half, i128 too) | probe `complex_cumsum`, `cumsum_dtype`; `scan_ops.rs:79-108`; findings/05 §2.6 |
| **Scans `_dtype`** | `OpCumSumDtypeAPI`/`OpCumProdDtypeAPI` absent (trait diff) | present | probe `cumsum_dtype` |
| **Reduction `_dtype` forms** | implemented for sum/prod/mean/var/std but accumulator `TOut` must be `CudaReal + ReduceAcc` (f32/f64); integer accumulators (e.g. `sum_with_dtype::<u64>`) fail; f32→f64 etc. work | integer accumulators work | `reduce_ops.rs:386-440`, tests `test_kernels.rs:1052`; `test_reduce_dtype` blocked by u64 |
| **Widening transcendentals** | integer inputs are not widened to float (documented divergence): `sin(i32)` fails; half not in `CudaTranscend` | CPU widens integers to float | `dtype.rs:79-85` |
| **Promoting forms (`where`, `clip`, `pow`, `maximum`/`minimum`/`floor_divide`, `atan2`/`copysign`/`hypot`/`nextafter`/`logaddexp`)** | same-dtype only: `where(cond, i32, f64)` fails, `clip(i32, (1.0f64, 3.0f64))` fails, mixed-width `pow` (`i8×i16→i16`) fails, `maximum`/`minimum`/`floor_divide` reject mixed/half, float promoting binaries accept only f32/f64 (no integer widening, no half). **Same-dtype integer `clip` works** (`clip_i32` OK); same-dtype `where` (incl. half/complex/views) works; `ext_add` mixed arithmetic works via `OpExtAdd` on both | CPU promotes through `DTypePromoteAPI` / `DTypeIntoFloatAPI` | probes `where_mixed` fail, `where_same` OK, `clip_i32` OK, `clip_mixed` fail, `promote_add`=`ext_add` OK; findings/05 §2.5 |
| **`isclose`/`allclose` half tolerance** | refused: `half tolerance type is not supported for CUDA isclose`; `allclose_all` otherwise matches BLAS (promoting, arbitrary layouts) | CPU handles half tolerances where numeric ops exist | `kernels/exprs.rs:307`; findings/05 §2.6 |
| **`isclose`/`allclose` dtypes** | integer/half magnitudes supported where promotion applies; full table in finding 05 | — | `reduce_ops.rs:765-825`, `kernels/isclose.rs` |
| **`tensordot`/`einsum` dtypes** | `CutensorDType` = f32/f64/f16/bf16/c32/c64; **no integer/bool**; `tensordot` needs libcutensor (no fallback) | integer tensordot works via naive fallback; no external library needed | probe/code; `tests/README.md:127`; `einsum/tensordot.rs:36-51` |
| **`vecdot` complex** | admits `T: CudaDType` but NVRTC compile fails for complex; even if compiled, no conjugation; CPU conjugates first arg. `DeviceVecdotAPI` is same-dtype; CPU generic mixed (via `OpMul`); mixed `ext_vecdot` excluded | works (`conj(a)·b`) | probe `vecdot_complex_conj`; `kernels/reduce.rs:66-160`; `operators.rs:848-892`; findings/05 §2.7 |
| **`vecdot` empty** | empty contraction returns unwritten storage (observed `1`; should be `0`); `[2,0]×[2,0]→[2]` refuses `InvalidLayout` | writes zero identity | probe `vecdot_shared_empty_i32`, `vecdot_zero_contract_2d`; `kernels/reduce.rs:194-196` |
| **`vecdot` half/bf16** | works (probe: 100-elem f16 and bf16 = 200.0 both devices), accumulating in half precision; no shared test | CPU parity | probe `vecdot_long_f16`, `vecdot_long_bf16` |
| **`vecdot` bool** | admitted by `T: CudaDType` and C++ bool ops → CUDA-only OR/AND semantics, untested; CPU bound excludes bool | not supported | static (`findings/02` §3.5) |
| **Borrowed-slice `asarray`** | `rt::asarray((&slice, &device))` needs `Raw = Vec<T>` → CPU-only; not a CUDA gap | works | `asarray.rs:519-601`; blocks shared `test_cross`, parts of `test_where` |
| **`mapv`** | absent on CUDA (`lib.rs:78`) | present | blocks shared `test_diff` (not integer diff itself) |
| **`allclose_axes`** | `unimplemented!()` on CUDA **and** CPU | same | not a CUDA gap (`reduce_ops.rs:51`) |
| **`index_put` duplicates** | refuses duplicate indices by name (`adv_index_ops.rs:20-28`) | CPU/NumPy last-write-wins | behaviour divergence in an implemented op; `test_put_along_axis`/`test_indexing` expectations; findings/05 §2.8 |
| **linalg driver options** | `eigh` only `evd`/`gvd`; `svd` defaults `gesvd`, refuses `gesdd` | CPU accepts `ev`/`gv`/`evd`/`gv` and defaults `gesdd` | probes `eigh_driver_ev`, `svd_driver_gesdd`; findings/03 §3.4 |
| **complex Hermitian `ldl`/`solve_symmetric`** | need cuSOLVER `Xhetrf`/`Xsytrs`; ok on CUDA 13.4, refused by name on older toolkits | CPU LAPACK supports | probe `ldl_complex_hermitian`; findings/03 §3.4 |
| **`OpIsCloseAPI`** | implemented only on `DeviceCpuSerial`, neither CUDA nor OpenBLAS | same | not a CUDA-vs-BLAS gap |

A `diff_i32` runtime probe matched BLAS values; `test_diff`'s stated exclusion reason ("integer diff assignment path") is stale; the real blocker is `mapv` in `test_diff.rs:84`.

---

## 5. Optional `sci` feature (not in the 81)

`rstsr-openblas` has `sci = ["dep:rstsr-sci-traits"]`; CUDA has no `sci` feature, no `rstsr-sci-traits` dependency, and the facade's `sci` feature does not forward to CUDA. Impls: `CDistAPI` (pairwise distance metrics; real kernel family) and `LebedevRuleAPI` (host grid + upload, trivial). Recommended P2/on-demand; not part of the default parity baseline.

---

## 6. Priority summary

| Priority | Items | Why |
|---|---|---|
| **P0 — correctness** | empty `vecdot` uninitialised; complex `vecdot` NVRTC failure + missing conjugation; `index_put` duplicate-index refusal vs last-write-wins | silent wrong result / runtime panic / behaviour divergence in an API accepted by the type system |
| **P0 — cheap compile holes** | `OpNegAPI`; 5 `OpExtBit*`/shift; 4 consuming `%`/`<<`/`>>`; 2 aliases | removes the most surprising "why doesn't `-a` compile?" holes; ~1 day total |
| **P0 — user-important linalg** | `eig` + `eigvals` standard form via `Xgeev`; record generalized-form scope | stated user priority; route exists; no new algorithm |
| **P1 — Array API / reachable linalg** | indexing/masking family + `nonzero`; `cum*_with_dtype`; `unraveled_arg*`; `pack_tri`/`unpack_tri`; `expm` + 6 trig/hyperbolic; `lstsq`; `sum_with_dtype` integer accumulators; half arithmetic/transcendentals/reductions; complex scans; mixed `where`/`clip` | standard functions or common dtype forms |
| **P2 — heavy, blocked, optional** | sort/argsort/search/set; `schur` + `logm`/`sqrtm`/`fractional_matrix_power`/`funm`; generalized eig; `sci`; i128/u128 policy; negative-stride cuTENSOR, NoOptimize >3 operands, cross generic fallback, matmul naive batch rank >16 (Q3 items) | Schur/Sylvester research or optional features |
| **Docs/tests** | fix current-main claims (`lib.rs:53,61-64,76,77`; `conversion.rs:187`; `tests/README.md:133`; CI "216"); re-check stale exclusions (`test_diff`, trace/vecdot reasons, `test_clip` wording) | prevents the next tracker from copying wrong facts |

**Not a maintained file:** dated snapshot 2026-12-15; re-verify against code. Actionable checkboxes: [TRACKER.md](TRACKER.md). Shape/stride restrictions: [SHAPE-STRIDE.md](SHAPE-STRIDE.md). Evidence: [EVIDENCE.md](EVIDENCE.md).

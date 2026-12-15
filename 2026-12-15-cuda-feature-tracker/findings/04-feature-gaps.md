# 04 — Feature gaps: capabilities the BLAS device has and the CUDA device does not

**Question (Q2a).** Which features does the BLAS device (`DeviceOpenBLAS`; **not** `DeviceFaer`) have that the CUDA device (`DeviceCuda`) has not implemented, and which of those are real user-facing gaps?

**Scope.** Tagged event-based items for the CUDA feature tracker. This report classifies the trait-level difference, verifies it against the current tree, and gives routes / blockers / rough sizes and a priority proposal for the user-facing entries. It does **not** implement anything and does not touch `rstsr/`.

**Baseline.** `rstsr` at `main @ a73ec1cd` (2026-12-15). Authoritative input: `data/trait-diff.md` (rustdoc-JSON inventory; `rstsr-openblas` default features `linalg + openmp`, built **without** `sci`; `rstsr-cuda` default features). All paths below are relative to the `rstsr/` checkout unless they name another directory.

**Answer in one paragraph.** Of the 81 OpenBLAS-only non-std trait names, **44 are real implementation gaps** (27 core ops/indexing/reduction traits, 15 `rt::linalg` entries, 2 combined-trait aliases) and **37 are not gaps** (26 BLAS driver-tier traits that pin host `Vec<T>` storage, 2 CPU-only threading traits, 9 host-closure traits that are impossible on an accelerator). The 14 CUDA-only traits are 12 CUDA driver seams plus `CudaSyncAPI` and `DeviceExtTensordotAPI` — architecture/device differences, not missing BLAS features. All 15 missing linalg entries are exactly the `LinalgAPI` vocabulary difference (OpenBLAS 38, CUDA 23). Ten of those 15 are reachable with existing cuSOLVER routines or composition (`eig`/`eigvals` in **standard form** via the 64-bit `cusolverDnXgeev`, CUDA >= 12.6; `lstsq` via the existing SVD; `expm` plus the six trigonometric/hyperbolic matrix functions via a port of the non-Schur `matfun` kernels); five are blocked on a complex Schur decomposition that cuSOLVER does not expose (`schur`, `logm`, `sqrtm`, `fractional_matrix_power`, `funm`), with `sqrtm` also needing `TRSYL`. `eig`/`eigvals` is the one user explicitly called important (2026-12-09 R1) and it is now feasible for standard problems; the generalized form has no cuSOLVER route. The cheap wins are `OpNegAPI`, the five promoted bitwise/shift ops, the four right/left-consuming `%`/`<<`/`>>` traits, and the two combined aliases; every one is a compile-time hole for ordinary Rust expressions today.

---

## 1. How the classification was checked

No builds, no tests, no network; read-only inspection of the current tree plus the local cudarc crate, installed CUDA headers and the CUDA Library Samples checkout.

1. **Population.** `data/trait-diff.md` gives 247 non-std trait names for OpenBLAS and 180 for CUDA: 166 common, **81 OpenBLAS-only**, **14 CUDA-only**. `sci` is an optional OpenBLAS feature and is not in the comparison (see §4).
2. **Exact partition.** A script assigned the 81 names to the groups of §2: 27 + 15 + 2 + 37 = 81; no name is missing or duplicated. A second script parsed the 38-name `LinalgAPI` vocabulary from `rstsr-linalg-traits/src/traits_def.rs` and the `DeviceCuda` impls in `crates-device/rstsr-cuda/src/linalg/func_impl/`: CUDA implements 23, and the missing 15 set-equal the 15 linalg names among the 81 (0 extra, 0 missing).
3. **Presence check in CUDA source.** For all 27 core + 15 linalg + 2 alias traits, `grep -rn "\b<TRAIT>\b" crates-device/rstsr-cuda/src` finds **no impl**. Two traits have comment-only mentions where the CUDA module documents the deferral (`OpUnraveledArgMinAPI`/`OpUnraveledArgMaxAPI` at `crates-device/rstsr-cuda/src/reduce_ops.rs:48-50` and `arg_ops.rs:24-30`). All other 42 are absent from the source entirely.
4. **Presence check on the BLAS side.** All 44 gaps are implemented on OpenBLAS: the core ones are in the symlinked rayon auto-impl (`crates-device/rstsr-openblas/src/rayon_auto_impl/` → `rstsr-core/src/feature_rayon/auto_impl/*`, `DeviceRayonAutoImpl` is an alias of `DeviceOpenBLAS`, `crates-device/rstsr-openblas/src/lib.rs:37-38`), the linalg entries in `crates-device/rstsr-openblas/src/linalg_auto_impl/` (37 non-`mod` files, `norm.rs` covering two entries → 38 entries), and the aliases in `crates-device/rstsr-openblas/src/device.rs:120,128`.
5. **Independent corroboration.** The CUDA crate's own declaration matches the gap list where it speaks: `crates-device/rstsr-cuda/src/lib.rs:59-79` ("Absent, and why"), `adv_index_ops.rs:28-37`, `arg_ops.rs:24-30`, `scan_ops.rs:19-22`. Where it is silent, the gap is a compile-time hole that was simply never recorded (see §7).
6. **Route evidence.** cudarc 0.19.10 cuSOLVER bindings (`/home/a/.cargo/registry/src/rsproxy.cn-0dccff568467c15b/cudarc-0.19.10/src/cusolver/sys/mod.rs`), installed headers `/usr/local/cuda/include/cusolverDn.h` (CUDA 13.4) and `/usr/local/cuda-12.8/include/cusolverDn.h`, and `~/Git-Others/CUDALibrarySamples/cuSOLVER/Xgeev/` (README and three examples). Symbol existence in the installed libraries was re-checked with `nm -D` for both 13.4 and 12.8; no hardware run was made here.
7. **Limits.** The trait inventory is name-level. A trait "implemented by both" can still be partial (`OpAllCloseAPI::allclose_axes` is `unimplemented!()` on CPU too, `rstsr-core/src/feature_rayon/auto_impl/reduction.rs:871-880`; CUDA note at `crates-device/rstsr-cuda/src/reduce_ops.rs:48-52`), and a trait impl can be narrower in dtypes than the BLAS implementation — those are E-class issues (§5), not counted in the 81. Conversely, a missing trait guarantees the corresponding generic API is un-callable on CUDA (the bound cannot be satisfied), which is why every entry here is a real compile-time gap for the functions listed.

---

## 2. Classification of all 81 OpenBLAS-only traits

| group | class | count | real gap? |
|---|---|---:|---|
| A — core device/op traits with user-facing tensor functions | real gap | **27** | yes |
| B — `LinalgAPI` entries missing from `rt::linalg` | real gap | **15** | yes |
| C — combined-trait aliases (`DeviceNumAPI`, `DeviceComplexFloatAPI`) | real gap (low impact) | **2** | yes |
| D1 — BLAS driver-tier traits (`*DriverAPI`, `BlasDriverBaseAPI`) | architecture difference | 26 | no |
| D2 — CPU-only threading traits | CPU-only | 2 | no |
| D3 — host-closure ops and `Op_Mut*_Ref*` | impossible on GPU | 9 | no |
| **total** | | **81** | **44 real gaps** |

### 2.1 Group A — 27 real core gaps

All are implemented on OpenBLAS through the symlinked `rayon_auto_impl` sources named in the last column (`rstsr-core/src/feature_rayon/auto_impl/...`). The "user-facing surface" column names the function/operator that fails to compile or run on `DeviceCuda` because its bound cannot be met.

**A1. Advanced indexing and masking (5)**

| trait | user-facing surface | CUDA status (verified) | OpenBLAS impl |
|---|---|---|---|
| `DeviceArrayIndexAPI` | `array_index` / `.array_index(...)` (`tensor/array_indexing.rs:841,890`); integer-array (fancy) indexing, also used for boolean-mask expansion | absent; CUDA has only `DeviceIndexSelectAPI` / `DeviceIndexPutAPI` (host index slices), `adv_index_ops.rs:68,117` | `array_indexing.rs:4` |
| `DeviceArrayIndexAssignAPI` | `array_index_assign` / `.array_index_assign(...)` (`tensor/array_indexing.rs:1113,1167`); `x[int_array, ..] = value`; also `mask_assign` (`x[mask] = array`) | absent; CUDA only has `index_put` | `array_indexing.rs:35` |
| `DeviceMaskIndexAPI` | `mask_select` / `mask_fill` (`tensor/adv_indexing.rs:912,1009`; fallible `:797,935`; methods `:1045,1073`); `x[mask]` and `x[mask] = scalar` | absent (both methods) | `adv_indexing.rs:23`; also `device_cpu_serial/adv_indexing.rs:22` |
| `DeviceTakeAlongAxisAPI` | `take_along_axis` / `.take_along_axis(...)` (`tensor/adv_indexing.rs:687,741`) | absent | `take_along_axis.rs:6` |
| `DevicePutAlongAxisAPI` | `put_along_axis` / `.put_along_axis(...)` (`tensor/adv_indexing.rs:1240,1576`) | absent | `take_along_axis.rs:29` |

`take` and `index_select`/`index_put` already work on CUDA (`DeviceIndexSelectAPI`/`DeviceIndexPutAPI` are common), and `bool_select` works because it lowers the host mask to an index list and rides `index_select` (`tensor/adv_indexing.rs:350-368`). What is missing is indexing by **device** index arrays, mask compaction/fill, and the `along_axis` pair. Dependencies at the tensor tier: `array_index_f` requires `DeviceArrayIndexAPI<T> + OpNonzeroAPI<bool, IxD>`; `array_index_assign_f` requires `DeviceArrayIndexAssignAPI<T,U> + OpNonzeroAPI<bool, IxD>`; `mask_select_f` requires `DeviceMaskIndexAPI + OpNonzeroAPI<bool, DM>`; `mask_assign_f` requires `DeviceArrayIndexAssignAPI + OpNonzeroAPI` (`tensor/adv_indexing.rs:797-813,1419-1447`). So `OpNonzeroAPI` is a shared prerequisite for three of the five.

**A2. Sorting, searching and set functions (5)**

| trait | user-facing surface | CUDA status | OpenBLAS impl |
|---|---|---|---|
| `OpSortAPI` | `sort`, `.sort(...)`, `sort_custom` (`tensor/sorting.rs:357,389,517`) | absent | `sorting.rs:6` |
| `OpArgSortAPI` | `argsort`, `.argsort(...)`, `argsort_custom` (`tensor/sorting.rs:163,203,629`) | absent | `sorting.rs:44` |
| `OpSearchSortedAPI` | `searchsorted` / `.searchsorted(...)` (`tensor/searching.rs:186,233`) | absent | `searching.rs:8` |
| `OpUniqueAPI` | `unique_values`, `unique_all`, `unique_counts`, `unique_inverse` (`tensor/set.rs:314` + family) | absent | `set.rs:39` |
| `OpIsinAPI` | `isin` / `.isin(...)` (`tensor/set.rs:876,928`) | absent | `set.rs:146` |

These are all Array API standard functions marked "Y" in `rstsr/src/docs/array_api_standard.md:260-288`; they have no internal linalg caller, which is why CUDA declared them deferred (`lib.rs:65-66`). `searchsorted` does **not** depend on the sort implementation: it only needs binary search over an already-sorted input, so it can be delivered independently.

**A3. Reductions and scans (5)**

| trait | user-facing surface | CUDA status | OpenBLAS impl |
|---|---|---|---|
| `OpNonzeroAPI` | `nonzero` / `.nonzero()` (`tensor/nonzero.rs:147,179`), and the mask-expansion step of all A1 indexing | absent; needs count + coordinate fill in row-major visit order (`operators/searching.rs:187-216`) | `nonzero.rs:10` |
| `OpCumSumDtypeAPI` | `cumulative_sum_with_dtype` / `.cumulative_sum_with_dtype(...)` (`tensor/reduction.rs:1916,1996`) | absent; plain `cumulative_sum` exists for real dtypes only (`scan_ops.rs:79-108`) | `reduction.rs:985` |
| `OpCumProdDtypeAPI` | `cumulative_prod_with_dtype` / `.cumulative_prod_with_dtype(...)` (`tensor/reduction.rs:1932,2025`) | absent; plain `cumulative_prod` exists for real dtypes only | `reduction.rs:1009` |
| `OpUnraveledArgMaxAPI` | `unraveled_argmax` and arguments family (`tensor/reduction.rs:2242-2251`) | absent; only raveled `argmin`/`argmax`/`nanarg*` exist (`arg_ops.rs:1-30`) | `reduction.rs:772` |
| `OpUnraveledArgMinAPI` | `unraveled_argmin` and arguments family (`tensor/reduction.rs:2230-2239`) | absent | `reduction.rs:747` |

`cumulative_sum_with_dtype` / `cumulative_prod_with_dtype` are Array API standard "Y" entries. A separate E-class point: CUDA's plain cumulative scans are `CudaReal` only (`scan_ops.rs:79-108`), so complex inputs diverge from CPU (CPU bound is `Clone + Zero + Add`, `reduction.rs:935-938`).

**A4. Operators (12)**

| trait | user-facing surface | CUDA status | OpenBLAS impl |
|---|---|---|---|
| `OpNegAPI` | Rust unary `-`: `-a`, `rt::neg`, `.neg()` (`tensor/operators/op_unary_arithmetic.rs:93,128`) | absent; note `rt::ext_neg` **does** work via `OpExtNegAPI` (`operators.rs:702-725`) | `op_binary_arithmetic.rs:123` |
| `OpExtBitAndAPI` | `ext_bitand` / `.ext_bitand(...)` (`tensor/operators/op_binary_common.rs` ext tables) | absent | `op_ternary_common.rs:90` |
| `OpExtBitOrAPI` | `ext_bitor` | absent | `op_ternary_common.rs:91` |
| `OpExtBitXorAPI` | `ext_bitxor` | absent | `op_ternary_common.rs:92` |
| `OpExtShlAPI` | `ext_shl` | absent | `op_ternary_common.rs:245` |
| `OpExtShrAPI` | `ext_shr` | absent | `op_ternary_common.rs:246` |
| `OpLConsumeRemAPI` | owned-left `a % b` / `a % x` (consuming `%`, `tensor/operators/op_binary_arithmetic.rs:362`) | absent; only `&a % &b` (`OpRemAPI`, `kernels/ops_binary_extra.rs:16-58`) | `op_binary_arithmetic.rs:51` |
| `OpRConsumeRemAPI` | `x % owned_b` and scalar-left `x % a` | absent | `op_binary_arithmetic.rs:89` |
| `OpRConsumeShlAPI` | owned-right `&a << owned_b` and scalar-left `1 << a` | absent; owned-left `a << x` (`OpLConsumeShlAPI`, `ops_binary_extra.rs:326`) and `&a << &b` (`OpShlAPI`, `:180`) exist | `op_binary_arithmetic.rs:93` |
| `OpRConsumeShrAPI` | owned-right `&a >> owned_b` and scalar-left `1 >> a` | absent | `op_binary_arithmetic.rs:94` |
| `OpPackTriAPI` | `pack_tri`, `pack_tril`, `pack_triu` (`tensor/operators/op_tri.rs:209-264`) | absent; CUDA only has `DeviceCreationTriAPI` zeroing (`kernels/tri.rs:178-195`) | `op_tri.rs:4` |
| `OpUnpackTriAPI` | `unpack_tri`, `unpack_tril`, `unpack_triu` | absent | `op_tri.rs:30` |

Two precision points:

- The five `OpExt*` bitwise/shift traits **are** real gaps: OpenBLAS implements them, and the earlier instruction to exclude `ext_` linalg families that BLAS lacks applies to the linalg `DeviceExt*` traits, not to these (§2.4). The four `ext_` arithmetic ops (`ext_add/sub/mul/div`) and `ext_neg` are already common.
- The borrowed forms still work on CUDA: `&a % &b`, `1 % &a`, `1 << &a`, `a << &b` all have their trait impls; what fails is the owned/right-consuming forms (`a % b`, `a % &b`, `&a % b`, `scalar % tensor`, `scalar << tensor`, `scalar >> tensor`). The consuming family was once missing wholesale and was already fixed for add/sub/mul/div, bitwise, and left-consuming shifts (`ops_binary_extra.rs:308-398`); the `%` and right-consuming shift rows were left out. CUDA's `OpShl`/`OpShr` also mask the shift count to the operand width (documented divergence from Rust debug overflow panics, `ops_binary_extra.rs:115-118`); the consuming rows should keep the same convention.

### 2.2 Group B — the 15 missing `rt::linalg` entries

These are exactly the 15 `LinalgAPI` names in the 38-entry vocabulary that CUDA does not implement; see §3 for the entry list, routes and blockers.

### 2.3 Group C — 2 combined-trait aliases

| trait | what it is | why it is missing | impact |
|---|---|---|---|
| `DeviceComplexFloatAPI<T, D>` | aggregate marker trait bundling creation + assignment + conjugation + triangular zeroing for a `ComplexFloat` scalar and its real part (`rstsr-core/src/operators/combined_trait.rs:6-39`) | CUDA implements all component traits (`creation.rs:71,188`, `assignment.rs:81,114`, `operators.rs:615`, `kernels/tri.rs:178-195`) but never wrote the alias impl | currently only consumed as a supertrait of `BlasDriverBaseAPI` (`rstsr-blas-traits/src/trait_def.rs:32-34`), which CUDA intentionally does not implement; generic user code bounded on `DeviceComplexFloatAPI` cannot be instantiated with `DeviceCuda` |
| `DeviceNumAPI<T, D>` | aggregate marker trait for `Num` scalars (`combined_trait.rs:41-55`) | same | same |

Both are pure marker impls (no runtime code) and cheap to add; note that adding them does **not** make `BlasDriverBaseAPI` available on CUDA (the driver tier stays separate by design).

### 2.4 Group D — 37 OpenBLAS-only names that are not user-facing gaps

**D1. BLAS driver tier, 26 traits (architecture difference).**

`BlasDriverBaseAPI`, `BlasDriverAPI`, `LapackDriverAPI` (`rstsr-blas-traits/src/trait_def.rs:14`, `:89-98`, `:101-133`) and their 23 builder traits:

- BLAS3/2: `GEMMDriverAPI`, `GEMVDriverAPI`, `SYHEMMDriverAPI`, `TRSMDriverAPI`
- Eigen: `GEEVDriverAPI`, `GGEVDriverAPI`, `GEESDriverAPI`, `TRSYLDriverAPI`
- Orthogonal: `GEQRFDriverAPI`, `ORGQRDriverAPI`
- Solve: `POTRFDriverAPI`, `GESVDriverAPI`, `GETRFDriverAPI`, `GETRIDriverAPI`, `SYTRFDriverAPI`, `SYSVDriverAPI`
- Least squares: `GELSDDriverAPI`
- SVD: `GESVDDriverAPI`, `GESDDDriverAPI`
- Symmetric/Hermitian eigensolvers: `SYEVDriverAPI`, `SYEVDDriverAPI`, `SYGVDriverAPI`, `SYGVDDriverAPI`

Why not a gap: `BlasDriverBaseAPI` pins the raw buffer to the host `Vec<T>` and the builders are FFI faces of LAPACK/cuBLAS-style C calls. The CUDA crate deliberately has its own driver seam with the same shape (matching LAPACK/cuBLAS families) but CUDA buffers, in `crates-device/rstsr-cuda/src/driver_impl/` and `crates-device/rstsr-cuda/src/linalg/lapack_*` / `blas3/`. Implementing the BLAS traits on `DeviceCuda` would force host buffers and `LapackDriverAPI` bounds onto a device whose whole design is the opposite; the two tiers are parallel by intent (see the `cuda-linalg-translation` and `driver-translation-parity` skills).

Driver capabilities worth noting for completeness:

- **GEMV**: not dead code. BLAS's `DeviceMatMulAPI` routes matrix-vector products through `driver_gemv` (`rstsr-blas-traits/device_impl/matmul_impl.rs:285-395`), so on BLAS a matrix-vector `matmul` takes a dedicated GEMV path. CUDA has no gemv builder/path; the same user call works (through its GEMM/tiled matmul routes), so this is a performance-path difference, not a missing user feature. cudarc binds `cublas{S,D,C,Z}gemv_v2` if a fast path is ever wanted.
- **SYHEMM**: the builder exists (`rstsr-blas-traits/src/blas3/syhemm.rs`) but has no production caller in the tree (only driver conformance tests); not a user-facing gap. cuBLAS binds `?symm_v2`/`?hemm_v2`.
- These 26 driver traits sit **behind** the linalg entries: the 12 CUDA driver seams in the CUDA-only list mirror the drivers CUDA currently uses; the mismatch between the two driver lists is the driver-level backlog that §3 routes around (`GEEV`, `GGEV`, `GEES`, `GELSD`, `GESDD`, `TRSYL`, `SYEV`, `SYGV`, `GEMV`, `SYHEMM` are the BLAS drivers with no CUDA counterpart; `Xgeev` would add a `CusolverGeevDriverAPI` seam).

**D2. CPU-only, 2 traits.** `BlasThreadAPI` (`rstsr-blas-traits/src/threading.rs:15`, BLAS thread count pin) and `DeviceRayonAPI` (CPU rayon pool). They have no GPU meaning; CUDA's concurrency control is streams (see `compute_mode.rs` and `DeviceCuda` stream APIs), and its own sync trait is `CudaSyncAPI` (CUDA-only).

**D3. Host-closure / impossible, 9 traits.** `OpReduceCustomAPI`, `OpSortCustomAPI`, and the seven `Op_Mut*_Ref*` closure traits (`Op_MutA_API`, `Op_MutA_NumB_API`, `Op_MutA_RefB_API`, `Op_MutC_NumA_RefB_API`, `Op_MutC_RefA_NumB_API`, `Op_MutC_RefA_RefB_API`, `Op_MutD_RefA_RefB_RefC_API`). A host closure cannot cross into a device kernel; CUDA documents these as unimplementable rather than missing (`lib.rs:78-79`). The CPU devices still cover them; users needing arbitrary closures can move data to a CPU device.

**Backend configuration, not API features.** `rstsr-openblas`'s remaining Cargo features are `openmp` (the BLAS thread-count surface, D2), `ilp64`, `lapacke`, `dynamic_loading` and `faer` (CPU `DeviceFaer` interop; `rstsr-cuda` has its own `faer` feature). These are FFI/configuration choices rather than user-facing tensor capabilities and are not part of the 81.

**Ext_ linalg families (excluded by instruction; verified).** `rstsr-core/src/operators/ext_linalg.rs` defines five `DeviceExt*` traits: `DeviceExtMatMulAPI` (`:16`), `DeviceExtVecdotAPI` (`:50`), `DeviceExtOuterAPI` (`:80`), `DeviceExtCrossAPI` (`:105`), `DeviceExtTensordotAPI` (`:134`). **OpenBLAS implements none of the five** (grep over `crates-device/rstsr-openblas/src` and `rstsr-core/src`; impls exist only on `DeviceCpuSerial`/`DeviceFaer`, plus `DeviceExtTensordotAPI` on `DeviceCuda`). That is why the four mixed-dtype `DeviceExt{MatMul,Vecdot,Outer,Cross}API` do not appear in the 81 (rustdoc never references them for OpenBLAS) and are excluded from the gap list; **`DeviceExtTensordotAPI` is CUDA-only** (trait-diff line 287; impl at `crates-device/rstsr-cuda/src/einsum/tensordot.rs:284`), i.e. the reverse-direction observation: `ext_tensordot` works on CUDA but not on OpenBLAS, and the other four mixed-dtype `ext_*` linalg ops work on neither BLAS device. OpenBLAS users can use the same-dtype `tensordot`/`matmul`/`outer`/`vecdot`/`cross` instead.

### 2.5 CUDA-only traits — 14 (not BLAS features)

| trait | where | interpretation |
|---|---|---|
| `CublasTrsmDriverAPI` | `crates-device/rstsr-cuda/src/linalg/blas3/trsm.rs:23` | CUDA driver seam (suite of 12 below) |
| `CusolverGeqrfDriverAPI` | `linalg/lapack_qr/geqrf.rs:22` | 〃 |
| `CusolverOrgqrDriverAPI` | `linalg/lapack_qr/orgqr.rs:22` | 〃 |
| `CusolverGesvDriverAPI` | `linalg/lapack_solve/gesv.rs:25` | 〃 |
| `CusolverGetrfDriverAPI` | `linalg/lapack_solve/getrf.rs:24` | 〃 |
| `CusolverGetriDriverAPI` | `linalg/lapack_solve/getri.rs:25` | 〃 |
| `CusolverPotrfDriverAPI` | `linalg/lapack_solve/potrf.rs:18` | 〃 |
| `CusolverSysvDriverAPI` | `linalg/lapack_solve/sysv.rs:23` | 〃 |
| `CusolverSytrfDriverAPI` | `linalg/lapack_solve/sytrf.rs:31` | 〃 |
| `CusolverGesvdDriverAPI` | `linalg/lapack_svd/gesvd.rs:25` | 〃 |
| `CusolverSyevdDriverAPI` | `linalg/lapack_eigh/syevd.rs:18` | 〃 |
| `CusolverSygvdDriverAPI` | `linalg/lapack_eigh/sygvd.rs:18` | 〃 |
| `CudaSyncAPI` | `crates-device/rstsr-cuda/src/sync.rs:11` | CUDA-specific synchronization (stream/poison read); CPU devices are synchronous, so no BLAS counterpart |
| `DeviceExtTensordotAPI` | `crates-device/rstsr-cuda/src/einsum/tensordot.rs:284` | CUDA has mixed-dtype `ext_tensordot`; OpenBLAS does not — see §2.4 |

The 12 driver seams correspond, one per implemented linalg driver, to the BLAS driver traits for `trsm`, `geqrf`, `orgqr`, `gesv`, `getrf`, `getri`, `potrf`, `sysv`, `sytrf`, `gesvd`, `syevd`, `sygvd`. They are the CUDA halves of the parallel driver tier, not unimplemented BLAS features.

---

## 3. The 15 missing `rt::linalg` entries: routes and blockers

**Counts.** `rstsr-linalg-traits/src/traits_def.rs` defines 38 `LinalgAPI` entries; OpenBLAS implements all 38 (`crates-device/rstsr-openblas/src/linalg_auto_impl/`, 37 non-`mod` files; `norm.rs` covers `matrix_norm`/`vector_norm`). CUDA implements 23 (`crates-device/rstsr-cuda/src/linalg/func_impl/`, 22 non-`mod` files; `norm.rs` covers two; verified by parsing the impls):

`ChoFactorAPI`, `ChoSolveAPI`, `CholeskyAPI`, `DetAPI`, `EighAPI`, `EigvalshAPI`, `InvAPI`, `LdlAPI`, `LuAPI`, `LuFactorAPI`, `LuSolveAPI`, `MatrixNormAPI`, `MatrixPowerAPI`, `MatrixRankAPI`, `PinvAPI`, `QrAPI`, `SLogDetAPI`, `SVDAPI`, `SVDvalsAPI`, `SolveGeneralAPI`, `SolveSymmetricAPI`, `SolveTriangularAPI`, `VectorNormAPI`.

**Missing 15 (exactly the `LinalgAPI` names in the OpenBLAS-only list):**

`EigAPI`, `EigvalsAPI`, `SchurAPI`, `LstsqAPI`, `ExpmAPI`, `LogmAPI`, `SqrtmAPI`, `FractionalMatrixPowerAPI`, `FunmAPI`, `CosmAPI`, `SinmAPI`, `TanmAPI`, `CoshmAPI`, `SinhmAPI`, `TanhmAPI`.

For entry semantics on the BLAS side, the governing docs are in `rstsr-linalg-traits/src/blas_impl/{eig,eigvals,schur,lstsq,expm,...}.rs` (e.g. `eig.rs:1-47` documents the always-complex spectrum, `EigSide`, `Homogeneous`, standard vs generalized, and per-slice GEEV/GGEV conventions). CUDA entries are expected to match those semantics, with the shared linalg conformance bodies (`crates-device/rstsr-cuda/tests/entry_linalg_cuda.rs` symlinking `rstsr-blas-traits/src/blas_tests_impl/linalg_func`) as the acceptance bar.

### 3.1 Route/blocker table

| entry | route | blocker / dependency | size |
|---|---|---|---|
| `eig` | `cusolverDnXgeev` + `cusolverDnXgeev_bufferSize` via the existing dlsym/`XWorkspace`/`Params` plumbing (§3.2) | standard form only; generalized (`b`, GGEV) has no cuSOLVER routine; real-input eigenvectors need a convention decision; left-eigenvector conventions unverified by samples; runtime decline below CUDA 12.6 | L |
| `eigvals` | same, with `jobvl/jobvr = NOVECTOR` | same; much smaller than `eig` (no vector buffers) | M |
| `schur` | none in cuSOLVER: no `gees`, no Hessenberg reduction (`gehrd`), no `trsyl` | requires a new Schur/QR-algorithm implementation (device or host staging) | L–XL (research) |
| `lstsq` | compose over the existing CUDA SVD (`GESVD`/`ref_impl_svd_simple_f`) + host rank/rcond + device matmul, following the `pinv` precedent (§3.3) | no `gelsd` in cuSOLVER; `?gels` is QR-only (not rank-revealing); must reproduce residual/rank/vector-b shape semantics | M–L |
| `expm` | port `matfun_kernel::expm_kernel` (Padé scaling-and-squaring) to CUDA buffers; needs matmul + GESV, both available (§3.3) | no cuSOLVER expm; current kernel is bound to host `Vec<T>` + `LapackDriverAPI` | M–L |
| `cosm`, `sinm`, `tanm`, `coshm`, `sinhm`, `tanhm` | thin per-slice entries over the ported expm (+ GESV for `tanm`/`tanhm`), same structure as `ref_impl_matfun_trig_stack_f` | depend on `expm`; complex expm needed for real input | S each after `expm` |
| `logm`, `sqrtm`, `fractional_matrix_power`, `funm` | Schur-based: `ref_impl_matfun_stack_f` prepares GEES form, then per-slice `matfun` triangular algorithms | blocked on `schur`; `sqrtm` also needs `TRSYL` (no cuSOLVER trsyl); `funm` takes a host closure and runs the Parlett recurrence; all current kernels are host-buffer `Vec<T>` | L each after schur (+trsyl) |

**Reachability summary:** **10 of 15 entries have a route now** (`eig`/`eigvals` standard form, `lstsq`, `expm` + 6 trig/hyperbolic); **5 are blocked** (`schur`, `logm`, `sqrtm`, `fractional_matrix_power`, `funm`) by the missing Schur form (and `TRSYL` for `sqrtm`). `eig` is the only one that is only *partially* reachable: standard form yes, generalized form no.

### 3.2 `eig`/`eigvals` via `cusolverDnXgeev`

**Evidence that the routine exists and is usable:**

- cudarc 0.19.10 declares `cusolverDnXgeev` (`cusolver/sys/mod.rs:5114`) and `cusolverDnXgeev_bufferSize` (`:5131`), both gated on the 12.6+ feature set (`cuda-12060`, `cuda-12080`, ...). The sample's build file states the reason: "Xgeev was added in CUDA 12.6.0" (`~/Git-Others/CUDALibrarySamples/cuSOLVER/Xgeev/CMakeLists.txt:64`).
- The installed headers declare them: `/usr/local/cuda/include/cusolverDn.h:4786` (`Xgeev_bufferSize`), `:4807` (`Xgeev`), and the same pair is present in `/usr/local/cuda-12.8/include/cusolverDn.h:4752,4773`. `nm -D` finds both symbols exported by the installed `libcusolver.so` of CUDA 13.4 and 12.8 (`libcusolver.so.11.7.3.90`). For pins below 12.6, availability should be decided at runtime by symbol probing (the `x_symbol.rs` pattern), not assumed.
- CUDA Library Samples `~/Git-Others/CUDALibrarySamples/cuSOLVER/Xgeev/` contains three working examples: real A + real W/VR (`example1`), real A + **complex W + real VR** (`example2`, "mixed real-complex interface"), and complex A + complex W/VR (`example3`). All use `jobvl = NOVECTOR`, `jobvr = VECTOR`; the API exposes both `jobvl` and `jobvr`. The samples allocate device workspace and **pinned host workspace** (`cudaMallocHost`) and read `info` from device memory.

**Why this fits the existing crate machinery.** `crates-device/rstsr-cuda/src/cusolver_wrap/` already has exactly the pieces `Xgeev` needs:

- `x_routine.rs` — `Params` (`cusolverDnCreateParams`/`DestroyParams`) and `XWorkspace` (device buffer + optional `PinnedBuffer<u64>` host buffer, `x_routine.rs:47-54`).
- `x_symbol.rs` — the documented pattern for generic 64-bit entries whose cudarc declaration is version-gated: resolve the symbol from the loaded library (dlsym) so the crate compiles on older pins and the loaded library decides availability. The module doc records that a 13.2 build called `cusolverDnXhetrf` successfully by this route. Today `sygvd` uses `Xsy...` via `sygvd_entry` (`driver_impl/cusolver/eigh/xsygvd.rs`, "route of the CUDA sygvd translation", with legacy fallback).
- `x_symbol.rs` entries are gated on availability (`*_available()`), and entries `rstsr_raise!(UnImplemented, ...)` by name when a route is absent (pattern at `linalg/ref_impl_blas.rs:705`, `lapack_solve/sytrf.rs:17`).
- The crate's policy is not to cfg-match CUDA feature flags; route gates read `cudarc::driver::sys::CUDA_VERSION` or probe symbols (`crates-device/rstsr-cuda/Cargo.toml:55-64` comments; `cusolver_wrap/gate.rs`). `Xgeev` follows that: available when the loaded library >= 12.6 / exports the symbol; on CUDA 11.4–12.5 the entry declines with `UnImplemented` rather than failing to compile.

**Implementation shape.** Add `CusolverGeevDriverAPI<T>` (twin of `CusolverSygvdDriverAPI`, `linalg/lapack_eigh/sygvd.rs:18`), a builder in `linalg/lapack_eigh/` or a new `linalg/lapack_eig/` group (query + Xgeev call, real/complex operand handling, `InfoSlot`), plus the entry twins of `rstsr-linalg-traits/src/blas_impl/eig.rs` / `eigvals.rs` and the `EigAPI`/`EigvalsAPI` impls in `func_impl/`. Matrix slices and batch rules, `EigSide`, `Homogeneous` wrapping, and spectrum typing are already documented in `blas_impl/eig.rs`.

**Open parity questions (resolve during implementation, not blockers to the route):**

1. **Real input.** For real A the samples pass real `VR` (LAPACK-style paired-column storage; `example1` reconstructs `VR*diag(W)` from real `VR` and `WR/WI`; `example2` shows `dataTypeA = real`, `dataTypeW = complex`, `dataTypeVR = real`). RSTSR's `eig` always returns complex eigenvectors (unit 2-norm, largest component real, per GEEV — `blas_impl/eig.rs:1-20`). Two candidate routes: (a) pass a complex copy of real A so `W`/`VL`/`VR` are all complex and directly match GEEV's output shape (cost: complex arithmetic on real input), or (b) use the real path and recombine paired columns into complex eigenvectors. Both need validation against GEEV on the shared conformance cases; the complex-copy route is the simpler first cut.
2. **Normalization/phase and left vectors.** Samples only exercise right eigenvectors, and their `VR` columns are unit-norm-ish; GEEV's documented convention (unit 2-norm, largest component real) and left-eigenvector normalization must be checked against CPU output (residual + normalization checks), with a post-processing pass if Xgeev differs. `eigvals` (no vectors) avoids this entirely and is the natural first increment.
3. **Spectrum order and degenerate spaces.** Both are unsorted LAPACK order; tests should compare multisets/eigenpair residuals, not raw order (consistent with how the existing linalg conformance body works).
4. **Generalized form.** No `ggev` in cuSOLVER (verified: no header/cudarc declaration). `eig((a, b))` and `eigvals((a, b))` must either be refused by name on CUDA (runtime `UnImplemented`) or be implemented with a hand-written QZ; the tracker should record this as an explicit scope decision. The same applies to `Homogeneous` with `b` (needs generalized spectra). With `b = None`, `Homogeneous` is trivial (`beta = 1`).
5. **Failure/poison contract.** The crate's existing eigensolver policy is that cuSOLVER eigensolvers block the host themselves (`lib.rs:112-119`), so reading `info` back costs no extra wait; `Xgeev` should follow the same `InfoSlot` / poison / `linalg_check_info` policy, but whether `Xgeev` itself blocks must be verified on hardware before assuming the read-back is free.

### 3.3 `lstsq` and the matrix functions: composition details

**`lstsq` — route with existing pieces.** cuSOLVER has no rank-revealing least-squares (`gelsd`) and no `gesdd`; it has typed `?gels` entries (QR least squares; no `Xgels`, and no rank/`rcond`/residual semantics matching `lstsq`) and the X SVD family (`Xgesvd`, `Xgesvdp`, `Xgesvdr`; cudarc 0.19.10 has `Xgesvd` `:5179`, `Xgesvdp` `:5291`, `Xgesvdr` `:5323`, no `gelsd`/`gesdd`). The existing CUDA `pinv` is the template: `ref_impl_pinv_f` (`crates-device/rstsr-cuda/src/linalg/ref_impl_blas.rs:715-755`) calls `GESVD_Builder::<T>`, reads the singular values to host for the rank count (`d2h_full`), slices the factors, and multiplies with `matmul_f`. `lstsq` can do the same per slice:
`x = V · diag(1/s for s > rcond·s_max) · U^H · b`, rank from the same host fold, residuals from `b - A x` (or from the SVD factors as the BLAS path does), with the plan/broadcast/vector-vs-matrix output packing already written in `rstsr-linalg-traits/src/blas_impl/lstsq.rs` and the shared `lstsq_plan`. Remaining work: the per-slice solver and residual/rank semantics, complex and NaN `rcond` handling, and the entry/builder conventions of the other CUDA linalg entries. Note the CPU path is `GELSD` (`rstsr-linalg-traits/src/ref_impl_blas.rs:2053-2066`).

**`expm` — route without cuSOLVER.** `ref_impl_matfun_expm_f` (`rstsr-linalg-traits/src/ref_impl_blas.rs:1488`) is a stack walk that calls `matfun_kernel::expm_kernel` (`rstsr-blas-traits/src/matfun/expm.rs:465`). That kernel is SciPy's scaling-and-squaring Padé algorithm: it calls `matmul_tight` for powers (a host `&[T]` product that builds tensors on the device and calls `DeviceMatMulAPI`, `matfun/mod.rs:99-110`), and `solve_uv` for the Padé denominator through the `GESV` builder (`matfun/expm.rs:415-425`). It is **not** Schur-based. CUDA has both required primitives (`DeviceMatMulAPI` and the `GESV` builder, `driver_impl/cusolver/solve/gesv.rs`, used by `solve_general`). Two implementation routes:

- *Preferred:* port the kernel onto `CudaBuffer<T>` slices (or refactor `matfun` so the Padé core takes a matmul/solve seam rather than `LapackDriverAPI + Raw = Vec<T>`), then write the entry twin of `ref_impl_matfun_expm_f` and the six `ref_impl_matfun_{cos,sin,tan,cosh,sinh,tanh}m_f` entries. `cosm`/`sinm`/`coshm`/`sinhm` are literally expm evaluations at `iA`/`A` (SciPy composition, `ref_impl_blas.rs:1706-1790`); `tanm`/`tanhm` add a GESV solve (`ref_impl_blas.rs:1613-1625`, called from `ref_impl_matfun_tanm_f` at `:1735-1748`). Real input needs complex expm (`expm(iA)`), so the port must cover `Complex<f32>`/`Complex<f64>`.
- *Correctness-first fallback:* keep the algorithm on the host for now by staging each slice through the CPU implementation (`DeviceCpuSerial`/`DeviceRayonAutoImpl` via D2H/H2D) once the kernel is decoupled from `LapackDriverAPI`; slower and sync-heavy, but it would unblock the entries quickly. This is a scope/performance decision for the lead; no cuSOLVER routine replaces the algorithm either way.

**`schur` and the Schur-based four.** Verified absent from cuSOLVER: no `gees`, `gehrd`, `trsyl` (grep of installed headers and cudarc sys). `ref_impl_schur_simple_f` calls `GEES` (`rstsr-linalg-traits/src/ref_impl_blas.rs:611-640`), and `ref_impl_matfun_stack_f` (`:1265-1290`) prepares that Schur form for `sqrtm`/`logm`/`fractional_matrix_power`/`funm` (`:1373-1465`). Beyond `GEES`, those kernels depend on host-buffer triangular algorithms (`sqrtm_recursion`, `sqrtm_triu`, `logm_triu`, `fracpow`, `rsf2csf`, `parlett_recurrence`) and `TRSYL` through `trsyl_block` (`rstsr-blas-traits/src/matfun/mod.rs:51-69`; used by `matfun/sqrtm.rs:92+,200`, `sqrtm_triu.rs:3,14,71`). `funm` additionally accepts a host closure `Func: Fn(&Complex<T::Real>) -> Complex<T::Real> + Send + Sync` (`rstsr-linalg-traits/src/blas_impl/funm.rs:56`; docs `:1-18`, the Parlett recurrence over the complex triangular form). So the route is: (1) find/implement a Schur form (a device QR/QZ implementation, or a host-staged LAPACK-like algorithm using the CPU-side kernels — `Xpolar`, CUDA 13.2+, does not give Schur); (2) implement a Sylvester solver for `sqrtm`; (3) port the host triangular kernels or stage them; (4) decide how `funm`'s closure is evaluated (the eigenvalues are available after Schur, so the scalar function can be evaluated on the host and passed as values, but the public API's closure signature must still be honored). This is a research-scale blocker, not a missing binding.

**Not Schur-based (correcting a common shorthand).** Older campaign notes sometimes label all 11 matrix functions "Schur-based". Only `logm`, `sqrtm`, `fractional_matrix_power` and `funm` need Schur; `expm` and the six trig/hyperbolic functions are reachable without it. This matters for planning: 7 of the 15 linalg entries (the `expm` family) do not wait on the Schur blocker, and the other 3 non-blocked entries (`eig`, `eigvals`, `lstsq`) are independent of it too.

**Alternative SVD routes (not needed now).** `Xgesvdp` / `Xgesvdr` are available (ungated in cudarc) and `Xgesvd` is the generic form of the already-used `GESVD`; they do not remove the `gelsd` blocker for `lstsq` (the rank-revealing behavior still has to be composed), and `Xgesvdr` is randomized/approximate, unsuitable for exact parity.

**Dtype coverage.** CUDA linalg entries are bounded on `CudaBlasFloat` (f32/f64/Complex<f32>/Complex<f64>) and OpenBLAS's `LapackDriverAPI` is implemented for exactly the same four scalars (`crates-device/rstsr-openblas/src/driver_impl/mod.rs:18-21`), even though `BlasFloat` also includes f16/bf16 (`rstsr-blas-traits/src/blas_scalar.rs:56-61`). So the linalg dtype coverage matches on the four types; new entries should keep the `CudaBlasFloat` bound for consistency.

---

## 4. `sci`: an OpenBLAS-only optional feature

- `rstsr-openblas` has an optional `sci = ["dep:rstsr-sci-traits"]` feature (`crates-device/rstsr-openblas/Cargo.toml:39`) and gates `#[cfg(feature = "sci")] pub mod sci_auto_impl;` (`crates-device/rstsr-openblas/src/lib.rs:17-18`). It is **not** in `data/trait-diff.md` because the census built OpenBLAS without it.
- The impls are in `crates-device/rstsr-openblas/src/sci_auto_impl/`: `CDistAPI` (pairwise distance metrics, `distance_auto_impl.rs:8,53,83`, implemented for `DeviceRayonAutoImpl` = OpenBLAS, `Raw = Vec<T>`, rayon pool) and `LebedevRuleAPI` (`integrate_auto_impl.rs:4`, which is just `lebedev_make_angular_grid` on the host plus `asarray`).
- `rstsr-sci-traits` has two modules: `distance` (`CDistAPI`, `MetricDistAPI`, `MetricDistWeightedAPI`) and `integrate` (`LebedevRuleAPI`), see `rstsr-sci-traits/src/lib.rs:10-11`.
- **CUDA status:** `crates-device/rstsr-cuda` has no `sci` feature, no `rstsr-sci-traits` dependency and no `sci` code (grep empty). The facade's `sci` feature lists only `rstsr-openblas`, `rstsr-mkl`, `rstsr-blis`, `rstsr-aocl`, `rstsr-kml`, `rstsr-accelerate` (`rstsr/Cargo.toml:101-108`), so `rstsr` never forwards `sci` to `rstsr-cuda`.
- **Assessment:** optional, out of the 81. If wanted: `LebedevRuleAPI` is trivial on CUDA (host grid + upload, S); `CDistAPI` is a real kernel family (M–L) with several metric/precision variants. Recommend P2/on-demand unless a user asks for pairwise distances; not part of the parity baseline (the BLAS default feature set does not include it).

---

## 5. E-class pointer list (dtype/form gaps inside shared traits; not in the 81)

These traits are common to both devices, so they do not appear in the trait diff, but the CUDA implementation is narrower than OpenBLAS's in observable ways. Another tracker should own the detail; pointers found while verifying the gap list:

- **Elementwise dtype coverage.** CUDA dispatches kernels through capability traits in `crates-device/rstsr-cuda/src/dtype.rs`: `CudaArith` (`:60-69`: integers, f32/f64, complex; **no f16/bf16**), `CudaTranscend` (`:79-85`: f32/f64/c32/c64; integers are not widened to float, documented divergence at `:79-81`), `CudaCmp` (`:87-96`: ordered types + f16/bf16, no complex), `CudaQuery` (`:98-103`: floats/half/complex). `half::f16` does implement `Add` (`half-2.7.1/src/binary16.rs:1010`), and the rayon elementwise impls are generic over the Rust operator traits (`op_binary_arithmetic.rs` tables map `OpAddAPI`→`Add`, etc.; the macro parameter `Op` at `:22,60` expands to that operator), so half/bf16 arithmetic is a concrete dtype gap on CUDA even though storage/creation/comparison/NaN-query for half work. i128/u128 have no `CudaDType` impl and are storage-only on CUDA (`dtype.rs:16-18`, `creation.rs:23`), so their arithmetic/bitwise ops are unavailable too; integer transcendental widening is refused on CUDA but present on CPU (documented at `dtype.rs:79-81`).
- **Cumulative scans.** CUDA `OpCumSumAPI`/`OpCumProdAPI` require `CudaReal` (`scan_ops.rs:79-108`), so complex cumsum/cumprod are unavailable; CPU accepts `Clone + Zero + Add` / `One + Mul` (`feature_rayon/auto_impl/reduction.rs:935-968`).
- **`eigh` driver options.** CUDA refuses `driver = "ev"` / `"gv"` (only `evd`/`gvd`, `crates-device/rstsr-cuda/src/linalg/ref_impl_blas.rs:160-163,190-193`), while the CPU path accepts all four (`rstsr-linalg-traits/src/ref_impl_blas.rs:128-155`). `subset_by_index` / `subset_by_value` are refused identically on both (`ref_impl_blas.rs:154-156`, `:184-186`; `traits_def.rs:352-359`), so those are **not** CUDA gaps.
- **`svd` driver/default.** CUDA defaults to `gesvd` and refuses `gesdd` (`ref_impl_blas.rs:698-706`), while CPU defaults to `gesdd` (`rstsr-linalg-traits/src/ref_impl_blas.rs:2027`). The user-facing `SVDAPI` takes no driver argument (the `driver` field lives on `SVDArgs_`, `traits_def.rs:730-739`, used by lower-level `pinv`/`matrix_rank`/tests), so this is an internal-route/numerics difference, not a missing entry. Note `eigh`'s `driver` is likewise an `EighArgs`-level option.
- **Complex reductions.** CUDA's complex folds cover `sum`/`prod`/`mean`/`l2_norm`/`var`/`std`, while `min`/`max`/`all`/`any`/`count_nonzero` and the arg rows stay real/integer; norms on complex input reduce into the real part (`lib.rs:73-76`).
- **`OpAllCloseAPI::allclose_axes`** is `unimplemented!()` on both CPU and CUDA (`rstsr-core/src/feature_rayon/auto_impl/reduction.rs:871-880`; `reduce_ops.rs:48-52`); not a CUDA gap.
- **Shift convention.** CUDA masks shift counts to the operand width (`ops_binary_extra.rs:115-118`), documented as a divergence from Rust's debug overflow panic; `OpExtShl`/`OpExtShr` (missing) have their own CPU rules: `ext_shl` yields 0 when the shift count >= bit width, `ext_shr` saturates the count to `bits - 1` (`op_ternary_common.rs:245-246`). Any implementation of the ext traits must reuse those rules, not the plain shift kernel's masking.

---

## 6. Prioritized gap list

Sizes are rough: **S** ≈ under half a day, **M** ≈ 0.5–2 days, **L** ≈ 2–5 days, **XL** > a week, including entry/builder/test wiring per the crate's existing patterns. "User impact" is measured by the ordinary calls that fail to compile/run on CUDA today.

### Cheap wins (S each; one small PR; `P0`)

| # | trait(s) | what it unblocks | CUDA change | notes |
|---|---|---|---|---|
| 1 | `OpNegAPI` | `-a`, `rt::neg`, `.neg()` for signed ints, floats, complex | `operators.rs`, next to `OpExtNegAPI` (`:702-725`); mirror with `unary_launch`/`unary_launch_inplace` (`"(-b[ib])"`) and a `Neg`-capable bound; `OpNotAPI` (`:729-750`) is the other template | `rt::ext_neg` already works; only the Rust operator / `neg` plain form is missing. Add a core/entry test next to unary ops. |
| 2 | `OpExtBitAndAPI`, `OpExtBitOrAPI`, `OpExtBitXorAPI`, `OpExtShlAPI`, `OpExtShrAPI` | `ext_bitand`, `ext_bitor`, `ext_bitxor`, `ext_shl`, `ext_shr` (mixed-dtype bitwise/shift) | `kernels/ops_binary_extra.rs`, after the ext-arith macro (`:476`); reuse `impl_ext_arith_cuda!` shape with `DTypePromoteAPI`, `CudaBitwise` for the first three; `CudaInt` + width rules for the shifts | Promotion table must be `TA::Res`; shift rules as in `op_ternary_common.rs:245-246` (shl out-of-range → 0; shr count clamped); test against BLAS on mixed dtypes. |
| 3 | `OpLConsumeRemAPI`, `OpRConsumeRemAPI`, `OpRConsumeShlAPI`, `OpRConsumeShrAPI` | owned/consuming `%` (`a % b`, `a % x`), scalar-left `%`, `1 << a`, `1 >> a` | `kernels/ops_binary_extra.rs`, after `:398`; `OpLConsumeRemAPI` reuses the assign/LConsume rem expression (`exprs::rem`), `OpRConsumeRemAPI` mirrors `impl_rconsume_arith_cuda!` with the rem expression, `RConsumeShl/Shr` mirror `impl_rconsume_int_cuda!` plus the shift expression with operand roles swapped | Borrowed `&a % &b`, `1 % &a`, `1 << &a` already work; make the consuming set complete so ownership does not change whether code compiles. |
| 4 | `DeviceNumAPI`, `DeviceComplexFloatAPI` | generic code bounded on the combined device traits; parity with CPU/OpenBLAS marker impls | `device.rs` (impl blocks mirroring `crates-device/rstsr-openblas/src/device.rs:120,128` and `rstsr-core/src/device_cpu_serial/device.rs:89,97`) | Zero runtime code; currently only used as `BlasDriverBaseAPI` supertraits, and CUDA intentionally does not implement the BLAS driver tier, so impact is low today. |

Also cheap-moderate (S–M) and worth doing with the above if the campaign wants Array API completeness: `OpCumSumDtypeAPI`/`OpCumProdDtypeAPI` (extend the scan kernel to cast input to `TOut` and accumulate in `TOut`; `scan_ops.rs` has the kernel structure), `OpUnraveledArgMaxAPI`/`OpUnraveledArgMinAPI` (multi-index arg output; current raveled arg kernel is the base), and `OpPackTriAPI`/`OpUnpackTriAPI` (triangular index math + gather/scatter; `tri_zero` is the layout precedent).

### P0 — do first

1. **Cheap wins 1–4 above** (total about one day; removes the most surprising "why doesn't `-a` compile?" holes).
2. **`eig` + `eigvals` (standard form) via `Xgeev`** — the user's stated important linalg feature (2026-12-09 R1: "eig/eigvals is actually important, but deferred to future"). The route exists (§3.2) and needs no new algorithm. Start with `eigvals` (no eigenvector conventions), then `eig` with right/left vector parity checks against GEEV. Decide and record the generalized-form scope question before promising `eig((a, b))`. Size M (`eigvals`) + L (`eig`).

### P1 — Array API standard blockers and reachable linalg

3. **Advanced indexing/masking family** — `OpNonzeroAPI` first (shared prerequisite; count + coordinate fill in row-major order; deterministic compaction), then `DeviceMaskIndexAPI` (`mask_fill` is a where-like scatter; `mask_select` is compaction over `OpNonzeroAPI`), `DeviceArrayIndexAPI` (multi-axis broadcast gather; index arrays live on device; no duplicate hazard), and `DeviceArrayIndexAssignAPI` / `DeviceTakeAlongAxisAPI` / `DevicePutAlongAxisAPI` (device index buffers; range checks and duplicate/last-write-wins policy need a decision: the existing `index_put` refuses duplicates on the host, while `array_index_assign` documents last-write-wins visit order — either serialize or enforce a documented policy). Unblocks Array API "Y" entries `array_index`, `array_index_assign`, `mask_select`, `mask_fill`, `take_along_axis` (`array_api_standard.md:186-201`). Sizes: `OpNonzeroAPI` M; mask/array/take/put M each.
4. **`OpCumSumDtypeAPI` / `OpCumProdDtypeAPI`** — Array API "Y" `cumulative_sum_with_dtype` / `cumulative_prod_with_dtype`; extend `scan_ops.rs` for `T -> TOut`. S–M.
5. **`OpUnraveledArgMaxAPI` / `OpUnraveledArgMinAPI`** — small; currently raveled only; output layout rule is the main subtlety (`tensor/reduction.rs:2185-2251`, `arg_ops.rs:24-30`). S–M.
6. **`OpPackTriAPI` / `OpUnpackTriAPI`** — exported triangular pack/unpack (`tensor/operators/op_tri.rs`); no Array API requirement and no internal caller, but small enough to fold into the same pass. S–M.
7. **`expm` + `cosm`/`sinm`/`tanm`/`coshm`/`sinhm`/`tanhm`** — unblocks 7 of the 15 linalg entries without Schur; route in §3.3 (port `matfun` expm kernel / seam refactor; complex support required). M–L for `expm`, S each for the six.
8. **`lstsq`** — compose over the existing SVD/rank/matmul pattern (`ref_impl_pinv_f`); high SciPy/NumPy surface value; M–L.

### P2 — heavy, blocked, or optional

9. **`OpSortAPI`, `OpArgSortAPI`, `OpSearchSortedAPI`, `OpUniqueAPI`, `OpIsinAPI`** — Array API "Y" sorting/search/set surface (set functions depend on the sort/compaction work); a GPU sort is its own kernel family and no internal code calls it (`lib.rs:65-66`). `searchsorted` is independent (binary search over a sorted input) and M; sort/argsort M–L; unique/isin L.
10. **`schur`, `logm`, `sqrtm`, `fractional_matrix_power`, `funm`** — blocked on a complex Schur form (no cuSOLVER GEES/GEHRD/TRSYL); Schur is L–XL research, the four depend on it (and `sqrtm` on a Sylvester solver, plus host-buffer triangular kernels / the `funm` closure design). Revisit only after the reachable linalg set lands, or if a user requires them.
11. **Generalized `eig`/`eigvals` (`b`, GGEV)** — no cuSOLVER GGEV; needs a QZ implementation; record as a deliberate limitation when standard-form `eig` lands.
12. **`sci`** — optional OpenBLAS feature, outside the 81; `LebedevRuleAPI` trivial (S), `CDistAPI` M–L. Only on demand.
13. **GEMV fast path** — optional performance work (cuBLAS `gemv_v2`); `matmul` matrix-vector already works on CUDA.

**Dependency sketch.**

```
OpNonzeroAPI ──┬─> DeviceMaskIndexAPI ──> mask_select / mask_fill / mask_assign
               ├─> DeviceArrayIndexAPI ──> array_index (int arrays, bool masks)
               └─> DeviceArrayIndexAssignAPI ──> array_index_assign / mask_assign
DeviceTakeAlongAxisAPI, DevicePutAlongAxisAPI (independent; put shares the scatter policy)
expm port ──┬─> cosm, sinm, coshm, sinhm
            └─> tanm, tanhm (also need GESV, already present)
lstsq (independent; uses existing SVD + pinv-style host rank)
Xgeev ──> eigvals -> eig (standard); generalized needs a separate QZ decision
schur (new algorithm) ──┬─> logm
                        ├─> fractional_matrix_power
                        ├─> funm
                        └─> sqrtm (also needs TRSYL)
sort/argsort ──> unique_* ; isin can share the sort/dedup machinery; searchsorted independent
```

---

## 7. Declared vs silent gaps in the CUDA crate's own docs

`crates-device/rstsr-cuda/src/lib.rs:59-79` ("Absent, and why") names 13 of the 27 core gaps: `take_along_axis`/`put_along_axis`, `mask_select`, `sort`/`argsort`/`unique`/`searchsorted`/`isin`, `nonzero`, `cumsum`/`cumprod` `_dtype`, `unraveled_arg*` — plus the 15 linalg entries under "`rt::linalg` surface beyond the twenty-three entries". It does **not** mention the other 14 core gaps and both aliases:

`DeviceArrayIndexAPI`, `DeviceArrayIndexAssignAPI`, `OpNegAPI`, `OpExtBitAndAPI`, `OpExtBitOrAPI`, `OpExtBitXorAPI`, `OpExtShlAPI`, `OpExtShrAPI`, `OpLConsumeRemAPI`, `OpRConsumeRemAPI`, `OpRConsumeShlAPI`, `OpRConsumeShrAPI`, `OpPackTriAPI`, `OpUnpackTriAPI`, `DeviceNumAPI`, `DeviceComplexFloatAPI`.

Also partial: `mask_fill` is not named in the lib.rs bullet (the `adv_index_ops.rs:34-36` module doc does name both `mask_select`/`mask_fill`), and `array_index`/`array_index_assign` are not mentioned anywhere in the "Absent" list even though they are Array API "Y" entries. The new tracker should record these as known compile-time gaps, not leave them to be rediscovered by the next compile probe. (Stale statements in *older* artifacts are catalogued in `01-existing-trackers.md` and are not repeated here.)

---

## 8. Verification notes and evidence index

**Counts / lists.**

- `data/trait-diff.md`: 81 OpenBLAS-only, 14 CUDA-only; exact partition in §2 sums to 81 (`27 + 15 + 2 + 26 + 2 + 9`).
- `rstsr-linalg-traits/src/traits_def.rs` `LinalgAPI` vocabulary: 38 entries. CUDA `func_impl`: 23 impls; missing 15 = `{Cosm, Coshm, Eig, Eigvals, Expm, FractionalMatrixPower, Funm, Logm, Lstsq, Schur, Sinm, Sinhm, Sqrtm, Tanm, Tanhm}API`.
- CUDA source grep over `crates-device/rstsr-cuda/src/**/*.rs` for all 44 gap names: no impl; comment-only hits for `OpUnraveledArg{Min,Max}API` (`reduce_ops.rs:48-50`, `arg_ops.rs:24-30`).

**Key files/lines for routes.**

- CUDA crate self-description and absence list: `crates-device/rstsr-cuda/src/lib.rs:44-79`, linalg failure/poison contract at `:112-119`.
- CUDA X-API machinery: `cusolver_wrap/x_routine.rs:23-54` (`Params`, `XWorkspace`), `cusolver_wrap/x_symbol.rs:1-27,184-260` (dlsym pattern, availability probes), `driver_impl/cusolver/eigh/xsygvd.rs:1-40` (generic 64-bit route + typed fallback), `cusolver_wrap/gate.rs` (version/route gating).
- cudarc 0.19.10: `cusolver/sys/mod.rs:5114` (`Xgeev`) and `:5131` (`Xgeev_bufferSize`), both gated on 12.6+; `:5179` (`Xgesvd`), `:5291` (`Xgesvdp`), `:5323` (`Xgesvdr`), `:5540` (`Xpolar`, `cuda-13020`+); no `gees`/`ggev`/`gelsd`/`gesdd`/`trsyl`/`gehrd` declarations.
- Installed cuSOLVER headers: `/usr/local/cuda/include/cusolverDn.h:4786,4807` (`Xgeev_bufferSize`, `Xgeev`); `/usr/local/cuda-12.8/include/cusolverDn.h:4752,4773`.
- CUDA Library Samples: `~/Git-Others/CUDALibrarySamples/cuSOLVER/Xgeev/README.md`, `CMakeLists.txt:64` ("Xgeev was added in CUDA 12.6.0") and `cusolver_Xgeev_example{1,2,3}.cu` (real/complex/mixed real-complex dtype combinations; real VR paired-column convention in `example1` `:179-199`, `example2` `:40-135`; `jobvl=NOVECTOR` in all three).
- BLAS linalg entries and matfun: `rstsr-linalg-traits/src/blas_impl/{eig,eigvals,schur,lstsq,expm,logm,sqrtm,fractional_matrix_power,funm,cosm,sinm,tanm,coshm,sinhm,tanhm}.rs`; `ref_impl_blas.rs:383-460` (`ref_impl_eig_nd_f`), `:611-640` (`ref_impl_schur_simple_f`), `:1265-1290` (`ref_impl_matfun_stack_f`), `:1373-1465` (`sqrtm`/`logm`/`fmp`/`funm`), `:1488-1530` (`expm`), `:1613-1625` (`tanm`/`tanhm` GESV solve), `:1654-1790` (`trig stack` and six entries), `:2013-2045` (`svd` gesdd default `:2027`), `:2053-2066` (`GELSD` lstsq).
- matfun internals: `rstsr-blas-traits/src/matfun/expm.rs:465-473` (`expm_kernel` bounds), `:415-425` (`solve_uv` via `GESV`), `matfun/mod.rs:54-69` (`trsyl_block` + `TRSYL`), `matfun/mod.rs:99-110` (`matmul_tight` host `Vec`), `:51-52` doc of TRSYL use; `matfun/sqrtm.rs:92,200`, `matfun/sqrtm_triu.rs:3,14,71`.
- BLAS driver tier: `rstsr-blas-traits/src/trait_def.rs:14,32-34,89-98,101-133`; `rstsr-blas-traits/src/lapack_eig/{geev,ggev,gees,trsyl}.rs`; `lapack_lstsq/gelsd.rs`; `lapack_svd/{gesvd,gesdd}.rs`; `blas2/gemv.rs`; `blas3/syhemm.rs`; BLAS GEMV fast path `rstsr-blas-traits/device_impl/matmul_impl.rs:285-395`; OpenBLAS driver impl dtypes `crates-device/rstsr-openblas/src/driver_impl/mod.rs:13-21`.
- CUDA pinv template: `crates-device/rstsr-cuda/src/linalg/ref_impl_blas.rs:715-755` (GESVD + host rank via `d2h_full` + `matmul_f`); CUDA svd seam `:684-706`; CUDA ref impls of eigh/lstsq/svd entries in `crates-device/rstsr-cuda/src/linalg/func_impl/`.
- Core gap surfaces: `rstsr-core/src/tensor/array_indexing.rs:841,1113`; `tensor/adv_indexing.rs:687,912,1240,1515`; `tensor/nonzero.rs:147`; `tensor/sorting.rs:163,357`; `tensor/searching.rs:186`; `tensor/set.rs:314,876`; `tensor/reduction.rs:1916,1932,2230-2251`; `tensor/operators/op_unary_arithmetic.rs:93,128`; `tensor/operators/op_binary_arithmetic.rs:357-367`; `tensor/operators/op_tri.rs:209-264`; `tensor/operators/op_binary_common.rs` (ext tables).
- Core CPU/OpenBLAS impls: `rstsr-core/src/feature_rayon/auto_impl/{adv_indexing,array_indexing,nonzero,sorting,set,searching,op_binary_arithmetic,op_ternary_common,op_tri,reduction,take_along_axis}.rs`; `op_ternary_common.rs:90-92,245-246`; `op_binary_arithmetic.rs:51,89,93-94,123`; `device_cpu_serial/adv_indexing.rs:22`; OpenBLAS `rayon_auto_impl/mod.rs` symlinks and `linalg_auto_impl/` entry files.
- `sci`: `crates-device/rstsr-openblas/Cargo.toml:39`; `src/lib.rs:17-18`; `src/sci_auto_impl/{distance_auto_impl,integrate_auto_impl}.rs`; `rstsr-sci-traits/src/{distance/traits.rs:3,distance/metric.rs:9,49,integrate/lebedev.rs:112}`; `rstsr/Cargo.toml:101-108`; CUDA `Cargo.toml`/`src/lib.rs` have no `sci`.
- Array API status rows: `rstsr/src/docs/array_api_standard.md:31` (`-`), `:186-201` (indexing), `:260-288` (searching/set/sorting), `:300+` (statistical incl. cumulative `_with_dtype`); `:350` footnote 3 (`-`/`neg` vs `ext_neg`).

**Commands used (read-only; representative).**

```bash
# count partition + verify group coverage
python3 - <<'EOF'  # parse data/trait-diff.md; assert 81 names partition into groups; check CUDA source grep
...
EOF
# CUDA impl check
grep -rn "\bOpNegAPI\b" crates-device/rstsr-cuda/src            # empty
grep -rn "\bOpUnraveledArgMinAPI\b" crates-device/rstsr-cuda/src # comment only (reduce_ops.rs:48, arg_ops.rs:24)
# linalg vocabulary vs CUDA impls
python3 - <<'EOF'  # parse traits_def.rs vocabulary (38) and func_impl impls (23) -> missing 15
...
EOF
# cuSOLVER declarations and gates
grep -n "Xgeev\|Xgesvdp\|Xpolar\|gels\|gees\|ggev\|gesdd\|trsyl" \
  /home/a/.cargo/registry/src/rsproxy.cn-0dccff568467c15b/cudarc-0.19.10/src/cusolver/sys/mod.rs
grep -n "cusolverDnXgeev\|cusolverDnXgels\|cusolverDnXgesvdj" /usr/local/cuda/include/cusolverDn.h
# CUDA source facts
grep -rn "impl.*OpCumSumAPI\|impl.*OpCumProdAPI" crates-device/rstsr-cuda/src/scan_ops.rs
sed -n '30,38p' crates-device/rstsr-cuda/src/adv_index_ops.rs
```

**What was not done.** No `cargo build`/`test`, no CUDA compile or hardware run, no edits to `rstsr/`, no network. The `Xgeev` route is established from the bindings, installed headers/libraries and NVIDIA's sample code, not from an rstsr implementation; the parity questions in §3.2 must be answered by the implementation tests. Only this file was written (in `findings/`).

# CUDA ↔ OpenBLAS parity

Pinned: `rstsr` `261021/cuda` @ `d042e27` (plus the S1 fix in the working tree); reference `origin/main` @ `57e07ba`.
Reference device: `DeviceOpenBLAS`, default features (`linalg`, `openmp`), built from the
same checkout (so it includes `SchurAPI` and the SciPy matrix functions from #177).

Two views:

- **§1 user-facing capabilities** — what a caller can write, with the CUDA restriction that
  matters.
- **§2 device-trait inventory** — the machine-checked `impl` lists, grouped. Full raw data:
  [`data/trait-diff.md`](data/trait-diff.md), `data/trait-impls-*.txt`.

Legend: ✅ present and usable; ⚠️ present with a restriction; ❌ absent (compile error or
runtime `UnImplemented`); n/a no OpenBLAS counterpart.

## 0. Headline numbers

| item | OpenBLAS | CUDA |
|---|---|---|
| unique trait names implemented for the device type | 272 (247 excluding std/auto) | 171 (143 excluding std/auto) |
| implemented by both | — | **141** |
| OpenBLAS-only | **106** | — |
| CUDA-only | — | **2** (`CudaSyncAPI`, `DeviceExtTensordotAPI`) |

The 106 OpenBLAS-only traits split into 13 CPU-only/impossible-or-alias, 26 BLAS/LAPACK driver
traits, 38 linalg algorithms, and 29 core operation traits. The first group is mostly not a
gap (11 host-closure/threading traits); the two combination aliases are cheap to add or
blocked on `tril`. The other three groups are the scope of the port.

## 1. User-facing capability table

The OpenBLAS column is the reference (all core functions plus `linalg`). The CUDA column is
what compiles and runs on `DeviceCuda` today; "⚠️" is defined in the note.

### Creation and manipulation

| capability | OpenBLAS | CUDA | CUDA note |
|---|---|---|---|
| `empty`, `zeros`, `ones`, `full`, `uninit` | ✅ | ✅ | kernel fill for every supported dtype, complex included |
| `from_vec`, `from_scalar`, `to_vec`, `to_scalar` | ✅ | ✅ | host readback synchronizes; `to_vec` is 1-D only, as on CPU |
| `arange` | ✅ | ✅ | same NumPy `_calc_length` semantics; int/float/half paths tested |
| `linspace` | ✅ | ✅ | CUDA matches NumPy; the CPU reference under the repo's `-fp-contract=fast` fuses and differs by ulps, so the test compares within 4 eps (B5 fixed) |
| `eye` | ✅ | ✅ | |
| `tril`, `triu` | ✅ | ❌ | `DeviceCreationTriAPI` absent; `rt::tril` fails to compile |
| `meshgrid`, `diag`, `atleast_nd`, `concat`, `stack` | ✅ | ✅ | composed from implemented primitives; not directly exercised on CUDA |
| `reshape`, `transpose`, `permute`, `broadcast`, `slice`, `flip`, `expand_dims` | ✅ | ✅ | layout-only, device-independent |
| `copy`, `to_contig`, `assign` | ✅ | ✅ | |
| `astype` / cast | ✅ | ⚠️ | float→int follows the C conversion, not Rust's saturating `as`; documented |

### Elementwise

| capability | OpenBLAS | CUDA | CUDA note |
|---|---|---|---|
| `+ - * /` same dtype | ✅ | ✅ | one IEEE op per element; integer div-by-zero yields 0 (NumPy), CPU panics — documented |
| unary `+` (`positive`) | ✅ | ✅ | `OpPositiveAPI` |
| unary `-` (`neg`) | ✅ | ❌ | **`OpNegAPI` is not implemented**; `-a` fails to compile even though `ext_neg` exists. Not in the crate's absent list |
| `abs`, `sign`, `sqrt`, `exp`, `ln`, `log*`, trig, hyperbolic | ✅ | ⚠️ | `f32`/`f64`/`c32`/`c64` only; integer inputs are not widened (CPU widens) |
| `floor`, `ceil`, `round`, `trunc`, `fract` | ✅ | ⚠️ | float-only; integer inputs do not get the CPU's identity/widen path |
| comparisons `== != < <= > >=` | ✅ | ⚠️ | ordering excludes complex (no ordering); equality includes complex |
| `where`, `clip` | ✅ | ⚠️ | same-dtype only; CPU promotes scalar/mixed operands |
| `maximum`, `minimum`, `pow`, `atan2` | ✅ | ⚠️ | same-dtype only; CPU promotes |
| `isclose` | ❌ (CPU-only) | ❌ | trait only on `DeviceCpuSerial`; not a CUDA-vs-OpenBLAS gap |
| `isnan`, `isinf`, `isfinite` | ✅ | ✅ | half through float, and complex |
| bitwise `& | ^ << >> ~` | ✅ | ⚠️ | integer types; no `ext_bit*`; `a <<= b` works, but compound `%=` and scalar-on-left shifts (`1 << a`) are absent |
| logical `and`, `or`, `not`, `xor` | ✅ | ✅ | |
| `%` | ✅ | ✅ | NumPy sign-fixing remainder; div-by-zero 0 vs CPU panic, documented |
| `ext_add/sub/mul/div/neg` (mixed dtype) | ✅ | ✅ | follows the CPU promotion table |
| `ext_bitand/or/xor`, `ext_shl/shr` | ✅ | ❌ | `OpExtBit*`/`OpExtShl/Shr` absent |
| `mapv`, `Op_Mut*` closure ops | ✅ | ❌ | host closures cannot cross into a kernel; deliberate |

### Reductions

| capability | OpenBLAS | CUDA | CUDA note |
|---|---|---|---|
| `sum`, `prod`, `mean` | ✅ | ⚠️ | dtype bounds in `CudaArith`; no complex. **Axes limitation below** |
| `min`, `max` | ✅ | ⚠️ | NaN-propagating, empty raises; **axes limitation** |
| `all`, `any` | ✅ | ✅ | |
| `count_nonzero` | ✅ | ✅ | real dtypes only |
| `l2_norm` | ✅ | ⚠️ | real dtypes only; **axes limitation** |
| `sum_dtype`, `prod_dtype`, `mean_dtype` | ✅ | ✅ | `f32→f64`, `i32→f64` accumulators |
| `var`, `std`, `var_dtype`, `std_dtype` | ✅ | ⚠️ | real dtypes; one-pass `Σx²/n − (Σx/n)²`; **axes limitation**. API signature changed (see S3) |
| `argmin`, `argmax`, `nanargmin`, `nanargmax` | ✅ | ⚠️ | raveled; all + axes; **axes limitation** |
| `unraveled_argmin`, `unraveled_argmax` | ✅ | ❌ | deferred by name in the crate |
| `cumsum`, `cumprod` | ✅ | ⚠️ | real dtypes; no `_dtype` variants |
| `cumsum_dtype`, `cumprod_dtype` | ✅ | ❌ | |
| `allclose` | ✅ | ❌ | `OpAllCloseAPI` absent; the crate justifies it by `allclose_axes` being unimplemented on CPU, but plain `allclose` is available on CPU/OpenBLAS |
| `reduce_custom` | ✅ | ❌ | host closure; impossible by design |

> **Known reduction-geometry limitation (B4, deferred by owner).** The reduction planner
> requires the *output* part of the layout to be one row-major run in shape order. For a
> C-contiguous `[2, 3, 4]` tensor, `sum_axes(1)` leaves output shape `[2, 4]`, strides `[12, 1]`; `output_step`
> returns `None` and the call fails with
> `UnImplemented("cuda reduce: output part is not a row-major run in shape order ...")`
> (`kernels/reduce_plan.rs:315`). The same applies to `mean`, `prod`, `min`, `max`, `var`,
> `std`, `argmax`, and to `[0, 2]` (contracted part not one block, `reduce_plan.rs:270`).
> Confirmed on hardware:
>
> ```
> sum axes [0]    -> ok shape [3, 4]
> sum axes [1]    -> ERR output part is not a row-major run (shape [2, 4], strides [12, 1])
> sum axes [2]    -> ok shape [2, 3]
> sum axes [0, 2] -> ERR contracted part is not one contiguous block
> sum axes [1, 2] -> ok shape [2]
> ```
>
> Trailing-axis and leading-axis reductions work; a middle axis does not. The crate docs
> say "sum/... (+ dtype variants) ... (raveled, all + axes)" and the absent list does not
> mention this. The `[0, 2]` refusal is pinned by a unit test; the middle-axis refusal is
> not. Implementation is deferred out of this PR (owner decision, 2026-11-29); the limitation
> must still be listed in the PR body / crate absent list and pinned by a test.

### Linear algebra

| capability | OpenBLAS | CUDA | CUDA note |
|---|---|---|---|
| `matmul`, `matmul_uninit`, `matmul_from`, `matmul_with_output` | ✅ | ✅ | all ranks/batch forms; cuBLASLt → `cublasGemmEx` → classic cuBLAS → tiled → naive chain; `f32/f64/c32/c64/f16/bf16` on cuBLAS; other dtypes on the naive kernel; integer overflow wraps (CPU panics in debug) |
| `vecdot` | ✅ | ✅ | cuBLAS dot |
| `outer` | ✅ | ✅ | |
| `cross` | ✅ | ✅ | |
| `tensordot` | ✅ | ⚠️ | cuTENSOR engine only, no fallback: `libcutensor` must be loadable or the call declines by name. Fresh output follows the device default order (S1 fixed in the working tree); docs still say "view-only tier" (stale; S9) |
| `einsum` | ✅ via `rt::tblis` (feature `tblis`, TBLIS library) | ✅ via `rt::cuda` (CUDA ≥ 12, `libcutensor`) | namespace-specific on both; CUDA has no fallback. Fresh output and intermediates follow the device default order (S1 fixed in the working tree) |
| `ext_tensordot` | ❌ | ✅ | CUDA-only mixed-dtype tensordot |
| BLAS drivers (`gemm`, `gemv`, `trsm`, `syhemm`, ...) | ✅ | ❌ | driver traits absent |
| LAPACK drivers (`getrf`, `getri`, `geqrf`, `gesv`, `gesvd`, `geev`, ...) | ✅ | ❌ | driver traits absent |
| `cholesky`, `solve`, `inv`, `det`, `lu`, `ldl`, `qr`, `svd`, `svdvals`, `eig`, `eigh`, `eigvals`, `eigvalsh`, `lstsq`, `schur`, `slogdet`, `matrix_rank`, `pinv` | ✅ | ❌ | all absent |
| `matrix_norm`, `vector_norm` | ✅ | ❌ | absent |
| `matrix_power`, `fractional_matrix_power` | ✅ | ❌ | absent |
| `expm`, `logm`, `sqrtm`, `sinm`, `cosm`, `tanm`, `sinhm`, `coshm`, `tanhm`, `funm` | ✅ | ❌ | absent |

> The linalg absence is **not** in the crate's "Absent, and why" list. The list stops at
> sort/take/mask/tril, so a reader can reasonably assume `rt::linalg` works. The PR body must
> state that the entire linalg tier beyond `matmul`/`vecdot`/`outer`/`cross`/`tensordot` is
> absent. Partial-but-honest is fine; silence is not.

### Indexing

| capability | OpenBLAS | CUDA | CUDA note |
|---|---|---|---|
| basic slicing, negative/stepped strides, broadcast views | ✅ | ✅ | layout-only |
| `index_select`, `index_put` | ✅ | ✅ | host index slices; tested |
| `array_index`, `array_index_assign` (fancy indexing) | ✅ | ❌ | `DeviceArrayIndexAPI`/`...AssignAPI` absent; **not in the absent list** |
| `mask_select`, `mask_fill` | ✅ | ❌ | `DeviceMaskIndexAPI` absent; the absent list mentions only `mask_select`, not `mask_fill` |
| `take_along_axis`, `put_along_axis` | ✅ | ❌ | documented as deliberate (device index buffer, no readback) |
| `nonzero` | ✅ | ❌ | documented as deliberate (compaction) |

### Sorting / set / triangle

| capability | OpenBLAS | CUDA | CUDA note |
|---|---|---|---|
| `sort`, `argsort` | ✅ | ❌ | documented as deliberate (no GPU sort yet) |
| `unique` | ✅ | ❌ | documented |
| `searchsorted`, `isin` | ✅ | ❌ | documented |
| `sort_custom` | ✅ | ❌ | host comparator; impossible |
| `pack_tri`, `pack_tril`, `pack_triu`, `unpack_tri`, ... | ✅ | ❌ | `OpPackTriAPI`/`OpUnpackTriAPI` absent; **not in the absent list** |

### Display, transfer, interop

| capability | OpenBLAS | CUDA | CUDA note |
|---|---|---|---|
| `Display`, `Debug`, `format`, `to_string` | ✅ | ✅ | staged D2H copy; the full tensor is materialized on the host |
| CPU serial ↔ CUDA `to_device` | ✅ | ✅ | |
| `DeviceFaer` ↔ CUDA `to_device` | ✅ (same CPU) | ✅ | the facade `faer` feature now enables `rstsr-cuda?/faer`; default-feature facade test covers both directions |
| pinned host memory (`DeviceCudaPinned`, `PinnedBuffer`) | n/a | ✅ | CUDA-only; uninitialized constructors (`new_f`, `with_flags_f`, `alloc_f`, `alloc`) are `unsafe`, while `zeros_f`/`full_f`/`from_vec_f` are the safe paths |
| streams, events, `synchronize`, cross-stream ordering | n/a | ✅ | CUDA-only; scalar-index ordering fixed in `d042e27` (S2) |
| runtime flags (`CudaRuntimeFlags`), per-call compute modes | n/a | ✅ | CUDA-only |
| CUDA graphs, memory pool/allocator config | n/a | ❌ | not implemented; also not in the PR scope |

### Exactness / dtype summary

| family | CUDA support |
|---|---|
| elementwise arithmetic | `bool` (logical), ints, floats, complex; **`f16`/`bf16` only compare/query/copy/fill and cuBLAS matmul** (no `CudaArith`) |
| transcendentals | `f32`, `f64`, `Complex<f32>`, `Complex<f64>`; integers are not widened |
| reductions | `CudaArith` types; `l2_norm`/`var`/`std`/`count_nonzero` real only; **no complex reductions**; `f16`/`bf16` not reducible |
| matmul | all dtypes; cuBLAS drivers for `f32/f64/c32/c64/f16/bf16`, naive kernel otherwise |
| casts | float→int C conversion (documented divergence) |
| `i128`/`u128` | no `CudaDType` (no portable CUDA C type); host round-trip paths only |
| layout | all fresh CUDA allocations, including cuTENSOR `einsum`/`tensordot` outputs and intermediates, follow the device default order (S1 fixed in the working tree) |
| exactness | elementwise bit-identical to CPU (single IEEE op); reductions deterministic but reordered; transcendentals differ; `linspace` CPU FMA caveat (B5; test now uses a 4-epsilon bound) |

## 2. Device-trait inventory

Generated by [`scripts/trait_inventory.py`](scripts/trait_inventory.py). The lists below are
the 106 traits OpenBLAS implements and CUDA does not. The 141 common traits are in
`data/trait-diff.md`; they cover creation, assignment, elementwise arithmetic/comparison,
reductions, matmul/vecdot/outer/cross/tensordot, `index_select`/`index_put`, format, transfer,
and the generic device API.

### 2.1 CPU-only mechanisms / combination aliases (13)

The first eleven are not parity gaps. The last two are **combination aliases** (supertrait
bundles) that external generic code may use as a bound; no rstsr function uses them. They are
cheap to add: `DeviceNumAPI`'s components are all present on CUDA, and `DeviceComplexFloatAPI`
is blocked only because it requires `DeviceCreationTriAPI` (i.e. `tril`).

| trait | why it is OpenBLAS-only |
|---|---|
| `DeviceRayonAPI` | CPU rayon thread pool; CUDA uses streams and its own launch geometry |
| `BlasThreadAPI` | CPU BLAS thread count |
| `DeviceNumAPI` | combination alias; all components present, so it can be added (no rstsr call site depends on it) |
| `DeviceComplexFloatAPI` | combination alias; requires `DeviceCreationTriAPI`, so it is blocked on `tril` |
| `OpReduceCustomAPI` | host closure reduction |
| `OpSortCustomAPI` | host comparator |
| `Op_MutA_API` | host closure |
| `Op_MutA_NumB_API` | host closure |
| `Op_MutA_RefB_API` | host closure |
| `Op_MutC_NumA_RefB_API` | host closure |
| `Op_MutC_RefA_NumB_API` | host closure |
| `Op_MutC_RefA_RefB_API` | host closure |
| `Op_MutD_RefA_RefB_RefC_API` | host closure |

### 2.2 BLAS / LAPACK driver layer (26)

All missing. These are the layer `rstsr-blas-traits` uses for the linalg tier; CUDA has no
BLAS/LAPACK-compatible driver abstraction. `matmul` has its own cuBLAS chain instead.

`BlasDriverAPI`, `BlasDriverBaseAPI`, `LapackDriverAPI`, `GEMMDriverAPI`, `GEMVDriverAPI`,
`TRSMDriverAPI`, `SYHEMMDriverAPI`, `POTRFDriverAPI`, `GETRFDriverAPI`, `GETRIDriverAPI`,
`GEQRFDriverAPI`, `ORGQRDriverAPI`, `GESVDriverAPI`, `GESVDDriverAPI`, `GESDDDriverAPI`,
`GELSDDriverAPI`, `GEEVDriverAPI`, `GGEVDriverAPI`, `GEESDriverAPI`, `SYEVDriverAPI`,
`SYEVDDriverAPI`, `SYGVDDriverAPI`, `SYGVDriverAPI`, `SYTRFDriverAPI`, `SYSVDriverAPI`,
`TRSYLDriverAPI`.

### 2.3 Linalg algorithms (38)

All missing. These are the user-facing `rt::linalg` functions.

`CholeskyAPI`, `ChoFactorAPI`, `ChoSolveAPI`, `DetAPI`, `InvAPI`, `LuAPI`,
`LuFactorAPI`, `LuSolveAPI`, `LdlAPI`, `QrAPI`, `SVDAPI`, `SVDvalsAPI`, `EigAPI`, `EighAPI`,
`EigvalsAPI`, `EigvalshAPI`, `LstsqAPI`, `SchurAPI`, `SLogDetAPI`, `MatrixNormAPI`,
`VectorNormAPI`, `MatrixRankAPI`, `PinvAPI`, `MatrixPowerAPI`, `FractionalMatrixPowerAPI`,
`SolveGeneralAPI`, `SolveSymmetricAPI`, `SolveTriangularAPI`, `ExpmAPI`, `LogmAPI`,
`SqrtmAPI`, `SinmAPI`, `CosmAPI`, `TanmAPI`, `SinhmAPI`, `CoshmAPI`, `TanhmAPI`, `FunmAPI`.

### 2.4 Core operations (29)

| trait | user-facing consequence / CUDA status |
|---|---|
| `OpNegAPI` | `-a` / `neg` / `neg_f` do not compile; `OpExtNegAPI` exists but is a different trait. **Missing** |
| `OpAllCloseAPI` | `allclose` / `allclose_f` do not compile. Missing (the `allclose_axes` justification is not the whole trait) |
| `DeviceArrayIndexAPI` | `array_index` absent. Missing |
| `DeviceArrayIndexAssignAPI` | `array_index_assign` absent. Missing |
| `DeviceMaskIndexAPI` | `mask_select` **and** `mask_fill` absent. Missing |
| `DeviceTakeAlongAxisAPI` | `take_along_axis` absent. Missing (deliberate) |
| `DevicePutAlongAxisAPI` | `put_along_axis` absent. Missing (deliberate) |
| `DeviceCreationTriAPI` | `tril`/`triu` absent. Missing |
| `OpSortAPI` | `sort` absent. Missing (deliberate) |
| `OpArgSortAPI` | `argsort` absent. Missing (deliberate) |
| `OpUniqueAPI` | `unique` absent. Missing (deliberate) |
| `OpSearchSortedAPI` | `searchsorted` absent. Missing (deliberate) |
| `OpIsinAPI` | `isin` absent. Missing (deliberate) |
| `OpNonzeroAPI` | `nonzero` absent. Missing (deliberate) |
| `OpPackTriAPI` | `pack_tri` family absent. Missing |
| `OpUnpackTriAPI` | `unpack_tri` family absent. Missing |
| `OpUnraveledArgMinAPI` | `unraveled_argmin` absent. Missing (deferred) |
| `OpUnraveledArgMaxAPI` | `unraveled_argmax` absent. Missing (deferred) |
| `OpCumSumDtypeAPI` | `cumsum_dtype` absent. Missing |
| `OpCumProdDtypeAPI` | `cumprod_dtype` absent. Missing |
| `OpExtBitAndAPI` | `ext_bitand` absent. Missing |
| `OpExtBitOrAPI` | `ext_bitor` absent. Missing |
| `OpExtBitXorAPI` | `ext_bitxor` absent. Missing |
| `OpExtShlAPI` | `ext_shl` absent. Missing |
| `OpExtShrAPI` | `ext_shr` absent. Missing |
| `OpLConsumeRemAPI` | `a %= b` absent (the add/sub/mul/div consume forms exist). Missing |
| `OpRConsumeRemAPI` | scalar-on-left `b % a` with an owned tensor absent. Missing |
| `OpRConsumeShlAPI` | scalar-on-left shift absent. Missing |
| `OpRConsumeShrAPI` | scalar-on-left shift absent. Missing |

The 141 common traits include `OpAddAPI`/`OpSubAPI`/`OpMulAPI`/`OpDivAPI`, the comparisons,
the float unaries, `where`, `clip`, `OpSumAPI`/`OpProdAPI`/`OpMeanAPI`/`OpMinAPI`/`OpMaxAPI`,
`OpAllAPI`/`OpAnyAPI`/`OpCountNonZeroAPI`, `OpVarAPI`/`OpStdAPI`, the arg reductions, the
scans, `DeviceMatMulAPI`, `DeviceVecdotAPI`, `DeviceOuterAPI`, `DeviceCrossAPI`,
`DeviceTensordotAPI`, `DeviceIndexSelectAPI`/`DeviceIndexPutAPI`, `DeviceCreation*API`, the
copy/assign traits, and the format/transfer traits.

### 2.5 CUDA-only traits and features (2 traits)

| item | what it adds |
|---|---|
| `CudaSyncAPI` | explicit `synchronize` and event-based ordering |
| `DeviceExtTensordotAPI` | mixed-dtype tensordot (cuTENSOR engine, cast to the promoted type) |

Non-trait CUDA-only surface: `DeviceCudaPinned`/`PinnedBuffer`, `CudaStreamObj`,
`CudaEvent`, `CudaRuntimeFlags`, matmul compute modes, `TensorCudaMatMulAPI`, the cuTENSOR
wrapper (`cutensor_wrap`), `rt::cuda::einsum`, launch tracing, and the `arch-matrix.sh`
helper. These have no OpenBLAS counterpart (OpenBLAS is a single CPU device).

## 3. Evidence

- Trait counts and lists: `data/trait-diff.md` (regenerate with `python3 scripts/trait_inventory.py`).
- Compile failures: `-a` → `DeviceCuda` does not implement `OpNegAPI<f64, f64, Vec<usize>>`;
  `allclose` → `OpAllCloseAPI` not implemented; `tril` → `DeviceCreationTriAPI` not
  implemented. `DeviceFaer -> DeviceCuda` now works through the facade's `faer` edge (B6
  fixed); a direct `rstsr-cuda` dependency still needs its own `faer` feature.
- Reduction geometry: hardware probe transcript in `PR-READINESS.md` §D1.
- The test suite and environment: `README.md`.

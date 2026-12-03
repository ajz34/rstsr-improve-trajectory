# Coverage: the rstsr linalg surface on cuSOLVER / cuBLAS

Bindings verified in cudarc 0.19.10 `src/cusolver/sys/mod.rs` and
`src/cublas/sys/mod.rs` (ungated unless noted); semantics from the NVIDIA
docs. "devInfo" = the routine reports through a **device-side** `int`
(§2.3 of DISCUSSION.md); what the entry does with it is the policy of
DISCUSSION §3.6 (no read-back by default; a poison kernel; an opt-in
check) — the driver tier never reads it back. Waves as in DISCUSSION §5.

Legend: ✓ direct binding · ~ composition of bindings · — no GPU route.

## Drivers (CUDA's own driver functions; the CPU `XxxDriverAPI` traits are the reference, not the contract)

| CPU driver trait (reference) | CPU routines | GPU binding | devInfo | notes |
|---|---|---|---|---|
| `TRSMDriverAPI` | `?trsm` (cblas) | `cublas{S,D,C,Z}trsm_v2`; `cublas{S,D,C,Z}trsmBatched` (pointer array) | none | BLAS: fully async; column-major by derivation (row-major factor → `OP_T`/rewrite, row-major rhs → role swap) |
| `POTRFDriverAPI` | `?potrf` | `cusolverDn{S,D,C,Z}potrf` + `_bufferSize`; `...potrfBatched`; `Xpotrf` + `_bufferSize` | 1 × i32 per slice | row-major slice → `uplo.flip()`, zero copy; workspace O(n²) (probe); `Batched` clobbers the other triangle (fine for `cholesky`, not for a consumed-input `cho_factor`; CuPy's `ndim > 2` path uses it) |
| `POTRIDriverAPI` (**new**) | `?potri` (**new on CPU**) | `cusolverDn{S,D,C,Z}potri` + `_bufferSize`; `{S,D}lauum` | 1 × i32 per slice | new driver on both devices (DISCUSSION Q4) |
| (cho_solve) | 2 × `?trsm` | 2 × `cublas trsm_v2` (or `cusolverDn{S,D,C,Z}potrs` + `_bufferSize`, `Xpotrs`) | none (TRSM route) | TRSM route preferred: `potrs` adds a workspace + an info slot for nothing |
| `GETRFDriverAPI` | `?getrf` | `cusolverDn{S,D,C,Z}getrf` (+ `_bufferSize`); `Xgetrf` + `_bufferSize`; `cublas{S,D,C,Z}getrfBatched` | 1 × i32 per slice | `devIpiv` is a **device** output (stays a device tensor; base-1 like LAPACK); `info > 0` is a valid factor (zero pivot) — poison on negative only; row-major → pack |
| `GETRIDriverAPI` | `?getri` | **no `getri`**: `getrs` with identity rhs (PyTorch's route), or `Xtrtri` + `_bufferSize` for the triangular case; `cublas{S,D,C,Z}getriBatched` / `matinvBatched` (n ≤ 32) | 1 × i32 per slice | composition differs from CPU — a linalg-tier decision |
| `GESVDriverAPI` | `?gesv` | `cusolverDn{SS,DD,CC,ZZ}gesv` (two-letter = compute/data type; mixed-precision variants also bound); `Xgesv` | 1 × i32 per slice | direct; row-major → pack |
| `GETRSDriverAPI` (via `lu_solve`) | `?getrs` | `cusolverDn{S,D,C,Z}getrs`; `Xgetrs`; `cublas{S,D,C,Z}getrsBatched` | 1 × i32 per slice | row-major → pack |
| `SYTRFDriverAPI<T, HERMI>` | `?sytrf`/`?hetrf` | `cusolverDn{S,D,C,Z}sytrf` + `_bufferSize` | 1 × i32 per slice | Hermitian/symmetric: row-major → `uplo.flip()`; the complex form is Hermitian (matches `HERMI = true`) |
| `SYSVDriverAPI` | `?sysv`/`?hesv` | ~ `sytrf` + `Xsytrs` | 2 × i32 per slice | compose; no legacy `sytrs` binding |
| `GEQRFDriverAPI` | `?geqrf` | `cusolverDn{S,D,C,Z}geqrf` + `_bufferSize`; `Xgeqrf`; `cublas{S,D,C,Z}geqrfBatched` | 1 × i32 per slice | row-major → pack |
| `ORGQRDriverAPI` | `?orgqr`/`?ungqr` | `cusolverDn{S,D}orgqr`, `{C,Z}ungqr` (+ `_bufferSize`); `{S,D}ormqr`, `{C,Z}unmqr` | 1 × i32 per slice | same real/complex naming split as the CPU thunks (`cungqr_`/`zungqr_`); row-major → pack |
| `SYEVDriverAPI` | `?syev` | — (no `syev`); `syevd`/`syevj` serve the entry | — | the `"ev"` driver option has no counterpart; `"evd"` does |
| `SYEVDDriverAPI` | `?syevd` | `cusolverDn{S,D,C,Z}syevd` + `_bufferSize`; `Xsyevd`; `syevj` + `SyevjInfo` (iterative, `CUSOLVER_EIG_MODE_*`) | 1 × i32 per slice | ascending eigenvalues like LAPACK; eigenvector **signs** are implementation-defined (fingerprint by |v|); `a` row-major → `uplo.flip()`, `v` written by the library column-major → one D2D transpose into the output |
| `SYGVDriverAPI` / `SYGVDDriverAPI` | `?sygv`/`?sygvd` | `cusolverDn{S,D,C,Z}sygvd` + `_bufferSize`; `sygvj`; `Xsygvd` | 1 × i32 per slice | **no `sygv`**: the `"gv"` driver option is refused/mapped like `"ev"` |
| `GESVDDriverAPI` | `?gesvd` | `cusolverDn{S,D,C,Z}gesvd` (+ `rwork`); `Xgesvd`, `Xgesvdp`, `Xgesvdr`; `gesvdj` | 1 × i32 per slice | same `jobu`/`jobvt` characters; QR path, slower than `gesvdj`/`gesvdp` on large problems; row-major → pack |
| `GESDDDriverAPI` | `?gesdd` | — | — | no counterpart; the `"ds"` driver option (SciPy's default name) maps to `gesvd`/`gesvdj` or is refused — a driver-mapping decision (W4) |
| `GELSDDriverAPI` | `?gelsd` | — (`cusolverDn{SS,DD,CC,ZZ}gels` exists: QR, no rank/rcond) | — | **gap**: `lstsq` semantics do not map |
| `GEEVDriverAPI` / `GGEVDriverAPI` | `?geev`/`?ggev` | — | — | **gap**: no non-symmetric eigensolver |
| `GEESDriverAPI` / `TRSYLDriverAPI` | `?gees`/`?trsyl` | — | — | **gap**: no Schur form |
| `GEMMDriverAPI` | `?gemm` | the existing `matmul/` driver chain (`cublasLt` / `GemmEx` / classic) | none | different shape (`Problem`/`GemmGeom`); the linalg tier's batched back-transforms call `matmul_f`, which already works |
| `GEMVDriverAPI` / `SYHEMMDriverAPI` | `?gemv`/`?syhemm`/`?hemm` | `cublas{S,D,C,Z}gemv_v2`, `{S,D,C,Z}symm_v2`, `{C,Z}hemm_v2` (bound); `trsv_v2`/`trmv_v2`/`symv_v2` too | none | no linalg entry needs them as drivers in W1–W4; `gemv` would be the matmul `m = 1`/`n = 1` shape's natural home (the GEMV dispatch grill) |

## Entries (the `LinalgAPI` tier)

| rstsr entry | CPU composition | GPU route | wave |
|---|---|---|---|
| `solve_triangular` | `TRSM` per slice | ✓ same, fully async | W1 |
| `cholesky` | `POTRF` + `tril`/`triu` | ✓ same + one read-back per call; needs the CUDA `tril`/`triu` op | W1 |
| `cho_factor` | `POTRF` (+ zeroing when `clean`) | ✓ same | W1 |
| `cho_solve` | 2 × `TRSM` | ✓ same, fully async | W1 |
| `lu`, `lu_factor` | `GETRF` | ✓ `getrf` + read-back; piv stays on device (0-based conversion kernel for the SciPy `p_indices=True` rule) | W2 |
| `lu_solve` | `GETRS` | ✓ + read-back | W2 |
| `solve_general` | `GESV` | ✓ + read-back | W2 |
| `inv` | `GETRF` + `GETRI` | ~ `getrf` + `getrs(I)` (or `Xtrtri`); in-place rules as on CPU | W2 |
| `det`, `slogdet` | `GETRF` + host walk of piv/diag | ~ `getrf` + two device reductions (diag product; piv sign parity) or a read-back of piv | W2 |
| `matrix_power` | `inv` + `matmul` | ~ same over the CUDA `matmul` | W2 |
| `ldl` | `SYTRF` | ✓ + read-back | W3 |
| `solve_symmetric` | `SYSV` | ~ `sytrf` + `Xsytrs` | W3 |
| `qr` | `GEQRF` + `ORGQR` | ✓ + read-back | W3 |
| `eigh`, `eigvalsh` | `SYEVD` (+ `SYGV`/`SYGVD` for the generalized form) | ✓ `syevd`/`sygvd` + read-back; `"ev"` driver option refused or mapped | W3 |
| `svd`, `svdvals` | `GESVD` / `GESDD` | ✓ `gesvd`/`gesvdj`/`gesvdp` + read-back; driver-option mapping decided first | W4 |
| `matrix_norm`, `vector_norm`, `matrix_rank`, `pinv` | `svdvals` + reductions / `matmul` | ~ over W4's `svdvals` and the existing CUDA reductions (`l2_norm` ✓) | W4 |
| `lstsq` | `GELSD` | — **absent** (rank-revealing SVD least squares has no GPU routine) | — |
| `eig`, `eigvals` | `GEEV` / `GGEV` | — **absent** | — |
| `schur` | `GEES` (+ `TRSyl`, `rsf2csf`) | — **absent** | — |
| `expm`, `logm`, `sqrtm`, `fractional_matrix_power`, `funm`, `cosm`/`sinm`/`tanm`/`coshm`/`sinhm`/`tanhm` | Schur form + triangular kernels + `matmul` | — **absent** (Schur-based) | — |

## Small-matrix batched tier (cuBLAS, pointer arrays; a measured driver bit, W5)

`cublas{S,D,C,Z}{getrfBatched, getriBatched, getrsBatched, matinvBatched
(n ≤ 32), geqrfBatched, trsmBatched}`; `cusolverDn{S,D,C,Z}potrfBatched`
(clobbers the non-`uplo` triangle), `potrsBatched`, `syevjBatched`,
`gesvdjBatched`, `gesvdaStridedBatched`. No strided-batched forms exist for
any of these except `gesvdaStridedBatched`; cuBLAS has **no**
`trsmStridedBatched`.

Agent-authored fact sheet 2026-12-06 (cudarc 0.19.10 @ ec1cac7, CUDA 13.2 toolkit, libcusolver.so.12.2.0.1).

# cuSOLVER Symmetric-Eigensolver Bindings — Fact Sheet (read-only inventory)

## 0. Checkout verified

| Item | Value |
|---|---|
| `git -C ~/Git-Others/cudarc log -1 --oneline` | `ec1cac7 v0.19.10` |
| `git describe --tags` | `v0.19.10` |
| `Cargo.toml:3` | `version = "0.19.10"` |
| Working tree | clean |
| Path resolution | `~/Git-Others/cudarc` → `/scratch/Git-Others/cudarc` |
| Identity with published crate | `src/cusolver/sys/mod.rs` md5 `366593d0…` identical to `~/.cargo/registry/src/rsproxy.cn-e3de039b2554c837/cudarc-0.19.10/…` |

cusolver files: `src/cusolver/{mod.rs (10 ln), result.rs (198), safe.rs (219), sys/mod.rs (8663), sys_test.rs (83), sys/wrapper.h}`. There is **no `dnhandle.rs`** — `DnHandle` lives in `safe.rs`.

> **Naming caveat that affects the whole query.** cuSOLVER has **no** `cusolverDnCsyevd`/`Zsyevd`/`Csygvd`/… names. Complex Hermitian routines use the **`he` prefix**: `cusolverDnCheevd`, `cusolverDnZheevd`, `cusolverDnChegvd`, `cusolverDnZhegvd`, `cusolverDnChegvj`, `cusolverDnZhegvj`, `cusolverDnCheevj`, `cusolverDnZheevj`. Verified: `grep -cE 'cusolverDn[CZ](syev|sygv)'` → **0** in both cudarc's `sys/mod.rs` and the CUDA 13.5 header.

---

## 1. cudarc `sys` bindings — bound / not bound

File for all line refs: `~/Git-Others/cudarc/src/cusolver/sys/mod.rs`. Every binding follows one generated pattern (no per-function cfg gate unless noted):

```rust
// sys/mod.rs:2749-2764  (representative of ALL typed drivers)
pub unsafe fn cusolverDnDsyevd(handle: cusolverDnHandle_t, jobz: cusolverEigMode_t, uplo: cublasFillMode_t, n: ::core::ffi::c_int, A: *mut f64, lda: ::core::ffi::c_int, W: *mut f64, work: *mut f64, lwork: ::core::ffi::c_int, info: *mut ::core::ffi::c_int) -> cusolverStatus_t {
    #[cfg(feature = "dynamic-loading")]
    {
        type _F = unsafe extern "C" fn(cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, ::core::ffi::c_int, *mut f64, ::core::ffi::c_int, *mut f64, *mut f64, ::core::ffi::c_int, *mut ::core::ffi::c_int) -> cusolverStatus_t;
        static _S: OnceLock<_F> = OnceLock::new();
        let _f = _S.get_or_init(|| unsafe { load::<_F>("cusolverDnDsyevd") });
        _f(handle, jobz, uplo, n, A, lda, W, work, lwork, info)
    }
    #[cfg(not(feature = "dynamic-loading"))]
    {
        extern "C" {
            fn cusolverDnDsyevd(handle: cusolverDnHandle_t, jobz: cusolverEigMode_t, uplo: cublasFillMode_t, n: ::core::ffi::c_int, A: *mut f64, lda: ::core::ffi::c_int, W: *mut f64, work: *mut f64, lwork: ::core::ffi::c_int, info: *mut ::core::ffi::c_int) -> cusolverStatus_t;
        }
        cusolverDnDsyevd(handle, jobz, uplo, n, A, lda, W, work, lwork, info)
    }
}
```

### 1a. Status table (all line numbers are the `pub unsafe fn` line)

| Routine | S | D | C (`he`) | Z (`he`) | Status |
|---|---|---|---|---|---|
| `syevd` | 4725 | 2749 | 1101 | 6559 | **BOUND** |
| `syevd_bufferSize` | 4741 | 2765 | 1117 | 6575 | **BOUND** |
| `syevj` | 4789 | 2813 | 1165 | 6623 | **BOUND** |
| `syevj_bufferSize` | 4837 | 2861 | 1213 | 6671 | **BOUND** |
| `syevjBatched` | 4805 | 2829 | 1181 | 6639 | **BOUND** |
| `syevjBatched_bufferSize` | 4821 | 2845 | 1197 | 6655 | **BOUND** |
| `sygvd` | 4853 | 2877 | 1229 | 6687 | **BOUND** |
| `sygvd_bufferSize` | 4869 | 2893 | 1245 | 6703 | **BOUND** |
| `sygvj` | 4917 | 2941 | 1293 | 6751 | **BOUND** |
| `sygvj_bufferSize` | 4933 | 2957 | 1309 | 6767 | **BOUND** |
| `gesvdj` (+`_bufferSize`, `Batched`, `Batched_bufferSize`) | 4293–4341 | 2317–2365 | 989–1037 | 6447–6495 | **BOUND** |
| `syevdx` / `sygvdx` (+`_bufferSize`) | 4757/4885 | 2781/2909 | 1133/1261 | 6591/6719 | BOUND (not asked, present) |

Also bound (bonus): `gesvdaStridedBatched`(+`_bufferSize`) for S/D/C/Z.

### 1b. Exact signatures requested (D precision; C/Z are the `he`-prefixed equivalents with `W: *mut f32`/`*mut f64`, `A/B/work: *mut cuComplex`/`*mut cuDoubleComplex`)

```rust
// sys/mod.rs:2749
pub unsafe fn cusolverDnDsyevd(handle: cusolverDnHandle_t, jobz: cusolverEigMode_t, uplo: cublasFillMode_t, n: ::core::ffi::c_int, A: *mut f64, lda: ::core::ffi::c_int, W: *mut f64, work: *mut f64, lwork: ::core::ffi::c_int, info: *mut ::core::ffi::c_int) -> cusolverStatus_t
// sys/mod.rs:2765
pub unsafe fn cusolverDnDsyevd_bufferSize(handle: cusolverDnHandle_t, jobz: cusolverEigMode_t, uplo: cublasFillMode_t, n: ::core::ffi::c_int, A: *const f64, lda: ::core::ffi::c_int, W: *const f64, lwork: *mut ::core::ffi::c_int) -> cusolverStatus_t
// sys/mod.rs:2813
pub unsafe fn cusolverDnDsyevj(handle: cusolverDnHandle_t, jobz: cusolverEigMode_t, uplo: cublasFillMode_t, n: ::core::ffi::c_int, A: *mut f64, lda: ::core::ffi::c_int, W: *mut f64, work: *mut f64, lwork: ::core::ffi::c_int, info: *mut ::core::ffi::c_int, params: syevjInfo_t) -> cusolverStatus_t
// sys/mod.rs:2861
pub unsafe fn cusolverDnDsyevj_bufferSize(handle: cusolverDnHandle_t, jobz: cusolverEigMode_t, uplo: cublasFillMode_t, n: ::core::ffi::c_int, A: *const f64, lda: ::core::ffi::c_int, W: *const f64, lwork: *mut ::core::ffi::c_int, params: syevjInfo_t) -> cusolverStatus_t
// sys/mod.rs:2829
pub unsafe fn cusolverDnDsyevjBatched(handle: cusolverDnHandle_t, jobz: cusolverEigMode_t, uplo: cublasFillMode_t, n: ::core::ffi::c_int, A: *mut f64, lda: ::core::ffi::c_int, W: *mut f64, work: *mut f64, lwork: ::core::ffi::c_int, info: *mut ::core::ffi::c_int, params: syevjInfo_t, batchSize: ::core::ffi::c_int) -> cusolverStatus_t
// sys/mod.rs:2845
pub unsafe fn cusolverDnDsyevjBatched_bufferSize(handle: cusolverDnHandle_t, jobz: cusolverEigMode_t, uplo: cublasFillMode_t, n: ::core::ffi::c_int, A: *const f64, lda: ::core::ffi::c_int, W: *const f64, lwork: *mut ::core::ffi::c_int, params: syevjInfo_t, batchSize: ::core::ffi::c_int) -> cusolverStatus_t
// sys/mod.rs:2877
pub unsafe fn cusolverDnDsygvd(handle: cusolverDnHandle_t, itype: cusolverEigType_t, jobz: cusolverEigMode_t, uplo: cublasFillMode_t, n: ::core::ffi::c_int, A: *mut f64, lda: ::core::ffi::c_int, B: *mut f64, ldb: ::core::ffi::c_int, W: *mut f64, work: *mut f64, lwork: ::core::ffi::c_int, info: *mut ::core::ffi::c_int) -> cusolverStatus_t
// sys/mod.rs:2893
pub unsafe fn cusolverDnDsygvd_bufferSize(handle: cusolverDnHandle_t, itype: cusolverEigType_t, jobz: cusolverEigMode_t, uplo: cublasFillMode_t, n: ::core::ffi::c_int, A: *const f64, lda: ::core::ffi::c_int, B: *const f64, ldb: ::core::ffi::c_int, W: *const f64, lwork: *mut ::core::ffi::c_int) -> cusolverStatus_t
// sys/mod.rs:2941
pub unsafe fn cusolverDnDsygvj(handle: cusolverDnHandle_t, itype: cusolverEigType_t, jobz: cusolverEigMode_t, uplo: cublasFillMode_t, n: ::core::ffi::c_int, A: *mut f64, lda: ::core::ffi::c_int, B: *mut f64, ldb: ::core::ffi::c_int, W: *mut f64, work: *mut f64, lwork: ::core::ffi::c_int, info: *mut ::core::ffi::c_int, params: syevjInfo_t) -> cusolverStatus_t
// sys/mod.rs:2957
pub unsafe fn cusolverDnDsygvj_bufferSize(handle: cusolverDnHandle_t, itype: cusolverEigType_t, jobz: cusolverEigMode_t, uplo: cublasFillMode_t, n: ::core::ffi::c_int, A: *const f64, lda: ::core::ffi::c_int, B: *const f64, ldb: ::core::ffi::c_int, W: *const f64, lwork: *mut ::core::ffi::c_int, params: syevjInfo_t) -> cusolverStatus_t
```

Complex (Hermitian) exact signatures:

```rust
// sys/mod.rs:1293
pub unsafe fn cusolverDnChegvj(handle: cusolverDnHandle_t, itype: cusolverEigType_t, jobz: cusolverEigMode_t, uplo: cublasFillMode_t, n: ::core::ffi::c_int, A: *mut cuComplex, lda: ::core::ffi::c_int, B: *mut cuComplex, ldb: ::core::ffi::c_int, W: *mut f32, work: *mut cuComplex, lwork: ::core::ffi::c_int, info: *mut ::core::ffi::c_int, params: syevjInfo_t) -> cusolverStatus_t
// sys/mod.rs:1101
pub unsafe fn cusolverDnCheevd(handle: cusolverDnHandle_t, jobz: cusolverEigMode_t, uplo: cublasFillMode_t, n: ::core::ffi::c_int, A: *mut cuComplex, lda: ::core::ffi::c_int, W: *mut f32, work: *mut cuComplex, lwork: ::core::ffi::c_int, info: *mut ::core::ffi::c_int) -> cusolverStatus_t
// sys/mod.rs:1229
pub unsafe fn cusolverDnChegvd(handle: cusolverDnHandle_t, itype: cusolverEigType_t, jobz: cusolverEigMode_t, uplo: cublasFillMode_t, n: ::core::ffi::c_int, A: *mut cuComplex, lda: ::core::ffi::c_int, B: *mut cuComplex, ldb: ::core::ffi::c_int, W: *mut f32, work: *mut cuComplex, lwork: ::core::ffi::c_int, info: *mut ::core::ffi::c_int) -> cusolverStatus_t
```

Note the complex types: `pub type cuComplex = cuFloatComplex; pub type cuDoubleComplex = double2;` (`sys/mod.rs:25-26`) — these are cudarc's own `float2`/`double2` types, **not** `std::ffi::c_float_complex`; `cudarc::cusolver_wrap/scalar.rs:23,27` in rstsr-cuda already adapts them.

### 1c. `SyevjInfo` API — **BOUND**

Type alias is the bindgen-lowercased name **`syevjInfo_t`** (there is no `cusolverDnSyevjInfo` identifier):

```rust
// sys/mod.rs:42
pub type syevjInfo_t = *mut syevjInfo;
// sys/mod.rs:593-597
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct syevjInfo {
    _unused: [u8; 0],
}
// sys/mod.rs:1565
pub unsafe fn cusolverDnCreateSyevjInfo(info: *mut syevjInfo_t) -> cusolverStatus_t
// sys/mod.rs:2173
pub unsafe fn cusolverDnDestroySyevjInfo(info: syevjInfo_t) -> cusolverStatus_t
// sys/mod.rs:5817
pub unsafe fn cusolverDnXsyevjSetTolerance(info: syevjInfo_t, tolerance: f64) -> cusolverStatus_t
// sys/mod.rs:5785
pub unsafe fn cusolverDnXsyevjSetMaxSweeps(info: syevjInfo_t, max_sweeps: ::core::ffi::c_int) -> cusolverStatus_t
// sys/mod.rs:5801
pub unsafe fn cusolverDnXsyevjSetSortEig(info: syevjInfo_t, sort_eig: ::core::ffi::c_int) -> cusolverStatus_t
// sys/mod.rs:5753
pub unsafe fn cusolverDnXsyevjGetResidual(handle: cusolverDnHandle_t, info: syevjInfo_t, residual: *mut f64) -> cusolverStatus_t
// sys/mod.rs:5769
pub unsafe fn cusolverDnXsyevjGetSweeps(handle: cusolverDnHandle_t, info: syevjInfo_t, executed_sweeps: *mut ::core::ffi::c_int) -> cusolverStatus_t
```

None of these carry a cfg gate. (Gesvdj counterparts `cusolverDnCreateGesvdjInfo` 1533, `DestroyGesvdjInfo` 2141, `XgesvdjSetMaxSweeps` 5243, `XgesvdjSetSortEig` 5259, `XgesvdjSetTolerance` 5275 also bound.)

### 1d. Enums — **BOUND** (all `#[repr(u32)]` with `Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq`)

```rust
// sys/mod.rs:317-322
pub enum cusolverEigMode_t {
    CUSOLVER_EIG_MODE_NOVECTOR = 0,
    CUSOLVER_EIG_MODE_VECTOR = 1,
}
// sys/mod.rs:330-336
pub enum cusolverEigType_t {
    CUSOLVER_EIG_TYPE_1 = 1,
    CUSOLVER_EIG_TYPE_2 = 2,
    CUSOLVER_EIG_TYPE_3 = 3,
}
// sys/mod.rs:323-329
pub enum cusolverEigRange_t {
    CUSOLVER_EIG_RANGE_ALL = 1001,
    CUSOLVER_EIG_RANGE_I = 1002,
    CUSOLVER_EIG_RANGE_V = 1003,
}
// sys/mod.rs:49-55
pub enum cublasFillMode_t { CUBLAS_FILL_MODE_LOWER = 0, CUBLAS_FILL_MODE_UPPER = 1, CUBLAS_FILL_MODE_FULL = 2 }
```

`cudaDataType` values needed for the X-forms (`sys/mod.rs:78-81`): `CUDA_R_32F = 0, CUDA_C_32F = 4, CUDA_R_64F = 1, CUDA_C_64F = 5`.

### 1e. Problem type passing in `sygvd`

`itype` is the **first** argument after `handle` and is the Rust enum **`cusolverEigType_t`** (a `#[repr(u32)]` enum, ABI-compatible with the C enum; *not* `c_int`). `sygvj`/`sygvdx` pass it identically. The header on this machine (`cusolverDn.h:3484`) confirms the generalized problem is `A*x = lambda*B*x` but does **not** document the three `itype` values in comments; the mapping follows LAPACK convention (1: `A·x = λ·B·x`; 2: `A·B·x = λ·x`; 3: `B·A·x = λ·x`) per the [cuSOLVER docs](https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdndsygvd). Only `itype=1` is the standard `eigh(a, b)` form.

### 1f. 64-bit `X` forms

| Binding | Line | cfg gate |
|---|---|---|
| `cusolverDnXsyevd` | 5689 | **none** |
| `cusolverDnXsyevd_bufferSize` | 5705 | none |
| `cusolverDnXsyevdx` (+`_bufferSize`) | 5721 / 5737 | none |
| `cusolverDnXsyevBatched` (+`_bufferSize`) | 5656 / 5673 | `cuda-12060` … `cuda-13040` |
| `cusolverDnXsygvd` | 5834 | **`cuda-13020`/`13030`/`13040`** |
| `cusolverDnXsygvd_bufferSize` | 5851 | same |
| `cusolverDnXsygvdx` (+`_bufferSize`) | 5868 / 5885 | same |

```rust
// sys/mod.rs:5833-5834
#[cfg(any(feature = "cuda-13020", feature = "cuda-13030", feature = "cuda-13040"))]
pub unsafe fn cusolverDnXsygvd(handle: cusolverDnHandle_t, params: cusolverDnParams_t, itype: cusolverEigType_t, jobz: cusolverEigMode_t, uplo: cublasFillMode_t, n: i64, dataTypeA: cudaDataType, d_A: *mut ::core::ffi::c_void, lda: i64, dataTypeB: cudaDataType, d_B: *mut ::core::ffi::c_void, ldb: i64, dataTypeW: cudaDataType, d_W: *mut ::core::ffi::c_void, computeType: cudaDataType, bufferOnDevice: *mut ::core::ffi::c_void, workspaceInBytesOnDevice: usize, bufferOnHost: *mut ::core::ffi::c_void, workspaceInBytesOnHost: usize, d_info: *mut ::core::ffi::c_int) -> cusolverStatus_t
// sys/mod.rs:5850-5851
#[cfg(any(feature = "cuda-13020", feature = "cuda-13030", feature = "cuda-13040"))]
pub unsafe fn cusolverDnXsygvd_bufferSize(handle: cusolverDnHandle_t, params: cusolverDnParams_t, itype: cusolverEigType_t, jobz: cusolverEigMode_t, uplo: cublasFillMode_t, n: i64, dataTypeA: cudaDataType, d_A: *const ::core::ffi::c_void, lda: i64, dataTypeB: cudaDataType, d_B: *const ::core::ffi::c_void, ldb: i64, dataTypeW: cudaDataType, d_W: *const ::core::ffi::c_void, computeType: cudaDataType, workspaceInBytesOnDevice: *mut usize, workspaceInBytesOnHost: *mut usize) -> cusolverStatus_t
// sys/mod.rs:5689
pub unsafe fn cusolverDnXsyevd(handle: cusolverDnHandle_t, params: cusolverDnParams_t, jobz: cusolverEigMode_t, uplo: cublasFillMode_t, n: i64, dataTypeA: cudaDataType, A: *mut ::core::ffi::c_void, lda: i64, dataTypeW: cudaDataType, W: *mut ::core::ffi::c_void, computeType: cudaDataType, bufferOnDevice: *mut ::core::ffi::c_void, workspaceInBytesOnDevice: usize, bufferOnHost: *mut ::core::ffi::c_void, workspaceInBytesOnHost: usize, info: *mut ::core::ffi::c_int) -> cusolverStatus_t
```

Supporting X-form API, all bound: `cusolverDnCreateParams` (1549), `cusolverDnDestroyParams`, `cusolverDnSetAdvOptions` (4011: `params: cusolverDnParams_t, function: cusolverDnFunction_t, algo: cusolverAlgMode_t`), `cusolverDnSetDeterministicMode` (4031). `cusolverAlgMode_t`: `CUSOLVER_ALG_0=0, ALG_1=1, ALG_2=2` (251-255, gated 11.5+). `cusolverDnFunction_t` has the eigenvalue selector `CUSOLVERDN_SYEVD = 4` **only under `cuda-13040`** (`sys/mod.rs:299-308`); under `cuda-13020/13030` it stops at `CUSOLVERDN_GEQRF = 3`.

**Gate relevance for us:** `rstsr-cuda` enables `cuda-version-from-build-system` (`rstsr-cuda/Cargo.toml:24-34`); cudarc's `build.rs:187-208` runs `nvcc --version` → `13.2` → `cuda-13020`. So **`cusolverDnXsygvd` is compiled in** for the workspace on this machine, but `CUSOLVERDN_SYEVD` (adv-options selector) is not.

---

## 2. High-level (non-sys) wrappers — **raw `sys` only; no eigensolver wrappers**

- `src/cusolver/mod.rs:1-10`: re-exports `result`, `safe`, `sys`; no driver wrappers.
- `result.rs` wraps **only** handle/params/sp/rf lifecycle: `dn_create` (29), `dn_destroy` (39), `dn_set_stream` (47), `dn_get/set_deterministic_mode` (68/90, gated 12.2+), `dn_create_params` (98), `dn_set_adv_options` (108), `dn_destroy_params` (120). `grep -iE 'syev|sygv|heev|gesvd' result.rs` → **no matches**.
- Error type: `pub struct CusolverError(pub sys::cusolverStatus_t);` with `sys::cusolverStatus_t::result(self) -> Result<(), CusolverError>` (`result.rs:7-16`). Full `cusolverStatus_t` enum at `sys/mod.rs:437-` (SUCCESS=0 … `CUSOLVER_STATUS_INVALID_WORKSPACE = 31`).

**`DnHandle` accessors** (`safe.rs:15-50`) — it is `.cu()`, **not** `as_raw()`:

```rust
// safe.rs:15-18
pub struct DnHandle {
    handle: sys::cusolverDnHandle_t,
    stream: Arc<CudaStream>,
}
// safe.rs:33-37
pub fn new(stream: Arc<CudaStream>) -> Result<Self, CusolverError>   // creates + cusolverDnSetStream
// safe.rs:39-41
pub fn cu(&self) -> sys::cusolverDnHandle_t
// safe.rs:43-45
pub fn stream(&self) -> &Arc<CudaStream>
// safe.rs:47-50
pub unsafe fn set_stream(&mut self, stream: Arc<CudaStream>) -> Result<(), CusolverError>
```

`DnParams` (`safe.rs:88-114`): `new(function: sys::cusolverDnFunction_t, algo: sys::cusolverAlgMode_t)`, `.cu() -> cusolverDnParams_t`.

`Drop` calls `dn_destroy` with `.unwrap()` (`safe.rs:27`). `DnHandle` is `Send + Sync` (`safe.rs:20-21`).

**Reference call pattern already in-tree:** `sys_test.rs:12-83` `test_ssyevd` (uses `cusolverDnCreate` directly, fixed `lwork = 1024` f32 workspace, `stream.alloc_zeros`, `device_ptr(&stream).0 as *mut f32`). rstsr-cuda already consumes the raw API the same way for POTRF: `rstsr-cuda/src/linalg/lapack_solve/potrf.rs:16-18` imports `cusolverDn{S,D,C,Z}potrf(_bufferSize)` from `cudarc::cusolver::sys`; `cusolver_wrap/handle.rs:12` `pub(crate) type CusolverHandle = DnHandle;`.

---

## 3. Installed toolkit headers

| Path | Size / mtime | cuSOLVER version (`include/cusolver_common.h:71-76`) |
|---|---|---|
| `/usr/local/cuda/include/cusolverDn.h` → `cuda-13.2` | 151072 B, May 14 2026 | **12.2.0.1** (`MAJOR 12 / MINOR 2 / PATCH 0 / BUILD 1`) |
| `/usr/local/cuda-13.2/include/cusolverDn.h` | same file | 12.2.0.1 |
| `/usr/local/cuda-13.5/include/cusolverDn.h` ← **newest** | 157620 B, Dec 2 13:40 2026 | **12.4.1.2** (`MAJOR 12 / MINOR 4 / PATCH 1 / BUILD 2`) |

`nvcc --version`: `release 13.2, V13.2.78`. `CUSOLVER_VERSION = MAJOR*1000 + MINOR*100 + PATCH`.

Other copies (not on the loader path): pip wheels `~/miniconda3/envs/{torch-gpu4pyscf,rest-torch}/lib/python3.11/site-packages/nvidia/cu13/include/cusolverDn.h` (md5 identical to the 13.2 header); cudarc's bindgen downloads under `/scratch/cudarc/bindings_generator/downloads/…` (11.2.0.120, 11.7.3.90); `/scratch/miniconda3-bak/…` (11.7.5.82). No `cusolverDn.h` in any `~/miniconda3/envs/*/include/` or conda base. `~/.conda` holds only `environments.txt` and tokens.

Note: the `#define CUSOLVER_VER_*` lines are **not** in `cusolverDn.h`; they live in `cusolver_common.h`, as do the eig enums.

### Declarations from the newest header (`/usr/local/cuda-13.5/include/cusolverDn.h`, lines as shown)

```c
// cusolver_common.h:187-196
  typedef enum {
    CUSOLVER_EIG_TYPE_1 = 1,
    CUSOLVER_EIG_TYPE_2 = 2,
    CUSOLVER_EIG_TYPE_3 = 3
  } cusolverEigType_t;

  typedef enum {
    CUSOLVER_EIG_MODE_NOVECTOR = 0,
    CUSOLVER_EIG_MODE_VECTOR = 1
  } cusolverEigMode_t;

// cusolverDn.h:59-60
struct syevjInfo;
typedef struct syevjInfo *syevjInfo_t;

// cusolverDn.h:3741-3762
  cusolverStatus_t CUSOLVERAPI cusolverDnCreateSyevjInfo(syevjInfo_t *info);
  cusolverStatus_t CUSOLVERAPI cusolverDnDestroySyevjInfo(syevjInfo_t info);
  cusolverStatus_t CUSOLVERAPI
    cusolverDnXsyevjSetTolerance(syevjInfo_t info, double tolerance);
  cusolverStatus_t CUSOLVERAPI
    cusolverDnXsyevjSetMaxSweeps(syevjInfo_t info, int max_sweeps);
  cusolverStatus_t CUSOLVERAPI
    cusolverDnXsyevjSetSortEig(syevjInfo_t info, int sort_eig);
  cusolverStatus_t CUSOLVERAPI cusolverDnXsyevjGetResidual(
    cusolverDnHandle_t handle, syevjInfo_t info, double *residual);
  cusolverStatus_t CUSOLVERAPI cusolverDnXsyevjGetSweeps(
    cusolverDnHandle_t handle, syevjInfo_t info, int *executed_sweeps);

// cusolverDn.h:3912-3923
  cusolverStatus_t CUSOLVERAPI cusolverDnSsyevj(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo,
    int n, float *A, int lda, float *W, float *work, int lwork,
    int *info, syevjInfo_t params);
// cusolverDn.h:3925-3936
  cusolverStatus_t CUSOLVERAPI cusolverDnDsyevj(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo,
    int n, double *A, int lda, double *W, double *work, int lwork,
    int *info, syevjInfo_t params);
// cusolverDn.h:3938-3950  (Cheevj: cuComplex* A, cuComplex* work, float* W)
// cusolverDn.h:3952-3962  (Zheevj: cuDoubleComplex* A, cuDoubleComplex* work, double* W)

// cusolverDn.h:3964-3976
  cusolverStatus_t CUSOLVERAPI cusolverDnSsygvj_bufferSize(
    cusolverDnHandle_t handle, cusolverEigType_t itype, cusolverEigMode_t jobz,
    cublasFillMode_t uplo, int n, const float *A, int lda, const float *B, int ldb,
    const float *W, int *lwork, syevjInfo_t params);
// cusolverDn.h:3978-3990  cusolverDnDsygvj_bufferSize  (const double *A, *B, *W)
// cusolverDn.h:3992-4004  cusolverDnChegvj_bufferSize  (const cuComplex *A, *B; const float *W)
// cusolverDn.h:4006-4018  cusolverDnZhegvj_bufferSize  (const cuDoubleComplex *A, *B; const double *W)

// cusolverDn.h:4020-4034
  cusolverStatus_t CUSOLVERAPI cusolverDnSsygvj(
    cusolverDnHandle_t handle, cusolverEigType_t itype, cusolverEigMode_t jobz,
    cublasFillMode_t uplo, int n, float *A, int lda, float *B, int ldb,
    float *W, float *work, int lwork, int *info, syevjInfo_t params);
// cusolverDn.h:4036-4050  cusolverDnDsygvj  (double *A, *B, *W, *work)
// cusolverDn.h:4052-4066  cusolverDnChegvj  (cuComplex *A, *B, *work; float *W)
// cusolverDn.h:4068-4082  cusolverDnZhegvj  (cuDoubleComplex *A, *B, *work; double *W)
```

Header comments: `cusolverDn.h:3094` "standard symmetric eigenvalue solver, A*x = lambda*x, by divide-and-conquer"; `:3484` "generalized symmetric eigenvalue solver, A*x = lambda*B*x, by divide-and-conquer". The header carries no doc comment for the Jacobi block (defaults for tolerance/sweeps are documented only online).

**13.2 → 13.5 header diff** (179 lines): adds `cusolverDnXsygvStridedBatched(_bufferSize)` (13.5 header `:3640`, `:3663`), adds `CUSOLVERDN_SYEVD = 4` to `cusolverDnFunction_t`, and documents `CUSOLVER_ALG_1` as a "mixed-precision eigensolver with Newton-based iterative" method. All typed syevd/syevj/sygvd/sygvj and SyevjInfo declarations are **unchanged** (13.2 declares `Xsygvd` at `:3491`/`:3510`, `Xsyevd` at `:4531`/`:4546`, `XsyevBatched` at `:4599`/`:4615`).

---

## 4. Runtime library symbols

Loader configuration:
- `ldconfig -p | grep -i cusolver`: both `libcusolver.so`/`.so.12` entries present, from `/usr/local/cuda-13.2/targets/x86_64-linux/lib/` **and** `/usr/local/cuda-13.5/targets/x86_64-linux/lib/` (13.2 listed first). Also `libcusolverMg.so.12`.
- `/etc/ld.so.conf.d/cuda-13-2.conf:1` and `cuda-13-5.conf:1` register both lib dirs.
- `LD_LIBRARY_PATH` begins with `/usr/local/cuda/lib64` (= `cuda-13.2`).
- Files: `cuda-13.2/lib64/libcusolver.so → .so.12 → libcusolver.so.12.2.0.1` (156,451,168 B); `cuda-13.5/lib64/libcusolver.so → .so.12 → libcusolver.so.12.4.1.2` (181,979,584 B).

**Actually loaded (verified by `ctypes.CDLL("libcusolver.so")` + `/proc/self/maps`):** `/usr/local/cuda-13.2/targets/x86_64-linux/lib/libcusolver.so.12.2.0.1`, and `cusolverGetVersion()` returns **12200** (12.2.0). Same for `libcusolver.so.12`. This is the first candidate name cudarc tries (`libcusolver.so`, see §5). Cross-checked by the repo's own note at `rstsr-cuda/src/cusolver_wrap/doc.md:22-23` ("product version 12.2, `cusolverGetVersion = 12200`; soname `libcusolver.so.12`").

**`strings | grep -iE 'CUSOLVER_VER|version'`**: skipped in favour of the authoritative `cusolverGetVersion()` call above and the `#define CUSOLVER_VER_*` header lines (§3).

### `nm -D --defined-only` results

Caveat: the suggested pattern `…sygvj)(_bufferSize|Batched)?$|SyevjInfo|…` under-reports, because the `$` anchors only the first alternative and every typed symbol carries the suffix `@@libcusolver.so.12`. Corrected pattern used: `cusolverDn[SDCZ](syevd|syevj|sygvd|sygvj)(_bufferSize|Batched|Batched_bufferSize)?(@@|$)|cusolverDn[CZ]he(evd|evj|gvd|gvj)|SyevjInfo|Xsyevj(Set|Get)|Xsyevd|Xsygvd|XsyevBatched|XsygvStridedBatched`.

| Symbol group | 13.2 `libcusolver.so.12.2.0.1` (**loaded**) | 13.5 `libcusolver.so.12.4.1.2` |
|---|---|---|
| `[SD]syevd`, `[SD]syevj`, `[SD]sygvd`, `[SD]sygvj` (+`_bufferSize`, syevj `Batched`/`Batched_bufferSize`) | all present | all present |
| `C/Zheevd`, `heevj`, `hegvd`, `hegvj` (+ same suffixes) | all present | all present |
| `CreateSyevjInfo`, `DestroySyevjInfo` | present | present |
| `XsyevjSetTolerance`, `XsyevjSetMaxSweeps`, `XsyevjSetSortEig`, `XsyevjGetResidual`, `XsyevjGetSweeps` | present | present |
| `Xsyevd`(+`_bufferSize`), `Xsyevdx`(+`_bufferSize`), `XsyevBatched`(+`_bufferSize`) | present | present |
| `Xsygvd`(+`_bufferSize`), `Xsygvdx`(+`_bufferSize`) | present | present |
| `XsygvStridedBatched`(+`_bufferSize`) | **absent** | present |
| **Total matching exported symbols** | **65** | **67** |

`dlsym` on the loaded 13.2 library: all 36 probed eigensolver/params symbols **resolved**; the only misses were `cusolverDnXsygvStridedBatched` (13.5-only) and `cusolverDnSetWorkspace` (not exported by 12.2.0.1 and not bound by cudarc either — there is no user-workspace API; the X-forms' explicit device+host buffers serve that role).

---

## 5. Symbol resolution mechanics (`fallback-dynamic-loading`)

- `Cargo.toml:43-52`: `default` includes `"fallback-dynamic-loading"`. `Cargo.toml:77-80`: `fallback-dynamic-loading = []`, `dynamic-loading = []`, `dynamic-linking = []`, `static-linking = []`. `Cargo.toml:138`: `libloading = "0.9.0"` (non-optional).
- `build.rs:94-104`: with `fallback-dynamic-loading` and no linking mode, build.rs emits `cargo:rustc-cfg=feature="dynamic-loading"` → **all `sys` bindings compile as the `libloading` path**. No `rustc-link-lib=cusolver` is emitted (that only happens under `dynamic-linking`, `build.rs:255-256`).
- `build.rs:12-31, 187-208`: version selection — `CUDARC_CUDA_VERSION` env, else the single enabled `cuda-XY0ZW` feature, else (`cuda-version-from-build-system`) `nvcc --version` parsed for `"13.2"` → feature `cuda-13020`.
- Library open (`sys/mod.rs:8650-8663`):
  ```rust
  #[cfg(feature = "dynamic-loading")]
  pub unsafe fn culib() -> &'static ::libloading::Library {
      static LIB: OnceLock<::libloading::Library> = OnceLock::new();
      LIB.get_or_init(|| {
          let lib_names = std::vec!["cusolver"];
          let choices: std::vec::Vec<_> = lib_names.iter().map(|l| crate::get_lib_name_candidates(l)).flatten().collect();
          for choice in choices.iter() {
              if let Ok(lib) = ::libloading::Library::new(choice) {
                  return lib;
              }
          }
          crate::panic_no_lib_found(lib_names[0], &choices);
      })
  }
  ```
  Candidate names (`src/lib.rs:218-236`): `libcusolver.so`, `libcusolver64.so`, `libcusolver64_13.so`, `libcusolver64_13.2.so`, … , `libcusolver.so.13`, `libcusolver.so.12`, `libcusolver.so.11`. The first (`libcusolver.so`) succeeds here via `LD_LIBRARY_PATH`.
- Per-symbol lookup (`sys/mod.rs:10-13`):
  ```rust
  #[cfg(feature = "dynamic-loading")]
  fn load<F: Copy>(name: &str) -> F {
      unsafe { *culib().get::<F>(name.as_bytes()).unwrap_or_else(|e| panic!("Missing symbol {name}: {e}")) }
  }
  ```

**Failure timing:** a missing *library* panics inside `culib()` (via `panic_no_lib_found`, `src/lib.rs:199-201`); a missing *symbol* in an older toolkit panics inside `load()` — both **at run time, on first call** of the affected function (memoised in a per-function `OnceLock`). Nothing fails at compile time: `rustc` never sees a link-time reference to `libcusolver`. The panic is a plain `panic!`, which is why rstsr-cuda wraps handle creation in `catch_unwind` (`rstsr-cuda/src/cusolver_wrap/doc.md:11`). If the optional `dynamic-linking` feature were enabled instead (`build.rs:255-256` `cargo:rustc-link-lib=dylib=cusolver`), an unexported symbol would fail at **link time**. In the cfg-gated case (e.g. `Xsygvd` under `cuda-13020`), the function simply does not exist unless the feature is active — a compile-time gate independent of the runtime library.

---

## Direct answers

**(a) Which of syevd/syevj/sygvd/sygvj are bound in cudarc 0.19.10?** — **All four**, for all four precisions, including every `_bufferSize` and the `syevjBatched` family, with no cfg gate. For complex data the names are `Cheevd`/`Zheevd`, `Cheevj`/`Zheevj`, `Chegvd`/`Zhegvd`, `Chegvj`/`Zhegvj` (no `Csyevd`-style names exist anywhere). The 64-bit `Xsyevd`/`XsyevBatched` are bound; `Xsygvd`/`Xsygvdx` are bound and gated `cuda-13020+`, which is satisfied on this machine (nvcc 13.2 → `cuda-13020`).

**(b) Is the `SyevjInfo` parameter API bound?** — **Yes**: type alias `syevjInfo_t` (`sys/mod.rs:42`, not `cusolverDnSyevjInfo`), `cusolverDnCreateSyevjInfo` (1565), `cusolverDnDestroySyevjInfo` (2173), `cusolverDnXsyevjSetTolerance` (5817, `tolerance: f64`), `cusolverDnXsyevjSetMaxSweeps` (5785, `max_sweeps: c_int`), `cusolverDnXsyevjSetSortEig` (5801, `sort_eig: c_int`), plus `XsyevjGetResidual`/`GetSweeps`. The enums `cusolverEigType_t` (1/2/3) and `cusolverEigMode_t` (0/1) are bound; `sygvd`/`sygvj` take `itype: cusolverEigType_t` as the argument right after `handle`.

**(c) Does the installed runtime have `sygvj`?** — **Yes.** The library that `dlopen("libcusolver.so")` actually resolves to (`/usr/local/cuda-13.2/…/libcusolver.so.12.2.0.1`, cuSOLVER 12.2.0, `cusolverGetVersion = 12200`) exports `cusolverDn{S,D}sygvj`, `cusolverDn{C,Z}hegvj`, and their `_bufferSize` forms; `dlsym` confirmed. The CUDA 13.5 copy (12.4.1.2) exports the same set plus `cusolverDnXsygvStridedBatched`. A hand-written binding would resolve at run time for every symbol listed in §4 under the default `fallback-dynamic-loading`; cudarc provides **no** safe wrapper above `DnHandle`/`DnParams`, so the eigensolver layer must call `cudarc::cusolver::sys::*` directly (as the existing POTRF driver in `rstsr-cuda/src/linalg/lapack_solve/potrf.rs` already does).

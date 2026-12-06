Agent-authored fact sheet 2026-12-06 (read-only survey of rstsr at 261203/cuda-linalg-w1, head 4131f5c5).

# CUDA linalg tier — fact sheet (branch `261203/cuda-linalg-w1`, head `4131f5c5`)

Read-only survey; nothing modified, nothing built. All paths relative to `/scratch/rstsr_pack/rstsr/` unless absolute. cudarc is `0.19.10` (`Cargo.lock:309-311`), source at `/home/a/.cargo/registry/src/rsproxy.cn-e3de039b2554c837/cudarc-0.19.10/`.

---

## 1. Tree

### `crates-device/rstsr-cuda/src` (depth ≤ 3)

```
src/
  adv_index_ops.rs arg_ops.rs assignment.rs buffer.rs conversion.rs cpu.rs creation.rs
  device.rs dtype.rs error.rs event.rs flags.rs format.rs kernel.rs kernels_ops.rs
  lib.rs operators.rs reduce_ops.rs registry.rs scan_ops.rs stream.rs sync.rs transfer.rs
  prelude.rs prelude_dev.rs
  cublas_wrap/    {doc.md error.rs flags.rs handle.rs math.rs mod.rs scalar.rs}
  cusolver_wrap/  {doc.md error.rs flags.rs handle.rs mod.rs scalar.rs}          ← 6 files, no syevj wrapper
  cutensor_wrap/  {compute_desc.rs descriptor.rs dtype.rs error.rs handle.rs mod.rs one_shot.rs operation.rs plan.rs workspace.rs}
  einsum/         {cache.rs doc.md engine.rs flags.rs mod.rs parse.rs path.rs tensordot.rs tensor.rs}
  kernels/        {adv_index.rs elementwise.rs exprs.rs isclose.rs mod.rs ops_binary_extra.rs ops_ternary.rs plan.rs
                   poison.rs reduce_arg.rs reduce_pair.rs reduce_plan.rs reduce.rs reduce_unary.rs
                   rstsr_complex.cuh scan.rs tri.rs}
  linalg/         {blas3/{mod.rs trsm.rs}  cross.rs  doc.md  func_impl/{cho_factor.rs cholesky.rs cho_solve.rs
                   mod.rs solve_triangular.rs}  info.rs  lapack_solve/{mod.rs potrf.rs}  mod.rs  outer.rs
                   poison.rs  ref_impl_blas.rs  util.rs}
  matmul/         {cublas_args.rs doc.md drivers/{cublas_ex.rs cublas_lt.rs cublas.rs mod.rs naive.rs syrk.rs tiled.rs}
                   flags.rs geom.rs inner.rs mode.rs mod.rs tensor.rs}
  pinned/         {buffer.rs conversion.rs device.rs mod.rs transfer.rs view.rs}
```

Line counts of the linalg tier: `potrf.rs` 220, `trsm.rs` 217, `cholesky.rs` 135, `cho_factor.rs` 169, `cho_solve.rs` 186, `solve_triangular.rs` 136, `info.rs` 68, `poison.rs` 120, `kernels/poison.rs` 85, `ref_impl_blas.rs` 173, `util.rs` 17, `doc.md` 135, `lib.rs` 229, `flags.rs` 141.

### `crates-device/rstsr-cuda/tests`

```
README.md                                  (regular)
core_func        -> ../../../rstsr-core/tests/core_func            (dir symlink)
test_issues      -> ../../../rstsr-core/tests/test_issues          (dir symlink)
test_utils       -> ../../../rstsr-core/tests/test_utils           (dir symlink)
entry_linalg_cuda.rs    (regular, 10 lines)
entry_row_cuda.rs       (regular)
entry_develop/          (regular dir) main.rs test_allclose.rs test_cutensor_wrap.rs test_device_basic.rs
                        test_einsum.rs test_kernels.rs test_linalg_builders.rs test_linalg_entries.rs
                        test_matmul_forms.rs test_matmul_modes.rs test_matmul_naive.rs test_matmul_tiled.rs
                        test_ops_wave.rs test_pinned.rs test_tri.rs
linalg_func/
  mod.rs          -> ../../../../rstsr-blas-traits/src/blas_tests_impl/linalg_func/mod.rs
  func_f64/       (regular dir)
    mod.rs                    (regular — the CUDA hook file)
    cho_factor.rs   -> ../../../../../rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/cho_factor.rs
    cho_solve.rs    -> …/func_f64/cho_solve.rs
    cholesky.rs     -> …/func_f64/cholesky.rs
    solve_triangular.rs -> …/func_f64/solve_triangular.rs
  func_c64/       (regular dir; same 4 per-file symlinks into …/func_c64/, plus a regular mod.rs)
```

No `eigh.rs`/`eigvalsh.rs` symlink exists yet in either dtype dir. `entry_linalg_cuda.rs:8` is the device alias the shared sources see: `pub use rstsr_cuda::prelude::DeviceCuda as DeviceBLAS;` and `:10` `mod linalg_func;`.

---

## 2. The builder twin shape

### `linalg/lapack_solve/potrf.rs` (read in full)

Imports (`:11-22`): `crate::cusolver_wrap::{flags, CusolverHandle, CusolverScalar}`, `crate::linalg::info::InfoSlot`, `cudarc::cusolver::sys::{cusolverDnCpotrf, cusolverDnCpotrf_bufferSize, cusolverDnDpotrf, cusolverDnDpotrf_bufferSize, cusolverDnSpotrf, cusolverDnSpotrf_bufferSize, cusolverDnZpotrf, cusolverDnZpotrf_bufferSize}`, `derive_builder::Builder`, `duplicate::duplicate_item`, `num::Complex`.

**Scalar trait** (`:26-57`), verbatim:

```rust
pub trait CusolverPotrfScalar: CudaBlasFloat + CusolverScalar {
    /// `cusolverDn<t>potrf_bufferSize`: the workspace in elements.
    unsafe fn potrf_buffer_size(
        handle: &CusolverHandle,
        uplo: FlagUpLo,
        n: usize,
        a: *const Self,
        lda: usize,
        lwork: &mut usize,
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    unsafe fn potrf(
        handle: &CusolverHandle,
        uplo: FlagUpLo,
        n: usize,
        a: *mut Self,
        lda: usize,
        workspace: *mut Self::Atom,
        lwork: usize,
        info: *mut i32,
    ) -> Result<()>;
}
```

**`#[duplicate_item]` table** (`:59-65`), verbatim:

```rust
#[duplicate_item(
    T             potrf_func        buffer_size_func;
   [f32          ] [cusolverDnSpotrf] [cusolverDnSpotrf_bufferSize];
   [f64          ] [cusolverDnDpotrf] [cusolverDnDpotrf_bufferSize];
   [Complex<f32> ] [cusolverDnCpotrf] [cusolverDnCpotrf_bufferSize];
   [Complex<f64> ] [cusolverDnZpotrf] [cusolverDnZpotrf_bufferSize];
)]
impl CusolverPotrfScalar for T {
```

Impl bodies (`:66-119`): `potrf_buffer_size` keeps `lwork` as `usize` at the Rust level and converts at the FFI boundary (`let mut lwork_i32 = 0i32; … i32::try_from(n)?, a.cast::<Self::Atom>().cast_mut(), i32::try_from(lda)?, &mut lwork_i32 … *lwork = usize::try_from(lwork_i32)?`), then `crate::cusolver_wrap::check("potrf buffer size", status)?;` (`:88`). `potrf` passes `a.cast::<Self::Atom>()`, `workspace` (already `*mut Self::Atom`), `i32::try_from(lwork)?`, `info`, and ends with `crate::cusolver_wrap::check("potrf", status)` (`:117`). The handle is passed as `handle.cu()`.

**Builder struct** (`:122-134`), verbatim:

```rust
#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
#[allow(non_camel_case_types)] // the CPU builder's name, kept for the translation
pub struct POTRF_<'a, T>
where
    T: CudaBlasFloat,
{
    #[builder(setter(into))]
    pub a: TensorReference<'a, T, DeviceCuda, Ix2>,

    #[builder(setter(into), default = "None")]
    pub uplo: Option<FlagUpLo>,
}
```

**`internal_run`** (`:147`): `pub fn internal_run(self) -> Result<TensorMutable2<'a, T, DeviceCuda>>` on `impl<'a, T> POTRF_<'a, T> where T: CusolverPotrfScalar` (`:136-139`). Body, in order:

| lines | what |
|---|---|
| `:150` | `let device = a.device().clone();` |
| `:151-154` | `uplo` default by device order: `RowMajor => Lower, ColMajor => Upper` |
| `:155` | `let mut a = overwritable_convert(a)?;` |
| `:156` | `layout_order = get_output_order(&[], &[(a.c_prefer(), a.f_prefer())], device.default_order())` |
| `:159` | square assert (`InvalidLayout`, "Lapack POTRF: A must be square") |
| `:161-166` | `n = a.view().nrow()`; `if n == 0 { return Ok(a.clone_to_mut()); }` |
| `:169-172` | `uplo_call = match layout_order { ColMajor => uplo, RowMajor => uplo.flip() }` |
| `:173-174` | `lda = a.view().testify_ld(layout_order, "A")?; ptr_a = a.view_mut().as_mut_ptr();` |
| `:177-180` | **handle**: `let handle = device.stream().cusolver().ok_or_else(\|\| rstsr_error!(UnImplemented, "cusolver: cuSOLVER is not available on this device"))?;` |
| `:181-183` | **workspace query**: `let mut lwork = 0; unsafe { T::potrf_buffer_size(handle, uplo_call, n, ptr_a, lda, &mut lwork)? };` |
| `:185` | `let lwork = lwork.max(1);` |
| `:186` | **workspace buffer**: `let mut workspace = crate::buffer::CudaBuffer::<T>::new_f(device.stream(), lwork)?;` — typed in `T` (complex elements for complex), passed as `workspace.device_ptr_mut() as *mut T::Atom` (`:197`) |
| `:187` | **info slot**: `let info = InfoSlot::new_f(device.stream(), "Lapack POTRF")?;` |
| `:190-201` | the driver call `unsafe { T::potrf(handle, uplo_call, n, ptr_a, lda, workspace.device_ptr_mut() as *mut T::Atom, lwork, info.device_ptr())? };` |
| `:205` | **report**: `info.report(&device, a.view())?;` |
| `:207` | `Ok(a.clone_to_mut())` |

**`run`** (`:211-213`): `pub fn run(self) -> Result<TensorMutable2<'a, T, DeviceCuda>> { self.internal_run() }`.

Aliases (`:216-220`): `pub type POTRF<'a, T> = POTRF_Builder<'a, T>;` and `SPOTRF/DPOTRF/CPOTRF/ZPOTRF` for the four dtypes.

Everything allocated per call (workspace, info slot) is stream-ordered and dropped before `run` returns; nothing is cached (`cusolver_wrap/doc.md:28-31`).

### `linalg/blas3/trsm.rs` (skimmed)

Same shape on the cuBLAS side. Trait `CublasTrsmScalar: CudaBlasFloat + CublasScalar` (`:22`), table `:46-52` (`cublasStrsm_v2`/`Dtrsm_v2`/`Ctrsm_v2`/`Ztrsm_v2`), impl `:53-89` — the call is wrapped in the handle lock `with_math_mode(blas, None, |h| unsafe { trsm_func(h, …) })?` (`:71-86`) and `crate::cublas_wrap::check("trsm", status)` (`:87`). Struct `TRSM_<'a, 'b, T>` (`:95-115`), `run` (`:122`) walks `b`'s preferred order with `flip_trans`, `internal_run` (`:174`) takes `order: Some(ColMajor)` only, uses `overwritable_convert_with_order(b, ColMajor)?` (`:196`), handle via `a.device().stream().cublas().ok_or_else(…)` (`:202-206`), one `unsafe { T::trsm(…) }` (`:208`), returns `b.clone_to_mut()`. No info slot (BLAS has none).

---

## 3. The machine layer `cusolver_wrap/`

Files: `doc.md`, `error.rs`, `flags.rs`, `handle.rs`, `mod.rs`, `scalar.rs`.

### Is the FFI entirely cudarc re-exports?

**Yes.** There is no hand-written cuSOLVER/cuBLAS `extern "C"` anywhere in rstsr-cuda. Grep for `extern "C"|unsafe extern|link(name|#\[link|libc::|libloading` over the crate yields only:

- CUDA `__global__` kernel sources (`extern "C" __global__ void …` in `kernels_ops.rs`, `kernels/*.rs`, `matmul/drivers/*.rs`) — device code strings, not host FFI;
- one host `extern "C" { static CUTENSOR_COMPUTE_DESC_* … }` block in `cutensor_wrap/compute_desc.rs:43-53` under `#[cfg(not(cutensor_dynamic_loading))]` (data globals cudarc does not bind; `build.rs:34-35` explains);
- a comment at `stream.rs:89` about cudarc's libloading.

So every cuSOLVER symbol used is `cudarc::cusolver::sys::…` (potrf.rs `:16-19`, error.rs `:3`). Under the crate's `fallback-dynamic-loading` feature, cudarc's own wrappers `load::<_F>("cusolverDnDsyevd")` lazily and **panic** on a missing symbol/library — which is why handle creation is wrapped in `catch_unwind` (`stream.rs:119-126`).

### `cusolver_wrap/mod.rs` (10 lines, verbatim)

```rust
#![doc = include_str!("doc.md")]

pub(crate) mod error;
pub(crate) mod flags;
pub(crate) mod handle;
pub mod scalar;

pub(crate) use error::check;
pub(crate) use handle::CusolverHandle;
pub use scalar::CusolverScalar;
```

### `cusolver_wrap/scalar.rs` (`:7-28`, verbatim)

```rust
pub trait CusolverScalar: CudaDType {
    /// The FFI atom type this scalar is passed as: itself, or cudarc's
    /// complex type of the same size (pointer casts only). …
    type Atom;
}

impl CusolverScalar for f32 { type Atom = f32; }
impl CusolverScalar for f64 { type Atom = f64; }
impl CusolverScalar for Complex<f32> { type Atom = cudarc::cusolver::sys::cuComplex; }
impl CusolverScalar for Complex<f64> { type Atom = cudarc::cusolver::sys::cuDoubleComplex; }
```

(Unit test `:36-44` asserts `size_of::<T>() == size_of::<T::Atom>()` for all four.)

### Handle per stream

- `cusolver_wrap/handle.rs:12`: `pub(crate) type CusolverHandle = DnHandle;` (cudarc `cusolver::safe::DnHandle`; thread-safe per the library, **no lock**, unlike cuBLAS). `:15-16`: `pub(crate) fn new_handle(stream: &Arc<CudaStream>) -> Result<Arc<CusolverHandle>> { CusolverHandle::new(stream.clone()).map(Arc::new).map_err(|e| status_error("create handle", e.0)) }`.
- The accessor is **`CudaStreamObj::cusolver(&self) -> Option<&Arc<CusolverHandle>>`** (`stream.rs:119-126`, `pub(crate)`), a `OnceLock<Option<…>>` slot `cusolver_slot` (`:35`) initialised under `catch_unwind`; `None` is cached when the library cannot be loaded. The raw pointer for one library call is `handle.cu()` (cudarc `safe.rs:39` `pub fn cu(&self) -> sys::cusolverDnHandle_t`).
- So in a builder: `device.stream().cusolver()` — there is no `handle(&stream)` free function; `new_handle` is the only one and is only called from the slot.

### `check` / `status_error` (`error.rs`)

```rust
pub(crate) fn status_error(stage: &'static str, status: sys::cusolverStatus_t) -> Error   // :16
pub(crate) fn check(stage: &'static str, status: sys::cusolverStatus_t) -> Result<()>     // :31
```

Mapping table (`:9-15`, `:19-27`): `NOT_SUPPORTED | ARCH_MISMATCH → UnImplemented`, `INVALID_VALUE → InvalidValue`, `ALLOC_FAILED → MemoryError`, `EXECUTION_FAILED | INTERNAL_ERROR → DeviceError`, everything else `→ RuntimeError`; message `format!("cusolver: {stage}: cuSOLVER status {status:?}")`.

### `flags.rs` (13 lines) — the only conversion

```rust
pub(crate) fn uplo(flag: FlagUpLo) -> cudarc::cusolver::sys::cublasFillMode_t {   // :8
    match flag {
        FlagUpLo::U => …CUBLAS_FILL_MODE_UPPER,
        FlagUpLo::L => …CUBLAS_FILL_MODE_LOWER,
    }
}
```

Nothing else: no `jobz` (→ `cusolverEigMode_t`), no `itype` (→ `cusolverEigType_t`), no `side`/`trans`/`diag` on the cuSOLVER side. Those exist only in `cublas_wrap/flags.rs` for the cuBLAS enums.

### `syevjInfo_t` wrapper?

**None in rstsr-cuda** (grep `syevj|syev|sygv|SyevjInfo` over the crate: 0 matches). In cudarc 0.19.10 `cusolver/sys/mod.rs` the raw pieces are bound: `pub type syevjInfo_t = *mut syevjInfo;` (`:42`), `cusolverDnCreateSyevjInfo(info: *mut syevjInfo_t) -> cusolverStatus_t` (`:1565`), `cusolverDnDestroySyevjInfo(info: syevjInfo_t)` (`:2173`), and the `X` setters/getters `cusolverDnXsyevjSetTolerance/SetMaxSweeps/SetSortEig/GetResidual/GetSweeps` (`:5785-5753`). cudarc's `safe.rs` has no RAII wrapper for it (grep: 0 hits), so an RAII guard would be new code in `cusolver_wrap`.

### cuSOLVER routine names actually bound (cudarc `cusolver/sys/mod.rs`)

The legacy API spells the Hermitian eigensolvers **differently for real and complex**:

| dtype | divide-and-conquer | Jacobi | generalized D&C | generalized Jacobi | lines |
|---|---|---|---|---|---|
| f32 | `cusolverDnSsyevd` | `cusolverDnSsyevj` | `cusolverDnSsygvd` | `cusolverDnSsygvj` | 4725/4789/4853/4917 (+`_bufferSize`) |
| f64 | `cusolverDnDsyevd` | `cusolverDnDsyevj` | `cusolverDnDsygvd` | `cusolverDnDsygvj` | 2749/2813/2877/2941 |
| Complex<f32> | `cusolverDnCheevd` | `cusolverDnCheevj` | `cusolverDnChegvd` | `cusolverDnChegvj` | 1101/1165/1229/1293 |
| Complex<f64> | `cusolverDnZheevd` | `cusolverDnZheevj` | `cusolverDnZhegvd` | `cusolverDnZhegvj` | 6559/6623/6687/6751 |

So a `#[duplicate_item]` table for eigh needs **two symbol columns whose stems differ between the real and complex rows** (`syevd`/`heevd`), unlike potrf's uniform stem. Plain `syev`/`sygv` (the CPU entry's `"ev"`/`"gv"` driver names, `rstsr-linalg-traits/src/ref_impl_blas.rs:125,143`) are **not bound** (0 matches), nor does cuSOLVER have them in the legacy API; `syevdx`/`heevdx` are bound (`:2781`, `:1133`, …) and the 64-bit `cusolverDnXsyevd`/`Xsyevd_bufferSize` too (`:5689/:5705`).

Exact signatures (verbatim from cudarc):

```rust
pub unsafe fn cusolverDnDsyevd(handle: cusolverDnHandle_t, jobz: cusolverEigMode_t, uplo: cublasFillMode_t, n: c_int,
    A: *mut f64, lda: c_int, W: *mut f64, work: *mut f64, lwork: c_int, info: *mut c_int) -> cusolverStatus_t            // :2749
pub unsafe fn cusolverDnDsyevd_bufferSize(handle, jobz, uplo, n, A: *const f64, lda, W: *const f64, lwork: *mut c_int) -> cusolverStatus_t  // :2765
pub unsafe fn cusolverDnDsyevj(handle, jobz, uplo, n, A: *mut f64, lda, W: *mut f64, work: *mut f64, lwork, info: *mut c_int, params: syevjInfo_t) -> cusolverStatus_t  // :2813
pub unsafe fn cusolverDnCheevd(handle, jobz, uplo, n, A: *mut cuComplex, lda, W: *mut f32, work: *mut cuComplex, lwork, info) -> cusolverStatus_t  // :1101
pub unsafe fn cusolverDnCheevd_bufferSize(handle, jobz, uplo, n, A: *const cuComplex, lda, W: *const f32, lwork: *mut c_int) -> cusolverStatus_t  // :1117
pub unsafe fn cusolverDnDsygvd(handle, itype: cusolverEigType_t, jobz, uplo, n, A: *mut f64, lda, B: *mut f64, ldb, W: *mut f64, work: *mut f64, lwork, info) -> cusolverStatus_t  // :2877
pub unsafe fn cusolverDnDsygvd_bufferSize(handle, itype, jobz, uplo, n, A: *const f64, lda, B: *const f64, ldb, W: *const f64, lwork: *mut c_int) -> cusolverStatus_t  // :2893
pub unsafe fn cusolverDnZhegvj_bufferSize(handle, itype, jobz, uplo, n, A: *const cuDoubleComplex, lda, B: *const cuDoubleComplex, ldb, W: *const f64, lwork: *mut c_int, params: syevjInfo_t) -> cusolverStatus_t  // :6767

pub enum cusolverEigMode_t  { CUSOLVER_EIG_MODE_NOVECTOR = 0, CUSOLVER_EIG_MODE_VECTOR = 1 }      // :319-322
pub enum cusolverEigType_t  { CUSOLVER_EIG_TYPE_1 = 1, CUSOLVER_EIG_TYPE_2 = 2, CUSOLVER_EIG_TYPE_3 = 3 }  // :332-336
```

Facts that fall out of these signatures:
- `W` is always in the **real** type (`*mut f32` for `C*`, `*mut f64` for `D*`/`Z*`) — the library already speaks `T::Real`; `work` is in `T::Atom` and `lwork` counts `T::Atom` elements, exactly like potrf's `CudaBuffer::<T>` workspace.
- `_bufferSize` takes a `W` pointer (alignment only, as potrf's `a`), so `w` must exist before the query.
- `sygvd` takes **both `A` and `B` as `*mut`** — both are destroyed by the library (B is factored internally).

---

## 4. `T::Real` on the device

### `dtype.rs`

- `CudaDType` (`:18-25`): `Copy + Send + Sync + Debug + 'static` with `CNAME`, `NBYTES`, `INCLUDES`; impls for bool/ints/floats (`:27-45`), f16/bf16 (`:47-55`), `Complex<f32>` → `"rstsr_c32"` and `Complex<f64>` → `"rstsr_c64"` (`:168-175`).
- **`CudaBlasFloat`** (`:220-228`), verbatim:

```rust
pub trait CudaBlasFloat:
    CudaArith + CudaComplexFrom + num::complex::ComplexFloat + num::Num + num::NumCast + Clone + Send + Sync + 'static
{
}
impl CudaBlasFloat for f32 {}  impl CudaBlasFloat for f64 {}
impl CudaBlasFloat for Complex<f32> {}  impl CudaBlasFloat for Complex<f64> {}
```

Its doc (`:215-219`) already anticipates eigh: *"`num::complex::ComplexFloat` names the real type behind a scalar, `T::Real`: an eigensolver writes real eigenvalues for a complex Hermitian input, as the CPU builders do."* So `T::Real` is nameable on every scalar bound the builders use; for real `T`, `T::Real == T`.

### `device.rs` — (a) parameterization

`DeviceCuda` is **one concrete type, not parameterized by `T`** (`:32-37`):

```rust
#[derive(Clone, Debug)]
pub struct DeviceCuda {
    pub(crate) ordinal: Arc<CudaOrdinalObj>,
    pub(crate) stream: Arc<CudaStreamObj>,
    pub(crate) flags: Option<CudaRuntimeFlags>,
    pub(crate) default_order: FlagOrder,
}
```

with blanket impls: `impl<T> DeviceRawAPI<T> for DeviceCuda { type Raw = CudaBuffer<T>; }` (`:227-229`), `impl<T: Copy> DeviceStorageAPI<T> for DeviceCuda` (`:235-287`), `impl<T: Copy> DeviceAPI<T> for DeviceCuda {}` (`:291`). There is **no dtype tied to the device value**; the same `&DeviceCuda` serves every element type.

### (b) Allocating a `CudaBuffer<f64>` / `Tensor<f64, DeviceCuda, _>` from a device serving `Complex<f64>`

There is no `tensor_empty::<R>()` method; creation is the rstsr-core overload-builder API and the element type is inferred from the target tensor type. Three routes, all generic over the element:

1. Raw: `CudaBuffer::<R>::new_f(device.stream(), len)?` (`buffer.rs:52`) — free function of the stream, no dtype at all.
2. Storage via the device: `DeviceCreationAnyAPI<T> for DeviceCuda` (`creation.rs:8-69`, bound `T: Copy + Send + Sync + 'static`): `unsafe fn empty_impl(&self, len) -> Result<Storage<DataOwned<CudaBuffer<T>>, T, Self>>` (`:13`), `fn uninit_impl(&self, len)` (`:49`), `unsafe fn assume_init_impl(storage)` (`:54`), `full_impl` (`:18`), `outof_cpu_vec`/`from_cpu_vec` (`:37/:42`). `DeviceCreationNumAPI<T>` (`:71-88`, bound `T: Num + Copy + Send + Sync + 'static`): `zeros_impl` (`:76`, `CudaBuffer::new_f` + `transfer::memset_zero`) and `ones_impl` (`:82`). `DeviceCreationComplexFloatAPI<T>` (`:188-203`): `linspace_impl`.
3. Tensor level (rstsr-core): `EmptyAPI<(T, D)> for (D, &B)` / `(D, FlagOrder, &B)` / `(Layout<D>, &B)` with `B: DeviceAPI<T> + DeviceCreationAnyAPI<T>` (`rstsr-core/src/tensor/creation.rs:484-497`, `:470-482`, `:453-468`); the result type is `Tensor<T, B, IxD>` so `T` is chosen by annotation/inference — `let w: Tensor<f64, DeviceCuda, IxD> = zeros_f((shape, &device))?;` on a `&DeviceCuda` that is serving `Complex<f64>` compiles (the CPU eigh entry does exactly this with `T::Real`, `rstsr-linalg-traits/src/blas_impl/eigh.rs:41-42`).

Caveat for generic code (documented at `reduce_ops.rs:71-75`): when the element is a **projection** like `T::Real` or `B::TOut`, the `DeviceRawAPI<T::Real, Raw = CudaBuffer<T::Real>>` + `DeviceRawAPI<MaybeUninit<T::Real>, Raw = CudaBuffer<MaybeUninit<T::Real>>>` + `DeviceCreationAnyAPI<T::Real>` bounds must be **spelled on the impl**, they are not inferred; and `T::Real` must itself carry `CudaDType` (`nan_words`, poison kernel) and `Num + Copy + Send + Sync + 'static` (`zeros_impl`).

### (c) Existing CUDA ops producing a real-typed tensor from complex input

Yes — two families, with the bounds spelled out:

Elementwise, `operators.rs:514-522`:
```rust
impl<T, D> OpAbsAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceRawAPI<MaybeUninit<T::AbsOut>, Raw = CudaBuffer<MaybeUninit<T::AbsOut>>>,
    T: CudaDType + crate::dtype::CudaComplexFrom + ExtNum<AbsOut: CudaDType>,
    D: DimAPI,
{
    type TOut = T::AbsOut;
    fn op_muta_refb(&self, a: &mut CudaBuffer<MaybeUninit<T::AbsOut>>, la: &Layout<D>, b: &CudaBuffer<T>, lb: &Layout<D>) -> Result<()>
```
`OpRealAPI` (`:549-576`) and `OpImagAPI` (`:578-611`) are identical in shape. `<Complex<T> as ExtNum>::AbsOut = <Complex<T> as ComplexFloat>::Real` (`rstsr-dtype-traits/src/ext_num.rs:481`), i.e. `c64.abs()`/`.real()` give `Tensor<f64, DeviceCuda, _>` — the shared eigh tests rely on this (`fingerprint(&v.abs())`). The tensor tier that allocates the `TOut` buffer is `rstsr-core/src/tensor/operators/op_unary_common.rs:182-202`: bounds `B: DeviceAPI<T> + DeviceAPI<B::TOut>, B: OpAPI<T, D> + DeviceCreationAnyAPI<B::TOut>`; body `device.uninit_impl(la.bounds_index()?.1)?`, `device.op_muta_refb(storage_a.raw_mut(), &la, self.raw(), lb)?`, `unsafe { B::assume_init_impl(storage_a) }?`.

Reductions with a distinct accumulator: `OpSumDtypeAPI<T, TOut, D>` (`reduce_ops.rs:352-370`, e.g. complex in / f64 out) and `OpCountNonZeroAPI<T, D>` with `type TOut = usize` (`:468-493`); the shared helper `reduce_axes_impl<TIn, TOut>` (`:77-93`) is the precedent for the bound list. Note `OpL2NormAPI` and var/std are **real-only** on CUDA (`:254-263`, `:260-262`: *"A complex operand needs `|x|²` in the fold and a real output buffer: not wired up"*) — so there is no complex→real `l2_norm`/`norm` yet.

Assignment into a real-typed stack slice (what the CPU entry does with `w`): `impl<TC, TA, D> OpAssignAPI<TC, D, TA> for DeviceCuda` (`assignment.rs:81`) and `OpAssignArbitaryAPI<TC, DC, DA, TA>` (`:114`) — generic in both types.

### (d) `CudaBuffer<T>` allocation (`buffer.rs`)

Fully generic in the element: `pub struct CudaBuffer<T> { pub(crate) slice: CudaSlice<u8>, pub(crate) len: usize, pub(crate) _m: PhantomData<*const T> }` (`:24-28`) — allocation is **byte-based**: `pub fn new_f(stream: &Arc<CudaStreamObj>, len: usize) -> Result<Self>` (`:52`) does `len.checked_mul(size_of::<T>())`, then `stream.inner().alloc::<u8>(byte_len)` (cudarc's stream pool; `null()` for `len == 0`), `map_driver_result_alloc`. `new` is the panicking twin (`:47`). No `T` bound at all (POD enforced where bytes cross the host, `:22-23`). Pointer accessors: `device_ptr(&self) -> *const T` (`:87`), `device_ptr_on(exec)` (`:97`) with the read-event guard `read_ptr_on(&self, exec) -> (*const T, SyncOnDrop)` (`:114`), `device_ptr_mut(&mut self) -> *mut T` (`:129`), `view_as<U: 'static>` (`:139`), `alloc_stream()` (`:154`), `leak_ptr` (`:162`). `Clone` is a deep D2D copy (`:181-206`). `alloc_trace`: `static ALLOC_TRACE: AtomicIsize` (`:35`, feature `alloc_trace`), `pub fn alloc_trace_delta() -> isize` (`:40`), +1 in `new_f`/`clone_f`, −1 in `Drop` (`:224-231`).

Host transfer helpers used by the info contract (`transfer.rs`): `d2h_full<T: Copy>(raw: &CudaBuffer<T>) -> Result<Vec<T>>` (`:69`), `memset_zero<T>(raw: &CudaBuffer<T>) -> Result<()>` (`:130`), `h2d_full<T: Copy>(device, vec) -> Result<CudaBuffer<T>>` (`:90`), `dtod_full` (`:108`).

---

## 5. The entries `linalg/func_impl/`

Files: `cho_factor.rs`, `cholesky.rs`, `cho_solve.rs`, `mod.rs`, `solve_triangular.rs`. `mod.rs:1-5`: *"one file per function, each a line-for-line twin of `blas_impl/<function>.rs` in `rstsr-linalg-traits` … The BLAS devices include those files by symlink; here they are real files, since the bodies name the CUDA builders and the CUDA device type."*

### `cholesky.rs` (read in full)

Stack-walking device-facing entry (`:28-58`), verbatim:

```rust
pub fn blas_impl_cholesky_f<T>(
    a: TensorReference<'_, T, DeviceCuda, IxD>,
    uplo: Option<FlagUpLo>,
) -> Result<TensorMutable<'_, T, DeviceCuda, IxD>>
where
    T: CusolverPotrfScalar,
{
    let device = a.device().clone();
    let order = device.default_order();
    let stack = StackLayout::new(a.layout(), 2, order)?;
    let inner_shape = stack.inner_shape();
    rstsr_assert_eq!(inner_shape[0], inner_shape[1], InvalidLayout, "cholesky: the matrix must be square, got {}x{}", …)?;
    let mut converted = overwritable_convert_with_order(a, order)?;
    let converted_stack = StackLayout::new(converted.view().layout(), 2, order)?;
    for i in 0..stack.len() {
        let slice = stack_slice_at_mut(converted.view_mut(), &converted_stack, i)?.into_dim::<Ix2>();
        // a failed slice is reported by its stack index
        let result = with_slice_index(i, || ref_impl_cholesky_f(slice.into(), uplo))?;
        result.clone_to_mut();
    }
    Ok(converted)
}
```

The `LinalgAPI` impls (the trait is `pub trait LinalgAPI<Inp> { type Out; fn func_f(self) -> Result<Self::Out>; fn func(self) -> Self::Out }`, `rstsr-linalg-traits/src/traits_def.rs:50-59`, instantiated for `EighAPI`/`eigh_f` at `:18` and `EigvalshAPI`/`eigvalsh_f` at `:20`):

```rust
#[duplicate_item(
    ImplType                          Tr                               ;
   [T, D, R: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<R, T, DeviceCuda, D> ];
   [T, D                           ] [TensorView<'_, T, DeviceCuda, D>];
)]
impl<ImplType> CholeskyAPI<DeviceCuda> for (Tr, Option<FlagUpLo>)       // cholesky.rs:60-75
where
    T: CusolverPotrfScalar,
    D: DimAPI,
{
    type Out = Tensor<T, DeviceCuda, D>;
    fn cholesky_f(self) -> Result<Self::Out> {
        let (a, uplo) = self;
        Ok(blas_impl_cholesky_f(a.view().to_dyn().into(), uplo)?.into_owned().into_dim::<D>())
    }
}

#[duplicate_item(ImplType Tr; [['a, T, D] [TensorMut<'a, T, DeviceCuda, D>]]; [[T, D] [Tensor<T, DeviceCuda, D>]];)]
impl<ImplType> CholeskyAPI<DeviceCuda> for (Tr, Option<FlagUpLo>)       // :77-94
{ type Out = Tr; fn cholesky_f(self) -> Result<Self::Out> {
        let (mut a, uplo) = self;
        let result = blas_impl_cholesky_f(a.view_mut().into_dim::<IxD>().into(), uplo)?;
        result.clone_to_mut();
        Ok(a) } }
```

Sub-args (`:100-113`, `:115-133`) forward to the full form with `None`/explicit `uplo`. Differences from the CPU entry are exactly two (`linalg/doc.md:125-127`): `R: DataAPI<Data = Vec<T>>` → `R: DataAPI<Data = CudaBuffer<T>>`, and no `LapackDriverAPI` bound (the scalar bound sits on the reference impl).

`cho_solve.rs` is the two-input precedent (`:60-89`): `TensorView` factor `c` + `TensorReference` `b`, `solve_plan(c.shape(), b.shape(), order, "cho_solve")?`, then `solve_stack_f(c, b, &plan, order, |c_slice, b_slice| { ref_impl_cho_solve_f(c_slice, uplo, b_slice.into())?; Ok(()) })` — batch broadcast handled by the shared `rstsr_linalg_traits::stack` helpers (`stack.rs:194 solve_plan`, `:287 solve_stack_f`, `:114 stack_slice_at`, `:132 stack_slice_at_mut`, `:29 stack_shape`). It carries no info slot (`doc.md:134`: "The solve entries carry no `info` and skip it").

### How `overwritable_convert` yields the output (rstsr-core)

`TensorMutable<'a, T, B, D>` = `Owned(Tensor) | Mut(TensorMut) | ToBeCloned(TensorMut, Tensor)` (`rstsr-core/src/tensor/tensor_mutable.rs:16-28`). `overwritable_convert_with_order` (`:225-245`): a reference input → `Owned(overwritable_copy(&view, order)?)` (fresh contiguous buffer gathered by the device's assignment primitives, `:178-199`); a mutable input already in `order` → `Mut` (in place); otherwise → `ToBeCloned(a, fresh)`, written back by `clone_to_mut()` (`:88-96`). Bounds: `B: DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D> + OpAssignAPI<T, D>`. So the "output" of an in-place entry is the input's own buffer — nothing is allocated for `T`-typed results; a `T::Real` output has **no** such path and must be allocated explicitly.

### `ref_impl_blas.rs` — per-matrix reference impl and `nthreads`

```rust
pub fn ref_impl_cholesky_f<T>(a: TensorReference<T, DeviceCuda, Ix2>, uplo: Option<FlagUpLo>) -> Result<TensorMutable<T, DeviceCuda, Ix2>>  // :19-38
where T: CusolverPotrfScalar,
{
    let device = a.device().clone();
    let uplo = uplo.unwrap_or_else(|| match device.default_order() { RowMajor => Lower, ColMajor => Upper });
    let task = || POTRF::default().a(a).uplo(uplo).build()?.run();
    let mut result = task()?;
    match uplo { Upper => triu(result.view_mut()), Lower => tril(result.view_mut()) };
    Ok(result.clone_to_mut())
}
```

`nthreads` handling: **none** — the CPU's `device.with_blas_num_threads(nthreads, task)` pin is dropped, `task()` is called directly (`doc.md:39`: "`device.with_blas_num_threads(nthreads, task)` … → `task()` directly — no host thread pool on the device path"). Compare the CPU `ref_impl_eigh_simple_f` (`rstsr-linalg-traits/src/ref_impl_blas.rs:110-157`): `let nthreads = device.get_current_pool().map_or(1, |p| p.current_num_threads());` (`:119`) and each driver arm `device.with_blas_num_threads(nthreads, task)?` (`:127, :131, :144, :148`); driver names `"gv"|"gvd"` when `b.is_some()` (default `"gvd"`, `:123`) and `"ev"|"evd"` otherwise (default `"evd"`, `:140`); returns `(Tensor<T::Real, B, Ix1>, Option<TensorMutable<'a, T, B, Ix2>>)` with `None` for `eigvals_only`.

---

## 6. Info contract

### `linalg/info.rs` (68 lines, read in full)

```rust
pub struct InfoSlot { buf: CudaBuffer<i32>, routine: &'static str }                      // :13-16

impl InfoSlot {
    pub(crate) fn new_f(exec: &Arc<CudaStreamObj>, routine: &'static str) -> Result<Self> {  // :21-25
        let buf = CudaBuffer::new_f(exec, 1)?;
        crate::transfer::memset_zero(&buf)?;          // "the pool may hand back dirty memory"
        Ok(Self { buf, routine })
    }
    pub(crate) fn device_ptr(&self) -> *mut i32 { self.buf.device_ptr() as *mut i32 }  // :28-30

    pub(crate) fn report<T: CudaDType>(&self, device: &DeviceCuda, a: TensorView<'_, T, DeviceCuda, Ix2>) -> Result<()> {  // :39-67
        if device.flags().linalg_check_info {
            let v = crate::transfer::d2h_full(&self.buf)?[0];
            if v != 0 {
                rstsr_raise!(InvalidValue, "cuda linalg: {} failed at slice {} (info = {v})", self.routine, slice_index())?;
            }
            Ok(())
        } else if let Some(slot) = device.stream().linalg_poison() {
            crate::kernels::poison::poison_and_mark(device, &self.buf, a, routine_id(self.routine), slot.buf(), slice_index())
        } else {
            Ok(())
        }
    }
}
```

Module doc (`:1-3`): "A nonzero `info` is a failure (every routine translated so far; `getrf` would need a rule)."

### `linalg/poison.rs` (120 lines, read in full)

- `pub(crate) fn routine_id(name: &'static str) -> i32` (`:15-24`): first-use assignment into a process-global `Mutex<Vec<&'static str>>` (`:35-38`) — **no closed list; a new routine name needs no registration**. `routine_name(id)` (`:27-33`).
- `thread_local! { static SLICE_INDEX: Cell<usize> = const { Cell::new(0) }; }` (`:40-43`).
- `pub(crate) fn with_slice_index<R>(i: usize, f: impl FnOnce() -> R) -> R` (`:49-58`): sets `SLICE_INDEX` to `i`, runs `f`, restores the previous value through a `Restore` drop guard ("including on an early `?`").
- `pub(crate) fn slice_index() -> usize` (`:61-63`).
- `#[derive(Debug)] pub struct PoisonSlot { buf: CudaBuffer<i32> }` (`:67-70`); `new_f(exec)` allocates 4 `i32` and memsets zero (`:74-78`); `buf(&self) -> &CudaBuffer<i32>` (`:80-82`). One per stream: `CudaStreamObj::linalg_poison(self: &Arc<Self>) -> Option<&Arc<PoisonSlot>>` (`stream.rs:109-111`, slot `linalg_poison_slot: OnceLock<Option<Arc<PoisonSlot>>>` at `:39`).
- `pub struct LinalgPoison { pub routine: &'static str, pub slice: usize, pub info: i32 }` (`:86-94`, `Clone + Copy + Debug + PartialEq + Eq`).
- `pub fn poisoned_f(device: &DeviceCuda) -> Result<Option<LinalgPoison>>` (`:99-113`): `d2h_full(slot.buf())?` (one synchronizing read), `memset_zero(slot.buf())?` (async clear ordered after the read), `vals[0] != 0` → `Some(LinalgPoison { routine: routine_name(vals[1])?, slice: vals[2].max(0) as usize, info: vals[3] })`. `pub fn poisoned(device) -> Option<LinalgPoison>` (`:118-120`) = `poisoned_f(device).ok().flatten()`. Both re-exported `linalg/mod.rs:13`, `prelude.rs` `rstsr_funcs`, and `LinalgPoison` in `rstsr_structs`.

### `kernels/poison.rs` (85 lines)

The kernel (`:14-42`) is **2-D and single-tensor**: `rstsr_linalg_poison(const int* info, @T@* data, rstsr_usz n_slice, rstsr_usz cols, rstsr_usz stride_row, rstsr_usz stride_col, int routine, int* slot, rstsr_u64 nan_a, rstsr_u64 nan_b, rstsr_usz slice_base)`; it returns early on `info[0] == 0`, does `atomicExch(&slot[0], 1)` with "first failure wins" (`:24-28`, records `slot[1]=routine, slot[2]=slice_base, slot[3]=v`), then NaN-fills `n_slice = rows*cols` elements by `(stride_row, stride_col)` using a byte-copied pattern from `nan_words::<T>()`.

```rust
pub(crate) fn poison_and_mark<T: CudaDType>(device: &DeviceCuda, info: &CudaBuffer<i32>, a: TensorView<'_, T, DeviceCuda, Ix2>,
    routine: i32, slot: &CudaBuffer<i32>, slice_base: usize) -> Result<()>      // :52-59
```

`nan_words<T: CudaDType>() -> (u64, u64)` (`linalg/util.rs:9-17`): by `size_of::<T>()` and `CNAME == "rstsr_c32"` — 4 B → f32 NaN, 8 B c32 → two f32 NaNs, 8 B → f64 NaN, else two f64 NaNs. Works for `T::Real` (f32/f64 are `CudaDType`).

**Which outputs get NaN-filled: exactly ONE 2-D tensor per `report` call** — the one passed as `a.view()`. Consequences for eigh:
- `w` (1-D `T::Real`) and `v` (2-D `T`) are two outputs; `report` must be called per output, or the kernel/`report` extended to take several views (one launch). The `atomicExch` guard makes repeated calls safe (same routine/slice, first wins), but each call is a separate launch today. A 1-D `w` does not fit the 2-D kernel as-is (needs a `[1, n]` reshape view or a 1-D variant).
- For the generalized form, `a` and `b` are **inputs** that the library destroys. The CPU generalized entry takes both as read-only `TensorView`s and allocates fresh `w` and `v` (`blas_impl_eigh_generalized_f`, `rstsr-linalg-traits/src/blas_impl/eigh.rs:62-123`), so on CUDA the twin must copy each slice before `sygvd` (the builder's `overwritable_convert` on `TensorReference`s does this), and the poison should target `w`/`v`, never the caller's `a`/`b`. The standard CPU entry (`:18-54`) passes the converted `slice` (in-place when mutable and in order) — the caller's buffer *is* `v`, and the shared test asserts it (`func_f64/eigh.rs:31-33`: after `eigh(a.view_mut())`, `fingerprint(&a.abs())` equals the eigenvector fingerprint).
- Under `linalg_check_info` the raise happens before any fill; the CPU entry then leaves `w` zeroed and `v` whatever the library left.

### `linalg_check_info` flag (`src/flags.rs`)

```rust
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct CudaRuntimeFlags { …                                    // :25-27
    /// Opt-in check of the linalg `info` values: …
    pub linalg_check_info: bool,                                   // :59-65
}
```
Default `false` (`:85`, `:105`). Resolved at launch: `DeviceCuda::flags(&self) -> CudaRuntimeFlags { self.flags.unwrap_or_else(flags::default_flags) }` (`device.rs:133-135`); per-device override via `with_flags(self, flags) -> Self` (`:149-152`) / `set_flags_override` (`:143-145`); globals `default_flags()`/`set_default_flags()` (`flags.rs:109-117`). Note `same_device` compares flags **as stored** (`device.rs:212-216`), so a `with_flags` clone is a different device for device-match purposes.

---

## 7. Tests

### `tests/entry_linalg_cuda.rs` (10 lines)
`pub use rstsr_cuda::prelude::DeviceCuda as DeviceBLAS;` (`:8`), `mod linalg_func;` (`:10`). No tests of its own; it compiles the symlinked shared body.

### `tests/entry_develop/main.rs`
`require_cuda!` macro (prints `skipping: no CUDA device visible` and returns when `rstsr_cuda::registry::is_available()` is false, `:9-16`); `host_nd<'a, T, Tr, B, D>(&TensorAny<Tr, T, B, D>) -> Vec<T>` row-major D2H gather (`:20-29`, bounds include `DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D>`); `witness_live()`/`witness![expected, msg, expr]` under `alloc_trace` (`:32-47`); `mod test_linalg_builders; mod test_linalg_entries;` (`:54-55`).

### `test_linalg_builders.rs` — test functions
`potrf_reconstructs_both_orders_and_triangles` (:85), `trsm_solves_both_orders_and_sides` (:114), `trsm_conj_trans_complex_both_orders` (:170), `potrf_info_contract_poison_then_check` (:216), `potrf_f32_and_complex` (:243), `builders_write_back_mutable_inputs` (:284), `builders_own_what_the_cpu_result_owns` (:325, `#[cfg(feature = "alloc_trace")]`), `failed_allocation_leaves_the_witness_unchanged` (:366, `alloc_trace`). Model: "validated by construction (the LAPACK test-suite model)" (`:1-5`); helpers `upload<T: CudaDType>`, `eye`, `spd_f64`, `indefinite_f64`, `lower_system`. The info test (`:216-240`) asserts default policy → all-NaN slice + `("Lapack POTRF", 0)` + `info > 0` + query clears; then `dev.clone().with_flags(flags)` with `linalg_check_info = true` → `RSTSRError::InvalidValue`, slot stays clean.

### `test_linalg_entries.rs` — test functions
`entries_record_the_first_failed_slice` (:67), `check_info_flag_raises_through_the_entries` (:122), `entries_serve_f32_and_c32` (:154), `failed_f32_and_c32_slices_are_nan_in_both_components` (:192), `non_pd_c64_default_policy_and_flag` (:234), `solve_entries_are_silent_on_a_singular_factor` (:261), `entries_own_what_the_cpu_result_owns` (:276, `alloc_trace`). Helpers `matrix(ok, k, n)`, `stack(dev, slots, n)`, `slot(t, k, order)`.

### The hooks mechanism (shared conformance body)

Location: `rstsr-blas-traits/src/blas_tests_impl/linalg_func/` — `mod.rs` (shared helpers `host`, `stacked`, `stack_tensor`, `called_triangle`, `other_triangle`, `:11-91`), `func_f64/`, `func_c64/`, plus two Python validation scripts. Each device crate symlinks the per-function files and writes its **own** `func_f64/mod.rs`/`func_c64/mod.rs` listing the `mod`s it compiles and defining the hooks the shared tests call via `use super::*`:

- `raising_device(device: &DeviceBLAS) -> DeviceBLAS` — the BLAS crates: `device.clone()` (`func_f64/mod.rs:50-52`); CUDA: `flags.linalg_check_info = true; device.clone().with_flags(flags)` (`tests/linalg_func/func_f64/mod.rs:20-24`, c64 `:32-36`). Used only by `cho_factor.rs` (`func_f64/cho_factor.rs:373`, c64 `:310`).
- `general_solve_oracle(a: TensorView<'_, T, DeviceBLAS, Ix2>, b: TensorView<'_, T, DeviceBLAS, impl DimAPI>) -> Option<Tensor<T, DeviceBLAS, IxD>>` — BLAS: `Some(rt::linalg::solve_general((a, b)))`; CUDA: `None` ("CUDA has no general (or symmetric) solve: `None` leaves the residual as the check", `func_f64/mod.rs:28-33`, c64 `:40-45`). Used by `cho_solve.rs` only.
- `symmetric_solve_oracle` (f64 only, `func_f64/mod.rs:35-40`; CUDA returns `None`).

**`eigh.rs`/`eigvalsh.rs` in the shared body: yes, both exist in both dtype dirs**, and they call **no hook** (they use `DeviceBLAS::default()` directly; grep confirms `raising_device|*_oracle` appear only in `cho_factor.rs`/`cho_solve.rs`):

| file | tests |
|---|---|
| `func_f64/eigh.rs` (175 lines) | `test_eigh` (1024×1024, default/Upper/`(a,b)`/`(a,b,Upper,3)`/`view_mut()` overwrites `a`, fingerprint golden values `:11-33`), `test_eigh_nd` (RowMajor stack `[3,n,n]`, `A V = V diag(W)`, `Vᵀ V = I`, in-place), `test_eigh_nd_col_major` (`[n,n,3]`), `test_eigh_nd_generalized` (same batch, broadcast `b` with batch `(1)`, `itype = 3`) |
| `func_f64/eigvalsh.rs` (96 lines) | `test_eigvalsh` (golden fingerprints `:10-27`), `test_eigvalsh_nd`, `test_eigvalsh_nd_col_major` |
| `func_c64/eigh.rs` (33 lines) | `test_eigh` (c64 golden values; `fingerprint(&w)` on the real `w`, `fingerprint(&v.abs())`) |
| `func_c64/eigvalsh.rs` (28 lines) | `test_eigvalsh` |
| `func_c64/generalized_eigh.rs` (46 lines) | `test_generalized_eigh` (itype 1/2/3 × Lower/Upper golden values) |

(There is no `func_f64/generalized_eigh.rs`; the f64 generalized coverage is `test_eigh_nd_generalized` inside `eigh.rs`. `eig.rs`, `eigvals.rs` also exist — out of scope.) So wiring consists of `mod eigh; mod eigvalsh;` (+ c64 `mod generalized_eigh;`) in the two CUDA `mod.rs` files and the corresponding per-file symlinks; no new hook is needed for the existing shared tests, but `fingerprint(&w)` on CUDA requires `DeviceCuda: DeviceCreationComplexFloatAPI<f64> + OpCosAPI<f64, IxD> + DeviceMatMulAPI<…>` (`rstsr-core/src/dev_utilities/mod.rs:48-60`), all implemented. `tests/README.md:56-75` documents the body and the hooks; `:141` the run command (`--test-threads=1`).

---

## 8. Docs declaring `eigh`/`eig` as gaps

`src/lib.rs`:
- `:50` (coverage table row, linalg): "… and the `rt::linalg` entries `solve_triangular`, `cholesky`, `cho_factor`, `cho_solve` (`f32`/`f64`/`c32`/`c64`; cuBLAS `trsm`, cuSOLVER `potrf`; failure policy below)".
- `:65-68` (under "**Absent, and why** — these are deliberate, not pending"): *"- the `rt::linalg` surface beyond the four entries above (`lu`, `qr`, `svd`, `eigh`, `eig`, `schur`, `lstsq`, the matrix functions, the norms): not translated yet. Most have a cuSOLVER routine (`eig` only through the 64-bit `X` API); cuSOLVER has no Schur form and no rank-revealing least squares (`gelsd`), which need another route."*
- `:124-125`: test commands for `entry_linalg_cuda` ("the shared linalg conformance files of the four entries, on CUDA") and `entry_develop test_linalg`.
- `:109-117`: the "Linalg: failures without a synchronization" section (poison policy).

`src/linalg/doc.md`:
- `:5-13` path table lists only `blas3::trsm`, `lapack_solve::potrf`, `ref_impl_blas`, `func_impl`, `info`/`poison`/`kernels/poison.rs`, `util`, `outer`/`cross`.
- `:97-115` "Info and poison" and `:117-135` "Entries": *":119 The four entries `cholesky`, `cho_factor`, `cho_solve` and `solve_triangular` are line-for-line twins…"*, *":134 The solve entries carry no `info` and skip it."*
- `:80-95` memory-contract table (allocations/memsets/launches per builder call; potrf: 2 allocations — workspace, info slot — 1 memset, 1 poison launch).
- No mention of `eigh`/`eig` anywhere in `doc.md` (grep: 0) — only `lib.rs:65-66` names them as gaps. `dtype.rs:215-219` is the one place that already speaks of the eigensolver's `T::Real`.

---

## 9. What would make a `T::Real` output or the binding awkward (summary)

1. **Two symbol stems in one `duplicate_item` table**: cudarc binds `Ssyevd/Dsyevd` but `Cheevd/Zheevd` (same for `evj`, `gvd`, `gvj`); potrf's table has one stem. The CPU `"ev"`/`"gv"` driver names have no bound cuSOLVER legacy routine (only `evd`/`evj`/`gvd`/`gvj`/`evdx`/`hegvdx` and the `Xsyevd` 64-bit API).
2. **No `jobz`/`itype` flag conversions** exist in `cusolver_wrap/flags.rs` (only `uplo`); `cusolverEigMode_t`/`cusolverEigType_t` are plain cudarc enums.
3. **`syevjInfo_t`**: raw create/destroy are bound in cudarc, but there is no RAII wrapper anywhere; the `evj`/`gvj` drivers need new `cusolver_wrap` code (per-call create/destroy or a per-stream `OnceLock` slot like the handle). The buffer-size query for `evj` also takes `params`.
4. **`W` must exist before the workspace query** (`_bufferSize` takes `W: *const T::Real`), so the per-call order is: allocate `w` → query → allocate workspace (`CudaBuffer::<T>`, `lwork` in `T::Atom`) → info slot → call → report.
5. **`InfoSlot::report` NaN-fills exactly one 2-D `TensorView<T, Ix2>`**; eigh has two outputs, one of them 1-D real. Either two `report` calls (two launches; the `atomicExch` first-wins guard makes it correct) or an extension of `report`/the kernel to several views and a 1-D shape. The real `w` needs `T::Real: CudaDType` for `nan_words`/the kernel.
6. **Allocating `w`**: the device is dtype-agnostic (`impl<T: Copy> DeviceAPI<T> for DeviceCuda`), so `zeros_f((shape, &device))` typed as `Tensor<T::Real, DeviceCuda, IxD>` works — the CPU entry's exact code (`eigh.rs:41-42`, `eigvalsh.rs:39-40`) — but the builder/entry impls must spell the `T::Real` projections explicitly (`DeviceRawAPI<T::Real, Raw = CudaBuffer<T::Real>> + DeviceRawAPI<MaybeUninit<T::Real>, …> + DeviceCreationAnyAPI<T::Real> + DeviceCreationNumAPI<T::Real>`, `T::Real: CudaDType + Num + Copy + Send + Sync + 'static`), per `reduce_ops.rs:71-75` / `operators.rs:514-520`. Per-slice `w_slice.assign_f(w_i)` is a launch per slice; `zeros_f` adds one memset per entry call.
7. **Generalized form**: `sygvd` destroys both `A` and `B` (`*mut`), while the CPU contract takes both read-only and allocates fresh `w`/`v` with per-slice `assign_f` (`eigh.rs:107-121`); on CUDA the twin needs per-slice copies of `a` and `b` (via `overwritable_convert` on `TensorReference`s) and must not poison the caller's inputs.
8. **`EighArgs_`/`EighArgs`** (`traits_def.rs:335-361`) are usable from CUDA (bound only `T: BlasFloat, B: DeviceAPI<T>`), but `ref_impl_eigh_simple_f` is bound `B: LapackDriverAPI<T>` (`ref_impl_blas.rs:110-116`) — the CUDA twin must provide its own `ref_impl_eigh_*` with `task()` directly (no `with_blas_num_threads`).
9. **`nthreads`**: none on the device path (`doc.md:39`).
10. The shared tests need **no new hooks** for eigh (`raising_device`/oracles are used only by `cho_factor`/`cho_solve`), and golden fingerprints are dtype-specific constants already in the shared files.

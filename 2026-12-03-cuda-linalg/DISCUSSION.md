# CUDA linalg — how I would shape it (pre-grill discussion)

Discussion for the owner, 2026-12-03. Baselines in [README.md](README.md).
Everything below was read from source at those commits; where I infer instead
of having read, the text says so. Code blocks are **sketches** to make a shape
concrete, not proposals to paste.

The question on the table: take `dtrsm` (the BLAS routine under
`solve_triangular`) and `dpotrf` / `dpotri` (the LAPACK routines under the
Cholesky entries) and say how the **CUDA device FFI wrapper**, the
**low-level implementation** and the **high-level API** should be shaped,
using the OpenBLAS device as the reference for "how the other devices do it".

## 0. The short version

1. The CPU side is four layers: FFI crate → raw thunk (`driver_impl/*`) →
   builder (`TRSM_`, `POTRF_`) → linalg entry (`blas_impl/*.rs`, symlinked
   into each device). One line locks CUDA out of the middle two:
   `BlasDriverBaseAPI<T>` pins `Raw = Vec<T>`.
2. The **high-level API needs no new surface**: the 38 `LinalgAPI` traits are
   device-generic already, so `rt::cholesky`, `rt::solve_triangular`,
   `rt::cho_factor`, `rt::cho_solve` work on CUDA tensors as soon as
   `DeviceCuda` implements the traits for its argument tuples.
3. For the **low-level implementation** I would keep the CPU tier names and
   roles (`TRSMDriverAPI<T>`, `POTRFDriverAPI<T>`, same signatures, same
   builders) and let `DeviceCuda` implement the per-routine driver traits
   directly — after **narrowing the builders' bounds** from
   `BlasDriverBaseAPI<T>` to the handful of core ops they actually use (a
   non-breaking change: every CPU device satisfies the narrower bound). The
   layout policy in those builders (the zero-copy `uplo` flip, the
   reversed-axes TRSM trick, `testify_ld`, `overwritable_convert`) is the
   subtle, already-debugged part; it should be shared, not mirrored.
4. The one thing that has no CPU counterpart: cuSOLVER reports `info` **in
   device memory**. That forces a split the CPU tier never needed —
   *enqueue* (async, device-side info) vs *commit* (read-back + error map) —
   and a policy for when the commit happens. My position: one read-back per
   call (not per slice), synchronous by default for error parity; TRSM has no
   info at all, so `solve_triangular` is fully async.
5. For the **FFI wrapper**: cudarc 0.19.10 already binds everything wave 1
   needs (`cusolver` feature; `cublas` already in use). No new `rstsr-ffi`
   crate; the wrapper layer is a small `cusolver_wrap` module shaped like
   `cutensor_wrap` (RAII handle per stream, status → `Error`, workspace and
   info slots, cached `_bufferSize`).
6. The linalg **entry bodies** for CUDA are new (batch-aware, async), the
   **tuple-overload tables** are duplicated textually parallel to
   `blas_impl/` for now, and the stack walker (`StackLayout`,
   `stack_slice_at_mut`) is reused as is — it is already device-generic.
7. After the first three routines the rest is a recipe (§5); the real
   decisions are the seven questions in §6.

## 1. How the CPU side is shaped today

### 1.1 The four layers, with the files for `dtrsm` and `dpotrf`

```
tier 3  linalg entry      rstsr-linalg-traits/src/blas_impl/{cholesky,solve_triangular,cho_factor,cho_solve}.rs
        (API impls)       symlinked into crates-device/rstsr-openblas/src/linalg_auto_impl/<fn>.rs
                         impl CholeskyAPI<DeviceBLAS> for (Tr, Option<FlagUpLo>)      <- tuple overloads
                         blas_impl_cholesky_f -> stack walk -> ref_impl_cholesky_f    <- generic B: LapackDriverAPI<T>

tier 2  builder           rstsr-blas-traits/src/blas3/trsm.rs      TRSM_  + TRSMDriverAPI<T>
        (layout policy)   rstsr-blas-traits/src/lapack_solve/potrf.rs  POTRF_ + POTRFDriverAPI<T>
                         TRSM::default().a(a).b(b).build()?.run()  ->  B::driver_trsm(ColMajor, ..)

tier 1  raw thunk         rstsr-blas-traits/driver_impl/{cblas,lapack,lapacke}/...   (symlinked into every device crate)
        (pointer FFI)     impl TRSMDriverAPI<T> for DeviceBLAS { lapack_ffi::cblas::cblas_dtrsm(..) }

tier 0  FFI crate         rstsr-ffi/rstsr-{openblas,lapack,mkl,...}-ffi   (bindgen of the vendor headers)

seal    rstsr-blas-traits/src/trait_def.rs: BlasDriverBaseAPI<T>  (pins Raw = Vec<T>, rayon, BlasThreadAPI, ~50 op bounds)
                                   LapackDriverAPI<T>: BlasDriverBaseAPI + BlasDriverAPI + 20 driver traits
```

The seam the design hangs on is between tier 2 and tier 1: the
`XxxDriverAPI<T>` traits. Builders call them; device crates implement them.

### 1.2 What each tier actually does for TRSM and POTRF

The **builders carry the layout policy**; this is the part worth keeping.

`TRSM_::run()` ([blas3/trsm.rs](../../../rstsr/rstsr-blas-traits/src/blas3/trsm.rs)):

- default `uplo` from the device order (`RowMajor => Lower`, `ColMajor =>
  Upper`) — the owner's "default triangle follows the device order" rule;
- one order per call, voted by `b` (`get_output_order`), *not* the device
  default: a `(N, 1)` rhs slice may be f-prefer on a row-major device;
- `a` is flipped by **view** (`flip_trans`): `NoTrans`/`Trans` are zero-copy
  for c-prefer and f-prefer factors (`uplo` flips with the transpose); the
  one copy is `ConjTrans` on an off-order factor;
- a row-major `b` is served through the identity
  `op(A)·X = B  ⟺  Xᵀ·op(A)ᵀ = Bᵀ`: `b.into_reverse_axes()`, `side` and
  `uplo` flipped, then the result's axes reversed again;
- `internal_run` only ever speaks **column-major** (`rstsr_assert_eq!(order,
  Some(ColMajor))`), validates `a` square against `side`, floors the empty
  case, `testify_ld` on both, `overwritable_convert_with_order(b, ColMajor)`.

`POTRF_::internal_run()` ([lapack_solve/potrf.rs](../../../rstsr/rstsr-blas-traits/src/lapack_solve/potrf.rs)):

- `overwritable_convert(a)` once (immutable → fresh copy; mutable in-order →
  in place even when strided, `ld` covers the gap; mutable off-order →
  contiguous work buffer written back by `clone_to_mut` at the call site);
- a **c-prefer buffer is factored through its transposed view with `uplo`
  flipped** — the F view of a C buffer is the (conjugate-)transposed
  Hermitian matrix — so the driver call is column-major in both orders and
  there is no bridge copy (this is the fix that took `cholesky` from 7.2 to
  2.2 ms @8T row-major);
- `driver_potrf(ColMajor, uplo_call, n, ptr, lda) -> blas_int` then
  `map_lapack_info` synchronously.

The **linalg tier** is thin and generic: `blas_impl_cholesky_f` builds a
`StackLayout` (matrix axes = last two under row-major, first two under
column-major), converts the whole stack once, and loops
`ref_impl_cholesky_f(slice) -> POTRF::run() + tril/triu zeroing`.
`blas_impl_solve_triangular_f` is `solve_stack_f` (broadcast `b` against a
broadcast solution) with `ref_impl_solve_triangular_f = TRSM::run()`.
`cho_solve` is literally two `TRSM`s through `trsm_in_place`.

The **tuple tables** (`impl CholeskyAPI<DeviceBLAS> for (Tr, Option<FlagUpLo>)`
for every owned/view/mut/reference combination, plus the sub-argument forms)
are ~100 lines per entry of pure delegation.

### 1.3 The one line that locks CUDA out

```rust
// rstsr-blas-traits/src/trait_def.rs:14-28
pub trait BlasDriverBaseAPI<T>:
    DeviceAPI<T, Raw = Vec<T>>
    + DeviceAPI<T::Real, Raw = Vec<T::Real>>
    + DeviceRawAPI<MaybeUninit<T>, Raw = Vec<MaybeUninit<T>>>
    + ... (blas_int, usize, bool)
    + BlasThreadAPI + DeviceRayonAPI
    + ... (~50 op bounds for the whole linalg tier: OpAbs, OpL2Norm, OpSign, ...)
```

Every builder is `where B: BlasDriverBaseAPI<T> + XxxDriverAPI<T>`, every
`ref_impl_*_f` is `where B: LapackDriverAPI<T>`, every `blas_impl/*.rs` table
is `where DeviceBLAS: LapackDriverAPI<T>`. `DeviceCuda` has
`Raw = CudaBuffer<T>`, no rayon pool and no BLAS thread count, so none of
these bounds can hold — the 2026-10-21 survey already recorded this as
restriction R10. The seal bundles three different things: *storage shape*
(`Raw = Vec<T>`), *threading* (`DeviceRayonAPI`, `BlasThreadAPI`), and
*capability of the whole linalg tier* (the op bounds for `norm`,
`matrix_rank`, the matrix functions).

But look at what the two builders we care about **actually call** on `B`:
`as_ptr`/`as_mut_ptr` (any `Raw`), `get_output_order` (free function),
`flip_trans` (already `B: DeviceAPI<T>` + ops), `overwritable_convert`
(`into_contig_f`/`to_contig_f`/`f_prefer`/`c_prefer`/`is_ref` — no `Vec`
anywhere; its `Raw = Vec<T>` pin is vestigial), `testify_ld` (core),
`map_lapack_info` (free function). The seal is wider than the builders'
needs by exactly the three things CUDA cannot provide.

## 2. What the GPU libraries offer (the facts that shape the design)

Read from cudarc 0.19.10 `src/cublas/sys/mod.rs` and
`src/cusolver/sys/mod.rs`, and the NVIDIA docs
([cuSOLVER API](https://docs.nvidia.com/cuda/archive/12.0.0/cusolver/index.html),
[cublas<t>trsmBatched](https://docs.nvidia.com/cuda/archive/12.5.1/cublas/index.html#15)).

### 2.1 Bindings: everything wave 1 needs is in cudarc

| need | cudarc 0.19.10 binding | gate |
|---|---|---|
| TRSM | `cublas{S,D,C,Z}trsm_v2`; `cublas{S,D,C,Z}trsmBatched` (pointer array) | ungated |
| POTRF | `cusolverDn{S,D,C,Z}potrf` + `_bufferSize` + `Batched`; `cusolverDnXpotrf` + `_bufferSize` | ungated |
| POTRI | `cusolverDn{S,D,C,Z}potri` + `_bufferSize`; `cusolverDn{S,D}lauum` | ungated |
| POTRS | `cusolverDn{S,D,C,Z}potrs` + `Batched`; `Xpotrs` | ungated |
| LU / solve / QR / LDL / eigh / svd (later waves) | `getrf`, `getrs`, `gesv`, `geqrf`, `orgqr`, `ormqr`, `sytrf`, `syevd`, `sygvd`, `gesvd`, `gesvdj`, `Xgetrf/Xgetrs/Xgeqrf/Xtrtri/Xsytrs/Xgesvd/...` | mostly ungated |
| handle | `cusolverDnCreate/Destroy/SetStream/GetStream/CreateParams/SetMathMode/SetDeterministicMode` | `SetDeterministicMode` ≥ 12.2 |
| not bound | `cusolverDnSetWorkspace` (handle-attached workspace, 11.1+) | — |

The `cusolver` cargo feature is `["driver", "cublas", "cublaslt", "cusparse"]`;
at run time `libcusolver.so` needs `libcusparse`, `libcublas`, `libcublasLt`
(any toolkit install has them). The `cusolver` bindings are produced from the
same headers as the rest, so the `cuda-12xxx` feature pins and the
`CUDARC_CUDA_VERSION=12060` no-nvcc build (clippy, docs.rs) keep working —
to be verified by the first probe (§7 P1).

### 2.2 Column-major only — no `order` argument

cuBLAS and cuSOLVER have no `matrix_layout`; everything is column-major with
a leading dimension. This is **not** a problem for the driver tier: the CPU
builders already normalize to column-major before the thunk (`TRSM_::
internal_run` asserts it; `POTRF_` always passes `ColMajor`). The CPU
`lapack` thunk's `RowMajor` branch (transpose in, call, transpose back
through `orderchange_*_cpu_serial`) is dead code from the builders'
viewpoint. A CUDA thunk keeps the trait signature (it implements the same
trait) and **refuses `RowMajor`** — never bridges on the GPU; the bridge on
CPU is a policy for callers that bypass the builders, and CUDA has none.

### 2.3 `info` lives in device memory

```
devInfo  device  output  0: ok; -i: i-th parameter wrong (base-1, LAPACK numbering);
                          > 0: the leading minor of that order is not positive definite
```

This is the one structural difference from LAPACK. The CPU thunk returns
`blas_int` and the builder maps it synchronously. On CUDA, `info` is a 4-byte
device write; observing it is a D2H copy plus a stream wait. Three
consequences:

- the per-slice loop of `blas_impl_cholesky_f` would pay **one sync per
  slice** if every thunk read its own `info` back;
- a batch should **enqueue all slices, then read one `info` array** — the
  commit is per call, not per slice;
- `TRSM` has **no info** (it is BLAS: a singular `A` yields Inf/NaN, on CPU
  too), so `solve_triangular` and `cho_solve` need **no read-back at all**.

The numbering matches LAPACK (`-i` base-1, `> 0` semantic), so
`map_lapack_info` applies to the read-back values unchanged.

### 2.4 Workspace: explicit, queried without a device pointer

"There is no `cudaMalloc` inside cuSolver; the user must allocate the device
workspace explicitly." `xyz_bufferSize` takes the same arguments as `xyz` but
"the user can pass null pointer to `_bufferSize` without breaking the
functionality" — the query is a pure host computation. So the workspace size
is a function of `(routine, dtype, n, ...)` and **can be cached**; the
buffer itself should be a per-stream grown buffer (the `cublaslt_workspace`
precedent: 32 MiB per stream). Legacy `potrf`/`getri`-style workspaces are
O(n²) for the blocked algorithms (exact size from the probe, §7 P2), so
"grow to the largest seen" is the policy, not a fixed reservation.

### 2.5 Thread safety and stream binding

cuBLAS: "a `cublasHandle_t` is not thread-safe" — the crate already wraps it
as `CublasHandle` per **stream** with a lock taken inside the launch.
cuSOLVER: "The library is thread-safe, and its functions can be called from
multiple host threads" — but `cusolverDnSetStream` is still handle state, so
one handle per ordinal would need a lock around `SetStream + call` anyway.
Per-stream handles (one `cusolverDnHandle_t` per `CudaStreamObj`, created
lazily like `CublasHandle`) need no lock and match the existing shape.
Cost of `cusolverDnCreate` (it initializes internal cuBLAS/cuSPARSE state)
is a probe item (§7 P4).

### 2.6 Batched entries — exist, with restrictions

| entry | form | restriction | verdict for wave 1 |
|---|---|---|---|
| `cublas<t>trsmBatched` | pointer array `A[]`, `B[]` | "works for any sizes but is intended for matrices of small sizes where the launch overhead is a significant factor"; no singularity test | later, behind a measured driver bit |
| `cusolverDn<t>potrfBatched` | pointer array | "the other part [triangle] is used as a workspace" — breaks the in-place contract "the other triangle keeps the input's values"; PyTorch switched back to a loop of `potrf` over a NaN-output issue (2021) | not in wave 1 |
| `cublas<t>getrfBatched/getriBatched/getrsBatched/matinvBatched/geqrfBatched` | pointer array | small matrices (`matinvBatched` n ≤ 32; `getrfBatched` "recommended n < 256") | a later small-matrix tier |
| strided-batched | — | **no `trsmStridedBatched`** in cuBLAS; `gemmStridedBatched` is the only strided-batched BLAS-3 family | pointer arrays or a loop |

Pointer arrays need a device array of pointers — one small H2D per call
(or an on-device kernel). That is only worth it when launch overhead
dominates (small n, large batch). Wave 1 loops.

### 2.7 What is missing on the GPU side

- **no `getri`** in cuSOLVER: `inv` composes `getrf` + `getrs` against the
  identity (PyTorch's route) or `Xtrtri` for triangular; `potri` + `lauum`
  serve the SPD case.
- **no `geev`/`gges`/`gees`/`trsen`/`trsyl`**: no non-symmetric eigenvalue
  or Schenur routine at all → `eig`, `eigvals`, `schur` and the whole
  Schur-based matrix-function family (`expm`, `logm`, `sqrtm`, `funm`, the
  trig family) have **no GPU route** with vendor libraries.
- **no `gesdd`**: `svd`'s `gesdd` driver option has no counterpart; cuSOLVER
  has `gesvd` (the QR path), `gesvdj`, `gesvdaStridedBatched`, `Xgesvdp`,
  `Xgesvdr`.
- **no `gelsd`**: `gels` is a QR least-squares without rank/rcond → `lstsq`
  semantics (SVD-based, `cond`, per-slice rank) do not map.
- legacy entries take `int` (i32) dimensions and leading dimensions; the `X`
  (64-bit) API takes `i64` but returns device `int` info. Over-`i32` extents
  must be refused, never clamped (the ld-floor memory note).

The coverage table entry by entry is [COVERAGE.md](COVERAGE.md).

## 3. The shape I would build

### 3.0 Layering at a glance

| CPU tier | CUDA counterpart | shared / new |
|---|---|---|
| FFI crate (`rstsr-*-ffi`) | cudarc `cublas` (already) + `cusolver` feature | **shared crate, new feature** |
| machine layer — | `src/cusolver_wrap/`: `CusolverDnHandle` per stream, status → `Error`, workspace + info slots, `_bufferSize` cache | **new**, shaped like `cutensor_wrap` |
| raw thunk `driver_impl/*` | `impl TRSMDriverAPI<T> for DeviceCuda`, `impl POTRFDriverAPI<T> for DeviceCuda`, ... — same trait, same signature, column-major-only, plus `*_enqueue` twins for info-bearing routines | **new files, existing traits** |
| builder `TRSM_`, `POTRF_` | the very same types, reused | **shared** after narrowing their bounds (§3.4) |
| linalg entry `blas_impl/*.rs` | `src/linalg/<entry>.rs`: same API traits, same tuple tables, **CUDA-native bodies** (batch-aware) | **new bodies; tables duplicated** |
| stack walker `stack.rs` | `StackLayout`, `stack_slice_at[_mut]`, `solve_plan` | **shared as is** (`B: DeviceAPI<T>`); `solve_stack_f` after dropping its vestigial `Raw = Vec<T>` pin |
| `tril`/`triu` | `DeviceCreationTriAPI<T>` for `DeviceCuda` — one mask kernel | **new**; closes a listed parity gap |
| API traits (`CholeskyAPI<Inp>` etc.) | — | **shared, untouched** |

### 3.1 FFI: cudarc, no `rstsr-ffi` crate for wave 1

The standing directive is "cudarc as the sole external CUDA dependency; what
is missing goes through the rstsr-ffi pattern". For the linalg tier nothing is
missing from cudarc. The one unbound entry that matters (`SetWorkspace`) has
a per-call alternative (the `Workspace`/`Lwork` arguments), so it is a
convenience, not a blocker. An `rstsr-cusolver-ffi` crate would be the right
move only if (a) a routine we need is unbound and the owner prefers our own
binding over a cudarc patch, or (b) we want header-pinned provenance for the
LAPACK tier the way the CPU FFI crates have it. Neither holds yet.

### 3.2 Machine layer: `cusolver_wrap`

What cuBLAS got implicitly (one `CublasHandle` per stream, math mode set and
restored inside the lock) cuSOLVER needs explicitly, because every call has
three extra pieces of state: a workspace, an info slot and a stream.

```rust
// sketch
pub struct CusolverDnHandle {           // per CudaStreamObj, lazily created, like CublasHandle
    handle: sys::cusolverDnHandle_t,     // created with the stream already set
    workspace: Mutex<WorkspaceCache>,    // byte buffer grown to the max size seen; sizes keyed (routine, dtype, n)
    info_slots: Mutex<InfoPool>,         // small CudaBuffer<i32> ring, one slot per in-flight call
}
```

- **Handle per stream** (§2.5); `Drop` → `cusolverDnDestroy`. Thread-safe
  per the header, no lock around the call.
- **Workspace per stream, grown**: `lwork_bytes(n, dtype)` from a cached
  `_bufferSize` query (pure host, cacheable), buffer reused across routines
  (it is scratch). OOM on growth follows the device allocator's path
  (`MemoryError`).
- **Info slots per stream**: a device `i32` per call (or `batch` `i32`s for a
  batch call), allocated on the exec stream so the existing host-read
  primitive (which waits on the *allocation* stream) is correctly ordered.
- **Status → `Error`**: `cusolverStatus_t` mapped with the stage in the
  message, as `cutensor_wrap::error` does; a non-success status is a
  launch-time validation failure — **nothing was enqueued** — so it is an
  `Err`, never a fall-through (there is no fallback driver for a
  factorization; the matmul chain's fall-through semantics do not apply).
- `is_available()` probe (device visible + `libcusolver` loadable) for the
  silent-skip pattern the crate's hardware tests use.

### 3.3 Driver tier: same traits, same roles, column-major only, enqueue/commit split

```rust
// sketch — the thunk for TRSM, the simplest case
impl TRSMDriverAPI<f64> for DeviceCuda {
    // # Safety: `a`, `b` valid for (m, n) with lda/ldb on the device's stream; `order == ColMajor`.
    unsafe fn driver_trsm(order, side, uplo, transa, diag, m, n, alpha: f64, a, lda, b, ldb) {
        rstsr_assert_eq!(order, ColMajor, InvalidValue, "cuda trsm is column-major").unwrap();  // never reached via the builder
        let blas = self.stream().cublas().ok_or(NoCublas)?;   // status -> Error in the real thing
        // order_input a, b on the exec stream (cross-stream reads); order_output b after the enqueue
        sys::cublasDtrsm_v2(handle, side.into(), uplo.into(), transa.into(), diag.into(),
                            m as i32, n as i32, &alpha, a, lda as i32, b, ldb as i32)
    }
}
```

Points:

- **Column-major only**: the `order` parameter stays because the trait has
  it; `RowMajor` is refused (never reached through the builder).
- **i32 refusal**: `m, n, lda, ldb > i32::MAX` → `InvalidValue`, never a
  clamp. (The trait returns `()` for TRSM, so the refusal is the `Err` the
  `Result`-returning extension returns, or a panic in the `unsafe fn` — the
  CPU thunks have the same shape; the real check belongs in the builder
  (`testify_ld` already refuses what the layout cannot express; a
  "declares at most i32" rule would be a one-line builder addition shared
  by both devices).
- **Ordering discipline** (the memory laws): `order_input` every read
  buffer on the exec stream before the call, `order_output` every written
  buffer after the enqueue — exactly `with_gemm_call`'s shape. The cuBLAS
  handle's lock is taken inside the launch (`with_math_mode` precedent);
  TRSM takes no math mode in wave 1.
- **Complex** through `cuFloatComplex`/`cuDoubleComplex` pointer casts of
  `num::Complex<f32/f64>` (`#[repr(C)]`), the `impl_cublas_scalar!` route.

For info-bearing routines the thunk is **two functions, one implementation**:

```rust
// sketch — POTRF: the trait method is the sync form; the enqueue twin serves the batch path
impl POTRFDriverAPI<f64> for DeviceCuda {
    unsafe fn driver_potrf(order, uplo, n, a, lda) -> blas_int {
        let ticket = potrf_enqueue(self, uplo, n, a, lda)?;     // workspace + info slot + the call, no sync
        ticket.commit()                                          // D2H of one i32 + map on the caller's side
    }
}
pub(crate) fn potrf_enqueue(device, uplo, n, a, lda) -> Result<InfoTicket>;   // async
```

so `POTRF::run()` via the shared builder is correct on day one (one sync per
2-D call, which is what a single factorization can afford), and the
batch-aware entry body uses `*_enqueue` for every slice and commits once.
The CPU thunk has no such split because its FFI is synchronous and `info`
is a host return value — this is the one place the CUDA driver tier is
*honest about being different* rather than mirroring.

### 3.4 Builder tier: reuse `TRSM_` / `POTRF_` verbatim by narrowing their bounds

Two options; I recommend A.

**A — narrow the builders' bounds (shared builders).** In
`rstsr-blas-traits`, change the `impl` bound of a builder from
`B: BlasDriverBaseAPI<T> + XxxDriverAPI<T>` to the explicit set it uses:
`B: DeviceAPI<T> + XxxDriverAPI<T> + DeviceCreationAnyAPI<T> +
OpAssignAPI<T, Ix2> + OpAssignArbitaryAPI<T, Ix2, Ix2> + OpConjAPI<T, Ix2,
TOut = T>`, and drop the vestigial `Raw = Vec<T>` pin from
`overwritable_convert[_with_order]` (and from `solve_stack_f`, which has the
same pin for the same non-reason). Then:

- `DeviceCuda: TRSMDriverAPI<T>` + `POTRFDriverAPI<T>` make
  `TRSM::default().a(..).b(..).build()?.run()` and `POTRF::default().a(a)
  .uplo(u).build()?.run()` work on CUDA with **identical layout policy**;
- it is a **bound narrowing**: every CPU device satisfies the narrower bound
  (it implements the wider seal), so nothing changes for them — the five
  device crates do not even recompile differently;
- `BlasDriverBaseAPI` / `LapackDriverAPI` stay as they are: the "whole
  library" seal keeps meaning what it means (CPU devices with GEMV, SYHEMM,
  the eig family). CUDA claims **per-routine** traits only — the same model
  the owner set for matmul ("naive driver accepts every triple; cuBLAS*
  are only the accelerated drivers"), here "the device claims exactly the
  routines it serves";
- the narrowing is **incremental**: only the builders CUDA adopts change
  (three files in wave 1), the other seventeen keep the wide seal until
  their turn.

Cost: a small, reviewable change in a published trait crate, motivated by a
CUDA need. Risk: low (removing bounds cannot break a caller that satisfies
more). The thing to watch is `ref_impl_*_f` in `rstsr-linalg-traits`, which
is `B: LapackDriverAPI<T>` *and* calls `device.with_blas_num_threads` — the
CUDA entry bodies do not go through `ref_impl_*_f` (they have their own,
§3.5), so that stays CPU-only.

**B — mirror the builders in `rstsr-cuda`.** Zero changes outside the crate;
but the policy in §1.2 is exactly the subtle part (the `uplo` flip that is
zero-copy for both triangles, the reversed-axes TRSM identity, the
`ConjTrans` copy, the "`b` votes the order" rule), it took a grill and a
review to get right, and a mirror diverges the day either side is fixed.
Rejected as the primary route; it is the fallback if the owner wants
`rstsr-blas-traits` untouched.

### 3.5 Linalg tier: same API traits, CUDA-native bodies, tables duplicated

The API is settled: `CholeskyAPI<Inp>`, `SolveTriangularAPI<Inp>`,
`ChoFactorAPI<Inp>`, `ChoSolveAPI<Inp>` are generated from one table
([traits_def.rs](../../../rstsr/rstsr-linalg-traits/src/traits_def.rs)) and
take the device as a type parameter; `rt::cholesky(&a)`, `a.cholesky_f()`,
`rt::solve_triangular((a, b, FlagUpLo::Upper))`, `rt::cho_factor((a, uplo))`,
`rt::cho_solve(((c, uplo), b))` dispatch on the tensor's device. **No new
user-facing surface**; the CUDA crate grows a dependency on
`rstsr-linalg-traits` (and, under A, on `rstsr-blas-traits`) the way the CPU
device crates already do.

The **bodies** differ from `blas_impl_*` in exactly one way — they are
batch-aware about the commit:

```rust
// sketch — cholesky on CUDA
pub fn cuda_impl_cholesky_f(a: TensorReference<'_, T, DeviceCuda, IxD>, uplo: Option<FlagUpLo>)
    -> Result<TensorMutable<'_, T, DeviceCuda, IxD>>
{
    let stack = StackLayout::new(a.layout(), 2, a.device().default_order())?;   // shared walker
    square check; overwritable_convert_with_order(a, order)?;                     // shared (after the pin drops)
    let mut tickets = Vec::with_capacity(stack.len());
    for i in 0..stack.len() {
        let slice = stack_slice_at_mut(converted.view_mut(), &converted_stack, i)?.into_dim::<Ix2>();
        tickets.push(potrf_enqueue(slice_uplo, n, slice_ptr, lda)?);            // one enqueue per slice, no sync
    }
    tickets.commit_all("cuda POTRF")?;                                          // ONE read-back, errors name the slice
    for i in 0..stack.len() { tri_mask(slice_i, uplo) }                         // one kernel per slice (or one over the stack)
    Ok(converted)
}
```

and `solve_triangular` is `solve_stack_f` with a `TRSM::run()` per slice —
which is what `blas_impl_solve_triangular_f` already is, minus the seal:

```rust
// sketch — identical to blas_impl_solve_triangular_f once solve_stack_f loses its Raw pin
solve_stack_f(a, b, &plan, order, |a_slice, b_slice| {
    TRSM::default().a(a_slice.into()).b(b_slice.into()).uplo(uplo).build()?.run()?.clone_to_mut();
    Ok(())                       // N enqueues, zero read-backs
})
```

The **tuple tables** are duplicated textually parallel to `blas_impl/*.rs`
(`impl CholeskyAPI<DeviceCuda> for (Tr, Option<FlagUpLo>)`, the sub-argument
forms, the `TensorMut`/owned in-place variants with `clone_to_mut`). It is
~100 lines of pure delegation per entry; I would accept the duplication in
wave 1 rather than refactor the five-device symlinked files for a CUDA need.
The unification is obvious and worth its own PR later: the tables delegate
to one body, so a generic table `impl<LinalgDriver> CholeskyAPI<B> for ...`
parametrized on a per-entry capability trait would serve all seven devices
— but that touches every symlinked CPU file at once and should not ride on
the CUDA wave.

### 3.6 `tril` / `triu` on CUDA

`cholesky` zeroes the other triangle through `tril(result.view_mut())` /
`triu(..)`, which needs `DeviceCreationTriAPI<T>` (+ `DeviceRawAPI<MaybeUninit<T>>`,
`Raw: Clone` — both already hold for `DeviceCuda`). `lib.rs` lists
`tril`/`triu` as absent. One flat kernel (decompose the linear index by the
output shape, zero where `col > row + k` for `tril`, `col < row + k` for
`triu`, any `k`) gives the device op for all 16 dtypes, and the whole
`TrilAPI`/`TriuAPI` family (views, `TensorMut`, owned, `k` offsets) comes
with it from `rstsr-core`. It is also the first parity gap this campaign
closes as a side effect.

### 3.7 Where it lives in the crate

Mirroring `matmul/` (one op family per directory, drivers adjacent, the
`mod.rs` an import/re-export file):

```
rstsr-cuda/src/
  cusolver_wrap/{mod,handle,error,workspace}.rs     machine layer (public; direct use like cutensor_wrap)
  linalg/mod.rs                                     import/re-export only
  linalg/outer.rs, cross.rs                         moved from linalg.rs
  linalg/drivers/{mod,trsm,potrf,potri}.rs          the *DriverAPI impls for DeviceCuda (+ *_enqueue twins)
  linalg/{cholesky,solve_triangular,cho_factor,cho_solve}.rs   API-trait tables + cuda_impl_*_f bodies
  kernels/tri.rs                                    the tril/triu mask kernel; DeviceCreationTriAPI in creation.rs
tests/entry_develop/test_linalg_cholesky.rs, test_linalg_solve_triangular.rs, test_driver_potrf.rs
```

The alternative is the CPU naming (`driver_impl/{trsm,potrf}.rs` +
`linalg_impl/<entry>.rs`). I lean to the `matmul/` precedent because
`driver_impl/` on CPU is a *symlinked shared tree*, and a same-named
directory in `rstsr-cuda` with real files would suggest the wrong thing.
Naming is Q7.

## 4. Worked examples

### 4.1 `dtrsm` → `solve_triangular` — the fully async case

```
rt::solve_triangular((a, b, uplo))                    a: (..., M, M) triangular stack, b: (..., M, K) or (..., M)
  CholeskyAPI-style table -> cuda_impl_solve_triangular_f(a.to_dyn(), b.into(), uplo)
    solve_plan(a.shape(), b.shape(), order, "solve_triangular")          shared: matrix axes by device order, broadcast check
    solve_stack_f(..)                                                      shared after the pin drop: broadcast solution or in-place b
      per slice: TRSM::default().a(a_slice).b(b_slice).uplo(uplo).build()?.run()
        uplo default by device order; order voted by b; flip_trans on a (view); reversed-axes trick for a row-major b
        overwritable_convert_with_order(b_slice, ColMajor)                in place for an f-prefer slice, else a work buffer (D2D copy kernel)
        DeviceCuda::driver_trsm(ColMajor, side, uplo, transa, diag, m, n, 1, pa, lda, pb, ldb)
          order_input(a), order_input(b); cublasDtrsm_v2 on the stream's handle; order_output(b)
      clone_to_mut at the call site                                         work buffer written back (D2D copy kernel)
```

No `info`, no read-back; the call returns as soon as the last kernel is
enqueued. A batch of 1000 slices is ~2000 enqueues (copy + trsm each) and
zero syncs — host-bound at ~3-5 µs per launch (the kernel-lessons memory),
which is where the pointer-array `trsmBatched` would eventually pay, and
only there.

### 4.2 `dpotrf` → `cholesky` / `cho_factor` — the one-read-back case

```
rt::cholesky(&a)   /   rt::cho_factor((a, FlagUpLo::Lower))
  table -> cuda_impl_cholesky_f / cuda_impl_cho_factor_f
    StackLayout; square check; overwritable_convert_with_order(a, order)     shared
    per slice: (uplo_call, ld) by the builder's rule — c-prefer buffer => transposed view + uplo.flip(), zero copy
               potrf_enqueue(uplo_call, n, ptr, lda)                        workspace from the per-stream cache (size cached per (dtype, n)); info slot i
    commit_all("cuda POTRF")                                               one D2H of stack.len() i32 + one stream wait; map_lapack_info per slot, first failure names its slice
    cholesky only: tri_mask(slice, uplo)                                   the other triangle to zero
```

For a 2-D input this is exactly `POTRF::run()` through the shared builder
(its sync thunk) plus the mask; the batch body exists to pay the read-back
once. In-place semantics carry over unchanged: an immutable input is
factored into a fresh buffer; a mutable in-order one in place (strided
allowed, `ld` covers the gap); a mutable off-order one in a work buffer
written back — and a consumed input keeps its other triangle (`cho_factor`'s
`clean` rule), which legacy cuSOLVER `potrf` is believed to leave untouched
(probe P3; `potrfBatched` is known **not** to).

Error behaviour: a non-PD slice raises `InvalidValue` from the call, as on
CPU; earlier slices are already factored in the work buffer — the same
"input unspecified on error" caveat the BLAS devices document for `inv`.

### 4.3 `cho_solve` — two TRSMs, no cuSOLVER

`ref_impl_cho_solve_f` is `L z = b` then `Lᴴ x = z` (or `Uᴴ z = b`, `U x =
z`) through `trsm_in_place`; on CUDA that is two `cublasXtrsm_v2` per slice,
fully async, with the D15 conj rewrite available for free since the builder
shares `flip_trans`. `cusolverDnXpotrs` is a one-call alternative that
*needs* a workspace and an info read-back — strictly worse for us; it stays
out.

### 4.4 `dpotri` — the first routine that is new to **both** devices

`POTRI` is not in `rstsr-blas-traits` today (`inv` is GETRF + GETRI). So
`dpotri` is not a CUDA translation but a **new driver**, and the mechanical
recipe runs on both sides at once:

- CPU: `POTRIDriverAPI<T>` + `POTRI_` builder (input policy = POTRF's: a
  factor in one triangle, `overwritable_convert`), five `duplicate_item`
  thunks (`lapack` + `lapacke` trees, literal LAPACKE translation per the
  skill), `map_lapack_info`, the driver test matrix (6 layouts × n ∈ {1,2,3,5,6},
  non-PD-free, zero size, f64 + c64);
- CUDA: `driver_potri` sync form + `potri_enqueue` twin, workspace cache,
  the same tests;
- linalg tier: what entry exposes it? SciPy has none (its `inv` of an SPD
  matrix still runs GETRF+GETRI); NumPy neither. Options: (a) no public
  entry — `potri` exists so that a *future* SPD-aware `inv` can take the
  `cho_factor` result (`inv((c, uplo))`?); (b) `cho_solve((c, uplo), eye)`
  already inverts SPD matrices through two TRSMs, so `potri` buys ~2× at
  large n and nothing in semantics. This is a scope question (Q4), not a
  shape question — the shape is POTRF's.

## 5. The recipe once the shape exists (why the rest is mechanical)

Per routine, after `trsm`, `potrf`, `potri` have established the
infrastructure:

1. **thunk** (`linalg/drivers/<routine>.rs`): two `duplicate_item` blocks
   (real / complex) implementing the `XxxDriverAPI<T>` trait; the sync
   method = `enqueue + commit`; `*_enqueue` for info-bearing routines;
   refuse `RowMajor` and over-`i32`; `order_input`/`order_output` around
   the call.
2. **workspace** (if any): cached `_bufferSize` keyed `(dtype, n, ...)`,
   per-stream grown buffer; OOM → `MemoryError`.
3. **builder bound**: narrow `Xxx_`'s bound if CUDA adopts a builder the
   CPU side already has (one `where` clause + `overwritable_convert` reuse);
   write the builder if the routine is new (then also CPU).
4. **entry body** `linalg/<entry>.rs`: `StackLayout` → convert once →
   enqueue per slice → commit once (info routines only) → post-kernels;
   2-D input is the batch-of-1 case, no special path.
5. **tables**: the `duplicate_item` overloads, textually parallel to
   `blas_impl/<entry>.rs`.
6. **tests** (`tests/entry_develop/`): driver layout matrix (f-contig,
   f-padded, c-contig, c-padded, non-contig, transposed × n ∈ {1,2,3,5,6}),
   in-place buffer identity, zero size, non-PD error, batch with a failing
   slice, off-order mutable write-back, column-major device, a SciPy
   fingerprint at 256 (f64 + c64) with explicit `(rtol, atol)`; the CPU
   oracle is `DeviceCpuSerial`/`DeviceFaer` through the existing
   interop (`faer` feature), not `.raw()` reads (the shared
   `blas_tests_impl` bodies are not symlink-able: they use `DeviceBLAS`
   and host `raw()`).
7. **docs**: `lib.rs` coverage row + an "Absent, and why" line for every
   routine with no GPU route; the crate's numerics note gains the
   factorization tier ("different blocking order from OpenBLAS; compare
   with a tolerance; deterministic per plan").
8. **bench**: per-routine `benches/bench_linalg.rs` cell; 2-D and batched;
   vs. the CPU device on the same tensors; the read-back cost isolated.

Wave plan I would propose: **W1** `trsm`, `potrf`, `potri`, `tril/triu`,
the `cusolver_wrap` layer, the bound narrowing → `solve_triangular`,
`cholesky`, `cho_factor`, `cho_solve`. **W2** LU family (`getrf`, `getrs`,
`getrs`-with-identity in place of `getri`) → `lu`, `lu_factor`, `lu_solve`,
`solve_general`, `inv`, `det`, `slogdet`, `matrix_power`. **W3** QR
(`geqrf`/`orgqr` → `qr`), LDL (`sytrf` + `Xsytrs` → `ldl`, `solve_symmetric`),
eigh (`syevd`, `sygvd` → `eigh`, `eigvalsh`). **W4** SVD (`gesvd`/`gesvdj`
→ `svd`, `svdvals`, hence `matrix_norm`, `matrix_rank`, `pinv`) — needs a
driver-mapping decision first. **W5** the small-matrix batched tier
(`*Batched`) behind a measured driver bit. `lstsq` and the `eig`/Schur
family are **declared absent** (Q10).

## 6. Questions I would want the grill to settle

Each with my position, so the grill can attack it.

**Q1 — Builder tier: share by narrowing, or mirror?** (§3.4)
Position: A, narrow the bounds of the adopted builders and drop the two
vestigial `Raw = Vec<T>` pins; `BlasDriverBaseAPI`/`LapackDriverAPI` keep
their meaning; CUDA claims per-routine traits. The counter-argument I
expect: `BlasDriverBaseAPI` was meant as the one seal, and a second, narrower
way to be "a driver device" weakens it. My answer: the seal still seals the
*linalg tier's* needs (the op bounds); the builders never needed the seal,
only the ops.

**Q2 — When is `info` observed?** (§2.3)
Position: synchronous per *call* (one read-back for the whole stack), error
parity with CPU; no flag in wave 1. TRSM-bearing entries have no read-back.
Alternatives the grill may prefer: (a) a `CudaRuntimeFlags` bit to skip the
check (throughput users; the "no env var, flags on the tensor's device"
rule makes it cheap to add later); (b) deferred errors surfaced at the next
host read — rejected: rstsr has no deferred-error machinery and it is a
cross-cutting semantic change.

**Q3 — Batch path: loop of library calls, or batched entries?**
Position: loop for both routines in wave 1 (correct, async, no pointer
arrays); `trsmBatched` later behind a measured bit; `potrfBatched` not at
all unless the other-triangle clobber is acceptable (it is not for
`cho_factor`'s consumed-input contract).

**Q4 — `potri`: CUDA-only, or new on both devices; and which entry exposes it?**
Position: new on both (the recipe is the same; the CPU side is a
weak-review FFI translation); no public entry until an SPD-aware `inv`
shape is decided — `cho_solve((c, uplo), eye)` already covers the
semantics.

**Q5 — Workspace ownership.** (§2.4)
Position: per-stream grown byte buffer shared across routines; sizes cached
from `_bufferSize`; no handle-attached workspace (`SetWorkspace` unbound);
a cap is not needed in wave 1 (the OOM path exists).

**Q6 — Handle granularity.** (§2.5)
Position: one `cusolverDnHandle_t` per `CudaStreamObj`, lazily, no lock
(the header vouches for thread safety; `SetStream` is avoided by
construction).

**Q7 — Naming and placement.** (§3.7)
Position: `cusolver_wrap/` + `linalg/{drivers,<entry>}.rs` (the `matmul/`
precedent), `linalg.rs` → `linalg/mod.rs`. Alternative: CPU-mirroring
`driver_impl/` + `linalg_impl/`.

**Q8 — Entry tables: duplicate now, unify later — or unify first?**
Position: duplicate textually parallel now; a generic-table refactor of the
symlinked CPU files is its own PR. The unification target is clear: the
tables delegate to one body per entry, so a per-entry capability bound
would serve all seven devices.

**Q9 — f32 numerics on cuSOLVER.**
Position: leave the handle math mode at the default (cuBLAS and cuSOLVER
do not use TF32 unless asked; `cusolverDnSetMathMode` is bound but unused),
document "plain FP32/FP64, blocked algorithm, OpenBLAS-order-independent",
no knob. Fingerprints with explicit tolerances (expected ~1e-12 rel at
f64 1024²; to be measured).

**Q10 — Gaps: declare absent, or route to the host?**
Position: declare absent in `lib.rs` ("no non-symmetric eigensolver /
Schur / GELDD in cuSOLVER") for `eig`, `eigvals`, `schur`, the matrix
functions and `lstsq`; a device hop to the CPU BLAS devices is a different
feature (and crosses the `same_device` model), not a fallback.

**Q11 — Tests: CUDA-native only, or a shared linalg conformance body?**
Position: CUDA-native in `tests/entry_develop/` with the CPU devices as
oracles via the `faer` feature; reuse the *fixtures and fingerprints* (the
`A = b` manifest, the cho_factor numbers) but not the files. A shared
"linalg conformance body" parametrized over devices is the W2+ question,
once three or four entries exist to generalize from.

**Q12 — Scope of wave 1.**
Position: `trsm`, `potrf`, `potri` + `tril/triu` + the machine layer + the
bound narrowing; entries `solve_triangular`, `cholesky`, `cho_factor`,
`cho_solve`. One branch off `main` (rstsr `678f4fd`), no PR until the owner
says so.

## 7. Probes to run before the grill decides (cheap, each < 1 h)

| # | probe | decides |
|---|---|---|
| P1 | `cudarc = { features = ["cusolver"] }` builds and loads on this machine; the `CUDARC_CUDA_VERSION=12060` no-nvcc build still compiles (`cargo check -p rstsr-cuda`, clippy) | §3.1, the CI story |
| P2 | `cusolverDnDpotrf_bufferSize` / `Dpotri_bufferSize` for n ∈ {1, 8, 64, 512, 1024, 4096} on f32/f64/c64; `cusolverDnCreate` time | Q5 (workspace policy and its memory footprint) |
| P3 | does legacy `potrf`/`potri` leave the other triangle untouched? (factor a matrix with a tagged upper triangle) | §4.2's consumed-input claim |
| P4 | cost of one `devInfo` read-back after a batch of B ∈ {1, 16, 256, 4096} small (16×16) `potrf`s vs the loop without read-back; vs `potrfBatched` | Q2, Q3 |
| P5 | `dtrsm` 1024² and a 1000-slice 16×16 batch vs the CPU device (OpenBLAS 8T) — is the per-slice launch bound real on this card? | W1 acceptance numbers, W5 |
| P6 | f64 `potrf` 1024² vs SciPy/OpenBLAS: residual and relative error of `L·Lᵀ − A` | Q9 tolerances |

A probe crate lives in this directory (`src/`), per the "probe crate
outside the rstsr tree" rule, with `CARGO_TARGET_DIR` pointed at the rstsr
target dir.

## 8. Gotchas that apply here (from the memory index)

- Stream ordering: `order_input` before the enqueue, `order_output` after;
  never make a producer stream wait for a D2H consumer; the info buffer is
  allocated on the exec stream so a host read is correctly ordered.
- Declared `ld` floors at one; over-`i32` refused, never clamped.
- Flags live on the tensor's device value: a `with_flags` clone does not
  apply to tensors created before it (relevant only if Q2 grows a flag).
- Hardware tests skip **silently** without a GPU; `--lib` runs anywhere —
  put the pure parts (the i32 refusal rule, the workspace-size cache key,
  the ld derivation, the tri-mask index math) under `#[cfg(test)]` in-crate.
- `CUDARC_CUDA_VERSION=12060` is the CI pin; clippy runs `--all-targets
  --all-features` with nvcc hidden — the `cusolver` feature must build
  there.
- `rustfmt --edition 2021` on changed files only; the repo is not
  rustfmt-clean.
- The memory note "no decision ids in rstsr code": the Q-numbers above stay
  in this directory.
- The `lapacke-translation` skill's **gap-notice rule**: a cuSOLVER thunk
  (no `order`, device-side `info`, mandatory workspace) is a situation the
  recipe does not cover; the skill needs a CUDA section (or an ADR) once
  the shape is decided — to be raised, not improvised around.

# CUDA linalg — how I would shape it (pre-grill discussion, revision 2)

Discussion for the owner, 2026-12-03. Baselines in [README.md](README.md).
Everything below was read from source at those commits; where I infer
instead of having read, the text says so. Code blocks are **sketches** to
make a shape concrete, not proposals to paste.

**Revision 2** follows the owner's steer after revision 1: *CUDA does not
implement the CPU `*DriverAPI` traits and shares nothing below the
`LinalgAPI` traits; it has its own driver layer. Only the high-level API
(`rt::cholesky`, `rt::solve_triangular`, …) must read the same on CUDA as on
OpenBLAS for a concrete dtype and argument shape.* Revision 1 proposed
sharing the `TRSM_`/`POTRF_` builders by narrowing their bounds; that is
withdrawn. What the steer buys:

- the read-back of cuSOLVER's device-side `info` is **gone from the
  driver tier** (it is async and policy-free), and by default **gone from
  the entries too** (CuPy's model: failures are data, checking is opt-in);
- the driver tier loses every LAPACKE-ism the CPU traits carry — the
  `order` parameter, the `blas_int` return, the sync method — and becomes
  *argument derivation + one async library call*, the shape `matmul/`
  already has in `cublas_args` + `with_gemm_call`;
- `rstsr-cuda` needs **no `rstsr-blas-traits` dependency at all**; it takes
  the `LinalgAPI` traits and the device-generic stack walker from
  `rstsr-linalg-traits`, and nothing else from the trait crates.

## 0. The short version

1. **API**: unchanged and shared. The 38 `LinalgAPI<Inp>` traits are
   device-generic; `rt::cholesky`, `rt::solve_triangular`, `rt::cho_factor`,
   `rt::cho_solve` work on CUDA tensors once `DeviceCuda` tensors implement
   them for the same argument tuples the BLAS devices do. §3.5 lists the
   contract that must match (tuples, `Out` types, default triangle, matrix
   axes, in-place rules, output order, zeroing).
2. **Driver tier**: CUDA's own. Plain functions over
   `(exec stream, (buffer, 2-D layout)…, flags)`, generic over a local
   scalar trait; **column-major by construction** (the presentation of each
   slice is *derived* from its strides — Hermitian routines flip `uplo`,
   `trsm` swaps roles, everything else is packed by a D2D transpose);
   never synchronizes; a library status is an `Err` that enqueued nothing.
3. **Machine layer**: `cusolver_wrap` — one `cusolverDnHandle_t` per
   stream, status → `Error`, workspace **per call from the pool** (size
   query cached), `info` slots per call in device memory.
4. **Read-back**: none by default. A failed factorization is made *visible*
   by one `poison` kernel (a slice whose `info` is bad is filled with NaN)
   — errors become data, as `trsm` on a singular factor already is on
   every device. An opt-in flag `linalg_check_info` gives the CPU behaviour
   (sync once per call, raise `InvalidValue`).
5. **Entry tier**: CUDA-local files; tuple tables textually parallel to
   `blas_impl/`; the ownership rule re-implemented locally (20 lines); the
   stack walker (`StackLayout`, `stack_slice_at_mut`, `solve_plan`)
   reused — it is device-generic.
6. **`tril`/`triu`**: one mask kernel (`DeviceCreationTriAPI`), needed by
   `cholesky` and a listed parity gap on its own.
7. The rest is a recipe (§5); the open questions are in §6.

## 1. The CPU side as the *reference* (not the thing to share)

### 1.1 The four layers

```
tier 3  linalg entry      rstsr-linalg-traits/src/blas_impl/<fn>.rs  (symlinked into each device crate)
                         impl CholeskyAPI<DeviceBLAS> for (Tr, Option<FlagUpLo>)   <- tuple overloads
                         blas_impl_cholesky_f -> stack walk -> ref_impl_cholesky_f (B: LapackDriverAPI<T>)
tier 2  builder           rstsr-blas-traits/src/{blas3/trsm,lapack_solve/potrf}.rs   TRSM_ / POTRF_
tier 1  raw thunk         rstsr-blas-traits/driver_impl/{cblas,lapack,lapacke}/...  (symlinked)
                         impl TRSMDriverAPI<T> for DeviceBLAS
tier 0  FFI crate         rstsr-ffi/rstsr-*-ffi
seal    BlasDriverBaseAPI<T> (Raw = Vec<T>, rayon, ~50 op bounds) -> LapackDriverAPI<T>
```

For CUDA, tiers 0–2 are **replaced**, tier 3 is **re-implemented against
the same traits**. The CPU builders still matter as the *specification* of
the layout policy the CUDA derivation must reproduce (§3.3), and the CPU
entries as the specification of the ownership contract (§3.5):

- `TRSM_::run`: default `uplo` from the device order (`RowMajor ⇒ Lower`);
  one order per call **voted by `b`**, not the device default (a `(N, 1)`
  rhs slice may be f-prefer on a row-major device); `a` flipped by view
  (`NoTrans`/`Trans` zero-copy; `ConjTrans` on an off-order factor
  materializes `conj(Aᵀ)` — `FlagTrans::flip(false)` maps `C → N` — which
  the D15 rewrite avoids by conjugating `y` instead); a row-major `b` served
  through `Xᵀ·op(A)ᵀ = Bᵀ` (reversed axes, `side`/`uplo` flipped);
  `internal_run` speaks only column-major; `testify_ld`;
  `overwritable_convert_with_order(b, ColMajor)`.
- `POTRF_::internal_run`: `overwritable_convert(a)` once; a c-prefer buffer
  factored through its transposed view with `uplo` flipped — zero copy in
  both orders (the 7.2 → 2.2 ms fix); `driver_potrf(ColMajor, …) ->
  blas_int`; `map_lapack_info` synchronously.
- Entries: `StackLayout` (matrix axes = last two under row-major, first
  two under column-major), convert the whole stack once, loop
  `ref_impl_*_f` per slice; `cho_solve` is two `TRSM`s.

### 1.2 Why the CPU tiers stop at CUDA (for the record)

Every builder is `B: BlasDriverBaseAPI<T> + XxxDriverAPI<T>`; the seal
pins `Raw = Vec<T>`, `DeviceRayonAPI`, `BlasThreadAPI` and the op bag of
the whole linalg tier. `DeviceCuda` has `Raw = CudaBuffer<T>` and no BLAS
thread count (restriction R10 of the 2026-10-21 survey). Revision 1
proposed narrowing those bounds; the owner's model is cleaner: the CPU
driver traits *are* CPU-only (LAPACKE-shaped: an `order` flag, a host
`blas_int`), and a GPU driver should not be bent into that shape.

## 2. What the GPU libraries offer (facts that shape the design)

From cudarc 0.19.10 `src/cublas/sys/mod.rs` and `src/cusolver/sys/mod.rs`,
the NVIDIA docs ([cuSOLVER API](https://docs.nvidia.com/cuda/archive/12.0.0/cusolver/index.html),
[cublas<t>trsmBatched](https://docs.nvidia.com/cuda/archive/12.5.1/cublas/index.html#15))
and the CuPy 14.1.1 sources (`cupy/linalg/_decomposition.py`,
`cupy/linalg/_util.py`) on this machine.

### 2.1 Bindings: everything wave 1 needs is in cudarc

| need | cudarc 0.19.10 binding | gate |
|---|---|---|
| TRSM | `cublas{S,D,C,Z}trsm_v2`; `cublas{S,D,C,Z}trsmBatched` (pointer array) | ungated |
| POTRF | `cusolverDn{S,D,C,Z}potrf` + `_bufferSize` + `Batched`; `Xpotrf` + `_bufferSize` | ungated |
| POTRI | `cusolverDn{S,D,C,Z}potri` + `_bufferSize`; `{S,D}lauum` | ungated |
| POTRS | `cusolverDn{S,D,C,Z}potrs` + `Batched`; `Xpotrs` | ungated |
| later waves | `getrf`, `getrs`, `{SS,DD,CC,ZZ}gesv`, `geqrf`, `{S,D}orgqr/{C,Z}ungqr`, `ormqr/unmqr`, `sytrf`, `syevd`, `sygvd`, `gesvd`, `gesvdj`, the `X` 64-bit forms (`Xgetrf/Xgetrs/Xgeqrf/Xtrtri/Xsytrs/Xgesvd…`) | mostly ungated |
| handle | `cusolverDnCreate/Destroy/SetStream/GetStream/CreateParams/SetMathMode` | — |
| not bound | `cusolverDnSetWorkspace`; and the routines that do not exist at all: `getri`, `syev`/`sygv`, `geev`/`gees`/`trsyl`, `gelsd`, `gesdd`; no cuBLAS `trsmStridedBatched` | — |

The `cusolver` cargo feature is `["driver", "cublas", "cublaslt", "cusparse"]`;
at run time `libcusolver.so` needs `libcusparse`, `libcublas`,
`libcublasLt` (any toolkit install). Entry-by-entry: [COVERAGE.md](COVERAGE.md).

### 2.2 Column-major only — and that is the derivation's job, not an argument's

cuBLAS and cuSOLVER have no `matrix_layout`. On the CPU the builders
normalize to column-major before the thunk and the LAPACKE thunks bridge
row-major with host transposes. On CUDA nothing carries an `order`: how a
slice is *presented* to the library is derived from its strides (§3.3).

### 2.3 `info` lives in device memory

`devInfo` is a device `int`: `0` ok, `-i` the i-th parameter is wrong
(base-1, LAPACK numbering), `> 0` the semantic code (the leading minor of
that order is not positive definite). Observing it is a D2H copy plus a
stream wait. `TRSM` has no `info` at all (BLAS: a singular factor gives
Inf/NaN, on every device).

**CuPy's precedent** (14.1.1): `cholesky` allocates `dev_info`, calls
`potrf`, then `_check_cusolver_dev_info_if_synchronization_allowed`, which
**returns immediately under the default `cupyx.geterr()['linalg'] ==
'ignore'`** and only under `errstate(linalg='raise')` evaluates
`(dev_info != 0).any()` — a device reduction and an implicit sync — and
raises `LinAlgError`. Its docstring says so: "may yield invalid results if
input conditions are not met; to detect these … set the `linalg`
configuration". PyTorch is the other camp (`_linalg_check_errors` syncs and
raises, always).

### 2.4 Workspace: explicit, per call is fine

"No `cudaMalloc` inside cuSolver; the user must allocate the device
workspace explicitly." `xyz_bufferSize` needs no device pointer (pure host
query → cacheable). CuPy allocates the workspace **per call**
(`cupy.empty(buffersize, dtype)`, `Lwork` is an element count); with the
driver mempool an allocation is ~0.6 µs, negligible next to a
factorization. A grown per-stream buffer (the `cublaslt_workspace`
precedent) saves that and nothing else; Lt has one because matmul is a
µs-scale hot path, factorizations are not.

### 2.5 Thread safety and stream binding

cuBLAS handles are not thread-safe (the crate's `CublasHandle` is per
stream with the lock taken inside the launch). cuSOLVER: "thread-safe; its
functions can be called from multiple host threads" — but
`cusolverDnSetStream` is handle state, so one handle per *ordinal* would
race between a `SetStream` and the call on another thread. One handle per
stream avoids it by construction (CuPy uses one handle per device and sets
the stream per call — single-threaded by design, there).

### 2.6 Batched entries

| entry | form | restriction | use |
|---|---|---|---|
| `cublas<t>trsmBatched` | pointer array | "works for any sizes but is intended for matrices of small sizes"; no singularity test | small-matrix tier, later, measured |
| `cusolverDn<t>potrfBatched` | pointer array | "the other part [triangle] is used as a workspace" — fine for `cholesky` (zeroed afterwards; CuPy's `ndim > 2` path uses it) but not for a consumed-input `cho_factor` | later; `cholesky` only |
| `cublas<t>getrfBatched/getriBatched/getrsBatched/matinvBatched/geqrfBatched` | pointer array | small matrices (`matinvBatched` n ≤ 32; `getrfBatched` "recommended n < 256") | later tier |

Pointer arrays are built on device (CuPy: `cupy._core._mat_ptrs`) — one
tiny kernel per call, not an H2D.

### 2.7 What is missing on the GPU side

No `getri` (`inv` composes `getrf` + `getrs(I)` or `Xtrtri`); no
`geev`/`gees`/`trsyl` (no non-symmetric eigensolver or Schur form → `eig`,
`schur`, the matrix-function family have no GPU route); no `gelsd` (`lstsq`
semantics do not map; `gels` is QR without rank); no `gesdd`. Legacy entries
take `int` dimensions (refuse over-`i32`, never clamp); the `X` API takes
`i64`.

### 2.8 What PyTorch and CuPy actually do (read from their sources, 2026-12-03)

Sources: PyTorch `trunk` @ `ff4f371a6a11` (local checkout, 2026-10-19; the
installed wheel is 2.13.0+cu132) — `aten/src/ATen/native/cuda/linalg/
{BatchLinearAlgebra,BatchLinearAlgebraLib,CusolverDnHandlePool}.cpp`,
`aten/src/ATen/cuda/CublasHandlePool.cpp`, `aten/src/ATen/native/
LinearAlgebraUtils.h`, `c10/cuda/CUDAStream.cpp`,
`tools/autograd/templates/python_torch_functions.cpp`; CuPy 14.1.1 (wheel
+ checkout `v14.0.0rc1-1760`) — `cupy/linalg/{_solve,_decomposition,
_eigenvalue}.py`, `cupy/cublas.py`, `cupyx/scipy/linalg/_solve_triangular.py`,
`cupyx/_cusolver.pyx`, `cupy/cuda/{device,stream}.pyx`.

#### Batched LAPACK and non-GEMM BLAS: both, by routine, by measured threshold

Neither framework is "always loop" or "always batched". The pattern in both:
**the library's batched entry for small matrices / large batches (one
launch), the loop for large matrices / small batches**, and **composition
from batched triangular solves** where the library has no good batched
entry. `trsm` is the workhorse; `potri` and `getri` are used by *neither*.

| op | PyTorch (CUDA) | CuPy 14.1.1 |
|---|---|---|
| cholesky | `batch > 1` → `cusolverDnXpotrfBatched` (pointer array, chunked); batch 1 → loop `potrf` | 2-D → `potrf` on a C-order copy with `FILL_MODE_UPPER` (the zero-copy `uplo` flip); `ndim > 2` → `potrfBatched`, **no threshold** |
| cholesky_solve | batch 1 → `potrs`; batched → **two `linalg_solve_triangular`** ("`potrsBatched` only supports nrhs == 1 and does not have good performance") | — |
| cholesky_inverse | **no `potri`**: `cholesky_solve(I)` → two trsm | — |
| inv / `inv_ex` | **no `getri`, `getriBatched`, `matinvBatched`** (wrappers exist in `CUDABlas.cpp`, zero callers): `linalg_solve_ex(A, I)` → the `lu_factor` + `lu_solve` selectors below | `ndim ≥ 3` → cuBLAS `getrfBatched` + `getriBatched` (pointer array by `cupy.arange`); 2-D → `gesv(A, I)` |
| lu_factor | **measured 3-way selector** `get_lu_factor_solver_backend` (benchmarks on H100/A100/L40/RTX5090/GB200): cuSOLVER loop when `n² > threshold(batch, dtype)` — pivoted batch 1 → cuSOLVER; batch 2 → `8400·batch` (f32/c32) / `2200·batch` (f64/c64); batch > 2 → `18600·batch` (f32/c32) / `16600·batch·√batch` (f64) / `5200·batch·√batch` (c64); else cuBLAS `getrfBatched` ("cuBLAS's strided-batched kernel is nearly O(1) in batch for fixed N … cuSOLVER is O(batch)"); a third **custom batched kernel** for square `m ≥ 256`, batch ≥ 4; rectangular → cuSOLVER | — (`lu` = `getrf` loop) |
| lu_solve | heuristic on `(n, k, batch)`: `b ≤ 2 && n ≥ 64` → loop `getrs`; `n == k`: `n ≤ 16` → `getrsBatched`, else **two triangular solves**; `n ≤ 8` → `getrsBatched`; `n ≤ 64`: `b ≤ 2 && (k ≤ 64 ‖ adjoint ‖ n ≤ 32)` → loop, `k ≤ 8` → batched, else triangular solves; … | — |
| solve_triangular | "For batches smaller than 8 and matrix sizes larger than 64x64 cuBLAS forloop is faster than batched version": `batch ≤ 8 && n ≥ 64` → loop `cublasXtrsm`; else `cublasXtrsmBatched` (MAGMA's variant for `n > 512` when built) | batched → `trsmBatched` **unconditionally**, with the zero-copy presentation flips on `a` (`N → OP_T` + lower flip, `T → OP_N` + lower flip, complex `C` → copy to F + `OP_C`), `b` always copied to column-major (no role-swap), pointer array by `cupy.arange`; LEFT side only; 2-D → copy to F + `trsm` |
| qr | `m ≤ 256 && batch ≥ max(2, m/16)` → `cublasXgeqrfBatched` (PR #56253 benchmarks); else loop `geqrf`; `orgqr`/`ormqr` **always loop** ("TODO: efficient batched orgqr") | `ndim > 2` → a **Cython `nogil` loop** over `geqrf` + `orgqr`/`ungqr` per matrix (`geqrf_loop_internal`) |
| eigh | **always `syevjBatched`** on CUDA (Jacobi; the ROCm path loops `syevd`) | `ndim > 2` → `syevj` → `syevjBatched`; 2-D → `syevd` |
| svd | default driver `gesvdj`: `m, n ≤ 32` → `gesvdjBatched`, else loop `gesvdj`; driver `gesvd` → loop; driver `gesvda` → `gesvdaStridedBatched`; convergence check **syncs** ("A device-host sync will be performed") | `ndim > 2`: `m, n ≤ 32` → `gesvdjBatched`; else **Cython `nogil` loop** over `gesvd` ("manually loop over cusolverDn<t>gesvd()") |
| solve | `lu_factor` + `lu_solve` selectors | `ndim > 2 && n ≤ 256` → `batched_gesv` (cuBLAS `getrfBatched` + `getrsBatched`, chunked by `get_batched_gesv_limit`); 2-D → `gesv`; else Python loop of `gesv` |

Take-aways for us:

1. **Thresholds, not ideology.** The batched entries are one launch and
   "nearly O(1) in batch for fixed N"; the loop is `O(batch)` host-side but
   wins for big matrices (PyTorch: triangular solve `batch ≤ 8 && n ≥ 64`;
   `geqrf` only for `m ≤ 256`; LU by `n²` vs a dtype/batch threshold). A
   loop-first wave 1 with the batched entries behind a *measured* bit (Q3)
   is exactly where both frameworks ended up after measuring.
2. **Composition over missing entries.** Cholesky solve/inverse and LU solve
   with square rhs are done as two batched triangular solves, not with the
   library's dedicated routines; inverse is LU + identity, never `getri`.
   Our `cho_solve` = two TRSMs and the `inv` composition (§5 W2) match.
3. **Layout policy differs between them.** PyTorch **always clones** to a
   column-major working copy (`cloneBatchedColumnMajor`: `src.mT().clone()`
   + transpose back — a copy even when already column-major) and returns
   the factor in a column-major matrix block (a transposed view of a
   contiguous buffer), never playing presentation tricks. CuPy uses the
   zero-copy flips (`FILL_MODE_UPPER` on C order; `trsm` `trans`/`lower`
   flips) where they exist and copies `b`. Our derivation table (§3.3) is
   CuPy's policy generalized; the output-order rule stays the BLAS devices'
   (the input's preference), not PyTorch's.
4. **`potri` has no user in either framework** — supports Q4's "no public
   entry yet".

#### CPU threading: handles per thread, but every op launches from one thread

- **The GIL is released around every op call** (PyTorch: the generated
  bindings carry `pybind11::gil_scoped_release no_gil;`; CuPy: the CUDA
  calls sit under Cython `with nogil`), so Python threads *can* and *do*
  issue GPU work concurrently in the C layer. "Python cannot thread around
  GPU work" is not what these frameworks assume.
- **Both pool handles per (CPU thread, device)**: PyTorch
  `DeviceThreadHandlePool` with `thread_local … myPoolWindow` for cuBLAS,
  cuBLASLt and cuSOLVER (`CusolverDnHandlePool.cpp`:
  `myPoolWindow->reserve(device)` then `cusolverDnSetStream(handle,
  getCurrentCUDAStream())` before *every* call); CuPy `_get_handle` keeps
  `cublas_handles`/`cusolver_handles` in a `threading.local()` keyed by
  device id. **The current stream is thread-local in both** (PyTorch
  `c10/cuda/CUDAStream.cpp:168` `thread_local … current_streams`; CuPy
  `stream.pyx` `_ThreadLocal`). No handle is shared across threads, so no
  locks — the "many CPU threads, each with its own stream" model is safe
  by construction.
- **Inside an op, the host side is single-threaded in both**: no
  `at::parallel_for` anywhere on the CUDA linalg path; a batch is either
  one library launch or a loop from the calling thread. CuPy moves the
  loop into Cython (`gesvd_loop_internal` etc.) to drop the GIL and the
  Python overhead — not to use more threads. Neither spreads a batch's
  launches over a host thread pool.

So the intuition in the question is right, with one refinement: the *only*
multi-threading considered is the **caller's** (one host thread per
stream); intra-op host parallelism (a rayon pool launching slices) is not
a thing on the GPU path of either framework, because the host side of a
launch is ~3-5 µs and the GPU queue is the limit — a host-bound batch is
fixed by the one-launch batched entries, not by more threads. For rstsr:
rayon has no role inside CUDA linalg entries; handle-per-stream (Q6)
plus the library's thread-safety covers multi-threaded callers without
PyTorch's per-thread pools, since a stream object is already the unit of
serialization.

## 3. The shape I would build

*A note on compute modes (added after round 1):* TF32 and the CUDA 13
emulation modes are handle state, so the question "do they reach linalg?"
has two answers — cuBLAS `trsm` **inherits** the math mode of the handle
it shares with matmul (measured: TF32 gives 11–25 % speed for a 600×
residual), while cuSOLVER has its own knob with **no TF32 member** in 13.x
and plain-FP32 f32 `potrf` by measurement. Details, numbers and the
policy: [`COMPUTE-MODES.md`](COMPUTE-MODES.md).

### 3.0 Layering at a glance

| layer | CUDA | status |
|---|---|---|
| FFI | cudarc `cublas` (already) + `cusolver` feature | shared crate, new feature |
| machine layer | `src/cusolver_wrap/`: `CusolverDnHandle` per stream, status → `Error`, workspace query cache, `info` allocation helper | new, shaped like `cutensor_wrap` |
| **driver tier** | `src/linalg/drivers/`: `trsm`, `potrf`, `potri`, … — plain async functions over (exec, buffer + 2-D layout, flags); `args.rs` = the pure presentation derivation; `pack.rs` = D2D transpose for a non-presentable slice | **new, CUDA's own — no traits, no `order`, no `blas_int`, no sync** |
| scalar dispatch | local traits `CublasScalar` (exists in `matmul/drivers/cublas.rs`), `CusolverScalar` (new), `CudaLinalgScalar` (the union, the bound of the entries) | new, monomorphized |
| ownership rule | `overwritable_convert[_with_order]` and `solve_stack[_enumerated]_f` **used as-is** from `rstsr-blas-traits`/`rstsr-linalg-traits` once their `Raw = Vec<T>` pins are dropped — **bound-free** (D10; core gains `to_contig_owned_f`/`copy_with_layout_f`; every CPU consumer compiles, 403/403 OpenBLAS `lapacke` linalg entry tests pass; `patches/0002-blas-util-raw-nobound.diff`) | **reused, no `Raw` bound** (revision 2 said "re-implemented, CUDA-local" — superseded) |
| stack walker | `rstsr_linalg_traits::stack::{StackLayout, stack_slice_at[_mut], solve_plan}` | **reused** (`B: DeviceAPI<T>`, no `Vec` pin) |
| entries | `src/linalg/<entry>.rs`: the `LinalgAPI` tuple tables + `cuda_impl_*_f` bodies | new bodies; tables parallel to `blas_impl/` |
| `info` policy | `src/linalg/info.rs`: `InfoPolicy`, the `poison` kernel, the opt-in check | new |
| `tril`/`triu` | `kernels/tri.rs` + `DeviceCreationTriAPI<T>` for `DeviceCuda` | new; closes a listed gap |
| API traits | — | shared, untouched |

### 3.1 FFI: cudarc, no `rstsr-ffi` crate

The standing directive ("cudarc as the sole external CUDA dependency; what
is missing goes through the rstsr-ffi pattern") is satisfied: nothing wave
1 needs is unbound. `cusolverDnSetWorkspace` is unbound but has the
per-call alternative (§2.4). An `rstsr-cusolver-ffi` crate would be the
move only if a needed routine is unbound *and* the owner prefers our own
binding to a cudarc patch.

### 3.2 Machine layer: `cusolver_wrap`

```rust
// sketch
pub struct CusolverDnHandle {          // one per CudaStreamObj, lazily created, like CublasHandle
    handle: sys::cusolverDnHandle_t,    // created with the stream already set; Drop -> cusolverDnDestroy
    sizes: Mutex<HashMap<(Routine, i32 /*dtype*/, usize /*n*/), usize>>,   // cached _bufferSize queries
}
impl CusolverDnHandle {
    pub(crate) fn workspace<T: CusolverScalar>(&self, routine: Routine, n: usize) -> Result<CudaBuffer<T>>;  // per call, from the pool
    pub(crate) fn info(&self, batch: usize) -> Result<CudaBuffer<i32>>;                                     // per call
}
```

- handle per stream (§2.5), no lock around the call (the header vouches
  for thread safety);
- status → `Error` with the stage in the message (the `cutensor_wrap::error`
  shape); a non-success status enqueued nothing → an `Err`, never a
  fall-through (there is no alternative driver for a factorization);
- `is_available()` for the silent-skip pattern of the hardware tests.

### 3.3 Driver tier: derivation, then one async call

The contract of every driver function: **derive → order inputs → enqueue
→ order output → return**. No synchronization, no host read of results,
`Result<()>` where `Err` means "nothing was enqueued".

```rust
// sketch — linalg/drivers/trsm.rs
/// Solve `op(a) · x = alpha · b` (or `x · op(a)`) in place in `b`; column-major
/// presentation derived from the strides. Enqueues on `exec`; never synchronizes.
/// `Err(NotPresentable)` when an operand has no unit stride (the caller packs).
pub(crate) fn trsm<T: CublasScalar>(
    exec: &Arc<CudaStreamObj>,
    a: &CudaBuffer<T>, la: &Layout<Ix2>,
    b: &mut CudaBuffer<T>, lb: &Layout<Ix2>,
    flags: TrsmFlags,               // side, uplo, trans, diag, alpha
) -> Result<()> {
    let call = args::trsm(la, lb, flags)?;                   // pure: the table below
    let (oa, ra) = (order_input(a, exec)?, a.read_ptr_on(exec));   // cross-stream reads
    let (ob, rb) = (order_input(b, exec)?, b.read_ptr_on(exec));
    if call.rewrite_conj {
        elementwise::conj_in_place(exec, b, lb)?;           // ConjTrans on a row-major factor, step 1/3
    }
    let blas = exec.cublas().ok_or(Refusal::NoCublas)?;
    let status = blas.with_lock(|h| unsafe { T::trsm(h, &call, ptr(a, la), ptr_mut(b, lb)) });  // status -> Err
    if call.rewrite_conj {
        elementwise::conj_in_place(exec, b, lb)?;           // step 3/3
    }
    order_output(b, exec)?;                               // the write is ordered after the enqueue
    Ok(())
}
```

so that the driver's only inputs are the buffers and their 2-D layouts: the
entry never computes a leading dimension or folds an offset.

**The presentation table** (`linalg/args.rs`, pure, unit-tested by
re-deriving the same product through the declared leading dimensions — the
`cublas_args` testing rule). "Row-major slice" means `stride[1] == 1`: the
column-major reading of the same bytes is `Aᵀ`.

| routine | operand | row-major slice is served by | zero copy? |
|---|---|---|---|
| `potrf`, `potri`, `potrs`, `lauum`, `sytrf`, `syevd` (Hermitian / symmetric) | `a` | `uplo.flip()` on the same pointer, `lda = stride[1]` (the F view of a C Hermitian buffer is `Āᵀ`; the flipped triangle holds the factor) — CuPy factors C-order input with `FILL_MODE_UPPER` | yes |
| `trsm` | `a` (`trans` flag exists) | `NoTrans → OP_T`, `Trans → OP_N`, both with `uplo.flip()`; `ConjTrans` → **the D15 rewrite**: `conj(b)` in place, `OP_N` (as `Trans`), `conj(b)` again — two elementwise launches on `b`, no copy of `a` (the CPU builder materializes `conj(Aᵀ)` instead) | yes |
| `trsm` | `b` (in/out, no `trans` flag) | the role-swap identity `op(A)·X = B ⟺ Xᵀ·op(A)ᵀ = Bᵀ`: `m ↔ n`, `side.flip()`, `uplo.flip()`, `trans` flipped, `ldb = stride[1]`; then `a` is presented per its own layout | yes |
| `getrf`, `getrs`, `geqrf`, `orgqr`, `gesv`, `gesvd`, … | every matrix | **no trick**: pack — D2D transpose into a column-major work buffer, call, and transpose back if the call wrote through (LAPACKE's row-major bridge, at GPU speed: `to_contig_f(ColMajor)`-class kernels) | no (1–2 transposes) |
| any | neither stride is 1 | `NotPresentable` → the entry packs | no |

The point of the table: the policy that lives in CPU builders becomes a
**pure function of layouts** with an explicit "cannot" answer, so the entry
tier's only decision is *who owns the pack buffer* (fresh / in place / work
buffer written back — the ownership rule).

#### Memory accounting against the CPU tier (recovered from the skill §2/§2a/§2b and the builders)

The CPU tier's discipline, in its own words (skill `lapacke-translation`):
an f-prefer input is a **zero-copy pass by raw pointer with the `ld` derived
from the stride** (it need not equal `nrows`: padded and strided column-major
is free); a c-prefer input is bridged by a **full-matrix transpose through
the blocked serial kernel** (`orderchange_out_*_ix2_cpu_serial`: `BLOCK_SIZE`
tiles, arbitrary `lda`/`ldc`, offsets folded); a non-contiguous input is
cloned into the call order; **overwriting routines clone-or-consume regardless
of contiguity** through `overwritable_convert[_with_order]`, whose result is
a `TensorMutable` (`Owned` fresh / `Mut` in place / `ToBeCloned(view, work)`
written back by `clone_to_mut` = `view.assign(&work)`); the bridge temp lives
in the thunk and is **one matrix** (`lda_t × n`), allocated per slice; fresh
outputs take the call order (= the input's preference); offsets never cost a
copy; zero-size never reaches the driver. The Hermitian case needs no bridge
at all (the transposed-view `uplo` flip, "real and complex").

Side by side, extra memory per call beyond the result itself (`N = n²`
elements; "view" = read-only input, "mut" = consumed input, "1-US" = one unit
stride, "0-US" = none):

| routine class · input | CPU (BLAS devices) | CUDA (this design) |
|---|---|---|
| Hermitian in-place (`potrf`, `potri`, `potrs`, `lauum`, `sytrf`, `syevd`) · f-prefer view / mut | 0 (pointer, `ld`) | 0 (pointer, `ld`) |
| · c-prefer **mut** | 0 (transposed view, `uplo` flipped) | 0 (`uplo.flip()`) |
| · c-prefer view | 1·N (the fresh result) | 1·N (the fresh result) |
| · 0-US mut / view | N work + write-back / N clone | same |
| `trsm` · `a` f-prefer or c-prefer, `NoTrans`/`Trans` | 0 (`flip_trans` by view) | 0 (`OP_N`/`OP_T` + `uplo.flip()`) |
| `trsm` · `a` c-prefer, `ConjTrans` | 1·N in the builder (`conj(Aᵀ)` materialized); **0** in `cho_solve` (D15: conj `y`, `Trans`, conj `y`) | 0 (the rewrite, inside the driver) |
| `trsm` · `b` 1-US, any ownership | 0 (`Mut` in place; c-prefer through the reversed-axes view) | 0 (role swap) |
| `trsm` · `b` view (the result) | 1·(m·n) fresh in the input's order | same |
| `trsm` · `a` or `b` 0-US | 1 pack + (for `b` mut) write-back | same |
| general (`getrf`, `getrs`, `geqrf`, `orgqr`, `gesv`, `gesvd`, …) · 1-US f-prefer | 0 | 0 |
| · c-prefer **mut** | in place + **1·N temp** (r2c, call, c2r), per slice | in place + **1·N work buffer** (D2D pack, call, D2D unpack), per slice |
| · c-prefer view | clone (N) + temp (N): **peak 2·N** | parity: 2·N · alternative: **1·N** if the fresh output is column-major (strides diverge from the CPU result — Q-Grill) |
| · 0-US | clone/work + write-back | same |

> *Corrected 2026-12-05 (phase 8, against the landed code and its tests):*
> two cells of the table above were wrong. A **read-only** Hermitian input
> costs the fresh result (`1·N`) in *either* order — only a mutable input is
> zero-copy (`overwritable_convert` maps a view to a fresh copy; the test
> `builders_own_what_the_cpu_result_owns` asserts it). And the
> `ConjTrans` rewrite is not a CUDA-side idea awaiting a decision: the CPU
> `trsm_in_place` (behind `cho_solve`) already conjugates `y` twice, and the
> CUDA twin inherits it; only a direct `ConjTrans` call of the builder
> materializes `conj(Aᵀ)`.

Rules the CUDA tier inherits unchanged: `ld` floors at one; offsets fold
into the pointer; a stack is converted **once** by the ownership rule and
then every slice is derived from its own (identical-stride) layout; the pack
buffer is **one slice, reused by every slice of the stack** on the same
stream (stream-ordered reuse — the CPU thunk's per-slice temp, not a
whole-stack buffer: a whole-stack pack of a 1000 × 1024² f64 batch would be
8 GB where the CPU tier peaks at 8 MB); zero-size never reaches the library.
Where this design is **cheaper** than the CPU tier: `ConjTrans` on a
row-major factor inside the driver (0 vs 1·N). Where PyTorch and CuPy are
**more expensive** than both: PyTorch's `cloneBatchedColumnMajor` clones
every time (1·N even for an in-order mutable input); CuPy's `cholesky`
copies always. **The pointer-array batched entries are a memory regression
for general routines with c-prefer inputs** (every slice needs its own
column-major copy: `batch·N`), which is why they belong to the Hermitian
and triangular families (zero-copy presentations, pointer arrays of
`batch·8` bytes) and, for general routines, only behind the measured bit
with the memory cost stated (Q3).

Integers: dimensions and leading dimensions are checked against `i32::MAX`
in the derivation and refused (`InvalidValue`), never clamped; `ld` floors
at one; the `X` API is the ILP64 story later. Complex scalars go through
`cuFloatComplex`/`cuDoubleComplex` pointer casts (the `impl_cublas_scalar!`
route). The handles' locks are taken inside the launch (the
`with_math_mode` precedent); no math mode in wave 1.

### 3.4 Where the read-back went

Nowhere, by default. Info-bearing driver functions return an **`InfoSlot`**:

```rust
// sketch
pub(crate) struct InfoSlot { buf: CudaBuffer<i32>, index: usize }   // one i32 per slice in a per-call array

pub(crate) fn potrf<T: CusolverScalar>(exec, ws: &CudaBuffer<T>, info: &InfoSlot,
                                       a: &mut CudaBuffer<T>, la: &Layout<Ix2>, uplo: FlagUpLo) -> Result<()>
```

and the entry decides what to do with the slots **after the whole stack is
enqueued** (§3.6). Nothing in the driver tier waits for the device.

### 3.5 Entry tier: the contract that must match the BLAS devices

The `LinalgAPI` traits are generated from one table
([traits_def.rs](../../../rstsr/rstsr-linalg-traits/src/traits_def.rs)) and
take the device as a type parameter. For `rt::cholesky`, `rt::cho_factor`,
`rt::cho_solve`, `rt::solve_triangular` the CUDA impls must offer, for
`T ∈ {f32, f64, c32, c64}` (bound: the local `CudaLinalgScalar`, not
`BlasFloat`) and every `D: DimAPI`:

| aspect | rule (identical to the BLAS devices) |
|---|---|
| argument tuples | `(Tr, Option<FlagUpLo>)`, `(Tr, FlagUpLo)`, bare `Tr`; `cho_solve`: `((c, uplo), b)` and `(c, (uplo, b))`-style nested forms per the CPU tables |
| `Out` by ownership | read-only `a` → fresh `Tensor<T, DeviceCuda, D>`; consumed (`Tensor`/`TensorMut`) → the same `Tr`, written through |
| default triangle | `RowMajor ⇒ Lower`, `ColMajor ⇒ Upper` (device order) |
| matrix axes | last two under row-major, first two under column-major (`StackLayout`, reused) |
| batch | `a` and `b` broadcast against each other (`solve_plan`, reused) |
| in-place rule | immutable → fresh contiguous buffer in the input's preference; mutable in-order → in place (strided allowed, `ld` covers the gap); mutable off-order → work buffer, written back by `clone_to_mut` |
| output order | follows the input's preference for a fresh buffer, the buffer's own for in place (the CPU `overwritable_convert` rule) |
| other triangle | `cholesky`: zeroed; `cho_factor`: kept for a consumed input, zeroed for a read-only one (`clean` by ownership) |
| **failure** | **diverges**: CPU raises `InvalidValue` (not PD) from the call; CUDA returns the stack with the failed slices NaN (§3.6), or raises the same error under the opt-in flag |

### 3.6 The `info` policy (the one real decision)

*Grill outcome: A + B (D12–D13), plus the owner's addition — a query
`rt::cuda::linalg::poisoned(&device)` that reports and clears a per-stream
poison state (`GRILL-R2-QUESTIONS.md` Q3): one 4×`i32` device slot per
stream, marked by the same fused kernel that fills the failed slice; the
opt-in flag is then "query and raise after each call".*

Three options, with my recommendation first.

**A — no read-back, poison the failed slices (recommended).** One kernel
per call after the stack loop:

```cuda
// one block per slice; InfoPolicy says which info values are "bad"
__global__ void poison(const int* info, T* data, size_t n, int policy) {
    int i = blockIdx.x;  int v = info[i];
    bool bad = (policy == BAD_IF_NONZERO) ? (v != 0) : (v < 0);   // getrf: info > 0 is a valid factor
    if (!bad) return;
    for (size_t k = threadIdx.x; k < n; k += blockDim.x) data[(size_t)i * n + k] = T(nan, nan);
}
```

- **fully async** — consistent with the crate's execution model ("every op
  returns immediately; host reads synchronize explicitly") and with
  `trsm`'s singular behaviour on every device; zero syncs for every linalg
  entry, uniformly;
- **deterministic and visible**: what cuSOLVER leaves in `A` on failure is
  unspecified; NaN is a contract a user can test (`a.is_finite().all()` is
  a device reduction) and NaN propagates into downstream ops;
- cost: one launch (~3 µs) per info-bearing call, O(failed elements) work;
- the per-routine rule is the same table `map_lapack_info` encodes ("raise
  or not"): `potrf`/`potri`/`syevd`/`gesvd` → any nonzero; `getrf` →
  negative only;
- divergence to document in `lib.rs` and the entry docstrings; the CPU
  tests that assert `Err(InvalidValue)` on non-PD get CUDA twins that
  assert NaN.

**B — opt-in check.** `CudaRuntimeFlags::linalg_check_info` (default
off): the entry reads the info array back once per call after the loop
(one D2H of `batch × 4` bytes + one stream wait) and raises exactly what
the CPU raises. This is `cupyx.errstate(linalg='raise')`; it costs a
synchronization *only for those who ask*, and it gives tests and debugging
the CPU behaviour. A flag that turns a check **on** is not the footgun an
opt-out would be; the tensor-carries-its-device rule applies as usual.

**C — no read-back, no poison (CuPy today).** Leave whatever the library
left. Cheapest, but the failure is invisible and non-deterministic. Not
recommended unless P4 shows the library already NaNs the slice.

My position: **A + B** (B is ~30 lines once the slots exist).

### 3.7 Worked examples

**`dtrsm` → `solve_triangular`.** `rt::solve_triangular((a, b, uplo))` →
`cuda_impl_solve_triangular_f`: `solve_plan` (reused) → ownership rule on
`b` (fresh broadcast solution / in-place `b` / work buffer) → per slice:
`trsm(exec, a_slice_buf, la, b_slice_buf, lb, flags)` → write-back where
needed. N slices = N enqueues (+ copies only where the ownership rule
demands); zero syncs; `a` row-major → `OP_T`/rewrite, `b` row-major → role
swap, all inside the driver.

**`dpotrf` → `cholesky` / `cho_factor`.** `StackLayout` → square check →
ownership rule on `a` → `info = handle.info(batch)` → per slice:
`potrf(exec, ws, info.slot(i), a_buf, slice_layout, uplo)` with `ws`
allocated once for the largest `n` (all slices share `n`) → `poison(…)` →
`cholesky` only: `tri_mask(slice, uplo)` per slice (or one launch over
the stack). A c-contig input on the default row-major device is the
`uplo.flip()` row of the table: **no copy at all** for `cholesky(&a)` —
the factor lands in the requested triangle of a fresh row-major buffer,
exactly where `POTRF_` puts it on CPU.

**`cho_solve`.** Two `trsm` calls per slice; on a row-major device the
`ConjTrans` step takes the rewrite row (two `conj` kernels on `y`), no copy
of the factor. Fully async.

**`dpotri`.** New on both devices (CPU `inv` is GETRF + GETRI). On CUDA it
is one more driver function in the `potrf` mould (workspace + info +
poison); on CPU a `POTRIDriverAPI` + `POTRI_` builder + ten literal
LAPACKE thunks. Which entry exposes it is a scope question (Q4).

### 3.8 `tril` / `triu` on CUDA

`cholesky` zeroes the other triangle through `tril(result.view_mut())` /
`triu(..)`, which needs `DeviceCreationTriAPI<T>` (+ `DeviceRawAPI<MaybeUninit<T>>`,
`Raw: Clone`, both already hold). One flat kernel (decompose by the output
shape, zero where `col > row + k` for `tril`, `col < row + k` for `triu`)
gives the device op for all dtypes; the whole `TrilAPI`/`TriuAPI` family
comes with it from `rstsr-core`. First parity gap closed as a side effect.

### 3.9 Where it lives in the crate

*Grill amendment (D17): `trsm` is a BLAS routine — it is wrapped on the
cuBLAS side (per-stream cuBLAS handle, `CublasScalar`, the handle lock,
a pinned math mode), with a scheme of its own, distinct from the GEMM
driver chain; the cuSOLVER routines share only the derive → order →
enqueue → order frame and the `args`/`pack` helpers. Module names are
`GRILL-R2-QUESTIONS.md` Q5.*

Mirroring `matmul/` (one op family per directory, drivers adjacent, the
`mod.rs` an import/re-export file):

```
rstsr-cuda/src/
  cusolver_wrap/{mod,handle,error}.rs          machine layer (public; direct use like cutensor_wrap)
  linalg/mod.rs                                import/re-export only
  linalg/outer.rs, cross.rs                    moved from linalg.rs
  linalg/args.rs                               the pure presentation derivation + its re-derivation tests
  linalg/pack.rs                               D2D transpose pack/unpack
  linalg/convert.rs                            the ownership rule (BLAS devices' overwritable_convert)
  linalg/info.rs                               InfoSlot, InfoPolicy, the poison kernel, the opt-in check
  linalg/drivers/{mod,cublas_scalar,cusolver_scalar,trsm,potrf,potri}.rs
  linalg/{cholesky,solve_triangular,cho_factor,cho_solve}.rs   API-trait tables + cuda_impl_*_f
  kernels/tri.rs                               tril/triu mask; DeviceCreationTriAPI in creation.rs
tests/entry_develop/test_linalg_*.rs, test_driver_potrf.rs
```

## 4. Dependencies

`rstsr-cuda` gains `rstsr-linalg-traits` (the `LinalgAPI` traits, `stack`,
`FlagUpLo`/… via `rstsr-common`). It does **not** depend on
`rstsr-blas-traits` directly: the scalar bound is local (`CudaLinalgScalar`),
the flags are `rstsr-common`'s, the derivation replaces the builders, the
ownership rule is re-implemented. (`rstsr-linalg-traits` itself pulls
`rstsr-blas-traits`; that is transitive and unused.)

## 5. The recipe once the shape exists (why the rest is mechanical)

Per routine:

1. **`args.rs` row**: the presentation rule (a table row + a pure function
   + a re-derivation unit test).
2. **driver function** (`linalg/drivers/<routine>.rs`): generic over the
   local scalar trait; derive → order → enqueue → order; workspace and
   info through the handle; `Err` enqueued nothing. Two `impl_*_scalar!`
   lines per dtype (real/complex).
3. **`InfoPolicy` entry** (info-bearing routines): nonzero / negative.
4. **entry body** `linalg/<entry>.rs`: `StackLayout` → ownership rule →
   loop (derive-or-pack inside the driver) → poison → post-kernels;
   2-D input is the batch-of-1 case.
5. **tables**: the `duplicate_item` overloads, textually parallel to
   `blas_impl/<entry>.rs`.
6. **tests** (`tests/entry_develop/`): the driver layout matrix
   (f-contig, f-padded, c-contig, c-padded, non-contig, transposed × n ∈
   {1,2,3,5,6}) against a CPU oracle (`DeviceCpuSerial`/`DeviceFaer` via
   the `faer` feature), in-place buffer identity, zero size, non-PD → NaN
   (→ `Err` under the flag), a batch with one failing slice, off-order
   mutable write-back, column-major device, a SciPy fingerprint at 256
   (f64 + c64) with explicit `(rtol, atol)`.
7. **docs**: `lib.rs` coverage row, the failure-reporting divergence, an
   "Absent, and why" line per routine with no GPU route.
8. **bench** cell: 2-D and batched, vs the CPU device on the same tensors.

Waves: **W1** `trsm`, `potrf`, `potri`, `tril/triu`, the machine layer,
the derivation/pack/ownership helpers → `solve_triangular`, `cholesky`,
`cho_factor`, `cho_solve`. **W2** LU family (`getrf`, `getrs`,
`getrs`-with-identity for `getri`) → `lu`, `lu_factor`, `lu_solve`,
`solve_general`, `inv`, `det`, `slogdet`, `matrix_power`. **W3** QR
(`geqrf`/`orgqr` → `qr`), LDL (`sytrf` + `Xsytrs` → `ldl`,
`solve_symmetric`), eigh (`syevd`, `sygvd` → `eigh`, `eigvalsh`). **W4**
SVD (`gesvd`/`gesvdj` → `svd`, `svdvals`, hence `matrix_norm`,
`matrix_rank`, `pinv`), after a driver-mapping decision. **W5** the
pointer-array batched tier (`trsmBatched`, `potrfBatched` for `cholesky`,
`getrfBatched`…) behind a measured driver bit. `lstsq` and the
`eig`/Schur family: **declared absent**.

## 6. Questions for the grill (with my position)

**Status: round 1 settled — see [`DECISIONS.md`](DECISIONS.md) (D0–D22);
round 2 open in [`GRILL-R2-QUESTIONS.md`](GRILL-R2-QUESTIONS.md).** The
compute-mode investigation requested in round 1 is
[`COMPUTE-MODES.md`](COMPUTE-MODES.md) (cuBLAS `trsm` inherits TF32 from the
handle math mode — 11–25 % faster, residual 1e-7 → 1e-4; cuSOLVER 13.x has
no TF32 knob and f32 `potrf` is plain FP32 by measurement; f64 emulation
modes need the `X` entry — probe P8). The positions below are kept as the
round-1 record.

Settled by the steer (recorded, not asked): CUDA implements no CPU
`*DriverAPI` trait and shares nothing below `LinalgAPI`; the high-level
usage is identical for a concrete dtype/argument shape.

**Q1 — driver tier shape.** Plain `pub(crate) fn`s over `(exec, buffer +
2-D layout, flags)` with a pure `args.rs` derivation and `Err(NotPresentable)
→ pack` (the `cublas_args` + `with_gemm_call` shape). Alternative: an
internal `trait CudaLinalgDriver` so drivers can be chained like matmul's.
Position: plain functions; there is one implementation per routine, a chain
needs candidates.

**Q2 — `info` policy.** A (NaN poison) by default + B (opt-in
`linalg_check_info` that syncs and raises). Alternatives: C (no poison);
sync-always (PyTorch). Position: A + B; P4 decides whether the poison is
*needed* or merely *guaranteed*.

**Q3 — batched entries.** Loop of library calls in W1; pointer-array
entries in W5 behind a measured bit with PyTorch-style thresholds
(`trsmBatched` for `batch > 8 || n < 64`; `potrfBatched` for `cholesky`
only — it clobbers the other triangle that `cho_factor` must keep;
`getrfBatched`/`getrsBatched` by `n²` vs a dtype/batch threshold).
Evidence (§2.8): both frameworks keep *both* paths and choose by
measurement; composition from batched TRSMs covers the entries the
library lacks.

**Q4 — `potri`.** New on both devices (CPU side = a literal LAPACKE
translation); no public entry until an SPD-aware `inv` shape is decided
(`cho_solve((c, uplo), eye)` already covers the semantics).

**Q5 — workspace.** Per call from the pool, `_bufferSize` cached
(CuPy's model); alternative: grown per-stream buffer (the Lt precedent).

**Q6 — handle granularity.** One `cusolverDnHandle_t` per `CudaStreamObj`.
Evidence (§2.8): PyTorch and CuPy pool handles **per (CPU thread,
device)** with the current stream thread-local and no sharing; our stream
object already serializes its users, so per-stream handles plus the
library's thread-safety give the same lock-free property without a
thread-local pool. Not a question for either framework: no op launches a
batch from several host threads — rayon has no role inside CUDA entries.

**Q7 — naming/placement.** `cusolver_wrap/` + `linalg/{args,pack,convert,
info,drivers/<routine>,<entry>}.rs`; `linalg.rs` → `linalg/mod.rs`.
Alternative: CPU-mirroring names (`driver_impl/`, `linalg_impl/`).

**Q8 — the entry tables.** CUDA-local, textually parallel to `blas_impl/`
(given). A generic-table unification across all seven devices is a later
PR of its own.

**Q9 — f32 numerics.** Default math mode (no TF32 unless asked;
`cusolverDnSetMathMode` bound but unused); tolerance-tested; documented.

**Q10 — gaps.** `eig`, `eigvals`, `schur`, the matrix functions and
`lstsq` declared absent in `lib.rs`; no host hop.

**Q11 — tests.** CUDA-native with CPU oracles via the `faer` feature; the
shared `blas_tests_impl` bodies are not symlink-able (they name
`DeviceBLAS` and read host `raw()`).

**Q12 — wave 1 scope.** `trsm`, `potrf`, `potri` + `tril/triu` + machine
layer + helpers → `solve_triangular`, `cholesky`, `cho_factor`,
`cho_solve`; one branch off `main` (`678f4fd`); no PR until told.

**Q13 — the scalar bound.** Local `CudaLinalgScalar` (f32/f64/c32/c64)
rather than `BlasFloat` from `rstsr-blas-traits` — keeps the crate free
of a direct `rstsr-blas-traits` dependency (the `CudaMatMulMode`
precedent).

## 7. Probes to run before the grill decides

| # | probe | decides |
|---|---|---|
| P1 | `cudarc = { features = ["cusolver"] }` builds and loads here; the `CUDARC_CUDA_VERSION=12060` no-nvcc build (clippy, docs) still compiles | §3.1, CI |
| P2 | `potrf/potri_bufferSize` for n ∈ {1, 8, 64, 512, 1024, 4096} on f32/f64/c64; `cusolverDnCreate` time | Q5 footprint |
| P3 | do legacy `potrf`/`potri` leave the other triangle untouched? (tagged upper triangle) | the `cho_factor` consumed-input contract |
| P4 | **what does `potrf` leave in `A` on a non-PD input** — NaN-laced partial factor, or plausible garbage? | whether the poison kernel is *needed* or merely a guarantee (Q2) |
| P5 | `dtrsm` 1024² and a 1000-slice 16×16 batch vs OpenBLAS 8T; `potrf` 1024² f64 vs SciPy residual | W1 acceptance numbers, Q9 tolerances |
| P6 | price of the opt-in check: one `devInfo` D2H + stream wait after B ∈ {1, 16, 256, 4096} 16×16 `potrf`s | what Q2-B costs those who ask |
| P7 | the role-swap and `uplo`-flip derivations re-derived through declared `ld`s for all six layout cases (pure, `--lib`) | the `args.rs` table |

Probe sources live in this directory (`src/`), `CARGO_TARGET_DIR` at the
rstsr target dir.

## 8. Gotchas that apply here (from the memory index)

- Stream ordering: `order_input` before the enqueue, `order_output` after;
  never make a producer stream wait for a D2H consumer — the opt-in check
  (Q2-B) is exactly such a consumer and must use the read-event + drop-time
  wait form, not a blocking copy on the producer stream.
- Declared `ld` floors at one; over-`i32` refused, never clamped.
- Flags live on the tensor's device value (`with_flags` does not re-tag
  existing tensors) — relevant to Q2-B.
- Hardware tests skip **silently** without a GPU; `--lib` runs anywhere —
  the derivation table, the i32 refusal, the poison index math and the
  size-cache key are pure and belong in `#[cfg(test)]`.
- `CUDARC_CUDA_VERSION=12060` is the CI pin; clippy runs `--all-targets
  --all-features` with nvcc hidden — the `cusolver` feature must build
  there.
- `rustfmt --edition 2021` on changed files only.
- No decision ids in rstsr code; the Q-numbers stay here.
- The `lapacke-translation` skill's **gap-notice rule**: with CUDA's own
  driver tier the CPU recipe is not violated, but the CUDA recipe (§5)
  has no home yet — an ADR or a skill section once decided.

# L2 scout B — `svd`, `svdvals`, `SVDResult`, `SVDArgs`, `SVDArgs_`

Read-only fact pack for `phase3-l2-writer` (SVD scope). Checkout: `/home/a/rstsr_pack/rstsr`,
branch `261217/docs-revamp`, HEAD `0ae9b9151f43`. No build, test, cargo, or git mutation was
performed. Everything below is **source-derived** unless marked **tested** (a tracked test exists)
or **externally documented** (reference source/docs). Reference checkouts used:
NumPy `48fecee545` (2.5.2), SciPy `dcd143708c` (2.1.0.dev0), Array API 2025.12 `ff497ed8`,
netlib LAPACK `6ec7f2bc4` (v3.12.1), faer 0.24.4 (cargo registry), derive_builder 0.20.2.
Paths are relative to `/home/a/rstsr_pack/rstsr` unless prefixed `~/Git-Others/`, `~/Git-Repo/`,
or `~/.cargo/registry/src/...`.

**Volatility warning.** `rstsr-linalg-traits/src/traits_def.rs` was being actively edited by the
writer during this scouting (file grew from ~1743 to ~1855 lines; the SVD region moved from
~1076 to ~1125). All `traits_def.rs:NNN` citations below are a snapshot at 2026-12-19 ~01:25;
anchor by symbol name, not line number, before committing. Other cited files were unchanged at
HEAD. The untracked `tests/doc_draft/{svd,svdvals,schur,...}.rs` and `src/docs/*.md` present in
`git status` are concurrent WIP, **not** HEAD tests and are not used as evidence here (noted only
where the writer may want to reconcile).

This report is organized into the 12 requested fact areas. If the prompt's numbering differed,
use the section headings: §1 implementations/call forms, §2 builder/args/drivers, §3 ownership,
§4 shapes/batching/order, §5 dtypes, §6 availability/features/order defaults, §7 numerical
conventions (complex `vt`), §8 errors/panics/failure policy, §9 result type/conversions,
§10 reference semantics, §11 existing tests, §12 existing docs/cautions/runtime-unverified list.

## 0. Headline facts

1. **Complex `vt` is not uniform across devices: Faer returns `V^T` (unconjugated), CPU BLAS and
   CUDA/HIP return `V^H` (conjugate transpose).** CPU LAPACK GESVD/GESDD and cuSOLVER/hipSOLVER
   return `V^H`; RSTSR's faer wrapper takes faer's `V()` and applies only `into_reverse_axes()`
   (plain transpose) with no conjugation (`faer_impl/svd.rs:25-35`). So for complex input,
   `A = U diag(s) Vt` holds on CPU/CUDA/HIP but **not** on Faer, where `A = U diag(s) conj(Vt)`
   holds. Real inputs are unaffected (`conj` is identity). This is a **candidate bug in the faer
   complex `vt`**, not a design convention: faer documents `A = U S V^H`, its accessor `V()`
   returns the unconjugated factor, and faer's own tests reconstruct with `v.adjoint()`. No
   tracked faer complex test checks reconstruction or orthogonality; the faer c64 test only pins
   `fingerprint(vt.abs())`, which is conjugation-invariant. See §7.2 for the full trace and §12
   for doc treatment.
2. **Impact of the Faer `vt` issue is limited to the public `svd`/`SVDResult.vt` on Faer
   complex.** `svdvals` (faer `singular_values()`), Faer `matrix_rank` (via `svdvals`), and Faer
   `pinv` (computes from faer's `thin_svd` with explicit conjugation, never through RSTSR's
   `vt`) are unaffected; CPU/CUDA/HIP `pinv` and `matrix_rank` likewise do not consume RSTSR
   `vt`. Details in §7.4.
3. **The builder (`SVDArgs`/`SVDArgs_`) is accepted only on the six CPU BLAS devices, CUDA, and
   HIP.** `DeviceFaer` has **no** `SVDArgs`/`SVDArgs_` impls for either `svd` or `svdvals`
   (compile error). `DeviceCpuSerial` has no SVD impls at all. See §1.1, §2, §6.
4. **The builder is 2-D only; bare/tuple forms batch.** `SVDArgs_.a` is
   `TensorReference<'a, T, B, Ix2>` (`traits_def.rs:1177-1183`). Stacks are accepted only by the
   bare/tuple `svd` and bare `svdvals` forms; the builder fixes outputs to `u: Ix2`, `s: Ix1`,
   `vt: Ix2` (§1, §4).
5. **`full_matrices` is tri-state in the builder: `Some(true)` (default, full), `Some(false)`
   (thin), `None` (singular values only).** `svd` **requires `Some(_)`** and refuses `None`;
   `svdvals` **requires `None`** and refuses `Some(_)`. Both refusals are `InvalidValue` raised
   at entry time, not by `build()` (`blas_impl/svd.rs:134-153`, `svdvals.rs:92-109`; CUDA twins
   `func_impl/svd.rs:140-159`, `svdvals.rs:98-115`). Practical trap: `SVDArgs::default().a(view)`
   has `full_matrices = Some(true)`, so it works for `svd` but **must** add `.full_matrices(None)`
   for `svdvals`; `.full_matrices(false)` for `svdvals` also fails. Bare `svd` is full; bare
   `svdvals` has no `full_matrices` argument.
6. **Driver names and defaults differ by device.** CPU BLAS: default **`"gesdd"`**, accepts
   `"gesvd"` and `"gesdd"`; anything else is `InvalidValue` (case-sensitive, exact match).
   CUDA/HIP: default and only **`"gesvd"`**; `"gesdd"` is `UnImplemented` naming cuSOLVER /
   hipSOLVER; anything else is `InvalidValue`. Faer has no driver option (no builder). Driver is
   `Option<&'static str>` and can only be set through the builder; no bare/tuple form selects a
   driver (`traits_def.rs:1187-1189`; `ref_impl_blas.rs:2030-2044`; CUDA
   `ref_impl_blas.rs:832-844`; HIP identical). See §2.5.
7. **No public `SVDAPI`/`SVDvalsAPI` form writes through its input.** Bare, tuple, builder, and
   manual `SVDArgs_` forms all reach the driver through an immutable view
   (`ref_impl_blas.rs:2034,2040`; CUDA `ref_impl_blas.rs:836`). A mutable view passed to the
   builder (`.a(a.view_mut())`) is accepted but copied and left unchanged. The low-level
   `GESVD`/`GESDD` builders *can* factor a mutable in-order input in place, but that is not
   reachable through `SVDArgs`/`SVDAPI`. The module docs' sentence that a mutable reference
   "handed to this function directly is factored in place" is stale/inaccurate for the current
   SVD path (`blas_impl/svd.rs:11-15`, `svdvals.rs:11-15`) — do not copy it into public docs.
   See §3.
8. **Matrix axes and batch placement follow the device's default order.** RowMajor (default):
   matrix axes are the last two, batch leads; ColMajor: matrix axes are the first two, batch
   trails. Output shapes likewise: RowMajor `u [B..., M, Uc]`, `s [B..., K]`, `vt [B..., Vr, N]`;
   ColMajor `u [M, Uc, B...]`, `s [K, B...]`, `vt [Vr, N, B...]` (single 2-D input has no batch;
   shape is `[M,N]` in both orders). This differs from NumPy/SciPy/Array API, which always use
   the last two axes regardless of memory layout. `K = min(M,N)`; full `(Uc,Vr)=(M,N)`, thin
   `(Uc,Vr)=(K,K)` (`stack.rs:20-36`; `faer_impl/batch.rs:29-43`; CUDA
   `func_impl/svd.rs:31-49`). See §4.
9. **Zero-size matrices and empty batches do not call the driver on CPU/CUDA/HIP.** For `M=0` or
   `N=0`: `s` empty; no factors → `(s, None, None)`; thin → `U (M,0)`, `Vt (0,N)`; full → `U`
   identity `(M,M)`, `Vt` identity `(N,N)`. Empty batch (a batch axis of length 0) returns
   correctly shaped zero-size-batch outputs with no slice iteration and no driver call. Shapes
   and evidence in §4.6. Builder runtime checks (`full_matrices`, invalid driver) still run
   before this short-circuit; a zero-size matrix with `.driver("nope")` still errors.
10. **Failure policy differs strongly between CPU and CUDA/HIP by default.** CPU: any nonzero
    LAPACK `info` becomes an `InvalidValue` (or `MemoryError` for workspace sentinel), returned
    by `_f` / panicked by the anchor. CUDA/HIP: default `linalg_check_info = false` → no host
    wait, failed outputs NaN-filled by a poison kernel, first failure recorded per stream,
    queryable/clearing via `linalg::poisoned_f`; set `linalg_check_info = true` to opt into a
    one-D2H check that raises `InvalidValue` naming slice and info. cuSOLVER/hipSOLVER absence
    and compute-rule exhaustion are `UnImplemented`; a missing builder field is
    `BuilderError(UninitializedFieldError("a"))`. See §8.
11. **Dtypes in practice: `f32`, `f64`, `Complex<f32>`, `Complex<f64>` only.** `s` is always
    the real counterpart (`T::Real`: `f32`/`f64`), while `u`/`vt` keep input dtype `T`. No
    f16/bf16, integer, or mixed-precision SVD in the implemented drivers. See §5.
12. **Writing guidance from the evidence:** document the intended contract `A = U diag(s) V^H`
    (`vt = V^H`) for CPU BLAS/CUDA/HIP (verified by tracked tests and LAPACK/cuSOLVER docs), and
    **qualify it for Faer complex** (current code returns `V^T`; use `A = U diag(s) conj(vt)` or
    avoid a universal complex-reconstruction claim/doctest). Do not write "vt is the transposed
    right singular vectors" unqualified: for complex BLAS/CUDA/HIP it is the **conjugate**
    transpose. See §12.1 for exact wording issues in the current WIP docs.

## 1. Implementations and accepted call forms

### 1.1 Device × family × form matrix

| Device (type) | `svd` bare `a` | `svd` tuple `(a, full)` | `svd` builder (`SVDArgs`/`SVDArgs_`) | `svdvals` bare `a` | `svdvals` tuple | `svdvals` builder | Driver |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CPU BLAS: `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`, `DeviceKML`, `DeviceAccelerate` (all `DeviceBLAS` in-crate) | yes | yes | **yes** | yes | **no** | **yes** | GESDD default; GESVD/GESDD selectable |
| `DeviceCuda` | yes | yes | **yes** | yes | **no** | **yes** | GESVD only; default `"gesvd"` |
| `DeviceHip` | same as CUDA | same as CUDA | **yes** | yes | **no** | **yes** | GESVD only (hipSOLVER); default `"gesvd"` |
| `DeviceFaer` | yes | yes | **no (compile error)** | yes | **no** | **no (compile error)** | faer built-in `svd`/`thin_svd`/`singular_values`; no name |
| `DeviceCpuSerial` | no impl | no impl | no impl | no impl | no impl | no impl | — |

The three generic `a` spellings accepted by each implemented impl are: `&TensorAny<R, T, Dev, D>`
(e.g. `&a`), `TensorView<'_, ...>` (e.g. `a.view()`), and owned `Tensor<T, Dev, D>` (e.g. `a`).
Because the `&TensorAny<R, ...>` impl is generic over `R: DataAPI<Data = Raw<T>>`, a **reference
to** a view (e.g. `&a.view()`, `&a.view_mut()`) also satisfies that impl; a **by-value** mutable
view (`a.view_mut()`) does not match any bare/tuple impl (compile error). Mutable views reach SVD
only through the builder's `.a(a.view_mut())` (or a manual `SVDArgs_` record). See §2.4 for exact
setter types.

Source anchors:

- CPU BLAS `svd`: full-args impls `blas_impl/svd.rs:61-94` (`(&TensorAny<R,...,D>, bool)` at
  `:61-76`; duplicated `(Tensor, bool)` / `(TensorView, bool)` at `:78-94`); bare sub-args impl
  at `:100-117`; builder impls `:123-132` (`SVDArgs`) and `:134-153` (`SVDArgs_`).
- CPU BLAS `svdvals`: `blas_impl/svdvals.rs:46-58` (`&TensorAny`), `:60-75` (`Tensor` /
  `TensorView`), `:81-90` (`SVDArgs`), `:92-109` (`SVDArgs_`). No tuple impl.
- CUDA `svd`: `func_impl/svd.rs:67-100` (full-args), `:106-123` (bare), `:129-159` (builder).
  CUDA `svdvals`: `func_impl/svdvals.rs:52-81`, `:87-115`. HIP files are byte-identical twins
  (`crates-device/rstsr-hip/src/linalg/func_impl/{svd,svdvals}.rs`; verified identical to CUDA
  during scouting; the internal type is named `DeviceCuda`, publicly aliased `DeviceHip` at
  `crates-device/rstsr-hip/src/lib.rs:81`, `src/prelude.rs:71`).
- Faer `svd`: `faer_impl/svd.rs:70-94` (tuple for `&TensorAny`/`TensorView`/`Tensor`),
  `:96-119` (bare via `(self, true)`). Faer `svdvals`: `faer_impl/svdvals.rs:37-57`. No
  `SVDArgs`/`SVDArgs_` impls.
- the `blas_impl/*.rs` files are not compiled inside `rstsr-linalg-traits`; they are symlinked
  into each CPU device crate as `src/linalg_auto_impl/{svd,svdvals}.rs` under feature `linalg`
  (e.g. `crates-device/rstsr-openblas/src/linalg_auto_impl/svd.rs` →
  `rstsr-linalg-traits/src/blas_impl/svd.rs`; gate at
  `crates-device/rstsr-openblas/src/lib.rs:15-16`). Hence macro `file!()` prefixes in errors from
  those files name the compiled device-crate symlink path, not `blas_impl/...`.

### 1.2 `svd` call forms in Rust (all devices with SVD)

Let `a: Tensor<...>` and `view = a.view()`:

```rust
let r = rt::linalg::svd(&a);                 // full, borrowed
let r = rt::linalg::svd(view);                // full, view (a still usable)
let r = rt::linalg::svd(a);                   // full, consumes owned a (a not written)
let r = rt::linalg::svd((&a, false));         // thin, borrowed
let r = rt::linalg::svd((view, false));       // thin, view
let r = rt::linalg::svd((a, false));          // thin, consumes owned a
let r = rt::linalg::svd((&a, true));          // explicit full
// plus the `_f` variants for Result<...>.
```

- `full_matrices` in tuple forms is plain `bool` only (`true`/`false`), not `Option<bool>`.
- Passing an owned `Tensor` consumes it even though the SVD path never writes through it; pass
  `&a` or `a.view()` if the input is needed after the call.
- There is no two-argument free-function form `svd(a, false)`; the second parameter is a tuple.
- `rt::linalg::svd` is the panic-on-error anchor; `svd_f` is the fallible form. Both generated
  from the `duplicate!` tables in `traits_def.rs` (`:70-71`, `:125-126`, `:176-177` currently
  have empty docs rows `[]`). The non-`_f` anchor calls `.rstsr_unwrap()`; see §8.1.
- Builder forms are listed in §2.

### 1.3 `svdvals` call forms in Rust

```rust
let s = rt::linalg::svdvals(&a);      // values only, borrowed
let s = rt::linalg::svdvals(a.view()); // view
let s = rt::linalg::svdvals(a);        // consumes owned a
let s = rt::linalg::svdvals_f(view);   // Result<Tensor<...>>
// CPU BLAS / CUDA / HIP only:
let s = rt::linalg::svdvals(SVDArgs::default().a(a.view()).full_matrices(None));
let s = rt::linalg::svdvals(SVDArgs::default().a(a.view()).full_matrices(None).build()?);
```

- **No tuple form**: `svdvals((&a, false))` does not compile on any device. `full_matrices` is
  not a bare/tuple argument; the result shape is always `(..., K)` / `(K, ...)`.
- **No tuple/mutable-view form**. A mutable view is accepted only via the builder `.a(...)`.
- On `DeviceFaer` the builder form does not compile at all.

### 1.4 Compile-time rejections (source-derived; not compiled by this scout)

- `svd(a.view_mut())`, `svd((a.view_mut(), false))`, `svdvals(a.view_mut())`: by-value mutable
  views are not among the duplicated impl types and are not converted implicitly. (A
  **reference** to a mutable view, `svd(&a.view_mut())` or `svd((&a.view_mut(), false))`, does
  match the generic `&TensorAny<R,...>` impl; it is accepted and read-only.)
- `svd(SVDArgs::default().a(three_d_view))`: compile error (builder's `a` field is statically
  `Ix2`).
- Opposite of the builder: bare/tuple forms are generic over `D`. 3-D+ `Tensor`/`TensorView`/
  `&TensorAny` inputs **compile** and are treated as a batch (e.g. `svd(a)` where `a` is a 3-D
  view); `svd(&3d_view)` works for the same reason. Rank < 2 is a **runtime** `InvalidLayout`
  for the forms that compile (`Ix1`, dynamic `IxD`); static `Ix0` lacks the `DimSmallerOneAPI`
  bound and fails to compile. See §4.1.
- `svd(SVDArgs::default().a(&a))`: `&Tensor` does not implement `Into<TensorReference>`; use
  `.a(a.view())`.
- `svd(SVDArgs::default().a(a))`: owned tensors do not implement `Into<TensorReference>`.
- `.driver(runtime_string)` / `.driver(&runtime_string)` / `.driver(Some(&runtime_string))`:
  the field is `Option<&'static str>`, so non-`'static` strings do not compile. Literals and
  `&'static str` work.
- `SVDArgs::default()` with no fields and no type annotation cannot infer `('a, B, T)`; annotate
  (`let b: SVDArgs<'_, DeviceOpenBLAS, f64> = SVDArgs::default();`) or set `.a(...)` to drive
  inference.

## 2. `SVDArgs`/`SVDArgs_` builder

### 2.1 Definition, names, exports (snapshot)

- `SVDResult<U, S, Vt>`: `traits_def.rs:1125-1132`; conversions `:1134-1144`.
- `SVDArgs_<'a, B, T> where B: DeviceAPI<T>`: `traits_def.rs:1177-1190`; derives
  `#[derive(Builder)]`, `#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]`
  (`:1175-1176`), fields public.
- `pub type SVDArgs<'a, B, T> = SVDArgs_Builder<'a, B, T>;` at `traits_def.rs:1208`. The generated
  builder type is named `SVDArgs_Builder`.
- Exports: `rstsr-linalg-traits/src/prelude.rs:24-29` exports `SVDArgs`, `SVDArgs_`,
  `SVDArgs_Builder`, `SVDResult` (and API traits/functions at `:1-21`); the facade re-exports
  them as `rt::linalg::*` / `rstsr::prelude::linalg::*`
  (`rstsr/src/prelude.rs:36-39`; `rstsr/src/lib.rs:132-135,172-176`). `rstsr` requires the
  `linalg` feature for this surface (see §6.1).
- Tracker rows: `tests/tracking/doc_coverage.csv:56-57` (`family:svd`, `family:svdvals`),
  `:72` (`type:SVDResult`), `:91` (`builder:SVDArgs`); `:90` is the `builder:EighArgs` exemplar.

### 2.2 Fields, defaults, accepted setter values

| Field | Type | Default | Required | Setter accepts | Meaning / notes |
| --- | --- | --- | --- | --- | --- |
| `a` | `TensorReference<'a, T, B, Ix2>` | none | **yes** | `into` from `TensorView<'a, T, B, Ix2>` or `TensorViewMut<'a, T, B, Ix2>` (or identity `TensorReference`) | 2-D operand; `'a` is the borrow lifetime. Use `.a(a.view())` / `.a(a.view_mut())`. `&Tensor`, owned `Tensor`, and non-2-D views do not implement the conversion. |
| `full_matrices` | `Option<bool>` | `Some(true)` | no | `bool` or `Option<bool>` (no `strip_option`) | `Some(true)` full, `Some(false)` thin, `None` values only. `.full_matrices(false)`, `.full_matrices(Some(false))`, `.full_matrices(None)` all compile. |
| `driver` | `Option<&'static str>` | `None` | no | `&'static str` or `Option<&'static str>` | LAPACK-family driver name; `None` → device default. Runtime strings do not compile (`'static`). |

Anchors: `traits_def.rs:1181-1189`; accepted setter conversion facts from
`rstsr-core/src/tensorbase.rs:268-294` (`TensorView`/`TensorViewMut` → `TensorReference`, no
`&Tensor`/owned impls), setter attributes `#[builder(setter(into))]`/`#[builder(setter(into),
default = ...)]` at `traits_def.rs:1181-1188`. The builder consumes itself on setter calls
(`pattern = "owned"`), so chaining is `.default().a(...).full_matrices(...).driver(...)` and
`.build()` consumes the builder.

### 2.3 Lifetimes and ownership

- The record owns only a borrowed `TensorReference<'a, T, B, Ix2>` plus plain `Option` fields; it
  never owns input data and cannot outlive `a`. Built records cannot be stored beyond the
  borrow. No `Arc`/clone of `a`.
- `driver` is independently `'static`; it is not tied to `'a`.
- Outputs of `svd`/`svdvals` are owned tensors with no lifetime tie to the builder or input, so
  after `svd(builder)`/`svd(record)` returns, the result outlives the builder and may outlive the
  input (if input was moved/consumed or a view dropped? if a view was passed, the input must
  still be alive only during the call; outputs are own buffers).
- `SVDArgs::default()` is a builder value; `SVDAPI for SVDArgs` builds the record internally via
  `self.build()?` (`blas_impl/svd.rs:123-132`; CUDA `func_impl/svd.rs:129-138`), so passing an
  un-built builder works and reports a missing-`a` error from the entry (`_f` Err; panic anchor
  panics). Passing a built `SVDArgs_` is accepted directly (`blas_impl/svd.rs:134-153`; CUDA
  `func_impl/svd.rs:140-159`).
- `SVDArgs_` is also constructible as a struct literal (all fields public), as the library does
  internally: `SVDArgs_ { a: a_orig.view().into(), full_matrices: None, driver: None }`
  (`ref_impl_blas.rs:1165`). Public docs should steer users to the builder but need not claim
  the record is private; the tracker says "keep the built record separate".

### 2.4 Build-time vs run-time errors

- **Missing `a` (build-time)**: `SVDArgs::default().build()` returns
  `Error { inner: RSTSRError::BuilderError(UninitializedFieldError("a")) }`. The
  `From<UninitializedFieldError> for Error` mapping is `rstsr-common/src/error.rs:148-150`;
  `BuilderError` variant at `:40`; the `derive_builder` 0.20.2 error displays as
  `Field not initialized: a` (`~/.cargo/.../derive_builder-0.20.2/src/error.rs:10,26`) and debugs
  as `UninitializedFieldError("a")`. This is not an `InvalidValue`.
- **`full_matrices` mismatch (run-time, after `build()`)**:
  - `svd` with `full_matrices = None` → `InvalidValue`, message contains
    `` `svd` must compute UV. Refer to `svdvals` if UV is not required. `` (CPU
    `blas_impl/svd.rs:142-146`; CUDA `func_impl/svd.rs:148-152`; HIP identical).
  - `svdvals` with `full_matrices = Some(_)` → `InvalidValue`, message contains
    `` `svdvals` must not compute UV. Refer to `svd` if UV is required. `` (CPU
    `blas_impl/svdvals.rs:100-104`; CUDA `func_impl/svdvals.rs:106-110`; HIP identical).
  - These checks happen in the `SVDArgs_` impls; they fire even for zero-size matrices and
    before driver dispatch. `build()` itself accepts any combination.
- **Invalid driver (run-time)**: `InvalidValue`, message contains `"driver" = "<value>"`
  (macro `rstsr_invalid!` at `rstsr-common/src/error.rs:259-278`), raised in
  `ref_impl_blas.rs:2044` (CPU) / CUDA `ref_impl_blas.rs:844` / HIP twin. Applies to both
  `svd` and `svdvals` on supported devices.
- **CUDA/HIP `"gesdd"` (run-time)**: `UnImplemented`, message
  `"<cuSOLVER|hipSOLVER> has no divide-and-conquer `gesdd`; ask for `gesvd`"` (CUDA
  `ref_impl_blas.rs:839-843`; HIP identical; solver name from `backend::SOLVER`,
  `crates-device/rstsr-cuda/src/backend.rs:69` / HIP `:14`).
- **Non-2-D builder operand**: statically impossible; `.a(3d_view)` fails to compile. Bare/tuple
  1-D/0-D input fails at run time with `InvalidLayout` §4.1; 3-D+ is a batch.
- **CUDA/HIP solver/rule failures** are `UnImplemented` from the driver layer (solver absent,
  no compute rule) — see §8.4.

### 2.5 Drivers

| Device | Default (`driver: None`) | Accepted names | Refused | Source |
| --- | --- | --- | --- | --- |
| CPU BLAS (all six) | `"gesdd"` | `"gesvd"` → GESVD; `"gesdd"` → GESDD | anything else → `InvalidValue`; case-sensitive (`"GESVD"` invalid) | `ref_impl_blas.rs:2030-2044`; GESVD/GESDD builders `rstsr-blas-traits/src/lapack_svd/{gesvd,gesdd}.rs` (mapped info at `:122`/`:115`) |
| CUDA | `"gesvd"` | `"gesvd"` → cuSOLVER `?gesvd` family | `"gesdd"` → `UnImplemented`; anything else → `InvalidValue` | CUDA `ref_impl_blas.rs:832-844`; GESVD driver `xgesvd.rs` |
| HIP | `"gesvd"` | `"gesvd"` → hipSOLVER `?gesvd` family | `"gesdd"` → `UnImplemented`; anything else → `InvalidValue` | HIP `ref_impl_blas.rs` twin (identical) |
| Faer | no builder, no driver option | — | builder forms do not compile | `faer_impl/svd.rs:70-119` |

- Driver is selected only by the builder's `driver` field. Bare/tuple forms use the default:
  `svd`/`svdvals` CPU → GESDD; CUDA/HIP → GESVD; Faer → faer's own algorithm.
- CPU GESVD vs GESDD produce the same singular values mathematically; factors are
  backend-chosen (see non-uniqueness §7.5); GESDD is divide-and-conquer, GESVD is QR-iteration
  based. RSTSR tests directly exercise both driver builders and compare `s` agreement
  (`svd_layout.rs:209-227`; shared driver tests).
- CUDA/HIP have **no** GESDD driver; `"gesdd"` is a declared absence, not a fallback
  (`CUDA/ref_impl_blas.rs:813-816,839-843`). The `svdvals` builder accepts the same `driver`
  field, so CPU users can request `"gesvd"` for values-only; CUDA/HIP only `"gesvd"`.
- For CPU, driver validation occurs before the GESVD/GESDD builders' zero-size shortcut (the
  driver is matched in `ref_impl_blas.rs:2030-2044` before calling the builder); an invalid
  driver on a 0×3 matrix still errors. Same for CUDA/HIP (`ref_impl_blas.rs:832-844`).
- The `GESVD`/`GESDD` low-level builders have their own defaults (`full_matrices` false? see
  `rstsr-blas-traits/src/lapack_svd/*.rs` builder defaults) — those are not the public SVD
  builder defaults. Public `SVDArgs` defaults are full mode and device driver as listed above.

### 2.6 Off-order mutable behavior (the EighArgs-builder analog)

`EighArgs` docs cover an in-order/off-order mutable split for its `a`/`b` fields. SVD has **no
such split**: the only tensor field, `a`, is never written through, regardless of whether it is
an immutable view, a mutable view, or off-order. A mutable view of any layout/order is accepted
by the setter and is copied by the driver path; the caller's data is unchanged. There are no
subset/extra fields accepted-then-refused (unlike Eigh's `subset_by_index`/`subset_by_value`);
the only accepted-but-refused values are the `full_matrices`/driver mismatches above. Also no
`eig_type`-like field; no `b`; no side option.

## 3. Ownership, aliasing, scratch, write-back

### 3.1 Input

- **Public `SVDAPI`/`SVDvalsAPI` never writes the input** (source trace; some tracked tests assert
  an immutable input is untouched, and in-progress doc_draft tests probe mutable-view/pointer
  preservation):
  - CPU/CUDA/HIP bare/tuple forms take `a`/view/`&a` and call the `blas_impl_*_f` entry with a
    `TensorReference`; the entry converts with `overwritable_convert_with_order(a, order)`
    (`blas_impl/svd.rs:36`; `svdvals.rs:28`; CUDA `func_impl/svd.rs:42`; `svdvals.rs:34`).
    Immutable input → full copy; mutable in-order input → reusable buffer; mutable off-order
    input → copy-on-write scratch (`rstsr-core/src/tensor/tensor_mutable.rs:227-247`). Then the
    per-slice loop builds `SVDArgs::default().a(TensorReference::from(slice))...`, and
    `ref_impl_svd_simple_f` hands the driver `.a(a.view())` — an immutable view — even when
    `slice` was mutable (`ref_impl_blas.rs:2034,2040`; CUDA `ref_impl_blas.rs:836`; HIP twin).
    The driver builder's `overwritable_convert_with_order` then copies the immutable view.
  - Builder forms: `SVDArgs` → built `SVDArgs_` → `ref_impl_svd_simple_f` → same `.a(a.view())`
    driver call. Even if `.a(a.view_mut())` was used, the record's mutable reference is viewed
    immutably before the driver; input is untouched.
  - Faer: `faer_impl_svd_f`/`faer_impl_svdvals_f` take `TensorView` and pass it via
    `a.into_faer()` to faer's read-only matrix API (`faer_impl/svd.rs:15-16`,
    `faer_impl/svdvals.rs:14-15`); outputs are then copied into fresh RSTSR tensors.
  - CUDA/HIP wide arm: `xgesvd.rs` factors the conjugate transpose for `m < n` into scratch;
    it does not write the caller's `a` through these SVD entries (the direct GESVD builder can
    overwrite its own mutable `a`; see next bullet). Wide-arm relay is
    `CUDA/driver_impl/cusolver/svd/xgesvd.rs:466-475,533-537`; tests cover it (`builder` complex
    and `policy` c64 reconstruction).
- **The low-level `GESVD`/`GESDD` builders are different**: they use
  `overwritable_convert_with_order` on their own `a` operand, so a mutable in-order `a` can be
  factored in place (their own docs: CPU `rstsr-blas-traits/src/lapack_svd/gesvd.rs:49-52`, CUDA
  `lapack_svd/gesvd.rs:84-90`; test evidence `test_linalg_builders.rs:415-419` asserts the
  immutable input is untouched for GESVD). This in-place capability is not reachable through
  `SVDArgs`/`SVDAPI` because `ref_impl_svd_simple_f` always passes a view.
- **Stale module-doc sentence**: `blas_impl/svd.rs:11-15` and `blas_impl/svdvals.rs:11-15` say
  both "The input is never written through the `SVDAPI`/`SVDvalsAPI` overloads" (true) **and**
  "A mutable reference handed to this function directly is factored in place when its layout
  matches the device order" (false for the current `ref_impl_blas.rs:2034,2040`, which passes
  `.a(a.view())`). Do not repeat the in-place sentence in public docs. The first sentence is the
  accurate public contract.
- Error/poison cases: through the public entries, a driver failure leaves the input unchanged
  (CPU returns Err before any write-back; CUDA/HIP input was copied; faer read-only). The
  low-level GESVD builder can leave a failed in-place operand partially overwritten; not exposed
  by SVDAPI.

### 3.2 Outputs

- Every returned tensor is freshly allocated; none aliases the input, and `u`, `s`, `vt` never
  alias each other for results produced by `svd`:
  - CPU/CUDA/HIP bare/tuple entries allocate `u`/`s`/`vt` with `zeros_f(...)` (or `out` for
    `svdvals`) before the loop (`blas_impl/svd.rs:38-40`; `svdvals.rs:30-31`; CUDA
    `func_impl/svd.rs:44-46`; `svdvals.rs:36-37`) and fill per-slice outputs via `assign_f`.
  - Builder forms construct fresh driver outputs (`empty_f`/`eye_f` in the GESVD/GESDD builders;
    CPU `lapack_svd/gesvd.rs:84-95`; CUDA `lapack_svd/gesvd.rs:126-132`) and return them after
    `into_dim`; `s` is freshly allocated real storage (`T::Real`), `u`/`vt` fresh `T` storage.
  - Faer allocates fresh outputs in `faer_impl_svd_f` and copies per-slice faer factors
    (`faer_impl/svd.rs:26-35,46-63`); no alias to input.
- The **type** `SVDResult<U,S,Vt>` does not enforce independence (fields are public and fully
  generic); the guarantee is a property of the producers, not of the struct.
- CUDA/HIP GESVD alloc-trace evidence exists for the **low-level builder**, not for SVDAPI:
  `test_linalg_builders.rs:484-501` witnesses 4 buffers for full GESVD (s+u+vt+superb) and 2 for
  values-only (s+superb); SVDAPI entries add their own preallocated outputs and per-slice
  driver buffers. Do not cite that count as SVDAPI allocation count.
- Contiguity nuance: bare/tuple entries allocate outputs via `zeros_f` → contiguous in the
  device default order. Builder entries delegate to GESVD/GESDD, whose `internal_run` picks the
  output storage order with `get_output_order(&[], &[(a.c_prefer(), a.f_prefer())],
  device.default_order())` (`rstsr-blas-traits/src/lapack_svd/gesvd.rs:52`; CUDA
  `lapack_svd/gesvd.rs:95`; helper `rstsr-core/src/tensor/manipulation/output_order.rs:28-55`).
  An F-preferring input on a RowMajor device yields ColMajor-stored outputs (logical shapes are
  still `[M,Uc]`/`[Vr,N]`). Faer outputs are always contiguous in device order
  (`into_contig(device.default_order())`, `faer_impl/svd.rs:34-35`). Public docs should promise
  shapes, not storage contiguity, for the builder path.
- `svdvals` outputs: `s` only; no `U`/`VT` buffer is returned by the entries. Internally the
  driver may compute/return none for UV (`compute_uv=false`), and `ref_impl_svd_simple_f`
  discards any factor options (`blas_impl/svdvals.rs:105`; CPU `ref_impl_blas.rs:2024-2028`).

## 4. Shapes, rank, batching, order, layout

### 4.1 Rank check

- Bare/tuple entries (all devices): require `ndim >= 2`; otherwise `InvalidLayout`, message
  `"linalg: expected at least 2 dimensions, got {ndim}"` (plus macro condition suffix
  `: ndim >= inner_ndim`), raised at `stack.rs:21` (CPU/CUDA/HIP) or `faer_impl/batch.rs:40`
  (faer). Macro format is in `rstsr-common/src/error.rs:182-210`.
- 3-D+ input is treated as a batch (never an error): the leading axes are batch under RowMajor,
  trailing under ColMajor.
- Builder: static 2-D (`Ix2`) only; rank is a compile-time property; no runtime rank error from
  the builder.
- `D::SmallerOne` mapping: `Ix2→Ix1`, `Ix3→Ix2`, `Ix4→Ix3`, …, `IxD→IxD`
  (`rstsr-common/src/layout/dim.rs:113-140`), so for dynamic `D=IxD` the returned `s` type is
  `IxD` with runtime rank `D-1`.

### 4.2 Matrix axes and batch placement

- RowMajor device (default): matrix axes = last two shape axes; batch = leading axes. Input
  `[B..., M, N]`; output `u [B..., M, Uc]`, `s [B..., K]`, `vt [B..., Vr, N]`.
- ColMajor device: matrix axes = first two shape axes; batch = trailing axes. Input
  `[M, N, B...]`; output `u [M, Uc, B...]`, `s [K, B...]`, `vt [Vr, N, B...]`.
- Single 2-D matrix: shape is always `[M, N]` and outputs `[M,Uc]`, `[K]`, `[Vr,N]`; device order
  affects storage/loop, not the 2-D shape.
- Definitions: `K = min(M,N)`; full (`full_matrices = true`, default): `Uc = M`, `Vr = N`; thin
  (`false`): `Uc = K`, `Vr = K`. For `svdvals`, output `s` only: `[B..., K]` / `[K, B...]` /
  `[K]` for 2-D.
- Sources: `stack.rs:20-36`; `faer_impl/batch.rs:29-43`; CPU/CUDA `blas_impl`/`func_impl`
  shape code (`blas_impl/svd.rs:27-43`; CUDA `func_impl/svd.rs:33-49`).
- **No broadcasting**: SVD has a single input, so there is no batch-union broadcast; the output
  batch shape equals the input batch shape. (Batch-shaped tolerances exist for `pinv`/
  `matrix_rank`, not for SVD.)
- `s` is rank `D-1` for generic forms (type `D::SmallerOne`), always real (`T::Real`). For an
  `IxD` input, `s` is `IxD` with rank `ndim-1` at runtime.

### 4.3 Shape table (per-output rules)

| Case | `u` | `s` | `vt` |
| --- | --- | --- | --- |
| `svd` full, 2-D `M×N` | `[M,M]` | `[K]` | `[N,N]` |
| `svd` thin, 2-D `M×N` | `[M,K]` | `[K]` | `[K,N]` |
| `svdvals`, 2-D `M×N` | — | `[K]` | — |
| `svd` stacked, RowMajor `[B...,M,N]` | `[B...,M,M]` / `[B...,M,K]` | `[B...,K]` | `[B...,N,N]` / `[B...,K,N]` |
| `svd` stacked, ColMajor `[M,N,B...]` | `[M,M,B...]` / `[M,K,B...]` | `[K,B...]` | `[N,N,B...]` / `[K,N,B...]` |
| `svdvals` stacked, RowMajor | — | `[B...,K]` | — |
| `svdvals` stacked, ColMajor | — | `[K,B...]` | — |

Tall/wide/square are all valid; the same formulas apply. Tests: shared f64 `svd.rs:32-68`
(RowMajor stack `[3,4,5]`), shared f64 `svdvals.rs:44-62` (ColMajor `[4,5,3]`), CUDA/HIP
`test_linalg_entries.rs:385-451` (wide stack, both device orders), faer tests 2-D only.

### 4.4 Builder shapes

- `svd`: full → `u [M,M]`, `s [K]`, `vt [N,N]`; thin → `u [M,K]`, `s [K]`, `vt [K,N]`. Always
  2-D input, so no batch axes; types are `Tensor<T,B,Ix2>`, `Tensor<T::Real,B,Ix1>`,
  `Tensor<T,B,Ix2>` (`blas_impl/svd.rs:128-139`, `:139-151`; CUDA `func_impl/svd.rs:134-145`).
- `svdvals`: `s [K]` typed `Tensor<T::Real,B,Ix1>` (`blas_impl/svdvals.rs:86-107`; CUDA
  `func_impl/svdvals.rs:92-114`).
- No tuple/batch form via builder; slice manually or use bare forms for stacks.

### 4.5 Layouts and storage order

- Input layout: arbitrary strides/offsets are accepted and handled; the bare/tuple entries make
  one contiguous copy in the device order (`blas_impl/svd.rs:36`, `svdvals.rs:28`; CUDA
  `func_impl/svd.rs:42`, `svdvals.rs:34`). CPU driver layout tests cover f-contiguous, f-padded,
  c-contiguous, c-padded, non-contiguous for `(5,8),(8,5),(6,6),(1,7),(7,1)` (`svd_layout.rs`,
  f64 twin) and complex `(5,8),(8,5)` (`svd_layout.rs:223-267`). Faer passes strided views to
  faer (`into_faer()`); no rstsr-side layout matrix test for faer SVD (gap).
- Output layout: see §3.2 contiguity nuance. Shapes are invariant; callers should not rely on
  memory order of builder outputs.
- CUDA/HIP wide arm handles `m < n` by factoring `A^H` and relaying with conjugation
  (`xgesvd.rs:466-475,533-537`); all shapes work on both storage/device orders. There is an
  extreme-size row-major bridge limit (2,097,120 rows) — §7.7.
- Faer SVD stacked/ColMajor paths are implemented by batch loops over `batch_and_matrix_shape`
  (`faer_impl/svd.rs:39-68`), but **no tracked faer test exercises stacked or ColMajor SVD**
  (only 2-D RowMajor); source-derived gap.

### 4.6 Zero-size and empty batches

- **Zero-size slice** (`M=0` or `N=0`, so `K=0`): CPU/CUDA/HIP GESVD/GESDD short-circuit before
  calling LAPACK/cuSOLVER/hipSOLVER: `s` length 0; if `compute_uv=false` → `(s, None, None)`;
  thin → `U (M,0)`, `Vt (0,N)`; full → `U` identity `(M,M)`, `Vt` identity `(N,N)`
  (`rstsr-blas-traits/src/lapack_svd/gesvd.rs:71-81`; `gesdd.rs:68-77`; CUDA
  `lapack_svd/gesvd.rs:114-124`). The driver's `superb` slot is empty (`minmn - 1` guarded by
  `saturating_sub`; CPU uses `empty_f`, CUDA `zeros_f`); historical underflow bug covered by
  `crates-device/rstsr-openblas/tests/issues/issue_gesvd_empty.rs` and
  `crates-device/rstsr-openblas/tests/zero_size/lapack.rs:268-302`. Tracked tests:
  CPU driver `svd_layout.rs:130-206` (GESVD and GESDD, `(0,4),(4,0),(0,0)`); CUDA/HIP entries
  thin `(0,3),(3,0),(0,0)` and `svdvals` shapes (`test_linalg_entries.rs:1575-1590`). CUDA/HIP
  full zero-size is source-derived only (no tracked full-matrix zero-size GPU test).
- **Faer zero-size**: faer's low-level SVD (after transposing when `n > m` and swapping factors)
  zeros the factor and sets its diagonal to ones; the other factor was initialized to zero by
  `Svd::new_imp` (`faer-0.24.4/src/linalg/solvers.rs:1347-1349`;
  `faer-0.24.4/src/linalg/svd/mod.rs:579-591`). Result maps to the same public rule: full identity
  on both sides (empty side trivially), thin zero-width, `s` empty. Source-derived for RSTSR
  faer path; no tracked faer zero-size SVD test.
- **Empty batch** (some batch axis is 0): loops run 0 times; outputs still allocated with the
  batch shape and matrix dims; no driver call, no error. CUDA/HIP tracked tests assert
  `u`/`vt`/`s` and `svdvals` shapes for empty batch in both orders
  (`test_linalg_entries.rs:1490-1498`, part of the empty-batch matrix test). CPU shared tests do
  not include empty-batch SVD; faer doesn't either (source-derived symmetry).
- The builder path's own runtime checks (full_matrices mismatch, invalid driver, CUDA/HIP
  `gesdd` refusal) run before/inside `ref_impl_svd_simple_f`; a zero-size matrix does not bypass
  them (driver is matched before the builder's zero-size branch). In-progress doc_draft has a
  probe for this; source-derived.

## 5. Dtypes and scalar bounds

| Device | Bound on `T` | Concrete implemented `T` | `s` dtype | Notes |
| --- | --- | --- | --- | --- |
| CPU BLAS | `T: BlasFloat`, `DeviceBLAS: LapackDriverAPI<T>` | `f32`, `f64`, `Complex<f32>`, `Complex<f64>` | `T::Real` = `f32`/`f64` | `LapackDriverAPI` impls only these four (`crates-device/rstsr-openblas/src/driver_impl/mod.rs:16-19`; same pattern in all six); GESVD/GESDD driver impls only these four |
| CUDA | `T: CudaBlasFloat<Real: CudaDType>`, `DeviceCuda: CusolverGesvdDriverAPI<T>` | `f32`, `f64`, `Complex<f32>`, `Complex<f64>` | `T::Real` | `CudaBlasFloat` covers the four (`CUDA/dtype.rs:262-279`); GESVD scalar bound `CusolverScalar`; cuSOLVER entries S/D/C/Z |
| HIP | same bounds with `DeviceCuda` alias | same four | same | HIP solver entries are the typed legacy `?gesvd` per scalar (`xgesvd.rs:55-100`); `hipSOLVER` types |
| Faer | `T: ComplexField + Num` (`svd`), `T: ComplexField` (`svdvals`) | in practice `f32`, `f64`, `Complex<f32>`, `Complex<f64>`; no RSTSR-level test of other scalars | `T::Real` via `T::real_part_impl` | Faer bound is trait-generic; RSTSR's faer conversion covers the same numeric types used in tests; do not promise f16/bf16 |

- Common traits: `BlasFloat` itself is implemented for f16/bf16 too
  (`rstsr-blas-traits/src/blas_scalar.rs:43-61`), but the SVD driver layer (`LapackDriverAPI`,
  GESVD/GESDD driver impls, `CudaBlasFloat`/cuSOLVER scalar) is implemented only for
  f32/f64/c32/c64. Do not document f16/bf16 SVD.
- No integer/bool inputs, no mixed-precision `float32`/`float64` options, no `s` dtype option.
  For complex input, `s` is real with the same component precision (`c32→f32`, `c64→f64`).
- Output `u`/`vt` keep input dtype `T`; `s` is `T::Real` on every device and form.
- Bounds are compile-time; there is no runtime dtype rejection for SVD (outside faer's own
  errors). Integer tensors simply do not satisfy the bounds.
- `SVDArgs` bounds mirror the entries: CPU `T: BlasFloat` + `LapackDriverAPI<T>`; CUDA/HIP
  `CudaBlasFloat<Real: CudaDType>` + `CusolverGesvdDriverAPI<T>`; faer has no builder. `SVDArgs`
  itself is generic over `T`/`B` and exists for all features, but only those impls exist.

## 6. Device availability, feature gates, defaults, order

### 6.1 Feature gating

- `rstsr-linalg-traits` has one feature, `faer`, gating `faer_impl` (`rstsr-linalg-traits/Cargo.toml`
  `[features] faer = ["dep:faer", ...]`; `src/lib.rs:7-12`). The BLAS/CUDA SVD modules live in
  the device crates and are gated by those crates' `linalg` feature (CPU) or compiled with the
  device linalg module (CUDA/HIP).
- `rstsr` facade: the linalg surface (`svd`, `svdvals`, traits, result/arg types) requires the
  `linalg` feature, which enables `rstsr-{openblas,mkl,blis,aocl,kml,accelerate}?/linalg`
  (`rstsr/Cargo.toml:97-105`). A backend device feature (e.g. `openblas`, `mkl`, `blis`, `aocl`,
  `kml`, `accelerate`, `cuda`, `hip`) is needed for the corresponding impls; `faer` is a default
  feature (through `faer_as_default`). Default `rstsr` features do **not** include `linalg` or
  `openblas`; `DeviceCpu` = `DeviceFaer` with `faer_as_default`, else `DeviceCpuSerial`
  (`rstsr-core/src/lib.rs:45-49`).
- CUDA and HIP crates always compile their `linalg` module (no `linalg` feature gate for CUDA/HIP
  linalg; the device feature itself enables the backend).
- `DeviceCpuSerial` has no SVD/SVDvals impls anywhere; trying `svd` on it is a compile error
  (trait bound not satisfied). On a default `faer_as_default` build, `DeviceCpu` is
  `DeviceFaer`, so `rt::linalg::svd` on a default CPU device takes the faer path (no builder).

### 6.2 Device support summary

| Device family | SVD family implemented | Builder | Driver choice | Notes |
| --- | --- | --- | --- | --- |
| CPU BLAS (6 crates) | yes | yes | GESDD default / GESVD | feature `linalg` in the device crate; driver modules symlinked |
| CUDA / HIP | yes | yes | GESVD only | requires cuSOLVER/hipSOLVER at runtime; `"gesdd"` UnImplemented |
| Faer | yes | no | no | `faer` feature; `DeviceCpu` default when `faer_as_default` |
| CPU serial / naive | no | no | — | no impls |

### 6.3 Default order and runtime order

- Compile-time default order: `RowMajor` unless the `col_major` feature (`rstsr-common/src/flags.rs:60-67`;
  `row_major` on by default via `rstsr-core` default features). A device can change order at
  runtime with `set_default_order`; all SVD entries read `device.default_order()` each call
  (`blas_impl/svd.rs:26`; CUDA `func_impl/svd.rs:32`; faer `faer_impl/svd.rs:43`). Tests use this
  on CPU BLAS (`svdvals_nd_col_major`) and CUDA/HIP (`svd_family_entries_serve_both_device_orders`,
  `gesvd_reconstructs_every_shape_and_order`).
- Order controls (a) which axes are matrix vs batch, (b) output batch placement, (c) output
  allocation storage order on bare entries, and (d) GESVD/GESDD call order (row/col-major) and
  the builder's output storage order heuristic. It does not change dtypes, values, or write-back
  policy.
- The matrix axes of an individual input tensor are **not** selected by that tensor's memory
  layout; only the device default order is used. E.g. a column-major-stored 3-D tensor on a
  RowMajor device still treats its last two axes as the matrix. Keep this distinction clear if
  documenting "order".

## 7. Numerical conventions

### 7.1 Singular values

- `s` is real (`T::Real`), nonnegative, and in descending (nonincreasing) order on all devices
  and drivers:
  - CPU delegates to LAPACK; LAPACK docs state singular values are real and in descending order
    (`~/Git-Others/lapack/SRC/dgesvd.f:47-52`, `dgesdd.f:50-56`, `cgesvd.f:42-53`).
  - CUDA/HIP GESVD docs and tests assert descending/nonnegative (`CUDA/linalg/lapack_svd/gesvd.rs:27,
    84-86`; `test_linalg_builders.rs:404-409`).
  - Faer docs state nonnegative/nonincreasing (`faer-0.24.4/src/linalg/solvers.rs:371,379,456`;
    `src/linalg/svd/mod.rs:529`); RSTSR takes `T::real_part_impl` of the real diagonal
    (`faer_impl/svd.rs:29-33`).
- `svdvals` equals the `s` field of `svd` for the same input/backend/driver up to numerical
  reproducibility; tracked tests compare them on CUDA (`test_linalg_entries.rs:431-433`),
  builder values-only vs factors (`test_linalg_builders.rs:458-480`), and GESVD vs GESDD
  singular values on CPU (`svd_layout.rs:209-227`).
- No truncation, thresholding, or rank selection in SVD; all `K` values are returned, including
  near-zero/zero ones. Rank/tolerance belongs to `matrix_rank`/`pinv`.

### 7.2 Reconstruction and the complex `vt` question (critical)

Definitions used by LAPACK/cuSOLVER/faer and by the reference libraries: for `A` (M×N), `A = U
diag(s) V^H` with real nonnegative `s`, `U` unitary/orthonormal columns, `V` unitary/orthonormal
columns. The right factor is often returned as `V^H` (NumPy `vh`, SciPy `Vh`, LAPACK `VT`,
RSTSR `vt`; Array API calls it `Vh`). RSTSR's intended public contract is `A = U diag(s) vt`
with `vt = V^H` for real **and** complex, matching LAPACK and the Array API; the evidence:

- **CPU BLAS returns `V^H`**: Netlib `cgesvd.f:45-53` returns `VT = V^H`; RSTSR complex
  driver tests reconstruct `U diag(s) VT` **without** any conjugation for both CGESVD/CGESDD
  (`svd_layout.rs:223-267`, reconstruction around `:244-251`). Real tests reconstruct
  `A = U diag(s) VT` (`svd_layout.rs:57-110`).
- **CUDA/HIP return `V^H`**: cuSOLVER returns `V^H`; the builder complex test asserts
  `A = U S Vt`, `U^H U = I`, `Vt Vt^H = I` directly on `vt` (`test_linalg_builders.rs:429-455`);
  the public-entry policy test reconstructs `U diag(s) Vt` for c64 via `svd_f` under default and
  pedantic modes (`test_linalg_policy.rs:475-489`, callers `:503-516`). Wide-arm docs note the
  relay conjugates (`xgesvd.rs:466-475`).
- **Faer returns `V^T` for complex (candidate bug)**: faer defines `A = U S V^H`, and its `V()`
  accessor returns the unconjugated factor (`faer-0.24.4/src/linalg/svd/mod.rs:1-13`;
  `solvers.rs:1387-1395`); faer's own tests reconstruct with `v.adjoint()`
  (`svd/mod.rs:805,830`), and faer's `Svd::pseudoinverse` is built from the same `U` and `V`
  (`solvers.rs:1401-1422`). RSTSR's `faer_svd_ix2` does `let (u, s, v) = (svd_result.U(), svd_result.S(),
  svd_result.V()); ... let v = v.into_rstsr(); ... vt: v.into_reverse_axes()...`
  (`faer_impl/svd.rs:24-35`). `into_reverse_axes` reverses axes with no conjugation
  (`rstsr-core/src/tensor/manipulation/transpose.rs:335-344`), and `IntoRSTSR` for faer `MatRef`
  only maps shape/strides (`rstsr-core/src/device_faer/conversion.rs:53-75`). Therefore for
  complex faer, RSTSR `vt = V^T` and `U diag(s) vt` does **not** reconstruct `A`; instead
  `A = U diag(s) conj(vt)` (equivalently `A = U diag(s) vt^H` only if you conjugate).
- **Existing tests do not catch the Faer complex `vt` issue**: faer c64 tests pin only
  `fingerprint(&s)`, `fingerprint(&vt.abs())` (and sometimes `u.abs()`) — all invariant under
  conjugation — and the full-mode `u` fingerprint is commented out with a note that full-mode
  `u` differs from BLAS (`test_faer_func/func_c64.rs:216-242`). There is no faer complex
  reconstruction, orthogonality, `U^H U = I`, or `Vt Vt^H = I` test. Real faer reconstruction
  follows from `V^T = V^H`.
- **Doc recommendation**: For CPU BLAS/CUDA/HIP document `vt` as the right singular vectors in
  conjugate-transpose form, `A = U diag(s) vt` (`vt = V^H`); for Faer complex, explicitly caveat
  that the current implementation returns `V^T` so `A = U diag(s) conj(vt)` (call it an
  unresolved cross-device discrepancy / open issue). Do **not** write an unqualified universal
  "`vt` is the transposed right singular vectors" as that is false/ambiguous for complex on
  BLAS/CUDA/HIP and hides the Faer deviation. Do not add a complex reconstruction doctest that
  runs on the default faer path unless it accounts for the mismatch. If a single invariant
  sentence is needed, restrict it to "for real inputs" or use per-device wording. Escalate the
  faer complex behavior to maintainers as a separate code issue; docs should not silently
  redefine the contract to `V^T` just to match the bug.

### 7.3 Orthogonality / unitarity

- Full mode: `U` is M×M unitary (orthogonal for real), `Vt` is N×N unitary; thin mode: `U`
  M×K has orthonormal columns, `Vt` K×N has orthonormal rows (rows of `Vt` = columns of `V`).
- Tracked evidence: real CPU `U^T U = I`, `VT VT^T = I` and reconstruction (`svd_layout.rs:57-110`);
  CUDA real `U^T U = I`, `Vt Vt^T = I` (`test_linalg_builders.rs:413-419`); CUDA complex
  `U^H U = I`, `Vt Vt^H = I` (`:450-454`); shared f64 `test_svd_nd` checks `U^T U = I` and
  reconstruction for thin stack (`func_f64/svd.rs:32-68`).
- Faer complex orthogonality holds for both `Vt` and `conj(Vt)` (conjugation preserves
  orthonormality); it cannot distinguish the bug. Faer has no tracked orthogonality test for SVD.

### 7.4 Impact of the Faer complex `vt` issue (requested)

- `svdvals`: faer uses `faer_a.singular_values()` (`faer_impl/svdvals.rs:14-18`), no factors, no
  RSTSR `vt`; **unaffected**. All devices return the same `s` values (to backend numerics).
- `matrix_rank` (faer): uses `faer_impl_svdvals_f` (`faer_impl/matrix_rank.rs:9,23,69`);
  **unaffected**. CPU uses `blas_impl_svdvals_f` (`blas_impl/matrix_rank.rs:10,20,71`); CUDA/HIP
  use GESVD values only (`CUDA/linalg/func_impl/matrix_rank.rs:3,28,76`); no RSTSR `vt`.
- `pinv` (faer): implements its own `faer_a.thin_svd()` and computes `V[:, :rank] *
  diag(1/s) * U^H` using `u.mapv(conj).t()` (`faer_impl/pinv.rs:27-50`); **unaffected** and
  correct for complex. CPU `pinv` uses GESDD directly and `.conj()` after the V^T/U^T product
  (`ref_impl_blas.rs:1847-1861`); CUDA/HIP `pinv` uses GESVD VT + `.conj()`
  (`CUDA/ref_impl_blas.rs:871-882`); also unaffected.
- `fractional_matrix_power` (CPU) uses only `s` via `SVDArgs_` full_matrices None
  (`ref_impl_blas.rs:1165`); unaffected. Other factor-independent consumers are unaffected.
- Only callers reading `SVDResult.vt` from **faer complex `svd`**, or composing with RSTSR's
  `vt` directly, are affected. `SVDResult` conversions are unaffected (they just move fields).

### 7.5 Non-uniqueness of factors

- U and V columns are determined only up to sign (real) or phase (complex) per singular-vector
  pair; repeated singular values allow arbitrary unitary rotations in the corresponding
  subspace; zero singular values make the associated vectors arbitrary; in full mode, the
  extra columns beyond `K` are an arbitrary backend-specific orthonormal completion.
- Array API explicitly warns U and V are "neither unique nor continuous with respect to x" and
  that different hardware/software may compute different singular vectors
  (`~/Git-Others/array-api/src/array_api_stubs/_2025_12/linalg.py:769-777`). RSTSR's tests
  respect this: shared fingerprints use `u.abs()`/`vt.abs()` (`func_f64/svd.rs:12-27`,
  `func_c64/svd.rs:10-27`), and the faer c64 test notes full-mode `u` differs from BLAS
  (`func_c64.rs:222`). Do not document elementwise factor parity across backends, drivers, or
  full-vs-thin modes; document invariants (`s`, reconstruction, orthonormality) instead.
- `s` itself can differ in the last bits between drivers/devices; tests use tolerances
  (`1e-8` fingerprints, `1e-10`/`1e-11` reconstruction). Docs should use tolerances in examples.

### 7.6 Rank deficiency, scaling, non-finite inputs

- Rank-deficient matrices: no truncation or error; all `K` singular values including zeros;
  factors still unitary/orthonormal up to the arbitrary subspace choice. No rank returned by SVD.
- Scaling: RSTSR applies no normalization/balancing to `A` or `s`; values pass through to
  LAPACK/cuSOLVER/hipSOLVER/faer. Library-internal scaling (if any) is not exposed or adjusted.
  Docs should not promise a specific extreme-magnitude/overflow behavior; normal numerical
  caveats apply.
- Non-finite inputs: RSTSR has **no** explicit finite-input validation in the SVD paths (no
  `nonfinite` guard in entries or builders). Behavior is backend-defined: LAPACK may report
  `info > 0` or `info = -4` (GESDD: NaN entry) which CPU maps to `InvalidValue`; cuSOLVER may
  report a nonzero info or produce NaNs; faer may return an error (`FaerError`) or non-finite
  results depending on its checks. There are no tracked non-finite SVD tests. Do not promise a
  specific error message/variant for NaN/Inf inputs; state that finite input is assumed.
  Caveat: CPU GESDD `info = -4` (NaN) maps through the generic negative-info branch to
  `"Lapack GESDD: illegal argument in argument 4 (internal bug, please report)"`
  (`util_error.rs:24-36`), which is misleading for NaN inputs; avoid documenting exact text for
  that case.

### 7.7 Extreme sizes (CUDA/HIP row-major bridge)

- CUDA/HIP row-major GESVD packing uses `relayout2d`, whose row count is capped at
  `65535 * 32 = 2_097_120`; taller row-major operands are refused with `InvalidLayout` rather
  than truncated (`crates-device/rstsr-cuda/src/kernels/transpose.rs:55-92`;
  `crates-device/rstsr-cuda/src/linalg/layout.rs:76-92`; documented for the GESVD/lstsq path at
  `CUDA/linalg/doc.md:593-596`). Column-major operands and narrow/wide transposed arms use other
  paths; this is an extreme-size constraint, untested for the SVD public entries. Not needed for
  ordinary docs; mention only if documenting limits.

## 8. Errors, panics, failure policy

### 8.1 Infallible vs fallible entrypoints

- `rt::linalg::svd` / `svdvals` are the **panic** anchors: generated `func` calls
  `func_f(...).rstsr_unwrap()` (`traits_def.rs:77-86`). `rstsr_unwrap` prints a backtrace to
  stderr when the backtrace feature is on and panics with `"RSTSR Error: {:?}"` of the inner
  error (`rstsr-common/src/error.rs:105-128`).
- `svd_f` / `svdvals_f` are fallible and return `Result<Out>`; trait methods are `svd_f`/
  `svdvals_f` on `SVDAPI`/`SVDvalsAPI`. Docs for anchors should note they panic on error and
  point to `_f`; examples/tests in the documentation campaign should use `_f` unless a panic
  example is intended.
- Builder `.build()` returns `Result<SVDArgs_, Error>`; it never panics. Passing an un-built
  builder to `svd`/`svdvals` can therefore panic on the anchor (via the builder error), while
  `_f` returns Err.
- `SVDResult` conversions are infallible and do not panic.

### 8.2 Error kinds (RSTSRError variants)

Relevant variants (`rstsr-common/src/error.rs:13-48`): `InvalidValue`, `InvalidLayout`,
`UnImplemented`, `BuilderError(UninitializedFieldError)`, `MemoryError`, `FaerError`,
`DeviceError` (and `DeviceMismatch`, not used by SVD's single-input path). Macro
`rstsr_assert!` messages start `"file:line: Error::<Variant> : <text> : <condition>"`; `rstsr_raise!`
and `rstsr_error!` messages start `"file:line: Error::<Variant> : <text>"` (`error.rs:182-210,
303-340`); `rstsr_invalid!` gives `"file:line: Error::InvalidValue : \"word\" = \"value\""`
(`:259-278`). `RSTSRError` is `#[non_exhaustive]`.

### 8.3 Condition → error table (public SVD paths)

| Condition | Variant | Message (stable substring) | Evidence |
| --- | --- | --- | --- |
| bare/tuple input `ndim < 2` | `InvalidLayout` | `linalg: expected at least 2 dimensions, got {ndim}` | `stack.rs:21`; faer `faer_impl/batch.rs:40` |
| builder missing `a` (at `.build()`) | `BuilderError` | `Field not initialized: a` (Display) / `UninitializedFieldError("a")` debug | `traits_def.rs:1175-1183`; `error.rs:40,148-150`; derive_builder 0.20.2 |
| `svd` builder `full_matrices=None` | `InvalidValue` | `` `svd` must compute UV. Refer to `svdvals` if UV is not required. `` | CPU `blas_impl/svd.rs:142-146`; CUDA `func_impl/svd.rs:148-152` |
| `svdvals` builder `full_matrices=Some(_)` | `InvalidValue` | `` `svdvals` must not compute UV. Refer to `svd` if UV is required. `` | CPU `blas_impl/svdvals.rs:100-104`; CUDA `func_impl/svdvals.rs:106-110` |
| unknown driver string (CPU) | `InvalidValue` | `"driver" = "<value>"` | `ref_impl_blas.rs:2044` |
| unknown driver string (CUDA/HIP) | `InvalidValue` | `"driver" = "<value>"` | CUDA `ref_impl_blas.rs:844`; HIP twin |
| `"gesdd"` on CUDA/HIP | `UnImplemented` | `cuSOLVER\|hipSOLVER has no divide-and-conquer `gesdd`; ask for `gesvd`` | CUDA `ref_impl_blas.rs:839-843`; HIP twin |
| LAPACK `info > 0` (nonconvergence etc.) | `InvalidValue` | `Lapack GESVD (info = {info})` / `Lapack GESDD (info = {info})` | CPU `lapack_svd/gesvd.rs:122`, `gesdd.rs:115`; `util_error.rs:31-34` |
| LAPACK `info < 0` (illegal arg, internal estimate; includes GESDD `-4` NaN) | `InvalidValue` | `Lapack GESVD/GESDD: illegal argument in argument {n} (internal bug, please report)` | `util_error.rs:24-30` |
| LAPACK workspace sentinel `-1010`/`-1011` | `MemoryError` | `Lapack GESVD/GESDD: workspace allocation failed` | `util_error.rs:19-22` |
| cuSOLVER/hipSOLVER library unavailable | `UnImplemented` | `cusolver: cuSOLVER is not available on this device` / `hipsolver: hipSOLVER is not available on this device` | `CUDA/backend.rs:80`; `HIP/backend.rs:25`; `xgesvd.rs:433`; `gate.rs:69` |
| no compute rule serves output type | `UnImplemented` | `cuda gesvd: no compute rule serves the output type ... attempted: ...; append ComputePolicy::Effective ...` | `cusolver_wrap/gate.rs:61-125`, applied at `xgesvd.rs:603` |
| CUDA/HIP `linalg_check_info=true`, nonzero info | `InvalidValue` | `cuda\|hip linalg: Lapack GESVD failed at slice {i} (info = {v})` | `linalg/info.rs:78-99` |
| CUDA/HIP default (flag off), nonzero info | none returned | failed outputs NaN-filled; first failure recorded in stream poison slot; no error from call | `linalg/info.rs:71-106`; `linalg/poison.rs:89-130`; flags `flags.rs:59,77` |
| faer SVD error | `FaerError` | `Faer SvD error: {e:?}` / `Faer SVD singular values error: {e:?}` | `faer_impl/svd.rs:21-22`; `faer_impl/svdvals.rs:16` |
| CUDA/HIP row-major operand > 2,097,120 rows (extreme) | `InvalidLayout` | via `relayout2d` / `testify_ld` | `kernels/transpose.rs:64-92`; `linalg/layout.rs:76-92` |

- The CPU `InvalidLayout`/`InvalidValue` from `blas_impl/*.rs` are compiled via device symlinks,
  so their `file:line` prefix names the device crate's `linalg_auto_impl` path; the text after
  `Error::<Variant> :` is stable.
- For `info < 0`, the stated `(internal bug, please report)` reflects the LAPACK argument
  convention (builders validate arguments before the call); GESDD's `-4` NaN case is a LAPACK
  data check, so that wording is misleading there (see §7.6).

### 8.4 CUDA/HIP info/poison policy (default vs opt-in)

- Default flags: `linalg_check_info: false` (`crates-device/rstsr-cuda/src/flags.rs:59,77`; HIP
  twin). The SVD driver still allocates an `InfoSlot` (`"Lapack GESVD"`,
  `InfoRule::AnyNonzero`; CUDA `lapack_svd/gesvd.rs:150`) and calls `info.report(&device,
  output)` for `s`, `u`, `vt` when present (`:173-179`). With the flag off, `report` launches
  the poison kernel to NaN-fill the failed output and records the first failure per stream
  (`linalg/info.rs:71-106`); the SVD entry returns `Ok` with NaN outputs. It does not wait on
  the device. The failure record is queryable via `linalg::poisoned_f(&device)` (returns
  `Result<Option<LinalgPoison>>` and clears the record) or the infallible `poisoned(device)`
  (`linalg/poison.rs:89-130`); `LinalgPoison { routine: "Lapack GESVD", slice, info }`.
  Entry stack loops wrap each slice in `with_slice_index(i, ...)` so `slice` is the batch index
  (`CUDA/func_impl/svd.rs:51-54`, `svdvals.rs:40-43`); the 2-D builder form is slice 0.
- With `linalg_check_info = true`, one D2H copy + wait happens per reported output; a failing
  value raises `InvalidValue` with backend lower name `cuda`/`hip`, routine `Lapack GESVD`,
  slice index, and info (`linalg/info.rs:83-99`).
- CPU never has this deferred behavior: `GESVD`/`GESDD` call `map_lapack_info` and return Err
  immediately (`lapack_svd/gesvd.rs:122`, `gesdd.rs:115`).
- `gesdd` refusal and invalid driver strings are raised by `ref_impl_blas.rs` before any
  driver call, independent of flags.
- Tracked CUDA/GESVD tests do not cover an actual info-failure path for SVD; the info/poison
  machinery is tested at the builder/kernel layer and via `lstsq` policy tests
  (`test_linalg_policy.rs:917-1161` exercises GESVD rule-gate refusals and deterministic
  partial failure inside `lstsq`, not the public SVD entries). No SVD-specific poison or
  `linalg_check_info` test found.
- The `poisoned_f` record is per ordinal/stream and shared by host threads; the first query
  observes it and clears it (`linalg/poison.rs:99-130`). These details are device-substrate
  behavior, not SVD-specific; docs should link the general CUDA/HIP failure-policy section
  rather than repeat it in each SVD page.

### 8.5 Error ordering (what users see when multiple things are wrong)

- Builder path: `.build()` missing `a` → builder error; then in the entry, `full_matrices`
  assertions (svd/svdvals) → `InvalidValue`; then `ref_impl_svd_simple_f` driver match
  (invalid driver / CUDA `gesdd`) → error; then driver builder validation/zero-size/driver call.
  So `svd(SVDArgs::default().a(view).full_matrices(None).driver("nope").build()?)` reports the
  `full_matrices` refusal first; a zero-size matrix with `.driver("nope")` reports invalid
  driver (zero-size shortcut is inside GESVD/GESDD after driver dispatch).
- Bare/tuple path: rank (`ndim >= 2`) check in `StackLayout::new` before any driver work; then
  copy; then per-slice driver dispatch. A 1-D input errors with `InvalidLayout` regardless of
  values.
- Faer: rank check in `batch_and_matrix_shape`; then faer call; no builder/driver errors.

## 9. `SVDResult` and conversions

- Definition (snapshot, with writer's current WIP docs already present):
  `#[allow(rustdoc::redundant_explicit_links)] pub struct SVDResult<U, S, Vt> { pub u: U, pub s: S,
  pub vt: Vt }` at `traits_def.rs:1124-1132`. **No derives** of its own (no `Debug`, `Clone`,
  `Copy`, `PartialEq`); fields public; no methods; no bounds/invariants on the type parameters.
- Converters: `impl<U,S,Vt> From<(U,S,Vt)> for SVDResult<U,S,Vt>` (`:1134-1138`) and
  `impl<U,S,Vt> From<SVDResult<U,S,Vt>> for (U,S,Vt)` (`:1140-1144`); both infallible, no panic.
  Both directions are used by callers/tests: `let (u, s, vt) = rt::linalg::svd(...).into();`.
- Concrete types returned by the entries:
  - Bare/tuple `svd` on `(R,T,Dev,D)`: `SVDResult<Tensor<T,Dev,D>, Tensor<T::Real,Dev,D::SmallerOne>,
    Tensor<T,Dev,D>>` (CPU `blas_impl/svd.rs:69-70,88-89`; CUDA `func_impl/svd.rs:75-76,94-95`;
    faer `faer_impl/svd.rs:84-85,106-107`).
  - Builder `svd` (CPU/CUDA/HIP): `SVDResult<Tensor<T,Dev,Ix2>, Tensor<T::Real,Dev,Ix1>,
    Tensor<T,Dev,Ix2>>` (`blas_impl/svd.rs:128,139`; CUDA `func_impl/svd.rs:134,145`).
  - `svdvals` returns `Tensor<T::Real,Dev,D::SmallerOne>` (bare/tuple) or
    `Tensor<T::Real,Dev,Ix1>` (builder), **not** `SVDResult` (`blas_impl/svdvals.rs:54,70,86,97`;
    CUDA `func_impl/svdvals.rs:60,76,92,103`; faer `faer_impl/svdvals.rs:51`).
- Field semantics are producer-defined, not type-enforced:
  - `u`: left singular vectors, same dtype as `a`; shape per §4.
  - `s`: singular values, real dtype `T::Real`, descending; shape `(...,K)`/`(K,...)`/`[K]`.
  - `vt`: right singular vectors in transposed/normalized form; intended `V^H` (so `A = U
    diag(s) vt`) on CPU BLAS/CUDA/HIP; **actual `V^T` on Faer complex** (§7.2). The struct
    itself does not encode this.
- The producer guarantees independence/freshness (§3.2), but a manually constructed
  `SVDResult` may alias fields or contain arbitrary types; do not describe the type as enforcing
  freshness.
- Existing docs for `SVDResult` were absent at HEAD; the writer's WIP has added a struct doc +
  field docs at `traits_def.rs:1097-1132`. WIP wording issues to fix: "transposed right singular
  vectors" (needs `V^H` vs faer `V^T` nuance; see §12.1); the struct doc's `vt` description and
  the `vt` field doc currently say "transposed" without conjugate qualification. Otherwise the
  shapes/ColMajor/ownership/tuple-conversion statements in that WIP doc match the source.
- The cheatsheet already lists `SVDResult` with public fields and tuple conversion in its result
  structs row (`book/docs/numpy-cheatsheet.mdx` result-structs table; search `SVDResult`);
  re-verify exact line numbers if editing.

## 10. Reference semantics and caller-visible differences

### 10.1 Reference snapshots

| Reference | Checkout / HEAD | Version | Key SVD entry points |
| --- | --- | --- | --- |
| NumPy | `~/Git-Others/numpy`, `48fecee5453aa1d31e6b79dcb3969dc1a6d1a891` | 2.5.2 | `numpy/linalg/_linalg.py:1667` (`svd`), `:1860` (`svdvals`) |
| SciPy | `~/Git-Others/scipy`, `dcd143708cd1229024e659dad3e2f6449e9f20d9` | 2.1.0.dev0 | `scipy/linalg/_decomp_svd.py:43` (`svd`), `:224` (`svdvals`) |
| Array API | `~/Git-Others/array-api`, `ff497ed83220372eb689a4fb0878c831470f93bc` | 2025.12 (2024.12 also checked) | `src/array_api_stubs/_2025_12/linalg.py:748` (`svd`), `:803` (`svdvals`); 2024.12 `:644`, `:699` |
| netlib LAPACK | `~/Git-Others/lapack`, `6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca` (`v3.12.1`) | 3.12.1 | `SRC/{d,c}gesvd.f`, `SRC/{d,c}gesdd.f` |
| faer | cargo registry `faer-0.24.4` | 0.24.4 | `src/linalg/svd/mod.rs`, `src/linalg/solvers.rs` |

### 10.2 NumPy 2.5.2

- Signature: `svd(a, full_matrices=True, compute_uv=True, hermitian=False)`
  (`~/Git-Others/numpy/numpy/linalg/_linalg.py:1667`). For 2-D, `u @ diag(s) @ vh = a`
  (`:1670-1676`); `a` is `(...,M,N)` real or complex, `M,N >= 0` (`:1680-1681`); `full_matrices`
  shapes `(...,M,M)`/`(...,N,N)` vs `(...,M,K)`/`(...,K,N)` (`:1682-1686`); `compute_uv`
  (`:1687-1689`); `hermitian` fast path (`:1690-1692`). Returns namedtuple `(U,S,Vh)` with fields
  `U`,`S`,`Vh`; `vh` is unitary with rows = right singular vectors (`:1698-1711`); `S` sorted
  descending (`:1703-1705`); raises `LinAlgError` on nonconvergence (`:1712-1715`); Notes:
  namedtuple, LAPACK `_gesdd`, `A = U S V^H`, stacked mode over first `ndim-2` axes and
  broadcasting (`:1722-1742`); `compute_uv=False` returns `s`.
- `svdvals(x, /)` at `:1860`: "same as `np.svd(x, compute_uv=False, hermitian=False)`" (`:1868-1869`);
  input `(...,M,N)`, floating dtype (`:1873-1876`); returns `(...,K)` (`:1878-1882`).
- RSTSR comparison: default full and shapes match; `s` real descending; stacked semantics match
  under a RowMajor device (trailing axes); complex `vt` matches `Vh` on CPU/CUDA/HIP (not faer);
  differences: RSTSR has no `compute_uv`/`hermitian` (use `svdvals`/builder `full_matrices=None`),
  no `LinAlgError` (Result/panic), driver is builder-only, stack-axis convention changes under
  ColMajor, and the Faer complex `vt` deviation.

### 10.3 SciPy 2.1.0.dev0

- `svd(a, full_matrices=True, compute_uv=True, overwrite_a=False, check_finite=True,
  lapack_driver='gesdd')` (`~/Git-Others/scipy/scipy/linalg/_decomp_svd.py:43-44`); docs for
  `full_matrices`/`compute_uv`/`overwrite_a`/`check_finite`/`lapack_driver` (`:57-76`); returns
  `(U, s, Vh)` (or `s` only) with `U` unitary columns, `s` non-increasing, `Vh` unitary rows
  (`:78-89`); raises `LinAlgError` on nonconvergence (`:91-94`); batch dims prepended to core
  shape (`:101-105`); `lapack_driver` must be a string in `('gesdd','gesvd')`, else `ValueError`
  (`:150-153`), default `'gesdd'` (`:71-75`); requires `ndim >= 2` (`:161-162`); empty-matrix
  special case returns identity factors full / zero-width thin / `s` empty, batch =
  `shape[:-2]` (`:173-201`); calls `_batched_linalg._svd` (`:203-206`); warnings/errors for LAPACK
  info via `_format_emit_errors_warnings` (`:208-211`).
- `svdvals(a, overwrite_a=False, check_finite=True)` at `:224`; calls
  `svd(a, compute_uv=0, ...)` (`:309`); **no `lapack_driver` parameter**, and
  `return_lapack_driver` is not present anywhere in this checkout (grepped; git history empty).
- RSTSR comparison: CPU default `"gesdd"` and `"gesvd"` option match SciPy's `lapack_driver`;
  RSTSR builder allows `driver` for `svdvals` too (SciPy `svdvals` does not); CUDA/HIP default
  `"gesvd"` and refuse `"gesdd"`; RSTSR no `overwrite_a`/`check_finite`; RSTSR never overwrites
  through SVDAPI (SciPy default `overwrite_a=False`, opt-in overwrite); RSTSR returns
  `SVDResult`; batch convention differs under ColMajor; Faer complex `vt` deviation; errors via
  Result/panic or deferred poison instead of `LinAlgError`/warnings.

### 10.4 Array API 2025.12

- `linalg.svd(x, /, *, full_matrices=True) -> Tuple[array, array, array]`
  (`~/Git-Others/array-api/src/array_api_stubs/_2025_12/linalg.py:748`); namedtuple `(U, S, Vh)`
  (`:755-765`); no `compute_uv`/`hermitian`; `x` shape `(...,M,N)`, matrix axes are the **last
  two** (`:769-774`); U/V non-unique/non-continuous warning (`:775-777`); returns U
  `(...,M,M)`/`(...,M,K)`, S `(...,K)` real same precision sorted descending, Vh
  `(...,N,N)`/`(...,K,N)` with `A = U Σ V^H` (`:779-800`). `linalg.svdvals(x)` at `:803`: returns
  `(...,K)` real same precision, sorted descending (`:811-817`); no `full_matrices`.
- RSTSR comparison: shapes of U/S/Vt match Array API under RowMajor; RSTSR supports complex;
  RSTSR's ColMajor axis rule diverges from Array API's fixed last-two-axes rule; RSTSR does not
  implement the full Array API surface (no namedtuple, no `compute_uv`, `svdvals` etc. as
  standalone names in the Array API namespace) but models the same factorization; complex `vt`
  matches `Vh` on CPU/CUDA/HIP, not faer. See also older Array API 2024.12 signatures at
  `_2024_12/linalg.py:644,699`.

### 10.5 netlib LAPACK 3.12.1

- `dgesvd`: `A = U * SIGMA * V^T`; `VT = V^T`; singular values real, nonnegative, descending;
  `info` semantics (`~/Git-Others/lapack/SRC/dgesvd.f:42-52,189-196`); overwrites `A`.
- `dgesdd`: divide-and-conquer, `VT = V^T`; `info < 0` illegal arg, `-4` NaN entry, `>0`
  convergence failure (`dgesdd.f:45-56,187-192`).
- `cgesvd`: `A = U * SIGMA * V^H`; returns `VT = V^H`, not `V`; singular values descending;
  `info` (`cgesvd.f:42-53,189-199`); `cgesdd.f:45` similarly returns `V^H` and has the same
  info semantics (`:195-200`).
- RSTSR CPU passes jobz `A`/`S`/`N` for full/thin/values-only (GESVD/GESDD docs; `ref_impl_blas.rs:2024-2042`);
  maps all nonzero info to errors (`map_lapack_info`); zero-size handled by RSTSR's own shortcut
  (identity/empty shapes), not by relying on LAPACK. RSTSR adds stack looping, output
  allocation, shape inference, builder-level refusals, and the CUDA/HIP deferred policy.
- `superb` is part of LAPACK's GESVD/GESDD output but is not exposed by `SVDResult`; internally
  it is sized `K.saturating_sub(1)` (zero-size safe).

### 10.6 RSTSR model summary (caller-visible)

What RSTSR models well: `A = U diag(s) V^H`, descending real `s`, full default, stacked
operations under RowMajor, tight shapes, CPU GESDD default and GESVD option, orthonormality,
non-uniqueness caveat, empty-matrix shape rules, driver selection via builder (SciPy-like),
complex support.

Caller-visible differences to state or avoid overclaiming:

1. **Return type**: `SVDResult { u, s, vt }` named struct (not namedtuple `(U,S,Vh)`), with
   two-way tuple conversion; no `Debug`/`Clone`/`PartialEq` derives.
2. **No `compute_uv`/`hermitian` flags**: `svd` vs `svdvals`, or builder `full_matrices = None`;
   no Hermitian fast path anywhere.
3. **Driver availability**: CPU default `"gesdd"`; CUDA/HIP default and only `"gesvd"`; faer has
   no driver choice; `svdvals` builder can select a driver on CPU/CUDA/HIP.
4. **Batch axes**: trailing under RowMajor (matches NumPy/SciPy/Array API), **leading under
   ColMajor** (divergence); output batch placement follows the same rule. NumPy/SciPy/Array API
   always use the last two axes.
5. **Complex `vt`**: `V^H` on CPU/CUDA/HIP (matches references/LAPACK); **`V^T` on Faer complex**
   (deviation/candidate bug).
6. **No input overwrite controls**: SVDAPI never writes input; SciPy has `overwrite_a` (default
   false); low-level GESVD/GESDD builders can factor mutable input in place. No `check_finite`;
   non-finite behavior is backend-defined.
7. **Error model**: `Result`/panic (`RSTSR Error: ...`) vs Python exceptions; CPU maps LAPACK
   info to `InvalidValue`/`MemoryError`; CUDA/HIP default deferred NaN-fill + poison record with
   opt-in `linalg_check_info`; faer `FaerError`; CUDA/HIP `"gesdd"`/solver/rule failures are
   `UnImplemented`.
8. **Empty/batch**: empty matrices follow the same identity/zero-width rule as SciPy; empty
   batches are handled without driver calls; RSTSR short-circuits zero-size on CPU/CUDA/HIP.
9. **Dtypes**: f32/f64/c32/c64 only; `s` real same precision; no f16/bf16/int; no mixed
   precision.
10. **Builder is 2-D only**; stacked builder does not exist.
11. **No broadcasting union**: one input; output batch = input batch.
12. **Driver names are literal, case-sensitive strings**; `None` resolves per device.
13. **`svdvals`** has no tuple/`full_matrices`/`compute_uv`; bare forms return `s` with same
    stacked rules; `svdvals` on faer uses `singular_values()`.
14. **`vt` naming**: references use `vh`/`Vh`; RSTSR field is `vt`; docs should explain that it
    is the `V^H` factor for CPU/CUDA/HIP (except faer complex caveat), not plain `V`.
15. **No `return_lapack_driver`** (SciPy `svd` does not offer it in this checkout; do not claim
    parity with a nonexistent SciPy API). (Verified absent by grep across `scipy/linalg` and git
    history.)

## 11. Existing tests (tracked; names + assertions)

### 11.1 Shared conformance bodies (`rstsr-blas-traits/src/blas_tests_impl/linalg_func/`)

Symlinked into all six CPU BLAS device crates and CUDA (and HIP via its CUDA symlinks); e.g.
`crates-device/rstsr-openblas/tests/linalg_func/func_f64/svd.rs` and
`crates-device/rstsr-cuda/tests/linalg_func/func_f64/svd.rs` point to the shared bodies.

- `func_f64/svd.rs`:
  - `test_svd` (`:5-29`): 1024×512 f64; default full, `(view,false)` thin, wide 512×1024 thin;
    asserts `fingerprint` of `s`, `u.abs()`, `vt.abs()`.
  - `test_svd_nd` (`:32-68`): RowMajor stack `[3,4,5]`; thin shapes `u [3,4,4]`, `s [3,4]`,
    `vt [3,4,5]`; per-slot equality with 2-D `u`, reconstruction `A = U diag(S) Vt`,
    `U^T U = I`; full shapes `u [3,4,4]`, `vt [3,5,5]` and per-slot full `u` equality.
- `func_f64/svdvals.rs`:
  - `test_svdvals` (`:5-21`): tall/wide fingerprints.
  - `test_svdvals_nd` (`:24-41`): RowMajor `[3,4,5]` → `s [3,4]`, per-slot match.
  - `test_svdvals_nd_col_major` (`:44-62`): ColMajor shape `[4,5,3]` → `s [4,3]`, per-slot match.
- `func_c64/svd.rs` (`:4-27`): complex f64 equivalents: default full, thin, wide thin;
  fingerprints of `s`, `u.abs()`, `vt.abs()` only — **no reconstruction or orthogonality**.
- `func_c64/svdvals.rs`: complex `s` fingerprints (tall/wide).

### 11.2 CPU driver-tier (`rstsr-blas-traits/src/blas_tests_impl/driver_impl/f64/`)

- `gesvd.rs:4-...` (`test_dgesvd`): direct DGESVD builder defaults, full/thin, values-only
  fingerprints. `gesdd.rs:4-...` (`test_dgesdd`): the DGESDD twin.
- `svd_layout.rs`:
  - `assert_svd_correct_f64` (`:57-119`): layout matrix (f-contig, f-padded, c-contig, c-padded,
    non-contig) for `(5,8),(8,5),(6,6),(1,7),(7,1)`, checks reconstruction, descending/nonnegative
    `s`, `U^T U=I`, `VT VT^T=I`.
  - zero-size `test_dgesvd_zero_size` (`:131-175`), `test_dgesdd_zero_size` (`:177-208`): full
    identity, thin zero-width, values-only; `(0,4),(4,0),(0,0)`.
  - `test_dgesvd_economy_matches` (`:210-227`): GESVD vs GESDD singular values agree.
  - Complex twins `test_cgesvd_layouts`/`test_zgesvd_layouts` (`:223-267`) and
    `test_cgesdd_layouts`/`test_zgesdd_layouts` (`:270-...`): CGESVD/ZGESVD/CGESDD/ZGESDD,
    `(5,8),(8,5)`, full/thin; reconstruction `U diag(s) VT == A` **without conjugation** →
    `VT = V^H`; layouts.
- CPU device-crate issue/zero-size tests:
  - `crates-device/rstsr-openblas/tests/issues/issue_gesvd_empty.rs`: empty 0×3 GESVD no-UV, GESVD
    with UV, GESDD with UV; shapes.
  - `crates-device/rstsr-openblas/tests/zero_size/lapack.rs:268-302`: degenerate strides; full
    identity shapes for GESVD/GESDD.

### 11.3 CUDA/HIP entry-tier (`crates-device/rstsr-cuda/tests/entry_develop/`; HIP symlinks to CUDA)

- `test_linalg_builders.rs` (low-level GESVD builder, **not** SVDAPI/SVDArgs):
  - `gesvd_reconstructs_every_shape_and_order` (`:385-427`): `(7,4),(4,7),(5,5)`, both storage
    orders, both device orders, full/thin; `s` descending/nonnegative, shapes, reconstruction
    `A = U S Vt`, `U^T U = I`, `Vt Vt^T = I`; immutable input untouched.
  - `gesvd_complex_reconstructs` (`:430-455`): complex 3×5, both storage orders;
    `A = U S V^H`, `U^H U = I`, `Vt Vt^H = I`; thin.
  - `gesvd_values_only_agrees_with_the_factors` (`:458-480`): compute_uv=false, shapes, values
    agree with factor call.
  - `gesvd_owns_what_the_cpu_result_owns` (`:484-501`, `alloc_trace`): 4 buffers full
    (s+u+vt+superb), 2 values-only; immutable input; low-level builder only.
- `test_linalg_entries.rs`:
  - `svd_family_entries_serve_both_device_orders` (`:385-451`): wide stack `m=3,n=4,batch=2`,
    Row/Col device orders; `svd((view,false))` shapes, `svdvals` shape/equality, reconstruction
    `A = U S Vt`, and `pinv`/`matrix_rank`; restores RowMajor.
  - empty-batch matrix test (`:1490-1498`): `svd` and `svdvals` shapes for both orders.
  - zero-size 2-D test (`:1575-1590`): `(0,3),(3,0),(0,0)` thin `svd`, `svdvals` shapes.
  - `test_linalg_policy.rs`: `cusolver_case` (`:386-500`) reconstructs SVD `A = U diag(s) Vt`
    (`:475-489`) and is called for f64, c64, f32 under default and pedantic modes (`:503-516`) —
    public-level complex `V^H` reconstruction on CUDA/HIP; GESVD rule-gate refusals are tested
    through `lstsq` (`:917-1161`), not SVD.
- There are **no tracked tests** for `SVDArgs`/`SVDArgs_` passed to `svd`/`svdvals`, for driver
  strings via the public entries, for builder `full_matrices` refusals, for CUDA/HIP `"gesdd"`
  through SVDAPI, or for full zero-size GPU factors. The concurrent untracked
  `tests/doc_draft/svd.rs`/`svdvals.rs` are WIP and not counted here.

### 11.4 Faer (`rstsr-linalg-traits/tests/test_faer_func/`)

- `func_f64.rs:296-340`: `test_svd` (1024×512 full, thin, wide thin; fingerprints of `s`,
  `u.abs()`, `vt.abs()`), `test_svdvals` (tall/wide fingerprints).
- `func_c64.rs:216-260`: `test_svd` (default full with `u` fingerprint **commented out** and note
  "full_matrices = true will give a different u compared to BLAS"; thin/wide thin; only
  `abs` fingerprints); `test_svdvals` (tall/wide).
- **Gaps**: no faer complex reconstruction/orthogonality; no faer stacked or ColMajor SVD; no
  faer zero-size SVD; no faer builder tests (builder unsupported); no faer SVD `full_matrices`
  factor comparison beyond abs fingerprints.

### 11.5 Overall test coverage gaps for SVD

- `SVDArgs`/`SVDArgs_` accepted by `svd`/`svdvals` (public entries) — untracked.
- Builder runtime refusals: missing `a` (build error), `full_matrices` mismatches, invalid
  driver, CUDA/HIP `"gesdd"` — source-derived only.
- Driver selection `"gesvd"`/`"gesdd"` through the public SVDAPI — source-derived; direct
  driver builders are tested.
- Faer: complex `vt` correctness, stack/ColMajor, zero-size, output pointer/ownership tests.
- CUDA/HIP: full zero-size factors, `linalg_check_info`/poison on SVD failure, SVD-specific
  compute-rule refusals.
- SVD with non-finite inputs on any device.
- Builder output storage-order/contiguity.
- `svd` on `DeviceCpuSerial` (not implemented by design; compile-level).
- `SVDResult` trait derives (none; no tests needed) and conversion round-trip (used routinely as
  `.into()`, but no dedicated test).

## 12. Existing docs, cautions, and runtime-unverified list

### 12.1 Current documentation state and WIP wording issues

- **HEAD (committed) state**: no `rstsr-linalg-traits/src/docs/svd.md` or `svdvals.md`; the
  `duplicate!` docs rows for both families are empty at `traits_def.rs:70-71,125-126,176-177`;
  `SVDResult`, `SVDArgs_`, `SVDArgs` had **no** doc comments at HEAD. There are no `svd`/`svdvals`
  entries in `rstsr-linalg-traits/src/docs/` (21 other family files existed at scouting).
- **Writer's concurrent WIP** (as of ~01:25) has already added docs:
  - `SVDResult` struct + field docs at `traits_def.rs:1097-1132`; `SVDArgs_` at `:1146-1190`;
    `SVDArgs` at `:1192-1208`; `SVDArgs_Builder` identified in the alias doc. This is good
    direction. Re-verify because the file changed during scouting.
  - **WIP wording issues to fix before commit**:
    1. `SVDResult` doc says "the transposed right singular vectors `vt`" (`:1098` and field doc
       `:1130`) and "`vt` has shape ...". For complex CPU/CUDA/HIP, `vt` is `V^H`, not plain
       `V^T`; for complex faer it actually is `V^T`. Recommend: "the right singular vectors in
       conjugate-transpose form (`vt = V^H`, so `A = U diag(s) vt`) on CPU BLAS/CUDA/HIP; for
       complex inputs on the current Faer backend `vt` is the unconjugated transpose (`V^T`, so
       `A = U diag(s) conj(vt)`)". At minimum avoid saying just "transposed" without the
       conjugate/qualified-device note.
    2. `SVDArgs_` doc (`:1150-1153`) says "the result of the two families that accept it is a
       2-D `u`, a 1-D `s` and a 2-D `vt`". `svdvals` does **not** return `u`/`vt`; it returns
       only `s` (1-D for the builder). Fix to distinguish `svd` (SVDResult with all three) vs
       `svdvals` (`s` only).
    3. WIP `SVDArgs_` doc accurately says acceptance by builder isn't implementation and lists
       CPU/CUDA/HIP driver names and faer absence; consider adding: setter accepts
       `TensorView`/`TensorViewMut` only (not `&Tensor`/owned/non-2-D); `driver` requires
       `&'static str`; `SVDResult` has no derives; and the faer complex `vt` caveat (if not
       placed on `svd`/`SVDResult` instead).
    4. Do not repeat the stale "mutable reference handed to `blas_impl_*_f` is factored in
       place" sentence from `blas_impl/svd.rs:13-15`/`svdvals.rs:13-15`; the public contract is
       "never writes through the input".
- **Existing user docs**: `book/docs/numpy-cheatsheet.mdx:880-881` maps `np.linalg.svd` to
  `rt::linalg::svd(&a)` / `svd((&a, false))` and `np.linalg.svdvals` to `svdvals(&a)`; `:949-958`
  documents builder constraints (`svd`: `full_matrices` must be `Some`; `svdvals`: must be
  `None`); the result-struct row lists `SVDResult` public fields and tuple conversion; the
  zh-hans mirror repeats these. These are consistent with the source; do not edit book in this
  writer task. Verify line numbers at use.
- Internal module docs that are accurate but not rendered in `rstsr-linalg-traits`:
  `blas_impl/{svd,svdvals}.rs:6-15` (shape/order and never-written statements; the in-place
  sentence is stale), CUDA `func_impl/{svd,svdvals}.rs:1-7` (twins), CUDA
  `lapack_svd/gesvd.rs:84-90` (direct builder mutable/in-place contract), CUDA
  `ref_impl_blas.rs:813-816` (`gesdd` absence declaration). `CUDA/linalg/doc.md` contains
  development guidance for lstsq/GESVD ownership and failure policy; not user docs.
- Tracker requirement for `builder:SVDArgs` (`doc_coverage.csv:91`): document the builder under
  the `SVDArgs` alias, identify `SVDArgs_Builder`, keep the built record `SVDArgs_` separate,
  and follow the same builder requirements as `EighArgs` (`:90`): required fields, defaults,
  build error vs runtime refusals, borrowed lifetimes, 2-D scope, CPU BLAS/CUDA/HIP drivers and
  handling, off-order mutable behavior (SVD: none; mutable view accepted but read-only), subset
  fields refused `UnImplemented` (SVD has none; only `full_matrices`/driver refusals).

### 12.2 Doc-writing cautions (specific claims to avoid or qualify)

1. **`vt` complex**: do not claim `vt = V^T` universally (false for BLAS/CUDA/HIP), do not claim
   `vt = V^H` universally (false for current faer complex), and do not claim "the result always
   reconstructs `A = U diag(s) vt`" without qualification. State the intended contract and the
   faer complex caveat; avoid complex-reconstruction doctests that execute on faer without
   accounting for it.
2. **Builder availability**: qualify "CPU BLAS/CUDA/HIP only, not faer"; do not show builder
   examples that could run on the default faer device (e.g., `cargo test --doc` on default
   features may run under faer; use CPU BLAS-specific examples or compile_fail notes carefully).
3. **`full_matrices` defaults**: builder default is `Some(true)`; do not describe `svdvals` as
   taking `full_matrices=false` (it requires `None`). Do not claim `svd` accepts `None`.
4. **Drivers**: CPU default `"gesdd"`; CUDA/HIP default/only `"gesvd"`; `"gesdd"` on CUDA/HIP is
   `UnImplemented`, not a silent fallback; names are case-sensitive literals. Do not imply a
   driver parameter exists on bare/tuple forms or on faer.
5. **Input mutation**: never claim SVDAPI writes through a mutable input, and do not claim
   in-place/off-order write-back behavior like `eigh`/`cholesky`. Mutable view is accepted but
   read-only through SVD. If mentioning low-level GESVD/GESDD in-place behavior, keep it
   explicitly outside `SVDArgs`/SVDAPI and out of public SVD docs.
6. **Shapes/order**: qualify batch axes under ColMajor; do not state "matrix axes are always
   the last two" without the RowMajor qualification. Do not promise output contiguity for
   builder forms; shapes are invariant.
7. **Result type**: do not claim `Debug`/`Clone`/equality on `SVDResult`; do not claim
   `svdvals` returns `SVDResult`; conversions are infallible; fields are public; type does not
   enforce freshness.
8. **Zero-size/empty batch**: state that RSTSR short-circuits and returns empty `s` + identity
   (full)/zero-width (thin) factors; empty batch preserves batch shape with no work; builders'
   validation still applies.
9. **Non-finite/extreme inputs**: no finite-input validation; backend-defined; avoid exact
   error message promises (GESDD `-4` caveat). CUDA/HIP extreme row-major limit is not normal
   documentation material unless a limits section exists.
10. **Non-uniqueness**: do not promise factor signs/phases or cross-backend equality; use `s`,
    reconstruction, orthonormality. `u` full mode differs across backends (faer test comment).
11. **Failure policy**: distinguish CPU immediate `Err` from CUDA/HIP default deferred NaN-fill +
    poison record and opt-in `linalg_check_info`; panic anchors vs `_f`; `BuilderError` vs
    `InvalidValue`; `UnImplemented` for CUDA/HIP `gesdd`/solver/rule; faer `FaerError`.
12. **Dtypes**: f32/f64/c32/c64 only in practice; `s` is `T::Real`; no f16/bf16 despite
    `BlasFloat`; no int/mixed precision; `svdvals` has no tuple form.
13. **Naming/borrow**: `SVDArgs` is the builder alias; `SVDArgs_` is the built record; `.a()` takes
    a view (`a.view()`/`a.view_mut()`), not `&a`/owned; `driver` is `&'static str`; owned input to
    bare/tuple forms is consumed (not written) and cannot be used afterward.
14. **Features**: `rstsr` needs `linalg` + device feature; faer only needs `faer`; default `rstsr`
    does not include `linalg`/OpenBLAS; `DeviceCpuSerial` has no SVD.
15. **Reference parity**: do not claim SciPy `return_lapack_driver` (absent in this checkout) or
    NumPy `hermitian` support in RSTSR; do not claim exact driver parity (CUDA/HIP lack GESDD;
    faer has no driver); SciPy `svdvals` has no `lapack_driver`, RSTSR builder does.

### 12.3 Open checklist for the writer

- Decide and state the **faer complex `vt`** treatment explicitly (recommended: intended `V^H`
  contract for CPU/CUDA/HIP + caveat that current faer returns `V^T`; escalate code bug
  separately; do not silently document `V^T` as the universal contract).
- Choose how much of the CUDA/HIP poison/`linalg_check_info` policy belongs on the SVD pages;
  link to the device failure-policy section if one exists.
- Confirm examples run under the documentation test harness's feature set: the default device
  may be faer (no builder, complex `vt` issue); CPU BLAS examples require `linalg` + a BLAS
  device feature.
- Verify `traits_def.rs` snapshot line numbers right before commit; the writer is editing that
  file concurrently.
- Check whether `docs/svd.md` / `docs/svdvals.md` should cover the full overload-pattern table
  (O2/O5 per `references/overload-patterns.md`) and whether `SVDArgs` belongs on the `svd`
  page, the `svdvals` page, or both (it is shared; tracker lists it only under `svd`).

### 12.4 Explicit runtime-unverified list

Everything below was derived by reading source or reference docs and was **not** executed by
this scout (no cargo/build/test/Python run). Treat as untested claims unless a tracked test is
cited in §11.

1. Faer complex `vt` = `V^T` (and `A = U diag(s) conj(vt)`): source trace only; no runtime test;
   existing faer c64 tests use conjugation-invariant `abs` fingerprints. (Confidence high from
   faer docs/tests and exact code trace; still mark as unresolved runtime/code issue.)
2. Builder forms (`SVDArgs` un-built and `SVDArgs_` record) actually compiling/working on CPU
   BLAS/CUDA/HIP and not on faer: written from impl list and existing WIP probes; not compiled
   here. The WIP `tests/doc_draft/svd.rs` is expected to exercise CPU/Faer, not CUDA/HIP.
3. Compile-acceptance details of `&a.view_mut()`, `&a.view()`, `((&a.view(), false))` via the
   generic `&TensorAny<R,...>` impl: reasoned from trait impls and `DataAPI` for `DataRef`/
   `DataMut`/`DataOwned`; not compiled here. By-value `view_mut()` rejection is also reasoned.
4. Driver selection/defaults (`"gesvd"`/`"gesdd"`/invalid) through public SVDAPI: source-derived;
   direct GESVD/GESDD driver tests exist, but no tracked test selects drivers via `SVDArgs`.
5. CUDA/HIP `"gesdd"` → `UnImplemented` through `svd`/`svdvals`; source-derived; no tracked
   SVDAPI-level test (the `lstsq` policy tests cover GESVD refusal in another entry).
6. CUDA/HIP default deferred NaN-fill/poison behavior and `linalg_check_info` raise path for
   SVD specifically: source-derived (info/poison machinery tested elsewhere / via lstsq);
   no tracked SVD-failure test.
7. Zero-size full identity factors on CUDA/HIP: source-derived; tracked GPU tests cover thin
   zero-size and empty batch; CPU driver tests cover full.
8. Faer zero-size SVD identity/empty shapes: source-derived from faer low-level and RSTSR
   wrappers; no tracked faer zero-size test.
9. Faer stacked/ColMajor SVD shape and batch-axis behavior: source-derived; no tracked faer test
   for these paths.
10. Builder output storage-order heuristic (F-prefer input → ColMajor storage on RowMajor
    device): source-derived from `get_output_order`; no tracked SVD test asserts output stride/
    order. Shape claims are directly visible in tests.
11. Module-doc "mutable ref handed directly is factored in place" discrepancy: source-derived;
    no runtime probe (and public API cannot reach that direct reference anyway).
12. LAPACK GESDD `-4` NaN mapping to "illegal argument in argument 4 (internal bug...)" and
    non-finite input behavior generally: derived from LAPACK docs + `map_lapack_info`; no
    non-finite SVD tests.
13. CUDA/HIP row-major 2,097,120-row limit for SVD entries: derived from `relayout2d` and the
    GESVD packing path plus a dev-doc statement; not tested for public SVD.
14. Exact error-message strings from macro/`derive_builder` compositions (missing field, invalid
    driver, full_matrices assertions, rank messages): derived from source and macro definitions;
    only stable substrings should be documented; not executed here. The WIP doc_draft has
    probes matching several of these.
15. Tracker-owned requirement mapping ("off-order mutable behavior", "subset fields refused") was
    inferred from the `EighArgs` exemplar row and docs; if the writer's dispatch list means
    something more specific, reconcile with the prompt.
16. Reference semantics from Python/NumPy/SciPy/Array API/LAPACK/faer were read from source/docs
    and commits; no Python/array tests were run in this scout.

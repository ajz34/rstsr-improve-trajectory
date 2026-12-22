# L1-SCOUT-A — Fact pack: `cholesky`, `cho_factor`, `cho_solve`, `ldl`, `solve_symmetric` (+ `ChoFactorResult`, `LdlResult`)

## 0. Scope, repo state, method

- Scout: `phase3-l1-writer/l1-scout-a`; read-only scouting of `/home/a/rstsr_pack/rstsr`. This is the only file written; no edit, format, build, test, or git-mutating operation was performed under the repository.
- Repo: `/home/a/rstsr_pack/rstsr`; branch `261217/docs-revamp`; HEAD `55147886`.
- Evidence convention: every `path:line` is relative to `/home/a/rstsr_pack/rstsr` unless prefixed `~/Git-Others/`.
- Reference checkouts and pins: NumPy `v2.5.2` (`48fecee545`) at `~/Git-Others/numpy`; SciPy `dcd143708c` (post-`v1.18.1`; tags `v1.17.0`, `v1.18.0`, `v1.18.1` also inspected) at `~/Git-Others/scipy`; Array API `ff497ed8` (`2023.12-103`, spec 2025.12 also read) at `~/Git-Others/array-api`; Netlib LAPACK `6ec7f2bc4` at `~/Git-Others/lapack`; `faer` `0.24.4` at `~/.cargo/registry/src/rsproxy.cn-e3de039b2554c837/faer-0.24.4`.
- Abbreviations used below: `L1/` = `rstsr-linalg-traits/src/`; `BT/` = `rstsr-blas-traits/src/`; `CUDA/` = `crates-device/rstsr-cuda/src/`; `HIP/` = `crates-device/rstsr-hip/src/`; `SHARED/` = `rstsr-blas-traits/src/blas_tests_impl/linalg_func/`; `ENTRY/` = `crates-device/rstsr-cuda/tests/entry_develop/`.
- Method: static reading of source, device docs, existing tests, and reference implementations. No build or runtime execution; every behavior claim is source-derived unless a test is cited as existing coverage, and runtime-unverified items are listed in §11.
- Worktree note: untracked `rstsr-linalg-traits/tests/doc_draft/*.rs` (all five families plus others) and `rstsr-linalg-traits/tests/tmp_l1*.rs` appeared and changed during this task. They are in-flight writer/draft work, **not** HEAD tests, and are not used as evidence below. Only tracked/canonical test files are inventoried in §10.
- No existing `L1/` doc files for these five families: `rstsr-linalg-traits/src/docs/` contains only `eigh.md` and `eigvalsh.md`; all three generated tables have `docs` = `[]` for these families (`L1/traits_def.rs:37-39,51,67`, `:92-94,106,122`, `:143-145,157,173`). Tracking rows are `todo`/`partial` (`rstsr-linalg-traits/tests/tracking/doc_coverage.csv:22-24,36,52,77,80`).

### 0.1 Headline facts (highest-value for the writer)

1. **Four of the five families do not exist on `DeviceFaer`.** `cho_factor`, `cho_solve`, `ldl`, `solve_symmetric` are implemented by the six CPU BLAS devices and CUDA/HIP only; `cholesky` is the only one of the five with a `DeviceFaer` implementation (`L1/faer_impl/cholesky.rs`; `L1/faer_impl/mod.rs:1-19` lists no `cho_factor`/`cho_solve`/`ldl`/`solve_symmetric`).
2. **The facade's `linalg` feature is opt-in and is not in the default feature set** (`rstsr/Cargo.toml:39,45-46,97-105`). The default `DeviceCpu` is `DeviceFaer` (`rstsr-core/src/lib.rs:45-49`; `rstsr-core/Cargo.toml:37`), so with default features no family here is reachable at all; with `linalg` + `faer` only `cholesky` is callable. Each of the other four needs `linalg` plus a CPU-BLAS/CUDA/HIP feature. Calling them on `DeviceFaer` is a compile-time trait-bound error, not a runtime `UnImplemented`.
3. **The default triangle is device-order dependent** for `cholesky`, `cho_factor`, and `solve_symmetric`: `uplo=None` resolves to `Lower` on a RowMajor device and `Upper` on a ColMajor device (`L1/ref_impl_blas.rs:22-25,1907-1910`; `L1/blas_impl/cho_factor.rs:51-54`; `CUDA/linalg/func_impl/cho_factor.rs:56-59`; `L1/faer_impl/cholesky.rs:40-43`). `ldl` is the exception: `uplo` defaults to `Lower` under **both** orders (`L1/blas_impl/ldl.rs:65`; `CUDA/linalg/func_impl/ldl.rs:75`). `cho_solve` has no default `uplo`; it takes the flag explicitly or from `ChoFactorResult`.
4. **RowMajor defaults therefore match NumPy/Array API `cholesky` (lower) and the SciPy `ldl` default (lower), but are the opposite of SciPy's default `lower=False` (upper) for `cholesky`/`cho_factor` and `solve`.** ColMajor defaults match SciPy's `lower=False` for `cholesky`/`cho_factor`/`solve_symmetric`, but `ldl` remains `Lower` even there.
5. **The RHS batching rule is rank-relative and differs from SciPy.** For `cho_solve` and `solve_symmetric`, `b` must have rank `rank(a)` (matrix form) or `rank(a)-1` (vector form) (`L1/stack.rs:152-166`). Next to a stacked 3-D factor under RowMajor, a 2-D `b` is the vector form: `b=(X, M)` is a batch of X vectors of length M (one per matching batch slot), not one matrix shared across the factors; to share one `(M, K)` matrix use `(1, M, K)` under RowMajor or `(M, K, 1)` under ColMajor. Under ColMajor a rank-2 `b=(M, K)` is a batch of K vectors. A shared 1-D `b=(M,)` beside a stacked factor is rejected. SciPy's `_apply_over_batch(('c',2),('b','1|2'))` fixes core ranks first and broadcasts the remaining batch axes, so SciPy treats the 2-D `(M,K)` `b` as shared (`~/Git-Others/scipy/scipy/linalg/_decomp_cholesky.py:281-287`; `_util.py:1228-1270`). This is the largest migration/porting difference in this scope.
6. **The third positional argument of `solve_symmetric` is `hermi` (Hermitian vs complex-symmetric), not `lower`.** For complex `a`, `solve_symmetric((a, b, false))` means complex-symmetric (`A = Aᵀ`), not upper triangle; for real `a` it is accepted and ignored. `upper/lower` is only the `FlagUpLo` argument in the 3rd or 4th slot (`L1/blas_impl/solve_symmetric.rs:167-172`). The `uplo` default still follows device order.
7. **Ownership is not uniform across the five families:**
   - `cholesky`: read-only input → fresh factor; owned/mutable input (device order) → factored in place, work-buffer write-back when off-order; the non-called triangle is **always zeroed** on success (`L1/blas_impl/cholesky.rs:39-47`; `L1/ref_impl_blas.rs:28-31`).
   - `cho_factor`: read-only → fresh, non-called triangle zeroed (`clean = a.is_ref()`); owned/mutable → in-place/write-back and the **other triangle keeps the input values** on success (`L1/blas_impl/cho_factor.rs:55-57,69-82`; `L1/ref_impl_blas.rs:44-64`).
   - `cho_solve`: factor `c` is never written (even mutable/owned); read-only `b` → fresh broadcast solution; consumed `b` → in place only if its batch **equals** the broadcast batch, else `InvalidLayout`; off-order `b` → work buffer + write-back (`L1/blas_impl/cho_solve.rs:87-141`; `L1/stack.rs:332-360`).
   - `ldl`: outputs `lu`/`d`/`perm` are always fresh; `a` is scratch — read-only copied, in-order owned/mutable factored in place and destroyed, off-order mutable left untouched (`L1/blas_impl/ldl.rs:21-24,75-90`).
   - `solve_symmetric`: **`a` is never written through** — even owned/mutable `a` is only read; mutability only enables the batch-equality check. `b` follows the `cho_solve` rule (`L1/blas_impl/solve_symmetric.rs:12-19,36-58`; `L1/ref_impl_blas.rs:1894-1918`).
8. **Failure policy is the main cross-device difference.** On CPU BLAS, non-PD `cholesky`/`cho_factor` raises `InvalidValue` `"Lapack POTRF (info = i)"` (`BT/lapack_solve/potrf.rs:65`; `BT/util/util_error.rs:15-33`), while `DeviceFaer` raises `FaerError` (`L1/faer_impl/cholesky.rs:51`). On CUDA/HIP, the default policy is **return `Ok`**, NaN-fill the failed slice, and record `(routine, slice, info)` in the stream poison slot; only with the `linalg_check_info` flag does the call raise `InvalidValue` naming the slice and info (`CUDA/linalg/info.rs:78-107`; `CUDA/linalg/func_impl/cholesky.rs:1-5`; `ENTRY/test_linalg_entries.rs:71-159`). `ldl` uses `InfoRule::NegativeOnly`, so a singular factor is data on both CPU and memory devices (`BT/lapack_solve/sytrf.rs:80-84`; `CUDA/linalg/lapack_solve/sytrf.rs:74-84,109-113`). `cho_solve` has no info-bearing driver (two TRSMs), so it has no singularity error and no poison channel.
9. **HIP adds refusals and a non-finite guard that CUDA does not have**: `ldl` complex Hermitian and `solve_symmetric` complex Hermitian are refused on HIP (`Xhetrf` absent); `solve_symmetric` with a right-hand side is refused for `f64`, `c64`, `c32` (`UnImplemented`); `SYTRF`/`SYSV` refuse any non-finite value anywhere in `a` (`InvalidValue`), including the unreferenced triangle (`HIP/driver_impl/cusolver/solve/sytrf.rs:217-231,306-307`; `HIP/driver_impl/cusolver/solve/sysv.rs:134-166,171-172`). CUDA's complex Hermitian `ldl`/`solve_symmetric` needs `Xhetrf` (CUDA 13.4) and `Xhetrs` (solve only); older toolkits return `UnImplemented` (`CUDA/backend.rs:107-110`; `CUDA/driver_impl/cusolver/solve/sytrf.rs:312-316`; `CUDA/driver_impl/cusolver/solve/sysv.rs:81-93`).
10. **Result-type comments need two targeted fixes and several additions** (§7):
    - `ChoFactorResult`: "(the SciPy default)" is **accurate for current SciPy ≥ 1.18.0** (`v1.18.0` changed `cho_factor` to zero the other triangle when `overwrite_a=False`; `v1.17.0` and earlier documented random data). This supersedes any earlier note that treated the parenthetical as an error. Optional improvement: name the version, and cover off-order write-back / rank / dtype / failure policy.
    - `LdlResult`: **`perm` shape under ColMajor is wrong** — it is `(N, batch...)`, not `(..., N)`; cite `L1/blas_impl/ldl.rs:68-70` (`stack_shape(&batch_shape, &[n], order)`), `SHARED/func_f64/ldl.rs:258-263`, and `ENTRY/test_linalg_entries.rs:1466-1468`. The comment also omits `perm` dtype `usize`, the dense zero-filled form of `lu`/`d`, the real diagonal of `d` for Hermitian complex, and default `uplo=Lower` / `hermitian=true`.
11. **Two existing comments/tests are stale:**
    - `SHARED/func_f64/solve_symmetric.rs:87` says "in-place a and b: a is destroyed", but `a` is never written (the test asserts only `b`). Docs must say `a` is read-only in effect; see §6.2.
    - `SHARED/func_f64/cho_solve.rs:537-538` says a `DeviceMismatch` "cannot be written down"; that is false for same-Rust-type device instances whose `same_device` differs (CPU BLAS order/thread count, CUDA/HIP ordinal/flags). The error is reachable and is tested only indirectly for other families; see §4.5, §11.

## 1. Shared conventions (all five families)

### 1.1 Where the API, implementation, and doc anchors live

- The generated public surface is three `duplicate!` tables in `L1/traits_def.rs`: traits (`L1/traits_def.rs:34-87`), fallible free functions `*_f` (`:89-138`), and panic anchors (`:140-189`). Family rows: `cho_factor` `:37,92,143`; `cho_solve` `:38,93,144`; `cholesky` `:39,94,145`; `ldl` `:51,106,157`; `solve_symmetric` `:67,122,173`.
- A generated trait is `pub trait LinalgAPI<Inp> { type Out; fn func_f(self) -> Result<Self::Out>; fn func(self) -> Self::Out { Self::func_f(self).rstsr_unwrap() } }` (`L1/traits_def.rs:77-86`); the `*_f` free functions forward to `Args::func_f` (`:132-137`); the panic anchors forward to `Args::func` (`:183-188`). So the panic conditions are exactly the `_f` error conditions; `rstsr_unwrap` panics with `RSTSR Error: {:?}` (`rstsr-common/src/error.rs:105-125`).
- Documentation attachment convention (module doc at `L1/traits_def.rs:9-24`): the anchor row of a documented family gets `#[doc = include_str!("docs/<family>.md")]`; trait and `_f` rows get a minimal inline doc (title + `See also`); all other rows use `[]`. Today all five families are `[]` in all three tables, so no authored rustdoc exists on the anchor, trait, or `_f`; compare `eigh`/`eigvalsh` inline docs at `:44,46,99,101` and include-at `:150,152`.
- Prelude exports: traits `ChoFactorAPI, ChoSolveAPI, CholeskyAPI, LdlAPI, SolveSymmetricAPI` and functions `cho_factor`, `cho_factor_f`, `cho_solve`, `cho_solve_f`, `cholesky`, `cholesky_f`, `ldl`, `ldl_f`, `solve_symmetric`, `solve_symmetric_f` (`L1/prelude.rs:2-7,12-21`); result types `ChoFactorResult`, `LdlResult` (`:25-28`). Facade re-exports are under `rt::linalg::*` / `rstsr::prelude::linalg::*` (`rstsr/src/prelude.rs:130-135,172-177,239-240`), gated on `linalg`.
- CPU BLAS implementations live in `L1/blas_impl/{cholesky,cho_factor,cho_solve,ldl,solve_symmetric}.rs`; that directory is **not** declared by `rstsr-linalg-traits/src/lib.rs:4-11` and is not rendered in `rstsr-linalg-traits` rustdoc. Each of the six CPU BLAS crates symlinks the same file into `src/linalg_auto_impl/<family>.rs` (verified for openblas/mkl/blis/aocl/kml/accelerate), so the module docs and links through `crate::linalg_auto_impl::...` belong to the device crates (e.g. `L1/blas_impl/cho_factor.rs:30-31`). The modules are gated on each CPU crate's `linalg` feature (e.g. `crates-device/rstsr-openblas/src/lib.rs:13-14`, `Cargo.toml:38`; same pattern in the other five).
- CUDA twins are real files under `CUDA/linalg/func_impl/{cholesky,cho_factor,cho_solve,ldl,solve_symmetric}.rs`; each says it is a line-for-line twin of the CPU entry (`CUDA/linalg/func_impl/cho_factor.rs:1-5`, etc.). HIP symlinks `crates-device/rstsr-hip/src/linalg -> ../../rstsr-cuda/src/linalg`, and `DeviceHip` is an alias of `DeviceCuda` (`crates-device/rstsr-cuda/src/prelude.rs:71`; `crates-device/rstsr-hip/src/lib.rs:1-10`), so CUDA forms and policy apply to HIP except the explicit HIP refusals/guards.
- Faer implementation: only `L1/faer_impl/cholesky.rs` (plus the 2-D `faer_impl_cholesky_lower_ix2_f` helper at `:30-65` used by `cholesky`; no `cho_factor`/`cho_solve`/`ldl`/`solve_symmetric`).
- CPU reference implementations: `L1/ref_impl_blas.rs` — `ref_impl_cholesky_f` `:12-33`, `ref_impl_cho_factor_f` `:44-64`, `ref_impl_cho_solve_f` `:72-104`, `ref_impl_ldl_into_f` `:2378-2465`, `ref_impl_solve_symmetric_f` `:1894-1918`.

### 1.2 Features, devices, dtypes

- Facade features (`rstsr/Cargo.toml`): default `["std","backtrace","rstsr-core/default","faer","faer_as_default","rstsr-openblas?/openmp","rstsr-cuda?/cuda-version-from-build-system"]` (`:39`); `linalg = ["dep:rstsr-linalg-traits", "rstsr-openblas?/linalg", "rstsr-mkl?/linalg", "rstsr-blis?/linalg", "rstsr-aocl?/linalg", "rstsr-kml?/linalg", "rstsr-accelerate?/linalg"]` (`:97-105`) and is **not** in default.
- CPU backend features (`openblas`, `mkl`, `blis`, `aocl`, `kml`, `accelerate`) are optional (`:54-59`); CUDA/HIP features are optional (`:64-66`). CUDA/HIP crates depend on `rstsr-linalg-traits` unconditionally and expose `pub mod linalg` unconditionally (`crates-device/rstsr-cuda/Cargo.toml:18`; `crates-device/rstsr-cuda/src/lib.rs:955`; `crates-device/rstsr-hip/src/lib.rs:56`), whereas CPU `linalg_auto_impl` is `#[cfg(feature = "linalg")]`.
- `DeviceCpu = DeviceFaer` when `faer_as_default` (the default) and `rstsr-core`'s default features include `faer_as_default` (`rstsr-core/src/lib.rs:45-49`; `rstsr-core/Cargo.toml:37`). `faer` is in the `rstsr` default features; `rstsr-linalg-traits/faer` is enabled by facade `faer` (`rstsr/Cargo.toml:45-46`).
- Dtype bounds: CPU BLAS entries require `T: BlasFloat` + `DeviceBLAS: LapackDriverAPI<T>` (e.g. `L1/blas_impl/cholesky.rs:22-24`; `ldl.rs:48-50`); `BlasFloat` is implemented for `f32`, `f64`, `Complex<f32>`, `Complex<f64>` (`BT/blas_scalar.rs:43-59`). CUDA/HIP bounds add `CudaBlasFloat + CusolverScalar` or `CusolverSytrfScalar` / `CublasTrsmScalar` as appropriate (e.g. `CUDA/linalg/func_impl/cholesky.rs:33-34`; `ldl.rs:114-117`; `cho_solve.rs:105-107`). Faer `cholesky` bounds `T: ComplexField + Num` (`L1/faer_impl/cholesky.rs:14,74,94,112`), which permits real and complex floating types; tests cover f64/c64.
- Effective test coverage by dtype is narrower than the bounds: shared conformance bodies cover f64 and c64; CUDA/HIP entry tests add f32/c32 for cholesky/cho_factor/cho_solve and HIP's supported solve paths; Faer tests cover f64/c64 cholesky only.

### 1.3 Order, shape, and batch conventions

- `FlagOrder::default()` is `ColMajor` if `cfg!(feature = "col_major")` else `RowMajor` (`rstsr-common/src/flags.rs:57-65`); `rstsr-core` defaults to `row_major` (`rstsr-core/Cargo.toml:37`). Devices can change order per handle via `set_default_order`; shared tests do this explicitly.
- Matrix axes for stack operations are the **last two** shape axes under `RowMajor` and the **first two** under `ColMajor`; the rest are batch axes (`L1/stack.rs:15-25`; Faer twin `L1/faer_impl/batch.rs:38-45`). Batch axes keep their relative order; under ColMajor they trail the matrix axes.
- `stack_shape(batch, inner, order)` puts batch first under RowMajor and inner first under ColMajor (`L1/stack.rs:29-34`). Consequence for result shapes: under RowMajor result = `batch... ++ inner...`; under ColMajor result = `inner... ++ batch...`.
- Fewer than 2 axes for a single-input entry (`cholesky`, `cho_factor`, `ldl`) is `InvalidLayout` `"linalg: expected at least 2 dimensions, got {ndim}"` (`L1/stack.rs:20-25`; Faer `L1/faer_impl/batch.rs:40`).
- `cho_solve`/`solve_symmetric` use `solve_plan` (`L1/stack.rs:195-212`) and `split_rhs` (`:148-167`): `a` rank ≥ 2 and square; `b` rank = `rank(a)` or `rank(a)-1`; `b`'s inner first axis must equal `M`; batch axes of `a` and `b` broadcast with `broadcast_shapes_f` (order-aware reversal; failure `InvalidLayout "Broadcasting failed."` at `rstsr-common/src/layout/broadcast.rs:70`). Output shape is `stack_shape(batch_out, [M,K], order)` or `stack_shape(batch_out, [M], order)` (`L1/stack.rs:181-193`).
- `ldl` output rank: `lu`/`d` keep `D`, `perm` uses `D::SmallerOne` (`L1/blas_impl/ldl.rs:102-115`; `D::SmallerOne` for `IxD` is `IxD`, for `IxN` is `Ix(N-1)`: `rstsr-common/src/layout/dim.rs:113-137`). `perm` has rank `rank(a)-1`: shape `(batch..., N)` RowMajor or `(N, batch...)` ColMajor (`L1/blas_impl/ldl.rs:68-70`).
- Fresh outputs are allocated in the device's default order (`zeros_f` with `stack_shape`; e.g. `L1/blas_impl/ldl.rs:68-70`; `L1/stack.rs:337`). In-place outputs retain the caller's layout/strides; padding/strided views are preserved (tests below). Fresh read-only `cho_solve`/`solve_symmetric` outputs are `IxD` (dynamic rank), even when the inputs were static-rank.
- Padded/strided inputs are accepted. In-place operations write only the logical view; padding/sibling elements are untouched (tests: `SHARED/func_f64/cho_factor.rs:156-239`; `SHARED/func_f64/cho_solve.rs:347-410`; `SHARED/func_f64/cholesky.rs:74-96`). `solve_symmetric` has no shared padded/strided test; its consumed-`b` in-place coverage is `SHARED/func_f64/solve_symmetric.rs:79-94`.
- Zero-size: `cholesky`/`cho_factor` with `N=0` synthesize an empty factor without a driver call (`BT/lapack_solve/potrf.rs:51-53`; `CUDA/linalg/lapack_solve/potrf.rs:85-89`; `SHARED/func_f64/cho_factor.rs:358-398`); `ldl` with `N=0` synthesizes empty `lu`/`d`/`perm` without a driver (`L1/blas_impl/ldl.rs` loop over `n=0`; `CUDA/linalg/lapack_solve/sytrf.rs:99-103`; tests `SHARED/func_f64/ldl.rs:434-454`); `cho_solve` returns an empty solution without a TRSM for `N=0` or `K=0` (`L1/ref_impl_blas.rs:87-89`; `SHARED/func_f64/cho_solve.rs:540-563`); `solve_symmetric` returns empty without a driver for `N=0`, while `K=0` still runs the factor-only SYSV path (`BT/lapack_solve/sysv.rs:57-86`; `ENTRY/test_linalg_entries.rs:1417-1570`). Empty batch (`batch` containing 0) runs zero slice iterations and returns empty results with the expected shapes (CUDA/HIP `ENTRY/test_linalg_entries.rs:1466-1468,1515-1517`).

### 1.4 Ownership machinery (shared helpers)

- `overwritable_convert_with_order(a, order)` (`rstsr-core/src/tensor/tensor_mutable.rs:227-247`): immutable/ref input → `TensorMutable::Owned(fresh copy)`; mutable input preferring `order` → `TensorMutable::Mut` (in place, aliases caller memory, strided/padded accepted); mutable input off `order` → `TensorMutable::ToBeCloned(caller_view, work_buffer)`; only `clone_to_mut()` writes the work buffer back (`tensor_mutable.rs:88-96,235-247`).
- "Prefer" test: `(order == ColMajor && a.f_prefer()) || (order == RowMajor && a.c_prefer())` (`tensor_mutable.rs:239-240`), so a padded/strided layout whose leading dimension covers the gap is in-order and factored in place.
- Entries that use the shared machinery:
  - `cholesky`: `L1/blas_impl/cholesky.rs:39-47`; CUDA `:49-57`; per-slice `ref_impl_cholesky_f`.
  - `cho_factor`: `L1/blas_impl/cho_factor.rs:69-82`; CUDA `:65-81`; `clean = a.is_ref()` recorded before conversion (`:55-57`; CUDA `:61-63`).
  - `cho_solve`: `L1/stack.rs:332-360` for `b`; `L1/blas_impl/cho_solve.rs:137-139` / CUDA `:130-131` call `result.clone_to_mut()`; the factor `c` is passed as a shared view only.
  - `ldl`: `L1/blas_impl/ldl.rs:75-90`; CUDA `:82-97`; the converted `a` is only scratch (in-order mutable/owned is overwritten; off-order mutable work buffer is dropped and never written back).
  - `solve_symmetric`: `L1/blas_impl/solve_symmetric.rs:34-52` materializes mutable `a` into a buffer but only takes `.view()`; `b` goes through `solve_stack_f` (`L1/stack.rs:315-372`).
- `Tensor`/`&Tensor` semantics: passing `&a` / `a.view()` is read-only; passing `a` by value or `a.view_mut()` is "consumed/mutable". For `ldl`, both `Tensor` and `TensorMut` rows pass `a.view_mut()` as scratch (`L1/blas_impl/ldl.rs:95-100`); for `solve_symmetric`/`cho_solve`, both are accepted but they are only used as read-only views of `a`/`c` and (for `b`) as the destination if batch/layout allow.
- A multi-slice error does not roll back slices already processed: CPU loops return on the first `Err` (`L1/blas_impl/cholesky.rs:42-46`; `cho_factor.rs:73-81`; `ldl.rs:79-89`); memory devices under the default policy do not error at all and factor every slice, while under `linalg_check_info` the first failing slice raises. Earlier slices may already be written; the docs should not promise all-or-nothing stack updates [code-derived, not tested].

### 1.5 Solve plan: `cho_solve` and `solve_symmetric` RHS rules (details)

- `split_rhs` (`L1/stack.rs:152-166`): `ndim_b >= 1`; `inner_ndim_b = ndim_b + 2 - ndim_a` must be 1 or 2; otherwise `InvalidLayout "{op}: b must be (..., M, K) or (..., M) for a's rank, got b of rank {ndim_b} for a of rank {ndim_a}"`. Row check: `"{op}: b's row dimension must match a, got {r} vs {m}"`. `{op}` is `"cho_solve"` or `"solve_symmetric"`.
- For `cho_solve`, factor prechecks run first: rank `< 2` → `"cho_solve: the factor must be at least 2-D, got {n}-D"`; non-square → `"cho_solve: the factor must be square, got {m}x{n}"` (`L1/blas_impl/cho_solve.rs:65-79`). For `solve_symmetric`, `solve_plan` produces `"solve_symmetric: a must be at least 2-D, got {n}"` / `"solve_symmetric: a must be square, got {m}x{m}"` (`L1/stack.rs:198-207`).
- Broadcast is order-aware (`rstsr-common/src/layout/broadcast.rs:31-35,80-85`); `batch_out = broadcast(a_batch, b_batch)`; failure → `InvalidLayout "Broadcasting failed."` (`rstsr-common/src/layout/broadcast.rs:70`).
- Immutable `b`: output is allocated in `plan.out_shape(order)` in device order, `b` is broadcast/materialized into it, then solved in place; original `b` stays untouched (`L1/stack.rs:333-349`).
- Consumed `b`: converted with `overwritable_convert_with_order(b, order)`; its batch must **equal** `plan.batch_out`, else `InvalidLayout "solve: in-place solve cannot grow b's batch to the broadcast shape; pass an immutable b"` (`L1/stack.rs:351-360`); off-order consumed `b` uses a work buffer and is written back by `clone_to_mut` at the call site. The wording "when its batch is the broadcast batch" in `L1/blas_impl/cho_solve.rs:39-40` is exact; "fits" in `solve_symmetric.rs:17` is imprecise.
- For `solve_symmetric`, mutable `a` has an analogous check: its batch must equal `plan.batch_out`, else `InvalidLayout "solve_symmetric: mutable a cannot grow to the broadcast batch; pass an immutable a"` (`L1/blas_impl/solve_symmetric.rs:42-52`). Immutable `a` broadcasts freely from batch 1 (`:36-41`).
- Vector form: `b` rank = `rank(a)-1`; output `batch_out ++ [M]` (RowMajor) or `[M] ++ batch_out` (ColMajor). Matrix form: `b` rank = `rank(a)`; output `batch_out ++ [M,K]` or `[M,K] ++ batch_out`.
- For a 2-D factor (`a` shape `(M,M)`): matrix form `b` must be 2-D `(M,K)`; vector form `b` must be 1-D `(M,)`. Extra batch axes raise the rank error. To broadcast a shared matrix over a stack, the matrix form needs a size-1 batch axis: `(1,M,K)` RowMajor, `(M,K,1)` ColMajor.

### 1.6 Errors, panics, and info policy (shared helpers)

- `RSTSRError` variants relevant here: `InvalidLayout`, `InvalidValue`, `DeviceMismatch`, `UnImplemented`, `FaerError`, `MemoryError` (`rstsr-common/src/error.rs:15-48`). `rstsr_assert!`/`rstsr_error!` helpers prefix messages with file:line (`rstsr-common/src/error.rs:183-195`); tests match the variant and/or message substrings.
- Panic anchors `cholesky`, `cho_factor`, `cho_solve`, `ldl`, `solve_symmetric` panic on any `_f` error via `rstsr_unwrap` (`rstsr-common/src/error.rs:105-125`); `_f` returns `Err(Error { inner, backtrace })`.
- LAPACK `info` mapping on CPU: `map_lapack_info(info, routine)` (`BT/util/util_error.rs:15-33`): `info > 0` → `InvalidValue "{routine} (info = {info})"` (for POTRF/SYSV); `info < 0` → `InvalidValue "{routine}: illegal argument in argument {k} (internal bug, please report)"`; `info == -1010`/`-1011` → `MemoryError "{routine}: workspace allocation failed"`. `POTRF` builder applies it at `BT/lapack_solve/potrf.rs:65`; `SYSV` builder at `BT/lapack_solve/sysv.rs:85-86`; `SYTRF` splits its `run_with_info` (positive info is data; `run` maps any nonzero info) at `BT/lapack_solve/sytrf.rs:35-84`.
- CPU `ldl` uses `SYTRF_::run_with_info()` and discards positive info (`L1/ref_impl_blas.rs:2396-2401`; `L1/blas_impl/ldl.rs:85`); positive info has already been consumed into the valid factors. A malformed `ipiv` triggers `InvalidValue "ldl: invalid pivot array returned by the factorization"` (`L1/ref_impl_blas.rs:2319-2369`, specifically `:2339,2355,2363`); this is an internal consistency check unreachable with conforming LAPACK.
- CUDA/HIP `InfoRule`: `AnyNonzero` fails on any nonzero info; `NegativeOnly` treats positive info as data (`CUDA/linalg/info.rs:10-32`). `InfoSlot::report` (`CUDA/linalg/info.rs:78-107`): if `linalg_check_info`, a D2H read checks `rule.failed(v)` and raises `InvalidValue "{backend} linalg: {routine} failed at slice {i} (info = {v})"`; else if a poison slot exists, it launches the fused poison-and-mark kernel (NaN-fill every visible element of the failed slice; record first failure per stream); else returns `Ok`. Routine labels here: `"Lapack POTRF"`, `"Lapack SYSV"`, `"Lapack SYTRF"`.
- `poison_and_mark` (`CUDA/kernels/poison.rs:76-127`): fills the whole 2-D slice (`n_slice = rows*cols`) with NaN (both real/imag components for complex; `nan_words`); records `(routine, slice_base, info)` with first-failure-wins atomics; never waits. Under default policy, `cholesky` then zeroes the non-called triangle at the reference-impl level (always), and `cho_factor` zeroes it only for read-only inputs; a mutable/owned `cho_factor` failed slice therefore has NaN in **both** triangles [code-derived; tests cover the read-only case].
- CUDA/HIP compute-policy refusals are `UnImplemented` (`CUDA/cusolver_wrap/gate.rs`; `CUDA/driver_impl/cublas/blas3/trsm.rs:326-334`); the five entries do not expose a compute-policy argument, so only default compute rules apply.
- HIP-only guard: `reject_nonfinite_sytrf_input` (`HIP/driver_impl/cusolver/solve/sytrf.rs:217-231`) is called from the SYTRF driver (`:306-307`) and the SYSV driver (`HIP/driver_impl/cusolver/solve/sysv.rs:171-172`); it inspects the **full** operand (both triangles) and refuses any NaN/Inf with `InvalidValue` before any factorization. It is not applied by POTRF (so not `cholesky`/`cho_factor`) and not by TRSM (so not `cho_solve`). CUDA has no equivalent guard.

### 1.7 Quick reference table

| item | `cholesky` | `cho_factor` | `cho_solve` | `ldl` | `solve_symmetric` |
|--|--|--|--|--|--|
| Faer | yes | no | no | no | no |
| CPU BLAS (6) | yes | yes | yes | yes | yes |
| CUDA/HIP | yes | yes | yes | CUDA yes; HIP complex Hermitian refused | CUDA yes (Hermitian needs 13.4); HIP RHS refused for f64/c64/c32, Hermitian refused |
| default option | `uplo` = device order | `uplo` = device order | `uplo` explicit | `hermitian=true`, `uplo=Lower` | `hermi=true`, `uplo` = device order |
| result | factor tensor | `ChoFactorResult` | solution tensor | `LdlResult` | solution tensor |
| input scratch | read-only fresh; owned/mutable in place/write-back | read-only fresh; owned/mutable in place/write-back | `c` read; `b` fresh or in place/write-back | `a` scratch; outputs fresh | `a` never written; `b` fresh or in place/write-back |
| other triangle | always zeroed | zero for read-only; kept for owned/mutable (on success) | not read | not read | not read |
| LAPACK / Faer core | `?POTRF` / faer LLT | `?POTRF` | 2×`?TRSM` | `?SYTRF`/`?HETRF` | `?SYSV`/`?HESV` |
| failure of factorization | CPU `InvalidValue`; Faer `FaerError`; memory NaN+poison or flag → `InvalidValue` | same (POTRF) | no info; singular factor not detected | singular is data; malformed ipiv CPU `InvalidValue`; HIP nonfinite guard | CPU `InvalidValue` (SYSV); memory NaN+poison or flag → `InvalidValue`; HIP nonfinite/refusal |
| SciPy counterpart | `cholesky` | `cho_factor` | `cho_solve` | `ldl` | closest `solve(assume_a='sym'/'her')` |
| NumPy / Array API | `cholesky` only | none | none | none | none |

## 2. `cholesky`

### 2.1 Accepted call forms

- CPU BLAS (`L1/blas_impl/cholesky.rs:50-125`; CUDA twin `:61-134`); all forms are methods on the input's device type; no `device=`, `lower: bool`, `overwrite_a`, or `check_finite` argument.
  - Flat/raw: `(a, Option<FlagUpLo>)` for `a` ∈ `&TensorAny<R,T,B,D>`, `TensorView<'_,T,B,D>`, `TensorMut<'_,T,B,D>`, `Tensor<T,B,D>` (`L1/blas_impl/cholesky.rs:50-86`; CUDA `:61-95`).
  - Explicit flag: `(a, FlagUpLo)` for the same four kinds (`:92-105`; CUDA `:101-114`).
  - Bare: `cholesky(a)` for the same four kinds, forwarding to `(a, None)` (`:107-125`; CUDA `:116-134`).
  - Output: `&TensorAny`/`TensorView` → fresh `Tensor<T,B,D>` (`:50-66`; CUDA `:61-76`); `TensorMut`/`Tensor` → `Out = Tr`, i.e. the input handle is returned after the call (`:68-86`; CUDA `:78-95`).
- Faer (`L1/faer_impl/cholesky.rs:66-120`): `(a, Option<FlagUpLo>)` for `&TensorAny`, `TensorView`, `Tensor`; `(a, FlagUpLo)`; bare `cholesky(a)`; always returns fresh `Tensor<T,DeviceFaer,D>`; no `TensorMut` impl (`:72-90` option, `:92-108` flag, `:110-120` bare).
- Semantic variants: default vs explicit triangle; read-only (fresh factor, input preserved) vs consumed/mutable (scratch); 2-D vs stacked is decided by rank, not a separate call form. Rust types: four operand kinds (`&TensorAny`, `TensorView`, `TensorMut`, `Tensor`) and two output families (`Tensor<T,B,D>` vs `Tr` on BLAS/CUDA; `Tensor<T,DeviceFaer,D>` on Faer).
- Dtype bounds: CPU `T: BlasFloat` + `DeviceBLAS: LapackDriverAPI<T>` (`L1/blas_impl/cholesky.rs:22-24`); CUDA `CudaBlasFloat + CusolverScalar` (`CUDA/linalg/func_impl/cholesky.rs:33-34`); Faer `T: ComplexField + Num` (`L1/faer_impl/cholesky.rs:14,74,94,112`).

### 2.2 Ownership, scratch, write-back

- Read-only (`&TensorAny`, `TensorView`): `overwritable_convert_with_order` copies into a fresh device-order buffer; input untouched; output is that fresh buffer (`L1/blas_impl/cholesky.rs:39-47`; `L1/ref_impl_blas.rs:12-33`).
- Owned/mutable in device order: factored in place (including strided/padded in-order layouts with leading dimension covering the gap); the caller buffer is overwritten with the factor; consumed `Tensor`/`TensorMut` returns the same handle (`L1/blas_impl/cholesky.rs:12-17,39-47,68-86`; tests `SHARED/func_f64/cholesky.rs:12-20,62-72,74-96`).
- Owned/mutable off-order: converted to a contiguous work buffer, factored, written back via `clone_to_mut()` at the entry; memory in the caller's buffer holds the factor after the call (`L1/blas_impl/cholesky.rs:12-17,39-47`; CUDA `:49-57`). The module doc's "goes through `overwritable_convert` once" (`:12`) is slightly imprecise: code calls `overwritable_convert_with_order(a, order)` (`:39`) and then per-slice `ref_impl_cholesky_f` (`:42-46`).
- **Other triangle: always zeroed on success**, for read-only, owned, and mutable inputs, and on all devices (`L1/ref_impl_blas.rs:28-31`; CUDA `linalg/ref_impl_blas.rs` twin; Faer fresh zeroed buffer `L1/faer_impl/cholesky.rs:22-26,61-63`). This holds for complex matrices too.
- A failed slice on CPU leaves partial `POTRF` output in the destination buffer and returns `Err`; `triu`/`tril` does not run on the error path, so the other triangle of that failed slice is not cleaned [code-derived; not directly tested]. On CUDA/HIP default policy the failed slice is NaN-filled everywhere and then cleaned (since `cholesky` always cleans), and the call returns `Ok`; under `linalg_check_info` it returns `Err` before cleaning (`CUDA/linalg/func_impl/cholesky.rs:52-58`; `ENTRY/test_linalg_entries.rs:71-127,129-159`).
- No rollback across slices (§1.4). Faer's owned `Tensor` input is consumed but not written; the output is fresh (`L1/faer_impl/cholesky.rs:21-27,72-120`).

### 2.3 Shapes, rank, batch, layout, output dtype

- Input rank ≥ 2; matrix axes last two (RowMajor) / first two (ColMajor); the rest is batch (`L1/blas_impl/cholesky.rs:8-10`; CUDA `:19-21`; Faer `L1/faer_impl/batch.rs:38-45`). Inner two axes must be square: `"cholesky: the matrix must be square, got {m}x{n}"` (`L1/blas_impl/cholesky.rs:30-37`; CUDA `:40-47`; Faer `L1/faer_impl/cholesky.rs:19`).
- Output shape equals input shape (same batch axes and order; rank preserved). BLAS/CUDA read-only `Out = Tensor<T,B,D>`; consumed `Out = Tr`. Faer `Out = Tensor<T,DeviceFaer,D>` always.
- Batch axes are never broadcast for `cholesky`; every slot is factored independently (`L1/blas_impl/cholesky.rs:42-46`; Faer loop equivalent). Batch of dim 0 → empty result.
- Layout: fresh outputs are contiguous in the device's default order; in-place outputs keep the caller's layout and strides (strided/padded in-place tested for strided subviews at `SHARED/func_f64/cholesky.rs:74-96`; padding untouched).
- Dtype: output dtype = input dtype `T`; no mixed precision. Output for real input is real; for complex input is complex. Diagonal of the factor is real for Hermitian input; imaginary parts of the input diagonal are not validated (LAPACK `CPOTRF`/`ZPOTRF` use `REAL(A(j,j))`; see §2.7).
- `N == 0` slices and empty batches synthesize empty outputs without a driver call (`BT/lapack_solve/potrf.rs:51-53`; CUDA `CUDA/linalg/lapack_solve/potrf.rs:85-89`; zero-size tested through the sibling `cho_factor` tests `SHARED/func_f64/cho_factor.rs:358-398`; direct `cholesky` zero-size has no shared test).

### 2.4 Order-dependent defaults

- `uplo=None`: `RowMajor` → `Lower`; `ColMajor` → `Upper` (`L1/ref_impl_blas.rs:22-25`; CUDA `CUDA/linalg/ref_impl_blas.rs` twin; Faer `L1/faer_impl/cholesky.rs:40-43`; `POTRF` builder repeats the same default at `BT/lapack_solve/potrf.rs:38-41`). The default is resolved from `a.device().default_order()` at call time, so `set_default_order` changes it.
- The flag is not returned (unlike `cho_factor`); callers who need the triangle must pass it or know the device order.
- RowMajor default (`Lower`) matches NumPy `cholesky` and Array API `cholesky` (`upper=False`), and is the opposite of SciPy `cholesky`/`cho_factor` default (`lower=False`, upper). ColMajor default (`Upper`) matches SciPy's default.
- `uplo` is the only option; no `hermitian` flag (input is always assumed Hermitian).

### 2.5 Panics and errors (exact variants, messages, lines)

- Rank < 2: `InvalidLayout`, `"linalg: expected at least 2 dimensions, got {ndim}"` (`L1/stack.rs:21`; Faer `L1/faer_impl/batch.rs:40`).
- Non-square: `InvalidLayout`, `"cholesky: the matrix must be square, got {m}x{n}"` (`L1/blas_impl/cholesky.rs:30-37`; CUDA `CUDA/linalg/func_impl/cholesky.rs:40-47`; Faer `L1/faer_impl/cholesky.rs:19`).
- Non-positive-definite, CPU BLAS: `InvalidValue`, `"Lapack POTRF (info = i)"` (`BT/lapack_solve/potrf.rs:65`; mapping `BT/util/util_error.rs:15-33`). `info = i` is the order of the leading minor that is not positive definite (LAPACK `DPOTRF` definition, `~/Git-Others/lapack/SRC/dpotrf.f:87-92`). Illegal internal argument → `InvalidValue` with "illegal argument"; workspace failure → `MemoryError` (`BT/util/util_error.rs:15-33`).
- Non-positive-definite, Faer: `FaerError`, `"Faer cholesky error: {e}"` (`L1/faer_impl/cholesky.rs:51`). All `LltError` variants are mapped here; rank/square are pre-checked. No tracked test exercises this path (§10).
- CUDA/HIP: `POTRF` builder uses `InfoSlot` routine `"Lapack POTRF"`, `InfoRule::AnyNonzero` (`CUDA/linalg/lapack_solve/potrf.rs:84-94`). Default policy: failed slice NaN-filled, first failure recorded in the stream poison slot, call returns `Ok` with the poisoned buffer (`CUDA/linalg/info.rs:78-107`; tests `ENTRY/test_linalg_entries.rs:71-127,199-240,241-267`). With `linalg_check_info`: `InvalidValue`, message `"{backend} linalg: Lapack POTRF failed at slice {i} (info = {v})"` (`CUDA/linalg/info.rs:86-91`; `ENTRY/test_linalg_entries.rs:129-159`); no poison record under this flag; cleaning does not run on the failed slice.
- Panic anchors `cholesky` / `cholesky_f`: non-`_f` panics with `RSTSR Error: ...` on any of the above (`L1/traits_def.rs:77-86`; `rstsr-common/src/error.rs:105-125`).

### 2.6 Device support, features, caller-visible exceptions

- Faer (`DeviceFaer`): supported; fresh output only; `FaerError` for non-PD; no `TensorMut` form; no `col_major`-specific difference beyond the default triangle rule and axis conventions (`L1/faer_impl/cholesky.rs:9-65,72-120`).
- CPU BLAS (OpenBLAS, MKL, BLIS, AOCL, KML, Accelerate): supported; identical shared implementation; `InvalidValue` for non-PD; in-place/write-back and zeroed other triangle. Each crate's `linalg` feature must be on.
- CUDA/HIP: supported; the failure-policy exception above (default `Ok`+NaN+poison vs `linalg_check_info` error); no HIP non-finite guard applies to POTRF.
- Feature gating: facade `linalg` plus `faer` (for Faer) or a CPU BLAS/CUDA/HIP feature (see §1.2). `cholesky` is the only family here callable on the default `DeviceFaer`; it is still not reachable with the facade's default feature set because `linalg` is off.
- Caller-visible difference to document prominently: CPU/`DeviceFaer` users see an error for a non-PD matrix, while CUDA/HIP default-policy users get `Ok` with NaN in the failed slice and must query `poisoned_f(&device)` or enable `linalg_check_info`. `cholesky` returns a plain tensor with no status channel.

### 2.7 Numerical conventions

- CPU: LAPACK `?POTRF` via the `POTRF` builder (`L1/ref_impl_blas.rs:26`; `BT/lapack_solve/potrf.rs:34-72`; drivers `spotrf_`/`dpotrf_`/`cpotrf_`/`zpotrf_` at `BT/driver_impl/lapack/solve/potrf.rs:9-12,62-78`). A c-prefer input is factored through a transposed view with the triangle flipped (`BT/lapack_solve/potrf.rs:55-64`); row-major inputs are bridged by the LAPACKE-style wrapper. Only the `uplo` triangle of the input is referenced (LAPACK `DPOTRF`, `~/Git-Others/lapack/SRC/dpotrf.f:66-73`; complex `CPOTRF`, `SRC/cpotrf.f:66-73`).
- CUDA/HIP: cuSOLVER/hipSOLVER `potrf`; CUDA uses the generic `cusolverDnXpotrf` entry (`CUDA/driver_impl/cusolver/solve/xpotrf.rs:12-20,55`); row-major packing handled at the driver tier.
- Faer: `Llt::new` with `Side::Lower`/`Side::Upper` (`L1/faer_impl/cholesky.rs:51`); faer copies the requested triangle of `A` (for `Upper`, the lower triangle of `A.adjoint()`, i.e. conjugated `A`'s upper triangle) and returns `L` with zero strict upper; RSTSR returns `L` for `Lower` and `L.adjoint()` for `Upper` (`faer-0.24.4/src/linalg/solvers.rs:768-816`; `L1/faer_impl/cholesky.rs:51-57`).
- Convention: `Lower` produces `L` with `A = L Lᴴ`; `Upper` produces `U = Lᴴ` with `A = Uᴴ U` (`LAPACK DPOTRF`/`CPOTRF` docs; RSTSR `Upper` returns `L.adjoint()`). The output's non-called triangle is zeroed by RSTSR (Faer zeroed from allocation; BLAS/CUDA by `triu`/`tril`).
- Complex Hermitian input: only the selected triangle is read; diagonal imaginary parts are not checked. LAPACK `CPOTRF`/`ZPOTRF` use the real part of the diagonal (`SRC/cpotrf2.f:171`). No Hermitian symmetry check is performed beyond that; the caller must supply a Hermitian matrix.
- No pivoting, no condition estimate, no scaling; failure is exact leading-minor non-PD detection (`info > 0`).
- Zero-size: no driver call (`BT/lapack_solve/potrf.rs:51-53`); output empty.
- NaN/Inf inputs are not guarded on CPU/CUDA; they flow to the vendor routine (which may return `info > 0` or a NaN-containing "success"). HIP has no POTRF guard either.

### 2.8 NumPy / SciPy / Array API / LAPACK counterparts (with provable differences)

- **NumPy 2.5.2** `numpy.linalg.cholesky(a, /, *, upper=False)` (`~/Git-Others/numpy/numpy/linalg/_linalg.py:790-857`): default lower; `(..., M, M)` → `(..., M, M)`; `_assert_stacked_square`; only one triangle referenced; `LinAlgError` on non-PD. Provable differences: no `FlagUpLo` type (bool `upper`); no separate mutable/in-place form; NumPy has no `cho_factor`/`cho_solve`/`ldl`/`solve_symmetric`; RSTSR broadcast/order conventions and error variants differ; NumPy's `LinAlgError` corresponds to CPU `InvalidValue` / Faer `FaerError` / memory-device default `Ok`+poison (not equivalent).
- **SciPy** `cholesky(a, lower=False, overwrite_a=False, check_finite=True)` (`~/Git-Others/scipy/scipy/linalg/_decomp_cholesky.py:68-135`, helper `_cholesky` `:29-66`): default **upper**; only selected half referenced; always `clean=True` (other triangle zeroed; `:131`); `LinAlgError` on non-PD; batch `(...,M,M)`; `overwrite_a` hint. Provable differences: default triangle (row-major RSTSR = lower, SciPy = upper); RSTSR has no `overwrite_a`/`check_finite`; RSTSR uses `FlagUpLo`; RSTSR's default order can be ColMajor; failure policy differs on memory devices; SciPy's `overwrite_a=True` may leave input side effects, RSTSR's mutability selects in-place explicitly.
- **Array API 2025.12 extension** `linalg.cholesky(x, /, *, upper=False)` (`~/Git-Others/array-api/spec/2025.12/extensions/linear_algebra_functions.rst:30,94`; stub `src/array_api_stubs/_2025_12/linalg.py:34`): default lower; `(..., M, M)`; extension, not core standard; no `cho_factor` etc. Provable differences: same as NumPy (bool vs `FlagUpLo`; no in-place/mutability).
- **LAPACK** `DPOTRF`/`SPOTRF`/`CPOTRF`/`ZPOTRF` (`~/Git-Others/lapack/SRC/dpotrf.f`, `cpotrf.f`): forms `A = Uᵀ U` or `L Lᵀ` (`dpotrf.f:41-42`); only named triangle referenced (`:66-73`); `info > 0` leading minor not PD (`:87-92`); complex routines use the real diagonal (`cpotrf2.f:171`). RSTSR exposes this same routine (CPU) and returns the factor with the other triangle cleaned; error variant mapping is RSTSR-specific.

### 2.9 Existing tests (names and what they assert)

- Shared CPU/CUDA/HIP bodies, f64 (`SHARED/func_f64/cholesky.rs`):
  - `test_cholesky` (`:4`): default (RowMajor Lower) fingerprint `43.21904478556176`; `Upper` fingerprint `-25.925655124816647`; `cholesky((b.view_mut(), Upper))` overwrites `b` with the Upper factor (fingerprint check).
  - `test_cholesky_submatrix` (`:22`): 3×3 trailing subview `b.i((1..3, 1..3))` produces the expected factor fingerprint.
  - `test_cholesky_nd` (`:33`): row-major 3-slot stack; per-slot parity with 2-D call; `L Lᵀ = A` for each slot; `cholesky(a.view_mut())` overwrites all slots in place.
  - `test_cholesky_nd_submatrix_inplace` (`:74`): in-place factor of a strided `(3,3)` subview of each `[5,5]` slot; asserts the factor written back inside the view and marker values outside untouched.
- Shared c64 (`SHARED/func_c64/cholesky.rs`): `test_cholesky` (`:4`) default and Upper complex fingerprints, plus `cholesky((b.view_mut(), Upper))` overwriting `b`; no batch or submatrix tests.
- Faer: `rstsr-linalg-traits/tests/test_faer_func/func_f64.rs:12` (`test_cholesky`: default and Upper fingerprints), `:26` (`test_cholesky_submatrix`: fingerprint); `func_c64.rs:24` (`test_cholesky`: default/Upper complex fingerprints). No Faer batch, in-place, error, or zero-size test.
- CUDA/HIP shared copies: symlinked into `crates-device/rstsr-cuda/tests/linalg_func/func_f64/cholesky.rs` and `.../func_c64/cholesky.rs`, and via HIP's symlink tree; CUDA f64 module includes `cholesky` (`CUDA/tests/linalg_func/func_f64/mod.rs:25`); HIP f64/c64 include it (`HIP/tests/linalg_func/func_f64/mod.rs:25`; `func_c64/mod.rs:30`).
- Device entry tests: `ENTRY/test_linalg_entries.rs` `entries_record_the_first_failed_slice` (`:71`) covers both `cho_factor` and `cholesky` failure/poison; `check_info_flag_raises_through_the_entries` (`:129`) covers `cholesky_f`; `entries_serve_f32_and_c32` (`:161`), `failed_f32_and_c32_slices_are_nan_in_both_components` (`:199`), `non_pd_c64_default_policy_and_flag` (`:241`), `entries_own_what_the_cpu_result_owns` (`:457`; cholesky immutable = one fresh buffer, mutable = in place); `empty_systems_take_the_early_returns` (`:1417`). HIP has a mirror `ENTRY` file with the same names/lines (`HIP/tests/entry_develop/test_linalg_entries.rs:71`, etc.).
- Not tested: Faer non-PD/rank/zero-size, CPU ColMajor default triangle for `cholesky` (row-major-only shared tests; CUDA entry tests iterate both orders for `cho_factor`/`cholesky`), direct `cholesky` zero-size on CPU/Faer, and mutable `cholesky` failure-buffer content.

### 2.10 Uncertainties

- No runtime verification; exact `POTRF` `info` values depend on the library/algorithm. `info = i` semantics are from LAPACK; CUDA/HIP `cusolverDnXpotrf` is expected to follow the same definition.
- Faulty-slice cleanup behavior on CPU is code-derived (no clean on error); tests do not pin the failed-slice buffer contents for `cholesky` or mutable `cho_factor`.
- Whether `FaerError`'s message text is stable across faer versions is not verified; docs should not promise the exact wrapped `LltError` wording.
- The exact default triangle for a ColMajor `DeviceFaer` is code-derived only (`L1/faer_impl/cholesky.rs:40-43`); no tracked ColMajor Faer test exists.
- Faer c32/f32 `cholesky` is permitted by bounds but untested; docs should avoid claiming tested support for those dtypes.

## 3. `cho_factor`

### 3.1 Accepted call forms

- CPU BLAS (`L1/blas_impl/cho_factor.rs:87-169`; CUDA twin `:93-180`); forms are methods on the input device; no `overwrite_a`/`check_finite`.
  - Raw: `(a, Option<FlagUpLo>)` for `a` ∈ `&TensorAny`, `TensorView` (read-only block `:87-105`; CUDA `:93-107`) or `TensorMut`, `Tensor` (consumed block `:111-130`; CUDA `:116-131`).
  - Explicit flag: `(a, FlagUpLo)` for all four kinds (`:136-149`; CUDA `:139-151`).
  - Bare `cho_factor(a)` for all four kinds, forwarding to `(a, None)` (`:151-169`; CUDA `:153-170`).
  - Output: read-only → `ChoFactorResult<Tensor<T,B,D>>` (`:98`); consumed → `ChoFactorResult<Tr>` (`:122`); CUDA analogous (`:98,121`).
- Faer: no implementation.
- Semantic variants: default vs explicit triangle; read-only (fresh, cleaned) vs owned/mutable (in-place/write-back, other triangle retained); single vs stacked by rank. Rust variants: four operand kinds and two output families (`Tensor<T,B,D>` vs `Tr`), plus the `ChoFactorResult` wrapper (converts to/from `(C, FlagUpLo)`).
- `cho_factor` returns the flag actually used (`FlagUpLo`), unlike `cholesky`; the result type is `ChoFactorResult<C> { c, uplo }`, with public fields and two-way tuple conversion (`L1/traits_def.rs:827-842`).

### 3.2 Ownership, scratch, write-back

- Read-only `a` (`&TensorAny`/`TensorView`): `clean = a.is_ref()` is `true`; factored into a fresh device-order buffer; the other triangle is zeroed after `POTRF` (`L1/blas_impl/cho_factor.rs:55-57,69-82`; `L1/ref_impl_blas.rs:44-64`).
- Owned/mutable in device order: `clean = false`; factored in place (strided/padded in-order acceptable); the original buffer becomes `c`; the other triangle retains the input's values on success (`L1/blas_impl/cho_factor.rs:55-57,69-82`; tests `SHARED/func_f64/cho_factor.rs:156-239`). `Tensor`/`TensorMut` are returned inside `ChoFactorResult`.
- Owned/mutable off-order: copied to a contiguous work buffer, factored, and written back via `clone_to_mut()` at the entry (`L1/blas_impl/cho_factor.rs:69-82`); other triangle retains input values; the returned `c` is the caller's buffer (`SHARED/func_f64/cho_factor.rs:222-232`).
- Consumed owned `Tensor` is destroyed/overwritten in the device order (or written back if off-order); the result's `c` aliases it. Read-only `TensorView` of a caller-owned buffer leaves the caller's buffer untouched.
- Failure behavior: CPU returns `Err` from POTRF; the destination may contain a partial factor (`clean` does not run on the error path for the failing slice) [code-derived; not directly tested]. CUDA/HIP default policy: the failed slice is NaN-filled across both triangles; `cho_factor`'s reference impl applies `clean` for read-only inputs, so a read-only failed slice ends with zero other triangle and NaN called triangle (tested `ENTRY/test_linalg_entries.rs:71-127`), while a mutable/owned failed slice is NaN in both triangles [code-derived; not directly tested]. Under `linalg_check_info`, the call raises before cleaning.
- Other triangle on success: read-only → zero; owned/mutable (in-place or off-order write-back) → unchanged input values. This is the contract of `ChoFactorResult` and the module docs (`L1/blas_impl/cho_factor.rs:17-23`; CUDA `:19-25`).

### 3.3 Shapes, rank, batch, layout, output dtype

- Input rank ≥ 2; matrix axes last two (RowMajor)/first two (ColMajor); rest batch; inner axes square, else `InvalidLayout` `"cho_factor: the matrix must be square, got {m}x{n}"` (`L1/blas_impl/cho_factor.rs:58-67`; CUDA `:64-73`).
- Output `c` has the same shape as `a` (same rank and batch axes, order-aware: `(..., N, N)` RowMajor or `(N, N, ...)` ColMajor). `ChoFactorResult.uplo` is the resolved `FlagUpLo` (explicit or device-order default). Output dtype = input dtype `T`.
- Fresh read-only `c` is contiguous in device order; owned/mutable `c` keeps the caller's layout/strides. Padded/strided in-place writes only the logical view; padding untouched (`SHARED/func_f64/cho_factor.rs:156-239`).
- Batch slots are independent; no batch broadcasting. Empty batch and `N=0` return empty factors and preserve the flag (`SHARED/func_f64/cho_factor.rs:358-398`; `BT/lapack_solve/potrf.rs:51-53`).
- Dtype bounds: CPU `T: BlasFloat` (`L1/blas_impl/cho_factor.rs:46`); CUDA `CudaBlasFloat + CusolverScalar` (`CUDA/linalg/func_impl/cho_factor.rs:50-52`); Faer none.

### 3.4 Order-dependent defaults

- `uplo=None`: RowMajor → `Lower`, ColMajor → `Upper` (`L1/blas_impl/cho_factor.rs:51-54`; CUDA `:56-59`); resolved flag is returned in `ChoFactorResult.uplo`. `cho_factor(a).c` and `cholesky(a)` carry the same triangle on one device (module doc `:11-13`).
- Non-called triangle cleaning depends on mutability, not on order: read-only → zero; owned/mutable → input retained (module doc `:17-19`). Order affects only the default triangle and the axis convention.
- RowMajor default (`Lower`) is the opposite of SciPy `cho_factor(..., lower=False)` default; ColMajor default matches SciPy.

### 3.5 Panics and errors (exact variants, messages, lines)

- Rank < 2: `InvalidLayout` `"linalg: expected at least 2 dimensions, got {ndim}"` (`L1/stack.rs:21`).
- Non-square: `InvalidLayout` `"cho_factor: the matrix must be square, got {m}x{n}"` (`L1/blas_impl/cho_factor.rs:60-67`; CUDA `:66-73`).
- Non-PD CPU BLAS: `InvalidValue` `"Lapack POTRF (info = i)"` (`BT/lapack_solve/potrf.rs:65`); the same `map_lapack_info` rules for internal/workspace failures (`BT/util/util_error.rs:15-33`). Module doc `:25-26` states this for the CPU entry.
- CUDA/HIP: routine `"Lapack POTRF"`, `AnyNonzero`; default NaN-fill + poison record and `Ok`; under `linalg_check_info` `InvalidValue` `"{backend} linalg: Lapack POTRF failed at slice {i} (info = {v})"` (`CUDA/linalg/lapack_solve/potrf.rs:84-94`; `CUDA/linalg/info.rs:78-107`; `ENTRY/test_linalg_entries.rs:71-159,241-267`). The failed slice index is the stack slot (`with_slice_index` at `CUDA/linalg/func_impl/cho_factor.rs:80`).
- No `FaerError` path (no Faer impl).
- Panic anchor `cho_factor` panics with `RSTSR Error: ...` on any `_f` error (`L1/traits_def.rs:77-86`; `rstsr-common/src/error.rs:105-125`).

### 3.6 Device support, features, caller-visible exceptions

- CPU BLAS (6): supported; clean/retain distinction; in-place/write-back. CUDA/HIP: supported; default failure policy and flag; HIP has no nonfinite guard on POTRF.
- Faer: **not available**; compile-time trait error (not runtime `UnImplemented`).
- Feature gating: `linalg` + a CPU BLAS/CUDA/HIP feature; not on default `DeviceFaer` (§1.2).
- Caller-visible exception: on memory devices the default policy returns `Ok` for a non-PD slice; use `linalg_check_info` (device flags) to get `InvalidValue`, or query the stream poison record. CPU/Faer-equivalent behavior is error-on-failure only on CPU (and Faer is unavailable).
- `ChoFactorResult` carries `uplo` and `c`; converting to `(c, uplo)` is infallible; the type is device-agnostic (`L1/traits_def.rs:827-842`).

### 3.7 Numerical conventions

- CPU/CUDA/HIP: `?POTRF` / cuSOLVER `potrf`; same routine and triangle conventions as `cholesky` (§2.7). The factor sits in the `uplo` triangle; `Lower` gives `A = L Lᴴ`, `Upper` gives `A = Uᴴ U`.
- The other triangle is **not used** for the factorization; on success it is zero (read-only) or input/poison values (owned/mutable). `cho_solve` reads only the `uplo` triangle, so arbitrary other-triangle content is allowed for solving (`SHARED/func_f64/cho_solve.rs:125-191`).
- Complex Hermitian: only the `uplo` triangle is referenced; the imaginary part of the diagonal is not validated and LAPACK uses its real part (`~/Git-Others/lapack/SRC/cpotrf2.f:171`). No Hermitian symmetry check.
- Failure detection: `info > 0` when a leading minor is not positive definite; no pivoting, no scaling, no condition estimate.
- No finite check; NaN/Inf may propagate or appear as an `info > 0` failure depending on the library.

### 3.8 NumPy / SciPy / Array API / LAPACK counterparts

- **NumPy / Array API**: no `cho_factor` equivalent (only `cholesky`). SciPy-specific packing is absent.
- **SciPy** `cho_factor(a, lower=False, overwrite_a=False, check_finite=True)` returns `(c, lower)` (`~/Git-Others/scipy/scipy/linalg/_decomp_cholesky.py:137-227`; batch shapes `(...,M,M)`; default upper):
  - Current SciPy (pinned `dcd143708c`, post-`v1.18.1`; also `v1.18.0`/`v1.18.1`): with `overwrite_a=False`, the output is zero-initialized and only the selected triangle is copied, so the other triangle is **zero**; with `overwrite_a=True`, the output aliases the input and the other triangle may contain random data; the docstring states this explicitly (`_decomp_cholesky.py:144-149`; C++ allocation `PyArray_ZEROS` at `scipy/linalg/src/batched_linalg/_batched_linalg_module.cpp:857-865`; triangle copy at `_linalg_cholesky.hpp:82-111`). Both current and `v1.17.0` `cho_factor` still pass `clean=False` (`_decomp_cholesky.py:223-226`; `git show v1.17.0:scipy/linalg/_decomp_cholesky.py`, line 183), but in `v1.17.0` the wrapper left the other triangle random and the docstring warned about it (lines 115-155); the zero-initialization came with the `v1.18.0` C++ batching change.
  - Therefore RSTSR's read-only → zero / owned-mutable → keeps input matches SciPy ≥ 1.18.0's `overwrite_a=False` vs `overwrite_a=True` behavior; RSTSR is stricter than SciPy's "may contain random data" because it guarantees the original values are kept. **The parenthetical "(the SciPy default)" in `ChoFactorResult` and the module docs is accurate for current SciPy; it is version-sensitive (≥ 1.18).** This corrects any earlier note flagging it as an error.
  - Other provable differences: default triangle (RowMajor RSTSR lower vs SciPy upper; ColMajor RSTSR upper matches SciPy); RSTSR has no `overwrite_a` hint (mutability selects); no `check_finite`; `FlagUpLo` vs bool; RSTSR returns a struct, SciPy a tuple (conversion provided); RSTSR error variants are its own; SciPy's `LinAlgError` maps to CPU `InvalidValue`/memory-device poison or flag; off-order mutable write-back and batch/stack order conventions are RSTSR-specific.
- **LAPACK**: `DPOTRF`/`CPOTRF` etc. (as for `cholesky`); SciPy's `cho_factor` is `?POTRF` with optional cleaning; RSTSR's `cho_factor` performs the same factorization but exposes the mutability-based cleaning contract.

### 3.9 Existing tests (names and what they assert)

- Shared f64 (`SHARED/func_f64/cho_factor.rs`):
  - `test_cho_factor` (`:87`): default Lower fingerprint `43.21904478556176` and Upper `-25.925655124816647`; other triangle all zero; reconstruction `L Lᵀ = A` / `Uᵀ U = A`.
  - `test_cho_factor_docstring` (`:114`): SciPy 4×4 example; checks `c` and the `cho_solve` result `[-0.01749271, 0.11953353, 0.01166181, 0.1574344]`.
  - `test_cho_factor_relations` (`:156`): both device orders and both triangles; read-only cleaned vs owned/mutable retains other triangle; pointer identity/in-place; off-order write-back; padded in-order write-back with padding untouched.
  - `test_cho_factor_nd` (`:245`): batch parity, default flag, `cho_factor(a).c` equivalent to `cholesky(a)`.
  - `test_cho_factor_overloads` (`:314`): view/`&`/owned/`view_mut`, `(a, None)`, tuple conversion to `(c, uplo)`, fallible form.
  - `test_cho_factor_errors_zero` (`:358`): 1-D and non-square errors; non-PD `info = 2` on `raising_device`; zero-size `[0,0]` returns the flag and empty batch.
- Shared c64 (`SHARED/func_c64/cho_factor.rs`): `test_cho_factor` (`:80`), `test_cho_factor_relations` (`:113`), `test_cho_factor_nd` (`:191`), `test_cho_factor_overloads` (`:260`), `test_cho_factor_errors_zero` (`:295`); no docstring test.
- Shared bodies are symlinked into CUDA and HIP test modules; all six CPU BLAS crates also compile them. CUDA f64/c64 include `cho_factor`; HIP f64/c64 include it.
- CUDA/HIP entry tests: `ENTRY/test_linalg_entries.rs` — `entries_record_the_first_failed_slice` (`:71`; default policy, poison record `routine="Lapack POTRF"`, slice/info, read-only other triangle zero), `check_info_flag_raises_through_the_entries` (`:129`; message contains "info = 2"/"slice 2"), `entries_serve_f32_and_c32` (`:161`), `failed_f32_and_c32_slices_are_nan_in_both_components` (`:199`), `non_pd_c64_default_policy_and_flag` (`:241`), `entries_own_what_the_cpu_result_owns` (`:457`). HIP mirror has the same tests.
- Not tested: Faer (no impl), CPU `cho_factor` ColMajor default/c64 batch edge beyond shared coverage, mutable failed-slice other-triangle content, and a direct `cho_factor` `DeviceMismatch` path.

### 3.10 Uncertainties

- No runtime verification of CUDA/HIP poison/kernel behavior beyond the existing shared/entry tests; exact `info` values for vendor POTRF are assumed LAPACK-compatible.
- SciPy version boundary for the "SciPy default" statement: verified `v1.17.0` vs `v1.18.0`; if the writer names a version, use "SciPy ≥ 1.18" (or "SciPy 1.18+").
- `clean` on CPU failure is inferred from the absence of cleanup after `POTRF::run` errors; no test pins the destination buffer of a failed mutable `cho_factor`.
- CUDA mutable failed-slice other-triangle NaN fill is inferred from `poison_and_mark` filling the full 2-D slice and `clean=false`; tests cover only the read-only case.
- No `check_finite` behavior exists; NaN/Inf handling is library-dependent and untested for `cho_factor` (HIP has no guard for POTRF).
- `ChoFactorResult`'s tuple conversions are infallible and lossless (`L1/traits_def.rs:832-842`); no uncertainty there.

## 4. `cho_solve`

### 4.1 Accepted call forms

- CPU BLAS (`L1/blas_impl/cho_solve.rs:87-182`; CUDA twin `:91-185`):
  - Flat: `cho_solve((c, uplo, b))` with `uplo: FlagUpLo` (`L1/blas_impl/cho_solve.rs:89-141`; CUDA `:91-145`).
  - Nested SciPy-like: `cho_solve(((c, uplo), b))` (`:147-160`; CUDA `:147-162`).
  - Factor-result forms: `cho_solve((ChoFactorResult<TrC>, TrB))` and `cho_solve((&ChoFactorResult<TrC>, TrB))` (`:162-182`; CUDA `:164-185`).
  - `TrC` (factor): `&TensorAny`, `TensorView`, `Tensor` for read-only `b`; additionally `TensorMut` for consumed `b` (`:89-141`; CUDA `:91-145`).
  - `TrB` (rhs): `&TensorAny`, `TensorView` → fresh `Tensor<T,B,IxD>` (`:89-110`; CUDA `:91-115`); `TensorMut`, `Tensor` → `Out = TrB` (`:116-141`; CUDA `:117-145`).
- Faer: no implementation.
- Semantic variants: explicit triangle vs carried by `ChoFactorResult`; factor read-only (always) vs rhs read-only/consumed; vector vs matrix rhs; 2-D vs stacked; broadcast vs in-place. Rust variants: many `TrC`/`TrB` combinations as above, plus the result wrappers; `b` read-only yields dynamic-rank `IxD` output; consumed `b` keeps `TrB`.
- No bare `(c, b)` form: the uplo must be supplied explicitly or via `ChoFactorResult` / the nested `(c, uplo)` tuple.

### 4.2 Ownership, scratch, write-back

- `c` (factor) is **never written**, even when passed as `TensorMut` or owned `Tensor` (`L1/blas_impl/cho_solve.rs:26-29,89-141`; `L1/ref_impl_blas.rs:72-104`; tests with dirty other triangle `SHARED/func_f64/cho_solve.rs:125-191`). Only the `uplo` triangle is read (`SHARED/func_f64/cho_solve.rs:178-190`).
- Read-only `b`: fresh `IxD` solution allocated in device order, rhs broadcast into it, solved in place in that buffer; original `b` untouched (`L1/stack.rs:333-349`). Output shape is the broadcast shape of factor and rhs batches, not necessarily `b`'s shape.
- Consumed `b`: `overwritable_convert_with_order`; must be in device order for literal in-place; off-order → work buffer + write-back; its batch must equal `batch_out`, else `InvalidLayout "solve: in-place solve cannot grow b's batch to the broadcast shape; pass an immutable b"` (`L1/stack.rs:351-360`). On success the returned handle is `b` (same buffer, padding untouched in the padded in-place case).
- Zero-size: if `b`'s 2-D slice has 0 rows or 0 columns, `ref_impl_cho_solve_f` returns `overwritable_convert(b)` without a TRSM (`L1/ref_impl_blas.rs:87-89`; CUDA `:115-117`); N=0/K=0 tested in `SHARED/func_f64/cho_solve.rs:540-563`.
- Device mismatch is checked in both `solve_stack_f` (`L1/stack.rs:327`, message `"solve: a and b are on different devices"`) and `ref_impl_cho_solve_f` (`L1/ref_impl_blas.rs:82-86`, `"cho_solve: the factor and b are on different devices"`; CUDA `:110-114`).

### 4.3 Shapes, rank, batch, layout, output dtype

- Factor `c` rank ≥ 2 and square; precheck messages `"cho_solve: the factor must be at least 2-D, got {n}-D"` and `"cho_solve: the factor must be square, got {m}x{n}"` (`L1/blas_impl/cho_solve.rs:65-79`). Matrix axes last two (RowMajor)/first two (ColMajor); batch axes rest.
- RHS `b` shape rules: rank = `rank(c)` (matrix form, inner `(N,K)`) or `rank(c)-1` (vector form, inner `(N,)`); inner row must equal `N`; batch axes broadcast (`L1/stack.rs:148-167,195-212`). This is the rank-relative rule of §1.5, **not** SciPy's core-rank rule.
- Output: `batch_out ++ [N,K]` or `batch_out ++ [N]` per order; read-only `b` output is `IxD`; consumed `b` output is `TrB` and its batch already equals `batch_out`. Vector form output has one fewer axis than matrix form.
- Example (RowMajor): `c` shape `(B,N,N)`; `b` shape `(B,N)` → vector form (batch `(B,)`, one vector per factor); `b` shape `(B,N,K)` → matrix form. With `c` `(B,N,N)`, a rank-2 `b=(X,N)` is the vector form with batch `(X,)` (broadcasts against `(B,)` when X==B, X==1 or B==1); to share one `(N,K)` matrix across `B`, pass `b=(1,N,K)`. Under ColMajor, `c` `(N,N,B)`; `b=(N,K,1)` shares one matrix, and rank-2 `b=(N,K)` is a batch of K vectors (batch `(K,)`).
- Layout: fresh read-only output contiguous in device order; consumed in-place retains caller layout; off-order consumed gets work-buffer + write-back. Padded `b` padding untouched (`SHARED/func_f64/cho_solve.rs:347-410`). Factor in either storage order is accepted and solved without copying (`L1/ref_impl_blas.rs:2200-2239`); off-order factor solves bit-equal to the in-order call (`SHARED/func_f64/cho_solve.rs:193-239`).
- Dtype: output dtype = input dtype `T`; real or complex (f32/f64/c32/c64). `c` and `b` must have the same `T` and device (compile-time/`DeviceMismatch`).
- Batching: factor and rhs batches broadcast; per-slot parity with 2-D calls tested (`SHARED/func_f64/cho_solve.rs:241-345`).

### 4.4 Order-dependent defaults

- No order-dependent semantic default: `uplo` is required (explicit or from `ChoFactorResult`; the latter's default came from `cho_factor`'s device order, RowMajor→Lower/ColMajor→Upper). The factor's default triangle thus matches `cho_factor` on the same device.
- Storage-order handling: only the device's order affects which layouts are in-place vs work-buffer; results are bit-equal across factor storage orders (tested). Row-major `(...,N,K)`/`(...,N)` and column-major `(N,K,...)`/`(N,...)` output shapes follow `order`; `b`'s rank rule is order-independent.
- When `cho_solve` receives a `ChoFactorResult` from `cho_factor`, its `uplo` is the resolved one (e.g. `Lower` on RowMajor, `Upper` on ColMajor); callers do not need to know the default if they use that form.

### 4.5 Panics and errors (exact variants, messages, lines)

- Factor rank < 2: `InvalidLayout` `"cho_solve: the factor must be at least 2-D, got {n}-D"` (`L1/blas_impl/cho_solve.rs:65-70`; CUDA `:68-73`).
- Factor non-square: `InvalidLayout` `"cho_solve: the factor must be square, got {m}x{n}"` (`:72-79`; CUDA `:75-80`).
- RHS rank not `{rank(c), rank(c)-1}`: `InvalidLayout` `"{op}: b must be (..., M, K) or (..., M) for a's rank, got b of rank {nb} for a of rank {na}"` with `op="cho_solve"` (`L1/stack.rs:157-161`; CUDA `:78-80` uses the same shared `solve_plan`).
- RHS row mismatch: `InvalidLayout` `"cho_solve: b's row dimension must match a, got {r} vs {m}"` (`L1/stack.rs:164`).
- Batch broadcast failure: `InvalidLayout` `"Broadcasting failed."` (`rstsr-common/src/layout/broadcast.rs:70`; via `L1/stack.rs:210`).
- Mutable `b` cannot grow: `InvalidLayout` `"solve: in-place solve cannot grow b's batch to the broadcast shape; pass an immutable b"` (`L1/stack.rs:355-360`).
- Device mismatch: `DeviceMismatch`; messages as in §4.2 (`L1/ref_impl_blas.rs:82-86`; `L1/stack.rs:327`; CUDA `:110-114`). This is reachable in Rust by passing two tensor operands on distinct same-type device instances (e.g. two `DeviceOpenBLAS` handles with different default order/thread counts, or two `DeviceCuda` ordinals/flags) — the shared test comment saying it "cannot be written down" (`SHARED/func_f64/cho_solve.rs:537-538`; same in c64) is wrong; no test covers it (§10, §11).
- Singular factor: **no error**. `cho_solve` composes two BLAS `TRSM` calls (`L1/ref_impl_blas.rs:92-101`; `trsm_in_place` `:2200-2239`; CUDA `linalg/ref_impl_blas.rs:120-129`), and TRSM has no `info`. A zero/zero-ish pivot can produce Inf/NaN silently; no singularity check, no poison, no `linalg_check_info` channel. This is a provable difference from SciPy's `?POTRS`, which raises `ValueError` when `info != 0` (`~/Git-Others/scipy/scipy/linalg/_decomp_cholesky.py:316-319`).
- `c` is not validated as a triangular factor (only shape and uplo); a wrong factor or garbage in `c` yields wrong/undefined results, not an error.
- Panic anchor panics on any `_f` error (`L1/traits_def.rs:77-86`).

### 4.6 Device support, features, caller-visible exceptions

- CPU BLAS and CUDA/HIP: supported; no Faer. Feature gating `linalg` + backend (§1.2).
- No info-bearing routine → no poison/NaN policy, no `linalg_check_info` effect. (Numeric failures of TRSM are not reported.)
- HIP: `cho_solve` uses hipBLAS TRSM; no HIP-specific refusal or non-finite guard applies (those cover SYTRF/SYSV only). The routine assumes a Hermitian positive-definite factor and applies `ConjTrans` steps; a genuinely complex-symmetric (non-Hermitian) factor is not a supported `cho_solve` input. The conjugation-aware off-order rewrite (`trsm_in_place`, `L1/ref_impl_blas.rs:2200-2239`) is exact; no `hermi` flag exists for `cho_solve`.
- Compute-policy refusals are possible only if the device's BLAS3 TRSM gate cannot serve the default rules; entries expose no policy argument. (CUDA/HIP default `Effective` is served.)
- Rust-level restriction: `c` and `b` must have the same dtype and device type; mixing devices of different backend types fails to compile; same-type device mismatch is a runtime `DeviceMismatch`.

### 4.7 Numerical conventions

- Two triangular solves per slice, composed like `?POTRS`, but implemented as two BLAS `?TRSM` calls (`L1/blas_impl/cho_solve.rs:1-3`; `L1/ref_impl_blas.rs:92-101`; CUDA `linalg/ref_impl_blas.rs:120-129`; CPU driver is CBLAS `cblas_?trsm` via `TRSM` builder: `BT/blas3/trsm.rs`; `BT/driver_impl/cblas/blas3/trsm.rs:12,47`). `Lower`: `L z = b` (NoTrans), then `Lᴴ x = z` (ConjTrans); `Upper`: `Uᴴ z = b` (ConjTrans), then `U x = z` (NoTrans); `diag = NonUnit` (`L1/ref_impl_blas.rs:92-101`). For real types ConjTrans = Trans; for complex types the conjugation is real.
- Off-order factor with the conjugated step is rewritten exactly as conj → Trans solve → conj, so no transposed factor copy is needed and results are bit-equal to the in-order call (`L1/ref_impl_blas.rs:2200-2239`; test `SHARED/func_f64/cho_solve.rs:220-232`). The "other triangle is not read" property is tested by dirtying it (`SHARED/func_f64/cho_solve.rs:178-190`).
- Only the `uplo` triangle is read; `c` may be cleaned or uncleaned, or any triangular matrix with the right flag (module doc `L1/blas_impl/cho_solve.rs:33-35`; tests).
- No pivoting, no iterative refinement, no condition estimate, no `check_finite`; no scaling.
- Zero-size early return does not touch the factor (`L1/ref_impl_blas.rs:87-89`); for K=0 with a valid factor, returns empty.
- Complex Hermitian: relies on the factor having been produced with a real diagonal and conjugate symmetry in the stored triangle; the solve uses `ConjTrans`, so a Hermitian factor (e.g. from `cholesky` Upper or `cho_factor`) is solved correctly. A complex-symmetric factor times a non-Hermitian matrix is not a supported use of `cho_solve`.

### 4.8 NumPy / SciPy / Array API / LAPACK counterparts

- **NumPy / Array API**: no `cho_solve`; `numpy.linalg.solve` is general/stack-based.
- **SciPy** `cho_solve(c_and_lower, b, overwrite_b=False, check_finite=True)` (`~/Git-Others/scipy/scipy/linalg/_decomp_cholesky.py:232-280`; helper `:288-320`):
  - Accepts a `(c, lower)` 2-tuple as its first argument (the RSTSR nested form `((c, uplo), b)` packs the same way); `c` must be 2-D per slice; `b` core 1-D or 2-D; uses `_apply_over_batch(('c',2),('b','1|2'))` so core ranks are fixed and remaining batch dims broadcast (`:281-287`). Thus 2-D `b=(N,K)` next to stacked `c` is shared, and a 1-D `b=(N,)` broadcasts over the stack. RSTSR's rank-relative rule rejects or reinterprets these cases (§1.5) — a major porting difference.
  - Calls LAPACK `?POTRS` (`_linalg_solve.hpp`); `info != 0` raises `ValueError` (`:316-319`). RSTSR uses two TRSMs and has no singularity error.
  - `overwrite_b` is a hint (may copy); RSTSR uses mutability: consumed `b` is in-place only if batch/layout permit, and `TensorMut` growth raises; read-only `b` never writes.
  - SciPy has `check_finite` defaulting True; RSTSR has none.
  - SciPy supports 2-D `c` with batched `b` (e.g., `c` `(N,N)`, `b` `(B,N,K)`) by broadcasting `c` across the batch (`_apply_over_batch`); RSTSR rejects `b` with more batch axes than `rank(c)` allows (`b` rank must be ≤ `rank(c)`), so this SciPy pattern cannot be expressed directly; broadcast the factor to 3-D first or use a stacked factor.
  - SciPy `cho_solve` also supports empty arrays; RSTSR's empty handling is similar but its batch rule differs.
- **LAPACK** `DPOTRS`/`SPOTRS`/`CPOTRS`/`ZPOTRS` (`~/Git-Others/lapack/SRC/dpotrs.f`): solves `A X = B` using `A` from `DPOTRF`; only the triangle referenced; `info` nonzero if `A` has a zero diagonal (singular factor) (`dpotrs.f:93-96`). RSTSR's TRSM composition does not implement that info check.
- RSTSR additionally accepts `ChoFactorResult` and nested `(c, uplo)` forms and a `FlagUpLo`; SciPy only accepts a tuple whose second item is a bool.

### 4.9 Existing tests (names and what they assert)

- Shared f64 (`SHARED/func_f64/cho_solve.rs`):
  - `test_cho_solve` (`:78`): K=1 and K=3 matrix rhs, vector rhs; fingerprints/residuals.
  - `test_cho_solve_docstring` (`:107`): SciPy example expected solution.
  - `test_cho_solve_relations` (`:125`): factor forms; matrix vs vector rhs; nested/`ChoFactorResult`/`cholesky` forms; dirty other triangle leaves result bit-equal; default flag; oracles `solve_general`/`solve_symmetric`.
  - `test_cho_solve_situations` (`:193`): device order × factor storage order × triangle × vector/matrix; residual checks; off-order factor bit-equal to in-order.
  - `test_cho_solve_nd` (`:241`): batch broadcasts (`b` batch 1 over factor batch 3; factor batch 1 over `b` batch 3), batched vector form, per-slot parity; read-only broadcast when factor batch is larger.
  - `test_cho_solve_inplace` (`:347`): `TensorMut` and owned `b` alias same buffer; off-order write-back; padded `b` with padding untouched; pointer checks.
  - `test_cho_solve_overloads` (`:415`): all factor/rhs tuple forms, nested, `&ChoFactorResult`, fallible.
  - `test_cho_solve_errors_zero` (`:482`): error messages ("must be square", "at least 2-D", "row dimension must match", broadcast, in-place growth); zero-size N=0/K=0/empty batch.
- Shared c64 (`SHARED/func_c64/cho_solve.rs`): `test_cho_solve` (`:76`), `test_cho_solve_relations` (`:100`), `test_cho_solve_situations` (`:165`), `test_cho_solve_nd` (`:214`), `test_cho_solve_inplace` (`:317`), `test_cho_solve_overloads` (`:386`), `test_cho_solve_errors_zero` (`:438`); no docstring test.
- All shared bodies run on CPU BLAS, CUDA, and HIP (both f64/c64 include `cho_solve`, see `CUDA/tests/linalg_func/func_f64/mod.rs:24`, `func_c64/mod.rs:33`; HIP likewise).
- CUDA/HIP entry coverage: `ENTRY/test_linalg_entries.rs:161-240` (f32/c32 cholesky/cho_factor/cho_solve residuals), `entries_own_what_the_cpu_result_owns` (`:457`), `solve_entries_are_silent_on_a_singular_factor` (`:268-282`; this test is for `solve_triangular`, not `cho_solve`).
- Not tested: singular `c` (no test asserts `cho_solve` behavior with a zero-pivot factor), `DeviceMismatch`, and `cho_solve` on an explicitly non-Hermitian/malformed factor.

### 4.10 Uncertainties

- No runtime verification; TRSM singular behavior (NaN/Inf values) is inferred from BLAS semantics and not tested for `cho_solve` on any device.
- CUDA/HIP TRSM compute-policy fallback details are from the gate code; entries use default compute rules and no caller-visible policy argument.
- The `DeviceMismatch` reachability for two same-type device instances is code-derived from the `same_device` implementations (CPU BLAS order/thread attributes; CUDA flags/ordinal) and is not covered by the shared tests.
- Exact empty-batch/`K=0` output shapes with read-only `b` are covered partly by shared tests; the CUDA/HIP `empty_systems` test covers `solve_symmetric`, `det`, etc., but not every `cho_solve` empty combination.
- No `check_finite`; behavior on NaN/Inf factors/rhs is unspecified and untested.

## 5. `ldl`

### 5.1 Accepted call forms

- CPU BLAS (`L1/blas_impl/ldl.rs:93-165`; CUDA twin `:104-175`):
  - Raw: `(a, hermitian: bool, Option<FlagUpLo>)` for `a` ∈ `&TensorAny`, `TensorView`, `Tensor`, `TensorMut` (`L1/blas_impl/ldl.rs:95-117`; CUDA `:106-127`). Output always fresh: `LdlResult<Tensor<T,B,D>, Tensor<T,B,D>, Tensor<usize,B,D::SmallerOne>>`.
  - Ergonomic forms: `(a, uplo)` (hermitian = true), `(a, hermitian)`, `(a, hermitian, uplo)` (`:123-139`; CUDA `:133-149`), and bare `ldl(a)` = `(a, true, None)` (`:145-163`; CUDA `:155-174`).
  - `D` must satisfy `D: DimAPI + DimSmallerOneAPI`, `D::SmallerOne: DimAPI` (`:105-106`); `IxD` qualifies (`rstsr-common/src/layout/dim.rs:123-125`), so dynamic-rank stacks work.
- Faer: no implementation.
- Semantic variants: `hermitian` (true = Hermitian for complex; false = complex symmetric; ignored for real input) × `uplo` (default Lower regardless of order) × ownership of `a` (read-only copy vs owned/mutable scratch; outputs always fresh). Rust variants: four operand kinds (`&TensorAny`, `TensorView`, `Tensor`, `TensorMut`); the wrapper `LdlResult<LU,D,Perm>` with public fields and two-way `(LU,D,Perm)` conversion (`L1/traits_def.rs:695-711`).
- The third argument of `(a, ...)` is `hermitian`, not `uplo`; `(a, Lower)` and `(a, true)` are both accepted and mean different things. For real input `hermitian` is accepted/ignored; tests compare it against the default (`SHARED/func_f64/ldl.rs:97-117`).

### 5.2 Ownership, scratch, write-back

- Outputs `lu`, `d`, `perm` are always freshly allocated (`zeros_f` at `L1/blas_impl/ldl.rs:68-70`; CUDA `linalg/func_impl/ldl.rs:80-84`); no in-place result form.
- `a` is scratch for the factorization: read-only input → copied (owned/ref conversion); in-order owned/mutable → factored in place and destroyed; off-order mutable → work buffer and the caller's buffer is left untouched (`L1/blas_impl/ldl.rs:21-24,75-90`; CUDA `linalg/func_impl/ldl.rs:82-97`; tests `SHARED/func_f64/ldl.rs:315-344`).
- Because the `LdlAPI` rows for both `Tensor` and `TensorMut` pass `a.view_mut()` as `ToRef` (`L1/blas_impl/ldl.rs:95-100`), an owned in-order `a` is consumed and overwritten even though the outputs are fresh; a caller who wants to keep `a` must pass `&a`/`a.view()` (read-only copy) and accept the copy cost.
- The other (unreferenced) triangle of `a` is never read for the factorization; tests pass garbage there (`SHARED/func_f64/ldl.rs:350-375`; c64 analogous). For HIP, the pre-call non-finite guard rejects non-finite values even in the unreferenced triangle; CPU/CUDA do not (`SHARED/func_f64/ldl.rs:350-375` accounts for `NONFINITE_FACTORIZATION_REFUSED`).
- Singular input: no error; outputs are complete, `d` has an exactly-zero pivot (and `perm` reflects any swaps); CPU ignores positive `info`; CUDA/HIP use `NegativeOnly` and never fail on positive info (`L1/blas_impl/ldl.rs:26-29`; `L1/ref_impl_blas.rs:2396-2401`; `CUDA/linalg/lapack_solve/sytrf.rs:70-84`; tests `SHARED/func_f64/ldl.rs:188-229`, c64 `:211-227`).
- Multi-slot failure: malformed ipiv (CPU) or negative info (memory devices) aborts; earlier slots remain processed; outputs are the caller's fresh buffers (not returned on error) [code-derived].

### 5.3 Shapes, rank, batch, layout, output dtype

- Input rank ≥ 2; matrix axes last two (RowMajor)/first two (ColMajor); rest batch; square inner (`"ldl: the matrix must be square, got {m}x{n}"`, `L1/blas_impl/ldl.rs:56-63`; CUDA `:67-74`).
- `lu` and `d`: shape identical to `a` (e.g. `(batch..., N, N)` RowMajor; `(N, N, batch...)` ColMajor). `perm`: rank `rank(a)-1`; `(batch..., N)` RowMajor; `(N, batch...)` ColMajor (`L1/blas_impl/ldl.rs:68-70`; tests `SHARED/func_f64/ldl.rs:258-263`; `ENTRY/test_linalg_entries.rs:1466-1468,1515-1517`).
- Dtypes: `lu`, `d` = `T`; `perm` = `usize`, 0-based. For complex Hermitian, `d`'s diagonal blocks are real (and Hermitian off-diagonals conjugate); for `hermitian=false` complex symmetric, `d` is complex symmetric (off-diagonals equal, not conjugated) (`L1/ref_impl_blas.rs:2404-2432`; tests `SHARED/func_c64/ldl.rs:147-207`).
- Batch slots independent; no broadcasting for `ldl`. Batch of size 0 and `N=0` return empty results with correct `perm` rank (`SHARED/func_f64/ldl.rs:434-454`; `SHARED/func_c64/ldl.rs:386-397`; `ENTRY/test_linalg_entries.rs:1466-1468,1515-1517`).
- Fresh outputs are contiguous in device order (`L1/blas_impl/ldl.rs:68-70`); no in-place result layout concerns.
- Output non-triangle contents: `lu` is pre-zeroed; only the unit diagonal and strict triangle of the permuted outer factor are written; `lu`'s entries outside `lu[perm, :]`'s triangle are zero. `d` is pre-zeroed; only diagonal and 2×2 block off-diagonals are written; other entries are zero. `A = lu d luᴴ` (or `lu d luᵀ`) and `lu[perm,:]` unit-triangular hold (tests `check_ldl` in `SHARED/func_f64/ldl.rs:1-70`; `SHARED/func_c64/ldl.rs:1-90`).

### 5.4 Order-dependent defaults

- `uplo` defaults to `Lower` **for both orders** (`L1/blas_impl/ldl.rs:65`; CUDA `:75`), i.e. unlike `cholesky`/`cho_factor`/`solve_symmetric`. This matches SciPy `ldl(..., lower=True)` default and is independent of `device.default_order()`.
- `hermitian` defaults to `true` (`L1/blas_impl/ldl.rs:127-128,162`; CUDA `:136-138,172`). For real input it has no effect; for complex input, `true` uses `?HETRF` and `false` uses `?SYTRF` (`L1/ref_impl_blas.rs:2394-2398`; CUDA `linalg/lapack_solve/sytrf.rs:12-20,70-84,109-113`).
- Order affects only axis conventions and output shapes (and which layouts are in-place for `a`), not the default triangle or algorithm.
- For complex Hermitian, the imaginary part of the input diagonal is ignored (CPU: LAPACK reads the diagonal real and `d`'s diagonal is real; CUDA: the device routine drops it from the factorization and `d`; CUDA docs note it may still steer cuSOLVER pivoting, so factors can differ from CPU) (`L1/blas_impl/ldl.rs:27-29`; `CUDA/linalg/func_impl/ldl.rs:30-33`; test `SHARED/func_c64/ldl.rs:147-207`).

### 5.5 Panics and errors (exact variants, messages, lines)

- Rank < 2: `InvalidLayout` `"linalg: expected at least 2 dimensions, got {ndim}"` (`L1/stack.rs:21`).
- Non-square: `InvalidLayout` `"ldl: the matrix must be square, got {m}x{n}"` (`L1/blas_impl/ldl.rs:56-63`; CUDA `:67-74`).
- Positive LAPACK `info > 0` (singular `D`, complete factorization): **not an error**; ignored on CPU (`L1/blas_impl/ldl.rs:85`; `L1/ref_impl_blas.rs:2396-2401`) and not a failure under CUDA/HIP `NegativeOnly` (`CUDA/linalg/lapack_solve/sytrf.rs:74-84`). This matches the type comment's singular statement (`L1/traits_def.rs:688-690`).
- Negative `info < 0` / illegal internal argument: CPU `map_lapack_info` → `InvalidValue` (`"Lapack SYTRF: illegal argument in argument k (internal bug, please report)"`, via `SYTRF` builder `BT/lapack_solve/sytrf.rs:35-84`); memory devices: `InfoRule::NegativeOnly` → default NaN-fill + poison record (routine `"Lapack SYTRF"`) or `InvalidValue` under `linalg_check_info` (`CUDA/linalg/lapack_solve/sytrf.rs:109-113`; `CUDA/linalg/info.rs:78-107`). `with_slice_index` records the slot (`CUDA/linalg/func_impl/ldl.rs:94-95`).
- Malformed `ipiv` (CPU): `InvalidValue` `"ldl: invalid pivot array returned by the factorization"` (`L1/ref_impl_blas.rs:2319-2369`, checks at `:2339,2355,2363`). This is an internal consistency check; conforming LAPACK never returns one. On CUDA/HIP the equivalent malformed pivots are **clamped on device** instead of raising (`CUDA/linalg/func_impl/ldl.rs:33-36`; `CUDA/linalg/pivots.rs:100-137`).
- Complex Hermitian (`hermitian=true`) without `Xhetrf`: `UnImplemented` with `SOLVER_XHETRF_MISSING` (`"cusolver: the Hermitian (complex) factorization needs cusolverDnXhetrf (CUDA 13.4), which this cuSOLVER library does not export; ..."` / hipsolver variant) (`CUDA/driver_impl/cusolver/solve/sytrf.rs:312-316`; `CUDA/backend.rs:54-56,107-110`; on HIP this triggers for every complex Hermitian call).
- HIP non-finite guard: any NaN/Inf in the **full** `a` (including the unreferenced triangle) → `InvalidValue` before the factorization (`HIP/driver_impl/cusolver/solve/sytrf.rs:217-231,306-307`); tested in `HIP/tests/entry_develop/test_linalg_nonfinite.rs:196-250,351`.
- Panic anchor `ldl` panics on any `_f` error (`L1/traits_def.rs:77-86`).

### 5.6 Device support, features, caller-visible exceptions

- CPU BLAS (6): supported; all four dtypes; `?SYTRF` for real and complex symmetric (`hermitian=false`), `?HETRF` for complex Hermitian (`hermitian=true`) (`L1/ref_impl_blas.rs:2394-2398`; `BT/driver_impl/lapack/solve/sytrf.rs`).
- CUDA: supported; complex Hermitian requires `Xhetrf` (CUDA 13.4+); otherwise `UnImplemented`; real and complex symmetric (`hermitian=false`) use `Xsytrf` or the legacy typed `?sytrf` fallback (`CUDA/linalg/lapack_solve/sytrf.rs:12-20,70-84`; `CUDA/driver_impl/cusolver/solve/sytrf.rs:312-338`).
- HIP: supported for real (`f32`/`f64`) and complex symmetric (`c32`/`c64`, `hermitian=false`); **complex Hermitian is refused** (`UnImplemented`, Xhetrf absent) (`HIP/driver_impl/cusolver/solve/sytrf.rs:312-316`; `HIP/tests/entry_develop/test_linalg_refusals.rs:59-84`; `test_linalg_symmetric_coverage.rs:94-205`). HIP also refuses non-finite `a` (above). Shared HIP f64 body includes `ldl`; HIP c64 body omits it (`HIP/tests/linalg_func/func_f64/mod.rs:32`; `func_c64/mod.rs:25-51`; HIP c64 symmetric ldl is covered by `entry_develop/test_linalg_symmetric_coverage.rs`).
- Faer: not available (compile-time trait error).
- Feature gating: `linalg` + backend; no default-device availability (§1.2).
- Caller-visible exceptions: CUDA old-toolkit / HIP complex Hermitian `UnImplemented`; HIP non-finite `InvalidValue` (even unreferenced triangle); CPU malformed-ipiv `InvalidValue` (theoretical); CUDA/HIP negative-info policy; singular is silent (data) everywhere.

### 5.7 Numerical conventions

- CPU: LAPACK Bunch–Kaufman `?SYTRF` for symmetric (`dsytrf`/`ssytrf`; complex symmetric `csytrf`/`zsytrf` for `hermitian=false`) or `?HETRF` for complex Hermitian (`chetrf`/`zhetrf` for `hermitian=true`); real input uses `?SYTRF` regardless of `hermitian` (`L1/ref_impl_blas.rs:2394-2398`; `BT/lapack_solve/sytrf.rs`; LAPACK `~/Git-Others/lapack/SRC/dsytrf.f:39-50`, `zhetrf.f:39-50`).
- Factor form: `A = L D Lᵀ` (`Lower`) or `Uᵀ D U` (`Upper`) for real/complex symmetric; `A = L D Lᴴ`/`U D Uᴴ` for Hermitian; `D` block-diagonal with 1×1 and 2×2 blocks; `lu[perm, :]` is unit lower/upper triangular and `A = lu d luᴴ`/`lu d luᵀ` (`LAPACK dsytrf.f:42-48`; `zhetrf.f:42-48`; RSTSR post-processing `L1/ref_impl_blas.rs:2404-2464`).
- Pivot base: RSTSR `perm` is 0-based row indices; conversion from LAPACK's 1-based signed `ipiv` uses `ldl_sanitize_ipiv` (`L1/ref_impl_blas.rs:2319-2369`) and row interchanges/argsort (`:2433-2464`). `lu` is the unpermuted-factor layout such that `A = lu d luᴴ`; `lu[perm,:]` is triangular; this matches SciPy `_ldl_construct_tri_factor` convention (`~/Git-Others/scipy/scipy/linalg/_decomp_ldl.py:302-356`).
- `d` construction: `d[k,k] = ldu[k,k]`; `lu[k,k] = 1`; strict triangle copied from `ldu`; for 2×2 blocks, the off-diagonal pair goes into `d` (conjugated for Hermitian, equal for symmetric) and the outer factor's cross entry is zeroed (`L1/ref_impl_blas.rs:2404-2432`). `d` is dense N×N with zeros outside blocks; `lu` is dense N×N with zeros outside the permuted triangle and a unit diagonal.
- Complex handling: `hermitian=true` (default) treats complex `a` as Hermitian (`?HETRF`); the imaginary part of the diagonal is ignored/realized in `d` (LAPACK convention; CUDA drops it); `hermitian=false` treats complex `a` as symmetric (`?SYTRF`, no conjugation). For real `a`, `hermitian` has no effect (`L1/blas_impl/ldl.rs:17-19`; tests `SHARED/func_f64/ldl.rs:108-116`).
- Singular detection: `info > 0` when `D(i,i)` is exactly zero; factorization is complete and valid; no error. A matrix that is numerically singular without an exact zero pivot may still factor with a tiny pivot and `info = 0`; "singular is not an error" does not promise that every singular matrix produces an exactly-zero diagonal entry (LAPACK `dsytrf.f:121-127`; `zhetrf.f:116-122`).
- Zero-size: synthesized empty outputs; no driver (`CUDA/linalg/lapack_solve/sytrf.rs:99-103`; tests `SHARED/func_f64/ldl.rs:434-454`).
- HIP: pre-call nonfinite rejection; complex Hermitian refusal; otherwise same factor conventions. CUDA: Hermitian diagonal imaginary may affect cuSOLVER pivoting (factors can differ from CPU) (`CUDA/linalg/func_impl/ldl.rs:30-33`).

### 5.8 NumPy / SciPy / Array API / LAPACK counterparts

- **NumPy / Array API**: no `ldl`.
- **SciPy** `ldl(A, lower=True, hermitian=True, overwrite_a=False, check_finite=True)` (`~/Git-Others/scipy/scipy/linalg/_decomp_ldl.py:18`; batch via `_apply_over_batch(('A',2), signature="(i,i)->(i,i),(i,i),int(i)")` at `:17`): returns `(lu, d, perm)`; uses `?SYTRF`/`?HETRF` (`:135-148`); `perm` is `int32` 0-based (`:126` example; `_ldl_construct_tri_factor`); `info < 0` → `ValueError`; `info > 0` ignored (`:149-155`); `hermitian=True` with nonzero diagonal imaginary parts warns `ComplexWarning` (`:137-142`); `overwrite_a` hint. Provable differences: RSTSR `perm` is `usize`; RSTSR emits no ComplexWarning and silently ignores the diagonal imaginary part; RSTSR has no `overwrite_a` (mutability selects scratch) and no `check_finite`; RSTSR supports `hermitian=false` for complex symmetric (SciPy also supports it); RSTSR's default `uplo` is `Lower` under both orders (SciPy `lower=True`); RSTSR's batch axis convention follows device order, SciPy always treats trailing axes as batch; RSTSR returns a result struct with tuple conversion; SciPy only raises on `info<0` and malformed ipiv handling is internal.
- **LAPACK**: `DSYTRF`/`SSYTRF`/`CSYTRF`/`ZSYTRF` and `CHETRF`/`ZHETRF` (`~/Git-Others/lapack/SRC/dsytrf.f`, `zhetrf.f`): signed 1-based `ipiv`; `info > 0` signals exact zero `D(i,i)`; only referenced triangle read. RSTSR exposes these routines (CPU) and post-processes into SciPy-style `(lu,d,perm)`.

### 5.9 Existing tests (names and what they assert)

- Shared f64 (`SHARED/func_f64/ldl.rs`):
  - `test_ldl` (`:72`): 1024×1024; default Lower and Upper shapes/fingerprints for `lu`,`d`,`perm`; `check_ldl` reconstruction/triangularity.
  - `test_ldl_relations` (`:97`): n = 1,2,3,5,6; both triangles; `hermitian=false` equals default on real input; `perm`/`lu`/`d` parity.
  - `test_ldl_2x2_blocks` (`:119`): constructed 2×2-block cases and SciPy docstring examples.
  - `test_ldl_singular` (`:188`): all-zero input → `perm=[0,1,2]`, `lu=I`, `d=0`; rank-2 symmetric input → finite factors, exactly zero pivot, reconstruction succeeds.
  - `test_ldl_batch` (`:231`): row-major and column-major stacks; per-slot parity; `perm` shapes `[batch, N]` / `[N, batch]`.
  - `test_ldl_layouts` (`:287`): off-order, padded, strided inputs; results match 2-D reference; padded storage handled.
  - `test_ldl_inplace` (`:315`): owned and in-order mutable `a` are overwritten by the factorization (outputs still fresh); off-order mutable `a` is untouched (`:338-343`).
  - `test_ldl_unreferenced_triangle` (`:350`): garbage in the unreferenced triangle does not affect factors on CPU/CUDA; HIP refusal path accounted for via `NONFINITE_FACTORIZATION_REFUSED`.
  - `test_ldl_overloads` (`:381`): forms `(a,)`, `(a, uplo)`, `(a, hermitian)`, `(a, hermitian, uplo)`, `(a, true, None)`, tuple conversions, fallible.
  - `test_ldl_zero_size` (`:434`) and `test_ldl_ndim_error` (`:455`).
- Shared c64 (`SHARED/func_c64/ldl.rs`): `test_ldl` (`:91`), `test_ldl_relations` (`:123`, Hermitian and symmetric), `test_ldl_2x2_blocks` (`:143`), `test_ldl_singular` (`:211`), `test_ldl_batch` (`:243`), `test_ldl_inplace` (`:316`), `test_ldl_overloads` (`:341`), `test_ldl_zero_size` (`:386`), `test_ldl_layouts` (`:398`), `test_ldl_unreferenced_triangle` (`:429`), `test_ldl_ndim_error` (`:451`). `SHARED/func_c64/ldl.rs:147-207` explicitly checks: the imaginary part of the input diagonal is ignored for Hermitian reconstruction; `d[k,k].im == 0`; symmetric form has no conjugation; CPU/CUDA factors match only when not `DESTRUCTIVE_FAIL_IS_NAN` (which doesn't apply to successful ldl; the guard is for failure tests).
- Device coverage: CPU f64/c64 all; CUDA f64/c64 all (c64 Hermitian needs Xhetrf); HIP f64 body includes `ldl`; HIP c64 body omits it. HIP `entry_develop`: `test_linalg_symmetric_coverage.rs:94-205` (c64 symmetric ldl zero-size, ndim error, reconstruction, batch/layouts; f64 solve_symmetric col-major factor-only), `test_linalg_refusals.rs:59-84` (c64 Hermitian ldl refused; c64 symmetric ldl remains supported), `test_linalg_nonfinite.rs:196-250,351` (f64/c64 non-finite refusal; finite garbage still factors).
- CUDA/HIP entry tests: `ENTRY/test_linalg_entries.rs` `entries_own_what_the_cpu_result_owns` (does not cover ldl directly; warm-up only), `empty_systems_take_the_early_returns` (`:1417`; `ldl` empty batch, perm shape `stacked_shape(order, &batch, &[N])`), `entries_serve_f32_and_c32` (`:161`; ldl listed among entries), `test_linalg_policy.rs:459-471` (residual/finite checks through policy variants).
- Tests outside the family: `rstsr-linalg-traits/tests/doc_draft/ldl.rs` is untracked in-flight draft and not counted.

### 5.10 Uncertainties

- No runtime verification; exact behavior of vendor `?sytrf`/`Xsytrf`/`Xhetrf` on singular/indefinite inputs is inferred from LAPACK/vendor semantics.
- CUDA/HIP `ldl` `d` diagonal exact-zero claim for every singular input: LAPACK only guarantees `info>0` when an exact zero pivot is encountered; a numerically singular matrix may not yield an exactly-zero `d` entry. The type comment's "A slice whose D has an exactly-zero pivot factors completely" is conditionally phrased and accurate; the module doc's "A singular slice is not an error: ... exactly-zero pivot" (`L1/blas_impl/ldl.rs:26-27`) is slightly stronger than LAPACK guarantees.
- CUDA complex Hermitian ldl factor differences from CPU (cuSOLVER diagonal/pivoting behavior) are documented in the CUDA module doc (`:30-33`) but not numerically characterized in tests.
- HIP complex Hermitian ldl is refused; whether a future hipSOLVER Xhetrf would change the tests is unknown.
- `ldl` `perm` ColMajor shape is verified by tests; the type/module comments are wrong as noted in §7.2.
- Whether off-order mutable padded `a` is left completely untouched (including interior padding) is code-derived from `overwritable_convert_with_order` and not directly tested for `ldl` (read-only layouts and in-order in-place are tested).

## 6. `solve_symmetric`

### 6.1 Accepted call forms

- CPU BLAS (`L1/blas_impl/solve_symmetric.rs:61-185`; CUDA twin `:89-208`):
  - Raw: `(a, b, hermitian: bool, Option<FlagUpLo>)` for `a`, `b` ∈ `&TensorAny`, `TensorView`, `TensorMut`, `Tensor` (`L1/blas_impl/solve_symmetric.rs:63-161`; CUDA `:91-185`).
  - Ergonomic forms: `(a, b, hermi, uplo)`, `(a, b, hermi)`, `(a, b, uplo)`, `(a, b)` — with defaults `hermi=true`, `uplo=None` (`:167-183`; CUDA `:191-207`).
  - Read-only `a` + read-only `b`: `Out = Tensor<T,B,IxD>` (`:63-86`); read-only `a` + consumed `b`: `Out = TrB` (`:88-112`); consumed `a` + read-only `b`: `Out = Tensor<T,B,IxD>` (`:114-136`); consumed `a` + consumed `b`: `Out = TrB` (`:138-161`).
  - Consumed `a` requires mutability (`TensorMut`/`Tensor`) but `a` is never written; it only enables the batch-equality check (`:114-161`; `L1/blas_impl/solve_symmetric.rs:42-52`).
- Faer: no implementation.
- Semantic variants: `hermi` (true = Hermitian complex; false = complex symmetric; no effect real) × `uplo` (default device order) × vector/matrix/batch rhs × ownership of `a` and `b`. Rust variants: four operand kinds for both `a` and `b`; two output families (`IxD` fresh vs `TrB`); tuple sub-args.
- Critical ergonomics: for complex `a`, `(a, b, false)` means complex-symmetric, **not** upper; for real `a` it is ignored. `Lower`/`Upper` must be passed as a `FlagUpLo` in the 3rd (if no `hermi`) or 4th position. There is no positional `lower: bool` like SciPy.

### 6.2 Ownership, scratch, write-back

- **`a` is never written through**, on any device, even if passed owned or mutable (`L1/blas_impl/solve_symmetric.rs:12-14,36-58`; `L1/ref_impl_blas.rs:1911-1914` passes `a.view()`). Mutable `a` is exercised in `SHARED/func_f64/solve_symmetric.rs:87-94` (RowMajor only); the ColMajor f64 test and the c64 test pass read-only `a` views. The CPU `SYSV` builder takes a view and factors its own buffer; the caller's `a` stays untouched.
- Mutable `a` must have batch equal to `batch_out`, else `InvalidLayout "solve_symmetric: mutable a cannot grow to the broadcast batch; pass an immutable a"` (`L1/blas_impl/solve_symmetric.rs:42-52`). Immutable `a` is broadcast into a fresh buffer as needed (`:36-41`). So the only observable effect of `a`'s mutability is this batch restriction and possible copy behavior; it never modifies data.
- Read-only `b`: fresh broadcast `IxD` solution, solved in place in that fresh buffer (`L1/stack.rs:333-349`). Consumed `b`: in-place/write-back if batch equals `batch_out`, else growth `InvalidLayout` (`:351-360`); the off-order work-buffer path is shared machinery (`solve_stack_f`), directly tested for `cho_solve` (`SHARED/func_f64/cho_solve.rs:347-410`) but not for `solve_symmetric` in the shared suite. In-place `b` for `solve_symmetric` is tested at `SHARED/func_f64/solve_symmetric.rs:79-94`; there is no shared padded-`b` test for `solve_symmetric`.
- Shared test comment `SHARED/func_f64/solve_symmetric.rs:87` ("in-place a and b: a is destroyed, b holds the solution") is **wrong about `a`**; the test does not assert anything about `a`.
- `b` is the only data destination; if both `a` and `b` are consumed, `a` is dropped/consumed without being modified (or copied off-order and dropped). The function returns `b` (with solution) when `b` is consumed.
- Failure on a slice: CPU returns `Err` from `SYSV` (the `b` destination may contain partial data; no clean); CUDA/HIP default policy NaN-fills both outputs for the failed slice and records poison; under `linalg_check_info` raises. On `f64` HIP RHS solves, refusal occurs before factorization so `a`/`b` remain unchanged (`HIP/tests/entry_develop/test_linalg_refusals.rs:23-43`).

### 6.3 Shapes, rank, batch, layout, output dtype

- `a` rank ≥ 2 and square; matrix axes last two (RowMajor)/first two (ColMajor); batch axes rest (`L1/stack.rs:195-212`). Errors: `"solve_symmetric: a must be at least 2-D, got {n}"` / `"solve_symmetric: a must be square, got {m}x{m}"`.
- `b` rank = `rank(a)` (matrix form `(..., M, K)`) or `rank(a)-1` (vector form `(..., M)`); inner row M must match; batches broadcast (`L1/stack.rs:148-167`). Output `batch_out ++ [M,K]` or `[M]` per order; read-only `b` output is `IxD`; consumed `b` output is `TrB`.
- Under ColMajor: `a` `(M,M,batch...)`, `b` `(M,K,batch...)` or `(M,batch...)`, output `(M,K,batch_out...)` or `(M,batch_out...)` (test `SHARED/func_f64/solve_symmetric.rs:99-135`: `a` `[n,n,2]`, `x.i((..,..,k))`).
- Batch broadcasting: `a` batch 1 over `b` batch N and vice versa (`SHARED/func_f64/solve_symmetric.rs:20-98`); batched vector form `(B,M)` is a batch of vectors (one RHS each); to share one matrix use matrix form with a size-1 batch axis where needed.
- Layout: fresh outputs contiguous in device order; consumed `b` in-place keeps the caller's layout (in-place coverage `SHARED/func_f64/solve_symmetric.rs:79-94`); padded-`b` in-place is not directly tested for `solve_symmetric` (only for `cho_solve`), and the off-order work-buffer path is shared machinery. Factor storage order (RowMajor/ColMajor) doesn't matter for `a`; the `SYSV` builder handles both.
- Dtype: output dtype = input dtype `T`; `f32`/`f64`/`c32`/`c64`. `a` symmetric/Hermitian; the called triangle is selected by `uplo`; the other triangle is never referenced (`L1/ref_impl_blas.rs:1911-1914`; `BT/lapack_solve/sysv.rs`). For `hermi=false` complex symmetric, `?SYSV` (not `?HESV`) is used; for `hermi=true` complex Hermitian, `?HESV` (CPU) or the Hermitian gates (CUDA/HIP) apply.
- Zero-size: N=0 returns empty without a driver; K=0 still runs the factor-only SYSV path (factors `a`, solves no RHS) (`BT/lapack_solve/sysv.rs:57-86`; `CUDA/linalg/lapack_solve/sysv.rs:92-96`; `ENTRY/test_linalg_entries.rs:1417-1570`). A K=0 call can therefore still error on a non-PD/singular `a` on CPU or poison on memory devices. Empty batch returns empty outputs.

### 6.4 Order-dependent defaults

- `uplo=None`: RowMajor → `Lower`, ColMajor → `Upper` (`L1/ref_impl_blas.rs:1907-1910`; CUDA `linalg/ref_impl_blas.rs:725-728`). Resolved from `a.device().default_order()`. Matches the `cholesky`/`cho_factor` default pattern.
- `hermi` defaults to `true` (`L1/blas_impl/solve_symmetric.rs:171-172`; CUDA `:195-196`). No effect for real `a`.
- RowMajor default Lower is the opposite of SciPy `solve`'s default `lower=False` (upper); ColMajor default Upper matches it. LAPACK `?SYSV` has no built-in default.
- `a`'s mutability does not change the default; only the batch restriction.

### 6.5 Panics and errors (exact variants, messages, lines)

- `a` rank < 2: `InvalidLayout` `"solve_symmetric: a must be at least 2-D, got {n}"` (`L1/stack.rs:198`).
- `a` non-square: `InvalidLayout` `"solve_symmetric: a must be square, got {m}x{m}"` (`L1/stack.rs:200-207`).
- `b` rank not `{rank(a), rank(a)-1}` or row mismatch: `InvalidLayout` via `split_rhs` (`L1/stack.rs:154-164`).
- Batch broadcast failure: `InvalidLayout "Broadcasting failed."` (`rstsr-common/src/layout/broadcast.rs:70`).
- Mutable `b` batch growth: `InvalidLayout "solve: in-place solve cannot grow b's batch to the broadcast shape; pass an immutable b"` (`L1/stack.rs:355-360`).
- Mutable `a` batch growth: `InvalidLayout "solve_symmetric: mutable a cannot grow to the broadcast batch; pass an immutable a"` (`L1/blas_impl/solve_symmetric.rs:44-49`).
- Device mismatch: `DeviceMismatch` at `L1/stack.rs:327` (`"solve: a and b are on different devices"`) and `L1/ref_impl_blas.rs:1905` (no message; CUDA `:724`); reachable with same-type distinct device instances as in §4.5.
- Singular / non-PD / indefinite `a` on CPU: `SYSV` builder maps `info > 0` via `map_lapack_info(info, "Lapack SYSV")` → `InvalidValue "Lapack SYSV (info = i)"` (`BT/lapack_solve/sysv.rs:85-86`; `BT/util/util_error.rs:15-33`; CPU drivers `BT/driver_impl/lapack/solve/sysv.rs:10-14,116-153,275-281`). Note `?SYSV` only reports `info > 0` when a pivot is exactly zero during factorization; not every singular matrix triggers it. `info < 0` → illegal-argument `InvalidValue`; workspace failures → `MemoryError`.
- CUDA/HIP: `SYSV` is composed (factorization + solve). A single `InfoSlot` (`AnyNonzero`) covers the composed driver call, and `info.report` is applied to both the `a` and `b` views (`CUDA/linalg/lapack_solve/sysv.rs:106-113`; driver `CUDA/driver_impl/cusolver/solve/sysv.rs`; `CUDA/linalg/info.rs:78-107`). Default policy: NaN-fill both the factor and solution outputs on failure, record first failure (routine `"Lapack SYSV"`, slice, info), return `Ok`; `linalg_check_info` → `InvalidValue` naming slice/info. Test `ENTRY/test_linalg_entries.rs:1355-1390` (`stacked_singular_sysv_reports_its_slot`: only slot 1 fails, poison record `("Lapack SYSV", 1)`, failed solution all NaN).
- HIP refusals (`UnImplemented`, before factorization/input changes):
  - `f64` with `nrhs > 0`: "HIP SYSV: refusing the f64 solve with a right-hand side before factorization: hipSOLVER's Xsytrs solve returns NaN with success status ...; f64 nrhs == 0 factor-only remains supported" (`HIP/driver_impl/cusolver/solve/sysv.rs:134-143`; `HIP/tests/entry_develop/test_linalg_refusals.rs:23-43`).
  - `c64`/`c32` complex Hermitian: for `nrhs > 0`, `UnImplemented` "HIP HESV: refusing the {label} complex Hermitian solve before factorization: hipSOLVER lacks Xhetrf/Xhetrs; factor-only is also unavailable because Xhetrf is absent" (`:149-155`; tests `test_linalg_refusals.rs:44-58`). Factor-only (`nrhs == 0`) bypasses that branch and is refused in `factorize` by `xhetrf_available() && hermitian_solve_available()` (`:82-89`) with `SOLVER_XHETRF_MISSING`.
  - `c64`/`c32` complex symmetric (`hermi=false`) with `nrhs > 0`: `UnImplemented` "HIP SYSV: refusing the {label} solve with a right-hand side ...; {label} nrhs == 0 factor-only remains supported" (`:157-165`; tests `test_linalg_refusals.rs:85`; `test_symmetric_solve_f32_c32.rs:82`).
  - `f32` solve supported (`HIP/tests/entry_develop/test_symmetric_solve_f32_c32.rs:42-81`); factor-only (`nrhs == 0` / `K=0`) supported for f64 and complex symmetric (`test_linalg_symmetric_coverage.rs:207`; `test_linalg_nonfinite.rs` exercises it).
- HIP non-finite guard (after refusals): any NaN/Inf in full `a` → `InvalidValue` (`HIP/driver_impl/cusolver/solve/sysv.rs:171-172`; `sytrf.rs:217-231`; tests `test_linalg_nonfinite.rs:196-250,252-...`). For f64/complex RHS solves that are refused earlier, the refusal wins before the guard; factor-only calls reach the guard.
- CUDA complex Hermitian: requires `Xhetrf` + `Xhetrs` (CUDA 13.4+); if unavailable → `UnImplemented` with `SOLVER_XHETRF_MISSING` (`CUDA/driver_impl/cusolver/solve/sysv.rs:81-93`; `CUDA/backend.rs:107-110`). Real/complex-symmetric use `Xsytrf`+`Xsytrs` or legacy fallback.
- Panic anchor panics on any `_f` error (`L1/traits_def.rs:77-86`).

### 6.6 Device support, features, caller-visible exceptions

- CPU BLAS (6): supported; `?SYSV` for real and complex symmetric; `?HESV` for complex Hermitian; all four dtypes; combined factorization+solve with condition not estimated; error on `info > 0`.
- CUDA: supported for real and complex symmetric; complex Hermitian supported when `Xhetrf`/`Xhetrs` exist (CUDA 13.4+), else `UnImplemented`; default NaN+poison policy / `linalg_check_info`; no non-finite guard.
- HIP: f32 solve supported; f64 solve with RHS refused; complex-symmetric RHS solves for c64/c32 refused; complex Hermitian refused even factor-only; f64/complex-symmetric factor-only supported; non-finite full-matrix guard. Shared f64/c64 test modules exclude `solve_symmetric` entirely (`HIP/tests/linalg_func/func_f64/mod.rs:20-46`; `func_c64/mod.rs:25-51`); HIP-specific coverage lives in `entry_develop` (`test_linalg_refusals.rs`, `test_linalg_nonfinite.rs`, `test_linalg_symmetric_coverage.rs`, `test_symmetric_solve_f32_c32.rs`).
- Faer: no implementation (compile-time trait error).
- Feature gating: `linalg` + backend (§1.2).
- Caller-visible exceptions: HIP refusals are the largest; CUDA toolkit version dependency for complex Hermitian; memory-device default failure policy (NaN+poison, `Ok`) vs CPU error; no condition warning anywhere (SciPy `solve` has one); `a` never written (unlike `ldl` scratch behavior).

### 6.7 Numerical conventions

- CPU: LAPACK `?SYSV` (real `ssysv`/`dsysv`; complex symmetric `csysv`/`zsysv`) or `?HESV` (complex Hermitian `chesv`/`zhesv`) (`L1/ref_impl_blas.rs:1911-1914`; `BT/lapack_solve/sysv.rs:34-96`; drivers `BT/driver_impl/lapack/solve/sysv.rs:116-153,275-281`). These are Bunch–Kaufman factorization + solve routines: `A = U D Uᵀ`/`L D Lᵀ` (and Hermitian variants); the factors and pivots are internal and discarded (`let (_udut, _piv, x) = result;` at `L1/ref_impl_blas.rs:1916`).
- CUDA/HIP: composed `SYSV` builder: `Xsytrf`/`Xhetrf` factorization followed by `Xsytrs`/`Xhetrs` solve (`CUDA/linalg/lapack_solve/sysv.rs`; `CUDA/driver_impl/cusolver/solve/sysv.rs`; `HIP/driver_impl/cusolver/solve/sysv.rs`); the builder handles both outputs' info and failure policy. This is algorithmically the SYSV/HESV combination, not a separate Cholesky path.
- `uplo` selects the triangle read; `hermi` selects the structure (complex Hermitian vs complex symmetric; real unaffected); `Lower`/`Upper` correspond to LAPACK UPLO; the output solution is the unique solution when `a` is nonsingular (or one of many for singular).
- Pivot base is internal (LAPACK ipiv is 1-based and not returned by `solve_symmetric`); RSTSR exposes only the solution, so no pivot convention is caller-visible.
- Singular detection: `?SYSV`/`?HESV` returns `info > 0` if a pivot is exactly zero; CPU raises `InvalidValue`; memory devices default NaN-fill both outputs, record poison, return `Ok`; flag raises. No condition estimate or `LinAlgWarning` (unlike SciPy `solve`).
- Complex handling: `hermi=true` assumes `A = Aᴴ`; `hermi=false` assumes `A = Aᵀ` for complex; for real `a` the flag is ignored (`L1/ref_impl_blas.rs:1911-1914`). Diagonal imaginary parts of Hermitian input are ignored by `?HESV` (LAPACK convention); no warning.
- Zero-size: N=0 returns without a driver; K=0 uses the factor-only SYSV path (factorizes `a`, solves no RHS) (`BT/lapack_solve/sysv.rs:57-86`; `CUDA/linalg/lapack_solve/sysv.rs:92-96`); a K=0 call can still fail on a non-PD/singular `a` (CPU error; memory-device poison). Empty batch zero iterations.

### 6.8 NumPy / SciPy / Array API / LAPACK counterparts

- **NumPy / Array API**: no `solve_symmetric` name or structure-dispatching solve. NumPy `linalg.solve` is general; Array API `linalg.solve` is general. RSTSR's `solve_symmetric` is an extension documented at `rstsr/src/docs/array_api_standard_extension.md:33-37`.
- **SciPy** closest is `scipy.linalg.solve(a, b, lower=False, overwrite_a=False, overwrite_b=False, check_finite=True, assume_a=None, transposed=False)` (`~/Git-Others/scipy/scipy/linalg/_basic.py:61-70,190-260`):
  - `assume_a` values include `'sym'`, `'her'`, `'pos'`, `'gen'`, etc.; `'sym'`/`'her'` route to `?SYTRF`/`?HETRF` + `?SYCON`/`?HECON` + `?SYTRS`/`?HETRS` (not `?SYSV`/`?HESV`), with a condition estimate and `LinAlgWarning` for ill-conditioned systems (`_linalg_solve.hpp:107-150,535-570,605-653`). RSTSR uses `?SYSV`/`?HESV`, discards factors, has no condition estimate/warning.
  - SciPy `assume_a=None` auto-detects structure (triangular/diagonal/positive-definite/symmetric/Hermitian/general) and may route a symmetric SPD matrix through Cholesky (`_basic.py:190-238`). RSTSR `solve_symmetric` always takes the indefinite Bunch–Kaufman path; it does not auto-detect or use Cholesky even if `a` is SPD.
  - SciPy `transposed=True` solves `Aᵀ x = b`/`Aᴴ x = b`; RSTSR has no `transposed` argument.
  - SciPy `'pos'` route uses Cholesky; RSTSR's `solve_symmetric` is not a positive-definite solve. For SPD input both solve correctly, but RSTSR may be slower than Cholesky and has no condition warning.
  - SciPy default `lower=False` (upper); RSTSR default = device order (RowMajor → lower, ColMajor → upper).
  - SciPy batch handling (`_broadcast_batch` at `lapack.py:1195-1208`): core rank for `b` is 1 or 2, remaining dims broadcast; a 2-D `b=(N,K)` beside stacked `a` is shared, and 1-D `b` broadcasts; RSTSR's rank-relative rule differs as in §1.5. SciPy also broadcasts `a` over `b`'s batch.
  - SciPy `check_finite` default True; RSTSR none (except HIP SYTRF/SYSV guard). SciPy raises `LinAlgError` on singular; RSTSR CPU `InvalidValue`, memory devices default poison/`Ok`.
  - SciPy `solve` supports scalar/1-D special cases (`a` 0-D or 1×1) and empty arrays; RSTSR requires rank≥2 square `a`.
  - `hermi` interpretation: RSTSR `hermi=true` = Hermitian (`?HESV`), `false` = complex symmetric (`?SYSV`); SciPy `assume_a='her'` vs `'sym'` has the same distinction, but SciPy's `solve` chooses `sym`/`her` automatically or via `assume_a`.
- **LAPACK** `DSYSV`/`SSYSV`/`CSYSV`/`ZSYSV` and `CHESV`/`ZHESV` (`~/Git-Others/lapack/SRC/dsysv.f`, `zhesv.f`): solve `A X = B` using Bunch–Kaufman; `info > 0` when `D(i,i)` is exactly zero and factorization completes (`dsysv.f:150-155`; `zhesv.f:150-155`). RSTSR wraps them directly on CPU; memory devices compose TRF+TRS and apply info policy.

### 6.9 Existing tests (names and what they assert)

- Shared f64 (`SHARED/func_f64/solve_symmetric.rs`):
  - `test_solve_symmetric` (`:4`): 2-D matrix rhs; default Lower fingerprint `-397.1203235513806`; `(Upper, mutable b)` leaves fingerprint `-314.45022891879034` in `b`.
  - `test_solve_symmetric_nd` (`:20`): row-major batch parity; `a` broadcast from batch 1 to 2; batched vector `(2,n)`; in-place `b`; includes the misleading "in-place a and b" block (`:87-97`) that asserts only `b`.
  - `test_solve_symmetric_nd_col_major` (`:99`): column-major stack shapes `a` `[n,n,2]`, solution indexed `x.i((..,..,k))`; default `uplo`/`hermi`; per-slot parity.
- Shared c64 (`SHARED/func_c64/solve_symmetric.rs`): `test_solve_symmetric` (`:4`): default Hermitian (Lower), Upper Hermitian, default `hermi=false` complex symmetric, Upper complex symmetric with mutable `b`.
- Coverage: shared f64/c64 bodies run on CPU and CUDA; HIP excludes `solve_symmetric` from both shared f64/c64 modules (`HIP/tests/linalg_func/func_f64/mod.rs:20-46`; `func_c64/mod.rs:25-51`) and covers HIP behavior in `entry_develop`: `test_linalg_refusals.rs:23-43,44-58,85` (f64 RHS, c64 Hermitian, c64 symmetric), `test_linalg_nonfinite.rs:196-250,252` (f64/complex-symmetric nonfinite; f32 supported), `test_linalg_symmetric_coverage.rs:207` (f64 col-major factor-only), `test_symmetric_solve_f32_c32.rs:42-81,82` (f32 residual; c32 refused).
- CUDA entry tests: `ENTRY/test_linalg_entries.rs:1355-1390` (`stacked_singular_sysv_reports_its_slot`: poison record `("Lapack SYSV", 1)`, only failed slot NaN), `:1417-1570` (`empty_systems_take_the_early_returns`; 0×0 and empty-batch solves, both orders), `:457` ownership test (does not directly cover solve_symmetric); `test_linalg_policy.rs:459-471` (residuals for solve_symmetric under compute policies).
- Not tested: `DeviceMismatch`; CPU `solve_symmetric` singular behavior; mutable `a` untouched assertion (stale test comment); direct `solve_symmetric` mutable `a` batch-growth error; `solve_symmetric` `hermi=true` float diagonal behavior with nonreal diagonal; `cho_solve`/`solve_symmetric` interplay for complex symmetric factors.

### 6.10 Uncertainties

- No runtime verification; exact `?SYSV`/`?HESV` `info` behavior on near-singular matrices depends on Bunch–Kaufman pivot selection (exact-zero pivot only).
- CUDA/HIP composed `SYSV` failure details (both outputs NaN-filled; poison record attributes first failure) are from builder/tests: the CUDA test confirms the failed solution; whether the factor/`UDUT` output is also NaN-filled is builder-documented but not asserted in that test.
- HIP refusal boundaries for c64/c32 symmetric solves are fixture-dependent per the message ("at the manifest-family fixture through the lower triangle once nrhs >= 3; nrhs 1..=2 pass; finite synthetic controls pass for all nrhs"); the code refuses all c64/c32 RHS solves unconditionally, so docs should state the policy as implemented, not the observed fixture threshold.
- CUDA complex Hermitian behavior depends on the loaded cuSOLVER (CUDA 13.4); older toolkits return `UnImplemented` even for tests that would otherwise run.
- Condition-number/`LinAlgWarning` behavior is absent by design; no hidden condition check.
- The `hermi` flag's complex-symmetric path (`?SYSV` on complex) is tested on CPU/CUDA c64 and HIP c64 factor-only; HIP c32 symmetric factor-only may be untested directly.

## 7. Result type audit (`traits_def.rs`)

### 7.1 `ChoFactorResult` (`L1/traits_def.rs:815-842`)

- Definition: `pub struct ChoFactorResult<C> { pub c: C, pub uplo: FlagUpLo }` (`:827-830`); public fields; `From<(C, FlagUpLo)>` and `From<ChoFactorResult<C>> for (C, FlagUpLo)` (`:832-842`), both infallible. No derives declared on the type (no `Debug`/`Clone`/`PartialEq` of its own; `C` may carry its own). `uplo` is a plain `FlagUpLo` field.
- Claimed: "`c` has shape `(..., N, N)` (row-major) or `(N,N,...)` (column-major)" — **correct**; `c` rank equals input rank and batch axes follow the device order (`L1/blas_impl/cho_factor.rs:9-13`; tests `SHARED/func_f64/cho_factor.rs:174-239`).
- Claimed: "the Cholesky factor of each square slice sits in its `uplo` triangle, and `uplo` says which" — **correct**; `uplo` is the resolved flag actually used, including the device-order default (`L1/blas_impl/cho_factor.rs:51-54,82`; `SHARED/func_f64/cho_factor.rs:36-74,245-312`).
- Claimed: "The other triangle is zero for an immutable input (the SciPy default)" — **correct for current SciPy ≥ 1.18.0**; the RSTSR rule is exactly `clean = a.is_ref()` (`L1/blas_impl/cho_factor.rs:55-57`). Version caveat: SciPy `v1.17.0` and earlier documented random data in the other triangle for `cho_factor`; SciPy `v1.18.0` changed `cho_factor`/`cholesky` to zero-initialize when `overwrite_a=False` (`git show v1.17.0:scipy/linalg/_decomp_cholesky.py` vs `v1.18.0`; current `~/Git-Others/scipy/scipy/linalg/_decomp_cholesky.py:144-149`). Recommendation: either keep the claim (bare "(the SciPy default)" is acceptable if the comparison pins current SciPy) or qualify "SciPy 1.18+"; do not flag it as an error. This supersedes an earlier note that treated the parenthetical as wrong.
- Claimed: "keeps the input's values when an owned or mutable input was factored in place" — **correct on success**, and also true for off-order owned/mutable (work-buffer write-back): the other triangle receives the original input values because the work buffer holds a copy of the full input and only the called triangle is overwritten (`L1/blas_impl/cho_factor.rs:69-82`; tests `SHARED/func_f64/cho_factor.rs:156-239`). Suggested wording: "keeps the input's values when an owned or mutable input is factored (in place or via write-back), on success." Memory-device failure default policy is an exception (failed slice NaN-filled; see §3.2); CPU failure leaves a partial factor. Neither affects the success-path contract.
- Claimed: "`cho_solve` reads only the `uplo` triangle of `c`" — **correct** (`L1/blas_impl/cho_solve.rs:33-35`; dirty-triangle test `SHARED/func_f64/cho_solve.rs:178-190`).
- Conversion claim: "fields are public; `(C, FlagUpLo)` converts both ways" — **correct** (`:827-842`); both conversions infallible.
- Missing/gaps worth adding:
  - `c` has the same dtype and rank as the input; fresh read-only `c` is contiguous in device order, owned/mutable `c` keeps the caller's layout/strides/padding.
  - rank ≥ 2 and square slice requirement; non-square → `InvalidLayout` (`L1/blas_impl/cho_factor.rs:58-67`); rank < 2 → `InvalidLayout`.
  - failure semantics: CPU `InvalidValue` (`Lapack POTRF (info = i)`), memory devices default NaN/poison with `Ok` or `InvalidValue` under `linalg_check_info`; Faer unavailable.
  - only the `uplo` triangle is read from the input; no Hermitian symmetry check; complex diagonal imaginary part ignored/unvalidated by POTRF.
  - `uplo` default depends on device order (RowMajor Lower / ColMajor Upper); the returned flag resolves it.
  - no Faer implementation; available on CPU BLAS + CUDA/HIP only.
  - `ChoFactorResult` declares no `#[derive(...)]` itself (no `Debug`/`Clone`/`PartialEq`; `:826-830`); tuple conversion is the escape hatch, and `C` may carry its own traits.
  - The existing module docs (`L1/blas_impl/cho_factor.rs:9-31`; CUDA `:11-32`) are mostly consistent; they carry the same version-sensitive "(the SciPy default)" phrase and omit the memory-device default-policy exception.

### 7.2 `LdlResult` (`L1/traits_def.rs:680-711`)

- Definition: `pub struct LdlResult<LU, D, Perm> { pub lu: LU, pub d: D, pub perm: Perm }` (`:695-699`); public fields; `From<(LU,D,Perm)>` and `From<LdlResult<LU,D,Perm>> for (LU,D,Perm)` (`:701-711`), infallible; no derives declared.
- Claimed: "`lu` is the permuted unit lower (or upper) triangular outer factor" — **correct** for the returned factor with `lu[perm, :]`; note `lu` itself is not triangular before applying `perm`, and its entries outside `lu[perm, :]`'s triangle are zero (`L1/ref_impl_blas.rs:2404-2464`; `check_ldl` tests).
- Claimed: "`d` carries 1x1 and 2x2 blocks (Hermitian, or symmetric for `hermitian=false`) in factored order" — **correct**, but incomplete: `d` is a dense N×N matrix (same shape as `a`), zero outside the blocks; for complex Hermitian, 2×2 blocks have conjugate off-diagonals and the diagonal is real (imaginary part dropped); for complex symmetric (`hermitian=false`), off-diagonals are equal (no conjugation) (`L1/ref_impl_blas.rs:2404-2432`; tests `SHARED/func_c64/ldl.rs:147-207`).
- Claimed: "`A = lu @ d @ luᴴ` (or `lu @ d @ luᵀ` for a complex symmetric input, `hermitian=false`)" — **correct**; verified by `check_ldl` in f64/c64 tests and construction. Note the relation uses the returned `lu` (unpermuted), while `lu[perm,:]` is the triangular outer factor; both facts should be stated together to avoid implying `A = lu[perm,:] d lu[perm,:]ᴴ`.
- Claimed: "`lu[perm, :]` is unit lower (or upper) triangular" — **correct**; `lu` has unit diagonal and `perm` is 0-based (`L1/ref_impl_blas.rs:2433-2464`; tests).
- Claimed: "With N the matrix size, `lu` and `d` have shape `(..., N, N)` and `perm` `(..., N)`, 0-based; under a column-major device the matrix axes lead." — **`perm` shape is wrong/incomplete for ColMajor**. `perm` has no matrix axes: it is built by `stack_shape(&batch_shape, &[n], order)` (`L1/blas_impl/ldl.rs:68-70`), so shapes are:
  - RowMajor: `lu`/`d` `(..., N, N)`, `perm` `(..., N)`.
  - ColMajor: `lu`/`d` `(N, N, ...)`, `perm` `(N, ...)`.
  - Evidence: `SHARED/func_f64/ldl.rs:234-263` (a `[2, 3]` batch of `5×5` matrices; RowMajor indexes `result.perm.i((i, j, ..))`, ColMajor indexes `result.perm.i((.., i, j))`, so ColMajor `perm` is `[5, 2, 3]`); `ENTRY/test_linalg_entries.rs:1466-1468,1515-1517` (`perm` shape `stacked_shape(order, &batch, &[3])`, which is `[3, batch...]` under ColMajor); `stacked_shape` helper at `:1400-1406`. This is a **must-fix** in both the type comment and the CPU/CUDA module docs (`L1/blas_impl/ldl.rs:8-13`; `CUDA/linalg/func_impl/ldl.rs:10-15` both repeat `perm` `(..., N)` without the ColMajor caveat).
  - Also missing: `perm` dtype is `usize`; `perm` rank is `rank(a)-1` (`D::SmallerOne`), not `rank(a)`.
- Claimed: "A slice whose `D` has an exactly-zero pivot factors completely: the result is singular, not an error." — **correct** for the intended LAPACK contract (`info > 0`; CPU ignores; CUDA/HIP `NegativeOnly`); tests `SHARED/func_f64/ldl.rs:188-229` / c64 `:211-227`. Caveat: a matrix that is singular but never hits an exact zero pivot may not be flagged; `info > 0` is exact-zero detection.
- Claimed: "The fields are public; `(LU, D, Perm)` converts both ways." — **correct** (`:701-711`).
- Missing/gaps worth adding: `uplo` defaults to Lower independent of device order; `hermitian` defaults to true; `a` is scratch (read-only copy; in-order owned/mutable destroyed; off-order mutable untouched); outputs are always fresh; no Faer; device availability; singular is silent; malformed ipiv CPU `InvalidValue`; HIP nonfinite guard and Hermitian refusal; CUDA Hermitian Xhetrf requirement; `d` dense/zero-filled; complex diagonal handling.

## 8. Cross-device failure-policy and support matrix

| Family | CPU BLAS | Faer | CUDA | HIP |
|--|--|--|--|--|
| `cholesky` | POTRF; `InvalidValue`; other triangle cleaned | LLT; `FaerError`; fresh | POTRF `AnyNonzero`; default NaN+poison / flag `InvalidValue` | same as CUDA; no POTRF nonfinite guard |
| `cho_factor` | POTRF; `InvalidValue`; clean iff read-only | — | POTRF `AnyNonzero`; same policy | same as CUDA |
| `cho_solve` | 2×TRSM; no info/singular error | — | 2×TRSM; no info | 2×TRSM; no info |
| `ldl` | SYTRF/HETRF; positive info ignored; malformed ipiv `InvalidValue` | — | SYTRF/HETRF; `NegativeOnly`; malformed ipiv clamped; complex Hermitian needs Xhetrf (CUDA 13.4) | real + complex symmetric; complex Hermitian refused; nonfinite full-operand `InvalidValue`; malformed ipiv clamped |
| `solve_symmetric` | SYSV/HESV; info>0 → `InvalidValue`; no condition warning | — | composed SYTRF+SYTRS / HETRF+HETRS; `AnyNonzero`; default NaN+poison / flag `InvalidValue`; complex Hermitian needs Xhetrf+Xhetrs (CUDA 13.4) | f32 solve supported; f64 RHS refused; c64/c32 symmetric RHS refused; complex Hermitian refused; factor-only f64/complex-symmetric supported; nonfinite full-operand guard |

- Default NaN+poison policy: failed slice NaN-filled (both triangles; `cholesky` and read-only `cho_factor` then clean the non-called triangle; `solve_symmetric` fails both outputs); first failure recorded per stream; call returns `Ok`. Under `linalg_check_info`: D2H read, `InvalidValue` with message `"{backend} linalg: {routine} failed at slice {i} (info = {v})"`, no poison record. Tests: `ENTRY/test_linalg_entries.rs:71-159,199-267,1355-1390`; HIP mirror.
- Poison query API is device-specific (`poisoned_f`); no status field on the solution/factor types. Docs must tell memory-device users how a failure is observed, or that enabling `linalg_check_info` restores the CPU-like error.
- HIP refusals occur before factorization and leave inputs unchanged (`HIP/tests/entry_develop/test_linalg_refusals.rs:1-100`); for f64/c64/c32 RHS solves, refusal precedes the nonfinite guard (which applies to factor-only/f32 paths and `ldl`).
- `rstsr/src/docs/array_api_standard_extension.md` already states: `solve_symmetric` not on Faer and HIP refuses f64/c64/c32 RHS solves (`:33-37`); `ldl` not on Faer, HIP refuses complex Hermitian, CUDA needs Xhetrf/Xhetrs (`:65-69`) — note `ldl` itself needs only `Xhetrf`, `Xhetrs` is for `solve_symmetric`; consider refining that sentence. `cho_factor`/`cho_solve` not on Faer (CPU BLAS+CUDA/HIP) (`:88-91`). `cholesky` is the Array API extension (`:5`). Cheatsheet rows: `np.linalg.cholesky` → `cholesky(&a)` lower and `(a, Upper)` (`rstsr/src/docs/cheatsheet_linalg.md:55-56`); no cho_factor/cho_solve/ldl/solve_symmetric rows yet.

## 9. Counterpart summary (provable differences, consolidated)

- **NumPy 2.5.2**: only `cholesky` (`upper=False` default; `(...,M,M)`; `LinAlgError`; no in-place/mutability). No `cho_factor`, `cho_solve`, `ldl`, `solve_symmetric` (`~/Git-Others/numpy/numpy/linalg/_linalg.py:790-857`; grep found no others).
- **Array API 2025.12 extension**: only `cholesky(x, *, upper=False)`; extension, not core standard; same shape/error semantics as NumPy; no other family (`~/Git-Others/array-api/spec/2025.12/extensions/linear_algebra_functions.rst:30,94`; stub `src/array_api_stubs/_2025_12/linalg.py:34`).
- **SciPy** (`dcd143708c`): all except `solve_symmetric`; defaults/options:
  - `cholesky(a, lower=False, overwrite_a=False, check_finite=True)`: default upper, always clean; RSTSR default device order (RowMajor lower), no overwrite/finite flags.
  - `cho_factor(a, lower=False, overwrite_a=False, check_finite=True)`: default upper; `overwrite_a=False` zeros other triangle (SciPy ≥1.18.0), `True` may leave random data; RSTSR mutability-based cleaning, stricter retention.
  - `cho_solve(c_and_lower, b, overwrite_b=False, check_finite=True)`: core-rank batch broadcasting; `?POTRS`; singular raises `ValueError`; RSTSR rank-relative batch rule, TRSM no singular error, no finite check.
  - `ldl(A, lower=True, hermitian=True, overwrite_a=False, check_finite=True)`: `perm` int32, `ComplexWarning` for nonzero diagonal imag; only info<0 raises; RSTSR `usize` perm, no warning, same singular silence, no finite check, mutability-based scratch.
  - `solve(a, b, ..., assume_a=None, transposed=False)`: auto-detect structure, `'sym'`/`'her'`/`'pos'` routes, `?SYTRF`+`?SYCON`+`?SYTRS` with condition estimate/`LinAlgWarning`, default `lower=False`, `transposed`; RSTSR `solve_symmetric` is always `?SYSV`/`?HESV`, no auto-detect/condition warning/transpose/pos path, device-order default. SciPy batch semantics core-rank rule differs from RSTSR.
- **LAPACK**: POTRF/POTRS/SYTRF/HETRF/SYSV/HESV as detailed per family; RSTSR exposes these routines on CPU and composes TRF/TRS on memory devices; RSTSR's `cho_solve` deliberately does not use POTRS.
- **Generic differences**: RSTSR's `For`/device-order axis convention (matrix axes last under RowMajor, first under ColMajor) vs NumPy/SciPy/Array API always-trailing batch axes; RSTSR's `FlagUpLo`/`FlagOrder` types; RSTSR's typed `RSTSRError` variants vs Python exceptions; no `check_finite`; mutability-based overwrite instead of `overwrite_*` hints; device failure policy on CUDA/HIP (default `Ok`+NaN+poison) has no Python analog.

## 10. Test inventory (cross-family)

- **Shared conformance body** (`SHARED/`), f64 and c64, compiled by all six CPU BLAS crates, CUDA, and HIP (subject to per-device module lists): `func_f64/{cholesky,cho_factor,cho_solve,ldl,solve_symmetric}.rs`, `func_c64/{cholesky,cho_factor,cho_solve,ldl,solve_symmetric}.rs`; helpers `func_f64/mod.rs`, `func_c64/mod.rs` (`DESTRUCTIVE_FAIL_IS_NAN`, `NONFINITE_FACTORIZATION_REFUSED`, `raising_device`, `general_solve_oracle`, `symmetric_solve_oracle`).
- **Device module lists** (for exclusions): CUDA f64 includes all five (`CUDA/tests/linalg_func/func_f64/mod.rs:23-47`); CUDA c64 includes all five (`func_c64/mod.rs:32-54`); HIP f64 includes cho_factor/cho_solve/cholesky/ldl but not solve_symmetric (`HIP/tests/linalg_func/func_f64/mod.rs:20-46`); HIP c64 includes cho_factor/cho_solve/cholesky but not ldl/solve_symmetric (`func_c64/mod.rs:25-51`). HIP flags: `DESTRUCTIVE_FAIL_IS_NAN=true`, `NONFINITE_FACTORIZATION_REFUSED=true` (f64); c64 has no such constants because its compiled modules don't use them. CUDA flags: `DESTRUCTIVE_FAIL_IS_NAN=true`, `NONFINITE_FACTORIZATION_REFUSED=false` (f64); c64 `DESTRUCTIVE_FAIL_IS_NAN=true`.
- **CPU test entry**: each CPU crate's `tests/linalg_func/` symlinks `SHARED` (e.g. `crates-device/rstsr-openblas/tests/linalg_func/func_f64/mod.rs`); `raising_device` on CPU returns the device itself (POTRF/SYSV errors are unconditional); `symmetric_solve_oracle` returns `Some` for CPU.
- **CUDA/HIP entry tests**: `ENTRY/test_linalg_entries.rs` (policy, f32/c32, ownership, empty systems, singular SYSV, `entries_own_what_the_cpu_result_owns`, LU/det/etc.), `ENTRY/test_linalg_policy.rs` (compute-rule residuals for solve/ldl/etc., `:459-471`), `HIP/tests/entry_develop/test_linalg_refusals.rs`, `test_linalg_nonfinite.rs`, `test_linalg_symmetric_coverage.rs`, `test_symmetric_solve_f32_c32.rs`, `test_linalg_entries.rs`.
- **Faer tests**: `rstsr-linalg-traits/tests/test_faer_func/func_f64.rs:12,26`, `func_c64.rs:24` for cholesky only; other families have no Faer tests (no impl).
- **Not covered** (useful for docs uncertainty):
  - Faer non-PD/rank/zero-size; Faer ColMajor; Faer c32/f32 cholesky.
  - CPU `cholesky` ColMajor; direct `cholesky` zero-size.
  - `cho_solve` singular factor on any device; `solve_symmetric` singular on CPU; `cho_solve`/`solve_symmetric` `DeviceMismatch`.
  - Mutable `cho_factor` failed-slice other-triangle content; mutable `cholesky` failed-slice content; multi-slice partial failure semantics.
  - `ldl` mutable padded/strided off-order input untouched (code-derived); CPU `ldl` malformed-ipiv path (internal).
  - `solve_symmetric` mutable `a` content explicitly asserted (stale comment; current tests only assert `b`).
  - Complex symmetric `ldl`/`solve_symmetric` on CUDA/HIP beyond the listed entry tests; HIP c32 symmetric factor-only.
  - CUDA complex Hermitian on pre-13.4 toolkits (tests assume Xhetrf availability; `F64_SYSV_SOLVE_SUPPORTED` gates HIP f64 only).
- `doc_draft` files for all five families exist in the worktree but are untracked/in-flight; they are not part of this inventory.

## 11. Uncertainties / untested claims (explicit)

- No build, test, or runtime execution was performed; all claims are static-source. I did not run `cargo`, Python, or any device test.
- LAPACK/vendor `info` values and exact behaviors (POTRF leading-minor index, SYTRF/SYSV singular detection, cuSOLVER/hipSOLVER `Xsytrs` behavior) are taken from LAPACK source/docs and RSTSR code/tests, not observed at runtime.
- SciPy version boundary: verified `v1.17.0` (random-data warning) vs `v1.18.0`/`v1.18.1`/pinned checkout (zero-filled when `overwrite_a=False`); the exact first release containing the C++ batching/zero-init change is `v1.18.0` by `git tag --contains df1bcf3e62`. If docs name a version, "SciPy ≥ 1.18" is the verified boundary.
- The stale `solve_symmetric` test comment (`SHARED/func_f64/solve_symmetric.rs:87`) and the wrong `DeviceMismatch` test comment (`SHARED/func_f64/cho_solve.rs:537-538`) are code/comment mismatches, not runtime failures; I did not edit them.
- `ChoFactorResult` "(the SciPy default)" is accurate for current SciPy; I recommend not changing the behavior claim, optionally adding the version qualifier. This supersedes any earlier note that flagged it as an error.
- The `LdlResult` `perm` ColMajor shape error is definite (code + tests); both the type comment and the CPU/CUDA module docs repeat the row-major-only shape.
- Exact `FaerError` text for non-PD and whether faer's `LltError` includes non-PD-only cases is not runtime-verified; RSTSR maps any `LltError` at `L1/faer_impl/cholesky.rs:51`.
- CUDA/HIP complex Hermitian `ldl`/`solve_symmetric` require CUDA 13.4+/Xhetrf; tests for CUDA c64 `ldl` and `solve_symmetric` assume the toolkit supports it. On toolkits without Xhetrf, the runtime result is `UnImplemented` (no test skip was found for those shared c64 modules).
- HIP refusal strings describe fixture-dependent observations for complex-symmetric RHS solves ("nrhs 1..=2 pass; finite synthetic controls pass for all nrhs"), but the code refuses all c64/c32 RHS solves; docs should describe the implemented refusal.
- Whether the reference implementation's "other triangle not referenced" guarantee holds on all vendor LAPACK/GPU libraries is assumed; RSTSR tests dirty the other triangle only for CPU/CUDA `cho_solve` and CPU `ldl`.
- `check_finite`/NaN behavior is unspecified by RSTSR; HIP's nonfinite guard is the only pre-call check and covers only SYTRF/SYSV (`ldl`/`solve_symmetric`).
- Worktree contains other agents' in-flight `doc_draft`/`tmp_l1*` files; this report treats them as non-evidence and did not audit them.

## 12. Existing-doc audit and doc-writer cautions

### 12.1 Existing module/entry docs (source, not rendered in `rstsr-linalg-traits` rustdoc)

- `L1/blas_impl/cholesky.rs:8-17`: says "The whole stack goes through `overwritable_convert` once"; code calls `overwritable_convert_with_order(a, order)` (`:39`) and per-slice ref impls (`:42-46`). Describes in-place vs work-buffer correctly.
- `L1/blas_impl/cho_factor.rs:1-31` (CUDA `:1-32`): shapes, default flag, clean/keep rule, input policy, error, zero-size and rank/non-square statements match code/tests; "(the SciPy default)" is version-sensitive (SciPy ≥ 1.18); failure wording is CPU-specific in the CPU file (`:25-26`) and memory-device-specific in the CUDA file (`:27-29`).
- `L1/blas_impl/cho_solve.rs:1-46` (CUDA `:1-48`): policy and forms match code/tests; shape section is row-major-only: `(1, N, K)` sharing advice applies to a stacked factor under RowMajor; under ColMajor it is `(N, K, 1)` and `b`'s rank must still be `rank(c)` or `rank(c)-1`. The "or in a contiguous work buffer written back into `b`" clause (`:39-40`) means **when the batch equals `batch_out` but the layout is off-order**; if the batch cannot broadcast, it is an `InvalidLayout` error, not a work-buffer fallback. The `DeviceMismatch` statement (`:41-42`) is accurate; the shared test comment claiming it is unwritable is wrong.
- `L1/blas_impl/ldl.rs:1-33` (CUDA `:1-40`): mostly accurate; `perm` shape `(..., N)` omits the ColMajor `(N, batch...)` form (same for `lu`/`d`); CUDA doc's singular/diagonal/malformed-ipiv notes are accurate; `L1/blas_impl/ldl.rs:26-27` "A singular slice is not an error: ... exactly-zero pivot" is the LAPACK exact-zero detection caveat (see §5.10).
- `L1/blas_impl/solve_symmetric.rs:6-19` (CUDA `:1-24`): "a is never written through" is correct; "a mutable `a` is factored from a per-slice copy" is roughly right (copies occur in the outer conversion and/or inside the SYSV builder) but the important guarantee is no write-through; "must already fit the broadcast batch" means **batch must equal `batch_out`** (`:44-49`), not merely be broadcastable; "b ... solved in place when its batch fits the broadcast batch, or in a contiguous work buffer written back by `clone_to_mut`" is imprecise: the work buffer is the off-order-layout path, and batch growth is an error (`L1/stack.rs:351-360`).
- `CUDA/linalg/func_impl/ldl.rs:28-38`: accurate device-specific notes (NegativeOnly, diagonal imaginary dropped/may steer pivoting, ipiv clamp, zero-size, rank/non-square); shares the `perm` shape omission.
- `CUDA/linalg/func_impl/solve_symmetric.rs:17-21`: accurate about `SYSV`/`HESV` composition and Xhetrf/Xhetrs requirement; shares the "fits"/"per-slice copy" wording.
- `L1/blas_impl/cho_factor.rs:30-31`, `cho_solve.rs:45-46`, `ldl.rs:33`, `solve_symmetric.rs` (no module-level See also): module links use `crate::linalg_auto_impl::...`, which is only valid in the CPU BLAS crates, not in `rstsr-linalg-traits`; when authoring family docs, link to the public anchor/trait names (`cholesky`, `cho_solve`, etc.) or use plain code names rather than those internal paths.

### 12.2 User-facing docs that touch this scope

- `rstsr/src/docs/array_api_standard_extension.md:5` (`cholesky` implemented); `:33-37` (`solve_symmetric` CPU BLAS + CUDA/HIP, not Faer; HIP refuses f64/c64/c32 RHS); `:65-69` (`ldl` CPU BLAS + CUDA/HIP, no Faer; HIP refuses complex Hermitian; "CUDA's complex Hermitian form needs `Xhetrf`/`Xhetrs`" — ldl needs `Xhetrf` only; `Xhetrs` is for `solve_symmetric`); `:88-91` (`cho_factor`/`cho_solve` CPU BLAS + CUDA/HIP, no Faer). These are consistent with code except the ldl `Xhetrs` detail.
- `rstsr/src/docs/cheatsheet_linalg.md:55-56`: `np.linalg.cholesky(a)` → `cholesky(&a)` (RowMajor lower) and `np.linalg.cholesky(a, upper=True)` → `cholesky((&a, Upper))`; correct for RowMajor/NumPy-default comparison; no rows for the other four families yet, and `:102-103` lists backend scope (CPU BLAS composites, `solve_symmetric`, LU family, `ldl`, `cho_factor`/`cho_solve`).

### 12.3 Doc-writing cautions (claims to avoid or qualify)

1. Do **not** say "SciPy's default" without qualification if the docs target a specific SciPy version; the `cho_factor` cleaning behavior changed in SciPy 1.18.0. Do not call the parenthetical wrong for current SciPy.
2. Do **not** state `perm` shape `(..., N)` and "matrix axes lead" without explicitly giving `(N, batch...)` for ColMajor in `LdlResult`/ldl docs.
3. Do **not** say `solve_symmetric` mutates/destroys `a`, or that mutable `a` is required for in-place solves; only `b` is a solution destination. Do not repeat the stale shared-test comment.
4. Do **not** describe `cho_factor`/`cho_solve` as available on `DeviceFaer`, or all five as available with default facade features.
5. Do **not** describe `cho_solve` as raising on a singular factor or as using `?POTRS` with info; it is two TRSMs. `cho_solve` cannot detect a singular factor.
6. Do **not** describe `solve_symmetric` as using `?SYTRF`+`?SYTRS` on CPU; CPU uses `?SYSV`/`?HESV` directly. CUDA/HIP compose TRF+TRS. Do not claim a condition estimate/`LinAlgWarning`, auto-detection, `assume_a`, or `transposed`.
7. Do **not** claim that `DeviceMismatch` is impossible or unwritable; it is reachable with same-type distinct device instances, though untested here.
8. Do **not** state that CUDA/HIP non-PD/non-singular failures always return `Err`; default policy is `Ok` with NaN + poison record; `linalg_check_info` raises. Also do not claim CPU failure cleans the buffer or rolls back previous slices.
9. Do **not** say `solve_symmetric`'s third positional bool is `lower`; it is `hermi`.
10. Do **not** describe `ldl`'s singular input as an error or promise exact-zero pivot detection for every singular matrix; and distinguish the `a` scratch semantics from `solve_symmetric`'s read-only `a`.
11. Do **not** describe `cho_solve`/`solve_symmetric` RHS batching in SciPy terms (core-rank fixed, trailing batch broadcast) without stating RSTSR's rank-relative rule and the `(1,N,K)`/`(N,K,1)` sharing trick.
12. Do **not** claim `cholesky`/`cho_factor` ignore the other triangle without mentioning that their *output* other triangle is zero for cleaned cases; also note complex diagonal imaginary parts are ignored by POTRF and unvalidated.
13. Do **not** claim HIP supports complex Hermitian `ldl`/`solve_symmetric`, f64 RHS `solve_symmetric`, or c64/c32 RHS `solve_symmetric`; cite the refusal rules.
14. For `solve_symmetric`/`cho_solve`, avoid saying "same as SciPy `cho_solve`" or "same as SciPy `solve`"; summarize the provable differences in §9.
15. For result types, add the missing items from §7 rather than only rephrasing existing prose; `ChoFactorResult` and `LdlResult` have no `#[derive]`s of their own.

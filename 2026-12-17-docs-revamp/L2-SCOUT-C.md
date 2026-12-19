# L2-SCOUT-C — read-only fact pack: `lstsq`, `matrix_rank`, `pinv` and their result/tolerance types

Scout: `phase3-l2-writer/l2-scout-c` (read-only). Date of scouting: 2026-12-19 (Asia/Shanghai).
Report file: this file only, in `rstsr-improve-trajectory/2026-12-17-docs-revamp/`. No file inside
`rstsr/` was created, edited, built, or tested; **no `cargo`, no test run, no git-mutating command**
was executed in `rstsr/`. Only reads, plus an isolated `rustc` literal-inference check under
`/tmp/l2scout_c/` (not against rstsr).

## 0. Scope, repo state, method, reference versions

**Repo under scouting:** `/home/a/rstsr_pack/rstsr`, HEAD `0ae9b915`, branch `261217/docs-revamp`.

**Working tree is being edited concurrently by the L2 writer.** At the time of the final reads
(~01:30 Asia/Shanghai) `git status` showed: `M rstsr-linalg-traits/src/traits_def.rs` (+313/−87 at
that moment), untracked `src/docs/{eig,eigvals}.md` and `tests/doc_draft/{eig,eigvals,lstsq,schur,svd,svdvals}.rs`.
During scouting the writer already added/rewrote docs for `PinvResult`, `PinvRtol`, `LstsqResult`
and `MatrixRankRtol` and corrected the `1e-8` literal claim. **Line numbers in
`rstsr-linalg-traits/src/traits_def.rs` drifted repeatedly (e.g. `PinvResult` moved 568 → 595,
`LstsqResult` 707 → 765); re-anchor by item name for that file.** All other cited files were not
being edited and their line numbers were stable as read. At the last check the three family rows
(`lstsq`, `matrix_rank`, `pinv`) were still `[]` in all three duplicate tables and
`rstsr-linalg-traits/src/docs/{lstsq,matrix_rank,pinv}.md` did not exist yet.

**Evidence vocabulary used below:**
- *tested* = asserted by checked-in test source (I read it; I did not execute it).
- *source* = read from implementation; no test found for that exact claim.
- *untested* = no test found and nothing executed.
- *reference* = read from a pinned reference checkout (or, where explicitly labelled, probed with
  the locally installed Python packages; versions differ from the pinned checkouts and are named).

**Citation key (all RSTSR paths repo-relative):**

| Short | Path |
|--|--|
| `L2` | `rstsr-linalg-traits/src` |
| `BT` | `rstsr-blas-traits/src` |
| `SHARED` | `rstsr-blas-traits/src/blas_tests_impl/linalg_func` |
| `CUDA` | `crates-device/rstsr-cuda/src` |
| `CUDA_T` | `crates-device/rstsr-cuda/tests` |
| `ENTRY` | `crates-device/rstsr-cuda/tests/entry_develop` |
| `HIP_T` | `crates-device/rstsr-hip/tests` |
| `Faer_t` | `rstsr-linalg-traits/tests/test_faer_func` |

`crates-device/rstsr-hip/src/linalg` is a symlink to `../../rstsr-cuda/src/linalg` (and HIP tests
symlink to CUDA tests); shared files carry `cfg(rstsr_hip)` arms. HIP linalg module docs are
`CUDA/linalg/hip-doc.md`, CUDA's are `CUDA/linalg/doc.md`. `rstsr-linalg-traits/src/faer_impl` is
gated by `#[cfg(feature = "faer")]` (`L2/lib.rs:10-11`).

**Reference versions (pinned checkouts under `~/Git-Others`):**

| Reference | Version / commit | Notes |
|--|--|--|
| NumPy | `48fecee545`, v2.5.2, 2026-08-08 | `numpy/linalg/_linalg.py` |
| SciPy | `dcd143708c`, `v0.17pre-24605-gdcd143708c`, 2026-12-17 | `scipy/linalg/_basic.py`, `scipy/linalg/src/batched_linalg/` |
| LAPACK | `6ec7f2bc4`, v3.12.1, 2024-12-03 | `SRC/dgelsd.f`, `SRC/dlalsd.f` |
| Array API | `ff497ed8`, `2023.12-103-gff497ed8`, 2026-07-22 | `_2024_12/linalg.py`, `_2025_12/linalg.py`, `_draft/linalg.py` |
| Array API tests | `6c0b59f`, `2026.09.08-4-g6c0b59f`, 2026-09-15 | `array_api_tests/test_linalg.py` |
| faer | 0.24.4 (cargo registry) | pinned `faer` dependency |
| CuPy | `3988a7ca3` | **not used**: CuPy has no matching `lstsq`/matrix_rank/pinv reference role here |

Installed Python probes (explicitly not the pinned checkouts): numpy 2.5.4, scipy 1.18.1. They are
cited only where marked "installed probe" and never override the pinned source.

---

## Headline facts (writer-critical, each cited below)

1. **All three families are missing their docs right now**: rows for `lstsq`/`matrix_rank`/`pinv`
   are `[]` in all three tables (trait inline doc, `_f` inline doc, `include_str!` anchor doc), and
   `L2/docs/{lstsq,matrix_rank,pinv}.md` do not exist. Pattern to follow: existing families, e.g.
   `inv`/`qr`/`svd` rows in `L2/traits_def.rs` and `L2/docs/inv.md` etc.
2. **Public free functions `lstsq`/`matrix_rank`/`pinv` are panic wrappers**:
   `pub fn func(...) -> Out { Args::func(args) }`, trait default `fn func(self) -> Out {
   Self::func_f(self).rstsr_unwrap() }`, and `rstsr_unwrap` panics on every `Err`
   (`L2/traits_def.rs` tables 1–3; `rstsr-common/src/error.rs:102-124`). `_f` variants return
   `Result`. Every "Errors" condition below is therefore a panic in the non-`_f` form and an `Err`
   in `_f`; the panic message is wrapped (`RSTSR Error ...`), not just the bare error text.
3. **Device availability is not uniform.** `lstsq`: six CPU BLAS + CUDA + HIP only — **no
   `DeviceFaer`, no `DeviceCpuSerial`** (missing trait impl ⇒ compile error). `matrix_rank` and
   `pinv`: `DeviceFaer`, six CPU BLAS, CUDA, HIP; **no `DeviceCpuSerial`**. (`L2/blas_impl/*`,
   `L2/faer_impl/*`, `CUDA/linalg/func_impl/*`; `rstsr-linalg-traits/Cargo.toml`.)
4. **`pinv((x, rtol))` (2-tuple tolerance) and `PinvRtol` are `DeviceFaer` only.** CPU BLAS and
   CUDA/HIP accept only `pinv((x, atol, rtol))`, `pinv(&x)`, `pinv(x)`, `pinv(x.view())`. There is
   no `TensorMut` form anywhere. (`L2/faer_impl/pinv.rs:199-213`; `L2/blas_impl/pinv.rs:56-128`;
   `CUDA/linalg/func_impl/pinv.rs:68-140`.)
5. **Third `lstsq` argument is `rcond: T::Real`, not a driver**: no `lstsq((a,b,None))`, no driver
   string, no 4-tuple, no args builder, no `overwrite_*`/`check_finite` flags. (`L2/blas_impl/lstsq.rs:128-208`;
   `CUDA/linalg/func_impl/lstsq.rs:160-240`.)
6. **`lstsq` default `rcond = eps * max(M, N)`** (CPU BLAS and CUDA/HIP), matching NumPy, **not
   SciPy** (`scipy.linalg.lstsq(cond=None)` is bare `eps`; `scipy/linalg/_basic.py:1476`). The
   discrimination is unit-tested on CUDA (`CUDA/linalg/ref_impl_blas.rs:1155-1170`). Explicit
   `rcond <= 0` or `>= 1`: CUDA/HIP clamp to `eps`; CPU passes it to LAPACK where `DLALSD` clamps
   `<= 0` and `>= 1` to `eps` (reference), but measured vendor behavior can differ (`SHARED/func_f64/lstsq.rs:66-76`
   comment records 511..=512 accepted; see §2.4). NaN `rcond` is rejected before any allocation or
   driver call (`L2/blas_impl/lstsq.rs:62-64`; `CUDA/linalg/func_impl/lstsq.rs:76-78`).
7. **`pinv` and `matrix_rank` defaults**: `atol = 0`, `rtol = eps * max(M, N)` of the input's real
   dtype (`T::Real`); rank counts singular values **strictly greater** than the cutoff. `pinv`'s
   default matches SciPy/Array API, **not** NumPy's legacy `rcond = 1e-15` default; passing NumPy
   `rtol=None` selects the same `max(M,N)*eps` rule (`numpy/linalg/_linalg.py:2230-2237, 2154-2190`).
8. **`PinvResult.rank` is one scalar `usize` = the largest per-matrix rank in the stack**, on all
   devices; `matrix_rank` returns one rank per matrix; `LstsqResult.rank` is a usized batch tensor
   (0-d for a single matrix). (`L2/blas_impl/pinv.rs:10-11,35-49`; `CUDA/linalg/func_impl/pinv.rs:47-65`;
   `L2/faer_impl/pinv.rs:56-57`; `ENTRY/test_linalg_entries.rs:448`; `SHARED/func_f64/pinv.rs:25-58`.)
   SciPy's `pinv(..., return_rank=True)` returns per-matrix ranks instead (`scipy/linalg/_basic.py:1628-1640`;
   installed probe on a batched input returned `[2, 0]`), so callers wanting per-matrix ranks must
   use `matrix_rank`; NumPy's `pinv` returns no rank at all.
9. **`PinvResult` is not exported in any prelude** (`L2/prelude.rs` "structs" list has
   `LstsqResult`, `PinvRtol`, `MatrixRankRtol` but omits `PinvResult`; `L2/lib.rs` has no root
   re-export). It is nameable only as `rstsr_linalg_traits::traits_def::PinvResult` (or
   `prelude_dev`), yet it is the return type of every `pinv` call and is listed as user-facing in
   `rstsr/src/docs/cheatsheet_linalg.md:24` and the tracking CSV. Doc examples should not write
   `use rt::linalg::PinvResult`; destructure `PinvResult` as `(pinv, rank)` or use fields. This is an
   export/API gap outside the doc-only change policy — report to main rather than fix in docs.
10. **`pinv` rank-deficient slice can report `rank = m` in `PinvResult`**: `rank` is the max over
    slices, so a stack with one full-rank slice reports that maximum even if another slice is
    rank-deficient (`SHARED/func_f64/pinv.rs:25-58`). Individual slice ranks are only observable via
    `matrix_rank`.
11. **Residual rule (`lstsq`)**: tall full-rank slice (`M > N && rank == N`) ⇒ column sums of
    squares of `b - a x` (real dtype); tall `rank < N` ⇒ `NaN` (per RHS column; a single 0-d `NaN`
    for vector `b`); `M <= N` ⇒ empty with a zero-length RHS axis (`batch ++ [0]` RowMajor,
    `[0] ++ batch` ColMajor); `n == 0 < m` ⇒ column sums of `|b|²`; vector `b` with `M > N` ⇒
    residual shape is the batch (0-d when unbatched). Matches SciPy's rules for unbatched/stacked
    matrix/1-D cases (`scipy/linalg/_basic.py:1445-1520`); NumPy returns a 1-D empty array for both
    tall rank-deficient and wide cases (`numpy/linalg/_linalg.py:2552-2558`).
12. **Order is not cosmetic.** Matrix axes are the trailing two under `RowMajor` and the leading
    two under `ColMajor`; batch axes are the rest; all shapes, tolerance broadcasting and output
    layouts follow that convention. `LstsqResult`'s doc must keep its Row/Col shape notice; `pinv`
    and `matrix_rank` docs need the same warning form. Numeric tolerance broadcasting is right
    aligned under RowMajor, left aligned under ColMajor (`rstsr-common/src/layout/broadcast.rs:31-37`).
13. **CUDA/HIP `lstsq` is a normal-range GESVD + matmul composite**, not vendor GELSD: thin GESVD,
    no scaling/equilibration, no driver selection, one host read of `s` per non-zero slice (four
    with `linalg_check_info`), poison/default NaN-fill vs checked `InvalidValue` on GESVD failure,
    an invalid-`S` guard, and a documented normal-range contract (`CUDA/linalg/doc.md:565-639`).
    It cannot serve ill-conditioned/out-of-range inputs; row-major GESVD operands taller than
    2 097 120 rows are refused (`CUDA/linalg/doc.md:594-596`).
14. **No NaN/Inf input pre-check exists in any of the three families on any device**; no
    `check_finite` equivalent; negative/NaN/Inf tolerances are not validated. Consequences are
    device- and path-dependent; one Faer `pinv` path can panic on a NaN singular value
    (`L2/faer_impl/pinv.rs:44`), and CPU/CUDA `pinv` differ in NaN-s fold semantics (CPU
    `ext_max` propagates NaN, CUDA host fold `Float::max` ignores it; see §8.6). All untested.
15. **Unvalidated-count nuance for array tolerances**: BLAS/CUDA `matrix_rank` reject an rtol whose
    broadcast exceeds the batch up front (`L2/blas_impl/matrix_rank.rs:46-57`;
    `CUDA/linalg/func_impl/matrix_rank.rs:51-62`); Faer `matrix_rank`/`pinv` only broadcast-check
    up front and enforce exact batch shape only for non-empty slices through `into_broadcast_f`
    (`L2/faer_impl/matrix_rank.rs:52-55,82`; `L2/faer_impl/pinv.rs:96-108,119`). With a zero-size
    matrix axis, a broadcast-compatible-but-larger tolerance is therefore accepted on Faer and
    rejected on BLAS/CUDA (source; untested; the shape produced still follows the batch shape).
16. **Pre-existing type docs were recently updated by the writer** (PinvResult added, PinvRtol
    device-scoped and literal claim corrected, LstsqResult order/rank/residual wording added,
    MatrixRankRtol literal claim corrected). Remaining doc issues I found are listed in §12;
    notably: precision of "any other shape must broadcast to the batch shape" for the Faer empty
    case (§15), the missing `PinvResult` export (§9), and no guarantee that `lstsq`'s anchor doc
    mentions the CPU-wide vs CUDA-wide mutable-`a` asymmetry (§3, §12).

---

## 1. Accepted call forms and overload resolution

### 1.1 Generated public surface (`L2/traits_def.rs`)

- Three `duplicate!` tables each iterate the same family rows and generate:
  1. the per-family API trait `pub trait <Family>API<Inp> { type Out; fn func_f(self) -> Result<Self::Out>; fn func(self) -> Self::Out }` (default `func` is `func_f().rstsr_unwrap()`);
  2. the free fallible wrapper `pub fn <family>_f<Args, Inp>(args: Args) -> Result<<Args as <Family>API<Inp>>::Out>`;
  3. the free panic wrapper `pub fn <family><Args, Inp>(args: Args) -> <Args as <Family>API<Inp>>::Out`, with docs supplied by the `docs` column (`#[doc = include_str!("docs/<family>.md")]`).
  See the `LinalgAPI`/`func_f`/`func` bodies and the three `LstsqAPI`/`MatrixRankAPI`/`PinvAPI` rows in
  `L2/traits_def.rs` (rows were at 53/59-60, 108/114-115, 159/165-166 at the last read; re-anchor by
  name). Existing families show the pattern: trait and `_f` get short inline docs, the panic
  wrapper gets the full `include_str!` anchor doc.
- `rstsr_linalg_traits::prelude` re-exports functions `lstsq`, `lstsq_f`, `matrix_rank`,
  `matrix_rank_f`, `pinv`, `pinv_f`, traits `LstsqAPI`, `MatrixRankAPI`, `PinvAPI`, and structs
  `LstsqResult`, `PinvRtol`, `MatrixRankRtol` (`L2/prelude.rs`, lines 4-5, 11-22, 24-30 as read;
  `PinvResult` absent). The facade `rstsr::prelude::linalg::*` re-exports these
  (`rstsr/src/prelude.rs:173-177`); docs use `rt::linalg::`.
- `L2/lib.rs:7` makes `stack` public (`rstsr_linalg_traits::stack::{lstsq_plan, stack_split_shape,
  stack_shape, ...}`); `L2/lib.rs:10-11` gates `faer_impl`.

### 1.2 `lstsq` call forms (CPU BLAS, CUDA, HIP; absent on Faer / CPU-serial)

Per device, two tuple shapes × 16 input-kind pairs = **32 impls** (`L2/blas_impl/lstsq.rs:128-208`;
`CUDA/linalg/func_impl/lstsq.rs:160-240`; HIP shares the CUDA source):

| Form | Accepted `a` and `b` | Notes |
|--|--|--|
| `lstsq((a, b))` / `lstsq_f((a, b))` | each ∈ {`&TensorAny<R,T,Dev,D>`, `TensorView`, `TensorMut`, `Tensor`} | 16 pairs |
| `lstsq((a, b, rcond))` / `lstsq_f((a, b, rcond))` | same 16 pairs, `rcond: T::Real` | 16 forms; **no** `None`, no driver string, no 4-tuple |

- `a` must be at least 2-D, `b` at least 1-D (`L2/stack.rs:152-167, 271-279`).
- Trait bounds differ by device:
  - CPU BLAS: `T: BlasFloat, T::Real: FromPrimitive, D1,D2: DimAPI, DeviceBLAS: LapackDriverAPI<T>` (`L2/blas_impl/lstsq.rs:147-160,187-200`).
  - CUDA: `T: CudaBlasFloat<Real: CudaDType>, T::Real: FromPrimitive + CudaBlasFloat + ReduceAcc + Float, D1,D2: DimAPI, DeviceCuda: CusolverGesvdDriverAPI<T>` (`CUDA/linalg/func_impl/lstsq.rs:160-174,200-214`).
- `lstsq_f` is the fallible entry; `lstsq` panics on any error (`rstsr-common/src/error.rs:102-124`).
- No `LstsqArgs` builder, no `DeviceFaer` impl, no `DeviceCpuSerial` impl.
- Non-forms (compile errors): `lstsq((a, b, None))`, `lstsq((a, b, "gelsd"))`, `lstsq(a, b)`, 4-tuples, `lstsq` on `DeviceFaer`/`DeviceCpuSerial`. A pair on different backend types (e.g. an OpenBLAS `a` with a CUDA `b`) does not resolve to any single impl family; a pair on the same backend type but different physical devices is caught at runtime by `DeviceMismatch` (`"lstsq: a and b are on different devices"`).

### 1.3 `matrix_rank` call forms (all three device families)

| Form | Accepted first arg `x` | Second argument |
|--|--|--|
| `matrix_rank(x)` / `matrix_rank_f(x)` | `&TensorAny`, `TensorView`, `Tensor` | — |
| `matrix_rank((x, rtol))` / `matrix_rank_f((x, rtol))` | same three | `A: TryInto<MatrixRankRtol<T::Real, Dev>>`, `A::Error: Into<Error>` |

- CPU BLAS `L2/blas_impl/matrix_rank.rs:99-129` (bare) and `:117-130` (with tolerance); CUDA
  `CUDA/linalg/func_impl/matrix_rank.rs:118-151`; Faer `L2/faer_impl/matrix_rank.rs:99-144`.
  Bound includes `D: DimAPI + DimSmallerOneAPI` + `D::SmallerOne: DimAPI` on BLAS/CUDA because the
  output is a rank tensor over the batch only (the inner output dim is the batch dim); Faer's
  `D: DimAPI` (`:100-106,125-131`).
- Accepted tolerance spellings (all devices): scalar `T::Real` (unsuffixed literal in direct
  position infers to `T::Real`; a typed f64 value only works for f64/c64 inputs), 0-d or n-d
  `Tensor<T::Real, Dev, IxD>` owned, `()`, `None` (via `Option<()>`), or a `MatrixRankRtol` value.
- Non-forms: `TensorMut` first arg, `&Tensor` tolerance, `Option<f64>`/`Some(1e-8)`, `matrix_rank((x, 1e-8_f64))` on
  f32 input, `<2`-D inputs (runtime `InvalidLayout`), `DeviceCpuSerial`.

### 1.4 `pinv` call forms (device-dependent!)

| Device | Accepted forms |
|--|--|
| CPU BLAS | `pinv(&x)`, `pinv(x)`, `pinv(x.view())`, `pinv((&x, atol, rtol))`, `pinv((x, atol, rtol))`, `pinv((x.view(), atol, rtol))`; `x` has `D: DimAPI + DimSmallerOneAPI`, `D::SmallerOne: DimAPI`; **no** 2-tuple tolerance, **no** array tolerance, **no** `PinvRtol`, **no** `TensorMut` (`L2/blas_impl/pinv.rs:56-128`) |
| CUDA / HIP | same six spellings, same `DimSmallerOneAPI` bounds; no 2-tuple, no array tolerance, no `TensorMut` (`CUDA/linalg/func_impl/pinv.rs:68-140`) |
| `DeviceFaer` | the same six spellings (with `D: DimAPI` only) **plus** `pinv((x, rtol))` for `x ∈ {&TensorAny, TensorView, Tensor}` and `rtol: TryInto<PinvRtol<T::Real, DeviceFaer>>` — scalar `T::Real`, tensor, `()`, `None`, or a `PinvRtol` value (`L2/faer_impl/pinv.rs:159-213`) |

- `_f` forms return `Result<PinvResult<...>>`; infallible names panic on errors.
- Non-forms for CPU/CUDA: `pinv((&x, 1e-3))`, `pinv((&x, None))`, `pinv((&x, ()))`,
  `pinv((&x, rtol_array))`; all compile only on Faer. `pinv(x.view_mut())` fails everywhere.
- `PinvResult` output preserves the input dimension type `D`: BLAS/CUDA `type Out =
  PinvResult<Tensor<T, Device, D>>` with `D: DimAPI + DimSmallerOneAPI` (`L2/blas_impl/pinv.rs:68`;
  `CUDA/linalg/func_impl/pinv.rs:77`); Faer `D: DimAPI` (`L2/faer_impl/pinv.rs:185,207`). So
  `pinv(&a_ix2)` is `Ix2`, `pinv(&a_ixd)` is `IxD`.

### 1.5 Scalar literal inference for tolerances

Verified with a standalone `rustc` test (`/tmp/l2scout_c/infer.rs`) modelling the bound
`A: TryInto<R32>` with `From<f32> for R32` only: `call(1e-8)` infers `f32`; `let v: f64 = 1e-8;
call(v)` fails. Therefore, in direct call position an unsuffixed float literal adopts the input's
real type. This matches the current doc sentence ("with an `f32` input a bare literal such as
`1e-8` infers to `f32`, while a typed `f64` value does not convert") for
`PinvRtol`/`MatrixRankRtol` and also applies to `lstsq`'s third argument and to the `atol`/`rtol`
scalars of the `pinv((x, atol, rtol))` form (both are plain `T::Real` parameters). A previous
draft claim that "a bare `1e-8` is `f64` and does not convert" was wrong for literals and has
since been corrected in the working tree. A variable/expression typed `f64` still fails for f32
inputs; suffixing `_f32` is always safe. (Docs-only inference; not compiled against rstsr here.)

### 1.6 Trait/extraction details

- `matrix_rank`/`pinv` do **not** accept `TensorMut` (unlike `lstsq`, whose `a`/`b` both accept it;
  `lstsq` may consume a mutable/owned `a`, `matrix_rank`/`pinv` only read).
- `lstsq` accepts `b: TensorMut` but never writes `b` (tested; §3.2).
- Free functions take a single tuple argument (`Args`); there are no positional multi-argument
  free functions, no builder/args struct, no keyword arguments.

---

## 2. Tolerance, cutoff and rank rules

### 2.1 Common cutoff

For all three families the effective rank of a slice is the number of singular values `s_i`
satisfying `s_i > cutoff`. Equivalently, the descending singular-value prefix is counted; exact
equality with the cutoff is excluded. Cutoffs are `rtol * s_max` (plus `atol` for the 3-tuple `pinv`
form and `PinvRtol`, where `atol` is absent/0).

| Family | Default cutoff | Basis |
|--|--|--|
| `lstsq` | `rcond * s_max`, default `rcond = eps * max(M, N)` | `L2/blas_impl/lstsq.rs:58-61`; `CUDA/linalg/func_impl/lstsq.rs:72-75`; `CUDA/linalg/ref_impl_blas.rs:965-968`; `L2/stack.rs` plan uses slice `m,n` |
| `matrix_rank` | `rtol * s_max`, default `rtol = eps * max(M, N)` | `L2/blas_impl/matrix_rank.rs:69`; `CUDA/linalg/func_impl/matrix_rank.rs:74`; `L2/faer_impl/matrix_rank.rs:67` |
| `pinv` | `atol + rtol * s_max`, default `atol = 0`, `rtol = eps * max(M, N)` | `L2/faer_impl/pinv.rs:20-50`; `CUDA/linalg/ref_impl_blas.rs:863-883`; `L2/blas_impl/ref_impl_blas.rs:1841-1861` |

`eps` is `T::Real::epsilon()` (the input's real dtype epsilon, f32 for f32/c32, f64 for f64/c64);
`M, N` are the per-slice matrix dims, so the default is per slice and the same formula is recomputed
for every slice. The defaults are consistent with Array API (`max(M,N)*eps`:
`array-api/_2024_12/linalg.py:402,462`) and SciPy's `pinv` (`scipy/linalg/_basic.py:1620-1626`);
`matrix_rank` matches NumPy's default (`numpy/linalg/_linalg.py:2134-2136`). `lstsq`'s default
matches NumPy (`numpy/linalg/_linalg.py:2525-2526`) but differs from SciPy's `cond=None` (bare
`eps`; `scipy/linalg/_basic.py:1476`). That difference is directly visible in a graded 8×5 spectrum:
the CUDA unit test `lstsq_default_cutoff_discriminates_from_eps` pins rank 1 under default
`eps*8` where `eps` would give rank 2 (`CUDA/linalg/ref_impl_blas.rs:1155-1170`).

### 2.2 `pinv`

- Cutoff: `val = atol + rtol * s_max`; rank = strict descending prefix `# {s_i > val}`; the
  pseudoinverse uses only the first `rank` singular values and zeros beyond:
  `v[:, :rank] @ diag(1/s[:rank]) @ u[:, :rank]^H` (`L2/faer_impl/pinv.rs:20-50`, line 49; CPU
  `L2/blas_impl/ref_impl_blas.rs:1841-1861`; CUDA `CUDA/linalg/ref_impl_blas.rs:863-883`). The tail is
  zeroed by truncation, not by dividing and then zeroing; zeroing a retained `1/s` would require
  s=0, which is never retained unless `atol < 0`.
- `atol` exists only in `pinv((x, atol, rtol))`; the 2-arg Faer form sets `atol = 0`
  (`L2/faer_impl/pinv.rs:80,129,141`). `PinvRtol::None`/`()`/`None` select `atol = 0, rtol =
  max(M,N)*eps`; `PinvRtol::Float(f)` selects `atol = 0, rtol = f`; `PinvRtol::Array(t)` selects one
  `rtol` per matrix with `atol = 0`.
- Rank-deficient slices: cutoff defines the retained singular values; output zeros in the null
  space; `PinvResult.rank` is the stack maximum, not per slice (§Headline 8/10). Faer test only
  checks `rank == m` on a rank-deficient slot; `SHARED/func_f64/pinv.rs:25-58` asserts it on a
  stack where one slot is rank-deficient.
- No NaN/Inf/negative tolerance validation: negative `atol` makes `val` negative and can retain
  zero singular values (`0 > val`), giving rank up to `min(M,N)`; negative `rtol` similarly;
  `atol`/`rtol` NaN makes every comparison false → rank 0; `+inf` rtol → `val = inf` (or NaN when
  `s_max == 0`) → rank 0; `-inf` rtol → `val = -inf` → rank counts zeros too. SciPy rejects negative
  `atol`/`rtol` with `ValueError` (`scipy/linalg/_basic.py:1622-1623`). Untested in rstsr.

### 2.3 `matrix_rank`

- Rule: count `s_i > rtol * s_max` (`L2/blas_impl/matrix_rank.rs:73-89`). No Hermitian/symmetric
  shortcut: it always runs the SVD path (`L2/blas_impl/matrix_rank.rs:10-11`;
  `L2/faer_impl/matrix_rank.rs:9-10`; tested for complex Hermitian pairs in `SHARED/func_c64/matrix_rank.rs`).
- Tolerance forms as in §1.3; `()`/`None`/default all mean `max(M,N)*eps`.
- Array tolerance: device must match (`DeviceMismatch`), and its broadcast must equal the batch
  shape (BLAS/CUDA up front; Faer on non-empty slices, see §8.5). For non-empty matrices the
  tolerance is broadcast to the batch and expanded along the singular-value axis; no clipping to
  non-negative values is done.
- Empty/zero-size input: returns `zeros(batch_shape)` without SVD, but validates an array tolerance
  first (tested: `SHARED/func_f64/matrix_rank.rs:112-135`, `Faer_t/func_f64.rs:887-912`).

### 2.4 `lstsq`

- `rcond` is scalar `T::Real` shared by all slices.
- NaN `rcond`: `InvalidValue "lstsq: rcond must not be NaN"`, raised after device/plan validation
  and before allocation/conversion/GESVD (CPU `L2/blas_impl/lstsq.rs:62-64`; CUDA
  `CUDA/linalg/func_impl/lstsq.rs:76-78`; CUDA ref guard also `CUDA/linalg/ref_impl_blas.rs:983-985`;
  CPU GELSD builder `BT/lapack_lstsq/gelsd.rs:65-67`). Tested on CUDA before GESVD
  (`CUDA_T/test_linalg_lstsq.rs:1548-1580`) and CPU (`SHARED/func_f64/lstsq.rs:413-457`).
- Default when omitted: `eps * max(M,N)`.
- Degenerate `rcond`:
  - CUDA/HIP composite: `rcond <= 0 || rcond >= 1` clamped to `T::Real::epsilon()`
    (`CUDA/linalg/ref_impl_blas.rs:893-900`; unit test `:1066-1089`); rank then strict prefix above
    `eps * s_max` (`:902-921`, unit tests `:1092-1127`).
  - CPU BLAS: the raw `rcond` is passed to LAPACK `?gelsd`; the reference `DLALSD` clamps `<= 0`
    and `>= 1` to `eps` (`~/Git-Others/lapack/SRC/dlalsd.f:232-240`), but vendor LAPACK behavior on
    degenerate `rcond` is not guaranteed to match; the shared test requires only that rank be in
    `511..=512` and records that oneMKL 2026.2 counts all nonzero singular values (512) while
    reference LAPACK clamps to eps (511) (`SHARED/func_f64/lstsq.rs:66-76`, `:460-483`). Default
    `eps*max` can reach/exceed 1 for huge `m`; CUDA test `lstsq_rank_default_cutoff_above_one_is_clamped`
    pins the clamp (`CUDA/linalg/ref_impl_blas.rs:1143-1150`; `CUDA_T/test_linalg_lstsq_cuda.rs:19-44`).
- `rcond` in `(0, 1)`: strict `s_i > rcond*s_max`; exact boundary excluded (LAPACK `RANK` count
  `S(i) > TOL`; CUDA guard test `:1092-1114`).
- `s` is returned descending; CPU returns LAPACK's `s`; CUDA returns GESVD's `s` unchanged.
- Zero-size/empty inputs bypass the driver and return synthesized outputs (§4.2, §7.2); NaN `rcond`
  is still rejected first.

### 2.5 Where tolerance defaults are computed relative to validation

- `lstsq`: device check → plan/shape check → `rcond` default/NaN check → output allocation → stack
  loop. On CUDA the loop wraps each slice with `with_slice_index`; GESVD info errors are attributed
  to the slice only on CUDA/HIP (`CUDA/linalg/func_impl/lstsq.rs:59-95,160-240`; CPU has no slice
  attribution).
- `matrix_rank`: plan → rtol device/shape validation → empty short-circuit → SVD/tolerance/rank.
- `pinv`: plan → (Faer array-rtol device/compat checks) → empty short-circuit → SVD/rank.

---

## 3. Ownership, scratch and in-place behavior

### 3.1 Common machinery

`overwritable_convert_with_order` (`rstsr-core/src/tensor/tensor_mutable.rs:227-247`):
- immutable input → freshly allocated owned copy;
- mutable input contiguous in the required device order → `Mut` alias (consumed in place);
- mutable but off-order/otherwise → `ToBeCloned` working copy (no write-back; nothing calls
  `clone_to_mut` on the GESDD/GESVD/GELSD builders: `BT/lapack_svd/gesdd.rs:43-122`,
  `BT/lapack_lstsq/gelsd.rs:84-131`, `CUDA/linalg/lapack_svd/gesvd.rs:84-190`).

### 3.2 `lstsq`

- **`a`**: matching-batch, in-order, owned/mutable `a` is consumed in place by GESVD/GELSD.
  - CPU BLAS: **both tall and wide** matching-order mutable `a` are consumed/destroyed — source
    `L2/blas_impl/lstsq.rs:66-73` and `BT/lapack_lstsq/gelsd.rs:85`; the module doc
    (`L2/blas_impl/lstsq.rs:31-32`) states in-place for a matching-order owned/mutable `a` without
    limiting to tall. **CPU-wide destruction is source-derived/untested**: the shared CPU test
    `test_lstsq_inplace` exercises only tall destruction, off-order/broadcast untouched and padding
    (`SHARED/func_f64/lstsq.rs:300-413`).
  - CUDA/HIP: **tall only** is consumed; a wide in-order or padded mutable `a` is copied to scratch
    and left untouched (`CUDA/src/driver_impl/cusolver/svd/xgesvd.rs:466-539`;
    `CUDA/linalg/func_impl/lstsq.rs:40-42`; tested `CUDA_T/test_linalg_lstsq.rs:988-1133`,
    especially wide cases at `:1094-1125`).
  - This is a real device asymmetry worth stating next to the ownership prose: `a` is destroyed on
    CPU for tall *and* wide matching-order mutable inputs, but only for tall on CUDA/HIP. A caller
    who needs `a` afterwards must pass a view/immutable or another copy on CPU for wide inputs.
- Broadcast `a` (batch broadcast to the output batch) is copied and left untouched (tested CUDA
  `:1102-1116`; shared CPU `SHARED/func_f64/lstsq.rs:390-410`).
- Off-order mutable `a`, immutable `a`: copied and untouched (tested CPU & CUDA).
- Padded in-order mutable `a` (leading dimension > logical row/column count): logical cells are
  logical input data and may be overwritten (documented and tested: `assert_padded_destroyed` in
  `CUDA_T/test_linalg_lstsq.rs`; shared `SHARED/func_f64/lstsq.rs:358-379`).
- **`b`**: only read; never written, including when passed `view_mut()` (tested:
  `SHARED/func_f64/lstsq.rs:342` and `:296`; CUDA wide cases `:1122-1125`). Owned `b` is moved into the
  call (not returned) and not written.
- **Outputs** `x`, `residuals`, `rank`, `s` are always freshly allocated and never alias inputs;
  CUDA net allocation witness expects 4 result buffers for every non-error call and 0 for NaN
  `rcond` (`CUDA_T/test_linalg_lstsq.rs:1676-1734`).
- On GESVD failure after `a` was consumed, there is no rollback: `a` stays destroyed (CUDA policy
  docs; tested in `CUDA_T/test_linalg_policy.rs:930-1371`). An owned `a` is moved in either way.

### 3.3 `pinv`

- All accepted inputs are read-only (`&TensorAny`, `Tensor`, `TensorView`; no `TensorMut`). CPU BLAS
  copies each slice (`L2/blas_impl/pinv.rs:13-15,41`); CUDA passes an immutable view into
  `overwritable_convert_with_order`, which copies (`CUDA/linalg/func_impl/pinv.rs:53`); Faer copies via `into_faer()`
  (`L2/faer_impl/pinv.rs:30`). Output is always fresh.
- `PinvResult.pinv` cannot alias the input; `rank` is a plain `usize`.

### 3.4 `matrix_rank`

- Only reads input; `matrix_rank` passes `a.into()` (immutable reference) to `blas_impl_svdvals_f`,
  which copies; CUDA GESVD copies; Faer SVD copies. No input write (`L2/blas_impl/matrix_rank.rs:71`;
  `L2/blas_impl/svdvals.rs:20-33`; `CUDA/linalg/func_impl/svdvals.rs:30-45`).
- Output `rank` tensor is fresh; no aliasing.

---

## 4. Shapes, batching, order and broadcasting

### 4.1 Shared convention

Let the matrix dims be `M, N` and the batch shape be `batch`.

| Order | Matrix axes | Batch axes | Batch shape from input | Result shape rule |
|--|--|--|--|--|
| `RowMajor` | last two | leading | `shape[:-2]` | `batch ++ inner` |
| `ColMajor` | first two | trailing | `shape[2:]` | `inner ++ batch` |

`stack_split_shape`/`stack_shape` (`L2/stack.rs:19-34`): dims `< 2` error as
`InvalidLayout "linalg: expected at least {inner_ndim} dimensions, got {ndim}"` (for 2, "at least 2
dimensions"; `L2/stack.rs:20`; Faer `L2/faer_impl/batch.rs:38-40`). `StackLayout` is built with the
device's `default_order()` (`RowMajor` for CPU/CUDA, `ColMajor` selectable per device). Batch
broadcasting is trailing-aligned under RowMajor and leading-aligned under ColMajor
(`rstsr-common/src/layout/broadcast.rs:31-37`); incompatible batch shapes raise
`InvalidLayout "Broadcasting failed."` (`:70`).

### 4.2 `lstsq` shapes (`L2/stack.rs:219-279`)

`lstsq_plan` (`:271-279`) validates: `a` ≥ 2-D; `b` ≥ 1-D; `rank(b)` is `rank(a)` (matrix RHS,
"full-args" form) or `rank(a)-1` (vector RHS); `b`'s row axis (i.e., the axis before the RHS axis
or the last axis for vector form) equals `M`; batch shapes broadcast.

Let `batch_a = batch(a)`, `batch_b = batch(b)` for the chosen b rank, `batch = broadcast(batch_a,
batch_b)` (per device order).

| Field | RowMajor | ColMajor |
|--|--|--|
| `x` (matrix b) | `batch ++ [N, K]` | `[N, K] ++ batch` |
| `x` (vector b) | `batch ++ [N]` | `[N] ++ batch` |
| `s` | `batch ++ [min(M,N)]` | `[min(M,N)] ++ batch` |
| `rank` | `batch` (device order; batch is a single logical vector of axes, no inner axis) | `batch` |
| `residuals`, `M > N`, matrix b, full rank | `batch ++ [K]` | `[K] ++ batch` |
| `residuals`, `M > N`, vector b, full rank | `batch` (0-d when unbatched) | `batch` |
| `residuals`, `M > N`, rank `< N` | `batch ++ [K]` filled NaN (or `batch` 0-d NaN for vector b) | `[K] ++ batch` / `batch` NaN |
| `residuals`, `M <= N` | `batch ++ [0]` | `[0] ++ batch` |
| `residuals`, `n == 0 < m`, matrix b | `batch ++ [K]` = column sums `|b|²` | `[K] ++ batch` |
| `residuals`, `n == 0 < m`, vector b | `batch` (scalar sum `|b|²` unbatched) | `batch` |
| `residuals`, `m == 0` | `batch ++ [0]` | `[0] ++ batch` |
| `residuals`, `k == 0` with `m > n` | `batch ++ [0]` | `[0] ++ batch` |

Note the actual code for zero-size `m == 0`: `residual_shape` returns the "empty" rule for
`m <= n` (`batch ++ [0]` RowMajor / `[0] ++ batch` ColMajor) for both matrix and vector RHS
(`L2/stack.rs:245-255`); the `M > N` vector rule only applies when `m > n`. Thus for `m == 0`,
residuals are empty with a zero-length axis, not batch-shaped. CUDA witness confirms empty
residuals for m=0 matrix and vector (`CUDA_T/test_linalg_lstsq.rs:784-921`).

Vector-RHS detection: `b` rank must be either `rank(a)` (matrix) or `rank(a)-1` (vector)
(`L2/stack.rs:152-167`). There is **no rank promotion**: with a 3-D `a` (batch + M×N), a 2-D `b` is
parsed as vector form with `batch_b = b[0]` and row check `b[1] == M`. E.g. `a: [2,6,4]` + `b:
[6,2]` fails with `"lstsq: b's row dimension must match a, got 2 vs 6"`; if `b` were `[6,M]` it would
be interpreted as `M` batches of vectors (source-derived from the rank check; untested edge).
A batched vector `b` of shape `(..., M)` is supported (unlike SciPy, whose vector `b` is only 1-D;
`scipy/linalg/_basic.py:1293-1296`).

Validation messages (`L2/stack.rs:154-164, 271-279`):
- `a` < 2-D: `"lstsq: a must be at least 2-D, got {ndim}"`.
- `b` rank mismatch: `"lstsq: b must be (..., M, K) or (..., M) for a's rank, got b of rank {ndim_b} for a of rank {ndim_a}"`.
- row mismatch: `"lstsq: b's row dimension must match a, got {row} vs {m}"`.
- batch mismatch: from `broadcast_shapes_f`, `InvalidLayout "Broadcasting failed."`.

Zero-dim cases (`L2/stack.rs` plan + driver early returns; CPU `BT/lapack_lstsq/gelsd.rs:69-82`;
CUDA `CUDA/linalg/ref_impl_blas.rs:987-1001`):
- `m == 0`: `x` zeros `[N,K]`/`[N]`, `s` empty `[0]`, `rank` zero, residuals empty (`batch++[0]`
  or `[0]++batch`); no driver call.
- `n == 0 < m`: `x` empty (`[0,K]`/`[0]`), `s` empty, `rank` 0, residuals column sums `|b|²`
  (real dtype; scalar for vector b); no driver call.
- `m == n == 0`: residuals empty; no driver call.
- `k == 0` with non-zero `m, n`: driver **is** called; `x` has shape `[N,0]`; `s` normal; `rank`
  normal; residuals empty. CUDA witness proves GESVD runs for `k == 0`
  (`CUDA_T/test_linalg_lstsq.rs:922-928` and `:784-921`).
- Empty batch (`batch` contains 0): loop executes zero times; outputs are allocated with the empty
  batch; no driver call (CPU/CUDA source; CUDA witness).

### 4.3 `matrix_rank` shapes

- Output: `Tensor<usize, Dev, IxD>` with shape `batch` (RowMajor trailing split / ColMajor leading
  split), i.e. `(...)` in Array-API notation; 0-d for a single 2-D matrix.
- `< 2`-D input: `InvalidLayout "linalg: expected at least 2 dimensions, got {ndim}"` (`L2/stack.rs:20`;
  `L2/faer_impl/batch.rs:40`). Note NumPy instead returns `int(not all(A == 0))` for `< 2`-D
  (`numpy/linalg/_linalg.py:2127-2128`); RSTSR rejects. Array API requires `(..., M, N)` (ndim ≥ 2).
- Zero-size matrix axes or empty batch: `zeros(batch)`, after tolerance validation
  (`L2/blas_impl/matrix_rank.rs:59-62`; `CUDA/linalg/func_impl/matrix_rank.rs:65-68`;
  `L2/faer_impl/matrix_rank.rs:57-60`).
- `s` axis is absent from the output (rank reduced); rank dtype is `usize` (unsigned), unlike
  NumPy/SciPy integer types.

### 4.4 `pinv` shapes

- Output `PinvResult<Tensor<T, Dev, D>>`: `pinv` per slice has shape `(N, M)`; RowMajor
  `batch ++ [N, M]`, ColMajor `[N, M] ++ batch`; dtype same as input; dimension type `D` preserved
  (so an `Ix2` input gives `Ix2` output, `IxD` gives `IxD`). `rank: usize`.
- Input `< 2`-D: `InvalidLayout "linalg: expected at least 2 dimensions, got {ndim}"`.
- Zero-size matrix axis (`m == 0 || n == 0`) or empty stack: `pinv` zeros with the batch/`(N,M)`
  shape and `rank = 0`, no SVD (`L2/blas_impl/pinv.rs:33-39`; `CUDA/linalg/func_impl/pinv.rs:45-51`;
  Faer `m==0||n==0` early return `L2/faer_impl/pinv.rs:103-108`; Faer empty batch loops 0 times).
  Tested: CUDA `ENTRY/test_linalg_entries.rs:1496-1499,1503-1596`; Faer
  `Faer_t/func_f64.rs:207-247`; shared CPU BLAS tests do not cover zero-size `pinv` (source only
  for CPU; the BLAS and CUDA code paths are parallel).
- Zero-size shape example: `a` `[m,0]` → pinv `[0,m]`; `a` `[0,n]` → pinv `[n,0]`; empty batch
  `[2,0]` → pinv `[2,0,m]` etc. ENTRY covers these for both orders (`:1417-1599`).
- `rank` is a scalar, not a tensor; per-slice ranks are not returned (§Headline 8/10).

### 4.5 Tolerance-array alignment

`PinvRtol::Array` (Faer only) and `MatrixRankRtol::Array` (all devices) are broadcast against the
batch shape in device order: right aligned under RowMajor, left aligned under ColMajor. A 0-d tensor
broadcasts to every matrix. BLAS/CUDA `matrix_rank` validate `broadcast_shapes(rtol, batch) ==
batch` before the empty short-circuit; Faer validates compatibility up front and exact shape on
non-empty slices (`into_broadcast_f`; see §8.5). For RowMajor inputs that equals NumPy's trailing
broadcast against `shape(x)[:-2]` and the Array API rule (`array-api/_2024_12/linalg.py:402,462`);
NumPy additionally permits an rtol whose broadcast *expands* the batch (returning an expanded rank
array, e.g. `A` batch `[2]`, `rtol` `[1,2]` → rank shape `[1,2]`), whereas RSTSR BLAS/CUDA reject
that up front and Faer rejects it for non-empty slices. NumPy's expanded result conflicts with the
Array API output-shape requirement (`shape(x)[:-2]`); RSTSR's stricter exact check matches the
Array API output rule.

---

## 5. Defaults and options

| Family | Optional parameters / builders | Defaults | Notes |
|--|--|--|--|
| `lstsq` | third tuple element `rcond: T::Real`; no builder, no driver, no `overwrite_*`, no `check_finite` | `rcond = eps * max(M,N)` | CPU always LAPACK `?gelsd`; CUDA/HIP always GESVD composite; no `gelsy`/`gelss`, no scaling/equilibration, no CPU fallback |
| `matrix_rank` | one scalar/array/`()`/`None`/`MatrixRankRtol`; no builder | `rtol = max(M,N)*eps`; no Hermitian fast path | all three device families |
| `pinv` | `(atol, rtol)` scalars; Faer-only `(rtol)` scalar/array/`()`/`None`/`PinvRtol`; no builder | `atol = 0`, `rtol = max(M,N)*eps` | all three device families; `PinvRtol::None` = default |

- `lstsq`'s 3-tuple requires **both** `atol`-less scalar `rcond`; `pinv`'s 3-tuple requires both
  `atol` and `rtol` (neither is optional; `()`/`None` is only accepted in the 2-arg Faer form).
- `matrix_rank` has no `atol` at all.
- `DeviceFaer` has no `lstsq`; `DeviceCpuSerial` has none of the three.
- No `check_finite`-style option exists anywhere; no hermitian option for `pinv`/`matrix_rank`
  (NumPy has `hermitian=` for both; `numpy/linalg/_linalg.py:2154,2035`).
- Policy options on CUDA/HIP (`ComputePolicy`, `WorkspacePolicy`, `linalg_check_info`, poison) are
  device-level, not per-call linalg options; see §6.5.

---

## 6. Device availability, features, exclusions

### 6.1 Availability matrix

| Family | `DeviceFaer` | Six CPU BLAS devices | `DeviceCuda` | `DeviceHip` | `DeviceCpuSerial` |
|--|--|--|--|--|--|
| `lstsq` | **absent** (no impl) | yes (`?gelsd`) | yes (GESVD composite) | yes (shared source, hipSOLVER) | absent |
| `matrix_rank` | yes (`faer` feature; SVD) | yes (`svdvals` → GESDD jobz=N) | yes (GESVD jobz=N) | yes | absent |
| `pinv` | yes (`faer` feature; FAER SVD) | yes (GESDD `full_matrices(false)`) | yes (thin GESVD) | yes | absent |

Sources: `L2/blas_impl/{lstsq,matrix_rank,pinv}.rs` (CPU BLAS impls); `L2/faer_impl/{matrix_rank,pinv}.rs`
(no `faer_impl/lstsq.rs`); `CUDA/linalg/func_impl/{lstsq,matrix_rank,pinv}.rs`; `HIP` symlinks the
same files; `L2/lib.rs:10-11` for the `faer` gate. Shared CPU BLAS crates are `accelerate`,
`aocl`, `blis`, `kml`, `mkl`, `openblas`; each declares `linalg` in `default` and symlinks the
three files as `src/linalg_auto_impl/{lstsq,pinv,matrix_rank}.rs`. CUDA/HIP `pub mod linalg` is
unconditional; the facade requires `linalg` + the device feature (`rstsr/Cargo.toml`: `faer`
contract at line 45, `linalg` feature block at lines 97-106, `cuda`/`hip` features; `linalg`
enables the six CPU crates' `linalg` and the trait crate dependency, but not CUDA/HIP/faer).
A missing impl is a compile-time trait-bound error, not a runtime `UnImplemented`; there is no
other-device fallback.

### 6.2 CPU BLAS paths

- `lstsq`: `L2/blas_impl/lstsq.rs` → `BT/lapack_lstsq/gelsd.rs` → LAPACK `?gelsd` (via `{lapacke}`
  / `{lapack}` bindings; the GELSD builder handles both configs). Order chosen by
  `get_output_order(&[], [(a.c_prefer,a.f_prefer),(b.c_prefer,b.f_prefer)], default_order())`
  (`BT/lapack_lstsq/gelsd.rs:43-54`; `rstsr-core/src/tensor/manipulation/output_order.rs:28-53`).
- `pinv`: `L2/blas_impl/pinv.rs` → `ref_impl_pinv_f` → GESDD `full_matrices(false)`; see
  `L2/blas_impl/ref_impl_blas.rs` (rank/cutoff lines ~1841-1861) and `BT/lapack_svd/gesdd.rs:115`.
- `matrix_rank`: `L2/blas_impl/matrix_rank.rs` → `blas_impl_svdvals_f` (`L2/blas_impl/svdvals.rs`)
  → `SVDArgs`/`ref_impl_svd_simple_f` → GESDD jobz N. CPU SVD default driver is `"gesdd"`
  (`L2/blas_impl/svdvals.rs` + `BT/lapack_svd/gesdd.rs`; see also `CUDA` path parity test).

### 6.3 CUDA/HIP paths and exclusions (`CUDA/linalg/doc.md:565-639`; `hip-doc.md:20-37`)

- `lstsq` is a shared **normal-range composite** on CUDA/HIP: thin `GESVD` (`full_matrices=false,
  compute_uv=true`) + device matmul (`z = U^H b`, `x = V z/s`, residual projection `b - U_n z_n`).
  There is no vendor `GELSD` builder, no cuSOLVER `gelsd`/`gesdd` path, no scaling/equilibration,
  no CPU fallback, and no rollback if a later stage fails. CUDA `GESVD` is used; HIP uses
  hipSOLVER typed `?gesvd` and accepts `Effective` compute rules only (`hip-doc.md:5-8,20-37`).
- Normal-range contract: finite inputs; entries/singular values/projections/solutions/residuals in
  the normal range; rank well separated from the cutoff; accepted singular values well above
  working precision; measured tolerances in test cells (x 2e-4/2e-11, s 2e-6/2e-12). Ill-conditioned
  / overflow / underflow / out-of-range inputs are outside the contract (`CUDA/linalg/doc.md:565-593`).
- Only host read of `s` per non-zero slice is the rank/cutoff fold (and the residual handling never
  reads `s` again); under `linalg_check_info` the 3 GESVD info reports add host reads (4 total)
  (`CUDA/linalg/doc.md:603-623`; `CUDA/linalg/lapack_svd/gesvd.rs:150-179`).
- Row-major GESVD operand with more than 2 097 120 rows (65535·32, `relayout2d` bridge limit) is
  refused with `InvalidLayout`; the large-`m` test uses column-major default and pins rank 2,
  residual `m-2` (`CUDA/linalg/doc.md:594-596`; `CUDA_T/test_linalg_lstsq_cuda.rs:19-44`).
- HIP shares the source tree but has its own measured behavior: nonfinite-`A` `lstsq` paths measured
  all 20 cases via GESVD `info > 0` on HIP (`guard=0, info=20`) vs CUDA `guard=8, info=12`
  (`hip-doc.md:26-37`; expected split asserted at the end of
  `CUDA_T/test_linalg_lstsq.rs:1134-1262`, around `:1251-1260`).
  No HIP-specific deterministic no-rollback/allocation-witness claims; those cells are CUDA-only
  (`hip-doc.md:35-37`).
- `matrix_rank` on CUDA/HIP = GESVD jobz N (`compute_uv=false`); `pinv` = GESVD jobz S
  (`compute_uv=true`); both are subject to the same info/poison protocol and normal-range caveats
  (the doc's section is written for the SVD seam and `lstsq`; `pinv`/`matrix_rank` inherit the
  GESVD failure protocol, see §8).

### 6.4 CPU serial

`DeviceCpuSerial` implements none of the three; there is no fallback path. `lstsq` on
`DeviceCpuSerial` and `DeviceFaer` does not resolve.

### 6.5 Policy / info / poison flags (CUDA/HIP)

- `linalg_check_info` (default false) turns GESVD `info != 0` into `InvalidValue`; when false, the
  info is recorded in the stream poison slot and outputs are NaN-filled (see §8.7).
- Compute-rule policy (e.g. `Reduced(Tf32)`) can refuse at the GESVD rule gate → `UnImplemented`
  naming the routine/type/attempted rules; `Effective` rescues. `WorkspacePolicy::None` can fail
  at the matmul stage after `a` was already consumed; there is no rollback and no poison in that
  case (`CUDA/linalg/doc.md:603-639`; tested `CUDA_T/test_linalg_policy.rs:930-1371`; HIP policy
  test `HIP_T/test_linalg_lstsq_policy.rs:283-384`).
- `compute_fallback` is resolved per driver call; the GESVD workspace is cuSOLVER/hipSOLVER-owned
  (no workspace option for GESVD itself); `WorkspacePolicy` only affects the matmul stage
  (`CUDA/linalg/doc.md:616-639`).

---

## 7. Numerical conventions and results

### 7.1 `lstsq`

- Solves `min ||a x - b||₂` for tall (`M > N`) and minimum-norm least squares for `M <= N` (the
  LAPACK GELSD/`DLALSD` definition; CUDA composite: thin SVD and `x = V Σ⁺ U^H b` with rank
  truncation). For `M < N`, there are infinitely many solutions; the returned one is the
  minimum-norm solution (truncated SVD), and residuals are empty. For `M == N` full rank, `x` is
  the exact solve and residuals are empty.
- `s`: real dtype (`T::Real` for complex inputs), descending; CPU from LAPACK, CUDA from GESVD
  unchanged. Equal singular values are allowed and counted (CUDA unit test
  `CUDA/linalg/ref_impl_blas.rs:1112-1113`).
- `x`: input dtype; computed in the input dtype / real accumulation per backend; no iterative
  refinement; no scaling.
- `residuals`: real dtype, "square of the 2-norm" = sum of squares (not square root), as in SciPy's
  `lstsq` GELSD convention. CUDA computes `b - U_n z_n` using the unscaled projection `z_raw = U^H b`
  (not the truncated `z_scaled`) before summing squares (`CUDA/linalg/ref_impl_blas.rs:1043-1053`);
  this is the orthogonal projection residual. CPU gets residuals from GELSD's `b_work` tail
  (`BT/lapack_lstsq/gelsd.rs:112-125,141-172`).
- Vector `b` residual shape follows SciPy: the RHS axis is squeezed if the non-empty residual has
  one (`scipy/linalg/_basic.py:1499-1503`), so unbatched tall full-rank vector `b` yields a 0-d
  scalar; tall rank-deficient vector `b` yields a 0-d `NaN`; `M <= N` yields an empty `[0]`-shaped
  tensor (not squeezed).
- Rank-deficient tall slices: `rank < N` → `x` is the truncated-SVD solution (not NaN) and
  residuals are NaN. Flat rank-0 case (e.g. all-zero `a` with cutoff > 0): `x` is zeros, `rank = 0`,
  `s` is the real descending spectrum (possibly all zeros), residuals NaN for tall (`CUDA/linalg/ref_impl_blas.rs:1038-1041`;
  CPU GELSD returns `b_work`/residual `None` and the caller fills NaN — checked in `L2/blas_impl/lstsq.rs`).
  This distinction matters for docs: an invalid-`S` guard failure yields NaN `x`, whereas a valid
  all-zero SVD with cutoff above `s_max` yields zero `x` (and NaN residuals for tall).
- `rank == N` tall: residuals computed; `k == 0`: residuals empty even if `M > N` and `rank == N`
  (`CUDA/linalg/ref_impl_blas.rs:1033-1037`).
- NaN/Inf in `a`/`b`: no pre-check. CPU: LAPACK `?gelsd` returns info (NaN/Inf A) or produces
  NaNs; CUDA/HIP: selected by GESVD info / invalid-`S` guard / nonfinite `b` propagation
  (§7.2, §8.7). Nonfinite `b` propagates column-wise without raising under default policy (tested
  `CUDA_T/test_linalg_lstsq.rs:1271-1547`): `s` and `rank` stay finite, `x`/residuals carry NaNs,
  no poison.
- Huge-m default clamp (CUDA): `eps*max(M,N)` can reach or exceed 1 in f32/f64; clamped to eps so
  rank does not collapse to 0 (`CUDA/linalg/ref_impl_blas.rs:1143-1150`; `CUDA_T/test_linalg_lstsq_cuda.rs:19-44`).

### 7.2 `pinv` and `matrix_rank`

- `pinv`: Moore–Penrose pseudoinverse by SVD, rank-truncated; per-slice output `(N, M)`; for a
  full-rank slice, `pinv(a) a = I` and `a pinv(a) = I` (within numerical tolerance); for rank
  deficient and wide/tall slices it satisfies the four Moore–Penrose conditions. Tests check
  `APA = A` and ranks (`SHARED/func_f64/pinv.rs`; `ENTRY/test_linalg_entries.rs:386-454`).
- `pinv` rank-0 slices: pinv zero; `rank` reported as stack max. Empty/zero-size as §4.4.
- `pinv` on all-zero matrix: `s_max = 0`; default `val = 0`; `0 > 0` false → rank 0, pinv zeros.
  With negative `atol`/`rtol`, `val < 0` may count zero singular values (§2.2; untested).
- `matrix_rank`: `rank = count(s > rtol*s_max)`; no Hermitian fast path (unlike NumPy's
  `hermitian=True`; `numpy/linalg/_linalg.py:2130`); a complex Hermitian input is treated as a
  general matrix (tests compare to the non-fast-path SVD result;
  `SHARED/func_c64/matrix_rank.rs`). `T::Real` epsilon used; real `s` from complex `a` for `c64`.
- Both rely on ascending/descending `s`: `pinv`'s rank is a prefix count assuming descending `s`;
  `matrix_rank` counts with `greater_f` and `sum` (no ordering assumption; but SVD returns
  descending). `lstsq`'s CUDA path explicitly guards for descending/increasing `s`; `pinv` and
  `matrix_rank` have no such guard (LAPACK/GESVD/Faer are trusted).

---

## 8. Errors, panics, failure policy

### 8.1 Common facts

- Free functions without `_f` panic on any error (via `rstsr_unwrap`; §0, `L2/traits_def.rs` table 3
  and `rstsr-common/src/error.rs:102-124`). Panic payload starts with `RSTSR Error ...` (Debug of
  the inner error); this is why each family's anchor doc needs a `# Panics` section listing the
  conditions or pointing to the `_f` variant.
- Error kinds used: `InvalidLayout` (dims/shapes/broadcast), `InvalidValue` (bad value, LAPACK/GESVD
  algorithmic failure, compute-rule exhaustion), `DeviceMismatch`, `MemoryError` (allocation),
  `FaerError` (Faer SVD failure), `UnImplemented` (CUDA/HIP policy refusal).
- `< 2`-D checks (`L2/stack.rs:19-26`; `L2/faer_impl/batch.rs:38-40`):
  `InvalidLayout "linalg: expected at least 2 dimensions, got {ndim}"`.
- Batch incompatible: `InvalidLayout "Broadcasting failed."` (`rstsr-common/src/layout/broadcast.rs:70`).

### 8.2 `lstsq` errors

| Condition | Kind | Message / provenance |
|--|--|--|
| `a` < 2-D | `InvalidLayout` | `"lstsq: a must be at least 2-D, got {ndim}"` (`L2/stack.rs:154`) |
| `b` rank not `rank(a)` or `rank(a)-1` | `InvalidLayout` | `"lstsq: b must be (..., M, K) or (..., M) for a's rank, got b of rank {ndim_b} for a of rank {ndim_a}"` (`L2/stack.rs:157-161`) |
| `b` row ≠ M | `InvalidLayout` | `"lstsq: b's row dimension must match a, got {row} vs {m}"` (`L2/stack.rs:164`) |
| batch broadcast incompatible | `InvalidLayout` | `"Broadcasting failed."` (`rstsr-common/src/layout/broadcast.rs:70`) |
| `a`, `b` device mismatch | `DeviceMismatch` | `"lstsq: a and b are on different devices"` (`L2/blas_impl/lstsq.rs:54`; `CUDA/linalg/func_impl/lstsq.rs:68`; untested) |
| NaN `rcond` | `InvalidValue` | `"lstsq: rcond must not be NaN"` (`L2/blas_impl/lstsq.rs:62-64`; `CUDA/linalg/func_impl/lstsq.rs:76-78`; `BT/lapack_lstsq/gelsd.rs:65-67`; `CUDA/linalg/ref_impl_blas.rs:983-985`); tested |
| CPU LAPACK `?gelsd` info | `InvalidValue` / `MemoryError` | `L2`→`BT` mapping below |
| CUDA/HIP GESVD info (default flag off) | **Ok**, poison + NaN-fill | info slot; §8.7 |
| CUDA/HIP GESVD info (flag on) | `InvalidValue` | `"{backend} linalg: Lapack GESVD failed at slice {i} (info = {v})"` `CUDA/linalg/info.rs:87-91` |
| CUDA/HIP invalid `S` (guard; nonfinite/negative/increasing) | default: Ok with NaN `x`, rank 0, `s` unchanged; flag on: `InvalidValue` | `"{} linalg: Lapack GESVD returned invalid singular values at slice {} (info = 0)"` (`CUDA/linalg/ref_impl_blas.rs:1011-1021`); default no new poison, residual NaN if non-empty (`:1022-1029`; `CUDA/linalg/func_impl/lstsq.rs` NaN fill) |
| policy refusal at GESVD rule gate | `UnImplemented` | names routine/type/attempted rules, appends `Effective` hint (`CUDA/linalg/doc.md:198-210`; tested `CUDA_T/test_linalg_policy.rs:930-1371`, `HIP_T/test_linalg_lstsq_policy.rs:283-384`) |
| matmul failure after GESVD (e.g. `WorkspacePolicy::None`) | device/workspace error | no rollback of `a`; `CUDA/linalg/doc.md:616-639` |
| row-major GESVD operand > 2 097 120 rows | `InvalidLayout` | `CUDA/linalg/doc.md:594-596`; `CUDA_T/test_linalg_lstsq_cuda.rs:19-44` (col-major test avoids it) |

CPU GELSD info mapping (`BT/lapack_lstsq/gelsd.rs:174-195`; `BT/util/util_error.rs:15-33`):
- `-4`, `-5`, `-7`, `-10` → `InvalidValue "Lapack GELSD: A or B contains a NaN or infinity"`.
  (These are the LAPACKE/LAPACK argument indices for NaN/Inf A/B; `-5`/`-7` are normally illegal
  LDA/LDB, ruled out by builder validation, so the mapping is practically for the NaN/Inf cases.)
- positive info → `InvalidValue "Lapack GELSD: SVD failed to converge (info = {code} off-diagonal elements ...)"`.
- other negative info → `map_lapack_info`: `"{routine}: illegal argument in argument {n} (internal bug, please report)"`.
- allocation sentinels `-1010`/`-1011` → `MemoryError "{routine}: workspace allocation failed"`.
- GELSD builder itself also checks `b` rows (`m != b.rows`), `rcond` NaN, and lda/ldb; those are
  unreachable through `lstsq_plan`'s earlier validation except the rcond/doc comments.
- There is no slice index in CPU errors (LAPACK returns scalar info); CUDA/HIP errors name the slice.

### 8.3 `matrix_rank` errors

| Condition | Kind | Message |
|--|--|--|
| < 2-D input | `InvalidLayout` | `"linalg: expected at least 2 dimensions, got {ndim}"` (`L2/stack.rs:20`; `L2/faer_impl/batch.rs:40`) |
| rtol tensor on another device | `DeviceMismatch` | `"matrix_rank: rtol is on a different device"` (`L2/blas_impl/matrix_rank.rs:47`; `CUDA/linalg/func_impl/matrix_rank.rs:52`; `L2/faer_impl/matrix_rank.rs:53`) |
| rtol broadcast incompatible | `InvalidLayout` | `"Broadcasting failed."` (`rstsr-common/src/layout/broadcast.rs:70`) for the `broadcast_shapes_f` failure |
| rtol broadcasts to a larger/different shape than batch | `InvalidLayout` | BLAS/CUDA: `"matrix_rank: rtol shape {:?} must broadcast to the batch shape {:?}"` (`L2/blas_impl/matrix_rank.rs:46-57`; `CUDA/linalg/func_impl/matrix_rank.rs:51-62`); Faer non-empty: `"Cannot broadcast to a shape with fewer dimensions or incompatible size."` from `into_broadcast_f` (`rstsr-core/src/tensor/manipulation/broadcast.rs:439-457`; `L2/faer_impl/matrix_rank.rs:82`); **Faer empty/short-circuit gap** below |
| CPU GESDD/SVD info | `InvalidValue`/`MemoryError`/`FaerError` | via `map_lapack_info`; Faer: `FaerError` `"Faer SVD singular values error: {e:?}"` (`L2/faer_impl/svdvals.rs:16`) |
| CUDA/HIP GESVD info | default: poison + NaN-filled `s` → rank 0, `Ok`; flag on: `InvalidValue` `"{backend} linalg: Lapack GESVD failed at slice {i} (info = {v})"` | `CUDA/linalg/info.rs:85-101`; `CUDA/linalg/lapack_svd/gesvd.rs:150-179` (jobz N reports `s` only); poison record `Lapack GESVD` with slice/info |
| NaN/Inf `s` with info 0 | no guard in `matrix_rank`; device max propagates NaN → tol NaN → mask false → rank 0; poison only if GESVD reported info | CPU `ext_max`; CUDA device reduce `max_with_args_f` (`CUDA/reduce_ops.rs:11,423-452`) |
| tolerance NaN/negative/Inf | no validation; rule arithmetic applies | e.g. negative tol counts zero singular values; NaN tol → 0; untested |
| validation order | plan → rtol device/shape → empty short-circuit → SVD | tolerance errors are raised on empty inputs too (`SHARED/func_f64/matrix_rank.rs:112-135`; `Faer_t/func_f64.rs:887-912`) |

**Faer empty-input tolerance gap (source; untested):** `L2/faer_impl/matrix_rank.rs:52-55` runs
`broadcast_shapes_f` (compatibility only), not the exact-equality check; then `:57-60` returns zeros
for `m==0 || n==0 || batch contains 0`, before `into_broadcast_f(t.view(), batch_shape)?` at `:82`.
Thus e.g. batch `[3]`, rtol `[1,3]` (broadcast result `[1,3]`) is accepted on Faer with zero-size
`m`/`n` (returns rank shape `[3]`), while BLAS/CUDA error up front with the exact-broadcast message.
For non-empty inputs, Faer's `into_broadcast_f` enforces exact target shape (error
`"Cannot broadcast to a shape with fewer dimensions or incompatible size."`). The Faer test only
covers a non-broadcastable `[4]` vs batch `[3]` and device mismatch (`Faer_t/func_f64.rs:887-912`).
The same pattern exists in `L2/faer_impl/pinv.rs:96-108` for `PinvRtol::Array` (early return at
`:103-108` before `into_broadcast_f` at `:119`); for an empty batch with non-zero `m,n`, the array
arm still runs `into_broadcast_f` before the per-slice closure, so exactness is enforced there.

### 8.4 `pinv` errors

| Condition | Kind | Message |
|--|--|--|
| < 2-D input | `InvalidLayout` | `"linalg: expected at least 2 dimensions, got {ndim}"` (`L2/stack.rs:20`; `L2/faer_impl/batch.rs:40`) |
| Faer array tolerance on another device | `DeviceMismatch` | `"pinv: rtol is on a different device"` (`L2/faer_impl/pinv.rs:99`) |
| Faer array tolerance broadcast incompatible | `InvalidLayout` | `"Broadcasting failed."` (`rstsr-common/src/layout/broadcast.rs:70`) via `broadcast_shapes_f` (`L2/faer_impl/pinv.rs:97`) |
| Faer array tolerance broadcasts larger than batch | `InvalidLayout` | non-empty: `"Cannot broadcast to a shape with fewer dimensions or incompatible size."` (`L2/faer_impl/pinv.rs:119`; `rstsr-core/.../broadcast.rs:439-457`); zero-size matrix axes: gap as in §8.3 (accepted; untested) |
| CPU GESDD info | `InvalidValue` / `MemoryError` | `map_lapack_info(info, "Lapack GESDD")` (`BT/lapack_svd/gesdd.rs:115`; `BT/util/util_error.rs:15-33`) |
| Faer SVD failure | `FaerError` | `"Faer SvD error: {e:?}"` (`L2/faer_impl/pinv.rs:33`) |
| Faer NaN singular value | possible **panic** | `s.max_by(|a,b| a.partial_cmp(b).unwrap()).unwrap()` at `L2/faer_impl/pinv.rs:44`; a NaN `s` would panic on `partial_cmp(...).unwrap()` (untested) |
| CUDA/HIP GESVD info | default: poison + NaN-filled `s,u,vt` → `rank = 0`, zero pinv, `Ok`; flag on: `InvalidValue` `"{backend} linalg: Lapack GESVD failed at slice {i} (info = {v})"` | `CUDA/linalg/func_impl/pinv.rs:58-65` wraps with slice index; `CUDA/linalg/ref_impl_blas.rs:863-883`; `gesvd.rs:150-179` reports `s,u,vt`; untested for default/checked pinv specifically |
| NaN/Inf in `a` (info 0, NaN `s`) | no pre-check; CPU rank 0 (NaN-propagating max); CUDA rank = finite prefix before first NaN (NaN-ignoring `Float::max` fold); Faer panics (above) | source; untested; see §8.6 |
| NaN/negative/Inf tolerances | no validation; cutoff arithmetic applies; `PinvRtol` 2-arg form has `atol = 0` | untested |

### 8.5 Tolerance array validation summary

| | BLAS/CUDA `matrix_rank` | Faer `matrix_rank` | Faer `pinv` (`PinvRtol::Array`) |
|--|--|--|--|
| device check | up front | up front | up front |
| broadcast compatibility | up front | up front | up front |
| exact shape equals batch | up front | only non-empty (`into_broadcast_f`) | only non-empty (`into_broadcast_f`, for empty batch too) |
| empty/zero-size input | validated first | validated first (compat only if zero-size axes) | validated first (compat only if zero-size axes) |

### 8.6 NaN singular values and device differences (source; untested)

- CPU `pinv` (`L2/blas_impl/ref_impl_blas.rs:1848`): `s.max_all()` uses `ext_max`, which propagates
  NaN (`rstsr-dtype-traits/src/ext_real.rs:42-47,171-179`); NaN `s_max` → `val` NaN → rank 0.
- CPU `matrix_rank`: `max_with_args_f` likewise propagates NaN → rank 0.
- CUDA/HIP `pinv` (`CUDA/linalg/ref_impl_blas.rs:873-877`): host fold
  `fold(T::Real::neg_infinity(), T::Real::max)`; `num::Float::max` ignores NaN
  (`num-traits/src/float.rs:641-651`, verified in registry source). With a mixed finite/NaN `s`
  the fold would return the largest finite value, and `take_while(|x| x > val)` would count the
  finite prefix before the first NaN, potentially reporting `rank > 0`, while CPU reports
  `rank = 0`. For a GESVD failure all `s` are NaN-filled (`info.report` → `poison_and_mark`),
  so the fold gives `-inf` and rank 0 on both; the divergence needs `info = 0` with a NaN in `s`,
  which is outside the SVD contract. Untested.
- CUDA/HIP `matrix_rank`: device max reduce (`CUDA/reduce_ops.rs:11,423-452`) is NaN-propagating →
  rank 0 (CPU-like), evidence from source only.
- Faer `pinv` line 44 panics on NaN (`partial_cmp().unwrap()`); Faer `matrix_rank` uses
  `max_with_args_f(&s, (k_ax, true))` (`L2/faer_impl/matrix_rank.rs:70`), which is the same
  NaN-propagating max used by the native/BLAS path → rank 0 (source; untested).
- No pre-check rejects nonfinite inputs anywhere; the safest documentation stance is: inputs
  must be finite for meaningful results; NaN/Inf behavior is unspecified and may vary by device
  (and can panic on Faer `pinv`).

### 8.7 CUDA/HIP info/poison protocol (applies to the GESVD seam used by `lstsq`, `pinv`, `matrix_rank`, `svd`)

- `GESVD` builds `InfoSlot::new_f(stream, "Lapack GESVD", InfoRule::AnyNonzero)`
  (`CUDA/linalg/lapack_svd/gesvd.rs:150`), runs the driver, then reports each produced output:
  `s` (always), `u` and `vt` when computed (`:171-179`).
- Default (`linalg_check_info` false): `poison_and_mark` NaN-fills each reported operand and records
  `LinalgPoison { routine: "Lapack GESVD", slice, info }` in the stream poison slot
  (`CUDA/linalg/info.rs:95-108`; `CUDA/linalg/poison.rs:89-143`). Users read it with
  `poisoned`/`poisoned_f` (prelude export `CUDA/prelude.rs:97`; HIP analog).
- Flag on: raises `InvalidValue "{backend} linalg: {routine} failed at slice {i} (info = {v})"`
  (`CUDA/linalg/info.rs:85-92`); no poison is recorded on that path.
- Consequences by family (source; only `lstsq` has dedicated nonfinite tests):
  - `lstsq`: invalid `s` guard and info paths as §8.2; test `CUDA_T/test_linalg_lstsq.rs:1134-1262`
    distinguishes `guard=8, info=12` (CUDA) vs `guard=0, info=20` (HIP) and asserts default vs
    checked consistency and poison presence per path.
  - `matrix_rank`: GESVD jobz N reports only `s`; default failure → `s` NaN-filled → NaN max →
    rank 0 and poison recorded; checked → `InvalidValue` with slice. No extra guard.
  - `pinv`: GESVD jobz S reports `s,u,vt`; default failure → all NaN-filled → host `s` fold
    (all NaN → `-inf`) → rank 0 → zero pinv; poison recorded; checked → `InvalidValue` with slice.
    The host fold on all-NaN `s` is `-inf`, not NaN, because `Float::max` ignores NaN; rank is 0
    for both. Untested for `pinv` specifically.
- `linalg_check_info` is a device flag (`CUDA/linalg/flags.rs:59`; default false). Note the slice
  attribution differs by family: `lstsq` and `pinv` and `matrix_rank` on CUDA/HIP name the slice;
  CPU errors never do.

### 8.8 Panics / unreachable invariants

- Public panic wrappers panic on all `Err` conditions (§8.1).
- Faer `pinv` line 44: `partial_cmp(...).unwrap()` panic on NaN `s` (undocumented; untested).
- `CUDA/linalg/ref_impl_blas.rs:1006-1007` (`u.expect("thin GESVD must return U")`) and the CPU
  `ref_impl_pinv_f`/`ref_impl_lstsq_f` similarly assume `compute_uv=true` outputs exist; invariant
  for the fixed builder arguments, not reachable through the public forms.
- No other intentional panics found in these public paths.

---

## 9. Result types and conversions

### 9.1 `LstsqResult<X, Res, Rank, S>`

- Definition: `L2/traits_def.rs` (struct fields `x`, `residuals`, `rank`, `s`; all public; no
  derives). The exact type for every impl is `LstsqResult<Tensor<T, Dev, IxD>, Tensor<T::Real, Dev,
  IxD>, Tensor<usize, Dev, IxD>, Tensor<T::Real, Dev, IxD>>` (`L2/blas_impl/lstsq.rs:160-170`;
  `CUDA/linalg/func_impl/lstsq.rs:173-183`; same for the 3-tuple forms).
- Field conventions: §4.2, §7.1. `x` input dtype; `residuals` and `s` real counterpart; `rank`
  `usize`; all have `IxD` dimension type regardless of input dimension type `D1`.
- Tuple conversions: `From<(X, Res, Rank, S)>` and `From<LstsqResult<...>> for (X, Res, Rank, S)`,
  both infallible, exact arity; no other `From` impls found. No derives (no `Debug`/`Clone`/etc.).
- Ownership: all four fields fresh, never alias inputs (§3.2).
- Doc state (current working tree): the writer's updated doc covers order, shapes per vector/matrix
  RHS, residual rule, conversion, no derives; `lstsq` anchor doc still to write.

### 9.2 `PinvResult<T>`

- Definition: `pub struct PinvResult<T> { pub pinv: T, pub rank: usize }`; no derives; `rank` is
  the stack maximum; `pinv` covers the input dtype/dimension type `D` with shape `(N,M)` per slice
  (`L2/traits_def.rs`, current location ~595). `From<(T, usize)>` and `From<PinvResult<T>> for
  (T, usize)`, both infallible, exact arity; no other `From` impls.
- Export gap: not in `L2/prelude.rs` structs; only `rstsr_linalg_traits::traits_def::PinvResult`
  (and `prelude_dev`). Not re-exported at `rstsr_linalg_traits` root (`L2/lib.rs`). Tracked in
  `rstsr-linalg-traits/tests/tracking/doc_coverage.csv` as `type:PinvResult`; the cheatsheet's
  `PinvResult { pinv, rank }` wording (`rstsr/src/docs/cheatsheet_linalg.md:24`) implies a
  user-facing export that does not exist. Flag to main; do not change exports in the doc batch.
- Docs for examples: destructure with `let (pinv, rank) = rt::linalg::pinv(&a).into();` or field
  access on the returned value; do not import the type from `rt::linalg`.
- `pinv` docs should say: `rank` is a scalar max over the stack; a single matrix gives its own
  rank; if per-matrix ranks are needed, use `matrix_rank`; `pinv` never aliases input.

### 9.3 `PinvRtol<TR, B>` and `MatrixRankRtol<TR, B>`

- Enums (`L2/traits_def.rs`, current locations ~652 and ~1784): variants `None`, `Float(TR)`,
  `Array(Tensor<TR, B, IxD>)`. Manual `Default` returns `None` (no `TR: Default` bound; comment
  says not derived on purpose). `From` impls (both enums, same set): `Tensor<TR,B,IxD>`, `f32` for
  `TR=f32`, `f64` for `TR=f64`, `()`, `Option<()>`; no `Option<f64>`/`Option<f32>`, no `&Tensor`.
  There is no generic `From<TR>`; only the concrete f32/f64 impls, so a newtype/wrapper scalar
  cannot be passed as the tolerance. No derives (no `Clone`/`Copy`/`Debug`).
- `PinvRtol` is used only by the Faer `(Tr, A)` impl and the interop binding
  (`crates-interop/rstsr-faer-py/linalg/src/linalg.rs:196-273`, which marshals Python `float` →
  `Float`, tensor → `Array`, absent/None → `None`, uses the input's real dtype, drops `pinv`'s rank
  for the Array API return, and lifts `matrix_rank`'s rank to int64). So `PinvRtol`'s device
  parameter `B` is always `DeviceFaer` in practice today.
- `MatrixRankRtol` is used on all three device families.
- Docs currently (working tree) scope `PinvRtol` to the 2-arg Faer form, fix `atol = 0` in that
  form, and state literal inference; the only remaining wording caveat is the "must broadcast to
  the batch shape" absolutum for the Faer zero-size gap (§8.3/§8.4) and the `atol + rtol*s_max`
  formula while `atol` is absent from the enum (the doc already explains `atol = 0`).

---

## 10. Reference semantics and caller-visible differences

### 10.1 Pinned reference specifics

**NumPy 2.5.2** (`numpy/linalg/_linalg.py`):
- `lstsq` at `:2418`; code `:2516-2564`. Requires 2-D `a` and 2-D `b` (vector `b` is promoted to
  2-D; `_assert_2d` rejects stacks; `:238-242`, `:2518-2521`). `rcond=None` → `eps*max(m,n)`
  (`:2525-2526`). Returns `(x, resids, rank, s)`; `x` vector squeezed; `resids` is always 1-D
  (empty `(0,)` when `rank != n` or `m <= n`; `:2552-2558`); `rank` is a NumPy integer scalar
  (`np.int32` in installed 2.5.4 probe; pinned source returns the `_umath_linalg` scalar directly,
  no Python `int()` cast). No driver option, no `cond` array, no stacks; `rcond` itself may be
  array-like per docs but the 2-D path uses scalar.
- `matrix_rank` at `:2035`; `< 2`-D returns `int(not all(A == 0))` (`:2126-2128`); SVD with optional
  Hermitian fast path; default `rtol = max(shape[-2:])*eps(S.dtype)` (`:2134-2136`); `rtol` array is
  expanded with `[..., newaxis]` and broadcast, so the returned rank shape can be a broadcast
  superset of the batch (`:2137-2141`); strict `S > tol` (`:2141`); `rank` scalar/array of NumPy
  ints; negative/zero tolerances are not rejected.
- `pinv` at `:2154`; default legacy `rcond = 1e-15` when `rtol=_NoValue` (doc `:2178-2192`), while
  `rtol=None` selects Array API's `max(M,N)*eps` (`:2230-2237`); empty 2-D returns an
  uninitialized `empty` array (`:2251-2254`); cutoff `rcond*amax(s)`; strict `s > cutoff`; retained
  `1/s`, tail zero; supports stacks; optional `hermitian`; returns no rank; no finite check.
- No `lstsq` stacks, no array tolerance for `lstsq`, no `PinvResult.rank`.

**SciPy 0.17pre** (`scipy/linalg/_basic.py`, `_batched_linalg`):
- `lstsq` at `:1281`; docs `:1284-1345`; code `:1445-1520`. `cond=None` → bare `eps` (`:1476`);
  `lapack_driver` ∈ {gelsd (default), gelsy, gelss}; `a` is `(...,M,N)`, `b` is `(M,)` or
  `(...,M,K)` (vector `b` only 1-D; batched vector not supported); supports batched `a`/matrix `b`;
  batched `rank` array; residual rule as RSTSR's tall-full-rank/wide-empty/rank< N NaN; vector `b`
  tall full-rank residual squeezed to scalar (`:1499-1503`); `check_finite=True` by default
  (raises `ValueError` on NaN/Inf); `overwrite_a`/`overwrite_b` flags; zero-size early bail
  (`:1447-1455`) returns `residues` via `np.linalg.norm(b1, axis=0)**2` (for unbatched vector `b`
  this is a 0-d scalar; matrix `b` gives shape `(K,)`; for batched `b` with `n==0` the axis-0 norm
  is not the RHS axis, a SciPy quirk not mirrored by RSTSR's plan).
- `matrix_rank`: **not present in `scipy.linalg`** (installed 1.18.1 confirms `hasattr` false;
  source grep finds no `matrix_rank`).
- `pinv` at `:1531`; code `:1615-1640`: `atol = 0` default, `rtol = max(M,N)*eps(u.dtype)` default;
  rejects negative `atol`/`rtol` with `ValueError` (`:1622-1623`); `maxS` with `initial=0`;
  `val = atol + maxS*rtol`; `large = s > val`; per-matrix `rank = sum(large)`; retains `1/s`, tail
  zero; supports stacks; `return_rank` returns per-matrix rank array (installed probe: `[2, 0]`);
  `check_finite=True`; `pinh` separate Hermitian function.
- No `lstsq` override of `atol`; no RSTSR `PinvResult` equivalent.

**Array API** (`_2024_12/linalg.py`; `_2025_12` and `_draft` same shape):
- `matrix_rank` at `:389` (`_2025_12:493`): x `(...,M,N)`, `rtol` float or array compatible with
  `shape(x)[:-2]`, default `max(M,N)*eps`; "singular values approximately less than or equal to
  `rtol*largest` are set to zero"; output default integer dtype with shape `(...)` = `shape(x)[:-2]`.
- `pinv` at `:443` (`_2025_12:547`): `rtol` same semantics/default; output `(...,N,M)`; no rank
  returned; no `atol`.
- **No `lstsq` in the Array API** (grep over `src/` and `spec/` finds no `lstsq`); RSTSR `lstsq`
  is therefore SciPy/NumPy-inspired, not Array-API-governed.
- Array-API tests (`array-api-tests/array_api_tests/test_linalg.py:513,577`) cover `matrix_rank` and
  `pinv`; no `lstsq`.

**LAPACK v3.12.1**:
- `?GELSD` doc `~/Git-Others/lapack/SRC/dgelsd.f:95-134`: `RCOND`; `S(i) <= RCOND*S(1)` are
  treated as zero; `RANK` counts `S(i) > TOL`; `S` descending (unless `SCALE`).
- `DLALSD` clamps `RCOND <= 0` or `>= 1` to `EPS` (`SRC/dlalsd.f:232-240`); rank computed by
  strict prefix (`:311-317`); small `S` zeroed (`:464-474`).
- LAPACK master `3d90a787f` (2026-11) adds an `info = -4` NaN check to `?gelsd`; not in the pinned
  v3.12.1 checkout (verified no NaN check in `SRC/dgelsd.f`). The RSTSR GELSD error mapping already
  treats `-4/-5/-7/-10` as NaN/Inf in anticipation; do not cite the master change as present in
  v3.12.1.

### 10.2 Caller-visible differences (for inline "differences from NumPy/SciPy" notes)

| # | RSTSR | Reference |
|--|--|--|
| 1 | `lstsq`, `matrix_rank`, `pinv` all support stacks; vector RHS `b` in `lstsq` may be batched `(...,M)` | NumPy `lstsq` is 2-D only; SciPy `lstsq` supports stacks but vector `b` only 1-D; NumPy/SciPy `pinv`/`matrix_rank` support stacks |
| 2 | `lstsq` third arg is `rcond`; default `eps*max(M,N)`; no driver, overwrite, or check-finite options | SciPy has `cond` (default `eps`), `lapack_driver`, `overwrite_a/b`, `check_finite`; NumPy has `rcond` (default `eps*max(M,N)`), no driver, no check-finite |
| 3 | No `check_finite`; NaN/Inf inputs are not validated in any of the three families | SciPy `lstsq`/`pinv` default `check_finite=True` (raise `ValueError`); NumPy does not check finite |
| 4 | `pinv` default cutoff `max(M,N)*eps`; no legacy NumPy `rcond=1e-15` | NumPy default `rcond=1e-15` when neither `rcond` nor `rtol`; `rtol=None` → Array API default; SciPy/Array API → `max(M,N)*eps` |
| 5 | `pinv` rejects `(x, rtol)`/array tolerance on all but Faer; 3-tuple `(atol, rtol)` on all | NumPy/SciPy/Array API accept `rtol`/`rcond` on all backends (RSTSR's Faer-only 2-arg is a device capability split, not API parity) |
| 6 | `pinv` returns `PinvResult { pinv, rank }`; `rank` is the stack maximum (scalar `usize`); no per-matrix ranks | NumPy returns only `pinv`; SciPy `return_rank=True` returns per-matrix rank array; Array API returns only `pinv` |
| 7 | `matrix_rank` returns a `usize` tensor of shape batch; rejects < 2-D; no Hermitian fast path; `rtol` must match batch exactly on BLAS/CUDA (Faer non-empty) | NumPy returns int scalar for 2-D / int array for stacks; < 2-D returns `int(not all zero)`; Hermitian fast path when `hermitian=True`; array rtol may expand the batch shape; Array API returns default integer array of shape `shape(x)[:-2]` |
| 8 | No negative-tolerance validation for `pinv`/`matrix_rank`/`lstsq` rcond; negative can retain zeros or change rank | SciPy `pinv` raises `ValueError` on negative `atol`/`rtol`; NumPy/SciPy do not reject negative `matrix_rank` `tol`/`rtol`; SciPy `lstsq` rejects negative `rcond` (`Expected rcond >= 0.` in `_batched_linalg_module.cpp:546-547`) |
| 9 | `lstsq` residuals use the SciPy rule; `M<=N` empty; tall `rank<N` NaN; `s` real dtype; vector `b` 0-d residual unbatched | NumPy returns empty 1-D residuals for `rank!=n or m<=n`; SciPy matches RSTSR's rule on unbatched/stacked matrix RHS (batched zero-size RHS norm quirk differs) |
| 10 | Rank dtype is unsigned `usize`; `lstsq.rank` is a tensor (0-d for one matrix), not a Python scalar | NumPy `lstsq` returns `np.int32` scalar; SciPy `lstsq` returns `np.int64` scalar/array; NumPy/SciPy `matrix_rank` returns signed integer scalar/array |
| 11 | `lstsq` has no driver choice: CPU always LAPACK GELSD; CUDA/HIP always GESVD composite with normal-range contract | SciPy offers `gelsd`/`gelsy`/`gelss`; SciPy default `gelsd`; CUDA route has no vendor GELSD |
| 12 | `pinv`/`matrix_rank` have no Hermitian-symmetry option | NumPy `pinv(..., hermitian=)`, `matrix_rank(..., hermitian=)` |
| 13 | CUDA/HIP `lstsq` ownership: wide mutable `a` untouched; CPU wide mutable `a` consumed (source) | NumPy/SciPy default do not overwrite `a` unless `overwrite_a=True` (`_ensure_aligned_and_native` handling); RSTSR consumes mutable/owned `a` in place by design (no explicit flag) |
| 14 | `lstsq` CUDA/HIP failure behavior: default poison + NaN-fill / guard NaN `x`; `linalg_check_info` raises; no partial rollback | SciPy/NumPy raise `LinAlgError`/`ValueError` immediately on non-convergence/finite checks; no poison concept |

---

## 11. Test evidence map (what is covered; I did not execute anything)

### 11.1 Shared conformance bodies (run by every CPU BLAS crate; CUDA/HIP run the same cells where wired)

`SHARED/func_f64/lstsq.rs` (739 lines):
- `test_lstsq` (12-90): tall K=1/K=2 (1024×512), rank 511 with NaN residual, rank-deficient matrix
  `b` NaN columns, and the degenerate `rcond = 1.0` rank `511..=512` assertion (`:66-76`).
- `test_lstsq_well_conditioned` (92-118): ordinary 128×64 well-conditioned case.
- `test_lstsq_nd` (120-172): stacks, batched vector RHS, owned/view forms; owns `b` unchanged
  assertion at `:168`.
- `test_lstsq_order` (173-225): RowMajor/ColMajor; f-order buffers.
- `test_lstsq_overloads` (226-299): all 16 input-kind pairs + 3-arg mixed kinds + `_f`; asserts
  `b` unchanged (`:296`).
- `test_lstsq_inplace` (300-413): tall mutable `a` destroyed; off-order/immutable untouched;
  padded logical destruction (`:358-379`); broadcast `a` untouched (`:390-410`); both orders.
- `test_lstsq_errors` (415-458): 1-D `a`, row mismatch, NaN rcond, `b` rank mismatch (short `b` and
  3-D `b`), batch mismatch.
- `test_lstsq_rcond` (460-489): graded singular values; `rcond = -1.0` equals default; residual NaN.
- `test_lstsq_zero_size` (491-605): m=0 (vector & matrix `b`), n=0<m residual `|b|²` (55; [165,220]),
  n=0 with k=0, m=n=0, k=0 with full-rank 6×4 (driver padded), batch shapes; both orders.
- `test_lstsq_batch_ranks` (606-739): broadcast `a`/`b` stacks (`[2,3,m,n]` × `[1,3,m,2]`),
  per-slice `x`/`s`/residuals match the single-slice reference, `rank` shape `[2,3]`, residuals
  shape; both orders.
- `SHARED/func_c64/lstsq.rs` (68 lines): `test_lstsq` (4-40: tall K=1/K=2, wide, fingerprints,
  rank 512/empty residuals); `test_lstsq_well_conditioned` (43-68).

`SHARED/func_f64/pinv.rs`: `test_pinv` (4-24; fingerprints/rank 163, 161); `test_pinv_nd`
(25-58; stack `[3,5,4]`, rank = m, rank-deficient slot still reports m, APA=A).
`SHARED/func_c64/pinv.rs` (22 lines): `test_pinv` (4-22; 1024×512 and 512×1024, 3-arg form
`(20.0, 0.3)`, fingerprints, rank 240).

`SHARED/func_f64/matrix_rank.rs`: `test_matrix_rank` (5-36); `test_matrix_rank_rtol_device_mismatch`
(37-53); `test_matrix_rank_numpy` (54-90); `test_matrix_rank_empty` (91-112);
`test_matrix_rank_empty_validates_rtol` (113-139); `test_matrix_rank_tolerance` (140-158);
`test_matrix_rank_nd` (159-178); `test_matrix_rank_colmajor` (179-195); `test_matrix_rank_layouts`
(196-284); `test_matrix_rank_fingerprint` (285-295); `test_matrix_rank_overloads` (296-319:
bare/`()`/`None`/`MatrixRankRtol::default()`, owned inputs, 0-d rank tensor);
`test_matrix_rank_rtol_shape` (320-end: 0-d tolerance broadcasts; `[1,2]` against batch `[2]`
rejected with `InvalidLayout`, comment notes NumPy would return shape `[1,2]`).
`SHARED/func_c64/matrix_rank.rs` (4 tests): `test_matrix_rank` (4-41: complex full-rank/rank-1,
Hermitian pair vs NumPy's eigvalsh fast path, real tensor tolerance, `None`, zero matrix,
rectangular); `test_matrix_rank_layouts` (42-120); `test_matrix_rank_nd_colmajor` (121-150);
`test_matrix_rank_fingerprint` (151-end). No c64 empty/zero-size or array-rtol-shape test.

**Not covered in shared bodies:** `pinv` zero-size/empty-batch on CPU BLAS; wide mutable CPU `a`
destruction; NaN/Inf inputs or tolerances for any family; `lstsq` errors on `DeviceFaer` (no impl);
`pinv` nonfinite behavior; `matrix_rank` nonfinite behavior; Hermitian/array-rtol-shape interaction
on Faer empty inputs; `matrix_rank` empty-input tests in complex dtype.

### 11.2 CUDA/HIP entry tests

`ENTRY/test_linalg_entries.rs`:
- `svd_family_entries_serve_both_device_orders` (386-454): `pinv` shape, `matrix_rank` shape,
  `APA=A`, and `pinv.rank == max_rank` (`:448`).
- `empty_systems_take_the_early_returns` (1417-1599): empty batch `[2,0]` both orders; `pinv` shape
  equals input shape, `matrix_rank` batch shape (`:1498-1499`); zero-size m×n cases: `pinv` `[n,m]`,
  `matrix_rank` 0; no poison at end.
- `lstsq_normal_range_and_ownership_f32_c32` (2061-2068) → shared f32/c32 cases (macro body
  `shared_lstsq_cases!` at 1743-2055): orthonormal fixtures both orders, near-consistent residual bound, ownership/padding,
  NaN rcond, zero-size/empty-batch/k=0, rank-deficient min-norm.

`CUDA_T/test_linalg_lstsq.rs`:
- `zero_size_and_empty_batch_no_gesvd` (922-928) + `zero_size_witness` (786-921): Emulated policy +
  verify_compute + `linalg_check_info` probe; any GESVD call would fail; covers m=0 matrix/vector,
  n=0<m residual `|b|²` incl. nonfinite `b` propagation, empty batch matrix/vector, k=0 full rank.
- `ownership_and_inplace_routes` (988-1133): tall destroyed (logical only/padding untouched),
  off-order/immutable/broadcast untouched, wide mutable untouched, owned tall accepted.
- `nonfinite_a_default_and_checked_paths` (1134-1262): CUDA guard=8/info=12 vs HIP guard=0/info=20;
  default/checked path consistency; poison expectations; expected split at `:1251-1260`.
- `nonfinite_b_propagates_without_raising` (1271-1533) and `nonfinite_b_breadth_cells` (1534-1547).
- `nan_rcond_rejected_before_gesvd` (1548-1580).
- `entry_slice_attribution` (1582-1674).
- `lstsq_allocation_witness` (1676-1734): 4 result buffers net; NaN rcond net 0.

`CUDA_T/test_linalg_lstsq_cuda.rs`: `default_rcond_huge_m_is_clamped_f32` (19-44).
`CUDA_T/test_linalg_policy.rs:930-1371`: `lstsq_composite_policy_cells` (rule gates, Effective
rescue, WorkspacePolicy failure after `a` destroyed, no rollback, net 0 allocations on refusals).
`HIP_T/test_linalg_lstsq_policy.rs:283-384`: default f32/f64, rule-gate refusals with messages,
Effective rescue; no allocation witness/partial failure.
`CUDA_T/test_path_parity.rs:44-61`: declares absent GELSD/gesdd files for the CUDA path.
`CUDA/linalg/ref_impl_blas.rs:1062-1171`: unit tests for `lstsq_rcond_effective` clamp (1069-1089),
rank strict prefix (1095-1114), degenerate-rcond clamp (1118-1127), invalid `S`/rcond rejection
(1131-1138), huge-dimension default clamp (1143-1150), and the default-vs-eps discrimination
(1155-1170). These are `#[cfg(test)]` unit tests of CUDA source, not HIP-runnable assertions unless
the shared source is compiled for HIP.

### 11.3 Faer tests

`Faer_t/func_f64.rs`: `test_pinv` (152-172); `test_pinv_rtol` (174-205);
`test_pinv_rtol_empty_and_mismatch` (207-229); `test_pinv_empty` (231-246); `test_matrix_rank`
(779-809); `test_matrix_rank_rtol_device_mismatch` (811-825); `test_matrix_rank_numpy` (827-863);
`test_matrix_rank_empty` (865-885); `test_matrix_rank_empty_validates_rtol` (887-912);
`test_matrix_rank_tolerance` (914-930); `test_matrix_rank_nd` (933-951);
`test_matrix_rank_colmajor` (953-967).
`Faer_t/func_c64.rs`: `test_pinv` (146-166); `test_matrix_rank` (375-397).
**No Faer `lstsq` tests** (no impl). No Faer test for a rank-deficient `pinv` stack maximum, NaN
`s`, negative/NaN tolerances, `PinvRtol` with batched arrays beyond the two tolerance tests, or
`matrix_rank` Hermitian fast path.

### 11.4 Tracking and draft-test state

- `rstsr-linalg-traits/tests/tracking/doc_coverage.csv`: `family:lstsq` line 39, `family:matrix_rank`
  line 45, `family:pinv` line 46 (all `todo` at read); `type:PinvResult` line 70 (`floor/todo`),
  `type:PinvRtol` line 76, `type:LstsqResult` line 77, `type:MatrixRankRtol` line 89 (`partial`).
  Re-read before editing; concurrent edits may change statuses.
- `linalg_differences.md` (315 lines at read) has no entries for these three families yet.
- During scouting the writer added `tests/doc_draft/{lstsq,matrix_rank,pinv,svd,svdvals,eig,eigvals,schur}.rs`;
  at the last check `doc_draft/lstsq.rs` had 1013 lines, `doc_draft/matrix_rank.rs` and
  `doc_draft/pinv.rs` existed, and `src/docs/{lstsq,matrix_rank,pinv}.md` were still absent.
  `doc_draft/pinv.rs:12-19` already records that `PinvResult` is not re-exported through
  `rstsr::prelude::linalg` and imports it from `rstsr_linalg_traits::traits_def::PinvResult`;
  `doc_draft/lstsq.rs:12` uses `rstsr::prelude::linalg::LstsqResult`,
  `doc_draft/matrix_rank.rs:12` uses `rstsr::prelude::linalg::MatrixRankRtol`. All drafts target
  `DeviceOpenBLAS` and/or `DeviceFaer` as appropriate. Re-read the drafts before citing anything as
  settled; they were actively changing.

---

## 12. Current docs, contradictions and writer integration checklist

Observed at the last reads (~01:15–01:35); the writer is actively editing, so **verify by symbol**.

### 12.1 Anchor/row status

- `lstsq`, `matrix_rank`, `pinv` rows are `[]` in all three duplicate tables at last read; no
  `L2/docs/{lstsq,matrix_rank,pinv}.md`. To do:
  1. create the three `docs/*.md` files;
  2. set `#[doc = include_str!("docs/<family>.md")]` in table 3 for each row;
  3. write concise trait docs in table 1 and short `_f` docs in table 2 (follow `inv`/`qr`/`svd`
     rows; the trait doc should include the "see also" and the method's semantics; `_f` can be a
     short sentence plus "See also [`<family>`][`<family>_f`]". Note `func` in the trait is the
     panic wrapper, `func_f` is the fallible method.
- The anchor docs must include a `# Panics` section because `lstsq`/`matrix_rank`/`pinv` are
  `rstsr_unwrap` wrappers and panic for every error listed in §8; state that `_f` returns `Result`.
  (Check whether a common convention already exists in `docs/inv.md` etc.)

### 12.2 Doc facts to add/retain, mapped to families

**`lstsq` (new doc):**
- Device support: six CPU BLAS (LAPACK GELSD), CUDA, HIP; **not** `DeviceFaer`, **not**
  `DeviceCpuSerial` (compile error, no fallback). Facade feature requirements.
- Call forms: 2-tuple/3-tuple; 16 input-kind pairs; `rcond` third arg only; no `None`/driver/4-tuple;
  ownership rules (tall consumed on CPU & CUDA; wide consumed on CPU [source] but copied/untouched
  on CUDA/HIP; broadcast/off-order/immutable copied; padding; `b` always read; outputs fresh).
- Shapes/order: include the ColMajor table and the no-rank-promotion rule; batched vector `b`;
  `rank` is a `usize` tensor (0-d for one matrix); `residuals` rules and zero-size synthesis.
- Tolerance: default `eps*max(M,N)`; strict `>`; NaN rcond rejected before allocation; degenerate
  `<=0`/`>=1` CUDA clamp vs CPU LAPACK/vendor caveat; huge-m clamp; contrast SciPy `cond=None`
  (eps) and NumPy (2-D only, empty residuals) inline.
- Numerics: tall min-residual, wide min-norm; `s` descending real; residual sum-of-squares;
  rank-0 valid vs invalid-`S` guard; nonfinite `b` propagation; normal-range contract.
- CUDA/HIP: GESVD composite, no vendor GELSD/driver/scaling/fallback; poison/check_info; slice
  attribution; four host reads; row limit; no rollback; policy refusals.
- Reference notes: SciPy/NumPy differences (driver, check_finite, overwrite, default, shapes, rank
  type, residual rule); Array API has no `lstsq`.

**`matrix_rank` (new doc):**
- Devices: Faer, CPU BLAS, CUDA, HIP; not CPU serial.
- Forms: bare + `(x, rtol)`; rtol spellings (`T::Real`, tensor, `()`, `None`, `MatrixRankRtol`); no
  `TensorMut`, no `&Tensor`; literal inference note; device-scoped array tolerance rules; exact
  broadcast to batch; 0-d tensor broadcasts everywhere.
- Rule: strict `s > rtol*s_max`; default `max(M,N)*eps`; per-matrix rank; output `usize` batch
  tensor; no Hermitian fast path; empty/zero-size returns zeros; `<2`-D invalid vs NumPy's 0/1;
  NaN behavior unspecified; negative/NaN tolerance not validated; reference differences (NumPy
  expanded rtol shapes, Hermitian, rank type; Array API output shape/default).
- Errors: list §8.3; panics in non-`_f`; `DeviceMismatch`, `InvalidLayout` messages.

**`pinv` (new doc):**
- Devices and the form split: 3-tuple on all; 2-tuple + `PinvRtol` only Faer; no TensorMut; literal
  inference; `atol=0` in all non-3-tuple forms; `PinvRtol` only Faer.
- Rule: `val = atol + rtol*s_max`; default `max(M,N)*eps`; rank prefix; per-slice `(N,M)` output,
  D preserved; `rank` is stack max; zero-size/empty -> zero pinv/rank 0; `PinvResult` field/ownership
  notes and the export gap; tuple conversions; no derives.
- Errors: §8.4, including the Faer `partial_cmp().unwrap()` panic risk on NaN `s` (if documentation
  chooses to state it conservatively: "behavior on non-finite inputs is unspecified"), negative/NaN
  tolerances not validated, `PinvRtol` array broadcast exactness, Faer SVD error, CPU GESDD errors.
- Reference differences: default vs NumPy `1e-15`; SciPy per-matrix ranks vs RSTSR max; Array API
  no rank; SciPy `atol` and negative validation; no `check_finite`/`hermitian`; `PinvRtol` vs
  `rcond` naming.

**`PinvResult` (already documented in working tree):**
- Keep the "largest per-matrix numerical rank" statement; it matches `ENTRY:448` and
  `SHARED/func_f64/pinv.rs:25-58`.
- Mention the stack maximum consequence and point callers to `matrix_rank` when per-slice ranks
  are needed. The type's own doc cannot fix the export; the `pinv` anchor doc should not imply
  that `PinvResult` is importable from `rt::linalg` (the export gap is reported to main, not fixed
  here).

**`PinvRtol` / `MatrixRankRtol` (already updated in working tree):**
- Current texts are consistent with my findings on device scope (`PinvRtol` Faer-only), `atol = 0`
  in the 2-arg form, literal inference, and defaults. Remaining precision caveats:
  - "any other shape must broadcast to the batch shape" — on Faer, a broadcast-compatible shape
    whose broadcast is larger than the batch is accepted for zero-size matrix axes (and rejected
    elsewhere). Either document the exact-broadcast rule conservatively as "the broadcast result
    must equal the batch shape" (true for BLAS/CUDA and non-empty Faer; false for the Faer zero-size
    edge) or note the edge; this is a source-derived latent inconsistency, worth a main-level note
    if docs promise strictness.
  - `MatrixRankRtol` is used by all devices; `PinvRtol` only Faer. Both are `Default = None`.
  - No derives; `From` set; absent `Option<f32/f64>`.

**`LstsqResult` (already updated in working tree):**
- Current text covers order, `rank` `usize` batch tensor, residual rules, conversions, ownership.
  Remaining suggestions:
  - State the CPU-wide vs CUDA-wide mutable-`a` asymmetry in the `lstsq` anchor (the result doc's
    "An owned or mutable `a` may be consumed in place, as `lstsq` documents" delegates it).
  - "the batch shape for a vector right-hand side" should be read together with the residual
    emptiness rule for `M <= N`; adding the explicit Row/Col forms (`batch++[0]` vs `[0]++batch`)
    would remove ambiguity for vector RHS.
  - Mention rank-0 valid-`S` gives zero `x` (not NaN) vs invalid-`S` guard gives NaN `x` if the
    anchor doc describes failure behavior; otherwise document the guard at anchor level.
  - Optional: state that the SciPy shape convention is under RowMajor; under ColMajor the axes
    transpose as shown.

**`PinvResult`, `LstsqResult` export surface:** `PinvResult` not exported; `LstsqResult` is. Don't
change exports in this doc batch; report the gap (affects cheatsheet `:24`, tracking row 70, and
rustdoc links/imports).

**Documentation examples / doc_draft constraints:**
- Policy requires examples to originate from tested `doc_draft` files; drafts for all three
  families now exist (see §11.4) and use `DeviceOpenBLAS` and/or `DeviceFaer` (dev-dependency
  features include `openblas`, `faer`, `linalg`; `rstsr-linalg-traits/Cargo.toml` dev-deps).
  `lstsq` examples must target OpenBLAS (or another BLAS device), never Faer; `pinv`/`matrix_rank`
  examples can use Faer (tier-1 tested), except `pinv((x, rtol_array))`/`PinvRtol` forms which are
  Faer-only and therefore also Faer-testable.
- Do not import `PinvResult` from `rt::linalg`; use `let (pinv, rank) = rt::linalg::pinv(&a).into();`
  or field access on the call result. The pinv draft already imports
  `rstsr_linalg_traits::traits_def::PinvResult` when the type must be named; prose in the anchor doc
  should either link to the `traits_def` path or avoid claiming it is in `rt::linalg`.
  `LstsqResult` is importable from `rt::linalg`.
- `rank` is a tensor (`usize`), not a scalar for `lstsq`/`matrix_rank`; examples printing it must
  use `.to_scalar()`/display; `pinv`'s `rank` is a plain `usize`.
- `PinvRtol` values can be constructed with `PinvRtol::Float(1e-8_f32)` etc.; scalar literal tables
  should show both f32 (`1e-8_f32` or bare literal on f32 input) and f64.

**Tracking / differences / cheatsheet:**
- Update `doc_coverage.csv` rows (family + four type rows) after docs land; `linalg_differences.md`
  has no entries for these families — add inline difference notes in docs and consider registry
  entries (especially `lstsq` rcond default vs SciPy, NumPy `pinv` `1e-15`, `matrix_rank` <2-D and
  expanded rtol, `PinvResult` rank max vs SciPy per-matrix).
- `rstsr/src/docs/cheatsheet_linalg.md` has `pinv`/`matrix_rank` rows but **no `lstsq` row** (only
  the backend note at `:100-103` mentions `lstsq`; `:24` names `PinvResult`). Cheatsheet parity is a
  separate package; flag the missing `lstsq` row and the unexported `PinvResult` name to main
  rather than editing unless assigned.

**Latent behaviors to flag to main (not doc-only, do not fix here):**
1. `PinvResult` missing from prelude (export gap).
2. CPU wide mutable `a` destroyed vs CUDA/HIP wide untouched (device asymmetry; source-derived CPU).
3. Faer zero-size tolerance exact-shape gap (§8.3/§8.4).
4. No validation of negative/NaN tolerances and no finite checks; Faer `pinv` NaN `s` panic.
5. CUDA vs CPU `pinv` NaN-`s` fold difference (untested; pre-existing source).
6. CPU BLAS degenerate `rcond` vendor behavior differs from CUDA clamp; documented conservative
   stance: say `<= 0`/`>= 1` are clamped by CUDA/HIP and by reference LAPACK, while CPU BLAS
   behavior is vendor/library-dependent (the shared test's accepted range 511..=512 shows the
   range of behavior).

---

## 13. Runtime-unverified / source-derived claims (explicit list)

1. **No rstsr build/test/cargo was run by this scout.** Every "tested" claim means "asserted by
   checked-in test code I read"; treat all runtime values as untested by me.
2. **Compile-form matrix** (§1.2–1.4): derived from trait impl sources; not compiled. In
   particular: `pinv((&a, 1e-3))`/`(x, None)` only on Faer; `lstsq` 3-tuple with `None`/driver
   fails; no `TensorMut` for `pinv`/`matrix_rank`; `DeviceFaer`/`DeviceCpuSerial` `lstsq` fails.
3. **Literal inference** (§1.5): verified only with an isolated `rustc` model under `/tmp`; not
   compiled against rstsr (no cargo allowed for this scout).
4. **CPU BLAS wide mutable `a` destruction** (§3.2): source-derived, no test found (shared tests
   cover tall destruction and off-order/broadcast untouched only).
5. **CPU BLAS `pinv` zero-size/empty-batch** (§4.4): source-derived; only CUDA/HIP entry tests and
   Faer tests cover it; shared CPU tests lack a zero-size `pinv`.
6. **Faer empty-input array-tolerance exact-shape gap** (§8.3/§8.4): source-derived; untested; the
   Faer tests only cover a non-broadcastable `[4]` and device mismatch.
7. **Negative/NaN/Inf tolerances** (§2.2, §8.3, §8.4): source-derived, untested; no validation.
8. **NaN/Inf singular values**: device/path differences in `pinv` (CPU NaN-propagating max vs CUDA
   NaN-ignoring `Float::max` fold), Faer `partial_cmp().unwrap()` panic risk, CUDA `matrix_rank`
   device max NaN propagation, and default poisoned-`s` outcomes for `pinv`/`matrix_rank` are all
   source-derived and untested except the `lstsq` nonfinite cells.
9. **CUDA/HIP `pinv`/`matrix_rank` GESVD failure behavior** (§8.4/§8.7): source-derived from the
   shared GESVD info protocol; no dedicated nonfinite tests found for `pinv`/`matrix_rank`.
10. **CUDA/HIP runtime behavior and hardware**: no GPU code was run by me. The measured path split
    (`guard=8/info=12` vs `guard=0/info=20`) is quoted from test comments/assertions and `hip-doc.md`,
    not re-measured; exact HIP `info` values are toolkit-dependent.
11. **CPU degenerate `rcond` vendor behavior** (§2.4): reference LAPACK clamp is read from
    `dlalsd.f`; the shared test comment records oneMKL 2026.2 accepting 511..=512; no claim is made
    for every BLAS vendor. LAPACK v3.12.1 vs master `info=-4` NaN change: master not in the pinned
    checkout.
12. **CUDA/HIP row-major > 2 097 120 row refusal** (§6.3): from `doc.md:594-596` and the test; not
    run.
13. **SciPy zero-size batched `b` norm quirk** (§10.1): read from SciPy source (early bail uses
    `np.linalg.norm(b1, axis=0)` before batch alignment); not executed; flagged as a potential
    SciPy quirk rather than a RSTSR requirement.
14. **Installed probes** (numpy 2.5.4 / scipy 1.18.1) are not the pinned checkouts; used only for
    scalar/rank type and default-cutoff sanity checks and marked as such.
15. **Doc-state statements** (§12): based on the working tree at the time of reading; the writer is
    concurrently editing `traits_def.rs` and adding drafts; re-check by symbol before acting.

---

## Appendix A — quick path index

| Topic | Path |
|--|--|
| Trait/free-fn generation, type docs | `rstsr-linalg-traits/src/traits_def.rs` |
| Prelude/export surface | `rstsr-linalg-traits/src/prelude.rs`, `rstsr-linalg-traits/src/lib.rs`, `rstsr/src/prelude.rs` |
| Batch plan/shapes | `rstsr-linalg-traits/src/stack.rs` |
| CPU BLAS entries | `rstsr-linalg-traits/src/blas_impl/{lstsq,matrix_rank,pinv,svdvals}.rs`, `rstsr-linalg-traits/src/blas_impl/ref_impl_blas.rs` |
| Faer entries | `rstsr-linalg-traits/src/faer_impl/{matrix_rank,pinv,batch}.rs` |
| CUDA/HIP entries | `crates-device/rstsr-cuda/src/linalg/func_impl/{lstsq,matrix_rank,pinv,svdvals}.rs`, `.../ref_impl_blas.rs`, `.../lapack_svd/gesvd.rs`, `.../info.rs`, `.../poison.rs` |
| LAPACK builders | `rstsr-blas-traits/src/lapack_lstsq/gelsd.rs`, `rstsr-blas-traits/src/lapack_svd/gesdd.rs`, `rstsr-blas-traits/src/util/util_error.rs` |
| Device docs | `crates-device/rstsr-cuda/src/linalg/doc.md` (CUDA), `.../hip-doc.md` (HIP) |
| Shared tests | `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_{f64,c64}/{lstsq,pinv,matrix_rank}.rs`, `.../func_f64/pinv.rs` |
| CUDA/HIP tests | `crates-device/rstsr-cuda/tests/entry_develop/test_linalg_entries.rs`, `.../test_linalg_lstsq.rs`, `.../test_linalg_lstsq_cuda.rs`, `.../test_linalg_policy.rs`, `crates-device/rstsr-hip/tests/entry_develop/test_linalg_lstsq_policy.rs` |
| Faer tests | `rstsr-linalg-traits/tests/test_faer_func/func_{f64,c64}.rs` |
| Tracking/drafts | `rstsr-linalg-traits/tests/tracking/doc_coverage.csv`, `rstsr-linalg-traits/tests/doc_draft/`, `rstsr-improve-trajectory/2026-12-17-docs-revamp/linalg_differences.md` |
| References | `~/Git-Others/numpy/numpy/linalg/_linalg.py`, `~/Git-Others/scipy/scipy/linalg/_basic.py`, `~/Git-Others/array-api/src/array_api_stubs/_2024_12/linalg.py`, `~/Git-Others/lapack/SRC/{dgelsd,dlalsd}.f` |

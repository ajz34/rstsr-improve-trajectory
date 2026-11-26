# PLAN — `ldl` on the BLAS devices

Decisions: `DECISIONS.md` (D1–D25). **Nothing is implemented**: this plan is
the hand-off for when the owner gives the go. Branch `261126/blas-ldl`
stacked on `261126/blas-lu` @ `287e78e` (LU is unmerged). Batches in
dependency order; each batch ends with its own verification and is one
commit. **No commit in the rstsr repo until the owner says so** (PR on
instruction only).

**Shared sources.** The five device crates consume `rstsr-blas-traits` /
`rstsr-linalg-traits` through tracked symlinks: `driver_impl/{lapack,lapacke}`
are directory symlinks (a new file there reaches every device at once),
`linalg_auto_impl/<fn>.rs` → `rstsr-linalg-traits/src/blas_impl/`, and
`tests/{driver_impl,linalg_func}/**` → `rstsr-blas-traits/src/blas_tests_impl/`.
Per-device work is new symlinks plus the `mod.rs` lines. `rt::linalg` globs
the linalg-traits prelude, so the `rstsr` facade crate needs no code edit.

**Reading order for the implementer.** `DECISIONS.md`; this file; then the
templates the work is copied from: `rstsr-blas-traits/src/lapack_solve/
{getrf,sysv}.rs`, `rstsr-blas-traits/driver_impl/lapack/solve/sysv.rs`,
`rstsr-linalg-traits/src/blas_impl/{lu_factor,cholesky}.rs`, and SciPy
`scipy/linalg/_decomp_ldl.py` (`~/Git-Others/scipy`).

## B0 — branch

```bash
cd ~/rstsr_pack/rstsr
git checkout 261126/blas-lu && git status --short          # 287e78e, clean
git checkout -b 261126/blas-ldl
```

No `git pull`: the base is the LU branch, not `main`. When the LU PR merges,
`git rebase main` (adjacent-line insertions only).

## B1 — driver tier (`rstsr-blas-traits`) — commit 1

New files:

- `src/lapack_solve/sytrf.rs` — the trait, the builder and the aliases
  (`src/lapack_solve/mod.rs`: `pub mod sytrf;` between `potrf` and `sysv`):

  ```rust
  pub trait SYTRFDriverAPI<T, const HERMI: bool> {
      unsafe fn driver_sytrf(order: FlagOrder, uplo: FlagUpLo, n: usize, a: *mut T, lda: usize,
                             ipiv: *mut blas_int) -> blas_int;
  }

  #[derive(Builder)]
  #[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
  pub struct SYTRF_<'a, B, T, const HERMI: bool>
  where T: BlasFloat, B: DeviceAPI<T>,
  {
      #[builder(setter(into))]      pub a: TensorReference<'a, T, B, Ix2>,
      #[builder(setter(into), default = "None")] pub uplo: Option<FlagUpLo>,
  }
  ```

  `impl` bound `B: BlasDriverBaseAPI<T> + SYTRFDriverAPI<T, HERMI>`; methods:
  - `run_with_info(self) -> Result<(TensorMutable2<'a, T, B>, Tensor<blas_int,
    B, Ix1>, blas_int)>`: `overwritable_convert_with_order(a, order)` (order
    from `get_output_order`, the `SYSV` shape); `uplo` defaulted by the device
    order (`RowMajor => Lower`, `ColMajor => Upper`); square check
    (`rstsr_assert_eq!(a.view().shape(), &[n, n], InvalidLayout, "SYTRF: A
    shape")`); `n == 0` → `(a.clone_to_mut(), empty ipiv, 0)` without a
    driver call; `testify_ld(order, "A")`; `driver_sytrf`; `info < 0` →
    `map_lapack_info(info, "Lapack SYTRF")`; otherwise the factor, `ipiv`
    **unconverted** and `info`.
  - `internal_run` / `run` → `(factor, ipiv)`: `run_with_info` plus
    `map_lapack_info` (rustdoc: "`D(i,i)` exactly zero is an error here; use
    `run_with_info` to obtain the factors").
  - Aliases: `SYTRF<'a, B, T, const HERMI: bool> = SYTRF_Builder<..>`;
    `SSYTRF`, `DSYTRF`, `CSYTRF`, `ZSYTRF` (`HERMI = false`); `CHETRF`,
    `ZHETRF` (`HERMI = true`).
- `driver_impl/lapack/solve/sytrf.rs` — copy of `solve/sysv.rs` reduced to
  one matrix (both `solve/mod.rs`: `pub mod sytrf;`). Real block
  `impl<const HERMI: bool> SYTRFDriverAPI<T, HERMI>` over `[f32]
  [ssytrf_work] [ssytrf_]`, `[f64] [dsytrf_work] [dsytrf_]`; complex block
  with the `HERMI` column over `[Complex<f32>] [csytrf_work] [csytrf_]
  [false]`, `[Complex<f32>] [chetrf_work] [chetrf_] [true]`, `[Complex<f64>]
  [zsytrf_work] [zsytrf_] [false]`, `[Complex<f64>] [zhetrf_work] [zhetrf_]
  [true]`. `fn_work(order, uplo, n, a, lda, ipiv, work, lwork, info)`, the
  RowMajor arm (LAPACKE-literal, house bridge):

  ```rust
  RowMajor => {
      let lda_t = n.max(1);
      // Check leading dimension; Fortran (reference-LAPACK) argument indices
      if lda < n { *info = -4; return *info; }            // LAPACKE reports -5
      // Query optimal working array(s) size if requested
      if lwork == -1 { func_(&uplo.into(), &(n as _), a, &(lda_t as _), ipiv, work, &lwork, info); return *info; }
      // Allocate memory for temporary array(s)
      let mut a_t: Vec<T> = match uninitialized_vec(lda_t * n.max(1)) { Ok(a_t) => a_t, Err(_) => return -1011 };
      let a_slice = from_raw_parts_mut(a, n * lda);
      let la   = Layout::new_unchecked([n, n], [lda as isize, 1], 0);
      let la_t = Layout::new_unchecked([n, n], [1, lda_t as isize], 0);
      // Transpose input matrices
      if orderchange_out_r2c_ix2_cpu_serial(&mut a_t, &la_t, a_slice, &la).is_err() { return -1011; }
      // Call LAPACK function and adjust info
      func_(&uplo.into(), &(n as _), a_t.as_mut_ptr(), &(lda_t as _), ipiv, work, &lwork, info);
      // `info > 0` is a complete factorization (D(i,i) exactly zero): write back
      if *info < 0 { return *info; }
      // Transpose output matrices
      if orderchange_out_c2r_ix2_cpu_serial(a_slice, &la, &a_t, &la_t).is_err() { return -1011; }
      *info
  },
  ```

  The trait impl does the `lwork = -1` query with `work_query: T =
  <T as Zero>::zero()`, `lwork_from_query` (→ `-1010`), `uninitialized_vec`
  (→ `-1010`), and **returns** the final `fn_work` value (the
  `blas-thunk-return-value` rule). Complex arms cast `a as *mut _` / `work
  as *mut _` as `sysv.rs` does.
- `driver_impl/lapacke/solve/sytrf.rs` — the `lapacke/solve/sysv.rs` shape:
  `impl<const HERMI: bool>` over `[f32] [LAPACKE_ssytrf]`, `[f64]
  [LAPACKE_dsytrf]`; `HERMI` column over `[Complex<f32>]
  [LAPACKE_csytrf] [false]`, `[Complex<f32>] [LAPACKE_chetrf] [true]`,
  `[Complex<f64>] [LAPACKE_zsytrf] [false]`, `[Complex<f64>]
  [LAPACKE_zhetrf] [true]`; one call each:
  `lapack_ffi::lapacke::lapacke_func(order as _, uplo.into(), n as _, a, lda
  as _, ipiv)`.

Edits:

- `src/trait_def.rs`, `LapackDriverAPI` under `// lapack_solve`:
  `+ SYTRFDriverAPI<T, false>` and `+ SYTRFDriverAPI<T, true>` (before the
  `SYSVDriverAPI` lines).
- `src/blas_tests_impl/driver_impl/f64/sytrf.rs` (new) + `mod sytrf;` in
  `driver_impl/f64/mod.rs` (before `mod sysv;`) + symlink ×5
  `crates-device/<dev>/tests/driver_impl/f64/sytrf.rs ->
  ../../../../../rstsr-blas-traits/src/blas_tests_impl/driver_impl/f64/sytrf.rs`.
- `crates-device/rstsr-openblas/tests/zero_size/lapack.rs` (real file,
  OpenBLAS only): `sytrf_empty` next to `potrf_empty` — see B4.

Driver test (self-validating, the `getrf.rs` helpers `layout_buffer` /
`layout_view[_mut]` / `check_padding` reused via `super::*` or copied):
`test_dsytrf_layout` over the six layout cases × `device.set_default_order(RowMajor)`
and `(ColMajor)` × n ∈ {1, 2, 3, 5, 6} × `Lower | Upper` on a
symmetric matrix built from the manifest data:
- factored triangle (`Lower`: `j <= i`; `Upper`: `j >= i`) and `ipiv` are
  **equal** to those of the f-contig run of the same `(n, uplo)`;
- block-determinant identity (permutation-free):
  `det(a) ≈ Π_1x1 ldu[k,k] · Π_2x2 (ldu[k,k]·ldu[k+1,k+1] − ldu[k+1,k]·ldu[k,k+1])`
  with blocks decoded from `ipiv` (lower: sub-diagonal pair; upper:
  super-diagonal pair), `det` from `rt::linalg::det`, tolerance `1e-10`;
- in place exactly when `t.c_prefer() || t.f_prefer()` (buffer pointer
  identity of `run_with_info`'s factor), input untouched otherwise;
- padding integrity (`check_padding`);
`test_dsytrf_singular` (`[[1,1,1],[1,1,1],[1,1,2]]`-like rank-2 symmetric:
`run_with_info` gives `info = i > 0` and finite factors, both orders;
`run()` gives `Err(InvalidValue)`), `test_dsytrf_zero_size`.

Verify:

```bash
export RSTSR_DEV=1 RUST_BACKTRACE=1 LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu
cargo check -p rstsr-openblas --all-targets --features "rstsr/backtrace openmp"
cargo test  -p rstsr-openblas --features "rstsr/backtrace openmp" --test tests_driver_impl -- --test-threads=1 sytrf
cargo test  -p rstsr-openblas --features "rstsr/backtrace openmp" --test tests_zero_size  -- --test-threads=1 sytrf
cargo check -p rstsr-openblas --all-targets --features "rstsr/backtrace openmp lapacke"   # LAPACKE thunks compile
cargo check -p rstsr-mkl      --all-targets --features "rstsr/backtrace lapacke"
```

Commit 1 (on instruction): `rstsr-blas-traits: add SYTRF/HETRF driver and layout tests`.

## B2 — types, traits and composition (`rstsr-linalg-traits`) — commit 2

- `src/traits_def.rs`:
  - the three `duplicate_item` tables: `[LdlAPI] [ldl] [ldl_f]` after the
    `[InvAPI]` row (alphabetical);
  - new `#region ldl` (before `#region lu`):
    `pub struct LdlResult<LU, D, Perm> { pub lu: LU, pub d: D, pub perm:
    Perm }` + `From<(LU, D, Perm)>` and `Into`, the `LuFactorResult` shape.
    Rustdoc: the SciPy relation `A = lu @ d @ luᴴ` (`luᵀ` for a symmetric
    complex input), shapes under both device orders, `lu[perm, :]`
    triangular, `d` block diagonal with 1×1 / 2×2 blocks, singular-`d` is no
    error, see-also `solve_symmetric`.
- `src/prelude.rs`: `LdlAPI` in `rstsr_traits` (after `InvAPI`), `ldl`,
  `ldl_f` in `rstsr_funcs` (after `inv_f`), `LdlResult` in `rstsr_structs`.
- `src/ref_impl_blas.rs`, new `#region ldl` after `#region lu`:

  ```rust
  /// LAPACK `?SYTRF` / `?HETRF` pivot array → the row-swap sequence and the
  /// block sizes of `D` (SciPy `_ldl_sanitize_ipiv`).
  pub fn ldl_sanitize_ipiv(ipiv: &[blas_int], lower: bool) -> Result<(Vec<usize>, Vec<u8>)> {
      let n = ipiv.len();
      let mut swap: Vec<usize> = (0..n).collect();
      let mut pivots = vec![0u8; n];
      let mut skip_2x2 = false;
      // partner-row and block-start offsets; lower scans indices ascending, upper descending
      let (x, y) = if lower { (1isize, 0isize) } else { (-1, -1) };
      let inds: Vec<isize> = if lower { (0..n as isize).collect() } else { (0..n as isize).rev().collect() };
      for ind in inds {
          if skip_2x2 { skip_2x2 = false; continue; }
          let k = ind as usize;
          let cur = ipiv[k];
          if cur > 0 {
              if cur as usize != k + 1 { swap[k] = swap[cur as usize - 1]; }
              pivots[k] = 1;
          } else if cur < 0 && (0..n as isize).contains(&(ind + x)) && cur == ipiv[(ind + x) as usize] {
              // first row of a 2x2 block; the interchanged rows are (-cur-1, -cur)
              if -cur != (ind + 2) as blas_int { swap[(ind + x) as usize] = swap[(-cur) as usize - 1]; }
              pivots[(ind + y) as usize] = 2;
              skip_2x2 = true;
          } else {
              return Err(rstsr_error!(InvalidValue, "ldl: invalid pivot array returned by the factorization"));
          }
      }
      Ok((swap, pivots))
  }
  ```

  (Literal port. The `-cur != ind + 2` guard is the "no interchange" test
  for the lower form — dropping it would corrupt `swap`; for the upper form
  the assignment is a no-op there. `swap` is read sequentially, so the scan
  direction is part of the contract.)

  ```rust
  /// SciPy `ldl` of one 2-D slice, written into the pre-zeroed `lu` and `d`
  /// `(N, N)` and `perm` `(N,)`; returns LAPACK's `info` (`i > 0`: `D(i,i)`
  /// is exactly zero, the factors are complete).
  pub fn ref_impl_ldl_into_f<T, B>(a: TensorReference<'_, T, B, Ix2>, hermitian: bool, uplo: FlagUpLo,
                                   mut lu: TensorMut<'_, T, B, Ix2>, mut d: TensorMut<'_, T, B, Ix2>,
                                   mut perm: TensorMut<'_, usize, B, Ix1>) -> Result<usize>
  ```

  Steps (SciPy `_ldl_get_d_and_l` then `_ldl_construct_tri_factor`):
  1. The builder under `device.with_blas_num_threads(nthreads, task)` (the
     `ref_impl_lu_factor_f` shape) — the const generic needs a `match`, as in
     `ref_impl_solve_symmetric_f`:
     `match hermitian { false => SYTRF::<_, _, false>::default().a(a.view()).uplo(uplo).build()?.run_with_info(), true => SYTRF::<_, _, true>::default()….run_with_info() }`
     → `(ldu, ipiv, info)`.
  2. `ldl_sanitize_ipiv(ipiv.raw(), lower)` (`ipiv.raw()` is the
     `&[blas_int]` storage; `lower = uplo == Lower`).
  3. `d` diagonal and `lu` unit diagonal: `d[[k, k]] = ldu_v[[k, k]]`,
     `lu[[k, k]] = T::one()`; the strict part by row / column slices (the
     `ref_impl_lu_into_f` style, slice-level `assign_f`, not per element):
     lower `lu.i_mut((j + 1..n, j)).assign_f(ldu_v.i((j + 1..n, j)))`, upper
     `lu.i_mut((i, i + 1..n)).assign_f(ldu_v.i((i, i + 1..n)))`.
  4. 2×2 blocks (walk `pivots`: `1` → next, `2` → block at `blk_i`):
     `v = ldu_v[[blk_i + x, blk_i + y]]` with `(x, y) = (1, 0)` lower /
     `(0, 1)` upper; `d[[blk_i + x, blk_i + y]] = v`,
     `d[[blk_i + y, blk_i + x]] = if hermitian { v.conj() } else { v }`;
     `lu[[blk_i + x, blk_i + y]] = T::zero()`.
  5. Row interchanges (SciPy `_ldl_construct_tri_factor`): `perm_v =
     0..n`; lower scans `ind = n-1 … 0`, upper `0 … n-1`; for `s_ind =
     swap[ind] != ind`: column range lower `[ind, n)` extended to
     `[ind - 1, n)` when `pivots[ind] == 0` (second row of a block), upper
     `[0, ind + 1)` extended to `[0, ind + 2)` when `pivots[ind] == 2`;
     swap the two row ranges of `lu` through `IterLayout::new(view.layout(),
     TensorIterOrder::C)` offsets of the two row views and
     `lu.raw_mut().swap(a, b)` (the `lu_factor` offset pattern: offsets are
     absolute into the parent buffer); `perm_v.swap(s_ind, ind)`.
  6. `perm` = stable argsort of `perm_v`, written through `IterLayout`
     offsets of the `perm` view (`raw_mut()[*dst] = src`).
  7. Return `info as usize`.

  Helpers stay private except `ldl_sanitize_ipiv`; bounds as
  `ref_impl_lu_into_f` (`B: LapackDriverAPI<T> + DeviceAPI<usize, Raw =
  Vec<usize>> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, IxD, IxD> +
  OpAssignAPI<T, IxD>`).
- Unit test in the `ref_impl_blas.rs` `mod tests` — `ldl_sanitize_ipiv`
  against SciPy's helper (ground truth generated by SciPy 1.18.1):

  | `lower` | `ipiv` | `swap` | `pivots` |
  |--|--|--|--|
  | true  | `[1, 2, 3]`       | `[0, 1, 2]` | `[1, 1, 1]` |
  | true  | `[3, 2, 3]`       | `[2, 1, 2]` | `[1, 1, 1]` |
  | true  | `[-2, -2, 3]`     | `[0, 1, 2]` | `[2, 0, 1]` |
  | true  | `[1, -3, -3, 4]`  | `[0, 1, 2, 3]` | `[1, 2, 0, 1]` |
  | true  | `[2, 2, -3, -3]`  | `[1, 1, 2, 2]` | `[1, 1, 2, 0]` |
  | false | `[1, 2, 3]`       | `[0, 1, 2]` | `[1, 1, 1]` |
  | false | `[3, 2, 3]`       | `[2, 1, 2]` | `[1, 1, 1]` |
  | false | `[1, -2, -2]`     | `[0, 1, 2]` | `[1, 2, 0]` |
  | false | `[1, -3, -3, 4]`  | `[0, 2, 2, 3]` | `[1, 2, 0, 1]` |
  | false | `[3, 3, 1, 4]`    | `[0, 0, 0, 3]` | `[1, 1, 1, 1]` |
  | true  | `[1, -2, 3]`, `[1, 2, 0]`, `[1, 0, 2]` | → `Err(InvalidValue)` | |

Verify:

```bash
cargo check -p rstsr-linalg-traits
cargo test  -p rstsr-linalg-traits --lib
```

Commit 2: `rstsr-linalg-traits: add LdlAPI, LdlResult and the BLAS composition`.

## B3 — entry and device wiring — commit 3

- `src/blas_impl/ldl.rs` (new), `//!` module doc (title one sentence; named
  paragraphs: shapes, the `uplo` / `hermitian` options and the `Lower`
  default on both device orders, input destruction, only the selected
  triangle is read, the Hermitian diagonal note, singular `d`, zero size,
  errors — the `lu_factor.rs` wording):

  ```rust
  #[allow(clippy::type_complexity)]
  pub fn blas_impl_ldl_f<T>(a: TensorReference<'_, T, DeviceBLAS, IxD>, hermitian: bool, uplo: Option<FlagUpLo>)
      -> Result<(Tensor<T, DeviceBLAS, IxD>, Tensor<T, DeviceBLAS, IxD>, Tensor<usize, DeviceBLAS, IxD>)>
  ```

  `StackLayout::new(a.layout(), 2, order)`; square check (the `cholesky`
  message, "ldl: the matrix must be square, got {}x{}"); `uplo.unwrap_or(
  Lower)`; outputs `zeros_f` in the device order — `lu`, `d`:
  `stack_shape(&batch, &[n, n], order)`, `perm`: `stack_shape(&batch, &[n],
  order)`; `overwritable_convert_with_order(a, order)` once for the stack;
  per slice `stack_slice_at_mut(..)?.into_dim::<Ix2>()` into
  `ref_impl_ldl_into_f`, no `clone_to_mut` (nothing is written back: an
  off-order mutable input stays untouched); the loop under
  `device.with_blas_num_threads(nthreads, task)` (the `lu_factor.rs` body);
  skip the loop when `n == 0` or the batch is empty.

  Overloads (the `cholesky.rs` / `solve_symmetric.rs` tables):

  ```rust
  // full-args: core on (Tr, bool, Option<FlagUpLo>), four input kinds
  [T, D, R: DataAPI<Data = Vec<T>>] [&TensorAny<R, T, DeviceBLAS, D>];
  ['a, T, D]                        [TensorView<'a, T, DeviceBLAS, D>];
  [    T, D]                        [Tensor<T, DeviceBLAS, D>];
  ['a, T, D]                        [TensorMut<'a, T, DeviceBLAS, D>];
  //   -> Out = LdlResult<Tensor<T, DeviceBLAS, D>, Tensor<T, DeviceBLAS, D>, Tensor<usize, DeviceBLAS, D::SmallerOne>>
  // sub-args
  [(Tr, bool, FlagUpLo)] [(a, hermitian, uplo)] [(a, hermitian, Some(uplo))];
  [(Tr, bool,         )] [(a, hermitian,     )] [(a, hermitian, None      )];
  [(Tr,       FlagUpLo)] [(a,            uplo)] [(a, true,      Some(uplo))];
  [(Tr,               )] [(a,                )] [(a, true,      None      )];
  ```

  `D: DimAPI + DimSmallerOneAPI`, `D::SmallerOne: DimAPI`; device bounds as
  `lu_factor.rs` (`LapackDriverAPI<T> + DeviceAPI<usize, Raw = Vec<usize>> +
  DeviceCreationAnyAPI<T> + DeviceCreationNumAPI<usize> +
  OpAssignArbitaryAPI<T, IxD, IxD> + OpAssignAPI<T, IxD>`). All four kinds
  return fresh tensors (`into_dim::<D>()` / `into_dim::<D::SmallerOne>()`).
- Per device ×5 (`openblas`, `mkl`, `blis`, `aocl`, `kml`):

  ```bash
  for d in openblas mkl blis aocl kml; do
    ln -s ../../../../rstsr-linalg-traits/src/blas_impl/ldl.rs crates-device/rstsr-$d/src/linalg_auto_impl/ldl.rs
  done   # then `pub mod ldl;` after `pub mod inv;` in each linalg_auto_impl/mod.rs
  ```

Verify (all six configurations):

```bash
cargo check -p rstsr-openblas --all-targets --features "rstsr/backtrace openmp"
cargo check -p rstsr-mkl      --all-targets --features "rstsr/backtrace"
cargo check -p rstsr-blis     --all-targets --features "rstsr/backtrace"
cargo check -p rstsr-aocl     --all-targets --features "rstsr/backtrace"
cargo check -p rstsr-kml      --all-targets --features "rstsr/backtrace"
cargo check -p rstsr-openblas --all-targets --features "rstsr/backtrace openmp ilp64"
```

Commit 3: `rstsr-linalg-traits: add the ldl entry for the BLAS devices`.

## B4 — tests and validators — commit 4

- Validators `blas_tests_impl/linalg_func/func_validation_{f64,c64}.py`,
  sections `# ### ldl` (SciPy 1.18.1, `check_finite=False`); the literals go
  into the Rust tests at `1e-8`:

  ```python
  # f64
  a = a_raw[:1024*1024].copy().reshape(1024, 1024); a = a + a.T
  lu, d, perm = scipy.linalg.ldl(a, check_finite=False)                    # lower
  lu, d, perm = scipy.linalg.ldl(a, lower=False, check_finite=False)       # upper
  # c64 (a_raw is the c64 manifest array)
  ac = a_raw[:1024*1024].copy().reshape(1024, 1024)
  ah, asym = ac + ac.conj().T, ac + ac.T
  lu, d, perm = scipy.linalg.ldl(ah, check_finite=False)                      # Hermitian lower
  lu, d, perm = scipy.linalg.ldl(ah, lower=False, check_finite=False)         # Hermitian upper
  lu, d, perm = scipy.linalg.ldl(asym, hermitian=False, check_finite=False)   # symmetric lower
  ```

  | case | `fp(lu)` | `fp(d)` | `fp(perm)` |
  |--|--|--|--|
  | f64 lower | `278.035031383` | `-1206.931902683` | `-868.556996` |
  | f64 upper | `-40.674750563` | `1613.307271288` | `-1842.922386` |
  | c64 Hermitian lower, `fp(abs ·)` | `-40.081477868` | `-755.721723672` | `-5295.552241` |
  | c64 Hermitian upper, `fp(abs ·)` | `51.808720927` | `-180.086817997` | `2583.421176` |
  | c64 symmetric lower, `fp(abs ·)` | `33.914606804` | `184.865319971` | `1695.094481` |

  (Values observed in the planning probe, 9 decimals; re-run the validator
  for full digits. `perm` is fingerprinted as `perm.map(|&v| v as f64)`, the
  `lu_factor` convention.)
- `blas_tests_impl/linalg_func/func_f64/ldl.rs` (new; `mod ldl;` in
  `func_f64/mod.rs` after `mod inv;`; symlink ×5
  `crates-device/<dev>/tests/linalg_func/func_f64/ldl.rs ->
  ../../../../../rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/ldl.rs`):
  - `test_ldl` — the two fingerprints above, shapes asserted;
  - `test_ldl_relations` — n ∈ {1, 2, 3, 5, 6} from manifest blocks
    `a + aᵀ`, lower and upper: `lu @ d @ luᵀ ≈ a`, `lu[perm, :]` unit
    triangular, `d` block diagonal, `perm` a permutation (helper
    `check_ldl(a, &result, lower, hermitian)` counting 2×2 blocks);
    `hermitian = false` on real input equals the default; constructed 2×2
    cases (random real matrices of these sizes give none): zero-diagonal
    `[[0, 1, 0], [1, 0, 0], [0, 0, 3]]` → `lu = I`, `d = diag(0, 0, 3)`
    with `d[1, 0] = 1` (lower) / `d[0, 1] = 1` (upper), `perm = [0, 1, 2]`;
    the SciPy docstring matrix upper → `lu = [[0, 0, 1], [0, 1, -0.5],
    [1, 1, 1.5]]`, `d = diag(-5, 1.5, 2)`, `perm = [2, 1, 0]`; its
    symmetrized form `S = A + Aᵀ` lower → `lu = [[1, 0, 0], [-0.25, 1, 0],
    [0.75, 0.2, 1]]`, `d = diag(4, 3.75, -0.4)`; upper → `lu = [[1, -0.25,
    1.5], [0, 1, 0], [0, 0, 1]]`, `d = diag(-0.75, 4, 2)`;
  - `test_ldl_singular` — `zeros(3, 3)` → `lu = I`, `d = 0`, `perm = [0, 1,
    2]`; a rank-2 symmetric `Q diag(1, 0, 2) Qᵀ` → finite factors, singular
    `d`;
  - `test_ldl_batch` — stack `[2, 3]` of `(5, 5)` slices, both device orders
    × both storage orders: per-slot parity with the 2-D calls (the
    `lu_factor.rs` loop), owned / `&t` / `view_mut()` inputs agree;
  - `test_ldl_layouts` — f / c / strided inputs;
  - `test_ldl_inplace` — owned / `view_mut()` consumed and destroyed (the
    input buffer no longer equals the data; padded buffer intact);
    **off-order mutable input untouched** (no write-back: outputs are
    fresh);
  - `test_ldl_unreferenced_triangle` — garbage (NaN) in the non-selected
    triangle changes nothing;
  - `test_ldl_overloads` — the four forms on a 4×4 block × four input kinds;
    tuple conversion `(lu, d, perm)`;
  - `test_ldl_zero_size` — `(0, 0)`, `(2, 0, 0)`, `(0, 3, 3)`;
  - `test_ldl_ndim_error` — 1-D → `InvalidLayout`; non-square →
    `InvalidLayout`.
- `func_c64/ldl.rs` (new; `mod ldl;` after `mod inv;`; symlink ×5): the
  three fingerprints above; `test_ldl_relations` (`lu d luᴴ` Hermitian /
    `lu d luᵀ` symmetric; `d` Hermitian / symmetric as requested; complex
    Hermitian diagonal → same result as with the imaginary part dropped;
    2×2 block `[[0, 1 + 1j], [1 - 1j, 0]]` (both forms give `lu = I`,
    `perm = [0, 1]`): Hermitian lower and upper → `d = [[0, 1 + 1j],
    [1 - 1j, 0]]`; symmetric (`hermitian = false`) lower → `d = [[0, 1 -
    1j], [1 - 1j, 0]]`, upper → `d = [[0, 1 + 1j], [1 + 1j, 0]]` — no
    conjugation); overloads, batch, layouts,
    in-place, unreferenced triangle, zero-size, singular, `ndim` error.
- `crates-device/rstsr-openblas/tests/zero_size/lapack.rs`: `sytrf_empty` —
  `DSYTRF::default().a(a.view()).build().unwrap().run_with_info().unwrap()`
  on `(0, 0)` → factor `[0, 0]`, `ipiv` `[0]`, `info = 0`.

Verify (env per the `blas-lapacke-mkl-test-env` memory):

```bash
export RSTSR_DEV=1 RUST_BACKTRACE=1
# OpenBLAS lapack (system 0.3.32)
LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu cargo test -p rstsr-openblas --features "rstsr/backtrace openmp" \
  --test tests_linalg_func -- --test-threads=1 ldl
# OpenBLAS lapacke (conda 0.3.34 symlink dir), MKL 2026.1, AOCL 5.3.0: the ldl / sytrf subsets
# validators
~/miniconda3/envs/torch/bin/python rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_validation_f64.py
~/miniconda3/envs/torch/bin/python rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_validation_c64.py
```

Time the subset (`--report-time`, nightly): five 1024 factorizations in
`test_ldl` — expected well under a second each (LU's 1024 `GETRF` is
≈ 70 ms); everything else at n ≤ 6.

Commit 4: `rstsr-blas-traits: add linalg tests for ldl`.

## B5 — docs, lint, close-out — commit 5

- `rstsr/src/docs/cheatsheet_linalg.md`, one "DeviceFaer backend notes"
  bullet after the `lu` bullet (no table row):

  > **`ldl`** (SciPy `ldl`, LAPACK `SYTRF` / `HETRF`) is **BLAS-only**:
  > there is no `DeviceFaer` entry. `ldl(&a)` returns `LdlResult { lu, d,
  > perm }` (destructurable as a 3-tuple) with `A = lu @ d @ luᴴ` and
  > `lu[perm, :]` unit lower triangular; `d` is the dense block-diagonal
  > matrix with 1×1 and 2×2 blocks. `ldl((&a, Lower))` / `Upper` selects
  > the triangle of `a` that is read and the outer factor (default `Lower`,
  > on both device orders); `ldl((&a, false))` factorizes a complex
  > **symmetric** matrix (`A = lu @ d @ luᵀ`). Only the selected triangle is
  > read; a singular `d` (`info > 0`) is no error; an in-order owned or
  > mutable input is consumed and destroyed (pass `a.view()` to keep it).

- `rstsr/src/docs/array_api_standard_extension.md`, one note after the LU
  note: `rt::linalg::ldl` (SciPy `ldl`, the pivoted `L D Lᴴ` factorization)
  is an RSTSR extension beyond the Array API and NumPy; BLAS devices only.
- Lint / docs:

  ```bash
  cargo clippy -p rstsr-blas-traits   --all-targets -- -D warnings
  cargo clippy -p rstsr-linalg-traits --all-targets -- -D warnings
  cargo clippy -p rstsr-openblas --all-targets --features "rstsr/backtrace openmp" -- -D warnings
  cargo clippy -p rstsr-mkl      --all-targets --features "rstsr/backtrace" -- -D warnings
  cargo clippy -p rstsr          --all-targets --features "rstsr/backtrace row_major linalg" -- -D warnings
  cargo fmt --check
  cargo doc --no-deps -p rstsr-linalg-traits
  cargo doc --no-deps -p rstsr --features linalg
  cargo test -p rstsr --features linalg --test cheatsheet_linalg
  ```

- Commit 5: `rstsr: document ldl in the linalg notes`.
- Close-out in the trajectory repo: `README.md` in this directory (rstsr
  commits, results table, gotchas), memory `rstsr-blas-ldl.md` + index line;
  update `MEMORY.md` by appending (the repo's `main` is diverged from
  `origin/main`; resolve on rebase as the remote note says).

## Risk register

- **`swap` guard**: the `-cur != ind + 2` test in `ldl_sanitize_ipiv` is
  load-bearing for the lower form (no-interchange blocks); the scan
  direction is part of SciPy's contract because `swap` is read sequentially.
- **Block offsets differ by form**: `(x, y) = (1, 0)` lower, `(0, 1)` upper;
  in the row-interchange loop the block test is `pivots[ind] == 0` for
  lower and `== 2` for upper, and the column range extends differently.
  Covered by the unit table and by the 2×2 cases on both forms.
- **Raw-offset arithmetic**: `IterLayout` offsets are absolute into the
  parent buffer (`raw_mut()`), never local `(i, j)` on `raw()` — the
  `rstsr-tensor-view-raw-pitfalls` note; the row-range swap must build the
  offsets from the *sliced row views*.
- **Hermitian diagonal**: LAPACK stores it real (`zhetf2.f` writes
  `CMPLX(DBLE(A(J,J)), 0)`); `d` takes it as stored, as SciPy does.
- **No write-back**: unlike `lu_factor`, an off-order mutable input is left
  untouched (outputs are fresh); the in-place test must assert *untouched*,
  not equality with the result.
- **`duplicate_item` traps**: cells in brackets, locals never named like
  items, the `'a` lifetime only in rows whose `Tr` carries one
  (`duplicate-item-identifier-traps`).
- **Fingerprints across LAPACK builds** (measured): `perm` identical on
  system OpenBLAS 0.3.32, conda OpenBLAS 0.3.34, MKL 2026.1, AOCL 5.3.0;
  deltas ≤ `1.3e-10` (f64) and ≤ `5.6e-10` (c64 modulus); house tolerance
  `1e-8` has margin.
- **BLIS / KML**: compile-checked only; their runtime export of `?hetrf` is
  not verified on this machine (as for every LAPACK entry so far).
- **Debug-build cost**: the helper loops are O(n²) per slice; keep the
  triangular copy slice-level (`assign_f`) and the row swaps offset-based.
- **`/tmp` quota**: build with `TMPDIR=$HOME/.cache/tmp-cargo`.
- **Probing rule**: never load two LAPACK libraries into one probe process
  when checking portability — MKL loaded before AOCL's libflame made AOCL's
  complex `?hetrf` / `?sytrf` return a different permutation and NaNs in a
  ctypes probe, while AOCL alone (or after the OpenBLAS builds) agrees with
  SciPy to `5.6e-10`. One process per library. The rstsr suites link one
  library per crate and are not affected.

## Verification checklist (all before the PR)

1. B1 driver tests green under OpenBLAS `lapack` and `lapacke`; zero-size
   harness green.
2. B2 unit test green; `cargo check -p rstsr-linalg-traits` clean.
3. B3 six `cargo check --all-targets` configurations clean.
4. B4 fingerprints green on OpenBLAS (both features), MKL, AOCL; validators
   run; timings recorded.
5. B5 clippy / fmt / doc / cheatsheet test green.
6. Five commits, each `cargo check`-able on its own; nothing pushed.

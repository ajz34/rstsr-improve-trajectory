# PLAN — the Schur-family matrix functions (`sqrtm` / `logm` / `fractional_matrix_power` / `funm`) on the BLAS devices

To execute on rstsr `261128/blas-matrix-functions` @ `62292e5` (from `main`
`e1edfc8`), following `DECISIONS.md` D1–D26. Six batches matching the commit
plan; nothing committed in rstsr until the owner's word. Machine facts for
the verification matrix: the schur `PLAN.md` (test env, MKL / AOCL
variables, `RSTSR_DEV=1`, `--test-threads=1`, validators via
`~/miniconda3/envs/torch/bin/python`).

## Batches

### B1 — `?TRSYL` driver (D16)

Files (the `gees.rs` shape, `rstsr-blas-traits`):

- `src/lapack_eig/trsyl.rs`: `pub trait TRSYLDriverAPI<T>` (`unsafe fn
  driver_trsyl(order, trana: char, tranb: char, isgn: blas_int, m, n, a:
  *const T, lda, b: *const T, ldb, c: *mut T, ldc, scale: *mut T::Real) ->
  blas_int`); builder `TRSYL_<'a, 'b, 'c, B, T>` — fields `a: TensorView`
  (the `m × m` quasi-triangular `A`), `b: TensorView` (the `n × n`
  quasi-triangular `B`), `c: TensorReference` (the `m × n` right-hand side,
  overwritten by the solution), `trana: FlagTrans = NoTrans`, `tranb:
  FlagTrans = NoTrans`, `isgn: blas_int = 1`. `run_with_info()` →
  `(TensorMutable2<'c, T, B>, T::Real, blas_int)`; `run()` → `(TensorMutable2,
  T::Real)` through `map_lapack_info(info, "Lapack TRSYL")`. One order per
  call from `get_output_order(&[Some((c.c_prefer(), c.f_prefer()))], &[(a…),
  (b…)], default)`; `a`, `b` converted to that order by
  `overwritable_convert` on a view (read-only → owned copy in the order),
  `c` by `overwritable_convert_with_order`; square checks on `a`, `b`;
  `testify_ld` on the three; zero size (`m == 0 || n == 0`): `c` returned
  as is, `scale = 1`, `info = 0`, no call. Aliases `TRSYL` / `STRSYL` /
  `DTRSYL` / `CTRSYL` / `ZTRSYL`. Rustdoc: "`?TRSYL` solves the Sylvester
  equation `op(A) X ± X op(B) = scale · C`."
- `driver_impl/lapack/eig/trsyl.rs`: `xxx_work` thunk (`[f32]/[f64]` and
  `[Complex<f32>]/[Complex<f64>]` duplicate blocks; `ColMajor` → direct FFI;
  `RowMajor` → `lda_t = m.max(1)`, `ldb_t = n.max(1)`, `ldc_t = m.max(1)`,
  the four checks (`lda < m` → `-7`, `ldb < n` → `-9`, `ldc < m` → `-11`,
  and LAPACKE's `ldc < n` → `-12`), three transposes in (`a`, `b`, `c`:
  `orderchange_out_r2c_ix2_cpu_serial`), the call, `c` transposed back
  when `info == 0`; allocation / bridge failure `-1010` / `-1011`) + the
  trait impl (`pub unsafe fn trsyl_work` + `impl TRSYLDriverAPI<T> for
  DeviceBLAS` returning the thunk's return value). No workspace, no query.
- `driver_impl/lapacke/eig/trsyl.rs`: passthrough `impl TRSYLDriverAPI<T>`
  (real / complex duplicate blocks) calling `lapack_ffi::lapacke::
  LAPACKE_?trsyl(order as _, trana as _, tranb as _, isgn, m as _, n as _,
  a, lda as _, b, ldb as _, c, ldc as _, scale)`; no bridge, no query.
- Registration: `pub mod trsyl;` in `src/lapack_eig/mod.rs` (+ `pub use
  trsyl::*`), `driver_impl/lapack/eig/mod.rs`, `driver_impl/lapacke/eig/
  mod.rs`; `+ TRSYLDriverAPI<T>` in `trait_def.rs` `LapackDriverAPI` (the
  `// lapack_eig` group). The five devices pick it up through the existing
  symlinks (OpenBLAS / MKL also carry `lapacke`).
- Tests: `blas_tests_impl/driver_impl/f64/trsyl.rs` (new; `mod trsyl;` in
  `driver_impl/f64/mod.rs`; symlinked by the devices as the other driver
  test files), validator section `# ### trsyl` in
  `driver_validation_f64.py`:
  `test_dtrsyl` (1024 × 1024 `A = T1`, `B = T2` from two Schur forms of the
  manifest; residual `‖A X + X B − scale·C₀‖_max ≤ 1e-10`, `scale`
  read-back), `test_dtrsyl_layout_matrix` (the `make_case` 5 layouts ×
  `(m, n) ∈ {(1, 1), (2, 3), (3, 2), (5, 6)}` × both orders: parity of `C`
  and `scale` against the f-contig run; `c` in-place identity where
  applicable), `test_ztrsyl_layout_matrix`, `test_dtrsyl_zero_size`
  (`m = 0`, `n = 0`: no call, `C` untouched), `test_dtrsyl_singular_info`
  (`A = B = [[0]]`: `run_with_info` → `info = 1`; `run` → `InvalidValue`),
  `test_dtrsyl_rejects_non_square` (`InvalidLayout`). Zero-size harness:
  `trsyl_empty` in the OpenBLAS `tests/zero_size/lapack.rs`.

Gate: `cargo test -p rstsr-openblas --test tests_driver_impl` under `lapack`
and `lapacke`; MKL / AOCL the same; BLIS / KML `cargo check`.

> **Delivered 2026-11-28** (uncommitted in rstsr, branch
> `261128/blas-matrix-functions`), against D16 as corrected (see D27/D28 in
> DECISIONS): the user-side RowMajor checks are `lda >= m`, `ldb >= n`,
> `ldc >= n` (`-7` / `-9` / `-11`); the plan's drafted "`ldc < m` → `-11`,
> LAPACKE adds `ldc < n` → `-12`" was wrong. `C` is written back for
> `info >= 0`. Tests as planned plus `test_ztrsyl_1x1_closed_form`
> (`A = [i]`, `B = [2i]`, `C = [1]` → `x = -i/3`) and
> `test_ztrsyl_residual` (Schur-form operands, `C` snapshotted); the layout
> matrices use `(m, n) ∈ {(1, 1), (2, 3), (3, 2), (5, 6), (6, 5)}` with
> per-case logical references (D28). Full gate green: OpenBLAS
> lapack/lapacke, MKL, AOCL driver suites (129 tests each), `trsyl_empty`
> zero-size harness (lapack + lapacke), BLIS / KML / ilp64 `cargo check
> --all-targets`, clippy `--all-targets --all-features -- -D warnings`
> (0 errors), `cargo fmt --check`, `cargo doc` (one pre-existing orgqr
> warning), `driver_validation_f64.py` (exit 0).
>
> **Review follow-up (2026-11-28, two-axis review of the test commit,
> P1 items only, uncommitted):** D19's ld-check item is **unreachable
> through the builder** (`lapack_eig/trsyl.rs` tightens `A`/`B`/`C` by
> `into_contig_f` / `overwritable_convert_with_order` before
> `testify_ld`), so it is covered on the raw driver instead:
> `test_dtrsyl_driver_ld_checks` calls `DeviceBLAS::driver_trsyl`
> RowMajor with `lda < m` / `ldb < n` / `ldc < n` → `-7` / `-9` / `-11`
> on the translation layer, LAPACKE's own 1-based positions `-8` / `-10` /
> `-12` under the `lapacke` feature (OpenBLAS and MKL agree). The flag gap
> is closed by `test_dtrsyl_flags` / `test_ztrsyl_flags`: `op(A) X + isgn
> X op(B) = scale C` residual for `T` (real) and `C` (complex) × `isgn =
> ±1`, `FlagTrans::CN` rejected. Two facts learned: LAPACK's complex
> `?TRSYL` accepts no `trana = 'T'` (illegal argument 1), and `isgn = -1`
> needs `A`/`B` spectra apart — operands from the same data pool share
> diagonal entries and give a singular pair. Gate re-run green: OpenBLAS
> lapack / lapacke, MKL lapack / lapacke, AOCL (11 TRSYL tests each),
> `trsyl_empty`, BLIS / KML / ilp64 check, clippy `-D warnings` on the
> five device crates, fmt.

### B2 — the `matfun/` kernels (D14, D17, D22)

`rstsr-blas-traits/src/matfun/` (`pub mod matfun;` in `lib.rs`; **not**
re-exported in any prelude):

| file | items (column-major `&[T]` / `&mut [T]` + `ld`; `T: BlasFloat`) |
|--|--|
| `mod.rs` | module doc (one sentence: "Matrix-function kernels over LAPACK buffers: 1:1 ports of the SciPy 1.18.1 algorithms"), re-exports |
| `triangular.rs` | `is_quasi_upper_triangular(t, n, ld) -> bool` (everything below the first subdiagonal exactly zero); `is_upper_triangular` (strict, for the complex / triangular-input test of `logm`/`fmp`); `has_2x2_blocks(t, n, ld)`; `spectrum_of_real_quasi_triangular(t, n, ld) -> Vec<Complex<T::Real>>` (1x1 blocks; 2x2 `[a b; c a]` → `a ± sqrt(-bc) i` — the closed form replacing `?LANV2`, D17) |
| `rsf2csf.rs` | `rsf2csf<T>(t: &mut [T], z: &mut [T], n, ld_t, ld_z)` (SciPy's bottom-up loop `m = n−1..1`: for a non-negligible `t[m, m−1]`, `mu = eig(t[m−1:m+1, m−1:m+1]) − t[m, m]`, `r = ‖(mu[0], t[m, m−1])‖`, `c = mu[0]/r`, `s = t[m, m−1]/r`, the Givens `G = [[c̄, s], [−s, c]]` applied left to `t[m−1:m+1, m−1:]`, right (conj-transposed) to `t[:m+1, m−1:m+1]` and to `z[:, m−1:m+1]`; then `t[m, m−1] = 0`); written on **contiguous column-major buffers only** (the contract comment, D13) |
| `sqrtm.rs` | `sqrtm_recursion<T>(t: &mut [T], ld, n, wr: &[T::Real], wi: &[T::Real]) -> bool` (real form: the C kernel's `sqrtm_recursion_d` — 1x1 `sqrt`, 2x2 triangular `(c == 0)` and complex-pair closed forms, the recursive split that never cuts a 2x2 block, `?TRSYL` through the builder for the off-diagonal block with the `scale` applied to that block, the `n == 3` both-singular `inf` guard; returns `info != 0`); `real_schur_to_complex<T>(t: &mut [Complex<T::Real>], z, n, ld, wr, wi)` (the kernel's in-place "zebra" + rotation: `U` from `wr/wi`, applied left and right; returns the new `n × n` complex `T`, `Z`) |
| `sqrtm_triu.rs` | `sqrtm_triu<T>(t: &[T], ld, n) -> Vec<T>` (SciPy `_sqrtm_triu`: `R = diag(sqrt(diag))`, the within-block loop (the Cython `within_block_loop`, `1x1/1x2/2x1/2x2` cases by `?TRSYL` or closed forms), the between-block `?TRSYL` with `S − R_12 R_23`, block size 64) |
| `inv_ssq.rs` | `inverse_squaring_helper<T>(t0: &[T], ld, n, theta: &[T::Real]) -> (Vec<T>, s, m)`; `onennormest_powers` replaced by the **exact** 1-norm of the powers `T^k` formed by `GEMM` on the buffer (`D14`); `sqrtm_triu` repeated; the `briggs` / superdiagonal replacement |
| `logm.rs` | `logm_triu<T>(t0: &[T], ld, n) -> Vec<T>` (`_logm_triu`: the `theta` table (16 entries), the Padé partial fraction `U = Σ α_k (I + β_k R)⁻¹ (α_k R)` — the triangular solves through `TRSM` on the buffer — `× 2^s`, the diagonal `log` and `_logm_superdiag_entry` replacement); `logm_superdiag_entry(l1, l2, t12)`, `unwindk(z)` |
| `fracpow.rs` | `remainder_matrix_power_triu<T>(t, ld, n, p: T::Real) -> Vec<T>` (`_remainder_matrix_power_triu`: diagonal shortcut, the fractional `theta` table, `inverse_squaring_helper`, `fractional_power_pade` by the continued fraction — `2m` triangular solves); `fractional_power_superdiag_entry`, `fractional_power_pade_constant` |
| `funm.rs` | `parlett_recurrence<T, F: Fn(&Complex<T::Real>) -> Complex<T::Real>>` on a complex triangular buffer: `F = diag(f(diag T))`, the superdiagonal loops of `_funm_loops` (`den = t[j, j] − t[i, i]`, the division skipped when `den == 0`, D10); `maybe_real<TR>(im_max: TR, eps) -> bool` (the `_maybe_real` tolerance) |
| `gauss_legendre.rs` | `gauss_legendre_nodes(m: usize) -> (Vec<f64>, Vec<f64>)` (Newton on `P_m`, symmetric to `1e-15`); cast to `T::Real` |

The `?TRSYL` / `TRSM` / `GEMM` calls inside the LAPACK-backed kernels
(`sqrtm_recursion`, `sqrtm_triu`, `inv_ssq`, `logm`, `fracpow`) go through
the builders, so those kernels are generic over `B` with `B:
LapackDriverAPI<T>` and take `&B`; they live in `matfun/` but are exercised
only from the device crates (B5) — `rstsr-blas-traits` has no device. The
pure-scalar kernels (`triangular.rs`, `rsf2csf.rs`, the scalar helpers of
`logm.rs` / `fracpow.rs`, `funm.rs`'s `parlett_recurrence` and
`maybe_real`, `gauss_legendre.rs`) carry unit tests inside `matfun/`
(`#[cfg(test)]`, f64 / c64) against the values in the last table.

### B3 — types, trait rows, compositions (D3–D13)

`rstsr-linalg-traits`:

- `traits_def.rs`: `#region matfun` after the schur region —
  `#[non_exhaustive] #[derive(Debug, Clone, PartialEq)] pub enum
  MatrixFunctionResult<R, C> { Real(R), Complex(C) }` with the D3 rustdoc;
  `impl<T, B, D> MatrixFunctionResult<Tensor<T, B, D>, Tensor<Complex<T::Real>, B, D>>`:
  `into_complex(self)`, `into_real(self) -> Result<…>`; rows
  `[SqrtmAPI] [sqrtm] [sqrtm_f]`, `[LogmAPI] [logm] [logm_f]`,
  `[FractionalMatrixPowerAPI] [fractional_matrix_power] [fractional_matrix_power_f]`,
  `[FunmAPI] [funm] [funm_f]` in the three `duplicate_item` tables;
  prelude `rstsr_traits` / `rstsr_funcs` / `rstsr_structs` (the `rstsr`
  facade's `rt::linalg` re-exports those three modules wholesale — no
  facade edit needed; checked `rstsr/src/prelude.rs`).
- `ref_impl_blas.rs` `#region matfun`: `ref_impl_sqrtm_simple_f<T, B>(a:
  TensorReference<Ix2>) -> Result<MatFunSlice<T, B>>`, where the per-slice
  result is an enum-like `(real: Option<Tensor>, complex: Option<Tensor>)`
  or a small private enum — the four compositions share one Schur
  preparation helper `schur_prepare(a, entry) -> (T-buffer (call order),
  w, Option<Z-buffer>, shortcut: bool)` (GEES or the triangular
  shortcut) and one back-transform helper `back_transform(z, u, real:
  bool)` (`Z U Zᴴ` by two `GEMM`s; the real case `Z U Zᵀ`). Each wraps its
  driver calls in `device.with_blas_num_threads(nthreads, …)` (the `schur`
  rule).
- Per entry the branch rule of D5 is evaluated from `w` / the form
  **before** the kernel; the stack-level variant is `Complex` if any slice
  needs it (a first pass over the per-slice decisions: the Schur forms are
  computed once and kept — memory `2 n²` per slice — or recomputed? **Kept**:
  compute all Schur forms first (the batch loop), decide the variant, then
  run the kernels into the real or the complex output stack; for a large
  batch this doubles the peak memory of the Schur stage — acceptable, and
  simpler than two passes).

### B4 — the four entries + wiring (D6–D13)

`rstsr-linalg-traits/src/blas_impl/{sqrtm,logm,fractional_matrix_power,funm}.rs`
(the `schur.rs` shape: module doc with the one-sentence title and the named
paragraphs; `blas_impl_*_f<T>(a: TensorReference<IxD>, …) -> Result<…>`;
the `duplicate_item` block of the four input kinds with `type Out`):

- `sqrtm`: `blas_impl_sqrtm_f(a) -> Result<MatrixFunctionResult<Tensor<T,
  IxD>, Tensor<Complex<T::Real>, IxD>>>` for a real `T` and
  `Result<Tensor<T, IxD>>` for a complex `T` — two impl blocks per input
  kind: one for `T = f32 / f64` (`Out` = the enum), one for `T =
  Complex<f32> / Complex<f64>` (`Out` = the plain tensor), both calling
  the same generic body (which returns the enum for any `T`); the
  complex-input impl unwraps the enum into the tensor (`Real` cannot occur
  there — a complex input has no real branch — so that arm is
  `unreachable!`). The `duplicate_item` tables gain a dtype column
  (`[f32] [f64]` / `[Complex<f32>] [Complex<f64>]`), doubling the four
  input-kind rows to eight per entry.
- `logm`: same shape; the singular check (`InvalidValue`) before the
  kernel.
- `fractional_matrix_power`: `blas_impl_fractional_matrix_power_f(a, t:
  T::Real)`: integer-valued `t` → `blas_impl_matrix_power_f` (returns
  `Tensor<T>` — no enum); else the Schur–Padé path with the
  `svdvals`-based floor/ceil choice (`svdvals` exists on the BLAS devices)
  and the singular rule of D10 (funm fallback for `t > 0`).
- `funm`: `blas_impl_funm_f<T, F>(a, f: &F)` with `F: Fn(&Complex<T::Real>)
  -> Complex<T::Real> + Send + Sync` for the real-input impls and `F:
  Fn(&T) -> T + Send + Sync` for the complex-input impls (two generic
  entry functions; the real one wraps the kernel's scalar calls, then
  `maybe_real` decides the variant).
- Wiring: symlinks ×5 in `crates-device/*/src/linalg_auto_impl/` + `pub
  mod` lines ×5 in their `mod.rs` (the `schur` wiring: 4 new files ×5
  devices).

### B5 — tests + validators (D19–D22)

- `blas_tests_impl/linalg_func/func_f64/{sqrtm,logm,fractional_matrix_power,funm}.rs`
  and `func_c64/…` (symlink ×5; `mod` lines in both `mod.rs`); validator
  sections `# ### sqrtm` / `# ### logm` / `# ### fractional_matrix_power` /
  `# ### funm` in `func_validation_{f64,c64}.py`.
- The cell list of D20–D21; test names per file: `test_<fn>` (1024
  fingerprints + identities), `test_<fn>_relations` (small sizes),
  `test_<fn>_branches` (the real/complex cells of D5, batch promotion),
  `test_<fn>_shortcut` (triangular inputs), `test_<fn>_layout_and_stack`
  (batch parity, both orders, layouts), `test_<fn>_owned_inputs`,
  `test_<fn>_zero_size`, `test_<fn>_errors` (the D10 cells),
  `test_<fn>_result_conversions` (`into_complex` / `into_real`).
- **Portability gate** (D20): before fixing the six tolerances, run the
  fingerprints on the four libraries; a value that does not port moves to
  self-validation.
- `zero_size` harness cells for the four entries (OpenBLAS
  `tests/zero_size/lapack.rs`): `(0, 0)` and `(2, 0, 0)` shapes.

### B6 — docs (D23)

- Rustdoc of `MatrixFunctionResult` and the four module docs (checked by
  `cargo doc`, no new warnings).
- `rstsr/src/docs/cheatsheet_linalg.md`: a bullet group after the `schur`
  bullet — "`sqrtm` / `logm` / `fractional_matrix_power` / `funm` (SciPy)
  are **BLAS-only**; they return `MatrixFunctionResult` for a real input
  (`Real(..)` or `Complex(..)` by the spectrum; `into_complex()` /
  `into_real()`), a plain tensor for a complex input; the input is consumed
  as the Schur scratch".
- `rstsr/src/docs/array_api_standard_extension.md`: one bullet after the
  `schur` one.
- No cheat-sheet table row / parity row (faer-backed suite).

## Verification matrix

| gate | command / env |
|--|--|
| OpenBLAS `lapack` (system 0.3.32) | `RSTSR_DEV=1 cargo test -p rstsr-openblas --test tests_driver_impl -- --test-threads=1`; `--test tests_linalg_func`; `--test tests_zero_size` |
| OpenBLAS `lapacke` (conda 0.3.34) | the same with `--features lapacke`, `LD_LIBRARY_PATH=/tmp/rstsr-lapacke-conda` |
| MKL 2026.1 | `MKLROOT`, `MKL_THREADING_LAYER=GNU`, compiler lib on `LD_LIBRARY_PATH`; `-p rstsr-mkl` (+ `lapacke` gees/trsyl subset) |
| AOCL 5.3.0 | `AOCL_ROOT`, `lib_LP64`; `-p rstsr-aocl` |
| BLIS / KML | `cargo check --all-targets` |
| ilp64 | `cargo check --all-targets` |
| lint / docs | clippy `--all-targets --all-features -- -D warnings`, `cargo fmt --check`, `cargo doc`, cheat-sheet test |

## Reference values (SciPy 1.18.1, `torch` env; full precision)

### Fingerprints (tolerance `1e-8`; validator formula)

| case | value |
|--|--|
| f64 docstring `[[1, 3], [1, 4]]` `sqrtm` | `-0.659624506145561` (`Real`) |
| f64 docstring `[[1, 3], [1, 4]]` `logm` | `-1.217333263132545` (`Real`) |
| f64 `b-f64` @1024 (SPD) `sqrtm` | `-4.459635448230355` (`Real`) |
| f64 `b-f64` @1024 `logm` | `-3.1371817220735885` (`Real`) |
| c64 `a-c64` @1024 `sqrtm` | `56.186398698750224 - 310.4350579856976i` |
| c64 `a-c64` @1024 `logm` | `80.04527596449307 - 213.45771536075338i` |

### Small fixtures (asserted entry-wise)

| fixture | SciPy value |
|--|--|
| `sqrtm([[1, 3], [1, 4]])` | `[[0.75592895, 1.13389342], [0.37796447, 1.88982237]]` |
| `logm([[1, 3], [1, 4]])` | `[[-1.02571087, 2.05142174], [0.68380725, 1.02571087]]` |
| `fmp([[1, 3], [1, 4]], 0.5)` | = `sqrtm` (`fp = -0.6596245061455617`) |
| `funm([[1, 3], [1, 4]], x²)` | `[[4.000000000000002, 15.000000000000007], [5.000000000000003, 19.00000000000001]]` (`Real`) |
| `fmp(b-f64, 0.5)` @1024 | `fp = -4.459635448230226` (vs `sqrtm` `-4.459635448230355`; max diff `9.8e-15`) |
| `fmp(b-f64, 0.3)` @1024 | `fp = -1.4424924621183783` (self-check only) |
| `logm([[1, 1], [0, -1]])` (triangular shortcut) | `[[0, −1.5707963267948968i], [0, 3.1415926535897936i]]`, `Complex`, `fp ≈ -3.9588580318454647i` |
| `sqrtm([[0, 1], [-1, 0]])` | `Real`, `fp = 0.6833880479784764`; `logm` `Real`, `fp = 1.502386799672054`; `fmp(·, 0.5)` **`Complex`**, `fp = 0.6833880479784764 − 1.7e-16i` (the `rsf2csf` branch) |
| `sqrtm(diag(1, −2, 3))` | `Complex`, `diag(1, 1.41421356i, 1.73205081)` |
| `sqrtm([[-4]])` / `logm([[-1]])` / `sqrtm([[0]])` | `[[2i]]` / `[[iπ]]` / `[[0]]` (`Real`) |
| `sqrtm(diag(1, 0, 0))` | `diag(1, 0, 0)` (`Real`; the singular-PSD rule) |
| `sqrtm([[0, 1], [0, 0]])` | `[[0, inf], [0, 0]]` |
| `fmp(diag(1, 0, 2), 0.5)` / `(·, 2.0)` / `(·, −0.5)` | `diag(1, 0, 1.41421356)` (fallback) / `diag(1, 0, 4)` (`matrix_power`) / error |
| `funm([[1, 1], [0, 1]], exp)` | `[[e, 0], [0, e]]` (the documented wrong value) |
| `funm(exp)` on a real positive-spectrum 5x5 (`Q diag(1..5) Qᵀ`, `Q` from `default_rng(5)`) | `Real`, `fp = 177.5171428317183` (self-check; a build-independent closed form exists only for `x²`) |

### Kernel unit tests (`matfun/`, no device)

| kernel | check |
|--|--|
| 2x2 closed forms | `R @ R = [a b; c a]` residual `≤ 1e-15` for `(a, b, c) = (0.3, 2, −8)` and `(−0.3, 2, −8)` |
| `rsf2csf` | the SciPy docstring 3x3 (`A = [[0, 2, 2], [0, 1, 2], [1, 0, 1]]`, `schur` then `rsf2csf`): `T2`, `Z2` to `1e-15` (values in `GRILL-INIT-PROMPT.md` probes / recomputed by the validator-style Python in the test's doc comment) |
| `sqrtm_triu` | a 5x5 upper triangular `M` (`rng(7)` + `3I`): `R @ R ≈ M` (`2.2e-16`), `fp(R) = 6.580334624359151` |
| `gauss_legendre_nodes(16)` | `fp(nodes) = -0.31123956324530655`, `fp(weights) = 0.010356975866652874` (`scipy.special.p_roots`) |
| scalar helpers | `briggs(2 + 0.5i, s = 1) = 0.425053124063947 + 0.17543205637629383i`, `(s = 3) = 0.09413434652744015 + 0.033515422950366164i`; `logm_superdiag(2 + 0.5i, 0.3 − 0.2i, 0.7 + 0.1i) = 0.7288319782714296 + 0.14544793673837972i`; `fp_superdiag(…, p = 0.25) = 0.17778698003789856 + 0.028991016267611473i`; `unwindk(1 + 4i) = 1`, `unwindk(2 + 0.5i) = 0` |
| `parlett_recurrence` | `funm` of the 4x4 complex triangular `T` (`rng(8)`, `rng(9)`, `+ 3I`) with `exp`: `fp = 17.382277430213616 + 56.946439208630935i`, `‖F − expm(T)‖ ≤ 1.5e-14` |

## Carried to the later grills (not this plan)

- `expm` family: `expm(logm(A)) ≈ A` test, `funm(A, exp) ≈ expm(A)`, the
  optional `errest` form (D12).
- `signm` (Newton fallback), a public `rsf2csf`, the sorted `schur`.
- The four skill-gap rows (D26) when the owner edits `lapacke-translation`.

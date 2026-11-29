# PLAN — `expm` on the BLAS devices

To execute on rstsr `261128/blas-matrix-functions` @ `c65e199`, following
`DECISIONS.md` D1–D17. Five batches = five commits (E2–E6; no E1: the
`?GESV` driver exists). Nothing pushed; no PR until the owner's word.
Machine facts (test env, MKL / AOCL variables, `RSTSR_DEV=1`,
`--test-threads=1`, validators via `~/miniconda3/envs/torch/bin/python`) are
in the schur `PLAN.md`. Reference source: the `_d` variant of
`scipy/linalg/src/_matfuncs_expm.c` (`pick_pade_structure_d` 417–630,
`pade_UV_calc_d`, the squaring loop 2444–2494, `bandwidth_d` in
`src/_common_array_utils.h:105`); the `_z` variant is read once for the
complex `dᵢ₊₁ = dᵢ` test.

## Batches

### E2 — the kernel (D3–D5, D11, D14)

`rstsr-blas-traits/src/matfun/expm.rs` (new; `mod expm;` in `matfun/mod.rs`):

- `pub(crate) fn bandwidth<T>(a: &[T], n) -> (usize, usize)` — exact
  `!= T::zero()` scan, the `bandwidth_d` loops (lower band first, then
  upper), O(n²) worst case, early exit.
- `fn norm1<T>(a: &[T], n) -> T::Real` (column sums of `abs`), `fn
  abs_matvec<T>(abs_a, x: &mut Vec<T::Real>)` — naive; `|A|` stored once as
  `Vec<T::Real>` (the entries' `abs`, which is real for both dtypes).
- `fn pick_pade_structure<T, B>(a: &mut Vec<T>, n, device) -> Result<(usize /*m*/, usize /*s*/, Powers<T>)>`
  — exactly the C order: `normA`, `A2, A4, A6` (`matmul_tight`), `d4, d6`,
  `eta0 = eta1 = max(d4, d6)`; the ℓ spins `3, 2, 2, 2, 4` (two matvecs
  each) with `lm = max(0, ceil(log2(temp / normA / coeff[j]) / (6|10|14|18|26)))`
  — `temp / normA` is the **current** (scaled by `2^{-s}` at the last spin)
  ratio; `m ∈ {3, 5}` by `eta0|eta1 < θ`, `m ∈ {7, 9}` by `eta2 = max(d6,
  d8)` with **exact** `d8 = ‖A⁸‖₁^{1/8}` (`A4 @ A4`, D4); else `m = 13`:
  `d10 = ‖A¹⁰‖₁^{1/10}` (`A6 @ A4`), `eta3 = max(d8, d10)`, `eta4 =
  min(eta2, eta3)`, `s = max(0, ceil(log2(eta4 / θ₄)))`, scale `|A|`, the
  spin vector (`2^{-19 s}`) and `normA` by `2^{-s}`, spin 4 more, `s +=
  max(0, lm₁₃)`; scale `A, A2, A4, A6` by `2^{-s}, 4^{-s}, 16^{-s},
  64^{-s}`. Constants lifted by `T::Real::from_f64(c).unwrap()`. `Powers`
  = the four buffers (A8 / A10 are scratch, not returned).
- `fn pade_uv<T, B>(powers, m, n, device) -> Result<(Vec<T>, Vec<T>)>` —
  the five `b` tables verbatim; the C's in-place buffer juggling is replaced
  by explicit buffers (`U`, `V`, two scratch), same arithmetic order
  (the Horner grouping of the C comments: e.g. `m = 13`: `U = A @ (A6 @ (b13
  A6 + b11 A4 + b9 A2) + b7 A6 + b5 A4 + b3 A2 + b1 I)`, `V = A6 @ (b12 A6 +
  b10 A4 + b8 A2) + b6 A6 + b4 A4 + b2 A2 + b0 I`). The order of the
  additions is kept (gemm order differences are already accepted, D4).
- `fn solve<T, B>(d: &[T], u: &[T], n, device) -> Result<Vec<T>>` — `D =
  V − U`, `X = GESV(D, 2U)` through the `trsyl_block` pattern
  (`asarray_f((data, [n, n].f(), device))`, `GESV::default().a(..).b(..)
  .build()?.run()`, `x.into_owned().raw()`), then `X + I`. No `"T"`
  (the C's transpose is its row-major artifact).
- `fn square<T, B>(r: &mut Vec<T>, n, s, tri: Option<TriRefresh<T>>, device)`
  — `s` × `matmul_tight(r, r)`; `TriRefresh { diag: Vec<T>, off: Vec<T>,
  lower: bool }` applies D5 after the k-th squaring with `scale =
  2^{-(s−k)}`.
- `pub fn expm_kernel<T, B>(a: &[T], n, device) -> Result<Vec<T>>`:
  `n == 1` → `[a[0].exp()]`; bandwidth; diagonal arm (`exp` of the
  diagonal, zeros elsewhere, no driver call); `pick_pade_structure` →
  `pade_uv` → `solve` → `square`.
- Kernel unit tests (D14) in the same file's `#[cfg(test)] mod tests`
  (the `matfun` kernels' existing unit-test placement): the five degree
  arms (construct by scaling one random 8×8: `· 1e-3` → `m = 3`, …, by
  checking `(m, s)` against a numpy table generated once by the validator
  script and pasted as constants), `pade_uv` vs the closed form at `m = 3`,
  the refresh values incl. `dᵢ₊₁ = dᵢ`.

Gate: `cargo test -p rstsr-blas-traits matfun::expm`; clippy / fmt (exact
CI command).

### E3 — plumbing (D6–D9, D11)

`rstsr-linalg-traits/src/ref_impl_blas.rs` (after the `funm` region):

- `pub fn ref_impl_matfun_expm_f<T, D>(a: TensorReference<'_, T, DeviceBLAS, D>) -> Result<Tensor<T, DeviceBLAS, IxD>>` — the n-dim walk of
  `ref_impl_matfun_logm_f` (square check per the stack rule; empty batch /
  `N == 0` → the dtype-elected empty arm, D8); per slice: `n == 1` →
  scalar `exp` on the view (no copy); else gather the slice to a tight
  column-major buffer (`to_contig_f(ColMajor)` / the logm gather), call
  `expm_kernel`, rebuild by the layout election the logm rebuild uses
  (`f_prefer()` → `tensor_from_col_major_f`, else `asarray_f((data,
  [n, n].c(), ..))`).
- `ref_impl_matfun_expm_slice_f` / `_stack_f` in the shape of the logm
  pair (owned in-order `Mut` consumed as the gather buffer, D7; `ToBeCloned`
  otherwise).
- Export in `rstsr_linalg_traits::ref_impl_blas` (the `pub use` list).
- Gate: `cargo check -p rstsr-linalg-traits`; the four OpenBLAS linalg sets
  still green (no behaviour change).

### E4 — the entry + wiring (D12)

- `rstsr-linalg-traits/src/blas_impl/expm.rs` (new, symlink ×5 into
  `crates-device/*/src/linalg_auto_impl/expm.rs`; `mod` lines in the five
  `mod.rs`): `pub fn blas_impl_expm_f<T, D>(a: TensorReference<'_, T,
  DeviceBLAS, D>) -> Result<Tensor<T, DeviceBLAS, D>>` with `T: BlasFloat +
  num::FromPrimitive + From<T::Real>`, `T::Real: num::Float`,
  `DeviceBLAS: LapackDriverAPI<T>` (no `Complex<T::Real>` line — the dtype
  never changes), `D: DimAPI`; `pub trait ExpmAPI<DeviceBLAS> { type Out;
  fn expm_f(self) -> Result<Self::Out>; }` for the four input kinds with the
  `duplicate_item` overload table of `logm` (`expm(a)` free function; the
  owned row never mutates `a` for the view kinds). Rustdoc: one-sentence
  title "Compute the matrix exponential of a square matrix."; notes: SciPy's
  scaling-and-squaring Padé, triangular refresh, exact-norms remark (D4),
  ownership mapping (D7).
- Export sites: wherever `logm` / `LogmAPI` appear (`grep -rn logm
  rstsr-linalg-traits/src rstsr/src` — the `rstsr` facade prelude, `rt::`
  surface, the linalg `mod.rs` lists); load `prelude-conventions` first.
- Gate: five devices `cargo check --all-targets`; clippy (exact CI
  command); `cargo doc` no new warnings.

### E5 — tests + validators (D13, D15)

- `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/expm.rs`,
  `func_c64/expm.rs` (symlink ×5; `mod` lines); `tests_zero_size`
  harness cells `(0, 0)`, `(2, 0, 0)` (OpenBLAS).
- Validator sections `# ### expm` in `func_validation_{f64,c64}.py`:
  fixtures `get_vec('a')` / `('b')` at sizes 1, 2, 3, 5, 10 (entry-wise
  assert-close, `1e-8`-style as the siblings) and 1024 (`a-f64` @1024,
  `a-c64` @1024: fingerprints + the max relative entry error against SciPy,
  asserted at `rtol = 1e-10`; the fp values pasted below when generated);
  the structural cells (D13) with their closed forms: `[[0, 1], [0, 0]]` →
  `[[1, 1], [0, 1]]`; `J_k(λ)` blocks → the finite Taylor series; the
  `2²⁰` nilpotent 26-block (n = 32 and n = 400: the latter crosses SciPy's
  estimator boundary, both must be `1e-13`-close to the series — the D4
  evidence cell); upper/lower triangular with repeated diagonal (checked
  against SciPy's value, which exercises the same refresh).
- Portability gate (D15): the two 1024 cells on MKL and AOCL at the same
  relative tolerance; record the `(m, s)` per library in the cell comment
  (via a one-off debug print, removed before commit).
- Gate: the verification matrix below.

### E6 — docs (D16)

- `rstsr/src/docs/cheatsheet_linalg.md` (bullet after the `funm` group),
  `array_api_standard_extension.md` (one bullet after the Schur-family
  one), `logm` module doc wording (D16). Cheat-sheet integration test green.

## Verification matrix

| gate | command / env |
|--|--|
| kernel units | `cargo test -p rstsr-blas-traits matfun::expm` |
| OpenBLAS `lapack` (system 0.3.32) | `RSTSR_DEV=1 cargo test -p rstsr-openblas --test tests_linalg_func -- --test-threads=1`; `--test tests_zero_size` |
| OpenBLAS `lapacke` (conda 0.3.34) | the same with `--features lapacke`, `LD_LIBRARY_PATH=/tmp/rstsr-lapacke-conda` |
| MKL 2026.1 | `MKLROOT`, `MKL_THREADING_LAYER=GNU`; `-p rstsr-mkl` |
| AOCL 5.3.0 | `AOCL_ROOT`, `lib_LP64`; `-p rstsr-aocl` |
| BLIS / KML | `cargo check --all-targets` |
| ilp64 | `cargo check --all-targets` |
| lint / docs | clippy `--all-targets --all-features -- -D warnings`, `cargo fmt --check`, `cargo doc`, cheat-sheet test |

## Reference values (SciPy 1.18.1, `torch` env)

Known before generation (probed 2026-11-29, `rng(0)` Gaussian 1024):
`(m, s) = (13, 8)` for real and complex; the exact-norm emulation matches
the wheel to `1.56e-14` / `7.59e-15` relative. The fixture fingerprints
(`a-f64` @1024, `a-c64` @1024; `fp = np.dot(np.cos(np.arange(size)),
np.asarray(v, order='C').ravel())` on the row-major result) and the
entry-wise tables for sizes 1, 2, 3, 5, 10 are generated by the validator at
E5 and pasted here and into the test files, like the Schur-family tables.

## Carried to the later grills (not this plan)

- `signm` (Newton fallback), a public `rsf2csf`, the sorted `schur`.
- `expm_multiply` / `expm_frechet` / `expm_cond` if ever wanted (D2).
- The four skill-gap rows (Schur-family D26) when the owner edits
  `lapacke-translation`.

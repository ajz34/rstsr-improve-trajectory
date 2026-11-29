# Grill init — `expm` on the BLAS devices (family A)

rstsr `261128/blas-matrix-functions` @ `c65e199`, clean tree; **no rstsr file edited**. Facts verified 2026-11-29 (Asia/Shanghai) against the SciPy 1.18.1 source (`scipy/linalg/_matfuncs.py:210–323`, `scipy/linalg/src/_matfuncs_expm.c`, `scipy/linalg/src/_common_array_utils.h:105–127`), the installed `torch`-env wheel (`scipy 1.18.1`), and probes (`/tmp/expm_probe.py`, `/tmp/expm_probe2.py`). Campaign task 3 of 3–4 after `schur` and the Schur family; the `schur-family` plan carries three items here (PLAN.md §"Carried", DECISIONS.md D12).

## 1. What SciPy's `expm` is (source read)

- **Algorithm**: Al-Mohy & Higham 2009/2011 scaling-and-squaring with Padé degrees `m ∈ {3, 5, 7, 9, 13}` (`_matfuncs_expm.c`, the C rewrite since SciPy 1.15, PR #21553). **No Schur form, no eigenvalues.** Per batch slice:
  1. bandwidth scan (`bandwidth_d`, exact `!= 0.0`): diagonal → `exp(diag)` scalar, done; triangular (either) → remember diag + sub/superdiagonal, `is_lower`.
  2. `pick_pade_structure_d`: `normA = ‖A‖₁` (ones-vector `|A|·1`), `A², A⁴, A⁶` by gemm; `d4 = ‖A⁴‖₁^{1/4}`, `d6 = ‖A⁶‖₁^{1/6}`; the ℓ estimates are `|A|`-matvec chains from the ones vector (6, 10, 14, 18, 26 + 1 spins → `|A|⁷, |A|¹¹, |A|¹⁵, |A|¹⁹, |A|²⁷`·1), `ℓ = max(0, ⌈log₂(temp / normA / coeffⱼ) / (2m+1−1)⌉)`; `θ = {1.495585217958292e-2, 2.539398330063230e-1, 9.504178996162932e-1, 2.097847961257068, 4.25}`, `coeff = {1.1191048088221578e-11, 1.1167770708198077e-6, 4.9826124310493469e-1, 6.56628625e5, 1.2573361865339437e19}`; `m = 3|5` if `η₀|η₁ < θ` and `ℓ = 0`; `m = 7|9` if `η₂ = max(d6, d8) < θ₂|θ₃` and `ℓ = 0`; else `m = 13`, `η₃ = max(d8, d10)`, `η₄ = min(η₂, η₃)`, `s = max(0, ⌈log₂(η₄/θ₄)⌉)`, then the `|A|²⁷` chain on the scaled `A/2ˢ` adds `ℓ₁₃` to `s`.
  3. `pade_UV_calc_d`: Higham's coefficients `b` (m=13: `64764752532480000 … 182, 1`), `U` = odd part, `V` = even part, `D = V − U`; **`R = I + 2·D⁻¹U`** (`getrf` + `getrs`; the C uses `"T"` only because its buffers are row-major).
  4. squaring `s` times (`gemm`); in the triangular case, after each squaring the diagonal/sub(super)diagonal are overwritten with the exact values (Fragment 2.1 of Al-Mohy & Higham 2009): diag `exp(dᵢ·2ᵏ)`, off-diag `(exp(dᵢ₊₁·2ᵏ) − exp(dᵢ·2ᵏ)) / (dᵢ₊₁ − dᵢ) · aᵢ,ᵢ₊₁ · 2ᵏ`, and `exp(dᵢ·2ᵏ)` when `dᵢ₊₁ = dᵢ`.
- **Python wrapper** (`_matfuncs.py:281–323`): size-1 / ndim<2 → `[[exp(a)]]`; `(..., 1, 1)` → elementwise `exp`; empty → dtype of `expm(eye(2, dtype))`; int → `float64`, `float16` → `float32`; float32/complex64 stay single precision (the whole C path runs in `float`); batch `(..., n, n)`; `info ≠ 0` (singular `V−U`, bad args, malloc) → `RuntimeError` / `MemoryError` ("Neither should happen").
- **No norm-growth / overflow check** in the squaring loop (the old Python `_expm_squaring` guards are gone).

## 2. The `n ≥ 400` branch (measured)

- Source (`_matfuncs_expm.c:514–523, 571–580`): for `n ≥ 400`, `d8 = dnorm1est(&Am[0], 8)^{1/8}` and `d10 = dnorm1est(&Am[0], 10)^{1/10}` instead of the exact `‖A⁸‖₁`, `‖A¹⁰‖₁`. `dnorm1est(double* A, CBLAS_INT n)` (lines 106–134) uses its second argument as **the `?LACN2` vector length and the `gemv` dims/lda**, so the call estimates the 1-norm of the leading **8×8 / 10×10 block**, not of `A⁸` / `A¹⁰` (the docstring cites the Higham–Tisseur *block* estimator; that is not what the code does). Consequence: for `n ≥ 400`, `η₃` is degenerate, `η₄ ≈ small`, and the θ-scaling term is ≈ 0 — the scaling `s` comes from the `|A|²⁷` ℓ-chain alone (an *upper* bound on `‖A²⁷‖₁`, hence conservative).
- Accuracy survives: `n = 400`, a `2²⁰`-scaled 26-step nilpotent Jordan block → SciPy 1.18.1 error vs the exact Taylor series **1.447e-15** (same as at `n = 399`, where the exact norms apply). Shipped since 1.15.0 (`424708ed01`).
- On our 1024 Gaussian fixtures (real and complex, `rng(0)`): both readings pick **`(m = 13, s = 8)`**; the exact-norm emulation of the C path matches the wheel to **1.56e-14 (real) / 7.59e-15 (complex) relative**, not bit-exact (gemm/solve summation order) — so the 1024 fingerprints assert at relative tolerance, as the other 1024 entries do.

## 3. What rstsr has that the port needs

- `rstsr-blas-traits/src/matfun/mod.rs`: `at`/`at_mut` (col-major accessors), `matmul_tight<T, B>` (device-backed tight product), `trsyl_block<T, B>` (the pattern for calling a LAPACK builder from a kernel: `asarray_f` + builder + `into_owned().raw()`), `into_scalar_keep_real`.
- `GESV::default().a(a).b(b).build()?.run()` (`ref_impl_blas.rs:1527`, returns `(lu, piv, x)`), `GETRF`/`GETRS` builders exist too.
- Entry pattern: `blas_impl/logm.rs` → `LogmAPI<DeviceBLAS>` with `type Out = MatrixFunctionResult<…>`, `fn logm_f`, overload table (`&TensorAny`, `TensorView`, `TensorMut`, owned), free `blas_impl_logm_f` → `ref_impl_matfun_logm_f` in `ref_impl_blas.rs` (slice + stack fns, dtype-elected zero-size arms). `T: BlasFloat + num::FromPrimitive + From<T::Real>`, `DeviceBLAS: LapackDriverAPI<T>` (+ the `Complex<T::Real>` line only where complex buffers are re-spelled — `expm` never changes dtype, so it does not need it).
- `T::exp()` is available on `BlasFloat` dtypes (`ComplexFloat::exp` for both real and complex).

## 4. Carried items (schur-family PLAN.md §"Carried", D12)

- `expm(logm(A)) ≈ A` identity test; `funm(A, exp) ≈ expm(A)` cross-check (replaces the "1024 `exp` fingerprint waits for `expm`" item); whether `logm` gets an `errest` form (SciPy: `‖expm(F) − A‖₁ / ‖A‖₁`, `RuntimeWarning` when `≥ 1000 ε`).

## 5. Not in this grill

`expm_frechet`, `expm_cond`, `expm_multiply` (truncated-Taylor action algorithm — different family), `cosm` / `sinm` (SciPy = `funm`), `signm`, faer.

# DECISIONS — `expm` on the BLAS devices

Settled 2026-11-29 (owner: "all recommended" on `GRILL-R1-QUESTIONS.md`). Facts: `GRILL-INIT-PROMPT.md`. Campaign task 3 on rstsr `261128/blas-matrix-functions` (after `schur`, the Schur family). Rules inherited from the campaign without a new number: BLAS devices only (no faer); SciPy 1.18.1 semantics; names are SciPy's; no push / PR without the owner's word; auto-commit per batch on this branch (campaign authorization); no decision ids in rstsr code.

## Scope

- **D1** One entry, `expm`, on the five BLAS devices (OpenBLAS, MKL, AOCL,
  BLIS, KML), for `f32 / f64 / Complex<f32> / Complex<f64>`, batched
  `(..., n, n)` like the Schur-family entries.
- **D2** Out of scope: `expm_frechet`, `expm_cond`, `expm_multiply` (the
  truncated-Taylor *action* algorithm — a different family), `cosm` / `sinm`
  (SciPy = `funm`), `signm`.

## Algorithm

- **D3** A port of SciPy's C kernel (`scipy/linalg/src/_matfuncs_expm.c`, the
  Al-Mohy & Higham 2009/2011 scaling-and-squaring Padé): degrees
  `m ∈ {3, 5, 7, 9, 13}`; `normA = ‖A‖₁`; `A², A⁴, A⁶` by gemm; the ℓ
  estimates by `|A|`-matvec chains from the ones vector (27 matvecs in
  total); the `θ`, `coeff`, `b` constants exactly SciPy's (`T::Real`
  arithmetic — single precision computes in single, as SciPy's `s` / `c`
  paths); `U` odd, `V` even, `R = I + 2 (V − U)⁻¹ U` through `GESV`; `s`
  squarings. **No Schur form, no eigenvalues.** `funm(A, exp)` stays on the
  Schur–Parlett path.
- **D4** **Exact `‖A⁸‖₁`, `‖A¹⁰‖₁` for every `n`** (SciPy's `n < 400`
  branch = the published reference). SciPy's `n ≥ 400` estimator
  (`dnorm1est(&A, 8 | 10)`) is degenerate (it estimates the leading 8×8 /
  10×10 block; accuracy survives through the ℓ-chain) and buys no parity:
  on the 1024 Gaussian fixtures both readings pick `(m, s) = (13, 8)` and the
  match with the wheel is 1.6e-14 relative (gemm order). Consequence: **the
  1024 fingerprints are asserted at relative tolerance**, never bit-exact;
  documented as "exact 1-norms, so the degree choice can differ from SciPy
  for `n ≥ 400` on matrices where SciPy's estimator is degenerate" (not a
  value divergence).
- **D5** **Triangular and diagonal inputs ported** (exact-triangularity scan
  `!= 0`, O(n²)): diagonal → scalar `exp` of the diagonal, no driver call;
  triangular (either direction) → the dense Padé + squaring runs, and after
  the k-th squaring (k = 1..s) the diagonal and the sub/superdiagonal are
  overwritten with the exact values from the **unscaled** input diagonal
  `d` and off-diagonal `aᵢ,ᵢ₊₁`: diag `exp(dᵢ · 2^{−(s−k)})`, off-diag
  `(exp(dᵢ₊₁ · 2^{−(s−k)}) − exp(dᵢ · 2^{−(s−k)})) / (dᵢ₊₁ − dᵢ) · aᵢ,ᵢ₊₁ ·
  2^{−(s−k)}`, and `exp(dᵢ · 2^{−(s−k)})` when `dᵢ₊₁ − dᵢ` is exactly zero.
  The complex zero test is checked against the `_z` variant at
  implementation time.

## Semantics

- **D6** Signature `expm(a)` for the four input kinds of the Schur-family
  D6 (`&TensorAny`, `TensorView`, `Tensor`, `TensorMut`), per matrix slice
  of an n-dim stack (matrix axes last under `RowMajor`, first under
  `ColMajor`; batch shape kept). Result: `Tensor<T, DeviceBLAS, D>` —
  **plain, no `MatrixFunctionResult`**: the dtype never changes (real in →
  real out, complex in → complex out). `(..., 1, 1)` slices → scalar `exp`
  of the entry (`T::exp()`), batched like SciPy. Integer → `f64` and
  `f16 → f32` promotion **not** added (the Schur-family entries accept
  `BlasFloat` dtypes only); scalar (non-tensor) input not accepted.
- **D7** Ownership per the Schur-family D7: an owned / mutable input in the
  device order is consumed as scratch and destroyed; an immutable or
  off-order input is only read. The result is always fresh.
- **D8** Zero size per the Schur-family D9: `N == 0` or an empty batch →
  empty result of the **input dtype**, no driver call (the dtype-elected
  arm).
- **D9** Errors — **silent channel, standard mapping**: `GESV` `info > 0`
  (exactly singular `V − U`; SciPy: "Neither should happen") and `info < 0`
  → the builder's standard LAPACK error (whatever `ref_impl_solve_general_f`
  raises today); no bespoke message, no all-NaN value, no warning. No norm
  growth / overflow check in the squaring loop (SciPy has none).
- **D10** **D12 of the Schur family stays silent**: no `logm` `errest`
  entry now; the carried identity tests are added with `expm` (D12 below).
  An `errest` form, if wanted later, is a separate entry and does not touch
  `logm`.

## Layering and the kernel

- **D11** Kernel `rstsr-blas-traits/src/matfun/expm.rs`, device-generic
  (`B: LapackDriverAPI<T>`, the `trsyl_block` pattern for `GESV`,
  `matmul_tight` for the gemms, naive `|A|` matvecs — 27 · n² is trivial,
  `at` / `at_mut` accessors); returns a tight column-major buffer; the
  plumbing does the layout-elected rebuild the `sqrtm` / `logm` plumbing
  uses. Bounds `T: BlasFloat + From<T::Real>` (the Group-A constant lifts
  by `let x: T = real.into();`), `T::Real: num::Float`; the ℓ clamp is
  `T::Real::max(ℓ, 0)` (NaN-safe: the zero matrix gives `0 / 0`).
- **D12** Entry `ExpmAPI<DeviceBLAS>` in
  `rstsr-linalg-traits/src/blas_impl/expm.rs` (symlink ×5), `type Out =
  Tensor<T, DeviceBLAS, D>`, `fn expm_f(self) -> Result<Self::Out>`; free
  `blas_impl_expm_f` → `ref_impl_matfun_expm_f` (+ slice / stack fns) in
  `ref_impl_blas.rs`; exported at every site `logm` is exported (facade
  prelude / `rt::`, `prelude-conventions` loaded at implementation time).

## Tests

- **D13** Shared bodies `blas_tests_impl/linalg_func/func_{f64,c64}/expm.rs`
  (symlink ×5; `mod` lines), validator sections `# ### expm` in
  `func_validation_{f64,c64}.py` (SciPy 1.18.1). Files per test:
  `test_expm` (sizes 1, 2, 3, 5, 10 entry-wise; **1024 real and complex
  fingerprints at relative tolerance**, D4), `test_expm_structural`
  (diagonal; upper-triangular with a repeated diagonal; lower-triangular;
  `[[0, 1], [0, 0]]`; a Jordan block — exact finite series; the `2²⁰`
  nilpotent block — ℓ-driven `s = 18`; a large-norm normal matrix —
  θ-driven scaling), `test_expm_identities` (`expm(logm(A)) ≈ A`;
  `funm(A, exp) ≈ expm(A)` on the PLAN:271/282 fixtures — this closes the
  funm "1024 `exp` fingerprint waits for `expm`" item), `test_expm_layout_and_stack`
  (batch `Ix3` parity, both orders, layouts), `test_expm_owned_inputs`,
  `test_expm_zero_size` (`(0, 0)`, `(2, 0, 0)`; OpenBLAS `tests_zero_size`
  harness cells), `test_expm_errors`.
- **D14** Kernel unit tests in `matfun/` (no device): `pick_pade_structure`
  decisions on crafted matrices (the `m = 3 / 5 / 7 / 9 / 13` arms, the ℓ
  arm), `pade_uv` against the closed forms, the triangular refresh values
  (incl. the repeated-diagonal branch).
- **D15** Portability gate: the 1024 cells run on OpenBLAS / MKL / AOCL at
  relative tolerance; the `(m, s)` choice is recorded per library (expected
  identical — the thresholds have wide margins against the gemm rounding of
  `A⁴` / `A⁶`).

## Docs, delivery

- **D16** `cheatsheet_linalg.md`: one bullet after the `funm` group ("`expm`
  (SciPy) is **BLAS-only**, plain tensor out, SciPy's scaling-and-squaring
  Padé; triangular inputs get the exact diagonal refresh"); one bullet in
  `array_api_standard_extension.md`; `logm`'s module doc updated from
  "`expm(L)` vs `A` once `expm` exists" to the entry name. No cheat-sheet
  table row (faer-backed suite).
- **D17** Delivery: batches E2–E6 (`PLAN.md`), one commit each, on
  `261128/blas-matrix-functions`; not pushed; no PR until the owner's word.

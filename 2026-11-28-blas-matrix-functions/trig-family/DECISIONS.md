# DECISIONS — the trigonometric / hyperbolic matrix functions

Settled 2026-11-29 (owner: "tier 1 is okay, all wanted"; "implement directly,
no grill"). The sixth campaign task after `expm`; the `funm`-based `signm`
and the Fréchet family stay out of scope. Rules inherited: BLAS devices
only, SciPy 1.18.1 semantics, SciPy names, no push / PR without the owner's
word, auto-commit per batch on `261128/blas-matrix-functions`.

- **T1** Six entries on the five BLAS devices: `cosm`, `sinm`, `tanm`,
  `coshm`, `sinhm`, `tanhm`; `f32 / f64 / Complex<f32> / Complex<f64>`,
  batched `(..., n, n)` exactly like `expm`; `1 x 1` slices and
  zero-size arms delegated to the `expm` kernel's own arms.
- **T2** SciPy's route exactly, **through `expm`, never `funm`/Schur**:
  `coshm`/`sinhm` = `0.5 (expm(A) ± expm(-A))`; real input `cosm` =
  `Re expm(iA)`, `sinm` = `Im expm(iA)`; complex input
  `cosm` = `0.5 (expm(iA) + expm(-iA))`, `sinm` = `-0.5i (expm(iA) - expm(-iA))`;
  `tanm` = `solve(cosm, sinm)`, `tanhm` = `solve(coshm, sinhm)` (SciPy's
  `solve` = GESV; a singular `cosm`/`coshm` raises through the standard
  LAPACK error mapping, like SciPy's `LinAlgError: Singular matrix`).
- **T3** Buffer-level composition: the per-slice bodies live in
  `ref_impl_blas.rs` next to the `expm` plumbing and call the
  `expm_kernel` directly on tight column-major buffers (two kernel calls
  per slice at most; `tanm`/`tanhm` share one `expm(iA)` pair between
  cos and sin; `tanm` real needs a single call — both parts from `Re`/`Im`).
  No `matfun/` change, no new LAPACK driver, no rstsr-ffi change.
  `i·A` is built by a component swap (no tensor-level `astype`), and the
  `Complex → T` collapse goes through `into_scalar_keep_real` (reads `re`
  for real dtypes, identity for complex); the `sinm` real branch reads
  `im` through the reflexive `T: From<T::Real>`.
- **T4** Result dtype is always the input dtype (`type Out = Tensor<T, ..>`,
  plain, no `MatrixFunctionResult`): real in → real out for all six
  (SciPy's `.real`/`.imag` extraction), complex in → complex out.
- **T5** Result dtype follows SciPy 1.18.1 exactly, no divergence (corrected
  in review): `_maybe_real(A, B)` collapses only when `A` is *real*, and
  for a real input all six are already real (`.real` / `.imag`, or `expm`
  of a real matrix); a *complex* input is never collapsed. Real in → real
  out, complex in → complex out is SciPy's own behaviour.
- **T6** Bounds: `coshm`/`sinhm`/`tanhm` mirror `expm`
  (`T: BlasFloat + num::FromPrimitive`, `T::Real: num::Float`,
  `DeviceBLAS: LapackDriverAPI<T>`); `cosm`/`sinm`/`tanm` additionally
  carry `Complex<T::Real>: BlasFloat + From<T>` and
  `DeviceBLAS: LapackDriverAPI<Complex<T::Real>>` (the complex kernel
  runs for a real input too).
- **T7** Inputs are read-only: no kernel writes into the input (both
  `expm` evaluations read the original buffer, GESV copies); an in-order
  owned input is borrowed as the stack-conversion scratch exactly as in
  `expm` (the `Tensor` overload moves it), an out-of-order input is
  copied. The accuracy channel is silent (no `errest`), and there are no
  diagonal/triangular shortcuts beyond what `expm_kernel` itself applies.
- **T8** Tests: identity oracles that port across libraries (Euler
  `expm(iA) = cosm + i·sinm` on the complex side, `cosm² + sinm² = I`,
  `coshm² − sinhm² = I`, `tanm = sinm · inv(cosm)`, `tanhm = sinhm ·
  inv(coshm)`), the SciPy docstring 2x2 entry-wise (plus the 1x1 table on
  c64 and the f64 `coshm` diagonal), structural closed forms (nilpotent,
  2x2 rotation, general 5x5 identities), 1024 relative-tolerance
  fingerprints (`cosm` f64 + c64, `coshm` f64), the batch/layout parity
  and zero-size cells, per the `expm` shape.
- **T9** Exports/rows: six `duplicate_item` rows in the three
  `traits_def.rs` tables, the `rstsr_traits`/`rstsr_funcs` prelude lists,
  six `blas_impl/` entry files symlinked ×5, module docs stating the
  formulas and the divergence.

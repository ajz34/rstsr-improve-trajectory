---
name: scipy-expm-reference-facts
description: SciPy 1.18.1 `expm` = C Al-Mohy–Higham scaling-squaring Padé (`src/_matfuncs_expm.c`, since 1.15): degrees {3,5,7,9,13}, |A|-chain ℓ, GESV `R = I + 2(V−U)⁻¹U`, exact-triangular diag/superdiag refresh; the n≥400 `dnorm1est(&A, 8|10)` estimates an 8×8/10×10 leading block (degenerate, ℓ rescues scaling); bit-parity impossible (1.6e-14 rel on 1024 Gaussians), both readings pick (13, 8).
metadata:
  type: reference
---

- Source of truth: `~/Git-Others/scipy/scipy/linalg/src/_matfuncs_expm.c` (one
  `_s/_d/_c/_z` copy each; read the `_d` one), Python wrapper
  `_matfuncs.py:281–323`. Bandwidth scan `src/_common_array_utils.h:105`
  (exact `!= 0.0`). Constants θ/coeff/b live inline in `pick_pade_structure_d`
  (lines 417–630) and `pade_UV_calc_d`.
- The `n ≥ 400` estimator is `?LACN2` reverse communication whose argument
  `8|10` is used as the vector length AND the gemv dims/lda — it estimates
  the leading 8×8 / 10×10 block, so `d8`/`d10` are degenerate there and `s`
  comes from the `|A|²⁷` ℓ-chain alone (an upper bound → conservative; measured
  1.447e-15 on a 2²⁰-norm nilpotent block at n = 400). Do not report it as an
  accuracy bug; it is a "we cannot reproduce it meaningfully" fact → rstsr uses
  exact 1-norms for all n (expm grill R1 Q2, recommended).
- C uses `getrs("T")` only because its buffers are row-major; in col-major
  terms it is the plain `(V−U) X = 2U`, then `+ I`.
- Probing recipe: emulate `pick_pade_structure` in numpy and compare against
  the wheel (both (m, s) and relative error); `/tmp/expm_probe*.py` (2026-11-29,
  not kept). `math.log2(0)` must be clamped (C gets `-inf` → `lm < 0 → 0`).

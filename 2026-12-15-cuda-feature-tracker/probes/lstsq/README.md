# CUDA GESVD least-squares numerical probe

Numerical go/no-go probe only. This does not implement or claim a tracked
`lstsq` feature, and it does not modify `rstsr`.

## Environment and route

- Clean `rstsr` checkout: `8b7c9a38ffc2dd771401fab75f5582e65ee325d6`.
- Hardware: NVIDIA GeForce RTX 5070 Laptop GPU, sm_120, driver 595.112.07.
- Rust/Cargo: 1.100.0; CUDA toolkit: 13.4.
- Path dependencies on the clean checkout's public `rstsr-cuda` GESVD builder
  and public `rt::matmul`; no new FFI and no host fallback.
- Thin U/VT (`full_matrices(false)`), host read of S, strict descending-prefix
  rank, `z = U^H B`, `x = V_r z/s`, and tall full-rank thin-U residual.

The current CUDA tensor division surface does not accept complex-tensor /
real-tensor operands directly, so the probe explicitly casts the retained
singular values to the input scalar type before division. This is an existing
public operation, not a vendor-binding workaround.

## Run

```bash
cd /scratch/rstsr_pack/rstsr-improve-trajectory/2026-12-15-cuda-feature-tracker/probes/lstsq
./run.sh
```

The command builds into the ignored local `target/` and rewrites
`data/lstsq-probe.log`. Exit status is 0 only when every check passes; the
recorded run exits 2 because the subnormal checks fail.

The separately reviewed power-of-two scaling prototype uses the same matrix:

```bash
./run.sh --scaled
```

It rewrites `data/lstsq-scaled-probe.log`. The unscaled baseline log is retained
unchanged at 225 PASS / 32 FAIL.

## Coverage and oracles

- f32, f64, c32, c64; row- and column-major; tall 8x4 and wide 4x8; two RHS.
- Full-rank, rank-deficient, and zero matrices at scale 1; 1e+15 and 1e-15 for
  f32/c32; 1e+150 and 1e-150 for f64/c64; practical subnormal scales 1e-40 and
  1e-310.
- Analytic construction `A = P diag(s) Q^H` with orthonormal Hadamard factors
  and nonzero complex phases. The minimum-norm oracle is the independently
  constructed row-space projection `Q_r Q_r^H x*`. Tall residuals are built in
  the analytic left nullspace of P, not from hand-indexed arbitrary residuals.
- Checks cover finite/descending S, singular-value and reconstruction error,
  rank, relative x error, tall residual error/contract, wide empty residual,
  rank-deficient NaN residual, and plausible wrong-finite nonfinite results.
- NaN/Inf A and B are tested in every dtype/order/shape. Each case records the
  default poison/info/output behavior and repeats GESVD with
  `linalg_check_info=true`.
- A synthetic exact-cutoff check pins the strict `s_i > rcond*s_max` prefix
  rule. It is a host logic check, not a hardware near-cutoff accuracy claim.

Acceptance tolerances are 2e-4 (f32/c32) and 2e-11 (f64/c64) for relative x
error, 2e-6 / 2e-12 for normalized singular/reconstruction error, and
2e-3 / 2e-10 for relative residual error. Residual sums are cast back to the
output real dtype, so ordinary underflow is represented as zero.

## Result

Recorded summary: **225 PASS / 32 FAIL** out of 257 checks.

| Behavior | Verdict | Evidence |
| --- | --- | --- |
| Ordinary scale 1 | **GO** | All 48 dtype/order/shape/kind checks pass. |
| f32/c32 1e+15 and 1e-15 | **GO** | All 48 checks pass; worst ordinary x relative error is below 5e-7. |
| f64/c64 1e+150 and 1e-150 | **GO** | All 48 checks pass; worst ordinary x relative error is about 1.0e-15. |
| f32/c32 subnormal 1e-40 | **NO-GO** | All 16 full/rank-deficient checks fail; S relative error reaches 2.5e-1–3.2e-1 and x error reaches 1.4–2.1e3. Zero matrices pass. |
| f64/c64 subnormal 1e-310 | **NO-GO** | All 16 full/rank-deficient checks fail; S relative error reaches 2.5e-1–3.2e-1 and x error reaches 4.4e-1–2.3e12. Zero matrices pass. |
| NaN/Inf A | **GO with required finite-S guard** | All 32 checks report GESVD poison `info = 4`, NaN S, nonfinite composed x, and checked-info `InvalidValue`. No plausible finite rank-zero answer was observed. |
| NaN/Inf B | **GO (IEEE propagation)** | All 32 checks keep GESVD `info = 0`/no poison and produce nonfinite x for positive rank. No error/poison guarantee is inferred. |
| Strict prefix logic | **GO** | Exact-cutoff synthetic prefix check passes. |

Representative log lines:

```text
PASS f32 order=C scale=1e15 Full ... x_relerr=2.214e-7 res_rel=6.849e-7
PASS f64 order=C scale=1e-150 Full ... x_relerr=6.801e-16 res_rel=6.134e-16
FAIL f32 order=C scale=1e-40 Full ... s_relerr=2.543e-1 x_relerr=4.614e-1
FAIL f64 order=C scale=1e-310 Full ... s_relerr=2.543e-1 x_relerr=4.613e-1
PASS f32 nonfinite=ANaN C 8x4 ... poison info=4 ... s=[NaN, NaN, NaN, NaN]
SUMMARY pass=225 fail=32
```

## Decision and limitations

The required ordinary extreme-scale range is **GO** on this hardware. The
practical subnormal range is **NO-GO**: GESVD returns finite, ordered singular
values but they are substantially wrong, so a finite-S guard cannot detect the
failure. No scaling fix was attempted. If the feature contract includes these
subnormal scales, the overall result is **NO-GO**; an explicit normal-range
contract could proceed without claiming subnormal support.

The `info == 0` with nonfinite-S branch was not observed for nonfinite A on
this GPU (all such cases returned `info = 4`), but the revised guard remains
mandatory for other inputs/devices.

This was a small decisive numerical probe: only 8x4 and 4x8 matrices, two RHS,
one GPU/toolchain, and no K=0, empty axes, batches, mutable-input ownership,
foreign streams, compute-policy exhaustion, or performance claims. The
`host_x_relerr` and `z_relerr` fields are diagnostics computed from returned
factors; acceptance uses the independent analytic oracle. No commit or push
was made.

## Power-of-two scaling prototype follow-up

The prototype implements the reviewed rule without changing `rstsr`:

- `LO = sqrt(min_positive)`, `HI = sqrt(max)`; scale only a finite positive
  maximum outside that closed interval. Any nonfinite A or B bypasses the
  whole slice.
- Exact `floor_log2` through `Float::integer_decode`; `k` clamped to
  `[-(E-1), E-1]`, with `E=128` for f32/c32 and `E=1024` for f64/c64.
- Inputs are scaled independently on device by exact IEEE-bit powers of two.
  S, x, and the residual vector are rescaled on device in clamped exponent
  steps; the residual vector is unscaled before `abs²` and summation.
- Rank is computed on scaled S. Normal and nonfinite paths remain unchanged.

The scaled run contains the complete prior 257-check matrix plus 44 added
checks: K0, max-finite identity, independent A/B scales, exact-power and
floor-log2 boundaries, closed-interval/clamp decisions, and device exponent
split rescaling. Result: **293 PASS / 8 FAIL** out of 301. All prior 225 passes
remain, and 24 of the prior 32 subnormal failures now pass. Every added check
passes.

For the exact dtype-quantized subnormal fixtures, acceptance uses an independent
CPU-LAPACK oracle generated by `scripts/subnormal_oracles.py` with NumPy
2.4.6 into `data/subnormal-oracles.tsv`. This avoids treating ideal pre-cast
singular values as the oracle after subnormal rounding; tolerances were not
weakened.

The remaining eight failures are all rank-deficient complex subnormal cases:
c32 at `1e-40` and c64 at `1e-310`, both orders and both tall/wide shapes.
Scaling repairs finite/order/S/reconstruction behavior, but the uploaded
matrix is no longer exactly rank deficient. The independent oracle finds
rank 4 with a tiny nonzero singular value (about `1.45e-45` for c32 and
`9.88e-324` for c64), making the true minimum-norm solution severely
ill-conditioned. GPU x relative errors are `6.2e-3–36.3` for c32 and
`1.26e-3–2.30` for c64. These are wrong-finite answers, so the follow-up is
**NO-GO** for unrestricted subnormal rank-deficient complex support. No further
scaling fix or tolerance change was attempted.

All real subnormal cases, all full-rank complex subnormal cases, K0,
max-finite inputs, independent scales, exponent splits, nonfinite behavior,
and unscale-before-square sensitivity pass. The remaining limitation is
specific to rank deficiency destroyed by subnormal input quantization, not the
ordinary extreme-scale route.

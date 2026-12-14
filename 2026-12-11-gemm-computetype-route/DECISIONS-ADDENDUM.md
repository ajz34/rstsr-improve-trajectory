# Decisions addendum — how the implementation deviates from D1–D15

Date: 2026-12-14. Agent-authored. `DECISIONS.md` is a transcription of the user's answers and is left
untouched; this file records where the shipped code (`rstsr` `47586112` plus the review fixes) is
narrower or different, and why. Both items are review points R11 and R12 of `REVIEW-POINTS.md`.

## D2 — `Reduced(Acc16F)` does not apply to a `bf16` output

`DECISIONS.md` D2 describes `Acc16F` as "16-bit accumulation, `f16`/`bf16` outputs only".

The implementation admits it for `f16 x f16 -> f16` only and refuses it on a `bf16` output
(`matmul/drivers/mod.rs`: `plan` and `compute_bf16`, "bf16 has no 16-bit accumulation"). The
policy × output-type matrix of `matmul/doc.md` and the `Reduction` docstring say the same.

Reason: the vendor has no 16-bit accumulation for `bf16` storage, so a `bf16` rule could not be
honoured by any route; D2 also says "the resolver treats a mismatch as 'does not fit'", which is
what the refusal is. The decision text is the wider claim, so it is the record that should be
narrowed — the code follows the vendor.

## D4 — `Performant` without a strategy entry asks for plain arithmetic

`DECISIONS.md` D4 maps `Performant` to "emulated compute type + strategy `PERFORMANT`, set
explicitly so an environment variable cannot override a per-device policy; take the heuristic's
first algorithm; a non-emulation algorithm is acceptable".

The implementation keeps the emulated compute type and the explicit `PERFORMANT` strategy whenever
the loaded library exports the entries that carry them, and falls back to the **plain** compute type
(with no emulation controls at all) when it does not: `compute_32f` / `compute_64f` in
`matmul/drivers/mod.rs`, and the `Performant` arms of `controls` in `cublas_lt.rs`, `cublas_ex.rs`
and `cublas.rs`.

Reason: a library that exports no `cublasSetEmulationStrategy` / no emulation descriptor cannot be
told `PERFORMANT`; asking for the emulated compute type alone would leave the decision to the
library's `DEFAULT` strategy, which is exactly the environment-sensitive behaviour D4 set out to
prevent. "A non-emulation algorithm is acceptable" covers the result; the mechanism differs from the
table row. Amending D4's row (rather than the code) is the cheaper resolution.

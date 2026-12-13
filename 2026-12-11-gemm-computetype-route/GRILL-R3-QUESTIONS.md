# Grilling round 3 — implementing GEMM compute-policy routing

Date: 2026-12-13. Agent-authored. Answers go in `GRILL-R3-ANSWERS.md` (user-owned; the agent never
creates or edits an answers file).

Round 2 was answered **on screen**; the answers are transcribed below as clearly-marked
agent-authored background, per the repository convention.

## Background — round 2 as answered (agent-authored transcription)

| R2 | decision |
|---|---|
| Q1 exhaustion | **Modified, and it restores the pinned rule.** If the user specifies no rule for the output type, fall back to the built-in `[Effective]`. If the user specifies rules, try the whole list in order; if none succeeds, **error**. No warning is needed here — so the `compute_warnings` / `compute_strict` flags from my recommendation are dropped. |
| Q2 policy vs scheme | **Modified.** Adopt the bundle, and include `precision` **now** rather than deferring it, scoped to emulated precision. Route stays out of v1; `matmul_drivers` remains the route control; the bundle is `#[non_exhaustive]` so fields can be added later. |
| Q3 reduced shape | **Accepted (a).** One `Reduced(Reduction)` variant, `#[non_exhaustive]` payload, applicability documented, a future vendor reduction that does not fit the payload becomes a new policy variant. |
| Q4 emulated rows | **Accepted.** `f64`, `c64` and `f32` (BF16x9) all get `Emulated` in v1; no feature gate; `f32` documented as production-checked only, with a test for the negative path on this GPU. |
| Q5 control mapping | **Accepted as tabled**, with a question back: does `Emulated` require the mantissa bits to be explicitly defined? Answered below; the answer feeds R3-Q1. |
| Q6 syrk | **Modified.** `?syrk` exists only inside matmul. If no proper syrk route exists for the rule, fall through to the gemm chain first (gemm supports more rules than syrk); if no route at all works, fail loudly ("panic"). |
| Q7 classic sizing | **Accepted with a caveat.** Follow the recommendation, but document the behaviour clearly; the user expects it may be over-complicated and asked me to judge whether the complication is really needed. New deliverable: after this task, `src/matmul/doc.md` must explain how to configure these policies easily. |
| Q8 names | **Accepted.** `rstsr_cuda::compute_mode`, value type `ComputeMode`, numeric axis `ComputePolicy`, rule `ComputeRule { output, mode }`. |
| Q9 extension path | **Accepted.** Resolution in the shared module reading `CudaRuntimeFlags::compute_fallback`; unsupported ops report "unsupported" so the vector advances; no per-op policy entries; matmul keeps its per-call entries. |

## Answer to the question in R2-Q5 (fact, from `probe/RESULTS.md`)

**`Emulated` does not require explicitly defined mantissa bits.** With the emulation descriptor left
at its defaults (dynamic mantissa control), emulation engages and the vendor chooses the retained
count: 61 bits for real `f64` (512^3 and 2048^3), 62 bits for complex. Explicit bits are optional, and
when they are given we must switch to **fixed** control, because the dynamic control silently ignores
a cap (8 and 20 bits still wrote 61 and ran at native speed). Under fixed control the readback equals
the request exactly (40 -> 40, 55 -> 55, 8 -> 8), which gives the verification tier an exact
assertion. One caveat worth documenting: fixed 8 bits was both **slower** (97.6 ms against 3.4 ms at
55 bits) and far less accurate (1.4e-2), so a low count is not a speed knob.

---

❓ **R3-Q1** - **What the precision field carries, and what it may be combined with**: Now that
precision ships in v1 and is scoped to emulated precision, its shape and its rules need settling. The
vendor exposes three knobs — mantissa control (dynamic/fixed), max mantissa bit count, and mantissa
bit offset — and the measurement says only fixed control is honest.

- (a) `precision: Option<FixedMantissaBits>` — a newtype over `u32`; `None` means vendor dynamic (the
  default, measured 61/62 bits); `Some(n)` forces fixed control with `n` retained bits and, under
  `verify_compute`, asserts the readback equals `n`. The offset stays unexposed.
- (b) `precision: EmulatedPrecision { Vendor, FixedBits(u32) }` — always present, default `Vendor`.
- (c) two fields, `mantissa_bits: Option<u32>` and `mantissa_offset: Option<i32>`.

Two rules ride on this: what happens when precision is combined with a policy other than `Emulated`,
and what happens on an output type whose emulation has no mantissa control (`f32`/BF16x9)?

➡️ (a), with these rules: precision is valid **only** with `Emulated` — combined with any other policy
it is a configuration error at resolution, never silently ignored; a rule carrying precision on an
`f32` output does not fit (BF16x9 has no mantissa control); the offset stays out of v1 because it
interacts confusingly with the count (offset -30 measured as 31 retained bits) and is a scaling
trick rather than a precision request. Without `verify_compute`, the count remains a request — the
documentation must say so, since a fixed count the vendor clamps would otherwise look guaranteed.

---

❓ **R3-Q2** - **Classic-route workspace, simplified**: You asked me to judge whether the
two-mode sizing is really needed. My judgement: **the estimate path is not worth keeping.** NVIDIA's
sample helper overestimates at 512^3 (137 against 74.76 MiB) and underestimates at 4096^3 (408
against 976-1232 MiB), it needs a provenance note for an Apache-2.0 sample, and a wrong estimate
fails invisibly by pushing the call onto cuBLAS's internal `cudaMallocAsync` allocator. Deleting it
leaves one rule per case:

- emulated policy on the classic/`GemmEx` route: the handle gets the **whole cap** (the buffer is
  per-stream and grow-only, and an emulated policy has already asked for a large workspace);
- non-emulated policies: the handle gets the **same modest buffer the cuBLASLt route uses** (32 MiB),
  instead of today's nothing.

The second bullet is a behaviour change for existing calls, so it needs your call: in scope, or keep
today's no-workspace behaviour for non-emulated classic calls?

➡️ Delete the estimate; cap for emulated, 32 MiB for non-emulated; the trace records which sizing
was used, and `matmul/doc.md` states the reservation plainly. If you would rather not touch the
non-emulated path in this change, say so and it stays at today's behaviour — the emulated half is
independent of it.

---

❓ **R3-Q3** - **"Panic" or error on exhaustion**: You said "panic" for the no-route case. The crate
already splits infallible and fallible entries (`matmul` against `matmul_f`), so there are two
readings: the fallible entries return `Err` and the infallible wrappers panic with the same text (the
existing convention), or every entry panics.

➡️ Keep the existing split: `_f` entries return an `Err` naming the triple, the rules tried and why
each failed; infallible entries panic with the same message, exactly as they already do for any other
failure. A library-wide hard panic would take away the caller's ability to handle it.

---

❓ **R3-Q4** - **What `resolve_matmul` returns and what `trace_matmul` prints**: Now that precision
exists, the record has to carry it. Proposed resolution record:

```text
MatMulResolution {
    triple,              // (A, B, C) dtypes
    output,              // OutputType the rules were keyed on
    rule_index,          // which declared rule was selected, None for the built-in
    policy,              // ComputePolicy
    precision,           // Option<FixedMantissaBits>
    driver,              // which route ran (syrk / cublasLt / cublasEx / classic / tiled / naive)
    workspace_bytes,     // what was provided
    workspace_sizing,    // cap / modest / fixed / none
    verdict,             // Ran | Declined(reason)
    verified,            // Option<mantissa bits read back>, only under verify_compute
}
```

Proposed trace: one line per attempt, extending today's format with the rule, policy, precision and
workspace, e.g.
`[rstsr-cuda matmul] f64 x f64 -> f64 2048x2048x2048 batch 1 rule#0 Emulated prec=fixed(55) cublasLt: ran (ws 268 MiB, cap) verified=55`.

➡️ As proposed. One line per attempt (the syrk attempt and each driver), so the last line is the one
that ran; `verified=` appears only when `verify_compute` is on; `resolve_matmul` returns the same
record without launching, which is what makes the "no silent downgrade" claim testable.

---

❓ **R3-Q5** - **What a failure must tell the user**: The exhaustion error is the main way a user
discovers a misconfigured vector, so its content is part of the API.

➡️ One message built from the existing error machinery (no new error variants), containing: the full
triple, the output type the rules were keyed on, every rule tried with its reason — for example
"Emulated: cuBLASLt returned no emulation-capable algorithm within a 512 MiB workspace cap;
cublasGemmEx: not a candidate for this layout" — and the knob that would change the outcome
(`matmul_drivers`, workspace policy/cap). Configuration errors (a rule naming an integer output type,
precision on a non-emulated policy) fail at resolution and name the offending field.

---

## Assumptions carried forward (object if any is wrong)

- A per-call policy list **replaces** the device rules for that call's output type and obeys the same
  exhaustion rule (error when the declared list is exhausted).
- The `?syrk` shortcut is attempted only when it can honour the rule; otherwise the gemm chain runs;
  `matmul_use_syrk` still decides whether the form is considered at all.
- Route fallback stays internal and never changes the numeric policy.
- The two-tier heuristic query, the compute scope around the call, and the workspace cap in the
  cuBLASLt cache key are internal structure; they are settled in the understanding document and are
  not re-opened here.
- New deliverable recorded from R2-Q7: after implementation, `src/matmul/doc.md` gets a
  configuration section for these policies (rules, ordering, exhaustion, workspace reservation, the
  mixed-storage trap, per-call entries).

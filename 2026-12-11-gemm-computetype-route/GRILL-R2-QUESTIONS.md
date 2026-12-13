# Grilling round 2 — implementing GEMM compute-policy routing

Date: 2026-12-13. Agent-authored. Answers go in `GRILL-R2-ANSWERS.md` (user-owned; the agent never
creates or edits an answers file).

Round 1 was answered **on screen**, not in an answers file. The answers are transcribed below as
clearly-marked agent-authored background, per the repository convention.

## Background — round 1 as answered (agent-authored transcription)

| R1 | decision |
|---|---|
| Q1 venue | **Accepted.** Implement in `rstsr/crates-device/rstsr-cuda` on branch `261213/gemm-compute-policy`; no commits in `rstsr` until instructed; this directory keeps design and measurements. |
| Q2 staging | **Accepted.** Four steps, each compiling and green; type-level mode machinery deleted in step 1. |
| Q3 names | **Modified.** `rstsr_cuda::compute` is "not good enough"; `compute_mode` was floated; the user delegated the choice ("You can find a better name"). → R2-Q8 |
| Q4 `Reduced` | **Modified.** Note that it only works on `f32`; if CUDA introduces other reduced precisions, `ReducedPrecision` "is probably not that sound". → R2-Q3 |
| Q5 rule tag | **Accepted.** Crate-local `OutputType { F32, F64, C32, C64, F16, BF16 }`; a rule naming an integer output type is a configuration error; `ComputeRule::for_all` / `for_types` helpers. |
| Q6 non-fitting rule | **Modified.** Advance silently. If a warning is printed it must be **once per process**, and the API user must be able to **mute** it. "No need to become error." → R2-Q1 |
| Q7 verification | **Accepted.** `CudaRuntimeFlags::verify_compute` plus a public `DeviceCuda::resolve_matmul(...)` returning a resolution struct without launching; the same struct feeds `trace_matmul`. |
| Q8 per-call | **Modified.** Unsure whether the per-call value should be a policy or a broader "scheme"; with policy only, precision and route "will be discarded"; the user asked for an evaluation. → R2-Q2 |
| Q9 special values | **Accepted.** No public control in v1; document and calibrate NaN/Infinity behaviour. |
| Q10 FP32 emulation | **Modified.** "If not introducing difficult API logic, I prefer introduce it." → R2-Q4 |
| Q11 old flags | **Accepted.** Remove `compute_type_32f/64f/16f` and `fixedpoint_mantissa_bits` outright in step 1. |
| Q12 definition of done | **Accepted.** All five items (GPU-free resolution tests, per-policy GPU tests, verification-tier test, two-sided accuracy band, syrk regression). |
| Q13 docs | **Accepted.** ADR with its `book/dev/adr/*.mdx` symlink in the same change, plus a README here. |
| scope note | **Modified.** GEMM-only now, but other operations must be able to take the policy from default/device flags — no new per-op entries such as `trsm_by_policy`. → R2-Q9 |

## New evidence since round 1 (already reported; recorded in `survey/flags-impact.md`, `probe/RESULTS.md`, memory)

- Dropping `Copy` from `CudaRuntimeFlags` touches 4 sites in `src/`, one doctest and three test files —
  mechanical, so `Clone` is the recommendation and no `Arc` is needed.
- cuBLASLt emulation is **budget-driven with no constant floor**; an emulated compute type with an
  insufficient workspace returns **success with native arithmetic** and no signal other than the
  algorithm capability bit.
- The emulated compute type alone offers an emulation-capable algorithm ranked first (5 algos);
  an **eager** descriptor narrows the list to emulation-only (1 algo); a **plain** compute type with
  an emulation descriptor is rejected with `CUBLAS_STATUS_INVALID_VALUE`.
- The mantissa readback never wrote `-1`: when emulation did not run the pointer is left untouched.
  Under **dynamic** control a max-bit cap is silently ignored.
- Complex FP64 emulation engages on both routes (`cublasGemmEx` 62 bits; cuBLASLt 2048^3 complex
  504 MiB, 15.5 ms against 161.4 ms native).
- FP32 (BF16x9) returns no emulation-capable algorithm on this GPU, while `cublasGemmEx` accepts
  compute type 78 without error.

---

❓ **R2-Q1** - **What happens when every declared rule fails**: You said a non-fitting rule advances
silently and need not become an error. That settles the advance, but when *every* rule for the output
type fails something must still happen, and revision 3 pinned "error". Which is it?

- (a) **error** — revision 3's pinned behaviour; it is what makes `[Emulated]` a promise rather than a
  request.
- (b) **fall back to the built-in `[Effective]`**, with a warning printed at most once per process and
  mutable by the API user — your stated preference, with the warning made real.
- (c) fall back silently (trace only).

Two sub-decisions ride on this: does `[Emulated]` alone keep a hard error, and what is the warning
keyed by?

➡️ (b) as the default, with two small flags: `compute_warnings: bool` (default `true`, mute) and
`compute_strict: bool` (default `false`; when true, exhaustion is an error, which is how a caller
keeps an "emulation or nothing" guarantee). The warning fires **only** when the whole vector failed
and the built-in fallback ran — never on a plain advance — at most once per (device ordinal, output
type) per process; the trace/resolve entry always records the reason. Accepting (b) rewrites §5:
`Emulated` becomes a request honoured when possible, not a guarantee, unless `compute_strict` is set.

---

❓ **R2-Q2** - **Policy or scheme as the value a rule and a per-call entry carry**: You asked for an
evaluation. The evidence cuts both ways.

- **Precision is a real knob.** Measured at 2048^3: fixed control at 40 bits picks a different
  algorithm with a smaller workspace (251 MiB against 322 MiB dynamic), and the **dynamic** control
  silently ignores a cap (8 and 20 bits still wrote 61 bits and ran at native speed). So a usable
  precision knob must be **fixed-control** and verified through the readback — it cannot be a casual
  hint.
- **Route matters for fit and cost.** cuBLASLt is the only route that reports its workspace; the
  classic/`GemmEx` route needs an estimate that is a lower bound at large shapes; `?syrk` declines
  arithmetic-changing modes. But route is already an orthogonal expert control (`matmul_drivers`),
  and revision 2 deliberately pushed route requirements into the adapters.
- **Policy-only discards both** for a per-call entry, which is your concern.

Options: (a) policy only, precision unexposed, route via `matmul_drivers`; (b) a small
`#[non_exhaustive]` bundle — `ComputeMode { policy, precision: Option<..>, route: Option<..> }` — as
the value in rules and per-call entries, so fields can be added later without changing any signature;
(c) policy-only rules plus separate per-call override arguments.

➡️ (b), shipping `policy` and an optional `precision` in v1 (fixed-control retained-mantissa bits
only, verified by the readback, documented as *retained mantissa bits*, not significant bits), and
leaving `route` out of v1 — `matmul_drivers` stays the route control, and a `route` field can be added
later without breaking a signature. This reverses the "no precision field in v1" line of revisions
1–3; the measurement is the reason, and the fixed-control restriction is what keeps it honest.

---

❓ **R2-Q3** - **Shape of the reduced-precision value**: You noted it only works on `f32` and that
`ReducedPrecision` may not be sound if CUDA adds other reductions. Today the four values are
`Tf32` / `Fp16` / `Bf16` (input down-conversion, `f32` outputs only) and `Acc16F` (16-bit
accumulation, `f16`/`bf16` outputs only) — two different kinds of thing under one name.

- (a) keep one variant `Reduced(Reduction)` with an `#[non_exhaustive]` payload, an explicit
  applicability table in the docs, and the rule that a future vendor reduction which does not fit the
  payload becomes a **new policy variant** rather than a forced payload value;
- (b) split by kind into two policy variants, `Downconvert(Tf32 | Fp16 | Bf16)` and `Accumulate16`,
  each with one obvious applicability;
- (c) drop the payload and use flat policy variants `Tf32` / `Fp16` / `Bf16` / `Acc16F`.

➡️ (a). The resolver already treats an inapplicable combination as "does not fit", which is what
makes the dtype-specificity structural rather than a documentation footnote; `#[non_exhaustive]` on
both enums keeps future vendor additions additive; and the "new variant if the shape does not fit"
rule avoids contorting the payload later. (b) is the cleaner taxonomy but doubles the variant count
for four values.

---

❓ **R2-Q4** - **Which output types get `Emulated` in v1**: You prefer including FP32 emulation if it
does not complicate the API. The API cost is one mapping row plus the existing capability check; the
real cost is different per row.

| output | evidence | verification tier |
|---|---|---|
| `f64` | verified here (61/62 bits read back) | available |
| `c64` | reachable on both routes: `cublasGemmEx` `CUDA_C_64F` + 79 engages (62 bits, 4.3e-16 against native `cublasZgemm`); cuBLASLt 2048^3 complex needs 504 MiB and runs 15.5 ms against 161.4 ms native — a capability the crate currently downgrades away | available |
| `f32` (BF16x9) | no emulation-capable algorithm on this GPU; `cublasGemmEx` accepts compute type 78 without error, so acceptance is not engagement | **unavailable** — BF16x9 has no mantissa readback |

➡️ All three rows, no cargo feature gate. For `f32`, state plainly that the production check (the
capability bit) is the only enforcement available and that the verification tier does not exist for
it, and add a test asserting that on this GPU the `f32` emulated rule reports "does not fit" — the
negative path is testable here even though the positive path is not.

---

❓ **R2-Q5** - **Control mapping for the five policies**: The measurement fixes the shape of this.

- A plain compute type never yields an emulation-capable algorithm, and a plain compute type with an
  emulation descriptor is rejected — so **any** policy that wants emulation must pass the emulated
  compute type.
- The vendor strategy enum has no "disable" value: never emulating is expressed by not requesting an
  emulated compute type.

Proposed mapping:

| policy | controls |
|---|---|
| `Effective` | touch nothing (environment-sensitive, as documented) |
| `Performant` | emulated compute type + strategy `PERFORMANT`, set explicitly so an environment variable cannot change it; take the heuristic's first algorithm; a non-emulation algorithm is acceptable — that is what "vendor decides" means |
| `Emulated` | emulated compute type + `EAGER` descriptor/strategy; **require** the emulation capability bit on the selected algorithm, otherwise the rule does not fit; optional sentinel readback under `verify_compute` |
| `Pedantic` | `*_PEDANTIC` compute type, no emulation math mode, no descriptor |
| `Reduced(..)` | the corresponding fast compute type / accumulation width, no emulation controls |

➡️ Accept as tabled, including the two judgement calls: `Performant` sets the strategy explicitly
(otherwise `CUBLAS_EMULATION_STRATEGY` silently overrides a per-device policy), and `Emulated`
requires the eager descriptor. The eager descriptor is not about arithmetic — the new probe saw no
accuracy difference between eager and performant at 2048^3 (both 61 bits) — it is what narrows the
heuristic to emulation-only algorithms and makes the capability check meaningful.

---

❓ **R2-Q6** - **Which policies the `?syrk` shortcut may serve**: cuBLAS `?syrk` was measured to ignore
arithmetic-changing math modes (TF32 syrk measures plain `f32`), and today the form is kept only for
`Default`/`Pedantic`. Under the new model the shortcut must declare what it can honour rather than
inherit a mode silently.

➡️ Serve only `Effective` and `Pedantic`; decline `Emulated`, `Performant` and every `Reduced(..)` so
the chain serves them on a gemm; keep the existing regression test. Whether `?syrk` honours the
fixed-point math mode plus eager strategy is a cheap follow-up probe, but v1 should not assume it.

---

❓ **R2-Q7** - **Workspace sizing on the classic/`GemmEx` route for emulated policies**: There is no
vendor query there, and NVIDIA's sample helper is a **lower bound** at large shapes (408 MiB estimated
against 976–1232 MiB measured at 4096^3) while overestimating at 512^3. Under-estimating pushes the
call onto cuBLAS's internal `cudaMallocAsync` path, which is exactly the invisible failure mode the
workspace design exists to remove.

Options: (a) size by the estimate rounded up and accept the async fallback when it is short; (b) for
an emulated policy give the handle the whole cap; (c) reuse the requirement cuBLASLt reported for the
same problem when it is known, otherwise the cap.

➡️ (b) for emulated policies and (a) for everything else, with the trace recording which sizing was
used. The buffer is per-stream and grow-only, and an emulated policy already implies a large buffer,
so spending the cap there costs nothing that the policy has not already asked for.

---

❓ **R2-Q8** - **Module and type names**: You rejected `rstsr_cuda::compute` and floated
`compute_mode`. The crate already speaks of "compute mode" (`CudaMatMulMode`, `compute_type_32f`,
`with_math_mode`), and NVIDIA's vocabulary is math mode / compute type, so the word carries continuity
rather than confusion — provided the docs say explicitly that it is a runtime rule, not a type
parameter.

Candidates: `compute_mode` (module `rstsr_cuda::compute_mode`, value type `ComputeMode`, numeric axis
`ComputePolicy`, rule `ComputeRule { output, mode }`); `compute_policy` (only correct if the value
stays a bare policy); `compute_scheme`.

➡️ `compute_mode`, which stays correct whether R2-Q2 lands on a bare policy or a bundle, and keeps
the migration story simple: the same word, moved from the type level to the runtime.

---

❓ **R2-Q9** - **Extension path for other operations**: You said GEMM-only now, but other operations
should take the policy from default/device flags rather than new per-op entries. Four implications to
confirm:

1. resolution lives in the shared module and reads `CudaRuntimeFlags::compute_fallback`;
2. an operation that cannot honour a policy reports "unsupported" so the vector advances, and
   exhaustion behaves exactly as in R2-Q1;
3. no new per-op policy entries are added (no `trsm_by_policy` and friends);
4. matmul keeps its per-call entries, so a composite entry such as `pinv` cannot force emulation for
   one internal product — it follows the device policy.

➡️ Yes to all four. (4) is the one asymmetry, and it is acceptable: a composite entry's internal
products are the device's policy, and a caller who needs something else can set the device flags.

---

## Assumptions carried forward (object if any is wrong)

- Numeric-policy fallback and route fallback stay separate chains; `matmul_drivers` remains the
  orthogonal expert route control.
- Built-in fallback is `[Effective]` for every supported output type; workspace default is
  `Auto { cap: 512 MiB }` with `WorkspaceOom::Fail`; automatic shrink stays opt-in.
- Every new vendor control goes through an in-crate runtime symbol probe; no new compile-time-only
  gates. The verification readback pre-initializes a sentinel and treats "unchanged" as "emulation
  did not run".
- The first change is GEMM-only; cuTENSOR/einsum descriptors, TRSM and cuSOLVER keep their current
  behaviour.

## Deferred to round 3 (they depend on the answers above)

- The exact resolution record (`MatMulResolution` fields) and the `trace_matmul` line format, which
  depend on R2-Q2 (whether precision appears) and R2-Q8 (names).
- Error message shapes, including the "configured but none fits" message that must name the full
  triple.
- Where the two-tier heuristic query and the compute scope sit in the driver module, and the cache key
  that must include the workspace cap.

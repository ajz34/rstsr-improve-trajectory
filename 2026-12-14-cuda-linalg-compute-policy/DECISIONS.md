# Decisions — linalg and cuTENSOR compute policies

Date: 2026-12-14. Agent-authored transcription of the user's answers in grilling rounds 1–2
(`GRILL-R1-QUESTIONS.md`, `GRILL-R2-QUESTIONS.md`, revisions 1–4). Both rounds were answered **on
screen**; the authoritative source is the user's messages, this file exists so implementation can
proceed from one list. It supersedes nothing in `../2026-12-11-gemm-computetype-route/DECISIONS.md`
(hereafter "the GEMM decisions"); it extends them.

Evidence: `probe/RESULTS.md` (six probes, raw logs beside it). **The probed card is a consumer
GPU (GeForce RTX 5070 Laptop, CC 12.0); no rule below is derived from its timings.**

## Round 2 answers as given (agent-authored transcription)

| R2 | answer |
|---|---|
| Q1 cuSOLVER work buffer | recommendation followed: decouple `XWorkspace` from `workspace_policy`. |
| Q2 `trsm` wiring | recommendation followed: table mapping, `Pedantic` a documented no-op on BLAS-3, no-workspace refuses `Emulated`, `Reduced(Tf32)` for `C32` everywhere, `syrk.rs` untouched. |
| Q3 cuSOLVER gate | recommendation followed (uniform gate, no allowlist, no recommendation); with the Q8 revision: `Performant` is never proof-checked. |
| Q4 cuTENSOR API | recommendation followed: remove the standalone cuTENSOR knobs, unify on `compute_fallback`. |
| Q5 cuTENSOR workspace | recommendation followed: one workspace regime, grow-only slot. |
| Q6 calibration | recommendation followed: document, no knob, no block. |
| Q7 capabilities and families | **Directed then accepted**: "gemm is special, which is known. For other cuBLAS functions ... can you categorize compute-family of them?" → re-asked with families by control surface (`Gemm`, `Blas3`, `Cusolver`, `Cutensor`); "Okay. I think round 2 settled." |
| Q8 `Performant` | a second session's analysis was relayed and adopted: arithmetic vs procedure policies; `Performant` fits only where a `PERFORMANT` strategy constant exists. |
| Q9 documentation | recommendation followed. |

Standing directions from the user, verbatim:

> "I'm afraid that the performce probe will not be valid to scientific computation cards like H100;
> also, we are going to let hip framework into (you are now not going to consider that, but it is a
> factor that I hope you not overfit the compute-policy to this current device). I may hope a
> rule-based (consider a bit on performance, but mostly derived by rule) is better."

> "For this round, I think we can accept your 4 steps scheme; but note we are not going to complete
> your task 4 at now (unimplemented linalg/blas not going to introduced here)."

---

## The rules (R1-Q3, R2 rev 2–4)

- **R-a — the vocabulary is vendor-neutral.** `ComputePolicy`, `OutputType`, `ComputeRule`,
  `compute_fallback`, strict exhaustion and the cuSOLVER work-buffer independence name no vendor
  symbol, version or architecture. A future HIP backend answers the same "what can serve this
  policy" question with its own probes; nothing is assumed about HIP in this campaign.
- **R-b — an arithmetic policy fits only on a positive vendor fact.** `Pedantic`, `Reduced`,
  `Emulated` name an **arithmetic**: an observable outcome (residual, retained-mantissa readback,
  capability bit, non-zero plan workspace). A call that cannot deliver it is **refused**. A
  successful control status alone is never a fit. A **procedure** policy (`Effective`,
  `Performant`) commits to no outcome and fits wherever the backend offers the procedure.
- **R-c — no per-card tables in code.** No shape thresholds, per-routine allowlists, or
  `compute capability == (x, y)` lists derived from measurements. A compute-capability check
  appears only as the vendor-documented architecture requirement of a feature, and only while the
  vendor offers no runtime query. Which routine engages emulation is the vendor's per-routine,
  per-toolkit decision and is never encoded.
- **R-d — performance is not a correctness input.** Which kernel is faster is the vendor's
  decision. No policy is called "recommended" for linalg on the basis of this card; rstsr's
  `Performant` only asks the vendor, and promises no arithmetic, so there is nothing to prove.
- **R-e — each backend answers through one seam.** One shared gate helper per (op family, output,
  policy) serves the drivers **and** `compute_capabilities()`, so a report cannot disagree with a
  call. The order within `compute_fallback` is entirely the user's.

---

## D1 — Scope (R1-Q1, R1-Q2)

In scope, in this order:

1. the probes and this design record (this directory);
2. `trsm` wired to `compute_fallback` (the first `Blas3` member); `matmul/drivers/syrk.rs`
   **unchanged**;
3. `cusolver_wrap`: locked handle, compute scope, symbol probes, the `xsygvd` route;
4. every existing cuSOLVER driver wired to `compute_fallback`; `trace_linalg`;
5. cuTENSOR (`einsum`/`tensordot`) unified onto `compute_fallback`; one workspace regime;
6. `DeviceCuda::compute_capabilities()`; `pinv`/`matrix_power` policy tests; `linalg/doc.md`,
   `einsum/doc.md`, `cusolver_wrap/doc.md`, `matmul/doc.md`; ADR-0017 with its `book/dev/adr/`
   symlink; ADR-0013 forward note; `cuda-linalg-translation/SKILL.md`.

Out of scope: unimplemented linalg/BLAS routines (`eig`/`eigvals`, `expm`, `lstsq`, `gemv`,
`syhemm`, a batched tier, ...), the user-facing `book/` chapter, the HIP backend.

Venue: implementation in `rstsr/crates-device/rstsr-cuda` on a new branch
`261214/cuda-linalg-compute-policy`. **No commit and no push in `rstsr` until the user explicitly
instructs it.** Each step below compiles and is green on its own.

## D2 — `trsm` (R1-Q3, R2-Q2, R2-Q7)

- `driver_impl/cublas/blas3/trsm.rs` reads `compute_fallback` through
  `cublas_wrap::with_compute_scope`, **reusing the GEMM gate**: same vendor-documented
  compute-capability requirement, same version thresholds (`CUBLAS_VERSION_FIXEDPOINT`,
  `CUBLAS_VERSION_BF16X9`), same symbol probes.
- Policy × output (the shared `Blas3` gate):

| policy | `f32` | `c32` | `f64` / `c64` |
|---|---|---|---|
| `Effective` | handle untouched | handle untouched | handle untouched |
| `Pedantic` | handle untouched; documented no-op on BLAS-3 | same | same |
| `Reduced(Tf32)` | `CUBLAS_TF32_TENSOR_OP_MATH` (a permission the vendor may ignore per shape) | same | does not fit |
| `Reduced(Fp16 \| Bf16 \| Acc16F)` | does not fit | does not fit | does not fit |
| `Performant` | emulated math + strategy `PERFORMANT` if the gate passes, else does not fit | same | same |
| `Emulated` | BF16x9 + `EAGER` under the GEMM gate | does not fit | fixed-point + `EAGER`, optional `FixedMantissaBits`, live `verify_compute` readback |

- `WorkspacePolicy::None` refuses `Emulated` on `trsm` (the GEMM rule: an emulated rule needs a
  user-provided workspace); `Emulated`/`Performant` attach the stream GEMM workspace for the call.
- `Reduced(Tf32)` is admitted for `OutputType::C32` in **every** family (GEMM, `Blas3`, cuTENSOR).
- Policy resolution is **per underlying driver call** on composite routines (R1-Q6): `qr`,
  `solve_symmetric`, `pinv`, `matrix_power`, `solve_triangular`. `[Emulated]` alone fails if any
  sub-step cannot be honoured; `[Emulated, Effective]` runs the incapable sub-step natively.
- The P15 claim "`?trsm` ignores math mode" is corrected wherever it is written down (finding 9:
  TF32 is honoured from `N = 1024`, FP64 emulation at every size, `Pedantic` changes nothing).

## D3 — cuSOLVER (R1-Q4…Q8, R2-Q1, R2-Q3, R2-Q8)

- **One uniform gate on every cuSOLVER driver** (the eight `X` drivers and the legacy `orgqr`,
  `sygvd`, `sytrf`); no per-routine allowlist:
  - `Effective`: touch nothing.
  - `Pedantic`: explicit `CUSOLVER_DEFAULT_MATH` (the strictest mode cuSOLVER offers); the
    deterministic mode stays orthogonal.
  - `Reduced(..)`: does not fit (`cusolverMathMode_t` has no such member).
  - `Performant`: emulated math mode + strategy `PERFORMANT`, when the capability gate of
    `Emulated` below passes. A procedure: never proof-checked, never refused under
    `verify_compute`.
  - `Emulated`: needs the symbols `cusolverDnSetMathMode` and `cusolverDnSetEmulationStrategy`
    (plus the mantissa-control pair when `precision` is set), loaded `cusolverGetVersion >= 12200`
    and the vendor-documented CC ≥ 8.0 for `f64`/`c64`; loaded version ≥ `12007` and the
    vendor-documented CC `10.0 | 10.3` for `f32`/`c32` (no runtime query exists). **Declined when
    `verify_compute == true`**: cuSOLVER has neither a capability bit nor a readback pointer
    (R1-Q5). A fixed mantissa count is accepted and set, with no way to read it back.
- **`CusolverHandle` gets a `Mutex<()>`**, mirroring `CublasHandle`: the math mode, the strategy
  and the mantissa controls are per-handle state and `*_bufferSize` depends on them. One
  `cusolver_wrap::with_compute_scope` spans save → set → `*_bufferSize` → `XWorkspace` → compute
  → restore. The `linalg/` builder twins are not touched (ADR-0013 parity).
- **`XWorkspace` is independent of `workspace_policy` and `workspace_oom`**: `*_bufferSize` is the
  mandatory LAPACK work buffer, not a tuning budget. It is allocated per call, as today. A policy
  is never refused because a factorization's work buffer is large.
- **`xsygvd`** (CUDA 13.2+): runtime symbol probe + `RSTSR_CUDA_GATE` + legacy fallback, the
  `xsytrf`/`sytrf` pattern, for 64-bit dimensions and parity with `xsyevd`.
- `linalg/doc.md` states the gate and the caveats as rules, not as a recommendation: `Performant`
  is a request the vendor may answer with native arithmetic; `Emulated` is unobservable on
  cuSOLVER; which routines engage on a given toolkit is visible only by experiment.

## D4 — cuTENSOR: API (R2-Q4, R2-Q8)

- **Removed**: `CudaRuntimeFlags::cutensor_compute_32f`, `CudaRuntimeFlags::cutensor_compute_64f`,
  `CutensorCompute32F`, `CutensorCompute64F`, `CutensorComputeMode` (crate unpublished). The
  low-level `cutensor_wrap::compute_desc::desc_*` stay.
- `einsum` / `tensordot` resolve `compute_fallback` for the **output** type, with the GEMM
  exhaustion contract; a rule that does not fit advances silently.

| policy | `f32` | `c32` | `f64` / `c64` | `f16` / `bf16` |
|---|---|---|---|---|
| `Effective`, `Pedantic` | `32F` | `32F` | `64F` | `32F` (what the code calls strict today: the only descriptor the vendor lists for 16-bit storage) |
| `Reduced(Tf32)` | `TF32` | `TF32` | does not fit | does not fit |
| `Reduced(Fp16)` / `Reduced(Bf16)` | `16F` / `16BF` | **does not fit** (the vendor's table has no `16F`/`16BF` row for complex inputs) | does not fit | does not fit |
| `Reduced(Acc16F)` | does not fit | does not fit | does not fit | `16F` on an `f16` output; `16BF` on a `bf16` output (a 16-bit product with no wider accumulation) |
| `Performant` | **does not fit** ("cuTENSOR has no performant strategy; spell `[Emulated, Effective]`") | same | same | same |
| `Emulated` | **does not fit** (no descriptor that provably preserves `f32` accuracy) | does not fit | `8XINT8` | does not fit |

The table is the vendor's own support table ([`cutensor.h`], the "Supported Combination" tables of
`cutensorCreateContraction` and `cutensorCreateContractionMax`): `TF32`, `3XTF32`, `4X16F`,
`9X16BF` and `32F` for `f32`/`c32` inputs; `64F`, `32F`, `8XINT8` for `f64`/`c64`; `16F`/`16BF`
and `32F` for 16-bit storage. Nothing outside that table is mapped.

- `Emulated` on cuTENSOR: `precision` must be `None` (cuTENSOR has no fixed mantissa control) and
  `verify_compute` must be `false` (no readback); **the proof is the plan**: an `8XINT8` plan is
  kept only if `CUTENSOR_PLAN_REQUIRED_WORKSPACE > 0` (a native plan uses zero), else the rule
  declines with the reason "cuTENSOR fell back to native `64F` at this workspace cap" and the list
  advances.
- `9X16BF` and `4X16F` are **not mapped from the vocabulary**: they succeed with status 0 and
  execute TF32 on hardware without the feature (finding 6). `TF32x3` and `32F`-for-`f64` are
  reachable through the low-level descriptors only.
- "Emulate if possible, otherwise native" is spelled `[Emulated, Effective]` by the user.

## D5 — cuTENSOR: workspace (R2-Q5)

- **Removed**: `CudaRuntimeFlags::cutensor_workspace_bytes`, `DEFAULT_CUTENSOR_WORKSPACE_BYTES`.
- cuTENSOR follows the existing `workspace_policy` (default `Auto { cap: 512 MiB }`, the ceiling
  GEMM already uses) and `workspace_oom`.
- `cutensor_workspace_slot` becomes a lazy, grow-only, resettable
  `Mutex<Option<Arc<CudaBuffer<u8>>>>` on `CudaStreamObj` — a separate physical buffer from GEMM's,
  so non-`einsum` users allocate nothing. Plans are created with `workspace_limit =
  cap_bytes()`; the slot grows only to `CUTENSOR_PLAN_REQUIRED_WORKSPACE`.
- The plan cache key includes `cap_bytes()` (as the cuBLASLt cache already does).
- New accessors mirroring GEMM: `CudaStream::cutensor_workspace_bytes()`,
  `release_cutensor_workspace()`, `release_cutensor_workspace_f()`. `cutensor_wrap::one_shot` reads
  `workspace_policy.cap_bytes()`.

## D6 — Calibration facts to document, no knobs (R2-Q6)

- Upstream advisory: cuBLAS ≤ 13.10 (except 13.8.2) may give incorrect results for FP64 emulation
  + `FIXED` mantissa control + `Complex<f64>`. `c64` + fixed bits is **not** blocked (accurate on
  13.8 and 13.10 in this probe).
- `NaN`/`Inf` operands make emulated GEMM fall back internally and write `bits = -1`, which
  `verify_compute` reports as a failure. No special-values knob is exposed.

## D7 — `compute_capabilities()` (R1-Q10, R2-Q7)

- Pure host/symbol query; no GPU launch, no allocation; built from the **shared gate helpers**.
- Families by **control surface**:

| family | control surface | proof of engagement |
|---|---|---|
| `Gemm` | per-call descriptor (cuBLASLt) or compute type (`cublasGemmEx`) + handle | capability bit (Lt); `f64`/`c64` readback |
| `Blas3` | handle math mode only | `f64`/`c64` readback; none on `f32`/`c32` |
| `Cusolver` | handle math mode (cuSOLVER's own) | none |
| `Cutensor` | per-contraction compute descriptor | non-zero plan workspace |

```rust
#[non_exhaustive]
pub enum ComputeOpFamily { Gemm, Blas3, Cusolver, Cutensor }

#[non_exhaustive]
pub struct CapabilityEntry {
    pub op: ComputeOpFamily,
    pub output: OutputType,
    pub policy: ComputePolicy,
    /// The rule admits the call: it would not be refused for capability reasons.
    /// Not a promise that emulation engages, nor that the call is faster.
    pub resolvable: bool,
    pub note: &'static str,
}

#[non_exhaustive]
pub struct ComputeCapabilities {
    pub device_name: String,
    pub compute_capability: (i32, i32),
    pub cublas_version: Option<i32>,
    pub cublaslt_version: Option<usize>,
    pub cusolver_version: Option<i32>,
    pub cutensor_version: Option<usize>,
    pub entries: Vec<CapabilityEntry>,
}
```

- `DeviceCuda::compute_capabilities()` and `_f`; `supports(op, output, policy) -> bool`;
- `entry(op, output, policy) -> Option<&CapabilityEntry>`; a table `Display`.
- The report gives the family, never the routine. **No** per-routine `resolve_*` methods.
- `CudaRuntimeFlags::trace_linalg: bool` (default `false`), one stderr line per linalg driver
  attempt, matching `trace_matmul`.

## D8 — Implementation steps (R1-Q2; each compiles and is green alone)

| step | content |
|---|---|
| 1 | `compute_mode.rs`: arithmetic/procedure docstrings, `ComputeOpFamily`, the shared `Blas3` gate helper (extracted from the GEMM classic gate), `Reduced(Tf32)` for `C32` in GEMM; `trsm.rs` wired; `Pedantic` no-op documented |
| 2 | `cusolver_wrap`: `Mutex` on the handle, `with_compute_scope`, symbol probes (`SetMathMode`, `SetEmulationStrategy`, mantissa pair, `cusolverGetVersion`), the uniform cuSOLVER gate; behaviour-preserving under `[Effective]` |
| 3 | the eight `X` drivers and legacy `orgqr`/`sygvd`/`sytrf` wired; `xsygvd` route with symbol probe + gate + fallback; `trace_linalg`; composite entries resolved per driver call |
| 4 | cuTENSOR: remove the standalone knobs, `compute_fallback` resolution with the plan-workspace proof, `workspace_policy` + grow-only slot, plan-cache key, accessors |
| 5 | `compute_capabilities()`; `pinv`/`matrix_power` policy tests; hardware policy tests for `trsm` and cuSOLVER; the four `doc.md` files; ADR-0017 + symlink; ADR-0013 note; skill update |

## D9 — Documentation (R1-Q1, R2-Q9)

- `linalg/doc.md`: a full compute-policy section — the vocabulary and the arithmetic/procedure
  split, the `Blas3` table, the uniform cuSOLVER gate, per-driver-call resolution, work-buffer
  independence, the `verify_compute` matrix, `trace_linalg`, and "what the rule does not promise".
- `einsum/doc.md`: rewritten compute-mode and workspace sections for D4 and D5.
- `cusolver_wrap/doc.md`: the stale "does not use X API / no math mode" note replaced;
  `matmul/doc.md`: `c32` TF32, the calibration facts, `compute_capabilities()`.
- ADR-0017 (`rstsr-agents/adr/adr-0017-cuda-linalg-cutensor-compute-policy.md` **and** its
  `book/dev/adr/adr-0017-cuda-linalg-cutensor-compute-policy.mdx` symlink): the vocabulary, the
  split, R-a to R-e with the HIP backend as the stated reason, the family table, the `XWorkspace`
  separation. Forward note in ADR-0013; the stale `trsm` claim corrected there and in
  `rstsr-agents/skills/cuda-linalg-translation/SKILL.md`.

## D10 — Confirmation and working mode (2026-12-14)

- The shared understanding (rules, D2–D7) was put to the user after round 2 and **confirmed**:
  "At least for my first look it good. You can record them in trajectory directory."
- **A — accepted.** `Reduced(Acc16F)` on cuTENSOR maps to the 16-bit descriptor (`16F` for an
  `f16` output, `16BF` for a `bf16` output); the only mapping taken from the vendor's table without
  a probe of its own.
- **B — accepted.** The upstream cuBLAS `c64` fixed-mantissa advisory is a documentation note
  only; no version check in code.
- **Working mode for the implementation** (user's instruction): the main session separates the
  steps and **tracks and reviews a subagent per step**; the implementation subagents run on model
  `glm-5.3-flash`. **Auto git commit is allowed in `rstsr` on the new branch created from
  `main`** (`261214/cuda-linalg-compute-policy`); this is the explicit instruction D1 asked for.
  Nothing is pushed.

## Open until the implementation reaches them (not blocking)

- Exact Rust names inside `cusolver_wrap` and the `xsygvd` symbol table.
- The wording of the `Display` table of `ComputeCapabilities`.
- Whether `Xsytrs`/`Xgesvd` get a note in `linalg/doc.md` naming them as routines measured
  *slower* under `EAGER` on one card (they will be cited as illustrations, labelled with the
  card, never as a rule).
- `D8` is refined into the subagent step list of `IMPLEMENTATION-LOG.md` (one row per dispatched
  step: prompt, result, review verdict, commit).


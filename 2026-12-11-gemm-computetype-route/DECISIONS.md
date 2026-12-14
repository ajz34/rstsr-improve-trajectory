# Decisions — GEMM compute-policy routing

Date: 2026-12-13. Agent-authored transcription of the user's answers in grilling rounds 1–3
(`GRILL-R1-QUESTIONS.md`, `GRILL-R2-QUESTIONS.md`, `GRILL-R3-QUESTIONS.md`). The authoritative source
is the user's answers; this file exists so implementation can proceed from one list.

Evidence behind these decisions: `probe/RESULTS.md` (cuBLASLt emulation measurement),
`survey/flags-impact.md` (impact inventory), `DISCUSSION-UNDERSTANDING.md` (model and rationale).

## D1 — Venue and staging

- Implement in `rstsr/crates-device/rstsr-cuda` on branch `261213/gemm-compute-policy`.
- **No commits in `rstsr` until the user explicitly instructs it.** This directory keeps the design
  record and the measurements.
- Four steps, each compiling and green on its own:
  1. vocabulary, resolution, flags, per-call entries, **and** deletion of the type-level mode
     machinery — behaviour-preserving, because the built-in `[Effective]` reproduces today's
     `Default` for every output type;
  2. workspace policy;
  3. runtime capability detection, the compute scope, the verification tier, resolve/trace;
  4. tests, documentation, ADR.

## D2 — Vocabulary and naming

- Module `rstsr_cuda::compute_mode` (crate root and prelude re-export).
- `ComputeMode` (`#[non_exhaustive]`) is the value a rule and a per-call entry carry:
  `{ policy: ComputePolicy, precision: Option<FixedMantissaBits> }`. `route` is deliberately absent
  in v1; `matmul_drivers` stays the route control, and a field can be added later without changing a
  signature.
- `ComputeRule { output: OutputType, mode: ComputeMode }`.
- `OutputType { F32, F64, C32, C64, F16, BF16 }` — a crate-local runtime tag, because rstsr has no
  runtime dtype enum. A rule naming an integer output type is a configuration error.
- Helpers `ComputeRule::for_all(mode)` and `ComputeRule::for_types([..], mode)`, so users need not
  hand-write six rows and no implicit inheritance sneaks in.
- Policy names: `Effective`, `Performant`, `Pedantic`, `Reduced(Reduction)`, `Emulated`.
- `Reduction` (`#[non_exhaustive]`): `Tf32`, `Fp16`, `Bf16` (input down-conversion, `f32` outputs
  only) and `Acc16F` (16-bit accumulation, `f16`/`bf16` outputs only). Applicability is documented;
  the resolver treats a mismatch as "does not fit"; a future vendor reduction that does not fit the
  payload becomes a new `ComputePolicy` variant.

## D3 — Resolution

- `entries(T)` = rules whose output storage type **exactly** matches `T`.
- Empty → the built-in `[Effective]` for every supported output type.
- Non-empty → try in order; the first rule an enabled implementation can honour wins; **if none
  fits, fail** (D9). `Effective` is never implicitly appended.
- No implicit `f32` → `c32` or `f64` → `c64` inheritance. Output-type keying governs mixed-storage
  triples (`f16 @ f16 -> f32` reads the `f32` rules).
- A rule that does not fit advances **silently**; there are **no warnings anywhere** — the trace and
  the resolve entry are the observability mechanism.
- A per-call list **replaces** the device rules for that call's output type and obeys the same
  exhaustion rule.

## D4 — Control mapping

| policy | controls |
|---|---|
| `Effective` | touch nothing (environment-sensitive, documented as such) |
| `Performant` | emulated compute type + strategy `PERFORMANT`, set explicitly so an environment variable cannot override a per-device policy; take the heuristic's first algorithm; a non-emulation algorithm is acceptable |
| `Emulated` | emulated compute type + `EAGER` descriptor/strategy; the emulation capability bit on the selected algorithm is **required**, otherwise the rule does not fit |
| `Pedantic` | `*_PEDANTIC` compute type, no emulation math mode, no descriptor |
| `Reduced(..)` | the corresponding fast compute type / accumulation width, no emulation controls |

Measured constraints behind the table: a plain compute type never yields an emulation-capable
algorithm; a plain compute type with an emulation descriptor is rejected
(`CUBLAS_STATUS_INVALID_VALUE`); the vendor strategy enum has no "disable" value, so never emulating
is expressed by not requesting an emulated compute type; an eager descriptor narrows the heuristic to
emulation-only algorithms, which is what makes the capability check meaningful.

## D5 — Precision

- `precision: Option<FixedMantissaBits>` (a newtype over `u32`) in `ComputeMode`.
- `None` → vendor **dynamic** control; measured 61 retained bits for real `f64`, 62 for complex.
- `Some(n)` → **fixed** control with `n` retained bits; under `verify_compute`, assert the readback
  equals `n` (measured exact for 40, 55 and 8).
- Valid **only** with `Emulated`; any other combination is a configuration error at resolution, never
  silently ignored.
- A rule carrying precision on an `f32` output does not fit (BF16x9 has no mantissa control).
- The mantissa bit offset is not exposed in v1.
- Documented as *retained mantissa bits*, not significant bits; without `verify_compute` the count is
  a request, not a guarantee. Document that a low fixed count is not a speed knob (8 bits measured at
  97.6 ms and 1.4e-2 relative error, against 3.4 ms and 1.5e-15 at 55 bits).

## D6 — Which output types get `Emulated`

- `f64`, `c64` and `f32` (BF16x9) in v1; no cargo feature gate.
- `f32` is production-checked only: the capability bit is the only enforcement, and there is **no**
  verification-tier evidence for BF16x9. A test asserts that on this GPU (CC 12.0) the `f32` emulated
  rule reports "does not fit".

## D7 — Workspace

- `WorkspacePolicy { Auto { cap }, Fixed(bytes), None }`, default `Auto { cap: 512 MiB }`;
  `WorkspaceOom { Fail (default), Shrink { floor, steps } }`; automatic shrink stays opt-in.
- The cap is a ceiling, not an allocation: one per-stream, grow-only, **resettable** buffer; growth and
  release are ordered against in-flight work; the cuBLASLt heuristic cache key includes the cap.
- Two-tier heuristic query: 32 MiB first (so non-emulated products are unchanged), then the cap only
  when nothing fits or the chosen algorithm lacks the emulation capability bit. Measurement confirms
  the first tier never yields an emulation-capable algorithm, so an emulated rule always takes the
  second query.
- **The sample-estimate sizing path is deleted.** On the classic/`GemmEx` route an emulated policy
  gives the handle the whole cap; non-emulated policies get the same modest 32 MiB buffer the
  cuBLASLt route uses, instead of today's nothing. The trace records which sizing was used, and
  `doc.md` states the reservation plainly.
- OOM retry applies only to our own `cudaMalloc` failure, never to cuBLAS's internal allocation or to
  device-side failures.
- User-facing utilities: a requirement query, a policy setter, and a release.

## D8 — Verification and observability

- `CudaRuntimeFlags::verify_compute: bool` — opt-in, one synchronization per call, the same trade the
  crate already accepts for `linalg_check_info`.
- `DeviceCuda::resolve_matmul(...)` returns a `MatMulResolution` **without launching**:
  `{ triple, output, rule_index, policy, precision, driver, workspace_bytes, workspace_sizing,
  verdict, verified }`.
- `trace_matmul` prints one line per attempt (the syrk attempt and each driver), extended with the
  rule, policy, precision and workspace; `verified=` appears only under `verify_compute`.
- Production enforcement: emulation capability bit, eager descriptor, in-crate symbol probe, loaded
  library version, compute capability.
- Verification: the mantissa readback is pre-initialized with a sentinel and "unchanged" means
  "emulation did not run" (the documented `-1` was never observed).

## D9 — Failure modes

- Exhausting a declared vector is an **explicit failure**: the `_f` entries return an `Err`, and the
  infallible entries panic with the same text, as they already do for any other failure. No warnings.
- The failure message contains the full triple, the output type the rules were keyed on, every rule
  tried with its reason, and the knob that would change the outcome (`matmul_drivers`, workspace
  policy/cap). It is built from the existing error machinery; no new error variants.
- Configuration errors fail at resolution and name the offending field: a rule naming an integer
  output type, precision on a non-emulated policy.

## D10 — `?syrk` and route fallback

- `?syrk` exists only inside matmul. It is attempted only when it can honour the rule — today
  `Effective` and `Pedantic` — and otherwise the gemm chain runs; if no route fits, the failure is
  D9's.
- `matmul_use_syrk` still decides whether the form is considered at all.
- Route fallback stays internal and never changes the numeric policy; `matmul_drivers` remains the
  orthogonal expert route control.

## D11 — API surface

- Delete: the `CudaMatMulMode` trait, the `WithMode` type parameter and builder, the free function
  `matmul_with_mode_f`, the `ComputeType32F` / `ComputeType64F` / `ComputeType16F` enums, the unsafe
  mode re-typing in `plan()`, the `CudaMatMulMode` bounds leaking into `pinv` / `matrix_power` /
  `ref_impl_blas`, and `DeviceCuda::compute_type_32f()`. `pinv` calls `rt::matmul`.
- Keep: the pending-output builder shape (`out::<TC>()`), because `rt::matmul` infers the output dtype
  from `Mul` and cases like `f16` operands into an `f32` output must name the output type.
- Per-call entries take a runtime mode: `matmul_with_policy(&b, mode)` and
  `matmul_with_policies(&b, [mode, ..])`, both completed by `out::<TC>()`; the list replaces the
  device rules for that call.

## D12 — Flags migration

- Remove `compute_type_32f`, `compute_type_64f`, `compute_type_16f` and `fixedpoint_mantissa_bits`
  outright — no deprecated shims.
- Add `compute_fallback: Vec<ComputeRule>`, the workspace policy and OOM policy, and `verify_compute`.
- `CudaRuntimeFlags` becomes `Clone` rather than `Copy`: 4 sites in `src/`, one doctest and three test
  files (see `survey/flags-impact.md`). The process-global static keeps a const-constructible empty
  vector; `PartialEq`, `Eq` and `Debug` are retained (`same_device` compares flags; `DeviceCuda`
  derives `Clone, Debug`).

## D13 — Extension path

- Resolution lives in the shared `compute_mode` module and reads `CudaRuntimeFlags::compute_fallback`.
- An operation that cannot honour a policy reports "unsupported" so the vector advances; exhaustion
  behaves as in D9.
- **No per-op policy entries** (no `trsm_by_policy` and friends); other operations take the policy
  from the default or device flags.
- Matmul keeps its per-call entries, so a composite entry such as `pinv` follows the device policy for
  its internal products.

## D14 — Definition of done

1. GPU-free unit tests of resolution semantics: empty vector → built-in; configured but none fits →
   error naming the full triple; per-call list replaces device rules; no implicit inheritance.
2. GPU tests per policy × output-type row.
3. A verification-tier test that emulated `f64` actually engaged on this machine (readback positive,
   sentinel changed).
4. A two-sided accuracy band (native ≈1e-15, emulated ≳1e-12 on a fixed shape) so a silent native
   fallback fails.
5. A syrk regression: policies that change the arithmetic decline the `?syrk` form.

## D15 — Documentation deliverables

- An ADR under `rstsr/rstsr-agents/adr/` **with** its `book/dev/adr/adr-NNNN-*.mdx` symlink in the
  same change.
- A README in this trajectory directory carrying the probe numbers.
- `src/matmul/doc.md` gains a configuration section for these policies: rules and ordering,
  exhaustion, workspace reservation, the mixed-storage trap, and the per-call entries.

## Not decided here (implementation latitude)

- Internal placement of the two-tier query, the compute scope around the call, and the cap-keyed
  heuristic cache.
- Exact spellings beyond those fixed above: constructor helpers on `ComputeMode`, whether `OutputType`
  is `#[non_exhaustive]`, and the final error-message wording.
- Whether `compute_mode` re-exports the workspace policy types or keeps them in `stream`/`flags`.

## Where the implementation deviates

Two points of this list are narrower or different in the shipped code; both are recorded, with the
reason, in [`DECISIONS-ADDENDUM.md`](DECISIONS-ADDENDUM.md). This file itself is left as the
transcription of the answers.

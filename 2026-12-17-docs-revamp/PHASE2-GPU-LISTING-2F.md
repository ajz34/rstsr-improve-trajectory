# Phase 2 GPU listing 2F: compute-policy anchors

Worker `phase2-gpu-writer/w-2f-listing` (subagent), 2026-12-19. Repo `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp`, HEAD `527386d5`.
Host: AMD HIP (MSI; AMD Radeon RX 9070, gfx1201). NVIDIA offline; CUDA is compile-only.
Listing: `book/listings/gpu-current/tests/gpu_compute_policy.rs` (553 lines, untracked). Report: this file.
Only these two files were written; no `.mdx`, crate source, `Cargo.toml`, `smoke.rs`, commit, or push. `smoke.rs` remains broken (`to_vec` on 2-D) and untouched; `gpu_streams_events.rs` belongs to another worker.

## 1. Commands and evidence

Run from `book/listings/gpu-current`; every cargo test invocation passed `--test-threads=1`.

```
RUSTUP_TOOLCHAIN=stable cargo test --features hip --test gpu_compute_policy -- --nocapture --test-threads=1
test result: ok. 10 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.46s
```

10 tests = 8 backend-neutral + 2 HIP-only (`policy_ordered_fallback_hip_01`, `policy_exhaustion_hip_01`). 11 anchors = 1 file-level alias anchor + 10 test anchors (8 to 11 allowed). All runtime assertions below were verified by this run. All 10 `// output:` blocks were machine-checked as contiguous substrings of this run's stdout; anchor 4's four stderr trace lines were checked against stderr.

```
RUSTUP_TOOLCHAIN=stable CUDARC_CUDA_VERSION=12060 cargo test --features cuda --test gpu_compute_policy --no-run
    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.01s
  Executable tests/gpu_compute_policy.rs (target/debug/build/gpu-current/d8a2cd05ac7b1e29/out/gpu_compute_policy-d8a2cd05ac7b1e29)
```

CUDA is compile-only (exit 0): the 8 backend-neutral tests compile; the 2 HIP-only tests are `cfg`-excluded. No-feature compile `RUSTUP_TOOLCHAIN=stable cargo test --test gpu_compute_policy --no-run` also exits 0 (`Finished` 0.04s).
Formatting: `RUSTUP_TOOLCHAIN=nightly rustfmt --edition 2021 --config wrap_comments=false --check tests/gpu_compute_policy.rs` is clean (nightly is the repo-pinned toolchain, so `rustfmt.toml` applies; `wrap_comments=false` keeps the long `// output:` lines on one line). The file is ASCII-only, has no en/em dashes, and contains no local, trajectory, or scratch paths.

## 2. Anchors: what each establishes and its executed stdout

Each snippet is self-contained (imports inside the anchor, no helpers outside anchors) and assumes the alias anchor's `gpu`/`Dev` names. Output follows the assertions; `// output:` comments are byte-identical to executed stdout.

### 1. `policy_backend_alias` (file level, no runtime output)

`gpu` and `Dev` alias the CUDA or HIP module/device per feature. Backend-neutral.

```
#[cfg(feature = "cuda")]
use rstsr::prelude::rt::cuda as gpu;
#[cfg(feature = "cuda")]
type Dev = rstsr::prelude::rt::cuda::DeviceCuda;
#[cfg(feature = "hip")]
use rstsr::prelude::rt::hip as gpu;
#[cfg(feature = "hip")]
type Dev = rstsr::prelude::rt::hip::DeviceHip;
```

### 2. `policy_vocabulary_01` (test `policy_vocabulary_01`; backend-neutral)

Display forms of five `ComputeMode` values, `FixedMantissaBits::new(40).bits()`, the exact `ComputePolicy::ALL` order, and `ComputeRule::new`/`for_types`/`for_all` (six output types in `OutputType::ALL` order). `ComputeRule` has no Display; the listing renders `output -> mode` from its public fields.

```
effective: Effective
pedantic: Pedantic
reduced: Reduced(Tf32)
emulated: Emulated
emulated_fixed: Emulated prec=fixed(40)
ComputePolicy::ALL: Effective, Pedantic, Performant, Reduced(Tf32), Reduced(Fp16), Reduced(Bf16), Reduced(Acc16F), Emulated
rule new: f64 -> Emulated prec=fixed(40)
rule for_types: f32 -> Emulated, c64 -> Emulated
rule for_all: f32 -> Pedantic, f64 -> Pedantic, c32 -> Pedantic, c64 -> Pedantic, f16 -> Pedantic, bf16 -> Pedantic
```

### 3. `policy_default_builtin_01` (test `policy_default_builtin_01`; backend-neutral)

Empty `compute_fallback` uses the built-in `[Effective]` rule (`rule_index` is `None`), policy is `Effective`, and resolution traces without launching. The printed route `cublasLt` and `0 B, none` are host-specific; only the built-in prefix and `ran` form are asserted.

```
rule_index: None
policy: Effective
[rstsr-hip matmul] f32 x f32 -> f32 2x2x2 batch 1 built-in Effective cublasLt: ran (ws 0 B, none)
```

### 4. `policy_ordered_fallback_hip_01` (test same; HIP-only)

Requested as `policy_ordered_fallback_01`; renamed and gated `#[cfg(feature = "hip")]` because Emulated's decline is a HIP fact and this outcome is not asserted on CUDA. A first Emulated rule is declined (Emulated-only device resolves `Declined`, `rule_index = Some(0)`); a second Effective rule wins (`rule_index = Some(1)`); the real call returns the exact product; `trace_matmul = true` prints one line per attempt to stderr. The page must reference the `_hip` name.

```
winning rule_index: Some(1)
winning policy: Effective
[rstsr-hip matmul] f32 x f32 -> f32 2x2x2 batch 1 rule#1 Effective cublasLt: ran (ws 0 B, none)
```

Executed stderr from the call (shown in the listing as a labeled `// stderr trace` comment, not inside `// output:`; the declines are asserted through the Emulated-only resolution, not by parsing these lines):

```
[rstsr-hip matmul] f32 x f32 -> f32 2x2x2 batch 1 rule#0 Emulated cublasLt: declined (cannot serve: hipBLASLt has no floating-point emulation controls)
[rstsr-hip matmul] f32 x f32 -> f32 2x2x2 batch 1 rule#0 Emulated cublasEx: declined (cannot serve: hipBLAS has no floating-point emulation controls)
[rstsr-hip matmul] f32 x f32 -> f32 2x2x2 batch 1 rule#0 Emulated cublas: declined (cannot serve: hipBLAS has no floating-point emulation controls)
[rstsr-hip matmul] f32 x f32 -> f32 2x2x2 batch 1 rule#1 Effective cublasLt: ran (ws 0 B, none)
```

### 5. `policy_exhaustion_hip_01` (test same; HIP-only)

An Emulated-only f32 list is not backfilled with Effective. Resolution declines with `rule_index = Some(0)`, `policy = Emulated`, `driver = None`, and the exact message; the call returns `RSTSRError::UnImplemented` with the same message. The listing matches the variant from the `Debug` wrapper and the full message as the payload tail; it does not print the raw error (which carries an absolute `file:line` prefix).

```
variant: UnImplemented
message: hip matmul: no route can serve f32 x f32 -> f32 (2x2 @ 2x2, batch 1); output type f32; tried: rule#0 Emulated: cublasLt: cannot serve: hipBLASLt has no floating-point emulation controls; cublasEx: cannot serve: hipBLAS has no floating-point emulation controls; cublas: cannot serve: hipBLAS has no floating-point emulation controls; matmul_drivers MatMulDrivers(cublasLt|cublasEx|cublas|tiled|naive); workspace_policy Auto { cap: 536870912 }; append a rule that accepts another arithmetic (such as ComputePolicy::Effective) to `compute_fallback`, or pass one in the per-call policy list
```

### 6. `policy_per_call_01` (test same; backend-neutral)

A bare `ComputePolicy` converts for `matmul_with_policy`; `matmul_with_policies` takes an ordered list where `emulated_fixed(55)` does not fit f32 and the second mode runs; `out::<f32>()` completes allocating entries; results are the exact 2x2 product; per-call overrides leave the device rule (`Some(0)`, `Reduced(Tf32)`) unchanged before, after, and for the next plain call. The route serving `Reduced(Tf32)` (tiled on this HIP host) is not asserted.

```
per-call result: [19.0, 22.0, 43.0, 50.0]
device rule before: rule_index=Some(0), policy=Reduced(Tf32)
device rule after: rule_index=Some(0), policy=Reduced(Tf32)
```

### 7. `policy_config_error_01` (test same; backend-neutral)

`precision` on a non-Emulated mode is an `InvalidValue` error at resolution; a non-Effective per-call policy for an `i32` output is an `InvalidValue` error. The precision message includes the assertion macro's trailing failed condition (` : self.policy == ComputePolicy::Emulated`); raw error Debug text has a `file:line` prefix that the listing strips before comparing/printing.

```
precision error: hip compute_mode: `precision` (fixed(40)) is valid only with ComputePolicy::Emulated, got policy Pedantic : self.policy == ComputePolicy::Emulated
integer error: hip compute_mode: `output` type `i32` is an integer or non-floating type and cannot use policy Pedantic
```

### 8. `policy_capabilities_01` (test same; backend-neutral)

`compute_capabilities()` covers every `(op, output, policy)` triple (4 x 6 x 8 = 192 entries); `supports(Gemm, F32, Effective)` is true; the Gemm/F32/Effective entry has `resolvable = true`, a non-empty note, and matching fields. Hardware, version, and note strings are host/toolkit-specific and asserted only for non-emptiness/shape; the output block records this host.

```
device_name: AMD Radeon RX 9070
device_arch: gfx1201
compute_capability: (12, 0)
cublas_version: Some(30800)
cublaslt_version: Some(100500)
cusolver_version: None
cusolver_available: true
cutensor_version: None
gemm/f32/Effective: resolvable=true, note=served by the hipBLASLt driver with the plan's compute descriptor
entries: 192
```

### 9. `policy_workspace_01` (test same; backend-neutral)

Default policy is `Auto { cap: 512 MiB }`; resolution reports the route requirement without changing cached `gemm_workspace_bytes()`; `Auto`, `Fixed(64 MiB)`, and `None` are reflected in resolved policy and sizing (`Modest | Cap | None`, `Fixed | None`, `None`); bytes match `gemm_workspace_requirement`; `Auto` stays within 512 MiB, `Fixed` within 64 MiB, `None` reports 0 bytes and `None` sizing. On this HIP host the f32 1024^3 Effective cases report 0 bytes / `none`; a listing comment says so. The policy change is visible in resolved policy/sizing, not in a nonzero byte count here.

```
gemm_workspace_bytes before resolution: 0
auto (Auto { cap: 536870912 }): 0 bytes, none
fixed (Fixed(67108864)): 0 bytes, none
none (None): 0 bytes, none
gemm_workspace_bytes after resolution: 0
```

### 10. `policy_verify_01` (test same; backend-neutral)

`verify_compute = true` is accepted; an Effective call succeeds with the exact product; resolution reports `verified = None` and the trace has no `verified=` suffix because resolution never launches. No positive retained-mantissa readback is demonstrated on this host (Emulated is refused; no fixed-point emulation route).

```
verify_compute: true
policy: Effective
verified: None
[rstsr-hip matmul] f32 x f32 -> f32 2x2x2 batch 1 built-in Effective cublasLt: ran (ws 0 B, none)
```

### 11. `policy_trace_01` (test same; backend-neutral)

Exact `trace_line` format for the built-in Effective rule and for rule 0 (`Reduced(Tf32)`), with backend prefix from the enabled feature. Both devices force `MatMulDrivers::TILED` for a deterministic trace, so the printed `tiled` route is forced, not default routing.

```
[rstsr-hip matmul] f32 x f32 -> f32 4x8x4 batch 1 built-in Effective tiled: ran (ws 0 B, none)
[rstsr-hip matmul] f32 x f32 -> f32 4x8x4 batch 1 rule#0 Reduced(Tf32) tiled: ran (ws 0 B, none)
```

## 3. Source facts relied on that are not in the fact pack

Paths relative to the repo; `C/src/...` is `crates-device/rstsr-cuda/src/...`.

1. **Refusal reasons gain `cannot serve: `.** `Refusal::Cannot(what)` renders `cannot serve: {what}` (`C/src/matmul/drivers/mod.rs:97-101`); decline traces and the exhaustion `tried` list render through it (`:798-800`). The fact pack lists inner reason strings; full text is `cannot serve: <inner reason>`.
2. **Error payloads have a location prefix; assert macros append the condition.** Macros prefix `file:line: Error::Variant : ` (`rstsr-common/src/error.rs:183-209`, `:303-339`); `rstsr_assert!` additionally appends ` : <condition>` (`:196-208`). Observed prefixes include `.../compute_mode.rs:475` and `.../matmul/drivers/mod.rs:972`. Raw error output contains absolute repo paths, so the listing matches variant wrapper and message tail and prints only the clean message.
3. **`Error.inner` is public; facade does not export `RSTSRError`.** `Error { pub inner, ... }` (`rstsr-common/src/error.rs:71-75`); `rstsr` prelude re-exports only `rt::{Error, Result}` (`rstsr/src/prelude.rs:272`). The listing checks the variant via `format!("{:?}", err.inner)` prefixes (`UnImplemented("`, `InvalidValue("`).
4. **GPU scalar readback uses `get_index`, not `[]`.** `TensorAny::get_index` works on any device (`rstsr-core/src/tensor/indexing.rs:675-677`); `Index` requires host `Raw = Vec<T>` (`:691-696`). Results are read with `get_index([i, j])`.
5. **Forced-route and Debug spellings.** `MatMulDrivers::TILED` is public (`C/src/matmul/flags.rs:26-31`); its Debug prints `MatMulDrivers(cublasLt|cublasEx|cublas|tiled|naive)` (`:95-103`); `WorkspacePolicy` Debug prints `Auto { cap: 536870912 }` (`C/src/compute_mode.rs:546-552`). `trace_line` takes `(m, k, n, batch)` and uses `BACKEND_LOWER` (`:794-822`, `:811-813`).
6. **`ComputeRule` has no Display.** `FixedMantissaBits::new`/`bits` at `C/src/compute_mode.rs:399-409`; `ComputeRule` public fields at `:510-516`; the listing builds `"{output} -> {mode}"` from field Displays.
7. **Resolution never sets `verified`.** Field doc: "`None` otherwise or when not launched" (`C/src/compute_mode.rs:781-783`); trace appends `verified={bits}` only for `Some` (`:803-807`); resolve never launches (`C/src/matmul/drivers/mod.rs:1047-1048`) and sets `verified: None` on decline (`:1065`). Hence anchor 10 prints `verified: None` with no suffix.
8. **HIP Gemm/F32/Effective note.** `served by the hipBLASLt driver with the plan's compute descriptor` (`C/src/backend.rs:39`; CUDA twin `:93`); printed, only non-emptiness asserted.
9. **HIP workspace reporting.** HIP classic and GemmEx arms hard-code `(0, WorkspaceSizing::None)` (`C/src/matmul/drivers/cublas.rs:622-623`, `cublas_ex.rs:428-429`); HIP hipBLASLt passes the heuristic's `workspaceSize` (`cublas_lt.rs:461-476,633-662`). A probe of f32/f64 Effective products from 256^3 through 4096^3 across driver sets and `Auto`/`Fixed`/`None` returned 0 bytes / `none` on this host, including hipBLASLt. This is a host observation, not a claim that hipBLASLt never requests workspace.

## 4. What was not verified, and what the prose must not claim

- **CUDA runtime.** No NVIDIA run happened; CUDA evidence is `--no-run` compilation only. Do not state that any assertion, route, workspace byte count, capability string, or trace line here was observed on CUDA. Describe the two HIP-only anchors as HIP behavior, not cross-backend outcomes.
- **Nonzero workspace on HIP.** The anchor only observes 0 bytes / `none` for the probed f32 Effective cases. Do not generalize to "HIP never uses GEMM workspace", "resolution never allocates", or "CUDA and HIP report the same workspace"; do not claim it demonstrates a nonzero budget or an OOM/cap refusal.
- **Positive `verify_compute` engagement.** Anchor 10 runs Effective and reads back no mantissa count; a passing call proves route acceptance, not that a control was engaged. No fixed-point/BF16x9 emulation route ran (Emulated is refused on this HIP host; CUDA was not run). Do not claim verification succeeded or failed on a nonzero bit count.
- **`prec=` and `verified=` trace suffixes.** Neither appears in executed output (they need a running fixed-mantissa mode / a launched emulated route). If the prose shows them, cite the fact pack/source, not this listing.
- **Host-specific strings.** `AMD Radeon RX 9070`, `gfx1201`, `(12, 0)`, the four `Some(...)`/`None` version values, the entry note, `cublasLt` route names, and `0 B, none` are this-host observations. `compute_capability = (12, 0)` for `gfx1201` is reported raw and must not be generalized; `cusolver_version: None` with `cusolver_available: true` does not mean hipSOLVER is unavailable.
- **Error text.** Do not print raw `Debug`/`Display` of errors (absolute `file:line` prefix; the precision error also carries ` : self.policy == ComputePolicy::Emulated`). Keep the trailing condition when quoting the precision error, and keep `cannot serve: ` before each inner reason in `tried`. `UnImplemented` is the variant; the printed message is the cleaned payload.
- **Trace output.** Anchor 4's four per-attempt lines are stderr; only the final `rule#1` line appears in the stdout block. Anchor 11 forces `MatMulDrivers::TILED`; tiled is not the default route on this host (default f32 calls resolved to `cublasLt`).
- **Scope and accuracy.** Only GEMM resolution/launch and the capability report are exercised; Cusolver/Cutensor appear only as capability rows, so this listing is not evidence for linalg/cuTENSOR policy execution or HIP linalg refusals (use fact pack section 6.3). Only exact small integer products are asserted; no accuracy claim, and `emulated_fixed(55)` only shows "does not fit f32".
- **Broken smoke test.** `tests/smoke.rs` fails (`to_vec` on 2-D); delete it before committing the listing. No full-workspace listing test was run.

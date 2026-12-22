# Phase 2F fact pack — CUDA/HIP GEMM and linalg compute policy

Repo `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp`, HEAD `527386d5` (read-only scout).
Citations are `file:line` relative to the repo root. Prefixes: `C = crates-device/rstsr-cuda`,
`H = crates-device/rstsr-hip`, `R = rstsr`, `A = rstsr-agents/adr`.
ADRs: `A/adr-0016-cuda-gemm-compute-policy.md`, `A/adr-0017-cuda-linalg-cutensor-compute-policy.md`,
`A/adr-0018-cuda-hip-shared-source.md`.

---

## 1. Public API surface and user-facing paths

**Reachability.** `C/src/lib.rs:935` `pub mod compute_mode`; `:939-959` `cublas_wrap`, `cusolver_wrap`,
`device`, `flags`, `linalg`, `matmul`, `prelude`. `R/src/cuda.rs:11` `pub use rstsr_cuda::prelude;`
(feature `cuda`); `R/src/hip.rs:11` likewise for `rstsr_hip`. Prelude grouping: `C/src/prelude.rs:50-63`
exports the policy structs (`CapabilityEntry, ComputeCapabilities, ComputeMode, ComputeOpFamily,
ComputePolicy, ComputeRule, FixedMantissaBits, MatMulResolution, MatMulRoute, OutputType, Reduction,
ResolutionVerdict, WorkspaceOom, WorkspacePolicy, WorkspaceSizing`); `:61-63` `CudaRuntimeFlags`,
`GemmDriver, MatMulDrivers, MatMulUseSyrk, MatMulWithPolicy`; `:33` `TensorCudaMatMulAPI`; `:68-81`
HIP canonical aliases (`DeviceHip`, `HipRuntimeFlags`, `TensorHipMatMulAPI`). Facade flattening:
`R/src/prelude.rs:28-31,126-129,161-164` (`...::cuda`), `:210-220`, and `:241-259` re-export into `rt`.
User paths: `rstsr_cuda::compute_mode::*` / `rstsr_hip::compute_mode::*` (`H/src/lib.rs:42`),
`rstsr::cuda::prelude::*`, `rt::cuda::ComputePolicy` / `rt::hip::ComputePolicy`.
`DeviceHip` is the shared `DeviceCuda` struct aliased (`H/src/lib.rs:81-83`, `C/src/prelude.rs:71`).

**Vocabulary** (all `C/src/compute_mode.rs`). `ComputeMode` and `ComputeRule` are **structs**, not
enums (`:421-428`, `:510-516`).

- `OutputType` (`#[non_exhaustive]`): `F32, F64, C32, C64, F16, BF16` (`:44-59`); `ALL` (`:63`);
  `name()` (`:66-75`); `of_type<T>()` (`:78`); `of_type_f<T>()` (`:90-107`) errors on integer/bool
  (`:41-43`).
- `Reduction` (`#[non_exhaustive]`): `Tf32, Fp16, Bf16, Acc16F` (`:130-140`); applicability doc
  `:118-127` (`Tf32`→f32/c32; `Fp16`/`Bf16`→f32 only; `Acc16F`→f16, and bf16 on cuTENSOR `16BF`).
- `ComputePolicy` (`#[non_exhaustive]`): `Effective` (default), `Performant`, `Pedantic`,
  `Reduced(Reduction)`, `Emulated` (`:163-186`); `ALL: [Self; 8] = [Effective, Pedantic, Performant,
  Reduced(Tf32), Reduced(Fp16), Reduced(Bf16), Reduced(Acc16F), Emulated]` (`:202-211`); `Display`
  (`:188-198`).
- `ComputeOpFamily`: `Gemm, Blas3, Cusolver, Cutensor` (`:354-366`); `ALL` (`:370`); `name()`
  (`:373-380`).
- `FixedMantissaBits(pub u32)` (`:389-409`): retained-mantissa-bit request, Display `fixed(N)`.
- `ComputeMode { pub policy: ComputePolicy, pub precision: Option<FixedMantissaBits> }` (`:421-428`);
  ctors `new, effective, performant, pedantic, reduced, emulated, emulated_fixed, with_precision`
  (`:430-470`); `validate()` (`:472-490`, precision only with `Emulated`, bits `1..=i32::MAX`);
  `From<ComputePolicy>` (`:493-497`); Display (`:499-506`).
- `ComputeRule { pub output: OutputType, pub mode: ComputeMode }` (`:510-516`); `new` (`:520`),
  `for_all` (`:525`), `for_types` (`:531`), `for_dtype_f<T>` (`:538`).
- `WorkspacePolicy`: `Auto { cap }` (default `512 << 20`), `Fixed(usize)`, `None` (`:547-574`);
  `WorkspaceOom`: `Fail` (default), `Shrink { floor, steps }` (`:586-594`); `WorkspaceSizing`:
  `Modest, Cap, Fixed, None` (`:643-655`).
- `MatMulRoute`: `Syrk, CublasLt, CublasEx, Cublas, Tiled, Naive` (`:668-684`).
- `ResolutionVerdict`: `Ran | Declined(String)` (`:741-747`). `MatMulResolution` fields `triple,
  output, rule_index, policy, precision, driver, workspace_bytes, workspace_sizing, verdict,
  verified` (`:759-784`); `is_ran()` (`:788`); `trace_line(m,k,n,batch)` (`:794-822`).
- `CapabilityEntry { op, output, policy, resolvable, note }` (`:216-230`); `ComputeCapabilities`
  (`:234-258`): `device_name, device_arch, compute_capability, cublas_version, cublaslt_version,
  cusolver_version, cusolver_available, cutensor_version, entries`; `supports(op,output,policy)`
  (`:263`), `entry(...)` (`:268`), Display (`:305-350`).
- Constants `DEFAULT_GEMM_WORKSPACE_CAP_BYTES = 512 << 20` (`:33`),
  `MODEST_GEMM_WORKSPACE_BYTES = 32 << 20` (`:37`).

**Per-call entry** (`C/src/matmul/tensor.rs`). Trait `TensorCudaMatMulAPI<R, T, D>` (`:20-159`) on
`TensorAny<R, T, DeviceCuda, D>` (`:161`), methods: `matmul_with_policy(&self, rhs, mode)` (`:28`),
`matmul_with_policies(&self, rhs, modes)` (`:39`), `matmul_with_output_policy[_f](&self, rhs, c,
mode)` (`:49,61`), `matmul_with_output_policies[_f](&self, rhs, c, modes)` (`:74,86`),
`matmul_from_policy[_f](&mut self, a, b, alpha, beta, mode)` (`:99,114`),
`matmul_from_policies[_f](&mut self, a, b, alpha, beta, modes)` (`:130,145`). Every entry accepts a
bare `ComputePolicy` via `Into<ComputeMode>` (`:15-16`). Allocating entries return
`MatMulWithPolicy` (`:327-335`) completed by `out::<TC>()` / `out_f::<TC>()` (`:343,354`) to name
mixed-storage outputs. **Per-call mode/list replaces the device rules for that call's output type and
obeys the same exhaustion rule; `Effective` is never implicitly appended**; other flags still come
from the device (`:10-13`; implemented at `compute_mode.rs:903-907`; test `:1103`).

**Device state.** No dedicated `set_compute_policy`; policy is a `CudaRuntimeFlags` field.
`CudaRuntimeFlags` (`C/src/flags.rs:19-63`, non-exhaustive): `compute_fallback: Vec<ComputeRule>`
(`:30`), `workspace_policy` (`:34`), `workspace_oom` (`:37`), `verify_compute` (`:41`),
`matmul_drivers` (`:43`), `matmul_use_syrk` (`:45`), `trace_matmul` (`:48`), `trace_einsum` (`:52`,
cutensor), `linalg_check_info` (`:59`), `trace_linalg` (`:62`). `default_flags()`/`set_default_flags`
(`:98,104`); `None` tracks global at launch, `Some(x)` pins; no env seeding (`:9-18`); test `:113`.
Device methods (`C/src/device.rs`): `flags()` (`:143`), `set_flags_override` (`:152`), `with_flags`
(`:158`), `workspace_policy`/`set_`/`with_` (`:165,171,179`), `workspace_oom`/`set_`/`with_`
(`:186,191,198`), `release_gemm_workspace[_f]` (`:208,213`), `gemm_workspace_bytes` (`:218`),
`cutensor_workspace_bytes` (`:224`), `release_cutensor_workspace[_f]` (`:231,237`).
`same_device` compares flags as stored, not resolved (`:29-36`). Non-launching entries:
`resolve_matmul[_f]` (`:249,267`), `resolve_matmul_as[_f]` (`:284,303`),
`resolve_matmul_with_policies[_f]` (`:321,340`), `resolve_matmul_shapes[_f]` (`:419,429`),
`gemm_workspace_requirement[_f]` (`:457,474`); batch-rank caveat (`:412-418`);
`compute_capability[_f]` (`:510,515`), `compute_capabilities[_f]` (`:528,533`).

---

## 2. The policy model

**Arithmetic vs procedure** (`compute_mode.rs:10-22,153-160`; `A/adr-0017:44-63`).
*Arithmetic* — `Pedantic`, `Reduced`, `Emulated`: name an observable outcome; a call that cannot
deliver it is refused ("does not fit") so the list advances; "a successful control status alone is
never sufficient proof of fit". *Procedure* — `Effective`, `Performant`: commit to no outcome.
`Effective` touches no vendor control (environment-sensitive, e.g. `CUBLAS_EMULATION_STRATEGY`);
`Performant` sets `PERFORMANT` explicitly where offered, does not fit where none exists (cuTENSOR),
and on handle-mode families (BLAS-3, cuSOLVER) the strategy applies to an emulated math mode, so it
also needs the emulation capability.

**Output-type-keyed ordered fallback** (`compute_mode.rs:3-8,897-934`; `flags.rs:22-30`;
`A/adr-0016:35-40`).
1. Key = operation's exact **output storage type** (`r.output == out`, `:909-911`); no real→complex
   inheritance (test `:1085`).
2. Matching rules are tried in declared order; `rule_index` is the index among the *matching* rules
   (or per-call list) (`:882-883,907,913`).
3. No match → built-in `[Effective]`, `rule_index: None`, trace label `built-in` (`:915-916,827-832`;
   test `:1074`); `output: None` (integer/bool) also gives `[Effective]` (`:919-921`).
4. A non-empty list never gets `Effective` implicitly; non-`Effective` for integer output is
   `InvalidValue` (`:923-932`; tests `:1118,1140`).
5. First rule an enabled route can honour wins; a non-fitting rule advances silently; exhaustion is
   an error (`A/adr-0016:35-40`).
6. linalg exception: every driver call resolves the same list keyed by **output type**, except
   `geev`, which keys on the **input scalar type** (real `A` writes complex `W` / pair-packed `VR`)
   (`C/src/linalg/doc.md:101-108`; `cusolver_wrap/gate.rs:71`; `cusolver_wrap/scalar.rs:31,65-92`;
   `driver_impl/cusolver/eig/xgeev.rs:364`). Composite entries resolve per driver call
   (`linalg/doc.md:113-118`; test `test_linalg_policy.rs:579`).

**Dtype relation.** `OutputType` is the output storage dtype; `ComputeMode` names arithmetic, not a
cast. Compute types per policy: `plan.compute()` (`drivers/mod.rs:1122-1123`; `cublas_ex.rs`,
`cublas_lt.rs:306-405`). Applicability (unit tests `drivers/mod.rs`): `Effective`/`Pedantic` fit
every triple (`:1095`); TF32→f32/c32, FP16/BF16 down-conversion→f32 only (`:1111-1137`);
`Acc16F`→`f16 x f16 -> f16` only (`:1139-1147`); `Emulated`→`f32`, real `f64`, complex `c64`, never
`c32`/half/mixed (`:1149-1161`); `Performant`→every floating/complex output incl. halves and mixed
(`:1163-1181`). Half outputs on typed linalg entries refused (`cusolver_wrap/gate.rs:190-195`;
`cublas_wrap/gate.rs:292-294,311-313`).

**Exhaustion error** — always `RSTSRError::UnImplemented`; format strings, backend (`cuda`/`hip`)
interpolated:
- GEMM `drivers/mod.rs:803-818`, raised `:972`: `"{backend} matmul: no route can serve {triple}
  ({m}x{k} @ {k}x{n}, batch {batch}); output type {output}; tried: {tried}; matmul_drivers
  {..:?}; workspace_policy {..:?}; append a rule that accepts another arithmetic (such as
  ComputePolicy::Effective) to `compute_fallback`, or pass one in the per-call policy list"`.
  Attempt format `rule#i <policy>[ prec=N]: <route>: <reason>` / `does not fit (<reason>)` /
  `no enabled driver is a candidate (candidates: ...)` (`:781-801`).
- `trsm` `driver_impl/cublas/blas3/trsm.rs:327-333`: `"{backend} trsm: no compute rule serves the
  output type {output} (workspace_policy {..:?}); attempted: {reasons}; append
  ComputePolicy::Effective ..."`.
- cuSOLVER `cusolver_wrap/gate.rs:115-123`: `"{backend} {routine}: no compute rule serves the output
  type {output} (verify_compute {bool}); attempted: {reasons}; append ComputePolicy::Effective ..."`.
- einsum `einsum/engine.rs:305-313`: `"{backend} einsum: step '{subscripts}' with a {output} output
  has no serving compute rule (attempted: {reasons}); append ComputePolicy::Effective ..."`.
- Configuration errors are `InvalidValue`/`InvalidLayout` (`:474-488,923-932`); only capability
  declines become `UnImplemented` at execution (`:735-740`). Hard driver errors propagate and keep
  earlier trace (`drivers/mod.rs:958-961`; test `:1449`). Asserted by
  `test_matmul_capabilities.rs:344`, `test_linalg_policy.rs:360`.

---

## 3. Each mode

Gate shared by resolution and reporting: `drivers/mod.rs:561-632` (`gemm_capability`).

| Mode | Request | CUDA capability gate | Without capability |
|---|---|---|---|
| `Effective` | No control touched; vendor env applies | Always fits on an enabled route | n/a |
| `Pedantic` | `*_PEDANTIC` compute types / `CUBLAS_PEDANTIC_MATH`; cuSOLVER `CUSOLVER_DEFAULT_MATH`; cuTENSOR strict descriptor | Classic/`cublasGemmEx` need pedantic compute type / `cublasSetMathMode`; cuSOLVER `cusolverDnSetMathMode`; cuTENSOR strict | Refusal naming symbol; rule advances |
| `Performant` | `PERFORMANT` strategy where offered; non-emulation acceptable on GEMM routes | GEMM: plain when emulation controls absent (`cublas_lt.rs:305-310,370-392`; `cublas_ex.rs:242-266`). BLAS-3/cuSOLVER: emulated math mode → needs emulation capability (`cublas_wrap/gate.rs:380-402`; `cusolver_wrap/gate.rs:233-251`); cuTENSOR: never (`einsum/flags.rs:129-131`) | GEMM plain; handle-mode families & cuTENSOR: does-not-fit |
| `Reduced(Tf32)` | TF32 compute / `CUBLAS_TF32_TENSOR_OP_MATH` / cuTENSOR `TF32` | f32/c32 only; classic needs math-mode symbol; cuSOLVER never | Refused; advances |
| `Reduced(Fp16/Bf16/Acc16F)` | FP16/BF16 down-conversion or 16-bit accumulation | f32 (Fp16/Bf16) or f16 (Acc16F) only; cuSOLVER never; cuTENSOR `16F`/`16BF` | Refused; advances |
| `Emulated` | Eager BF16x9 (f32) or fixed-point FP64 (f64/c64), eager strategy, call-scoped workspace | BF16x9: compute capability **10.0 or 10.3** (enumeration, not range) + cuBLAS **12.9+** + emulation/math-mode symbols (`compute_mode.rs:850-865`; `cublas_wrap/gate.rs:60-65,66-80`). Fixed-point: cc **8.0+** + cuBLAS **13.0+** (`compute_mode.rs:867-877`; `cublas_wrap/gate.rs:85-105`). cuBLASLt also needs emulation descriptor + algorithm capability bit (`cublas_lt.rs:306-405,420-490`); cuSOLVER 12.0.7/CUDA 13.1+ (BF16x9), 12.2.0/CUDA 13.2+ (fixed-point) (`cusolver_wrap/gate.rs:127-150,152-176`); cuTENSOR `8XINT8` cc 9.0+ (vendor requirement, no query; `einsum/flags.rs:225-230`) | Refused; advances; never silently native |

Notes: `Emulated` on c32 → "BF16x9 emulation applies to an f32 output only"; on half → "typed
BLAS-3 entries cover f32, f64, c32, and c64 only" (`cublas_wrap/gate.rs:322-330,360-362`; tests
`drivers/mod.rs:1151`, `device.rs:924`). `Emulated` on **GEMM** needs non-zero workspace: `"emulated
policy requires a non-zero workspace; workspace_policy permits 0 bytes"` (`cublas_wrap/gate.rs:197,
250,342,366,455`; `cublas_ex.rs:208-210,230-232,433-435`; cuBLASLt mirrors at
`drivers/mod.rs:587-591`; measured reason: 0-byte GemmEx ran native, `cublas_wrap/gate.rs:453-454`;
test `test_matmul_workspace.rs:153`). **cuSOLVER has no such refusal** — per-call LAPACK workspace,
so `WorkspacePolicy::None` never refuses its rules (`A/adr-0017:159-160`; test
`cusolver_wrap/gate.rs:590`). cuBLASLt is the definitive arbiter of `Emulated`: no emulation-capable
algorithm within the cap is final and not bypassed (`A/adr-0016:56-61,90-95`;
`cublas_lt.rs:482-490`; `Refusal::NoEmulationAlgo { cap }` `drivers/mod.rs:93-94`). `Pedantic` "is
not a promise of bitwise IEEE equivalence across devices" (`compute_mode.rs:175-178`).
`Effective` env-sensitivity (`:164-168`; `A/adr-0016:86-88`); `Performant` explicit so env cannot
override (`:169-174`). cuTENSOR: `Performant` refused first (`einsum/flags.rs:129-131`), descriptor
is a minimum accuracy guarantee and a missing symbol/plan decline advances (`:1-12`);
`verify_compute` declines `Emulated` ("cuTENSOR provides no mantissa readback; disable
verify_compute or append ComputePolicy::Effective", `:214-218`), and `Emulated` needs a positive
workspace plan (`:220-223`; `A/adr-0017:47-52`).

---

## 4. Workspace and verification

**Workspace.** `WorkspacePolicy` default `Auto { 512 MiB }`; `WorkspaceOom` default `Fail`
(`compute_mode.rs:547-594`; `flags.rs:32-37`). Governs GEMM and cuTENSOR per-stream workspaces;
cuSOLVER LAPACK work buffers are independent (`device.rs:163-165,184-186`; `A/adr-0017:159-160`).
Buffer is per stream, grow-only, resettable (`stream.rs:38-41,202-238`; test
`test_matmul_workspace.rs:111`). Sizing: cuBLASLt two tiers under `Auto` — 32 MiB then cap — one
budget for `Fixed`/`None` (`cublas_lt.rs:18-21,115-117,636-661`); classic/`cublasGemmEx`/`?syrk`
modest 32 MiB for ordinary rules, whole cap for emulation (`cublas_wrap/gate.rs:412-430`;
`A/adr-0016:47-54`). OOM of our own buffer: `Fail` → `MemoryError` naming bytes/knobs
(`compute_mode.rs:602-610`); `Shrink` halves along a ladder (`:613-625`; `cublas_lt.rs:892-943`);
covers only our allocations (`compute_mode.rs:582-585`). `None` runs every route with no user
buffer (test `test_matmul_workspace.rs:141`). HIP: classic/GemmEx report and use **zero user
workspace**; hipBLASLt keeps its workspace (`H/support.md:736-740`; `cublas.rs:619-621`;
`cublas_ex.rs:363-366`; HIP tests `test_gemm_workspace.rs:50-69`).

**Verification (`verify_compute`).** Opt-in flag (`flags.rs:38-41`); proves a fixed-point emulated
product actually emulated (`matmul/doc.md:803-821`). Per-stream one-`i32` slot (`stream.rs:42-44`)
primed with `MANTISSA_SENTINEL = -12345` (`:19-22,233-244`), wired into emulation controls for one
launch (`driver_impl/cublas/blas3/trsm.rs:249-252,278-281,293-296`; `cublas_lt.rs:863-868`),
stream synchronized once, read back
(`stream.rs:358-364`). Verdicts (`verify_readback_for`, `cublas_wrap/gate.rs:487-518`):
`Emulated` → sentinel/non-positive `RuntimeError` "fixed-point emulation did not run ..."; fixed
count mismatch → `RuntimeError` naming both counts; else `Some(bits)`. `Performant` accepts both
(`Some(bits)` or `None`), never fails. Other policies → `None`. **`Emulated` f32 (BF16x9) has no
readback** — enforced by capability checks only (`matmul/doc.md:818-819`). Without the flag, a
passing call proves route acceptance, not engagement (`:820-821`). Refusals when readback
unavailable: classic/GemmEx require `has_fixedpoint_mantissa_pointer`
(`cublas_wrap/gate.rs:244-246,360-362`; `cublas_ex.rs:204-205`); cuBLASLt wires it through the
emulation descriptor (`drivers/mod.rs:587-590`; `cublas_lt.rs:863-868`); cuTENSOR declines
(`einsum/flags.rs:214-218`); cuSOLVER refuses `Emulated` ("cuSOLVER provides no emulation
verification readback or capability bit; ...", `cusolver_wrap/gate.rs:252-257`). `Performant` is
never refused by `verify_compute` or `WorkspacePolicy::None` (`A/adr-0017:53-58`; tests
`test_matmul_capabilities.rs:371`, `cusolver_wrap/gate.rs:480`). Not verified: BF16x9 engagement,
cuSOLVER math-mode engagement (`linalg/doc.md:125`), cuTENSOR beyond the positive-workspace plan,
or numerical error bounds. Trace: `trace_matmul` (`matmul/doc.md:823-843`; format
`compute_mode.rs:794-822`), `trace_linalg` (`compute_mode.rs:834-848`; `flags.rs:60-62`).

---

## 5. Capability reporting

`DeviceCuda::compute_capabilities(&self) -> ComputeCapabilities` / `_f() -> Result<..>`
(`device.rs:528,533`). Covers every triple in canonical order: 4 × 6 × 8 = **192** entries
(`device.rs:598-601`; test `:898`). Fields as §1.2; `supports(op,output,policy) -> bool` and
`entry(...) -> Option<&CapabilityEntry>`. `resolvable` = "the rule admits the call: it would not be
refused for capability reasons. Not a promise that emulation engages, nor that the call is faster."
(`compute_mode.rs:225-226`). Built by `build_compute_capabilities` (`device.rs:581-672`) from
host-only facts via the same gates (`:604,616,630,644`). CUDA: pure host query (no launch/workspace/
heuristic); HIP: may create the cached ordinal handle and run the hipTensor baseline contraction-plan
probe, still no buffer/launch/workspace (`device.rs:519-527`). Test
`compute_capabilities_report_is_host_only` (`test_matmul_capabilities.rs:419`). Display prints
versions and `yes`/`no` per family (`compute_mode.rs:305-350`; test `device.rs:1087`).

---

## 6. CUDA versus HIP

**Shared source.** `H/src/*` is almost entirely symlinks into `../rstsr-cuda/src/*`
(`compute_mode.rs`, `device.rs`, `flags.rs`, `stream.rs`, `cublas_wrap/`, `cusolver_wrap/`,
`linalg/`, `matmul/`, `einsum/`, `kernels/`, ...); real HIP files are `lib.rs` and `backend.rs`
(plus manifests/build). Test modules are mostly symlinked; HIP-owned: `test_gemm_workspace`,
`test_hiptensor`, `test_linalg_lstsq_policy`, `test_linalg_refusals`, `test_eigh_manifest`,
`test_linalg_nonfinite`, `test_linalg_symmetric_coverage`, `test_multi_device`,
`test_symmetric_solve_f32_c32` (`H/tests/entry_develop/main.rs:80-100,102-112`). Only HIP's build
script sets `cfg(rstsr_hip)`; `cfg(not(rstsr_hip))` preserves CUDA (`A/adr-0018:34-41`). Backend
strings (`C/src/backend.rs`): HIP `hip`, `hipBLAS`, `hipBLASLt`, `hipSOLVER`, `hipTensor`,
`RSTSR_HIP`, `rstsr/hip`.

**Default and supported policies.** Both default `Effective` (`flags.rs:68`; `compute_mode.rs:915-921`;
`H/support.md:725`). HIP (`H/support.md:723-740`; `H/readme.md:59-67`): `Emulated` and `Reduced`
**refused** on affected families (hipBLAS, hipBLASLt, hipSOLVER; hipTensor has no FP32/FP64
emulation path); refusal is a named `UnImplemented`, plain arithmetic never silently substituted,
`Effective` never silently appended (`:728-732`). `Pedantic`/`Performant` accepted only where HIP
semantics support them; **hipSOLVER accepts `Effective` only** (`:733-735`). Workspace vocabulary
shared; HIP classic/GemmEx zero user workspace, hipBLASLt keeps its workspace (`:736-740`).

**Exact HIP refusal list** (`cfg(rstsr_hip)` arms; all become rule declines → `UnImplemented` on
exhaustion). Do not infer HIP support from CUDA.

| Family | File:line | Policy | HIP verdict / exact reason |
|---|---|---|---|
| Gemm cuBLASLt | `C/src/matmul/drivers/cublas_lt.rs:314-323` | Effective, Pedantic, Performant | accepted via `plain()` (`plan.compute()`) |
| Gemm cuBLASLt | same | Reduced | No: `"hipBLASLt initial support declines reduced-precision compute policies"` (`:320`) |
| Gemm cuBLASLt | same | Emulated | No: `"hipBLASLt has no floating-point emulation controls"` (`:322`) |
| Gemm GemmEx | `C/src/matmul/drivers/cublas_ex.rs:162-175` | Effective, Pedantic, Performant | accepted (`plan.compute()`) |
| Gemm GemmEx | same | Reduced | No: `"hipBLAS initial support declines reduced-precision compute policies"` (`:171`) |
| Gemm GemmEx | same | Emulated | No: `"hipBLAS has no floating-point emulation controls"` (`:173`) |
| Gemm classic | `C/src/cublas_wrap/gate.rs:135-149` | Effective | run default |
| Gemm classic | same | Pedantic | `math_only(Pedantic)`; needs `hipblasSetMathMode` (`:141`) |
| Gemm classic | same | Performant | run default (`:142`) |
| Gemm classic | same | Reduced | No: `"hipBLAS initial support declines reduced-precision compute policies"` (`:146`) |
| Gemm classic | same | Emulated | No: `"hipBLAS has no floating-point emulation controls"` (`:148`) |
| Gemm classic, f16/bf16 | same `:138-140` | all | No: `"the typed gemm entries cover f32, f64 and complex only"` |
| Blas3 `trsm` | `C/src/cublas_wrap/gate.rs:290-306` | Effective | run default (`:296`) |
| Blas3 | same | Pedantic | `math_only(Pedantic)` (`:297`) |
| Blas3 | same | Performant | No: `"hipBLAS has no emulation strategy; Performant does not fit the handle-mode BLAS-3 family"` (`:299-301`) |
| Blas3 | same | Reduced | No: `"hipBLAS initial support declines reduced-precision compute policies"` (`:303`) |
| Blas3 | same | Emulated | No: `"hipBLAS has no floating-point emulation controls"` (`:305`) |
| Blas3, f16/bf16 | same `:292-294` | all | No: `"typed BLAS-3 entries cover f32, f64, c32, and c64 only"` |
| Cusolver | `C/src/cusolver_wrap/gate.rs:197-214` | Effective | run empty scope (`:201`) |
| Cusolver | same | Pedantic | No: `"hipSOLVER has no math-mode controls, so Pedantic does not fit"` (`:203`) |
| Cusolver | same | Reduced | No: `"hipSOLVER has no reduced-precision math mode"` (`:206`) |
| Cusolver | same | Performant | No: `"hipSOLVER has no emulation strategy; Performant does not fit the handle-mode linalg family"` (`:208-210`) |
| Cusolver | same | Emulated | No: `"hipSOLVER has no floating-point emulation controls"` (`:212`) |
| Cusolver, f16/bf16 | `:190-195` | all | No: HIP `"hipSOLVER drivers cover f32, f64, c32, and c64 only"` (`:193`; CUDA spelling `:194`) |
| Cutensor | `C/src/einsum/flags.rs:132-146` | Effective, Pedantic | run `D32F`/`D64F` (`:137-140`) |
| Cutensor | same, before HIP arm `:129-131` | Performant | No: `TENSOR_PERFORMANT_WHY` = `"hipTensor has no performant strategy; use the Effective policy instead"` (`backend.rs`) |
| Cutensor | same | Reduced | No: `"hipTensor initial support declines reduced-precision compute policies"` (`:142`) |
| Cutensor | same | Emulated | No: `"hipTensor has no floating-point emulation controls"` (`:144`) |

Additional HIP arms: `check_bf16x9_capability` → `"hipBLAS has no BF16x9 emulation controls"`
(`cublas_wrap/gate.rs:60-65`); `check_fixedpoint_capability` → `"hipBLAS has no fixed-point FP64
emulation controls"` (`:85-90`); cuSOLVER versions `"hipSOLVER has no BF16x9 emulation controls"`
(`cusolver_wrap/gate.rs:130-135`), `"hipSOLVER has no fixed-point FP64 emulation controls"`
(`:155-160`). HIP gate arms ignore flags/workspace (`cublas_wrap/gate.rs:137,292`;
`cublas_ex.rs:164`; `cublas_lt.rs:316`; `cusolver_wrap/gate.rs:199`; `einsum/flags.rs:134`).
`MatMulDrivers`/`matmul_drivers` still select routes on HIP.

**HIP linalg differences.** hipSOLVER accepts `Effective` only (`H/readme.md:64-65`;
`H/support.md:733-735`). Complex Hermitian eigh: LAPACK ignores diagonal imaginary parts, hipSOLVER
complex D&C does not, so a HIP-only kernel zeros them before the call (`kernels/eigh.rs:1-6,17-55`,
`#[cfg(rstsr_hip)]`), called from `xsyevd` (`driver_impl/cusolver/eigh/xsyevd.rs:80-88`) and `sygvd`
(`sygvd.rs:304-313`); B not canonicalized (`A/adr-0018:69-82`). HIP linalg refusals (`H/support.md:823-872`):
f64/c32/c64 symmetric solves with RHS, complex Hermitian LDL (`Xhetrf` missing → `UnImplemented`,
`backend.rs` `SOLVER_XHETRF_MISSING`), left/both-sided and generalized standard `eig`/`eigvals`,
non-finite factorization operands (`InvalidValue`); explicit refusals, not CPU fallback
(`linalg/hip-doc.md:11-18`). `lstsq`: shared normal-range composite (thin `GESVD` + device matmul,
no vendor `GELSD`); HIP GESVD seam uses typed hipSOLVER `?gesvd`, `Effective` only; CUDA-only cells
(`linalg/hip-doc.md:20-37`; `H/tests/README.md:117-126`). `eig`: generic `hipsolverDnXgeev` when
exported; hipSOLVER leaves mutable `A` intact (`linalg/hip-doc.md:16-18`; `H/support.md:753-771`).
HIP numerics measured on two RX 9070 (gfx1201), ROCm 10.2 / HIP 7.17.26434; other hardware/ROCm
only via hiprc ABI compatibility, DTK unvalidated, no performance claims (`H/support.md:23-28`).

**Difference summary.** Vendors cuBLAS/cuBLASLt/cuSOLVER/cuTENSOR vs hipBLAS/hipBLASLt/hipSOLVER/
hipTensor. CUDA all five policies; HIP defaults `Effective`, GEMM accepts Performant/Pedantic where
above, BLAS-3 Pedantic/Effective only, cuSOLVER Effective only, cuTENSOR Effective/Pedantic only.
Refusal mechanism: named reason in gate → rule decline → `UnImplemented` (or availability
`UnImplemented` before the walk, e.g. `BLAS_UNAVAILABLE`/`SOLVER_UNAVAILABLE`); never panic, never
host fallback (`H/support.md:728-732`; `einsum/tensor.rs:124`). Numerics: HIP eigh canonicalization,
HIP eig input-mutation difference, HIP GESVD nonfinite `info` values measured on gfx1201 and not
pinned (`linalg/hip-doc.md:28-37`).

---

## 7. Test evidence inventory

**GPU-free unit tests (`--lib`, no GPU; pure gates/formatting)** — run e.g.
`CUDARC_CUDA_VERSION=12060 cargo test -p rstsr-cuda --lib -- --test-threads=1` (`C/src/lib.rs:833-855`):
- `compute_mode.rs` (9): `op_families_have_names` `:989`, `trace_line_formats_one_attempt` `:1006`,
  `empty_rules_resolve_to_builtin_effective` `:1074`, `no_implicit_real_to_complex_inheritance` `:1085`,
  `per_call_list_replaces_device_rules` `:1103`, `effective_is_never_implicitly_appended` `:1118`,
  `expansion_helpers_cover_explicit_types` `:1126`, `configuration_errors_fail_at_resolution_naming_field`
  `:1140`, `bf16x9_is_the_vendors_enumeration` `:1184`.
- `device.rs` `capabilities_tests` (10, synthetic facts): `entries_cover_the_canonical_order` `:898`,
  `gemm_plan_refusals_are_reported` `:924`, `missing_libraries_are_refused` `:940`,
  `cusolver_availability_is_independent_of_the_version_query` `:962`, `matmul_driver_flags_participate`
  `:993`, `workspace_none_refuses_workspace_backed_emulation` `:1012`,
  `verify_compute_refuses_unverifiable_emulation` `:1029`, `compute_capability_participates` `:1048`,
  `cutensor_performant_never_fits` `:1077`, `display_is_readable` `:1087`.
- `matmul/drivers/mod.rs` (23): plan applicability `:1095-1206`, candidates `:1241-1296`,
  `plan_gemm_types_and_compute` `:1297`, `readback_verification` `:1342`,
  `configured_rules_that_do_not_fit_name_the_triple_and_output` `:1388`,
  `exhaustion_message_names_every_rule_and_reason` `:1417`,
  `a_hard_error_keeps_the_earlier_attempts_reported` `:1449`,
  `no_emulation_algo_names_the_cap` `:1475`, `driver_flags` `:1492`, `mixed_naive_notice_route_gate` `:1511`.
- `cublas_wrap/gate.rs` (12; CUDA-only cfg on some): `blas3_half_outputs_are_refused` `:550`,
  `blas3_reduced_tf32` `:593`, `blas3_other_reductions_are_refused` `:627`, `blas3_emulated_f32` `:644`,
  `blas3_emulated_64f` `:707`, `blas3_performant` `:755`, `gemm_and_blas3_share_capability_checks` `:813`,
  `readback_verification_names_the_operation` `:899`.
- `cusolver_wrap/gate.rs` (11): `effective_always_runs` `:385`, `pedantic_is_default_math_or_refused` `:403`,
  `reduced_is_refused` `:426`, `performant_tracks_capability` `:440`,
  `performant_ignores_verify_and_workspace` `:480`, `emulated_32f` `:495`, `emulated_64f` `:535`,
  `workspace_none_never_refuses` `:590`, `capability_checks_are_conjunctions` `:612`,
  `fixed_mantissa_bits_route_correctly` `:647`.
- `einsum/flags.rs` (9): `effective_and_pedantic_are_strict` `:266`, `performant_never_fits` `:284`,
  `reduced_32f_table` `:301`, `reduced_64f_table` `:335`, `reduced_half_table` `:350`,
  `emulated_32f_is_refused` `:386`, `emulated_half_is_refused` `:398`, `emulated_64f_table` `:412`,
  `resolve_never_panics` `:461`; plus `flags.rs:113` and `matmul/flags.rs:145,159,175,187`.

**CUDA hardware tests (`--test entry_develop`, need visible GPU).** Every hardware test skips with
`skipping: ...` when no device is visible (`C/src/lib.rs:855-857`); `--test-threads=1` mandatory;
`CUDARC_CUDA_VERSION` picks bindings, loaded libraries decide capabilities at run time
(`C/src/lib.rs:858-867`). No relevant `#[ignore]`.
- `test_matmul_policy.rs` — 16, all `require_device!`/capability-gated: `policies_32f` `:343`,
  `policies_64f` `:376`, `fixed_mantissa_count_is_applied` `:423`, `syrk_honors_the_compute_policy`
  `:454`, `policies_complex` `:509`, `policies_half` `:574`, `tensor_level_policies` `:661`,
  `triple_layout_matrix` `:852`, `complex_layout_matrix` `:927`, `inner_dot` `:1012`,
  `degenerate_dots` `:1022`, `broadcast_along_matmul_axis` `:1042`,
  `inplace_cross_stream_is_ordered` `:1124`, `policy_output_type_matrix` `:1296`,
  `f64_policy_accuracy_band` `:1348`, `trace_flag_prints_every_attempt` `:1391`. Key:
  `policy_output_type_matrix` expects each (output × 8 policies) cell to be a product within a
  tolerance or a refusal naming triple+policy; `f64_policy_accuracy_band` asserts two-sided 512³
  bands (fixed(40) in `[5e-14,1e-9]`), not an accuracy promise.
- `test_matmul_capabilities.rs` — 11: `f64_emulation_verifies_on_every_route` `:124`,
  `c64_emulation_verifies_or_declines` `:154`, `f32_emulation_follows_the_hardware` `:186`,
  `performant_covers_every_output_type` `:237`, `resolution_reports_workspace_without_allocating`
  `:274`, `emulated_cap_exhaustion_names_the_cap_and_policy` `:344`,
  `performant_verification_accepts_both_outcomes` `:371`,
  `resolution_picks_syrk_for_the_exact_policies` `:395`, `compute_capabilities_report_is_host_only`
  `:419`, `compute_capabilities_respect_verify_compute` `:455`,
  `compute_capabilities_respect_workspace_none` `:479`. Emulation tests self-checking via
  `verify_compute` (`:1-6`); skip cells the loaded library lacks (`:66-70`).
- `test_matmul_workspace.rs` — 6: `auto_cap_is_a_ceiling_not_an_allocation` `:92`,
  `workspace_grows_monotonically_and_releases` `:111`, `workspace_none_provides_no_buffer` `:141`,
  `emulated_policy_requires_a_non_zero_workspace` `:153`, `emulated_classic_respects_the_cap` `:176`,
  `a_scoped_gemm_leaves_the_library_default_workspace_for_trsm` `:256`.
- `test_linalg_policy.rs` — 16 + 4 `#[cfg(cutensor_bindings)]` (`:1177-1371`, each skips without
  `libcutensor`): `trsm_default_and_pedantic_solve_every_dtype` `:282`,
  `trsm_reduced_tf32_fits_f32_and_c32_only` `:303`, `trsm_emulated_follows_capability` `:327`,
  `trsm_exhaustion_names_every_rule` `:360`, `trsm_effective_appended_rescues_emulated` `:373`,
  `cusolver_default_and_pedantic_every_entry` `:500`, `cusolver_reduced_never_fits` `:527`,
  `cusolver_emulated_follows_capability_and_verify` `:540`,
  `composite_entries_resolve_per_driver_call` `:579`, `cusolver_performant_is_a_procedure` `:624`,
  `trace_linalg_exercised` `:654`, `geev_default_and_pedantic_solve_every_dtype` `:722`,
  `geev_reduced_exhausts_by_input_type_and_pedantic_rescues` `:741`,
  `generalized_eigh_policy_f64` `:781`, `lstsq_composite_policy_cells` `:930`; cuTENSOR:
  `cutensor_reduced_tf32_fits_f32_and_c32` `:1199`, `cutensor_emulated_f64_needs_capability` `:1265`,
  `cutensor_performant_never_fits` `:1318`, `cutensor_exhaustion_names_rule_per_step` `:1355`.
- `test_matmul_naive.rs:721-725` (malformed `precision` → `InvalidValue` config error);
  `test_matmul_forms.rs:317` (per-call `matmul_with_policy(...).out::<f32>()`, shared with HIP).
- README: `C/tests/README.md:130-133` (why CUDA-only), `:139-140` (`RSTSR_CUDA_REQUIRE_TWO_GPUS=1`),
  `:638-641` (run commands).

**HIP hardware tests.** `H/tests/entry_develop/test_gemm_workspace.rs` (3, GPU):
`c64_upper_cho_factor_residual_after_fingerprint` `:16`,
`c64_gemm_resolution_reports_no_user_workspace` `:51`,
`classic_typed_gemm_resolution_reports_no_user_workspace` `:60` (zero user workspace).
`test_linalg_lstsq_policy.rs` (1, `:283` `lstsq_policy_default_refusals_and_effective_rescue`):
capability serves `Effective` f32/f64; all four refused heads at GESVD rule #0 with exact HIP
reasons; appended `Effective` rescues; `verify_compute` does not defer the refusal to matmul.
`test_hiptensor.rs` (1, `:24-104`, gated `main.rs:105-106`): baseline probe, capability agreement,
`UnImplemented` refusals with output untouched and no workspace. Shared symlinks
`main.rs:80-100`; CUDA-only policy modules not symlinked. `H/tests/README.md:146-155` expected HIP
refusals; `:117-126` why CUDA policy tests stay CUDA-only.

---

## 8. Uncertainties — the page must NOT claim without device-gated evidence

1. **No accuracy guarantee.** `Pedantic` is not bitwise IEEE equivalence (`compute_mode.rs:175-178`);
   `resolvable` is not a promise that emulation engages or is faster (`:225-226`). Test tolerances
   are test-local.
2. **No performance promise.** No timing evidence here; `H/support.md:27-28` says no performance
   claims on any hardware; low fixed mantissa "is not a speed knob and can be significantly slower
   as well as less accurate" (`compute_mode.rs:394-395`).
3. **Engagement is hardware/toolkit-dependent.** BF16x9 = cc 10.0/10.3 only (enumeration) + cuBLAS
   12.9+; fixed-point = cc 8.0+ + cuBLAS 13.0+; classification can change with driver/toolkit
   upgrade (`A/adr-0016:96-98`). Any "Emulated runs on X" needs a real GPU run with the actual loaded
   libraries; the readback covers only fixed-point routes with a readback (not BF16x9, cuSOLVER,
   cuTENSOR).
4. **`Performant` may return native arithmetic** (GEMM, BLAS-3) — do not call it "uses emulation";
   on BLAS-3/cuSOLVER it still requires the emulation capability; on cuTENSOR never fits.
5. **Concrete refusals depend on runtime loaded libraries** (symbol/version probes at run time;
   `C/src/lib.rs:858-867`); unit tests use synthetic `(cc, version)`. An upstream cuBLAS advisory
   (≤13.10 except 13.8.2, c64 fixed-point with fixed mantissa) is a doc note only, "no version check
   is encoded" (`A/adr-0017:156-158`).
6. **Never infer HIP from CUDA.** HIP accepts `Performant`/`Pedantic` only per-family; hipSOLVER
   Effective only. No HIP `Emulated`/`Reduced`, BF16x9, fixed-point, or cuTENSOR descriptors. HIP
   GESVD nonfinite `info` values are toolkit-dependent and not pinned (`linalg/hip-doc.md:28-37`).
7. **`compute_capabilities()` is not a launch test** (`device.rs:519-527`); a `true` row means the
   gate admits the call.
8. **`Effective` is environment-sensitive** (`compute_mode.rs:164-168`); code does not enumerate all
   vendor env vars.
9. **`geev` rule key is input type**, not output type (`linalg/doc.md:104-108`).
10. **`resolve_matmul_shapes` encodes at most one leading batch axis**; arbitrary rank uses the
    tensor-taking entries (`device.rs:412-418`; `compute_mode.rs:755-758`).
11. **INFERRED / to re-verify:** (a) On HIP `verify_compute` is effectively a no-op because HIP arms
    ignore flags and refuse `Emulated` before readback — INFERRED from the HIP arms
    (`cublas_wrap/gate.rs:137,292`; `cublas_ex.rs:164`; `cublas_lt.rs:316`;
    `cusolver_wrap/gate.rs:199`; `einsum/flags.rs:134`); no HIP test asserts it directly.
    (b) `H/tests/README.md` line numbers around policy exclusions were partially covered; re-verify
    before citing as a contract.

---

## 9. Candidate teaching order

1. What a compute policy is / is not: runtime rule keyed by output storage type; arithmetic vs
   procedure; `resolvable` ≠ accuracy or speed promise (`compute_mode.rs:1-22`; ADR-0016).
2. Vocabulary: `OutputType`, `ComputePolicy`, `Reduction`, `ComputeMode` (struct + precision),
   `ComputeRule`, `ComputeOpFamily`; `ComputeRule::for_types`.
3. Ordered fallback and exhaustion: exact match, built-in `[Effective]` only on no match, no
   implicit append, exhaustion `UnImplemented`; `geev` key exception.
4. Per-call replacement: `TensorCudaMatMulAPI` entries, `out::<TC>()`; same exhaustion rule.
5. Device state: `CudaRuntimeFlags.compute_fallback` + `with_flags`/`set_flags_override`/
   `set_default_flags`; workspace setters/getters.
6. Each mode per family: requests, gates (cc 8.0, cc 10.0/10.3, cuBLAS 12.9+/13.0+, cuSOLVER
   12.0.7/12.2.0), and refusal behavior.
7. Workspace & verification: two-tier sizing, per-stream grow-only, OOM policy; `verify_compute`,
   sentinel readback, what is/isn't proven; trace flags.
8. Asking before launching: `compute_capabilities`, `resolve_matmul*`,
   `gemm_workspace_requirement[_f]`, `trace_line`.
9. CUDA vs HIP: shared symlinks, default `Effective`, HIP refusal table, HIP workspace, complex
   eigh canonicalization, hipSOLVER Effective-only, explicit refusals.
10. Evidence and limits: `--lib` gates vs hardware `entry_develop`, why CUDA policy tests are
    CUDA-only, must-not-claim list.

---

## Compact artifacts

**Enums/variants.** `ComputePolicy` (`compute_mode.rs:163-186`): `Effective, Performant, Pedantic,
Reduced(Reduction), Emulated`; `Reduction` (`:130-140`): `Tf32, Fp16, Bf16, Acc16F`;
`OutputType` (`:44-59`): `F32, F64, C32, C64, F16, BF16`; `ComputeOpFamily` (`:354-366`): `Gemm,
Blas3, Cusolver, Cutensor`; `ComputeMode` struct (`:421-428`); `ComputeRule` struct (`:510-516`).

**HIP refusals (exact, file:line):** complete per-family table with exact reason strings, verdicts
and line numbers is in §6.3, plus the four HIP-only capability-check strings immediately after it
(`cublas_wrap/gate.rs:64,89`; `cusolver_wrap/gate.rs:134,159`). All paths under
`crates-device/rstsr-cuda/src/`.
**Default policy:** `Effective` both backends (`flags.rs:68`).
**Probe:** `DeviceCuda::compute_capabilities[_f]() -> ComputeCapabilities`; `supports(op, output,
policy) -> bool`.
**Exhaustion:** `RSTSRError::UnImplemented`; messages at `drivers/mod.rs:803-818`,
`driver_impl/cublas/blas3/trsm.rs:327-333`, `cusolver_wrap/gate.rs:115-123`,
`einsum/engine.rs:305-313`.

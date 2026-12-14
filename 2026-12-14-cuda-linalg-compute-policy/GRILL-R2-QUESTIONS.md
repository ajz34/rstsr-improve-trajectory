# Grilling round 2 — linalg & cuTENSOR compute-policy design (post-probe)

Date: 2026-12-14. Agent-authored. Answers go in `GRILL-R2-ANSWERS.md` (user-owned; the agent never
creates or edits an answers file).

Round 1 was answered **on screen**; the answers are transcribed below as clearly-marked
agent-authored background, per the repository convention.

## Background — round 1 as answered (agent-authored transcription)

| R1 | decision |
|---|---|
| Q1 scope | **Modified.** cuTENSOR (`einsum`/`tensordot`) is **in scope** for this campaign (cuTENSOR 2.8.1 installed at `/home/a/Software/libcutensor-2.8.1-cuda13`, now recorded in `AGENTS.local.md`). `book/` stays deferred; `linalg/doc.md` (plus `einsum/doc.md` / `cusolver_wrap/doc.md`) must be supplemented and well-written. Unimplemented linalg/BLAS remain out of scope. |
| Q2 venue/staging | **Accepted** (now expanded to include a cuTENSOR step on `261214/cuda-linalg-compute-policy`, uncommitted until instructed). |
| Q3 shared `compute_fallback` | **Accepted.** One shared `CudaRuntimeFlags::compute_fallback` with strict exhaustion and no per-op linalg policy entries. |
| Q4 `Pedantic` on cuSOLVER | **Accepted.** Served as explicit `CUSOLVER_DEFAULT_MATH`, deterministic mode orthogonal. |
| Q5 cuSOLVER `Emulated` & `verify_compute` | **Accepted.** Gated by runtime symbol probes + version + CC; declined when `verify_compute == true`. |
| Q6 composite routines | **Accepted.** Per-driver-call resolution. |
| Q7 `Xsygvd` migration | **Accepted** (re-checked in R2-Q3 now that the probe showed legacy `Dsygvd` also emulates). |
| Q8 `CusolverHandle` mutex & scope | **Accepted**, with a caveat leading into Q9: user noted cuSOLVER's buffer size is likely the LAPACK work buffer itself rather than GEMM's workspace budget. |
| Q9 cuSOLVER `XWorkspace` vs `workspace_policy` | **Modified / open for R2.** User suspected cuSOLVER buffer policy should NOT be tied to GEMM's workspace policy. **Step 1 probe proved the user right** (see R2-Q1). |
| Q10 observability | **Accepted.** `trace_linalg: bool` + `DeviceCuda::compute_capabilities()`, no per-routine `resolve_*`. |
| Note (CUDA 12.8.2) | CUDA 12.8.2 is installed at `/usr/local/cuda-12.8` (now recorded in `AGENTS.local.md`) for checking pre-13 behaviour (`cuBLAS 120805`, `cuSOLVER 11703`, no emulation APIs). |

## Summary of Step 1 hardware probe facts (full tables in `probe/RESULTS.md`)

Measured on RTX 5070 Laptop (CC 12.0), CUDA 13.4 (`cuBLAS 130800`, `cuSOLVER 12304`), CUDA 13.5 (`cuBLAS 131000`), and cuTENSOR 2.8.1 (`20800`):

1. **`trsm` resolves P15 vs `COMPUTE-MODES.md`**: `Strsm`/`Ctrsm` ignore TF32 at `N = 256` and **honor TF32 from `N = 1024` up** (`Ctrsm 2048²`: 2.1× faster; `Strsm 4096²`: 1.24× faster). `Dtrsm`/`Ztrsm` **honor FP64 fixed-point emulation across ALL tested sizes (`256..4096`) with working `MantissaBitCountPointer` readback** (`Dtrsm 4096²`: `209 → 56 ms` `PERF` [3.7×] / `49 ms` `EAGER` [4.3×] / `31.7 ms` `FIX40` [6.6×]; `Ztrsm 2048²`: `114.5 → 79 ms` `EAGER` [1.45×] / `34.3 ms` `FIX40` [3.3×]). `PERF` avoids all small-shape slowdowns.
2. **`?syrk`**: Classic `Ssyrk`/`Dsyrk`/`Zsyrk` ignore all arithmetic-changing modes up to `N = 4096` (`diff = 0`, `bits = -12345`), and cuBLASLt `FILL_MODE` SYRK returns `NOT_SUPPORTED` (`status 15`). PR #198's `syrk.rs` needs **no change**.
3. **cuSOLVER `*_bufferSize` IS the LAPACK work buffer**: unchanged on `Xpotrf`/`Xsyevd`/`Xsygvd`/`Xgesvd`/`Xsytrf`/`Xhetrf`, `+0.02 MiB` on `Xgetrf` 512, `16 → 32 MiB` on `Xgeqrf` 4096. cuSOLVER manages its internal cuBLAS emulation workspace separately.
4. **cuSOLVER routine engagement on CUDA 13.4**:
   - Big wins: `Xgetrf` (`f64` 4096: 2.2–2.6×; `c64` 2048: 1.7–2.1×), `Xgetrs` (`f64` 4096 nrhs=N: 3.2–4.9×), `Xgeqrf` (`f64` 4096: 2.1–2.6×), **legacy `Dorgqr`** (`f64` 4096: 1.3× `EAGER`, 3.3× `FIX55`, 3.8× `FIX40`), `Xsyevd` (2048: 1.2–1.7×), `Xsygvd` **and legacy `Dsygvd`** (2048: identical `diffW = 8.9e-16`, 1.1–1.6×).
   - Caveats: `Xpotrf` emulates on `UPPER` (`1.3e-16`, `88 → 78 ms` FIX40) but stays bit-identical on `LOWER`; `Xgesvd` (`EAGER`: 2.4× slower at 1024, `PERF` stays native); `Xsytrs` (`EAGER`: **24× slower** at 2048: `118 → 2810 ms`, `PERF` stays native); `Xsytrf`/`Xhetrf`/`Xhetrs` stay native (`diff = 0`).
   - `f32` `BF16X9` on CC 12.0 returns `status 0` and silently runs native FP32 → explicit CC gate `(10, 0) | (10, 3)` is mandatory.
5. **cuTENSOR 2.8.1**:
   - `8XINT8` gives huge FP64/C64 speedups once workspace is big enough (`f64 2048²`: `52.4 → 6.4 ms` [8.1×], `ws_act = 308 MiB`; `f64` 4D non-GEMM `32⁴`: `6.9 → 1.4 ms` [4.8×], `ws_act = 115 MiB`; `c64 2048²`: `160 → 16.9 ms` [9.5×], `ws_act = 600 MiB` at 1024 MiB budget).
   - **Silent fallback trap #1**: at today's `128 MiB` `DEFAULT_CUTENSOR_WORKSPACE_BYTES` (or 512 MiB at 4096²), `8XINT8` silently falls back to native `64F` (`ws_act = 0`, `diff = 0`), while `cutensorEstimateWorkspaceSize(MIN/DEF/MAX)` still reports `32 MiB`.
   - **Silent degradation trap #2 (CRITICAL)**: on CC 12.0, `CUTENSOR_COMPUTE_DESC_9X16BF` and `4X16F` (documented as 23-bit emulation) succeed with status 0 and **silently execute bit-identical 10-bit `TF32`** (`diff_TF32 = 0`, `diff_32F = 2.43e-4`)! `3XTF32` runs bit-identical `32F`; `f64 + 32F` runs bit-identical `64F`.
6. **Erratum & special values**: `c64` + `FIXED` (40/53/55/61 bits) passed accurately on both cuBLAS 13.8 and 13.10. Under emulated `f64` GEMM, `NaN`/`Inf` inputs preserve IEEE `NaN`/`Inf` by internally falling back and writing **`bits = -1`** into `MantissaBitCountPointer` (causing `verify_compute = true` to fail), while subnormals, near-overflow, and `1e12` cancellation all emulate (`bits = 54`, `rel <= 7.8e-16`).

---

❓ **R2-Q1** - **Decouple cuSOLVER `XWorkspace` from GEMM `WorkspacePolicy` (closes R1-Q9)**: The probe confirmed your intuition: cuSOLVER's `*_bufferSize` is the mandatory LAPACK work buffer (`0.06 MiB` for `Xpotrf` 4096, `0.17 MiB` for `Xgetrf` 4096, `16 → 32 MiB` for `Xgeqrf` 4096, `96 MiB` for `Xsyevd`/`Xsygvd` 2048), while cuSOLVER allocates its internal cuBLAS emulation workspace internally.

Do we keep cuSOLVER `XWorkspace` **completely independent** of `CudaRuntimeFlags::workspace_policy` and `workspace_oom` (always allocating whatever `*_bufferSize` requests from the stream pool per call, exactly as today, under the `CusolverHandle` mutex scope from R1-Q8)?

➡️ Yes — keep cuSOLVER `XWorkspace` independent of `workspace_policy` / `workspace_oom`, and document clearly in `linalg/doc.md` that `workspace_policy` governs cuBLAS/cuTENSOR workspaces, not LAPACK work arrays.

---

❓ **R2-Q2** - **cuBLAS `trsm` policy mapping, `c32` TF32, and closing `?syrk`**: The probe proved `Dtrsm`/`Ztrsm` honor FP64 fixed-point emulation (up to 6.6× faster) WITH working `MantissaBitCountPointer` readback, `Strsm`/`Ctrsm` honor TF32 from `N = 1024` up (up to 2.1× faster on `Ctrsm`), and `?syrk` (classic and cuBLASLt) never emulates or runs TF32.

Do we:
1. wire `driver_impl/cublas/blas3/trsm.rs` to `compute_fallback` via `cublas_wrap::with_compute_scope`:
   - `Effective`: touch nothing, library default workspace pool;
   - `Pedantic`: `CUBLAS_PEDANTIC_MATH` (environment-proof, correcting the P15 small-N claim);
   - `Reduced(Tf32)`: `CUBLAS_TF32_TENSOR_OP_MATH` on `f32` **and `c32`** (and extend `Reduced(Tf32)` to `c32` in GEMM and cuTENSOR too — `c32` has its own `OutputType::C32` rule key, so it never triggers unexpectedly on `F32` rules);
   - `Performant`: `FP64_EMULATED_FIXEDPOINT` + `PERFORMANT` (`f64`/`c64`) or `FP32_EMULATED_BF16X9` + `PERFORMANT` (`f32`), falling back to plain default if symbols absent;
   - `Emulated`: `FP64_EMULATED_FIXEDPOINT` + `EAGER` (+ optional `FixedMantissaBits` + **live `verify_compute` readback**, which works on `Dtrsm`/`Ztrsm`!) on `f64`/`c64` (CC ≥ 8.0, cuBLAS ≥ 13.0), and `BF16X9` + `EAGER` on `f32` (CC 10.0/10.3, cuBLAS ≥ 12.9);
   - workspace on `trsm`: attach the stream GEMM workspace (`cap_bytes`, obeying `workspace_oom`) for `Emulated`/`Performant` when `workspace_policy != None`, and allow `WorkspacePolicy::None` to use the library default pool (since `Dtrsm` was measured to emulate at full speed with `ws0`, unlike `cublasGemmEx`!);
   - decline `Reduced(Fp16 | Bf16 | Acc16F)` and `Emulated` on `c32`;
2. leave `matmul/drivers/syrk.rs` **unchanged** (already optimal per probe)?

Alternatives: (a) keep `Reduced(Tf32)` restricted to real `f32` only (forgoing the measured 2.1× `Ctrsm` and 2.5× `c32` cuTENSOR wins); (b) refuse `Emulated` on `trsm` under `WorkspacePolicy::None` to mirror `cublasGemmEx`.

➡️ Yes — wire `trsm` as above (with live `verify_compute` readback on `Dtrsm`/`Ztrsm` and `WorkspacePolicy::None` using the library default pool), admit `Reduced(Tf32)` for `OutputType::C32` across GEMM/`trsm`/cuTENSOR, and leave `syrk.rs` unchanged.

---

❓ **R2-Q3** - **cuSOLVER routine admission under `Emulated` / `Performant`, and keeping `Xsygvd`**: Two surprises came out of `probe_cusolver`:
- Legacy `Dorgqr` and legacy `Dsygvd` **do** engage FP64 emulation in CUDA 13.4 (`Dorgqr` up to 3.8× faster; `Dsygvd` identical to `Xsygvd`), while `Xsytrf`/`Xhetrf`/`Xhetrs` and `Xpotrf(Lower)` stay native (`diff = 0`) and `Xsytrs`/`Xgesvd` slow down sharply under `EAGER` (24× / 2.4×) while `PERFORMANT` avoids those slowdowns.
- Because `cholesky` flips `Lower ↔ Upper` between row-major and column-major, refusing `Xpotrf(Lower)` would make `cholesky` succeed on row-major and error on column-major — and any hardcoded per-routine allowlist would silently break if CUDA 13.5+ adds `Xsytrf`/`Xpotrf(Lower)` emulation.

Do we:
1. apply **one uniform capability gate** to all cuSOLVER drivers (both `X` and legacy `orgqr`/`sygvd`/`sytrf`) — `Effective` (touch nothing), `Pedantic` (`CUSOLVER_DEFAULT_MATH`), `Performant` (emulated math + `PERFORMANT` when symbols/version exist, else `CUSOLVER_DEFAULT_MATH`), `Emulated` (symbols + `cusolverGetVersion >= 12200` + CC ≥ 8.0 for `f64`/`c64`, or symbols + CC `10.0 | 10.3` for `f32`/`c32`, + `verify_compute == false`), declining `Reduced(..)` — and **document prominently in `linalg/doc.md` that `Performant` is the recommended linalg policy** (warning about `EAGER` slowdowns on `Xsytrs`/`Xgesvd` and currently-native `Xsytrf`/`Xhetrf`/`Xhetrs`/`Xpotrf(Lower)`); and
2. still add the `xsygvd` route (CUDA 13.2+, symbol probe + `RSTSR_CUDA_GATE` + legacy fallback, per R1-Q7) for 64-bit dims and parity with `xsyevd`?

Alternatives: (a) hardcode a per-routine allowlist that declines `Emulated` on `sytrf`/`hetrf`/`hetrs` (and/or `potrf(Lower)`); (b) skip `xsygvd` migration since legacy `Dsygvd` already emulates identically on CUDA 13.4.

➡️ Yes to both (1) and (2) — uniform capability gate across cuSOLVER drivers (avoiding fragile toolkit-version allowlists and row/col-major `potrf` surprises), clear `Performant`-vs-`Emulated` guidance in `linalg/doc.md`, and `xsygvd` with symbol probe + legacy fallback.

---

❓ **R2-Q4** - **Unifying cuTENSOR (`einsum`/`tensordot`) onto `CudaRuntimeFlags::compute_fallback`**: Today `CudaRuntimeFlags` carries standalone `cutensor_compute_32f: CutensorCompute32F` and `cutensor_compute_64f: CutensorCompute64F` with silent downgrade to strict. Our cuTENSOR 2.8.1 probe showed that on CC 12.0:
- `8XINT8` delivers 4.8–9.5× speedups on `f64`/`c64`;
- `TF32` delivers 1.5–2.5× speedups on `f32`/`c32`;
- `9X16BF` and `4X16F` **silently degrade to bit-identical 10-bit `TF32`** (`diff_32F = 2.43e-4`) on CC 12.0; `3XTF32` runs identical to `32F`; `f64 + 32F` runs identical to `64F`.

Do we **remove** `cutensor_compute_32f`, `cutensor_compute_64f`, `CutensorCompute32F`, `CutensorCompute64F`, and `CutensorComputeMode` outright (crate is unpublished; low-level `cutensor_wrap::compute_desc::desc_*` stay available) and drive `einsum` / `tensordot` from `CudaRuntimeFlags::compute_fallback` with ADR-0016's ordered-fallback + exhaustion contract?

Mapping on cuTENSOR contractions:
- `Effective` / `Pedantic` → strict descriptor (`32F` for `f32`/`c32`/`f16`/`bf16`, `64F` for `f64`/`c64`);
- `Reduced(Tf32)` → `CUTENSOR_COMPUTE_DESC_TF32` (`f32`, `c32`);
- `Reduced(Fp16)` → `CUTENSOR_COMPUTE_DESC_16F` (`f32` only; decline `c32` per header table);
- `Reduced(Bf16)` → `CUTENSOR_COMPUTE_DESC_16BF` (`f32` only; decline `c32`);
- `Reduced(Acc16F)` → `CUTENSOR_COMPUTE_DESC_16F` (`f16` output only; decline `bf16`);
- `Performant` → `8XINT8` on `f64`/`c64` (CC ≥ 9.0, symbol present, falling back to `64F` if plan creation fails), `9X16BF` on `f32`/`c32` **only on CC `10.0 | 10.3`** (else strict `32F` — never silently degrading to TF32!), strict `32F` on `f16`/`bf16`;
- `Emulated` → requires `precision.is_none()` (cuTENSOR has no fixed mantissa control) and `verify_compute == false` (no readback); maps to `8XINT8` on `f64`/`c64` (CC ≥ 9.0, symbol present, non-zero workspace budget) and `9X16BF` on `f32`/`c32` **only on CC `10.0 | 10.3`** (declining on CC 12.0 so it never silently degrades to 10-bit TF32!).

Alternatives: (a) keep `cutensor_compute_32f`/`64f` as an `Option<..>` override alongside `compute_fallback` to retain `TF32x3`/`F16x4`/`64F->32F`; (b) add `Reduction::Tf32x3` / `Reduction::Fp32` variants to `compute_mode::Reduction`.

➡️ Yes — remove `cutensor_compute_32f`/`64f` and unify `einsum`/`tensordot` onto `compute_fallback` with the table above (including the strict CC `10.0 | 10.3` gate on `9X16BF` so CC 12.0 never silently runs 10-bit TF32 under `Emulated`/`Performant`), and keep `cutensor_wrap::compute_desc::desc_*` for low-level callers.

---

❓ **R2-Q5** - **cuTENSOR workspace management (replacing fixed 128 MiB `cutensor_workspace_bytes`)**: Today `cutensor_workspace_bytes` is a fixed 128 MiB `OnceLock` per stream (`flags.rs:10`). Our probe proved that 128 MiB is too small for `8XINT8` (`f64 2048²` needs `308 MiB`; `c64 2048²` needs `600 MiB`), causing cuTENSOR to silently fall back to native `64F`, and that `cutensorEstimateWorkspaceSize` under-reports (`32 MiB`) while only `CUTENSOR_PLAN_REQUIRED_WORKSPACE` after planning against a cap reveals the real need.

Do we **remove `cutensor_workspace_bytes: usize`** (and `DEFAULT_CUTENSOR_WORKSPACE_BYTES`), govern cuTENSOR with the existing `workspace_policy` (default `Auto { cap: 512 MiB }`) and `workspace_oom` flags, and replace `cutensor_workspace_slot: OnceLock` with a **lazy, grow-only, resettable `Mutex<Option<Arc<CudaBuffer<u8>>>>`** on `CudaStreamObj`?
- Plan with `workspace_limit = workspace_policy.cap_bytes()` (and include `cap_bytes` in the plan cache key, matching cuBLASLt's cache key!), then grow the stream's cuTENSOR workspace only to `CUTENSOR_PLAN_REQUIRED_WORKSPACE` (obeying `workspace_oom` shrink ladder if OOM);
- Expose `DeviceCuda::cutensor_workspace_bytes()` and `DeviceCuda::release_cutensor_workspace[_f]()` mirroring GEMM's accessors;
- Also update `cutensor_wrap::one_shot` to read `workspace_policy.cap_bytes()` via the same grow-only slot.

Alternatives: (a) keep a separate `cutensor_workspace_policy: WorkspacePolicy` flag instead of sharing `workspace_policy`; (b) share one single physical `CudaBuffer<u8>` between GEMM and cuTENSOR on `CudaStreamObj` (saves VRAM if both run emulated on one stream, at the cost of coupling `release_gemm_workspace` with cuTENSOR); (c) keep `cutensor_workspace_bytes: usize` and just bump its default from 128 MiB to 512 MiB.

➡️ Yes — remove `cutensor_workspace_bytes`, share the `workspace_policy` / `workspace_oom` config knobs with a separate lazy grow-only `cutensor_workspace_slot` (so non-einsum users allocate 0 bytes), key the plan cache by `cap_bytes`, and add `cutensor_workspace_bytes()` / `release_cutensor_workspace[_f]()`. (Document in `einsum/doc.md` that `c64 2048²` `8XINT8` needs a 1 GiB cap via `WorkspacePolicy::Auto { cap: 1 << 30 }`.)

---

❓ **R2-Q6** - **Calibration findings (`c64` fixed-mantissa erratum & `NaN`/`Inf` → `bits = -1`)**: Our probe showed `c64` + `FIXED` mantissa control passed accurately on both cuBLAS 13.8 and 13.10 on uniform matrices, and that `NaN`/`Inf` inputs preserve IEEE `NaN`/`Inf` via internal native fallback writing `bits = -1` into `MantissaBitCountPointer` (triggering failure under `verify_compute = true`), while subnormals, near-overflow, and `1e12` cancellation emulate cleanly (`bits = 54`).

Do we **not** block `c64` + `FixedMantissaBits` and **not** expose `SetEmulationSpecialValuesSupport` in this round, instead documenting both measured facts (the upstream cuBLAS ≤ 13.10 `c64` fixed-mantissa erratum advisory, and the `NaN`/`Inf` → `bits = -1` interaction with `verify_compute`) in `matmul/doc.md` and `linalg/doc.md`?

➡️ Yes — document both findings clearly without adding an extra special-values knob or blocking `c64` fixed-mantissa control.

---

❓ **R2-Q7** - **`DeviceCuda::compute_capabilities()` API shape**: Now that all four op families are concrete (`Gemm`, `Trsm`, `Cusolver`, `Cutensor`), should `DeviceCuda::compute_capabilities()` (and `_f` twin) be a **pure host/symbol/heuristic query** (zero GPU kernel launches, zero workspace allocations, matching `resolve_matmul`) returning:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ComputeOpFamily { Gemm, Trsm, Cusolver, Cutensor }

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct CapabilityEntry {
    pub op: ComputeOpFamily,
    pub output: OutputType,
    pub policy: ComputePolicy,
    pub supported: bool,
    pub note: &'static str, // e.g. "cuBLASLt/GemmEx/classic", "needs CC 10.0/10.3", "libcutensor not loaded"
}

#[derive(Clone, Debug, PartialEq, Eq)]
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
with `ComputeCapabilities::supports(op, output, policy) -> bool`, `ComputeCapabilities::entry(op, output, policy) -> Option<&CapabilityEntry>`, and a formatted table `Display` impl (so `println!("{}", device.compute_capabilities())` works out of the box on any GPU)?

Alternatives: (a) also add a launching `verify_compute_capabilities_f()` that executes small GPU test kernels to measure live readback; (b) return a nested struct with fixed fields per op family instead of `Vec<CapabilityEntry>`.

➡️ Yes — pure host/symbol query returning `ComputeCapabilities` with `ComputeOpFamily`, `CapabilityEntry`, `supports(...)`, and a table `Display` impl. No launching variant needed since `verify_compute = true` already verifies real workloads.

---

❓ **R2-Q8** - **Documentation, ADR, and skill updates**: Per R1-Q1, `book/` stays deferred while `linalg/doc.md` must be well-written. Do we ship all of the following documentation updates in Step 4 of the branch?
1. **`linalg/doc.md`**: full new section on compute policies for `trsm`, cuSOLVER (`Performant` vs `Emulated` guidance, `Xsytrs`/`Xgesvd` EAGER caveats, `Xpotrf` triangle note, `verify_compute` matrix, `XWorkspace` independence from `workspace_policy`), `pinv`/`matrix_power` inheritance, and `trace_linalg`.
2. **`einsum/doc.md`**: rewrite the compute-modes and workspace sections for unified `compute_fallback`, `WorkspacePolicy`, the CC 10.0/10.3 `9X16BF` gate, and the `8XINT8` workspace sizing note (`f64` 308 MiB / `c64` 600 MiB at 2048²).
3. **`cusolver_wrap/doc.md`** & **`matmul/doc.md`**: fix the stale "does not use X API / no math mode" note in `cusolver_wrap/doc.md:36–38`, add `c32` TF32, and add the calibration notes (`NaN`/`Inf` → `bits = -1`, cuBLAS `c64` fixed-mantissa erratum advisory, `compute_capabilities()`).
4. **ADR & skill**: add **ADR-0017** (`rstsr-agents/adr/adr-0017-cuda-linalg-cutensor-compute-policy.md` **with** its `book/dev/adr/adr-0017-cuda-linalg-cutensor-compute-policy.mdx` symlink!) recording the linalg + cuTENSOR extension and the `XWorkspace` separation, and correct the stale P15 "`?trsm` ignores math mode" line in `adr-0013-cuda-linalg-tier.md` and `rstsr-agents/skills/cuda-linalg-translation/SKILL.md`.

Alternatives: (a) amend ADR-0016 in place instead of adding ADR-0017; (b) leave ADR-0013 untouched and only note the supersession in ADR-0017.

➡️ Yes — update all four crate `doc.md` files, add ADR-0017 with its `book/dev/adr/` symlink, and add a brief forward note in ADR-0013 + update `cuda-linalg-translation/SKILL.md` so no agent follows the stale P15 `trsm` claim.

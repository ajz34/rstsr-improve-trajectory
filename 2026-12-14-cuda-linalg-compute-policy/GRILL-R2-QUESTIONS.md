# Grilling round 2 — linalg & cuTENSOR compute-policy design (post-probe)

Date: 2026-12-14. Agent-authored. Answers go in `GRILL-R2-ANSWERS.md` (user-owned; the agent never
creates or edits an answers file).

Round 1 was answered **on screen**; the answers are transcribed below as clearly-marked
agent-authored background, per the repository convention.

> **Revision 2 (same day).** After revision 1 of this file was shown on screen, the user directed:
> the probed card (a GeForce RTX 5070 Laptop, compute capability `12.0`) is not representative of
> scientific cards such as H100, a HIP backend is planned, and the policy must be **rule-based** —
> derived by rule, with performance only a secondary consideration — and not overfitted to the
> probed device. Every revision-1 question was re-examined against that direction. The changes are
> listed under "What changed in revision 2". Probe timings are kept only as evidence that a rule is
> needed; no threshold, allowlist or default below is derived from this card's measurements.

## Background — round 1 as answered (agent-authored transcription)

| R1 | decision |
|---|---|
| Q1 scope | **Modified.** cuTENSOR (`einsum`/`tensordot`) is **in scope** for this campaign (cuTENSOR 2.8.1 installed at `/home/a/Software/libcutensor-2.8.1-cuda13`, now recorded in `AGENTS.local.md`). `book/` stays deferred; `linalg/doc.md` (plus `einsum/doc.md` / `cusolver_wrap/doc.md`) must be supplemented and well-written. Unimplemented linalg/BLAS remain out of scope. |
| Q2 venue/staging | **Accepted** (expanded to include a cuTENSOR step on `261214/cuda-linalg-compute-policy`, uncommitted until instructed). |
| Q3 shared `compute_fallback` | **Accepted.** One shared `CudaRuntimeFlags::compute_fallback` with strict exhaustion and no per-op linalg policy entries. |
| Q4 `Pedantic` on cuSOLVER | **Accepted.** Served as explicit `CUSOLVER_DEFAULT_MATH`, deterministic mode orthogonal. |
| Q5 cuSOLVER `Emulated` & `verify_compute` | **Accepted.** Gated by runtime symbol probes + version + compute capability; declined when `verify_compute == true`. |
| Q6 composite routines | **Accepted.** Per-driver-call resolution. |
| Q7 `Xsygvd` migration | **Accepted.** |
| Q8 `CusolverHandle` mutex & scope | **Accepted**, with a caveat leading into Q9: user noted cuSOLVER's buffer size is likely the LAPACK work buffer itself rather than GEMM's workspace budget. |
| Q9 cuSOLVER `XWorkspace` vs `workspace_policy` | **Modified / open for R2.** User suspected cuSOLVER buffer policy should NOT be tied to GEMM's workspace policy. **Step 1 probe confirmed it** (see R2-Q1). |
| Q10 observability | **Accepted.** `trace_linalg: bool` + `DeviceCuda::compute_capabilities()`, no per-routine `resolve_*`. |
| Note (CUDA 12.8.2) | CUDA 12.8.2 is installed at `/usr/local/cuda-12.8` (now recorded in `AGENTS.local.md`) for checking pre-13 behaviour (`cuBLAS 120805`, `cuSOLVER 11703`, no emulation APIs). |

## What changed in revision 2

| Question | Revision 1 (device-fitted) | Revision 2 (rule-based) |
|---|---|---|
| R2-Q1 | decouple cuSOLVER work buffer | unchanged (already a rule) |
| R2-Q2 | `WorkspacePolicy::None` allowed `Emulated` on `trsm` because `Dtrsm` was measured fast on the library pool; `Pedantic` pinned `CUBLAS_PEDANTIC_MATH` | `None` refuses `Emulated` on `trsm`, same rule as GEMM; `Pedantic` on BLAS-3 leaves the handle untouched and is documented as a no-op (new finding 9) |
| R2-Q3 | uniform gate, plus "`Performant` is the recommended linalg policy" from this card's timings | uniform gate kept; **no policy is recommended**; `Performant` needs the proof rule of R2-Q8 |
| R2-Q4 | remove standalone cuTENSOR knobs; `Performant` mapped to `9X16BF` on CC `10.0 \| 10.3` | removal kept (API-ownership rule); descriptor mappings re-asked in R2-Q8; **no CC equality list is shipped** |
| R2-Q5 | replace the fixed 128 MiB by `workspace_policy` | unchanged in substance; stated as "one workspace regime", with no size tuned to this card |
| R2-Q6 | calibration facts | unchanged |
| R2-Q7 | `ComputeCapabilities` flat entries | shape kept; renamed to make explicit that it reports **resolvable**, not fast |
| R2-Q8 | (was the documentation question) | new question: **how `Performant` is served without timing data**; documentation moved to R2-Q9 |

## Summary of Step 1 hardware probe findings (full tables in `probe/RESULTS.md`)

Measured on a GeForce RTX 5070 Laptop (CC 12.0), CUDA 13.4 (`cuBLAS 130800`, `cuSOLVER 12304`),
CUDA 13.5 (`cuBLAS 131000`), and cuTENSOR 2.8.1 (`20800`). The timings are this card's. The
findings marked **(rule)** hold by API contract and are the only ones used for design.

1. **(rule) `trsm`**: `Strsm`/`Ctrsm` ignore TF32 at `N = 256` and honor it from `N = 1024` up, so the vendor decides per shape whether a math mode changes the kernel. `Dtrsm`/`Ztrsm` honor FP64 fixed-point emulation with a working retained-mantissa readback (`bits = 61..68` dynamic, `40` fixed).
2. **(rule) `?syrk`**: classic `Ssyrk`/`Dsyrk`/`Zsyrk` ignore every arithmetic-changing mode up to `N = 4096` (`diff = 0`, readback sentinel untouched), and cuBLASLt `FILL_MODE` SYRK returns `NOT_SUPPORTED`. PR #198's `syrk.rs` needs **no change**.
3. **(rule) cuSOLVER `*_bufferSize` is the LAPACK work buffer**: unchanged on `Xpotrf`/`Xsyevd`/`Xsygvd`/`Xgesvd`/`Xsytrf`/`Xhetrf`, `+0.02 MiB` on `Xgetrf` 512, `16 → 32 MiB` on `Xgeqrf` 4096. cuSOLVER manages its internal cuBLAS emulation workspace itself.
4. **(rule) cuSOLVER engagement is a per-routine vendor decision**: on this toolkit `Xgetrf`, `Xgetrs`, `Xgeqrf`, legacy `orgqr`, `Xsyevd`, `Xsygvd` and legacy `sygvd` engage; `Xsytrf`, `Xhetrf`, `Xhetrs` and `Xpotrf(Lower)` stay bit-identical to native; `Xsytrs` and `Xgesvd` engage but run much slower under `EAGER` on this card.
5. **(rule) status is not proof**: `cusolverDnSetMathMode(CUSOLVER_FP32_EMULATED_BF16X9_MATH)` returns success on CC 12.0 and then runs bit-identical native FP32. cuSOLVER has no capability bit and no readback pointer.
6. **(rule) cuTENSOR falls back silently**: `8XINT8` runs native `64F` (`ws_act = 0`, `diff = 0`) when the workspace given to `cutensorCreatePlan` is too small. On CC 12.0, `9X16BF` and `4X16F` succeed with status 0 and execute bit-identical 10-bit `TF32` (`2.4e-4` vs FP32). `3XTF32` runs identical to `32F`, and `f64 + 32F` identical to `64F`. `cutensorEstimateWorkspaceSize` under-reports (`32 MiB` reported where the plan needed `308` or `600 MiB`).
7. **(timing, this card only)** `8XINT8`: 8.1× on `f64 2048²` (308 MiB), 9.5× on `c64 2048²` (600 MiB), 4.8× on a 4-D non-GEMM contraction (115 MiB). `TF32`: 1.5–2.5× on `f32`/`c32`. FP64 emulation on `Dtrsm 4096²`: 3.7–6.6×. `Xgetrs`: up to 4.9×.
8. **(calibration)** `c64` with fixed mantissa was accurate on cuBLAS 13.8 and 13.10 in this probe. `NaN`/`Inf` operands make emulated GEMM fall back internally and write `bits = -1`, which `verify_compute` reports as a failure.
9. **(rule, found while re-examining the questions)** On this card `CUBLAS_PEDANTIC_MATH` leaves `cublasStrsm`/`cublasDtrsm` **bit-identical to `CUBLAS_DEFAULT_MATH`** at every probed size, and makes `cublasCtrsm` slower (`2048²`: 5.6 vs 4.7 ms). So P15's "`?trsm` ignores math mode" is wrong for TF32 (`N ≥ 1024`) and for FP64 emulation (all sizes), but right that pedantic does not change the result: pinning pedantic on BLAS-3 buys no accuracy. One card only; recorded as a reason not to hardcode.
10. **(rule) HIP**: `hipBLASLt`/`hipSOLVER` do not export the cuBLAS/cuSOLVER emulation controls (`cublasSetEmulationStrategy`, `cusolverDnSetFixedPointEmulation*`, the cuBLASLt emulation descriptor). The shared vocabulary has to live at the `ComputePolicy` level, with a per-backend "ask" that may be empty.

## The rules revision 2 is built on

- **R-a (vocabulary is vendor-neutral)**: `ComputePolicy`, `OutputType`, `compute_fallback`, strict exhaustion and `XWorkspace` independence are backend-agnostic. Nothing in `compute_mode.rs` names a vendor symbol, version or architecture.
- **R-b (fit is a positive vendor fact)**: a non-default policy *fits* an op family only when the vendor proves it for that call: a library capability bit (cuBLASLt `CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT`), a successful control plus a positive engagement signal, or a retained-mantissa readback. Status success alone is not a fit.
- **R-c (no per-card tables)**: no shape thresholds, per-routine allowlists or `compute capability == (x, y)` lists derived from measurements are shipped in code. A compute-capability check appears only as the *vendor-documented architecture requirement* of a feature (for example fixed-point emulation needs Ampere or newer), and only until the vendor offers a runtime query.
- **R-d (performance is not a correctness input)**: which kernel is faster is decided by the vendor library, never by rstsr timing. rstsr's `Performant` only *asks* the vendor to use emulation when it estimates a win, and still requires proof of engagement where the policy promises emulation.
- **R-e (the backend answers through one seam)**: each backend implements one small "what can serve this policy for this call" question. CUDA answers with symbol, version and capability probes; a future HIP backend answers with its own (today nothing beyond `Effective`); the fallback list advances or errors exactly as on CUDA.

---

❓ **R2-Q1** - **Decouple cuSOLVER `XWorkspace` from GEMM `WorkspacePolicy` (closes R1-Q9)**: `*_bufferSize` is the mandatory LAPACK work buffer (finding 3). It is not a tuning budget, so the GEMM notions of "cap" and "does not fit" do not apply to it.

Keep cuSOLVER `XWorkspace` **completely independent** of `CudaRuntimeFlags::workspace_policy` and `workspace_oom`: always allocate what `*_bufferSize` asks, per call from the stream pool, under the `CusolverHandle` lock from R1-Q8; and document in `linalg/doc.md` that `workspace_policy` governs cuBLAS/cuTENSOR workspaces only?

➡️ Yes — decouple, and document. (Backend-neutral: the LAPACK work-buffer concept exists in hipSOLVER/rocSOLVER too.)

---

❓ **R2-Q2** - **`trsm` wiring as a pure mapping of the shared vocabulary**: Wire `driver_impl/cublas/blas3/trsm.rs` to `compute_fallback` through `cublas_wrap::with_compute_scope`, reusing **the GEMM gate** (same vendor-documented CC requirement, same version thresholds `CUBLAS_VERSION_FIXEDPOINT`/`CUBLAS_VERSION_BF16X9`, same symbol probes) so `trsm` cannot drift from GEMM:

| policy | `f32` / `c32` | `f64` / `c64` |
|---|---|---|
| `Effective` | handle untouched | handle untouched |
| `Pedantic` | handle untouched; documented no-op on BLAS-3 (finding 9) | handle untouched; documented no-op |
| `Reduced(Tf32)` | `CUBLAS_TF32_TENSOR_OP_MATH`, a permission the vendor may ignore per shape | does not fit |
| `Reduced(Fp16 \| Bf16 \| Acc16F)` | does not fit (no classic BLAS-3 math mode converts inputs) | does not fit |
| `Performant` | per R2-Q8 | per R2-Q8 |
| `Emulated` | does not fit on `c32`; `f32`: BF16x9 + `EAGER` under the GEMM gate | fixed-point + `EAGER`, optional `FixedMantissaBits`, live `verify_compute` readback (it works on `Dtrsm`/`Ztrsm`) |

plus:
- `WorkspacePolicy::None` **refuses `Emulated` on `trsm`**, the same rule as GEMM (an emulated rule requires a user-provided workspace);
- `Reduced(Tf32)` is admitted for `OutputType::C32` **in every family** (GEMM, `trsm`, cuTENSOR): complex FP32 tensor-core paths exist in all three, and `C32` is its own rule key, so no `F32` rule is affected;
- `matmul/drivers/syrk.rs` stays **unchanged** (finding 2).

No `trsm`-specific capability logic is added: one shared gate helper serves GEMM-classic, `trsm` and `compute_capabilities()`.

➡️ Yes — wire `trsm` by this table: `Pedantic` a documented no-op on BLAS-3, `None` refusing `Emulated`, `Reduced(Tf32)` for `C32` everywhere, one shared gate helper, `syrk.rs` untouched.

---

❓ **R2-Q3** - **cuSOLVER: one uniform capability gate, no per-routine allowlist, no recommendation**: Finding 4 says engagement is the vendor's per-routine decision and can change with any toolkit, so an allowlist would encode this card × this toolkit. Refusing `Xpotrf(Lower)` would make `cholesky` succeed on row-major and error on column-major, because the driver flips the triangle between layouts.

Apply **one uniform gate to every cuSOLVER driver** (X and legacy):
- `Effective`: touch nothing;
- `Pedantic`: explicit `CUSOLVER_DEFAULT_MATH` (R1-Q4);
- `Reduced(..)`: does not fit (no such math mode exists);
- `Performant` / `Emulated` on `f64`/`c64`: need the symbols `cusolverDnSetMathMode` + `cusolverDnSetEmulationStrategy`, loaded `cusolverGetVersion >= 12200`, and the vendor-documented CC ≥ 8.0; `Emulated` additionally needs `verify_compute == false` (R1-Q5);
- `Performant` / `Emulated` on `f32`/`c32`: need the symbols, loaded version ≥ `12007`, and the vendor-documented CC `10.0 | 10.3` — only because the vendor documents BF16x9 as a Blackwell feature and offers no runtime query (R-c).

`trace_linalg` prints the resolved mode per call. No policy is called "recommended" for linalg in code or docs on the basis of this card; `linalg/doc.md` states the rule and points at `trace_linalg` and `compute_capabilities()`.

➡️ Yes — uniform gate; `verify_compute` refuses cuSOLVER `Emulated`; CC checks only where the vendor documents them and gives no query; no allowlist; no device-derived recommendation.

---

❓ **R2-Q4** - **Unifying cuTENSOR (`einsum`/`tensordot`) onto `compute_fallback`: API part**: `cutensor_compute_32f`/`64f` are two more standalone knobs keyed by dtype that silently downgrade to strict. That duplicates `compute_fallback` and contradicts ADR-0016.

Remove `cutensor_compute_32f`, `cutensor_compute_64f`, `CutensorCompute32F`, `CutensorCompute64F` and `CutensorComputeMode` outright (crate unpublished; low-level `cutensor_wrap::compute_desc::desc_*` stay), and drive `einsum`/`tensordot` from `CudaRuntimeFlags::compute_fallback` with the ordered-fallback and exhaustion contract?

Baseline mapping (`Performant` is R2-Q8):
- `Effective`/`Pedantic` → strict descriptor (`32F` for `f32`/`c32`/`f16`/`bf16`, `64F` for `f64`/`c64`);
- `Reduced(Tf32)` → `TF32` on `f32`/`c32`; `Reduced(Fp16)`/`Reduced(Bf16)` → `16F`/`16BF` on `f32` only; `Reduced(Acc16F)` → `16F` on `f16` only;
- `Emulated` → requires `precision.is_none()` and `verify_compute == false`, and is served only where engagement is provable (R2-Q8).

➡️ Yes — remove the standalone cuTENSOR knobs and unify on `compute_fallback` with this baseline mapping.

---

❓ **R2-Q5** - **cuTENSOR workspace: one workspace regime for all op families**: cuTENSOR has a fixed 128 MiB slot today (`cutensor_workspace_bytes`). That is a magic number, and finding 6 shows that too little workspace makes cuTENSOR fall back silently, whatever the number is.

Remove `cutensor_workspace_bytes` and `DEFAULT_CUTENSOR_WORKSPACE_BYTES`. Govern cuTENSOR by the existing `workspace_policy` (default `Auto { cap: 512 MiB }`, the ceiling GEMM already uses, **not** a number tuned here) and `workspace_oom`, with a lazy grow-only `Mutex<Option<Arc<CudaBuffer<u8>>>>` slot on `CudaStreamObj` (a separate physical buffer from GEMM's). Key the plan cache by `cap_bytes()`, as the cuBLASLt cache already is. Add `cutensor_workspace_bytes()` and `release_cutensor_workspace[_f]()` accessors mirroring GEMM's, and make `cutensor_wrap::one_shot` read `workspace_policy.cap_bytes()` too.

➡️ Yes — one workspace regime (`workspace_policy` + `workspace_oom`) for cuBLAS, cuBLASLt, `trsm` and cuTENSOR, with its own lazy grow-only slot.

---

❓ **R2-Q6** - **Calibration facts to document, no new knobs**: Document in `matmul/doc.md` and `linalg/doc.md`: (a) the upstream advisory that cuBLAS ≤ 13.10 (except 13.8.2) may give incorrect results for FP64 emulation + `FIXED` mantissa + `Complex<f64>`; (b) that `NaN`/`Inf` operands make emulated GEMM fall back internally, which `verify_compute` reports as `bits = -1`. Block nothing and add no special-values knob?

➡️ Yes — document both; no new knob, no block.

---

❓ **R2-Q7** - **`compute_capabilities()` reports what is resolvable, not what is fast**: A pure host/symbol query (no GPU launch, no allocation) that calls the **same gate helpers** the drivers call, so the report cannot disagree with what a call would do:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ComputeOpFamily {
    Gemm,
    Trsm,
    Cusolver,
    Cutensor,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct CapabilityEntry {
    /// Op family the entry describes.
    pub op: ComputeOpFamily,
    /// Output storage type the rule would be keyed on.
    pub output: OutputType,
    /// Policy in question (a fixed mantissa count does not change the verdict).
    pub policy: ComputePolicy,
    /// The rule admits the call: it would not be declined for capability reasons.
    /// Not a promise that emulation engages or that the call is faster.
    pub resolvable: bool,
    /// Why not, or which vendor control serves it.
    pub note: &'static str,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ComputeCapabilities {
    /// Device name as the driver reports it.
    pub device_name: String,
    /// Compute capability `(major, minor)`.
    pub compute_capability: (i32, i32),
    /// `cublasGetVersion_v2` of the loaded library, if any.
    pub cublas_version: Option<i32>,
    /// `cublasLtGetVersion` of the loaded library, if any.
    pub cublaslt_version: Option<usize>,
    /// `cusolverGetVersion` of the loaded library, if any.
    pub cusolver_version: Option<i32>,
    /// `cutensorGetVersion` of the loaded library, if any.
    pub cutensor_version: Option<usize>,
    /// One entry per (`op`, `output`, `policy`) with every policy except `Reduced` variants that fit nowhere.
    pub entries: Vec<CapabilityEntry>,
}
```

with `supports(op, output, policy) -> bool`, `entry(op, output, policy) -> Option<&CapabilityEntry>` and a table `Display`.

➡️ Yes — a rule-level `ComputeCapabilities` built from the shared gate helpers, documented as "resolvable, not fast".

---

❓ **R2-Q8** - **How `Performant` is served without timing data (the rule-vs-timing split)**: `Performant`'s meaning is "vendor may use accuracy-preserving emulation when it estimates a win". On CUDA the vendor's only runtime signals are the capability bit, the control status and the readback, and findings 5 and 6 show that success alone is not engagement. So every (family, policy) pair falls into exactly one of three classes:

1. **provably engaging**: a capability bit or readback exists for the call (cuBLASLt emulation bit; classic `Dtrsm`/`Ztrsm`/`GemmEx` f64 readback). Serve; `verify_compute` can verify it.
2. **provably native**: the vendor reports no emulation for this call (cuBLASLt heuristic without the bit; cuTENSOR plan whose required workspace is zero for an emulation descriptor). Decline; the fallback list advances.
3. **unobservable**: the control succeeds and nothing reports engagement (cuSOLVER; classic BLAS-3 under `PERFORMANT`; cuBLAS classic `f32` BF16x9 which has no readback). Serve as *asked*, and **refuse when `verify_compute == true`**, because the flag is a proof contract.

Serve `Performant` as:
- **GEMM (cuBLASLt)**: unchanged.
- **cuBLAS classic / `trsm`, `f64`/`c64`**: fixed-point math + `PERFORMANT` strategy under the Q2 gate; unobservable, so refused under `verify_compute`; `trace_*` reports `asked`.
- **cuSOLVER**: emulated math + `PERFORMANT` under the Q3 gate; unobservable, so refused under `verify_compute`; no routine blocked or recommended.
- **cuTENSOR, `f64`/`c64`**: try an `8XINT8` plan and keep it only if `CUTENSOR_PLAN_REQUIRED_WORKSPACE > 0` (a native plan uses zero), else fall through to the next rule. `Emulated` uses the same proof and is declined when `verify_compute == true` (no readback exists).
- **cuTENSOR, `f32`/`c32`**: `Performant` and `Emulated` **do not fit**. `9X16BF` and `4X16F` are not mapped from the vocabulary at all: they silently degrade to TF32 on hardware where the feature is absent, and no runtime query exists to tell the cases apart. They stay reachable through the low-level `cutensor_wrap::compute_desc::desc_*` only.

With this rule no timing-derived decision remains in the design. The order within `compute_fallback` is entirely the user's.

➡️ Yes — one `Performant` definition for all families, with the three-class rule: provably engaging → served; provably native → declined; unobservable → asked, and refused under `verify_compute`. No shape threshold, no CC list, no routine allowlist, and no descriptor that is known to degrade silently.

---

❓ **R2-Q9** - **Documentation, ADR, and skill updates**: `book/` is deferred (R1-Q1); `linalg/doc.md` must be well-written. Ship, in the last step of the branch:
1. **`linalg/doc.md`**: a full compute-policy section: the vocabulary, the uniform cuSOLVER gate, per-driver-call resolution on composite routines, `XWorkspace` independence from `workspace_policy`, the `verify_compute` matrix, `trace_linalg`, and a short "what the rule does not promise" part (no speed guarantee, no engagement guarantee where the vendor is unobservable, no per-routine list).
2. **`einsum/doc.md`**: rewrite the compute-mode and workspace sections for the unified `compute_fallback`, `WorkspacePolicy`, the proof rule for `8XINT8`, the workspace sizing examples (`f64 2048²` needed 308 MiB and `c64 2048²` 600 MiB on the probed card), and the new accessors.
3. **`cusolver_wrap/doc.md`** and **`matmul/doc.md`**: fix the stale "does not use X API / no math mode" note in `cusolver_wrap/doc.md`, add `c32` TF32, and add the calibration notes.
4. **ADR-0017** (`rstsr-agents/adr/adr-0017-cuda-linalg-cutensor-compute-policy.md` **with** its `book/dev/adr/adr-0017-cuda-linalg-cutensor-compute-policy.mdx` symlink): records the vendor-neutral vocabulary, the proof rule (R-b), the no-per-card-tables rule (R-c) with the HIP backend as the stated reason, and the `XWorkspace` separation. Add a forward note to ADR-0013 and correct the stale P15 "`?trsm` ignores math mode" line in ADR-0013 and `rstsr-agents/skills/cuda-linalg-translation/SKILL.md`.

➡️ Yes — update the four crate `doc.md` files, add ADR-0017 with its `book/dev/adr/` symlink, and correct the stale `trsm` claim in ADR-0013 and `cuda-linalg-translation/SKILL.md`.

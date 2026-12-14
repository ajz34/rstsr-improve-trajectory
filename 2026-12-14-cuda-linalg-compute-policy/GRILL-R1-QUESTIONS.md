# Grilling round 1 — extending CUDA compute policies to linalg routines

Date: 2026-12-14. Agent-authored. Answers go in `GRILL-R1-ANSWERS.md` (user-owned; the agent never
creates or edits an answers file).

Grilled: extending PR #198's runtime compute-policy framework (`rstsr_cuda::compute_mode`,
`CudaRuntimeFlags::compute_fallback`, ADR-0016) to `rstsr-cuda`'s existing linalg routines
(cuSOLVER, cuBLAS `trsm`, `?syrk`, composite entries) and the accompanying probe/calibration plan.
Unimplemented linalg/BLAS routines (`eig`, `expm`, `lstsq`, `gemv`, `syhemm`, batched tier) are
already out of scope. Answer `yes` to accept each recommendation, or write your own.

## State of the tree

- Nothing outside this directory has been modified; no implementation has started.
- Hardware probing (Step 1) has **not** run yet; questions that depend on measured numbers
  (which cuSOLVER/`trsm`/`syrk` routines actually engage emulation, workspace growth, `trsm`
  256-vs-4096 reconciliation, `c64` fixed-mantissa erratum) are deliberately parked for **round 2**
  after the Step 1 probe runs.

## Facts established for this round (verified against current code and CUDA 13.1–13.5 headers)

- **Installed toolkits on this host**: CUDA `13.1`, `13.2`, `13.4` (`/usr/local/cuda`), and `13.5`.
  `libcutensor` is **not** installed on this machine (`ldconfig -p` finds none).
- **cuSOLVER version progression (verified from `/usr/local/cuda-13.{1,2,4,5}/include/cusolver_common.h` and `cusolverDn.h`)**:
  - `CUSOLVER_VERSION = MAJOR * 1000 + MINOR * 100 + PATCH` (note `* 1000`, unlike cuBLAS's `* 10000`).
  - CUDA 13.1 (`12007`): `CUSOLVER_FP32_EMULATED_BF16X9_MATH = 2` and `cusolverDnSetEmulationStrategy` only; **no FP64 fixed-point emulation**.
  - CUDA 13.2 (`12200`): adds `CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH = 4`, `CUSOLVER_FP32_FP64_EMULATED_MATH = 6`, `cusolverDnSetFixedPointEmulation{MantissaControl,MaxMantissaBitCount,MantissaBitOffset}`, `cusolverDnSetEmulationSpecialValuesSupport`, and `cusolverDnXsygvd`.
  - CUDA 13.4 (`12304`, cuBLAS `130800`): adds `cusolverDnX{sytrf,hetrf,hetrs}` (already probed in `cusolver_wrap/x_symbol.rs`).
  - CUDA 13.5 (`12401`, cuBLAS `131000`): same emulation API surface.
- **`cusolverMathMode_t` has no `PEDANTIC` and no `TF32` member** (only `DEFAULT = 1`, `FP32_EMULATED_BF16X9 = 2`, `FP64_EMULATED_FIXEDPOINT = 4`, `FP32_FP64_EMULATED = 6`), and cuSOLVER documents that cuBLAS environment variables do not affect cuSOLVER's internal cuBLAS handles.
- **cuSOLVER has NO mantissa readback pointer and NO algorithm capability bit**: `cusolverDn.h` exposes no `MantissaBitCountPointer` API and no cuBLASLt-style `FLOATING_POINT_EMULATION_SUPPORT` query.
- **`CusolverHandle` has no lock today** (`cusolver_wrap/handle.rs:12`: `pub(crate) type CusolverHandle = DnHandle`), whereas `CublasHandle` holds `api: Mutex<()>`. Mutating cuSOLVER handle math mode / emulation controls on a shared per-stream handle is not thread-safe without a lock, and cuSOLVER documents that `*_bufferSize` depends on math mode and emulation strategy.
- **Current `rstsr-cuda` cuSOLVER drivers**: 8 routines already use the `X` API (`xpotrf`, `xgetrf`, `xgetrs`, `xgeqrf`, `xsyevd`, `xgesvd`, `xsytrf`/`xhetrf`, `xsytrs`/`xhetrs`); only `orgqr` (no `Xorgqr` exists in cuSOLVER), `sygvd` (`cusolverDnXsygvd` exists in 13.2+), and the legacy `sytrf` fallback use typed legacy entries.
- **Current `trsm` contradiction**: `2026-12-03-cuda-linalg/COMPUTE-MODES.md` measured `cublasStrsm` at `N = 4096` honoring `CUBLAS_TF32_TENSOR_OP_MATH` (−11% to −25% time, residual `1.6e-7 → 9.9e-5`), whereas P15 (`PROBES.md:459–493`) measured `N = 256, RHS = 32` as bit-identical and dropped the pedantic pin (`driver_impl/cublas/blas3/trsm.rs:67` calls `with_math_mode(blas, None, ...)`).
- **Composite entries already reading `compute_fallback`**: `pinv` (`ref_impl_blas.rs:743`) and `matrix_power` (`func_impl/matrix_power.rs:46–67`) call `matmul_f`, so their GEMM steps already follow `compute_fallback` while their `Xgesvd`/`inv` steps stay native.
- **NVIDIA vendor erratum**: cuSOLVERMp 0.10.0 release notes report a cuBLAS bug in cuBLAS ≤ 13.10 (except 13.8.2) where FP64 emulation + `FIXED` mantissa control + complex double (`c64`) can produce incorrect results.

---

❓ **Q1** - **Scope boundary of this campaign (what is IN vs split out)**: Beyond excluding unimplemented linalg/BLAS routines (already ruled out), should this campaign cover **only**:
1. Step 1 hardware probe (`trsm`, `?syrk`, all existing cuSOLVER drivers, and the `c64` fixed-mantissa erratum + special-value calibration),
2. wiring `compute_fallback` into `trsm` (+ `?syrk` if probe shows a win) and existing cuSOLVER drivers (+ `Xsygvd` route),
3. tests for `pinv`/`matrix_power` policy behavior + stale-doc cleanups + ADR/skill updates, and
4. the runtime capability probe (`compute_capabilities()`) and benchmark numbers in this trajectory dir —

while **deferring** (a) cuTENSOR (`einsum`/`tensordot`) policy unification (since `libcutensor` is not installed on this machine and cannot be hardware-tested here) and (b) the user-facing `book/` chapter to separate follow-up tasks?

Alternatives: (a) include cuTENSOR unification in this same campaign (compile/unit-test only here, hardware-test on CI or another machine); (b) include the user-facing `book/` chapter here; (c) drop `compute_capabilities()` from this campaign too and keep this PR strictly linalg drivers + probes.

➡️ Yes — keep this campaign focused on existing linalg (`trsm` + `?syrk` + cuSOLVER + `pinv`/`matrix_power` tests), probes/calibration, and `compute_capabilities()`; split cuTENSOR unification (needs `libcutensor`) and the user-facing `book/` chapter into separate follow-up tasks.

---

❓ **Q2** - **Venue, branch, and staging**: Do we run all probes and benchmarks inside this trajectory folder (`2026-12-14-cuda-linalg-compute-policy/`, autonomous commits allowed), implement the crate changes directly in `rstsr/crates-device/rstsr-cuda` on a new branch `261214/cuda-linalg-compute-policy` (left uncommitted until you explicitly instruct), and stage the implementation in four independently compiling/green steps?

1. `trsm` (and `?syrk` if Step 1 probe warrants) wired to `compute_fallback` via `cublas_wrap::with_compute_scope`;
2. `cusolver_wrap` locked handle, symbol probes, compute scope, and `xsygvd` route (behaviour-preserving under default `[Effective]`);
3. cuSOLVER drivers wired to `compute_fallback` (+ `trace_linalg` if accepted in Q10);
4. `compute_capabilities()`, `pinv`/`matrix_power` policy tests, hardware linalg policy tests, stale-doc fixes, ADR/skill updates.

➡️ Yes — probes/measurements in this trajectory folder, implementation on `261214/cuda-linalg-compute-policy` uncommitted until instructed, four independently green steps.

---

❓ **Q3** - **One shared `compute_fallback` vs a separate linalg policy list**: In the GEMM grill (`2026-12-11-gemm-computetype-route` R2-Q9), we provisionally agreed that linalg reads the same `CudaRuntimeFlags::compute_fallback` vector, with no per-op policy entries (`trsm_with_policy`, etc.) and with exhaustion erroring just like GEMM. Now that we are applying it to cuSOLVER — which supports neither `Reduced(Tf32/Fp16/Bf16)` nor `Reduced(Acc16F)` — a concrete consequence is that a device configured with `[Reduced(Tf32)]` alone (no trailing `Effective`) will **error** on cuSOLVER calls unless the user writes `[Reduced(Tf32), Effective]` or uses a separate `DeviceCuda`.

Do we **keep** the single shared `CudaRuntimeFlags::compute_fallback` with strict exhaustion (preserving R2-Q9 and ADR-0016, no second `linalg_compute_fallback` field, and no per-call linalg policy entries)?

Alternatives: (a) add `linalg_compute_fallback: Option<Vec<ComputeRule>>` (`None` inherits `compute_fallback`, `Some` overrides); (b) keep one `compute_fallback` but silently fall back to `Effective` on cuSOLVER for unsupported policies (breaks ADR-0016's exhaustion contract).

➡️ Yes — keep one shared `CudaRuntimeFlags::compute_fallback` with strict exhaustion and no per-call linalg policy entries. The ordered fallback vector exists specifically so `[Reduced(Tf32), Effective]` or `[Emulated, Effective]` expresses cross-op fallback cleanly without introducing split-brain flags (which is the problem `cutensor_compute_*` currently has).

---

❓ **Q4** - **How `ComputePolicy::Pedantic` maps to cuSOLVER**: `cusolverMathMode_t` has no `PEDANTIC` constant (only `DEFAULT`, `FP32_EMULATED_BF16X9`, `FP64_EMULATED_FIXEDPOINT`, `FP32_FP64_EMULATED`). Under `CUSOLVER_DEFAULT_MATH`, `f32` runs plain FP32 (no TF32) and `f64` runs native FP64, and cuBLAS environment variables do not reach cuSOLVER's internal handles.

Should cuSOLVER **serve** `ComputePolicy::Pedantic` by explicitly setting `CUSOLVER_DEFAULT_MATH` inside the handle scope (keeping `cusolverDnSetDeterministicMode` orthogonal, since determinism ≠ arithmetic precision), so that `ComputeRule::for_all(ComputePolicy::Pedantic)` works seamlessly across GEMM, `trsm`, and cuSOLVER?

Alternatives: (a) decline `Pedantic` on cuSOLVER ("no pedantic math mode"), forcing callers to write `[Pedantic, Effective]`; (b) map `Pedantic` to `CUSOLVER_DEFAULT_MATH` **plus** `CUSOLVER_DETERMINISTIC_RESULTS` (changes performance characteristics and conflates two vendor axes).

➡️ Yes — serve `Pedantic` on cuSOLVER as explicit `CUSOLVER_DEFAULT_MATH`, leaving deterministic mode untouched/orthogonal. That matches ADR-0016's contract for `Pedantic` (environment-proof, non-emulated, non-reduced arithmetic, not bitwise IEEE equivalence) and prevents `for_all(Pedantic)` from breaking every linalg call.

---

❓ **Q5** - **`Emulated` enforcement and `verify_compute` on cuSOLVER (no capability bit, no mantissa readback)**: Unlike cuBLAS/cuBLASLt, cuSOLVER exposes neither an algorithm emulation-capability bit nor a `MantissaBitCountPointer` readback.

Do we enforce `Emulated` on cuSOLVER by:
1. requiring the runtime symbol probes (`cusolverDnSetMathMode`, `cusolverDnSetEmulationStrategy`, plus `MantissaControl`/`MaxMantissaBitCount` when `precision.is_some()`), loaded `cusolverGetVersion` (`>= 12200` for FP64 fixed-point), GPU compute capability (`>= 8.0` for FP64 fixed-point; `10.0 | 10.3` for FP32 BF16x9), and membership in the probed `X`-routine support table; **and**
2. **declining** `Emulated` on cuSOLVER whenever `CudaRuntimeFlags::verify_compute == true` (with reason `"cuSOLVER exposes no retained-mantissa readback for verify_compute"`), so `verify_compute` never silently succeeds without hardware evidence?

Alternatives for (2): (a) allow cuSOLVER `Emulated` under `verify_compute = true` without readback and document that `verify_compute` verifies cuBLAS/GEMM only; (b) add a separate `verify_gemm` / `verify_linalg` split.

➡️ Yes — gate cuSOLVER `Emulated` by symbols + version + compute capability + probed routine table, and decline it when `verify_compute == true` (advancing the fallback list or erroring on exhaustion). `verify_compute` is an opt-in proof contract; silently skipping proof on cuSOLVER would undermine its meaning.

---

❓ **Q6** - **Policy resolution granularity on composite routines (`qr`, `solve_symmetric`, `pinv`, `matrix_power`)**: Some linalg entries compose two underlying drivers where one can emulate and the other cannot (for example `qr` = `Xgeqrf` + legacy `orgqr`, `solve_symmetric` on CUDA < 13.4 = legacy `?sytrf` + `Xsytrs`, `pinv` = `Xgesvd` + `matmul`, `matrix_power(n < 0)` = `inv` + `matmul`).

Should policy resolution happen **per underlying driver call** (so `[Emulated]` alone fails if any sub-step cannot emulate — e.g. legacy `orgqr` if Step 1 confirms it does not emulate — while `[Emulated, Effective]` or `[Performant]` emulates the capable sub-step and runs the incapable sub-step natively)?

Alternatives: (a) allow `Emulated` on `qr` to silently run `orgqr` natively even when `compute_fallback = [Emulated]` has no fallback; (b) pre-check the whole entry and decline `qr` entirely under `[Emulated, Effective]` so neither half emulates.

➡️ Yes — resolve per underlying driver call. It keeps the rule uniform across every layer (matching `pinv` and `matrix_power` today), never silently downgrades an explicit `[Emulated]`-only policy, and lets `[Emulated, Effective]` / `[Performant]` capture whatever speedup the `X` half offers.

---

❓ **Q7** - **Migrate `sygvd` to `cusolverDnXsygvd` (CUDA 13.2+) with symbol probe + legacy fallback**: `sygvd` (`driver_impl/cusolver/eigh/sygvd.rs`) is the only factorization/eigensolver in `rstsr-cuda` still exclusively on legacy typed cuSOLVER, while `cusolverDnXsygvd` exists from CUDA 13.2 (`cuSOLVER 12200`) onward.

Should we add `xsygvd` using the same runtime symbol-probe + `RSTSR_CUDA_GATE` + legacy fallback pattern already used by `xsytrf`/`sytrf` (assuming the Step 1 probe confirms `Xsygvd` works cleanly and honors emulation on CUDA 13.4)?

Alternatives: (a) leave `sygvd` on legacy typed calls permanently (so generalized `eigh`/`eigvalsh` can never emulate); (b) drop legacy `sygvd` and require CUDA 13.2+ for generalized `eigh` (breaks CUDA 12.x / 13.1 toolkits).

➡️ Yes — add `xsygvd` with runtime symbol probe + `RSTSR_CUDA_GATE` + legacy fallback, mirroring `xsytrf`/`sytrf`. That closes the last legacy-only eigensolver gap without dropping CUDA 12.x / 13.1 compatibility.

---

❓ **Q8** - **`CusolverHandle` mutex lock and compute-scope boundary**: Because cuSOLVER math mode and emulation settings are per-handle state and `*_bufferSize` depends on them, mutating them on the shared per-stream `CusolverHandle` requires serializing host calls across both the size query and the compute launch.

Do we wrap `CusolverHandle` with a `Mutex<()>` (mirroring `CublasHandle`) and run **both `*_bufferSize` and the compute call** inside a single `cusolver_wrap::with_compute_scope` (save → set → query + alloc + launch → restore), touching only `cusolver_wrap/` and `driver_impl/cusolver/` while keeping all `linalg/` builder twins unchanged (preserving ADR-0013 builder parity)?

Alternatives: (a) create a fresh `cusolverDnHandle_t` per non-default policy call instead of locking the stream handle (high per-call handle creation/destruction cost and internal pool churn); (b) keep a pool of handles per math mode (complex lifetime management and still breaks on arbitrary `FixedMantissaBits(n)`).

➡️ Yes — wrap `CusolverHandle` with a `Mutex<()>` and a single `with_compute_scope` spanning `*_bufferSize` + `XWorkspace` + compute launch, restoring state on exit. Serialization costs nothing measurable (calls are async enqueues on one stream), avoids per-call handle churn, and keeps builder twins untouched.

---

❓ **Q9** - **How `workspace_policy` applies to cuSOLVER `XWorkspace`**: Today `CudaRuntimeFlags::workspace_policy` (`Auto { cap: 512 MiB }`) caps the per-stream cached `gemm_workspace_slot`, while cuSOLVER allocates a fresh stream-ordered `XWorkspace` per call with no cap. Under emulation, cuSOLVER's `*_bufferSize` may jump significantly (measured in Step 1).

Before seeing exact numbers, what should the **ownership and capping rule** be?
- Keep `XWorkspace` **separate and stream-allocated per call** (do not cache a second permanent 512 MiB cuSOLVER buffer on every stream);
- Apply `workspace_policy.cap_bytes()` **only to emulated rules** (`Emulated`, and `Performant` when selecting emulated math) so an emulated cuSOLVER call whose `device_bytes` exceeds the cap declines cleanly and advances `compute_fallback`, while ordinary native (`Effective` / `Pedantic`) cuSOLVER factorizations are **never** refused by a GEMM workspace cap (since their workspace is intrinsic to the factorization, e.g. large `syevd`/`gesvd`).

Alternatives: (a) leave cuSOLVER `XWorkspace` completely uncapped by `workspace_policy` (only fail on actual CUDA OOM); (b) introduce a separate `linalg_workspace_policy` flag; (c) cap every cuSOLVER call including `Effective`/`Pedantic`.

➡️ Yes — keep `XWorkspace` per-call stream-allocated, cap-check only emulated rules (`Emulated`, and emulated selection in `Performant`) against `workspace_policy`, and never let `workspace_policy` reject an ordinary native `Effective`/`Pedantic` factorization. (Exact handling of `WorkspacePolicy::None` and `WorkspaceOom` on cuSOLVER will be refined in round 2 once Step 1 measures actual `*_bufferSize` jumps.)

---

❓ **Q10** - **Observability surface (`trace_linalg` and `compute_capabilities()`, no per-routine `resolve_*`)**: GEMM has `trace_matmul: bool` and five `resolve_matmul*` methods; einsum has `trace_einsum: bool`. Once `trsm` and cuSOLVER read `compute_fallback`:

Do we add:
1. `CudaRuntimeFlags::trace_linalg: bool` (default `false`; prints one stderr line per linalg driver attempt: routine, dtype, shape, rule, policy, precision, route, workspace, verdict — matching `trace_matmul` and `trace_einsum`), and
2. `DeviceCuda::compute_capabilities()` (and `_f` twin) reporting per output type × policy × op family (GEMM, `trsm`, cuSOLVER) whether it is supported on this machine/toolkit (exact struct shape settled in round 2),

while **not** adding per-routine `resolve_potrf` / `resolve_trsm` / `resolve_syevd` methods?

Alternatives: (a) add `trace_linalg` only and defer `compute_capabilities()`; (b) add no trace flag and rely only on exhaustion errors; (c) add a single `DeviceCuda::resolve_linalg(op, dtype, shape)` entry in addition to `trace_linalg`.

➡️ Yes — add `trace_linalg: bool` plus `DeviceCuda::compute_capabilities()`, and skip per-routine `resolve_*` proliferation. `trace_linalg` gives immediate per-call visibility parallel to `trace_matmul`/`trace_einsum`, and `compute_capabilities()` makes hardware/toolkit support inspectable on any GPU without multiplying `DeviceCuda` methods by every LAPACK routine.

---

## Deliberately deferred to round 2 (fact-dependent — waits for Step 1 hardware probe)

Once round 1 settles the boundaries above, Step 1 will measure the hardware facts on this host (RTX 5070 Laptop, CC 12.0, CUDA 13.4 / cuBLAS 13.8 / cuSOLVER 12.3.4, plus CUDA 13.2/13.5 checks where helpful) to feed round 2:

1. **`trsm` policy support table**: probe `Strsm`/`Dtrsm`/`Ctrsm`/`Ztrsm` at `N = 256, 1024, 2048, 4096` × `RHS = 1, 32, N` under `DEFAULT`, `PEDANTIC`, `TF32`, `FP64_EMULATED_FIXEDPOINT` (+ `EAGER` + call-scoped workspace + mantissa readback) — reconciling `COMPUTE-MODES.md` (4096) vs P15 (256).
2. **`?syrk` policy support**: probe classic `Ssyrk`/`Dsyrk`/`Zsyrk` and cuBLASLt `FILL_MODE` SYRK at `N = 512, 2048, 4096` under `TF32` and `FP64_EMULATED_FIXEDPOINT` + `EAGER` + mantissa readback.
3. **cuSOLVER routine-by-routine emulation matrix**: probe `Xpotrf`, `Xgetrf`, `Xgetrs`, `Xgeqrf`, legacy `orgqr`, `Xsyevd`, `Xsygvd`, `Xgesvd`, `Xsytrf`/`Xhetrf`, `Xsytrs`/`Xhetrs` across `f64`, `c64`, `f32` and `N = 256..4096` for engagement, timing, accuracy (dynamic & fixed mantissa bits), and `*_bufferSize` growth under `DEFAULT` vs `PERFORMANT` vs `EAGER`.
4. **`c64` + `FIXED` mantissa control erratum**: reproduce/measure complex FP64 fixed-mantissa accuracy on cuBLAS 13.8 (and 13.10 in CUDA 13.5) for both GEMM and cuSOLVER, to decide whether `rstsr-cuda` needs a version guard, refusal, or doc warning.
5. **Exact `WorkspacePolicy::None` / `Performant` fallback rules on cuSOLVER**, **special-value calibration** (whether `SetEmulationSpecialValuesSupport` needs exposure), and the **exact `compute_capabilities()` return schema**.

# 2026-12-03 — CUDA linalg: pre-grill discussion

**Status: PLAN APPROVED 2026-12-04 (gate G0 passed: "Approved, but not implement now."); grill closed 2026-12-03 (D0–D33 agreed; O1 settled). Execution is deferred by the owner — nothing implemented; resume with phase 0 (the probes) when told.** Nothing was edited in `rstsr`, `rstsr-ffi` or `rstsr-agents` (feasibility probes of the `Raw` relaxation were run on scratch branches and reverted; their patches are in `patches/`). The purpose of this directory is to reach a shared understanding of the *shape* (FFI wrapper, driver tier, high-level API), turn it into decisions through a grilling session, and plan the implementation.

| file | what it is |
|---|---|
| [`PROBES.md`](PROBES.md) | **phase-0 probe results (P1 PASS, P4, P8)**: bindings verified on CUDA 13.2/sm_120; the poison kernel is necessary (the exactly-singular case leaves a plausible factor); f64 emulation engages via the X API only with EAGER strategy (~5 % on potrf 4096 — wave-2 opt-in) |
| [`PLAN.md`](PLAN.md) | **the comprehensive plan**: phases 0–8 (probes, helper relocation, `cublas_wrap`/`cusolver_wrap`, linalg infrastructure, drivers, entries, tests, benchmarks, docs/skill/ADR), commit plan, gates, the settled helper relocation (O1 → core), risks, definition of done, the road after wave 1 |
| [`DISCUSSION.md`](DISCUSSION.md) | the main document (**revision 2**): the CPU tiers as the reference, what cuBLAS/cuSOLVER/CuPy/PyTorch offer, the CUDA-native three-layer shape with the memory accounting recovered from the CPU tier (§3.3), the worked examples for `dtrsm` / `dpotrf` / `dpotri`, the questions the grill should settle, the probes to run first |
| [`COVERAGE.md`](COVERAGE.md) | the rstsr linalg surface mapped onto cuSOLVER/cuBLAS entries: what maps, what composes, what is a gap |
| [`COMPUTE-MODES.md`](COMPUTE-MODES.md) | do TF32 / CUDA-13 emulation math modes reach `trsm` and cuSOLVER? API surface + measurements on this GPU + the policy |
| [`DECISIONS.md`](DECISIONS.md) | what the grill settled (D0–D32), with the owner's amendments and verbatim round-3 answers |
| [`GRILL-INIT-PROMPT.md`](GRILL-INIT-PROMPT.md) | the owner's prompt that started the grill, verbatim |
| [`GRILL-R1-QUESTIONS.md`](GRILL-R1-QUESTIONS.md) | round 1: the premise re-asked, the driver-tier memory discipline, failure reporting, machine layer, batching, scope (22 questions) — answered on screen 2026-12-03 |
| [`GRILL-R2-QUESTIONS.md`](GRILL-R2-QUESTIONS.md) | round 2: the owner's round-1 answers transcribed verbatim, the `Raw` relaxation and compute-mode facts, 10 questions — answered on screen 2026-12-03 |
| [`GRILL-R3-QUESTIONS.md`](GRILL-R3-QUESTIONS.md) | round 3: the owner's round-2 answers transcribed verbatim; the bound-free relaxation (verified), `potri` has no caller, the `cublas_wrap` split; 4 questions + the shared-understanding confirmation — all agreed 2026-12-03 |
| `patches/` | `0002-blas-util-raw-nobound.diff` — the verified bound-free drop of the `Raw = Vec<T>` pins (core gains `to_contig_owned_f`/`copy_with_layout_f`); `0001-superseded-raw-clone-relax.diff` — the earlier `Raw: Clone` variant, kept for the record. Neither is applied to rstsr |

## Revision trail

- **Revision 1** (commit `affd35b`): proposed sharing the CPU builders
  (`TRSM_`/`POTRF_`) by narrowing their bounds, a synchronous `info`
  read-back per call.
- **Revision 2** (owner's steer): *CUDA does not implement the CPU
  `*DriverAPI` traits and shares nothing below the `LinalgAPI` traits; it
  has its own driver layer. Only the high-level API must read the same on
  CUDA as on OpenBLAS for a concrete dtype and argument shape.* Builder
  sharing withdrawn; the driver tier becomes *argument derivation + one
  async library call* with no `order`, no `blas_int`, no synchronization;
  the `info` read-back is gone by default (CuPy's `linalg='ignore'`
  model), failures are made visible by a NaN-poison kernel, and an opt-in
  flag gives the CPU behaviour (sync once per call, raise).

## Baseline

- rstsr `main` @ `678f4fd` (clean tree; `rstsr-cuda` is on `main`).
- rstsr-ffi `main` @ `83efe50` (read only, for the FFI-crate pattern).
- cudarc 0.19.10 @ `ec1cac7` (local checkout `~/Git-Others/cudarc`; the
  binding facts were read from its `src/cublas/sys` and `src/cusolver/sys`).
- CuPy 14.1.1 (conda env `torch-gpu4pyscf`) — `cupy.linalg.cholesky` /
  `_potrf_batched` / `cupyx.geterr()['linalg']` read as the precedent.
- Machine: RTX 5070 Laptop 8 GB (sm_120), CUDA toolkit 13.2
  (`libcusolver.so.12.2.0.1` present).

## Numbers

None yet — no code was written. DISCUSSION §7 lists the probes whose
numbers the grill needs (workspace sizes, what cuSOLVER leaves in `A` on a
non-PD input, the price of the opt-in check, W1 perf vs the CPU device).

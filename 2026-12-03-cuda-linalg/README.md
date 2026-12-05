# 2026-12-03 — CUDA linalg: pre-grill discussion

**Status (2026-12-05 evening): phases 5 + 6 implemented, uncommitted.** Phases 0–3b are committed on the single pinned branch `261203/cuda-linalg-w1` (phase 1 `59ee7a2`, `9312542`; phase 2 `167aebc`; phase 3a `7898d41`); `flip_trans` to core `c658a2e`; phase 3b as the builder twins, after the owner's review round 1 (D39–D44), `ee0fdb4`). **On top of it, uncommitted (tree `patches/0009`): the four `rt::linalg` entries on CUDA, `poisoned` in the prelude, the shared conformance body `entry_linalg_cuda` 35/35 with the CPU's fingerprints, `entry_develop::test_linalg_entries`, and four fixes the body forced in the 3a/3b code plus the `docs`-build repair. `O2` settled by the owner (D46: CPU shape, entries with tests); the tree awaits the owner's review and commit instruction (D48).** Plan approved at gate G0 ("Approved, but not implement now."), grill closed 2026-12-03 (D0–D33 agreed; O1 settled); D34–D38 (2026-12-04) redirect phase 3b/4 to a line-for-line translation of the CPU builders ([`PLAN.md`](PLAN.md) §6.2); review round 1 in [`PLAN.md`](PLAN.md) §6.3. Nothing pushed, no PR opened; `rstsr-ffi` and `rstsr-agents` untouched. The purpose of this directory is to reach a shared understanding of the *shape* (FFI wrapper, driver tier, high-level API), turn it into decisions through a grilling session, and plan the implementation.

| file | what it is |
|---|---|
| [`PROBES.md`](PROBES.md) | **phase-0 probe results (P1 PASS, P4, P8)**: bindings verified on CUDA 13.2/sm_120; the poison kernel is necessary (the exactly-singular case leaves a plausible factor); f64 emulation engages via the X API only with EAGER strategy (~5 % on potrf 4096 — wave-2 opt-in) |
| [`PLAN.md`](PLAN.md) | **the comprehensive plan**: phases 0–8 (probes, helper relocation, `cublas_wrap`/`cusolver_wrap`, linalg infrastructure, drivers, entries, tests, benchmarks, docs/skill/ADR), commit plan, gates, the settled helper relocation (O1 → core), risks, definition of done, the road after wave 1 |
| [`DISCUSSION.md`](DISCUSSION.md) | the main document (**revision 2**): the CPU tiers as the reference, what cuBLAS/cuSOLVER/CuPy/PyTorch offer, the CUDA-native three-layer shape with the memory accounting recovered from the CPU tier (§3.3), the worked examples for `dtrsm` / `dpotrf` / `dpotri`, the questions the grill should settle, the probes to run first |
| [`COVERAGE.md`](COVERAGE.md) | the rstsr linalg surface mapped onto cuSOLVER/cuBLAS entries: what maps, what composes, what is a gap |
| [`COMPUTE-MODES.md`](COMPUTE-MODES.md) | do TF32 / CUDA-13 emulation math modes reach `trsm` and cuSOLVER? API surface + measurements on this GPU + the policy |
| [`DECISIONS.md`](DECISIONS.md) | what the grill settled (D0–D33), with the owner's amendments and verbatim round-3 answers; D34–D38, the owner's phase-3b corrections (2026-12-04) |
| [`GRILL-INIT-PROMPT.md`](GRILL-INIT-PROMPT.md) | the owner's prompt that started the grill, verbatim |
| [`GRILL-R1-QUESTIONS.md`](GRILL-R1-QUESTIONS.md) | round 1: the premise re-asked, the driver-tier memory discipline, failure reporting, machine layer, batching, scope (22 questions) — answered on screen 2026-12-03 |
| [`GRILL-R2-QUESTIONS.md`](GRILL-R2-QUESTIONS.md) | round 2: the owner's round-1 answers transcribed verbatim, the `Raw` relaxation and compute-mode facts, 10 questions — answered on screen 2026-12-03 |
| [`GRILL-R3-QUESTIONS.md`](GRILL-R3-QUESTIONS.md) | round 3: the owner's round-2 answers transcribed verbatim; the bound-free relaxation (verified), `potri` has no caller, the `cublas_wrap` split; 4 questions + the shared-understanding confirmation — all agreed 2026-12-03 |
| `patches/` | one diff per phase against the rstsr tree: `0001` (superseded), `0002` (pre-plan bound-free drop), `0003` phase 1, `0004` phase 2, `0005` phase 3a — committed on `261203/cuda-linalg-w1`; `0006` (superseded — the phase-3b tree before the owner's review); `0008-flip-trans-to-core.diff` — `flip_trans` moved from blas-traits to core, against `7898d41` (commit `c658a2e`); `0007-phase3b-review-r1.diff` — the phase-3b tree against `7898d41` after review round 1, needs `0008` (commit `ee0fdb4`); `0009-phase5-6-entries-tests.diff` — phases 5 + 6 against `ee0fdb4`: the entries, the tests, four fixes to 3a/3b code and the `docs`-build repair (**uncommitted**) |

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

- **Revision 3** (owner's phase-3b steer, 2026-12-04, D34–D38): *no
  invented argument structs — reuse the existing flags, one file per
  function, translate the CPU builders mechanically* ("OpenBLAS do not
  have such struct"). The `linalg/args.rs` derivation table, `pack.rs`
  and the separate driver tier are dropped; `linalg/{trsm,potrf}.rs` are
  line-for-line twins of `rstsr-blas-traits`' `TRSM_`/`POTRF_` with a
  four-row CPU → CUDA substitution table (driver call enqueued,
  `map_lapack_info` → the poison/check contract, `BlasFloat` →
  `CudaBlasFloat`, checked `i32`). Revision 2's "do not re-propose"
  stands: the twin shares nothing below the `LinalgAPI` traits and
  narrows no bound.
- **Revision 4** (owner's review round 1 on `patches/0006`, 2026-12-04
  evening, D39–D44): *no routine enum; organized like `rstsr-blas-traits`
  now (`linalg/blas3/`, `linalg/lapack_solve/`); `duplicate_item` like the
  CPU driver impls; no decision numbers in rstsr code*. The driver methods
  take the CPU's `driver_*` signatures, so `TRSM_::run` diffs identical to
  the CPU. Tree: `patches/0007`.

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

Probe numbers only so far ([`PROBES.md`](PROBES.md) P1–P9c, and the `tri` micro-benchmark); the entry benchmarks against the CPU device (phase 7) have not been run.

## What is left (2026-12-05, after phases 5 + 6)

1. **O2 — settled (owner, 2026-12-05, D46)**: the entries keep the CPU shape.
2. **Phases 5 + 6 — implemented, uncommitted** ([`PLAN.md`](PLAN.md) §9.1,
   tree `patches/0009`): the four `rt::linalg` entries on `DeviceCuda`
   (`linalg/func_impl/`, `linalg/ref_impl_blas.rs`), `poisoned` in the
   prelude, the `lib.rs` gaps, the shared conformance body
   `entry_linalg_cuda` (35/35) and `entry_develop::test_linalg_entries`
   (5 tests, `f32`/`c32` included); in
   the same tree four fixes the body forced in the committed 3a/3b code and
   the `docs`-build repair. **Waiting on the owner**: review of the tree and
   of the flagged calls in [`DECISIONS.md`](DECISIONS.md) (the slice-index
   thread-local, the CPU function names under `func_impl/` (D49), the
   unconditional dependency, the `rt::cuda::` route of `poisoned`), then
   the commit instruction.
3. **Phase 7, benchmarks**: `bench/` here and the README tables (PLAN §10).
   Unmeasured so far: the `trsm` entry profile (is a stack of small matrices
   host-bound?).
4. **Phase 8, docs, skill, ADR**: the skill `cuda-linalg-translation` draft
   and the ADR (both land in `rstsr-agents` only on the owner's go);
   `matmul/doc.md` does not yet name `cublas_wrap` (PLAN §11). The `lib.rs`
   linalg row now lists the four entries and the gaps.
5. **PRs**: PR 1 = `59ee7a2` + `9312542`, PR 2 = the CUDA commits stacked on
   it (now including the phase-5/6 commit once instructed); from the fork
   remote, opened only on the owner's word. The local `main` ref is still at
   the base `678f4fd` (not fetched).
6. **Commits** for phases 5–8: each on the owner's explicit instruction
   (D48).
7. **Optional measurements, not run**: `potrfBatched` or an own small-n
   kernel against the 47.6 µs cuSOLVER kernel.
8. **Outside this wave, noticed on the way**: `core_func/operators/test_tri`
   (packed triangular pack/unpack) stays excluded on CUDA.

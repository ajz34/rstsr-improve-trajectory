---
name: cuda-linalg-prediscussion
description: 2026-12-03 pre-grill discussion for CUDA linalg (dtrsm/dpotrf/dpotri as the probes) in 2026-12-03-cuda-linalg/ — DISCUSSION.md + COVERAGE.md written, nothing edited in rstsr, no grill round opened; my positions on the 12 questions (share builders by bound narrowing, one info read-back per call, cudarc cusolver as FFI, cusolver_wrap + linalg/ layout, tables duplicated now, eig/schur/lstsq declared absent) and the 6 probes the grill needs first
metadata:
  type: project
---

Task directory `2026-12-03-cuda-linalg/` (`README.md`, `DISCUSSION.md`,
`COVERAGE.md`), rstsr `main` @ `678f4fd` (CUDA crate is on main now).
**Discussion only**: no edits in rstsr/rstsr-ffi/rstsr-agents, no
`GRILL-*` files yet (the owner said "discussion first, then grilling").

Shape proposed (see `blas-builders-need-less-than-the-seal` and
`cudarc-cusolver-cublas-bindings` for the facts behind it):

- FFI: cudarc `cusolver` feature + existing `cublas`; no `rstsr-ffi` crate.
- Machine layer `rstsr-cuda/src/cusolver_wrap/` (like `cutensor_wrap`):
  one `cusolverDnHandle_t` per `CudaStreamObj`, status → `Error`, per-stream
  grown workspace with cached `_bufferSize`, per-call device `i32` info
  slots allocated on the exec stream.
- Driver tier: `impl TRSMDriverAPI<T> for DeviceCuda` etc. — same traits
  and signatures as CPU, column-major-only (refuse `RowMajor`), i32
  refusal; info-bearing routines get an `*_enqueue` twin so the batch body
  commits once per call while the trait method stays the sync form.
- Builders `TRSM_`/`POTRF_` reused verbatim after narrowing their bounds
  (non-breaking); `LapackDriverAPI` stays CPU-only (per-routine traits for
  CUDA, the matmul driver model).
- Entries: API traits untouched (device-generic); new CUDA-native bodies
  (`cuda_impl_cholesky_f`: StackLayout → convert → N enqueues → 1 read-back
  → tri mask; `solve_triangular` = `solve_stack_f` + `TRSM::run()` per
  slice, zero read-backs); tuple tables duplicated textually parallel to
  `blas_impl/`; a `tril/triu` mask kernel (`DeviceCreationTriAPI`) is a
  prerequisite of `cholesky` and closes a listed parity gap.
- Placement: `src/cusolver_wrap/`, `src/linalg/{mod,outer,cross}.rs`,
  `src/linalg/drivers/{trsm,potrf,potri}.rs`,
  `src/linalg/{cholesky,solve_triangular,cho_factor,cho_solve}.rs`.

The 12 grill questions (DISCUSSION §6) with my positions: Q1 narrow (A) over
mirror (B); Q2 one synchronous read-back per call, no flag in wave 1;
Q3 loop over batched entries; Q4 `potri` new on both devices, no public
entry yet; Q5 per-stream grown workspace, no `SetWorkspace`; Q6 handle per
stream; Q7 `cusolver_wrap` + `linalg/` naming; Q8 duplicate tables now,
unify later; Q9 default math mode (no TF32), tolerance-tested; Q10
`eig`/`schur`/matrix functions/`lstsq` declared absent; Q11 CUDA-native
tests with CPU oracle via the `faer` feature; Q12 wave 1 = trsm/potrf/potri
+ tril/triu → solve_triangular/cholesky/cho_factor/cho_solve.

Probes to run before deciding (DISCUSSION §7): P1 `cusolver` feature builds
(incl. `CUDARC_CUDA_VERSION=12060` no-nvcc); P2 `potrf/potri_bufferSize`
vs n/dtype + `cusolverDnCreate` time; P3 does legacy `potrf`/`potri` leave
the other triangle untouched; P4 read-back cost after B ∈ {1,16,256,4096}
16×16 `potrf`s vs no read-back vs `potrfBatched`; P5 `dtrsm` 1024² and a
1000×16×16 batch vs OpenBLAS 8T; P6 f64 `potrf` residual vs SciPy.

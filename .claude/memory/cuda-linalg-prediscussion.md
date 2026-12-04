---
name: cuda-linalg-prediscussion
description: 2026-12-03 pre-grill discussion for CUDA linalg (dtrsm/dpotrf/dpotri as the probes) in 2026-12-03-cuda-linalg/, revision 2 after the owner's steer — OWNER DECISION: CUDA implements no CPU *DriverAPI trait and shares nothing below the device-generic LinalgAPI traits; only rt::cholesky-style usage must match OpenBLAS for a concrete dtype/view. Consequences: own async driver tier (derivation + one library call, no order/blas_int/sync), no info read-back by default (CuPy linalg='ignore'), NaN-poison kernel + opt-in check flag, cusolver_wrap machine layer, rstsr-cuda needs no direct rstsr-blas-traits dep. 13 grill questions + 7 probes listed inside. UPDATE 2026-12-04: phase 3b built as BUILDER TWINS of the CPU TRSM_/POTRF_ (owner D34–D38: no TrsmArgs/args.rs/pack.rs/driver tier), uncommitted patches/0006; the rev-2 args.rs/driver-tier shape is superseded.
metadata:
  type: project
---

Task directory `2026-12-03-cuda-linalg/` (`README.md` with the revision
trail, `DISCUSSION.md` rev 2, `COVERAGE.md`, `COMPUTE-MODES.md`,
`DECISIONS.md`, `GRILL-INIT-PROMPT.md`, `GRILL-R1-QUESTIONS.md`,
`GRILL-R2-QUESTIONS.md`, `patches/`), rstsr `main` @ `678f4fd`.
**Grill CLOSED 2026-12-03 (D0–D32 in `DECISIONS.md`; owner "Okay. Agree
all." + "not going to start real implementation. First make comprehensive
plan"). `PLAN.md` written (phases 0–8: probes P1/P4/P8 → helper relocation
+ bound-free drop (PR 1) → `cublas_wrap`/`cusolver_wrap` → linalg infra →
drivers trsm/potrf → entries → tests → bench → docs/skill/ADR (PR 2);
13 commits, gates G0–G1). O1 settled 2026-12-04 (D33): `overwritable_convert[_with_order]`,
`TensorMutable{1,2}`, `get_output_order` move to rstsr-core (blas-traits
re-exports at the same paths; `flip_trans` stays). **PHASE 2 COMMITTED 2026-12-04 (owner approval): rstsr `167aebc` on
`261203/cuda-linalg-w1` — the single pinned branch for the whole wave
(`linalg-util-bound-free` pointer deleted; phases 1+2 are its ancestors);
trajectory `88d9bf3`. PHASE 3A COMMITTED `7898d41`. **PHASE 3B DONE 2026-12-04 — UNCOMMITTED, tree = `patches/0007` (base
`7898d41`), after the owner's REVIEW ROUND 1 (D39–D44, PLAN §6.3): twins at
`linalg/blas3/trsm.rs` + `linalg/lapack_solve/potrf.rs` (the CPU crate's
directory names), no routine enum (builder passes name + rule; slot stores a
first-use id), `duplicate_item` impls, driver methods = the CPU `driver_*`
signatures so `TRSM_::run` diffs identical, `cublas_wrap::flags`/
`cusolver_wrap::flags` (twin of `cblas_flags.rs`, free functions — orphan
rule), all decision numbers scrubbed from the crate, dead
`cublas_wrap::is_available` removed; 170/170 lib, 208/208 entry_develop,
clippy clean (all targets, alloc_trace). `flip_trans` twin sits in
core (O3 CLOSED on the owner's "Okay. Transfer the flip_trans.":
`rstsr-core/src/tensor/manipulation/flip_trans.rs`, blas-traits re-export at
the old path, CUDA twin gone — `patches/0008`, lands BEFORE 0007; proposed
commit `rstsr-core: move flip_trans from rstsr-blas-traits`; verified
OpenBLAS 403/403 + 132/132, core 201 + doc 365, CUDA 170/208/7). **O2
RE-SCOPED (PROBES P9b): the "55 µs host" was device time — a POTRF call is
≈ 19 µs host / ≈ 54 µs device (legacy potrf, n ≤ 64); recommendation (a)
keep the CPU shape, revisit only for trsm.** NEXT: commit approval for 0008
then 0007, then phase 5 entries (the entry owns the slice loop). `README.md` / `PLAN.md` §6.2 in the task dir are authoritative. No edits in rstsr/rstsr-ffi/rstsr-agents.
Owner principles from round 1: **direct translation of the CPU (BLAS)
algorithms** in a CUDA framework (per-slice loop; batched column-major
entries later); no stream sync in linalg ops; `trsm` is BLAS — wrapped at
the cuBLAS side with a scheme distinct from GEMM; `tril`/`triu` must be
efficient (lightweight tile); `Raw = Vec<T>` pins may be **relaxed, never
tightened**; gaps (`eig`/`schur`/`lstsq`) deferred.

## Owner decision (2026-12-03, steer after revision 1) — do not re-propose

> "We may not force implement `*DriverAPI`, which is actually CPU only. In
> CUDA, we may actually use its own driver API, not share that with CPU.
> Similarly to other parts. However, the higher-level API like
> `rt::linalg::cholesky` usage on cuda device should be similar with
> openblas, given concrete type like f32/tensor-view. ... read-back is
> probably either not required or not in this shape; can relax some shape
> of drivers."

So: **no `impl TRSMDriverAPI<T> for DeviceCuda`, no shared `TRSM_`/`POTRF_`
builders, no bound narrowing of `BlasDriverBaseAPI`** (revision 1's
proposal, withdrawn). Shared = the 38 `LinalgAPI<Inp>` traits (device-
generic, `rstsr-linalg-traits/src/traits_def.rs`) and the device-generic
`stack.rs` walker (`StackLayout`, `stack_slice_at[_mut]`, `solve_plan`;
NOT `solve_stack_f`, which pins `Raw = Vec<T>`).

## Shape proposed in rev 2

**Partly superseded 2026-12-04 (D34–D38):** `linalg/args.rs`, the
driver tier, `linalg/convert.rs` and the placement list below were not built
— the builders are twins of the CPU builders (`linalg/{trsm,potrf}.rs`), no
derivation table. The `info` policy (A + B) and the entries' shape still
hold.

- FFI: cudarc `cusolver` feature + existing `cublas`; no `rstsr-ffi` crate.
- Machine layer `rstsr-cuda/src/cusolver_wrap/`: one `cusolverDnHandle_t`
  per `CudaStreamObj` (thread-safe per header, but SetStream is handle
  state), status → `Error`, workspace **per call from the pool** with the
  `_bufferSize` query cached (CuPy's model), per-call `CudaBuffer<i32>`
  info slots.
- Driver tier = CUDA's own: plain `pub(crate) fn trsm/potrf/..(exec,
  (buffer, &Layout<Ix2>).., flags) -> Result<()>`, generic over local
  scalar traits (`CublasScalar` exists; `CusolverScalar`, `CudaLinalgScalar`
  new); contract derive → order_input → enqueue → order_output; `Err`
  enqueued nothing; `Err(NotPresentable)` → the entry packs (D2D
  transpose). `linalg/args.rs` = the pure presentation table: Hermitian
  routines (`potrf/potri/potrs/lauum/sytrf/syevd`) row-major → `uplo.flip()`
  zero copy (CuPy factors C-order input with FILL_MODE_UPPER); `trsm` `a`
  row-major → OP_T (N) / OP_N (T) with uplo.flip(), ConjTrans via the D15
  rewrite (conj(b) → OP_N → conj(b), no copy of a); `trsm` `b` row-major →
  role-swap identity (m↔n, side/uplo/trans flips); general routines
  (getrf/getrs/geqrf/orgqr/gesv/gesvd) → pack (LAPACKE's bridge at GPU
  speed); i32 refusal never clamp.
- `info` policy (the one real decision): A = no read-back + one `poison`
  kernel per call (failed slices → NaN, per-routine `InfoPolicy`: potrf/
  potri/syevd/gesvd any nonzero, getrf negative only) by default;
  B = opt-in `CudaRuntimeFlags::linalg_check_info` (sync once per call,
  raise what CPU raises — `cupyx.errstate(linalg='raise')`); C = no
  poison (CuPy today). Position A + B. Divergence documented: CPU raises
  InvalidValue on non-PD, CUDA returns NaN slices.
- Entries: CUDA-local files, tuple tables textually parallel to
  `blas_impl/`; ownership rule (`overwritable_convert`'s rule)
  re-implemented in `linalg/convert.rs` (~20 lines); 2-D = batch of 1;
  a `tril/triu` mask kernel (`DeviceCreationTriAPI`) is a prerequisite of
  `cholesky` and closes a listed parity gap.
- Placement: `src/cusolver_wrap/`, `src/linalg/{mod,outer,cross}.rs`,
  `linalg/{args,pack,convert,info}.rs`, `linalg/drivers/{trsm,potrf,potri}.rs`,
  `linalg/{cholesky,solve_triangular,cho_factor,cho_solve}.rs`.
- Deps: `rstsr-cuda` gains `rstsr-linalg-traits`; no direct
  `rstsr-blas-traits` (Q13: local `CudaLinalgScalar` bound, not
  `BlasFloat`).

13 grill questions (DISCUSSION §6): Q1 plain fns over a driver trait (plain);
Q2 A+B; Q3 loop now, pointer-array batched tier W5, `potrfBatched` for
`cholesky` only; Q4 `potri` new on both devices, no public entry yet; Q5
per-call workspace; Q6 handle per stream; Q7 naming; Q8 tables local
(given); Q9 default math mode; Q10 `eig`/Schur/matrix functions/`lstsq`
declared absent; Q11 CUDA-native tests with CPU oracle via the `faer`
feature; Q12 wave 1 = trsm/potrf/potri + tril/triu → solve_triangular/
cholesky/cho_factor/cho_solve; Q13 local scalar bound.

Probes (DISCUSSION §7): P1 `cusolver` feature builds (incl.
`CUDARC_CUDA_VERSION=12060` no-nvcc); P2 bufferSize vs n/dtype; P3 other
triangle after legacy potrf/potri; P4 what potrf leaves in A on non-PD
(decides whether poison is needed or a guarantee); P5 perf vs OpenBLAS;
P6 price of the opt-in check; P7 the derivation table re-derived through
declared lds (pure).

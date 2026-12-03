# Grill round 2 — CUDA linalg tier

Agent-authored 2026-12-03. Decisions settled in round 1 are recorded in
[`DECISIONS.md`](DECISIONS.md) (D0–D22); the compute-mode investigation the
owner asked for is in [`COMPUTE-MODES.md`](COMPUTE-MODES.md). Answer by
creating `GRILL-R2-ANSWERS.md` ("yes" accepts the recommendation).

## Background — the owner's round-1 answers, transcribed verbatim from screen

> Driver tier: Approximately correct. We may try implement batched lapack
> operation for column-major cases, but in future. We currently only handle
> non-batched. So the algorithms to handle them should exactly follow CPU at
> this stage, or say, direct translation of CPU (BLAS) algorithms, just in a
> CUDA framework.
>
> Q10: Well we can allow such potential API breaking change relax (note not
> tighten) to allow `Raw` to not be `Vec<T>`, if that can be convenient. You
> can check if this is possible to do.
> Q12: Approximately yes. We do not wish linalg/lapack functions to do
> stream sync, just like most of other operations in cuda. But well, I think
> if possible (not required, so if not easily implemented, just drop my
> idea), can we have a function like `rt::cuda::linalg::poisoned() ->
> bool/int/Error` that returns if already poisoned in lapack functions, and
> meanwhile clear poisoned state?
> Q13: Yes.
> Q17: Approximately yes. In this round, we do not consider batching. Only
> when for loop successfully implemented, then consider adding the batching
> for few cases that perfectly no additional memory consumption and
> efficiency gains.
> Q18: Okay. Note that tril/triu should be implemented with some efficiency.
> Maybe lightweighted tile algorithms is required.
> Q20: Well note that some functions like trsm are actually blas. Maybe they
> share similar implementation to cusolver, but they probably should wrapped
> at blas, and use different scheme to gemm (which is significantly
> different, including very many drivers Lt/Xt/legacy/... and compute modes).
> Q22: Acknowledged. Some of these functions may use different ways to
> handle, or not implement. Defer to future work.
>
> Others follow your recommendation.
>
> Also, you are going to check if compute type like TF32 will affect
> efficiency or precision, and see if they really need to be integrated into
> somewhere in cusolver.

Agent work done since (facts for the questions below):

- **Q10 check — feasible.** The four `Raw = Vec<T>` pins live in
  `rstsr-blas-traits/src/util/util_tensor.rs` (2) and
  `rstsr-linalg-traits/src/stack.rs` (2). Dropping the pin alone fails
  (`to_contig_f(..)?.into_owned()` needs `Raw: Clone`); the correct
  relaxation is `<B as DeviceRawAPI<T>>::Raw: Clone`. With it `cargo check`
  passes for `rstsr-blas-traits` (all targets), `rstsr-linalg-traits`
  (`faer`, all targets), OpenBLAS (`lapacke`, all targets), MKL, BLIS,
  AOCL, KML, and the `rstsr` facade with `linalg`. `CudaBuffer<T>` is an
  unconditional deep-copy `Clone`; `DeviceCuda` has the creation/assign
  bounds the helpers need. Patch (8 lines, 2 files):
  `patches/0001-blas-util-raw-clone-relax.diff`. `rstsr` was left on a
  clean `main` (`678f4fd`).
- **Compute modes** (`COMPUTE-MODES.md`): cuBLAS `trsm` **honors the handle
  math mode** — with `TF32_TENSOR_OP_MATH` the f32 residual goes 1.1e-7 →
  9.9e-5 for 11 % (32 RHS) to 25 % (square RHS) less time (N = 4096, this
  RTX 5070). cuSOLVER 13.x has **no TF32 knob** (`cusolverMathMode_t` =
  default / FP32-emulated-BF16x9 / FP64-emulated-fixed-point), and f32
  `potrf` under the default mode is **plain FP32** (residual 1.8e-7). The
  f64 emulation modes have no effect through the legacy `cusolverDnDpotrf`
  entry (bit-identical result, time within noise); whether the `Xpotrf`
  entry engages is unmeasured (probe P8). PyTorch sets only the cuBLAS
  math mode (from `allow_tf32`) and never cuSOLVER's; CuPy binds neither.

## Questions

❓ **Q1** - **What "non-batched" means for wave 1**: (a) **no batched
library entries** — n-D stacks are handled exactly like the CPU devices:
the same per-slice loop over `StackLayout`, one library call per slice,
all enqueued without sync (D0, D18); or (b) wave 1 accepts 2-D inputs
only and n-D inputs are an error until later.

➡️ (a): the loop is the CPU algorithm translated; `cholesky`/`cho_solve`
on stacks work from wave 1.

---

❓ **Q2** - **Landing the `Raw: Clone` relaxation** (D10): the W1 branch
starts with the 8-line change to `rstsr-blas-traits` and
`rstsr-linalg-traits` (one commit per crate, subject
`<crate>: relax Raw = Vec<T> to Raw: Clone in …`), so the CUDA entries
call the **same** `overwritable_convert[_with_order]` and
`solve_stack[_enumerated]_f` as the CPU `blas_impl_*` bodies — the most
direct translation, with no CUDA-local classifier.

➡️ Yes.

---

❓ **Q3** - **`poisoned()` — cheap, so worth having** (your Q12 idea).
Design: each `CudaStreamObj` owns one 4×`i32` device slot `{poisoned,
routine_id, slice_index, info}` (zeroed at creation). Each info-bearing
call enqueues **one fused kernel** after the library call: a failed slice
is NaN-filled *and* `atomicExch` marks the slot with the **first** failure
since the last clear (the write is unconditional on `poisoned == 0`, so a
second failure does not overwrite). API (infallible + fallible forms,
`rt::cuda::linalg`): `poisoned(&device) -> Option<LinalgPoison>` reads the
slot (one 16-byte D2H, which waits on the stream — the **only** sync, at
the user's explicit request), clears it, and returns
`Some(LinalgPoison { routine: LinalgRoutine, slice: usize, info: i32 })`
(or `None`). The Q13 flag `linalg_check_info` is then just "call
`poisoned()` after every info-bearing entry and raise what the CPU
raises", so D12/D13 share one mechanism. Per stream, not per device
(failures on stream A never affect stream B, and the read waits only for
the stream it reads).

➡️ Yes.

---

❓ **Q4** - **`tril`/`triu` kernel (your Q18 note)**: zero-only writes, no
reads. For a matrix with a unit stride along one axis, each line (row for
row-major, column for column-major) has the zeroed part as **one
contiguous run** (row `i` of `tril`: columns `> i + k`), so one thread
block zeroes one line's run coalesced — the "tile" is the line, skipped
entirely when the run is empty; lines of the whole stack form the grid (one
launch per call). A view with neither unit stride gets sparse per-element
writes of the zeroed elements only. This is memory-bound at the DRAM
write limit for the zeroed half (~n²/2 writes) — about the best a mask
can do; `tril`/`triu` become `DeviceCreationTriAPI` methods.

➡️ Yes — this is the lightweight tile scheme; if you meant something
else by "tile", say so.

---

❓ **Q5** - **Module names for the cuBLAS-side `trsm` (your Q20 note)**:
(a) `src/linalg/drivers/{trsm,potrf,potri}.rs` where `trsm.rs` borrows the
per-stream cuBLAS handle, `CublasScalar` and the handle lock from
`matmul::drivers::cublas` through a `pub(crate)` surface — simple, but a
`linalg` → `matmul` dependency; (b) a new top-level `src/cublas_wrap/`
owning handle, scalar, math mode and lock, consumed by **both** `matmul/`
and `linalg/` (the GEMM driver chain stays in `matmul/`, untouched) —
clean layering, but moves code out of `matmul/drivers/cublas.rs` in wave 1.

➡️ (a) in wave 1 (a small `pub(crate)` surface, three functions), with
(b) noted as the follow-up refactor once a second BLAS routine lands.

---

❓ **Q6** - **Math-mode policy** (from `COMPUTE-MODES.md`): (i) `trsm`
**pins `CUBLAS_PEDANTIC_MATH`** inside the handle lock for every launch
(the handle is shared with matmul; TF32 must never be inherited) — no
opt-in in wave 1; (ii) the cuSOLVER handle is created under
`CUSOLVER_DEFAULT_MATH` and left there (no TF32 exists; f32 is plain FP32
by measurement); (iii) the workspace-size cache is keyed by
`(routine, dtype, n, math_mode)` from day one; (iv) a `ComputeType64F`-
style opt-in for `CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH` (and a TF32
opt-in for `trsm`) are **wave-2 items behind probe P8** (does `Xpotrf`
engage the emulation on sm_120, at what accuracy).

➡️ Yes.

---

❓ **Q7** - **The memory-contract witness in tests** (D21): `memory_info()`
cannot see pool-cached allocations, so "no extra allocation where the
table says 0" needs a counter: a `cuda_alloc_trace`-style feature flag
adds an atomic allocation counter on the pool (incremented on every
driver-pool allocation, resettable, readable); the layout-matrix tests
assert the counter delta is 0 for the zero-copy cells, 1 for the
pack/clone cells.

➡️ Yes.

---

❓ **Q8** - **Where the CUDA recipe lives**: a new section in the
`lapacke-translation` skill ("device-side info, workspace and presentation
— CUDA drivers") plus an ADR in `rstsr-agents` recording the sharing
boundary (D1) and the memory discipline (D3–D11) — **written at PR time**,
not now; until then `DECISIONS.md` here is the record.

➡️ Yes.

---

❓ **Q9** - **Commit plan for wave 1** (branch `261203/cuda-linalg-w1`, one
PR, no push until told): (1) `rstsr-blas-traits` + `rstsr-linalg-traits`:
the relaxation (Q2); (2) `rstsr-cuda`: `cusolver_wrap` machine layer +
handle; (3) `rstsr-cuda`: `linalg/{args,pack,convert,info}.rs` + the
`tril`/`triu` kernel + `DeviceCreationTriAPI`; (4) `rstsr-cuda`: drivers
`trsm`, `potrf`, `potri` (+ the math-mode pin); (5) `rstsr-cuda`: the
four entries + tests + the allocation counter (Q7); (6) `rstsr-blas-traits`
+ `rstsr-openblas`/`rstsr-mkl`: the CPU `POTRI` translation (D20); (7)
`rstsr-cuda`: `lib.rs` gap declarations and the `poisoned()` query (Q3).

➡️ Yes — and the CPU `potri` translation rides in the same PR (D20).

---

❓ **Q10** - **Probe order before the first code commit**: P1 (build
cudarc with the `cusolver` feature in a probe crate; confirm the symbols
link on 13.2), P4 (what `potrf` leaves in `A` for a non-PD input — decides
whether the NaN fill is necessary or merely a guarantee), P8 (does
`cusolverDnXpotrf` engage the f64-emulation math mode on sm_120, time and
accuracy) — each a small Rust binary in this directory (`probes/`), run
on a probe branch of nothing (the probe crate depends on cudarc directly,
not on rstsr).

➡️ Yes — P1, P4, P8 in that order, results recorded here before
implementing.

---

## Deferred to round 3

The `potri` entry shape and wave-2 entries (`inv`, `eigh`, `qr`, …);
the opt-in compute-mode API shape (after P8); acceptance numbers and
benchmark protocol (after P1/P4); the skill section and ADR text (at PR
time).

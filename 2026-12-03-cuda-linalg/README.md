# 2026-12-03 — CUDA linalg: pre-grill discussion

**Status (2026-12-05 evening): phases 5 + 6 committed.** Phases 0–3b are committed on the single pinned branch `261203/cuda-linalg-w1` (phase 1 `59ee7a2`, `9312542`; phase 2 `167aebc`; phase 3a `7898d41`); `flip_trans` to core `c658a2e`; phase 3b as the builder twins, after the owner's review round 1 (D39–D44), `ee0fdb4`). **On top of it, six commits on the owner's instruction ("You can proceed to git commit now."): four fixes the shared body forced in the 3a/3b code (`23884dc` workspace key by triangle, `fb4cded` reduce size-1 axes, `7d6c37b` `tril`/`triu` `k` clamp, `07fc02e` the `docs` build), the entries `d420661`, the tests `5959ea7`; the range equals `patches/0009`. `O2` settled by the owner (D46); the entry directory is `func_impl/` (D49).** **Phase 7 measured (2026-12-05, `bench/`): `matmul` and `solve_triangular` at parity with PyTorch/CuPy; `potrf` 1.3–1.7× behind on cuSOLVER's slow triangle (P11); the entry loop host-bound on stacks, batched PyTorch 76–350× quicker (P12); see Numbers.** **The lean host path of the `potrf` entries was tried afterwards on the owner's word (2.8–3.9× quicker on 16 × 16 stacks, PROBES P13) and dropped by the owner — the entries keep the CPU shape (D50); the diff is kept as `patches/0010`.** **Phase 8 (2026-12-05) is committed on the owner's word ("You can git commit this."): four commits on top of `5959ea7` — `164fa5d` the `alloc_trace` witness fix, `3e87fc2` the misplaced cfg gate, `0026992` the doc audit, `afcf88c` the FFI atom on the library scalar traits and `T::Real` on `CudaBlasFloat`; the rstsr tree is clean at `afcf88c`. The skill, the ADR and the PR texts are drafted in this directory; the rstsr-agents landing and the PRs wait on the owner ([`PLAN.md`](PLAN.md) §11.1).** **Review round 2 (2026-12-05 evening, D51): the NaN fill did not hold for f32 and c32 — fixed with a red-without-fix test and committed as `22153ad`; the six recommended simplification rows (`patches/0014`, 28 files, +377/−760) are committed on the owner's word as `03a016f` (sources) and `f750ad7` (tests); two more rows — `InfoRule` dropped, the `trsm` pedantic pin dropped (`patches/0015`, D54) — are committed as `f6fef79` and `9d2ffcd` (D55); the conformance seam (O10) — the whole body symlinked through two hooks, the hooks kept on D60 — is **committed** on the owner's word (D61): `bc3e2ea4` (the shared body) + `92bc4561` (the CUDA symlinks), the range being `patches/0016`; green on CUDA and OpenBLAS. Branch head `9d2ffcd`, nothing pushed. O7, O12 and the PR 1 prelude question wait on the owner ([`PLAN.md`](PLAN.md) §11.2).** **Review round 3 (2026-12-06, D62–D64): a kernel defect fixed, three decisions settled, the fixes committed `856ae19b`..`4131f5c5`; head `4131f5c5`, nothing pushed; O12 open ([`PLAN.md`](PLAN.md) §11.3).** Plan approved at gate G0 ("Approved, but not implement now."), grill closed 2026-12-03 (D0–D33 agreed; O1 settled); D34–D38 (2026-12-04) redirect phase 3b/4 to a line-for-line translation of the CPU builders ([`PLAN.md`](PLAN.md) §6.2); review round 1 in [`PLAN.md`](PLAN.md) §6.3. Nothing pushed, no PR opened; `rstsr-ffi` and `rstsr-agents` untouched. The purpose of this directory is to reach a shared understanding of the *shape* (FFI wrapper, driver tier, high-level API), turn it into decisions through a grilling session, and plan the implementation.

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
| `patches/` | one diff per phase against the rstsr tree: `0001` (superseded), `0002` (pre-plan bound-free drop), `0003` phase 1, `0004` phase 2, `0005` phase 3a — committed on `261203/cuda-linalg-w1`; `0006` (superseded — the phase-3b tree before the owner's review); `0008-flip-trans-to-core.diff` — `flip_trans` moved from blas-traits to core, against `7898d41` (commit `c658a2e`); `0007-phase3b-review-r1.diff` — the phase-3b tree against `7898d41` after review round 1, needs `0008` (commit `ee0fdb4`); `0009-phase5-6-entries-tests.diff` — phases 5 + 6 against `ee0fdb4`: the entries, the tests, four fixes to 3a/3b code and the `docs`-build repair (commits `23884dc`..`5959ea7`); `0010-lean-host-path.diff` — the lean host path of the `potrf` entries against `5959ea7`, tried and dropped by the owner (D50, PROBES P13); `0011-phase8-docs-audit-fixes.diff` — the phase-8 doc audit and its two bug fixes, against `5959ea7` (commits `164fa5d`, `3e87fc2`, `0026992`); `0012-scalar-traits-atom-and-real.diff` — the FFI atom on `CublasScalar`/`CusolverScalar`, `T::Real` on `CudaBlasFloat`, on top of 0011 (commit `afcf88c`); `0013-nan-fill-f32-c32.diff` — the NaN fill pattern per real width and the kernel's byte-wise fill, with its test, against `afcf88c` (commit `22153ad`); `0014-simplification-six-rows.diff` — O4, O5, O8, O9, the twin leftovers and the test helpers, against `22153ad` (committed as `03a016f` sources + `f750ad7` tests on the owner's word); `0015-o6-o11-info-rule-trsm-pin.diff` — `InfoRule` dropped, the `trsm` pin dropped, against `f750ad7` (committed as `f6fef79` + `9d2ffcd`, D55); `0016-o10-symlinked-conformance-body.diff` — the five copied conformance files become symlinks through a device-neutral shared body and two hooks, against `9d2ffcd` (commits `bc3e2ea4` + `92bc4561`, D56/D57, D60, D61); `0017-light-dedicated-files.diff` — no hooks: shared body at HEAD but for three lines, CUDA symlinks `cholesky`/`solve_triangular` and holds light dedicated `cho_factor`/`cho_solve`, against `9d2ffcd` (D58, **reverted** on D59); `0018-review-round-3.diff` — review round 3 (D62): the `tril`/`triu` generic-floor fix and its test, the witness fix, the module docs wired, the shared `stacked`/`stack_tensor`, small rows, against `92bc4561` (commits `856ae19b`..`4131f5c5`, D64) |
| [`skill-draft/`](skill-draft/cuda-linalg-translation/SKILL.md), [`adr-draft/`](adr-draft/adr-0013-cuda-linalg-tier.md), [`pr-draft/`](pr-draft/) | **phase 8**: the skill `cuda-linalg-translation` and ADR-0013 (to land in `rstsr-agents` on the owner's go), the PR 1 / PR 2 titles and bodies |
| [`bench/`](bench/README.md) | **phase 7**: the criterion bench of the entries on CUDA and on the CPU OpenBLAS device, the PyTorch/CuPy reference script, the run chain and the summarizer; the run of 2026-12-05 (tables: [`summary.md`](bench/results/run-2026-12-05/summary.md)) |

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

**Phase 7 (2026-12-05, rstsr `5959ea7`): the entries on CUDA against PyTorch
2.13.0+cu132, CuPy 14.1.1 and the CPU OpenBLAS device.** Full tables:
[`bench/results/run-2026-12-05/summary.md`](bench/results/run-2026-12-05/summary.md);
method and protocol: [`bench/README.md`](bench/README.md). Medians; RTX 5070
Laptop (sm_120, cuSOLVER 12.2.0 — the library PyTorch loads too; 2790 MHz under
load), Ryzen 9 9955HX, OpenBLAS 0.3.34 with 16 threads. `in place` is the
library call on a mutable tensor; PyTorch and CuPy always allocate.

| case | rstsr CUDA | PyTorch | CuPy | rstsr CPU | CPU / CUDA |
|---|---|---|---|---|---|
| matmul n = 4096, f32 / f64 | 10.6 ms / 408 ms | 9.59 ms / 391 ms | 9.48 ms / 391 ms | 67 ms / 120 ms | 6.3× / 0.29× |
| cholesky n = 1024, f32 | 668 µs | 299 µs | 683 µs | 822 µs | 1.2× |
| cholesky n = 4096, f32 | 7.52 ms | 4.48 ms | 7.4 ms | 23.1 ms | 3.1× |
| cholesky n = 256 / 1024 / 4096, f64 | 348 µs / 2.97 ms / 91.7 ms | 581 µs / 2.72 ms / 70.4 ms | 349 µs / 2.95 ms / 88.4 ms | 80.5 µs / 1.81 ms / 34.8 ms | 0.23× / 0.61× / 0.38× |
| solve_triangular n = 4096, 32 / 4096 columns, f32 | 1.06 ms / 8.55 ms | 908 µs / 9.95 ms | 1.39 ms / 10.2 ms | 17.7 ms / 34.7 ms | 17× / 4.1× |
| solve_triangular, 32 / 4096 columns, f64 | 5.11 ms / 223 ms | 4.99 ms / 228 ms | 5.78 ms / 228 ms | 34.3 ms / 71.6 ms | 6.7× / 0.32× |
| cho_factor, stack 1000 × 64 × 64, f32 / f64 | 33.1 ms / 77 ms | 322 µs / 1.01 ms | 400 µs / 1.27 ms | 6.6 ms / 9.43 ms | 0.20× / 0.12× |

What the numbers say (PLAN §10.1, PROBES P11–P12):

1. **`matmul` and `solve_triangular` are at parity** with PyTorch and CuPy
   (within ±10 %; the f32 solve with 4096 columns is 14 % quicker than
   PyTorch's). The entry's own cost is invisible: in place, from a view and
   from an off-order view differ by < 0.5 % at n = 4096.
2. **`potrf` is 1.3× (f64) to 1.7× (f32) behind PyTorch at n ≥ 1024, and
   CuPy is where we are.** Cause (P11): cuSOLVER's upper-triangle path is
   slower than its lower one on this machine (f32 7.57 vs 4.46 ms, f64 93.1
   vs 74.1 ms at n = 4096; the same library for PyTorch and us). The row-major
   device factors the row-major lower triangle, which is the column-major
   *upper* one — the slow path; the column-major device's default is the
   same. A "factor the fast triangle, transpose the factor" route would
   recover 1.3–1.7× for the price of one triangular transpose (≈ 1 ms at
   n = 4096, f64).
3. **The entry loop over a stack is host-bound for small matrices**: the
   entry costs the host 16 µs (16 × 16) to 22 µs (64 × 64) per matrix, f32 and
   f64 alike (P12); at 64 × 64 the device adds 11 µs (f32) or 55 µs (f64,
   cuSOLVER's blocked kernel). PyTorch's batched `cholesky` takes 0.05–1 µs
   per matrix: **76–350× quicker** than the loop, and quicker than the CPU
   device too (1.4–9.4 µs per matrix).
4. **On this laptop the GPU is worth it for f32 from n ≈ 1000** (cholesky 1.2×
   at 1024, 3.1× at 4096; triangular solves 4–17×), **and for f64 only with
   few right-hand sides** (6.7× at 32 columns): a GeForce's FP64 rate is
   1/64 of its FP32, so the 16 cores win f64 `potrf` (3×) and f64 matmul
   (3.4×).

**The lean host path (tried on the owner's word, 2026-12-05 evening;
[`patches/0010`](patches/0010-lean-host-path.diff), PROBES P13 — then
dropped by the owner, D50: the entries keep the CPU shape).** The `potrf`
entries would make the builder's per-call resources once per stack and
enqueue one bare `potrf` per slice; the other triangle would be zeroed by
one launch. Medians of the trial, µs per matrix ("host" = enqueue of a
16-matrix stack; "call" = a stack of 1000 closed by the sync):

| | f32 16 × 16 | f32 64 × 64 | f64 16 × 16 | f64 64 × 64 |
|---|---|---|---|---|
| `cho_factor`, host | 16.6 → 5.7 | 21.8 → 10.6 | 16.4 → 5.6 | 21.4 → 10.4 |
| `cho_factor`, call | 17.2 → 6.2 (2.8×) | 33.2 → 25.6 (1.3×) | 17.7 → 12.7 (1.4×) | 77.0 → 69.2 (1.1×) |
| `cholesky`, call | 24.7 → 6.3 (3.9×) | 35.3 → 25.4 (1.4×) | 24.8 → 12.7 (1.9×) | 79.9 → 69.1 (1.2×) |
| a loop of bare cuSOLVER calls | 6.0 | 23.7 | 12.2 | 65.9 |
| PyTorch batched | 0.049 | 0.32 | 0.098 | 1.0 |

The loop is at its floor now: the host costs the bare call's enqueue and
the call time *is* the bare call's device time (6–67 µs per matrix for
cuSOLVER's unbatched kernel). What remains to the batched libraries
(68–130×) a leaner host path cannot reach. `solve_triangular` stacks were
device-bound already (3 µs of host per slice, 5–68 µs of device). The
price is the entries' shape: the `potrf` loop is no longer the CPU entry's
loop (two calls instead of one builder call per slice), and the per-slice
twins of `cholesky`/`cho_factor` and the slice-index thread-local are gone.
Not in rstsr: the owner reverted it the same evening (D50). Tables:
[`bench/results/run-2026-12-05-lean/summary.md`](bench/results/run-2026-12-05-lean/summary.md).

Earlier numbers: the probes of [`PROBES.md`](PROBES.md) (P1–P9c: one `potrf`
builder call ≈ 19 µs of host and ≈ 54 µs of device time at n ≤ 64 — the
device figure was idle-clocked, it is 6–67 µs at the linalg clock, P13;
cuSOLVER f32 `potrf` 4.46 ms / f64 70.8 ms at n = 4096 for the *lower*
triangle), and the `tri` micro-benchmark. The pre-wave-1 baseline has no
linalg entry on CUDA at all.

## What is left (2026-12-05, after phase 7)

1. **O2 — settled (owner, 2026-12-05, D46)**: the entries keep the CPU shape.
2. **Phases 5 + 6 — committed** ([`PLAN.md`](PLAN.md) §9.1; six commits
   `23884dc..5959ea7` on `ee0fdb4`, the range = `patches/0009`): the four
   `rt::linalg` entries on `DeviceCuda` (`linalg/func_impl/`,
   `linalg/ref_impl_blas.rs`), `poisoned` in the prelude, the `lib.rs` gaps,
   the shared conformance body `entry_linalg_cuda` (35/35) and
   `entry_develop::test_linalg_entries` (5 tests, `f32`/`c32` included).
   **Still open with the owner**, now in the branch: the calls flagged in
   [`DECISIONS.md`](DECISIONS.md) (the slice-index thread-local, the CPU
   function names under `func_impl/`, the unconditional
   `rstsr-linalg-traits` dependency, the `rt::cuda::` route of `poisoned`),
   and the dropped `solve_general` parity lines of the CUDA
   `cho_solve` copies (residual only, until CUDA has `solve_general`).
3. **Phase 7, benchmarks — done** ([`bench/`](bench/README.md), tables in
   the Numbers section above): the entries against PyTorch, CuPy and the CPU
   device. Measured since (P13): the `trsm` entry loop — device-bound
   (3 µs of host per slice); the README tables are the "post-change"
   numbers — the baseline has no CUDA linalg entry to time.
   **The lean host path of the `potrf` entries was tried and dropped**
   (D50): at the bare-call floor, 2.8–3.9× quicker on stacks of 16 × 16
   (f32), 1.1–1.4× at 64 × 64 — but the `potrf` entries' loop would no
   longer be the CPU's. `rstsr` is at the clean `5959ea7`; the diff and its
   numbers are kept in [`patches/0010`](patches/0010-lean-host-path.diff)
   and PROBES P13 for a later wave.
4. **Phase 8, docs — committed; skill + ADR — drafted, waiting on the
   owner** (PLAN §11.1): the crate docs were audited and fixed, with two
   small bugs the audit found, and on the owner's remark the FFI atom moved
   to the library's scalar traits and `CudaBlasFloat` got a `T::Real` — four
   commits `164fa5d`..`afcf88c` (patch records `patches/0011`, `0012`). The
   skill `cuda-linalg-translation` ([`skill-draft/`](skill-draft/cuda-linalg-translation/SKILL.md))
   and ADR-0013 ([`adr-draft/`](adr-draft/adr-0013-cuda-linalg-tier.md)) are
   fact-checked drafts; they land in `rstsr-agents` only on the owner's go.
   Open and offered: a test guarding the `trsm` pedantic-math pin.
   **Review round 2** (PLAN §11.2, D51–D53): the NaN-fill fix is committed
   (`22153ad`); the six recommended rows (`patches/0014`) are committed as
   `03a016f` + `f750ad7` (D53); O6 and O11 done on D54, **uncommitted** as
   `patches/0015` (PROBES P15: the pin was inert), then committed as
   `f6fef79` + `9d2ffcd` (D55); O10 tried on D56, reshaped on D57 and on
   D58 (light dedicated files, reverted on D59), hooks kept on D60 — the
   symlinked shape works, committed on D61 as `bc3e2ea4` + `92bc4561`
   (= `patches/0016`), CUDA and OpenBLAS green; head `92bc4561`, nothing pushed. O7, O12 and the PR 1 prelude question wait for the owner's
   decisions.
   **Review round 3** (2026-12-06, D62; PLAN §11.3): a third two-axis review found a
   **defect** — the `tril`/`triu` generic-floor kernel kept the wrong triangle and was
   never reached by a test (the view overload makes the input contiguous first) — fixed
   (the walk-order flag stays, it only picks the write pattern; the decode follows
   the walk) and tested through `view_mut`s at a moderate and an extreme `k`; the owner settled the three open questions (the
   prelude placement is accepted, `poisoned()` stays, the three `doc.md` are wired as
   module docs); with the other kept rows the tree is `patches/0018` (18 files,
   +168/−192), committed on his word (D64) as `856ae19b`..`4131f5c5`; CUDA 172/218/35/249, OpenBLAS 403, clippy,
   fmt, docs green; the `i32` refusal unit tests dropped on the owner's word (D63).
   Still open: O12.
5. **PRs**: PR 1 = `59ee7a2` + `9312542`, PR 2 = the CUDA commits stacked on
   it, plus the ten of 2026-12-05 (six, then the four of phase 8); titles and bodies
   drafted in [`pr-draft/`](pr-draft/); from the fork
   remote, opened only on the owner's word. The local `main` ref is still at
   the base `678f4fd` (not fetched).
6. **Commits** for phases 7–8: each on the owner's explicit instruction
   (D48).
7. **Optional measurements, not run**: `potrfBatched` or an own small-n
   kernel against the 47.6 µs cuSOLVER kernel.
8. **Outside this wave, noticed on the way**: `core_func/operators/test_tri`
   (packed triangular pack/unpack) stays excluded on CUDA.
9. **Candidates for wave 2, from the phase-7 numbers** (not decided):
   a batched `potrf` entry (`potrfBatched`; 68–130× on stacks of small
   matrices, P12/P13); the fast-triangle route for the row-major default
   (1.3–1.7× at n ≥ 1024, P11). The third candidate, less host work per
   slice of the entry loop, is **tried and dropped** (item 3; D50): it
   reaches only the floor of cuSOLVER's unbatched kernel, 68–130× behind
   the batched libraries, at the price of the entries' shape.

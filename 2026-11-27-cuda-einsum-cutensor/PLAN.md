# PLAN — cuTENSOR-backed `einsum` / `tensordot` on `DeviceCuda`

Decisions: `DECISIONS.md` (D1-D14). Base: rstsr `261021/cuda` at `6b1b37e` (the wrapper commits
`618fd38`..`6b1b37e` are below it). Every batch leaves the crate compiling and the gates below
green; a commit follows each batch **only on the owner's instruction** (coauthor trailers per the
`git-commit-coauthor` skill; subject `rstsr-cuda (feat): ...`), as in the wrapper session. No PR.

## Gates (every batch)

`cargo test -p rstsr-cuda --lib` · hardware tests `--test test_einsum` (skip lines say why; the
cuTENSOR version is printed) · `cargo clippy -p rstsr-cuda --all-targets` 0 · `cargo doc -p
rstsr-cuda -D warnings` (and the facade with the `cuda` + `cutensor` features from B3 on) · touched
files fmt-clean · the facade's `test_cuda_prelude` path check once the prelude exports land.

## B1 — skeleton: flags, parse, module map

- `src/einsum/mod.rs` (module map + docs), `flags.rs`: `CutensorCompute32F`, `CutensorCompute64F`,
  the `CutensorComputeMode`-style resolution (output type -> flag field; variant -> descriptor;
  table / symbol fallback to strict) and the `CudaRuntimeFlags` fields `cutensor_compute_32f`,
  `cutensor_compute_64f`, `trace_einsum` (`src/flags.rs`, defaults, the static default table).
- `parse.rs`: subscripts -> label table and per-operand mode arrays (`char` -> `i32`), the diagonal
  view derivation, the stride-0 broadcast view derivation (extent-1 label, missing `...` dims),
  zero-extent classification, the extent checks that precede the path call.
- Cargo: `opt-einsum-path` (workspace, `par_rand`); `lib.rs` module row; `#![cfg(cutensor_bindings)]`
  gating.
- Tests: `--lib` units for flags resolution (every variant x output type, the fallbacks) and parse
  (every feature of the matrix that is pure layout).

## B2 — tensordot on the engine (two-operand step)

- `engine.rs`: operand preparation + the `contract` step (Hadamard / outer / A-only labels), beta =
  0 overwrite, stream-slot workspace, the stride-0 materialize-and-retry, the strict-descriptor
  retry, `trace_einsum` line; the two-operand entry used by tensordot now and by the path later.
- `tensordot.rs`: `tensordot[_f]`, `tensordot_with_output[_f]` (tblis signature), the core
  `DeviceTensordotAPI<T, T, T, DA, DB, DC>` impl through the engine (replaces the `linalg.rs` impl;
  its module doc rewritten; the `tensordot_gemm_layouts` import dropped), `DeviceExtTensordotAPI`
  promotion copies (cast kernels into contiguous temporaries, then the same-dtype path).
- Prelude exports for the tensordot entries.
- Tests `tests/test_einsum.rs`: the two-operand matrix (dtypes x layouts x {pairwise, batched,
  A-only label, Hadamard, outer, zero extent} x output forms x orders), `ext_tensordot` promotion
  cases, the refusal matrix (extent mismatch, unequal diagonal extents, stride-0 output view,
  rank > 64), library-absent decline (`UnImplemented` by name — exercised by a device whose handle
  slot is `None` when a second, symlink-free `LD_LIBRARY_PATH` run is made, else documented as
  unreachable in-process).

## B3 — einsum: path engine, single-operand families, entries

- `path.rs`: the `opt-einsum-path` call -> a step list (operand handles, per-step subscripts, the
  intermediate shapes), one step for one or two operands.
- `engine.rs`: single-operand families (`reduce` `OP_ADD`, `permute`, identity copy, stride-0 +
  `permute` broadcast-up), multi-step execution with contiguous temporaries, the final step into
  the output at any strides, zero-extent short-circuits.
- `tensor.rs`: `einsum[_f]`, `einsum_with_output[_f]`, `TensorCudaEinsumFromAPI` (`einsum_from[_f]`).
- Prelude exports; facade path check (`rt::cuda::einsum`, `rt::cuda::einsum_from`).
- Tests: the full matrix (3- and 5-operand paths, permute, broadcast-up, reduce, scalar output,
  diagonal, `...`, implicit output) against the test-local naive einsum oracle; `_from` overwrite
  semantics; strided outputs.

## B4 — plan cache, bench, docs, review

- `cache.rs`: the per-ordinal plan cache on the object layer (`with_alignment(size_of::<T>())`,
  key = family + dtype + operand facts + modes + descriptor + workspace limit); the executor
  switches from the one-shots to cached plans with identical results.
- Wrapper: `unsafe impl Send + Sync for Plan` with the reasoning in its doc, and the hardware test
  that one `Plan` executes from four threads on one handle (`tests/test_cutensor_wrap.rs`).
- `benches/bench_einsum.rs` (`harness = false`): the D13 cells — GEMM shapes vs the cuBLAS matmul
  chain (acceptance within 10 %), non-GEMM one-shot vs cached plan, planning cost on 64^3 and the
  cache hit; numbers in the trajectory README.
- Docs: the module doc (entry list, flags, the conjugate pointer example, the numerics notes —
  intermediates of the halves, the strict-fallback trace), crate-doc rows (`lib.rs`), facade doc.
- Two-axis review (standards + spec) of the whole span; fixes in place; gates re-run.
- Trajectory: README (commits, numbers, findings), memory notes, `DECISIONS.md` amendments.

## Not in scope (recorded so nothing is silently assumed)

Conjugate entries; `_with_mode` entries; a driver set or fallback engine for either entry; a pack
tier; native mixed-dtype cuTENSOR rows; `contract_trinary` steps; an algorithm / JIT flag;
environment variables; an allocator or caching for the temporaries.

---

## Outcome (2026-11-29)

All four batches implemented and committed on `261021/cuda`: B1 `b69a302` (flags + parse; the
repo-wide rustfmt normalization of the working tree landed separately as `47155ab`), B2 `5156818`
(tensordot on the engine; the view-GEMM impl substituted), B3 `423239d` (einsum path engine,
single-operand families, entries), B4 `596cd7b` (plan cache + `Plan: Send + Sync` + bench + docs).
Gates at the tip: full suite 345 passed on hardware (cuTENSOR 2.7.0), clippy `--all-targets` 0,
`cargo doc -D warnings` clean, fmt clean; the facade `test_cuda_prelude` pins
`rt::cuda::einsum` / `rt::cuda::tensordot`.

Bench (`benches/bench_einsum.rs`, RTX 5070 Laptop sm_120, cuTENSOR 2.7.0, median of 5):

| family | dtype | shape | path | median ms |
|---|---|---|---|---|
| gemm | f64 | 1024^3 | einsum cached / tensordot / cuBLAS chain | 6.643 / 6.655 / 6.636 |
| gemm | f32 | 1024^3 | einsum cached / tensordot / cuBLAS chain | 0.180 / 0.186 / 0.184 |
| gemm | f64 | 2048^3 | einsum cached / tensordot / cuBLAS chain | 53.09 / 53.25 / 53.28 |
| gemm | c64 | 1024^3 | einsum cached / tensordot / cuBLAS chain | 20.71 / 20.75 / 20.71 |
| non-gemm | f64 | 64x(256,256)x(256,256) | pnk,pkm->pnm | 6.35 |
| non-gemm | f64 | (16,16,16)^2 | abc,cbd->ad | 0.017 |
| non-gemm | f64 | nao=32 | μi,νa,μνκλ,κj,λb->iajb | 0.876 |
| reduce | f64 | 4096x4096 | ij->j | 0.412 (325.6 GB/s) |
| host-cost | f64 | 64^3 | cold plan / warm cache hit | 249 us / 28 us |

Acceptance D13 met: every GEMM cell is within 0.3 % of the cuBLAS chain (bound: 10 %). The f64
cells sit at the laptop card's throttled FP64 rate (~0.3 TFLOP/s), which is why the relative
placement matters, not the absolute numbers.

Implementation notes (deltas from the plan text):
- The engine's attempts route through the plan cache from B2 on (not only the last batch): the
  one-shot wrap entries remain the wrap's public API, but einsum/tensordot execute through cached
  plans from the first batch that needed them — simpler than switching later and identical in
  results.
- Negative strides turned out unreachable: rstsr's `Layout::new` validates strides
  non-negative, so no operand can arrive needing a flip; the wrap refuses one anyway (defense in
  depth) and `OperandPlan::needs_copy` was dropped as dead.
- opt-einsum-path rejects an output label occurring in no input (as the parser's own rule) — the
  NumPy-only broadcast-up form `i->ij` is therefore not served, matching tblis; documented in the
  module doc and pinned by a refusal test.
- The path's per-step terms and operand indices are both ascending, and the removal bookkeeping
  removes right-to-left then reverses — pinned by the path unit tests.

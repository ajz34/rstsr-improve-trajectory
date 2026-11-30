# 2026-11-27 — cuTENSOR-backed `einsum` / `tensordot` on `DeviceCuda`

Grilled, probed, and implemented: a cuTENSOR-backed `einsum` / `tensordot` layer for the CUDA
device (`rstsr-cuda/src/einsum`), the general contraction entries the wrapper session built the
machine layer for. The owner's positions that shaped it: **no conjugate entries** (conjugation is
`cutensor_wrap`'s advanced usage; einsum is common usage), **standalone cuTENSOR flags** (never
reading the matmul `compute_type_*`), and — round 3 — **tensordot on the cuTENSOR engine only**
(the former view-GEMM impl is substituted; no driver set, no pack tier).

## Timeline

| date | what |
|---|---|
| 2026-11-27 | grill rounds 1-2 (round 2 never answered), probes 1 and 2 dispatched |
| 2026-11-28 | probes recorded; the session paused in favour of the wrapper task (`../2026-11-28-cuda-cutensor-wrap/`) |
| 2026-11-29 | re-grill (round 3) on top of `cutensor_wrap`; decisions D1-D14; batches B1-B4 implemented on rstsr `261021/cuda` |

## Commits (rstsr, branch `261021/cuda`)

| commit | batch | content |
|---|---|---|
| `47155ab` | — | the repo-wide rustfmt normalization found uncommitted in the tree (kept out of B1, landed separately) |
| `b69a302` | B1 | `einsum/flags.rs` (`CutensorCompute32F/64F`, `CutensorComputeMode`), `einsum/parse.rs` (label table, extents, prepared layouts, zero cases), `CudaRuntimeFlags::{cutensor_compute_32f, cutensor_compute_64f, trace_einsum}`, prelude exports, the `opt-einsum-path` dependency |
| `5156818` | B2 | `einsum/engine.rs` (the step executor + retry ladder + trace), `einsum/tensordot.rs` (`tensordot[_f]`, `tensordot_with_output[_f]`, the core `DeviceTensordotAPI` impl, `DeviceExtTensordotAPI` by promotion copies); the view-GEMM impl of `linalg.rs` removed |
| `423239d` | B3 | `einsum/path.rs` (opt-einsum-path -> steps), `einsum/tensor.rs` (`einsum[_f]`, `einsum_with_output[_f]`, `TensorCudaEinsumFromAPI`), `run_plan` (families, intermediates, final step into the output); the naive-oracle test matrix; the facade prelude pins |
| `596cd7b` | B4 | `einsum/cache.rs` (the per-ordinal plan cache), `Plan: Send + Sync` + the four-thread shared-plan test, `benches/bench_einsum.rs`, docs |
| `7d07a88` | fix | a named guard against an empty contraction path (self-review) |
| `e9645ad` | fix | the two-axis review findings: split doc comment reattached, stride-0-arriving operands marked for the materialize rung, strict-on-materialized retry, the D5 trace line (resolved descriptor by name, workspace bytes, planning time), the flags exercise actually routing through the flagged device, the new D12/D13 cells (`REVIEW.md`) |

## Environment

rstsr `261021/cuda` from `937ce04` (+ the wrapper commits below it). NVIDIA GeForce RTX 5070
Laptop GPU (sm_120), CUDA 13.2, libcutensor 2.7.0 pip wheel (SONAME symlink on `LD_LIBRARY_PATH`
for the Rust tests: `probe2/lib`). Gates at the tip: full suite **345 passed / 0 failed** on
hardware, clippy `--all-targets` 0, `cargo doc -D warnings` clean, fmt clean; the facade's
`test_cuda_prelude` pins `rt::cuda::einsum` / `rt::cuda::tensordot`.

## Bench (`benches/bench_einsum.rs`, median of 5, release)

| family | dtype | shape | path | median ms |
|---|---|---|---|---|
| gemm | f64 | 1024^3 | einsum cached / tensordot / cuBLAS chain | 6.643 / 6.655 / 6.636 |
| gemm | f32 | 1024^3 | einsum cached / tensordot / cuBLAS chain | 0.180 / 0.186 / 0.184 |
| gemm | f64 | 2048^3 | einsum cached / tensordot / cuBLAS chain | 53.09 / 53.25 / 53.28 |
| gemm | c64 | 1024^3 | einsum cached / tensordot / cuBLAS chain | 20.71 / 20.75 / 20.71 |
| non-gemm | f64 | 64 x (256,256)^2 | `pnk,pkm->pnm` | 6.35 |
| non-gemm | f64 | (16,16,16)^2 | `abc,cbd->ad` | 0.017 |
| non-gemm | f64 | nao=32 | `μi,νa,μνκλ,κj,λb->iajb` (five-operand path) | 0.876 |
| reduce | f64 | 4096^2 | `ij->j` | 0.412 (325.6 GB/s) |
| host-cost | f64 | 64^3 | cold plan / warm cache hit | 249 us / 28 us |

**Acceptance (D13) met**: every GEMM cell is within 0.3 % of the cuBLAS matmul chain (bound
10 %). The f64 absolute rate (~0.3 TFLOP/s) is this laptop card's throttled FP64; the cuBLAS rows
sit on the same rate, so the placement is the finding. The warm cache hit (28 us at 64^3) includes
allocation and re-validation; the plan execute alone is ~2 us.

## Findings and deltas

- **Negative strides are unreachable in rstsr**: `Layout::new` validates strides non-negative, so
  the plan's "materialize negative strides" tier was dead and dropped (memory note
  `rstsr-layout-no-negative-strides`); the wrap still refuses one at descriptor creation.
- **opt-einsum-path step bookkeeping**: step terms AND operand indices are both ascending; an
  executor removes right-to-left then reverses (memory note `opt-einsum-path-facts`).
- **Output labels in no input** are rejected by opt-einsum-path's parser (NumPy-only
  broadcast-up `i->ij` unservable) — matches tblis; pinned by a refusal test.
- The engine routes every attempt through the plan cache from B2 on (simpler than switching
  later); the wrap one-shots stay the wrap's public API.
- Probe 2's facts (C must be a valid pointer at `beta = 0`; contraction extent mismatches never
  rejected at create; duplicate labels silently diagonal) are all honored: the engine passes the
  output pointer as C, the parser is the extent gate, and repeated subscripts go through explicit
  diagonal views.

## Structure

`GRILL-INIT-PROMPT.md` (fact base incl. both probe sections), `GRILL-R{1,2,3}-QUESTIONS.md` (R2
superseded, never answered), `GRILL-R1-ANSWERS.md` (committed verbatim), `probe/` +
`probe2/` (reports + raw logs; their `bin/` + `lib*/` ignored), `DECISIONS.md` (D1-D14 + the
execution record), `PLAN.md` (batches + outcome). The review record lands in `REVIEW.md`.

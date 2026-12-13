# GEMM compute-policy routing — task report

Date: 2026-12-13. Status: implemented and green on the branch, not committed; the measurements below
are the evidence behind the design in [`DECISIONS.md`](DECISIONS.md).

## What the task set out to settle

`rstsr-cuda` exposed compute modes as type-level selections, and only an `f32` output had the full
set. A `f64` or complex product could not ask for the vendor's floating-point emulation; a mode the
selected route could not honour was silently replaced by native arithmetic; the cuBLASLt workspace
was a fixed 32 MiB per stream and the classic handle had none.

The task had to settle:

- the vocabulary and its naming: a runtime policy, the mode a rule carries, and the rule itself;
- how rules are ordered, when a typed `Vec` is empty, and what exhaustion means;
- the workspace policy: a cap, a two-tier heuristic query, an OOM ladder, and a release;
- how a policy is enforced at run time when acceptance is not engagement;
- how a caller can inspect a decision without launching, and verify emulation when it matters;
- the public API: per-call entries, expansion helpers, and the removal of the type-level machinery.

## Implementation summary

Branch `261213/gemm-compute-policy` in `rstsr`, uncommitted. Four steps, each compiling and green on
its own:

1. **Vocabulary and resolution.** `rstsr_cuda::compute_mode` with `OutputType`, `ComputePolicy`,
   `Reduction`, `FixedMantissaBits`, `ComputeMode` and `ComputeRule`; ordered resolution in
   `CudaRuntimeFlags::compute_fallback`; the per-call entries of `TensorCudaMatMulAPI`; the
   type-level mode trait, the `WithMode` parameter, the mode enums and the fixed-mantissa side field
   removed. An empty rule list reproduces the old `Default` arithmetic for every output type.
2. **Workspace policy.** `WorkspacePolicy` and `WorkspaceOom`, the per-stream grow-only buffer that
   is resettable and ordered against in-flight work, the 32 MiB / cap two-tier cuBLASLt query, the
   modest / cap sizing of the classic and `cublasGemmEx` routes, the shrink ladder, and the
   bytes / release / requirement utilities.
3. **Runtime capability and observability.** In-crate symbol lookups, loaded cuBLAS/cuBLASLt
   versions, compute capability, the cuBLASLt emulation capability bit, the call-scoped compute
   scope, the opt-in mantissa readback under `verify_compute`, the non-launching `resolve_matmul`
   family, and the extended `trace_matmul` line.
4. **Tests, documentation, ADR.** The policy × output-type matrix, capability and verification
   tests, the workspace tests, the doc page and the ADR.

## Measured facts

Environment: NVIDIA GeForce RTX 5070 Laptop GPU, compute capability 12.0, 36 SMs, 7683 MiB; CUDA
13.4 toolkit; cuBLAS and cuBLASLt 13.8 (`130800`); no emulation-related environment variable set.
Timings are single-shot `cudaEvent` measurements, indicative rather than benchmark numbers.

### `cublasGemmEx` FP64 fixed-point, 2048³

| handle workspace | status | time | readback | conclusion |
|---|---|---|---|---|
| 0 MiB | success | 81.9 ms | sentinel untouched | native FP64 ran; success is not evidence |
| 32 MiB | success | 29.98 ms | 54 | emulated, but ~6x slower than the large budgets |
| 128 MiB | success | 4.8 ms | 54 | emulated |
| 512 MiB | success | 5.1 ms | 54 | emulated |

The zero-byte case is why an `Emulated` rule refuses a zero-byte workspace instead of launching: the
call returns success and a correct native product, with no flag and no error.

### cuBLASLt eager FP64 emulation: minimum workspace

| shape | minimum workspace |
|---|---|
| 2³ | 66.83 MiB |
| 512³ | 74.76 MiB |
| 2048³ | 308.01 MiB |
| 4096³ | ~976 MiB (no emulation-capable algorithm within the 512 MiB cap) |

The requirement is budget-driven and has a large near-constant term; it is not proportional to the
operand footprint and cannot be estimated from the shape alone.

### Fixed mantissa control

- Under fixed control the readback equals the request exactly: 40, 55 and 8 bits were observed.
- Fixed 8 bits took 97.6 ms against 3.4 ms at 55 bits (about 29x slower) and was far less accurate
  (1.4e-2 against 1.5e-15 relative error). A low fixed count is not a speed knob.
- Under dynamic control a maximum-bit cap is silently ignored (8 and 20 bits still read back 61).
- The dynamic count itself is chosen by the vendor; 54–61 bits were observed for real `f64`,
  depending on the route, shape and chosen algorithm.

### `f32` BF16x9 on compute capability 12.0

The cuBLASLt heuristic returned 8 algorithms under both the `PERFORMANT` and the `EAGER` strategy,
and none carried `CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT` (capability bit 0). The
`Emulated` `f32` rule therefore declines on this GPU; BF16x9 needs compute capability 10.0 or 10.3.
The capability bit, not the heuristic status, is what reports it.

### Classic routes

`cublasZgemm` and `cublasDgemm` do emulate the fixed-point math mode under the eager strategy;
readback confirmed it (54–62 bits depending on the run). The typed complex entry is therefore a
candidate for `Emulated` `c64`, and the code records that as a measured property rather than
assuming it.

### Accuracy, 512³ `f64`, uniform operands in [-1, 1]

| policy | max relative error |
|---|---|
| `Effective` | 6.1e-16 |
| `Emulated`, fixed 40 bits | 6.4e-13 |
| `Emulated`, dynamic (verified) | 1.9e-15 |

### Tests and checks

- Library tests: 250 passed.
- Doc tests: 15 passed.
- `entry_develop`: 280 passed.
- `test_linalg`: 53 passed.
- `cargo clippy` with `-D warnings`: clean.
- `CUDARC_CUDA_VERSION` 12060, 12090 and 13000 build checks: pass.

## Conclusion and open follow-ups

The design is implemented and green on `261213/gemm-compute-policy`; the code remains uncommitted
until the user explicitly instructs a commit. A benchmark run was not part of this task, so the
timings above are probe evidence, not a performance result.

Open follow-ups:

- benchmark the emulated routes against native across shapes, batches and both real and complex
  `f64`, including the first-call module load;
- validate BF16x9 `f32` emulation on compute capability 10.0/10.3 hardware, which this GPU cannot
  exercise;
- calibrate on more architectures and toolkits; every number here is one consumer GPU and one
  toolkit;
- extend the vocabulary to cuTENSOR contractions, `trsm` and cuSOLVER, where the same policy has to
  be translated into a different native control;
- calibrate special values, cancellation, overflow/underflow, NaN/Infinity and complex arithmetic,
  and document the limits without claiming IEEE equivalence.

## References

- [`DECISIONS.md`](DECISIONS.md) — the settled design decisions and their evidence.
- [`DISCUSSION-UNDERSTANDING.md`](DISCUSSION-UNDERSTANDING.md) — the model and rationale.
- [`probe/RESULTS.md`](probe/RESULTS.md) — the cuBLASLt emulation probe.
- [`probe/RESULTS-ADDENDUM.md`](probe/RESULTS-ADDENDUM.md) — the workspace dependence and small-shape
  measurements.

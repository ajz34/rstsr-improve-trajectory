# Addendum — workspace dependence of the emulated routes, and small-shape requirements

Task directory: `2026-12-11-gemm-computetype-route/probe/`.
Files: `probe_ex_ws.cu`, `probe_lt_small.cu` (sources), `results_ex_ws.txt`,
`results_lt_small.txt` (raw program output this report is transcribed from).

Build / run (exactly what was executed, 2026-12-13):

```
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_120 probe_ex_ws.cu -o probe_ex_ws -lcublas -lcublasLt
./probe_ex_ws > results_ex_ws.txt 2>&1
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_120 probe_lt_small.cu -o probe_lt_small -lcublas -lcublasLt
./probe_lt_small > results_lt_small.txt 2>&1
```

Environment as in `RESULTS.md` §0 (RTX 5070 Laptop GPU, CC 12.0, 7683 MiB, driver 595.112.07,
CUDA runtime 13.4, cuBLAS/cuBLASLt 13.8). Both runs exited 0.

Why this addendum exists: `RESULTS.md` measured the cuBLASLt route's budget-driven behaviour, but
not (a) whether the `cublasGemmEx` route emulates when the handle has **no** user workspace, nor
(b) the workspace an emulated algorithm needs on **small** shapes. Both decide the workspace
policy: (a) says a zero-byte workspace must be a "does not fit" for an emulated rule on the classic
routes, and (b) says the emulated tier cannot assume any constant floor or a size-proportional
estimate.

## A. `cublasGemmEx`, real `f64`, 2048^3, `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT`, strategy `EAGER`

The handle strategy is set to `EAGER`, the readback pointer to a device `int32`, and the workspace
by `cublasSetWorkspace`. The sentinel `-12345` is written before every call; an unchanged sentinel
means emulation did not run (`RESULTS.md` §5: the pointer is left untouched in that case).

| handle workspace | status | time (ms, single shot) | readback | conclusion |
| --- | --- | --- | --- | --- |
| 0 MiB | 0 | 81.9 | `-12345` (unchanged) | **native FP64 ran** — `EAGER` alone does not make `cublasGemmEx` emulate |
| 32 MiB | 0 | 30.0 | 54 | emulated, but ~6x slower than below |
| 128 MiB | 0 | 4.8 | 54 | emulated |
| 512 MiB | 0 | 5.1 | 54 | emulated |

Consequences:

1. **Success is not evidence.** With zero workspace the call returns `CUBLAS_STATUS_SUCCESS` and
   computes a correct native-FP64 product at native speed. An emulated rule on the classic routes
   therefore refuses a zero-byte workspace budget instead of launching.
2. **An emulated policy gives the classic handle the whole cap.** 32 MiB is enough to emulate but
   costs ~6x; the requirement is not proportional to the problem and must not be estimated.
3. The retained count reported here is **54**, while `RESULTS.md` measured 61 for real `f64` under
   its configuration. The dynamic count depends on the selected algorithm, so nothing may hardcode
   it; only an explicitly requested fixed count is asserted equal to the readback.

## B. cuBLASLt, `f32` BF16x9 (`CUBLAS_COMPUTE_32F_EMULATED_16BFX9`), 512^3, 512 MiB budget

| strategy (`CUBLASLT_EMULATION_DESC_STRATEGY`) | descriptor | attach | heuristic | algos returned | first algo emu cap | first algo workspace |
| --- | --- | --- | --- | --- | --- | --- |
| `PERFORMANT` (1) | 0 | 0 | 0 | 8 | 0 | 128 B |
| `EAGER` (2) | 0 | 0 | 0 | 8 | 0 | 128 B |

Every returned algorithm lacks `CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT`, under the eager
descriptor too. On this GPU (CC 12.0) the `f32` emulated rule therefore **does not fit** on
cuBLASLt, and the capability bit is what reports it — the heuristic itself succeeds.

## C. cuBLASLt eager FP64 fixed-point emulation, small shapes, 512 MiB budget; `cublasGemmEx` with a 512 MiB handle workspace

Shapes are column-major `A (m x k)`, `B (k x n)`, `C (m x n)`; operands are `0x3f`-filled
placeholders (timing and accuracy are not measured here, only engagement and requirement).

| shape (m x n x k) | Lt algos returned | first algo emu cap | first algo workspace | `cublasGemmEx` readback |
| --- | --- | --- | --- | --- |
| 2 x 2 x 2 | 1 | 1 | 66.83 MiB | 54 |
| 16 x 16 x 16 | 1 | 1 | 66.83 MiB | 54 |
| 64 x 64 x 64 | 1 | 1 | 66.83 MiB | 54 |
| 200 x 180 x 300 | 1 | 1 | 71.10 MiB | 54 |
| 512 x 512 x 512 | 1 | 1 | 74.76 MiB | 54 |

Consequences:

1. **There is a large near-constant term.** A 2^3 product needs 66.83 MiB to emulate on cuBLASLt;
   the requirement grows only slowly with the shape (74.76 MiB at 512^3, 308 MiB at 2048^3 per
   `RESULTS.md` §2). So "below the requirement" is the normal case for small problems under a
   small cap, and the policy must treat it as "does not fit", not as degradation.
2. `cublasGemmEx` emulates even a 2^3 product once the handle owns a large workspace (readback 54
   on every row), so the classic routes have no minimum shape either.

## Caveats

- Timings are single-shot `cudaEvent` measurements including first-call module load; the 128 MiB
  and 512 MiB rows differ by noise. They are indicative only.
- The operands are pattern bytes, not a numerical sample; nothing here measures accuracy.
- The readback of 54 versus `RESULTS.md`'s 61 is reported as observed, not explained; the two runs
  differ in algorithm selection (shape, route, budget).

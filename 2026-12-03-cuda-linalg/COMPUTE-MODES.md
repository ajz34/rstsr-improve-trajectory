# Compute modes: do TF32-class math modes reach the linalg drivers?

Agent-authored 2026-12-03, at the owner's request ("check if compute type
like TF32 will affect efficiency or precision, and see if they really need
to be integrated into somewhere in cusolver"). Machine: RTX 5070 Laptop GPU
(Blackwell, sm_120), CUDA 13.2, PyTorch 2.13.0+cu132, CuPy 14.1.1. Scripts:
`/tmp/probe_tf32.py`, `/tmp/probe_trsm2.py`, `/tmp/probe_emul.py` (not
committed — one-shot). Protocol caveat: no clock locking; the numbers are
for *decisions between modes measured in the same run*, not for acceptance
gates.

## The API surface (installed 13.2 headers, cudarc 0.19.10 @ ec1cac7)

| library | knob | members | where it lives |
|---|---|---|---|
| cuBLAS | `cublasMath_t`, `cublasSetMathMode(handle, mode)` | `CUBLAS_DEFAULT_MATH = 0`, `TENSOR_OP_MATH = 1`, `PEDANTIC_MATH = 2`, `TF32_TENSOR_OP_MATH = 3`, `FP32_EMULATED_BF16X9_MATH = 4`, `FP64_EMULATED_FIXEDPOINT_MATH = 8`, `MATH_DISALLOW_REDUCED_PRECISION_REDUCTION = 16` | **handle state** (`cublas_api.h:172-192`; bound in cudarc; already used by the matmul driver: `MathMode`/`with_math_mode` in `matmul/drivers/cublas.rs`) |
| cuSOLVER | `cusolverMathMode_t`, `cusolverDnSetMathMode(handle, mode)` | `CUSOLVER_DEFAULT_MATH = 1`, `FP32_EMULATED_BF16X9_MATH = 2`, `FP64_EMULATED_FIXEDPOINT_MATH = 4` (13.2+), `FP32_FP64_EMULATED_MATH = 6` (13.2+) | **handle state** of the cuSOLVER handle (`cusolver_common.h`; `cusolverDnSetMathMode`/`GetMathMode` bound in cudarc; **no TF32 member exists in 13.x**) |

Facts behind the table:

- The two handles are independent. cuSOLVER owns an internal cuBLAS
  handle; the cuSOLVER 13.4 documentation states that "cuBLAS environment
  variables, enabling floating point emulated math, won't affect the
  cuSOLVERDn internal cuBLAS handles", and that "the workspace sizes
  returned by `*_bufferSize` APIs may depend on the math mode and emulation
  strategy" ([cuSOLVER docs, 13.4.2](https://docs.nvidia.com/cuda/archive/13.4.2/cusolver/index.html#2)).
- `CUSOLVER_DEFAULT_MATH` is documented as "the default math mode. Tensor
  Cores will be used whenever possible" ([cuSOLVER library PDF](https://docs.nvidia.com/cuda/pdf/CUSOLVER_Library.pdf#3#46#3)) —
  what that means for f32 **had to be measured** (below).
- PyTorch sets the **cuBLAS** handle's math mode from
  `torch.backends.cuda.matmul.allow_tf32` (`CublasHandlePool.cpp:649-654`:
  `CUBLAS_TF32_TENSOR_OP_MATH` or `CUBLAS_DEFAULT_MATH`) and never calls
  `cusolverDnSetMathMode`; CuPy binds neither `cusolverDnSetMathMode` nor a
  TF32 cuBLAS constant. So neither framework offers a TF32 linalg path.
- NVIDIA's own iterative-refinement solver work relies on
  `cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH); cublasStrsm(...)`
  ([Haidar et al., 2021](http://icl.cs.utk.edu/newsletter/presentations/2021/Haidar-Tensor-Core-Accelerated-Iterative-Refinement-Solvers-and-Its-Impact-on-Scientific-Computing-03-05-2021.pdf#1#1#1)) —
  `trsm` is on the TF32 list.

## Measurements (N = 4096, SPD matrix, residuals evaluated in f64)

### cuBLAS `Strsm` honors the handle math mode — TF32 is inherited by anyone who shares the handle

| RHS | math mode | time | rate | `‖Lx−b‖/‖b‖` |
|---|---|---|---|---|
| 32 | `DEFAULT_MATH` | 0.937 ms | 0.6 TFLOP/s | **1.1e-7** |
| 32 | `TF32_TENSOR_OP_MATH` | 0.837 ms (−11 %) | 0.6 | **9.9e-5** |
| 4096 (square — the `cho_solve`/inverse shape) | `DEFAULT_MATH` | 10.87 ms | 6.3 TFLOP/s | **1.6e-7** |
| 4096 | `TF32_TENSOR_OP_MATH` | 8.19 ms (−25 %) | 8.4 | **9.9e-5** |

TF32 costs ~600× in residual for 11–25 % in time (TF32's tensor-core
throughput is ~4–8× FP32 on GEMM, but `trsm` is a sequence of
 triangular-panel updates and is not GEMM-bound).

### cuSOLVER `potrf` under the default mode — f32 is plain FP32 (no TF32)

| dtype | time | `‖LLᵀ−A‖/‖A‖` | `‖L−L₆₄‖/‖L₆₄‖` |
|---|---|---|---|
| f32 | 4.46 ms (≈ 5 TFLOP/s) | 1.82e-7 | 1.36e-7 |
| f64 | 70.8 ms (≈ 0.3 TFLOP/s — the GeForce FP64 rate) | 2.4e-16 | — |

A TF32 factorization would show ~1e-3; the default mode does **not**
apply TF32 to f32 `potrf` on 13.2. There is no knob to turn it on.

### cuSOLVER f64 emulation modes through the legacy `cusolverDnDpotrf` entry — no effect

Set through `libcusolver.so` by ctypes on CuPy's handle (3 reps, best;
results compared bit-for-bit with the default-mode run):

| mode | f64 `potrf` | `‖L−L₆₄‖/‖L₆₄‖` | same result as default |
|---|---|---|---|
| `CUSOLVER_DEFAULT_MATH` (1) | 88.5 ms | 2.55e-16 | — |
| `FP64_EMULATED_FIXEDPOINT_MATH` (4) | 83.0 ms | 2.55e-16 | **yes (bit-identical)** |
| `FP32_EMULATED_BF16X9_MATH` (2) | 88.4 ms | 2.55e-16 | **yes (bit-identical)** |

The legacy `cusolverDn<t>potrf` entry did not engage emulation on this
toolkit; the documentation's examples exercise the emulated modes through
the `X` API (`cusolverDnXgetrf`, …) and `cusolverDnSetEmulationStrategy`.
Whether the `Xpotrf` entry engages on sm_120, and at what accuracy, is
**unmeasured** → probe P8 (Rust, cudarc binds `cusolverDnXpotrf`,
`cusolverDnSetMathMode`). The stake: f64 `potrf` runs at the GeForce FP64
rate (0.3 TFLOP/s) while the matmul tier already offers
`ComputeType64F::EmulatedFixedPoint`; a working emulated f64 `potrf` could
be several times faster on this class of card.

## What this means for the design

1. **`trsm` must pin its math mode explicitly.** It shares the per-stream
   cuBLAS handle with matmul. `with_math_mode` restores the previous mode
   before releasing the lock, so the steady-state mode is
   `CUBLAS_DEFAULT_MATH` (no TF32) — but a *user* who asks for TF32 on
   matmul and expects it everywhere, or a future change to the restore
   logic, must not silently change `solve_triangular`'s precision. The
   driver sets `CUBLAS_PEDANTIC_MATH` inside the handle lock for every
   launch (default), and a per-call opt-in (`ComputeType32F::FastTF32`,
   the matmul vocabulary) is a later, explicit extension.
2. **cuSOLVER needs no TF32 integration** (none exists in 13.x; the
   default is plain FP32 for f32). The handle is created under
   `CUSOLVER_DEFAULT_MATH` and left there.
3. **The f64 emulation modes are the one compute mode worth integrating
   into cuSOLVER** — as an *opt-in* mirroring matmul's
   `ComputeType64F::EmulatedFixedPoint`, after P8 shows the `X` entry
   engages and its accuracy is acceptable. Since `*_bufferSize` depends on
   the math mode, the workspace-size cache is keyed by mode from day one.
4. Defaults stay "same numbers as the CPU devices, within dtype": f32
   pedantic, f64 native. TF32/emulation are speed modes a user chooses.

Decision status: see `GRILL-R2-QUESTIONS.md` Q6.

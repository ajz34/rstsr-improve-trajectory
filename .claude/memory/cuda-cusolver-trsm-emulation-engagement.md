---
name: cuda-cusolver-trsm-emulation-engagement
description: Measured 2026-12-14 (RTX 5070 Laptop sm_120, CUDA 13.4 / cuBLAS 13.8 / cuSOLVER 12.3.4, cross-checked on 13.5) — which trsm/syrk/cuSOLVER/cuTENSOR calls actually change arithmetic under the emulation/TF32 math modes, that cuSOLVER *_bufferSize is the LAPACK work buffer, and the silent-fallback traps; consumer-card numbers, engagement facts are per-toolkit
metadata:
  type: reference
---

Full tables and raw logs: `2026-12-14-cuda-linalg-compute-policy/probe/RESULTS.md`.
Engagement is a **vendor decision per routine and per toolkit**; these are
facts about CUDA 13.4 only, to be re-probed — never shipped as an allowlist
(see `cuda-compute-policy-rule-based`).

- **cuBLAS `trsm`**: `Dtrsm`/`Ztrsm` honor
  `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH` at **every** probed size
  (N = 256..4096), with a working `MantissaBitCountPointer` readback
  (dynamic `bits = 61..68`, fixed = the requested count) and with either the
  library pool or a 512 MiB user workspace. `Strsm`/`Ctrsm` ignore
  `TF32_TENSOR_OP_MATH` at N = 256 and honor it from N = 1024 up (residual
  `~3e-6`…`5e-6`). `CUBLAS_PEDANTIC_MATH` leaves `Strsm`/`Dtrsm`
  **bit-identical to default** (so P15's inert-pin finding is right in
  effect, wrong as "trsm ignores math mode") and made `Ctrsm` slower.
  `FP64 + PERFORMANT` avoided the small-shape `EAGER` slowdowns on this card.
- **Typed cuBLAS entries = one control surface (handle math mode); engagement
  is per routine × toolkit** (`probe/results_blas3_family.txt`, cuBLAS 13.8,
  N=2048): under FP64 fixed-point `EAGER` only `?gemm`, `?trsm` and (BLAS-2)
  `Dgemv`/`Dgemv^T`/`Zgemv` write the readback (`bits 58..73`); `trmm`,
  `symm`, `hemm`, `syrk`, `herk`, `syr2k`, `her2k`, `syrkx`, `trsv`, and all
  `f32`/`c32` entries stay bit-identical to native; TF32 reaches only `Sgemm`,
  `Strsm`, `Cgemm` (and `Ctrsm` in time only). `Dgemv` emulates to a large
  LOSS (0.13 → 2.2 ms). The vendor extends the list per minor release
  (13.2: `syrk`/`syr2k`/`herk`/`her2k`, CC 10.0 only; 13.5u1: `trmm`,
  Ozaki-II rank-k; 13.4u1: `Zgemv` emulation fix) → never encode a routine
  table; compute families are keyed by control surface: `Gemm`, `Blas3`,
  `Cusolver`, `Cutensor` (R2-Q7).
- **Probe-fixture pitfall**: an in-place `gemv` (`x == y`) and an oversized
  H2D restore produced garbage/illegal-access that looked like library
  findings; always give a BLAS-2 vector its own input and output buffers and
  size the restore to the destination.
- **`?syrk`**: classic `Ssyrk`/`Dsyrk`/`Zsyrk` are bit-identical under every
  mode up to N = 4096 (readback sentinel untouched), and cuBLASLt with
  `CUBLASLT_MATMUL_DESC_FILL_MODE` returns `NOT_SUPPORTED` from the
  heuristic for f32/f64/c64 — PR #198's `syrk.rs` declinations are correct.
- **cuSOLVER `*_bufferSize` is the mandatory LAPACK work buffer**, not a
  GEMM-style budget: unchanged under emulation on `Xpotrf`/`Xsyevd`/`Xsygvd`/
  `Xgesvd`/`Xsytrf`/`Xhetrf` (Xpotrf 4096: 0.06 MiB; Xsyevd 2048: 96 MiB),
  +0.02 MiB on `Xgetrf` 512, 16 → 32 MiB on `Xgeqrf` 4096. cuSOLVER manages
  its internal cuBLAS emulation workspace itself → keep `XWorkspace`
  independent of `workspace_policy`.
- **cuSOLVER engagement on CUDA 13.4 (f64/c64, `FP64_EMULATED_FIXEDPOINT`)**:
  engages: `Xgetrf` (2.2–2.6×), `Xgetrs` (3.2–4.9×), `Xgeqrf` (2.1–2.6×),
  legacy `Dorgqr` (1.3–3.8×), `Xsyevd` (1.2–1.7×), `Xsygvd` and legacy
  `Dsygvd` (identical results, 1.1–1.6×); stays bit-identical to native:
  `Xsytrf`, `Xhetrf`, `Xhetrs`, **`Xpotrf(LOWER)`** — while
  `Xpotrf(UPPER)` engages (`88 → 78 ms`); engages but **slower** under
  `EAGER`: `Xsytrs` (118 → 2810 ms, 24×), `Xgesvd` 1024 (2.4×), both avoided
  by `PERFORMANT` (which then stays native). `Xsyevd FIX40` gave
  `diffV = 1.8` (eigenvector sign/order flip at low mantissa; eigenvalues
  fine).
- **Status is not proof**: `cusolverDnSetMathMode(CUSOLVER_FP32_EMULATED_BF16X9_MATH)`
  + `SetEmulationStrategy(EAGER)` both return SUCCESS on sm_120 and
  `Xpotrf_f32` runs bit-identical native FP32.
- **cuTENSOR 2.8.1**: `8XINT8` needs a big plan workspace (`f64 2048²`:
  308 MiB → 8.1×; `c64 2048²`: 600 MiB → 9.5×; 4-D 32⁴: 115 MiB → 4.8×) and
  **silently runs native `64F` (`ws_act = 0`, `diff = 0`) when the budget is
  smaller**, while `cutensorEstimateWorkspaceSize` keeps reporting 32 MiB —
  only `CUTENSOR_PLAN_REQUIRED_WORKSPACE` after `cutensorCreatePlan` reveals
  the need. On sm_120 `9X16BF` and `4X16F` return SUCCESS and execute
  **bit-identical 10-bit TF32** (`2.4e-4` vs FP32); `3XTF32` ≡ `32F`;
  `f64 + 32F` ≡ `64F` (slower).
- **Special values**: emulated f64 GEMM preserves IEEE NaN/Inf by internal
  native fallback and writes **`bits = -1`** to the readback pointer (fails
  `verify_compute`); subnormal / near-overflow / `1e12` cancellation emulate
  (`bits = 54`, rel ≤ 7.8e-16). `c64` + `FIXED` mantissa (40..61 bits) was
  accurate on cuBLAS 13.8 and 13.10 (upstream advisory about ≤ 13.10 not
  reproduced on these cases).
- **Installed toolkits** (also in the workspace `AGENTS.local.md`): CUDA
  12.8.2 (`/usr/local/cuda-12.8`, cuBLAS 120805, cuSOLVER 11703, no
  emulation APIs), 13.1 (cuSOLVER 12007: BF16x9 only), 13.2 (12200: FP64
  fixed-point + `Xsygvd`), 13.4 = `/usr/local/cuda` (12304: `Xsytrf`/
  `Xhetrf`/`Xhetrs`), 13.5 (12401); cuTENSOR 2.8.1 at
  `/home/a/Software/libcutensor-2.8.1-cuda13` (`-Xlinker -rpath,` for nvcc,
  `-Wl,` is rejected).

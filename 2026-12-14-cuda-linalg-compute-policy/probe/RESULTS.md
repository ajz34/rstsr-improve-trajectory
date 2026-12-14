# Step 1 Hardware Probe Results — Linalg & cuTENSOR Compute Policies

Date: 2026-12-14. Agent-authored measurements.

Environment:
- GPU: NVIDIA GeForce RTX 5070 Laptop GPU (Blackwell, compute capability `12.0`).
- Primary libraries: CUDA 13.4 (`/usr/local/cuda-13.4`), `cuBLAS 130800`, `cuBLASLt 130800`, `cuSOLVER 12304`, `cuTENSOR 20800` (`/home/a/Software/libcutensor-2.8.1-cuda13`).
- Cross-checked: CUDA 13.5 (`cuBLAS 131000`, `cuSOLVER 12401`), CUDA 12.8.2 (`cuBLAS 120805`, `cuSOLVER 11703`, no emulation APIs).
- Timings are single-shot `cudaEvent` measurements after one warmup call (with fresh H2D input re-upload for every in-place cuSOLVER/TRSM call).

Raw logs: [`results_trsm_syrk.txt`](results_trsm_syrk.txt), [`results_cusolver.txt`](results_cusolver.txt),
[`results_erratum_13_4.txt`](results_erratum_13_4.txt), [`results_erratum_13_5.txt`](results_erratum_13_5.txt),
[`results_cutensor.txt`](results_cutensor.txt), [`results_followup.txt`](results_followup.txt),
[`results_blas3_family.txt`](results_blas3_family.txt).

> **How to read this file.** The card is a consumer GPU. Timings here are illustrations; they are
> **not** the source of any rule. Every design rule uses only the findings marked *(rule)*, which
> hold by API contract (the vendor's headers and release notes) or by the existence of a control.
> Which routine engages emulation is a per-routine, per-toolkit vendor decision and is **never**
> encoded in rstsr as a table (see `GRILL-R2-QUESTIONS.md`, rules R-a to R-e).

---

## 1. cuBLAS `trsm` — Resolves the `COMPUTE-MODES.md` (4096) vs P15 (256) Contradiction

`Strsm`/`Ctrsm` ignore `TF32` at `N = 256` (explaining P15), and **honor `TF32` from `N = 1024` upward**.
`Dtrsm`/`Ztrsm` **honor `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH` across all tested sizes (`N = 256..4096`)**, including `MantissaBitCountPointer` readback (`bits = 61..68` dynamic, `bits = 40` fixed) and working emulation on both the default library workspace (`ws0`) and an explicit 512 MiB workspace (`ws512`).

| Routine | Shape (`N × RHS`) | `DEFAULT` | `PEDANTIC` | `TF32` / `FP64_PERF` | `FP64_EAGER` (ws512) | `FP64_FIX40` (ws512) | Readback (`EAGER`/`FIX40`) |
|---|---|---|---|---|---|---|---|
| `Strsm` | `256 × 32` | 0.027 ms | 0.025 ms (`0`) | 0.025 ms (`0`) | — | — | — |
| `Strsm` | `1024 × 1024` | 0.353 ms | 0.354 ms (`0`) | 0.325 ms (`5.4e-6`) | — | — | — |
| `Strsm` | `4096 × 4096` | 8.900 ms | 9.108 ms (`0`) | 7.203 ms (`3.4e-6`, **1.24×**) | — | — | — |
| `Ctrsm` | `256 × 256` | 0.042 ms | 0.041 ms (`0`) | 0.041 ms (`0`) | — | — | — |
| `Ctrsm` | `2048 × 2048` | 4.721 ms | 5.570 ms (`0`) | 2.218 ms (`3.5e-6`, **2.13×**) | — | — | — |
| `Dtrsm` | `256 × 32` | 0.110 ms | 0.109 ms (`0`) | 0.109 ms (`0`, native) | 0.488 ms (`2.2e-16`) | 0.181 ms (`2.9e-14`) | `66` / `40` |
| `Dtrsm` | `1024 × 1024` | 3.572 ms | 3.574 ms (`0`) | 3.571 ms (`0`, native) | 5.004 ms (`2.2e-16`) | 1.855 ms (`2.1e-14`) | `65` / `40` |
| `Dtrsm` | `2048 × 2048` | 27.326 ms | 27.738 ms (`0`) | 12.330 ms (`4.4e-16`, **2.2×**, `bits=61`) | 10.545 ms (`4.4e-16`, **2.6×**) | 7.337 ms (`1.6e-14`, **3.7×**) | `62` / `40` |
| `Dtrsm` | `4096 × 32` | 3.340 ms | 3.341 ms (`0`) | 3.340 ms (`0`, native) | 7.079 ms (`6.6e-16`) | 3.536 ms (`9.8e-15`) | `61` / `40` |
| `Dtrsm` | `4096 × 4096` | 209.470 ms | 208.720 ms (`0`) | 56.354 ms (`2.2e-16`, **3.7×**, `bits=61`) | 49.131 ms (`2.2e-16`, **4.3×**) | 31.693 ms (`1.2e-14`, **6.6×**) | `63` / `40` |
| `Ztrsm` | `256 × 256` | 0.400 ms | — | — | 1.380 ms (`1.6e-16`) | 0.592 ms (`3.1e-14`) | `67` / `40` |
| `Ztrsm` | `2048 × 2048` | 114.520 ms | — | — | 78.953 ms (`1.7e-16`, **1.45×**) | 34.288 ms (`1.4e-14`, **3.3×**) | `68` / `40` |

Notes:
- `Strsm` with `BF16X9_EAGER` on CC 12.0 ran bit-identical to `DEFAULT` (`diff = 0`).
- `Dtrsm` with `ws0` (no user workspace attached, library default pool) vs `ws512`: both emulated (`49.16 vs 49.13 ms` under `EAGER`; `62.46 vs 56.35 ms` under `PERF` at `4096 × 4096`).
- `PERFORMANT` avoided all small-shape / small-RHS slowdowns (`256×32`, `1024×1024`, `4096×32`) and kicked in automatically on `2048×2048` and `4096×4096`.

---

## 2. cuBLAS `?syrk` (Classic & cuBLASLt `FILL_MODE`)

- **Classic `Ssyrk`, `Dsyrk`, `Zsyrk` at `N = 512, 2048, 4096`**: **0% engagement across every mode** (`TF32`, `FP64_PERF`, `FP64_EAGER`, `FP64_FIX40`, with 0 MiB or 512 MiB workspace). Every result was bit-identical to `DEFAULT` (`diff = 0.000e+00`, sentinel untouched `-12345`; `Dsyrk 4096` = 210 ms, `Zsyrk 4096` = 845 ms).
- **cuBLASLt `CUBLASLT_MATMUL_DESC_FILL_MODE` (`N = 512, 2048`, `f32`/`f64`/`c64`)**: `cublasLtMatmulDescSetAttribute` returned `0`, but `cublasLtMatmulAlgoGetHeuristic` returned `CUBLAS_STATUS_NOT_SUPPORTED` (`15`, `n = 0`) for every tested case.
- **Conclusion**: PR #198's `syrk.rs` declining `Emulated`, `Performant`, and `Reduced(..)` (falling through to GEMM) is fully validated; no `?syrk` change needed.

---

## 3. cuSOLVER Routine-by-Routine Emulation & `*_bufferSize` Matrix (`cuSOLVER 12304`, CUDA 13.4)

### Key structural finding on `*_bufferSize`

`*_bufferSize` is the **mandatory LAPACK work buffer**, NOT a GEMM-style budget. Across all routines it either does not change at all under emulation or changes modestly (`Xgetrf` 512: `0.01 → 0.03 MiB`; `Xgeqrf` 4096: `16 → 32 MiB`). cuSOLVER manages its internal cuBLAS emulation workspace internally.

### Routine matrix (`f64` and `c64`)

| Routine | Dtype & `N` | `d_ws` (`DEF` → `EMU`) | `DEFAULT` | `FP64_PERF` | `FP64_EAGER` | `FP64_FIX40` | `FP64_FIX55` | Engaged? |
|---|---|---|---|---|---|---|---|---|
| `Xpotrf` (Lower) | `f64`, 4096 | `0.06 → 0.06 MiB` | 71.48 ms | 70.96 ms (`0`) | 70.71 ms (`0`) | 69.80 ms (`0`) | 70.87 ms (`0`) | **No** (Lower stays native) |
| `Xpotrf` (Upper) | `f64`, 4096 | `0.00 → 0.00 MiB` | 88.23 ms | 83.07 ms (`0`) | 91.68 ms (`1.3e-16`) | 77.98 ms (`1.1e-15`) | — | **Yes** (`EAGER`/`FIX40`) |
| `Xpotrf` (Lower) | `c64`, 2048 | `0.02 → 0.02 MiB` | 35.82 ms | 46.13 ms (`0`) | 35.66 ms (`0`) | 35.81 ms (`0`) | 35.72 ms (`0`) | **No** (Lower) |
| `Xgetrf` | `f64`, 4096 | `0.17 → 0.17 MiB` | 168.23 ms | 77.70 ms (`4.0e-15`, **2.2×**) | 86.31 ms (`4.0e-15`, **1.9×**) | 65.11 ms (`7.5e-15`, **2.6×**) | 74.12 ms (`4.0e-15`, **2.3×**) | **Yes (big win)** |
| `Xgetrf` | `c64`, 2048 | `0.27 → 0.27 MiB` | 83.06 ms | 48.66 ms (`3.6e-15`, **1.7×**) | 52.51 ms (`3.6e-15`, **1.6×**) | 39.50 ms (`1.6e-14`, **2.1×**) | 42.04 ms (`3.6e-15`, **2.0×**) | **Yes (big win)** |
| `Xgetrs` (`nrhs=N`) | `f64`, 4096 | n/a | 441.85 ms | 139.85 ms (`2.2e-16`, **3.2×**) | 125.43 ms (`2.2e-16`, **3.5×**) | 90.12 ms (`5.8e-13`, **4.9×**) | 145.26 ms (`2.2e-16`, **3.0×**) | **Yes (big win)** |
| `Xgeqrf` | `f64`, 4096 | `16.0 → 32.0 MiB` | 375.34 ms | 181.43 ms (`3.2e-15`, **2.1×**) | 191.02 ms (`3.2e-15`, **2.0×**) | 142.36 ms (`4.6e-12`, **2.6×**) | 143.49 ms (`3.2e-15`, **2.6×**) | **Yes (big win)** |
| `Dorgqr` (legacy!) | `f64`, 4096 | `12.1 → 12.1 MiB` | 335.04 ms | 340.24 ms (`0`) | 254.45 ms (`3.5e-16`, **1.3×**) | 88.53 ms (`4.4e-12`, **3.8×**) | 100.63 ms (`6.9e-16`, **3.3×**) | **Yes (legacy emulates!)** |
| `Xsyevd` | `f64`, 2048 | `96.15 → 96.15 MiB` | 225.53 ms | 203.11 ms (`diffV 1.0e-14`) | 186.15 ms (`diffV 1.2e-14`, **1.2×**) | 138.14 ms (`diffW 1.3e-14`, **1.6×**) | 135.89 ms (**1.7×**) | **Yes** |
| `Xsygvd` | `f64`, 2048 | `96.15 → 96.15 MiB` | 298.59 ms | 268.18 ms (`1.3e-15`) | 271.36 ms (`8.9e-16`) | 190.60 ms (`8.9e-16`, **1.6×**) | 194.23 ms (`1.3e-15`, **1.5×**) | **Yes** |
| `Dsygvd` (legacy!) | `f64`, 2048 | `96.15 MiB` | — | — | 268.65 ms (`8.9e-16`) | — | — | **Yes (identical to `Xsygvd`)** |
| `Xgesvd` | `f64`, 1024 | `13.51 MiB` (+4 MiB host) | 240.24 ms | 240.34 ms (`0`) | 584.80 ms (`2.0e-14`, **2.4× slower**) | 327.49 ms (`2.1e-12`) | 339.46 ms (`1.9e-14`) | **Yes (`EAGER` slower at 1024)** |
| `Xsytrf` | `f64`, 2048 | `1.01 → 1.01 MiB` | 49.16 ms | 49.46 ms (`0`) | 49.37 ms (`0`) | 49.46 ms (`0`) | 49.18 ms (`0`) | **No** |
| `Xsytrs` (`nrhs=N`) | `f64`, 2048 | `0.00 MiB` (+16 KiB host) | 118.34 ms | 117.49 ms (`0`) | **2809.81 ms** (`1.2e-18`, **24× slower!**) | 1098.37 ms (`1.6e-16`, **9.3× slower**) | 1171.66 ms | **Yes (`EAGER` 24× slower!)** |
| `Xhetrf` / `Xhetrs` | `c64`, 2048 | `2.01 / 0.00 MiB` | 103 / 558 ms | 103 / 560 ms (`0`) | 103 / 557 ms (`0`) | 103 / 556 ms (`0`) | 107 / 557 ms (`0`) | **No** |

- **`f32` `CUSOLVER_FP32_EMULATED_BF16X9_MATH + EAGER` on CC 12.0**: `cusolverDnSetMathMode` and `cusolverDnSetEmulationStrategy` both return `0`, and `Xpotrf_f32` runs bit-identical to `DEFAULT` (`diff = 0`). **An explicit CC gate (`(10, 0) | (10, 3)`) is mandatory** so `Emulated` on `f32`/`c32` cannot silently run native.

---

## 4. `c64` Fixed-Mantissa Erratum & Special-Values Calibration (`cuBLAS 130800` & `131000`)

- **`c64` + `FIXED` mantissa control (`40, 53, 55, 61` bits) across `Zgemm`, `GemmEx`, `cuBLASLt` at `N = 512, 1024`**:
  - Identical, accurate results on both CUDA 13.4 (`cuBLAS 130800`) and CUDA 13.5 (`cuBLAS 131000`): `max_rel_err = 5.75e-16` (`N=512`, 53–55 bits), `4.89e-15` (`N=1024`, 53–61 bits), `7.0e-13` (40 bits), exact readback `40/53/55/61`.
- **Special values (`f64` `GemmEx` `EAGER`, `N = 64`)**:
  - `NaN`, `+Inf`, `Inf * 0`: **IEEE `NaN`/`Inf` counts match native exactly**, and cuBLAS writes **`bits = -1`** into `MantissaBitCountPointer` (internal native fallback for special values — even under `CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_NONE` at `N = 64`). Under `verify_compute = true`, `bits = -1` will fail verification.
  - `Subnormal` (`1e-310`), `NearOverflow` (`1e153 × 1e153 → 6.4e307`), and `Cancel_1e12` (`1e12 - 1e12 + 1.0 → 1.0`): all emulated with `bits = 54` and `max_rel <= 7.8e-16`.

---

## 5. cuTENSOR 2.8.1 (`/home/a/Software/libcutensor-2.8.1-cuda13`, `version = 20800`)

### FP64 / C64 `CUTENSOR_COMPUTE_DESC_8XINT8` — huge speedup, workspace cliff, silent fallback

| Shape & Dtype | Descriptor | Budget | `ws_est` (`min/def/max`) | `ws_act` (plan) | Time | `diff` vs `64F` | Verdict |
|---|---|---|---|---|---|---|---|
| `f64` 2D `2048²` | `64F` | 512 MiB | `32 / 32 / 32 MiB` | `0.0 MiB` | 52.39 ms | `0` | Native |
| `f64` 2D `2048²` | `8XINT8` | 32 MiB | `32 / 32 / 32 MiB` | `0.0 MiB` | 54.82 ms | **`0`** | **Silent native fallback!** |
| `f64` 2D `2048²` | `8XINT8` | 512 MiB | `32 / 32 / 32 MiB` | **`308.0 MiB`** | **6.43 ms (8.1×)** | `3.24e-15` | **Emulated!** |
| `f64` 2D `4096²` | `8XINT8` | 512 MiB | `32 / 32 / 32 MiB` | `0.0 MiB` | 399.85 ms | **`0`** | **Silent native fallback (>512 MiB needed)** |
| `f64` 4D non-GEMM `32⁴` | `64F` | 512 MiB | — | `32.0 MiB` | 6.88 ms | `0` | Native |
| `f64` 4D non-GEMM `32⁴` | `8XINT8` | 512 MiB | — | **`115.0 MiB`** | **1.44 ms (4.8×)** | `1.92e-15` | **Emulated!** |
| `c64` 2D `2048²` | `64F` | 512 MiB | — | `0.0 MiB` | 160.45 ms | `0` | Native |
| `c64` 2D `2048²` | `8XINT8` | 128 MiB | — | `0.0 MiB` | 167.27 ms | **`0`** | **Silent native fallback!** |
| `c64` 2D `2048²` | `8XINT8` | 512 MiB | — | `32.0 MiB` | 203.01 ms | `1.55e-14` | Slow emulated fallback |
| `c64` 2D `2048²` | `8XINT8` | 1024 MiB | — | **`600.0 MiB`** | **16.87 ms (9.5×)** | `1.37e-14` | **Emulated!** |

- `cutensorEstimateWorkspaceSize(MIN/DEF/MAX)` reports `32 MiB` even when `8XINT8` needs `308 MiB` (`f64`) or `600 MiB` (`c64`); only `CUTENSOR_PLAN_REQUIRED_WORKSPACE` *after* planning with a large budget reveals the actual requirement.
- `f64` + `CUTENSOR_COMPUTE_DESC_32F` ran slower (`57.4 ms`, `ws_act = 32 MiB`) and produced bit-identical `64F` (`diff = 0`).

### F32 / C32 descriptors on CC 12.0 — **CRITICAL SILENT TF32 DEGRADATION TRAP**

| Dtype (`2048²`) | `32F` | `TF32` | `3XTF32` | `16F` | `16BF` | `4X16F` | `9X16BF` |
|---|---|---|---|---|---|---|---|
| `f32` time | 1.157 ms | **0.752 ms (1.5×)** | 1.152 ms | 0.746 ms | 0.745 ms | 0.745 ms | 0.750 ms |
| `f32` `diff_32F` / `diff_TF32` | `0` / — | `2.43e-4` / `0` | **`0`** / `2.43e-4` | `2.43e-4` / **`0`** | `2.43e-4` / **`0`** | `2.43e-4` / **`0`** | `2.43e-4` / **`0`** |
| `c32` time | 7.310 ms | **2.897 ms (2.5×)** | 7.327 ms | 3.029 ms | 2.933 ms | 3.143 ms | 2.904 ms |
| `c32` `diff_32F` | `0` | `2.56e-4` | **`0`** | `2.56e-4` | `2.56e-4` | `2.56e-4` | `2.56e-4` |

**Critical finding**: On CC 12.0, cuTENSOR 2.8.1 accepts `9X16BF` and `4X16F` (documented as 23-bit mantissa emulation) with status 0 and **silently executes bit-identical 10-bit `TF32`** (`diff_TF32 = 0.000e+00`, `diff_32F = 2.43e-4`). `Emulated` / `Performant` on `f32`/`c32` **must** gate `9X16BF` to CC `10.0 | 10.3` (or decline off supported CC) so full-precision emulation never silently degrades to 10-bit TF32.

---

## 6. Typed cuBLAS entries by compute family (cuBLAS 13.8, `N = 2048`)

Probe: [`probe_blas3_family.cu`](probe_blas3_family.cu). For every (routine, mode): the call runs
twice on restored inputs, `bits` is the retained-mantissa readback (`-12345` = sentinel untouched,
i.e. the vendor ran native arithmetic), and `diff` is the relative difference against `DEFAULT`.

**Rule facts**

- The handle math modes apply to **every typed entry**; there is no per-routine control surface
  ([`cublasMath_t`](https://docs.nvidia.com/cuda/cublas/index.html.md): "allow accelerating double
  precision routines").
- Support is extended **routine by routine across minor releases** (NVIDIA
  [release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)): 13.2 added
  `cublas[D|Z]syrk`, `[D|Z]syr2k`, `Zherk`, `Zher2k` ("sufficiently large problems", CC 10.0 only);
  13.5 Update 1 added Ozaki-II for `DTRMM` and for `{D,Z}SYR{K,2K,KX}` / `ZHER{K,2K,KX}` on
  Ampere+; 13.4 Update 1 fixed an emulation bug in `cublasZgemv` (`CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH`
  + `EAGER`); 13.5u1 added BF16/FP16 SYRK to cuBLASLt (`FILL_MODE`). A per-routine table in rstsr
  would be stale on the next toolkit.
- cuBLASLt is the only surface with an algorithm capability bit; `syrk` has no FP64 path there.

**Measured engagement on this card / toolkit** (illustrative; `Emulated` = FP64 fixed-point + `EAGER`)

| Routine | `Emulated` | `Performant` | `Reduced(Tf32)` | `Pedantic` |
|---|---|---|---|---|
| `Dgemm`, `Zgemm` | engaged (`bits 59` / `73`), `3.3e-15` / `7.6e-15` | engaged | native | native |
| `Dtrsm` | engaged (`bits 62`), `4.1e-16` | engaged | native | native |
| `Dtrmm`, `Ztrmm` | native | native | native | native |
| `Dsymm`, `Zhemm`, `Dsyr2k`, `Zher2k`, `Dsyrkx` | native | native | native | native |
| `Dsyrk`, `Zsyrk`, `Zherk` | native | native | native | native |
| `Sgemm` | native | native | TF32 (`2.6e-4`) | native |
| `Strsm` | native | native | TF32 (`1.6e-3`) | native |
| `Strmm`, `Ssymm`, `Ssyrk`, `Ssyr2k` | native | native | native | native |
| `Cgemm`, `Csyrk`, `Ctrsm` | native | native | native | native |
| BLAS-2: `Dtrsv` | native | native | native | native |
| BLAS-2: `Dgemv`, `Dgemv^T`, `Zgemv` | **engaged** (`bits 58`), `2.0e-16`…`4.3e-16` | native | native | native |
| BLAS-2: `Sgemv`, `Cgemv` | native | native | native | native |

- `Pedantic` is bit-identical to `DEFAULT` for every typed entry above (including `gemm`).
- BF16x9 `EAGER` on `f32`/`c32` is bit-identical to `DEFAULT` everywhere (no Blackwell here).
- `Pedantic`, `TF32` and BF16x9 leave the readback sentinel untouched, as expected: those modes
  have no fixed-point stage.

**Illustrative timings on this card (not a rule)**: `Dgemv` `0.126 → 2.23 ms`, `Dgemv^T` `0.044 →
2.44 ms`, `Zgemv` `0.20 → 6.58 ms` under `EAGER` (the vendor emulates GEMV when asked eagerly, to a
large loss here); `Dtrsm` `28.4 → 10.9 ms`, `Dgemm` `53.2 → 6.5 ms`, `Zgemm` `203 → 18.7 ms`.

**Consequence for the design**: the compute family is keyed by the **control surface** — `Gemm`
(per-call descriptor / compute type; capability bit), `Blas3` (typed entries under the handle math
mode; `f64`/`c64` readback), `Cusolver`, `Cutensor` — never by routine. `trsm` is the first imported
`Blas3` member; `syrk` stays as PR #198 left it because, inside the matmul chain, a route without a
pre-launch proof yields to one with it.

Fixture notes (so the raw log is not misread): an earlier run of this probe aliased the GEMV
input and output vectors and over-copied the `Ctrsm` right-hand side; both fixtures were repaired
and the whole probe rerun. The committed log is the clean run (exit 0).


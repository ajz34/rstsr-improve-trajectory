---
name: cusolver-probe-results-p0
description: Phase-0 probe results (2026-12-04, RTX 5070 sm_120, CUDA 13.2) — cudarc cusolver bindings verified, poison kernel necessary (exactly-singular potrf leaves a plausible factor with no NaN), f64 emulation engages only via X API + EAGER strategy (~5% on potrf 4096, slower on getrf 1024), plus environment facts (runtime cuSOLVER 12.2 inside toolkit 13.2, dynamic-loading, lwork 48 / X ws 384 B) and the in-place-rep benchmark pitfall
metadata:
  type: reference
---

Full tables and run recipe: `2026-12-03-cuda-linalg/PROBES.md`; probe
sources `2026-12-03-cuda-linalg/probes/` (cudarc-only crate).

- **P1 (link/ABI): all PASS.** `cusolverGetVersion` = 12200 — the cuSOLVER
  *product* version inside CUDA 13.2 (soname stays `libcusolver.so.12`);
  the machine's ldconfig also has a CUDA 13.5 toolkit, so pin or log the
  loaded library in hardware tests (`is_available()` should report it).
  cudarc 0.19.10 build script enables `dynamic-loading` — missing symbols
  fail at *run time*, not link time. `cublasFillMode_t` verified by
  reconstruction: UPPER ⇒ `A = UᵀU`, LOWER ⇒ `A = LLᵀ`.
  `Dpotrf_bufferSize` = 0.016–0.15 µs/call (host-only).
- **P4 (non-PD): the poison kernel stays necessary (R1 resolved).**
  Indefinite input → cuSOLVER itself NaNs the failing pivot; **exactly
  singular input → buffer completely unchanged** (plausible partial
  factor, no NaN) — silent hazard. Untouched triangle always intact.
  Singular `trsm`: status 0, result has Inf — D14 confirmed.
- **P8 (f64 emulation via X API, R2 resolved):** legacy `Dpotrf` ignores
  the math modes (bit-identical); `cusolverDnXpotrf` engages emulation
  **only when math mode AND `SetEmulationStrategy(EAGER)` are both set**
  (mode 4 with the default strategy did nothing on this input). potrf
  N=4096: 96.7 → 91.8 ms (~5 % faster), relative deviation 1.18e-16,
  info 0. getrf 1024: **slower** (5.89 → 7.39 ms). Wave-2 opt-in, low
  priority; if built, expose the strategy and key the workspace cache by
  (routine, dtype, n, math_mode, strategy).
- **Workspace facts (13.2, N=4096):** legacy potrf lwork = **48 f64**
  elements; X API asks 384 B device + 0 B host. Per-call workspace for
  potrf is trivial; D16's cache matters for the general class.
- **Benchmark pitfall:** potrf/getrf work in place — re-running the call
  on its own output factors a non-SPD buffer (info > 0, NaNs). Every
  timed rep must re-upload a fresh input. Applies to any future CUDA
  benchmark harness in rstsr.

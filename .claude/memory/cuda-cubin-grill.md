---
name: cuda-cubin-grill
description: 2026-12-08 CUBIN/NVRTC grill in 2026-12-08-cuda-cubin/: R1 answered; R2 open (alpha sequencing, env name, invalid env, unsafe module, concurrency, scope).
metadata:
  type: project
---

CUBIN alongside NVRTC in `rstsr-cuda` (issue #189: NVRTC 12.6/12.8 PTX
8.5/8.7 rejected by driver 550.163.01, max PTX 8.4). Record:
`2026-12-08-cuda-cubin/`; CuPy's CUBIN-by-default/PTX-opt-in is the reference.
R1 (2026-12-08) settled: CUBIN target default; one `RSTSR_CUDA_ARCH` selector
(`auto|cubin|ptx|sm_XY|compute_XY`); env-only first-kernel read; local NVRTC
CUBIN helper, no cudarc upstream; `FORMAT_VERSION` bump + NVRTC version in the
key; `auto` caps to NVRTC max and falls back to PTX with a warning; explicit
`cubin` fails if untargetable; docs + canonical ADR; no CuPy PCH/nvcc surface.
Owner's alpha note: `rstsr-cuda` unreleased/alpha, large behavior changes
accepted (see [[rstsr-cuda-alpha-policy]]). R2 open: alpha-direct rollout vs
staging, env name, invalid-env policy, unsafe module boundary, duplicate cold
compiles, "local only" scope, close. No code edited; another session owns the
implementation.

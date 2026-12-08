---
name: cuda-cubin-grill
description: 2026-12-08 CUBIN/NVRTC grill CLOSED (D1-D10): CUBIN native default, one RSTSR_CUDA_ARCH selector, local NVRTC CUBIN helper, NVRTC-versioned cache, alpha-direct rollout, docs = ADR.
metadata:
  type: project
---

CUBIN alongside NVRTC in `rstsr-cuda` (issue #189: NVRTC 12.6/12.8 PTX
8.5/8.7 rejected by driver 550.163.01, max PTX 8.4). Record:
`2026-12-08-cuda-cubin/` (`README`, `GRILL-INIT-PROMPT`,
`GRILL-R1-QUESTIONS`, `GRILL-R2-QUESTIONS` with R1 answers transcribed,
`DECISIONS.md` D1–D10, `PLAN.md` B0–B6). CuPy's CUBIN-by-default/PTX-opt-in
is the reference.

Settled: CUBIN default for native `sm_`; one `RSTSR_CUDA_ARCH`
(`auto|cubin|ptx|sm_XY|compute_XY`), name kept; env-only read at first
kernel; local NVRTC CUBIN helper (`result` + `sys`), no cudarc upstream;
`FORMAT_VERSION` 4→5 + NVRTC version in the key; `auto` caps to
`nvrtcGetSupportedArchs` max and falls back to PTX with a warning; explicit
`cubin` fails if untargetable; explicit targets may cross-compile with a
warning; alpha-direct rollout (CUBIN default from the first commit, two
commits, local full suite mandatory, reporter V100 preferred not a hard gate);
invalid env warns once and falls back to `auto`; no per-key/cross-process
lock; docs = canonical ADR `adr-0015-cuda-nvrtc-cubin.md`, `book/` untouched;
no CuPy PCH/nvcc/extra-cache surface; no cudarc change. Owner's alpha policy
in [[rstsr-cuda-alpha-policy]]. Implemented on `261208/cuda-cubin`
(`163e5f1a`, `6b45d72b`, review fixes `166b04d2`, `eac48a30`); evidence in
`2026-12-08-cuda-cubin/IMPLEMENTATION.md`.

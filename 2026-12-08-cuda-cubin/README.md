# 2026-12-08 — CUBIN alongside NVRTC in `rstsr-cuda`

Status: **grill open** — round 1 answered on screen 2026-12-08; round 2
questions open. No code in `rstsr` or cudarc was edited by this session;
another session owns the #189 implementation. This directory is the decision
record only.

## Subject

[Issue #189](https://github.com/RESTGroup/rstsr/issues/189): `rstsr-cuda`
generated kernels fail on CUDA 12.6.3 / 12.8.1 with driver 550.163.01
(`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`), because NVRTC 12.6/12.8 emits PTX
8.5/8.7 while the r550 driver supports at most PTX 8.4. Compiling NVRTC to
CUBIN (`-arch=sm_*`, `nvrtcGetCUBIN`) removes the driver-JIT gate. CuPy's
NVRTC backend already defaults to CUBIN and exposes PTX through
`CUPY_COMPILE_WITH_PTX`; that is the reference policy for this grill.

## Repository state at the start of the grill

- `rstsr` `main` @ `0d460d3a` (clean, checked 2026-12-08 Asia/Shanghai);
  the issue was originally reported against `9be5c755` on another branch.
- Reference checkouts: `~/Git-Others/cudarc` (cudarc source) and
  `~/Git-Others/cupy` (CuPy source).
- No code edited, no tests run, no builds. Decisions only.

## Files

| File | Contents |
|---|---|
| [`GRILL-INIT-PROMPT.md`](GRILL-INIT-PROMPT.md) | the owner's initiating prompt, verbatim, plus the context carried in |
| [`GRILL-R1-QUESTIONS.md`](GRILL-R1-QUESTIONS.md) | round 1: default policy, selector, timing, ownership, cache, arch, evidence, scope |
| [`GRILL-R2-QUESTIONS.md`](GRILL-R2-QUESTIONS.md) | round 2: R1 answers transcribed from screen; alpha/sequencing, naming, invalid env, unsafe boundary, concurrency, scope, close |

There is deliberately no `GRILL-R1-ANSWERS.md`: the R1 answers arrived on
screen, and answers files are user-owned. They are transcribed, clearly
marked as agent-authored, in `GRILL-R2-QUESTIONS.md`.

## Round 1 outcome (summary; details in R2)

- Adopt CUBIN as the target default, PTX as the explicit opt-in
  (`auto | cubin | ptx | sm_XY | compute_XY` in one `RSTSR_CUDA_ARCH`).
- Read once per process at first kernel; env-only; no programmatic setter.
- Implement locally in `rstsr-cuda`, not through an upstream cudarc PR.
- Cache: bump `FORMAT_VERSION`, add the NVRTC version to the key, no
  auto-delete of old artifacts.
- Arch: `auto` caps to NVRTC's supported arch and falls back to PTX with a
  warning; explicit `cubin` fails when NVRTC cannot target; explicit
  `sm_`/`compute_` may be cross-compile targets with a warning.
- Docs + canonical ADR in `rstsr-agents`; no CuPy PCH/nvcc surface.

The owner's alpha note (rstsr-cuda is unreleased and will stay alpha for some
time; large behavior changes are accepted) reopens only the rollout
sequencing, the env name, and the scope edges in round 2 — not the decision to
adopt CUBIN.

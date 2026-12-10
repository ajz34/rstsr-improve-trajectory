# 2026-12-08 — CUBIN alongside NVRTC in `rstsr-cuda`

Status: **implemented 2026-12-08** — R1 and R2 answered; decisions in
[`DECISIONS.md`](DECISIONS.md), handoff in [`PLAN.md`](PLAN.md), and the
implementation/review evidence in [`IMPLEMENTATION.md`](IMPLEMENTATION.md).
The feature landed on `rstsr` branch `261208/cuda-cubin` (`163e5f1a`,
`6b45d72b`, review fixes `166b04d2`); this directory keeps the decision and
evidence record.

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
| [`DECISIONS.md`](DECISIONS.md) | closed decisions D1–D10, including the R2 answers and the alpha-direct rollout |
| [`PLAN.md`](PLAN.md) | implementation handoff B0–B6, acceptance criteria, risks |
| [`IMPLEMENTATION.md`](IMPLEMENTATION.md) | implementation commits, review outcome, test evidence, cold/warm numbers |

There is deliberately no `GRILL-R1-ANSWERS.md`: the R1 answers arrived on
screen, and answers files are user-owned. They are transcribed, clearly
marked as agent-authored, in `GRILL-R2-QUESTIONS.md`.

## Final outcome (R1 + R2)

- Adopt CUBIN as the native-arch default, PTX as the explicit opt-in
  (`auto | cubin | ptx | sm_XY | compute_XY` in one `RSTSR_CUDA_ARCH`).
- Read once per process at first kernel; env-only; no programmatic setter.
- Implement locally in `rstsr-cuda`, not through an upstream cudarc PR.
- Cache: bump `FORMAT_VERSION`, add the NVRTC version to the key, no
  auto-delete of old artifacts.
- Arch: `auto` caps to NVRTC's supported arch and falls back to PTX with a
  warning; explicit `cubin` fails when NVRTC cannot target; explicit
  `sm_`/`compute_` may be cross-compile targets with a warning.
- Alpha-direct rollout: CUBIN default is the PR's final state (no
  opt-in-only release); capability and default flip are two commits, the
  first may keep PTX as the default for review. Local full suite mandatory;
  reporter V100 preferred but not a hard gate.
- Documentation is the canonical ADR (`adr-0015` proposed); the stale
  `book/` is not updated and no separate readme guide is added.
- Keep `RSTSR_CUDA_ARCH` as the name; invalid values warn once and fall back
  to `auto`; no per-key/cross-process lock.
- No CuPy PCH/nvcc/extra-cache surface; no cudarc change.

# Grilling: CUBIN alongside NVRTC in `rstsr-cuda`

Initiating prompt from the owner, 2026-12-08 (verbatim, screen message):

> /grill-me Okay. With your discussion above, you are going to grill me on
> decision on introducing CUBIN along with NVRTC. Take cupy's way as
> reference.

## Context carried in from the same session, before the grill

The earlier discussion was inspection only; no code was edited and no build
or test was run. The facts it established:

- **The failure is a PTX-version gate, not an NVRTC failure.** On CUDA
  12.6.3/12.8.1 with driver 550.163.01, NVRTC emits PTX 8.5/8.7; the r550
  driver accepts at most PTX 8.4, so `cuModuleLoadData` fails with
  `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`. `RSTSR_CUDA_ARCH=compute_70` does not
  help: the PTX ISA version is fixed by the NVRTC build, not by `-arch`.
- **CUBIN bypasses the gate.** NVRTC can compile `sm_XX` and return CUBIN via
  `nvrtcGetCUBIN`/`nvrtcGetCUBINSize`; the module is then loaded directly
  (cudarc `Ptx::from_binary` / `PtxKind::Binary` → `cuModuleLoadData`). The
  reporter verified both the failing kernels on that path.
- **CUBIN is arch-locked.** A cubin for `X.y` runs on `X.z` with `z >= y`
  within the same major; it does not cross majors. PTX remains the
  forward-compatible artifact, but it is the one the old driver rejects.
- **CuPy's reference policy.** Its NVRTC backend defaults to CUBIN
  (`-arch=sm_*`), with `CUPY_COMPILE_WITH_PTX=1` opting into PTX; the flag is
  read at import. Its arch is auto-detected, capped to the NVRTC maximum, and
  falls back to PTX when the device is newer. Its cache key includes the
  NVRTC version.
- **rstsr's current state.** `RSTSR_CUDA_ARCH` is a runtime knob read once at
  first kernel, accepts only `compute_<digits>`, and currently selects PTX
  only; the disk cache stores `k_*.ptx` and its key does not include the
  NVRTC version. The load side is shared by every generated kernel.

## Constraints and scope of this grill

- The owner's earlier instruction stands: this session inspects and decides;
  another session is working on the issue. No code edits, builds, or tests.
- The owner has stated that `rstsr-cuda` is unreleased and will stay alpha
  for some time, so large behavior changes are acceptable. That note applies
  to the whole grill.
- "Local only" in the owner's R1 answer means no upstream cudarc follow-up;
  it does not decide whether the canonical ADR in `rstsr-agents` is in scope
  (round 2 asks).
- The record lives in this directory; the answers are user-owned files. R1
  was answered on screen and is transcribed in `GRILL-R2-QUESTIONS.md`.

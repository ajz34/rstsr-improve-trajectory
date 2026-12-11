---
name: amd-gpu-rocsm-host-facts
description: This machine has a usable AMD GPU (RX 9070, gfx1201) with ROCm 7.17 in /opt/rocm — HIP programs can be run, not just compiled; needs LD_LIBRARY_PATH=/opt/rocm/lib
metadata:
  type: reference
---

Measured 2026-12-11 (subagent probes + the `hip-import-smoke` run in
`rstsr-improve-trajectory/2026-12-11-hiprc-import-as-cuda/proto/smoke/`):

- `/dev/kfd` is group `render` rw; `rocm-smi` works; device `AMD Radeon RX 9070`,
  gfx `gfx1201`, compute capability reported as (12, 0).
- `/opt/rocm` = ROCm 7.17.0 (HIP runtime 7.17.26434; `libhiprtc.so.7`,
  `hiprtcVersion` → 9.0). Build against it: `LD_LIBRARY_PATH=/opt/rocm/lib` at
  run time; hiprc's dynamic loading needs no link flags.
- hipRTC returns ELF code objects for `gfx90a`/`gfx942`/`gfx1201` (no PTX JIT);
  option `--gpu-architecture=gfx…`, `-I` not `--include-path=`.
- No nvcc on PATH; CUDA 13 headers for reference live under
  `~/miniconda3/envs/torch/lib/python3.13/site-packages/nvidia/cu13/include/`.
- Builds: `/tmp` has a user quota (`TMPDIR=$HOME/.cache/tmp-cargo`); share
  `CARGO_TARGET_DIR` with the main checkouts (`/home/a/rstsr_pack/hiprc/target`,
  `/home/a/rstsr_pack/rstsr/target`) because hiprc's is ~50 GB; a `cargo check`
  of `rstsr-cuda` takes a few minutes there.

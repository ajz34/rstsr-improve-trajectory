---
name: hip-device-pre-grilling-results
description: 2026-12-13 spike — cudarc→hiprc swap runs the whole core conformance on the RX 9070 (249/249); rstsr-hip symlinks 99% of rstsr-cuda; the residual failures are hipTensor-no-RDNA4, RDNA4 matmul modes, Hermitian-sytrf gap, rocSOLVER c64 n=1024 quirks
metadata:
  type: project
---

Record: `rstsr-improve-trajectory/2026-12-13-hip-device-pre-grilling/`
(committed `a3800adb`; both patches apply on rstsr `03c3af30`).

- **Task 1** (cudarc → hiprc 0.2.0 `import_as_cuda` inside rstsr-cuda):
  mechanical swap = 1 dep edit + one sed over 64 files + `pub use … as cudarc`;
  **14 first-pass errors**; green after **15 real rstsr files** (+554/−958
  total, biggest: kernel.rs gfx/hipRTC reshaping, xgesvd legacy-`?gesvd`
  port, build.rs HIP cfg map). **hiprc needed zero edits.** GPU results:
  entry_row_cuda **249/249**, tests_issues 1/1, entry_develop 207/58,
  entry_linalg_cuda 190/16; all 74 failures attributed (see README).
- **Task 2** (rstsr-hip beside rstsr-cuda): 315 files / 64,916 lines (99.0%)
  shared by symlink; seams = per-module `#[cfg(feature="hip")] use
  hiprc::import_as_cuda as cudarc;` (60 sites) + ~16 files of small cfg
  switches (kernel.rs the largest at 33); 9 dedicated files / 635 lines.
  rstsr-hip GPU: 249/0 + 190/16 + 1/1 — identical to Task 1; rstsr-cuda
  still 0-error/0-warning with original cudarc (pin `cuda-12060`; the
  default `cuda-version-from-build-system` panics without nvcc — machine
  fact). Downstream both-devices probe, `cargo package` symlink
  dereference, include_str! through dir symlinks: all verified.
- Machine facts: HIP `__shfl_*_sync` needs a 64-bit mask on RDNA4
  (kernels carry the `RSTSR_WARP_MASK` splice); hipTensor ships no gfx1201
  kernels (RDNA3 max) → einsum/tensordot dead on this GPU; hipBLASLt does
  ship gfx1201 but refuses TF32/complex compute types; `hipblasSetMathMode`
  exists; hipSOLVER exports Xgetrf/Xgetrs/Xpotrf/Xsyevd/Xgeqrf/Xsytrs but
  NOT Xgesvd/Xsytrf/Xhetrf/Xgetri/Xsygvd/Xorgqr; rocm-smi here shows BOTH
  GPUs as RX 9070 (device 0 = RX 9070, no iGPU visible — older notes said
  device 0 was the iGPU).
- Open design questions for the HIP grilling are listed in the task README
  (public naming DeviceHip vs CUDA-spelled internals, feature axis,
  entry_develop sharing depth, einsum on RDNA4, c64 quirk handling).

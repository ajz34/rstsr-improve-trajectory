---
name: rstsr-device-support-doc-model
description: RSTSR device docs need device type/value distinction, exact device names, route/verification/conditions axes, and aliases resolved; API policy applies only to rstsr-core and generated linalg functions currently lack docstrings
metadata:
  type: reference
---

- Device family is editorial (CPU/GPU etc.); device type is a concrete Rust
  type (`DeviceFaer`, `DeviceOpenBLAS`, `DeviceCuda`, ...). A device value is
  carried by the tensor and its runtime state participates in `same_device`
  (CPU: threads/order; CUDA: ordinal, flags-as-stored, order, not stream).
- `DeviceCpu` and `DeviceBLAS` are feature-dependent aliases, not concrete
  device types. `DeviceCudaPinned` is a host-memory transfer endpoint with no
  operation traits, so compute operations are not applicable rather than not
  implemented.
- Support is not one boolean: separate implementation/callability, route
  (specialized/generic/fallback chain/composed/emulated), verification
  (runtime-CI, recorded manual run, host-only, compile-only, not verified),
  requirements, and lifecycle. Define "official support" separately if the
  word is used.
- The local `api-doc-conventions` policy covers `rstsr-core` only; generated
  `rt::linalg` functions in `rstsr-linalg-traits` have no doc comments. A
  static trait inventory of 38 linalg APIs gave CPU serial 0, Faer 18, CPU
  BLAS 38, CUDA 23 — a seed, not a support proof.
- CUDA's CI compiles the hardware suite but has no GPU runner; CPU
  Faer/OpenBLAS linalg runs on tier-1 CI. Do not call compile-only evidence
  "verified".

---
name: rust-name-compat-module-rules
description: Rust rules (verified by compiling) for a module that aliases one crate's API names onto another — enum variants, associated consts, inherent impls, include! limits
metadata:
  type: reference
---

Verified 2026-11/12 while building the hiprc `import_as_cuda` prototype
(`rstsr-improve-trajectory/2026-12-11-hiprc-import-as-cuda/`):

- Enum **variants cannot be renamed** by `use`; restore `Enum::CU_X` paths with
  associated constants (`impl E { pub const CU_X: Self = Self::HIP_X; }`); they
  also work as `match` constant patterns.
- Associated constants **cannot be `use`-imported** (E0432): module-level
  constants of the emulated crate need real `pub const` items in addition.
- Associated constants belong to the **type, crate-wide**: one `impl` block per
  defining enum, shared by every module that re-declares the enum, and no
  collision with constants the defining crate already has (bindgen emits such
  blocks for duplicate-discriminant C enum aliases, e.g. `ncclChar`/`ncclDouble`
  on hiprc's `ncclDataType_t`).
- **Inherent methods** can be added only in the defining crate, only under names
  the type lacks; a same-named inherent method shadows a trait method (used to
  give hiprc status enums cudarc's `.result()`).
- `include!`d files may not contain inner doc comments or inner attributes.
- Same-named enum constants with different numeric values alias type-safely;
  hard-coded integers do not (hipBLAS `HIPBLAS_OP_N = 111` vs `CUBLAS_OP_N = 0`).
- A crate-root `use some_crate::module as cudarc;` does **not** reach
  submodules (E0433, even in expression paths; imports are module-scoped).
  A cfg-gated `use hiprc::import_as_cuda as cudarc;` declared in each
  module that imports `cudarc::…` keeps every existing `use cudarc::…`
  line working unchanged.
- A cargo `[patch.crates-io]` pointing a crate name at a shim that re-exports
  another crate works for measuring "what if the API were identical" without
  touching the consumer.

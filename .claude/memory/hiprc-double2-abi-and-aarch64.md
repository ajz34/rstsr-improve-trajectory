---
name: hiprc-double2-abi-and-aarch64
description: hiprc's double2(__m128d) mis-passes by value on x86_64 (C++ uses xmm0+xmm1) and blocks aarch64 — subagent-verified 2026-12-12, fixed by hiprc PR #3; portable align(16) struct with x,y fields is the fix
metadata:
  type: reference
---

Found 2026-12-12 by a read-only subagent (compiler probes, `objdump` of
`/opt/rocm/lib/librocsparse.so`), recorded in
`rstsr-improve-trajectory/2026-12-11-hiprc-import-as-cuda/notes/hiprc-arch-independence-facts.md`;
not re-run by the lead, not fixed in hiprc at `b6711af`.

- `src/hip/sys/mod.rs` has `#[repr(transparent)] pub struct double2(__m128d)`
  (emitted by `normalize_vector_types` in `bindings_generator`, decision
  2026-12-10 "review-driven FFI fixes"). Its premise — C++ `double2` is one
  SSE vector — is wrong: on every ROCm/DTK snapshot the C++ type is passed in
  `xmm0` and `xmm1`, so a by-value call sends `y` to the wrong register.
  Affected: `hipsparse{C,Z}{csr2csr_compress,nnz_compress}` and 8 DTK-only
  `hipsolverSp*`; the ~1,800 pointer-only uses are fine.
- Fix that is ABI-exact on x86_64 (all nodes) and on aarch64 for ROCm 7.0+:
  `#[repr(C, align(16))] pub struct double2 { pub x: f64, pub y: f64 }` (what
  cudarc binds in cublas/cufft/cusolver/cusparse); keep `new`/`x()`/`y()`.
- `cargo check --target aarch64-unknown-linux-gnu -F hip` fails with 15 errors:
  6 from `__m128d`, 9 from hardcoded `i8` where aarch64 has `c_char = u8`
  (`hip/result.rs`, `hiprtc/result.rs`); `build.rs` also lacks
  `lib/aarch64-linux-gnu`. ROCm publishes x86_64-only through 10.2; MI300A is
  an x86_64 APU; DTK on aarch64 exists only for older versions.

Status 2026-12-12: the owner dispatched another agent to fix it; it lands
before the `import_as_cuda` feature and is out of that feature's grilling.
Update 2026-12-12: fixed in hiprc PR #3 (`0e84021`): portable
`#[repr(C, align(16))] struct double2 { pub x, pub y }` (with `new`/`x()`/`y()`
kept), `c_char`, multiarch lib dir; record `2026-12-12-ffi-bindgen-fixes.md`.

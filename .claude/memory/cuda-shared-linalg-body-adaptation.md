---
name: cuda-shared-linalg-body-adaptation
description: running the shared `blas_tests_impl/linalg_func` body on CUDA — which idioms are compile errors on CUDA tensors, the symlink/copy split, and where the shared mod.rs hides the `c64` alias
metadata:
  type: project
---

Learned 2026-12-05 (rstsr branch `261203/cuda-linalg-w1`, `patches/0009` in
`rstsr-improve-trajectory/2026-12-03-cuda-linalg/`).

- CUDA tensors have **no `Index`** (`c[[i, j]]` → E0608), `CudaBuffer` has no
  `as_ptr`/`to_vec` (use `device_ptr()`; read with a `host_nd` helper =
  `to_contig(RowMajor)` + `DeviceToCpuAPI::to_cpu_vec`), and `asarray` takes
  a `Vec`, not a host slice or `&Vec` (`(&[T], Layout, &DeviceCuda)` is not
  implemented).
- The shared `func_c64/mod.rs` defines `type c64 = num::Complex<f64>` and
  `macro_rules! c64` itself (lines after the `pub use` block) — a device
  subset `mod.rs` must copy them; `num::complex::c64` is a *function* in
  num-complex 0.4.6, not the type or the macro.
- The shared `func_*/mod.rs` declares every linalg module; a device that
  implements four entries needs real subset `mod.rs` files. Per-file symlinks
  work for the files that use none of the host-only idioms.
- The oracles `solve_general` / `solve_symmetric` are used by the `cho_solve`
  tests; a device without them keeps the residual check only.
- `max_f()` on a `[n, 1]` tensor with strides `[1, 1]` (a matmul result) was
  refused before 2026-12-05: `kernels/reduce_plan.rs::block_run` compared the
  stride of size-1 axes. Fixed: size-1 axes are left out of the walk.
- `DeviceCuda::default()` panics without a driver; CI compiles the hardware
  targets and does not run them (`tier3-cuda.yml`), so a conformance entry
  needs no skip mechanism beyond that.

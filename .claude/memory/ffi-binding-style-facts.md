---
name: ffi-binding-style-facts
description: cudarc style eras, what current cudarc and hiprc generated bindings look like, and the rstsr-ffi facts that matter for migrating to that style (statics gap, downstream coupling, post-processing inventory, other FFI repos)
metadata:
  type: reference
---

Surveyed 2026-12-06 for the grill in `2026-12-06-ffi-binding-style/` (full evidence in its `FACTS.md`).

- cudarc eras: v0.11–v0.14 (to 2025-03) = one `sys_XXXXX.rs` per toolkit version + bindgen `--dynamic-loading Lib` struct — this is today's rstsr-ffi style; v0.15.0 (2025-04-09) = Rust `bindings_generator` + one merged `sys/mod.rs` per module; PR #573 (2026-05-11) replaced the `Lib` struct with per-symbol `static OnceLock<_F>` adapters. With a single input file the merger emits no version cfg.
- Adapter shape (cudarc and hiprc, identical): `pub unsafe fn f(..)` whose body is two cfg blocks — `dynamic-loading`: per-symbol `OnceLock` + `load::<_F>("name")`; otherwise a nested `extern "C" { fn f(..) }`. So in link mode functions are `unsafe fn` wrappers, no longer extern fn items.
- hiprc (`RESTGroup/hiprc`, owner's ROCm counterpart of cudarc) already uses this style: 696-line generator (bindgen 0.73 as a library, syn merge, local headers dir), `fallback-dynamic-loading` default, static-linking dropped; owner grill 2026-10-19 in `hiprc/.agents/logs/261019-grill-init/hiprc-design-decisions.md`. Its merge passes foreign statics through (HIP exports none).
- rstsr-ffi: 28 modules × 5 files, ≈2.3 M generated lines; `util_dyload.py` 410 lines (tree-sitter); ≈700 lines of library-specific Python post-processing (MKL rename/alias/`_64`, netlib `sub_to_func`, OpenBLAS `xdouble`, Accelerate `$NEWLAPACK$ILP64` link names, KML `__BindgenComplex` → `num::Complex`); netlib `lapack`/`lapacke` (and kml `blas`) are **symlinks** into `rstsr-lapack-ffi` (35 links, five files × seven module dirs; only `mod.rs` is a real file); bindgen CLI 0.73.2 unpinned (blis/kml stamp 0.71.1).
- Latent gap: 52 `pub static mut` globals (AOCL 32, BLIS 19, OpenBLAS 1) exist only in `ffi_extern.rs` — absent under `dynamic_loading`. Neither cudarc nor hiprc handles data globals; `rstsr-cuda`'s cuTENSOR wrap loads them via `culib().get` (see `libloading-symbol-deref`).
- Downstream coupling in rstsr: the feature name `dynamic_loading` (facade + 6 device crates + `rstsr-tblis` forwarders, 3 device `build.rs`), opt-in everywhere; **and `rstsr-openblas/src/threading.rs` (`openmp_pin::flag_addr`) uses `rstsr_openblas_ffi::cblas::dyload_lib()` + `__libraries.first()?.get::<*const c_int>(..)` for a fallible lookup of `blas_is_num_threads_set_explicitly`** (present at `5231fe66`; missed by the survey and corrected in the B0 review — a grep for the feature name does not find it). No code takes ffi fns as `extern "C"` pointers. Link directives live in the device crates' `build.rs`, not in the ffi crates.
- bindgen library API has every CLI flag rstsr-ffi uses (`allowlist_file`, `default_enum_style`, `layout_tests`, `use_core`, `merge_extern_blocks`, `generate_comments`; checked in bindgen 0.72.1 `options/mod.rs`).
- Other repos: `dlpack-ffi` (`~/Git-Repo/dlpack-ffi`, NOT the pack root as the skill says) is types-only with a 72-line generator, and no rstsr crate depends on it (rstsr uses crates.io `dlpark` 0.9); `libcint-rs` builds its C library from source (cmake + cc) with a 4.3k-line hand-written safe wrapper.
- cudarc checkout is `~/Git-Others/cudarc` (no `~/Git-Repo/cudarc`); its origin is HTTPS and hangs — fetch over SSH.

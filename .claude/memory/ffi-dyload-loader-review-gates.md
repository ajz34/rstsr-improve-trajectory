---
name: ffi-dyload-loader-review-gates
description: Mechanical gates for the rstsr-ffi unified-loader migration (old hand-written mod.rs vs generated loader.rs; API surface; stub-library runtime check of the macOS-only Accelerate crate on Linux) and the open must-fix list of the 2026-12-07 B2-B6 review
metadata:
  type: reference
---

Scripts and outputs in `2026-12-06-ffi-binding-style/results/b2-b6-review/` (review: `results/B2-B6-review.md`):

- `compare_loaders.py [BASE]` — the D9 gate: per module, env names of the `for paths in [...]` list, candidate stems (`{DLL_PREFIX}` names + absolute paths; `{BLIS_INT_TYPE_SIZE}` normalised to `{int_type}`), the old `check_lib_loaded` fields **resolved through the declarations' `link_name`** (`\u{1}_` stripped), keep-all; compared with the generated `loader.rs`. Follows git symlinks. Blind to dropped fallbacks built in Rust (MKL's `home_dir()`).
- `compare_surface.py` — old `ffi_base.rs` + `ffi_extern.rs` vs `ffi_content.rs`: function names, statics → accessors (mutability + type), non-function items. Zero-arg pointer-returning functions match the accessor regex; judge by `old fns + statics == new wrappers`.
- `feature_matrix.sh` — the 24 feature combinations the CI workflow does not build (link mode + non-default modules, `dynamic_loading` without `ilp64`, `lp64_as_int`, no default features). Expected one pre-existing failure: `rstsr-kml-ffi` without `kblas` (unused imports in hand-written `src/kml_types.rs`).
- `nm_audit.py` — lookup names vs `nm -D` of the installed MKL 2026.2 / AOCL 6.0.1 LP64 libraries (absent names are pre-existing surface gaps).
- `accelerate_stub/run.sh` — **Accelerate's `dynamic_loading` path runs on Linux**: nothing is linked in that mode, so gcc stubs exporting `dgesv$NEWLAPACK` / `dgesv$NEWLAPACK$ILP64` (gcc accepts `$` in identifiers) stand in for the framework. One scenario per process (the library handle is a process-global `OnceLock`); a temporary integration test is written and deleted.

Open must-fix (awaiting the owner's word; nothing committed in rstsr-ffi): M1 Accelerate probes are the legacy identifiers (`dgemm_`, `cblas_dgemm`, `dgesv_`) while the modules look up `…$NEWLAPACK`; M2 playground tests deleted instead of moved to `tests/playground.rs` (macOS CI "test (dynamic loading)" steps run zero tests); M3 KML `RSTSR_DYLOAD_KML` dropped but still documented; M4 compound probes reduced to one symbol (5 modules) + AOCL `libaoclutils.so` hint lost — D8 ("the probe symbol") contradicts D9/D10; M5 MKL `std::env::home_dir()` fallback dropped (Windows `USERPROFILE`, Linux without `HOME`); M6 Accelerate not regenerated, D17's macOS `workflow_dispatch` job missing, bindgen stamp stripped against D15; M7 CI matrix is `default` + `--all-features`, not D17's explicit matrix.

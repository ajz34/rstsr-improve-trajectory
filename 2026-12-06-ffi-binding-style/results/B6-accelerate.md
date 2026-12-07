# B6 — `rstsr-accelerate-ffi` (0.1.0 → 0.2.0)

**Status: committed on branch `261207/unified-dyload-rest` as `2a3e112`
(base `a0a359c`); not pushed.** Date: 2026-12-07.

## Scope

- All four modules (`blas`, `cblas`, `lapack`, `thread_api`) are now
  `mod.rs` + `ffi_content.rs` + `loader.rs`.
- The generator keeps the SDK-based bindgen and the post-processing
  (`__LAPACK_int`/`__LAPACK_bool`, CBLAS enum removal, conditional
  `$NEWLAPACK`/`$NEWLAPACK$ILP64` link names, thread API). It now emits the
  three-file form and supports `--check` (requires macOS/`xcrun`).
- `cblas_errprn`/`cblas_xerbla` are C-variadic; the emitter's wrapper takes the
  named parameters only, preserving the old dynamic-loading behavior (and the
  declarations still carry `...` for link mode).
- `lib.rs` keeps the macOS-only framework link attribute; the crate-root
  constants/candidate function are retired in favor of per-module loaders.
- Loader candidates are the framework bundle paths (plus `RSTSR_DYLOAD_*`);
  probes are `dgemm_`, `cblas_dgemm`, `dgesv_`, `BLASGetThreading`.

## Generated surface

| module | wrappers |
|---|---:|
| `blas` | 151 |
| `cblas` | 159 |
| `lapack` | 2054 |
| `thread_api` | 2 |

## Gates

- `cargo check -p rstsr-accelerate-ffi` default, `dynamic_loading`,
  `dynamic_loading,ilp64`, `--all-features` → 0 on Linux.
- `cargo clippy -p rstsr-accelerate-ffi --all-targets -- -D warnings` and
  `--all-features` → 0.
- `cargo fmt --all -- --check` → 0.
- The existing `tests/link.rs` remains macOS-only and covers static LP64/ILP64
  CBLAS/BLAS/LAPACK/threading; CI's `test-macos` job runs it.

## Caveats and required follow-up

- **The generated files were migrated from the checked-in generated
  declarations on Linux, not regenerated on macOS.** The rewritten generator
  preserves the same bindgen/patch pipeline, but it has not been executed here:
  `xcrun`/the SDK and a macOS runtime are unavailable. Before release, run
  `cd scripts && python3 perform_bindgen.py --check` on macOS; any drift means
  the conversion and the bindgen token differ and must be reconciled.
- The conditional link-name path (4728 pairs) is compile-tested in both
  features, but static linking and the framework runtime still need the macOS
  CI job (or a Mac).
- Not pushed; owner review pending.

**Review addendum (2026-12-07, `B2-B6-review.md`):** M1 (the probes are the
legacy identifiers `dgemm_`/`cblas_dgemm`/`dgesv_`, not the looked-up
`…$NEWLAPACK` symbols — a defect), M2 (the macOS `dynamic_loading` tests
now number zero), M6 (not regenerated; D17's dispatch job missing; bindgen
stamp stripped). The adapter path itself is verified at runtime on Linux
with stub libraries (`b2-b6-review/accelerate_stub/`): LP64 and ILP64 both
resolve their `$NEWLAPACK` symbols.

# B5 — `rstsr-kml-ffi` (0.2.1 → 0.3.0) and legacy cleanup

**Status: committed on branch `261207/unified-dyload-rest` as `b295f80`
(base `a0a359c`); not pushed.** Date: 2026-12-07.

## Scope

- `kblas` and `service` own their bindings; `blas` and `lapack` share
  `rstsr-lapack-ffi`'s `ffi_content.rs` and keep KML glue/loaders.
- `scripts/perform_bindgen.py` replaces `gen_kblas.py`/`gen_service.py`; it
  keeps the `__fp16` → `_Float16`, complex/CBLAS-enum and `BLASINT`
  post-processing.
- Loaders keep the `klapack_full`/`kblas`/`kservice` candidates and probe
  `dgemm_`, `dsyevd_`, `cblas_dgemm`, `KmlSetNumThreads`.
- **Legacy cleanup:** removed the five old files plus `mod_template.rs` from
  every `rstsr-lapack-ffi` module, removed the `dyload_main` emission from its
  generator, and deleted the obsolete per-module `gen_*.py` scripts from the
  migrated crates. `rstsr-lapack-ffi`'s readme now says the legacy set is gone.

## Generated surface

| module | wrappers |
|---|---:|
| `blas` (shared) | 175 |
| `lapack` (shared) | 1332 |
| `kblas` | 217 |
| `service` | 34 |

## Gates

- `rstsr-lapack-ffi` and `rstsr-kml-ffi` `--check` → `all bindings up to date`.
- `cargo check -p rstsr-kml-ffi` default, `dynamic_loading`,
  `dynamic_loading,ilp64`, `--all-features` → 0.
- `cargo clippy -p rstsr-kml-ffi --all-targets -- -D warnings` and
  `--all-features` → 0.
- `cargo check -p rstsr-lapack-ffi` after the legacy deletion → 0; its
  `--check` and `cargo fmt --all -- --check` → 0.

## Caveats

- KML is not installed on this machine; this batch is compile/lint/`--check`
  only. The old code was also compile-only here.
- The legacy cleanup and CI gates are in `a2105fb`; not pushed; owner review pending.

**Review addendum (2026-12-07, `B2-B6-review.md`):** M2 (no `tests/playground.rs`),
M3 (`RSTSR_DYLOAD_KML` is no longer read although the readme documents it),
M4 (compound probes of `lapack`/`kblas` reduced), M7 (pre-existing lint with
`kblas` off), S3 (bindgen 0.71.1 → 0.73.2 not recorded).

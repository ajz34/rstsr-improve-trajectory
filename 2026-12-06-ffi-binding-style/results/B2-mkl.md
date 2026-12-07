# B2 — `rstsr-mkl-ffi` (0.3.1 → 0.4.0)

**Status: committed on branch `261207/unified-dyload-rest` as `1d4cbba`
(base `a0a359c`); not pushed.** Date: 2026-12-07.

## Scope

- Five owned modules (`blas`, `cblas`, `lapack`, `lapacke`, `service`), each
  with `mod.rs`, `ffi_content.rs` and a crate-local `loader.rs`.
- The old post-processing is preserved: BLAS aliases, CBLAS enum removal,
  LAPACK de-duplication/aliases/`SELECT` types, LAPACKE constants, service
  `MKLVersion` removal.
- `scripts/perform_bindgen.py` replaces the five per-module `gen_*.py`
  scripts (`gen_types.py` remains for `mkl_types`); it emits the three files
  per module and supports `--check`.
- The crate-root `CRATE_NAME`/`LIB_NAME*`/candidate function in `lib.rs` are
  retired; each module has its own loader facts.
- The candidate list keeps `libmkl_rt`, the standard install directories,
  `HOME`, and `MKL_ROOT`/`MKLROOT` (`extra_candidates` in
  `util_dyload.dyload_loader`). `keep_all=False` (first working candidate),
  matching the old loader.

## Generated surface

| module | wrappers | probe |
|---|---:|---|
| `blas` | 313 | `dgemm_` |
| `cblas` | 303 | `cblas_dgemm` |
| `lapack` | 2258 | `dsyevd_` |
| `lapacke` | 2564 | `LAPACKE_dsyevd` |
| `service` | 44 | `MKL_Get_Version` |

## Gates

- `cd rstsr-mkl-ffi/scripts && TMPDIR=… python3 perform_bindgen.py --check`
  → `all bindings up to date`.
- `cargo check -p rstsr-mkl-ffi` with default features,
  `dynamic_loading`, `dynamic_loading,ilp64`, and `--all-features` → all 0.
- `cargo clippy -p rstsr-mkl-ffi --all-targets -- -D warnings` and
  `--all-features` → 0.
- `cargo fmt --all -- --check` → 0.
- Runtime smoke against the installed oneAPI MKL 2026.2
  (`LD_LIBRARY_PATH=~/intel/oneapi/mkl/2026.2/lib`, `dynamic_loading`): all
  five probes resolved, `MKL_Get_Version` returned `2026.0.2`, and every
  module reported `["libmkl_rt.so"]`.

## Caveats

- The runtime smoke was LP64. ILP64 compiles but was not exercised against the
  dispatcher.
- The temporary smoke test was not committed (CI has no MKL install); the
  committed evidence is this report plus the compile/clippy gates.
- Not pushed; owner review pending.

**Review addendum (2026-12-07, `B2-B6-review.md`):** M2 (the four
playground tests were deleted, not moved to `tests/playground.rs`), M5 (the
`std::env::home_dir()` fallback was dropped from the candidate list), S6, S7
(`gen_types.py` has no `--check`).

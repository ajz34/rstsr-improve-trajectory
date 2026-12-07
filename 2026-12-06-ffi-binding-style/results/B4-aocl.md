# B4 — `rstsr-aocl-ffi` (0.4.0 → 0.5.0)

**Status: committed on branch `261207/unified-dyload-rest` as `23a4e84`
(base `a0a359c`); not pushed.** Date: 2026-12-07.

## Scope

- `blis` and `flame` are owned modules; `lapack` and `lapacke` share
  their `ffi_content.rs` with `rstsr-lapack-ffi` and keep crate-owned glue and
  AOCL-FLAME loaders.
- `scripts/perform_bindgen.py` replaces `gen_blis.py`/`gen_flame.py`; it keeps
  the AOCL pre-processing (`#include <omp.h>` removed for BLIS, changed to
  `"omp.h"` for FLAME) and the FLAME `integer`/`uinteger` alias removal, with
  the regex/assert from the v0.3.0 fix.
- Loaders target `libblis-mt`, `libflame`; `RSTSR_DYLOAD_AOCL_BLIS` and
  `RSTSR_DYLOAD_AOCL_FLAME` are the module variables.
- Removed unused `half`/`num` dependencies; corrected the readme's default
  feature list (`blis`, `lapack`, not `blis`, `flame`) and documented LAPACKE.

## Generated surface

| module | wrappers |
|---|---:|
| `blis` | 5263 |
| `flame` | 15262 |
| `lapack` (shared) | 1332 |
| `lapacke` (shared) | 2516 |

## Gates

- `--check` → `all bindings up to date` (AOCL's `omp.h` emits only clang
  ignored-attribute warnings).
- `cargo check -p rstsr-aocl-ffi` default, `dynamic_loading`,
  `dynamic_loading,ilp64`, `--all-features`, and feature-subset builds → 0.
- `cargo clippy -p rstsr-aocl-ffi --all-targets -- -D warnings` and
  `--all-features` → 0.
- Runtime smoke with AOCL 6.0.1 (`LD_LIBRARY_PATH=~/aocl/6.0.1/gcc/MT/lib_LP64`,
  `dynamic_loading`): `bli_thread_set_num_threads(1)`,
  `FLA_Check_num_threads(1)`, and the `dsyevd_`/`LAPACKE_dsyevd` lookups
  passed. Loaded paths were the explicit env paths followed by
  `libblis-mt.so` / `libflame.so` (same library via the loader path).

## Caveats

- Runtime smoke was LP64; AOCL also ships ILP64 (`lib_ILP64`), not exercised.
- Temporary smoke test removed; CI has no AOCL install.
- Not pushed; owner review pending.

**Review addendum (2026-12-07, `B2-B6-review.md`):** M2 (no `tests/playground.rs`),
M4 (compound probes of `blis`/`flame` reduced; `lapack`/`lapacke` lost the
`libaoclutils.so` hint), S4 (generator scaffolding duplicated), S6.

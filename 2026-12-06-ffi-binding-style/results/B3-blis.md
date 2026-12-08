# B3 — `rstsr-blis-ffi` (0.2.1 → 0.3.0)

**Status: committed on branch `261207/unified-dyload-rest` as `870512a`
(base `a0a359c`); not pushed.** Date: 2026-12-07.

## Scope

- `blis_x86_64` and `flame` are owned modules (`mod.rs`, `ffi_content.rs`,
  `loader.rs`); `lapack` shares
  `../../../rstsr-lapack-ffi/src/lapack/ffi_content.rs` through a git symlink
  and has its own glue/loader.
- `scripts/perform_bindgen.py` replaces `gen_blis.py`/`gen_flame.py`; it keeps
  the BLIS `BLIS_INT_TYPE_SIZE` filtering and the CBLAS enum removal, and
  symlinks the shared LAPACK file.
- The loader keeps the upstream BLIS/FLAME names, adds `libblis-mt` as an
  extra candidate, probes one representative symbol per module, and keeps all
  candidates that load.
- Removed the unused `half`/`num` dependencies; added crate-level allows for
  the bindgen `__BindgenBitfieldUnit` `div_ceil`/pointer-offset lints and
  `improper_ctypes` for `FLA_Lock_s`.

## Generated surface

| module | wrappers |
|---|---:|
| `blis_x86_64` | 2942 |
| `flame` | 4973 |
| `lapack` (shared) | 1332 |

The small move from 2933 old BLIS functions to 2942 wrappers is the expected
addition of the one accessor per data global (the upper-case accessors);
functions themselves are unchanged.

## Gates

- `cd rstsr-blis-ffi/scripts && TMPDIR=… python3 perform_bindgen.py --check`
  → `all bindings up to date`.
- `cargo check -p rstsr-blis-ffi` default, `dynamic_loading`,
  `dynamic_loading,ilp64` → 0.
- `cargo clippy -p rstsr-blis-ffi --all-targets -- -D warnings` and
  `--all-features` → 0.
- Missing-library gate: `RSTSR_DYLOAD_BLIS=/nonexistent` with a
  `#[should_panic(expected = "Unable to dynamically load the BLIS")]` test
  passed, then the temporary test was deleted.
- Runtime smoke against AOCL 6.0.1's BLIS/FLAME (no system BLIS is installed)
  with `dynamic_loading,lapack,flame`: `bli_thread_set_num_threads(1)`,
  `FLA_Check_num_threads(1)` and `lapack::try_lookup_ptr("dsyevd_")` passed.

## Caveats

- Upstream BLIS/FLAME are not installed; the runtime smoke used AOCL's
  libraries, which provide the same BLIS/FLAME ABI.
- `--all-features` is not a plain build (FLAME + ILP64 is compile_error outside
  clippy); clippy's `cfg(clippy)` disables that pair and the all-features clippy
  gate passes.
- Not pushed; owner review pending.

**Review addendum (2026-12-07, `B2-B6-review.md`):** M2 (no `tests/playground.rs`),
M4 (probe reduced to `bli_thread_set_num_threads`; candidates gained the
`lp64` variants), S3 (`improper_ctypes` allow fires in no mode; bindgen
0.71.1 → 0.73.2 not recorded in the changelog), S6.

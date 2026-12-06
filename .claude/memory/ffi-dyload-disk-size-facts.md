---
name: ffi-dyload-disk-size-facts
description: Measured debug-build disk size and build time of rstsr-ffi under dynamic_loading, and which declaration shapes shrink them — cudarc's adapter verbatim is larger than today's, a per-symbol AtomicPtr cache with a non-generic lookup is ~20x smaller
metadata:
  type: reference
---

Measured 2026-12-06 in `2026-12-06-ffi-binding-style/probe/` (cold builds, fresh target dirs, rustc 1.102.0-nightly; method and tables in its README).

- Under `dynamic_loading` a cold debug build costs 152 MB (rstsr-lapack-ffi) to 1.69 GB (rstsr-aocl-ffi + flame + lapacke), 3.26 GB for the last with debuginfo on — which consumers get, because the workspace's own `[profile.dev] debug = false` (rstsr-ffi `Cargo.toml:28-30`) never applies to dependents. Link mode: rlib ≈ 0 MB, ≤ 3 s.
- Incremental caches are 55–70 % of the footprint (dep-graph files of 0.5–0.77 GB per session for aocl). `[profile.dev.package.<crate>] incremental = false` is accepted by cargo and is the biggest, style-independent lever — consumer side only. `CARGO_PROFILE_DEV_DEBUG=false` / `--config profile.dev.debug=false` both work.
- Synthetic per symbol, debuginfo on (N = 16000): today's `DyLoadLib` shape 51.4 KB (build 57.9 s); cudarc adapter verbatim (`OnceLock<_F>` + generic `load::<F>`) 82.8 KB — worse; type-erased lookup with `OnceLock` kept 44.7 KB; per-symbol `static AtomicPtr<()>` + one non-generic `fn lookup(name) -> *mut ()` 2.7 KB (build 6.5 s). Cause: `OnceLock<_F>::get_or_init` and generic libloading calls instantiate std per symbol.
- Today's 15k-call `DyLoadLib::new` makes build time superlinear (×4 symbols → ×8 s); per-symbol shapes are linear.
- `cargo build --manifest-path` from another directory uses that directory's rustup toolchain — `cd` into the repo to get its pinned one. Cargo 1.100 leaves the uplifted rlib at `target/debug/lib<name>.rlib` (no `deps/` with the hash for it) and keeps two copies on disk.
- `du -sh dir/*` misses dot entries such as `.fingerprint`; the owner's 11 GB `rstsr-ffi/target` is `debug/incremental` (9.3 GB) + `debug/build` (0.8 GB), not rlibs.

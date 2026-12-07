---
name: rstsr-ffi-generator-quirks
description: Facts about the generated rstsr-ffi code that any rewrite of its generator must handle — variadic functions, per-module library handles with two candidate rules, template irregularities, edition/libloading details — plus the prototype converter that emits the unified cudarc-style form
metadata:
  type: reference
---

Established 2026-12-06 while prototyping and piloting the unified form (`2026-12-06-ffi-binding-style/prototype/convert.py`; B0 emitter in rstsr-ffi `util_dyload.py::dyload_main_unified`, results in the task's `results/B0-lapack-ffi.md`):

- **30 variadic declarations** exist (`cblas_xerbla` in lapack/openblas/aocl/blis/kml, accelerate `cblas_errprn`, BLIS `bli_cntx_set_*` ×15 + `bli_arch_log` and AOCL's copies, KML `KmlInform`/`KmlCannotContinue`). A Rust `fn` wrapper cannot take or forward `...`; today the modes already differ (link: variadic `extern fn`; `dynamic_loading`: fixed-arity wrapper generated silently). No rstsr code calls them.
- **Library handle is per module**, not per crate: each `src/<module>/mod.rs` (hand-instantiated template from `util_dyload.py::DYLOAD_MOD_TEMPLATE`) has `LIB_NAME`, `LIB_NAME_LINK`, `get_lib_candidates`, `check_lib_loaded`, panic texts and its own `OnceLock`. Two candidate rules: generic template keeps every candidate that loads (`get_symbol` = first library defining the symbol); openblas/mkl templates `break` after the first that loads. openblas and mkl keep candidates/consts in `lib.rs` (`pub(crate) mod get_lib_candidates`, cfg-gated by the old feature; openblas also `CRATE_NAME`); aocl `lapacke` template consts lack `pub`; blis `lapack` template imports `crate::blis_types::BLIS_INT_TYPE_SIZE`.
- Workspace edition is **2021** (nested `extern "C"` blocks inside fns compile, as in cudarc). `libloading` 0.8.9: `Library::new` and `get` are `unsafe`. Explicit `unsafe { }` inside `unsafe fn` triggers `unused_unsafe` on stable 1.100.1 → generated files need `#![allow(unused_unsafe)]`.
- Valid feature sets are not `--all-features` for openblas (quad + ex precision) and blis (flame + ilp64) — `compile_error!` pairs.
- **Symlink convention** (owner's rule, already the status quo): crate-independent generated files are stored once in `rstsr-lapack-ffi` and symlinked — netlib `lapack` in openblas/blis/aocl/kml-ffi, `lapacke` in openblas/aocl, kml `blas` = lapack `blas`; 35 links (five files × seven module dirs), targets `../../../rstsr-lapack-ffi/...`. Crate-dependent content (`mod.rs` template) is a real file. Comparing files with `md5sum < f` follows links — use `find -type l` before calling anything a copy.
- Tree-sitter notes for parsing `ffi_extern.rs`: function nodes are `function_signature_item`, data globals `static_item`; attributes are preceding sibling `attribute_item` nodes — **siblings of the item, never of its `identifier` child** (the B0 emitter's `_adapter` scanned the identifier's siblings and silently dropped every `link_name`; found by a synthetic-module test, `results/b0-review/emit_test/`). A block's own `#[cfg]` is a sibling of the `foreign_mod_item` and also precedes it in the source text, so copying "text before the block" plus prepending `block_cfgs` emits it twice. tree-sitter 0.24.2 parses `unsafe extern "C" { .. }` as `foreign_mod_item` (child `unsafe`) — no `unsafe extern` rewrite needed; rewriting it changes fn-pointer parameter types and makes the emitted block an edition-2024 hard error. Regex notes: `\b` after `)` never matches; `pub(crate) fn` lines need a name-based match.
- Placement of re-emitted attributes (B0 fix round, 2026-12-07): a
  `#[link_name]` on the foreign *module* (`unsafe extern "C" { .. }`)
  compiles but is ignored and warns `unused_attributes` (hard error
  later) — it must go on the function/static declaration inside the
  block. A `#[cfg]` on an assignment expression statement is E0658
  (`stmt_expr_attributes`); the stable conditional-lookup form is a
  cfg-gated block statement, and a non-exhaustive conditional
  `link_name` needs a `#[cfg(not(any(conds)))]` fallback to the
  identifier (accelerate's attrs are exhaustive pairs). Removing the
  `unsafe extern` rewrite also changes bindgen's fn-pointer aliases
  (`Option<unsafe extern "C" fn>`; 6 per lapack/lapacke) from the
  legacy safe spelling — compare.py's type check flags them.
- Unified loader API (R3, `be64e6d`): `try_lookup_ptr(&str) ->
  Option<*mut c_void>` is the fallible primitive (loads/probes via
  `libs()`); `lookup_ptr` is its panicking wrapper. Both are re-exported
  from every module, `lookup` only when the module has functions.
  `Symbol<*mut c_void>` deref is the symbol address (`*sym`).
- `#[link_name]` inventory of the crates: lapack/openblas/mkl/blis/aocl/kml none; **accelerate 4728 `#[cfg_attr(feature = "ilp64", link_name = "..$NEWLAPACK$ILP64")]` + `#[cfg_attr(not(..), link_name = "..$NEWLAPACK")]` pairs** (one pair per LAPACK function) — the conditional-link_name path of any emitter is load-bearing there. Data globals: aocl 36, blis 31, openblas 1; variadic: aocl 16, blis 7, kml 3, accelerate 2, openblas 1.
- Measured: the unified form cuts `dynamic-loading` debug builds 3.6–8.8× in disk and 2–6× in time (aocl + flame: 1.69 GB → 0.47 GB, 64 s → 11 s); link mode grows slightly (aocl + flame 103 → 301 MB).
- Running two measurement chains against the same target-directory names deletes builds under each other — give each chain its own `CARGO_TARGET_ROOT` or run sequentially.

# FACTS — evidence for the FFI binding style grill (agent-authored)

Read from local checkouts on 2026-12-06; nothing outside this directory
was modified. Sources: reports of the read-only agents `cudarc-style`,
`ffi-tooling`, `trajectory-format`, `ffi-skills`, plus direct lookups in
the main context (downstream map, hiprc, dlpack-ffi, libcint-rs, bindgen
library API). Line counts are `wc -l`; post-processing line counts are
estimates (±10 %). Unverified items are marked **[unverified]**.

| repo | path | HEAD |
|---|---|---|
| cudarc | `~/Git-Others/cudarc` | `ec1cac7` = v0.19.10 (2026-09-24) |
| rstsr-ffi | `rstsr_pack/rstsr-ffi` | `ee7175b` (2026-12-02) |
| rstsr | `rstsr_pack/rstsr` | `5231fe66` (2026-12-04) |
| rstsr-agents | `rstsr_pack/rstsr-agents` | `2f8207c` (2026-12-04) |
| hiprc | `rstsr_pack/hiprc` | `ef28fc6` (2026-10-20), v0.1.0 |
| dlpack-ffi | `~/Git-Repo/dlpack-ffi` | `dcbc744` (2026-10-03), v1.3.0 |
| libcint-rs | `~/Git-Repo/libcint-rs` | `5233b0e` (2026-11-05), v0.6.1 |

## 1. Verdict of the lead-in check

The owner's memory is right for cudarc up to **v0.14.x** (2025-03-31) and
out of date for current cudarc. `rstsr-ffi` is recognisably built in the
pre-0.15 mould: the first `rstsr-openblas-ffi` commit (in `rstsr`,
2025-01-14) dates from cudarc v0.13.0, and the crate moved to `rstsr-ffi`
on 2025-04-10, one day after cudarc v0.15.0 changed style.

| aspect | cudarc v0.11–v0.14 | rstsr-ffi today | cudarc v0.19.10 |
|---|---|---|---|
| generation | `bindgen.sh` per library, output committed | `perform_bindgen.py` / `gen_*.py` per crate, output committed | Rust `bindings_generator` binary, output committed |
| input | installed toolkit headers + `wrapper.h` | vendored `header/` (license-noted, with provenance) | NVIDIA redist tarballs, downloaded and SHA-256 checked |
| layout | `src/<lib>/sys_12030.rs`, … one file per toolkit version | `src/<module>/{ffi_base,ffi_extern,dyload_struct,dyload_initializer,dyload_compatible}.rs` | one `src/<lib>/sys/mod.rs` per module |
| gating | `#[cfg(feature = "cuda-12030")] mod sys_12030;` | module features (`blas`, `cblas`, `lapack`, …) + `dynamic_loading` | per-item `#[cfg(any(feature = "cuda-12040", …))]` |
| loading | bindgen `--dynamic-loading Lib` → `Lib` struct + `lib()` | `DyLoadLib` struct of `Option<fn>` + `dyload_lib()`, hand-rolled by `util_dyload.py` | per-symbol `static OnceLock<_F>` resolved on first call |
| link modes | `dynamic-linking` adds link directives only | link = plain `extern "C"` block; no `build.rs` in the ffi crates | `dynamic-loading` / `dynamic-linking` / `static-linking` / `fallback-dynamic-loading` in one source |
| versions | 11.4 … 12.8 in parallel | latest upstream release only | 11.4 … 13.4 merged into one file |
| safe layer | same crate (`safe/`, `result.rs`) | none (types-only) | same crate |

## 2. Current cudarc (v0.19.10) in detail

Source: agent `cudarc-style`, checkout `ec1cac7`.

**Generator** (`bindings_generator/`, arrived with v0.15.0, 2025-04):
downloads every supported toolkit's headers from the NVIDIA redist
manifests, runs bindgen as a library per (module, version), then merges
the outputs with syn. bindgen options: `default_enum_style(Rust {
non_exhaustive: false })`, `derive_default(false)`, `derive_eq/hash/ord(true)`,
`generate_comments(false)`, `layout_tests(false)`, `use_core()`; no
`merge_extern_blocks`, no bindgen `dynamic_loading`. Formatting:
prettyplease, then `rustfmt` with `max_width = 1000`, `fn_params_layout =
"Compressed"`.

**Merge**: items are grouped by name across version files; a run of
identical declarations becomes one item gated with
`#[cfg(any(feature = "cuda-XXXXX", …))]` listing the versions of the run
(no attribute when the item is in every version). A changed signature
yields two gated copies. With a single input file **no version cfg is
emitted**, so the merge step already works as a single-file adapter pass
(≈150–300 reusable lines: `build_adapter`, the function branch of
`process_file`, `write_to_output`). Foreign `static` items are dropped
with a warning; any other unsupported item kind panics.

**Generated adapter** (`src/driver/sys/mod.rs:12225`; the module is
16 891 lines):

```rust
pub unsafe fn cuInit(Flags: ::core::ffi::c_uint) -> CUresult {
    #[cfg(feature = "dynamic-loading")]
    {
        type _F = unsafe extern "C" fn(::core::ffi::c_uint) -> CUresult;
        static _S: OnceLock<_F> = OnceLock::new();
        let _f = _S.get_or_init(|| unsafe { load::<_F>("cuInit") });
        _f(Flags)
    }
    #[cfg(not(feature = "dynamic-loading"))]
    {
        extern "C" {
            fn cuInit(Flags: ::core::ffi::c_uint) -> CUresult;
        }
        cuInit(Flags)
    }
}
```

The outer `pub unsafe fn` signature is the same in both modes, so callers
see no difference — but in link mode the function is no longer an extern
fn item. Non-function items (consts, typedefs, structs, enums, bitflags,
unions, fn-pointer typedefs) are bindgen text, optionally cfg-gated.

**Library handle**: `culib()` is a `OnceLock<libloading::Library>` filled
from `get_lib_name_candidates("cuda" | "nvcuda")`; `libloading` is a
non-optional dependency.

**build.rs** (540 lines): picks the active `cuda-XXXXX` feature (or
`$CUDARC_CUDA_VERSION`, or `nvcc --version` under
`cuda-version-from-build-system`); `dynamic-linking` emits
`cargo:rustc-link-search` + `rustc-link-lib=dylib=…`; `static-linking`
emits `static:+whole-archive=…_static`; `fallback-dynamic-loading` (in
`default`) turns on `dynamic-loading` when no explicit mode is set.

**History**: the `Lib` struct was removed and per-symbol lazy loading
introduced by PR #573 (2026-05-11, "Load symbol on use instead of at
initialization", +53 677/−172 510); no prose rationale beyond the title.
The merged single-file layout arrived with `ce35736` (2025-04-04).

**CI**: `cargo check` over 19 cuda versions × ubuntu/windows, clippy,
fmt (sys modules are `#[rustfmt::skip]`), publish dry-run.
`dynamic-linking` / `static-linking` are never built; nothing checks that
committed bindings match regeneration.

## 3. rstsr-ffi today

Source: agent `ffi-tooling`, plus direct lookups.

**Toolchain**: `bindgen` CLI from PATH (0.73.2 installed; hard-pinned only
in `rstsr-accelerate-ffi/scripts/perform_bindgen.py`; `rstsr-blis-ffi` and
`rstsr-kml-ffi` outputs still stamp 0.71.1; MKL outputs carry no stamp),
Python with `tree_sitter` + `tree_sitter_rust` (no pin file), clang,
nightly `cargo fmt` (`rustfmt.toml`: `use_small_heuristics = Max`). CI
never installs bindgen; generation is local-only.

**Pipeline** (`util_dyload.py`, 410 lines = 271 logic + 137 template):
bindgen output with `--merge-extern-blocks` → strip `c_void` returns →
parse the single `extern "C"` block with tree-sitter → `ffi_base.rs`
(everything but the block), `ffi_extern.rs` (the block, link mode),
`dyload_struct.rs` (`DyLoadLib`), `dyload_initializer.rs`
(`DyLoadLib::new`; the first loaded library holding the symbol wins),
`dyload_compatible.rs` (wrappers `dyload_lib().f.unwrap()(..)`),
`mod_template.rs` (gitignored skeleton; 15 identical on-disk copies).
Common CLI flags in all 22 invocations: `--allowlist-file <hdr>
--no-layout-tests --use-core --merge-extern-blocks` (plus
`--default-enum-style rust`, except two netlib modules).

**Crates** (generated lines; hand-written code excluded):

| crate | version | modules | lines |
|---|---|---|---|
| rstsr-cblas-base | 0.1.2 | hand-written `blas_int` / `lapack_int`, CBLAS enums | 52 |
| rstsr-lapack-ffi | 0.5.1 | blas, cblas, lapack, lapacke, lapacke_utils | 222 566 |
| rstsr-openblas-ffi | 0.6.1 | blas, cblas (+ lapack / lapacke symlinked) | 228 451 |
| rstsr-mkl-ffi | 0.3.1 | blas, cblas, lapack, lapacke, service; `mkl_types.rs` half hand-merged | 287 767 |
| rstsr-blis-ffi | 0.2.1 | blis_x86_64, flame (+ lapack symlinked) | 313 107 |
| rstsr-aocl-ffi | 0.4.0 | blis, flame (+ lapack / lapacke symlinked) | 1 040 567 |
| rstsr-kml-ffi | 0.2.1 | kblas, service (+ blas / lapack symlinked) | 81 554 |
| rstsr-accelerate-ffi | 0.1.0 | blas, cblas, lapack, thread_api | 120 547 |

All 28 generated modules have the five files. The netlib `lapack` /
`lapacke` modules (and kml `blas`) are **symlinks** into `rstsr-lapack-ffi`
— 35 links, five files × seven module directories — so only that crate's
script generates them; `mod.rs` is a real file in every module directory
(the crate-dependent template). (Corrected 2026-12-06: first written as
"copies"; see §11.)

**Library-specific post-processing** (not expressible as bindgen options;
it must become AST transforms in any Rust generator): MKL rename/alias and
`_64` dedupe scheme, MKL macro→typedef types (hand-pasted into
`mkl_types.rs`); netlib `sub_to_func` (`dnrm2sub_` → value-returning
`dnrm2_`) and int typedefs; OpenBLAS `xdouble` feature structs
(`quad_precision` / `ex_precision`), `OPENBLAS_NEEDBUNDERSCORE`, Linux-only
affinity gates, extra OpenMP symbols; Accelerate `$NEWLAPACK` / `$ILP64`
link-name rewriting per feature; KML `__BindgenComplex` →
`num::Complex`, `__BindgenFloat16` → `half::f16`; BLIS/AOCL int types via
`blis_types.rs`. Estimated lines: MKL ≈175, netlib ≈120, OpenBLAS ≈65,
Accelerate ≈95, AOCL ≈30, BLIS ≈20, KML ≈12.

**Latent gap — data globals**: `pub static mut` items of the extern block
are kept only in `ffi_extern.rs`; they do not exist under
`dynamic_loading`. Present: AOCL `blis` 11 / `flame` 21, BLIS `flame` 18
/ `blis_x86_64` 1, OpenBLAS `blas` 1 (`openblas_threads_callback_`) — 52
globals. Neither cudarc (drops them) nor hiprc (passes them through, and
HIP exports none) solves this.

**Shared types**: `rstsr-common` depends on `rstsr-cblas-base` directly
(for `blas_int` and the CBLAS enums), independent of any binding crate.

## 4. Downstream impact map (rstsr `5231fe66`)

- The rstsr workspace reaches the ffi crates through the device crates and
  the facade only. `dynamic_loading` is forwarded by
  `crates-device/rstsr-{openblas,blis,aocl,mkl,kml,accelerate}/Cargo.toml`
  and by the facade (`rstsr/Cargo.toml:89-96`, incl. `rstsr-tblis`). It is
  **opt-in everywhere** (`rstsr-openblas` default = `["linalg", "openmp"]`).
- No code in rstsr references `DyLoadLib`, `dyload_lib`, `__libraries`,
  `__libraries_path`, `LIB_NAME*`, `MOD_NAME` or `CRATE_NAME`; nothing
  re-exports an ffi module (`pub use rstsr_*_ffi`); nothing takes an ffi
  function as an `extern "C"` fn pointer. Consumers call functions and
  use types only. **Erratum (B0 review, 2026-12-06): wrong for the first
  claim** — `crates-device/rstsr-openblas/src/threading.rs:74,76` (already
  at `5231fe66`) calls `rstsr_openblas_ffi::cblas::dyload_lib()` and
  `lib.__libraries.first()?.get::<*const c_int>(..)` for a fallible lookup of
  `blas_is_num_threads_set_explicitly`, a symbol outside the binding table
  (`results/B0-review.md` R3). The grep behind this bullet matched the feature
  name only.
- `cfg!(feature = "dynamic_loading")` / `#[cfg(feature = "dynamic_loading")]`
  appear in `crates-device/rstsr-{openblas,mkl,aocl}/build.rs` and in
  `rstsr-openblas/src/threading.rs`.
- **Linking lives in the device crates**, not in the ffi crates (which
  have no `build.rs`): `rstsr-openblas/build.rs` (178 lines),
  `rstsr-mkl/build.rs` (96), `rstsr-aocl/build.rs` (94) emit
  `cargo:rustc-link-search` / `rustc-link-lib` / rpath under `RSTSR_DEV`,
  and only when `dynamic_loading` is off. cudarc's `dynamic-linking`
  (directives from the binding crate) overlaps with this.
- `rstsr-openblas/src/threading.rs` calls the OpenMP symbols
  (`omp_set_num_threads`, …) that the generator appends to the OpenBLAS
  `blas` module; under `dynamic_loading` they come from the dlopen'd
  OpenBLAS.
- No consumer outside the pack was found (`find` to depth 4 over
  `/home/a`; REST lives on gitee and was not checked **[unverified]**).
- `rstsr-cuda` already consumes cudarc (`CUDARC_CUDA_VERSION`,
  `fallback-dynamic-loading`) and loads exported cuTENSOR *data* symbols
  through `culib().get` under `cfg(cutensor_dynamic_loading)` — the
  in-house precedent for data globals under dynamic loading, with the
  libloading 0.9 gotcha that `*sym` is the symbol's address (memory
  `libloading-symbol-deref`).

## 5. The owner's other FFI repos

| repo | shape today | vs current cudarc style |
|---|---|---|
| hiprc `ef28fc6` | "the AMD counterpart to cudarc": single crate + unpublished `bindings_generator` (696 lines: `main` 162, `merge` 359, `modules` 68, `snapshots` 107; bindgen 0.73 as a library, syn/quote/proc-macro2, no prettyplease), local headers dir (`--headers-dir` / `HIPRC_HEADERS_DIR`), one `src/<lib>/sys/mod.rs` per module, identical per-symbol adapter, `fallback-dynamic-loading` in default + `dynamic-linking`, `build.rs` 318 lines, ABI-node features `rocm-06040 … rocm-10100` | **already this style**; the merge handles Struct/Enum/Union/Type/Const/Static/Impl/Use (statics pass through) |
| dlpack-ffi `dcbc744` | types-only, no features, no `libloading`; `scripts/bindgen.py` 72 lines → `src/lib.rs` 228 lines; newtype enums; tests `abi.rs`, `ownership.rs` | nothing to load or link; only the generator could be shared |
| libcint-rs `5233b0e` | `libcint-src` builds the C library from source (cmake + cc); `libcint/src/ffi/cint_ffi.rs` 9 303 lines generated + `cint_wrapper.rs` 4 261 lines hand-written | a different family (built-in static C, safe wrapper); loading/linking modes do not apply |
| dlpack consumers in rstsr | rstsr uses the crates.io crate `dlpark` 0.9 (`rstsr-cpu-dlpack`, `rstsr-faer-py/core`); **no crate in rstsr depends on `dlpack-ffi`** | — |

`lightweight-simd-rs`, `par-buffer-pool`, `showcase-rust-blas-threads` are
not FFI binding crates.

**hiprc design decisions** (owner, three-round grill 2026-10-19):
unpublished `bindings_generator` workspace member in cudarc shape; bindgen
+ allowlist + syn per-item merge; `fallback-dynamic-loading` default +
`dynamic-linking` option, no static-linking; per-library SONAME candidate
tables "never derived from the major version"; an env-var path override
plus a small unsafe explicit-path load API ("deliberate cudarc
deviation"); committed files each < 10 MB; CI compile-only across features
× link modes; static-linking and no-std dropped.

## 6. Skills that encode the current workflow (rstsr-agents `2f8207c`)

- `update-ffi-blas` (62 lines + references for lapack / openblas / mkl /
  aocl): an 8-step skeleton (read reference → update upstream + pin tag →
  clean tree → regenerate → checker gate → verify → provenance → hand off
  uncommitted). Every concrete thing is per distribution. Only netlib has
  an automated checker (`check_lapack_bindings.py`, 215 lines); MKL and
  AOCL use `nm -D` pipelines; OpenBLAS has none. `rstsr-blis-ffi` and
  `rstsr-kml-ffi` are "not written yet — stop and say so";
  `rstsr-accelerate-ffi` (added 2026-12-02) has no entry at all.
- `update-ffi-dlpack` (77 lines + `check_dlpack_bindings.py`, 191 lines):
  check/update modes, tag pinning, header byte-parity, purity check. The
  skill and the ecosystem map place the checkout at the pack root, but the
  only checkout is `~/Git-Repo/dlpack-ffi` (doc inconsistency).
- Neither skill pins the bindgen CLI; both rely on Python + tree-sitter;
  no CI job verifies that committed output matches regeneration.

## 7. bindgen API and option comparison

- Every CLI flag rstsr-ffi uses exists in the bindgen **library** API
  (verified in bindgen 0.72.1 `options/mod.rs`): `allowlist_file`,
  `default_enum_style`, `layout_tests`, `use_core`, `merge_extern_blocks`,
  `generate_comments`.
- cudarc and hiprc add `derive_eq/hash/ord` and drop doc comments;
  rstsr-ffi adds no derives (structs `Debug, Copy, Clone`; rust-style
  enums `Debug, Copy, Clone, Hash, PartialEq, Eq`) and keeps comments (the
  vendored headers carry none, so that is moot today). Adopting cudarc's
  option set would add `Ord`/`PartialOrd` on enums and structs — an
  additive type change.

## 8. Portability caveats for a transfer

1. Data globals: both donors ignore them; rstsr-ffi has 52.
2. The adapter assumes C-ABI functions whose bindgen parameter patterns
   are plain identifiers.
3. rstsr-ffi's post-processing is library-specific and sizeable (§3).
4. Link directives: cudarc emits them from the binding crate's `build.rs`;
   rstsr keeps them in the device crates (§4).
5. Output size: the adapter is ≈17 lines per function against ≈13 today
   across the five files — comparable — but every module becomes one file
   (the AOCL crate alone is ≈1.04 M generated lines).
6. None of cudarc, hiprc or rstsr-ffi checks regeneration drift in CI.

## 9. Disk size and build time of debug builds (measured 2026-12-06)

Method, full tables and caveats: `probe/README.md`. Headlines:

- Link mode is free (0.1–3.2 s, rlib ≈ 0 MB). Under `dynamic_loading` a cold
  debug build costs 152 MB (lapack-ffi) to 1.69 GB (aocl-ffi + flame +
  lapacke) without debuginfo, and 3.26 GB for the last one *with* debuginfo —
  which is what consumers get, since the rstsr-ffi workspace's
  `[profile.dev] debug = false` never applies outside it.
- Incremental caches are 55–70 % of that (aocl + flame: 1.17–1.70 GB); the
  owner's `rstsr-ffi/target` holds 9.3 GB of them.
- cudarc's adapter **verbatim** is larger than today's shape (82.8 vs
  51.4 KB per symbol with debuginfo on): `OnceLock<_F>` plus the generic
  `load::<F>` are instantiated per symbol.
- A per-symbol `AtomicPtr` cache fed by one non-generic lookup is 2.7 KB per
  symbol (today 51.4), builds 9× faster at 16 000 symbols, and scales
  linearly where today's constructor scales superlinearly (×4 symbols →
  ×8.1 s).
- `[profile.dev.package.<crate>] incremental = false` (consumer side) removes
  the incremental share; accepted by cargo 1.100.1.

## 10. The unified form on the real crates (measured 2026-12-06)

`prototype/convert.py` rewrote six crates' committed declarations into the
new layout (one `mod.rs` per module; per-symbol `AtomicPtr` cache fed by a
non-generic `lookup`; nested `extern "C"` otherwise); all compile in both
modes with every module feature and are clippy-clean; runtime smoke tests
pass. Same cold builds as §9:

| `dynamic-loading` | today | unified form |
|---|---|---|
| lapack-ffi, debuginfo off | 1.9 s · 32 MB rlib · 152 MB | 0.7 s · 2.3 MB · 33 MB |
| mkl-ffi, debuginfo off | 6.3 s · 55 MB · 306 MB | 3.2 s · 3.9 MB · 95 MB |
| aocl-ffi + flame + lapacke, debuginfo off | 64.3 s · 242 MB · 1689 MB | 11.2 s · 27.6 MB · 474 MB |
| aocl-ffi + flame + lapacke, debuginfo on | 82.8 s · 762 MB · 3262 MB | 12.3 s · 64.4 MB · 589 MB |
| same, `CARGO_INCREMENTAL=0`, debuginfo off | 52.6 s · 242 MB · 542 MB | 9.3 s · 27.4 MB · 105 MB |

Link mode grows from bare `extern` items to wrappers: aocl + flame 3.2 s /
103 MB → 7.3 s / 301 MB; other crates +0.1–0.6 s, +12–35 MB.

Further facts established while prototyping:

- 30 declarations are variadic (`cblas_xerbla` ×5 crates, accelerate
  `cblas_errprn`, BLIS/AOCL `bli_cntx_set_*` and `bli_arch_log`, KML
  `KmlInform` / `KmlCannotContinue`); a Rust `fn` cannot forward `...`, and
  today's two modes already expose them differently (variadic `extern fn` vs
  a silently generated fixed-arity wrapper).
- The library handle is **per module** in every crate (each module's
  `mod.rs` has its own `OnceLock`, candidates, probe, panic text); openblas
  and mkl keep the candidate logic at crate level in `lib.rs`. Two candidate
  rules: the generic template loads every candidate that loads and resolves
  symbols in order; openblas's template stops at the first that loads.

## 11. Symlinks and packaging (checked 2026-12-06)

- `find -type l` in rstsr-ffi `ee7175b`: 36 links — 35 generated files of
  seven shared module directories pointing to `../../../rstsr-lapack-ffi/…`
  (`rstsr-openblas-ffi/src/{lapack,lapacke}`, `rstsr-blis-ffi/src/lapack`,
  `rstsr-aocl-ffi/src/{lapack,lapacke}`, `rstsr-kml-ffi/src/{blas,lapack}`)
  and the pack-level `CLAUDE.local.md`.
- The published `rstsr-openblas-ffi 0.6.1` in the local registry
  (`~/.cargo/registry/src/rsproxy.cn-*/`) has all five files of `src/lapack`
  as regular files with content, and `cargo package -p rstsr-openblas-ffi
  --list` (nightly 1.102.0-nightly) lists them: `cargo publish` follows
  links that point outside the package root.
- CI (`.github/workflows/clippy.yml`) runs on `ubuntu-latest` and
  `macos-latest` only; no Windows job. `release-plz.yml` on ubuntu. No
  `include` / `exclude` in any manifest.
- Scripts: one generator set per crate (`perform_bindgen.py` for lapack 507
  lines, openblas 310, accelerate 223; `gen_*.py` for mkl, blis, aocl,
  kml), all different; the only shared script is `util_dyload.py` (410
  lines) at the repository root, a regular file.

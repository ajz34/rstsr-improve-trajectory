# Decisions — rstsr-ffi binding style

Status: **decided** by the owner in grill rounds 1–3 (2026-12-06); records in
`GRILL-R1…R4-QUESTIONS.md`. Implementation has **not started**; `PLAN.md`
governs it and nothing is implemented before the owner's go per batch.

Scope: the crates of the `rstsr-ffi` repository only. Each decision names
its source (round / question). "Agent's note" marks a clarification that
does not change the decision. Decision identifiers live in this file only,
never in code.

## 1. Why

**D1 — Drivers** (R1-1). Consistency with cudarc and with the FFI crates
still to come; and the **disk size** of debug builds under dynamic loading,
which is uncontrolled today, together with the build time of such builds
and the one huge stack function per module. Measured on the real crates
(`FACTS.md` §9): 152 MB – 1.69 GB per cold debug build under
`dynamic_loading` (3.26 GB with debuginfo on, which is what consumers get),
55–70 % of it incremental cache; 1.9–64 s. Not drivers: `dynamic-linking`.

**D2 — Not cudarc verbatim** (Q13 v, Q21). The target is the *shape* of
cudarc's `sys/mod.rs`, not its internal mechanism: cudarc's literal adapter
(`OnceLock<_F>` + generic `load::<F>`) is larger than today's code (82.8 vs
51.4 KB per symbol with debuginfo on), the chosen form is 2.7 KB.

## 2. Binding style

**D3 — One generated file per module** (R1-2 a, Q7). `src/<module>/mod.rs`
holds the non-function items as bindgen wrote them, then one item per
function and one per data global. The five-file split (`ffi_base.rs`,
`ffi_extern.rs`, `dyload_struct.rs`, `dyload_initializer.rs`,
`dyload_compatible.rs`), `DyLoadLib`, its constructor and `mod_template.rs`
disappear.

**D4 — One adapter shape in both modes** (Q21). Every function is a
`pub unsafe fn` with two `#[cfg]` blocks — the same public signature in
link mode and under `dynamic_loading`:

- `#[cfg(feature = "dynamic_loading")]`: `static _S: AtomicPtr<()>`
  (acquire load; on null: `lookup`, release store), transmute to the
  `extern "C" fn` type, call;
- otherwise: a nested `extern "C"` block declaring the symbol, call.

`cfg` / `link_name` attributes of the original declaration are carried.
Agent's note: measured price in link mode, where bare `extern` items become
wrappers — negligible except aocl + flame (3.2 s / 103 MB → 7.3 s / 301 MB
on a cold debug build); accepted with Q21.

**D5 — Lazy, per symbol, non-generic** (R1-2 b, Q13 v = (c)). Each adapter
caches its symbol in its own `AtomicPtr<()>` (benign race: two threads may
resolve the same symbol; Release/Acquire pairing; a missing symbol leaves
the cache empty so the next call retries). The only caller of libloading is
a non-generic `unsafe fn lookup(name) -> *mut ()` (`get::<AnyFn>` once).
Function pointers are never unloaded.

**D6 — Data globals become accessors** (Q12). Each data global becomes an
accessor function in both modes: `pub static mut X: T` →
`pub unsafe fn X() -> *mut T`, and `pub static X: T` →
`pub unsafe fn X() -> *const T`. Under `dynamic_loading` the symbol is
resolved **on every call** (three are thread-local:
`tls_aoclprogress_counter`, `tls_aoclprogress_last_update`,
`fla_tl_context`), otherwise `addr_of_mut!` / `addr_of!` of a nested
static. The raw statics leave the API. Agent's note: Q12 named only the 52
mutable globals; the same rule covers the 16 immutable ones (AOCL `flame`
4, BLIS `blis_x86_64` 8, BLIS `flame` 4: `BLIS_ONE`, `dzero`, …), which are
absent under today's `dynamic_loading` in the same way — 68 in total.

**D7 — Variadic functions become fixed-arity wrappers** (Q20). A Rust `fn`
can neither take nor forward `...`; the 30 variadic declarations get
wrappers with their named parameters only, in both modes (the link-mode
nested declaration keeps `...`). Today the modes already differ for them.

## 3. Loading

**D8 — The loader is generated into each module; no crate-level loader file**
(Q13 iv with the erratum of round 3, Q22 a, **revised by the owner during
the B0 review, 2026-12-06**: "place dyload feature in each module, not in
crate-level … src/dyload.rs should be removed and absorbed into each
module … we allow some level of code duplication"). Every module's
generated `mod.rs` carries its own loader — the public constants
(`MOD_NAME` via `module_path!()`, `LIB_NAME`, `LIB_NAME_SHOW`,
`LIB_NAME_LINK`), the candidate list, the probe symbol, the panic texts,
the per-module handle and the non-generic `lookup` / `lookup_ptr` /
`loaded_library_paths` — generated from a per-module parameter table
(`LOADER_BY_MODULE`) in the crate's script. The loader replaces the
per-module template of today and absorbs the crate-level blocks of
openblas and mkl (their rules become per-module parameters). There is no
`src/dyload.rs`; the ≈25 helper lines of the original D13 helper file are
inlined per module (duplication accepted by the owner). Playground tests
live in `tests/playground.rs` (integration tests), outside the generated
tree. This restores today's architecture (loader facts per module) in the
new style, and keeps D12 intact: a shared module is still one file, so
`crate::dyload`-style references never appear.

**D8 revision during B1 (2026-12-07, owner's two steers):** the first
steer was "Shared file should be able to symlinked to all other crates,
while loading-path is crate-dependent so should not symlinked to other
crates. So you probably need to separate the mod.rs to two files."; the
second steer was "I think that it's better to make the FFI parts to be
symlinked (like the lines under `/* automatically generated by rust-bindgen
0.73.2 */` in mod.rs, to be extracted to ffi_content.rs to be symlinked);
and let the mod.rs to be owned by crate itself and not symlinked." The
final form is three files per module: `ffi_content.rs` (crate-independent
bindings — bindgen output, adapters, accessors, plus any token prelude; the
**symlink unit**), `mod.rs` (crate-owned glue: `MOD_NAME`
(`module_path!()`), `mod ffi_content` + re-export, `mod loader` +
re-exports; **never** symlinked), and `loader.rs` (`LIB_NAME*`, candidate
list, probe, panics, `dynamic_loading` `imp`; **never** symlinked). The
loader facts are still per module and per crate; the crate-level `dyload.rs`
of the original plan does not return.

**D9 — The candidate rule is not changed in this migration** (Q22 b, "try
follow current rule"). Each module keeps its present behaviour as a
generated-loader parameter: the generic template loads **every** candidate
that succeeds and resolves a symbol in the first library defining it
(`keep_all`, the default); openblas and mkl load the **first** candidate
that succeeds (`keep_all=False`). In both cases the probe check and the
panic messages of today follow, at the module's first lookup. Agent's
note: unifying on "first candidate wins" remains a possible later change.

**D10 — Diagnostics** (Q13 i–iii). A missing symbol panics at first call,
naming the symbol, the library and the loaded paths, with today's guidance
text (hand-written per module). `pub fn loaded_library_paths() -> Vec<&'static str>`
per module replaces `__libraries_path`; empty before the module's first
lookup. The missing-symbol panic names the symbol, the library, the module
and the loaded paths; the B0 fix round added the guidance bullets (R6), and
B1 extended the wording to the `keep_all=False` rule ("only the first
candidate that loads is used").

## 4. Features

**D11 — `dynamic_loading` is the only mode-selecting feature** (R1-2 d as
revised by Q10, Q11, Q19; **feature-name part revised again by the owner on
2026-12-07**). The earlier decision renamed the feature to
`dynamic-loading` (kebab-case, no alias); that rename is **withdrawn**.
Renaming a published cargo feature is a breaking change with no functional
benefit, and `rstsr`'s device crates plus downstream users select
`dynamic_loading`; the feature keeps its name and no alias is needed. No
`dynamic-linking`, no `static-linking`, no `fallback-dynamic-loading`, and
no `build.rs` in the ffi crates: rstsr-ffi is pure FFI, and how to link is
the API caller's business. Module features and the integer-type extras
(`ilp64`, `lp64_as_int`, `xdouble`, …) are unchanged. **Default features
stay module-only** (link mode), as today.

**D12 — Symlink convention** (Q14). Crate-independent generated content is
stored once in the crate that generates it and **symlinked** by the others;
crate-dependent content is a real file. This is the repository's existing
convention (35 links today) and it survives the migration: the generated
`mod.rs` must contain nothing crate-specific, so the seven shared module
directories keep one link each instead of five — netlib `lapack` in
openblas, blis, aocl, kml; `lapacke` in openblas, aocl; kml `blas` — all
into `rstsr-lapack-ffi`. **Three-file revision (B1, D8 revision):** the link
unit is the shared `ffi_content.rs` only; each consuming crate supplies its
own generated `mod.rs` glue and `loader.rs`. Openblas now has two links
(down from ten) plus its own two `mod.rs`/`loader.rs` pairs; the other
crates keep their five-file sets until their batch, so the count is 27
after B1. Agent's note: publishing dereferences
the links (verified on the published `rstsr-openblas-ffi 0.6.1`); CI has no
Windows job, where such links need `core.symlinks`.

**D13 — Loader helper** (superseded by the D8 revision): the original plan —
a symlinked `dyload_impl.rs` of shared helper lines — was withdrawn by the
owner's B0-review revision; the helpers are inlined per module and the
duplication is accepted. The three-file revision (B1) puts those helpers into
each crate's `loader.rs`; it remains a crate-local file, never a symlink.

## 5. Generator and tooling

**D14 — Python stays** (R1-2 c, Q7). `util_dyload.py::dyload_main` becomes
the unified emitter; every crate's post-processing steps stay. A Rust
generator is out of scope (revisit when a second repository must share the
generator; hiprc's 696 lines are the donor then).

**D15 — bindgen** (Q8, Q18, Q24). bindgen stays the CLI, installed with
`cargo install bindgen`. No script pins or asserts its version — a script
prints it and bindgen's own stamp stays in the output. The CI drift job
pins the version **in the workflow file only** and is updated on the owner's
instruction. This migration regenerates every crate with an **updated**
bindgen, applied once at the start of the pilot and recorded in each crate's
provenance. (Current stamp 0.73.2; blis and kml carry 0.71.1, MKL none.)

**D16 — `--check`** (Q18). Every generator regenerates into a temp dir and
diffs against `src/`; non-zero exit on drift. CI runs it for every
Linux-generatable crate.

**D17 — CI** (Q23). Per crate: `cargo check` and `cargo clippy` in link mode
and under `dynamic_loading` with all module features, plus `ilp64` where the
crate has it; the drift job; a `workflow_dispatch` job on a macOS runner
that regenerates `rstsr-accelerate-ffi` and uploads the result, for when no
Mac is at hand.

## 6. Versions and the rest of the ecosystem

**D18 — Minor bump per crate; rstsr is not changed** (Q15, Q16).
lapack 0.5.1 → 0.6.0, openblas 0.6.1 → 0.7.0, mkl 0.3.1 → 0.4.0,
blis 0.2.1 → 0.3.0, aocl 0.4.0 → 0.5.0, kml 0.2.1 → 0.3.0,
accelerate 0.1.0 → 0.2.0; `rstsr-cblas-base` unchanged. **No change to rstsr
in this task.** rstsr depends on the ffi crates by version
(`rstsr/Cargo.toml:89-95`) and keeps building on the published versions.
Follow-up, outside this task: rstsr bumps the ffi versions in one PR
(`PLAN.md`). The `dynamic_loading` forwarders keep their name: D11's rename
was withdrawn, so no forwarder change rides along.

**D19 — Pilot and order** (Q15, Q26). `rstsr-lapack-ffi` first (the only
crate with an automated checker), then openblas, mkl, blis, aocl, kml;
accelerate last (needs macOS). One branch per crate (`2612xx/<slug>`, fork
`ajz34`, PR to `RESTGroup`). The agent commits nothing in rstsr-ffi without
the owner's word for each batch.

**D20 — Consumer profile guidance** (Q17). Every crate readme and the root
readme document, with the measured effect:

```toml
[profile.dev.package.rstsr-openblas-ffi]   # repeat per crate
incremental = false   # removes 55–70 % of the build's disk footprint
debug = false         # halves the rlib
```

with the note that profiles inside rstsr-ffi's own `Cargo.toml` never reach
a consumer. The same lines in the rstsr workspace are an rstsr change and
stay outside this task.

**D21 — Artifacts** (Q25). `update-ffi-blas` rewritten for the unified form
(common steps plus the lapack / openblas / mkl / aocl references) with a
short reference each for blis, kml and accelerate; an ADR in
`rstsr-agents/adr/`; two one-line fixes ride along (`update-ffi-dlpack`
places dlpack-ffi at the pack root; `update-ffi-blas` lacks the accelerate
entry). The skill is the transfer guide for the owner's other FFI
repositories.

## 7. Breaking changes (accepted, R1 Q4)

For callers of the migrated crates, by mode:

1. Feature name: **unchanged** — `dynamic_loading` stays (the proposed
   rename to `dynamic-loading` was withdrawn on 2026-12-07; no alias).
2. Link mode: `extern` fn items become `pub unsafe fn` wrappers — same
   names and parameters, still called in an unsafe context, but no longer
   fn items coercible to `extern "C" fn` pointers by name.
3. Link mode: the 68 data globals (52 `pub static mut`, 16 `pub static`)
   become accessor functions.
4. The 30 variadic functions take their named parameters only (both modes).
5. `dynamic_loading` mode: `DyLoadLib`, `dyload_lib()`, `__libraries`,
   `__libraries_path` are gone; `loaded_library_paths()` replaces the last.
   `MOD_NAME`, `LIB_NAME`, `LIB_NAME_SHOW`, `LIB_NAME_LINK` stay public
   items of their module in both modes (moved to the hand-written side).

Nothing in rstsr references any of these beyond the feature name
(`FACTS.md` §6). **Erratum (B0 review, 2026-12-06): the last sentence is
wrong** — `rstsr-openblas/src/threading.rs` uses item 5's `dyload_lib()` and
`__libraries` for a fallible lookup of a symbol outside the table (FACTS §4
erratum; `results/B0-review.md` R3). The accepted break therefore needs a
replacement: a fallible lookup primitive in the generated loader, planned
into B1 and the rstsr PR. Owner's wording wanted.

## 8. Deferred and out of scope

- **Runtime library path** (set before first use; switch after first use):
  deferred by the owner (Q9), not part of this migration. Agent's answer to
  the owner's question (Q13 follow-up): introducing it later needs **no
  breaking API change** — both forms are additive; the switch-after-first-use
  form only changes the generated cache internals (pointer plus generation
  check) and adds a function. D5 and D6 keep that door open.
- Safe wrappers ("we are pure FFI"), multi-version merge, header download,
  link-mode features, an ffi `build.rs`.
- Changes to rstsr, hiprc, dlpack-ffi, libcint-rs.
- Unifying the candidate rule (D9).

## Errata to earlier rounds (agent's mistakes, corrected)

- Round 2 Q13 (iv): the library handle is **per module**, not per crate; two
  candidate rules exist (D8, D9).
- Round 3 Q14 and Fact A: the shared modules are **symlinks**, not copies
  (D12).
- Round 2 Q10/Q11/Q16: link-mode features, an ffi `build.rs` and an rstsr PR
  were proposed and withdrawn by the owner's answers (D11, D18).
- 2026-12-07 (owner): the `dynamic_loading` → `dynamic-loading` rename in
  D11 is **withdrawn**; the feature name stays `dynamic_loading`. Renaming a
  published feature is an avoidable break for `rstsr`'s forwarders and for
  downstream users.

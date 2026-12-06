# Plan — rstsr-ffi binding style

Implements `DECISIONS.md` (D1–D21). Status: **B0 done and reviewed
(2026-12-06, `results/`); B1–B7 not started.** Each
batch starts only on the owner's go; the agent commits nothing in rstsr-ffi
without the owner's word for that batch (house rule), works on branch
`2612xx/<slug>` pushed to the fork `ajz34`, and opens the PR against
`RESTGroup` with skill `pr-writeup`.

## 1. Target layout of a crate after migration

```
rstsr-<x>-ffi/
├─ Cargo.toml              features: <modules…>, ilp64, lp64_as_int, …, dynamic-loading = ["dep:libloading"]
├─ readme.md               feature rename, profile guidance (D20), symlink note for Windows contributors
├─ src/
│  ├─ lib.rs               module declarations as today (no crate-level loader module)
│  ├─ dyload.rs            (absent since the owner's B0-review revision: the loader lives per module)
│  ├─ <hand-written types>.rs      blis_types.rs, mkl_types.rs, …  (unchanged)
│  ├─ <module>/mod.rs      GENERATED, one self-contained file (D3–D7 + D8 revision): the module's
│  │                       loader (consts, candidates, probe, panics, lookup) from the script's
│  │                       per-module table, then the bindgen types, adapters, accessors;
│  │                       a symlink for the seven shared module directories (D12)
│  └─ … legacy five-file sets kept as symlink targets until the linkers migrate (§4)
├─ tests/playground.rs     runtime tests, one call per module through the lazy lookup
└─ scripts/*.py            generators with the unified emitter, the per-module loader table,
                           and `--check` (D14–D16)
```

6. Generated `src/<module>/mod.rs`, in this order:

1. a fixed header comment and `#![allow(…)]` list;
2. the public loader constants (`MOD_NAME` = `module_path!()`, `LIB_NAME`,
   `LIB_NAME_SHOW`, `LIB_NAME_LINK`), unconditional so that they exist in
   both modes;
3. under `dynamic-loading`, the private `__loader` module generated from
   the script's per-module table (`candidates()`, the handle, the probe,
   `lookup`, `lookup_ptr`, `loaded_library_paths`, the panic texts), with
   `pub use __loader::{loaded_library_paths, lookup[, lookup_ptr]}` at
   module level — `lookup_ptr` only when the module has data globals;
4. the non-function items exactly as bindgen wrote them (plus the crate's
   existing post-processing);
5. one adapter per function (D4, D5), named parameters only for variadic
   declarations (D7);
6. one accessor per data global (D6): `*mut T` for `static mut`,
   `*const T` for `static`.

## 2. Generator changes (`util_dyload.py` and the per-crate scripts)

- `dyload_main(token, token_extra)` returns one text for `mod.rs` instead of
  five; `DYLOAD_MOD_TEMPLATE` and `mod_template.rs` (and its `.gitignore`
  entry) go away at the end of the transition (see §4).
- The emitter follows `prototype/convert.py`: tree-sitter pass over the
  extern block (`function_signature_item`, `static_item`, preceding
  `attribute_item` nodes; `cfg` / `cfg_attr(link_name)` carried; `\u{1}_`
  stripped from look-up names); variadic detection; explicit `unsafe { }`
  inside the adapters; `#![allow(unused_unsafe)]`.
- Each script writes `src/<module>/mod.rs`, never touches `src/dyload.rs`,
  prints the bindgen version, and gains `--check` (regenerate into a temp
  dir, diff against `src/`, non-zero on drift; idempotence = run twice).
- `rstsr-lapack-ffi/scripts/perform_bindgen.py` remains the only generator
  of the netlib modules that other crates link (D12).
- `check_lapack_bindings.py` is adapted to the single-file form and becomes
  the pilot's gate.
- **Review of the B0 emitter (2026-12-06, `results/B0-review.md`)** — to fix
  in the emitter before another crate uses it: `_adapter` must take the
  lookup symbols and `link_name` attributes from `dyload_fn_split`'s
  `symbols` (today it scans the wrong node and drops them; R2 — accelerate
  has 4728 `cfg_attr(link_name)` pairs); no `unsafe extern "C"` rewrite
  (tree-sitter 0.24 parses it; R5 — edition 2024, fn-pointer types); the
  probe-failure panic gets the loaded paths as a parameter (R1); the
  block-level `#[cfg]` duplication and the unused `module` parameter (R6).

## 3. Batches

Every batch ends with the gates of §5 and a PR; numbers are recorded in
this repository (`2026-12-06-ffi-binding-style/results/B<n>-<crate>.md`).

**B0 — pilot `rstsr-lapack-ffi`** (0.5.1 → 0.6.0)

As executed, steps 2–4 differ from the text below (which predates the
owner's B0-review revision): there is **no** `src/dyload.rs` — the loader is
generated into each module's `mod.rs` from the script's table; the legacy
`dyload_main` stays and the five old files of each module stay as symlink
targets (§4); there is no checker to adapt (erratum).

1. Update bindgen once (`cargo install bindgen`, latest) and record the
   version (D15).
2. Write `src/dyload.rs` and `src/dyload_impl.rs` for the five modules
   (blas, cblas, lapack, lapacke, lapacke_utils) from today's templates.
3. Rewrite `dyload_main` into the unified emitter; update
   `perform_bindgen.py` (write `mod.rs`, `--check`), `Cargo.toml` (feature
   rename), `lib.rs` (`mod dyload;`).
4. Regenerate; delete the five old files of each module of this crate;
   adapt the checker.
5. CI: the matrix of D17 for this crate and the drift job (pinned bindgen in
   the workflow).
6. Readme, changelog, provenance, bump.

Gate: checker passes; `--check` passes; both modes build; runtime smoke
test against the system `liblapack.so`; numbers recorded. Review of the
emitter by the owner before any other crate uses it. **Done 2026-12-06; the
review's must-fix items (R1, R2, R5) go into the amended commit on the
owner's word — `results/B0-review.md`.**

**B1 — `rstsr-openblas-ffi`** (→ 0.7.0): own modules blas, cblas; the links
for `lapack`, `lapacke` become one each; `dyload.rs` (the crate-level block
in `lib.rs` moves here; `CRATE_NAME`); readme. Runtime smoke test with the
system OpenBLAS. **Plus (B0 review R3):** the loader template gains a
fallible primitive — `pub fn try_lookup_ptr(name: &str) -> Option<*mut
c_void>`, which loads and probes like `lookup`, exported from every module
(`lookup_ptr` becomes its panicking wrapper) — because
`rstsr-openblas/src/threading.rs` resolves `blas_is_num_threads_set_explicitly`
through `dyload_lib().__libraries.first()?.get(..)` today and needs "absent →
no pin"; its `flag_addr()` port is part of the rstsr PR (§7).

**B1 — `rstsr-openblas-ffi`** (→ 0.7.0): own modules blas, cblas; the links
for `lapack`, `lapacke` become one each; `dyload.rs` (the crate-level block
in `lib.rs` moves here; `CRATE_NAME`); readme. Runtime smoke test with the
system OpenBLAS.

**B2 — `rstsr-mkl-ffi`** (→ 0.4.0): own modules with their post-processing
unchanged; crate-level block moves to `dyload.rs`. Smoke test with
`~/intel/oneapi/mkl/2026.2`.

**B3 — `rstsr-blis-ffi`** (→ 0.3.0): blis_x86_64, flame; link for `lapack`;
the `BLIS_INT_TYPE_SIZE` import moves into `dyload.rs`. Compile-only if no
BLIS is installed (plus the missing-library run).

**B4 — `rstsr-aocl-ffi`** (→ 0.5.0): blis, flame; links for `lapack`,
`lapacke`; `blis_types.rs` unchanged. Smoke test with `~/aocl/6.0.1`. The
largest crate: the measured target is ≈ 0.47 GB / 11 s for a cold debug
build under `dynamic-loading` with all modules (prototype).

**B5 — `rstsr-kml-ffi`** (→ 0.3.0): kblas, service; links for `blas`,
`lapack`. Then the transition cleanup of §4.

**B6 — `rstsr-accelerate-ffi`** (→ 0.2.0): regenerated on a Mac or by the
macOS `workflow_dispatch` job of D17; `cblas_errprn` is variadic (D7).
**4728 `#[cfg_attr(feature = "ilp64", link_name = "..$NEWLAPACK$ILP64")]`
pairs** select every LAPACK symbol by feature: the emitter's
conditional-`link_name` path (B0 review R2) is load-bearing here and must be
verified on this crate before it ships.

**B7 — skill, ADR, readmes** (may start after B0): `update-ffi-blas`
rewritten for the unified form with references for lapack, openblas, mkl,
aocl, blis, kml, accelerate; ADR in `rstsr-agents/adr/` (one generated file
per module, lazy per-symbol loading, non-generic cache, symlink convention,
what deviates from cudarc and why); the two one-line fixes (D21); the root
readme of rstsr-ffi with the profile guidance (D20).

## 4. Transition across the seven shared module directories

Thirty-five symlinks in four crates point into `rstsr-lapack-ffi`, so B0
would break openblas, blis, aocl and kml at once unless the transition is
shaped. **Default (left to B0, first item of §6): keep the legacy files for
the linkers.** During B1–B5 the lapack-ffi script still emits the five
legacy files for its five modules (through today's `dyload_main`, kept until
the cleanup) although lapack-ffi itself no longer references them; each
crate's batch replaces its five links by one and deletes its template
`mod.rs`. Consequences: B0's PR touches lapack-ffi only; the legacy emitter
is deleted, with the now-unreferenced legacy files, in B5's cleanup; until
then lapack-ffi 0.6.0 should not be published (release-plz's release PR is
held), or the legacy files are excluded from the package.

Alternative if the owner prefers no legacy emission: B0 also updates the
four linkers minimally (one link each, a `dyload.rs` block per shared
module, a transitional second feature `dynamic-loading` beside their old
`dynamic_loading`), and B1–B5 remove the transitional state per crate.

## 5. Gates for every batch

- **G1 regeneration**: `--check` exits 0 on the committed tree; running the
  generator twice changes nothing.
- **G2 compile matrix**: `cargo check` and `cargo clippy --all-targets` in
  link mode and under `dynamic-loading` with all module features, plus
  `ilp64` (and `lp64_as_int` where present); no new warnings.
- **G3 checkers**: the crate's existing checker or coverage audit
  (`check_lapack_bindings.py`; `nm -D` audits per the skill).
- **G4 runtime**: where the library is installed, one call per module
  through the lazy lookup and a `loaded_library_paths()` check (pattern:
  `prototype/smoke/`); a missing-library run shows today's panic text with
  the feature name updated — **both paths**: no library at all, and a library
  that loads but lacks the probe (the latter printed `Found libraries: []`
  in B0; `results/B0-review.md` R1).
- **G5 numbers**: cold debug builds, both modes, debuginfo off and on, with
  the scripts in `probe/` (`rstsr_ffi_build2.sh`), recorded next to the
  baseline and the prototype.
- **G6 docs**: readme (feature rename, profile guidance, Windows symlink
  note), changelog, provenance (bindgen version, upstream revision), bump.
- **G7 review**: the owner's go before merge and before any publish.

## 6. Left to B0 (implementation details, with defaults)

1. Transition strategy: default as §4. **Taken.**
2. Helper placement: **superseded by the owner's B0-review revision** — the
   loader is generated per module, helpers inlined (D8).
3. `MOD_NAME`, `LIB_NAME`, `LIB_NAME_SHOW`, `LIB_NAME_LINK`: stay public in
   both modes (default yes). **Taken.**
4. Probe timing: at the module's first lookup (default yes; today it is at
   the first wrapper call). **Taken.**
5. Panic texts: today's wording, with `dynamic_loading` →
   `dynamic-loading` inside the text. **Taken.**
6. Generated header comment and allow list: as in the prototype. **Taken.**
7. Whether the regeneration with the updated bindgen and the switch of form
   are two commits (default: two, for reviewability of bindgen's own diff).
   **Moot: bindgen 0.73.2 was already the registry latest, so no bindgen
   diff rides along.**

## 7. Follow-ups outside this task (recorded, not planned here)

- **rstsr**: bump the ffi versions and rename the `dynamic_loading`
  forwarders (facade `rstsr/Cargo.toml:89-96`, six device crates,
  `rstsr-tblis`, three device `build.rs` files,
  `rstsr-openblas/src/threading.rs`, docs) in one PR; optionally the two
  profile lines for the rstsr workspace. **`threading.rs` needs more than the
  rename** (B0 review R3): `flag_addr()` moves from
  `dyload_lib().__libraries.first()?.get(..)` to the loader's fallible
  `try_lookup_ptr(..)`.
- Runtime library path (set before first use; switch after first use) —
  additive, no breaking change needed (`DECISIONS.md` §8).
- Candidate rule unification (D9, agent's note).
- Other FFI repositories of the owner: migrate by the rewritten skill; hiprc
  is already in the cudarc style.

## 8. Risks

- **bindgen update**: its own output changes ride along with the style
  change — keep them in a separate commit (§6 item 7) and let the crate
  checkers judge them.
- **Windows checkouts**: the symlinks need `core.symlinks` (or Developer
  Mode); there is no Windows CI job; the readmes say so.
- **release-plz**: it opens a release PR after merges; hold it until a
  crate's batch (and, for lapack-ffi, the cleanup of §4) is complete.
- **Remaining disk cost**: 70–82 % of a `dynamic-loading` build is still
  incremental cache after the change; the readmes' profile guidance is part
  of the deliverable, not an optional extra.
- **`--all-features` is not a valid build** for openblas (quad + extended
  precision) and blis (flame + ilp64): the CI matrix lists features
  explicitly. Consequence in `clippy.yml` (B0 review R4): the job's first,
  workspace-wide step fails, so every later step of that job — the
  per-crate lapack-ffi steps included — is skipped until the step is made
  non-blocking or the job is split.
- **Emitter paths the pilot does not exercise** (`link_name`, conditional
  `link_name`, data-global accessors, block-level `#[cfg]`): compile-tested
  on a synthetic module only (`results/b0-review/emit_test/`); each batch
  that first meets one of them must check its generated code for it.

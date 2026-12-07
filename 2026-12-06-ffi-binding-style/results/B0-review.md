# B0 review — does the change alter behaviour, and is the substituted implementation's functionality retained?

Reviewed 2026-12-06, late evening, at the owner's request ("review that, if current
code change changes behaviors, and retains substituted implementation's
functionalities"). Object: branch `261206/unified-dyload-lapack`, commit `809626d`
against `ee7175b`. The substituted implementation is the **five-file legacy set per
module** (`mod.rs` template + `ffi_base.rs` + `ffi_extern.rs` + `dyload_struct.rs` +
`dyload_initializer.rs` + `dyload_compatible.rs`); main had no crate-level loader.

Nothing in rstsr-ffi was modified by this review; the findings below await the
owner's disposition (§7).

## 1. Method

- **Mechanical equivalence** (`results/b0-review/compare.py`, run against the
  base files and the new `mod.rs`): the bindgen type/const section, the 4330
  extern declarations, the 4330 dynamic-mode wrapper signatures, the 4330 lookup
  names against the old symbol table, and per module the candidate list, the probe
  symbol and the four public constants.
- **Runtime** on this machine (rustc 1.102.0-nightly): the no-library path and the
  condition-not-met path of the new loader, the release assembly of the link-mode
  wrappers, and the `missing_unsafe_on_extern` lint by edition.
- **Emitter paths B0 does not exercise** (`results/b0-review/emit_test/`): a
  synthetic module with aliased and `cfg_attr`-conditional `link_name`, `static
  mut` / `static` globals, `pub(crate)` items, a block-level `#[cfg]`, a
  function-pointer parameter, a variadic, a `token_extra`, and `keep_all=False`,
  emitted and compiled in six feature combinations plus clippy.
- **Downstream**: grep of rstsr `5231fe66` for the removed API.

## 2. Verdict

For `rstsr-lapack-ffi` itself the generated surface is equivalent to today's, and
every intended behaviour change is one that DECISIONS §7 lists. Three things are
**not** as recorded: one diagnostic regression (R1), one capability that the new
form cannot express although rstsr uses it today (R3), and a latent defect of the
emitter that would break `rstsr-accelerate-ffi` in B6 (R2). The CI addition is
ineffective as written (R4).

## 3. What is identical (verified)

| Item | Result |
|---|---|
| Types, consts, type aliases (old `ffi_base.rs` vs the bindgen part of `mod.rs`) | identical modulo whitespace, all five modules |
| Extern declarations (old `ffi_extern.rs` vs the nested link-mode blocks) | identical, 175 / 153 / 1332 / 2516 / 154 |
| Dynamic-mode wrappers (old `dyload_compatible.rs` vs the new wrappers) | identical signatures, all 4330 |
| Symbol names looked up (old `dyload_initializer.rs` vs `lookup("…")`) | identical sets; every wrapper looks up its own name |
| Candidates, probe symbol, `MOD_NAME`/`LIB_NAME`/`LIB_NAME_SHOW`/`LIB_NAME_LINK` | identical per module |
| No-library panic text | byte-identical to today's, feature name updated (run) |
| Candidate rule | every candidate that loads, first library defining a symbol wins, probe checked before the first lookup |
| Linking in link mode | no `#[link]` in either form; the link line is the caller's, as before |
| Link-mode call cost | each wrapper compiles to a single tail `jmp *symbol@GOTPCREL` (release asm), i.e. one jump per call |
| `libloading` name handling | 0.8.9 accepts both the old `b"name\0"` and the new `name.as_bytes()` (`util.rs::cstr_cow_from_bytes`) |
| `cargo doc --all-features` | no rustdoc warning |

## 4. Behaviour changes of `rstsr-lapack-ffi` 0.6.0 against 0.5.1

Intended (DECISIONS §7, all confirmed):

1. ~~Feature `dynamic_loading` → `dynamic-loading`, no alias.~~ **Withdrawn
   by the owner on 2026-12-07**: the feature keeps the name `dynamic_loading`
   (D11 revision); no forwarder or user break.
2. Link mode: `extern` fn items become `pub unsafe fn` wrappers — same names,
   parameters and call syntax; no longer coercible to `extern "C" fn` by name.
3. `cblas_xerbla` takes its named parameters in both modes (today's dynamic mode
   already did; the link-mode declaration keeps `...`).
4. `DyLoadLib`, `dyload_lib()`, `__libraries*` are gone; `loaded_library_paths()`
   is added; `lookup` is a new public safe function.
5. Loading is lazy: libraries open and the probe is checked at the module's
   **first lookup**, and each symbol resolves at its own first call, instead of
   every symbol of the module resolving at the first call of any function.
   A symbol missing from all loaded libraries still panics only when called.
6. A missing symbol panics with its name, module and loaded paths instead of
   `called Option::unwrap() on a None value`.
7. Tests: unit tests inside `mod.rs` → `tests/playground.rs` (lapacke's test is
   now gated, which repairs link-mode `cargo test`).

## 5. Findings

Severity: **must** = before the B0 PR is merged; **plan** = before the named batch.

### R1 — must: the probe failure reports `Found libraries: []`

[`blas/mod.rs:169–184`](../../../rstsr-ffi/rstsr-lapack-ffi/src/blas/mod.rs)
renders `found = loaded_library_paths()`, but `panic_condition_not_met()` is
called **inside** `LIBS.get_or_init`, where `LIBS.get()` is still `None`. Today's
template passes the loaded paths. Run (lapacke, only `libm.so.6` loads):

```
Condition: `LAPACKE_dsyevd` not found.
Found libraries: []
```

Today prints `["/lib/x86_64-linux-gnu/libm.so.6"]`; without it the last bullet
("sequence of libraries matters") cannot be acted on. The G4 run recorded in
`B0-lapack-ffi.md` covered the no-library and missing-symbol paths only.
Fix: `panic_condition_not_met(found: &[String])`, called with the local `libs`.

### R2 — must before B6, recommended now: the emitter drops `link_name` on functions

[`util_dyload.py:485`](../../../rstsr-ffi/util_dyload.py) scans the attributes
preceding the **identifier**, but tree-sitter attaches a function's attributes
to the `function_signature_item`; `dyload_fn_split` collects them into `symbols`,
which `_adapter` never reads. Consequence, shown by `emit_test`: for
`#[link_name = "\u{1}_extra_sym_"] pub fn extra_fn(..)` the wrapper looks up
`"extra_fn"` and the link-mode block declares `extra_fn` **without** the
attribute. Both modes then resolve the wrong symbol, silently. Data globals are
unaffected (`_accessor` scans the right node).

`rstsr-lapack-ffi` has no `link_name`, so B0 is clean; **`rstsr-accelerate-ffi`
has 4728 `#[cfg_attr(.., link_name = "..$NEWLAPACK$ILP64")]` pairs** — every
LAPACK symbol of B6 would resolve unmangled. Fix: use `dict_fn["symbols"]` in
`_adapter` (conditional pairs → `#[cfg(cond)] _p = lookup("sym");`, link-mode
block gets the `link_name` / `cfg_attr(link_name)` attributes back).

### R3 — plan (B1 + rstsr PR): a capability of the removed API is in use downstream

DECISIONS §7 closes with "Nothing in rstsr references any of these beyond the
feature name", from FACTS §4 ("No code in rstsr references `DyLoadLib`,
`dyload_lib`, `__libraries`…"). **Wrong at the same commit `5231fe66`:**
[`rstsr-openblas/src/threading.rs:70–80`](../../../rstsr/crates-device/rstsr-openblas/src/threading.rs)
calls `rstsr_openblas_ffi::cblas::dyload_lib()` and
`lib.__libraries.first()?.get::<*const c_int>(FLAG)` — a **fallible** lookup of a
symbol that is not in the binding table (`blas_is_num_threads_set_explicitly`,
the OpenBLAS #5806 pin guard). B0 is unaffected (rstsr does not depend on
`rstsr-lapack-ffi`); B1 removes the API this code is built on under
`dynamic_loading`, and the new form has no equivalent: `lookup_ptr` is exported
only for modules with data globals, searches every loaded library and **panics**
when the symbol is absent, where the guard needs "absent → no pin".

Proposal: a fallible primitive in every module's loader, e.g.
`pub fn try_lookup_ptr(name: &str) -> Option<*mut c_void>` (loads and probes
like `lookup`), with `lookup_ptr` as its panicking wrapper and both exported
unconditionally; `flag_addr()` becomes
`rstsr_openblas_ffi::cblas::try_lookup_ptr(FLAG).map(|p| p as usize)` ("first
library only" equals "any library" under openblas's first-wins rule). The
removed API also offered "load and validate without calling a BLAS function"
and "is this symbol present" (`lib.x.is_some()`); the same primitive restores
both. Errata recorded in FACTS §4 and DECISIONS §7; B1 and PLAN §7 updated.

### R4 — should: the new CI steps cannot run

[`clippy.yml:25–36`](../../../rstsr-ffi/.github/workflows/clippy.yml): the
job's first step, the workspace-wide `cargo clippy --all-targets --all-features`,
fails on this branch (`rstsr-openblas-ffi --all-features`: "Cannot enable both
quad and extended precision features", reproduced), so every later step in the
job is skipped — the two new lapack-ffi steps and the pre-existing accelerate
step. The added comment ("so the crate is covered regardless of the job above")
states the intent, not the behaviour. Fix: `continue-on-error: true` on the
workspace step (or split the job); whether main's job is red is the owner's
call, raised before as a side observation.

### R5 — should: the link-mode block is written without `unsafe`

[`util_dyload.py:584`](../../../rstsr-ffi/util_dyload.py) rewrites
`unsafe extern "C"` → `extern "C"` before parsing, and the templates emit the
nested block in that spelling. The legacy files use `unsafe extern "C"`, and
under edition 2024 the plain form is a hard error (`missing_unsafe_on_extern`,
verified with `--edition 2024`). The installed tree-sitter (0.24.2) parses
`unsafe extern "C" { .. }` as `foreign_mod_item` without the rewrite, which
also restores `unsafe extern "C" fn` in function-pointer parameter types (the
rewrite currently turns them into safe fn-pointer types; no crate in this
repository has such a parameter, so nothing changes today).

### R6 — minor

- Block-level `#[cfg]` is emitted twice on the first item of a gated block
  (the attribute is copied with the source text and again as `block_cfgs`);
  compiles, harmless.
- `dyload_main_unified(token, token_extra=None, module=None, loader=None)`:
  `module` is asserted and never used; its docstring still says it feeds
  `MOD_NAME`, which is `module_path!()` since the revision.
- D10 says the missing-symbol panic carries today's guidance text; it carries
  none — only the symbol, library, module and paths.
- Readme line 20 still says the library is found "when your program
  initializes"; loading is lazy since this change.
- `tests/playground.rs` prints `loaded_library_paths()` before the first call,
  so all four tests report `Loaded … library: []`.
- PLAN §2 / D15: the script prints the bindgen version — it does not.
- Drift job: `tree_sitter` / `tree_sitter_rust` are installed unpinned (a new
  release can change the parse and fail the job), `libclang` is not installed
  explicitly, and the vendored `header/` is rewritten from upstream but not
  compared (`git diff --exit-code rstsr-lapack-ffi/header` would close that).
- Package: `cargo package` ships the 25 legacy files beside the five `mod.rs`
  during the transition (8.6 MiB of new `mod.rs` beside the 5.6 MiB legacy
  set: 14.2 MiB total against 5.6 MiB on main; `lapacke/mod.rs` alone is
  5.2 MiB). Known and held (PLAN §4); an `exclude` for the legacy files would
  shrink it.
- Repaired in passing: main's `dyload_initializer.rs` files lacked the lint
  header that main's generator already emits (a pre-existing drift, caught by
  `--check`).

## 6. Standards (AGENTS.md of the pack; no CONTRIBUTING in rstsr-ffi)

- Hard, low: comment blocks longer than the four lines the rule allows — the
  six-line "unified single-file module" comment ×5 and the six-line table
  comment in `perform_bindgen.py`, plus the new twelve-line section banner at
  `util_dyload.py:413` (the unified-emission region). Both files already carry
  long blocks (the base `perform_bindgen.py` has a thirteen-line one, the base
  `util_dyload.py` a seven-line one), so this follows the files, not the rule.
- Judgement (Duplicated Code): the five identical eight-line blocks in
  `perform_bindgen.py` (the six-line comment plus the `dyload_main_unified`
  call) want a `write_module(dir_relative)` helper.
- Judgement (Speculative Generality): `keep_all` and the `@RULE@` / `@BREAK@`
  tokens have no user until B1 — planned there, and the table comment says so.
- Met: branch name, `<crate>:` subject, trailers, English, no auto-commit;
  generated files over 1 MB are inherent to the crate and decided (D3).

## 7. Proposed disposition (owner's call)

- Into the amended B0 commit: R1; R2 and R5 (the emitter is the pilot's
  deliverable and B6 would otherwise regenerate against a known-bad path);
  R4; the `module` parameter, the duplicate `#[cfg]`, the readme sentence, the
  test print order and the bindgen-version print of R6.
- B1 (with its gate): R3's `try_lookup_ptr` and the rstsr port of `flag_addr()`.
- Owner's wording wanted: whether the missing-symbol panic should carry the
  guidance bullets (D10), and whether to pin tree-sitter in the drift job.

Per axis: Standards — 3 findings, worst = the five duplicated blocks; Spec —
R1–R6, worst = R1 (merged as is, a wrong diagnostic ships) and R3 (B1 as planned
breaks `rstsr-openblas` under `dynamic_loading`).

## 8. Re-verification (2026-12-07)

Every finding and every "verified" claim of §3–§4 was re-checked from the
committed branch and the base commit; the compare script and the synthetic
emitter module were rebuilt from the copies in `b0-review/`.

Confirmed unchanged:

- **R1** — re-ran the probe-failure path (lapacke with only `libm` loaded):
  `Condition: \`LAPACKE_dsyevd\` not found.` / `Found libraries: []`. Code: the
  panic is called at `libs()` inside `LIBS.get_or_init`, and the template
  renders `found = loaded_library_paths()` (`LIBS.get()`, still `None`); the
  legacy template passes `&lib.__libraries_path`.
- **R2** — regenerated the synthetic module: no `extra_sym_` / `dgemm64_`
  string anywhere in the output, `lookup("extra_fn")` / `lookup("dgemm_")`
  unconditional, link-mode blocks without the attributes, while the static's
  `#[link_name]` and `lookup_ptr("flag_")` are correct. `_adapter` still scans
  `_preceding_attrs(dict_fn["identifier"])`; `dyload_fn_split` still returns
  `symbols` that `_adapter` ignores.
- **R3** — rstsr is unchanged at `5231fe66`; `threading.rs:74,76` is still the
  only use of `dyload_lib`/`__libraries` in the workspace. The base cblas and
  blas OpenBLAS modules `break` after the first candidate that loads, so the
  proposed all-library `try_lookup_ptr` is equivalent to today's
  `__libraries.first()` lookup.
- **R4** — `cargo check -p rstsr-openblas-ffi --all-features` still exits 101
  on the `compile_error!` (present at base `lib.rs:19`); the two added
  lapack-ffi clippy steps pass when run (exit 0 each), i.e. they are written
  correctly and only skipped because the first step fails.
- **R5** — edition 2024 rejects the plain block ("extern blocks must be
  unsafe"), edition 2021 accepts it; tree-sitter 0.24.2 parses
  `unsafe extern "C"` with the attribute and no `ERROR` node. The generated
  crate contains 175 plain `extern "C" {` blocks and zero `unsafe` ones.
- **R6** — readme line 20, the four tests' pre-load `[]` print, the
  missing-symbol text (no guidance bullets; D10 says "with today's guidance
  text"), the three `print()` calls (none prints the bindgen version), the
  drift job's unpinned `tree_sitter`/`tree_sitter_rust`, missing `libclang`
  and missing header diff, the duplicated block-level `#[cfg]`, and the unused
  `module` parameter (docstring still mentions `MOD_NAME`).
- §3/§4 — compare.py still reports all checks green except the intended
  `cblas_xerbla` variadic signature; the no-library panic text matches the
  legacy template (1099 characters, identical after whitespace normalization
  and the feature rename); no `#[link]` anywhere; the legacy files differ from
  base only in `dyload_initializer.rs` (+7 lint lines) and the replaced
  `mod.rs`; `libloading` 0.8.9 still routes symbol names through
  `cstr_cow_from_bytes`; `cargo doc --all-features` exits 0 with only a
  workspace-manifest warning; the link-mode release wrapper is still a single
  `jmpq *ddot_@GOTPCREL(%rip)`; base link-mode `cargo test --features lapacke`
  fails with `E0425: cannot find function \`dyload_lib\`` while the branch
  compiles it (the §4 item 7 repair is real).

Corrected in place after the re-check (neither changes a verdict):

- R6 package sizes: 8.6 MiB new + 5.6 MiB legacy = 14.2 MiB, against 5.6 MiB
  on main (the earlier "14.5 MB / 5.7 MB" was the same figure in different
  units and rounded); `lapacke/mod.rs` is 5.2 MiB.
- Standards comment lengths: the table comment is six lines (not five) and the
  new `util_dyload.py` block is the twelve-line section banner at line 413
  (not "thirteen lines above the unified emitter"); the base files' long
  blocks are a thirteen-line one in `perform_bindgen.py` and a seven-line one
  in `util_dyload.py`.
- Standards duplicated block: eight lines (six-line comment plus the two-line
  call), not nine.

## 9. Fix round (2026-12-07, committed as `5ea65a6`)

The owner asked for R1, R2 and R4–R6 as a new commit on
`261206/unified-dyload-lapack` (not an amend of `809626d`), R3 in a separate
commit afterwards, and then authorized the commit explicitly. The changes are
in `rstsr-ffi` commit `5ea65a6`: 10 files on top of `809626d`, not pushed.

- **R1 — fixed.** `libs()` collects the loaded paths from the local `libs` and
  passes them: `panic_condition_not_met(found: &[&str])`. Reproduction
  (lapacke with only `libm` loaded): `Found libraries:
  ["/lib/x86_64-linux-gnu/libm.so.6"]` (was `[]`).
- **R2 — fixed**, with two corrections to the proposed fix:
  - the re-emitted `link_name` / `cfg_attr(link_name)` attributes belong on the
    declaration **inside** the nested extern block. On the foreign module
    itself rustc accepts them only with an `unused_attributes` warning ("will
    become a hard error") and they have no effect.
  - conditional lookups are cfg-gated *block statements*
    (`#[cfg(cond)] { _p = lookup("sym"); }`); the `#[cfg] _p = ..;` form is
    E0658 (attributes on expressions). A `#[cfg(not(any(conds)))]` fallback
    looks up the identifier when no conditional matches (link-mode default;
    accelerates' pairs are exhaustive, a single `cfg_attr` is not).
    The synthetic module compiles (check + clippy `-D warnings`) in six
    feature combinations; dynamic mode looks up `extra_sym_`, `dgemm64_` and
    `dgemm_` as intended, and the static's `lookup_ptr("flag_")` stays right.
- **R3 — emitter half in `be64e6d`** (see §10); the rstsr port stays with B1.
- **R4 — fixed.** `continue-on-error: true` on the workspace-wide clippy step
  in both `clippy` and `test-macos` (the macOS job had the same skipped-steps
  defect: accelerate's four test steps never ran). The per-crate steps and the
  accelerate tests now run.
- **R5 — fixed.** The `unsafe extern "C"` rewrite is gone; both templates emit
  `unsafe extern "C" {`. Consequence for the record: the bindgen fn-pointer
  aliases now read `Option<unsafe extern "C" fn>`, whereas the legacy
  `ffi_base.rs` (and `809626d`) had `Option<extern "C" fn>` — the review's
  "no crate has such a parameter" was wrong: lapack and lapacke have six each
  (`LAPACK_*_SELECT*`, used by the `?gees`/`?geevx`-style wrappers).
  `Some(safe_cb)` still coerces; a stored `Option<extern "C" fn>` value does
  not. Kept (breaking changes allowed for 0.x, no in-tree user) but flagged as
  the one deliberate API change of the round; a one-line
  `unsafe extern "C" fn` -> `extern "C" fn` post-pass would restore the
  legacy spelling if the owner prefers strict parity.
- **R6 — fixed** except the held package size:
  - the first item of a gated block no longer re-adds `block_cfgs` (the copied
    prefix already carries the attribute);
  - `module` parameter removed from `dyload_main_unified` (docstring included;
    five call sites updated);
  - the missing-symbol panic carries guidance bullets (version/distribution,
    env vars and first-wins, disable the feature) plus the loaded paths;
  - readme line 20 says the library is found on the first call of a module;
  - the tests print `loaded_library_paths()` after the first call (cblas and
    lapack report `["libblas.so", "liblapack.so"]` / `["liblapack.so"]`);
  - the script prints the bindgen version (`bindgen 0.73.2`);
  - the drift job pins `tree_sitter==0.26.0` / `tree_sitter_rust==0.24.2`,
    installs `libclang-dev` and adds
    `git diff --exit-code -- rstsr-lapack-ffi/header`;
  - held: the transition layout still ships the 25 legacy files (PLAN §4);
  - not addressed (Standards, not R6): the long comment blocks and the five
    duplicated eight-line blocks in `perform_bindgen.py`.

Verification after regeneration:

- `perform_bindgen.py --check` -> `all bindings up to date`; the vendored
  header does not differ; the 25 legacy files are byte-identical (only the
  five `mod.rs` plus the non-generated files changed).
- clippy `-D warnings`, default and `--all-features` -> exit 0 (the only
  warning is the pre-existing workspace-manifest one).
- link mode `cargo test --no-run` (default, `--features lapacke`) -> exit 0
  (the base E0425 on lapacke stays repaired); `cargo doc --all-features` ->
  exit 0.
- dynamic mode: cblas and lapack pass; blas still panics on `ddotsub_` because
  this machine's `libblas.so` is OpenBLAS (netlib-only symbol; the base test
  panics at the same call — B0 §G4).
- compare.py: all checks green (extern declarations, wrapper signatures,
  lookup names, candidates, probes, consts) except the known `cblas_xerbla`
  variadic item and the fn-pointer alias spelling above.
- diff categories: 4330 extern blocks gain `unsafe ` (plus the alias reflow
  that rustfmt causes in lapack/lapacke); everything else is the panic and
  template change described above.

## 10. R3, emitter half (2026-12-07, committed as `be64e6d`)

The unified loader now exposes the fallible primitive R3 needs:

- `pub fn try_lookup_ptr(name: &str) -> Option<*mut c_void>` loads and probes
  through `libs()` and returns `None` when no loaded library defines the name
  (no panic), plus `lookup_ptr` as its panicking wrapper. Both are re-exported
  from every module, including modules without data globals; `lookup` stays
  conditional on the module having functions.
- `libloading`'s pointer-typed `Symbol` yields the symbol address on deref
  (`*sym`), which is what the old `flag_addr` already relied on; the wrapper
  keeps the current panic text for statics.
- The cblas playground asserts the present/absent behaviour:
  `try_lookup_ptr("cblas_ddot").is_some()` and an absent name is `None`.

Gates: `perform_bindgen.py --check`, clippy default and all-features, the
cblas playground, `cargo fmt --check`, and the synthetic emitter matrix (six
feature combinations, clippy in both modes) are all green.

Not in this commit: the rstsr `flag_addr()` port. `rstsr-openblas-ffi` still
uses the legacy five-file form, whose loader has no `try_lookup_ptr`, so the
port cannot compile until B1 unifies that crate (as §7 proposed). The rstsr
change is then `try_lookup_ptr(FLAG.to_str().ok()?)` -> `p as usize`, replacing
the `dyload_lib()` / `__libraries` access. A transitional hand-written shim in
the legacy crate would allow the port now, at the cost of a second path change
at B1.

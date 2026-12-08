# Review of B2–B6 — rstsr-ffi `261207/unified-dyload-rest`, `fe71fb9`..`a2105fb`

Reviewed 2026-12-07 (second pass, agent) against `DECISIONS.md` and
`PLAN.md`, with `a0a359c` (B1) as the base of comparison. Scope as requested:
file structure, generators and loaders, CI, docs — not the FFI declarations
themselves. Evidence scripts and their outputs: `results/b2-b6-review/`.

## 1. Verdict

The **structure is right and is preserved mechanically**: every module of the
five crates has the three-file form, the public API surface is identical to
the base (§2), the seven shared-module symlinks resolve, and D1's driver is
achieved (§5: the largest build drops from 3.26 GB / 83 s to 0.49 GB / 11 s).

The **behind-the-API part is not ready to push**: the migration changed the
loading behaviour of 9 of the 20 modules although D9 says it must not, and
one of those changes is a real defect (M1); the only runtime tests of two
crates were deleted instead of moved (M2); and B6's "regenerate on macOS"
requirement is unmet with no CI job to do it (M6). Nothing is pushed, so all
of it is fixable on this branch. Four points need the owner's word (§6).

## 2. Verified as preserved

- **API surface** (`compare_surface.py`, `compare_surface.out`): for each of
  the 20 modules the old `ffi_base.rs` + `ffi_extern.rs` and the new
  `ffi_content.rs` agree — function names (313 / 303 / 2258 / 2564 / 44 for
  MKL; 2933, 4951, 1332 for BLIS; 5252, 15237, 1332, 2516 for AOCL; 175,
  1332, 217, 34 for KML; 151, 159, 2054, 2 for Accelerate), every data global
  has an accessor with the same mutability and type (67 in BLIS/AOCL), the
  MKL aliases are all present, the variadic declarations keep `...` only in
  the link-mode nested block (D7), and the non-function items differ only by
  the loader imports and — for BLIS — two items bindgen 0.73.2 newly emits
  (`__BindgenBitfieldUnit`, `__uint64_t`; the old stamp was 0.71.1).
- **Conditional `link_name` at runtime** (D4, the B0 review's R2): exercised
  under `dynamic_loading` on Linux with stub libraries
  (`accelerate_stub/run.sh`): the LP64 build resolves `dgesv$NEWLAPACK`
  (stub returns 42) and the ILP64 build `dgesv$NEWLAPACK$ILP64` (43). This
  closes the "must be verified on this crate" item of PLAN B6 for the
  adapter path; it does not need a Mac.
- **Structure**: 7 symlinks (5 new + 2 from B1), all resolving, target
  `../../../rstsr-lapack-ffi/src/<module>/ffi_content.rs`; no stray file in
  any module directory; all 29 `mod.rs` are byte-identical (the glue is
  pure: `dyload_mod_rs()` takes no parameter).
- **Symbol names**: `nm_audit.py` — the lookup names are the old sets; the
  names absent from the installed libraries (AOCL `bla_*` inlines, TLS
  globals, some `*gbrfsx*`; MKL `LAPACKE_cgedmd*`) were absent before too.
- **Gates**: `--check` green for lapack, openblas, blis, aocl, mkl, kml;
  `cargo fmt --all -- --check`; the clippy matrix; and the 24 feature
  combinations CI does not build (`feature_matrix.sh`) — all green except
  the pre-existing KML lint of M7.

## 3. Findings

### Must fix

**M1 — Accelerate probes name the legacy symbols, not the bound ones
(`2a3e112`).** `LOADER_BY_MODULE` uses the C identifiers `dgemm_`,
`cblas_dgemm`, `dgesv_`; the modules look up `dgemm$NEWLAPACK`,
`cblas_dgemm$NEWLAPACK`, `dgesv$NEWLAPACK` (`$…$ILP64` under `ilp64`). The
old `check_lib_loaded` checked the real symbol (`lib.dgesv_.is_some()` on a
field initialised from the `link_name`). Consequences, reproduced with stubs
(`accelerate_stub/`):

- a library exporting only the new interface is **rejected** ("condition
  unfulfilled: `dgesv_` not found") although every bound symbol exists;
- a library with none of the bound symbols **passes the probe**, and the
  failure moves to the first call;
- under `ilp64` the probe is an LP64-only name.

It most likely works on today's macOS only because the framework still
exports the deprecated pre-13.3 names — the probe then proves the wrong
thing. Fix: the probe must be the looked-up symbol, feature-conditional
(`dgesv$NEWLAPACK` / `dgesv$NEWLAPACK$ILP64`); the table needs a
feature-conditional probe, or the emitter should derive the probe of a
wrapper from its `lookup("…")` names. `thread_api` is the only module whose
probe is right.

**M2 — the runtime tests were deleted, not moved (D8, PLAN §1, gate G4).**
D8: "Playground tests live in `tests/playground.rs`". MKL had four in-module
playground tests and Accelerate four (`dynamic_loading`, macOS); they went
with the old `mod.rs` and no `tests/playground.rs` was written. Tests that
run under `dynamic_loading` now: Accelerate 0, BLIS 0, AOCL 0, KML 0, MKL 1
(a readme doctest); lapack-ffi 2 and openblas 3 keep their playgrounds. The CI job `test-macos` therefore runs **zero tests** in
its two steps "test (dynamic loading, LP64/ILP64)" — green, vacuous; before
B6 they ran the four Accelerate playgrounds, the only runtime exercise of
this crate's `dynamic_loading` path anywhere. The B2–B6 smoke tests were
temporary files. Fix: `tests/playground.rs` for all five crates (one call
per module through the lazy lookup plus `loaded_library_paths()`), gated on
the platform where the library exists; Accelerate's can use the stub of
`accelerate_stub/` on Linux in addition to the framework on macOS.

**M3 — KML no longer reads `RSTSR_DYLOAD_KML` (`b295f80`).** Three of the
four old KML modules read `RSTSR_DYLOAD_<module>`, then `RSTSR_DYLOAD_KML`,
then `RSTSR_DYLOAD`; the readme still says "please set … `RSTSR_DYLOAD_KML`"
(line 22). The generated loader has the two fixed names only. Reproduced:
with `RSTSR_DYLOAD_KML=/nonexistent/kml/libkml.so` the candidates are
`libklapack_full.so`, `libkblas.so` only. Fix: an `env` list in the loader
table (restore for blas/lapack/kblas, add it to service for consistency).

**M4 — the probe checks of five modules were reduced to one symbol, and the
AOCL hint is gone (D9, D10).** `compare_loaders.py` (the mechanical D9 gate; output
`compare_loaders.out`):

| module | old check | new probe |
|---|---|---|
| blis `blis_x86_64`, aocl `blis` | `bli_thread_set_num_threads` ∧ `dgemm_` ∧ `cblas_dgemm` | `bli_thread_set_num_threads` |
| aocl `flame` | `FLA_Check_num_threads` ∧ `dsyevd_` | `FLA_Check_num_threads` |
| kml `lapack` | `dsyevd_` ∧ `dsygvd_` | `dsyevd_` |
| kml `kblas` | `BlasSetNumThreads` ∧ `cblas_dgemm` | `cblas_dgemm` |
| accelerate `blas`/`cblas`/`lapack` | M1 | M1 |

D9: "the probe check and the panic messages of today follow". D8 says "the
probe symbol" (singular) — the decisions contradict each other and the
implementation took D8. The weakening matters where the compound check told
the user which library to load: KML `lapack`'s `dsygvd_` separated
`klapack_full` from KML's partial `klapack`; now a wrong library passes the
probe and fails later, one symbol at a time (reproduced with a probe-only
BLIS stub: the load succeeds, `dgemm_` is simply absent). D10 ("today's
guidance text (hand-written per module)") is also unmet: AOCL `lapack` and
`lapacke` lost the `libaoclutils.so` bullet that v0.4.0 added deliberately
(its changelog records it). The readmes describe the single probe as an
enhancement; that is a decision for the owner (§6.1). Proposed: `probes`
(list, all must resolve) and `hints` (extra bullets) in the table.

**M5 — MKL lost the `std::env::home_dir()` fallback (`1d4cbba`).** The old
crate-level `get_lib_candidates` pushed `$HOME/intel/oneapi/mkl/latest/lib`
and `$HOME/miniconda3/lib` twice: once from `env::var("HOME")`, once from
`env::home_dir()`. The second block was dropped. It was the live one where
`HOME` is unset — Windows (`USERPROFILE`; so the four `$HOME\…` candidates
are now dead there) and Linux processes without `HOME` (getpwuid fallback).
Reproduced: with `HOME` unset and no `LD_LIBRARY_PATH`, MKL is not found and
no home-based candidate is listed; with `HOME` set it loads from
`$HOME/intel/oneapi/mkl/latest/lib/libmkl_rt.so`. Fix: restore
`std::env::home_dir()` beside the `HOME` branch.

**M6 — Accelerate was not regenerated, and nothing can regenerate it in CI
(PLAN B6, D15, D16, D17).** The four `ffi_content.rs` were converted from
the previous declarations on Linux; the rewritten generator has never run;
D17's "`workflow_dispatch` job on a macOS runner that regenerates
`rstsr-accelerate-ffi` and uploads the result" does not exist (`clippy.yml`
has no `workflow_dispatch` trigger at all). Two further D15 deviations in
`2a3e112`: the generator's `finalize` now **strips bindgen's stamp** (the
other crates keep it; D15: "bindgen's own stamp stays in the output") — it
was bent to match the hand-made files instead of the other way round — and
the readme says "The bindings are generated, not written by hand" without
the caveat. Fix: add the dispatch job (or regenerate on a Mac) before
merge, drop the stamp-stripping line, and let the regeneration produce the
committed files.

**M7 — the CI matrix is not D17's (D17, gate G2).** D17: "`cargo check` and
`cargo clippy` in link mode and under `dynamic_loading` with all module
features, plus `ilp64`". `a2105fb` adds `default` and `--all-features` per
crate. Not built in CI: link mode with the non-default modules (MKL
`lapacke`, AOCL `flame`/`lapacke`, BLIS `flame`), `dynamic_loading` without
`ilp64`, `lp64_as_int`, and `--no-default-features`. I ran those 24
combinations (`feature_matrix.out`): all pass except one **pre-existing**
lint — `rstsr-kml-ffi` without `kblas` fails `-D warnings` on three unused
imports in the hand-written `src/kml_types.rs` (`core::ffi::*`, `half::f16`,
`num::complex::Complex`); a `#[cfg(feature = "kblas")]` fixes it. Fix the
matrix with explicit feature lists per crate (D17's wording allows that),
which is also the honest replacement for the `cfg(clippy)` /
`continue-on-error` workarounds around `--all-features`.

### Should fix

**S1 — the legacy emitter is dead code now (`util_dyload.py`, PLAN §2/§4).**
No caller of `dyload_main`, `DYLOAD_MOD_TEMPLATE`, `_symbol_lookup`,
`dyload_parse_file`, `dyload_remove_extern`, `dyload_get_ffi_fn`; the
second definitions of `_LINK_NAME*` shadow the first. ≈320 of 889 lines.
The comment block above `FEATURE_DYLOAD` is stale twice over (it describes
the bindings living in `mod.rs`, and says `dyload_main` "still emits the
five legacy files that the sibling crates' symlinks point into"), and so is
the module docstring. `.gitignore` still lists `mod_template.rs` and
`ffi_base_template.rs`. PLAN §4: "the legacy emitter is deleted, with the
now-unreferenced legacy files, in B5's cleanup" — the files went
(`a2105fb`), the emitter did not.

**S2 — decision numbers in a code comment.** `util_dyload.py:418`: "decisions
D3–D7 of the 2026-12-06 binding-style grill" — against the standing rule
(from B1, not from these commits, but in the file `fe71fb9` touched).

**S3 — lint suppressions and provenance.** `870512a` adds three crate-level
allows to BLIS `src/lib.rs`: `clippy::manual_div_ceil` (32 hits) and
`clippy::ptr_offset_with_cast` (4) come from the `__BindgenBitfieldUnit`
struct bindgen 0.73.2 newly emits; `improper_ctypes` fires in **no** mode
(eight feature sets tried with the line removed) — remove it. The two real
ones belong in the generated file's allow list (`_ALLOW`), where every
other lint of generated code lives, not in a hand-written file. BLIS and
KML were regenerated with bindgen 0.73.2 (stamps were 0.71.1) but their
changelogs do not record it (D15 "recorded in each crate's provenance"),
and the bindgen diff rides inside the 360k-line form-switch commit instead
of its own (PLAN §6 item 7, §8).

**S4 — seven copies of the generator scaffolding.** `write_module`,
`write_shared`, the `--check` block and the install block are copy-pasted
per crate: BLIS/AOCL share one `write_*` pair, AOCL/KML a byte-identical
33-line `--check`; BLIS's `--check` is a hard-coded `lapack` variant; MKL
and Accelerate have their own; lapack/openblas theirs. D14 makes
`util_dyload.py` the unified emitter — the file handling belongs there
too (`emit_module`, `check`, `install`), so a `--check` fix lands once.

**S5 — emitter warts** (all in `util_dyload.py`, generated into every
crate):

- `candidates.extend(vec![]);` under "// other candidates configuration" in
  17 of the 29 loaders — every module with `variants=[]`.
- `LIB_NAME_LINK` does not imply a candidate: AOCL and KML pass
  `format!("{DLL_PREFIX}{LIB_NAME_LINK}{DLL_SUFFIX}")` back through
  `extra_candidates` as raw Rust, MKL its whole 28-line builder (five
  copies). A `plain=[…]` table field would make these data, not code.
- An always-false arm `#[cfg(not(any(feature = "ilp64",
  not(feature = "ilp64"))))]` in 2364 Accelerate wrappers (the fallback
  for a non-exhaustive `cfg_attr(link_name)` set, emitted when the set is
  exhaustive).
- The error-string literal is broken over a real newline in all 29 loaders
  (rustfmt's reflow; value unchanged, source ugly — known since B0).
- `FEATURE_DYLOAD` is used by the adapters but the two templates hard-code
  `feature = "dynamic_loading"`.
- The loader header says the bindings "are crate-independent and shared with
  the sibling crates" in the 22 modules that are not shared.

**S6 — D20 is half done.** `incremental = false` was added to the profile
blocks of MKL, AOCL, KML, Accelerate and the root readme without the
measured effect and without the note that the crate's own `Cargo.toml`
profile never reaches a consumer (lapack, openblas and BLIS have both).
Measured for the new form with debuginfo: the incremental cache is 57 %
(MKL) to 86 % (AOCL + flame + lapacke) of a `dynamic_loading` build, and
`incremental = false` removes 46–70 % of the directory (§5).

**S7 — `--check` blind spots (D16).** It iterates the generated files, so a
stray or stale file in `src/<module>/` is not flagged (only the non-check
run deletes it); `loader.rs` of a shared module is not checked for being a
symlink (only `mod.rs` is). `rstsr-mkl-ffi/scripts/gen_types.py` is a
generator without `--check`; its output is hand-merged into
`src/mkl_types.rs`, whose bindgen part therefore has no drift gate. The
Accelerate script asserts the bindgen version (pre-existing; D15 says the
pin lives "in the workflow file only" — with no workflow job for this crate
the assert is the only protection, see §4).

**S8 — gate G5 was not run for B2–B6.** The batch reports recorded no
numbers although D1's driver is the disk size and G5 requires them. Now
measured (§5, `g5-numbers.log`).

**S9 — order against B7, and D19.** B7 is pending, and the skill
`update-ffi-blas` references for MKL and AOCL still instruct
`python gen_blas.py …` — scripts these commits delete; merging before B7
breaks the skill. D19 says "one branch per crate"; B2–B6 are seven commits
on one branch (the per-crate commits make a split mechanical if wanted).

### Nits

- N1 `rstsr-accelerate-ffi/scripts/perform_bindgen.py:6` points at
  `../../header/PROVENANCE.md`; the file is at `../header/PROVENANCE.md`.
- N2 the six Linux generators require cwd = `scripts/` (`sys.path.append("../..")`
  and `os.getcwd()`); the Accelerate one resolves from `__file__` — the
  robust form.
- N3 `gen_types.py` imports `util_dyload` without using it; the new MKL
  script duplicates its `mkl_types_rstsr.h` step (an improvement: no
  run-order dependency — keep one copy).
- N4 the old panic wording "Condition: functions `dsyevd_` must be present
  in the library." became "Condition: `dsyevd_` not found." (D9 again).
- N5 `rstsr-blis-ffi/scripts/tmp/` and the other `scripts/tmp` directories
  stay behind after a run (ignored; harmless).

## 4. The decisions themselves

- **D8's three-file form is sound.** `ffi_content.rs` is the only thing that
  must be shared, and it is; the glue is parameter-free; a consumer's loader
  facts stay its own. Evidence: 29 identical `mod.rs`, 7 resolving links,
  no crate-specific token in any `ffi_content.rs`.
- **D8 "the probe symbol" / "the panic texts … from a per-module table"
  versus D9 "the probe check … of today follow" and D10 "today's guidance
  text (hand-written per module)".** These cannot all hold; the table as
  decided has one `probe: &str`, two fixed environment names and no slot for
  guidance. M1, M3, M4 are the consequences. The decision to make (§6.1):
  either keep today's behaviour — then D8's table needs `probes`, `env`,
  `hints` — or accept the simpler loader — then D9/D10 should say so and
  M1 must still be fixed (a probe must name a looked-up symbol).
- **D9 is fine as a rule but had no gate.** "The candidate rule is not
  changed" was checked by reading; `compare_loaders.py` makes it mechanical
  (old hand-written module → new `loader.rs`: env names, candidates, probe
  through the link names, keep-all) and finds all of M1/M3/M4 in a second.
  It cannot see a dropped fallback such as M5; that one is by eye. Recommend
  adding it to §5.
- **D15 (pin in the workflow only; stamp stays).** Coherent for the six
  Linux crates. For Accelerate it leaves nothing: no drift job, so the
  script's own assert is the de-facto pin, and the stamp was then removed to
  match a hand conversion. Either add D17's dispatch job and follow D15
  literally, or exempt macOS-only crates explicitly (pin in script allowed).
  As written it is neither.
- **D16/D17 for a crate CI cannot regenerate.** D17's dispatch job is the
  missing piece; without it D16 is unverifiable for Accelerate, which is how
  M1 and the stamp got through. The stub trick of `accelerate_stub/` shows
  the runtime half does not need macOS — CI can run it on Linux.
- **D17's matrix wording is right, its implementation is a shortcut**
  (M7). `--all-features` is not a build for two crates, which forced the
  `cfg(clippy)` and `continue-on-error` workarounds; explicit feature lists
  per crate remove the need for both.
- **D20** is sound; four readmes and the root lack the second half (S6).
- **D19** (one branch per crate) was not followed; owner's call, since B0+B1
  were bundled the same way by the owner's own steer.
- **D3, D12, D13, D8, D11 are a palimpsest**: the original text plus one or
  two dated revisions each. A reader must know that D3's "one generated file
  `mod.rs`" is no longer the form. A short "effective decisions" section at
  the top, stating the three-file form and the feature name once, would end
  that; the history can stay below.
- **D14** said "`dyload_main` becomes the unified emitter"; what happened is
  new functions beside a now-dead old one (S1). Fine, but finish it.

## 5. G5 numbers — cold debug builds, old form → new form

`probe/rstsr_ffi_build2.sh`, toolchain pinned by the repository (nightly
1.102), fresh target dir per build, `dynamic_loading`; "off/on" = debuginfo
off / on (the consumer's default). Old: `probe/README.md`; new:
`g5-numbers.log`. Target dir = incremental cache + dependencies.

| crate (features) | build s, off / on | crate rlib MB, off / on | target dir MB, off / on |
|---|---|---|---|
| mkl (default) | 6.3 / 7.8 → **3.3 / 3.6** | 54.9 / 179.2 → **4.1 / 10.3** | 306 / 684 → **91 / 107** |
| blis (default) | 7.7 → **1.7 / 1.9** | 61.5 → **5.4 / 12.9** | 353 → **81 / 96** |
| blis (+ flame) | — → **3.3 / 3.7** | — → **11.1 / 26.2** | — → **163 / 194** |
| kml (default) | 4.4 → **3.0 / 2.9** | 33.0 → **2.7 / 6.8** | 192 → **66 / 78** |
| aocl (default) | 12.3 / 14.0 → **2.5 / 2.8** | 71.4 / 230.5 → **7.9 / 18.4** | 448 / 931 → **119 / 140** |
| aocl (+ flame, lapacke) | 64.3 / 82.8 → **9.6 / 10.7** | 241.8 / 762.0 → **28.7 / 66.6** | 1689 / 3262 → **416 / 493** |
| accelerate (default) | — → **1.1 / 1.1** | — → **3.4 / 8.8** | — → **43 / 54** |

The largest build: 3.26 GB → 0.49 GB (6.6×) and 83 s → 11 s (7.7×) with
debuginfo; 1.69 GB → 0.42 GB and 64 s → 9.6 s without. Link mode (D4's
accepted price): aocl + flame + lapacke builds in 5.7 s / 6.0 s, rlib 13.0 /
32.5 MB, target dir 258 / 297 MB. With the readme guidance
(`incremental = false`, debuginfo on): aocl + flame + lapacke 493 → 149 MB
(−70 %), MKL 107 → 58 MB (−46 %); builds get slightly faster (10.7 →
8.6 s, 3.6 → 3.2 s).

## 6. What needs the owner's word

1. **Probes and guidance (M1, M4):** keep today's compound checks and the
   AOCL hint (table gets `probes` and `hints`; D8 amended), or accept the
   single probe (D9/D10 amended)? M1 is a defect either way.
2. **Accelerate (M6, D15/D17):** add the `workflow_dispatch` regeneration
   job and regenerate before merge, or exempt the crate from D15 and accept
   the converted files until a Mac is at hand?
3. **Branches (S9, D19):** one PR with the seven commits plus fixes, or
   split per crate before pushing? B7 before merge?
4. **CI matrix (M7, D17):** explicit feature lists per crate (my
   recommendation) or keep `default` + `--all-features`?

Everything else (M2, M3, M5, S1–S8, nits) is within the decisions and can be
fixed on this branch as follow-up commits on the owner's go. No commit was
made in `rstsr-ffi` for this review.

## 7. Priority table (re-review, 2026-12-07)

Priority: **P0** = blocks merge (defect, or loss of the only safety net, or the
D16 reproducibility criterion unmet); **P1** = land in the same PR; **P2** =
same PR if cheap, otherwise the cleanup after it; **P3** = cosmetic or
already closed. "Gate" = whether the item must be closed before the branch is
pushed.

| # | P | Item | Impact / why this rank | Fix size | Gate | Owner |
|---|---|---|---|---|---|---|
| M1 | P0 | Accelerate probes are the legacy identifiers | The only functional defect of the migration: new-interface-only libraries are rejected, libraries without the bound symbols are accepted, the `ilp64` probe is an LP64 name. Invisible to CI because of M2a. | low (table/emitter cfg-aware probe; 3 modules) | yes | probe decision |
| M2a | P0 | Accelerate `dynamic_loading` tests | The two macOS dynamic steps went from 4 tests to 0 — the crate's only runtime coverage, deleted by this branch. | low (`tests/playground.rs`, ~40 lines) | yes | no |
| M6 | P0 | Accelerate not regenerated; stamp stripped; no macOS job | D16's "regenerable and drift-checked" is unverifiable for this crate, which is exactly how M1 and the conversion passed review. | medium (CI job + a regeneration on macOS + drop the strip) | yes | A/B |
| M3 | P1 | KML `RSTSR_DYLOAD_KML` no longer read | Documented behaviour of 3 of 4 modules dropped; a user following the readme gets a confusing failure. | low (one table field) | yes | no |
| M5 | P1 | MKL `home_dir()` fallback dropped | Real regression on Windows (`USERPROFILE`) and `HOME`-less Linux; the fallback is warning-free on the pinned nightly (`home_dir()` is no longer deprecated), so the fix is 2 lines. | low | yes | no |
| M4 | P1 | Compound probes reduced (5 modules); AOCL `libaoclutils.so` hint lost | Behaviour change D9 forbids; the weakened probe misdiagnoses partial libraries. Fix once the probe decision names the fields (`probes`, `hints`). | low | yes | A/B (D8 vs D9/D10) |
| M2b | P1 | MKL's 4 playground tests deleted | Local runtime coverage lost; not in CI, so lower than M2a. | low | yes | no |
| M7a | P1 | CI matrix ≠ D17 | The gate does not build the combinations the plan names; 24 such combinations pass locally, i.e. the gap is not theoretical. | medium (workflow) | yes | A/B |
| S1 | P1 | Dead legacy emitter + stale comment + `.gitignore` | ≈320 of 889 lines unreachable; the stale comment misstates the file layout (it sent this review to `mod.rs` first) and carries decision numbers; PLAN §2/§4 promises the deletion. | medium | yes (D14) | no |
| S3a | P1 | Bindgen provenance: BLIS/KML 0.71.1 → 0.73.2 unrecorded; Accelerate's "generated, not written by hand" claim | D15's provenance requirement; the version change is invisible in the changelogs. | low | yes | no |
| S9 | P1 | B7 before merge | The `update-ffi-blas` references still instruct `gen_*.py`, which this branch deletes; a user following the skill fails. | B7 itself | yes | branch/B7 decision |
| S3b | P2 | BLIS `#![allow(improper_ctypes)]`; allows in `lib.rs` | The allow fires in no mode (dead suppression that could hide future hand-written FFI issues); the two needed allows belong in the generated `_ALLOW` list. | low | no | no |
| S4 | P2 | Generator scaffolding duplicated | `write_module`/`write_shared`/`--check` copied 5–7 times; already diverged (7 different `--check`). Move into `util_dyload.py`. | medium | no | no |
| S5 | P2 | Emitter warts | Cosmetic/design: `candidates.extend(vec![])` in 17 loaders, `plain` candidates as raw Rust, always-false cfg arm in 2364 wrappers, raw newline in 29 error literals, `FEATURE_DYLOAD` unused by templates, "shared with the sibling crates" in 22 owned modules. | medium | no | no |
| S6 | P2 | D20 note missing in 4 readmes + root | The measured effect (57–86 % incremental share; −46…−70 % with `incremental = false`) is in §5 now but not where consumers read it. | low | no | no |
| S7 | P2 | `--check` blind spots | Stray/stale files and a non-symlinked shared `loader.rs` are not flagged; `gen_types.py` has no check at all. | low–medium | no | no |
| M7b | P2 | Pre-existing KML lint (`kblas` off) | Not caused by this branch, but it blocks adding the `--no-default-features` CI step. Three unused imports in hand-written `kml_types.rs`. | trivial | no | no |
| M2c | P2 | Playground tests for BLIS/AOCL/KML | New coverage, not a regression (they never had them); completes PLAN §1's layout. | low | no | no |
| S2 | P3 | Decision numbers in a comment | Disappears with S1's rewrite. | trivial | no | no |
| N1 | P3 | Accelerate generator PROVENANCE path | `../../header` should be `../header`; comment only. | trivial | no | no |
| N2 | P3 | Linux generators need cwd = `scripts/` | The Accelerate script's `__file__`-relative form is the robust one. | trivial | no | no |
| N3 | P3 | `gen_types.py` | Unused `util_dyload` import; `mkl_types_rstsr.h` step duplicated by the new script. | trivial | no | no |
| N4 | P3 | Panic wording drift | "Condition: functions `x` must be present" → "Condition: `x` not found". | trivial | no | no |
| N5 | P3 | `scripts/tmp/` left behind | Ignored; harmless. | trivial | no | no |
| S8 | — | G5 numbers missing | Closed: measured (§5, `g5-numbers.log`). | — | — | — |

Dependencies: M6 must follow M1/M4 (the regeneration turns the table into
files); M7b precedes the `--no-default-features` step of M7a; S9 is a merge
order, not a code change. Decision lead time, in order: probes (P0, shapes M1
and M4), Accelerate regeneration vs exemption (P0, shapes M6), authorisation
to fix (P0, process), CI matrix (P1), branch/PR shape (P2, timing only).

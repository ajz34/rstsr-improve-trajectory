# Grill — round 3 questions

Task: changing rstsr-ffi to the current cudarc binding style.
Folder: `2026-12-06-ffi-binding-style/`. Date: 2026-12-06 (Asia/Shanghai).
Round 1: `GRILL-R1-QUESTIONS.md`. Round 2: `GRILL-R2-QUESTIONS.md`.
Answers to round 2 arrived on screen and are transcribed below by the agent
(the answers files are user-owned; none was created).

## Round 2 answers, verbatim (on screen, 2026-12-06)

> Q7: Okay. Use python.
>
> Q8: Emmm, you can update the bindgen (if I remember correct, it's installed
> by cargo). The bindgen version does not need to be fixed, and can update.
>
> Q9: Emmm okay. Defer this. We may introduce that but not this round.
>
> Q10: Well I think we are only doing what `sys/mod.md` do in cudarc, we only
> do pure ffi in rstsr-ffi, so probably dynamic-loading is already good, no
> dynamic-linking or static-linking, not sure fallback-dynamic-loading.
>
> Q11: Note we only do pure ffi in rstsr-ffi; we handle how to link for API
> caller. dynamic-loading is a needed feature, is because it behaves
> differently to linking in signature.
>
> Q12: Okay.
>
> Q13: Okay, but well I want to know that, we deferred Q9's issue on runtime
> library path; if Q13 lands, but we then work on runtime library path, is
> there API breaking changes need to do to make runtime library path work?
>
> Q14: Can you explain of that? I'm not sure its meaning.
>
> Q15: Okay.
>
> Q16: Okay, but note we currently only handle rstsr-ffi, not rstsr now. rstsr
> do not make change.
>
> Q17: Okay, and you are also going to see that if we changed to cudarc > 0.15
> scheme, is the disk cost or compile time cost still so large?

## Settled by round 2 (to be carried into `DECISIONS.md` at close)

- **R2-7 Generator.** Python, restructured; the Rust generator stays out
  (R1-2 c).
- **R2-8 bindgen.** Installed with `cargo install` (`~/.cargo/bin/bindgen`,
  now 0.73.2); the scripts do not pin or assert its version and it may be
  updated. Consequences: Q18 and Q24.
- **R2-9 Runtime library path.** Deferred entirely; not part of this
  migration; may be introduced later.
- **R2-10 / R2-11 Feature set** (revises R1-2 d): rstsr-ffi is pure FFI and
  does only what cudarc's `sys/mod.rs` does; linking is the API caller's
  business. The only mode-selecting feature is `dynamic-loading` (renamed
  from `dynamic_loading`): no `dynamic-linking`, no `static-linking`, no
  `build.rs` in the ffi crates. `fallback-dynamic-loading` is undecided →
  Q19.
- **R2-12 Data globals.** `pub unsafe fn X() -> *mut T` accessors in both
  modes, resolved per call.
- **R2-13 Loading behaviour.** (i)–(iv) yes; (v) = (c): one non-generic
  `lookup` per module, per-symbol `static AtomicPtr<()>` cache. With the
  erratum below.
- **R2-15 Pilot and order.** `rstsr-lapack-ffi` first, then openblas, mkl,
  blis, aocl, kml; accelerate last.
- **R2-16 Versions and lockstep.** Minor bump of every migrated crate in
  rstsr-ffi; **rstsr is not changed in this task.** rstsr depends on the ffi
  crates by version (`rstsr/Cargo.toml:89-95`, e.g. `rstsr-openblas-ffi =
  "0.6"`), so it keeps building on the published 0.6.x after the bumps.
  Follow-up outside this task, to be recorded in `PLAN.md`: rstsr bumps the
  ffi versions and renames its `dynamic_loading` forwarders in one PR.
- **R2-17 Profile guidance.** Documented in every crate readme and the root
  readme: `[profile.dev.package.<crate>] incremental = false` and
  `debug = false` for consumers.

## Erratum to round 2, Q13 (iv) — agent's mistake

Round 2 said "the library handle is a per-crate `OnceLock`". That is wrong.
Today every **module** has its own library handle, candidate list, probe
symbols and panic text (`src/<module>/mod.rs`; aocl's `blis` loads
`libblis-mt`, its `flame` loads `libflame`), and there are two candidate
rules:

- the generic template (lapack, aocl, blis, kml) keeps **every** candidate
  that loads and resolves each symbol in the first one defining it;
- openblas (and mkl's template) stops at the **first** candidate that loads
  (`break; // multiple lib not allowed here`).

`loaded_library_paths()` is therefore per module as well. The candidate rule
needs a decision: Q22.

## The owner's two questions

**Q13 follow-up — would a later runtime library path need breaking API
changes? No.** Both forms are additive for callers:

- *Set before first use* (`set_library_candidates(...)`): a new function;
  the generated adapters do not change at all.
- *Switch after first use*: the public signatures (`pub unsafe fn f(..)`,
  the accessors, `loaded_library_paths()`) do not change either; only the
  generated cache internals do — the per-symbol pointer is paired with a
  generation number (packed into one `AtomicUsize`, or a second atomic),
  giving one extra atomic load per call; plus a new function to switch.
  That is a generator change and a semver-minor release, not a breaking one.

What keeps that door open is already part of Q13: all caching lives inside
the generated adapters, the lookup is non-generic, and the data-global
accessors resolve per call. The one inherent limit: a caller that stores a
wrapper's address as a function pointer keeps calling the old generation —
true for any design without parameters.

**Q17 — is the cost still so large after the change? No.** The new form was
generated for six real crates from their committed declarations
(`prototype/convert.py`, `prototype/README.md`), compiled in both modes with
every module feature (clippy-clean), and called at runtime (`dgemm_`,
`dgemv_`, `lsame_` correct). Same cold builds as the baseline:

| `dynamic-loading`, debuginfo off | today | unified form |
|---|---|---|
| lapack-ffi | 1.9 s · rlib 32 MB · 152 MB on disk | 0.7 s · 2.3 MB · 33 MB |
| openblas-ffi | 2.2 s · 34 MB · 167 MB | 0.8 s · 2.7 MB · 39 MB |
| mkl-ffi | 6.3 s · 55 MB · 306 MB | 3.2 s · 3.9 MB · 95 MB |
| blis-ffi | 7.7 s · 62 MB · 353 MB | 3.7 s · 5.1 MB · 117 MB |
| kml-ffi | 4.4 s · 33 MB · 192 MB | 2.8 s · 2.5 MB · 68 MB |
| aocl-ffi (default) | 12.3 s · 71 MB · 448 MB | 4.5 s · 7.5 MB · 158 MB |
| aocl-ffi (+ flame, lapacke) | 64.3 s · 242 MB · 1689 MB | 11.2 s · 27.6 MB · 474 MB |

With debuginfo on (consumer default): aocl + flame 3.26 GB → 0.59 GB,
82.8 s → 12.3 s. Disk 3.6–4.6× smaller (debuginfo off), 5.5–8.8× (on);
build 2–6× faster. Three qualifications:

1. **Link mode gets heavier**, because bare `extern` items become wrappers:
   aocl + flame 3.2 s / 103 MB → 7.3 s / 301 MB (244 MB of it incremental);
   the other crates +0.1–0.6 s and +12–35 MB. → Q21.
2. **70–82 % of what remains is incremental cache** (aocl + flame: 386 of
   474 MB); with `CARGO_INCREMENTAL=0` it is 105 MB. The style change cannot
   remove that; the Q17 hint does.
3. **Variadic functions lose their variadic signature** in both modes →
   Q20.

## Facts looked up for this round

**A. Copied modules (for Q14).** Checksums of `ffi_extern.rs`: the netlib
`lapack` module is byte-identical in `rstsr-lapack-ffi`,
`rstsr-openblas-ffi`, `rstsr-blis-ffi`, `rstsr-aocl-ffi`, `rstsr-kml-ffi`;
`lapacke` in lapack, openblas, aocl; kml's `blas` is lapack's `blas`. Only
`rstsr-lapack-ffi`'s script generates them (`RSTSR_LAPACK_REPO`); the other
crates' scripts copy them and do not regenerate them. MKL has its own,
different `lapack`/`lapacke` (its own naming scheme).

**B. Variadic declarations (for Q20).** 30, all in `ffi_extern.rs`:
`cblas_xerbla` (lapack, openblas, aocl, blis, kml), accelerate
`cblas_errprn`, BLIS `bli_cntx_set_*` (15) and `bli_arch_log` plus AOCL's
copies, KML `KmlInform` and `KmlCannotContinue`. Today's `dynamic_loading`
already exposes them as fixed-arity wrappers
(`rstsr-lapack-ffi/src/cblas/dyload_compatible.rs:1983`); link mode exposes
the variadic `extern fn`. No rstsr code calls any of them.

**C. Template irregularities (for Q22).** openblas and mkl keep candidates,
constants and panic text in `lib.rs` (`pub(crate) mod get_lib_candidates`,
cfg-gated by the old feature; openblas also `CRATE_NAME`); aocl's `lapacke`
template declares its constants without `pub`; blis's `lapack` template
adds `use crate::blis_types::BLIS_INT_TYPE_SIZE;`.

**D. bindgen latest version.** Not determinable offline here (`cargo
search` and the index cache gave nothing); check at migration time (Q24).

---

## Questions

"➡️" is the recommendation; "yes" accepts it, anything else overrides.

❓ **Q14** - **Copied modules stay copies** (re-asked; Fact A): five crates
ship byte-identical copies of the netlib LAPACK / LAPACKE declaration sets,
generated once by `rstsr-lapack-ffi`'s script and copied by the others,
because every BLAS distribution also exports the Fortran LAPACK interface.
They cannot become one shared module: under `dynamic-loading` a symbol
resolves in its own module's library, so a shared module would look `dsyev_`
up in `liblapack` instead of `libopenblas`, and it would make every vendor
crate depend on `rstsr-lapack-ffi`. Decision: keep the copies; the generator
and the skill name the copy step explicitly instead of leaving it implicit.
Does that address your question?

➡️ **Yes: copies stay; the copy step becomes explicit.**

---

❓ **Q18** - **Regeneration check and CI with an unpinned bindgen**: scripts
never assert or stamp a bindgen version — they print it and leave bindgen's
own stamp in the output (your Q8). Add a `--check` mode to every generator:
regenerate into a temp dir and diff against `src/`, non-zero exit on drift.
Locally it answers "is the committed output what my bindgen produces?"; in
CI the drift job pins bindgen **in the workflow file only** (one line to
bump, in the same PR that regenerates) and runs `--check` for every
Linux-generatable crate, so a CI mismatch is never a false alarm. The
alternative is no drift job at all.

➡️ **Yes: `--check` in the scripts; the CI job pins bindgen in the workflow
only.**

---

❓ **Q19** - **`fallback-dynamic-loading` is not introduced**: without
link-mode features it can only mean "dynamic-loading is on unless something
else is selected", i.e. a default. Whether a consumer wants that is a choice
of its own `default` features (and rstsr's defaults do not change in this
task, Q16). After the migration a crate's features are: the module features,
`dynamic-loading`, and today's integer-type extras (`ilp64`,
`lp64_as_int`, …); **default features stay module-only** (link mode), as
today.

➡️ **Yes: no fallback feature; default features unchanged.**

---

❓ **Q20** - **Variadic functions become fixed-arity wrappers** (Fact B): a
Rust `fn` can neither take nor forward `...`, so the 30 variadic declarations
get wrappers with their named parameters only, **in both modes**. Today the
modes already differ for them (variadic `extern fn` vs a silently generated
fixed-arity wrapper); the change makes them consistent. It is breaking only
for link-mode callers passing extra arguments — none exist in rstsr; they
are error-reporting and configuration functions (`cblas_xerbla`,
`KmlInform`, `bli_arch_log`, `bli_cntx_set_*`). The alternative is to drop
the 30 from both modules.

➡️ **Yes: fixed-arity wrappers in both modes.**

---

❓ **Q21** - **One adapter shape in both modes, or bare `extern` in link
mode?** cudarc's `sys/mod.rs` form is a `pub unsafe fn` wrapper whose body
is selected by `cfg` (lazy lookup, or a nested `extern "C"` block) — the
same signature in both modes, at the measured link-mode cost (Fact table,
qualification 1). The alternative keeps link mode exactly as today (bare
`extern` items, rlib ≈ 0) and emits wrappers only under `dynamic-loading`:
zero cost in link mode, but the two modes expose different kinds of items
(fn items vs `unsafe fn` wrappers) — which is what your Q11 remark assumed.
Your words in Q10 ("only doing what `sys/mod.rs` does") point to the first.

➡️ **cudarc's form: one shape, same signature in both modes.** Say "bare
extern in link mode" if you prefer zero cost there.

---

❓ **Q22** - **Where the hand-written loader lives, and one candidate rule**:
(a) one hand-written `src/dyload.rs` per crate replaces today's per-module
template and the crate-level blocks of openblas/mkl: one small block per
module with the library names, `lib_candidates()`, the probe symbols and the
guidance text; the generated `mod.rs` files import it under
`dynamic-loading`, and `lib.rs` declares it once. (b) The candidate rule is
unified to openblas's: the **first candidate that loads and passes the probe
wins; later candidates are not loaded** (today the template loads all of
them and merges symbols across libraries — the smoke test showed
`["libopenblas.so", "libopenblas.so.0"]` — which can mix two BLAS builds in
one process).

➡️ **Yes to both.**

---

❓ **Q23** - **CI matrix**: per crate, `cargo check` and `cargo clippy` in
link mode and in `dynamic-loading` with all module features, plus `ilp64`
where the crate has it; the `--check` drift job of Q18; and a
`workflow_dispatch` job on a macOS runner that regenerates
`rstsr-accelerate-ffi` (GitHub's macOS runners have `xcrun` and an SDK) and
uploads the result, if no Mac is at hand during B6 (Q26).

➡️ **Yes.**

---

❓ **Q24** - **bindgen is updated once, at the start of the pilot**:
`cargo install bindgen` to the latest version before B0, recorded in each
crate's provenance as it is regenerated (the committed stamps already
drift: 0.71.1 in blis and kml, none in MKL). No version is written into any
script.

➡️ **Yes.**

---

❓ **Q25** - **Skill and ADR**: rewrite `update-ffi-blas` for the unified
form (common steps plus the existing lapack / openblas / mkl / aocl
references) and add a short reference each for blis, kml and accelerate,
which have none today; ADR in `rstsr-agents/adr/` ("one generated file per
module, lazy per-symbol loading, non-generic cache"). Two one-line fixes ride
along: `update-ffi-dlpack` says dlpack-ffi lives at the pack root (it is
`~/Git-Repo/dlpack-ffi`), and `update-ffi-blas` lacks the accelerate entry.

➡️ **Yes.**

---

❓ **Q26** - **Plan batches**: B0 pilot `rstsr-lapack-ffi` — rewrite
`dyload_main` into the unified emitter (modelled on `prototype/convert.py`),
port `check_lapack_bindings.py` to the single-file form as the gate, bump to
0.6.0, readme with the feature rename and the profile hint; gate: checker
passes, both modes build, numbers and a runtime smoke test recorded. Then
B1 openblas, B2 mkl, B3 blis, B4 aocl, B5 kml, B6 accelerate (macOS job or
separate PR), B7 skill + ADR. One branch per crate (`2612xx/<slug>`, fork
`ajz34`, PR to `RESTGroup`); I commit nothing in rstsr-ffi without your word
for each batch. `PLAN.md` also records the later rstsr task (bump ffi
versions, rename `dynamic_loading` forwarders) as outside this one.

➡️ **Yes.**

## After this round

No further questions are queued: the answers to Q14 and Q18–Q26 close the
grill. The agent then writes `DECISIONS.md` (R1-1 … R2-17, Q14, Q18–Q26,
the erratum) and `PLAN.md` (batches, gates, follow-ups) from the answers.

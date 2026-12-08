# Round 1 questions — rstsr-ffi binding style → current cudarc style

Round 1 was shown on screen on 2026-12-06 and is transcribed verbatim
below (agent-authored questions; the facts they lean on are in
`FACTS.md`). Answer on screen or by editing `GRILL-R1-ANSWERS.md`
(user-owned; never created by the agent). In every question "yes" accepts
the recommended answer.

## Design tree (as shown)

```
Migrate rstsr-ffi to current-cudarc style
├─ Q1  Driver — which pain is this really about
├─ Scope
│  ├─ Q2  IN:  unified file · per-symbol loading · Rust generator · link modes
│  └─ Q3  OUT: multi-version merge · header download · safe wrappers
├─ Q4  Breaking changes acceptable?
├─ Generator design ────────────── (round 2, after inventory)
│  ├─ ILP64 / xdouble / blas_int post-processing in Rust vs Python
│  ├─ one shared generator crate across repos — hosted where?
│  └─ static-linking for every crate, or only where the link line is simple
├─ API shape ───────────────────── (round 2)
│  ├─ feature names (kebab-case?) and default (loading opt-in or default?)
│  ├─ rstsr-cblas-base fate; clashing_extern_declarations
│  └─ "which library file was loaded" introspection, replacing __libraries_path
├─ Migration ───────────────────── (round 3)
│  ├─ pilot crate, order, version bumps, rstsr lockstep, CI matrix
│  └─ what happens to update-ffi-blas / update-ffi-dlpack skills
└─ Documentation ───────────────── (round 2 for format, after trajectory rules)
   ├─ Q5  which repos the guide covers     ├─ Q6  skill / ADR / trajectory split
   └─ trajectory document format and commit
```

## Questions as shown

❓ **Q1** - **The driver**: What is the primary pain that makes you consider
the change? Pick one or rank them:
(a) *generator fragility and toolchain* — Python + tree-sitter + `bindgen`
CLI (+ jupytext), with `replace_required` / `assert_absent` hardening that
suggests it has broken silently before;
(b) *generated-code shape* — 5 files × 4 modules × 7 crates, two disjoint
code paths (`extern` block vs `DyLoadLib`), and a bare `Option::unwrap()`
panic when a symbol is missing at call time;
(c) *missing capabilities* — `static-linking`, `fallback-dynamic-loading`;
(d) *consistency* — one recognizable style and one regeneration recipe
across every FFI repo you maintain, so an agent can update any of them the
same way.

➡️ **(a) + (d)**: make regeneration a cargo-only, single-recipe process
identical across rstsr-ffi, dlpack-ffi and any future FFI. Treat (b) as a
welcome side effect and (c) as an optional extra. Not worth doing for (b)
alone — the present `DyLoadLib` design is sound, and the per-symbol variant
is a wash on runtime cost (one atomic load either way).

---

❓ **Q2** - **Scope, in**: Which of cudarc's mechanisms do you actually want?
(a) *one generated file per module* that serves runtime-loading,
dynamic-linking and static-linking through `#[cfg]` — no separate
`ffi_extern` vs `dyload_*` paths;
(b) *per-symbol lazy loading* — each function a thin `pub unsafe fn`
wrapper over its own `static OnceLock<fn>`, replacing the bulk `DyLoadLib`
struct;
(c) *a Rust generator binary* (bindgen as a library + syn/quote/
prettyplease) replacing `perform_bindgen.py` + `util_dyload.py`;
(d) *new link-mode features* `dynamic-linking` / `static-linking` /
`fallback-dynamic-loading`, with a `build.rs` emitting link directives.

➡️ **All four**, with (c) understood as the big-ticket item. If you want
(a)+(b) but not (c), say so — the Python pipeline can be restructured to
emit the unified form at materially less effort, keeping the toolchain you
already have.

---

❓ **Q3** - **Scope, out**: Confirm these stay *out*: (i) cudarc's
multi-version merge (parallel `cuda-11040 … cuda-13040` features with
`#[cfg(any(…))]` per item) — rstsr-ffi keeps "latest upstream release only,
crate version tracks the library version"; (ii) header download inside the
generator — headers stay vendored with provenance and license notes
(mandatory anyway for MKL / AOCL / KML, whose headers come from licensed
installs); (iii) any safe-wrapper layer — rstsr-ffi stays types-only.

➡️ **Yes to all three.** Multi-version is the part of cudarc that exists
only because users cannot choose their CUDA toolkit; for BLAS it would
multiply the ILP64 / `xdouble` post-processing by every supported release
for little benefit.

---

❓ **Q4** - **Breaking changes**: Are API-breaking changes acceptable — a
minor-version bump per crate (e.g. `rstsr-openblas-ffi` 0.6 → 0.7) with
rstsr's `crates-device` updated in the same cycle — rather than keeping
`DyLoadLib` / `dyload_lib()` / `dynamic_loading` as compatibility shims?

➡️ **Yes.** The concrete breaks are small and mechanical: the `DyLoadLib`
struct and `dyload_lib()` leave the public surface (Q2b),
`dynamic_loading` → `dynamic-loading` (Q2d), and in link mode functions
stop being `extern "C"` fn items and become `unsafe fn` wrappers — which
only matters if a consumer takes one as a function pointer. Module names,
function names, types and `rstsr-cblas-base` are unchanged. An agent is
verifying what downstream code actually touches; I will report that before
you are held to this answer.

---

❓ **Q5** - **Guide reach**: Should the transfer guide be a *generic* recipe
for any vendored-header bindgen crate — rstsr-ffi as the first worked case,
`dlpack-ffi` as the second — with `libcint-rs` and `hiprc` (both in
`~/Git-Repo`) added only if they are yours and in scope?

➡️ **Yes: generic + rstsr-ffi + dlpack-ffi**; tell me whether libcint-rs
and hiprc are yours and should follow.

---

❓ **Q6** - **Guide form**: Should the outcome be three artifacts — (1) a
skill in rstsr-agents that supersedes `update-ffi-blas` and
`update-ffi-dlpack` around the new generator, (2) an ADR in rstsr-agents
recording *why* the style changed and what was rejected, (3) the trajectory
repo holding this discussion (options, Q&A, decision) as the human-readable
record?

➡️ **Yes.** The skill is what an agent will actually load when the next
library release lands; the ADR is the durable "why"; the trajectory is the
scratch discussion. Nothing goes into rstsr-ffi's own docs beyond a short
generator README.

## Amendments after dispatch (agent-authored, 2026-12-06)

Facts that arrived after round 1 was shown change three *recommended
answers*, not the questions. Answer with these in mind; `FACTS.md` §4–§6
has the evidence.

**Q2 (c) — the generator need not be written from cudarc, and the bindgen
flags carry over.** `hiprc` already owns a cudarc-style generator
(`bindings_generator`, 696 lines: bindgen 0.73 as a library + syn per-item
merge, local headers dir, handles every item kind bindgen emits) and
already uses the same per-symbol adapter. Every CLI flag rstsr-ffi passes
today (`--allowlist-file`, `--default-enum-style`, `--no-layout-tests`,
`--use-core`, `--merge-extern-blocks`) exists in the bindgen library API.
What neither donor has, and what the real work is: rstsr-ffi's
library-specific post-processing (≈700 lines of Python: MKL rename/alias/
`_64` scheme, netlib `sub_to_func`, OpenBLAS `xdouble`, Accelerate
`$NEWLAPACK$ILP64` link names, KML `__BindgenComplex` → `num::Complex`,
macro→typedef header rewrites) and data globals under dynamic loading.
A bonus the cargo-only route unlocks: a `--check` mode that verifies in CI
that committed output matches regeneration — none of cudarc, hiprc or
rstsr-ffi has that today.

**Q4 — the break is now measured.** No code in rstsr touches `DyLoadLib`,
`dyload_lib`, `__libraries*`, `LIB_NAME*`, `MOD_NAME`, `CRATE_NAME`,
re-exports an ffi module, or takes an ffi function as a function pointer.
The only downstream coupling to the renamed surface is the feature name
`dynamic_loading`: the facade `rstsr/Cargo.toml:89-96`, the forwarders in
`crates-device/rstsr-{openblas,blis,aocl,mkl,kml,accelerate}/Cargo.toml`
and `rstsr-tblis`, and `cfg!(feature = "dynamic_loading")` in three device
`build.rs` files plus `rstsr-openblas/src/threading.rs`. `dynamic_loading`
is opt-in everywhere. One new fact for round 2: link directives live in the
*device* crates' `build.rs` today, so cudarc's `dynamic-linking` (directives
from the binding crate) overlaps existing logic.

**Q5 — hiprc is the precedent, not a target.** `hiprc` (`RESTGroup/hiprc`)
is yours and already in the current cudarc style, with your own three-round
design grill on record (`hiprc/.agents/logs/261019-grill-init/hiprc-design-decisions.md`:
`fallback-dynamic-loading` default, per-library SONAME tables, explicit-path
load API, static-linking dropped). `dlpack-ffi` is a types-only crate with a
72-line generator and nothing to load or link — and no crate in rstsr
depends on it (rstsr uses `dlpark`). `libcint-rs` builds its C library from
source and carries a 4 261-line hand-written safe wrapper, a different
family. Amended recommendation: **generic recipe; rstsr-ffi is the only real
migration; hiprc donates code and decisions; dlpack-ffi may adopt the shared
generator for types only; libcint-rs stays out.**

**New branch for round 2** (not a round-1 question): 52 `pub static mut`
globals exist in rstsr-ffi's extern blocks but are absent under
`dynamic_loading` today (AOCL 32, BLIS 19, OpenBLAS 1). Both donors ignore
data globals; `rstsr-cuda`'s cuTENSOR wrap is the in-house precedent for
loading them (`culib().get`).

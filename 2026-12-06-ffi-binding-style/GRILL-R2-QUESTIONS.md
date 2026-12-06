# Round 2 questions — rstsr-ffi binding style → current cudarc style

## Background: round 1 answers as received on screen (agent transcription, 2026-12-06)

Owner's answers, verbatim:

> Q1. 1) consistency to cudarc and future FFIs. We are going to introduce
> other FFIs in future, possibly. 2) size of debug. When using
> dynamic-loading, the size of code can be uncontrolled. And there will be a
> huge stack function. This is mostly for dynamic-loading, not
> dynamic-linking.
> Your point is correct, well this is what I may consider.
>
> Q2: (a), (b), (d). Note that we do not seek (c), but you can help me see if
> (c) using bindgen library is better than using python. Anyway, bindgen as
> libraray and python do not affect the user's FFI code, it's just parsing. I
> may think python is still good.
> Also, you can help me see if the library path can be changed on runtime
> (but this way should be not costly); this is only an addition, so if not
> easily achieved, you can ignore this feature.
>
> Q3: No (i), still latest upstream only. (ii) Note that download is not
> easily achieved, we provide headers somehow manually, so also no on (ii).
> No (iii), rstsr-ffi do not need safe-wrapper, which is different to cudarc.
> We are pure FFI.
>
> Q4: Yes.
>
> Q5: We only scope at rstsr-ffi in this task. We may move on to other crates
> in future, but not now.
>
> Q6: Okay.

**Owner's correction on screen (2026-12-06, verbatim), issued before round 2
was shown:**

> Oh sorry that I correct my word. When using dynamic-loading, the disk size
> can be uncontrolled; not "the size of code".

**Owner's follow-up on screen (2026-12-06, verbatim):**

> Well you can try build debug build on current rstsr-ffi, see the disk size;
> also, the build time may also be large from my previous experience on real
> projects that integrates rstsr.

Both were measured; see Fact A and `probe/README.md`.

**Settled by round 1** (to be carried into `DECISIONS.md` at close):

- **R1-1 Drivers.** (1) consistency with cudarc and the FFI crates still to
  come; (2) uncontrolled **disk size** under `dynamic-loading` (the owner's
  correction: disk size, not code size) together with the huge stack
  function, and the build time of such builds as flagged from real projects
  (measured: Fact A); `dynamic-linking` is not affected.
- **R1-2 In scope.** (a) one generated file per module serving every link
  mode; (b) per-symbol lazy loading replacing `DyLoadLib`; (d) link-mode
  features `dynamic-linking` / `static-linking` /
  `fallback-dynamic-loading`.
- **R1-3 Out of scope.** (c) a Rust generator — Python stays (comparison
  requested, Q7); multi-version merge; header download; safe wrappers.
- **R1-4** API-breaking changes accepted.
- **R1-5** Task scope: rstsr-ffi only; other crates later.
- **R1-6** Artifacts: skill + ADR in rstsr-agents; discussion here.
- **Requested additions.** Compare bindgen-as-library with Python (Q7);
  make the library path changeable at runtime *if cheap* (Q9).

## Facts looked up for this round (agent-authored, 2026-12-06)

**A. The huge stack function, measured.** `dyload_initializer.rs` is one
`DyLoadLib::new` constructor per module, one `get_symbol` call per field:

| module | initializer lines | `get_symbol` calls in that one function |
|---|---|---|
| `rstsr-aocl-ffi/src/flame` | 17 405 | 15 237 |
| `rstsr-accelerate-ffi/src/lapack` | 8 279 | — |
| `rstsr-aocl-ffi/src/blis` | 7 361 | — |

104 055 initializer lines in total.

**Disk size and build time, measured** (`probe/README.md`; cold builds in
fresh target directories, rustc 1.102.0-nightly as pinned by rstsr-ffi,
incremental on):

| crate under `dynamic_loading` | build s | rlib MB | incremental MB | on disk MB |
|---|---|---|---|---|
| lapack-ffi (default features) | 1.9 | 31.7 | 88.6 | 152 |
| openblas-ffi (default features) | 2.2 | 34.4 | 98.1 | 167 |
| mkl-ffi (default features) | 6.3 | 54.9 | 164.1 | 306 |
| aocl-ffi (default features) | 12.3 | 71.4 | 272.4 | 448 |
| aocl-ffi (+ flame, lapacke) | 64.3 | 241.8 | 1173.4 | 1689 |
| aocl-ffi (+ flame, lapacke), debuginfo on | 82.8 | 762.0 | 1702.8 | 3262 |

Link mode: 0.1–3.2 s, rlib ≈ 0 MB. The rstsr-ffi workspace sets
`[profile.dev] debug = false` itself (`Cargo.toml:28-30`), so the first five
rows carry no debuginfo; a consumer project gets the last row. Incremental
caches are 55–70 % of the footprint (`CARGO_INCREMENTAL=0` on the last
crate: 52.6 s, 542 MB). The owner's present `rstsr-ffi/target` is 11 GB,
9.3 GB of it `debug/incremental` for `rstsr_aocl_ffi` (dep-graph files of
0.47–0.77 GB).

**Declaration shapes, synthetic, N = 16 000 symbols, debuginfo on** (the
ratios hold with it off):

| shape | build s | rlib MB | KB / symbol | incremental MB |
|---|---|---|---|---|
| v1 today: `DyLoadLib` struct + constructor + wrappers | 57.9 | 803 | 51.4 | 1704 |
| v2 cudarc adapter verbatim: `OnceLock<_F>` + generic `load::<F>` | — | — | 82.8 | — |
| v3 cudarc adapter, type-erased lookup, `OnceLock<_F>` kept | 26.1 | 698 | 44.7 | 1340 |
| v4 per-symbol `AtomicPtr` cache, type-erased lookup | 6.5 | 41.6 | 2.7 | 265 |

(v2's per-symbol figure is from N = 4 000.) Three consequences:

- cudarc's adapter **verbatim is larger than today's shape** (+51 % rlib
  with debuginfo on, +35 % off): `OnceLock<_F>::get_or_init` and the generic
  `load::<F>` instantiate std and libloading once per symbol. It removes the
  constructor and fixes the build-time scaling, but it would worsen the
  disk-size driver.
- What serves the driver is per-symbol lazy resolution with a **non-generic
  lookup and a non-generic cache** (v4): rlib 1/19 of today's with
  debuginfo on (1/14 off), incremental 1/6, build time 9× lower — while the
  public shape stays cudarc's (`pub unsafe fn`, same semantics). Verified
  by disassembly: one adapter ≈ 23 instructions.
- Today's build time scales superlinearly (×4 symbols → ×8.1 s: the
  15 237-call constructor); v4 is linear (×4.1).

Projection for the pilot (by the v4/v1 ratio, to be confirmed): aocl + flame
rlib 242 → ≈ 17 MB, incremental 1.17 GB → ≈ 0.15 GB.

**Style-independent lever.** `[profile.dev.package.<crate>] incremental =
false` is accepted by cargo and removes 55–70 % of the footprint; it is a
*consumer-side* setting (profiles in rstsr-ffi's own `Cargo.toml` never
reach a consumer) — Q17.

**B. bindgen as a library vs Python + `bindgen` CLI** (the comparison the
owner asked for).

| | Python + `bindgen` CLI (today) | Rust generator (bindgen as a library) |
|---|---|---|
| output seen by FFI users | identical either way — this is a maintenance decision only | |
| toolchain | python3 + `tree_sitter`/`tree_sitter_rust` (no pin file), `bindgen` from PATH (pinned only by the accelerate script; outputs drifted to 0.71.1 in blis/kml, unstamped in MKL), clang, nightly rustfmt | cargo + libclang; bindgen version locked by `Cargo.lock` |
| post-processing | regex + tree-sitter re-parse of Rust text; hacks (`unsafe extern "C"` string replace, `\u{1}_` marker) | syn AST transforms — cleaner for the structural ones (MKL rename/alias, `_64` dedupe, `sub_to_func`, link_name `cfg_attr`, `Complex` rewrite); header text patches stay text in both routes |
| effort now | ≈300–400 lines changed: rewrite `dyload_main` and the write-out sections; the unified file *removes* the struct, the initializer and the split | rewrite ≈2 900 lines of scripts as ≈1.5–2k lines Rust |
| drift check in CI | CI must install python + pip packages + the `bindgen` CLI | `cargo run -p generator -- --check` |
| reuse by a future FFI crate | copy `util_dyload.py` | one crate via path/git dependency (hiprc's is the donor) |

**C. Data globals.** 52 unique `pub static mut` items (AOCL `blis` 11,
`flame` 21; BLIS `flame` 18, `blis_x86_64` 1; OpenBLAS `blas` 1). None is
referenced anywhere in rstsr's device code. At least three are **thread-local
storage** variables in C (`tls_aoclprogress_counter`,
`tls_aoclprogress_last_update`, `fla_tl_context`), so an address obtained on
one thread must not be cached for others. `openblas_threads_callback_` is a
function-pointer-typed *variable* (`common_interface.h:54`).

**D. Duplicate declarations inside one crate** (why
`clashing_extern_declarations` is allowed): BLIS 96 names (`caxpy_`, … in
both `flame` and the copied `lapack`), AOCL 10 (`AOCL_FAL_*`), MKL 3
(`crot_`, `zrot_`, `mkl_progress_`). The unified form keeps one `pub unsafe
fn` per module, so the allow stays.

**E. Runtime path change and cost.** With per-symbol caching the symbol
address is frozen at first call, so "switch library after first use" is a
different adapter shape, not a flag: a global generation counter plus one
extra relaxed atomic load and compare per call (≈1 ns; a BLAS call is
≥100 ns), with the rule that no library handle is ever unloaded (dropping a
`Library` whose resolved function pointers still exist is undefined
behaviour). "Set the path before the first call" costs nothing per call.

## Questions

❓ **Q7** - **Generator route — Python, restructured**: Keep Python +
`bindgen` CLI + tree-sitter, and rewrite `dyload_main` plus the per-crate
write-out sections so that each module is emitted as **one file**: non-function
items as bindgen wrote them, and for every function the cudarc adapter
(`pub unsafe fn` with the two `#[cfg]` blocks; non-generic lookup and cache,
Q13 v). The five-file split,
`DyLoadLib`, the constructor and `mod_template.rs` disappear. The
library-specific post-processing (MKL, netlib `sub_to_func`, OpenBLAS
`xdouble`, Accelerate link names, KML types) is kept as it is. Verdict on
your question: for *this* task Python is the better tool — the unified
output makes the Python generator smaller, the transforms already work, and
the Rust route's real advantages (a locked bindgen version, a cheap CI
drift check) are attainable without a rewrite (Q8). The Rust generator
becomes worth it only when a second repository must share it; hiprc's 696
lines are the donor then. Does this comparison change your mind on (c), or
is "Python stays" settled?

➡️ **Python stays; settle (c) as out of scope.**

---

❓ **Q8** - **Pin the toolchain, add a regeneration check**: Close the two
real weaknesses of the Python route: (i) pin the tools in one place — every
script asserts `bindgen --version` (0.73.2, as the accelerate script already
does) and a `requirements.txt` pins `tree-sitter` / `tree-sitter-rust`;
(ii) add a `--check` mode to every generator script that regenerates into a
temporary directory and `diff`s it against `src/` (non-zero exit on drift),
plus one CI job running `--check` for every crate that can be generated on
Linux (accelerate excluded — it needs the macOS SDK). Neither cudarc nor
hiprc has such a check today.

➡️ **Yes.** It is what makes "committed output is reproducible" true
instead of assumed.

---

❓ **Q9** - **Runtime library path**: Offer a zero-cost explicit override —
`pub unsafe fn set_library_candidates(..)` per crate, honoured when called
before that crate's first FFI call (panics with the already-loaded paths
otherwise), in addition to `RSTSR_DYLOAD_<LIB>` / `RSTSR_DYLOAD` — and
*defer* switching after first use: it is achievable (generation counter,
≈1 ns per call, libraries never unloaded) but it changes the adapter away
from cudarc's shape, and BLAS libraries carry global state (thread pools),
so two builds of one library in a process is hazardous anyway. hiprc made
the same choice ("explicit-path load API"). Do you have a concrete need to
switch *after* the first call, or is set-before-first-use enough?

➡️ **Set-before-first-use now; after-first-use deferred until a named need
appears** (design sketch recorded in `DECISIONS.md`).

---

❓ **Q10** - **Feature names, set and default**: (i) rename
`dynamic_loading` → `dynamic-loading` (kebab-case, no alias — the rstsr side
is renamed in lockstep, Q16); (ii) add `dynamic-linking`, `static-linking`
and `fallback-dynamic-loading` (= `dynamic-loading` unless an explicit link
mode is on), mutually exclusive, with the `build.rs` panicking on a
conflicting pair as cudarc does; (iii) **default features stay
module-only** — no mode feature, i.e. plain declarations and the consumer
links, exactly as today. That last point deviates from cudarc and hiprc,
where `fallback-dynamic-loading` is in `default`, because rstsr's device
crates own linking and `rstsr-openblas` defaults to link mode; a
default-loading ffi crate would silently flip that.

➡️ **Yes to all three.**

---

❓ **Q11** - **Link directives come from the ffi crate**: Give each rstsr-ffi
crate a small `build.rs` that, under `dynamic-linking` (or
`static-linking`), emits `cargo:rustc-link-lib=<lib>` for its library from a
per-crate table (`framework=Accelerate` for accelerate; `static-linking` →
compile error there), with an optional search root from one per-crate env
variable whose name mirrors the device crates' existing variables. The
device crates' `build.rs` files are untouched — their directives coexist.
`static-linking` lines are table-driven and **untested in CI** (no static
archives installed; the same status as in cudarc); MKL's static set is the
sequential layering only (`mkl_intel_{lp64,ilp64}` + `mkl_sequential` +
`mkl_core` + `pthread`/`m`/`dl`) **[unverified locally]**.

➡️ **Yes** — it makes each crate self-contained for users outside rstsr.
The alternative is to ship `dynamic-linking` + `fallback-dynamic-loading`
now and defer `static-linking` until someone asks; say so if you prefer it.

---

❓ **Q12** - **Data globals become accessors**: For each `pub static mut X: T`
emit, in both modes, `pub unsafe fn X() -> *mut T`; the raw `static` leaves
the API (breaking, covered by Q4; nothing in rstsr uses them). Link mode:
nested `extern "C" { static mut X: T; }` + `addr_of_mut!(X)`. Loading mode:
resolve the symbol **on every call** — not cached — because three of the 52
are thread-local and a cached address would be wrong on other threads
(`dlsym` ≈ 100–200 ns; these are configuration and progress hooks, not hot
data). The alternative is to drop the 52 items in both modes (uniform
absence, smaller API).

➡️ **Yes: accessors.** Parity between modes without a silent hole, ≈300
generated lines, no thread-local trap.

---

❓ **Q13** - **Loading behaviour and diagnostics**: (i) a missing symbol
panics at first call, naming the symbol, the library and the loaded paths,
with today's guidance text (hand-written per crate, as now); (ii) keep one
early probe per crate at library load (e.g. `dgemm_` for OpenBLAS) so a
wrong library fails at load with today's explanatory message rather than at
a random first call; (iii) `pub fn loaded_library_paths() -> &'static [String]`
per crate replaces `__libraries_path`; (iv) the library handle is a
per-crate `OnceLock` holding the first candidate that loads, with the
existing candidate lists (ilp64 / lp64 SONAME variants) unchanged; (v) the lookup
and the cache are **non-generic** — one `fn lookup(name) -> *mut ()` per
crate is the only caller of libloading (`get::<AnyFn>` once), and each
adapter keeps a `static AtomicPtr<()>` (benign race; Release/Acquire) whose
pointer it transmutes to its `_F`. Options, measured per symbol with
debuginfo on (Fact A): (a) cudarc verbatim, `OnceLock<_F>` + generic
`load::<F>` — 82.8 KB, *more* than today's 51.4 KB; (b) type-erased lookup,
`OnceLock<_F>` kept — 44.7 KB; (c) the `AtomicPtr` form — 2.7 KB. All three
have the same public shape and semantics; (b) and (c) deviate from cudarc
only in the internal mechanism.

➡️ **Yes to (i)–(iv), and (v) = (c).**

---

❓ **Q14** - **Copied modules stay copies**: The netlib `lapack` / `lapacke`
modules (and kml `blas`) remain byte-identical copies written by
`rstsr-lapack-ffi`'s script and copied by the other crates' procedures, as
today — each copy must resolve its symbols in *its own crate's* library, so
a shared module would need a shared loader. The skill will name the copy
step explicitly instead of leaving it implicit.

➡️ **Yes.**

---

❓ **Q15** - **Pilot and order**: `rstsr-lapack-ffi` first (the only crate
with an automated checker — adapt `check_lapack_bindings.py` to the
single-file form and use it as the gate), then `rstsr-openblas-ffi` (the
main downstream consumer; exercises `xdouble`, the OpenMP extras and the
Linux gates), then `rstsr-mkl-ffi` (hardest post-processing), then `blis`,
`aocl`, `kml`, and `rstsr-accelerate-ffi` last — its script needs `xcrun`
and a macOS SDK, so it cannot be regenerated on this machine: migrate it
from a Mac (yours or a dispatched macOS CI job), or let it follow in a
separate PR if no Mac is at hand.

➡️ **Yes; accelerate follows in a separate PR unless a macOS host runs the
script during the main series.**

---

❓ **Q16** - **Version bumps and rstsr lockstep**: Minor bump for every
migrated crate — lapack 0.5.1 → 0.6.0, openblas 0.6.1 → 0.7.0, mkl 0.3.1 →
0.4.0, blis 0.2.1 → 0.3.0, aocl 0.4.0 → 0.5.0, kml 0.2.1 → 0.3.0,
accelerate 0.1.0 → 0.2.0; `rstsr-cblas-base` unchanged. One follow-up rstsr
PR carries only the feature rename (`dynamic_loading` →
`dynamic-loading`): the facade `rstsr/Cargo.toml`, the six device crates,
`rstsr-tblis`, three device `build.rs` files,
`rstsr-openblas/src/threading.rs`, plus readmes/changelog. Work happens on
branch `2612xx/<slug>` pushed to the `ajz34` fork with the PR against
`RESTGroup`; the agent commits nothing in rstsr-ffi or rstsr unless you say
so in session (house rule), and the rstsr PR is opened only on your word.

➡️ **Yes.**

---

❓ **Q17** - **Profile guidance for consumers — the largest style-independent
lever**: Replace the readme's MKL-only hint with a general, measured one in
every crate readme and the root readme: for each rstsr-ffi crate a project
depends on, add

```toml
[profile.dev.package.rstsr-openblas-ffi]   # repeat per crate
incremental = false   # removes 55–70 % of the build's disk footprint
debug = false         # halves the rlib (the wrappers carry no useful debuginfo)
```

and say that profiles inside rstsr-ffi's own `Cargo.toml` never reach a
consumer. The same two lines in the rstsr workspace root are an rstsr change
and stay outside this task (Q5).

➡️ **Yes: document it; leave the rstsr-workspace lines to a separate rstsr
change.**

## Pending for round 3 (prerequisite: Q7–Q17)

- CI matrix for the new features (which crates × which modes are checked).
- Text of the rewritten `update-ffi-blas` skill (now also covering blis,
  kml, accelerate) and the ADR outline.
- `PLAN.md`: batches, gates (the pilot must confirm the v4 projection on
  `rstsr-lapack-ffi`), and whether the rstsr-ffi crates are published before
  the rstsr PR is opened.

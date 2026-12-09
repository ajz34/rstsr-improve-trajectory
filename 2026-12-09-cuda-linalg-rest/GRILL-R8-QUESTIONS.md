# Grill R8 — version gating: cargo features, `x`-prefixed files, runtime gates

Status: open, awaiting the owner. Q1-Q7 follow the owner's proposal of
2026-12-09 (quoted below); the measurements and the option costs are
agent-authored. Branch `261209/cuda-linalg-rest` is at `661b8e81` (sytrf,
sysv, the `ldl` split — all green).

## The proposal (owner, 2026-12-09)

> - still introduce the cargo feature in rstsr-cuda, cuda version gate, like
>   `cuda-12060`, `cuda-13040`, etc. Paired to cudarc. By default
>   `cuda-version-from-build-system`.
> - For x-routines, for example, rename the file to `xpotrf.rs`. For legacy
>   routines, rename to `potrf.rs` (for example).
> - For functions that x-routines have gate, use cargo feature to gate them.
>   If on `cuda-version-from-build-system`, gate them on runtime.

Two questions were asked back: is it possible, and which decisions does it
need.

## What was measured (this box: driver 595.99.02, `CUDA_HOME` 13.2, cudarc 0.19.10)

| probe | result |
|---|---|
| `cudarc::driver::sys::CUDA_VERSION` | `13020` — a `pub const`, one cfg-active arm |
| `cuDriverGetVersion` | `13020` |
| `cusolverGetVersion`, `libcusolver.so.12.2.0.1` | `12200` — cuSOLVER's own numbering, not the toolkit's |
| `cusolver::sys::culib().get("cusolverDnX…")` | `Xpotrf`, `Xgetrf`, `Xgeqrf`, `Xsyevd`, `Xsyevdx`, `Xgesvd`, `Xsytrs`, `Xtrtri`, `Xlarft`, `Xgeev`, `Xpolar`, `Xstedc`, `Xsygvd`, `Xsygvdx` present; `Xsytrf`, `Xhetrf` absent |
| version `cfg`s in cudarc's `cusolver/sys/mod.rs` | **0** — all 501 function declarations are unconditional and resolved lazily (`culib().get(..)`, panics on a missing symbol) |

What follows from it:

1. **A compile-time gate needs no new cargo feature.** cudarc's `build.rs`
   emits `cargo:rustc-cfg=feature="cuda-XXXXX"` for *all three* sources of
   the version (the `CUDARC_CUDA_VERSION` env var, an explicit version
   feature — that is how the `docs` feature pins 12.6 — and the nvcc probe
   under `cuda-version-from-build-system`), so `cudarc::driver::sys::CUDA_VERSION`
   is exactly the version the bindings were built for, readable from
   rstsr-cuda. R7's "the correct version is decided in cudarc's build and is
   not readable from us" was wrong; the rest of R7's objection (feature
   unification stickiness, `--all-features` enabling every version at once)
   still applies to the *feature-mirroring* variant, not to this const.
2. **Both routes always compile.** Every `cusolverDnX*` symbol is declared at
   13.2 with or without its version gate, so a gated X translation type-checks
   and links on any toolkit; only *calling* it would panic (dynamic loading)
   or fail to link (`dynamic-linking`). A branch on the const is therefore
   legal, constant-folded, and dead at 13.2.
3. **The exact runtime gate is the symbol, not a version.** cuSOLVER's own
   version is 12.2 while the toolkit is 13.2, and `cuDriverGetVersion` can
   exceed the installed toolkit (newer driver, older toolkit), so neither
   number maps to "does `cusolverDnXsytrf` exist". `culib()` answers the
   question directly, and rstsr-cuda's default `fallback-dynamic-loading`
   makes cudarc emit its `dynamic-loading` cfg, so `culib()` is available.

## Q1 — the gating mechanism

(a) **The const, plus a symbol probe where it can help** (no new features):
`const BINDING: u32 = cudarc::driver::sys::CUDA_VERSION`, a cached
`has_symbol("cusolverDnX<name>")`, and one helper
`api_available(min: u32) -> Result<bool>` = `min <= BINDING && symbol_present()`
(the second conjunct only when cudarc built with `dynamic-loading`).
Compile-time for the common case, exact under skew, zero feature surface.
(b) **Mirror cudarc's version features** (`cuda-13040 = ["cudarc/cuda-13040"]`,
19 of them) and gate with `#[cfg(feature = "cuda-13040")]`. Mechanically
works, but: the features do not see `from-build-system`, so under the default
they are all off and the gated code is invisible — the opposite of the intent;
`--all-features` (already used by the workspace) enables every version at
once; unification makes a single dependent's pin sticky for the whole graph.
(c) **An own `build.rs`** repeating cudarc's probe and emitting a private cfg.
The only route if the const were unavailable; it duplicates cudarc's
precedence rules and can silently disagree with the headers in use.

Recommend (a). The owner's "cargo feature, by default
`cuda-version-from-build-system`" is what cudarc already does — rstsr-cuda's
dependency lists `cuda-version-from-build-system` and the `docs` feature pins
an explicit version for docs.rs — so (a) delivers the intent with one const
instead of 19 forwarded features.

## Q2 — which gate is authoritative when build and runtime disagree

The two exist for different failures: the const catches "the toolkit this was
built on does not have the symbol" (it cannot), the probe catches "built on a
newer toolkit than the loaded library" (the wheel case).

(a) both must agree — the helper above; the probe short-circuits when the
const already says no, so a 13.2 build never pays a `dlsym`.
(b) the probe alone — correct in every case, one `dlsym` per routine per
process even when the const would have answered.
(c) the const alone — cheapest, and the only thing available under
`dynamic-linking` (no `culib()`); wrong for a newer-build/older-runtime
binary.

Recommend (a), with the probe compiled out under `dynamic-linking` (there the
symbol is resolved by the loader, so a mismatch is a load-time error, which
is honest).

## Q3 — what happens when the X route is unavailable at runtime

(a) fall back to the legacy route silently, as documented policy.
(b) fall back and log once behind the existing `launch_trace` flag.
(c) refuse with `UnImplemented` and the floor in the message.

Today only (c) exists, as the `HERMI && T::IS_COMPLEX` refusal. With a
second route in the tree, (a) or (b) is the point of having the gate. For a
routine with no legacy route at all (`Xpolar`/`Xstedc` — not in this
campaign) (c) is the only answer.

Recommend (a) for the dual-route case, (c) otherwise, and the floor stated in
the routine's translation doc.

## Q4 — does the gate supersede R7's three-tier route rule

R7 says: ungated X → X; gated X with an ungated legacy → legacy (reason in
the doc); both gated → compile-time branch. With the gate available, tier 2
becomes "X when the build *and* the runtime have it, legacy otherwise", which
is a rewrite of settled translations. Candidate rewrites:

- `sygvd`: `Xsygvd` is 13.2-gated and this toolkit is 13.2, so the X route
  would be live *here* — the settled legacy `?sygvd` translation would be
  replaced by or joined with an X route, and the pair would be testable on
  this box.
- `sytrf`: `Xsytrf` is 13.4-gated, so the X route is dead here; it would need
  its own composition in `sysv` (X gives `i64` pivots directly, no `astype`,
  so the two routes differ in more than the call).
- `geev`/`eig` (12.6): X-first when it lands, instead of legacy-first.
- `larft` (12.4/12.5), `polar`/`stedc` (13.2): not in this campaign.

(a) keep R7 as the default and add a second route only where the legacy route
is worse for a real user (today: `sytrf`'s Hermitian gap, see Q7) — the
campaign's shape does not change;
(b) apply "X whenever available" uniformly, rewriting `sygvd` and any other
gated routine that lands — more work, more routes to test, R7 tier 2 retired;
(c) leave the gate as infrastructure only, with no second route in this PR —
the smallest change, and the machinery is proven by unit tests.

Recommend (c) for this PR plus (a) afterwards: the gate is a small, isolated
addition; the second routes are separate translations and deserve their own
commits.

## Q5 — file naming (`xpotrf.rs` vs `potrf.rs`)

The owner's split names a file by the API it calls. It collides with the
`driver-translation-parity` ratchet, whose core invariant is *same tree, same
names* as the CPU (`src/driver_impl/cusolver/solve/potrf.rs` ↔
`driver_impl/lapack/solve/potrf.rs`), checked by
`tests/entry_develop/test_path_parity.rs` in both directions.

(a) owner's split for every routine: rename today's X-routed files
(`potrf.rs` → `xpotrf.rs`, `syevd.rs` → `xsyevd.rs`, `sytrs.rs` →
`xsytrs.rs`, …), and teach the ratchet to strip an `x` prefix when mapping.
Cost: every existing translation renamed, one new mapping rule, and the
"extra route" files still need a dispatch site — two files cannot both
implement the seam trait.
(b) split only where two routes exist: `<name>.rs` keeps the CPU name, the
seam impl and the gate; `x<name>.rs` holds the extra X route's functions.
Single-route routines (including today's X-only `potrf`/`syevd`) keep the CPU
name, with their module doc stating which API they call. Ratchet unchanged;
the `x` prefix means "an X route that is not the file's primary one".
(c) one file per routine, both routes inside, `x<name>_*` / `<name>_*`
function names. No new files at all, no ratchet change; the route is visible
one level down, not at the file name.

Recommend (b): it gives the owner's signal exactly where a reader needs it
(two routes in one routine) and costs nothing in the ratchet.

## Q6 — the route that cannot run on this box

Under (a)/(b) of Q1, a gated routine's X path is unreachable on 13.2 and its
legacy path is unreachable on ≥ 13.4, so one of the two is always untested
here.

(a) a test-only override (`RSTSR_CUDA_GATE=force-legacy` / `force-x`) read by
the helper, so the legacy path can be exercised on this box (and the X path
would panic, which is the correct signal);
(b) no override; the unreachable path carries a "not exercised here" note in
its module doc;
(c) no second route at all (Q4 (c)), which sidesteps the question.

Recommend (a) restricted to `RSTSR_DEV` builds: the legacy-forced run is a
real regression test for the fallback, and it is the only way to test the
fallback before a 13.4 box exists.

## Q7 — the Hermitian complex route (`Xhetrf` + `Xhetrs`, 13.4)

The gate makes the D16 gap expressible: at 13.4, `Xhetrf` factors the
Hermitian complex form and `Xhetrs` solves it, so `ldl` and
`solve_symmetric` could serve c64 HM by selecting that route when available
and refusing otherwise.

(a) write it now behind the gate — correct by construction, dead and
unverified on this box, no test that runs here;
(b) keep the refusal, write the route when a 13.4 toolkit is available
(the follow-up campaign);
(c) write it now *and* keep it in the docs as unverified.

Recommend (b): the refusal is already tested and honest; an unverifiable
factorization route is exactly the kind of code this project's policy keeps
out until it can be exercised.

## Cost of the recommendation (Q1 (a), Q3 (a), Q4 (c), Q5 (b), Q6 (a), Q7 (b))

- `src/cusolver_wrap/version.rs`: the const, a cached per-symbol probe, the
  helper, the test-only override — under 100 lines with unit tests.
- No new cargo features, no build script, no dependency change.
- No translation renamed, no ratchet change; the gate is proven by unit tests
  that force each branch of the helper.
- R7's tier rule stands for this PR; Q4's rewrite decision is deferred to the
  commits that introduce the second routes.

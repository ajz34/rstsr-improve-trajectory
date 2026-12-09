# Grill R9 — where the CUDA version comes from (Q1 revisited)

Status: open, awaiting the owner. Q1's answer is transcribed below; the
remaining rounds' questions keep their shape (see "What this changes").
Branch `261209/cuda-linalg-rest` is at `661b8e81`, tree clean.

## The answer (owner, 2026-12-09), transcribed

> Q1: I think that, the `"cuda-version-from-build-system"` of
> crates-device/rstsr-cuda/Cargo.toml is not a good option and should be
> changed. This is a problem introduced before, and exposes its problem now.
> The API user may wish to specify a fixed version, to override the cudarc's
> version. And so, I may think that we at rstsr defines the cudarc's feature
> to be from-build-system is not well-defined. However, I'm not sure if
> `"fallback-dynamic-loading"` can be an enforcement; it usually does not
> hurt for almost all users.
>
> Will this answer changes the other question's shape?

## What this changes

Q1 was asked as a three-way choice of *mechanism*; the answer turns it into a
*declaration* question plus a rule, and Q1's mechanism half is settled by the
measurements already recorded in R8:

1. **Declaration** — who decides the version, and how a user overrides it:
   `cudarc`'s feature list, forwarded. This is the owner's point: a hardwired
   `cuda-version-from-build-system` on the dependency takes the choice away
   from the API user.
2. **Truth** — what the code branches on: `cudarc::driver::sys::CUDA_VERSION`,
   which reflects the *resolved* version for all three sources
   (`CUDARC_CUDA_VERSION`, an explicit feature, the nvcc probe).
3. **Runtime** — the symbol probe, for a binary built on a newer toolkit than
   the loaded library.

The rule that falls out, and the one place the original wording needs
amending: **the features declare intent, the const is the truth, the probe is
the runtime**. `#[cfg(feature = "cuda-13040")]` inside rstsr-cuda's *code*
must not be used — it would be a second source of truth that silently
disagrees whenever `CUDARC_CUDA_VERSION` or a user's pin selects another
version. Code branches on the const; features only forward to cudarc.

Q2, Q3, Q5, Q6 and Q7 keep their recommendations unchanged (R8 §Q2-Q7): the
authority question, the fallback semantics, the file naming, the untestable
route and the `Xhetrf` route do not depend on where the version number comes
from. Q4 keeps its recommendation (infrastructure in this PR, second routes in
their own commits) and gains one argument on each side: a user who pins 13.4
legitimately expects the X routes, but those routes would still be untestable
on this box.

## Q1a — the declaration

(a) **Move the choice to rstsr-cuda's own features** *(recommended)*: drop
`"cuda-version-from-build-system"` from the `cudarc` dependency line, and
declare

```toml
[features]
default = ["cuda-version-from-build-system"]
cuda-version-from-build-system = ["cudarc/cuda-version-from-build-system"]
cuda-11040 = ["cudarc/cuda-11040"]
# … all 19 of cudarc's version features …
cuda-13040 = ["cudarc/cuda-13040"]
```

`cudarc`'s precedence is env var > explicit version feature > build-system
probe, so a user overrides the default *without* `--no-default-features`
(`features = ["cuda-13040"]` beats the default probe; `CUDARC_CUDA_VERSION`
beats both).
(b) **No default** — a bare `rstsr-cuda` dependency then fails in cudarc's
build script with a message that names cudarc's features, not ours. Explicit,
but a poor first-run experience.
(c) Keep the hardwired feature — the owner has rejected it.

## Q1b — which crates expose the features

(a) **`rstsr-cuda` and the `rstsr` facade** *(recommended)*: the facade is what
downstream users depend on, so `cuda = ["dep:rstsr-cuda"]` plus 19 forwarding
lines (`cuda-13040 = ["rstsr-cuda/cuda-13040"]`). Users who never touch the
facade are unaffected.
(b) `rstsr-cuda` only: downstream users would have to add `rstsr-cuda`
themselves to pin.

## Q1c — the mirror's breadth

(a) **All 19** *(recommended)*. A pin is a user's promise; a partial mirror
silently removes versions (`cuda-12090` and friends). Cost: 19 one-line
features, no logic.
(b) Only the versions the code branches on (12.4, 12.6, 13.2, 13.4): fewer
lines, but a user on 12.9 cannot pin.

## Q1d — `fallback-dynamic-loading` as an enforcement

Keep it on the `cudarc` dependency (*recommended*, the owner's lean): it is
what makes the runtime symbol probe possible — the gate for a binary built on
a newer toolkit — and it is what lets the crate load without a toolkit at
build time. It costs nothing to users who never notice it, and the one user who
wants another linking mode still can: `rstsr-cuda/dynamic-linking` also
forwards `cudarc/dynamic-linking`, `cudarc`'s build script does not panic on
that pair (its panic covers `dynamic-loading` × `dynamic-linking`, not
`fallback-dynamic-loading` × `dynamic-linking`), and dynamic linking wins
there. Consequence for the gate: the symbol probe is compiled only when
rstsr-cuda's own `dynamic-linking` is off; in the link-time mode the const is
the whole gate.

Confirm, or name the linking modes that should become user-visible instead.

## Q1e — the `docs` pin

Today `docs = ["cudarc/cuda-12060"]` exists so docs.rs (no toolkit) never runs
nvcc. Under (a) it becomes `docs = ["cuda-12060"]`, and the pin still works:
`cudarc` checks explicit features before the probe, so `--features docs` (with
default features on) resolves to 12.6 and the probe is skipped.

(a) keep 12.6 *(recommended — docs.rs only needs a stable ABI, not a new one)*
(b) bump the pin to the version the code's gates mostly assume.

## Cost of the recommendation

- `rstsr-cuda/Cargo.toml`: +20 feature lines, one line removed from the
  `cudarc` dependency; `rstsr/Cargo.toml`: +19 forwarding lines.
- No build script, no dependency added, no code change beyond wrapping the
  symbol probe in `#[cfg(not(feature = "dynamic-linking"))]`.
- Nothing in the gate module depends on the feature names.

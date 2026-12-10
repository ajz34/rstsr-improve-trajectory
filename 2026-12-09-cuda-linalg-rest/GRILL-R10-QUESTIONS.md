# Grill R10 — the gate, the names, and the 13.4 routes (what landed)

Status: open, awaiting the owner. R9's questions are answered below as
background (the owner's ruling, transcribed); the questions that remain are
about what the answer *produced*, not about the answer itself.

Branch `261209/cuda-linalg-rest`, at the two commits this round produced on
top of `cecdea3b`:

| commit | content |
|---|---|
| `2771b0ba` | Q5(a): `xpotrf.rs` / `xsytrs.rs` / `xsyevd.rs`, the ratchet taught the prefix, skill R1 and §9 amended |
| `b130d153` | Q1/Q2/Q6/Q7: `cusolver_wrap/version.rs`, `Xsytrf` + `Xhetrf` + `Xhetrs`, `sytrf`/`sysv` dispatching, both arms tested |
| `cb2e5673` | the correction: cudarc's declarations are `cfg`-gated per version, so the six affected symbols are resolved by `x_symbol.rs` and `version.rs` shrinks to `route.rs` (the pin) |

## The answer (owner, 2026-12-09), transcribed

> Q1a-e: Follow your recommendation. Q5: (a). Q6/Q7: I installed and
> superseeded to 13.4, leave 13.2 still in /usr/local.
>
> Others follow your recommendation.

Reading it into the plan: the version features are mirrored on both crates
(19 of them), `cuda-version-from-build-system` is the default and
`fallback-dynamic-loading` stays enforced (both landed in `cecdea3b`); the
`x<routine>.rs` / `<routine>.rs` split is the file naming (`2771b0ba`); the
Hermitian complex route is implementable and testable (13.4 is the toolkit
under test, 13.2 remains installed — both were exercised below); and Q2's
"the two gates must agree as far as possible" is answered in the only way the
measurements allow (see Q1 below).

## What landed, and what it measured

1. **The build const is not a ceiling, but cudarc's declarations are a
   floor.** A binary built for 13.2 called `cusolverDnXhetrf` (a 13.4 entry)
   and computed the right answer — through a symbol pointer, because cudarc
   *does not declare* the 13.4 entries unless its own build resolved 13.4
   (`#[cfg(any(feature = "cuda-13040"))]`; 504 `cfg`s in
   `cusolver/sys/mod.rs`, which an earlier measurement of this round read as
   zero and this round corrected). So a caller has two problems, not one: the
   code may not compile (declaration), and the library may not export
   (availability). Both are answered by not going through the gated
   declaration: `cusolver_wrap::x_symbol` resolves the six affected symbols
   itself (one cache per entry, prototypes copied from the current headers)
   and calls them through function pointers, so the **loaded library is the
   only input** in the default `dynamic-loading` mode; `dynamic-linking` links
   the same prototypes instead, which is that mode's contract. Verified: the
   crate now compiles under `docs` (12.6), `cuda-13020` and `dynamic-linking`,
   which it did not before `cb2e5673`.
2. **The Hermitian complex form now works on 13.4 and is still refused on
   13.2.** `ZHESV` on `A = [[2, 1+i], [1-i, 3]]`, `b = (1, 0)` returns
   `(0.75, -0.25+0.25i)` exactly (det 4), through `Xhetrf` + `Xhetrs`; the
   `Xsytrf`/`Xsytrs` pair answers the symmetric form `(0.45+0.15i, -0.1-0.2i)`
   (det `6-2i`) — the two forms are different factorizations of different
   operands and neither is the other's answer. Both arms are tested on this
   box by pinning the gate (below), so the legacy fallback and the refusal do
   not go untested just because this machine selects the generic arm.
3. **`--all-features` is a hard compile error now** (measured, then again with
   a throwaway crate): two cudarc version features at once redefine
   `cudarc::driver::sys::CUDA_VERSION` (`E0428`). The clippy workflow already
   spells three commands instead of one `--all-targets --all-features`
   (`cecdea3b`); no other workflow used it.
4. **A pin over a mirror feature resolves as intended**: `cargo check
   -p rstsr-cuda --features cuda-13020` builds with the default
   `cuda-version-from-build-system` also on, and cudarc's resolution takes the
   explicit version (its precedence rules), i.e. one `CUDA_VERSION` arm.

## Q0 — the correction above, for the record

The first two commits of the round assumed cudarc's bindings compile every
generic entry at any version, which is what R8's measurement said. It is
false; `cb2e5673` is the fix. The design that comes out of it is smaller than
the one R8 proposed: no version number is compared anywhere in the default
mode, one symbol cache per entry, and the pin (`RSTSR_CUDA_GATE`) is the only
other input. R8's Q1 recommendation ("features declare intent, the const is
truth, the probe is runtime") becomes: features still declare intent, but the
truth is the library's export table, and the const is not consulted at all.

## Q1 — is an environment knob acceptable policy?

`RSTSR_CUDA_GATE=x|legacy`, unset = `auto`, read once per process, pinned in
tests through a `#[cfg(test)]` thread-local so an arm can be exercised on a box
that selects the other one.

*Recommendation: yes, as a diagnostic/test knob, documented as "not part of
the API contract".* Precedent exists (`linalg_check_info`). The alternative is
a public `set_route` API, which makes a library-global policy the user's
problem in every call. If the owner prefers no env knobs at all, the tests
lose the pin and the legacy arm goes untested here (and Q3 below gets no
test).

## Q2 — the seam's pivot width

D3 says "pivots keep the called library's width at the device tier". The seam
(`CusolverSytrfDriverAPI`) keeps the CPU builder's `ipiv: Tensor<i32>`, so the
generic arm **narrows** `i64 -> i32` (the values are indices into `1..=n`) and
the legacy arm widens for `Xsytrs`. Both conversions are one tiny kernel.

*Recommendation: keep it.* The alternative is changing the builder and all
its aliases to `i64`, which is a public-surface change for a detail, and the
CPU's `?sytrf` hands back `i32` (`D3`'s "public tensor keeps the CPU's width").

## Q3 — the public behaviour now depends on the loaded library

`CHESV`/`ZHESV` and `SYTRF_<T, true>` answer on 13.4 and raise
`UnImplemented` on 13.2. The *result* never changes (right answer or an
error), but the same binary behaves differently on two machines.

*Recommendation: accept, and document it in `linalg/doc.md` + the builder
docs (done).* The alternative — refusing the Hermitian form everywhere unless
a feature asserts 13.4 — makes the API uniform at the cost of refusing a
working call on the owner's machine, and the refusal message already names the
missing symbol.

## Q4 — `sygvd` stays legacy; should it now follow the gate?

R7 tier 2 ("X gated, legacy ungated -> legacy") predates the gate. `Xsygvd`
needs 13.2, so on this box it exists; `sygvd` still calls the typed entries.

*Recommendation: leave it for now, as its own commit after the campaign's
routine twins land.* The gate makes the switch a two-line change per routine,
but each such switch wants its own test (the typed and generic entries differ
in the `params` argument and the workspace shape).

## Q5 — `ldl`'s `hermitian` flag follows the route

`ldl` (not yet wired, C5) must tell its split kernel whether to conjugate
(`L D L^T` vs `L D L^H`). With the gate, the answer depends on which
factorization `sytrf` took: `Xhetrf` for the Hermitian complex form on 13.4,
the symmetric typed entry on 13.2. On the CPU, complex `?sytrf` is always the
symmetric one.

*Recommendation: the device `LDL_` builder takes `hermi` from the same gate as
the translation, and the entry documents that complex `ldl` is the symmetric
form on 13.2 and the Hermitian one where the library has `Xhetrf`.* The
alternative (always symmetric) would leave the 13.4 factorization unused and
the 13.2 answer intact; the alternative (expose the choice to the caller) adds
a parameter the CPU has no counterpart for.

## Q6 — does the CI shape stand?

Three clippy commands (workspace minus the two CUDA crates, `rstsr` with
`cuda,cutensor,linalg,sci,faer`, `rstsr-cuda` with
`alloc_trace,cutensor,docs,faer,launch_trace`). The version features are never
enumerated: one version feature is the default's job, and two are a compile
error. A future `--all-features` job would have to exclude them by name, which
cargo cannot do.

*Recommendation: keep the three commands; add nothing.*

## Q7 — remaining campaign order

The plan's remaining items are unchanged: routine twins
(`gesv, getrf, getri, geqrf, orgqr, gesvd`), 16 conformance bodies, the
`ldl`/`solve_symmetric` entries (C5), the close-out (ratchet trims, docs,
full suite, one PR). Q4's answer (infrastructure first, second routes in their
own commits) put the gate and the `sytrf`/`sysv` routes in this PR; the
remaining routine twins are the next commits.

*Recommendation: proceed as planned; the 13.4 routes for `sygvd`/`gesvd`/
`getrf` follow the campaign as separate commits (Q4).*

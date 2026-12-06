# Grilling: rstsr-ffi binding style → current cudarc style

Initiating prompt from the owner, 2026-12-06 (verbatim, screen message):

> /grill-me I'm considering changing rstsr-ffi style to current cudarc
> style. I need to think of what I need to decide, is there any API
> breaking changes may occur, and if a transfer documentation guide can be
> generated (notice that I'm not only maintaining rstsr-ffi, but some other
> ffi). Can record into trajectory repository.

Lead-in task of the same session (verbatim), answered before the grill
started — result in `FACTS.md` §1:

> You are going to check if current rstsr-ffi style is following old
> cudarc. If my memory correct, cudarc used to be something like current
> rstsr-ffi.
> You are going to do following task first: update ~/Git-Repo/cudarc, and
> main branches of this workspace.

`~/Git-Repo/cudarc` does not exist; the checkout is `~/Git-Others/cudarc`
(its HTTPS origin hangs on this machine; fetched over SSH). cudarc and the
`main` branches of `rstsr`, `rstsr-agents`, `rstsr-book`, `rstsr-ffi` were
already level with their upstreams. Repository states are in `FACTS.md`.

## Standing constraints carried in

- rstsr-ffi is types-only by design (its readme: no safe wrappers). The
  device layer in rstsr (`crates-device/*`, `rstsr-blas-traits`) owns
  linking and every safe wrapper.
- "FFI lives in rstsr-ffi only": a missing binding is a generator patch +
  regeneration + rstsr-ffi commit; hand-written `extern "C"` in rstsr was
  rejected as breaking the `ilp64` / `dynamic_loading` stories
  (`../2026-11-28-blas-matrix-functions/schur-family/GRILL-R1-QUESTIONS.md`).
- Owner-owned precedent: `hiprc` (`RESTGroup/hiprc`, the HIP/ROCm
  counterpart of cudarc) already uses the current cudarc style; its design
  grill is `hiprc/.agents/logs/261019-grill-init/hiprc-design-decisions.md`.
- dlpack-ffi's style was settled by an earlier grill
  (`../2026-10-03-dlpack-ffi/PLAN.md`): raw-only, newtype enums, a 72-line
  `scripts/bindgen.py`, committed output, no `build.rs`.
- rstsr code never cites decision ids from this repo (memory
  `rstsr-no-decision-ids-in-code`).

## Fact-finding fan-out (2026-12-06, before round 1)

Nine read-only agents were dispatched. Four reported (`cudarc-style`,
`ffi-tooling`, `trajectory-format`, `ffi-skills`); six died without a
closing message (`ffi-inventory`, `other-ffi-repos`,
`trajectory-conventions`, `trajectory-rules`, `other-ffi-a`,
`ffi-downstream`), and their scope was redone directly in the main
context. Everything the questions lean on is consolidated in `FACTS.md`.

# Grill: `eigh` / `eigvalsh` on CUDA — initial prompt

Recorded by the agent on 2026-12-06 from the owner's message that started
the grilling (verbatim):

> /grill-me You are going to plan the next linalg function, eig/eigh.
> - Still in this branch, but anyway, the trajectory can be a new directory.
> - eig/eigh different to previous function in that it have some T::Real
>   output, from signature.
> - We can drop syev driver if it does not have one; however, cuda have
>   jacobi driver, so you may need to help me out think of how to introduce
>   that driver, while cpu do not have one.
> - Note that you are also suggested to implement the generalized eigen
>   problem. If cuda does not have a binding, we may need to write one.

Context the grill builds on: the CUDA linalg tier of wave 1
(`rstsr-improve-trajectory/2026-12-03-cuda-linalg/`: `DECISIONS.md`,
`PLAN.md` §15 "After wave 1", the skill draft `skill-draft/cuda-linalg-translation/SKILL.md`
and the ADR draft `adr-draft/adr-0013-cuda-linalg-tier.md`, both still
unlanded), `COVERAGE.md` there (eigh = wave 3), and the three fact sheets
written for this grill: [`FACTS-cpu-eigh-surface.md`](FACTS-cpu-eigh-surface.md),
[`FACTS-cuda-tier-state.md`](FACTS-cuda-tier-state.md),
[`FACTS-cudarc-cusolver-bindings.md`](FACTS-cudarc-cusolver-bindings.md).

Convention (repo `CLAUDE.md`): the agent writes `GRILL-R<N>-QUESTIONS.md`;
the owner answers in `GRILL-R<N>-ANSWERS.md` (owner-owned — the agent never
creates or edits it); answers given on screen are transcribed into the next
round's questions file as agent-authored background.

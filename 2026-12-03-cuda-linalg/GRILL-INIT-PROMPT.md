# Grill: CUDA linalg tier — initial prompt

Recorded by the agent on 2026-12-03 from the owner's message that started
the grilling (verbatim):

> Discussion 3.3, driver tier: Please note that the CPU implementation
> tries to minimize memory consumption, while still give correct value.
> This is very important issue. I see you have somehow considered that, but
> please be very careful and try recover how CPU do with layout, overwrite
> behavior, explicit transpose, etc. The explicit transpose of c2r/r2c
> should be sufficiently efficient.
> For other parts, I feel that's good, or for my coarse glance probably
> okay.
> Probably I think that you can start /grill-me grilling session. I only
> read coarsely on discussion, so for details you should still re-ask me and
> make sure shared understanding.

Context the grill builds on: [`DISCUSSION.md`](DISCUSSION.md) (revision 2:
CUDA has its own driver tier — no CPU `*DriverAPI` impls, no shared
builders; only the `LinalgAPI` traits are shared; §3.3 now carries the
memory accounting recovered from the CPU tier) and
[`COVERAGE.md`](COVERAGE.md). Baselines in [`README.md`](README.md).

Convention (repo `CLAUDE.md`): the agent writes `GRILL-R<N>-QUESTIONS.md`;
the owner answers in `GRILL-R<N>-ANSWERS.md` (owner-owned — the agent never
creates or edits it); answers given on screen are transcribed into the
next round's questions file as agent-authored background.

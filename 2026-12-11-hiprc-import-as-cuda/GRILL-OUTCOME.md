# Grilling outcome — hiprc's cudarc-compatible wrapper

Agent-authored record. Rounds: `GRILL-R1-QUESTIONS.md`, `GRILL-R2-QUESTIONS.md`,
`GRILL-R3-QUESTIONS.md`. All three rounds were answered on screen, so no
`GRILL-R<N>-ANSWERS.md` exists; the agent transcribed the answers into the
next round's file (rounds 1 and 2) and here (round 3).

## Answers, transcribed verbatim

Round 2 (tabulated in `GRILL-R3-QUESTIONS.md`):

> On double2 issue, I'm dispatcing another agent for fixing, and will be fixed
> before this feature to be implemented. We still continue grilling, excluding
> the double2 issue.
>
> Other answers follow your recommendation. And seems mostly good to me
> currently.
> Q2: Yes. This table should be explicit, minimized and rule-strict.

Round 3 (closing):

> Okay. Agreed on that. Write plan and not immediately implement.
> Also check recent commits from main branch.

Read as: round 3 confirmed as recommended (Q1 seven table rules, Q2
implementation defaults, Q3 decision complete, Q4 non-goals, Q5 stop at the
drafts); the agent writes the plan and drafts, implements nothing, and checks
the main branches first.

## What was then done

- Read hiprc `main`: two commits since the study baseline, PR #3
  (`0e84021`, the `double2`/bitfield/`c_char` fix) and PR #4 (`6563bde`,
  standalone generator workspace). rstsr `main` unchanged at `03c3af30`.
- Rebuilt the prototype on hiprc `6563bde`: compiles; rstsr-cuda error counts
  unchanged (12 at `cuda-12060`, 14 at `cuda-13040`). README "Refresh" section.
- Wrote `plan/`: the decision record draft, its wiring snippets, the README
  section, the crate and module docs, and the implementation plan.

## State

| item | state |
| --- | --- |
| Design | agreed; record drafted in `plan/`, not yet in hiprc |
| `double2` prerequisite | landed in hiprc (PR #3) |
| libloading 0.9 prerequisite | open |
| Generator pass, module, report, tests | not started |
| rstsr-cuda port | not started; sketch in `proto/` |

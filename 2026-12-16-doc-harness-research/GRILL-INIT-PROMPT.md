# Grilling: RSTSR documentation harness and first autonomous rollout

Initiating message from the owner, 2026-12-16 (verbatim):

> Good. This review is very concrete. Actually I think you considered much more
> better than what I have done on previous docs, and I will accept most of your
> considerations.
>
> I'm wondering is that a good time for a formal grilling session? Also notice,
> the documentation enhancement will be started as an agent automatic workflow,
> probably not human-in-loop at implementation. Take this into account.
>
> Also, some agent skills/styles/rules on rstsr usage, that I previously
> encountered in electronic structure program writing, at ~/ruaa_pack/, can be
> take as a weak reference on some points I personally think how to use (many of
> them was calibrating how AI performs).

Confirmation that started the grilling:

> Okay. Grilling session with trajectory's convention.

## What is being grilled

The transition from the completed preparation research in this directory
([README.md](README.md), [SYNTHESIS.md](SYNTHESIS.md), and
[findings/](findings/)) to an autonomous RSTSR documentation enhancement: which
recommendations become policy, what the first automatic delivery is, and what
the workflow may decide or change without a human in the loop. It is a
decision grilling, not new library research.

The repository convention applies:

- Questions are written to `GRILL-R<N>-QUESTIONS.md`, one round per file.
- Answers belong in `GRILL-R<N>-ANSWERS.md` in this directory. Answers files are
  user-owned; the agent must never create, edit, overwrite, or delete them.
- If answers arrive on screen, the agent transcribes them into the next round's
  questions file as clearly-marked agent-authored background, never into an
  answers file.
- `GRILL-OUTCOME.md` records the agreed outcome when the frontier is empty.

## Standing context

- The research baseline is RSTSR commit `ee3caaab` (workspace
  `0.11.0-alpha.1`, clean tree). The user-book metadata still says `0.3.5`;
  docs.rs "latest" is `0.10.4`.
- RSTSR `main` has moved since the snapshot: at round 1 it is `78c4c311`, seven
  commits after `ee3caaab`. The new commits include the HIP/ROCm backend
  (`rstsr-hip`, PR #208), and the repository readme now documents CUDA and HIP.
  The user book has not been updated for those devices. Implementation must
  re-baseline before dispatching work.
- The user said the documentation enhancement will be started as an agent
  automatic workflow, probably without a human in the loop during
  implementation. This grilling does not start that workflow; the automated
  workflow requires its own explicit request.
- The RUAA agent materials were reviewed as a weak reference for how the owner
  uses RSTSR and how AI performs there. They are calibration/evidence only, not
  RSTSR policy, and their own guidance says it is for human-in-the-loop work
  rather than agent-automatic work.
- No documentation implementation, branch, or tracked RSTSR change has started
  from this research directory.
- The report and its findings are dated snapshots. Version-sensitive claims
  must be re-checked at implementation dispatch.

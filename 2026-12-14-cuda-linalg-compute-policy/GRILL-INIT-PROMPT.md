# Grilling — initial prompt

Date: 2026-12-14

User prompt (verbatim):

> With the last commit (PR) of rstsr, and from the previous trajectory discussion, you are going to see if there future tasks that may related to gemm policy change, especially on linalg routines.
>
> For this round, I think we can accept your 4 steps scheme; but note we are not going to complete your task 4 at now (unimplemented linalg/blas not going to introduced here).
> /grill-me This will be a new entry in trajectory. You can grill me on decisions of this task.

## What is being grilled

Extending the runtime compute-policy framework landed in PR #198 (`3912c647`, ADR-0016) to the
existing `rstsr-cuda` linalg routines (`trsm`, cuSOLVER `X` + legacy drivers, `?syrk` revisit,
composite entries `pinv`/`matrix_power`), plus the directly coupled hardware probes, calibration,
and observability surface. Unimplemented linalg/BLAS routines (`eig`/`eigvals`, `expm`, `lstsq`,
`gemv`, `syhemm`, batched tier, etc.) are explicitly out of scope for this round.

Nothing outside this trajectory directory has been modified. No implementation has started.

## Convention

Per `CLAUDE.md` of this repository: questions live in `GRILL-R<N>-QUESTIONS.md`; answers are
user-owned and go in `GRILL-R<N>-ANSWERS.md` (the agent never creates or edits an answers file).

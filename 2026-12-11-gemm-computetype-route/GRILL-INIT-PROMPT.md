# Grilling — initial prompt

Date: 2026-12-13

User prompt (verbatim):

> Okay. Follow the previous considerations, you are now going to /grill-me on implementing GEMM routing.
> Follow trajectory convention.

## What is being grilled

The **implementation** of the GEMM compute-policy routing designed in
[`DISCUSSION-UNDERSTANDING.md`](DISCUSSION-UNDERSTANDING.md) (revision 3). The design model is settled;
this grilling stress-tests the decisions that turn it into code in `rstsr-cuda`: venue, staging, public
names and shapes, behaviour on non-fitting rules, verification and tracing surface, scope of the first
change, tests, and documentation.

Nothing outside this task directory has been modified. No implementation has started.

## Convention

Per `CLAUDE.md` of this repository: questions live in `GRILL-R<N>-QUESTIONS.md`; answers are
user-owned and go in `GRILL-R<N>-ANSWERS.md` (the agent never creates or edits an answers file).

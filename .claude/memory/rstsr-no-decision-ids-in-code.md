---
name: rstsr-no-decision-ids-in-code
description: "OWNER RULE, violated twice: rstsr code/tests/crate docs must not cite trajectory ids or plan vocabulary (D27, P8, wave 1, phase 4, grill, owner's addition) — run the grep before saving any patch; the owner reads every comment"
metadata:
  type: feedback
---

Comments, docstrings, test names, attribute reasons and `.md` files inside the
rstsr repos must not reference ids minted in `rstsr-improve-trajectory`
(`D29`, `P0`/`P8`, `patch-1`) **nor the plan vocabulary** ("wave 1", "phase 4",
"grill R2", "the owner's addition", "probe P8", a task's `COMPUTE-MODES.md`).
Those mean nothing to a reader of the published crate and rot as soon as the
numbering moves.

State the rule itself in the code instead. Example from the GEMV dispatch work:
`/// for vector-shaped products (D29, scoped rule)` had to become
`/// for vector-shaped products`, with the reasoning left in the batch-loop
comment. Cite ids only in this repo's `DECISIONS.md` and in the handoff text.

**Violated twice** — GEMV (2026-11), then CUDA linalg phase 3b (2026-12-04):
~45 occurrences across 20 files, *including committed phase-2 files*
(`cublas_wrap/error.rs` `#[allow(dead_code)] // … wave-1 phase 4`,
`cusolver_wrap/math.rs`, `doc.md`). Owner, verbatim: *"the code in rstsr
should not record decision numbers like `D27` directly in code."*

Why it keeps happening: the comments are written *while* the plan is open, so
the plan's vocabulary leaks in by default; and a note that only restates the
rule did not stop the second time.

How to apply:
1. Before implementing from a planned task, re-read this note; write comments
   as if the task directory does not exist.
2. **Before saving a patch / proposing a commit**, run over the touched crate:
   `grep -rnE "\bD[0-9]{1,2}\b|wave|phase|probe P|grill|owner" src tests
   --include=*.rs --include=*.md --include=*.toml | grep -v _owner` and fix
   every hit — committed files from earlier phases of the same task too.
3. A stale `#[allow(dead_code)] // <plan reason>` is the same smell: drop the
   attribute and let the compiler say whether it is still needed (that is how
   a never-used `is_available` surfaced).

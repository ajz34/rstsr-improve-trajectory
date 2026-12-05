---
name: owner-keeps-cpu-shape-of-entries
description: The owner turned down a CUDA-only loop for the linalg entries even at 2.8–3.9× on small stacks (D50, 2026-12-05) — "keep CPU shape at now is still important issue"; stack performance must come from inside builders or from a new entry, not from a rewritten entry loop
metadata:
  type: feedback
---

Ruling (verbatim, 2026-12-05, on the lean-host-path report that offered
host 16.6 → 5.7 µs per matrix for the price of "the `potrf` entries' loop is
no longer the CPU's loop"): *"Well okay, I think that we revert the current
code, I still feel keep CPU shape at now is still important issue."*
Record: `2026-12-03-cuda-linalg/DECISIONS.md` D50.

- For the owner, a device entry staying the line-for-line twin of the CPU
  entry outranks a measurable speed-up of that entry — at least in this wave
  ("at now"), where the twins are what makes the CUDA linalg entries
  reviewable against the CPU.
- So do not spend effort on a faster *entry* loop. When a stack of small
  matrices is host-bound, the acceptable shapes are: cheaper pieces *inside*
  the builder the entry already calls (O2 (c): no scratch upload, no info
  memset — the entry's text does not change), or a **new** entry/builder
  (batched `potrf`) offered as its own decision.
- Reporting such an option: give the number and the shape price side by
  side, keep the trial out of the committed tree, and expect "keep the CPU
  shape" unless the gain is a different order of magnitude.

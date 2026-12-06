---
name: subagent-survey-failures
description: Dispatched survey sub-agents can die with "failed before it finished, left no closing message" — six of nine in one session, cause not visible; keep delegations narrow, never block a grill on them, redo small lookups directly
metadata:
  type: feedback
---

Seen 2026-12-06 (FFI binding style grill): nine read-only survey agents were dispatched in three waves; six died silently (`ffi-inventory`, `other-ffi-repos`, `trajectory-conventions`, `trajectory-rules`, `other-ffi-a`, `ffi-downstream`), four reported (`cudarc-style`, `ffi-tooling`, `trajectory-format`, `ffi-skills`).

- The cause is not visible from the parent side. The first hypothesis ("they read large documents in full") does not explain it: three of the dead ones were already under hard "grep and `sed -n` ranges only, report ≤150 lines" rules. Splitting a dead agent's task in two did not reliably help.
- What worked: every agent that finished had a narrow, single-subject scope and explicit output cap; and the main context redoing a small lookup (one `CLAUDE.md`, one `ls | grep` survey of three repos) took one tool call and always succeeded.
- Practice: dispatch sub-agents for large independent *reports*, state hard reading rules and a line cap, and say which agent each fact came from; when one dies, do not redispatch the same task a third time — do it directly with `ls`, `wc -l`, `grep -n`, `read` with a `limit`.
- Never let a pending or dead agent block a grilling round: ask the frontier that does not depend on it, and record late facts as a dated amendment in the next questions file.

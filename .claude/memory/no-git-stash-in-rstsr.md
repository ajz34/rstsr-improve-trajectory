---
name: no-git-stash-in-rstsr
description: "Never run `git stash` / `git stash pop` in the owner's rstsr clone: it holds long-lived WIP stashes (5 entries on 2026-11-27). A stash on a clean tree saves nothing (exit 0), and a paired pop then releases an OLD stash into the tree. For A/B compile checks use a scratch edit + revert or `git worktree`."
metadata:
  type: feedback
---

Incident (2026-11-27, after pushing PR #175): to bisect a clippy failure I ran
`git stash -q && ... ; trap 'git stash pop -q' EXIT` in the rstsr clone. The
tree was clean (the fix was already committed), so `git stash` printed "No
local changes to save" and returned 0 — the trap's pop then applied the
owner's `stash@{0}` (`261008/rem-edits`, a rem-remainder WIP) onto the branch,
with conflicts in two `op_ternary_arithmetic.rs` files.

Recovered with `git stash list --format='%H %gd %s'` before/after +
`git reset --hard HEAD` (the pop keeps the entry on conflict, so nothing was
lost; the list was verified identical).

Rules:

- the rstsr clone is the owner's working repo: their stashes are not
  scratch space — do not create, pop, drop, or apply stashes there;
- for a temporary revert (A/B compile check) edit the file and restore it
  with the `edit` tool or `git checkout -- <file>`, or use a separate
  `git worktree` under `/tmp`;
- if a stash is ever used by explicit instruction, compare
  `git stash list --format='%H %gd %s'` before and after, never pair a
  blind `pop` with a `stash` whose success was not checked.

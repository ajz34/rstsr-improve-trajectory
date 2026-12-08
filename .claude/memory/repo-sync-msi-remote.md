---
name: repo-sync-msi-remote
description: rstsr-improve-trajectory syncs machines through the `msi` tailscale remote; both machines commit on main independently, so sync = fetch both, merge `msi/main` (after checking it contains origin/main), resolve the recurring MEMORY.md top-insertion conflict as a union, push to both remotes
metadata:
  type: project
---

2026-12-08 sync. Remotes: `origin` =
`git@github.com:ajz34/rstsr-improve-trajectory.git`, `msi` =
`tailscale-msi:rstsr_pack/rstsr-improve-trajectory`. Both machines commit to
`main` independently (this repo allows autonomous commits), so after a few
days local `main`, `origin/main` and `msi/main` all diverge from the last sync
merge (the previous one was `897705f3`, 2026-11-30). As of this sync the local
line held 87 CUDA commits, origin held 27 FFI/oneMKL commits, and `msi/main`
was origin's line plus `1c5df9cc`.

Procedure: `git fetch --all --prune`; check
`git merge-base --is-ancestor origin/main msi/main` (true here) and merge the
superset remote with `git merge --no-ff msi/main`; push `main` to both remotes
(fast-forward on each). No rebase: the two lines touch disjoint trees apart
from the index.

The only recurring conflict is `.claude/memory/MEMORY.md`: both sides insert
their new entries at the top of the index, so the same hunk collides. Resolve
as a union - header once, both sides' new-entry blocks, the shared base tail
unchanged, one line per new memory file; where both sides reworded an existing
entry, keep the newer text. No other memory file conflicts, because each side
only adds files.

Known index debt (pre-existing, still open 2026-12-08): duplicate entries for
`rstsr-soundness-t1-unsafe-audit.md` and `cuda-device-basic-grill-closed.md`;
a stale `tmp-tmpfs-usrquota.md` line for a file that was never committed; and
`cpu-reference-default-order-must-match-device.md` /
`rstsr-argmax-integration.md` are not indexed.

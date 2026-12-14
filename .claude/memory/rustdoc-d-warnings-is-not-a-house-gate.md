---
name: rustdoc-d-warnings-is-not-a-house-gate
description: Measured 2026-12-14 — the rstsr gate (`cargo check -p rstsr-cuda --features docs`) does NOT run rustdoc's lint pass; `RUSTDOCFLAGS=-D warnings cargo doc --no-deps` shows 21 pre-existing errors on main (private-intra-doc-links to pub(crate) items, one unresolved link, table rows with `|` inside cells) and surfaced 6 that a feature branch had silently added; run it on a doc-heavy branch and diff against a `git stash` baseline of main rather than trying to fix the backlog
metadata:
  type: reference
---

Found in the docs step of rstsr branch `261214/cuda-linalg-compute-policy`
(commit `e1e5ffa4`).

- **The gap:** `cargo check --features docs` compiles, it does not lint
  documentation. The crate's `doc.md` pages are included via
  `#![doc = include_str!("doc.md")]`, so a broken intra-doc link or a
  malformed table is invisible to the whole house gate and only shows in
  the rendered book as a dead link or a truncated row.
- **The baseline:** at `main` (`3912c647`) `RUSTDOCFLAGS="-D warnings"
  cargo doc -p rstsr-cuda --features docs --no-deps` reports 21 errors —
  mostly `links to private item` from a public module doc to a `pub(crate)`
  function (`xpotrf_ffi`, `gesvd_work`, `orgqr_factor`, ...), one
  unresolved `[GEQRF_]`, and `route::gate`'s `RSTSR_CUDA_GATE=x|generic|legacy`
  cell that Markdown reads as extra columns. Fixing that backlog is a
  separate chore, not part of a feature branch.
- **The method that works:** run the command on the branch, `git stash`,
  run it on the base, `git stash pop`, and compare the `error:` *messages*
  (not the `-->` lines, which shift). Fix only the set the branch added:
  for a `pub(crate)` target either drop the link brackets (a plain code
  span) or make the item public; for a table cell escape `\|`; for a
  missing type link add a footer reference definition.
- **Cheap rule for doc.md authors:** never write `[`crate::...gate::...`]`
  from a module doc unless the target is `pub`; never put `|` inside a
  table cell unescaped; run the `-D warnings` doc build once per docs
  change.

---
name: rustdoc-d-warnings-is-not-a-house-gate
description: Measured 2026-12-14 — the rstsr gate (`cargo check -p rstsr-cuda --features docs`) does NOT run rustdoc's lint pass; `RUSTDOCFLAGS=-D warnings cargo doc --no-deps` shows 21 pre-existing errors on main (private-intra-doc-links to pub(crate) items, one unresolved link, table rows with `|` inside cells) and surfaced 6 that a feature branch had silently added; run it on a doc-heavy branch and diff against a `git stash` baseline of main; the 21-error backlog was cleared on branch 261214/cuda-linalg-compute-policy (79b5f071: 15 mechanical link-to-code-span edits), so a fresh main after that merge should be at zero — if a doc build shows errors again they are new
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
  cargo doc -p rstsr-cuda --features docs --no-deps` reported 21 errors —
  mostly `links to private item` from a public module doc to a `pub(crate)`
  function (`xpotrf_ffi`, `gesvd_work`, `orgqr_factor`, ...), one
  unresolved `[GEQRF_]`, and `route::gate`'s `RSTSR_CUDA_GATE=x|generic|legacy`
  cell that Markdown reads as extra columns. **All cleared on the branch**
  (`e1e5ffa4` the 6 it had added + `79b5f071` the 15 pre-existing, every
  one a link → code-span edit, zero code changes; owner approved the
  backlog fix once the fix was fully mechanical). After that merges, main
  is at zero and any new error is a regression — worth adding the doc
  build with `-D warnings` to the gate then.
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

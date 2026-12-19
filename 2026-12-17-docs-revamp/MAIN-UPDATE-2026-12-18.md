# Main update and docs-branch rebase

Status: COMPLETE on 2026-12-18. Local `main` and the documentation branch pin
are updated; the rebase and finalizer corrections are validated and committed.
The worktree is clean. No push occurred.

## Authorization

The maintainer explicitly authorized updating `main` and merging/rebasing it into
`261217/docs-revamp`, with a scout for contradictions and the finalizer for any
writing. Main chooses a linear rebase. No push or separate correction commit is
authorized.

## Fixed points

- Current branch HEAD before rebase: `919bf70e43f845fa219b6caf4c27a6f471d17322`
  (`rstsr-linalg-traits (docs): streamline eigen API exemplars`).
- Old documentation pin / merge-base:
  `bc55b5b4e8efd75be1b99155d507ed85d8c31d7e`.
- Local `main` before update: `78c4c3115bfd9fa350a9b7b2fc81af32306278b6`.
- Fetched `origin/main` and proposed new pin:
  `34914659fb5077b13de214f147a737f81c8eae2e`.

`git fetch origin` found the current remote ref already available locally. Main
verified that old local `main` was an ancestor and fast-forwarded the local ref
without changing the branch worktree: `78c4c311..34914659`. The documentation
branch remains at `919bf70e` and clean while the scout runs.

## Incoming scope

Seven incoming commits add CUDA/HIP `unique`, `isin`, `searchsorted`, stable
sort/argsort, take/put along axis, and normal-range `lstsq`, plus a core
broadcast-assignment fix and associated docs/tests. Incoming paths overlap the
branch's `traits_def.rs` and `cheatsheet_linalg.md` and touch core indexing/order
reference material and CUDA/HIP support docs.

Fresh DeepSeek `main-update-scout` is comparing the incoming source with all ten
branch documentation commits, including semantic contradictions that a clean Git
rebase would miss. The Kimi finalizer owns bounded documentation writes after the
rebase. Main owns Git operations, integration, and validation.

## Rebase and correction record

The scout approved rebase with two textual conflicts and bounded EN/ZH
corrections; its full report is `MAIN-UPDATE-SCOUT.md`.

The maintainer clarified that this side job needs no independent reviewers. Two
GLM agents started before that clarification were stopped and produced no review
report or edits. Future mapped zh-hans translation review is assigned to Kimi's
writing-style review in `SUBAGENT-POLICY.md`, not a separate GLM reviewer.

### Rebase result

The rebase completed successfully. New pin and local `main`:
`34914659fb5077b13de214f147a737f81c8eae2e`. New branch HEAD:
`b330cd72` (`rstsr-linalg-traits (docs): streamline eigen API exemplars`). The
branch has ten commits and no behind count relative to `origin/main`.

Rebased sequence:

1. `398fc348` book trust baseline;
2. `ac2ac013` cheatsheet/metadata;
3. `9ef9235d` NumPy quick reference;
4. `7c1dddca` canonical reference claims;
5. `babede6d` API policy;
6. `32a96cb9` initial eigen exemplars;
7. `f7183466` core/facade polish, including the two conflict resolutions;
8. `fcdae651` IA skeleton;
9. `ca01f921` adaptive API policy;
10. `b330cd72` concise eigen exemplars.

The finalizer kept compact backend notes and corrected `lstsq` to CPU BLAS +
CUDA/HIP with the normal-range thin-GESVD + matmul composite. The incoming
`LstsqResult` Device notes survived unchanged. No other conflict occurred.

Two book files remain uncommitted: the EN/ZH NumPy cheatsheets. They now mark
sort/argsort, searchsorted, and unique/isin as mixed with the incoming CUDA/HIP
dtype/custom-type limits. Main directly checked the final ordering statement:
`array_index_assign` and array-valued `mask_assign` follow device order;
`index_put` uses the last occurrence in `indices` independent of order;
`put_along_axis` uses the last occurrence along the indexed axis independent of
order. A stopped reviewer's partial note about `index_put` was verified by main
and resolved by the finalizer without restarting review.

### Validation so far

- Cleaned and final EN/ZH book builds pass without warnings;
- the first listing command omitted the validated environment and hit OpenBLAS
  link errors; the documented stable + `RSTSR_DEV=1` rerun passes all 67 tests;
- core doctests: 376 passed, 2 ignored;
- facade doctest with `linalg openblas`: 1 passed, 3 ignored;
- facade cheat-sheet tests: 12 core + 13 linalg passed;
- facade rustdoc passed with and without `linalg`;
- `cargo fmt --all -- --check` and final `git diff --check` passed;
- all agents and background jobs are stopped. No GPU runtime tests were run.

The maintainer explicitly authorized the two-file correction commit. It is
`ea8329d96d7bcf26953c357c5660498d37ea0424` (`book (docs): refresh device
coverage after main update`). Current branch HEAD is `ea8329d9`, with eleven
commits above `34914659` and a clean worktree. No push or PR occurred.

# PR readiness check (2026-12-10)

Branch `261210/cuda-linalg-rest-review2`, head `e117a855` (review fixes on top of
`a8692a25`, itself on the feature work `b5680199` and 34 earlier commits), base
`main` at `9d01ef62` when the review started; `origin/main` has since moved to
`33d52fea` (co-author registry update, `#196`). 36 commits, 197 files,
+14107/-1303. The fork branch `261209/cuda-linalg-rest` is at `c173480d` (an
ancestor of HEAD); no PR is open for this work yet.

**Verdict: the code is mergeable-quality, but this is not yet the best moment to
open the PR.** Finish the matrix-mode task first, then rebase and regenerate the
PR body.

## Blocking / prerequisite items

1. **Matrix modes are still open** (`R2-04` P1 spec, `R2-19` P3 tests): the
   owner deferred them to the next task. The PR body would otherwise present
   the fixed-point mode promise while the crate does not enforce the emulation
   strategy. Finish or explicitly scope them into the PR first.
2. **Rebase onto `33d52fea`**: `git merge-tree` reports no conflicts (the new
   main commit only touches the `git-commit-coauthor` skill), so the rebase is
   mechanical; re-run the gates after it.
3. **Regenerate the PR text** (`R2-23`): `pr-draft/PR-1.md` is stale — base
   `9d01ef62`/head `c173480d`/29 commits, "seventeen entries" (the tier now has
   more), the old X-route description, the removed "`matrix_power` stays real"
   claim, and it predates the complex reductions and the round-2 fixes. Use the
   `pr-writeup` skill against `33d52fea...e117a855` (after rebase).
4. **Push to the fork**: branch is unpushed; push to `ajz34`
   (`git@github.com:ajz34/rstsr.git`), never `origin`; then open the PR against
   `RESTGroup/rstsr:main`. Decide whether the PR head is the review branch or a
   fast-forwarded `261209/cuda-linalg-rest` (currently at `c173480d`; it is an
   ancestor, so a fast-forward is clean after the rebase).
5. **`R2-22` remains an owner decision** (plan/task ids in the older 34 commit
   messages + one code phrase). Not a code defect; a history rewrite is possible
   because the branch is unpushed, but not required before review.

## Verified locally at `e117a855`

| gate | result |
|---|---|
| `cargo fmt --all -- --check` | clean |
| `-p rstsr-cuda --lib` (host / device 13040 / 12060) | 216 / 216 / 216 passed |
| `entry_develop` (device 13040) | 265 passed |
| `entry_linalg_cuda` / `entry_row_cuda` | 206 / 249 passed |
| `entry_develop test_linalg --features alloc_trace` (12060, single-threaded) | 53 passed |
| `-p rstsr-cuda --lib --features alloc_trace` (12060) | 216 passed |
| `cargo test -p rstsr-core --lib --release` | 201 passed |
| `cargo test -p rstsr-linalg-traits --features faer` | 70 passed |
| `cargo test -p rstsr-blas-traits --release` | 30 passed |
| `cargo check -p rstsr --features cuda,linalg` | rc=0 |
| `cargo check -p rstsr-cuda` pin/dynamic-linking arms; clippy 12060 all-targets `-D warnings` | rc=0 |

The parallel alloc_trace run shows 5 ownership-test failures; serializing the
device-crate tests (`--test-threads=1`, now a `testing.md` rule) makes them
pass, because the live-buffer witness is process-global. The CI commands run
without a GPU (device cases skip), so this ordering only matters locally.

## Suggested order

1. Matrix-mode task: `R2-04` (EAGER strategy pin, contract wording) and
   `R2-19` (accuracy-band guard, batched/transposed cells, 12.6 test run).
2. Rebase `33d52fea`; re-run the gate table above.
3. Regenerate the PR body; push to the fork; open the PR against main.
4. Merge-window check with the owner (the branch is 197 files across the CUDA
   tier, its CPU twins, docs/skills and CI; a focused review pass is expected).

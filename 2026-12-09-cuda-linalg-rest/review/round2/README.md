# Review round 2 — branch `261209/cuda-linalg-rest` (double check)

## Subject

| item | value |
|---|---|
| repo | `/scratch/rstsr_pack/rstsr` |
| branch | `261209/cuda-linalg-rest` |
| HEAD | `b5680199` ("document the X workspace query and pinned host policy") |
| fixed point | `main` = `9d01ef62` (merge-base) |
| diff | 34 commits, 196 files, +13554 / -1277 (`git diff 9d01ef62...HEAD`) |
| remote | `ajz34/261209/cuda-linalg-rest`, +5 local commits (unpushed at review start) |

Round 1 reviewed head `c173480d` and produced 33 findings (`R-1`..`R-33`) plus the
post-review fixed-point finding `F-1`. Its fix pass is committed on top:

| commit | content |
|---|---|
| `f45a94ee` | R-1 (`det`/`slogdet` batch order) and R-2/R-3 (CUDA version sources, facade default) |
| `d079abcf` | F-1: FP64 fixed-point emulation served through `cublasGemmEx` |
| `0735ccd4` | R-4..R-33 fix pass (all except R-25/R-26, which the owner deferred) |
| `c47defa3` | R-25/R-26: pinned host workspace for the X routines; query policy |
| `b5680199` | R-25/R-26 documentation follow-up |

Round-1 record: `../LEAD-AGGREGATE.md`, `../S1-driver-tier.md`, `../S2-shared-tier.md`,
`../S3b-kernels-reductions-tests.md`, `../S4-entry-layer.md`, `../lead/lead-notes.md`,
`../NEXT-FIXTURES.md`. They are **inputs, not truth**: re-verify at HEAD before repeating.

## Spec

- `../../PLAN.md` (decisions D1-D19; §5 entry twins, §6 tests/ratchets, §10 deferred,
  §21-§25 the landed waves and their claims).
- `../../GRILL-R1-QUESTIONS.md` .. `R10`: the owner's rulings (scope: 17 entries / 16 entry
  files; one branch; absent entries compile-away; CUDA `svd` driver `"gesvd"` only; pivots
  i64 at the device tier; X routines only for the symmetric-indefinite pair; etc.).
- The corpus the branch must keep true: `rstsr/rstsr-agents/adr/adr-0013-cuda-linalg-tier.md`,
  `rstsr-agents/skills/{cuda-linalg-translation,driver-translation-parity,lapacke-translation}/SKILL.md`,
  `rstsr-agents/rules/{code-concepts,testing,code-style-general-guide}.md`, root `AGENTS.md`
  and `AGENTS.local.md` (no plan/task ids in tracked files or commit messages; docs in English;
  comments concise; no local paths in tracked files).

## Method (round 2)

1. **Re-evaluate every prior finding in scope** against HEAD: `FIXED_CORRECT`,
   `FIXED_INCOMPLETE`, `STILL_OPEN`, `OVERSTATED`, or `NOT_A_FINDING` (with file:line evidence).
   A "fixed" claim is not accepted because the aggregate says so; the code and a test must show
   it. Report fix-induced regressions.
2. **Hunt for new issues**, especially in the five post-review commits (they were written after
   round 1 and have had no independent review) and in areas round 1 covered thinly.
3. **Be conservative**: a finding needs a code pointer and an impact. Distinguish a real defect
   from a policy choice, a doc claim, or a style preference. "Over-review" (re-reporting fixed
   items, restating the spec, or inventing hypotheticals without a reachable path) is a failure
   mode; so is missing a reachable wrong-result path. Mark confidence honestly and say what was
   only read vs. reproduced.
4. **No edits to the `rstsr` checkout.** Reports live here. Cargo builds/tests are run by the
   lead (one cargo lock, one GPU); reviewers do static analysis (`read`/`grep`/`git`/python).

## Report format

One file per reviewer (`a-driver-tier.md`, `b-entry-layer.md`, ...). Per finding:

```
### <ID> — <title>
- file:line (HEAD b5680199)
- category: correctness | spec | build | docs | tests | performance | standards
- severity: critical | high | medium | low
- confidence: confirmed (read/repro) | likely | unverified
- prior: R-x (verdict) | new
- evidence: quote the code/diff
- why wrong / impact
- fix (if warranted)
- verify
```

End with `## Prior findings re-evaluated` (one row per prior finding in scope),
`## New findings`, and `## Checked, no finding`. The lead merges, dedups, re-evaluates and
rewrites severities in `FINAL-AGGREGATE.md`; do not edit other reviewers' files.

## Round-2 outputs

| file | content |
|---|---|
| `FINAL-AGGREGATE.md` | the merged, de-duplicated result: prior-finding status table, new findings `R2-01`..`R2-23` by priority/severity/fix-confidence, rejected/over-review list, lead reproductions, gate summary, hand-off order |
| `PR-READINESS.md` | 2026-12-10 PR check at `e117a855`: branch/remote state, blockers (matrix modes, rebase onto `33d52fea`, stale PR body, push target), the locally verified gate table, and the suggested order |
| `FIX-ROUND.md` | fix pass for the 16 high fix-confidence findings (committed as `a8692a25` on `rstsr` branch `261210/cuda-linalg-rest-review2`): per-finding change + verification, review corrections (`R2-18` withdrawn, `R2-14`/`R2-08` sub-claims), deferred list, final gate table, `R2-06` follow-up measurement; then the 2026-12-10 follow-up pass (`R2-06` stage 1, `R2-21`, `R2-20(a)` in the working tree; `R2-04`/`R2-19` deferred to the matrix-mode task) |
| `a-driver-tier.md` | driver/FFI tier review (A1-A4, prior R-status) |
| `b-entry-layer.md` | entry/linalg layer review (B1/B2, prior R-status) |
| `c-kernels-shared.md` | kernels / shared tier review (C1/C2, prior R-status) |
| `d-tests-ratchets.md` | tests / ratchets review (D1-D5, prior R-status) |
| `e-docs-corpus.md` | docs / corpus / spec review (E1-E6, prior R-status) |
| `f-fresh-eyes.md` | adversarial fresh hunt (F1-F3, U1) |
| `lead/gates-run.log`, `lead/gates/*.log` | the full gate suite run by the lead at HEAD `b5680199` (green except the documented `check_facade_nodefault` rc=101); wrapper `lead/gates.sh` |
| `lead/lead-notes.md` | lead's running notes (LEAD-1..LEAD-4, verified-fixed list, gate counts) |
| `../probe-entry/` | the reusable probe crate (path dependency on the reviewed checkout, `CUDARC_CUDA_VERSION=13040`): `probe_gesv_wide` (R2-01), `probe_xworkspace_cost`/`probe_percall` (R2-06), `probe_big_reduce` (R2-08), `probe_empty` (R2-09), `probe_dtype_bounds` (R2-20), plus `xgesvd_host_ws.cu` (R2-12/U1, built with `nvcc -ccbin /usr/bin/g++ -lcusolver -lcudart`) |

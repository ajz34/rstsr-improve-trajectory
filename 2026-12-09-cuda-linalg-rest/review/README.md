# Review: branch `261209/cuda-linalg-rest`

Fixed point: `main` at `9d01ef62` (merge-base). Review head: `c173480d` (29 commits).
Fix head: `f45a94ee` (review fixes, not pushed); the F-1 fixed-point follow-up is in the
working tree, uncommitted.
Repo: `/scratch/rstsr_pack/rstsr`. Diff command:

```
git diff 9d01ef626be2b2bcf9220c36775a4ec6c0b23fac...HEAD
```

Spec: `../PLAN.md` (decisions D1-D19), the grill record `../GRILL-R*-QUESTIONS.md`,
and the corpus the branch must keep true: `rstsr-agents/adr/adr-0013*`,
`rstsr-agents/skills/{cuda-linalg-translation,driver-translation-parity,lapacke-translation}`,
`rstsr-agents/rules/{code-concepts,testing}.md`.

Work already recorded (inputs, not truth; re-verify before repeating):

- `S1-driver-tier.md` - driver tier, `cusolver_wrap`, layout/info, CPU bridge, Cargo/build.
- `S3-kernels-core-tests.md.notes.md` - kernels, reductions, stack, tests (partial).
- `lead/lead-notes.md` - ratchets, docs/corpus, build/CI, gates, dtype probe.

Gates already run at this head (logs in `lead/gates/`): fmt, workspace clippy under
`CUDARC_CUDA_VERSION=12060`, rstsr-core/linalg-traits/native-impl/blas-traits, rstsr-cuda
lib + 3 entry suites, OpenBLAS linalg func (lapack + lapacke + driver_impl + row + zero
size). Two failures are the lead's L-1/L-2.

## Report format (each sub-review)

One markdown file per reviewer. Per finding:

```
### <ID> - <title>
- file:line (HEAD)
- category: correctness | spec | build | docs | tests | performance | standards
- severity: critical | high | medium | low
- confidence: confirmed (read/repro) | likely | unverified
- evidence: quote the code/diff
- why wrong / impact
- fix
- verify
```

End each report with `## Prior findings re-evaluated` (verdict per in-scope prior
finding) and `## Checked, no finding`. No edits to the main `rstsr` checkout.

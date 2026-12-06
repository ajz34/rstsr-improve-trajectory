---
name: driver-translation-parity-rule
description: The owner's rule for carrying a CPU BLAS/LAPACK routine onto a device backend is stricter than parity - a MECHANICAL translation (same tree, same tiers, same control flow, a closed substitution table); the skill draft + implementation plan live in the task dir (not installed); where the tree stands today vs the target, the three forced differences (info on device, operands as TensorMutable, the query entry), and the potrf re-probe (P11) that withdrew P9's "bridge corrupts potrf".
metadata:
  type: feedback
---

**The owner's requirement (2026-12-06, twice, second time stronger):** "I need
explicit parity" → "exact parity of CPU to GPU is required … a mechanical
translation rule, so more strict than parity." A translation is not done
when the results agree; it is done when the *text* agrees except where a
closed table says it may not. The rule is written before any file moves
(his instruction: "first scratch a plan or scratch a skill, not installed to
rstsr-agents yet").

**Where the rule lives:** `rstsr-improve-trajectory/2026-12-06-cuda-eigh/skill-draft/`
- `driver-translation-parity.md` — the skill draft: R1 same tree (every path of
  `rstsr-blas-traits/{src,driver_impl}/..` has a same-named path under
  `rstsr-cuda/src/`), R2 same tiers in the same order (FFI entry → `_work`
  with the layout branch → driver tier; a builder file holds the builder +
  the seam trait only), R3 same statements with the CPU's comments, R4
  differences only from the §5 table (18 rows: T, F, D, S, P, P′, N, I, I′,
  K, A, Q, W, H, M, X, U, L). Worked line by line on `syevd`; walked against
  `gesvd`/`getrf`, which exposed P′ (optional outputs), N (non-square), I′
  (`info >= 0` write-back).
- `PLAN-driver-translation-parity.md` — the implementation plan: target tree
  (`driver_impl/{cublas,cusolver}/..`, builders under `linalg/`, `layout.rs`
  folds into the `_work` tier), seven steps (three pure moves, the seam
  traits, the side-by-side audit, a path-parity test, docs), five commits.

**The tree today (rstsr @ 69c22785 + uncommitted):** the tiers exist but sit
INSIDE the builder files (`linalg/lapack_eigh/syevd.rs` lines 41–250), there
is no `driver_impl/`, no seam trait, `potrf`/`trsm` have no `_work` tier. So
R1 and R2 fail today — the owner is right that parity is not exact.

**The three forced differences (the only signature changes):** (1) `info` is
device memory → `&InfoSlot`; host checks raise `Err`, the write-back kernel
reads the slot (NEVER write it from the host); (2) operands are
`&mut TensorMutable`, not `*mut T` — the bridge copies need the buffer's
allocation stream for their ordering guards (OP-1: the alternative drops the
guards); (3) the query is cuSOLVER's `bufferSize` call, not `lwork = -1`.

**P11 (corrects P9's trap 3):** the CPU `potrf` translation's RowMajor arm is
dead code and CORRECT (8.9e-16), and the pack bridge serves `potrf` on CUDA
(all cells green) — P9 measured with the transposing kernel. No routine is
exempt from the two-branch `_work`; the `potrf`/`trsm` BUILDERS keep the flip
because the CPU builders do.

**Cost (OP-3):** the CPU's own price — one n² scratch + two launches per
row-major bridged call; the flip route avoided it for `eigvalsh`. Parity
means paying it; if the deferred CPU flip is ever adopted it must be adopted
on both sides in one change (OP-2).

**Traps the rule prevents (skill §11, each happened):** transposing where a
relayout is needed; host-writing the info slot (4 lines under a green suite);
a witness that cannot fail (mutation-check!); tiers in the builder file with
no seam; concluding from a broken kernel; writing the rule from one routine.

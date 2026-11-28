# 2026-11-28 — Matrix functions (`expm` / `logm` / ...) on the BLAS devices

- **Status**: campaign open. Pre-grill discussion done
  ([`DISCUSSION.md`](DISCUSSION.md) + addendum). Task 1, `schur`,
  **implemented, reviewed and committed 2026-11-28 on the owner's word**
  ([`schur/`](schur/)): six commits `5463541..62292e5` on
  `261128/blas-matrix-functions` (POTRF/TRSM `clone_to_mut` fix, then
  driver → types → entry → tests → docs), not pushed. Task 2, the Schur
  family (`sqrtm` / `logm` / `fractional_matrix_power` / `funm`),
  **decided 2026-11-28** after a two-round grill
  ([`schur-family/`](schur-family/): `DECISIONS.md` D1–D26, `PLAN.md`) —
  not implemented, no rstsr edit. The `expm` family (task 3) and `signm`
  are not started; no push / PR without the owner's word.
- **Branch**: rstsr `261128/blas-matrix-functions`, forked from `main`
  `e1edfc8` (#176) on 2026-11-28 — one branch for the whole campaign (3–4
  tasks: `schur`, the expm family, the Schur-family matrix functions,
  `funm`). **No PR until the matrix functions are implemented** (owner).

## Layout

| path | content |
|--|--|
| [`DISCUSSION.md`](DISCUSSION.md) | pre-grill notes: SciPy surface (14 names), the two families, layering options, design axes, addendum on the Schur form Family B needs |
| [`schur/`](schur/) | grill of task 1 (unsorted `schur`): `GRILL-INIT-PROMPT.md`, `GRILL-R1-QUESTIONS.md`, `GRILL-R2-QUESTIONS.md` (R1 answers transcribed), `DECISIONS.md` (D1–D24), `PLAN.md` |
| [`schur-family/`](schur-family/) | grill of task 2 (`sqrtm` / `logm` / `fractional_matrix_power` / `funm`): `GRILL-INIT-PROMPT.md`, `GRILL-R1-QUESTIONS.md`, `GRILL-R2-QUESTIONS.md` (answers transcribed), `DECISIONS.md` (D1–D26), `PLAN.md` |
| `expm/`, `signm/` | the later grills, one subfolder each, as they open |

## Provenance

| item | value |
|--|--|
| rstsr | branch `261128/blas-matrix-functions` @ `62292e5` (six schur commits on top of `e1edfc8` = `origin/main`, #176; 2026-11-28); rstsr-ffi `main` @ `83efe50` |
| SciPy | 1.18.1, sources at `~/Git-Others/scipy` (`scipy/linalg/`) |
| related | `2026-11-25-blas-linalg-gap/` (coverage survey), `2026-11-26-blas-schur-ldl/` (`schur` deferred; backup R1 + portability probe), memory `rstsr-blas-matrix-functions-campaign.md` |

## Next steps

1. `schur`: done (committed `5463541..62292e5`; see `schur/PLAN.md` §
   "Delivery state" and § "Review follow-up"). Push / PR: owner's word.
2. `schur-family`: **decided** (`schur-family/DECISIONS.md` D1–D26,
   `PLAN.md` six batches: `?TRSYL` driver → `matfun/` kernels → types /
   compositions → four entries → tests → docs). Implementation waits for
   the owner's word.
3. The `expm` family (task 3) and `signm` grills open in their own
   subfolders when the owner asks; `expm` carries the `expm(logm(A)) ≈ A`
   re-check (D12).

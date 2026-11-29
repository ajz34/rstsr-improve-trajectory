# 2026-11-28 — Matrix functions (`expm` / `logm` / ...) on the BLAS devices

- **Status**: campaign open. Task 1, `schur`: committed 2026-11-28
  (`5463541..62292e5`). Task 2, the Schur family (`sqrtm` / `logm` /
  `fractional_matrix_power` / `funm`): decided 2026-11-28 (D1–D28) and
  **implemented + committed** (`75448be..004233f` and the review fixes
  through `7f69dda`). Task 3, `expm`: decided and **implemented** 2026-11-29
  (`a597b1e..ae187d6`, E2–E6). Task 4, the trig / hyperbolic family
  (`cosm` / `sinm` / `tanm` / `coshm` / `sinhm` / `tanhm`): decided
  ("tier 1, all wanted", no grill) and **implemented** 2026-11-29
  (`06800ee..1d43bf0`, TR2–TR5). Not pushed; no PR without the owner's word.
  Still open: `signm` (deferred), `expm_frechet` / `expm_cond` (out of
  scope per D2 unless wanted).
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
| [`expm-family/`](expm-family/) | the `expm` grill (R1, answered "all recommended") and `DECISIONS.md` D1–D17 + `PLAN.md` E2–E6 |
| [`trig-family/`](trig-family/) | the trig / hyperbolic family: `DECISIONS.md` T1–T9 (no grill — the owner approved direct implementation) + `PLAN.md` TR2–TR5 + delivery state |

## Provenance

| item | value |
|--|--|
| rstsr | branch `261128/blas-matrix-functions` @ `1d43bf0` (36 commits on top of `e1edfc8` = `origin/main`, #176; 2026-11-29); rstsr-ffi `main` @ `83efe50` |
| SciPy | 1.18.1, sources at `~/Git-Others/scipy` (`scipy/linalg/`) |
| related | `2026-11-25-blas-linalg-gap/` (coverage survey), `2026-11-26-blas-schur-ldl/` (`schur` deferred; backup R1 + portability probe), memory `rstsr-blas-matrix-functions-campaign.md` |

## Next steps

1. `schur`: done (committed `5463541..62292e5`; see `schur/PLAN.md` §
   "Delivery state" and § "Review follow-up"). Push / PR: owner's word.
2. `schur-family`: **decided** (`schur-family/DECISIONS.md` D1–D26,
   `PLAN.md` six batches: `?TRSYL` driver → `matfun/` kernels → types /
   compositions → four entries → tests → docs). Implementation waits for
   the owner's word.
3. The `expm` family and the trig family are **implemented and
   committed**; the campaign branch now carries the full SciPy
   matrix-function surface except `signm`, `expm_frechet` and `expm_cond`.
   The `expm(logm(A)) ≈ A` re-check (D12) landed in the `expm` tests.
4. `signm` / the Fréchet family open their own subfolders when the owner
   asks.

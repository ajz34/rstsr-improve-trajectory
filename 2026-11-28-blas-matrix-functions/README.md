# 2026-11-28 — Matrix functions (`expm` / `logm` / ...) on the BLAS devices

- **Status**: campaign open. Pre-grill discussion done
  ([`DISCUSSION.md`](DISCUSSION.md) + addendum). Task 1, `schur`, **decided
  and planned, not implemented** ([`schur/`](schur/)). Nothing in rstsr
  edited yet; no commit, no push, no PR without the owner's word.
- **Branch**: rstsr `261128/blas-matrix-functions`, forked from `main`
  `e1edfc8` (#176) on 2026-11-28 — one branch for the whole campaign (3–4
  tasks: `schur`, the expm family, the Schur-family matrix functions,
  `funm`). **No PR until the matrix functions are implemented** (owner).

## Layout

| path | content |
|--|--|
| [`DISCUSSION.md`](DISCUSSION.md) | pre-grill notes: SciPy surface (14 names), the two families, layering options, design axes, addendum on the Schur form Family B needs |
| [`schur/`](schur/) | grill of task 1 (unsorted `schur`): `GRILL-INIT-PROMPT.md`, `GRILL-R1-QUESTIONS.md`, `GRILL-R2-QUESTIONS.md` (R1 answers transcribed), `DECISIONS.md` (D1–D24), `PLAN.md` |
| `expm/`, `schur-family/`, `funm/` | the later grills, one subfolder each, as they open |

## Provenance

| item | value |
|--|--|
| rstsr | branch `261128/blas-matrix-functions` @ `e1edfc8` (= `origin/main`, #176, 2026-11-28); rstsr-ffi `main` @ `83efe50` |
| SciPy | 1.18.1, sources at `~/Git-Others/scipy` (`scipy/linalg/`) |
| related | `2026-11-25-blas-linalg-gap/` (coverage survey), `2026-11-26-blas-schur-ldl/` (`schur` deferred; backup R1 + portability probe), memory `rstsr-blas-matrix-functions-campaign.md` |

## Next steps

1. `schur`: implement per `schur/PLAN.md` on the owner's word (five commits,
   driver → types / traits / composition → entry and device wiring → tests
   and validators → docs; verification matrix in `schur/DECISIONS.md` D20).
2. Open the next grill (expm family first, per the pre-grill leaning) in its
   own subfolder when the owner asks.

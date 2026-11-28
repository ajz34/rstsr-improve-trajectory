# 2026-11-28 — Matrix functions (`expm` / `logm` / ...) on the BLAS devices

- **Status**: pre-grill discussion only. No decision taken, no rstsr / rstsr-ffi
  source touched, no build or benchmark run.
- **Record**: [`DISCUSSION.md`](DISCUSSION.md) — the SciPy surface (14 names),
  the two-family dependency split (expm family: GEMM + LU only; Schur family:
  unsorted `?GEES` + `rsf2csf` + triangular kernels), the layering options,
  the design axes with the agent's leanings, and the seed questions for the
  later grill.

## Provenance

| item | value |
|--|--|
| rstsr | `main` @ `2428d3f` (2026-11-28), branch `261128/blas-base-trait-bounds` |
| SciPy | 1.18.1, sources at `~/Git-Others/scipy` (`scipy/linalg/`) |
| related | `2026-11-25-blas-linalg-gap/` (coverage survey), `2026-11-26-blas-schur-ldl/` (`schur` deferred) |

## Next steps (when the owner opens the grill)

`GRILL-INIT-PROMPT.md` → `GRILL-R1-QUESTIONS.md` in this directory, built from
§7 of `DISCUSSION.md`. A throwaway prototype (§6) may precede it.

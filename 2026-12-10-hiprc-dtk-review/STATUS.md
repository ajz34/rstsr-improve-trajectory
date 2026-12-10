# Review points — status

All eight points were fixed locally on 2026-12-10; the `hiprc` changes are
uncommitted. This table is the tracking source for the
[REVIEW.md](REVIEW.md) findings.

## Priority

- **P0** — blocker before merge.
- **P1** — fix before release; silent wrong ABI/toolkit behavior.
- **P2** — fix in the next cleanup pass; contract or user-facing docs are
  wrong.
- **P3** — polish; low risk but worth recording.

## Severity

- **S1** — silent ABI/UB or data corruption.
- **S2** — wrong toolkit/ABI selection or a broken user contract.
- **S3** — incorrect or contradictory documentation, or a non-blocking
  implementation gap.
- **S4** — typo/nit; no behavioral impact.

## Table

| # | Axis | Priority | Severity | Fix confidence | Status | Finding |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Spec / code | P1 | S2 | High | Fixed (uncommitted) | `HIPRC_DTK_VERSION` can be paired with an installed root of a different DTK version; headers and runtime root may mismatch. |
| 2 | Standards | P2 | S3 | High | Fixed (uncommitted) | `src/lib.rs` crate docs and `AGENTS.md` still describe hiprc as ROCm-only and document only ROCm detection/library paths. |
| 3 | Standards | P2 | S3 | High | Fixed (uncommitted) | ADR process not followed for feature-closure reversal, `hipblas_common` binding source, and the obsolete `ABI_NODES`/`FEATURES_FROM` test description. |
| 4 | Standards | P2 | S3 | High | Fixed (uncommitted) | Fetch/snapshot docs overstate “all public” extraction and treat a missing `SOURCE` component as a missing header. |
| 5 | Standards | P3 | S3 | High | Fixed (uncommitted) | DTK ADR attributes C++-mangled surface symbols to 26.10 only; all three DTK releases export them and generated gates cover all three. |
| 6 | Standards | P3 | S3 | High | Fixed (uncommitted) | DTK ADR/README say the absent DTK modules match ROCm floors; hipSPARSELt has no ROCm ABI-node floor. |
| 7 | Standards | P2 | S3 | High | Fixed (uncommitted) | DTK install example uses `hiprc = "0.1"` with `dtk-26100`, but DTK is under `[Unreleased]` above the published 0.1.0. |
| 8 | Standards | P3 | S4 | High | Fixed (uncommitted) | DTK ADR says 26.10 “looks older than ROCm 7.14”; the release numbers are reversed relative to the intended HIP comparison. |

## Counts

| Priority | Count | Severity | Count | Axis | Count |
| --- | --- | --- | --- | --- | --- |
| P0 | 0 | S1 | 0 | Spec/code | 1 |
| P1 | 1 | S2 | 1 | Standards | 7 |
| P2 | 4 | S3 | 6 | — | — |
| P3 | 3 | S4 | 1 | — | — |
| **Total** | **8** | **Total** | **8** | **Total** | **8** |

Fix confidence: 8 high, 0 medium, 0 low. No fix commit exists yet; the
working tree is based on `d54ecd8`.

## Update rule

When a point is fixed, record the `hiprc` commit in the row and change
`Status` to `fixed` or `partial`. Keep this table and the `hiprc` branch state
in sync; re-run the relevant check before closing a point.

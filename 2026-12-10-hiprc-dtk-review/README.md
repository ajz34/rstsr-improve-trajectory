# 2026-12-10 — hiprc DTK branch review triage

Recheck and tracking for a read-only review of hiprc's DTK branch. The final
findings are in [REVIEW.md](REVIEW.md); the numbered status table is in
[STATUS.md](STATUS.md); the recheck/drop log is in [TRIAGE.md](TRIAGE.md).

## Subject

| repo | branch | base | reviewed | fixes |
| --- | --- | --- | --- | --- |
| `hiprc` (`RESTGroup/hiprc`) | `261210/dtk-hip-headers` | `ddd08c2` | `d54ecd8` | none |

Reviewed commits:

- `726bd70` — add the DTK header fetch
- `d54ecd8` — bind the full DTK module surface

The review was read-only. The `hiprc` working tree was clean at `d54ecd8`;
no review changes were applied.

## Scope

- Full `git diff main...HEAD` (47 files), with emphasis on documentation,
  ADRs, CI, and the fetch/ABI contracts.
- Code checks were secondary: build detection, generated FTB gates, wrapper
  coverage, and symbol-level evidence for DTK surface exports.
- No DTK device/DCU was available. Runtime behavior was not tested; ABI,
  compile, generated-code, and dynamic-symbol evidence only.

## Outcome

**8 tracked review points:** 1 P1, 4 P2, 3 P3; 1 S2, 6 S3, 1 S4. All are
open. Nine prior claims were dropped and four were merged as over-review; see
[TRIAGE.md](TRIAGE.md).

The implementation itself satisfies the main request: all 13 DTK-supported
modules are bound for 25.04.4, 26.04.1, and 26.10; the four absent modules
are rejected; the full tarball fetch is implemented; mixed ROCm/DTK ABI
features are rejected. The remaining issues are documentation accuracy,
ADR process, one DTK root/version pairing risk, and the release/install
wording.

## Recheck method

Each previous claim was classified as:

- **confirmed** — still true against `d54ecd8`;
- **merged** — true, but a duplicate of another tracked point;
- **dropped** — ambiguous, cosmetic, out of spec, or not worth tracking.

The recheck used source inspection, the three DTK `SOURCE` files, the
top-level header trees, and `nm -D` on each release's
`libgalaxyhip.so.5.2.*` for the mangled surface symbols. The detailed
disposition is in [TRIAGE.md](TRIAGE.md).

---
name: hiprc-dtk-review-2026-12-10
description: Rechecked review of the hiprc DTK branch at d54ecd8 — 8 tracked points, one P1 (DTK root/version pairing), docs/ADR accuracy issues; task dir 2026-12-10-hiprc-dtk-review
metadata:
  type: reference
---

Read-only recheck of `hiprc` branch `261210/dtk-hip-headers` at `d54ecd8`
(base `ddd08c2`) on 2026-12-10. Report:
`rstsr-improve-trajectory/2026-12-10-hiprc-dtk-review/`.

- Core DTK implementation passes: 13 modules on 25.04.4/26.04.1/26.10,
  four absent modules rejected, full tarball fetch, mixed-family rejection.
- 8 tracked points: 1 P1, 4 P2, 3 P3; the P1 is
  `HIPRC_DTK_VERSION` taking an unvalidated detected root, so headers and
  runtime root can be from different DTK releases.
- Remaining points are documentation/ADR accuracy: stale feature-closure and
  `hipblas_common` records, ROCm-only crate/AGENTS docs, fetch “all public”
  and “missing component = absence” wording, mangled-symbol version scope,
  hipSPARSELt floor analogy, README 0.1 install example, and a reversed
  version comparison.
- Mangled surface symbols (`hipCreateSurfaceObject`/`hipSurfObject*`) are
  exported by all three DTK releases, not just 26.10; verified with `nm -D`
  on each `libgalaxyhip.so.5.2.*`.
- Nine prior claims were dropped and four merged as over-review; the log is
  in `TRIAGE.md`. All eight were fixed locally in `hiprc` on 2026-12-10
  (uncommitted): root/version filtering, docs/ADR updates, and new follow-up
  record. Tests: fmt, generator 15/15, all three DTK `cargo check`s, test
  compile, clippy, and rustdoc pass.

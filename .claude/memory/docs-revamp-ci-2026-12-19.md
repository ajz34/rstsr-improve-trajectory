---
name: Documentation revamp CI repair 2026-12-19
description: Green unmerged PR 226 after direct documentation integration into main
metadata:
  type: project
---

The documentation branch was directly integrated into upstream RSTSR `main` at
`207b3954`; no documentation-branch PR exists. The only initial main failure was
Clippy. Repair PR #226 (`261219/docs-clippy-ci`) contains `3500c71b` for core
Clippy and `7ea5e593` for host-dependent linalg doc-test strings. The latter uses
existing numerical tolerances for non-public output while preserving exact public
example checks. DeepSeek-V4.1-Flash reviewed the failure inventory and final diff.

All seven updated workflows and all 19 PR checks pass. PR #226 is clean,
mergeable, open, unmerged, and has auto-merge off; maintainer review/merge is the
next action. Canonical and Read the Docs `llms.txt` copies match source exactly.
Read the Docs still requires `.html` on tested user routes. A full bilingual live
route sweep was inconclusive due local network resets. Actual-release docs.rs and
version checks remain pending. Full record:
`2026-12-17-docs-revamp/CI-REPAIR-2026-12-19.md`.

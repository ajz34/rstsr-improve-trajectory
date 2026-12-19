---
name: docs-revamp-g3c-2026-12-18
description: Accepted G3c history; committed as ed90ff85. Superseded for current campaign status by docs-revamp-g2-2026-12-18.
metadata:
  type: project
---

# Documentation revamp G3c-initial (2026-12-18)

Superseded for current status by `docs-revamp-g2-2026-12-18.md`; this file
retains the accepted and committed G3c implementation and validation record.

- G3c was accepted and explicitly committed as `ed90ff85` (`docs: polish core
  and facade API pages`). G2 starts from that clean HEAD on
  `261217/docs-revamp`, pinned to baseline `bc55b5b4`. No rebase, pull, push,
  or PR occurred.
- The package synchronizes Faer/CPU BLAS/CUDA-HIP availability, generalized
  eigenproblem and builder wording, states Array API 2025.12 target/evidence
  ownership, fixes `PinvRtol`, and removes four redundant rustdoc links.
- Maintainer-requested simplification reduced the linalg cheat-sheet backend
  section from 163 to 24 lines. Removed details are staged verbatim in
  `2026-12-17-docs-revamp/G3C-CHEATSHEET-DETAILS.md` for future family docs;
  public RSTSR docs do not reference that trajectory file.
- Working documentation-surface direction: book for comprehensive migration,
  rustdoc for curated API-local lookup, function docstrings for exact contracts.
  Duplicate lookup, not contracts; no shared generator is currently authorized.
- Routing followed `SUBAGENT-POLICY.md`: two DeepSeek high scouts, MiniMax-M4
  high writer, fresh GLM-5.4 high semantic reviews, Kimi low readability, and
  reusable Kimi high delta finalization. Final findings S1/S2/N1/R1/R3 were
  fixed; R2 was resolved by simplification. No findings remain from the reviews.
- Final main validation: 369 core doctests passed/2 ignored, 16 linalg doctests,
  86 linalg integration tests, 12 core and 13 linalg cheat-sheet tests, Python
  parity, formatting, and diff checks all passed. Finalizer rustdoc builds for
  core/linalg/facade passed with zero warnings and preserved links.
- Read `G3C-CORE-FACADE.md`, `ROADMAP.md`, and the task README first. G3c is
  accepted and committed; next is G2 IA implementation, with no automatic commit.

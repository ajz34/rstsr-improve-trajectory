---
name: rstsr-doc-state-2026-12
description: 2026-12-16 audit baseline — book pages all label 0.3.5 while docs.rs is 0.10.4 and workspace is 0.11.0-alpha.1; the book has no /docs landing page, no top-level API nav, no device page, and contradictory stale capability claims
metadata:
  type: project
---

- At RSTSR `ee3caaab` (2026-12-16) the user book is Docusaurus 3.10.2 with 13
  English pages (all `rstsr_version: "0.3.5"`) and matching zh-hans
  translations. The book README also says it corresponds to v0.3.5. Book
  listings compile against crates `>=0.7.9`, docs.rs latest is `0.10.4`, and
  the workspace is `0.11.0-alpha.1`.
- The book has no `/docs/` index (live 404), no quickstart on the homepage,
  and there is no top-level API nav/map (docs.rs links appear in the footer and
  some pages). The navbar goes
  User Document → `/docs/why-rstsr`; Get Started → `/docs/fundamentals`.
- Stale claims: only CPU devices / GPU future work (the tree has CUDA, MKL,
  BLIS, AOCL, KML, Accelerate device crates); OpenBLAS not in prelude; advanced
  indexing/sorting/concat and expm/logm described as unimplemented; a
  generalized-eigh gap is claimed for Faer while impls and tests exist.
- The facade's docs.rs page includes the readme, which itself says CUDA is
  future work and also lists CUDA. The 0.10.4 docs.rs readme predates the
  in-tree CUDA table.
- The book schema has `date`, `rstsr_version`, `ai_generated`, `translated`,
  `reviewed`, but the 13 user pages populate only a subset (for example,
  `rstsr_version` and `ai_generated`; `why-rstsr` has no date). There is no page
  type, audience, stable ID, or related-API field, and no automated check that
  the version or provenance fields are true.

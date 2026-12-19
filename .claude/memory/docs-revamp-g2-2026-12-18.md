---
name: docs-revamp-g2-2026-12-18
description: G2 bilingual IA skeleton is accepted and committed as a0002a4d; the uncommitted G4 capability pilot is paused and its direction is not accepted.
metadata:
  type: project
---

# Documentation revamp G2 (2026-12-18)

- RSTSR is on `261217/docs-revamp` at HEAD `a0002a4d`, eight commits above the
  pinned `bc55b5b4` baseline. G3c and G2 are accepted and committed. No rebase,
  pull, push, or PR occurred. The rejected G4 prototype was removed after the
  maintainer accepted the replacement direction's jobs 1-3. Exemplar rework has
  not started and no commit is authorized.
- New EN/ZH routes are `/docs`, `/docs/quickstart`, and `/docs/reference`.
  Fundamentals keeps `/docs/fundamentals` as a category index without its old
  duplicate welcome program. No existing route moved, so no redirect was added.
- The homepage CTA goes to `/docs`; a top-level API dropdown reaches the internal
  map and facade/core/linalg docs.rs roots. Stable anchors and sidebar order are
  verified in both locales. Reference routes to existing contracts rather than
  duplicating them.
- The single `welcome.rs` quickstart uses the facade prelude, complete `main`,
  real output, shape/value assertions, and a shared `quickstart` anchor. The page
  includes `src/main.rs`/`cargo run`, result-shape explanation, borrowing and
  default-row-major notes, and next-concept links.
- Evidence distinction: the book workspace tests released RSTSR 0.10.4 with its
  extra features; current-source/default-feature evidence is from the scout's
  temp probe and the facade doctest. No published 0.11-alpha verification is
  claimed.
- Routing: DeepSeek high IA and quickstart scouts; MiniMax-M4 high bilingual
  writer; fresh GLM-5.4 high semantic and separate translation reviews; Kimi low
  readability; reusable Kimi high delta. No Critical/Major findings. M1-M3,
  R1-R3, T1-T3 fixed, optional items explicitly dispositioned.
- Final validation: cleaned `npm run build` passed EN+ZH with no warnings; full
  book listing suite 67/67 passed serially; current facade doctest 1 passed/2
  ignored; static routes/anchors/links/sidebar and unique Reference-root checks
  passed; `git diff --check` passed.
- Read `G2-IA-SKELETON.md`, `ROADMAP.md`, and the task README first. G2 is
  accepted and committed. Jobs 1-3 of `DOCUMENTATION-DIRECTION-MAIN.md` are
  complete and awaiting review, ending before the next exemplar rework.
- Current HEAD is now `6c9d958c`, nine commits above baseline, after the
  authorized policy commit. The current package is `G4B-CONCISE-EXEMPLAR.md`.

---
name: Documentation revamp API policy maintenance 2026-12-19
description: Committed post-revamp API policy routing package and lightweight linalg prelude follow-up
metadata:
  type: project
---

After Phase 5 pre-publication, the maintainer requested an API-doc skills/rules
check for future devices, functions, and practices. The policy package is
committed as `91cb48c8` on `261217/docs-revamp`, 29 commits above `34914659`.
No push, PR, CI, book-page, or release change was made.

The canonical core/linalg policy remains single-sourced. The new conditional
`api-change-routing.md` connects implementation, core/linalg generated docs,
manual test registration, CUDA/HIP selection and test lists, prelude/facade,
tracking, differences, and conditional curated surfaces. It does not add a
capability matrix or generator. Existing Examples/Panics orders are both valid;
new anchors allow method/macro/fallible-only operations but standalone accessors,
constructors, and predicates stay minimal. Other crates are not silently pulled
into full tier; `missing_docs` remains a separate maintainer decision.

Semantic review reported no blocker; all findings were applied and Kimi's final
delta review was clean. Validation passed for diff checks, core/linalg rustfmt,
strict linalg rustdoc, routing targets, and CSV parsing. The core coverage CSV's
23 malformed unquoted-comma rows were mechanically quoted; all 96 rows preserve
their fields/notes, and linalg's 69 rows remain well-formed.

The maintainer then authorized a lightweight ExpmAPI/PinvResult export fix.
DeepSeek-V4.1-Flash added both existing items to the linalg prelude; the facade
already glob-forwards them. The pinv doc_draft now uses the public PinvResult
path, and the two coverage rows record the exports. Facade check, 13 serial pinv
doc_draft tests, formatting, CSV parsing, and strict linalg/facade rustdoc pass.
This three-file follow-up is committed as `4b63928c`. Upstream `main` now
contains the complete documentation branch plus maintainer README commit
`207b3954`, 31 commits above the documentation pin; no documentation PR exists.
The main Clippy failure and host-dependent linalg assertions are resolved by PR
#226 at `7ea5e593`, with 19/19 checks green and the PR intentionally unmerged.
Remaining anomalies include KML eigvalsh, cheat-sheet parity gaps, and CI
serial/parity questions. Full evidence is in
`2026-12-17-docs-revamp/API-POLICY-MAINTENANCE.md` and
`2026-12-17-docs-revamp/CI-REPAIR-2026-12-19.md`.

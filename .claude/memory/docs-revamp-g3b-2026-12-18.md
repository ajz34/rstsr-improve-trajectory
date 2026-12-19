---
name: docs-revamp-g3b-2026-12-18
description: G3a/G3b history and validation; superseded for current campaign status by docs-revamp-g3c-2026-12-18.
metadata:
  type: project
---

# Documentation revamp G3b (2026-12-18)

Superseded for current status by `docs-revamp-g3c-2026-12-18.md`; this file
retains the accepted G3b implementation and validation record.

- RSTSR is on `261217/docs-revamp` at HEAD `e3827d62`, pinned to baseline
  `bc55b5b4`. G3a and G3b are accepted and committed, and the worktree is clean.
  No rebase, pull, push, or PR occurred.
- Read `2026-12-17-docs-revamp/G3B-EIGH-EXEMPLAR.md`, `ROADMAP.md`, and the task
  README first. Next is approval of the proposed G3c-initial core/facade package
  in `ROADMAP.md`; it is not yet authorized. G2 remains blocked; G4 is not
  authorized.
- G3b adds authored `eigh`/`eigvalsh` anchors, `EighResult` and `EighArgs` docs,
  per-family `duplicate!` doc attachment, Faer/OpenBLAS `doc_draft` examples,
  real doctests and tier-1 CI, plus a seven-entry differences registry. Only the
  two exemplar families receive generated docs; the other 36 remain empty.
- MiniMax-M4 high wrote the final package after the documentation-specific
  routing authority was restored. GLM-5.4 high semantic review found two Major
  CUDA/HIP availability/failure-behavior issues, five Medium, and five Low.
  Kimi K3.1 Pro low readability found seven issues. Kimi K3.1 Pro high delta
  fixed all findings; none remain rejected or deferred. No further review cycle.
- Final main validation: 16 `doc_draft` tests, 16 doctests, and 86 integration
  tests passed serially with OpenBLAS. Rustdoc, formatting, diff, tracker, and
  rendered-link checks passed. One pre-existing unrelated `pinv` rustdoc warning
  remains. OpenBLAS emits a library-path warning despite successful system
  linkage; intentional invalid `eig_type` tests emit the expected DSYGVD message.
- Documentation routing is a task-local exception to general `AGENTS.local.md`:
  MiniMax writes, GLM reviews semantics, Kimi handles readability/delta, DeepSeek
  scouts. Writers may delegate documentation-support code to nested DeepSeek at
  `max`. Features, bug fixes, runtime, numerical, device, and performance work
  remain under general code routing.

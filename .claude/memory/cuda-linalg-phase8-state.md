---
name: cuda-linalg-phase8-state
description: State of phase 8 of the CUDA linalg wave (2026-12-05 evening) — crate docs audited and fixed in the UNCOMMITTED rstsr tree (patches/0011, incl. two small bug fixes), the skill cuda-linalg-translation, ADR-0013 and the PR texts are drafts in the task directory; every landing step (rstsr commit, rstsr-agents, pushes/PRs) waits on the owner
metadata:
  type: project
---

Owner's word (2026-12-05): "You are going to proceed to phase 8." Phase 8 =
docs, skill, ADR, PR write-up (PLAN §11; outcome in §11.1).

- **Owner's remark (17:36)**: the scalar trait section must prepare for
  `T::Real` (eigh etc.), and the FFI atom belongs on `CudaBlasFloat` or an
  auxiliary trait, not the routine traits → done as
  `patches/0012-scalar-traits-atom-and-real.diff` (on top of 0011): atom on
  the library's scalar trait (`CublasScalar` now pub, new
  `CusolverScalar`; NOT on `CudaBlasFloat` because cudarc declares the
  complex pair per `sys` module), `num::complex::ComplexFloat` on
  `CudaBlasFloat` so `T::Real` is nameable. A routine trait carries its
  library functions only; its `duplicate_item` table the routine names.
- **rstsr working tree** on `261203/cuda-linalg-w1` (HEAD `5959ea7`) carries
  `patches/0011-phase8-docs-audit-fixes.diff` **uncommitted** (17 files):
  new `cublas_wrap/doc.md`; `matmul/doc.md` names `cublas_wrap` + 4 corrected
  statements; `cusolver_wrap` docs; the accounting table in `linalg/doc.md`;
  the gap list's reason in `lib.rs` (cuSOLVER does bind `Xgeev`); and two
  bugs the audit found — `#[cfg(cutensor_bindings)]` misplaced on
  `pub mod cublas_wrap` (harmless at pins ≥ 12.0), and the `alloc_trace`
  witness not counting `CudaBuffer::clone_f` (test red without the fix).
- **Drafts** (task dir): `skill-draft/cuda-linalg-translation/SKILL.md`
  (304 lines, fact-checked by a second agent), `adr-draft/adr-0013-cuda-
  linalg-tier.md`, `pr-draft/PR-1.md`, `pr-draft/PR-2.md`.
- **Needs the owner**: the commit of 0011 + 0012 (suggested: bug fixes,
  docs, scalar traits);
  the go for rstsr-agents (skill + README line + ADR; no auto-commit there);
  the go for push/PRs (fork remote `ajz34`). Offered, not done: a unit test
  guarding the `trsm` pedantic-math pin (no test covers it).
- **Fact-check lessons** (the drafts were wrong on these until checked):
  a read-only Hermitian input costs the fresh result in either order; the
  conj-on-`y` rewrite lives in `trsm_in_place` on both devices (`cho_solve`
  path), only a direct `TRSM` `ConjTrans` materializes; matmul restores the
  handle math mode, so the `trsm` pin is defence in depth; `GemmEx` locks
  the handle directly; cudarc feature is `fallback-dynamic-loading`.

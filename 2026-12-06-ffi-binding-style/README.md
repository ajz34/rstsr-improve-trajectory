# 2026-12-06 — FFI binding style grill (rstsr-ffi → current cudarc style)

**Status: B0 and B1 committed on `261206/unified-dyload-lapack`; B2–B6
committed on `261207/unified-dyload-rest` (base `a0a359c`) as `fe71fb9`
(loader table), `1d4cbba` (MKL), `870512a` (BLIS), `23a4e84` (AOCL),
`b295f80` (KML), `2a3e112` (Accelerate) and `a2105fb` (CI + legacy cleanup);
nothing pushed. **Reviewed 2026-12-07: `results/B2-B6-review.md` — structure
and API surface verified preserved, G5 numbers recorded (largest build
3.26 GB / 83 s → 0.49 GB / 11 s), but seven must-fix items (Accelerate
probes name the legacy symbols; runtime tests deleted rather than moved;
KML `RSTSR_DYLOAD_KML` dropped; compound probes reduced; MKL `home_dir()`
fallback dropped; Accelerate not regenerated and no macOS job; CI matrix
≠ D17) and four owner decisions pending; B7 pending.** Results: `results/B0-lapack-ffi.md`,
`results/B0-review.md`, `results/B1-openblas.md`, and
`results/B2-mkl.md` … `results/B6-accelerate.md`.

Purpose: decide whether and how the rstsr-ffi binding crates move from
their Python + bindgen-CLI pipeline to the binding style of cudarc
v0.19.10, what breaks, and what a transfer guide for the owner's other FFI
repos must cover. Nothing here is a decision until `DECISIONS.md` says so.

| file | content |
|---|---|
| `GRILL-INIT-PROMPT.md` | owner prompt, standing constraints, fan-out record |
| `FACTS.md` | consolidated read-only evidence (agent-authored) |
| `GRILL-R1-QUESTIONS.md` | round 1 (six questions) + amendments after dispatch |
| `GRILL-R2-QUESTIONS.md` | round 1 answers (on-screen transcription + correction), round 2 facts (measured disk size / build time), eleven questions |
| `GRILL-R3-QUESTIONS.md` | round 2 answers (verbatim), settled items R2-7…R2-17, erratum to Q13 (iv), answers to the owner's two questions, ten questions |
| `GRILL-R4-QUESTIONS.md` | closing record: round 3 answers (verbatim), resolution of the symlink and candidate-rule steers, status of every question |
| `DECISIONS.md` | D1–D21 with sources, breaking changes, deferred items, errata |
| `PLAN.md` | target layout, generator changes, batches B0–B7 with gates, transition across the shared module directories, follow-ups, risks |
| `probe/` | cold-build measurements on the real rstsr-ffi crates (today) and on synthetic declaration shapes (`README.md`, `gen.py`, `run.sh`, `rstsr_ffi_build2.sh`) |
| `prototype/` | the unified form generated for six real crates (`convert.py`), compile matrix, runtime smoke tests, measured cost after the change (`README.md`, `smoke/`) |
| `results/` | per-batch results (`B0-lapack-ffi.md` with gates, numbers, errata) |
| `GRILL-R<N>-ANSWERS.md` | owner-owned; the agent never creates or edits them |

Base: rstsr-ffi `ee7175b`, cudarc `ec1cac7` (v0.19.10), rstsr `5231fe66`,
hiprc `ef28fc6`. No code in any repository was changed by this grill so
far.

References: hiprc design decisions
(`~/Git-Repo/hiprc/.agents/logs/261019-grill-init/hiprc-design-decisions.md`),
the earlier dlpack-ffi grill (`../2026-10-03-dlpack-ffi/`), skills
`update-ffi-blas` / `update-ffi-dlpack` (rstsr-agents), memories
`libloading-symbol-deref`, `rstsr-no-decision-ids-in-code`.

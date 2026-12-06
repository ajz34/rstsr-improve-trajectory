# 2026-12-06 — FFI binding style grill (rstsr-ffi → current cudarc style)

**Status: grilling; round 2 answered and round 3 (closing round) issued
2026-12-06, round 3 not yet answered.**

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
| `probe/` | cold-build measurements on the real rstsr-ffi crates (today) and on synthetic declaration shapes (`README.md`, `gen.py`, `run.sh`, `rstsr_ffi_build2.sh`) |
| `prototype/` | the unified form generated for six real crates (`convert.py`), compile matrix, runtime smoke tests, measured cost after the change (`README.md`, `smoke/`) |
| `GRILL-R<N>-ANSWERS.md` | owner-owned; the agent never creates or edits them |
| `DECISIONS.md`, `PLAN.md` | written when the frontier is empty |

Base: rstsr-ffi `ee7175b`, cudarc `ec1cac7` (v0.19.10), rstsr `5231fe66`,
hiprc `ef28fc6`. No code in any repository was changed by this grill so
far.

References: hiprc design decisions
(`~/Git-Repo/hiprc/.agents/logs/261019-grill-init/hiprc-design-decisions.md`),
the earlier dlpack-ffi grill (`../2026-10-03-dlpack-ffi/`), skills
`update-ffi-blas` / `update-ffi-dlpack` (rstsr-agents), memories
`libloading-symbol-deref`, `rstsr-no-decision-ids-in-code`.

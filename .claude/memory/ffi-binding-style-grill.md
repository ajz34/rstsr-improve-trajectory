---
name: ffi-binding-style-grill
description: State of the rstsr-ffi → current-cudarc-style grill (opened 2026-12-06) — what rounds 1–2 settled, the round-2 erratum, and the ten questions of the closing round 3
metadata:
  type: project
---

Record in `2026-12-06-ffi-binding-style/` (INIT, FACTS, R1, R2, R3, probe/, prototype/; evidence digest in `ffi-binding-style-facts`, generator quirks in `rstsr-ffi-generator-quirks`).

Settled by round 1 (owner, 2026-12-06):
- Drivers: consistency with cudarc and future FFI crates; uncontrolled **disk size** under `dynamic-loading` (owner's correction: disk size of debug builds, not code size; rstsr-ffi's readme already warns about it) plus one huge stack function (AOCL `flame`: one `DyLoadLib::new` with 15 237 `get_symbol` calls).
- In (as revised by round 2): one generated file per module, per-symbol lazy loading, feature `dynamic-loading` only.
- Out: a Rust generator (Python stays), multi-version merge, header download, safe wrappers ("we are pure FFI"), link-mode features and an ffi `build.rs` (round 2: "we only do what `sys/mod.rs` does in cudarc; we handle how to link for API caller").
- Breaking changes accepted; task scope rstsr-ffi only — **rstsr itself is not changed in this task** (round 2, Q16; it depends on the ffi crates by version, so it keeps the published ones).

Settled by round 2 (owner, 2026-12-06): Python restructured (Q7); bindgen is `cargo install`ed and **not pinned** — may be updated (Q8); runtime library path deferred, not this round (Q9); only feature `dynamic-loading`, default features stay module-only/link mode (Q10/Q11; `fallback-dynamic-loading` open → Q19); data globals → accessors (Q12); loading behaviour with non-generic lookup + `AtomicPtr` cache (Q13; erratum: the library handle is **per module**); pilot lapack-ffi first (Q15); minor bumps in rstsr-ffi only (Q16); consumer profile guidance documented (Q17). A later runtime library path needs no breaking API change (answered).

Round 3 asked (closing round, unanswered at time of writing): copied modules stay copies (Q14, owner asked for an explanation), `--check` + CI pinning bindgen in the workflow only (Q18), no `fallback-dynamic-loading` (Q19), variadic functions → fixed-arity wrappers in both modes (Q20, 30 declarations), one adapter shape in both modes vs bare extern in link mode (Q21), hand-written `src/dyload.rs` per crate + first-candidate-wins rule (Q22), CI matrix + macOS job for accelerate (Q23), bindgen updated once at the pilot start (Q24), skill rewrite + ADR (Q25), plan batches B0–B7 (Q26).

Owner phrases worth remembering: "we are pure FFI"; "bindgen as library and python do not affect the user's FFI code, it's just parsing"; headers are provided manually (no download step); "we are only doing what `sys/mod.rs` do in cudarc".

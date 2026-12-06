---
name: ffi-binding-style-grill
description: State of the rstsr-ffi → current-cudarc-style grill (2026-12-06) — CLOSED; decisions D1–D21 and plan B0–B7 are written, implementation not started and gated on the owner's go per batch
metadata:
  type: project
---

Record in `2026-12-06-ffi-binding-style/` (INIT, FACTS, R1–R4, probe/, prototype/, **DECISIONS.md, PLAN.md**; evidence digest in `ffi-binding-style-facts`, generator quirks in `rstsr-ffi-generator-quirks`, packaging in `cargo-publish-symlinks`).

**Closed 2026-12-06 after round 3.** The owner's closing note: "first write decisions and plan. Do not implement immediately." → both written. The owner then said "Proceed to B0 … create a new branch": **B0 done the same day** — branch `261206/unified-dyload-lapack` of rstsr-ffi, commit `809626d` (local, unpushed; PR on owner's word), results + errata in `2026-12-06-ffi-binding-style/results/B0-lapack-ffi.md`. **Owner's B0-review revision: the loader is generated INTO each module's mod.rs from a per-module table in the script — no crate-level dyload.rs/dyload_impl.rs, duplication accepted; playground tests moved to tests/playground.rs** (D8/D13 revised). Next: owner reviews the branch, then B1 openblas (its first-wins rule = `keep_all=False` in the emitter).

Settled by round 1 (owner, 2026-12-06):
- Drivers: consistency with cudarc and future FFI crates; uncontrolled **disk size** under `dynamic-loading` (owner's correction: disk size of debug builds, not code size; rstsr-ffi's readme already warns about it) plus one huge stack function (AOCL `flame`: one `DyLoadLib::new` with 15 237 `get_symbol` calls).
- In (as revised by round 2): one generated file per module, per-symbol lazy loading, feature `dynamic-loading` only.
- Out: a Rust generator (Python stays), multi-version merge, header download, safe wrappers ("we are pure FFI"), link-mode features and an ffi `build.rs` (round 2: "we only do what `sys/mod.rs` does in cudarc; we handle how to link for API caller").
- Breaking changes accepted; task scope rstsr-ffi only — **rstsr itself is not changed in this task** (round 2, Q16; it depends on the ffi crates by version, so it keeps the published ones).

Settled by round 2 (owner, 2026-12-06): Python restructured (Q7); bindgen is `cargo install`ed and **not pinned** — may be updated (Q8); runtime library path deferred, not this round (Q9); only feature `dynamic-loading`, default features stay module-only/link mode (Q10/Q11; `fallback-dynamic-loading` open → Q19); data globals → accessors (Q12); loading behaviour with non-generic lookup + `AtomicPtr` cache (Q13; erratum: the library handle is **per module**); pilot lapack-ffi first (Q15); minor bumps in rstsr-ffi only (Q16); consumer profile guidance documented (Q17). A later runtime library path needs no breaking API change (answered).

Round 3 settled (owner, 2026-12-06): copies → **symlinks** (already the repo convention: crate-independent generated file is a symlink, crate-dependent `mod.rs` a real file; the generated single file must stay crate-independent), CI pins bindgen in the workflow only and moves on the owner's instruction, this migration uses an updated bindgen, no `fallback-dynamic-loading`, variadic functions → fixed-arity wrappers in both modes, one adapter shape in both modes (cudarc's form), hand-written `src/dyload.rs` per crate, **candidate rule follows the current rule per crate** (no unification), CI matrix + macOS job, skill + ADR, batches B0–B7 with pilot `rstsr-lapack-ffi`.

Key design points to remember (D-numbers live in DECISIONS.md only, never in code): per-symbol `static AtomicPtr<()>` cache + one non-generic `lookup` (cudarc's literal `OnceLock<_F>` is bigger than today's code); loader per module, hand-written; only feature `dynamic-loading` (no alias), default features stay link mode; no rstsr change in this task; a later runtime library path is additive (no breaking change).

Owner phrases worth remembering: "we are pure FFI"; "bindgen as library and python do not affect the user's FFI code, it's just parsing"; headers are provided manually (no download step); "we are only doing what `sys/mod.rs` do in cudarc"; "try first consider symlink, and separate crate-dependent (no symlink) and crate-independent (use symlink)"; "try follow current rule".

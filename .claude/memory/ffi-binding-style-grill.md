---
name: ffi-binding-style-grill
description: State of the rstsr-ffi → current-cudarc-style grill (opened 2026-12-06) — what round 1 settled and what is still open
metadata:
  type: project
---

Record in `2026-12-06-ffi-binding-style/` (INIT, FACTS, R1, R2; evidence digest in `ffi-binding-style-facts`).

Settled by round 1 (owner, 2026-12-06):
- Drivers: consistency with cudarc and future FFI crates; uncontrolled **disk size** under `dynamic-loading` (owner's correction: disk size of debug builds, not code size; rstsr-ffi's readme already warns about it) plus one huge stack function (AOCL `flame`: one `DyLoadLib::new` with 15 237 `get_symbol` calls).
- In: one generated file per module for all link modes, per-symbol lazy loading, features `dynamic-linking` / `static-linking` / `fallback-dynamic-loading`.
- Out: a Rust generator (Python stays; owner asked for a bindgen-library vs Python comparison → agent verdict: Python for this task, revisit when a second repo shares the generator), multi-version merge, header download, safe wrappers ("we are pure FFI").
- Breaking changes accepted; task scope rstsr-ffi only (hiprc is the precedent/donor, dlpack-ffi and libcint-rs not now); artifacts = skill + ADR in rstsr-agents + this discussion.

Round 2 asked (unanswered at time of writing): Python restructured (Q7), pin tools + `--check` drift job (Q8), runtime library path — set-before-first-use now, after-first-use deferred (Q9), feature names/set/default (Q10), link directives from an ffi `build.rs` (Q11), data globals → `pub unsafe fn X() -> *mut T` accessors resolving per call because 3 of 52 are thread-local (Q12), loading diagnostics + probe + `loaded_library_paths()` + non-generic lookup and `AtomicPtr` cache (Q13, measured in `ffi-dyload-disk-size-facts`), copied modules stay copies (Q14), pilot = lapack-ffi, accelerate last (needs macOS) (Q15), minor version bumps + one rstsr rename PR (Q16), consumer profile guidance `incremental = false` / `debug = false` (Q17).

Owner's correction after round 1: the second driver is **disk size** under dynamic-loading ("not the size of code"), plus build time as seen from real projects integrating rstsr; both were then measured.

Owner phrases worth remembering: "we are pure FFI"; "bindgen as library and python do not affect the user's FFI code, it's just parsing"; headers are provided manually (no download step).

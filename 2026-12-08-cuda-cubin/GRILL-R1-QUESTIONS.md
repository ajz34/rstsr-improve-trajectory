# Grill round 1 — CUBIN alongside NVRTC in `rstsr-cuda`

Agent-authored 2026-12-08. This file records the questions as put to the
owner; R1 was answered on screen, and the answers are transcribed in
[`GRILL-R2-QUESTIONS.md`](GRILL-R2-QUESTIONS.md). Answers files are
user-owned, so no `GRILL-R1-ANSWERS.md` was created by the agent.

Facts inline; the full context is in
[`GRILL-INIT-PROMPT.md`](GRILL-INIT-PROMPT.md). "yes" accepts the
recommendation.

## Round 1

❓ **Q1** - **Default artifact and the actual goal**: Which decision are you
making: (a) CUBIN is the default for native-arch kernels, PTX is the explicit
diagnostic path — CuPy’s model; (b) CUBIN is opt-in only (`sm_`/`cubin`), PTX
stays default; (c) `auto` selects CUBIN only when NVRTC’s PTX ISA is newer
than the driver supports, preserving PTX on matched systems; or (d) no CUBIN,
fix deployment by pinning the toolkit/NVRTC or documenting the driver
requirement?

The tradeoffs are real: (a) fixes #189 without user action and removes
per-run JIT, but makes cold compiles and the arch matrix slower and changes
the default artifact; (b) is the smallest, reversible change, but #189 stays
unless the user knows the flag; (c) preserves matched-system behavior but
needs driver/NVRTC version detection, still JITs, and is a policy CuPy does
not use; (d) is not a library fix.

➡️ **Adopt (a) as the target, delivered as (b) first and flipped after
evidence.** CuPy has shipped CUBIN-by-default since CUDA 11.1, and the
failure mode is user-facing, not hypothetical. If cold CI/arch-matrix compile
time is your dominant constraint, choose (c) now; otherwise accept the staged
(a).

---

❓ **Q2** - **One selector or two**: CuPy exposes a single boolean,
`CUPY_COMPILE_WITH_PTX`; rstsr already has `RSTSR_CUDA_ARCH` for the arch
matrix. Should the new surface be: (a) one `RSTSR_CUDA_ARCH` with
`auto | cubin | ptx | sm_XY | compute_XY`; (b) `RSTSR_CUDA_ARCH` plus a
separate `RSTSR_CUDA_CODE=auto|ptx|cubin`; (c) only the NVRTC spellings
(`sm_XY`/`compute_XY`), no native aliases; or (d) a renamed variable such as
`RSTSR_CUDA_TARGET`, with `RSTSR_CUDA_ARCH` as a compatibility alias?

(a) mirrors NVRTC exactly and makes contradictory combinations impossible;
`auto` and `cubin` both mean native `sm_`, `ptx` means native `compute_`.
(b) is conceptually orthogonal but creates nine combinations, two of which
are impossible (`sm_`+PTX, `compute_`+CUBIN), so it needs either errors or
reinterpretation. (c) forces users to know their compute capability to force
PTX. (d) is cleaner naming but adds churn and a migration table.

➡️ **Choose (a), keep the name `RSTSR_CUDA_ARCH`, and document it as a
“target/format selector.”** CuPy’s bool is simpler but cannot express “PTX
for arch 70” or “CUBIN for arch 80”; rstsr needs that for the arch matrix.
The overloaded name is the price of one knob.

---

❓ **Q3** - **When is it read, and is env enough**: Should the selector be
read once per process at first kernel via `OnceLock`, exactly as today, with
`auto`/`cubin`/`ptx` resolved per ordinal and `sm_XY`/`compute_XY` fixed
process-wide? Or do you want a programmatic setter before first use, a
per-call API, or import-time semantics?

Once-per-process matches the lifetime of the in-memory kernel/function cache
and the loaded modules; per-call switching would fragment both and turn a
deployment knob into an API surface. CuPy reads at import; rstsr’s
first-kernel read is more forgiving in notebooks and test harnesses. The cost
is that one process cannot switch arches, so tests and the arch matrix must
use subprocesses.

➡️ **Keep env-only, first-kernel, once-per-process; document “set before the
first generated kernel,” and make the arch matrix the sanctioned multi-arch
mechanism.** If a Rust application genuinely needs to choose at runtime, add
a narrow setter before first use later, not now.

---

❓ **Q4** - **Who owns the NVRTC CUBIN call**: cudarc’s safe `Program::compile`
only extracts PTX. `nvrtcGetCUBIN`/`nvrtcGetCUBINSize` live in
`cudarc::nvrtc::sys`, and the low-level `result` functions are public. Do
you: (a) write a local helper in `rstsr-cuda` using `sys`/`result`, isolated
behind a safe function with an RAII program guard; (b) require an upstream
cudarc `compile_cubin_with_opts` PR and block rstsr on its release; (c) vendor
a safe wrapper crate; or (d) use an external nvcc/ptxas step?

(a) is ~40 lines of contained `unsafe`, keeps rstsr independent, and can be
deleted if upstream lands. (b) is the cleanest layering but puts the #189 fix
on someone else’s release cadence and leaves rstsr blocked. (c) adds a
dependency for one function. (d) adds a runtime toolchain dependency and a
process spawn, which is worse than NVRTC’s in-process ptxas.

➡️ **Choose (a): a small `kernel::cubin` module with a safe `compile_cubin`
function, RAII destruction, program-log capture, and a zero-size check; file
an upstream cudarc issue/PR as a follow-up, not a blocker.** If your review
policy forbids new `unsafe` in `rstsr-cuda`, say so now — then (b) becomes
mandatory and the default flip waits.

---

❓ **Q5** - **Cache invalidation and old artifacts**: The current key is
`FORMAT_VERSION + source + arch + options`; it does **not** include the NVRTC
version. CuPy’s key includes `_get_nvrtc_version()` and the
`(arch, code_type)` pair. Should this change: (a) bump `FORMAT_VERSION` 4→5
and add the NVRTC version (artifact kind is implied by the resolved
`sm_`/`compute_`), leave old `.ptx` files unreachable but on disk, and
document manual cleanup; (b) bump the format only, defer the NVRTC version;
(c) add the NVRTC version and auto-delete old `.ptx` entries; or (d) keep old
PTX entries usable under the new CUBIN path?

(a) matches CuPy and prevents silently reusing artifacts across toolkit
upgrades, at the cost of a one-time recompile after an upgrade. Old entries
are user data; deleting them automatically is hostile on shared/HPC caches.
The driver version should stay out of the key: CUBIN is driver-independent,
and PTX’s JIT cache is the driver’s business.

➡️ **Choose (a), no auto-delete; add a documented “clear/prune the cache”
command or script instead.** If you insist on no cache invalidation on
toolkit upgrades, choose (b) and accept stale codegen as a known tradeoff.

---

❓ **Q6** - **Arch fallback and cross-compilation**: CuPy caps the device arch
to NVRTC’s maximum and falls back to PTX when the device is newer. Rstsr
currently warns only when a `compute_` target is above the card. Should:
(a) `auto` cap to the highest NVRTC-supported arch and fall back to PTX
**with a warning**; explicit `cubin` fail if NVRTC cannot target the device;
explicit `sm_`/`compute_` targets be allowed even when they cannot load on the
current card, with a “won’t load here / cross-compile?” warning; (b) hard-fail
on any mismatch; (c) silently cap/fallback like CuPy; or (d) reject
non-hostable explicit targets?

(a) supports the arch matrix and cache pre-population, while keeping explicit
`cubin` predictable. Silent fallback hides a performance/arch issue; hard
failure breaks legitimate cross-compilation. The mixed-arch process caveat
remains: `auto`/`ptx`/`cubin` resolve per ordinal, fixed `sm_`/`compute_`
values apply to all ordinals.

➡️ **Choose (a); use `nvrtcGetSupportedArchs` rather than copying CuPy’s
hardcoded version table, and warn rather than silently fall back.** If you
prefer the smallest possible policy, choose (b) and give up cross-compilation
from one card.

---

❓ **Q7** - **What evidence gates the default flip**: What is the minimum
evidence before CUBIN becomes the default: (a) unit tests plus the full
`entry_develop` suite on a normal GPU in both modes, plus the reporter’s
V100/driver 550.163.01 on NVRTC 12.6.3 and 12.8.1 from an empty cache, plus
cold/warm timing and cache-size measurements; (b) unit tests plus a normal GPU
only, trusting the reporter’s manual check of the two issue paths; or
(c) require CI hardware with driver 550, which rstsr does not have?

The issue currently proves the two named kernels and REST J/K, not the full
kernel suite. The default flip changes every generated kernel’s artifact, so
a two-path check is thin evidence. A second host/driver would be better; if
unavailable, the honest fallback is to ship the capability opt-in and defer
the default.

➡️ **Choose (a), with the default flip gated on the reporter’s full-suite
run; if that run is unavailable, ship (b)-style opt-in only and do not flip
the default.** Land it as two commits in one PR — capability first, default
flip second — so the flip is independently revertible. Is the reporter
available for that validation?

---

❓ **Q8** - **Scope, decision record, and how much CuPy to copy**: Is this a
`rstsr-cuda` change plus docs, plus a canonical ADR in `rstsr-agents/adr/`
(the old “CUBIN only if measured load latency demands” rationale is
superseded by a compatibility requirement), plus a cudarc upstream follow-up?
And which CuPy knobs do you actually want: default CUBIN and NVRTC-versioned
cache key yes; `CACHE_IN_MEMORY` no (use `RSTSR_CUDA_CACHE=off`);
`CACHE_SAVE_CUDA_SOURCE` and `DUMP_CUDA_SOURCE_ON_ERROR` optional;
`CUDA_COMPILE_WITH_DEBUG` and `NVRTC_USE_PCH` are CuPy-specific and not needed
for this decision?

The temptation is to copy CuPy’s whole environment surface because it is
familiar. Most of it is orthogonal to #189; the essential parity is the
artifact default, the arch cap, and the cache key.

➡️ **Choose: `rstsr-cuda` + `lib.rs`/readme env table + arch-matrix comments
+ a new canonical ADR superseding the deferral; upstream cudarc as a
follow-up; add `RSTSR_CUDA_LOG` for observability; skip PCH, nvcc, and the
extra cache knobs unless a concrete need appears.** If you want to amend the
existing decision rather than write a new ADR, say so; I would not bury a
changed rationale in the old record.

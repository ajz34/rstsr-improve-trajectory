# Decisions — CUBIN alongside NVRTC in `rstsr-cuda`

Agent-authored 2026-12-08 from the grill in this directory
([`GRILL-R1-QUESTIONS.md`](GRILL-R1-QUESTIONS.md),
[`GRILL-R2-QUESTIONS.md`](GRILL-R2-QUESTIONS.md)). The grill is **closed**
(D10). "Settled" means the owner's word in the grill; "plan" means an
implementation detail delegated to [`PLAN.md`](PLAN.md).

## Owner's round 2 answers (transcribed from screen; agent-authored)

> Q6: Note that book (user guide) is stale currently, and not going to update
> there. I suggest your docs are actually adr.
>
> Others follow your suggestion.

Read as: Q1 (a), Q2 (a), Q3 (a), Q4 (a), Q5 (a), Q6 (a) with the documentation
part narrowed to the ADR, Q7 yes (close). The R1 answers are transcribed in
`GRILL-R2-QUESTIONS.md`; no answers file was created by the agent.

## Settled

**D1 — CUBIN is the default for native-arch kernels; the project is alpha.**
The fix for [#189](https://github.com/RESTGroup/rstsr/issues/189) is to make
NVRTC emit CUBIN for the device's native `sm_<maj><min>` and load it directly,
instead of emitting PTX that the r550 driver rejects. `ptx`/`compute_XY`
remain the explicit forward-compatible/diagnostic path. `rstsr-cuda` is
unreleased and will stay alpha for some time; large behavior changes are
accepted, so no compatibility staging is required. This applies to every
NVRTC-generated kernel, not to cuBLAS/cuSOLVER kernels.

**D2 — One selector, `RSTSR_CUDA_ARCH`, kept by name.**

| value | NVRTC target | artifact | load |
|---|---|---|---|
| unset or `auto` | `sm_<maj><min>` | CUBIN | direct |
| `cubin` | `sm_<maj><min>` | CUBIN | direct |
| `ptx` | `compute_<maj><min>` | PTX | driver JIT |
| `sm_XY` | `sm_XY` | CUBIN | direct |
| `compute_XY` | `compute_XY` | PTX | driver JIT |

`auto`/`cubin`/`ptx` resolve per ordinal; `sm_XY`/`compute_XY` are
process-global. The name is kept because `sm_`/`compute_` are NVRTC's arch
spellings and the arch matrix already uses it; it is documented as a
target/format selector. `ptx` is **not** the old-driver workaround: it
re-enables the driver-JIT gate and still fails #189.

**D3 — Runtime semantics: env-only, read at first kernel.**
The value is read once per process through the existing `OnceLock` when the
first generated kernel is compiled; there is no programmatic setter and no
per-call API. Empty or whitespace-only means unset/`auto` silently. Any other
unparsable value warns once and falls back to `auto`; it does not hard-fail.
Unit tests cover empty, whitespace, uppercase, malformed `sm_`/`compute_`,
unknown words, and the alias/cache sharing.

**D4 — Local implementation, no upstream cudarc follow-up.**
Implement the NVRTC CUBIN call in `rstsr-cuda`. cudarc's safe `Program::compile`
only returns PTX; the helper uses the public low-level
`cudarc::nvrtc::result` functions for program creation/compilation/log/
destruction and `cudarc::nvrtc::sys::nvrtcGetCUBIN`/`nvrtcGetCUBINSize` for
the artifact. Keep it in a private module behind a safe
`compile_cubin(source, arch, options) -> Result<Vec<u8>>` (or equivalent),
`pub(crate)` only, with one RAII program guard, the NVRTC program log on
failure, and a zero-size check. `kernel.rs` calls the safe function; no
`unsafe` is added outside that module. No `nvcc`/`ptxas` subprocess, no
cudarc PR, no vendored wrapper crate. Error text includes the
`RSTSR_CUDA_ARCH` value and a `cubin`/unset hint for
`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`.

**D5 — Cache: new format, NVRTC-versioned key, no automatic deletion.**
Bump `FORMAT_VERSION` 4→5; add the NVRTC version to `disk_hash`; use the
resolved target (not the raw alias) so `auto` and `cubin` share a native-`sm_`
entry and `ptx` and `compute_<device>` share a `compute_` entry. Store CUBIN
bytes with a `.cubin` extension and PTX with `.ptx`. The driver version does
not enter the key: CUBIN is driver-independent, and PTX JIT caching is the
driver's concern. Existing `.ptx` entries become unreachable but are not
deleted; document manual cleanup (`RSTSR_CUDA_CACHE=off` or remove the cache
directory). No auto-prune, no TTL, no eviction.

**D6 — Arch policy: cap and warn, allow cross-compilation.**
`auto` uses the exact native arch when NVRTC supports it; if the device is
newer than NVRTC, cap to the highest supported arch and fall back to PTX with
a warning. Use `nvrtcGetSupportedArchs` rather than a hardcoded CuPy-style
table. Explicit `cubin` fails if NVRTC cannot target the device. Explicit
`sm_XY`/`compute_XY` are allowed even when they cannot load on the current
card, with a warning that they are cross-compile targets; `sm_` cross-major
cubins never load, while `compute_` PTX is forward-compatible only
down-target. If `auto`'s capped PTX is also unsupported by the driver (device
newer than NVRTC and driver older than NVRTC's PTX ISA), error with both
constraints; do not silently choose another target.

**D7 — Evidence and rollout: one PR, two commits, final state CUBIN default.**
The PR's final state is CUBIN default; there is no opt-in-only release. Commit
1 adds the selector/compile/load/cache capability and may keep PTX as the
default so the diff is reviewable; commit 2 flips `auto` to native CUBIN and
adds the evidence, so the flip is independently revertible. Local evidence is
mandatory: the full `entry_develop` suite in default-CUBIN and explicit `ptx`
modes, plus the #189 kernels (`rstsr_matmul_mirror`, `rstsr_index_select`) and
the reporter's REST J/I/K checks. The reporter's V100/driver 550.163.01 full
suite on NVRTC 12.6.3 and 12.8.1 from an empty cache is strongly preferred and
should be run before merge when reachable, but it is **not** a hard merge gate
under alpha. Record cold/warm timings and cache size. One PR; no PR without
the owner's word.

**D8 — Documentation is the canonical ADR; the book is out of scope.**
Write the decision as a new canonical ADR in `rstsr-agents/adr/` (next free
number is `adr-0015`; proposed title
`adr-0015-cuda-nvrtc-cubin.md`), superseding the old "CUBIN only if measured
load latency demands" rationale with the compatibility requirement. Do **not**
update `book/` (the user guide is stale and out of scope) and do not add a
separate readme guide. The code-adjacent `lib.rs` environment comment is
corrected as part of the code change because it currently says PTX-only; that
is not a user-guide deliverable. Add `RSTSR_CUDA_LOG=1` as a one-line
first-kernel stderr diagnostic (device, raw env, resolved target/artifact,
cache path, NVRTC version). Skip CuPy's PCH, nvcc `--generate-code`,
`CACHE_IN_MEMORY`, source-dump, and debug knobs. No cache-write-failure
warning, no auto-prune, no cudarc change, and no trajectory paths in tracked
code.

**D9 — Concurrent cold compiles are accepted, not locked.**
Do not add a per-key or cross-process lock in this change. Document that two
threads or MPI ranks may compile the same cold key more than once; the cache
stays correct. Revisit a cross-process lock only if cold-start measurements
show a real cost.

**D10 — Grill closed.**
With D1–D9 the frontier is empty; implementation details live in `PLAN.md`.
This session edited no `rstsr` or cudarc code, ran no build or test, and did
not open a PR. The implementing session owns the changes.

## Delegated to PLAN

Module names, exact error strings, the unit-test list, `KernelImage` shape,
`.cubin` validation (ELF/length), `RSTSR_CUDA_LOG` exact format, the
`arch-matrix.sh` handling, and the ADR draft body are plan items, not open
decisions.

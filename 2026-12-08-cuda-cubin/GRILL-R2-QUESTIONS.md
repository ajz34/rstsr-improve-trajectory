# Grill round 2 — CUBIN alongside NVRTC in `rstsr-cuda`

Agent-authored 2026-12-08. Round 1 was answered on screen; the answers are
transcribed below, clearly marked as agent-authored. Answers files are
user-owned; no `GRILL-R1-ANSWERS.md` was created by the agent. The owner's
alpha note is new information: it reopens only the sequencing, name, and scope
edges, not the decision to adopt CUBIN.

## Background: round 1 answers as received on screen (agent transcription)

Owner's answers, verbatim:

> Q2: (a). Also note, rstsr-cuda has not been released yet, and will stay
> alpha for several time. So large behavior change is accepted; this comment
> not only applied to this question, but the whole grill session. I may accept
> your (a) recommended option since I feel it's already comprehensive and
> good, but if you have better ideas, you can also propose.
>
> Q4/Q8: We may not seek cudarc follow-up. Currently only patch local work
> here. Others follow your suggestion.
>
> Other questions follow your recommendation.

**Settled by round 1** (to be carried into `DECISIONS.md` at close):

- **R1-1 — Default target.** CUBIN is the target default for native-arch
  kernels; PTX stays as the explicit diagnostic path. Round 1 chose a staged
  rollout (capability first, default later); Q1 below revisits only that
  sequencing because of the alpha note.
- **R1-2 — One selector.** `RSTSR_CUDA_ARCH` with
  `auto | cubin | ptx | sm_XY | compute_XY`; `auto`/`cubin` mean native
  `sm_`, `ptx` means native `compute_`, and the two explicit targets keep
  their NVRTC meaning. Q2 below revisits only the name.
- **R1-3 — Runtime surface.** Env-only, read once per process at first
  kernel via `OnceLock`; `auto`/`cubin`/`ptx` resolve per ordinal;
  `sm_XY`/`compute_XY` are process-global; no programmatic setter.
- **R1-4 — Local ownership.** Implement the NVRTC CUBIN call in
  `rstsr-cuda`, not through an upstream cudarc PR. Q4 below fixes the module
  boundary and API.
- **R1-5 — Cache.** Bump `FORMAT_VERSION` 4→5 and add the NVRTC version to
  the key; old `.ptx` files stay unreachable but on disk; no automatic
  deletion; document manual cleanup. The driver version does not enter the
  key.
- **R1-6 — Arch policy.** `auto` caps to NVRTC's highest supported arch and
  falls back to PTX **with a warning**; explicit `cubin` fails when NVRTC
  cannot target the device; explicit `sm_`/`compute_` targets may be
  cross-compile targets and warn when they cannot load on the current card;
  use `nvrtcGetSupportedArchs`, not a hardcoded CuPy-style table.
- **R1-7 — Evidence.** Full `entry_develop` suite in both modes on a normal
  GPU, plus the reporter's V100/driver 550.163.01 on 12.6.3 and 12.8.1 from
  an empty cache, plus timing/cache measurements; two commits in one PR
  (capability, then default flip) so the flip is revertible. Q1 below
  revisits the gate under alpha.
- **R1-8 — Scope.** `rstsr-cuda` code + `lib.rs`/readme env table +
  arch-matrix comments + a canonical ADR in `rstsr-agents/adr/`; add
  `RSTSR_CUDA_LOG`; skip CuPy's PCH, nvcc, and extra cache knobs. No upstream
  cudarc follow-up. Q6 below confirms what "local only" includes.

**The alpha note, applied to the whole grill.** The owner states that
`rstsr-cuda` is unreleased and will stay alpha for some time, so large
behavior changes are accepted. Consequence: backward-compatibility staging
for downstream users is unnecessary; correctness evidence and a revertible
history still are. This is why Q1, Q2, and Q6 exist.

**Carried into the plan without reopening** (say so in an answer if any of
these is wrong):

- `RSTSR_CUDA_LOG=1` prints one stderr line at first kernel per ordinal:
  device ordinal/name, compute capability, raw `RSTSR_CUDA_ARCH`, resolved
  target, artifact (`ptx`/`cubin`), cache directory, and NVRTC version. No
  logging crate, no per-kernel spam.
- No `CACHE_IN_MEMORY` analogue: `RSTSR_CUDA_CACHE=off` already expresses it.
  No PCH, no nvcc `--generate-code`, no `CUDA_COMPILE_WITH_DEBUG`; debug is
  the existing profile's `-lineinfo`.
- No automatic cache eviction; document manual cleanup. Old `.ptx` entries
  remain unreachable but on disk after the format bump.
- If `auto` caps to an NVRTC-supported PTX and the driver still rejects it,
  error with both constraints (device newer than NVRTC, driver older than the
  NVRTC PTX ISA); do not silently pick something else.
- The cache key uses the resolved target, so `auto` and `cubin` share a
  native-`sm_` entry, and `ptx` and `compute_<device>` share a `compute_`
  entry.
- This session does not implement or test anything; another session owns the
  issue.

## Round 2

❓ **Q1** - **Alpha and the default flip: keep the staged rollout or ship
CUBIN default directly?** R1-Q1 accepted `(a)` as the target with a staged
delivery (opt-in first, default later), and R1-Q7 gated the default flip on
the reporter's full suite. The alpha note removes the backward-compatibility
reason for staging, but not the correctness risk of changing every generated
kernel's artifact. Options:

- (a) **Alpha-direct, reporter preferred.** One PR, CUBIN default from the
  first commit, with the implementation and the default behavior in two
  separate commits for revertibility. Local full `entry_develop` suite is
  mandatory; the reporter's V100 full suite is strongly preferred but is not
  a hard merge gate if the reporter is unavailable. The issue's two kernels
  and REST J/I/K must be among the checks.
- (b) **Alpha-direct, reporter hard gate.** Same one PR, but do not merge
  until the reporter has run the full suite on driver 550.
- (c) **Keep the R1 staging.** Merge opt-in capability first, flip the
  default only after the reporter validates; slower but keeps the default
  unchanged until evidence exists.
- (d) **Keep PTX default.** Ship `sm_`/`cubin` opt-in only and do not flip in
  this wave.

Recommendation: **(a)**. Alpha makes a staged opt-in release unnecessary,
and two commits preserve the revert. Correctness still needs the local full
suite; the reporter's full suite is the strongest second-arch evidence, so
run it before merge if at all reachable, but do not let an unavailable
reporter block an alpha fix that has a green local suite and the issue's
explicit paths.

---

❓ **Q2** - **Keep the name `RSTSR_CUDA_ARCH`, or rename while alpha makes it
free?** The values are NVRTC arch spellings plus two native aliases; `ptx`
and `cubin` are artifacts, not architectures, so the name is already slightly
overloaded. Options:

- (a) Keep `RSTSR_CUDA_ARCH`; document it as the target/format selector.
- (b) Rename to `RSTSR_CUDA_TARGET` now, with no compatibility alias.
- (c) Rename to `RSTSR_CUDA_KERNEL` now, with no compatibility alias.
- (d) Keep `RSTSR_CUDA_ARCH` and add one of the new names as an alias.

Recommendation: **(a)**. `sm_`/`compute_` are NVRTC's arch spellings, the
arch matrix and `scripts/arch-matrix.sh` already use the name, and one
five-row table removes the ambiguity. Alpha means a rename would be cheap,
but it would touch docs/tests/scripts for no semantic gain; `ptx`/`cubin` are
acceptable values under a documented "target/format" selector. If you want
the cleaner name, choose (b) or (c) now; there will not be a cheaper time.

---

❓ **Q3** - **Invalid and empty environment values: warn, fail, or ignore?**
The current parser rejects anything but `compute_<digits>` and falls back to
the default with a warning. With five value kinds, a typo is easier. Options:

- (a) Empty or whitespace-only = unset/`auto`, silently; any other
  unparsable value warns once and falls back to `auto`; no hard failure.
- (b) Unparsable value is a hard error at first kernel; empty = `auto`.
- (c) Warn and fall back, but add `RSTSR_CUDA_STRICT_ENV=1` to make it a hard
  error for CI.
- (d) Ignore invalid values silently and use `auto`.

Recommendation: **(a)**. An environment knob is a deployment surface; a
typo should not take down a job, and a one-time warning is enough to debug
it. Empty is a common way to say "unset", so it should behave as `auto`
without noise. Unit tests cover empty, whitespace, uppercase, `sm_` with no
digits, `compute_` with no digits, and unknown words.

---

❓ **Q4** - **Where does the `unsafe` CUBIN call live, and what is its safe
API?** R1 chose a local helper; the remaining choice is the boundary. cudarc
offers safe `result::create_program`/`compile_program`/`get_program_log`/
`destroy_program` (some unsafe) and raw `sys::nvrtcGetCUBIN`/
`nvrtcGetCUBINSize`. Options:

- (a) A private `kernel::compile` (or `kernel::cubin`) module with a safe
  `compile_cubin(source, arch, options) -> Result<Vec<u8>>`; `unsafe` is
  confined to the `result`/`sys` calls, with one RAII program guard, program
  log on failure, and a zero-size check. `kernel.rs` calls the safe function;
  nothing is public.
- (b) Inline the `unsafe` in `kernel.rs` next to the PTX path.
- (c) Put it in the existing `cudarc_wrap` / machine layer.
- (d) Shell out to `nvcc`/`ptxas`.

Recommendation: **(a)**. Keep the safe/unsafe boundary at one small module,
use `cudarc::nvrtc::result` for program creation/compilation/log/destruction
and `sys` only for `nvrtcGetCUBIN`/`nvrtcGetCUBINSize`; do not duplicate
cudarc's RAII. The function is `pub(crate)` only, and its failure path returns
the NVRTC log plus the `RSTSR_CUDA_ARCH` value so the #189 hint can say "use
`cubin`/unset; `ptx` re-enables the driver-JIT gate". (b) is acceptable but
harder to review; (c) misplaces a compiler concern in the library-wrapper
layer; (d) is rejected.

---

❓ **Q5** - **Concurrent cold compiles: accept duplicates, or add a lock?**
`kernel_function` releases the in-memory lock before compiling, and there is
no per-key or cross-process lock. Two threads or MPI ranks can compile the
same key on a cold cache; with CUBIN the duplicate includes ptxas, so the
waste is larger than today's PTX compile. Options:

- (a) Defer: no lock; document that concurrent cold starts may compile the
  same key more than once; the cache stays correct because writes are
  per-file.
- (b) Add an in-process per-key lock only; cross-process duplicates remain.
- (c) Add a cross-process lock file per key (`k_<hash>.lock`) and wait for
  the writer, then read its artifact.
- (d) Cross-process lock plus stale-lock breaking.

Recommendation: **(a)**. Correctness is unaffected, the duplicate cost is
one-time per cold key, and a lock adds permissions, stale-lock, and
failure-mode complexity that this compatibility change does not need. If MPI
cold-start measurements later show a real cost, (c) is the follow-up; an
in-process lock alone would not fix the MPI case.

---

❓ **Q6** - **What does "local only" include: code bytes, docs, and the
canonical ADR?** R1-Q8 proposed `rstsr-cuda` code + `lib.rs`/readme env table
+ arch-matrix comments + a new canonical ADR in `rstsr-agents/adr/`, and no
cudarc follow-up. The owner's "currently only patch local work here" is
clear about cudarc but not about the in-repo docs/ADR. Options:

- (a) Code in `rstsr-cuda`, docs in `lib.rs`/readme/arch-matrix, and a new
  canonical ADR in `rstsr-agents/adr/`; no cudarc change; the trajectory
  directory is the only record that mentions the grill (no trajectory paths
  in tracked code). No cache-write-failure warning, no auto-prune, no extra
  CuPy knobs.
- (b) Code + docs only; skip the ADR; keep the decision only in this
  trajectory directory.
- (c) Code only; do not touch docs or ADR.
- (d) (a) plus a one-time warning when the disk cache is enabled but cannot
  be created/written (scope expansion).

Recommendation: **(a)**. "Local only" reads as "no upstream cudarc PR", not
"no decision record": `rstsr-agents/adr/` is the canonical place for the
changed rationale (compatibility, not load-latency), and the env table must
be where users read it. Keep the cache-write warning out of this change; it
is an independent behavior change and can be proposed separately if silent
recompiles become a reported problem.

---

❓ **Q7** - **Close the grill.** With Q1–Q6 accepted, the frontier is empty:
the remaining work is implementation detail (module names, exact error
strings, unit-test list, `FORMAT_VERSION`, `.cubin` extension, `RSTSR_CUDA_LOG`
format) that belongs in a plan, not in more decisions. If you accept, the
agent writes `DECISIONS.md` (D1–D…, including the alpha policy) and a short
`PLAN.md` for the implementing session, and opens no code change in `rstsr`.

➡️ **Yes — close the grill and record the decisions and plan.** If any of
Q1–Q6 is not accepted, name the alternative and the frontier stays open for
that branch only.

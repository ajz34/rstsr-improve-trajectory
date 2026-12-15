# Grill round 3 — architecture of hiprc's cudarc-compatible wrapper

Status: **stabilized 2026-12-12.** Answer in `GRILL-R3-ANSWERS.md`; one line per
question is enough. **"Yes" accepts the recommendation.** This round has two
jobs: settle the rules you added in round 2 Q2, and confirm that the whole
decision is understood the same way on both sides before anything is drafted.
The `double2` issue is excluded from here (another agent fixes it first).

## Your round-2 answers (background, written by the agent)

The answers arrived on screen, so no `GRILL-R2-ANSWERS.md` exists.

| Q | Your answer | Settled as |
| --- | --- | --- |
| Q1 | Recommendation | the device pointer is **translated**: `CUdeviceptr` is an integer in the compat `sys` tier, with generated wrappers, plus cudarc-shaped `DevicePtr`/`DevicePtrMut` traits |
| Q2 | Yes; the table must be **explicit, minimized and rule-strict** | rules written out below (Q1 of this round) |
| Q3 | Recommendation | a Rust pass of `bindings_generator`, run after bindgen; no build-time codegen |
| Q4 | Recommendation | safe-tier aliases generated; hand-written only the translated traits |
| Q5 | Recommendation | parity report at `docs/compat/cudarc-0.19.10.md`; CI fails on any diff |
| Q6 | Recommendation | native growth case by case; raw accessors `cu_stream`/`cu_event`/`cu_function` allowed, feature-gated; differing inherent methods listed only |
| Q7 | Recommendation | result tier: generated aliases; hand-written adapters only on demand (`driver`, `nvrtc`) |
| Q8 | Recommendation | all five test and CI additions |
| Q9 | Recommendation | no-semver rule in docs; `CUDARC_VERSION` constant; per-module cfg-gated alias as the consumer recipe |
| Q10 | (a) libloading 0.9 first: recommendation. (b) `double2`: **excluded** | libloading 0.9 is a prerequisite; `double2` is fixed by another agent before this feature |
| Q11 | Recommendation | phasing as listed, with `double2` replaced by "landed beforehand" |
| Q12 | (a) | the agent drafts the decision record and the doc wording as files in this task directory |

## The decision as the agent understands it

This is the outline of the decision record. Q3 asks whether it is complete and
correct.

**A. What hiprc provides.** Module `hiprc::import_as_cuda`, cargo feature
`import-as-cuda` (off by default), sub-modules gated by the hiprc module
features they need. General purpose: it follows the pinned cudarc surface
(0.19.10) wherever HIP has a counterpart; rstsr is the first customer and the
integration test. It promises no API stability across hiprc releases, not even
patch releases; the pin may move without a hiprc minor bump. It exports
`CUDARC_VERSION`. Scope: `driver`, `runtime`, `cublas`, `cublaslt`, `cusolver`,
`cusparse`, `curand`, `cufft`, `cutensor`, `nvrtc`, `nccl`, and `types`.

**B. How it is produced.** A Rust pass of `bindings_generator`, run after
bindgen and after the safe and result wrappers exist. It reads the checked-in
bindings with `syn`, the fetched cudarc source at the pin, and the HIPIFY-derived
name table plus the override table. Output is checked in and never hand-edited.
CI regenerates it and fails on a diff. Never codegen in `build.rs`.

**C. FFI tier.** By default pure `pub use` aliases. On top of that, generated:
renaming constants (associated, plus module-level where cudarc has them), the
rebuilt cudarc flag types (`#[repr(u32)]` enums and the two bitfield newtypes),
primitive type aliases. Items whose HIP counterpart has a different signature
are not provided and are reported. Exceptions go through the translation table
only (Q1 of this round).

**D. Gating.** Availability by ABI node only, with `cfg`s copied from the hiprc
binding and variant-level `cfg`s inside the rebuilt flag types. No cudarc
version axis and no version constants.

**E. Safe tier.** Generated aliases from a type-pair table. Hand-written: only
the translated traits named by a table entry, and feature-gated CUDA-named raw
accessors (`cu_stream`, `cu_event`, `cu_function`). Inherent methods whose
signatures differ from cudarc's are listed, never wrapped. hiprc's own safe
wrapper grows only where HIP has a portable equivalent that hiprc lacks
(2026-12-09 policy), case by case.

**F. Result tier.** Generated aliases where identical after renaming.
Hand-written adapters only where a known consumer needs one (`driver`,
`nvrtc`), including the emulations kept out of `sys`; each is listed with its
reason. Everything else is `missing`.

**G. Parity report.** One line per public item of the pinned cudarc surface in
the covered modules and tiers, with a status: `aliased`, `renamed-variant`,
`rebuilt-flag-type`, `translated`, `signature-differs`, `shape-differs`,
`missing`. Checked in under `docs/compat/cudarc-0.19.10.md`. The committed
report is the baseline.

**H. Tests and CI.** `import-as-cuda` in the `check` matrix; a compile-only
type test; a cudarc-shaped GPU test (self-skipping, run locally); the drift job;
`bindings_generator` unit tests.

**I. Consumer recipe.** A cfg-gated alias at the top of each module that
imports cudarc, so existing `use cudarc::…` lines stay unchanged. No facade
crate and no macro from hiprc.

**J. Prerequisites and order.** libloading 0.9 (small change, first); the
`double2` fix (other agent, before this feature); decision record; generator
pass with FFI tier, report, CI; safe tier and result adapters; GPU test; then
the rstsr-cuda port in the rstsr repository.

**K. Records it touches.** Supersedes "trait-level cudarc compatibility is
rstsr's job, not hiprc's" in the 2026-10-19 initial design. Narrows the
raw-accessor wording of 2026-12-09 to `hip::safe` itself.

## Questions

❓ **Q1** - **Rules of the translation table** (your addition to round-2 Q2:
explicit, minimized, rule-strict). Seven rules, to be written into the decision
record and enforced by the generator.

- **T1, unit.** An entry is a *type*, never a function. Functions and traits
  are consequences the generator derives; nothing can be entered per function.
- **T2, closed set of shapes.** The only admitted shape is `integer-alias`: an
  integer alias (`c_ulonglong`) standing in for a hiprc pointer type that
  cudarc binds as an integer. The generator rejects any other shape until a
  decision record extends this list.
- **T3, content of an entry.** The cudarc type name; the hiprc type it
  replaces; the compat modules it applies to; optionally, safe-tier traits to
  re-shape, each naming the hiprc trait it bridges. Valid only if both types
  have the same size, asserted by a compile-time check in the generated code.
- **T4, all or none.** Every provided `sys` function whose hip signature
  references the hiprc type becomes a generated wrapper, with no exemption and
  no hand-made list. Structs referencing the type are never translated; they
  stay aliases and are reported `shape-differs`.
- **T5, safe tier.** Only the traits named in the entry are re-shaped: cudarc's
  signature, a blanket `impl` over the hiprc trait, conversion only. They are
  hand-written, and they are the only hand-written code of the compat safe
  tier.
- **T6, admission.** A new entry or a new shape needs a measured consumer
  benefit recorded in the decision record (the device pointer had 7 → 2
  statements in rstsr-cuda), generator unit tests, and an updated report.
  Entries are removed when hiprc or cudarc removes the difference.
- **T7, visibility.** The table lives in one place in the generator source. The
  report lists the table and every translated item with status `translated`.

The table today: one entry, `CUdeviceptr` ↔ `hipDeviceptr_t`, modules
`driver`, traits `DevicePtr` and `DevicePtrMut`.

➡️ Yes: these seven rules, one entry.

---

❓ **Q2** - **Implementation defaults** (small, listed so nothing is silently
assumed; object to any of them).
- The pass is a flag on the existing generator, keeping its flag-style command
  line: `cargo run -p bindings_generator -- --compat-cudarc <dir>`.
- The cudarc source is fetched by `scripts/fetch-cudarc-source.sh` into
  `~/rocm/downloads/hiprc-cudarc/cudarc-0.19.10/`, next to the header
  snapshots; the script records the tarball's sha256 in a `packages.tsv`, as
  `fetch-rocm-headers.sh` does.
- The pinned version is written once, in the generator's table; the generated
  module re-exports it as `CUDARC_VERSION`.
- The CI drift job downloads the same tarball from crates.io, checks the sha256,
  runs the pass and `git diff --exit-code`. It needs no header snapshots and no
  bindgen.

➡️ Yes.

---

❓ **Q3** - **Is the decision above complete and correct?** Section A to K is
what will go into the record `docs/decisions/<date>-cudarc-compat-layer.md`.
"Yes" means: nothing missing, nothing wrong; the agent may draft it, together
with the README section and the lib.rs doc wording, as files in this task
directory (round-2 Q12a).

➡️ Yes.

---

❓ **Q4** - **Non-goals to state in the record**: arbitrary cudarc-dependent
crates compiling unchanged; `cudnn`, `nvtx`, `cufile`, `cupti`, `cusolvermg`;
`no-std` and `static-linking` (hiprc has neither); the `f8` and `f4` features;
version constants of any kind; CUDA-context concepts (`cu_ctx`, `cu_device`,
primary contexts); build-time codegen; a facade crate or macro shipped by
hiprc; changes to the native FFI for the wrapper's sake; a tested aarch64
platform (that belongs to the `double2` change).

➡️ Yes: this list.

---

❓ **Q5** - **What the agent does after you confirm Q3**: (a) stop at the
drafts in this task directory; you coordinate the implementation as you did for
`double2`. (b) After you reviewed the drafts, this agent also implements the
generator pass (step 2 of the phasing) on a hiprc branch, uncommitted.

➡️ (a), unless you say (b).

---

## After this round

With Q1 and Q2 settled the frontier is empty: every branch has an answer or is
declared a non-goal. If Q3 is "yes", the next message from the agent is the
draft decision record, not another round of questions.

# Grilling round 1 — implementing GEMM compute-policy routing

Date: 2026-12-13. Agent-authored. Answers go in `GRILL-R1-ANSWERS.md` (user-owned).

Grilled: the implementation of the model settled in `DISCUSSION-UNDERSTANDING.md` (revision 3), for GEMM
in `rstsr-cuda`. Answer `yes` to accept the recommendation, or write your own.

## State of the tree

- Nothing outside this directory has been changed; no implementation has started.
- Two fact jobs are running in the background and will feed **round 2**, not this round:
  1. an impact survey of `CudaRuntimeFlags` (`Copy` removal), the type-level mode machinery and the
     existing matmul tests;
  2. a measurement probe of cuBLASLt emulation (reported `workspaceSize`, emulation-support capability,
     mantissa readback, and whether `cublasGemmEx`/Lt reach complex FP64 emulation).

## Facts established for this round (verified in this session, not from memory)

- `cublasEmulationStrategy_t` (`cublas_api.h:221-233`) has exactly three values: `DEFAULT = 0`
  ("equivalent to `PERFORMANT` unless the `CUBLAS_EMULATION_STRATEGY` environment variable is set"),
  `PERFORMANT = 1` ("use emulation when it provides a performance benefit"), `EAGER = 2` ("use
  emulation whenever possible"). **There is no "disable" value** — never emulating is expressed by not
  requesting an emulated compute type / math mode.
- `cublasMath_t` carries `CUBLAS_FP32_EMULATED_BF16X9_MATH = 4`, `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH = 8`,
  `CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION = 16`; compute types are
  `CUBLAS_COMPUTE_32F_EMULATED_16BFX9 = 78` and `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT = 79`.
- Handle-level controls that exist: `cublasSetEmulationStrategy`, `cublasSetEmulationSpecialValuesSupport`
  (`DEFAULT = 0xFFFF`, `NONE = 0`, `INFINITY = 1`, `NAN = 2`),
  `cublasSetFixedPointEmulationMantissaControl` (`DYNAMIC = 0`, `FIXED = 1`),
  `...MaxMantissaBitCount`, `...MantissaBitOffset`, `...MantissaBitCountPointer`.
- Earlier measurement on this machine (`.claude/memory/cublas-fixedpoint-emulation-strategy.md`): with the
  fixed-point compute type, **all three strategies emulate here**; `EAGER` changes the arithmetic
  (max rel err 1.5e-11 vs 4.53e-12) at no measurable speed cost; native FP64 is ~0.34 TF/s vs ~3 TF/s
  emulated. Consequence recorded there: a regression guard needs a **two-sided** accuracy band, because a
  "compare to CPU at 1e-9" test passes for a silent native fallback too.
- Earlier measurement (`.claude/memory/cuda-syrk-ignores-compute-mode.md`): cuBLAS `?syrk` **ignores a
  math mode that changes the arithmetic** (TF32 syrk measures plain `f32`); the crate therefore declines
  the syrk form for such modes and keeps it for `Default`/`Pedantic`.
- rstsr has **no runtime dtype enum**; `CudaDType` is a trait with a `CNAME` const. A runtime rule
  therefore needs its own output-type tag.
- Current public surface to be replaced: `ComputeType32F` / `ComputeType64F` / `ComputeType16F`, the
  `CudaMatMulMode` trait, the `WithMode` builder (exported in the crate prelude), the free function
  `matmul_with_mode_f`, and the entries `matmul_with_mode` / `matmul_with_output_mode` /
  `matmul_from_mode`. `CudaRuntimeFlags` derives `Clone, Copy, PartialEq, Eq, Debug`, is
  `#[non_exhaustive]`, and lives in a process-global `RwLock` plus a per-device `Option`.

---

❓ **Q1** - **Venue, branch, commits**: Do we implement directly in `rstsr/crates-device/rstsr-cuda` on a
new branch `261213/gemm-compute-policy`, leaving the working tree uncommitted until you explicitly say
otherwise, with this trajectory directory holding the design record and the probe numbers?

Alternatives: (a) prototype inside the trajectory repo first and port later; (b) commit on the rstsr
branch as I go (needs your explicit instruction, since the main repos prohibit autonomous commits).

➡️ Yes — implement in `rstsr-cuda` on branch `261213/gemm-compute-policy`, no commits in `rstsr` until
you instruct, trajectory keeps design + measurements. The crate is unpublished, so a branch in place is
cheaper than a throwaway copy, and the trajectory record stays the place where numbers live.

---

❓ **Q2** - **Staging inside the branch**: Do we sequence the work as four steps, each of which compiles
and passes its tests on its own, with the type-level mode machinery deleted in **step 1**?

1. vocabulary + resolution + flags + per-call entries, **and** deletion of `CudaMatMulMode` / `WithMode`
   / `matmul_with_mode_f` / the three compute-type enums — behaviour-preserving, because the built-in
   `[Effective]` reproduces today's `Default` for every output type;
2. workspace policy (resettable slots, `Auto`/`Fixed`/`None`, two-tier heuristic query,
   `cublasSetWorkspace` on the classic handle, cache key including the cap);
3. emulation capability detection, the strategy/math-mode scope, the verification tier, resolve/trace;
4. tests, docs, ADR.

The alternative is to keep the old enums as deprecated shims that convert into policies, deleting them
in step 4 — smaller diffs per step, but a dual surface for the whole change.

➡️ Yes — four steps, deletion in step 1, each step independently green. A dual surface invites the
exact silent-downgrade bugs this redesign exists to remove, and step 1 being behaviour-preserving keeps
it reviewable on its own.

---

❓ **Q3** - **Public names and module placement**: Do we keep the five policy names
`Effective` / `Performant` / `Pedantic` / `Reduced` / `Emulated`, and put the vocabulary in a new
crate-level module `rstsr_cuda::compute` (re-exported from the crate root and the prelude), so that
matmul, einsum/cuTENSOR and cuSOLVER can all consume it later?

➡️ Yes. `Performant` is not our coinage — the vendor enum has `CUBLAS_EMULATION_STRATEGY_PERFORMANT`
with the same meaning, which makes the mapping self-documenting. A crate-level `compute` module matches
the "shared definition, backend-local translation" split; nesting it under `matmul` would have to move
later.

---

❓ **Q4** - **Shape of `Reduced`**: Is `Reduced` one variant carrying a small dtype-agnostic parameter
enum — `Reduced(ReducedPrecision)` with `ReducedPrecision { TF32, FP16, BF16, Acc16F }` — rather than
four separate variants, and rather than reusing the old family enums?

➡️ Yes — one variant with a new `ReducedPrecision` payload. Reusing `ComputeType32F` would re-import the
family coupling the model just removed; four separate variants make every match arm longer and make
"reduced" unscannable in a fallback list.

---

❓ **Q5** - **How a rule names its output type, and how a user writes a broad vector**: Do we give
`ComputeRule` a crate-local runtime tag `OutputType { F32, F64, C32, C64, F16, BF16 }` (there is no
runtime dtype enum in rstsr to reuse), refuse rules that name an integer output type (integers only run
the naive kernel and take no policy), and ship two expansion helpers — `ComputeRule::for_all(policy)`
and `ComputeRule::for_types([F32, C32], policy)` — so that a user does not have to hand-write six rows
and so that the "no implicit `f32`→`c32` inheritance" rule stays intact?

➡️ Yes. The helpers are the mitigation the understanding document asked for against the mixed-storage
trap (`f16 @ f16 -> f32` reads the `f32` rules); naming an integer type should be a configuration error
rather than a silently ignored row.

---

❓ **Q6** - **What happens when a rule does not fit**: Do we advance to the next declared rule and record
the reason in the trace/resolve output, erroring only when the vector is exhausted — with **no warnings
by default** (a warning is for library surprises, while here the vector is the user's own declared
fallback order)?

Alternatives: (a) fail immediately on the first non-fitting rule, even if later entries exist;
(b) emit a process-level warning and advance (CuPy's behaviour).

➡️ Yes — advance silently, record in trace/resolve, error on exhaustion. Failing fast would make the
second entry of `[Emulated, Effective]` dead code; warn-and-advance is what we deliberately did not
adopt from PyTorch.

---

❓ **Q7** - **Verification tier and the resolve entry**: Do we add `CudaRuntimeFlags::verify_compute:
bool` (same trade as the existing `linalg_check_info`: one synchronization per call, opt-in), and a
public `DeviceCuda::resolve_matmul(...)` that resolves **without launching** and returns a
`MatMulResolution { rule index, policy, driver, workspace bytes, verdict }` — the same struct that
`trace_matmul` prints?

➡️ Yes. Without a resolve entry the fallback behaviour is only observable by launching, which makes the
"no silent downgrade" claim untestable on a machine that happens to emulate anyway; and the verification
flag is what turns "requested and accepted" into evidence.

---

❓ **Q8** - **Per-call ergonomics**: Do we keep the pending-output builder and offer **both** a
single-policy and a list form — `a.matmul_with_policy(&b, ComputePolicy::Emulated).out::<f32>()` and
`a.matmul_with_policies(&b, [Emulated, Effective]).out::<f32>()` — where the per-call list **replaces**
the device rules for that call's output type?

Alternatives: (a) single policy only (the device vector supplies the fallback); (b) drop the builder and
require an explicit output-dtype argument.

➡️ Yes — builder kept, both forms, replacement semantics. The builder is still required because
`rt::matmul` infers the output dtype from `Mul` and cases like `f16` operands into an `f32` output must
name the output type; the list form is what lets one call say "emulated if possible, otherwise
effective" without touching device flags.

---

❓ **Q9** - **Special values in v1**: Do we leave `cublasSetEmulationSpecialValuesSupport` at the vendor
default with **no public control** in v1, and instead document and calibrate what emulated arithmetic
does with NaN/Infinity?

➡️ Yes — no knob in v1. The mask is a per-handle control with a `DEFAULT = 0xFFFF` that already means
"whatever the library supports"; exposing it before we have measured NaN/Inf behaviour on any GPU would
be an untested promise. Revisit if calibration shows mishandling.

---

❓ **Q10** - **FP32 emulation in v1**: Do we defer `Emulated` for `f32` outputs (BF16x9) out of v1 —
this GPU (CC 12.0) cannot validate it (listed for CC 10.0/10.3 from CUDA 12.9), and no concrete need has
been shown — while leaving the vocabulary room for it?

➡️ Yes — defer. Shipping a policy value no machine in the matrix can exercise is a documentation
liability; `c64` emulation is a separate question and waits for the probe (round 2).

---

❓ **Q11** - **Old flags fields**: Do we remove `compute_type_32f`, `compute_type_64f`,
`compute_type_16f` and `fixedpoint_mantissa_bits` outright in step 1, with no deprecated shims, given
that the crate is unpublished?

➡️ Yes — remove outright. A shim that maps three family enums into a policy vector would have to invent
a translation for combinations that no longer make sense (for example `compute_type_16f` for an `f32`
output), and would keep the old vocabulary alive in the public API.

---

❓ **Q12** - **Definition of done for the GEMM change**: Do we require all five of these before calling
the change complete?

1. GPU-free unit tests of resolution semantics — empty vector → built-in; configured-but-none-fits →
   error naming the full triple; per-call list replaces device rules; no implicit `f32`→`c32`
   inheritance;
2. GPU tests per policy × output-type row;
3. a verification-tier test that emulated `f64` **actually engaged** on this machine (retained mantissa
   count read back, not `-1`);
4. a **two-sided** accuracy band test (native ≈1e-15, emulated ≳1e-12 on a fixed shape) so a silent
   native fallback fails instead of passing a loose tolerance;
5. a syrk regression: policies that change the arithmetic decline the `?syrk` form, as today.

➡️ Yes — all five. Items 3 and 4 are the only things that distinguish "we asked for emulation" from
"emulation ran", and item 5 protects a measured behaviour that a policy refactor could quietly undo.

---

❓ **Q13** - **Documentation**: Do we add an ADR under `rstsr/rstsr-agents/adr/` **with** its
`book/dev/adr/adr-NNNN-*.mdx` symlink in the same change (the repo requires the symlink, and CI only
rejects broken links, so a missing one silently drops the ADR from the book), plus a README in this
trajectory directory carrying the probe numbers — leaving the user-facing book page for later?

➡️ Yes. The decision that `Effective` is environment-sensitive, that emulation is a policy rather than
a vendor enum, and that workspace is part of feasibility is exactly the kind of "why" an ADR exists for;
the trajectory README keeps the measurements out of the main repo.

---

## Assumptions carried from the settled design (object if any is wrong)

- Numeric-policy fallback and route fallback stay separate chains; `matmul_drivers` remains the
  orthogonal expert route control and is unchanged.
- Built-in fallback is `[Effective]` for every supported output type; workspace default is
  `Auto { cap: 512 MiB }` with `WorkspaceOom::Fail`; automatic shrink stays opt-in.
- `Emulated` never silently degrades; exhausting the vector is an error.
- No precision knob in v1 (`Fixed(bits)` / `MaxBits(bits)` are not exposed).
- This change is GEMM-only: cuTENSOR/einsum compute descriptors, TRSM and cuSOLVER keep their current
  behaviour and are later steps.
- Every new vendor control goes through an in-crate runtime symbol probe; no new compile-time-only
  gates.

## Deliberately deferred to round 2 (fact-dependent)

- How `Performant` / `Pedantic` map onto concrete controls (emulated compute type + `PERFORMANT`
  strategy vs native compute type + strategy; whether the strategy must be pinned `EAGER` for
  `Emulated`), and whether the compute scope must hold the handle lock for the whole call.
- Whether `c64` emulation is offered in v1 (probe running).
- Whether removing `Copy` from `CudaRuntimeFlags` is acceptable (impact survey running), or whether the
  vector should be behind an `Arc` / handle to keep the flags `Copy`.
- Which policies the `?syrk` shortcut may serve, once the mapping above is fixed.

# GEMM Compute Scheme — Shared Understanding

Date: 2026-12-11 (revision 5: 2026-12-13)

Status: agent-authored discussion record, not a final ADR or implementation specification.

This document records the understanding reached before the grilling round. It concerns the
`rstsr-cuda` numeric-policy and fallback design. GEMM is the first implementation target; extension
to other backends is future work.

Revision 2 folds in a review that changed four things in the model (scope/policy split, no route
field, precision folded into the policy, an explicit "vendor may emulate" policy) and added three
areas the first revision missed (workspace feasibility, runtime capability detection, a two-tier
enforcement contract). It also records what CuPy and PyTorch actually do, as reference rather than
as best practice.

Revision 3 settles the workspace design in §8: policy shape, the 512 MiB default cap, the two-tier
heuristic query, two floors, the OOM/shrink ladder with its one retryable failure class, the
user-facing utilities, and the complex-emulation correction.

Revision 4 folds in the measurement that §8.8 asked for (`probe/RESULTS.md`, RTX 5070 Laptop, CC 12.0,
CUDA 13.4, cuBLASLt 13.8). It corrects three claims: the 512 MiB cap does **not** reach 4096^3 (that
needs about 1 GiB), there is **no constant workspace floor** for emulation (availability is
budget-driven, and below the requirement cuBLAS silently returns native algorithms), and the
mantissa readback does **not** write `-1` when emulation did not run — it leaves the pointer
untouched. It also settles that complex FP64 emulation is reachable on both routes.

Revision 5 records that the grilling rounds are closed and that [`DECISIONS.md`](DECISIONS.md) is now
the authoritative decision list. Four statements in this document are superseded by it: §4 (precision
is exposed in v1 after all, as an optional fixed-control field), §8.4 (the sample-estimate sizing path
is deleted), §5's neighbour in §18 (no warnings anywhere; exhaustion of a declared vector is an
explicit failure), and the naming in §1/§13 (the value a rule carries is a `ComputeMode` in
`rstsr_cuda::compute_mode`, not a bare policy).

## 1. Shared model

Three types, not one:

```text
ComputePolicy            // dtype-agnostic request: what arithmetic is permitted
ComputeMode              // what a rule and a per-call entry carry: policy + optional precision
ComputeRule              // where it applies: (output storage type, mode)

CudaFallbackPolicy = Vec<ComputeRule>
```

The split matters for a concrete reason: **a per-call entry takes a mode, not a rule**, because
the call already fixes the output type. With storage type inside the mode, every per-call entry
would have to restate the output type the call already determines.

- **Output storage type** (`ComputeRule` scope): `f32`, `f64`, `c32`, `c64`, halves. It selects
  which rules apply; it is a filter, not part of the numeric request.
- **Numeric policy** (`ComputePolicy`): effective, performant, pedantic, reduced-precision, or
  emulated arithmetic.
- **Precision**: a sibling field of the mode, not of the policy (see §4, and `DECISIONS.md` D5).
- **Route**: not part of the mode in v1 (see §6).

Resolution happens at launch; the selected route is known only afterwards and must be recorded
separately from the requested policy.

## 2. Fallback vector and resolution

One device-level vector:

```rust
pub struct CudaRuntimeFlags {
    pub compute_fallback: Vec<ComputeRule>,
    // ...
}
```

`CudaRuntimeFlags` becomes `Clone` rather than `Copy`. This is acceptable: `flags()` is called in
matmul dispatch, einsum, the cuTENSOR workspace slot, linalg `info`, and one linalg reference impl
— never on the elementwise path — so no `Arc` indirection is needed.

The vector keeps ordinary vector ergonomics: `push`, `insert`, `append`, `extend`, `retain`,
`clear`, indexing, assignment.

Resolution for output type `T`:

```text
entries(T) = rules whose output storage type exactly matches T

if entries(T) is empty:
    use the built-in fallback for T
else:
    try entries(T) in order
    select the first rule an enabled implementation can honor
    if none fits:
        return an error
```

Consequences:

- Empty vector: built-in behavior for every supported output type.
- A nonempty vector may leave some output types unconfigured; those use built-in behavior.
- Entries exist for `T` but none fits: error. `Effective` is not implicitly appended.
- No implicit inheritance from `f32` to `c32`, or from `f64` to `c64`. If inheritance is wanted
  later, it must be explicit.

Two traps that follow from these rules, both to be documented rather than designed away:

- **Output-type keying governs mixed-storage triples.** `f16 @ f16 -> f32` reads the `f32` rules.
  This is the intended behavior, but a user who writes only `f32: Reduced(TF32)` gets an error on
  half-input products, because TF32 cannot apply to half inputs. Mitigation: expansion helpers
  (`ComputeRule::for_all(policy)` or similar) and an idiom of ending each list with an acceptable
  fallback. The error must name the full triple.
- **Broad hand-written policies are error-prone** for the same reason. Helpers, not inheritance,
  are the answer.

## 3. Numeric policies

```text
Effective    // library default, including whatever the vendor environment says; the built-in
Performant   // vendor may use accuracy-preserving emulation when it estimates a win
Pedantic     // stricter arithmetic semantics, reduced algorithmic freedom; no IEEE promise
Reduced(..)  // TF32 / FP16 / BF16 / FP16-accumulate
Emulated     // eager emulation, or error
```

- **Effective** is the common choice for CUDA users. It is *environment-sensitive*: NVIDIA reads
  `CUBLAS_EMULATION_STRATEGY`, `CUBLAS_EMULATE_SINGLE_PRECISION`, `CUBLAS_EMULATE_DOUBLE_PRECISION`,
  `CUBLAS_EMULATION_SPECIAL_VALUES_SUPPORT_MASK` and
  `CUBLAS_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT` at runtime, and cuBLAS environment variables do
  not reach cuSOLVER's internal cuBLAS handles. So `Effective` is not reproducible across
  environments, and documentation must say so.
- **Performant** exists precisely because of that: it makes "vendor may emulate when it estimates a
  win" an explicit per-device policy instead of a process-global environment variable. This is the
  policy most users on consumer GPUs actually want, and today the only way to express it is an
  environment variable.
- **Pedantic** is not a promise of bitwise IEEE equivalence across devices and libraries.
- **Reduced** covers the existing TF32 / FP16 / BF16 / FP16-accumulation choices, which remain useful
  presets.
- **Emulated** means eager emulation, and never silently degrades (see §5).

## 4. Emulation precision

**Superseded by `DECISIONS.md` D5.** Precision *is* exposed in v1, as an optional field of the mode a
rule carries: `precision: Option<FixedMantissaBits>`, valid only together with `Emulated`.

- `None` leaves the vendor's **dynamic** control in charge (measured 61 retained bits for real `f64`,
  62 for complex).
- `Some(n)` switches to **fixed** control with `n` retained bits, because the dynamic control silently
  ignores a cap; under `verify_compute` the readback is asserted to equal `n`.
- A rule carrying precision on an `f32` output does not fit (BF16x9 has no mantissa control), and
  precision combined with any policy other than `Emulated` is a configuration error at resolution.
- The mantissa bit offset is not exposed.

NVIDIA's fixed-point controls concern *retained mantissa bits* and quantization, not "N significant
bits", and the retained count may be rounded upward. IEEE binary64 has 52 stored mantissa bits, or
53 bits of significand precision including the implicit leading bit; documentation must not equate
the two. Without `verify_compute` the count remains a request rather than a guarantee, and a low
fixed count is not a speed knob (8 bits measured at 97.6 ms and 1.4e-2 relative error, against 3.4 ms
and 1.5e-15 at 55 bits).

The old `fixedpoint_mantissa_bits` flag field is still removed: it was a device-wide side field that
the vendor bindings could not honour, and the new field replaces it with a per-rule, verifiable one.

## 5. Explicit emulation and fallback

An explicit emulated request does not implicitly fall back to native/effective arithmetic.

```text
[Emulated]             -> emulation or error
[Emulated, Effective]  -> emulation or effective arithmetic
[]                     -> built-in effective behavior
```

There is no separate `allow_native_fallback` boolean: later entries *are* the fallback.

## 6. Numeric fallback versus route fallback

Two chains stay separate:

1. **Numeric-policy fallback** — the user-visible ordered vector.
2. **Execution-route fallback** — the internal ordered set of eligible drivers/backends.

A driver chain implements one policy and must not silently change it. Moving between two
emulation-capable drivers is internal; moving from emulated to native arithmetic is numeric fallback
and needs another entry.

**Route requirement is not part of the v1 policy.** `matmul_drivers` already expresses route
permission as an orthogonal expert control, and the honest fix for "this route accepts the compute
type but may not emulate" is capability detection inside the adapter (§9), not a user-facing route
filter. Apply the deletion test: removing the field moves the complexity into the adapters, which is
where it belongs. Add it later only for a demonstrated need.

## 7. What "fits" means

A rule fits only when an implementation can honor it for the current:

- dtype triple (the whole triple, not just the output type);
- layout and batching;
- **loaded** library version and exported symbols (not the build's cfg — see §9);
- GPU compute capability;
- **workspace** that can be provided (see §8);
- enabled execution routes.

For `Emulated`, acceptance by a vendor API is not sufficient; see §10.

Reference kernels (tiled, naive) serve policies whose accuracy they meet or exceed — `Effective`,
`Performant`, `Pedantic`, `Reduced` — and decline `Emulated`, because they cannot emulate.

## 8. Workspace policy

Workspace is part of feasibility, and emulation needs far more than the crate provides today.

NVIDIA's own sizing helper (Apache-2.0 CUDA sample, `cuBLAS/utils/cublas_utils.h`) gives, for
fixed-point emulation:

```text
int8 * (padded_m*padded_k + padded_n*padded_k) * numSlices   // numSlices = ceil((bits+1)/8)
  + 128 MiB constant,  x batchCount x 1.25
```

Evaluated with that helper (batch 1):

| shape | real, 55 bits | real, 79 bits | complex, 55 bits |
|---|---|---|---|
| 512^3 | 137 MiB | 141 MiB | 156 MiB |
| 1024^3 | 146 MiB | 153 MiB | 203 MiB |
| 2048^3 | 198 MiB | 228 MiB | 428 MiB |
| 4096^3 | 408 MiB | 528 MiB | 1328 MiB |
| 8192^3 | 1248 MiB | 1728 MiB | 4928 MiB |
| 16384^3 | 4608 MiB | 6528 MiB | 19328 MiB |

Batched 2048^3 real at 55 bits: 198 / 408 / 688 / 1248 MiB at batch 1 / 4 / 8 / 16. The shape is a
floor of about 128 MiB (the helper's constant, dominant below ~1024^3), then growth roughly linear in
`k * (m + n)`, in batch, and in mantissa slices (7 at 55 bits, 10 at 79); complex costs 2-3x at large
sizes.

Three caveats: this is a *sample heuristic*, not documented library behavior; it assumes a mantissa
count we do not choose, so sizing should assume the upper end; and for cuBLASLt the authoritative
number is the chosen algorithm's reported `workspaceSize`, which the crate already reads. The table
below is therefore the classic-route estimate only; §8.8 gives the measured cuBLASLt requirements,
which differ substantially at both ends of the shape range.

Against that, the crate today:

- caps the cuBLASLt workspace at a constant 32 MiB per stream and declines when the chosen algorithm
  needs more;
- never calls `cublasSetWorkspace` on the classic/`GemmEx` handle, so cuBLAS falls back to
  `cudaMallocAsync`, which NVIDIA's sample warns has a significant performance overhead;
- caches a failed workspace allocation as a permanent `None` for the stream (`OnceLock`), so no retry
  or resize path exists even in principle.

So the record's enforcement promise is achievable, but its performance premise is not yet supported.
Earlier emulation timings measured on this machine ran on the `cudaMallocAsync` path and should be
treated as optimistic.

### 8.1 Policy shape

```rust
pub enum WorkspacePolicy {
    /// Grow to what the resolved policy needs, never above `cap`;
    /// a requirement above the cap means the rule does not fit.
    Auto { cap: usize },          // default: 512 MiB
    /// Never more than `bytes`; a policy needing more does not fit.
    Fixed(usize),
    /// Provide nothing; cuBLAS allocates internally (slower, OOM risk inside the library).
    None,
}

pub enum WorkspaceOom {
    /// Fail with a `MemoryError` naming the required bytes and the knob.
    Fail,                          // default
    /// Halve down to `floor`, at most `steps` times, then fail.
    Shrink { floor: usize, steps: u32 },
}
```

The cap is a **ceiling, not an allocation**: the per-stream buffer grows only to what the resolved
policy actually needs. The default cap is **512 MiB**, overridable by advanced users. As measured in
§8.8, that covers real FP64 emulation up to 2048^3 (308 MiB), the rectangular 4096x2048x1024 case
(376 MiB), batch 4 at 2048^3 (481 MiB) and complex 2048^3 (504 MiB). **4096^3 does not fit**: it needs
about 1 GiB. Beyond the cap the emulated rule does not fit and the fallback vector advances or
errors. The footprint is **per stream**, so `streams x cap` is the real ceiling. A generous cap is
cheap in memory but can inflate heuristic choices, which the two-tier query below contains.

### 8.2 Two-tier heuristic query

cuBLASLt optimizes for speed *given the budget*, so one large budget would change algorithm choice
for every product. Instead:

1. query with the current modest maximum (32 MiB), which keeps every non-emulated product exactly
   where it is today;
2. only when no algorithm fits, or the chosen one does not advertise
   `CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT`, re-query with the cap.

This is the concrete form of "increase the required workspace if emulation": emulation pays for its
workspace only when it is actually requested. Measurement confirms that tier 1 never yields an
emulation-capable algorithm (nothing at 32 MiB or 128 MiB, §8.8), so an emulated rule always takes the
second query — which is the intended behaviour, not a fallback.

### 8.3 Floors

- **No constant policy floor for emulation.** Revision 3 assumed a ~128 MiB floor taken from the
  sample helper's constant term. Measurement (§8.8) shows the requirement is budget-driven with no
  floor: 74.76 MiB at 512^3, and 244 MiB at 2048^3 when the budget is only 256 MiB, while 32 MiB and
  128 MiB return no emulation-capable algorithm for any probed shape. "Below the requirement" is
  therefore not "emulation degrades" but **"the rule does not fit"**: cuBLAS returns native algorithms
  and reports success (§8.8, finding 2), which the adapter must catch through the capability bit.
- **Growth floor to avoid thrash**: the buffer is grow-only and allocations round up (1.5-2x growth
  factor or power-of-two rounding), so a slightly larger problem does not reallocate on every call.

The growth floor does not apply to the non-emulated path, which keeps its small default.

### 8.4 Sizing per route, and ordering

- cuBLASLt reports its requirement exactly (`workspaceSize` of the chosen algorithm), so no estimate
  is needed; an algorithm needing more than the cap is a genuine "does not fit", visible in the trace.
- The classic/`GemmEx` handle gets the same buffer through `cublasSetWorkspace`. **Superseded by
  `DECISIONS.md` D7: the sample-estimate sizing path is deleted** — it overestimates at 512^3,
  underestimates at 4096^3 by about 3x (§8.8, finding 6), needs a provenance note, and fails
  invisibly by pushing the call onto `cudaMallocAsync`. An emulated policy gives the handle the whole
  cap; non-emulated policies get the same modest 32 MiB buffer the cuBLASLt route uses, instead of
  today's nothing. The trace records which sizing was used.
- Growing the buffer must be ordered against in-flight work using the crate's existing ordering
  helpers: the old buffer is freed while earlier launches may still read it.
- The cuBLASLt heuristic cache key must include the workspace cap in force, or an entry planned under
  a larger cap can be replayed against a smaller buffer.
- cuBLASLt becomes the preferred emulation route for a second reason: it is the only route that
  *reports* what it needs.
- Workspace slots must become resettable (today they are `OnceLock<Option<Arc<...>>>`) for resize,
  retry and release.

### 8.5 Shrinking and OOM

Shrinking never changes correctness; it can change **performance and which rule fits**. With a
smaller maximum, cuBLASLt re-runs its heuristic and may choose a slower algorithm or none at all, in
which case the emulated rule no longer fits and the fallback vector advances (or errors, if it was
`[Emulated]` alone). With a smaller `cublasSetWorkspace`, the classic route may move onto the
internal `cudaMallocAsync` path, which moves OOM risk inside the library where it is invisible. A
shrink must therefore be reported, and the trace must say when a rule stopped fitting because of the
cap.

Retry on allocation failure is possible for exactly one of three failure classes:

| failure | retryable by shrinking? |
|---|---|
| our own workspace allocation fails (`cudaMalloc` -> `cudaErrorMemoryAllocation` -> `MemoryError`, host-visible, context still usable) | **yes** |
| cuBLAS's internal `cudaMallocAsync` workspace fails | **no** — can surface asynchronously after other work is enqueued, so a retry is not a clean operation |
| OOM from operands/temporaries, or a device-side failure | **no** — nothing to shrink; device-side failures can poison the context |

Providing our own workspace is precisely what avoids the uncontrolled second class. The automatic
ladder stays **explicit rather than default**: benchmark numbers would otherwise change silently,
shrinking can silently move a policy off the emulated rule or onto the async allocator, and repeated
retries thrash. A bounded ladder with a floor keeps it predictable.

### 8.6 User-facing utilities

- a **requirement query** — "this shape under this policy needs about N bytes" — more useful than a
  blind shrink knob, because a memory-tight caller can decide before running;
- a **policy setter** (`Auto` / `Fixed` / `None`);
- a **release** utility that drops cached workspaces, for callers who want memory back between phases.

### 8.7 Complex emulation

Complex FP64 emulation is reachable on **both** routes, now measured (§8.8, finding 5):
`cublasGemmEx` with `CUDA_C_64F` storage and compute type 79 succeeds and engages (62 retained
mantissa bits, relative difference 4.3e-16 against native `cublasZgemm`), and cuBLASLt returns an
emulation-capable algorithm for `CUDA_C_64F` (504 MiB at 2048^3, 15.5 ms against 161.4 ms native
complex). There is no complex-specific emulated compute type: complex reuses compute type 79 with a
`CUDA_C_64F` scale type. The local samples (`zgemm_fixed`, `zgemm_dynamic`) and the DGEMM sample's
"double precision **and double complex** precision routines" are consistent with this. The current
crate silently downgrades `c64 + EmulatedFixedPoint` to native, which leaves a measured 10x
capability unused at a roughly 1.6x larger workspace bill.

### 8.8 Measured cuBLASLt requirements (2026-12-13)

Done; raw output and the full report are in `probe/RESULTS.md` and `probe/results.txt`. Environment:
RTX 5070 Laptop (CC 12.0, 36 SMs, 7683 MiB), driver 595.112.07, CUDA runtime 13.4, cuBLAS and
cuBLASLt 13.8, no emulation-related environment variable set. Eager emulation descriptor,
`requestedAlgoCount = 16`, every call `CUBLAS_STATUS_SUCCESS`.

| shape (m x n x k, batch) | 32 MiB budget | 512 MiB budget |
|---|---|---|
| 512^3, b1 | 4 algos, 0 emu-capable, ws 0 | 1 algo, emu-capable, 74.76 MiB |
| 1024^3, b1 | 4, 0, 0 | 1, emu-capable, 91.01 MiB |
| 2048^3, b1 | 4, 0, 0 | 1, emu-capable, 308.01 MiB |
| 4096^3, b1 | 4, 0, 0 | 4, **0 emu-capable**, 0 |
| 4096 x 2048 x 1024, b1 | 4, 0, 0 | 1, emu-capable, 376.01 MiB |
| 2048^3, b4 | 3, 0, 0 | 1, emu-capable, 481.06 MiB |
| 2048^3 complex (`CUDA_C_64F`) | not probed | 1, emu-capable, 504.01 MiB |

Budget sweep: 2048^3 needs 244.01 MiB under a 256 MiB budget and 308.01 MiB under 512 MiB or more;
4096^3 needs 976.02 MiB under 1 GiB and 1232.02 MiB under 2 GiB or more. **No emulation-capable
algorithm is returned at 32 MiB or 128 MiB for any probed shape.**

Findings:

1. **Availability is budget-driven, and so is the requirement.** A tighter budget yields a
   smaller-workspace algorithm rather than a refusal, so "the requirement" is a function of the cap,
   not a constant per shape.
2. **Silent native fallback.** With the emulated compute type and an insufficient budget the
   heuristic returns native algorithms with the emulation capability bit clear, `cublasLtMatmul`
   returns success, and the result is bit-identical to native FP64 at native speed (50.8 ms against
   52.9 ms native at 2048^3). Nothing errors. This is the concrete hazard §10 exists for, and the
   capability bit on the selected algorithm is the only production-side signal.
3. **Descriptor semantics.** The emulated compute type alone already offers an emulation-capable
   algorithm ranked first (5 algos, 1 emu-capable); an **eager** descriptor narrows the list to
   emulation algorithms only (1 algo). A **plain** compute type with an emulation descriptor is
   rejected by the heuristic with `CUBLAS_STATUS_INVALID_VALUE`.
4. **Readback semantics.** `CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER` takes an
   8-byte **device** pointer; the handle setter `cublasSetFixedPointEmulationMantissaBitCountPointer`
   works too. Values observed when emulation ran are positive counts (61 and 62 under dynamic
   control; 55, 40, 8 and 31 under fixed control or an offset). The documented `-1` was **never**
   produced: when no emulation algorithm runs the pointer is left **untouched**, so a caller must
   pre-initialize a sentinel and treat "unchanged" as "emulation did not run". Under **dynamic**
   control a max-bit cap is silently ignored (8 and 20 bits still wrote 61 and ran at native speed).
5. **Complex FP64 emulation engages on both routes** (see §8.7).
6. **The sample sizing helper is unreliable at large shapes.** It overestimates at 512^3 (137 MiB
   against 74.76 MiB measured) and underestimates at 4096^3 (408 MiB against 976-1232 MiB).
7. **FP32 emulation is not exercisable here.** `CUDA_C_32F` with
   `CUBLAS_COMPUTE_32F_EMULATED_16BFX9` returns three algorithms, none emulation-capable, while
   `cublasGemmEx` accepts compute type 78 without error — acceptance is not engagement.

Not measured: other architectures, other routines (GEMV/SYRK/TRSM/HERK), `cublasGemmBatchedEx`,
cuSOLVER, CUDA 12 headers, execution of the 4096^3 and batched emulated algorithms, and any accuracy
figure against an independent CPU reference (differences are against native cuBLAS). Timings are
single-shot and indicative, not benchmarks.

## 9. Runtime capability detection, not compile-time cfg

The emulation gate is currently compile-time (`cfg(cublas_fixedpoint_math)`), while cudarc's dynamic
loader **panics on a missing symbol**. A binary built against CUDA 13.4 bindings running on an older
runtime is therefore unsafe for any newly called control: for example
`cublasSetEmulationStrategy` exists from 12.9, so a 12.6 runtime would panic at first call.

The crate already has the right pattern twice:

- `cusolver_wrap/route.rs` + `x_symbol.rs` decide by the **loaded** library, with an `RSTSR_CUDA_GATE`
  override for tests and conservative callers;
- `cutensor_wrap/compute_desc.rs` probes symbols and returns `UnImplemented` instead of panicking.

The capability matrix should therefore be built on loaded-library version + symbol probe + compute
capability, and every new emulation control must go through an in-crate symbol probe. cuBLAS carries
its own version line (13.8 for toolkit 13.4 here), so it must be queried, not inferred.

Documented hardware/toolkit support, to be re-verified per toolkit rather than hard-coded from
memory: fixed-point FP64 emulation is listed for CC 8.x / 9.0 / 10.0 / 11.0 / 12.x from CUDA 13.0
update 2; BF16x9 FP32 emulation for CC 10.0 / 10.3 from CUDA 12.9. The current GPU (CC 12.0)
therefore cannot validate FP32 emulation at all.

## 10. Two-tier enforcement contract

"Must actually engage emulation" cannot be guaranteed for free. Two tiers:

- **Production (cheap, every call):** capability checks — cuBLASLt's
  `CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT` on the selected algorithm, symbol presence,
  loaded version, compute capability, and an explicitly set eager strategy. Measurement makes this
  tier non-negotiable rather than defensive: an emulated compute type with an insufficient workspace
  returns success with native arithmetic and no other signal (§8.8, finding 2).
- **Verification (opt-in, one synchronization per call):** read back the retained mantissa count
  through `cublasSetFixedPointEmulationMantissaBitCountPointer` or the cuBLASLt emulation
  descriptor's mantissa-count pointer (an 8-byte device pointer). NVIDIA documents `-1` for
  "emulation not used", but measurement never produced it: when no emulation algorithm runs the
  pointer is left **untouched** (§8.8, finding 4). The caller must therefore pre-initialize a
  sentinel and treat "unchanged" as "emulation did not run"; a positive count is the evidence.

The crate already accepts exactly this trade for `linalg_check_info`, so a `verify_compute` flag is
consistent rather than novel. In addition, a resolve/trace entry that reports the selected policy,
route and verdict **without launching** makes the fallback behavior inspectable and testable.

Documentation must then state plainly: without verification, "requested and accepted" is not proof
that emulation ran.

## 11. Shared definition across future backends

cuBLAS, cuBLASLt, cuTENSOR, cuSOLVER and other eligible backends consume the same public
`ComputePolicy`. Each translates it into private native types (`CublasCompute`, `CublasLtCompute`,
`CutensorCompute`, `CusolverCompute`); vendor types must not leak into the public vector.

A shared definition does not imply universal support: `Pedantic` may have no faithful cuTENSOR or
cuSOLVER equivalent, TF32 may be unavailable for a cuSOLVER routine, and emulated FP64 support can
vary by routine. Unsupported translations must be reported as unsupported so the vector can advance,
never silently replaced by a merely similar-looking strict mode.

The capability matrix is operation-specific:

```text
(operation, policy, backend, loaded library version, GPU) -> supported / unsupported
```

## 12. Backend-local configuration

Sharing the policy does not mean sharing handle state: cuBLAS/cuBLASLt use their own descriptors and
handle controls, cuTENSOR uses compute descriptors, cuSOLVER has independent math-mode and emulation
controls. Each adapter applies the resolved policy to its own state, saving and restoring around the
call — the existing `with_math_mode` scope generalizes to a full compute scope (math mode, strategy,
and any later controls), including restore on error.

For cuSOLVER, the same policy must surround **both** the workspace query and the execution, because
workspace size can depend on math mode and emulation strategy.

Automatic route selection means "among backends eligible for this operation", never "try every NVIDIA
library".

## 13. API surface consequences

The type-level mode machinery exists only to pair a mode enum with an output type at compile time.
A runtime policy list makes that a runtime check, so it can be deleted rather than migrated:

- the `CudaMatMulMode` trait and its `Mode` associated type;
- the `WithMode` type parameter and the `TC: CudaMatMulMode<Mode = M>` bound;
- the unsafe mode re-typing in `plan()`;
- the `CudaMatMulMode` bounds that leak into linalg entries (`pinv`, `matrix_power`,
  `ref_impl_blas`);
- the free function `matmul_with_mode_f`, whose only in-crate caller is `pinv` — that call site
  should use `rt::matmul` and let device resolution apply.

What stays:

- **per-call override entries.** `matmul_from_mode` / `matmul_with_output_mode` /
  `matmul_with_mode(...).out::<TC>()` answer "this call uses this policy, whatever the device says".
  The capability is still needed; only the argument type changes from a family enum to a runtime
  policy or policy list. Under the new model these entries become more useful, because a caller can
  require emulation for one product without touching device flags.
- **the fresh-output-with-explicit-dtype shape**, because `rt::matmul` infers the output dtype from
  `Mul` and cases like `f16` operands into an `f32` output must name the output type.

Per-call semantics: a per-call policy list **replaces** the device rules for that output type.
Prepending can be offered as a helper, but replacement is the predictable default.

## 14. cudarc and FFI policy

The design is not constrained to cudarc's safe wrappers, and the current GEMM implementation already
uses raw `sys` entries where necessary.

Use safe wrappers when they express the required behavior; bypass them when they hide descriptors,
algorithm selection, workspace control, or handle policy. But note the distinction that matters:
some controls are missing from cudarc's generated bindings entirely, and cudarc's loader panics on a
missing symbol. So local FFI for missing controls must follow the crate's own probe pattern (§9), not
cudarc's `sys` functions.

## 15. Implementation scope

1. Define the shared policy/rule vocabulary, resolution, and fallback semantics.
2. Implement GEMM thoroughly: policy resolution, vendor-selected emulation precision, eager
   emulation enforcement, runtime capability checks, dynamic workspace, cache keys, tracing,
   verification flag, and tests.
3. Extend the same vocabulary to cuTENSOR contractions.
4. Extend to TRSM and other BLAS routines where the vendor honors the policy.
5. Extend to cuSOLVER, including policy-scoped workspace queries.

Unsupported backend/policy combinations fail visibly or advance along the explicit vector. Silent
downgrading is not the default.

## 16. Reference behavior: CuPy and PyTorch

Reference only, not best practice. Neither has a fallback list, so there is no precedent to copy and
no counter-evidence either.

**CuPy** (`cupy/_core/_routines_linalg.pyx`): a process-global table of one compute type per dtype
slot (`set_compute_type(dtype, compute_type)` / `get_compute_type(dtype)`), lazily initialized and
seeded once from `CUPY_TF32`. Impossible combinations raise (`ValueError` for a non-default compute
type on integer dtypes); hardware-unsupported ones warn and store the default (BF16/TF32 below CC
8.0). No emulation, no per-call override, and no cuBLAS handle workspace.

**PyTorch**: process-global, per-op-family flags — `allow_tf32`, `fp32_precision`
(`none`/`ieee`/`tf32`/`bf16`/`bfx9`), `allow_fp16_reduced_precision_reduction`,
`allow_bf16_reduced_precision_reduction`. No FP64 emulation at all. `bfx9` maps to
`CUBLAS_COMPUTE_32F_EMULATED_16BFX9` **per call** (`CUDABlas.cpp`, `CublasLtUtils.h`), is rejected
for non-CUDA backends and for builds older than CUDA 12.9, and downstream paths that cannot honor it
(Triton, FlexAttention, FlexGEMM) **warn and fall back to IEEE**, with tests asserting that
fallback. Workspace: a per-(handle, stream) cached buffer sized by `CUBLAS_WORKSPACE_CONFIG`
(`:SIZE_KiB:COUNT`), default 32 MiB on CC 9/10/11/12 and about 8 MiB otherwise; cuBLASLt gets its own
`CUBLASLT_WORKSPACE_SIZE` (default 1 MiB) passed explicitly per call; caching and a unified
Lt/handle workspace are optional.

What we adopt:

- output/dtype-keyed policy storage (CuPy's per-dtype slots);
- one precision vocabulary in which emulation is just another value (PyTorch's `fp32_precision`
  including `bfx9`), supporting our "policy, not vendor enum" choice;
- per-call compute type rather than handle math mode where the API allows it (PyTorch);
- explicit errors for impossible configurations (CuPy);
- the workspace *mechanism*: per-stream cached buffer, explicit cuBLASLt workspace per call,
  configurable cap (PyTorch).

What we deliberately do not adopt:

- **warn-and-downgrade** as the primary behavior. PyTorch warns because a single global flag leaves
  it no alternative; an ordered list *is* the user's declared fallback, so exhaustion should error.
  Warnings and traces remain for observability.
- **PyTorch's workspace sizes**, which are far below what fixed-point emulation needs, and its
  fixed sizing, which cannot express a requirement that scales with `m`, `n`, `k`, batch and
  mantissa bits.
- **input-dtype keying.** PyTorch keys FP32 precision on the inputs being FP32; this design keys on
  the output storage type, matching cuBLAS's own compute-type and scale-type model and the existing
  rstsr code. The consequence for mixed-storage triples is recorded in §2.

## 17. Current-code findings motivating the redesign

Discussion context, not immutable conclusions:

- precision is detached from the mode through a device-wide side field;
- some inapplicable modes are silently downgraded in the GEMM plan;
- cuTENSOR can silently retry with a strict descriptor;
- the classic and `cublasGemmEx` paths do not enforce an emulation strategy, so an emulation mode
  being served does not prove emulation ran;
- the permanent cuBLASLt emulation exclusion rests on one earlier measurement and should become
  capability detection, also because cuBLASLt is the only route that reports its workspace need;
- the cuBLASLt workspace is a 32 MiB constant and the classic handle sets none;
- the emulation gate is compile-time while the loader panics on missing symbols;
- cuSOLVER and TRSM do not consume a shared numeric policy;
- binding support differs across cuBLAS, cuBLASLt, cuTENSOR and cuSOLVER.

## 18. Open questions — closed

The grilling rounds (three rounds, 2026-12-13) closed every question below; `DECISIONS.md` is the
authoritative record. Where each one landed:

| question | settled as |
|---|---|
| public names | `Effective` / `Performant` / `Pedantic` / `Reduced(Reduction)` / `Emulated`, in `rstsr_cuda::compute_mode` (D2) |
| shape of `Reduced` | one variant with an `#[non_exhaustive]` payload and documented applicability (D2) |
| hardware-inapplicable policy | advance silently; no warnings anywhere; exhausting a declared vector is an explicit failure (D3, D9) |
| verification flag and resolve entry | `verify_compute` plus `resolve_matmul` returning a `MatMulResolution` (D8) |
| special-value support | no public control in v1 (D5 neighbours; documented and calibrated instead) |
| emulated FP32 mapping | BF16x9 row shipped, production-checked only, no verification tier (D6) |
| per-call ergonomics | single mode and mode list, both completed by `out::<TC>()` (D11) |
| pending-output builder | kept (D11) |
| `c64` emulation | offered; measured reachable on both routes (D6) |
| precision | **reversed**: exposed in v1 as `Option<FixedMantissaBits>`, fixed control only, valid only with `Emulated` (D5) |

Pinned: the built-in fallback is `[Effective]` for every supported output type. It is the one default
that keeps the crate from silently emulating on an unknown GPU. The workspace default is
`Auto { cap: 512 MiB }` with `WorkspaceOom::Fail`.

## 19. Calibration and documentation requirements

- a capability and performance matrix across representative GPU architectures, not only the current
  RTX 5070 Laptop (CC 12.0), and across toolkits;
- checks that distinguish actual emulation from a silent native fallback, using the verification tier;
- numerical calibration for cancellation, dynamic range, overflow/underflow, NaN/Infinity, and
  complex arithmetic where applicable;
- documentation explaining effective versus performant versus pedantic versus emulated arithmetic
  without claiming IEEE equivalence, and stating that `Effective` is environment-sensitive;
- examples of ordered fallback lists, and of the distinction between an unconfigured output type and
  a configured type whose rules all fail;
- a probe/capability API (for example `DeviceCuda::compute_capabilities()`) reporting, per output
  type and policy: supported, route, workspace need, and — under verification — evidence of
  emulation. This turns calibration from a documentation exercise into something callable on a GPU
  we have never seen.

Environment caveats for calibration on this machine: `libcutensor` is not installed, and CC 12.0
cannot validate BF16x9 FP32 emulation.

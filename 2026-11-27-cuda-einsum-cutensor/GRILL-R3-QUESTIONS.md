# Round 3 questions — cuTENSOR-backed `einsum` / `tensordot` on `DeviceCuda` (re-grill on top of `cutensor_wrap`)

## Status of round 2

Round 2 was never answered (`GRILL-R2-ANSWERS.md` is empty) and is **superseded** by this round:
Q1 / Q7 (reading the matmul flags), Q3 / Q13 (the conjugate entries) and the `_with_mode` part of
Q12 / Q13 are withdrawn; Q2, Q4-Q6, Q8-Q11 are restated below against the wrapper that now exists.
Round 1's answers stand where this round does not revisit them (layout policy, cuTENSOR first with
no new kernel, tensordot secondary, the module under `rstsr-cuda/src/einsum`, `opt-einsum-path`,
delivery without a PR).

## Owner's position (2026-11-29, on screen)

- Drop `with_conj` and every conjugate-shaped entry: conjugation is `cutensor_wrap`'s business
  (internal, advanced usage); einsum is the **common usage**.
- The cuTENSOR flags live in `CudaRuntimeFlags`, standalone from the matmul flags.
- Re-grill given the last `cutensor_wrap` edits.

## What changed since round 2 (facts, agent-authored)

**The wrapper landed** on `261021/cuda` (`618fd38`..`6b1b37e`; decisions D1-D26 in
`../2026-11-28-cuda-cutensor-wrap/DECISIONS.md`). What the einsum engine inherits from it:

- One-shots `cutensor_wrap::{contract, contract_trinary, reduce, permute, elementwise_binary,
  elementwise_trinary}` — operands by value as `IxD` views, `c: Option<_>` with `None` = **C is D**
  at any `beta`, scalars by value (`T::Scalar`), `compute` as the raw descriptor,
  `workspace: Option<&CutensorWorkspace>` with `None` = the stream's slot — plus the object layer
  (`TensorDescriptor`, `OperationDescriptor`, `PlanPreference`, `Plan`) with execute-time
  re-validation.
- Pre-FFI refusals the engine gets for free: negative strides, zero extents, stride-0 **outputs**,
  duplicate labels in one operand (a diagonal must be an explicit view), one extent per label
  across operands, every output label in an input, `numModes <= 64`. Stride-0 **inputs** pass
  through (correct from cuTENSOR 2.6.0; `NOT_SUPPORTED` -> `UnImplemented` -> `is_decline` on
  2.4.1 and older).
- `contract<TA, TB, TD>` is generic over three storage types (the library's own table; the
  same-type path is the served one).
- Every wrap entry returns `Result` and has no `_f` twin (D18). The einsum / tensordot **entries**
  follow the crate convention instead (`einsum` / `einsum_f`).
- The wrap keeps **no plan cache** (D4: "a keyed cache belongs to the einsum executor") and **no
  compute enum** (D14: "deferred to the einsum utility") — they are Q5 and Q2 here.
  `CudaRuntimeFlags::cutensor_workspace_bytes` (128 MiB default, `0` = none) already exists.
- `Plan` holds a raw `cutensorPlan_t`, so it is `!Send + !Sync` today (a wrap-review choice "left
  as built"); the wrap's concurrent test runs four threads through one handle with the
  **one-shot**, never one shared plan.
- Compute descriptors are nine accessors
  `compute_desc::{desc_32f, desc_tf32, desc_3xtf32, desc_16f, desc_16bf, desc_9x16bf, desc_4x16f,
  desc_64f, desc_8xint8}() -> Result<cutensorComputeDescriptor_t>`; a missing symbol on an old
  library is `UnImplemented`, never a panic (`9X16BF` needs 2.2+, `8XINT8` 2.4+, `4X16F` 2.5+).

**opt-einsum-path 0.2.0** (tblis's dependency; facts from its source):

- `parser::parse_einsum_input(subscripts, shapes)` is public: whitespace stripped, `...` expanded
  to generated labels (the implicit output puts the broadcast dims first), implicit output = the
  labels occurring exactly once, sorted; output labels must be unique and occur in the inputs;
  operand count and per-operand label counts are checked. Repeated labels *inside* an operand are
  accepted (diagonal semantics, as NumPy). Extents are checked in `contract_path`: one extent per
  label, extent 1 broadcasts, anything else is an error.
- `contract_path(subscripts, shapes, optimize, memory_limit) -> (PathType, PathInfo)`: **one or two
  operands -> one step** covering all operands (so a single-operand einsum reaches the executor as
  a one-operand step); three or more -> the optimizer. Each step is a pairwise contraction
  `einsum_str = "in1,in2->out"` whose `out` keeps the labels needed later, in tensordot order (first
  appearance in the two inputs); the last step carries the user's output subscript. A step's
  `out` drops the labels it sums away — exactly cuTENSOR's rule (every input label absent from D is
  contracted), so every path step is one `contract` call.

**Probe 2** (`probe2/`, cuTENSOR 2.7.0, RTX 5070 Laptop sm_120; 42 ok / 1 FAIL / 1 ERR /
5 DIFFERS / 1 info in `results/main.log`, the report is being written): correct — reductions with
arbitrary input strides and into strided outputs, rank-0 output, `opA = CONJ` in a reduction,
permutations (identity = strided copy, broadcast by an omitted mode, strided and column-major
outputs), diagonal-by-view (`ii->i`, `iij->j`, `iij->ij`, `iij,jk->ik`), Hadamard / outer /
A-only-label contractions, `beta = 0` with C a NaN buffer and with C = D (not read), in-place
accumulate (`beta = 1`, C = D), complex `alpha`, alignment 8 declared on 256-aligned pointers.
cuTENSOR's own validation, confirmed weak: an extent mismatch in a **contraction** passes create,
estimate (`INTERNAL_ERROR`) and **plan** (garbage would follow; the wrap's check stands), an output
label absent from every input is `INVALID_VALUE` at create only when its extent is > 1 (an
extent-1 omission is accepted), a duplicate label `[i, i]` is accepted as a sum-of-strides
diagonal (the wrap refuses it: explicit view), and the handle stays usable after every error.

---

❓ **Q1** - **The entry family — common usage, no conjugate**: mirror `rt::tblis` exactly, with
the CUDA crate's view conventions:

- free functions in `rt::cuda`: `einsum[_f]` (allocates) and `einsum_with_output[_f]`;
- trait `TensorCudaEinsumFromAPI<T>` on `TensorAny<R, T, DeviceCuda, IxD>` (`R: DataMutAPI<Data =
  CudaBuffer<T>>`) with `einsum_from[_f]`; `self` is **overwritten** (the tblis semantics, beta = 0);
- signatures: `(subscripts: &str, operands: impl TensorViewListAPI<T, DeviceCuda>, optimize: impl
  PathOptimizer, memory_limit: impl Into<SizeLimitType>[, output: impl TensorViewMutAPI<Type = T,
  Backend = DeviceCuda>])` -> `Tensor<T, DeviceCuda, IxD>` (contiguous, the output subscript's
  order); `output` takes any rank, as the CUDA matmul entries do;
- `T: CutensorDType` — `f32`, `f64`, `c32`, `c64`, `f16`, `bf16`; integers and `bool` are excluded at
  compile time (cuTENSOR creates no descriptor for them), so there is no runtime dtype error to
  define;
- tensordot: `tensordot[_f]` and `tensordot_with_output[_f]` with tblis's `(a, b, axes)` signature
  (operands `impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim: DimAPI>`); no `tensordot_from`
  (tblis has none; the core `DeviceTensordotAPI` is uninit-output);
- conjugation: **no entry and no parameter**. The einsum module doc points at it with one worked
  example — `cutensor_wrap::contract(.., op_a = CUTENSOR_OP_CONJ, ..)` builds and plans one step
  by hand, which is what "advanced usage" means here.

- (b) Also the per-call `_with_mode` family of round 2's Q13 (a), without the conj twins:
  `einsum_with_mode[_f]`, `einsum_with_output_mode[_f]`, `einsum_from_mode[_f]`, mode parameter
  after the operands (6 more names).

➡️ (a), flags only. Per-call precision stays one `DeviceCuda::with_flags` away, and `_with_mode`
can be added later without breaking anything.

---

❓ **Q2** - **Standalone cuTENSOR compute flags**: two `#[non_exhaustive]` enums keyed by the
**output** dtype (the matmul convention), named after the descriptors, default = strict:

- `CutensorCompute32F { F32 (default), TF32, ThreeXTF32, F16BF, F16F, FourX16F, NineX16BF }`, read by
  `f32` and `c32` outputs;
- `CutensorCompute64F { F64 (default), F32, EightXInt8 }`, read by `f64` and `c64` outputs;
- `f16` / `bf16` have one descriptor (`32F`), so no field;
- `CudaRuntimeFlags::cutensor_compute_32f` and `cutensor_compute_64f`; the matmul `compute_type_*`
  fields are not read by einsum / tensordot (and vice versa).

Resolution rule: a variant the output type cannot serve by the table (`c32` with `F16BF` / `F16F` /
`FourX16F`) or whose symbol the loaded library lacks (`NineX16BF` < 2.2, `EightXInt8` < 2.4,
`FourX16F` < 2.5) resolves to the strict descriptor (`F32` / `F64`) **silently** — the matmul
precedent "a mode the triple cannot serve resolves to `Default`". A descriptor the **hardware**
declines at plan time (`NOT_SUPPORTED`, e.g. `EightXInt8` off Hopper) retries the step once with the
strict descriptor, and `trace_einsum` (Q7) prints the retry.

- (b) Unservable variants and plan-time declines are errors.

➡️ (a). The descriptor is a floor; strict is always a correct fallback, and the trace line keeps it
visible.

---

❓ **Q3** - **Tensordot drivers; einsum has one engine**: `TensordotDrivers`, a bit set `{ CUTENSOR,
VIEW_GEMM, PACK_GEMM }` on `CudaRuntimeFlags::tensordot_drivers` (default all three; the
`MatMulDrivers` pattern, so a test can pin a tier). The chain serves both the core
`DeviceTensordotAPI` impl and the `rt::cuda::tensordot*` entries:

1. **CUTENSOR** — the einsum engine's two-operand step (Q4), subscripts from
   `tensordot_to_einsum_str`;
2. **VIEW_GEMM** — today's zero-copy tier (`tensordot_gemm_layouts` + the matmul chain), kept for
   machines without `libcutensor` and for dtypes cuTENSOR declines;
3. **PACK_GEMM** — materialize each operand in its `[free.., ctr..]` / `[ctr.., free..]` order with
   the strided-assign kernel, reshape to 2-D, run the matmul chain (which ends in the naive kernel)
   into the output. This is the "third tier" `linalg.rs` argues for: ~100 lines, no new kernel, and
   it is what makes "work correctly" true for integers and on cuTENSOR-less machines.

The core impl's dtype bound widens from `T: CublasScalar` to every arithmetic dtype the matmul chain
serves (so `rt::tensordot` exists for CUDA integers, on the pack tier). `einsum` has **no** driver
set and no fallback engine: a decline (library not loadable, dtype not served) is an `UnImplemented`
error by name.

- (b) No `PACK_GEMM` tier: refuse when cuTENSOR and view-GEMM both decline (today's behaviour for
  everything cuTENSOR does not cover).
- (c) `einsum` also falls back (pairwise tensordot + the crate's reduce / assign kernels) when
  `libcutensor` is missing.

➡️ (a).

---

❓ **Q4** - **The step engine** — what one `einsum` call does:

1. **Parse and plan** with `opt_einsum_path::parser::parse_einsum_input` and
   `opt_einsum_path::contract_path` (the facts above: `...`, implicit output, extent checks, one
   step for one or two operands, pairwise steps in between). The parser's extent check *is* the
   einsum extent check; `optimize` and `memory_limit` go to the path only.
2. **Prepare each operand of a step** — pure layout work, no kernel: repeated labels in a term -> a
   **diagonal view** (stride = sum of the strides; extents must be equal, else `InvalidValue`); a
   label with extent 1 where the global extent is `n > 1` (including the missing broadcast dims of
   a shorter `...`) -> a **stride-0 broadcast view** (axis inserted, stride 0, extent `n`); negative
   strides -> a materialized copy, always; zero extents special-cased (empty output -> no step runs;
   an empty summed label -> the step's result is zeros).
3. **Execute the step** through `cutensor_wrap` on the device's stream, workspace = the stream slot,
   `alpha = 1`: two operands -> `contract` (every input label absent from the step output is summed:
   Hadamard = none summed, outer = no shared label, A-only labels = contracted); one operand ->
   `reduce` (`OP_ADD`) when labels are dropped, `permute` when the label set is the same in another
   order, `permute` as an identity copy when it is the same order, stride-0 view + `permute` when
   the output has a label the input lacks (`i->ij`). `beta = 0` for `einsum` / `einsum_with_output`
   / `einsum_from` alike (`from` overwrites, Q1).
4. **Intermediates** are fresh contiguous tensors (`rt::empty`, the device's default order) in the
   step's subscript order, same dtype as the operands — `f16` / `bf16` accumulate in fp32 *per
   step* but store intermediates in `f16`, stated in the module doc. The **final step writes straight
   into the output** — the allocated tensor, or the user's `with_output` / `from` view at any strides
   (cuTENSOR writes D in `mode_d` order; probe 2 B6 / B6c-f), so there is never a final permute.
5. `contract_trinary` is not used (binary steps only); noted as a later optimization for
   three-operand paths.

- (b) The single-operand steps (reduce / permute / copy) run on the crate's existing reduce and
  assign kernels instead of cuTENSOR.

➡️ (a). One engine, one dtype table (the crate's reductions serve `f32` / `f64` only; cuTENSOR's
serve all six), one error policy.

---

❓ **Q5** - **Plan reuse** (the wrap's D4 deferred it to here): batches B2 / B3 use the one-shot
per step (planning 20-50 us per step per call; 12-16 us when cuTENSOR's internal cache hits; 0-6 %
on the bench's large shapes, but it dominates a small contraction). The last batch adds a
**per-ordinal plan cache** in the einsum module — a `CudaOrdinalObj` slot
`OnceLock<Mutex<HashMap<PlanKey, Arc<Plan>>>>`, key = (family, dtype, operand extent / stride facts,
mode arrays, compute descriptor, workspace limit), built on the object layer with
`TensorDescriptor::with_alignment(size_of::<T>())` so one plan serves every buffer of a shape; a hit
is the ~2 us execute. This needs `Plan: Send + Sync` in the wrap (one `unsafe impl` each: the plan is
read-only at execute, and execute is already unlocked there on cuTENSOR's thread-safety statement,
D6) plus a hardware test that one `Plan` executes from four threads on one handle.

- (b) A thread-local cache (no wrap change; misses whenever the calling thread changes).
- (c) No cache: one-shot only.

➡️ (a).

---

❓ **Q6** - **Decline, retry, error**:

- library not loadable (handle slot `None`): `einsum` -> `UnImplemented` error naming it;
  `tensordot` -> the next tier;
- a stride-0 broadcast input declined by an old cuTENSOR (< 2.6.0, `NOT_SUPPORTED` at the
  descriptor): materialize that operand (contiguous copy) and retry the step once; still declined ->
  error;
- a compute descriptor declined at plan -> strict retry once (Q2), with the trace line;
- our own pre-checks -> `InvalidValue` / `InvalidLayout` **before** any cuTENSOR call: extent
  mismatch or unequal diagonal extents, a label twice in the output, operand count mismatch, a
  stride-0 output view handed to `with_output` / `from`, rank > 64 (the parser and the executor
  produce them; the wrap's refusals never fire for a well-formed call);
- a failure at execute -> error (nothing was enqueued);
- aliasing: **no overlap check** (the wrap's D10); the borrow rules already forbid passing the
  `from` / `with_output` target among the operands through the same handle.

➡️ Yes.

---

❓ **Q7** - **The remaining flags; no algorithm knob**: `trace_einsum: bool` — one line per step
(subscripts, family, dtype, descriptor name, each operand's extent / stride, planning time,
workspace bytes, retries), mirroring `trace_matmul`. Algorithm and JIT stay at the one-shot's
defaults (`ALGO_DEFAULT`, `JIT_MODE_NONE`; probe 1: non-GEMM at the full f64 rate, 20-50 us plans);
no `cutensor_algo` flag (round 2's Q14 said "only if a variant measurably matters" — none measured).
Workspace is the existing `cutensor_workspace_bytes`. The complete cuTENSOR flag set on
`CudaRuntimeFlags` is therefore: `cutensor_compute_32f`, `cutensor_compute_64f`,
`tensordot_drivers`, `trace_einsum`, `cutensor_workspace_bytes`; no environment variable for any of
it.

➡️ Yes.

---

❓ **Q8** - **Mixed dtypes**: `einsum` is same-dtype (`TensorViewListAPI<T, DeviceCuda>`, as tblis).
`tensordot`: `DeviceTensordotAPI<T, T, T>` same-dtype through the chain (Q3);
`DeviceExtTensordotAPI<TA, TB, TC>` (the array-API `ext_tensordot`, `TC` the promoted type) is
implemented by **promotion copies** — each operand cast to `TC` into a contiguous temporary with the
existing cast kernels, then the same-dtype path. The two native cuTENSOR rows (`f64 x c64 -> c64`
and the swap, reachable as `cutensor_wrap::contract::<f64, Complex<f64>, Complex<f64>>`) are not
used in v1; they are a two-impl addition later if wanted.

- (b) No `ext_tensordot` on CUDA in v1 (stays `UnImplemented`, as today).
- (c) Native rows + promotion copies (round 2's Q2).

➡️ (a).

---

❓ **Q9** - **Tests**: the oracle is a **test-local naive einsum** on the CPU device (loops over the
parsed subscripts: `...`, implicit output, diagonal, broadcast; no conjugation) plus the CPU
`rt::tensordot` for the two-operand cases; no tblis dev-dependency. Hardware tests skip with the
reason printed (no GPU, or `libcutensor` not loadable) and print the cuTENSOR version — the wrap's
`device_or_skip` idiom. Matrix: dtypes {`f32`, `f64`, `c32`, `c64`, `f16`, `bf16`} x operand
layouts {contiguous, stepped slice, transposed, offset view, extent-1 broadcast, reversed view
(copied), stride-0 extent > 1} x features {pairwise, batched, A-only label, Hadamard, outer,
3- and 5-operand paths, permute, broadcast-up, reduce, scalar output, diagonal, `...`, implicit
output, zero extent} x output forms {allocate, `with_output` contiguous and strided, `from`} x both
default orders; integer-valued data with `assert_eq!` where the dtype is exact, `assert_close`
otherwise (the crate's convention). The tensordot chain is tested per tier by pinning the flag
(the pack tier with `CUTENSOR` and `VIEW_GEMM` disabled); a refusal matrix for Q6. `--lib` units
for the pure parts: subscript -> modes / views, diagonal and broadcast derivation, the
materialization decision, path -> steps, flag -> descriptor resolution, trace formatting.

➡️ Yes.

---

❓ **Q10** - **Bench and acceptance** (numbers recorded, no hard speedup target): `benches/bench_einsum.rs`
(`harness = false`, the `bench_cutensor` style). (1) GEMM shapes (`f32` / `f64` 1024^3 and 2048^3,
`c64` 1024^3, strided variants): cuTENSOR einsum vs the cuBLAS matmul chain — **acceptance: within
10 %**. (2) Non-GEMM (`abc,cbd->ad`, the tblis docstring's `μi,νa,μνκλ,κj,λb->iajb` at nao = 32,
batched `[p,n,k] x [p,k,m]` 64 x (256, 256), a multi-axis `K`): one-shot vs cached plan (Q5) vs the
pack tier. (3) The per-call host cost: planning on a small shape (64^3) and the plan-cache hit.

➡️ Yes.

---

❓ **Q11** - **Module, wiring, batches, base**: `rstsr-cuda/src/einsum/`, gated on
`cutensor_bindings` like the wrap, `mod.rs` a pure module map carrying the module docs (the wrap's
D24 style):

| file | content |
|---|---|
| `flags.rs` | `CutensorCompute32F`, `CutensorCompute64F`, `TensordotDrivers`, descriptor resolution |
| `parse.rs` | subscripts -> label tables, per-operand modes, diagonal / broadcast views, zero extents |
| `path.rs` | the `opt-einsum-path` call -> steps |
| `engine.rs` | the step executor: family choice, retries, trace, temporaries |
| `cache.rs` | the plan cache (B4) |
| `tensor.rs` | the `einsum*` entries, `TensorCudaEinsumFromAPI` |
| `tensordot.rs` | the `tensordot*` entries, the core `DeviceTensordotAPI` / `DeviceExtTensordotAPI` impls; the view-GEMM tier moves here from `linalg.rs` |

Prelude: `rstsr_funcs::{einsum, einsum_f, einsum_with_output, einsum_with_output_f, tensordot,
tensordot_f, tensordot_with_output, tensordot_with_output_f}` (-> `rt::cuda::*`),
`rstsr_traits::TensorCudaEinsumFromAPI`, `rstsr_structs::{CutensorCompute32F, CutensorCompute64F,
TensordotDrivers}`, and the `einsum` module as a named unit (`rt::cuda::einsum`, nothing globbed).
Dependency `opt-einsum-path` (workspace, the `par_rand` feature as tblis has it); the facade's
`cutensor` feature already exists. Batches on `261021/cuda` at `6b1b37e`: **B1** flags + parse +
skeleton (`--lib` units), **B2** tensordot (the two-operand step, the chain, the core impls, tests),
**B3** einsum (path engine, single-operand families, entries, tests), **B4** plan cache (+ the wrap's
`Send` / `Sync` and the cross-thread plan test), bench, docs, review. Each batch leaves the crate
green; commits only on your instruction, as in the wrap session; no PR.

- (b) A new branch `261129/cuda-einsum` off `261021/cuda`.

➡️ (a), the wrap's branch.

---

## Resolution of round 3 (owner, on screen, 2026-11-29; agent transcription)

- **Q1**: "Okay. Just note that on mode, `_with_mode` function will override the device's own flags.
  But user can also set the device's flags, or directly set the default flags, to override mode
  either." -> (a) flags only; the note is recorded for the day `_with_mode` entries are asked for
  (precedence: per-call mode > device flags > default flags).
- **Q2**: "Okay." -> (a).
- **Q3**: "I suggest that we call tensordot with cutensor engine only. Current tensordot
  implementation is going to be substituted." -> **neither (a) nor (b)**: no driver set, no
  view-GEMM fallback, no pack tier; the `linalg.rs` impl is replaced by the engine-backed one.
- **Q4-Q8, Q10, Q11**: "Okay." -> the recommendations.
- **Q9**: "Okay but note Q3." -> the matrix without tier pinning (one engine).

The frontier is empty; the decisions are consolidated in `DECISIONS.md`, the batches in `PLAN.md`.

# DECISIONS — cuTENSOR-backed `einsum` / `tensordot` on `DeviceCuda` (`rstsr-cuda/src/einsum`)

Decision log for this grill (round 1 answered 2026-11-27, round 3 — the re-grill on top of
`cutensor_wrap` — answered 2026-11-29; round 2 was never answered and is superseded). Facts behind
the decisions: `GRILL-INIT-PROMPT.md` (fact base incl. the probe sections), `GRILL-R1-QUESTIONS.md`,
`GRILL-R3-QUESTIONS.md` (wrapper, `opt-einsum-path` and probe-2 facts), `probe/PROBE-REPORT.md`,
`probe2/PROBE2-REPORT.md`, and the wrapper's own log `../2026-11-28-cuda-cutensor-wrap/DECISIONS.md`
(D1-D26, referenced below as "wrap D*"). Memory notes: `cutensor-probe-facts`,
`cutensor-version-matrix`, `cutensor-reduce-permute-facts`, `opt-einsum-path-facts`.

Execution plan: `PLAN.md`. Target: rstsr crate `rstsr-cuda`, branch `261021/cuda` (at `6b1b37e`).

## Shape

**D1 - One engine for both entries; tensordot is substituted.** `einsum` (primary) and `tensordot`
(secondary) run on the cuTENSOR engine only: `tensordot` = `tensordot_to_einsum_str` + the engine's
two-operand step. **No driver set, no view-GEMM fallback, no pack tier**: a decline (library not
loadable, dtype not served) is an `UnImplemented` error by name for both entries. The view-GEMM
`DeviceTensordotAPI` impl in `linalg.rs` is **replaced** by the engine-backed impl (its module doc
rewritten); `tensordot_gemm_layouts` stays in `rstsr-native-impl` for the other backends.

> owner (R3 Q3): "I suggest that we call tensordot with cutensor engine only. Current tensordot
> implementation is going to be substituted." (round 3 Q3 offered a `CUTENSOR | VIEW_GEMM |
> PACK_GEMM` chain; neither option was taken).

Consequence, stated once: CUDA `tensordot` now needs `libcutensor` (dlopened at first use, wrap D5);
on a machine without it the entry errors by name instead of running on cuBLAS as before.

**D2 - The entry family: common usage, no conjugate.** Free functions in `rt::cuda`:
`einsum[_f]` (allocates), `einsum_with_output[_f]`, `tensordot[_f]`, `tensordot_with_output[_f]`;
trait `TensorCudaEinsumFromAPI<T>` on `TensorAny<R, T, DeviceCuda, IxD>` (`R: DataMutAPI<Data =
CudaBuffer<T>>`) with `einsum_from[_f]`, `self` **overwritten** (the tblis semantics, beta = 0).
Signatures mirror `rt::tblis`: `(subscripts: &str, operands: impl TensorViewListAPI<T, DeviceCuda>,
optimize: impl PathOptimizer, memory_limit: impl Into<SizeLimitType>[, output: impl
TensorViewMutAPI<Type = T, Backend = DeviceCuda>])` -> `Tensor<T, DeviceCuda, IxD>` (contiguous,
the output subscript's order); `output` takes any rank (the CUDA matmul convention). `tensordot`
takes tblis's `(a, b, axes)` with `impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim: DimAPI>`
operands; no `tensordot_from`. **No conjugate entry and no parameter**: conjugation is
`cutensor_wrap::contract(.., op_a = CUTENSOR_OP_CONJ, ..)` (advanced usage), shown once in the
module doc. No `_with_mode` entries in v1.

> owner (R1 Q2 / R3): drop `with_conj` or similar — "if user need to apply conjugate, they should do
> that with cutensor_wrap (as more internal and advanced usage). We simply provide common einsum
> usage."
> owner (R3 Q1): "Just note that on mode, `_with_mode` function will override the device's own
> flags. But user can also set the device's flags, or directly set the default flags, to override
> mode either." — recorded as the precedence for the day `_with_mode` entries are asked for
> (per-call mode > device flags > default flags).

**D3 - Dtypes.** `T: CutensorDType` on every entry: `f32`, `f64`, `c32`, `c64`, `f16`, `bf16`
(integers and `bool` are excluded at compile time — cuTENSOR creates no descriptor for them).
`einsum` is same-dtype (the `TensorViewListAPI<T, B>` list, as tblis). `tensordot` same-dtype
through the engine (`DeviceTensordotAPI<T, T, T>`); `DeviceExtTensordotAPI<TA, TB, TC>` (array-API
`ext_tensordot`, `TC` the promoted type) by **promotion copies**: each operand cast to `TC` into a
contiguous temporary with the existing cast kernels, then the same-dtype path. The two native
cuTENSOR rows (`f64 x c64 -> c64` and the swap) are not used.

## Flags (standalone; the matmul flags are not read, and vice versa)

**D4 - Compute flags.** `CutensorCompute32F { F32 (default), TF32, ThreeXTF32, F16BF, F16F,
FourX16F, NineX16BF }` read by `f32` / `c32` outputs; `CutensorCompute64F { F64 (default), F32,
EightXInt8 }` read by `f64` / `c64` outputs; both `#[non_exhaustive]`, keyed by the **output** dtype
(the matmul convention), named after the descriptors. `f16` / `bf16` have one descriptor (`32F`),
no field. `CudaRuntimeFlags::cutensor_compute_32f`, `cutensor_compute_64f`. Resolution: variant ->
`cutensor_wrap::compute_desc::desc_*()`; a variant the output type cannot serve by the table (`c32`
with `F16BF` / `F16F` / `FourX16F`) or whose symbol the loaded library lacks (`NineX16BF` < 2.2,
`EightXInt8` < 2.4, `4X16F` < 2.5) resolves to the strict descriptor (`F32` / `F64`) silently (the
matmul precedent); a descriptor the **hardware** declines at plan (`NOT_SUPPORTED`, e.g.
`EightXInt8` off Hopper) retries the step once with the strict descriptor, and the trace line
records it.

> owner (2026-11-28, before round 2): the descriptor set is finer-grained than cuBLAS's compute
> types, so cuTENSOR gets its own entries and flags, organized like matmul but standalone.

**D5 - Trace; no algorithm knob; workspace.** `trace_einsum: bool` — one line per step
(subscripts, family, dtype, descriptor name, each operand's extent / stride, planning time,
workspace bytes, retries), mirroring `trace_matmul`. Algorithm and JIT stay at the one-shot's
defaults (`ALGO_DEFAULT`, `JIT_MODE_NONE`: non-GEMM contractions at the full f64 rate, 20-50 us
plans); no `cutensor_algo` flag. Workspace is the existing `CudaRuntimeFlags::cutensor_workspace_bytes`
(128 MiB default, `0` = none) through the wrap's stream slot. The complete cuTENSOR flag set on
`CudaRuntimeFlags`: `cutensor_compute_32f`, `cutensor_compute_64f`, `trace_einsum`,
`cutensor_workspace_bytes`. No environment variable for any of it; **no `tensordot_drivers`**
(follows D1).

## Engine

**D6 - Parse and plan.** `opt_einsum_path::parser::parse_einsum_input` + `opt_einsum_path::contract_path`:
whitespace, `...` (generated labels), implicit output (labels occurring once, sorted, behind the
broadcast dims), operand / label counts, and the extent check (one extent per label, extent 1
broadcasts) — the parser's extent check **is** the einsum extent check. One or two operands -> one
step; three or more -> the `optimize` strategy, each step a pairwise contraction whose output
subscript drops the labels it sums (= cuTENSOR's contraction rule) and orders the rest by first
appearance; the last step carries the user's output subscript. `optimize` and `memory_limit` go to
the path only.

**D7 - Operand preparation (pure layout, no kernel).** Repeated labels in a term -> a **diagonal
view** (stride = sum of the strides; unequal extents -> `InvalidValue`; never the duplicate label
itself — cuTENSOR accepts it silently as a diagonal, the wrap refuses it). A label with extent 1
where the global extent is `n > 1` (including the missing broadcast dims of a shorter `...`) -> a
**stride-0 broadcast view** (axis inserted, stride 0, extent `n`). Negative strides -> a
materialized copy, always. Zero extents special-cased: an empty output -> no step runs; an empty
summed label -> the step's result is zeros.

> R1 Q1 ("inputs with stride-0 or negative strides are copied; zero extents special-cased; outputs
> never copied") is refined by the wrapper's D9: stride-0 **inputs pass through** on cuTENSOR >=
> 2.6.0 and are materialized only on a decline (D11); negative strides are still always copied.

**D8 - Step execution** through the `cutensor_wrap` one-shots on the device's stream, workspace =
the stream slot, `alpha = 1`, `beta = 0` for `einsum` / `einsum_with_output` / `einsum_from` alike
(`from` overwrites; C is D, the wrap's `c = None` — cuTENSOR requires a valid C pointer even at
`beta = 0`). Two operands -> `contract` (every input label absent from the step output is summed:
Hadamard = none, outer = no shared label, A-only labels = contracted). One operand -> `reduce`
(`OP_ADD`) when labels are dropped; `permute` for a reorder; `permute` as the identity copy; a
stride-0 view + `permute` when the output has a label the input lacks (`i->ij`). `contract_trinary`
is not used (a later optimization for three-operand paths).

**D9 - Intermediates and output.** Intermediates are fresh contiguous tensors (`rt::empty`, the
device's default order) in the step's subscript order, same dtype as the operands (`f16` / `bf16`
accumulate in fp32 *per step* and store intermediates in `f16` — stated in the module doc). The
final step writes **straight into the output** — the allocated tensor, or the user's
`with_output` / `from` view at any strides (cuTENSOR writes D in `mode_d` order; probe 2 B6 / B6c-f)
— never a final permute.

**D10 - Plan reuse.** Batches B2 / B3 use the one-shot per step (20-50 us planning per step per
call; 12-16 us on cuTENSOR's internal cache hit). B4 adds a **per-ordinal plan cache** in the
einsum module: a `CudaOrdinalObj` slot `OnceLock<Mutex<HashMap<PlanKey, Arc<Plan>>>>`, key =
(family, dtype, operand extent / stride facts, mode arrays, compute descriptor, workspace limit),
built on the wrapper's object layer with `TensorDescriptor::with_alignment(size_of::<T>())` so one
plan serves every buffer of a shape; a hit is the ~2 us execute. Needs `Plan: Send + Sync` in the
wrapper (one `unsafe impl` each: the plan is read-only at execute, and execute is already unlocked
there on cuTENSOR's thread-safety statement, wrap D6) plus a hardware test that one `Plan` executes
from four threads on one handle. (wrap D4 deferred the cache to this grill.)

**D11 - Decline, retry, error.** Library not loadable (handle slot `None`) -> `UnImplemented` by
name, both entries. A stride-0 broadcast input declined by an old cuTENSOR (< 2.6.0,
`NOT_SUPPORTED` at the descriptor) -> materialize that operand (contiguous copy), retry the step
once; still declined -> error. A compute descriptor declined at plan -> strict retry once (D4),
with the trace line. Own pre-checks -> `InvalidValue` / `InvalidLayout` **before** any cuTENSOR
call: extent mismatch or unequal diagonal extents, a label twice in the output, operand count
mismatch, a stride-0 output view handed to `with_output` / `from`, rank > 64. A failure at execute
-> error (nothing was enqueued). Aliasing: **no overlap check** (wrap D10); the borrow rules
already forbid passing the `from` / `with_output` target among the operands through the same
handle.

## Tests, bench, delivery

**D12 - Tests.** Oracle: a **test-local naive einsum** on the CPU device (loops over the parsed
subscripts: `...`, implicit output, diagonal, broadcast; no conjugation) plus the CPU
`rt::tensordot` for the two-operand cases; no tblis dev-dependency. Hardware tests skip with the
reason printed (no GPU, or `libcutensor` not loadable) and print the cuTENSOR version (the wrap's
`device_or_skip` idiom). Matrix: dtypes {`f32`, `f64`, `c32`, `c64`, `f16`, `bf16`} x operand
layouts {contiguous, stepped slice, transposed, offset view, extent-1 broadcast, reversed view
(copied), stride-0 extent > 1} x features {pairwise, batched, A-only label, Hadamard, outer, 3- and
5-operand paths, permute, broadcast-up, reduce, scalar output, diagonal, `...`, implicit output,
zero extent} x output forms {allocate, `with_output` contiguous and strided, `from`} x both default
orders; `ext_tensordot` promotion cases; the D11 refusal matrix. Integer-valued data with
`assert_eq!` where the dtype is exact, `assert_close` otherwise (the crate's convention). One
engine, so no tier pinning.

> owner (R3 Q9): "Okay but note Q3."

`--lib` units for the pure parts: subscript -> modes / views, diagonal and broadcast derivation,
the materialization decision, path -> steps, flag -> descriptor resolution, trace formatting.

**D13 - Bench and acceptance** (numbers recorded, no hard speedup target). `benches/bench_einsum.rs`
(`harness = false`, the `bench_cutensor` style). (1) GEMM shapes (`f32` / `f64` 1024^3 and 2048^3,
`c64` 1024^3, strided variants): cuTENSOR einsum / tensordot vs the cuBLAS matmul chain —
**acceptance: within 10 %**. (2) Non-GEMM (`abc,cbd->ad`, the tblis docstring's
`μi,νa,μνκλ,κj,λb->iajb` at nao = 32, batched `[p,n,k] x [p,k,m]` 64 x (256, 256), a multi-axis
`K`): one-shot vs cached plan. (3) Per-call host cost: planning on a small shape (64^3) and the
plan-cache hit.

**D14 - Module, wiring, batches, base.** `rstsr-cuda/src/einsum/`, gated on `cutensor_bindings` like
the wrap, `mod.rs` a pure module map carrying the module docs (wrap D24 style):

| file | content |
|---|---|
| `flags.rs` | `CutensorCompute32F`, `CutensorCompute64F`, descriptor resolution |
| `parse.rs` | subscripts -> label tables, per-operand modes, diagonal / broadcast views, zero extents |
| `path.rs` | the `opt-einsum-path` call -> steps |
| `engine.rs` | the step executor: family choice, retries, trace, temporaries |
| `cache.rs` | the plan cache (B4) |
| `tensor.rs` | the `einsum*` entries, `TensorCudaEinsumFromAPI` |
| `tensordot.rs` | the `tensordot*` entries, the core `DeviceTensordotAPI` / `DeviceExtTensordotAPI` impls (the view-GEMM impl leaves `linalg.rs`) |

Prelude: `rstsr_funcs::{einsum, einsum_f, einsum_with_output, einsum_with_output_f, tensordot,
tensordot_f, tensordot_with_output, tensordot_with_output_f}` (-> `rt::cuda::*`),
`rstsr_traits::TensorCudaEinsumFromAPI`, `rstsr_structs::{CutensorCompute32F, CutensorCompute64F}`,
and the `einsum` module as a named unit (`rt::cuda::einsum`, nothing globbed). Dependency
`opt-einsum-path` (workspace, the `par_rand` feature as tblis has it); the facade's `cutensor`
feature already exists. Batches B1-B4 on `261021/cuda` at `6b1b37e` (`PLAN.md`); each leaves the
crate green; commits only on the owner's instruction, as in the wrap session; no PR.

> owner (R1): no wave 1 / wave 2 split — everything is designed now; batches order the
> implementation, not the scope.


---

## Execution record (2026-11-29, agent-authored)

All decisions implemented as written (verdicts D1-D14 in the review record, `REVIEW.md`), with
these small settled deltas:

- **D4 strict retry**: resolved through the executor's ladder exactly as written (resolved
  descriptor, then strict when they differ, then the stride-0 materialization).
- **D10 plan cache**: the key carries (family, dtype, operand extent / stride / mode facts,
  output facts, descriptor address, workspace budget); descriptors declared at
  `size_of::<T>()` alignment; capped at 256 with a clear on overflow; `Plan` is `Send + Sync`
  (read-only execute) with the four-thread shared-plan hardware test. The cache serves
  einsum/tensordot from B2 on (see PLAN.md's outcome notes).
- **D12 tests**: the oracle is the test-local naive einsum (host loops over the parsed
  subscripts with diagonal, broadcast and implicit-output support) on the f64/c64-quantized
  operand data; the reduced-precision dtypes compare at their own accumulation tolerance.
- **Addendum**: no driver tiers exist (D1); the plan text's `tensordot_drivers` flag and pack
  tier were never built, per the owner's round-3 answer.

# Impact survey — `CudaRuntimeFlags`, the type-level mode machinery, tests, tracing, probes

Date: 2026-12-13. Agent-authored, produced by a read-only subagent (`flags-impact-survey`).
No file outside this directory was modified by the survey. All paths relative to
`rstsr/crates-device/rstsr-cuda`. Facts only; no recommendations.

## 1. `CudaRuntimeFlags`

Definition `src/flags.rs:14-89`; derives `Clone, Copy, PartialEq, Eq, Debug` (`:25`), `#[non_exhaustive]`
(`:26`); doc says "additive; keep small and `Copy`" (`:14`). Fields (all `pub`):

| line | field | type |
|---|---|---|
| 30 | `compute_type_32f` | `ComputeType32F` |
| 32 | `compute_type_64f` | `ComputeType64F` |
| 34 | `compute_type_16f` | `ComputeType16F` |
| 39 | `fixedpoint_mantissa_bits` | `u32` (`0` = library default; any other value is an error naming the field) |
| 41 | `matmul_drivers` | `MatMulDrivers` (`src/matmul/flags.rs:15-17`, `u8` bitset) |
| 43 | `matmul_use_syrk` | `MatMulUseSyrk` (`src/matmul/flags.rs:112-114`) |
| 45 | `trace_matmul` | `bool` |
| 48 | `cutensor_workspace_bytes` | `usize` |
| 51-52 | `cutensor_compute_32f` | `CutensorCompute32F` (`#[cfg(cutensor_bindings)]`) |
| 54-55 | `cutensor_compute_64f` | `CutensorCompute64F` (`#[cfg(cutensor_bindings)]`) |
| 58-59 | `trace_einsum` | `bool` (`#[cfg(cutensor_bindings)]`) |
| 66 | `linalg_check_info` | `bool` |

Process global: `static CUDA_FLAGS_DEFAULT: RwLock<CudaRuntimeFlags>` (`src/flags.rs:91-107`), a
**hand-written const struct literal duplicating `Default`** (a plain `usize` field cannot derive
128 MiB). `default_flags()` (`:109-112`) copies out of the read guard;
`set_default_flags()` (`:114-118`) assigns; no in-crate caller of the setter.

Storage on the device: `src/device.rs:31-37` — `pub struct DeviceCuda { ordinal: Arc<..>, stream:
Arc<..>, flags: Option<CudaRuntimeFlags>, default_order: FlagOrder }`, a **plain field** (no lock, no
`Arc`); `same_device` compares flags as stored (`src/device.rs:215-219`). Accessors: `flags()`
(`:136-138`), `flags_override()` (`:141-143`, no caller anywhere), `set_flags_override()` (`:146-148`),
`with_flags()` (`:152-155`), `compute_type_32f()` (`:158-160`). There is **no `flags_mut()`**.

### 1.1 Sites that stop compiling when `Copy` is removed

| file | count | site | pattern |
|---|---|---|---|
| `src/flags.rs` | 2 | `:25` derive; `:111` `*CUDA_FLAGS_DEFAULT.read().unwrap()` | derive; copy out of a read guard |
| `src/device.rs` | 2 | `:137` `self.flags.unwrap_or_else(flags::default_flags)`; `:142` body of `flags_override()` | move out of `&self` |
| `src/matmul/doc.md` (doctest, included at `src/matmul/mod.rs:1`) | 1 binding / 3 by-value uses | `:306` `let mut flags = …`, then `with_flags(flags)` at `:308, :312, :316` | moved three times |
| `tests/entry_develop/test_device_basic.rs` | 1 binding / 3 uses | `:88` `pinned`, used at `:91, :102, :104` | moved three times |
| `tests/entry_develop/test_einsum.rs` | 1 binding / 2 uses | `:473` `saved`, used at `:474, :481` | use-after-move |
| `tests/entry_develop/test_matmul_forms.rs` | 1 binding / 2 uses | `:293` `flags`, passed to `mk` at `:295` (closure takes it by value, `:277`) | moved twice |

Total: **4 sites in `src/` (2 files), 1 doctest, 3 test files.** Verified unaffected: `src/device.rs:147`
(param move), `:152-155`, `:159`, `:217` (auto-ref `PartialEq`), `src/flags.rs:117` (place assignment),
`src/registry.rs:160`, `src/einsum/{tensordot.rs:71, engine.rs:52}` (`&flags` borrows),
`src/cutensor_wrap/workspace.rs:110-111`, struct-update sites in `src/matmul/mode.rs:217-221`,
`src/einsum/flags.rs:271-275`, and every `assert_eq!(d.flags(), before, …)` (both sides borrowed).

Adjacent constraints: the `static CUDA_FLAGS_DEFAULT` initializer is const-evaluated, so every field
value there must be const-constructible (`Vec::new()` is const); the `Eq` derive requires every field
type to be `Eq`; `DeviceCuda` derives `Clone, Debug` and therefore needs `CudaRuntimeFlags: Clone +
Debug`.

### 1.2 `flags()` call sites

`src/`: `device.rs:159`; `matmul/inner.rs:53` (`drivers::dispatch(&problem, &device.flags(), &mode)`),
`:82` and `:96` (`TC::matmul_mode(&self.flags())`); `linalg/ref_impl_blas.rs:748`;
`linalg/info.rs:82` (`linalg_check_info`); `einsum/tensordot.rs:71`; `einsum/engine.rs:52`, `:227`;
`einsum/cache.rs:98`; `cutensor_wrap/one_shot.rs:29`; `cutensor_wrap/workspace.rs:95` (test).
Tests: `test_device_basic.rs:92, 99, 107, 108`; `test_einsum.rs:473`; `test_linalg_builders.rs:234,
835, 921`; `test_cutensor_wrap.rs:889`. `default_flags()` also at `src/registry.rs:160` and in
`src/einsum/doc.md:256`.

## 2. Type-level mode machinery

- `CudaMatMulMode` — `src/matmul/mode.rs:88-97`; impls for `f32`, `f64`, `Complex<f32>`,
  `Complex<f64>`, `half::f16`, `half::bf16` (`:137-177`) and integers via `duplicate_item` with
  `type Mode = ()` (`:179-187`). Public: `pub mod mode` (`src/matmul/mod.rs:7`), re-exported at
  `src/matmul/mod.rs:14`, `src/prelude.rs:37-40`, `src/prelude_dev.rs:15`, and `src/flags.rs:8`.
  In-crate users: `matmul/inner.rs:5, 27, 35, 69, 82, 96`; `matmul/tensor.rs` (≈45 sites);
  `matmul/drivers/mod.rs:17, 277, 284, 403, 461` (`plan<.., TC: CudaMatMulMode>`, `candidates`,
  `dispatch(…, mode: &TC::Mode)`); `linalg/ref_impl_blas.rs:722, 748`;
  `linalg/func_impl/pinv.rs:34, 71, 88, 109, 129`; `linalg/func_impl/matrix_power.rs:43, 92, 145, 165`.
  Out-of-crate in this repo: `benches/bench_matmul_stream.rs:81`,
  `tests/entry_develop/{test_matmul_naive.rs:69,95, test_matmul_forms.rs:9,57,
  test_matmul_modes.rs:416,489,490,783,784,854,930}`.
- `WithMode` — `src/matmul/tensor.rs:190-198`, `impl` `:200-227` with `out::<TC>()` (`:207-215`) and
  `out_f::<TC>()` (`:218-226`), bound `TC: CudaMatMulMode<Mode = M> + Zero + One`. Public via
  `src/matmul/mod.rs:15` and `src/prelude.rs:39`. Constructed only at `src/matmul/tensor.rs:116`; no
  `src/` caller of `.out::<…>()`. External uses: `benches/bench_matmul.rs:180`,
  `test_matmul_forms.rs:319`, `test_matmul_modes.rs:668, 693, 702, 703`, doctest
  `src/matmul/doc.md:116`.
- `matmul_with_mode_f` — `src/matmul/tensor.rs:229-268`; public via `src/matmul/mod.rs:15`, not in the
  preludes. In-crate callers: `src/matmul/tensor.rs:225` and `src/linalg/ref_impl_blas.rs:37, 744-750`
  (inside `ref_impl_pinv_f`, used by `linalg/func_impl/pinv.rs`). External:
  `test_matmul_modes.rs:18, 667`.
- `matmul_from_mode` / `_f` — decls `src/matmul/tensor.rs:68-82` / `:84-98`, impls `:148-163` /
  `:165-181`, both delegating to `pub(crate) fn with_mode` (`:271-306`). Public trait methods
  (`TensorCudaMatMulAPI`, `src/prelude.rs:24`, `src/prelude_dev.rs:15`); no in-crate caller outside the
  delegation. External: `test_matmul_modes.rs:670, 672, 688, 696`, doctest `src/matmul/doc.md:109`.
- `matmul_with_output_mode` / `_f` — decls `:43-53` / `:55-66`, impls `:119-131` / `:133-146`.
  External: `test_matmul_modes.rs:677, 685`.
- Internal pieces: `matmul/inner.rs:17-54` (`matmul_with_mode_inner`, mode parameter
  `<TC as CudaMatMulMode>::Mode`) and the `DeviceMatMulAPI` impl `:56-99` (bound `TC: NaiveScalar +
  CudaMatMulMode` at `:69`); `matmul/drivers/mod.rs` `CublasPlan` `:223-243` (carries the three family
  enums per triple), `plan()` `:284-345` (unsafe re-typing of `&TC::Mode`), `resolve_32f` `:348-353`,
  `candidates()` `:403-420`, `dispatch(…, flags: &CudaRuntimeFlags, mode: &TC::Mode)` `:453-532`.
- Facade reachability: `rstsr/src/prelude.rs:25, 116, 144, 187-189` re-exports
  `rstsr_cuda::prelude::rstsr_{traits,structs,funcs}::*`; `rstsr/src/cuda.rs:11` re-exports the prelude.
  No facade file names any of these items directly.

## 3. Existing matmul tests

Gating facts for the whole crate: `RSTSR_DEV` **absent**; `#[ignore]` **absent**; no cargo-feature
gating of matmul tests (the only cfgs in tests are `alloc_trace` / `faer`). GPU presence is the only
runtime gate, via `require_cuda!` / `catch_unwind(is_available)`. The `entry_develop` target is
auto-discovered from `tests/entry_develop/main.rs` (no `[[test]]` entry in `Cargo.toml`).

| file | gate | what it asserts about modes / emulation |
|---|---|---|
| `tests/entry_develop/test_matmul_modes.rs` (1139 lines, 14 `#[test]`) | `require_cuda!()` `:33-40`; `cfg!(cublas_math_mode)` `:131, 185, 251, 539, 545`; `cfg!(cublas_fixedpoint_math)` `:194` | `modes_32f` `:138-167` (per-mode tolerances 1e-5 / 1e-2 / 5e-2; error strings `"cublas: cannot serve"`, `"bf16"`, `"cudarc bindings"`); `modes_64f` `:171-209` (`EmulatedFixedPoint` at 1e-9 on classic / `cublasEx` / chain only under `cfg!(cublas_fixedpoint_math)`, else the error must contain `"fixed-point"`; **cuBLASLt must answer `"no enabled driver is a candidate"`**); `fixedpoint_mantissa_bits` `:213-227` (width 30 + emulation must error naming `"fixedpoint_mantissa_bits"`); `syrk_honors_the_compute_mode` `:234-282` (the symmetric form must not bypass the mantissa error; `FastTF32` must show non-Default accuracy, `err > 1e-5`); `modes_complex` `:526-558` (`Fast*` and `EmulatedFixedPoint` resolve to default for complex output); `modes_half` `:564-650`; `tensor_level_modes` `:656-728` (per-call entries agree with each other and ignore device flags; `Pedantic` vs `FastTF32` must differ, `:704`) |
| `tests/entry_develop/test_matmul_forms.rs` | `require_cuda!()` `:29-36` | `syrk_follows_the_flag` `:270-301`; uses `matmul_with_mode(..).out::<f32>()` at `:319` |
| `tests/entry_develop/test_matmul_naive.rs` | `require_cuda!()` `:40-47` | naive driver + chain; a forced driver that cannot serve must error by name; `CudaMatMulMode` bounds at `:69, 95` |
| `tests/entry_develop/test_matmul_tiled.rs` | `tiled_and_cuda!` `:22-32` | tiled kernel forced via `MatMulDrivers::TILED` |
| `benches/bench_matmul.rs` (`harness = false`) | `if !is_available()` `:105` | `matmul_with_mode(&b, ComputeType32F::Default).out::<f32>()` at `:180` |
| `src/matmul/mode.rs:189-226` (unit, no GPU) | none | `every_32f_mode_is_a_gemm_ex_compute_type`; `fixed_point_emulation_has_a_gemm_ex_compute_type_on_13`; `mode_read_from_the_family_field` |
| `src/matmul/drivers/mod.rs:544-775` (unit, no GPU) | none | `table_32f`, `table_64f` (emulation chain `["cublas", "cublasEx"]`), `plan_by_type_triple`, `modes_the_triple_cannot_serve_resolve_to_default`, `plan_gemm_types_and_compute`, `table_by_type_triple`, `chain_bounds`, `driver_flags`, `scales_*` |
| `src/matmul/drivers/cublas.rs:~580-610` (unit) | none | `ask_32f` / `ask_64f` → `Ask`; `bound(ask).is_refusal() == !cfg!(cublas_fixedpoint_math)`; mantissa width must error, never silently default |
| `src/matmul/drivers/cublas_lt.rs:719-727` (unit) | none | `fixed_point_emulation_is_left_to_the_classic_and_gemm_ex_drivers` |
| `src/flags.rs:120-142`, `src/matmul/flags.rs:140-193` (unit) | none | flags defaults; `MatMulDrivers` bitset; `MatMulUseSyrk::takes` table |

## 4. `trace_matmul`

Field `src/flags.rs:45` (default `false`), read at `src/matmul/drivers/mod.rs:470`. Prints from a local
closure inside `dispatch` (`:469-487`), called at `:491` (`"cublas (syrk)"`) and `:508`
(`driver.name()`), i.e. once per launch attempt:

```text
"[rstsr-cuda matmul] {} {}x{}x{} batch {} mode {:?}: {} -> {}"
```

with `p.triple()` (e.g. `float x float -> float`), `g.m`, `g.k`, `g.n`, `g.n_batch`, the `{:?}` of
`&TC::Mode` (the reason the trait bound is `type Mode: Copy + Debug`), the driver name, and the verdict
`"ran"` or `"declined ({r})"` — on stderr via `eprintln!`. Documented at `src/matmul/doc.md:334-347`;
used in tests at `test_matmul_modes.rs:308, 340`. The unrelated `launch_trace` cargo feature is
consumed only by `src/kernels/elementwise.rs`.

## 5. `build.rs` cfgs for math mode / fixed point

| cfg | emitted | consumers in `src/` |
|---|---|---|
| `cublas_math_mode` (≥ 12.9) | `build.rs:29-31` | `src/cublas_wrap/math.rs:23, 42, 75, 77, 88`; `src/matmul/drivers/cublas.rs:269, 609`; tests `test_matmul_modes.rs:131, 185, 251, 539, 545` |
| `cublas_fixedpoint_math` (≥ 13.0) | `build.rs:32-34` | `src/matmul/mode.rs:127-135, 208, 210`; `src/cublas_wrap/math.rs:30, 32`; `src/matmul/drivers/cublas.rs:266, 600`; `src/matmul/drivers/cublas_lt.rs:404-411, 723, 725`; `src/matmul/drivers/mod.rs:696, 701`; test `test_matmul_modes.rs:194` |

Other cfgs from the same `main()`: `cusolver_x_symbols` (≥ 13.4), `cutensor_bindings` (≥ 12.0, 29
sites), `cutensor_dynamic_loading` (when the `dynamic-linking` feature is unset). `build.rs` is also
compiled as a test module via `src/lib.rs:263-266`.

## 6. Existing runtime probes of loaded-library symbols

- **Gate with env override** — `src/cusolver_wrap/route.rs`: `Gate { Auto, Generic, Legacy }` (`:16-21`),
  `parse_gate` (`:25-36`, unknown value warns and falls back to `Auto`), `gate()` (`:45-52`,
  `OnceLock` over `RSTSR_CUDA_GATE`), plus a `#[cfg(test)]` thread-local forced gate (`:38-42, 57-67`).
- **Symbol probe** — `src/cusolver_wrap/x_symbol.rs`: NUL-terminated symbol consts (`:114-119`),
  `OnceLock<bool>` availability caches (`indefinite_available` `:123-131`,
  `hermitian_solve_available` `:134-140`), `resolve::<T>(symbol)` (`:295-325`) which checks
  `is_culib_present()` / `culib().get::<T>(symbol)` (or `linked::address` under `dynamic-linking`), and
  `or_missing` (`:328-335`) mapping an absent symbol to
  `rstsr_error!(UnImplemented, "cusolver: this cuSOLVER library does not export `{name}` …")`.
- **Data-symbol probe** — `src/cutensor_wrap/compute_desc.rs`: `symbol(name)` (`:20-39` dynamic,
  `:41-68` linked), `compute_descriptor!` macro with a `OnceLock<Result<Desc, ()>>` slot per accessor
  (`:78-93`), nine accessors (`:95-114`); failure is `error::not_loadable()` (`src/cutensor_wrap/error.rs:48-55`,
  `UnImplemented`). No `RSTSR_CUDA_GATE`-style override on this path.
- **Other** — `src/cutensor_wrap/handle.rs:11-22` (`libcutensor_available`) and `:101-116`
  (`has_symbol`, with the comment that cudarc's `load` panics on a missing symbol);
  `src/stream.rs:87-105` / `:113-125` wrap cuBLAS / cuSOLVER handle creation in
  `catch_unwind(AssertUnwindSafe(…))` and cache `None` when the library cannot be loaded.
- Driver-side refusals `Refusal::NoCublas` / `Refusal::NoCublasLt`
  (`src/matmul/drivers/mod.rs:84, 86, 95-96`), produced at `cublas.rs:475-476`, `syrk.rs:156-157`,
  `cublas_lt.rs:461`.

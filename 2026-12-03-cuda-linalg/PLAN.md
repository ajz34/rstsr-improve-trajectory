# PLAN — CUDA linalg, wave 1 (and the road after)

Agent-authored 2026-12-03 after the grill closed (D0–D33 in
[`DECISIONS.md`](DECISIONS.md); the owner agreed to all of round 3 and
instructed: *no implementation yet — first a comprehensive plan*).
**Approved by the owner on 2026-12-04 — "Approved, but not implement
now."** Gate G0 is passed; execution is deferred until the owner says so.
Nothing in this plan is started until then; the gates in §12 say where the
owner's word is needed.

## 0. What wave 1 delivers

For `DeviceCuda` (f32/f64/c32/c64), with the same usage as the BLAS
devices (D2): `rt::linalg::solve_triangular`, `cholesky`, `cho_factor`,
`cho_solve`, with the CPU tier's memory discipline (D3–D11), no stream
sync (D12), NaN-poisoned failures plus an explicit
`rt::cuda::linalg::poisoned()` query (D24), an opt-in check flag (D13),
`tril`/`triu` (D25), pinned math modes (D26), per-slice loops over stacks
(D0, D23), and the gaps declared absent (D22). Drivers: `trsm` (cuBLAS)
and `potrf` (cuSOLVER). Machine layers: `cublas_wrap/` (refactor) and
`cusolver_wrap/` (new). Two rstsr PRs: the helper relaxation first, then
the CUDA work.

## 1. Inputs

| what | value |
|---|---|
| rstsr baseline | `main` @ `678f4fd`; rstsr-ffi `83efe50` (unchanged by this plan) |
| cudarc | 0.19.10 (`~/Git-Others/cudarc` @ `ec1cac7`), features `driver, cublas, cublaslt, cusparse, cusolver`; `cusolverDn{X}potrf`, `Xpotrf_bufferSize`, `SetMathMode/GetMathMode`, `cublas{S,D,C,Z}trsm_v2` bound; `cusolverDnSetWorkspace` not bound (not needed: per-call workspace) |
| machine | RTX 5070 Laptop GPU (sm_120), CUDA 13.2 toolkit; no-nvcc build pin `CUDARC_CUDA_VERSION=12060` for clippy/docs |
| CPU test env | conda OpenBLAS 0.3.30 via `/tmp/ob-lib` symlinks, `LIBRARY_PATH` + `LD_LIBRARY_PATH`, `cargo clean -p rstsr-openblas` first (see memory `blas-lapacke-mkl-test-env`) |
| measured baselines (this GPU, N = 4096) | cuSOLVER `potrf` f32 4.46 ms / f64 70.8 ms; cuBLAS `Strsm` 0.94 ms (32 RHS) / 10.9 ms (square RHS); see `COMPUTE-MODES.md` |
| patches | `patches/0002-blas-util-raw-nobound.diff` (apply first; 0001 superseded) |
| governing documents | `DISCUSSION.md` §3 (shape, §3.3 memory accounting), `COVERAGE.md`, `COMPUTE-MODES.md`, `DECISIONS.md` |

## 2. Phases at a glance

| phase | product | proves / verifies | size | gate |
|---|---|---|---|---|
| 0 | probes P1, P4, P8 under `probes/` | cudarc `cusolver` links on 13.2; what `potrf` leaves on non-PD input; whether `Xpotrf` engages f64 emulation | S | results reviewed before phase 2 |
| 1 | helper relocation + bound-free drop (core, blas-traits, linalg-traits) | `overwritable_convert`/`solve_stack` callable from any device; every CPU consumer compiles; 403/403 OpenBLAS linalg entries | S–M | **done 2026-12-04** (`59ee7a2`, `9312542`); **PR 1** not opened |
| 2 | `cublas_wrap/` (refactor) + `cusolver_wrap/` (new) | matmul behaviour-neutral (tests + bench spot check); handles per stream; math-mode round trip | M | **done 2026-12-04** (one combined commit `rstsr-cuda: add the cublas_wrap and cusolver_wrap machine layers`; commit `167aebc`; patches/0004) |
| 3 | linalg infrastructure: `linalg/{args,pack,info}.rs`, `kernels/tri.rs`, poison kernel, flag bit | the derivation table unit-tested cell by cell; allocation counter witness | M | **3a done 2026-12-04** (`kernels/tri.rs` + `DeviceCreationTriAPI` + hardware tests, commit `7898d41`); **3b done 2026-12-04, commit `ee0fdb4`** — as *builder twins* `linalg/blas3/trsm.rs` and `linalg/lapack_solve/potrf.rs` by the owner's direction (§6.2), reorganized after the owner's review round 1 (§6.3; tree = `patches/0007`, `0006` superseded; it imports `flip_trans` from core, commit `c658a2e`) |
| 4 | drivers `trsm`, `potrf` | driver-level layout matrix; pinned math mode; i32 refusal | M | **superseded 2026-12-04** — merged into 3b: under the twin design the builders *are* the drivers (§6.2) |
| 5 | entries `solve_triangular`, `cholesky`, `cho_factor`, `cho_solve`; `poisoned()`; `lib.rs` declarations | SciPy fingerprints; oracles; parity with the CPU devices | M | — |
| 6 | tests (CUDA-native) + allocation-counter feature | D21 list green on hardware; pure parts green in CI | M | — |
| 7 | benchmarks (criterion, in this directory) | numbers vs PyTorch/CuPy/CPU in README | S | **PR 2** |
| 8 | docs, skill `cuda-linalg-translation`, ADR, PR write-up | — | S | owner's go for `rstsr-agents` |

## 3. Phase 0 — probes (crate `probes/cusolver-probe/`, depends on cudarc only)

One crate, three binaries, each printing a Markdown table that is pasted
into `PROBES.md`. Built with the real toolkit (`CUDARC_CUDA_VERSION` from
the build system or `13020`), run with locked clocks where timing matters.

**P1 — link and ABI.** Create the context, a cuBLAS and a cuSOLVER handle
on one stream; print `cusolverGetVersion`; `SetMathMode(DEFAULT)` →
`GetMathMode` round trip; `cublasDtrsm_v2` on a hand 3×3 lower-triangular
system; `cusolverDnDpotrf` + `Dpotrf_bufferSize` + `devInfo` read back on
a hand 3×3 SPD matrix (Upper and Lower). *Acceptance:* all statuses 0,
`info == 0`, values exact to 1e-14. *Feeds:* the `cusolver_wrap` API
shape; confirms the workspace query is host-only (time it).

**P4 — non-positive-definite `potrf`.** Inputs: indefinite
`diag(1, 1, −1)`-type and exactly singular `diag(1, 1, 0)` and a
near-singular 64×64; call `Dpotrf` (Upper, then Lower); read back the whole
buffer and `info`. *Record:* which entries changed, where NaN/Inf appear,
whether the untouched triangle survives, what `info` says. *Decides:*
whether the poison kernel is *necessary* (if a failed factorization leaves
plausible-looking garbage) or merely a *guarantee*; also what `cublasDtrsm`
leaves for a singular factor (Inf/NaN pattern, both triangles).

**P8 — f64 emulation through the `X` entry.** `cusolverDnXpotrf` on a
4096² f64 SPD matrix under `CUSOLVER_DEFAULT_MATH` vs
`CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH` (and `FP32_EMULATED_BF16X9_MATH`),
with `SetEmulationStrategy` EAGER/PERFORMANT if bound (else note it);
CUDA-event timing, `‖L−L_ref‖/‖L_ref‖`, bit-identity vs the default mode;
`Xgetrf` likewise. *Decides:* whether a `ComputeType64F`-style opt-in for
cuSOLVER enters the wave-2 list (D26) and at what accuracy.

**P-extra (optional) — loop vs batch.** 1000 × 64×64 `potrf` as a
per-slice loop vs one `potrfBatched`: the first data point for the future
batching threshold (D18). Not required for wave 1.

## 4. Phase 1 — the helpers (rstsr PR 1)

Goal: `overwritable_convert[_with_order]`, `get_output_order` and
`solve_stack[_enumerated]_f` usable from `DeviceCuda` **without** a
`rstsr-cuda → rstsr-blas-traits` edge (D1) and with no `Raw` bound (D10).

**O1 — settled (D33, owner 2026-12-04: option (c)):** the device-generic
helpers move **down into `rstsr-core`** and `blas-traits/util` re-exports
them at the same paths. Move list (callers verified 2026-12-04: every
`blas-traits` builder through `crate::util::…`, every
`linalg-traits/blas_impl/*` through the prelude glob):

| item | from | to |
|---|---|---|
| `overwritable_convert`, `overwritable_convert_with_order` | `rstsr-blas-traits/src/util/util_tensor.rs` | `rstsr-core/src/tensor/tensor_mutable.rs` (next to `TensorMutable`; they are its ownership rule) |
| `TensorMutable1`, `TensorMutable2` aliases | same | same |
| `get_output_order` | `rstsr-blas-traits/src/util/util_layout.rs` | `rstsr-core/src/tensor/manipulation/` (the order/contiguity helpers), prelude export |
| `flip_trans`, `map_lapack_info`, `util_eig` | — | **stay** in blas-traits (builder-specific: `flip_trans` is used only by the `trsm`/`gemm`/`gemv` builders) — *reversed 2026-12-04 night (O3 closed): `flip_trans` moved to core with a blas-traits re-export, `patches/0008`* |
| `util_tensor.rs`, `util_layout.rs` | — | keep the module paths as `pub use rstsr_core::…` re-exports (no caller changes) |

Alternative (a) — a `rstsr-cuda → rstsr-blas-traits` dependency for `util`
only — rejected: it contradicts the letter of D1 and pulls the CPU driver
traits into the CUDA build graph.

Implemented 2026-12-04 on `261203/linalg-util-bound-free` (now commits `59ee7a2` and `9312542` on `261203/cuda-linalg-w1`)
(`patches/0003-phase1-helper-relocation.diff`, 6 files; **`to_contig.rs`
untouched** — the owner directed minimal change there, so no new core
functions were added):

1. `rstsr-core`: `get_output_order` moves to the new
   `tensor/manipulation/output_order.rs`; `overwritable_convert[_
   with_order]` + `TensorMutable{1,2}` move into
   `tensor/tensor_mutable.rs`, where a **private** 12-line bound-free
   gather (`overwritable_copy`: `uninit_impl` → `assign_arbitary_uninit` →
   `assume_init_impl`) replaces the old `into_contig_f` calls — dropping
   both `Raw = Vec<T>` **and `T: Clone`** from the helpers; blas-traits
   `util/{util_tensor,util_layout}.rs` become re-exports at the same
   paths (`flip_trans` stays); three ownership-rule tests (Owned / Mut /
   ToBeCloned write-back) added next to the moved functions.
2. `rstsr-linalg-traits`: `solve_stack[_enumerated]_f` drop
   `Raw = Vec<T>`.

Verified: core 201 lib tests, doctests, clippy clean; every CPU consumer
compiles; OpenBLAS `lapacke` `tests_linalg_func` 403/403 and
`tests_driver_impl` 132/132. The investigation the owner asked for —
whether `<B as DeviceRawAPI<T>>::Raw: Clone` can be relaxed in the related
core functions — concludes **no**: the family's bound roots in
`into_owned_keep_layout`, whose borrowed branch is a *buffer-level* `C::clone`
(`DataCloneAPI for DataRef/DataMut/DataArc` is gated on `C: Clone`); a
bound-free replacement would have to re-gather, breaking the "the visible
layout is never re-gathered" contract and leaving buffer holes
uninitialized (UB-prone under `assume_init`). Recommendation: keep the core
ownership API as-is (zero semantic change); the local gather sidesteps the
bound where we need it.
5. `rstsr-cuda`: add the `rstsr-linalg-traits` dependency (needed from
   phase 5; adding it here keeps PR 2 purely additive) — or defer to PR 2.

Verification: `cargo test -p rstsr-core`; `cargo test -p rstsr-linalg-traits`;
`cargo check` for all five BLAS devices, `rstsr-blas-traits` and
`rstsr-linalg-traits` with `--all-targets` (linalg-traits `+faer`), facade
with `linalg`; OpenBLAS `lapacke` `tests_linalg_func` 403/403; MKL
`lu_factor/cholesky` spot tests if the oneAPI env is set up; clippy
`-D warnings`; `cargo doc` clean.

## 5. Phase 2 — machine layers (rstsr, PR 2 starts here; branch `261203/cuda-linalg-w1` off PR 1)

### 5.1 `cublas_wrap/` — behaviour-neutral refactor (D17)

| file | content | from |
|---|---|---|
| `cublas_wrap/mod.rs` | `pub(crate)` re-exports; module doc | new |
| `cublas_wrap/handle.rs` | `CublasHandle` (per-stream handle + lock, lazy create, `SetStream`) | moved from `stream.rs:32–…`; `stream.rs` keeps the slot and re-exports |
| `cublas_wrap/scalar.rs` | trimmed `CublasScalar: CudaDType` (type facts only: the `cublasX…` pointer type, the atom type, `cudaDataType_t`) | `matmul/drivers/cublas.rs:33–97` trimmed |
| `cublas_wrap/math.rs` | `MathMode`, `MathMode::cublas()`, `with_math_mode(blas, mode, f)` (set inside the lock, restore before unlock) | `cublas.rs:232–400` moved |
| `cublas_wrap/error.rs` | `cublasStatus → Error` (`check(status, Stage…)`), `is_available()` | new; `status_verdict` (→ matmul `Verdict`) stays in matmul |
| `matmul/drivers/cublas.rs` | unchanged GEMM chain; `impl_cublas_scalar!` becomes `impl_cublas_gemm_scalar!` for `trait CublasGemmScalar: CublasScalar { gemm_v2, gemm_strided, syrk_v2, … }`; `Ask`/`ask_*`/`launch`/`prepare`/`with_gemm_call`/`run`/`typed` untouched | edited in place |

Verification: `cargo test -p rstsr-cuda` (hardware tests incl.
`entry_develop/test_cutensor_wrap.rs`); the matmul bench spot check
(`gemm` 1024²/4096², f32 pedantic / f32 TF32 / f64, locked clocks, 100
reps, median) identical within noise before/after; `--features
launch_trace` output for one `gemm` identical; clippy and the no-nvcc
build.

### 5.2 `cusolver_wrap/` — new (D15, D16)

| file | content |
|---|---|
| `cusolver_wrap/mod.rs` | public module (`pub mod cusolver_wrap;` in `lib.rs`, like `cutensor_wrap`), module doc |
| `cusolver_wrap/handle.rs` | `CusolverHandle` per `CudaStreamObj` (OnceLock slot like `CublasHandle`), lazy `cusolverDnCreate` + `SetStream`, `with_handle(f)` with **no lock** (thread-safe library; the stream serializes its users — documented), `is_available()` |
| `cusolver_wrap/error.rs` | `cusolverStatus → Error` ("nothing was enqueued"), `check(Stage…)` mirroring `cutensor_wrap/error.rs` |
| `cusolver_wrap/math.rs` | `MathMode { Default }` for wave 1 (`CUSOLVER_DEFAULT_MATH` exists in every cudarc cfg); `with_math_mode` set/restore like cuBLAS |
| `cusolver_wrap/workspace.rs` | `WorkspaceCache`: `(routine, dtype, n, math_mode) → bytes` per stream, `Mutex<HashMap>`; `Workspace` = `CudaBuffer<u8>` (driver-pool allocation, 256 B aligned) grown on demand, per call (D16) |
| `cusolver_wrap/doc.md` | the API map, thread-safety statement, the "no cudaMalloc inside" fact |

Tests: handle creation on default and custom streams; `is_available()`
skip; math-mode round trip; workspace cache hit/miss.


### 5.3 Phase-2 outcome (2026-12-04)

Implemented as one combined commit (the per-stream `stream.rs` changes serve
both layers, so splitting would leave non-compiling intermediate trees).
Structure: `cublas_wrap/{mod,handle,scalar,math,error}.rs` (the `CublasHandle`
moved out of `stream.rs`, which keeps the slots; the trimmed `CublasScalar`
carries only the FFI atom type; `MathMode` + `with_math_mode` moved;
`matmul/drivers/cublas.rs` keeps the whole GEMM chain over the new
`CublasGemmScalar: CublasScalar`, consumed also by `syrk.rs`) and
`cusolver_wrap/{mod,handle,error,math,workspace,doc.md}` (per-stream
`CusolverHandle` slot with the same `catch_unwind` probe discipline as cuBLAS,
`Drop` destroys, documented-thread-safe so no lock; `WorkspaceCache` keyed by
`(routine, dtype_size, n, math_mode)`; `MathMode::Default` only, per D26/P8;
cudarc gains the `cusolver` feature). Tests:
`tests/entry_develop/test_cusolver_wrap.rs` (handle per stream + independence,
math-mode round trip, cache hit/miss — hardware-gated).

Verification: `cargo check` + clippy clean; `tests/entry_develop` **200/200**
on hardware; behaviour-neutrality spot check (`rt::matmul`, 20-rep average,
no clock locking — first after-run was a warm-up outlier):

| case | before (ms) | after (ms, runs 1/2) |
|---|---|---|
| f64 1024³ | 6.748 | 6.755 / 6.754 |
| f64 4096³ | 411.9 | 417.6 / 410.4 |
| f32 4096³ | 9.304 | 9.319 / 9.311 |
| f64 100³ | 0.030 | 0.029 / 0.030 |

## 6. Phase 3 — linalg infrastructure (`rstsr-cuda/src/linalg/`)

> **Superseded in part (owner, 2026-12-04 — §6.2):** the `args.rs`
> (`derive_*`, `TrsmArgs`/`PotrfArgs`) and `pack.rs` bullets below were
> not built. The owner's direction: one file per function, a
> line-for-line translation of the CPU builders. Kept as written for the
> record.

- `linalg/mod.rs` — import/re-export only; `outer.rs`, `cross.rs` moved
  from `linalg.rs` (`git mv`); `doc.md` with the derivation table and the
  memory accounting (DISCUSSION §3.3 copied here as the crate's own
  reference).
- `linalg/args.rs` — pure derivation, no device:
  `derive_trsm(a: &Layout<Ix2>, trans, side, uplo, diag, b: &Layout<Ix2>, order) -> Result<TrsmArgs>`
  where `TrsmArgs { op, uplo_call, side_call, diag_call, m, n, lda, ldb, flip_roles: bool, conj_rewrite: bool }`;
  `derive_potrf(a: &Layout<Ix2>, uplo, order) -> Result<PotrfArgs { uplo_call, n, lda }>`;
  `needs_pack(layout, order) -> bool` (general class); the i32 checks
  (`InvalidValue` on `dim > i32::MAX`, ld floor at 1). **Unit tests = every
  row of the DISCUSSION §3.3 table** (f-contig, f-padded, c-contig,
  c-padded, transposed view, non-contiguous × orders × `trans`/`uplo`).
- `linalg/pack.rs` — `WorkBuffer<T>` (one slice, allocated on first need,
  reused across slices on the same stream — D8); `pack_in(buf, src, order)`
  / `unpack_out(buf, dst)` through the device's `assign_arbitary_uninit`
  (one gather launch each; the specialized coalesced transpose kernel is a
  later optimization, noted in `doc.md`).
- `linalg/info.rs` — `InfoSlots` (per-call `CudaBuffer<i32>`, `batch`
  long), `PoisonSlot` (per stream, 4×`i32`: `{poisoned, routine, slice,
  info}`, zeroed at creation), the fused kernel launch
  `poison_and_mark(info, batch, out_slice_ptr, slice_elems, rule, slot,
  routine_id)` (NaN-fill a failed slice and `atomicExch` the slot with the
  *first* failure: unconditional write when `slot.poisoned == 0`), the
  `InfoRule::{AnyNonzero, NegativeOnly}` enum, and the flag path
  `check_info_f(device)` (D13). Kernel source in `kernels/linalg_poison.cuh`
  following the existing kernel pattern (build + kernel-key hash).
- `linalg/poison.rs` — `LinalgRoutine` (enum, one per info-bearing entry),
  `LinalgPoison { routine, slice, info }`, `poisoned_f(&DeviceCuda) ->
  Result<Option<LinalgPoison>>`, `poisoned(&DeviceCuda) ->
  Option<LinalgPoison>` (read the slot — the only sync — then clear).
- `kernels/tri.rs` — `impl<T> DeviceCreationTriAPI<T> for DeviceCuda`
  (`tril_impl`/`triu_impl` over `raw` + `Layout<D>` + `k: isize`): one
  launch, grid = (lines × batch); a block zeroes its line's contiguous run
  when the matrix has a unit stride along the other axis (row-major:
  `tril` zeroes `cols > i + k` of row `i`; column-major: per column),
  skipped when empty; neither-unit-stride views → sparse per-element
  writes of the zeroed elements; no reads (D25). Tests: 6 layout cases ×
  `k ∈ {−n, −1, 0, 1, n}` × 4 dtypes, stacks.
- `flags.rs` — `CudaRuntimeFlags::linalg_check_info: bool` (default
  `false`) + the builder method.
- `Cargo.toml` — features: `linalg = ["dep:rstsr-linalg-traits"]`
  (optional, like `cutensor`), `faer` already present; feature `alloc_trace`
  (the counter witness, D27).

### 6.1 Phase-3a outcome (2026-12-04): the `tril`/`triu` kernels

`kernels/tri.rs` implements D25 as designed. The **line form** (one matrix
axis unit-strided): the zeroed part of every line is one contiguous run —
`tril` zeroes the tail `[l+k+1, n)` of row `l` under a column-unit stride and
the head `[0, l-k)` of column `l` under a row-unit stride (`triu` mirrors) —
one block per line of the whole stack in a **single launch over all slices**
(the per-slice offsets ride in a tiny `KernelScratch` upload), threads
striding the run coalesced. The **generic floor** (neither axis
unit-strided): the rank-generic zero-only walk, one thread per element, the
predicate from the logical `(i, j)` — zero-only writes, no reads. Both
zero-only paths take the zero as bytes (all-zero = the zero of every supported
dtype). The implementation is a direct translation of `tril_cpu_serial`/
`triu_cpu_serial` (split at −2, same clamp semantics via in-kernel
saturations). `DeviceCreationTriAPI` is implemented for `DeviceCuda`
(`KernelScratch` became `pub(crate)` for the offsets upload).

Tests (`tests/entry_develop/test_tri.rs`, hardware): both matrix orders ×
`k ∈ {-2, 0, 3}` × tril/triu for the line form, the doubly-strided generic
floor, the reversed (transposed) operand, c64, and a stacked operand — all
against the CPU oracle. Suite **202/202**; clippy clean. A light micro-benchmark (temporary harness, deleted; matrix ≤ 2000, f64,
k = 0, no clock locking) expressed as effective **write bandwidth** (exact
zeroed set n(n-1)/2 x 8 B): column-line form 941 GB/s at n = 2000 (above the
~670 GB/s GDDR7 spec - the fresh memset leaves the write set L2-resident, so
this is a lower bound on DRAM-side exposure), row-line form 761 GB/s — the
reproducible ~1.5x C/F gap quantifies the tail-form loop-bounds waste
(compare-only iterations on empty-run rows), the one kernel-side
deficiency, queued for phase-3b polish. Batched 64x256^2: ~380-400 GB/s
(mild short-run occupancy effect; earlier "49 GB/s" in the session log was
an arithmetic slip - per-slice instead of stack bytes). Generic floor
>= 52 GB/s at 2000 (lower bound, entry-form measurement). n <= 256 is
launch-bound (~6 us). For the wave-1 consumer (other-triangle zeroing
beside potrf: 0.02 ms vs 4.5-90 ms) the kernel is noise, as designed.

Phase 3b continued in §6.2 — not with `args`/`pack`, by the owner's
direction of 2026-12-04. (The row-line loop-bounds fix above is in
`patches/0006`.)

### 6.2 Phase-3b outcome (2026-12-04): the builder twins

> **Partly superseded by the owner's review round 1 (§6.3):** the file
> layout, the `LinalgRoutine` enum, the macro-generated scalar impls and the
> decision numbers in code comments changed. The findings below stand.

**Direction change (owner, 2026-12-04, decisive — verbatim in
`DECISIONS.md` D34–D38).** The first 3b cut invented `TrsmArgs`/
`PotrfArgs`, `OpCall/UpLoCall/…` enums, `derive_*` functions and a
software-oracle test. Rejected: reuse the existing flags; one file per
function; translate the CPU builders mechanically ("OpenBLAS do not have
such struct"). `args.rs`, `pack.rs` and the separate driver tier (§7) are
gone; D15 (the conj-on-`b` rewrite) stays deferred, for literal parity.

**What is in the tree** (`patches/0006`, 20 files, base `7898d41`):

| file | content |
|---|---|
| `linalg/trsm.rs` | `TRSM_`, a twin of `blas3/trsm.rs`: same fields, same `run()` / `internal_run()`; `CublasTrsmScalar` (4 dtypes) → `cublas<t>trsm_v2` under `with_math_mode(Pedantic)` (D26); a `flip_trans` twin (same arms); aliases `TRSM/STRSM/DTRSM/CTRSM/ZTRSM` |
| `linalg/potrf.rs` | `POTRF_`, a twin of `lapack_solve/potrf.rs`: `CusolverPotrfScalar` → `cusolverDn<t>potrf[_bufferSize]`; workspace size cached per (routine, dtype, n, math mode), the buffer per call; aliases |
| `linalg/info.rs`, `linalg/poison.rs`, `kernels/poison.rs` | D12/D13 as designed: one `i32` per call, the fused NaN-poison-and-mark kernel right after the driver, a per-stream `PoisonSlot` (lazy `OnceLock`), `poisoned_f` (the only sync), the `linalg_check_info` read-back |
| `linalg/util.rs` | `check_i32` (refused, never clamped), `nan_words` |
| `dtype.rs`, `prelude_dev.rs` | `CudaBlasFloat`, the `BlasFloat` analogue |
| `linalg/doc.md` | the twin design: substitution table, layout and memory contracts |
| `linalg/outer.rs`, `linalg/cross.rs` | the expression impls, moved from `linalg.rs` |

The substitutions, and the only ones: the driver call (blocking →
enqueued), `map_lapack_info` → the info contract, `BlasFloat` →
`CudaBlasFloat`, `blas_int` → checked `i32`. The builders are per matrix
as on the CPU; the stack loop belongs to the entry (phase 5).

**A twin, not a shared builder.** `BlasDriverBaseAPI<T>` pins
`Raw = Vec<T>` (D1 stands: no narrowing), so `DeviceCuda` cannot
implement the driver traits; the twin duplicates the builder body only
and calls the same device-generic helpers (`get_output_order`,
`overwritable_convert[_with_order]`, `testify_ld`, `change_prefer`).

**Defects found on the way — all in the translation, all by checking
against the source rather than against my notes of it:**

1. the row arm of `TRSM_::run` had lost the CPU's conditional flip
   `uplo = if transa_new != transa { uplo.flip() } else { uplo }` (my
   summary of the CPU code omitted it). Symptom: with a column-major `a`
   and a row-major `b` the library read the empty triangle — 8 of 16
   cells wrong, the other 8 right.
2. the poison bridge passed `routine as i32` (the enum discriminant, 0)
   where `from_id` decodes `id()` (`Potrf` = 1): the poison record was
   unreadable. First exercised end to end by the new contract test.
3. an assert message inverted ("should be None"), and `get_output_order`'s
   argument sat in `by_first` instead of the CPU's `by_all` (equivalent
   for one tuple; restored verbatim).

The check that finds these in a minute: a normalized `diff` of the two
bodies (strip blank lines, comments and leading whitespace; map
`DeviceCuda` → `B`), for `flip_trans` and each `internal_run`.

**The test oracle was wrong four times before the code was** (a residual
hand-indexed against row-major data uploaded column-major; a reference
reading the triangle `trsm` ignores; operator precedence in the
column-major index). The settled form
(`tests/entry_develop/test_linalg_builders.rs`) is a **construction
oracle**: pick a lower, well-conditioned `A` and the solution `X`, form
`B = op(A)·X` or `X·op(A)` on the host, upload storage-order-aware,
compare `X`; `potrf` by reconstruction.

| test | covers |
|---|---|
| `trsm_solves_both_orders_and_sides` | 2 orders of `a` × 2 of `b` × `trans` × `side` (16 cells), f64 |
| `trsm_conj_trans_complex_both_orders` | `ConjTrans`, c64, both orders (the materialized `conj(Aᵀ)` arm) |
| `potrf_reconstructs_both_orders_and_triangles` | `L·Lᵀ` / `Uᵀ·U` in the factored triangle, f64 |
| `potrf_f32_and_complex` | f32; c64, Hermitian |
| `potrf_info_contract_poison_then_check` | non-PD → NaN-filled result, `poisoned_f` = (`Potrf`, 0, `info > 0`), the query clears; `linalg_check_info` → `InvalidValue`, slot left clean |
| `builders_write_back_mutable_inputs` | mutable inputs: in place in the branch order, a work buffer written back otherwise |
| `builders_own_what_the_cpu_result_owns` (`alloc_trace`) | the result owns 0 buffers for a zero-copy cell, 1 for a clone cell |

The CPU builder on the same oracle (`DeviceOpenBLAS`, a temporary probe,
deleted): **16/16** — including `side = Right`, which
`rt::solve_triangular` never reaches on the CPU (it has no `side`
argument). Suite **170/170** lib + **208/208** `entry_develop`; the
`alloc_trace` build 7/7; rustfmt clean; clippy clean on `--all-targets`
and with `--features alloc_trace`.

**Allocation facts (D27).** `CudaBuffer` is cudarc's stream-ordered
allocation (`cuMemAllocAsync`), so the per-call drop of the workspace,
the info slot and the poison kernel's scratch is a `cuMemFreeAsync` on
the same stream: deferred, non-blocking, safe with kernels in flight —
no sync is hidden in a builder call. The witness is a *live-buffer*
count: read it with the result alive, after one warm-up call (the first
poison-mode call on a stream creates its `PoisonSlot`).

**Per-call host cost (new probe, PROBES P9).** One `POTRF` builder call
on a small matrix costs **≈ 55 µs of host time** (n = 16: 54.7 µs, n = 64:
56.6 µs; enqueue-only ≈ incl. sync, i.e. host-bound): three
stream-ordered alloc/free pairs, three launches besides the driver, a
source hash per poison launch. A phase-5 entry that calls the builder
per slice inherits this as its per-slice floor. **Open — §13 O2.**

### 6.3 Review round 1 (owner, 2026-12-04 evening) — what changed

The owner reviewed `patches/0006`. Verbatim points in `DECISIONS.md`
(D39–D43); the resulting tree is `patches/0007` (base `7898d41`, 31 files).

| point | change |
|---|---|
| `LinalgRoutine` enum is a bad idea (it will grow) | gone. A builder passes its **name** and its **rule** — `InfoRule::AnyNonzero`, `"Lapack POTRF"` (the same string the CPU passes to `map_lapack_info`). The poison slot stores a small integer assigned on first use; `LinalgPoison.routine: &'static str` is the name back |
| bound on the scalar vs on the device — the owner's question | kept the scalar bound; the driver methods now mirror the CPU's `driver_*` signatures (flags and `usize` in, one call out): `T::trsm(&blas, side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)?`. The enum mapping, the `i32` checks, the handle lock and the math mode moved into the impl. **`TRSM_::run` now diffs identical to the CPU; `internal_run` differs by the driver line only** |
| organize like BLAS now, not later | `linalg/blas3/trsm.rs`, `linalg/lapack_solve/potrf.rs` — the CPU crate's directory names; `blas3/mod.rs`, `lapack_solve/mod.rs` |
| prefer `duplicate_item` | the scalar impls are `#[duplicate_item]` tables with bare identifiers (`[cublasDtrsm_v2]`, `[cuDoubleComplex]`), like `driver_impl/cblas`. One gotcha, two symptoms: the placeholder `Atom` also rewrote the associated type's own name — `type Atom = Atom;` became `type f32 = f32;` (E0437) on the real rows and `type cudarc::…::cuFloatComplex = …` ("invalid path separator in function definition") on the complex rows. A first diagnosis blamed the paths; a probe on `duplicate` 2.0.1 shows paths in groups work in every form. Bare identifiers kept as the CPU's style |
| `map_err` too verbose | `i32::try_from(n)?` — `Error: From<TryFromIntError>` exists; `check_i32` deleted |
| `flip_trans` duplicate | the twin moved to `linalg/util.rs` with the CPU's own `T: Clone` bound; using the CPU one needs a core move → **O3** (open) |
| no decision numbers in rstsr code | scrubbed the whole crate, phase-2 files included (`D12`, `D13`, `D27`, "wave-1 phase 4", "probe P8", "grill"). Stale `#[allow(dead_code)]` reasons went with them; the never-used `cublas_wrap::error::is_available` was deleted |

Also new: `cublas_wrap/flags.rs` and `cusolver_wrap/flags.rs` — the twin of
`cblas_flags.rs` as free functions (`From` impls are impossible: both the
flag and the cudarc enum are foreign to the crate; the two libraries'
`cublasFillMode_t` are distinct types in cudarc).

Verification (hardware): `TRSM_::run` **identical** to the CPU by a
normalized diff; `flip_trans` identical; the two `internal_run`s differ by
the driver line. rustfmt clean; clippy clean on `--all-targets` and with
`--features alloc_trace`; suite **170/170** lib + **208/208**
`entry_develop`; `alloc_trace` builders 7/7.

**Follow-up (the owner's go, 2026-12-04 night):** the `flip_trans` point
ended in a move to `rstsr-core`, not a relocated twin — `patches/0008`
(§13, O3 closed). `patches/0007` was regenerated without the twin.

> *Corrected 2026-12-05 (phase 8):* "the conj-on-`b` rewrite stays
> deferred" was imprecise. The CPU `ref_impl_blas::trsm_in_place` — which
> `cho_solve` uses — already runs an off-order `ConjTrans` step as conj `y`,
> `Trans`, conj `y`; the CUDA twin (`linalg/ref_impl_blas.rs`) inherits it,
> so through the entry the rewrite is **in**. What matches the CPU builder
> is a *direct* `ConjTrans` call of `TRSM_`: it materializes `conj(Aᵀ)`.

## 7. Phase 4 — drivers (`linalg/drivers/`)

> **Superseded 2026-12-04 (§6.2):** the drivers are the builder twins
> `linalg/{trsm,potrf}.rs`; the `TrsmArgs`/`PotrfArgs` parameters and the
> entry-performed ConjTrans rewrite were not built. Kept for the record.

- `drivers/mod.rs` — `pub(crate) use`, the shared `testify_ld` (from
  `rstsr_linalg_traits::stack`), the i32 guard helper.
- `drivers/trsm.rs` (cuBLAS side) — `trait CublasLinalgScalar: CublasScalar
  { trsm_v2 }` + `impl` for the four dtypes;
  `pub(crate) fn trsm<T: CublasLinalgScalar>(blas: &CublasHandle, args:
  &TrsmArgs, a: (&CudaBuffer<T>, &Layout<Ix2>), b: (&mut CudaBuffer<T>,
  &Layout<Ix2>)) -> Result<()>`: asserts (ColMajor-derived args, unit
  strides, `ld ≥ 1`, dims ≤ `i32::MAX`), pointers with folded offsets,
  `alpha = 1`; `with_math_mode(blas, MathMode::Pedantic, |h|
  cublasXtrsm_v2(...))` (D26); the ConjTrans rewrite performed by the
  *caller* (entry) as two in-place `conj` launches on `b` (an in-place
  unary kernel added to `kernels/elementwise.rs` if none exists).
- `drivers/potrf.rs` (cuSOLVER side) — `trait CusolverScalar` (`potrf`,
  `potrf_bufferSize` fns); `pub(crate) fn potrf<T: CusolverScalar>(handle:
  &CusolverHandle, args: &PotrfArgs, a: (&mut CudaBuffer<T>, &Layout<Ix2>),
  info: &InfoSlots, slot: usize) -> Result<()>`: asserts as above,
  workspace size from the cache (`Xpotrf_bufferSize`, host-only),
  `Workspace` grown if needed, `cusolverDnXpotrf(COL_MAJOR, uplo_call, n,
  ptr, lda, ws.ptr, &ws_size, info.ptr_at(slot))`, then the fused poison
  kernel is enqueued by the entry after the stack loop (one launch per
  call, D12).
- Driver-level tests (hardware): `trsm`/`potrf` on hand matrices for
  every layout case in the table; the i32 guard unit-tested through
  `derive_*`.

## 8. Phase 5 — entries (`linalg/*.rs`)

Each entry file mirrors its `rstsr-linalg-traits/src/blas_impl/<entry>.rs`
twin (same tuple tables for `DeviceCuda`, same body translated):
`overwritable_convert[_with_order]` → `StackLayout` → `solve_stack_f` /
per-slice loop → driver → (info-bearing) one poison launch → (flag) check.

- `solve_triangular.rs` — tables `(Tr, FlagTrans, FlagSide, FlagUpLo,
  FlagDiag)` forms as on the BLAS devices; `get_output_order` vote by `b`;
  `flip_trans`-free: the derivation takes `trans` and layouts directly
  (the role-swap and the ConjTrans rewrite live in `args.rs`/the driver
  call); no info, no poison (D14).
- `cholesky.rs` — `cho_factor` then `tril`/`triu` zeroing of the other
  triangle (in the output's layout); default triangle by device order.
- `cho_factor.rs` — `potrf` per slice; the other triangle **kept** for a
  consumed input (D2); info rule `AnyNonzero`.
- `cho_solve.rs` — two `trsm` per slice with the rewrite (`conj b` →
  `Trans`/`NoTrans` per the derivation → `conj b`), `b` in place or fresh
  as on the BLAS devices (the nested argument forms).
- `poisoned()` wiring — `rstsr_cuda::prelude` gains `pub mod linalg {
  poisoned, poisoned_f, LinalgPoison, LinalgRoutine }`; the facade's
  `rt::cuda` (= `rstsr_cuda::prelude`) then exposes `rt::cuda::linalg::*`.
- `lib.rs` — crate doc: the CUDA linalg surface, the declared gaps
  (`eig`, `eigvals`, `schur`, matrix functions, `lstsq` — "no non-symmetric
  eigensolver / Schur / GELSD in cuSOLVER; different routes or not
  implemented, deferred" D22), the no-sync rule, the poison policy.

## 9. Phase 6 — tests (`rstsr-cuda/tests/`)

Harness: `tests/linalg_cuda/{mod,test_utils,cholesky,solve_triangular,cho_factor,cho_solve,tril_triu,poison}.rs`
included by `tests_linalg_cuda.rs` (the `tests_linalg_func` naming
precedent); `fn device() -> Option<DeviceCuda>` skips silently when
`registry::is_available()` is false (crate convention). Oracles: (1)
`DeviceFaer` through the `faer` feature (CPU↔CUDA conversion); (2) SciPy
fingerprints f64/c64 at n = 256 generated by a Python script kept next to
the data (`tests/test_utils/fingerprint/`, hex-bit text), tolerances
stated per test; (3) algebraic identities (`L Lᴴ = A`, `L x = b`).

The list (D21, D27), each over f32/f64/c32/c64 unless noted:

1. **Layout matrix**: f-contig, f-padded (`ld > n`), c-contig, c-padded,
   transposed view, non-contiguous (sliced) × `n ∈ {1, 2, 3, 5, 6, 64}` ×
   orders of the device (RowMajor, ColMajor) × default/explicit triangle.
2. **In-place identity**: for `Mut` cells the device pointer of the result
   equals the input's (`std::ptr::eq` on `raw().as_ptr()`), and the input
   buffer holds the result.
3. **Allocation witness** (`--features alloc_trace`): counter delta 0 for
   the zero-copy cells of `trsm`; `potrf` zero-copy cells: exactly the
   workspace (first call per size) + the info array; +1 for each pack/clone
   cell; no allocation for `poisoned()` reads beyond the 16-byte staging.
4. **Zero size** (n = 0, batch 0): library never called (counter 0).
5. **Non-PD**: `cholesky`/`cho_factor` → NaN slice (`!is_finite().all()`),
   `poisoned()` → `Some { routine, slice, info }` then `None`; under the
   flag → `Err(InvalidValue … not positive definite)`; a batch with one
   failing slice poisons only that slice and reports its index.
6. **Off-order mutable write-back**: `ToBeCloned` cell result equals the
   fresh result, and the original strided buffer is updated.
7. **Column-major device**: default triangle Upper, outputs F-order.
8. **`tril`/`triu`**: as in §6.
9. **i32 refusal**: unit tests on `derive_*` with synthetic huge layouts
   (no allocation) → `InvalidValue`.
10. **Fingerprints**: n = 256 f64/c64 for the four entries, tolerance
    `1e-12` (f64) / `1e-12` (c64 abs+rel), against SciPy values.
11. **Math-mode pin**: with `allow_tf32`-equivalent flags set for matmul,
    `solve_triangular` f32 residual stays ~1e-7 (the `COMPUTE-MODES.md`
    number) — guards D26.
12. **Stacks**: batch shapes with broadcast `a`, vector `b` (`(M,)`).

CI: hardware tests skip silently; the pure parts (`args.rs` table,
`derive_*` guards, `PoisonSlot` bookkeeping on host) run everywhere.

### 9.1 Phase-5/6 outcome (2026-12-05): the entries and the shared body

> §8 and §9 above are the plan as written. What landed differs in the test
> harness — the owner's word of 2026-12-05: the shared conformance body, not
> the hand-written suite — and in a few placements. Committed 2026-12-05
> on the owner's instruction as `23884dc..5959ea7` on `ee0fdb4` (§12); the
> range is `patches/0009`.

**Entries (plan rows 10 and 12).** `rstsr-cuda/src/linalg/func_impl/{cholesky,
cho_factor,cho_solve,solve_triangular}.rs`: line-for-line twins of
`rstsr-linalg-traits/src/blas_impl/<entry>.rs` for `DeviceCuda` (the
`CholeskyAPI<DeviceCuda>` impls and the like, so `rt::linalg::*` takes CUDA
tensors), over `linalg/ref_impl_blas.rs`, the twin of
`rstsr_linalg_traits::ref_impl_blas` for these four functions. Where the
landing differs from §8 as written:

- **Location**: `linalg/func_impl/<entry>.rs` with `linalg/ref_impl_blas.rs`
  beside it (the owner, 2026-12-05: "Rename to func_impl" — D49; the first
  cut had the CPU directory name `blas_impl/`; the function names stay the
  CPU's `blas_impl_*_f`).
- **The stack index**: the shared `rstsr_linalg_traits::stack` helpers take a
  closure per slice and know nothing of the entry, so each slice's call runs
  inside `poison::with_slice_index(i, ..)`. That is a thread-local (restored
  on drop); the poison kernel's `slice_base` argument and the check path read
  it on the host at launch, so a failure in a stack is reported by its index
  in the stack.
- **`poisoned`**: exported through `rstsr_cuda::prelude::{rstsr_funcs,
  rstsr_structs}`, which the facade forwards as `rt::cuda::poisoned_f`. There
  is no `rt::cuda::linalg` module (§8's bullet): the facade re-exports
  exactly those three namespaces.
- **The dependency**: `rstsr-linalg-traits` is an unconditional dependency of
  `rstsr-cuda` (the API traits live there). It is pure — its
  `rstsr-blas-traits` edge pulls no BLAS library — so no feature changes.

**Tests (plan row 11).** Two targets; CI compiles both and does not run them
(no GPU runner), as for the rest of the hardware suite.

- `entry_linalg_cuda` — the shared body
  `rstsr-blas-traits/src/blas_tests_impl/linalg_func`: 35 tests (f64 21:
  `cho_factor` 6, `cholesky` 4, `cho_solve` 8, `solve_triangular` 3; c64 14:
  5 / 1 / 7 / 1), every fingerprint as on the CPU, 4.4 s. Three files are
  symlinks; five are copies adapted where the body uses host-only idioms or
  entries CUDA does not implement (the table is in
  `rstsr-cuda/tests/README.md`).
- `entry_develop::test_linalg_entries` — the CUDA-specific contracts: the
  first failed slice of a stack by its index under both device orders, the
  NaN fill in the factored triangle only, the `linalg_check_info` error naming
  the slice, the silence of the solve entries on a singular factor, `f32` and
  `c32` (residual 1e-5; the shared body is f64/c64), and the ownership
  witness under `alloc_trace` (0 for a consumed input, 1 for a read-only one
  — the CPU's cells).

**What the shared body found** (diagnosis in [`PROBES.md`](PROBES.md) P10;
all fixed in the same tree):

| finding | symptom | fix |
|---|---|---|
| the `potrf` workspace cache key lacked the triangle (3b) | `cholesky((a, Upper))` after `cholesky(a)` at one `n`: `CUSOLVER_STATUS_INTERNAL_ERROR`; the lower and the upper blocked path need different workspaces | `WorkspaceKey.lower` |
| `block_run` tested the stride of size-1 axes | `max_f()` on a `[n, 1]` matmul result (strides `[1, 1]`) refused as "not one contiguous block" | size-1 axes are left out of the walk |
| `tril`/`triu` summed `k` in `long long` (3a) | core `test_extreme_k` failed at `k = isize::MIN`/`MAX` | `k` clamped to `[-n, n]` on the host — the CPU's saturating semantics |
| the `docs` build was broken since 3b (risk R3) | `cargo check -p rstsr-cuda --features docs`: `cusolverMathMode_t` is not bound at the 12.6 pin | the two mode functions gated by `cublas_math_mode` |
| the check path named the per-call slot | `cho_factor_f` on a stack said "failed at slice 0" whichever slice failed | `check_info_f` adds the stack index |

With the `tril`/`triu` fix the core file `creation/test_tril_triu` passes on
CUDA (6/6) and is listed in `entry_row_cuda` (now 249 tests); its README
row moved from the exclusions to the enabled subset.

Verification on the RTX 5070 (CUDA 13.2, nightly): `--lib` 170,
`entry_row_cuda` 249, `entry_develop` 213, `entry_linalg_cuda` 35, the
linalg filter under `alloc_trace` 12; clippy `--all-targets -- -D warnings`
and `cargo fmt --check` clean; `cargo check --features docs` clean; stable
`cargo check --all-targets` clean; facade `--features "backtrace row_major
cuda linalg" --no-default-features --lib` 2 passed.

Not measured: the `trsm` entry profile (risk in §13, O2) — the first
sufficient number for phase 5 was the conformance body passing.

## 10. Phase 7 — benchmarks (this directory, `bench/`)

Criterion crate depending on the W1 branch by path; locked clocks; 20
warm-ups, 100 reps, median. Table for README (baseline = today's numbers):

| case | vs PyTorch/CuPy (same GPU) | vs CPU OpenBLAS (this laptop) |
|---|---|---|
| `potrf` f32/f64, n ∈ {256, 1024, 4096} | 4.46 / 70.8 ms @ 4096 | measured |
| `solve_triangular` f64, n = 4096, RHS ∈ {32, 4096} | 0.94 / 10.9 ms (f32) | measured |
| `cholesky` with the `tril` zeroing, c-contig input (zero-copy path) and non-contig input (clone path) | — | — |
| per-slice loop: 1000 × 64×64 `potrf` | P-extra | — |

### 10.1 Phase-7 outcome (2026-12-05): the numbers and what they say

Run of 2026-12-05 against rstsr `5959ea7`; harness, protocol and the full
tables: [`bench/README.md`](bench/README.md),
[`bench/results/run-2026-12-05/summary.md`](bench/results/run-2026-12-05/summary.md).
Criterion 100 samples (≥ 100 timed calls), medians; PyTorch 2.13.0+cu132 and
CuPy 14.1.1 with 20 + 100 calls; no clock lock (deprecated on this driver),
a software warm-up to 2790 MHz and a guard before every case. The CPU column
is the OpenBLAS device of the same build, 16 threads.

| case (the table of §10) | rstsr CUDA | PyTorch | CuPy | CPU OpenBLAS |
|---|---|---|---|---|
| `potrf` f32, n = 256 / 1024 / 4096 (in place) | 119 µs / 663 µs / 7.38 ms | 75 µs / 299 µs / 4.48 ms | 122 µs / 683 µs / 7.4 ms | 68.7 µs / 710 µs / 19.7 ms |
| `potrf` f64, 256 / 1024 / 4096 | 345 µs / 2.97 ms / 91.5 ms | 581 µs / 2.72 ms / 70.4 ms | 349 µs / 2.95 ms / 88.4 ms | 71.8 µs / 1.6 ms / 30.4 ms |
| `solve_triangular` f32, n = 4096, 32 / 4096 columns | 1.06 ms / 8.55 ms | 908 µs / 9.95 ms | 1.39 ms / 10.2 ms | 17.7 ms / 34.7 ms |
| `solve_triangular` f64, 32 / 4096 columns | 5.11 ms / 223 ms | 4.99 ms / 228 ms | 5.78 ms / 228 ms | 34.3 ms / 71.6 ms |
| `cholesky` f64 n = 4096: in place / from a view / off-order view | 91.7 / 92.1 / 92.2 ms | 70.4 ms | 88.4 ms | 34.8 ms |
| `cholesky` f32 n = 4096: in place / from a view / off-order view | 7.52 / 7.66 / 7.84 ms | 4.48 ms | 7.4 ms | 23.1 ms |
| loop, 1000 × 64 × 64 `potrf`, f32 / f64 | 33.1 ms / 77 ms | 322 µs / 1.01 ms | 400 µs / 1.27 ms | 6.6 ms / 9.43 ms |
| loop, 1000 × 16 × 16, f32 / f64 | 17.2 ms / 17.8 ms | 49 µs / 98 µs | 77 µs / 128 µs | 1.43 ms / 1.44 ms |
| roofline `matmul` n = 4096, f32 / f64 | 10.6 ms / 408 ms | 9.59 ms / 391 ms | 9.48 ms / 391 ms | 67 ms / 120 ms |

(PyTorch and CuPy allocate; their `cholesky` compares with the "from a view"
column. The baseline "4.46 / 70.8 ms @ 4096" of the table in §10 is the
*lower-triangle* call, see P11.)

**Findings.**

1. **Parity where cuBLAS does the work.** `matmul` and `solve_triangular`
   sit within ±10 % of PyTorch and CuPy (the f32 solve with 4096 columns is
   14 % quicker than PyTorch's). The entry adds nothing visible: the three
   `cholesky` input paths differ by < 0.5 % at n = 4096 (the pack copy of
   128 MB costs ≈ 0.4 ms of 92).
2. **`potrf` takes the slow triangle.** 1.3× (f64) to 1.7× (f32) behind
   PyTorch from n = 1024 up; CuPy, which also factors the upper triangle and
   transposes, is where we are. cuSOLVER's lower-triangle path is the quick
   one on this machine (P11: f32 4.46 vs 7.57 ms, f64 74.1 vs 93.1 ms at
   n = 4096, the same cuSOLVER 12.2.0 for PyTorch and us). The row-major
   device's default (`cholesky` → row-major lower triangle) is the
   column-major upper one, so the default takes the slow path; the
   column-major device's default (upper) does too. A wave-2 route: factor
   the quick triangle and transpose the factor into the requested one (one
   triangular transpose, ≈ 1 ms at n = 4096 f64) — for a symmetric input
   only, so not for `cho_factor` of a matrix whose other triangle is junk.
3. **The loop is host-bound for small matrices (closes the `trsm` question
   of O2 for `potrf`).** The entry costs the host 16 µs per 16 × 16 matrix
   and 22 µs per 64 × 64 one (P12: the enqueue time of a 16-matrix stack);
   at 64 × 64 the device adds 11 µs (f32) or 55 µs (f64, the blocked
   cuSOLVER kernel of P9c). PyTorch's batched `cholesky` needs 0.05–1 µs per
   matrix: 76–350× quicker than the loop, and quicker than the CPU device
   (1.4–9.4 µs per matrix). A batched `potrf` entry is the wave-2 item with
   the largest factor; a leaner per-slice host path (PLAN §13 (c)) would
   gain at most 16 µs of 17–33 µs per matrix at these sizes. *Tried the
   same evening on the owner's word (PROBES P13): the loop reaches the
   floor of the bare call — 6–69 µs of device time per matrix —, 68–130×
   behind the batched libraries; dropped by the owner (D50), the entries
   keep the CPU shape.*
4. **What the GPU is worth on this laptop.** f32: quicker than 16 OpenBLAS
   threads from n ≈ 1000 (`cholesky` 1.2× at 1024, 3.1× at 4096; triangular
   solves 4–17×); f64: only triangular solves with few right-hand sides
   (6.7× at 32 columns) — the GeForce FP64 rate is 1/64 of FP32, so the CPU
   wins f64 `potrf` (3×) and f64 matmul (3.4×). A data-center GPU with full
   FP64 turns the f64 column; it was not measured.

Not measured: the `trsm` entry loop (the method is P12's); c32/c64 (the
entries serve them; the factorization kernels are the complex ones of the
same library).

## 11. Phase 8 — docs, skill, ADR, PRs

- Crate docs: `linalg/doc.md` (derivation table, memory accounting, info
  policy), `cublas_wrap/doc.md`, `cusolver_wrap/doc.md`; `matmul/doc.md`
  updated for the moved layer.
- Skill `cuda-linalg-translation` (D-round-3-Q4): drafted at
  `skill-draft/cuda-linalg-translation/SKILL.md` here; landed in
  `rstsr-agents/skills/` (+ the README index line) **only with the
  owner's go-ahead** (rstsr-agents: no auto-commit).
- ADR-00xx "CUDA linalg tier: sharing boundary and memory discipline"
  (`rstsr-agents/adr/`), same go-ahead.
- PRs (from the fork remote `ajz34`, against `RESTGroup/rstsr`, titles
  and bodies per `pr-writeup`): **PR 1** `rstsr-core: bound-free
  contiguous-copy constructors; rstsr-blas-traits: drop Raw = Vec<T> from
  overwritable_convert` (phases 1); **PR 2** `rstsr-cuda: linalg wave 1 —
  solve_triangular, cholesky, cho_factor, cho_solve` (phases 2–7, stacked
  on PR 1). Opened only when the owner says so.

### 11.1 Phase-8 outcome (2026-12-05): committed; skill, ADR and PR texts drafted

Started on the owner's word ("You are going to proceed to phase 8.").

**Crate docs, audited against the code.** Two read-only audits (the cuBLAS
side: `matmul/doc.md`, `cublas_wrap/`; the cuSOLVER and linalg side:
`cusolver_wrap/doc.md`, `linalg/doc.md`, the module docs) and a
fact-check of the skill draft found stale, wrong or missing statements; all
are fixed in rstsr — committed as `164fa5d` / `3e87fc2` / `0026992`; patch
record [`patches/0011-phase8-docs-audit-fixes.diff`](patches/0011-phase8-docs-audit-fixes.diff),
17 files against `5959ea7`:

| what | where |
|---|---|
| new developer doc of the cuBLAS machine layer | `cublas_wrap/doc.md` (API map, facts) |
| `matmul/doc.md` names `cublas_wrap`; four statements corrected (the Lt probe is per ordinal, the symmetric form needs the classic driver, `is_available` does not panic, which function holds the lock) | `matmul/doc.md` |
| the workspace key's triangle, the math-mode cfg gate, the thread-safety reason, `fallback-dynamic-loading`, Hermitian notation, the `flags` row | `cusolver_wrap/doc.md` and five module docs |
| the memory accounting of one builder call (a table), the default `uplo`, the flag's error, `with_slice_index` in the two `potrf` entries only, where the API traits live, the `cho_solve` conjugated step | `linalg/doc.md` |
| the gap list's reason: cuSOLVER *does* bind a non-symmetric eigensolver (`Xgeev`); the gaps are scope, not absence | `lib.rs` |
| **bug**: `#[cfg(cutensor_bindings)]` sat on `pub mod cublas_wrap;` instead of `cutensor_wrap` (inserted there by phase 2; harmless at every supported pin) | `lib.rs` |
| **bug**: the `alloc_trace` witness did not count a deep-copied `CudaBuffer` (its `Drop` decremented): any clone inside a measured window made the delta drift by −1; counted now, with a test that is red without the fix | `buffer.rs`, `tests/entry_develop/test_device_basic.rs` |
| the `cusolver()` doc comment was attached to `linalg_poison()` | `stream.rs` |

Verified: lib 170, `entry_linalg_cuda` 35, `entry_develop` 213,
`entry_develop` under `alloc_trace` 216 (with the new test),
`entry_row_cuda` 249; clippy `--all-targets --all-features -D warnings`,
fmt, both CUDA pins' `cargo check --all-targets`, and rustdoc now without
a warning (the two `cublas_wrap` private-link warnings are gone).

**On the owner's remark (2026-12-05, 17:36): "the scalar trait" does not
handle the real/complex distinction yet (`eigh` and the like name `T::Real`),
and the FFI atom might live on `CudaBlasFloat` or an auxiliary trait rather
than on the routine traits.** Done as
[`patches/0012-scalar-traits-atom-and-real.diff`](patches/0012-scalar-traits-atom-and-real.diff)
— committed as `afcf88c` (on top of 0011; 10 files):

- `CudaBlasFloat` gains `num::complex::ComplexFloat`, so `T::Real` is
  nameable under the builders' one bound (the route `BlasFloat` takes).
- The FFI atom moves to the **library's** scalar trait: `CublasScalar::Atom`
  (existed; now `pub`, the supertrait of the public routine traits) and the
  new `CusolverScalar::Atom` (`cusolver_wrap/scalar.rs`). Not on
  `CudaBlasFloat`: cudarc declares the complex pair once per `sys` module
  (`cublas::sys::cuFloatComplex` and `cusolver::sys::cuComplex` are two
  types of one layout), so the atom is a fact of *(scalar, library)*.
- `CublasTrsmScalar` and `CusolverPotrfScalar` drop their own `type Atom`;
  their `duplicate_item` tables carry the routine names only and cast
  through `Self::Atom` — a routine file names no cudarc complex type.
- A pure unit test pins the atom's size to the scalar's.

Verified on top of 0011: lib 171, `entry_linalg_cuda` 35, `entry_develop`
213 (216 under `alloc_trace`), `entry_row_cuda` 249, facade; clippy, fmt,
the `docs` pin, rustdoc clean. The builder bodies are untouched (still the
CPU twins). The skill §3 is rewritten around the three kinds of traits.

**Skill** `cuda-linalg-translation`: drafted at
[`skill-draft/cuda-linalg-translation/SKILL.md`](skill-draft/cuda-linalg-translation/SKILL.md)
(336 lines, the shape of `lapacke-translation`), fact-checked statement by
statement against the code by a second agent; six wrong claims corrected
(the read-only Hermitian cell, the `ConjTrans` rewrite, the TF32 rationale,
"every cuBLAS call", the shared list, ...). **ADR** `adr-0013-cuda-linalg-tier.md`:
drafted at [`adr-draft/`](adr-draft/adr-0013-cuda-linalg-tier.md).
**PR titles and bodies** per `pr-writeup`: [`pr-draft/PR-1.md`](pr-draft/PR-1.md),
[`pr-draft/PR-2.md`](pr-draft/PR-2.md) (PR 2 gains the phase-8 commit).

**Committed on the owner's word** (18:14, "You can git commit this."), as
four commits on `261203/cuda-linalg-w1`: `164fa5d` the witness fix,
`3e87fc2` the cfg gate, `0026992` the docs, `afcf88c` the scalar traits;
rstsr clean at `afcf88c`. (Split without touching the working tree: the
four patches were cut from `git archive` exports in `/tmp` and applied
with `git apply --cached`; no stash.)

**Waiting on the owner**: (1) the go for `rstsr-agents` (no auto-commit
there): copy
`skill-draft/cuda-linalg-translation/SKILL.md` to
`skills/cuda-linalg-translation/SKILL.md`, add the README tree line
`├── cuda-linalg-translation/ #   translate/retrofit CUDA linalg builders + entries in rstsr-cuda (policy: ADR-0013)`
after the `lapacke-translation` line, and
`adr-draft/adr-0013-cuda-linalg-tier.md` to
`adr/adr-0013-cuda-linalg-tier.md`; (2) the go for the pushes and the
PRs. **Open, offered:** no test guards the `trsm`
pedantic-math pin (§9 item 11 — the pin exists; a ~40-line unit test would
set a TF32 mode on the handle and assert an f32 solve's residual).

### 11.2 Review round 2 (2026-12-05 evening): a defect fixed, a simplification proposed

On the owner's word (D51). Four read-only reviews of `678f4fd..afcf88c`
— the machine layers and PR 1, the linalg tier, the tests, the decisions;
nothing compiled or run by the reviewers — then every claim re-checked
here before it entered this section.

**Defect, fixed — [`patches/0013`](patches/0013-nan-fill-f32-c32.diff)
(uncommitted; PROBES P14).** The NaN fill of a failed slice did not hold
for f32 (no fill at all: the kernel built its value by an 8-byte store into
a 4-byte `float`) nor for c32 (one f64 NaN pattern). Fixed with a test that
is red without the fix. On top of `afcf88c`: lib 171, linalg conformance
35, `entry_develop` 214 (217 under `alloc_trace`), `entry_row_cuda` 249,
doctests 14; clippy, fmt, the `docs` pin, rustdoc clean.

**Proposal** (O4–O12 in DECISIONS; behaviour-neutral unless marked):

| recommended | what | size |
|---|---|---|
| **now** | O4: drop the cuSOLVER workspace-size cache and `MathMode` | −180 lines, −14 public items |
| **now** | O5: one-slot info policy (no batch axis, no offsets upload, plain D2H reads, one `report()` call in the twin) | −130 lines, −3 allocations per `potrf` |
| **now** | O9: cudarc's `DnHandle`; `GemmEx` through `with_math_mode` | −52 lines |
| **now** | O8: `cusolver_wrap` and the info internals `pub(crate)` | −15 public items |
| **now** | twin leftovers: `alpha_one` → the CPU's own `default = "T::one()"`, an unneeded `drop(b_view)`, `.cloned()` of a handle `Arc` | −12 lines |
| not instructed | the witness `Drop` under cfg and one `count()`; a `probe` helper; `Arc<PoisonSlot>` → `PoisonSlot` | −25 lines |
| not instructed | docs: six stale `catch_unwind` wrappers in `matmul/doc.md` (they contradict its own text), the `outer.rs` module doc, the crate `readme.md` gaps | — |
| **now** | tests: `require_cuda!` defined once (16 hand-rolled skips here, 8 older copies), `host_nd` once, fixture helpers in the builders test, a witness-cell macro | −250 lines |
| **own step** | O10: the five copied conformance files → symlinks (edits the shared body; needs a BLAS crate's suite run) | −2 000 lines |
| **decision** | O6 drop `InfoRule`; O7 drop `poisoned()`; O11 the `trsm` pin (test or drop); O12 CI for `alloc_trace`; PR 1: the two moved `overwritable_convert*` functions now sit in the `rstsr::prelude::*` root glob (on main they were `rt::blas`-only) | small |
| also found | coverage to add, not remove: `cho_solve` in the singular-factor silence test; the flag test under `ColMajor` too; `builders_write_back_mutable_inputs` never takes the work-buffer arm (its comment says it does); a strided-mutable cell would | +20 lines |

**Not worth doing** (the reviewers and the lead agree): unifying the two
`flags`/`check`/atom traits (cudarc declares the types once per library);
replacing the `tri` kernels by masked ops (more launches and a mask
allocation); removing the info-slot memset; a shared `default_uplo(order)`
(23 CPU sites, a main-branch refactor); PR 1's `overwritable_copy` via
`to_contig_f` (its borrowed branch and its `Raw: Clone` bound defeat it).

**Done (2026-12-05 night, on the owner's word — D52).** The fix is committed
as `22153ad`. The six rows are
[`patches/0014`](patches/0014-simplification-six-rows.diff) (28 files,
+377/−760), committed on the owner's next word (D53, "Okay. You can git
commit this.") as `03a016f` — sources, with the removal of the old
integration test that must travel with the crate-private change — and
`f750ad7` — the test helpers:

- **O4**: the workspace-size cache and the cuSOLVER `MathMode` are gone;
  `potrf` queries the size on every call (the 17-line lookup became 3).
- **O5**: one `InfoSlot` carries the rule and the name; `report()` applies
  the policy after the call. The kernel lost its batch axis, its offsets
  upload and its single block (a grid-stride fill now); both reads are
  plain D2H copies (`d2h_full`) and both zeroings the shared `memset_zero`,
  which takes `&CudaBuffer<T>` (three older callers pass `&raw` now).
- **O9**: cudarc's `cusolver::safe::DnHandle` replaces the hand-written
  handle (71 lines → a type alias and a constructor); `cublasGemmEx` goes
  through `with_math_mode(.., None, ..)`, and `CublasHandle::{lock, blas}`
  are visible inside `cublas_wrap` only.
- **O8**: `cusolver_wrap` is `pub(crate)` but `CusolverScalar`;
  `CudaStreamObj::cusolver()` is crate-private; its integration test became
  the unit test `stream::tests::cusolver_handle_is_per_stream`.
- **Twin leftovers**: `alpha`'s default is the CPU's `T::one()`, no
  `drop(b_view)`, the handles are borrowed, not cloned. The normalized
  diffs: `trsm` differs in the driver line and the handle lookup; `potrf` in
  the handle lookup, the query, the workspace, the slot and
  `info.report(&device, a.view())?` — 19 lines against the CPU's 2.
- **Test helpers**: `require_cuda!`, `host_nd` and `witness!` defined once
  in `entry_develop/main.rs` (16 hand-rolled skips, 3 local `host_nd`
  copies gone); the builders' fixtures `trsm_a` / `trsm_x` /
  `lower_system` / `eye`; `indefinite_f64` in six lines.

Public items of `cusolver_wrap` + `linalg::info`: 26 → 5. Per `potrf` call:
3 → 2 allocations, 1 → 0 H2D uploads. Verified: lib 172, linalg conformance
35, `entry_develop` 213 (216 under `alloc_trace`), `entry_row_cuda` 249,
doctests 14, facade; clippy under both feature sets, fmt, the `docs` pin,
rustdoc clean. Two differences no test can observe: cudarc's
`DnHandle::new` leaks the handle if `SetStream` fails (ours destroyed it)
and its `Drop` unwraps `DnDestroy` (ours ignored the status); the fill of a
failed matrix now runs on many blocks. Left alone besides the open items:
the eight older local `require_cuda!` copies of pre-existing test files, and
the two rows marked "not instructed" above.

**Two more rows on the owner's word (D54, "You are going to try drop
InfoRule, drop trsm pedantic pin. Not auto commit.") — done, then committed
on the next word (D55) as `f6fef79` (the rule) and `9d2ffcd` (the pin);
record [`patches/0015`](patches/0015-o6-o11-info-rule-trsm-pin.diff) (7
files, +28/−57):**

- **O6**: `InfoRule` (and its `NegativeOnly` arm) is gone. The kernel
  fails on a nonzero `info`, and so does `report()`; `InfoSlot::new_f`
  takes the routine name only. The rule returns with `getrf` if that is
  ever translated.
- **O11**: `trsm` goes through `with_math_mode` with no mode. PROBES P15:
  the pin was inert on this library — bit-identical solves under the
  default, `Pedantic` and `TF32` modes (f64, f32, c32, c64).

Verified: lib 172, linalg conformance 35, `entry_develop` 213 (216 under
`alloc_trace`), `entry_row_cuda` 249, doctests 14, facade; clippy under
both feature sets, fmt, the `docs` pin, rustdoc clean. Open after it: O7,
O10, O12 and the PR 1 prelude question.

**O10, three shapes (all uncommitted; `patches/0016` = the second, D56/D57
and the CURRENT tree again since D59;
[`patches/0017`](patches/0017-light-dedicated-files.diff) = the third, D58,
reverted).** The first two shapes symlink the whole body through hooks; the
third dropped the hooks for light dedicated files, and the owner sent it
back: "Still let the linalg_func tests to be symlinked." (D59, below).

**Shape 2 (D56/D57): the whole body symlinked through two hooks — works,
superseded.** [`patches/0016`](patches/0016-o10-symlinked-conformance-body.diff)
(19 files, +324/−2318).

- *The seam.* The five shared files take device-neutral forms: a result that
  a test reads or edits element-wise is moved to the host **as a tensor**
  (`host(&t)`: a row-major, owned `DeviceCpuSerial` copy — one device read
  on CUDA, a copy on a CPU device), the aliasing checks use
  `storage().as_ptr()` (the storage base, defined for every backend), and
  `asarray` takes an owned `Vec`. Two semantic differences are hooks in the
  per-dtype `mod.rs`: `raising_device` (the non-PD test expects an error;
  CUDA raises only under `linalg_check_info`) and the solve oracles
  (`general_solve_oracle`, `symmetric_solve_oracle`: `Some(..)` on a BLAS
  device, `None` on CUDA, where the residual check stays).
- *Simplified on the way (D57).* With host tensors the element loops of the
  shared tests collapse into tensor statements: `check_factor_triangle` is
  an `rt::allclose` of the two called triangles (17 lines → 4), and the
  "other triangle is cleaned / keeps the input's values" loops (ten sites)
  are one-line `assert_eq!`s against `other_triangle(..)`. The five test
  files are 70 lines shorter than at HEAD; the three helpers and the hooks
  add 96.
- *Result in this crate:* 8 real files (2 184 lines) → 2 (141 lines); 9
  symlinks. The 2×2 non-PD default-policy block moved to
  `entry_develop::test_linalg_entries::non_pd_c64_default_policy_and_flag`.
- *Verified on the final tree:* CUDA lib 172, linalg conformance 35,
  `entry_develop` 214 (217 under `alloc_trace`), `entry_row_cuda` 249,
  doctests 14, clippy under both feature sets, fmt. OpenBLAS
  `tests_linalg_func`: 403 passed before and after (same tests); clippy and
  fmt clean on that target. `cargo check --all-targets` for MKL, BLIS, KML,
  AOCL: no warnings; their suites were not *run*.
- *Costs and caveats:* the shared conformance body (five BLAS crates'
  territory) changes by 220/194 lines; a non-BLAS device now runs the linalg
  conformance body through two hooks, where ADR-0012 and the `test-device`
  skill say it "skips the conformance bodies" — a policy remark for
  `rstsr-agents`, if the owner wants it. The triangle checks no longer name
  the first offending element in their message. `entry_develop` keeps its
  own `Vec`-returning `host_nd` (230 uses, all Vec comparisons).
- *Traps met:* `TensorAny::to_vec()` accepts 1-D tensors only (a 2-D host
  tensor gives its values through `host(&t).raw()`); `cargo clippy .. -v`
  needs `-v` before `--`; the OpenBLAS recipe's `LD_LIBRARY_PATH=/tmp/ob-lib`
  must be prefixed to its own commands — exported, it hides the ambient
  libcutensor path and three `tensordot` tests of `entry_develop` go red.

**Shape 3 (D58, the owner's word: no wrappers, lightweight tests) — REVERTED
on D59; kept as [`patches/0017`](patches/0017-light-dedicated-files.diff)
(12 files, +283/−1804) for the record.**

- *No device hooks.* The wrappers (`raising_device`, the two solve oracles),
  the `host` seam and the triangle helpers are gone from the shared body,
  which is HEAD again but for three lines of `func_f64/cholesky.rs`: its two
  storage reads go through `into_shape([..]).to_vec()` (valid on every
  device; `TensorAny::to_vec` is 1-D only). The BLAS crates compile exactly
  what they compiled before, plus nothing.
- *CUDA:* symlinks `linalg_func/mod.rs`, `cholesky.rs` and
  `solve_triangular.rs` of both dtypes (4 + 1); `cho_factor.rs` and
  `cho_solve.rs` of both dtypes are dedicated **light** files — the
  dedicated-file exception of ADR-0012, since the shared tests of these two
  entries need what CUDA lacks (the general solves as oracles; the LAPACK
  error of a non-PD input). 602 lines for the four (2 040 lines of copies at
  HEAD), written as tensor statements on the device (no host read): the
  CPU's golden fingerprints, the reconstructions, the mutable input kinds
  over both device orders (in place with the alias and the other triangle
  kept, off-order write-back, padded with its frame still NaN), a residual,
  the shape errors, zero size; non-PD raises "info = 2" under the
  `linalg_check_info` flag (the default policy stays in `entry_develop`).
  The two real `func_*/mod.rs` are imports and four `mod` lines (38 lines;
  104 at HEAD).
- *What CUDA no longer runs* (35 → 21 tests): the docstring examples, the
  nd stacks, the overload tables, the situations/relations matrices of
  `cho_factor`/`cho_solve`. The device-specific contracts (failure policy,
  ownership, builders) are untouched in `entry_develop` (214, 217).
- *Verified on the final tree:* CUDA lib 172, linalg 21, `entry_develop`
  214 (217 under `alloc_trace`), `entry_row_cuda` 249, doctests 14, clippy
  under both feature sets (the lint of these files proved with a probe),
  fmt. OpenBLAS `tests_linalg_func`: 403 passed before and after (same
  tests); clippy and fmt clean. `cargo check --all-targets` for MKL, BLIS,
  KML, AOCL: no warnings; their suites were not *run*.
- *Kept for the owner's choice:* the shape-2 simplification of the shared
  element loops (`check_factor_triangle` as an `rt::allclose` of the called
  triangles, ten "other triangle" loops as one-line assertions, −70 lines)
  lives in `patches/0016`; it is a change to the BLAS crates' tests on its
  own and can be offered separately.
- *Reverted (D59):* `git apply -R patches/0017` lands on HEAD (0017 is a
  diff against HEAD, not against 0016), then `git apply patches/0016`
  restores shape 2 — verified byte-identical to the patch. Sanity on the
  restored tree: CUDA linalg 35, `entry_develop` 214, clippy both feature
  sets, fmt; OpenBLAS clippy and fmt clean (its 403 ran on this very tree
  under D57). The wrapper question went to the owner with two choices (a
  BLAS-only shared file for the four checks, or the hooks); D60: the hooks
  stay. `patches/0016` is therefore the final shape of O10, committed on
  D61 as `bc3e2ea4` (the shared body) + `92bc4561` (the CUDA symlinks and
  hooks); `git diff 9d2ffcd 92bc4561` is byte-identical to the patch.

### 11.3 Review round 3 (2026-12-06): a kernel defect, three decisions

A two-axis read-only review of the branch at `92bc4561` (standards; spec),
every point re-reviewed before it was reported (D62). **Defect:** the
`tril`/`triu` generic-floor kernel kept the wrong triangle and decoded
`(i, j)` row-major under a column-major walk; no test reached it, since the
view overload of `rt::tril` makes the input contiguous first. Fixed with the CPU
predicate and an `(i, j)` decode that follows the walk (the walk-order flag
stays: it only picks the write pattern, now by the operand's strides), tested
through doubly-strided `view_mut`s with a moderate and an extreme `k` (three
mutation checks red; the walk choice itself green, as it should be). With it: the `alloc_trace`
witness no longer counts a refused allocation; unit tests of the `i32`
refusals of `trsm`/`potrf`; a checked `potrf` workspace size; the module
docs wired (`#![doc = include_str!("doc.md")]` for `cublas_wrap`,
`cusolver_wrap`, `linalg`, on the owner's word); `stacked`/`stack_tensor`
moved to the shared `linalg_func/mod.rs`; small doc and naming rows; the `i32` refusal unit tests written for §9
item 9 were dropped on the owner's word (D63: the `?` on `i32::try_from`
tells enough).
Decisions: the prelude placement is accepted as is, `poisoned()` stays.
Tree: `patches/0018` (18 files, +168/−192), committed on D64 as
`856ae19b`..`4131f5c5` (six commits; the range equals the patch). Gate: CUDA 172 /
218 / 35 / 249, OpenBLAS 403, the other four BLAS crates `check`, clippy,
fmt, docs — clean.

## 12. Commit plan and gates

Commits happen **only on the owner's explicit go** (main-repo rule);
until then each phase's diff is saved under `patches/` here. Branches:
planned as PR 1 `261203/linalg-util-bound-free` and PR 2 `261203/cuda-linalg-w1`; in fact all commits sit on `261203/cuda-linalg-w1`, so PR 1 opens from a branch at `9312542` and PR 2 stacks on it.

| # | repo · scope | subject |
|---|---|---|
| 1 | core | `rstsr-core: add bound-free owned-copy constructors to_contig_owned_f and copy_with_layout_f` |
| 2 | core | `rstsr-core: move overwritable_convert and get_output_order from rstsr-blas-traits` |
| 3 | blas-traits | `rstsr-blas-traits: drop Raw = Vec<T> from overwritable_convert` |
| 4 | linalg-traits | `rstsr-linalg-traits: drop Raw = Vec<T> from solve_stack` |
| 5 | cuda | `rstsr-cuda: split the cuBLAS machine layer into cublas_wrap` |
| 6 | cuda | `rstsr-cuda: add cusolver_wrap machine layer` |
| 6a | core (+ blas-traits) | `rstsr-core: move flip_trans from rstsr-blas-traits` — *committed 2026-12-04 `c658a2e` (one commit, both crates; the tree = `patches/0008`)* |
| 7 | cuda | `rstsr-cuda: add the linalg builders (trsm, potrf), info/poison contract` — *committed 2026-12-04 `ee0fdb4`; replaces the planned rows 7 + 9 (`args`/`pack`/driver tier not built); the tree = `patches/0007` (after review round 1; imports `flip_trans` from core, so it landed after row 6a; body lists the incidental comment cleanups in phase-2 files)* |
| 8 | cuda | `rstsr-cuda: add the tril/triu kernel (DeviceCreationTriAPI)` |
| 9 | cuda | ~~`rstsr-cuda: add trsm and potrf linalg drivers`~~ — superseded by row 7 (§6.2) |
| 10 | cuda | `rstsr-cuda: add solve_triangular, cholesky, cho_factor, cho_solve entries and poisoned()` |
| 11 | cuda | `rstsr-cuda: add the linalg test suite and the alloc_trace witness` |
| 12 | cuda | `rstsr-cuda: document the linalg surface and declared gaps` |
| 13 | rstsr-agents | `skills: add cuda-linalg-translation` + `adr: …` *(owner's go)* |

Landed 2026-12-04 on `261203/cuda-linalg-w1` (six commits on base `678f4fd`): `59ee7a2` covers rows 1–3 (the bound-free copy is private to `overwritable_convert`, so the two named constructors of row 1 were not added), `9312542` row 4, `167aebc` rows 5 + 6, `7898d41` row 8, `c658a2e` row 6a, `ee0fdb4` row 7. Rows 10–12 landed
2026-12-05 on the owner's instruction ("You can proceed to git commit now.")
as six commits on `ee0fdb4`: `23884dc` (fix: the `potrf` workspace key by
triangle), `fb4cded` (fix: size-1 axes in the reduce block run), `7d6c37b`
(fix: `tril`/`triu` `k` clamp, `test_tril_triu` enabled), `07fc02e` (fix:
the `docs` build), `d420661` rows 10 + 12 (the entries, `poisoned`, the
crate doc), `5959ea7` row 11 (the tests). The range `ee0fdb4..5959ea7`
equals `patches/0009`. Row 13 is not started.

Gates: **G0** owner approves this plan (O1 settled — D33) — *passed 2026-12-04, execution deferred by the owner* → **G0-exec: the owner started phase 0 on 2026-12-04** ("You can proceed to P0"; commits need manual approval) → phase 0 probes — *done 2026-12-04, see [`PROBES.md`](PROBES.md); **G1 passed*** → PR 1 (commits 1–4) opened on go → PR 2 (5–12) opened on go → skill/ADR (13) on go.

## 13. Open points and risks

- **O1 — settled (D33):** the helpers move into `rstsr-core` (move list in
  §4); no `rstsr-cuda → rstsr-blas-traits` edge.
- **O2 — settled (owner, 2026-12-05: "we keep CPU shape, and this should do
  together with #1-#3"):** the entries keep the CPU shape and land together
  with their tests. The point, as re-scoped 2026-12-04 night (PROBES P9b): the
  builders
  are per matrix, so a phase-5 entry calls the builder once per slice. One
  `POTRF` call costs the **host ≈ 19 µs** (release; poison launch 8.8,
  cuSOLVER enqueue 6.7, info slots 2.3, workspace 0.8, glue 0.2) and the
  **device ≈ 48 µs + 5 µs** for n ≤ 64: one cuSOLVER kernel, a blocked
  64 × 64-tile factorization that takes 47.6 µs for a single tile whatever
  n is (PROBES P9c). The earlier "55 µs of host time" was the device
  throughput of the tight loop. Options again: **(a)** keep the CPU
  shape — for `potrf` the host is hidden behind the device at any n; for
  stacks of small matrices the floor is cuSOLVER's 54 µs per matrix, which
  only a batched entry (`potrfBatched`, a later wave) removes; **(b)** a
  per-stack workspace + info owned by the entry would save ≈ 3 of the
  19 µs — not worth departing from the line-for-line shape; **(c)** trim
  inside the builder (a scalar-argument poison launch without the scratch
  upload; no info memset when the driver always writes `info`) could reach
  ≈ 13 µs of host time. **Open only for `trsm`:** its single cuBLAS kernel
  may be quicker on the device than its builder is on the host, which
  would make `trsm` stacks of small matrices host-bound — not measured
  (the sweep was stopped as too slow). Recommendation: **(a)** now;
  revisit **(c)** in phase 5 against a measured `trsm` entry.
  **Settled 2026-12-05 (D46): (a)**; the entries landed in §9.1. Measured
  2026-12-05 for `potrf` (§10.1, P12): the entry costs the host 16–22 µs per
  matrix and the loop is host-bound at 16 × 16 and for f32 at 64 × 64.
  The `trsm` loop was not measured.
  **Reopened on the owner's word and tried (2026-12-05 evening, PROBES P13,
  `patches/0010`):** the floor of a per-matrix loop is the bare
  `cusolverDn<t>potrf` call — 5 µs of host and 6–67 µs of device per
  matrix — so (b)'s "≈ 3 of the 19 µs" and (c)'s "≈ 13 µs" undersold what
  hoisting everything out of the loop gives: one workspace, one info
  array, one poison launch and one zeroing launch per stack bring the
  entry's host cost to the bare call's (16.6 → 5.7 µs per 16 × 16 matrix;
  `cholesky` 24.1 → 6.2) and make the loop device-bound at every size
  (2.8–3.9× quicker on f32 16 × 16 stacks, 1.1–1.4× at 64 × 64). The
  `trsm` loop was measured too: 3 µs of host per slice against 5–68 µs of
  device — device-bound, no lean path for the solve entries. The price is
  (a)'s condition: the `potrf` entries' loop is no longer the CPU's (two
  calls instead of one builder call per slice). **Dropped by the owner
  (2026-12-05 evening, D50: "I still feel keep CPU shape at now is still
  important issue")**: rstsr restored to the clean `5959ea7`; the diff
  stays as `patches/0010` for a later wave.
- **O3 — closed (owner, 2026-12-04 night: "Okay. Transfer the flip_trans."):**
  `flip_trans` moved to `rstsr-core/src/tensor/manipulation/flip_trans.rs`
  (body byte-identical; docstring added), re-exported from
  `rstsr_blas_traits::util::util_tensor`, now a pure re-export file; the
  CUDA twin deleted. Committed 2026-12-04 as `c658a2e` (the tree of `patches/0008`, core + blas-traits),
  before the phase-3b commit `ee0fdb4`. Verified as phase 1 was: OpenBLAS `lapacke`
  `tests_linalg_func` 403/403, `tests_driver_impl` 132/132; core 201 lib
  + 365 doc; every CPU consumer `cargo check --all-targets` clean; CUDA
  170/208/7, clippy clean.
- **R1** P4 may show that `potrf` already leaves NaN in a failed slice →
  the poison kernel stays as the *guarantee* (and the marker), never
  removed (the mark is what `poisoned()` reports).
- **R2** P8 decides the f64-emulation opt-in (wave 2 either way).
- **R3** cudarc cfg drift: `cusolverMathMode_t` differs between 12.x and
  13.x enums — use only `CUSOLVER_DEFAULT_MATH` in wave 1 (present in
  every cfg); the no-nvcc docs build (`12060`) and the hardware build
  (`13020`) must both compile. **It bit (2026-12-05):** the 3b
  `cusolver_wrap/math.rs` referenced `cusolverMathMode_t` unguarded and
  `cargo check -p rstsr-cuda --features docs` failed; gated by
  `cublas_math_mode` in `patches/0009`. The docs-feature check belongs in
  every phase's verification list.
- **R4** kernel builds: the new `.cuh` kernels follow the existing
  pattern (build-time compile, kernel-key hash); verify the clippy/docs
  path still works without nvcc.
- **R5** `poisoned()` is per stream and its read+clear is not atomic
  across host threads — documented; two threads sharing one stream agree
  on "first failure" only approximately.
- **R6** hardware tests are silent skips in CI → the pure parts (args
  table, guards) carry the CI coverage; the hardware run is a manual gate
  before PR 2.
- **R7** the allocation witness counts pool allocations only; the
  `cudaMalloc` behind a fresh pool block is not counted (documented).

## 14. Definition of done (wave 1)

- [ ] PR 1 merged: every CPU consumer compiles, 403/403 OpenBLAS linalg
      entries, core tests green, docs per convention.
- [x] PR 2 content: the four entries on `DeviceCuda` pass the shared body
      (§9.1) on this GPU, and the allocation witness gives the CPU's cells
      *(committed `d420661`, `5959ea7`)*.
- [x] `poisoned()` and the flag behave per D12/D13/D24 (§9.1;
      `entry_develop::test_linalg_entries`).
- [ ] `trsm` pinned to `CUBLAS_PEDANTIC_MATH` (§9 item 11).
- [x] matmul numbers unchanged after `cublas_wrap` (§5.1) — *the spot check of
      §5.3: f64 1024³ 6.748 → 6.755 ms, f64 4096³ 411.9 → 417.6 / 410.4 ms,
      f32 4096³ 9.304 → 9.319 ms; and the phase-7 bench has `matmul` n = 4096
      within 10 % of PyTorch/CuPy (§10.1). Box ticked 2026-12-05, phase 8.*
- [x] README here carries the post-change tables (§10.1; there is no
      CUDA linalg baseline to time).
- [ ] Skill + ADR landed (owner's go) and `lib.rs` declares the gaps.
      *Drafted and fact-checked 2026-12-05 (§11.1); `lib.rs` declares the
      gaps (the reason corrected in `patches/0011`).*
- [ ] No push, no PR, no commit in any main repo without the owner's word.

## 15. After wave 1 (roadmap, not planned in detail here)

General class through the pack path (`lu_factor`/`lu_solve`/`inv`/`solve`
via `getrf`/`getrs`; `qr` via `geqrf`+`orgqr`; `eigh` via `syevd`; `svd`
via `gesvdj`) — each a translation of its CPU builder; batched library
entries behind a measured bit (pointer arrays; `potrfBatched` for
`cholesky` only; the memory caveat for the general class); compute-mode
opt-ins after P8 (`ComputeType32F::FastTF32` for `trsm`, f64 emulation for
cuSOLVER); a specialized coalesced transpose kernel for `pack`; the
remaining `COVERAGE.md` gaps (`lstsq`, `eig`, Schur, matrix functions) —
"different routes or not implemented", deferred (D22).

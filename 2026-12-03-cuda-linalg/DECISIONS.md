# Decisions — CUDA linalg tier

Agent-authored record of what the grill settled. Sources: the owner's
on-screen answers to `GRILL-R1-QUESTIONS.md` (2026-12-03, transcribed
verbatim in `GRILL-R2-QUESTIONS.md`), with the agent's recommendations
accepted where the owner wrote "others follow your recommendation". Items
still open are in the round-2 questions; nothing here is implemented yet.

## Principles

- **D0 — Direct translation of the CPU algorithms.** The CUDA entry/driver
  algorithms follow the CPU BLAS devices' algorithms exactly at this stage
  ("direct translation of CPU (BLAS) algorithms, just in a CUDA framework"),
  including the per-slice loop over stacks. Batched LAPACK entries for the
  column-major case are future work.
- **D1 — Sharing boundary.** `DeviceCuda` implements no CPU `*DriverAPI`
  trait and reuses no CPU builder. Shared: the `LinalgAPI<Inp>` traits and
  the device-generic `stack.rs` walker. `rstsr-cuda` depends on
  `rstsr-linalg-traits`; dtype bound = local `CudaLinalgScalar`
  (f32/f64/c32/c64). *Amended by D10.*
- **D2 — Usage parity.** Same tuples, `Out` by ownership, default triangle
  by device order, matrix axes by device order, batch broadcast, in-place
  rule; **fresh outputs follow the input's layout preference**; `cholesky`
  zeroes the other triangle, `cho_factor` keeps it. Only divergence:
  failure reporting (D12–D14).

## Driver tier — memory discipline

- **D3 — Preference order per operand**: zero-copy `(ptr, ld)` → flag flips
  on the same buffer → one full-matrix pack only when the library cannot
  address the buffer; never an unconditional clone.
- **D4 — Hermitian class**: f-prefer 0; c-prefer mut 0 (`uplo.flip()`);
  c-prefer view 1·N (the result); no-unit-stride mut 1·N work + write-back,
  view 1·N clone. Equal to the CPU tier in every cell.
- **D5 — `trsm`**: zero-copy in every unit-stride case; `ConjTrans` on a
  row-major factor by the in-place rewrite inside the driver; real dtypes
  skip it; the mid-call hazard is documented.
- **D6 — General class**: f-prefer 0; c-prefer mut in place + 1·N work
  buffer + two D2D transposes; no-unit-strice mut work + write-back; view
  clone.
- **D7 — General class, c-prefer view**: CPU parity (clone + work buffer,
  peak 2·N, row-major result); the 1·N column-major alternative is an
  opt-in idea only.
- **D8 — Per-slice pack buffer**, reused by every slice on the same
  stream; never a whole-stack pack.
- **D9 — The explicit transpose** = the existing format/transpose kernels;
  accepted as the bridge; no custom row-major factorization kernels in
  wave 1.
- **D10 — Ownership mechanics** *(owner's amendment to the recommendation)*:
  relax, never tighten, the `Raw = Vec<T>` pins of the CPU helpers so the
  CUDA entries can use the **same** `overwritable_convert[_with_order]`
  and `solve_stack[_enumerated]_f` instead of a local copy. Feasibility
  verified 2026-12-03: the four pins become `<B as DeviceRawAPI<T>>::Raw:
  Clone` (the bodies need `into_owned`, i.e. `Raw: Clone`; `CudaBuffer<T>`
  is an unconditional deep-copy `Clone`); `cargo check` passes for
  `rstsr-blas-traits` (+ all targets), `rstsr-linalg-traits` (+ `faer`, all
  targets), OpenBLAS (`lapacke`, all targets), MKL, BLIS, AOCL, KML and the
  facade with `linalg`. Patch: `patches/0001-blas-util-raw-clone-relax.diff`
  (8 lines, two files). Landing it is round-2 Q2.
- **D11 — Never a copy for**: `ld` floors at one; offsets fold into the
  pointer; zero-size synthesized; 1-D arguments contiguous; over-`i32`
  refused, never clamped.

## Failure reporting

- **D12 — Default no read-back**, no stream sync (like the other CUDA
  ops); info-bearing routines poison a failed slice with NaN. *Owner's
  addition (round-2 Q3)*: if cheap, a query such as
  `rt::cuda::linalg::poisoned()` that reports and clears a "poisoned"
  state — not required, drop if not easy.
- **D13 — Opt-in check**: a `CudaRuntimeFlags` bit (`linalg_check_info`,
  default off) reads the info back once per call and raises what the CPU
  raises. **Yes.**
- **D14 — `solve_triangular` / `cho_solve` fully async**, no poison.

## Machine layer

- **D15 — FFI and handle**: cudarc `cusolver` (+`cublas`), no `rstsr-ffi`
  crate; `cusolver_wrap` with one handle per `CudaStreamObj`, no lock;
  status → `Error`; `is_available()`.
- **D16 — Workspace per call** from the pool, `_bufferSize` cached per
  `(routine, dtype, n)` — *and per math mode (round-2 Q6), since the size
  depends on it*; info array per call.
- **D17 — BLAS vs solver placement** *(owner's amendment to the
  recommendation)*: `trsm` is a BLAS routine — it is wrapped on the cuBLAS
  side (sharing the per-stream cuBLAS handle and `CublasScalar`), with a
  scheme of its own, distinct from the GEMM driver chain (Lt/Ex/legacy
  drivers and compute modes). The cuSOLVER routines share the derive →
  order → enqueue → order frame and the `args`/`pack` helpers. Exact
  module names: round-2 Q5.

## Batching

- **D18 — No batching this round**: per-slice loop. Batched entries come
  later, and only for cases with "perfectly no additional memory
  consumption and efficiency gains" (Hermitian/triangular presentations via
  pointer arrays; `potrfBatched` for `cholesky` only).

## Scope, placement, tests

- **D19 — Wave 1**: drivers `trsm`, `potrf`, `potri`; `tril`/`triu`
  **implemented with some efficiency — a lightweight tile algorithm may be
  required** *(owner's amendment; round-2 Q4)*; machine layer;
  `linalg/{args,pack,convert,info}.rs`; entries `solve_triangular`,
  `cholesky`, `cho_factor`, `cho_solve`; branch `261203/cuda-linalg-w1` off
  `main` `678f4fd`; no PR until told.
- **D20 — `potri`**: new driver on both devices (CPU = literal LAPACKE
  translation), no public entry yet.
- **D21 — Tests**: CUDA-native in `tests/entry_develop/`, CPU oracles via
  `faer`; layout matrix; in-place pointer identity and the observable
  memory contract; zero size; non-PD → NaN (→ `Err` under the flag); batch
  with a failing slice; column-major device; SciPy fingerprints.
- **D22 — Gaps and numerics**: `eig`/`eigvals`/`schur`/matrix functions/
  `lstsq` declared absent on CUDA for now ("some of these functions may use
  different ways to handle, or not implement. Defer to future work"); no
  host hop; default math mode, tolerance-tested. Compute-mode findings and
  the policy proposal: `COMPUTE-MODES.md` (round-2 Q6).

## Open (round 2)

Q1 meaning of "non-batched"; Q2 landing the `Raw: Clone` relaxation;
Q3 `poisoned()` semantics; Q4 the `tril`/`triu` kernel design; Q5 module
names for the cuBLAS-side `trsm`; Q6 math-mode policy; Q7 the memory-contract
witness in tests; Q8 where the CUDA recipe lives; Q9 commit plan; Q10 probe
order.

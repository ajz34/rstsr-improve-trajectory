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
- **D10 — Ownership mechanics** *(owner's amendments, revised twice)*: the
  CPU helpers' `Raw = Vec<T>` pins are dropped **entirely** ("check if
  `Raw: Clone` really required; minimize the trait bound"), and — per the
  round-4 steer — with **no new functions in `to_contig.rs`** (that file
  stays byte-identical to `main`). The helpers
  (`overwritable_convert[_with_order]`, `TensorMutable{1,2}`,
  `get_output_order`) moved into `rstsr-core` (D33) and now use a private
  bound-free gather (`overwritable_copy`) inside `tensor_mutable.rs`;
  **`T: Clone` is dropped too**. Verified 2026-12-04: all CPU consumers
  compile; OpenBLAS `lapacke` linalg entries 403/403 + driver_impl 132/132.
  Patch: `patches/0003-phase1-helper-relocation.diff`. The owner's follow-up
  question — can `<B as DeviceRawAPI<T>>::Raw: Clone` be relaxed in
  `into_owned_keep_layout` and its family — answered **no** (the bound is
  the borrowed case's buffer-level clone; the gather alternative breaks the
  never-re-gathered contract and leaves holes uninitialized). Core
  ownership API untouched.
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
- **D17 — BLAS vs solver placement** *(owner's amendment, twice)*:
  `trsm` is a BLAS routine — wrapped on the cuBLAS side with a scheme of
  its own, distinct from the GEMM driver chain (Lt/Ex/legacy drivers and
  compute modes). Round 2: the owner prefers a **new top-level
  `src/cublas_wrap/`** ("to make things clear") owning the cuBLAS machine
  layer — `CublasHandle` (moved out of `stream.rs`), a trimmed
  `CublasScalar` (type facts only; GEMM/syrk pointers move to a matmul
  extension trait `CublasGemmScalar`), `MathMode` + `with_math_mode`,
  status → `Error` — consumed by both `matmul/` and `linalg/`; behaviour-
  neutral for matmul (tests + benchmark spot check). The cuSOLVER twin is
  `cusolver_wrap/`. Round-3 Q3.

## Batching

- **D18 — No batching this round**: per-slice loop. Batched entries come
  later, and only for cases with "perfectly no additional memory
  consumption and efficiency gains" (Hermitian/triangular presentations via
  pointer arrays; `potrfBatched` for `cholesky` only).

## Scope, placement, tests

- **D19 — Wave 1** *(revised after round 2/3)*: drivers `trsm`, `potrf`
  (`potri` dropped — D20); `tril`/`triu` **implemented with some
  efficiency — a lightweight tile algorithm** (round-2 Q4: per-line
  contiguous-run zeroing, accepted); machine layers `cusolver_wrap/` and
  `cublas_wrap/` (D17); `linalg/{args,pack,convert,info}.rs`; the entries
  `solve_triangular`, `cholesky`, `cho_factor`, `cho_solve`; the
  `poisoned()` query; branch `261203/cuda-linalg-w1` off `main` `678f4fd`;
  no PR until told. Commit plan = round-2 Q9 minus `potri`.
- **D20 — `potri`: not required** *(owner's challenge in round 2: "if we
  haven't implemented potri in CPU, then probably that means we actually do
  not need it for linalg functions?")*. Verified: no `potri` anywhere in
  rstsr; the Cholesky family is `cholesky`/`cho_factor`/`cho_solve`, and
  `inv` is LU-based. Dropped from wave 1; an SPD-inverse need composes
  from `cho_solve` with the identity first. Round-3 Q2.
- **D21 — Tests**: CUDA-native in `tests/entry_develop/`, CPU oracles via
  `faer`; layout matrix; in-place pointer identity and the observable
  memory contract; zero size; non-PD → NaN (→ `Err` under the flag); batch
  with a failing slice; column-major device; SciPy fingerprints.
- **D22 — Gaps and numerics**: `eig`/`eigvals`/`schur`/matrix functions/
  `lstsq` declared absent on CUDA for now ("some of these functions may use
  different ways to handle, or not implement. Defer to future work"); no
  host hop; default math mode, tolerance-tested. Compute-mode findings and
  the policy proposal: `COMPUTE-MODES.md` (round-2 Q6).

## Round 2 — settled (owner: "others follow your suggestion")

- **D23 — "Non-batched" = no batched library entries**; n-D stacks run the
  per-slice loop like the CPU devices (round-2 Q1 (a)).
- **D24 — `poisoned()`** (the owner's round-1 idea, kept): one 4×`i32`
  device slot per stream `{poisoned, routine, slice, info}`, marked by the
  fused NaN-fill kernel with the *first* failure since the last clear;
  `rt::cuda::linalg::poisoned(&device) -> Option<LinalgPoison>` reads it
  (the only sync, explicit), clears it, returns. The `linalg_check_info`
  flag (D13) = query after each call and raise. Per stream.
- **D25 — `tril`/`triu` kernel**: zero-only writes; one contiguous run per
  line for unit-stride matrices (block per line, whole stack in one
  launch); sparse per-element writes otherwise.
- **D26 — Math-mode policy** (`COMPUTE-MODES.md`): `trsm` pins
  `CUBLAS_PEDANTIC_MATH` inside the handle lock; cuSOLVER handle at
  `CUSOLVER_DEFAULT_MATH`; workspace-size cache keyed by
  `(routine, dtype, n, math_mode)`; TF32 / f64-emulation opt-ins are
  wave-2 items behind probe P8.
- **D27 — Memory-contract witness**: a feature-gated atomic allocation
  counter on the pool; tests assert the counter delta (0 for zero-copy
  cells, 1 for pack/clone cells).
- **D28 — Probes first** (P1 cudarc `cusolver` links on 13.2; P4 what
  `potrf` leaves in `A` for non-PD input; P8 does `Xpotrf` engage f64
  emulation on sm_120), as Rust binaries under `probes/` depending on
  cudarc directly; results recorded before implementing.
- **D29 — Commit plan** (round-2 Q9), one PR, no push until told — minus
  `potri` after round 3.

## Round 3 — settled (owner, verbatim)

> Okay. Agree all.
> Note you are not going to start real implementation. First make
> comprehensive plan.

- **D30** — Land the bound-free shape (round-3 Q1): core gains
  `to_contig_owned_f` / `copy_with_layout_f`; `overwritable_convert[_with_order]`
  and `solve_stack[_enumerated]_f` carry **no `Raw` bound**.
- **D20 (final)** — `potri` dropped from wave 1 (round-3 Q2).
- **D17 (final)** — `src/cublas_wrap/` owns the cuBLAS machine layer
  (`CublasHandle`, trimmed `CublasScalar`, `MathMode` + `with_math_mode`,
  status → `Error`); matmul keeps the GEMM chain with `CublasGemmScalar:
  CublasScalar`; `cusolver_wrap/` is the twin (round-3 Q3).
- **D31** — New skill `cuda-linalg-translation`, drafted in this directory,
  landed in `rstsr-agents` at PR time with the owner's go-ahead (round-3
  Q4).
- **D32** — Shared understanding confirmed (round-3 Q5); **grill closed
  2026-12-03**. The owner's instruction for the next step: *no
  implementation yet — first a comprehensive plan* → [`PLAN.md`](PLAN.md)
  (gates G0–G1 and the one open point O1 — where the shared helpers live —
  are in its §12–§13).
- **D33 — O1 settled (owner, 2026-12-04: "Okay. Accept this point.")**:
  option (c) — `overwritable_convert[_with_order]`, the `TensorMutable{1,2}`
  aliases and `get_output_order` move **down into `rstsr-core`**
  (`tensor/tensor_mutable.rs` for the first three, next to `TensorMutable`;
  the order helpers in `tensor/manipulation/` for `get_output_order`);
  `rstsr-blas-traits/src/util/{util_tensor,util_layout}.rs` become
  `pub use rstsr_core::…` re-exports at the same paths (the builders'
  `crate::util::…` imports and linalg-traits' prelude glob keep resolving);
  `flip_trans` stays in blas-traits (used only by the `trsm`/`gemm`/`gemv`
  builders), as do `map_lapack_info` and `util_eig`. `rstsr-cuda` therefore
  depends on `rstsr-core` + `rstsr-linalg-traits` only (D1 intact).

## Phase 3b — the owner's corrections (2026-12-04, verbatim) → D34–D38

Context: the first 3b cut brought `linalg/args.rs` (`derive_trsm`,
`derive_potrf`, `TrsmArgs`/`PotrfArgs`), invented `OpCall`/`UpLoCall`/
`SideCall`/`DiagCall` enums, and a software-cuBLAS oracle test.

- **D34 — reuse the existing flags.** Owner: *"can you re-use existing
  flags?"* → `FlagTrans`/`FlagUpLo`/`FlagSide`/`FlagDiag` and their
  existing `flip()` helpers; no parallel enums.
- **D35 — one file per function, a mechanical translation.** Owner: *"I
  think that each function have its own file, not merging them; and some
  of the code should be mechanical translation from openblas
  implementation. Current code seems to need great motivation from
  yourself, not mechanical."* and, on `TrsmArgs`: *"Well I want to make
  sure that, if we can make some machanical translation from OpenBLAS, I
  feel OpenBLAS do not have such struct."* → `linalg/{trsm,potrf}.rs`
  are line-for-line twins of the CPU builders `TRSM_`/`POTRF_`;
  `args.rs`, `derive_*` and the oracle test are deleted. Consequence: the
  planned phase 4 (a driver tier) is merged into 3b.
- **D36 — copies follow the CPU builders.** Owner: *"I think OpenBLAS
  device also avoids copy at most effort? If you agree, I think the copy
  is acceptable."* → the twins use the CPU's own rule
  (`overwritable_convert[_with_order]`, view flips): zero copy for a
  mutable input in the branch order of either storage order, one copy
  exactly where the CPU copies. D15 (the conj-on-`b` rewrite) stays
  deferred: the CPU's materialized `conj(Aᵀ)` is kept.
- **D37 — raise disagreement first.** Owner: *"Also, if you are not sure
  or disagree, should discuss with me with your explained reasons."*
- **Go:** *"Yes. Try proceed on this basis. I only coarsely see that, and
  you are going to be careful."*
- **D38 — a twin, not the shared builder (the agent's reason, reported to
  the owner):** `BlasDriverBaseAPI<T>` pins `DeviceAPI<T, Raw = Vec<T>>`
  for every dtype, and relaxing it was judged not possible (D1 stands).
  The twin duplicates the builder body only and calls the same
  device-generic helpers. Rev 2's "do not re-propose" holds: nothing is
  shared below the `LinalgAPI` traits, no bound is narrowed.
- **Open — O2 (PLAN §13):** the per-call host cost of a per-matrix
  builder (≈ 55 µs, PROBES P9) as the per-slice floor of a phase-5
  entry; the owner's call.


## Review round 1 — the owner on `patches/0006` (2026-12-04 evening, verbatim) → D39–D43, O3

- **D39 — no routine enum.** Owner: *"In future there will be much more
  functions to be introduced, and I think enum is a bad idea."* (on
  `LinalgRoutine`). → A builder passes its **name** and its **rule**
  (`InfoRule::AnyNonzero`, `"Lapack POTRF"` — the string the CPU passes to
  `map_lapack_info`). The poison slot stores a small integer assigned on
  first use (`poison::routine_id`, a `OnceLock<Mutex<Vec<&'static str>>>`);
  `LinalgPoison.routine: &'static str` is the name back. Nothing to edit
  when a routine is added.
- **D40 — organized like BLAS now.** Owner: *"potrf.rs and trsm.rs are
  low-level functionalitits, and similar files will grow much more in
  future, so I think better to be well organized now like blas, not
  deferred."* → `linalg/blas3/<routine>.rs`, `linalg/lapack_solve/<routine>.rs`
  — the CPU crate's directory names; the infrastructure (`info`, `poison`,
  `util`) stays at the top of `linalg/`. One file per routine still: the
  scalar trait, its `duplicate_item` impls and the builder live together
  (no `trait_def.rs`/`driver_impl/` split — those exist on the CPU for
  multi-backend sharing, which CUDA has no use for).
  *(2026-12-07, review retrofit — the no-`driver_impl/` clause is
  superseded: skill `driver-translation-parity` R1/R2 apply, and the
  translations move under `src/driver_impl/{cublas,cusolver}/`. The
  file-per-routine grouping and the directory names stand; `trait_def.rs`
  still has no device twin. Committed as `961dd914` on
  `261203/cuda-linalg-w1`.)*
- **D41 — `duplicate_item`, not `macro_rules`.** Owner: *"I may prefer
  duplicate_item type, like CPU's implementation, instead of macro-like.
  But well, I'm not sure if there is a reason on macro-like."* → No
  reason: the macro followed rstsr-cuda's own matmul precedent
  (`impl_cublas_scalar!`); the linalg twins mirror the CPU crate, so they
  use its `#[duplicate_item]` tables with bare identifiers. (The
  placeholder must not be an identifier of the item itself — `Atom` also
  rewrote `type Atom` and `Self::Atom`; on path rows that *looks* like a
  path-syntax error but is not: paths in groups work, probed.)
- **D42 — conversions by `?`.** Owner: *"Maybe it can be directly use `?`
  instead of map_err? Probably we do not need to be too verbose here."* →
  `Error: From<TryFromIntError>` exists (`rstsr-common/src/error.rs`), so
  `i32::try_from(n)?`; `check_i32` deleted.
- **D43 — no decision numbers in rstsr code.** Owner: *"the code in rstsr
  should not record decision numbers like `D27` directly in code."* →
  Scrubbed the whole crate, phase-2 files included: decision numbers,
  "wave-N", "phase N", "probe P8", "grill", "owner". Comments state the
  reason itself or go.
- **D44 — the driver method is the CPU's driver signature.** (The agent's,
  following the owner's question below.) `T::trsm(&blas, side, uplo,
  transa, diag, m, n, alpha, a, lda, b, ldb)?` — flags and `usize` in, one
  call out, as `driver_trsm`; the handle is the one extra argument (a CPU
  device finds its library by itself; a CUDA handle is per stream). The
  enum mapping, the `i32` checks, the handle lock and the math mode live
  in the impl; the flag → enum conversion in the machine layer
  (`cublas_wrap::flags`, `cusolver_wrap::flags` — the twin of
  `cblas_flags.rs`, as free functions: `From` impls would violate the
  orphan rule).
- **The owner's question — scalar bound (CUDA) vs device bound (CPU).**
  Owner: *"Well this is also correct that apply trait bound on float,
  instead of device. I want to know that what's your opinion on CPU BLAS
  device that apply trait bound on device, which is similar in behavior
  but different in implementation?"* The agent's answer: the two are
  right for different situations; what differs is the axis of variation.
  - CPU: the *backend* varies — several vendors behind one set of builders,
    so the contract is "any device providing these routines"
    (`B: TRSMDriverAPI<T>`), which also expresses a backend's per-dtype
    gaps precisely (a backend may implement `TRSMDriverAPI<f64>` and not
    `<Complex<f32>>`); a scalar trait cannot, without a device parameter —
    the device-bound design again.
  - GPU: one vendor library behind one device type; the *dtype* varies and
    selects the routine and its FFI atom — said exactly by a scalar trait,
    with no unused device parameter; it is how the vendor library and
    rstsr-cuda's matmul (`CublasScalar`, `CublasGemmScalar`) are organized.
  - What the agent would not copy from the CPU side is not the device
    bound but two things around it: `BlasDriverBaseAPI<T>` pins
    `Raw = Vec<T>` (that pin, not the device bound, is why `DeviceCuda`
    cannot implement the traits → the twins), and
    `BlasDriverAPI`/`LapackDriverAPI` are all-or-nothing bundles (a
    backend implementing one routine must implement the whole list to get
    any builder). A device-bound trait with neither would have admitted
    CUDA directly. Not re-proposed (D1 stands).
  - Taken from the CPU side instead: the driver *method signature* (D44).
  No change requested by the owner.
- **O3 — open: `flip_trans`.** Owner: *"Is there other ways to do this?
  You also noticed that this function is already defined elsewhere, so
  probably can use them; or at least in a utility place, not directly in
  trsm.rs. We will have future functions here and some of them will use
  this kind of flip."* → Done now: the twin is in `linalg/util.rs` (the
  CPU's own `T: Clone` bound; diffs identical). Proposed: move the CPU's
  `flip_trans` into `rstsr-core` and re-export it from blas-traits — the
  phase-1 pattern for `overwritable_convert`/`get_output_order`; this
  reverses D33's *"`flip_trans` stays"* whose reason ("only the CPU
  builders use it") the twins removed. The alternative, a
  `rstsr-cuda → rstsr-blas-traits` edge, stays against D33. The owner's
  go needed (it touches `rstsr-core` and `rstsr-blas-traits`).

## O3 closed, O2 re-measured (2026-12-04 night)

- **D45 — `flip_trans` moves to `rstsr-core`.** Owner: *"Okay. Transfer
  the flip_trans."* → `rstsr-core/src/tensor/manipulation/flip_trans.rs`
  (body byte-identical; a docstring added, the CPU one had none;
  `exports`-only like `get_output_order`, not in the user prelude).
  `rstsr_blas_traits::util::util_tensor` keeps a `pub use` at the old
  path, so `trsm`/`gemm`/`gemv` are untouched; the CUDA twin is deleted.
  This reverses D33's *"`flip_trans` stays"* (its reason — only the CPU
  builders use it — was removed by the twins). Tree: `patches/0008`.
- **O2 — the owner asked for detail; re-measured first (PROBES P9b).** The
  "55 µs of host time" is device time; a `POTRF` call costs the host
  ≈ 19 µs and the device ≈ 54 µs + 9 µs for n ≤ 64. Options and the
  recommendation in PLAN §13; still the owner's call, now only material
  for `trsm`.

## Phase 5/6 — the owner's words (2026-12-05, verbatim) → D46–D48

- **D46 — O2: the entries keep the CPU shape and land with their tests.**
  Owner: *"we haven't implemented rt::linalg entry for cuda device. I think
  that we keep CPU shape, and this should do together with #1-#3"*
  (the numbered items of README "What is left": the entries, the
  `rstsr-linalg-traits` dependency, the tests).
- **D47 — the fingerprints are tested through the shared body.** Owner:
  *"Okay. Just note that you are also going to test the fingerprint values,
  either try symlink or directly copy the test and adapt to cuda. You can
  proceed."* → `entry_linalg_cuda`: three shared files by symlink, five
  adapted copies (PLAN §9.1).
- **D48 — no automatic commit (repeated).** Owner: *"Also note, you are not
  automatically commit."* The phase-5/6 tree was saved as `patches/0009`.
  **The instruction came 2026-12-05:** *"Okay. You can proceed to git commit
  now. Also, you can show me on what's remaining for this task."* → six
  commits `23884dc..5959ea7` on `ee0fdb4` (four fixes, the entries, the
  tests), the range equal to `patches/0009`. The same "Okay" answered the
  `solve_general` situation (three options offered): option 1 — the
  residual stays, the symlinks return when CUDA has `solve_general` — is
  taken as the default.

Agent's calls inside D46/D47, flagged for the owner's review (not settled):

- the stack index of a failed slice travels in a thread-local
  (`poison::with_slice_index`), because the shared stack helpers take a
  closure that has no parameter for it;
- the entries lived at `linalg/blas_impl/<entry>.rs` with
  `linalg/ref_impl_blas.rs` beside them — *settled, D49 below*;
- `rstsr-linalg-traits` is an unconditional dependency of `rstsr-cuda`;
- `poisoned`/`poisoned_f` reach the user as `rt::cuda::poisoned_f` (no
  `rt::cuda::linalg` module).

## Placement — the owner (2026-12-05, verbatim) → D49

> "Placement. `linalg/blas_impl/` rather than flat `linalg/<entry>.rs`.
> Rename to func_impl."

- **D49 — the entry directory is `linalg/func_impl/`.** Done in the
  `patches/0009` tree: `func_impl/{cholesky,cho_factor,cho_solve,
  solve_triangular}.rs`, the module docs and `linalg/doc.md` updated; lib
  170, linalg filter 10, conformance 35, clippy/fmt/`docs` clean. The
  *function* names keep the CPU's `blas_impl_*_f`, so that a twin differs
  from its source `rstsr_linalg_traits::blas_impl::<f>` in no identifier —
  flagged for the owner.

## The lean host path — the owner (2026-12-05 evening, verbatim) → D50

> "Well okay, I think that we revert the current code, I still feel keep
> CPU shape at now is still important issue."

- **D50 — the lean host path of the `potrf` entries is dropped; the entries
  keep the CPU shape** (D46/O2 (a) stands). The `rstsr` working tree on
  `261203/cuda-linalg-w1` was restored to `5959ea7` (clean; linalg
  conformance 35, linalg develop tests 12, fmt clean afterwards). The
  change and its numbers stay on record — `patches/0010`, PROBES P13,
  `bench/results/run-2026-12-05-lean/` — for a later wave: it brought the
  entry loop to the floor of the bare `potrf` call (2.8–3.9× on 16 × 16
  f32 stacks), and the price was the entries' loop shape. For stacks of
  small matrices the wave-2 candidate remains a batched `potrf` entry
  (68–130×); the `trsm` loops are device-bound (3 µs of host per slice) and
  need nothing.

## Simplification review — the owner (2026-12-05 evening, verbatim) → D51, O4–O12

> "Well from this branch deviation of main, do you think you can make
> refactor or simplification without correctness change? Note that parity
> to CPU on implementation is still a requirement currently, and all tests
> should still pass.
> Also note that we can review the decisions. These decisions are not fixed,
> the entire cuda has not been released, and you can make changes on them."

- **D51 — the branch's recorded decisions are open to revision before
  release.** Parity to the CPU implementation stays a requirement (the
  twins), and every test must keep passing; a simplification may change a
  machine-layer decision or an API surface. Review round 2 (four read-only
  reviews: machine layers and PR 1, the linalg tier, the tests, the
  decisions; PLAN §11.2) first turned up a **defect** — the NaN fill did not
  hold for f32 and c32 (PROBES P14), fixed as `patches/0013` — and then
  proposes the following, **each waiting for the owner's word**:

| item | proposal | touches | size |
|---|---|---|---|
| **O4** | drop the cuSOLVER workspace-size cache and its `MathMode`; query per call (a host call of 0.016–0.15 µs, P9b; the key was the P10 defect and omits `lda`) | D16, the D26 clause | ≈ −180 lines, −14 public items |
| **O5** | the info policy in its wave-1 shape: one info slot (no batch axis, no offsets upload), plain D2H reads instead of a gather kernel, one `report()` call in the `potrf` twin | D12/D24, implementation only | ≈ −130 lines, 3 allocations fewer per call |
| **O6** | drop `InfoRule`: `NegativeOnly` has no producer, and the CPU `map_lapack_info` has one rule | D39 ("name + rule") | −25 lines |
| **O7** | drop the infallible `rt::cuda::poisoned()`: no caller, no test, and it reports a read error as "no failure" | D24 (API) | −6 lines |
| **O8** | `cusolver_wrap` → `pub(crate)` like `cublas_wrap`; `stream::cusolver()` and the `info`/`poison` internals private | D15 | −15 public items |
| **O9** | cudarc's `cusolver::safe::DnHandle` instead of the hand-written `CusolverHandle`; `GemmEx` through `with_math_mode(.., None, ..)` and a private lock | D15, D17 | −52 lines |
| **O10** | the five copied conformance files (2 040 lines) → symlinks, by routing six `Vec`-only idioms of the shared body through the per-dtype `mod.rs` seam (+≈50 lines there, compiled by five BLAS crates) | ADR-0012 §6 (test policy) | −2 000 lines in this crate |
| **O11** | the `trsm` pedantic pin: keep it with the missing test, or drop it (2 fewer cuBLAS calls per solve; no in-crate observable effect) | D26 | ±40 lines |
| **O12** | the `alloc_trace` tests run in no documented command and no CI job: add `--features alloc_trace` to the tier-3 workflow | — | CI |

## Review round 2 — the owner's answers (2026-12-05, 19:59, verbatim) → D52

> "Okay.
> - You can proceed the fix and commit this.
> - You can make the 6 rows, not auto commit this.
> - Wait on additional decision."

- **D52 — the NaN-fill fix is committed (`22153ad`); the six recommended
  rows are made and left uncommitted (`patches/0014`, 27 files, +374/−759);
  everything else waits.** The six rows were the table of the report: O4
  (the cache and the cuSOLVER `MathMode`), O5 (the one-slot info policy),
  O9 (cudarc's `DnHandle`, `GemmEx` through `with_math_mode`), O8
  (`cusolver_wrap` crate-private), the twin leftovers and the test helpers.
  Open for the owner: O6 (`InfoRule`), O7 (`poisoned()`), O10 (symlinked
  conformance body), O11 (the `trsm` pin), O12 (CI), and the PR 1 prelude
  question. Outcome in PLAN §11.2.

## The commit word (2026-12-05, 20:45, verbatim) → D53

> "Okay. You can git commit this."

- **D53 — the six rows are committed.** Two commits, each green on its
  own: `03a016f` "rstsr-cuda (refactor): simplify the cuSOLVER layer and
  the info contract" (24 files, +218/−524; it also removes the old
  `test_cusolver_wrap.rs`, which cannot compile against a crate-private
  module) and `f750ad7` "rstsr-cuda (test): share the linalg test helpers"
  (5 files, +159/−236). Branch `261203/cuda-linalg-w1` head `f750ad7`,
  tree clean, nothing pushed, no PR. The open items are unchanged: O6,
  O7, O10, O11, O12 and the PR 1 prelude question.

  *Both commits verified separately.* `03a016f` from a `git archive` export
  (the old test files against the new sources): check under three feature
  sets, linalg conformance 35, `entry_develop test_linalg` 11 (13 under
  `alloc_trace`), lib 172, `entry_row_cuda` 249, clippy all-features clean.
  `f750ad7` is the tree the full gate ran on. **Export trap:** the
  conformance suite reads the git-ignored `.npy` files of
  `rstsr-test-manifest/resources/`; without them copied in, 31 of 35 tests
  fail with `NotFound` at `rstsr-test-manifest/src/lib.rs:78` — a false red,
  not a regression.

## Two more rows (2026-12-05 night, verbatim) → D54

> "You are going to try drop InfoRule, drop trsm pedantic pin. Not auto
> commit."

- **D54 — O6 and O11 are done in the working tree, uncommitted
  (`patches/0015`, 7 files, +28/−57).** *O6:* `InfoRule` is gone; a nonzero
  `info` is a failure in the kernel and in `report()` (the rule comes back
  with `getrf`, if ever). *O11:* `trsm` asks for no math mode; PROBES P15
  shows the pin was inert (bit-identical under default, pedantic and TF32).
  Full gate green on the result. Still open: O7 (`poisoned()`), O10
  (symlinked conformance body), O12 (CI) and the PR 1 prelude question.

## The commit word (2026-12-05, 21:12, verbatim) → D55

> "Okay. Proceed to git commit."

- **D55 — O6 and O11 are committed, as two commits** (each an independent
  decision, revertible alone): `f6fef79` "rstsr-cuda (refactor): drop
  InfoRule, a nonzero info is a failure" (4 files, +15/−47) and `9d2ffcd`
  "rstsr-cuda (refactor): drop the trsm pedantic math pin" (4 files,
  +13/−10). Branch `261203/cuda-linalg-w1` head `9d2ffcd`, tree clean,
  nothing pushed, no PR. `f6fef79` was checked to compile under three
  feature sets from an export (the GPU gate ran on the final tree, which
  differs from it by the `trsm` mode argument and three doc files). The
  open items: O7, O10, O12 and the PR 1 prelude question.

## The experiment word (2026-12-05, 21:25, verbatim) → D56

> "> the symlinked conformance body
> You can try that out."

- **D56 — O10 is tried and it works; uncommitted (`patches/0016`, 19
  files, +319/−2228) — the owner decides.** All five copied conformance
  files are symlinks now. The shared body is device-neutral (one device
  read per tensor, `storage().as_ptr()`, owned uploads) plus two hooks in
  the per-dtype `mod.rs` (`raising_device`, the solve oracles); CUDA's two
  real `func_*/mod.rs` provide them. Green on both sides (CUDA gate;
  OpenBLAS `tests_linalg_func` 403 → 403 with an identical test list).
  What it costs: +86 net lines in the shared conformance body, which the
  four BLAS crates compile; and a policy remark for `rstsr-agents` — a
  non-BLAS device runs the linalg conformance body through two hooks,
  where ADR-0012 says it skips the conformance bodies. Details in PLAN
  §11.2. Still open: O7, O12 and the PR 1 prelude question. (Its
  `Vec`-returning helpers were reshaped into tensors by D57.)

## The reshaping word (2026-12-05, 22:06, verbatim) → D57

> "I may suggest to convert to host (like DeviceCpuSerial) as tensor, instead
> of some `Vec<Vec<T>>`; I mean functions like `host_rows` and `host_nd` like
> this is suggested to change."
>
> "Also, you can see if such kind of test can be simplified in code."

- **D57 — the host side of the seam is a tensor, and the element loops are
  tensor statements.** `host(&t)` returns a row-major owned
  `DeviceCpuSerial` tensor (the `Vec<Vec<T>>` helpers are gone);
  `check_factor_triangle` is an `rt::allclose` of the called triangles; the
  other-triangle loops are one-line assertions. The five shared test files
  end 70 lines shorter than at HEAD (the shared body +26 net with its
  helpers and hooks). Green again on both sides (CUDA gate; OpenBLAS 403 →
  403). Still uncommitted as `patches/0016`; the owner decides.

## The third word (2026-12-05, 22:39, verbatim) → D58

> "Well since these are just one liners, is that possible not to use wrapper
> function, but simply call them? You are going to make lightweighted tests,
> not full tests."

- **D58 — no device hooks in the shared body; light dedicated files on CUDA
  where the shared tests need what it lacks.** Uncommitted as
  `patches/0017` (12 files, +283/−1804). The shared body is HEAD but for
  three lines of `func_f64/cholesky.rs` (its two storage reads through
  `into_shape([..]).to_vec()`). CUDA symlinks `cholesky` and
  `solve_triangular` (both dtypes) and `mod.rs`; `cho_factor`/`cho_solve`
  are dedicated light files (602 lines for four; 2 040 lines of copies at
  HEAD): golden fingerprints, the mutable input kinds, the errors, a
  residual, written as tensor statements on the device. CUDA's linalg entry
  35 → 21 tests; `entry_develop` 214/217 unchanged. Green on both sides
  (CUDA gate; OpenBLAS 403 → 403). Details in PLAN §11.2. Still open: O7,
  O12 and the PR 1 prelude question.

## The fourth word (2026-12-05, 23:15, verbatim) → D59

> "Well I think that you are going to revert last edit. Still let the
> linalg_func tests to be symlinked."

- **D59 — shape 3 is reverted; the tree is shape 2 again (`patches/0016`:
  the five files symlinked, the two hook functions in the per-dtype
  `mod.rs`).** Applied `git apply -R patches/0017` (lands on HEAD) and
  `git apply patches/0016`; the tree's diff is byte-identical to the patch.
  CUDA linalg 35, `entry_develop` 214, clippy, fmt; OpenBLAS clippy and
  fmt clean. The hooks the owner questioned in D58 are back with the shape
  that carries them; whether to trade them for a BLAS-only shared file is
  put to him. Still uncommitted; still open: O7, O12 and the PR 1 prelude
  question.

## The answer to the wrapper question (2026-12-05, ~23:30) → D60

Question put: with the two files symlinked unchanged, the three BLAS-only
calls need either the hooks or their own file — (1) move the four checks to
a BLAS-only shared file (one new file per dtype, ten symlinks in the five
BLAS crates, +2 tests per dtype there), or (2) keep the two hook functions.

> Selected: "Keep the two hook functions"

- **D60 — the hooks stay; `patches/0016` is the final shape of O10.** Five
  shared files symlinked on CUDA, the host-tensor seam, the simplified
  element loops, and the two hook functions (`raising_device`, the solve
  oracles) in the per-dtype `mod.rs`. The BLAS crates' test layout is
  untouched beyond the shared body's own edit (+26 net lines). It remains
  uncommitted on `9d2ffcd`; the commit decision is the owner's. Still open:
  O7, O12 and the PR 1 prelude question.

## The commit word (2026-12-05, ~23:40, verbatim) → D61

> "Okay. You can commit this change."

- **D61 — O10 is committed, in the two commits suggested with it.**
  `bc3e2ea4` `rstsr-blas-traits (test): make the Cholesky conformance tests
  device-neutral` (8 files, +220/−194) and `92bc4561` `rstsr-cuda (test):
  symlink the linalg conformance body instead of copying it` (11 files,
  +104/−2124), on `261203/cuda-linalg-w1`, with the co-author trailers. The
  range equals `patches/0016` byte for byte; the tree is clean; nothing
  pushed (a push needs its own word; the fork remote is `ajz34`). Still
  open: O7 (`poisoned()`), O12 (CI for `alloc_trace`) and the PR 1 prelude
  question.

## Review round 3 — the owner's decisions (2026-12-06, verbatim) → D62

A third read-only review of the branch at `92bc4561`, two axes in parallel
(the ecosystem's documented standards; this plan and its decisions), each
point re-reviewed before it was reported; its kept rows went to the owner as
three decisions.

> (PR 1 prelude question) "Not change, stay and accept them."
>
> (O7 `poisoned()`) "Not delete it, let it be infallible parity of
> `poisoned_f`."
>
> (the three new `doc.md` files) "Wire into docstring.
> You can proceed to fix."

- **D62 — the three open questions are settled; the review's kept rows are
  fixed (`patches/0018`, 18 files, +168/−192, on `92bc4561`;
  committed on D64).** (1) `overwritable_convert*` stay in
  `rstsr_structs`, hence in the `rstsr::prelude::*` root glob: accepted; the
  PR 1 prelude question is closed. (2) `poisoned()` stays as the infallible
  twin of `poisoned_f`; O7 is closed. (3) `cublas_wrap`, `cusolver_wrap` and
  `linalg` carry their `doc.md` as the module docstring
  (`#![doc = include_str!("doc.md")]`, the `matmul` / `einsum` pattern);
  `cargo doc` with `-D warnings` is clean (the `linalg` path table links its
  modules).

  **A defect, fixed:** the `tril`/`triu` generic-floor kernel (`kernels/tri.rs`,
  neither matrix axis unit-strided) kept the wrong triangle —
  `keep_lower ? d >= 0 : d <= 0` against the CPU's `j − i − k ≤ 0` for `tril`,
  so `tril` and `triu` came out swapped — and decoded `(i, j)` row-major
  under a column-major walk (square inputs: the sign of `k` flipped;
  non-square: scrambled). No test reached it: `rt::tril((&view, k))` makes
  the input contiguous first (the `(TensorView, isize)` overload), so the
  cells commented "generic floor" ran the line form. Reachable through
  `(TensorMut, isize)` / `(Tensor, isize)` on a doubly-strided operand; the
  linalg entries were unaffected (their operands always carry a unit stride).
  Fixed: the CPU predicate, and an `(i, j)` decode that follows the walk.
  The `col_major` argument of the generic kernel was never a correctness
  need — it only chooses which axis consecutive threads step along, hence
  how dense the writes are — but the original decode was row-major under
  both walks. It stays, now chosen from the operand's own strides (walk the
  axis with the smaller stride, not the device order); under the column walk
  the matrix axes are the slowest two, so the decode counts the batch
  positions first (`i + nrow·j = lin / (total / (nrow·ncol))`), under the
  row walk they are the fastest two (`lin % (nrow·ncol)`). Tested through a
  doubly-strided `view_mut` — `[3, 2]` of `[6, 6]` and `[2, 3, 2]` of
  `[2, 6, 6]` (non-square, with a batch axis), both layout orders, both
  devices — from the moderate-`k` test **and** the extreme-`k` test: the
  extreme cells clamp `k` to `±3` for a `[3, 2]` slice and are all-or-nothing,
  so they catch an inverted predicate but not a mis-decode (a mutation run
  showed exactly that: predicate → red, decode → green until the moderate
  `k` cells were added, batch count → red, walk by the device order instead
  of the strides → green, as expected). The two cells formerly mislabelled
  "generic floor" now say what they run (the line form: the view overload
  makes the input contiguous first).

  The other rows: the `alloc_trace` witness counted a refused allocation
  (incremented before the fallible steps; `clone_f` counts after success) —
  counted once the buffer exists, with a test; the `potrf` workspace size is a
  checked `usize::try_from`, and the `≥ 1` floor reaches the call as well as
  the allocation; `InfoSlot.what` → `routine` (the CPU's `map_lapack_info`
  name, and `LinalgPoison.routine`); `outer.rs`'s module doc no longer
  describes `cross` (in `cross.rs` since 3a); `get_output_order` is no longer
  re-exported from `util_tensor` (not an old path: on `main` it was a private
  glob import there); `stacked` / `stack_tensor` moved into the shared
  `linalg_func/mod.rs` as one generic pair, so the four per-dtype `mod.rs`
  carry a re-export line and the CUDA two their hooks only (the owner's
  hint applied: `into_contig(ColMajor)` for `to_contig_f(..).unwrap()
  .into_owned()`, likewise in `spd_f64`; `v.to_vec()` stays, since the
  borrowed-slice `asarray` is a zero-copy view for `Raw = Vec<T>` devices
  only);
  `cusolver_wrap/doc.md`'s re-export line and its "wave 1" corrected. Drafts:
  ADR-0013 §2, the skill's §2 and `linalg/doc.md` gain the two `ref_impl_blas`
  rows (`with_blas_num_threads`, `conj_elem`); PR-1.md no longer claims
  `T: Clone` was dropped from `solve_stack_f`.

  Gate on the result: CUDA `--lib` 172, `entry_develop` 218 under
  `alloc_trace`, `entry_linalg_cuda` 35, `entry_row_cuda` 249; OpenBLAS
  `lapacke` `tests_linalg_func` 403/403; BLIS / KML / MKL / AOCL `cargo check
  --all-targets`; clippy (CUDA `alloc_trace`, OpenBLAS `lapacke`), fmt,
  `--features docs`, `cargo doc -D warnings`, stable `cargo check
  --all-targets` — all clean.

  Dropped on re-review (too small, or a documented decision): the `*Scalar`
  trait names, `with_math_mode(.., None, ..)` as the bare lock, the `task`
  closure residue of the ref impls, the error style of `rstsr_raise!` and
  `ok_or_else`, the NaN fill without a poison slot (a documented
  degradation), the builder-level layout matrix (superseded by the shared
  body, §9.1), a `doc_draft` twin for `get_output_order` (a device internal).
  Relayed, not in this diff: three stale places in `rstsr-agents` —
  `lapacke-translation` §1 (the `util_*` paths), `rules/testing.md` "CUDA
  (future)", `test-device`'s "a non-BLAS device skips the conformance bodies"
  — for commit-plan row 13; commit `167aebc3`'s body cites "probe P8" /
  "wave 2" (not amendable). Still open: O12 (CI for `alloc_trace`).

## The i32 refusal test — the owner (2026-12-06, verbatim) → D63

> "I may think that such kind of unittest is too verbose; the code can tell
> enough, not needed to add a long unittest."

- **D63 — the `i32` refusal unit tests of `trsm`/`potrf` are dropped** (two
  in-crate tests added in the morning for PLAN §9 item 9). The `?` on
  `i32::try_from(..)` at the FFI boundary is its own documentation; item 9
  is closed that way. `patches/0018` refreshed (CUDA `--lib` back to 172);
  the kernel fix, its `view_mut` cells and the witness test stay (a
  regression test of a fixed defect).

## The commit word (2026-12-06, ~14:10, verbatim) → D64

> "Okay. You can make a git commit on this."

- **D64 — review round 3 is committed, in six commits on `92bc4561`, with
  the co-author trailers:** `856ae19b` `rstsr-cuda (fix): zero the right
  triangle in the tril/triu generic floor` (the kernel and its `view_mut`
  cells), `2566b410` `rstsr-cuda (fix): count a refused allocation as none
  in the alloc_trace witness`, `20ad99da` `rstsr-cuda: wire the layer docs
  into the module docstrings`, `d643131f` `rstsr-cuda (refactor): checked
  potrf workspace size, InfoSlot names its routine`, `5cb15941`
  `rstsr-blas-traits (test): share stacked and stack_tensor once in the
  linalg body`, `4131f5c5` `rstsr-blas-traits (refactor): drop the
  util_tensor re-export of get_output_order`. The range equals
  `patches/0018` byte for byte; the tree is clean; nothing pushed (a push
  needs its own word; the fork remote is `ajz34`). The trailer name follows
  the skill's script (`DeepSeek Harness`), the earlier commits of the
  branch spell it `Deepseek Harness`. Still open: O12 (CI for
  `alloc_trace`) and the `rstsr-agents` landing (row 13, with the three
  stale places named in D62).

## Review 2026-12-07 — the accepted `rstsr-blas-traits` edge

- **D65 — the `rstsr-cuda → rstsr-blas-traits` edge is accepted (owner,
  2026-12-07).** D33's "no BLAS dependency" and O3's "the alternative edge
  stays against D33" are superseded: `CudaBlasFloat: BlasFloat` needs the
  scalar marker, and re-exporting it from `rstsr-linalg-traits` would move
  the same dependency one crate along. The edge is a marker-only use (the
  comment in `Cargo.toml` says so), and ADR-0013 §1 now records it as
  accepted rather than forbidden. D45 (the `flip_trans` move) is unchanged.

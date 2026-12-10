# D — tests, ratchets, and the test side of the fix pass (reviewer `d-tests-ratchets`)

Subject: branch `261209/cuda-linalg-rest`, HEAD `b5680199` ("document the X workspace query and
pinned host policy"), fixed point `main` = `9d01ef62`. Post-round-1 commits under review:
`f45a94ee` (R-1, R-2/R-3), `d079abcf` (F-1), `0735ccd4` (R-4..R-33), `c47defa3` (R-25/R-26),
`b5680199` (R-25/R-26 docs).

Scope: `crates-device/rstsr-cuda/tests/**` (entry binaries, symlink sets, `tests/README.md`);
`rstsr-blas-traits/src/blas_tests_impl/**` changed by the branch; the dedicated `func_{f64,c64}/mod.rs`
hooks; symlink sets of `rstsr-cuda` and `rstsr-openblas`; and (read-only) the round-2 gate logs in
`round2/lead/gates/`.

Method: static only (`read`/`grep`/`git`/`python3`); the lead owns cargo and the GPU, so **nothing
here was re-run by me**. "repro" below means I replicated the *logic* of a test in Python or
hand-evaluated a plan; it never means a cargo test run. Gate counts are quoted from
`round2/lead/gates/*.log` (all green at HEAD; `ALL-DONE` present, `openblas_linalg_dyn` 409).
Round-1 records were treated as inputs, not truth; every claim below was re-read at HEAD.

## Findings

### D1 — the statement ratchet's `ref_impl_blas` row asserts neither the function set nor any body (prior R-7)
- file:line (HEAD b5680199): `crates-device/rstsr-cuda/tests/entry_develop/test_statement_parity.rs:41-45`,
  `:694-698`, `:917-948`, `:957-964`; module doc `:1-9`.
- category: tests
- severity: medium
- confidence: confirmed (read; my Python replication of the test's own `pub_fns` regex gives
  CPU 58 / device 20 pub fns, 17 common, 3 device-only, 41 CPU-only, and the row compares none of
  them).
- prior: R-7 / L-3, L-4, KT-2, KT-3 (FIXED_INCOMPLETE)
- evidence:
  - The row is `Pair { cpu: "rstsr-linalg-traits/src/ref_impl_blas.rs", dev: "src/linalg/ref_impl_blas.rs", exceptions: &[] }`
    (`test_statement_parity.rs:694-698`), and `:45` puts that dev path in `NAME_ONLY`.
  - The doc says the opposite of the code (`:41-44`): *"Pairs checked by public-function coverage
    only, not by a statement diff … the function set is the ratchet."* The module doc says
    *"A drift on either side fails here (an unlisted difference), and so does a stale row"*
    (`:1-9`).
  - In the test body, the CPU→device name loop is explicitly skipped for this pair:
    `if !NAME_ONLY.contains(&pair.dev) && !dev_fns.iter().any(...)` (`:926-933`), then
    `if NAME_ONLY.contains(&pair.dev) { continue; }` (`:936-938`). The `continue` skips the
    device→CPU name check (`:941-948`), the hunk loop and the stale-exception check (`:957-964`).
  - What is left for the row: the empty-body guard passes because both files have `pub fn`s
    (`:917-924`), and `every_device_entry_and_builder_has_a_parity_row` (`:971`) asserts the two
    files exist. Net: "the file has at least one `pub fn`".
  - Consequence for the aggregate's own verify line ("delete a line from `ref_impl_det_f` /
    `slogdet_f`; the suite must fail"): deleting or renaming any of the 20 device `pub fn`s,
    or any of the 41 CPU-only names, cannot fail this suite.
- why wrong / impact: `ref_impl_blas.rs` is where the new R-1/R-8 semantics live (det/slogdet,
  the per-slice inv/lu/ldl/cho_solve helpers). Its behaviour is covered by the 206-test shared
  body, so this is not a live wrong result; the impact is that the branch's *declared* guard for
  its most deviating twin file does not exist, and the fix pass records R-7 as fixed on the
  strength of that guard. A future edit that keeps the behaviour tested but drifts the twin text
  (e.g. losing a documented write-back order in `ref_impl_lu_factor_f`) is invisible to both
  ratchets.
- fix: either (a) implement what `:41-44` says: add a name-set comparison mode for `NAME_ONLY`
  pairs — CPU-only names into `ABSENT_FUNCTIONS` (41 entries: the matrix-function/eig/schur/lstsq
  helpers) *and* a new device-only declaration for `ref_impl_eigh_generalized_f`,
  `ref_impl_eigh_f`, `ref_impl_det_f` (the current `ABSENT_FUNCTIONS` machinery has only the
  CPU→device direction, so the row cannot be enabled as-is); or (b) keep existence-only and
  reword `:41-45` and `:1-9` so the ratchet does not claim a comparison it does not make.
  Either way add the guards the fix spec asked for and that N12 lists: reject duplicate `PAIRS`
  rows, require each non-`MACRO_ONLY` row to compare at least one line, and assert exception
  `reason` strings non-empty (the path ratchet has all three properties, see below).
- verify: rename `ref_impl_det_f` to `ref_impl_det_x` on the device side (and fix callers) →
  the suite must fail in the name mode; add a duplicated `Pair` row → the suite must fail;
  delete one line from a `ref_impl_det_f` *statement* → still passes under a name-only design,
  which is why the doc wording must change with (b).

### D2 — R-9's complex cells do not reach the split, the thread combine or the warp combine, and the test comment says they do (prior R-9)
- file:line: `crates-device/rstsr-cuda/tests/entry_develop/test_reduce_complex.rs:180-243` (doc
  comment `:180-183`, cells `:195-241`); plan rules `src/kernels/reduce_plan.rs:265-308`,
  `src/kernels/reduce_unary.rs:559`, `:509-517`, `:606-654`; pair combine
  `src/kernels/reduce_pair.rs:273`.
- category: tests
- severity: medium
- confidence: confirmed (read; the geometry below is hand-evaluated from the actual rules — no GPU
  run. The rules are also pinned by `reduce_plan.rs` unit tests, e.g. `[4096,4096]` full sum →
  `split=512` at `tests_k::full_reduction_fills_one_block_per_contracted_slice`).
- prior: R-9 / KT-5 (FIXED_INCOMPLETE)
- evidence: the new test's own comment (`:180-183`) claims *"a 64-element fold crosses the
  32-lane stage-2 boundary, 4096 splits across threads, and eight outputs take the warp
  combine"*. Evaluate `choose_lanes`/`choose_split`/`combine_geometry` for the three cells:
  - `[64,64]` c64 full sum (`:188-200`): `n_contract = 4096`, `n_out = 1`, `con_step = 1` →
    `lanes = contracted_lanes(4096,1) = 256`, `outputs_per_block = 1`, `groups = 1`; the gate
    `n_contract.saturating_mul(n_out) < 1<<20` is **true** (4096 < 1 MiB) → `choose_split`
    returns `(1, 4096)` (`reduce_plan.rs:302-303`). So `split = 1`: no partial buffer, no
    `*_COMBINE` launch (`reduce_unary.rs:606-654` guarded by `if split > 1`). The U4 unroll *is*
    real (`chunk = 4096 >= 4*lanes`, `reduce_unary.rs:559`) — that part of the claim holds.
  - `[8,8]` sum (`:212-220`): `lanes = 64 > 32` → stage-2 entry template is real. This claim
    holds.
  - `[4096,8]` axis-0 sum (`:223-241`): keep axis is the unit axis, so `choose_lanes` returns
    `Some(_) if keep_unit => 1` (`reduce_plan.rs:284`); `groups = ceil(8/256) = 1`;
    `n_contract*n_out = 32768 < 1<<20` → `split = 1`. No split, and `combine_geometry` needs
    `split > 32` (`reduce_unary.rs:511`) → no warp combine. This claim is false.
  - The R-9 fix spec's "4096 contracted → split + thread combine" cannot work: `choose_split` is
    gated off by `n_contract * n_out < 2^20` (`reduce_plan.rs:300`), which every shape with a
    4096-element contraction satisfies (at most 4096·8 = 32768). The fixture must be *enlarged*,
    not reshaped, as below.
- why wrong / impact: the c64-specific parts of the combine stage are `rstsr_cshfl_down` on the
  Complex struct plus `rstsr_cadd`-style combine math; the f64 fixtures in `test_kernels.rs`
  render both combine templates, but only for scalar shuffles. A c64-only combine regression
  (e.g. the shuffle step moving the real part twice, or the pair combine's `Σ|x|²` slot) would
  pass every gate: no cell renders `REDUCE_UNARY_COMBINE` or `REDUCE_UNARY_COMBINE_WARP` with
  `TAcc = rstsr_c64`, and none renders `REDUCE_PAIR_COMBINE(_WARP)` with a complex operand.
  `test_reduce_complex.rs` also has no >32-contracted pair (`var`/`std`) cell, so the pair split
  paths are equally unrendered for complex.
- fix: two cheap cells, both with the existing `close_c64`/length asserts, and the plan geometry
  was chosen so the split really happens:
  - thread combine: `[1024, 2048]` c64, `sum_axes(axis=1)` (32 MiB) → `n_contract = 2048`,
    `n_out = 1024`, `lanes = 32`, `groups = 128`, `split = 4`, `chunk = 512`, `combine_geometry`
    returns the thread combine (n_out > 8);
  - warp combine: `[131072, 8]` c64, `sum_axes(axis=0)` (16 MiB) → `n_contract = 131072`,
    `n_out = 8`, `lanes = 1`, `groups = 1`, `split = 512` → `n_out <= 8 && split > 32` → warp
    combine;
  - pair: the same two shapes with `var_axes` (complex operand, complex accumulator pair,
    `f64` output) to render both pair combine templates;
  - add `REDUCE_UNARY_COMBINE_WARP`/`REDUCE_PAIR_COMBINE_WARP` to the token-test whitelists
    (`test_kernels.rs:775-783` and `:533` render only the entry/thread templates; the runtime
    cells render the warp ones, but the token test's whitelist claims completeness).
  Also pin the geometry in `reduce_plan.rs` unit tests (no GPU needed) so the fixture cannot
  silently drift back to `split = 1`. Note the 4096-contracted claim of R-9 in the aggregate
  should be corrected: `4096×1` cannot split by construction.
- verify: run the two new cells; then temporarily replace the complex combine's add with a
  subtract (or the shuffle's field mapping) — the new cells must fail while the old suite would
  not have noticed.

### D3 — empty-system coverage is narrower than the fix claims, and the new test's docstring describes an early return that does not exist (prior R-33)
- file:line: `crates-device/rstsr-cuda/tests/entry_develop/test_linalg_entries.rs:1364-1398`
  (doc `:1364-1365`, body `:1366-1398`); entries `src/linalg/func_impl/det.rs:33-65` (no empty
  branch); `src/linalg/ref_impl_blas.rs:411-430` (`det` does have the `n == 0` identity return)
  and `:510-524` (`ref_impl_inv_f` has none: a 0×0 slice is passed to GETRF+GETRI).
- category: tests
- severity: low
- confidence: confirmed (read)
- prior: R-33 / KT-13 (FIXED_INCOMPLETE)
- evidence:
  - What exists: 0×0 `det`/`slogdet`/`inv`/`ldl`/`solve_general`/`solve_symmetric` (values
    1/(1,0), empty shapes) and a RowMajor `[0,3,3]` det/slogdet/inv + `[0,3,1]` solve, plus one
    final `poisoned_f(...).is_none()` (`:1372-1396`).
  - What R-33/N5 asked for and is missing: `[2,0,n,n]`, `[n,n,0]` (the ColMajor empty batch —
    the whole test never calls `set_default_order`, so only the device default order is covered),
    `[2,3,0,0]`, and an empty-batch cell for `solve_symmetric` and `ldl` (`ldl` is covered
    indirectly by the shared body: `func_f64/ldl.rs:427-441` has 0×0 *and* empty batch on both
    sides; `cho_factor.rs:378-396` similarly). `lu`/`lu_factor` have their own empty cells in
    the shared body.
  - The docstring says *"Empty systems take the entries' explicit early returns: no launch, no
    poison record"*. The stack entries have no empty early return: `blas_impl_det_f` builds the
    stack, converts, allocates `zeros_f(batch_shape)` and loops `0..n` (`det.rs:33-65`, loop at `:58`); for a
    0×0 **matrix** (2-D input, one 0×0 slice) the loop runs once and the early return is inside
    `ref_impl_det_f` (`:411-430`, identity fill before GETRF). For `inv` there is no early return
    at all (`ref_impl_blas.rs:510-524` calls GETRF/GETRI with `n = 0`), so "no launch" is not
    true for that cell and is in any case unasserted (the test cannot observe launches).
- why wrong / impact: the missing ColMajor `[n,n,0]` and middle-zero `[2,0,n,n]` cells are the
  axis-mapping class R-1 was about, and they are exactly the stack-layout cases the new
  `StackLayout::new(.., 2, order)` code has to get right. A zero-batch regression in the
  column-major axis split or in the batch-shape output would pass today (the row-major cells
  would still be green). No evidence the code is wrong — this is a declared-fix/coverage
  mismatch, and the cells are cheap. The docstring overstatement makes the guard look stronger
  than it is.
- fix: loop `[RowMajor, ColMajor]` over a small table of shapes (`[0,0]`; `[0,3,3]`; `[2,0,3,3]`;
  `[3,3,0]`; `[2,3,0,0]`; solve with `[3,3,0]`/`[0,3,1]`) and all six entries, asserting the
  documented value/shape and the single final `poisoned_f`; reword `:1364-1365` to *"the per-slice
  reference impls' `n == 0` identity returns; the stack loop runs zero times for an empty
  batch"* (or move the CLAIM into the assertion by adding an `alloc_trace`/launch-count witness
  where the feature is on).
- verify: the table cells pass while the output shapes/values are asserted per order; confirm the
  test fails if the batch-shape axis order is swapped for one order (mutation).

### D4 — F-1's guard cannot distinguish fixed-point emulation from a silent native fallback (new; test side of F-1)
- file:line: `crates-device/rstsr-cuda/tests/entry_develop/test_matmul_modes.rs:172-212`
  (`modes_64f`), `:194-203` (fixed-point branch), `:214-233`
  (`fixedpoint_mantissa_bits`); fixture proposal `NEXT-FIXTURES.md` N6/N7/N8.
- category: tests
- severity: medium
- confidence: confirmed (read)
- prior: new (test side of F-1, fixed in `d079abcf`; no prior R id)
- evidence: in the `cfg!(cublas_fixedpoint_math)` branch each route is compared **against the CPU**
  with `check_f64(..., 1e-9)` (`:196-198`). The original F-1 failure mode is the opposite: the
  `cublasGemmEx` route accepted `EmulatedFixedPoint` but executed native FP64 (exact), i.e. its
  CPU error would be ~1e-16 — comfortably inside the 1e-9 absolute check. The comparison that
  distinguishes the routes (`rel_err(classic, ex) <= 1e-12`, N6) is absent, as are N7's
  shape/broadcast/transpose cells under the forced Ex mode. N8's 12.6 run is also not in the
  round-2 gates: `gates.sh` runs only `cargo check -p rstsr-cuda --features cuda-12060`
  (`check_cuda_12060.log`), so the `else` arm that asserts the pre-13.0 error text
  (`test_matmul_modes.rs:199-203`) is compiled but never executed.
- why wrong / impact: F-1 was the post-review finding in this area; its whole signature (an
  emulated route silently running native FP64) is invisible to the current guard, so a
  reintroduction of the same bug would leave every gate green. F-1's fix is otherwise
  structurally pinned (`gemm_ex` cfg-gated, chain `[cublas, cublasEx]`, Lt declined), which limits
  the reachable regression to a future hardware/library change the record itself allows (aggregate
  F-1 section: "the cfg gate is the binding, not a per-GPU guarantee"). That is precisely the case
  N6 exists to catch.
- fix: add N6 (`200×300×180`, a batched `[4,200,300]` and a wide-range data variant; assert
  `rel_err(classic, ex) <= 1e-12` and each vs CPU `<= 1e-9`), N7 (forced-Ex shapes with
  broadcast/transpose), and make the 12.6 bindings run `modes_64f`/`fixedpoint_mantissa_bits`
  (set `CUDARC_CUDA_VERSION=12060` around a *test* step, not only `check`). N6 is the one that
  would have caught the original "Ex is native" error.
- verify: the N6 cell must pass at HEAD; then temporarily route `cublasGemmEx` through the native
  path (or force `gemm_ex` to call the classic entry) and N6 must fail while the current
  `modes_64f` stays green.

### D5 — R-12's `_dtype` widening does not restore the reported `bool` case and has no test (new; re-evaluation of R-12)
- file:line: `crates-device/rstsr-cuda/src/reduce_ops.rs:374`, `:394`, `:414` (now
  `T: CudaDType`); `src/dtype.rs:29-64` (`CudaDType` macro list: integers, f32/f64, f16/bf16,
  complex — **no `bool`**); CPU reference bound `rstsr-core/src/device_cpu_serial/reduction.rs:531-535`
  (`T: Clone + DTypeCastAPI<TOut>`) with `rstsr-dtype-traits/src/promotion.rs:167-175`
  (`impl DTypeCastAPI<$T> for bool`, instantiated for `f64`); no test in `test_kernels.rs:1052-1085`
  (`reduce_dtype_accumulator` uses f32→f64 only), `test_reduce_complex.rs:111+` uses c64→f64
  (real output).
- category: tests
- severity: low
- confidence: confirmed (read; type-level reasoning, no build run)
- prior: new (R-12 was marked fixed in `0735ccd4`; this re-evaluation is the test-side question the
  round-2 brief asks under R-12)
- evidence: R-12's probe was `bool_tensor.sum_with_dtype::<f64>()`, accepted by
  `DeviceCpuSerial` and rejected by CUDA. The fix changed `T: CudaDType + CudaReal` to
  `T: CudaDType`, but `bool` is not in `CudaDType` at all, so the probe still does not compile on
  CUDA: the reported divergence remains. What the widening does add is complex operands
  (`Complex<f32/f64>` are `CudaDType` but not `CudaReal`), for which the fold template
  `((A) + (@TACC@)(X))` (`kernels/reduce_unary.rs:238`) would try `(double)(rstsr_c64)` and fail
  at NVRTC compile time — the CPU rejects the same call at Rust compile time
  (`Complex<f64>: DTypeCastAPI<f64>` is not implemented), so no valid cross-device program changes
  behaviour, but a CUDA-only generic program can now compile and fail at runtime.
- why wrong / impact: the fix-pass table says "take any `CudaDType` operand" (true) and the record
  says R-12 fixed (not true for the reported case); no test or doc records the remaining
  CPU/CUDA divergence, which is exactly what R-12 asked to be removed or declared. R-12 was not
  assigned to me and I found no live wrong-result path; this is a documentation/claimability gap
  plus missing test evidence.
- fix: pick one of R-12's own two options explicitly: (a) restore bool by adding a dedicated
  `OpSumDtypeAPI<bool, TOut>`/`CudaDType for bool` row (a larger change: bool has no kernel
  arithmetic, so only the `_dtype` cast rows need it), or (b) document the divergence in
  `reduce_ops.rs`/`doc.md` ("bool operands have no CUDA `_dtype` reduce; use `sum_bool`/`count_nonzero`
  or cast on the host") and record it in the declared-divergence list. Add at least one
  non-`f32` literal cell (`u8 -> f64` sum/prod/mean vs CPU) to exercise the widened bound, and
  make the `CudaDType`-only bound documented as "any *scalar* dtype, not bool".
- verify: (b) a doc line + the `u8` cell passes on CPU and CUDA; (a) a `bool` cell compares with
  `DeviceCpuSerial`; either way a `c64.sum_with_dtype::<f64>()` call must not compile (or must be
  a clean `UnImplemented`, not a kernel-compile error).

## Prior findings re-evaluated

| prior | verdict at HEAD | evidence | report |
|---|---|---|---|
| R-7 (L-3, L-4, KT-2, KT-3) — statement ratchet | **FIXED_INCOMPLETE** | duplicate `slogdet` row removed (single row `:478`, `MACRO_ONLY` `:49`); `ref_impl_blas` row added (`:694-698`); but the row's body/name comparison is skipped (`:936-938`) while `:41-44` and `:1-9` claim it; no duplicate/`used`/reason guards on `PAIRS` | D1 |
| L-3 — ratchet gap on `ref_impl_blas` | **FIXED_INCOMPLETE** | same as R-7: the row exists but compares nothing; L-3's "content divergence overstated" remains the correct mitigation (bodies differ only by declared substitutions) | D1 |
| L-4 — duplicated, vacuous `slogdet` row | **FIXED_INCOMPLETE** | duplicate gone; vacuousness is now *declared* (`MACRO_ONLY`, an impl-only 3-line forward, no assertion possible); the requested "reject duplicates / assert `used` non-empty" guards are absent | D1 |
| R-8 (L-5, S2-1, KT-4) — stale solve oracles / README | **FIXED_CORRECT** | CUDA hooks now return `Some`: `tests/linalg_func/func_f64/mod.rs:63-80` (general + symmetric) and `func_c64/mod.rs:76-83` (general; the c64 twins call the general oracle); shared hooks `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/mod.rs:73-86` (c64 `:86-91`) also `Some`; the oracle assertions run on CUDA at `func_f64/lu_solve.rs:106,176`, `cho_solve.rs:142,145,183,217` (c64 `:66,:101,:117,:154,:189`); `tests/README.md:61` "206 tests", `:93` "Enabled subset (249 tests)" and `:79-91` hooks match HEAD/gates | — |
| L-5 — stale solve oracles | **FIXED_CORRECT** | same as R-8; only leftover is the shared doc wording "(`None` on a device that has none…)" — now no device returns `None`; harmless doc nit | — |
| R-9 (KT-5) — complex reduction coverage | **FIXED_INCOMPLETE** | new `reduce_complex_large_shapes_cover_the_templates` adds length asserts and a real stage-2 + real U4 cell; split/thread-combine/warp-combine claims are false and those c64 templates remain unrendered | D2 |
| R-27 (S2-2) — dropped CPU assertions | **FIXED_CORRECT** | `git diff c173480d..HEAD -- rstsr-blas-traits/src/blas_tests_impl` removes **0** assert/allclose lines and adds 16; the two restorations run on CPU: `matrix_power.rs:282-284` (`assert_ne!` that the singular slice was overwritten) and `func_c64/ldl.rs:195-202` (exact `lu`/`d`/`perm` equality against a second `ldl`), both under `if !super::DESTRUCTIVE_FAIL_IS_NAN`; the CUDA hooks set the const `true` (`crates-device/rstsr-cuda/tests/linalg_func/func_f64/mod.rs:5`, `func_c64/mod.rs:5`) and the shared default is `false` (`rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/mod.rs:5`); the CPU branch is exercised by the green `openblas_linalg_dyn` 409 gate | — |
| R-33 (KT-13) — no empty/zero-size cells | **FIXED_INCOMPLETE** | `empty_systems_take_the_early_returns` (`test_linalg_entries.rs:1366-1398`) covers 0×0 for six entries, RowMajor `[0,3,3]`/`[0,3,1]` plus no-poison; missing `[2,0,n,n]`, `[n,n,0]` (ColMajor), `[2,3,0,0]`, and `solve_symmetric`/`ldl` empty-batch cells; the docstring's "explicit early returns: no launch" is false for the stack entries/`inv` | D3 |
| R-24 (S1-17) — unknown gate value / arm test | **FIXED_CORRECT** | `cusolver_wrap/route.rs:23-36` warns-and-auto on unknown `RSTSR_CUDA_GATE`; unit tests `:74-82` (`parse_gate` values incl. `"nonsense"` → `Auto`) and `:85-95` (forced arm + restore); `xsytrf_available` is gate-aware (`x_symbol.rs:122`), and the two-arm test `cusolver/solve/sysv.rs:231-248` skips **loudly** when the loaded cuSOLVER has no Xsytrf, otherwise compares generic vs legacy `1e-12` and asserts the legacy Hermitian refusal is `UnImplemented` | — |
| R-32 (KT-11) — slogdet NaN sign | **FIXED_CORRECT** | sign expression `pivots.rs:624` `(d<0)?-1:((d==0)?zero:(d-d))`; unit test `slogdet_sign_of_a_nan_diagonal_is_nan` (`:656-691`) drives the only sign kernel (single thread, one path) and asserts all three outputs NaN. The aggregate's "serial and stack paths" overstates (there is one kernel), but that is a wording issue, not a test hole; no entry-level NaN cell exists and none is needed for this kernel | — |
| R-4 (S1-4) — padded `ldvl` | **FIXED_CORRECT (test side)** | `util/util_eig.rs:113-135` now calls `unpack_real_eigvecs` with the compact 11-element extent for `n=3, ldv=4`; the old `n*ldv` assert would panic. N9's driver-level `padded_ldvl` fixture is absent, but the helper is CPU-LAPACKE-only (no CUDA reachability), so the unit test is the right level | — |
| R-1 (S4-1) — det/slogdet batch order | **FIXED** | shared `test_det_nd_batch_axes`/`test_slogdet_nd_batch_axes` in f64 and c64 (`func_f64/det.rs:69`, `slogdet.rs:82`; c64 `:14`,`:14`): `[2,3]` batch, both device orders, view and owned, per-slot expected value (`1 + 10k`), so a wrong slot mapping fails; entry-level det/slogdet stack tests also compare per-slot (`test_linalg_entries.rs:1143-1172`) | — |
| R-5 (S1-6, S4-2) — per-output info reports | **FIXED (code); test side partial by construction** | `lapack_svd/gesvd.rs:173-179` now reports on `s`, `u`, `vt`; `grep` confirms; the `gesv` half is tested by N2 (`test_linalg_entries.rs:1288`); the gesvd `info > 0` path (non-convergence) is not forceable through the public API, so no cell asserts the triple NaN fill — verified by reading only. Not reported as a separate finding: the fix is the correct pattern (copied from `sysv`), and the test gap is unreachable | — |
| R-6 (L-9, KT-1, S4-5) — missing `with_slice_index` | **FIXED (test side adequate)** | 15 `func_impl` files wrap (`grep -l with_slice_index`), including det/slogdet/inv/ldl/lu/lu_factor/solve_general/solve_symmetric/qr/pinv/eigh; entry tests assert the slice index for the four failure-reporting families: potrf (`entries_record_the_first_failed_slice` `:70`), getrf (`:1176`, slice 2, both orders), gesv (`:1288`, slot 1), sysv (`:1328`, slot 1), plus the check-info message (`:1230`, "slice 2", "info = 4"). `matrix_power` inherits `inv`'s wrapper (no dedicated cell needed); `cho_solve`/`lu_solve`/`solve_triangular` have argument-only `info` (no slice semantics) — checked | — |
| R-11 (S1-3) — getri host identity + sync | **FIXED (covered indirectly)** | `getri` builds the identity on the device; the shared `inv` body + entry tests exercise both orders and the stacked path, so a getri regression fails the 206-test body. No test can observe "no host upload", so no dedicated cell is warranted | — |
| R-12 (KT-6, S4-6) — `_dtype` input bound | **FIXED_INCOMPLETE (claim wider than the fix)** | bounds widened to `T: CudaDType`; `bool` is not `CudaDType`, so the reported probe still fails to compile; no test covers the widened operand domain; complex→real `_dtype` now compiles and would fail at NVRTC instead of Rust | D5 |
| R-22 (S1-15) — gesv/sysv argument checks | **FIXED** | lib tests `cusolver/solve/gesv.rs:230-243` (ColMajor `.f()` input) and `cusolver/solve/sysv.rs:251-272` (RowMajor `.c()`): factor write-back asserted (`host_a[3] == 2.0` / `assert_ne!` vs the input), `pivots` contents asserted (`[0,1]` / length 2), zero-column `B` shape kept; shared body `solve_general` covers `nrhs > 0` | — |
| R-23 (S1-16) — `ipiv` narrowing via `assign_f` | **FIXED** | pivot contents asserted at driver (`cusolver/solve/xgetrf.rs:314-315` `pivots == [1,1]` for the known interchange; the poison record names the routine at `:326-330`) and shared-body level (`lu_factor.rs:20-31,84` fingerprints/`piv >= i`, `lu.rs:127-128` `pivots_to_perm`), so a truncation/sign bug fails | — |
| R-25/R-26 (S1-13, S1-18) — test side only | **FIXED (out of detailed scope)** | `c47defa3` adds two real lib unit tests that run in the round-2 `cuda_lib` gate: `x_routine.rs:159` (`host_workspace_is_pinned_and_aligned`: host bytes/alignment/pinned) and `x_routine.rs:327` (`workspace_query_is_pointer_independent`). This explains `cuda_lib` 212 → 214 between the fix-pass record and the round-2 gate | — |
| zero-size / N5 | see R-33 | | D3 |

Counts at HEAD (reconciled against `round2/lead/gates/`): `cuda_lib` **214** = fix-pass 212 + the two
`x_routine` unit tests above; `entry_develop` **263** = 266 `#[test]` attributes in
`tests/entry_develop/test_*.rs` − 9 feature-gated (`alloc_trace` ×7, `faer` ×2) + 6 macro-generated
in `test_einsum.rs` (the static `#[test]` count is not comparable); `entry_linalg_cuda` **206**;
`entry_row_cuda` **249**; `openblas_linalg_dyn` **409**; `fmt` rc=0. README counts `:61`/`:93` match.

## New findings

- **D4** — F-1's fixed-point guard compares each route to the CPU at 1e-9 but never compares the
  routes to each other; the original "Ex silently native" signature would pass. N6/N7 are missing
  from `NEXT-FIXTURES.md`, and N8's 12.6 test run is absent from `gates.sh` (only a `cargo check`).
  (test side; medium)
- **D5** — R-12's widening to `T: CudaDType` does not restore the reported `bool` input
  (`CudaDType` excludes `bool`) and adds a complex→real RUST-compile path that fails at NVRTC
  instead; no test or doc records the remaining divergence. (spec/docs/test evidence; low)

D1–D3 are re-evaluations of prior findings (R-7, R-9, R-33), not new items.

## Checked, no finding

- **Both ratchets pass at HEAD and the path ratchet is sound.** `test_path_parity.rs` has the
  bijection in both directions (`:195-224` forward with "has a twin but is listed" asserts, the
  `EXPRESSED_ELSEWHERE` file existence assert and the no-declaration panic; `:227-255` reverse with
  `DEVICE_ONLY` existence/reason/`!sourced` asserts; `:278-308` `func_impl` twins + orphan check),
  the duplicate/reason guard over all four lists (`:258-275`), and a template-free `builder_roots`
  walk (`:179`). I replicated the forward/reverse walks in Python at HEAD: 0 problems, no drifted
  rows, no dangling symlinks (49 links in `rstsr-cuda/tests`, 104 in `rstsr-openblas/tests`;
  `readlink -f` + `-e`). The 5 routines served only by `x`-prefixed files (syevd/geqrf/getrf/potrf/
  gesvd) are accepted correctly. Only nit: a *stale* `UNIMPLEMENTED`/`ENTRY_UNIMPLEMENTED` key
  whose CPU file disappeared is never checked (dead row, cannot hide a gap) — not a finding.
- **Statement ratchet mechanics apart from D1.** 35 `PAIRS` rows, 35 distinct CPU and device
  paths (no duplicates at HEAD); 52 exceptions across 35 pairs; each exception is consumed at most
  once and staleness is reported (`:957-964`), `ABSENT_FUNCTIONS` entries need a non-empty reason
  (`:926-933`), and the 33 non-`NAME_ONLY` pairs are compared by LCS after the declared
  normalizations (`:20`,`:24`,`:740-843`) — mutation of a compared line fails the suite. The
  module doc's out-of-scope declaration for the `driver_impl` translation files (`:11-15`) is
  accurate: those are only path-ratcheted, and the skill's §6 side-by-side review owns their text.
- **Symlink sets/module lists** are complete and consistent: `func_f64/mod.rs` (real) declares 22
  shared modules, `func_c64/mod.rs` 23 (plus `generalized_eigh`), all symlinks resolve; the
  dedicated-file exception is exactly the three files README documents.
- **`test_host_read` genuinely covers `DeviceChangeAPI`/host-read semantics**:
  `test_col_major_operand_to_row_major_cpu` (`:24`, asserts strides/values/position),
  `test_padded_operand_reads_visible_window` (`:48`, 3×4 storage sliced to 2×3, asserts the
  padding is not read), `test_col_major_device_reads_device_order` (`:66`). So the "deferred host
  read" suspicion from round 1 does not apply.
- **The new stacked-failure cells (N1–N3) are real guards**, not vacuous: poison routine/slice/
  info asserted, only the failed slot NaN, neighbours finite, a `linalg_check_info` variant
  asserting the message names the slice, and both device orders (`test_linalg_entries.rs:1176-1398`).
  N4's rank-3/permuted-batch cells were not added; the existing shared stack tests plus the 2-D
  batch test cover the same wrong-order class, so no finding. N9 was replaced by the compact-extent
  unit test (see R-4 row). N10 is implemented (see R-8 row). N12's statement half → D1.
- **Tolerances did not loosen on the CPU side**: `git diff c173480d..HEAD -- rstsr-blas-traits/src/blas_tests_impl`
  removes no assert/allclose and adds 16; the CUDA device-loosened assertions are the
  `DESTRUCTIVE_FAIL_IS_NAN`-guarded ones, which are skipped (not weakened) on CUDA and run on CPU
  via the 409-test OpenBLAS gate.
- **Hygiene**: no `#[ignore]` anywhere in scope; every device test uses the `require_cuda!` early
  return (integration) or `registry::is_available()` (lib) and prints a skip; no early return
  bypasses an assertion on a device-visible run. `alloc_trace`/`faer`-gated tests are not in the
  default round-2 gate (they are compiled by `ci_clippy_cuda --all-targets --features alloc_trace`),
  which is the documented ADR-0012 arrangement. `cuda_lib` runs without `--test-threads=1` while
  lib tests share the per-ordinal default stream and poison slot (`linalg/poison.rs:80-86`); I
  found only one lib test that reads/writes that slot (`cusolver/solve/xgetrf.rs:301-330`, reads-and-clears before use), so
  no cross-test interference is reachable today — worth remembering if another lib test starts
  triggering a default-policy failure.
- **Flakiness**: the fix-pass record mentions one transient `cho_solve` relation failure during a
  full `entry_linalg_cuda` run; the round-2 gate at HEAD passed (`206 passed`) and the fixtures are
  deterministic fingerprints, so I found no static nondeterminism source. Only residual risk, no
  action.
- **Counts and READMEs are honest**: `206`/`23 entries` and `249` match the gates and the module
  lists; the hooks section (`:79-91`) describes the `Some` oracles and `DESTRUCTIVE_FAIL_IS_NAN`
  as implemented. Minor doc nits noted in D3/R-8.
- **Auditability**: failure messages carry the order/slot/tag (`{order:?}`, "slice {k}", "slot
  {k}", entry names), and each new test is named for one semantic (N1/N2/N3, empty systems,
  split templates). Two overstatements are already recorded as D3 (empty-test docstring) and a
  harmless naming nit (`syevd_zero_size_needs_no_call` asserts the empty spectrum and no poison,
  not the absence of a call) — the latter is not reported as a finding.

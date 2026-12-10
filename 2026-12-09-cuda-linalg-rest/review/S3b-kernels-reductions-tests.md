# S3b review: pivot kit, info rule, reductions, entry tests

Head `c173480d`, fixed point `main` = `9d01ef62`. Diff read hunk by hunk, then HEAD
files in full; every finding below is quoted from HEAD. Scope: `kernels/pivots.rs` +
`linalg/pivots.rs`, `kernels/{transpose,poison}.rs` + `kernel.rs` `InfoRule`, the
reduction kernels + `reduce_ops.rs`, the statement/path/entry test suites and their
counts. No edits to the `rstsr` checkout; no cargo run against the full gate matrix
(gate counts quoted from `lead/gates/`). Prior notes are inputs, not truth, and are
re-verdict-ed at the end.

## Findings

### KT-1 - The stack slice index is lost for every reporting entry added in this branch
- file:crates-device/rstsr-cuda/src/linalg/func_impl/det.rs:56,
  crates-device/rstsr-cuda/src/linalg/func_impl/inv.rs:50,
  crates-device/rstsr-cuda/src/linalg/func_impl/lu.rs:71,
  crates-device/rstsr-cuda/src/linalg/func_impl/lu_factor.rs:61,
  crates-device/rstsr-cuda/src/linalg/func_impl/ldl.rs:85,
  crates-device/rstsr-cuda/src/linalg/func_impl/lu_solve.rs:170,
  crates-device/rstsr-cuda/src/linalg/func_impl/solve_general.rs:51,
  crates-device/rstsr-cuda/src/linalg/func_impl/solve_symmetric.rs:80,
  crates-device/rstsr-cuda/src/linalg/func_impl/slogdet.rs:42 (HEAD)
- category: correctness (diagnostics)
- severity: medium
- confidence: confirmed
- evidence: `LinalgPoison::slice` is documented as "The stack index of the failed slice"
  (`linalg/poison.rs:91`) and is always fed from the thread-local `slice_index()`
  (`linalg/info.rs:89`, `:100`; the raise and the kernel both read it). The only writers
  of the thread-local are four entries that predate this branch, and only those:
  `cho_factor.rs:80`, `cholesky.rs:55`, `eigh.rs:61`/`:129`, `eigvalsh.rs:59`/`:126`.
  Every per-slice loop this branch adds calls the reference impl bare, e.g.
  `det.rs:56-58` (`for i in 0..n { ... ref_impl_det_f(slice.into())?; ... }`), same in
  `inv`, `lu` (via `ref_impl_lu_into_f`), `lu_factor`, `ldl`, `lu_solve`; `solve_general.rs:51`
  and `solve_symmetric.rs:81` call `solve_stack_f`, whose closure has no index at all
  (contrast `solve_stack_enumerated_f` used by `lu_solve.rs:170`, which does pass `i`).
  `slogdet.rs:42` calls `ref_impl_slogdet_nd_f` once for the whole n-D operand.
  The policy is in the skill: "In a stack, the four entries with a report ... run each
  slice's call inside `poison::with_slice_index(i, ..)`" (skills/cuda-linalg-translation/SKILL.md:257-261),
  and the four are exactly the pre-branch ones.
- why wrong / impact: on a stack whose failing slice is not 0, `poisoned_f` returns
  `slice: 0` and, under `linalg_check_info`, the raised message says "failed at slice 0";
  the user cannot find the bad matrix. Numerics are unaffected (the failed slice is still
  the one that is NaN-filled, because `report` receives the slice view). The entry test
  cannot see it: the det singular cell is one 2x2 slice, so 0 is correct
  (`tests/entry_develop/test_linalg_entries.rs:1106-1114` asserts routine + info only).
- fix: wrap the per-slice call in `with_slice_index(i, ..)` in det/inv/lu/lu_factor/ldl/
  lu_solve; move solve_general and solve_symmetric to `solve_stack_enumerated_f` (they
  need the index, not the closure shape); give `ref_impl_slogdet_nd_f` the slice index or
  loop the slices in the entry. Add one stacked-failure test per family asserting
  `record.slice == k` for a failing `k > 0`.
- verify: `RSTSR_DEV=1 cargo test -p rstsr-cuda --test entry_linalg_cuda -- --test-threads=1`
  with the new assert; on HEAD it fails with `slice: 0` for `k = 1`.

### KT-2 - The statement-parity ratchet has a vacuous, duplicated `slogdet` row and no guard against either
- file:crates-device/rstsr-cuda/tests/entry_develop/test_statement_parity.rs:466, :467, :37, :699 (HEAD)
- category: tests
- severity: medium
- confidence: confirmed
- evidence: lines 466-467 are two identical `Pair { cpu: "rstsr-linalg-traits/src/blas_impl/slogdet.rs",
  dev: "src/linalg/func_impl/slogdet.rs", .. }` rows (`git diff` shows the row added and
  immediately copied). The matcher compares only free functions: `pub_fns` (:699) matches
  `^\s*pub(\(crate\))? fn`, so neither file yields a single name -
  `blas_impl/slogdet.rs` has exactly one item, an `impl ... { fn slogdet_f }`, and
  `func_impl/slogdet.rs` the same. `used` is then empty and the `for` body never runs
  (:870+), while `absent`/`ABSENT_FUNCTIONS` is empty (:37), so nothing is asserted either.
  Counting all rows: 35 `Pair`s, 34 unique (this is the only duplicate), 51 free functions
  compared in total; the 34 unique rows map to 33 pairs that actually compare something.
  There is no duplicate check on `PAIRS` (the path ratchet has one:
  `test_path_parity.rs:258-269`), and nothing asserts that a row compared >= 1 function.
- why wrong / impact: the branch's central claim - "every entry and builder is
  statement-for-statement a twin" - does not hold for the `slogdet` entry, which is new
  here and is the one whose body was restructured (the n-D reference impl moved out of the
  entry, see KT-3). A future edit to either `slogdet_f` body can drift silently; the
  duplicate row also inflates the apparent coverage by one.
- fix: assert per pair that at least one function was compared (`if used.is_empty() &&
  absent.is_empty() { panic!("{cpu} vs {dev}: the row compares nothing") }`), reject
  duplicates in `PAIRS` (same helper as the path ratchet), drop line 467's copy, and either
  teach `pub_fns` to collect `fn` inside `impl` blocks for this pair or move the bodies
  into free functions the matcher can see.
- verify: delete one line from `blas_impl/slogdet.rs`'s impl body; the suite must fail, and
  on HEAD it passes.

### KT-3 - `src/linalg/ref_impl_blas.rs` is outside the statement ratchet; 15 device bodies drift from their CPU namesakes with no declared row
- file:crates-device/rstsr-cuda/tests/entry_develop/test_statement_parity.rs:919-943 (HEAD);
  crates-device/rstsr-cuda/src/linalg/ref_impl_blas.rs:1-1330
- category: tests / spec
- severity: medium
- confidence: confirmed (coverage gap and drift set read; hunk counts measured with the
  test's own normalizer, +-1 line on whitespace hunks)
- evidence: the walker collects `src/linalg/func_impl` plus directories `blas3`/`lapack_*`
  only (:921-931), and `PAIRS` has no row for `src/linalg/ref_impl_blas.rs` and the path ratchet has no
  list entry for it either; the file is neither an entry nor a builder. Running this test's substitution table
  (`DeviceBLAS`->`DeviceCuda`, `Vec<T>`->`CudaBuffer<T>`, `DROPPED_LINES`,
  `unwrap_poison`, LCS hunks) over the 20 `pub fn` in the device file: 17 have a CPU
  namesake and 15 differ - `ref_impl_ldl_into_f` (62 CPU lines replaced by the 4-line kit
  call), `ref_impl_eigh_simple_f` (30), `ref_impl_lu_into_f` (29), `ref_impl_slogdet_f`
  (18 of 18), `ref_impl_pinv_f` (17), `ref_impl_svd_simple_f` (12),
  `ref_impl_slogdet_nd_f` (9), `ref_impl_lu_factor_f` (7),
  `ref_impl_solve_symmetric_f` (6), `ref_impl_qr_simple_f` (6),
  `ref_impl_solve_general_f` (4), `ref_impl_cho_factor_f` (3), `ref_impl_inv_f` (3),
  `ref_impl_cholesky_f` (2), `ref_impl_solve_triangular_f` (2). Only
  `ref_impl_lu_solve_f`/`ref_impl_det_f` (the empty-matrix fill) nearly match. Three
  device-only `pub fn` (`ref_impl_eigh_f`, `ref_impl_eigh_generalized_f`,
  `ref_impl_svd_gesvd_f`) are declared to no list either.
- why wrong / impact: these bodies are where the branch's new semantics live - the ldl
  expansion by kit kernels, the slogdet/nd batch loop, the SVD driver-policy refusals, the
  pinv rank read-back, the QR mode fallback. None of it is textually reviewed by any
  ratchet, and the branch's review record (PLAN "statement parity everywhere") is wrong
  about the file. This amplifies lead L-3.
- fix: add the file to `PAIRS` (its bodies are per-slice and translate well) with the
  sanctioned rows in `ABSENT_FUNCTIONS` (the three device-only names) and per-pair
  `Exception`s for the forced differences (`DROPPED_LINES` for the CPU's device-bound
  blocks, the new `ldl_split`/`ldl_sanitize` call), or extend the walker to it. At minimum,
  state in the module doc which of the 15 differences are forced.
- verify: the extended suite fails when a line is added to `ref_impl_det_f`; on HEAD it
  does not notice.

### KT-4 - The solve oracles still return `None` on CUDA and `tests/README.md` still claims CUDA has no general/symmetric solve; the shared `lu_solve`/`cho_solve` bodies are therefore residual-only, and the documented counts are 2x off
- file:crates-device/rstsr-cuda/tests/linalg_func/func_f64/mod.rs:61-66,
  crates-device/rstsr-cuda/tests/linalg_func/func_c64/mod.rs:75-80,
  crates-device/rstsr-cuda/tests/README.md:8, :61, :79, :83
- category: tests / docs
- severity: medium
- confidence: confirmed
- evidence: `general_solve_oracle`/`symmetric_solve_oracle` are stubs returning
  `Ok(None)` with the comment "CUDA has no general (or symmetric) solve", while
  `ref_impl_solve_general_f`/`ref_impl_solve_symmetric_f` and the entries landed in this
  branch (`57cdb36b`) and the CPU twin returns
  `Some(rt::linalg::solve_general(..))` for the same body
  (`rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/mod.rs:70-76`). The shared
  bodies consume the oracle as an optional cross-check, so with `None` only the residual
  is checked. `tests/README.md:8` says "six entries", `:61` "104 tests ... twelve
  entries", `:79` "twelve in `func_f64`"; HEAD has 22 `mod`s (23 for c64), the gate log
  runs 202 (`lead/gates/cuda_entry_linalg.log`: 127 f64 + 75 c64), and `PLAN:551` itself
  records 104 as the mid-campaign snapshot.
- why wrong / impact: a `lu_solve` that returns a wrong solution with a correct residual
  (e.g. a permutation applied in the wrong order, or b solved against a truncated L)
  passes both the f64 and c64 bodies; the README misstates the suite by half and
  contradicts the very gate the lead ran.
- fix: implement both oracles (`Some(rt::linalg::solve_general((a, b)))`,
  `Some(rt::linalg::solve_symmetric((a, b)))`) or delete the parameter and the dead
  `if let Some(oracle)` branches; correct the four README numbers and the "six/twelve"
  enumerations from the actual `mod` lists and the gate count.
- verify: temporarily break one row of `lu_solve` (swap two rows back); the f64 body must
  fail with the oracle and fails on HEAD only if the residual happens to move.

### KT-5 - The complex reduction paths are exercised only by a 12-element fixture: no LANES > 32 stage, no split, no U4, no warp combine - and the two warp-combine templates are never rendered by any test
- file:crates-device/rstsr-cuda/tests/entry_develop/test_reduce_complex.rs:47 (fixture),
  :92-106, :130-139 (zip loops); crates-device/rstsr-cuda/src/kernels/reduce_unary.rs:389-410,
  :509-520, :559, :721-782; crates-device/rstsr-cuda/src/kernels/reduce_pair.rs:218-240, :533-566
- category: tests
- severity: medium
- confidence: confirmed
- evidence: the fixture is `[3, 4]` (12 elements, test_reduce_complex.rs:47-53) and every
  cell reduces it, a reshaped view, or its 0x3 zeros. `reduce_plan.rs` caps `lanes` by the
  contracted size, so the largest here is 16: the shared stage-2 block (only for
  `LANES > 32`, reduce_unary.rs:389-410 and the pair twin at reduce_pair.rs:218-240) is never generated by NVRTC;
  `choose_split` needs `n_contract >= 4*BLOCK` (1024) and `n_contract*n_out >= 2^20`
  (`reduce_plan.rs:297-320`), so the split partial buffer (`[slot][cta][j]`) and both
  combines are never generated; `unroll` is 4 only when `chunk >= 4*lanes` (:559),
  i.e. >= 64 - here it is 1; `combine_geometry` picks the warp-per-output combine only for
  `split > 32` (:509-520). The token tests check `REDUCE_UNARY_ENTRY` and
  `REDUCE_UNARY_COMBINE` (:774-782) and `REDUCE_PAIR_ENTRY`/`REDUCE_PAIR_COMBINE`
  (reduce_pair.rs:533-566) but not `REDUCE_UNARY_COMBINE_WARP`/`REDUCE_PAIR_COMBINE_WARP`,
  so those two sources are never rendered even on the host. The harness loops also
  `zip()` without asserting equal length (:92-94, :98-100, :104-106, :130-132, :137-139).
- why wrong / impact: the complex accumulator is a struct moved by `rstsr_cshfl_down`; the
  stage-2 shared array, the split write/read and the warp combine are exactly the places
  where a struct-typed accumulator can fail to compile or to combine per-component. Any
  such defect lands on a rented GPU as an NVRTC error or a wrong `var`/`mean`, with no
  local test. A short device output also silently shortens the comparison.
- fix: one cell per shape class on complex input - 64 contracted (U4), 4096 contracted
  (split + thread combine, and split with `n_out > 8`), `n_out` between 2 and 8 with the
  same 4096 (warp combine), and a contract > 32 for the stage-2 branch (a 3x4x64 view
  gives lanes 32 -> the 64-wide reduce gives 64); assert `got.len() == want.len()` before
  each zip; add both warp templates to the token whitelists.
- verify: the new 4096-length cell should hit `split = 4..512`; a mutation of
  `RSTSR_COMB2` (e.g. `-` for `+`) must fail the pair test on the host render at least.

### KT-6 - `sum/prod/mean` `_dtype` rows lost bool/half *inputs* by tightening `T` to `CudaReal`
- file:crates-device/rstsr-cuda/src/reduce_ops.rs:368-373, :385-390, :405-410 (HEAD);
  dtype.rs:88-92, :143-150
- category: API / correctness
- severity: low
- confidence: confirmed
- evidence: `impl_sum_dtype` (and prod/mean) now bound `T: CudaDType + CudaReal`,
  `TIn: CudaDType + ...`; at `main` the same rows had `T: CudaDType` (diff shows the
  added `+ CudaReal` on the operand type only). `CudaDType` covers `bool`, `f16`, `bf16`
  (dtype.rs:88-92); `CudaReal` deliberately does not (dtype.rs:143-150). The comment above
  the rows explains the struct-cast limitation, which applies to the accumulator/output
  (`@TACC@` is a struct with no cast from `T`), not to the element: the fold casts
  `(TACC)(X)` and `(double)true` is valid C++. `sum_bool` is the bool *output* row, a
  different case; `bool_tensor.sum_with_dtype::<f64>(())` compiled at `main` and does not
  now.
- why wrong / impact: a CPU-valid call stops compiling on CUDA, and no in-tree caller
  exercises it, so the gate cannot report it. No runtime bug; an API regression on a
  nominal row.
- fix: keep `T: CudaDType` and only `TOut: CudaReal` (as the comment's reason implies), or
  document the restriction and why the element cannot be cast. Add one bool and one f16
  operand cell.
- verify: a test calling `sum_with_dtype::<f64>` on a bool CUDA tensor compiles and matches
  the CPU after the fix.

### KT-7 - PLAN §3.1's pivot-kit test promise is not met
- file:crates-device/rstsr-cuda/src/linalg/pivots.rs:199, :298 (HEAD); ../PLAN.md:78-80
- category: tests
- severity: low
- confidence: confirmed
- evidence: §3.1 says "Host-reference unit tests compare every kernel against the CPU
  helpers on both orders, on a stack, and in both pivot widths". `the_kit_matches_the_cpu_
  pivot_helpers` (:298) covers `shift` (i32, 1-D), `to_perm` (i32, one 4-vector),
  `apply_row_perm` (both orders x both directions) and `slogdet_from_factors` (f64 + c64
  scalars); `the_ldl_split_matches_the_cpu_factor_expansion` (:199) covers the split on
  2x2/4x4/3x3 and a hand-built Hermitian block. No stack, no i64, and
  `ipiv_to_one_based`, `perm_to_ipiv`, `lu_pl_into`, `ldl_sanitize`, `ldl_interchange`,
  `ldl_perm_invert` have no kit-level reference test. `impl PivotWidth for i64`
  (linalg/pivots.rs:20) is instantiated nowhere in the crate - the width is generic in
  name only. Mitigation: the shared corpus runs the entries end-to-end (ldl at 1024^2,
  both uplo, f64 and c64 hermitian/symmetric, stack, singular; lu/inv/det stacks), so the
  kernels are exercised indirectly.
- why wrong / impact: the kit is the unit the PLAN promised to pin; a kernel regression
  that the entries' shapes do not hit (e.g. a stack stride, an i64 overflow) has no test.
  Low because the indirect coverage is real and the gates are green.
- fix: extend the kit test to a 3-slice stack and both widths and add the six missing
  comparisons; drop the i64 impl or instantiate it. Correct §3.1 if the coverage is left
  as is.
- verify: the extended test fails if `perm_to_ipiv` is broken by one.

### KT-8 - `var`/`std`'s module doc still says "real dtypes only" and `TOut = T`, contradicting the new complex implementation
- file:crates-device/rstsr-cuda/src/reduce_ops.rs:540-546 (HEAD)
- category: docs
- severity: low
- confidence: confirmed
- evidence: the doc says "Both slots are the accumulator's own type, so `TOut = T` and
  `Real = Self`. **Real dtypes only**, for the same reason as `l2_norm` ... `num::Float`
  is what excludes it", while the macro below is `T: CudaDType + ReduceAcc + ComplexFloat`
  (:593) and `type TOut = T::Real` (:597); the table at :24-25 already says output
  `T::Real` and `test_reduce_complex.rs`'s var/std cell passes. `l2_norm` is still
  real-only, so the "same reason" does not transfer.
- why wrong / impact: a reader of the reducer's contract is told the opposite of what the
  code does; this is the file that defines the semantic rows the skill points at.
- fix: rewrite :540-546: both slots are `T` (the second carries `|x|^2 + 0i`), output
  `T::Real`; complex is supported via `rstsr_cabs2`/`rstsr_cdiv_count`; `l2_norm`'s
  real-only restriction is its own.
- verify: doc only.

### KT-9 - The layout module doc still says the bridge write-back runs only on `info == 0`
- file:crates-device/rstsr-cuda/src/linalg/layout.rs:14-15 (HEAD)
- category: docs (spec)
- severity: low
- confidence: confirmed
- evidence: "The write-back runs only on `info == 0`, the CPU thunk's rule" - in a
  paragraph this branch edited (the `unpack_c2r`/`pack_r2c` sentence above it changed).
  The code is right: `unpack_c2r` passes `Some((info.buf(), info.rule()))`
  (layout.rs:138-148), `relayout2d`'s guard is
  `info != 0 && (negative_only ? (info[0] < 0) : (info[0] != 0))` (kernels/transpose.rs:29-31),
  and `sytrf`/`hetrf` use `InfoRule::NegativeOnly`, so a positive `info` writes back. This
  is S1-10 confirmed on HEAD.
- fix: "runs unless the slot's rule calls the value a failure (only a negative `info` for
  `?sytrf`/`?hetrf`)".
- verify: doc only.

### KT-10 - `ldl_sanitize` silently clamps a malformed pivot where the CPU raises; the divergence is declared only in a kernel comment
- file:crates-device/rstsr-cuda/src/kernels/pivots.rs:137-146, :152-156 (HEAD);
  rstsr-linalg-traits/src/ref_impl_blas.rs:2321-2337, :2353-2364
- category: correctness (error contract)
- severity: low
- confidence: confirmed (divergence read; unreachable from a conforming cuSOLVER)
- evidence: the kernel's `cur > 0` arm says "a malformed index is clamped (the CPU
  raises)": `p = cur - 1; if (p >= n) p = 0;`, and an unpaired negative sets
  `pivots[ind] = -1` and continues. The CPU's `ldl_sanitize_ipiv` returns
  `InvalidValue("ldl: invalid pivot array returned by the factorization")` for
  `cur_val > n`, for `-cur_val > n`, and for any unpaired non-positive value.
- why wrong / impact: the entry's `Result` can no longer report the bad-factor case the
  CPU twin reports; a silent wrong answer replaces an error. It cannot happen with a
  conforming `?sytrf`/`?hetrf`, and the no-host-read policy rules out a cheap read-back, so
  the impact is a missing declaration rather than a live bug: the ldl entry doc does not
  mention it.
- fix: state the divergence in the ldl entry's module doc as a sanctioned one (the CPU
  raises on a malformed pivot array; the device clamps, because the check would need a
  sync), or add a device-side flag word the entry reads only under `linalg_check_info`.
- verify: no cuSOLVER input reaches it; a unit test of the kernel body against crafted bad
  pivots would at least document the clamp.

### KT-11 - `slogdet`'s sign is 0 where the CPU is NaN when a factor diagonal is NaN
- file:crates-device/rstsr-cuda/src/kernels/pivots.rs:627-630 (HEAD);
  rstsr-linalg-traits/src/ref_impl_blas.rs:1956-1961
- category: correctness (numerics)
- severity: low
- confidence: confirmed
- evidence: the device's real sign is
  `((d > 0) ? 1 : ((d < 0) ? -1 : 0))`, so a NaN diagonal yields 0 and `sgn *= 0` sticks;
  the CPU takes `diag_vals.sign()`, which is NaN-preserving, so the sign product is NaN.
  `logabsdet` is NaN on both, and `det = sgn*exp(acc)` is NaN on both (0*NaN).
- why wrong / impact: only a NaN/Inf input reaches it, and only the returned sign differs;
  but `Slogdet.sign == 0` is a legitimate value (singular factor), so the two cases become
  indistinguishable on the device. The complex branch already handles zero explicitly
  (`(mag == 0) ? 0 : d/mag`), so NaN gives NaN there, unlike real.
- fix: test NaN first (`(d != d) ? (T)NAN : ((d > 0) ? 1 : ((d < 0) ? -1 : 0))`;
  `copysign(1, NaN)` does not propagate, so it cannot be used alone), and add a NaN cell
  to the slogdet test.
- verify: `slogdet([[NaN,0],[0,1]])` on both devices; on HEAD sign is 0 vs NaN.

### KT-12 - A task id and a stale `#[allow(dead_code)]` on the kit module
- file:crates-device/rstsr-cuda/src/kernels/mod.rs:17-19 (HEAD)
- category: standards
- severity: low
- confidence: confirmed
- evidence: "// the kit's callers land in C3; the allow goes with them" + `#[allow(dead_code)]`
  on `pub(crate) mod pivots;`. The callers exist at HEAD (`linalg/pivots.rs` uses all nine
  kernels: shift, to_perm, perm_to_ipiv, lu_pl_into, apply_row_perm, ldl_sanitize, ldl_split,
  ldl_interchange, ldl_perm_invert), so the allow suppresses nothing; the comment names a
  campaign step id, which the workspace rule forbids in tracked files.
- fix: delete both lines; if a lint is genuinely needed for the i64 width, put `#[allow]` on
  that impl with a reason.
- verify: `cargo clippy -p rstsr-cuda --all-targets` stays clean after removal.

### KT-13 - No zero-size cell for the new entries, so their explicit `n == 0` branches are untested
- file:crates-device/rstsr-cuda/src/linalg/ref_impl_blas.rs:417-422;
  crates-device/rstsr-cuda/src/linalg/pivots.rs:132-134;
  crates-device/rstsr-cuda/src/kernels/transpose.rs:99-101;
  crates-device/rstsr-cuda/tests/linalg_func/func_f64/{det,slogdet,inv,ldl,solve_general,solve_symmetric}.rs
- category: tests
- severity: low
- confidence: confirmed
- evidence: `ref_impl_det_f` has an explicit empty-matrix branch (fill one), `ldl_split`
  returns `Ok(())` for `n == 0` before the launch, `relayout2d` returns for an empty block;
  none of the corpora for det/slogdet/inv/ldl/solve_general/solve_symmetric has a 0x0 or
  zero-batch cell (only `qr` has `test_qr_zero_size`, and `vector_norm` has an empty case).
  The entry suite's det/slogdet/inv cells are 2x2 and 3x3 (`test_linalg_entries.rs:1010-1119`).
- why wrong / impact: the empty branches are the ones a later "return early" refactor
  breaks silently; the CPU twins do test zero size in the shared row suite, so the device
  is the odd one out.
- fix: one 0x0 cell and one zero-batch cell per family, asserting the fill (1 for det,
  (1, 0) for slogdet, empty output for inv/ldl/solve) and no poison record.
- verify: the new cells pass; a broken early return fails.

## Prior findings re-evaluated

Verdicts for the in-scope items of `S3-kernels-core-tests.md.notes.md`, `S1-driver-tier.md`
and `lead/lead-notes.md`. `confirmed` = reproduced at HEAD; `overstated` = real but
narrower/less severe; `wrong` = not true at HEAD.

- S3 note "pivot kit line-for-line with CPU (incl. 10400-case scipy simulation)":
  confirmed for the valid-input path; the malformed-pivot arm is the one divergence (KT-10).
- S3 note "interchange-order fixture pins the fix": confirmed - the 3x3 fixture asserts
  `perm != [0,1,2]` and reconstructs `A` (`linalg/pivots.rs:243-262`); the wrong block-order
  scan gives `[1,2,0]`, the fixed one `[2,0,1]`.
- S3 note "slogdet real sign: NaN diag -> 0 on device vs NaN CPU": confirmed, KT-11.
- S3 note "`ldl_split` grid.y capped at 2^20 > 65535": confirmed (kernels/pivots.rs:502)
  but bounded - it needs `n > 1_048_560` (a 1M^2 matrix) and produces a launch error, not a
  silent truncation. No finding.
- S3 note "`kernels/mod.rs` task id + stale allow": confirmed, KT-12.
- S3 note "0x0 handled before the kernel in det/slogdet": confirmed (ref_impl_blas.rs:417-422),
  and now KT-13 for the missing tests.
- S3 note "launch ordering uses raw `as_ptr()` + stream, same as pre-existing poison.rs":
  confirmed, no finding - consistent with the in-tree pattern and with cudarc's
  stream-ordered frees.
- S3 notes on `transpose.rs`/`poison.rs`/`kernel.rs`/complex header (relayout2d rule,
  AnyNonzero identical, negative_only consistent, no overload ambiguity): confirmed, no
  finding.
- S3 note "mean/var 1-ulp: device `a/n`, CPU num-complex `(a*n)/(n*n)`": confirmed.
  PLAN §24's "same result" is **overstated**: the device is componentwise division
  (`rstsr_cdiv_count(a, n)` = Smith `(n,0)` -> `(re/n, im/n)`,
  kernels/rstsr_complex.cuh:154-180) while `num-complex 0.4`'s `Div` computes
  `(a.re*ore+...) / norm_sqr`; <= 1 ulp on 38% of random pairs, device more accurate.
  Code fine; the claim is wrong, no code finding.
- S3 note "var/std TOut `T` -> `T::Real`": confirmed, and correct per the array API (real
  output for a complex input); no finding.
- S3 note "l2_norm fold `(TACC)(X)*(TACC)(X)` -> `(TACC)rstsr_abs2(X)`": confirmed, no
  behaviour change (no dtype row is wired; the x*x in the input width never compiled at
  `main` for the half/int rows because `T: Float`).
- S3 note "`stack_split_layout` RowMajor `inner_ndim == 0` fix, diagonal fill,
  DeviceChangeAPI bound": confirmed by reading; outside this slice's files, no finding
  raised here.
- S3 note "test_reduce_complex 3x4 -> lanes 16, U1, no split; warp templates never
  compiled": confirmed, KT-5.
- S3 note "`test_host_read.rs` and `main.rs` `host_nd` slice fix": confirmed sound (the
  `[offset..offset+size]` window is right for a C-contiguous window; the padded view test
  covers it), no finding.
- S3 note "PLAN §3.1 kit tests promised on a stack/both widths": confirmed unmet, KT-7.
- S1-10 "layout module doc stale on the write-back rule": confirmed at HEAD, KT-9 (`overstated`
  only in that the doc paragraph was edited by this branch, so it is a regression the branch
  introduced, not merely legacy).
- Lead L-3 "statement parity misses `ref_impl_blas.rs`": confirmed and extended - 15 of 17
  namesake bodies drift, three device-only fns unlisted, KT-3.
- Lead L-4 "duplicate `slogdet` parity row": confirmed, and worse than reported: both rows
  are vacuous (the matcher finds no free function on either side), KT-2.
- Lead L-9 "entry-side missing `with_slice_index`": confirmed, and it is a live
  diagnostics bug for stacks, not just a ratchet blind spot, KT-1.
- Lead L-10 "`matrix_power` complex claim false": not re-evaluated - `matrix_power` is
  outside the files assigned to this slice; the entry-side reviewer owns it.
- Lead L-1/L-2 (`cuda` feature without `CUDARC_CUDA_VERSION`; `cuda-XXXXX` features not
  mirrored by `build.rs`): no new contradiction found from this slice. `Cargo.toml`'s
  version-feature list matches `cudarc 0.19.10`'s exactly, `default =
  ["cuda-version-from-build-system"]`, and the "cannot be built with `--all-features`"
  comment is present; both findings stand as the lead recorded them.

## Checked, no finding

- `InfoRule` end to end: `failed` + its unit test (`linalg/info.rs:23-30`, :116-124);
  the guard in the poison kernel (`kernels/poison.rs:22`); the write-back guard and its
  "read on the device, in stream order after the routine" ordering in
  `kernels/transpose.rs:29-31`; every `report`/`InfoSlot::new_f` site passes a rule;
  `getri` gating `Some((info.buf(), info.rule()))` (`driver_impl/cusolver/solve/getri.rs:71`, :89);
  `sytrf`/`hetrf` NegativeOnly via `unpack_c2r`; `relayout2d`'s `MAX_TILES_Y` refusal
  instead of a silent row truncation.
- AnyNonzero path byte-identical (transpose test at :242-246 covers both rules); the poison
  kernel's NaN fill for real/complex via `nan_words`; `slice_base` plumbing is right
  (the bug is only the caller's index, KT-1).
- Pivot kernel bodies vs CPU: `shift`, `to_perm` (reverse swap order = `lu_ipiv_to_perm`),
  `perm_to_ipiv` (`lu_perm_to_ipiv`), `apply_row_perm` (forward/backward, `lu_swap_rows`),
  `slogdet` diagonal sum/sign parity, `lu_pl_into` = `P L`, `ldl_split`/`interchange`/
  `perm_invert` against `_ldl_construct_tri_factor`. The only divergences are KT-10/11.
- ldl end-to-end: the shared corpus pins `lu`, `d`, `perm` fingerprints at 1024^2 for f64
  and c64, both uplo, hermitian and symmetric, batch both orders, in-place, singular
  (`rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/ldl.rs`,
  `func_c64/ldl.rs:91-121`), plus 2x2 blocks; the kit's Hermitian mirror test
  (`linalg/pivots.rs:264-296`) confirms the conjugate. `A = lu d lu^T`/`lu^H` holds.
- Reduction plan: `choose_lanes` cap by contracted size, `choose_split`'s three refusal
  conditions and `max_split <= 512`, `groups >= MIN_BLOCKS`, the store guarded by
  `chunk < lanes`, `(TACC)(INIT)` as a copy, the U4 tail bound; the split partial layout
  `[slot][cta][j]` (entry store, thread combine and warp combine agree); the second slot's
  imaginary part stays +0 through fold/combine and `rstsr_re` reads only `re`;
  `mean` divides once at the writer and the identity is the accumulator zero.
- Empty-input identities: `mean([]) = 0/0 = NaN`, `var([]) = NaN`, `sum([]) = 0`,
  `prod([]) = 1`, `min/max` raise on zero size (matches the CPU), `reduce_axes_setup_k`
  fills empties.
- `test_statement_parity`'s substitution table, `normalize_line`, `unwrap_poison`,
  `matching_brace` and hunk alignment behave as documented for the 33 non-vacuous pairs;
  the path ratchet's bijection, `UNIMPLEMENTED`/`EXPRESSED_ELSEWHERE`/`DEVICE_ONLY` lists,
  duplicate check and CPU-source check all resolve at HEAD.
- Entry tests: POTRF first-failed-slice at both index 0 and 1, NaN fill on the factored
  triangle only, query clears the slot, f32/c32, the LAPACK LU fixture, det/slogdet/inv
  references, non-square refusals, `det_family_stack_matches_the_slices`,
  `solve_entries_are_silent_on_a_singular_factor`, `vector_norm` orders/axes/empty;
  builders' both orders/triangles, indefinite poison with info > 0, check-info raise,
  in-place write-back, alloc witness.
- `Cargo.toml` feature wiring: the `cuda-11040..cuda-13040` version features mirror cudarc
  0.19.10's list exactly; `docs`, `default`, and the all-features comment are consistent.
  No count contradiction beyond KT-4.
- Symlinked entry tests: `tests/linalg_func/func_{f64,c64}/mod.rs` list 22/23 modules with
  no dangling link and no `mod` without a file (checked with `readlink`/`ls`).

Open (not reported as findings, for the lead's table if wanted): the device-only
`ref_impl_eigh_f`/`ref_impl_eigh_generalized_f`/`ref_impl_svd_gesvd_f` naming, and the
`PivotWidth` i64 width with no instantiation (folded into KT-3/KT-7).

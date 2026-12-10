# Round-2 review — final aggregate

Branch `261209/cuda-linalg-rest`, reviewed at HEAD **`b5680199`** against the fixed point
`main` = **`9d01ef62`** (34 commits, 196 files, +13554 / −1277). Round 2 re-evaluates every
round-1 point (`R-1`..`R-33`, `F-1`) against HEAD and adds findings from six independent
reviewers plus the lead's reproductions.

| item | value |
|---|---|
| fixed point | `main` = `9d01ef62` (merge-base) |
| HEAD | `b5680199` ("document the X workspace query and pinned host policy") |
| diff | 34 commits, 196 files, +13554 / −1277 |
| branch state | clean worktree, 5 commits unpushed on `ajz34/261209/cuda-linalg-rest` |
| gate suite | all green (`lead/gates-run.log`): fmt; core 201 (+3 ignored); linalg-traits 7; native-impl 3; blas-traits 29; cuda lib 214; `entry_develop` 263; `entry_linalg_cuda` 206; `entry_row_cuda` 249; OpenBLAS `dynamic_loading` 409 / 132 / 29; 3 clippy lines rc=0; `cuda-12060` check; `dynamic-linking,cuda-13040` check; `matmul` no-fp check. `check_facade_nodefault` rc=101 is the documented-by-design `--no-default-features` behaviour (needs an explicit CUDA version). |
| environment | RTX 5070 Laptop (sm_120), toolkit 13.4 (nvcc 13.4), loaded cuSOLVER 13.2 product (`libcusolver.so.12.3.4.7`, exports the 13.4 X symbols), nightly 1.102, `RSTSR_DEV=1`, device tests `--test-threads=1` |
| reports | `a-driver-tier.md`, `b-entry-layer.md`, `c-kernels-shared.md`, `d-tests-ratchets.md`, `e-docs-corpus.md`, `f-fresh-eyes.md`; lead gates/notes in `lead/`; probes in `../probe-entry/` |
| new IDs | `R2-01`..`R2-23` (this file); sources keep their reviewer IDs (`A1`, `B1`, `C1`, `D1`, `E1`, `F1`, `LEAD-n`) |

## Bottom line

No **critical** (wrong results / UB on a common valid path / broken public build) and no
**high** defect was found. The branch's 17 entries, 8 routine twins, pivot kit, info/poison
policy and shared conformance body are in good shape: every round-1 fix that landed is real,
the remaining problems are one **fix-induced correctness regression** (`R2-01`, GESV's
wide-RHS `ldb`), one **fix-induced config regression** (`R2-02`, X-symbol cfg floor), one
**test-only use-after-free** (`R2-03`), one **spec gap in the F-1 feature** (`R2-04`, cuBLAS
emulation strategy), a **per-call performance defect** in the new entries (`R2-06`, ~630 µs of
host setup per call), and a tail of docs/tests/record items.

Round-1's "fixed" claims mostly hold; seven are **incomplete** (`R-7`, `R-9`, `R-10`, `R-13`,
`R-14`, `R-22`, `R-33`) with residuals that are new findings here. Four reviewer points were
re-evaluated and **not** re-reported (see "Rejected / not findings"): `U1`'s host-workspace
use-after-free premise (measured: no effect on 4 Xgesvd shapes), `D5`'s `bool` claim (bool is
`CudaDType` and works at HEAD), the two `R-2`/`R-3` "already fixed" items (fixed; their guard test does run — `R2-18` was
withdrawn in the fix pass, see `FIX-ROUND.md`), and the `check_facade_nodefault` rc=101
(documented design).

Recommendation: fix `R2-01`, `R2-02`, `R2-03`, `R2-04` and the cheap half of `R2-06` before
merge; the rest are follow-ups (most are docs/tests).

## Prior findings re-evaluated (round 1 + post-review `F-1`)

Verdicts at HEAD, not taken from the fix table: code and a test were read; runtime claims are
marked "repro". Residual findings are linked.

| prior | verdict at HEAD | evidence / where the residual is |
|---|---|---|
| R-1 `det`/`slogdet` batch order | **FIXED_CORRECT** | Shared `test_det_nd_batch_axes` / `test_slogdet_nd_batch_axes` (f64+c64) use a 2-D batch `[2,3]`, both device orders, view and owned, per-slot values `1+10k`; entry stack tests compare per slot (`entry_develop/test_linalg_entries.rs:1143-1172`). Green in `cuda_entry_develop`/`entry_linalg_cuda`. |
| R-2 CUDA version sources / facade default | **FIXED_CORRECT** | Weak facade default and precedence are in place (`rstsr/Cargo.toml:38,63,64-70`, `build.rs:57-120`); `check_facade_noenv` rc=0, facade clippy rc=0. The guard test does run (`rstsr/crates-device/rstsr-cuda/src/lib.rs:263-267` compiles `build.rs` as a test module; 3 tests pass) → `R2-18` withdrawn in the fix pass. |
| R-3 version-source docs | **FIXED_CORRECT** | `build.rs`/readme/feature comments agree with the resolver; parser correct for all 19 cudarc spellings. Guard gap claim wrong → `R2-18` withdrawn (`lib.rs:263-267`). |
| R-4 padded `ldvl` literal | **FIXED_CORRECT** | `util/util_eig.rs:113-135` uses the compact 11-element extent for `n=3, ldv=4` (the old `n*ldv` read would panic); no CUDA reachability for the helper. |
| R-5 per-output info reports | **FIXED_CORRECT** | `lapack_svd/gesvd.rs:173-179` reports on `s`, `u`, `vt`; `gesv` is covered by its test. The gesvd `info > 0` path is not forceable through the public API — read-only verification. |
| R-6 missing `with_slice_index` | **FIXED_CORRECT** | 15 `func_impl` files wrap; the four failure-reporting families assert the slice index in entry tests (potrf, getrf, gesv, sysv). |
| R-7 statement ratchet | **FIXED_INCOMPLETE** | `ref_impl_blas` row's body/name comparison is skipped for the whole file (`test_statement_parity.rs:936-938`, `NAME_ONLY`), while the file claims a function-set ratchet. → `R2-05` |
| R-8 stale solve oracles / README | **FIXED_CORRECT** | CUDA hooks return `Some` for both oracles (`tests/linalg_func/func_f64/mod.rs:63-80`, c64 twins); README counts 206/249/23 match the gates. |
| R-9 complex reduction coverage | **FIXED_INCOMPLETE** | Length asserts and stage-2/U4 cells are real, but `choose_split`'s `1<<20` work gate means both new shapes give `split=1`; the complex warp/thread combine templates never render; test comments (`test_reduce_complex.rs:201,227`) claim otherwise. Lead probe: the paths are **runtime-correct** at big shapes. → `R2-08` |
| R-10 build-const ceiling contract | **FIXED_INCOMPLETE** | Link half is real (`x_symbol.rs:170`, `check_cuda_dyn13040` rc=0); the default-mode short-circuit is a fix-induced regression (`A4`, repro) and the contract docs are still wrong in the ADR (`E2`). → `R2-02`, `R2-15` |
| R-11 `getri` host identity | **FIXED_CORRECT** | Identity is built on the device (`solve/getri.rs:29-31`); `inv` shared body + entry tests cover both orders and the stack. Docs still say "uploaded identity" → `R2-11` |
| R-12 `_dtype` input bound | **FIXED_CORRECT** | Bounds are back to `T: CudaDType` (`reduce_ops.rs:374,394,414,655,659`); lead probe: `bool` *is* in `CudaDType` at HEAD (the `CudaArith` list has no bool — that is what `D5` misread) and `sum_with_dtype::<f64>` on a bool tensor compiles and returns the right value. Residual complex-accumulator/UX hole is a separate low finding → `R2-20` |
| R-13 translation corpus false claims | **FIXED_INCOMPLETE** | Every site round 1 named is fixed; residuals are `E1`-`E4` (skill info rule, ADR route order/ceiling, retired `potrf` route, CI/test enumerations). → `R2-13`..`R2-16` |
| R-14 false user-facing failure claims | **FIXED_INCOMPLETE** | Capability tables are fixed; the failure-policy prose is still wrong at four sites (`matrix_power.rs:15-21`, `linalg/doc.md:307-309`, `det.rs:12-13`, `slogdet.rs:13-14`: "errors"/"fails with the factorization's info" where the default policy is `Ok` + NaN + poison record). `f-fresh-eyes`' FIXED_CORRECT checked the capability claims, not this prose; B/E/lead agree. → `R2-10` |
| R-15 `relayout2d` cap claim | **FIXED_CORRECT** | False "every operand is square" claim replaced by the real `65535·32` cap and clean `InvalidLayout` (`kernels/transpose.rs:59-64,81-92`); pre-existing refusal test. |
| R-16 X-symbol probe caching | **FIXED_CORRECT** | Both predicates cache in `OnceLock` (`x_symbol.rs:120-140`); entries are cached too. |
| R-17 diagnostic/comment inaccuracies | **FIXED_CORRECT** | sytrf/orgqr/sysv/xgeqrf wording fixed as cited. One instance of the same class survives in `xpotrf` → `R2-14` |
| R-18 plan/task ids in tracked code/commits | **STILL_OPEN** (record-only) | Commit subjects/bodies still carry `C9/C8/C7/...` (34 commits) and the fix pass added one tracked-code phrase ("the plan's order", `qr/xgeqrf.rs:9`). Branch is unpushed, so a rewrite is an owner decision; no code defect. → `R2-22` |
| R-19 facade clippy coverage narrowing | **FIXED_CORRECT** | Named feature list is documented; `dynamic-linking` is in the CUDA clippy line; all clippy gates rc=0. Residual note only (`clippy.yml` lists the feature set line-by-line). |
| R-20 duplicate `SAFETY` comment | **FIXED_CORRECT** | Single comment at the `buffer_size` call. |
| R-21 singular-GETRF `info` policy | **FIXED_CORRECT** | `getrf` uses `NegativeOnly` with the singular case declared as data; `run()`/`internal_run()` keep `AnyNonzero`; `det`/`slogdet`/`inv`/`lu` behaviour matches the declarations. |
| R-22 `gesv`/`sysv` argument checks | **FIXED_INCOMPLETE** | The check order was fixed, but the hoisted `ldb >= nrhs` rejects valid ColMajor wide-RHS solves (fix-induced, **reproduced**) → `R2-01`; `sysv` still validates `b`'s layout only inside `pack_r2c` after the factorization is enqueued, and its comment claims the builder does it → `R2-07` |
| R-23 `ipiv` narrowing | **FIXED_CORRECT** | Driver and shared-body pivot assertions (`cusolver/solve/xgetrf.rs:314-315`, `lu_factor.rs:20-31`, `lu.rs:127-128`). |
| R-24 unknown gate value | **FIXED_CORRECT** | `route.rs:23-36` warns-and-auto; unit tests for values and the forced-arm restore; two-arm test skips loudly without the X symbol. |
| R-25 pinned host workspace | **FIXED_CORRECT** | Pinned, word-aligned, `host_words = host_bytes.max(1).div_ceil(8)`; R-26 policy implemented. Residuals belong to the tests/perf/doc: `R2-03`, `R2-06`, `R2-12` |
| R-26 query-null policy | **FIXED_CORRECT** | Row-major arms query with null against the packed scratch; `sizes_*` pointer independence pinned by a unit test. The test's evidence is weaker than the doc claims (`A3`) and one test is unsound (`A1`) → `R2-21`, `R2-03` |
| R-27 dropped CPU assertions | **FIXED_CORRECT** | 0 removed / 16 added assert lines in the shared bodies; the two restored assertions run on CPU (`matrix_power.rs:282-284`, `func_c64/ldl.rs:195-202`) and the OpenBLAS gate is green. |
| R-28 `DeviceChangeAPI` rationale | **FIXED_CORRECT** | `rstsr-core/src/storage/conversion.rs:3-9` states the true reason; the projection form is in every impl. (The PR draft repeats the old reason → `R2-23`.) |
| R-29 faer `split_inner` guard | **FIXED_CORRECT** | Twin delegates to `stack::stack_split_layout`; `inner_ndim == 0` guard and its test exist. |
| R-30 pivot kit coverage | **FIXED_CORRECT** | `PivotWidth for i64` instantiated; kit test covers i32/i64, both bases, conversions and the LDL helpers through the split wrapper. |
| R-31 `ldl_sanitize` clamp | **FIXED_CORRECT** | Clamp declared (`func_impl/ldl.rs:33-36`), in-bounds (malformed pair → `p=0`, a no-op), conforming pivots unaffected. |
| R-32 `slogdet` sign NaN | **FIXED_CORRECT** | Kernel sign expression matches CPU `ext_sign` exactly (NaN→NaN, ±0→0, ±inf→±1, complex `d/mag` with 0→0); unit test pins it. Duplicate claim: the sign lives in one kernel, so "serial and stack paths" was imprecise wording, not a hole. |
| R-33 empty/zero-size cells | **FIXED_INCOMPLETE** | One 0×0 cell for six entries plus one empty-batch shape; many entry-specific empty shapes are untested and the test docstring overstates ("the entries' explicit early returns: no launch"). Lead probe: 29 empty cases across all entries all return `Ok` — no live bug, coverage gap only. → `R2-09` |
| F-1 FP64 fixed-point emulation | **FIXED_CORRECT** | Chain `[Cublas, CublasEx]`, Lt excluded, pre-13 declines, mantissa refusal ahead of dispatch, math mode restored on failure; both routes measured emulating on this GPU. Residuals: the library-side emulation strategy is never set → `R2-04`; the regression test cannot see emulated-vs-native → `R2-19` |

## New findings — priority / severity / fix-confidence

Priority: **P1** = fix before merge; **P2** = fix before merge if cheap, else first follow-up;
**P3** = follow-up / record-only. Severity: critical / high / medium / low (round-2 scheme:
wrong results/UB/panic on valid input or broken public build = critical; functional bug on a
common path or unmet core spec = high; edge-case bug or misleading output/test gap hiding bugs
= medium; stale doc/style/perf/latent = low). Fix-confidence = confidence that the proposed
fix is correct and complete.

| # | ID | prio | category | severity | fix-conf | finding | file:line (HEAD) | source |
|---|---|---|---|---|---|---|---|---|
| 1 | `R2-01` | P1 | correctness (regression) | **medium** | high | GESV's hoisted `ldb >= nrhs` assert rejects valid ColMajor wide-RHS solves (`nrhs > n`) and valid `f`-contiguous `b` on a row-major device; regression from the R-22 order fix (`0735ccd4`); reproduced with a public builder and at entry level. | `driver_impl/cusolver/solve/gesv.rs:54-56`; builder `linalg/lapack_solve/gesv.rs:101-112` | B1 / LEAD-1 |
| 2 | `R2-02` | P1 | spec / build (regression) | **medium** | high | `!cfg!(cusolver_x_symbols)` makes the build const a **floor** in the default (runtime-resolution) mode, reversing D18/route-gate docs: a 12.6-bindings build on a 13.4 library reports `Xsytrf`/`Xhetrf` unavailable, and two lib tests fail (repro). | `cusolver_wrap/x_symbol.rs:122,133`; docs `x_symbol.rs:1-9`, `cusolver_wrap/doc.md:18`, ADR-0013 §5 | A4 (`a-driver-tier.md`), E2 |
| 3 | `R2-03` | P1 | tests / soundness | **medium** | high | The new workspace-size test passes a **destroyed** `Params` handle to every query (`let params = Params::new_f().unwrap().cu();` drops the guard at the end of the statement): test-only use-after-free, can segfault or mask what the test is cited for. | `cusolver_wrap/x_routine.rs:333` (guards destroyed at `:34-39`; calls `:352-381`) | A1 |
| 4 | `R2-04` | P1 | spec | **medium** | medium | `EmulatedFixedPoint` never sets cuBLAS's **emulation strategy**: classic route sets only the math mode, Ex passes only the compute type; the handle default is `PERFORMANT` ("emulate when it provides a performance benefit", env-overridable), so the library may silently run native FP64 — the very fallback F-1 removed crate-side. Project memory (phase-0 probe P8) measured the same mechanism on cuSOLVER: mode alone did nothing, math mode **and** `EAGER` were both required; NVIDIA's fixed-point samples set `EAGER`. Not reproducible as wrong numbers on this GPU (emulation is the faster path here), but the "no native fallback" promise is unenforced across GPUs/shapes/env. | `matmul/drivers/cublas.rs:252-263`, `cublas_wrap/math.rs:67-105`, `matmul/drivers/cublas_ex.rs:193-204`; promise `mode.rs:51-56`, `matmul/doc.md:405-406` | C1 |
| 5 | `R2-05` | P1 | tests | **medium** | high | The statement ratchet's `NAME_ONLY` row (`src/linalg/ref_impl_blas.rs`) skips the **whole name loop**, so neither the function set nor any body is checked for the file that holds the shared reference implementations: CPU 58 public fns vs device 20 are compared nowhere, while the test header and round-1 record claim a function-set ratchet. A missing/extra shared helper passes green. | `tests/entry_develop/test_statement_parity.rs:41-49,694-698,936-938` | D1 / LEAD-2 |
| 6 | `R2-06` | P2 | performance | **medium** | medium | Each X call allocates/frees a pinned host workspace plus a params/query dance even when the queried host size is 0, and the new entries are dominated by it: 5×5 `det_f` **628 µs/call**, `slogdet` 633, `inv` 723, `cholesky` 637, against 17 µs for a plain `sum_f` and 18.8 µs for `solve_triangular`; a 200/500-slice stacked `det` pays **624 µs/slice** (124.9 ms for 200). A2 measured the isolated `XWorkspace` sequence at 384-386 µs (vs 2.1 µs background, 1.2 µs memset). Cheap partial fix: skip the pin when `host_bytes == 0`; fuller fix: per-handle grow-only pinned scratch. No host-wait policy change is needed — the host workspace is consumed before the call returns (see `R2-12`). | `cusolver_wrap/x_routine.rs:42-77` (`XWorkspace::new_f`), called per query+call; e.g. `driver_impl/cusolver/solve/xgetrf.rs` | A2 + lead probe |
| 7 | `R2-07` | P2 | correctness / spec (parity) | low | high | `sysv` validates `b`'s layout (via `testify_ld` inside `pack_r2c`) only **after** the factorization has been enqueued and `a` mutated; the CPU builder validates `b` before any device work. An invalid-`b` call therefore destroys a mutable `a` on CUDA but not on CPU (same `InvalidLayout` predicate, different side effect). The comment at `:113-114` also says "B's is the builder's `testify_ld`", which the CUDA builder never calls. | `driver_impl/cusolver/solve/sysv.rs:113-120,127-130`; CPU reference `blas-traits/.../lapack_solve/sysv.rs:76-86` | A (R-22 row) |
| 8 | `R2-08` | P2 | tests | low | high | R-9's residual: both new complex reduction shapes stay under `choose_split`'s `n_contract·n_out ≥ 1<<20` gate, so `split = 1` and neither complex combine kernel ever renders/executes; the test comments assert the opposite ("4096 splits", "the warp combine"). Lead probe: the big-shape paths are correct at runtime (c64 `sum`/`l2_norm`/`var` match CPU ≤1e-10), so this is regression coverage, not a live bug. Missing cells: e.g. `[1024,2048] c64` sum axis 1 (lanes 32, split 4) and `[131072,8] c64` sum axis 0 (split 512, serial combine). | `tests/entry_develop/test_reduce_complex.rs:180-260`; plan `kernels/reduce_plan.rs:297-309` | D2 / C / LEAD |
| 9 | `R2-09` | P3 | tests | low | high | R-33's residual: the empty-system test covers one 0×0 cell for six entries plus one empty batch shape, while the docstring says "the entries' explicit early returns: no launch"; `solve_symmetric`/`ldl` empty-batch, `[2,0,n,n]`, `[n,n,0]` (ColMajor), `[2,3,0,0]` cells are missing. Lead probe: 29 empty cases across the entries all return `Ok` with the expected shapes — no live bug. | `tests/entry_develop/test_linalg_entries.rs:1360-1398` | D3 |
| 10 | `R2-10` | P2 | docs | low | high | R-14's residual, four rustdoc sites still say a singular slice "errors"/"fails with the factorization's `info`", while the shipped default policy is `Ok` + NaN-filled slot + poison record (raise only under `linalg_check_info`). | `linalg/func_impl/matrix_power.rs:15-21`, `linalg/doc.md:307-309`, `linalg/func_impl/det.rs:12-13`, `linalg/func_impl/slogdet.rs:13-14` | B (R-14 row), E |
| 11 | `R2-11` | P3 | docs | low | high | `getri`'s module docs still describe the identity as host-built/uploaded ("uploaded identity", "one H2D upload"); HEAD builds it on the device (`eye_f`), the R-11 fix. | `linalg/doc.md:61,191,204`; code `linalg/lapack_solve/getri.rs:29-31` | B2 |
| 12 | `R2-12` | P2 | docs / risk | low | high | The claim "the call **blocks the host**" (`cusolver_wrap/doc.md:62-64`, `xgesvd.rs:22-23`, and the skill text added by `b5680199`) is false, and it is the justification written for freeing the pinned host workspace immediately: measured, `Xgesvd` returns with pending device work (`cudaStreamQuery` = `cudaErrorNotReady`) on 4 shapes. Poisoning the host workspace immediately after return changed nothing (bitwise-identical outputs, nondeterminism ruled out) — so the immediate free is safe in the tested paths, but the *reason* given is wrong and no documented invariant protects a future shape/algorithm. Fix the wording to "the host phase consumes the workspace before the call returns (measured)" and either add a guard (record an event in `XWorkspace` and wait in `Drop` when `host_bytes > 0`) or record the experiment as the contract. | `cusolver_wrap/doc.md:60-65`, `driver_impl/cusolver/svd/xgesvd.rs:19-23`, `x_routine.rs:42-77` | LEAD-3 / F U1 (premise) + lead experiment |
| 13 | `R2-13` | P3 | docs (skill) | low | high | The `cuda-linalg-translation` skill still says the info rule is future work ("needs a rule; add it with that routine") and names "the four entries with a report"; HEAD has `InfoRule` (two rules, `getrf` uses both) and 15 `func_impl` files (+ slogdet's nd body) calling `with_slice_index`. A translator following the skill reintroduces R-6-class defects. | `rstsr-agents/skills/cuda-linalg-translation/SKILL.md:231-233,260-264` | E1 |
| 14 | `R2-14` | P3 | docs | low | high | Retired-route description survives in `xpotrf.rs`: "there is no typed `cusolverDn<t>potrf` twin to prefer" — cudarc declares all four, the typed route was retired by choice (route order prefers the ungated X entry); `xgeqrf.rs` already words this correctly. The parity skill's R1 example still cites the deleted `potrf.rs` instead of the live `sytrf.rs`/`xsytrf.rs` pair. | `driver_impl/cusolver/solve/xpotrf.rs:12-18`; `rstsr-agents/skills/driver-translation-parity/SKILL.md:42-44` | E3 |
| 15 | `R2-15` | P3 | docs / spec | low | high | ADR-0013 §5 records the X gate mechanics but not the owner's three-tier route order, and its "build-time version as the ceiling under `dynamic-linking`" sentence is the wrong contract for that mode (no name resolution there; the six symbols are direct-linked). Fold the sentence fix into R2-02's scope. | `rstsr-agents/adr/adr-0013-cuda-linalg-tier.md:164-169`; `cusolver_wrap/doc.md:18` | E2 (with A4) |
| 16 | `R2-16` | P3 | docs / CI | low | high | Stale enumerations: `tier3-cuda.yml:7` says "180 tests" (214 at HEAD, 185 on main), `testing.md:103-109` omits `entry_row_cuda`/`tests_issues`, the path-parity table's `gesdd` rows say "general-class gap notice" where cuSOLVER has no `gesdd`, and the parity §7 heading "eigensolvers" now also covers the `svd` refusal. | `.github/workflows/tier3-cuda.yml:7`; `rstsr-agents/rules/testing.md:103-109`; parity skill §7 | E4 / LEAD-4 |
| 17 | `R2-17` | P3 | docs | low | high | The `candidates()` doc table still lists `tiled`/`naive` for `EmulatedFixedPoint`; HEAD's match arm returns `[Cublas, CublasEx]` and `matmul/doc.md:405` says the opposite. | `matmul/drivers/mod.rs:391` (table) vs `:406-410` (match) | F2 |
| 18 | `R2-18` | — | tests / build | — | — | **WITHDRAWN (review error)**: the `build.rs` tests *are* compiled and run — `lib.rs:263-267` has `#[cfg(test)] #[path = "../build.rs"] mod build_script`, and `cargo test -p rstsr-cuda --lib build_script` runs 3 tests (all pass). No change needed. | `crates-device/rstsr-cuda/build.rs:185-236`; `src/lib.rs:263-267` | F3 |
| 19 | `R2-19` | P3 | tests | low | medium | The fixed-point regression guard cannot see the bug class it guards: every route is compared **to the CPU** at 1e-9, so a silent native-FP64 fallback (exact, ~1e-16) passes — including the pre-fix Lt behaviour and R2-04's failure mode. No fixed-point cell forces the Ex batched/transposed branch; the pre-13 `else` arm is never run because the 12.6 gate only `cargo check`s. Add a classic-vs-Ex relative check (≤1e-12), batched/transposed cells, and a 12.6 *test* run. | `tests/entry_develop/test_matmul_modes.rs:172-233` | C2 / D4 |
| 20 | `R2-20` | P3 | spec / API | low | medium | The `_dtype` reduce bounds do not encode the element→accumulator cast, in both directions: (a) complex operand + real accumulator compiles and then fails in NVRTC ("no suitable conversion from `rstsr_c64` to `double`") where the CPU is a Rust compile error; (b) a CPU-supported complex accumulator for a real operand (`sum_with_dtype::<c64>`, valid at the review's fixed point) is rejected by `TOut: CudaReal` although the kernel supports a complex accumulator. Direction (b) is a capability narrowing the fix left in place. Fix: a sealed cast marker for (a), relax `sum`/`prod` `TOut` (keep `mean`/`var`/`std` real) for (b), or declare both in docs. | `reduce_ops.rs:365-367,374-375,394-395,414-415,655-659`; kernel cast `kernels/reduce_unary.rs:238` | F1 (+ lead probe; `D5`'s bool case rejected, see below) |
| 21 | `R2-21` | P3 | tests | low | medium | The pointer-independence test cannot see the `gesvd` query policy it is cited for: `sizes_gesvd` is always called with `jobu='N'`, `jobvt='N'`, null `U`/`VT`, so the row-major null-query policy for U/VT-bearing jobs is untested; `doc.md:65-67` overstates what the test establishes. | `cusolver_wrap/x_routine.rs:283-318,327-381`; `cusolver_wrap/doc.md:65-67` | A3 |
| 22 | `R2-22` | P3 | standards (record-only) | low | n/a | R-18 residual: plan/task ids remain in all 34 commit messages and one tracked-code phrase added by the fix pass (`qr/xgeqrf.rs:9` "the plan's order"). The branch is unpushed, so a history rewrite is possible but is the owner's call; not a code defect. | commit log; `driver_impl/cusolver/qr/xgeqrf.rs:9` | E (R-18 row) |
| 23 | `R2-23` | P3 | record-only | low | n/a | Review-record/PR-draft hygiene: `pr-draft/PR-1.md` still describes `c173480d`/29 commits/202 cells, the wrong X-route, "`matrix_power` stays real" and the removed `DeviceChangeAPI` rationale, and predates F-1/R-1/R-5/R-6/R-25/R-26; the round-1 aggregate still presents the fix pass as an uncommitted worktree. Regenerate the PR body before opening the PR; the round-1 record is superseded by this file. | `pr-draft/PR-1.md`; `review/LEAD-AGGREGATE.md:4,28-38,509` | E5/E6 |

### Detailed notes on the P1 items

#### R2-01 — GESV wide-RHS regression (reproduced)

The R-22 fix hoisted the driver's layout checks above the `match order`:

```rust
// driver_impl/cusolver/solve/gesv.rs:54-56
rstsr_assert!(lda >= n, InvalidLayout, ...)?;
rstsr_assert!(ldb >= nrhs, InvalidLayout, ...)?;
```

For ColMajor, `ldb` is the *number of rows of `b`* = `n` (Fortran `LDB >= max(1,N)`); it only
coincides with `nrhs` in the row-major bridge (`LDB >= max(1,NRHS)`). So a *column-major*
`n×nrhs` operand with `nrhs > n` is rejected (`ldb = n < nrhs`), and the builder's
`F`-preferring `b` on a row-major device takes the same arm. Reproduced both ways with the
public builder and at entry level:

- `DeviceCuda::default()` + `set_default_order(ColMajor)`; `solve_general((a[2,2], b[2,3]))`
  → `InvalidLayout(... gesv.rs:56 ... ldb >= nrhs)`; `solve_symmetric` with the same shape
  succeeds (it carries no such check).
- `DGESV` builder, row-major device, `a.c()` + `b.f()` (`b` `f`-contiguous) → same error;
  entry-level row-major with an `f`-contiguous `b` succeeds because the entry normalizes the
  order first, so the public entries only hit the bug through the ColMajor device.
- Pre-fix (`0735ccd4^`) the asserts were inside the `RowMajor` arm only (lines 81/89), i.e.
  correct by accident for ColMajor; the hoist made the build's `ldb` check order-blind.

Fix: make the minimum order-dependent —
`RowMajor => ldb >= nrhs.max(1)`, `ColMajor => ldb >= n.max(1)` — keeping `lda >= n` (A is
square in both orders). Add an `nrhs > n` ColMajor cell and a row-major `f`-`b` builder cell;
no existing test uses `nrhs > n`.

#### R2-02 — build const as a floor (reproduced)

`indefinite_available`/`hermitian_solve_available` short-circuit on
`!cfg!(cusolver_x_symbols)`, but in the default (non-`dynamic-linking`) mode the symbol is
resolved from the loaded library by name (`resolve`, `x_symbol.rs:293-311`) — the cfg is only
the *direct-link* switch. Consequence: a default-mode build with the 12.6 cudarc bindings on a
13.4 runtime reports the generic entries unavailable even though they are exported. Reproduced:
`CUDARC_CUDA_VERSION=12060 RSTSR_DEV=1 cargo test -p rstsr-cuda --lib -- --test-threads=1`
→ 212 passed, 2 failed:
`sysv::tests::the_symmetric_and_hermitian_forms_are_solved_apart` and
`sytrf::tests::hermitian_complex_is_factored_through_the_generic_entry`, both
`UnImplemented(... needs cusolverDnXhetrf (CUDA 13.4) ... )` on a library that exports it.

Fix: drop `!cfg!(cusolver_x_symbols) ||` from both predicates and let `resolve` decide (it
already returns `Err` for `dynamic-linking` + cfg-off and for `RSTSR_CUDA_GATE=legacy`), then
update the contract text (with `R2-15`): the build const is neither ceiling nor floor in
default mode; it is the direct-link set under `dynamic-linking`. CI only `cargo check`s
`cuda-12060`; add (or record) a pinned-mode *test* run on a 13.4 runner.

#### R2-03 — dangling `Params` in the query test

`workspace_query_is_pointer_independent` binds `let params = Params::new_f().unwrap().cu();`
— `Params::cu()` returns a raw pointer and the guard's `Drop` calls
`cusolverDnDestroyParams` at the end of the statement; all `sizes_*` calls then pass the freed
handle. The test happens to pass because the freed block still looks like a params object; it
is the only genuinely unsound test-only unsafe block in the tree (production sites keep the
guard). Fix is two lines: bind the guard, then take `.cu()` from it. It is the evidence for the
R-26 query policy, so it should be fixed before relying on that evidence.

### Detailed notes on the P2 items

- **R2-04** — set the strategy around the call, next to the math mode: save
  `cublasGetEmulationStrategy`, set `CUBLAS_EMULATION_STRATEGY_EAGER`, run, restore; apply to
  the classic and Ex routes (and the `syrk` path that asks the same mode). cudarc 0.19.10 binds
  both calls; thread the cfg gate the way `cublas_math_mode`/`cublas_fixedpoint_math` are
  gated. Then the mode means "emulate", not "ask the heuristic"; document the env variable if
  the strategy is deliberately left to the user.
- **R2-06** — `XWorkspace::new_f` allocates a `CudaBuffer` (device) + `PinnedBuffer<u64>`
  (host) per X call, both for the query and the compute call, and pins 8 bytes even when
  `host_bytes == 0`. Cheap partial fix: pass null / skip the pin when `host_bytes == 0`
  (cuSOLVER accepts `bufferOnHost = NULL` for zero size); fuller fix: one grow-only pinned
  scratch per handle (the host workspace is dead after the call returns) and a pooled
  `InfoSlot` buffer/event. Measure with `probe_percall` before/after.
- **R2-07** — validate `b`'s layout in the builder before `driver_sysv` (a
  `let _ = b.view().testify_ld(order, "B")?;` for `nrhs > 0`), matching the CPU builder's
  statement order; the comment then becomes true.
- **R2-08** — add one split>1 and one combine-bearing complex cell (shapes above), and correct
  the comments. The lead's CPU comparisons at those shapes already pass, so the cell is
  expected green without code changes.
- **R2-10/11/12/13/14/15/16/17** — wording/count fixes only; no code impact. For R2-12 use the
  measured facts: `cudaStreamQuery` is `cudaErrorNotReady` immediately after
  `cusolverDnXgesvd` returns; overwriting the host workspace right after the call and syncing
  leaves the outputs bit-identical on 300×200, 200×50, 1000×800 and 120×120 (jobu/jobvt `A`)
  runs — the routine consumes the host workspace before returning while its device work is
  still in flight.

## Rejected / not findings (re-evaluation)

These reviewer points were checked and deliberately **not** turned into findings; recording them
prevents an over-review in the next round.

| point | verdict | why |
|---|---|---|
| `U1` (F) — pinned host workspace may be freed while the library still reads it (potential use-after-free) | **rejected as a defect; recorded as a risk note in `R2-12`** | The licence-to-free rests on an unverified claim, but the claim does not need to be true for the free to be safe: the host phase is a *host* computation (the library cannot keep reading caller pageable/pinned memory across an async boundary without a documented staging contract). Lead experiment: 4 Xgesvd shapes — after the call returns (`cudaStreamQuery` = NotReady, i.e. device work pending), overwriting the whole host workspace with `0xFF` before the stream sync leaves S/U/VT bit-identical to a clean reference run (determinism baseline verified); so no host read happens after return on these paths. The actionable part is the false "blocks the host" wording (`R2-12`), plus the option of a cheap event-in-`Drop` guard. |
| `D5` (D) — R-12's `bool` case still does not compile because `bool` is not `CudaDType` | **rejected (false premise)** | `bool` **is** in `CudaDType` at HEAD (`dtype.rs:29-44`: `[bool] ["bool"]`); `CudaArith` (the arithmetic list) has no bool, which is what `D5` read. Lead probe: `sum_with_dtype::<f64>` on a `Tensor<bool, DeviceCuda>` compiles and returns the correct sum (3 for `[true,false,true,true]`). R-12 is FIXED_CORRECT; the remaining dtype-bound issue is F1's complex case (`R2-20`). |
| `f-fresh-eyes`' R-14 = FIXED_CORRECT | **overstated** | It checked the capability tables (fixed); the failure-policy prose is still wrong at four sites — see `R-10`. Verified by the lead's own read. |
| `f-fresh-eyes`' "`build.rs` parser proven correct" | **accepted** — the parser is correct for all 19 cudarc spellings; the guard runs (via `lib.rs:263-267`); `R2-18` withdrawn | — |
| `check_facade_nodefault` rc=101 | **not a defect** | Documented design: `--no-default-features` requires an explicit CUDA version; the gate is expected to fail this way and is recorded in `lead/gates-run.log`. |
| R-2/R-3 "already fixed" re-checks | **fixed; no finding** | The code and gates show the fix; the guard test runs (`R2-18` withdrawn); the stale PR text (`R2-23`) remains. |
| Reviewer points on `XWorkspace` lifetime, `PinnedBuffer` API/soundness, `stack_split_layout`, LDL kit equivalence, `relayout2d` cap, reduce plan/geometry, cuBLAS mode plumbing, `flags.rs` docs (zgemm fixed-point is policy, documented), `fixedpoint_mantissa_bits` wording, `InfoRule`, transpose `operand_slice` | **checked, no finding** | Covered by `c-kernels-shared.md` "Checked, no finding" and `a-driver-tier.md`; the lead found no additional reachable path. |

## Lead reproductions and probes (round 2)

All probes are under `../probe-entry/` (path dependency on the reviewed checkout; run with
`CUDARC_CUDA_VERSION=13040`). The `rstsr` checkout was not modified.

| probe | what it shows |
|---|---|
| `probe_gesv_wide` | `R2-01`: ColMajor device `solve_general((a[2,2], b[2,3]))` → `InvalidLayout` at `gesv.rs:56`; `solve_symmetric` with the same shape succeeds; builder `DGESV` with `f`-`b` on a row-major device fails the same way. |
| `CUDARC_CUDA_VERSION=12060 … cargo test -p rstsr-cuda --lib` | `R2-02`: 212 passed, 2 failed (hermitian sysv/sytrf), on a 13.4 library that exports the symbols. |
| `probe_percall` | `R2-06`: 5×5 per-call costs — `sum_f` 17.0 µs, `solve_triangular` 18.8 µs, `det_f` 627.7, `slogdet` 632.7, `cholesky` 636.9, `inv` 723.1; stacked `det` 624.5 µs/slice (200 slices 124.9 ms; 500 slices 314 ms in the earlier run). XWorkspace isolated per-call churn: 384-386 µs (A2). |
| `probe_big_reduce` | `R2-08` context: c64 sum axis 1 on `[1024,2048]` (lanes 32, split 4), c64 sum axis 0 on `[131072,8]` (split 512, serial combine), `l2_norm_axes` and `var_axes` — all equal to the CPU within 1e-10, i.e. the complex split/combine kernels are correct but untested in-tree. |
| `probe_empty` | `R2-09` context: 29 empty-input cases (`0×0`, `0×3`, `3×0`, empty batch `[0,3,3]`, empty RHS, all 17 entries' families) all return `Ok` with the expected shapes; no panic, no spurious error. |
| `probe_dtype_bounds` | `R2-20` context: bool→f64 compiles and works (rejects `D5`); complex operand→real accumulator compiles then NVRTC-fails with a clear "no suitable conversion" message; complex accumulator for a real operand is a Rust compile error (`TOut: CudaReal`) though the CPU accepts it. |
| `xgesvd_host_ws.cu` (nvcc, `-ccbin /usr/bin/g++`) | `R2-12`/`U1`: `cusolverDnXgesvd` returns with `cudaStreamQuery` = `cudaErrorNotReady` (4 shapes, host workspace 200 KB-3.3 MB); poisoning the pinned host workspace immediately after return and syncing reproduces the reference outputs bit-for-bit — so the call is **not** host-blocking but the host workspace is dead before return on these paths. |

## Gate summary (round 2)

`lead/gates-run.log`, wrapper `lead/gates.sh`, per-gate logs in `lead/gates/`. All expected
green: fmt; `rstsr-core --lib` 201 passed (+3 ignored); `rstsr-linalg-traits --lib` 7;
`rstsr-native-impl --lib` 3; `rstsr-blas-traits --lib` 29; `rstsr-cuda --lib` 214;
`--test entry_develop` 263; `--test entry_linalg_cuda` 206; `--test entry_row_cuda` 249;
OpenBLAS `dynamic_loading` `tests_linalg_func` 409 / `tests_driver_impl` 132 / `tests_zero_size`
29; three CI clippy lines rc=0; `check_cuda_12060` rc=0 (check only — see `R2-02`/`R2-19`); 
`check_cuda_dyn13040` rc=0; `check_facade_noenv` rc=0; `check_matmul_nofp` rc=0;
`check_facade_nodefault` rc=101 expected by design.

## Suggested hand-off order

1. `R2-01` (correctness regression), `R2-02` (config regression; its doc contract text together
   with `R2-15`), `R2-03` (test UAF), `R2-04` (emulation strategy) — one small fix commit each
   or one grouped "review round 2 fixes" commit; re-run `lead/gates.sh` afterwards.
2. Cheap halves of `R2-05` (`NAME_ONLY` name loop) and `R2-06` (skip pin when host size 0)
   before merge if the merge window allows; the rest of `R2-06` can follow.
3. Everything P2/P3 docs/tests as a follow-up pass; `R2-22`/`R2-23` are owner/record decisions
   (branch history rewrite is possible — the branch is unpushed — but not required for a
   correct merge).
4. Regenerate `pr-draft/PR-1.md` from HEAD (`b5680199`) plus the round-2 fixes before opening
   the PR (`R2-23`).

## Fix pass (2026-12-10) — the high fix-confidence set

The owner ruled: fix **all findings with fix-confidence high** (16 of 23). That set —
`R2-01`, `R2-02`, `R2-03`, `R2-05`, `R2-07`, `R2-08`, `R2-09`, `R2-10`, `R2-11`, `R2-12`,
`R2-13`, `R2-14`, `R2-15`, `R2-16`, `R2-17`, `R2-18` — is fixed and committed as `a8692a25`
on `rstsr` branch `261210/cuda-linalg-rest-review2` (off `b5680199`; branch unpushed).
Deferred, unchanged:
`R2-04` (fix-confidence medium, spec decision), `R2-06` (medium, perf design), `R2-19`,
`R2-20`, `R2-21` (medium), and the record-only `R2-22`/`R2-23`.

The pass found one review error and two sub-claims to correct: **`R2-18` is withdrawn** (the
`build.rs` tests do run through `lib.rs`'s `#[path]` module; `cargo test -p rstsr-cuda --lib
build_script` = 3 passed), **`R2-14`'s `potrf` sub-claims** (the legacy typed file does not
exist at HEAD; cudarc does declare the typed entries; no typed route is wired), and **`R2-08`'s
combine-template labels** (warp is `[131072,8]`, thread is `[1024,2048]`). The worktree counts
are 215 `--lib` (214 + the `R2-01` regression test), 264 `entry_develop`, 206
`entry_linalg_cuda`, 249 `entry_row_cuda`; the 12060-pin `--lib` run that reproduced `R2-02`
is now 215 / 0 (HEAD: 212 / 2). Every gate is green; details, per-finding changes and the file
list are in `FIX-ROUND.md`. Its 2026-12-10 follow-up probe for the deferred `R2-06` shows the
X-routine host workspace is 0 for potrf/getrf/sytrf/syevd/geqrf (only gesvd has one) and that a
NULL host pointer is accepted there, which makes the cheap half of `R2-06` a straightforward
follow-up.

## Follow-up pass (2026-12-10) — the deferred medium items, minus the matrix modes

The owner deferred `R2-04` and `R2-19` to a next, matrix-mode task and asked for the rest.

- `R2-06` stage 1 **fixed** in the working tree: the pinned host workspace is skipped when the
  query asks for none (device buffer stays per-call). Measured 5x5 per call: `det` 628 -> ~50 us,
  `slogdet` 633 -> ~55, `inv` 723 -> ~80, `cholesky` 637 -> ~25, stacked `det` 624 -> ~45 us/slice.
  SVD is unchanged (its ~380 us pin is under 10% of a 3.5-8 ms call), so stage 2 is backlog by
  measurement.
- `R2-21` **fixed**: the query test now compares null-vs-live U/VT pointers for the `'S'`/`'A'`
  gesvd jobs and the doc sentence names what is covered.
- `R2-20(a)` **fixed**: complex element + real accumulator is rejected before NVRTC with
  `UnImplemented` in all five `_dtype` rows, with a regression test; `R2-20(b)` (real element into
  a complex accumulator) is declared a CUDA narrowing in the module docs.
- Gates: `--lib` 216 (host, device 13040, 12060 pin), `entry_develop` 265, `entry_linalg_cuda`
  206, `entry_row_cuda` 249, fmt/clippy/feature-check all green; details in `FIX-ROUND.md`.
- `R2-22`/`R2-23` remain record-only / PR-time. The follow-up work is committed as `e117a855`
  on `261210/cuda-linalg-rest-review2`; PR readiness is assessed in `PR-READINESS.md`.

The matrix-mode pair is the next task: `R2-04` needs a contract ruling (probe: both routes already
emulate under DEFAULT/PERFORMANT on this GPU; EAGER is free and makes the promise testable) and
`R2-19`'s guard rework should follow it (two-sided accuracy band + batched/transposed cells +
12.6 test run).

# 01 — Do existing trajectory artifacts track CUDA device-implementation features?

**Question (Q1):** "check if existing trajectory repo have trackers on cuda device implementation features".

**Audit date:** 2026-12-15 (Asia/Shanghai).
**Audited state:**
- `RSTSR/` = `/scratch/rstsr_pack/rstsr` — branch `main`, HEAD `a73ec1cd` (2026-12-15, "runtime compute policies for the linalg drivers and cuTENSOR (#199)"), clean tree. Read-only; no builds/tests run by this audit.
- `TRAJ/` = `/scratch/rstsr_pack/rstsr-improve-trajectory` — HEAD `1d5d4ed0`, clean except the new untracked directory `2026-12-15-cuda-feature-tracker/`.
- Trait-level basis: `TRAJ/2026-12-15-cuda-feature-tracker/data/trait-diff.md` (generated 2026-12-15 by `scripts/trait_inventory.py`, same script as the 2026-11-29 audit) plus the current source files listed below. No cargo build/test was run.
- The trajectory repo explicitly has **no task tracker** and each directory "carries complete code and represents rstsr *as of that date*" (`TRAJ/CLAUDE.md:25-31`). Anything tracker-like is therefore a dated snapshot or a campaign log, not a living document.

---

## 0. Short answer

1. **Yes, there have been two comprehensive CUDA feature trackers, both produced on the pre-merge branch and both one-off snapshots:**
   - `TRAJ/2026-11-24-cuda-status-roadmap/` — the broadest feature tracker (14-area master status, function-level coverage matrix, missing device/op/linalg trait inventories, dtype and streaming matrices, prioritised roadmap). Baseline `261021/cuda @ 9c7d49a`.
   - `TRAJ/2026-11-29-cuda-openblas-parity/` — the most authoritative trait-level parity snapshot (`PARITY.md` + machine-generated `data/trait-diff.md` + `PR-READINESS.md`). Baseline `261021/cuda @ a253e18` (README at `f06bd2c`), reference `origin/main @ 57e07ba`.
2. **No single current feature tracker exists.** Both whole-backend trackers predate the merge of `rstsr-cuda` to `main` (PR #178, `6e373434`) and all later main-branch work (#181, #182, #185, #191, #194, #197, #198, #199). Everything after 2026-11-29 is a subsystem/campaign record: a linalg-only coverage map (`2026-12-03-cuda-linalg`), linalg-tier state/plan logs (`2026-12-06-cuda-eigh/FACTS-cuda-tier-state.md`, `2026-12-09-cuda-linalg-rest/PLAN.md`), CUBIN and compute-policy campaign records (`2026-12-08-cuda-cubin`, `2026-12-11-gemm-computetype-route`, `2026-12-14-cuda-linalg-compute-policy`).
3. **The old trackers are stale in specific, checkable ways.** The largest deltas since 2026-11-29: the whole cuSOLVER linalg tier (23 entries), `tril`/`triu`, `allclose`, complex reductions, K-order reductions, `astype`, CUBIN kernels, and runtime compute policies. The 2026-12-15 trait diff is `272 / 208 / 166 / 81 / 14` (OpenBLAS / CUDA / both / OpenBLAS-only / CUDA-only), versus `272 / 171 / 141 / 106 / 2` at 2026-11-29.
4. **A substantial set of old gaps is still true** (`OpNegAPI`, fancy/boolean indexing, `nonzero`, sort/search/set, `pack_tri`, mixed-integer bitwise, dtype scans/arg variants, core host-`Vec` gates, allocator/DLPack/graphs/peer copy/priorities, `publish = false`). These must not be "fixed" by over-correction when writing a new tracker.
5. **A new tracker should be a fresh 2026-12-15 snapshot of `main @ a73ec1cd`**, using the regenerated trait diff as its machine-checked skeleton and the current `lib.rs` / `tests/README.md` / `linalg/func_impl/` / `compute_mode.rs` as its per-family status, rather than an update of either old tracker.

---

## 1. Inventory: every tracker-like artifact

Legend for "Role": **FT** = feature/status tracker (whole backend), **CM** = subsystem coverage matrix or state snapshot, **CL** = campaign status log (tracks that campaign's tasks/commits/tests, not backend features), **REC** = record/evidence supporting a tracker, **NT** = not a tracker (experiment, review, decision, probe).

### 1.1 Whole-backend trackers

| ID | Artifact (under `TRAJ/`) | Date | Baseline | Scope | Format | Maintained? | Role |
|---|---|---|---|---|---|---|---|
| T1 | `2026-11-24-cuda-status-roadmap/README.md` | 2026-11-24 | `261021/cuda @ 9c7d49a` (`README.md:13-21`); PR #4 merged `6d17d04`; not on `main` | All 14 areas of the backend + top-10 next actions + "silent surprises" | Master status table with DONE/PARTIAL/MISSING/CORE/BY DESIGN + prioritised action table + defect list (`:46-61`, `:73-95`, `:99-127`) | One-off snapshot | **FT** (verdict + index) |
| T2 | `2026-11-24-cuda-status-roadmap/STATUS.md` | 2026-11-24 | same | Layer-by-layer status; missing device traits (§3), op traits (§4), 19 linalg entries (§5); dtype matrix (§6); streaming capability matrix (§7); tests/CI/benches/docs (§8); 11 known defects (§9); scope assumptions (§10) | Status tables + inventories + defect list (`:29-46`, `:50-70`, `:73-100`, `:104-129`, `:133-150`, `:154-203`, `:207-251`, `:255-310`) | One-off | **FT** (most detailed gap inventory at `9c7d49a`) |
| T3 | `2026-11-24-cuda-status-roadmap/COVERAGE.md` | 2026-11-24 | same | Function-level "ordinary rstsr/Array-API code" matrix in 4 tiers (A everyday, B sort/search/set, C cuSOLVER linalg, D device/dtype/interop/streaming) | Coverage matrix with legend `Y`/`P`/`N`/`B`/`X` (`:1-25`, `:29-217`) + "what common usage would require" (`:220-236`) | One-off | **FT** (user-facing view) |
| T4 | `2026-11-24-cuda-status-roadmap/ROADMAP.md` | 2026-11-24 | same | Prioritised checklist P0/P1/P2 with acceptance criteria, sizes, dependencies, suggested PR sequence, definition of done | Roadmap/checklist (`:14-90` P0, `:92-204` W2–W8, `:205-233` P2, `:235-251` PR sequence, `:253-282` definition of done) | One-off; unchecked boxes never updated | **FT** (roadmap half of T1) |
| T5 | `2026-11-24-cuda-status-roadmap/PR-4.md` | 2026-11-24 | PR #4 commit range | What PR #4 added that the trajectory had not recorded; corrections to the PR body; owner's three review directives | Narrative record (`:23-111`, `:133-209`) | One-off | **REC** |
| T6 | `2026-11-24-cuda-status-roadmap/EVIDENCE.md` | 2026-11-24 | same | How each status claim was checked: commits, trait-diff method, compile probes, code refs, test counts, perf provenance, what was not verified | Evidence/method doc (`:13-233`); trait inventory method `:35-110`, compile probes `:112-161`, test counts `:188-205` | One-off | **REC** (methodology template for a new tracker) |
| T7 | `2026-11-29-cuda-openblas-parity/README.md` | 2026-11-29, updated 2026-11-30 | `261021/cuda @ f06bd2c`; `origin/main @ 57e07ba` (`:3-7`) | Parity question + PR-readiness verdict; blocker table B1–B7/S1–S5; verification matrix; deliverables; method; environment; out-of-scope | Verdict + blocker status table (`:20-55`), verification table (`:57-75`), method (`:88-101`) | One-off (campaign lifetime) | **FT** (summary) |
| T8 | `2026-11-29-cuda-openblas-parity/PARITY.md` | 2026-11-29 | pinned `261021/cuda @ a253e18`, reference `origin/main @ 57e07ba` (`:3-5`; note README is at `f06bd2c`) | CUDA vs OpenBLAS: headline trait counts, user-facing capability tables by family (§1), missing-trait inventory grouped in 5 classes (§2), known B4 reduction limitation | Capability coverage matrix (✅/⚠️/❌) + grouped trait inventory (`:19-29`, `:31-180`, `:182-287`) | One-off | **FT** (most authoritative parity snapshot) |
| T9 | `2026-11-29-cuda-openblas-parity/PR-READINESS.md` | 2026-11-29/30 | same | Blockers B1–B7, should-fix S1–S9, notes, evidence commands, PR framing, deferred D1 (B4) | Audit record with severity sections (`:7-24`, `:25-372`, `:373-404`, `:405-567`, `:568-666`) | One-off | **REC** (readiness audit, not feature tracker) |
| T10 | `2026-11-29-cuda-openblas-parity/data/trait-diff.md` (+ `trait-impls-{cuda,openblas}.txt`, `scripts/trait_inventory.py`) | 2026-11-29/30 | same | Machine-checked device-trait surface: 272/171/141/106/2 (`:5-9`); three-way trait diff | Generated trait inventory (`:13-275`) + raw lists + generator script | One-off snapshot | **FT data** (machine-checked; ancestor of the 2026-12-15 baseline) |

### 1.2 Subsystem coverage matrices, state snapshots and campaign logs

| ID | Artifact (under `TRAJ/`) | Date | Baseline | Scope | Format | Maintained? | Role |
|---|---|---|---|---|---|---|---|
| T11 | `2026-12-03-cuda-linalg/COVERAGE.md` | 2026-12-03 | pre-implementation; `main @ 678f4fd` (`README.md:54-63`) | **Plan** mapping the rstsr linalg driver and entry surface onto cuBLAS/cuSOLVER: what maps (✓), composes (~), has no GPU route (—); batches W1–W5 | Per-driver + per-entry coverage matrix (`:1-71`) | One-off plan, superseded by implementation | **CM** (linalg only; planned, not verified status) |
| T12 | `2026-12-03-cuda-linalg/COMPUTE-MODES.md` | 2026-12-03 | same | Whether TF32 / CUDA-13 emulation math modes reach `trsm` and cuSOLVER; policy | Measurement + policy note | One-off | **CM/NT** (compute-mode policy input) |
| T13 | `2026-12-06-cuda-eigh/FACTS-cuda-tier-state.md` | 2026-12-06 | branch `261203/cuda-linalg-w1 @ 4131f5c5` (`:1-3`) | Read-only survey of the linalg tier state at that head: tree, builder shape, cusolver_wrap, `T::Real`, info/poison, tests, docs declaring `eigh`/`eig` as gaps (§8), awkward points for `T::Real` (§9) | Fact sheet / state snapshot (`:1-579`; gap §8 at `:552-567`) | One-off; superseded by later linalg PRs | **CM** (linalg tier only) |
| T14 | `2026-12-09-cuda-linalg-rest/PLAN.md` | 2026-12-09, updated through 2026-12-10 | branch `261209/cuda-linalg-rest` (landed as PR #197) | Campaign plan for "the rest of the CUDA linalg surface": 17 API names / 16 shared bodies; scope, decisions, commits C0–C9, tests, deferred; plus §12–§25 landed-status log (C2…, LU family, det/inv, conformance body, SVD/norms, complex reductions, complex var/std) | Plan + per-section status log (`:1-55`, `:277-301`, `:302-1049`) | Campaign-lifetime log | **CL** (best record of what landed in PR #197 and when) |
| T15 | `2026-12-09-cuda-linalg-rest/review/NEXT-FIXTURES.md` | 2026-12-10/11 | head `d079abcf` | Proposed next test fixtures after the review: N1–N12 with priority, expected red/green, finding IDs; includes "already covered" and R-ID map | Test-gap checklist (`:1-101`) | One-off proposal | **CL/CM** (test coverage backlog; not feature status) |
| T16 | `2026-12-14-cuda-linalg-compute-policy/IMPLEMENTATION-LOG.md` | 2026-12-14, appended 2026-12-15 | branched from `main @ 3912c647`, merged as `a73ec1cd` (#199) (`:1-10`) | Step table 1–5j for the compute-policy campaign; review verdicts; final state and gate counts (307 lib / 299 entry_develop / 206 entry_linalg_cuda / 20 doctests); deliberately not done; open/resolved owner items | Implementation log (`:12-38` table, `:42-80` final state/notes) | Campaign-lifetime log (last updated 2026-12-15; merged as #199) | **CL** (best current test-count/gate evidence; not a feature list) |
| T17 | `2026-12-11-gemm-computetype-route/DECISIONS.md` (+ `README.md`, `probe/RESULTS.md`, `probe/*.txt`, `survey/flags-impact.md`) | 2026-12-11 to 2026-12-14 | branch `261213/gemm-compute-policy` (merged as #198, `3912c647`) | GEMM compute-policy vocabulary, resolution, workspace, capability detection, failure modes; probe measurements; status "implemented and green on the branch" (`README.md:1-80`) | Decision record + measurement report | One-off | **CL** (campaign design/status for compute policies) |
| T18 | `2026-12-08-cuda-cubin/IMPLEMENTATION.md` (+ `README.md`, `DECISIONS.md`, `PLAN.md`) | 2026-12-08 | `main @ 0d460d3a` at start (`README.md:20-24`); landed on `261208/cuda-cubin` as PR #194 (`f822b877`) | CUBIN-default implementation record: commits, review outcome, environment, test evidence, cold/warm numbers | Implementation/review record (`:1-110`) | One-off | **CL** (CUBIN campaign status/evidence) |
| T19 | `2026-11-24-cuda-gemm-functionality/README.md` | 2026-11-24 | `261021/cuda` (commit not stated; same day as T1) | Which GEMM dtypes/compute modes cuBLAS/cuBLASLt actually accept on this GPU: dtype table, FP32/FP64 compute modes, mixed-precision limits, practical implications | Capability survey / probe report (tables at `:107-231`, implications `:233-249`) | One-off | **CM** (GEMM capability matrix, not backend status) |
| T20 | `2026-11-25-blas-linalg-gap/` (`README.md`, `NUMPY-LINALG.md`, `SCIPY-LINALG.md`, `BLAS-RAW.md`, `LAPACK-RAW.md`, `data/`, `scripts/collect.py`) | 2026-11-25 (data 2026-11-24) | `main @ 9e8dac49` (`README.md:11-22`) | **CPU-side** BLAS/LAPACK/linalg surface gap audit of rstsr vs NumPy/SciPy (4 layers; counts; per-function coverage) | Coverage audit (`README.md:23-75`; per-function docs) | One-off | **CM** (adjacent; not CUDA, but the reference inventory of which linalg families exist to port) |

### 1.3 Early design/roadmap artifacts (2026-10-21 wave)

| ID | Artifact (under `TRAJ/`) | Date | Baseline | Scope | Format | Maintained? | Role |
|---|---|---|---|---|---|---|---|
| T21 | `2026-10-21-cuda-grill/README.md` + `01-rstsr-backend-architecture.md`, `02-cupy-architecture.md`, `03-rust-gpu-ecosystem.md`, `04-dfmp2-workload-gap-analysis.md`, `initial-proposal.md` | 2026-10-21 | `main @ 1c3bc11` (2026-10-20, post-#163) (`README.md:9-17`) | Pre-implementation comprehension docs: trait census (~90 device traits, 223 `rt::` functions), R1–R26 restrictive-assumption inventory, CuPy/Rust-GPU survey, DF-MP2 workload capability table and multi-GPU/streaming analysis | Design analysis; `04` contains workload capability tables (`:19-30`, `:323`) | One-off | **NT** (proposal/design; `04` is a workload gap analysis, not backend status) |
| T22 | `2026-10-21-cuda-decisions/{01-device-basic,02-kernel-nvrtc,03-elementwise-kernel}/` (`DECISIONS.md`, `PLAN.md`, grills, reviews, reports) | 2026-10-21 to 2026-10-24 | branch `261021/cuda` (01 PLAN status log `:122-157`, commit `cdadd12`; 02 status log `:113-258`; 03 status log `:176-294`) | Per-wave decisions + implementation plans (batches B1–B9, tests, risks) with status logs and elementwise benchmark tables (`03-elementwise-kernel/REPORT.md`) | Decision record + batch checklist + status log | One-off | **CL** (earliest wave checklists; historical, superseded by later trackers) |

### 1.4 Other CUDA campaign/experiment/review directories (checked; none is a feature tracker)

| Directory (under `TRAJ/`) | What it is | Tracker? |
|---|---|---|
| `2026-11-25-cuda-matmul-impl/` | matmul implementation campaign (B2–B6 reports, decisions, results logs) | No — campaign |
| `2026-11-26-cuda-matmul-forms/` | matmul form/permutation campaign (B0–B3 reports, research) | No — campaign |
| `2026-11-26-cuda-matmul-review/` | review of the matmul driver (REVIEW.md, README) | No — review |
| `2026-11-27-cuda-cutensor-elementwise/` | cuTENSOR elementwise feasibility probe + DECISIONS | No — probe |
| `2026-11-27-cuda-einsum-cutensor/` | einsum/tensordot-on-cuTENSOR grill, probes, REVIEW | No — campaign |
| `2026-11-28-cuda-cutensor-wrap/` | cuTENSOR wrapper design grill/decisions/probe versions | No — campaign |
| `2026-11-29-cuda-vecdot-cutensor/` | cuTENSOR-vs-hand-kernel vecdot benchmark | No — benchmark |
| `2026-12-01-cuda-reduction-routes/` | reduction route design/notes/improve-plan + benchmarks | No — campaign |
| `2026-12-06-cuda-eigh/` | eigh/`eig`-deferred grill, PLAN, PROBES, FACTS, bench (its `FACTS-cuda-tier-state.md` is T13) | No — campaign |
| `2026-12-07-cuda-linalg-review/` | second-pass review of the linalg branches (REVIEW.md, BENCH.md) | No — review; carries open findings but no status matrix |
| `2026-12-09-cuda-linalg-rest/review/` | multi-round review aggregates (LEAD-AGGREGATE, round2, FINAL-AGGREGATE, PR-READINESS) | No — review; `NEXT-FIXTURES.md` is T15 |
| `2026-12-14-cuda-linalg-compute-policy/` | compute-policy grill/decisions/probe results (`IMPLEMENTATION-LOG.md` is T16) | No — campaign |

No other directory in the repo maintains a CUDA feature/status list: a repo-wide grep for tracker-like tables/headings (`grep -rliE 'missing.*(trait|feature)|feature (status|tracker)|what.*implemented|cuda.*status' --include='*.md'`) hits only the files listed above, the memory records below, and unrelated CPU/FFI campaigns. `TRAJ/README.md`, `TRAJ/REPORT.md`, `TRAJ/CONTEXT.md` contain no CUDA content.

### 1.5 Memory records that function as trackers

See §4 for detail. Summary:

| Memory file (under `TRAJ/.claude/memory/`) | Date | Functions as | Baseline |
|---|---|---|---|
| `cuda-status-roadmap-survey.md` | 2026-11-24 | Digest of T1–T6 (deliverable index, verified missing list, cautions) | `261021/cuda @ 9c7d49a` |
| `cuda-openblas-parity-audit.md` | 2026-11-29/30 | Digest of T7–T10 (trait counts, fixed blockers, deferred B4, verification) | `261021/cuda @ f06bd2c` |
| `cuda-linalg-prediscussion.md` | 2026-12-03/04 | Digest of the linalg pre-grill + decisions + phase status, including the "gaps (`eig`/`schur`/`lstsq`) deferred" decision | `main @ 678f4fd` |
| `cuda-linalg-phase8-state.md` | 2026-12-05 | Phase-8 state (docs audit, commits `164fa5d..afcf88c`, drafts, needs-owner) | `261203/cuda-linalg-w1` |
| `cuda-reduction-routes-facts.md` | 2026-12-01 | Reduction route facts + K-order/split patch status | `rstsr 6e37343` |
| `cuda-compute-policy-rule-based.md` | 2026-12-14 | Owner requirement for compute-policy derivation (not status) | — |
| `cuda-linalg-review4.md` | 2026-12-07 | Open review findings at `9be5c755` (no feature matrix) | `261203/cuda-linalg-w1` |
| `cuda-eigh-prediscussion.md` | 2026-12-06 | eigh grill outcome (eigh family only, `eig` deferred) | `261203/cuda-linalg-w1` |

### 1.6 New baseline data in this deliverable (not pre-existing)

`TRAJ/2026-12-15-cuda-feature-tracker/data/trait-diff.md` (counts `:5-9`), `data/trait-impls-cuda.txt`, `data/trait-impls-openblas.txt`, `scripts/trait_inventory.py`, `data/inventory.log` were generated on 2026-12-15 against `main @ a73ec1cd` for this task. The script is byte-identical to `TRAJ/2026-11-29-cuda-openblas-parity/scripts/trait_inventory.py`; only the baseline changed. This is the first machine-checked trait inventory since 2026-11-29.

---

## 2. Which trackers cover which feature families, and where they overlap

| Feature family | Last tracker with a status row | Current evidence on `a73ec1cd` | Coverage note |
|---|---|---|---|
| Storage / transfers / streams / events / pinned | T1 `README.md:48-50,58`, T2 `STATUS.md:33-37,154-186` | `rstsr-cuda/src/{buffer,transfer,conversion,pinned,stream,event,sync,flags}.rs`; `lib.rs:49-50` | Old matrix largely still descriptive; allocator/graphs/priorities/peer gaps still open (see §3.4) |
| Kernel engine (NVRTC, cache, arch, CUBIN) | T1 `README.md:50`, T2 `STATUS.md:38` | `lib.rs:16-18,168-220`; `kernel/{compile.rs,plan.rs}`; ADR-0015; `2026-12-08-cuda-cubin` | **Stale**: CUBIN is now the default (ADR-0015; #194 `f822b877`), not NVRTC→PTX only |
| Elementwise | T1 `README.md:51`, T2 `STATUS.md:39`, T3 `COVERAGE.md:65-96` | `operators.rs`, `kernels/elementwise.rs`, `lib.rs:51` | Mostly current, but see §3.4 for `OpNegAPI`, mixed-type where/clip, ext-bitwise still absent |
| Reductions / scans / arg | T1 `README.md:52`, T2 `STATUS.md:40-41,52,142-145`, T8 `PARITY.md:74-111` | `reduce_ops.rs`, `arg_ops.rs`, `scan_ops.rs`, `kernels/reduce_*`; `lib.rs:52,73-76`; `PLAN.md:948-1049` | **Stale**: complex reductions, K-order plan (B4), complex var/std; still int reductions absent and no `_dtype` scans |
| Linalg products (`matmul`, `vecdot`, `outer`, `cross`, `tensordot`, `einsum`) | T1 `README.md:53`, T3 `COVERAGE.md:149-160`, T8 `PARITY.md:113-123` | `matmul/` drivers, `linalg/{outer,cross}.rs`, `einsum/{tensordot,engine}.rs`, `lib.rs:43,53,56-57`; ADR-0016/0017 | **Stale**: cuBLAS dtypes now f32/f64/c32/c64/f16/bf16 + naive fallback; tensordot is cuTENSOR-engine, not "view-only"; compute policies are runtime |
| Linalg tier (`rt::linalg`) | T8 `PARITY.md:126-129` (all absent), T11 `COVERAGE.md:1-71` (plan), T14 `PLAN.md` (what landed), T13 §4–§7 (tier state) | `linalg/func_impl/mod.rs:5-28` (23 entries); `driver_impl/{cublas,cusolver}/`; `lib.rs:53,69-72`; `tests/README.md:59-91` | **Most stale** family: 23 entries now implemented; 15 linalg algorithm traits remain absent (`eig`, `eigvals`, `schur`, `lstsq`, matrix functions) |
| Indexing / masking | T1 `README.md:54`, T2 `STATUS.md:43`, T8 `PARITY.md:138-145` | `adv_index_ops.rs`, `kernels/adv_index.rs`, `lib.rs:55`; `tests/README.md:135` | Still stale-in-the-sense-of-missing: `array_index*`, mask, `nonzero` absent; core `Raw = Vec<usize>` gate still present |
| Sorting / search / set / `pack_tri` | T1 `README.md:55`, T2 `STATUS.md:55,80-87`, T8 `PARITY.md:149-155` | No impl; `tests/README.md:130,136-138`; new trait-diff `:222-245` | Still absent; only `tril`/`triu` landed, `pack_tri`/`unpack_tri` did not |
| Dtypes | T2 `STATUS.md:133-150`, T8 `PARITY.md:169-180` | `dtype.rs`, `reduce_unary.rs:135-180`, `lib.rs:43,52,73-76` | **Stale**: complex reductions, complex/half cuBLAS matmul; integer reductions now compile-excluded; `f16/bf16` status needs restating |
| Compute policy (GEMM/cuBLASLt/cuSOLVER/cuTENSOR) | T1 `README.md:90,104-106`, T4 `ROADMAP.md:160-180`, T8 `PARITY.md:166-167`, T12 `COMPUTE-MODES.md`, T17 `2026-12-11-...`, T16 `IMPLEMENTATION-LOG.md` | `compute_mode.rs`, `matmul/{flags,drivers}`, `cublas_wrap/math.rs`, `cusolver_wrap/{math,route}.rs`, `einsum/flags.rs`; `lib.rs:54,168-190`; ADR-0016/0017 | **Old trackers' claims are dead** (`compute_type_32f` dead, `RSTSR_CUDA_MATMUL`); current state tracked only in campaign logs, not a feature tracker |
| Facade / packaging / book | T1 `README.md:59`, T4 `ROADMAP.md:194-201` | `rstsr/Cargo.toml:63`; `rstsr/src/cuda.rs`; `rstsr-cuda/readme.md`; no user book chapter (only ADRs) | **Stale**: facade, `rt::cuda`, readme exist; `publish=false` and user book chapter do not |
| Tests / CI | T1 `README.md:60`, T2 `STATUS.md:207-234`, T8 `PARITY.md:57-75`, T16 `IMPLEMENTATION-LOG.md:42-67` | `tests/README.md` (4 entries, 249 shared tests, 206 linalg tests, exclusions); `.github/workflows/tier3-cuda.yml` | Old counts/structure obsolete; current test-gap list lives only in `tests/README.md:116-139` and `NEXT-FIXTURES.md` (campaign-specific) |
| Streaming extras (allocator, DLPack, graphs, multi-GPU) | T1 `README.md:58,107-110`, T2 `STATUS.md:168-186`, T3 `COVERAGE.md:213-217`, T8 `PARITY.md:167` | No `RSTSR_CUDA_ALLOC_CONF`/`CudaAlloc`/`empty_cache`/DLPack/graph/priority code in `rstsr-cuda`; cross-ordinal copy `conversion.rs:217-249` → `transfer.rs:130-147` | **Still current** (gaps remain); no newer tracker restates this |
| Performance / benches | T1 `README.md:60`, T2 `STATUS.md:236-246`, T4 `ROADMAP.md:160-180`, T12/T17/T16 probes, `2026-12-03-cuda-linalg/bench/`, `2026-12-06-cuda-eigh/bench/` | `benches/{bench_elementwise,bench_streaming,bench_matmul,bench_matmul_stream,bench_cutensor,bench_einsum}.rs` | No central perf status; old elementwise table predates PR #178 and was never re-run in the trajectory |
| Known defects / limitations | T2 `STATUS.md:255-310`, T9 `PR-READINESS.md`, T14 `PLAN.md:277-301` | Scattered in `lib.rs`, `tests/README.md`, ADRs | No current consolidated defect list (old one mixes fixed and unfixed items) |

**Overlaps / redundancy:**
- T1–T4 (2026-11-24) and T7–T10 (2026-11-29) heavily overlap on "missing traits/ops/linalg". T8 is newer and narrower (OpenBLAS parity); T2 is broader (streaming, CI, docs, defects) but at an older commit.
- T11 (planned linalg coverage) is superseded by T14 (landed linalg status) and the current code; T13 is an intermediate snapshot between them.
- T16–T18 and the 2026-12-11/14 dirs are campaign records; they duplicate current test counts/gates but do not enumerate backend features.
- Memory records (§4) duplicate T1/T7/T11/T13/T14 at summary level and are the only "always-read" index; they carry dated baselines and are themselves stale.

**Gaps (not covered by any tracker):**
- Whole-backend feature status at any commit on `main` after PR #178 (2026-11-28).
- A current per-family dtype/layout status matrix.
- Current `tests/` coverage per family (only compile-time exclusions in `tests/README.md`).
- Current docs/book/packaging/CI status; perf/bench baselines; consolidated known-limitations list.
- Machine-checked trait inventory post-2026-11-29 (until this deliverable's `data/`).

---

## 3. Staleness audit against `main @ a73ec1cd` (2026-12-15)

### 3.1 What changed since the main trackers

`git log --oneline` on `RSTSR/main` since 2026-11-24 (CUDA-relevant):

| PR | Commit | Date/position in log | Change |
|---|---|---|---|
| #178 | `6e373434` | `main` history | add the CUDA device backend (cuBLAS, cuTENSOR, pinned streaming) — the pre-merge branch content lands on `main` |
| #181 | `5a78d78a` | after #180 | K-order reduction plan |
| #182 | `085d841e` | — | rename cuTENSOR compute variants format-first |
| #185 | `678f4fdf` | — | split raw/host-vector conversions; `allclose_all` over arbitrary layouts |
| #191 | `61dd154c` | — | CUDA linalg tier: triangular solve, Cholesky, eigensolvers |
| #194 | `f822b877` | — | default generated kernels to CUBIN |
| #197 | `03c3af30` | — | serve the linalg surface on cuSOLVER (rest of the 23 entries) |
| #198 | `3912c647` | — | runtime GEMM compute policies |
| #199 | `a73ec1cd` | HEAD | runtime compute policies for linalg drivers and cuTENSOR |

`git log --oneline --since=2026-11-20 -- crates-device/rstsr-cuda` confirms these are the only CUDA-touching commits in the range (plus the non-CUDA commits #180/#183/#184/#186/#187/#188/#190/#192/#193/#195/#196).

### 3.2 Trait-surface delta (2026-11-29 → 2026-12-15)

Old: `TRAJ/2026-11-29-cuda-openblas-parity/data/trait-diff.md:5-9` and `PARITY.md:19-29`. New: `TRAJ/2026-12-15-cuda-feature-tracker/data/trait-diff.md:5-9`.

| Metric | 2026-11-29 (pinned `a253e18`; README `f06bd2c`) | 2026-12-15 (`a73ec1cd`) |
|---|---|---|
| OpenBLAS unique trait names (non-std/auto) | 272 (247) | 272 (247) |
| CUDA unique trait names (non-std/auto) | 171 (143) | **208 (180)** |
| Implemented by both | 141 | **166** (+25) |
| OpenBLAS-only | 106 | **81** (−25) |
| CUDA-only | 2 (`CudaSyncAPI`, `DeviceExtTensordotAPI`) | **14** (+12) |
| OpenBLAS-only composition | 13 CPU/impossible/alias + 26 driver + 38 linalg + 29 core (`PARITY.md:26-29`) | by inspection of the new OpenBLAS-only list: 13 + 26 + **15 linalg** + **27 core** |

The 25 traits that moved from OpenBLAS-only to common are exactly:
- 23 linalg algorithm traits: `ChoFactorAPI`, `ChoSolveAPI`, `CholeskyAPI`, `DetAPI`, `EighAPI`, `EigvalshAPI`, `InvAPI`, `LdlAPI`, `LuAPI`, `LuFactorAPI`, `LuSolveAPI`, `MatrixNormAPI`, `MatrixPowerAPI`, `MatrixRankAPI`, `PinvAPI`, `QrAPI`, `SLogDetAPI`, `SVDAPI`, `SVDvalsAPI`, `SolveGeneralAPI`, `SolveSymmetricAPI`, `SolveTriangularAPI`, `VectorNormAPI`;
- 2 core traits: `DeviceCreationTriAPI`, `OpAllCloseAPI`.

The 12 new CUDA-only traits are `CublasTrsmDriverAPI` and 11 `Cusolver*DriverAPI` (`CusolverGeqrf`, `Gesv`, `Gesvd`, `Getrf`, `Getri`, `Orgqr`, `Potrf`, `Syevd`, `Sygvd`, `Sysv`, `Sytrf`); see `TRAJ/2026-12-15-cuda-feature-tracker/data/trait-diff.md:270-287`. This confirms the linalg tier uses its own CUDA driver traits rather than implementing the CPU `BlasDriverAPI`/`LapackDriverAPI` traits (so the 26 driver traits remain OpenBLAS-only by design; `cuda-linalg-prediscussion.md` records the owner's "no CPU `*DriverAPI` on CUDA" steer).

### 3.3 Concrete stale claims

Format: **old claim** (`TRAJ/...:line`) → **current fact** (`RSTSR/...:line`; trait diff = `TRAJ/2026-12-15-cuda-feature-tracker/data/trait-diff.md`).

| # | Old claim (file:line) | Current fact (file:line) | Verdict |
|---|---|---|---|
| S1 | `DeviceCreationTriAPI` absent; `tril`/`triu` fail to compile (`2026-11-24-cuda-status-roadmap/STATUS.md:59`; `COVERAGE.md:38`; `README.md:28,83`; `2026-11-29-cuda-openblas-parity/PARITY.md:45`; old `data/trait-diff.md:175`) | Implemented: `RSTSR/crates-device/rstsr-cuda/src/kernels/tri.rs:178`; trait now common (`data/trait-diff.md:30`); shared `test_tril_triu` enabled (`RSTSR/crates-device/rstsr-cuda/tests/README.md:97`); listed in `lib.rs:53` | **Stale** |
| S2 | `OpAllCloseAPI` absent; `allclose` fails to compile (`STATUS.md:79`; `COVERAGE.md:122`; `README.md:29,84`; `PARITY.md:87`; old trait-diff `:212`) | Implemented: `RSTSR/crates-device/rstsr-cuda/src/reduce_ops.rs:765`; common (`data/trait-diff.md:59`); fused kernel note `tests/README.md:154-157`; PR #185 `678f4fdf`. (`allclose_axes` remains `unimplemented!` — `reduce_ops.rs:51`.) | **Stale** (except `allclose_axes`) |
| S3 | 19 `rstsr-linalg-traits` entries absent; "every cuSOLVER-shaped linalg call fail[s] to compile" (`README.md:29,53`; `STATUS.md:104-129`; `COVERAGE.md:184-193`; `ROADMAP.md:106-124`; `PARITY.md:126-129`; old trait-diff `:168,182,204`) | 23 entries implemented: `RSTSR/crates-device/rstsr-cuda/src/lib.rs:53`; `src/linalg/func_impl/mod.rs:5-28`; `src/linalg/doc.md:446-455`; 206 shared linalg tests (`tests/README.md:59-91`); common traits at `data/trait-diff.md:17-19,22,42-51,173-182`; PRs #191 `61dd154c`, #197 `03c3af30`. Of the old 19, only `eig`, `eigvals` remain absent; `eigh`, `eigvalsh`, `cholesky`, `ldl`, `lu*`, `det`, `inv`, `qr`, `svd*`, `pinv`, `matrix_power`, norms are present. Still absent (`lib.rs:69-72`; `data/trait-diff.md:201-202,220,261`): `eig`, `eigvals`, `schur`, `lstsq`, the matrix functions (`expm`, `logm`, `sqrtm`, fractional power, `funm`, trig/hyperbolic). | **Stale** for the linalg tier; remaining-absent list still valid |
| S4 | `matmul`/`tensordot` are "f32/f64 only — no complex, no integer, no half"; "tiled fallback is not a dtype fallback" and reachable only via `RSTSR_CUDA_MATMUL=tiled` (`README.md:53,111-114`; `STATUS.md:42,53,139-146,284-287`; `COVERAGE.md:152-158`) | Driver chain: cuBLASLt → `cublasGemmEx` → classic cuBLAS → tiled → naive (`lib.rs:43,53`); files `RSTSR/crates-device/rstsr-cuda/src/matmul/drivers/{cublas_lt,cublas_ex,cublas,tiled,naive,syrk}.rs`; `f32/f64/c32/c64/f16/bf16` on cuBLAS drivers, other dtypes on the naive kernel (`lib.rs:43,53`); `RSTSR_CUDA_MATMUL` no longer exists in the crate (grep empty; env vars are `lib.rs:168-190` + internal `RSTSR_CUDA_GATE`/`RSTSR_CUDA_INCLUDE`); PRs #182/#198/#199 | **Stale** |
| S5 | `RSTSR_CUDA_COMPUTE_TYPE_32F` / `DeviceCuda::compute_type_32f()` is dead; TF32/cuBLASLt should be made real or deleted (`README.md:90,104-106`; `STATUS.md:257-262`) | Replaced by runtime compute policies: `RSTSR/crates-device/rstsr-cuda/src/compute_mode.rs:45,162,384,472,510` (`OutputType`, `ComputePolicy`, `ComputeMode`, `ComputeRule`, `WorkspacePolicy`); `CudaRuntimeFlags` + `compute_fallback` (`lib.rs:54`, `matmul/flags.rs`, `cublas_wrap/math.rs`, `cusolver_wrap/math.rs`); no flag read from the environment (`lib.rs:7-8`); ADR-0016/0017; PRs #198/#199 | **Stale** |
| S6 | Complex reductions absent ("no — `ReduceAcc` is f32/f64 only"; `COVERAGE.md:106-107`; `STATUS.md:142`; `PARITY.md:76,175`) | `ReduceAcc` implemented for `Complex<f32>`/`Complex<f64>`: `RSTSR/crates-device/rstsr-cuda/src/kernels/reduce_unary.rs:161-180`; `sum`/`prod`/`mean`/`l2_norm`/`var`/`std` accept complex (`reduce_ops.rs:179,205,236,263,601-660`; `lib.rs:52,74-76`); tests `tests/entry_develop/test_reduce_complex.rs`; `PLAN.md:948-1049` (`6a37562d`, `c173480d`). Ordered/count rows (`min`/`max`/`all`/`any`/`count_nonzero`/arg) remain real/integer (`lib.rs:76`). | **Stale** (for non-ordered reductions) |
| S7 | Rank-3 middle-axis reduction refused (`B4`; `PARITY.md:90-111`, `PR-READINESS.md:373-404`, `ROADMAP.md:140-158`, `STATUS.md:52`) | K-order reduction plan: `RSTSR/crates-device/rstsr-cuda/src/kernels/reduce_plan.rs:316` (`classify_reduce_k`, K-order output + `KeepMap` + split); test `tests/entry_develop/test_kernels.rs:2035-2096` — comment "the middle axis is the one the old plan refused", asserts C/F rank-3 axis 0/1/2 against CPU; PR #181 `5a78d78a`. Known residual refusals: contracted set not one contiguous block (`reduce_plan.rs:352`), and the contraction `output_step` rule (`reduce_plan.rs:573-583`). | **Stale** for the rank-3 keep-axis case; residual layout refusals remain |
| S8 | Integer `min`/`max` work ("Integers: `min`/`max` and scans"; `STATUS.md:52,143`) | `OpMinAPI`/`OpMaxAPI` require `T: CudaDType + ReduceAcc + num::Float` (`reduce_ops.rs:295-302,327-334`) → f32/f64 only (ints lack `ReduceAcc`, complex lacks `Float`); `tests/README.md:133` excludes `test_max`/`test_min`/`test_prod`/`test_sum` for "integer reductions are not implemented". `CudaReal` scans still cover ints (`scan_ops.rs:84,105`); arg rows cover ordered dtypes (`arg_ops.rs:121-155`). | **Stale** (integer min/max no longer match; scans/arg still valid) |
| S9 | `astype` absent core-wide (`COVERAGE.md:204`) | `astype`/`astype_f` exist: `RSTSR/rstsr-core/src/tensor/astype.rs:12,148` (landed #165 `724a2c5e`, 2026-10-23); `DTypeCastAPI` implemented by both (`data/trait-diff.md:20`); `test_astype` enabled (`tests/README.md:97`) | **Stale** (already inaccurate at the time w.r.t. `main`) |
| S10 | `DeviceComplexFloatAPI` is "blocked only because it requires `DeviceCreationTriAPI` (i.e. `tril`)"; `DeviceNumAPI` "all components present" (`PARITY.md:192-195,201-202`) | Both still OpenBLAS-only (`data/trait-diff.md:195,197`), but `DeviceCreationTriAPI` is now implemented (`kernels/tri.rs:178`); the combined-trait definition still lists `DeviceCreationTriAPI<T>`/`<T::Real>` (`RSTSR/rstsr-core/src/operators/combined_trait.rs:6-33`), so the stated blocker is gone and the aliases are simply not implemented | **Partly stale** (trait still missing; stated blocker gone) |
| S11 | `tensordot` is "view-only tier"; complex `tensordot` absent (`README.md:53`; `STATUS.md:42`; `COVERAGE.md:155-156`). Note `PARITY.md:121` already flagged the docs as stale | cuTENSOR engine: `RSTSR/crates-device/rstsr-cuda/src/einsum/tensordot.rs:1-13,243` ("replaces the former view-GEMM impl"; "no view-GEMM or packed tier"); `einsum/doc.md:5`; `lib.rs:57`; complex supported via `T: CutensorDType` (`tensordot.rs:243-249`). `lib.rs:53` still says "`tensordot` (view-only tier)" — a stale sentence **in current main** | **Stale** (and current `lib.rs:53` carries the old wording) |
| S12 | `no cuda feature in rstsr, no rt::cuda namespace, no crate readme.md, no publish = false, no book page` (`README.md:59`; `STATUS.md:23-25,301-303`; `ROADMAP.md:194-201`) | Present: `RSTSR/rstsr/Cargo.toml:63` `cuda = ["dep:rstsr-cuda"]`, `:44` faer edge, `:66-89` version features; `RSTSR/rstsr/src/lib.rs:12-13`; `rstsr/src/cuda.rs:1-14`; `rstsr/src/prelude.rs:24,115,143,186`; `rstsr-cuda/readme.md:1-30` and `rstsr-cuda/Cargo.toml:11` (`readme = "readme.md"`). Still absent: `publish = false` in `rstsr-cuda/Cargo.toml`; a user-facing CUDA book chapter (only ADR pages `RSTSR/book/dev/adr/adr-0013,0015,0016,0017-*.mdx`; user chapter deferred per `IMPLEMENTATION-LOG.md:68-72`). | **Mixed**: facade/readme stale; `publish=false` and book chapter still true |
| S13 | Tests: 183 total (72 lib + 111 integration), per-file targets `test_device_basic`/`test_kernels`/`test_matmul_tiled`/`test_ops_wave`/`test_pinned` (`STATUS.md:209-219`; `EVIDENCE.md:188-205`); CI "still says 68 tests", only `--lib` + `--all-targets --no-run` (`STATUS.md:228-234`) | Four test entries (`tests/README.md:1-20`: `entry_row_cuda`, `entry_linalg_cuda`, `entry_develop`, `tests_issues`); 249 shared core tests + 206 shared linalg tests (`tests/README.md:93-106,59-91`); CI `.github/workflows/tier3-cuda.yml:1-18` now runs `--lib` under `alloc_trace`, `--doc`, facade `cuda` (both feature sets), cfg check (`:43-45,62-70`), still no GPU runner; its comment says "216 tests at this revision" (`:7`) while `src/` has 303 `#[test]` attrs and `IMPLEMENTATION-LOG.md:42-67` records 307 lib passed on 2026-12-14. Old file targets now live as modules under `tests/entry_develop/` (23 files). | **Stale** |
| S14 | Trait counts 272/171/141/106/2, split 13/26/38/29 (`PARITY.md:19-29`; old trait-diff `:5-9`) | 272/208/166/81/14 (`data/trait-diff.md:5-9`); 25 traits moved (23 linalg + `DeviceCreationTriAPI` + `OpAllCloseAPI`), 12 new CUDA driver traits; composition by inspection 13/26/15/27 | **Stale** |
| S15 | "the `lib.rs` 'Absent, and why' rationale is wrong in three places" (`STATUS.md:266-273`) | Still largely true at `a73ec1cd`: `lib.rs:77` lists `allclose` under "Absent" even though `OpAllCloseAPI` is implemented (`reduce_ops.rs:765`); `lib.rs:61-64` still says `take_along_axis`/`put_along_axis` take a *device* index buffer while core requires `Raw = Vec<usize>` (`RSTSR/rstsr-core/src/tensor/adv_indexing.rs:508`); `neg` is still not listed anywhere in the absent list (`lib.rs:59-79`). | **Finding still valid**; current doc defect |
| S16 | `PARITY.md`'s "all 19 entries absent" and "linalg absence is not in the crate's Absent list" prose (`PARITY.md:126,131-134`) | Current `lib.rs:69-72` does state the remaining absent linalg (`eig`, `schur`, `lstsq`, matrix functions) with reasons; the other 23 entries are implemented. Old S9 stale-doc note (`PARITY.md:121`) about `tensordot` persists in `lib.rs:53`. | **Stale** / partially fixed |

### 3.4 Old claims that still hold on `a73ec1cd` (do not over-correct)

Checked against `data/trait-impls-cuda.txt`, `data/trait-diff.md` (OpenBLAS-only list `:184-268`), and source:

- **`OpNegAPI` missing** — old `STATUS.md:77`, `COVERAGE.md:77`, `PARITY.md:57`; current: absent from `data/trait-impls-cuda.txt`, in OpenBLAS-only at `data/trait-diff.md:232`; only `OpExtNegAPI` (`src/operators.rs:702`); `tests/README.md:128` says negation bounds are incomplete.
- **`array_index`/`array_index_assign`/`mask_select`/`mask_fill`** — `data/trait-diff.md:193,194,196`; `tests/README.md:135`.
- **`take_along_axis`/`put_along_axis` core gate** — `data/trait-diff.md:198,200`; `RSTSR/rstsr-core/src/tensor/adv_indexing.rs:508` still `+ DeviceAPI<usize, Raw = Vec<usize>>`.
- **`nonzero`** — `data/trait-diff.md:233`; `tests/README.md:135-136`.
- **sort/search/set** (`sort`, `argsort`, `sort_custom`, `unique`, `searchsorted`, `isin`) — `data/trait-diff.md:222,230,239,240,241,242`; `tests/README.md:136-138`.
- **`pack_tri`/`unpack_tri`** — `data/trait-diff.md:234,243`; `tests/README.md:130`.
- **mixed-integer bitwise/shift (`ext_bit*`, `ext_shl`, `ext_shr`)** — `data/trait-diff.md:225-229`; `tests/README.md:128` (incomplete arithmetic bounds).
- **`cumsum_dtype`/`cumprod_dtype`, `unraveled_arg*`, `OpLConsumeRemAPI`, `OpRConsumeRem/Shl/Shr`** — `data/trait-diff.md:223,224,231,235,236,237,244,245`.
- **`Index`/`iter`/`as_ptr` host-`Vec` gate** — old `COVERAGE.md:71-74`; `RSTSR/rstsr-core/src/tensor/indexing.rs:659-667` still `B: DeviceAPI<T, Raw = Vec<T>>`.
- **Streaming extras absent**: no allocator framework (`RSTSR_CUDA_ALLOC_CONF`, `CudaAlloc`, `empty_cache`), no DLPack bridge, no CUDA graphs, no stream priorities in `rstsr-cuda` (grep empty); cross-ordinal copy is still blocking `memcpy_dtod_async` + `synchronize` (`src/transfer.rs:130-147`, called `src/conversion.rs:232,249`), not peer copy. Old `README.md:58,107-110`, `STATUS.md:168-186`, `PARITY.md:167`, `COVERAGE.md:213-217` remain accurate. (Note: the comment at `src/conversion.rs:187` says "cross-ordinal peer copy" while the code at `:217-249` does not implement it — a current-main doc inaccuracy.)
- **Reduction layout policy**: K-order fixed the middle keep axis (S7), but non-contiguous contracted sets are still refused (`reduce_plan.rs:352`); the old "refusal, not fallback" caution (`README.md:115-118`, `COVERAGE.md` notes) still applies to those layouts.
- **`OpIsCloseAPI`**: still only on `DeviceCpuSerial` (`RSTSR/rstsr-core/src/device_cpu_serial/operators/op_ternary_common.rs:242`; trait `rstsr-core/src/operators/ops/op_ternary_common.rs:76`), not OpenBLAS or CUDA; old `PARITY.md:63` remains correct ("not a CUDA-vs-OpenBLAS gap").
- **`publish = false` absent** — old `STATUS.md:301-303` / `README.md:59`; `rstsr-cuda/Cargo.toml` still has no `publish` key.
- **Docs/book**: no user-facing CUDA chapter (deferred); only ADR pages.
- **`DeviceCudaPinned` uninitialized constructors are `unsafe`** (B1 fixed, `PARITY.md` README `:29,42-44`): still the contract in the current crate; not a gap.
- **Integer reductions absent** (`tests/README.md:133`; `ReduceAcc` covers floats + complex only, `reduce_unary.rs:139-180`); old `STATUS.md:52,304-310` partially correct (the int min/max part is S8).

### 3.5 Inconsistencies inside current `main` docs that a new tracker must not copy

These are current-main statements that conflict with current-main code (found while checking staleness):

1. `RSTSR/crates-device/rstsr-cuda/src/lib.rs:77` lists `allclose` under "Absent, and why", while `OpAllCloseAPI` is implemented (`reduce_ops.rs:765`; `tests/README.md:154-157`). Only `allclose_axes` is absent (`reduce_ops.rs:51`).
2. `lib.rs:61-64` says `take_along_axis`/`put_along_axis` take a *device* index buffer, while core still requires `DeviceAPI<usize, Raw = Vec<usize>>` (`rstsr-core/src/tensor/adv_indexing.rs:508`).
3. `lib.rs:53` still calls `tensordot` a "view-only tier", while `einsum/tensordot.rs:1-13,243` says the view-GEMM tier was replaced by the cuTENSOR engine.
4. `lib.rs:76` says `min/max/all/any/count_nonzero and the arg rows stay real or integer`, while `OpMinAPI`/`OpMaxAPI` are bounded by `num::Float` (`reduce_ops.rs:295-302,327-334`), i.e. f32/f64 only.
5. `src/conversion.rs:187` comments "cross-ordinal peer copy", while `into_device` does a blocking D2D (`:217-234`, `transfer.rs:130-147`).
6. `tests/README.md:133` says "`ReduceAcc` covers `f32`/`f64`", while `reduce_unary.rs:161-180` also implements it for `Complex<f32>`/`Complex<f64>` (the exclusion's real reason for `min`/`max` is additionally the `num::Float` bound).
7. `.github/workflows/tier3-cuda.yml:7` says "216 tests at this revision", while `src/` contains 303 `#[test]` attributes and `IMPLEMENTATION-LOG.md:42-67` records 307 lib tests at the pre-merge head (2026-12-14).

---

## 4. Memory records that function as trackers

`TRAJ/.claude/memory/MEMORY.md` is the always-read index; the repo convention (`TRAJ/CLAUDE.md:75-86`) requires one fact per file with frontmatter. The CUDA files that carry feature-status content:

| File (`TRAJ/.claude/memory/`) | Baseline | What it records | Value / staleness |
|---|---|---|---|
| `cuda-status-roadmap-survey.md` | 2026-11-24, `261021/cuda @ 9c7d49a` | Digest of T1–T6: missing `neg`/sort/mask/nonzero/tril/allclose, reduction dtype limits, 11 device + 26 op + 19 linalg gaps, streaming extras missing, 183 tests, PR #4 facts, caution that `lib.rs` absent-rationale is wrong | Useful as a historical digest; **stale** against `main` (see §3). Correctly warns not to quote `lib.rs`'s absent section — still good advice. |
| `cuda-openblas-parity-audit.md` | 2026-11-29/30, `261021/cuda @ f06bd2c` | Digest of T7–T10: trait counts 272/171/141/106/2, B1–B7/S1–S5 fixes, deferred S3 and B4, should-fix highlights (`neg`/`array_index`/`mask_fill`/`allclose`/linalg not in absent list), 343/343 hardware tests | Most detailed status memory before 2026-12-03; **stale** for counts, allclose, linalg, matmul, tests |
| `cuda-linalg-prediscussion.md` | 2026-12-03, `main @ 678f4fd` | Owner decision that CUDA has its own driver tier (no CPU `*DriverAPI`), info/poison policy, phase 0–8 plan/status, "gaps (`eig`/`schur`/`lstsq`) deferred" | Best record of linalg design constraints and why CPU driver traits remain OpenBLAS-only; phase status superseded by #191/#197 |
| `cuda-linalg-phase8-state.md` | 2026-12-05, `261203/cuda-linalg-w1` | Phase 8 state: commits `164fa5d..afcf88c`, docs audit fixes, skill/ADR/PR drafts, owner gates, fact-check lessons | Historical; superseded by T14/T16 |
| `cuda-reduction-routes-facts.md` | 2026-12-01, `rstsr 6e37343` | Reduction benchmark facts (full reduction 22×/20× slow because `n_out=1` pins one block; rank-3 middle and stride-2 refused) and the K-order + cross-block-split design to port | Background for PR #181; not a feature list |
| `cuda-compute-policy-rule-based.md` | 2026-12-14 | Owner requirement: compute policy by rule, not fitted to the probed GeForce; three proof classes | Current policy constraint; not a status table |
| `cuda-linalg-review4.md` | 2026-12-07, `9be5c755` | Open findings from second re-review (tier shape, `potrf` twin, `sygvd` ld, NaN fill) | Review findings, mostly resolved by #191/#197; not a feature tracker |
| `cuda-eigh-prediscussion.md` | 2026-12-06 | eigh grill closure (D1–D11: eigh family only, `eig` deferred; `"ev"`/`"gv"` refused, Jacobi `syevj`/`sygvj` device arms; row-major handling; uniform info contract; CPU subset-refusal fix `c513d2eb`) | Explains why `eigh`/`eigvalsh` exist and `eig`/`eigvals` do not; still relevant to the remaining-absent linalg list |

Also relevant as memory index context: `MEMORY.md` top entries are the 2026-12-14/15 compute-policy owner decisions (`pedantic-must-be-the-exact-policy`, `performant-fallback-belongs-to-the-caller`, `cuda-compute-policy-rule-based`, `cuda-cusolver-trsm-emulation-engagement`, `cublaslt-emulation-workspace-measured`) — these are policy/measurement facts, not feature trackers.

---

## 5. Bottom line

**What exists.**
- Two real whole-backend feature trackers, both one-off and both pre-merge:
  - `TRAJ/2026-11-24-cuda-status-roadmap/` (README/STATUS/COVERAGE/ROADMAP + PR-4/EVIDENCE) at `261021/cuda @ 9c7d49a` — the **broadest** feature tracker (14 areas, function-level matrix, dtype/streaming matrices, roadmap, defects).
  - `TRAJ/2026-11-29-cuda-openblas-parity/` (README/PARITY/PR-READINESS + generated `data/trait-diff.md`) at `a253e18`/`f06bd2c` vs `origin/main @ 57e07ba` — the **most authoritative trait-level parity snapshot** and the only machine-checked inventory before 2026-12-15.
- Subsystem coverage/tracking artifacts: linalg planned coverage (`2026-12-03-cuda-linalg/COVERAGE.md`), linalg tier state (`2026-12-06-cuda-eigh/FACTS-cuda-tier-state.md`), linalg landing log (`2026-12-09-cuda-linalg-rest/PLAN.md`), test backlog (`.../review/NEXT-FIXTURES.md`), compute-policy design/implementation logs (`2026-12-11-gemm-computetype-route`, `2026-12-14-cuda-linalg-compute-policy/IMPLEMENTATION-LOG.md`), CUBIN record (`2026-12-08-cuda-cubin/IMPLEMENTATION.md`).
- Adjacent inventory: `2026-11-25-blas-linalg-gap/` (CPU linalg surface vs NumPy/SciPy; useful for enumerating families but not CUDA status).
- Memory digests: `cuda-status-roadmap-survey.md`, `cuda-openblas-parity-audit.md`, `cuda-linalg-prediscussion.md`, `cuda-linalg-phase8-state.md` (+ `cuda-reduction-routes-facts.md`, `cuda-eigh-prediscussion.md`).

**Which is most authoritative.**
- For *trait-level parity*: `2026-11-29-cuda-openblas-parity/PARITY.md` + `data/trait-diff.md` (machine-checked; superseded only by the new 2026-12-15 `data/trait-diff.md`).
- For *user-facing feature status and roadmap*: `2026-11-24-cuda-status-roadmap/README.md` + `STATUS.md` + `COVERAGE.md` (broadest, but oldest and not on `main`).
- For *current linalg state*: the code (`src/linalg/func_impl/mod.rs`, `driver_impl/`), with `2026-12-09-cuda-linalg-rest/PLAN.md` and `2026-12-14-cuda-linalg-compute-policy/IMPLEMENTATION-LOG.md` as the best campaign records.
- For *current test-gap status*: `RSTSR/crates-device/rstsr-cuda/tests/README.md:116-139` (compile-time exclusions) — this is effectively an undocumented feature-gap list and is fresher than any trajectory tracker.

**What is stale / missing.**
- No tracker at `main` after #178; no tracker after #181/#185/#191/#194/#197/#198/#199.
- Stale in old trackers: `tril`/`triu`, `allclose`, the 23-entry linalg tier, matmul dtypes/driver chain, `compute_type_32f`/`RSTSR_CUDA_MATMUL`, complex reductions, B4 middle-axis refusal, `astype`, integer min/max, `DeviceComplexFloatAPI`'s stated blocker, "view-only" tensordot, facade/readme, test counts/test layout, CI steps, trait counts/composition (§3.3).
- Still valid and worth carrying forward: `OpNegAPI`, `array_index*`/mask/`nonzero`, sort/search/set, `pack_tri`, mixed-integer bitwise, dtype scans/arg variants, core host-`Vec` gates (`Index`/`iter`, `take_along_axis`/`put_along_axis`), allocator/DLPack/graphs/priorities/peer copy, non-contiguous contracted reduction refusal, `publish = false`, book chapter, `OpIsCloseAPI` CPU-only (§3.4).
- Missing categories: current defect/limitation list, current dtype×family matrix, per-family hardware-test coverage, perf/bench baselines, docs/book status, and a reproducible trait inventory regenerated at `a73ec1cd` (until this deliverable).
- Current-main doc inconsistencies (§3.5) that should be recorded as limitations/known issues rather than repeated.

**What a new tracker should cover** (baseline `main @ a73ec1cd`, 2026-12-15):
1. Header: baseline commit/date, branch, cuBLAS/cuSOLVER/cuTENSOR/CUDA toolkit assumptions, method (rustdoc trait diff + code reads + compile probes), and a "how to regenerate" note (`scripts/trait_inventory.py`).
2. Machine-checked trait surface: counts and the three-way diff from `data/trait-diff.md`, plus the semantic grouping (driver / linalg / core / CPU-only / host-closure; CUDA-only driver traits).
3. Feature-family status matrix: storage/streams/pinned, kernel engine (CUBIN default), elementwise, reductions/scans/arg, linalg products, `rt::linalg` (23 implemented / 15 trait names absent; enumerate `eig`, `eigvals`, `schur`, `lstsq`, matrix functions), indexing/masking, sort/search/set/`pack_tri`, dtypes/layouts, compute policies, facade/packaging/docs, tests/CI, streaming extras, benches. State per family with code refs and explicit stale-vs-current corrections.
4. Remaining gaps / defects / limitations, including the `tests/README.md` compile-time exclusions and the core `Raw` gates, with pointer to open items (e.g. `allclose_axes`, `publish=false`, book chapter).
5. Evidence section: file:line for every non-obvious claim, PR/commit list since #178, and a "verification log" (what was run / what was only read).
6. Explicit "not a maintained file" note: like all trajectory dirs, this is a dated snapshot; re-verify against code before reuse.

---

## 6. Evidence commands (read-only, no builds)

Used to classify and verify the claims above; all run from `RSTSR/` unless noted:

- Tracker discovery: `grep -rilE 'feature tracker|status table|coverage matrix|feature list|roadmap|checklist' --include='*.md' .` (from `TRAJ/`), and `grep -rlE '^\|.*(Missing|MISSING|DONE|PARTIAL|✅|❌|⚠️|State|Status|Trait)' --include='*.md' .` (from `TRAJ/`).
- Trait-surface deltas: python diff of the `Implemented by both` / `OpenBLAS-only` / `CUDA-only` sections of the old and new `data/trait-diff.md` (results in §3.2).
- Current code checks (examples): `grep -rn 'impl.*OpAllCloseAPI' crates-device/rstsr-cuda/src/reduce_ops.rs`; `grep -rn 'DeviceCreationTriAPI' crates-device/rstsr-cuda/src/kernels/tri.rs`; `grep -rn 'OpNegAPI' --include='*.rs' .`; `grep -rnoE 'RSTSR_CUDA_[A-Z0-9_]+' crates-device/rstsr-cuda/src | sort -u`; `grep -rn 'classify_reduce_k' crates-device/rstsr-cuda/src/kernels/reduce_plan.rs`; `grep -rn 'ReduceAcc' crates-device/rstsr-cuda/src/kernels/reduce_unary.rs`; `grep -rn 'dtod_full' crates-device/rstsr-cuda/src/transfer.rs crates-device/rstsr-cuda/src/conversion.rs`; `grep -rn 'cuda = \[' rstsr/Cargo.toml`.
- Current test/doc checks: `sed -n '1,176p' crates-device/rstsr-cuda/tests/README.md`; `sed -n '1,110p' .github/workflows/tier3-cuda.yml`; `grep -rho '#\[test\]' crates-device/rstsr-cuda/src | wc -l` (= 303 at `a73ec1cd`).
- Historical commits: `git log --oneline --since=2026-11-20 -- crates-device/rstsr-cuda`; `git show -s --format='%h %ci %s' <commit>`.

No `cargo` build/test was run by this audit; test counts in §3.3/§3.5 are either from recorded logs (`IMPLEMENTATION-LOG.md`) or attribute counts, both labelled as such.

# Q1 — Do existing trajectory artifacts track CUDA device features?

**Short answer.** Yes, but only as **dated one-off snapshots from before `rstsr-cuda` merged to `main`**. The two whole-backend trackers are `2026-11-24-cuda-status-roadmap/` (broadest: 14 areas, function matrix, dtype/streaming matrices, roadmap) and `2026-11-29-cuda-openblas-parity/` (most authoritative trait-level parity, with a generated trait diff). Everything after 2026-11-29 is a **subsystem or campaign record** (linalg, CUBIN, compute policy, reviews, benchmarks), not a backend feature tracker. There is **no current tracker for `main @ a73ec1cd`**, and both old trackers are stale in checkable ways.

Full artifact inventory (22 artifacts, with baseline commits, roles and line references): [findings/01-existing-trackers.md](findings/01-existing-trackers.md).

---

## 1. What exists

### 1.1 Whole-backend trackers

| Tracker (under `rstsr-improve-trajectory/`) | Date / baseline | Scope and role | Status |
|---|---|---|---|
| `2026-11-24-cuda-status-roadmap/` — `README.md`, `STATUS.md`, `COVERAGE.md`, `ROADMAP.md`, `PR-4.md`, `EVIDENCE.md` | 2026-11-24; `261021/cuda @ 9c7d49a` (pre-merge) | Broadest: 14-area master status, function-level `Y/P/N/B/X` coverage, missing device/op/linalg traits, dtype and streaming matrices, 11 defects, P0/W2–W8/P2 roadmap with acceptance criteria | **Historical.** `ROADMAP.md` P0-1 (`OpNegAPI`) was set on 2026-11-24 and is still open on 2026-12-15; many other boxes were never updated after landing. |
| `2026-11-29-cuda-openblas-parity/` — `PARITY.md`, `PR-READINESS.md`, `data/trait-diff.md`, `scripts/trait_inventory.py` | 2026-11-29/30; `261021/cuda @ a253e18` vs `main @ 57e07ba` | Most authoritative trait-level snapshot: CUDA vs OpenBLAS headline counts, family coverage matrix, grouped missing traits, blocker/readiness audit | **Most useful historical baseline**, but its trait counts (`272/171/141/106/2`) and "linalg all absent" statements are obsolete. Its `trait_inventory.py` was reused byte-identically for this audit. |

### 1.2 Subsystem / campaign records (not feature trackers)

| Artifact | What it tracks | Useful for |
|---|---|---|
| `2026-12-03-cuda-linalg/COVERAGE.md` | Planned linalg driver/entry mapping onto cuBLAS/cuSOLVER | Historical plan, superseded by #191/#197 |
| `2026-12-06-cuda-eigh/FACTS-cuda-tier-state.md` | Read-only linalg tier state at `261203/cuda-linalg-w1` | Why `eigh`/`eigvalsh` exist and `eig` was deferred |
| `2026-12-09-cuda-linalg-rest/PLAN.md` (+ `review/NEXT-FIXTURES.md`) | Campaign plan and landed-status log for the rest of the linalg surface (#197); scope decisions and test backlog | Best record of what landed and what was explicitly deferred (`eig`, `schur`, `lstsq`, matrix functions) |
| `2026-12-14-cuda-linalg-compute-policy/IMPLEMENTATION-LOG.md` | Compute-policy campaign steps and final gate counts (307 lib / 299 `entry_develop` / 206 `entry_linalg_cuda` / 20 doctests) | Best current test-count evidence; not a feature list |
| `2026-12-08-cuda-cubin/`, `2026-12-11-gemm-computetype-route/`, `2026-12-03-cuda-linalg/COMPUTE-MODES.md` | CUBIN default, GEMM compute policies, old compute-mode probes | Campaign history; old claims (`compute_type_32f`, `RSTSR_CUDA_MATMUL`) are dead |
| `2026-11-25-blas-linalg-gap/` | **CPU-side** linalg surface vs NumPy/SciPy | Adjacent family inventory, not CUDA status |
| `.claude/memory/cuda-*.md` (8 files) | Digests of the above, with dated baselines | Always-read index; itself stale for counts and linalg |
| **This directory** (`2026-12-15-cuda-feature-tracker/`) | Fresh 2026-12-15 snapshot: trait diff regenerated at `a73ec1cd`, Q2/Q3 audits, probes, living [TRACKER.md](TRACKER.md) | The only current tracker |

Other CUDA directories are experiments, reviews, benchmarks, probes or design grills; none maintains a feature/status list (verified by repo-wide grep; see findings/01 §1.4).

---

## 2. How stale are the old trackers?

`main @ a73ec1cd` (2026-12-15) includes all post-merge CUDA work: PR #178 (`6e373434`, merge), #181 (K-order reductions), #182, #185 (`allclose` over arbitrary layouts), #191 (first linalg tier), #194 (CUBIN default), #197 (rest of the 23 linalg entries), #198/#199 (runtime compute policies).

### 2.1 Trait surface

| Metric | 2026-11-29 | 2026-12-15 (`data/trait-diff.md`) |
|---|---|---|
| OpenBLAS unique trait names | 272 (247 non-std/auto) | 272 (247) |
| CUDA unique trait names | 171 (143) | **208 (180)** |
| Implemented by both | 141 | **166** (+25) |
| OpenBLAS-only | 106 | **81** (−25) |
| CUDA-only | 2 | **14** (+12) |
| OpenBLAS-only composition | 13 CPU/impossible/alias + 26 driver + 38 linalg + 29 core | 13 + 26 + **15 linalg** + **27 core** |

The 25 traits that moved to common are 23 linalg algorithm traits plus `DeviceCreationTriAPI` and `OpAllCloseAPI`. The 12 new CUDA-only traits are `CublasTrsmDriverAPI` and 11 `Cusolver*DriverAPI` entries: the linalg tier uses its own CUDA driver traits rather than the CPU `*DriverAPI` traits.

### 2.2 Stale claims in the old trackers (selected)

| Old claim | Current fact on `a73ec1cd` |
|---|---|
| `tril`/`triu` absent (`DeviceCreationTriAPI` missing) | Implemented (`kernels/tri.rs:178`); shared tests enabled |
| `allclose` absent | Implemented as a fused arbitrary-layout kernel (`reduce_ops.rs:765`); only `allclose_axes` stays `unimplemented!` |
| 19 linalg entries absent; "every cuSOLVER-shaped linalg call fails to compile" | 23 entries implemented (#191, #197); absent are `eig`, `eigvals`, `schur`, `lstsq` and the matrix functions (15 traits) |
| `matmul`/`tensordot` f32/f64 only; `RSTSR_CUDA_MATMUL` tiled fallback | cuBLASLt → `cublasGemmEx` → cuBLAS → tiled → naive; f32/f64/c32/c64/f16/bf16 on cuBLAS; other dtypes via naive; `tensordot` is a cuTENSOR engine |
| TF32 / `compute_type_32f` dead | Runtime compute policies (`compute_mode.rs`; ADR-0016/0017); no environment flag |
| Complex reductions absent (`ReduceAcc` f32/f64 only) | `ReduceAcc` covers complex; `sum`/`prod`/`mean`/`l2_norm`/`var`/`std` accept complex |
| Rank-3 middle-axis reduction refused (B4) | K-order plan fixed it (#181); only gapped contracted blocks remain refused |
| Integer `min`/`max` work | `min`/`max` are `Float`-only (f32/f64); integer reductions absent |
| `astype` absent | Present since #165 |
| `DeviceComplexFloatAPI` blocked on `DeviceCreationTriAPI` | Blocker gone; combined aliases simply not implemented |
| `tensordot` "view-only tier"; no complex | cuTENSOR engine; complex supported |
| No `cuda` feature / `rt::cuda` / readme | Facade, `rt::cuda`, readme exist; `publish = false` and a user book chapter still absent |
| 183 tests, per-file targets | Four entry targets; 307 lib / 299 `entry_develop` / 206 `entry_linalg_cuda` / 20 doctests at `a73ec1cd` |
| Trait counts `272/171/141/106/2`, split `13/26/38/29` | `272/208/166/81/14`, split `13/26/15/27` |

### 2.3 Old claims that are **still true** (do not over-correct)

`OpNegAPI` absent; fancy/boolean indexing, `mask_select`/`mask_fill`, `nonzero` absent; sort/search/set and `pack_tri`/`unpack_tri` absent; mixed-integer bitwise/shift absent; `cum*_with_dtype` and `unraveled_arg*` absent; consuming `%`/shifts absent; core `Index`/`iter`/`as_ptr` `Raw = Vec<T>` gates; `take_along_axis`/`put_along_axis` `Raw = Vec<usize>` gates; allocator/DLPack/CUDA graphs/stream priorities/peer copy absent; non-contiguous contracted reductions refused; `OpIsCloseAPI` CPU-only (not a CUDA-vs-BLAS gap); `publish = false` and user book chapter absent; `DeviceCudaPinned` uninitialized constructors remain `unsafe`.

### 2.4 Inconsistencies inside current `main` docs

These are regressions to fix in a future docs PR; the new tracker records the code truth instead of copying them:

1. `crates-device/rstsr-cuda/src/lib.rs:77` still lists `allclose` under "Absent, and why" although it is implemented.
2. `lib.rs:61-64` says `take_along_axis`/`put_along_axis` take a device index buffer; core still requires `Raw = Vec<usize>` (`rstsr-core/src/tensor/adv_indexing.rs:508`).
3. `lib.rs:53` still calls `tensordot` a "view-only tier".
4. `lib.rs:76` says `min`/`max` "stay real or integer", while `OpMinAPI`/`OpMaxAPI` are `Float`-only.
5. `src/conversion.rs:187` comments "cross-ordinal peer copy"; the code performs a blocking D2D copy.
6. `tests/README.md:133` says `ReduceAcc` covers f32/f64; it also covers complex.
7. `.github/workflows/tier3-cuda.yml:7` says "216 tests at this revision"; the pre-merge record is 307 lib tests.

---

## 3. What a current tracker must keep doing

- Store the baseline (`main @ a73ec1cd`, 2026-12-15), environment (RTX 5070 Laptop, sm_120, CUDA 13.4, cuTENSOR 2.8.1, OpenBLAS 0.3.34) and the regeneration command for the trait diff.
- Record the machine-checked trait delta as the skeleton and the **code/tests/probes** as the per-family truth; do not update an old tracker in place.
- Keep stale-vs-current corrections visible so future readers do not resurrect old claims.
- Separate **not a gap** items (CPU driver tier, CPU-only threading, host closures, optional `sci`) from real user-facing gaps.
- Re-verify old "absent" statements against code; `lib.rs`, `tests/README.md` and old trajectories all have stale lines.

**Status of this file:** dated snapshot (2026-12-15); re-check code before reuse. The actionable list lives in [TRACKER.md](TRACKER.md).

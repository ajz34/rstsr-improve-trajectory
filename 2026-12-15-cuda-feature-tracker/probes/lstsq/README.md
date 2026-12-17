# CUDA F32 `lstsq` route-neutral P1 probe

Pre-implementation numerical probe for the planned CUDA `lstsq` entry. It is a
route-neutral local mirror built only from public `rstsr` / `rstsr-cuda` APIs;
it changes no `rstsr` source and makes no tracked feature claim.

This README describes the task-15 review-fix state. The old legacy probe README
is preserved verbatim in [`README-legacy.md`](README-legacy.md), and the legacy
logs/scripts/data (`data/lstsq-probe.log`, `data/lstsq-scaled-probe.log`,
`data/subnormal-oracles.tsv`, `scripts/subnormal_oracles.py`, `run.sh`) are
untouched; the dispatcher supports legacy modes through `--legacy` and
`--scaled`, while `run.sh` is retained as historical and does not itself pass
those flags.

The corrected GO/NO-GO report is
`logs/f32-p1-review-fix/summary.md` (copy: [`SUMMARY.md`](SUMMARY.md)). Original
P1 evidence is preserved unchanged under `logs/f32-p1/`; corrections are under
`logs/f32-p1-review-fix/`.

## Provenance and environment

- **Corrected evidence source**: clean main checkout `/scratch/rstsr_pack/rstsr`
  at `3be5e4e095237fb44b789d3ed0d3520e3e025f1b` (`git status --porcelain`
  empty). The original P1 run used `/scratch/rstsr_pack/rstsr-wt-a` clean at the
  same commit; that worktree now carries the separate in-progress tracked
  implementation and was left untouched. Probe `Cargo.toml` path dependencies
  point to the clean main checkout so this scratch probe stays disjoint from the
  tracked change.
- Trajectory HEAD `185c9f6f6f9c76fa78ae1e1707cc2be3b3900973`; probe tracked base
  `847c5b6bfb8442fee4e2bf91efc97b1e59abd4dd`, with the P1 changes uncommitted.
  Probe code SHA-256 (18 files: `src/`, `scripts/`, `Cargo.toml`, excluding
  `__pycache__/*.pyc`):
  `f0a236855a4ec765aa3bb5c8743265c2e000ed80cfa07c855854d09a5b76d0d8`.
- GPU: NVIDIA GeForce RTX 5070 Laptop GPU, sm_120, 8151 MiB; driver
  `595.112.07`; CUDA toolkit 13.4 (`cuda_13.4.r13.4/compiler.38855100_0`).
- Rust/Cargo 1.100.0; Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1.
- Hardware lock:
  `/scratch/rstsr_pack/local-runs/automated-workflow/2026-12-15-cuda-feature-tracker/cuda-hardware.lock`.
- Original `logs/f32-p1/*` SHA-256s verified unchanged after the corrected runs;
  snapshots are under `logs/f32-p1-review-fix/original-evidence/`.
  `data/p1-near-consistent.tsv` is byte-identical to the original run.

## Planned route mirrored

1. Shape/broadcast planning (`lstsq_plan`); `b` is read-only. In-order tall `a`
   uses the in-place route; off-order, wide and immutable `a` are copied.
2. Direct thin `GESVD` (`full_matrices(false)`, `compute_uv(true)`) on a
   `TensorReference`; in-order tall `a` is consumed in place (mutable and
   owned-local through the same `TensorReference::from(a.view_mut())` conversion;
   the public owned overload is not called by the mirror).
3. One host read of `S`; default `rcond = eps * max(m, n)`; `rcond` NaN is
   rejected before GESVD; `rcond <= 0 || rcond >= 1` clamps to `eps`; rank is
   the strict descending prefix `s_i > rcond * s_max`.
4. Nonfinite/invalid `S`: default mode safe NaN `x`/rank 0/residual contract;
   checked mode (`linalg_check_info`) returns `InvalidValue`; `info = 0` with
   nonfinite `S` takes the same guard path.
5. `z_raw = U^H B` (unscaled), `z_r = z_raw[:rank] / s[:rank]`,
   `x = V_r z_r`; residual `||b - U_n z_raw||^2` for tall full-rank only.
6. Entry stack-write loop: `stack_slice_at_mut`, `fill_f` for rank, 0-D vector
   residual write, matrix residual slice write, `to_contig_f` for off-order
   inputs, `assign_f` / `fill_f` output paths.

Compute-policy behavior is exercised through the real `GESVD` and `matmul_f`
call sites under `CudaRuntimeFlags` (rules, `verify_compute`, workspace policy,
`matmul_drivers`) and `alloc_trace` live-buffer witnesses.

## Run

From the probe directory:

```bash
export RSTSR_DEV=1 CARGO_TARGET_DIR="$PWD/target" RUST_BACKTRACE=1
cargo build
LOCK=/scratch/rstsr_pack/local-runs/automated-workflow/2026-12-15-cuda-feature-tracker/cuda-hardware.lock

# Gate A: mandatory normal-range / edge / semantic cells (exit 0 iff 0 FAIL)
flock -x "$LOCK" -c 'export RSTSR_DEV=1 CARGO_TARGET_DIR="$PWD/target" RUST_BACKTRACE=1; ./target/debug/cuda-lstsq-numeric-probe --gate-a'

# Gate B: subnormal diagnostics (expected failures; always exits 0)
flock -x "$LOCK" -c 'export RSTSR_DEV=1 CARGO_TARGET_DIR="$PWD/target" RUST_BACKTRACE=1; ./target/debug/cuda-lstsq-numeric-probe --gate-b'

# Host GESVD negative control for the scaling choice
flock -x "$LOCK" -c 'export RSTSR_DEV=1 CARGO_TARGET_DIR="$PWD/target" RUST_BACKTRACE=1; ./target/debug/cuda-lstsq-numeric-probe --negative-control'

# CPU GELSD diagnostic over the A7 near-consistent fixtures
python3 scripts/p1_near_consistent_cpu.py data/p1-near-consistent.tsv

# Reproduce all corrected logs with environment headers and exit propagation:
bash scripts/p1_final_run.sh
```

`--p1`/no flag runs Gate A and Gate B in separate reports and exits 0 iff Gate A
has no failures; Gate B diagnostic failures never change that status or Gate A
totals. `--legacy` and `--scaled` retain the historical probe.

`scripts/p1_final_run.sh` writes to
`logs/f32-p1-review-fix/` by default (`P1_LOG_DIR` overrides). It refuses a
dirty or wrong-commit `rstsr` checkout, records source/probe hashes and exact
commands, and exits nonzero on Gate A failure or command/build error. Its Gate A
propagation was tested with a stub returning exit 2 (script exit 1).

Corrected logs (under
`/scratch/rstsr_pack/local-runs/automated-workflow/2026-12-15-cuda-feature-tracker/logs/f32-p1-review-fix/`):
`gate-a.log`, `gate-b.log`, `default-mode.log`, `negative-control.log`,
`cpu-gelsd-diagnostic.log`, `build.log`, `run-env.sh`, `final-commands.txt`,
`summary.md`, `original-evidence/`. Original logs remain under `logs/f32-p1/`.

## Gate A result: 1169 executable PASS / 0 FAIL, exit 0

27 sections, all 0 failures. The 10 A12 ledger items are printed as separate
`LEDGER` rows and are not executable assertions (1179 output lines total).

| Section | PASS |
| --- | ---: |
| A1 matrix | 144 |
| A2 vector | 144 |
| A3 k=0 | 32 |
| A4 max-finite | 8 |
| A5 independent A/B | 64 |
| A6 stacked 40, broadcast 32, padded ownership 8, in-place shared 2, ownership routes 8, wide mutable 8, zero-size 80, residual helpers/B 56 | 234 |
| A7 near-consistent 56, n=0 direct-sum bound 24 | 80 |
| A8 nonfinite A 136, nonfinite B 160, mixed batches 18 (16 `A8-mixed` + 2 `A8-svd-slice`), rcond NaN 36, guard helpers 1 | 351 |
| A9 helpers 4, graded diagonal 16, near-cutoff 16, default-rcond 16 | 52 |
| A10 shared manifest 14, shared diagonal rcond 9 | 23 |
| A11 policy composite | 32 |
| A12 micro-checks 4 + ledger-index check 1 (+ 10 separate LEDGER rows) | 5 |
| **Total executable** | **1169** |

Default/`--p1` mode: `SUMMARY GATE-A pass=1169 fail=0` and
`SUMMARY GATE-B-DIAGNOSTIC pass=32 fail=64`, exit 0.

### Review-fix corrections reflected in this state

- **Exact shared diagonal rcond fixture (A10, +9)**: exact
  `test_lstsq_rcond` fixture (`m=8,n=5,k=2`, scales
  `[1,1e-1,1e-2,1e-3,1e-4]`, shared `b` formula). Actual `S` is logged and equals
  the scales (`s_max_rel_err=0`). Default rank 5; explicit ranks `1e-6→5`,
  `3e-2→2`, `1e-1→1`, `0/-1/1/2→5`, `eps*m→5`; residuals NaN iff expected
  rank `< n`; clamped `x` matches default (`x_diff=0`).
- **Discriminating default-rcond/helper coverage (A9, +8)**: old coarse cells
  are retained and marked non-discriminating; new scales
  `[1,4eps,0.25eps,0.05eps,0.01eps]` give default rank 1 vs explicit-`eps`
  rank 2 for all 4 dtypes × 2 orders, with actual `S` logged. The tautological
  helper check was replaced by a real `default_rcond` helper with exact literal
  and rank-prefix checks.
- **A12 ledger separation/section references**: 10 ledger rows are `LEDGER`
  raw lines, excluded from pass/fail; one executable `A12-ledger-index` check
  verifies every referenced section is green; `A8-SVD-SLICE` corrected to
  `A8-MIXED-BATCHES`/`A8-svd-slice`.
- **Owned-`a`**: A6 covers in-order mutable and owned-local in-order consumed,
  off-order mutable/off-order owned-local untouched, wide/immutable untouched;
  public owned overload end-to-end is recorded as a tracked-test gap, not claimed.
- **`alpha=0`**: Q4 consistent-case floor (`res_got` finite/nonnegative and
  `<= F=64*m*eps^2*||b||^2`) and general Q4 bound are both gated; `res_true` is
  zero/tiny due to quantization and is logged, not assumed exactly zero. All 16
  alpha=0 cells pass; max `res_got/F=1.605e-2` (f64; c64 `1.305e-2`, f32
  `9.856e-3`, c32 `5.817e-3`).
- **Stride-0**: A12 now tests a true stride-0 `[3,m,n]` broadcast tensor
  (`true_stride0_detected=true`), plus a separately labelled offset broadcast
  subview; the earlier claim that the offset subview was stride-0 was wrong.
- **No-GESVD witness**: only zero-size/empty-batch cells (including empty-batch
  k=0/n=0) use the GESVD-refusing witness device; nonzero m,n k=0 cells are in
  A3 and call GESVD. All 136 nonfinite-A default cells now gate `rank_zero`.
- **A10 timing/memory**: reported only as observed mirror-call times and
  `memory_info()` free-memory decreases (`mem_free_before.saturating_sub(mem_free_after)`,
  0 if free rose — not a signed net change) with the caveats in `summary.md`;
  no workspace/caching model or benchmark claim.
- **Environment headers**: `gate-a`, `gate-b`, `negative-control` and
  `default-mode` carry the probe environment header; the CPU diagnostic carries
  a CPU-only environment header; full environment is in `run-env.sh` /
  `final-commands.txt`.
- **A11 wording**: f64 `Pedantic`/`Effective`/`Performant` were measured; f32
  cells cover `Reduced(Tf32)`, `Emulated`, and effective rescues only.

### Selected evidence (final corrected run)

- Ordinary/extreme scales pass standard tolerances (x 2e-4/2e-11, s 2e-6/2e-12,
  residual 2e-3/2e-10 for f32/c32 vs f64/c64); A4 `MAX*I` and A5 independent A/B
  pass.
- A6: padded in-order tall mutable `a` logical region consumed (`diff_cells`
  30 f32/f64, 31 c32/c64), padding sentinel untouched both orders; shared
  `test_lstsq_inplace` maxdiff `0.000e0`; wide/off-order/immutable/off-order
  owned-local untouched; 80 zero-size/empty-batch cells; 56 residual-helper/B
  cells; `b` unchanged.
- A7: 56 near-consistent cells; max Q4 bound ratio `5.412e-2`; 16 alpha=0 cells
  pass consistent-case floor; n=0 bound 24 cells pass.
- A8: 40/40 2x2 nonfinite-A cells trigger hardware `info=0` invalid-S guard;
  96/96 others go through `info=4` poison; all 136 `rank_zero=true`; nonfinite B
  160 (`A8-b`); mixed 18 = 16 mirror `A8-mixed` cells (slice 0 matches, slice 1
  NaN/rank0, `b` unchanged; mirror poison records slice 0 and that limitation
  is logged) + 2 public `rt::linalg::svd_f` `A8-svd-slice` cells (slice-1
  `Lapack GESVD` poison `info=4`, default/checked clean); NaN `rcond` 36 cells.
- A9: graded ranks `[5,3,3,2,1,5,5,5,5,5,5,5,5]`; near-cutoff `[2,3,4]`;
  discriminating default 1 / explicit-`eps` 2; helper exact literals pass.
- A10: shared fingerprints worst deviation f64 `2.281e-12`, c64 `2.821e-12`
  (tol `1e-8`); ColMajor subset matches; `rcond=1.0` rank-deficient fixture
  rank 511 (accepted `511..=512`); exact diagonal rcond fixture as above.
  Final-run timing/free-memory observations (11:25:01–11:25:16Z): f64 shared
  `5.23–101.73 ms` (reported free-memory decreases: tall-vector `104,857,600 B`;
  deficient-matrix `0 B` with a hidden `+65,536 B` rise; others `0 B`), c64
  shared `8.80–165.48 ms` (`104,923,136 B` tall-k1, `33,554,432 B` tall-k2,
  `0 B` wide-k1 with a `33,554,432 B` rise before it, `0 B` well-conditioned);
  diagonal rcond default `2.72 ms` / `102,760,448 B`, explicit rconds
  `0.97–1.12 ms` / 0. `mem_delta`/`mem_free_delta` are
  `mem_free_before.saturating_sub(mem_free_after)` (0 if free rose), not signed
  net changes; across repeated corrected runs during this task times and
  decreases varied (e.g. f64 tall-vector first call `101–280 ms`, c64 tall-k2
  `13,697,024–33,554,432 B`, c64 wide-k1 `0–56,688,640 B`; intermediate logs
  were overwritten by the final run), and free memory rose between calls (e.g.
  `+102,760,448 B` before the diagonal-rcond default), so these are descriptive
  observations, not workspace attribution or a benchmark.
- A11: 32/32 cells; f64 `Reduced(Tf32)` fails at GESVD; `Emulated+verify`
  fails naming `verify_compute`; f64 `Emulated` default x_rel `5.983e-16`;
  `Emulated+WorkspacePolicy::None+CUBLAS` partially fails at matmul after
  destroying `a` (30 cells, padding untouched, `b` unchanged, no rollback);
  `[Emulated, Effective]` rescues; f32 `Emulated` unsupported (`BF16x9 ... cc
  10.0 and 10.3 only`) and rescued (`x_rel=1.916e-7`); f64 `Pedantic`/
  `Effective`/`Performant` succeed (`x_rel=6.007e-16`); traces return to 0.
- A12: matrix/vector stack writes, rank/0-D fill, 0-D residual write,
  offset/strided/padded and true stride-0 `to_contig_f` pass both orders; ledger
  index green; 10 LEDGER rows separate.
- Negative control: wrong scaled-`z` bound ratio `3.117e6`–`6.462e27` vs correct
  unscaled `2.393e-3`–`5.712e-2` (48 rows).
- CPU GELSD: 56 fixtures, 84 rows; worst CPU64-vs-oracle bound ratio `3.029e-2`;
  diagnostic only.

## Gate B result: subnormal diagnostics (expected NO-GO)

Gate B applies the **same unweakened Gate A tolerances** to subnormal fixtures
(scale `1e-40` f32/c32, `1e-310` f64/c64):

- Required 48-cell matrix section (k=2, 8x4/4x8, 4 dtypes, 2 orders, 3 kinds):
  **16 PASS / 32 FAIL**, exact expected pattern (`pattern_expected_ok=true`):
  every Full and Deficient cell fails; every Zero cell passes.
- Failure classes: `s`, `recon`, `x` in all 32; `rank` in 12; `res` in 10.
  Ranges: s_rel `0.2543–0.3169`, recon_rel `0.2514–0.3673`, x_rel
  `0.4035–2.278e12`; all s/x finite and ordered (silent failure).
- Separately labelled optional 48-cell vector diagnostic: same 16/32 pattern
  (`SUMMARY GATE-B-DIAGNOSTIC pass=32 fail=64`).
- Gate B exits 0 in `--gate-b`; its failures never enter Gate A totals or exit.

## Decision

**GO for the tracked normal-range/edge/semantic route** on this runtime
(CUDA 13.4, sm_120, driver 595.112.07): Gate A is 1169/1169 executable green
with consistent ownership, residual, rank, policy, shared-fixture and
rcond/default discrimination evidence.

**Subnormal range remains NO-GO** and is outside the normal-range claim: GESVD
returns finite, ordered but substantially wrong singular values, so a finite-S
guard cannot detect it. No scaling fix is proposed by this probe.

## Gaps and merge gates

- **Tracked implementation tests**: this probe is a pre-implementation mirror.
  The tracked entry's own `with_slice_index` wrapper and public owned overload
  need tracked end-to-end tests; the corrected evidence does not validate the
  tracked code. GESVD mutability is proven through the mirror plus the direct
  GESVD call, not a separately compiled production entry; the mirror passes the
  slice index explicitly and takes `TensorReference`.
- **HIP/AMD (`hipSOLVER`)** and **multi-toolkit CUDA** (12.8.2/13.1/13.2/13.5)
  were not run; both remain merge gates.
- **Nonfinite-A `info=0` guard** is hardware-exercised at 2x2 on this runtime
  only; shape dependence must be re-checked on other toolkit/driver combinations.
  Negative/increasing finite invalid-S cases remain pure-helper coverage only.
- **Source**: corrected evidence uses the clean main checkout at the pinned
  commit, not `rstsr-wt-a` (now carrying the tracked implementation); final
  integration must re-run against the integrated tracked branch.
- Timing/memory are descriptive diagnostics, not a benchmark; subnormal remains
  outside the normal-range contract.

No commits, pushes, or `rstsr`/`TRACKER.md`/ADR/skill edits were made; all
writes stayed inside `probes/lstsq/` and `logs/f32-p1-review-fix/`, with original
`logs/f32-p1/` preserved.

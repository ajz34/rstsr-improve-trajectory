# F32 CUDA `lstsq` P1 probe — GO / NO-GO report (review-fix corrected evidence)

Date (UTC): 2026-12-17. Original P1 evidence run: 2026-12-17T10:54:21Z–10:54:29Z.
Corrected evidence run (task-15): 2026-12-17T11:25:01Z–11:25:16Z.
Probe: `/scratch/rstsr_pack/rstsr-improve-trajectory/2026-12-15-cuda-feature-tracker/probes/lstsq`
(scratch-only; no `rstsr` edits, no commits/pushes).
Original evidence is preserved unchanged under `logs/f32-p1/`; corrected evidence is
under `logs/f32-p1-review-fix/`.

## Decision

- **Gate A (mandatory normal-range / edge / semantic cells): GO — 1169 executable
  PASS / 0 FAIL, exit 0.** The task-15 corrections add 18 executable assertions
  (8 A9 discriminating default-rcond cells, 9 A10 shared diagonal-rcond cells, 1
  A12 ledger-index check), remove the 10 A12 ledger rows from pass/fail accounting,
  and add the cheap nonfinite-rank0 assertion to the existing 136 A8 cells.
  Total: 1169 PASS + 0 FAIL + 10 separately printed `LEDGER` rows = 1179 output
  lines across 27 sections.
- **Gate B (subnormal diagnostics): expected NO-GO pattern — 16 PASS / 32 FAIL**
  on the required 48-cell matrix section (`pattern_expected_ok=true`), and the
  same 16/32 pattern on the separately labelled 48-cell vector diagnostic
  (`SUMMARY GATE-B-DIAGNOSTIC pass=32 fail=64`), exit 0. All Full/Deficient cells
  fail under the unweakened Gate A tolerances; all Zero cells pass. Gate B is a
  separate report and never changes Gate A totals or exit status.
- **Combined `--p1` mode**: Gate A `pass=1169 fail=0`, Gate B `pass=32 fail=64`,
  exit 0. **Final script**: exit 0; a stub Gate A failure (exit 2) makes the
  script exit 1, confirming Gate A failure propagation.
- **Merge gates not executed here**: HIP/AMD (`hipSOLVER`), multi-toolkit CUDA
  (12.8.2/13.1/13.2/13.5), and end-to-end tracked-implementation tests
  (production `with_slice_index` wrapper, public owned overload); see Gaps.

## Provenance and environment

| Item | Value |
| --- | --- |
| rstsr source, corrected run | clean main checkout `/scratch/rstsr_pack/rstsr` at `3be5e4e095237fb44b789d3ed0d3520e3e025f1b` (`git status --porcelain` empty) |
| rstsr source, original run | `/scratch/rstsr_pack/rstsr-wt-a` clean at the same commit; that worktree now carries the separate in-progress tracked implementation and was left untouched |
| probe tracked base | `847c5b6bfb8442fee4e2bf91efc97b1e59abd4dd` + uncommitted P1 review-fix changes |
| trajectory HEAD | `185c9f6f6f9c76fa78ae1e1707cc2be3b3900973` |
| probe code hash | `f0a236855a4ec765aa3bb5c8743265c2e000ed80cfa07c855854d09a5b76d0d8` (18 files: `probes/lstsq/{src,scripts,Cargo.toml}`, excluding `__pycache__/*.pyc`; README/summary are docs excluded from the code hash) |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU, sm_120, 8151 MiB (`memory_info` total `8,055,947,264` B = 7682.75 MiB) |
| driver / toolkit | 595.112.07 / CUDA 13.4 (`cuda_13.4.r13.4/compiler.38855100_0`) |
| Rust / Cargo | rustc 1.100.0 / cargo 1.100.0 |
| Python | Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1 |
| hardware lock | `/scratch/rstsr_pack/local-runs/automated-workflow/2026-12-15-cuda-feature-tracker/cuda-hardware.lock` |

The corrected run uses the clean main checkout at the pinned commit because
`rstsr-wt-a` became dirty with the new tracked implementation while this
scratch-only review fix was in progress; the probe was kept disjoint from it.
`Cargo.toml` path dependencies point to that clean checkout. The original
`logs/f32-p1/*` files were verified byte-identical by SHA-256 after the
corrected runs; copies of the original summary, README and logs are under
`original-evidence/`. Gate B, negative-control and CPU-GELSD data rows are
identical to the original run (only timestamps/headers/paths differ).
`data/p1-near-consistent.tsv` is byte-identical to the original
(`4ab9d622637492040e6193327b2f3c2c6b73b66cd08275c758222834b689aa7b`).

## Corrected logs and exit statuses

All paths under
`/scratch/rstsr_pack/local-runs/automated-workflow/2026-12-15-cuda-feature-tracker/logs/f32-p1-review-fix/`:

| Log | Result | Exit |
| --- | --- | --- |
| `gate-a.log` | `SUMMARY GATE-A pass=1169 fail=0`; 0 FAIL lines, 1169 PASS lines, 10 **separate** `LEDGER` lines | 0 |
| `gate-b.log` | matrix: 16 PASS / 32 FAIL expected pattern; vector diagnostic: 16 PASS / 32 FAIL | 0 |
| `default-mode.log` | `SUMMARY GATE-A pass=1169 fail=0`; `SUMMARY GATE-B-DIAGNOSTIC pass=32 fail=64` | 0 |
| `negative-control.log` | 48 rows; wrong scaled-`z` bound ratio `3.117e6`–`6.462e27` vs correct `2.393e-3`–`5.712e-2`; now carries the probe env header | 0 |
| `cpu-gelsd-diagnostic.log` | 56 fixtures, 84 rows; 84 `res_got != res_cpu64` cells; worst CPU64-vs-oracle bound ratio `3.029e-2`; carries a CPU env header | 0 |
| `build.log` | `cargo build` | 0 |
| `final-commands.txt` | `overall_exit=0`; records source commit/status, probe code hash, command lines and counts | 0 |

The final script rejects a wrong-commit or dirty `rstsr` checkout, builds, runs
Gate A, Gate B, combined `--p1`, negative control and the CPU diagnostic under
the hardware lock, and exits nonzero on Gate A failure (`exit != 0`, `fail != 0`,
or zero executable passes), build failure, or any command error. Expected Gate B
diagnostic FAIL cells do not fail the script because `--gate-b` exits 0.
Failure-propagation test: a temporary stub returning exit 2 on `--gate-a` made
the script exit 1 and write `overall_exit=1`; the real run exited 0.

## Gate A breakdown (1169 executable / 0 fail; 27 sections)

| Section | PASS | Notes |
| --- | ---: | --- |
| A1 matrix | 144 | f32/f64/c32/c64 × 2 orders × 8x4/4x8 × scales × Full/Deficient/Zero; standard tolerances |
| A2 vector | 144 | same grid, vector RHS; 0-D residual contract |
| A3 k=0 | 32 | nonzero m,n k=0 (GESVD is reached); shapes/ranks/empty residual |
| A4 max-finite | 8 | `MAX*I` 2x2; no overflow in route |
| A5 independent A/B | 64 | extreme independent scaling of A and B |
| A6 stacked/broadcast/padded/ownership/wide/zero/residual | 234 | 40+32+8+2+8+8+80+56 |
| A7 near-consistent + n=0 bound | 80 | 56 near-consistent + 24 n=0 |
| A8 nonfinite A/B, mixed, rcond NaN, guard | 351 | 136+160+18 (16 `A8-mixed` + 2 `A8-svd-slice`)+36+1 |
| A9 helpers, graded, near-cutoff, default rcond | 52 | 4+16+16+16 |
| A10 shared manifest + shared diagonal rcond | 23 | 14+9 |
| A11 policy composite | 32 | 22 f64 cells + 10 f32 cells |
| A12 risky constructs | 5 executable | 4 micro-checks + 1 ledger-index check; **10 `LEDGER` rows are separate** |
| **Total executable** | **1169** | plus 10 non-executable `LEDGER` lines (1179 output lines) |

## Review corrections applied (evidence fidelity)

1. **Exact shared diagonal `rcond` fixture + actual `S` (A10, +9 executable
   assertions).** Added the exact shared `test_lstsq_rcond` fixture: `m=8, n=5,
   k=2`, scales `[1, 1e-1, 1e-2, 1e-3, 1e-4]`, shared `b` formula, RowMajor.
   Actual `S` is logged in every cell and equals the expected scales
   (`s_max_rel_err=0.000e0`). Default rank `5`; explicit shared rcond ranks:
   `1e-6 -> 5`, `3e-2 -> 2`, `1e-1 -> 1`, `0.0 / -1.0 / 1.0 / 2.0 -> 5`
   (clamped to `eps`), `eps*m -> 5`. Residuals are all NaN when expected rank
   `< n` (`3e-2`, `1e-1`) and finite length 2 when expected `= 5`; clamped `x`
   matches default (`x_diff_vs_default=0.000e0`, probe gates `<=1e-12`; the
   shared test also checks `rcond=-1.0` against the default solution). Times
   `0.97–2.72 ms`.
2. **Discriminating default-`rcond`/helper coverage (A9, +8 executable
   assertions).** The original coarse cells (`scales=[1,1e-4,1e-8,...]`) are
   retained but explicitly marked non-discriminating: both `eps` and
   `eps*max(m,n)` give rank 2 (f32/c32) or 5 (f64/c64). New cells use
   `[1, 4*eps, 0.25*eps, 0.05*eps, 0.01*eps]`, so default `eps*max(m,n)` and
   explicit `eps` must differ. Result for all 4 dtypes × 2 orders:
   `default_rank=1`, `explicit_eps_rank=2`, `discriminates=true`; actual `S` is
   logged (e.g. f32 `[1, 4.770079e-7, 1.490116e-8, 1.490116e-8, 4.970921e-9]`,
   f64 `[1, 8.515722e-16, 6.475824e-17, 5.046194e-32, 3.061983e-33]`); rank
   boundaries remain robust despite the expected low-`S` GESVD error. The
   previously tautological helper line was replaced by a real
   `default_rcond::<R>(m, n)` helper used by the mirror entry, checked against
   exact literals (`f32 1024x512=1.220703125e-4`, `f32 8x5=9.5367431640625e-7`,
   `f64 1024x512=2.2737367544323206e-13`, `f64 8x5=1.7763568394002505e-15`,
   `f64 12x5=2.6645352591003757e-15`, and `!= eps`) plus rank-prefix checks
   (`default->Some(1)`, `eps->Some(2)` for f32 and f64).
3. **A12 ledger rows separated; section references fixed.** The 10 ledger items
   are now printed as `LEDGER ...` lines and are **not** PASS/FAIL assertions.
   One executable `A12-ledger-index` check verifies that every referenced
   section exists with `pass>0` and `fail=0` in the same invocation (all 10
   green). The wrong `A8-SVD-SLICE` reference was corrected to
   `A8-MIXED-BATCHES` / `A8-svd-slice` lines; all section names were checked.
   A12 is now 5 executable checks (4 micro + 1 index) + 10 separate LEDGER rows.
4. **Owned-`a` claims corrected.** A6-owner now checks both an in-order mutable
   tall `a` and an **owned-local** in-order `a` entering through the same
   `TensorReference::from(a.view_mut())` conversion used by the public owned
   overload; both are consumed. Off-order mutable, off-order owned-local, wide
   and immutable inputs are untouched; `b` is unchanged. The public owned trait
   overload is not called by the mirror (it takes `TensorReference`), and a moved
   owned buffer is not observable after transfer; this is stated as a tracked-test
   gap instead of claiming "owned-off-order untouched". The route wording now
   says only in-order tall `a` takes the in-place route; other `a` is copied and
   `b` is read-only.
5. **`alpha=0` wording corrected relative to Q4.** Q4 has a consistent-case
   floor (`res_got` finite/nonnegative and `res_got <= F=64*m*eps^2*||b||^2`)
   plus the general bound (`8*eps*sqrt(m)*||b||*sqrt(res_true)+F`); both are
   gated for every `alpha=0` cell, and the general bound is gated for all cells.
   Quantization leaves `alpha=0` `res_true` zero or tiny (f32/c32 about `1e-31`,
   f64 `0`/`2.465e-31`), not assumed exactly zero. All 16 `alpha=0` cells pass
   the consistent-case floor (`alpha0_consistent_floor_ok=true`); observed max
   `res_got/F` is `1.605e-2` (f64; c64 `1.305e-2`, f32 `9.856e-3`, c32
   `5.817e-3`). Overall near-consistent max Q4 bound ratio remains `5.412e-2`.
6. **`stride-0` claim corrected.** The previous `bsub` was a broadcast subview
   with batch index fixed, so its stride-0 dimension was already gone. A12 now
   constructs a true stride-0 tensor (`[1,m,n]` broadcast to `[3,m,n]`), asserts
   the layout contains a zero stride (`true_stride0_detected=true`), and
   materializes all three logical copies in both output orders; the offset
   broadcast subview is tested and labelled separately. Padded/offset/strided
   views and both output orders still pass.
7. **No-GESVD witness claim corrected; nonfinite rank0 added.** Zero-size and
   empty-batch cells (including the empty-batch k=0 and n=0 cells) run on a
   witness device (`compute_fallback=[Emulated]` for all four dtypes,
   `verify_compute=true`, `linalg_check_info=true`): any GESVD call would fail
   (f64/c64 via verify_compute refusal; f32/c32 because Emulated is unsupported
   here, as verified in A11). Their `Ok` + poison-clean results therefore show
   the zero-size early return was taken. Nonzero `m,n` `k=0` cells are in A3 and
   do call GESVD; the blanket "k=0 cells are no-GESVD" claim was removed. All
   136 A8 nonfinite-A default cells now assert `rank_zero`; all 136 report
   `rank_zero=true` (40 `guard-info0`, 96 `gesvd-info`).
8. **A10 timing/memory claims corrected with exact observations.** Timing
   covers only the mirror call after input upload (including first-call lazy
   library/workspace setup). `mem_free_before`/`mem_free_after` are
   `memory_info()` free bytes immediately before/after the call; both
   `mem_delta` and `mem_free_delta` are **reported free-memory decreases =
   `mem_free_before.saturating_sub(mem_free_after)` (0 when free memory rose)**,
   not signed net changes and not isolated workspace allocations (allocator,
   caching and load effects are included). Final-run values (11:25:01–11:25:16Z):
   - f64 shared: tall-vector `101.73 ms` / reported decrease `104,857,600 B`
     (`before 6,930,432,000 -> after 6,825,574,400`); tall-matrix-k3 `79.77 ms` /
     `0`; wide-vector `79.90 ms` / `0`; deficient-vector `79.96 ms` / `0`;
     deficient-matrix-k3 `79.60 ms` / `0` (free actually rose `+65,536 B`,
     hidden by saturating subtraction); well-conditioned-128x64 `5.23 ms` / `0`;
     rcond1 `78.84 ms`; ColMajor tall-vector `79.12 ms`, wide-vector `79.58 ms`.
   - c64 shared: tall-k1 `165.48 ms` / `104,923,136 B` (before `6,928,400,384`
     -> after `6,823,477,248`); tall-k2 `161.47 ms` / `33,554,432 B`; wide-k1
     `160.46 ms` / `0` (free rose `33,554,432 B` before it and returned to the
     same `6,823,477,248` after); well-conditioned `8.80 ms` / `0`; ColMajor
     tall-k1 `163.05 ms`.
   - diagonal-rcond fixture: default `2.72 ms` / `102,760,448 B` (before
     `6,928,400,384` -> after `6,825,639,936`); explicit rconds `0.97–1.12 ms` /
     `0 B`.
   - Across repeated corrected runs during this task these values were not
     stable: the f64 tall-vector first call was observed at `101.3–280.1 ms`,
     c64 tall-k1 at `164.9–167.0 ms`, and the same memory cells showed different
     reported decreases (`f64 tall-vector 104,595,456–104,857,600 B`; `c64
     tall-k2 13,697,024–33,554,432 B`; `c64 wide-k1 0–56,688,640 B`; `f64
     deficient-matrix-k3 0–65,536 B`); intermediate corrected-run logs were
     overwritten by the final run, so the preserved original and final runs are
     the auditable evidence. Free memory also rose between/within
     calls (e.g. `+102,760,448 B` from the preceding f64 end `6,825,639,936` to
     the diagonal-rcond default `mem_free_before` `6,928,400,384`, then the same
     amount is reported as that call's decrease; `+33,554,432 B` from c64
     tall-k2 after `6,789,922,816` to wide-k1 before `6,823,477,248`; `+65,536 B`
     within f64 deficient-matrix). The original preserved run had different
     reported decreases (`f64 tall-vector 104,857,600`, `c64 tall-k1 104,857,600`,
     `c64 tall-k2 33,554,432`, others `0`) and range `5.70–165.19 ms`. Therefore
     no "first-call ~100/105 MB workspace then cached" model is claimed.
     Final-run A10 mirror times span `0.97–165.48 ms` (f64 `5.23–101.73`, c64
     `8.80–165.48`, diagonal rcond `0.97–2.72`); timing is descriptive only,
     includes lazy setup and load variance, and is not a performance claim.
9. **Environment-header claims corrected.** `gate-a`, `gate-b`, `negative-control`
   and `default-mode` logs now carry the probe environment header;
   `cpu-gelsd-diagnostic.log` carries a CPU-only header (host, Python, NumPy,
   SciPy, data path, scope); `run-env.sh` and `final-commands.txt` record the
   full environment. The previous "each log's header" wording is now true.
10. **Report claims corrected.** 27 Gate A sections (not 28); A12 is 5 executable
    + 10 LEDGER; A11 measured f64 `Pedantic`/`Effective`/`Performant` and f32
    `Reduced(Tf32)`/`Emulated`/effective-rescue cases only (f32 Pedantic/
    Performant were not run); Gate A counts updated; all other counts, ranges and
    claims checked against the final corrected logs.

## Key evidence (final corrected run)

- **A6**: padded in-order tall mutable `a` logical region destroyed (`diff_cells`
  30 for f32/f64, 31 for c32/c64) with padding sentinel untouched, both orders;
  shared `test_lstsq_inplace` cross-order maxdiff `0.000e0`; wide mutable,
  off-order mutable, immutable and off-order owned-local inputs untouched;
  in-order owned-local consumed; 80 zero-size/empty-batch cells pass on the
  GESVD-refusing witness device; 56 residual-helper/B cells pass; `b` unchanged.
- **A7**: all 56 near-consistent cells pass the Q4 general bound (max bound ratio
  `5.412e-2`); all 16 alpha=0 cells pass the Q4 consistent-case floor
  (`max res_got/F=1.605e-2`); `n=0` direct-sum bound 24 cells pass; `b` unchanged.
- **A8**: 40/40 2x2 nonfinite-A cells trigger the hardware `info=0` invalid-S
  guard path (GESVD `Ok`, nonfinite S, no poison; default NaN x/rank0/safe
  residual, checked `InvalidValue` with exact `info = 0` message); 96/96 other
  nonfinite-A cells go through `info=4` poison; all 136 rank0=true; nonfinite B
  160 (`A8-b`); mixed 18 = 16 `A8-mixed` mirror cells (slice 0 matches,
  slice 1 NaN/rank0, `b` unchanged, poison-routine info ok; the mirror's own
  poison record is slice 0 and this limitation is logged) + 2 `A8-svd-slice`
  cells using public `rt::linalg::svd_f` (slice-1 poison `Lapack GESVD`,
  `info=4`, default/checked clean); rcond NaN 36; guard helper 1.
- **A9**: graded ranks `[5,3,3,2,1,5,5,5,5,5,5,5,5]`; near-cutoff ranks
  `[2,3,4]`; coarse default cells 2 (f32/c32) / 5 (f64/c64); discriminating
  cells default 1 / explicit-eps 2; helper exact literals and rank prefixes pass.
- **A10**: shared fingerprints worst deviation f64 `2.281e-12`, c64 `2.821e-12`
  (tolerance `1e-8`); ColMajor subset matches; `rcond=1.0` rank-deficient fixture
  rank 511 (accepted `511..=512`); exact shared diagonal rcond fixture as above.
- **A11**: 32/32 cells; caps line
  `Cusolver/f64 Emulated=true Performant=true Pedantic=true | Cusolver/f32 Emulated=false Performant=false | Gemm/f64 Emulated=true Performant=true | Blas3/f64 Emulated=true`.
  f64 `Reduced(Tf32)` fails at GESVD (rule#0 cuSOLVER reduced-precision refusal);
  `Emulated + verify_compute` fails at GESVD naming verify_compute; f64
  `Emulated` default x_rel `5.983e-16`; `Emulated + WorkspacePolicy::None +
  CUBLAS` succeeds at GESVD then partially fails at matmul (`emulated policy
  requires a non-zero workspace; workspace_policy permits 0 bytes`), with `a`
  destroyed (30 cells), padding untouched, `b` unchanged, poison `None`, no
  rollback; `[Emulated, Effective] + None + CUBLAS` rescues (`x_rel=5.989e-16`,
  trace `in=2, live=7, after=0`); default drivers also fail at matmul via
  cublasLt 0-B workspace; f32 `Reduced(Tf32)` fails, `[Reduced, Effective]`
  rescues (`x_rel=8.428e-5`); f32 `Emulated` unsupported
  (`BF16x9 ... compute capability 10.0 and 10.3 only`) and rescued by
  `[Emulated, Effective]` (`x_rel=1.916e-7`); f64 `Pedantic`/`Effective`/
  `Performant` succeed (`x_rel=6.007e-16`); partial-failure trace
  `in=2, live=3, after=0`; all traces return to `after=0`.
- **A12**: 4 micro-checks pass both orders (matrix/vector stack writes, rank/0-D
  fills, 0-D residual write, `to_contig_f` on offset/strided/padded, true
  stride-0 broadcast, offset subview); ledger index green; 10 LEDGER rows
  separate.
- **Gate B**: matrix 16 PASS / 32 FAIL expected pattern; failure classes `s`,
  `x`, `recon` in all 32; `rank` 12; `res` 10; ranges s_rel `0.2543–0.3169`,
  recon_rel `0.2514–0.3673`, x_rel `0.4035–2.278e12`; all s/x finite and
  ordered. Vector diagnostic 16/32; not part of the required matrix count.
- **Negative control**: wrong `z_scaled=z_raw/s` bound ratio `3.117e6–6.462e27`
  vs correct unscaled `z_raw` `2.393e-3–5.712e-2` (48 rows).
- **CPU GELSD**: 56 fixtures, 84 rows all differing from CPU64 residuals; worst
  CPU64-vs-oracle bound ratio `3.029e-2`; host-only diagnostic.

## Remaining gaps and merge gates

1. **Tracked implementation tests not covered by this probe.** This is a
   pre-implementation local mirror. The tracked `lstsq` entry's own
   `with_slice_index` wrapper and the public owned overload must be verified
   end-to-end by tracked tests (the mirror passes the slice index explicitly and
   takes `TensorReference`); tracked regression/shared tests must run on the
   integrated branch. Corrected evidence does not validate the tracked code.
   GESVD mutability is proven through the mirror plus the direct GESVD call,
   not a separately compiled production entry.
2. **HIP/AMD (`hipSOLVER`) not run**; must be run before merge.
3. **Multi-toolkit CUDA sweep not run**: CUDA 12.8.2/13.1/13.2/13.5 remain merge
   gates, especially for the nonfinite-A `info=0` guard shape dependence.
4. **Nonfinite-A shape dependence** is recorded on this CUDA 13.4/driver
   595.112.07 runtime only (2x2 guard vs 8x4/4x8 info=4); negative/increasing
   finite invalid-S cases are not produced by the toolkit and remain pure-helper
   coverage only.
5. **Subnormal range remains outside the normal-range contract** and is reported
   as expected Gate B NO-GO; finite-S guards cannot detect the finite but wrong
   S values; no scaling fix is proposed.
6. **Timing/memory are descriptive only**, not a benchmark or a workspace/caching
   characterization.
7. **Source for corrected evidence** is the clean main checkout at the pinned
   commit, not `rstsr-wt-a` (which now carries the tracked implementation); final
   integration must re-run the probe/tests against the integrated tracked branch.

## Scope of writes

Changed scratch files: probe `README.md`, `SUMMARY.md` (copy of this report),
`README-legacy.md` (preserved),
`Cargo.toml` (path dependencies to clean main checkout), `src/main.rs`,
`src/legacy.rs`, `src/p1/*` (`mod`, `dtypes`, `mirror`, `gate_a`, `gate_b`,
`a6`, `a7`, `a8`, `a9`, `a10`, `a11`, `a12`), `scripts/p1_final_run.sh`,
`scripts/p1_near_consistent_cpu.py`, `data/p1-near-consistent.tsv` (unchanged
content), legacy `run.sh`/logs/data untouched. Corrected evidence is under
`logs/f32-p1-review-fix/`; original `logs/f32-p1/` is untouched. No `rstsr`,
`TRACKER.md`, ADR or skill edits; no commits or pushes; `rstsr-wt-a` untouched.

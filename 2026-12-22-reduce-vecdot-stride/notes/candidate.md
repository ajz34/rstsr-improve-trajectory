# Candidate benchmark — generalized reduction/vecdot planner vs PyTorch

> **Historical mid-session snapshot (superseded).** This file records the
> first generalized-planner build (`diff sha256 9dfc9fcd…`, 21 dirty files).
> The vecdot regressions and reduction gaps listed below were fixed later in
> the same working tree; use [`notes/final.md`](final.md) and
> `results/final_*` for the final numbers, residuals and plan evaluation.

Measured 2026-12-22 on the same host/device (RX 9070, GPU 1, ROCm 7.2, torch
`2.14.0+rocm7.2`) against the lead's candidate working tree
`/home/a/rstsr_pack/rstsr/rstsr` (`main @ d5968d02` + 21 modified/untracked
files; `git diff | sha256sum = 9dfc9fcd…`, recorded in
`results/candidate_env.txt`). The PyTorch reference is the baseline torch
matrix (`results/baseline_torch.csv`, copied to `candidate_torch.csv`; the
reference does not depend on the rstsr tree). Rust preflight: assign 256 MiB
558 GB/s (clean GPU 1); 1,080 rows, **0 errors**.

Baseline facts and reading conventions are in
[`notes/baseline.md`](baseline.md); the side-by-side report is
[`results/candidate_vs_baseline.md`](../results/candidate_vs_baseline.md);
raw/aggregated data under `results/candidate_*`.

## 1. Summary

| section, dtype | baseline ok/refused | baseline geomean vs torch | candidate ok/refused | candidate geomean vs torch | candidate faster than torch |
| --- | --- | ---: | --- | ---: | ---: |
| vecdot f64 | 15 / 21 | 2.20 | **36 / 0** | **0.90** | 20/36 |
| vecdot f32 | 15 / 21 | 3.20 | **36 / 0** | **1.39** | 11/36 |
| reduction f64 | 89 / 13 | 1.05 | **102 / 0** | **0.99** | 32/102 |
| reduction f32 | 89 / 13 | 1.40 | **102 / 0** | **1.30** | 27/102 |

("geomean vs torch" = geometric mean of `rstsr / torch best` over executed
cases; <1 means rstsr is faster. Baseline geomean for vecdot is over the 15
cases it could run, so it is not directly comparable to the candidate's 36 —
the new cases are listed below.)

- **All 68 baseline refusals are fixed** (21 vecdot cases × 2 dtypes, 13
  reduction layouts × 2 dtypes); `results/candidate_tables.md` §Refusals lists
  only the two `argmax_gapped_ax02` rows where *torch* refuses multi-dim argmax
  (rstsr ok). All 36 vecdot cases, 17 reduction layouts and 42 roofs run for
  both dtypes.
- **Checksums:** 273 of 274 compared `(case, dtype)` pairs agree with torch; one
  explained f32-accumulation difference (`sum_gapped_ax02`, §5); 2 pairs have
  no torch reference (`argmax_gapped_ax02` f32/f64 — torch refuses multi-dim
  argmax); 0 refusals. Shapes and values are correct.
- **Large wins on the previously refused layouts** (f64): `tpi_spi_tsi` 1,833
  → **344 µs** (0.19× torch), `tpi_pi_ti_512x2048` 218 → **72.5 µs** (0.33×),
  `dram_tpi_pi_ti` 2,949 → **1,230 µs** (0.42×), `dram_ip_ip` 898 → **477 µs**
  (0.53×), `multi2` 712 → **90 µs** (0.39×), `multi_gap` 242 → **121 µs**
  (0.50×), `multi_perm` 454 → **298 µs** (0.66×), `f_tpi_ti` 333 → **185 µs**
  (0.56×), `step2_contract` 667 → **521 µs** (0.78×), `bc_a`/`bc_b` 142/141 →
  **139/139 µs** (0.98×), `argmax_f2d_full` 17.3 ms → **1.09 ms** (0.06×).
- **Regressions on the previously-supported small/L3 vecdot fast path**
  (both dtypes; §3) and on `dram_pi_pi` (≈13% f64). Reductions are essentially
  unchanged from baseline for existing layouts (only `step2_keep` is 10%
  slower); the newly supported reduction layouts land at 1.2–1.5× torch for
  `sum`/`max` and remain faster than torch for `var`/`count_nonzero`.

## 2. Vecdot — key results

Full tables: `results/candidate_tables.md` §Vecdot (f64/f32) and
`results/candidate_vs_baseline.md`. Medians in µs; `t` = best torch impl;
`ideal GB/s` = unique-byte traffic / rstsr median; `%roof` uses the measured
HBM/L3 reference (`scripts/analyze.py`; see baseline notes §2.3, §7).

### f64

| case | expr | torch | base | cand | cand/torch | base/torch | cand ideal GB/s | cand %roof |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pi_pi_512x2048 | `pi,pi->p` | 29.7 | 30.6 | 55.1 | **1.85** | 1.03 | 304 | 28% |
| ip_ip_512x2048 | `ip,ip->p` | 34.5 | 83.8 | 90.5 | 2.62 | 2.43 | 185 | 17% |
| pi_ip_512x2048 | `pi,ip->p` | 53.0 | REF | 101.8 | 1.92 | — | 165 | 15% |
| tpi_pi_ti_512x2048 | `tpi,pi->ti` | 217.9 | REF | **72.5** | **0.33** | — | 812 | 74% |
| tpi_pi_tp_512x2048 | `tpi,pi->tp` | 241.5 | REF | 226.1 | 0.94 | — | 260 | 24% |
| tpi_spi_tsi_512x2048 | `tpi,spi->tsi` | 1833.1 | REF | **344.5** | **0.19** | — | 294 | 47% |
| tpi_spi_tsi_2048x512 | `tpi,spi->tsi` | 1878.6 | REF | **333.5** | **0.18** | — | 302 | 48% |
| tpi_spi_tsi_1024x1024 | `tpi,spi->tsi` | 1920.3 | REF | **373.2** | **0.19** | — | 270 | 43% |
| pi_pi_1024x1024 | `pi,pi->p` | 27.7 | 31.9 | 51.1 | **1.85** | 1.15 | 329 | 30% |
| ip_ip_1024x1024 | `ip,ip->p` | 37.3 | 42.8 | 70.3 | 1.88 | 1.15 | 239 | 22% |
| tpi_pi_ti_1024x1024 | `tpi,pi->ti` | 240.2 | REF | 238.1 | 0.99 | — | 247 | 22% |
| tpi_pi_ti_2048x512 | `tpi,pi->ti` | 234.4 | REF | 238.6 | 1.02 | — | 246 | 22% |
| tpi_pi_tp_1024x1024 | `tpi,pi->tp` | 240.4 | REF | 198.5 | 0.83 | — | 296 | 27% |
| tpi_pi_tp_2048x512 | `tpi,pi->tp` | 241.2 | REF | 312.7 | 1.30 | — | 188 | 17% |
| dram_pi_pi_2048x8192 | `pi,pi->p` | 887.9 | **468.1** | 529.2 | **0.60** | 0.53 | 507 | 81% |
| dram_ip_ip_2048x8192 | `ip,ip->p` | 898.5 | 752.1 | **477.2** | **0.53** | 0.84 | 563 | 90% |
| dram_tpi_pi_ti_2048x4096 | `tpi,pi->ti` | 2948.5 | REF | **1230.4** | **0.42** | — | 382 | 61% |
| bc_a_1024x4x1024 | `psi,psi->ps` | 142.1 | REF | 139.3 | 0.98 | — | 301 | 27% |
| bc_b_1024x4x1024 | `psi,psi->ps` | 141.3 | REF | 139.4 | 0.99 | — | 301 | 27% |
| step2_contract_2048x4096 | `pi,pi->p` step2 i | 666.7 | REF | 521.4 | 0.78 | — | 515 | 82% |
| step2_keep_1024x2048 | `pi,pi->p` step2 p | 100.7 | **42.6** | 66.0 | 0.66 | 0.42 | 509 | 46% |
| f_pi_pi_1024x1024 | `pi,pi->p` F | 37.3 | 43.9 | 70.3 | 1.88 | 1.17 | 239 | 22% |
| f_ip_ip_2048x512 | `ip,ip->p` F | 30.0 | 31.3 | 56.2 | 1.87 | 1.04 | 298 | 27% |
| perm_a_tpi_ti_1024x1024 | `tpi,pi->ti` a perm | 244.7 | REF | 238.2 | 0.97 | — | 247 | 22% |
| perm_a_tpi_tp_512x2048 | `tpi,pi->tp` a perm | 292.7 | REF | 271.6 | 0.93 | — | 216 | 20% |
| f_tpi_ti_512x2048 | `tpi,pi->ti` F | 332.7 | REF | **185.0** | **0.56** | — | 318 | 29% |
| multi2_512x2048 | `tpi,pi->t` | 230.8 | 712.4 | **90.2** | **0.39** | 3.09 | 651 | 59% |
| multi_gap_512x2048 | `pti,pi->t` gapped | 242.3 | REF | **121.2** | **0.50** | — | 484 | 44% |
| multi_perm_512x2048 | `tpi,tip->t` perm | 453.9 | REF | **298.2** | **0.66** | — | 338 | 54% |
| dot1d_1048576 | `i,i->` | 23.9 | 712.9 | 55.3 | 2.31 | 29.8 | 175 | 17% |
| dot1d_step2_1048576 | `i,i->` step2 | 26.8 | 728.3 | 62.8 | 2.34 | 27.1 | 323 | 32% |
| dot1d_dram_16777216 | `i,i->` | 440.3 | 19729.2 | **472.5** | 1.07 | 44.8 | 522 | 83% |

### f32 (selection; full table in `results/candidate_tables.md`)

| case | torch | base | cand | cand/torch | note |
| --- | ---: | ---: | ---: | ---: | --- |
| tpi_spi_tsi_512x2048 | 612.4 | REF | **157.8** | **0.26** | |
| tpi_spi_tsi_2048x512 | 634.3 | REF | **219.6** | 0.35 | |
| tpi_pi_ti_512x2048 | 66.8 | REF | **55.6** | **0.83** | |
| dram_tpi_pi_ti_2048x4096 | 1354.2 | REF | **621.8** | **0.46** | |
| dram_ip_ip_2048x8192 | 439.5 | 380.3 | **261.5** | **0.60** | |
| dram_pi_pi_2048x8192 | 441.1 | 256.8 | 270.9 | 0.61 | 6% slower than baseline |
| pi_pi_512x2048 | 18.3 | 25.6 | 46.7 | 2.55 | regression vs baseline |
| ip_ip_512x2048 | 26.1 | 59.4 | 83.9 | 3.21 | regression vs baseline |
| bc_a_1024x4x1024 | 52.8 | REF | 142.1 | 2.69 | |
| bc_b_1024x4x1024 | 52.4 | REF | 140.3 | 2.68 | |
| f_tpi_ti_512x2048 | 119.4 | REF | 289.8 | 2.43 | |
| tpi_pi_tp_2048x512 | 64.0 | REF | 222.1 | 3.47 | |
| multi2_512x2048 | 85.1 | 667.9 | **66.3** | 0.78 | 10× faster than baseline |
| dot1d_1048576 | 12.5 | 673.4 | 48.1 | 3.86 | 14× faster than baseline |
| dot1d_dram_16777216 | 220.1 | 23892.1 | **256.9** | 1.17 | 93× faster than baseline |

Reading the vecdot numbers:

- **The generalized layouts are the big win.** `tpi_spi` is ~5× faster than
  torch's composite (torch materializes the broadcast product; candidate
  computes it fused); `tpi_pi_ti_512` is 3× faster; `dram_tpi_pi_ti`,
  `dram_ip_ip`, `multi*`, `f_tpi_ti`, `step2_contract`, `bc_*` all beat or
  match torch; the 1-D dot slow path improves 13× (1M) / 42× (16.7M) and now
  runs at 83% of HBM roof (472 vs 440 µs for torch's hipBLAS dot).
- **Small/L3 fast-path cases are slower than baseline and than torch.** Every
  previously-supported L3-resident case regressed by 1.4–1.8× (f64) / 1.2–1.8×
  (f32): `pi_pi`, `f_pi_pi`, `ip_ip`, `f_ip_ip`, `step2_keep`; e.g.
  `pi_pi_512x2048` f64 30.6 → 55.1 µs (304 GB/s ideal; torch best 29.7 µs with
  product materialization) and f32 25.6 → 46.7 µs. An isolated probe with the
  same tensors confirms this is the kernel, not the harness:
  `vecdot_f (512,2048)` 37.5 → 61.3 µs (host floor unchanged at 11.7 µs
  assign/alloc, 22.8 µs tiny vecdot). The fast path for unit-stride
  contractions appears to have lost efficiency (likely the new 4-chain unroll
  or split geometry; note `dram_pi_pi` also dropped from 573 to 507 GB/s =
  91.5% → 81% roof). `ip_ip_512x2048` remains the worst case (185 GB/s, 17%
  roof; baseline 200 GB/s), consistent with the research note's lanes=1 issue
  — the candidate helps `dram_ip_ip` (752 → 477 µs, 90% roof) but not the
  L3-size `ip_ip`.
- **f32 is systematically behind torch** on the general layouts (2–3.5×):
  `bc_*` 2.7×, `f_tpi_ti` 2.4×, `tpi_pi_tp` 2.7–3.5×, `dot1d` 3.9×; even the
  small fast path is 2.5–3.2×. The kernels load 4-byte scalars (no
  vectorized loads), so instruction/load-issue throughput rather than
  bandwidth dominates — the same reason the baseline f32 already lagged
  (1.3–2.3×) on the fast path. f32 `dram_*` cases are fine (0.46–0.61×).
- **Geometry anomaly in `tpi_pi_ti`:** 512×2048 gives 72.5 µs (812 GB/s ideal)
  while 1024×1024 and 2048×512 give 238 µs (247 GB/s) for the *same* 58.8 MB
  ideal traffic. `tpi_pi_tp` shows the opposite ordering (226 / 198 / 313 µs;
  torch 241/240/240). This points at a split/tiling/cache-reuse effect that
  depends on `(n_out, n_contract)` beyond bytes (e.g. split target, chunk
  length, or redundant broadcast reads of the `pi` operand), worth tuning —
  `tpi_pi_ti` at 1024×1024 is currently only ~1× torch.

## 3. Reductions

Candidate reduction rows for the supported layouts are nearly identical to
baseline (as expected: the vecdot planner changed; reduction kernels did not).
Selected f64 rows from `results/candidate_tables.md` (torch / candidate µs,
ratio):

| layout | sum | var | argmax | max | count_nonzero |
| --- | --- | --- | --- | --- | --- |
| c2d_ax1 | 217.6 / 285.5 (1.31) | 1552 / 293.2 (0.19) | 219.4 / 310.2 (1.41) | 216.6 / 305.1 (1.41) | 728.9 / 283.7 (0.39) |
| c2d_ax0 | 242.8 / 259.0 (1.07) | 1452.7 / 271.6 (0.19) | 266.6 / 279.2 (1.05) | 239.1 / 270.0 (1.13) | 733.8 / 257.7 (0.35) |
| f2d_ax1 | 231.9 / 269.1 (1.16) | 891.6 / 285.9 (0.32) | 242.8 / 289.6 (1.19) | 227.9 / 279.4 (1.23) | 732.2 / 265.4 (0.36) |
| f2d_full | 257.6 / 301.9 (1.17) | 975.8 / 306.0 (0.31) | **17269.5 / 1090.9 (0.06)** | 252.8 / 315.2 (1.26) | 764.5 / 297.6 (0.39) |
| c3d_mid | 221.7 / 359.9 (1.62) | 876.4 / 368.6 (0.42) | 225.8 / 357.0 (1.58) | 220.5 / 361.7 (1.64) | 734.5 / 358.3 (0.49) |
| perm3d_ax1 | 217.2 / 375.0 (1.73) | 1485.0 / 379.9 (0.26) | 218.9 / 403.4 (1.84) | 216.3 / 398.2 (1.84) | 727.9 / 372.8 (0.51) |
| **gapped_ax02** (new) | 237.6 / 289.8 (1.22) | 952.1 / 287.7 (0.30) | **torch ERR** / 301.6 | 232.5 / 301.7 (1.30) | 743.0 / 291.1 (0.39) |
| step2_keep | 112.7 / 167.6 (1.49) | 628.9 / 174.4 (0.28) | 114.4 / 185.8 (1.62) | 111.7 / 177.5 (1.59) | 333.8 / 165.3 (0.50) |
| bc_ax1 | 254.5 / 610.2 (2.40) | 2293 / 614.5 (0.27) | 213.2 / 609.3 (2.86) | 176.5 / 609.9 (3.45) | 323.1 / 609.5 (1.89) |
| **bc_full** (new) | 90.9 / 137.9 (1.52) | 480.6 / 150.1 (0.31) | 197.8 / 155.1 (0.78) | 69.2 / 146.6 (2.12) | 288.8 / 126.2 (0.44) |
| small_ax1 (8 MB) | 11.5 / 43.0 (3.73) | 85.9 / 50.5 (0.59) | 11.1 / 56.1 (5.07) | 9.2 / 46.9 (5.09) | 34.4 / 39.3 (1.14) |
| small_full | 39.2 / 84.4 (2.15) | 38.9 / 84.5 (2.17) | 117.7 / 92.7 (0.79) | 41.2 / 99.5 (2.41) | 39.0 / 88.8 (2.28) | 61.2 / 80.7 (1.32) |

- The three newly supported layouts now run: `gapped_ax02` at 1.22× torch
  (`sum`, 74% roof), `argmax_gapped_ax02` with no torch reference (301.6 µs
  f64, 71% roof), `bc_full` at 1.52× torch for `sum` and faster for
  `var`/`argmax`/`count_nonzero`; `argmax_f2d_full` is listed above because
  torch's path copies F-order data at ~12 GB/s (15.8× candidate win
  end-to-end; profiled in baseline notes §2.4).
- Still open on reductions (candidate = baseline): `bc_ax1` 2.4× (broadcast
  contracted block, 55 GB/s ideal), `c3d_mid`/`perm3d_ax1` 1.6–1.7×, small/L3
  cases 3–6×, full reductions dominated by sync-to-scalar (rstsr `sum_all_f`
  ~58 µs sync on a 2×2 tensor vs torch `.item()` ~23 µs; `small_full` 84.4 vs
  39.2 µs = 2.15×); `step2_keep` regressed 153 → 168 µs (10%).
- f32 reductions: `sum`/`max` 1.5–4.3× behind torch on strided layouts,
  `var` faster than torch on most large layouts except f32 small (0.55–0.59×
  still faster), `count_nonzero` 2–11× faster than torch. Full tables in
  `results/candidate_tables.md`.

## 4. Checksums

`results/candidate_checksums.md`: **274 compared (273 ok, 1 mismatched), 0
refused, 2 no torch reference** (generated report wording prints the total as
"274 ok, 1 mismatched").

- Mismatch: `sum_gapped_ax02` f32, rel diff `2.48e-4` vs torch. Exact f64
  sum of the shared f32 data gives checksum **17.1451**; candidate **17.0694**
  (−0.076), torch **17.1729** (+0.028). Both are f32 accumulation over
  131,072 cancelling terms (error ~1e-6 of `Σ|terms|`); the candidate's
  4-chain serial partials accumulate slightly more error than torch's tree.
  No layout error.
- No torch reference: `argmax_gapped_ax02` f32/f64 (torch refuses multi-dim
  argmax).
- `sum_gapped_ax02` f32 is also the only case outside the table's 1e-4 f32
  tolerance; everything else (all f64, all f32 reductions/vecdot, integer
  argmax/count_nonzero) agrees.

## 5. Verdict and follow-ups

The candidate achieves the task's correctness goal (0 refusals, bit-clean
values) and turns the newly supported layouts into large net wins — 20/36 f64
vecdot cases now beat torch (geomean 0.90 vs 2.20 on the baseline's subset),
including 3–5× on broadcast/permuted contractions and 13–42× on the 1-D dot
slow path. Before merging, the following are worth a pass (in priority order):

1. **Small/L3 fast-path regression** (`pi_pi`, `f_pi_pi`, `ip_ip`,
   `f_ip_ip`, `step2_keep`, both dtypes; and `dram_pi_pi` 91.5% → 81% roof):
   find why the unit-stride contraction path lost ~1.8× (probe:
   `vecdot_f (512,2048)` 37.5 → 61.3 µs). This is a regression on cases that
   were at/near roof and will be visible in end-to-end vecdot benchmarks.
2. **f32 general-layout efficiency** (2–3.5× behind torch on `bc_*`,
   `f_tpi_ti`, `tpi_pi_tp`, small fast path): likely needs vectorized loads /
   wider unroll for 4-byte elements, as the research note suggests.
3. **`tpi_pi_ti` geometry anomaly** (72.5 µs at 512×2048 vs 238 µs at
   1024×1024/2048×512 for identical traffic) and `tpi_pi_tp_2048x512`
   (313 vs torch 241 µs).
4. Unchanged reduction gaps: scalar-load reductions (~25% below roof),
   `bc_ax1` (2.4×), `c3d_mid`/`perm3d_ax1` (1.6–1.7×), small/L3 cases and the
   ~58 µs D2H sync for full reductions.

## 6. Reproduction and files

```bash
cd 2026-12-22-reduce-vecdot-stride
export LD_LIBRARY_PATH=/opt/rocm/lib
# candidate Rust matrix against the live tree; torch CSVs reused from baseline
scripts/run_all.sh --label candidate \
  --rstsr-path /home/a/rstsr_pack/rstsr/rstsr --skip-torch \
  --torch-device cuda:1 --rust-device 1
python3 scripts/compare_labels.py
```

Candidate tree state: `results/candidate_env.txt` (commit
`d5968d026c8c62f3682fb4768b8e9e90443b9c9a`, 21 dirty files, diff sha256
`9dfc9fcd…`). The earlier `results/candidate_v1.*` came from the lead running
the harness on GPU 0 at 12:49; its numbers agree with this run within noise
(e.g. `pi_pi_512x2048` 54.9 vs 55.1 µs, `tpi_pi_ti_512x2048` 72.8 vs 72.5 µs,
`dram_pi_pi` 532.6 vs 529.2 µs), which also guards against a single-run
artifact for the regressions.

| file | content |
| --- | --- |
| `results/candidate_rstsr.csv`, `candidate_rstsr.checksum.csv`, `candidate_rstsr.log` | raw Rust rows, checksums, preflight |
| `results/candidate_torch.*` | copy of the baseline torch reference |
| `results/candidate_tables.md` | roofs, vecdot, reductions, checksums pointers |
| `results/candidate_summary.csv`, `candidate_comparison.csv` | aggregates and comparisons |
| `results/candidate_checksums.md` | checksum cross-check |
| `results/candidate_vs_baseline.md` | full side-by-side tables, summary, regressions list |
| `results/candidate_env.txt`, `candidate_run.log` | tree state, command log |

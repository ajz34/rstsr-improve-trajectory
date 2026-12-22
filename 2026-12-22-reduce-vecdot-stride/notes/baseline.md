# Baseline benchmark — reduction/vecdot layouts vs PyTorch on RX 9070

Measured 2026-12-22 on the AMD host `MSI` against the pinned RSTSR base
`main @ d5968d02` (clean worktree `/tmp/rstsr-baseline-d5968d02`, facade
`/tmp/rstsr-baseline-d5968d02/rstsr`). Candidate numbers are in
[`notes/candidate.md`](candidate.md); the side-by-side report is
[`results/candidate_vs_baseline.md`](../results/candidate_vs_baseline.md).

This file records **what the baseline does, what it refuses, and why** so that
the generalized planner can be judged on the same cases. Raw data and generated
tables are under `results/`; all numbers are 3-trial medians of the timing
protocol below.

## 1. Environment and device policy

| item | value |
| --- | --- |
| host | `MSI`, Linux 7.0.0-48-generic |
| GPU | 2× AMD Radeon RX 9070 (`gfx1201`, Navi 48, 16 GB GDDR6 256-bit 20 Gbps → **640 GB/s theoretical**, 28 WGP / 56 CU, wave32, L2 8 MiB, L3 ~64 MiB) |
| ROCm | `/opt/rocm` (ROCm 7.2 / DTK), `LD_LIBRARY_PATH=/opt/rocm/lib` |
| PyTorch | `2.14.0+rocm7.2` (HIP 7.2.53211), `/home/a/miniconda3/envs/torch` |
| Rust | `rustc/cargo 1.100.1` (stable), release profile, `opt-level = 3`, no LTO |
| device policy | **physical GPU 1** for both harnesses: `torch --device cuda:1`, Rust `--device 1` |
| preflight | torch copy 256 MiB/array **587 GB/s**; rstsr assign 256 MiB/array **569 GB/s** (attempt 1) |
| clocks | not pinned; idle capture mclk 96 MHz / sclk ~1 GHz. Each harness burns a ~1 s sustained preflight and aborts below `--preflight-min` (torch 450, Rust 350 GB/s) to catch contention |

GPU 0 was in use by the parallel research probes at measurement time; GPU 1
was clean. Both harnesses take an explicit ordinal, and the field `device` is
recorded in `results/*_env.txt` / CSVs. The environment snapshot is
`results/baseline_env.txt`; `results/candidate_env.txt` records the candidate
tree (commit plus `git diff | sha256sum`).

**Roof correction.** The host is GDDR6, not HBM: the earlier "1.18–1.23 TB/s
HBM roof" came from charging PyTorch's default f32 buffers at 8 B/element.
With explicit dtypes the sustained HBM roofs are ~585–636 GB/s (below), i.e.
92–99% of the 640 GB/s theoretical peak. L3-resident traffic goes up to
~1.4–1.8 TB/s. The 1.2 TB/s figure is withdrawn.

## 2. Harness

| path | role |
| --- | --- |
| `bench_py/common.py` | shared case model (layout recipes `C`, `F`, `perm:P`, `expand:AX`, `step:AX`), deterministic data, byte accounting, timing protocol, CSV/checksum formatting |
| `bench_py/bench_torch.py` | PyTorch harness (`--section vecdot|reduction|roofs|all`, `--out`, `--checksum`, `--device`, `--time`, `--repeat`, `--trials`, `--warmup`, `--filter`, `--preflight-min`) |
| `bench/` | Rust harness: `spec.rs` mirrors the case model and deterministic data, `runner.rs` implements the same protocol and checksums, `main.rs` CLI plus HIP init/preflight |
| `bench/Cargo.toml.in` | template; `scripts/run_rust_bench.sh` regenerates `Cargo.toml` with `--rstsr-path`, builds in a private target dir and restores the default path on exit |
| `scripts/run_rust_bench.sh` | build and run the Rust matrix against any rstsr checkout (baseline worktree or the live tree) |
| `scripts/run_all.sh` | torch matrix → Rust matrix → analysis for a label; `--skip-torch` reuses `results/baseline_torch.csv` for candidate labels |
| `scripts/analyze.py`, `scripts/compare_labels.py` | summary/comparison CSVs, markdown tables, checksum cross-check, baseline-vs-candidate report |

Case files (`cases/`): `vecdot.cases` (36 cases), `reduction_layouts.cases`
(17 layouts × `reduction_ops.txt` 6 ops), `roofs.cases` (6 ops × 7 sizes).
Matrix size: **vecdot 36 cases × 2 dtypes × 2 torch impls**, **reductions 17 × 6
× 2**, **roofs 42 × 2**; 3 trials each (1,458 torch rows, 1,080 rstsr rows).

### 2.1 Shared deterministic data and checksums

Both harnesses build the same values
`v_i = ((i·2654435761) mod (2^31−1)) / 2^30 − 1` (f64, cast to f32 for f32
cases), so layouts/indexing bugs show up as checksum mismatches. Checksum is
`Σ v_j·w_j` with `w_j = 1 + ((j·2654435761) mod 1000)/1000`, plus
`scale = Σ |v_j|·w_j`. Tolerances (`scripts/analyze.py`): `1e-12` relative for
integer-valued ops (`argmax`, `count_nonzero`; their weighted sums are
f64-rounded), `1e-4` for f32 float outputs, `1e-9` for f64; a **full `sum`**
is compared against `n·1e-6` (f32) / `n·1e-12` (f64), because the residual sum
of n cancelling terms is dominated by accumulation order (true f64 sum of the
shared f32 data is 0.50122 for n=16.7M; torch 0.5710 and rstsr 0.5085 are both
f32 accumulation noise ~1e-8 of `Σ|v|`).

Baseline checksum cross-check (`results/baseline_checksums.md`): **208 ok, 0
mismatched, 68 refused** (276 `(case, dtype)` pairs). Every case the baseline
executes matches torch's values, so the refusal inventory and timing gaps below
are real planner/kernel limits, not wrong answers.

### 2.2 Timing protocol

`warmup=4`; one timed call estimates `one`; `n_iter = clamp(0.01 s / one, 1,
20000)`; `repeat=3` batches of `n_iter` calls each followed by one
`device.synchronize()`; reported time is the median of the 3 batch means
(`min` is also in the CSVs). Every call allocates its output (or the roofs reuse
preallocated buffers except `clone`/`add_alloc`), so allocation cost is
included. Host-side dispatch is hidden inside a batch whenever `n_iter` is
large enough; for small cases the batch time is `max(host submission, GPU
work)` (see §5.1).

### 2.3 Byte accounting

- `ideal_bytes` = minimum unique DRAM traffic of a perfect fused single pass:
  operand **unique base** bytes (expanded/stepped layouts charge their unique
  reachable base bytes, not the logical size) + output bytes
  (`argmax`/`count_nonzero`: 8 B per output).
- `actual_bytes_torch` = `ideal + 2·prod_elems·itemsize` for vecdot (composite
  `mul` writes and `sum` reads the full product; for 1-D contiguous vecdot see
  §2.4), `ideal + 18·n` for `count_nonzero` (`ne` bool + `copy_` int64 + `sum`
  int64 temp traffic); other reductions fuse.
- `actual_bytes_rstsr` = `ideal`.
- `%roof` compares `actual_bytes` against the measured roof chosen by working
  set (`ref_roof` in `analyze.py`): HBM (`read_sum` 256 MiB = 626 GB/s for
  f64 / 626 f32; 128 MiB for working sets in between), L3 (`read_sum` 32 MiB =
  1,097 GB/s) for working sets ≤ 64 MiB. L3 roofs are size-dependent (see
  §3), so `%roof` on small cases is only a nominal reference and can exceed
  100%.

**Broadcast caveat.** `ideal_bytes`/`actual_bytes` assume each unique operand
element is fetched once (perfect reuse of stride-0 bases across broadcast
indices). Broadcast-heavy layouts (`tpi_spi`, `bc_a`, `bc_b`) can have real
traffic above the model on both libraries; treat their `%roof` as
approximate/optimistic. Conversely, `actual_bytes_torch` for the 1-D
`dot1d_dram` vecdot overstates torch traffic because torch dispatches that
case to hipBLAS `dot` (see §2.4).

### 2.4 PyTorch reference details (important for reading ratios)

- **Vecdot views.** Operands are aligned to a common axis order that keeps the
  first operand's logical order; the second is permuted/padded to align the
  contracted and broadcast axes (views only, no copies). The common order
  `S` is `(free…, contracted…)`, and the contracted axis sits at the same
  position `cpos[0]` in both operands.
- `torch_mul_sum` = `(a_v * b_v).sum(dim=cpos)`; `torch_vecdot` =
  `torch.linalg.vecdot(a_v, b_v, dim=cpos[0])` — a **direct** API call on the
  aligned views. Do **not** force the contracted axis last with `movedim`:
  torch accepts any `dim`, and moving the axis first turns `tpi_spi` (f64)
  from 611 µs into 1,833 µs. (Our first pass used movedim, which is also how
  the lead's early probe built it; corrected before the final baseline. The
  candidate rstsr kernel does that case in 344 µs.)
- **1-D contiguous vecdot is not composite.** `torch.linalg.vecdot` on
  same-shape contiguous 1-D inputs dispatches to `aten::vdot` →
  `rocblas_dot_kernel_inc1` + `rocblas_reduction_kernel_part2` (profiled, f64
  16.7M: 801+8 µs) with **no product materialization**; hence
  `dot1d_dram` vecdot 440 µs (268 MB reads at ~610 GB/s = roof) vs mul+sum
  903 µs (537 MB at ~595 GB/s). For non-contiguous 1-D (`dot1d_step2`) and
  2-D+, `torch.linalg.vecdot` is the composite `mul` + `sum` (confirmed by
  profiler: `aten::mul` + `aten::sum`). The table reports both impls and takes
  the faster as `torch best`; `%roof` uses actual traffic including the
  product for `mul+sum`.
- **Reductions.** `sum/mean/var(correction=0)/amax/argmax/count_nonzero` via
  the plain torch API. `torch.argmax` refuses multiple dims → no torch
  reference for `argmax_gapped_ax02`. Full reductions emit two rows: `torch`
  (async launch, output tensor) and `torch_item` (`.item()`, one device→host
  sync). The headline `torch best` for full reductions is **`torch_item`**
  (same sync-to-scalar semantics as rstsr's `*_all_f`); the async time is kept
  in the CSV (`torch_primary_us` = `torch_item`, `torch_alt_us` = `torch`) and
  the tables note it.
- **F-order full argmax is pathological in torch.** `a.argmax()` on an F-order
  (2048, 8192) view first materializes a C-contiguous copy inside `aten::argmax`
  — profiled `aten::reshape → clone → copy_` at **11.2 ms** (134 MB at ~12 GB/s
  for a transposed copy on this ROCm build) + 0.35 ms reduce → 17.3 ms with
  harness overhead. The baseline refuses that layout; the candidate computes it
  in 1.09 ms (§ candidate notes). This is a real end-to-end win but the torch
  reference is dominated by its transpose copy, not its reduction.
- **Torch is not vectorized/refusing broadcast.** Torch never refuses any
  layout; it pays per-element offset math or materialization instead.

## 3. Measured bandwidth roofs

Full tables: `results/baseline_tables.md` §Bandwidth roofs. Selected values
(GB/s = (bytes per op) / median; HBM = 128/256/512 MiB per array, L3 = working
set ≤ 64 MiB):

| op | size MiB | torch µs / GB/s | rstsr µs / GB/s | rstsr/torch |
| --- | ---: | ---: | ---: | ---: |
| copy_inplace | 128/256/512 | 448/918/2091 → 598/585/514 | 460/950/2143 → 584/565/501 | 1.02–1.04 |
| clone | 128/256/512 | 448/918/2090 → 599/585/514 | 488/1086/2256 → 550/495/476 | 1.08–1.18 |
| add_inplace (2 buffers) | 128/256/512 | 667/1587/2902 → 604/507/555 | 670/1545/2889 → 601/521/558 | 0.97–1.01 |
| add_alloc (3 buffers) | 128/256/512 | 667/1584/2896 → 604/509/556 | 754/1662/3356 → 534/484/480 | 1.05–1.16 |
| fill | 128/256/512 | 212/422/851 → 632/636/631 | 218/424/857 → 615/634/626 | 1.00–1.03 |
| read_sum (2-D axis 1) | 128/256/512 | 218/429/850 → 615/626/631 | 258/485/871 → 521/553/616 | 1.02–1.18 |
| copy_inplace | L3 4/8/16/32 | 8.0/13.0/23.7/45.3 → 1046/1289/1418/1481 | 15.7/21.0/31.9/54.6 → 535/801/1052/1229 | 1.20–1.96 |
| add_inplace | L3 4/8/16/32 | 9.5/16.4/29.5/55.1 → 1326/1537/1707/1827 | 19.2/26.0/40.4/68.5 → 655/967/1247/1469 | 1.24–2.02 |
| read_sum | L3 4/8/16/32 | 9.0/11.6/20.0/30.6 → 469/727/838/1097 | 19.5/43.1/50.4/58.7 → 215/195/333/572 | 1.92–3.73 |

Consequences:

- **Streaming HBM is at roof for both** (copy/fill/read at 565–634 GB/s). rstsr
  is 0–4% behind on copy/add_inplace/fill, 8–18% behind on `clone`/`add_alloc`
  (output allocation + first-touch in the timed call) and 13–18% behind on
  128/256 MiB `read_sum` (the reduction kernel; see §5.2).
- **L3/small sizes have a per-call floor.** torch copy at 4 MiB is 8.0 µs
  (1046 GB/s); rstsr 15.7 µs (535 GB/s). rstsr tiny-op host/launch floors
  measured with a loop probe: `full` alloc / `assign` 11.7 µs, `vecdot` 21 µs,
  `sum_axes` 17.5 µs (batch, no sync per call); sync-each adds ~15–20 µs.
  torch's dispatch floor is ~5–8 µs (e.g. `small_ax1` reduction total 11.5 µs
  vs rstsr 43 µs). So the L3 roof for rstsr is not a single number: it is
  capped by ~12–20 µs per call plus reduced kernel efficiency.
- `read_sum` at 512 MiB reaches 616 GB/s (torch 631), so the 128/256 MiB
  deficit is a medium-size/occupancy/loop issue, not a fixed overhead.

## 4. Baseline vecdot (f64; f32 on the tables)

Headline table (`results/baseline_tables.md` §Vecdot). Supported: **15/36**
cases; refused: **21/36**.

| case | expr | torch best µs | rstsr µs | ratio | rstsr ideal GB/s | note |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| pi_pi_512x2048 | `pi,pi->p` | 29.7 | 30.6 | 1.03 | 548 | at HBM roof (torch best is L3-resident composite) |
| pi_pi_2048x512 | `pi,pi->p` | 28.4 | 31.8 | 1.12 | 528 | |
| pi_pi_1024x1024 | `pi,pi->p` | 27.7 | 31.9 | 1.15 | 526 | |
| ip_ip_512x2048 | `ip,ip->p` | 34.5 | 83.8 | 2.43 | 200 | 18% roof; `lanes=1` strided walk |
| ip_ip_2048x512 | `ip,ip->p` | 31.6 | 45.4 | 1.44 | 370 | |
| ip_ip_1024x1024 | `ip,ip->p` | 37.3 | 42.8 | 1.15 | 392 | |
| step2_keep_1024x2048 | `pi,pi->p` (step2 p) | 100.7 | 42.6 | **0.42** | 788 | rstsr fused; torch waits on strided reads |
| f_pi_pi_1024x1024 | `pi,pi->p` (F) | 37.3 | 43.9 | 1.17 | 383 | |
| f_ip_ip_2048x512 | `ip,ip->p` (F) | 30.0 | 31.3 | 1.04 | 537 | |
| multi2_512x2048 | `tpi,pi->t` | 230.8 | 712.4 | 3.09 | 82 | multi-axis contraction, slow path |
| dram_pi_pi_2048x8192 | `pi,pi->p` | 887.9 | 468.1 | **0.53** | 573 | 91.5% HBM roof; torch materializes 134 MB product |
| dram_ip_ip_2048x8192 | `ip,ip->p` | 898.5 | 752.1 | 0.84 | 357 | 57% roof; torch composite |
| dot1d_1048576 | `i,i->` | 23.9 | 712.9 | **29.8** | 24 | 1 output → 1 block; torch uses hipBLAS dot |
| dot1d_step2_1048576 | `i,i->` (step2) | 26.8 | 728.3 | 27.1 | 46 | |
| dot1d_dram_16777216 | `i,i->` | 440.3 | 19729.2 | **44.8** | 14 | 45× slower than torch; grid planning |

f32 behaves similarly with ~2× smaller bytes; supported-case ratios are
1.30–2.27× (small/L3) and `dram_pi_pi` 0.58×, `dram_ip_ip` 0.87×,
`multi2` 7.85×, `dot1d` 54×, `dot1d_dram` 108× (`results/baseline_tables.md`
§Vecdot — f32).

**Baseline refusals (21 cases × 2 dtypes; complete list in
`results/baseline_tables.md` §Refusals and errors):**

- `pi_ip` (3 shapes): *no unit-stride run on either the contracted or the
  output axis*.
- `tpi_pi_ti` (3), `tpi_pi_tp` (3), `tpi_spi_tsi` (3), `dram_tpi_pi_ti`,
  `bc_a`, `bc_b`, `perm_a_tpi_ti`, `perm_a_tpi_tp`, `f_tpi_ti`: *output part
  is not a row-major run in shape order* (and for `bc_b` *output part of b*).
- `step2_contract`: *no unit-stride run* (steps 2/2 in, 8192/8192 out).
- `multi_gap`: *contracted part is not one contiguous block*.
- `multi_perm`: *the two operands enumerate the contracted axes in different
  memory orders ([1, 0] vs [0, 1])*.

So the baseline fast path covers exactly: contracted axis unit-stride in both
operands, output axes row-major and dense, and no broadcast/permuted output
axis — plus the slow generic fallback that only handles multi-axis
contractions (`multi2`) and 1-D dot, both at 1 block per output.

## 5. Baseline reductions (f64/f32)

`results/baseline_tables.md` §Reductions has per-cell torch / rstsr / ratio
matrices and ideal/actual GB/s. Supported **89/102** layout×dtype cells;
refused **13/17 layouts × 2 dtypes**:

- `argmax_f2d_full` (argmax only; full F-order argmax not in logical order),
- `gapped_ax02` (all 6 ops; contracted axes `(0,2)` of `(16,128,8192)` are not
  one contiguous block),
- `bc_full` (all 6 ops; stride-0 broadcast in the contracted block).

Key f64 rows (torch µs / rstsr µs, ratio; ideal GB/s at 134 MB unless noted). For the
full-reduction rows (`*_full`) the torch column is `torch_item` (sync to scalar);
the async `torch` time is kept in the CSV and is 4–25 µs lower (e.g. `small_full`
16.1 vs 39.2 µs):

| layout | sum | mean | var | argmax | max | count_nonzero |
| --- | --- | --- | --- | --- | --- | --- |
| c2d_ax1 (134 MB) | 217.6 / 283.9 (1.30; 470 GB/s) | 217.6 / 284.5 | 1552 / 290.6 (**0.19**) | 219.4 / 310.5 (1.42) | 216.6 / 305.4 (1.41) | 728.9 / 281.8 (**0.39**) |
| c2d_ax0 | 242.8 / 259.4 (1.07) | 242.7 / 260.1 | 1452.7 / 272.0 (0.19) | 266.6 / 280.1 (1.05) | 239.1 / 271.2 (1.13) | 733.8 / 258.6 (0.35) |
| c2d_full | 257.8 / 307.8 (1.19) | 257.9 / 301.8 (1.17) | 990.5 / 307.1 (0.31) | 262.5 / 322.9 (1.23) | 253.8 / 316.4 (1.25) | 765.2 / 298.1 (0.39) |
| f2d_ax1 | 231.9 / 271.8 (1.17) | 232.2 / 269.4 | 891.6 / 286.0 (0.32) | 242.8 / 290.6 (1.20) | 227.9 / 280.2 (1.23) | 732.2 / 266.0 (0.36) |
| f2d_ax0 | 220.9 / 245.1 (1.11) | 220.8 / 245.2 | 959.9 / 250.8 (0.26) | 221.2 / 255.6 (1.16) | 219.9 / 261.4 (1.19) | 743.7 / 244.2 (0.33) |
| c3d_mid (134 MB) | 221.7 / 362.6 (1.64; 376 GB/s) | 221.9 / 362.4 | 876.4 / 370.2 (0.42) | 225.8 / 359.5 (1.59) | 220.5 / 363.3 (1.65) | 734.5 / 360.2 (0.49) |
| perm3d_ax1 | 217.2 / 375.7 (1.73; 358 GB/s) | 217.2 / 376.0 | 1485 / 379.4 (0.26) | 218.9 / 404.6 (1.85) | 216.3 / 399.0 (1.84) | 727.9 / 373.7 (0.51) |
| step2_ax1 | 225.0 / 289.3 (1.29) | 225.1 / 286.7 | 465.9 / 289.7 (0.62) | 225.4 / 303.0 (1.34) | 223.9 / 291.8 (1.30) | 416.9 / 284.9 (0.68) |
| step2_keep | 112.7 / 153.3 (1.36) | 112.5 / 153.3 | 628.9 / 158.7 (0.25) | 114.4 / 171.9 (1.50) | 111.7 / 162.6 (1.46) | 333.8 / 148.8 (0.45) |
| bc_ax1 (broadcast) | 254.5 / 610.3 (2.40; 55 GB/s) | 277.9 / 612.0 | 2293 / 614.9 (0.27) | 213.2 / 608.8 (2.86) | 176.5 / 609.8 (3.45) | 323.1 / 609.5 (1.89) |
| d1_full (134 MB) | 256.8 / 290.0 (1.13; 463 GB/s) | 257.4 / 290.3 (1.13) | 952.8 / 295.9 (0.31) | 261.1 / 313.0 (1.20) | 253.6 / 306.5 (1.21) | 764.0 / 289.5 (0.38) |
| small_ax1 (8 MB) | 11.5 / 43.0 (3.73) | 11.6 / 43.2 | 85.9 / 50.8 (0.59) | 11.1 / 56.3 (5.08) | 9.2 / 46.9 (5.09) | 34.4 / 39.3 (1.14) |
| small_ax0 | 20.1 / 60.7 (3.03) | 20.1 / 61.0 | 121.1 / 66.5 (0.55) | 34.7 / 76.2 (2.19) | 18.9 / 66.5 (3.51) | 43.2 / 58.4 (1.35) |
| small_full | 39.2 / 84.4 (2.15) | 38.9 / 84.6 (2.17) | 117.7 / 92.8 (0.79) | 41.2 / 99.0 (2.40) | 39.0 / 88.4 (2.27) | 61.2 / 80.6 (1.32) |

f32: sum/mean/max are 1.3–4.3× slower than torch on strided/non-fast layouts
(e.g. `c3d_mid` sum 3.99×, `perm3d_ax1` 2.41×, `bc_ax1` 3.81×); torch
`var` remains 1.4–2.6× slower than rstsr except on f32 small cases; torch
`count_nonzero` is 4–11× slower than rstsr (multi-kernel). Full f32 reductions
are dominated by the sync-to-scalar in **both** libraries; rstsr's costs
~58 µs vs torch `.item()` ~25 µs (below).

**Reading the gaps.**

- `sum`/`mean`/`max`/`argmax` in the K-order fast path read at 460–475 GB/s =
  **74–76% of the 626 GB/s HBM read roof** on 134 MB. torch `sum` reaches
  616–620 GB/s. The ~25% deficit is the unary kernel's **scalar 8-byte loads**
  (`reduce_unary.rs` emits `ap[...]` per element with 4 independent
  accumulators to hide latency); torch vectorizes its input loads 4-wide.
  Not a launch/occupancy limit: 512 blocks × 256 threads already fills the
  GPU and `read_sum` at 512 MiB reaches 616 GB/s.
- `c3d_mid` 1.64× and `perm3d_ax1` 1.73×: the contraction is not the unit-stride
  axis of the physical layout, so lanes sit on the output side or on a strided
  input; the K-order plan still splits to `MIN_BLOCKS = 512` and pays the
  partial/combine kernel, and torch's output-vectorized loads win more here.
- `bc_ax1` 2.4× (55 GB/s ideal): the expansion turns the contracted block into
  a stride-0 broadcast; the plan walks the broadcast axis elementwise instead
  of reading the unique base once per output; modelled traffic is optimistic
  (§2.3). Still far behind torch.
- `var`: torch uses a Welford/two-pass reduction (f64 1.55 ms, f32 146 µs);
  rstsr's single-pass variance is 2.5–5× faster on f64 and 1.4–2.6× on f32.
  `count_nonzero`: torch does `ne` → `copy_` → `sum` (three kernels, 18 B/elem
  temp traffic, 729 µs f64); rstsr is 2.6× faster f64, 4–11× f32.
- Small/L3 cases (`small_*`, 2 MiB matrices): torch 6–20 µs (async), rstsr
  38–99 µs. Both a per-call floor (`sum_axes` 17.5 µs tiny) and kernel
  inefficiency (8 MB read in 43 µs = 195 GB/s) contribute; cf. torch 8 MB
  `sum` async in 11.5 µs (727 GB/s L3). Full reductions add a sync-to-scalar:
  `sum_all_f` on a 2×2 tensor = 58 µs (sync-each 75 µs), whereas torch `.item()`
  on `small_full` adds ~23 µs (16.1 async → 39.2 item). Hence `small_full` is
  84.4 vs 39.2 µs (**2.15×**), not just the kernel time.

## 6. Kernel-level note: launch overhead vs occupancy/lanes vs vectorization

Question from the lead: is the baseline's ~470–600 GB/s gap occupancy/lanes,
or kernel launch overhead?

Evidence (all on clean GPU 1; host-loop probe in `/tmp/probe-bench`, same
protocol as the harness):

| probe | baseline | candidate |
| --- | ---: | ---: |
| `full` alloc / `assign` (64 elems), batch | 11.7 µs | 11.7 µs |
| `vecdot_f` (64,64) batch | 21.1 µs | 22.8 µs |
| `sum_axes_f` (2,2) batch | 17.5 µs | 17.6 µs |
| `sum_axes_f` (1024,1024) ax1 batch | 48.0 µs | 46.9 µs |
| `sum_all_f` (2,2) batch (D2H sync) | 58.2 µs | 58.5 µs |
| `vecdot_f` (512,2048) ax1 batch | 37.5 µs | 61.3 µs |

1. **Launch/host floor is ~12–20 µs per call** (11.7 µs for a bare alloc/assign,
   17.5 µs for `sum_axes`, 21 µs for `vecdot`); a sync-each call adds another
   ~15–20 µs, and a full reduction's D2H sync costs ~58 µs. For HBM-sized ops
   (≥ 0.4 ms) this is < 5% → **not** the cause of the 470–600 GB/s gap. It only
   matters for the L3/small cases and for full reductions.
2. **Streaming kernels are at roof**: copy 565–601 GB/s, fill 615–634,
   add_inplace 558–601 (0–4% from torch) → launch grid/occupancy for
   elementwise work is fine.
3. **Reductions lose ~20–25% because of scalar loads, not lanes/occupancy**:
   460–475 GB/s = 74–76% of read roof; at 512 MiB the same kernel reaches
   616 GB/s; the unary kernel is scalar (`ap[...]`) with 4 accumulators while
   torch's reduce kernel vectorizes 4-wide. Strided layouts (`c3d_mid`,
   `perm3d_ax1`) lose more, consistent with the plan's lane placement and
   512-block split (partial+combine) rather than raw occupancy.
4. **Vecdot fast path is at roof where the layout fits it**: `dram_pi_pi`
   573 GB/s ideal = 91.5% roof (faster than torch because torch writes+reads
   the product). `ip_ip` (357 GB/s = 57%) is the lane-choice loss: because the
   output is unit-stride, `choose_lanes` picks `lanes=1`, so each thread walks
   the contracted axis with a 4 KB step serially (no vectorization, no lanes
   on the contraction). `ip_ip_512x2048` at 200 GB/s (18% roof) is the same
   geometry at L3 size plus the zero-split gate (`n_contract=2048`,
   `n_out=512`: grid 64×8); this matches the research probe's finding that
   lanes 8–16 + a smaller split target are the fix (see `notes/research.md`).
5. **Catastrophic slow paths are grid/lane planning, not launch overhead**:
   1-D dot (`dot1d`, `dot1d_dram`, `multi2`) puts **one block per output**
   (`n_out=1` → grid 1), giving 14–24 GB/s and 30–45× slower than torch
   (`dot1d_dram` 19.7 ms). Raising the grid alone (split over the contraction)
   and filling lanes for tiny outputs is the fix; torch's 440 µs is a
   hipBLAS `dot` at roof.
6. **Small/L3 cases**: e.g. `pi_pi_512x2048` rstsr 30.6 µs vs torch 29.7 µs
   *while torch materializes the product* (33.6 MB at 1.13 TB/s L3), so rstsr
   is at ~548 GB/s ideal on 16.8 MB. Part of the 30.6 µs is the ~18–21 µs
   floor, part the scalar-load throughput; torch's ~5–8 µs dispatch floor is
   the other structural advantage. For tiny L3 copy/add roofs rstsr is
   1.2–2.0× slower (see §3).

**Answer:** for HBM-size vecdot, the baseline gap is *lane/output geometry and
per-thread memory access* (plus the split policy), not launch overhead;
`dram_pi_pi` already runs at 91.5% of roof and `read_sum@512MiB` at roof. The
launch/host floor (~12–20 µs) and the D2H sync (~58 µs) only dominate
small/L3 cases and full reductions. The catastrophic `dot1d`/`multi2`
slowdowns are grid planning (one block per output), not occupancy or launch
overhead.

## 7. Caveats

- Clocks are not pinned; preflight values (torch 587, rstsr 569 GB/s) and the
  roof table give the run's ceiling. GPU 0 was busy; all reported numbers are
  from GPU 1.
- L3 roofs depend on size; `%roof` on L3 cases uses a single 32 MiB read-sum
  reference (1,097 GB/s) and can exceed 100% on smaller working sets.
- Broadcast `ideal`/`actual` bytes assume perfect reuse of the unique base;
  real traffic on `bc_*`/`tpi_spi` can be higher. Torch's `mul+sum` traffic is
  modelled exactly for dense layouts, but for broadcast vecdot it re-reads
  bases beyond L3 while the model charges each unique base once.
- Full-reduction headline ratios use the sync (`torch_item`) reference; the
  async torch time is 4–25 µs lower and is kept in the CSVs (`torch_alt_us` in
  the comparison CSV).
- `torch.linalg.vecdot` on 1-D contiguous inputs bypasses the composite path
  (hipBLAS `dot`); `actual_bytes_torch` for `dot1d_dram` is therefore
  pessimistic for torch (the time is still the measured one).
- F-order full `argmax` compares against a torch path that first copies
  transposed data at ~12 GB/s; the 15× candidate win is real end-to-end but is
  not a reduction-kernel comparison.
- Timing includes output allocation; `clone`/`add_alloc` roofs and vecdot
  output allocation are part of the measured time.
- The `.item()` / `sum_all_f` sync cost depends on the host; the ~58 µs figure
  is this machine.

## 8. Reproduction

```bash
cd 2026-12-22-reduce-vecdot-stride
export LD_LIBRARY_PATH=/opt/rocm/lib

# Baseline (this note): torch matrix then rust matrix against the pinned worktree.
# Torch (~3-4 min) and Rust (~2-3 min) run on GPU 1.
/home/a/miniconda3/envs/torch/bin/python bench_py/bench_torch.py \
  --section all --device cuda:1 \
  --out results/baseline_torch.csv --checksum results/baseline_torch.checksum.csv \
  > results/baseline_torch.log 2>&1
scripts/run_rust_bench.sh --rstsr-path /tmp/rstsr-baseline-d5968d02/rstsr \
  --label baseline --section all --device 1 \
  --out results/baseline_rstsr.csv --checksum results/baseline_rstsr.checksum.csv \
  > results/baseline_rstsr.log 2>&1
python3 scripts/analyze.py --prefix results/baseline --title baseline

# Candidate: same harness against the live tree; torch CSVs are reused
# (the reference does not depend on the rstsr tree).
scripts/run_all.sh --label candidate \
  --rstsr-path /home/a/rstsr_pack/rstsr/rstsr --skip-torch \
  --torch-device cuda:1 --rust-device 1

# Side-by-side baseline vs candidate
python3 scripts/compare_labels.py
```

Note on the baseline run: the torch vecdot section was rerun once after fixing
the reference to call `torch.linalg.vecdot(a_v, b_v, dim=cpos[0])` without
`movedim` (results kept as `results/baseline_torch_vecdot.*` and merged);
non-vecdot rows came from the first pass. `scripts/run_all.sh --label baseline
--rstsr-path /tmp/rstsr-baseline-d5968d02/rstsr` reproduces the whole baseline
in one shot on a fresh run.

## 9. File map

| file | content |
| --- | --- |
| `results/baseline_torch.csv`, `baseline_rstsr.csv` | raw rows (trial, lib, case, op, dtype, layout, impl, median/min µs, ideal/actual bytes, err) |
| `results/baseline_{torch,rstsr}.checksum.csv` | checksums for every executed `(case, dtype)` |
| `results/baseline_tables.md` | roofs, vecdot, reductions, refusals, bandwidth summary |
| `results/baseline_summary.csv`, `baseline_comparison.csv` | aggregated medians/gbps and torch-vs-rstsr comparison |
| `results/baseline_checksums.md` | checksum cross-check |
| `results/baseline_env.txt`, `baseline_{torch,rstsr}.log` | environment, preflight, commands |
| `results/candidate_*`, `results/candidate_vs_baseline.md` | candidate run and comparison (see `notes/candidate.md`) |
| `notes/design.md`, `notes/research.md` | planner design and geometry/source research (research agent) |

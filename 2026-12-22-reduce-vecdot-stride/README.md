# 2026-12-22 — reduction and vecdot shape/stride generalization on CUDA/HIP

Question: what does rstsr's CUDA/HIP reduction/vecdot planner refuse, how do
PyTorch/CuPy handle those layouts, and what is the cost of a general path on the
AMD host (`DeviceHip`, RX 9070) compared with PyTorch (ROCm) when both time and
effective bandwidth are considered?

RSTSR base: `main @ d5968d02`; candidate branch `261222/reduce-vecdot-shape-stride`
(committed as `e9accf5` on both hosts; not pushed to a GitHub remote).
Host: AMD Radeon RX 9070 (2 devices visible), ROCm 7.2 / DTK, local HIP device
tests (`--test-threads=1`). PyTorch: `2.14.0+rocm7.2` from
`~/miniconda3/envs/torch`. A cross-host check of the same matrix was run on
`revomech` (NVIDIA RTX 5070 Laptop 8 GB, CUDA 13.4, torch `2.13.0+cu132`); see
`notes/revomech.md` and `results/revomech_*`.

## Scope

1. Correctness: generalize the CUDA/HIP reduction planner (unary, pair,
   arg/unraveled arg) and the vecdot planner so arbitrary strides, gapped
   multi-axis contractions, stepped/negative strides, and stride-0 broadcast
   axes compute instead of being refused. Follow the PyTorch/CuPy reduction
   model (dimension normalization + offset mapping for the parts that cannot be
   collapsed to a constant-step run); keep the existing K-order constant-step
   fast path.
2. Tests: enable the currently excluded shared core tests (`test_vecdot_layout`,
   `test_reduce_stride0`, `test_unraveled_arg_cpu` without the i128 cell) on
   CUDA/HIP, remove the runtime skips that were planner refusals, and update
   device tests that asserted refusals.
3. Efficiency: benchmark reduction families and vecdot against PyTorch, report
   time ratio, effective bandwidth against measured achievable bandwidth (HBM
   and L3-resident), and evaluate whether the existing plan fast path beats a
   general path / copy workaround on the layouts both can serve.
4. Evaluation of the current reduction plan: compare the K-order plan against
   torch on the reduction matrix and compare fast path vs general path where
   possible.

## Workload matrix (planned)

### Vecdot (required cases; `i`/`p` at `(512, 2048)`, `(2048, 512)`, `(1024, 1024)`)

Contiguous C-order, where `t ≈ s ≈ 6`:

| id | expression | layouts |
|---|---|---|
| `pi,pi->p` | contract `i` | both `(p,i)` C |
| `ip,ip->p` | contract `i` | both `(i,p)` C |
| `pi,ip->p` | contract `i` | a `(p,i)` C, b `(i,p)` C |
| `tpi,pi->ti` | contract `p` | a `(t,p,i)` C, b `(p,i)` C |
| `tpi,pi->tp` | contract `i` | a `(t,p,i)` C, b `(p,i)` C |
| `tpi,spi->tsi` | contract `p` | a `(t,p,i)` C, b `(s,p,i)` C (broadcast `t,s`) |

Additional cases: larger DRAM-bound sizes (e.g. `2048x8192`), broadcast operand,
step-2 sliced operands, transposed/permuted views, F-order operands, 1-D dot
and full reduction, and multi-axis contractions.

### Reduction

`sum`, `mean`, `var`, `argmax`, `max`, `count_nonzero` over C 2-D/3-D, F-order,
transposed, 3-D middle axis, gapped axes, step-2 views, stride-0 broadcast,
and full reduction. Sizes include cache-resident (e.g. `1024x1024`, `512x2048`)
and DRAM-bound (`2048x8192` f64 = 134 MB; `2048x8192` f32 = 67 MB).

## Method

- Rust harness in `bench/` (path-depends on the working rstsr checkout) and
  Python torch harness in `bench_py/`; same case list, wall time per call with
  one synchronize per repeat batch, warmup + median of trials.
- Measure achievable bandwidth roofs on the same box with streaming copy / add /
  read kernels (HBM) and with L3-resident reads, and report effective GB/s for
  ideal traffic and actual traffic.
- PyTorch `torch.linalg.vecdot` is a composite `mul` + `sum` for general
  layouts (profiled: `aten::mul` + `aten::sum`, product materialized), but a
  same-shape contiguous **1-D** call dispatches to `aten::vdot` → hipBLAS
  `dot` (no product); both are reported, with `(a_v*b_v).sum(dim=cpos)` as the
  second reference. `torch.linalg.vecdot(a_v, b_v, dim=cpos[0])` is called
  directly on the aligned views (no `movedim`; moving the contracted axis last
  costs 3× on `tpi_spi`). See `notes/baseline.md` §2.4.
- Keep individual runs bounded (a few seconds per case/row); scripts accept
  time/repeat/trial overrides.
- Device policy: on the AMD host **physical GPU 1** for both harnesses
  (`cuda:1`, Rust `--device 1`; GPU 0 was busy with research probes); on
  revomech the single GPU is `cuda:0` / Rust `--device 0`. The Rust harness has
  `hip` (default) and `cuda` backends (`--backend`; auto-detection prefers
  CUDA when `nvidia-smi`/`/usr/local/cuda` is present, since revomech also has
  a stray `/opt/rocm` tree); CUDA builds use `rstsr/cuda-version-from-build-system`. Each harness runs a ~1 s
  sustained copy/assign preflight and aborts if the roof is low (thresholds
  are overridable: 280 GB/s was used on the laptop, whose HBM roofs are
  ~335–370 GB/s). The Rust harness retains the two 256 MiB preflight buffers
  for the process: releasing
  them immediately lets the pool reuse their blocks while late preflight writes
  can still land, which occasionally corrupts checksum readbacks (reproduced on
  baseline `d5968d02` too, 2/16 single-case runs). Timing rows are unaffected;
  see `notes/final.md` §2.
- Quick value check: `scripts/quick_check.py` runs both harnesses with
  `--checksum-only` (no preflight, no timing; ~11 s on the MSI HIP host) and
  compares every RSTSR checksum against its PyTorch reference with the same
  tolerances as `scripts/analyze.py`. It accepts the two documented
  exceptions below by default (`--strict` makes them failures) and exits
  non-zero on any unexpected mismatch, refusal, missing row or shape mismatch.
  `--from-prefix results/revomech` checks recorded CSVs without a GPU run.
- Byte accounting: `ideal_bytes` = unique base bytes + output; torch vecdot
  adds the materialized product (`+2·prod`), `count_nonzero` adds its 18 B/elem
  temp traffic; `%roof` compares against measured `read_sum` roofs (HBM 256 MiB
  = 626 GB/s; L3 32 MiB = 1,097 GB/s). L3 roofs are size-dependent, so `%roof`
  on small cases is nominal only. See `notes/baseline.md` §2.3.

## Deliverables

| path | what |
| --- | --- |
| `bench/` | Rust harness (`rstsr-bench`): same cases/data/protocol as the torch harness; CLI sections `vecdot`, `reduction`, `roofs`, `all`; `--checksum-only` for fast value checks |
| `bench_py/` | PyTorch harness (`bench_torch.py`, `common.py`); `--checksum-only` for fast value checks |
| `cases/` | 36 vecdot cases, 17 reduction layouts × 6 ops, 42 roof cases |
| `scripts/run_rust_bench.sh` | build + run the Rust matrix against any rstsr checkout (`--rstsr-path`, `--label`, private target dir) |
| `scripts/run_all.sh` | torch → Rust → analysis for a label; `--skip-torch` reuses the baseline torch reference |
| `scripts/analyze.py` | medians, ratios, ideal/actual GB/s, `%roof`, checksum cross-check, markdown tables |
| `scripts/quick_check.py` | quick correctness-only RSTSR-vs-PyTorch checksum check (live or `--from-prefix`; `--strict` optional) |
| `scripts/compare_labels.py` | baseline-vs-candidate report (`results/candidate_vs_baseline.md`) |
| `results/baseline_*` | baseline raw CSVs/checksums/tables/env/logs (`d5968d02` pinned worktree, GPU 1, preflight 569–587 GB/s) |
| `results/candidate_*` | mid-session candidate snapshot (`main @ d5968d02` + 21 dirty files, diff sha256 `9dfc9fcd…`, preflight 558 GB/s); historical, superseded by `final_*` |
| `results/final_*` | **final** AMD/HIP long-protocol raw CSVs/checksums/tables/env/logs and checksum cross-check (274 compared, 273 ok, 1 expected f32 order diff, 2 no torch ref) |
| `results/revomech_*` | cross-host long-protocol CUDA rows/checksums/tables/env/logs (RTX 5070 Laptop, same matrix/protocol; 274 compared, 273 ok, 1 expected f32 order diff, 2 no torch ref) |
| `notes/final.md` | **final** AMD implementation summary, tests, results, residuals, plan evaluation, harness note and reproduction |
| `notes/revomech.md` | **cross-host CUDA** report: sync state, host/harness, results, CUDA-specific residuals, roofs/allocator observations, reproduction |
| `notes/baseline.md` | environment, protocol, roofs, baseline results, refusal inventory, kernel-level analysis, caveats, reproduction |
| `notes/candidate.md` | historical mid-session candidate results and follow-ups (superseded by `notes/final.md`) |
| `notes/reduction_probe.md` | kernel/LDS/vectorization prototype evidence (LDS=0, NaN-safe max, vec4 paths, geometry) |
| `notes/design.md`, `notes/research.md` | planner design and geometry/source research (research agent) |

`results/candidate_v1.*` is an earlier candidate run by the lead on GPU 0; its
numbers agree with the committed candidate run within noise.

## Findings

**Device/roof correction.** The host is a Radeon RX 9070 (Navi 48, 16 GB
GDDR6, 256-bit 20 Gbps → **640 GB/s theoretical**), *not* HBM; the earlier
"1.18–1.23 TB/s" roof was a 2× artifact from charging PyTorch's default f32
buffers at 8 B/element and is withdrawn. Measured roofs on clean GPU 1
(128/256/512 MiB per array): copy 598/585/514 GB/s, add_inplace 604/507/555,
read_sum 615/626/631, fill 632/636/631; L3 read_sum 32 MiB 1,097 GB/s, copy
1,481, fill 1,721, add_inplace 1,827. RSTSR streaming copy/fill/add_inplace is
at roof (0–4% from torch); `clone`/`add_alloc` are 8–18% behind; L3/small ops
are 1.2–2.0× behind.

**Baseline (`d5968d02`) in one paragraph.** 68 `(case, dtype)` pairs refused:
21/36 vecdot cases (all broadcast/permuted output parts, mixed memory-order
pairs, gapped contractions, `pi,ip`, step-2 contraction) and 13/17 reduction
layouts (`gapped_ax02`, `bc_full`, `argmax_f2d_full`). The vecdot fast path
(unit-stride contraction, row-major output) runs at roof: `dram_pi_pi`
468 µs = 573 GB/s ideal = 91.5% of the read roof, faster than torch's
composite (888 µs) because torch writes+reads the product. Refusals are
correctness/geometry limits, not constants; where the baseline does run, it is
1.0–2.4× behind torch on small/L3 and strided-output vecdot (`ip,ip` 2.4× at
512×2048), 30–45× behind on the 1-D dot slow path (one block per output; 14–24
GB/s), and 1.1–1.7× behind on `sum`/`mean`/`max`/`argmax` reductions (K-order
kernel reads at 460–475 GB/s = 74–76% of the read roof; scalar loads vs
torch's vectorized loads; 512-block split + combine), while beating torch
2.5–5× on `var` (torch Welford) and 2.6×+ on `count_nonzero` (torch
multi-kernel). Full-reduction ratios use the sync `torch_item` reference;
async torch time is 4–25 µs lower. Small/L3 reductions and full reductions are dominated by the
per-call floor (~12–20 µs host/launch; `*_all_f` costs ~58 µs of D2H sync vs
torch `.item()` ~23 µs on `small_full`, where rstsr is 84.4 vs 39.2 µs =
2.15×). Kernel-level answer to the "470–600 GB/s gap:
occupancy/lanes vs launch overhead" question: **not launch overhead** for
HBM-size cases (host+launch ≈ 12 µs < 5% of ≥0.5 ms); it is per-thread access
(lanes=1 on output-unit-stride contractions, scalar loads in reductions), and
the catastrophic cases are grid/lane planning. Details and probe numbers:
`notes/baseline.md` §5–§6.

**Candidate (generalized planner) in one paragraph.** 0 refusals (all 68
fixed), 274/275 checksums ok (one explained `sum_gapped_ax02` f32 accumulation
difference: exact 17.1451, candidate 17.0694, torch 17.1729; 2 no-torch-ref
cases are `argmax_gapped_ax02` because torch refuses multi-dim argmax). Geomean
`rstsr/torch best`: vecdot f64 **2.20 → 0.90** (20/36 cases faster than torch),
vecdot f32 3.20 → 1.39, reductions f64 1.05 → 0.99, f32 1.40 → 1.30. Big wins
on the new layouts (f64): `tpi_spi_tsi` 1,833 → 344 µs (0.19× torch),
`tpi_pi_ti_512x2048` 218 → 72.5 µs (0.33×), `dram_tpi_pi_ti` 2,949 → 1,230 µs
(0.42×), `dram_ip_ip` 898 → 477 µs (0.53×, 90% roof), `multi2` 712 → 90 µs
(0.39×), `dot1d_dram` 19.7 ms → 472 µs (44.8× → 1.07× torch), `argmax_f2d_full`
17.3 ms → 1.09 ms (0.06×; torch's path copies F-order data at ~12 GB/s).
Regressions in this mid-session snapshot (all fixed later; see the final paragraph): small/L3 fast-path cases (`pi_pi`,
`f_pi_pi`, `ip_ip`, `f_ip_ip`, `step2_keep`) are 1.4–1.8× slower than baseline
(e.g. `pi_pi_512x2048` f64 30.6 → 55.1 µs; probe confirms kernel-level, host
floor unchanged), `dram_pi_pi` 91.5% → 81% roof, f32 general layouts 2–3.5×
behind torch (scalar 4-byte loads), and the `tpi_pi_ti` geometry anomaly
(72.5 µs at 512×2048 vs 238 µs at 1024×1024 for the same 58.8 MB ideal).
Reductions are otherwise unchanged from baseline: new layouts land at 1.2–1.6×
torch (`sum_gapped` 290 µs, `bc_full` 138 µs), `bc_ax1` remains 2.4×, and
small/full reductions keep the baseline gaps (`small_full` 84.4 vs 39.2 µs). Full numbers, per-case tables and
follow-ups: `notes/candidate.md`, `results/candidate_vs_baseline.md`.

**Final state (candidate commit `e9accf5`) in one paragraph.** All 68 refusals stay
fixed; the candidate's vecdot regressions are gone after the LDS=0 map/vectorized
kernels, NaN-safe max, argmax unroll and geometry retuning, and the HIP default
stream was moved to a non-blocking raw stream (single-stream event tracking off;
this also fixed the unique/foreign-stream and eigh `hipFreeAsync` failures).
Tests: `rstsr-hip --lib` **432**, `entry_row_hip` **594**, `entry_develop`
**436** passed (`--test-threads=1`). Checksums: **274 compared, 273 ok, 1
expected f32 accumulation diff (`sum_gapped_ax02`), 0 refused**, 2
no-torch-ref (`argmax_gapped_ax02`); `results/final_checksums.md`. Geomean `rstsr/torch best`
(long protocol, GPU 1): vecdot **0.382 f64 / 0.501 f32** (all 36 cases/dtype beat
the natural torch `mul+sum` composite; worst 0.84/0.93), reductions **0.618 f64 /
0.591 f32** (median 0.974/0.850). Non-small reductions are ≤**1.11×** f64 and
≤**1.19×** f32 torch (worst: `max_bc_full`/`argmax_step2_ax1` 1.11 f64,
`argmax_f2d_ax1` 1.19 f32); all >1.20 rows are `small_*` (1.26–1.62×),
allocation/launch/sync bound. Remaining >1.05 vecdot rows are the 1-D extras
where torch dispatches hipBLAS `dot`: `dot1d_1048576` 1.08 f64 / 1.76 f32,
`dot1d_step2_1048576` 1.27/1.53 (RSTSR still beats `mul+sum` there); DRAM 1-D
dot is 1.02–1.06. HBM roofs are close to torch (f64 0.90–1.04×, f32
0.94–1.07×); L3 roofs show the same small-op overhead (e.g. `l3_clone` 4 MiB 1.71×, `l3_add_alloc` 4 MiB 1.49×,
`l3_add_inplace_32m` f64 1.51×). K-order plan evaluation and the general-vs-copy
conclusion are in `notes/final.md` §4: the general K-order + offset-map path is
already bandwidth-bound on f64 DRAM layouts (89–95% read roof) and
matches/beats torch on the previously hard layouts, so a copy workaround is
not adopted. Details, residuals and reproduction: `notes/final.md`,
`results/final_tables.md`. Quick correctness re-check on the committed
candidate: `scripts/quick_check.py` (live) or `--from-prefix results/final`;
both report 273 matched, 1 known `sum_gapped_ax02` f32 exception and 2 known
no-torch-ref rows.

**Cross-host check (revomech, RTX 5070 Laptop, CUDA) in one paragraph.** The
same candidate tree (now commit `e9accf5`; benchmarked as uncommitted diff
`sha256 48e0c857…`) and protocol were run on the CUDA host after syncing the
trajectory repo. Checksums are
identical: 274 compared, 273 ok, 1 expected `sum_gapped_ax02` f32 accumulation
diff, 0 refused, 2 no torch ref; all 360 rows succeeded. Geomean `rstsr/torch
best`: vecdot **0.436 f64 / 0.364 f32**; reductions **0.573 f64 / 0.644 f32**
(median 0.853/0.989). CUDA-specific residuals: f64 `multi_perm_512x2048` loses
1.50× (838 vs 558 µs; MSI 0.70×), `dram_ip_ip` ties torch at ~180 GB/s on its
64 KiB-stride pattern (MSI RSTSR 0.53×), and `f_tpi_ti` still wins at 0.92×;
reduction non-small worst is `max_bc_full` f64 1.58× (197 vs 125 µs; MSI 1.11×
because torch CUDA reaches ~80% HBM roof where RSTSR stays near 50%) and
`argmax_f2d_full` f32 1.25× (torch CUDA F-order argmax is 0.82 ms vs 7.6 ms on
HIP). f32 dense reductions are DRAM-bound on the laptop (~360 GB/s) and
approach 1.0×; large `clone`/`add_alloc` roofs at 512 MiB show RSTSR
allocation/free overhead (1.23–1.27×; reproduced without preflight). Full
details, reproduction and follow-ups: `notes/revomech.md`,
`results/revomech_tables.md`.

## Reproduce

```bash
cd 2026-12-22-reduce-vecdot-stride
export LD_LIBRARY_PATH=/opt/rocm/lib
# final (long protocol, GPU 1; torch reference already recorded at 13:55)
BENCH_TIME=0.02 BENCH_WARMUP=8 BENCH_REPEAT=3 BENCH_TRIALS=2 \
  scripts/run_rust_bench.sh --rstsr-path /home/a/rstsr_pack/rstsr/rstsr \
  --target-dir /tmp/reduce-vecdot-bench-target-candidate-lead \
  --section all --device 1 \
  --out results/final_rstsr.csv --checksum results/final_rstsr.checksum.csv \
  > results/final_rstsr.log 2>&1
BENCH_TIME=0.02 BENCH_WARMUP=8 BENCH_REPEAT=3 BENCH_TRIALS=2 \
  /home/a/miniconda3/envs/torch/bin/python bench_py/bench_torch.py --section all \
  --device cuda:1 --out results/final_torch.csv \
  --checksum results/final_torch.checksum.csv > results/final_torch.log 2>&1
python3 scripts/analyze.py --prefix results/final --cases-dir cases \
  --title "final (long protocol)"
# quick correctness-only check (no timing; live against PyTorch)
RSTSR_BENCH_TARGET_DIR=/tmp/reduce-vecdot-bench-target-candidate-lead \
  scripts/quick_check.py
python3 scripts/quick_check.py --from-prefix results/final
# on revomech:
#   RSTSR_BENCH_TARGET_DIR=/home/a/rstsr_pack/rstsr/target \
#     scripts/quick_check.py --torch-device cuda:0 --rust-device 0
# cross-host CUDA run (on revomech; single GPU = cuda:0 / --device 0)
#   see notes/revomech.md §6 for the full env; on revomech run:
#   BENCH_PYTHON=$HOME/miniconda3/envs/rest-torch/bin/python \
#   TORCH_PREFLIGHT_MIN=280 RUST_PREFLIGHT_MIN=280 \
#   RSTSR_BENCH_TARGET_DIR=/home/a/rstsr_pack/rstsr/target \
#   scripts/run_all.sh --label revomech \
#     --rstsr-path /home/a/rstsr_pack/rstsr/rstsr \
#     --torch-device cuda:0 --rust-device 0 --backend cuda
# baseline (torch ~3-4 min + Rust ~2-3 min, GPU 1)
/home/a/miniconda3/envs/torch/bin/python bench_py/bench_torch.py --section all \
  --device cuda:1 --out results/baseline_torch.csv \
  --checksum results/baseline_torch.checksum.csv > results/baseline_torch.log 2>&1
scripts/run_rust_bench.sh --rstsr-path /tmp/rstsr-baseline-d5968d02/rstsr \
  --label baseline --section all --device 1 \
  --out results/baseline_rstsr.csv --checksum results/baseline_rstsr.checksum.csv \
  > results/baseline_rstsr.log 2>&1
python3 scripts/analyze.py --prefix results/baseline --title baseline
# candidate (Rust only; torch reference reused)
scripts/run_all.sh --label candidate --rstsr-path /home/a/rstsr_pack/rstsr/rstsr \
  --skip-torch --torch-device cuda:1 --rust-device 1
python3 scripts/compare_labels.py
```

## Conclusion

The candidate branch removes every planner refusal (all 68 baseline refusals
and all candidate follow-ups), keeps the shared core tests enabled on CUDA/HIP, and
beats or matches torch on the required matrix: vecdot geomean 0.38× (f64) /
0.50× (f32) vs the best torch reference (and 0.37×/0.47× vs torch's natural
`mul+sum` composite), reductions 0.62×/0.59× with non-small cases within 1.11×
(f64) / 1.19× (f32) of torch and dense DRAM layouts at 89–95% of the measured
read roof. The remaining gaps are understood and documented: small/L3
allocation/launch/sync overhead (`small_*` 1.26–1.62×; L3 roofs 1.2–1.7×),
stepped/argmax-f32 non-small residuals (≤1.19×), and the 1-D vecdot extras
where torch uses hipBLAS `dot` (up to 1.76× f32, still ahead of `mul+sum`). The
K-order fast path plus offset-map general arm is the right design; a
copy/contiguous workaround would add traffic and was not adopted. The HIP
default stream must stay the non-blocking raw stream with single-stream event
tracking disabled; reverting to the legacy null stream reintroduces the stream
ordering tests' failures and the eigh `hipFreeAsync` SIGSEGV. The `rstsr`
changes are committed as `e9accf5` on `261222/reduce-vecdot-shape-stride` on
both hosts (the benchmarked tree was the uncommitted diff `sha256 48e0c857…`
plus the new i128 test file; the commit tree is identical; not pushed). All
numbers above are reproducible with the commands in this README,
`notes/final.md` and `notes/revomech.md`; `scripts/quick_check.py` re-verifies
values against PyTorch quickly.

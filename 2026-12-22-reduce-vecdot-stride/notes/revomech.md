# Cross-host benchmark — revomech (RTX 5070 Laptop, CUDA)

Second-host run of the same vecdot/reduction matrix and protocol on the NVIDIA
machine `revomech` (SSH `tailscale-revomech`, hostname `a-Revomech`). The goal
is to check that the generalized CUDA/HIP implementation behaves on the CUDA
backend too and to record where CUDA ratios differ from the AMD RX 9070 host.

## 1. Repository sync state

The two trajectory checkouts had diverged: MSI `main` carried the
2026-12-16/17 docs-revamp and 2026-12-22 reduce-vecdot commits, while revomech
`main` had 16 unpushed 2026-12-15 `cuda-feature-tracker` commits (merge base
`e728bb88`). They were unified by merging `origin/main` into revomech `main`
(merge commits `1130e46c`, then `36605f2f` after the MSI push), resolving the
single `.claude/memory/MEMORY.md` conflict as a union (origin docs entries,
then revomech CUDA entries), and pushing `36605f2f` to `origin`; MSI
fast-forwarded. The CUDA harness support commits (`8ab4bf11`, `df192b5b`,
`22dc4576`) followed on the same line, then the revomech results commit
`cf79962b`; the quick-check script and `--checksum-only` harness support were
committed afterward and synced through `origin`. Both machines and `origin`
are clean at the final commit; see `README.md` / `results/revomech_env.txt`.

At benchmark time `rstsr` was **not committed**: revomech's clean `main` was
fast-forwarded (`34914659` → `d5968d02`, an ancestor update), then the MSI
candidate diff was applied with `git apply` plus the untracked
`test_unraveled_arg_i128.rs`. The resulting tree had the same 23 dirty files
and the same `git diff | sha256sum =
48e0c85791b30ef5edb627ab5b1c98966d1adb70c8407a55af9360241e29e0a9` as the MSI
candidate. After the benchmark the candidate was committed as **`e9accf5`** on
both machines on branch `261222/reduce-vecdot-shape-stride` (same tree; not
pushed to a GitHub remote).

## 2. Host and harness

- Host `a-Revomech`: NVIDIA GeForce RTX 5070 Laptop GPU (8,151 MiB, sm_120,
  driver 595.112.07); single GPU, so `cuda:0` and Rust `--device 0`.
- CUDA toolkit 13.4 at `/usr/local/cuda` (`nvcc` at `/usr/local/cuda/bin`);
  Rust nightly `1.102.0`; target cache `/home/a/rstsr_pack/rstsr/target`.
- PyTorch environment: `/home/a/miniconda3/envs/rest-torch/bin/python`
  (`torch 2.13.0+cu132`, CUDA 13.2, numpy 2.3.5). The HIP host's `torch` env
  does not exist here; `scripts/run_all.sh` now auto-detects this env and
  records it in `revomech_env.txt`.
- Protocol: same long protocol as the MSI final run —
  `BENCH_TIME=0.02 BENCH_WARMUP=8 BENCH_REPEAT=3 BENCH_TRIALS=2`, section
  `all`, checksums on. Preflight thresholds were lowered to **280 GB/s** for
  the laptop: measured preflight was **337 GB/s** (RSTSR assign) and
  **330–335 GB/s** (torch copy), below the MSI defaults (350/450). HBM roofs
  are ~335–370 GB/s on this GPU (vs 585–636 GB/s on the RX 9070).
- Harness changes required for CUDA (committed in the trajectory repo):
  bench Cargo features `hip` (default) / `cuda` selecting the rstsr backend
  (with `rstsr/cuda-version-from-build-system` for cudarc), backend-neutral
  `Dev`/`BACKEND`/`is_available()`, `--backend hip|cuda` and auto-detection in
  `run_rust_bench.sh`/`run_all.sh` (CUDA wins when `nvidia-smi`/`/usr/local/cuda`
  exists, because revomech also carries a stray `/opt/rocm` tree), CUDA
  `PATH`/`LD_LIBRARY_PATH`/`CUDA_HOME` setup, and
  backend-aware env/GPU recording and preflight-min overrides in `run_all.sh`.
  The benchmark logic and case matrices are unchanged. A later commit adds
  `--checksum-only` to both harnesses and `scripts/quick_check.py`, which runs
  both harnesses checksum-only (~11 s on MSI HIP) and compares all rows with
  the `analyze.py` tolerances; on revomech it reports 273 matched, 1 known
  `sum_gapped_ax02` f32 exception and 2 known no-torch-ref rows (exit 0).
- Preflight buffers are retained for the process on both hosts (see
  `notes/final.md` §2). A roofs-only rerun without preflight reproduced the
  same `clone`/`add_alloc` timings, so the retention is not the cause of those
  roof results.

## 3. Correctness

Full-matrix checksum cross-check on revomech:
**274 compared (273 ok, 1 mismatched), 0 RSTSR refused, 2 no torch reference** —
the same pattern as the HIP host. The single mismatch is the expected f32
accumulation-order difference `sum_gapped_ax02` (`2.02e-4`); the two no-ref
rows are `argmax_gapped_ax02` f32/f64 where torch refuses multi-axis argmax.
All 360 RSTSR rows (`720` per-trial rows) succeeded. A short-protocol smoke run
of all sections before the long run produced the same checksum outcome.

## 4. Results

Full tables: `results/revomech_tables.md`; raw CSVs/checksums/logs:
`results/revomech_*`; env: `results/revomech_env.txt`.

| section, dtype | n | geomean rstsr/torch | median | worst | >1.05 | >1.20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vecdot f64 | 36 | **0.436** | 0.446 | 1.50 | 4 | 1 |
| vecdot f32 | 36 | **0.364** | 0.317 | 1.07 | 3 | 0 |
| reduction f64 | 102 | **0.573** | 0.853 | 1.58 | 15 | 3 |
| reduction f32 | 102 | **0.644** | 0.989 | 1.64 | 16 | 3 |
| roofs f64 | 42 | 1.047 | 1.029 | 1.33 | 15 | 3 |
| roofs f32 | 42 | 1.050 | 1.019 | 1.42 | 13 | 6 |

One reduction row per dtype (`argmax_gapped_ax02`) has no torch reference and
is excluded from the compared ratio counts.

### 4.1 Vecdot

- Against the best torch reference: f64 geomean 0.436, f32 0.364. Against
  torch's natural `mul+sum` composite: f64 geomean **0.399** (worst 1.50),
  f32 **0.345** (worst 1.07).
- The only vecdot row above 1.20 is `multi_perm_512x2048` f64: **838 µs
  (1.50× torch 558 µs)**, reproduced at 880–918 µs in a targeted rerun; on
  MSI the same case was 321 µs (0.70×; the f32 case was 190 µs / 0.69×). This
  is a general multi-axis
  contraction (`a=(6,512,2048) C`, `b=(6,2048,512) C`); the same case f32 is
  219 µs (0.75×) and was not an outlier.
- Three more f64 rows are above 1.05: `dram_ip_ip_2048x8192` **1494 µs vs
  1493 µs (1.00×; rerun 1638–1837 vs 1517–1553)** — both RSTSR and torch are
  limited to ~180 GB/s on the 64 KiB-stride `(i,p)` contraction, whereas MSI
  RSTSR reached 561 GB/s; `f_tpi_ti_512x2048` **679 µs vs 737 µs (0.92×;
  rerun ~700 vs ~750)** — both are slow on the F-order strided contraction;
  and the 1-D extras below. `bc_a`/`bc_b` are 121/123 µs (0.47/0.48×),
  `tpi_pi_ti` 164 µs (0.32×), `multi2` 170 µs (0.33×) — still wins.
- 1-D dot vs hipBLAS/CUDA `dot`: f64 `dot1d_1048576` 15.0 vs 13.4 µs (1.12),
  step2 22.1 vs 19.5 µs (1.14), DRAM 769 vs 732 µs (1.05); f32 8.5 vs 7.9 µs
  (1.07), step2 10.1 vs 11.0 µs (0.92), DRAM 371.9 vs 368.5 µs (1.01).
  The f32 1-D gap that was 1.76× on the HIP host is much smaller on CUDA;
  RSTSR still beats `mul+sum` on these cases.
- Small/L3 vecdot rows are generally fast on CUDA: `pi_pi_512x2048` is
  13.9 µs f64 (0.37×) / 5.9 µs f32 (0.62×), `tpi_spi_tsi` 329 µs f64 (0.10×),
  `pi_ip_512x2048` 14.8 µs f64 (0.20×).

### 4.2 Reductions

- f64 non-small (84 rows): geomean 0.573, worst **1.58×**
  (`max_bc_full` 197–200 µs vs torch_item 123–125 µs; MSI ratio was 1.11).
  Other non-small >1.05: `max_step2_keep` 1.15 (221–233 vs 192–203 µs),
  `max_c2d_ax1` 1.12 (420 vs 374; rerun 399 vs 389–396), `max_f2d_full` 1.10,
  `mean_c3d_mid`/`max_c2d_full`/`mean_c2d_full` 1.07, `sum_c3d_mid` 1.06.
- f32 non-small: geomean 0.614, worst **1.25×** (`argmax_f2d_full` 1029 vs
  824 µs; rerun 976–1030 vs 812–830; MSI was 0.09× because torch's HIP
  F-order full argmax is 7.6 ms, while torch CUDA handles it in 0.82 ms).
  Other >1.05: `max_f2d_full` 1.11, `mean_c2d_full`/`sum_c2d_full` 1.09,
  `max_f2d_ax1` 1.08, `max_c2d_ax0`/`var_c3d_mid` 1.07.
- Small rows: f64 only `max_small_ax1` 1.46 and `mean_small_ax1` 1.20 are
  at/above 1.20 (others 1.10); f32 `max_small_ax0` **1.64** (13.3 vs 8.1 µs),
  `argmax_small_ax1` 1.30, `argmax_small_full` 1.20, `max_small_full` 1.14.
- By-op geomeans: f64 `max 1.01, mean 0.95, sum 0.90, argmax 0.60,
  count_nonzero 0.30, var 0.23`; f32 `max 0.93, mean 0.83, sum 0.84,
  argmax 0.85, var 0.75, count_nonzero 0.18`.
- Why f32 dense ratios are ~1.0 here while MSI showed 0.6–0.9: on MSI the
  67 MB f32 dense inputs run at 1.2–1.4 TB/s (cache-assisted on the larger
  RX 9070 L3), whereas on the laptop the same 67 MB cases are DRAM-bound at
  ~360 GB/s (the measured HBM read roof is ~365 GB/s); both RSTSR and torch
  then sit near the HBM roof and the ratio approaches 1.0. f64 134 MB cases
  are DRAM-bound on both hosts and scale with the ~1.7× bandwidth difference.
- The CUDA full-broadcast `max_bc_full` gap is a real relative residual:
  RSTSR's split+combine full reduction stays at ~50% of the HBM read roof on
  both hosts, while torch CUDA reaches ~80% (torch HIP only ~55%, which is why
  the MSI ratio was 1.11).
- CUDA torch's F-order full argmax is fast (0.8 ms), unlike the HIP torch path
  (7.6 ms), which turns that row from a large RSTSR win on MSI into a 1.25×
  loss on revomech.

### 4.3 Roofs

- Streaming HBM copy/inplace, fill, add_inplace and read_sum are within
  ~1.0–1.08× of torch (e.g. copy 1.02, fill 1.02–1.05, add_inplace 1.00–1.03,
  read_sum 1.01–1.08). `clone` and `add_alloc` carry RSTSR allocation/free
  overhead on CUDA: 128 MiB ~1.03–1.06×, 256 MiB ~1.08–1.10×, **512 MiB
  1.23–1.27×** (+0.7–1.1 ms per call), reproduced in a roofs-only run without
  preflight. On MSI those were 1.01–1.04× (and 0.90× for add_alloc 512 MiB).
- Small/L3 overheads are mixed: f64 `l3_copy_inplace_4m` 1.33×,
  `l3_copy_inplace_8m` 1.17×, `l3_clone_4m` 1.13×, `l3_fill` 1.11–1.12×;
  f32 `l3_copy_inplace_4m` 1.30×, f32 `l3_add_inplace` 4/8/16 MiB
  1.38/1.42/1.33×; but f64 `l3_add_inplace` 4/8 MiB are 0.91/0.94× and
  `l3_read_sum` is 1.01–1.04×.

## 5. Cross-host takeaways

1. The generalized implementation and benchmark harness work on CUDA; all
   refusals remain fixed and the checksum outcome is identical to HIP.
2. f64 general vecdot on CUDA is the main relative weakness: `multi_perm`
   loses 1.50× to torch (`dram_ip_ip` ties, `f_tpi_ti` still wins), whereas
   those layouts were strong wins on HIP. The likely cause is memory-access
   sensitivity of the f64 general/strided paths on the laptop GPU (large
   strides, lower bandwidth, 32 MiB-class L2) plus CUDA codegen/occupancy for
   the 64-bit outer-map loop; no kernel change was attempted here.
3. Large-buffer allocation/free (`clone`/`add_alloc` at 512 MiB) costs
   0.7–1.1 ms extra on CUDA; small-op host/launch overhead is visible on both
   hosts. These are allocator/runtime costs, not kernel-bandwidth losses.
4. `max_bc_full` f64 and `argmax_f2d_full` f32 are the clearest CUDA-specific
   reduction residuals; both are on the analysis list for follow-up, not
   blockers for this cross-host benchmark.

## 6. Reproduce

```bash
ssh tailscale-revomech
cd ~/rstsr_pack/rstsr-improve-trajectory/2026-12-22-reduce-vecdot-stride
source ~/.cargo/env
export PATH="$HOME/.cargo/bin:$PATH"
BENCH_TIME=0.02 BENCH_WARMUP=8 BENCH_REPEAT=3 BENCH_TRIALS=2 \
  BENCH_PYTHON="$HOME/miniconda3/envs/rest-torch/bin/python" \
  TORCH_PREFLIGHT_MIN=280 RUST_PREFLIGHT_MIN=280 \
  RSTSR_BENCH_TARGET_DIR=/home/a/rstsr_pack/rstsr/target \
  scripts/run_all.sh --label revomech \
    --rstsr-path /home/a/rstsr_pack/rstsr/rstsr \
    --torch-device cuda:0 --rust-device 0 --backend cuda

# quick correctness-only re-check (no timing)
RSTSR_BENCH_TARGET_DIR=/home/a/rstsr_pack/rstsr/target \
  scripts/quick_check.py --torch-device cuda:0 --rust-device 0
python3 scripts/quick_check.py --from-prefix results/revomech
```

`run_all.sh` runs `scripts/analyze.py --prefix results/revomech --title revomech`
at the end (the generated `revomech_tables.md` header is "Benchmark tables:
revomech").

## 7. Files

| file | content |
| --- | --- |
| `results/revomech_rstsr.csv`, `revomech_rstsr.checksum.csv`, `revomech_rstsr.log` | RSTSR CUDA rows, checksums, preflight log |
| `results/revomech_torch.csv`, `revomech_torch.checksum.csv`, `revomech_torch.log` | torch CUDA reference |
| `results/revomech_tables.md`, `revomech_summary.csv`, `revomech_comparison.csv` | tables, aggregates, comparisons |
| `results/revomech_checksums.md` | checksum cross-check |
| `results/revomech_env.txt` | host, GPU, torch/CUDA, RSTSR tree state, protocol |
| `scripts/quick_check.py` | quick checksum-only RSTSR-vs-PyTorch check (live or `--from-prefix`) |
| `notes/final.md`, `notes/revomech.md` | AMD final report and this cross-host report |

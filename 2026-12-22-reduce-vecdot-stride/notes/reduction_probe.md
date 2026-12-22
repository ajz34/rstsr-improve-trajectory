# Reduction kernel probe — vectorization, LDS occupancy, NaN-safe max, planner geometry

- **Author**: `reduce-probe` subagent (task-3), 2026-12-22.
- **Scope**: read-only probe of RSTSR HIP reduction kernels (`crates-device/rstsr-cuda/src/kernels/reduce_{unary,arg,pair,plan}.rs`) plus freestanding prototypes. No edits to `rstsr/` or bench; all scratch under `/tmp/reduce_probe/`.
- **Question**: where the remaining time goes after the `keep_map` unroll fix, whether NaN-safe max costs, what input-vec4 / output-vec4 / broadcast / general-arm geometry buys, and what planner rules to adopt.

## TL;DR

- **LDS root cause confirmed and fixed.** Before the fix, every RSTSR reduce kernel had static LDS 40–49 KB/block (run-time `for (i < keep.ndim)` loop over a by-value map promoted to LDS), capping occupancy at **1 block/CU (256 threads, 12.5%)** on 64 KB LDS/CU. After the unrolled-map fix (or, independently, `const keep_map&`), **all current RSTSR kernels have LDS=0, private=0** — occupancy is no longer LDS-limited.
- **Unroll effect alone** (RSTSR source, controlled A/B): f64 DRAM sum −5–11%, f32 sum −20–45%; latency-bound/general-arm cases −50–60%; f32 bc −66%. Max was additionally hurt by a 3-load fold macro; helper max is 2.4–4.9× faster than the old max across the board.
- **NaN-safe max is cheap but not free**: helper `(a!=a)?a:((b!=b)?b:fmax(a,b))` costs ≈0–2% over sum on f64 DRAM, ≈+8% f32 DRAM, +3–14% on small/L3 cases. `(a>=b || a!=a) ? a : b` is ≈plain-max on f64 and slightly worse on f32 (±2 µs); semantics test: helper 0/100 bad, orcmp 0/100 bad, plain 16/100 bad, `fmax` 32/100 bad. Either NaN-safe form is fine; plain `>`/`fmax` are not.
- **Vectorization wins** (prototypes with the current keep map & current geometry, GPU0): input-vec4 −5–8% f64 DRAM, −13–20% f32; gapped −14–21% f64 / −42–47% f32; small_ax1 −35–55%; bc_full −25–50% (plus current bc_full is 1.4–2.4× torch); broadcast `bc_ax1` 2–3× over scalar (already far ahead of torch). Output-vec4 needs **2-way m-unroll (UV=2)** to beat scalar; UV=1 was slower on f32 c2d_ax0/c2d_ax1.
- **Current RSTSR is already close to torch on GPU0**: same-GPU ratios f64 sum 0.96–1.23 (DRAM sum/max 1.00–1.11), f32 sum 0.91–1.46 except small cases; remaining gaps: `gapped`, `f2d_ax1` f32, `c2d_ax0` f32, `small_ax1/ax0`, `bc_full`, argmax f32 c3d_mid/f2d, and full reductions (mostly the ~50 µs D2H sync; compare with `torch_item`, e.g. c2d_full f64 1.04×, small_full 1.78×).
- **Measurement caution**: GPU0 vs GPU1 differs by up to 7–17% on contiguous DRAM (torch f64 c2d_ax1: 232.2 µs GPU0 vs 217.6 µs GPU1 in `candidate_torch.csv`); short vs long protocol on the same binary differs 10–18% (f64) and 30–50% (small cases) from clock ramp. Lead-reported ratios (e.g. f64 c2d_ax1 1.19) are larger than what I measure for the same binary on GPU0 (233.4 µs = 1.07× GPU1-torch / 1.005× GPU0-torch); reconcile by measuring RSTSR and torch back-to-back on the same GPU before chasing the last few %.
- **Missing RSTSR bench rows** in the current binary: `argmax` for `bc_full`, `f2d_full`, `gapped_ax02`, `small_ax0`, `step2_ax1` (torch has them); `argmax_gapped_ax02` also missing from torch baseline.

## 1. Environment and measurement protocol

- GPU0: RX 9070 (gfx1201), 28 CUs, 2048 threads/CU, 196608 VGPR/CU, **65536 B LDS/CU**, L2 8 MB, L3 ≈64 MB, 16 GB. `hipcc` HIP 7.17, torch 2.14.0+rocm7.2 (python `/home/a/miniconda3/envs/torch/bin/python`).
- Preflight (GPU0, 256 MiB): probe `read_sum` **630–631 GB/s**, copy 561 GB/s; RSTSR bench preflight `assign` 556–566 GB/s.
- Harnesses (all in `/tmp/reduce_probe/`):
  - **probe**: standalone prototype sweep (value+argmax; event-timed kernel+combine; warm-up burn 1 s; direct launch; preallocated buffers; GPU0; logs `f64_value2.log`, `f32_value.log`, 288 rows each). `rstsr_S_*` rows are a reference plan, **not** the current planner.
  - **rsbench**: RSTSR template source compiled as freestanding kernels (`variant_gen.py` → `rs_kernels/*.cu`), controlled A/B of map orig/unroll/const& and max fold macros (`rsbench3.log`, 94 rows). Geometry frozen at the pre-lanes-64 plans, so use it for **relative** effects only.
  - **vecbench**: prototypes using the current keep map and current planner geometry (modes IN4/OUT4/BCAST + general segment; `vecbench4.log`, 114 rows, 13 layouts × 2 dtypes; `vecgen.py` defines every case/geometry). Event-timed kernel + combine.
  - **RSTSR bench** (`rstsr-bench`, current lead build 13:24): wall-clock per call with one sync per repeat batch (includes RSTSR host/plan/alloc/launch and combine). Long protocol `--time 0.02 --warmup 8 --repeat 3` → `cur_long_all.csv` (all 17 layouts × 6 ops × 2 dtypes; GPU0); `cur_long.csv` for selected cases; short `--time 0.004 --warmup 2` → `cur_all.csv`.
  - **torch**: `candidate_torch.csv` (GPU1, long protocol) and a GPU0 cross-check `torch_gpu0.py` (same long protocol, selected cases).
- Clock/protocol effects measured on the same binary (`cur_all` 4 ms vs `cur_long` 20 ms): f64 DRAM long is 10–18% faster than short; f32 within ±10%; small cases swing 30–50%. Idle clocks are 1174 MHz sclk / 96 MHz mclk, so a burn is required. Small (≤ ~30 µs) numbers in this note should be read as ±20–30% unless stated.

## 2. LDS occupancy root cause and fix

Reconstructed exact RSTSR kernel source and compiled with `hipcc -O3`; ELF metadata via the RSTSR RTC cache (`RSTSR_HIP_CACHE_DIR=/tmp/reduce_probe/kcache_cur`, decoded from the `.note` msgpack).

| version | kernel (W, geometry) | LDS B | private B | VGPR | SGPR | karg |
|---|---|---|---|---|---|---|
| before | sum W1 L32 | 49152 | 32 | 35 | – | 120 |
| before | max W1 L32 | 49152 | 32 | 35 | – | 120 |
| before | sum/max W2 L1 | 40960 | 48 | 28 | – | 152 |
| before | max/full W1 L256 | 49216 | 48 | – | – | – |
| after (current) | sum W1 | **0** | **0** | 25 | 51 | 120 |
| after (current) | sum W2 | **0** | **0** | 23 (one 18) | 61 | 152 |
| after (current) | max W1 | **0** | **0** | 31 | 51 | 120 |
| after (current) | max W2 | **0** | **0** | 23 | – | – |
| after (current) | argmax | **0** | **0** | 43 / 51 | 54 | 128 |
| after (current) | sum_combine / max_combine / argmax_combine | **0** | **0** | 6–8 / 7–10 / 12–14 | – | – |

- Trigger: run-time-bounded `for (i < keep.ndim)` indexing into a by-value `keep_map` struct inside `rstsr_keep_offset`; clang promotes the alloca to static LDS and indexes it per cta/lane → 40–49 KB/block, leaving exactly 1 block/CU (65536 B LDS) = 8 warps = 12.5% occupancy.
- Two independent fixes, both verified LDS=0/private=0: (a) compile-time width + constant indices + `#pragma unroll` (`for i<WIDTH { if (i<ndim) ... }`) — what the lead implemented; (b) pass `const keep_map&` instead of by value. Unroll gives slightly lower VGPR (25 vs 30/31).
- With LDS=0, occupancy is register-limited only: at 25–51 VGPR, 196608/(256×51) = 15 blocks ≥ 8 blocks/CU (2048 threads = 100%), so occupancy is no longer a constraint. Removing only the fast-only arm (without fixing the map) left 24–40 KB LDS; it did not fix the issue.
- Verify again after any further map changes: `RSTSR_HIP_CACHE_DIR=<fresh dir> RSTSR_REDUCE_DEBUG=1 rstsr-bench ...`, then read `group_segment_fixed_size` / `private_segment_fixed_size` from the ELF `.note` (the current `.note` layout uses standard msgpack keys `.name`, `.group_segment_fixed_size`, `.private_segment_fixed_size`, `.vgpr_count`, `.sgpr_count`).

## 3. RSTSR-source A/B: map unroll and max fold (rsbench, event-timed kernel)

Geometry is the pre-lanes-64 plan (e.g. c2d_ax1 L32 sp1, gapped L32 sp8, full L256 sp112). Same GPU0 state within the run; `orig` = current tree before unroll (LDS bug + old 3-load max macro), `unroll` = unrolled map, `ref(const&)` = const-ref map variant, max columns = fold macro variants. µs.

| case | dtype | sum orig | sum unroll | sum ref(const&) | max orig | max helper | max cmp | max fmax | max ref |
|---|---|---|---|---|---|---|---|---|---|
| c2d_ax1 | f64 | 248.2 | 235.0 | 233.5 | 580.3 | 241.8 | 224.4 | 233.7 | 236.8 |
| f2d_ax0 | f64 | 246.9 | 228.3 | - | 580.8 | 229.4 | 221.4 | - | - |
| perm3d_ax1 | f64 | 251.5 | 235.3 | - | 480.8 | 243.9 | - | - | - |
| gapped_ax02 | f64 | 696.7 | 306.0 | 302.4 | 855.2 | 351.2 | - | - | - |
| c2d_ax0 | f64 | 235.2 | 235.4 | - | 545.7 | 238.2 | - | - | - |
| c3d_mid | f64 | 242.8 | 219.6 | - | 401.6 | 221.6 | - | - | - |
| bc_ax1 | f64 | 268.2 | 146.6 | - | 294.1 | 168.2 | - | - | - |
| small_ax1 | f64 | 20.7 | 16.8 | - | 43.9 | 18.9 | - | - | - |
| small_ax0 | f64 | 26.4 | 24.1 | - | 56.0 | 26.4 | - | - | - |
| small_full | f64 | 25.8 | 25.9 | - | 42.3 | 28.6 | - | - | - |
| c2d_full | f64 | 238.2 | 233.4 | - | 549.7 | 233.7 | - | - | - |
| c2d_ax1 | f32 | 113.2 | 64.7 | - | 364.8 | 75.0 | - | - | - |
| f2d_ax0 | f32 | 124.1 | 50.7 | - | 363.3 | 63.1 | - | - | - |
| perm3d_ax1 | f32 | 102.3 | 65.1 | - | 300.2 | 75.1 | - | - | - |
| gapped_ax02 | f32 | 452.2 | 176.2 | - | 620.0 | 218.0 | - | - | - |
| c2d_ax0 | f32 | 111.5 | 59.3 | - | 391.2 | 61.4 | - | - | - |
| c3d_mid | f32 | 89.2 | 46.0 | - | 283.5 | 47.1 | - | - | - |
| bc_ax1 | f32 | 202.3 | 68.0 | - | 243.2 | 76.2 | - | - | - |
| small_ax1 | f32 | 14.8 | 8.8 | - | 34.0 | 10.1 | - | - | - |
| small_ax0 | f32 | 21.3 | 16.9 | - | 49.1 | 17.7 | - | - | - |
| small_full | f32 | 19.1 | 19.2 | - | 36.7 | 21.0 | - | - | - |
| c2d_full | f32 | 115.0 | 73.0 | - | 390.6 | 88.9 | - | - | - |

- `sum`: fixing the map alone gives f64 DRAM −5–11% (c2d_ax1 248→235, c3d_mid 243→220, f2d 247→228), f32 DRAM −20–45% (c2d_ax1 113→65, c3d_mid 89→46, f2d 124→51), bc f32 −66% (202→68), gapped f32 −61% (452→176). `ref(const&)` ≈ `unroll` (within noise; c2d_ax1 f64 233.5 vs 235.0).
- gapped f64 697→306 shows the occupancy effect on a latency-bound general arm (unrolled map does not change the single-chain loop; the gain is 8× occupancy). The general arm still needs a 4-chain loop and/or segment vec4.
- `max`: the old 3-load macro was the dominant cost; NaN-safe helper 224–244 µs vs orig 480–856. `cmp`/`fmax` are 0–8% faster than helper (f64 c2d_ax1: helper 241.8, cmp 224.4, fmax 233.7, ref 236.8), i.e. helper is not free but small. f32: helper 75.0 vs sum 64.7 (+16%) at L32 scalar; the 3-load issue alone was 5.6×.

## 4. NaN-safe max: semantics and cost

Semantics test (`nantest.cpp`, exhaustive pairs over {+inf, −inf, 1, −1, 0.5, −0.5, +0, −0, +NaN, −NaN}): expected = NaN if either operand is NaN, else max (any ±0 accepted).

| fold | bad pairs (f64 / f32) | comment |
|---|---|---|
| `helper`: `(a!=a)?a:((b!=b)?b:fmax(a,b))` | 0/100, 0/100 | NaN-propagating both signs; ±0 follows `fmax` |
| `orcmp`: `(a>=b \|\| a!=a) ? a : b` | 0/100, 0/100 | NaN-propagating both signs; ties pick `a` |
| `plain`: `(a>b) ? a : b` | 16/100, 16/100 | loses NaN |
| `fmax` alone | 32/100, 32/100 | returns the non-NaN operand |

Timings (vec4 prototypes, `vecbench4.log`, µs; within-case order is sum, helper, orcmp, cmp, fmax):

| case / dtype | sum | max helper | max orcmp | max cmp | max fmax |
|---|---|---|---|---|---|
| c2d_ax1 f64 | 220.4 | 221.9 | 217.8 | 217.5 | 219.5 |
| c2d_ax1 f32 | 42.2 | 45.5 | 47.0 | 45.6 | 43.4 |
| f2d_ax0 f64 | 216.4 | 216.6 | 215.0 | – | – |
| perm3d f64 | 220.7 | 223.5 | 217.9 | – | – |
| c3d_mid f64 (out4) | 217.4 | 218.2 | 216.6 | – | – |
| gapped f64 | 236.0 | 242.2 | 226.3 | – | – |
| c2d_ax0 f64 (out4) | 225.8 | 230.5 | 223.1 | – | – |
| c2d_full f64 | 230.2 | 234.4 | 231.2 | – | – |
| small_ax1 f64 | 10.7 | 12.1 | 8.3 | – | – |
| small_full f64 | 20.9 | 23.6 | 17.4 | – | – |
| bc_full f64 | 104.5 | 127.3 | 82.6 | – | – |
| small_ax0 f32 (out4) | 21.8 | 23.8 | 24.4 | – | – |
| gapped f32 | 56.4 | 59.7 | 61.6 | – | – |

(Some rows run in order sum→helper→orcmp; clock ramp accounts for part of the apparent "orcmp faster than sum" on small cases; the f64 DRAM rows are stable.)

- **Cost answer**: helper is +1–7 µs (+0.5–3%) on f64 DRAM vs sum, +3.3 µs (+8%) on f32 DRAM, +10–20% on small/L3 cases; gapped f64 +4–6%. `orcmp` is ≈plain (`cmp`) on f64 and within 1–2 µs of helper on f32; `fmax` alone is fastest (43.4 f32 c2d_ax1) but not NaN-safe.
- **Recommendation**: switch max fold to `orcmp` (best NaN-safe cost) or keep helper; both are correct. Keep the NaN check — plain/fmax are both wrong on NaN. If signed-zero output matters, note helper/fmax vs orcmp tie behavior differs for `(+0, −0)`; for a max *value* output that is only a sign-of-zero observable. Same fold macro must be used in warp/block/combine stages.

## 5. Vectorization prototypes

Design: three modes on top of the existing keep map (all in `/tmp/reduce_probe/vec_kernels.inc`, instantiated by `vecgen.py` → `vecbench.hip`):
- **IN4** (`con_step==1` family): each lane loads 4 contiguous contracted elements per iteration; single-run fast path (`con_run == n_contract`) plus general segment loop (gapped, bc_full: `con_run < n_contract`, segment via `koff(seg, con_outer)`). Scalar 4-chain fallback for non-tile remainders / general arms.
- **OUT4** (keep-fastest-stride-1 family): each thread handles 4 adjacent outputs `j0=(blockIdx.x*(BLOCK/LANES)+grp)*4`; loads `vload4` at `a + kbase(j0) + m*step`. **Prototype uses UV=1; for f32 this is MLP-starved — see below.**
- **BCAST** (`con_step==0`, `con_run==n_contract`): load 4 adjacent outputs once, fold with `n_contract` (sum) or value-only (max), store directly; argmax index 0.
- Argmax versions use `Arg{value, index}`, strict `>` reduction, tie → smaller index, `ARG_NONE` sentinel → index `n_contract` when nothing was visited; BCAST stores index 0.
- Alignment/gating: input-vec4 needs `con_step==1`, `con_run % 4 == 0` (and tile `LANES*4` divides chunk/con_run for the fast loop), output base 16 B aligned; f64 `vload4` = 2×`double2` needs even element offsets, f32 needs 4-element offsets. OUT4 needs `keep` fastest stride == 1, `n_out % 4 == 0`, other keep strides and `con_step` multiples of the alignment unit. All 13 bench cases below satisfy these with the current keep maps (chunk rounded to tile); `step2_ax1` (`con_step=2`) and `step2_keep` (keep stride 2) are scalar-only. The planner should set a `vec` flag from these predicates and keep the scalar path as fallback (also for unaligned storage offsets / negative strides).

### 5a. Prototype best configs (probe)

`S` scalar, `I4` input-vec4, `I4U2` input-vec4 × 2-way unroll, `O4`/`O2U2`/`O4U2` output-vec4, `B4` broadcast, `rstsr_S` reference plan. f64 GB/s from log; f32 GB/s = log/2 (probe hardcoded f64 ideal bytes).

| case | op | f64 best (us; GB/s) | f64 2nd | f32 best (us; GB/s) | f32 2nd |
|---|---|---|---|---|---|
| c2d_ax1 | sum | I4_B256_L64_sp1 218.7; 614 | I4_B512_L64_sp1 219.2; 612 | I4_B512_L64_sp1 42.7; 1571 | I4_B256_L64_sp1 42.8; 1569 |
| c2d_ax1 | max | I4_B512_L16_sp1 213.2; 630 | I4_B256_L64_sp1 217.3; 618 | I4_B256_L64_sp1 43.6; 1541 | I4_B512_L64_sp1 44.0; 1524 |
| c2d_ax1 | argmax | I4_B256_L32_sp1 223.9; 599 | I4_B512_L32_sp1 224.0; 599 | I4_B256_L32_sp1 55.1; 1218 | I4_B512_L32_sp1 65.6; 1024 |
| perm3d_ax1 | sum | I4_B512_L64_sp1 219.1; 613 | I4_B256_L32_sp1 221.3; 606 | I4_B512_L64_sp1 44.6; 1504 | I4U2_B512_L32_sp1 48.4; 1387 |
| perm3d_ax1 | max | I4_B512_L64_sp1 217.3; 618 | I4_B512_L16_sp1 217.6; 617 | I4_B512_L64_sp1 45.4; 1478 | I4_B256_L32_sp1 49.0; 1370 |
| perm3d_ax1 | argmax | I4_B512_L32_sp1 222.1; 604 | I4_B256_L32_sp1 222.6; 603 | I4_B512_L32_sp1 54.7; 1228 | I4_B256_L32_sp1 54.8; 1225 |
| f2d_ax0 | sum | I4_B512_L64_sp1 214.9; 625 | I4U2_B512_L32_sp1 219.0; 613 | I4U2_B512_L32_sp1 38.4; 1748 | I4_B512_L64_sp1 39.0; 1723 |
| f2d_ax0 | max | I4_B512_L64_sp1 214.1; 627 | I4U2_B512_L32_sp1 215.8; 622 | I4U2_B512_L32_sp1 38.8; 1732 | I4_B512_L64_sp1 39.2; 1712 |
| f2d_ax0 | argmax | - | - | - | - |
| f2d_ax1 | sum | - | - | - | - |
| f2d_ax1 | max | - | - | - | - |
| f2d_ax1 | argmax | - | - | - | - |
| c2d_ax0 | sum | S_B256_L1_sp8 218.9; 613 | S_B512_L1_sp8 219.1; 613 | O2U2_B256_L1_sp8 41.7; 1609 | O4U2_B256_L1_sp16 43.1; 1559 |
| c2d_ax0 | max | S_B256_L1_sp8 218.0; 616 | S_B512_L1_sp8 218.1; 616 | O2U2_B256_L1_sp8 42.1; 1594 | O4U2_B256_L1_sp16 43.4; 1546 |
| c2d_ax0 | argmax | O4_B256_L1_sp8 221.9; 605 | O4_B256_L1_sp16 226.0; 594 | O4_B256_L1_sp16 50.4; 1332 | O4_B256_L1_sp8 70.5; 953 |
| c3d_mid | sum | rstsr_S_B256_L1_sp1 215.7; 627 | O4_B256_L1_sp1 215.7; 627 | O4U2_B512_L1_sp1 38.0; 1780 | O4U2_B256_L1_sp1 38.3; 1766 |
| c3d_mid | max | O4_B256_L1_sp1 215.3; 628 | O4_B512_L1_sp1 215.4; 628 | O4U2_B512_L1_sp1 38.4; 1761 | O4U2_B256_L1_sp1 38.5; 1756 |
| c3d_mid | argmax | O4_B256_L1_sp1 217.6; 622 | O4_B512_L1_sp1 217.6; 622 | O4_B512_L1_sp1 43.9; 1539 | O4_B256_L1_sp1 45.1; 1500 |
| gapped_ax02 | sum | I4_B256_L64_sp8 224.5; 598 | I4_B256_L32_sp8 226.3; 593 | I4_B256_L64_sp8 53.5; 1255 | I4_B512_L32_sp8 53.9; 1246 |
| gapped_ax02 | max | I4_B256_L64_sp8 222.1; 604 | I4U2_B256_L32_sp16 224.1; 599 | I4_B256_L64_sp8 55.5; 1208 | I4U2_B256_L32_sp16 55.9; 1200 |
| gapped_ax02 | argmax | - | - | - | - |
| small_ax1 | sum | I4U2_B256_L32_sp1 8.9; 940 | I4_B256_L32_sp1 9.0; 936 | I4U2_B256_L32_sp1 5.4; 782 | I4_B256_L32_sp1 5.5; 759 |
| small_ax1 | max | I4U2_B256_L32_sp1 7.6; 1101 | I4_B256_L32_sp1 7.9; 1061 | I4_B256_L32_sp1 5.5; 757 | I4_B512_L32_sp1 5.6; 751 |
| small_ax1 | argmax | I4_B256_L32_sp1 8.1; 1036 | I4_B512_L32_sp1 8.2; 1024 | I4_B256_L32_sp1 5.9; 713 | I4_B512_L32_sp1 6.0; 705 |
| small_ax0 | sum | S_B256_L1_sp16 14.7; 571 | O2U2_B256_L1_sp28 15.2; 553 | S_B256_L1_sp16 11.3; 373 | S_B256_L1_sp32 12.8; 328 |
| small_ax0 | max | S_B256_L1_sp16 12.7; 659 | O2U2_B256_L1_sp28 14.6; 577 | S_B256_L1_sp16 11.7; 359 | S_B256_L1_sp32 12.9; 325 |
| small_ax0 | argmax | - | - | - | - |
| small_full | sum | I4_B256_L256_sp56 11.1; 754 | I4_B512_L512_sp56 11.4; 738 | I4_B512_L512_sp56 8.0; 521 | I4_B256_L256_sp112 8.4; 499 |
| small_full | max | I4_B256_L256_sp56 10.8; 780 | I4_B512_L512_sp56 10.8; 776 | I4_B512_L512_sp56 8.3; 503 | I4_B512_L512_sp112 8.6; 491 |
| small_full | argmax | rstsr_S_B256_L256_sp512 16.4; 512 | - | rstsr_S_B256_L256_sp512 14.7; 285 | - |
| c2d_full | sum | I4_B256_L256_sp112 217.7; 617 | I4_B512_L512_sp112 217.8; 616 | I4U2_B512_L512_sp112 41.2; 1630 | I4_B512_L512_sp112 41.8; 1606 |
| c2d_full | max | I4_B256_L256_sp112 217.2; 618 | I4_B512_L512_sp112 217.2; 618 | I4_B512_L512_sp112 41.7; 1610 | I4U2_B512_L512_sp112 41.8; 1604 |
| c2d_full | argmax | rstsr_S_B256_L256_sp512 228.7; 587 | - | rstsr_S_B256_L256_sp512 85.2; 788 | - |
| bc_ax1 | sum | B4_B256_L1_sp1 23.5; 1428 | B4_B512_L1_sp1 24.4; 1372 | B4_B512_L1_sp1 12.7; 1318 | B4_B256_L1_sp1 12.8; 1306 |
| bc_ax1 | max | B4_B256_L1_sp1 22.4; 1497 | B4_B512_L1_sp1 22.9; 1467 | B4_B256_L1_sp1 12.7; 1320 | B4_B512_L1_sp1 12.7; 1319 |
| bc_ax1 | argmax | B4_B256_L1_sp1 28.1; 1196 | rstsr_S_B256_L1_sp1 48.0; 700 | B4_B256_L1_sp1 18.6; 902 | rstsr_S_B256_L1_sp1 46.5; 361 |

- f64 DRAM is bandwidth-bound at ~610–625 GB/s; the best configs (I4 L64 sp1, I4/L64 or O4) sit within 1–2% of each other — don't expect vec alone to beat ~610 GB/s f64.
- f32 cases are L3-resident (67 MB vs ≈64 MB L3) and reach 1.4–1.75 TB/s; **instruction/MLP-bound**, so vec4 and unrolling matter much more (e.g. c2d_ax1 f32 42.7 vs scalar ~57).
- bcast `bc_ax1` f64 23.5 µs (B4) vs current scalar 73.2; argmax 28.1 vs 42.5; f32 B4 12.7, argmax 18.6.
- small_ax0: scalar split16 best (f64 14.7, f32 11.3); output-vec gave only 16 blocks and was worse. small_full: I4 sp54–56 11.1 f64 / 8.0 f32; split ≥112 adds combine cost. c2d_full: I4 sp112 217.7 f64 / 41.2 f32.
- gapped: I4 segment L64 sp8 224.5 f64 / 53.5 f32; 4-chain general 232.7 (no vec) f64; current RSTSR single-chain general 250.5–275.9.

### 5b. vecbench: current plans + vec modes (GPU0, event-timed kernel+combine, µs)

`in4`/`out4`/`bcast` tags; `†` = f32 sum exceeded my strict 5e-4 rel tolerance vs double ref (max/argmax exact → indexing is right; f32 accumulation over 8.4 M elements; f64 sum verified). `in4_max_*` columns are fold variants. Plan geometry per case in §7 / `vecgen.py`.

| case | dtype | in4_sum | in4_max_helper | in4_max_orcmp | in4_max_cmp | in4_max_fmax | in4_argmax | out4_sum | out4_max_helper | out4_max_orcmp | out4_argmax | bcast_sum | bcast_max_helper | bcast_max_orcmp | bcast_argmax |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c2d_ax1 | f64 | 220.4 | 221.9 | 217.8 | 217.5 | 219.5 | 219.7 | - | - | - | - | - | - | - | - |
| perm3d_ax1 | f64 | 220.7 | 223.5 | 217.9 | - | - | 220.2 | - | - | - | - | - | - | - | - |
| f2d_ax0 | f64 | 216.4 | 216.6 | 215.0 | - | - | 215.9 | - | - | - | - | - | - | - | - |
| f2d_ax1 | f64 | - | - | - | - | - | - | 232.3 | 239.1 | 230.1 | 234.0 | - | - | - | - |
| c2d_ax0 | f64 | - | - | - | - | - | - | 225.8 | 230.5 | 223.1 | 227.1 | - | - | - | - |
| c3d_mid | f64 | - | - | - | - | - | - | 217.4 | 218.2 | 216.6 | 217.4 | - | - | - | - |
| gapped_ax02 | f64 | 236.0 | 242.2 | 226.3 | - | - | 236.0 | - | - | - | - | - | - | - | - |
| small_ax1 | f64 | 10.7 | 12.1 | 8.3 | - | - | 9.6 | - | - | - | - | - | - | - | - |
| small_ax0 | f64 | - | - | - | - | - | - | 30.1 | 34.0 | 28.1 | 38.0 | - | - | - | - |
| small_full | f64 | 20.9 | 23.6 | 17.4 | - | - | 22.2 | - | - | - | - | - | - | - | - |
| c2d_full | f64 | 230.2 | 234.4 | 231.2 | - | - | 236.7 | - | - | - | - | - | - | - | - |
| bc_ax1 | f64 | - | - | - | - | - | - | - | - | - | - | 36.2 | 23.0 | 23.0 | 14.2 |
| bc_full | f64 | 104.5 | 127.3 | 82.6 | - | - | 111.0 | - | - | - | - | - | - | - | - |
| c2d_ax1 | f32 | 42.2 | 45.5 | 47.0 | 45.6 | 43.4 | 64.3 | - | - | - | - | - | - | - | - |
| perm3d_ax1 | f32 | 44.2 | 46.9 | 47.9 | - | - | 64.2 | - | - | - | - | - | - | - | - |
| f2d_ax0 | f32 | 38.7 | 42.8 | 42.9 | - | - | 66.1 | - | - | - | - | - | - | - | - |
| f2d_ax1 | f32 | - | - | - | - | - | - | 77.0 | 85.5 | 87.7 | 127.0 | - | - | - | - |
| c2d_ax0 | f32 | - | - | - | - | - | - | 72.3 | 80.1 | 83.2 | 122.9 | - | - | - | - |
| c3d_mid | f32 | - | - | - | - | - | - | 48.2 | 50.6 | 53.0 | 68.3 | - | - | - | - |
| gapped_ax02 | f32 | 56.4 | 59.7 | 61.6 | - | - | 84.7 | - | - | - | - | - | - | - | - |
| small_ax1 | f32 | 5.9 | 6.2 | 6.4 | - | - | 8.5 | - | - | - | - | - | - | - | - |
| small_ax0 | f32 | - | - | - | - | - | - | 21.8 | 23.8 | 24.4 | 31.4 | - | - | - | - |
| small_full | f32 | 13.1 | 15.1 | 15.2 | - | - | 20.8 | - | - | - | - | - | - | - | - |
| c2d_full | f32 | 49.7 | 55.5 | 56.2 | - | - | 94.9 | - | - | - | - | - | - | - | - |
| bc_ax1 | f32 | - | - | - | - | - | - | - | - | - | - | 18.5 | 13.6 | 13.2 | 11.4 |
| bc_full | f32 | 43.6† | 57.6 | 57.5 | - | - | 88.1 | - | - | - | - | - | - | - | - |

Comparison with current RSTSR call-time on the same GPU0 long protocol (`cur_long_all.csv`, §6) — kernel+combine vs call-time, so small cases understate vec gains:

| case | current f64 sum/max/argmax µs | vec f64 best sum/max/argmax µs | current f32 sum/max/argmax µs | vec f32 best sum/max/argmax µs |
|---|---|---|---|---|
| c2d_ax1 | 232.9 / 233.5 / 233.9 | 220.4 / 217.8 / 219.7 | 52.1 / 54.8 / 78.0 | 42.2 / 43.4 (fmax) / 64.3 |
| perm3d_ax1 | 240.6 / 239.3 / 239.2 | 220.7 / 217.9 / 220.2 | 53.9 / 55.3 / 79.1 | 44.2 / 46.9 / 64.2 |
| f2d_ax0 | 231.2 / 231.6 / 232.1 | 216.4 / 215.0 / 215.9 | 49.3 / 52.5 / 76.1 | 38.7 / 42.8 / 66.1 |
| f2d_ax1 | 240.4 / 242.3 / 270.9 | 232.3 / 230.1 / 234.0 | 76.2 / 78.4 / 135.4 | 77.0 / 85.5 / 127.0 |
| c2d_ax0 | 232.7 / 233.8 / 242.7 | 225.8 / 223.1 / 227.1 | 69.3 / 71.1 / 99.7 | 72.3 / 80.1 / 122.9 |
| c3d_mid | 229.5 / 231.1 / 228.2 | 217.4 / 216.6 / 217.4 | 50.7 / 52.0 / 78.9 | 48.2 / 50.6 / 68.3 |
| gapped_ax02 | 275.9 / 286.8 / missing | 236.0 / 226.3 / 236.0 | 97.8 / 116.6 / missing | 56.4 / 59.7 / 84.7 |
| small_ax1 | 19.4 / 19.1 / 17.1 | 10.7 / 8.3 / 9.6 | 13.0 / 13.1 / 16.5 | 5.9 / 6.2 / 8.5 |
| small_ax0 | 28.4 / 36.8 / missing | out4 30.1 / 28.1 / 38.0 | 24.7 / 28.0 / missing | out4 21.8 / 23.8 / 31.4 |
| small_full | 69.7 / 72.2 / 76.0 | 20.9 / 17.4 / 22.2 | 62.3 / 64.1 / 74.5 | 13.1 / 15.1 / 20.8 |
| c2d_full | 267.5 / 267.8 / 273.9 | 230.2 / 231.2 / 236.7 | 96.8 / 99.7 / 148.6 | 49.7 / 55.5 / 94.9 |
| bc_ax1 | 73.2 / 74.6 / 42.5 | 36.2 / 23.0 / 14.2 | 27.6 / 32.6 / 42.1 | 18.5 / 13.2 / 11.4 |
| bc_full | 129.3 / 168.3 / missing | 104.5 / 82.6 / 111.0 | 92.6 / 107.5 / missing | 43.6† / 57.5 / 88.1 |

† f32 `bc_full` sum exceeded the strict tolerance (see table note). For f32 DRAM max use `fmax` (43.4) or helper (45.5) rather than orcmp (47.0); orcmp is best for f64.

- **IN4 gains are real and consistent**: f64 c2d_ax1/perm3d/f2d_ax0 −5–8%; f32 c2d_ax1/perm3d/f2d_ax0 −13–20% (42.2–44.2 µs); gapped f64 −14–21%, f32 −42–47% (56–60 µs vs 98–117); small_ax1 −35–55%; c2d_full kernel ~230 vs ~217 kernel-only (probe's sp112); small_full 20.9 vs probe 11.1 (my L256 stage2 + split64; probe used split54/56).
- **OUT4**: good for f64 c3d_mid (217.4 vs 229.5), f2d_ax1 (232.3 vs 240.4) and argmax f2d_ax1 (234.0 vs 270.9, −14%); f32 c3d_mid −5%, argmax f32 c3d_mid −13%, f2d_ax1 argmax −6%. But f32 c2d_ax0 out4 72.3 is worse than scalar 69.3, and f32 f2d_ax1 77.0 ≈ scalar; probe's `O2U2`/`O4U2` (UV=2) reached 41.7–43.1 for f32 c2d_ax0 and 38.0 for c3d_mid, so **OUT4 must be UV=2** (two contracted positions per iteration or two independent output groups per thread) — with UV=1 it is MLP-starved. For f64, `O2U2`/`O4U2`/`O4` all ≈219–220 on c2d_ax0; vec-out only buys argmax/instruction-bound cases in f64.
- **BCAST**: f64 sum noisy (36.2 in full run vs 23–24 in probe/22 max); max 23.0 vs current 74.6; argmax 14.2 vs 42.5; f32 max 13.2 vs 32.6, argmax 11.4 vs 42.1. Broadcast is already winning vs torch (`bc_ax1` ratios 0.17–0.42); BCAST makes it 2–3× better still.
- **Argmax**: f64 in4 219.7 (c2d_ax1), 220.2 (perm3d), 215.9 (f2d_ax0), gapped 236.0, small_ax1 9.6; f32 in4 64.3/64.2/66.1/84.7/8.5; out4 f64 c3d_mid 217.4, f2d_ax1 234.0; probe's argmax f32 c2d_ax1 I4 **L32** = 55.1 (vs my L64 64.3) → prefer L32 for f32 argmax; probe f64 c2d_ax1 I4 L32 223.9 vs my L64 219.7 (either).
- **General segment IN4** (gapped, bc_full): same loop handles `con_run < n_contract`; for `bc_full` the outer stride is 0 (broadcast across 4 segments) — a special `bcast_full` (read run once, ×n_segments / max once, argmax index in segment 0 and first segment) would be strictly better than the segment loop; current single-chain general gives bc_full f64 129.3 sum / 168.3 max / missing argmax → segment vec 104.5 / 82.6 / 111.0 (or ~66 for sum in a warmer single-case run; timing variance from L3 residency).
- **Headroom estimate after vec + geometry**: f64 sum/max DRAM all within 1.00–1.07× torch, gapped ~1.00–1.05 (plus 4-chain), perm3d ~0.98–1.02, f2d_ax1 ~0.98–1.02, argmax DRAM ~1.00–1.05; f32 c2d_ax1/perm3d/f2d_ax0/c3d_mid ~0.85–1.00, gapped ~0.95–1.05, f2d_ax1 ~1.0–1.1 with O2U2, c2d_ax0 ~0.85–0.95 with O2U2/sp16, argmax f32 c3d_mid/f2d_ax0 ~1.05–1.15, f32 argmax f2d_ax1 ~1.1–1.2, small_ax1 f32 ~1.3–1.4 (host-bound; kernel 5.9 + call overhead). small_ax0/scalar split16 kernel 11.3–14.7 → call-time ~15–20 (needs host/combine trim); small_full vs torch_item ~1.2–1.4; c2d_full vs torch_item ~1.0–1.05.

## 6. Current RSTSR vs torch (GPU0 long protocol, current binary)

`cur_long_all.csv` (RSTSR, GPU0, `--time 0.02 --warmup 8 --repeat 3`) vs `candidate_torch.csv` (torch, GPU1). `ratio` = RSTSR/torch. `torch_item` = torch full-reduction with sync-to-scalar.

| case | dtype | sum rstsr | sum torch(us) | ratio | max rstsr | max torch | ratio | argmax rstsr | argmax torch | ratio | torch_item (sum) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c2d_ax1 | f64 | 232.9 | 217.6 | 1.07 | 233.5 | 216.6 | 1.08 | 233.9 | 219.4 | 1.07 | - |
| c2d_ax1 | f32 | 52.1 | 56.0 | 0.93 | 54.8 | 59.0 | 0.93 | 78.0 | 92.9 | 0.84 | - |
| c2d_ax0 | f64 | 232.7 | 242.8 | 0.96 | 233.8 | 239.1 | 0.98 | 242.7 | 266.6 | 0.91 | - |
| c2d_ax0 | f32 | 69.3 | 76.0 | 0.91 | 71.1 | 75.2 | 0.95 | 99.7 | 139.8 | 0.71 | - |
| f2d_ax1 | f64 | 240.4 | 231.9 | 1.04 | 242.3 | 227.9 | 1.06 | 270.9 | 242.8 | 1.12 | - |
| f2d_ax1 | f32 | 76.2 | 55.5 | 1.37 | 78.4 | 53.5 | 1.46 | 135.4 | 70.7 | 1.92 | - |
| f2d_ax0 | f64 | 231.2 | 220.9 | 1.05 | 231.6 | 219.9 | 1.05 | 232.1 | 221.2 | 1.05 | - |
| f2d_ax0 | f32 | 49.3 | 42.2 | 1.17 | 52.5 | 43.3 | 1.21 | 76.1 | 49.4 | 1.54 | - |
| c3d_mid | f64 | 229.5 | 221.7 | 1.04 | 231.1 | 220.5 | 1.05 | 228.2 | 225.8 | 1.01 | - |
| c3d_mid | f32 | 50.7 | 45.8 | 1.11 | 52.0 | 44.0 | 1.18 | 78.9 | 54.2 | 1.46 | - |
| perm3d_ax1 | f64 | 240.6 | 217.2 | 1.11 | 239.3 | 216.3 | 1.11 | 239.2 | 218.9 | 1.09 | - |
| perm3d_ax1 | f32 | 53.9 | 56.9 | 0.95 | 55.3 | 59.5 | 0.93 | 79.1 | 93.7 | 0.85 | - |
| gapped_ax02 | f64 | 275.9 | 237.6 | 1.16 | 286.8 | 232.5 | 1.23 | nan | nan | nan | - |
| gapped_ax02 | f32 | 97.8 | 77.3 | 1.26 | 116.6 | 81.0 | 1.44 | nan | nan | nan | - |
| step2_ax1 | f64 | 248.8 | 225.0 | 1.11 | 251.1 | 223.9 | 1.12 | nan | 225.4 | nan | - |
| step2_ax1 | f32 | 54.8 | 48.2 | 1.14 | 58.2 | 48.2 | 1.21 | nan | 50.8 | nan | - |
| step2_keep | f64 | 127.5 | 112.7 | 1.13 | 130.5 | 111.7 | 1.17 | 127.4 | 114.4 | 1.11 | - |
| step2_keep | f32 | 36.4 | 37.1 | 0.98 | 37.9 | 34.8 | 1.09 | 53.3 | 51.3 | 1.04 | - |
| bc_ax1 | f64 | 73.2 | 254.5 | 0.29 | 74.6 | 176.5 | 0.42 | 42.5 | 213.2 | 0.20 | - |
| bc_ax1 | f32 | 27.6 | 157.9 | 0.17 | 32.6 | 174.7 | 0.19 | 42.1 | 213.4 | 0.20 | - |
| small_ax1 | f64 | 19.4 | 11.5 | 1.68 | 19.1 | 9.2 | 2.07 | 17.1 | 11.1 | 1.54 | - |
| small_ax1 | f32 | 13.0 | 6.5 | 2.01 | 13.1 | 7.0 | 1.88 | 16.5 | 9.4 | 1.76 | - |
| small_ax0 | f64 | 28.4 | 20.1 | 1.41 | 36.8 | 18.9 | 1.94 | nan | 34.7 | nan | - |
| small_ax0 | f32 | 24.7 | 19.2 | 1.29 | 28.0 | 19.0 | 1.47 | nan | 31.7 | nan | - |
| c2d_full | f64 | 267.5 | 226.8 | 1.18 | 267.8 | 223.1 | 1.20 | 273.9 | 231.3 | 1.18 | 257.8 |
| c2d_full | f32 | 96.8 | 55.4 | 1.75 | 99.7 | 58.8 | 1.70 | 148.6 | 69.5 | 2.14 | 87.0 |
| f2d_full | f64 | 267.7 | 226.6 | 1.18 | 283.3 | 222.6 | 1.27 | nan | 17255.9 | nan | 257.6 |
| f2d_full | f32 | 96.1 | 55.6 | 1.73 | 103.2 | 56.3 | 1.83 | nan | 7564.9 | nan | 87.9 |
| d1_full | f64 | 274.9 | 226.1 | 1.22 | 276.7 | 222.6 | 1.24 | 282.7 | 230.2 | 1.23 | 256.8 |
| d1_full | f32 | 95.7 | 55.8 | 1.71 | 102.5 | 59.2 | 1.73 | 149.3 | 70.2 | 2.13 | 87.6 |
| bc_full | f64 | 129.3 | 90.9 | 1.42 | 168.3 | 69.2 | 2.43 | nan | 197.8 | nan | 114.6 |
| bc_full | f32 | 92.6 | 68.0 | 1.36 | 107.5 | 69.2 | 1.55 | nan | 92.6 | nan | 90.1 |
| small_full | f64 | 69.7 | 16.1 | 4.33 | 72.2 | 15.1 | 4.77 | 76.0 | 18.3 | 4.16 | 39.2 |
| small_full | f32 | 62.3 | 12.9 | 4.83 | 64.1 | 13.3 | 4.84 | 74.5 | 16.9 | 4.40 | 38.0 |

- **Important caveat**: torch baseline in `candidate_torch.csv` was measured on **GPU1**; GPU0 torch is slower on contiguous DRAM: f64 c2d_ax1 232.2 (vs 217.6), c2d_full 246.0 (vs 226.8), bc_ax1 296.7 (vs 254.5), c3d_mid 224.3 (vs 221.7), perm3d 219.6 (vs 217.2), gapped 242.5 (vs 237.6), small_ax1 12.4 (vs 11.5), small_full 16.8 (vs 16.1), argmax c2d_ax1 219.0 (vs 219.4); f32 c2d_ax1 58.6 (vs 56.0), c3d_mid 46.6 (vs 45.8), perm3d 58.5 (vs 56.9), gapped 79.4 (vs 77.3), bc_ax1 160.6 (vs 157.9), small_ax1 6.8 (vs 6.5). Same-GPU0 ratios are therefore lower for f64 c2d_ax1 (1.005 vs 1.07), bc, etc. Lead-reported ratios (e.g. f64 c2d_ax1 1.19, f32 c2d_ax1 1.20) likely combine GPU1/clock state and a baseline from a different run; re-measure RSTSR+torch back-to-back on the benchmark GPU before optimizing to those targets.
- Full reductions include RSTSR's D2H/sync: `sum_c2d_full` f64 267.5 = kernel ~217 + ~50; vs `torch_item` 257.8 → **1.04×**; f32 96.8 vs 87.0 → 1.11×. `small_full` 69.7 vs torch_item 39.2 → 1.78×; kernel+combine itself is ~15–20 µs (probe 11.1). `d1_full` 274.9 vs torch 226.1 (async) / torch_item 256.8 (1.07×). So full reductions are not a kernel problem except small_full/argmax full (D2H + combine).
- `single` fast cases: `bc_ax1` and `bc_full`: bc_ax1 already 0.17–0.42× torch; bc_full is 1.36–2.43× and has clear room via segment-IN4 or broadcast-full. `f2d_ax1` f32 (1.37–1.46× sum/max, 1.92× argmax) and `c3d_mid`/`f2d_ax0` f32 argmax (1.46–1.54×) are the main f32 non-small gaps. `small_ax1` (1.68/2.01× sum, 2.07/1.88× max) and `small_ax0` (1.41/1.29× sum) are dominated by call-time overhead + kernel; vec4 brings the kernel down 35–55% (small_ax1) and split16 scalar is best for small_ax0.
- `step2_keep` (scalar-only, keep stride 2) is 1.13–1.17 f64 / 0.98–1.09 f32; `step2_ax1` 1.11–1.21 f64 / 1.14–1.21 f32; both cannot use IN4/OUT4 under the simple gates (possible 2-wide gather vec later).
- `gapped_ax02` is 1.16–1.23 f64 / 1.26–1.44 f32 and **missing argmax RSTSR row** (torch also missing; likely unsupported both sides).
- Missing RSTSR rows in the current bench: `argmax_bc_full`, `argmax_f2d_full` (torch 7.6 ms f32 / 17.3 ms f64 — torch gives up), `argmax_gapped_ax02`, `argmax_small_ax0`, `argmax_step2_ax1`. If these are planner refusals and the task requires no refusals, they are separate from the sum/max/vec work.

## 7. Planner geometry and gating rules (measured)

Current planner output for the main layouts (from `RSTSR_REDUCE_DEBUG=1`, longer plan lines truncated; `gx` = grid blocks, `gy` = split):

| layout | n_out | n_contract | con_run | con_step | keep | lanes | split | chunk | vec mode |
|---|---|---|---|---|---|---|---|---|---|
| c2d_ax1 | 2048 | 8192 | 8192 | 1 | [2048]@8192 | 64 | 1 | 8192 | IN4 (L64) |
| perm3d_ax1 | 2048 | 8192 | 8192 | 1 | [128,16]@[8192,1048576] | 64 | 1 | 8192 | IN4 (L64) |
| f2d_ax0 | 8192 | 2048 | 2048 | 1 | [8192]@2048 | 32 | 1 | 2048 | IN4 (L32/L64) |
| small_ax1 | 1024 | 1024 | 1024 | 1 | [1024]@1024 | 32 | 1 | 1024 | IN4 (L32) |
| gapped_ax02 | 128 | 131072 | 8192 | 1 | [128]@8192, outer [16]@1048576 | 64 | 8 | 16384 | IN4 segment |
| bc_full | 1 | 8388608 | 2097152 | 1 | none, outer [4]@0 | 256 | 512 | 16384 | IN4 segment / bcast-full |
| c2d_full / f2d_full / d1_full | 1 | 16777216 | 16777216 | 1 | none | 256 | 128 | 131072 | IN4 (L256) |
| small_full | 1 | 1048576 | 1048576 | 1 | none | 256 | 64 | 16384 | IN4 (L256) |
| c2d_ax0 | 8192 | 2048 | 2048 | 8192 | [8192]@1 | 1 | 8 | 256 | OUT4 / scalar |
| f2d_ax1 | 2048 | 8192 | 8192 | 2048 | [2048]@1 | 1 | 32 | 256 | OUT4 / scalar |
| c3d_mid | 131072 | 128 | 128 | 8192 | [8192,16]@[1,1048576] | 1 | 1 | 128 | OUT4 |
| small_ax0 | 1024 | 1024 | 1024 | 1024 | [1024]@1 | 1 | 16 | 64 | OUT4 / scalar (scalar sp16 best) |
| bc_ax1 | 2097152 | 4 | 4 | 0 | [1024,2048]@[1,1024] | 1 | 1 | 4 | BCAST |
| step2_ax1 | 2048 | 4096 | 4096 | 2 | [2048]@8192 | 32 | 1 | 4096 | scalar (con_step=2) |
| step2_keep | 1024 | 8192 | 8192 | 1 | [1024]@2 | 64 | 1 | 8192 | scalar (keep stride 2) |

Rules worth keeping/adopting:

1. **Block 256**. 512 was ≈equal or worse in probe (e.g. c2d_ax1 f64 218.9 B256 vs 219.2 B512; small_ax0 no gain).
2. **lanes**: 1 when keep-fastest can be vectorized per thread (`keep.stride_min == 1`, `con_step != 1`); 32 for small/L3 resident cases (`small_ax1`) and f32 argmax; 64 for DRAM `con_step == 1` cases (c2d_ax1, perm3d, f2d_ax0, gapped); 256 for n_out=1 full. Note f2d_ax0 with IN4 L32 (1024 blocks) vs L64 (2048 blocks): f64 222.0 vs 217.9, f32 41.6 vs 38.7 → lanes 64 still better; keep `contracted_lanes` rule (raise to 64 when n_contract ≥ 8192 and n_out ≤ 2048) and add f2d-like cases (n_out large, n_contract 2048) if you want the last 2–4%.
3. **split** (target grid): DRAM `con_step==1` lanes 32/64 → split 1 (grid 256–2048 blocks is ≥ 1 wave; splitting adds combine + chunk alignment pain); lanes=1 DRAM (c2d_ax0, f2d_ax1, c3d_mid): c2d_ax0 split 8 (256 blocks; probe sp16 44.4 vs sp8 48.0 f32 — slight edge for sp16, both fine), f2d_ax1 split 32 (64 blocks; probe none; more split may help O2U2? test), c3d_mid split 1 (512 blocks); L3/small: small_ax1 split 1; small_ax0 split 16 (not 128: combine 25 µs); small_full split 56–64 (not 512); gapped split 8; bc_full split 512 or broadcast-full.
4. **chunk rounding**: `chunk = align_up(ceil(n_contract/split), tile)` with tile = lanes×4 (vec) and con_run / n_contract divisibility; re-derive `split = ceil(n_contract/chunk)`. For OUT4 tile is irrelevant to chunk but keep `n_out % 4 == 0`; for `c2d_full`/`d1_full` sp112 chunk 150528 (probe best) vs current sp128 chunk 131072 (my vec 230 vs probe 217.7): **test split 112/chunk 150528 with vec**; both are tile-aligned. For gapped, chunk must divide con_run (8192) so chunk=16384 = 2 con_runs; segment boundaries align.
5. **vec gating** (planner computes `vec_kind` per call; kernel keeps scalar fallback):
   - IN4: `con_step == 1`; `n_contract % 4 == 0`; chunk % (lanes*4) == 0; `con_run % 4 == 0`; `base % A == 0` where A = 4 for f32, 2 for f64 (16 B); for general segments also `con_run % (lanes*4) == 0` and chunk % (lanes*4) == 0 (covers gapped/bc_full). Reject if any keep stride can produce unaligned base (or check per-block `base % A` and dispatch scalar in-kernel).
   - OUT4: `keep` fastest stride == 1 and `keep.shape[fast] % 4 == 0`; `n_out % 4 == 0`; other keep strides and `con_step` multiple of A; `con_run` no tile constraint (scalar 4-chain per output is fine, but UV=2 recommended: loop m in steps of 2 with two vload4 groups); grid = `ceil(n_out/(4*(BLOCK/LANES)))` = n_out/1024 blocks per split.
   - BCAST: `con_step == 0` and `n_contract % con_run == 0` and `con_run == n_contract` (bc_ax1); same alignment as OUT4; argmax index = 0; sum multiplies by n_contract.
   - Full `n_out=1`: IN4 with lanes=256; for `bc_full` either IN4 segment or broadcast-full (`outer stride 0` → read run once).
6. **Small n_out split/combine**: combine is thread-per-output: cost ≈ split × n_out memory traffic + launch. Cap split so `split * n_out <= ~1M` elements (small_ax0 split16 → 16K partials works; split128 → 131K partials and 25 µs combine). For n_out=1, combine is a serial loop over split → keep split ≤ 112; prefer reducing per-block work over huge split.
7. **Ordering/occupancy**: with LDS=0, 8 blocks/CU; target ≥ 224 blocks for a full wave (28 CUs × 8). For DRAM `con_step==1` lanes 64: grid = n_out/4 → c2d_ax1/perm3d 512 blocks (2.3 waves), f2d_ax0 2048 blocks; good. For lanes=1: grid = n_out/256 × split; c2d_ax0 32×8=256 (1.1 waves) → sp16 gives 512 (2.3 waves, probe slightly faster); f2d_ax1 8×32=256; c3d_mid 512. small_ax1 1024/8=128 (0.57 wave) → split1 is fine latency-wise (probe: split1 8.97 vs split2 9.6 f64; split4 worse).
8. **argmax lanes**: f32 argmax prefers L32 (probe c2d_ax1 55.1 L32 vs 65.6 L64; perm3d 54.8 L32); f64 L32/L64 both ~222–224. Consider `lanes=32` when op==argmax and dtype==f32, or just cap argmax lanes at 32/64.
9. **General arm 4-chain**: lead's 4-chain general arm is needed regardless of vec (for step2_ax1, step2_keep, and as scalar fallback for segments); probe's 4-chain general on gapped f64 with split8 = 232.7 (vs single-chain 250.5–275.9) — worth keeping.

## 8. Kernel patterns (reference implementation)

Full prototype source: `/tmp/reduce_probe/vec_kernels.inc` (templates: `KM<W>`, unrolled `koff`/`kbase`, `vload4`/`vstore4`, `Ops<OP,MAXOP,T>`, `ukernel<T,W,LANES,MODE,OP,MAXOP>`, `Arg<T>`, `akernel<T,W,LANES,MODE>`, `comb`/`acombine`); concrete instances and geometry in `/tmp/reduce_probe/vecgen.py` → `vecbench.hip`; A/B RSTSR-style kernels in `/tmp/reduce_probe/variant_gen.py` → `rs_kernels/`; earlier probe in `/tmp/reduce_probe/probe.hip`.

Key patterns (adapted to RSTSR's unrolled keep map):

```cpp
// 1) keep map: compile-time width + constant indices (LDS -> 0)
template<int W> __device__ __forceinline__ long long koff(u64 j, const KM<W>& m) {
    long long o = 0;
    #pragma unroll
    for (int i = 0; i < W; ++i) if ((u64)i < m.ndim) o += (long long)((j / m.shape[i]) % m.shape[i]) * m.stride[i];
    return o;
}
template<int W> __device__ __forceinline__ long long kbase(u64 j, const KM<W>& k, u64 lanes) {
    if (k.ndim == 0) return 0;
    if (k.ndim == 1) return (long long)j * k.stride[0];
    const u64 sh = ...; // keep fastest axis unit: shift by unit_run (same as current)
    return koff<W>(j, k);
}

// 2) input-vec4 fast path (con_step==1, single run)
if (j < n_out) {
    const T* ap = a + kbase(j, keep, lanes);           // 16B-aligned by plan
    if (con_run == n_contract) {                       // pre-cond: start,end already tile-aligned or tail handled
        for (u64 m = start + lane * 4; m + 3 < end; m += (u64)lanes * 4) {
            T v[4]; vload4(ap + m, v);
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = fold(acc[i], v[i]);
        }
        // scalar tail for m < end (rare; chunk rounded to tile avoids it)
    } else if (con_run >= (u64)lanes) {                // segment loop: gapped / bc_full
        u64 m = start, seg = m / con_run;
        while (m < end) {
            const u64 seg_start = seg * con_run, seg_end = seg_start + con_run;
            const u64 stop = end < seg_end ? end : seg_end;
            const T* sp = ap + koff<W>(seg, con_outer); // gapped: seg*1048576; bc_full: seg*0
            for (u64 t = m - seg_start; t < stop - seg_start; t += (u64)lanes * 4) {
                T v[4]; vload4(sp + t + lane * 4, v);
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[i] = fold(acc[i], v[i]);
            }
            m = stop; seg = m / con_run;
        }
    } else { /* scalar 4-chain fallback */ }
}
// Then: fold acc[0..3] -> warp shfl reduce -> LDS stage (LANES>32) -> c[j] or partial[cta*n_out+j]
// For split==1 store c[j]; else partial[cta*n_out+j]; combine kernel sums/maxes over split.

// 3) broadcast (con_step==0, con_run==n_contract): out4 per thread, load once
if (j0 < n_out) { T v[4]; vload4(a + kbase(j0, keep, 1), v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = Ops<OP>::comb(v[i], v[i]); // sum: v[i]*n_contract; max: v[i]
    vstore4(c + j0, out); } // argmax: store index 0

// 4) output-vec4 (keep fastest stride==1): UV=2 for f32 MLP
for (u64 m = start; m < end; m += 2) {                  // two contracted positions per iteration
    T va[4], vb[4];
    vload4(a + base + m * step, va);
    if (m + 1 < end) vload4(a + base + (m + 1) * step, vb);
    #pragma unroll
    for (int i = 0; i < 4; ++i) { acc[i] = fold(acc[i], va[i]); if (m + 1 < end) acc[i] = fold(acc[i], vb[i]); }
}
// store 4 outputs at c + j0; argmax keeps 4 (value,index) pairs, tie -> smaller m

// 5) NaN-safe max fold (use in kernel, warp, block, combine)
//    orcmp:   (a >= b || a != a) ? a : b        (0/100 NaN errors; ~plain cost f64)
//    helper:  (a != a) ? a : ((b != b) ? b : fmax(a, b))  (0/100; current)
//    never:   (a > b) ? a : b   or bare fmax    (16/100, 32/100 NaN errors)
```

Notes:
- The prototype IN4 loads f64 as 2×`double2` at `p` and `p+2`; lanes stride 4 elements (32 B), so each `double2` instruction is 16 B/lane at 32 B stride (50% sector utilization per instruction, second hit in L1). For DRAM f64 this measured ≈equal to probe's I4 (both do the same); for L3-bound f64 (small cases/out4) a `double2` (VEC=2, 16 B/lane contiguous) with UV=2 is a cleaner pattern worth trying: `I2U2` in probe is within 1–2% of I4 on c2d_ax1 f64 (222.1 vs 218.7). For f32, `float4` is 16 B/lane contiguous — optimal.
- Combine kernels are unchanged; vectorizing combine rarely matters (combine < 3 µs for split ≤ 64, n_out ≤ 2048; combine is the dominant cost only when split×n_out is large, e.g. small_full split512 → 56 µs, small_ax0 split128 → 25 µs). Cap split for small n_out as in §7.6.
- For argmax, keep `Arg<T>` (value+index u64) and strict `>` with tie → smaller index in every stage (warp/block/combine); `ARG_NONE` sentinel → `n_contract` when the segment is empty (empty axes). Define NaN behavior explicitly: with strict `>`, NaN never beats a value; if all elements are NaN, first element is not selected unless initialization handles it — currently prototype returns `n_contract`; verify against the reference/oracle (NumPy returns the first NaN index) before shipping.
- For full reductions, don't optimize kernel further before the D2H/sync path: kernel ~217 µs (f64 c2d_full) vs torch kernel; RSTSR call 267.5 vs torch async 226.8 / `torch_item` 257.8. If the benchmark accepts async scalar tensor, `torch` row (226.8) is the fair target; check how `sum_all_f` returns (device scalar vs host) — small_full gap is dominated by sync (~40–50 µs).

## 9. Caveats and untested

- **Dtypes**: only f64/f32 measured. f16/bf16 need 8 B/lane vector loads (`half4`/`uint4`), different alignment units, and accumulator precision policy (sum in f32?); complex types support sum (no max/argmax) and cannot use the same vload4 pattern (`complex<double>` = 32 B → 4 elements = 128 B/lane → use 2 elements/lane or double2×2); i32/i64 (count/sum) untested.
- **Layouts**: all 17 bench layouts covered for sum/max/argmax except the missing argmax rows; arbitrary stride-0/1 combinations, negative strides, non-contiguous keeps, storage offsets not 16 B aligned, and zero-size axes should use the scalar fallback; at minimum, the planner `vec_ok` predicate must check all predicates in §7.5 or the kernel must check base alignment per block and fall back. My prototypes assume aligned bases and `n_out % 4 == 0` (true for all bench cases).
- **NaN/inf semantics**: see §4; argmax NaN/tie behavior needs explicit definition + tests; empty-axis argmax currently `n_contract` sentinel.
- **Bench methodology**: (a) torch baseline is GPU1 (`candidate_torch.csv`), GPU0 is 4–17% slower on contiguous DRAM; (b) GPU0 clocks ramp: long vs short protocol 10–18% (f64) / 30–50% (small); (c) small-case timings include host + combine, my kernel-only numbers exclude them; (d) L3 residency: f32 67 MB ≈ 64 MB L3 means f32 absolute numbers are cache-state sensitive; f64 134 MB is DRAM; (e) full reductions: async tensor vs `.item()` differ by 25–50 µs; compare with `torch_item`.
- **Prototype limitations**: `vecbench` uses fixed geometry (no split tuning); `out4` UV=1; `small_full`/`c2d_full` L256 use split64/128 (probe best 54/112); no 2-element vec for f64; no `bcast_full` special case; `bc_full` f32 sum exceeded my strict tolerance (see †); no complex/f16; no negative-stride tests; correctness verified against a double-precision CPU reference on pseudo-random data in [−0.5, 0.5) (sum relerr ≤2e-2 f32 / ~1e-13 f64; max exact; argmax index exact).
- **Untested by me**: `mean`, `var`, `count_nonzero` kernels (mean/var reuse the sum path; count_nonzero is separate), `reduce_pair` / vecdot (task-2 work), and RSTSR host-side allocation/planning overhead.

## 10. Artifacts

All under `/tmp/reduce_probe/` (scratch; not tracked):
- `probe`, `probe.hip`, `f64_value2.log`, `f32_value.log` — prototype sweep (value+argmax).
- `rsbench`, `rsbench3.log`, `rsbench.log`, `rsbench2.log`, `variant_gen.py`, `rs_kernels/` (46 kernels, `specs.json`, `.cu/.o/.s`), `rsgen_main.py` — RSTSR-source A/B.
- `vecgen.py`, `vecbench.hip`, `vecbench4.log`, `vecbench3.log`, `vecbench2.log`, `vecbench.log`, `vec_kernels.inc`, `vecbench.s` — vectorized prototypes + metadata; `vecgen_dbg.py`/`vecbench_dbg.*` for bc_full debug.
- `kcache/` (pre-fix ELFs), `kcache_cur/` (current ELFs; all LDS=0), `msgpack_min.py`.
- `cur_long_all.csv` (current RSTSR all cases, long, GPU0), `cur_long.csv` (selected), `cur_all.csv`/`cur_all.log` (short + plan debug), `torch_gpu0.py`.
- `nantest.cpp` — NaN-fold semantics test; `tables/` — markdown tables used here.
- Reproduce: `HIP_VISIBLE_DEVICES=0 ./probe f64 preflight`; `./vecbench` (rebuild via `python3 vecgen.py && hipcc -O3 -std=c++17 --offload-arch=gfx1201 vecbench.hip -o vecbench`); RSTSR bench: `HIP_VISIBLE_DEVICES=0 RSTSR_HIP_CACHE_DIR=/tmp/reduce_probe/kcache_cur RSTSR_REDUCE_DEBUG=1 LD_LIBRARY_PATH=/opt/rocm/lib /tmp/reduce-vecdot-bench-target-candidate-lead/release/rstsr-bench --section reduction --cases-dir <TASK>/cases --dtype f64,f32 --device 0 --time 0.02 --warmup 8 --repeat 3 --trials 1`.

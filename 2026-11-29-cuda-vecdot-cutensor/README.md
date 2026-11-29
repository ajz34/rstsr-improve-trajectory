# 2026-11-29 — cuTENSOR as a `vecdot` backend: which cases it serves well

Micro-benchmark on the CUDA backend; no rstsr changes. The question is where a cuTENSOR-backed
`vecdot` path is worth it and where the existing hand reduce kernel
(`crates-device/rstsr-cuda/src/kernels/reduce_plan.rs`) already does the job. Efficiency is
**effective bandwidth on ideal bytes** (the bytes that must move for the operation), not FLOP/s.

**Answer.** For the layouts the hand kernel accepts, both implementations reach the card's DRAM
roof (≈350 GB/s read-2, f64; 336–350 GB/s f32) once the working set exceeds L2; below L2 the hand
kernel is 2.2× (f64) to 3.7× (f32) faster than the cuTENSOR plan. cuTENSOR is the only path that
serves at speed (a) the `b`-stored-`(i,p)` layout `pi,ip->p` natively — the hand kernel refuses,
and the materialize workaround costs 1.5× traffic and lands at 0.59×; (b) the broadcast 3-D forms;
and (c) 1-D dots / full reductions, where the hand kernel's output-tied grid launches a single
block and collapses to 24 GB/s (14–26× slower). A vecdot dispatch should keep the hand kernel for
accepted layouts with `n_out >= 32` and hand everything else to cuTENSOR.

## Cases

All row-major. `p` is the output ("row") extent, `i` the contracted ("inner") extent, `t = 10`.

| id | expression | op | ideal bytes | hand vecdot |
|---|---|---|---|---|
| c1 | `pi,pi->p` | contract last axis, 2-D | `2pi + p` | accepted, contraction unit-stride |
| c3 | `pi,pi->i` | contract first axis | `2pi + i` | accepted, output unit-stride |
| c4 | `pi,ip->p`, b stored `(i,p)` | transposed-b | `2pi + p` | **refused** (no unit-stride run) |
| c4v | `pi,ip->p`, b stored `(p,i)`, viewed `.t()` | same math as c4 | `2pi + p` | accepted |
| c2 | `pi,tpi->p` | broadcast + sum over `t` (not a vecdot) | `pi + 10pi + p` | no entry |
| c2b | `pi,tpi->tp` | broadcast vecdot | `pi + 10pi + 10p` | no entry (classifier rejects) |
| dot1d | `i,i->` | 1-D vecdot | `2i + 1` | accepted, one block |
| full | `pi,pi->` | full reduction | `2pi + 1` | accepted, one block |
| c1x | `pi,pi->p`, `p = 1…64` at `n = 16 Mi` | `n_out` sweep | `2n + p` | accepted |

The hand classifier requires the contracted pair **or** the output pair to be unit-stride in both
operands; `lanes`/`outputs_per_block` are then chosen to target 8 blocks of 256 threads, with
`lanes` capped at 256. That cap is what turns `n_out = 1` into a single-block launch.

## Environment

- rstsr `261021/cuda` at `695f749` (clean tree), workspace `/scratch/rstsr_pack/rstsr`.
- NVIDIA GeForce RTX 5070 Laptop, 8 GiB, sm_120, 36 SMs, 32 MiB L2; driver 595.99.02, CUDA
  13.2.78; libcutensor 2.7.0 (`nvidia-cutensor` pip wheel) via
  `LD_LIBRARY_PATH=…/2026-11-27-cuda-einsum-cutensor/probe/lib`.
- Under load: SM 2737 MHz, memory 12001 MHz, 107 W of 115 W, 61–63 °C; no throttle observed.
- Build: `--release`, `-C target-cpu=native -C llvm-args=-fp-contract=fast`.

## Method

`bench/` is a standalone Rust binary (no criterion; same harness pattern as the sibling
experiments): 4–8 warm-up calls, 20 ms budget per measurement, 3 repeats, median; 3 trials in one
process; `dev.synchronize()` around each repeat. Effective GB/s = ideal bytes / median time.

Per cell the binary measures:

- `einsum` / `einsum_with_output` — the public engine path (plan cache, allocation, workspace);
- `plan` — held plan: descriptors + operation + `Plan` built once, `contract` per call (the
  cuTENSOR floor);
- `vecdot` / `vecdot_from` — hand kernel; for c4 also `vecdot_copy`, a workaround that
  materializes `b^T` contiguous and then calls vecdot.

Measured plan build: 0.051–0.086 ms. Cold per-shape `einsum`: 0.09–1.25 ms; the first einsum in
a process is 6–10 ms (cuTENSOR lazy init).

Roofs on the same card and harness: dot1d f64 8 Mi 347 GB/s, 16 Mi 350; f32 8 Mi 336, 16 Mi 349;
triad (2R1W) 2048² f64 338, f32 391. The f32 4 Mi dot is L2-resident (1180 GB/s) and is not a
roof. All efficiencies below use these measured roofs, not the nominal figure of the SKU.

## Results

### 1. DRAM-bound (`p = i = 2048`; f64 working set 67 MB, f32 33.5 MB)

| case | f64 plan | f64 hand | ratio | f32 plan | f32 hand | ratio |
|---|---|---|---|---|---|---|
| c1 | 352 | **356** | 1.01 | 626 | 828 | 1.32* |
| c3 | 200 | 201 | 1.00 | 145 | **242** | 1.67 |
| c4 | **327** | 193 (copy) | 0.59 | **266** | 181 (copy) | 0.68 |
| c4v | 348 | **356** | 1.02 | 605 | 827 | 1.37* |
| c2 | 352 | — | — | 348 | — | — |
| c2b | 352 | — | — | 353 | — | — |

`*` The f32 working set (33.5 MB) sits at the L2 boundary, so those cells already enjoy cache
hits; the f64 67 MB cells are the true DRAM comparison.

- c1/c4v: the hand kernel is at the roof (356 vs 352); no reason to route them to cuTENSOR.
- c3: both are stuck at 200 GB/s f64 — layout-limited, see §4; in f32 the hand kernel wins 1.67×.
- c4: the native plan wins 1.7× / 1.5× over the copy workaround (see §5).
- c2/c2b are cuTENSOR-only and at the roof (352–353).

### 2. Cache-resident and small sizes

`p = i = 1024` (16 MB f64 / 8 MB f32; both operands stay in L2 across calls):

| case | f64 plan | f64 hand | ratio | f32 plan | f32 hand | ratio |
|---|---|---|---|---|---|---|
| c1 | 605 | **1344** | 2.22 | 427 | **1573** | 3.68 |
| c3 | 281 | **375** | 1.34 | 144 | 156 | 1.08 |
| c4 | 469 | 472 (copy) | 1.01 | 253 | **359 (copy)** | 1.42 |
| c4v | 609 | **1325** | 2.18 | 423 | **1551** | 3.67 |

The hand kernel's lead is real but only in this cache-resident regime. At `p = i = 256` (1 MB
f64) everything is front-end bound, and the ranking reverses: 3.89 µs held plan vs 4.32 µs
`vecdot_from` for c1 f64 (8.05 µs through `einsum`, 7.20 through `einsum_with_output`); the f32
numbers in the same order are 3.86 / 4.04 / 8.05 / 7.18. So the engine front-end costs ≈3.3 µs and the output allocation
≈0.9 µs over a held plan; at this size that doubles the best time. By 2048² the front-end is
invisible (`einsum` 0.191 ms = `plan` 0.191 ms).

### 3. The 1-D dot and the `n_out` cliff

The canonical array-API 1-D vecdot is the hand kernel's worst case:

| n | f64 plan | f64 hand | f32 plan | f32 hand |
|---|---|---|---|---|
| 65 536 | 108 | 48 | 64 | 51 |
| 262 144 | 425 | 50 | 256 | 55 |
| 1 Mi | 774 | 50 | 827 | 56 |
| 4 Mi | 345 | 24 | 1180 | 45 |
| 8 Mi | 347 | **24** | 336 | **25** |
| 16 Mi | 350 | **24** | 349 | **25** |

At DRAM sizes cuTENSOR is 14× faster (347 vs 24). The full 2-D reduction `pi,pi->` behaves the
same: 338 vs 24 GB/s f64 (0.198 vs 2.815 ms), and 1195 vs 46 GB/s f32 (26×).

The cause is the output-tied grid. Holding `n = 16 Mi` elements and varying only `n_out`:

| n_out | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| f64 plan | 349 | 348 | 351 | 357 | 352 | 353 | 351 |
| f64 hand | 24 | 48 | 93 | 183 | 307 | 352 | 356 |
| f32 hand | 25 | 50 | 100 | 187 | 318 | 359 | 356 |

![vecdot bandwidth and the n_out cliff](results/vecdot-bw.png)

For `n_out ≤ 8` the grid is `n_out` blocks and the rate is ≈24 GB/s per block; at 16–32 the same
8 blocks go faster as `outputs_per_block` rises (128 → 64 lanes per output), and the rate
saturates at `n_out ≥ 32`. cuTENSOR is flat at 349–357. The
`n_out = 64` cell also shows that 8 blocks *can* saturate DRAM for this access pattern: 356 GB/s
with 262 144-long unit-stride rows, because the per-warp stream prefetches (~45 GB/s per SM).
The strided c3 shape is the counter-example (§4).

### 4. The strided c3 layout

At 2048² both implementations sit at 200 GB/s f64 (hand 201, plan 200) — 0.57 of the roof. The
contraction is the row axis, so each thread walks a column with stride `i·8` B; a warp's 32 lanes
read 256 contiguous bytes per iteration, and with 8 blocks × 8 warps there are only ~32 KB of
loads in flight versus a bandwidth-delay product of ~100–200 KB. The kernel is latency-bound, not
bandwidth-bound. In f32 the hand kernel hides it better (242 vs 145, 1.67×). Reaching the roof
would need a split contraction (two-pass or atomics); neither implementation does it. If
`pi,pi->i` must be fast, that is the one case where a new kernel buys something.

### 5. Refused layouts and the copy workaround

c4 (`a: (p,i)`, `b: (i,p)`) is refused for all 16 shapes × 2 dtypes:

```
cuda reduce: no unit-stride run on either the contracted or the output axis
(steps 1/2048 in, 2048/1 out)
```

Neither the contracted pair (`a` step 1, `b` step `p`) nor the output pair (`a` step `i`, `b`
step 1) is unit-stride in both operands. c4v is the same arithmetic with `b` stored `(p,i)` and
viewed transposed (strides `(1, i)`), which the classifier accepts and runs at 356 GB/s.

The workaround (per call: copy `b^T` into a contiguous `(p,i)`, then vecdot) measures 193 GB/s
on ideal bytes at 2048² f64 (0.59× of native) because it moves 1.5× the ideal traffic; its raw
streaming rate is ≈290 GB/s, itself below the 347 roof (the transpose-copy is not a pure triad,
and the dot then re-reads both operands). At 1024² the copy is L2-resident and matches cuTENSOR
(472 vs 469 f64; 359 vs 253 f32). For `pi,ip->p` with `b` stored `(i,p)`, dispatch to cuTENSOR
(or add a fused transposed-b kernel); do not materialize.

### 6. Broadcast forms

c2b is a legitimate broadcast vecdot (`pi,tpi->tp`), but the hand classifier rejects it (the
output part of `b` is not a row-major run in shape order). c2 additionally sums over `t`, so it
is not a vecdot expression at all. Both are cuTENSOR-only here and at the roof at 2048²
(352–353 f64, 348–353 f32). One anomaly: c2b f32 at `i = 1024` measures 246 vs 346 for c2,
consistent with the plan re-reading the shared `a` once per `t` (10 × 4 MB), so the ideal-byte
rate drops ~30%; the largest cell returns to 353. That is plan blocking, not a hardware limit.

### 7. Accuracy and stability

Every timed cell was validated against host references (3 777 of 3 873 rows; the remaining 96 are
the c4 refusals): max normalized error 2.6e-4 (f64) and 3.8e-3 (f32, the 16 Mi-element dot with
f32 accumulation). Per-cell spread across 3 trials (max/min − 1): 1.5–2.1 % for the timed
implementations, 11–18 % for `plan_build` (a 50–90 µs host-side measurement). The memory clock
stayed at 12001 MHz.

## What vecdot should do well

| situation | route | evidence |
|---|---|---|
| accepted layout, `n_out ≥ 32` | hand kernel | 352–356 GB/s, ties cuTENSOR at DRAM; 2.2–3.7× faster when L2-resident |
| accepted layout, `n_out < 32` | cuTENSOR | 1.95× at 8, 3.8× at 4, 7.3× at 2, 14.7× at 1 |
| 1-D dot / full reduction | cuTENSOR | 347 vs 24 GB/s; 26× for the f32 full reduction |
| refused layout (`pi,ip->p` with b `(i,p)`) | cuTENSOR | 327 vs 193 GB/s (copy workaround) |
| broadcast forms (`pi,tpi->tp`) | cuTENSOR | only path; 353 GB/s |
| `pi,pi->i` (c3) | either; hand for f32 | 200 both f64; 242 vs 145 f32 |

Two implementation notes for a cuTENSOR-backed vecdot:

- Cache descriptors + plan per (shape, dtype, layout); the engine's one-shot front-end costs
  3.3 µs + 0.9 µs allocation over a held plan. At ≤ 1 MiB that doubles the runtime; at ≥ 1 MiB
  it disappears. The first call per shape costs 0.09–1.25 ms (0.05–0.08 ms of it is the plan).
- The hand kernel's L2 lead is a cache-resident phenomenon. For data arriving from DRAM both are
  at the roof; do not use the L2 numbers as the deciding argument.

A hybrid dispatch (hand kernel for served layouts with enough outputs, cuTENSOR otherwise) is
the best of both and needs no new kernel. The only remaining performance gap is c3's
latency-bound layout.

## Files and reproduction

- `bench/src/main.rs`, `bench/Cargo.toml`, `bench/run_full.sh` — harness.
- `results/sweep.csv` (main grid), `results/sweep-extra.csv` (extended dot sweep, tall-skinny c1,
  full reduction), `results/sweep-cliff.csv` (`n_out = 1…64`), their logs;
  `results/tables.md` (all tables), `results/report-tables.md` (the tables in this README),
  `results/medians.csv`, `results/vecdot-bw.{svg,png}`.
- `analyze.py`, `report_tables.py`, `plot.py`.

```sh
sh bench/run_full.sh                          # main grid -> results/sweep.csv
RSTSR_BENCH_MODE=extra sh bench/run_full.sh   # dot sweep, tall-skinny, full reduction
RSTSR_BENCH_MODE=cliff sh bench/run_full.sh   # n_out = 1..64
python3 analyze.py && python3 report_tables.py && python3 plot.py
```

`run_full.sh` pins the cuTENSOR `LD_LIBRARY_PATH`, `CARGO_TARGET_DIR` and the
`RSTSR_BENCH_{TIME,REPEAT,TRIALS,WARMUP}` knobs (all overrideable). The figure is regenerated
from the CSVs by `plot.py`; convert the SVG to PNG with `soffice --headless --convert-to png`.

## Caveats

- Cache-resident cells (< 32 MiB working set) reuse the same buffers across calls, so both
  operands stay in L2; they are not DRAM results. The DRAM conclusions use the 2048² and
  16 Mi-element cells.
- Small-size numbers are host-call-bound (~4 µs floor), so their GB/s measures the call path,
  not the kernel.
- c2 is not a vecdot expression; it is included because the task listed it.
- Complex is out of scope: array-API vecdot conjugates the first operand, the CUDA kernel and
  the cuTENSOR route do not.
- The nominal bandwidth of this SKU is not asserted here; all rates are relative to the measured
  roofs above.

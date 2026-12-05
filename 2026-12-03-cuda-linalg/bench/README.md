# Phase 7 — the `rt::linalg` entries of rstsr-cuda, benchmarked

Phase 7 of [`../PLAN.md`](../PLAN.md) §10: `cholesky`, `cho_factor` and
`solve_triangular` on `DeviceCuda` (`cho_solve` is their composition and is
not timed separately), against PyTorch and CuPy on the same GPU and against
the CPU OpenBLAS device of the same facade build. The tables of the run of
2026-12-05 are in [`results/run-2026-12-05/summary.md`](results/run-2026-12-05/summary.md);
the reading is in [`../README.md`](../README.md#numbers) and
[`../PLAN.md`](../PLAN.md) §10.1.

## What is measured

- Rust, criterion (`benches/linalg.rs`): every case on CUDA, then on the CPU
  OpenBLAS device, for `f32` and `f64`.
  - `matmul` n = 4096 — the roofline the factorizations are read against.
  - `cho_factor` n ∈ {256, 1024, 4096} — in place, the library call plus the
    entry's own kernels (the zero-copy path).
  - `cholesky` — in place; from a contiguous view (the copy path a caller
    takes who hands over an immutable tensor, what PyTorch's and CuPy's
    `cholesky` do); from an off-order view (the pack path).
  - `solve_triangular` n = 4096 with 32 and 4096 columns — in place on `b`,
    and from a view.
  - `cho_factor` on a stack of 1000 matrices of 16 × 16 and of 64 × 64 — the
    entry's per-slice loop; and its enqueue time on a stack of 16 (the host
    cost per matrix, measured where the launch queue never fills). The same
    four cases for `cholesky` (in place) and for `solve_triangular` (a
    factor stack against 8 right-hand-side columns; added for PROBES P13).
- Python (`py/ref_gpu.py`): the same cases on PyTorch and on CuPy (default
  error mode and `linalg='ignore'`); PyTorch and CuPy allocate, so their
  numbers compare with the `from a view` column. The stacks go through their
  batched `cholesky`.
- `py/p11_triangle.py`: PyTorch's `cholesky` with `upper=False` and
  `upper=True` on two matrices — the triangle asymmetry of cuSOLVER (PROBES
  P11).

## Protocol

- **Clocks.** The `-lgc` lock is deprecated on this driver (595.99.02); a 3 s
  spin (`sin` chains) brings the GPU to 2790 MHz and a 0.2 s guard runs
  before every case. Under the f32 matmul and triangular solves the power
  limit takes the clock down to 2.3–2.6 GHz; `clocks.csv` has one sample per
  second and the summary attributes them per case.
- **Rust.** 100 criterion samples, never fewer than 100 timed calls; about 20
  warm-up calls for calls above 1.3 ms, more for shorter ones. The device is
  synchronized inside the timed part; inputs are restored outside it. The
  median and its absolute deviation come from criterion's `estimates.json`.
- **Python.** 20 warm-up calls, 100 timed calls closed by a synchronize,
  the median.
- **Correctness.** Every Rust fixture is checked once (relative residual
  ≤ 1e-12 for f64, 1e-5 for f32) before it is timed.

## Files

| path | what it is |
|---|---|
| `Cargo.toml` | the crate: `rstsr` by path (`../../../rstsr`, branch `261203/cuda-linalg-w1`), criterion 0.8 |
| `src/lib.rs` | the SPD fixture, the criterion runner, the marker and clock logs |
| `benches/linalg.rs` | the cases, one macro for both devices |
| `py/ref_gpu.py` | the PyTorch / CuPy reference numbers (JSON) |
| `py/p11_triangle.py` | the triangle probe of PROBES P11 |
| `tools/run_all.sh` | the whole chain, one GPU user at a time |
| `tools/summarize.py` | the markdown tables of a run (`results/<run>/summary.md`) |
| `tools/stacks.py`, `tools/lean_summary.py` | the stack cases before/after, and the whole summary of a two-binary run |
| `results/run-2026-12-05/` | logs, clocks, markers, the criterion statistics, the reference JSON, the summary |
| `results/run-2026-12-05-lean/` | the lean-host-path comparison (PROBES P13): `baseline/` (rstsr `5959ea7`) and `lean/` (the working tree with `patches/0010`), each the stack cases and the whole CUDA case set; `probes/`, `summary.md` |

`target/` (and criterion's raw tree in it) is not committed.

## Run

```bash
cd bench
tools/run_all.sh results/run-$(date +%F)      # ~15 min: Rust ~8 min, Python ~7 min
python3 tools/summarize.py results/run-$(date +%F) > results/run-$(date +%F)/summary.md
```

Single cases: `RSTSR_DEV=1 LD_LIBRARY_PATH=…/OpenBLAS/lib cargo bench --bench
linalg -- "f64/cholesky/in_place/n4096"` (one substring filter; `BENCH_DEVICE`
= `cuda` | `cpu` | `all` restricts the devices). `RSTSR_DEV` makes the
OpenBLAS device link the system library; `LD_LIBRARY_PATH` must name it.
The substring `stack` selects the twelve stack cases.

Two binaries of one bench (before and after a change in rstsr): build and
copy the executable out (`cargo bench --no-run --bench linalg` prints its
path under `target/release/build/<pkg>/<hash>/out/`), change rstsr, build
again, then run each with `--bench` (without it criterion runs every case
once and saves nothing) and `BENCH_DEVICE=cuda`, e.g. `--bench stack` for
the stack cases and `--bench` for all; after each run copy
`target/criterion` away. `tools/lean_summary.py results/<run>` reads
`<run>/{baseline,lean}/{criterion,full-criterion}` and
`<run>/probes/*.txt`.

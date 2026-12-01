#!/usr/bin/env bash
# Boost-window matrix.  The laptop 5070 has no clock lock (nvidia-smi -lgc is
# not permitted) and a 115 W cap; a 20 s matmul burn brings it to ~2.2 GHz and
# ~70 C, where the following few seconds are stable.  Each library is measured
# in that window, and round 2 runs the order backwards to balance drift.
# The clock trace is written next to the numbers so the range is auditable.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=/home/a/miniconda3/envs/torch-gpu4pyscf/bin/python
export RED_BENCH_TRIALS=2 RED_BENCH_TIME=0.1 RED_BENCH_REPEAT=2
mkdir -p results/raw results/env
rm -f results/raw/*.csv
: > results/env/gpu_trace.csv
echo "timestamp,clocks_sm,clocks_mem,power_w,temp_c" >> results/env/gpu_trace.csv

( while true; do
    nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu \
      --format=csv,noheader,nounits >> results/env/gpu_trace.csv
    sleep 1
  done ) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null || true' EXIT

burn() {
  "$PY" - <<'PY'
import time, torch
a = torch.randn(8192, 8192, device='cuda')
b = torch.randn(8192, 8192, device='cuda')
t0 = time.time()
while time.time() - t0 < 20:
    for _ in range(5):
        torch.mm(a, b)
    torch.cuda.synchronize()
PY
}

run_torch()  { "$PY" bench_py/bench_reduce.py --lib torch --dtype "$1" --impl torch         --out "results/raw/${2}_torch_$1.csv"; }
run_cub()    { CUPY_ACCELERATORS=cub "$PY" bench_py/bench_reduce.py --lib cupy --dtype "$1" --impl cupy_cub      --out "results/raw/${2}_cupy_cub_$1.csv"; }
run_generic(){ CUPY_ACCELERATORS='' "$PY" bench_py/bench_reduce.py --lib cupy --dtype "$1" --impl cupy_generic  --out "results/raw/${2}_cupy_generic_$1.csv"; }
run_rstsr()  { /scratch/rstsr_pack/rstsr/target/release/reduce_routes > "results/raw/${1}_rstsr.csv"; }

burn
run_torch f64 r1; run_torch f32 r1
run_cub f64 r1; run_cub f32 r1
run_generic f64 r1; run_generic f32 r1
run_rstsr r1

run_rstsr r2
run_generic f32 r2; run_generic f64 r2
run_cub f32 r2; run_cub f64 r2
run_torch f32 r2; run_torch f64 r2

nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader > results/env/gpu_after.csv
echo MATRIXDONE

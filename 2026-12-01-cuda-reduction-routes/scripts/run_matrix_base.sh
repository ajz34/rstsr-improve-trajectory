#!/usr/bin/env bash
# Consistent base-clock matrix: each config starts from idle (<=45 C, <=400 MHz)
# and is short enough (about 1 s) that the laptop stays at its 1417 MHz base
# clock instead of boosting.  See README for why both this and the boost run
# are recorded.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/home/a/miniconda3/envs/torch-gpu4pyscf/bin/python
export RED_BENCH_TRIALS=3 RED_BENCH_TIME=0.02 RED_BENCH_REPEAT=3
mkdir -p results/raw results/env
rm -f results/raw/*.csv
: > results/env/gpu_trace.csv
echo "timestamp,clocks_sm,clocks_mem,power_w,temp_c" >> results/env/gpu_trace.csv
( while true; do
    nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu \
      --format=csv,noheader,nounits >> results/env/gpu_trace.csv
    sleep 2
  done ) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null || true' EXIT
cool() {
  for _ in $(seq 1 120); do
    IFS=, read -r t c < <(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader,nounits | tr -d ' ')
    if [ "${t:-99}" -le 45 ] && [ "${c:-9999}" -le 400 ]; then return 0; fi
    sleep 5
  done
}
run_torch()  { "$PY" bench_py/bench_reduce.py --lib torch --dtype "$1" --impl torch         --out "results/raw/${2}_torch_$1.csv"; }
run_cub()    { CUPY_ACCELERATORS=cub "$PY" bench_py/bench_reduce.py --lib cupy --dtype "$1" --impl cupy_cub      --out "results/raw/${2}_cupy_cub_$1.csv"; }
run_generic(){ CUPY_ACCELERATORS='' "$PY" bench_py/bench_reduce.py --lib cupy --dtype "$1" --impl cupy_generic  --out "results/raw/${2}_cupy_generic_$1.csv"; }
run_rstsr()  { /scratch/rstsr_pack/rstsr/target/release/reduce_routes > "results/raw/${1}_rstsr.csv"; }
for r in 1 2; do
  cool; run_torch f64 $r; run_torch f32 $r
  cool; run_cub f64 $r; run_cub f32 $r
  cool; run_generic f64 $r; run_generic f32 $r
  cool; run_rstsr $r
done
echo MATRIXDONE

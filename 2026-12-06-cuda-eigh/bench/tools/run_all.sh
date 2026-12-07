#!/usr/bin/env bash
# The phase-5 measurement chain: the Rust bench (CUDA, then the CPU OpenBLAS
# device), then the PyTorch, CuPy and SciPy references -- one GPU user at a
# time.
#
#   tools/run_all.sh [results/run-YYYY-MM-DD]
#
# Needs the local rstsr checkout (../../../rstsr, branch
# 261203/cuda-linalg-w1), an OpenBLAS for RSTSR_DEV and the conda env with
# torch, cupy and scipy (PY, default torch-gpu4pyscf). The GPU clock lock is
# deprecated on this driver; every case is preceded by a 0.2 s clock guard
# and the clock is sampled once a second into clocks.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${1:-results/run-$(date +%F)}
mkdir -p "$RUN"
RUN_ABS=$PWD/$RUN
export RSTSR_DEV=1
export LD_LIBRARY_PATH=/home/a/Software/OpenBLAS-0.3.34/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-16}
export BENCH_CLOCKS=$RUN_ABS/clocks.csv BENCH_MARKERS=$RUN_ABS/markers.csv
PY=${PY:-/home/a/miniconda3/envs/torch-gpu4pyscf/bin/python}

rm -f "$BENCH_CLOCKS" "$BENCH_MARKERS"
rm -rf target/criterion
{
    date --iso-8601=seconds
    nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem,power.limit,temperature.gpu --format=csv
    lscpu | grep -E 'Model name|Thread\(s\) per core|Core\(s\) per socket|Socket'
    echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
    echo "OPENBLAS_NUM_THREADS: ${OPENBLAS_NUM_THREADS:-unset (all cores)}"
    git -C ../../../rstsr log --oneline -1
} > "$RUN/host.txt"

cargo bench --bench eigh 2>&1 | tee "$RUN/rust-bench.log"
# the criterion statistics are small; keep them with the run (target/ is not committed)
mkdir -p "$RUN_ABS/criterion"
(cd target/criterion && find . -path '*/new/*' -name '*.json' -exec cp --parents {} "$RUN_ABS/criterion" \;)

for job in "torch default" "cupy default" "cupy ignore" "scipy default"; do
    set -- $job
    (
        cd py
        "$PY" ref_gpu.py --backend "$1" --err "$2" --out "$RUN_ABS/ref-$1-$2.json" \
            --clocks "$BENCH_CLOCKS" --markers "$BENCH_MARKERS"
    ) 2>&1 | tee "$RUN/ref-$1-$2.log"
done
"$PY" tools/summarize.py "$RUN" > "$RUN/summary.md"
echo "done: $RUN"

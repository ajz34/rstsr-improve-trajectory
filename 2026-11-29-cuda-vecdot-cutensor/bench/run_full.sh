#!/usr/bin/env bash
# Full sweep: 3 trials x (f64, f32) x 16 (p,i) cells + dot/triad roofs.
set -u
cd "$(dirname "$0")"
export LD_LIBRARY_PATH=/scratch/rstsr_pack/rstsr-improve-trajectory/2026-11-27-cuda-einsum-cutensor/probe/lib
export CARGO_TARGET_DIR=/scratch/rstsr_pack/rstsr/target
export RSTSR_BENCH_TIME=${RSTSR_BENCH_TIME:-0.02}
export RSTSR_BENCH_REPEAT=${RSTSR_BENCH_REPEAT:-3}
export RSTSR_BENCH_TRIALS=${RSTSR_BENCH_TRIALS:-3}
export RSTSR_BENCH_WARMUP=${RSTSR_BENCH_WARMUP:-8}
MODE=${RSTSR_BENCH_MODE:-full}
case "$MODE" in
    full)  OUT=sweep.csv;       LOG=sweep.log ;;
    extra) OUT=sweep-extra.csv; LOG=sweep-extra.log ;;
    cliff) OUT=sweep-cliff.csv; LOG=sweep-cliff.log ;;
    *) echo "unknown RSTSR_BENCH_MODE=$MODE" >&2; exit 2 ;;
esac
export RSTSR_BENCH_MODE=$MODE
nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader > "../results/gpu-before-$MODE.txt"
nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader > "../results/gpu-during-$MODE.txt"
cargo run --release > "../results/$OUT" 2> "../results/$LOG"
nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader > "../results/gpu-after-$MODE.txt"

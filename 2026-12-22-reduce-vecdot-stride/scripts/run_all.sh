#!/usr/bin/env bash
# Run the full benchmark matrix (torch + rstsr, all sections) for one label and
# build the summary tables.
#
# Usage:
#   scripts/run_all.sh --label baseline --rstsr-path /tmp/rstsr-baseline-d5968d02/rstsr \
#       [--torch-device cuda:1] [--rust-device 1] [--skip-torch] [--skip-rust] [--skip-analyze]
#
# Outputs (under results/):
#   {label}_torch.csv, {label}_torch.checksum.csv, {label}_torch.log
#   {label}_rstsr.csv, {label}_rstsr.checksum.csv, {label}_rstsr.log
#   {label}_env.txt, {label}_summary.csv, {label}_comparison.csv,
#   {label}_tables.md, {label}_checksums.md
#
# Conventions: measured on physical GPU 1 by default (GPU 0 is used by other
# agents); both harnesses run a preflight bandwidth check and abort on a
# contended/parked device. See notes/baseline.md.
set -euo pipefail

TASK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LABEL="baseline"
RSTSR_PATH=""
TORCH_DEVICE="cuda:1"
RUST_DEVICE="1"
SKIP_TORCH=0
SKIP_RUST=0
SKIP_ANALYZE=0
PY="${BENCH_PYTHON:-/home/a/miniconda3/envs/torch/bin/python}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --label) LABEL="${2:?}"; shift 2 ;;
        --label=*) LABEL="${1#*=}"; shift ;;
        --rstsr-path) RSTSR_PATH="${2:?}"; shift 2 ;;
        --rstsr-path=*) RSTSR_PATH="${1#*=}"; shift ;;
        --torch-device) TORCH_DEVICE="${2:?}"; shift 2 ;;
        --torch-device=*) TORCH_DEVICE="${1#*=}"; shift ;;
        --rust-device) RUST_DEVICE="${2:?}"; shift 2 ;;
        --rust-device=*) RUST_DEVICE="${1#*=}"; shift ;;
        --skip-torch) SKIP_TORCH=1; shift ;;
        --skip-rust) SKIP_RUST=1; shift ;;
        --skip-analyze) SKIP_ANALYZE=1; shift ;;
        -h|--help) sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "$RSTSR_PATH" ]]; then
    RSTSR_PATH="$TASK_DIR/../../rstsr/rstsr"
fi
RSTSR_PATH="$(realpath "$RSTSR_PATH")"
RSTSR_ROOT="$(dirname "$RSTSR_PATH")"
if [[ ! -f "$RSTSR_PATH/Cargo.toml" ]]; then
    echo "error: no rstsr Cargo.toml at $RSTSR_PATH" >&2
    exit 2
fi

cd "$TASK_DIR"
mkdir -p results

{
    echo "date: $(date -Is)"
    echo "label: $LABEL"
    echo "rstsr_path: $RSTSR_PATH"
    echo "rstsr_commit: $(git -C "$RSTSR_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "rstsr_dirty_files: $(git -C "$RSTSR_ROOT" status --porcelain 2>/dev/null | wc -l)"
    echo "rstsr_diff_sha256: $(git -C "$RSTSR_ROOT" diff 2>/dev/null | sha256sum | cut -d' ' -f1)"
    echo "torch_device: $TORCH_DEVICE"
    echo "rust_device: $RUST_DEVICE"
    echo "host: $(hostname)"
    echo "kernel: $(uname -r)"
    echo "--- gpu ---"
    rocm-smi --showproductname 2>/dev/null | grep -E "Card Series|GFX Version" || true
    rocm-smi --showclocks 2>/dev/null | grep -E "GPU\[[01]\].*(mclk|sclk)" || true
    rocm-smi --showpids 2>/dev/null | tail -n 6 || true
    echo "--- torch ---"
    LD_LIBRARY_PATH=/opt/rocm/lib "$PY" -c 'import torch; print("torch", torch.__version__, "hip", torch.version.hip, "count", torch.cuda.device_count(), "name", torch.cuda.get_device_name(0))' 2>/dev/null || true
} > "results/${LABEL}_env.txt"

# The PyTorch reference does not depend on the rstsr tree: when torch is skipped
# for a non-baseline label, reuse the baseline torch CSVs (copied, recorded).
if [[ "$SKIP_TORCH" -eq 1 && "$LABEL" != "baseline" && ! -f "results/${LABEL}_torch.csv" && -f "results/baseline_torch.csv" ]]; then
    cp "results/baseline_torch.csv" "results/${LABEL}_torch.csv"
    cp "results/baseline_torch.checksum.csv" "results/${LABEL}_torch.checksum.csv"
    echo "torch reference reused from results/baseline_torch.csv" >> "results/${LABEL}_env.txt"
fi

if [[ "$SKIP_TORCH" -ne 1 ]]; then
    echo "[run_all] torch matrix ($TORCH_DEVICE) ..."
    LD_LIBRARY_PATH=/opt/rocm/lib "$PY" bench_py/bench_torch.py --section all \
        --device "$TORCH_DEVICE" \
        --out "results/${LABEL}_torch.csv" \
        --checksum "results/${LABEL}_torch.checksum.csv" \
        > "results/${LABEL}_torch.log" 2>&1
fi

if [[ "$SKIP_RUST" -ne 1 ]]; then
    echo "[run_all] rstsr matrix (device $RUST_DEVICE) ..."
    scripts/run_rust_bench.sh --rstsr-path "$RSTSR_PATH" --label "$LABEL" \
        --section all --device "$RUST_DEVICE" \
        --out "results/${LABEL}_rstsr.csv" \
        --checksum "results/${LABEL}_rstsr.checksum.csv" \
        > "results/${LABEL}_rstsr.log" 2>&1
fi

if [[ "$SKIP_ANALYZE" -ne 1 ]]; then
    echo "[run_all] analysis ..."
    python3 scripts/analyze.py --prefix "results/${LABEL}" --title "$LABEL"
fi
echo "[run_all] done: results/${LABEL}_*"

#!/usr/bin/env bash
# Build and run the Rust half of the benchmark harness against a chosen rstsr
# checkout.
#
# Usage:
#   scripts/run_rust_bench.sh [--rstsr-path PATH] [--target-dir DIR] [--label NAME] \
#       [--backend hip|cuda] [--] <bench args...>
#
# --rstsr-path   checkout root or facade crate dir (default: $RSTSR_BENCH_PATH or
#                ../../rstsr/rstsr relative to the task dir)
# --target-dir   cargo target dir (default: /tmp/reduce-vecdot-bench-target-<label>)
# --label        target-dir label: baseline | candidate (default: inferred from path)
# --backend      backend to build the bench against: hip | cuda (default:
#                $RSTSR_BENCH_BACKEND, else cuda when nvidia-smi or
#                /usr/local/cuda exists, else hip)
# Any other argument is forwarded to the bench binary (e.g. --section all --out ...).
# bench/Cargo.toml is regenerated from bench/Cargo.toml.in for the duration of the
# build and restored to the live-checkout default on exit.
set -euo pipefail

TASK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH_DIR="$TASK_DIR/bench"
RSTSR_PATH="${RSTSR_BENCH_PATH:-}"
TARGET_DIR="${RSTSR_BENCH_TARGET_DIR:-}"
LABEL=""
BACKEND="${RSTSR_BENCH_BACKEND:-}"
BENCH_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --rstsr-path) RSTSR_PATH="${2:?}"; shift 2 ;;
        --rstsr-path=*) RSTSR_PATH="${1#*=}"; shift ;;
        --target-dir) TARGET_DIR="${2:?}"; shift 2 ;;
        --target-dir=*) TARGET_DIR="${1#*=}"; shift ;;
        --label) LABEL="${2:?}"; shift 2 ;;
        --label=*) LABEL="${1#*=}"; shift ;;
        --backend) BACKEND="${2:?}"; shift 2 ;;
        --backend=*) BACKEND="${1#*=}"; shift ;;
        -h|--help) sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        --) shift; BENCH_ARGS+=("$@"); break ;;
        *) BENCH_ARGS+=("$1"); shift ;;
    esac
done

if [[ -z "$BACKEND" ]]; then
    # Prefer CUDA when nvidia-smi/CUDA is present: revomech also has a stray
    # /opt/rocm tree, and choosing hip there fails at link time.
    if command -v nvidia-smi >/dev/null 2>&1 || [[ -d /usr/local/cuda ]]; then
        BACKEND="cuda"
    elif [[ -d /opt/rocm/lib ]]; then
        BACKEND="hip"
    else
        BACKEND="hip"
    fi
fi
case "$BACKEND" in
    hip|cuda) ;;
    *) echo "error: --backend must be hip or cuda (got $BACKEND)" >&2; exit 2 ;;
esac
if [[ "$BACKEND" == "hip" ]]; then
    EXTRA_LD="/opt/rocm/lib"
elif [[ -d /usr/local/cuda/lib64 ]]; then
    EXTRA_LD="/usr/local/cuda/lib64"
    : "${CUDA_HOME:=/usr/local/cuda}"
    : "${CUDA_PATH:=/usr/local/cuda}"
    export CUDA_HOME CUDA_PATH
    if [[ -d /usr/local/cuda/bin ]]; then
        export PATH="/usr/local/cuda/bin:$PATH"
    fi
else
    EXTRA_LD=""
fi

if [[ -z "$RSTSR_PATH" ]]; then
    RSTSR_PATH="$TASK_DIR/../../rstsr/rstsr"
fi
# allow a checkout root to be passed: <root>/rstsr/Cargo.toml is the facade crate
if [[ -f "$RSTSR_PATH/Cargo.toml" && -f "$RSTSR_PATH/rstsr/Cargo.toml" && ! -f "$RSTSR_PATH/rstsr/src/lib.rs" ]]; then
    RSTSR_PATH="$RSTSR_PATH/rstsr"
fi
RSTSR_PATH="$(realpath "$RSTSR_PATH")"
if [[ ! -f "$RSTSR_PATH/Cargo.toml" ]]; then
    echo "error: no rstsr facade Cargo.toml at $RSTSR_PATH" >&2
    exit 2
fi

if [[ -z "$LABEL" ]]; then
    case "$RSTSR_PATH" in
        *baseline*|*d5968d02*) LABEL="baseline" ;;
        *) LABEL="candidate" ;;
    esac
fi
if [[ -z "$TARGET_DIR" ]]; then
    TARGET_DIR="${RSTSR_BENCH_TARGET_DIR:-/tmp/reduce-vecdot-bench-target-$LABEL}"
fi

restore_manifest() {
    sed 's|@RSTSR_PATH@|../../../rstsr/rstsr|' "$BENCH_DIR/Cargo.toml.in" > "$BENCH_DIR/Cargo.toml"
}
trap restore_manifest EXIT
sed "s|@RSTSR_PATH@|$RSTSR_PATH|" "$BENCH_DIR/Cargo.toml.in" > "$BENCH_DIR/Cargo.toml"

echo "# rstsr path: $RSTSR_PATH" >&2
echo "# backend: $BACKEND" >&2
echo "# target dir: $TARGET_DIR" >&2
echo "# cargo build --release --no-default-features --features $BACKEND ..." >&2
BUILD_LOG="$(mktemp)"
if ! CARGO_TARGET_DIR="$TARGET_DIR" cargo build --release --no-default-features --features "$BACKEND" --manifest-path "$BENCH_DIR/Cargo.toml" >"$BUILD_LOG" 2>&1; then
    tail -n 80 "$BUILD_LOG" >&2
    rm -f "$BUILD_LOG"
    echo "error: cargo build failed" >&2
    exit 1
fi
tail -n 2 "$BUILD_LOG" >&2
rm -f "$BUILD_LOG"

BIN="$TARGET_DIR/release/rstsr-bench"
if [[ ! -x "$BIN" ]]; then
    echo "error: binary not found: $BIN" >&2
    exit 1
fi
cd "$TASK_DIR"
if [[ -n "$EXTRA_LD" ]]; then
    export LD_LIBRARY_PATH="$EXTRA_LD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
"$BIN" "${BENCH_ARGS[@]}"

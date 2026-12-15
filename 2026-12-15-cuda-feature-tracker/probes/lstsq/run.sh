#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CARGO_TARGET_DIR="$PWD/target"
export RUST_BACKTRACE=1
cargo build --quiet
exec ./target/debug/cuda-lstsq-numeric-probe "$@"

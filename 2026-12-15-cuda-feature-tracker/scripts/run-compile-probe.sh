#!/usr/bin/env bash
# Check every compile-form probe bin (CUDA vs OpenBLAS) and record the first error.
# Usage: scripts/run-compile-probe.sh   (from anywhere; paths are script-relative)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PROBE="$ROOT/probes/compile_forms"
OUT="$ROOT/data/probe-compile-forms.log"
export LD_LIBRARY_PATH="/home/a/Software/OpenBLAS-0.3.34/lib:/home/a/Software/blis-2.0/lib:/home/a/Software/libcutensor-2.8.1-cuda13/lib:${LD_LIBRARY_PATH:-}"
export RUSTFLAGS="-C target-cpu=native -C llvm-args=-fp-contract=fast"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/scratch/rstsr_pack/rstsr/target}"
export RSTSR_DEV=1
: > "$OUT"
cd "$PROBE" || exit 1
for f in src/bin/*.rs; do
    b="$(basename "$f" .rs)"
    log="$(mktemp)"
    if cargo check --offline --bin "$b" >"$log" 2>&1; then
        echo "$b | OK" >> "$OUT"
    else
        first_err="$(grep -m1 -E '^error' "$log" | cut -c1-200)"
        loc="$(grep -m1 -E '^\s*--> ' "$log" | sed 's/^[[:space:]]*//' | cut -c1-160)"
        echo "$b | FAIL | $first_err | $loc" >> "$OUT"
    fi
    rm -f "$log"
done

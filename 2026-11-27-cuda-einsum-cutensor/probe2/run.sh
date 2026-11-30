#!/bin/bash
# Run probe2 and keep raw logs in results/:
#   main.log  : groups A A8 B C D X in ONE process (one handle -> E robustness check)
#   null.log  : the C = nullptr group in its OWN process (a device-side null dereference would poison the context)
#   d7x.log   : execution of the extent-mismatched contraction of D7, OWN process (reads may go out of bounds)
#   b6dbg.log : debug dump of the B6 destination buffer
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export LD_LIBRARY_PATH="$HERE/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$HERE/results"
"$HERE/bin/probe2" A A8 B C D X 2>&1 | tee "$HERE/results/main.log"
echo "=== separate process: null-C group ==="
"$HERE/bin/probe2" null 2>&1 | tee "$HERE/results/null.log"
echo "=== separate process: D7x (extent-mismatched contraction executed) ==="
"$HERE/bin/probe2" D7x 2>&1 | tee "$HERE/results/d7x.log"
echo "=== debug dump (B6) ==="
"$HERE/bin/probe2" B6dbg 2>&1 | tee "$HERE/results/b6dbg.log"

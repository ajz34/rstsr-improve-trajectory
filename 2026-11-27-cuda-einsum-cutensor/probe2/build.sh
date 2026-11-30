#!/bin/bash
# Build the cuTENSOR probe2 (reductions / permutations / contraction semantics; correctness only).
# Usage: ./build.sh [cutensor include dir]     (default: the torch-gpu4pyscf env's cuTENSOR 2.7.0 headers)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
INC=${1:-/home/a/miniconda3/envs/torch-gpu4pyscf/lib/python3.11/site-packages/cutensor/include}
CUDA=${CUDA_HOME:-/usr/local/cuda}
mkdir -p "$HERE/bin"
"$CUDA/bin/nvcc" -O2 -std=c++17 -arch=sm_120 \
    -I"$INC" \
    "$HERE/probe2.cu" \
    -L"$HERE/lib" -L"$CUDA/lib64" -lcutensor \
    -o "$HERE/bin/probe2"
echo "built $HERE/bin/probe2"

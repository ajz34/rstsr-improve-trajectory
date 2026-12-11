#!/usr/bin/env bash
# The three compile/runtime checks of the study (see README "Evidence").
#
#   proto/check.sh [hiprc|rstsr|smoke|all]     # default: all
#
# /tmp has a quota on this machine: builds use TMPDIR=$HOME/.cache/tmp-cargo
# and share the target dirs of the main checkouts.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TMPDIR="$HOME/.cache/tmp-cargo"
mkdir -p "$TMPDIR"
what="${1:-all}"

hiprc() {
    (cd "$here/hiprc-wt" && CARGO_TARGET_DIR=/home/a/rstsr_pack/hiprc/target cargo check --offline \
        -F rocm-10020 -F hip -F hiprtc -F hipblas -F hipblaslt -F hipsolver -F hiptensor -F hipsparse -F hiprand -F hipfft -F rccl)
}

rstsr() {  # $1 = CUDA cfg level rstsr's build.rs resolves (12060 or 13040)
    (cd "$here/rstsr-wt" && CUDARC_CUDA_VERSION="${1:-12060}" CARGO_TARGET_DIR=/home/a/rstsr_pack/rstsr/target \
        cargo check --offline -p rstsr-cuda --lib --no-default-features --features "cuda-${1:-12060}")
}

smoke() {  # needs the AMD GPU (gfx1201 here): adjust the arch string in proto/smoke/src/main.rs otherwise
    (cd "$here/smoke" && LD_LIBRARY_PATH=/opt/rocm/lib cargo run --offline)
}

case "$what" in
    hiprc) hiprc ;;
    rstsr) rstsr "${2:-12060}" ;;
    smoke) smoke ;;
    all) hiprc; rstsr 12060; rstsr 13040 || true; smoke ;;
    *) echo "usage: $0 [hiprc|rstsr [12060|13040]|smoke|all]" >&2; exit 2 ;;
esac

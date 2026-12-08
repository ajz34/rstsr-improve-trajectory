#!/usr/bin/env bash
# Build the four declaration shapes for N symbols; print build time, the
# probe's rlib (also per symbol) and its incremental cache.
# usage: run.sh N [true|false] ["v0 v1 ..."]   (debug; variants, default all)
# Target dirs live outside the repository (CARGO_TARGET_ROOT, default under
# ~/.cache/tmp-cargo) and are deleted after measuring; /tmp is avoided because
# of its per-user quota.
set -euo pipefail
N=${1:-4000}
DBG=${2:-true}
VS=${3:-"v0 v1 v2 v3 v4"}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${CARGO_TARGET_ROOT:-$HOME/.cache/tmp-cargo/ffi-style-probe}
export TMPDIR=$HOME/.cache/tmp-cargo/tmp
mkdir -p "$TMPDIR" "$ROOT"
cd "$HERE"
cargo --version
rustc --version

bytes() { if [ -e "$1" ]; then du -sb "$1" | cut -f1; else echo 0; fi; }

for v in $VS; do
  T=$ROOT/$v-$N-d$DBG
  rm -rf "${T:?}"
  python3 gen.py "$N" "$v" src
  S=$(date +%s.%N)
  CARGO_TARGET_DIR="$T" cargo build --no-default-features --features "$v" \
    --config "profile.dev.debug=$DBG" > "$ROOT/$v-$N-d$DBG.log" 2>&1
  E=$(date +%s.%N)
  rlib=$(bytes "$T/debug/libdyload_size_probe.rlib")
  inc=$(bytes "$T/debug/incremental")
  printf '%s N=%s debug=%s: build %.1f s, rlib %.1f MB (%.1f KB/symbol), incremental %.1f MB\n' \
    "$v" "$N" "$DBG" "$(echo "($E - $S)" | bc -l)" \
    "$(echo "$rlib/1048576" | bc -l)" "$(echo "$rlib/1024/$N" | bc -l)" \
    "$(echo "$inc/1048576" | bc -l)"
  rm -rf "${T:?}"
done

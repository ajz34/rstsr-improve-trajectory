#!/usr/bin/env bash
# Cold debug builds of real rstsr-ffi crates with the toolchain pinned by the
# repository: wall time, the crate's own rlib, incremental-cache bytes and the
# rest of the target dir (dependencies + build-dir).
# usage: rstsr_ffi_build2.sh TIMEOUT_S CRATE[:FEATURES,...] ...
# "default" as FEATURES builds with default features only.
# Knobs (pass through the environment): CARGO_INCREMENTAL, CARGO_PROFILE_DEV_DEBUG;
# RSTSR_FFI_REPO overrides the checkout (also used for scratch copies built by
# ../prototype/convert.py, with LOCKED=0).
# Each build gets a fresh target dir outside the repository (CARGO_TARGET_ROOT),
# deleted again after measuring; cargo logs go to $ROOT/<name>.log. --locked
# keeps the checkout's Cargo.lock untouched.
set -uo pipefail
TIMEOUT=${1:?timeout seconds}
shift
REPO=${RSTSR_FFI_REPO:-/home/a/rstsr_pack/rstsr-ffi}
ROOT=${CARGO_TARGET_ROOT:-$HOME/.cache/tmp-cargo/rstsr-ffi-debug}
export TMPDIR=$HOME/.cache/tmp-cargo/tmp
mkdir -p "$TMPDIR" "$ROOT"
cd "$REPO" # rustup picks the toolchain from rust-toolchain.toml here
cargo --version
rustc --version
printf 'knobs: CARGO_INCREMENTAL=%s CARGO_PROFILE_DEV_DEBUG=%s\n' \
  "${CARGO_INCREMENTAL:-<unset>}" "${CARGO_PROFILE_DEV_DEBUG:-<unset>}"

bytes() { if [ -e "$1" ]; then du -sb "$1" | cut -f1; else echo 0; fi; }

for spec in "$@"; do
  crate=${spec%%:*}
  feats=${spec#*:}
  name=$crate-${feats//,/_}
  T=$ROOT/$name
  rm -rf "${T:?}"
  extra=()
  [ "$feats" != "default" ] && extra=(--features "$feats")
  # LOCKED=0 for scratch copies that have no lockfile
  [ "${LOCKED:-1}" = 1 ] && extra+=(--locked)
  S=$(date +%s.%N)
  if timeout "$TIMEOUT" env CARGO_TARGET_DIR="$T" \
    cargo build -p "$crate" --lib --locked "${extra[@]}" > "$ROOT/$name.log" 2>&1; then
    E=$(date +%s.%N)
    lib=${crate//-/_}
    rlib=$(find "$T" -maxdepth 2 -name "lib$lib.rlib" | head -1)
    [ -z "$rlib" ] && rlib=$(find "$T" -name "lib$lib-*.rlib" | head -1)
    inc=$(find "$T" -maxdepth 3 -type d -name incremental | head -1)
    total=$(bytes "$T")
    incb=$(bytes "$inc")
    rlibb=0
    [ -n "$rlib" ] && rlibb=$(stat -c %s "$rlib")
    printf '%s features=%s: build %.1f s, crate rlib %.1f MB, incremental %.1f MB, rest %.1f MB\n' \
      "$crate" "$feats" "$(echo "($E - $S)" | bc -l)" \
      "$(echo "$rlibb/1048576" | bc -l)" "$(echo "$incb/1048576" | bc -l)" \
      "$(echo "($total - $incb)/1048576" | bc -l)"
  else
    E=$(date +%s.%N)
    printf '%s features=%s: FAILED or timed out after %.0f s (log %s)\n' \
      "$crate" "$feats" "$(echo "($E - $S)" | bc -l)" "$ROOT/$name.log"
    tail -5 "$ROOT/$name.log"
  fi
  rm -rf "${T:?}"
done

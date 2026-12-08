#!/usr/bin/env bash
# Build the four stubs and run one Accelerate scenario per process.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
FFI=${RSTSR_FFI_REPO:-$HOME/rstsr_pack/rstsr-ffi}
TEST=$FFI/rstsr-accelerate-ffi/tests/zz_accelerate_stub.rs
mkdir -p "$(dirname "$TEST")"
cp "$HERE/stub_test.rs" "$TEST"
trap 'rm -f "$TEST"; rmdir "$(dirname "$TEST")" 2>/dev/null' EXIT
i=0
for s in new_only legacy_only both ilp64; do
    i=$((i + 1))
    gcc -shared -fPIC -DSCENARIO=$i -o "$HERE/lib$s.so" "$HERE/stubs.c" || exit 1
done
cd "$FFI"
run() { # label, stub, cargo features
    REVIEW_STUB="$HERE/lib$2.so" cargo test -q -p rstsr-accelerate-ffi --features "$3" --test zz_accelerate_stub -- --nocapture 2>&1 | grep -E 'RESULT|^error' | sed "s/^/$1 /"
}
run "LP64  new_only   " new_only dynamic_loading
run "LP64  legacy_only" legacy_only dynamic_loading
run "LP64  both       " both dynamic_loading
run "ILP64 ilp64      " ilp64 dynamic_loading,ilp64

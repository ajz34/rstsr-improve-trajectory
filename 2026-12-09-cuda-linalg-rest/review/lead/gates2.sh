#!/usr/bin/env bash
# Review gates, part 2: CPU BLAS device (OpenBLAS) shared-body suites and the facade clippy line.
cd /scratch/rstsr_pack/rstsr || exit 1
export TMPDIR="$HOME/.cache/tmp-cargo"
export LIBRARY_PATH="/home/a/Software/OpenBLAS-0.3.34/lib:/home/a/Software/blis-2.0/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
OUT="$(dirname "$(readlink -f "$0")")/gates"
mkdir -p "$OUT"
step() {
  local name="$1"; shift
  echo "=== [$(date +%T)] BEGIN $name :: $*"
  "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "=== [$(date +%T)] END   $name rc=$rc"
}
step openblas_linalg_func    cargo test -p rstsr-openblas --test tests_linalg_func --features linalg -- --test-threads=1
step openblas_lapacke_func   cargo test -p rstsr-openblas --test tests_linalg_func --features lapacke -- --test-threads=1
step openblas_driver_impl    cargo test -p rstsr-openblas --test tests_driver_impl -- --test-threads=1
step openblas_entry_row      cargo test -p rstsr-openblas --test entry_row_openblas -- --test-threads=1
step openblas_zero_size      cargo test -p rstsr-openblas --test tests_zero_size -- --test-threads=1
step clippy_facade           cargo clippy -p rstsr --all-targets --features "cuda,cutensor,linalg,sci,faer" -- -D warnings
echo "=== [$(date +%T)] ALL STEPS DONE"

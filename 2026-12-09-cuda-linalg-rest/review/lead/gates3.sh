#!/usr/bin/env bash
# Review gates, part 3: OpenBLAS shared bodies via dlopen (the scratch pack's published FFI
# crate has no build script), the version-feature probe, then the CI clippy lines with the CI env.
cd /scratch/rstsr_pack/rstsr || exit 1
export TMPDIR="$HOME/.cache/tmp-cargo"
OUT="$(dirname "$(readlink -f "$0")")/gates"
mkdir -p "$OUT"
step() {
  local name="$1"; shift
  echo "=== [$(date +%T)] BEGIN $name :: $*"
  "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "=== [$(date +%T)] END   $name rc=$rc"
}
step openblas_linalg_func_dyn  cargo test -p rstsr-openblas --test tests_linalg_func --features dynamic_loading -- --test-threads=1
step openblas_lapacke_func_dyn cargo test -p rstsr-openblas --test tests_linalg_func --features dynamic_loading,lapacke -- --test-threads=1
step openblas_driver_dyn       cargo test -p rstsr-openblas --test tests_driver_impl --features dynamic_loading -- --test-threads=1
step openblas_row_dyn          cargo test -p rstsr-openblas --test entry_row_openblas --features dynamic_loading -- --test-threads=1
step openblas_zero_size_dyn    cargo test -p rstsr-openblas --test tests_zero_size --features dynamic_loading -- --test-threads=1
# probe: the crate's own version feature against a different nvcc (13.4 here)
step probe_cuda_12060          cargo check -p rstsr-cuda --features cuda-12060
# the CI clippy job, verbatim
export CUDARC_CUDA_VERSION=12060
step ci_clippy_others          cargo clippy --workspace --all-targets --all-features --exclude rstsr --exclude rstsr-cuda -- -D warnings
step ci_clippy_facade          cargo clippy -p rstsr --all-targets --features "cuda,cutensor,linalg,sci,faer" -- -D warnings
step ci_clippy_cuda            cargo clippy -p rstsr-cuda --all-targets --features "alloc_trace,cutensor,docs,faer,launch_trace" -- -D warnings
echo "=== [$(date +%T)] ALL STEPS DONE"

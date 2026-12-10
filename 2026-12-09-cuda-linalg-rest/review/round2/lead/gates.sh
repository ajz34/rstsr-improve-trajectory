#!/usr/bin/env bash
# Round-2 review gates for rstsr branch 261209/cuda-linalg-rest at HEAD b5680199.
# Sequential on purpose: one cargo lock, one GPU. Every step logs its exit code.
cd /scratch/rstsr_pack/rstsr || exit 1
export TMPDIR="$HOME/.cache/tmp-cargo"
mkdir -p "$TMPDIR"
OUT="$(dirname "$(readlink -f "$0")")/gates"
mkdir -p "$OUT"
step() {
  local name="$1"; shift
  echo "=== [$(date +%T)] BEGIN $name :: $*"
  "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "=== [$(date +%T)] END   $name rc=$rc"
}
step fmt                  cargo fmt --all -- --check
step core_lib             cargo test -p rstsr-core --lib
step linalg_traits        cargo test -p rstsr-linalg-traits --lib
step native_impl          cargo test -p rstsr-native-impl --lib
step blas_traits          cargo test -p rstsr-blas-traits --lib
step cuda_lib             cargo test -p rstsr-cuda --lib
step cuda_entry_develop   cargo test -p rstsr-cuda --test entry_develop -- --test-threads=1
step cuda_entry_linalg    cargo test -p rstsr-cuda --test entry_linalg_cuda -- --test-threads=1
step cuda_entry_row       cargo test -p rstsr-cuda --test entry_row_cuda -- --test-threads=1
step openblas_linalg_dyn  cargo test -p rstsr-openblas --test tests_linalg_func --features dynamic_loading -- --test-threads=1
step openblas_driver_dyn  cargo test -p rstsr-openblas --test tests_driver_impl --features dynamic_loading -- --test-threads=1
step openblas_zero_dyn    cargo test -p rstsr-openblas --test tests_zero_size --features dynamic_loading -- --test-threads=1
# CI clippy lines, verbatim from .github/workflows/clippy.yml
export CUDARC_CUDA_VERSION=12060
step ci_clippy_others     cargo clippy --workspace --all-targets --all-features --exclude rstsr --exclude rstsr-cuda -- -D warnings
step ci_clippy_facade     cargo clippy -p rstsr --all-targets --features "cuda,cutensor,linalg,sci,faer,dlpack" -- -D warnings
step ci_clippy_cuda       cargo clippy -p rstsr-cuda --all-targets --features "alloc_trace,cutensor,docs,faer,launch_trace" -- -D warnings
unset CUDARC_CUDA_VERSION
# feature/version-source probes without the env var (nvcc 13.4 on this machine)
step check_cuda_12060     cargo check -p rstsr-cuda --features cuda-12060
step check_cuda_dyn13040  cargo check -p rstsr-cuda --features dynamic-linking,cuda-13040
step check_facade_noenv   cargo check -p rstsr --features cuda,cutensor,linalg,sci,faer,dlpack
step check_facade_nodefault cargo check -p rstsr --no-default-features --features cuda
# the fixed-point matmul path must be gated on the 13.x bindings
step check_matmul_nofp    env CUDARC_CUDA_VERSION=12060 cargo check -p rstsr-cuda --features launch_trace
echo "=== [$(date +%T)] ALL STEPS DONE" > "$OUT/ALL-DONE"
echo "=== [$(date +%T)] ALL STEPS DONE"

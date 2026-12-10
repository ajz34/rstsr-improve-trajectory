#!/usr/bin/env bash
# Review gates for rstsr branch 261209/cuda-linalg-rest (head c173480d).
# Sequential on purpose: one cargo lock, one GPU. Every step logs its exit code.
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
step fmt                  cargo fmt --all -- --check
step linalg_traits        cargo test -p rstsr-linalg-traits --lib
step native_impl          cargo test -p rstsr-native-impl --lib
step core_lib             cargo test -p rstsr-core --lib
step blas_traits          cargo test -p rstsr-blas-traits
step cuda_lib             cargo test -p rstsr-cuda --lib
step cuda_entry_develop   cargo test -p rstsr-cuda --test entry_develop -- --test-threads=1
step cuda_entry_linalg    cargo test -p rstsr-cuda --test entry_linalg_cuda -- --test-threads=1
step cuda_entry_row       cargo test -p rstsr-cuda --test entry_row_cuda -- --test-threads=1
step openblas_linalg_func cargo test -p rstsr-openblas --test tests_linalg_func --features linalg -- --test-threads=1
step clippy_cuda          cargo clippy -p rstsr-cuda --all-targets --features "alloc_trace,cutensor,docs,faer,launch_trace" -- -D warnings
step clippy_workspace     cargo clippy --workspace --all-targets --all-features --exclude rstsr --exclude rstsr-cuda -- -D warnings
echo "=== [$(date +%T)] ALL STEPS DONE"

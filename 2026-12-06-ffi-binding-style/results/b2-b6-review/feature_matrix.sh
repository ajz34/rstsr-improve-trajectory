#!/bin/bash
# D17 feature matrix: the combinations the CI workflow does not build
# (link mode with all module features, dynamic_loading without ilp64, lp64_as_int,
# no default features). Run from anywhere; clippy with -D warnings.
cd ~/rstsr_pack/rstsr-ffi
run() { # crate, label, args...
  local c=$1; shift; local label=$1; shift
  out=$(cargo clippy -q -p "$c" "$@" -- -D warnings 2>&1); rc=$?
  printf '%-18s %-58s rc=%s\n' "$c" "$label" "$rc"
  if [ $rc -ne 0 ]; then echo "$out" | grep -E '^(error|warning)' | sort | uniq -c | head -n 6; fi
}
run rstsr-mkl-ffi "link + all modules" --no-default-features --features blas,cblas,lapack,lapacke
run rstsr-mkl-ffi "dyn + all modules (no ilp64)" --no-default-features --features dynamic_loading,blas,cblas,lapack,lapacke
run rstsr-mkl-ffi "link + ilp64 + all modules" --no-default-features --features ilp64,blas,cblas,lapack,lapacke
run rstsr-mkl-ffi "dyn + lp64_as_int" --features dynamic_loading,lp64_as_int
run rstsr-mkl-ffi "link + lp64_as_int + all modules" --no-default-features --features lp64_as_int,blas,cblas,lapack,lapacke
run rstsr-mkl-ffi "no features" --no-default-features
run rstsr-aocl-ffi "link + all modules" --features flame,lapacke
run rstsr-aocl-ffi "dyn + all modules (no ilp64)" --features dynamic_loading,flame,lapacke
run rstsr-aocl-ffi "link + ilp64 + all modules" --features ilp64,flame,lapacke
run rstsr-aocl-ffi "dyn + lp64_as_int" --features dynamic_loading,lp64_as_int
run rstsr-aocl-ffi "no features" --no-default-features
run rstsr-blis-ffi "link + all modules" --features flame
run rstsr-blis-ffi "dyn + all modules (no ilp64)" --features dynamic_loading,flame
run rstsr-blis-ffi "link + ilp64 (no flame)" --features ilp64
run rstsr-blis-ffi "no features" --no-default-features
run rstsr-blis-ffi "x86_64 off, link" --no-default-features --features lapack
run rstsr-blis-ffi "x86_64 off, dyn" --no-default-features --features dynamic_loading,lapack
run rstsr-kml-ffi "link + ilp64" --features ilp64
run rstsr-kml-ffi "dyn (no ilp64)" --features dynamic_loading
run rstsr-kml-ffi "kblas off, link" --no-default-features --features lapack
run rstsr-kml-ffi "kblas off, dyn" --no-default-features --features dynamic_loading,lapack
run rstsr-kml-ffi "no features" --no-default-features
run rstsr-accelerate-ffi "dyn (no ilp64)" --features dynamic_loading
run rstsr-accelerate-ffi "link + ilp64" --features ilp64
run rstsr-accelerate-ffi "no features" --no-default-features
echo MATRIX-DONE
# expected on 2026-12-07: all rc=0 except rstsr-kml-ffi with `kblas` off (pre-existing
# unused imports in the hand-written src/kml_types.rs)

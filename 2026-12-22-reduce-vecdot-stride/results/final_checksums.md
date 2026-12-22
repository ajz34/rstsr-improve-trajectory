# Checksum cross-check

Deterministic shared data (`bench_py/common.py::data_values` == `bench/src/spec.rs::data_f64`); weighted checksums `sum(v*w)`, `scale=sum(|v|*w)`. Tolerance on `|s_t - s_r| / max(scale)`: `1e-12` for integer-valued ops (`argmax`, `count_nonzero`; weighted sums are f64-rounded), `1e-4` for f32 float outputs, `1e-9` for f64; full `sum` checksums are compared against `n * 1e-6` (f32) / `n * 1e-12` (f64) to allow for accumulation over n cancelling terms.

compared: 274 ok, 1 mismatched; rstsr refused: 0; no torch reference: 2

| case | op | dtype | rstsr checksum | torch checksum | rel diff |
| --- | --- | --- | ---: | ---: | ---: |
| sum_gapped_ax02 | sum | f32 | 1.708849819e+01 | 1.717286252e+01 | 2.02e-04 |

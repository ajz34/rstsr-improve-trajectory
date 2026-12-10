---
name: hiprc-dtk-26100-facts
description: DTK 26.10 evaluation for hiprc on 2026-12-10 — HIP 7.2 fork, mixed math libraries, no DCU on this host, alias vs separate binding variant
metadata:
  type: reference
---

Measured 2026-12-10 from `DTK-26.10-Ubuntu24.04-x86_64.tar.gz` (extracted
under `/home/a/dtk/dtk-26.10/dtk-26.10`); report:
`rstsr-improve-trajectory/2026-12-10-hiprc-dtk-support/`.

- DTK 26.10 is Hygon's ROCm 7.2 adaptation (HIP `7.2.26365`, branch
  `dtk-26.04.2`, rocm-core 7.2.3), not ROCm 26.10. Feature spelling is
  `dtk-26100` for 26.10 (`dtk-26040` for 26.04). Never feed `26.10` to
  `node_for_rocm`: it selects `rocm-10020`.
- No DCU on this host: DTK libs load, but `hipInit`/`hipGetDeviceCount`
  return 100 (`hipErrorNoDevice`); all evidence is compile/ABI/symbol only.
- DTK has 13 hiprc modules (`roctx` included) but lacks hiptensor, hipfile,
  hipsparselt, rocprofiler-sdk, and hipblas-common headers.
- HIP is near-superset: device props are `hipDeviceProp_t_v2` (108 fields,
  `int gcnArch`, 1480 B) / `hipGetDeviceProperties_v2`; ROCm's `R0600`
  (107 fields, 1472 B) is not exported. `hipCtxGetApiVersion` takes `int*`.
  hipFFT `hipXtDesc_t` has an extra `outsize[64]`; hipBLASLt FP8 fields are
  `data` not `__x`.
- Math versions are mixed: hipBLASLt 0.10.0 vs ROCm 1.2.2, hipSOLVER 1.6.0
  vs 3.2.0, rocSOLVER 3.20.0 vs 3.32.0, MIOpen 2.19.0 vs 3.5.1; rocBLAS
  5.2.0 lacks the three `rocblas_*_gemm_kernel_name` exports.
- Bindgen + `cargo check --lib --examples` succeed for all 13 present modules
  with DTK-generated sys, two reuse-table additions, and an `R0600 -> _v2`
  shim; only the shape-regression test fails. Recommended design is a
  separate DTK binding variant, not a `dtk-* = ["rocm-07020"]` alias.

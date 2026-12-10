# 2026-12-10 — hiprc × DTK 26.10 compatibility evaluation

Feasibility study for making hiprc work on Hygon DCU hardware
through DTK (Hygon's DCU Toolkit), without changing the real hiprc checkout.
The detailed report is [REPORT.md](REPORT.md); the measured tables are in
[data/](data/).

## Question

The user wants a second HIP toolkit line, analogous to the existing
`rocm-*` features (`rocm-07020`, `rocm-10020`, ...), for DTK — for example
`dtk-26040` or `dtk-26100`. What differs between DTK and ROCm, and how hard
would it be to add?

## Subject

| repo | branch | commit | changes |
| --- | --- | --- | --- |
| `hiprc` (`RESTGroup/hiprc`) | `main` | `ddd08c2` | none in the real checkout |

All experiments ran in a scratch copy at `/home/a/dtk/hiprc-dtk-eval`; the
real tree stayed clean. The DTK headers were exposed to the generator through
a one-line manifest that labels them `7.2.4`; that is an evaluation hack, not
a proposed design.

## Environment

- Host: 2 × gfx1201 (Radeon iGPU + RX 9070), ROCm 10.2 at `/opt/rocm/core-10.2`.
- No DCU: DTK loads, but `hipInit` / `hipGetDeviceCount` return `100`
  (`hipErrorNoDevice`), so all conclusions are compile-time, ABI, and symbol
  analysis. No DTK kernel was executed.
- DTK: `DTK-26.10-Ubuntu24.04-x86_64.tar.gz` (3.5 GB), extracted to
  `/home/a/dtk/dtk-26.10/dtk-26.10` (16 GB). DTK 26.10, HIP `7.2.26365`
  (`dtk-26.04.2` branch), ROCm headers 7.2.3, math libraries at mixed
  upstream versions (hipBLASLt 0.10.0, rocSOLVER 3.20.0, MIOpen 2.19.0,
  rocBLAS 5.2.0, ...).

## TL;DR

1. **DTK is not ROCm 26.10.** DTK 26.10 is a Hygon repackaging of a ROCm 7.2
   stack (the release notes say "ROCm 7.2 + CUDA 12.9 adaptation") with a
   forked HIP runtime and older math libraries. Its HIP is `7.2.26365`,
   githash `0599bcb4` (not a public ROCm commit), branch `dtk-26.04.2`; this
   is a Hygon fork, not an official 7.2.3 build. Its feature name should be
   `dtk-26100` if the package version is used (`26 * 1000 + 10 * 10`), or
   `dtk-26040` for the 26.04 line. It must not be fed to `node_for_rocm`.
2. **Bindgen and compilation work.** Generated bindings for all 13 DTK-present
   modules (`hip`, `hiprtc`, `hipblas`, `hipblaslt`, `hipfft`, `hiprand`,
   `hipsolver`, `hipsparse`, `rocblas`, `rocsolver`, `miopen`, `rccl`,
   `roctx`) compile hiprc's library and examples against DTK headers after two
   small generator reuse fixes and two compile-only shims. The one module
   not generated from DTK is the internal `hipblas_common` type set, which
   DTK does not ship; the scratch build reuses the ROCm version (the base
   enum values match). The only remaining compile failure is the
   shape-regression test (`hipCtxGetApiVersion` signedness; hipBLASLt FP8
   field names).
3. **The ABI is close but not identical.** The important differences are
   `hipDeviceProp_t_v2`/`hipGetDeviceProperties_v2` versus
   `hipDeviceProp_tR0600`/`hipGetDevicePropertiesR0600` (DTK does not export
   the latter), a different `hipXtDesc_t` layout, missing
   `rocblas_{s,d,h}gemm_kernel_name`, hipBLASLt 0.10 / MIOpen 2.19 APIs, and
   DTK-only Hygon extensions (183 `hip*` functions, mostly `_spt` launch and
   green-context variants).
4. **A feature alias is not enough for production.** `dtk-26100 =
   ["rocm-07020"]` would compile, but `HipContext::device_properties()` would
   call a symbol DTK does not export, and the ROCm 7.2.4 header contract
   would be a lie for the older math libraries. It is useful only as a
   smoke-test spike.
5. **ROCm 7.2.3 vs 7.2.4 is a non-event in the headers.** The official
   snapshots have 307 files each; only three differ (`hip_version.h` git
   hash, MIOpen compiler paths, ROCTracer union order), and all 13 raw
   binding files are byte-identical. `rocm-07020` covers both patch
   releases; do not add `rocm-07023`.
6. **Recommended shape: a separate toolkit/binding variant**, not a new
   `ABI_NODES` entry. Estimated 2–3 weeks for a credible experimental path
   (header snapshot, generation, feature/detection, normalized device
   properties, compile-only CI), plus hardware validation on gfx906/928
   before claiming support. No code was changed in hiprc.

## Results at a glance

| module | DTK version | ROCm 7.2.4 | binds | used fns missing |
| --- | --- | --- | --- | --- |
| hip | 7.2.26365 | 7.2.53211 | yes | 1 (`hipGetDevicePropertiesR0600`) |
| hiprtc | 7.2.26365 | 7.2.53211 | yes | 0 |
| hipblas | 3.2.0 | 3.2.0 | yes | 0 |
| hipblaslt | 0.10.0 | 1.2.2 | yes | 0 |
| hipfft | 1.0.22 | 1.0.22 | yes | 0 |
| hiprand | 3.1.0 | 3.1.0 | yes | 0 |
| hipsolver | 1.6.0 | 3.2.0 | yes | 0 |
| hipsparse | 4.2.0 | 4.2.0 | yes | 0 |
| rocblas | 5.2.0 | 5.2.0 | yes | 3 (`*_gemm_kernel_name`) |
| rocsolver | 3.20.0 | 3.32.0 | yes | 0 |
| miopen | 2.19.0 | 3.5.1 | yes | 0 |
| rccl | 2.27.7 | 2.27.7 | yes | 0 |
| roctx | — | — | yes | 0 |

`used fns missing` compares the symbols hiprc's hand-written code references
with the symbols actually exported by the DTK library. DTK lacks
`hiptensor`, `hipfile`, `hipsparselt`, `rocprofiler-sdk`, and the
`hipblas-common` headers.

In [data/modules.tsv](data/modules.tsv), `yes*` means "compiled in the scratch
copy against DTK-generated `sys` with the two reuse patches and the `_v2`
shim". It is not a real hiprc feature and it was not executed on DCU
hardware.

## Conclusion

DTK support is technically feasible but is a toolkit port, not a version bump.
The cheapest defensible path is a separate generated binding variant selected
by a `dtk-*` feature, with DTK-specific detection and a normalized
`R0600`/`_v2` device-properties mapping. Do not add DTK to the ROCm ABI-node
list and do not ship `dtk-*` without DCU hardware validation.

## Artifacts

- [REPORT.md](REPORT.md) — full findings, design options, effort, risks.
- [data/modules.tsv](data/modules.tsv) — per-module compatibility matrix.
- [data/api-diff.md](data/api-diff.md) — function-set differences per module.
- [data/rocm-7.2.3-vs-7.2.4.md](data/rocm-7.2.3-vs-7.2.4.md) — follow-up:
  official ROCm 7.2.3 vs 7.2.4 header and binding comparison.
- [data/rocm-7.2.3-7.2.4-header.diff](data/rocm-7.2.3-7.2.4-header.diff) —
  the three-file header diff.
- [data/commands.md](data/commands.md) — exact reproduction commands and
  observed outputs.
- [patches/](patches/) — the evaluation-only generator and sys changes.
- [probe/load_dtk_libs.py](probe/load_dtk_libs.py) — runtime library-load
  probe.

## Update log

- 2026-12-10: directory created; DTK 26.10 unpacked, headers ingested,
  bindings generated, library/examples compiled, symbol and runtime probes
  run. No hiprc edits.
- 2026-12-10 (follow-up): fetched official ROCm 7.2.3 headers with
  `scripts/fetch-rocm-headers.sh`; compared 7.2.3 vs 7.2.4 headers and
  generated bindings. No DTK package downloaded.

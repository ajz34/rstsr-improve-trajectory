# Xgeev numerical probe

Throwaway, bounded cudarc-only probe for CUDA 13.4
`cusolverDnXgeev` / `cusolverDnXgeev_bufferSize`. It does not modify or call
RSTSR, benchmark, sweep, commit, push, or open a PR.

Sources read:

- `/usr/local/cuda/include/cusolverDn.h` (GEEV declarations)
- `/home/a/Git-Others/CUDALibrarySamples/cuSOLVER/Xgeev/cusolver_Xgeev_example1.cu`
- `/home/a/Git-Others/CUDALibrarySamples/cuSOLVER/Xgeev/cusolver_Xgeev_example2.cu`
- `/home/a/Git-Others/CUDALibrarySamples/cuSOLVER/Xgeev/cusolver_Xgeev_example3.cu`
- `/home/a/Git-Others/cudarc` 0.19.10 (`src/cusolver/sys/mod.rs`, Xgeev at 5114/5131)

## Run

From this directory:

```sh
CUDARC_CUDA_VERSION=13040 \
LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-} \
cargo run --release
```

`cargo run --release` may also be used; the explicit version variable
documents the intended toolkit pin. All matrices are 3x3, all device
allocations are workspace-sized, and no fuzzing is performed. The output is
line-oriented evidence; `SUMMARY unexpected_case_failures=0` is the numerical
pass gate. The bounded host-workspace section poisons and reuses one pinned
buffer across two same-stream calls before the final synchronize, and reports
whether either call left device work pending. On this host at n=64 both calls
returned with the stream already complete, so the stronger pending-overlap
case was not observed.

## Coverage

- Real f32/f64: both split real WR/WI and promoted complex W storage, real VR.
- Complex c32/c64: complex A/W/VR.
- `jobvl=N`, `jobvr=N/V`; VL is null; VR is null for N.
- Tight and `n+2` padded leading dimensions; VR padding sentinels.
- Null-vs-valid pointer workspace queries.
- Known real 3x3 fixture with eigenvalues `10`, `-4i`, `+4i`, paired-column
  sign and reconstruction checks.
- Invalid `lda<n` query and one invalid compute call with pre-poisoned info.
- Query host/device sizes; bounded host-workspace poison/reuse evidence.

The real padded-VR `padding_ok` flag compares real sentinels with imaginary
part zero; the earlier apparent failure was a probe checker bug, not a vendor
padding write.

## Measured result (2026-12-15)

Environment: RTX 5070 Laptop GPU (sm_120), CUDA 13.4.92, cuSOLVER 12.3.4
(`cusolverGetVersion=12304`), cudarc 0.19.10 dynamic loading.

- Both symbols resolved through successful calls. All f32/f64/c32/c64
  `jobvl=N`, `jobvr=N/V` tight and padded cases returned success with
  `info=0`. Null unrequested outputs were accepted.
- Real A accepted both split real `WR/WI` and promoted complex `W`; complex
  kinds used native complex W. Real VR remained real in all cases.
- The known fixture returned `+4i`, `-4i`, `10` with positive-imaginary
  column first. VR columns were `(1,0,0)`, `(0,-1,0)`, `(0,0,1)` up to
  normalization, and both real reconstruction residuals were exactly zero
  in the printed host calculation. Complex residuals were `9.881e-7` (c32)
  and `1.448e-15` (c64).
- Workspace query results were independent of null versus valid pointers.
  At n=3, device/host bytes were f32 `3072/512` (N), `3584/512` (tight V),
  `4096/512` (padded V); f64 `5632/1024`, `6144/1024`, `6144/1024`;
  c32 `5632/1024`, `6144/1024`, `6144/1024`; c64 `11264/1536`,
  `12288/1536`, `12288/2048`. Padded c64 host workspace grew; the other
  measured padded cases did not.
- VR padding sentinels were untouched for every dtype. The earlier real
  `padding_ok=false` was solely the checker comparing a real sentinel's
  zero imaginary part against `-9876`.
- Negative `jobvl=V` with null VL returned `INTERNAL_ERROR` at query time
  for every dtype; no compute was attempted. Query with `lda<n` returned
  `INVALID_VALUE`. One compute with `lda=2<n=3` returned `INTERNAL_ERROR`
  and left pre-poisoned `info=-12345`, W, and VR unchanged.
- At c64 n=64, device/host workspace was `329216/207360` bytes. Poisoning
  the pinned host workspace immediately after return and reusing it across
  calls left W/VR bit-identical to a clean run. Events recorded immediately
  after each call were already complete, so no pending-device overlap was
  observed; this is not a general asynchronous-lifetime guarantee.

Full output: `../../data/xgeev-run.log`. No RSTSR implementation, benchmark,
sweep, commit, push, or PR was produced.

This is evidence, not a reusable implementation. Vendor workspace lifetime
is not documented by the sample; the poison/reuse result is an empirical
observation on this host, not a general lifetime guarantee.

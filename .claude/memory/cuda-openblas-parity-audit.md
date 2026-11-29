---
name: cuda-openblas-parity-audit
description: 2026-11-29 CUDA-branch vs OpenBLAS parity/PR-readiness audit at 7780d50 — five merge blockers (pinned-host uninit UB, no-nvcc clippy/docs.rs, red linspace test, facade faer edge) plus one release blocker (publish/docs.rs plan); rank-3 middle-axis reduction refusal is deferred; 106 OpenBLAS-only device traits.
metadata:
  type: project
---

Audit of rstsr `261021/cuda` @ `7780d50` vs `origin/main` @ `57e07ba`
(2026-11-29), in `2026-11-29-cuda-openblas-parity/` (`README.md`, `PARITY.md`,
`PR-READINESS.md`, `data/trait-diff.md`). Verdict: not ready as-is; five merge blockers, one
release blocker, and one deferred limitation.

- Trait surface: OpenBLAS 272 unique (247 non-std/auto), CUDA 171 (143), 141 common,
  106 OpenBLAS-only (13 host/alias, 26 BLAS/LAPACK driver, 38 linalg, 29 core ops),
  2 CUDA-only (`CudaSyncAPI`, `DeviceExtTensordotAPI`).
- Blockers: (1) safe `PinnedBuffer::alloc`/`to_vec` read uninit (`bool` UB); (2) upstream
  `clippy.yml` runs `--all-features` with no `CUDARC_CUDA_VERSION` and cudarc panics
  without nvcc (fix: env `12060`; full workspace clippy then passes); (3) `rstsr` docs.rs
  features add `cuda`/`cutensor` → same panic (drop them); (4) `regression_linspace_bitwise`
  red under repo `-fp-contract=fast`: CPU fuses `start + i*step`, CUDA uses separate
  `__dadd_rn`/`__dmul_rn`, CUDA matches NumPy 33/33; 13/33 f64 and 14/33 f32 differ (max
  abs 4.44e-16 / 2.38e-7); (5) default `rstsr` (faer) + `cuda` cannot
  `DeviceFaer -> DeviceCuda` because `rstsr/Cargo.toml` `faer` omits `rstsr-cuda?/faer`;
  (6) `rstsr-cuda` publishable but no docs.rs/no-nvcc plan.
- Deferred by owner (2026-11-29): rank-3 middle-axis reduction geometry
  (`sum(axis=1)` on `[2,3,4]` refused by `reduce_plan.rs:315`, docs claim axes work);
  implementation out of this PR, but the limitation still needs disclosure/test.
- Should-fix highlights: ColMajor einsum hardcodes C-order; `set_index` writes on the
  allocation stream without ordering; `var/std` device-trait signature break (no changelog);
  doctests 9/14 without libcutensor and not in CI; `test_cuda_prelude` panics on GPU without
  libcutensor; absent `neg`/`array_index`/`mask_fill`/`allclose`/linalg not in the absent
  list; ADR-0012 `tests/README.md` missing.
- Healthy: 340/341 hardware tests; 152 lib, core 198, entry_row 669; fmt clean; clippy with
  the pin; matmul arg derivation/cuTENSOR RAII careful.

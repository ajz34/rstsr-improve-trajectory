---
name: cuda-openblas-parity-audit
description: 2026-11-29 CUDA-branch vs OpenBLAS parity/PR-readiness audit, now at f06bd2c, with S3 deferred by owner (no changelog edit) — fixed pinned-host uninit UB, no-nvcc clippy/docs.rs, facade faer edge, linspace tolerance, CUDA docs/release packaging, scalar set_index ordering, ColMajor einsum/tensordot allocation, and the cutensor doctest/prelude-test failures; rank-3 middle-axis reduction refusal deferred; 106 OpenBLAS-only device traits; 343/343 hardware tests.
metadata:
  type: project
---

Audit of rstsr `261021/cuda` @ `f06bd2c` (S3 deferred by owner, no changelog edit) vs
`origin/main` @ `57e07ba`, in `2026-11-29-cuda-openblas-parity/` (`README.md`, `PARITY.md`,
`PR-READINESS.md`, `data/trait-diff.md`). Verdict: known merge/release blockers are fixed;
B4 is a deferred owner-accepted limitation; should-fix items remain. No PR was pushed/opened.

- Trait surface: OpenBLAS 272 unique (247 non-std/auto), CUDA 171 (143), 141 common,
  106 OpenBLAS-only (13 host/alias, 26 BLAS/LAPACK driver, 38 linalg, 29 core ops),
  2 CUDA-only (`CudaSyncAPI`, `DeviceExtTensordotAPI`).
- Fixed in `355cb25` (B1): `PinnedBuffer::new_f`/`with_flags_f`,
  `DeviceCudaPinned::alloc_f`/`alloc` are now `unsafe fn` with initialization contracts;
  `zeros_f`/`full_f`/`from_vec_f` remain safe. This is a public API break; old safe API read
  uninitialized `Copy` values (e.g. `bool` -> UB). Pinned tests 12/12.
- Fixed in `47127c8` (B2/B3/B6): clippy job pins `CUDARC_CUDA_VERSION=12060`; facade docs.rs
  drops `cuda`/`cutensor`; facade `faer` adds `rstsr-cuda?/faer`, plus a default-feature
  `DeviceFaer <-> DeviceCuda` facade test and CI run. No-nvcc clippy and docs pass.
- Fixed in `ad9c01b` (B5): linspace test compares with 4 eps + exact endpoints; CUDA still
  matches NumPy 33/33, CPU fuses under `-fp-contract=fast`; full suite 341/341.
- Fixed in `d042e27` (S2): `DeviceCuda::set_index` calls `kernel::order_output` on the device execution stream before `h2d_scalar`, so the allocation-stream H2D waits for prior execution work; same-stream remains a pointer-compare no-op and the bounds check is unchanged. Regression `set_index_orders_against_execution_stream` (`tests/test_kernels.rs`) uses a raw execution-stream H2D after a large D2D copy without a published write event; it fails before the fix and passes after. `test_kernels` 55/55.
- Fixed in `a253e18` (S1): `einsum::engine::contig_layout` now takes the device and uses `shape.new_contig(None, dev.default_order())`; `alloc_contig`, `zeros_tensor`, and the scalar zero source use it, so fresh outputs and intermediates honor ColMajor. Tests: new `einsum_outputs_follow_device_default_order` (pairwise, trinary, zero-fill; F-contig assertions and oracle values), `tensordot_col_major_vs_cpu` via `rt::cuda::tensordot`, and `tensordot_zero_extents`; all fail before the fix and pass after. Full suite 343/343 (24 einsum, 55 kernels).
- Deferred by owner after `a253e18` (S3): `CHANGELOG.md` is unchanged. The `var`/`std` device-trait `correction` break (third-party impls must add the last parameter; tensor-level `VarArgs` unchanged) and the CPU `arange` NumPy `_calc_length`/dtype-fill behavior change remain undocumented in the changelog. No compatibility shim; if disclosed, the PR Changed section must carry both. The next release should still be `0.11.0` with core published before `rstsr-cuda`.
- Fixed in `f06bd2c` (S4): all five `einsum` doctests probe `cuda::cutensor_wrap::handle::is_available()` and skip without libcutensor; `tier3-cuda.yml` now runs `cargo test -p rstsr-cuda --doc --release`. 14/14 without the library, 14/14 with it, 14/14 at `CUDARC_CUDA_VERSION=12060`.
- Fixed in `f06bd2c` (S5): `test_cuda_prelude` uses `einsum_f` and treats `UnImplemented` as a skip, while still running the facade signature checks. 1/1 without libcutensor (skip), 1/1 with it (executes).
- Fixed in `50a1a08` (B7): `rstsr-cuda` readme; `docs` feature pins cudarc CUDA 12.6;
  `build.rs` honours `CARGO_FEATURE_DOCS`; docs.rs metadata; release workflows pin
  `CUDARC_CUDA_VERSION=12060`. CUDA docs build without nvcc. Full `cargo package` verification
  still hits published-core version skew until the release bumps/publishes core first.
- Deferred by owner: rank-3 middle-axis reduction geometry (`sum(axis=1)` on `[2,3,4]`
  refused by `reduce_plan.rs:315`, docs claim axes work); implementation out of this PR, but
  the limitation still needs disclosure/test.
- Should-fix highlights: `neg`/`array_index`/`mask_fill`/`allclose`/linalg not in the absent list;
  ADR-0012 `tests/README.md` missing; S6-S9 remain.
- Verification after fixes: 343/343 hardware, 152 lib, facade default 2/2, pinned 12/12;
  fmt clean; full workspace clippy with nvcc hidden; docs without nvcc. Doctests 14/14 and
  `test_cuda_prelude` 1/1 with and without libcutensor. Branch is 41 commits ahead of fork
  `ajz34/261021/cuda` @ `e80cf67`; no push/PR. S3 remains deferred; S4/S5 are `f06bd2c`.

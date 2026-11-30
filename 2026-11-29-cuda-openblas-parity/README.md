# CUDA backend vs OpenBLAS: parity inventory and PR readiness

Date: 2026-11-29, updated 2026-11-30 (Asia/Shanghai)
Repository: `/scratch/rstsr_pack/rstsr`
Branch: `261021/cuda` @ `f06bd2c`
Reference: `origin/main` @ `57e07ba` ("feat: Schur decomposition and the SciPy matrix functions on the BLAS devices (#177)")
Comparison device: `DeviceOpenBLAS` from `crates-device/rstsr-openblas`, default features (`linalg`, `openmp`)

## The question

The branch is 101 commits ahead of `origin/main` (122 files, +38527 / -261; the non-CUDA part is
17 files, +659 / -261) and adds a 38k-line `rstsr-cuda` crate, a facade feature, a CI workflow,
and several core/CPU changes. This directory asks two things:

1. **Parity**: what does `DeviceCuda` do compared with the reference `DeviceOpenBLAS`, and
   what is absent?
2. **Readiness**: is this branch ready to become one upstream PR, or are there failures,
   design flaws, or integration hazards that should be fixed first?

## Verdict

**The known blocking defects are fixed; S1/S2 are committed, S3 is deferred by the owner (no
changelog edit), S4/S5 are committed in `f06bd2c`, and the branch is ready to ask for upstream
review once the owner accepts the deferred reduction limitation.** It is not pushed
and no PR exists: local `261021/cuda` is 41 commits ahead of `ajz34/261021/cuda` @ `e80cf67`.

| id | issue | status | commit / evidence |
|---|---|---|---|
| B1 | Pinned host `alloc` returned uninitialized memory that safe accessors read as `T` | **fixed** | `355cb25`: uninitialized constructors are now `unsafe`; `zeros_f`/`full_f`/`from_vec_f` stay safe; pinned tests 12/12 |
| B2 | Upstream `clippy.yml` could not build the workspace (cudarc panics without `nvcc`) | **fixed** | `47127c8`: `CUDARC_CUDA_VERSION=12060` added; whole-workspace clippy with `nvcc` hidden passes |
| B3 | `rstsr` docs.rs enabled `cuda`/`cutensor` on a no-toolkit builder | **fixed** | `47127c8`: CUDA features removed from docs.rs; exact docs.rs feature build passes without `nvcc` |
| B6 | Default `rstsr` (`faer`) + `cuda` could not move a `DeviceFaer` tensor to `DeviceCuda` | **fixed** | `47127c8`: `rstsr-cuda?/faer` edge plus facade test and default-feature CI variant; 2/2 facade tests pass |
| B7 | `rstsr-cuda` was publishable but had no docs.rs/release no-toolkit plan | **fixed (packaging)** | `50a1a08`: readme, `docs` feature pinning cudarc 12.6, docs.rs metadata, release-workflow env; docs build without `nvcc` |
| B5 | Bitwise linspace test failed under the repo's `-fp-contract=fast` | **fixed** | `ad9c01b`: 4-epsilon bound with exact endpoints; hardware suite 341/341 |
| B4 | Rank-3 middle-axis reduction geometry is refused | **deferred by owner** | implementation out of this PR; limitation must be disclosed in the PR body, ideally pinned by a test |
| S1 | `einsum`/`tensordot` fresh outputs ignored the device's ColMajor default | **fixed** | `a253e18`: `contig_layout` now uses `device.default_order()`; CUDA-entry and zero-fill tests fail before the fix and pass after |
| S2 | `set_index` scalar H2D ran on the allocation stream without ordering against execution | **fixed** | `d042e27`: `kernel::order_output` before `h2d_scalar`; regression in `test_kernels` fails without the fix and passes with it |
| S3 | `var`/`std` device-trait break and CPU `arange` behavior change were undocumented | **deferred by owner** | no changelog edit; if disclosed, the PR Changed section must carry the break and `arange` change; next release `0.11.0` |
| S4 | Five einsum doctests panicked without libcutensor; doctests absent from CI | **fixed** | `f06bd2c`: examples gate on cutensor availability; tier3 `--doc` step; 14/14 with/without libcutensor and with no visible device |
| S5 | `test_cuda_prelude` panicked on GPU/no-libcutensor hosts | **fixed** | `f06bd2c`: `einsum_f` skips on `UnImplemented`; 1/1 skip without libcutensor and 1/1 executing with it |

B1's fix is a **public API break**: `PinnedBuffer::new_f`/`with_flags_f` and
`DeviceCudaPinned::alloc_f`/`alloc` now require `unsafe` and an initialization contract. That is
intentional (the old safe API was UB); mention it in the PR's "Changed" section.

B7's packaging is fixed, but `cargo package -p rstsr-cuda` still does **not** verify against the
published `rstsr-core 0.10.4`: the branch's core/device-trait changes (`var`/`std` signatures,
`var_correction_factor`, `format_tensor_with_getter`) are unpublished. That is normal release
version skew (release sequencing), not a merge blocker; the release must bump and publish core before the CUDA
crate. With `CUDARC_CUDA_VERSION=12060`, `cargo package --no-verify` succeeds and includes the
readme.

The full blocker/should-fix/note list, with exact commands and logs, is in
[PR-READINESS.md](PR-READINESS.md); B4 is under "Deferred by owner". The parity tables are in
[PARITY.md](PARITY.md).

## Verification (2026-11-30, after the S1/S2/S4/S5 fixes)

| check | result |
|---|---|
| hardware suite: `cargo test -p rstsr-cuda --features "faer cutensor" --tests --release -- --test-threads=1` | **343/343 pass** after S1 (152 lib, 26 cutensor, 13 device, 24 einsum, 55 kernels, 6+15+9+5 matmul, 26 ops_wave, 12 pinned) |
| pinned tests | 12/12 |
| facade default features + `cuda` (`cargo test -p rstsr --features "cuda backtrace row_major" --lib`) | 2/2; includes `DeviceFaer -> DeviceCuda -> DeviceFaer` |
| facade docs.rs features without `nvcc` | pass |
| `rstsr-cuda` docs with `docs cutensor` without `nvcc` | pass; `cutensor_wrap` pages generated |
| whole-workspace clippy, `nvcc` hidden, `CUDARC_CUDA_VERSION=12060` | pass with `-D warnings` |
| `cargo fmt --all -- --check` | clean |
| `cargo package -p rstsr-cuda --allow-dirty --no-verify` | packagable (104 files, readme included) |

The hardware command:

```sh
LD_LIBRARY_PATH=/scratch/rstsr_pack/rstsr-improve-trajectory/2026-11-28-cuda-cutensor-wrap/probe/versions/lib2.7.0:$LD_LIBRARY_PATH \
  cargo test -p rstsr-cuda --features "faer cutensor" --tests --release -- --test-threads=1
```

## Deliverables

| path | contents |
|---|---|
| `README.md` | this file: scope, verdict, verification, environment |
| `PARITY.md` | user-facing capability table, device-trait inventory, CUDA-only capabilities, dtype/exactness/layout restrictions |
| `PR-READINESS.md` | blockers (now resolved), should-fix, notes, evidence commands, PR framing |
| `data/trait-diff.md` | machine-generated three-way trait diff |
| `data/trait-impls-openblas.txt`, `data/trait-impls-cuda.txt` | raw trait lists |
| `scripts/trait_inventory.py` | regenerates the three files above from rustdoc JSON |

## Method

- **Trait inventory**: built rustdoc JSON for `rstsr-openblas` (default features) and
  `rstsr-cuda` (default features) with `RUSTDOCFLAGS="-Z unstable-options --output-format json"`,
  extracted every trait in the `impl` list of `DeviceOpenBLAS` / `DeviceCuda`, removed std/auto
  traits, and diffed the sets. This is a presence check: a trait can be present with narrower
  dtype bounds, so the user-facing table adds the restrictions from the code and docs.
- **Compile probes**: small crates in `/tmp` that call `-a`, `allclose`, `tril`,
  `DeviceFaer -> DeviceCuda` `to_device`, and the CUDA 11.8 `cutensor` feature combination.
  The errors are quoted in `PR-READINESS.md`.
- **Hardware probes**: the full `rstsr-cuda` test suite, a reduction-geometry binary, and the
  facade CI command, on the machine described below.
- **Code review**: device core, matmul/cuBLAS, cuTENSOR, einsum, pinned memory, transfer,
  the bundled core/CPU deltas. Performance was not benchmarked.

## Environment

- GPU: NVIDIA RTX 5070 Laptop, 8 GiB, `sm_120`, driver 595.99.02, CUDA 13.2.
- cuTENSOR 2.7.0 at
  `/scratch/rstsr_pack/rstsr-improve-trajectory/2026-11-28-cuda-cutensor-wrap/probe/versions/lib2.7.0`
  (not on the default loader path).
- Rust: nightly 1.102.0 (active), stable also installed; `rustc`/`cargo` from rustup.
- OpenBLAS 0.3.34 (reference), BLIS 2.0; repo `.cargo/config.toml` force-sets
  `LD_LIBRARY_PATH` to those and sets `-C target-cpu=native -C llvm-args=-fp-contract=fast`.
- The `-fp-contract=fast` flag mattered for B5: it fuses the CPU `linspace` multiply-add into
  an FMA, while the CUDA kernel uses `__dadd_rn(start, __dmul_rn(step, i))` and matches NumPy.
  The test now uses a tolerance and passes; see PR-READINESS §B5.

## Out of scope / not audited

- No performance or memory-bandwidth claims; the benches exist but were not run for this report.
- No multi-GPU peer-to-peer or NVLink testing; the registry is per-ordinal, but only one GPU
  was exercised.
- No CUDA 11.x/12.0 hardware; those pins were compile-tested by the branch's own CI design,
  and the 11.8 feature combination was compile-probed (see N3 in `PR-READINESS.md`).
- `sci` is an optional OpenBLAS feature and is not in the trait comparison.
- The branch was not pushed and no PR was opened while preparing this report.

# CUDA backend vs OpenBLAS: parity inventory and PR readiness

Date: 2026-11-29 (Asia/Shanghai)
Repository: `/scratch/rstsr_pack/rstsr`
Branch: `261021/cuda` @ `7780d50` ("Merge remote-tracking branch 'origin/main' into 261021/cuda")
Reference: `origin/main` @ `57e07ba` ("feat: Schur decomposition and the SciPy matrix functions on the BLAS devices (#177)")
Comparison device: `DeviceOpenBLAS` from `crates-device/rstsr-openblas`, default features (`linalg`, `openmp`)

## The question

The branch is 94 commits ahead of `origin/main` (117 files, +38298 / -258; the non-CUDA
part is 17 files, +659 / -258) and adds a 38k-line `rstsr-cuda` crate, a facade feature,
a CI workflow, and several core/CPU changes. This directory asks two things:

1. **Parity**: what does `DeviceCuda` do compared with the reference `DeviceOpenBLAS`, and
   what is absent?
2. **Readiness**: is this branch ready to become one upstream PR, or are there failures,
   design flaws, or integration hazards that should be fixed first?

## Verdict

**Not yet as-is.** The branch is substantial and much of it is careful (the host-side
kernel-plan tests, the cuBLAS argument derivation, the cross-stream publication model, and
the cuTENSOR RAII layer all hold up under review). But it has four open merge blockers and
one release blocker, plus one deferred limitation and one resolved test fix, and a set of
should-fix gaps. The open blockers are not "polish";
two are red CI paths, one is undefined behavior in a safe public API, and one breaks the
default `rstsr` + `cuda` feature combination.

| id | blocker | evidence | fix size |
|---|---|---|---|
| B1 | Pinned host `alloc` returns uninitialized memory that safe accessors read as `T` | `pinned/buffer.rs:44-71`, `:139-180`; `pinned/device.rs:59-66` | small (zero-fill or `unsafe`/`MaybeUninit`) |
| B2 | Upstream `clippy.yml` cannot build the workspace (cudarc panics without `nvcc`) | `.github/workflows/clippy.yml:26`; cudarc probe | one env line |
| B3 | `rstsr` docs.rs build now enables `cuda`/`cutensor` and fails without a toolkit | `rstsr/Cargo.toml:102`; cudarc panic | one line (drop both features) |
| B6 | Default `rstsr` features (`faer`) + `cuda` cannot move a `DeviceFaer` tensor to `DeviceCuda`; the facade's `faer` feature does not enable `rstsr-cuda?/faer` | compile probe; `rstsr/Cargo.toml:43` | one line |
| B7 | The crate is publishable but `cargo publish` verification builds cudarc on a fresh no-CUDA runner: cudarc panics, and docs.rs for `rstsr-cuda` fails too | `cargo package`/cudarc probe; no `publish=false`; no docs.rs metadata | release decision (pin a cudarc version feature for docs or set the release env) |

`B7` is a release blocker; `B1`-`B3` and `B6` are the four open merge blockers. `B4`
(rank-3 middle-axis reductions) is **deferred by owner decision** on 2026-11-29: the
implementation is out of this PR, but the limitation must still be disclosed (and ideally
pinned by a test). `B5` (the bitwise linspace test) is **fixed in the working tree** on
`261021/cuda`, uncommitted: the assertion is now a 4-epsilon bound with exact start/endpoint
checks, and the full 341-test hardware suite passes. Commit it before opening the PR. The
branch is not pushed to the fork either: local `261021/cuda` is 34 commits ahead of
`ajz34/261021/cuda` @ `e80cf67`, and no upstream PR exists.

The full blocker/should-fix/note list, with exact commands and logs, is in
[PR-READINESS.md](PR-READINESS.md); B4 is under "Deferred by owner" and B5 under "Resolved"
there. The parity tables are in [PARITY.md](PARITY.md).

## Deliverables

| path | contents |
|---|---|
| `README.md` | this file: scope, verdict, method, environment |
| `PARITY.md` | user-facing capability table, device-trait inventory, CUDA-only capabilities, dtype/exactness/layout restrictions |
| `PR-READINESS.md` | blockers, should-fix, notes, evidence commands, recommended PR framing |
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

The hardware test command used for the 341-test run:

```sh
LD_LIBRARY_PATH=/scratch/rstsr_pack/rstsr-improve-trajectory/2026-11-28-cuda-cutensor-wrap/probe/versions/lib2.7.0:$LD_LIBRARY_PATH \
  cargo test -p rstsr-cuda --features "faer cutensor" --tests --release -- --test-threads=1
```

Result after the B5 fix: **341/341 pass**. Before the fix it was 340/341; the only failure was
`test_ops_wave::regression_linspace_bitwise` (see B5). Host-side
`cargo test -p rstsr-cuda --lib` passes 152/152; `cargo test -p rstsr-core
--lib --release` passes 198/198; `cargo test -p rstsr-core --test entry_row_cpu --release`
passes 669/669; `cargo fmt --all -- --check` is clean. Full workspace clippy passes **only
with** `CUDARC_CUDA_VERSION=12060` and `nvcc` absent (that is the B2 fix), and fails without
the pin.

## Out of scope / not audited

- No performance or memory-bandwidth claims; the benches exist but were not run for this
  report.
- No multi-GPU peer-to-peer or NVLink testing; the registry is per-ordinal, but only one GPU
  was exercised.
- No CUDA 11.x/12.0 hardware; those pins were compile-tested by the branch's own CI design,
  and the 11.8 feature combination was compile-probed (see N3 in `PR-READINESS.md`).
- `sci` is an optional OpenBLAS feature and is not in the trait comparison.
- The review is read-only against the main repo; no branch, commit, or PR was created.

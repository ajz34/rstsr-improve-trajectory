# PR readiness: `261021/cuda` → `main`

Assessment of `rstsr` `261021/cuda` @ `f06bd2c` against `origin/main` @ `57e07ba`, on
2026-11-30. The parity data is in [PARITY.md](PARITY.md); this file is the merge/release
audit. **No PR was opened, pushed, or created.**

## Recommendation

**The known blocking defects are fixed; the branch is ready to request upstream review.**
B1-B3, B6, and B5 were fixed on the branch; B7's docs.rs/release packaging now has a
toolkit-free path. S1 and S2 are committed; S3 is deferred by owner (no changelog edit), and
S4/S5 are committed in `f06bd2c`. B4 (rank-3
middle-axis reductions) remains deferred by owner, so the PR must
disclose that limitation and ideally pin its refusal with a test. The remaining should-fix
items (S6-S9) do not individually block a merge, but several are cheap and will be review
comments.

Before opening the PR: decide the B4 disclosure, accept or address the should-fix items, and
let upstream CI run. Note that B1 is a breaking public API change (uninitialized pinned
constructors are now `unsafe`); put it in the PR's "Changed" section.

The branch is not pushed: local `261021/cuda` is 41 commits ahead of the fork remote
`ajz34/261021/cuda` @ `e80cf67`. Opening the PR needs an explicit push and permission.

## Resolved blockers

These were the five merge/release blockers in the original audit. The evidence below is kept
for review; each section starts with the applied fix and its commit.

### B1 — Resolved: safe pinned-memory API no longer returns uninitialized memory (was UB)

**Applied fix (`355cb25`).** `PinnedBuffer::new_f`/`with_flags_f` and
`DeviceCudaPinned::alloc_f`/`alloc` are now `unsafe fn` with explicit initialization
contracts; `zeros_f`/`full_f`/`from_vec_f` remain the safe constructors. Internal conversion
paths and the tests/benchmark were updated to initialize before reading. The pinned suite is
12/12. This is a breaking public API change and belongs in the PR's "Changed" section.

#### Original evidence

**Where.** `crates-device/rstsr-cuda/src/pinned/buffer.rs:44-71` (`new_f`, `with_flags_f`),
`:139-180` (`as_slice_f`, `as_mut_slice_f`, `as_slice`, `as_mut_slice`, `to_vec_f`),
`crates-device/rstsr-cuda/src/pinned/device.rs:59-66` (`alloc_f`, `alloc`).

**What.** `PinnedBuffer::new_f` / `with_flags_f` are **safe** functions that return a buffer
whose elements are uninitialized. `DeviceCudaPinned::alloc_f` and the panicking `alloc` are
safe too. The readers are safe and require only `T: Copy`, which includes `bool` and `char`.
This is safe code:

```rust
let dev = rstsr::rt::cuda::DeviceCudaPinned::new(0).unwrap();
let b = dev.alloc::<bool>(8);   // safe, uninitialized
let v = b.to_vec();             // safe, reads uninit bools -> UB
```

`with_flags_f` has a `# Safety` section telling the caller to initialize, but it is not an
`unsafe fn`; `new_f` has no safety contract at all. `T: Copy` is not enough for an
all-zero-byte representation either (a user type can have no valid zero bit pattern), so a
blanket `memset(0)` is not a complete fix for arbitrary `T`.

**Why it blocks.** This is unsoundness in a public API, not a numeric edge case. It is the
kind of thing an upstream reviewer must reject.

**Fix.** Pick one:
1. Make the uninitialized constructors `unsafe fn` and document the initialization contract;
   keep `zeros`/`full` safe. This is the smallest change but leaks `unsafe` into the public
   pinned API.
2. Return `PinnedBuffer<MaybeUninit<T>>` from uninitialized allocation; make the typed
   readers take/return `MaybeUninit` or require an explicit `assume_init` unsafe call.
3. Zero-fill in `alloc` with a `T: ValidAsZeroBits` bound (the bound already exists for
   `zeros_f`), and make `new_f`/`with_flags_f` unsafe for callers that really want raw
   uninitialized memory. The public `alloc::<T>` path then stays safe for every `T` that has a
   valid zero.

Add a test (or a compile-fail doc test) that the safe path cannot observe uninitialized
bytes.

### B2 — Resolved: upstream `clippy.yml` no longer panics without `nvcc`

**Applied fix (`47127c8`).** The clippy job sets `CUDARC_CUDA_VERSION: "12060"`. With
`nvcc` hidden from `PATH`, whole-workspace
`cargo clippy --all-targets --all-features -- -D warnings` now passes.

**Where.** `.github/workflows/clippy.yml:26` runs

```sh
cargo clippy --all-targets --all-features -- -D warnings
```

with no `CUDARC_CUDA_VERSION` and no CUDA toolkit. `rstsr-cuda` always enables cudarc's
`cuda-version-from-build-system` feature (`crates-device/rstsr-cuda/Cargo.toml:27`), so
cudarc's build script runs `nvcc --version` and panics:

```
thread 'main' panicked at cudarc-0.19.10/build.rs:169:13:
`nvcc --version` failed.
```

Reproduce by hiding `nvcc` and unsetting the pin:

```sh
PATH="$HOME/.cargo/bin:/usr/bin:/bin" env -u CUDARC_CUDA_VERSION \
  cargo check -p rstsr-cuda --lib
```

**Why it blocks.** `clippy` is a required CI job; every PR would be red before review. The
branch's own `tier3-cuda.yml` sets `CUDARC_CUDA_VERSION`, but `clippy.yml` was not updated.

**Fix.** Add the pin to the workflow (validated here):

```yaml
env:
  CUDARC_CUDA_VERSION: "12060"
```

With `PATH` hiding `nvcc`, `CUDARC_CUDA_VERSION=12060 cargo clippy --all-targets
--all-features -- -D warnings` passes for the whole workspace (verified, exit 0). The pin is
only a build-time header/version selection; the job never runs a kernel. A comment in the
workflow should say why the pin is there.

### B3 — Resolved: `rstsr` docs.rs no longer enables CUDA on a no-toolkit builder

**Applied fix (`47127c8`).** `"cuda"` and `"cutensor"` were dropped from the facade docs.rs
feature list. Building the exact docs.rs feature list without `nvcc` passes. CUDA docs are
handled separately by the `rstsr-cuda` docs feature (B7).

**Where.** `rstsr/Cargo.toml:101-103`:

```toml
[package.metadata.docs.rs]
features = ["default", "openblas", "linalg", "sci", "tblis", "dlpack", "cuda", "cutensor"]
```

**What.** docs.rs builds on a machine without `nvcc` or a CUDA driver. Enabling `cuda` pulls
`rstsr-cuda`, whose cudarc dependency panics in its build script exactly as in B2. docs.rs
does not set `CUDARC_CUDA_VERSION`; there is no `DOCS_RS` branch in the build script or in
cudarc. The result is a failed docs.rs build for the umbrella crate, which is worse than
missing CUDA docs.

`rstsr-cuda` itself is also affected (B7): it has no docs.rs metadata and no way to pin the
cudarc version from the docs.rs side.

**Fix.** For this PR, drop `"cuda", "cutensor"` from the facade's docs.rs feature list; the
facade docs keep the CPU devices. If CUDA docs on docs.rs are wanted, add a `docs` feature
that selects an explicit cudarc version (e.g. `cudarc/cuda-12060`) and point docs.rs at it;
that also needs a docs.rs metadata entry for `rstsr-cuda`. Do not ship a docs.rs config that
is known to fail.

### B6 — Resolved: default `rstsr` features + `cuda` can transfer from `DeviceFaer`

**Applied fix (`47127c8`).** The facade `faer` feature now includes `"rstsr-cuda?/faer"`; the
facade test covers `DeviceFaer -> DeviceCuda -> DeviceFaer`, and `tier3-cuda.yml` adds a
default-feature facade run. The default-feature facade test passes 2/2 (with the cuTENSOR
library path set on this machine).

**Where.** `rstsr/Cargo.toml:43`:

```toml
faer = ["rstsr-core/faer", "rstsr-linalg-traits?/faer", "rstsr-sci-traits?/faer",
        "rstsr-openblas?/faer", "rstsr-mkl?/faer", "rstsr-blis?/faer",
        "rstsr-aocl?/faer", "rstsr-kml?/faer"]
```

No `"rstsr-cuda?/faer"`. `rstsr`'s default features include `faer` and `faer_as_default`, so
the default CPU device is `DeviceFaer`; the CUDA crate implements
`DeviceChangeAPI<DeviceCuda>` for `DeviceFaer` only under its own `faer` feature
(`crates-device/rstsr-cuda/src/conversion.rs:105`). The facade's `cuda` feature enables
`rstsr-cuda` but not `rstsr-cuda/faer`.

**What a user sees** with the natural dependency:

```toml
rstsr = { version = "...", features = ["cuda"] }   # default features on
```

```rust
let a = rt::arange_f((0.0, 5.0, 1.0, &DeviceFaer::default())).unwrap();
let d = rt::cuda::device_f(0).unwrap();
let g = a.to_device(&d);   // E0277: DeviceFaer: DeviceChangeAPI<DeviceCuda, ...> not satisfied
```

Probe result (verbatim):

```
error[E0277]: the trait bound `DeviceFaer: DeviceChangeAPI<'_, DeviceCuda, DataOwned<_>, f64, _>` is not satisfied
```

Adding `rstsr-cuda = { ..., features = ["faer"] }` makes the same probe compile; the missing
piece is only the facade feature edge.

**Why it blocks.** It breaks the default-feature first-use path: `rstsr` + `cuda` is the
advertised way to use the backend, and the default CPU device cannot hand a tensor to it.
The branch's own facade CI uses `--no-default-features`, so it never sees this.

**Fix.** Add `"rstsr-cuda?/faer"` to the facade `faer` feature (or make `cuda` imply
`rstsr-cuda/faer`, but the optional-weak edge in `faer` is the correct shape). Add a facade
test that builds with default features + `cuda` and moves a `DeviceFaer` tensor to CUDA; the
current CI command should gain a second variant with default features (at least `--no-run`
without a GPU).

### B7 — Resolved (packaging): `rstsr-cuda` has a toolkit-free docs.rs/release path

**Applied fix (`50a1a08`).** Added the crate readme, a `docs` feature that pins
`cudarc/cuda-12060`, a `CARGO_FEATURE_DOCS` branch in `build.rs`, `[package.metadata.docs.rs]`,
and `CUDARC_CUDA_VERSION=12060` in both release-plz workflows. `cargo doc -p rstsr-cuda
--features "docs cutensor"` with `nvcc` hidden passes and generates the `cutensor_wrap` pages;
`cargo package --allow-dirty --no-verify` succeeds. Full `cargo package` verification still
fails against the published `rstsr-core 0.10.4` because the branch's core/device-trait changes
are unpublished; that is release sequencing, not a merge blocker.

**Where.** `crates-device/rstsr-cuda/Cargo.toml` has no `publish = false`; no
`[package.metadata.docs.rs]`; cudarc's `cuda-version-from-build-system` is always on
(`:27`). `release-plz.toml` does not exclude it; `.github/workflows/release-plz*.yml` run on
`ubuntu-latest` without `CUDARC_CUDA_VERSION` or a toolkit. `rstsr/Cargo.toml` makes
`rstsr-cuda` an optional dependency of the facade, so the crate must be on crates.io for the
facade to publish with the `cuda` feature; `publish = false` alone is not a solution.

**What.**
- A fresh `cargo package -p rstsr-cuda --allow-dirty` on a no-CUDA runner runs cudarc's build
  script and panics (B2), so `cargo publish` verification fails.
- docs.rs for `rstsr-cuda` fails for the same reason; there is no metadata to pin a cudarc
  version.
- `cargo package` verification in this checkout additionally fails against the **published**
  `rstsr-core 0.10.4` with 13 errors (`E0050` on `var_all`/`var_axes`/`std_all`/`std_axes`,
  `E0425 cannot find var_correction_factor`, `format_tensor_with_getter`, plus an unused
  `opt-einsum-path`). That part is normal version skew — the branch's core changes are not
  published — but it means the crate cannot be independently verified/published until the
  workspace version bump; it is also direct evidence of the API break in S3.

**Why it matters.** Merging a new publishable workspace member without a docs.rs/release plan
breaks the next release. This is a release blocker, not a merge blocker: the PR can land with
the plan documented, but the plan must exist before `crate-publish` runs.

**Fix (choose with the maintainer).**
- Add a `docs`/`docsrs` cargo feature that enables an explicit cudarc version feature
  (`cudarc/cuda-12060`) and set `[package.metadata.docs.rs] features = ["docs"]` for both
  `rstsr-cuda` and the facade; verify cudarc prefers the explicit version over
  `cuda-version-from-build-system`.
- Or set `CUDARC_CUDA_VERSION` in the release workflow and accept a `rstsr-cuda` docs.rs page
  that fails (not great for a published crate).
- Or drop the facade's `cuda` feature from published `rstsr` until the CUDA crate has a
  docs/release story; that is a product decision, not a code fix.
- Add a `README.md`/`readme = "README.md"` to `rstsr-cuda` while touching the manifest; the
  crates.io page is currently bare.

## Resolved

### B5 — Resolved: linspace test now compares within a few ulps

**Status (2026-11-29): fixed and committed (`ad9c01b`).** The bitwise assertion is replaced
by a 4-epsilon bound with exact start/endpoint checks; `regression_linspace_close` passes and
the full hardware suite was 341/341 at the original audit (342/342 after S2). The analysis below is the original finding.

**Where.** `crates-device/rstsr-cuda/tests/test_ops_wave.rs:1081-1096`; the crate docs' claim
at `crates-device/rstsr-cuda/src/lib.rs:100` that the tests use `assert_close`/ATOL; the CPU
implementation's comment at `rstsr-core/src/device_cpu_serial/creation.rs:112-115`; the CUDA
kernel comment at `crates-device/rstsr-cuda/src/kernels_ops.rs:525-526`.

**Original failure.** Before the fix, the only red test in the 341-test hardware suite:

```
$ cargo test -p rstsr-cuda --features "faer cutensor" \
    --test test_ops_wave --release regression_linspace_bitwise -- --nocapture
...
thread 'regression_linspace_bitwise' panicked at .../test_ops_wave.rs:1090:9:
linspace f64 (-2.5, 3.7, 33)
test result: FAILED. 0 passed; 1 failed
```

The test computes `rt::linspace((s, e, n, &DeviceCuda))` and
`rt::linspace((s, e, n, &DeviceCpuSerial))` and asserts that every pair is bitwise equal
(`x.to_bits() == y.to_bits()`). The first two f64 triples pass; the third f64 triple
`(-2.5, 3.7, 33)` fails, so the f32 loop never runs in this test. Running the f32 cases
separately shows that the first two match and the third also differs (14/33, max abs
`2.38e-7`), so fixing only the f64 assertion would just move the failure.

**The arithmetic.** `linspace` computes one step on the host,
`d = (stop - start) / (n - 1)` (`0x3fc8cccccccccccd` here), then one multiply-add per
element, `x_i = start + i*d`. There are two roundings in the separate form:

```
separate:  x_i = round(round(i*d) + start)
fused:     x_i = round(i*d + start)        // one rounding, FMA
```

Both are valid IEEE-754 evaluations of the same expression. The difference is bounded by
roughly one ulp of the intermediate product (about 1e-16 here), so it is a last-bit
difference in absolute terms. When cancellation makes the result tiny, that same absolute
difference is many ulps of the small result (index 13 below), but it is still ~1e-16.
The repository's checked-in `.cargo/config.toml` sets
`-C llvm-args=-fp-contract=fast` (and `-C target-cpu=native`, so FMA is available), which
permits LLVM to contract the CPU expression into `vfmadd...`. The CUDA kernel deliberately
does **not** contract: it emits `__dadd_rn(start, __dmul_rn(step, i))`
(`kernels_ops.rs:506`, `:525-528`), the two-rounding form.

**The actual numbers.** I extracted the 33 bit patterns from three paths for
`(-2.5, 3.7, 33)`:

| path | result |
|---|---|
| CUDA `rt::linspace` (read back) | 33/33 bit-equal to NumPy 2.4.6 |
| NumPy `np.linspace` | reference |
| CPU `rt::linspace` in the test build (`-fp-contract=fast`, `cuda` feature on) | 13/33 differ from CUDA (f64) |
| CPU f32 `rt::linspace`, same build | 14/33 differ (max abs `2.38e-7`); the other two f32 triples match |

The 13 differing positions are 9, 12, 13, 14, 15, 17, 18, 19, 21, 23, 26, 28, 31. Most are
1-4 ulp; the largest absolute difference is `4.44e-16` (at index 21/26/28/31). Index 13 is
the apparent outlier:

```
i=9   CPU bfe8333333333333   CUDA bfe8333333333332   1 ulp   1.11e-16
i=13  CPU 3f93333333333348   CUDA 3f93333333333380   56 ulp  1.94e-16  (x ~ 0.01875)
i=31  CPU 400c0ccccccccccd   CUDA 400c0cccccccccce   1 ulp   4.44e-16
```

Index 13 is *not* a bigger error in absolute terms: near zero the exponent is small, so an
absolute error of ~2e-16 is many ulps of the tiny result. The ULP count is the wrong figure
of merit there; the absolute error is still at the 1e-16 scale. The endpoint is overwritten
with `stop` exactly on both paths, so index 32 is identical.

**Why the CPU can contract even though this is generic code.** The CPU `linspace_impl` is
generic over `T: ComplexFloat`; LLVM contracts after monomorphization/inlining when the
multiply and add end up in one basic block. Whether it does is sensitive to inlining and
feature/codegen context: a minimal standalone build of the same expression can round
separately, while the actual test binary (with `cuda` in the feature graph) contracts. That is
precisely why a bitwise assertion against a CPU oracle is not a stable contract — the oracle's
rounding depends on compiler flags and inlining, not on the device.

**Why the CUDA side is not the bug.** It matches NumPy bit-for-bit on all 33 values; the
explicit non-contracted intrinsics are there to guarantee that. The CPU comment says
"bit-identical to NumPy for float64", which is false in this build: the CPU is the side that
leaves NumPy's rounding, and the CUDA side is the one that matches it. The test chose the CPU
as the oracle and then demanded a property the CPU does not have under the repository's own
flags.

**Options.**

| option | change | trade-off |
|---|---|---|
| **A (recommended)** compare with a tight epsilon bound | replace `to_bits` with `assert!((x-y).abs() <= 4.0 * f64::EPSILON * x.abs().max(y.abs()).max(1.0))` (and the f32 analogue); keep an exact endpoint assertion | small, robust, matches the crate's stated "compare with a tolerance" policy; no production change |
| **B** compare CUDA to a precomputed NumPy bit table | store the 33 expected `u64`s (or the three cases) in the test | exact oracle for CUDA, independent of CPU flags; more verbose and tied to NumPy's `linspace` implementation |
| **C** force the CPU `linspace` to round separately | use `#[inline(never)]` multiply/add helpers (or `black_box`) in `linspace_impl` | makes the current test pass and the CPU comment true for these flags; adds a codegen barrier to a creation path and does not protect against a user's `-ffast-math`; not worth it for this test |
| **D** drop the test / ignore it | remove the bitwise claim | loses coverage of the endpoint and shape logic; not recommended |

**A was chosen** (2026-11-29). It keeps the CUDA kernel untouched, tests the real contract
(same formula, endpoint exact, agreement within a few ulps), and makes the suite match the
docs. Patch sketch for the test:

```rust
let close = |a: &[f64], b: &[f64]| {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.to_bits() == y.to_bits()
                || (x - y).abs() <= 4.0 * f64::EPSILON * x.abs().max(y.abs()).max(1.0)
        })
};
```

Use the `f32` analogue for the second loop, assert `g[n-1].to_bits() == e.to_bits()` for the
endpoint, and rename the test/comment from "bitwise" to "close" (or keep the name and change
its doc). Also correct the two comments that assert CPU separation (CPU `creation.rs:112-115`
and CUDA `kernels_ops.rs:525-526`) and the `lib.rs:100` sentence if it is not accurate for
every test.

**Applied fix (2026-11-29, `ad9c01b`).** `regression_linspace_close` now compares with
`4 * eps * max(1, |x|, |y|)` for both f64 and f32, asserts the first/last elements bitwise,
and the CPU/CUDA comments plus the `lib.rs` sentence were corrected. The test passes on the
RTX 5070; the full suite was 341/341 at the original audit (342/342 after S2).

**If bitwise CPU↔CUDA equality is a real requirement** (it is not stated in the API docs),
then the fix is C or a workspace-wide `-fp-contract=off`, which conflicts with the repo's
performance policy; that is a separate decision, not a blocker for this PR.

## Deferred by owner

### D1 — Rank-3 middle-axis reductions (was B4)

**Owner decision (2026-11-29): defer the implementation; not a merge blocker for this PR.**

The evidence is unchanged. The reduction planner needs the output part to be one row-major
run in shape order (`kernels/reduce_plan.rs:315`); for a C-contiguous `[2, 3, 4]` tensor,
`sum_axes(1)` produces `[2, 4]` with strides `[12, 1]` and fails:

```
sum axes [0]     -> ok shape [3, 4]
sum axes [1]     -> ERR output part is not a row-major run (shape [2, 4], strides [12, 1])
sum axes [2]     -> ok shape [2, 3]
sum axes [0, 2]  -> ERR contracted part is not one contiguous block
sum axes [1, 2]  -> ok shape [2]
```

The same plan backs `prod`, `min`, `max`, `var`, `std`, `l2_norm`, and the arg reductions.
Trailing/leading axis patterns work; a middle axis does not. The `[0, 2]` refusal is pinned
by a unit test; the middle-axis refusal is not.

Implementation (stage/pack the output or contracted part) is deferred. The minimum honesty
work remains — ideally as a small follow-up in the same PR, not as a blocker:
- correct the `lib.rs:49` "all + axes" row and add this to the "Absent, and why" list;
- add a test pinning the `sum(axis=1)` refusal (so the limitation cannot silently change);
- state the limitation in the PR body.

If even that is out of scope, the PR body must still name the unsupported geometry; otherwise
the "partial but honest" bar is not met. No implementation work is required for the PR to
proceed.

## Should-fix

These do not individually block a merge if disclosed, but they will be review comments and
several are cheap.

### S1 — `einsum`/`tensordot` fresh outputs ignored the device's ColMajor default — **fixed (`a253e18`)**

`crates-device/rstsr-cuda/src/einsum/engine.rs:169-180` now builds every fresh allocation
through `contig_layout(dev, shape)`, which is `shape.new_contig(None, dev.default_order())`.
The signature change also covers `alloc_contig` (the final output and every intermediate),
`zeros_tensor` and the scalar zero-fill source; `contig_layout` is infallible because
`new_contig` validates the shape itself. The user-provided output paths were already
arbitrary-stride and are unchanged.

Regression coverage:
- `einsum_outputs_follow_device_default_order` (`tests/test_einsum.rs`) sets `ColMajor`,
  checks a pairwise and a three-operand output are F-contiguous and not C-contiguous, checks
  values against the naive oracle, and covers the zero-fill (`zeros_tensor`) path.
- `tensordot_col_major_vs_cpu` now calls the CUDA entry `rt::cuda::tensordot` and asserts the
  fresh `[4, 5, 6]` output is F-contiguous; `tensordot_zero_extents` does the same for the
  zero-fill path.
- Before the fix the new assertions fail at the layout check; after it the values and layouts
  pass. `test_einsum` is 24/24 and `test_kernels` is 55/55.

### S2 — `set_index` writes on the allocation stream without ordering against execution — **fixed (`d042e27`)**

`crates-device/rstsr-cuda/src/device.rs:275-286` now calls `kernel::order_output` on the
device's execution stream before delegating to `transfer::h2d_scalar`; the allocation stream
waits for prior execution-stream work, and same-stream calls remain a pointer-compare no-op.
The per-call H2D and its synchronization are unchanged, so the extra cost is one event only
when the two streams differ. The bounds check is unchanged (one host branch, negligible
against the H2D driver calls).

Regression: `set_index_orders_against_execution_stream` in
`crates-device/rstsr-cuda/tests/test_kernels.rs` queues a raw scalar H2D on the execution
stream after a large D2D copy, without a published write event, then asserts that `set_index`
wins. It fails before the fix (`[-1.0, ...]`) and passes after (`[7.0, ...]`). `test_kernels`
is 55/55. The fix was committed after this audit update.

### S3 — Public device-trait break for `var`/`std` and CPU `arange` behavior change — **deferred by owner**

`rstsr-core/src/operators/reduction.rs` replaces the definitions behind the existing
`OpVarAPI`, `OpStdAPI`, `OpVarDtypeAPI`, `OpStdDtypeAPI` names: `var_all`/`var_axes` (and the
dtype forms) gain a `correction: Option<f64>` parameter. This is a **breaking change for
third-party device impls**, not an additive trait. `OpVarAPI`/`OpStdAPI` date from #73;
`OpVarDtypeAPI`/`OpStdDtypeAPI` date from #110 (`f736987`, released in v0.10.0-v0.10.4), so
the break is against released public traits. `cargo package -p rstsr-cuda` against the
published `rstsr-core 0.10.4` fails with `E0050` parameter-count mismatches and
`E0425 var_correction_factor`, which is exactly the break.

**Owner decision: no changelog edit.** The signature break and the `arange` behavior change
remain undocumented in `CHANGELOG.md`; if they are disclosed, the PR Changed section must carry
both and tell third-party device implementors to add `correction` as the last parameter. The
tensor-level `VarArgs { correction }` API is unchanged, and `correction = None` preserves
population variance. A compatibility shim is not feasible: Rust trait methods have no defaulted
arguments, and a second trait would not spare existing impls. The next release should be
`0.11.0`, not `0.10.5`, with `rstsr-core` published before `rstsr-cuda`. The arithmetic itself is
unchanged for `correction=0`, and a randomized check against NumPy found no value differences.

### S4 — Doctests are not in CI and five fail without libcutensor — **fixed in `f06bd2c`**

`cargo test -p rstsr-cuda --doc --release` on a GPU host without libcutensor: **9 passed, 5
failed**, all five were the `einsum` examples in `src/einsum/doc.md`. They called the
infallible `einsum`/`tensordot` after only checking `cuda::is_available()`, not whether
libcutensor was loadable:

```
UnImplemented("cuda einsum: libcutensor is not loadable on this machine (no fallback engine)")
```

**Fix:** every example now probes `cuda::cutensor_wrap::handle::is_available()` and skips before
the infallible call; the page's prose says so. `tier3-cuda.yml` now has a `cargo test -p
rstsr-cuda --doc --release` step after the host-side unit tests, so the doctests compile in CI.
Verified **14/14** without libcutensor, **14/14** with it, **14/14** at the CI pin
`CUDARC_CUDA_VERSION=12060`, and **14/14** with `CUDA_VISIBLE_DEVICES=''` (no visible device).

### S5 — `test_cuda_prelude` panics on a GPU machine without libcutensor — **fixed in `f06bd2c`**

`rstsr/src/lib.rs`'s `test_cuda_prelude` checked `rt::cuda::is_available()` and then called the
infallible `rt::cuda::einsum`. On a GPU host with no loadable libcutensor:

```
test test_cuda_prelude ... FAILED
RSTSR Error: UnImplemented("cuda einsum: libcutensor is not loadable ...")
```

**Fix:** the test calls `rt::cuda::einsum_f`, treats an `UnImplemented` error as a skip
(printing it), runs the value assertions only when the call succeeds, and still executes the
facade signature checks. Verified **1/1** without libcutensor (skip) and **1/1** with
`cuda cutensor` + the library (executes).

### S6 — Missing everyday ops are not disclosed; some are cheap

The crate's "Absent, and why" list (`lib.rs:60-66`) names take/put/mask_select, sort family,
nonzero, tril/triu, dtype scans, unraveled args, allclose, and closures. It does **not** name:

- the entire linalg tier beyond matmul/vecdot/outer/cross/tensordot (38 traits, §2.3 of
  `PARITY.md`);
- `array_index`/`array_index_assign` (`DeviceArrayIndexAPI`);
- `mask_fill` (only `mask_select` is mentioned);
- unary `-` (`OpNegAPI`);
- `pack_tri`/`unpack_tri`;
- consume `%=` and the scalar-on-left shift/rem forms;
- `ext_bitand/or/xor`, `ext_shl/shr`;
- `cumsum_dtype`/`cumprod_dtype` (the row says "cumsum/cumprod (real dtypes)", so the dtype
  variants are arguably implied, but they are absent).

Some are cheap and should be added now: `neg`, `allclose`, `array_index`, `mask_fill`
(kernels/plans exist and the trait is one impl), and the consume `%=`/shift traits. The rest
can stay absent if the PR body lists them with reasons. At minimum, add them to the crate's
absent list — the current text makes the subset look larger than it is.

### S7 — The test suite does not follow the device-entry policy (ADR-0012)

`crates-device/rstsr-cuda/tests/` has ten bespoke files but **no `tests/README.md`**, no
`entry_row_cuda`/`core_func/`, no symlinked shared body, and no CI tier with a GPU runner.
`rstsr-agents/rules/testing.md` lists CUDA as "future, onboards via the device-entry
checklist"; ADR-0012 requires a `tests/README.md` recording divergences and an assigned tier.
The dedicated tests are extensive (341 cases) and are a good base, but a reviewer will ask
for the policy paperwork. At minimum add the README (hardware command, cutensor path,
per-file rationale, known exclusions), state the tier, and add a GPU job when a runner is
available. Onboarding the shared core body is a larger decision; document why it is not done
yet rather than leaving it silent.

### S8 — The `cutensor` cargo feature is a no-op; CUDA 11.8 + `cutensor` fails to compile

`crates-device/rstsr-cuda/Cargo.toml` has `cutensor = []`; the module is gated on the build
cfg `cutensor_bindings`, not on the feature. `rstsr` gated `pub use rstsr_cuda::cutensor_wrap`
on `feature = "cutensor"`. With `CUDARC_CUDA_VERSION=11080` (cutensor bindings compiled out):

```
error[E0432]: unresolved import `rstsr_cuda::cutensor_wrap`
  --> rstsr/src/cuda.rs:14:9
```

The feature docs say it requires CUDA >= 12.0, so a user error is expected, but the failure
is an unresolved import rather than a clear diagnostic, and no CI job pins 11.x to catch it.
Fix: make the feature a real gate with a `compile_error!` ("rstsr/cutensor requires CUDA >=
12.0") when `cutensor_bindings` is false, or expose a stub module with
`is_available() == false`; add a host-only CI check for `CUDARC_CUDA_VERSION=11080` with the
feature off (and on, expecting the clear error).

### S9 — Stale docs and contradictory comments

Several comments state the opposite of the code:

- `crates-device/rstsr-cuda/src/lib.rs:47` — `tensordot (view-only tier)`; the einsum row
  below says the cuTENSOR engine handles tensordot. The "view-only tier" is stale.
- `crates-device/rstsr-cuda/src/registry.rs:152-153` — "Also seeds the process-global flags
  default from the environment on first use." `ordinal_obj` calls `flags::default_flags()`;
  that function reads a static, not the environment (`flags.rs:100-102`).
- `crates-device/rstsr-cuda/src/stream.rs:62-63` — "the device value's stream participates in
  `same_device` strictly." `DeviceCuda::same_device` (`device.rs:208-216`) explicitly does
  **not** compare the stream.
- `crates-device/rstsr-cuda/src/creation.rs:22-23` — says half/complex keep the host
  geometric-doubling path; `is_fill_supported` (`kernels_ops.rs:959-978`) includes both, so
  they take the kernel path.
- `crates-device/rstsr-cuda/src/reduce_ops.rs:51-52` — justifies the missing `allclose` by
  `allclose_axes` being unimplemented on CPU; plain `allclose` is implemented on CPU/OpenBLAS
  and the trait's absence is a separate gap.

Fix the comments/docs; they are the sort of thing a reviewer reads first.

## Notes (not blockers)

- **N1 — ColMajor coverage**: fixed with S1; `einsum_outputs_follow_device_default_order`,
  `tensordot_col_major_vs_cpu`, and `tensordot_zero_extents` now set `ColMajor`.
- **N2 — `ld` clamp accepts overlapping layouts**: `matmul/cublas_args.rs:67` and
  `syrk.rs:64` clamp `ld` to the extent. `Layout::new` rejects overlapping strides
  (`layoutbase.rs:265-344`), so safe code cannot reach this; it is a hardening item for
  unsafe/manual layouts, not a live bug. A debug assertion would close it.
- **N3 — PTX disk cache never revalidates a bad load**: `kernel.rs:312-325` reads a cached
  `.ptx` and passes it to `load_module`; if the load fails, it returns the error instead of
  recompiling. The write is atomic and the key includes `FORMAT_VERSION`/arch, so this needs
  a corrupt/tampered file or a driver that rejects an otherwise valid module. Low priority;
  deleting the cache is the workaround.
- **N4 — `fill_identity` TypeId contract**: `kernels_ops.rs:999-1013` is an `unsafe fn` that
  casts `TC` to `V` after TypeId checks in `try_fill!`; the checks are local and correct
  today, but the function has no `# Safety` doc. Add one if it stays `pub(crate)`.
- **N5 — Multi-GPU / peer access untested**: the registry is per-ordinal, but only one GPU
  was exercised. `DeviceCuda::same_device` compares ordinal+flags+order and not the stream;
  cross-device copies are not part of this audit.
- **N6 — PR size/reviewability**: 122 files, 38k lines, plus a core API break. The user chose
  one PR; keep the commit story readable (CUDA core, matmul, cuTENSOR/einsum, facade/CI,
  core/CPU deltas) and put the scope table in the body. Upstream squash-merges, so the 11
  `DEBUG:`/`temp` subject commits are not a history blocker, but the PR description must not
  read like a work log.

## What is healthy (avoid over-correcting)

- **Hardware suite**: 343/343 pass after the B5, B1, S2, and S1 fixes; 152/152 lib tests,
  plus 26 cutensor-wrapper, 24 einsum, 55 kernel, 13 device-basic, 12 pinned, and the matmul
  form/mode/naive/tiled suites.
- **Host suite**: `rstsr-core` lib 198/198; `entry_row_cpu` 669/669; `cargo fmt --check`
  clean.
- **Clippy**: full workspace `--all-targets --all-features -D warnings` passes with
  `CUDARC_CUDA_VERSION=12060` on a no-`nvcc` PATH (the B2 fix).
- **Rustdoc**: `RUSTDOCFLAGS="-D warnings" cargo doc -p rstsr-cuda --no-deps` passes;
  `cargo doc -p rstsr-cuda --features "docs cutensor"` passes with `nvcc` hidden, including
  the `cutensor_wrap` pages; the facade's exact docs.rs feature list builds without `nvcc`.
- **Matmul argument derivation**: the cuBLAS `ld`/transpose/batch/stride derivation, beta/k=0
  guards, cuBLASLt plan cache, and the driver fallback chain are carefully written and
  tested; the review did not find a numeric bug there.
- **cuTENSOR layer**: the RAII descriptors/plans, per-ordinal plan cache, operand-view
  handling, and the retry ladder (strided assign, materialize) are careful; S1's
  allocation-order issue is fixed in `a253e18`.
- **Core/CPU deltas**: the NumPy `arange` rework matches NumPy 2.4.6 on 6500 randomized
  triples; the `var`/`std` correction arithmetic is identical for `correction=0`; the format
  getter refactor is internal. The API break is real (S3), but the arithmetic is healthy.

## Suggested path to the PR

1. ~~Fix B1 (unsafe/zeroed pinned allocation)~~ — done in `355cb25`; pinned tests 12/12.
2. ~~Fix B2 (CI env) and B3 (docs.rs feature list)~~ — done in `47127c8`; clippy and docs
   pass with `nvcc` hidden.
3. ~~Fix B6 (facade `faer` edge)~~ — done in `47127c8`; default-feature facade test 2/2.
4. ~~Commit B5~~ — done in `ad9c01b`; full hardware suite 341/341.
5. ~~B7 docs.rs/release plan~~ — packaging done in `50a1a08`; the release still has to bump
   and publish core before `rstsr-cuda`, which is normal sequencing.
6. Remaining before opening: add the one-line B4 docs correction and refusal-pinning test if
   the PR should be self-documenting; address the cheap should-fix items (S6/S9), the
   ADR-0012 `tests/README.md` (S7), and the remaining notes as time allows. S2 (`d042e27`)
   and S1 (`a253e18`) are committed; S3 remains deferred by owner (no changelog edit), and
   S4/S5 are committed in `f06bd2c`.
7. Rebase/merge `origin/main` once more, run the hardware suite and no-toolkit clippy, then
   open **one** PR from the fork with the scope/absence table from `PARITY.md` and the test
   matrix. Do not open it as a "draft with red CI"; that wastes the reviewer's first
   impression.

## Verification log (2026-11-29; S2/S1 follow-ups 2026-11-30)

| command | result |
|---|---|
| `cargo test -p rstsr-cuda --features "faer cutensor" --tests --release -- --test-threads=1` (libcutensor 2.7.0 on the test path) | **341/341 pass** before S2 |
| `cargo test -p rstsr-cuda --test test_pinned --features "faer cutensor" --release` | 12/12 |
| `cargo test -p rstsr --features "cuda backtrace row_major" --lib` (default features, libcutensor path set) | 2/2, including `DeviceFaer -> DeviceCuda -> DeviceFaer` |
| `cargo test -p rstsr-cuda --test test_ops_wave --release regression_linspace_close` | 1/1 (f64 + f32) |
| `cargo test -p rstsr-cuda --test test_kernels --release -- set_index_orders_against_execution_stream --exact` | 1/1 with the S2 fix; 0/1 without it |
| full suite after S2: `cargo test -p rstsr-cuda --features "faer cutensor" --tests --release -- --test-threads=1` | **342/342 pass** (152 lib, 26 cutensor, 13 device, 23 einsum, 55 kernels, 6+15+9+5 matmul, 26 ops_wave, 12 pinned) |
| `cargo test -p rstsr-cuda --test test_einsum --release -- einsum_outputs_follow_device_default_order --exact` | 1/1 with the S1 fix; 0/1 without it (layout assertion) |
| `cargo test -p rstsr-cuda --test test_kernels --release -- tensordot_col_major_vs_cpu --exact` | 1/1 with the S1 fix; 0/1 without it (layout assertion) |
| `cargo test -p rstsr-cuda --test test_einsum --release -- tensordot_zero_extents --exact` | 1/1 with the S1 fix; 0/1 without it (zero-fill layout) |
| full suite after S1: `cargo test -p rstsr-cuda --features "faer cutensor" --tests --release -- --test-threads=1` | **343/343 pass** (152 lib, 26 cutensor, 13 device, 24 einsum, 55 kernels, 6+15+9+5 matmul, 26 ops_wave, 12 pinned) |
| `cargo test -p rstsr-cuda --lib` | 152/152 |
| `cargo test -p rstsr-core --lib --release` | 198/198 |
| `cargo test -p rstsr-core --test entry_row_cpu --release` | 669/669 |
| `cargo fmt --all -- --check` | 0 |
| `PATH` without `nvcc`, `CUDARC_CUDA_VERSION=12060`, `cargo clippy --all-targets --all-features -- -D warnings` | 0 (full workspace) |
| `PATH` without `nvcc`, no `CUDARC_CUDA_VERSION`, `cargo check -p rstsr-cuda --lib` | original B2 repro: cudarc build-script panic |
| `PATH` without `nvcc`, no `CUDARC_CUDA_VERSION`, `cargo doc -p rstsr-cuda --no-deps --features "docs cutensor"` | pass; `cutensor_wrap` pages generated |
| `PATH` without `nvcc`, facade docs.rs features (`default openblas linalg sci tblis dlpack`) | pass |
| `cargo package -p rstsr-cuda --allow-dirty --no-verify` with `CUDARC_CUDA_VERSION=12060` | packagable; 104 files, readme included |
| `cargo package -p rstsr-cuda --allow-dirty` (full verification) | still fails against published `rstsr-core 0.10.4` (13 errors; expected version skew, release sequencing) |
| `cargo test -p rstsr-cuda --doc --release` | **14/14** without libcutensor, with it, at `CUDARC_CUDA_VERSION=12060`, and with `CUDA_VISIBLE_DEVICES=''` |
| `cargo test -p rstsr --features "cuda backtrace row_major" --lib test_cuda_prelude` | **1/1** without libcutensor (skip) and **1/1** with `cuda cutensor` + the library (executes) |
| reduction probe on `[2, 3, 4]` | axes 0, 2, [1,2] ok; axis 1 and [0,2] `UnImplemented` (B4, deferred) |
| `linspace(-2.5, 3.7, 33)` f64 CPU vs CUDA | 13/33 bit-differ; max abs 4.44e-16; CPU fuses, CUDA = NumPy 2.4.6 33/33 |
| same, f32 | 14/33 bit-differ; max abs 2.38e-7 |
| minimal `start + i*step` built `-fp-contract=off` vs `fast` | `off` = NumPy/CUDA; `fast` = CPU; 13 diffs |
| `-a` / `allclose` / `tril` compile probes | `OpNegAPI` / `OpAllCloseAPI` / `DeviceCreationTriAPI` missing |
| `rstsr` default features + `cuda`, `DeviceFaer -> DeviceCuda` probe | fixed by `47127c8`; 2/2 facade test |
| CUDA 11.8 + `rstsr/cutensor` probe | E0432 unresolved `cutensor_wrap` (S8) |

# PR readiness: `261021/cuda` → `main`

Assessment of `rstsr` `261021/cuda` @ `7780d50` against `origin/main` @ `57e07ba`, on
2026-11-29. The parity data is in [PARITY.md](PARITY.md); this file is the merge/release
audit. **No PR was opened, pushed, or created.**

## Recommendation

**Do not open the upstream PR yet.** Fix B1-B6 first; decide B7 (release) before the first
release that includes the crate. After that, one PR is defensible: the CUDA crate is large but
coherent, 340/341 hardware tests pass, and the host-side argument/plan logic is careful. The
current state would land a red required CI job, a red docs.rs page, a safe-API UB hole, and a
red hardware test on the maintainer's own GPU.

The branch is also not pushed: local `261021/cuda` is 34 commits ahead of the fork remote
`ajz34/261021/cuda` @ `e80cf67`. Opening the PR needs an explicit push and permission.

## Blockers

### B1 — Safe pinned-memory API reads uninitialized memory (UB)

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

### B2 — Upstream `clippy.yml` is red: cudarc panics without `nvcc`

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

### B3 — `rstsr` docs.rs build is red: cuda/cutensor features added without a toolkit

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

### B4 — Rank-3 middle-axis reductions are refused; docs claim axes work

**Where.** `crates-device/rstsr-cuda/src/kernels/reduce_plan.rs:270` (contracted part) and
`:315` (output part); docs at `crates-device/rstsr-cuda/src/lib.rs:49`.

**What.** The reduction planner needs the output part to be one row-major run in shape order.
For a C-contiguous `[2, 3, 4]` tensor, reducing axis 1 produces `[2, 4]` with strides
`[12, 1]`; `output_step` returns `None` and the call fails. Hardware transcript (release
build, probe `[2, 3, 4]` from `arange`):

```
sum axes [0]    -> ok shape [3, 4]
sum axes [1]    -> ERR  output part is not a row-major run in shape order
                        (shape [2, 4], strides [12, 1])
sum axes [2]    -> ok shape [2, 3]
sum axes [0, 2] -> ERR  contracted part is not one contiguous block
sum axes [1, 2] -> ok shape [2]
mean axes [1]   -> ERR  (same as sum)
mean axes [0, 2] -> ERR
```

The same plan backs `prod`, `min`, `max`, `var`, `std`, `l2_norm`, and the arg reductions;
they inherit the refusal. `sum(axis=1)` is bread-and-butter array code, not an exotic layout.
The docs say reductions work "all + axes", and the "Absent, and why" list does not mention
this. The `[0, 2]` refusal is pinned by a unit test; the middle-axis refusal is not.

**Why it blocks.** Under the agreed bar ("partial but honest"), a documented limitation is
acceptable. The current state is neither complete nor documented: users hit an
`UnImplemented` on an ordinary call after reading that axes are supported.

**Fix.** Either:
- implement the missing geometry: stage/pack the output (or the contracted part) into a
  contiguous scratch buffer, reduce, then scatter back; or
- document the constraint precisely (which axis patterns are supported), add it to the
  absent list, add a test pinning the refusal for `sum(axis=1)`, and put the limitation in
  the PR body. The first is better; the second is acceptable for the first PR if the
  maintainer agrees.

Also update the `lib.rs` coverage row: "all + axes" is false as written.

### B5 — Red hardware test: `regression_linspace_bitwise`

**Where.** `crates-device/rstsr-cuda/tests/test_ops_wave.rs:1081-1096`; the docs' claim at
`crates-device/rstsr-cuda/src/lib.rs:100` that the tests use `assert_close`/ATOL.

**What.** On this machine:

```
$ cargo test -p rstsr-cuda --features "faer cutensor" \
    --test test_ops_wave --release regression_linspace_bitwise -- --nocapture
...
thread 'regression_linspace_bitwise' panicked at .../test_ops_wave.rs:1090:9:
linspace f64 (-2.5, 3.7, 33)
test result: FAILED. 0 passed; 1 failed
```

The test compares the CUDA `linspace` with the CPU `linspace` **bitwise** for
`(-2.5, 3.7, 33)`. The repo's checked-in `.cargo/config.toml` sets
`-C llvm-args=-fp-contract=fast`, so the CPU computes `start + i*step` as an FMA; the CUDA
kernel uses `__dadd_rn(start, __dmul_rn(step, i))` (separate rounding) and matches NumPy.
13 of the 33 elements differ; compiling the CPU reference with `-fp-contract=off` makes the
two bit-identical, confirming the cause is the test oracle, not the CUDA kernel.

This is the only failure in the 341-test hardware suite (340 pass). It is still red, and the
crate docs say tests compare with a tolerance. The test's name and doc comment claim a
bitwise guarantee that the repository's own flags invalidate.

**Fix.** Do not assert bitwise equality against a CPU result whose FP contraction is a build
flag. Either compare with a tight tolerance/ULP bound, compare against a non-fused reference
(e.g. compute the expected values with `f64::mul_add` disabled or a precomputed NumPy table),
or remove the bitwise claim and the test. If a bitwise CPU comparison is important, make the
CPU reference explicit in the test (a small serial loop with separate operations) rather than
calling `rt::linspace` with whatever flags the build uses. Update the "tests use a tolerance"
sentence so it is true for every test.

### B6 — Default `rstsr` features + `cuda` cannot transfer from `DeviceFaer`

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

### B7 — Release path: `rstsr-cuda` is publishable but not buildable on docs.rs/release runners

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

## Should-fix

These do not individually block a merge if disclosed, but they will be review comments and
several are cheap.

### S1 — `einsum`/`tensordot` ignore the device's ColMajor default

`crates-device/rstsr-cuda/src/einsum/engine.rs:178` (`contig_layout`) hardcodes C-order for
every fresh output. `rstsr-tblis` passes `device.default_order() == RowMajor` into
`tblis_einsum_f` (`crates-plugin/rstsr-tblis/src/einsum_impl.rs:177`), so the reference
honors the default. The `rstsr` order-semantics doc says new results follow the device
default order. On a `DeviceCuda` with `set_default_order(ColMajor)`, `einsum`/`tensordot`
return C-contiguous results. Values are correct; layout is not. Fix `contig_layout` to take
the device/order and add a ColMajor test (the suite only tests RowMajor).

### S2 — `set_index` writes on the allocation stream without ordering against execution

`crates-device/rstsr-cuda/src/device.rs:275-282` delegates to `transfer::h2d_scalar`
(`transfer.rs:52-66`), which uses `raw.slice.stream()` (the allocation stream) and
synchronizes only that stream. A kernel on the device's execution stream can still be writing
the same buffer; there is no event wait/publish. The `get_index`/`get_index_mut_ptr` paths
are device pointers (no host sync), so this is specific to the scalar write. Fix by ordering
the write on `storage.device().stream()` (and publishing a write event), or by making
`set_index` explicitly single-stream-only in its docs. The comment already calls it
"debug-grade"; the race is still real.

### S3 — Public device-trait break for `var`/`std` is undocumented

`rstsr-core/src/operators/reduction.rs` replaces the definitions behind the existing
`OpVarAPI`, `OpStdAPI`, `OpVarDtypeAPI`, `OpStdDtypeAPI` names: `var_all`/`var_axes` (and the
dtype forms) gain a `correction: Option<f64>` parameter. This is a **breaking change for
third-party device impls**, not an additive trait. `cargo package -p rstsr-cuda` against the
published `rstsr-core 0.10.4` fails with `E0050` parameter-count mismatches and
`E0425 var_correction_factor`, which is exactly the break. There is no `CHANGELOG.md` entry for the device-trait signature change (the existing
`VarArgs { correction }` entry describes the tensor-layer API from #110, not this layer), nor
for the CPU `arange` behavior change in `rstsr-native-impl`.

Fix: add a changelog entry ("device traits: var/std take `correction`; CPU arange now follows
NumPy `_calc_length` / float arithmetic") and put both in the PR's "Changed" section. If a
compatibility shim is feasible (defaulted argument is not possible in Rust trait methods), do
it; otherwise state the break clearly. The arithmetic itself is unchanged for `correction=0`
and a randomized check against NumPy found no value differences.

### S4 — Doctests are not in CI and five fail without libcutensor

`cargo test -p rstsr-cuda --doc --release` here: **9 passed, 5 failed**, all five are the
`einsum` examples in `src/einsum/mod.rs` (lines 29, 56, 74, 106, 224). They call the
infallible `einsum` after only checking `cuda::is_available()`, not whether libcutensor is
loadable:

```
UnImplemented("cuda einsum: libcutensor is not loadable on this machine (no fallback engine)")
```

The docs say "the examples also need libcutensor on the loader's path", but the examples do
not skip when it is absent. `tier3-cuda.yml` runs `--all-targets --no-run`, which does not
compile doctests, so this is invisible to CI. Fix: make the examples use `einsum_f` and
return early on `UnImplemented` (the pattern the module docs describe), or gate them on a
`cutensor_available` check. Add `cargo test --doc` to the tier3 host job (it passes without a
GPU, so it catches compile errors on CI).

### S5 — `test_cuda_prelude` panics on a GPU machine without libcutensor

`rstsr/src/lib.rs:117-166`; the test checks `rt::cuda::is_available()` at line 134 and then
calls `rt::cuda::einsum` at line 153. On this machine (GPU present, libcutensor not on the
default path):

```
test test_cuda_prelude ... FAILED
RSTSR Error: UnImplemented("cuda einsum: libcutensor is not loadable ...")
test result: FAILED. 1 passed; 1 failed
```

CI passes only because there is no GPU, so the early return fires. This is the same class as
S4: the test needs a cutensor-availability gate, or should call `einsum_f` and skip on
`UnImplemented`. The comment at 122-123 ("the accessor is fallible and never panics") is
about the wrapper, not the einsum call.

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

- **N1 — ColMajor coverage**: no test sets `set_default_order(ColMajor)` before
  `einsum`/`tensordot`; S1 is therefore untested. Add one.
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
- **N6 — PR size/reviewability**: 117 files, 38k lines, plus a core API break. The user chose
  one PR; keep the commit story readable (CUDA core, matmul, cuTENSOR/einsum, facade/CI,
  core/CPU deltas) and put the scope table in the body. Upstream squash-merges, so the 11
  `DEBUG:`/`temp` subject commits are not a history blocker, but the PR description must not
  read like a work log.

## What is healthy (avoid over-correcting)

- **Hardware suite**: 340/341 pass; 152/152 lib tests, plus 26 cutensor-wrapper, 23 einsum,
  54 kernel, 13 device-basic, 12 pinned, and the matmul form/mode/naive/tiled suites. The one
  failure is B5.
- **Host suite**: `rstsr-core` lib 198/198; `entry_row_cpu` 669/669; `cargo fmt --check`
  clean.
- **Clippy**: full workspace `--all-targets --all-features -D warnings` passes with
  `CUDARC_CUDA_VERSION=12060` on a no-`nvcc` PATH (the B2 fix).
- **Rustdoc**: `RUSTDOCFLAGS="-D warnings" cargo doc -p rstsr-cuda --no-deps` passes;
  `cargo doc -p rstsr --features "cuda cutensor"` passes on a machine with a toolkit (the
  docs.rs failure is environmental, not a rustdoc warning).
- **Matmul argument derivation**: the cuBLAS `ld`/transpose/batch/stride derivation, beta/k=0
  guards, cuBLASLt plan cache, and the driver fallback chain are carefully written and
  tested; the review did not find a numeric bug there.
- **cuTENSOR layer**: the RAII descriptors/plans, per-ordinal plan cache, operand-view
  handling, and the retry ladder (strided assign, materialize) are careful; the only layout
  issue is S1.
- **Core/CPU deltas**: the NumPy `arange` rework matches NumPy 2.4.6 on 6500 randomized
  triples; the `var`/`std` correction arithmetic is identical for `correction=0`; the format
  getter refactor is internal. The API break is real (S3), but the arithmetic is healthy.

## Suggested path to the PR

1. Fix B1 (unsafe/zeroed pinned allocation) and add the safe-API test.
2. Fix B2 (CI env) and B3 (docs.rs feature list); confirm clippy and docs on a no-toolkit
   container.
3. Fix B6 (facade `faer` edge) and add the default-feature facade test.
4. Fix B5 (linspace test) and B4 (reduction geometry or a precise documented/tested
   limitation).
5. Decide B7 (docs.rs/release plan for the publishable crate) before the release, not
   necessarily before the PR.
6. Do S1/S2/S4/S5/S6/S9 in the same pass if time allows; they are the likely review
   comments. Add the ADR-0012 `tests/README.md` (S7) and the changelog/API-break note (S3).
7. Rebase/merge `origin/main` once more, run the hardware suite and the no-toolkit clippy,
   then open **one** PR from the fork with the scope/absence table from `PARITY.md` and the
   test matrix. Do not open it as a "draft with red CI"; that wastes the reviewer's first
   impression.

## Verification log (2026-11-29)

| command | result |
|---|---|
| `cargo test -p rstsr-cuda --features "faer cutensor" --tests --release -- --test-threads=1` (with libcutensor 2.7.0 on the test path) | 340/341; only `regression_linspace_bitwise` fails |
| `cargo test -p rstsr-cuda --lib` | 152/152 |
| `cargo test -p rstsr-core --lib --release` | 198/198 |
| `cargo test -p rstsr-core --test entry_row_cpu --release` | 669/669 |
| `cargo fmt --all -- --check` | 0 |
| `PATH` without `nvcc`, `CUDARC_CUDA_VERSION=12060`, `cargo clippy --all-targets --all-features -- -D warnings` | 0 (full workspace) |
| `PATH` without `nvcc`, no `CUDARC_CUDA_VERSION`, `cargo check -p rstsr-cuda --lib` | cudarc build-script panic |
| `cargo test -p rstsr-cuda --doc --release` | 9 passed, 5 failed (all einsum; libcutensor absent) |
| `cargo test -p rstsr --features "cuda backtrace row_major" --no-default-features --lib` | 1 passed, 1 failed (`test_cuda_prelude`, libcutensor absent) |
| `cargo package -p rstsr-cuda --allow-dirty` | fails against published core 0.10.4 (13 errors; expected version skew) |
| reduction probe on `[2, 3, 4]` | axes 0, 2, [1,2] ok; axis 1 and [0,2] `UnImplemented` |
| `-a` / `allclose` / `tril` compile probes | `OpNegAPI` / `OpAllCloseAPI` / `DeviceCreationTriAPI` missing |
| `rstsr` default features + `cuda`, `DeviceFaer -> DeviceCuda` probe | E0277 unless `rstsr-cuda/faer` is added |
| CUDA 11.8 + `rstsr/cutensor` probe | E0432 unresolved `cutensor_wrap` |

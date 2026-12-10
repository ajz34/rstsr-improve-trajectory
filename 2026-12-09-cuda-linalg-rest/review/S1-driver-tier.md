# S1 — driver tier review, branch `261209/cuda-linalg-rest` @ `c173480d`

Scope: `rstsr-cuda` `driver_impl/cusolver/**`, `cusolver_wrap/**`, `linalg/{layout,info}.rs`,
`conversion.rs`, `pinned/conversion.rs`, `Cargo.toml`/`build.rs`, the CPU LAPACK bridge edits and
`transpose.rs`. Read-only review; nothing was built or run (the gates were the lead's).

Path notes for the lead: the CPU tree is `rstsr-blas-traits/driver_impl/lapack/**` (there is no
`src/driver_impl`); `cusolver_wrap/version.rs` does not exist at HEAD (it became `x_symbol.rs` +
`route.rs` in `2771b0ba`/`cb2e5673`); `build.rs` is unchanged by the branch.

## Findings

### S1-1 — The `cuda-XXXXX` features are not seen by `build.rs`, so the cfg set can disagree with cudarc's bindings
- `crates-device/rstsr-cuda/Cargo.toml:60-64, 65-85`; `crates-device/rstsr-cuda/build.rs:50-73`
- category: build · severity: medium · confidence: confirmed
- Evidence (Cargo.toml comment, and the only inputs `build.rs` reads):
  ```toml
  # the FP64 fixed-point emulation 13.0 (build.rs mirrors the choice). No code
  # here branches on these features: the route gate reads
  # `cudarc::driver::sys::CUDA_VERSION`, which reflects whichever source won.
  ```
  ```rust
  if std::env::var_os("CARGO_FEATURE_DOCS").is_some() { return Some((12, 6)); }
  if let Ok(v) = std::env::var("CUDARC_CUDA_VERSION") { ... }
  let Ok(output) = Command::new("nvcc").arg("--version").output() else { return None; };
  ```
- Why it is wrong: `cecdea3b` added one crate feature per cudarc version, but `build.rs` still
  resolves the version from `CUDARC_CUDA_VERSION` or `nvcc` only. cudarc's precedence is env var →
  explicit feature → build system (`cudarc-0.19.10/build.rs:112-123`), so with
  `--features cuda-12060` on a host whose `nvcc` is 13.x, cudarc binds 12.6 while `build.rs` sets
  `cublas_math_mode` and `cublas_fixedpoint_math`; `cublas_wrap/math.rs:31` then names
  `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH`, which cudarc 12.6 does not declare. The lead's own probe
  hit it (`review/lead/gates/probe_cuda_12060.log`: `error[E0599]: no variant ... named
  CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH`). The reverse cases are silent: `--no-default-features
  --features cuda-13000` on a host without nvcc (the use case the commit names) resolves `(0, 0)`
  → no `cutensor_bindings`, no math-mode cfg, although cudarc built them; `cuda-11080` with a 12+
  nvcc sets `cutensor_bindings` while cudarc compiles its cutensor module out. The comment's
  second sentence is also false: nothing in `crates-device/rstsr-cuda/src` reads
  `cudarc::driver::sys::CUDA_VERSION` (the gate probes symbols).
- Suggested fix: have `build.rs` read the crate's own `CARGO_FEATURE_CUDA_<MAJOR>0<MINOR>0` (same
  precedence as cudarc: env var, feature, nvcc), or forward the version through
  `CUDARC_CUDA_VERSION` in a build-script-free way; drop the `CUDA_VERSION` sentence.
- Verify: `cargo check -p rstsr-cuda --features cuda-12060` with nvcc 13.4 in `PATH` (fails);
  `cargo check -p rstsr-cuda --no-default-features --features cuda-13000` on a host without nvcc
  and inspect the emitted `cargo:rustc-cfg` lines (none of the three).

### S1-2 — `dynamic-linking` now links the CUDA 13.4-only entries unconditionally
- `crates-device/rstsr-cuda/src/cusolver_wrap/x_symbol.rs:161-259`; `Cargo.toml:93-96`
- category: build (also spec D18) · severity: medium · confidence: confirmed
- Evidence:
  ```rust
  #[cfg(feature = "dynamic-linking")]
  mod linked {
      extern "C" {
          fn cusolverDnXsytrf(...
          fn cusolverDnXhetrf(...
          fn cusolverDnXhetrs(...
  ```
- Why it is wrong: the `extern` block has no version gate, and `indefinite_available` returns true
  whenever the gate is not `Legacy` (`x_symbol.rs:121-124, 284-311`). `cusolverDnXsytrf`,
  `Xhetrf`, `Xhetrs` and their `bufferSize` twins exist only from 13.4 (cudarc gates them
  `#[cfg(any(feature = "cuda-13040"))]`, `cusolver/sys/mod.rs:5901, 5918, 5403, 5420, 5437,
  5454`). A `--features dynamic-linking` build against any toolkit the crate still supports
  (`cuda-12000`…`cuda-13030`) therefore fails at link/load time, where it built on `main`. D18
  says "`dynamic-linking` falls back to the build const as the ceiling"; HEAD replaced that by a
  different contract ("the toolkit you build for must have them") recorded only in a module doc.
- Suggested fix: compile `mod linked` and answer the availability probe only when the build
  version is ≥ 13.4 (`cudarc::driver::sys::CUDA_VERSION` or the crate's feature), which is the
  ceiling D18 names; state the contract in `cusolver_wrap/doc.md`.
- Verify: on a ≤ 13.3 toolkit, `CUDARC_CUDA_VERSION=13000 cargo build -p rstsr-cuda --features
  dynamic-linking` → undefined reference to `cusolverDnXsytrf`; statically, the file has no
  `cfg(feature = "cuda-13…")` at all (`grep -n 'feature = "cuda-' crates-device/rstsr-cuda/src` is empty).

### S1-3 — `getri` builds the identity on the host and blocks the stream on every call
- `crates-device/rstsr-cuda/src/driver_impl/cusolver/solve/getri.rs:33-39, 62`;
  `crates-device/rstsr-cuda/src/transfer.rs:89-105`
- category: spec (async/no-sync policy) · severity: medium · confidence: confirmed
- Evidence:
  ```rust
  fn identity<T: CudaBlasFloat>(device: &DeviceCuda, n: usize) -> Result<CudaBuffer<T>> {
      let mut values = vec![T::zero(); n * n];
      for i in 0..n { values[i * n + i] = T::one(); }
      h2d_full(device, values)
  }
  ...
  let mut b = identity(device, n)?;
  ```
  and `h2d_full`: `memcpy_htod_async(..); map_driver_result(stream.synchronize())?;` ("blocking").
- Why it is wrong: every `GETRI` call — hence every `inv` and every negative `matrix_power` slice
  — allocates and fills an n² identity on the host, uploads it from pageable memory and
  synchronizes the operand's stream, i.e. it waits for everything enqueued before it (the
  `getrf` of the same slice in `ref_impl_blas.rs:512-513`, all previous slices in a stack). The
  tier's stated policy is no host wait (ADR-0013 §4; the module docs of the sibling files), and
  the deviation is not declared in `getri.rs`. It is also an O(n²) host loop plus an O(n²)
  pageable copy per slice where the device could fill the diagonal.
- Suggested fix: build the identity on the device (`eye_f`/`diagonal_mut(...).fill(..)` or a
  diagonal-fill kernel) so the call stays enqueued; at least document the wait.
- Verify: enqueue a long dummy kernel on the stream, call `DGETRI` and time the host return — it
  blocks until the dummy finishes; with `nsys`/CUPTI the H2D memcpy and `cuStreamSynchronize`
  appear once per slice.

### S1-4 — CPU: the converted `geev`/`ggev` slices trip `unpack_real_eigvecs`'s length assertion on a padded output
- `rstsr-blas-traits/driver_impl/lapack/eig/geev.rs:280, 283`; `.../eig/ggev.rs:324, 327`;
  `.../lapacke/eig/geev.rs:61, 64`; `.../lapacke/eig/ggev.rs:69, 72`;
  `rstsr-blas-traits/src/util/util_eig.rs:36-38`
- category: correctness · severity: medium (edge case) · confidence: confirmed
- Evidence:
  ```rust
  unpack_real_eigvecs(order, n, ldvl, &vl_real, &wi, operand_slice_mut(vl, n, n, ldvl));
  ...
  let len = n * ldv;
  assert!(out.len() >= len);          // util_eig.rs:38, a hard assert
  ```
- Why it is wrong: the helper hands the tight extent `(n − 1)·ldvl + n`, the callee still demands
  `n · ldvl`, so any call with `ldvl > n` panics (`assertion failed: out.len() >= len`). The old
  `from_raw_parts_mut(vl, n * ldvl)` passed. The function only indexes up to
  `(n − 1)·ldv + (n − 1)`, so the assertion is the only thing that is too strict. Through the
  builders the outputs are fresh contiguous `[n, n]` tensors (`ldvl == n`) and nothing panics; a
  direct `driver_geev`/`driver_ggev` call with a padded eigenvector buffer (the trait is `pub`)
  does.
- Suggested fix: relax the assertion to `out.len() >= (n - 1) * ldv + n` (the extent), ideally
  by taking the extent from one helper both sides share.
- Verify: a `rstsr-blas-traits` unit test calling `<DeviceBLAS as GEEVDriverAPI<f64>>::driver_geev(
  RowMajor, 'V', 'V', 2, …)` with `ldvl = 3` on a 6-element `vl` panics at `util_eig.rs:38`.

### S1-5 — The row-major bridge refuses operands taller than 2 097 120 rows, which the rectangular routines now expose
- `crates-device/rstsr-cuda/src/kernels/transpose.rs:54, 61-63, 83-90, 100`; consumers
  `src/linalg/layout.rs:79-89, 137-152`
- category: correctness (edge case) · severity: medium · confidence: confirmed
  (kernel file is another reviewer's; reported because the bridge in my scope relies on it)
- Evidence:
  ```rust
  /// `65535 · 32` by the grid (every LAPACK operand of this tier is square; a
  /// taller one is refused rather than silently truncated).
  rstsr_assert!(nrow <= MAX_TILES_Y * TILE, InvalidLayout,
      "relayout2d: {} rows exceed the grid's {}-row limit", ..)?;
  let grid = (ncol.div_ceil(TILE) as u32, nrow.div_ceil(TILE) as u32, 1);
  ```
- Why it is wrong: the sentence was true when only square operands were bridged (n > 2 M is not
  a dense case); `getrf`, `geqrf`, `gesvd` now bridge `[m, n]`, and a tall skinny row-major
  operand with `m > 2 097 120` (e.g. 4 M × 10 f64, 320 MB) is refused with `InvalidLayout`
  where the CPU entry factors it. The limit comes from `grid.y`, not from the kernel; a loop over
  row blocks (or `grid.z`) lifts it.
- Suggested fix: iterate the row blocks inside the launch (or split the grid), and reword the
  doc comment.
- Verify: `DGETRF` on a row-major `[2_097_121, 2]` f64 tensor → the `relayout2d` error.

### S1-6 — `info` is not reported on every output of `gesvd`, `gesv` and `geqrf` (builder tier)
- `crates-device/rstsr-cuda/src/linalg/lapack_svd/gesvd.rs:171-172`;
  `linalg/lapack_solve/gesv.rs:109`; `linalg/lapack_qr/geqrf.rs:86`
- category: spec (info policy) · severity: medium · confidence: likely
- Evidence:
  ```rust
  // the info contract (the CPU's `map_lapack_info`), one report per output
  info.report(&device, a.view())?;
  ```
  followed by `Ok((s, u_f, vt_f, superb))`.
- Why it is wrong: the skill's rule is "**One report per output, any rank** … every output
  reports" (`cuda-linalg-translation/SKILL.md:251-256`), and `sysv`/`syevd`/`sygvd` follow it.
  In `gesvd` only the destroyed `a` is NaN-filled; `s`, `u`, `vt` come from `empty_f` and stay
  whatever the library left (row-major: untouched garbage, since the write-back is cancelled).
  In `gesv` a singular matrix leaves `b` as the untouched right-hand side (row-major) or as
  inf/NaN (column-major), unlike `sysv`, which reports `b` too (`lapack_solve/sysv.rs:107-108`).
  `geqrf` does not report `tau`. The failure is still recorded in the poison slot, so
  `poisoned_f` sees it; the NaN half of the policy does not hold for those outputs.
- Suggested fix: add `info.report` on `s`/`u`/`vt` (gesvd), on `b` (gesv) and on `tau` (geqrf),
  as the sibling builders do.
- Verify: write a nonzero value into the slot (`InfoSlot::buf_mut`, cfg(test)) after
  `gesvd_work`/`gesv_work` and check that every returned output is NaN.

### S1-7 — The availability probe is not cached: one `dlopen` and one `dlsym` per call under the loader lock
- `crates-device/rstsr-cuda/src/cusolver_wrap/x_symbol.rs:121-129, 295-302`;
  callers `driver_impl/cusolver/solve/sytrf.rs:223`, `solve/sysv.rs:62-72`
- category: spec (D18 "cached per symbol") · severity: low · confidence: likely
- Evidence:
  ```rust
  pub(crate) fn indefinite_available(hermitian: bool) -> bool {
      let symbol = if hermitian { XHETRF_BUFFER_SIZE } else { XSYTRF_BUFFER_SIZE };
      gate() != Gate::Legacy && resolve::<IndefiniteBufferSize>(symbol).is_ok()
  }
  ```
  and `resolve`: `if !cudarc::cusolver::sys::is_culib_present() { .. } culib().get::<T>(symbol)`.
- Why it is wrong: `indefinite_entry`/`hermitian_solve_entry` are cached in a `OnceLock`, the
  *availability* question is not: each `driver_sytrf` and each `sysv` factorization runs
  `is_culib_present()` (a `Library::new` attempt on the candidate list, i.e. `dlopen` + `dlclose`)
  and a `dlsym`, both under glibc's load lock. For a stack of small matrices that is one or two
  loader round trips per slice, and it serializes against any other thread loading a library.
- Suggested fix: cache the probe result in a `OnceLock<bool>` per symbol (the entries are already
  cached; `indefinite_available` can be `indefinite_entry(..).is_ok()` behind the same lock).
- Verify: `LD_DEBUG=files` on a loop of `solve_symmetric` over N slices: the `libcusolver`
  lookup lines scale with N.

### S1-8 — Fortran argument indices: `sytrf` deviates from its CPU twin, `orgqr` misquotes it
- `crates-device/rstsr-cuda/src/driver_impl/cusolver/solve/sytrf.rs:200, 205`;
  `driver_impl/cusolver/qr/orgqr.rs:198, 203`
- category: correctness (diagnostic text / parity R3–R4) · severity: low · confidence: confirmed
- Evidence:
  ```rust
  // Check leading dimension(s): the CPU thunk's `-5` is a host check here
  "Lapack SYTRF: illegal leading dimension of A (Fortran argument 5)"
  ```
  CPU twin `driver_impl/lapack/solve/sytrf.rs:36-37`: `if lda < n { *info = -4; ... }`.
- Why it is wrong: `?sytrf(UPLO, N, A, LDA, IPIV, WORK, LWORK, INFO)` has `LDA` fourth; the
  device copied `sysv`'s index, an undeclared difference from the CPU text (skill R4). In
  `orgqr.rs` the device message says argument 5 (correct for
  `?orgqr(M, N, K, A, LDA, TAU, …)`) but the comment attributes `-5` to the CPU thunk, which
  says `-6` (pre-existing CPU inaccuracy, `lapack/qr/orgqr.rs:39`). Every other file matches its
  twin (`gesv` −4/−7, `getri` −3, `sysv` −5/−8, `getrf` −4, `potrf` −4, `geqrf` −5, `gesvd`
  −6/−9/−11, `syevd` −5).
- Suggested fix: `sytrf.rs` → `-4`/"argument 4"; `orgqr.rs` → say the CPU twin says `-6` and the
  device uses LAPACK's 5 (or fix the CPU twin in its own change).
- Verify: read the two lines against `lapack/solve/sytrf.rs` and `lapack/qr/orgqr.rs`.

### S1-9 — `xgeqrf.rs` states a false reason for its route
- `crates-device/rstsr-cuda/src/driver_impl/cusolver/qr/xgeqrf.rs:12-14`
- category: docs · severity: low · confidence: confirmed
- Evidence: "The route is the 64-bit generic entry `cusolverDnXgeqrf`, which cudarc declares
  unconditionally and every supported toolkit exports: there is no typed `cusolverDn<t>geqrf`
  twin to prefer."
- Why it is wrong: the typed entries exist (`cusolverDn{S,D,C,Z}geqrf[_bufferSize]`,
  `/usr/local/cuda/include/cusolverDn.h:1940-2011`, exported by `libcusolver.so`; cudarc binds
  them). The reason for the route is the plan's rule "X when the entry is ungated" (§13).
- Suggested fix: cite the route order instead of a missing twin.
- Verify: `nm -D --defined-only /usr/local/cuda/lib64/libcusolver.so | grep geqrf`.

### S1-10 — Stale statements left by the re-route and the rule
- category: docs · severity: low · confidence: confirmed
- `src/linalg/layout.rs:10` — module doc: "The write-back runs only on `info == 0`", while the
  same file's `unpack_c2r` doc and the `InfoRule` argument make it "did not fail" (`?sytrf` writes
  back on a positive `info`).
- `driver_impl/cusolver/solve/sytrf.rs:233-234` and `solve/sysv.rs:88-89` — "narrowed from the
  generic entry's 64-bit ones (indices into `1..=n`)": `?sytrf`/`Xsytrf` pivots are signed
  (negative for a 2×2 block).
- `kernels/transpose.rs:61-63` — "every LAPACK operand of this tier is square" (see S1-5).
- Fix: reword the three sentences.

### S1-11 — Decision and task ids in code comments and commit messages
- `crates-device/rstsr-cuda/src/driver_impl/cusolver/solve/xgetrf.rs:11, 211`
- category: standards · severity: low · confidence: confirmed
- Evidence: `//! `astype` — the seam keeps the CPU's width (D19).` and
  `// the seam keeps the CPU's `i32` (D19): one kernel, not a read-back`.
- Rule: `AGENTS.local.md` ("no decision/plan/probe/wave/task ids in code, tests, docs …");
  `rstsr-agents/rules/code-style-general-guide.md` §"Limit or no temporary names": "Do not
  reference temporary decision, plan, probe, wave or task IDs … code comments, module docs and
  commit messages alike."
- Branch-wide (for the lead to de-duplicate): commit subjects `d585ea40` "(C9)", `796ee409`
  "(C8)", `7882e62c` "(C7)"; bodies carry "C2", "C3", "C0", "the owner", "R6 ruling", "R2".
  These are the only two hits in my scope's added lines.
- Fix: say "the seam keeps the CPU's `i32` width" (the sentence already does).

### S1-12 — Duplicated `SAFETY` comment
- `crates-device/rstsr-cuda/src/cusolver_wrap/x_routine.rs:105-108`
- category: standards (AGENTS.md "comments be concise") · severity: low · confidence: confirmed
- Evidence: the same two-line `// SAFETY:` comment is pasted twice in a row before the
  `buffer_size` call.
- Fix: delete one.

### S1-13 — The X-API host workspace is a pageable, 1-byte-aligned `Vec<u8>`
- `crates-device/rstsr-cuda/src/cusolver_wrap/x_routine.rs:53`
- category: correctness (possible) / performance · severity: low · confidence: possible
- Evidence: `host: vec![0u8; host_bytes.max(1)],`
- Why it matters: the slice handed to cuSOLVER as `bufferOnHost` has `align_of::<u8>()`; the
  library stores typed data there (the system allocator happens to return 16-byte pointers, but
  nothing promises it). cuSOLVER documents `Xgesvd` as "a hybrid CPU-GPU approach: Givens
  rotations are computed on the host" with "Best performance of CUSOLVER_ALG_0 … attained with
  pinned host memory", and PyTorch uses its pinned allocator for this buffer
  (`aten/src/ATen/native/cuda/linalg/BatchLinearAlgebraLib.cpp:1740-1742`). The NVIDIA sample
  uses `malloc`, so pageable is a legitimate precedent; the crate has `PinnedBuffer`. The same
  doc implies the `Xgesvd` call blocks the host internally, which `xgesvd.rs` does not state.
- Fix: back the bytes with a `Vec<u64>`/`usize` (alignment ≥ 8) or a pinned buffer; note the
  host-blocking nature of `Xgesvd` in the module doc.
- Verify: an `assert!(host_ptr as usize % 16 == 0)` under a custom allocator, or a benchmark of
  `DGESVD` with a pinned host workspace.

### S1-14 — `driver_gesvd`: two identical `match` arms (Duplicated Code)
- `crates-device/rstsr-cuda/src/driver_impl/cusolver/svd/xgesvd.rs:353-364`
- category: standards (code smell, judgement call) · severity: low · confidence: confirmed
- Evidence: the `ColMajor` and `RowMajor` arms of `let (u_ptr, vt_ptr) = match order { .. }` are
  the same expression.
- Fix: one `let (u_ptr, vt_ptr) = (...)` and keep the comment.

### S1-15 — Undeclared statement-order differences from the CPU thunks (`gesv`, `sysv`, wide `gesvd`)
- `driver_impl/cusolver/solve/gesv.rs:87-118`; `solve/sysv.rs:161-166`;
  `svd/xgesvd.rs:336-337`
- category: spec (parity R3/R4) · severity: low · confidence: confirmed
- Evidence: `gesv` writes `B` back (line 113), then `A` (line 118); the CPU thunk writes `A`
  then `B` (`lapack/solve/gesv.rs:105-110`), same in `sysv`. The CPU checks `ldb < nrhs` before
  anything runs; the device checks it only when `nrhs > 0` and after the factorization is
  enqueued. In `driver_gesvd` the `m < n` arm returns before `_work`'s row-major `-6` check.
- Why it matters: harmless today (the builder's `testify_ld` refuses the layouts first; the
  write-backs are independent), but the parity rule says every unpaired token names its row, and
  none of these is declared in the file docs.
- Fix: swap the two write-backs in `gesv`/`sysv`, move the `ldb` check up, and declare the
  wide-arm shortcut in `xgesvd.rs`.

### S1-16 — The generic arms rebind `*ipiv` instead of writing the caller's buffer
- `driver_impl/cusolver/solve/sytrf.rs:235`; `xgetrf.rs:212`; `gesv.rs:145`; `sysv.rs:91`
- category: correctness (latent contract mismatch) · severity: low · confidence: likely
- Evidence: `*ipiv = pivots.view().astype::<i32>().into_owned();` against the seam docs
  "`ipiv` and `info` are written on the device" (`linalg/lapack_solve/sytrf.rs:32-34`), while the
  legacy arm writes through `ipiv.as_mut_ptr()`.
- Why it matters: the two arms are not the same object for a caller that holds another handle to
  the tensor (a slice of a stack's pivot array would get nothing in the generic arm). Today the
  only callers pass a fresh tensor and return it, so nothing is wrong at runtime; the
  `sysv` doc even says "the seam's `ipiv` takes the narrowed form either way".
- Fix: state "replaced, not written through" in the four seam docs, or copy into the caller's
  tensor (`assign_f`) so both arms behave alike.

### S1-17 — The `Generic` pin does not assert that the generic arm ran; a misspelt pin is silent
- `crates-device/rstsr-cuda/src/cusolver_wrap/route.rs:24-30`; test
  `driver_impl/cusolver/solve/sysv.rs:226-231`
- category: tests · severity: low · confidence: likely
- Evidence:
  ```rust
  _ => Gate::Auto,
  ...
  let generic = solve(true, Some(Gate::Generic)).rstsr_unwrap();
  let legacy = solve(true, Some(Gate::Legacy)).rstsr_unwrap();
  ```
- Why it matters: `Gate::Generic` only removes the legacy choice; on a library without the
  symbol `indefinite_available` is false and the "generic" run silently takes the legacy arm, so
  `the_two_arms_agree_…` compares the legacy arm with itself on any toolkit below 13.4 (skill
  §8 "a witness that cannot fail"). An unknown `RSTSR_CUDA_GATE` value is `Auto` without a
  diagnostic. (The pin itself is test/diagnostic-only as D18 requires: the thread-local override
  is `#[cfg(test)]`.)
- Fix: let the test assert the arm (`assert!(xsytrf_available())` or a returned marker) and
  skip loudly when the library lacks the entry.

### S1-18 — Row-major arms query the workspace with a pointer the call never uses
- `driver_impl/cusolver/solve/xpotrf.rs:141-157`; `eigh/xsyevd.rs:125-142`;
  `qr/xgeqrf.rs:181-187`; `solve/xgetrf.rs:203-208`; `svd/xgesvd.rs:349-364`
- category: correctness (possible) · severity: low · confidence: possible
- Evidence: the queries pass `a.view().as_ptr()` (the caller's row-major buffer) with the
  scratch's leading dimension, the calls pass `packed.ptr()` (a fresh scratch); the comments say
  "the pointer is read for alignment only".
- Why it matters: if the sized workspace depends on the operand pointer's alignment (the reason
  the query takes the pointer at all), a caller buffer at an odd offset and a 256-byte-aligned
  scratch can disagree. The cuSOLVER documentation states no alignment rule and PyTorch always
  queries with the pointer it calls with, so this is unproven either way; `factorize_indefinite`
  and `getrf_workspace` (query and call in one statement group) are the clean cases.
- Fix: query with the pointer the call will use (pack first), or with null where the entry allows it.
- Verify: compare `*_bufferSize` outputs for a stack slice at offset 1 and at offset 0 on the
  device (`Xgetrf`), or audit with compute-sanitizer on an unaligned operand.

## Checked, no finding
- `cusolver_wrap/x_symbol.rs` — the four libloading-resolved fn-pointer types
  (`IndefiniteBufferSize`, `IndefiniteFactorize`, `HermitianSolveBufferSize`, `HermitianSolve`)
  and the `dynamic-linking` `extern "C"` block are argument-for-argument identical to the 13.4
  header (`cusolverDn.h:2307-2433`) and to cudarc's declarations (`cusolver/sys/mod.rs:5901-5975`);
  the `culib()` handle is `&'static` (never unloaded), the `OnceLock` caches are thread-safe,
  the pin is `#[cfg(test)]`-only and read once per process.
- `cusolver_wrap/route.rs` — `parse_gate` and the restore guard are covered by their unit tests.
- `cusolver_wrap/x_routine.rs` — `Params` is created and destroyed around each call; `XWorkspace`
  floors both sizes at one byte and passes the queried sizes; the host buffer is used only
  during the call (the PyTorch scope), and a D2H into pageable memory completes before the
  copy call returns.
- `cusolver_wrap/scalar.rs` — `CUDA_{R,C}_{32,64}F` for data, `CUDA_R_*` for `W`, complex compute
  type for complex operands: the four valid combinations of `Xpotrf`/`Xgetrf`/`Xgetrs`/`Xgeqrf`
  in the cuSOLVER documentation; the atom sizes are tested.
- `cusolver_wrap/flags.rs` — `uplo`/`trans`/`jobz`/`itype` map to the cuSOLVER enums and refuse
  the rest with `InvalidValue`.
- `solve/sytrf.rs`, `xsytrf.rs`, `xhetrf.rs` — layout branch, `-ld` check, pack, call, write-back
  follow the CPU thunk; `hermitian = HERMI && T::IS_COMPLEX` so real dtypes always take the
  symmetric route and complex `HERMI` only the generic `Xhetrf` (a refusal otherwise, D16);
  pivots narrowed `i64 → i32` once; `InfoRule::NegativeOnly` matches the CPU's `info < 0` split.
- `solve/sysv.rs`, `xsytrs.rs`, `xhetrs.rs` — `Xhetrs` (complex-only per the header) is reached
  only through `HERMI && IS_COMPLEX`; the legacy arm widens its `i32` pivots with `astype` for
  `Xsytrs`; the factorization's slot is `AnyNonzero`, so a singular `D` fails both outputs as the
  CPU's `?sysv` does; the solve's own slot is reported on `b`; `nrhs == 0` skips `B`.
- `solve/xpotrf.rs` (re-routed) vs `main:…/solve/potrf.rs` — same seam, same layout branch, same
  `-4` check, same `lda_query` rule; the typed scalar trait was dropped, nothing else was lost.
- `eigh/xsyevd.rs` (re-routed) vs `main:…/eigh/syevd.rs` — the square eigensolver keeps its
  branch, check and write-back; `jobz` is validated in both the query and the call; no workspace
  cache existed before, none is lost.
- `solve/xgetrf.rs`, `xgetrs.rs`, `gesv.rs`, `getri.rs` — `Xgetrf`/`Xgetrs` are ungated in cudarc
  and exported by every supported toolkit; pivots have `min(m, n)` entries at the library and
  `i32` 0-based at the seam; the factor and the solution never alias (`getri` solves into an
  identity scratch and relays afterwards); `nrhs == 0` factorizes only; the row-major `-4`/`-7`
  and `-3` indices match the CPU twins.
- `qr/xgeqrf.rs`, `orgqr.rs` — `Xgeqrf` ungated; `orgqr`/`ungqr` are the legacy typed entries
  with a per-dtype query and a workspace of `lwork.max(1)` atoms; query and call share the packed
  pointer and leading dimension; `tau` is made contiguous by the builder.
- `svd/xgesvd.rs` — the row-major arm mirrors the CPU thunk (`u_t`/`vt_t` scratch sizes,
  `ldu_t`/`ldvt_t`, `-6`/`-9`/`-11` checks, write-back on a non-failing `info`); the wide arm
  swaps the jobs, factors `A^H` and relays `U = (VT')^H`, `VT = (U')^H` — shapes verified for
  `'A'`, `'S'`, `'N'`, symmetric and asymmetric jobs, real and complex; `dataTypeS` is the real
  type; positive `info` (bdsqr) is a failure under `AnyNonzero`; the builder tests cover tall,
  wide and square operands in both orders and both storages.
- `linalg/layout.rs` — `pack_r2c`/`unpack_c2r` at `[nrow, ncol]` with `ld_t = nrow.max(1)` equal
  the CPU bridge's `lda_t`; empty operands allocate but copy nothing; `output_scratch` is only
  used in the row-major arm; `f_prefer`/`c_prefer` guarantee the unit stride the `[lda, 1]`
  strides assume.
- `linalg/info.rs` — the rule reaches the poison kernel and the relayout kernel
  (`negative_only`), the slot is zeroed at creation.
- `conversion.rs`, `pinned/conversion.rs`, `device_impl/conversion.rs` — `cpu_tensor` now carries
  the destination device; every `→ DeviceCpuSerial` path passes it; the projection-form bounds
  (`<Dev as DeviceRawAPI<T>>::Raw`) are equivalent to the `Vec<T>`/`CudaBuffer<T>` they replace.
- CPU bridge: all 80 two-dimensional sites on `main` (72 mutable + 4 immutable in
  `driver_impl/lapack/**`, 4 in `driver_impl/lapacke/eig/{geev,ggev}.rs`) are converted, the 8
  remaining `from_raw_parts_mut` are the 1-D `w`/`alpha`/`beta` sites whose length is exact;
  a cross-check of every `let … = operand_slice*(_mut)(x, rows, cols, ld)` against the
  `Layout::new_unchecked([rows, cols], [ld, 1], 0)` that follows it shows 80/80 equal triples
  (`gelsd`'s `rows = m.max(n)` for `b` included); the bridge reads at most
  `(rows − 1)·ld + cols − 1`, so no old length was larger on purpose except S1-4's callee.
- `rstsr-native-impl/src/cpu_serial/transpose.rs` — the extent formula, the zero guards, the
  safety contracts and the two tests are right; `lda = 0` is unreachable behind the thunks'
  `lda < n` checks.
- Standards (other than S1-11/S1-12): no non-doc comment block over four lines, no local path or
  trajectory reference in the added lines of my scope; `_f` naming is not required for these
  crate-private utility functions.

## Not covered
- Nothing was executed: no cargo command, no GPU run; `dynamic-linking` and the pre-13.4 toolkit
  paths were reasoned from the sources only (S1-2).
- Whether cuSOLVER's `*_bufferSize` really depends on pointer alignment (S1-18) — the docs are
  silent; not measurable without running.
- cudarc's safe wrappers (`src/cusolver/safe.rs`), `cusolver_wrap/{handle,error}.rs`: unchanged
  by the branch.
- The interior of `kernels/transpose.rs`, `kernels/poison.rs`, `kernels/pivots.rs` (another
  reviewer); I only read the guard, the rule argument and the grid.
- The CPU builders (`rstsr-blas-traits/src/lapack_*`), `lapacke/eig/{gees,geev,ggev}` beyond the
  four converted sites, and `blas_tests_impl` edits.
- The entry/builder tier docs I quoted in S1-6 and S1-16 were read to trace the driver contract,
  not reviewed as a whole.

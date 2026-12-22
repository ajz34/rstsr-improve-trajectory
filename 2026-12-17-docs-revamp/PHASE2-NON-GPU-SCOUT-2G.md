# PHASE2-NON-GPU-SCOUT-2G

Date: 2026-12-19
Scope: Phase 2 non-GPU package 2G (CPU threading and parallel BLAS calls): listing code and source evidence for the new `fundamentals/10-cpu_threading_and_parallel_blas.mdx` page.
Repository: `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp` (HEAD `3fcb06a4`).
Working-tree version: `0.11.0-alpha.1` plus post-release documentation commits.
Listing execution version: `rstsr`, `rstsr-core`, `rstsr-openblas`, `rstsr-blas-traits`, `rstsr-linalg-traits` `0.10.4` from crates.io (`book/Cargo.lock`); crate features `linalg`, `faer`, `openblas`; system OpenBLAS `0.3.32` (OpenMP build) as reported by `openblas_config()`.

Files touched (only these):
- new `book/listings/features-default/tests/cpu_threading.rs` (478 lines; 7 tests; 7 anchors);
- this report.

No `.mdx`, `sidebars.js`, `book/Cargo.toml`, `book/Cargo.lock`, or other source file was touched. `cargo fmt` was not run. No commits, pushes, fetches, rebases, or worktrees were made.

Registry abbreviation used below: `reg/` = `~/.cargo/registry/src/rsproxy.cn-e3de039b2554c837/`. Line numbers without a registry prefix are the working tree (HEAD `3fcb06a4`). `reg/...` references are the crate sources Cargo actually compiled for the listings.

## 0. Result summary

Test command (from `book/`):

```
RUST_BACKTRACE=1 RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 \
RUSTFLAGS="-l openblas -l gomp -l lapack" \
cargo test -p features-default --test cpu_threading \
  -- --nocapture --test-threads=1
```

Result: `7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out`.

Full listing workspace gate (`cargo test -p features-default -- --test-threads=1`, same environment; `features-default` is the only member of `book/Cargo.toml`): `124 passed; 0 failed; 0 ignored` across 16 test binaries (`cpu_threading` contributes 7).

New anchors:

| Anchor | Test function | Anchor lines (`cpu_threading.rs`) |
| --- | --- | --- |
| `thread_pool_01` | `example_thread_pool` | 10-84 |
| `thread_blas_01` | `example_blas_thread_api` | 89-139 |
| `thread_parallel_iter_01` | `example_parallel_iter` | 144-196 |
| `thread_oversubscribe_01` | `example_oversubscribe` | 201-274 |
| `thread_identity_01` | `example_thread_identity` | 279-319 |
| `thread_env_01` | `example_thread_environment` | 324-379 |
| `thread_measure_01` | `example_thread_measurement` | 384-477 |

Checks run:
- Scripted anchor check: every anchor's assertions precede its first `println!`; assertion counts are 14, 11, 4, 10, 12, 4, 13 in the order above; zero assertions after the first print.
- Scripted stdout check: every `// output:` block equals the captured stdout exactly, including leading spaces in the solution matrix rows and the two-line continuation lines of the environment table.
- Stable `rustfmt --check --edition 2021 book/listings/features-default/tests/cpu_threading.rs`: exit 0. (The file is stable-rustfmt clean; nightly `wrap_comments` would rewrite the intentional long `// output:` line for the OpenBLAS config string, as it would existing listings with long output comments such as `tensor_creation.rs`. Per instructions, `cargo fmt` was not run.)
- `git diff --check`: clean (the new file is untracked, so I separately checked trailing whitespace and used `git diff --no-index --check /dev/null <file>`; no whitespace diagnostics).
- No line over 120 columns; all ASCII; no em dash or en dash; no local, trajectory, or RUAA reference; no timing, speedup, or performance promise in the file.

Important finding that changed the planned `thread_measure_01` code: a user-level `device.with_blas_num_threads(2, || &a % &b)` does **not** make a top-level high-level matmul run with 2 BLAS threads. `matmul_row_major_blas` reads the pool width (4 here) and wraps the BLAS call in its own `with_num_threads(4, ...)` inside the user's wrapper; the user's 2 is only what remains to be read back after the call. The planned `(device.get_blas_num_threads(), c)` inside the wrapper therefore prints 2 while the call itself used 4. `thread_measure_01` now records the high-level rule from source ("BLAS width set by top-level matmul (pool width): 4") and separately reads back 2 inside a raw `GEMM` call, which has no such wrapper. `thread_blas_01` also demonstrates the nested-wrapper mechanism directly. See sections 1.3, 1.7, and 4.1.

## 1. Source evidence

### 1.1 The device-owned rayon pool (`thread_pool_01`)

- `DeviceCpuRayon` owns a `pool: Arc<ThreadPool>` and a `num_threads: usize`: `rstsr-core/src/feature_rayon/device.rs:41-46` (`#[derive(Clone, Debug)]` at 41; `pool: Arc<ThreadPool>` at 44).
- `DeviceCpuRayon::new(n)` builds a fresh pool through `generate_pool`: `feature_rayon/device.rs:48-52`; `generate_pool` at `:54-76`.
- `generate_pool(0)` uses `rayon::current_num_threads()`; any nonzero `n` uses `n`: `feature_rayon/device.rs:73-75`. Its docs give the priority order: current pool width if inside a custom pool, then the initialized rayon global pool, then `RAYON_NUM_THREADS`, then logical CPUs: `:56-72`.
- `DeviceOpenBLAS` is `{ base: DeviceCpuRayon }` with `#[derive(Clone, Debug)]`: `crates-device/rstsr-openblas/src/lib.rs:21-25`; `DeviceOpenBLAS::new(num_threads)` calls `DeviceCpuRayon::new`: `crates-device/rstsr-openblas/src/device.rs:5-9`. `DeviceFaer` has the same shape: `rstsr-core/src/device_faer/device.rs:7-18`.
- `DeviceOpenBLAS::default()` is `DeviceOpenBLAS::new(0)`: `crates-device/rstsr-openblas/src/device.rs:33-37`; `DeviceFaer::default()` is `DeviceFaer::new(0)`: `rstsr-core/src/device_faer/device.rs:42-46`.
- `DeviceRayonAPI` docs: `get_num_threads` gives the pool width and "is not related to whether the current work is done in parallel or serial" (`feature_rayon/device.rs:11-15`); `get_pool` is for developers, who should prefer `get_current_pool` (`:17-24`); `get_current_pool` returns `None` in a rayon worker (use the parent pool; "not necessarily ... serial") and `Some(pool)` otherwise (`:26-32`).
- `DeviceOpenBLAS` delegates all four methods to `base`: `crates-device/rstsr-openblas/src/device.rs:11-31`; `DeviceFaer` does the same: `rstsr-core/src/device_faer/device.rs:20-40`; `DeviceCpuRayon`'s implementation is `feature_rayon/device.rs:99-129` (`get_num_threads` 110-116; `get_pool` 118-121; `get_current_pool` 123-129, using `rayon::current_thread_index()`).
- Anchor pointer assertions: outside a worker `get_current_pool()` is `Some(self.pool)` (`:124-128`), so it is pointer-equal to `get_pool()`. `DeviceFaer::new(2)` and `DeviceOpenBLAS::new(2)` read 2 from `get_num_threads` and 2 from `pool.current_num_threads()`; `set_num_threads(3)` rebuilds the pool at width 3 (`:99-108`). Rebuilding a `DeviceOpenBLAS` pool at width 3 leaves the BLAS library's count unchanged (the anchor asserts `blas_after == blas_before`); the pool setter only delegates to `self.base.set_num_threads` (`crates-device/rstsr-openblas/src/device.rs:12-15`) and never calls `BlasThreadAPI`.
- Clone vs new: cloning a device clones `base` and therefore the `Arc` (same pool pointer); calling `new(2)` again generates a new `ThreadPool` (`feature_rayon/device.rs:41-44`, `:48-52`). Two independently constructed `new(2)` devices are `same_device` yet own different pools; cloning shares the pool.
- What the pool covers: RSTSR's own rayon-backed auto implementations fetch `let pool = self.get_current_pool()` and pass it to the CPU-rayon kernels, e.g. `rstsr-core/src/feature_rayon/auto_impl/op_with_func.rs:25-26`, `crates-device/rstsr-openblas/src/rayon_auto_impl/assignment.rs:13-15` (78 occurrences of `get_current_pool` in `rstsr-core/src/feature_rayon/auto_impl/`). `DeviceOpenBLAS`'s matmul entry also takes `let pool = self.get_current_pool()`: `crates-device/rstsr-openblas/src/matmul.rs:683,706`, and linalg derives per-call BLAS width from it: `rstsr-linalg-traits/src/ref_impl_blas.rs:30` (21 occurrences).
- Inside a rayon worker the device pool is not used by RSTSR kernels: `get_current_pool()` is `None` (`feature_rayon/device.rs:123-129`). Native kernels then use the parent pool or fall back to serial: `rstsr-native-impl/src/cpu_rayon/reduction.rs:65-68` (`None => task()`, `Some(pool) => pool.install(task)`), `rstsr-native-impl/src/cpu_rayon/assignment.rs:60-62` (`pool.is_none()` selects the serial path). OpenBLAS's broadcast matmul does the same for the outer loop: `crates-device/rstsr-openblas/src/matmul.rs:556-559`.
- What the pool does not cover: the external BLAS library's thread count. `BlasThreadAPI` is implemented for `DeviceOpenBLAS` by calling `crate::threading::get_num_threads/set_num_threads/with_num_threads`: `crates-device/rstsr-openblas/src/threading.rs:243-255`; none of those touch `DeviceCpuRayon`. `thread_pool_01` shows this in both directions: `with_blas_num_threads(1)` reads 1 while `get_num_threads()` stays 2, and rebuilding a pool at width 3 leaves the BLAS count unchanged; `thread_blas_01` also shows setting the BLAS count to 2 leaves the pool at 2.
- Caveat for prose: pool width does not mean every operation is parallel. `get_num_threads` docs say it is not related to whether current work is serial (`:11-15`); CPU-rayon kernels have size thresholds (`PARALLEL_SWITCH`) and assignment can run serial (`assignment.rs:60-62`).

### 1.2 The external BLAS library's thread API (`thread_blas_01`)

- `BlasThreadAPI` is defined in `rstsr-blas-traits/src/threading.rs:15-39`; `rstsr-blas-traits/src/prelude.rs:3` re-exports it; `rstsr/src/prelude.rs:270` exposes it as `rt::blas` (0.10.4: `rstsr-0.10.4/src/prelude.rs:178`).
- Methods: `set_blas_num_threads` (`:23`), `get_blas_num_threads` (`:28`), and the default `with_blas_num_threads` (`:29-39`), which saves the current value, sets the requested value, runs `f`, then restores. The trait doc says restoration does not happen if `f` panics (`:31-32`).
- `DeviceOpenBLAS` overrides `with_blas_num_threads` to call `threading::with_num_threads`: `crates-device/rstsr-openblas/src/threading.rs:252-254`; `with_num_threads` is `:228-237` (save, set, `f`, restore), matching the default semantics. `set_num_threads`/`get_num_threads` are public at `:207-220` and go through the `INTERNAL` mutex (`:189`); the docs say they are safe to call from multiple threads (`:191-193`).
- `OpenBLASConfig` maps the abstract width to the linked library: `crates-device/rstsr-openblas/src/threading.rs:130-165`. On a pthread build, set/get call `openblas_set_num_threads` / `openblas_get_num_threads` (`:138`, `:159`). On an OpenMP build, set calls `omp_set_num_threads` (`:149`) and get calls `omp_get_max_threads` (`:161`); `get_parallel()` (`:24-45`) reports which build is in use.
- Scope is backend-dependent: on OpenMP the setting is the calling thread's OpenMP ICV (per-thread); on pthread it is OpenBLAS's process-global count. Sources: `crates-device/rstsr-openblas/readme.md:63-64`; `crates-device/rstsr-openblas/src/threading.rs:211-217`; `crates-device/rstsr-openblas/src/threading.md:106-109`. HEAD trait docs add the same warning and note restore is exact per-thread but best-effort process-wide: `rstsr-blas-traits/src/threading.rs:7-13`. 0.10.4 trait docs are minimal (`reg/rstsr-blas-traits-0.10.4/src/threading.rs:1-19`) but runtime code is the same.
- `get_blas_num_threads()` is a configured ICV/count, not a measurement of the team OpenBLAS will launch: `threading.md:106-109`; under an OpenBLAS 0.3.34 pin or limits it need not equal the actual team (`threading.rs:211-217`). The page should present read-back as the setting, not as the actual concurrency.
- Nested wrapper mechanism (anchor 2): the default `with_blas_num_threads` reads the current value, sets the inner value, and restores the outer value when it returns (`rstsr-blas-traits/src/threading.rs:33-39`). The anchor runs `with_blas_num_threads(1, || with_blas_num_threads(2, ...))` and reads 2 inside / 1 after the inner call / initial after the outer call. RSTSR's matmul and linalg wrappers are such inner calls (see 1.3).
- What it does not set: the device's rayon pool (`thread_blas_01` asserts `get_num_threads() == 2` throughout); the device's default order/identity; and, on HEAD, it does not create or clear an OpenBLAS pin (`threading.rs:222-227`: the OpenMP setter writes the ICV only; only an out-of-band `openblas_set_num_threads*` sets the pin).
- `nthreads` is advisory at the trait level for backends without a count API: `1` means single-threaded, any other value means the backend's multi-threaded default; Apple Accelerate reports a model (`1` single, `0` multi), not a count (`rstsr-blas-traits/src/threading.rs:16-28`). The OpenBLAS listing reads exact counts, but prose must not generalize that to every `BlasThreadAPI` device.
- OpenBLAS >= 0.3.34 pin (HEAD docs; not present in 0.10.4): `threading.md:1-8, 38-49, 84-109, 130-141`; `readme.md:63-77`; guard implementation `threading.rs:51-124` and its use in the OpenMP setter `:140-150`. `OMP_THREAD_LIMIT`/`OMP_DYNAMIC`/`OMP_ADAPTIVE` and the pin are HEAD documentation additions; see sections 3 and 4.
- The test host reports `parallel mode: OpenMP` and `OpenBLAS 0.3.32 ... USE_OPENMP ...`; 0.3.32 has no pin, so the pin guard is inert here (the symbol is resolved by name; absent means no pin: `threading.md:70-82`; `threading.rs:51-63`).

### 1.3 Calls from parallel iterators and axis workers (`thread_parallel_iter_01`)

- Policy in the device API: in any rayon worker, `get_current_pool()` is `None`; callers should use the parent pool, and this does not necessarily mean serial work: `rstsr-core/src/feature_rayon/device.rs:26-32`; implementation `:123-129`. Outside a worker it is `Some(self.pool)`.
- The per-call BLAS width rule between the two pools is exactly:
  `device.get_current_pool().map_or(1, |pool| pool.current_num_threads())`.
  - matmul: `crates-device/rstsr-openblas/src/matmul.rs:459-462` (`Some(pool) => pool.current_num_threads()`, `None => 1`);
  - linalg: `rstsr-linalg-traits/src/ref_impl_blas.rs:30` plus 20 more occurrences (e.g. `:63, :134, :195, :242, :567, :630, :1321`).
  - 0.10.4 equivalents: `matmul.rs:112-115`; `ref_impl_blas.rs:18,45,95,119,...` (same expression).
- How the rule becomes the call width:
  - Rule 2 of row-major matmul (`2-D x 2-D -> 2-D`) wraps `matmul_blas_ix2_no_conj_dispatch` in `with_num_threads(nthreads, ...)`: `matmul.rs:494-502`; the entry passes `let pool = self.get_current_pool()`: `:683-693`.
  - linalg functions wrap the LAPACK call in `device.with_blas_num_threads(nthreads, task)`: e.g. cholesky `ref_impl_blas.rs:30-36`; `solve_general_f` `:1896-1898`.
  - 0.10.4: `matmul.rs:127-135` and `:309`; `ref_impl_blas.rs:18-24`, `:164-166`.
- Therefore a top-level 2-D matmul or linalg call on `DeviceOpenBLAS::new(2)` sets the BLAS width to 2 for the call and restores the previous setting; the same call inside a rayon worker sets it to 1. A batch with `n_task >= 4 * pool width` is the exception: each batch runs with width 1 and the outer loop is parallel (`matmul.rs:527-559`; see 1.4).
- The set/restore is per call, not a persistent device setting: `with_num_threads` restores the saved value (`threading.rs:228-237`), and `BlasThreadAPI::with_blas_num_threads` documents not restoring on panic (`rstsr-blas-traits/src/threading.rs:29-32`).
- User-level wrapper caveat: because the high-level call performs its own `with_num_threads(nthreads, ...)` inside the user's `with_blas_num_threads(n, ...)`, the inner value wins during the call, and the user's value is restored afterwards. Source: `matmul.rs:494-502` and `ref_impl_blas.rs:36,1898` versus `rstsr-blas-traits/src/threading.rs:33-39`. The Accelerate threading contract states this explicitly as "pre-existing behaviour on every rstsr BLAS backend": `crates-device/rstsr-accelerate/src/threading.md:51,63-66`; for OpenBLAS the code path above is the same. Practical guidance for prose: to confine a top-level high-level call, use `DeviceOpenBLAS::new(1)` (or a narrower device/pool); `with_blas_num_threads(1, || &a % &b)` does not do it. Raw `rt::blas` drivers are not wrapped and do honor the wrapper (1.4, 1.7).
- Nested-parallel policy beyond BLAS: inside a rayon worker, RSTSR's own kernels use the parent pool or run serially rather than installing the device pool: `reduction.rs:65-68`; `assignment.rs:60-62`; broadcast matmul outer loop `matmul.rs:556-559`; `get_current_pool` docs `:28-30`.
- Anchor demonstration: `a` is `[4, 3, 4]` (`arange(48)`), `b` is `[4, 4]` (`arange(16)`); `a.axes_iter(0).into_par_iter()` yields four worker calls of `&slice % &b`. Outside the workers `get_current_pool()` is `Some` and the rule yields 2; all four workers see `None` and rule value 1. The worker results at `[2, 3]` are `[362, 794, 1226, 1658]`, matching an independent per-slice matmul computed outside the workers. (The iterator itself runs on the current rayon pool, here the global pool; `get_current_pool()` is `None` for any rayon worker regardless of which pool drives it.)
- Reporting caveat: the printed "BLAS call threads" values in this anchor are the source-defined width rule (the value RSTSR passes to the setter), not an in-call read-back. A high-level call's in-call setting cannot be read from user code because its inner wrapper restores it before returning; the raw `GEMM` path in anchors 4 and 7 does allow an in-call read-back. Prose should describe the high-level width as a rule and avoid claiming the anchor measured it directly.

### 1.4 Oversubscription and outer- vs inner-parallel choices (`thread_oversubscribe_01`)

- Raw `GEMM` does not size BLAS threads. `GEMM_::run` (`rstsr-blas-traits/src/blas3/gemm.rs:52`) calls `internal_run` (`:104`), which checks operands' devices (`:110-111`) and calls `B::driver_gemm` directly (`:172`). There is no `with_blas_num_threads` or pool-width logic in `gemm.rs` (grep confirms none). 0.10.4 is identical at `reg/rstsr-blas-traits-0.10.4/src/blas3/gemm.rs:52,104,172`.
- Consequently, a raw `GEMM` call uses whatever BLAS width is current; wrapping it in `with_blas_num_threads(inner, ...)` sets that width for the call, and reading `get_blas_num_threads()` inside the closure returns the set value. Anchor 4's inner-parallel call reads 8.
- The three explicit structures in the anchor, all against `DeviceOpenBLAS::new(2)` with independent 128x128 f64 GEMMs:
  1. Oversubscribing: four rayon tasks installed on the device pool, each calling `with_blas_num_threads(2, || GEMM...)`; requested total 4 x 2 = 8 BLAS threads over a 2-thread pool (`workers * inner > device.get_num_threads()` is asserted). The raw call itself uses the ambient width, so the wrapper is what creates the 4 x 2 structure.
  2. Outer-parallel: four tasks, each `with_blas_num_threads(1, ...)`; requested 4 x 1 = 4.
  3. Inner-parallel: one call under `with_blas_num_threads(workers * inner, ...)`; the in-call read-back is 8.
- Why this is "oversubscribing": independent workers run concurrently and each launches its own BLAS team; 4 workers x 2 requested BLAS threads = 8 requested over a 2-thread rayon pool. This is a structural description, not a timing or performance claim. Limits (`OMP_THREAD_LIMIT`, `OMP_DYNAMIC`, etc.) can cap the actual teams (1.6).
- Per-worker read-back is deliberately not asserted. On an OpenMP build the setting is per thread (`readme.md:64`), but on a pthread build `openblas_set_num_threads` is process-global and `with_blas_num_threads` restore is best-effort under concurrency (`rstsr-blas-traits/src/threading.rs:7-13`); even though the setter is documented safe to call from multiple threads (`threading.rs:191-193`), concurrent reads/restores can observe another worker's temporary value or race with its restore. Only the sequential inner-parallel read-back (8) is asserted; the 4 x 2 and 4 x 1 lines describe requested widths. Prose should call them requested widths.
- RSTSR's own batched matmul makes the outer/inner choice from the batch size (for a matrix inner product): `matmul.rs:527-528` (`!vec_inner && n_task >= 4 * nthreads`). If true, it iterates batches in parallel (on the device pool when `pool` is `Some`) and wraps each batch in `with_num_threads(1, ...)`: `:529-559` (setting at `:550`; `pool.install` at `:557`; `None => task()` at `:558`). Otherwise it keeps the batch loop sequential and wraps it in `with_num_threads(nthreads, ...)`: `:561-578` (setting at `:562`). `nthreads` is the pool width at the call site (`:459-462`), and the entry passes `get_current_pool()` (`:683`).
- 0.10.4 has the same rule without the `vec_inner` guard: `matmul.rs:157` (`if n_task >= 4 * nthreads`), outer branch `:158-188` (`with_num_threads(1)` at `:179`, `pool.install` at `:186`), else `:189-208` (`with_num_threads(nthreads)` at `:191`), pool passed at `:309`. HEAD adds `vec_inner` (line 527): a vector-shaped inner product no longer takes the outer-parallel branch even when the batch is large; it stays on the sequential-outer/pool-width path. The anchor uses matrix inner products (128x128), so the branch classification is the same in both versions: 8 >= 4 x 2 -> outer; 2 < 4 x 2 -> inner.
- Output shapes verify both branches executed: `[8, 128, 128]` and `[2, 128, 128]`; printed branch booleans are computed from the source condition and asserted first (`batch_outer.shape()[0] >= 4 * pool`, `batch_inner.shape()[0] < 4 * pool`).
- Guidance the prose can draw from source (no timings): high-level batched matmul already chooses outer parallel for large batches; a user-driven outer iterator over independent ops should keep each BLAS call single-threaded (`with_blas_num_threads(1)` for raw drivers; high-level calls inside a rayon worker already get width 1), while a single large operation should instead use inner parallelism (pool-width BLAS). The anchor's three structures show what each choice requests; it does not claim which is faster.

### 1.5 Thread count as device identity (`thread_identity_01`)

- `same_device` compares thread count and default order for CPU threaded devices: `DeviceOpenBLAS` `crates-device/rstsr-openblas/src/device.rs:39-44`; `DeviceFaer` `rstsr-core/src/device_faer/device.rs:48-53`; the trait requirement is `rstsr-core/src/storage/device.rs:5-7`. The base `DeviceCpuRayon` implementation compares only default order (`feature_rayon/device.rs:85-88`), but the concrete devices used here add the thread count. 0.10.4 has the same concrete implementations (`reg/rstsr-openblas-0.10.4/src/device.rs:40-44`; `reg/rstsr-core-0.10.4/src/device_faer/device.rs:47-51`).
- Hence `DeviceOpenBLAS::new(2)` and `DeviceOpenBLAS::new(4)` are different devices, while two independently constructed `new(2)` values are the same device (they still own different pools; see 1.1).
- The same check guards high-level call boundaries:
  - `solve_general_f`: `rstsr_assert!(device.same_device(b.device()), DeviceMismatch)?` at `rstsr-linalg-traits/src/ref_impl_blas.rs:1895` (0.10.4: `reg/rstsr-linalg-traits-0.10.4/src/ref_impl_blas.rs:163`);
  - `GEMM` builder: `rstsr-blas-traits/src/blas3/gemm.rs:110-111`;
  - binary operator forms: `rstsr-assert!` in the `_f` implementations (`rstsr-core/src/tensor/operators/op_binary_arithmetic.rs:1586`; 0.10.4: `:304`) and the operator wrappers call `.rstsr_unwrap()` (`:139`; 0.10.4 `:127`), so they panic on mismatch;
  - the generated linalg API documents that `func` unwraps the fallible result and panics (`rstsr-linalg-traits/src/traits_def.rs:81-88`; 0.10.4 equivalent `:30-39`), while `func_f` returns `Result`.
- Error shape: `RSTSRError::DeviceMismatch(String)` (`rstsr-common/src/error.rs:33`, enum derives `Debug` at `:14`); `Error { inner, backtrace }` (`:71-75`); `rstsr_assert!` builds a message containing `file!():line!()`, `Error::DeviceMismatch`, the condition, and any formatted detail (`:183-210`). The message therefore contains a registry path the listing must not print. Anchor 5 asserts only `format!("{:?}", err.inner).contains("DeviceMismatch")` and prints the stable label `DeviceMismatch`.
- `solve_general_f` body: `ref_impl_blas.rs:1886-1901` (0.10.4 `:154-169`). With `a = diag(2, 4)` and `b = [[8, 4], [2, 6]]`, the solution is `[[4, 2], [0.5, 1.5]]`; all four entries are asserted and printed. `x` is on the 2-thread device (asserted).
- Re-homing: `change_device` consumes the tensor, moves its `Vec` storage into a `Storage` tagged with the target device, and keeps the layout: `crates-device/rstsr-openblas/src/conversion.rs:14-23`; `impl_change_device!(DeviceBLAS, DeviceBLAS)` at `:43` (0.10.4: `:14, :43`). Anchor 5 moves `b` from the 4-thread device to the 2-thread device, then the same `solve_general_f` call succeeds.
- Caveats for prose:
  - `new(0)`'s identity depends on the current rayon pool width (16 on this host); `new(0)` and `new(2)` would be `same_device` on a 2-thread pool. The anchor uses explicit 2 and 4 so the result is host-independent.
  - Raw driver calls (`driver_gemm`, LAPACK FFI drivers) receive raw pointers and cannot check device values; the check lives in the builder/high-level wrappers (`gemm.rs:110-111`, linalg assertion above). Do not claim that a raw pointer call checks identity.
  - The generic binary operator path panics via `rstsr_unwrap`; use `_f` forms when a mismatch should be handled. The anchor demonstrates `solve_general_f`, not the panic form, so the test suite stays green.

### 1.6 Process and environment limits (`thread_env_01`)

`thread_env_01` asserts only deterministic API behavior (new(0) follows the current rayon pool; new(3) is 3; `with_blas_num_threads(4)` reads 4 and restores the prior value). Its "documented environment controls" table prints documentation-derived scope, not measurements. Evidence by variable:

| Variable | Evidence | What the source states (basis of the printed line) | 0.10.4 status |
| --- | --- | --- | --- |
| `RAYON_NUM_THREADS` | `rstsr-core/src/feature_rayon/device.rs:56-74` (0.10.4: `:53-73`) | `generate_pool(0)` uses `rayon::current_num_threads()`; docs list `RAYON_NUM_THREADS`, after the current pool and initialized global pool, before logical CPUs; `new(n)` uses `n` | Present in 0.10.4 docs |
| `OPENBLAS_NUM_THREADS` | `crates-device/rstsr-openblas/src/threading.md:39-43`; `readme.md:68` | Set a process default with `OPENBLAS_NUM_THREADS`/`OMP_NUM_THREADS`; `OPENBLAS_NUM_THREADS` and the other OpenBLAS env variables do not set the pin; only the explicit setter does | Absent from 0.10.4 docs; runtime behavior is OpenBLAS's |
| `OMP_NUM_THREADS` | `threading.md:38-49, 51-57`; `readme.md:64,68`; `threading.rs:211-217` | OpenMP team default; the OpenMP build's setter writes the calling thread's ICV; it can be smaller than a pin and make `T < P` | Absent from 0.10.4 docs |
| `OMP_THREAD_LIMIT` | `threading.md:56-57, 102, 140` | Smaller than `P` or `Q` it can hang a call even without a pin (also on OpenBLAS 0.3.28); `omp_set_num_threads` cannot raise the limit; keep it `>= P` and `>= Q` | Absent from 0.10.4 docs |
| `OMP_DYNAMIC` | `threading.md:61` | "reduce the team below `Q`" (`Q` is the queue width OpenBLAS launches, `Q <= P`) | Absent from 0.10.4 docs |
| `OMP_ADAPTIVE` | `threading.md:63-66` | `OMP_ADAPTIVE=1` is OpenBLAS-specific: passes `num_threads(Q)` to the parallel region, overrides the ICV in the ordinary case, but cannot override `OMP_THREAD_LIMIT` or nested serialization | Absent from 0.10.4 docs |
| `BLIS_NUM_THREADS` | `crates-device/rstsr-aocl/readme.md:7-27`; `crates-device/rstsr-aocl/src/threading.rs:23-49` | A thread without a stored width takes it from OpenMP (`OMP_NUM_THREADS`, `omp_set_num_threads`) and follows that live; `BLIS_NUM_THREADS`, a BLIS setter, or `bli_thread_set_num_threads` before the thread's first BLIS call stores a width, after which AOCL ignores `omp_set_num_threads` on that thread until `bli_thread_reset()` | 0.10.4 `rstsr-aocl` readme has no threading section |
| `VECLIB_MAXIMUM_THREADS` | `crates-device/rstsr-accelerate/src/threading.md:103-110` | Process-wide cap read once at the first Accelerate call; `setenv` after is ignored; only `1` changes behavior (serial Accelerate); values > 1 are a ceiling; it cannot raise the width | `rstsr-accelerate` 0.10.4 is not present in the book registry/book; not compiled |
| `MKL_NUM_THREADS`, `KML_NUM_THREADS` | repo-wide grep of `*.rs`/`*.md` (excluding `book/`): no matches | Not documented in this repo; do not make crate claims. Cite vendor docs if the page mentions them | N/A |

How the table's "not only defaulting" theme is grounded:
- `OMP_THREAD_LIMIT` is a cap that `omp_set_num_threads` cannot raise (`threading.md:100-102`), and can hang a call even without a pin (`:56-57`).
- `OMP_DYNAMIC` can reduce the team below the queue width (`:61`).
- `OMP_ADAPTIVE` is an override that still cannot beat `OMP_THREAD_LIMIT` or nested serialization (`:63-66`).
- `BLIS_NUM_THREADS` stores a per-thread width that makes AOCL ignore later `omp_set_num_threads` on that thread (`aocl readme.md:23-27`; `aocl threading.rs:42-48`).
- `VECLIB_MAXIMUM_THREADS` is a one-shot process-wide cap; only 1 changes behavior and it cannot raise the width (`accelerate threading.md:105-110`).
- `OPENBLAS_NUM_THREADS` does not set the explicit-setter pin (`threading.md:41-42`); only the explicit setter does.

Other environment facts:
- The pin itself is created only by `openblas_set_num_threads*` (including `_local`), not by the env vars; with OpenBLAS >= 0.3.34 on an OpenMP build, a team narrower than the pin can hang (HEAD `threading.md:1-49`; `readme.md:65-71`). Host is 0.3.32, so this is not exercised.
- `OMP_PROC_BIND`, `OMP_PLACES`, `OMP_WAIT_POLICY`, `GOMP_SPINCOUNT`, `GOMP_CPU_AFFINITY`, `KMP_BLOCKTIME`, `KMP_AFFINITY` have no matches anywhere in the repo's `*.rs`/`*.md` (excluding `book/`). They appear in `thread_measure_01` only because a reader must record them before comparing local runs; they are runtime controls (libgomp, libiomp, standard OpenMP), not RSTSR/OpenBLAS crate-documented behavior. Prose must label them that way.
- `RAYON_NUM_THREADS` in `rstsr-native-impl/src/cpu_rayon/{assignment,reduction}.rs` appears only in comments about `PARALLEL_SWITCH` scaling (`:6` and `:10` respectively); the authoritative docs are in `feature_rayon/device.rs:56-72`.
- `available_parallelism` in anchor 7 is `std::thread::available_parallelism`, which can reflect affinity/cgroup limits; the printed value is the host's available parallelism (16), not necessarily physical/logical core count.

### 1.7 Measurement condition block (`thread_measure_01`)

- `openblas_config()` returns the linked OpenBLAS configuration string via `openblas_get_config()`: `crates-device/rstsr-openblas/src/lib.rs:28-35` (0.10.4: `reg/rstsr-openblas-0.10.4/src/lib.rs:28-35`).
- `get_parallel()` returns `OpenBLASParallel::{Sequential, Thread, OpenMP}` from `openblas_get_parallel()`: `crates-device/rstsr-openblas/src/threading.rs:17-45` (0.10.4: `:17-45`). Its `Debug` output is `OpenMP` on this host.
- Anchor setup: `DeviceOpenBLAS::new(4)`, two 256x256 f64 tensors created with `linspace(0..1)` and converted with `.into_dim::<Ix2>()` (required because GEMM's builder takes `Ix2` views; `into_shape` yields dynamic dims), `c` from `&a % &b`, and `raw_c` from a raw `GEMM` under `with_blas_num_threads(2)`. Shape, stride, and offset are asserted for `a`, `b`, `c`, and shape/stride for `raw_c`; `dtype: f64` and `device default order: C` are printed conditions (default order from `DeviceBaseAPI::default_order`; features-default builds the row-major default, cf. `device_selection.rs:47-48`).
- High-level width: for this 2-D x 2-D input, `DeviceOpenBLAS::matmul` passes the current pool (`matmul.rs:683`) to `matmul_row_major_blas`, where `nthreads` is the pool width (4; `:459-462`) and rule 2 wraps the call in `with_num_threads(4, ...)` (`:494-502`). The anchor's printed "BLAS width set by top-level matmul (pool width): 4" is therefore a source rule, not an in-call read-back. The comment on lines 402-403 notes the override behavior.
- Raw driver width: `GEMM::default().a(a.view()).b(b.view()).build().unwrap().run().unwrap().into_owned()` goes through `gemm.rs:52,104,172` with no internal wrapper; under `with_blas_num_threads(2)` the read-back inside the closure is 2 (`raw_threads`), and `raw_c` is shape `[256, 256]`, stride `[256, 1]`. This is the only in-call BLAS-width read in the listing.
- Layout printing uses `shape()`, `stride()`, and `layout().offset()` (`Layout::offset` is public at `rstsr-common/src/layout/layoutbase.rs:56`) instead of the dimension-type-dependent `layout()` debug output; the result is stable and independent of `Ix2`/dyn. All three tensors are row-major C-contiguous with shape `[256, 256]`, stride `[256, 1]`, offset 0.
- Environment recording: `RAYON_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `OMP_THREAD_LIMIT`, `OMP_DYNAMIC`, `OMP_ADAPTIVE`, `OMP_PROC_BIND`, `OMP_PLACES`, `OMP_WAIT_POLICY`, `GOMP_SPINCOUNT`, `GOMP_CPU_AFFINITY`, `KMP_BLOCKTIME`, `KMP_AFFINITY`, printed with `<unset>` when absent. On this host: three set to 16; the rest unset. See 1.6 for documentation status.
- No timing is printed and no elapsed time is measured. The block is a condition record, not a benchmark. Repeated-run protocol (warm-up, multiple runs, recording spread/median) belongs in prose; the anchor deliberately contains no timing output and no performance claim.
- Host-dependent lines: `openblas config` (system library build), `parallel mode`, `available parallelism`, all `env` lines, and indirectly `device default order` if feature defaults change. See section 4.4.

## 2. Final anchors and exact printed output

All anchors are in `book/listings/features-default/tests/cpu_threading.rs`. Exact stdout was captured per test (`--exact <test> --nocapture --test-threads=1`), with the libtest `test <name> ... ` prefix and trailing `ok` removed. Harness `--nocapture` interleaves tests; the per-test runs isolate each block. The `// output:` comments in the file match the lines below byte-for-byte.

### 2.1 `thread_pool_01` (`example_thread_pool`, lines 10-84)

```
DeviceFaer::new(2): pool threads = 2
DeviceFaer::new(0) follows the current rayon pool = true
DeviceOpenBLAS::default() follows the current rayon pool = true
clone shares the pool = true, new(2) builds its own pool = true
set_num_threads(3): pool threads = 3
set_num_threads(3) on DeviceOpenBLAS: pool threads = 3, BLAS threads unchanged = true
DeviceOpenBLAS::new(2): pool threads = 2, BLAS threads inside with_blas_num_threads(1) = 1
```

### 2.2 `thread_blas_01` (`example_blas_thread_api`, lines 89-139)

```
with_blas_num_threads(1): inside = 1, then restored to initial = true
set_blas_num_threads(2): read back = 2, rayon pool = 2
with_blas_num_threads(3): inside = 3, then restored to 2 = true
nested wrapper: inner = 2, outer after = 1
```

### 2.3 `thread_parallel_iter_01` (`example_parallel_iter`, lines 144-196)

```
outside a rayon worker: device pool selected = true, BLAS call threads = 2
inside axis workers: device pool selected = false, BLAS call threads = [1, 1, 1, 1]
axis results c[2, 3]: 362 794 1226 1658
```

### 2.4 `thread_oversubscribe_01` (`example_oversubscribe`, lines 201-274)

```
oversubscribing structure: 4 workers x 2 BLAS threads = 8
outer-parallel alternative: 4 workers x 1 BLAS thread = 4
inner-parallel alternative: 1 call x 8 BLAS threads
batched [8, 128, 128] @ [128, 128]: shape [8, 128, 128], outer-parallel branch = true
batched [2, 128, 128] @ [128, 128]: shape [2, 128, 128], inner-parallel branch = true
```

### 2.5 `thread_identity_01` (`example_thread_identity`, lines 279-319)

```
same_device(new(2), new(4)) = false
same_device(new(2), new(2)) = true
solve_general_f on thread counts 2 and 4: DeviceMismatch
[[ 4 2]
 [ 0.5 1.5]]
```

### 2.6 `thread_env_01` (`example_thread_environment`, lines 324-379)

```
new(0) follows the current rayon pool: true
new(3) ignores the rayon pool width: true
with_blas_num_threads(4): inside 4 = true, restored = true
documented environment controls:
RAYON_NUM_THREADS: influences rayon's global pool; new(0) copies
  rayon::current_num_threads() at construction, new(n) uses n
OPENBLAS_NUM_THREADS: OpenBLAS process default; it does not set the explicit-setter pin
OMP_NUM_THREADS: OpenMP team default; the OpenMP build's setter writes the calling thread's ICV
OMP_THREAD_LIMIT: hard cap on the OpenMP team; omp_set_num_threads cannot raise it
OMP_DYNAMIC: may reduce the OpenMP team below the requested width
OMP_ADAPTIVE: OpenBLAS-specific; cannot override OMP_THREAD_LIMIT or nested serialization
BLIS_NUM_THREADS: AOCL/BLIS stores a per-thread width; AOCL then ignores
  omp_set_num_threads on that thread until bli_thread_reset()
VECLIB_MAXIMUM_THREADS: Accelerate process-wide cap, read once at the first
  Accelerate call; only 1 changes behaviour and it cannot raise the width
```

### 2.7 `thread_measure_01` (`example_thread_measurement`, lines 384-477)

Host-dependent block; recorded on this host (16 available threads, OpenBLAS 0.3.32 OpenMP, `RAYON_NUM_THREADS=OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=16`, other listed vars unset):

```
backend: DeviceOpenBLAS
openblas config: OpenBLAS 0.3.32 NO_LAPACKE DYNAMIC_ARCH NO_AFFINITY USE_OPENMP Cooperlake MAX_THREADS=128
parallel mode: OpenMP
available parallelism: 16
dtype: f64
device default order: C
pool threads: 4
BLAS width set by top-level matmul (pool width): 4
BLAS width in raw call under with_blas_num_threads(2): 2
a: shape [256, 256], stride [256, 1], offset 0
b: shape [256, 256], stride [256, 1], offset 0
c: shape [256, 256], stride [256, 1], offset 0
env RAYON_NUM_THREADS=16
env OPENBLAS_NUM_THREADS=16
env OMP_NUM_THREADS=16
env OMP_THREAD_LIMIT=<unset>
env OMP_DYNAMIC=<unset>
env OMP_ADAPTIVE=<unset>
env OMP_PROC_BIND=<unset>
env OMP_PLACES=<unset>
env OMP_WAIT_POLICY=<unset>
env GOMP_SPINCOUNT=<unset>
env GOMP_CPU_AFFINITY=<unset>
env KMP_BLOCKTIME=<unset>
env KMP_AFFINITY=<unset>
```

## 3. Working tree (HEAD) versus executable 0.10.4

Cargo compiled crates.io `0.10.4`; the working tree is `0.11.0-alpha.1` plus documentation commits. The listings were executed only against 0.10.4 (and the host's system OpenBLAS 0.3.32). HEAD API presence used by the anchors was checked statically (prelude exports, `DeviceOpenBLAS`, `DeviceMatMulAPI::matmul`, `GEMM` builder, `solve_general_f`, `change_device`, `axes_iter`/`into_par_iter`); no HEAD compile was run.

| Topic | 0.10.4 (executed) | HEAD (source) | Evidence |
| --- | --- | --- | --- |
| OpenBLAS >= 0.3.34 process-wide pin | No pin handling; OpenMP setter directly calls `omp_set_num_threads(n)` | Resolves `blas_is_num_threads_set_explicitly`; if a pin exists and `n != P`, uses `max(n, P)` and warns once; docs describe the hang contract | 0.10.4 `reg/rstsr-openblas-0.10.4/src/threading.rs:56-65`; HEAD `crates-device/rstsr-openblas/src/threading.rs:49-124,140-150` |
| OpenBLAS threading docs | No `src/threading.md`; `readme.md` is 60 lines and ends with the compatibility matrix; no "Thread-count control" section | `src/threading.md` exists (`#![doc = include_str!("threading.md")]` at `threading.rs:1`); `readme.md:63-77` adds the thread-control and pin section | 0.10.4 `readme.md` (60 lines; grep for `Thread-count`/`OPENBLAS_NUM_THREADS` empty); HEAD `readme.md:63-77`; `src/threading.md` 164 lines |
| `BlasThreadAPI` docs | Minimal module/method docs; trait and `with_blas_num_threads` default identical | Expanded docs: backend-dependent scope, best-effort restore, advisory `nthreads`, Accelerate model (`1`/`0`), restore not on panic | 0.10.4 `reg/rstsr-blas-traits-0.10.4/src/threading.rs:1-19`; HEAD `rstsr-blas-traits/src/threading.rs:1-39` |
| OpenBLAS setter/getter runtime | OpenMP: `omp_set_num_threads` / `omp_get_max_threads`; pthread: `openblas_set_num_threads` / `openblas_get_num_threads`; `INTERNAL` mutex; same `with_num_threads` save/set/restore | Same, plus pin guard in the OpenMP setter; docs add the pin caveat to `get_num_threads`/`with_num_threads` | 0.10.4 `threading.rs:51-76,100-140`; HEAD `threading.rs:130-165,207-237,243-255` |
| `matmul` broadcast outer/inner rule | `if n_task >= 4 * nthreads` (no vector-inner exception); outer parallel uses `with_num_threads(1)` per batch, else sequential outer with `with_num_threads(nthreads)` | `let vec_inner = lc_matmul.shape()[0] == 1 || lc_matmul.shape()[1] == 1; if !vec_inner && n_task >= 4 * nthreads`; same outer/inner bodies; adds comment that vector-shaped inner products are memory-bound | 0.10.4 `matmul.rs:157,179,191`; HEAD `matmul.rs:527-528,550,562` |
| `matmul` dispatch/notices | No `gemv` fast path for `(2,1,1)`/`(1,2,1)`; `gemm_blas_ix2_no_conj_dispatch`; no mixed-dtype notice | Adds gemv dispatch for `(2,1,1)`/`(1,2,1)`, mixed-dtype naive-kernel notice, and renames the dispatch helper to `matmul_blas_ix2_no_conj_dispatch`; 2-D x 2-D and 3-D x 2-D matrix products used here take the same paths | HEAD `matmul.rs:476-502,527-579`; 0.10.4 `matmul.rs:118-135,157-200`; HEAD module `matmul_impl.rs`/mixed-dtype module |
| Matmul/linalg per-call width | Same `get_current_pool().map_or(1, ...)` + inner `with_num_threads`/`with_blas_num_threads` wrapper | Same; only line numbers/docs changed | matmul `:459-462,494-502,683`; linalg `:30,36,1896-1898`; 0.10.4 equivalents above |
| `DeviceCpuRayon`/`DeviceFaer`/`DeviceOpenBLAS` pool behavior | Same struct, `new`, `generate_pool`, `Default`, `Clone`, `get_current_pool`, `same_device` | Only module-level doc lines added to `feature_rayon/device.rs` and `device_faer/device.rs`; `crates-device/rstsr-openblas/src/device.rs` is byte-identical (`diff -q` empty) | `diff -u reg/...` for the three files; `device.rs` no diff |
| `solve_general_f` and `same_device` | Same check and nthreads wrapper | Same | 0.10.4 `ref_impl_blas.rs:154-169`; HEAD `:1886-1901` |
| `change_device` | Same move-storage re-home | Same | `conversion.rs:14-23,43` in both (0.10.4 line numbers identical) |
| AOCL threading docs | `rstsr-aocl` 0.10.4 readme has no threading section | HEAD `readme.md:7-27` adds thread-local BLIS control and `BLIS_NUM_THREADS` semantics; `src/threading.rs:23-49` adds matching docs | grep of `reg/rstsr-aocl-0.10.4/readme.md` for thread terms is empty; HEAD lines above |
| Accelerate threading docs | No `rstsr-accelerate` 0.10.4 in the registry; features-default does not compile Accelerate | `src/threading.md` documents the model switch, nesting policy, and `VECLIB_MAXIMUM_THREADS`; `rstsr-accelerate` 0.11.0-alpha.1 is in the registry | `reg/rstsr-accelerate-0.11.0-alpha.1`; `crates-device/rstsr-accelerate/src/threading.md:1-15,40-66,103-110` |
| `rt::blas`/prelude exports | `DeviceOpenBLAS` at prelude `:45`; `rt::blas` at `:178` | `DeviceOpenBLAS` at `:64`; `rt::blas` at `:270` | 0.10.4 `rstsr-0.10.4/src/prelude.rs`; HEAD `rstsr/src/prelude.rs` |
| Listing APIs | All anchors compile and pass on 0.10.4 | Static check: `DeviceOpenBLAS`/`DeviceFaer`/`DeviceRayonAPI`/`BlasThreadAPI`/`GEMM`/`solve_general_f`/`change_device`/`axes_iter`+`into_par_iter`/`openblas_config`/`get_parallel` present; expected output unchanged because the changed paths (pin, `vec_inner`, gemv, notices) are not exercised differently by the anchor inputs | sections 1.1-1.7; 0.10.4 and HEAD line references |

Implications for the page:
- The pin guard, the `threading.md` contract, and the env-variable documentation are HEAD (and OpenBLAS >= 0.3.34) material. The executable listing and its output are from 0.10.4 + OpenBLAS 0.3.32, so the page must not imply the listing exercised a pin.
- The `vec_inner` exception in HEAD's batched rule is a behavior change relative to 0.10.4. The anchor's batches are matrix inner products, so the printed branch booleans are valid in both. Do not write a rule for vector-shaped batches without saying it is HEAD behavior.
- The listing's visible behavior otherwise matches both versions; no anchor relies on a 0.11-only API or a HEAD-only branch outcome.

## 4. Uncertainties, caveats, and prose cautions

### 4.1 High-level wrapper override (most important)

- Do not write "`with_blas_num_threads(2, || &a % &b)` confines the matmul to 2 threads." For a top-level 2-D matmul, `matmul_row_major_blas` computes `nthreads` from the pool (4 here) and calls `with_num_threads(4, ...)` inside the user's wrapper; the GEMM call runs with the inner setting. The user's 2 is restored only after the call, so an in-closure read-back shows 2 while the call used 4. The same holds for linalg (`ref_impl_blas.rs:36,1898`) and for any other high-level call that wraps its BLAS call this way. Sources: `matmul.rs:459-462,494-502,683`; `ref_impl_blas.rs:30-36,1896-1898`; `rstsr-blas-traits/src/threading.rs:33-39`; `crates-device/rstsr-accelerate/src/threading.md:51,63-66` (states it is pre-existing on every RSTSR BLAS backend).
- To confine a top-level high-level call: use `DeviceOpenBLAS::new(1)` / a 1-wide pool (or, for the raw driver, `with_blas_num_threads(1, || GEMM...)`). Top-level `with_blas_num_threads` still affects raw `rt::blas` drivers and direct `set/get` reads; it does not override a high-level call's own width (pool width outside workers, 1 inside workers), because the high-level call's inner wrapper sets that width while it runs. Also note: a batch that takes the outer-parallel branch uses width 1 per batch by RSTSR's own rule (`matmul.rs:550`).
- The listing now teaches this two ways: `thread_blas_01` demonstrates the inner-overrides-outer mechanism with nested `with_blas_num_threads` (no high-level call needed), and `thread_measure_01` labels the high-level width as the pool-width rule and reads the in-call width only for a raw `GEMM`. The original planned `(device.get_blas_num_threads(), &a % &b)` read was removed because it labeled the post-call restored value as the in-call width.

### 4.2 In-call width labels and pthread portability

- `thread_parallel_iter_01` prints "BLAS call threads = 2 / [1, 1, 1, 1]" from the source expression, not from an in-call read; see 1.3. Prose should say "the width RSTSR passes for the call" rather than claiming a direct measurement.
- `thread_oversubscribe_01`'s 4 x 2 and 4 x 1 lines describe requested widths; the anchor does not read those values inside concurrent workers. Rationale: on a pthread build the setter is process-global and restore is best-effort; concurrent reads/restores can observe other workers' transient values. Only the sequential inner-parallel read (`8`) is asserted. Prose should call the first two structures "requested" composition. The word "oversubscribe" is structural (requested workers x inner width > pool width), not a measured performance statement.
- With `OMP_THREAD_LIMIT`, `OMP_DYNAMIC`, or an OpenBLAS pin (0.3.34+), an actual team may be narrower/wider than the requested read-back; see 1.6. The anchor reads configured widths on a host with those unset.

### 4.3 Environment documentation is not uniform, and some printed variables are not crate-documented

- The repo documents: `RAYON_NUM_THREADS` (`feature_rayon/device.rs:56-72`), `OPENBLAS_NUM_THREADS`/`OMP_NUM_THREADS`/`OMP_THREAD_LIMIT`/`OMP_DYNAMIC`/`OMP_ADAPTIVE` (HEAD `rstsr-openblas` `threading.md`, plus `readme.md`; 0.10.4 docs lack the latter five), `BLIS_NUM_THREADS` (HEAD `rstsr-aocl` docs; 0.10.4 aocl readme lacks the section), and `VECLIB_MAXIMUM_THREADS` (HEAD `rstsr-accelerate` docs; no 0.10.4 accelerate in the book).
- The repo does not document `OMP_PROC_BIND`, `OMP_PLACES`, `OMP_WAIT_POLICY`, `GOMP_SPINCOUNT`, `GOMP_CPU_AFFINITY`, `KMP_BLOCKTIME`, `KMP_AFFINITY` anywhere (`*.rs`/`*.md`, excluding `book/`). They are printed in `thread_measure_01` only as recording conditions for the reader; their semantics are standard OpenMP or runtime-specific (GNU libgomp vs Intel libiomp). Do not attribute them to RSTSR or OpenBLAS docs, and do not state measured effects.
- `MKL_NUM_THREADS` and `KML_NUM_THREADS` have no repository documentation. Do not include them in crate-behavior claims; link vendor docs if the page chooses to mention them. (`MKL_NUM_THREADS=16` happens to be set on this host, but the listing does not read it.)
- `OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS` read-at-library-init timing is not stated in the repo docs; avoid "read once" wording for them (the "read once" statement is documented only for Accelerate's `VECLIB_MAXIMUM_THREADS`).
- The printed environment table asserts no values; it is documentation scope. The runtime assertions in `thread_env_01` are API behaviors, not claims about OpenMP limits. If the page wants to demonstrate a cap (e.g. `OMP_THREAD_LIMIT`), that would be a separate measured experiment; the anchor does not do it, and the task asked for no measured claims in this anchor.
- Host/environment dependence of `thread_env_01` assertions: `with_blas_num_threads(4)` reads 4 only if no environment limit/ICV behavior caps the read-back; `OMP_DYNAMIC`/`OMP_THREAD_LIMIT` can change OpenMP behavior. The recorded run has them unset. `new(0)`/`new(3)` assertions hold with any pool, including a custom current pool.

### 4.4 Host-specific output and measurement-block caveats

- `thread_measure_01`'s `openblas config` string is the system linked library (0.3.32, OpenMP, NO_AFFINITY, MAX_THREADS=128). `parallel mode` would print `Thread` on a pthread build, and `Sequential` on a sequential build; `available parallelism` depends on CPU affinity/cgroups; the `env` values depend on the shell. The `// output:` block records this host with `RAYON_NUM_THREADS=OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=16` and the other listed variables unset. The writer should either keep it as a recorded example with an explicit host note (and tell readers to record their own), or re-run in a chosen environment and update the comment block. Do not present the values as universal.
- `dtype: f64` and `device default order: C` are conditions; the latter follows features-default's default order (cf. `device_selection.rs:47-48`). If a feature variant changes the default order, update the output comment.
- The block prints conditions only; it does not run repeated trials or print spread. The roadmap's "repeated runs" requirement must be covered in prose (e.g., warm-up, N repetitions, record median and spread, repeat on the same host/environment, never compare across different condition tuples). Avoid benchmark-leaderboard framing, measured speedups, or RUAA numbers/policy (roadmap 2G; trajectory notes).
- The `available parallelism: 16` line came from `std::thread::available_parallelism()`; it is not the same as logical CPUs in all environments (affinity/cgroups can reduce it). Label accordingly if discussed.

### 4.5 OpenBLAS pin and 0.3.34+

- Host OpenBLAS is 0.3.32, which has no pin; all runtime results here are without a pin. The pin guard and env contract are HEAD docs for OpenBLAS >= 0.3.34 on an OpenMP build; a page discussing them should cite `crates-device/rstsr-openblas/src/threading.md` and `readme.md:63-77`, and note the guard is best-effort (only calls through `set_num_threads` after the pin; direct `cblas_*`/LAPACK calls are not protected; a thread whose ICV is already narrower can still hang). Do not imply the listing tested a pin.
- `get_parallel()` can panic on an OpenMP-built OpenBLAS when the crate was built without `openmp`/`dynamic_loading` (`threading.rs:29-40`); the book build enables `openmp` (and links gomp via RUSTFLAGS on this host). This is not an anchor path on the recorded build.

### 4.6 Identity and pool edge cases

- `same_device` also compares default order (`device.rs:40-44`); two devices with the same thread count but different default order are different. The anchor holds default order fixed (C) and varies only the count.
- `new(0)` identity is host/pool dependent: `new(0)` copies the current pool width, which is 16 here; `new(0)` and `new(2)` are different here but could be the same on a 2-thread environment. The anchor uses explicit 2 and 4.
- Two independently constructed `new(2)` devices are `same_device` but own separate pools (anchor 1's pointer assertions); cloning shares the pool. Do not conflate "same device identity" with "same pool".
- Generic operators and `solve_general` panic on mismatch (`rstsr_unwrap`; `traits_def.rs:81-88`), while `_f` forms return `Result` (`solve_general_f`); raw driver calls receive raw pointers and do not perform the device check (the builders do: `gemm.rs:110-111`, linalg check). The page's identity lesson should say which API checks.
- `change_device` moves the storage to the target device (no element copy in the same-raw-`Vec` OpenBLAS case); the anchor's `b` is consumed. It does not "convert" data; only the device tag changes.

### 4.7 Pool coverage wording

- "The device pool covers RSTSR's own rayon-backed operations" means auto-impls fetch `get_current_pool()` and install/pass it (`auto_impl/op_with_func.rs:25-26`, OpenBLAS `rayon_auto_impl`); it does not mean every operation is parallel or uses the device pool: size thresholds (`PARALLEL_SWITCH` comments in `rstsr-native-impl/src/cpu_rayon/assignment.rs:5-9`, `reduction.rs:9-12`), serial fallbacks when `pool.is_none()` (`assignment.rs:60-62`), and parent-pool execution (`reduction.rs:65-68`) all apply. `get_num_threads` docs explicitly say the width is not related to whether current work runs in parallel (`feature_rayon/device.rs:11-15`).
- Inside a rayon worker (including a worker of the device's own pool), `get_current_pool()` is `None`; the parent pool or a serial path handles RSTSR kernels, and high-level BLAS calls use width 1. Anchor 3's iterator runs on the current global rayon pool; anchor 4's install runs on the device pool; both satisfy the same `None` rule.

### 4.8 0.10.4 vs HEAD for prose

- Any statement about the pin, `threading.md`, env-variable tables in `rstsr-openblas`, `BLIS_NUM_THREADS`/AOCL threading docs, Accelerate's `VECLIB_MAXIMUM_THREADS` docs, or the `vec_inner` exception is HEAD-only relative to the executable 0.10.4 crates. Attribute those to current source/HEAD (and, for pin, OpenBLAS >= 0.3.34) so the page does not claim behavior the listing did not test.
- No anchor uses `MKL_NUM_THREADS`/`KML_NUM_THREADS` or AOCL/Accelerate code; those statements in anchor 6 are documentation summaries only.

## 5. Validation actually run

1. Focused listing tests (from `book/`):
   ```
   RUST_BACKTRACE=1 RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 \
   RUSTFLAGS="-l openblas -l gomp -l lapack" \
   cargo test -p features-default --test cpu_threading \
     -- --nocapture --test-threads=1
   ```
   Result: `7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out`; finished in 0.01 s on this host.
2. Per-test exact stdout capture for all seven tests and automated comparison against each anchor's `// output:` block: all match.
3. Automated assertion-order check over anchors: all assertions appear before the first `println!` in every anchor.
4. Full features-default workspace: `cargo test -p features-default -- --test-threads=1` (same environment): 16 test binaries, `124 passed; 0 failed; 0 ignored`.
5. Stable `rustfmt --check --edition 2021 book/listings/features-default/tests/cpu_threading.rs`: exit 0 (warnings about unstable nightly options only, because the book's `rustfmt.toml` sets nightly-only options; the same warnings appear for existing files). Nightly rustfmt was not used to rewrite the file; it would reflow the intentional long output comment for the OpenBLAS config string.
6. Whitespace/format checks on the new file: no trailing whitespace, no line >120 columns, all ASCII, no em/en dashes, no forbidden local/trajectory/RUAA/timing/speedup/benchmark wording. `git diff --check` is clean for tracked changes; `git diff --no-index --check /dev/null <new file>` produced no whitespace diagnostics.
7. `git status --short`: only `book/listings/features-default/tests/cpu_threading.rs` is added by this task; other modified/untracked files belong to other workers/packages and were not touched.

Not run: HEAD compile of the listing (only static API checks), full book gate (`npm run clear && npm run build`, both locales), AOCL/Accelerate/MKL/BLIS/KML device builds, pthread OpenBLAS build, OpenBLAS >= 0.3.34 pin behavior, repeated-run/timing experiments, and benchmark comparisons. No commit, push, fetch, rebase, or worktree was performed.

## 6. Prose handoff notes

Suggested page mapping (title not yet created at the time of this report; module doc uses the neutral "CPU threading and parallel BLAS page"):

1. Two thread pools: `thread_pool_01` (device-owned rayon pool: explicit width, new(0)/default, clone/new ownership, pool does/does not cover; BLAS count is separate) and `thread_blas_01` (external BLAS API: what it sets, restore, nested wrapper mechanism, rayon pool unchanged, OpenMP per-thread vs pthread process-global, pin caveat from HEAD docs).
2. Calls in parallel iteration: `thread_parallel_iter_01` (inside a rayon worker `get_current_pool()` is None; high-level calls use width 1; outside use pool width; parent-pool/serial kernel policy; per-call scope and the user-wrapper override caveat). Include the three practical rules: high-level calls size themselves; top-level confinement uses `new(1)`/narrow pool; raw drivers honor `with_blas_num_threads`.
3. Oversubscription and choosing outer vs inner: `thread_oversubscribe_01` (three explicit structures + RSTSR's batch-size rule; requested widths vs pool width; outer parallel with 1 BLAS thread per batch vs inner parallel with pool width; no timing claims; HEAD's vector-inner exception if mentioned).
4. Identity: `thread_identity_01` (thread count + default order in `same_device`; `new(2)` vs `new(4)`; `solve_general_f` returns `DeviceMismatch`; `change_device` re-homes; operator forms panic; `_f` forms for recovery; error message contains file:line so print a stable label).
5. Environment: `thread_env_01` (documented controls table; caps/overrides mean a requested count is not the whole story; `OPENBLAS_NUM_THREADS` doesn't set the pin; HEAD-only pin/env docs; MKL/KML not repo-documented; wait/placement vars are recording-only in the measurement block).
6. Measurement: `thread_measure_01` (condition block: backend build, dtype/order, shapes/strides/offsets, pool and BLAS width, env vars; host-specific example output; add repeated-run protocol and no-benchmark framing in prose; no timing in the anchor; record which call path/width rule applies).

Imports: the listing file's only module-level import is `use rstsr::prelude::*;`. Each anchor carries its own local imports as needed: `rt::blas::BlasThreadAPI`, `rt::blas::GEMM`, `rayon::prelude::*`, and `rstsr_openblas::{openblas_config, threading::get_parallel}`. The page should either say that the snippets include their imports or put a matching import block above the examples. If both `rstsr_core::prelude::*` and `rstsr::prelude::*` are glob-imported, `rt` is ambiguous (verified), so the listing uses `rstsr::prelude::*` only; that matches `device_selection.rs`.

Host-dependent outputs: `thread_measure_01` (and the env lines) are host-specific; `thread_env_01`'s booleans are stable on the recorded default environment; all other outputs are deterministic on this host. If the writer wants a "no env vars set" example, re-run with a clean environment and update `thread_measure_01`'s block and the note in the prose.

OpenBLAS pin: if the page mentions `openblas_set_num_threads*`, link the HEAD `threading.md`/readme contract and say the listing ran against OpenBLAS 0.3.32 (no pin). Do not present the guard as measured or imply 0.10.4 had it.

## 7. Reproduce exact anchor stdout

From `book/`:

```
RUST_BACKTRACE=1 RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 \
RUSTFLAGS="-l openblas -l gomp -l lapack" \
cargo test -p features-default --test cpu_threading \
  -- --nocapture --test-threads=1
```

The harness interleaves each test's output after its `test <name> ... ` prefix; for isolated capture use `--exact <test>`:

```
RUST_BACKTRACE=1 RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 \
RUSTFLAGS="-l openblas -l gomp -l lapack" \
cargo test -p features-default --test cpu_threading -- \
  --exact example_thread_measurement --nocapture --test-threads=1
```

Recorded on 2026-12-19, host with 16 available threads, OpenBLAS 0.3.32 (`NO_LAPACKE DYNAMIC_ARCH NO_AFFINITY USE_OPENMP Cooperlake MAX_THREADS=128`), `RAYON_NUM_THREADS=OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=16`, and the other listed environment variables unset.

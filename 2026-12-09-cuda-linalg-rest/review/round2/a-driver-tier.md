# A — driver tier, round-2 review (double check), branch `261209/cuda-linalg-rest` @ `b5680199`

Scope: my round-1 findings R-4, R-10, R-16, R-17, R-20, R-21, R-22, R-23, R-24, R-25, R-26
re-checked at HEAD, plus the five post-review commits (`f45a94ee`, `d079abcf`, `0735ccd4`,
`c47defa3`, `b5680199`) in the files they touch: `rstsr-cuda/src/cusolver_wrap/**` (all files incl.
the `#[cfg(test)]` module of `x_routine.rs`), `rstsr-cuda/src/driver_impl/cusolver/**`,
`rstsr-cuda/build.rs`, `rstsr-blas-traits/src/util/util_eig.rs` and the four CPU eig bridges.
Read-only: the `rstsr` checkout was not modified.

Method: static reading plus `git diff` of the fix commits against their parents; no cargo build
or test was run (the lead owns the lock and the gates). One microbenchmark was run to size the new
pinned workspace (A2): `python3` + `ctypes` on the driver API only — no kernels, no crate code.
Everything about the test suites below comes from the lead's `lead/gates-run.log` (all steps
rc=0 except `check_facade_nodefault`) and from reading the tests.

Reading vs reproduction: R-4/R-10/R-16/R-17/R-20/R-21/R-22/R-23/R-24/R-26 verdicts are from
reading HEAD code, the fix diffs and the CPU twins / LAPACKE sources; A1, A3 and A4 are static
proofs from HEAD code; A2's numbers are measured, its end-to-end cost is not.

## Findings

### A1 — The new workspace-size test passes a destroyed `Params` handle to every query (use-after-free)
- `crates-device/rstsr-cuda/src/cusolver_wrap/x_routine.rs:333` (HEAD `b5680199`); `:34-39` (the destructor)
- category: tests · severity: medium · confidence: confirmed
- prior: new (introduced by `c47defa3`)
- evidence: the test binds a raw handle from a temporary:
  ```rust
  let params = Params::new_f().unwrap().cu();
  ```
  and the guard is destroyed at the end of that statement:
  ```rust
  impl Drop for Params {
      fn drop(&mut self) {
          // SAFETY: created by `new_f`, dropped once
          unsafe { cusolverDnDestroyParams(self.0) };
      }
  }
  ```
  Every `sizes_*` call in `workspace_query_is_pointer_independent` then passes that freed
  `cusolverDnParams_t` to `cusolverDnX*_bufferSize` (`:352-381`). Nothing keeps the `Params` alive:
  `Params::cu()` (`:29-31`) returns the raw pointer, not a borrow.
- why wrong / impact: a `cusolverDnParams_t` is a host-side object; passing a destroyed one is
  API misuse by the library's own contract. The test is the evidence for the R-26 policy ("the
  `*_bufferSize` output does not depend on the operand address", `doc.md:65-67`) and it currently
  proves that only through a dangling handle: it can segfault, or (as on the gate's machine) run
  green because the freed block still looks like a params object. It also silently disables the
  real question the test should answer — whether a *live* params changes the queried sizes.
  This is the one test-only unsafe block in the tree that is actually unsound; the production
  sites all bind `let params = Params::new_f()?;` as a local (`xgetrf.rs:120,197`,
  `xgetrs.rs:47`, `xhetrs.rs:44`, `xhetrf/xsytrf` entry helpers, `xpotrf.rs:138`, `xsyevd.rs:129`,
  `xgeqrf.rs:180`, `xgesvd.rs:363`).
- fix: keep the guard:
  ```rust
  let params = Params::new_f().unwrap();
  let params = params.cu();
  ```
- verify: lead's `cargo test -p rstsr-cuda --lib` (the test is in the lib target); after the fix
  the same assertions must still hold against a live handle — if they do, the R-26 policy has
  real evidence; if not, the policy is wrong and the row-major arms must pack before querying.

### A2 — Each X call allocates and frees a page-locked host workspace: ~0.39 ms measured per call even when the queried host size is zero
- `crates-device/rstsr-cuda/src/cusolver_wrap/x_routine.rs:45-62`; `src/pinned/buffer.rs:65-90, 235-247`;
  call sites `xgetrf.rs:97`, `xpotrf.rs:164`, `xsytrf.rs`→`x_routine.rs:127`, `xhetrs.rs:69`,
  `xsytrs.rs:78`, `xsyevd.rs:152`, `xgeqrf.rs:102`, `xgesvd.rs:393` (`c47defa3`)
- category: performance · severity: medium · confidence: likely (measured microbenchmark; per-call count read from code; end-to-end not measured)
- prior: new (refines R-25; the R-25 contract is met, the cost of meeting it is not)
- evidence: `XWorkspace::new_f` allocates the host side unconditionally, floored at one word:
  ```rust
  let host_words = host_bytes.max(1).div_ceil(core::mem::size_of::<u64>());
  let pinned = DeviceCudaPinned::new_f(device.ordinal())?;
  Ok(Self { device: ..., host: pinned.zeros_f::<u64>(host_words)?, ... })
  ```
  `PinnedBuffer::with_flags_f` does `ctx.bind_to_thread()`, creates a `CU_EVENT_BLOCKING_SYNC`
  event, calls `cuMemHostAlloc`; its `Drop` synchronizes the (never recorded) event and calls
  `cuMemFreeHost`. So every X call is one create-and-destroy cycle of a pin + an event, even when
  `host_bytes == 0` — then the buffer is 8 bytes the call never touches (the note at
  `xgesvd.rs:22-23` contrasts the entries whose queried host size is zero with `Xgesvd`).
  Measured on the review machine (CUDA 13.4 runtime, driver 595.112.07; `python3` ctypes,
  driver-API only, 2000 iterations after warm-up):

  | operation | no other pinned allocation alive | one other live pin |
  |---|---|---|
  | `cuMemHostAlloc(8)` + `cuMemFreeHost` | **390.8 µs** | 2.1 µs |
  | the `XWorkspace` sequence (event create + alloc(8) + sync + event destroy + free) | **384–386 µs** | — |
  | `cudaMemsetAsync(8 B)` (a kernel-enqueue baseline) | 1.2 µs | — |

  The 390 µs is not the allocation itself: releasing the *last* pin on this driver tears down the
  page-locking state and the next allocation rebuilds it. It is reproducible (every iteration,
  alloc ~270 µs / free ~119 µs) and independent of size (8 B and 4 KiB are the same).
- why wrong / impact: rstsr-cuda's internal transfers are pageable `Vec` paths (`transfer.rs`),
  so between two X calls the process normally holds no pinned allocation at all — exactly the slow
  state. On this machine the generic `sysv` arm is two X calls per slice (`Xhetrf`/`Xsytrf`
  factorize + `Xhetrs`/`Xsytrs` solve) ⇒ **≈0.78 ms per slice** of pure host-side pin churn; a
  1000-slice stack pays ~0.8 s before any GPU work. The previous `vec![0u8; ...]` had no pin and no event, i.e. ~0.1 µs. This is a
  regression created by the R-25 fix (the alignment goal was right, the per-call lifetime is the
  problem), and it is invisible in the gate because no benchmark measures it.
- fix: make the pinned workspace reusable: one grow-only pinned scratch per (device ordinal,
  thread) that `XWorkspace` borrows for the call (the device suites run single-threaded, so a
  thread-local cache is natural; keeping one pin alive also moves every call to the ~2 µs row
  above). When `host_bytes == 0` the pinned allocation can be skipped outright: the pointer is
  never dereferenced, and the old code's 1-byte pageable buffer shows a non-null pointer was all
  the call needed (use the same 8-aligned fallback `PinnedBuffer` already has for empty buffers).
- verify: time 1 000 tiny `solve_symmetric` slices (or the `x_routine` test loop) before/after; the
  lead's existing gate will not notice. The claim is driver-specific: a driver that keeps the
  pinning state warm may not reproduce the 390 µs, so the finding stands on "per-call pin churn is
  unnecessary" even if the number is smaller elsewhere.

### A3 — The pointer-independence test cannot see the `gesvd` query policy it is cited for
- `crates-device/rstsr-cuda/src/cusolver_wrap/x_routine.rs:283-318` (`sizes_gesvd`), `:327-381` (test);
  `cusolver_wrap/doc.md:65-67`
- category: tests · severity: low · confidence: confirmed
- prior: R-26 (its regression test)
- evidence: the helper hard-codes "no vectors" and null output pointers:
  ```rust
  cusolverDnXgesvd_bufferSize(handle, params, 'N' as c_schar, 'N' as c_schar, 4, 3, ...,
      a, lda, ..., s, ..., null, 1, ..., null, 1, ..., &mut d, &mut h)
  ```
  The test compares the sizes for `a = base`, `a = null`, `a = base.add(1)` — it exercises the A
  operand only. The driver's row-major arm, however, passes null for `a`, `u` **and** `vt`
  (`xgesvd.rs:358-360`) while the call passes real scratch pointers with `jobu`/`jobvt` from the
  caller (`u_scratch`/`vt_scratch`, `:187-215`); `sizes_gesvd` would need `jobu='A'`, `jobvt='A'`
  and a non-null U/VT to cover that. With `jobu='N'` the output pointers are ignored by definition,
  so the test cannot detect a size formula that depends on their presence — which is exactly the
  under-sizing failure R-26 was afraid of (an undersized workspace is a library write past the
  allocation).
- why wrong / impact: `doc.md:65-67` claims the unit test establishes the address independence that
  justifies the null queries; for `Xgesvd` it does not. No wrong result is demonstrated — the
  entry-level SVD tests pass through the same row-major/null path on this library version — so this
  is a test/claim gap, not a bug. Fix: give `sizes_gesvd` job flags/pointers as parameters and
  compare `query(null, null, 'A','A')` with `query(scratch, scratch, 'A','A')`; or drop the claim
  from `doc.md`.
- verify: the extended test; if the sizes differ, the row-major `Xgesvd` arm must pack the outputs
  before querying (and `A2`'s double workspace for the wide arm gets one more reason to be cached).

### A4 — The build-version short-circuit makes the build constant a floor in every mode, reversing D18 and the route-gate docs
- `crates-device/rstsr-cuda/src/cusolver_wrap/x_symbol.rs:122, 133` (the short-circuit), `:171` (the
  now-gated `mod linked`), `:320-321` (`dynamic-linking` below 13.4 already refuses in `resolve`);
  stale docs `x_symbol.rs:3-11`, `route.rs:4-8`, `doc.md:18, 52-60`
- category: spec / docs / build · severity: medium · confidence: confirmed
- prior: R-10 (FIXED_INCOMPLETE: the link failure is fixed, the replacement contract is not)
- evidence: `0735ccd4` added, in both probes,
  ```rust
  if !cfg!(cusolver_x_symbols) || gate() == Gate::Legacy {
      return false;
  }
  ```
  and cfg-gated the direct-link declarations (`#[cfg(all(feature = "dynamic-linking", cusolver_x_symbols))] mod linked`).
  The gate fix is real: a `dynamic-linking` build below 13.4 no longer references the 13.4 symbols,
  and `resolve` has an explicit `#[cfg(all(feature = "dynamic-linking", not(cusolver_x_symbols)))]
  let resolved: Result<T, ()> = Err(());` (`:320-321`). But the probe short-circuit now applies in the **default
  `dynamic-loading` mode** too: a build that resolved a toolkit below 13.4 answers "unavailable"
  without asking the loaded library. `PLAN` D18 says the opposite in three ways ("features declare
  intent (never `cfg`'d on in code)", "`dynamic-linking` falls back to the build const as the
  ceiling", "the build const is *not* a ceiling in the default mode (measured: a 13.2 build called
  a 13.4 entry)"); `GRILL-R10` records "the **loaded library is the only input** in the default
  `dynamic-loading` mode"; `x_symbol.rs:5-11` ("even though a binary built for an older toolkit can
  call it (measured: a 13.2 build called `cusolverDnXhetrf`…)" / "rstsr asks the loaded library for
  the symbol instead… the only one that survives both mismatches") and `route.rs:4-8` ("The route of
  a version-gated routine is decided by the *loaded* library, not by the build") describe the old
  behaviour; `doc.md:18` still says "the build version is only a ceiling, so a binary built for 13.4
  can still run on 13.3 and take the legacy arm". `doc.md:52-60` mentions the cfg for
  `dynamic-linking` only and would have the reader believe the default mode always probes.
  Concrete consequences:
  1. the measured capability the whole X-route design was justified by (a ≤13.3/12.6 build serving
     the 13.4 entries from the loaded library) is gone in the default mode, undeclared in the plan;
  2. the crate's own documented command `CUDARC_CUDA_VERSION=12060 cargo test -p rstsr-cuda --lib`
     (`lib.rs:131-136`) on this 13.4 machine now fails `hermitian_complex_is_factored_through_the_generic_entry`
     (`sytrf.rs:292`) and `the_symmetric_and_hermitian_forms_are_solved_apart` (`sysv.rs:213`) with
     `UnImplemented` (their only guard is `registry::is_available()`, not the probe), where before
     `0735ccd4` they passed by probing the loaded 13.4 library. No gate runs the device suites
     under a version pin, so this is green in `gates-run.log` and red for a user.
  3. side note: in `dynamic-linking` mode `linked::address` (`x_symbol.rs:272-290`) returns a
     build-time address unconditionally, so the probe cannot fail there; `doc.md:18`'s "can still
     run on 13.3 and take the legacy arm" is false in that mode (the process fails at load/bind,
     which is that mode's declared contract elsewhere).
- why wrong / impact: after `0735ccd4` the code and the plan/docs disagree about the central design
  decision of the X route. If the floor is the intended policy, it must be recorded (D18, the
  GRILL-R10 "what landed" record, the two module docs, `doc.md`) and the tests that assume the
  loaded library must skip under a below-13.4 build; if D18 still holds, the short-circuit is
  redundant for the R-10 fix (the `dynamic-linking`-below-13.4 `Err(())` in `resolve` already
  refuses) and should be dropped. Either way the current state misleads the next reader and hides
  a real configuration change.
- fix: drop `!cfg!(cusolver_x_symbols) ||` at `x_symbol.rs:122,133` (keeping
  `gate() == Gate::Legacy`), which restores D18 with no effect on the R-10 link fix; **or** update
  D18 / GRILL-R10 / `x_symbol.rs:3-11` / `route.rs:4-8` / `doc.md:18,52-60` to state the build
  floor, and guard the Hermitian tests on the probe.
- verify: `CUDARC_CUDA_VERSION=12060 cargo test -p rstsr-cuda --lib` on this machine (13.4 loadable):
  red at HEAD, green with the first fix; and `cargo build -p rstsr-cuda --features
  dynamic-linking,cuda-12060` stays green (the lead's `check_cuda_dyn13040`/`check_cuda_12060` are
  `cargo check`, which cannot see a link failure — the R-10 fix itself is only proven by reading
  the now-gated extern block).

## Prior findings re-evaluated

| ID | r1 sev | verdict | evidence at HEAD (b5680199) |
|---|---|---|---|
| R-4 | medium | **FIXED_CORRECT** | `util_eig.rs:32-43` now uses the compact extent `(n-1)*ldv+n` and asserts `n == 0 \|\| ldv >= n`; the four CPU bridges pass exactly `operand_slice_mut(v, n, n, ldvl)`'s extent (`utility::operand_slice_mut` = `(rows-1)*lda+cols`), and the new fixture `util_eig.rs:122-129` (11-element slice, n=3, ldv=4) is correct. `ldv < n` cannot reach the function on a valid path (`testify_ld` floor, and the LAPACK/LAPACKE drivers return info≠0 before the unpack; `jobx='N'` never calls it). No `n*ldv` left anywhere. |
| R-10 | medium | **FIXED_INCOMPLETE** | The build half is fixed: `mod linked` and `linked::address` are `#[cfg(all(feature="dynamic-linking", cusolver_x_symbols))]`, and `resolve` returns `Err(())` for `dynamic-linking` below 13.4, so a ≤13.3 `dynamic-linking` build no longer references the 13.4 symbols. The replacement contract half is not: the new unconditional `!cfg!(cusolver_x_symbols)` short-circuit changes the default-mode policy and contradicts D18 / GRILL-R10 / `x_symbol.rs:3-11` / `route.rs:4-8` / `doc.md:18` — **A4**, incl. the `CUDARC_CUDA_VERSION=12060` lib-test command now failing on a 13.4 machine. |
| R-16 | low | **FIXED_CORRECT** | `x_symbol.rs:121-137`: per-symbol `OnceLock<bool>` for both probes, gate/cfg checked before the cache (so `forced_gate(Gate::Generic)` still works), entries cached at `:140-166` (`indefinite_entry`, `hermitian_solve_entry`). `resolve` is now only called from inside `OnceLock::get_or_init` or a cached-entry miss; first call resolves ≤3 symbols once per process, later calls are a relaxed load. No per-call `dlsym`/`dlopen` left (`git diff 0735ccd4^..0735ccd4` adds the caches). |
| R-17 | low | **FIXED_CORRECT** | `sytrf.rs:200-206` checks `lda >= n` and says "Fortran argument 4" — LAPACK `?sytrf( UPLO, N, A, LDA, …)` has LDA as argument 4, matching the CPU thunk's `-4`; `orgqr.rs:198-205` now has "the CPU thunk reports `-6`; the message follows the routine" (LAPACKE C-numbering vs LAPACK's LDA = argument 5), which is accurate; `xgeqrf.rs` module doc no longer claims no typed twin exists; `sysv.rs:90-93` and `sytrf.rs:233-236` now say "64-bit signed pivots (negative for a 2x2 block)". Also `gesv.rs:54-56` reads "Fortran argument 4"/"argument 7" (`?gesv(N, NRHS, A, LDA, IPIV, B, LDB, INFO)` ⇒ LDA=4, LDB=7), matching the CPU's `-4`/`-7`. |
| R-20 | low | **FIXED_CORRECT** | `x_routine.rs:108-111` has one `SAFETY:` before the `bufferSize` call; the duplicate is gone. (A similar "pointers are read for alignment only" phrase survives in the `geqrf_workspace` call-site comment vs its safety doc "the query does not read `a`" — cosmetic, no behaviour.) |
| R-21 | low | **FIXED_CORRECT** | `xgesvd.rs:355-357` is a single `let (u_ptr, vt_ptr) = (...)` with no duplicated `match` arm. The wide-arm skip is documented at `xgesvd.rs:335-339` and `linalg/doc.md:316-319` declares the wide-operand deviation. |
| R-22 | low | **FIXED_INCOMPLETE** | `gesv` is fully fixed: both checks at `gesv.rs:54-56` before anything, `A` then `B` write-back (`:107-111`), zero-`nrhs` still writes `A` back (`:113-116`, tested in `gesv.rs:230`). `sysv` got the `lda` check (`sysv.rs:117`) and the `A`-then-`B` order (`:162-164`), but `B`'s layout is still validated only by `pack_r2c` at `:128`, **after** `factorize` has been enqueued at `:121`; in the column-major arm the caller's `A` is factored before the error returns, where the CPU thunk returns `info = -8` with both outputs untouched. The new comment `sysv.rs:113-114` ("B's is the builder's `testify_ld`") is also inaccurate: the builder calls `testify_ld` on `A` only (`linalg/lapack_solve/sysv.rs:98`); `B` is checked in `pack_r2c`. Fixable without a seam change (call `b.view().testify_ld(order, "B")?` before `factorize` when `nrhs > 0`). |
| R-23 | low | **FIXED_CORRECT** | Every generic arm now narrows then writes through: `xgetrf.rs:210-212`, `sytrf.rs:233-236`, `sysv.rs:89-93`, `gesv.rs:144-146`. The seam doc (`ipiv`/`info` written on the device) now matches the code; no `*ipiv = ...` rebind left in the generic arms. |
| R-24 | low | **FIXED_CORRECT** | `route.rs:23-38`: an unknown `RSTSR_CUDA_GATE` value prints `rstsr-cuda: unknown RSTSR_CUDA_GATE=…; using auto` once (the `OnceLock` in `gate()` caches it) and returns `Auto`; both routes are tested (`route.rs:72-93`). The two-arm test (`sysv.rs:231`) skips *loudly* when `!xsytrf_available()` (`:235-238`) instead of comparing legacy with itself, and the pinned-`Legacy` Hermitian refusal is asserted (`:243-245`). The arm-selection marker the round-1 note suggested is not needed given the pin + guard. |
| R-25 | low | **FIXED_CORRECT** | `x_routine.rs:44-62`: the host side is `PinnedBuffer<u64>` of `host_bytes.max(1).div_ceil(8)` words (over-allocated to the next word, zeroed, `cuMemHostAlloc`ed, word-aligned by type, freed by `PinnedBuffer::drop`); `xgesvd.rs:22-23` and `doc.md:62-67` state the `Xgesvd` host-blocking behaviour. The contract asked for is met. The fix's own test is unsound (**A1**) and its per-call cost is a new regression (**A2**) — both new findings, not R-25 failures. |
| R-26 | low | **FIXED_CORRECT** | All five row-major arms query with null and the tight scratch's leading dimensions: `xgetrf.rs:200-208`, `xpotrf.rs:138-144`, `xgeqrf.rs:180-187`, `xsyevd.rs:125-133`, `xgesvd.rs:355-364` (`a_query`/`u_query`/`vt_query` all null under row-major); `Xgetrs` takes no workspace (`xgetrs.rs:7-10`), and `Xsytrs`/`Xhetrs` query with the pointers the call uses. The policy is documented at `doc.md:62-67` and exercised by the entry suites. Its regression test is weaker than the doc claims (**A3**): the `gesvd` U/VT case and the destroyed `params` (**A1**) are not real evidence — test gap, no demonstrated wrong result. |

## New findings

| ID | title | category | severity | confidence |
|---|---|---|---|---|
| A1 | The X-workspace query test passes a destroyed `Params` handle (use-after-free) — `x_routine.rs:333` | tests / soundness | medium | confirmed (read) |
| A2 | Pinned host workspace is allocated and freed per X call (~390 µs/call measured; ~0.78 ms per `sysv` slice), even for `host_bytes == 0` — `x_routine.rs:53-61` | performance | medium | likely (microbenchmark) |
| A3 | The pointer-independence test cannot see the `gesvd` query policy it justifies (`sizes_gesvd` always `jobu='N'`, null U/VT) — `x_routine.rs:283-318, 327-381` | tests | low | confirmed (read) |
| A4 | The `!cfg!(cusolver_x_symbols)` short-circuit makes the build constant a floor in the default mode, reversing D18; docs and the documented `CUDARC_CUDA_VERSION=12060` lib-test command now disagree with the code | spec / docs / build | medium | confirmed (read) |

## Checked, no finding

- **R-4 extent algebra**: `operand_slice_mut(rows, cols, lda)` = `(rows-1)*lda+cols`; all four CPU
  eig bridges (`lapack/eig/geev.rs:280,283`, `lapack/eig/ggev.rs:324,327`, and the LAPACKE twins)
  pass that exact extent, so the new `assert!(v_real.len() >= len)` / `out.len() >= len` can only
  fire on an actually-too-short slice. `ldv >= n` holds on every reachable path.
- **R-16/R-10 resolution**: `resolve` now runs only under `OnceLock::get_or_init` or as a
  first-miss path; the gate pin (`forced_gate`) short-circuits before the cache, so a pinned
  `Legacy` is honoured in tests. Symbols are resolved by name from the loaded library in the
  default mode (`x_symbol.rs:301-311`) or through the cfg-gated direct declarations
  (`:313-321`); the three `resolve` cfg arms are mutually exclusive.
- **R-17 argument indices**: verified against the CPU thunks (`gesv -4/-7`, `sysv -5/-8`,
  `sytrf -4`, `potrf -4`, `geqrf -5`, `orgqr -6`) and against LAPACK signatures
  (`?gesv` LDA=4/LDB=7, `?sysv` LDA=5/LDB=8, `?sytrf` LDA=4, `?orgqr` LDA=5); LAPACKE's C-API
  numbering (+1 for `matrix_layout`) explains `orgqr`'s `-6` and `potrf`/`sytrf`'s `-5` where the
  device messages use LAPACK's Fortran numbers. The reference LAPACKE sources confirm the C codes.
- **R-20/R-21**: single `SAFETY:` at `x_routine.rs:108-111`; single `(u_ptr, vt_ptr)` at
  `xgesvd.rs:355-357`; the wide arm's early return documented.
- **R-23 pivot writes**: `assign_f(&narrowed)` in all four generic arms; `i64` stays internal,
  `i32` at the seam (D19).
- **R-24 warn/skip**: unknown gate warns and falls back to `Auto`; the two-arm test skips loudly
  when the loaded library has no `Xsytrf` and asserts the pinned-`Legacy` Hermitian refusal.
- **`Params` lifetime in production code**: at every non-test site the guard is a local bound
  before the query and live until after the call (`xgetrf.rs:120,197`, `xgetrs.rs:47`,
  `xhetrs.rs:44`, `xpotrf.rs:138`, `xsyevd.rs:129`, `xgeqrf.rs:180`, `xgesvd.rs:363`,
  `x_routine.rs:108`); only the test is wrong (A1).
- **Workspace sizing/pointer arithmetic**: `device_bytes`/`host_bytes` passed to the library are
  the queried values, not the `max(1)` allocation lengths, so a zero-length workspace is passed
  as 0 with a non-null backing pointer — the API contract (sizes are outputs of the query, not
  allocation lengths) is respected; the device side of `XWorkspace` is the byte buffer the previous
  code used (`CudaBuffer<u8>` under the stream pool, stream-ordered free), unchanged by the fix.
- **Workspace/`Params` lifetime vs the call**: all X sites drop the workspace and the params after
  the synchronous FFI return. The library's host workspace is documented/observed as host-blocking
  (`xgesvd.rs:22-23`), and the previous code had the same object lifetimes, so the fix introduces
  no new lifetime race. The event in `PinnedBuffer` is never recorded, so its `Drop` synchronize is
  a no-op — same as the old `Vec` for the DMA question (no regression).
- **`x_symbol.rs` pointer plumbing**: `transmute_copy::<*const c_void, T>` is only used for
  fn-pointer types on the same target (size/align equal; `debug_assert` present), the address comes
  from the same declarations, and `address` returns `None` for any other symbol name.
- **Route/flag/scalar mapping**: `flags::uplo/trans/jobz/itype` reject the values cuSOLVER does not
  have (`InvalidValue`, tested); `scalar::*` FFI atoms and `CUDA_DATA_TYPE`/`W_S`/`COMPUTE`
  constants are the expected cudarc enums for the four dtypes (read; unchanged by the fix
  commits).
- **`Xgesvd` wide arm**: recursion terminates (`n, m` swap makes the recursive call non-wide), the
  relayed `U`/`VT` are conjugate-transposed correctly (`A = (VT')^H S (U')^H`), the caller's `a` is
  untouched, and the arm is declared in `linalg/doc.md`. (Its extra workspace allocation is
  covered by A2.)
- **Build cfg matrix** (`build.rs`, read at HEAD): version precedence env → `cuda-XXXXX` features
  (highest) → `docs` (12.6) → `nvcc`, matching cudarc's precedence; `cusolver_x_symbols` is set for
  ≥13.4 only and is the only new cfg; the lead's gate has `check_cuda_12060` and
  `check_cuda_dyn13040` green. The remaining issue with this matrix is A4, not a mismatch of the
  cfg with cudarc's declarations (the local declarations are not cudarc's).
- **Statement-parity table** (`tests/entry_develop/test_statement_parity.rs`): the `sysv` pair's
  exception declares the removed `ldb`/`testify_ld` CPU lines (reason: seam takes the tensors) and
  the `gesv` pair declares the removed `lda`/`ldb` lines, so the *removal* of the CPU's host
  checks is declared. The R-22 residual is not the removal but the replacement's position: for
  `sysv` the check happens inside `pack_r2c` after `factorize` is enqueued, and the new comment
  at `sysv.rs:113-114` misplaces it in the builder.
- **Gate state**: `lead/gates-run.log` — all steps rc=0 except `check_facade_nodefault` (rc=101);
  the lib tests (`cuda_lib`) and all three device suites ran; nothing in this report contradicts
  that, A1 is a live-but-lucky test and A4 describes configurations the gate does not build/run.

## Not covered

- No cargo build/test was run by me; the R-10 `dynamic-linking` link fix and the `12060` test
  consequence in A4 are static deductions that the lead should confirm with one `cargo build` (or
  the test command) since a `cargo check` cannot see a link failure.
- The A2 numbers are a driver-API microbenchmark on this machine; the end-to-end per-slice cost was
  not measured.
- Files outside my round-1 assignment (e.g. R-11's `getri` identity, the entry-tier files) were not
  re-reviewed beyond what is listed above.

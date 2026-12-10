# Round-2 fix pass — the high fix-confidence findings

Owner ruling: fix **all findings whose fix-confidence is high** in `FINAL-AGGREGATE.md`
(16 of 23); the medium-confidence items and the two record-only notes stay deferred.

| item | value |
|---|---|
| repo / tree | `/scratch/rstsr_pack/rstsr`, branch `261210/cuda-linalg-rest-review2` off `b5680199` |
| state | **committed as `a8692a25`** on the branch (22 files, +545 / −129); owner review and push remain |
| verification | every gate below green on the review environment (RTX 5070, toolkit 13.4, loaded cuSOLVER 13.2, nightly, `RSTSR_DEV=1`, device tests `--test-threads=1`) |
| record | this file; `FINAL-AGGREGATE.md` corrected where the pass found a review error (R2-18 withdrawn) |

## Status

| ID | status | change | verification |
|---|---|---|---|
| `R2-01` | fixed | `gesv_work`'s `ldb` minimum is now LAPACK's rule per storage order (`ColMajor => n`, `RowMajor => nrhs`), replacing the hoisted `ldb >= nrhs`; comment states why. Regression test `a_wide_right_hand_side_solves_in_both_storage_orders` (f-order `2x3` `b`, `nrhs = 3 > n = 2`, both orders). | test passes in `--lib`; statement-parity row green |
| `R2-02` | fixed | `x_symbol::{indefinite,hermitian_solve}_available` no longer short-circuits on `cfg!(cusolver_x_symbols)`: default mode asks the loaded library; `dynamic-linking` direct-links and the build feature decides (the `cfg`-off + direct-link arm resolves to `Err(())`). Module docs state the contract. | `CUDARC_CUDA_VERSION=12060 ... --lib`: **215 passed / 0 failed** (HEAD: 212 / **2 failed**: `sysv::tests::the_symmetric_and_hermitian_forms_are_solved_apart`, `sytrf::tests::hermitian_complex_is_factored_through_the_generic_entry`); `dynamic-linking,cuda-12060` check rc=0 |
| `R2-03` | fixed | the `Params` guard is held for the call (`let params = Params::new_f().unwrap(); let params = params.cu();`) instead of dropping `DnParams` behind the raw pointer; fixes the use-after-free in `workspace_query_is_pointer_independent`. | test green in `--lib` |
| `R2-05` | fixed | the `NAME_ONLY` row is a real function-set ratchet: `REF_IMPL_FNS` is the exact device public set (20 functions), each must have a CPU namesake unless declared in `NAME_ONLY_DEVICE_ONLY` (3 rows, with reasons), and any function outside the list fails; `ABSENT_FUNCTIONS`' comment corrected. | statement-parity test green; deleting/renaming a twin now fails |
| `R2-07` | fixed | the `sysv` builder validates `b` with `testify_ld` when `nrhs > 0`, before `driver_sysv` (CPU-builder parity: an illegal `b` cannot destroy `a` first); the driver comment now says the builder did it; parity exception rows updated. | statement-parity + `entry_linalg_cuda` green |
| `R2-08` | fixed | new `reduce_complex_split_covers_both_combine_templates`: `[1024,2048]` axis 1 = 32 lanes, split 4 (thread combine) and `[131072,8]` axis 0 = 1 lane, split 512 (warp combine), c64 `sum`/`l2_norm`/`var` plus c32 `sum` against CPU; the two stale comments and the docstring corrected (the old shapes never pass `choose_split`'s gate). | `entry_develop`: 264 passed (was 263) |
| `R2-09` | fixed | `empty_systems_take_the_early_returns` extended across the entries under both device orders: empty `[2,0]` batch, `[2,3]` batch of `0x0` slices, `[3,3,0]`-style empty RHS for the solve entries, 2-D zero shapes; shapes, `det`/`slogdet` identities, `matrix_rank` zeros and a clean poison record; docstring rewritten. | `entry_develop` green (module: 26 / 26) |
| `R2-10` | fixed | stale "a singular slice fails / is refused" prose in `matrix_power`, `det`, `slogdet` and `linalg/doc.md` replaced by the tier's policy: NaN-filled slice + first failure in the stream's poison slot by default, `linalg_check_info` raises; the in-place caveat is scoped to the raising path. | doc read-through; `check` + clippy green |
| `R2-11` | fixed | "uploaded identity" corrected everywhere: `getri` builds the `n x n` identity on the device with `eye_f` (`solve/getri.rs:29-34`, no upload) and writes back with `relayout2d`; three `linalg/doc.md` sites. | code read (`eye_f`/`relayout2d` at the cited lines) |
| `R2-12` | fixed (docs only) | `Xgesvd`'s host workspace: used during the host phase before the return, so it may be freed afterwards; the call does **not** wait for the device work (it returns with `cudaErrorNotReady`), so a nonzero queried host size is not a host wait. `cusolver_wrap/doc.md`, `svd/xgesvd.rs`, cuda-linalg SKILL updated. No stream-sync guard added (the measured premise does not need one). | measured in the review (`probe-entry/xgesvd_host_ws.cu`) |
| `R2-13` | fixed | cuda-linalg SKILL §5: the `InfoSlot` sample passes `InfoRule::AnyNonzero`, both rules and the `?getrf`/`?sytrf` data case, the selection sites (`getrf`'s `run_with_rule` / `run_with_info`, `sytrf`'s slot), the report-entry set and the no-info list (with `lu_solve`). | read against `info.rs`, `poison.rs`, `lu_solve` (`trsm`, no info) |
| `R2-14` | fixed | `xpotrf` prose: the generic `cusolverDnXpotrf` is the preferred route, the typed `cusolverDn<t>potrf` entries exist but no typed route is wired (the entry is ungated); parity SKILL §4 uses the live `xsytrf`/`sytrf` generic-vs-legacy pair. Extra: the cuda-linalg SKILL §2 `potrf` substitution row named a nonexistent file; rewritten to `xpotrf.rs`/`cusolverDnXpotrf`. See the corrections below. | code read (`xpotrf.rs`, `xsytrf.rs`, `sytrf.rs`) |
| `R2-15` | fixed | ADR-0013 §5: route order stated, and the contract corrected — default (non-`dynamic-linking`) mode decides availability at run time from the loaded library's symbols (the build feature only selects the cudarc bindings; neither a ceiling nor a floor), `dynamic-linking` direct-links and the build decides. Extra: `cusolver_wrap/doc.md`'s `x_symbol` row still said "only a ceiling"; aligned. | read against `x_symbol.rs`/`route.rs`; `12060` run |
| `R2-16` | fixed | tier3 workflow count "215 tests at this revision (a snapshot; the count grows)"; `rules/testing.md` entry set `entry_row_cuda`, `entry_linalg_cuda`, `entry_develop`, `tests_issues` at both sites (:104 and :153); parity SKILL §7 heading + `"gesdd"` story; `test_path_parity.rs` reasons. Extra: ADR §4 said `"gesdd"` raises `InvalidValue`; the code raises `UnImplemented` (`ref_impl_blas.rs:706`), corrected. | read against code; lib count matches the workflow line |
| `R2-17` | fixed | matmul candidate table: `f64 -> f64 / EmulatedFixedPoint` is `cuBLAS, cublasEx` (match arm `Chain::new(&[Cublas, CublasEx])`), prose "that row has neither the tiled nor the naive kernel". | read against `plan`/match arm |
| `R2-18` | **withdrawn** | no change: the `build.rs` tests *do* run — `lib.rs:263-267` has `#[cfg(test)] #[path = "../build.rs"] mod build_script`, so `cargo test -p rstsr-cuda --lib build_script` runs `cudarc_spelling_parses`, `other_spellings_are_refused`, `cutensor_bindings_track_the_cudarc_pin` (3 passed). `F3` missed the include. |

## Review-record corrections found by the fix pass

- **`R2-18` withdrawn** (review error): the guard is not inert. Evidence above; the
  `FINAL-AGGREGATE.md` rows that call it inert are annotated.
- **`R2-14` sub-claims wrong**: `driver_impl/cusolver/solve/potrf.rs` does not exist at HEAD
  (removed in `e69235ee`; the route file was renamed `xpotrf.rs` in `2771b0ba`), cudarc *does*
  declare `cusolverDnD/S/C/Zpotrf`, and no typed route is wired. The fix describes the live
  generic route instead of claiming a typed fallback or "no typed twin exists".
- **`R2-08` labels swapped**: the real `combine_geometry` gives the **warp** combine to
  `[131072,8]` (`n_out <= 8 && split > 32`) and the **thread** combine to `[1024,2048]`
  (`n_out = 1024 > 8`); the review report had them the other way round. The added test and
  comments use the code's mapping.
- **`R2-16` count and site**: the worktree count is **215** (`214` at HEAD + the new `R2-01`
  regression test), not `214`; the same entry-set omission also sits in the `testing.md` tier
  matrix (:153-154) and was fixed there too.
- Other stale claims found while editing and fixed as part of the same class (not separate
  findings): the cuda-linalg SKILL §2 `potrf` substitution row (`potrf.rs`/typed `T::potrf`);
  `cusolver_wrap/doc.md`'s "build version is only a ceiling" row; ADR §4's `"gesdd"` error kind.
- The `R2-12` measurement stands: no host-wait guard is warranted, doc-only fix.

## Deferred (untouched, as ruled)

| ID | why deferred |
|---|---|
| `R2-04` | fix-confidence medium — cuBLAS emulation strategy is a spec decision (which driver/chain serves `EmulatedFixedPoint`); needs an owner ruling |
| `R2-06` | fix-confidence medium — ~384 µs pinned-workspace allocation per X call at the new entries' per-call setup (~630 µs total); a pool/cache change needs a perf design (measured; memory note `cusolver-xroutine-workspace-cost-and-async`). The 2026-12-10 follow-up probe (below) makes the cheap half trivial: the host size is 0 for every non-SVD routine |
| `R2-19` | fix-confidence medium — fixed-point guard test currently asserts the wrong layer |
| `R2-20` | fix-confidence medium — dtype bounds / complex-accumulator UX hole |
| `R2-21` | fix-confidence medium — `gesvd` query test tolerance is shape-dependent |
| `R2-22` | record-only — PR text should name the `cublasEx` emulation row |
| `R2-23` | record-only — PR body still says 180 tests / misses the new entries |

## Gates (this worktree)

| check | command | result |
|---|---|---|
| format | `cargo fmt --all -- --check` | clean |
| host `--lib` | `cargo test -p rstsr-cuda --lib` | **215 passed / 0 failed** (the workflow's "no device required" line now matches) |
| device `--lib` | `CUDARC_CUDA_VERSION=13040 RSTSR_DEV=1 cargo test -p rstsr-cuda --lib -- --test-threads=1` | **215 / 0** |
| version-floor evidence | `CUDARC_CUDA_VERSION=12060 RSTSR_DEV=1 cargo test -p rstsr-cuda --lib -- --test-threads=1` | **215 / 0** (HEAD: 212 / 2) |
| entry_develop | `... --test entry_develop -- --test-threads=1` | **264 / 0** (HEAD: 263) |
| entry_linalg_cuda | `... --test entry_linalg_cuda -- --test-threads=1` | **206 / 0** |
| entry_row_cuda | `... --test entry_row_cuda -- --test-threads=1` | **249 / 0** |
| version-feature probe | `cargo check -p rstsr-cuda --features cuda-12060` | rc=0 |
| direct-link arm | `cargo check -p rstsr-cuda --features dynamic-linking,cuda-13040` | rc=0 |
| `cfg`-off + direct-link arm | `cargo check -p rstsr-cuda --features dynamic-linking,cuda-12060` | rc=0 |
| CI clippy line | `CUDARC_CUDA_VERSION=12060 cargo clippy -p rstsr-cuda --all-targets --features "alloc_trace,cutensor,docs,faer,launch_trace" -- -D warnings` | rc=0 |

## Files changed (rstsr worktree)

Code: `cusolver_wrap/{x_symbol,x_routine}.rs`, `driver_impl/cusolver/solve/{gesv,sysv,xpotrf}.rs`,
`driver_impl/cusolver/svd/xgesvd.rs`, `linalg/lapack_solve/sysv.rs`,
`linalg/func_impl/{det,slogdet,matrix_power}.rs`, `matmul/drivers/mod.rs`.
Tests: `tests/entry_develop/{test_statement_parity,test_reduce_complex,test_linalg_entries,test_path_parity}.rs`.
Docs/corpus: `linalg/doc.md`, `cusolver_wrap/doc.md`, cuda-linalg and driver-parity SKILLs,
ADR-0013, `rules/testing.md`, `.github/workflows/tier3-cuda.yml`.

## `R2-06` follow-up measurement (2026-12-10)

Probe `review/probe-entry/xws_host_size.cu` (CUDA 13.4 `nvcc`, libcusolver
12.3.4.7, RTX 5070; build `nvcc -O2 -ccbin /usr/bin/g++ xws_host_size.cu -o
xws_host_size -lcusolver -lcudart`):

| queried workspace | n=5 | n=300 | n=1000 |
|---|---|---|---|
| `Xpotrf` | dev 160 / host **0** | dev 544 / host **0** | dev 4224 / host **0** |
| `Xgetrf` | dev 672 / host **0** | dev 6816 / host **0** | dev 12448 / host **0** |
| `Xsyevd` | dev 1200 / host **0** | dev 2.18 MB / host **0** | dev 24 MB / host **0** |
| `Xgeqrf` | dev 31 KB / host **0** | dev 1.57 MB / host **0** | dev 4.10 MB / host **0** |
| `Xsytrf` | dev 724 / host **0** | dev 155 KB / host **0** | — |
| `Xgesvd` | dev 17 KB / host **4 KB** (5x2) | dev 1.59 MB / host **610 KB** (300x150) | — |

A `NULL` host pointer with host size 0 is accepted for `Xpotrf`, `Xgetrf`,
`Xsyevd` and `Xgeqrf` (the device workspace passed at the queried size,
`status=0`/`info=0`); `Xsytrf`'s host size is 0 too but the NULL-host call was
not exercised. So the pinned host allocation is pure waste for every X routine
except `Xgesvd`. Cost split (same probe, warm): `cudaHostAlloc(8)` 276-667 µs
vs `cudaMalloc(1 KiB)` 1.3-3.0 µs — the 384 µs `XWorkspace` figure is almost
entirely the pin.

Cheap half for a follow-up commit: in `XWorkspace::new_f`, when `host_bytes ==
0` pass a null host pointer and skip the pin (the device buffer stays
per-call — the library may still be using it after return, unlike the host
one). That should remove most of the ~630 µs from `det`/`slogdet`/`inv`/
`cholesky`/`eigh`/`qr`; only `Xgesvd` needs the grow-only pinned scratch
design. Do not pass `NULL` for a nonzero host size.

## `R2-04` follow-up measurement (2026-12-10)

Probe `review/probe-entry/probe_emu_strategy.cu` (512x512 host-FP64 reference for
accuracy, 2048^3 for speed; RTX 5070, CUDA 13.4, libcublas 13.x; build
`nvcc -O2 -ccbin /usr/bin/g++ probe_emu_strategy.cu -o probe_emu_strategy
-lcublas -lcudart`):

| route | strategy | max rel error vs exact | 2048^3 speed |
|---|---|---|---|
| classic math mode | DEFAULT (handle default) | 4.53e-12 | 5.04 ms / 3.41 TF/s |
| classic math mode | PERFORMANT | 4.53e-12 | 5.06 ms / 3.40 TF/s |
| classic math mode | EAGER | 1.50e-11 | 5.21 ms / 3.30 TF/s |
| `cublasGemmEx` compute type | DEFAULT | 4.53e-12 | 5.55 ms / 3.10 TF/s |
| `cublasGemmEx` compute type | PERFORMANT | 4.53e-12 | 5.83 ms / 2.95 TF/s |
| `cublasGemmEx` compute type | EAGER | 1.50e-11 | 5.54 ms / 3.10 TF/s |

A fresh handle reports strategy DEFAULT (0). On this GPU **both routes emulate
under every strategy** (native FP64 GEMM measured ~0.34 TF/s in the review; these
are ~3 TF/s, and the >1e-12 error is not FP64 rounding), so `R2-04`'s silent
native fallback is not reproducible here — but nothing in the crate enforces the
promise on another GPU or under a different `performance` hint. EAGER costs no
measurable speed (differences are within run-to-run noise) and changes the
arithmetic to the always-emulate path (1.5e-11); the 1e-9 acceptance tolerance
still passes.

Recommendation: pin EAGER around the emulated call on both routes (save
`cublasGetEmulationStrategy`, set EAGER, call, restore, next to the math-mode
handling and under the same handle lock, `cfg`-gated like `cublas_fixedpoint_math`),
then the `R2-19` guard can assert "not native" with a two-sided accuracy band on a
fixed shape. The remaining part is the owner's ruling on the mode's contract
(guarantee emulation vs. request it) and on documenting the changed arithmetic.

## Follow-up pass (2026-12-10): the deferred medium items

The owner deferred the two matrix-mode findings (`R2-04`, `R2-19`) to a next task and asked for
the rest. This pass implements `R2-06` stage 1, `R2-21` and `R2-20(a)`, committed as `e117a855`
on `261210/cuda-linalg-rest-review2` (on top of the fix-pass `a8692a25`).

### `R2-06` stage 1 — zero-byte host workspace skips the pin

`XWorkspace::new_f` now allocates the pinned host buffer only when the query asks for one;
`host_ptr_mut()` returns null at `host_bytes == 0`, and the device buffer stays per-call (the
library may still use it after return). Unit test `host_workspace_is_skipped_at_zero_bytes`; every
X entry path is exercised by the suites below. The `sizes_gesvd` host workspace is the only
nonzero one among the measured routines, so a pin remains there.

Measured with `review/probe-entry/src/bin/probe_percall.rs` (5x5 fixtures, release, 300 runs;
"before" from the round-2 review, "after" from this working tree):

| cell | before | after |
|---|---|---|
| `det_f` | 628 us | ~50 us |
| `slogdet_f` | 633 us | ~55 us |
| `inv_f` | 723 us | ~80 us |
| `cholesky_f` | 637 us | ~25 us |
| stacked `det` (200 slices) | 624 us/slice | ~45 us/slice |
| `sum_f` (no workspace) | 17 us | 12 us |
| `svd_f` 128x128 | 7.8 ms | 7.9 ms |
| `svd_f` 96x128 (wide) | 3.5 ms | 3.5 ms |

SVD is unchanged because its ~380 us pin is under 10% of the call: `R2-06` stage 2 (grow-only
pinned scratch for the Xgesvd path) stays backlog by measurement, not by omission.

### `R2-21` — gesvd query test covers U/VT-bearing jobs

`sizes_gesvd` now takes `jobu`/`jobvt` and U/VT pointers/lds; the test compares null-vs-live
operand pointers for `'S','S'` and `'A','A'` on the 6x4 fixture and asserts the device workspace is
nonzero. `cusolver_wrap/doc.md` names the covered jobs.

### `R2-20(a)` — complex element into a real accumulator is rejected up front

`reduce_ops.rs::check_dtype_accumulator` rejects the pair in `sum`/`prod`/`mean`/`var`/`std` with
`UnImplemented` before kernel compilation (the CPU has no `DTypeCastAPI` for it either, so the same
call is a compile error there). Regression test `reduce_dtype_accumulator_mixing_is_diagnosed`
covers all five rows plus a real-to-real control. `R2-20(b)` (real element into a complex
accumulator) is declared a CUDA narrowing in the `reduce_ops.rs` module docs: the fold emits a
C-style cast and `rstsr_complex` has no scalar constructor, so lifting `TOut: CudaReal` alone would
not compile a kernel.

### Gates (working tree, 2026-12-10)

| gate | result |
|---|---|
| `cargo fmt --all -- --check` | clean |
| `cargo test -p rstsr-cuda --lib` (host) | 216 passed |
| `RSTSR_DEV=1 CUDARC_CUDA_VERSION=13040 cargo test -p rstsr-cuda --lib -- --test-threads=1` | 216 passed |
| `RSTSR_DEV=1 CUDARC_CUDA_VERSION=12060 ... --lib` | 216 passed |
| `RSTSR_DEV=1 CUDARC_CUDA_VERSION=13040 ... --test entry_develop` | 265 passed |
| `... --test entry_linalg_cuda` | 206 passed |
| `... --test entry_row_cuda` | 249 passed |
| `cargo check -p rstsr-cuda --features cuda-12060` / `dynamic-linking,cuda-13040` / `dynamic-linking,cuda-12060` | rc=0 |
| `CUDARC_CUDA_VERSION=12060 cargo clippy -p rstsr-cuda --all-targets --features "alloc_trace,cutensor,docs,faer,launch_trace" -- -D warnings` | rc=0 |

### Deferred / unchanged

- `R2-04`, `R2-19`: deferred by the owner to the matrix-mode task (the `R2-04` probe and
  recommendation above are the starting point).
- `R2-06` stage 2 (SVD pinned scratch): backlog, see the measurement.
- `R2-20(b)`: documented narrowing, no code.
- `R2-22`, `R2-23`: record-only / PR-time, unchanged.

## Follow-ups for the owner

1. The pass is commit `a8692a25` on `261210/cuda-linalg-rest-review2` (unpushed);
   owner review, then the PR route.
2. `R2-06` (per-call pinned workspace) is the only open performance item; `R2-04` needs a
   product ruling; `R2-22`/`R2-23` are PR-text updates once the commit set is final.

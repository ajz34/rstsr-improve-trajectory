# L2 doc-code report C — `lstsq`, `matrix_rank`, `pinv` doc_draft

Status: **complete; green run**. Worker: `phase3-l2-writer/l2-docode-c`.
Report path: `rstsr-improve-trajectory/2026-12-17-docs-revamp/L2-DOCODE-C.md`.

This report supports the L2 API-doc batch for three families of
`rstsr-linalg-traits`:

- `lstsq` (`LstsqAPI`, `LstsqResult`),
- `matrix_rank` (`MatrixRankAPI`, `MatrixRankRtol`),
- `pinv` (`PinvAPI`, `PinvResult`, `PinvRtol`).

Deliverables are the three doc-twin test files under
`rstsr-linalg-traits/tests/doc_draft/`. Every displayed value in the planned
docstrings that these twins cover is produced and asserted in those tests
(byte-for-byte for printed output; numerically with shape checks for
non-diagonal results). Candidate rustdoc examples were verified separately
against the public prelude (`rstsr::prelude::*`) and removed after the run.

I did **not** modify `rstsr-linalg-traits/tests/doc_draft.rs` (wiring is left to
the integrator), any file under `rstsr-linalg-traits/src/` (including the
writer's `traits_def.rs` and `src/docs/*.md`), `Cargo.toml`, or any other
worker's `doc_draft/*.rs`. No git writes were made in either repository.
`src/traits_def.rs` and several `doc_draft/*.rs` / `src/docs/*.md` files were
created or modified by other workers while I worked; they are not mine.

## 1. Files, commands, results

Deliverables (untracked new files):

| File | Lines | Tests | `println!` | `assert*!` calls |
| --- | --- | --- | --- | --- |
| `rstsr-linalg-traits/tests/doc_draft/lstsq.rs` (`mod doc_lstsq`) | 1162 | 11 | 144 | 263 |
| `rstsr-linalg-traits/tests/doc_draft/matrix_rank.rs` (`mod doc_matrix_rank`) | 597 | 11 | 104 | 136 |
| `rstsr-linalg-traits/tests/doc_draft/pinv.rs` (`mod doc_pinv`) | 771 | 12 | 117 | 196 |
| **total** | **2530** | **34** | **365** | **595** |

`assert*!` counts `assert!`, `assert_eq!`, `assert_ne!` and the local
`assert_allclose!` / `assert_pinv_identities!` macros; several are inside loops.

**Concurrent addition (not mine):** at 01:38:45 another worker extended
`doc_draft/matrix_rank.rs` with an eleventh test,
`doc_matrix_rank_paired_orders_faer` (same shape `[2, 2, 3]` read as two `2x3`
matrices under RowMajor vs three `2x2` matrices under ColMajor), leaving an
unformatted blank line. I ran `rustfmt` on the file and re-ran the suite; the
table, the result line below and §5 are from that refreshed 34-test run
(`/tmp/l2c_final.log`, 01:40). The added test passes and is included in §5.2.

Temporary file (deleted; ignored by `.gitignore` via `tmp*`):

- `rstsr-linalg-traits/tests/tmp_l2c.rs` — wiring target and probe harness.

It was used for, in order:

1. form/behavior exploration (`/tmp/l2c_explore.log`, `/tmp/l2c_probe*.log`);
2. one negative-compile probe for refused forms (`/tmp/l2c_cf.log`, 17 errors;
   `/tmp/l2c_cf2.log`, 25 errors);
3. runtime error-body capture (`/tmp/l2c_errors.log`);
4. the final deliverable runs (`/tmp/l2c_final.log`: 33 tests at 01:32, then
   refreshed to 34 tests at 01:40 after the concurrent `matrix_rank.rs`
   addition);
5. the rustdoc-example verification (8 tests, `/tmp/l2c_examples_run.log`);
6. a follow-up probe (`/tmp/l2c_probe10.log`) for array-tolerance validation on
   zero-size matrix axes, after the writer's docs appeared.

All logs are outside the repo under `/tmp`; the exact bodies needed for the
docstrings are reproduced in this report.

Exact final run command (the last command run against the deliverable files;
re-run at 01:40 after the concurrent `matrix_rank.rs` addition above):

```bash
cd /home/a/rstsr_pack/rstsr && RSTSR_DEV=1 RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --test tmp_l2c --release --features faer -- --test-threads=1 --nocapture
```

Final result line (`/tmp/l2c_final.log`):

```text
test result: ok. 34 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.05s
```

Wiring used in `tests/tmp_l2c.rs` for that run (the file was then deleted):

```rust
#![cfg(feature = "faer")]
#[path = "doc_draft/lstsq.rs"] mod lstsq;
#[path = "doc_draft/matrix_rank.rs"] mod matrix_rank;
#[path = "doc_draft/pinv.rs"] mod pinv;
```

`rustfmt --edition 2021 --check` is clean on all three deliverable files. The
only build-script output is the pre-existing warning
`rstsr-openblas@0.11.0-alpha.1: RSTSR_DEV set but libopenblas was not found in LD_LIBRARY_PATH/DYLD_LIBRARY_PATH/LIBRARY_PATH/REST_EXT_DIR`;
the test target itself has no rustc warnings. Tests ran `--test-threads=1`
(serial CPU BLAS rule); this target does not link a CUDA/HIP device.

### Wiring status (written concurrently by the writer)

While this batch was running, the writer wired the L2 modules into
`rstsr-linalg-traits/tests/doc_draft.rs` (mtime 01:35), created
`src/docs/{lstsq,matrix_rank,pinv}.md` (01:32–01:34), and filled the three
trait-table rows in `src/traits_def.rs` with `include_str!` (01:35). I did not
make or edit any of those files. The wiring now present is:

```rust
#[path = "doc_draft/lstsq.rs"] mod lstsq;              // after `lu_solve`, before `matrix_norm`
#[path = "doc_draft/matrix_rank.rs"] mod matrix_rank;  // after `matrix_power`, before `qr`
#[path = "doc_draft/pinv.rs"] mod pinv;                // after `matrix_rank`, before `qr`
```

I did **not** run the integrated `doc_draft` target: it compiles the other L2
workers' modules and was being edited concurrently. The green evidence for this
batch is the `tmp_l2c` run above (our three modules only, same feature set and
prelude; 34 tests including the concurrently added paired-orders test). §7.1
records what I checked in the in-flight `src/docs` files against the captured
behavior, including several discrepancies worth a look.

## 2. Environment and device coverage

- Repo: `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp`, base commit
  `0ae9b9151f43bfe2543644e4a001514a5026fa98` (HEAD unchanged; only working-tree
  files from other workers and this batch).
- Toolchain: `rustc 1.102.0-nightly (852931e6d 2026-12-01)`,
  `cargo 1.102.0-nightly (39eba940b 2026-11-27)`.
- Host: AMD host `MSI` (pack at `~/rstsr_pack/rstsr`), CPU OpenBLAS; runs on
  2026-12-19 between 01:10 and 01:40 (+08:00).
- Features: `--features faer` on the `rstsr-linalg-traits` dev-dependency graph,
  which is the same feature set under which `tests/doc_draft.rs` is compiled
  (its `#![cfg(feature = "faer")]`). `rstsr::prelude::*` is what all tests and
  example candidates use, so `DeviceFaer`, `DeviceOpenBLAS`, `rt::asarray`,
  `rt::linalg::…`, `RowMajor`, `ColMajor` resolve as a user would see them.
- Devices actually executed:
  - `DeviceFaer` — `matrix_rank`, `pinv` (no `lstsq` implementation);
  - `DeviceOpenBLAS` — `lstsq`, `matrix_rank`, `pinv`.
  - Both `RowMajor` and `ColMajor` default orders were exercised on both
    devices, via `device.set_default_order(...)`; a separate device value is
    used per order so each test is explicit.
- **Not run:** CUDA, HIP, MKL/BLIS/AOCL/KML/Accelerate, and `DeviceCpuSerial`
  (the last only compile-probed: no `lstsq`). Claims about those devices in
  this report are marked *source-derived* and come from reading the device
  implementations / the existing writer docs, not from executing them.
- The pre-existing `RSTSR_DEV` warning did not prevent OpenBLAS LAPACK calls
  from running: `lstsq`, `matrix_rank` (`openblas` tests) and `pinv` return
  finite values and the pinned assertions on exact diagonal outputs pass.
  As in the L1/L2 reports, treat the warning as expected on this host.

## 3. Verified family support and call forms

“Verified” means compiled and run in the deliverable tests or in a logged
probe. “Refused” forms are listed with their diagnostics in §6.

### 3.1 `lstsq` (`LstsqAPI`, `LstsqResult`)

Device support (verified):

| Device | `lstsq` / `lstsq_f` |
| --- | --- |
| `DeviceOpenBLAS` | yes (both orders) |
| `DeviceFaer` | **no** — E0277 `LstsqAPI<_>` not satisfied |
| `DeviceCpuSerial` | **no** — E0277 `LstsqAPI<_>` not satisfied |

Accepted call forms (all run):

```rust
let r = rt::linalg::lstsq((&a, &b));                  // default rcond
let r = rt::linalg::lstsq((&a, &b, 1e-3_f64));        // explicit rcond: T::Real
let r = rt::linalg::lstsq_f((&a, &b));                // fallible, returns Result
```

- `a`: `&TensorAny` (read-only, view, owned) or a mutable/owned `a`
  (`a.view_mut()` / owned `a` by value; see §4).
- `b`: `&TensorAny` or owned `Tensor`; read-only in effect.
- `rcond`: scalar of the input's real type (`f64` for `f64`/`c64`, `f32` for
  `f32`). A bare literal in direct call position infers that type. No `None`,
  no builder, no 4-tuple `(atol, rtol)`, no driver string (all refused, §6.1).
- `LstsqResult<X, Res, Rank, S>` fields: `x: T`, `residuals: T::Real`,
  `rank: usize` tensor, `s: T::Real`; `From`/`Into` with
  `(x, residuals, rank, s)` in both directions (tested).

Returned shapes (verified on non-square `3x2` stacks as well as single
matrices; `B` = batch shape):

| Result | RowMajor (matrix axes last) | ColMajor (matrix axes first) |
| --- | --- | --- |
| matrix RHS `b: (..., M, K)` → `x` | `(B…, N, K)` | `(N, K, B…)` |
| vector RHS `b: (..., M)` → `x` | `(B…, N)` (last axis squeezed) | `(N, B…)` |
| `residuals` (matrix RHS) | `(B…, K)` if `m > n`, else `(B…, 0)` | `(K, B…)` if `m > n`, else `(0, B…)` |
| `residuals` (vector RHS) | `B…` (0-d for a single matrix) if `m > n`, else `(B…, 0)` | `B…` if `m > n`, else `(B…, 0)` |
| `s` | `(B…, min(M, N))` | `(min(M, N), B…)` |
| `rank` | `B…`; single matrix → 0-d `[]` | `B…`; single matrix → 0-d `[]` |

Semantics verified:

- `x` solves the least-squares problem; for `m > n` full rank the residual
  columns are `sum_i (b - a x)[i, j]^2` (verified by recomputation, and the
  printed values for the diagonal cases).
- For `m <= n` the residual is **empty**, shape `[0]` for a single matrix
  (not 0-d); for a wide vector RHS the residual is also `[0]`, while `x` is
  squeezed to `(N,)`.
- For `m > n` vector RHS the residual is **0-d** (`[]`), displayed as a scalar
  (`25`).
- Rank-deficient or rank `< min(m, n)` results: `rank < n` → residual
  components are `NaN` (matrix RHS: `[NaN, NaN]`; vector RHS: `NaN`), and `x`
  keeps `n` entries with the dropped singular directions zero.
- `rcond` semantics: the cutoff is `rcond * s_max` (LAPACK `DGELSD` rule),
  singular values at or below it are dropped. Default `rcond` is effectively
  `max(M, N) * eps`; explicit `0`, `-1`, `1`, `2` are clamped like LAPACK to
  the machine-precision default, giving the same rank (`3`) on the graded
  example; `+inf` is accepted and also behaves like the default here; `NaN` is
  rejected with `InvalidValue` (see §6.2).
- `c64`: `x` is complex; `residuals` and `s` are **real** (`T::Real = f64`);
  `rank` is `usize`. Real-valued RHS with complex `a` and genuinely complex
  `a = diag(2i, 1)`, `b = [4i, 3, 5]` both work; for the latter the residual
  is `25` (checked as `b - a x == [0, 0, 5]`).
- `f32` works for every form tested (full rank, rank deficient, rcond,
  vector RHS); printed values are exact as shown in §5.1.

Observed (not part of the public contract, recorded so docs do not overpromise):

- Ownership/mutation: see §4 (`a` can be consumed/overwritten in place for
  in-order mutable/owned forms, yet a diagonal in-order `a` can be left
  byte-identical because LAPACK skips the reduction).
- Non-diagonal results carry ordinary SVD noise (e.g. tall
  `[[3,0],[4,0],[0,1]]` gives `x = [0.9600000000000002, 5]`,
  residual `1.960000000000001`); doc examples that print exact values should
  use diagonal matrices, as the twins do.

### 3.2 `matrix_rank` (`MatrixRankAPI`, `MatrixRankRtol`)

Device support (verified): `DeviceFaer` and `DeviceOpenBLAS`, both orders.

Accepted call forms (all run on at least one device; the twin tests run the
same matrix of values on both devices):

```rust
let r = rt::linalg::matrix_rank(&a);                 // 1-tuple, default tolerance
let r = rt::linalg::matrix_rank((&a, 1e-8_f64));     // 2-tuple, scalar tolerance
let r = rt::linalg::matrix_rank((&a, &rtol_array));  // per-matrix array tensor
let r = rt::linalg::matrix_rank((&a, ()));           // default, explicit
let r = rt::linalg::matrix_rank((&a, None));         // default, explicit
let r = rt::linalg::matrix_rank((&a, MatrixRankRtol::Float(1e-8_f64)));
let r = rt::linalg::matrix_rank_f(&a);               // fallible
```

- Input forms: `&a`, `a.view()`, `a.to_owned()`, `_f`; a mutable view
  (`a.view_mut()`) is **not** accepted (E0277; no in-place form).
- Tolerance spellings: `()`, `None`, scalar of the input's real type,
  0-d tensor (`rt::from_scalar`) or array tensor by value, and
  `MatrixRankRtol::{None, Float(Array)}`. Not accepted: `Some(scalar)`,
  scalar or tensor by reference, tensor view, 3-tuple `(a, atol, rtol)`
  (all refused, §6.1).
- Bare float literal infers the input's real type, including for `f32` input:
  `matrix_rank((&a32, 1e-8))` resolves and runs; a typed `f64` variable does
  not convert (`E0271`, §6.1). The writer's current `MatrixRankRtol` doc text
  already states this correctly.
- Default tolerance: `max(M, N) * eps`, where `eps` is the machine epsilon of
  the input's real dtype. Demonstrated: `diag(1, 1e-8)` in `f64` has default
  rank 2; the same matrix in `f32` has default rank 1 (`2 * eps_f32 ≈ 2.38e-7
  > 1e-8`). For `5000x2`, the default is `5000 * eps ≈ 1.11e-12`; `2 * eps`
  keeps the `1e-12` singular value (rank 2), the default does not (rank 1).
- Cutoff is **strict** `>`: `s_i > rtol * s_max` (or `> atol + rtol * s_max`
  where an `atol` exists). Exact boundary `rtol = 1e-8` on `diag(1, 1e-8)`
  gives rank 1; `rtol = 1.0` gives rank 0 on every non-zero matrix tested.
- Non-finite scalar tolerances are **accepted** (not errors), identically on
  both devices: `NaN` → rank 0, `+inf` → rank 0, `-inf` → all singular values
  kept (`rank 2` on `diag(2, 4)` and `diag(1, 1e-8)`).
- Per-matrix array tolerance: broadcast against the batch in device order
  (right-aligned under RowMajor, left-aligned under ColMajor; batch is
  `shape[:-2]` / `shape[2:]`). Verified: length-3 array on batch `[3]`,
  length-1 array broadcast on batch `[3]`, 0-d tensor on a stack and on a
  single matrix. For a single unbatched matrix (`batch = []`), only a 0-d
  tensor works; an array tolerance of shape `[1]` or `[0]` is rejected
  (`[1]` in the tests, `[0]` in an earlier probe) — messages differ per
  device (§6.2).
- Array-tolerance validation order: the device match (`DeviceMismatch`) and
  the shape-broadcast check are performed **before** the empty-input fast
  path: an empty batch with a tolerance on another device still returns
  `DeviceMismatch` (verified, §6.2). On `DeviceFaer` an input with a
  zero-size **matrix** axis returns before comparing an array tolerance shape
  with the batch (source-derived; not separately asserted here; the writer's
  `MatrixRankRtol`/`PinvRtol` docs already note it).
- Return type/value: `Tensor<usize, B, IxD>` of **ranks** (not a scalar):
  shape = batch shape (`B…`), so a single matrix gives a 0-d tensor `[]`
  whose `Display` is `"2"`; a batch `[3]` gives `[2, 1, 2]`; an empty batch
  `[0]` gives `[]` shape `[0]`. Zero-size matrix axes (`m == 0` or `n == 0`)
  give rank 0 for each matrix; for a stack with a zero-size matrix axis the
  result has batch shape (verified for batch `[2]` with `0x3` and `3x5`:
  `[0, 0]`, shape `[2]`).
- Order semantics are sharp: the same shape `[2, 2, 3]` denotes two `2x3`
  matrices under RowMajor and three `2x2` matrices under ColMajor;
  `doc_matrix_rank_paired_orders_faer` pins ranks `[2, 1]` (shape `[2]`) vs
  `[1, 1, 0]` (shape `[3]`) for the identical raw data.
- `f32`, `f64`, `c64` work; `f32` stack array tolerance uses `f32` values.
- Errors: 1-D input, tolerance on another device, non-broadcastable array
  tolerance, single-matrix array tolerance (details §6.2). With `_f` these are
  `Err`; the infallible wrapper panics (verified with `catch_unwind`).

### 3.3 `pinv` (`PinvAPI`, `PinvResult`, `PinvRtol`)

Device support (verified): `DeviceFaer` and `DeviceOpenBLAS`, both orders.
The forms differ by device:

| Form | `DeviceFaer` | `DeviceOpenBLAS` |
| --- | --- | --- |
| `pinv(a)`, `pinv(a.view())`, `pinv(a.to_owned())` | yes | yes |
| `pinv((a, rtol))` with `rtol` scalar / `()` / `None` / `PinvRtol` / array tensor | yes | **no** (E0277) |
| `pinv((a, atol, rtol))` with two scalars | yes (tested) | yes |
| `pinv_f(...)` | yes | yes |
| mutable view `pinv(a.view_mut())` | **no** (E0277) | **no** (E0277) |

- `rtol` scalar (`2-tuple` on Faer, third argument on OpenBLAS) and `atol`
  are of the input's real type; bare literals infer it, typed `f64`/`f32`
  mismatches are `E0271`/`E0277` (§6.1). On Faer the 2-tuple accepts a bare
  scalar, `()`, `None`, a 0-d tensor, an array tensor (by value), or
  `PinvRtol::{None, Float, Array}`. `Some(scalar)`, references and views are
  refused. On OpenBLAS the 2-tuple, `PinvRtol` and `()` are all refused; the
  `(a, atol, rtol)` 3-tuple is the only tolerance form.
- Semantics: a singular value is cut when `s_i <= atol + rtol * s_max`
  (strict `>`, same rule as `matrix_rank`). Defaults: `atol = 0`,
  `rtol = max(M, N) * eps` (dtype-dependent). `rank` is the number of kept
  singular values; `pinv` is `sum_{kept} v_i u_i^H / s_i`.
- Return: `PinvResult<T> { pinv: Tensor<T, B, IxD>, rank: usize }`; both
  fields public; `From`/`Into` with `(pinv, rank)` in both directions
  (tested). `PinvResult` is **not** re-exported from
  `rstsr::prelude::linalg`; the import path that works is
  `rstsr_linalg_traits::traits_def::PinvResult` (E0432, §6.1). Field access
  and `let r = rt::linalg::pinv(&a);` need no import.
- `pinv` shape: `(B…, N, M)` under RowMajor, `(N, M, B…)` under ColMajor
  (verified on non-square `3x2` stacks: `[2, 2, 3]` RowMajor,
  `[2, 3, 2]` ColMajor; single matrix `[2, 3]`).
- `rank`: plain `usize`, the **maximum** per-matrix rank of a stack. Mixed
  stack `[diag(2, 4), [[1, 2], [2, 4]], diag(1, 0)]` has per-matrix ranks
  `2, 1, 1`, and `result.rank == 2` on both devices. (Compare
  `matrix_rank`, which returns the per-matrix tensor `[2, 1, 1]`.) The array
  API is the way to get each matrix's rank.
- Tolerance values verified:
  - `diag(2, 1, 1e-4)`: default rank 3; `rtol = 1e-3` rank 2; `rtol = 1e-5`
    rank 3; `rtol = 1.0` rank 0 with an all-zero pseudoinverse; `rtol = 0.0`
    (or `(a, 0, 0)`) rank 3 here; `rtol = -1.0` also rank 3 (no error).
  - `atol` mixes in: `(a, 0, 1e-3)` behaves like rtol 1e-3 (rank 2);
    `(a, 1, 0)` rank 1; `(a, 0, 1.0)` rank 0; `(a, 1.5, 0)` rank 1.
  - Non-finite tolerated: `NaN` and `+inf` (rtol, or `atol = +inf`) are
    accepted as rank 0 with a zero pseudoinverse; `rtol = -inf` keeps all
    singular values (rank 3, same values as the default). Same on both
    devices in the cases tested.
  - Rank-1 `[[1, 2], [2, 4]]`: default rank 1 on both, `pinv ≈ A^T/25`
    (allclose), identities hold; `(a, 0, 0)` is **not** asserted to be rank 1
    (see §7, backend-dependent zero tolerance).
- `f32`: full-rank `diag(2, 4)` and cutoff `(a, 1e-3)`/`(a, 0, 1e-3)`;
  `c64`: `diag(2, 4i)` gives exact values per backend, but the `Display` of
  the complex zero imag part differs (see §7).
- Zero-size: `0x5` → shape `[5, 0]`, rank 0, display `[]`; `3x0` → shape
  `[0, 3]`, rank 0; batch `[2]` with a zero matrix axis `(2, 3, 0)` RowMajor
  → shape `[2, 0, 3]`, rank 0; `[3, 0, 2]` ColMajor → shape `[0, 3, 2]`;
  empty batch `[0, 2, 2]` → same shape, rank 0. On Faer an empty array
  tolerance `[0]` with an empty batch `[0]` is accepted (rank 0).
- Errors: 1-D input (both devices, different messages), array tolerance on
  another device (Faer; also on empty input), non-broadcastable array
  tolerance, single-matrix array shape `[1]` (Faer; BLAS has no array form)
  — §6.2. `_f` returns `Err`; infallible panics.

### 3.4 Forms not exercised (and confidence limits)

- **Devices not run:** CUDA, HIP, MKL/BLIS/AOCL/KML/Accelerate. In particular
  the CUDA/HIP shapes and tolerance forms in the trait docs are *source-
  derived*; only `DeviceFaer` and `DeviceOpenBLAS` were executed. `pinv` /
  `matrix_rank` on other CPU BLAS devices is untested here.
- **`lstsq`:** complex matrix RHS with non-zero imaginary entries (only
  real-valued complex RHS and a genuinely complex vector RHS were run);
  non-finite `b`/`a`; large-size or ill-conditioned general matrices beyond
  the graded `4x3`; `f32` `rcond` edge values (`inf`, `NaN`, `0`, `1`);
  mixed-shape stacks (only identical-shape stacks and diagonal batches);
  `b` mutation semantics (kept read-only in tests); GPU devices.
- **`matrix_rank`:** finite negative scalar tolerances (only `-inf` was
  probed; behavior would be "keep all" by the strict comparison);
  array-tolerance broadcast shapes other than `[]` (0-d), `[1]`, `[batch]`;
  array tolerance under ColMajor with a non-trivial broadcast; `f32` array
  tolerance; empty array tolerance `[0]`; a zero-size matrix axis combined
  with a malformed array tolerance (source-derived only); `PinvRtol`-typed
  values passed to `matrix_rank` (refused by type); GPU devices.
- **`pinv`:** CUDA/HIP; `DeviceOpenBLAS` array/`PinvRtol`/`()` forms (they are
  compile-refused); Faer `atol`/`rtol` 3-tuple on non-square or stacked
  matrices (single `diag` only); negative finite `atol`/`rtol`; zero-size
  matrix axis with a malformed array tolerance; empty array tolerance on
  OpenBLAS (does not exist); GPU devices; the exact complex `Display` for
  non-diagonal matrices (not asserted; only diagonal `c64` display is
  asserted and differs by backend).
- **Doctest wiring:** the candidate blocks in §8 were compiled and run in a
  temporary test (8 tests, exact stdout checked), but they have not been run
  through `cargo test --doc` because the target docstrings are not written yet
  and the doc files are not wired into `tests/doc_draft.rs`.

## 4. Ownership, mutation, and output guarantees

Evidence is from `/tmp/l2c_probe6.log`, `/tmp/l2c_probe2.log` and
`/tmp/l2c_final.log` (`doc_lstsq_ownership_openblas`). "in-order" means the
mutable tensor's memory layout equals the device's default order (RowMajor
here); "off-order" means the same logical matrix created with `.f()` on a
RowMajor device.

| Family | Input kind / shape | Input after call | Notes |
| --- | --- | --- | --- |
| `lstsq` | `&a` (read-only) | untouched | `b` untouched; `x` fresh buffer (`ptr != a.ptr`) |
| `lstsq` | in-order mutable **tall** `[[3,0],[4,0],[0,1]]` (`view_mut`) | **changed**: `[3,0,4,0,0,1]` → `[-5,0,0,-1,0,1]` | `x = [0.96…, 5]`, residual `1.96…`; result equals read-only result |
| `lstsq` | in-order mutable **wide** `[[1,2,3],[4,5,6]]` (`view_mut`) | **changed**: `[1,2,3,4,5,6]` → `[-3.7416573867739413, 0.42179344411906794, 0.632690166178602, -8.55235974119758, 1.9639610121239324, 0.8597677535291108]` | `x = [-0.0555…, 0.1111…, 0.2777…]`, residual `[]` |
| `lstsq` | in-order mutable tall **diagonal** `diag(2,1)` | **byte-identical** `[2,0,0,0,1,0]` | LAPACK skips the reduction; "consumed" does not force a byte change |
| `lstsq` | in-order mutable **square** `[[1,2],[3,4]]` | **changed**: `[1,2,3,4]` → `[-3.1622776601683795, -4.427188724235731, 0.7207592200561264, -0.6324555320336753]` | probe6 |
| `lstsq` | in-order mutable **stack** of tall non-diagonal (`[3,0,4,0,0,1,6,0,8,0,0,2]`) | **changed**: → `[-5,0,0,-1,0,1,-10,0,0,-2,0,1]` | probe2 |
| `lstsq` | **off-order** mutable tall / wide | untouched | e.g. wide raw `[1,4,2,5,3,6]` stays; backend copies to workspace |
| `lstsq` | batch-**broadcast** mutable `a` (stack shape `[1,3,2]`) | untouched | probe2: `[3,0,4,0,0,1]` unchanged |
| `lstsq` | **owned** `a` (in-order tall/wide) | consumed; `x` is a fresh buffer | same numeric result as `&a` |
| `lstsq` | `b` (read-only, owned, or broadcast) | **never modified** | checked in the ownership test |
| `matrix_rank` | `&a`, view, owned, `_f` | untouched | `full.raw()` re-checked after the calls; result is a new rank tensor |
| `pinv` | `&a`, view, owned, `_f` | untouched | `a` is re-read and compared; output `pinv` is a fresh buffer (`ptr != a.ptr`) |

Guidance for the writer:

- The `lstsq` docs should say only **mutable/owned `a` may be overwritten in
  place** (and `b` is read-only). Avoid claiming that `a` *is* overwritten:
  in-order diagonal inputs and off-order/broadcast inputs stay intact, and an
  owned `a` may simply be consumed.
- There is no in-place form for `matrix_rank` or `pinv`; every accepted input
  spelling is read-only from the user's perspective. Their outputs are new
  tensors; `rank` is a scalar.
- `PinvResult::pinv` and `LstsqResult::x` are fresh buffers even when `a` is
  owned. `s`, `residuals`, `rank` are fresh tensors as well.
- *Source-derived (not run here):* the CPU BLAS `DGELSD` path destroys an
  in-order RowMajor `a`; CUDA/HIP implementations copy `a` before the
  workspace call, so on GPU devices a mutable `a` would be left untouched.
  Do not state the GPU behavior as tested in this batch.

## 5. Per-test captured stdout

The blocks below are the **real captured stdout** of the final 34-test run
(`/tmp/l2c_final.log`), one subsection per test in file declaration order.
Every printed line is asserted byte-for-byte by the test as explained at the
top of each family subsection; the `Covers:` line says what the test checks.
For tests that print nothing, that is stated explicitly.

### 5.1 `lstsq` — 11 tests, `DeviceOpenBLAS` only

File: `rstsr-linalg-traits/tests/doc_draft/lstsq.rs`. `mod doc_lstsq`; test names have the `doc_lstsq_` prefix.

Every printed line below is asserted byte-for-byte in the test with
`assert_eq!(format!(...), "…")`; values printed on the same line as a label are
asserted as one combined string. Numerical properties (`rt::allclose`, residual
identity, Moore–Penrose identities) are checked separately with shape checks.

#### `doc_lstsq_tall_openblas`

Covers: tall `3x2` full-rank diagonal; matrix RHS `x`, residual, `s`, rank, shapes and dtypes; residual identity; `LstsqResult` field access and `(x, residuals, rank, s)` round trip; read-only inputs untouched and fresh `x`; vector RHS gives a squeezed `x` and a 0-d residual.

Captured stdout:

```text
x:
[[ 2 -1]
 [ 3 1]]
residuals:
[ 25 1]
singular values:
[ 2 1]
rank:
2
shapes x=[2, 2] residuals=[2] s=[2] rank=[]
rebuilt x:
[[ 2 -1]
 [ 3 1]]
vector x:
[ 2 3]
vector residuals:
25
vector s:
[ 2 1]
vector rank:
2
vector shapes x=[2] residuals=[] s=[2] rank=[]
```

#### `doc_lstsq_wide_square_openblas`

Covers: wide `2x3` full-row-rank system: empty residual of shape `[0]`, zero null-space component, `a x == b`; square `2x2` system with an empty residual.

Captured stdout:

```text
wide x:
[ 2 3 0]
wide residuals:
[]
wide s:
[ 2 1]
wide rank:
2
wide shapes x=[3] residuals=[0] s=[2] rank=[]
square x:
[ 1 2]
square residuals:
[]
square s:
[ 4 2]
square rank:
2
square shapes x=[2] residuals=[0] s=[2] rank=[]
```

#### `doc_lstsq_rank_deficient_openblas`

Covers: rank-1 diagonal `3x2` (`s = [1, 0]`): solution with dropped singular value, `NaN` residuals (matrix columns and 0-d vector residual), rank 1.

Captured stdout:

```text
rank-deficient x:
[[ 4 -2]
 [ 0 0]]
rank-deficient residuals:
[ NaN NaN]
rank-deficient s:
[ 1 0]
rank-deficient rank:
1
rank-deficient shapes x=[2, 2] residuals=[2] s=[2] rank=[]
rank-deficient vector x:
[ 4 0]
rank-deficient vector residuals:
NaN
rank-deficient vector s:
[ 1 0]
rank-deficient vector rank:
1
rank-deficient vector shapes x=[2] residuals=[] s=[2] rank=[]
```

#### `doc_lstsq_rcond_openblas`

Covers: graded diagonal `4x3` (`s = [1, 1e-2, 1e-4]`): default cutoff `max(M, N) * eps`, explicit `rcond` 1e-3 / 1e-1 / 1e-5, degenerate `0 / -1 / 1 / 2`, `+inf`, and `NaN` refusal.

Captured stdout:

```text
default s:
[ 1 0.01 0.0001]
default x:
[ 1 200 30000]
default residuals:
16
default rank:
3
rcond 1e-3 x:
[ 1 200 0]
rcond 1e-3 residuals:
NaN
rcond 1e-3 rank:
2
rcond 1e-1 x:
[ 1 0 0]
rcond 1e-1 residuals:
NaN
rcond 1e-1 rank:
1
rcond 1e-5 x:
[ 1 200 30000]
rcond 1e-5 residuals:
16
rcond 1e-5 rank:
3
rcond 0 rank:
3
rcond -1 rank:
3
rcond 1 rank:
3
rcond 2 rank:
3
rcond inf x:
[ 1 200 30000]
rcond inf rank:
3
```

#### `doc_lstsq_stack_openblas`

Covers: batch `[2]` stack (matrix RHS), `b` broadcast from batch `[1]`, `a` broadcast from batch `[1]`, and batched vector RHS; per-slice residual identity and batch-shaped rank.

Captured stdout:

```text
stack x:
[[[ 2 0]
  [ 3 0]]

 [[ 1 0]
  [ 1.5 0]]]
stack residuals:
[[ 25 4]
 [ 25 4]]
stack s:
[[ 2 1]
 [ 4 2]]
stack rank:
[ 2 2]
stack shapes x=[2, 2, 2] residuals=[2, 2] s=[2, 2] rank=[2]
stack x[0]:
[[ 2 0]
 [ 3 0]]
stack x[1]:
[[ 1 0]
 [ 1.5 0]]
stack residuals[1]:
[ 25 4]
stack s[1]:
[ 4 2]
broadcast-b x[0]:
[[ 2 0]
 [ 3 0]]
broadcast-b x[1]:
[[ 1 0]
 [ 1.5 0]]
broadcast-b residuals:
[[ 25 4]
 [ 25 4]]
broadcast-b s:
[[ 2 1]
 [ 4 2]]
broadcast-b rank:
[ 2 2]
broadcast-b shapes x=[2, 2, 2] residuals=[2, 2] s=[2, 2] rank=[2]
broadcast-a x:
[[[ 2 0]
  [ 3 0]]

 [[ 0 2]
  [ 0 3]]]
broadcast-a residuals:
[[ 25 4]
 [ 4 25]]
broadcast-a s:
[[ 2 1]
 [ 2 1]]
broadcast-a rank:
[ 2 2]
broadcast-a x[1]:
[[ 0 2]
 [ 0 3]]
broadcast-a residuals[1]:
[ 4 25]
stack vector x:
[[ 2 3]
 [ 0 2]]
stack vector residuals:
[ 25 4]
stack vector s:
[[ 2 1]
 [ 4 2]]
stack vector rank:
[ 2 2]
stack vector shapes x=[2, 2] residuals=[2] s=[2, 2] rank=[2]
```

#### `doc_lstsq_stack_orders_openblas`

Covers: the same sample under `RowMajor` and `ColMajor` (matrix axes last vs first): shapes, per-slice values, and residuals/`s` axis order; single matrix under both orders.

Captured stdout:

```text
row-major shapes x=[2, 2, 2] residuals=[2, 2] s=[2, 2] rank=[2]
col-major shapes x=[2, 2, 2] residuals=[2, 2] s=[2, 2] rank=[2]
row-major x[0]:
[[ 2 0]
 [ 3 0]]
col-major x[0]:
[[ 2 0]
 [ 3 0]]
row-major x[1]:
[[ 1 0]
 [ 1.5 0]]
col-major x[1]:
[[ 1 0]
 [ 1.5 0]]
row-major residuals:
[[ 25 4]
 [ 25 4]]
col-major residuals:
[[ 25 25]
 [ 4 4]]
row-major s:
[[ 2 1]
 [ 4 2]]
col-major s:
[[ 2 4]
 [ 1 2]]
row-major rank:
[ 2 2]
col-major rank:
[ 2 2]
single row-major: x=[ 2 3] residual=25 s=[ 2 1] rank=2 shapes [2] [] [2] []
single col-major: x=[ 2 3] residual=25 s=[ 2 1] rank=2 shapes [2] [] [2] []
```

#### `doc_lstsq_stack_nonsquare_orders_openblas`

Covers: non-square `3x2` stacks with a `3x3` RHS and with vector RHS: RowMajor `x: (batch, N, K)` vs ColMajor `x: (N, K, batch)`, residual/`s` order, and logical equality across orders.

Captured stdout:

```text
nonsquare row shapes x=[2, 2, 3] residuals=[2, 3] s=[2, 2] rank=[2]
nonsquare row x[0]:
[[ 0.5 1 1.5]
 [ 4 5 6]]
nonsquare row residuals[0]:
[ 49 64 81]
nonsquare row s[0]:
[ 2 1]
nonsquare col shapes x=[2, 3, 2] residuals=[3, 2] s=[2, 2] rank=[2]
nonsquare col x[0]:
[[ 0.5 1 1.5]
 [ 4 5 6]]
nonsquare col residuals[0]:
[ 49 64 81]
nonsquare col s[0]:
[ 2 1]
nonsquare row-vec shapes x=[3, 2] residuals=[3] s=[3, 2] rank=[3]; x[0]=[ 0.5 2]
nonsquare col-vec shapes x=[2, 3] residuals=[3] s=[2, 3] rank=[3]; x[0]=[ 0.5 2]
```

#### `doc_lstsq_ownership_openblas`

Covers: read-only, in-order mutable tall / wide / stacked, off-order mutable, owned, and batch-broadcast mutable `a`; `b` is never modified; outputs are fresh buffers.

Captured stdout:

```text
in-order mutable a changed in place: true
off-order mutable a changed in place: false
owned a: x is a fresh buffer: true
wide in-order mutable a changed in place: true
stacked in-order mutable a changed in place: true
broadcast-batch mutable a changed in place: false
```

#### `doc_lstsq_zero_size_openblas`

Covers: `m = 0`, `n = 0` (vector and matrix RHS), and an empty batch.

Captured stdout:

```text
m=0 x:
[ 0 0 0 0 0]
m=0 residuals:
[]
m=0 rank:
0
m=0 shapes x=[5] residuals=[0] s=[0] rank=[]
n=0 x:
[]
n=0 residuals:
55
n=0 rank:
0
n=0 shapes x=[0] residuals=[] s=[0] rank=[]
n=0 matrix-b x:
[]
n=0 matrix-b residuals:
[ 165 220]
n=0 matrix-b rank:
0
n=0 matrix-b shapes x=[0, 2] residuals=[2] s=[0]
empty batch x:
[]
empty batch residuals:
[]
empty batch rank:
[]
empty batch shapes x=[0, 2, 2] residuals=[0, 2] s=[0, 2] rank=[0]
```

#### `doc_lstsq_dtypes_openblas`

Covers: `f32` (full rank, rank deficient, cutoff, vector RHS), `c64` with real RHS (residuals/`s` become real `f64`), and genuinely complex `c64` `diag(2i, 1)`.

Captured stdout:

```text
f32 x:
[[ 2 -1]
 [ 3 1]]
f32 residuals:
[ 25 1]
f32 s:
[ 2 1]
f32 rank:
2
f32 rank-deficient x:
[[ 4 -2]
 [ 0 0]]
f32 rank-deficient residuals:
[ NaN NaN]
f32 rank-deficient s:
[ 1 0]
f32 rank-deficient rank:
1
f32 rcond 1e-3 x:
[ 0.5 2 0]
f32 rcond 1e-3 residuals:
NaN
f32 rcond 1e-3 s:
[ 2 1 0.0001]
f32 rcond 1e-3 rank:
2
f32 vector x:
[ 2 3]
f32 vector residuals:
25
f32 vector s:
[ 2 1]
f32 vector shapes x=[2] residuals=[]
c64 residuals:
[ 25 1]
c64 s:
[ 2 1]
c64 rank:
2
c64 shapes x=[2, 2] residuals=[2] s=[2] rank=[]
complex x:
[ 2+0i 3+0i]
complex residuals:
25
complex s:
[ 2 1]
complex rank:
2
```

#### `doc_lstsq_refusals_openblas`

Covers: 7 refusal paths: 1-D `a`, row mismatch, bad `b` rank, batch mismatch, `NaN` rcond; `+inf` rcond is accepted; the infallible wrapper panics on error.

Captured stdout:

```text
infallible lstsq panicked on 1-D a: true
```

### 5.2 `matrix_rank` — 11 tests, both devices

File: `rstsr-linalg-traits/tests/doc_draft/matrix_rank.rs`. `mod doc_matrix_rank`; test names have the `doc_matrix_rank_` prefix.

Every printed line below is asserted byte-for-byte in the test with
`assert_eq!(format!(...), "…")`; values printed on the same line as a label are
asserted as one combined string. Numerical properties (`rt::allclose`, residual
identity, Moore–Penrose identities) are checked separately with shape checks.

#### `doc_matrix_rank_basic_faer`

Covers: full-rank, rank-deficient, zero, and tall matrices; rank dtype `usize`, shape `[]`; input forms (`&`, view, owned, fallible); cross-device agreement.

Captured stdout:

```text
full rank:
2
full rank shape: []
rank-deficient rank:
1
zero matrix rank:
0
tall rank:
2
forms: 2 2 2 2
faer/blas: 2 / 2
```

#### `doc_matrix_rank_basic_openblas`

Covers: same basic values and input forms on the BLAS device.

Captured stdout:

```text
full rank:
2
full rank shape: []
rank-deficient rank:
1
zero matrix rank:
0
tall rank:
2
forms: 2 2 2 2
```

#### `doc_matrix_rank_rtol_faer`

Covers: default tolerance for `diag(1, 1e-8)`; scalar tolerances including the strict boundary `1e-8`; `0`, `1`, `NaN`, `+inf`, `-inf`; `()`, `None`, enum spellings, 0-d tensor; `f32` default `eps` effect and `f32` stack array broadcasting; `c64` rank.

Captured stdout:

```text
default rank:
2
enum default rank:
2
rtol 1e-7 rank:
1
rtol 1e-9 rank:
2
rtol 1e-8 rank (boundary):
1
rtol 0 rank:
2
rtol 1 rank:
0
rtol NaN rank:
0
rtol +inf rank:
0
rtol -inf rank:
2
default spellings: 2 2 2
0-d array rtol rank:
1
enum float rtol rank:
1
enum array rtol rank:
1
f32 default rank:
1
f32 rtol 1e-9 rank:
2
f32 rtol 1e-7 rank:
1
f32 0-d rtol rank:
2
f32 stack default rank:
[ 1 2]
f32 stack tight array rtol rank:
[ 2 2]
f32 stack loose array rtol rank:
[ 1 2]
c64 rank:
1
```

#### `doc_matrix_rank_rtol_openblas`

Covers: same tolerance matrix on the BLAS device; the devices agree on every value.

Captured stdout:

```text
default rank:
2
enum default rank:
2
rtol 1e-7 rank:
1
rtol 1e-9 rank:
2
rtol 1e-8 rank (boundary):
1
rtol 0 rank:
2
rtol 1 rank:
0
rtol NaN rank:
0
rtol +inf rank:
0
rtol -inf rank:
2
default spellings: 2 2 2
0-d array rtol rank:
1
enum float rtol rank:
1
enum array rtol rank:
1
f32 default rank:
1
f32 rtol 1e-9 rank:
2
f32 rtol 1e-7 rank:
1
f32 0-d rtol rank:
2
f32 stack default rank:
[ 1 2]
f32 stack tight array rtol rank:
[ 2 2]
f32 stack loose array rtol rank:
[ 1 2]
c64 rank:
1
```

#### `doc_matrix_rank_default_tolerance_faer`

Covers: `5000x2` `diag(1, 1e-12)`: default `max(M, N) * eps`; `2*eps`, `5000*eps`, `1e-13`; exact `Display` of the two tolerance scales.

Captured stdout:

```text
default scale 5000*eps:
0.0000000000011102230246251565
scale 2*eps:
0.0000000000000004440892098500626
default rank:
1
rtol 2*eps rank:
2
rtol 5000*eps rank:
1
rtol 1e-13 rank:
2
```

#### `doc_matrix_rank_default_tolerance_openblas`

Covers: same default-tolerance experiment on the BLAS device.

Captured stdout:

```text
default scale 5000*eps:
0.0000000000011102230246251565
scale 2*eps:
0.0000000000000004440892098500626
default rank:
1
rtol 2*eps rank:
2
rtol 5000*eps rank:
1
rtol 1e-13 rank:
2
```

#### `doc_matrix_rank_stack_orders_faer`

Covers: stack `[3]` under RowMajor/ColMajor: default, per-matrix array, length-1 broadcast, 0-d array; rank shapes; zero-size single matrices (`0x3`, `3x0`) and empty batches under both orders.

Captured stdout:

```text
row stack default rank:
[ 2 1 2]
row stack rank shape: [3]
row stack array rtol rank:
[ 1 1 2]
row stack broadcast array rtol rank:
[ 1 1 2]
row stack 0-d array rtol rank:
[ 1 1 2]
col stack default rank:
[ 2 1 2]
col stack rank shape: [3]
col stack array rtol rank:
[ 1 1 2]
col stack broadcast array rtol rank:
[ 1 1 2]
0x3 rank:
0
0x3 rank shape: []
empty batch rank:
[]
empty batch rank shape: [0]
col 3x0 rank:
0
col empty batch rank:
[]
```

#### `doc_matrix_rank_stack_orders_openblas`

Covers: same stack/zero-size experiment on the BLAS device.

Captured stdout:

```text
row stack default rank:
[ 2 1 2]
row stack rank shape: [3]
row stack array rtol rank:
[ 1 1 2]
row stack broadcast array rtol rank:
[ 1 1 2]
row stack 0-d array rtol rank:
[ 1 1 2]
col stack default rank:
[ 2 1 2]
col stack rank shape: [3]
col stack array rtol rank:
[ 1 1 2]
col stack broadcast array rtol rank:
[ 1 1 2]
0x3 rank:
0
0x3 rank shape: []
empty batch rank:
[]
empty batch rank shape: [0]
col 3x0 rank:
0
col empty batch rank:
[]
```

#### `doc_matrix_rank_paired_orders_faer`

Covers: same shape `[2, 2, 3]` under both orders: two `2x3` RowMajor matrices (ranks `[2, 1]`) vs three `2x2` ColMajor matrices (ranks `[1, 1, 0]`), with result shape `[2]` vs `[3]`.

Captured stdout:

```text
row-major ranks: [ 2 1]
row-major ranks shape: [2]
column-major ranks: [ 1 1 0]
column-major ranks shape: [3]
```

#### `doc_matrix_rank_refusals_faer`

Covers: 1-D input, array tolerance on another device (including empty input), non-broadcast array, single-matrix array `[1]`; infallible wrapper panics.

Captured stdout:

```text
infallible matrix_rank panicked on 1-D input: true
```

#### `doc_matrix_rank_refusals_openblas`

Covers: 1-D input, device mismatch (including empty input), non-broadcast array, single-matrix array `[1]` (dedicated BLAS message).

No printed values (assertions only).

### 5.3 `pinv` — 12 tests, both devices

File: `rstsr-linalg-traits/tests/doc_draft/pinv.rs`. `mod doc_pinv`; test names have the `doc_pinv_` prefix.

Every printed line below is asserted byte-for-byte in the test with
`assert_eq!(format!(...), "…")`; values printed on the same line as a label are
asserted as one combined string. Numerical properties (`rt::allclose`, residual
identity, Moore–Penrose identities) are checked separately with shape checks.

#### `doc_pinv_basic_faer`

Covers: tall `3x2` matrix: exact pinv, shape `[2, 3]`, rank 2 (usize); Moore–Penrose identities and `A^+ A = I`; read-only/view/owned/fallible forms; fresh output; `PinvResult` fields and `(pinv, rank)` round trip.

Captured stdout:

```text
pinv:
[[ 0 0.5 0]
 [ 0 0 0.25]]
pinv shape: [2, 3]
rank: 2
forms ranks: 2 2 2 2
rebuilt pinv:
[[ 0 0.5 0]
 [ 0 0 0.25]]
```

#### `doc_pinv_basic_openblas`

Covers: same tall matrix on the BLAS device, plus `(a, 0, 0)` reproducing the default; conversions and forms.

Captured stdout:

```text
pinv:
[[ 0 0.5 0]
 [ 0 0 0.25]]
pinv shape: [2, 3]
rank: 2
(a, 0, 0):
[[ 0 0.5 0]
 [ 0 0 0.25]]
(a, 0, 0) rank: 2
forms ranks: 2 2 2 2
rebuilt pinv:
[[ 0 0.5 0]
 [ 0 0 0.25]]
```

#### `doc_pinv_rtol_faer`

Covers: `diag(2, 1, 1e-4)`: default, scalar `1e-3`/`1e-5`/`1.0`, `NaN`/`+inf`/`-inf`, `()`, `None`, enum `None`/`Float`/`Array`, 0-d tensor; `(a, atol, rtol)` with mixed `atol`/`rtol`.

Captured stdout:

```text
default pinv:
[[ 0.5 0 0]
 [ 0 1 0]
 [ 0 0 10000]]
default rank: 3
rtol 1e-3 pinv:
[[ 0.5 0 0]
 [ 0 1 0]
 [ 0 0 0]]
rtol 1e-3 rank: 2
rtol 1e-5 rank: 3
rtol 1.0 pinv:
[[ 0 0 0]
 [ 0 0 0]
 [ 0 0 0]]
rtol 1.0 rank: 0
rtol NaN rank: 0
rtol +inf rank: 0
rtol -inf rank: 3
spellings ranks: 3 3 3 2 2 2
(a, 0, 1e-3) pinv:
[[ 0.5 0 0]
 [ 0 1 0]
 [ 0 0 0]]
(a, 0, 1e-3) rank: 2
(a, 1, 0) pinv:
[[ 0.5 0 0]
 [ 0 0 0]
 [ 0 0 0]]
(a, 1, 0) rank: 1
(a, 0, 1.0) pinv:
[[ 0 0 0]
 [ 0 0 0]
 [ 0 0 0]]
(a, 0, 1.0) rank: 0
(a, 1.5, 0) rank: 1
```

#### `doc_pinv_cutoff_openblas`

Covers: `diag(2, 1, 1e-4)`: default, `(a, atol, rtol)` cutoffs, `atol`-only, `NaN`/`+inf`/`-inf`; rank-1 `[[1, 2], [2, 4]]` with default and explicit tolerance plus identities and expected pseudoinverse.

Captured stdout:

```text
default pinv:
[[ 0.5 0 0]
 [ 0 1 0]
 [ 0 0 10000]]
default rank: 3
(a, 0, 1e-3) pinv:
[[ 0.5 0 0]
 [ 0 1 0]
 [ 0 0 0]]
(a, 0, 1e-3) rank: 2
(a, 0, 1e-5) rank: 3
(a, 0, 0) rank: 3
(a, 0, 1.0) pinv:
[[ 0 0 0]
 [ 0 0 0]
 [ 0 0 0]]
(a, 0, 1.0) rank: 0
(a, 1, 0) pinv:
[[ 0.5 0 0]
 [ 0 0 0]
 [ 0 0 0]]
(a, 1, 0) rank: 1
(a, 1.5, 0) rank: 1
(a, 0, NaN) rank: 0
(a, 0, +inf) rank: 0
(a, 0, -inf) rank: 3
rank-1 default rank: 1
rank-1 (a, 0, 1e-3) rank: 1
```

#### `doc_pinv_stack_faer`

Covers: stack `[diag(2, 1), I, diag(4, 2)]` RowMajor/ColMajor; per-matrix array tolerance `[0, 1, 0]`; length-1 broadcast `[1.0]` drops everything; mixed stack `(2, 1, 1)` gives max rank 2; non-square stack shapes.

Captured stdout:

```text
stack rank: 2
stack pinv shape: [3, 2, 2]
stack pinv[0]:
[[ 0.5 0]
 [ 0 1]]
stack pinv[1]:
[[ 1 0]
 [ 0 1]]
stack pinv[2]:
[[ 0.25 0]
 [ 0 0.5]]
array-rtol rank: 2
array-rtol pinv[0]:
[[ 0.5 0]
 [ 0 1]]
array-rtol pinv[1]:
[[ 0 0]
 [ 0 0]]
array-rtol pinv[2]:
[[ 0.25 0]
 [ 0 0.5]]
broadcast rtol 1.0 rank: 0
col stack rank: 2
col stack pinv shape: [2, 2, 3]
col stack pinv[0]:
[[ 0.5 0]
 [ 0 1]]
col stack pinv[1]:
[[ 1 0]
 [ 0 1]]
col stack pinv[2]:
[[ 0.25 0]
 [ 0 0.5]]
col array-rtol rank: 2
mixed stack rank: 2; single ranks: [2, 1, 1]
mixed stack pinv[0]:
[[ 0.5 0]
 [ 0 0.25]]
mixed stack pinv[2]:
[[ 1 0]
 [ 0 0]]
tall stack row shape=[2, 2, 3] rank=2
tall stack row pinv[0]:
[[ 0 0.5 0]
 [ 0 0 0.25]]
tall stack col shape=[2, 3, 2] rank=2
tall stack col pinv[0]:
[[ 0 0.5 0]
 [ 0 0 0.25]]
```

#### `doc_pinv_stack_openblas`

Covers: mixed stack `(2, 1, 1)` gives max rank 2 (RowMajor and ColMajor); rank-1 slice checked numerically; non-square stack shapes on both orders plus identities.

Captured stdout:

```text
mixed stack rank: 2; single ranks: [2, 1, 1]
mixed stack pinv shape: [3, 2, 2]
mixed stack pinv[0]:
[[ 0.5 0]
 [ 0 0.25]]
mixed stack pinv[2]:
[[ 1 0]
 [ 0 0]]
col mixed stack rank: 2
col mixed stack pinv shape: [2, 2, 3]
col mixed stack pinv[0]:
[[ 0.5 0]
 [ 0 0.25]]
col mixed stack pinv[2]:
[[ 1 0]
 [ 0 0]]
tall stack row shape=[2, 2, 3] rank=2
tall stack row pinv[0]:
[[ 0 0.5 0]
 [ 0 0 0.25]]
tall stack col shape=[2, 3, 2] rank=2
tall stack col pinv[0]:
[[ 0 0.5 0]
 [ 0 0 0.25]]
```

#### `doc_pinv_dtypes_faer`

Covers: `f32` full rank and cutoff; `c64` `diag(2, 4i)` with exact Display, allclose and identities.

Captured stdout:

```text
f32 pinv:
[[ 0.5 0]
 [ 0 0.25]]
f32 rank: 2
f32 rtol 1e-3 pinv:
[[ 0.5 0 0]
 [ 0 1 0]
 [ 0 0 0]]
f32 rtol 1e-3 rank: 2
c64 pinv:
[[ 0.5+0i 0+0i]
 [ 0+0i 0-0.25i]]
c64 rank: 2
```

#### `doc_pinv_dtypes_openblas`

Covers: `f32` full rank and cutoff; `c64` `diag(2, 4i)` with the BLAS complex Display (`+-0i`), allclose and identities.

Captured stdout:

```text
f32 pinv:
[[ 0.5 0]
 [ 0 0.25]]
f32 rank: 2
f32 (a, 0, 1e-3) pinv:
[[ 0.5 0 0]
 [ 0 1 0]
 [ 0 0 0]]
f32 (a, 0, 1e-3) rank: 2
c64 pinv:
[[ 0.5+-0i 0+-0i]
 [ 0+-0i 0-0.25i]]
c64 rank: 2
```

#### `doc_pinv_zero_size_faer`

Covers: `0x5`, `3x0`, batch `[2]` with a zero matrix axis, empty batch, and empty per-matrix array tolerance.

Captured stdout:

```text
0x5 pinv:
[]
0x5 shapes: pinv=[5, 0] rank=0
3x0 pinv:
[]
3x0 shapes: pinv=[0, 3] rank=0
(2, 3, 0) pinv shape: [2, 0, 3]
(2, 3, 0) rank: 0
empty batch pinv:
[]
empty batch shapes: pinv=[0, 2, 2] rank=0
empty batch + empty rtol: pinv shape=[0, 2, 2] rank=0
```

#### `doc_pinv_zero_size_openblas`

Covers: `0x5`, `3x0`, batch `[2]` with a zero matrix axis, empty batch.

Captured stdout:

```text
0x5 pinv:
[]
0x5 shapes: pinv=[5, 0] rank=0
3x0 pinv:
[]
3x0 shapes: pinv=[0, 3] rank=0
(2, 3, 0) pinv shape: [2, 0, 3]
(2, 3, 0) rank: 0
empty batch pinv:
[]
empty batch shapes: pinv=[0, 2, 2] rank=0
```

#### `doc_pinv_refusals_faer`

Covers: 1-D input, array tolerance on another device (including empty input), non-broadcast array, single-matrix array `[1]`; infallible wrapper panics.

Captured stdout:

```text
infallible pinv panicked on bad rtol: true
```

#### `doc_pinv_refusals_openblas`

Covers: 1-D input; `NaN`/`+inf` rtol and `+inf` atol are accepted as rank-0 zero pinv (not errors); infallible wrapper panics.

Captured stdout:

```text
rtol NaN pinv:
[[ 0 0 0]
 [ 0 0 0]
 [ 0 0 0]]
rtol NaN rank: 0
rtol inf pinv:
[[ 0 0 0]
 [ 0 0 0]
 [ 0 0 0]]
rtol inf rank: 0
atol inf rank: 0
infallible pinv panicked on 1-D input: true
```

## 6. Refused forms, error paths, and accepted non-errors

### 6.1 Compile-time refusals

Compile probes used a temporary `tests/tmp_l2c.rs` that imported only
`rstsr::prelude::*`, `MatrixRankRtol`, `PinvRtol`, and (for one case)
`rstsr::prelude::linalg::PinvResult`; it was compiled with
`cargo test -p rstsr-linalg-traits --test tmp_l2c --release --features faer --no-run`
and deleted afterwards. The log `/tmp/l2c_cf2.log` contains 25 errors; a
second, earlier probe (`/tmp/l2c_cf.log`, 17 errors) covered the same ground
with slightly different examples (it captured `(…, {float}): PinvAPI<_>` for a
bare-literal 2-tuple `pinv` on OpenBLAS).

| # | Refused form | Code | First error line |
| --- | --- | --- | --- |
| 1 | `use rstsr::prelude::linalg::PinvResult;` | `E0432` | `error[E0432]: unresolved import 'rstsr::prelude::linalg::PinvResult'` |
| 2 | `lstsq((&a_f, &b))` on `DeviceFaer` | `E0277` | `error[E0277]: the trait bound '(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, _): LstsqAPI<_>' is not satisfied` |
| 3 | `lstsq((&a_cpu, &b_cpu))` on `DeviceCpuSerial` | `E0277` | `error[E0277]: the trait bound '(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, _): LstsqAPI<_>' is not satisfied` |
| 4 | `lstsq((&a, &b, None::<f64>))` | `E0277` | `error[E0277]: the trait bound '(&TensorBase<Storage<_, f64, _>, _>, _, Option<f64>): LstsqAPI<_>' is not satisfied` |
| 5 | `lstsq((&a, &b, 1e-8_f64, 0.0_f64))` (4-tuple) | `E0277` | `error[E0277]: the trait bound '(&TensorBase<Storage<_, f64, _>, _>, _, f64, f64): LstsqAPI<_>' is not satisfied` |
| 6 | `lstsq((&a, &b, "gelsd"))` (driver string) | `E0277` | `error[E0277]: the trait bound '(&TensorBase<Storage<DataOwned<_>, f64, _>, _>, _, _): LstsqAPI<_>' is not satisfied` |
| 7 | `lstsq((&a_f64, &b_f64, 1e-8_f32))` (f32 rcond for f64 input) | `E0277` | `error[E0277]: the trait bound '(&TensorBase<Storage<DataOwned<_>, f64, _>, _>, _, f32): LstsqAPI<_>' is not satisfied` |
| 8 | `pinv((&a_b, 1e-8_f64))` on `DeviceOpenBLAS` (2-tuple) | `E0277` | `error[E0277]: the trait bound '(&TensorBase<Storage<DataOwned<_>, f64, _>, _>, f64): PinvAPI<_>' is not satisfied` |
| 9 | `pinv((&a_b, PinvRtol::<f64, DeviceOpenBLAS>::Float(1e-8)))` on `DeviceOpenBLAS` | `E0277` | `error[E0277]: the trait bound '(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, _): PinvAPI<_>' is not satisfied` |
| 10 | `pinv((&a_b, ()))` on `DeviceOpenBLAS` | `E0277` | `error[E0277]: the trait bound '(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, ()): PinvAPI<_>' is not satisfied` |
| 11 | `matrix_rank((&a_f32, 1e-9_f64))` (f64 literal on f32 input) | `E0271` | `error[E0271]: type mismatch resolving '<f32 as ComplexField>::Real == f64'` |
| 12 | `pinv((&a_f32, 1e-9_f64))` (f64 literal on f32 input) | `E0277` | `error[E0277]: the trait bound '(&TensorBase<Storage<DataOwned<_>, f32, _>, _>, f64): PinvAPI<_>' is not satisfied` |
| 13 | `matrix_rank((&a_f64, 1e-8_f32))` (f32 scalar on f64 input) | `E0271` | `error[E0271]: type mismatch resolving '<f64 as ComplexField>::Real == f32'` |
| 14 | `pinv((&a_f64, 1e-8_f32))` (f32 scalar on f64 input) | `E0277` | `error[E0277]: the trait bound '(&TensorBase<Storage<DataOwned<_>, f64, _>, _>, f32): PinvAPI<_>' is not satisfied` |
| 15 | `matrix_rank((&a_f32, MatrixRankRtol::<f64, DeviceFaer>::Float(1e-8)))` | `E0271` | `error[E0271]: type mismatch resolving '<f32 as ComplexField>::Real == f64'` |
| 16 | `matrix_rank((&a_f64, Some(1e-8_f64)))` | `E0277` | `error[E0277]: the trait bound '(&TensorBase<Storage<_, f64, _>, _>, Option<f64>): MatrixRankAPI<_>' is not satisfied` |
| 17 | `pinv((&a_f64, Some(1e-8_f64)))` | `E0277` | `error[E0277]: the trait bound '(&TensorBase<Storage<_, f64, _>, _>, Option<f64>): PinvAPI<_>' is not satisfied` |
| 18 | `matrix_rank((&a_f64, &r64))` (tolerance by reference) | `E0277` | `error[E0277]: the trait bound '(&TensorBase<Storage<DataOwned<_>, f64, _>, _>, _): MatrixRankAPI<_>' is not satisfied` |
| 19 | `matrix_rank((&a_f64, r64.view()))` (tensor view as tolerance) | `E0277` | `error[E0277]: the trait bound '(&TensorBase<Storage<DataOwned<_>, f64, _>, _>, _): MatrixRankAPI<_>' is not satisfied` |
| 20 | `pinv((&a_f64, &r64))` (tolerance by reference) | `E0277` | `error[E0277]: the trait bound '(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, _): PinvAPI<_>' is not satisfied` |
| 21 | `matrix_rank((&a_f64, 0.0_f64, 1e-8_f64))` (3-tuple) | `E0277` | `error[E0277]: the trait bound '(&TensorBase<Storage<_, f64, _>, _>, f64, f64): MatrixRankAPI<_>' is not satisfied` |
| 22 | `pinv(a_b_mut.view_mut())` on `DeviceOpenBLAS` | `E0277` | `error[E0277]: the trait bound 'TensorBase<Storage<DataMut<'_, Vec<f64>>, f64, _>, _>: PinvAPI<_>' is not satisfied` |
| 23 | `pinv((a_b_mut.view_mut(), 0.0_f64, 1e-8_f64))` on `DeviceOpenBLAS` | `E0277` | `error[E0277]: the trait bound '(TensorBase<Storage<DataMut<'_, _>, f64, _>, _>, f64, f64): PinvAPI<_>' is not satisfied` |
| 24 | `matrix_rank(a_f_mut.view_mut())` on `DeviceFaer` | `E0277` | `error[E0277]: the trait bound 'TensorBase<Storage<DataMut<'_, _>, f64, _>, _>: MatrixRankAPI<_>' is not satisfied` |
| 25 | `matrix_rank((&a_f32, r64_typed))` where `let r64_typed: f64 = 1e-9` | `E0271` | `error[E0271]: type mismatch resolving '<f32 as ComplexField>::Real == f64'` |

The full compiler log is `/tmp/l2c_cf2.log` (outside the repo; produced by a
temporary `tests/tmp_l2c.rs` that only used `rstsr::prelude::*`, `MatrixRankRtol`,
`PinvRtol` and (deliberately) `rstsr::prelude::linalg::PinvResult`; the command was
`cargo test -p rstsr-linalg-traits --test tmp_l2c --release --features faer --no-run`).
The file was deleted after the probe.

#### Representative full error blocks

Case 1: `PinvResult` import (E0432)

```text
error[E0432]: unresolved import `rstsr::prelude::linalg::PinvResult`
 --> rstsr-linalg-traits/tests/tmp_l2c.rs:6:5
  |
6 | use rstsr::prelude::linalg::PinvResult;
  |     ^^^^^^^^^^^^^^^^^^^^^^^^----------
  |                             |
  |                             no `PinvResult` in `prelude::linalg`
  |
help: a similar name exists in the module
  |
6 - use rstsr::prelude::linalg::PinvResult;
6 + use rstsr::prelude::linalg::EigResult;
  |
help: consider importing this struct instead
  |
6 - use rstsr::prelude::linalg::PinvResult;
6 + use rstsr_linalg_traits::traits_def::PinvResult;
  |
```

Case 2: `lstsq` on `DeviceFaer` (E0277)

```text
error[E0277]: the trait bound `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, _): LstsqAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:22:31
    |
 22 |     let _ = rt::linalg::lstsq((&a_f, &b_b));
    |             ----------------- ^^^^^^^^^^^^ the trait `LstsqAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, DeviceFaer>, _>, _)`
    |             |
    |             required by a bound introduced by this call
    |
    = help: the following other types implement trait `LstsqAPI<Inp>`:
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, &TensorBase<_, D2>)
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, TensorBase<_, D2>)
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, TensorBase<_, D2>)
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, TensorBase<_, D2>)
              (TensorBase<Storage<DataMut<'_, Vec<T>>, T, DeviceOpenBLAS>, D1>, &_)
              (TensorBase<Storage<DataMut<'_, Vec<T>>, T, DeviceOpenBLAS>, D1>, _)
              (TensorBase<Storage<DataMut<'_, Vec<T>>, T, DeviceOpenBLAS>, D1>, _)
              (TensorBase<Storage<DataMut<'_, Vec<T>>, T, DeviceOpenBLAS>, D1>, _)
            and 24 others
note: required by a bound in `rstsr::prelude::linalg::lstsq`
   --> rstsr-linalg-traits/src/traits_def.rs:159:5
    |
159 |      [LstsqAPI          ] [lstsq           ] [lstsq_f           ] [];
    |  _____^
160 | |    [LuAPI             ] [lu              ] [lu_f             ] [#[doc = include_str!("docs/lu.md")]];
161 | |    [LuFactorAPI       ] [lu_factor       ] [lu_factor_f       ] [#[doc = include_str!("docs/lu_factor.md")]];
162 | |    [LuSolveAPI        ] [lu_solve        ] [lu_solve_f        ] [#[doc = include_str!("docs/lu_solve.md")]];
...   |
184 | |     where
185 | |         Args: LinalgAPI<Inp>,
    | |____________________________^ required by this bound in `lstsq`
    = note: the full name for the type has been written to '/home/a/rstsr_pack/rstsr/target/release/build/rstsr-linalg-traits/30a26ab52757aa7f/out/tmp_l2c-30a26ab52757aa7f.long-type-15012772557685998057.txt'
    = note: consider using `--verbose` to print the full type name to the console
```

Case 8: 2-tuple `pinv` on `DeviceOpenBLAS` (E0277)

```text
error[E0277]: the trait bound `(&TensorBase<Storage<DataOwned<_>, f64, _>, _>, f64): PinvAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:37:30
    |
 37 |     let _ = rt::linalg::pinv((&a_b, 1e-8_f64));
    |             ---------------- ^^^^^^^^^^^^^^^^ the trait `PinvAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, f64)`
    |             |
    |             required by a bound introduced by this call
    |
    = help: the following other types implement trait `PinvAPI<Inp>`:
              `(&TensorBase<rstsr_core::storage::device::Storage<R, T, rstsr::prelude::DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataRef<'_, Vec<T>>, T, DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(&TensorBase<Storage<R, T, DeviceFaer>, D>, _, _)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(&TensorBase<Storage<R, T, DeviceOpenBLAS>, D>, _, _)` implements `PinvAPI<rstsr::prelude::DeviceOpenBLAS>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceFaer>, D>, _, _)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceOpenBLAS>, D>, _, _)` implements `PinvAPI<rstsr::prelude::DeviceOpenBLAS>`
              `(TensorBase<Storage<DataRef<'_, Vec<T>>, T, DeviceFaer>, D>, _, _)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataRef<'_, Vec<T>>, T, DeviceOpenBLAS>, D>, _, _)` implements `PinvAPI<rstsr::prelude::DeviceOpenBLAS>`
note: required by a bound in `rstsr::prelude::linalg::pinv`
   --> rstsr-linalg-traits/src/traits_def.rs:166:5
    |
166 |      [PinvAPI           ] [pinv            ] [pinv_f            ] [];
    |  _____^
167 | |    [QrAPI             ] [qr              ] [qr_f              ] [#[doc = include_str!("docs/qr.md")]];
168 | |    [SchurAPI          ] [schur           ] [schur_f           ] [];
169 | |    [SLogDetAPI        ] [slogdet         ] [slogdet_f         ] [#[doc = include_str!("docs/slogdet.md")]];
...   |
184 | |     where
185 | |         Args: LinalgAPI<Inp>,
    | |____________________________^ required by this bound in `pinv`
    = note: the full name for the type has been written to '/home/a/rstsr_pack/rstsr/target/release/build/rstsr-linalg-traits/30a26ab52757aa7f/out/tmp_l2c-30a26ab52757aa7f.long-type-14613678706274746054.txt'
    = note: consider using `--verbose` to print the full type name to the console
```

#### Abbreviated blocks for the remaining cases

Each block below keeps the error header, the source location, and the first help/note
lines; the `-->` paths are `rstsr-linalg-traits/tests/tmp_l2c.rs`.

Case 3: `lstsq((&a_cpu, &b_cpu))` on `DeviceCpuSerial`

```text
error[E0277]: the trait bound `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, _): LstsqAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:27:31
    |
 27 |     let _ = rt::linalg::lstsq((&a_cpu, &b_cpu));
    |             ----------------- ^^^^^^^^^^^^^^^^ the trait `LstsqAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, _)`
    |             |
    |             required by a bound introduced by this call
    |
    = help: the following other types implement trait `LstsqAPI<Inp>`:
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, &TensorBase<_, D2>)
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, TensorBase<_, D2>)
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, TensorBase<_, D2>)
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, TensorBase<_, D2>)
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 4: `lstsq((&a, &b, None::<f64>))`

```text
error[E0277]: the trait bound `(&TensorBase<Storage<_, f64, _>, _>, _, Option<f64>): LstsqAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:29:31
    |
 29 |     let _ = rt::linalg::lstsq((&a_b, &b_b, None::<f64>));
    |             ----------------- ^^^^^^^^^^^^^^^^^^^^^^^^^ unsatisfied trait bound
    |             |
    |             required by a bound introduced by this call
    |
    = help: the trait `LstsqAPI<rstsr::prelude::DeviceOpenBLAS>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, _, Option<f64>)`
    = help: the following other types implement trait `LstsqAPI<Inp>`:
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, &TensorBase<_, D2>)
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, TensorBase<_, D2>)
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, TensorBase<_, D2>)
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 5: `lstsq((&a, &b, 1e-8_f64, 0.0_f64))` (4-tuple)

```text
error[E0277]: the trait bound `(&TensorBase<Storage<_, f64, _>, _>, _, f64, f64): LstsqAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:31:31
    |
 31 |     let _ = rt::linalg::lstsq((&a_b, &b_b, 1e-8_f64, 0.0_f64));
    |             ----------------- ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ the trait `LstsqAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, _, f64, f64)`
    |             |
    |             required by a bound introduced by this call
    |
    = help: the following other types implement trait `LstsqAPI<Inp>`:
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, &TensorBase<_, D2>)
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, TensorBase<_, D2>)
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, TensorBase<_, D2>)
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, TensorBase<_, D2>)
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 6: `lstsq((&a, &b, "gelsd"))` (driver string)

```text
error[E0277]: the trait bound `(&TensorBase<Storage<DataOwned<_>, f64, _>, _>, _, _): LstsqAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:32:31
    |
 32 |     let _ = rt::linalg::lstsq((&a_b, &b_b, "gelsd"));
    |             ----------------- ^^^^^^^^^^^^^^^^^^^^^ the trait `LstsqAPI<rstsr::prelude::DeviceOpenBLAS>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, _, _)`
    |             |
    |             required by a bound introduced by this call
    |
    = help: the following other types implement trait `LstsqAPI<Inp>`:
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, &TensorBase<_, D2>)
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, TensorBase<_, D2>)
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, TensorBase<_, D2>)
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, TensorBase<_, D2>)
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 7: `lstsq((&a_f64, &b_f64, 1e-8_f32))` (f32 rcond for f64 input)

```text
error[E0277]: the trait bound `(&TensorBase<Storage<DataOwned<_>, f64, _>, _>, _, f32): LstsqAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:34:31
    |
 34 |     let _ = rt::linalg::lstsq((&a_b, &b_b, 1e-8_f32));
    |             ----------------- ^^^^^^^^^^^^^^^^^^^^^^ the trait `LstsqAPI<rstsr::prelude::DeviceOpenBLAS>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, _, f32)`
    |             |
    |             required by a bound introduced by this call
    |
    = help: the following other types implement trait `LstsqAPI<Inp>`:
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, &TensorBase<_, D2>)
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, TensorBase<_, D2>)
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, TensorBase<_, D2>)
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, TensorBase<_, D2>)
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 9: `pinv((&a_b, PinvRtol::<f64, DeviceOpenBLAS>::Float(1e-8)))` on `DeviceOpenBLAS`

```text
error[E0277]: the trait bound `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, _): PinvAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:38:30
    |
 38 |     let _ = rt::linalg::pinv((&a_b, PinvRtol::<f64, DeviceOpenBLAS>::Float(1e-8)));
    |             ---------------- ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ the trait `PinvAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, DeviceOpenBLAS>, _>, _)`
    |             |
    |             required by a bound introduced by this call
    |
    = help: the following other types implement trait `PinvAPI<Inp>`:
              `(&TensorBase<rstsr_core::storage::device::Storage<R, T, rstsr::prelude::DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataRef<'_, Vec<T>>, T, DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(&TensorBase<Storage<R, T, DeviceFaer>, D>, _, _)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 10: `pinv((&a_b, ()))` on `DeviceOpenBLAS`

```text
error[E0277]: the trait bound `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, ()): PinvAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:39:30
    |
 39 |     let _ = rt::linalg::pinv((&a_b, ()));
    |             ---------------- ^^^^^^^^^^ the trait `PinvAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, ())`
    |             |
    |             required by a bound introduced by this call
    |
    = help: the following other types implement trait `PinvAPI<Inp>`:
              `(&TensorBase<rstsr_core::storage::device::Storage<R, T, rstsr::prelude::DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataRef<'_, Vec<T>>, T, DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(&TensorBase<Storage<R, T, DeviceFaer>, D>, _, _)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 11: `matrix_rank((&a_f32, 1e-9_f64))` (f64 literal on f32 input)

```text
error[E0271]: type mismatch resolving `<f32 as ComplexField>::Real == f64`
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:42:37
    |
 42 |     let _ = rt::linalg::matrix_rank((&a32, 1e-9_f64));
    |             ----------------------- ^^^^^^^^^^^^^^^^ expected `f64`, found `f32`
    |             |
    |             required by a bound introduced by this call
    |
    = note: required for `(&TensorBase<Storage<DataOwned<Vec<f32>>, f32, DeviceFaer>, _>, f64)` to implement `MatrixRankAPI<rstsr::prelude::DeviceFaer>`
note: required by a bound in `rstsr::prelude::linalg::matrix_rank`
   --> rstsr-linalg-traits/src/traits_def.rs:165:5
    |
165 |      [MatrixRankAPI     ] [matrix_rank     ] [matrix_rank_f     ] [];
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 12: `pinv((&a_f32, 1e-9_f64))` (f64 literal on f32 input)

```text
error[E0277]: the trait bound `(&TensorBase<Storage<DataOwned<_>, f32, _>, _>, f64): PinvAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:43:30
    |
 43 |     let _ = rt::linalg::pinv((&a32, 1e-9_f64));
    |             ---------------- ^^^^^^^^^^^^^^^^ the trait `PinvAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f32>>, f32, DeviceFaer>, _>, f64)`
    |             |
    |             required by a bound introduced by this call
    |
    = help: the following other types implement trait `PinvAPI<Inp>`:
              `(&TensorBase<rstsr_core::storage::device::Storage<R, T, rstsr::prelude::DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataRef<'_, Vec<T>>, T, DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(&TensorBase<Storage<R, T, DeviceFaer>, D>, _, _)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 13: `matrix_rank((&a_f64, 1e-8_f32))` (f32 scalar on f64 input)

```text
error[E0271]: type mismatch resolving `<f64 as ComplexField>::Real == f32`
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:45:37
    |
 45 |     let _ = rt::linalg::matrix_rank((&a_f, 1e-8_f32));
    |             ----------------------- ^^^^^^^^^^^^^^^^ expected `f32`, found `f64`
    |             |
    |             required by a bound introduced by this call
    |
    = note: required for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, DeviceFaer>, _>, f32)` to implement `MatrixRankAPI<rstsr::prelude::DeviceFaer>`
note: required by a bound in `rstsr::prelude::linalg::matrix_rank`
   --> rstsr-linalg-traits/src/traits_def.rs:165:5
    |
165 |      [MatrixRankAPI     ] [matrix_rank     ] [matrix_rank_f     ] [];
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 14: `pinv((&a_f64, 1e-8_f32))` (f32 scalar on f64 input)

```text
error[E0277]: the trait bound `(&TensorBase<Storage<DataOwned<_>, f64, _>, _>, f32): PinvAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:46:30
    |
 46 |     let _ = rt::linalg::pinv((&a_f, 1e-8_f32));
    |             ---------------- ^^^^^^^^^^^^^^^^ the trait `PinvAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, DeviceFaer>, _>, f32)`
    |             |
    |             required by a bound introduced by this call
    |
    = help: the following other types implement trait `PinvAPI<Inp>`:
              `(&TensorBase<rstsr_core::storage::device::Storage<R, T, rstsr::prelude::DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataRef<'_, Vec<T>>, T, DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(&TensorBase<Storage<R, T, DeviceFaer>, D>, _, _)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 15: `matrix_rank((&a_f32, MatrixRankRtol::<f64, DeviceFaer>::Float(1e-8)))`

```text
error[E0271]: type mismatch resolving `<f32 as ComplexField>::Real == f64`
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:47:37
    |
 47 |     let _ = rt::linalg::matrix_rank((&a32, MatrixRankRtol::<f64, DeviceFaer>::Float(1e-8)));
    |             ----------------------- ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ expected `f64`, found `f32`
    |             |
    |             required by a bound introduced by this call
    |
    = note: required for `(&TensorBase<Storage<DataOwned<Vec<f32>>, f32, DeviceFaer>, _>, _)` to implement `MatrixRankAPI<rstsr::prelude::DeviceFaer>`
note: required by a bound in `rstsr::prelude::linalg::matrix_rank`
   --> rstsr-linalg-traits/src/traits_def.rs:165:5
    |
165 |      [MatrixRankAPI     ] [matrix_rank     ] [matrix_rank_f     ] [];
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 16: `matrix_rank((&a_f64, Some(1e-8_f64)))`

```text
error[E0277]: the trait bound `(&TensorBase<Storage<_, f64, _>, _>, Option<f64>): MatrixRankAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:49:37
    |
 49 |     let _ = rt::linalg::matrix_rank((&a_f, Some(1e-8_f64)));
    |             ----------------------- ^^^^^^^^^^^^^^^^^^^^^^ the trait `MatrixRankAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, Option<f64>)`
    |             |
    |             required by a bound introduced by this call
    |
    = help: the following other types implement trait `MatrixRankAPI<Inp>`:
              `(&TensorBase<rstsr_core::storage::device::Storage<R, T, rstsr::prelude::DeviceFaer>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceFaer>`
              `(&TensorBase<Storage<R, T, DeviceOpenBLAS>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceOpenBLAS>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceFaer>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceOpenBLAS>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceOpenBLAS>`
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 17: `pinv((&a_f64, Some(1e-8_f64)))`

```text
error[E0277]: the trait bound `(&TensorBase<Storage<_, f64, _>, _>, Option<f64>): PinvAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:50:30
    |
 50 |     let _ = rt::linalg::pinv((&a_f, Some(1e-8_f64)));
    |             ---------------- ^^^^^^^^^^^^^^^^^^^^^^ the trait `PinvAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, Option<f64>)`
    |             |
    |             required by a bound introduced by this call
    |
    = help: the following other types implement trait `PinvAPI<Inp>`:
              `(&TensorBase<rstsr_core::storage::device::Storage<R, T, rstsr::prelude::DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataRef<'_, Vec<T>>, T, DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(&TensorBase<Storage<R, T, DeviceFaer>, D>, _, _)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 18: `matrix_rank((&a_f64, &r64))` (tolerance by reference)

```text
error[E0277]: the trait bound `(&TensorBase<Storage<DataOwned<_>, f64, _>, _>, _): MatrixRankAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:52:37
    |
 52 |     let _ = rt::linalg::matrix_rank((&a_f, &r64));
    |             ----------------------- ^^^^^^^^^^^^ the trait `MatrixRankAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, DeviceFaer>, _>, _)`
    |             |
    |             required by a bound introduced by this call
    |
    = help: the following other types implement trait `MatrixRankAPI<Inp>`:
              `(&TensorBase<rstsr_core::storage::device::Storage<R, T, rstsr::prelude::DeviceFaer>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceFaer>`
              `(&TensorBase<Storage<R, T, DeviceOpenBLAS>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceOpenBLAS>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceFaer>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceOpenBLAS>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceOpenBLAS>`
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 19: `matrix_rank((&a_f64, r64.view()))` (tensor view as tolerance)

```text
error[E0277]: the trait bound `(&TensorBase<Storage<DataOwned<_>, f64, _>, _>, _): MatrixRankAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:53:37
    |
 53 |     let _ = rt::linalg::matrix_rank((&a_f, r64.view()));
    |             ----------------------- ^^^^^^^^^^^^^^^^^^ the trait `MatrixRankAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, DeviceFaer>, _>, _)`
    |             |
    |             required by a bound introduced by this call
    |
    = help: the following other types implement trait `MatrixRankAPI<Inp>`:
              `(&TensorBase<rstsr_core::storage::device::Storage<R, T, rstsr::prelude::DeviceFaer>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceFaer>`
              `(&TensorBase<Storage<R, T, DeviceOpenBLAS>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceOpenBLAS>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceFaer>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceOpenBLAS>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceOpenBLAS>`
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 20: `pinv((&a_f64, &r64))` (tolerance by reference)

```text
error[E0277]: the trait bound `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, _): PinvAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:54:30
    |
 54 |     let _ = rt::linalg::pinv((&a_f, &r64));
    |             ---------------- ^^^^^^^^^^^^ the trait `PinvAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, DeviceFaer>, _>, _)`
    |             |
    |             required by a bound introduced by this call
    |
    = help: the following other types implement trait `PinvAPI<Inp>`:
              `(&TensorBase<rstsr_core::storage::device::Storage<R, T, rstsr::prelude::DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataRef<'_, Vec<T>>, T, DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(&TensorBase<Storage<R, T, DeviceFaer>, D>, _, _)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 21: `matrix_rank((&a_f64, 0.0_f64, 1e-8_f64))` (3-tuple)

```text
error[E0277]: the trait bound `(&TensorBase<Storage<_, f64, _>, _>, f64, f64): MatrixRankAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:56:37
    |
 56 |     let _ = rt::linalg::matrix_rank((&a_f, 0.0_f64, 1e-8_f64));
    |             ----------------------- ^^^^^^^^^^^^^^^^^^^^^^^^^ the trait `MatrixRankAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, f64, f64)`
    |             |
    |             required by a bound introduced by this call
    |
    = help: the following other types implement trait `MatrixRankAPI<Inp>`:
              `(&TensorBase<rstsr_core::storage::device::Storage<R, T, rstsr::prelude::DeviceFaer>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceFaer>`
              `(&TensorBase<Storage<R, T, DeviceOpenBLAS>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceOpenBLAS>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceFaer>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceOpenBLAS>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceOpenBLAS>`
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 22: `pinv(a_b_mut.view_mut())` on `DeviceOpenBLAS`

```text
error[E0277]: the trait bound `TensorBase<Storage<DataMut<'_, Vec<f64>>, f64, _>, _>: PinvAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:59:30
    |
 59 |     let _ = rt::linalg::pinv(a_b_mut.view_mut());
    |             ---------------- ^^^^^^^^^^^^^^^^^^ the trait `PinvAPI<_>` is not implemented for `TensorBase<Storage<DataMut<'_, Vec<f64>>, f64, DeviceOpenBLAS>, _>`
    |             |
    |             required by a bound introduced by this call
    |
note: required by a bound in `rstsr::prelude::linalg::pinv`
   --> rstsr-linalg-traits/src/traits_def.rs:166:5
    |
166 |      [PinvAPI           ] [pinv            ] [pinv_f            ] [];
    |  _____^
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 23: `pinv((a_b_mut.view_mut(), 0.0_f64, 1e-8_f64))` on `DeviceOpenBLAS`

```text
error[E0277]: the trait bound `(TensorBase<Storage<DataMut<'_, _>, f64, _>, _>, f64, f64): PinvAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:60:30
    |
 60 |     let _ = rt::linalg::pinv((a_b_mut.view_mut(), 0.0_f64, 1e-8_f64));
    |             ---------------- ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ the trait `PinvAPI<_>` is not implemented for `(TensorBase<Storage<DataMut<'_, Vec<f64>>, f64, _>, _>, f64, f64)`
    |             |
    |             required by a bound introduced by this call
    |
    = help: the following other types implement trait `PinvAPI<Inp>`:
              `(&TensorBase<rstsr_core::storage::device::Storage<R, T, rstsr::prelude::DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataRef<'_, Vec<T>>, T, DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(&TensorBase<Storage<R, T, DeviceFaer>, D>, _, _)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 24: `matrix_rank(a_f_mut.view_mut())` on `DeviceFaer`

```text
error[E0277]: the trait bound `TensorBase<Storage<DataMut<'_, _>, f64, _>, _>: MatrixRankAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:62:37
    |
 62 |     let _ = rt::linalg::matrix_rank(a_f_mut.view_mut());
    |             ----------------------- ^^^^^^^^^^^^^^^^^^ the trait `MatrixRankAPI<_>` is not implemented for `TensorBase<Storage<DataMut<'_, Vec<f64>>, f64, DeviceFaer>, _>`
    |             |
    |             required by a bound introduced by this call
    |
note: required by a bound in `rstsr::prelude::linalg::matrix_rank`
   --> rstsr-linalg-traits/src/traits_def.rs:165:5
    |
165 |      [MatrixRankAPI     ] [matrix_rank     ] [matrix_rank_f     ] [];
    |  _____^
... (truncated; full block in /tmp/l2c_cf2.log)
```

Case 25: `matrix_rank((&a_f32, r64_typed))` where `let r64_typed: f64 = 1e-9`

```text
error[E0271]: type mismatch resolving `<f32 as ComplexField>::Real == f64`
   --> rstsr-linalg-traits/tests/tmp_l2c.rs:65:37
    |
 65 |     let _ = rt::linalg::matrix_rank((&a32, r64_typed));
    |             ----------------------- ^^^^^^^^^^^^^^^^^ expected `f64`, found `f32`
    |             |
    |             required by a bound introduced by this call
    |
    = note: required for `(&TensorBase<Storage<DataOwned<Vec<f32>>, f32, DeviceFaer>, _>, f64)` to implement `MatrixRankAPI<rstsr::prelude::DeviceFaer>`
note: required by a bound in `rstsr::prelude::linalg::matrix_rank`
   --> rstsr-linalg-traits/src/traits_def.rs:165:5
    |
165 |      [MatrixRankAPI     ] [matrix_rank     ] [matrix_rank_f     ] [];
... (truncated; full block in /tmp/l2c_cf2.log)
```

Notes:

- The E0277 trait bounds are the practical "form support" reference: a Faer
  input never satisfies `LstsqAPI`, a 2-tuple `pinv` with a scalar is only
  implemented for `DeviceFaer`, and the tolerance types (`MatrixRankRtol`,
  `PinvRtol`, `f32` vs `f64`) are strict.
- **Bare float literals in direct call position do convert by inference**, so
  the following all compile and run (verified):
  `matrix_rank((&a32, 1e-9))`, `pinv((&a32, 1e-3))`, `pinv((&a32, 0.0, 1e-3))`,
  and `lstsq((&a32, &b32, 1e-3))`. What fails is a **typed** `f64` value
  (`let r: f64 = 1e-9;`) or an `f64` literal suffix for an `f32` input. The
  writer's `MatrixRankRtol` / `PinvRtol` docs state this correctly; a generic
  "a bare `1e-8` is `f64` and does not convert" sentence would be inaccurate
  for direct literals.
- The `PinvResult` E0432 is the only prelude/export gap found in these three
  families: `LstsqResult`, `MatrixRankRtol`, `PinvRtol` and the function names
  resolve through `rstsr::prelude::linalg` / `rt::linalg`, but `PinvResult`
  does not. The working import is `rstsr_linalg_traits::traits_def::PinvResult`
  (rustc's own suggestion). Field access and `let r = rt::linalg::pinv(&a)`
  work without naming the type.

### 6.2 Runtime errors and accepted non-errors

Runtime error bodies were captured in `/tmp/l2c_errors.log` with both devices
and both orders, by calling the `_f` forms. Exact strings (source paths and
line numbers are as of this run and may move when source files change; the
doc twin tests assert only the error **variant** plus a stable substring
such as `"must broadcast to the batch shape"` or `"rcond must not be NaN"`):

| Family | Condition (also covered by the tests) | Variant | Captured `err.inner` |
| --- | --- | --- | --- |
| `lstsq` | 1-D `a` | `InvalidLayout` | `rstsr-linalg-traits/src/stack.rs:273: Error::InvalidLayout : lstsq: a must be at least 2-D, got 1 : ndim_a >= 2` |
| `lstsq` | `b` row count ≠ `M` | `InvalidLayout` | `rstsr-linalg-traits/src/stack.rs:164: Error::InvalidLayout : lstsq: b's row dimension must match a, got 2 vs 3 : inner_b[0] = 2 not equal to m = 3` |
| `lstsq` | `b` rank incompatible with `a` | `InvalidLayout` | `rstsr-linalg-traits/src/stack.rs:157: Error::InvalidLayout : lstsq: b must be (..., M, K) or (..., M) for a's rank, got b of rank 3 for a of rank 2 : matches!(inner_ndim_b, Some(1..=2))` |
| `lstsq` | batch shapes not broadcastable | `InvalidLayout` | `rstsr-common/src/layout/broadcast.rs:70: Error::InvalidLayout : Broadcasting failed. : d1 = 2 not equal to d2 = 3` |
| `lstsq` | `rcond = NaN` | `InvalidValue` | `crates-device/rstsr-openblas/src/linalg_auto_impl/lstsq.rs:63: Error::InvalidValue : lstsq: rcond must not be NaN` |
| `matrix_rank` | 1-D input, OpenBLAS | `InvalidLayout` | `rstsr-linalg-traits/src/stack.rs:21: Error::InvalidLayout : linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim` |
| `matrix_rank` | 1-D input, Faer | `InvalidLayout` | `rstsr-linalg-traits/src/faer_impl/batch.rs:40: Error::InvalidLayout : linalg: expected at least 2 dimensions, got 1 : ndim >= 2` |
| `matrix_rank` | array tolerance on another device (also for empty input) | `DeviceMismatch` | OpenBLAS: `crates-device/rstsr-openblas/src/linalg_auto_impl/matrix_rank.rs:47: Error::DeviceMismatch : matrix_rank: rtol is on a different device : t.device().same_device(&device)`; Faer: `rstsr-linalg-traits/src/faer_impl/matrix_rank.rs:53: Error::DeviceMismatch : matrix_rank: rtol is on a different device : t.device().same_device(&device)` |
| `matrix_rank` | array tolerance shape does not broadcast to batch | `InvalidLayout` | both devices: `rstsr-common/src/layout/broadcast.rs:70: Error::InvalidLayout : Broadcasting failed. : d1 = 3 not equal to d2 = 2` |
| `matrix_rank` | single matrix with array tolerance shape `[1]` | `InvalidLayout` | OpenBLAS: `crates-device/rstsr-openblas/src/linalg_auto_impl/matrix_rank.rs:49: Error::InvalidLayout : matrix_rank: rtol shape [1] must broadcast to the batch shape [] : shape.as_slice() = [1] not equal to batch_shape.as_slice() = []`; Faer: `rstsr-core/src/tensor/manipulation/broadcast.rs:452: Error::InvalidLayout : Cannot broadcast to a shape with fewer dimensions or incompatible size. : shape.as_ref() = [1] not equal to shape2.as_ref() = []` |
| `pinv` | 1-D input, OpenBLAS | `InvalidLayout` | `rstsr-linalg-traits/src/stack.rs:43: Error::InvalidLayout : linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim` |
| `pinv` | 1-D input, Faer | `InvalidLayout` | `rstsr-linalg-traits/src/faer_impl/batch.rs:40: Error::InvalidLayout : linalg: expected at least 2 dimensions, got 1 : ndim >= 2` |
| `pinv` | array tolerance on another device (Faer; also for empty input) | `DeviceMismatch` | `rstsr-linalg-traits/src/faer_impl/pinv.rs:99: Error::DeviceMismatch : pinv: rtol is on a different device : t.device().same_device(&device)` |
| `pinv` | array tolerance shape does not broadcast to batch (Faer) | `InvalidLayout` | `rstsr-common/src/layout/broadcast.rs:70: Error::InvalidLayout : Broadcasting failed. : d1 = 3 not equal to d2 = 2` |
| `pinv` | single matrix with array tolerance shape `[1]` (Faer) | `InvalidLayout` | `rstsr-core/src/tensor/manipulation/broadcast.rs:452: Error::InvalidLayout : Cannot broadcast to a shape with fewer dimensions or incompatible size. : shape.as_ref() = [1] not equal to shape2.as_ref() = []` |

Additional observations on refusals:

- The same logical error can have **different messages per device**: 1-D
  input (`stack.rs` vs `faer_impl/batch.rs`) and the single-matrix array
  tolerance (dedicated OpenBLAS message vs Faer's generic `broadcast_to`
  failure). Both are `InvalidLayout`; docstrings should describe the rule
  ("an array tolerance must broadcast to the batch shape; use a scalar or 0-d
  tensor for a single matrix"), not one device's wording.
- For a single unbatched matrix, an array tolerance of shape `[0]` is refused
  too (earlier probe, `/tmp/l2c_probe4.log`: OpenBLAS
  `rtol shape [0] must broadcast to the batch shape []`, Faer
  `shape.as_ref() = [0] not equal to shape2.as_ref() = []`). Only a 0-d tensor
  or a scalar applies to an unbatched matrix.
- An empty input does **not** skip validation: with an empty batch `[0, 2, 2]`
  plus a tolerance on another device, both devices return `DeviceMismatch`;
  an explicit shape mismatch is also checked up front. (Faer's documented
  zero-size-matrix-axis shortcut is about the later `broadcast_to` call, not
  the device check.)
- `matrix_rank` and `pinv` have **no mutable-view input form** (E0277 for
  `view_mut()`), unlike `lstsq`'s `a`.
- `lstsq` has no Faer or `DeviceCpuSerial` implementation at all; this is a
  compile-time capability gap, not a runtime error.

Accepted values that are **not** errors (all asserted; this is important for
the "Errors" sections of the docstrings):

| Function | Value | Result |
| --- | --- | --- |
| `lstsq` | `rcond = +inf` | accepted; clamped like a large `rcond`; rank 3 on the graded matrix, same `x`/residual as default |
| `lstsq` | `rcond = 0`, `-1`, `1`, `2` | accepted; LAPACK clamps to its default; all gave rank 3 and the default `x`/residual |
| `lstsq` | `rcond = NaN` | **error** `InvalidValue` (only `lstsq` rejects a non-finite tolerance) |
| `matrix_rank` | scalar `rtol = NaN` or `+inf` | accepted; rank 0 |
| `matrix_rank` | scalar `rtol = -inf` | accepted; all singular values kept (rank 2 on `diag(2,4)` / `diag(1,1e-8)`) |
| `pinv` (Faer 2-tuple and OpenBLAS 3-tuple) | `rtol = NaN` or `+inf` | accepted; rank 0 and an all-zero pseudoinverse |
| `pinv` | `rtol = -inf` (and finite `-1`) | accepted; all singular values kept (rank 3; same values as default) |
| `pinv` | `atol = +inf` (OpenBLAS) | accepted; rank 0 and an all-zero pseudoinverse |
| `pinv` / `matrix_rank` | scalar `0.0` on a full-rank matrix | accepted; same as default on `diag(2, 1, 1e-4)` (rank 3) |

Infallible wrappers: `lstsq`, `matrix_rank`, and `pinv` call the `_f` variant
and `rstsr_unwrap()`; the error cases above **panic** in the infallible form
(verified in the `refusals` tests with `catch_unwind`, panic hook silenced; the
boolean `panicked … true` is printed in §5). Docstrings should point users to
`_f` for fallible call sites and describe the infallible form as panicking on
the same errors.

## 7. Surprises, contradictions, and guidance for the writer

Ordered by likely impact on the docstrings. Each item is backed by a test
assertion or a logged probe.

1. **`PinvResult` is missing from the facade prelude.** It resolves as
   `rstsr_linalg_traits::traits_def::PinvResult` only; rustc suggests that
   path. `LstsqResult`, `MatrixRankRtol`, `PinvRtol` are available through
   `rstsr::prelude::linalg`; `rstsr-linalg-traits/src/prelude.rs`
   `rstsr_structs` exports `LstsqResult`, `MatrixRankRtol`, `PinvRtol` but not
   `PinvResult` (checked 01:36). Either the writer mentions the import path in
   the `PinvResult` docstring/examples, or the integrator adds the re-export;
   until then, examples should avoid naming `PinvResult` (field access needs no
   import).
2. **Infallible forms panic; the `_f` forms return `Result`.** All three
   families follow this, and the twins exercise it. A reader seeing only
   `lstsq`/`matrix_rank`/`pinv` may not expect a panic on bad shape/tolerance;
   the Errors section should say so explicitly.
3. **The default tolerance is dtype- and shape-dependent** (`max(M, N) * eps`):
   - `matrix_rank`: `diag(1, 1e-8)` → default rank 2 in `f64`, **rank 1 in
     `f32`** (`2 * eps_f32 ≈ 2.38e-7 > 1e-8`). With `f32`, `rtol = 1e-7` gives
     rank 1 and `1e-9` gives rank 2.
   - `matrix_rank`: `5000x2` `diag(1, 1e-12)` → default rank 1
     (`5000 * eps ≈ 1.1102230246251565e-12 > 1e-12`); `rtol = 2 * eps`
     (`4.440892098500626e-16`) gives rank 2; `rtol = 5000 * eps` gives rank 1.
   - `pinv`: same formula; on `diag(2, 1, 1e-4)` the default keeps all three.
   - Doc examples that print a rank at the default tolerance should state the
     dtype/formula; a "default tolerance" paragraph should not imply a fixed
     constant, and `f32` examples need correspondingly different thresholds.
4. **Both cutoffs are strict `>`.** `s_i > atol + rtol * s_max` is kept.
   - `matrix_rank((&diag(1, 1e-8), 1e-8_f64))` → rank 1 (exact boundary is
     dropped).
   - `matrix_rank((&a, 1.0_f64))` → rank 0 on every non-zero matrix tested;
     `pinv((&a, 1.0))` → rank 0 and zero pseudoinverse.
   - `rtol = 0` on a rank-deficient matrix is therefore backend-sensitive (see
     next item); `rtol = -1` keeps everything. Docstrings should state the
     strict comparison and recommend a positive tolerance or the default.
5. **Zero tolerance is unsafe on rank-deficient matrices; the default is
   safe.** For `[[1, 2], [2, 4]]`:
   - `matrix_rank(&A)` → 1 and `pinv(&A)` → rank 1 on both devices.
   - With `(atol, rtol) = (0, 0)`: Faer reports rank 1 (`s2` is exactly 0 in
     its SVD), OpenBLAS reports rank 2 (`s2 ≈ 1.04e-16 > 0`). `svdvals`
     illustrates the same divergence: Faer prints `[ 5.000000000000001 0]`,
     OpenBLAS prints `[ 5 0.00000000000000010406136290762199]`.
   - The twins deliberately do **not** assert `(a, 0, 0)` rank on this matrix;
     only the default and explicit positive cutoffs are asserted, with the
     pseudoinverse checked by `allclose` against `A^T / 25`. The writer should
     not claim `rtol = 0` recovers the exact numerical rank; describe it as
     "keeps every singular value the backend reports as > 0".
6. **Non-finite tolerances are accepted by `matrix_rank` and `pinv`, but
   `lstsq` rejects `NaN`.** `lstsq` accepts `+inf` (clamped) and rejects NaN
   with `InvalidValue`; `matrix_rank`/`pinv` accept NaN and ±inf: NaN/+inf
   keep nothing, `-inf` keeps everything. This asymmetry is easy to miss in
   the "Errors" sections that group the three functions.
7. **Array tolerances are batch-shaped, even for a single matrix.**
   `matrix_rank((&a, rt))` and `pinv((&a, rt))`/`pinv((&a, 0, rt))` with a
   tensor `rt` expect `rt` to broadcast to the batch shape. For an unbatched
   single matrix the batch is `[]`, so an array of shape `[1]` (or `[0]`) is
   refused; only a 0-d tensor (e.g. `rt::from_scalar(1e-7, &device)`) or a
   scalar works. On OpenBLAS (which has no 2-tuple form) only the 3-tuple
   scalar exists. For a zero-size matrix axis on Faer this is relaxed for an
   unbatched input; see item 8.
8. **Device mismatch / shape validation happens even for empty inputs**, and
   the messages for the same failure differ by device (see §6.2). One corner
   differs (probe10, `/tmp/l2c_probe10.log`): on `DeviceFaer`, an **unbatched**
   (batch `[]`) input with a zero-size matrix axis returns rank 0 / zero pinv
   **before** the array tolerance shape is materialized, so an array tolerance
   of any shape (`[1]`, `[2]`, `[3]`) is silently accepted there:
   `matrix_rank_f((&z0x3, rtol[2]))` and `pinv_f((&z0x3, rtol[2]))` are `Ok`
   (rank 0, shape `[3, 0]` for pinv). The device check still runs (a tolerance
   on another device errors), and with a non-empty batch a shape mismatch is
   reported before the short-circuit: batch `[2,0,3]` + `rtol[3]` errors, as
   does empty batch `[0,2,2]` + `rtol[2]`. On OpenBLAS the equivalent single
   zero-size matrix plus array tolerance `[1]`/`[2]` errors with
   `must broadcast to the batch shape []`, because BLAS has no such shortcut.
   For a non-zero unbatched matrix both devices reject `[1]`/`[2]` (different
   messages) and accept only a scalar or 0-d tensor.
9. **Rank semantics differ between `matrix_rank` and `pinv`/`lstsq`.**
   `matrix_rank` returns a tensor of per-matrix ranks with shape equal to the
   batch shape (single matrix → 0-d `[]`, printed `"2"`), whereas
   `PinvResult.rank` is a `usize` equal to the maximum rank over the stack
   (`[2, 1, 1]` → `2`), and `LstsqResult.rank` is a batch-shaped `usize`
   tensor. For a stack of `diag(2, 1)` and `I`, `matrix_rank` gives
   `[2, 2]` while `pinv(...).rank` gives `2`. Docs should not use "rank"
   interchangeably without these distinctions; `pinv` on a stack cannot report
   per-matrix rank.
10. **Zero-size conventions** (all asserted):
    - `lstsq`: `m = 0` gives `x = zeros (N, K)` (or `(N,)` for vector RHS),
      `residuals` empty (`shape [0]`), `s` empty (`shape [0]`), `rank` 0;
      `n = 0 < m` gives empty `x`, empty `s`, `rank 0`, and `residuals` equal
      to the column sums of squares of `b` (`55` for `b = [1..5]`; `[165, 220]`
      for `1..10` arranged in a `5x2` matrix); an empty batch `[0, 3, 2]` gives
      empty `x`/`residuals`/`s` and `rank` shape `[0]`.
    - `pinv`: a zero-size matrix axis gives an all-zero pseudoinverse of shape
      `(N, M)` per matrix and rank 0; empty batch gives the empty output and
      rank 0; `(2, 3, 0)` RowMajor → `[2, 0, 3]`, `[3, 0, 2]` ColMajor →
      `[0, 3, 2]`.
    - `matrix_rank`: zero-size matrix axes give rank 0 per matrix, with a
      batch-shaped result (single matrix `[]`, batch `[2]` → `[0, 0]`).
    Note `lstsq`'s non-empty residual for `n = 0` (a `0`-column fit leaves
    `b` unexplained) — worth a sentence if the docs mention `m`/`n = 0`.
11. **Residual shape surprises in `lstsq`:**
    - `m <= n`: residual is empty with shape `[0]`, for **both** matrix and
      vector RHS, even though a scalar zero might be expected.
    - `m > n` vector RHS: residual is 0-d (`shape []`, printed as a scalar
      like `25`); matrix RHS residual is 1-D `[25, 1]`.
    - rank-deficient (or `rank < n`): residual entries are `NaN`, not `0` or
      an empty tensor; `x` still has `n` entries. The twin's rank-deficient
      and "graded rcond" tests show `NaN`/`[ NaN NaN]`.
    - `x`'s last axis is squeezed for vector RHS; `s` keeps its `min(M, N)`
      axis; `rank` is batch-shaped.
12. **`rcond` vs `rtol` naming and clamping in `lstsq`.** `lstsq` takes a
    single scalar `rcond` (not `atol`/`rtol`): default `max(M, N) * eps`;
    singular values at or below `rcond * s_max` are dropped; values `<= 0` and
    `>= 1` are clamped by the underlying LAPACK driver (reference LAPACK
    clamps to machine precision; the writer's `LstsqAPI` source comment warns
    some vendor builds may instead count every non-zero singular value). On
    this host, `rcond = 0/-1/1/2` all behaved like the default (rank 3 on the
    graded matrix), which is what the tests assert. `+inf` is accepted; `NaN`
    is an error. This is different from `pinv`/`matrix_rank`'s
    `atol + rtol * s_max` and from their non-rejection of NaN.
13. **RowMajor vs ColMajor changes the result axis order for stacks.**
    - `matrix_rank` shows it bluntly: the same raw data and shape `[2, 2, 3]`
      are two `2x3` matrices under RowMajor and three `2x2` matrices under
      ColMajor, so the ranks tensor is `[2, 1]` (shape `[2]`) vs `[1, 1, 0]`
      (shape `[3]`) — `doc_matrix_rank_paired_orders_faer`.
    - `lstsq` (non-square `3x2` stack): RowMajor `x [2, 2, 3]` (batch, N, K),
      `residuals [2, 3]` (batch, K), `s [2, 2]` (batch, min); ColMajor
      `x [2, 3, 2]` (N, K, batch), `residuals [3, 2]`, `s [2, 2]`. For the
      `2x2` stacks in `doc_lstsq_stack_orders_openblas`, RowMajor residuals
      `[[ 25 4]\n [ 25 4]]` vs ColMajor `[[ 25 25]\n [ 4 4]]`, and `s`
      `[[ 2 1]\n [ 4 2]]` vs `[[ 2 4]\n [ 1 2]]`.
    - `pinv`: RowMajor `(batch, N, M)` (`[2, 2, 3]`); ColMajor `(N, M, batch)`
      (`[2, 3, 2]`).
    - `matrix_rank`: the result is batch-shaped only (no matrix axes), so its
      shape is the same `[batch]` in both orders; the per-matrix order is the
      batch order.
    - Batched vector RHS: RowMajor `x [3, 2]` (batch, N), ColMajor `x [2, 3]`
      (N, batch); `residuals` `[3]`, `s` `[3, 2]` vs `[2, 3]`.
    - Logical values are identical across orders; `rt::allclose` refuses
      cross-device comparisons when order differs, so the twins compare
      scalars for cross-order equality.
    Docstrings with stacked examples must state the axis order (as the writer's
    `PinvRtol`/`MatrixRankRtol` "Order notice" paragraphs do).
14. **Complex `Display` differs between backends.** For `pinv(diag(2, 4i))`:
    Faer prints `[[ 0.5+0i 0+0i]\n [ 0+0i 0-0.25i]]`; OpenBLAS prints
    `[[ 0.5+-0i 0+-0i]\n [ 0+-0i 0-0.25i]]` (the negative-zero imaginary part
    is formatted as `+-0i`). Values are numerically equal (`allclose` and the
    Moore–Penrose identities pass on both). `c64` `lstsq` prints real
    residuals and `s` (`T::Real = f64`). Avoid device-specific complex
    `Display` in prose unless the doc is device-qualified; prefer diagonal real
    examples or `allclose` checks.
15. **Non-diagonal outputs carry SVD noise.** Diagonal matrices are the only
    exact printed examples (the twins use them everywhere a value is asserted
    byte-for-byte); general matrices are asserted via `allclose`, residual
    identity, and the Moore–Penrose identities. Examples that print
    non-diagonal `x` should use `assert!(rt::allclose(…))` rather than exact
    text.
16. **`pinv` on a rank-1 matrix**: default rank 1 on both devices and
    `pinv ≈ A^T / 25`; the printed values are noisy (not asserted), identities
    hold. Good candidate for an `allclose`-style example if needed.
17. **Copied-input caveat for `lstsq` on other backends.** On OpenBLAS
    (RowMajor) in-order mutable `a` is overwritten in place for tall, wide,
    and square non-diagonal matrices (exact before/after in §4); off-order and
    batch-broadcast `a` are copied and left untouched; a diagonal in-order `a`
    is left byte-identical because no reduction is run. `b` is never modified.
    CUDA/HIP copy `a` (source-derived). Phrase the docs as "`a` may be
    overwritten in place for mutable/owned inputs", not "`a` is destroyed".
18. **`lstsq`'s `b` can be a vector or a matrix, but `b`'s rank is tied to
    `a`'s rank**: `b` must be `(..., M)` or `(..., M, K)`; a rank-3 `b` with
    rank-2 `a` gives the `InvalidLayout` in §6.2. A 1-D `a` fails
    `ndim_a >= 2` before any tolerance check; there is no `a`-as-vector form.
19. **`matrix_rank`/`pinv` on `f32` stack with array tolerance** must use
    `f32` values (`rt::asarray((vec![1e-7_f32; 3], [3].c(), &device))`); `f64`
    values give E0271. For a single `f32` matrix, a 0-d `f32` tensor works.
20. **`f32` default-tolerance divergence is silent**: the same `diag(1, 1e-8)`
    gives rank 2 in `f64` and rank 1 in `f32` with no warning. This is the most
    likely source of a doc example that looks inconsistent across dtypes; the
    `f64` example in §8.5 is the safe one, and the `f32` values in §5.2 are
    asserted explicitly.

### 7.1 In-flight docs checked against the captured behavior

The writer's `src/docs/{lstsq,matrix_rank,pinv}.md` were created while I worked
(mtimes 01:32–01:34). I read them (read-only) around 01:37 and compared them
with the captured tests/probes. Most facts match; these are the spots I would
double-check or correct (none are in my files, and I did not edit them):

1. **`pinv.md`, "Numerical notes" — full-rank product claim.** The text says
   "For a full-rank slice the result satisfies `pinv(a) a = I` and
   `a pinv(a) = I` within rounding; for a rank-deficient, tall or wide slice
   it satisfies the four Moore-Penrose conditions." For a **tall full-rank**
   slice (including the doc's own `3x2` example), `pinv(a) a = I_2` holds, but
   `a pinv(a)` is a rank-2 projection of shape `3x3`, not `I_3`; for a wide
   full-rank slice `a pinv(a) = I_M` holds but `pinv(a) a` is a projection.
   The claim should be restricted to square full-rank slices (or "whichever
   product is square"), with the four Moore–Penrose conditions for all shapes.
   The twins assert `pinv % a == I` for the tall `3x2` and the four identities;
   they do not assert `a % pinv == I` for tall.
2. **`pinv.md`, "Numerical notes" — array tolerance on zero-size input.** The
   text says "A zero-size matrix axis returns a zero-filled `N`-by-`M`
   pseudoinverse with `rank = 0` without calling a driver. An array tolerance
   is still validated before that short-circuit." Probe10 does not support the
   second sentence as written: on Faer an **unbatched** zero-size matrix with
   an array tolerance of shape `[1]`, `[2]` or `[3]` returns `Ok(rank=0)`;
   only a device mismatch still errors. With a non-empty batch the shape
   mismatch is reported before the short-circuit (`batch [2,0,3] + rtol[3]`
   errors; `empty batch [0,2,2] + rtol[2]` also errors — for `[0,2,2]` the
   batch shape is `[0]`). Suggested wording: "A device mismatch is always
   reported; on `DeviceFaer` an unbatched zero-size slice skips the
   array-tolerance shape check, so a tolerance shape that does not broadcast
   to an empty batch is not reported there."
3. **`traits_def.rs` (`PinvRtol`/`MatrixRankRtol`) — same caveat.** The caveat
   says "On `DeviceFaer` an input with a zero-size matrix axis returns before
   the tolerance shape is compared with the batch". That holds only for the
   unbatched case (batch `[]`); for `batch [2,0,3] + rtol[3]` the mismatch is
   reported up front. Adding "unbatched" (or "with an empty batch shape") would
   make it match probe10. `matrix_rank.md`/`pinv.md` also say "an array
   tolerance is still validated" without that qualification.
4. **`lstsq.md`, "Returns" — wide vector residual shape.** "residuals has
   shape `[..., K]`, the batch shape for a vector right-hand side, or a
   zero-length axis when `M <= N`." For a **wide vector** RHS the measured
   single-matrix residual shape is `[0]` (batch `[]` plus a zero-length axis),
   not the batch shape; the tall vector RHS case (0-d for one matrix) is
   correct. Suggest stating that the vector-RHS residual is the batch shape
   when `M > N` and the batch shape plus a zero-length axis when `M <= N`.
   (For a batched wide vector RHS I did not measure the axis placement.)
5. **`pinv.md`, "Call forms" — "Every device implements this form".** The
   three-argument form is described as implemented by every device, while the
   "Device support" section says `DeviceCpuSerial` implements none of them.
   "Every device that implements `pinv` (all but `DeviceCpuSerial`)" would be
   consistent.
6. **`pinv.md`/`lstsq.md` device details beyond this host.** The docs state
   CUDA/HIP and non-OpenBLAS CPU BLAS behavior (wide vs tall mutable `a`
   consumption, row scaling, NaN filling, `linalg_check_info`, etc.). This
   batch executed only `DeviceOpenBLAS` and `DeviceFaer` (plus compile probes
   for `DeviceCpuSerial`); those statements must come from the writer's
   source/scouting notes, not from my run.
7. **`PinvResult` export** (item 1 above): `pinv.md`/traits docs can link
   `[PinvResult]` inside the module, but user code still needs
   `rstsr_linalg_traits::traits_def::PinvResult` until the prelude exports it.

## 8. Candidate rustdoc example blocks

Eight candidates below are **rustdoc-ready**: hidden `#` setup/assert lines
compile but are not displayed, visible code is the minimal user code, and the
`// ` lines are the exact stdout captured on this run. They were verified by
pasting each block into a temporary `tests/tmp_l2c.rs` (hidden lines
un-commented, wrapped in `#[test]`), running with the public prelude
`rstsr::prelude::*`, and comparing captured stdout **line-by-line** with the
`// ` comments; all 8 tests passed and all 8 outputs matched
(`/tmp/l2c_examples_run.log`). The temporary file was deleted.

Notes on the blocks:

- All examples use `RowMajor` and `rt::asarray((..., shape, &device))`; the
  shape suffix `.c()` / `.f()` is deliberately omitted because the device
  default order is RowMajor. For `ColMajor` examples, remember result axis
  order for stacks (§7 item 13).
- Exact printed values use diagonal matrices; non-diagonal values should be
  checked with `rt::allclose` instead.
- `ex3` prints only `x` and `rank`; with `rcond = 1e-3` the residuals become
  `NaN` (see §5.1 `doc_lstsq_rcond_openblas`), which the example does not
  print.
- `ex6` relies on the batch-shaped `rtol` array; for a single matrix use a
  scalar or a 0-d tensor (§7 item 7).
- `ex7` could be shown on either backend; Faer is used to show the 2-tuple
  device-independent `pinv(&a)` path. `ex8` uses OpenBLAS to show the
  `(a, atol, rtol)` form.
- The blocks use `DeviceFaer`/`DeviceOpenBLAS` directly and do not name
  `PinvResult`/`LstsqResult`; `PinvResult` is not in the facade prelude (§7
  item 1).

#### 8.1 `lstsq`: tall full-rank system, vector right-hand side

OpenBLAS, `RowMajor`. Prints the solution `x` (vector RHS squeezes the last output axis), the 0-d residual, and the batch-shaped rank.

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 0.0, 0.0, 1.0, 0.0, 0.0], [3, 2].c(), &device));
let b = rt::asarray((vec![4.0_f64, 3.0, 5.0], [3].c(), &device));
let result = rt::linalg::lstsq((&a, &b));
println!("x = {}", result.x);
println!("residual = {}", result.residuals);
println!("rank = {}", result.rank);
// x = [ 2 3]
// residual = 25
// rank = 2
# assert_eq!(format!("x = {}", result.x), "x = [ 2 3]");
# assert_eq!(format!("residual = {}", result.residuals), "residual = 25");
# assert_eq!(format!("rank = {}", result.rank), "rank = 2");
```

#### 8.2 `lstsq`: tall full-rank system, matrix right-hand side

OpenBLAS, `RowMajor`. The residual is a 1-D vector; `x` is `(N, K)`.

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 0.0, 0.0, 1.0, 0.0, 0.0], [3, 2].c(), &device));
let b = rt::asarray((vec![4.0_f64, -2.0, 3.0, 1.0, 5.0, 1.0], [3, 2].c(), &device));
let result = rt::linalg::lstsq((&a, &b));
println!("x =\n{}", result.x);
println!("residuals = {}", result.residuals);
println!("rank = {}", result.rank);
// x =
// [[ 2 -1]
//  [ 3 1]]
// residuals = [ 25 1]
// rank = 2
# assert_eq!(format!("{}", result.x), "[[ 2 -1]\n [ 3 1]]");
# assert_eq!(format!("residuals = {}", result.residuals), "residuals = [ 25 1]");
# assert_eq!(format!("rank = {}", result.rank), "rank = 2");
```

#### 8.3 `lstsq`: graded system and explicit `rcond`

OpenBLAS, `RowMajor`. `a` is `4x3` with singular values `1, 1e-2, 1e-4`; the default cutoff keeps all three, `rcond = 1e-3` drops the last (and makes residuals `NaN`, not printed).

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((
    vec![1.0_f64, 0.0, 0.0, 0.0, 1e-2, 0.0, 0.0, 0.0, 1e-4, 0.0, 0.0, 0.0],
    [4, 3].c(),
    &device,
));
let b = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [4].c(), &device));
let full = rt::linalg::lstsq((&a, &b));
let cut = rt::linalg::lstsq((&a, &b, 1e-3_f64));
println!("default: x = {}, rank = {}", full.x, full.rank);
println!("rtol 1e-3: x = {}, rank = {}", cut.x, cut.rank);
// default: x = [ 1 200 30000], rank = 3
// rtol 1e-3: x = [ 1 200 0], rank = 2
# assert_eq!(format!("default: x = {}, rank = {}", full.x, full.rank), "default: x = [ 1 200 30000], rank = 3");
# assert_eq!(format!("rtol 1e-3: x = {}, rank = {}", cut.x, cut.rank), "rtol 1e-3: x = [ 1 200 0], rank = 2");
```

#### 8.4 `lstsq`: wide system, minimum-norm solution

OpenBLAS, `RowMajor`. For `m <= n` the residual is empty (`shape [0]`), and the null-space component is zero.

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0], [2, 3].c(), &device));
let b = rt::asarray((vec![4.0_f64, 3.0], [2].c(), &device));
let result = rt::linalg::lstsq((&a, &b));
println!("x = {}", result.x);
println!("residuals = {}", result.residuals);
println!("rank = {}", result.rank);
// x = [ 2 3 0]
// residuals = []
// rank = 2
# assert_eq!(format!("x = {}", result.x), "x = [ 2 3 0]");
# assert_eq!(format!("residuals = {}", result.residuals), "residuals = []");
# assert_eq!(format!("rank = {}", result.rank), "rank = 2");
```

#### 8.5 `matrix_rank`: default versus explicit tolerances

Faer, `RowMajor`. `diag(1, 1e-8)`: the default `max(M, N) * eps` keeps the tiny singular value; `rtol = 1e-7` does not (cutoff is strict `>`).

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1e-8], [2, 2].c(), &device));
let full = rt::linalg::matrix_rank(&a);
let loose = rt::linalg::matrix_rank((&a, 1e-7_f64));
println!("default rank = {full}");
println!("rank with rtol 1e-7 = {loose}");
// default rank = 2
// rank with rtol 1e-7 = 1
# assert_eq!(format!("default rank = {full}"), "default rank = 2");
# assert_eq!(format!("rank with rtol 1e-7 = {loose}"), "rank with rtol 1e-7 = 1");
```

#### 8.6 `matrix_rank`: per-matrix array tolerance on a stack

OpenBLAS, `RowMajor`. `rtol` is a tensor of length 3 matching the batch; the ranks tensor has shape `[3]`.

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let stack = rt::asarray((
    vec![1.0_f64, 0.0, 0.0, 1e-8, 1.0, 2.0, 2.0, 4.0, 1.0, 0.0, 0.0, 1.0],
    [3, 2, 2].c(),
    &device,
));
let rtol = rt::asarray((vec![1e-7_f64; 3], [3].c(), &device));
let ranks = rt::linalg::matrix_rank((&stack, rtol));
println!("ranks = {ranks}");
// ranks = [ 1 1 2]
# assert_eq!(format!("ranks = {ranks}"), "ranks = [ 1 1 2]");
```

#### 8.7 `pinv`: tall full-column-rank matrix

Faer, `RowMajor`. The tall `3x2` matrix gives a `2x3` pseudoinverse; `rank` is a scalar `usize`.

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![0.0_f64, 0.0, 2.0, 0.0, 0.0, 4.0], [3, 2].c(), &device));
let result = rt::linalg::pinv(&a);
println!("pinv =\n{}", result.pinv);
println!("rank = {}", result.rank);
// pinv =
// [[ 0 0.5 0]
//  [ 0 0 0.25]]
// rank = 2
# assert_eq!(format!("{}", result.pinv), "[[ 0 0.5 0]\n [ 0 0 0.25]]");
# assert_eq!(format!("rank = {}", result.rank), "rank = 2");
```

#### 8.8 `pinv`: cutoff via `(a, atol, rtol)`

OpenBLAS, `RowMajor`. The default keeps `s = 1e-4`; `(0.0, 1e-3)` cuts it and zeroes the last row/column of the pseudoinverse.

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((
    vec![2.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1e-4],
    [3, 3].c(),
    &device,
));
let default = rt::linalg::pinv(&a);
let cut = rt::linalg::pinv((&a, 0.0_f64, 1e-3_f64));
println!("default rank = {}", default.rank);
println!("rtol 1e-3 rank = {}", cut.rank);
println!("cut pinv =\n{}", cut.pinv);
// default rank = 3
// rtol 1e-3 rank = 2
// cut pinv =
// [[ 0.5 0 0]
//  [ 0 1 0]
//  [ 0 0 0]]
# assert_eq!(format!("default rank = {}", default.rank), "default rank = 3");
# assert_eq!(format!("rtol 1e-3 rank = {}", cut.rank), "rtol 1e-3 rank = 2");
# assert_eq!(format!("{}", cut.pinv), "[[ 0.5 0 0]\n [ 0 1 0]\n [ 0 0 0]]");
```

## 9. Cleanup, repo state, and handoff

- Temporary `rstsr-linalg-traits/tests/tmp_l2c.rs` is **deleted**. The last
  commands affecting the repo were `rustfmt` on `matrix_rank.rs` (for the
  concurrent addition) and the refreshed 34-test run, which wrote only that
  temporary target; the file was then removed. The deliverable files are
  unchanged since the 34-test run in `/tmp/l2c_final.log` (01:40);
  `rustfmt --edition 2021 --check` is clean on them. SHA-256 at handoff:
  `lstsq.rs d6ea42c6…`, `matrix_rank.rs a4d0ca80…`, `pinv.rs 91ccd5b4…`.
- `git status --short` in `/home/a/rstsr_pack/rstsr` at the end (observed
  01:38; no tracked file touched by me):

  ```text
   M rstsr-linalg-traits/src/traits_def.rs
   M rstsr-linalg-traits/tests/doc_draft.rs
  ?? rstsr-linalg-traits/src/docs/eig.md
  ?? rstsr-linalg-traits/src/docs/eigvals.md
  ?? rstsr-linalg-traits/src/docs/lstsq.md
  ?? rstsr-linalg-traits/src/docs/matrix_rank.md
  ?? rstsr-linalg-traits/src/docs/pinv.md
  ?? rstsr-linalg-traits/src/docs/schur.md
  ?? rstsr-linalg-traits/src/docs/svd.md
  ?? rstsr-linalg-traits/src/docs/svdvals.md
  ?? rstsr-linalg-traits/tests/doc_draft/eig.rs
  ?? rstsr-linalg-traits/tests/doc_draft/eigvals.rs
  ?? rstsr-linalg-traits/tests/doc_draft/lstsq.rs
  ?? rstsr-linalg-traits/tests/doc_draft/matrix_rank.rs
  ?? rstsr-linalg-traits/tests/doc_draft/pinv.rs
  ?? rstsr-linalg-traits/tests/doc_draft/schur.rs
  ?? rstsr-linalg-traits/tests/doc_draft/svd.rs
  ?? rstsr-linalg-traits/tests/doc_draft/svdvals.rs
  ```

  (`src/docs/{lstsq,matrix_rank,pinv}.md` and the `doc_draft.rs` edits are the
  writer's concurrent work; the other files belong to the L1/L2 workers.)

- Evidence outside the repo: `/tmp/l2c_final.log` (34-test run and all captured
  stdout), `/tmp/l2c_cf2.log` (25 compile errors), `/tmp/l2c_errors.log`
  (runtime error bodies), `/tmp/l2c_probe2.log`–`/tmp/l2c_probe10.log`
  (exploration; probe10 is the zero-matrix-axis tolerance check), and
  `/tmp/l2c_examples_run.log` (8 example tests).
- Left for the writer / integrator:
  1. review and (where needed) fix the in-flight docs using §7.1 and §7 —
     `pinv.md` full-rank product claim and the array-tolerance/zero-size
     wording, the unbatched qualifier in `traits_def.rs`, and the wide
     vector-RHS residual wording in `lstsq.md`;
  2. decide whether to add `PinvResult` to the facade linalg prelude (the only
     export gap found) or document its `rstsr_linalg_traits::traits_def` path;
  3. run the integrated `rstsr-linalg-traits/tests/doc_draft.rs` target once
     all worker modules are stable (I did not; the wiring and the three docs
     are already in place);
  4. ensure any `f32`/`c64`/ColMajor/stacked example in the authored prose
     matches the conventions in §3 and §7.
- If any deliverable file is edited later, rerun the command in §1 with the
  wiring snippet and refresh §5 (the stdout there is from the 34-test run);
  do not run the suite in parallel (`--test-threads=1` is required for CPU
  BLAS).

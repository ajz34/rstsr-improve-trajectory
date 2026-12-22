# L1 doc-code report C — `lu`, `lu_factor`, `lu_solve`, `qr`

Status: **complete; green run**. Worker: `phase3-l1-writer/l1-docode-c`.
Report path: `rstsr-improve-trajectory/2026-12-17-docs-revamp/L1-DOCODE-C.md`.

This is the doc-code support report for four L1 families: `lu`, `lu_factor`,
`lu_solve` and `qr`. Every displayed output below is produced and asserted
byte-for-byte by a test in
`rstsr-linalg-traits/tests/doc_draft/{lu,lu_factor,lu_solve,qr}.rs`, except
where a value is explicitly marked as a probe observation that is not part of
the asserted contract. Candidate examples (section 4.3, 5.3, 6.3, 7.3) were
also run together in a temporary test module and removed; all compiled and
matched their shown output and hidden assertions exactly.

Companion reports: `L1-DOCODE-A.md` (cholesky/cho_factor/cho_solve/ldl/solve_symmetric)
and `L1-DOCODE-B.md` cover the other L1 families; this report is
self-contained for its four families.

## 1. Files, command, result

Files written (only these four under `rstsr/`, plus this report):

- `rstsr-linalg-traits/tests/doc_draft/lu.rs` — 9 tests
- `rstsr-linalg-traits/tests/doc_draft/lu_factor.rs` — 9 tests
- `rstsr-linalg-traits/tests/doc_draft/lu_solve.rs` — 9 tests
- `rstsr-linalg-traits/tests/doc_draft/qr.rs` — 13 tests

Total: **40 tests, 40 passed, 0 failed** (`--test-threads=1`), with
exact-string, shape, pointer/aliasing, residual, reconstruction and error
assertions inside those tests. `tests/tmp_l1c.rs` (the already-wired temporary
target that mounts the four files as modules `lu`, `lu_factor`, `lu_solve`,
`qr`) was **not** edited.

Exact command run:

```bash
cd /home/a/rstsr_pack/rstsr && RSTSR_DEV=1 RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --test tmp_l1c --release --features faer -- --test-threads=1 --nocapture
```

Final result line:

```text
test result: ok. 40 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.05s
```

Evidence notes:

- No rustc warnings from the test crate. The only build-script message is the
  pre-existing OpenBLAS note
  `RSTSR_DEV set but libopenblas was not found in LD_LIBRARY_PATH/...`; OpenBLAS
  calls still executed.
- `rustfmt --edition 2021 --check` is clean for the four files. No other
  `rstsr/` file was touched; no git write commands were used.
- The three candidate examples for each family were verified in temporary test
  modules appended to `lu.rs`, run with `--nocapture`, and removed again. The
  final candidate blocks were then extracted verbatim from this report and
  re-run: 12/12 passed, and their printed output matched the `//` lines shown
  below. The four files themselves contain the same assertions in their
  primary/mode/stack tests.
- The test target is gated `#![cfg(feature = "faer")]`; the crate's
  `dev-dependencies` enable `rstsr` features `linalg`, `faer`, `openblas`.

## 2. Environment and device coverage

What actually ran:

| Device | Features (facade names) | Families run |
| --- | --- | --- |
| `DeviceFaer` | `linalg` + `faer` | `qr` only |
| `DeviceOpenBLAS` | `linalg` + `openblas` | all four |

`DeviceFaer` implements **only `qr`** among these four. `src/faer_impl/`
contains `qr.rs` and no `lu.rs`, `lu_factor.rs` or `lu_solve.rs`; calling
`lu`, `lu_factor` or `lu_solve` with a Faer tensor is therefore a **compile
error**, not a runtime error. Do not write a Faer example for those three
families, and do not list `DeviceFaer` in their device-support notes.

Source-checked, **not run here**:

- The CPU BLAS devices (`DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`, `DeviceKML`,
  `DeviceAccelerate`) share the `DeviceBLAS` implementations in
  `rstsr-linalg-traits/src/blas_impl/{lu,lu_factor,lu_solve,qr}.rs`; only
  OpenBLAS was built and run.
- CUDA and HIP implement all four (`crates-device/rstsr-cuda/src/linalg/func_impl/`
  and `crates-device/rstsr-hip/src/linalg/func_impl/` each contain
  `lu.rs`, `lu_factor.rs`, `lu_solve.rs`, `qr.rs`). HIP exposes `DeviceHip` as
  a re-export of the shared `DeviceCuda` type (`crates-device/rstsr-hip/src/lib.rs`).
  They were not runnable here, so GPU-specific info/poison or error details are
  not evidenced by this report.
- `DeviceCpuSerial` implements none of these four families.
- All tests use `f64` real tensors. Complex dtypes, `f32`, 0-D inputs and
  stacks of rank > 3 were not exercised.

Device order: tests explicitly configure both orders with
`device.set_default_order(RowMajor)` and `device.set_default_order(ColMajor)`.
For `lu`, `lu_factor` and `lu_solve`, every test uses `DeviceOpenBLAS`. For
`qr`, the same cases run on both `DeviceFaer` and `DeviceOpenBLAS`, in both
orders where order changes shapes/positions.

Feature statement for docs (matching `src/docs/eigh.md`): every form needs the
facade `linalg` feature plus the feature of the device in use. `lu`,
`lu_factor` and `lu_solve` need a BLAS-class device feature (e.g. `openblas`)
or CUDA/HIP; `qr` also works with the `faer` feature on `DeviceFaer`.
The examples in this report use `openblas` (for the first three) and `faer`
(and the same canonical values on OpenBLAS) for `qr`.

## 3. Cross-family reference (read this before the examples)

### 3.1 Shape and layout conventions

Let a matrix slice have shape `(M, N)`, `K = min(M, N)`, and let `...` be the
batch axes. The two matrix axes are **last two** under a row-major device and
**first two** under a column-major device; the remaining axes are the batch.

| Family | Row-major device | Column-major device |
| --- | --- | --- |
| `lu` | `p (..., M)`, `l (..., M, K)`, `u (..., K, N)` | `p (M, ...)`, `l (M, K, ...)`, `u (K, N, ...)` |
| `lu_factor` | `lu (..., M, N)`, `piv (..., K)` | `lu (M, N, ...)`, `piv (K, ...)` |
| `lu_solve` vector `b` | `b (..., M)`, `x (..., M)` | `b (M, ...)`, `x (M, ...)` |
| `lu_solve` matrix `b` | `b (..., M, Nrhs)`, `x (..., M, Nrhs)` | `b (M, Nrhs, ...)`, `x (M, Nrhs, ...)` |
| `qr` reduced | `q (..., M, K)`, `r (..., K, N)` | `q (M, K, ...)`, `r (K, N, ...)` |
| `qr` complete | `q (..., M, M)`, `r (..., M, N)` | `q (M, M, ...)`, `r (M, N, ...)` |

Additional shape facts:

- `lu`: `p` is SciPy's `p_indices=True` form — row indices such that
  `A = L[P] @ U` (equivalently `A = P L U` with `P[i, p[i]] = 1`). `l` is
  unit lower trapezoidal (`l[i, i] = 1` for `i < K`, zero above the diagonal);
  rows `K..M` of `l` hold the multipliers of eliminated rows. `u` is upper
  trapezoidal (shape `K, N`). For a wide slice `M <= N`, `l` is `M x M` and
  `u` is `M x N`. With `permute_l = true`, `p` is `None` and `l` is already
  `P L` (shape `M, K`), so `A = l @ u`.
- `lu_factor`: `lu` is packed `M x N` with `U` on and above the diagonal
  (diagonal included) and the multipliers of the unit lower `L` strictly
  below it. `piv` has length `K = min(M, N)`, is 0-based, and `piv[i]` is the
  row interchanged with row `i` at step `i` (`piv[i] in i..M`). Applying those
  swaps in reverse gives the same `p` that `lu` returns.
- `lu_solve`: factors must be square `N x N` per slice; `b` is the vector form
  `(..., N)` (rank = factor rank − 1) or matrix form `(..., N, L)` (rank =
  factor rank). `piv`/`p` must hold exactly `N` entries per slice.
- `qr`: `M x N` input gives `q (M, q_cols)`, `r (r_rows, N)` with
  `(q_cols, r_rows) = (K, K)` for `reduced` and `(M, M)` for `complete`.
  `r` is always upper trapezoidal. For `M <= N` (wide/square), `complete` and
  `reduced` have identical shapes and identical canonical factors; for
  `M > N` (tall), `complete` adds `M - N` columns to `Q` and `M - N` zero rows
  to `R`.

### 3.2 Accepted call spellings (all exercised unless noted)

- `lu`:
  - `lu(a)` and `lu((a, permute_l: bool))`; fallible `lu_f(...)`.
  - `a` = `&TensorAny`, `TensorView`, owned `Tensor`, or (CPU BLAS only)
    `TensorMut`. Tested read-only borrow, view, owned, mutable in-order,
    mutable off-order, and `(a, true)` for read-only/owned/mutable.
- `lu_factor`:
  - `lu_factor(a)`; fallible `lu_factor_f(a)`; `a` as above; returns
    `LuFactorResult { lu, piv }` (fields public).
- `lu_solve` (details in section 6):
  - Flat packed: `lu_solve((lu, piv, b))`, `lu_solve((lu, piv, b, trans))`.
  - Nested: `lu_solve(((lu, piv), b))`, `lu_solve(((lu, piv), b, trans))`.
  - `LuFactorResult`: `lu_solve((&factors, b[, trans]))`,
    `lu_solve((lu_factor(a), b[, trans]))` (by value and by reference).
  - Factor form of `lu`: `lu_solve((&LuResult, b[, trans]))` — **by reference
    only**, requires `p: Some`; a permuted `lu((a, true))` result is
    `InvalidValue`.
  - Read-only `b` = `&TensorAny` or `TensorView`; consumed `b` = `TensorMut`
    or owned `Tensor`.
  - Optional trailing `trans: FlagTrans`: `NoTrans`/`N` (default),
    `Trans`/`T`, `ConjTrans`/`C`. `FlagTrans::CN` is rejected.
- `qr`:
  - `qr(a)`, `qr((a, QrMode))`, `qr((a, &str))`; fallible `qr_f(...)`.
  - `QrMode::Reduced` (default) and `QrMode::Complete`; strings `"reduced"`
    and `"complete"` (lower-case only).
  - `a` = `&TensorAny`, `TensorView`, owned `Tensor` on both devices, plus
    `TensorMut` on CPU BLAS. Faer has **no** mutable/`TensorMut` `qr` impl.
  - Returns `QrResult { q, r }` (fields public).
- All four families have the panic anchor (`lu`, `lu_factor`, `lu_solve`, `qr`)
  and the fallible anchor (`*_f`). Error tests use the `*_f` form so a failure
  is inspected as `Error { inner: RSTSRError::..., .. }`.

### 3.3 Ownership at a glance

| Family | read-only `&a` / view | owned `a` | mutable in-order | mutable off-order |
| --- | --- | --- | --- | --- |
| `lu` | input untouched; `p/l/u` fresh | consumed as scratch; `p/l/u` **fresh** | input becomes packed LU scratch; outputs **fresh** | input **untouched**; outputs fresh |
| `lu_factor` | input untouched; fresh `lu`+`piv` | consumed; `lu` **aliases** input buffer | factored in place; `lu` **aliases** input | factored in work buffer, **written back**; `lu` aliases input |
| `lu_solve` | factors read; `b` untouched; `x` fresh | `b` consumed; solved in place (in-order) or work buffer written back (off-order); `x` aliases `b` | solved in place; `x` aliases `b` | solved in work buffer, written back; `x` aliases `b` |
| `qr` (BLAS) | input untouched; `q/r` fresh | consumed; `q/r` **fresh** | used as scratch (destroyed); `q/r` **fresh** | input **untouched**; `q/r` fresh |
| `qr` (Faer) | input untouched; `q/r` fresh | consumed; `q/r` **fresh** | not available (compile error) | not available |

Extra ownership facts:

- `lu_factor` mutable/owned results return the input buffer itself
  (`LuFactorResult<TensorMut<'_, ...>, ...>` for `TensorMut`, or `Tensor` for
  owned); read-only inputs return a fresh `Tensor`. A strided mutable block is
  factored in place (leading dimension covers the gap) and surrounding entries
  are untouched.
- `lu` never aliases its outputs to the input, even for owned/mutable input;
  the input buffer is only scratch (observed packed LU).
- `lu_solve` never mutates the factors (`lu`, `piv`, `l`, `u`, `p` are only
  read), including when mutable views of the factors are passed alongside a
  consumed `b`. `b` read-only gives a fresh `Tensor<T, Device, IxD>`; consumed
  `b` gives `TrB` preserving `b`'s dimension type and aliasing `b`'s buffer.
  Off-order mutable `b` is solved in a work buffer and written back.
- `qr` on BLAS always returns freshly allocated `q` and `r` (even for mutable
  and owned input); mutable input is scratch. Faer owned input is consumed but
  returns fresh `q`/`r`. Details of what scratch contains after a mutable BLAS
  `qr` are implementation details; see 7.4/7.7.

### 3.4 Error mapping and observed messages

`Error` has `inner: RSTSRError`; tests match `RSTSRError::InvalidLayout(_)` or
`RSTSRError::InvalidValue(_)` and print `Display` of the full error. The full
`Display` for `rstsr_error!`-built errors is
`Error { inner: InvalidLayout("<file>:<line>: Error::InvalidLayout : <message> : <condition>"), backtrace: None }`;
the source `file:line` is an implementation location and must **not** be
promised in user docs. The table below strips the path/line prefix and keeps
the observed message plus condition.

| Family | Trigger observed | Variant | Observed message (without path/line) |
| --- | --- | --- | --- |
| `lu` | rank < 2 (all ownerships, `permute_l` true/false) | `InvalidLayout` | `linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim` |
| `lu_factor` | rank < 2 (read-only/view/owned) | `InvalidLayout` | `linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim` |
| `lu_solve` | 1-D packed or explicit factors | `InvalidLayout` | `lu_solve: the factorization must be at least 2-D, got 1-D : l.shape().len() >= 2` |
| `lu_solve` | non-square packed or explicit factors | `InvalidLayout` | `lu_solve: the factorization must be square, got 2x3 : inner_a[0] = 2 not equal to inner_a[1] = 3` |
| `lu_solve` | explicit `l` and `u` shape mismatch | `InvalidLayout` | `lu_solve: l and u must have the same shape, got [1, 2] vs [2, 2] : u.shape() = [1, 2] not equal to l.shape() = [2, 2]` |
| `lu_solve` | `piv`/`p` wrong length (e.g. 1 instead of 2) | `InvalidLayout` | `lu_solve: piv must have the batch of the factors and 2 entries, i.e. shape [2], got [1] : piv.shape() = [1] not equal to piv_shape.as_slice() = [2]` |
| `lu_solve` | `b` row mismatch (vector or matrix) | `InvalidLayout` | `lu_solve: b's row dimension must match a, got 3 vs 2 : inner_b[0] = 3 not equal to m = 2` |
| `lu_solve` | `b` rank mismatch (2-D factors + 3-D `b`) | `InvalidLayout` | `lu_solve: b must be (..., M, K) or (..., M) for a's rank, got b of rank 3 for a of rank 2 : matches!(inner_ndim_b, Some(1..=2))` |
| `lu_solve` | factors batch `[2]` vs `b` batch `[3]`, no broadcast | `InvalidLayout` | `Broadcasting failed. : d1 = 3 not equal to d2 = 2` |
| `lu_solve` | mutable/owned `b` batch smaller than broadcast output | `InvalidLayout` | `solve: in-place solve cannot grow b's batch to the broadcast shape; pass an immutable b : batch_b.as_slice() = [1] not equal to plan.batch_out.as_slice() = [2]` |
| `lu_solve` | factor form with permuted `lu((&a, true))` result | `InvalidValue` | `lu_solve: the factors are permuted (lu with permute_l gives A = L @ U without p); this form needs p` |
| `lu_solve` | trailing `FlagTrans::CN` (packed or factor form) | `InvalidValue` | `"trans" = CN` |
| `qr` (Faer) | rank < 2 | `InvalidLayout` | `linalg: expected at least 2 dimensions, got 1 : ndim >= 2` |
| `qr` (OpenBLAS) | rank < 2 | `InvalidLayout` | `linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim` |
| `qr` (both) | unknown mode string, e.g. `"full"`, `"Reduced"`, `"r"`, `""` | `InvalidValue` | `invalid qr mode 'full'` (quotes the given string) |
| `QrMode::try_from` / `FromStr` | same strings, case-sensitive | `InvalidValue` | `invalid qr mode 'Reduced'` (etc.) |

Notes:

- `lu`/`lu_factor` failures come from the stack-layout check (`src/stack.rs:43`);
  `qr` Faer rank failure comes from `src/faer_impl/batch.rs:40` and BLAS from
  `src/stack.rs:43`. Same variant (`InvalidLayout`), different condition text.
- `lu_solve` messages are emitted from the BLAS auto-impl
  (`crates-device/rstsr-openblas/src/linalg_auto_impl/lu_solve.rs`, generated
  from `src/blas_impl/lu_solve.rs`), `src/stack.rs` and
  `src/ref_impl_blas.rs`.
- `lu` conversion panics (not `RSTSRError`):

  | Trigger | Panic message (exact) |
  | --- | --- |
  | `let (p, l, u): (P, L, U) = lu((&a, true)).into();` (specialized unwrap on `p = None`) | `LuResult: the factors are permuted (permute_l); convert to (L, U) instead` |
  | `let (l, u): (L, U) = lu(&a).into();` (specialized `(L, U)` on `p = Some`) | `LuResult: the factors are not permuted; convert to (P, L, U) instead` |

  `LuFactorResult` and `QrResult` conversions are infallible and panic-free;
  their tuple forms and fields were tested.
- **Not errors**: singular `lu`/`lu_factor`/`lu_solve`; all-zero or
  rank-deficient `qr`; zero-size matrices and empty batches in all four
  families; rectangular inputs to `qr`; `qr` `complete` mode. There is no
  `uplo` argument in any of these four families and no `DeviceMismatch` path
  reachable through the typed API.

### 3.5 Display formatting facts (for exact `//` expected-output lines)

- `f64` values use standard Rust `Display`: integer-valued floats print
  without `.0` (`2`, `-2`, `0`), fractions print as `0.5`, `2.25`, `-0.25`,
  `-0.5`, `1.75`; non-finite values print `NaN`, `inf`, `-inf`.
- 1-D tensors print `[ 1 2 0]`; 2-D tensors print
  `[[ 2 1]\n [ 0.5 1.5]]` (one leading space before each row, one space
  between elements, no trailing space before `]]`). Note that a row of an
  integer matrix with unequal widths is aligned: `[[ 1 0 0]\n [ 0 1 0]\n [ 0.5 -0.25 1]]`.
- 3-D tensors display blocks separated by a blank line:
  `[[[ 2 0]\n  [ 0.5 2]]\n\n [[ 4 3]\n  [ 0.5 -0.5]]]`. In doc comments, a
  blank output line is a comment line containing only `//`.
- Display iterates the **first logical axis outermost**, so a stacked tensor on
  a column-major device (matrix axes first, batch last) displays differently
  from the same matrices on a row-major device (batch first, matrix axes last),
  even though per-slice values agree. Both layouts are asserted exactly in
  sections 4.3/5.3/6.3/7.3; do not paste a row-major display for a col-major
  example.
- `-0` can appear when a backend or arithmetic produces negative zero. It was
  observed in raw OpenBLAS `qr` complete `Q` and in one numerically-zero
  broadcast solve entry. Tests avoid printing unstable `-0` in candidate
  examples; comparisons use `allclose` where zeros are signed. The QR
  canonicalization candidate adds `0.0` after negation to turn `-0.0` into
  `0.0`; for general displays normalize zeros.
- `usize` tensors (`p`, `piv`) print as integers (`[ 1 2 0]`,
  `[[ 0 1]\n [ 1 1]]`).
- `QrMode` `Debug` prints `Reduced` / `Complete`; `Option` around `p` prints
  `None` / `Some(...)` (`p = None` is asserted for `permute_l`).

### 3.6 Source/API reference used by the tests

- `src/blas_impl/lu.rs` module docs: `A = P L U`, `p/l/u` shapes,
  `permute_l`, ownership, singular/zero-size, `InvalidLayout` rank rule.
- `src/blas_impl/lu_factor.rs` module docs: packed `lu`/`piv` layout,
  ownership/alias rules, singular/zero-size.
- `src/blas_impl/lu_solve.rs` module docs: shapes, `b` rank semantics,
  stacked-`b` vs SciPy note, forms, ownership, factor/piv rules, singular
  `inf`/`NaN`, zero-size behavior.
- `src/blas_impl/qr.rs` and `src/faer_impl/qr.rs`: shapes for reduced/complete,
  ownership, time of zero-size/empty handling, Faer's note that Q columns are
  fixed only up to a unit factor and that callers compare after canonicalizing
  the phase of `R`'s diagonal.
- `src/traits_def.rs`: `QrMode` (`#[non_exhaustive]`; `Debug, Clone, Copy,
  Default, PartialEq`; `Reduced` is default; `TryFrom<&str>` and `FromStr`
  accept exactly `"reduced"` and `"complete"`), `QrResult`, `LuFactorResult`,
  `LuResult` and its specialized tuple conversions.
- `src/stack.rs`: `b` shape validation (`lu_solve` rank/row rules) and the
  in-place batch-growth refusal; `src/ref_impl_blas.rs`: `FlagTrans` handling
  (`CN` rejected with `"trans" = CN`).
- Planned anchor pages `src/docs/lu.md`, `lu_factor.md`, `lu_solve.md`,
  `qr.md` did not exist at the time of this work (only `eigh.md` and
  `eigvalsh.md` were present); paths in test headers refer to the planned
  L1 pages. `eigh.md` is the style exemplar for visible examples/`//` output.

## 4. `lu`

### 4.1 Forms exercised

- Bare `lu(&a)`, `lu(a.view())`, `lu(a.to_owned())`; mutable in-order and
  off-order `lu(a.view_mut())`; `lu_f(&a)`, `lu_f(vd.view())`, and error cases
  through `lu_f`.
- Tuple `lu((a, permute_l))` with `permute_l = true`: read-only, owned and
  mutable 2x2 factors; also `(a, true)` on the 3x3 primary matrix and on a
  column-major stacked input. Bare form is always `permute_l = false`.
- Devices/orders: OpenBLAS RowMajor and ColMajor.
- Shapes: square 3x3, 2x2, stacked 2x2x2 in both orders, tall 4x2, wide 2x4,
  zero sizes 0x0, 0x4, 3x0. Tied pivots and rank-deficient matrices.
- Ownership/alias checks: read-only/view/owned/mutable in-order/mutable
  off-order; outputs always fresh for `lu`; input scratch contents asserted
  for in-order mutable/owned-permute cases; off-order mutable untouched.
- Conversions: generic `(P, L, U)` with `P = Option<...>`; specialized
  `(P, L, U)` unwrap; specialized `(L, U)`; `From<(P, L, U)>`; public fields;
  both conversion panic messages (exact string via panic hook).
- Typed dimensions: 2-D `Ix2` input → `Ix1` `p`, `Ix2` `l/u`; 3-D `Ix3`
  stack → `Ix2` `p`, `Ix3` `l/u`; `(a, permute_l)` keeps shape typing.
- Relations: reconstruction `A = L[P] @ U` (and `P L` form) for every exact
  example; unit-lower/trapezoidal/upper checks; `permute_l` `P L == L[P]` of
  the unpermuted result; row-major and column-major stacks; singular slices.

### 4.2 Forms in source not exercised

- `DeviceFaer` (not implemented; compile error), CUDA/HIP and non-OpenBLAS
  CPU BLAS devices.
- Complex dtypes, `f32`, 0-D input, rank > 3 stacks, zero-size **stacked**
  inputs, NaN/Inf inputs.
- Strided/non-contiguous `lu` inputs (only `lu_factor` strided views were
  tested); owned off-order inputs; off-order `(a, permute_l)` inputs.
- Malformed `LuResult` fields (the conversion tests use real `lu` results;
  `p` type is `Option<Tensor<usize, ..., D::SmallerOne>>`).
- `LuResult` conversions with arbitrary `P` (non-`Option`) for the generic
  tuple; the generic and specialized impls were exercised through `Option`
  results.

### 4.3 Candidate visible examples

All use `DeviceOpenBLAS` (features `linalg` + `openblas`), `f64`, RowMajor.
Hidden lines begin with `# `; `//` lines are exact expected output.
C1 is the primary example.

**C1 (primary) — full factors `p`, `L`, `U` of a 3x3 matrix**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![0.0_f64, 2.0, 1.0, 1.0, 0.0, 2.0, 2.0, 1.0, 0.0], [3, 3].c(), &device));
let factors = rt::linalg::lu(&a);
let p = factors.p.as_ref().expect("unpermuted LU carries the row permutation");
println!("p = {p}");
// p = [ 1 2 0]
println!("L =\n{}", factors.l);
// L =
// [[ 1 0 0]
//  [ 0 1 0]
//  [ 0.5 -0.25 1]]
println!("U =\n{}", factors.u);
// U =
// [[ 2 1 0]
//  [ 0 2 1]
//  [ 0 0 2.25]]
# assert_eq!(format!("p = {p}"), "p = [ 1 2 0]");
# assert_eq!(format!("L =\n{}", factors.l), "L =\n[[ 1 0 0]\n [ 0 1 0]\n [ 0.5 -0.25 1]]");
# assert_eq!(format!("U =\n{}", factors.u), "U =\n[[ 2 1 0]\n [ 0 2 1]\n [ 0 0 2.25]]");
```

Facts: `p` is a row-index permutation (`A = L[P] @ U`), **not** a sequence of
row swaps (that is `lu_factor`'s `piv`); row `i` of `P L` is row `p[i]` of `L`.
`L` has unit diagonal; `U` carries the 2.25 pivot. The read-only input is
untouched.

**C2 — `permute_l = true`: no `p`, and `l` is `P L`**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![0.0_f64, 2.0, 1.0, 1.0, 0.0, 2.0, 2.0, 1.0, 0.0], [3, 3].c(), &device));
let factors = rt::linalg::lu((&a, true));
println!("p = {:?}", factors.p);
// p = None
# assert!(factors.p.is_none());
let (pl, u) = factors.into();
println!("P L =\n{pl}");
// P L =
// [[ 0 1 0]
//  [ 0.5 -0.25 1]
//  [ 1 0 0]]
println!("U =\n{u}");
// U =
// [[ 2 1 0]
//  [ 0 2 1]
//  [ 0 0 2.25]]
# assert_eq!(format!("P L =\n{pl}"), "P L =\n[[ 0 1 0]\n [ 0.5 -0.25 1]\n [ 1 0 0]]");
# assert_eq!(format!("U =\n{u}"), "U =\n[[ 2 1 0]\n [ 0 2 1]\n [ 0 0 2.25]]");
```

Facts: `(pl, u)` uses the specialized `From<LuResult<Option<P>, L, U>> for (L, U)`;
`A = (P L) @ U`. `p` is `None` only in this `permute_l` overload.

**C3 — stacked input: batch axes and the row-major placement**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let data = vec![2.0_f64, 0.0, 1.0, 2.0, 2.0, 1.0, 4.0, 3.0];
let a = rt::asarray((data, [2, 2, 2].c(), &device));
let factors = rt::linalg::lu(&a);
let p = factors.p.as_ref().unwrap();
println!("p =\n{p}");
// p =
// [[ 0 1]
//  [ 1 0]]
println!("L =\n{}", factors.l);
// L =
// [[[ 1 0]
//   [ 0.5 1]]
//
//  [[ 1 0]
//   [ 0.5 1]]]
println!("U =\n{}", factors.u);
// U =
// [[[ 2 0]
//   [ 0 2]]
//
//  [[ 4 3]
//   [ 0 -0.5]]]
# assert_eq!(format!("p =\n{p}"), "p =\n[[ 0 1]\n [ 1 0]]");
# assert_eq!(format!("L =\n{}", factors.l), "L =\n[[[ 1 0]\n  [ 0.5 1]]\n\n [[ 1 0]\n  [ 0.5 1]]]");
# assert_eq!(format!("U =\n{}", factors.u), "U =\n[[[ 2 0]\n  [ 0 2]]\n\n [[ 4 3]\n  [ 0 -0.5]]]");
```

For comparison, on a **ColumnMajor** device the same two matrices must be
supplied in F-order (`[2,2,2].f()` data `[2, 1, 0, 2, 2, 4, 1, 3]`) and give
`p = [[ 0 1]\n [ 1 0]]`, `L = [[[ 1 1]\n  [ 0 0]]\n\n [[ 0.5 0.5]\n  [ 1 1]]]`,
`U = [[[ 2 4]\n  [ 0 3]]\n\n [[ 0 0]\n  [ 2 -0.5]]]`; all three strings are
also asserted by `doc_lu_stack_openblas`.

Other asserted exact outputs (not candidates; available as alternatives):

- Tall 4x2 `A = [[2,0],[0,2],[1,1],[1,0]]`: `p = [ 0 1 2 3]`,
  `L = [[ 1 0]\n [ 0 1]\n [ 0.5 0.5]\n [ 0.5 0]]`,
  `U = [[ 2 0]\n [ 0 2]]`, shapes `[4] [4, 2] [2, 2]`.
- Wide 2x4 `A = [[2,0,1,1],[1,2,1,0]]`: `p = [ 0 1]`,
  `L = [[ 1 0]\n [ 0.5 1]]`,
  `U = [[ 2 0 1 1]\n [ 0 2 0.5 -0.5]]`, shapes `[2] [2, 2] [2, 4]`.
- Zero-size: (0,0) `p = []`, L/U `[0,0]`; (0,4) `p = []`, L `[0,0]`, U `[0,4]`;
  (3,0) `p = [ 0 1 2]`, L `[3,0]`, U `[0,0]`.
- Singular `[[1,2,3],[2,4,6],[0,1,1]]`: `p = [ 2 0 1]`,
  `L = [[ 1 0 0]\n [ 0 1 0]\n [ 0.5 0 1]]`,
  `U = [[ 2 4 6]\n [ 0 1 1]\n [ 0 0 0]]`; tied `[[1,1],[1,1]]`:
  `p = [ 0 1]`, `L = [[ 1 0]\n [ 1 1]]`, `U = [[ 1 1]\n [ 0 0]]`; all-zero:
  `p = [ 0 1]`, `L = [[ 1 0]\n [ 0 1]]`, `U = [[ 0 0]\n [ 0 0]]`.

### 4.4 Ownership facts observed

- Read-only borrow and read-only view: `a` unchanged; `l`, `u` are freshly
  allocated (`ptr != a`); `p` fresh.
- Mutable in device order: `a` is scratch. For `A0 = [[2,0],[1,2]]`, after
  `lu(a.view_mut())` the input holds the packed scratch `[[ 2 0]\n [ 0.5 2]]`
  (allclose-asserted); the returned `p/l/u` are fresh, not aliases of `a`.
- Mutable in off-order (`[2,2].f()` data `[2,4,1,3]` under RowMajor): the input
  is left untouched (`[[ 2 1]\n [ 4 3]]` asserted) and outputs are fresh.
- Owned input: consumed as scratch; outputs fresh and independent
  (`ptr != owned`). `lu((a.to_owned(), true))` behaves the same; after
  `lu((a_mut.view_mut(), true))` on `A0` the scratch is the packed LU as above.
- `lu` does **not** return a view into the input and does not write factors
  back; only `lu_factor` has alias/in-place output semantics.
- Read-only input is untouched after `permute_l` as well.

### 4.5 Failure conditions observed

- Only one error condition is reachable in the tested surface: rank < 2.
  `InvalidLayout` with `linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim`
  for dynamic read-only, dynamic view, dynamic read-only with `permute_l`,
  static read-only, static owned, and static owned with `permute_l`.
- Singular inputs are **not** errors (`lu_f(...)` returns `Ok`); factors are
  finite and `U` has an exact zero on its diagonal for the tested singular
  slices. Tied pivots: reconstruction holds, pivot order is not asserted (for
  `[[1,1],[1,1]]` observed `p = [ 0 1]` on OpenBLAS). All-zero matrix: valid
  `p = [ 0 1]`, `L = I2`, `U = 0`.
- Zero-size inputs are **not** errors, including `(3, 0)` where `p` is the
  identity `[ 0 1 2]` and `L` is `3 x 0`.
- `LuResult` conversion panics are listed in 3.4; they are Rust panics, not
  `RSTSRError`.
- `lu` (panic anchor) panics on the same errors; error tests use `lu_f`.
  No `DeviceMismatch` path was constructible.

### 4.6 Surprises / contradictions for the doc writer

1. **`lu` vs `lu_factor` pivots are different objects.** `lu` returns `p`, a
   row-index permutation (`A = L[P] @ U`; row `i` of `P L` is row `p[i]` of
   `L`), while `lu_factor` returns `piv`, the 0-based swap sequence (`piv[i]`
   is the row swapped with row `i` at step `i`). Reverse swaps of `piv`
   recover `p`; `doc_lu_factor_relations_openblas` asserts that the recovered
   `p` equals `lu`'s `p` and that unpacked `L`, `U` match `lu`.
2. **`p` is `Option<...>`.** It is `Some` for bare `lu` and `None` for
   `lu((a, true))`. The generic tuple conversion keeps the `Option`; the
   specialized `(P, L, U)` conversion panics on `None`, and the specialized
   `(L, U)` conversion panics on `Some`, with the exact messages in 3.4.
3. **`lu` never aliases outputs**, even though mutable/owned input is
   destroyed as scratch; contrast with `lu_factor`, whose owned/mutable result
   aliases the input. Do not describe `lu` as "in-place".
4. **Off-order mutable differs between `lu` and `lu_factor`:** `lu` leaves it
   untouched; `lu_factor` factors it from a work buffer and writes it back.
5. **Singular is not an error** for either `lu` or `lu_factor`; factors are
   returned with an exact zero pivot on `U`/`lu`'s diagonal. Do not write
   "returns an error if singular" or "returns NaN" for the factorization.
   (`lu_solve` on singular factors returns non-finite values, not an error —
   see 6.6.)
6. **`U` can contain `.25`-type fractions** (`2.25`, `-0.25`) and `L` a
   negative multiplier (`-0.25`); these come from partial pivoting on the
   integer matrix. Keep the exact matrix in examples.
7. **`p` length is always `M`**, even for wide/tall matrices; for a tall 4x2
   matrix `p` has four entries while `piv` of `lu_factor` has two.
8. **Column-major stacks display differently.** The display blocks the first
   axis, so `L`/`U` of the same matrices appear transposed-ish when the
   matrices are on a ColumnMajor device; see the col-major strings in 4.3.
   Always set the device order explicitly in examples that discuss layout.
9. **Zero-size `(3, 0)` still has a permutation `p`** (identity `[0,1,2]`),
   while `L` (`3x0`) and `U` (`0x0`) are empty; `(0, 4)` has `p = []` and
   `U` shape `[0, 4]`.
10. **No `uplo` / no trans argument** in `lu` or `lu_factor`; the second
    positional tuple member is `permute_l`, not a flag enum.
11. `DeviceFaer` has no `lu`/`lu_factor`/`lu_solve`; only `qr` supports Faer
    among these four. A Faer example for `lu` would be a compile error.

Tests: `doc_lu_primary_openblas`, `doc_lu_permute_l_openblas`,
`doc_lu_stack_openblas`, `doc_lu_rectangular_openblas`,
`doc_lu_singular_openblas`, `doc_lu_ownership_openblas`,
`doc_lu_conversions_openblas`, `doc_lu_failures_openblas`,
`doc_lu_typed_dims_openblas`.

## 5. `lu_factor`

### 5.1 Forms exercised

- Bare `lu_factor(&a)`, `lu_factor(a.view())`, `lu_factor(a.to_owned())`,
  mutable in-order and off-order `lu_factor(a.view_mut())`, and a strided
  mutable block `lu_factor(big.i_mut((0..2, 0..2)))`; `lu_factor_f` on
  read-only, view, static owned, and error cases.
- Devices/orders: OpenBLAS RowMajor and ColMajor.
- Shapes: 3x3, 2x2, stacked 2x2x2 in both orders, tall 4x2, wide 2x4, zero
  sizes 0x0, 0x4, 3x0. Tied pivots and rank-deficient matrices.
- Ownership/alias checks: read-only/view fresh; mutable in-order alias and
  contents; off-order mutable alias and write-back; owned alias; strided
  read-only fresh and strided mutable in-place with neighboring entries
  untouched.
- Packed-format checks: helper `unpack_packed` reconstructs `p` from `piv`
  (reverse swaps), unpacks `L` (unit lower, strict-below multipliers) and `U`
  (upper incl. diagonal), and checks `A = L[P] @ U`; piv entries checked in
  `i..M` and `piv` is a valid swap sequence. Relations test compares unpacked
  `p`, `L`, `U` with `lu` for the 3x3 and row-major stack.
- Conversions: `(lu, piv)` tuple both ways (dynamic, `Ix2/Ix1`, `Ix3/Ix2`),
  public fields and struct literal.
- Typed dimensions: read-only static `Ix2` input → `Ix2` `lu`, `Ix1` `piv`;
  mutable static input → `TensorMut<'_, ..., Ix2>` `lu` and `Ix1` `piv`;
  owned static input → `Tensor<..., Ix2>` `lu`, `Ix1` `piv`; 3-D stack →
  `Ix3` `lu`, `Ix2` `piv`.
- Errors: rank < 2 via `lu_factor_f`; success parity for `lu_factor_f`.

### 5.2 Forms in source not exercised

- `DeviceFaer` (not implemented), CUDA/HIP, non-OpenBLAS CPU BLAS.
- Complex, `f32`, 0-D, rank > 3, zero-size **stacked** inputs, NaN/Inf.
- Strided/mutable **stacked** views; owned off-order input; mutated
  non-contiguous views with negative strides.
- Malformed user-constructed `piv` (piv is an input to `lu_solve`, not to
  `lu_factor`).
- Any runtime error other than rank < 2 (none is documented or reachable in
  the tested surface).

### 5.3 Candidate visible examples

All use `DeviceOpenBLAS` (features `linalg` + `openblas`), `f64`, RowMajor.
C1 is primary.

**C1 (primary) — packed factors and pivot swaps of a 3x3 matrix**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![0.0_f64, 2.0, 1.0, 1.0, 0.0, 2.0, 2.0, 1.0, 0.0], [3, 3].c(), &device));
let result = rt::linalg::lu_factor(&a);
println!("lu =\n{}", result.lu);
// lu =
// [[ 2 1 0]
//  [ 0 2 1]
//  [ 0.5 -0.25 2.25]]
println!("piv = {}", result.piv);
// piv = [ 2 2 2]
# assert_eq!(format!("lu =\n{}", result.lu), "lu =\n[[ 2 1 0]\n [ 0 2 1]\n [ 0.5 -0.25 2.25]]");
# assert_eq!(format!("piv = {}", result.piv), "piv = [ 2 2 2]");
```

Facts: `piv = [2, 2, 2]` are three 0-based row swaps; `piv[0] = 2` swaps rows
0 and 2, etc., which recovers `p = [1, 2, 0]` of `lu` (section 4 C1). Note
the diagonal of `lu` is `U`'s (`2, 2, 2.25`); `L`'s multipliers are the strict
lower entries `0.5, -0.25`.

**C2 — stacked input (row-major batch first)**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let data = vec![2.0_f64, 0.0, 1.0, 2.0, 2.0, 1.0, 4.0, 3.0];
let a = rt::asarray((data, [2, 2, 2].c(), &device));
let result = rt::linalg::lu_factor(&a);
println!("lu =\n{}", result.lu);
// lu =
// [[[ 2 0]
//   [ 0.5 2]]
//
//  [[ 4 3]
//   [ 0.5 -0.5]]]
println!("piv =\n{}", result.piv);
// piv =
// [[ 0 1]
//  [ 1 1]]
# assert_eq!(format!("lu =\n{}", result.lu), "lu =\n[[[ 2 0]\n  [ 0.5 2]]\n\n [[ 4 3]\n  [ 0.5 -0.5]]]");
# assert_eq!(format!("piv =\n{}", result.piv), "piv =\n[[ 0 1]\n [ 1 1]]");
```

On a ColumnMajor device the same matrices in F-order give
`lu = [[[ 2 4]\n  [ 0 3]]\n\n [[ 0.5 0.5]\n  [ 2 -0.5]]]` and
`piv = [[ 0 1]\n [ 1 1]]`; both asserted in `doc_lu_factor_stack_openblas`.
(The `piv` display is the same here because both slices have two pivots; its
axes are `(batch, K)` row-major vs `(K, batch)` column-major.)

**C3 — rectangular tall input: `piv` length is `min(M, N)`**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
// tall 4x2: A = [[2, 0], [0, 2], [1, 1], [1, 0]]
let a = rt::asarray((vec![2.0_f64, 0.0, 0.0, 2.0, 1.0, 1.0, 1.0, 0.0], [4, 2].c(), &device));
let result = rt::linalg::lu_factor(&a);
println!("tall lu =\n{}", result.lu);
// tall lu =
// [[ 2 0]
//  [ 0 2]
//  [ 0.5 0.5]
//  [ 0.5 0]]
println!("tall piv = {}", result.piv);
// tall piv = [ 0 1]
println!("tall shapes: {:?} {:?}", result.lu.shape(), result.piv.shape());
// tall shapes: [4, 2] [2]
# assert_eq!(format!("tall lu =\n{}\ntall piv = {}\ntall shapes: {:?} {:?}", result.lu, result.piv, result.lu.shape(), result.piv.shape()), "tall lu =\n[[ 2 0]\n [ 0 2]\n [ 0.5 0.5]\n [ 0.5 0]]\ntall piv = [ 0 1]\ntall shapes: [4, 2] [2]");
```

Other asserted exact outputs (not candidates):

- Wide 2x4 `A = [[2,0,1,1],[1,2,1,0]]`: `lu = [[ 2 0 1 1]\n [ 0.5 2 0.5 -0.5]]`,
  `piv = [ 0 1]`, shapes `[2, 4] [2]`.
- Zero-size: `0x0` → lu `[0, 0]`, piv shape `[0]`; `0x4` → lu `[0, 4]`,
  piv shape `[0]`; `3x0` → lu `[3, 0]`, piv shape `[0]`.
- Singular `[[1,2,3],[2,4,6],[0,1,1]]`: `lu = [[ 2 4 6]\n [ 0 1 1]\n [ 0.5 0 0]]`,
  `piv = [ 1 2 2]`; tied `[[1,1],[1,1]]`: `lu = [[ 1 1]\n [ 1 0]]`,
  `piv = [ 0 1]`; all-zero: lu zeros, `piv = [ 0 1]`.
- Strided mutable block of a 4x4 matrix: block becomes
  `[[ 4 3]\n [ 0.5 -0.5]]` (`[[ 4 3 0 0]\n [ 0.5 -0.5 0 0]\n [ 9 9 9 9]\n [ 9 9 9 9]]`
  printed), surrounding entries untouched.

### 5.4 Ownership facts observed

- Read-only borrow and view: input untouched; `lu` output fresh (`ptr != a`);
  `piv` fresh. `lu_factor` read-only accepts `&TensorAny`/`TensorView` and
  returns `Tensor` (owned).
- Mutable in-order 2x2 `A1 = [[2,1],[4,3]]`: `r.lu.storage().as_ptr() ==
  a_mut.storage().as_ptr()`; after the call the input itself holds the packed
  factors `[[ 4 3]\n [ 0.5 -0.5]]`; `piv = [1, 1]`.
- Off-order mutable (`[2,2].f()` data `[2, 4, 1, 3]`): output aliases input;
  the caller's buffer is written back and holds `[[ 4 3]\n [ 0.5 -0.5]]`.
- Owned input: consumed; `r.lu` aliases the owned input buffer; contents
  packed `[[ 4 3]\n [ 0.5 -0.5]]`.
- Strided read-only block: fresh output, correct values; no mutation of big.
- Strided mutable 2x2 block inside a 4x4: `r.lu.storage().as_ptr() ==
  big_mut.storage().as_ptr()`; block in place; row/col outside block untouched
  (`big_mut[[0,2]] == 0`, `big_mut[[2,0]] == 9`).
- Mutable result's `lu` is a `TensorMut` borrowing the caller's buffer; owned
  result's `lu` is an owned `Tensor`; read-only result's `lu` is owned fresh.
  Typed tests annotate these three result types explicitly.
- `lu_factor_f` read-only path agrees with `lu_factor`.

### 5.5 Failure conditions observed

- Only rank < 2: `InvalidLayout` with
  `linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim` for
  dynamic read-only, dynamic view, static read-only and static owned inputs.
- No other runtime error was observed. Singular matrices succeed (factors
  finite, exact zero diagonal); tied pivots are not order-stable across
  implementations and were not asserted; all-zero succeeds.
- Zero-size inputs succeed with empty `lu` and `piv` shape `[0]` (length
  `K = min(M, N) = 0`); note this holds even for `(0, 4)` and `(3, 0)`.
- `lu_factor` (panic anchor) panics on the same error; tests use
  `lu_factor_f`. No `DeviceMismatch` path was constructible.

### 5.6 Surprises / contradictions for the doc writer

1. **`piv` is swaps, `p` is indices.** `lu_factor`'s `piv` is the LAPACK-style
   sequence of 0-based row interchanges; `lu`'s `p` is the row-index
   permutation. They have the same length `min(M,N)` vs `M` respectively, and
   are not interchangeable: `lu_solve` treats the packed form's second operand
   as swaps and the explicit `LuResult` form's `p` as row indices. The
   relation is tested (`doc_lu_factor_relations_openblas`).
2. **`piv` length is `min(M, N)`**, not `M`; for a 4x2 input `piv` has length
   2 while `lu`'s `p` has length 4. For zero-size `(3, 0)`, `piv` is `[0]`
   (`K = 0`).
3. **Owned/mutable result aliases the input**; read-only returns a fresh
   tensor. This differs from `lu` (always fresh outputs) and from `qr`
   (always fresh outputs).
4. **Off-order mutable is written back**, unlike `lu` (untouched); this is
   explicitly in the module docs and asserted.
5. **Strided mutable views are factored in place** (`leading dimension`
   covers the gap); surrounding entries stay untouched. A strided read-only
   view gets a fresh result.
6. **Singular is not an error**; the returned factors are finite and expose an
   exact zero on `lu`'s diagonal. Tied pivot choices are implementation-
   dependent; do not promise a specific `piv` for tied maxima. (For
   `[[1,1],[1,1]]` both the `lu` test and the `lu_factor` test observed the
   same order on OpenBLAS, but the tests deliberately do not assert it.)
7. **No `uplo`, no transpose flag, no `p` in the result**; `lu_factor` only
   packs. Use `lu` for `p` or `lu_solve` to apply the factors.
8. **Zero-size `(0, 4)` has `lu` shape `[0, 4]` and `piv` shape `[0]`**;
   `(3, 0)` has `lu` shape `[3, 0]` and `piv` shape `[0]`. Don't write
   `piv` shape as `(..., M)`.
9. **Column-major stacked display** puts matrix axes first; see C2 note and
   the asserted col-major strings in 5.3.
10. `DeviceFaer` has no `lu_factor`; a Faer example is a compile error.

Tests: `doc_lu_factor_primary_openblas`, `doc_lu_factor_stack_openblas`,
`doc_lu_factor_rectangular_openblas`, `doc_lu_factor_singular_openblas`,
`doc_lu_factor_ownership_openblas`, `doc_lu_factor_conversions_openblas`,
`doc_lu_factor_failures_openblas`, `doc_lu_factor_relations_openblas`,
`doc_lu_factor_typed_dims_openblas`.

## 6. `lu_solve`

### 6.1 Forms exercised

**Flat packed form**

- Read-only `b` (`&b`): all 3 × 3 choices of
  `lu` ∈ {`&TensorAny`, `TensorView`, owned `Tensor`} and
  `piv` ∈ {`&TensorAny`, `TensorView`, owned `Tensor`} (9 combinations) for
  vector `b`; matrix `b` with `(&lu, &piv)`, including `Trans`.
- Consumed `b`:
  - mutable `b` (`b_mut.view_mut()`): `(&lu, &piv)`, `(&lu, piv.view())`,
    `(lu.view(), piv.view())`, `(lu.clone(), piv.clone())`;
  - owned `b`: `(&lu, &piv)`, `(&lu, piv.view())`, `(lu.view(), &piv)`,
    `(lu, &piv)`, `(lu, piv.view())`, `(lu, piv)`;
  - owned matrix `b` with `Trans`;
  - mutable factor views (`lu_m.view_mut()`, `piv_m.view_mut()`) with mutable
    `b_m`: factors are only read and stay unchanged.
  These cover every factor operand kind (`&`, view, owned, mutable) and both
  consumed `b` kinds; the full 4 × 4 factor cross-product was not transcribed,
  only the combinations listed above (rest are same-code paths).
- Explicit `NoTrans` (equals omitted flag) for vector and matrix `b`.
- `Trans`, `ConjTrans` for vector `b`; `Trans`, `ConjTrans` for matrix `b`
  (`ConjTrans` equals `Trans` for real data, allclose-asserted).
- `lu_solve_f` success parity for packed, factor-result and explicit-factor
  forms.

**Nested form `((lu, piv), b[, trans])`**

- `((&lu, &piv), &b)`, with explicit `NoTrans`; `((lu.view(), piv.view()), &bm)`;
  `((&lu, &piv), &bm, Trans)`; `((&lu, &piv), b.to_owned())`; mutable matrix
  `bm_m` with `Trans` (solved in place and asserted).

**`LuFactorResult` form**

- `(&packed, &b)`, `(&packed, &b, NoTrans)`, `(&packed, b.view())`,
  `(&packed, b.to_owned())`, `(&packed, &bm)`, `(&packed, &bm, Trans)`,
  mutable `bm_m` (aliases and solved in place).
- Owned `lu_factor(&a)` with `&b`, owned `b` + `Trans`, `&bm` + `Trans`,
  owned `bm`.

**Explicit `lu` factor form `(&LuResult, b[, trans])`**

- `(&factors, &b)`, `(&factors, &b, NoTrans)`, `(&factors, &b, Trans)`,
  `(&factors, b.view())`, `(&factors, b.to_owned())`, `(&factors, &bm)`,
  `(&factors, &bm, Trans)`, `(&factors, bm.to_owned(), Trans)`, mutable
  `bm_m` (in place), `lu_solve_f((&factors, &bm, Trans))`.
- Passed **by reference only**; no owned `LuResult` overload was found in
  source (and none tested).

**Shapes, broadcasting, orders**

- RowMajor stack 2x2x2 with `b` vector `[2, 2]` (batch of vectors), matrix
  `[2, 2, 2]` (batch of matrices), `Trans` for both, `b` broadcast `[1, 2]`
  (read-only), shared matrix `b` `[1, 2, 2]` (read-only), factor broadcast
  `[1, 2, 2]` factors against `b` `[2, 2]`.
- ColMajor stack with `b` vector `[2, 2].f()` (batch trailing), matrix
  `[2, 2, 2].f()`, and `Trans` for both.
- 2-D 3x3 solve with vector and matrix RHS, including `Trans`; 1x1 with vector,
  matrix and `Trans`; zero-size 0x0 factors with vector `[0]` and matrix
  `[0, 3]`; empty batch factors `[0, 2, 2]` against `b` `[0, 2, 2]`.
- Typed dimensions: static `Ix2` factors + `Ix1` pivots; read-only `Ix1` `b`
  → output `IxD`; owned `Ix1` `b` → `Ix1`; owned `Ix2` `b` → `Ix2`; typed
  `LuFactorResult` by value; factor form `Ix2`; 3-D `Ix3` factors + `Ix2`
  pivots with `Ix2` vector `b` (read-only → `IxD`, owned → `Ix2`) and `Ix3`
  matrix `b` (owned → `Ix3`).
- Errors: all cases in the table in 3.4.

### 6.2 Forms in source not exercised

- `DeviceFaer` (not implemented), CUDA/HIP, non-OpenBLAS CPU BLAS.
- Complex `f64`/complex data (so `ConjTrans` is only tested as identical to
  `Trans` on reals; real `FlagTrans::C` semantics on complex data untested).
- 0-D inputs, rank > 3 stacks, zero-size `(0, N)` / `(M, 0)` factors (0x0
  only), zero-size stacks with non-empty batch, NaN/Inf factor entries.
- Full 4 × 4 cross-product of factor operand kinds × consumed `b` kinds;
  consumed matrix `b` broadcasting (only read-only matrix `b` broadcast/shared
  tested); factor broadcast with matrix `b`; in-place solve on a shared/off-order
  matrix `b` with broadcast.
- Owned `LuResult` passed to the factor form (source takes `&LuResult` only;
  would be a compile error); mutable `LuResult` factor form.
- Malformed `p` values (e.g. not a permutation) for the explicit factor form:
  `p` shape is validated, but element values are trusted by source inspection
  and were not fed invalid permutations.
- `lu_solve` on nonsymmetric/indefinite matrices: no error is expected or
  tested (only the square/shape rules); all tested real examples are invertible
  or singular; no `uplo` exists.
- 3x3 exact solution display (only residual + factor-form parity asserted; its
  entries are not exact binary fractions, so no `//` candidate).

### 6.3 Candidate visible examples

All use `DeviceOpenBLAS` (features `linalg` + `openblas`), `f64`, RowMajor.
C1 is primary.

**C1 (primary) — one packed `lu_factor` solve with a vector RHS**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 0.0, 1.0, 2.0], [2, 2].c(), &device));
let b = rt::asarray((vec![4.0_f64, 3.0], [2].c(), &device));
let factors = rt::linalg::lu_factor(&a);
let x = rt::linalg::lu_solve((&factors.lu, &factors.piv, &b));
println!("x = {x}");
// x = [ 2 0.5]
# assert_eq!(format!("x = {x}"), "x = [ 2 0.5]");
# assert!(rt::allclose(&rt::matmul(a.view(), x.view()), &b, Some(1e-12)));
```

`A = [[2, 0], [1, 2]]`, `b = [4, 3]`; exact solution `[2, 0.5]`. The
read-only `b` stays `[ 4 3]` and `x` is freshly allocated (both asserted in
`doc_lu_solve_primary_openblas`). `lu(&a)` factors also work in the factor
form `lu_solve((&lu_result, &b))`; `(&factors, &b)` (the `LuFactorResult`
reference form) gives the same result.

**C2 — matrix RHS and the transposed system**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 0.0, 1.0, 2.0], [2, 2].c(), &device));
let b = rt::asarray((vec![4.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
let factors = rt::linalg::lu_factor(&a);
let x = rt::linalg::lu_solve((&factors.lu, &factors.piv, &b));
println!("X (A x = B) =\n{x}");
// X (A x = B) =
// [[ 2 1]
//  [ 0.5 1.5]]
let xt = rt::linalg::lu_solve((&factors.lu, &factors.piv, &b, Trans));
println!("X (A^T x = B) =\n{xt}");
// X (A^T x = B) =
// [[ 1.25 0]
//  [ 1.5 2]]
# assert_eq!(format!("X (A x = B) =\n{x}"), "X (A x = B) =\n[[ 2 1]\n [ 0.5 1.5]]");
# assert_eq!(format!("X (A^T x = B) =\n{xt}"), "X (A^T x = B) =\n[[ 1.25 0]\n [ 1.5 2]]");
# assert!(rt::allclose(&rt::matmul(a.view(), x.view()), &b, Some(1e-12)));
# assert!(rt::allclose(&rt::matmul(a.t(), xt.view()), &b, Some(1e-12)));
```

Here `B = [[4, 2], [3, 4]]`; `x` solves `A X = B` and `xt` solves
`A^T X = B`. (`ConjTrans` gives the same values for real data; asserted
allclose in `doc_lu_solve_matrix_and_trans_openblas`.) `Trans` is an optional
last positional argument, not a tuple replacing the factors.

**C3 — stacked factors with a batch of vector RHS**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 0.0, 1.0, 2.0, 2.0, 1.0, 4.0, 3.0], [2, 2, 2].c(), &device));
// with 3-D factors, a 2-D b is a batch of vectors, one per factor slice
let b = rt::asarray((vec![4.0_f64, 3.0, 1.0, 1.0], [2, 2].c(), &device));
let factors = rt::linalg::lu_factor(&a);
let x = rt::linalg::lu_solve((&factors.lu, &factors.piv, &b));
println!("x =\n{x}");
// x =
// [[ 2 0.5]
//  [ 1 -1]]
# assert_eq!(format!("x =\n{x}"), "x =\n[[ 2 0.5]\n [ 1 -1]]");
# for kk in 0..2 {
#     assert!(rt::allclose(&rt::matmul(a.i((kk, .., ..)), x.i((kk, ..))), &b.i((kk, ..)), Some(1e-12)));
# }
```

This is the key stacking surprise: `b` shape `[2, 2]` next to factors `[2, 2, 2]`
is **two vectors** (`[4, 3]` for `A0 = [[2,0],[1,2]]`, `[1, 1]` for
`A1 = [[2,1],[4,3]]`), not one `2x2` matrix shared by both slices. To share a
matrix, give it a size-1 batch axis: `b` `[1, 2, 2]` with `B = [[2, 1], [3, 4]]`
gives (asserted in the same test)
`x = [[[ 1 0.5]\n  [ 1 1.75]]\n\n [[ 1.5 -0.5]\n  [ -1 2]]]`.
A size-1 `b` batch also broadcasts the other way: factors `[2, 2, 2]` with
`b` `[1, 2]` `[4, 3]` gives
`x = [[ 2 0.5]\n [ 4.5 -5]]` (read-only `b` required; an in-place solve cannot
grow the batch).

Other asserted exact outputs (not candidates):

- RowMajor stack matrix RHS `B0 = [[4,2],[3,4]]`, `B1 = [[1,0],[1,1]]`:
  `X = [[[ 2 1]\n  [ 0.5 1.5]]\n\n [[ 1 -0.5]\n  [ -1 1]]]`;
  `Trans` matrix:
  `X = [[[ 1.25 0]\n  [ 1.5 2]]\n\n [[ -0.5 -2]\n  [ 0.5 1]]]`;
  transposed vector stack: `[[ 1.25 1.5]\n [ -0.5 0.5]]`.
- ColMajor stack vector `b = [4,3,1,1].f()` shape `[2,2].f()`:
  `x = [[ 2 1]\n [ 0.5 -1]]`; `Trans`: `[[ 1.25 -0.5]\n [ 1.5 0.5]]`.
  ColMajor stack matrix `b` (`B0`, `B1` as above in F-order, shape
  `[2,2,2].f()`): `X = [[[ 2 1]\n  [ 1 -0.5]]\n\n [[ 0.5 -1]\n  [ 1.5 1]]]`;
  `Trans`: `[[[ 1.25 -0.5]\n  [ 0 -2]]\n\n [[ 1.5 0.5]\n  [ 2 1]]]`.
- Factor broadcast (factors `[1,2,2]` = `A0`, `b` `[2,2]` = `[4,3],[2,4]`):
  `x = [[ 2 0.5]\n [ 1 1.5]]`.
- 1x1: `A=[[4]]`, `b=[8]` → `x = [ 2]`; matrix `b` `[[8,4]]` → `[[ 2 1]]`;
  `Trans` → `[ 2]`.
- Zero-size: 0x0 factors + `b` `[0]` → `x = []`; `b` `[0, 3]` → shape `[0, 3]`.
- Empty batch: factors `[0,2,2]`, `b` `[0,2,2]` → output shape `[0, 2, 2]`.

### 6.4 Ownership facts observed

- Read-only factors and read-only `b`: factors unchanged; `b` unchanged
  (`[[ 4 2]\n [ 3 4]]` asserted); `x` freshly allocated (`ptr != bm`).
- Read-only `b` via views: fresh output; `b` untouched.
- Owned factors with read-only `b`: factors consumed; `b` untouched; `x`
  fresh, not aliasing `b`.
- Mutable vector `b` in-order: solved in place; `x` aliases `b`
  (`ptr` equal) and `b_mut` after the call is `[ 2 0.5]`; mutable matrix `b`
  in-order: aliases and `bm_mut` after is `[[ 2 1]\n [ 0.5 1.5]]`.
- Off-order mutable matrix `b` (`[2,2].f()` data `[4,3,2,4]`): `x` aliases `b`;
  after the call the buffer holds `[[ 2 1]\n [ 0.5 1.5]]` (solved in a work
  buffer and written back).
- Owned `b` in-order: `x` aliases the owned buffer; `x = [ 2 0.5]`.
- Owned off-order matrix `b`: `x` aliases the owned buffer; `x = MAT_X`
  (`[[ 2 1]\n [ 0.5 1.5]]`) — equivalent to solve-in-work-buffer/write-back
  returning the same buffer.
- Mutable factor views with consumed `b`: accepted; `lu_m`, `piv_m` remain
  byte-identical to the packed factors, `bm_m` solved in place.
- Owned factors + owned `b`: consumed; output aliases `b`'s buffer.
- Factor form with owned `b`: aliases the owned `b` buffer and solves in place.
- Nested form with mutable/owned `b`: same in-place/alias behavior.
- Read-only `b` output is always `Tensor<T, Device, IxD>` (dynamic dim), even
  with static `Ix1`/`Ix2`/`Ix3` inputs; consumed `b` output is `TrB` preserving
  `b`'s dim (`Ix1`, `Ix2`, `Ix3` verified).
- Factors are never mutated, including mutable `lu`/`piv` views with consumed
  `b`.

### 6.5 Failure conditions observed

All messages and variants are in the table in 3.4. Condensed:

| Trigger | Variant | Observed inner message (path stripped) |
| --- | --- | --- |
| 1-D packed or explicit factors | `InvalidLayout` | `lu_solve: the factorization must be at least 2-D, got 1-D : l.shape().len() >= 2` |
| non-square packed or explicit factors | `InvalidLayout` | `lu_solve: the factorization must be square, got 2x3 : inner_a[0] = 2 not equal to inner_a[1] = 3` |
| explicit `l`/`u` shape mismatch | `InvalidLayout` | `lu_solve: l and u must have the same shape, got [1, 2] vs [2, 2] : u.shape() = [1, 2] not equal to l.shape() = [2, 2]` |
| short `piv` or explicit `p` | `InvalidLayout` | `lu_solve: piv must have the batch of the factors and 2 entries, i.e. shape [2], got [1] : piv.shape() = [1] not equal to piv_shape.as_slice() = [2]` |
| `b` row mismatch (vector or matrix) | `InvalidLayout` | `lu_solve: b's row dimension must match a, got 3 vs 2 : inner_b[0] = 3 not equal to m = 2` |
| `b` rank mismatch (2-D factors, 3-D `b`) | `InvalidLayout` | `lu_solve: b must be (..., M, K) or (..., M) for a's rank, got b of rank 3 for a of rank 2 : matches!(inner_ndim_b, Some(1..=2))` |
| factors batch [2] vs `b` batch [3] | `InvalidLayout` | `Broadcasting failed. : d1 = 3 not equal to d2 = 2` |
| in-place `b` batch [1] vs broadcast batch [2] (mutable or owned) | `InvalidLayout` | `solve: in-place solve cannot grow b's batch to the broadcast shape; pass an immutable b : batch_b.as_slice() = [1] not equal to plan.batch_out.as_slice() = [2]` |
| factor form with permuted `lu((&a, true))` (with/without `Trans`) | `InvalidValue` | `lu_solve: the factors are permuted (lu with permute_l gives A = L @ U without p); this form needs p` |
| `FlagTrans::CN` (packed or factor form) | `InvalidValue` | `"trans" = CN` |

Not errors:

- **Singular systems are not errors**; `lu_solve_f` returns `Ok` and the
  solution is non-finite. Observed on OpenBLAS:
  - `A = [[1, 2], [2, 4]]`, `b = [1, 2]` → factors `lu = [[ 2 4]\n [ 0.5 0]]`,
    `piv = [ 1 1]`, `x = [ NaN NaN]`;
  - `A = [[1, 0], [0, 0]]`, `b = [4, 3]` → `lu = [[ 1 0]\n [ 0 0]]`,
    `piv = [ 0 1]`, `x = [ NaN inf]`;
  - tied `A = [[1, 1], [1, 1]]`, `b = [1, 1]` → `x = [ NaN NaN]`.
  These exact patterns are backend/arithmetic dependent; tests only assert
  non-finite entries (`!is_finite()`), `Ok` from `lu_solve_f`, and print the
  observed values. Do not promise a specific `NaN` vs `inf` pattern, and note
  the LAPACK divide-by-zero/overflow behavior is what yields these values.
- Zero-size 0x0 factors and empty batches are not errors (see 6.3).
- Non-square factor inputs are `InvalidLayout` (the factorization must be
  square); `qr` by contrast accepts rectangular input.
- The explicit factor form does not validate `p` is a permutation; it checks
  shape only (source inspection; malformed `p` not tested).
- `lu_solve` accepts `b` with batch broadcast in both directions only when
  `b` is read-only; consumed `b` must already be at the broadcast batch.

### 6.6 Surprises / contradictions for the doc writer

1. **Read-only vs consumed `b` changes both ownership and output type.**
   Read-only `b` → fresh `Tensor<T, Device, IxD>` (dynamic `IxD` even for
   static inputs); consumed `b` → `TrB` preserving the input dim, solved in
   place or written back into the caller's buffer. The in-place solve cannot
   grow `b`'s batch; passing a read-only `b` is required for batch broadcast.
2. **Same buffer, several ownership shapes.** Mutable in-place, off-order
   mutable write-back, owned in-order, owned off-order, and factor/nested
   forms can all make `x` alias the `b` buffer. `x` is fresh only for read-only
   `b`.
3. **`b` rank is relative to the factor rank.** With 3-D factors
   (`(batch, M, M)` row-major), 2-D `b` is a batch of **vectors**, not a
   shared matrix; 3-D `b` is a batch of matrices. This differs from SciPy's
   `lu_solve` reading of a 2-D `b` next to stacked factors. To share one
   matrix, use `(1, M, K)`. With 2-D factors, 3-D `b` is `InvalidLayout`
   ("b must be (..., M, K) or (..., M) for a's rank, got b of rank 3 ...").
4. **Factor and `b` batches broadcast both ways** for read-only `b`:
   factors batch `[2]` with `b` batch `[1]` → output batch `[2]`; factors batch
   `[1]` with `b` batch `[2]` → output batch `[2]`. In-place cannot grow.
5. **Two factor representations are accepted:** packed `lu_factor` output
   `(lu, piv)` (piv = swaps) and explicit `lu` output `(&LuResult, b)` (p =
   row indices). The factor form requires `p` present: a permuted `lu((a,true))`
   result yields `InvalidValue` with a long message. The factor form is also
   accepted only as a reference (`&LuResult`), not owned.
6. **Read-only `b` rejects `TensorMut` factors** (compile-time): the source
   overload set allows `TensorMut` for `lu`/`piv` only when `b` is consumed
   (`TensorMut` or owned `Tensor`). Mutable factor views with consumed `b`
   compile and are accepted; the factors are only read and remain unchanged.
7. **`FlagTrans::CN` is not a solve transposition.** The accepted flags are
   `N`/`NoTrans`, `T`/`Trans`, `C`/`ConjTrans`; `CN` (conjugate only) is
   `InvalidValue` with `"trans" = CN`. Conjugate transpose equals transpose for
   real data; for complex data it would differ (not tested).
8. **Singular solve returns non-finite values, not an error.** This differs
   from Cholesky-style positive-definite failures (which do error); state
   clearly that singular `U` gives `NaN`/`inf` (exact pattern not stable) and
   callers must check finiteness themselves. `lu_solve` has no `uplo`, no
   singularity check, and no rank-revealing option.
9. **No `(a, trans)` standalone form and no `uplo`.** `trans` is always the
   optional trailing argument; bare `(lu, piv, b)` solves `A x = b`.
10. **Zero-size `0x0` solve works**: `lu_factor` of a `0x0` matrix gives
    `lu` `[0,0]`, `piv` `[0]`; `lu_solve` with `b` `[0]` gives `x = []`, and
    with `b` `[0, 3]` gives shape `[0, 3]`. Empty batch `[0, 2, 2]` works too.
11. **Both `lu_solve` display and `lu_factor` display are order-dependent for
    stacks**; see the col-major strings in 6.3.
12. **`DeviceFaer` has no `lu_solve`**; BLAS/CUDA/HIP only.

Tests: `doc_lu_solve_primary_openblas`,
`doc_lu_solve_matrix_and_trans_openblas`, `doc_lu_solve_forms_openblas`,
`doc_lu_solve_stack_openblas`, `doc_lu_solve_singular_openblas`,
`doc_lu_solve_ownership_openblas`, `doc_lu_solve_failures_openblas`,
`doc_lu_solve_typed_dims_openblas`, `doc_lu_solve_edge_openblas`.

## 7. `qr`

### 7.1 Forms exercised

- Bare `qr(a)`, tuple `qr((a, QrMode))` with `Reduced` and `Complete`, tuple
  `qr((a, &str))` with `"reduced"` and `"complete"`; `qr_f(...)` success and
  error paths.
- Devices: `DeviceFaer` and `DeviceOpenBLAS` for primary, exact 3x3/wide,
  tall modes, stack, square/stack complete, conversions, failures, typed dims
  and degenerate cases. Both RowMajor and ColMajor for stack and degenerate
  cases; primary/exact/tall use RowMajor.
- Ownership:
  - Faer: `qr(&a)`, `qr(a.view())`, `qr(a.to_owned())`; mode tuples for all
    four mode spellings with read-only `a`; fallible anchor parity. Fresh
    outputs and untouched read-only input asserted; owned output pointers
    differ from input. No mutable form exists.
  - OpenBLAS: `qr(&a)`, `qr(a.view())`, `qr(a.to_owned())`; mutable in-order
    `qr(a.view_mut())`; mutable off-order (F-contiguous under RowMajor);
    mutable tall (reduced and complete); owned off-order; mode tuples for all
    four mode spellings with read-only `a`; mutable with `QrMode::Complete` and
    `"complete"`; fallible anchor parity.
- Shapes/modes: 2x2 square (primary raw + canonical; square complete equals
  reduced canonical), 3x3 exact, tall 3x2 reduced vs complete (shapes, canonical
  thin part, complete R zeros, extra Q columns backend-dependent), wide 2x3
  reduced vs complete (same shapes and canonical factors), 1x1, 1x3, zero sizes
  (3,0), (0,3), (0,0) in both modes, empty batches in both orders, rank-deficient
  and all-zero 2x2 (invariants only).
- Stacks: square row `[2,2,2]` and col `[2,2,2]` exact canonical Q/R;
  wide row `[2,2,3]` and col `[2,3,2]` (reduced/complete); tall row `[2,3,2]`
  and col `[3,2,2]` (reduced/complete; per-slice invariants, complete thin
  match, complete bottom R rows zero); empty batches.
- Invariant macro `check_qr!` asserts for each 2-D slice: `Q @ R == A` within
  `1e-12`, `Q^T Q == I` (with `q_cols` = reduced K or complete M), `R` upper
  triangular (strict lower triangle zero). It is applied to raw and canonical,
  reduced and complete, single and per-slice stacked outputs, on both devices.
- Conversions: `QrResult` tuple both ways (dynamic, `Ix2/Ix2`, `Ix3/Ix3`),
  struct literal/public fields.
- `QrMode`: default, equality/inequality, `Debug`, `TryFrom<&str>`, `FromStr`,
  case sensitivity, invalid strings (`Reduced`, `COMPLETE`, `full`, `raw`,
  `r`, `""`) → `InvalidValue` with `invalid qr mode '<s>'`.
- Typed dims: 2-D `Ix2` input → `Q, R` both `Ix2`; tall 3x2 typed input (both
  reduced and complete) → `Q` and `R` both `Ix2` despite different shapes;
  3-D `Ix3` stack → `Q, R` both `Ix3`; conversions typed.
- Failures: rank < 2 on both devices via `qr_f` (dynamic read-only, view,
  tuple with `"complete"`, static owned); invalid mode strings on both devices;
  success paths (`qr_f` default and `"complete"`).

### 7.2 Forms in source not exercised

- Complex dtypes (QR phase canonicalization for complex `Q`/`R` is not tested;
  candidate canonicalizes by real sign only), `f32`, 0-D, rank > 3 stacks,
  zero-size stacked slices (e.g. `[2, 0, 3]` — only 2-D zero sizes and empty
  batches were tested), NaN/Inf inputs.
- Faer mutable/`TensorMut` input (no impl; compile error).
- Strided/non-contiguous `qr` inputs (not tested; only `lu_factor` strided
  views were tested).
- Mutable stacked `qr` and mutable off-order `complete` output values; only
  the 2x2 and tall mutable paths were exercised (tall both modes, invariants
  only, input state not asserted).
- Value of the extra `Q` columns in tall `complete` mode: explicitly not
  asserted (backend completion choice). Only `Q^T Q == I`, shape, and first
  `K` columns matching reduced `Q` are asserted.
- Exact raw (`un-canonicalized`) Q/R values: raw signs are backend-chosen and
  not asserted anywhere. Observations are noted in 7.4/7.7.
- `QrMode` future variants (`#[non_exhaustive]`); no exhaustive match is
  possible outside the crate.
- CUDA/HIP and non-OpenBLAS CPU BLAS; GPU QR behavior.
- `qr` on non-square with `complete` where `M > N` is tested for shapes/thin
  factors, but the specific completion basis is not; `M <= N` complete==reduced
  is tested.

### 7.3 Candidate visible examples

All use `DeviceFaer` (features `linalg` + `faer`), `f64`, RowMajor unless
noted. The same canonical outputs are asserted on OpenBLAS in
`doc_qr_primary_openblas`, `doc_qr_exact_3x3_wide`,
`doc_qr_tall_modes_openblas` and `doc_qr_stack_openblas`; raw signs are not
asserted. C1 is primary.

**C1 (primary) — 2x2 QR with sign canonicalization**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![0.0_f64, 2.0, 1.0, 3.0], [2, 2].c(), &device));
let result = rt::linalg::qr(&a);
let (mut q, mut r) = (result.q, result.r);
// QR is unique only up to the sign of each column: make R's diagonal positive.
for i in 0..2 {
    if r[[i, i]] < 0.0 {
        for j in 0..2 {
            r[[i, j]] = -r[[i, j]] + 0.0;
        }
        for row in 0..2 {
            q[[row, i]] = -q[[row, i]] + 0.0;
        }
    }
}
println!("Q =\n{q}");
// Q =
// [[ 0 1]
//  [ 1 0]]
println!("R =\n{r}");
// R =
// [[ 1 3]
//  [ 0 2]]
# assert_eq!(format!("Q =\n{q}"), "Q =\n[[ 0 1]\n [ 1 0]]");
# assert_eq!(format!("R =\n{r}"), "R =\n[[ 1 3]\n [ 0 2]]");
# assert!(rt::allclose(&rt::matmul(q.view(), r.view()), &a, Some(1e-12)));
```

Raw factors for this `A = [[0, 2], [1, 3]]` were observed as
`Q = [[ 0 -1]\n [ -1 0]]`, `R = [[ -1 -3]\n [ 0 -2]]` on both Faer and
OpenBLAS (probe observation, not asserted): the canonicalization flips row 0
of `R` and column 0 of `Q`. Do not paste raw factors; backend sign choices are
not part of the contract. Adding `0.0` after negation turns `-0.0` into `0.0`
(here the zeros of the flipped row/column would otherwise print as `-0`).

`shapes: [2, 2] [2, 2]` is asserted for both devices and both modes in
`doc_qr_primary_{faer,openblas}`; square `Complete` mode gives the same canonical
`Q`/`R` (asserted in `doc_qr_modes_and_conversions`).

**C2 — tall 3x2: `reduced` vs `complete` shapes and factors**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 0.0, 0.0, 2.0, 0.0, 0.0], [3, 2].c(), &device));
let reduced = rt::linalg::qr(&a);
let complete = rt::linalg::qr((&a, "complete"));
println!(
    "shapes: reduced {:?} {:?}, complete {:?} {:?}",
    reduced.q.shape(), reduced.r.shape(), complete.q.shape(), complete.r.shape()
);
// shapes: reduced [3, 2] [2, 2], complete [3, 3] [3, 2]
let (mut q, mut r) = (reduced.q, reduced.r);
for i in 0..2 {
    if r[[i, i]] < 0.0 {
        for j in 0..2 {
            r[[i, j]] = -r[[i, j]] + 0.0;
        }
        for row in 0..3 {
            q[[row, i]] = -q[[row, i]] + 0.0;
        }
    }
}
println!("reduced Q =\n{q}");
// reduced Q =
// [[ 1 0]
//  [ 0 1]
//  [ 0 0]]
println!("reduced R =\n{r}");
// reduced R =
// [[ 2 0]
//  [ 0 2]]
# assert_eq!(format!("reduced Q =\n{q}"), "reduced Q =\n[[ 1 0]\n [ 0 1]\n [ 0 0]]");
# assert_eq!(format!("reduced R =\n{r}"), "reduced R =\n[[ 2 0]\n [ 0 2]]");
# assert!(rt::allclose(&rt::matmul(q.view(), r.view()), &a, Some(1e-12)));
# let (mut cq, mut cr) = (complete.q, complete.r);
# for i in 0..2 {
#     if cr[[i, i]] < 0.0 {
#         for j in 0..2 { cr[[i, j]] = -cr[[i, j]] + 0.0; }
#         for row in 0..3 { cq[[row, i]] = -cq[[row, i]] + 0.0; }
#     }
# }
# assert_eq!(format!("{cr}"), "[[ 2 0]\n [ 0 2]\n [ 0 0]]");
# assert!(rt::allclose(&cq.i((.., 0..2)), &q, Some(1e-12)));
```

`complete` has a third `Q` column that is a backend completion choice; only its
shape (`[3, 3]`) and orthonormality are asserted, not its values. `complete R`
is stable: the canonical thin `R` with a zero row appended, observed and
asserted as `[[ 2 0]\n [ 0 2]\n [ 0 0]]`. The string `reduced`/`complete` can
also be passed as `QrMode::Reduced`/`QrMode::Complete`; both spellings are
asserted to give the same shapes/canonical thin factors in `check_tall_modes!`.

**C3 — stacked 2x2x2: canonicalize each slice**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let data = vec![0.0_f64, 2.0, 1.0, 3.0, 1.0, 2.0, 0.0, 2.0];
let a = rt::asarray((data, [2, 2, 2].c(), &device));
let result = rt::linalg::qr(&a);
println!("shapes: {:?} {:?}", result.q.shape(), result.r.shape());
// shapes: [2, 2, 2] [2, 2, 2]
let (mut q, mut r) = (result.q, result.r);
for kk in 0..2 {
    let mut qk = q.i_mut((kk, .., ..)).into_dim::<Ix2>();
    let mut rk = r.i_mut((kk, .., ..)).into_dim::<Ix2>();
    for i in 0..2 {
        if rk[[i, i]] < 0.0 {
            for j in 0..2 {
                rk[[i, j]] = -rk[[i, j]] + 0.0;
            }
            for row in 0..2 {
                qk[[row, i]] = -qk[[row, i]] + 0.0;
            }
        }
    }
}
println!("Q =\n{q}");
// Q =
// [[[ 0 1]
//   [ 1 0]]
//
//  [[ 1 0]
//   [ 0 1]]]
println!("R =\n{r}");
// R =
// [[[ 1 3]
//   [ 0 2]]
//
//  [[ 1 2]
//   [ 0 2]]]
# assert_eq!(format!("Q =\n{q}"), "Q =\n[[[ 0 1]\n  [ 1 0]]\n\n [[ 1 0]\n  [ 0 1]]]");
# assert_eq!(format!("R =\n{r}"), "R =\n[[[ 1 3]\n  [ 0 2]]\n\n [[ 1 2]\n  [ 0 2]]]");
```

For the ColumnMajor ordered stack of the same matrices (`[2,2,2].f()` F-order
data `[0,1,2,3,1,0,2,2]`), the canonical `Q` display is the same but `R`
displays as `[[[ 1 1]\n  [ 3 2]]\n\n [[ 0 0]\n  [ 2 2]]]` (because matrix axes
lead and the display blocks the first axis). Both strings are asserted in
`doc_qr_stack_faer` and `doc_qr_stack_openblas`; both devices agree.

Other asserted exact outputs (not candidates):

- 3x3 `A = [[0,0,6],[1,2,3],[0,4,5]]`: canonical
  `Q = [[ 0 0 1]\n [ 1 0 0]\n [ 0 1 0]]`,
  `R = [[ 1 2 3]\n [ 0 4 5]\n [ 0 0 6]]` on both devices.
- Wide 2x3 `A = [[2,0,0],[0,2,0]]`: canonical `Q = [[ 1 0]\n [ 0 1]]`,
  `R = [[ 2 0 0]\n [ 0 2 0]]`; `reduced` and `complete` both `[2,2] [2,3]`
  and identical canonical factors.
- 1x1 `A = [[-2]]`: canonical `Q = [[ -1]]`, `R = [[ 2]]` on both devices.
  1x3 `A = [[2,0,0]]`: canonical `Q = [[ 1]]`, `R = [[ 2 0 0]]`; both modes
  shapes `[1,1] [1,3]`.
- Zero sizes (both devices, both modes): `3x0` reduced `[3,0] [0,0]`, complete
  `[3,3] [3,0]` with `Q = I3`; `0x3` both modes `[0,0] [0,3]`; `0x0` both
  modes `[0,0] [0,0]`. Empty batches: row `[0,2,2]`, col `[2,2,0]`, both modes.
- Rank-deficient `A = [[1,2],[2,4]]`: raw `R` printed by `doc_qr_degenerate`
  (not asserted as a value) as
  `[[ -2.23606797749979 -4.4721359549995805]\n [ 0 0]]` on Faer and
  `[[ -2.23606797749979 -4.47213595499958]\n [ 0 0.00000000000000023268828129271796]]`
  on OpenBLAS; the tests assert `R` is upper triangular, `R[0,0]` nonzero,
  `R[1,1]` within `1e-12` of zero, and the QR identities.
  All-zero 2x2: `R` all zeros on both, factored without error (asserted
  allclose to zero).

### 7.4 Ownership facts observed

**Faer** (`DeviceFaer` RowMajor):

- Read-only `&a`: input unchanged (`[[ 0 2]\n [ 1 3]]` asserted); `q`, `r`
  fresh (`ptr != a`).
- Read-only view `a.view()`: same; fresh outputs.
- Owned `a.to_owned()`: consumed; `q`, `r` fresh (`ptr != owned input`).
- Mode tuples `(&a, QrMode::Reduced)`, `(&a, "reduced")`,
  `(&a, QrMode::Complete)`, `(&a, "complete")`: same shapes and canonical
  factors; input untouched.
- No mutable/`TensorMut` `qr` impl: `qr(a.view_mut())` does not compile on
  Faer. There is no alias/in-place output form.
- `qr_f(&a)` matches `qr(&a)`.

**OpenBLAS** (`DeviceOpenBLAS` RowMajor):

- Read-only borrow and view: input untouched (`[[ 0 2]\n [ 1 3]]` asserted);
  `q`, `r` fresh.
- Owned input: consumed; `q`, `r` fresh (`ptr != owned input`) — QR does not
  write a result back into owned input, unlike `lu_factor`.
- Mutable in-order `a_mut.view_mut()` (2x2 reduced): `q`, `r` fresh; outputs
  canonicalize to the expected values; the input is scratch. For this example
  the observed contents after the call were `[[ 0 -1]\n [ -1 0]]` (the raw
  `Q`; printed by `doc_qr_ownership_openblas`, not asserted as a contract).
  For a tall 3x2 input, mutable reduced left raw `Q` in the leading columns
  (probe observation), while mutable complete left the input unchanged in the
  probe; do not document scratch contents.
- Mutable off-order (`[2,2].f()` data `[0,2,1,3]` under RowMajor, logical
  `[[0,1],[2,3]]`): input **untouched** (`[[ 0 1]\n [ 2 3]]` asserted); outputs
  fresh; invariants hold for the logical matrix.
- Mutable tall 3x2 (`A = [[2,0],[0,2],[0,0]]`): `view_mut()` reduced gives
  shapes `[3,2] [2,2]`; `(view_mut(), "complete")` gives `[3,3] [3,2]`; both
  pass invariants with fresh outputs (input state not asserted).
- Owned off-order 2x2: consumed; fresh outputs; invariants pass for the logical
  matrix.
- Mode tuples `(&a, QrMode::Reduced)`, `(&a, "reduced")`,
  `(&a, QrMode::Complete)`, `(&a, "complete")`: all `[2,2] [2,2]`, same
  canonical factors; mutable with `QrMode::Complete` and `"complete"` also
  works.
- `qr_f(&a)` matches `qr(&a)`.
- Outputs are always `Tensor<T, Device, D>` (owned), never `TensorMut`.
- Output dim: results keep the input's `D` (static `Ix2`/`Ix3` preserved;
  tall typed input `Ix2` gives both `Q` and `R` `Ix2` even though shapes are
  `[3,2]`/`[2,2]` or `[3,3]`/`[3,2]`).

### 7.5 Failure conditions observed

- Rank < 2, on both devices through `qr_f`:
  - Faer: `InvalidLayout`, inner message
    `linalg: expected at least 2 dimensions, got 1 : ndim >= 2` (condition
    `ndim >= 2`; observed at `src/faer_impl/batch.rs:40`).
  - OpenBLAS: `InvalidLayout`, inner message
    `linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim`
    (observed at `src/stack.rs:43`).
  - Tested triggers on each device: 1-D dynamic read-only, 1-D dynamic view,
    1-D dynamic with `"complete"`, 1-D static owned. Same variant on both
    devices; condition text differs. Docs should only promise
    `InvalidLayout`, not the condition suffix or file:line.
- Invalid mode strings, on both devices through `qr_f((&a, s))`:
  `"full"`, `"Reduced"`, `"r"`, `""` → `InvalidValue` with
  `invalid qr mode '<s>'`; exact string quoted. Direct
  `QrMode::try_from(bad)` and `bad.parse::<QrMode>()` give the same variant
  (`"Reduced"`, `"COMPLETE"`, `"full"`, `"raw"`, `"r"`, `""` tested).
  Matching is case-sensitive; only `"reduced"` and `"complete"` are accepted;
  there is no `"r"`/`"raw"`/`"full"` alias.
- Success paths: `qr_f(&a)` and `qr_f((&a, "complete"))` return `Ok` and pass
  invariants; no other error condition exists in the tested surface.
- Not errors: rectangular inputs (tall/wide accepted; `complete` defined for
  both), zero-size slices, empty batches, rank-deficient and all-zero matrices,
  `complete` mode, square matrices. There is no `uplo` and no `trans` argument.
- No `FaerError` observed for `qr` (unlike `cholesky`'s non-PD path in
  `L1-DOCODE-A`); only rank/`InvalidLayout` and mode/`InvalidValue` are
  reachable in these tests.

### 7.6 Surprises / contradictions for the doc writer

1. **QR factors are not unique and raw signs are backend-chosen.** The 2x2
   example's raw factors were the negative canonical ones
   (`Q = [[0,-1],[-1,0]]`, `R = [[-1,-3],[0,-2]]` observed on both devices);
   a different backend could choose the other sign. The `R` diagonal is the
   canonicalization hook: negate row `i` of `R` **and** column `i` of `Q` when
   `R[i,i] < 0` (for real data). `src/faer_impl/qr.rs` explicitly documents
   this non-uniqueness; `src/blas_impl/qr.rs` does not, so the doc writer must
   add the canonicalization note for all devices, not only Faer. For complex
   data, the phase is a unit factor, not just a sign; not tested here.
2. **Do not display `complete` `Q` for tall matrices.** Its extra `M - N`
   columns are a backend completion choice. Observed: Faer raw complete `Q` for
   `A = [[2,0],[0,2],[0,0]]` is `I3`; OpenBLAS raw complete `Q` is
   `[[ 1 0 0]\n [ -0 1 0]\n [ -0 -0 1]]` (probe observation; note `-0`).
   Canonicalizing made both `I3` in this example, but that is not a promise.
   Stable parts: shapes, orthonormality, the first `K` columns of `Q` matching
   reduced `Q`, and the complete `R` (canonical thin `R` with zero rows
   appended; asserted exact `[[ 2 0]\n [ 0 2]\n [ 0 0]]` for the tall example).
3. **`complete` vs `reduced` shapes depend on `M` vs `N`:**
   - square (`M = N`): identical shapes and canonical factors (`2x2` complete
     asserted equal to reduced);
   - wide (`M < N`): identical shapes and canonical factors (`2x3` asserted);
   - tall (`M > N`): complete `Q` is `M x M`, complete `R` is `M x N`, reduced
     is `M x K`, `K x N`.
   Do not write "complete always returns `M x M` `Q` and `M x N` `R`" without
   the `M`/`N` comparison; for `M <= N` the "complete" `Q` is already `M x M`
   (same as reduced `M x K` with `K=M`) and `R` is `M x N` (same as `K x N`).
4. **1x1 canonical Q can be negative.** For `A = [[-2]]`, canonicalization gives
   `Q = [[ -1]]`, `R = [[ 2]]`; "positive diagonal of `R`" does not mean `Q`'s
   diagonal is positive. Raw observed on Faer was `Q = [[1]]`, `R = [[-2]]`.
5. **`QrMode` is `#[non_exhaustive]`, defaults to `Reduced`, and its strings
   are lower-case and exact.** `QrMode::try_from("Reduced")` and `"raw"` are
   `InvalidValue` (`invalid qr mode '...'`); `QrMode` derives
   `Debug, Clone, Copy, Default, PartialEq`; `Debug` prints `Reduced`/`Complete`;
   both `TryFrom<&str>` and `FromStr` accept `"reduced"`/`"complete"`.
   There is no `"r"`/`"raw"`/pivoting mode and no `uplo`; `qr` takes only
   `a`, optional `QrMode`/`&str`, and never a `FlagTrans`.
6. **Singular/rank-deficient matrices do not error**, but do not promise an
   exact zero diagonal in `R`. For `A = [[1,2],[2,4]]`, Faer returned
   `R[1,1] = 0` exactly while OpenBLAS returned `R[1,1] ≈ 2.33e-16`; raw
   `R[0,0]` was negative in both. QR is not rank-revealing here; use tolerance,
   not `== 0.0`, if discussing rank.
7. **BLAS mutable input is scratch, not in-place output.** `qr` always returns
   fresh `q`, `r`; mutable in-order input is destroyed, off-order mutable is
   left untouched (`[[ 0 1]\n [ 2 3]]` for the F-order 2x2 example), and owned
   input returns fresh outputs (contrast `lu_factor`'s alias, and `lu_solve`'s
   consumed-`b` alias). Faer has no mutable form at all. `qr`'s module doc says
   "QR never writes a result back"; observed scratch contents vary (raw `Q` for
   reduced 2x2/tall; unchanged for complete tall), so docs should say "mutable
   in-order input may be overwritten; treat it as consumed" rather than promise
   what it contains.
8. **Display of column-major stacks is not the row-major display.** For
   square stack `[2,2,2]` on ColMajor the canonical `R` displays as
   `[[[ 1 1]\n  [ 3 2]]\n\n [[ 0 0]\n  [ 2 2]]]` while the same matrices on
   RowMajor display `[[[ 1 3]\n  [ 0 2]]\n\n [[ 1 2]\n  [ 0 2]]]`; both are
   asserted. Set the device order in examples and paste the matching output.
9. **Zero-size complete `(3, 0)` returns `Q = I3`** (both devices), while
   reduced `(3, 0)` returns an empty `Q` (`[3, 0]`) and empty `R` (`[0, 0]`);
   for `(0, 3)` both modes return `[0, 0]` and `[0, 3]`. Empty batches preserve
   order (`[0,2,2]` row-major, `[2,2,0]` col-major). Zero-size matrices are
   synthesized without errors.
10. **`TensorMut` is BLAS-only.** Faer `qr` accepts read-only borrow, view, and
    owned input only; do not claim a mutable Faer form.
11. **`QrResult` and `QrMode` conversions:** `QrResult` converts to/from
    `(Q, R)` freely and fields are public; no panic paths. `QrMode` conversion
    failures are `InvalidValue`, not panic. Feature path: Faer examples need
    `linalg` + `faer`; BLAS examples need `linalg` + the device feature
    (e.g. `openblas`).

Tests (13): `doc_qr_primary_faer`, `doc_qr_primary_openblas`,
`doc_qr_exact_3x3_wide`, `doc_qr_tall_modes_faer`,
`doc_qr_tall_modes_openblas`, `doc_qr_stack_faer`, `doc_qr_stack_openblas`,
`doc_qr_modes_and_conversions`, `doc_qr_ownership_faer`,
`doc_qr_ownership_openblas`, `doc_qr_failures`, `doc_qr_typed_dims`,
`doc_qr_degenerate`.

## 8. Integration notes

- `tests/tmp_l1c.rs` is a temporary target; it was not modified. Its four
  `#[path = "doc_draft/..."]` modules are `lu`, `lu_factor`, `lu_solve`, `qr`.
  All assertions live in the four `doc_draft` files, so the target can be
  removed without losing coverage once the files are wired to their final
  destination.
- Candidate examples were explicitly compiled and output-matched in a
  temporary module (then removed). Hidden `# ` lines contain the exact asserts;
  blank output lines in the comment blocks are `//` alone.
- The report deliberately does not write any docstring prose; it provides the
  verified facts, exact strings, ownership/error tables and candidate examples
  for the human writer. Any conflict between this report and a later source
  edit should be re-probed with the same command; the tests are the executable
  source of truth.
- The only observed messages with implementation `file:line` paths are
  `RSTSRError` internals; the report strips them because they are not part of
  the public contract. The error table keeps the stable condition text and
  variant.
- The most important device sentence for the writer: **`qr` runs on Faer and
  BLAS/CUDA/HIP; `lu`, `lu_factor`, `lu_solve` run on BLAS (CPU) and
  CUDA/HIP only, not Faer.** The second most important: **QR is sign/phase
  non-unique and must be canonicalized before display; LU/solve factorizations
  are not unique under tied pivot maxima, so do not hard-code a pivot order.**
  The third: **singular `lu_solve` returns non-finite values rather than an
  error, while the factorizations themselves return singular factors without
  error; `qr` never fails on singularity and BLAS rank-deficient `R` may have
  a tiny nonzero diagonal residue.**

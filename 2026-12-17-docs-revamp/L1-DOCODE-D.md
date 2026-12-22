# L1 doc-code report D — `matrix_norm`, `vector_norm`, `solve_general`, `solve_triangular`

Status: **complete; green run**. Worker: `phase3-l1-writer/l1-docode-d`.
Report path: `rstsr-improve-trajectory/2026-12-17-docs-revamp/L1-DOCODE-D.md`.

This is the doc-code support report for four L1 families. Every displayed output
below is produced and asserted by a test in
`rstsr-linalg-traits/tests/doc_draft/{matrix_norm,vector_norm,solve_general,solve_triangular}.rs`;
the exact `//` lines in the candidate examples were also run together in one
temporary test (then removed), compiled with only the public prelude, and matched
byte-for-byte.

## 1. Files, command, result

Files written (only these four under `rstsr/`):

- `rstsr-linalg-traits/tests/doc_draft/matrix_norm.rs` — 8 tests
- `rstsr-linalg-traits/tests/doc_draft/vector_norm.rs` — 8 tests
- `rstsr-linalg-traits/tests/doc_draft/solve_general.rs` — 10 tests
- `rstsr-linalg-traits/tests/doc_draft/solve_triangular.rs` — 9 tests

Total: **35 tests, 35 passed, 0 failed**, with ~160–200 check/assert invocations
per file (exact display/shape strings, pointer and in-place checks, and
shape-checked residuals).

Exact command run:

```bash
cd /home/a/rstsr_pack/rstsr && RSTSR_DEV=1 RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --test tmp_l1d --release --features faer -- --test-threads=1 --nocapture
```

Final result line:

```text
test result: ok. 35 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s
```

Evidence notes:

- No rustc warnings from the test crate. The only build-script message is the
  pre-existing OpenBLAS note
  `RSTSR_DEV set but libopenblas was not found in LD_LIBRARY_PATH/...`; the
  OpenBLAS LAPACK calls still executed (e.g. `Lapack GESV (info = 2)` observed,
  and exact norms/solves verified).
- `rustfmt --edition 2021 --check` is clean for the four files.
- `tests/tmp_l1d.rs` (already wiring the four modules) was not edited. No other
  `rstsr/` file was touched; no git writes were made.
- Full captured run log kept outside the repo at `/tmp/l1d_full.log` during this
  session.

Test-name map:

| Family | Tests |
| --- | --- |
| `matrix_norm` | `orders_faer`, `spellings_faer`, `stacked_orders_faer`, `ownership_faer`, `complex_and_f32_faer`, `openblas`, `refusals_faer`, `refusals_openblas` |
| `vector_norm` | `orders_faer`, `spellings_faer`, `general_p_faer`, `axes_faer`, `ownership_faer`, `openblas`, `refusals_faer`, `refusals_openblas` |
| `solve_general` | `basic_faer`, `ownership_faer`, `stacked_faer`, `colmajor_faer`, `backend_rhs_rank_rules`, `singular_divergence`, `openblas`, `refusals_faer`, `refusals_openblas`, `complex` |
| `solve_triangular` | `basic_faer`, `default_uplo_by_order_faer`, `ownership_faer`, `stacked_faer`, `backend_rhs_rank_rules`, `openblas`, `refusals_faer`, `refusals_openblas`, `complex` |

## 2. Environment and device coverage

What actually ran here:

| Device | Features used (facade names) | Families run |
| --- | --- | --- |
| `DeviceFaer` | `linalg` + `faer` | all four |
| `DeviceOpenBLAS` | `linalg` + `openblas` | all four |

Feature statement for docs: every call needs the facade `linalg` feature plus
the feature of the device in use; the Faer examples need `linalg` + `faer`, the
OpenBLAS examples need `linalg` + `openblas` (as in `src/docs/eigh.md`).

Other devices, source-checked but **not run here**:

- The CPU BLAS devices (`DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`, `DeviceKML`,
  `DeviceAccelerate`) share the `DeviceBLAS` impls in
  `rstsr-linalg-traits/src/blas_impl/{norm,solve_general,solve_triangular}.rs`
  and should have the same contracts; only OpenBLAS was built/run.
- CUDA implements all four (`crates-device/rstsr-cuda/src/linalg/func_impl/{norm,solve_general,solve_triangular}.rs`;
  HIP's `DeviceHip` is a type alias of `DeviceCuda`). They were not runnable
  here; GPU-specific info/poison behavior is not evidenced by this report.
- `DeviceCpuSerial` (and the native reference impl) implements none of the four;
  only `DeviceFaer`, `DeviceBLAS`, and CUDA appear in the impl grep.

**Device identity caveat (relevant to examples).** `DeviceFaer` and the BLAS
devices define `same_device` as *same thread count and same default order*. Two
separate `DeviceFaer::default()` values with the same order are the same device,
but a tensor created on a RowMajor device and one created on a ColMajor device
are **not**; combining them (e.g. in a residual matmul) raises `DeviceMismatch`.
Create every tensor used in one call from the same `device` binding (or one
binding per order, and never mix them in an operation).

## 3. Cross-family reference (read this before the examples)

### 3.1 Norm order reference

Observed on `diag(3, 4)` (matrix, all exact integers on both backends) and
`[3, 0, 4]` (vector):

| Argument | `matrix_norm` on `diag(3, 4)` | `vector_norm` on `[3, 0, 4]` |
| --- | --- | --- |
| bare `a` / `()` / `None` / default | `5` (`'fro'`) | `5` (`2`-norm) |
| `NormOrd::None` | `5` (`'fro'`) | `5` (`2`-norm) |
| `"fro"` / `NormOrd::Fro` | `5` | **error** (`InvalidValue`) |
| `"nuc"` / `NormOrd::Nuc` | `7` | **error** (`InvalidValue`) |
| `1` (isize or f64) / `NormOrd::P(1.0)` | `4` | `7` |
| `-1` / `NormOrd::P(-1.0)` | `3` | `0` on `[3, 0, 4]` (IEEE `inf^-1`) |
| `2` / `NormOrd::P(2.0)` | `4` | `5` |
| `-2` / `NormOrd::P(-2.0)` | `3` | `[1, 1]` → `0.5` |
| `f64::INFINITY` / `NormOrd::Inf` | `4` | `4` |
| `f64::NEG_INFINITY` / `NormOrd::NegInf` | `3` | `0` |
| `"inf"` / other strings | **error** (`InvalidValue`) | **error** (`InvalidValue`) |
| `0` / `NormOrd::P(0.0)` | **error** (`InvalidValue`) | count of nonzeros: `2` |
| general `p` (e.g. `3`, `0.5`) | **error** unless `±1`/`±2` | `(sum |x|^p)^(1/p)` |

Notes:

- `NormOrd::None` is shared and resolves differently: `matrix_norm` → `Fro`,
  `vector_norm` → `P(2.0)`.
- `matrix_norm` accepts only numeric orders `±1`, `±2`; any other finite
  `NormOrd::P` is rejected at order resolution. `vector_norm` accepts any real
  `p` (including `0`, `0.5`, negative values).
- String `"fro"`/`"nuc"` exist as strings/`NormOrd` variants but are matrix-only;
  `"inf"` is **not** a valid string anywhere — use `f64::INFINITY` or
  `NormOrd::Inf`.
- `FromStr`: `"fro".parse::<VectorNormArgs>()` succeeds (it stores `Fro`), and
  the call then rejects it; `"nofro".parse::<VectorNormArgs>()` fails during
  parsing. `"fro"`/`"nuc"` parse and call fine for `MatrixNormArgs`.

### 3.2 Accepted call spellings (exercised unless marked source-checked)

**`matrix_norm`** (`matrix_norm`, `matrix_norm_f`):

- bare `matrix_norm(a)` / `matrix_norm_f(a)` — `a` = `&Tensor`/`&TensorAny`,
  `TensorView`, owned `Tensor`, or read-only `&TensorMut`/`&mut` view;
  always default `'fro'`, `keepdims = false`.
- `matrix_norm((a, args))` where `args: TryInto<MatrixNormArgs>` accepts:
  - `()` / `Option<()>` (`None`) — default;
  - `bool` — `keepdims` with default order;
  - `NormOrd` or `(NormOrd, bool)`;
  - `&str` / `isize` / `f64` (incl. `±inf`), alone or as `(ord, bool)`;
  - `MatrixNormArgs { ord, keepdims }`;
  - `MatrixNormArgs` / `NormOrd` parsed via `FromStr`.
- **No flat `(a, ord, keepdims)`**: the keepdims pair must be nested,
  `(a, (ord, keepdims))`. There is no axes argument; the matrix axes are the
  trailing two under `RowMajor` and leading two under `ColMajor`.
- **No mutable / in-place form**: the result is always a fresh real tensor
  (0-D for full reduction, `[1, 1]` under keepdims, batch + `[1, 1]` for stacks).

**`vector_norm`** (`vector_norm`, `vector_norm_f`):

- bare `vector_norm(a)` — default `2`-norm, all axes, `keepdims = false`.
- `vector_norm((a, args))` where `args: TryInto<VectorNormArgs>` accepts:
  - `()` / `Option<()>` (`None`), `bool`, `NormOrd`, `(NormOrd, bool)`;
  - `&str` / `isize` / `f64` alone, or `(ord, bool)`, or
    `(ord, AxesIndex<isize>)`, or `(ord, AxesIndex<isize>, bool)`;
  - `(NormOrd, AxesIndex<isize>)` and `(NormOrd, AxesIndex<isize>, bool)`;
  - `VectorNormArgs { ord, axes, keepdims }`;
  - `VectorNormArgs` / `NormOrd` via `FromStr` (`NormOrd` `FromStr` only knows
    `"fro"`/`"nuc"`).
- **Axes slot typing**: in tuple/struct form, `axes` must already be an
  `AxesIndex<isize>`. Bare integers, lists, or `None` in the axes slot do not
  compile; write `AxesIndex::Val(0)`, `AxesIndex::from(0isize)`,
  `AxesIndex::from([0isize, 2])`, `AxesIndex::from(vec![0isize, 2])`,
  `AxesIndex::None`, or `AxesIndex::from(())`.
- **`AxesIndex::None` vs `AxesIndex::from(())`**: `None` reduces all axes;
  `from(())` is the empty axis list and reduces nothing (per-element result; see
  §5.3 for the verified order-by-order values).
- `vector_norm` axes are **literal shape axes in both device orders** (unlike
  `matrix_norm`'s device-order matrix-axis pair).
- **No mutable / in-place form**: always a fresh real tensor.

**`solve_general`** (`solve_general`, `solve_general_f`):

- only the 2-tuple `solve_general((a, b))`; no bare, 1-tuple, 3-tuple, builder,
  transpose, or diagonal/unit-diagonal argument exists.
- `a`: `&Tensor`/`&TensorAny`, `TensorView`, `TensorMut`, owned `Tensor`.
- `b` (vector or matrix RHS): `&Tensor`/`&TensorAny`, `TensorView`, `TensorMut`,
  owned `Tensor`.
- Ownership blocks differ by backend, see §3.3.

**`solve_triangular`** (`solve_triangular`, `solve_triangular_f`):

- sub-args `(a, b)` (default `uplo`) and `(a, b, uplo)` with `uplo: FlagUpLo`
  (`Lower` / `Upper`);
- full-args `(a, b, Option<FlagUpLo>)` is also reachable: `None` selects the
  default and `Some(uplo)` selects explicit (all three verified in
  `doc_solve_triangular_basic_faer`);
- `a`/`b` ownership forms as for `solve_general`.
- only `Lower`/`Upper`: no `trans`/`Transpose`, no `diag`/unit-diagonal flag, no
  builder or single-operand form.

### 3.3 Ownership at a glance

**Norms** (both backends; read-only only):

| Input form | Result | Input modified? |
| --- | --- | --- |
| `&Tensor`, `TensorView`, `&TensorMut` (read-only) | fresh output | no |
| owned `Tensor` (consumed) | fresh output (pointer differs) | n/a |
| mutable `TensorMut` passed as `&`/read-only | fresh output | no |
| transposed / strided / off-order views | reduced by logical values | no |

**Solves** (both backends; "mutable" means `view_mut()` or owned):

| `a` \ `b` | read-only `b` | mutable / owned `b` |
| --- | --- | --- |
| read-only `a` | fresh output; `a`, `b` untouched | `Out = b` (view/buffer); `a` untouched; solved in place (contiguous in-order, or in a work buffer + write-back for off-order/strided); `x.as_ptr() == b.as_ptr()` |
| mutable / owned `a` | **Faer:** fresh output; `a` untouched; **BLAS: not implemented** (no `(mutable/owned a, read-only b)` block) | `Out = b`; `a` untouched even when mutable/owned; `x.as_ptr() == b.as_ptr()` |

Details and pointer evidence are in each family section. Key point for the doc
writer: **`a` is never written through**, even when passed mutably/owned; the
returned solution for a mutable/owned `b` aliases the caller's `b` buffer (the
solver may still use an internal work buffer for off-order or strided `b`, then
write it back). Because the public call returns `b` itself, `x.as_ptr()` equals
the original `b` buffer pointer even in the write-back cases.

### 3.4 Error mapping observed

| Trigger | Family / device | Variant | Observed message |
| --- | --- | --- | --- |
| rank < 2 input | `matrix_norm`, both | `InvalidLayout` | contains `expected at least 2 dimensions` |
| numeric order not in `{±1, ±2}` / `P(0)` | `matrix_norm`, both | `InvalidValue` | `matrix_norm: invalid norm order {p} for a matrix` (e.g. `0 for a matrix`) |
| unknown string / parsed args | `matrix_norm`, both | `InvalidValue` | `invalid norm order '{s}'` (e.g. `'nofro'`) |
| `'fro'`/`'nuc'` order | `vector_norm`, both | `InvalidValue` | `vector_norm: 'fro' is not a vector norm order` / `'nuc' ...` |
| unknown string | `vector_norm`, both | `InvalidValue` | `invalid norm order '{s}'` |
| axis out of range | `vector_norm`, both | `AxisError` | `{ axis: 5, ndim: 2 }` / `{ axis: -5, ndim: 2 }` (original axis preserved); still raised on empty input (`{ axis: 9, ndim: 2 }`) |
| duplicate axes `[0, 0]` | `vector_norm`, both | `InvalidValue` | contains `Duplicate axes are not allowed.` |
| `a` rank < 2 | solves, both | `InvalidLayout` | `{op}: a must be at least 2-D, got 1` |
| non-square `a` | solves, both | `InvalidLayout` | `{op}: a must be square, got 2x3` |
| `b` 0-D | solves, both | `InvalidLayout` | `{op}: b must have at least 1 dimension` |
| 1-D `b` length mismatch (2-D `a`) | solves, Faer | `InvalidLayout` | `{op}: vector b length must match a, got 3 vs 2` |
| 1-D `b` length mismatch (2-D `a`) | solves, BLAS | `InvalidLayout` | `{op}: b's row dimension must match a, got 3 vs 2` |
| matrix `b` row mismatch | solves, both | `InvalidLayout` | `{op}: b's row dimension must match a, got 3 vs 2` |
| BLAS rank rule (1-D `b`, stacked `a`) | solves, BLAS | `InvalidLayout` | `{op}: b must be (..., M, K) or (..., M) for a's rank, got b of rank 1 for a of rank 3` |
| batch broadcast mismatch | solves, both | `InvalidLayout` | `Broadcasting failed. : d1 = 3 not equal to d2 = 2` (printed form from probes; tests assert `Broadcasting failed`) |
| in-place solve cannot grow `b`'s batch | solves, Faer | `InvalidLayout` | `{op}: an in-place solve needs the solution shape to equal b's shape` |
| in-place solve cannot grow `b`'s batch | solves, BLAS | `InvalidLayout` | `solve: in-place solve cannot grow b's batch to the broadcast shape; pass an immutable b` |
| singular general solve (`GESV` info) | `solve_general`, OpenBLAS | `InvalidValue` | `Lapack GESV (info = 2)` (printed error: `Error::InvalidValue : Lapack GESV (info = 2)`) |
| singular general solve | `solve_general`, Faer | **no error** | returns `Ok` with `NaN` entries (see §6) |
| zero diagonal triangular solve | `solve_triangular`, both | **no error** | returns `Ok([inf])` for a 1x1 zero matrix (see §7) |
| mixed default orders in one op | all | `DeviceMismatch` | observed in a residual matmul when one tensor was on a RowMajor device and another on a ColMajor device |

`{op}` is `solve_general` or `solve_triangular`. A `FaerError` path exists for
SVD failure (`Faer SVD error: ...`), but was not triggerable through the public
API in these tests.

### 3.5 Backend divergence: RHS rank semantics

This is the single most important cross-backend fact for the solve docs. The
two backends use **different `solve_plan` implementations**:

- **Faer** (`src/faer_impl/batch.rs::solve_plan`): array-API rule — `b` is a
  vector iff `b.ndim() == 1`; otherwise `b` is a matrix stack `(..., M, K)`.
- **BLAS** (`src/stack.rs::solve_plan`): vector form is relative to `a` —
  `b` has `ndim_a - 2` batch axes and either 1 inner axis (vector) or 2 (matrix);
  `b` must have rank `ndim_a - 1` or `ndim_a`.

Observed with `a` shape `[2, 2, 2]` (slots `A, 2A`) and RHS shapes (RowMajor):

| `b` shape / content | Faer result | OpenBLAS result |
| --- | --- | --- |
| `[2, 2]` = `B` (2-D matrix) | matrix RHS broadcast: shape `[2, 2, 2]`, slots `X0`, `0.5 X0` | interpreted as two batch vectors (rows of `B`): shape `[2, 2]`, `[[ 1.5 2.5]\n [ 1 1.75]]` (general) / `[[ 1 0.75]\n [ 1.5 0.625]]` (triangular) |
| `[2]` = `b` vector | 1-D vector broadcast over batch: shape `[2, 2]`, slots `A⁻¹b`, `(2A)⁻¹b` | **`InvalidLayout`** (`b must be (..., M, K) or (..., M) for a's rank`) |
| `[1, 2, 2]` (leading singleton batch) | matrix broadcast: shape `[2, 2, 2]` | matrix broadcast: shape `[2, 2, 2]` — **the portable broadcast form** (verified equal on both) |
| `[3, 2, 2]` = matched 3-slot stack | matrix solve: shape `[3, 2, 2]` | matrix solve: shape `[3, 2, 2]` — **portable** |
| `[3, 2]` = batch of 3 vectors | **`InvalidLayout`** (row dim 3 vs `M = 2`) | batched-vector form: shape `[3, 2]` — **BLAS-only for stacked `a`** |

Consequences for docs:

- A matrix right-hand side with a **2-D** `a` (`(M, M)` and `(M, K)` or `(M,)`)
  behaves identically on both backends and is the safe example form.
- **Matched batch stacks** (`a` `[..., M, M]`, `b` `[..., M, K]` with the same
  batch shape, e.g. 3-D `[2, 2, 2]` vs `[2, 2, 2]`) agree on both backends and
  are the portable stacked example.
- To broadcast a single matrix RHS over a stack, give `b` a leading singleton
  batch, `[1, M, K]`; this is matrix form on both backends (verified).
- **Batched vector RHS is not backend-portable** for stacked `a`: Faer wants a
  1-D `b` (broadcast), BLAS wants `(..., M)` (rank `ndim_a - 1`). No single
  argument shape yields the same vector solve on both backends when `a` is
  stacked. For a backend-agnostic doc, either show 2-D `a` with 1-D `b`, or
  show matched matrix stacks, or loop over slices.
- The same rank rules hold for `solve_general` and `solve_triangular`.

### 3.6 Display formatting facts (for `//` expected-output lines)

- 1-D: `[ 1 2]`, `[ 1 1.25]`, `[ -74 1.5]`, `[ 1.5 2]` (one leading space per
  element). Empty 1-D: `[]`.
- 2-D: `[[ 1 2]\n [ 1.25 1.5]]`; first row has no extra indent, subsequent rows
  one leading space.
- 3-D: a blank line separates the 2-D blocks; each block's first row has one
  leading space (from the block), subsequent rows two leading spaces:
  `[[[ 1.75 2]\n  [ 2.5 3]]\n\n [[ 0 0.5]\n  [ 0.5 0]]]`. In `//` comments:
  prefix each printed line with `// ` and use a bare `//` for the blank line.
- 0-D scalar: bare number, shape `[]`; `keepdims` on a full reduction:
  `[[ 5]]` for 2-D / `[ 5]` for 1-D, shapes `[1, 1]` / `[1]`.
- Shapes via `format!("{:?}", t.shape())`: `[]`, `[1]`, `[2]`, `[2, 1]`,
  `[1, 1]`, `[2, 2]`, `[2, 2, 2]`, `[2, 1, 1]`, `[1, 1, 2]`, `[2, 2, 3]`,
  `[2, 3]`, `[3, 2]`, `[3, 2, 2]`.
- Complex Display (`num::Complex`): `1.75+0i`, `2.5+0i`, `[ 1.5+0i 2+0i]`; norm
  outputs are real, so complex norm results print as plain reals (`13`, `17`).
- `f32` prints like `f64` for integral values (`5`).
- `NaN` prints `NaN` (`[ NaN NaN]`), `inf` prints `inf` (`[ inf]`).
- General `p` norms are computed with `powf`/`ln`; their display is not
  asserted byte-for-byte in tests (see §5.7). SVD-backed matrix orders are exact
  only on chosen data; avoid pasting a rounded/SVD display without a test.

## 4. `matrix_norm`

### 4.1 Forms exercised

- Bare `matrix_norm(&a)` default (`'fro'`, scalar `5`).
- `(a, args)` with `()`, `None`, `MatrixNormArgs::default()`, `NormOrd::None`,
  every `NormOrd` variant (`Fro`, `Nuc`, `P(±1)`, `P(±2)`, `Inf`, `NegInf`),
  strings `"fro"`/`"nuc"`, integers `±1/±2`, floats `±1.0/±2.0/±inf`, bare
  `bool`, `(ord, bool)` pairs, `MatrixNormArgs { ord, keepdims }`,
  `FromStr`-parsed `MatrixNormArgs`/`NormOrd`.
- Input spellings: `&Tensor`, `TensorView`, owned `Tensor`, `&TensorMut`
  (read-only), transposed view, strided view, off-order view, 2-D/3-D/empty.
- Backends: full Faer matrix + OpenBLAS parity (orders, stack, rectangular,
  complex).
- Error paths via `matrix_norm_f` on both backends.

### 4.2 Forms not accepted / not exercisable

- No flat `(a, ord, keepdims)`; use `(a, (ord, keepdims))`. No axes argument.
- No mutable/in-place result form (always fresh real output).
- `Option<NormOrd>` is not a recognized args conversion; only `Option<()>`
  (`None`) for "use defaults". `Some(())` would also resolve to defaults
  (source-checked, not tested).
- `"inf"` is not a string order; `0`, `±3`, `0.5`, `P(0.0)` are rejected for
  matrices.
- CUDA/other BLAS devices not run.

### 4.3 Verified numeric reference

`diag(3, 4)` (`[[3, 0], [0, 4]]`), Faer and OpenBLAS:

| Order | Display | Shape |
| --- | --- | --- |
| default / `fro` / `NormOrd::None` / `NormOrd::Fro` | `5` | `[]` |
| `nuc` | `7` | `[]` |
| `1` / `P(1)` | `4` | `[]` |
| `-1` / `P(-1)` | `3` | `[]` |
| `2` / `P(2)` | `4` | `[]` |
| `-2` / `P(-2)` | `3` | `[]` |
| `inf` | `4` | `[]` |
| `-inf` | `3` | `[]` |
| `("fro", true)` / `("nuc", true)` / `(1, true)` / `(P(-1), true)` / `(-inf, true)` | `[[ 5]]`, `[[ 7]]`, `[[ 4]]`, `[[ 3]]`, `[[ 3]]` | `[1, 1]` |

Stacks: data `[3, 0, 0, 4, 6, 0, 0, 8]`, shape `[2, 2, 2]`, slots `diag(3, 4)`
and `diag(6, 8)`:

| Device / layout | fro | nuc | 1 | -1 | inf | -inf | fro keepdims | nuc keepdims |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RowMajor (`.c()`) | `[ 5 10]` | `[ 7 14]` | `[ 4 8]` | `[ 3 6]` | `[ 4 8]` | `[ 3 6]` | `[[[ 5]]\n\n [[ 10]]]` shape `[2, 1, 1]` | `[[[ 7]]\n\n [[ 14]]]` |
| ColMajor (native `[2, 2, 2]` on ColMajor device; matrix axes leading) | `[ 5 10]` | `[ 7 14]` | `[ 4 8]` | (not separately asserted) | `[ 4 8]` | (not separately asserted) | `[[[ 5 10]]]` shape `[1, 1, 2]` | `[[[ 7 14]]]` |

Both stacks are tested on Faer; OpenBLAS checks `fro`, `nuc`, `fro keepdims`
for both orders.

Rectangular `[[1, 2, 3], [4, 5, 6]]`: on RowMajor and on a ColMajor device,
`1` → `9`, `-1` → `5`, `inf` → `15`, `-inf` → `6`; on an off-order F layout of a
RowMajor device, `1` → `9`, `inf` → `15`. `fro` = `sqrt(91)` (checked with
allclose, not pasted as an exact display).

Non-symmetric `[[1, 2], [3, 4]]` (ownership test): `1` → `6`, `-1` → `4`,
`inf` → `7`, `-inf` → `3`; transpose: `1` → `7`, `inf` → `6`, `-1` → `3`,
`-inf` → `4`; strided even-column view of `[[1, 2, 3], [4, 5, 6]]`: `1` → `9`,
`inf` → `15`.

Complex `diag(3+4i, 12)`, real output `f64`: Faer `fro 13`, `nuc 17`, `1 12`,
`-1 5`, `2 12`, `-2 5`, `inf 12`, `-inf 5`; OpenBLAS `fro 13`, `nuc 17`,
`1 12`, `-1 5`. `f32` `diag(3, 4)`: `fro` → `5` (`to_scalar::<f32>() = 5.0`).

Empty input `[0, 3]`: every valid order returns `0` shape `[]` (Faer all nine
orders incl. default/±1/±2/±inf/fro/nuc; OpenBLAS subset), while an invalid order
on an empty input is still `InvalidValue`. `[0, 2, 2]`: `fro` → `[]` shape `[0]`;
keepdims → `[]` shape `[0, 1, 1]`.

### 4.4 Candidate visible examples

All use `DeviceFaer` (`linalg` + `faer`) with real `f64`; outputs printed are
the exact asserted `Display` strings. OpenBLAS parity assertions cover C1 (all
orders), C2 (`fro`/`nuc`/`fro keepdims` on both orders) and C3 (all four orders).

**C1 (primary) — default order, order names, and keepdims on `diag(3, 4)`**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![3.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));
let fro = rt::linalg::matrix_norm(&a);
let nuc = rt::linalg::matrix_norm((a.view(), "nuc"));
let one = rt::linalg::matrix_norm((a.view(), 1));
println!("{fro}");
// 5
println!("{nuc}");
// 7
println!("{one}");
// 4
let kept = rt::linalg::matrix_norm((a.view(), ("nuc", true)));
println!("{kept}");
// [[ 7]]
# assert_eq!(format!("{fro}"), "5");
# assert_eq!(format!("{nuc}"), "7");
# assert_eq!(format!("{one}"), "4");
# assert_eq!(format!("{kept}"), "[[ 7]]");
```

**C2 — stacks: matrix axes follow the device order**

```rust
# use rstsr::prelude::*;
# let mut row = DeviceFaer::default();
# row.set_default_order(RowMajor);
# let mut col = DeviceFaer::default();
# col.set_default_order(ColMajor);
let data = vec![3.0_f64, 0.0, 0.0, 4.0, 6.0, 0.0, 0.0, 8.0];
let a_row = rt::asarray((data.clone(), [2, 2, 2].c(), &row));
let one = rt::linalg::matrix_norm((a_row.view(), 1));
println!("{one}");
// [ 4 8]
let kept_row = rt::linalg::matrix_norm((a_row.view(), ("fro", true)));
println!("{kept_row}");
// [[[ 5]]
//
//  [[ 10]]]
let a_col = rt::asarray((data, [2, 2, 2], &col));
let fro_col = rt::linalg::matrix_norm((a_col.view(), "fro"));
println!("{fro_col}");
// [ 5 10]
let kept_col = rt::linalg::matrix_norm((a_col.view(), ("fro", true)));
println!("{kept_col}");
// [[[ 5 10]]]
# assert_eq!(format!("{one}"), "[ 4 8]");
# assert_eq!(format!("{kept_row}"), "[[[ 5]]\n\n [[ 10]]]");
# assert_eq!(format!("{fro_col}"), "[ 5 10]");
# assert_eq!(format!("{kept_col}"), "[[[ 5 10]]]");
```

**C3 — rectangular matrix: the four exact integer orders**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
let n1 = rt::linalg::matrix_norm((a.view(), 1));
let nm1 = rt::linalg::matrix_norm((a.view(), -1));
let ninf = rt::linalg::matrix_norm((a.view(), f64::INFINITY));
let nninf = rt::linalg::matrix_norm((a.view(), f64::NEG_INFINITY));
println!("{n1} {nm1} {ninf} {nninf}");
// 9 5 15 6
# assert_eq!(format!("{n1} {nm1} {ninf} {nninf}"), "9 5 15 6");
```

(If the docs want a single order per line, split the last `println!` into four;
the four values are individually asserted in `doc_matrix_norm_stacked_orders_faer`.)

### 4.5 Ownership facts observed

- All read-only forms (`&a`, `a.view()`, `&mut a` passed by shared reference, and
  an owned `a` that is consumed) give the same value; a read-only input is never
  modified (asserted by allclose before/after).
- The result is always a fresh real tensor; `n.as_ptr() != a.as_ptr()`.
- No mutable / in-place output form exists.
- Transposed, strided, and off-order views are reduced by their logical values.

### 4.6 Failure conditions observed

- rank < 2 (1-D `[2]` and 0-D scalar): `InvalidLayout`, message contains
  `expected at least 2 dimensions`.
- Numeric orders `0`, `3`, `-3`, `0.5`, `P(0.0)`: `InvalidValue`,
  `matrix_norm: invalid norm order ... for a matrix` (exact checked for `0`:
  `matrix_norm: invalid norm order 0 for a matrix`).
- Strings `"nofro"`, `"inf"`, `"Fro"`, `"FRO"`: `InvalidValue`,
  `invalid norm order '...'`; `"nofro".parse::<MatrixNormArgs>()` is `Err`.
- Empty `[0, 3]` with an invalid order still errors (`InvalidValue`).

### 4.7 Surprises / for the writer

- `matrix_norm` accepts the single-operand bare form (`matrix_norm(&a)`) and
  *(a, ())*, *(a, None)*, *(a, true)*, but keepdims with an order needs
  `(a, (ord, true))` — no flat 3-tuple.
- `2`/`-2`/`nuc` are SVD-backed; they are exact on `diag` test data but on a
  generic matrix they produce long floats. Prefer the `±1`/`±inf` orders or
  diagonal data for visible exact outputs, and check `fro` with allclose when
  it is irrational.
- On an empty matrix (`[0, 3]`), every valid order is `0`, but an invalid order
  still fails — the order is validated before the empty short-circuit.
- `nuc` is the sum of singular values (`7` for `diag(3, 4)`), not `det`/`trace`.
- The matrix axes are **device-order dependent** (trailing two RowMajor, leading
  two ColMajor), which changes the shape of keepdims results (`[2, 1, 1]` vs
  `[1, 1, 2]`) while the flat values `[ 5 10]` stay the same for the test data.

## 5. `vector_norm`

### 5.1 Forms exercised

- Bare `vector_norm(&v)` default (2-norm, all axes).
- `(v, args)` with `()`, `None`, `VectorNormArgs::default()`, `NormOrd::None`,
  `P(0.0/1.0/2.0/3.0/-1.0/-2.0)`, `Inf`, `NegInf`, strings `"fro"`/`"nuc"` (for
  the error path), integers/floats, bare `bool`, `(ord, bool)`,
  `(ord, AxesIndex)`, `(ord, AxesIndex, bool)`, `VectorNormArgs` struct, and
  `FromStr` args.
- Axes spellings: `AxesIndex::None`, `AxesIndex::Val(0)`, `AxesIndex::from(0isize)`,
  `AxesIndex::from(-1isize)`, `AxesIndex::from([0isize])`,
  `AxesIndex::from([0isize, 2])`, `AxesIndex::from(vec![0isize, 2])`,
  `AxesIndex::from(())` (the last one additionally for orders `2`, `1`, `0`,
  `±inf`, `-1` on a signed matrix).
- Inputs: 1-D, 2-D, 3-D, 0-D, empty `[0]` / `[0, 3]`, complex `c64`, `f32`,
  transposed, strided, off-order views, both backends.
- Error paths via `vector_norm_f` on both backends.

### 5.2 Forms not accepted / not exercisable

- Axes slot in tuple/struct must be `AxesIndex<isize>`; `(v, (2, 0))`,
  `(v, (2, [0]))`, `(v, (2, None))` do not compile — only `AxesIndex` values.
  (The bare `None` that works is the *args* slot, `(v, None)`, meaning defaults.)
- `None` in the args slot is `Option<()>` (defaults), not "no axes".
- No mutable/in-place result form; no `fro`/`nuc` vector orders; no string
  `"inf"`.
- `AxesIndex::from(())` is the empty reduction, not "all axes"; "all axes" is
  `AxesIndex::None`.
- CUDA/other BLAS devices not run.

### 5.3 Verified numeric reference

Vector `[3, 0, 4]`: default/2 → `5`; `1` → `7`; `0` → `2`; `inf` → `4`;
`-inf` → `0`; `3` → ≈ `4.497941445275415` (allclose to `91^(1/3)`; display not
string-asserted); keepdims: `(v, true)` → `[ 5]` shape `[1]`, `(1, true)` →
`[ 7]`, `(P(0), true)` → `[ 2]`, `(inf, true)` → `[ 4]`, struct `P(1)` keepdims →
`[ 7]`. `0-D` `-3.0`: bare → `3` shape `[]`; `(2, AxesIndex::None, true)` → `3`
shape `[]`.

General `p`:

| Input | Order | Display |
| --- | --- | --- |
| `[0, 2]` | `3` | `2` |
| `[0, 2]` | `4` | `2` |
| `[0, 2]` | `2`, `1`, `inf` | `2` |
| `[0, 2]` | `-inf` | `0` |
| `[0, 2]` | `0` | `1` |
| `[0, 4]` | `0.5` | `4` |
| `[1, 1]` | `-1` | `0.5` |
| `[1, 1]` | `-2` | `2^(-0.5)` (allclose only) |
| `[3, 0, 4]` | `-1` | `0` (IEEE: `0^-1 = inf`, `inf^-1 = 0`) |
| `[3, 0, 4]` | `3` | ≈ `4.497941445275415` (allclose only) |

Axes on `A = [[3, 4], [0, 0]]` (literal shape axes):

| Call | Display | Shape |
| --- | --- | --- |
| order 2, axis 0 | `[ 3 4]` | `[2]` |
| order 2, axis 1 / axis `-1` | `[ 5 0]` | `[2]` |
| order 1, axis 0 | `[ 3 4]` | `[2]` |
| order 1, axis 1 | `[ 7 0]` | `[2]` |
| order 0, axis 0 | `[ 1 1]` | `[2]` |
| order 0, axis 1 | `[ 2 0]` | `[2]` |
| order inf, axis 0 | `[ 3 4]` | `[2]` |
| order inf, axis 1 | `[ 4 0]` | `[2]` |
| order -inf, axis 1 | `[ 3 0]` | `[2]` |
| order 2, axis 1, keepdims | `[[ 5]\n [ 0]]` | `[2, 1]` |
| order 2, axis 0, keepdims | `[[ 3 4]]` | `[1, 2]` |
| order 2, all axes (`None`) | `5` | `[]` |
| order 2, all axes, keepdims | `[[ 5]]` | `[1, 1]` |
| order 2, list `[0, 1]` | `5` | `[]` |
| empty axis list `AxesIndex::from(())`, order 1 (on `[[3, 4], [0, 0]]`) | `[[ 3 4]\n [ 0 0]]` | `[2, 2]` |
| empty axis list, order 2 / 1 / ±inf / negative `p` (on `[[-3, 4], [0, -2]]`) | `[[ 3 4]\n [ 0 2]]` (per-element `\|x\|`) | `[2, 2]` |
| empty axis list, order 0 (on `[[-3, 4], [0, -2]]`) | `[[ 1 1]\n [ 0 1]]` (nonzero indicator) | `[2, 2]` |

3-D `[2, 2, 2]`, RowMajor data `[3, 0, 0, 4, 0, 0, 0, 0]` (nonzeros at
`(0, 0, 0) = 3` and `(0, 1, 1) = 4`): list `[0, 2]` → `[ 3 4]` shape `[2]`;
`[0, 2]` keepdims → `[[[ 3]\n  [ 4]]]` shape `[1, 2, 1]`; list `[0, 1]` →
`[ 3 4]`; axis 1 → `[[ 3 4]\n [ 0 0]]` shape `[2, 2]`; all axes → `5`;
all axes keepdims → `[[[ 5]]]` shape `[1, 1, 1]`.

Views: `m = [[1, 2, 3], [4, 5, 6]]`: order 1 overall → `21`; `m.t()` order 1 →
`21`; axis 1 → `[ 6 15]`; `m.t()` axis 0 → `[ 6 15]`; strided even-column view
`[[1, 2, 3], [4, 5, 6]]`: axis 0 order 1 → `[ 5 7 9]` shape `[3]`, axis 1 order
1 → `[ 6 15]` shape `[2]`.

ColMajor device, same literal axes (logical `[[3, 4], [0, 0]]`): axis 0 order 2
→ `[ 3 4]`, axis 1 order 2 → `[ 5 0]`, axis 1 order 1 → `[ 7 0]`.

Complex `[3+4i, 12]` (real output `f64`): Faer order 2 → `13`, order 1 → `17`,
inf → `12`, -inf → `5`, order 0 → `2`; OpenBLAS order 2 → `13`, order 1 → `17`,
inf → `12`. `f32` `[3, 0, 4]` (Faer): order 2 → `5` (`to_scalar::<f32>() = 5.0`).

Empty: `[0, 3]` axis 1 → `[]` shape `[0]`; axis 0 → `[ 0 0 0]` shape `[3]`;
`[0]` order 2 or -inf → `0` shape `[]`; invalid axis 9 on `[0, 3]` still
`AxisError { axis: 9, ndim: 2 }`.

### 5.4 Candidate visible examples

All use `DeviceFaer` (`linalg` + `faer`) with real `f64`; outputs printed are
the exact asserted `Display` strings. OpenBLAS parity assertions cover C1 (all
listed orders and keepdims), C2's `ax0`, `ax1`, keepdims `[[ 5]\n [ 0]]`,
all-axes `5`, and `ax1` 1-norm, and C3's 0-D `3`; the remaining C2/C3 lines are
Faer-asserted only.

**C1 (primary) — default 2-norm and the exact orders of the 3-4-5 vector**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let v = rt::asarray((vec![3.0_f64, 0.0, 4.0], [3].c(), &device));
let n2 = rt::linalg::vector_norm(&v);
let n1 = rt::linalg::vector_norm((v.view(), 1));
let n0 = rt::linalg::vector_norm((v.view(), 0));
let ninf = rt::linalg::vector_norm((v.view(), f64::INFINITY));
println!("{n2}");
// 5
println!("{n1}");
// 7
println!("{n0}");
// 2
println!("{ninf}");
// 4
let kept = rt::linalg::vector_norm((v.view(), true));
println!("{kept}");
// [ 5]
# assert_eq!(format!("{n2}"), "5");
# assert_eq!(format!("{n1}"), "7");
# assert_eq!(format!("{n0}"), "2");
# assert_eq!(format!("{ninf}"), "4");
# assert_eq!(format!("{kept}"), "[ 5]");
```

**C2 — axis, axes list, and keepdims on `[[3, 4], [0, 0]]`**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![3.0_f64, 4.0, 0.0, 0.0], [2, 2].c(), &device));
let ax0 = rt::linalg::vector_norm((a.view(), (2, AxesIndex::Val(0))));
let ax1 = rt::linalg::vector_norm((a.view(), (2, AxesIndex::Val(1))));
println!("{ax0}");
// [ 3 4]
println!("{ax1}");
// [ 5 0]
let kept = rt::linalg::vector_norm((a.view(), (2, AxesIndex::Val(1), true)));
println!("{kept}");
// [[ 5]
//  [ 0]]
let all = rt::linalg::vector_norm((a.view(), (2, AxesIndex::None)));
let all_kept = rt::linalg::vector_norm((a.view(), (2, AxesIndex::None, true)));
println!("{all}");
// 5
println!("{all_kept}");
// [[ 5]]
# assert_eq!(format!("{ax0}"), "[ 3 4]");
# assert_eq!(format!("{ax1}"), "[ 5 0]");
# assert_eq!(format!("{kept}"), "[[ 5]\n [ 0]]");
# assert_eq!(format!("{all}"), "5");
# assert_eq!(format!("{all_kept}"), "[[ 5]]");
```

**C3 — general `p` and the 0-D case (exact outputs only)**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let v11 = rt::asarray((vec![1.0_f64, 1.0], [2].c(), &device));
let pm1 = rt::linalg::vector_norm((v11.view(), -1));
println!("{pm1}");
// 0.5
let v04 = rt::asarray((vec![0.0_f64, 4.0], [2].c(), &device));
let phalf = rt::linalg::vector_norm((v04.view(), 0.5));
println!("{phalf}");
// 4
let v02 = rt::asarray((vec![0.0_f64, 2.0], [2].c(), &device));
let p3 = rt::linalg::vector_norm((v02.view(), 3));
println!("{p3}");
// 2
let x0 = rt::from_scalar(-3.0_f64, &device);
let n0d = rt::linalg::vector_norm(x0.view());
println!("{n0d}");
// 3
# assert_eq!(format!("{pm1}"), "0.5");
# assert_eq!(format!("{phalf}"), "4");
# assert_eq!(format!("{p3}"), "2");
# assert_eq!(format!("{n0d}"), "3");
```

For a general non-integer `p` example in prose: `[3, 0, 4]` with `p = 3` yields
`4.497941445275415` on this host (test checks allclose to `91^(1/3)`); do not put
that display in an exact-output doctest without a matching numeric check.

### 5.5 Ownership facts observed

- `&v`, `v.view()`, owned `v`, `&mut v` passed by shared reference, and
  `&TensorMut` read-only all agree; the input is unchanged after each call.
- Output is fresh (`n.as_ptr() != v.as_ptr()`); no mutable output form.
- Transposed and strided views reduce their logical values.

### 5.6 Failure conditions observed

- `"fro"` / `"nuc"` strings and `NormOrd::Fro` / `NormOrd::Nuc` (also with
  `(NormOrd::Fro, AxesIndex::None)`): `InvalidValue`,
  `vector_norm: 'fro' is not a vector norm order` / `'nuc' ...`.
- `"nofro"`, `"inf"`, `"Fro"`: `InvalidValue`, `invalid norm order '...'`;
  `"nofro".parse::<VectorNormArgs>()` is `Err(InvalidValue)`;
  `"fro".parse::<VectorNormArgs>()` is `Ok` but the subsequent call errors.
- Axes out of range: `AxisError { axis: 5, ndim: 2 }` and
  `AxisError { axis: -5, ndim: 2 }`; on empty `[0, 3]`, axis 9 →
  `AxisError { axis: 9, ndim: 2 }`.
- Duplicate axes `[0, 0]`: `InvalidValue`, message contains
  `Duplicate axes are not allowed.`

### 5.7 Surprises / for the writer

- `vector_norm` defaults to the **2-norm** while `matrix_norm` defaults to
  **`'fro'`**; `NormOrd::None` follows each operation's own default.
- Axes are **literal shape axes** regardless of device order; the contrast with
  `matrix_norm` (device-order matrix-axis pair) is worth stating explicitly.
- `AxesIndex::from(())` reduces **nothing**; it applies the order elementwise
  (verified on `[[-3, 4], [0, -2]]`): orders `2`, `1`, `inf`, `-inf` and negative
  `p` return `|x|` (`[[ 3 4]\n [ 0 2]]`); order `0` returns the nonzero
  indicator (`[[ 1 1]\n [ 0 1]]`). Do not describe `from(())` as "default";
  defaults are `()`/`None` args or `AxesIndex::None`.
- `p = 0` counts nonzeros (`[3, 0, 4]` → `2`); `p < 0` uses the reciprocal-power
  sum, so a zero entry makes `0^p = inf` and the result `0` (IEEE, no error);
  `p = 0.5` uses `|x|^p` then squares; general p results are floating and should
  be checked numerically, not by exact display.
- Empty input behavior: `[0]` → `0`; `[0, 3]` reduced over the empty axis →
  empty `[]` shape `[0]`, reduced over the length-3 axis → three zeros
  `[ 0 0 0]` shape `[3]`. Invalid axes are still rejected on empty input.
- `vector_norm` accepts 0-D input (`|x|`); `matrix_norm` rejects it.
- Complex input returns a **real** scalar (`c64 → f64`, `f32 → f32`).

## 6. `solve_general`

### 6.1 Forms exercised

- 2-tuple `solve_general((a, b))` on both backends; matrix RHS, vector RHS;
  2-D `a`, stacked `a`; matched batches, broadcast batches; RowMajor and
  ColMajor devices; off-order `.f()` views.
- Ownership: read-only/read-only, read-only + mutable `b`, read-only + owned `b`,
  mutable/owned `a` + read-only `b` (Faer), mutable `a` + mutable `b`, owned
  `a` + mutable `b`, mutable `a` + owned `b`, owned `a` + owned `b`; off-order
  and strided mutable `b` write-back; pointer checks.
- Complex `c64` (real-valued data in complex dtype) on both backends
  (sub-args and residual checks).
- Error paths `solve_general_f` on both backends; singular cases on both.

### 6.2 Forms not accepted / not exercisable

- No single-operand, 1-tuple, or 3+-tuple form; no `uplo`, `trans`, `diag`,
  builder, or factorized form.
- **BLAS has no `(mutable/owned a, read-only b)` block**; that combination is
  Faer-only. (Source-checked; not compiled as a negative test.)
- Batched vector RHS has no portable shape across backends (§3.5).
- `a` and `b` must be on the same device (same default order); mixing RowMajor
  and ColMajor devices is `DeviceMismatch`.
- CUDA/other BLAS devices not run.

### 6.3 Verified values

Primary `A = [[0, 2], [4, 0]]`, `B = [[5, 6], [7, 8]]`, `b = [4, 6]`
(exact on Faer and OpenBLAS):

| Call | Display | Shape |
| --- | --- | --- |
| matrix RHS, 2-D `a` | `[[ 1.75 2]\n [ 2.5 3]]` | `[2, 2]` |
| vector RHS, 2-D `a` | `[ 1.5 2]` | `[2]` |
| off-order `a` (`.f()` on RowMajor device) | `[[ 1.75 2]\n [ 2.5 3]]` (same) | `[2, 2]` |

`A⁻¹ = [[0, 0.25], [0.5, 0]]`; `B1 = [[2, 0], [0, 4]]` gives
`A⁻¹B1 = [[0, 1], [1, 0]]`; `2A = [[0, 4], [8, 0]]`; `4A = [[0, 8], [16, 0]]`;
`2B = [[10, 12], [14, 16]]`.

Faer RowMajor 3-slot stack (slots `A, 2A, 4A`; RHS slots `B, B1, 2B`):

```text
[[[ 1.75 2]
  [ 2.5 3]]

 [[ 0 0.5]
  [ 0.5 0]]

 [[ 0.875 1]
  [ 1.25 1.5]]]      shape [3, 2, 2]
```

Faer RowMajor broadcast / vector / ColMajor forms:

| Case | Display | Shape |
| --- | --- | --- |
| `a` stack `[A, 2A]` + single matrix `B` (matrix broadcast) | `[[[ 1.75 2]\n  [ 2.5 3]]\n\n [[ 0.875 1]\n  [ 1.25 1.5]]]` | `[2, 2, 2]` |
| `a` stack `[A, 2A, 4A]` + single matrix `B` | slots `X0, 0.5 X0, 0.25 X0` = `[[[ 1.75 2]\n  [ 2.5 3]]\n\n [[ 0.875 1]\n  [ 1.25 1.5]]\n\n [[ 0.4375 0.5]\n  [ 0.625 0.75]]]` | `[3, 2, 2]` |
| single `A` + RHS stack `[B, B1, 2B]` | `[[[ 1.75 2]\n  [ 2.5 3]]\n\n [[ 0 1]\n  [ 1 0]]\n\n [[ 3.5 4]\n  [ 5 6]]]` | `[3, 2, 2]` |
| `a` stack `[A, 2A, 4A]` + 1-D `b = [4, 6]` (Faer) | `[[ 1.5 2]\n [ 0.75 1]\n [ 0.375 0.5]]` | `[3, 2]` |
| ColMajor 3-slot stack (matrix axes leading; slots `A,2A,4A`; RHS `B,B1,2B`) | `[[[ 1.75 0 0.875]\n  [ 2 0.5 1]]\n\n [[ 2.5 0.5 1.25]\n  [ 3 0 1.5]]]` | `[2, 2, 3]` |
| ColMajor 3-slot + 1-D `b` (Faer) | `[[ 1.5 0.75 0.375]\n [ 2 1 0.5]]` | `[2, 3]` |
| ColMajor 3-slot + single matrix `B` (Faer broadcast) | `[[[ 1.75 0.875 0.4375]\n  [ 2 1 0.5]]\n\n [[ 2.5 1.25 0.625]\n  [ 3 1.5 0.75]]]` | `[2, 2, 3]` |

OpenBLAS 3-slot forms: RowMajor matched matrix stack is the same display as
Faer (`[3, 2, 2]`); RowMajor vector form uses `b` shape `[3, 2]` (rows
`[4, 6]`) and gives `[[ 1.5 2]\n [ 0.75 1]\n [ 0.375 0.5]]` shape `[3, 2]`;
ColMajor matched matrix stack is the same display as Faer (`[2, 2, 3]`);
ColMajor vector form uses `b` shape `[2, 3]` F-order and gives
`[[ 1.5 0.75 0.375]\n [ 2 1 0.5]]` shape `[2, 3]`.

Backend rank-rule cases (`a [2,2,2]` = `[A, 2A]`, `b = B`), see §3.5:

- Faer: `[[[ 1.75 2]\n  [ 2.5 3]]\n\n [[ 0.875 1]\n  [ 1.25 1.5]]]`, shape
  `[2, 2, 2]`; residual holds per slot against `B`.
- OpenBLAS: `[[ 1.5 2.5]\n [ 1 1.75]]`, shape `[2, 2]`; residual holds per slot
  against the two rows of `B` (`A @ [5, 6] = [5, 6]`, `2A @ [7, 8] = [7, 8]`).
- Portable `[1, 2, 2]` `B` on both: same output as Faer above, shape `[2, 2, 2]`.
- `a [2,2,2]` + 1-D `b`: Faer `[[ 1.5 2]\n [ 0.75 1]]` shape `[2, 2]`;
  OpenBLAS `InvalidLayout` (`b must be (..., M, K) or (..., M) for a's rank`).
- `a [3,2,2]` + `b [2,2]`: Faer shape `[3, 2, 2]`; OpenBLAS `InvalidLayout`
  (`Broadcasting failed`).

Complex `c64` (Faer and OpenBLAS): matrix RHS → `[[ 1.75+0i 2+0i]\n [ 2.5+0i 3+0i]]`,
vector RHS → `[ 1.5+0i 2+0i]`; residual allclose passes on both.

### 6.4 Candidate visible examples

All use `DeviceFaer` (`linalg` + `faer`) with real `f64`; C1's matrix and vector
displays are asserted on both backends; C2's matched-batch form is exercised on
both (the OpenBLAS 3-slot matched stack asserts the same per-slot values, and
the 2-slot case was verified in the candidate run); C3's exact ColMajor 3-slot
display is asserted on both backends.

**C1 (primary) — matrix and vector right-hand sides**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![0.0_f64, 2.0, 4.0, 0.0], [2, 2].c(), &device));
let b = rt::asarray((vec![5.0_f64, 6.0, 7.0, 8.0], [2, 2].c(), &device));
let x = rt::linalg::solve_general((&a, &b));
println!("{x}");
// [[ 1.75 2]
//  [ 2.5 3]]
let bv = rt::asarray((vec![4.0_f64, 6.0], [2].c(), &device));
let xv = rt::linalg::solve_general((&a, &bv));
println!("{xv}");
// [ 1.5 2]
# assert_eq!(format!("{x}"), "[[ 1.75 2]\n [ 2.5 3]]");
# assert_eq!(format!("{xv}"), "[ 1.5 2]");
# assert!(rt::allclose(&(&a % &x), &b, Some(1e-12)));
# assert!(rt::allclose(&(&a % &xv), &bv, Some(1e-12)));
```

**C2 — matched batch: two 2x2 systems solved together (works on both backends)**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![0.0_f64, 2.0, 4.0, 0.0, 0.0, 4.0, 8.0, 0.0], [2, 2, 2].c(), &device));
let b = rt::asarray((vec![5.0_f64, 6.0, 7.0, 8.0, 2.0, 0.0, 0.0, 4.0], [2, 2, 2].c(), &device));
let x = rt::linalg::solve_general((a.view(), b.view()));
println!("{x}");
// [[[ 1.75 2]
//   [ 2.5 3]]
//
//  [[ 0 0.5]
//   [ 0.5 0]]]
println!("{:?}", x.shape());
// [2, 2, 2]
# assert_eq!(format!("{x}"), "[[[ 1.75 2]\n  [ 2.5 3]]\n\n [[ 0 0.5]\n  [ 0.5 0]]]");
# assert_eq!(format!("{:?}", x.shape()), "[2, 2, 2]");
```

**C3 — ColMajor stack: matrix axes are leading, batch trails (works on both
backends)**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(ColMajor);
let a = rt::asarray((
    vec![0.0_f64, 4.0, 2.0, 0.0, 0.0, 8.0, 4.0, 0.0, 0.0, 16.0, 8.0, 0.0],
    [2, 2, 3].f(),
    &device,
));
let b = rt::asarray((
    vec![5.0_f64, 7.0, 6.0, 8.0, 2.0, 0.0, 0.0, 4.0, 10.0, 14.0, 12.0, 16.0],
    [2, 2, 3].f(),
    &device,
));
let x = rt::linalg::solve_general((a.view(), b.view()));
println!("{x}");
// [[[ 1.75 0 0.875]
//   [ 2 0.5 1]]
//
//  [[ 2.5 0.5 1.25]
//   [ 3 0 1.5]]]
println!("{:?}", x.shape());
// [2, 2, 3]
# assert_eq!(format!("{x}"), "[[[ 1.75 0 0.875]\n  [ 2 0.5 1]]\n\n [[ 2.5 0.5 1.25]\n  [ 3 0 1.5]]]");
# assert_eq!(format!("{:?}", x.shape()), "[2, 2, 3]");
```

(If the docs prefer one example only: C1 is the primary. For a stacked
row-major example of the same kind, use matched `[2, 2, 2]`/`[2, 2, 2]` as in
C2; `a` `[A, 2A, 4A]` and `b` `[B, B1, 2B]` give the 3-slot display in §6.3.)

### 6.5 Ownership facts observed

Pointer evidence on both backends unless noted:

- read-only `a` + read-only `b`: fresh output; `fresh.as_ptr() != a.as_ptr()`
  and `!= b.as_ptr()`; inputs unchanged.
- owned `b`: `x.as_ptr() == b_owned.as_ptr()`; `b` consumed; `a` untouched.
- mutable `b` (`b.view_mut()`): `x.as_ptr() == b.as_ptr()`; solved in place
  (in-order RowMajor/ColMajor); `b` contains the solution after the call; `a`
  untouched.
- off-order mutable `b` (`.f()` on a RowMajor device):
  - Faer: follows `b`'s own preferred order, solves in place; pointer equal.
  - OpenBLAS: order is the device order (RowMajor), so `b` is solved in a
    contiguous work buffer and written back via `clone_to_mut`; the returned
    view is still `b` (`x.as_ptr() == b.as_ptr()`); after the call `b` holds the
    solution.
- strided mutable `b` (`wide.i_mut((.., slice!(None, None, 2)))`, `[2, 4]`
  wide): solved in a work buffer, written back into the strided view; wide
  becomes `[[ 1.75 0 2 0]\n [ 2.5 0 3 0]]`; returned view aliases the wide base
  (`x.as_ptr() == wide.as_ptr()`); the padding zeros stay untouched.
- mutable/owned `a` + read-only `b` (**Faer only**): fresh output; `a` untouched
  (allclose); `x.as_ptr() != b.as_ptr()`.
- mutable `a` + mutable `b`, owned `a` + mutable `b`, mutable `a` + owned `b`,
  owned `a` + owned `b` (both backends): output is `b`'s buffer
  (`x.as_ptr() == b.as_ptr()`), `a` untouched. On Faer the mutable/owned `a`
  forms with read-only `b` are additionally present; on BLAS they are not.

### 6.6 Failure conditions observed

- `a` rank 1: `InvalidLayout`, `a must be at least 2-D, got 1` (both).
- non-square `a` (`[2, 3]`): `InvalidLayout`, `a must be square, got 2x3` (both).
- `b` 0-D: `InvalidLayout`, `b must have at least 1 dimension` (both).
- vector length mismatch: Faer `vector b length must match a, got 3 vs 2`;
  OpenBLAS `b's row dimension must match a, got 3 vs 2`.
- matrix row mismatch (`a [2,2]`, `b [3,2]`): `b's row dimension must match a,
  got 3 vs 2` (both).
- batch mismatch (`a [3,2,2]`, `b [2,2,2]`): `InvalidLayout`, contains
  `Broadcasting failed` (both).
- in-place growth (`a [3,2,2]`, mutable `b [1,2,2]`; or Faer `a [2,2,2]`, owned
  1-D `b [4,6]`): `InvalidLayout`; Faer `an in-place solve needs the solution
  shape to equal b's shape`; OpenBLAS `in-place solve cannot grow b's batch`.
- BLAS rank rule (`a [2,2,2]`, 1-D `b`): `InvalidLayout`, `b must be (..., M, K)
  or (..., M) for a's rank`.
- singular system: **backend-divergent** — see below.

### 6.7 Surprises / contradictions for the writer

- **Faer solves through a dense SVD, not LU** (`faer_a.svd().solve_in_place`):
  - on `[[2, 0], [0, 0]]` with `b = [4, 0]`, and on rank-1 `[[1, 2], [2, 4]]`
    with `b = [5, 10]`, Faer returns **`Ok`** with `[ NaN NaN]` (display
    `[ NaN NaN]`, shape `[2]`; both entries NaN); it does not report a singular
    matrix.
  - generic systems still round: on `[[1, 2], [3, 4]]` Faer printed
    `3.9999999999999964`, while OpenBLAS GESV printed `-3.9999999999999987`
    (1/3 pivot). Choose exactly solvable data (`[[0, 2], [4, 0]]`,
    `diag(2, 4)`, etc.) for visible examples.
- **OpenBLAS reports singular through `GESV` info**: `solve_general` returns
  `Err(InvalidValue)` with `Lapack GESV (info = 2)`. Same inputs that produce
  `Ok(NaN)` on Faer produce `Err` on OpenBLAS. Do not promise either behavior as
  universal; state the backend split or keep singular solves out of visible
  examples.
- **RHS rank semantics diverge** (§3.5): the same `a [2,2,2]` + `b [2,2]`
  call yields shape `[2,2,2]` (matrix broadcast) on Faer and shape `[2,2]`
  (batched vectors) on OpenBLAS, with different values. Batched vector RHS has
  no portable form. Use 2-D `a` with 1-D `b`, matched matrix stacks, or
  `[1, M, K]` leading-singleton `b` for cross-backend examples.
- **BLAS lacks `(mutable/owned a, read-only b)`**; Faer has all four blocks.
  `a` is never modified on either backend.
- Ownership/mutable output: the returned solution for mutable/owned `b` is `b`
  itself (same pointer) even when OpenBLAS solves off-order/strided `b` in a
  work buffer and writes back. `&mut Tensor` is not one of the accepted input
  types; mutable inputs are `view_mut()` or owned tensors.
- No transpose/diagonal/unit-diagonal/builder arguments; a rectangular `a` is
  rejected (no least-squares fallback).
- `a`/`b` must share a device instance/order; mixing a RowMajor and ColMajor
  device produces `DeviceMismatch` (e.g. in a residual `a % x` check).

## 7. `solve_triangular`

### 7.1 Forms exercised

- `(a, b)`, `(a, b, Lower)`, `(a, b, Upper)`; full-args `(a, b, None)`,
  `(a, b, Some(uplo))`; vector and matrix RHS; 2-D `a`, stacked `a`; matched and
  broadcast batches; RowMajor and ColMajor devices; off-order `.f()` inputs.
- Ownership: all blocks as in `solve_general` (Faer all four; BLAS three without
  mutable/owned `a` + read-only `b`); off-order and strided mutable `b`
  write-back; pointer checks; `a` never modified.
- Triangle-read verification: residual is checked against the **explicit
  triangle** (`L` or `U`), not the mixed input matrix, demonstrating the ignored
  triangle is never read.
- Complex `c64` on both backends; zero-diagonal 1x1 singular case on both;
  error paths on both.

### 7.2 Forms not accepted / not exercisable

- `uplo` is `FlagUpLo` only (`Lower` / `Upper`); no `trans`, `diag`,
  unit-diagonal flag, builder, or single-operand form.
- BLAS has no `(mutable/owned a, read-only b)` block (Faer-only combination).
- Batched vector RHS is not portable across backends (§3.5).
- Zero-diagonal `Upper` on OpenBLAS was not separately tested (Faer tests both
  `Lower` and `Upper` for the 1x1 zero matrix); CUDA/other BLAS not run.

### 7.3 Verified values

Primary mixed matrix `A = [[2, 100], [1, 4]]`:
- Lower triangle `L = [[2, 0], [1, 4]]`; `L x = [2, 6]` → `[ 1 1.25]`.
- Upper triangle `U = [[2, 100], [0, 4]]`; `U x = [2, 6]` → `[ -74 1.5]`.
- Matrix RHS `B = [[2, 4], [6, 8]]`: `L X = B` → `[[ 1 2]\n [ 1.25 1.5]]`;
  `U X = B` → `[[ -74 -98]\n [ 1.5 2]]` (exact on Faer and OpenBLAS).

Default `uplo` follows device order:

| Device | Default | Vector `b = [2, 6]` | Matrix `B` |
| --- | --- | --- | --- |
| RowMajor | `Lower` | `[ 1 1.25]` | `[[ 1 2]\n [ 1.25 1.5]]` |
| ColMajor | `Upper` | `[ -74 1.5]` | `[[ -74 -98]\n [ 1.5 2]]` |

Explicit `Lower`/`Upper` select the same triangles on both orders.

Stacks: slots `A, 2A, 4A` where `2A = [[4, 200], [2, 8]]`, `4A = [[8, 400], [4, 16]]`;
RHS slots `B, B, B`:

- RowMajor 3-slot default `Lower`:
  `[[[ 1 2]\n  [ 1.25 1.5]]\n\n [[ 0.5 1]\n  [ 0.625 0.75]]\n\n [[ 0.25 0.5]\n  [ 0.3125 0.375]]]`,
  shape `[3, 2, 2]` (both backends).
- explicit `Upper`:
  `[[[ -74 -98]\n  [ 1.5 2]]\n\n [[ -37 -49]\n  [ 0.75 1]]\n\n [[ -18.5 -24.5]\n  [ 0.375 0.5]]]`,
  shape `[3, 2, 2]` (both backends).
- RowMajor 3-slot 1-D `b = [2, 6]`:
  - Faer (1-D `b` broadcast): `[[ 1 1.25]\n [ 0.5 0.625]\n [ 0.25 0.3125]]`
    shape `[3, 2]`; explicit `Upper`:
    `[[ -74 1.5]\n [ -37 0.75]\n [ -18.5 0.375]]`.
  - OpenBLAS (`b` shape `[3, 2]`, rows `[2, 6]`): same `Lower` display and shape.
- RowMajor 2-slot `a [A, 2A]` + 1-D `b` (Faer):
  `[[ 1 1.25]\n [ 0.5 0.625]]` shape `[2, 2]`.
- ColMajor 3-slot (matrix axes leading; shape `[2, 2, 3]`):
  - default (`Upper`): `[[[ -74 -37 -18.5]\n  [ -98 -49 -24.5]]\n\n [[ 1.5 0.75 0.375]\n  [ 2 1 0.5]]]`
  - explicit `Lower`: `[[[ 1 0.5 0.25]\n  [ 2 1 0.5]]\n\n [[ 1.25 0.625 0.3125]\n  [ 1.5 0.75 0.375]]]`
  - both backends.
- ColMajor 3-slot 1-D `b = [2, 6]` (Faer):
  - default `Upper`: `[[ -74 -37 -18.5]\n [ 1.5 0.75 0.375]]` shape `[2, 3]`
  - explicit `Lower`: `[[ 1 0.5 0.25]\n [ 1.25 0.625 0.3125]]` shape `[2, 3]`.
  - OpenBLAS with `b` shape `[2, 3]` F-order: same `Upper` display and shape.

Backend rank-rule cases (`a [2,2,2]` = `[A, 2A]`, `b = B`), same divergence as
`solve_general`:

- Faer matrix broadcast: `[[[ 1 2]\n  [ 1.25 1.5]]\n\n [[ 0.5 1]\n  [ 0.625 0.75]]]`,
  shape `[2, 2, 2]`.
- OpenBLAS batched vectors: `[[ 1 0.75]\n [ 1.5 0.625]]`, shape `[2, 2]`
  (`L x0 = [2, 4]` → `[1, 0.75]`; `2L x1 = [6, 8]` → `[1.5, 0.625]`).
- Portable `[1, 2, 2]` `B` on both: same as Faer, shape `[2, 2, 2]`.
- `a [2,2,2]` + 1-D `b [2, 6]`: Faer `[[ 1 1.25]\n [ 0.5 0.625]]` shape
  `[2, 2]`; OpenBLAS `InvalidLayout` (`b must be (..., M, K) or (..., M) for a's
  rank`).
- `a [3,2,2]` + `b [2,2]`: Faer shape `[3, 2, 2]`; OpenBLAS `InvalidLayout`
  (`Broadcasting failed`).

Complex `c64` (Faer and OpenBLAS): `Lower` → `[ 1+0i 1.25+0i]`; `Upper` →
`[ -74+0i 1.5+0i]`; residual allclose passes.

Zero diagonal, 1x1 (`a = [[0.0]]`, `b = [2.0]`): both backends return **`Ok`**
with `[ inf]` shape `[1]`; Faer verified for both `Lower` and `Upper`,
OpenBLAS for `Lower`. No error and no info channel on TRSM; `0` is
reciprocated. (Larger zero-diagonal triangular matrices can produce `NaN` via
`0 * inf`; only the 1x1 clean `inf` case is tested.)

### 7.4 Candidate visible examples

All use `DeviceFaer` (`linalg` + `faer`) with real `f64`; C1's four displays are
asserted on both backends; C3's matched-batch structure is exercised on both
(2-slot case verified in the candidate run, OpenBLAS 3-slot test asserts the
same per-slot values); C2's RowMajor default is asserted on both, and its
ColMajor default `Upper` value is asserted on both through the ColMajor stacked
test plus Faer's C2.

**C1 (primary) — the mixed matrix `[[2, 100], [1, 4]]`: default Lower ignores
the `100`; explicit Upper ignores the `1`**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 100.0, 1.0, 4.0], [2, 2].c(), &device));
let b = rt::asarray((vec![2.0_f64, 6.0], [2].c(), &device));
let x = rt::linalg::solve_triangular((&a, &b));
println!("{x}");
// [ 1 1.25]
let xu = rt::linalg::solve_triangular((a.view(), b.view(), Upper));
println!("{xu}");
// [ -74 1.5]
let bm = rt::asarray((vec![2.0_f64, 4.0, 6.0, 8.0], [2, 2].c(), &device));
let xm = rt::linalg::solve_triangular((&a, &bm));
println!("{xm}");
// [[ 1 2]
//  [ 1.25 1.5]]
# assert_eq!(format!("{x}"), "[ 1 1.25]");
# assert_eq!(format!("{xu}"), "[ -74 1.5]");
# assert_eq!(format!("{xm}"), "[[ 1 2]\n [ 1.25 1.5]]");
```

**C2 — the default triangle follows the device order**

```rust
# use rstsr::prelude::*;
# let mut row = DeviceFaer::default();
# row.set_default_order(RowMajor);
# let mut col = DeviceFaer::default();
# col.set_default_order(ColMajor);
let a_row = rt::asarray((vec![2.0_f64, 100.0, 1.0, 4.0], [2, 2].c(), &row));
let a_col = rt::asarray((vec![2.0_f64, 1.0, 100.0, 4.0], [2, 2].f(), &col));
let b_row = rt::asarray((vec![2.0_f64, 6.0], [2].c(), &row));
let b_col = rt::asarray((vec![2.0_f64, 6.0], [2].c(), &col));
let x_row = rt::linalg::solve_triangular((a_row.view(), b_row.view()));
let x_col = rt::linalg::solve_triangular((a_col.view(), b_col.view()));
println!("{x_row}");
// [ 1 1.25]
println!("{x_col}");
// [ -74 1.5]
# assert_eq!(format!("{x_row}"), "[ 1 1.25]");
# assert_eq!(format!("{x_col}"), "[ -74 1.5]");
```

**C3 — stacked matrices with a matrix right-hand side (RowMajor)**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 100.0, 1.0, 4.0, 4.0, 200.0, 2.0, 8.0], [2, 2, 2].c(), &device));
let b = rt::asarray((vec![2.0_f64, 4.0, 6.0, 8.0, 2.0, 4.0, 6.0, 8.0], [2, 2, 2].c(), &device));
let x = rt::linalg::solve_triangular((a.view(), b.view()));
println!("{x}");
// [[[ 1 2]
//   [ 1.25 1.5]]
//
//  [[ 0.5 1]
//   [ 0.625 0.75]]]
println!("{:?}", x.shape());
// [2, 2, 2]
# assert_eq!(format!("{x}"), "[[[ 1 2]\n  [ 1.25 1.5]]\n\n [[ 0.5 1]\n  [ 0.625 0.75]]]");
# assert_eq!(format!("{:?}", x.shape()), "[2, 2, 2]");
```

### 7.5 Ownership facts observed

Same blocks and pointer behavior as `solve_general` (§6.5):

- read-only/read-only → fresh output (`x.as_ptr()` differs from both); inputs
  unchanged.
- owned `b` → `x.as_ptr() == b_owned.as_ptr()`; consumed; `a` untouched.
- mutable `b` → in place; `x.as_ptr() == b.as_ptr()`; `b` updated; `a`
  untouched.
- off-order mutable `b` (`.f()` on RowMajor device): Faer solves in place in
  `b`'s order; OpenBLAS uses a work buffer + write-back into the logical `b`.
  Returned view aliases `b` in both cases.
- strided mutable `b` (`wide` `[2, 4]` = `[2,0,4,0,6,0,8,0]`): work buffer and
  write-back; wide becomes `[[ 1 0 2 0]\n [ 1.25 0 1.5 0]]` on both backends;
  returned view aliases the wide base.
- mutable/owned `a` + read-only `b` (**Faer only**): fresh output; `a`
  unchanged (verified); `x.as_ptr() != b.as_ptr()`.
- mutable `a` + mutable `b`, owned `a` + mutable `b`, mutable `a` + owned `b`,
  owned `a` + owned `b`: output is `b`'s buffer; `a` unchanged.
- `a` is never written through — the full mixed matrix (including the ignored
  triangle) is preserved.

### 7.6 Failure conditions observed

- `a` rank 1: `InvalidLayout`, `a must be at least 2-D, got 1`.
- non-square `a` (`[2, 3]`): `InvalidLayout`, `a must be square, got 2x3`.
- `b` 0-D: `InvalidLayout`, `b must have at least 1 dimension`.
- vector length mismatch (`b [3]`): Faer `vector b length must match a, got 3
  vs 2`; OpenBLAS `b's row dimension must match a, got 3 vs 2`.
- matrix row mismatch (`b [3, 2]`): `b's row dimension must match a, got 3 vs
  2`.
- batch mismatch (`a [3,2,2]`, `b [2,2,2]`): `InvalidLayout`, contains
  `Broadcasting failed`.
- in-place growth (`a [3,2,2]`, mutable `b [1,2,2]`; or Faer `a [2,2,2]`, owned
  1-D `b`): Faer `an in-place solve needs the solution shape to equal b's
  shape`; OpenBLAS `in-place solve cannot grow b's batch`.
- BLAS rank rule (`a [2,2,2]`, 1-D `b`): `b must be (..., M, K) or (..., M) for
  a's rank`.
- zero diagonal: **no error**; 1x1 returns `Ok([inf])` (see §7.3).

### 7.7 Surprises / for the writer

- **The default `uplo` depends on the device order**: RowMajor → `Lower`,
  ColMajor → `Upper`. Statements like "the default is Lower" are incomplete for
  column-major devices; state both or always pass `Lower`/`Upper` explicitly in
  examples that must be order-independent. This is the biggest doc hazard for
  `solve_triangular`.
- **Only the named triangle is read**: other entries are ignored entirely.
  A mixed `[[2, 100], [1, 4]]` gives wildly different solutions for `Lower`
  (`[1, 1.25]`) vs `Upper` (`[-74, 1.5]`); the residuals in tests are against
  the explicit triangle, proving the ignored entries are unread.
- No `trans`/`diag`/unit-diagonal/builder forms; rectangular `a` is rejected.
- Faer uses the same SVD-free triangular solve here (`solve_lower/upper_triangular_in_place`)
  and both backends agree exactly on the chosen integer data. No backend
  divergence was observed for well-conditioned triangular solves, but the same
  RHS rank rules and backend ownership blocks as `solve_general` apply.
- Zero-diagonal triangular systems do **not** error: TRSM has no info channel,
  and a 1x1 zero diagonal solves to `+inf` on both backends. Do not claim a
  singular-triangular error; if docs need a warning, say the diagonal is
  assumed invertible.
- `a` is never modified, even when passed mutably/owned; `b` controls output
  ownership. On BLAS, `(mutable/owned a, read-only b)` is not available.
- The same off-order/strided `b` write-back and pointer-aliasing facts as
  `solve_general` hold; see §6.5.

## 8. Notes for the doc writer

1. **Recommended visible-example sets** (all verified in §4.4, §5.4, §6.4, §7.4):
   - `matrix_norm`: C1 (primary: default/`nuc`/`1`/keepdims on `diag(3, 4)`);
     optional C2 (stacked + RowMajor/ColMajor axes) and C3 (rectangular exact
     `±1`/`±inf`).
   - `vector_norm`: C1 (primary: default/`1`/`0`/`inf`/keepdims on `[3,0,4]`);
     C2 (axes + keepdims on `[[3,4],[0,0]]`); optional C3 (general/edge `p` and
     0-D).
   - `solve_general`: C1 (primary: `A = [[0,2],[4,0]]`, matrix + vector RHS);
     C2 (matched 2-slot batch, both backends); optional C3 (ColMajor 3-slot
     matrix stack, both backends).
   - `solve_triangular`: C1 (primary: mixed `[[2,100],[1,4]]`, default Lower vs
     explicit Upper); C2 (default triangle by RowMajor/ColMajor order); optional
     C3 (matched 2-slot batch).
2. **Things to state explicitly in prose**
   - Norm order defaults (`'fro'` for matrix, `2` for vector; `NormOrd::None`
     resolves per operation).
   - Norm outputs are real (`c64 → f64`, `f32 → f32`) and always freshly
     allocated; inputs are read-only.
   - Matrix norm axes follow device order; vector norm axes are literal shape
     axes. `AxesIndex::None` = all axes; `AxesIndex::from(())` = empty axis list.
   - Solve RHS rank rules are **backend-dependent** for batched/stacked solves:
     prefer 2-D `a` + 1-D `b`, matched batch matrix stacks, or `[1, M, K]`; do
     not present batched vector RHS as portable.
   - Triangle selection for `solve_triangular`: only the named triangle is read,
     and the default `uplo` follows the device order.
   - `a` is never modified; mutable/owned `b` is solved in place (or work-buffer
     + write-back) and the returned solution aliases `b`; read-only `b` gives a
     fresh output. On BLAS, mutable/owned `a` requires mutable/owned `b`.
   - Singular general solve diverges by backend (Faer `Ok` with `NaN`; OpenBLAS
     `InvalidValue` `Lapack GESV`); singular triangular solve does not error
     (`1x1` zero → `inf`). Keep singular cases out of visible examples or
     describe them in prose.
3. **Exact-display vs numeric checks**
   - All candidate `//` lines for the chosen data are exact integer/quarter
     outputs and are asserted byte-for-byte. Avoid pasting exact lines for
     general-`p` vector norms or non-diagonal SVD-backed matrix norms (`2`,
     `-2`, `nuc`, `fro` on irrational data); say "approximately" or use a
     numeric check. `f32` integral values (`5`) print cleanly.
   - 3-D displays contain a blank line and leading spaces; copy the `//` blocks
     from §4.4–§7.4 directly.
4. **Features/device wording**: examples use `linalg` + `faer` (or `linalg` +
   `openblas`); CUDA/HIP have impls but were not exercised here. All tensors in
   a single call must share one device/order (no mixing a RowMajor-device tensor
   with a ColMajor-device tensor).

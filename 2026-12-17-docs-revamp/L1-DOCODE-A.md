# L1 doc-code report A — `cholesky`, `cho_factor`, `cho_solve`, `ldl`, `solve_symmetric`

Status: **complete; green run**. Worker: `phase3-l1-writer/l1-docode-a`.
Report path: `rstsr-improve-trajectory/2026-12-17-docs-revamp/L1-DOCODE-A.md`.

This is the doc-code support report for five L1 families. Every displayed output
below is produced and asserted byte-for-byte by a test in
`rstsr-linalg-traits/tests/doc_draft/{cholesky,cho_factor,cho_solve,ldl,solve_symmetric}.rs`.
Candidate examples were also run together in one temporary test (then removed);
all compiled and matched exactly.

## 1. Files, command, result

Files written (only these five under `rstsr/`):

- `rstsr-linalg-traits/tests/doc_draft/cholesky.rs` — 9 tests
- `rstsr-linalg-traits/tests/doc_draft/cho_factor.rs` — 5 tests
- `rstsr-linalg-traits/tests/doc_draft/cho_solve.rs` — 7 tests
- `rstsr-linalg-traits/tests/doc_draft/ldl.rs` — 8 tests
- `rstsr-linalg-traits/tests/doc_draft/solve_symmetric.rs` — 6 tests

Total: **35 tests, 35 passed, 0 failed** (`--test-threads=1`), with exact-string,
pointer, shape and reconstruction assertions inside those tests.
`tests/tmp_l1a.rs` (already wired for all five modules) was not edited.

Exact command run:

```bash
cd /home/a/rstsr_pack/rstsr && RSTSR_DEV=1 RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --test tmp_l1a --release --features faer -- --test-threads=1 --nocapture
```

Final result line:

```text
test result: ok. 35 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s
```

Evidence notes:

- No rustc warnings from the test crate. The only build-script message is the
  pre-existing OpenBLAS note
  `RSTSR_DEV set but libopenblas was not found in LD_LIBRARY_PATH/...`; OpenBLAS
  LAPACK calls still executed (e.g. `Lapack POTRF (info = 2)` / `Lapack SYSV (info = 1)`
  errors were observed).
- `rustfmt --edition 2021 --check` is clean for the five files. No other
  `rstsr/` file was touched.
- Test names and mapping to themes are at the end of each family section.

## 2. Environment and device coverage

What actually ran:

| Device | Features used (facade names) | Families run |
| --- | --- | --- |
| `DeviceFaer` | `linalg` + `faer` | `cholesky` only (the only one it implements) |
| `DeviceOpenBLAS` | `linalg` + `openblas` | all five |

`DeviceFaer` does **not** implement `ChoFactorAPI`, `ChoSolveAPI`, `LdlAPI` or
`SolveSymmetricAPI` — grep of `rstsr-linalg-traits/src/faer_impl/` and
`crates-device/*` shows no such impls. Only `src/faer_impl/cholesky.rs` exists.

Other devices, source-checked but **not run here**:

- The CPU BLAS devices (`DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`, `DeviceKML`,
  `DeviceAccelerate`) share the `DeviceBLAS` impls in
  `rstsr-linalg-traits/src/blas_impl/{cholesky,cho_factor,cho_solve,ldl,solve_symmetric}.rs`
  and should have the same contracts; only OpenBLAS was built/run.
- CUDA and HIP implement all five (`crates-device/rstsr-cuda/src/linalg/func_impl/...`;
  HIP's `DeviceHip` is a type alias of `DeviceCuda`). They were not runnable
  here; GPU-specific info/poison behavior is not evidenced by this report.
- `DeviceCpuSerial` implements none of the five.

Feature statement for docs (same as `src/docs/eigh.md`): every form needs the
facade `linalg` feature plus the feature of the device in use; the Faer examples
below need `linalg` + `faer`, the OpenBLAS examples need `linalg` + `openblas`.

## 3. Cross-family reference (read this before the examples)

### 3.1 Default `uplo`

Observed and source-consistent (`ref_impl_blas.rs` / `blas_impl/*.rs`):

| Family | Default `uplo` |
| --- | --- |
| `cholesky` | device default order: `RowMajor → Lower`, `ColMajor → Upper` |
| `cho_factor` | device default order: `RowMajor → Lower`, `ColMajor → Upper` |
| `solve_symmetric` | device default order: `RowMajor → Lower`, `ColMajor → Upper` |
| `ldl` | **always `Lower`**, under both device orders |

`ldl`'s fixed default is tested with a stacked column-major input whose default
factor is Lower (`d=diag(4,4,4)`, `lu` lower), not Upper. Do not describe `ldl`
as following the device order.

### 3.2 Accepted call spellings (all exercised unless noted)

- `cholesky`: `cholesky(a)` with `a` = `&TensorAny`, `TensorView`, owned
  `Tensor`, or (CPU BLAS only) `TensorMut`; `cholesky((a, FlagUpLo))`;
  `cholesky((a, Option<FlagUpLo>))` (`None`, `Some(Upper)`); `cholesky_f`.
- `cho_factor`: same shape as `cholesky`: bare `a`; `(a, FlagUpLo)`;
  `(a, Option<FlagUpLo>)`; `cho_factor_f`; returns `ChoFactorResult { c, uplo }`.
- `cho_solve`: flat `(c, uplo, b)`, nested SciPy `((c, uplo), b)`,
  `(ChoFactorResult, b)`, `(&ChoFactorResult, b)`; `cho_solve_f`.
- `ldl`: bare `a`; one-tuple `(a,)`; `(a, hermitian)`, `(a, uplo)`,
  `(a, hermitian, uplo)`, `(a, hermitian, None)`, `(a, hermitian, Some(uplo))`;
  `ldl_f`; returns `LdlResult { lu, d, perm }` with `(LU, D, Perm)` conversions
  both ways.
- `solve_symmetric`: 2-tuple `(a, b)`, 3-tuples `(a, b, hermi)` and
  `(a, b, uplo)`, 4-tuples `(a, b, hermi, uplo)` and
  `(a, b, hermi, Some(uplo))`; `solve_symmetric_f`. There is no bare or 1-tuple
  form.

Note the spelling differences around `Option<FlagUpLo>`:

- `cholesky` and `cho_factor` accept `(a, FlagUpLo)` and
  `(a, Option<FlagUpLo>)` directly in the 2-tuple; verified
  `cholesky((&a, Some(Upper)))` and `cho_factor((&a, Some(Upper)))`.
- `ldl` accepts `(a, FlagUpLo)` and `(a, bool)` in the 2-tuple; a `Some(uplo)`
  needs the 3-tuple with the Hermitian flag:
  `ldl((&a, true, Some(Lower)))`, `ldl((&a, false, Some(Lower)))`,
  `ldl((&a, true, Some(Upper)))`.
- `solve_symmetric` accepts `(a, b, FlagUpLo)` in the 3-tuple; a `Some(uplo)`
  needs the 4-tuple with the Hermitian flag:
  `solve_symmetric((&a, &b, true, Some(Lower)))`,
  `solve_symmetric((&a, &b, false, Some(Upper)))`.

### 3.3 Ownership at a glance

| Family | Read-only input | Mutable view of device order | Owned input | Off-order mutable view |
| --- | --- | --- | --- | --- |
| `cholesky` (BLAS) | untouched; fresh cleaned output | in place; output aliases input; other triangle zeroed | consumed in place; output aliases input; cleaned | work buffer, written back; output aliases caller; cleaned |
| `cholesky` (Faer) | untouched; fresh cleaned output | — (no `TensorMut` impl) | consumed; fresh cleaned output (pointer differs) | — |
| `cho_factor` (BLAS) | untouched; fresh cleaned `c` | in place; `c` aliases input; **other triangle keeps input values** | consumed; `c` aliases input; **dirty other triangle** | work buffer written back; `c` aliases caller; **dirty other triangle** |
| `cho_solve` | factor read only; read-only `b` → fresh output; `b` untouched | `b` in place; solution aliases `b`; factor only read | `b` consumed; solution is `b`'s buffer; factor only read | `b` solved in work buffer, written back; solution aliases `b` |
| `ldl` | untouched; all outputs fresh | in place and **destroyed** (input content changes); outputs fresh | consumed; all outputs fresh | work buffer; input untouched; outputs fresh |
| `solve_symmetric` | `a` untouched; `b` as `cho_solve` | `a` **untouched**; `b` as `cho_solve`; mutable `a` must already fit broadcast batch | `a` consumed but `b` alone decides output ownership; `a` not written through | `a` untouched; `b` as `cho_solve` |

Details and pointer evidence are in each family section.

### 3.4 Error mapping observed

| Trigger | Family / device | `RSTSRError` variant | Observed message (where printed) |
| --- | --- | --- | --- |
| non-PD Cholesky factor | `cholesky`, `cho_factor` OpenBLAS | `InvalidValue` | `Lapack POTRF (info = 2)` |
| non-PD Cholesky factor | `cholesky`, Faer | `FaerError` | `Faer cholesky error: NonPositivePivot { index: 1 }` |
| singular symmetric solve | `solve_symmetric` OpenBLAS | `InvalidValue` | `Lapack SYSV (info = 1)` |
| 1-D / non-square matrix, bad RHS rank/row/batch, in-place broadcast growth, mutable `a` growth | all five | `InvalidLayout` | not printed in tests; variants asserted |
| invalid pivot array from SYTRF | `ldl` internal `ldl_sanitize_ipiv` | `InvalidValue` | defensive; not triggerable through the public API |
| mismatched devices | all (defensive in impls) | `DeviceMismatch` | not triggerable with the typed API (all operands share `DeviceBLAS`/`DeviceFaer`) |

`ldl` singular matrices are **not** errors: `SYTRF` `info > 0` is ignored and the
factorization returns `Ok` with an exactly-zero pivot on `d` (tested on a rank-2
3x3 and on an all-zero 3x3). `solve_symmetric` does require a solvable `a`
(singular → `InvalidValue`), but it does **not** require positive definiteness
(indefinite `[[0, 1], [1, 0]]` with `b=[1, 2]` solved to `[2, 1]`).

### 3.5 Display formatting facts (needed for `//` expected-output lines)

- 1-D tensors print with a leading space after `[` and between elements:
  `[ 1 2]`, `[ 1.5 1.5]`, `[ 2 0]` (permutation is 1-D `usize`: `[ 0 1 2]`,
  **not** `[0 1 2]`).
- 2-D and 3-D tensors print nested brackets; every line starts with one space
  after the newline:
  - 2x2: `[[ 2 0]\n [ 1 2]]`
  - 3x3: `[[ 2 0 0]\n [ 1 2 0]\n [ 0 1 2]]`
- `format!("{:?}", t.shape())`: `[2, 2]`, `[3, 3]`, `[2, 3, 3]`.
- `FlagUpLo` Debug prints `L` or `U`.
- Complex Display (from `num::Complex`): `2+0i`, `0-1i`, `0+0.4i`, `-0.5i` as
  `0-0.5i`; a negative zero imaginary part prints awkwardly as `0+-0i`
  (observed in the complex upper Cholesky factor: `[[ 2+0i 0+1i]\n [ 0+-0i 2+-0i]]`).
  Prefer real examples in docstrings; keep complex outputs in prose/tables only
  if the `num` dependency is available in doctests (the draft tests use
  `num::Complex::new` directly).
- The examples below need hidden setup lines (`# ...`) for imports/device setup
  exactly as in `src/docs/eigh.md`.

## 4. `cholesky`

### 4.1 Forms exercised

- Bare `cholesky(&a)`, `cholesky(a.view())`, `cholesky(a.to_owned())`, and on
  OpenBLAS `cholesky(a.view_mut())` (in-order and off-order) plus a mutable
  stack; `cholesky_f(&a)`.
- Tuple forms `(a, Lower)`, `(a, Upper)`, `(a, None)`, `(a, Some(Upper))`
  (the `Some` form on Faer).
- Devices/orders: Faer RowMajor and ColMajor; OpenBLAS RowMajor and ColMajor.
- Stacks: Faer read-only row `[2, 3, 3]` and col `[3, 3, 2]`; OpenBLAS mutable
  row `[2, 3, 3]` in place and read-only col `[3, 3, 2]` with default Upper.
- Dtypes: `f64`, `Complex<f64>` (Hermitian lower and upper on Faer; lower on
  OpenBLAS; exact strings asserted for all printed outputs).
- Zero-size `[0, 0]` and empty batch `[0, 3, 3]`; 1-D and non-square refusals;
  non-PD on both devices.

### 4.2 Forms in source not exercised

- `DeviceFaer` mutable/`TensorMut` input (no impl; Faer accepts only `&`, view,
  owned).
- CUDA/HIP and non-OpenBLAS CPU BLAS; GPU `linalg_check_info`/poison behavior.
- Complex `Upper` on OpenBLAS (complex `Lower` on both devices; complex `Upper`
  on Faer).
- Owned/off-order stacked inputs on either device; 0-D input (1-D tested).
- `DeviceMismatch` (typed API makes it unconstructible).

### 4.3 Candidate visible examples

All three use `DeviceFaer` (features `linalg` + `faer`) and are real `f64`.

**C1 (primary) — default lower factor on a row-major Faer device**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![4.0_f64, 2.0, 0.0, 2.0, 5.0, 2.0, 0.0, 2.0, 5.0], [3, 3].c(), &device));
let l = rt::linalg::cholesky(&a);
println!("{l}");
// [[ 2 0 0]
//  [ 1 2 0]
//  [ 0 1 2]]
# assert!(rt::allclose(&(&l % &l.t()), &a, Some(1e-12)));
```

**C2 — the default triangle follows the device order**

```rust
# use rstsr::prelude::*;
# let mut row_device = DeviceFaer::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceFaer::default();
# col_device.set_default_order(ColMajor);
let a_row = rt::asarray((vec![4.0_f64, 2.0, 0.0, 2.0, 5.0, 2.0, 0.0, 2.0, 5.0], [3, 3].c(), &row_device));
let a_col = rt::asarray((vec![4.0_f64, 2.0, 0.0, 2.0, 5.0, 2.0, 0.0, 2.0, 5.0], [3, 3].c(), &col_device));
let row = rt::linalg::cholesky(&a_row);
let col = rt::linalg::cholesky(&a_col);
println!("{row}");
// [[ 2 0 0]
//  [ 1 2 0]
//  [ 0 1 2]]
println!("{col}");
// [[ 2 1 0]
//  [ 0 2 1]
//  [ 0 0 2]]
```

**C3 — stacks: the matrix axes follow the device order**

```rust
# use rstsr::prelude::*;
# let mut row_device = DeviceFaer::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceFaer::default();
# col_device.set_default_order(ColMajor);
let data = vec![
    4.0_f64, 2.0, 0.0, 2.0, 5.0, 2.0, 0.0, 2.0, 5.0,
    9.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0,
];
let row = rt::asarray((data.clone(), [2, 3, 3].c(), &row_device));
let col = rt::asarray((data, [3, 3, 2].f(), &col_device));
let l_row = rt::linalg::cholesky((&row, Lower));
let l_col = rt::linalg::cholesky((&col, Lower));
println!("{:?}", l_row.shape());
// [2, 3, 3]
println!("{}", l_row.i((0, .., ..)));
// [[ 2 0 0]
//  [ 1 2 0]
//  [ 0 1 2]]
println!("{:?}", l_col.shape());
// [3, 3, 2]
println!("{}", l_col.i((.., .., 0)));
// [[ 2 0 0]
//  [ 1 2 0]
//  [ 0 1 2]]
```

Alternative for C2/C3 if the writer prefers an explicit `uplo`: with the mixed
matrix `[[4, 6], [0, 25]]` (`Lower` defines `[[4, 0], [0, 25]]`, `Upper` defines
`[[4, 6], [6, 25]]`), verified exact outputs are:

```text
cholesky(&a)      -> [[ 2 0]\n [ 0 5]]     (Lower)
cholesky((&a, Upper)) -> [[ 2 3]\n [ 0 4]]
```

(From `doc_cholesky_uplo_faer`; also `Some(Upper)` gives the same upper output.)

### 4.4 Ownership facts observed

- Read-only `&a` / view: input unchanged; output freshly allocated; other
  triangle **zeroed** (cleaned) in the result. On OpenBLAS the output pointer
  differs from `a`'s; on Faer owned input the output also differs from the
  moved input's buffer.
- OpenBLAS mutable `a.view_mut()` in device order: input is scratch; the
  returned tensor **aliases the input buffer** (`storage().as_ptr()` equal);
  after the call the input's selected triangle holds the factor and the other
  triangle is zeroed (`m[[0,1]] == 0` etc.).
- OpenBLAS mutable view of the other order (F-contiguous under RowMajor):
  factored in a work buffer, written back into the caller's buffer; output
  aliases caller; other triangle zeroed.
- OpenBLAS owned input: consumed; output **is** the input buffer (pointer
  equal); other triangle zeroed.
- OpenBLAS stacked mutable input: factored in place; output aliases stack;
  both slots reconstruct correctly.
- Faer: read-only/view/owned all return a fresh cleaned output; owned input is
  consumed but its buffer is not reused. No mutable form.
- Complex Faer lower: exact display `[[ 2+0i 0+0i]\n [ 0-1i 2+0i]]` for
  `A = [[4, 2i], [-2i, 5]]`; OpenBLAS lower gives the same exact string.
  Complex Faer upper: `[[ 2+0i 0+1i]\n [ 0+-0i 2+-0i]]` (note the `0+-0i`).

### 4.5 Failure conditions observed

- 1-D input and non-square matrix: `InvalidLayout` on both Faer and OpenBLAS
  (including `cholesky_f`).
- Non-positive-definite (`[[1, 2], [2, 1]]`):
  - OpenBLAS → `InvalidValue` (`Lapack POTRF (info = 2)`);
  - Faer → `FaerError` (`Faer cholesky error: NonPositivePivot { index: 1 }`).
- Zero-size `[0, 0]` and empty batch `[0, 3, 3]`: empty output, no error.
- No `DeviceMismatch` path is reachable through the typed API.

### 4.6 Surprises / contradictions for the doc writer

1. **Default triangle is order-dependent** (RowMajor Lower / ColMajor Upper) for
   `cholesky`, unlike `ldl` (always Lower).
2. **Non-PD error variant is device-dependent**: `FaerError` on Faer, POTRF
   `InvalidValue` on BLAS. Do not promise one variant for "not positive
   definite" across devices.
3. **Output cleaning differs by family**: `cholesky` always zeros the other
   triangle (even for owned/mutable input, where the input buffer itself gets
   zeroed); `cho_factor` only zeros it for immutable input.
4. **Ownership differs by device**: BLAS mutable/owned input is consumed in
   place and returned; Faer owned input is consumed but returns a fresh tensor.
5. `TensorMut` is not accepted by Faer `cholesky`; docs should not claim a
   mutable Faer form.

Tests: `doc_cholesky_standard_faer`, `doc_cholesky_uplo_faer`,
`doc_cholesky_default_uplo_faer`, `doc_cholesky_stack_orders_faer`,
`doc_cholesky_openblas`, `doc_cholesky_stack_openblas`, `doc_cholesky_complex`,
`doc_cholesky_refusals_faer`, `doc_cholesky_refusals_openblas`.

## 5. `cho_factor`

### 5.1 Forms exercised

- Bare `cho_factor(&a)`, `cho_factor(a.view())`, owned `cho_factor(a.to_owned())`
  and `cho_factor(a_row.to_owned())` for a stack, mutable
  `cho_factor(a.view_mut())` and off-order mutable view; `cho_factor_f`.
- Tuples `(&a, Upper)`, `(&a, Some(Upper))`, `(&a, None)`.
- Result `ChoFactorResult`: public fields `c`, `uplo`; tuple conversion both ways
  `let (c, uplo): (_, FlagUpLo) = factors.into();` and
  `ChoFactorResult::from((c, uplo))`; `uplo` is always a concrete `Lower` or
  `Upper` (never `Option`), including zero-size input.
- Devices/orders: OpenBLAS only (no Faer impl); RowMajor and ColMajor; row
  stack `[3, 2, 2]`, col stack `[2, 2, 3]`, owned row stack; real `f64`.
- Complex `cho_factor` (Lower) is exercised in `cho_solve`'s complex test
  (`doc_cho_solve_complex_openblas`), with exact factor display and flag
  assertions, though `cho_factor.rs` itself is real-only.
- Refusals: non-PD single matrix and non-PD stack slot (`InvalidValue`), 1-D and
  non-square (`InvalidLayout`), zero-size matrix and empty batch both orders.

### 5.2 Forms in source not exercised

- No `ChoFactorAPI<DeviceFaer>` exists at all; no CUDA/HIP run; non-OpenBLAS CPU
  BLAS not run.
- Complex `Upper` (complex `Lower` covered via the `cho_solve` test).
- `DeviceMismatch`; 0-D input; exhaustive `Lower`/`Upper` × ownership cross
  products (all main ownership classes and both flags are covered).

### 5.3 Candidate visible examples

All three use `DeviceOpenBLAS` (features `linalg` + `openblas`), RowMajor unless
stated, and are real `f64`.

**F1 (primary) — the SciPy-style factor, default flag and cleaned result**

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![4.0_f64, 2.0, 2.0, 5.0], [2, 2].c(), &device));
let factors = rt::linalg::cho_factor(&a);
println!("{:?}", factors.uplo);
// L
println!("{}", factors.c);
// [[ 2 0]
//  [ 1 2]]
# assert!(rt::allclose(&(&factors.c % &factors.c.t()), &a, Some(1e-12)));
```

**F2 — an owned input is factored in place and keeps the other triangle**

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![4.0_f64, 2.0, 2.0, 5.0], [2, 2].c(), &device));
let factors = rt::linalg::cho_factor(a.to_owned());
println!("{}", factors.c);
// [[ 2 2]
//  [ 1 2]]
# let b = rt::asarray((vec![8.0_f64, 12.0], [2].c(), &device));
# let x = rt::linalg::cho_solve((&factors, &b));
# assert_eq!(format!("{x}"), "[ 1 2]");
```

`cho_solve` reads only the `Lower` triangle of `c`, so the `2` in the upper
triangle of the factor above is unused (the hidden lines solve `A x = [8, 12]`
to `[1, 2]`).

**F3 — stacks: shape, flag and slot placement follow the device order**

```rust
# use rstsr::prelude::*;
# let mut row_device = DeviceOpenBLAS::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceOpenBLAS::default();
# col_device.set_default_order(ColMajor);
let data = vec![4.0_f64, 2.0, 2.0, 5.0, 9.0, 0.0, 0.0, 4.0, 1.0, 0.0, 0.0, 1.0];
let a_row = rt::asarray((data.clone(), [3, 2, 2].c(), &row_device));
let a_col = rt::asarray((data, [2, 2, 3].f(), &col_device));
let f_row = rt::linalg::cho_factor(&a_row);
let f_col = rt::linalg::cho_factor(&a_col);
println!("{:?} {:?}", f_row.uplo, f_row.c.shape());
// L [3, 2, 2]
println!("{}", f_row.c.i((0, .., ..)));
// [[ 2 0]
//  [ 1 2]]
println!("{:?} {:?}", f_col.uplo, f_col.c.shape());
// U [2, 2, 3]
println!("{}", f_col.c.i((.., .., 0)));
// [[ 2 1]
//  [ 0 2]]
```

### 5.4 Ownership facts observed

- Read-only `&a` / view: input untouched; `c` fresh; other triangle zeroed
  (tested entries `c[[0,1]] == 0`, upper `c[[1,0]] == 0`). Input pointer differs
  from `c` pointer.
- Owned input: consumed; `c` is the input buffer; other triangle keeps input
  values: `A=[[4,2],[2,5]]` owned Lower → `[[ 2 2]\n [ 1 2]]`; owned Upper →
  `[[ 2 1]\n [ 2 2]]`. Both exact strings asserted.
- Mutable in-order view: `c` aliases the caller's buffer; other triangle keeps
  input values.
- Off-order mutable view (F-contiguous under RowMajor): factored in a work
  buffer, written back; `c` aliases the caller's buffer; other triangle keeps
  input values. Exact output for `SPD2` Lower: `[[ 2 2]\n [ 1 2]]`.
- Owned stack row-major: slot 0 becomes `[[ 2 2]\n [ 1 2]]` (dirty upper).
- Zero-size: flag resolves to `Lower` under RowMajor and `Upper` under ColMajor;
  `c` shape `[0, 0]` or empty-batch `[0, 2, 2]` / `[2, 2, 0]`.
- `ChoFactorResult` conversion both directions verified; `factors.into()` keeps
  `uplo` as `FlagUpLo`.

### 5.5 Failure conditions observed

- Non-PD (`[[1, 2], [2, 1]]`, or as slot 1 of a stack): `InvalidValue`
  (`Lapack POTRF (info = 2)`).
- 1-D and non-square input: `InvalidLayout`.
- Zero-size and empty batch: no error, empty `c`, resolved flag.
- No `FaerError` path (no Faer impl).

### 5.6 Surprises / contradictions for the doc writer

1. **Dirty other triangle is the owned/mutable default**; only an immutable
   input cleans it. `ChoFactorResult`'s existing rustdoc already says this; the
   examples F1 vs F2 make the contrast visible. `cho_solve` must be documented
   as reading only the `uplo` triangle (proven by dirty-factor solve tests).
2. **`uplo` in the result is resolved**: `cho_factor(&a).uplo` is `Lower` or
   `Upper`, never `None`; zero-size input still resolves by device order.
3. **Off-order mutable input is written back**, and then is dirty in the other
   triangle, same as in-order owned/mutable input.
4. `cho_factor` has **no Faer implementation**; do not put Faer examples on this
   family.
5. On a ColMajor device the default is `Upper`, so `cho_factor(&a).c` is an
   upper factor (U), not the transpose of the row-major default.

Tests: `doc_cho_factor_standard_openblas`, `doc_cho_factor_ownership_openblas`,
`doc_cho_factor_stack_orders_openblas`, `doc_cho_factor_uplo_openblas`,
`doc_cho_factor_refusals_openblas`.

## 6. `cho_solve`

### 6.1 Forms exercised

- Flat `cho_solve((&factors, &b))` (result form), `cho_solve((factors.c.view(), Lower, &b))`
  and nested `cho_solve(((factors.c.view(), factors.uplo), &b))`; result from
  `cholesky` via `cho_solve(((&l, Lower), &b))`; upper factor result; dirty
  lower/upper factors; off-order (column-major) factor view; explicit flat form
  on a mixed matrix; `cho_solve_f`.
- All factor operand classes with read-only `b`: `&ChoFactorResult`, owned
  `ChoFactorResult`, `&TensorAny` / view / owned `Tensor`; and with consumed
  `b` (`TensorMut` / owned `Tensor`): `&TensorAny`, view, owned `Tensor`,
  `TensorMut` factor. (The typed grid restricts `TensorMut` factors to consumed
  `b`; a read-only `b` rejects a mutable factor at compile time.)
- Vector form (`b` one axis fewer) and matrix form; right-hand sides for
  `A=[[4,2],[2,5]]`: `b=[8,12]` → `[1,2]`; `B=[[8,4],[12,2]]` →
  `[[1,1],[2,0]]`.
- Stacked: row `[3,2,2]` with batched vectors `[3,2]`; broadcast matrix
  `[1,2,2]`; factor batch 1 broadcasting over b batch 3; column-major
  `[2,2,3]` with `[2,3]` batched vectors; batched vector result.
- Complex Hermitian: lower factor from `cho_factor` and upper factor, exact
  display strings.
- Refusals: 1-D / non-square factor; b row mismatch; b rank 3 next to 2-D
  factor; 0-D b; batch mismatch; 2-D b next to 3-D factor (batched-vector
  interpretation and shared-matrix refusal); in-place batch growth; 1-D b next
  to 3-D factor; zero-size N=0, K=0, empty batch, both orders.

### 6.2 Forms in source not exercised

- No Faer impl; no CUDA/HIP run; non-OpenBLAS CPU BLAS not run.
- Compile-time ownership rejection (`TensorMut` factor + read-only `b`) cannot
  be tested in an integration test; source confirms the bound.
- 0-D factor; inverse broadcast case (factor batch 3 over b batch 1) only tested
  in the row-major shared-matrix direction (factor batch 1 over b batch 3).
- `DeviceMismatch`; factor/batch combinations beyond those listed.

### 6.3 Candidate visible examples

All three use `DeviceOpenBLAS` (features `linalg` + `openblas`), RowMajor,
real `f64`.

**S1 (primary) — solve a vector right-hand side from a `cho_factor` result**

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![4.0_f64, 2.0, 2.0, 5.0], [2, 2].c(), &device));
let factors = rt::linalg::cho_factor(&a);
let b = rt::asarray((vec![8.0_f64, 12.0], [2].c(), &device));
let x = rt::linalg::cho_solve((&factors, &b));
println!("{x}");
// [ 1 2]
```

**S2 — matrix right-hand side via the flat `(c, uplo, b)` spelling**

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![4.0_f64, 2.0, 2.0, 5.0], [2, 2].c(), &device));
let factors = rt::linalg::cho_factor(&a);
let b = rt::asarray((vec![8.0_f64, 4.0, 12.0, 2.0], [2, 2].c(), &device));
let x = rt::linalg::cho_solve((factors.c.view(), Lower, &b));
println!("{x}");
// [[ 1 1]
//  [ 2 0]]
```

**S3 — only the `uplo` triangle of the factor is read (dirty triangle)**

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let b = rt::asarray((vec![8.0_f64, 12.0], [2].c(), &device));
// only the lower triangle is read; 99 is never used
let c = rt::asarray((vec![2.0_f64, 99.0, 1.0, 2.0], [2, 2].c(), &device));
let x = rt::linalg::cho_solve((&c, Lower, &b));
println!("{x}");
// [ 1 2]
```

Additional verified outputs if a stacked example is preferred (from
`doc_cho_solve_stack_orders_openblas`): row-major factor `[3,2,2]` with batched
vectors `b`:
`b=[[8,12],[9,8],[3,4]]` → `[[1,2],[1,2],[3,4]]`; column-major factor
`[2,2,3]` with `b=[3,2]` → `[[1,1,3],[2,2,4]]`. Also verified: `cho_solve` from
a raw `cholesky` factor `((&l, Lower), &b)`, nested `((c, uplo), b)`, and an
off-order factor view.

### 6.4 Ownership facts observed

- Factor `c`: **only read**, never modified, in all forms. A mutable factor view
  passed with consumed `b` is read only (its triangle entries are not changed
  by the solve); a factor with arbitrary values in the other triangle works
  (dirty lower/upper tests); a column-major factor view solves correctly.
- Read-only `b` (`&`/view): solution is freshly allocated; `b` untouched; result
  pointer differs from `b`'s pointer.
- Mutable `b` in device order: solved in place; returned solution **aliases**
  `b`'s buffer; `b` now holds `x` (verified after dropping the borrowed result).
- Owned `b`: consumed; returned solution **is** `b`'s buffer (pointer equal).
- Off-order mutable `b`: solved in a contiguous work buffer and written back
  into `b`; returned solution aliases `b`'s buffer; pointer equal.
- Padded mutable matrix `b`: only the viewed region is written; padding stays
  at its original value (`7.0`).
- Stacked row-major in-place `b` (`[3,2]` batched vectors): returned solution
  aliases `b`; each row solved independently.
- `b` batch broadcast: read-only `b` of batch 1 broadcasts against factor batch
  3; read-only factor of batch 1 broadcasts against `b` batch 3. In-place `b`
  cannot grow to the broadcast batch: `InvalidLayout`.

### 6.5 Failure conditions observed

- Factor 1-D: `InvalidLayout`.
- Factor non-square: `InvalidLayout`.
- `b` row dimension mismatch: `InvalidLayout`.
- `b` rank 3 next to a 2-D factor, and `b` rank 0 next to a 2-D factor:
  `InvalidLayout`.
- Non-broadcastable batches (factor batch 3 vs `b` batch 2): `InvalidLayout`.
- 2-D `b` next to a 3-D factor is treated as a **batch of vectors**; sharing one
  matrix requires a size-1 batch axis `(1, N, K)`:
  - `b` shape `[3,2]` with factor `[3,2,2]` → succeeds as 3 vectors;
  - `b` shape `[2,2]` with factor `[3,2,2]` → `InvalidLayout` (cannot broadcast
    vector batch 2 against factor batch 3);
  - `b` shape `[1,2,2]` with factor `[3,2,2]` → succeeds and broadcasts shared
    matrix.
- In-place `b` with batch 1 against factor batch 3: `InvalidLayout` (in-place
  cannot grow); the same read-only `b` broadcasts fine.
- 1-D `b` next to a 3-D factor: `InvalidLayout`.
- Zero-size: N=0 (matrix and vector `b`), K=0, empty batch both orders → empty
  result without error.
- No non-PD error arises in `cho_solve` itself (it takes the factor); no Faer
  path; `DeviceMismatch` not triggerable.

### 6.6 Surprises / contradictions for the doc writer

1. **2-D `b` next to a stacked factor is a batch of vectors, not a shared
   matrix**. This is the most likely user trap; state it explicitly and show
   `(1, N, K)` for a shared matrix if space allows.
2. **Owned `b` means in-place alias**: the returned tensor is the caller's `b`
   buffer; read-only `b` always allocates. Same rule as the shared solve-plan
   contract.
3. **In-place `b` cannot grow** to the broadcast batch while read-only `b` can.
4. Factor mutability is not used: `cho_solve` reads only the `uplo` triangle.
   The typed API only allows a mutable factor when `b` is consumed.
5. `cho_solve` has **no Faer implementation** and no `None` flag: the flag is
   always concrete (`FlagUpLo` or `ChoFactorResult.uplo`).
6. The exact complex solution for the tested Hermitian 2x2 is `[ 1+0i 0+0i]`;
   complex factor display is `[[ 2+0i 0+0i]\n [ 0-1i 2+0i]]`.

Tests: `doc_cho_solve_standard_openblas`, `doc_cho_solve_triangle_openblas`,
`doc_cho_solve_ownership_openblas`, `doc_cho_solve_forms_openblas`,
`doc_cho_solve_stack_orders_openblas`, `doc_cho_solve_refusals_openblas`,
`doc_cho_solve_complex_openblas`.

## 7. `ldl`

### 7.1 Forms exercised

- Bare `ldl(&a)`, `ldl(a.view())`, owned `ldl(a.to_owned())`, mutable
  `ldl(a.to_owned().view_mut())`, one-tuple `ldl((a.to_owned(),))`; `ldl_f(&a)`.
- Tuples `(a,)`, `(a, hermitian)` (`true`, `false`), `(a, uplo)`,
  `(a, hermitian, uplo)`, `(a, hermitian, None)`,
  `(a, hermitian, Some(uplo))`; `(a, Lower)`, `(a, Upper)`.
- `LdlResult`: public fields `lu`, `d`, `perm`; tuple conversions both ways;
  `perm` is 0-based; `lu[perm,:]` triangular; `A = lu @ d @ luᴴ` (or `ᵀ`).
- Fixtures:
  - `SYM3 = [[4,2,0],[2,5,2],[0,2,5]]` → no pivoting, exact integer factors;
  - `swap = [[0,1],[1,1]]` → non-identity `perm=[1,0]`, exact factors;
  - `block = [[0,1],[1,0]]` → 2x2 pivot block in `d`, `lu=I`, Lower and Upper;
  - mixed `[[4,9],[2,5]]` → Lower gives 1x1 factors, Upper gives 2x2 block
    `d=[[4,9],[9,5]]`, `lu=I`;
  - rank-2 `[[1,1,0],[1,1,0],[0,0,2]]` and all-zero 3x3 → singular, not errors;
  - symmetric `[[4,2],[2,5]]` Upper → bottom-up factors `lu=[[1,0.4],[0,1]]`,
    `d=diag(3.2,5)`; column-major device gives the same factors.
- Stacked row-major `[2,3,3]` (perm `[2,3]`) and column-major `[3,3,2]`
  (perm `[3,2]`); col default is Lower; per-slot reconstruction.
- Complex: Hermitian lower `[[4,2i],[-2i,5]]` → `lu=[[1,0],[-0.5i,1]]`,
  `d=diag(4,4)`; Hermitian Upper → `lu=[[1,0.4i],[0,1]]`, `d=diag(3.2,5)`;
  complex symmetric `[[4,2i],[2i,5]]` with `hermitian=false` →
  `lu=[[1,0],[0.5i,1]]`, `d=diag(4,6)`, while the default (`true`) on the same
  lower triangle reconstructs its Hermitian completion `[[4,-2i],[2i,5]]`
  (`d=diag(4,4)`).
- Refusals: 1-D bare and 1-tuple; non-square; zero-size/empty batches both
  orders.

### 7.2 Forms in source not exercised

- No Faer impl; no CUDA/HIP run; non-OpenBLAS CPU BLAS not run.
- Complex Hermitian 2x2 **pivot block** in `d` (all complex fixtures have 1x1
  pivots); source sets the 2x2 block's off-diagonals with conjugation for the
  Hermitian form, which is therefore source-verified only.
- Complex symmetric `Upper`; complex input with nonzero imaginary diagonal
  (source module docs state the Hermitian form ignores diagonal imaginary
  parts; not separately tested).
- 0-D input (1-D tested); internal invalid-pivot `InvalidValue` path;
  `DeviceMismatch`.

### 7.3 Candidate visible examples

All three use `DeviceOpenBLAS` (features `linalg` + `openblas`), RowMajor,
real `f64`, default `Lower` unless a flag is shown.

**L1 (primary) — SciPy-style LDL: `lu`, block-diagonal `d`, permutation**

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![4.0_f64, 2.0, 0.0, 2.0, 5.0, 2.0, 0.0, 2.0, 5.0], [3, 3].c(), &device));
let result = rt::linalg::ldl(&a);
println!("{}", result.lu);
// [[ 1 0 0]
//  [ 0.5 1 0]
//  [ 0 0.5 1]]
println!("{}", result.d);
// [[ 4 0 0]
//  [ 0 4 0]
//  [ 0 0 4]]
println!("{}", result.perm);
// [ 0 1 2]
```

**L2 — pivoting: `lu[perm, :]` restores triangular order**

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![0.0_f64, 1.0, 1.0, 1.0], [2, 2].c(), &device));
let result = rt::linalg::ldl(&a);
println!("{}", result.lu);
// [[ 1 1]
//  [ 1 0]]
println!("{}", result.d);
// [[ 1 0]
//  [ 0 -1]]
println!("{}", result.perm);
// [ 1 0]
```

For this result, `lu[perm, :]` is `[[1, 0], [1, 1]]` (unit lower triangular) and
`lu @ d @ luᵀ = a`.

**L3 — triangle selection and a 2x2 pivot block**

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![4.0_f64, 9.0, 2.0, 5.0], [2, 2].c(), &device));
let lower = rt::linalg::ldl((&a, Lower));
let upper = rt::linalg::ldl((&a, Upper));
println!("{}", lower.lu);
// [[ 1 0]
//  [ 0.5 1]]
println!("{}", lower.d);
// [[ 4 0]
//  [ 0 4]]
println!("{}", upper.lu);
// [[ 1 0]
//  [ 0 1]]
println!("{}", upper.d);
// [[ 4 9]
//  [ 9 5]]
println!("{}", upper.perm);
// [ 0 1]
```

`Lower` reads `[[4, 2], [2, 5]]`; `Upper` reads `[[4, 9], [9, 5]]` and produces
a 2x2 pivot block (`d`). Both `perm` values are `[ 0 1]`.

### 7.4 Ownership facts observed

- Read-only `&a` / view: input untouched; all three outputs freshly allocated.
- Owned input: consumed; outputs all freshly allocated (`lu`/`d` pointers differ
  from the input pointer).
- Mutable view in device order: input is scratch and **destroyed** (after the
  call its content differs from the original `a`); the input buffer pointer is
  retained; outputs fresh. In the test, `m = a.to_owned()` passed as
  `m.view_mut()` no longer equals `a` afterwards.
- Mutable view off-order (F-contiguous under RowMajor): factored in a work
  buffer, input left **untouched**; outputs fresh.
- Outputs never alias each other or the input: `blas_impl_ldl_f` allocates `lu`,
  `d` and `perm` with three separate `zeros_f` calls (verified against input;
  reconstruction per slice).
- The other triangle of `a` is never read (mixed-triangle tests).
- `ldl` result fields are always dense; `d` carries 2x2 blocks; `lu` has unit
  diagonal; `perm` is fresh and 0-based.
- Stacked column-major `perm` shape is `[3, 2]` (matrix axes lead, permutation
  axis last); row-major `perm` shape is `[2, 3]` (permutation axis last).
  `lu`/`d` shape is `[3, 3, 2]` col-major, `[2, 3, 3]` row-major.

### 7.5 Failure conditions observed

- 1-D input (both bare `&v` and 1-tuple `(v.view(),)`): `InvalidLayout`.
- Non-square matrix (`2x3`): `InvalidLayout`.
- Zero-size `[0, 0]`, empty batch row `[0, 3, 3]`, empty batch col
  `[3, 3, 0]`: empty outputs, no error.
- Singular matrices: **no error**. Rank-2 → `d[[1,1]] == 0` exactly; all-zero →
  `d == 0` exactly; `perm=[ 0 1 2]`; `lu=I` in both cases.
- Internal invalid-pivot `InvalidValue` is defensive and not reachable through
  normal inputs; no `FaerError` path (no Faer impl); no `DeviceMismatch`
  through the typed API.

### 7.6 Surprises / contradictions for the doc writer

1. **Default `uplo` is always `Lower`**, even on a ColMajor device (unlike
   `cholesky`, `cho_factor`, `solve_symmetric`).
2. **Upper is not the transpose of Lower**: LAPACK's upper `SYTRF` processes
   from the bottom up. For `A=[[4,2],[2,5]]`:
   - Lower → `lu=[[1,0],[0.5,1]]`, `d=diag(4,4)`;
   - Upper → `lu=[[1,0.4],[0,1]]`, `d=diag(3.2,5)`.
   Both reconstruct `A`; do not claim identical `d` for Lower and Upper.
3. **`lu` is not triangular before applying `perm`**: `lu[perm,:]` is the unit
   lower/upper factor. State the indexing rule; the `swap` example shows it
   (`lu=[[1,1],[1,0]]`, `perm=[1,0]`).
4. **Singularity is not an error**: a zero pivot appears on `d`; the docs must
   not promise a failure for singular `a` (unlike `solve_symmetric`, where a
   singular `a` gives `InvalidValue`). `SYTRF` `info > 0` is intentionally
   ignored.
5. **Owned/mutable differences are subtle**: read-only input untouched; owned
   input consumed (outputs fresh); in-order mutable input is **destroyed**;
   off-order mutable input is untouched. All outputs are fresh, in contrast to
   `cholesky`/`cho_factor` where mutable/owned outputs alias input.
6. **`hermitian = false` matters for complex symmetric input**: default `true`
   reads the chosen triangle as a Hermitian matrix (the lower triangle of
   `[[4,2i],[2i,5]]` becomes `[[4,-2i],[2i,5]]`); `false` gives the symmetric
   factorization. On real input the flag has no effect.
7. **`perm` shapes follow stack order**: `[3,2]` for a col-major stack of two
   3x3 matrices, `[2,3]` for the corresponding row-major stack.
8. 1-tuple `(a,)` is a real accepted spelling (canonical tests use it for the
   1-D refusal); it is easy to overlook.
9. For an `Upper` call, `lu[perm,:]` is unit **upper** (not lower); `d` block
   order follows the same bottom-up processing as item 2.

Tests: `doc_ldl_standard_openblas`, `doc_ldl_perm_blocks_openblas`,
`doc_ldl_forms_openblas`, `doc_ldl_stacked_orders_openblas`,
`doc_ldl_ownership_openblas`, `doc_ldl_triangle_and_singular_openblas`,
`doc_ldl_refusals_openblas`, `doc_ldl_complex_openblas`.

## 8. `solve_symmetric`

### 8.1 Forms exercised

- All tuple spellings: `(a, b)`, `(a, b, hermi)`, `(a, b, uplo)`,
  `(a, b, hermi, uplo)`, `(a, b, hermi, Some(uplo))`; `solve_symmetric_f`.
- Ownership grid: read-only `a` × read-only `b`; read-only `a` × mutable `b`;
  read-only `a` × owned `b`; mutable `a` × read-only `b`; mutable `a` × mutable
  `b`; mutable `a` × owned `b`; owned `a` × read-only `b`; owned `a` × mutable
  `b`; owned `a` × owned `b`.
- `a` in device order, off-order mutable `a`, padded mutable `b`; vector and
  matrix `b`.
- RowMajor and ColMajor default triangle behavior; mixed `[[2,1],[0,2]]`;
  symmetric `[[2,1],[1,2]]`; symmetric indefinite `[[0,1],[1,0]]`.
- Stacks: row `[3,2,2]` + batched vectors `[3,2]`; col `[2,2,3]` + `[2,3]`;
  matrix `b` broadcast (`[1,2,2]` and col `[2,2,1]`); factor batch 1 over `b`
  batch 3.
- Complex: Hermitian `[[2,i],[-i,2]]` (default and `Upper`); complex symmetric
  `[[2,i],[i,2]]` with `hermi=false`; flag-distinguishing check showing
  `hermi=true` reads the lower triangle as Hermitian `[[2,-i],[i,2]]` while
  `false` keeps it symmetric.
- Refusals: `a` 1-D/non-square; `b` row mismatch; `b` rank 3 next to 2-D `a`;
  non-broadcastable batches; 2-D `b` next to 3-D `a` interpreted as vector batch
  (and shared-matrix `[2,2]` refusal); in-place `b` batch growth; mutable `a`
  batch growth; singular `a`; 1-D `b` next to 3-D `a`; zero-size N=0, K=0,
  empty batch both orders.

### 8.2 Forms in source not exercised

- No Faer impl; no CUDA/HIP run; non-OpenBLAS CPU BLAS not run.
- 0-D `a`/`b`; complex `Upper` with `hermi=false`; complex stacked inputs;
  `DeviceMismatch`.
- Mutation of mutable `a` on an error path (never written through on success;
  source says never).

### 8.3 Candidate visible examples

All three use `DeviceOpenBLAS` (features `linalg` + `openblas`) and real `f64`.
P1/P3 use the RowMajor default.

**P1 (primary) — solve a symmetric system with a vector right-hand side**

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
let b = rt::asarray((vec![3.0_f64, 3.0], [2].c(), &device));
let x = rt::linalg::solve_symmetric((&a, &b));
println!("{x}");
// [ 1 1]
```

**P2 — the default triangle follows the device order**

```rust
# use rstsr::prelude::*;
# let mut row_device = DeviceOpenBLAS::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceOpenBLAS::default();
# col_device.set_default_order(ColMajor);
let a = rt::asarray((vec![2.0_f64, 1.0, 0.0, 2.0], [2, 2].c(), &row_device));
let b = rt::asarray((vec![3.0_f64, 3.0], [2].c(), &row_device));
let row = rt::linalg::solve_symmetric((&a, &b));
println!("{row}");
// [ 1.5 1.5]
let a_col = rt::asarray((vec![2.0_f64, 1.0, 0.0, 2.0], [2, 2].c(), &col_device));
let b_col = rt::asarray((vec![3.0_f64, 3.0], [2].c(), &col_device));
let col = rt::linalg::solve_symmetric((&a_col, &b_col));
println!("{col}");
// [ 1 1]
```

`RowMajor` default Lower reads `[[2, 0], [0, 2]]`; `ColMajor` default Upper reads
`[[2, 1], [1, 2]]`.

**P3 — a matrix right-hand side**

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
let b = rt::asarray((vec![3.0_f64, 4.0, 3.0, 2.0], [2, 2].c(), &device));
let x = rt::linalg::solve_symmetric((&a, &b));
println!("{x}");
// [[ 1 2]
//  [ 1 0]]
```

Additional verified outputs: for the indefinite `A=[[0,1],[1,0]]` and
`b=[1,2]`, `solve_symmetric` returns `[ 2 1]`; stacked row-major batched vectors
with factor slots `[[2,1],[1,2]]`, `diag(2,2)`, `[[2,1],[1,2]]` and
`b=[[3,3],[3,3],[4,2]]` → `[[ 1 1]\n [ 1.5 1.5]\n [ 2 0]]`; column-major
`[2,3]` → `[[ 1 1.5 2]\n [ 1 1.5 0]]`. Complex solutions print as
`[ 1+0i 0+0i]` for both the Hermitian and symmetric tested cases.

### 8.4 Ownership facts observed

- **`a` is never written through**:
  - read-only `a` untouched;
  - mutable `a` in device order retains all original values after the call
    (verified for both read-only and owned `b`);
  - off-order mutable `a` untouched;
  - owned `a` is consumed; its values are not written back (outputs are fresh
    whenever `b` is read-only).
  This contradicts the comment in the canonical conformance test
  `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/solve_symmetric.rs`
  ("in-place a and b: a is destroyed, b holds the solution"); the RSTSR
  implementation and `blas_impl/solve_symmetric.rs` module docs say `a` is
  never written through. Trust the observed/source behavior; the canonical
  comment appears to describe a legacy/internal expectation, and the canonical
  test only asserts `b`.
- `a` mutable/owned must already fit the broadcast batch of `a` and `b`; it
  cannot grow (`InvalidLayout` when `a` batch 1 and `b` batch 3). A read-only
  `a` of batch 1 broadcasts to batch 3 fine.
- Read-only `b`: original `b` untouched; solution freshly allocated (pointer
  differs).
- Mutable `b` in device order: in-place; returned solution aliases `b`'s
  buffer; `b` now holds `x`.
- Owned `b`: consumed; result is `b`'s buffer.
- Off-order mutable `b`: solved in work buffer, written back to `b`; result
  aliases `b`; pointer equal.
- Padded mutable `b`: viewed 2x2 region solved in place; outer padding stays
  `7.0`.
- Mutable `a` + mutable `b`: `a` unchanged, result aliases `b`'s buffer.
- Zero-size and empty batch produce correctly shaped empty results; no driver
  call.

### 8.5 Failure conditions observed

- `a` 1-D or non-square: `InvalidLayout`.
- `b` row mismatch; `b` rank 3 next to 2-D `a`; `b` rank 1 next to 3-D `a`:
  `InvalidLayout`.
- Non-broadcastable batches (e.g. `a` batch 3, `b` batch 2): `InvalidLayout`.
- 2-D `b` next to 3-D `a` is a batch of vectors; a 2x2 `b` is interpreted as
  batch 2 of length-2 vectors and then fails to broadcast with batch 3:
  `InvalidLayout`. Shared matrix needs `(1, N, K)`.
- In-place `b` with batch 1 against `a` batch 3: `InvalidLayout`; read-only `b`
  broadcasts.
- Mutable `a` batch 1 against `b` batch 3: `InvalidLayout` (source message:
  `solve_symmetric: mutable a cannot grow to the broadcast batch; pass an
  immutable a`).
- Singular `a` (all zeros, `b=[1,2]`): `InvalidValue` (`Lapack SYSV (info = 1)`),
  not `InvalidLayout`.
- Symmetric indefinite nonsingular `a` succeeds (no PD requirement).
- Zero-size N=0 (matrix/vector b), K=0, empty batch both orders: fine.
- No Faer/`DeviceMismatch` paths through the typed API.

### 8.6 Surprises / contradictions for the doc writer

1. **`a` is never written through**, even when mutable/owned; and mutable `a`
   cannot grow to the broadcast batch. The canonical test comment says `a` is
   destroyed — do not copy that claim.
2. **Default triangle follows the device order**; P2 shows `[1.5, 1.5]` vs
   `[1, 1]` for the same logical buffer on RowMajor vs ColMajor.
3. **Not PD-only**: the algorithm is `SYSV`/`HESV`; symmetric indefinite
   nonsingular systems solve successfully; only a singular `a` gives
   `InvalidValue`.
4. **`hermi` defaults to true**; for complex symmetric input pass
   `hermi=false`, otherwise the chosen triangle is completed as Hermitian.
   (The flag has no effect on real input.)
5. **RHS shape rule is relative to `a`'s rank**: `b` with one fewer axis is a
   vector; next to a stack, a 2-D `b` is a batch of vectors.
6. **`b` ownership decides output ownership**: read-only `b` → fresh; mutable
   or owned `b` → aliases `b`. `a` ownership is irrelevant to output ownership
   (only to whether `a` can be grown/consumed).
7. `solve_symmetric` has **no Faer implementation** and takes a tuple; there is
   no bare `solve_symmetric(a, b)` in the Rust API.

Tests: `doc_solve_symmetric_standard_openblas`,
`doc_solve_symmetric_uplo_orders_openblas`,
`doc_solve_symmetric_ownership_openblas`,
`doc_solve_symmetric_stack_orders_openblas`,
`doc_solve_symmetric_refusals_openblas`,
`doc_solve_symmetric_complex_openblas`.

## 9. Handoff notes / open items

- **For visible examples**: C1/C2/C3, F1/F2/F3, S1/S2/S3, L1/L2/L3, P1/P2/P3
  above are ready to paste (hidden `#` lines included). All printed strings are
  asserted in the tests; the combined candidate check passed.
- **Feature caveat for complex examples**: the draft tests use `num::Complex::new`; if
  doctests do not have `num` in scope, keep complex outputs in prose/tables or
  use only real examples. The complex strings are still exact and verified.
- **Wording suggestions** (based on observed behavior):
  - "The other triangle is ignored when reading; only `cho_factor`'s immutable
    result cleans it, `cholesky` always cleans it."
  - "`ldl` uses LAPACK `SYTRF`/`HETRF` without treating a zero pivot as an
    error; `d` is dense block-diagonal, `lu[perm,:]` is triangular."
  - "For `ldl`, `Upper` factors from the bottom, so its `d` and `lu` are not the
    transpose/permutation of the `Lower` result; both satisfy `A = lu d luᴴ`."
  - "`solve_symmetric` never writes into `a`; it needs `b`'s ownership for
    output ownership only."
- **Open questions for the writer / review** (not resolved by this worker):
  - Whether public rustdoc should expose the exact `FaerError` vs `InvalidValue`
    mapping for non-PD inputs as a device-specific note; tests prove both.
  - Whether to claim `ldl` real Upper "bottom-up" behavior in prose; we observed
    it and source/LAPACK (`dsytf2`, `K=N..1` for `UPLO='U'`) supports it.
  - Whether to mention GPU `linalg_check_info`/poison behavior; not tested here
    and CUDA docs may differ.
- **Files not touched**: no `src/`, `Cargo.toml`, `tests/doc_draft.rs`,
  `tests/doc_draft/eigh.rs`/`eigvalsh.rs`, `tests/tmp_l1*.rs`, other tests, or
  git state. The five test files are untracked new files; no commit made.

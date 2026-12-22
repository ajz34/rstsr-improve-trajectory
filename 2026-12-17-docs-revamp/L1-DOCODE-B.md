# L1-DOCODE-B: `doc_draft` evidence for `det`, `slogdet`, `inv`, `matrix_power`

Status: draft tests written and passing; report ready for the L1 writer. No source,
Cargo, tracker, or sibling `doc_draft` file was modified.

- Scope files (all under `rstsr/rstsr-linalg-traits/tests/doc_draft/`):
  `det.rs` (8 tests), `slogdet.rs` (7 tests), `inv.rs` (8 tests),
  `matrix_power.rs` (10 tests). Total: **33 tests**.
- Command run (exact):
  `cd /home/a/rstsr_pack/rstsr && RSTSR_DEV=1 RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --test tmp_l1b --release --features faer -- --test-threads=1 --nocapture`
- Result: `test result: ok. 33 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out`.
  Only build-script warning: the pre-existing `RSTSR_DEV=1 ... libopenblas was not found in LD_LIBRARY_PATH` notice.
- Devices exercised: `DeviceFaer` and `DeviceOpenBLAS`, under both `RowMajor`
  and `ColMajor` default orders.
  CUDA/HIP and other CPU-BLAS backends were not runnable/not run (see §6).
- Test conventions: every tensor value printed in the tests is also asserted
  as an exact `Display` string; every numerical claim also has a shape-checked
  `rt::allclose`/invariant check (`assert_allclose!` checks shapes first because
  `rt::allclose` broadcasts). `%` is matrix multiplication.
- Evidence labels below: **asserted** = printed and exact-string asserted in the
  draft tests; **probe** = an additional observation from temporary probes that
  is *not* pinned by the draft tests (do not copy a probe-only display into a
  docstring without re-checking).

## 0. At a glance

| Family | Only accepted call form(s) | Result | Faer mutable input? | OpenBLAS mutable input? | Singular input: Faer | Singular input: OpenBLAS |
| --- | --- | --- | --- | --- | --- | --- |
| `det` | `det(a)`, `det_f(a)`; single tensor; no tuple/options/builder | `Tensor<T, _, IxD>`: 0-d for 2-D, batch shape for stack | No (compile-time) | Yes: in-order destroyed; off-order **not** written back | `Ok`: `-0` / `0` / `NaN` / near-zero, matrix-dependent | `Err(InvalidValue)` from GETRF (info=1/2) |
| `slogdet` | `slogdet(a)`, `slogdet_f(a)`; single tensor; no options/builder | `SLogDetResult<Tensor<T, _, IxD>, Tensor<T::Real, _, IxD>>`; both 0-d/batch | Yes in trait, but input is **never modified** | Yes, but input is **never modified** | `Ok`: usually `(0, -inf)`; all-zero gives `(NaN, NaN)` | `Err(InvalidValue)` from GETRF (real and complex) |
| `inv` | `inv(a)`, `inv_f(a)`; single tensor; no options/builder | `Tensor<T, _, D>` with the **same shape** as `a` | No (compile-time) | Yes: in-place, returned view aliases input; off-order written back | `Ok`: non-finite entries (`inf`/`NaN`) | `Err(InvalidValue)` from GETRF (info=1/2) |
| `matrix_power` | `matrix_power((a, n))`, `matrix_power_f((a, n))`; tuple only; `n: isize` only | `Tensor<T, _, D>` with the **same shape** as `a` | No (compile-time) | Yes: in-place, returned view aliases input; off-order written back | `n >= 0`: works; `n < 0`: `Ok` with non-finite entries | `n >= 0`: works; `n < 0`: `Err(InvalidValue)` from GETRF |

Call-form inventory for overload classification (O0–O5): `det`, `slogdet`, and
`inv` each have exactly one positional form `f(a)`; `matrix_power` has exactly
one tuple form `matrix_power((a, n))`. Beyond that, none of the four accepts a
tuple/options argument, and none has a builder or args record. Faer has no
`TensorMut` impl for `det`, `inv`, or `matrix_power`; it does accept `TensorMut`
for `slogdet`, which never mutates it. CUDA/HIP implement the same four argument
kinds as CPU BLAS; see §6.

## 1. `det`

### 1.1 Forms exercised and source facts

- Call forms: `rt::linalg::det(&a)`, `det(a.view())`, `det(owned)`;
  `det(b.view_mut())`, `det(parent.i_mut((.., ..2)))` on OpenBLAS; `det_f(...)`
  for all refusals and for the Faer singular checks.
- Implementations (`rstsr-linalg-traits/src/`): Faer
  `faer_impl/det.rs` (faer `determinant()` per slice); CPU BLAS
  `blas_impl/det.rs` and per-device `linalg_auto_impl/det.rs`;
  CUDA/HIP `crates-device/rstsr-cuda/src/linalg/func_impl/det.rs`.
- Accepted ownership kinds:
  - Faer: `&TensorAny`, `TensorView`, owned `Tensor`. **No `TensorMut`**
    (compile-time E0277; source impl list confirms).
  - CPU BLAS: all four (`&TensorAny`, `TensorView`, `TensorMut`, owned).
  - CUDA/HIP: all four (source).
- Orders: matrix axes are the trailing two under `RowMajor` and the leading two
  under `ColMajor`; remaining axes are the batch. Both orders were exercised on
  both Faer and OpenBLAS.
- Shapes/dtypes exercised: 2-D 2×2 and 1×1; 3×3 triangular; stacks `[2,2,2]`
  (C-order RowMajor and F-order ColMajor) and `[2,2,3]` F-order ColMajor;
  non-square `2×3`, RowMajor `[2,2,3]`, 1-D and 0-D refusals; `f64` and
  `Complex<f64>`.
- Tests: `doc_det_basic_faer`, `doc_det_complex_both`, `doc_det_singular_faer`,
  `doc_det_orders_faer`, `doc_det_orders_openblas`, `doc_det_ownership_faer`,
  `doc_det_ownership_openblas`, `doc_det_refusals`.

### 1.2 Exact outputs asserted

| Input (device, order) | Printed result | Shape / notes |
| --- | --- | --- |
| `[[1,2],[3,4]]` (Faer, RowMajor) | `-2` | `[]`, `ndim() == 0`, `.to_scalar() == -2.0 == 1*4 - 2*3` |
| `[[4]]` (Faer, RowMajor) | `4` | `[]` (1×1 input still yields a 0-d tensor) |
| 3×3 upper triangular `[[2,1,5],[0,3,7],[0,0,4]]` (Faer) | `24` | `[]`; equals `2*3*4` |
| `diag(i, 2)` complex (Faer and OpenBLAS) | `0+2i` | `[]`; OpenBLAS scalar matches `Complex::new(0.0, 2.0)` within `1e-12` |
| `diag(2, 3)` as complex (Faer) | `6+0i` | `[]`; complex dtype keeps `+0i` in `Display` |
| `[[1,2],[2,4]]` singular (Faer) | `-0` | `[]`; signed negative zero, `det_f` returns `Ok` |
| all-zero 2×2 (Faer) | `NaN` | `[]`; `det_f` returns `Ok` |
| RowMajor stack `[2,2,2]`, C data `[1,2,0,-2, 2,0,0,2]` (matrices `[[1,2],[0,-2]]`, `diag(2,2)`) | `[ -2 4]` | `[2]`; each slice equals the 2-D `det` |
| ColMajor stack `[2,2,2]`, F data `[1,0,2,-2, 2,0,0,2]` (same two matrices) | `[ -2 4]` | `[2]`; each slice equals the 2-D `det` |
| ColMajor `[2,2,3]`, F data for `[[1,2],[0,-2]]`, `diag(2,2)`, `diag(1,4)` | `[ -2 4 4]` | `[3]`; each slice equals the 2-D `det` |
| OpenBLAS stacks (same RowMajor/ColMajor cases) | checked with `allclose` (`1e-12`) to `[-2,4]`, `[-2,4,4]` | shapes `[2]`/`[3]`; exact display strings are **not** pinned |

Additional probe observations (not pinned): Faer `det([[2,1],[0,0]]) = 0`,
`det([[1,0],[0,0]]) = 0`, `det([[0,1],[0,0]]) = NaN`, `det([[0,0],[0,2]]) = NaN`,
`det([[0,0],[1,0]]) = -0`, near-singular `det([[1,2],[3,6]]) =
-0.00000000000000033306690738754696`. OpenBLAS prints `-2.0000000000000004` for
`[[1,2],[3,4]]`, `7.999999999999998` for `diag(2,4)` and exact `-2`/`4` for the
triangular/diagonal examples: its `det` is `sign * exp(logabsdet)`, not an exact
integer determinant. Faer `det` is always a 0-d `IxD` tensor for a 2-D input,
including 1×1.

### 1.3 Ownership facts

| Argument | Faer | OpenBLAS |
| --- | --- | --- |
| `&a` (read-only `TensorAny`) | untouched; fresh 0-d/batch output | untouched; fresh output (`ptr != a.ptr`) |
| `a.view()` / immutable strided view | untouched; fresh output | untouched; fresh output |
| mutable view (`b.view_mut()`) | **not accepted** (compile error) | in-order layout: used as LU scratch and **destroyed**; strided view with a leading-dimension gap: factored in place, gap entries untouched; **off-order layout: work buffer is not written back**, input unchanged |
| owned `Tensor` | consumed; output freshly allocated (`ptr != input.ptr`) | consumed; output freshly allocated (`ptr != input.ptr`) |

Evidence: `doc_det_ownership_faer`, `doc_det_ownership_openblas`; the OpenBLAS
off-order mutable case uses F-order `[[1,2],[3,4]]` on a RowMajor device and
asserts the display stays `[[ 1 2]\n [ 3 4]]` after the call. Contrast with `inv`
and `matrix_power`, whose off-order mutable inputs are written back.

### 1.4 Failure conditions

| Condition | Faer (`det_f`) | OpenBLAS (`det_f`) |
| --- | --- | --- |
| non-square matrix axes (2×3) | `InvalidLayout`; message prefix `det: the matrix must be square, got 2x3` | `InvalidLayout`; same prefix from the auto impl |
| 1-D input | `InvalidLayout` (`expected at least 2 dimensions, got 1`) | `InvalidLayout` (`expected at least 2 dimensions, got 1`) |
| 0-D input | `InvalidLayout` | `InvalidLayout` |
| RowMajor shape `[2,2,3]` (matrix axes trailing `2×3`) | `InvalidLayout` | `InvalidLayout` |
| exactly singular matrix | no error: `Ok(-0)` / `Ok(0)` / `Ok(NaN)` depending on pattern | `InvalidValue` (`Lapack GETRF (info = 1)` or `(info = 2)`); tested on `[[1,2],[2,4]]`, zero, `[[2,1],[0,0]]` |

OpenBLAS `det` uses the shared `ref_impl_slogdet_f` per slice and propagates its
`GETRF` error; Faer's `determinant()` is infallible for finite input. Complex
singular `det_f` on OpenBLAS was not separately exercised (same GETRF path);
only complex non-singular `det` was run.

### 1.5 Candidate visible examples (Faer; features `linalg` + `faer`)

**Primary** — 2×2 determinant is a 0-d tensor, not a Rust scalar:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
let d = rt::linalg::det(&a);
println!("{d}");
// -2
println!("{:?}", d.shape());
// []
# assert_eq!(d.ndim(), 0);
# assert_eq!(d.to_scalar(), 1.0 * 4.0 - 2.0 * 3.0);
```

**Secondary** — a RowMajor stack returns the batch shape `[2]`:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let data = vec![1.0_f64, 2.0, 0.0, -2.0, 2.0, 0.0, 0.0, 2.0];
let a = rt::asarray((data, [2, 2, 2].c(), &device));
let dets = rt::linalg::det(&a);
println!("{dets}");
// [ -2 4]
println!("{:?}", dets.shape());
// [2]
# assert_eq!(rt::linalg::det(&a.i((0, .., ..))).to_scalar(), -2.0);
```

**Tertiary (order-dependent shape)** — ColMajor reads the leading two axes as
the matrix, so `[2,2,3]` is a stack of three 2×2 matrices; the same shape and
C-order data under RowMajor is a non-square 2×3 matrix and `det_f` returns
`InvalidLayout`:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(ColMajor);
let data = vec![1.0_f64, 0.0, 2.0, -2.0, 2.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 4.0];
let a = rt::asarray((data, [2, 2, 3].f(), &device));
let dets = rt::linalg::det(&a);
println!("{dets}");
// [ -2 4 4]
println!("{:?}", dets.shape());
// [3]
# assert_eq!(format!("{dets}"), "[ -2 4 4]");
```

### 1.6 Surprises / writing cautions for `det`

- **0-d tensor, not scalar**: for a 2-D input `det` returns shape `[]` and
  `Display` prints a bare number (`-2`, `-0`, `NaN`, `4`); a 1×1 input does the
  same. Do not write `det(a) -> f64`; write `Tensor<...>` / 0-d tensor.
- **CPU BLAS singular contract is an error, not zero**: OpenBLAS raises
  `InvalidValue` from GETRF on an exactly singular matrix. `det` panics on such
  input on CPU BLAS; `det_f` surfaces the error. Faer instead returns `Ok` and
  can produce `-0`, `0`, `NaN`, or a tiny non-zero value. Avoid a prose claim
  that "a singular matrix has determinant 0" for all devices; say what each
  backend does or restrict the statement to mathematical/NumPy behaviour.
- **Faer `det` itself is not uniform on singular input** (see probe list above);
  even `-0` is observable and displayed as `-0`.
- **OpenBLAS `det` rounding**: it is computed as `sign * exp(logabsdet)`, so
  integer determinants can print with last-bit noise (`-2.0000000000000004`);
  use Faer for exact visible examples. Tests compare OpenBLAS `det` with
  `allclose`, not exact strings.
- **Ownership asymmetry**: Faer has no mutable input; on OpenBLAS an
  in-order mutable input is destroyed by LU, but an **off-order** mutable input
  is factored in a work buffer that is *not* written back (the caller's tensor
  stays unchanged). This differs from `inv` and `matrix_power`, which write back
  off-order mutable inputs. A mutable strided view with a gap is factored in
  place and the gap is untouched.
- **Complex display**: complex results always show the imaginary part, including
  `6+0i` for a real-valued complex matrix; `0+2i` is the exact display for
  `diag(i, 2)`.
- **Order**: `ColMajor` uses `[2,2,3].f()` for three 2×2 matrices; the batch
  shape is `[3]`. RowMajor with the same shape is invalid. `det` has no order-
  dependent batch-axis placement because its output is only the batch shape.

## 2. `slogdet`

### 2.1 Forms exercised and source facts

- Call forms: `rt::linalg::slogdet(&a)`, `slogdet(a.view())`,
  `slogdet(owned)`, `slogdet(b.view_mut())`, `slogdet_f(...)`; tuple conversions
  in both directions; `SLogDetResult` fields.
- Implementations: Faer `faer_impl/slogdet.rs` (partial-pivot LU); CPU BLAS
  `blas_impl/slogdet.rs` + `ref_impl_slogdet_nd_f`; CUDA/HIP
  `func_impl/slogdet.rs`. `SLogDetResult` is in `traits_def.rs` and is
  reachable as `rstsr::prelude::linalg::SLogDetResult`.
- Accepted ownership kinds:
  - Faer: `&TensorAny`, `TensorView`, `TensorMut`, owned. The mutable impl is
    present in the trait list but the implementation calls the read-only
    routine; **no input is modified**.
  - CPU BLAS: all four; likewise never modifies the input.
  - CUDA/HIP: all four (source); read-only view passed to the shared routine.
- Result: `SLogDetResult<Tensor<T, Device, IxD>, Tensor<T::Real, Device, IxD>>`;
  `sign` has the input dtype (`Complex<f64>` for complex input); `logabsdet` is
  real (`f64` for `f64`/`Complex<f64>`). Both fields have the batch shape (0-d
  for 2-D input).
- Tests: `doc_slogdet_basic_faer`, `doc_slogdet_complex_both`,
  `doc_slogdet_singular_faer`, `doc_slogdet_orders_faer`,
  `doc_slogdet_orders_openblas`, `doc_slogdet_ownership`,
  `doc_slogdet_refusals`.

### 2.2 Exact outputs asserted

| Input (device, order) | `sign` | `logabsdet` | Shapes / notes |
| --- | --- | --- | --- |
| `[[1,2],[0,-2]]` (Faer, RowMajor) | `-1` | `0.6931471805599453` (`2.0_f64.ln()`) | both `[]`, `ndim()==0`; `sign * exp(logabsdet) == det == -2`; tuple conversions round-trip; `slogdet_f` same |
| `[4]` 1×1 (Faer, RowMajor) | `1` | `1.3862943611198906` | both `[]` |
| `diag(i,2)` complex (Faer and OpenBLAS) | `0+1i` | `0.6931471805599453` | both `[]`; `sign` is `Complex<f64>`, `logabsdet` is `f64` |
| `[[i,1],[0,i]]` complex (Faer and OpenBLAS) | `-1+0i` | `0` | both `[]`; reconstruction vs `det` |
| `diag(2,-3)` complex (Faer and OpenBLAS) | `-1+0i` | `1.791759469228055` | both `[]` |
| `[[1,2],[2,4]]` singular (Faer) | `0` (positive zero) | `-inf` | both `[]`; `slogdet_f` returns `Ok` |
| `[[2,1],[0,0]]` singular (Faer) | `0` | `-inf` | `slogdet_f` returns `Ok` |
| all-zero 2×2 (Faer) | `NaN` | `NaN` | `slogdet_f` returns `Ok` |
| complex `[[1,2],[2,4]]` (Faer) | `0+0i` | `-inf` | both `[]`; real-valued complex input |
| RowMajor stack `[2,2,2]`, C data `[1,2,0,-2, 2,0,0,2]` | `[ -1 1]` | `[ 0.6931471805599453 1.3862943611198906]` | both `[2]`; per-slice matches 2-D; `sign * exp(logabsdet)` matches `det(stack)` within `1e-12` |
| ColMajor stack `[2,2,2]`, F data `[1,0,2,-2, 2,0,0,2]` | `[ -1 1]` | same | both `[2]`; per-slice and reconstruction |
| ColMajor `[2,2,3]`, F data for `[[1,2],[0,-2]]`, `diag(2,2)`, `diag(1,4)` | `[ -1 1 1]` | `[ 0.6931471805599453 1.3862943611198906 1.3862943611198906]` | both `[3]`; per-slice match |
| OpenBLAS stacks (RowMajor/ColMajor `[2,2,2]` and ColMajor `[2,2,3]`) | same exact displays | same exact displays | shapes `[2]`/`[3]`; per-slice and reconstruction |

OpenBLAS non-singular stack displays are exact and matched Faer for these
triangular/diagonal matrices. Complex OpenBLAS non-singular outputs (`diag(i,2)`,
`[[i,1],[0,i]]`, `diag(2,-3)`) were also asserted exact.

### 2.3 Ownership facts

| Argument | Faer | OpenBLAS |
| --- | --- | --- |
| `&a` / `a.view()` / immutable strided view | untouched; both outputs fresh; pointers differ from input and from each other | untouched; both outputs fresh; pointers differ from input |
| mutable view (`b.view_mut()`) | **accepted**, but input is bitwise unchanged; outputs fresh | **accepted**, input unchanged; outputs fresh |
| owned `Tensor` | consumed; outputs freshly allocated (`ptr != input.ptr`) | consumed; outputs fresh |

`SLogDetResult` takes ownership of its two tensors; no field aliases the input.
Faer's `TensorMut` impl and the CPU-BLAS mutable impl are convenient acceptance
extensions that behave read-only.

### 2.4 Failure conditions

| Condition | Faer (`slogdet_f`) | OpenBLAS (`slogdet_f`) |
| --- | --- | --- |
| non-square 2×3 | `InvalidLayout`; `slogdet: the matrix must be square, got 2x3` | `InvalidLayout`; shared layer message `linalg: expected square matrices, got 2x3` |
| 1-D / 0-D input | `InvalidLayout` (`expected at least 2 dimensions`) | `InvalidLayout` (`expected at least 2 dimensions`) |
| RowMajor `[2,2,3]` | `InvalidLayout` | `InvalidLayout` |
| singular real matrix | no error: `(0, -inf)` for `[[1,2],[2,4]]`/`[[2,1],[0,0]]`; `(NaN, NaN)` for all-zero | `InvalidValue` (`GETRF (info = 1/2)`); tested on `[[1,2],[2,4]]`, `[[2,1],[0,0]]`, zero |
| singular complex matrix | no error: `(0+0i, -inf)` for real-valued complex `[[1,2],[2,4]]` | `InvalidValue` (`GETRF (info = 2)`); tested on complex `[[1,2],[2,4]]` |

Faer's source comment says a zero pivot drives the sign to zero "as NumPy does",
but the all-zero matrix yields `NaN`/`NaN`; do not generalize rank deficiency to
a guaranteed `(0, -inf)` on Faer.

### 2.5 Candidate visible examples (Faer; features `linalg` + `faer`)

**Primary** — a 2×2 triangular input yields two 0-d tensors; the invariant is
`sign * exp(logabsdet) == det`:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![1.0_f64, 2.0, 0.0, -2.0], [2, 2].c(), &device));
let result = rt::linalg::slogdet(&a);
println!("{}", result.sign);
// -1
println!("{}", result.logabsdet);
// 0.6931471805599453
println!("{:?}", result.sign.shape());
// []
# let recon = result.sign.to_scalar() * result.logabsdet.to_scalar().exp();
# assert!((recon - rt::linalg::det(&a).to_scalar()).abs() < 1e-12);
```

**Secondary** — complex input keeps a complex `sign` and a real `logabsdet`:

```rust
# use rstsr::prelude::*;
# use num::Complex;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let ci = Complex::<f64>::new;
let a = rt::asarray((vec![ci(0.0, 1.0), ci(0.0, 0.0), ci(0.0, 0.0), ci(2.0, 0.0)], [2, 2].c(), &device));
let result = rt::linalg::slogdet(&a);
println!("{}", result.sign);
// 0+1i
println!("{}", result.logabsdet);
// 0.6931471805599453
# let sign: Complex<f64> = result.sign.to_scalar();
# let logabsdet: f64 = result.logabsdet.to_scalar();
# assert!((sign * logabsdet.exp() - rt::linalg::det(&a).to_scalar()).norm() < 1e-12);
```

**Tertiary (order/stack)** — ColMajor reads leading axes as the matrix and
returns batch-shaped `sign`/`logabsdet`:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(ColMajor);
let data = vec![1.0_f64, 0.0, 2.0, -2.0, 2.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 4.0];
let a = rt::asarray((data, [2, 2, 3].f(), &device));
let result = rt::linalg::slogdet(&a);
println!("{}", result.sign);
// [ -1 1 1]
println!("{}", result.logabsdet);
// [ 0.6931471805599453 1.3862943611198906 1.3862943611198906]
println!("{:?}", result.sign.shape());
// [3]
# assert_eq!(format!("{}", result.logabsdet), "[ 0.6931471805599453 1.3862943611198906 1.3862943611198906]");
```

### 2.6 Surprises / writing cautions for `slogdet`

- **Two 0-d tensors, not scalars**: both `sign` and `logabsdet` are tensors with
  shape `[]` for 2-D input; `Display` prints a bare scalar. The result is
  `SLogDetResult`, with public fields and tuple conversions
  (`From<(S,L)>`/`Into<(S,L)>` both ways; tested).
- **Complex sign, real log**: for complex input `sign` is `Complex<f64>` and
  prints with `+0i` when real (`-1+0i`, `0+0i`); `logabsdet` is real and prints
  `0`, `-inf`, `NaN`, or a decimal.
- **Singular input differs across devices and is not uniform even on Faer**:
  OpenBLAS raises `InvalidValue` (real and complex); Faer usually returns
  `(0, -inf)` for a rank-deficient matrix with a zero pivot but returns
  `(NaN, NaN)` for the all-zero matrix. CPU BLAS thus raises on singular input
  where NumPy's `slogdet` normally returns `(0, -inf)`; NumPy itself was not run
  in this campaign, so treat that as a divergence caution. `slogdet` panics on
  singular input on CPU BLAS.
- **Mutable inputs are accepted but never modified** on every device; Faer also
  has a mutable impl (unlike `det`, `inv`, `matrix_power`). Outputs are always
  fresh; no output aliasing.
- **`slogdet` does not share `det`'s exact OpenBLAS rounding for these
  examples**: on the tested triangular/diagonal stacks both Faer and OpenBLAS
  print the same exact `sign`/`logabsdet` strings, whereas `det` on OpenBLAS
  goes through `exp` and may round.
- **Order**: same matrix-axis rule as `det`; output has only the batch shape
  (for 2-D, `[]`), so there is no batch-axis placement question in the result;
  the input shape `[2,2,3]` is valid only under ColMajor.

## 3. `inv`

### 3.1 Forms exercised and source facts

- Call forms: `rt::linalg::inv(&a)`, `inv(a.view())`, `inv(owned)`;
  `inv(b.view_mut())`, `inv(parent.i_mut((.., ..2)))` on OpenBLAS;
  `inv(parent.i((.., ..2)))`; `inv_f(...)`.
- Implementations: Faer `faer_impl/inv.rs` (faer SVD inverse:
  `faer_a.svd()?.inverse()`); CPU BLAS `blas_impl/inv.rs` (`GETRF`/`GETRI`);
  CUDA/HIP `func_impl/inv.rs`.
- Accepted ownership kinds:
  - Faer: `&TensorAny`, `TensorView`, owned; **no `TensorMut`** (source impl
    list).
  - CPU BLAS: all four.
  - CUDA/HIP: all four (source).
- Result shape: same as input (`Tensor<T, Device, D>`); 2-D stays 2-D, a stack
  keeps its shape and order placement (RowMajor batch leading, ColMajor batch
  trailing).
- Tests: `doc_inv_basic_faer`, `doc_inv_rounding_devices`,
  `doc_inv_signed_zero_openblas`, `doc_inv_orders_faer`, `doc_inv_orders_openblas`,
  `doc_inv_ownership_openblas`, `doc_inv_singular_devices`, `doc_inv_refusals`.

### 3.2 Exact outputs asserted

| Input (device, order) | Printed inverse | Notes |
| --- | --- | --- |
| `[[1,1],[0,1]]` (Faer, RowMajor) | `[[ 1 -1]\n [ 0 1]]` | shape `[2, 2]`; exact; `a % inv == I`, `inv % a == I`, `inv(inv(a)) == a` all within `1e-12`; input untouched; view/fallible same; owned output pointer differs |
| `[[4]]` (Faer) | `[[ 0.25]]` | shape `[1, 1]` |
| `[[0,1],[-1,0]]` (Faer, orthogonal) | `[[ 0 -1]\n [ 1 0]]` | exact; `a % inv == I` |
| `[[2,1],[1,1]]` (Faer) | `[[ 1.0000000000000004 -1.0000000000000004]\n [ -1.0000000000000004 2.000000000000001]]` | allclose `1e-12` to exact `[[1,-1],[-1,2]]`; `a % inv == I` |
| `[[2,1],[1,1]]` (OpenBLAS) | `[[ 1 -1]\n [ -1 2]]` | exact; allclose `0.0` to exact inverse; invariant |
| `diag(2,4)` (OpenBLAS) | `[[ 0.5 -0]\n [ 0 0.25]]` | signed zero in the `(0,1)` entry |
| `diag(2,4)` (Faer) | `[[ 0.5 0]\n [ 0 0.25]]` | plain zero |
| RowMajor stack `[2,2,2]`, C data `[1,1,0,1, 2,0,0,2]` (Faer) | `[[[ 1 -1]\n  [ 0 1]]\n\n [[ 0.5 0]\n  [ 0 0.5]]]` | shape `[2, 2, 2]`; per-slice `s % inv_s == I` and matches 2-D `inv` |
| ColMajor stack `[2,2,2]`, F data `[1,0,1,1, 2,0,0,2]` (Faer) | `[[[ 1 0.5]\n  [ -1 0]]\n\n [[ 0 0]\n  [ 1 0.5]]]` | shape `[2, 2, 2]`; per-slice `s % inv_s == I` and matches 2-D `inv` |
| OpenBLAS stacks (RowMajor/ColMajor `[2,2,2]`) | numerical allclose to the same logical values | shapes `[2,2,2]`; per-slice invariants; signed zeros may appear in diagonal entries |
| 2-D RowMajor `[1,1,0,1]` and ColMajor F `[1,0,1,1]` (Faer) | both `[[ 1 -1]\n [ 0 1]]` | shape preserved |

Faer's SVD rounding for `[[2,1],[1,1]]` is deterministic and pinned; OpenBLAS's
exact integer inverse is also pinned. `inv` on `diag(2,4)` differs in signed
zero between devices.

### 3.3 Ownership facts

| Argument | Faer | OpenBLAS |
| --- | --- | --- |
| `&a` (read-only) | untouched; fresh output (`ptr != input.ptr`) | untouched; fresh output (`ptr != input.ptr`) |
| `a.view()` / immutable strided view | untouched; fresh output; strided view accepted | untouched; fresh output (`ptr != parent.ptr`) |
| mutable view (`b.view_mut()`) | **not accepted** (compile error) | in-order: inverted in place, returned view aliases input (`out.ptr == b.ptr`); off-order: work buffer written back, returned view aliases input (`out.ptr == input.ptr`); strided view with leading-dim gap: inverted in place (`out.ptr == parent.ptr`), padding untouched |
| owned `Tensor` | consumed; fresh output (`ptr != input.ptr`) | consumed; inverted in place and returned (`out.ptr == input.ptr`) |

OpenBLAS evidence: `doc_inv_ownership_openblas` covers read-only, view, in-order
mutable, F-order mutable, strided mutable (parent after =
`[[ 1 -1 9]\n [ 0 1 9]]`), immutable strided, and owned. Faer ownership is in
`doc_inv_basic_faer`.

### 3.4 Failure conditions

| Condition | Faer (`inv_f`) | OpenBLAS (`inv_f`) |
| --- | --- | --- |
| non-square 2×3 | `InvalidLayout`; `inv: the matrix must be square, got 2x3` | `InvalidLayout`; same prefix from auto impl |
| 1-D / 0-D | `InvalidLayout` (`expected at least 2 dimensions`) | `InvalidLayout` (`expected at least 2 dimensions`) |
| RowMajor `[2,2,3]` | `InvalidLayout` | `InvalidLayout` |
| singular `[[1,2],[2,4]]`, all-zero, `[[2,1],[0,0]]` | `Ok`: all entries non-finite; probe displays `[[ -inf inf]\n [ inf -inf]]`, `[[ NaN NaN]\n [ NaN NaN]]`, `[[ NaN -inf]\n [ NaN inf]]`; `inv` does not panic on singular input | `InvalidValue` (`GETRF (info = 1)` for zero, `info = 2` for the others) |
| Faer SVD failure | maps to `FaerError` (`Faer SvD error: ...`) per source; not exercised | n/a |

`inv` on Faer uses an SVD-based inverse, so a singular matrix can produce finite
huge values, `inf`, or `NaN`; the tests only assert that every entry is
non-finite for the three chosen singular matrices. Do not claim "`inv` always
errors on singular" or "`inv` returns `NaN`" uniformly for Faer.

### 3.5 Candidate visible examples (Faer; features `linalg` + `faer`)

**Primary** — exact inverse of a unitriangular matrix and the defining identity:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![1.0_f64, 1.0, 0.0, 1.0], [2, 2].c(), &device));
let inv = rt::linalg::inv(&a);
println!("{inv}");
// [[ 1 -1]
//  [ 0 1]]
println!("{:?}", inv.shape());
// [2, 2]
# let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
# assert!(rt::allclose(&(&a % &inv), &eye, Some(1e-12)));
# assert!(rt::allclose(&(&inv % &a), &eye, Some(1e-12)));
```

**Secondary (stack; RowMajor)** — the result keeps the input shape; batch leads:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let data = vec![1.0_f64, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0];
let a = rt::asarray((data, [2, 2, 2].c(), &device));
let invs = rt::linalg::inv(&a);
println!("{invs}");
// [[[ 1 -1]
//   [ 0 1]]
//
//  [[ 0.5 0]
//   [ 0 0.5]]]
println!("{:?}", invs.shape());
// [2, 2, 2]
```

**Tertiary (stack; ColMajor)** — the same two matrices stored as `[2, 2, 2]` in
F order; matrix axes lead and batch trails:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(ColMajor);
let data = vec![1.0_f64, 0.0, 1.0, 1.0, 2.0, 0.0, 0.0, 2.0];
let a = rt::asarray((data, [2, 2, 2].f(), &device));
let invs = rt::linalg::inv(&a);
println!("{invs}");
// [[[ 1 0.5]
//   [ -1 0]]
//
//  [[ 0 0]
//   [ 1 0.5]]]
println!("{:?}", invs.shape());
// [2, 2, 2]
```

An additional tested exact example is the orthogonal/rotation matrix:
`inv([[0,1],[-1,0]])` prints `[[ 0 -1]\n [ 1 0]]` and satisfies
`a % inv == I` (exact on Faer and OpenBLAS; `doc_inv_basic_faer`). The two stack
blocks above cover both order modes; a RowMajor 2-D example can also serve as
the RowMajor mode example if the anchor prefers a shorter pair.

### 3.6 Surprises / writing cautions for `inv`

- **Faer rounds**: `inv([[2,1],[1,1]])` prints
  `1.0000000000000004` / `-1.0000000000000004` / `2.000000000000001`; OpenBLAS
  prints exact `[[ 1 -1]\n [ -1 2]]`. Do not present an exact integer inverse as
  exact on Faer; use the unipotent or orthogonal (`[[0,1],[-1,0]]`) examples
  for exact display, or compare with `allclose`.
- **OpenBLAS signed zeros**: `inv(diag(2,4))` prints `[[ 0.5 -0]\n [ 0 0.25]]`
  on OpenBLAS and `[[ 0.5 0]\n [ 0 0.25]]` on Faer. Avoid diagonal/permutation
  inverses in exact-display examples; compare numerically instead.
- **Singular input**: CPU BLAS raises `InvalidValue`; Faer returns `Ok` with
  non-finite entries (`inf`/`NaN`) and does not panic. This is a real device
  contract difference.
- **Ownership**: CPU BLAS is in-place for mutable/owned inputs, including
  write-back of off-order mutable inputs and in-place handling of strided views
  with a gap; Faer has no mutable impl and always returns fresh storage.
  `inv` preserves the input dimension type `D`; a 2-D input gives a 2-D result.
- **Invariants**: `a % inv(a) == I` and `inv(a) % a == I` (use `allclose` with a
  tolerance; Faer's SVD rounding applies); `inv(inv(a))` matches `a` within
  `1e-12` for the tested unipotent matrix. `%` is matrix multiplication.

## 4. `matrix_power`

### 4.1 Forms exercised and source facts

- Call forms: `rt::linalg::matrix_power((&a, n))`, `matrix_power((a.view(), n))`,
  `matrix_power((owned, n))`; OpenBLAS mutable:
  `matrix_power((b.view_mut(), n))`, `matrix_power((parent.i_mut((.., ..2)), n))`;
  `matrix_power_f((..., n))` for refusals and singular negative powers.
- **Tuple form only** and **exponent `isize` only**: integer literals infer
  `isize`; a typed variable must be `isize` (`let n: isize = 10;`). A compile
  probe with `let n: i32 = 2; matrix_power((&a, n))` failed with E0277 (only
  `(Tr, isize)` impls exist); `usize`, `i64`, etc. likewise do not implement
  `MatrixPowerAPI`. There is no `matrix_power(a, n)` two-argument spelling, no
  options tuple beyond the exponent, and no builder.
- Implementations: Faer `faer_impl/matrix_power.rs` (n=0 identity; n<0 faer
  `inv` then exponentiation by squaring; n=2/3 special-cased);
  CPU BLAS `blas_impl/matrix_power.rs`; CUDA/HIP `func_impl/matrix_power.rs`.
  The BLAS/CUDA module docs state: n=0 identity, n<0 inverts once then raises
  `|n|`, and a singular base with n<0 errors (`InvalidValue` from GETRF) on CPU
  BLAS, while Faer returns `inf`/`NaN` entries.
- Accepted ownership kinds:
  - Faer: `&TensorAny`, `TensorView`, owned; **no `TensorMut`** (compile-time;
    source).
  - CPU BLAS: all four; same for CUDA/HIP (source).
- Result shape: same as input (`Tensor<T, Device, D>`); batch-axis placement
  preserved.
- Tests: `doc_matrix_power_basic_faer`, `doc_matrix_power_large_exponent_faer`,
  `doc_matrix_power_negative_openblas`, `doc_matrix_power_orders_faer`,
  `doc_matrix_power_orders_openblas`, `doc_matrix_power_ownership_faer`,
  `doc_matrix_power_ownership_openblas`, `doc_matrix_power_singular_devices`,
  `doc_matrix_power_complex_faer`, `doc_matrix_power_refusals`.

### 4.2 Exact outputs asserted

| Input (device, order) | Exponent and output | Notes |
| --- | --- | --- |
| `[[1,1],[0,1]]` (Faer, RowMajor) | `n=0`: `[[ 1 0]\n [ 0 1]]`; `n=10`: `[[ 1 10]\n [ 0 1]]`; `n=-2`: `[[ 1 -2]\n [ 0 1]]` | shape `[2, 2]` |
| `[[1,1],[0,1]]` (Faer) loop | every `n` in `[-10,-5,-3,-2,-1,0,1,2,3,4,5,10]` matches `[[1,n],[0,1]]` within `1e-12` | n>=0 checked against repeated product; n<0 checked by product with positive power == I |
| `[[1,1],[0,1]]` (OpenBLAS) | n=10 in-place/owned: `[[ 1 10]\n [ 0 1]]`; n=2: `[[ 1 2]\n [ 0 1]]`; n=-2: `[[ 1 -2]\n [ 0 1]]` | exact; owned/mutable aliasing checks |
| `[[1,1],[1,2]]` Fibonacci (Faer) | n=0..5,10: `[[ 1 0]\n [ 0 1]]`, `[[ 1 1]\n [ 1 2]]`, `[[ 2 3]\n [ 3 5]]`, `[[ 5 8]\n [ 8 13]]`, `[[ 13 21]\n [ 21 34]]`, `[[ 34 55]\n [ 55 89]]`, `[[ 4181 6765]\n [ 6765 10946]]` | n=10 printed/asserted exact; all match repeated product within `1e-12` |
| `[[1,1],[1,2]]` Fibonacci (Faer) | n=-1: `[[ 2.000000000000001 -1.0000000000000007]\n [ -1.0000000000000007 1.0000000000000002]]` (allclose `[[2,-1],[-1,1]]`); n=-2: `[[ 5.000000000000005 -3.000000000000003]\n [ -3.000000000000003 2.0000000000000018]]` (allclose `[[5,-3],[-3,2]]`) | probe displays; tests assert `allclose` at `1e-11`, `p_neg2 % p2 == I`, and that the display is **not** exact `[[ 5 -3]\n [ -3 2]]` |
| `[[1,1],[1,2]]` Fibonacci (OpenBLAS) | n=-1: `[[ 2 -1]\n [ -1 1]]`; n=-2: `[[ 5 -3]\n [ -3 2]]` | exact; differs from Faer's rounding |
| `diag(2,4)` (Faer) | n=-1: `[[ 0.5 0]\n [ 0 0.25]]` | exact |
| `diag(2,4)` (OpenBLAS) | n=-1: `[[ 0.5 -0]\n [ 0 0.25]]` | signed zero; numeric allclose to expected |
| RowMajor stack `[2,2,2]`, C data `[1,1,0,1, 2,0,0,2]` (Faer) | n=2: `[[[ 1 2]\n  [ 0 1]]\n\n [[ 4 0]\n  [ 0 4]]]`; n=0: `[[[ 1 0]\n  [ 0 1]]\n\n [[ 1 0]\n  [ 0 1]]]`; n=-1: `[[[ 1 -1]\n  [ 0 1]]\n\n [[ 0.5 0]\n  [ 0 0.5]]]` | shape `[2,2,2]`; per-slice matches 2-D `matrix_power` and inverse products |
| ColMajor stack `[2,2,2]`, F data `[1,0,1,1, 2,0,0,2]` (Faer) | n=2: `[[[ 1 4]\n  [ 2 0]]\n\n [[ 0 0]\n  [ 1 4]]]`; n=0: `[[[ 1 1]\n  [ 0 0]]\n\n [[ 0 0]\n  [ 1 1]]]`; n=-1: `[[[ 1 0.5]\n  [ -1 0]]\n\n [[ 0 0]\n  [ 1 0.5]]]` | shape `[2,2,2]`; per-slice invariants |
| OpenBLAS RowMajor/ColMajor stacks | numerical allclose to the same logical n=2/n=0/n=-1 values; shapes `[2,2,2]` | per-slice invariants and products |
| singular `[[1,2],[2,4]]` (both devices) | n=0: `[[ 1 0]\n [ 0 1]]`; n=1: base; n=2: `[[ 5 10]\n [ 10 20]]` | exact on both devices |
| complex `diag(i,2)` (Faer) | n=2: `[[ -1+0i 0+0i]\n [ 0+0i 4+0i]]` | shape `[2,2]`; equals `a % a`; complex positive exponent |

Faer's Fibonacci negative displays are probe-observed values above; the test
only requires `allclose` and asserts the display differs from the exact integer
form. Do not paste Faer's negative Fibonacci display as an exact example.

### 4.3 Ownership facts

| Argument | Faer | OpenBLAS |
| --- | --- | --- |
| `&a` / `a.view()` / immutable strided view | untouched; fresh output (`ptr != input.ptr`) | untouched; fresh output (`ptr != input.ptr`) |
| mutable view (`b.view_mut()`) | **not accepted** (compile error) | in-order: raised in place (`out.ptr == b.ptr`); n=10 and n=-2 tested; after drop `b` equals the power. Off-order: work buffer written back (`out.ptr == input.ptr`); before `[[1,1],[0,1]]`, after n=2 `[[1,2],[0,1]]`. Strided view with gap: raised in place (`out.ptr == parent.ptr`), parent after `[[ 1 2 9]\n [ 0 1 9]]`, padding untouched |
| owned `Tensor` | consumed; fresh output for every tested exponent n=0,1,2,-2 (`ptr != input.ptr`); n=1 returns a copy, not the input | consumed; raised in place and returned with **same storage** (`out.ptr == input.ptr`) for n=0,1,2,-2; n=0 writes identity into the input, n=1 returns it unchanged |
| Faer mutable | no impl; source and compile probe | — |

OpenBLAS evidence: `doc_matrix_power_ownership_openblas`; Faer:
`doc_matrix_power_ownership_faer`. The owned n=1 OpenBLAS case was added to the
loop and asserts same-storage + exact display `[[ 1 1]\n [ 0 1]]`.

### 4.4 Failure conditions

| Condition | Faer (`matrix_power_f`) | OpenBLAS (`matrix_power_f`) |
| --- | --- | --- |
| non-square 2×3, n=0 and n=2 | `InvalidLayout`; `matrix_power: the matrix must be square, got 2x3` | `InvalidLayout`; same prefix from auto impl |
| RowMajor `[2,2,3]`, n=2 | `InvalidLayout` | `InvalidLayout` |
| 1-D / 0-D | `InvalidLayout` (`expected at least 2 dimensions`) | `InvalidLayout` (`expected at least 2 dimensions`) |
| singular `[[1,2],[2,4]]`, n >= 0 | works: n=0 identity, n=1 base, n=2 `[[5,10],[10,20]]` | works: same |
| singular `[[1,2],[2,4]]`, n=-1, n=-2 | `Ok` with non-finite entries; probe displays `[[ -inf inf]\n [ inf -inf]]` (n=-1) and `[[ inf -inf]\n [ -inf inf]]` (n=-2) | `Err(InvalidValue)` (`Lapack GETRF (info = 2)`) |
| non-`isize` exponent | compile-time E0277 (not a runtime `RSTSRError`) | same |

Note validation happens before n=0: a non-square input with n=0 is still an
`InvalidLayout` error. For a singular base with n<0 on CPU BLAS, the module doc
of `blas_impl/matrix_power.rs` states the error leaves an in-place input
**unspecified** (earlier slices already inverted, singular slice holds LU
factors; a work-buffer input is not written back); our tests do not assert that
partial state.

### 4.5 Candidate visible examples (Faer; features `linalg` + `faer`)

**Primary** — n=0 identity, n=10 by exponentiation, n=-2 via the inverse, and
the exponent variable is `isize`:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![1.0_f64, 1.0, 0.0, 1.0], [2, 2].c(), &device));
let identity = rt::linalg::matrix_power((&a, 0));
println!("{identity}");
// [[ 1 0]
//  [ 0 1]]
let n: isize = 10;
let p10 = rt::linalg::matrix_power((&a, n));
println!("{p10}");
// [[ 1 10]
//  [ 0 1]]
let p_neg2 = rt::linalg::matrix_power((&a, -2));
println!("{p_neg2}");
// [[ 1 -2]
//  [ 0 1]]
# let p2 = rt::linalg::matrix_power((&a, 2));
# let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
# assert!(rt::allclose(&(&p_neg2 % &p2), &eye, Some(1e-12)));
```

**Secondary** — a large exponent on a non-diagonal matrix; the result matches a
repeated product:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let fib = rt::asarray((vec![1.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
let p10 = rt::linalg::matrix_power((&fib, 10));
println!("{p10}");
// [[ 4181 6765]
//  [ 6765 10946]]
# let mut repeated = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
# for _ in 0..10 {
#     repeated = &repeated % &fib;
# }
# assert!(rt::allclose(&p10, &repeated, Some(1e-12)));
```

**Tertiary (stack; ColMajor)** — matrix axes are leading; batch trails; result
keeps shape `[2,2,2]`:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(ColMajor);
let data = vec![1.0_f64, 0.0, 1.0, 1.0, 2.0, 0.0, 0.0, 2.0];
let a = rt::asarray((data, [2, 2, 2].f(), &device));
let p2 = rt::linalg::matrix_power((&a, 2));
println!("{p2}");
// [[[ 1 4]
//   [ 2 0]]
//
//  [[ 0 0]
//   [ 1 4]]]
println!("{:?}", p2.shape());
// [2, 2, 2]
# assert_eq!(format!("{p2}"), "[[[ 1 4]\n  [ 2 0]]\n\n [[ 0 0]\n  [ 1 4]]]");
```

### 4.6 Surprises / writing cautions for `matrix_power`

- **Exponent is `isize` only, and the call takes a tuple**: write
  `matrix_power((a, n))`; literal `10` infers `isize`, but a variable declared
  without an annotation defaults to `i32` and fails to compile — use
  `let n: isize = 10;`. There is no separate two-argument form.
- **n=0 identity** holds even for a singular base on both devices; validation
  (square, `ndim >= 2`) still runs first, so a non-square input with n=0 errors.
- **Negative exponents split devices on singular bases**: Faer returns `Ok`
  with non-finite entries; OpenBLAS raises `InvalidValue` from GETRF. Positive
  powers of singular matrices work on both.
- **Faer negative powers may round**: for the Fibonacci matrix, Faer prints
  `5.000000000000005` etc. for n=-2 while OpenBLAS prints exact
  `[[ 5 -3]\n [ -3 2]]`; unipotent, diagonal, and many integer matrices are
  exact on Faer too. Do not claim that negative powers are always exact or
  always rounded; avoid displaying Faer negative powers of non-diagonal
  matrices as exact examples.
- **Signed zero on OpenBLAS**: `diag(2,4)` to n=-1 prints
  `[[ 0.5 -0]\n [ 0 0.25]]` on OpenBLAS and `[[ 0.5 0]\n [ 0 0.25]]` on Faer;
  compare numerically or use unipotent examples for exact display.
- **Ownership aliasing differs by device**: Faer has no mutable impl and always
  allocates; OpenBLAS mutable and owned inputs are raised in place and the
  returned tensor aliases the input storage. For OpenBLAS owned n=0, the input
  storage is overwritten by the identity and returned; n=1 returns the same
  storage unchanged. Faer owned n=1 returns a fresh copy.
- **Off-order mutable writeback**: like `inv` (and unlike `det`), OpenBLAS
  `matrix_power` writes back an off-order mutable input via a work buffer.
- **Complex**: positive complex powers work on Faer (`diag(i,2)^2` prints
  `[[ -1+0i 0+0i]\n [ 0+0i 4+0i]]`); complex negative powers and complex
  OpenBLAS powers were not exercised. Complex display always includes `+0i`.

## 5. Cross-family notes for the docstrings

### 5.1 Singular-input matrix for conservative prose

| Family | Faer | CPU BLAS (`DeviceOpenBLAS` tested) | CUDA/HIP (source only) |
| --- | --- | --- | --- |
| `det` | `Ok`; `-0` / `0` / `NaN` / near-zero depending on matrix | `Err(InvalidValue)` (GETRF info=1/2) | default: failed slice NaN-filled + stream poison, no error; opt-in `linalg_check_info`: `InvalidValue` (module doc) |
| `slogdet` | `Ok`; usually `(0, -inf)`; all-zero matrix `(NaN, NaN)` | `Err(InvalidValue)` (real and complex) | default: NaN-fill + poison; opt-in `linalg_check_info`: `InvalidValue` (module doc) |
| `inv` | `Ok`; non-finite entries (`inf`/`NaN`) | `Err(InvalidValue)` | source uses the same `?getrf`/`?getri` path under `with_slice_index`; module doc does not explicitly state the singular policy — write conservatively and verify before promising a CUDA-specific rule |
| `matrix_power` n<0 | `Ok`; non-finite entries | `Err(InvalidValue)` (GETRF behind `inv`) | default: NaN-fill + poison, no error; opt-in `linalg_check_info`: `InvalidValue`; raising path leaves in-place input unspecified (module doc) |
| `matrix_power` n>=0 | works | works | not run; likely works (identity/matmul path) |

Practical rule for the L1 prose: do not promise a cross-device singular
contract. State the CPU-BLAS `InvalidValue` behavior (the panic anchor can
panic on singular input), the Faer non-error/non-finite behavior, and the
CUDA/HIP failure policy where source documents it. For `inv` CUDA/HIP, source
does not state the singular policy explicitly; avoid adding a guarantee beyond
what is documented.

### 5.2 Error variants and messages

- Shape refusals always surface as `InvalidLayout`: non-square matrix axes,
  input with fewer than two dimensions (0-D and 1-D tested), and a 3-D shape
  whose matrix axes are non-square under the device order (e.g. RowMajor
  `[2,2,3]`). The exact message text and source location differ by family and
  device (Faer messages say `det: the matrix must be square, got 2x3`; CPU-BLAS
  auto impls use the same family prefix; OpenBLAS `slogdet` reports `linalg:
  expected square matrices, got 2x3` from the shared `ref_impl_blas` layer).
  Document the variant, not the full message with source path.
- Singular-matrix refusals on CPU BLAS surface as `InvalidValue` with a LAPACK
  `GETRF` info message; observed `info = 1` for the all-zero matrix and
  `info = 2` for the rank-deficient examples. Both `det` and `slogdet` and
  `inv` and negative `matrix_power` use this same path.
- `matrix_power` exponent type errors are **compile-time** trait-bound errors
  (E0277), not `RSTSRError`.
- Faer `inv` maps an SVD failure to `FaerError`; this was not exercised. Faer
  `det`/`slogdet` have no non-layout error path in the tested inputs.

### 5.3 Order-semantics wording that matched the tests

- The two matrix axes are the **last two** axes under `RowMajor` and the
  **first two** under `ColMajor`; all remaining axes are the batch, in place.
- `det`/`slogdet`: a 2-D input returns 0-d tensor(s) (shape `[]`); a stack
  returns the batch shape (`[2]`, `[3]`, ...). The output has no matrix axes, so
  only the batch shape matters.
- `inv`/`matrix_power`: the result has the **same shape** as the input; batch
  axes keep their positions (RowMajor: `[..., M, M]`; ColMajor: `[M, M, ...]`).
- The same shape can be valid under one order and non-square under the other:
  shape `[2,2,3]` with F-order data is three 2×2 matrices under ColMajor but a
  2×3 matrix under RowMajor (`InvalidLayout`). Examples should include `.c()`
  for RowMajor data and `.f()` for ColMajor data.

### 5.4 Candidate-example validation and style

- All visible `println!` output comments in §1.5, §2.5, §3.5, §4.5 are the exact
  strings asserted by the corresponding tests; they were mechanically checked
  against the asserted `Display` strings. The hidden lines follow the
  `eigh.md`/`eigvalsh.md` pattern (`# use rstsr::prelude::*;`, hidden device
  setup, hidden asserts). The hidden asserts in the blocks use only constructs
  already exercised in the draft tests.
- Candidate blocks are code only. When moving one into an anchor, precede it
  with prose that names the concrete device and required features (for example
  "On a row-major `DeviceFaer` ..."), as `eigh.md` does; the hidden setup stays
  hidden. The blocks use `DeviceFaer`, so they require facade feature `linalg`
  and this crate's `faer` feature.
- For a 3-D `Display`, the output contains a blank line; represent it with a
  bare `//` comment line (as in the `inv`/`matrix_power` stack blocks above).
- Complex examples use `num::Complex` (hidden `# use num::Complex;`); `num` is
  a direct dependency of `rstsr-linalg-traits` (so the doctest resolves it),
  but downstream facade users need `num` (or a re-exporting dependency) to
  construct complex inputs. The `ci = Complex::<f64>::new` alias makes the
  element type explicit.
- These are matrix families, so every anchor needs the core §4 / linalg-profile
  §6 warning div with the matrix-axis/batch consequences and an
  `order_semantics` link; do not use the order-independent one-liner. The
  blocks provide per-order material as follows: `det` RowMajor primary + RowMajor
  stack and ColMajor stack; `slogdet` RowMajor primary + complex and ColMajor
  stack (RowMajor stack exact values are in §2.2); `inv` RowMajor primary +
  RowMajor stack and ColMajor stack; `matrix_power` RowMajor primary + Fibonacci
  and ColMajor stack (RowMajor stack exact values are in §4.2). If a stacked
  example is wanted for both modes on `slogdet`/`matrix_power`, paste the
  RowMajor stack from the inventory into `# Elaborated examples` (it is tested).
- OpenBLAS-only visible examples are not proposed: OpenBLAS `det` rounds and
  OpenBLAS diagonal inverses show `-0`; either would make poor exact-output
  teaching examples. CPU-BLAS ownership/error behavior belongs in prose/tables,
  not in a `Display` example.
- Every candidate output is covered by a listed test; the exact displays used by
  the tests can be cross-checked in the test files directly.
- **Doctests were not run by this worker** because the four doc pages are not
  yet authored. Every visible operation and displayed output above corresponds
  to a compiled and printed test; the blocks themselves still need the writer's
  linalg doctest run (`RUST_BACKTRACE=1 RSTSR_DEV=1 cargo test -p
  rstsr-linalg-traits --doc --release --features faer -- --test-threads=1`)
  before the family is marked done.
- `SLogDetResult` currently has no doc comment in `traits_def.rs` (it is a bare
  struct at the time of writing). Result-type policy requires the writer to
  document its fields (`sign`, `logabsdet`: meaning, shape, dtype, ownership),
  the batch/order rule, and both tuple conversions. The two `From` impls are
  infallible generic conversions (`From<(S, L)>` and `From<SLogDetResult<S, L>>
  for (S, L)`) with no panic conditions; the draft tests round-trip both
  directions.

### 5.5 Device-support inventory for authored prose

These are source facts for the `# Device support` section; only Faer and
OpenBLAS were run.

- Every form needs the facade feature `linalg` and the feature of the device in
  use. The candidate examples target the `faer` feature, which is the tier-1
  tested device for this crate's doctests.
- `DeviceFaer`: `det`, `inv`, `matrix_power` implement the read-only/view/owned
  argument kinds (no mutable); `slogdet` additionally accepts a mutable view
  (without modifying it). No forms beyond `matrix_power`'s `(a, n)` tuple exist.
- CPU BLAS devices (`DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`,
  `DeviceAccelerate`, `DeviceKML`): all four families implement every form and
  accept read-only, view, mutable, and owned inputs (source; only OpenBLAS
  run). Their generated `linalg_auto_impl` files share the same logic.
- `DeviceCuda` and `DeviceHip`: all four families implement every form and
  accept read-only, view, mutable, and owned inputs (source; not run; HIP's
  `linalg` directory is symlinked to the CUDA one).
- `DeviceCpuSerial`: implements none of the four families.
- Do not enumerate per-device Rust argument kinds as semantic overloads; the
  semantic forms are `det(a)`, `slogdet(a)`, `inv(a)`, and
  `matrix_power((a, n))`. Ownership and mutation differences belong in
  `# Parameters`/`# Returns` and the tables above, and the CPU-BLAS/CUDA/HIP
  singular-policy differences belong in `# Panics`/`# Device support`.
- Counterparts for `# Notes of API accordance`: NumPy
  `numpy.linalg.{det, slogdet, inv, matrix_power}` and Array API
  `linalg.{det, slogdet, inv, matrix_power}` (`matrix_power` is in the
  linear-algebra extension). NumPy itself was not run here. The RSTSR
  differences visible in these tests and worth stating inline are: 0-d tensor
  results for `det`/`slogdet` (NumPy returns scalars; Array API returns 0-d
  arrays), dual RowMajor/ColMajor order, mutable/owned input forms,
  `SLogDetResult` with tuple conversions instead of a bare tuple, the
  `isize`-only exponent of `matrix_power`, and the device-dependent singular
  behavior in §5.1.

## 6. Not exercised / open items

- CUDA/HIP runtime behavior: not runnable here. Source inspected:
  `crates-device/rstsr-cuda/src/linalg/func_impl/{det,slogdet,inv,matrix_power}.rs`;
  `crates-device/rstsr-hip/src/linalg` is a symlink to the CUDA `linalg`
  directory, so the same code serves both. Ownership rules and default orders
  mirror the CPU-BLAS shapes; singular policy is documented for `det`,
  `slogdet`, and `matrix_power`, but not explicitly for `inv` (see §5.1).
- Other CPU BLAS devices (`DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`,
  `DeviceAccelerate`, `DeviceKML`) share the generated `linalg_auto_impl` code
  with OpenBLAS; only OpenBLAS was run. The device-support wording can list them
  together, but evidence here is OpenBLAS-only.
- Dtypes: `f64` and `Complex<f64>` tested where listed; `f32`, `Complex<f32>`
  and integer inputs were not run. Source bounds require floating/complex
  scalar types (Faer `ComplexField`; CPU BLAS `BlasFloat`; CUDA/HIP
  `CudaBlasFloat`).
- Complex `inv`, complex negative `matrix_power`, and complex `det` singular on
  OpenBLAS were not exercised.
- 0×0 empty matrices, transposed views (only strided views with a
  leading-dimension gap were tested), `isize::MIN`, very large exponents,
  non-convergence errors, and the partial-error state after a singular negative
  `matrix_power` on a mutable/owned stack were not tested. The BLAS/CUDA module
  docs explicitly state that the last error leaves an in-place input
  unspecified; do not assert a particular post-error content in docs.
- Faer `inv` SVD error mapping (`FaerError`) was read from source but not
  triggered.

## 7. Files and verification

- `rstsr/rstsr-linalg-traits/tests/doc_draft/det.rs` — 8 tests; 357 lines.
- `rstsr/rstsr-linalg-traits/tests/doc_draft/slogdet.rs` — 7 tests; 433 lines.
- `rstsr/rstsr-linalg-traits/tests/doc_draft/inv.rs` — 8 tests; 391 lines.
- `rstsr/rstsr-linalg-traits/tests/doc_draft/matrix_power.rs` — 10 tests; 531 lines.
- `rstsr/rstsr-linalg-traits/tests/tmp_l1b.rs` wires the four modules; it was
  not modified by this worker.
- Verification command (reproducible):
  ```console
  cd /home/a/rstsr_pack/rstsr && RSTSR_DEV=1 RUST_BACKTRACE=1 \
    cargo test -p rstsr-linalg-traits --test tmp_l1b --release --features faer \
    -- --test-threads=1 --nocapture
  ```
  Observed: `33 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out`; no
  compiler warnings from the four test modules.
- No `src/`, `Cargo.toml`, or sibling `doc_draft` files were modified; no git
  write commands were run. Only the four test files and this report were
  written by this worker.
- Repository paths in this report are for the writer's verification only;
  authored docstrings must state behavior inline without repository-local
  links or paths (core policy §7, linalg profile §9).

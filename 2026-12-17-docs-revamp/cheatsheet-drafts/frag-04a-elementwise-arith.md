# Fragment 04a: Elementwise arithmetic, promotion, comparison, selection (group 4, 39 rows)

Draft fragment for the NumPy/SciPy cheatsheet revamp. Covers subgroups 4.1, 4.2, and 4.4 to 4.8; subgroup 4.3 (unary math) is in
`frag-04b-unary.md`. Columns follow the outline: `NumPy/SciPy | RSTSR | Status | Ref`. `Ref` is internal only and must be stripped
before publication. Status is optional and stays blank when no caveat is needed. Spot checks were read against `rstsr` at `7e88c4fc`;
no RSTSR build or test was run.

## 4.1 Arithmetic (9)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a + b`, `a - b`, `a * b`, `a / b` | `&a + &b`, `&a - &b`, `&a * &b`, `&a / &b`<br/>`a + &b` (consumes `a`) | different: operands must share a dtype (native Rust `Op`); an owned operand may reuse its buffer | core 3.4 / BC-14; src: `op_binary_arithmetic.rs` |
| `np.add(a, b)`, `np.subtract`, `np.multiply`, `np.divide` | `rt::add(&a, &b)`, `rt::sub(&a, &b)`, `rt::mul(&a, &b)`, `rt::div(&a, &b)` | different: free functions with `_f` twins; `a.add(&b)` resolves through `core::ops::Add` | core 3.4 / BC-14; src: `op_binary_arithmetic.rs` |
| `np.add(a, b, out=c)` | `rt::add_with_output(&a, &b, &mut c)` | different: free function only; the output must not be a broadcast layout | core 3.4 / BC-14; src: `op_binary_arithmetic.rs` |
| `a + 1` | `&a + 1`, `a * 2.0` | different: the scalar is converted into the tensor dtype (`T: From<S>`) and the result keeps that dtype; no weak-scalar promotion | core 3.4 / BC-14; src: `op_binary_arithmetic.rs` |
| `a ** b`, `np.power(a, b)` | `rt::pow(&a, &b)`, `a.pow(&b)` | different: no `**` operator; promotes mixed dtypes; an integer base with a negative integer exponent errors | core 3.4 / BC-15; src: `op_binary_common.rs`, `test_arithmetic.rs` |
| `np.floor_divide(a, b)`, `a // b` | `rt::floor_divide(&a, &b)`, `a.floor_divide(&b)` | different: no `//` operator; floored like NumPy and promotes mixed dtypes; integer `/` truncates toward zero | core 3.4 / BC-14; src: `op_ternary_common.rs`, `test_arithmetic.rs` |
| `np.remainder(a, b)`, `np.mod(a, b)` | `rt::rem(&a, &b)` | different: `%` is matmul and `%=` is elementwise remainder<br/>borrowed float form is floored like NumPy, integer form keeps Rust `%`<br/>CPU consuming and in-place float routes keep Rust `%` | core 3.4 / BC-14; src: `op_binary_arithmetic.rs`, `op_binary_assign.rs`, `op_ternary_arithmetic.rs`, `matmul.rs` |
| `a += b`, `a %= b` | `c += &b`, `c %= &b`<br/>`rt::add_assign(&mut c, &b)`, `rt::rem_assign(&mut c, &b)`<br/>`a.i_mut(2..).add_assign(&b)` | different: assignment through a view; the destination must not be a broadcast layout | core 3.4 / BC-14; src: `op_binary_assign.rs` |
| `np.divmod`, `np.modf`, `np.frexp`, `np.ldexp` | (none) | not available: nearest `floor_divide` + `rem`, `floor` / `trunc` + subtraction | core 3.4 |

Device coverage: some/mixed. Remainder routes and integer zero / `MIN % -1` handling differ between CPU and CUDA/HIP; details in API docs.

Links: rustdoc for the `rt::add` / `rt::sub` / `rt::mul` / `rt::div` / `rt::rem` / `rt::pow` / `rt::floor_divide` families with their `_f`, `_with_output`, and `_assign` variants; the `%`-is-matmul note in `rt::matmul`.

## 4.2 Mixed-dtype promotion (3)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.add(a, b)` with mixed dtypes | `rt::ext_add(&a, &b)`, `rt::ext_sub(&a, &b)`, `rt::ext_mul(&a, &b)`, `rt::ext_div(&a, &b)` | different: explicit promotion to the common dtype, non-idiomatic in Rust | core 3.4 / BC-23; src: `op_binary_common.rs` |
| `np.bitwise_and(a, b)` with mixed dtypes | `rt::ext_bitand(&a, &b)`, `rt::ext_bitor(&a, &b)`, `rt::ext_bitxor(&a, &b)`, `rt::ext_shl(&a, &b)`, `rt::ext_shr(&a, &b)` | different: `ext_shl` / `ext_shr` follow array-API bit-width rules, not Rust shift masking | core 3.4 / BC-23; src: `op_binary_common.rs` |
| unsigned negation | `rt::ext_neg(&a)`, `a.ext_neg()` | different: wraps modulo 2^N | core 3.4 / BC-23; src: `test_arithmetic.rs` |

Device note: omit.

Links: rustdoc for the `ext_add`, `ext_sub`, `ext_mul`, `ext_div`, `ext_bitand`, `ext_bitor`, `ext_bitxor`, `ext_shl`, `ext_shr`, and `ext_neg` families; dtype promotion rules in API docs.

## 4.4 Comparison and logical (8)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a > b` | `a.greater(&b)`, `a.gt(&b)`, `a.greater(2)` | different: no `PartialOrd` on tensors; returns `Tensor<bool>` and promotes mixed dtypes | core 3.4 / BC-15; src: `op_binary_common.rs` |
| `a >= b` | `a.greater_equal(&b)`, `a.ge(&b)` | different: same as `greater` | core 3.4; src: `op_binary_common.rs` |
| `a < b` | `a.less(&b)`, `a.lt(&b)` | different: same as `greater` | core 3.4; src: `op_binary_common.rs` |
| `a <= b` | `a.less_equal(&b)`, `a.le(&b)` | different: same as `greater` | core 3.4; src: `op_binary_common.rs` |
| `a == b` | `a.equal(&b)`, `a.eq(&b)` | different: `a == b` does not compile (no `PartialEq` on tensors) | core 3.4 / BC-15; src: `op_binary_common.rs` |
| `a != b` | `a.not_equal(&b)`, `a.ne(&b)` | different: same as `equal` | core 3.4; src: `op_binary_common.rs` |
| `np.logical_and`, `np.logical_or`, `np.logical_xor`, `np.logical_not` | `&a & &b`, `&a \| &b`, `&a ^ &b`, `!a` on `Tensor<bool>` | different: bitwise operators and `rt::not` serve the logical ops; no `logical_*` names | core 3.4; src: `op_binary_arithmetic.rs`, `op_unary_arithmetic.rs` |
| `np.array_equal(a, b)`, `np.array_equiv(a, b)` | (none) | not available: compare `to_vec()`, or `allclose` with zero tolerances | core 3.4 / BC-18 |

Aliases fold into the rows above: `greater_than`, `greater_equal_to`, `less_than`, `less_equal_to`, `equal_than`, `not_equal_to`; every name has an `_f` twin.

Device note: omit.

Links: rustdoc for `rt::greater`, `rt::greater_equal`, `rt::less`, `rt::less_equal`, `rt::equal`, `rt::not_equal` and their aliases; `Tensor<bool>` results and promotion in API docs.

## 4.5 Selection (5)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.where(c, x, y)` | `c.r#where(&x, &y)`, `rt::r#where(&c, &x, &y)` | different: raw identifier; the condition must be `Tensor<bool>`; scalar `x` / `y` are allowed and promote | core 3.4 / BC-15; src: `op_where.rs` |
| `np.where(c)` (indices) | `a.nonzero()`, `rt::nonzero(&a)` | different: one-argument form absent; returns `Vec` of `usize` index tensors, one per axis | core 3.4; src: `nonzero.rs` |
| `np.clip(a, lo, hi)` | `a.clip((lo, hi))`, `rt::clip(&a, (lo, hi))` | different: `(lo, hi)` tuple with `None` for an absent bound; out-of-place only | core 3.4 / BC-15; src: `op_clip.rs` |
| `np.maximum(a, b)` | `a.maximum(&b)`, `rt::maximum(&a, &b)` | different: elementwise and NaN-propagating; promotes mixed dtypes | core 3.4; src: `op_ternary_common.rs` |
| `np.minimum(a, b)` | `a.minimum(&b)`, `rt::minimum(&a, &b)` | different: elementwise and NaN-propagating; promotes mixed dtypes | core 3.4; src: `op_ternary_common.rs` |

Device note: omit.

Links: rustdoc for `rt::r#where`, `rt::nonzero`, `rt::clip`, `rt::maximum`, `rt::minimum`.

## 4.6 Bitwise and shifts (5)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.bitwise_and(a, b)` | `&a & &b`, `rt::bitand(&a, &b)` | | core 3.4; src: `op_binary_arithmetic.rs` |
| `np.bitwise_or(a, b)` | `&a \| &b`, `rt::bitor(&a, &b)` | | core 3.4; src: `op_binary_arithmetic.rs` |
| `np.bitwise_xor(a, b)` | `&a ^ &b`, `rt::bitxor(&a, &b)` | | core 3.4; src: `op_binary_arithmetic.rs` |
| `np.left_shift(a, b)` | `&a << &b`, `rt::shl(&a, &b)` | different: Rust shift semantics on CPU | core 3.4; src: `op_binary_arithmetic.rs` |
| `np.right_shift(a, b)` | `&a >> &b`, `rt::shr(&a, &b)` | different: Rust shift semantics on CPU | core 3.4; src: `op_binary_arithmetic.rs` |

Device coverage: some/mixed. Shift counts beyond the bit width and mixed-width operands behave differently on CPU and CUDA/HIP; details in API docs.

Links: rustdoc for `rt::bitand`, `rt::bitor`, `rt::bitxor`, `rt::shl`, `rt::shr` and the `ext_*` counterparts.

## 4.7 Two-argument math (5)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.hypot(a, b)` | `rt::hypot(&a, &b)`, `a.hypot(&b)` | | core 3.4; src: `op_binary_common.rs` |
| `np.arctan2(a, b)` | `rt::atan2(&a, &b)`, `a.atan2(&b)` | | core 3.4; src: `op_binary_common.rs` |
| `np.copysign(a, b)` | `rt::copysign(&a, &b)`, `a.copysign(&b)` | | core 3.4; src: `op_binary_common.rs` |
| `np.nextafter(a, b)` | `rt::nextafter(&a, &b)` | different: free function only, `TensorNextAfterAPI` is not in the prelude | core 3.4; src: `op_binary_common.rs`, `prelude.rs` |
| `np.logaddexp(a, b)` | `rt::log_add_exp(&a, &b)`, `a.log_add_exp(&b)` | different: name | core 3.4; src: `op_binary_common.rs` |

Device coverage: some/mixed. Mixed-dtype promotion is not uniform across this subgroup (`log_add_exp` promotes on CPU and is same-dtype on CUDA/HIP); details in API docs.

Links: rustdoc for `rt::hypot`, `rt::atan2`, `rt::copysign`, `rt::nextafter`, `rt::log_add_exp`.

## 4.8 Missing elementwise (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.exp2`, `np.cbrt`, `np.deg2rad`, `np.rad2deg`, `np.fix`, `np.gcd`, `np.lcm`, `np.heaviside`, `np.sinc`, `np.i0`, `np.spacing`, `np.angle`, `np.bitwise_count` | (none) | not available: nearest `pow`, `sqrt`, arithmetic, `is_nan` + `r#where` | core 3.4 |
| `np.nan_to_num(a)` | (none) | not available: nearest `is_nan` + `r#where` + `clip` | core 3.4 |
| `np.fmax(a, b)`, `np.fmin(a, b)` | (none) | not available: nearest `maximum` / `minimum` (NaN-propagating) | core 3.4 |
| `np.float_power(a, b)` | `rt::pow(&a, &b)` | different: no distinct `float_power`; `pow` promotes mixed dtypes | core 3.4; src: `op_binary_common.rs` |

Device note: not applicable for the three not-available rows; `pow` is covered by 4.1.

Links: rustdoc for `rt::pow` (the only RSTSR call in this subgroup).

## Verify notes (focused semantic review)

1. **`%` versus remainder (source-backed).**
   - Tensor `%` tensor is matrix multiplication: `Rem` is implemented for tensor pairs only in `tensor/linalg/matmul.rs`, and the elementwise `rem` binding in the core-ops table of `op_binary_arithmetic.rs` is commented out. `a % b == a.matmul(&b)`; the test asserts `[[135, 187], [319, 440]]` for `a % b` and `[[1, 1], [3, 2]]` for `rt::rem(&a, &b)`.
   - `%=` and `rt::rem_assign` are elementwise (`op_binary_assign.rs`).
   - Fresh-output `rt::rem` routes (`(&a, &b)`, `(&a, scalar)`, `(scalar, &b)`) use `ExtReal::ext_rem` for `f32` / `f64` / `f16` / `bf16` on the CPU serial device, that is the floored, divisor-sign remainder with the array-API special cases; all other dtypes keep Rust `%`. So integer remainder keeps the dividend sign (`-7 % 3 == -1`, NumPy gives `2`).
   - CPU consuming routes (`rt::rem(a, &b)` with an owned operand) and in-place routes (`rem_assign`, `%=`) use Rust `%` for floats as well (fmod, dividend sign).
   - CUDA/HIP route every form through the same `exprs::rem` expression: floats floored, integers C `%` with zero and `MIN % -1` mapped to `0` (CPU panics there). Mixed integer/float operands have no CUDA/HIP kernel.
   - A scalar integer on the left (`7i32 % &b`) is elementwise remainder (scalar-lhs `Rem` impls exist for integer scalar types only, not for bool or float scalars); there is no `Rem` impl for tensor `%` scalar, so that form does not compile.
   - Method resolution: `a.rem(&b)` with tensor arguments resolves to `Rem::rem` (matmul), because the by-value trait method is probed before the inherent `a.rem(&self, ..)`; with a scalar argument (`a.rem(3)`) the inherent elementwise method is used. The free function `rt::rem(&a, &b)` calls `TensorRemAPI` directly and is always elementwise. Read from source, not compile-checked.
   - The maintainer decision on CPU consuming / in-place float remainder is still open (inventory section 7.3, `numpy_differences.md`).
2. **Scalar promotion correction.** The outline status for `a + 1` says scalars are strong (`f32` + `0.5` promotes to `f64`). The native operators bind `T: From<TB> + Op<T, Output = T>`, so the scalar is typed into the tensor dtype and the result keeps the tensor dtype. Strong promotion applies to the binary-common family (`maximum`, `minimum`, `pow`, `floor_divide`, comparisons), `where`, `clip`, and the `ext_*` family, whose device ops return `B::TOut` from `DTypePromoteAPI`. Inferred from trait bounds, not compile-checked.
3. **Mixed-dtype native operators.** The ref-ref operator impl is generic over `TA`, `TB`, `TC` with `TA: Op<TB, Output = TC>`. Rust's primitive `Op` impls are same-type, so same-dtype in practice on CPU. CUDA/HIP bitwise kernels are generic over operand C types, so mixed-width integer operands may compile there and not on CPU; that is why 4.6 carries a some/mixed note.
4. **Device notes.**
   - 4.1 some/mixed: see note 1 (CPU versus CUDA/HIP remainder routes and integer zero handling). `numpy_differences.md` records the same split.
   - 4.2 omit: `OpExtAddAPI` / `OpExtSubAPI` / `OpExtMulAPI` / `OpExtDivAPI`, `OpExtBit{And,Or,Xor}API`, `OpExtShlAPI` / `OpExtShrAPI`, and `OpExtNegAPI` are implemented for `DeviceCpuSerial`, `DeviceRayonAutoImpl` (used by the BLAS crates), and `DeviceCuda` (the HIP crate mirrors the CUDA sources).
   - 4.4 omit: all six comparison traits are implemented on CPU serial, rayon auto impl, and CUDA/HIP, and `core_func/operators/test_comparison.rs` exists in `rstsr-core/tests` and in all eight `crates-device/*/tests` trees.
   - 4.5 omit: `OpWhereAPI`, `OpClipAPI`, `OpNonzeroAPI`, `OpMaximumAPI`, `OpMinimumAPI` are implemented on CPU and CUDA/HIP, with `DTypePromoteAPI` promotion on both for `where` and `clip`; `test_where.rs`, `test_clip.rs`, `test_comparison.rs` exist in every entry-row tree.
   - 4.6 some/mixed: CUDA/HIP mask the shift count to the width (`ops_binary_extra.rs`: "NumPy masking; Rust release-mode x86 semantics"), while CPU follows Rust `<<` / `>>` (overflow panic in debug, masked in release); `ext_shl` / `ext_shr` use array-API rules on both (left yields `0`, right saturates to the sign, pinned by the in-source unit tests).
   - 4.7 some/mixed: `OpLogAddExpAPI` is same-dtype on CUDA/HIP (`impl_promoting_binary!(OpLogAddExpAPI, CudaFloat, ...)`) and promoting on CPU; `atan2`, `copysign`, `hypot`, `nextafter` promote on both. No test was found for `log_add_exp` in `rstsr-core/tests` (inventory section 6.17).
   - Nothing was executed; all of the above is source and test-source reading.
5. **Not compile-checked.** Calls most worth a compile probe: `&a + 1` on an `f32` tensor (expected to infer the literal as `f32` and keep `f32`), `a.i_mut(2..).add_assign(&b)`, `c.r#where(&x, &y)`, `a.hypot(&b)` / `a.atan2(&b)` / `a.copysign(&b)` / `a.log_add_exp(&b)` (methods resolve through prelude traits), `&a % &b` versus `7i32 % &b` versus `&a % 3`.
6. **Not-available rows.** The 4.8 list was checked against the `rstsr-core` prelude exports (free functions, traits, types); no `exp2`, `cbrt`, `deg2rad`, `rad2deg`, `gcd`, `lcm`, `heaviside`, `sinc`, `i0`, `spacing`, `angle`, `bitwise_count`, `nan_to_num`, `fmax`, `fmin`, `divmod`, `modf`, `frexp`, or `ldexp` name is exported. Module-path-only items were not searched exhaustively.
7. **Folded rows kept as in the outline.** 4.1 rows 1, 2, and 9, 4.2 rows 1 and 2, 4.4 row 7, 4.6 (one function per row already), and 4.8 rows 1 and 3 each cover several distinct NumPy functions. The outline's distinct-row rule would split them; the row count was kept and the decision is left to the integrator.

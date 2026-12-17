# Fragment 09: Dtype, inspection, and printing (26 rows)

Internal draft fragment for the comprehensive cheatsheet, drafted from [CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) 3.9.
Columns: `NumPy/SciPy | RSTSR | Status | Ref`. `Ref` is internal only and must be stripped from the public page.
Rows: 26 (9.1 five, 9.2 twelve, 9.3 five, 9.4 four).

## 9.1 Dtype and casting (5)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a.dtype` | (none) | different: dtype is the generic parameter `T` of `Tensor<T, B, D>`; there is no runtime dtype method | core 3.9 / BC-06; src: no `fn dtype` under `rstsr-core/src`, `rstsr-common/src`, `rstsr/src` |
| `a.astype(np.float32)` | `a.astype::<f32>()`, `rt::astype(&a)` | different: returns `TensorCow`, a view when the dtype is unchanged and a dense copy in the input memory order otherwise<br/>no `copy`, `order`, `casting`, or `subok`; the free form infers or turbofishes the target dtype | core 3.9 / BC-23; src: `astype.rs:187`, `:148` |
| fallible cast | `a.astype_f::<f32>()`, `rt::astype_f(&a)` | RSTSR extra: returns `rt::Result` | core 3.9; src: `astype.rs:172`, `:12` |
| complex to real | `(&a).real()`, `rt::real(&a)` | different: `astype` declines complex to real; `real` and `imag` take the component, and the dtype-changing form needs a borrowed receiver | core 3.9 / BC-23; src: `op_unary_common.rs:127`, `:174`, `:222`, `array_api_standard.md:167` |
| element cast trait | `DTypeCastAPI::into_cast` | RSTSR extra: element-level trait in `rstsr-dtype-traits`, module path `rstsr_dtype_traits` | core 3.9 / BC-23; src: `rstsr-dtype-traits/src/promotion.rs:21` |

Device note: verify before omitting.

Subgroup note: the cast follows Rust `as` semantics, so float to int saturates and integer to integer wraps; there is deliberately no `to_astype` or `into_astype` form.

## 9.2 Shape and layout inspection (12)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a.shape` | `a.shape()` | | core 3.9 / BC-06; src: `tensorbase.rs:134` |
| `a.strides` | `a.stride()` | different: element strides, not bytes | core 3.9 / BC-06; src: `tensorbase.rs:139` |
| `a.ndim` | `a.ndim()` | | core 3.9 / BC-06; src: `tensorbase.rs:149` |
| `a.size` | `a.size()` | | core 3.9 / BC-06; src: `tensorbase.rs:154` |
| `a.flags.c_contiguous` | `a.c_contig()` | | core 3.9 / BC-06; src: `tensorbase.rs:169` |
| `a.flags.f_contiguous` | `a.f_contig()` | | core 3.9 / BC-06; src: `tensorbase.rs:174` |
| (no equivalent) | `a.c_prefer()` | RSTSR extra: C-order strides with gaps allowed | core 3.9 / BC-06; src: `tensorbase.rs:179`, `layoutbase.rs:120` |
| (no equivalent) | `a.f_prefer()` | RSTSR extra: F-order strides with gaps allowed | core 3.9 / BC-06; src: `tensorbase.rs:184`, `layoutbase.rs:90` |
| (no equivalent) | `a.offset()` | RSTSR extra: element offset of the layout | core 3.9 / BC-06; src: `tensorbase.rs:144` |
| (no equivalent) | `a.layout()` | RSTSR extra: full `Layout<D>` | core 3.9 / BC-06; src: `tensorbase.rs:129` |
| `a.shape[0]`, `a.shape[1]` (2-D) | `a.nrow()`, `a.ncol()` | RSTSR extra: 2-D (`Ix2`) tensors only | core 3.9; src: `tensor2_impl.rs:10`, `:15` |
| leading dimension | `a.ld_row()`, `a.ld_col()`<br/>`a.ld(order)`, `a.testify_ld(order, "A")` | RSTSR extra: `Option<usize>` from `ld*`, `rt::Result<usize>` from `testify_ld`<br/>BLAS-style operands, 2-D only | core 3.9; src: `tensor2_impl.rs:29`, `:57`, `:77`, `:90` |

Device note: verify before omitting.

Subgroup note: `shape()` and `stride()` return references to the dimension and stride types; `ndim()`, `size()`, and `offset()` return `usize`; the four contiguity predicates return `bool`.

## 9.3 Printing (5)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `print(a)` | `println!("{a}")` | different: `Display`; long axes are elided with `...` | core 3.9 / BC-25; src: `format/format_tensor.rs:16`, `rstsr-native-impl/src/cpu_serial/format.rs:118` |
| `print(a)` with layout | `println!("{a:?}")` | different: `Debug` adds device, layout, and the concrete type | core 3.9 / BC-25; src: `format/format_tensor.rs:51`, `:66` |
| formatted print | `println!("{a:8.3}")` | different: width and precision apply per element | core 3.9 / BC-25; src: `rstsr-native-impl/src/cpu_serial/format.rs:123` |
| exponential print | `println!("{a:e}")`, `println!("{a:E}")` | RSTSR extra: `LowerExp` and `UpperExp` | core 3.9 / BC-25; src: `format/format_tensor.rs:10` |
| print thresholds | `rstsr_core::format::MIN_PRINT`<br/>`rstsr_core::format::MAX_PRINT` | RSTSR extra: `AtomicUsize` statics, default 3 and 8, not in the prelude | core 3.9 / BC-25; src: `format/format_tensor.rs:5`, `:6`, `format/mod.rs:34` |

Device note: `Device coverage: some/mixed.` (formatting is provided by the device through `DeviceFormatAPI`; details in API docs).

Subgroup note: the statics are changed with `MAX_PRINT.store(12, Ordering::Relaxed)`; the same names also resolve at `rstsr_core::format::format_tensor`.

## 9.4 Missing dtype helpers (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a.itemsize` | (none) | not available: use `core::mem::size_of::<T>()` | core 3.9 |
| `np.result_type`, `np.promote_types`, `np.can_cast`, `np.issubdtype` | (none) | not available: nearest `DTypePromoteAPI` and `DTypeCastAPI` in `rstsr-dtype-traits` | core 3.9 / BC-23; src: `rstsr-dtype-traits/src/promotion.rs:21`, `:25` |
| `np.finfo`, `np.iinfo` | (none) | not available: use Rust numeric limits such as `f64::MAX` and `i32::MAX` | core 3.9 |
| `type(a)` | `println!("{a:?}")` | different: type-level dtype; `Debug` prints the concrete type | core 3.9 / BC-06; src: `format/format_tensor.rs:66` |

Device note: not applicable for the not-available rows; the `{a:?}` row follows the 9.3 formatting coverage.

## Group link

> Dtype, inspection, and printing: signatures in rustdoc for `TensorAny::astype`, `TensorBase::shape`/`stride`/`layout`, and the `Display`/`Debug` impls; the cast matrix and Array API deviations in `array_api_standard`.

## Verify notes

1. No `dtype` method or field exists on tensor types: a search for `fn dtype` under `rstsr-core/src`, `rstsr-common/src`, and `rstsr/src` returns nothing, and no `PartialEq` is implemented for tensor types, so no `a.dtype()` and no tensor `==` spelling is used in this fragment. The canonical rustdoc cheatsheet row `a.dtype` -> `a.dtype()` is invalid (BC-06) and should be fixed there separately.
2. The complex-to-real row was changed from `a.mapv(|z| z.real())` to `(&a).real()` / `rt::real(&a)`: `TensorRealAPI` is in the prelude (`op_unary_common.rs:127`, `rstsr-core/src/prelude.rs:40`), while `num::ComplexFloat` is not re-exported by any rstsr prelude, so an element closure calling `z.real()` needs an extra trait import. The device op returns `T::AbsOut` (`device_cpu_serial/operators/op_binary_common.rs:322`). The receiver must be borrowed for a dtype-changing unary op: the owned-`Tensor` impl requires `OpAPI<T, D, TOut = T>`, and the in-crate tests use `(&a).imag()` and `(&a).sign()` for complex input (`op_unary_common.rs:272`, `:289`, `:306`).
3. `astype` returns `TensorCow`, a view for a same-dtype call and a dense copy in the input memory order otherwise (`astype.rs:25`, `:36`, `:44`). The free form `rt::astype(&a)` carries the same generics as the method, so the target dtype must be inferred from the binding or turbofished (`astype.rs:107`); the fragment does not show an unverified turbofish spelling.
4. `ld_row`, `ld_col`, and `ld(order)` return `Option<usize>`, and `testify_ld(order, operand)` is the fallible form returning `rt::Result<usize>` (`tensor2_impl.rs:29`, `:57`, `:77`, `:90`); all four are defined on `TensorBase<S, Ix2>` only.
5. `c_prefer` and `f_prefer` test ordered strides with gaps allowed, while `c_contig` and `f_contig` test full contiguity (`layoutbase.rs:90`, `:120`, `:194`, `:203`).
6. `{a:8.3}` is source-backed, not executed: the device dispatch passes the outer `Formatter` down (`format/format_tensor.rs:24`) and each element is written with `fmt_elem(elem, fmt)` (`rstsr-native-impl/src/cpu_serial/format.rs:123`), so width and precision apply per element. The existing book row uses `{a:16.8}`; the inventory flagged this claim as untested.
7. Elision is device-side: the last axis is elided when its length exceeds `max(MAX_PRINT, 2 * MIN_PRINT + 1)` (`cpu_serial/format.rs:118`), other axes when the length reaches `MAX_PRINT` (`cpu_serial/format.rs:64`, `:171`).
8. `MIN_PRINT` and `MAX_PRINT` are re-exported at `rstsr_core::format` (`format/mod.rs:34`) as well as at `rstsr_core::format::format_tensor`; the fragment uses the shorter path. The book listing uses the longer one (`book/listings/features-default/tests/numpy_cheatsheet.rs:12`).
9. The `Debug` impl requires `B: DeviceFormatAPI<T, D> + Debug` (`format/format_tensor.rs:54`), and `Display`/`LowerExp`/`UpperExp` require `B: DeviceFormatAPI<T, D>` with a blanket impl for `Raw = Vec<T>` devices (`format/mod.rs:86`); CUDA and HIP ship their own `format.rs`, so the 9.3 note stays some/mixed.
10. Row-count tension for the integrator: the 9.4 row for `np.result_type`, `np.promote_types`, `np.can_cast`, and `np.issubdtype` bundles four distinct NumPy functions in one not-available row, which conflicts with the outline's distinct-row and no-shared-missing-row rules. The fragment keeps the outline's 26-row shape; splitting that row would make 29.

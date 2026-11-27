---
name: rstsr-core-op-trait-bounds
description: "Calling rstsr-core tensor ops (reductions, elementwise, pow, greater) on a generic device B (e.g. DeviceBLAS in blas_impl files) requires pinned associated types in the where clause — B::TOut/B::Raw do not normalize from generic impls: declare DeviceAPI<T, Raw = Vec<T>> plus each op trait with TOut = ..; two trait families exist (arithmetic binaries carry TC as a generic, duplicate-generated ops carry type TOut)."
metadata:
  type: reference
---

When a generic function over a device backend (e.g. `blas_impl/*.rs` with
`DeviceBLAS = DeviceX` alias) calls tensor-tier core ops, the calls return
`Tensor<B::TOut, B, IxD>` over `Storage<DataOwned<B::Raw>, ..>` — those
associated types do **not** normalize against a generic `T` unless pinned in
the where clause. The working form (`rstsr-linalg-traits/src/blas_impl/norm.rs`,
`matrix_rank.rs`):

```rust
DeviceBLAS: DeviceAPI<T, Raw = Vec<T>>
    + DeviceAPI<T::Real, Raw = Vec<T::Real>>
    + DeviceAPI<usize, Raw = Vec<usize>>        // bool/usize outputs (rank mask)
    + OpAbsAPI<T, IxD, TOut = T::Real>          // unary: TOut pinned
    + OpL2NormAPI<T, IxD, TOut = T::Real>       // reduction: TOut pinned
    + OpSumAPI<T::Real, IxD, TOut = T::Real>
    + OpMaxAPI<T::Real, IxD, TOut = T::Real>
    + OpSignAPI<T::Real, IxD, TOut = T::Real>
    + OpPowAPI<T::Real, T::Real, IxD, TOut = T::Real>   // binary pow: 3 type params + TOut
    + OpGreaterAPI<T::Real, T::Real, IxD, TOut = bool>
    + OpSumBoolAPI<IxD>                          // bool reduction (no T)
    + OpMulAPI<T::Real, T::Real, T::Real, IxD>,  // arithmetic family: TC is a generic, NO TOut
```

Two trait families — do not mix their shapes:

- **duplicate-generated ops** (`OpAbsAPI`, `OpSignAPI`, `OpL2NormAPI`,
  `OpSumAPI`, `OpPowAPI`, `OpGreaterAPI`, …): `<T(, T2), D>` + `type TOut`;
  pin `TOut = ..` when the result feeds a typed tensor.
- **arithmetic binaries** (`OpMulAPI`, `OpAddAPI`, …): `<TA, TB, TC, D>` —
  the output type is the third generic, no `TOut`.

The device impls live in `rstsr-core/src/feature_rayon/auto_impl/` (not
rstsr-native-impl); their T-side bounds (e.g. `OpL2NormAPI` wants `T:
FromPrimitive`) must hold at instantiation, which `BlasFloat` + the listed
extras satisfy for f32/f64/c32/c64. Without the pins rustc emits
`E0308 expected Vec<Real>, found associated type` and suggests "consider
constraining the associated type" — that is the signal to add them.

Related: `matmul_f` needs `DeviceMatMulAPI<TA, TB, TC, DA, DB, DC>` +
`DeviceRawAPI<MaybeUninit<TC>>`; `eye_f((n, &device))` needs
`DeviceCreationNumAPI<T>` (+ tri/assign traits per its impl chain); `rt::eye`
at the call site needs a result-type annotation because the `Inp` dispatch
marker does not infer.

---
name: rstsr-blas-same-device-order
description: "DeviceBLAS same_device compares thread count + default order, so two instances of one backend with different orders are 'different devices' — a same-type instance-mismatch test (faer's matrix_rank rtol test) ports to the BLAS devices; only the cross-backend form fails to type-check."
metadata:
  type: project
---

`impl DeviceBaseAPI for DeviceBLAS` (every device crate's `device.rs`):

```rust
fn same_device(&self, other: &Self) -> bool {
    let same_num_threads = self.get_num_threads() == other.get_num_threads();
    let same_default_order = self.default_order() == other.default_order();
    same_num_threads && same_default_order
}
```

So the `same_device` defence in the entries (`matrix_rank`'s `rtol`
array, the ref impls' operand checks) fires for two **instances of the same
backend** that differ in default order or thread count. The faer test
`test_matrix_rank_rtol_device_mismatch` (row-major `a`, col-major `rtol`
tensor → `is_err()`) therefore ports unchanged to the BLAS bodies — both
tensors are `Tensor<_, DeviceBLAS, _>`, same type.

What does **not** port is the cross-*backend* form (a `DeviceOpenBLAS`
tensor next to a `DeviceMKL` one): the entries pin one backend per tuple,
so that never type-checks — the cho-factor campaign's gotcha. Write
mismatch tests with two configured instances of the one device type.

Same mechanism, so also true: a `Tensor` created on a 1-thread instance and
used with an 8-thread instance of the same backend is a `DeviceMismatch`.

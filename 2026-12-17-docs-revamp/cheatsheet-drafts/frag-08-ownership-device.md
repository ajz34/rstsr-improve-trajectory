# Fragment 08: Ownership, views, and device conversion (25 rows)

Internal draft fragment for the comprehensive cheatsheet, drafted from [CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) 3.8.
Columns: `NumPy/SciPy | RSTSR | Status | Ref`. `Ref` is internal only and must be stripped from the public page.
Rows: 25 (8.1 four, 8.2 four, 8.3 seven, 8.4 six, 8.5 four).

## 8.1 View and owned types (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a.view()` | `a.view()` | RSTSR extra: returns `TensorView`, shares the data, no copy | core 3.8 / BC-21; src: `ownership_conversion.rs:57` |
| mutable view | `a.view_mut()` | RSTSR extra: returns `TensorMut`; needs `&mut self` | core 3.8 / BC-21; src: `ownership_conversion.rs:103` |
| view-or-owned | `a.into_cow()` | RSTSR extra: returns `TensorCow`, no copy; `is_owned()` and `is_ref()` tell which | core 3.8 / BC-21; src: `ownership_conversion.rs:146`, `tensorbase.rs:243` |
| ownership vocabulary | `Tensor`, `TensorView`, `TensorMut`, `TensorCow`, `TensorArc`, `TensorMutable` | RSTSR extra: prelude type names; `TensorMut` is an alias of `TensorViewMut` | core 3.8 / BC-21; src: `rstsr-core/src/prelude.rs:62`, `tensorbase.rs:100` |

Device note: verify before omitting.

Subgroup note: trait forms `TensorViewAPI::view` and `TensorViewMutAPI::view_mut` also accept `&a` and `&mut a`; `TensorArc` clones share the buffer and copy on write.

## 8.2 Copy and ownership conversion (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a.copy()`, `np.copy(a)` | `a.to_owned()` | different: borrows and gathers the visible elements; no standalone `copy` function; `Clone` on `Tensor` uses it | core 3.8 / BC-21; src: `ownership_conversion.rs:352`, `:357` |
| `np.asarray(a)` no-copy | `a.into_owned()` | different: consumes; moves the buffer when the layout covers it, otherwise gathers the visible elements | core 3.8 / BC-21; src: `ownership_conversion.rs:265` |
| copy keeping layout | `a.into_owned_keep_layout()` | RSTSR extra: moves or clones the whole buffer, layout unchanged, no gather | core 3.8; src: `ownership_conversion.rs:168` |
| shared ownership | `a.into_shared()`, `a.into_shared_keep_layout()` | RSTSR extra: `TensorArc`, copy-on-write; same move-or-gather rule as the owned forms | core 3.8; src: `ownership_conversion.rs:312`, `:192` |

Device note: verify before omitting.

Subgroup note: the gather path arranges elements in `TensorIterOrder::K`; `into_owned` and `into_shared` pick move or gather by comparing the layout bounds with the storage length.

## 8.3 Raw buffers and host data (7)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a.ctypes.data` | `a.as_ptr()`, `a.as_mut_ptr()` | different: the pointer includes the layout offset; a device address on device-memory backends | core 3.8 / BC-21; src: `ownership_conversion.rs:830`, `:839` |
| raw buffer access | `a.raw()`, `a.raw_mut()`<br/>`a.data()`, `a.data_mut()` | RSTSR extra: whole storage `&B::Raw` and data wrapper `&R`, no offset applied | core 3.8; src: `tensorbase.rs:226`, `:230`, `:218`, `:222` |
| to raw buffer | `a.to_raw()`, `a.into_raw()` | different: 1-D only; returns the device raw type<br/>`into_raw` is on owned `Tensor` and moves the buffer when the layout spans the storage | core 3.8 / BC-21; src: `ownership_conversion.rs:504`, `:540`, `:452` |
| `a.tolist()` | `a.to_vec()`, `a.into_vec()` | different: 1-D only; host `Vec<T>` through `DeviceToCpuAPI`<br/>`into_vec` also exists on `TensorView` | core 3.8 / BC-21; src: `ownership_conversion.rs:603`, `:692`, `:716`, `:611` |
| `a.item()` | `a.to_scalar()`, `a.to_scalar_f()` | different: needs exactly one element and reads it at the layout offset | core 3.8; src: `ownership_conversion.rs:783`, `:732` |
| force mutable access | `unsafe { a.force_mut() }` | conditional: `unsafe` escape hatch, the caller guarantees unique access | core 3.8; src: `ownership_conversion.rs:429` |
| storage raw parts | `Storage::into_raw_parts`, `DataOwned::into_raw` | RSTSR extra: module path only, `rstsr_core::storage::device` and `rstsr_core::storage::data` | core 3.8; src: `storage/device.rs:109`, `storage/data.rs:75` |

Device note: `Device coverage: some/mixed.` (raw-buffer and host-data routes depend on the backend storage kind and on `DeviceToCpuAPI`; details in API docs).

Subgroup note: `to_raw`, `into_raw`, `to_vec`, and `into_vec` panic outside 1-D; their `_f` twins return an error. This 1-D host gather is not the device-conversion route, which accepts any rank (see 8.4).

## 8.4 Device conversion and device types (6)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.asarray(a, device=...)` | `a.to_device(&dev)` | different: borrowing, any rank; host-to-host returns a view, cross-device copies | core 3.8 / BC-22; src: `device_conversion.rs:40`, `device_cpu_serial/conversion.rs:31`, `rstsr-cuda/src/conversion.rs:55` |
| consuming device move | `a.into_device(&dev)` | different: consuming, any rank; returns an owned `Tensor` on the target device | core 3.8 / BC-22; src: `device_conversion.rs:33`, `device_cpu_serial/conversion.rs:23` |
| device change keeping representation | `a.change_device(&dev)` | different: consuming, any rank; keeps the storage representation kind; host-to-host does not copy | core 3.8 / BC-22; src: `device_conversion.rs:26`, `device_cpu_serial/conversion.rs:12` |
| default CPU devices | `DeviceFaer`, `DeviceCpu`, `DeviceCpuSerial` | conditional: `DeviceCpu` aliases `DeviceFaer` under `faer_as_default`, otherwise `DeviceCpuSerial` | core 3.8 / BC-22; src: `rstsr-core/src/lib.rs:46`, `:49` |
| threaded CPU device | `DeviceCpuRayon` | conditional: `rayon` feature; module path `rstsr_core::feature_rayon::DeviceCpuRayon` | core 3.8 / BC-22; src: `rstsr-core/src/lib.rs:36`, `feature_rayon/mod.rs:9` |
| BLAS and GPU devices | `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`, `DeviceKML`, `DeviceAccelerate`<br/>`rt::cuda::DeviceCuda`, `rt::hip::DeviceHip` | conditional: feature-gated; `DeviceBLAS` is a mutually exclusive alias | core 3.8 / BC-22; src: `rstsr/src/prelude.rs:57`, `:67`, `:120`, `:125` |

Device note: `Device coverage: some/mixed.` (conversion is implemented per device pair; details in API docs).

Subgroup note: the three conversions come from `TensorDeviceChangeAPI` in the prelude, with fallible twins `to_device_f`, `into_device_f`, and `change_device_f`; the target device is a Rust type passed as `&dev`, not a runtime enum.

## 8.5 Mutable and overwritable views (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| writable view | `rt::overwritable_convert(TensorReference::from(a.view_mut()))` | RSTSR extra: returns `rt::Result<TensorMutable>`<br/>immutable input is materialized into a fresh owned buffer | core 3.8 / BC-21; src: `tensor_mutable.rs:212`, `:235` |
| writable view with order | `rt::overwritable_convert_with_order(TensorReference::from(a.view_mut()), RowMajor)` | RSTSR extra: returns `rt::Result<TensorMutable>`; explicit `FlagOrder` | core 3.8; src: `tensor_mutable.rs:227` |
| mutable view kinds | `TensorMutable::Owned`, `TensorMutable::Mut`, `TensorMutable::ToBeCloned` | RSTSR extra: owned copy, in-place view, or view paired with a working buffer | core 3.8; src: `tensor_mutable.rs:16` |
| clone to mutable | `m.clone_to_mut()` | RSTSR extra: writes the working buffer back and yields `Mut` | core 3.8; src: `tensor_mutable.rs:88` |

Device note: verify before omitting.

Subgroup note: `TensorMutable1` and `TensorMutable2` are the 1-D and 2-D aliases; the functions are used by the BLAS/LAPACK wrappers, not by elementwise operations.

## Group link

> Ownership, views, and device conversion: signatures in rustdoc for `TensorAny::view`/`view_mut`/`into_cow`/`into_owned`/`to_vec`/`to_raw`/`to_scalar` and `TensorDeviceChangeAPI`; the ownership model in the book structure-and-ownership page.

## Verify notes

1. `overwritable_convert` and `overwritable_convert_with_order` return `rt::Result<TensorMutable>`, and their argument is a `TensorReference`, so the outline's `rt::overwritable_convert(a)` was corrected to `rt::overwritable_convert(TensorReference::from(a.view_mut()))` (`tensor_mutable.rs:212`, `:227`; `From` impls at `tensorbase.rs:268`, `:282`). There is no infallible twin.
2. `to_device` on host-to-host pairs returns a `TensorView` (`ReprTo = DataRef<'a, Vec<T>>`, `device_cpu_serial/conversion.rs:10`, `:31`; `device_faer/conversion.rs:203`, `:221`), while CPU-to-CUDA and CUDA-to-CPU copy (`rstsr-cuda/src/conversion.rs:26`, `:67`). The outline's flat "copies to the target" caveat was refined accordingly.
3. `to_vec`/`into_vec`/`to_raw`/`into_raw` are 1-D only (`ownership_conversion.rs:452`, `:519`, `:611`, `:626`); `to_device`/`into_device`/`change_device` carry no rank restriction (`device_conversion.rs:45`). The 1-D host gather versus any-rank device conversion distinction is stated in the 8.3 and 8.4 subgroup notes.
4. `to_scalar` requires `layout.size() == 1` at any rank and reads at the layout offset (`ownership_conversion.rs:734`, `:741`); it is not restricted to 0-d tensors.
5. `into_raw` is defined on owned `Tensor` only, while `into_vec` also exists on `TensorView` (`ownership_conversion.rs:509`, `:697`).
6. `as_ptr` includes the layout offset through `storage().as_ptr().wrapping_add(offset)` (`ownership_conversion.rs:833`); `raw()` returns the whole `&B::Raw` without the offset (`tensorbase.rs:226`).
7. `DeviceCuda` and `DeviceHip` live under the `rt::cuda` and `rt::hip` modules (`rstsr/src/prelude.rs:120`, `:125` in `rstsr_structs`; `:201`, `:226` at the top level), not at the top of `rt`; the outline listed them bare.
8. Device notes for 8.1, 8.2, and 8.5 stay "verify before omitting". Source evidence for 8.5: `OpAssignArbitaryAPI` is implemented for `DeviceCpuSerial`, the rayon auto-impl devices, and `DeviceCuda` (`device_cpu_serial/assignment.rs:3`, `feature_rayon/auto_impl/assignment.rs:3`, `rstsr-cuda/src/assignment.rs:117`); the HIP crate shares the CUDA sources through symlinks. Nothing was executed, so uniformity is not claimed.

# Fragment 13: miscellaneous and optional surfaces

Draft fragment for the approved comprehensive cheatsheet revamp, 2026-12-17. Not a book page.
Outline: [../CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) §3.13.1 to §3.13.4.
Design brief: [../CHEATSHEET-REDESIGN.md](../CHEATSHEET-REDESIGN.md).

Scope: subgroups 13.1 (4 rows), 13.2 (3 rows), 13.3 (4 rows), 13.4 (3 rows). Total 14 rows.
Columns follow the outline: `NumPy/SciPy | RSTSR | Status | Ref`. `Ref` is internal only and must be stripped
by the integrator. Status is optional and blank where the mapping needs no caveat.
`einsum` is owned by `frag-11-einsum.md` and is not repeated here.

## 13.1 `rt::sci` (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `scipy.spatial.distance.cdist(xa, xb, metric)` | `rt::sci::cdist((xa.view(), xb.view(), MetricEuclidean))`<br/>`rt::sci::cdist((xa.view(), xb.view()))`<br/>`rt::sci::cdist((xa.view(), xb.view(), metric, w.view()))` | conditional: `sci` feature; 2-D inputs only; 17 metrics, the default is `MetricEuclidean`; the 4-tuple form is the weighted variant; no `out=` | linalg C17; src: `distance/impl_cpu_serial.rs:49`, `distance/impl_cpu_serial.rs:75`, `distance/impl_cpu_serial.rs:7`, `distance/prelude.rs` |
| fallible cdist | `rt::sci::cdist_f((xa.view(), xb.view(), metric))` | RSTSR extra | linalg C17; src: `distance/traits.rs:22` |
| `scipy.integrate.lebedev_rule(n)` | `rt::sci::lebedev_rule(n, &device)` | different: `n` is the order, not the degree, and only 32 orders from 3 to 131 are accepted; `LebedevQuad { quads, weights }` is `(m, 3)` and `(m,)`, while SciPy returns `(3, m)` | linalg C18; src: `integrate/lebedev.rs:75`, `integrate/lebedev.rs:129`, `integrate/lebedev.rs:151` |
| (no SciPy equivalent) | `rt::sci::lebedev_rule_from_degree(deg, &device)` | RSTSR extra | linalg C18; src: `integrate/lebedev.rs:96` |

Device note: `Device coverage: some/mixed.` (CPU devices only; details in API docs).

## 13.2 `rt::dlpack` (3)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.from_dlpack(capsule)` | `unsafe { rt::dlpack::from_dlpack_versioned_f(ptr) }`<br/>`unsafe { rt::dlpack::from_dlpack_legacy_f(ptr) }` | conditional: `dlpack` feature, CPU devices only; the arguments are raw `DLManagedTensorVersioned` / `DLManagedTensor` pointers, so capsule handling stays with the host; the result is a read-only zero-copy `TensorDlpack` | linalg C20; src: `import.rs:205`, `import.rs:250`, `lib.rs:14` |
| `a.__dlpack__()` | `rt::dlpack::into_dlpack(a)`<br/>`rt::dlpack::to_dlpack_shared(&shared)`<br/>`rt::dlpack::to_dlpack_copy(&a)` | conditional: DLPack 1.0 export subset; `DlpackExport::into_raw()` hands the pointer to the host, which boxes the capsule | linalg C20; src: `export.rs:135`, `export.rs:175`, `export.rs:212`, `export.rs:50`, `lib.rs:31` |
| mutating an imported tensor | `unsafe { a.force_mut() }` | conditional: unsafe escape hatch from the core tensor API, not a `rt::dlpack` item | linalg C20; src: `rstsr-core/src/tensor/ownership_conversion.rs:429` |

Device note: `Device coverage: some/mixed.` (CPU only; details in API docs).

## 13.3 Core extensions without a NumPy counterpart (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| (no equivalent) | `rt::pack_tri(&a, Lower)`, `rt::pack_tril(&a)`, `rt::pack_triu(&a)` | RSTSR extra: LAPACK-style triangle packing into a vector of length `n(n+1)/2` | core 3.2; src: `op_tri.rs:209`, `op_tri.rs:238`, `op_tri.rs:264` |
| (no equivalent) | `rt::unpack_tri(&a, Lower, FlagSymm::Sy)`, `rt::unpack_tril(&a, FlagSymm::Sy)`, `rt::unpack_triu(&a, FlagSymm::Sy)` | RSTSR extra: the inverse of `pack_tri` | core 3.2; src: `op_tri.rs:595`, `op_tri.rs:626`, `op_tri.rs:656` |
| (no equivalent) | `a.unraveled_argmin_all()`, `a.unraveled_argmax_all()`<br/>`a.unraveled_argmin_axes(-1)`, `a.unraveled_argmax_axes(-1)` | RSTSR extra: `_all` returns host coordinates, `_axes` returns one `usize` tensor per reduced axis | core 3.5; src: `reduction.rs:2247`, `reduction.rs:2259`, `reduction.rs:3167` |
| (no equivalent) | `a.sum_all()`<br/>`rt::sum_with_args(&a, ([0], true))`<br/>`a.sum_with_dtype::<f64>(1)`<br/>`rt::add_with_output(&a, &b, c.view_mut())` | RSTSR extra: the `_all`, `_with_args`, `_with_dtype`, and `_with_output` forms | core 3.11; src: `reduction.rs:765`, `reduction.rs:131`, `op_binary_arithmetic.rs:758` |

Device note: `Device coverage: some/mixed.` (details in API docs).

## 13.4 Device-specific extras (3)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| (no equivalent) | `rt::cuda::*`, `rt::hip::*`, `rt::cuda::linalg::*`, `rt::hip::linalg::*` | conditional: device-crate APIs behind the `cuda` and `hip` features | core 3.8; linalg 3.2; src: `rstsr/src/prelude.rs:201`, `rstsr/src/prelude.rs:215` |
| (no equivalent) | `rt::cuda::linalg::poisoned(&device)`<br/>`rt::cuda::linalg::poisoned_f(&device)` | conditional: CUDA/HIP linalg failure policy; returns `Option<LinalgPoison { routine, slice, info }>` and clears the record | linalg 3.2; src: `linalg/poison.rs:89`, `linalg/poison.rs:107`, `linalg/poison.rs:127` |
| (no equivalent) | `rt::cuda::default_flags()`, `rt::cuda::set_default_flags(flags)`, `rt::cuda::CudaRuntimeFlags` | conditional: CUDA runtime flags, including `linalg_check_info` | linalg 3.2; src: `flags.rs:21`, `flags.rs:59`, `flags.rs:98`, `flags.rs:104` |

Device note: `Device coverage: some/mixed.` (device-crate surfaces; details in API docs).

## verify

New verification items found while drafting this fragment. They are not maintainer design decisions.

1. **`cdist` takes views, not references.** Every `CDistAPI` impl in
   `rstsr-sci-traits/src/distance/{impl_cpu_serial,impl_faer}.rs` is written for
   `TensorView<'_, T, Device, D>`, so the outline's draft `cdist((&xa, &xb, metric))` does not resolve.
   The cells use `xa.view()` / `xb.view()`, matching the in-crate playground test.
2. **`cdist` device set.** The impls cover `DeviceCpuSerial` and `DeviceFaer` (the latter through
   `DeviceRayonAutoImpl`, an alias declared in `rstsr-sci-traits/src/prelude_dev.rs`). No BLAS, CUDA, or
   HIP impl exists, so the subgroup note says CPU devices only.
3. **`lebedev_rule` is not a tuple call.** The signature is `lebedev_rule(n: usize, device: &B)`
   (`integrate/lebedev.rs:75`), while the doc comment at `integrate/lebedev.rs:22` still shows
   `lebedev_rule::<SomeDevice>(n)`. The cell follows the signature.
4. **Lebedev order/degree.** `lebedev_order_to_degree` accepts 32 orders from 3 to 131, and order 131 maps
   to degree 5810 (`integrate/lebedev.rs:184`). The doc table at `integrate/lebedev.rs:74` says 5802. The
   cell states only the order range, not a degree value.
5. **`pack_tri` / `unpack_tri` are not tuple calls either.** They take separate arguments
   (`op_tri.rs:209`, `op_tri.rs:595`), and the methods `a.pack_tri(uplo)` / `a.unpack_tri(uplo, symm)` mirror
   them. `FlagSymm` variants are `Sy`, `He`, `Ay`, `Ah`, `N` (`rstsr-common/src/flags.rs:262`).
6. **13.3 device note.** The outline marked this subgroup `verify before omitting`. It is not uniform:
   `OpPackTriAPI` is implemented for `DeviceCpuSerial`, the rayon auto-impl (faer), and CUDA, but not for
   HIP; and `rstsr-core/src/tensor/reduction.rs:37` documents a CUDA/HIP caller-order gate for the
   `unraveled_arg*` families. The fragment therefore writes `Device coverage: some/mixed.`
7. **`_with_output` scope.** In `rstsr-core` the family exists for the binary arithmetic and bitwise
   operators (`op_binary_arithmetic.rs:687`), for `pack_tri` / `unpack_tri`, and for `matmul`. The cell
   shows the arithmetic form only; the argument order is `(a, b, output)` with separate arguments.
8. **`force_mut` is a core method.** It is `pub unsafe fn force_mut(&self)` on the tensor base
   (`rstsr-core/src/tensor/ownership_conversion.rs:429`), enabled by the core `DataForceMutAPI` trait, so
   the 13.2 cell says it is not a `rt::dlpack` item.
9. **`poisoned` and the flags live in different namespaces.** `poisoned` / `poisoned_f` are under
   `rt::cuda::linalg`, while `LinalgPoison`, `CudaRuntimeFlags`, `default_flags`, and `set_default_flags`
   are under `rt::cuda` (`crates-device/rstsr-cuda/src/prelude.rs:61`, `:90`, `:96`). The HIP prelude
   aliases `CudaRuntimeFlags` as `HipRuntimeFlags` but keeps the name `LinalgPoison`.
10. **Dead files noticed, not touched.** `rstsr-sci-traits/src/distance/auto_impl_rayon.rs` and
    `rstsr-sci-traits/src/integrate/auto_impl_rayon.rs` are not declared in their `mod.rs` files, so they
    are not compiled. This is an observation for separate triage, not a table claim.

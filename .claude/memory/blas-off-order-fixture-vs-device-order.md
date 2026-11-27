---
name: blas-off-order-fixture-vs-device-order
description: "A BLAS in-place 'off-order' test fixture must be off-order relative to the DEVICE default order: `.f()` storage on a ColMajor device is `f_prefer()` -> `TensorMutable::Mut` (in place), so it never exercises the `ToBeCloned` write-back path. Guard with `assert!(t.f_contig() && !t.c_contig())` and add a strided `i_mut` cell."
metadata:
  type: reference
---

`overwritable_convert_with_order(a, order)` (`rstsr-blas-traits/src/util/util_tensor.rs`)
picks `TensorMutable::Mut` when the input is preferred in the **device's**
order, and `ToBeCloned` (contiguous work buffer + `clone_to_mut` write-back)
otherwise.

Pitfall (norm/rank/power review, 2026-11-27): `test_matrix_power_inplace`
built `[4,4].f()` data on a device switched to `ColMajor` and called it the
"off-order mutable input" cell — in-order there, so the `as_ptr` assertion
passed vacuously and the write-back path had no test at all.

Rules:

- off-order = storage order differs from the device default: `.f()` storage
  on a RowMajor device (or `.c()` on a ColMajor one);
- guard the fixture so the cell cannot silently turn in-order:
  `assert!(c.f_contig() && !c.c_contig())`;
- a strided view (`i_mut((SliceI::new(None, None, 2), .., ..))`) is always
  `ToBeCloned`; also check the skipped neighbours stay untouched;
- take the expected value from an independent row-major input, not from the
  same fixture through a view (that comparison is a tautology).

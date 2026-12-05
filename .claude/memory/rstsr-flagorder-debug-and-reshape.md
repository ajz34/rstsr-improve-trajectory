---
name: rstsr-flagorder-debug-and-reshape
description: rstsr quirks met while writing a CUDA stack test — `{:?}` of FlagOrder prints "C"/"F" (C = RowMajor, F = ColMajor), `reshape` on a column-major-default device gathers into the device order first (so to_contig(RowMajor).reshape([-1]).to_vec() is not a row-major read there), and to_vec is 1-D only
metadata:
  type: reference
---

Learned 2026-12-05 debugging `stack_forms_write_through_every_layout`
(`rstsr-cuda/tests/entry_develop/test_linalg_entries.rs`); cost half an
hour of chasing a bug that was in the test.

- `format!("{order:?}")` of a `FlagOrder` is `"C"` for **RowMajor** and
  `"F"` for ColMajor. Read "C" as row-major, never as "column-major".
- `reshape([n])` of a tensor that is not contiguous in the **device default
  order** gathers into that order first: on a ColMajor-default device
  `a.to_contig(RowMajor).reshape([64]).to_vec()` returns the *f-order*
  traversal. A row-major host read is `to_contig(RowMajor)` then read the
  storage (the tests' `host_nd`), never through `reshape`.
- `to_vec` is 1-D only (`InvalidLayout` otherwise).
- A stack test must map the element to the flat index of the layout it
  creates *and* separately to the index of the row-major read-back; with
  n = batch = 4 a wrong index still hits a valid element and looks like a
  wrong factor. Read single elements with `.i((i, j, k)).to_scalar_f()` to
  tell a test bug from an entry bug.

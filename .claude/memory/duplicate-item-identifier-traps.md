---
name: duplicate-item-identifier-traps
description: "duplicate_item substitutes every identifier token named like a column item (a loop variable `name` becomes the test name, a placeholder `Atom` rewrites `type Atom` and `Self::Atom`) and never touches identifiers inside string literals; paths work inside groups (probed); diagnose from the simplest expansion, not the first error."
metadata:
  type: reference
---

Seen in `blas_tests_impl` while merging the eig layout tests (2026-11-25):

- A `#[duplicate_item(name, case, …)]` body is token-substituted: any
  identifier equal to an item name is replaced, including a local binding
  (`for (name, …) in …` became `for (test_dggev_layout_f_contig, …)` → "cannot
  find value `name`" at the format capture). Do not name locals like items.
- `format!("{case} …")` is a string literal: implicit captures are not
  substituted. Write `format!("{} …", case, …)`.
- Substituting bare function names (`[data_f64]`) into only some rows leaves
  the others with unused imports; put the full path in the table
  (`[super::geev::data_f64]`) and drop the `use`.
- **A placeholder must not be an identifier of the item itself** (2026-12-04,
  rstsr-cuda `trsm`/`potrf`): column `Atom` turned `type Atom = Atom;` into
  `type f32 = f32;` (E0437) on the real rows and into
  `type cudarc::cublas::sys::cuFloatComplex = …` on the complex rows — the
  parser reports the latter as "invalid path separator in function
  definition", which reads like a path-syntax problem but is the same
  collision. Name placeholders like the CPU does (`cblas_func`,
  `<routine>_func`, `FFIAtom`).
- Paths inside `[…]` groups work in `duplicate` 2.0.1 (probed: 2/3/4-segment
  paths, inner padding, generic arguments `[Arc<u32>]` — all OK); a
  "path" error means something else. Expand the simplest row first.
- A table row may carry function items and driver aliases
  (`[DGEEV]`, `[ZGEEV]`): `driver::default().a(…)` keeps inference from the
  operands.

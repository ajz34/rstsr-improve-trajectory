---
name: rstsr-asarray-consumes-vec-in-memory-order
description: "rt::asarray((v, shape.f(), device)) consumes v in memory (column-major) order, not C-order index space: an .f() creation of row-major data is the transpose (conjugate for Hermitian fixtures); build C-order and to_contig_f(order) instead. Also: allclose Some(t) is rtol only, pass (t, t)"
metadata:
  type: project
---

`rt::asarray((v, shape, device))` consumes `v` in **memory order of the
requested layout** (rstsr-core doctest: `vec![1, 2, 3, 4, 5, 6]` with
`[2, 3].f()` gives `[[1, 3, 5], [2, 4, 6]]`).

- A row-major Vec created with `.f()` is the **transpose** of the intended
  matrix: invisible for real symmetric fixtures, fatal for Hermitian ones
  (the `?POTRF` factor comes out conjugated — the c64 `cho_factor`
  relations test failed on every library while f64 passed, 2026-11-27).
- Correct in-order fixture: `rt::asarray((v, shape.c(), device))` then
  `.to_contig_f(order)`; `stack_tensor` in the linalg tests already does
  this, which is why the stacked tests never showed it.
- `rt::allclose(a, b, Some(t))` sets **rtol** only (atol stays 1e-8); pass
  `(t, t)` (`From<(f64, f64)>` for `IsCloseArgs`) for an explicit
  `(rtol, atol)`.

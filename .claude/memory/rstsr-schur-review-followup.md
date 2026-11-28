---
name: rstsr-schur-review-followup
description: "2026-11-28 two-axis review of the uncommitted `schur` (GEES) tree and the confident fixes applied: lapacke-feature clippy break (deprecated from_elem, redundant macro column), the missing D18 layout matrix, a misnamed complex test, D19/D20 gaps; D17-vs-D18 clone_to_mut contradiction left to the owner. Test-design lessons for layout parity."
metadata:
  type: project
---

Record: `2026-11-28-blas-matrix-functions/schur/PLAN.md` § "Review follow-up".
Still uncommitted in rstsr (owner's word), same 21 + 27 file set.

- **The plan's "clippy clean" was feature-scoped.** `driver_impl/lapacke/eig/gees.rs`
  compiled only under `lapacke`, where `-D warnings` gave 6 errors (CI's
  `--all-features` would have failed). Run the exact CI command per crate
  before claiming clean (memory `rstsr-ci-clippy-all-targets-all-features`).
- **`std::vec::from_elem` is deprecated** (rustc lint, error under
  `-D warnings`). `vec![x; n]` works inside a `duplicate_item` body — the
  schur Gotcha #1 ("`vec![..]` breaks the table parser") was a wrong
  premise; do not carry it into the expm / Schur-family grills.
- A redundant `duplicate_item` column that equals another column (`wr_t ≡ T`)
  produces `unnecessary_cast` on every `as *mut wr_t`; drop the column
  (`geev.rs` uses `Vec<T>`).
- **Layout parity needs one logical matrix.** `geev.rs`'s `make_case`
  re-reads the same flat data in a different order per case, so cases are
  transposes of each other: relations only, no cross-case parity (that is
  why geev has none). For parity, rebuild the case's logical matrix with an
  `a[[i, j]]` row-major loop into `[n, n].c()` — fed to `.f()` it is the
  transpose (memory `rstsr-asarray-consumes-vec-in-memory-order`), which
  shows as "T/w match, Z differs" because A and Aᵀ share the spectrum.
- **A reference made with the device temporarily switched to ColMajor
  cannot meet `allclose`** with results made in the loop's order:
  `same_device` includes the default order (memory
  `rstsr-blas-same-device-order`). Compare elementwise by indexing for n ≤ 6,
  or keep everything on one order.
- The Fortran thunk is deterministic and the RowMajor bridge is at bit parity
  with the direct FFI call for n = 2 (probed); `zgees` `rwork` really is
  `dimension (N)` (netlib), D16 is right.
- Open for the owner: **D17 (GETRF shape, `clone_to_mut()` every layout) vs
  D18 + builder docstring (GEEV shape, in-order only)** — the code follows
  GEEV; §3b generic message (D6), D7's third slot and the D23 skill notices
  are deliberate, untouched.

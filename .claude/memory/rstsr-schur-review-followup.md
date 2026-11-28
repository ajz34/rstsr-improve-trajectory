---
name: rstsr-schur-review-followup
description: "2026-11-28 two-axis review of the `schur` (GEES) tree and the confident fixes applied (then committed, six commits): lapacke-feature clippy break (deprecated from_elem, redundant macro column), the missing D18 layout matrix, a misnamed complex test, D19/D20 gaps; D17-vs-D18 clone_to_mut contradiction left to the owner. Test-design lessons for layout parity."
metadata:
  type: project
---

Record: `2026-11-28-blas-matrix-functions/schur/PLAN.md` § "Review follow-up".
Committed on the owner's word as six commits `5463541..62292e5` (fix first, then driver → types → entry → tests → docs); not pushed.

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
- **D17 settled by the owner: `clone_to_mut()` is the rule.** Shown on a
  strided `view_mut()` (strides `[24, 2]` — the only driver-tier input that
  becomes `ToBeCloned`; contiguous inputs pick the call order by preference
  and are always in order): GETRF writes back into the caller's block and
  returns it (`Mut`); GEES left the block as raw A and returned a
  `ToBeCloned` (T readable from the copy — a different contract, not
  corruption). Owner: "Apply, and fix clone_to_mut if other lapack functions
  also forget to clone_to_mut."
- **Audit rule: every builder that returns the converted input buffer must
  return `it.clone_to_mut()` on every path (zero-size included).** Census:
  getrf, geqrf, orgqr, getri, gesv, sysv, sytrf, syev(d), sygv(d), trsm
  (main) do; geev, ggev, gesvd, gesdd, gelsd do not return the buffer (not
  omissions). Found and fixed: `GEES`, `POTRF` (its driver test had encoded
  the omission — `assert_eq!(is_buffer, inplace)` plus a manual
  `c.clone_to_mut()` inside the test — and the cholesky / cho_factor
  compositions patched around it with their own `clone_to_mut()`, now
  no-ops), and `TRSM`'s empty-B early return (variant only). Tell-tale sign
  of the omission: a `clone_to_mut()` in a *test or composition* rather than
  the builder. `raw().as_ptr()` is the storage start (offset-blind), so
  buffer-identity asserts work for offset/padded views.
- Still deliberate, untouched: §3b generic message (D6), D7's third slot,
  the D23 skill notices.

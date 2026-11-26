# README — `ldl` on the BLAS devices (implemented)

rstsr branch **`261126/blas-ldl`**, stacked on `261126/blas-lu` @ `287e78e`;
six commits, nothing pushed, PR not opened (owner instruction pending).
Planning: `DECISIONS.md` (D1–D25), `PLAN.md` (B0–B5), grill in
`GRILL-R1-QUESTIONS.md` (re-proposed for `ldl` after `schur` was deferred;
the combined first round is `BACKUP-GRILL-R1-QUESTIONS-schur-ldl.md`).

## Commits

| commit | content |
|--|--|
| `ff2aaf1` | `rstsr-blas-traits`: SYTRF/HETRF driver (`SYTRFDriverAPI<T, HERMI>`, `SYTRF_` builder with `run_with_info`, LAPACK + LAPACKE thunks) and self-validating layout/singular/zero-size driver tests |
| `f85a20b` | `rstsr-linalg-traits`: `LdlAPI` / `LdlResult` / `ldl[_f]` rows, `ldl_sanitize_ipiv` (SciPy `_ldl_sanitize_ipiv` port, unit-tested against SciPy's own outputs) and `ref_impl_ldl_into_f` (`_ldl_get_d_and_l` + `_ldl_construct_tri_factor`) |
| `57d7674` | `rstsr-linalg-traits`: the `ldl` entry (four forms × four input kinds) + five device symlinks and `mod.rs` lines |
| `5a01612` | `rstsr-blas-traits`: fingerprint + self-validation linalg tests, validator sections, and the fix the tests caught: `ref_impl_ldl_into_f` must hand the scratch to `SYTRF` as-is (`.a(a)`), not as a view |
| `4419290` | `rstsr`: DeviceFaer backend-notes bullet + array-api extension note, fmt/clippy cleanup |
| `7144eed` | review follow-ups: pivot-array bounds guards (`InvalidValue` instead of panic, corrupt cases unit-tested), error-variant asserts, missing c64 layouts / unreferenced-triangle tests, `view_mut` batch candidate, offset-pair renames |

## Verification matrix (all green)

| gate | result |
|--|--|
| OpenBLAS `lapack` (system 0.3.32) | linalg ldl 22/22, driver sytrf 4/4, zero-size 1/1, full linalg suite 169/169 |
| OpenBLAS `lapacke` (conda 0.3.34) | ldl 22/22 |
| MKL 2026.1 | ldl 22/22, driver sytrf 4/4 |
| AOCL 5.3.0 | ldl 22/22, driver sytrf 4/4 |
| BLIS / KML | `cargo check --all-targets` clean |
| ilp64 | `cargo check --all-targets` clean |
| validators | `func_validation_{f64,c64}.py` assert at full precision (SciPy 1.18.1) |
| lint / docs | clippy `-D warnings` (blas-traits, linalg-traits, openblas, mkl, rstsr), `cargo fmt --check`, `cargo doc` (both crates), cheat-sheet test 13/13 |
| timing | ldl subset ≈ 6 s per device (five 1024² factorizations in `test_ldl`, everything else n ≤ 6) |

## Code review (skill run once, both axes re-evaluated by hand)

- **Standards axis**: no hard violations. Judgement calls: accepted the
  offset-pair renames (scan `partner`/`start` vs block corners `r_off`/
  `c_off`); rejected a carrier struct for the six-argument writer (the
  `#[allow(too_many_arguments)]` is cheaper than a type used once), an enum
  for the 0/1/2 block encoding (pinned by the SciPy ground-truth unit test),
  and de-duplicating the `match hermitian` arms / dropping the returned
  `info` (both mirror `ref_impl_solve_symmetric_f` / `ref_impl_lu_factor_f`).
- **Spec axis**: faithful; accepted the missing c64 layouts /
  unreferenced-triangle tests, the `view_mut()` batch candidate, the
  error-variant assertions, and the pivot-array bounds guards. Rejected:
  the D21 wording contradiction (spec slip, see gotchas), the "builder uses
  `overwritable_convert` not `_with_order`" deviation (behaviorally
  equivalent to `GETRF`), and the benign extras (the driver default-`uplo`
  test pins D5).

## Gotchas

- **`TensorReference` carries mut-ness.** In `ref_impl_ldl_into_f`, `.a(a.view())`
  made `SYTRF`'s `overwritable_convert` see an immutable reference and copy:
  the in-order owned/mutable input was never destroyed. Passing `.a(a)` (the
  `ref_impl_lu_factor_f` shape) restores in-place factorization. The first
  in-place test caught it because the outputs were still *correct* — only the
  input contract was broken.
- **`rt::asarray` interprets flat data; it does not permute values.**
  `asarray((h.raw().to_vec(), [n, n].f(), ..))` reinterprets the row-major
  buffer as Fortran order — for a real symmetric matrix that is accidentally
  the same matrix (transpose = itself), for a complex Hermitian one it is
  `conj(h)`. Use `to_contig_f(ColMajor)` (the `stack_tensor` idiom) to get an
  f-contig copy of the same values.
- **Driver tier vs entry tier write-back.** `SYTRF_::run_with_info` calls
  `clone_to_mut()` internally (the `GETRF` shape), so at the driver level a
  mutable input is written through for *every* layout (work-buffer write-back
  included). The entry adds no second `clone_to_mut`, so its off-order
  mutable input stays untouched (D12). D21/PLAN B1's "input untouched
  otherwise" / "`overwritable_convert_with_order`" wording described the
  entry tier but sat in the driver-tier bullet — spec slips, the code follows
  `GETRF`/`SYSV` as intended.
- **`rt::asarray` / `zeros_f` return dynamic-dim views by default**; owned
  bindings need `into_dim` and explicit `Tensor<T, ..>` annotations when the
  element type or `LdlAPI::Inp` is otherwise ambiguous.
- **rustfmt reorders `pub mod` lines alphabetically** (`sytrf` after `sysv`);
  the committed B1 order was fixed by `cargo fmt` in B5.
- **Block-determinant identity (driver test)**: `det(A) = prod(det(D-blocks))`
  is permutation-free, but a 2×2 block determinant must use the *stored*
  off-diagonal squared — the other triangle of the packed buffer still holds
  input values moved around by the interchanges.
- **Complex Hermitian diagonal**: LAPACK stores it real (`zhetf2.f` writes
  `CMPLX(DBLE(A(J,J)), 0)`); `d` takes it as stored, matching SciPy.
- The c64 fingerprint convention is the element-wise modulus (`fp(|x|)`),
  the `lu_factor` c64 precedent; measured portable within `5.6e-10` across
  system OpenBLAS 0.3.32, conda OpenBLAS 0.3.34, MKL 2026.1 and AOCL 5.3.0
  (perm identical), against the `1e-8` house tolerance.

## Follow-ups

- PR (owner instruction pending). On LU merge: `git rebase main`
  (adjacent-line insertions only).
- `schur` remains deferred; restart from `BACKUP-GRILL-R1-QUESTIONS-schur-ldl.md`
  and the memory note `rstsr-schur-ldl-plan.md`.
- The rstsr-agents `coauthor.sh` script lacks the `DeepSeek Harness` agent
  entry (the SKILL.md table has it); flag to the owner, not fixed here.

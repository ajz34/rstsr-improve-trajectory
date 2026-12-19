# Phase 3 group L2: writer notes

Writer: `phase3-l2-writer` (MiniMax-M4), branch `261217/docs-revamp`, base
`0ae9b915`. No commit, push, rebase or fetch was performed. Nothing outside the
owned file set was edited in `rstsr` (see "Files").

## 1. Scope and sub-batches

L2 covers eight families and their associated types:

- A: `eig`, `eigvals` (types `EigResult`, `EigSide`, `Homogeneous`)
- B: `svd`, `svdvals` (types `SVDResult`, `SVDArgs_` / `SVDArgs`)
- C: `lstsq`, `matrix_rank`, `pinv` (types `LstsqResult`, `PinvResult`,
  `PinvRtol`, `MatrixRankRtol`)
- D: `schur` (type `SchurResult`)

Each sub-batch had one read-only scout and one documentation-code worker, all
nested `deepseek-account/deepseek-flash` at reasoning effort `high`.

| Agent | Role | Report |
| --- | --- | --- |
| `l2-scout-a` | source/device/test/reference facts, batch A | `L2-SCOUT-A.md` |
| `l2-scout-b` | fresh SVD evidence pack, batch B | `L2-SCOUT-B.md` |
| `l2-scout-c` | source/device/test/reference facts, batch C | `L2-SCOUT-C.md` |
| `l2-scout-d` | `schur` facts plus the eight-family device matrix | `L2-SCOUT-D.md` |
| `l2-docode-a` | `doc_draft` tests + real output, batch A (38 tests) | `L2-DOCODE-A.md` |
| `l2-docode-b` | `doc_draft` tests + real output, batch B (36 tests) | `L2-DOCODE-B.md` |
| `l2-docode-c` | `doc_draft` tests + real output, batch C (34 tests) | `L2-DOCODE-C.md` |
| `l2-docode-d` | `doc_draft` tests for `schur` (9 tests) plus a compiled form inventory for all eight families | `L2-DOCODE-D.md` |

All eight completed. The writer authored every docstring; the workers produced
tests, asserted outputs and candidate example blocks only. The stopped
preliminary root-run SVD scout was not used as evidence.

## 2. Files

In `rstsr-linalg-traits`:

- `src/docs/{eig,eigvals,svd,svdvals,lstsq,matrix_rank,pinv,schur}.md` (new)
- `src/traits_def.rs`: the `docs` column of the three `duplicate!` tables for the
  eight families (anchor `include_str!`, `_f` and trait minimal), and the doc
  comments of `EigResult`, `EigSide`, `Homogeneous`, `SVDResult`, `SVDArgs_`,
  `SVDArgs`, `LstsqResult`, `PinvResult`, `PinvRtol`, `MatrixRankRtol`,
  `SchurResult`
- `tests/doc_draft/{eig,eigvals,svd,svdvals,lstsq,matrix_rank,pinv,schur}.rs`
  (new), `tests/doc_draft.rs` (wiring)
- `tests/tracking/doc_coverage.csv`, `tests/tracking/linalg_differences.md`

The workers used temporary test targets (`tests/tmp_l2{a,b,c,d}.rs` and probe
variants); all of them were deleted before integration.

## 3. Decisions taken by the writer

- **Wiring**: one script rewrote each family's row in all three tables, keeping
  the original column alignment, so the three tables stay in step. The `_f` and
  trait rows carry the anchor title plus a `See also` pointer.
- **Overload labels** recorded in `doc_coverage.csv`: `O2` for `eig`, `eigvals`,
  `svd`, `svdvals`, `lstsq` and `pinv`; `O1` for `matrix_rank` (a tolerance
  parameter with several spellings and no result-kind change); `O0` for `schur`.
  Ownership is recorded as a secondary `O5` for `eig`, `lstsq` and `schur`,
  whose inputs are scratch.
- **Order notices**: every family takes the warning div. `matrix_rank` states the
  batch-shape consequence instead of an eigenvalue axis, and its paired example
  uses a shape (`[2, 2, 3]`) that holds two 2x3 matrices under `RowMajor` and
  three 2x2 matrices under `ColMajor`, so the two modes are visibly different.
- **Examples**: Faer where it implements the form, OpenBLAS for BLAS-only forms
  (`eig` sides, generalized and homogeneous; `svd` builder; `lstsq`; `pinv`
  three-argument form; `schur`), with the device named in the prose. Every
  displayed line is asserted as a string in a `doc_draft` test.
- **Device-specific numerical facts are stated per device** instead of as one
  rule: the complex `vt` convention of `svd`, the eigenvector normalization of
  `eig`, and the in-place consumption of a wide mutable `a` in `lstsq`.
- **No error message text is published**: the bodies differ per device and carry
  a `path:line` prefix, so the docstrings state the conditions and the error
  kinds only.

## 4. Uncertainties and conservative treatment

| ID | Item | Evidence | Treatment |
| --- | --- | --- | --- |
| U1 | CUDA/HIP behavior | source and existing CUDA/HIP tests only; no GPU run | Device-support and failure text for CUDA/HIP is source-derived; nothing is claimed as GPU-verified |
| U2 | CPU BLAS devices other than OpenBLAS | same symlinked `blas_impl` source | Listed together with OpenBLAS; only OpenBLAS was run |
| U3 | Faer complex `vt` is `Vᵀ`, not `Vᴴ` | source plus `doc_svd_complex_faer` / `doc_svd_complex_openblas` | Documented as a device-specific reconstruction (`A = U diag(s) conj(vt)` on Faer); logged as an open bug, not fixed |
| U4 | Faer skips the tolerance-shape comparison for an unbatched zero-size input | source; probe only | Stated on `PinvRtol`, `MatrixRankRtol` and in `pinv.md`; no stronger claim |
| U5 | CPU BLAS consumes a wide in-order mutable `a` in `lstsq` | source; the shared CPU test covers only the tall case | Stated as the CPU rule with CUDA/HIP named as the exception (tested there) |
| U6 | `eig` "largest component real" | LAPACK documentation; not pinned by a test | Scoped to the CPU BLAS standard eigenvectors and worded as LAPACK's rule |
| U7 | `eigvals` versus `eig` rounding | same driver with the eigenvector flags off on CPU/CUDA/HIP; Faer uses its own entry point | Stated as agreement up to rounding, never bitwise |
| U8 | Zero-size SVD slices | `doc_svd_refusals`, `doc_svdvals_zero_size_orders_openblas` | The docs say the LAPACK call is skipped but the driver name is still validated, and that Faer runs its own routine |
| U9 | `rtol = 0` on a rank-deficient matrix | Faer gives rank 1, OpenBLAS rank 2 | No exact rank is promised for a zero tolerance |
| U10 | An owned `eig` input is copied, not overwritten | source (`to_dyn` view); the module comment says "may be overwritten" | The docs state the contract (consumed, currently copied) rather than the stale comment |
| U11 | Homogeneous `NaN` form | per-slice decision in source; SciPy decides over the stack | Stated as a per-slice decision with the SciPy difference named |
| U12 | Mixed-dtype generalized `eig` pair | compile error in the probes | Not documented as a run-time `DeviceMismatch`; the docs keep the device check as a shape/device condition |
| U13 | `schur` real 2x2 block eigenvalues | source and `doc_schur_printed_openblas` | The docs no longer say the eigenvalues of a 2x2 block sit on its diagonal |

## 5. Out-of-scope findings for main

- `rstsr-linalg-traits/src/blas_impl/eig.rs:17-19`: "SciPy casts them to a real
  dtype when a real input has a real spectrum" is stale since SciPy 2.0.0; NumPy
  also always returns complex.
- `rstsr-linalg-traits/src/blas_impl/eig.rs:35-39` and
  `src/ref_impl_blas.rs:378-382`: an owned input is described as possibly
  overwritten; the current implementation copies it.
- `rstsr-linalg-traits/src/blas_impl/svd.rs:13-15` and
  `src/blas_impl/svdvals.rs:13-15`: "A mutable reference handed to this function
  directly is factored in place" no longer holds for the SVD path, which passes
  `a.view()` to the driver.
- `rstsr-linalg-traits/src/prelude.rs`: `PinvResult` is not exported through
  `rstsr_structs` (and therefore not through `rstsr::prelude::linalg`), while
  `tests/tracking/doc_coverage.csv` and the cheatsheet treat it as user-facing.
  The docstrings link it inside the crate and no example names it.
- `rstsr/src/docs/cheatsheet_linalg.md`: there is no `lstsq` row.
- The Faer complex `vt` behavior (U3) is a code issue, not a documentation one.
- Module-floor rows still `todo`/`partial` and outside the writer's file scope:
  `module:src/lib.rs`, `module:src/prelude.rs`, `module:src/prelude_dev.rs`,
  `module:src/ref_impl_blas.rs`, `module:src/faer_impl/mod.rs`.

## 6. Validation

- `RSTSR_DEV=1 RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --test "*" --release --features faer -- --test-threads=1`:
  `doc_draft` 294 passed, `mod` (faer function tests) 70 passed.
- `RSTSR_DEV=1 RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --doc --release --features faer -- --test-threads=1`:
  75 passed.
- `cargo doc -p rstsr-linalg-traits --no-deps --features faer`: built with no
  warning.
- `cargo fmt --all -- --check`: clean after `cargo fmt -p rstsr-linalg-traits`.
- `git diff --check`: clean.

All five gates were re-run after the review-fix pass of section 8 with the same
counts (294 / 70 / 75) and the same clean rustdoc, fmt and diff results.

## 7. Verification of the displayed output

A script compared every `// ` line inside the rustdoc blocks of the eight
docstrings with the string literals of the matching `doc_draft` file. After the
writer added five `doc_*_docstring_lines_*` tests and one paired-order
`matrix_rank` test, every displayed line is asserted as a whole string in the
corresponding `doc_draft` file.

## 8. Review-fix pass (2026-12-19)

Inputs: `PHASE3-L2-SEMANTIC-REVIEW.md` (GLM-5.4) and
`PHASE3-L2-READABILITY-REVIEW.md` (Kimi K3.1 Pro). All findings were fixed in the
same checkout; no new agent was spawned and no new test was needed (every fix is
prose, a registry string, or a test comment).

### Semantic findings

| ID | Fix |
| --- | --- |
| M1 | `SchurResult.t` (`src/traits_def.rs`): a complex form carries the spectrum on the diagonal; in a real form a 1x1 block holds its eigenvalue on the diagonal and a 2x2 block `[[a, b], [c, a]]` holds the conjugate pair `a ± i·√(-b·c)`, which is not read off the diagonal. The anchor keeps its detailed warning |
| M2 | `pinv.md`: only NumPy and the Array API are relative-only; SciPy takes `atol` and `rtol` with the same `atol + rtol * s_max` cutoff as `pinv((a, atol, rtol))` |
| M3 | `svd.md`: removed the CuPy driver claim (`cupy.linalg.svd` has no driver argument) |
| M4 | `lstsq.md`: the CUDA/HIP `info != 0` path (NaN fill plus a poison record) is now separated from the `info == 0` invalid-`S` guard (`NaN` `x`, `rank = 0`, no poison record) |
| L1 | `eig.md` / `eigvals.md`: SciPy's spectrum was always complex; the 2.0.0 change concerns the eigenvectors |
| L2 / N1 | `Homogeneous`: the "(BLAS devices only)" qualifier is gone; availability (CPU BLAS plus CUDA/HIP, none on Faer) is stated once |
| L3 | Verbatim SciPy signatures in `schur.md`, `lstsq.md` and the registry: `schur(a, output='real', lwork=_NoValue, overwrite_a=False, sort=None, check_finite=True)` and `lstsq(a, b, cond=None, overwrite_a=False, overwrite_b=False, check_finite=True, lapack_driver=None)` |
| L4 | Registry test names corrected to `doc_eig_side_forms_openblas` and `doc_schur_refusals_openblas` (all 57 cited names now resolve) |
| L5 / N3 | `schur.md` lost its sole-form `# Call forms` section (folded into the opening prose); `matrix_rank.md` keeps the bare call in prose and moves the tolerance spellings to a parameter-local `Overloads:` bullet that delegates to `MatrixRankRtol`. The CSV labels stay `O0` and `O1` |
| L6 | `matrix_rank.md`: a non-finite input usually makes the driver fail; a non-finite singular value that comes back instead counts nothing and gives rank `0` (no guarantee claimed) |
| L7 | `lstsq.md`: SciPy refuses a negative `cond` with `ValueError`, while RSTSR forwards a degenerate `rcond` on CPU BLAS and clamps it on CUDA/HIP |
| L8 | `tests/doc_draft/eig.rs` and `eigvals.rs` comments: an owned input is "consumed (copied)", not scratch |
| L9 | `lstsq.md`: a slice with `M, N > 0` and `K = 0` runs the driver on every implementing device, with the CPU `?GELSD` call padding the right-hand side to one column |
| L10 | `eig.md` / `eigvals.md`: "The result never aliases an input; still, treat every mutable input as destroyed." |

### Readability findings

| ID | Fix |
| --- | --- |
| N2 | `pinv.md`: both SciPy links use `scipy/reference/generated` |
| N4 | `eig.md`, `svd.md`, `lstsq.md` Returns: the repeated field shape and dtype inventories are gone; the result kind, the fresh allocation and the unusual distinctions (Homogeneous rank, full/thin, vector right-hand side) stay, with the detail delegated to the result type |
| N5 | `lstsq.md` and `schur.md`: the `?GELSD` and `?GEES` (`SORT = 'N'`) accordance labels are inline links to the Netlib LAPACK documentation landing page; no version pin is inferred from the URL |

### Signature note

The pinned SciPy source (commit `dcd1437`, `scipy/linalg/_decomp_schur.py:32-33`)
spells the `schur` default `lwork=_NoValue`, while the review's runtime check on
SciPy 1.18.1 shows `lwork=None`. Both pages and the registry quote the pinned
source verbatim and add that `lwork` is deprecated since SciPy 2.0.0 and that
1.18.1 still spells the default `None`.

## 9. Runtime-only log (no documentation change)

- R1 Faer complex `svd` returns `vt = Vᵀ` (`src/faer_impl/svd.rs`), not `Vᴴ`.
  Tracked in `tests/tracking/linalg_differences.md` as an open bug; the pages
  state the device-specific reconstruction.
- R2 Faer `pinv_f` can panic inside the fallible entry on a non-finite singular
  value: `src/faer_impl/pinv.rs:44` folds `s_max` with
  `partial_cmp(b).unwrap()`, whereas the CPU BLAS devices and CUDA/HIP return a
  rank of `0`. A `_f` function that panics instead of returning `Err` breaks the
  anchor/`_f` split. No runtime edit was made and no undocumented guarantee is
  published; the pages describe only the tolerance and rank rules.
- R3 `svdvals` refuses the builder's own default (`full_matrices = Some(true)`),
  so every `svdvals` builder call must spell `.full_matrices(None)`. Documented.
- R4 An owned input is copied by `eig`/`eigvals` and consumed in place by
  `lstsq` and `schur`. Documented per family.
- R5 `PinvResult` is not exported through `src/prelude.rs`, so it is not
  reachable as `rstsr::prelude::linalg::PinvResult`. Still open for main.

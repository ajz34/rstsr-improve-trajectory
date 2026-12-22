# Phase 3 L2 readability review

Scope: all eight new anchor documents and their associated type/builder documents at base `0ae9b915` plus the current uncommitted changes. The review covers canonical call forms against the public implementations, duplication and detail ownership, progressive disclosure, examples and per-mode coverage, device prose, headings/links/panics/accordance, builder naming, and proportionate lengths. RSTSR was read-only. No independent numerical audit or test rerun was performed; the writer's recorded validation is 294 doc_draft tests, 70 integration tests, 75 doctests, and clean rustdoc/fmt/diff checks.

## Critical

None.

## Major

### M1. `SchurResult` contradicts the anchor about real 2x2 blocks

`rstsr-linalg-traits/src/traits_def.rs:1348-1350` says that the eigenvalues "sit on the diagonal of `t`, in the 1x1 blocks and in the 2x2 blocks of a real form." The anchor gives the opposite, necessary warning at `rstsr-linalg-traits/src/docs/schur.md:8-10`: the eigenvalues of a real 2x2 block are not the diagonal entries of that block. A reader who reaches the field through the result type can therefore extract the wrong values, and the two newly written surfaces do not present one coherent contract.

**Fix direction:** keep the anchor's explanation and rewrite the `SchurResult.t` bullet to say that a 1x1 diagonal block is a real eigenvalue, while each real 2x2 diagonal block represents a complex-conjugate pair whose values must be computed from the whole block rather than read from its diagonal. Retain the more explicit anchor wording; do not weaken both pages to a vague reference to diagonal blocks.

## Minor

### N1. `Homogeneous` calls itself BLAS-only and then lists CUDA/HIP

`rstsr-linalg-traits/src/traits_def.rs:372-375` labels the marker "(BLAS devices only)", but `traits_def.rs:391-393` says it is implemented by CPU BLAS devices and CUDA/HIP. The anchors consistently distinguish CPU BLAS from CUDA/HIP (`rstsr-linalg-traits/src/docs/eig.md:112-120` and `eigvals.md:92-98`), so the opening qualifier reads as a contradiction rather than useful shorthand.

**Fix direction:** remove "(BLAS devices only)" from the summary and leave availability to the existing later paragraph, or replace it with the accurate CPU BLAS plus CUDA/HIP scope. One availability statement is enough.

### N2. Both `pinv` SciPy links have a malformed path

`rstsr-linalg-traits/src/docs/pinv.md:202` and `pinv.md:229` use `https://docs.scipy.org/doc/scipy.reference/generated/scipy.linalg.pinv.html`. The path segment is `scipy.reference` instead of `scipy/reference`, unlike the other SciPy links in this package.

**Fix direction:** change both occurrences to `https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.pinv.html`. No prose change is needed.

### N3. The recorded `O0` and `O1` pages use unnecessary call-form sections

The coverage record assigns `overload=O0` to `schur` and `overload=O1` to `matrix_rank` (`rstsr-linalg-traits/tests/tracking/doc_coverage.csv:45,48`), but:

- `rstsr-linalg-traits/src/docs/schur.md:34-39` spends a `# Call forms` section on the sole `schur(a)` form and then states that there is no second form.
- `rstsr-linalg-traits/src/docs/matrix_rank.md:27-35` promotes one tolerance parameter's scalar/tensor/`()`/`None` spellings to a full `# Call forms` section, then repeats their dtype/device/broadcast rules in Parameters at `matrix_rank.md:45-49`.

This is not an overload-completeness failure. It is a mismatch with the selected adaptive patterns: `O0` needs no overload section, and `O1` uses a parameter-local `Overloads:` presentation when that is clearest. The simpler L1 pages, such as `det.md:23-40`, show the intended `O0` shape.

**Fix direction:** remove Schur's `# Call forms` heading and fold the unsorted/no-builder facts into the opening prose or Parameters. For `matrix_rank`, keep the bare call in the opening prose and put the accepted `rtol` spellings in an `Overloads:` sub-bullet under `rtol`, linking [`MatrixRankRtol`] for their detailed checks. Preserve every accepted spelling; remove only the extra structural layer and repetition.

### N4. Three Returns sections repeat field contracts owned by result types

The following anchors link the result type and then repeat the field shapes/dtypes that the linked type already owns:

- `rstsr-linalg-traits/src/docs/eig.md:89-101` duplicates `rstsr-linalg-traits/src/traits_def.rs:198-218`.
- `rstsr-linalg-traits/src/docs/svd.md:65-77` duplicates `rstsr-linalg-traits/src/traits_def.rs:1105-1116`.
- `rstsr-linalg-traits/src/docs/lstsq.md:64-76` duplicates `rstsr-linalg-traits/src/traits_def.rs:737-751`.

The unusual return-kind distinctions are useful, but the second field-by-field shape inventory is not. The finalized L1 pattern at `rstsr-linalg-traits/src/docs/lu.md:45-49` and `qr.md:46-50` is more direct. `pinv.md:56-62` is already a good local example: it retains the surprising stack-maximum rank rule while delegating the field-shape detail.

**Fix direction:** in each anchor's Returns, name the result, fresh allocation/non-aliasing, and any especially important result-kind distinction, then delegate the full shapes, dtypes, and conversions to the linked result type. Keep the general matrix-axis consequence in the order notice and examples. Do not remove the `Homogeneous`, full/thin, or vector-right-hand-side teaching examples; they carry the behavior more effectively than the repeated lists.

### N5. The two explicit LAPACK accordance entries are not links

`rstsr-linalg-traits/src/docs/lstsq.md:254` has `- LAPACK: ?GELSD`, and `rstsr-linalg-traits/src/docs/schur.md:182` has `- LAPACK: ?GEES with SORT = 'N'`. Both name the routine precisely, but neither supplies the inline link used by the other accordance entries and required for external references. The LAPACK line is also visually easy to mistake for an unlinked placeholder.

**Fix direction:** make the routine labels inline links to the appropriate Netlib LAPACK documentation. For the generic `?` spelling, link the real and complex routine pages or a suitable LAPACK documentation landing page while retaining the exact routine names and `SORT = 'N'` qualification. Do not infer a semantic version pin from the navigation URL.

## Checks that passed

- **Canonical forms and overload completeness:** the eight `# Call forms` inventories cover the public semantic forms checked in the CPU BLAS, Faer, and CUDA implementations. In particular, `eig` includes the enum/string/flag side spellings and all standard/generalized homogeneous combinations; `eigvals` has all four forms; SVD distinguishes bare/tuple calls from the builder and built record; `svdvals` requires `full_matrices = None`; `lstsq` has exactly the two- and three-argument forms; `matrix_rank` includes scalar, tensor, `()`, and `None`; `pinv` distinguishes the universal three-argument form from the Faer-only two-argument form; and Schur has one form. No second overload table or legacy overload list duplicates these enumerations.
- **Builder alias versus built record:** `rstsr-linalg-traits/src/traits_def.rs:1156-1184` gives `SVDArgs_` the built-record role, borrowed lifetime, required/default fields, and build-time versus run-time behavior. `traits_def.rs:1202-1237` clearly identifies `SVDArgs` as the alias of generated `SVDArgs_Builder`, delegates field detail to `SVDArgs_`, and provides a purposeful runnable builder example. The anchors use the same distinction consistently.
- **Progressive disclosure:** difficult behavior is generally introduced in a useful order. `eig` starts with the default right-eigenvector call, then sides and order, and moves homogeneous/generalized material to Elaborated examples. SVD demonstrates full, thin, and stacked/order behavior without forcing its builder example into the anchor. `lstsq` separates the common tall solve, vector right-hand side, paired order, and wide/minimum-norm case. These examples teach distinct behavior and should not be flattened into a syntax-per-overload gallery.
- **Per-mode coverage:** every order-dependent anchor has a visible RowMajor/ColMajor example. The examples expose changed matrix/result axes or batch interpretation rather than merely changing a device setting. The `matrix_rank` example at `matrix_rank.md:105-133` is especially effective because the same shape produces different matrix slices and different result lengths.
- **Generated variants and headings:** the `_f` functions and dispatch traits have minimal title-plus-anchor docs. Every anchor has the applicable warning, Device support, Panics with a fallible pointer, Examples, Notes of API accordance, and See also sections in a consistent order. External and internal links otherwise follow the established backticked style.
- **Device prose and length:** device sections generally state implemented forms and caller-visible restrictions directly without capability matrices or CI inventories. Lengths from 191 to 362 lines are broadly justified by the number of numerical conventions and behavior-specific examples. The targeted duplication fixes above are preferable to a uniform shortening pass.
- **Dash check:** none of the eight new anchor documents adds an em dash or en dash. The remaining em dashes in the touched associated-type region were already present at the base.

## Overall style verdict

**Revision needed for one Major cross-page contradiction; otherwise strong, comprehensive, and cohesive.** The package preserves all semantic call forms, gives every order-dependent family meaningful per-mode examples, stages the difficult eigen/SVD/least-squares material well, and handles the SVD builder alias and built record clearly. The remaining work is bounded: correct the Schur result wording, repair the two SciPy URLs, align the `O0`/`O1` presentation with the selected patterns, remove repeated result-field inventories, and link the LAPACK accordance entries. No broad rewrite or reduction of the advanced examples is warranted.

## Delta re-review

All findings are resolved in the current uncommitted changes:

- M1: `traits_def.rs:1343-1350` now distinguishes complex diagonal eigenvalues, real 1x1 blocks, and real 2x2 blocks, explicitly saying that the 2x2 pair is not read from the diagonal. This is consistent with `schur.md:8-10`.
- N1: `traits_def.rs:372-392` no longer calls `Homogeneous` BLAS-only and states CPU BLAS plus CUDA/HIP availability once.
- N2: both SciPy URLs at `pinv.md:202` and `pinv.md:231` now use `doc/scipy/reference/`.
- N3: Schur's sole call is concise opening prose at `schur.md:12-13`, with Parameters following the order notice. `matrix_rank.md:38-44` now uses the parameter-local `Overloads:` presentation while preserving every spelling and linking the tolerance type.
- N4: `eig.md:89-100`, `svd.md:65-73`, and `lstsq.md:64-72` now delegate detailed field shapes, dtypes, and conversions to their result types. They retain only the useful generalized/homogeneous, full/thin/builder, and vector-right-hand-side distinctions. No immediate duplication regression was introduced.
- N5: `lstsq.md:252` and `schur.md:180` now provide inline Netlib LAPACK links while retaining the routine names and Schur sorting qualification.

**Delta verdict: PASS. No Critical or Major readability blocker remains, and no new Minor issue is required.** Validation remains the writer/main-reported 294 doc_draft + 70 integration + 75 doctests; this targeted read-only pass did not rerun them.

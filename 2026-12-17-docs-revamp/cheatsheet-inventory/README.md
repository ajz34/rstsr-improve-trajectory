# Cheatsheet inventory index

Status: **read-only trajectory evidence for the cheatsheet redesign, 2026-12-17. No book rewrite is authorized.** The raw inventory
stays in this task directory and must not be copied into the book or into public prose. Design brief:
[../CHEATSHEET-REDESIGN.md](../CHEATSHEET-REDESIGN.md). Presentation mock: [../CHEATSHEET-MOCK.md](../CHEATSHEET-MOCK.md).

## 1. Artifacts

| File | Contents | Counts |
| --- | --- | --- |
| [core-exports.csv](core-exports.csv) | Mechanical export inventory for `rstsr-core` and the `rstsr` facade, non-linalg | 1062 export rows |
| [core-idiom.md](core-idiom.md) | NumPy-led family map, book candidates, contradictions, unverified claims, maintainer decisions | 165 family-map rows in 11 subsections; 25 candidates (BC-01 to BC-25) |
| [linalg-exports.csv](linalg-exports.csv) | Export inventory for `rt::linalg`, `rt::sci`, `rt::tblis`, `rt::dlpack`, and CUDA/HIP linalg-relevant extensions | 388 export rows |
| [linalg-idiom.md](linalg-idiom.md) | Family map for all linalg functions, candidates, contradictions, unverified items, maintainer decisions | 38 function families; 20 primary candidates (C01 to C20) plus 2 secondary (`ldl`, `schur`) |

The two reports carry the row-level evidence. This index summarizes them and does not repeat the rows.

## 2. Baseline and references

- RSTSR baseline: `7e88c4fc3d8bef4d150ee8772d04df7e26bfd95f` (2026-12-17), book metadata `0.11.0-alpha.1`.
- NumPy reference: `v2.5.2` (`48fecee545`).
- SciPy reference: `2.0.0.dev0` (`791ccf2df0`). RSTSR does not pin a SciPy version, and the core inventory did not use SciPy.
- Both passes were read-only: no build, test, Python parity, or conformance run was performed.

## 3. How to read the evidence grades

| Grade | Meaning in these artifacts |
| --- | --- |
| E0 | Export or symbol presence at a public path |
| E1 | Documented behavior in rustdoc, canonical pages, the book, or a registry |
| E2 | An in-repo RSTSR test artifact exercising the item exists |
| E3 | Python reference or parity/conformance artifact evidence |
| E4 | Backend-specific test artifact, for example CUDA/HIP entry rows |

Every grade records artifacts that exist in the tree and were read. No `cargo test`, `pytest`, parity, or conformance run was
executed, so E2, E3, and E4 mean an artifact exists, not that it passed. E0 never proves semantic support, and a row can be E0
only.

**The grades are internal review aids.** They are not required for publication, they are not a gate for book rows, and they must
not appear in the book as labels or badges. The book cheatsheet and the rustdoc pages are different document types: the book is not
a subset of the canonical pages, and a book row does not require a canonical Markdown row, a Rust test, or a parity block.

## 4. Scope and interpretation limits

Core inventory:

- Family rows are evidenced at base-name level. Per-variant coverage is uneven: several `_f`, `ext_*`, and `_with_output` forms,
  the native bitwise operator surface, and `log_add_exp` have no test found.
- The canonical cheatsheet has 102 data rows against 12 cheatsheet test functions and 10 parity blocks, so a green parity run would
  not prove page coverage.
- `not-found` verdicts are scoped searches over prelude exports, method surfaces, and the nearest family. They are not proof of
  absence.
- Device entry-row sources exist (E4) but were not run, and GPU and BLAS hosts were not contacted.
- The book page and the canonical pages drift on nested lists, `zeros_like`, `broadcast_arrays`, `astype`, and the `allclose` rows.

Linalg inventory:

- All 38 functions carry static E0 to E3 evidence; 25 CUDA/HIP entries add static E4.
- 21 of the 38 functions have no canonical cheatsheet test or parity block.
- The stated baseline is `DeviceFaer` + `linalg` + row-major. Seven functions are not on faer, thirteen are CPU-BLAS-only, and the
  builder and in-place writeback forms are backend-selective.
- The pinned SciPy 2.0 removed `matrix_rank`, `slogdet`, and `matrix_power` from `scipy.linalg`; RSTSR pins no SciPy version.

Candidate rows:

- Core `BC-*` and linalg `C*` rows are selection suggestions, not approvals. Their statuses are recommendations for a redesigned
  page, not API guarantees, and one candidate may expand into two or three physical table rows.
- The core report marks BC-02, BC-06, and BC-18 as contradiction-resolving, BC-14 and BC-22 as needing a maintainer decision first,
  and BC-25 as needing re-verification before publication.

## 5. Issue classification

Nothing below is presented as an established defect unless it is a documentation statement that contradicts the repository.

### (a) Book or canonical documentation corrections

These are documentation statements that contradict the repository. See [core report section 5](core-idiom.md#5-contradictions-gaps-and-unverified-claims)
and [linalg report section 6](linalg-idiom.md#6-contradictions-and-stale-claims).

### (b) Possible runtime or API defects requiring separate diagnosis

These are candidate issues for separate triage. They are not proven defects and are not cheatsheet work.

See [core report section 5](core-idiom.md#5-contradictions-gaps-and-unverified-claims) and
[linalg report section 6](linalg-idiom.md#6-contradictions-and-stale-claims).

### (c) Unverified leads and possible false alarms

These leads are not verified and may be false alarms. See [core report section 6](core-idiom.md#6-unverified-claims-and-open-questions)
and [linalg report section 7](linalg-idiom.md#7-unverified--needs-runtime-or-reference-work).

## 6. Boundaries

- No book rewrite is authorized, and this index plus the four artifacts stay in the trajectory task.
- The evidence grades are internal review aids only, not a publication requirement and not shown to readers.
- The book cheatsheet is not a subset of the canonical rustdoc pages, and book rows do not require canonical rows, tests, or parity
  blocks.

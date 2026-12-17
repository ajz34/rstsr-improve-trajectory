# NumPy/SciPy cheatsheet mock: Creation group exemplar

Status: **proposed for maintainer approval, 2026-12-17. No book rewrite is authorized.** This is a presentation mock kept in the
trajectory task. Design brief: [CHEATSHEET-REDESIGN.md](CHEATSHEET-REDESIGN.md). Inventory evidence index:
[cheatsheet-inventory/README.md](cheatsheet-inventory/README.md).

## 1. Purpose and document types

Show the proposed table style for the book's NumPy/SciPy migration cheatsheet, using the Creation group as the exemplar.

The book cheatsheet and the rustdoc pages (`api_specification`, `array_api_standard`, `cheatsheet`) are different document types.
The book is the entry point a reader uses; the rustdoc pages carry detailed semantics. Book rows do not need to exist in the rustdoc
pages, and adding a book row does not require a canonical Markdown row, a Rust test, or a Python parity block. The review standard
for the book is a lightweight correctness and consistency pass, not a parity contract. Readers see no evidence grades or badges.

## 2. Assumptions block (proposed page intro)

- `use rstsr::prelude::*;` is in scope.
- Examples pass `&device` explicitly where the call requires it. The device is a Rust value, not a keyword argument.
- Proposed baseline, subject to maintainer approval: `DeviceFaer` with the `linalg` feature and row-major device order unless a
  row says otherwise.
- Most functions have a fallible twin: `foo` panics, `foo_f` returns `rt::Result`.

## 3. Three surprises for NumPy users (proposed page intro)

1. Many calls take a tuple argument group instead of keyword arguments, for example `rt::full(([2, 3], 7, &device))`.
2. `%` is matrix multiplication. Remainder is `rt::rem`, and `%=` is elementwise remainder.
3. Ownership, layout, and device are part of the call. `&a` versus `a`, row-major versus column-major, and the device type can
   change validity, cost, or result order.

## 4. Status text (optional, used only where it helps)

| Text | Meaning |
| --- | --- |
| different | same operation, different spelling or argument passing |
| conditional | depends on a feature, backend, layout, or dtype |
| not available | no supported equivalent was found in the inventoried scope |
| RSTSR extra | RSTSR-only operation with no direct NumPy counterpart |
| decision pending | shown only to mark an open maintainer decision |

Rows without status text need no caveat beyond the assumptions block. The status column is optional; a blank cell is normal.

## 5. Creation exemplar (style demonstration only)

| NumPy | RSTSR | Status/caveat |
| --- | --- | --- |
| `np.array(l)`, `np.asarray(l)` | `rt::asarray((l, &device))`, `rt::asarray((&l, &device))` | different: `&device` is explicit; `&l` borrows and gives a view |
| `np.array(l)` (no device argument) | `rt::asarray(vec)` | conditional: device-optional form uses `DeviceCpu` |
| `np.zeros(shape)`, `np.ones(shape)` | `rt::zeros(([2, 3], &device))`, `rt::ones(([2, 3], &device))` | |
| `np.full(shape, 7)` | `rt::full(([2, 3], 7, &device))` | |
| `np.eye(3)` | `rt::eye((3, &device))` | different: `k` defaults to `0`; a nonzero offset needs `(r, c, k, &device)` |
| `np.identity(3)` | `rt::eye((3, &device))` | different: no separate `identity` name |
| `np.arange(6.0)` | `rt::arange((6.0, &device))` | half-open `[0, stop)`; full form is `(start, stop, step, &device)` |
| `np.linspace(0.0, 1.0, 5)` | `rt::linspace((0.0, 1.0, 5, &device))` | different: `num` is required |
| `np.zeros_like(a)`, `np.ones_like(a)` | `a.zeros_like()`, `a.ones_like()` | different: methods; the free functions take `&a` |
| `np.tril(a)`, `np.triu(a)` | `a.tril()`, `a.triu()` | different: for an owned `Tensor`, the methods consume and mask in place; `rt::tril(&a)` and `rt::triu(&a)` copy |
| `np.diag(a)` | `a.diag()` | offset via `a.diag(k)` |
| `np.array(3)` | `rt::from_scalar(3.0, &device)` | different: takes a scalar and `&device`; `rt::asarray((3.0, &device))` also yields 0-d |
| `np.array([[1, 2], [3, 4]])` | `rt::tensor_from_nested!([[1, 2], [3, 4]], &device)` | decision pending: user-facing row or development aid |
| `np.fromfunction(f, shape)`, `np.frombuffer(buf)` | (none) | not available: nearest are `map` over `arange`, or `asarray` after reading host data |

Not shown on purpose: safety-sensitive constructors (`empty`, `uninit`) and backend essays. Those stay in API documentation.

### Group link pattern

Each group ends with one line that points to detail instead of repeating it:

> Creation: signatures and overloads in rustdoc for the named `rt::` functions; call patterns in the `cheatsheet` module page;
> Array API coverage and constraints in `array_api_standard`.

Exact link targets are resolved when the page is implemented. Cells stay short and semantics live behind the links.

## 6. Proposed page structure

The full page should be as comprehensive as useful. There is no row limit and no fixed budget. The intended presentation is broad
xtensor-like tables with concise cells, a table of contents, and flexible groups and subgroups. The Creation table above demonstrates
style only; it is not a size target.

Proposed table of contents, with group boundaries and subgroups open to adjustment:

1. Creation (the exemplar above)
2. Indexing and assignment
3. Shape, layout, and broadcasting
4. Elementwise math and reductions
5. Joining, sorting, and searching
6. Dense linear algebra
7. Conditional extras and boundaries
8. Optional surfaces (`sci`, `tblis`, `dlpack`), if the maintainer wants them on this page

## 7. Old content and listings

The current page measures 519 lines with 19 tables, 14 code fences, and 6 listing anchors (design scout measurement). The
maintainer decides how much of it survives:

- which existing tables and prose are reused, moved behind links, or dropped;
- which of the 6 listing anchors are kept, for example one that teaches a migration surprise or supplies executable evidence;
- whether the book's extension rows (`a.offset()`, `a.layout()`, `a.c_prefer()`, `a.f_prefer()`) stay as rows or become links.

## 8. Decisions needed for this mock

1. Table of contents and grouping, including subgroups and whether optional surfaces get their own section.
2. Baseline and optional backend presentation: `DeviceFaer` + `linalg` + row-major as the baseline, and how BLAS, CUDA, HIP, and
   optional features appear (tags, separate columns, or omission).
3. `rt::tensor_from_nested!` status: a user-facing row, or a development aid that stays out of the migration table.
4. Which concise status text is helpful, and where a blank status reads better.
5. Old-content and listing handling (section 7).

Not asked here: a row budget, a fixed column format, or an evidence threshold. The book needs no per-row test evidence.

## 9. Separate issue tracking (not part of this approval)

The inventory README's [issue classification](cheatsheet-inventory/README.md#5-issue-classification) indexes those items separately;
no maintainer decision on them is requested in this mock.

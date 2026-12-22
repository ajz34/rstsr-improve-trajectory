# frag-00: page intro

Status: draft fragment for the approved comprehensive cheatsheet, 2026-12-17. Integrator-owned; other fragments must not edit this
file. The Ref column used in the table fragments and this note are internal and will be stripped before publication.

## Assumptions

- `use rstsr::prelude::*;` is in scope, and `rt::` is the facade alias.
- Examples pass `&device` where the call requires it. Device-optional forms are marked in the row.
- Examples assume device default order `RowMajor`.
- Dense linear algebra rows use `rt::linalg::*` with the `linalg` feature.
- Most functions have a fallible twin: `foo` panics, `foo_f` returns `rt::Result`. Rows show the infallible form.

## Three surprises for NumPy users

1. Many calls take a tuple argument group instead of keyword arguments, for example `rt::full(([2, 3], 7, &device))`.
2. `%` is matrix multiplication. Remainder is `rt::rem`, and `%=` is elementwise remainder.
3. Ownership, layout, and device are part of the call. `&a` versus `a`, row-major versus column-major, and the device type can
   change validity, cost, or result order.

## Status legend (optional column)

| Text | Meaning |
| --- | --- |
| different | same operation, different spelling or argument passing |
| conditional | depends on a feature, backend, layout, or dtype |
| not available | no supported equivalent in the inventoried scope |
| RSTSR extra | RSTSR operation without a direct NumPy/SciPy counterpart |

A blank status means the mapping needs no caveat beyond the assumptions block.

## Table of contents

1. [Creation](#creation)
2. [Indexing and assignment](#indexing-and-assignment)
3. [Shape, layout, and broadcasting](#shape-layout-and-broadcasting)
4. [Elementwise math, comparison, and selection](#elementwise-math-comparison-and-selection)
5. [Reductions and scans](#reductions-and-scans)
6. [Sorting, searching, and set](#sorting-searching-and-set)
7. [Iteration and mapping](#iteration-and-mapping)
8. [Ownership, views, and device conversion](#ownership-views-and-device-conversion)
9. [Dtype, inspection, and printing](#dtype-inspection-and-printing)
10. [Core array-API linear algebra](#core-array-api-linear-algebra)
11. [Einsum](#einsum)
12. [Dense linear algebra](#dense-linear-algebra)
13. [Miscellaneous and optional surfaces](#miscellaneous-and-optional-surfaces)

## Links to resolve during integration

- Installation and first steps.
- Ownership and views.
- Row and column major order.
- API documentation entry points: `api_specification`, `array_api_standard`, and the `cheatsheet` module page.

## Group link pattern

Each group ends with one line that points to detail instead of repeating it. Cells stay short and semantics live behind the
links.

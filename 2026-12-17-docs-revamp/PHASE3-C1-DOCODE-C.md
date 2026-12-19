# PHASE3-C1-DOCODE-C: `doc_draft` output evidence for `asarray`

Status: draft tests written and passing. This worker edited **only**
`rstsr-core/tests/doc_draft/creation/test_asarray.rs` (new file) and
`rstsr-core/tests/doc_draft/creation/mod.rs` (added `pub mod test_asarray;`);
no `src/`, Cargo, other test file, or tracker file was touched outside this
report, and nothing was committed.

- Repository / branch / HEAD: `rstsr` at `261217/docs-revamp`, HEAD `0d6024fa`
  (with other workers' concurrent working-tree changes to `src/` and other
  `doc_draft` files; the test binary compiled the then-current working tree).
- New test modules:
  - `doc_draft::creation::test_asarray::doc_asarray` (cases 1–8 and 10)
  - `doc_draft::creation::test_asarray::doc_asarray_from_tensor` (case 9)
- Commands run (exact, from `/home/a/rstsr_pack/rstsr`):
  1. `cargo test -p rstsr-core --test entry_row_cpu --features "backtrace row_major" --no-default-features -- doc_asarray --test-threads=1 --nocapture`
     - `test result: ok. 10 passed; 0 failed; 0 ignored; 0 measured; 804 filtered out; finished in 0.00s`
  2. `cargo test -p rstsr-core --test entry_row_cpu --features "backtrace row_major" --no-default-features -- doc_ --test-threads=1`
     - `test result: ok. 193 passed; 0 failed; 0 ignored; 0 measured; 621 filtered out; finished in 0.01s`
     (193 includes the 10 new tests; no other test was affected.)
- Notation: strings are shown as they appear in the `assert_eq!` (Rust-escaped
  with `\n`), i.e. the exact `format!(...)` values produced by the
  `println!` lines. Each test also asserts value equality with
  `rt::allclose` against `tensor_from_nested!`.

## Summary

| # | Case / test fn | Printed outputs (values + layout) | Result |
| --- | --- | --- | --- |
| 1 | `doc_asarray::vec_shape_device` | `[[ 1 2 3]\n [ 4 5 6]]`; `Cc` `[2, 3]/[3, 1]` | pass |
| 2 | `doc_asarray::vec_layout_f` | `[[ 1 3 5]\n [ 2 4 6]]`; `Ff` `[2, 3]/[1, 2]` | pass |
| 3 | `doc_asarray::vec_shape_col_default` | `[[ 1 3 5]\n [ 2 4 6]]`; `Ff` `[2, 3]/[1, 2]` | pass |
| 4 | `doc_asarray::vec_bare` | `[ 1 2 3 4 5 6]`; `CcFf` `[6]/[1]` | pass |
| 5 | `doc_asarray::slice_layout` | `[[ 1 2 3]\n [ 4 5 6]]`; `Cc` `[2, 3]/[3, 1]` | pass |
| 6 | `doc_asarray::mut_slice` | `{a:2}`: `[[ 10  2  3]\n [  4  5  6]]`; `{input:?}`: `[10, 2, 3, 4, 5, 6]` | pass |
| 7 | `doc_asarray::subview_layout` | `{a:2}`: `[[  5 12]\n [  7 14]\n [  9 16]]` | pass |
| 8 | `doc_asarray::scalar` | `42`; `CcFf` `[]/[]` offset 0 | pass |
| 9 | `doc_asarray_from_tensor::tensor_order` | values same for `a`/K/C/F; `a` Custom `[8, 24, 1]` offset 10; K Custom `[2, 4, 1]`; C `Cc` `[4, 2, 1]`; F `Ff` `[1, 2, 4]` | pass |
| 10 | `doc_asarray::fallible` | no printed output; `asarray_f` returns `Err` | pass |

All 10 tests pass (10 run, 10 passed, 0 failed). Full `doc_` filter: **193
passed, 0 failed**.

## 1. `doc_asarray::vec_shape_device` — PASS

```rust
let mut device = TESTCFG.device.clone();
device.set_default_order(RowMajor);
let input = vec![1, 2, 3, 4, 5, 6];
let a = rt::asarray((input, [2, 3], &device));
println!("{a}");
println!("{:?}", a.layout());
```

- `format!("{a}")` = `"[[ 1 2 3]\n [ 4 5 6]]"`
- `format!("{:?}", a.layout())` =
  `"2-Dim (dyn), contiguous: Cc\nshape: [2, 3], stride: [3, 1], offset: 0"`
- Both asserted; `rt::allclose(&a, &tensor_from_nested!([[1, 2, 3], [4, 5, 6]], &device), None)` passes.

## 2. `doc_asarray::vec_layout_f` — PASS

```rust
let a = rt::asarray((vec![1, 2, 3, 4, 5, 6], [2, 3].f(), &device));
println!("{a}");
println!("{:?}", a.layout());
```

- `format!("{a}")` = `"[[ 1 3 5]\n [ 2 4 6]]"`
- `format!("{:?}", a.layout())` =
  `"2-Dim (dyn), contiguous: Ff\nshape: [2, 3], stride: [1, 2], offset: 0"`
- Both asserted; `rt::allclose` against `[[1, 3, 5], [2, 4, 6]]` passes.

## 3. `doc_asarray::vec_shape_col_default` — PASS

```rust
device.set_default_order(ColMajor);
let a = rt::asarray((vec![1, 2, 3, 4, 5, 6], [2, 3], &device));
println!("{a}");
println!("{:?}", a.layout());
```

- `format!("{a}")` = `"[[ 1 3 5]\n [ 2 4 6]]"`
- `format!("{:?}", a.layout())` =
  `"2-Dim (dyn), contiguous: Ff\nshape: [2, 3], stride: [1, 2], offset: 0"`
- Both asserted; `rt::allclose` against `[[1, 3, 5], [2, 4, 6]]` passes.

## 4. `doc_asarray::vec_bare` — PASS

```rust
let a = rt::asarray(vec![1, 2, 3, 4, 5, 6]);
println!("{a}");
println!("{:?}", a.layout());
```

- `format!("{a}")` = `"[ 1 2 3 4 5 6]"`
- `format!("{:?}", a.layout())` =
  `"1-Dim (dyn), contiguous: CcFf\nshape: [6], stride: [1], offset: 0"`
- Both asserted; `rt::allclose` against `[1, 2, 3, 4, 5, 6]` passes.

**Note:** the current docstring comment (`asarray.rs:161`) says
`1-Dim (dyn), contiguous: Cc, ...`; the real layout header is `CcFf` (a 1-D
stride-1 layout is both C- and F-contiguous/preferred). The scalar `CcFf`
comment is correct.

## 5. `doc_asarray::slice_layout` — PASS

```rust
let input = &[1, 2, 3, 4, 5, 6];
let a = rt::asarray((input.as_ref(), [2, 3].c(), &device));
println!("{a}");
println!("{:?}", a.layout());
```

- `format!("{a}")` = `"[[ 1 2 3]\n [ 4 5 6]]"`
- `format!("{:?}", a.layout())` =
  `"2-Dim (dyn), contiguous: Cc\nshape: [2, 3], stride: [3, 1], offset: 0"`
- Both asserted; `rt::allclose` against `[[1, 2, 3], [4, 5, 6]]` passes.

## 6. `doc_asarray::mut_slice` — PASS

```rust
let mut input = vec![1, 2, 3, 4, 5, 6];
let mut a = rt::asarray((&mut input, [2, 3].c(), &device));
a[[0, 0]] = 10;
println!("{a:2}");
println!("{input:?}");
```

- `format!("{a:2}")` = `"[[ 10  2  3]\n [  4  5  6]]"`
- `format!("{input:?}")` = `"[10, 2, 3, 4, 5, 6]"`
- Both asserted; `assert_eq!(input, vec![10, 2, 3, 4, 5, 6])` passes.

**Borrow-order caution for the docstring:** `a` holds a mutable borrow of
`input`, so every use of `a` (display, hidden assertions) must occur before
`println!("{input:?}")`. The current docstring already places its hidden
`allclose(&a, ...)` before the input print; keep that order. In the test the
`{a:2}` string assertion is the last use of `a` before printing `input`.

`{a:2}` (width 2) pads each element to two columns; it matches the old
`{a:2?}` comment lines exactly.

## 7. `doc_asarray::subview_layout` — PASS

```rust
let input = (0..30).collect::<Vec<i32>>();
let layout = Layout::new([3, 2], [2, 7], 5).unwrap();
let a = rt::asarray((&input, layout, &device));
println!("{a:2}");
```

- `format!("{a:2}")` = `"[[  5 12]\n [  7 14]\n [  9 16]]"`
- Asserted; `rt::allclose` against `[[5, 12], [7, 14], [9, 16]]` passes.
- Matches the old `{a:2?}` comment lines.

## 8. `doc_asarray::scalar` — PASS

```rust
let a: Tensor<i32, _> = rt::asarray((42, &device));
println!("{a}");
println!("{:?}", a.layout());
```

- `format!("{a}")` = `"42"`
- `format!("{:?}", a.layout())` =
  `"0-Dim (dyn), contiguous: CcFf\nshape: [], stride: [], offset: 0"`
- Both asserted; `assert_eq!(a.shape(), &[] as &[usize])` passes.

**Compile constraint (important for the rewritten docstring):** the untyped
form from the task snippet,

```rust
let a = rt::asarray((42, &device));
println!("{a}");
println!("{:?}", a.layout());
```

does **not** compile: rustc reports `E0282: type annotations needed` with the
note pointing at `a.layout()` (inherent-method resolution needs the scalar
dtype resolved; integer fallback is not applied in time). The existing
in-crate `doc_asarray` unit test only uses `println!("{a:?}")`, which compiles
untyped. Our test adds the annotation `let a: Tensor<i32, _> = ...`, which
compiles and preserves the displayed `42`. A suffixed `rt::asarray((42i32, &device))`
is the equivalent alternative (not separately run in the test). The
docstring snippet must carry one of these annotations/suffixes if it prints
`a.layout()`.

## 9. `doc_asarray_from_tensor::tensor_order` — PASS

```rust
let a_raw = rt::arange((96, &device)).into_shape([4, 6, 4]);
let a = a_raw.i((..2, slice!(2, 6, 2), 2..)).into_transpose([1, 0, 2]);
println!("{a}");
println!("{:?}", a.layout());
// b = rt::asarray((&a, TensorIterOrder::{K,C,F})); println!("{b}"); println!("{:?}", b.layout());
```

Value display is identical for `a`, `b` (K), `b` (C), and `b` (F):

- `format!("{a}")` = `format!("{b}")` =
  `"[[[ 10 11]\n  [ 34 35]]\n\n [[ 18 19]\n  [ 42 43]]]"`
  (each element has a leading space, so the first line is `[[[ 10 11]`).
- `a.layout()` =
  `"3-Dim (dyn), contiguous: Custom\nshape: [2, 2, 2], stride: [8, 24, 1], offset: 10"`
- K `b.layout()` =
  `"3-Dim (dyn), contiguous: Custom\nshape: [2, 2, 2], stride: [2, 4, 1], offset: 0"`
  and `b.stride() == &[2, 4, 1]`
- C `b.layout()` =
  `"3-Dim (dyn), contiguous: Cc\nshape: [2, 2, 2], stride: [4, 2, 1], offset: 0"`
  and `b.stride() == &[4, 2, 1]`
- F `b.layout()` =
  `"3-Dim (dyn), contiguous: Ff\nshape: [2, 2, 2], stride: [1, 2, 4], offset: 0"`
  and `b.stride() == &[1, 2, 4]`

All value displays and all four layout strings are asserted. Each of `a` and
each `b` passes `rt::allclose(..., &rt::tensor_from_nested!([[[10, 11], [34, 35]], [[18, 19], [42, 43]]], &device), None)`.

Dtype/dim preservation of a tensor input:

```rust
let a_copy: Tensor<i32, _, IxD> = rt::asarray(&a);
assert_eq!(a_copy.shape(), a.shape());
assert!(rt::allclose(&a_copy, &expected, None));
```

This passes. Note that `a`'s dimensionality is `IxD`, not fixed `Ix3`:
`.into_shape(...)` and `.i(...)` both return dynamic-dimensional results
(`i` returns `TensorView<'_, T, B, IxD>`). Hence the `3-Dim (dyn)` header.
(The first compile attempt annotated `a_copy` as `Ix3` and failed with
`E0308`/`E0277`; corrected to `IxD`.)

**Notes for the docstring:**
- Display adds a space before every element. For these two-digit values the
  string is `[[[ 10 11]` / `  [ 34 35]]`, not the old debug comment
  `[[[10, 11], [34, 35]]]`.
- For K order the layout reports `contiguous: Custom` (axis order `[2, 0, 1]`
  is neither C- nor F-contiguous); C reports `Cc`, F reports `Ff`. The old
  comments only showed the `shape:` line.
- `a.layout()` is Custom (`stride: [8, 24, 1], offset: 10`).

## 10. `doc_asarray::fallible` — PASS

```rust
assert!(rt::asarray_f((vec![1, 2, 3], [2, 3], &device)).is_err());
```

Passes: `asarray_f` **really errors** for the shape/length mismatch (shape
`[2, 3]` requires six elements, only three supplied). No printed output; the
error is produced by the layout bounds check on construction. No panic.

## Docstring fixes / constraints needed in `src/tensor/asarray.rs` (writer-owned)

1. **First vector example**: old debug comments (`{a:?}` and
   `Cc, shape: ...`) are stale; use the Display/layout strings from case 1.
2. **Bare vector example** (`asarray.rs:161`): layout header `Cc` →
   `CcFf` (case 4). Scalar `CcFf` comment already correct.
3. **Scalar example**: if `.layout()` is displayed, the untyped
   `let a = rt::asarray((42, &device));` fails to compile (`E0282`); use
   `let a: Tensor<i32, _> = rt::asarray((42, &device));` (or `42i32`).
4. **Tensor/view example**: new Display strings have a leading space per
   element (`[[[ 10 11]`, `[ 34 35]]`, `[ 42 43]]]`); the K layout is
   `contiguous: Custom` with stride `[2, 4, 1]`; C is `Cc` `[4, 2, 1]`; F is
   `Ff` `[1, 2, 4]`; `a` is `Custom`, `[8, 24, 1]`, offset 10. `a` has
   dynamic dimensionality `IxD`, so the header is `3-Dim (dyn)`.
5. **`&mut` slice example**: keep all `a` uses before
   `println!("{input:?}")` (mutable borrow lasts until the last use of `a`);
   the `{a:2}` Display lines are exactly the old comment lines.
6. **Sub-view example**: `{a:2}` Display lines are exactly the old
   `{a:2?}` comment lines.
7. The old in-crate unit tests `tests::doc_asarray` and
   `tests::doc_asarray_from_tensor` in `src/tensor/asarray.rs` are untouched
   by this worker; they still use `{a:?}` / `{a:2?}` and have stale comments.

## Files touched

- `rstsr-core/tests/doc_draft/creation/test_asarray.rs` (new)
- `rstsr-core/tests/doc_draft/creation/mod.rs` (added `pub mod test_asarray;`)
- This report: `rstsr-improve-trajectory/2026-12-17-docs-revamp/PHASE3-C1-DOCODE-C.md`

No commit was made.

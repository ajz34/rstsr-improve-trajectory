# PHASE3-C1-DOCODE-B: `doc_draft` output evidence for `tensor/linalg` and `tensor/ext_linalg`

Status: draft tests written and passing. This worker edited **only** six of the
seven owned `rstsr-core/tests/doc_draft/linalg/` test files listed below; no
`src/`, Cargo, tracker, or other test file was touched, and nothing was
committed. `test_outer.rs` needed no change (see §8).

- Repository / branch / HEAD: `rstsr` at `261217/docs-revamp`, HEAD `0d6024fa`
  (with other workers' concurrent working-tree changes to `src/` and other
  `doc_draft` files; the test binary compiled those as-is).
- Scope files (under `rstsr/rstsr-core/tests/doc_draft/linalg/`):
  `test_vecdot.rs`, `test_matmul_doc.rs`, `test_trace.rs`, `test_cross.rs`,
  `test_tensordot.rs`, `test_ext_linalg.rs`; `test_outer.rs` unchanged.
- Command run (exact, from `/home/a/rstsr_pack/rstsr`):
  `cargo test -p rstsr-core --test entry_row_cpu --features "backtrace row_major" --no-default-features -- doc_ --test-threads=1 --nocapture`
- Final result:
  `test result: ok. 183 passed; 0 failed; 0 ignored; 0 measured; 621 filtered out; finished in 0.02s`
  (`entry_row_cpu`, exit code 0). Of those, 28 are `doc_draft::linalg` tests:
  21 pre-existing + 7 new tests, all pass. No compiler warnings.
- Notation: printed blocks below are verbatim `--nocapture` output. Where a
  string matters for an `assert_eq!` it is also shown in Rust escape form.
  Error messages that include a source `path:line` were printed for evidence
  only and are **not** asserted (the line numbers move when docstrings change).

## Summary

| # | File | Test(s) added / extended | Result |
| --- | --- | --- | --- |
| 1 | `test_vecdot.rs` | `doc_vecdot::test_doc_rank_differing_order` (new) | pass |
| 2 | `test_matmul_doc.rs` | `doc_matmul::test_doc` (extended); `doc_matmul::test_doc_col_major` (new); `doc_matmul_from::test_doc_col_major` (new) | pass |
| 3 | `test_matmul_doc.rs` | `doc_matrix_transpose::test_doc` (extended: 2-D and 3-D outputs) | pass |
| 4 | `test_trace.rs` | `doc_trace::test_doc_col_major` (new); `doc_trace::test_doc_empty_and_offset` (new); `doc_trace_with_dtype::test_trace_with_dtype` (new module) | pass |
| 5 | `test_cross.rs` | `doc_cross::test_doc_rank_differing_order` (new) | pass |
| 6 | `test_tensordot.rs` | `doc_tensordot_overload::test_tensordot` (extended: `()` and `(1, 0)`) | pass |
| 7 | `test_ext_linalg.rs` | `doc_ext_matmul::test_doc`, `doc_ext_vecdot::test_doc`, `doc_ext_tensordot::test_doc`, `doc_ext_outer::test_doc` (extended with typed `u16` assertions) | pass |
| 8 | `test_outer.rs` | no change needed | n/a |

## 1. `test_vecdot.rs` — rank-differing free axes and order

### 1.1 `doc_draft::linalg::test_vecdot::doc_vecdot::test_doc_rank_differing_order` — PASS (new, line 71)

RowMajor device, `a = arange(12).into_shape([3, 4])`, `b = arange(24).into_shape([2, 3, 4])`, `rt::vecdot(&a, &b, (1, 2))`:

- `println!("{:?}", result.shape())`: `[2, 3]`
  - assertion: `assert_eq!(format!("{:?}", result.shape()), "[2, 3]");`
- `println!("{result}")`:

```
[[ 14 126 366]
 [ 86 390 822]]
```

  - assertion: `assert_eq!(format!("{result}"), "[[ 14 126 366]\n [ 86 390 822]]");`

ColMajor device, same construction, `let r = rt::vecdot_f(&a_col, &b_col, (1, 2));`:

- `println!("{}", r.is_err())`: `true`
  - assertion: `assert!(r.is_err());`
- extra evidence print `println!("{:?}", r.as_ref().unwrap_err().inner)`:
  `InvalidLayout("rstsr-common/src/layout/broadcast.rs:70: Error::InvalidLayout : Broadcasting failed. : d1 = 3 not equal to d2 = 2")`
- **The ColMajor call is an `Err`**: the free axes are `[3]` and `[2, 3]`; RowMajor
  aligns the trailing axes (`[3]` broadcasts over the first result axis) while
  ColMajor aligns the leading axes (`3` vs `2`), so broadcasting fails.

Existing broadcast example rerun on the **ColMajor** device
(`[[0., 5., 0.], [0., 0., 10.], [0., 6., 8.]]` with `[0., 0.6, 0.8]`, `axes = None`):

- `println!("{result}")`: `[ 3 8 10]`
  - assertion: `assert_eq!(format!("{result}"), "[ 3 8 10]");`
- Identical to the RowMajor printed string, confirming that this particular
  example is order-independent. Its free axes are `[3]` and `[]` (the 1-D operand
  has no free axes), so the alignment rule does not come into play.

## 2. `test_matmul_doc.rs` — matmul and matmul_from

### 2.1 `doc_draft::linalg::test_matmul_doc::doc_matmul::test_doc` — PASS (extended, line 12)

`a = [[1, 2], [3, 4]]`, `b = [[1, 0], [1, 1]]`, `v = [1, 2]`:

- `println!("{ab}")` (2-D `a @ b`):
  ```
  [[ 3 2]
   [ 7 4]]
  ```
  - assertion: `assert_eq!(format!("{ab}"), "[[ 3 2]\n [ 7 4]]");`
- `println!("{av}")` (matrix-vector):
  ```
  [ 5 11]
  ```
  - assertion: `assert_eq!(format!("{av}"), "[ 5 11]");`
- `%` operator (existing assertion): `[[ 3 2]\n [ 7 4]]`
- 1-D inner product (`x = [1, 2, 3]`, `y = [4, 5, 6]`): `32`
  - assertion: `assert_eq!(format!("{d}"), "32");`
  - added direct-call assertion: `assert_eq!(format!("{}", rt::matmul(&x, &y)), "32");`

The previously unasserted displayed 2-D `a @ b` output now has an output-string
assertion.

### 2.2 `doc_draft::linalg::test_matmul_doc::doc_matmul::test_doc_col_major` — PASS (new, line 49)

RowMajor device, `a = arange(24).into_shape([2, 3, 4])`,
`b = arange(40).into_shape([2, 4, 5])`, `rt::matmul(&a, &b)`:

- `println!("{:?}", result.shape())`: `[2, 3, 5]`
- `println!("{result}")`:
  ```
  [[[ 70 76 82 88 94]
    [ 190 212 234 256 278]
    [ 310 348 386 424 462]]

   [[ 1510 1564 1618 1672 1726]
    [ 1950 2020 2090 2160 2230]
    [ 2390 2476 2562 2648 2734]]]
  ```
- assertion strings: `"[2, 3, 5]"` and
  `"[[[ 70 76 82 88 94]\n  [ 190 212 234 256 278]\n  [ 310 348 386 424 462]]\n\n [[ 1510 1564 1618 1672 1726]\n  [ 1950 2020 2090 2160 2230]\n  [ 2390 2476 2562 2648 2734]]]"`.

ColMajor device, the **same** shapes `[2, 3, 4]` and `[2, 4, 5]`:

- `rt::matmul(&a, &b)` is rejected (infallible form panics); the test calls
  `let r = rt::matmul_f(&a, &b);`:
  - `println!("{}", r.is_err())`: `true`
  - extra evidence: `InvalidLayout("rstsr-common/src/layout/matmul.rs:253: Error::InvalidLayout : la_matmul.shape()[1] = 2 not equal to lb_matmul.shape()[0] = 3")`
  - **Same shapes do not work under ColMajor** (matrix axes are the first two:
    A is 2×3, B is 2×4; contract lengths 3 and 2 differ).

ColMajor-compatible stacked shapes (works), `a = arange(24).into_shape([3, 4, 2])`,
`b = arange(40).into_shape([4, 5, 2])`, `rt::matmul(&a, &b)`:

- `println!("{:?}", result.shape())`: `[3, 5, 2]`
- `println!("{result}")`:
  ```
  [[[ 42 1434]
    [ 114 1698]
    [ 186 1962]
    [ 258 2226]
    [ 330 2490]]

   [[ 48 1520]
    [ 136 1800]
    [ 224 2080]
    [ 312 2360]
    [ 400 2640]]

   [[ 54 1606]
    [ 158 1902]
    [ 262 2198]
    [ 366 2494]
    [ 470 2790]]]
  ```
- assertion strings: `"[3, 5, 2]"` and
  `"[[[ 42 1434]\n  [ 114 1698]\n  [ 186 1962]\n  [ 258 2226]\n  [ 330 2490]]\n\n [[ 48 1520]\n  [ 136 1800]\n  [ 224 2080]\n  [ 312 2360]\n  [ 400 2640]]\n\n [[ 54 1606]\n  [ 158 1902]\n  [ 262 2198]\n  [ 366 2494]\n  [ 470 2790]]]"`.

So the RowMajor working shapes and ColMajor working shapes are dual:
`[2, 3, 4] @ [2, 4, 5] -> [2, 3, 5]` under RowMajor, and
`[3, 4, 2] @ [4, 5, 2] -> [3, 5, 2]` under ColMajor.

### 2.3 `doc_draft::linalg::test_matmul_doc::doc_matmul_from::test_doc_col_major` — PASS (new, line 161)

ColMajor device, accepted 2-D case with `c` allocated by
`rt::zeros(([3, 2], &col_device))`:

- `a = linspace((0.0, 11.0, 12, &col_device)).into_shape([3, 4])`,
  `b = linspace((0.0, 7.0, 8, &col_device)).into_shape([4, 2])`,
  `rt::matmul_from(&mut c, &a, &b, 2.0, 0.0)`.
- `println!("{c}")`:
  ```
  [[ 84 228]
   [ 96 272]
   [ 108 316]]
  ```
  - assertion: `assert_eq!(format!("{c}"), "[[ 84 228]\n [ 96 272]\n [ 108 316]]");`
- The shape combination is accepted (2-D matrix axes coincide under both orders).

ColMajor stacked case (accepted):

- `a = arange(24).into_shape([3, 4, 2])`, `b = arange(40).into_shape([4, 5, 2])`,
  `c: Tensor<i32, _> = rt::ones(([3, 5, 2], &col_device))`,
  `rt::matmul_from(&mut c, &a, &b, 2, 1)`.
- `println!("{c}")`:
  ```
  [[[ 85 2869]
    [ 229 3397]
    [ 373 3925]
    [ 517 4453]
    [ 661 4981]]

   [[ 97 3041]
    [ 273 3601]
    [ 449 4161]
    [ 625 4721]
    [ 801 5281]]

   [[ 109 3213]
    [ 317 3805]
    [ 525 4397]
    [ 733 4989]
    [ 941 5581]]]
  ```
- assertion string: `"[[[ 85 2869]\n  [ 229 3397]\n  [ 373 3925]\n  [ 517 4453]\n  [ 661 4981]]\n\n [[ 97 3041]\n  [ 273 3601]\n  [ 449 4161]\n  [ 625 4721]\n  [ 801 5281]]\n\n [[ 109 3213]\n  [ 317 3805]\n  [ 525 4397]\n  [ 733 4989]\n  [ 941 5581]]]"`.

## 3. `test_matmul_doc.rs` — `matrix_transpose` displayed outputs

### `doc_draft::linalg::test_matmul_doc::doc_matrix_transpose::test_doc` — PASS (extended, line 194)

- Existing shape print/assert retained: `[2, 2, 3]`.
- 2-D (`x = [[1, 2], [3, 4]]`, `x.matrix_transpose()`):
  ```
  [[ 1 3]
   [ 2 4]]
  ```
  - assertion: `assert_eq!(format!("{result}"), "[[ 1 3]\n [ 2 4]]");`
- 3-D (`x = [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]`, `x.matrix_transpose()`):
  ```
  [[[ 1 3]
    [ 2 4]]

   [[ 5 7]
    [ 6 8]]]
  ```
  - assertion: `assert_eq!(format!("{result}"), "[[[ 1 3]\n  [ 2 4]]\n\n [[ 5 7]\n  [ 6 8]]]");`

**Docstring discrepancy:** the current 3-D example in
`rstsr-core/src/tensor/linalg/matrix_transpose.rs` (the comment lines after
`println!("{result}")`) shows no blank line between the two matrix blocks:

```text
[[[ 1 3]
  [ 2 4]]
 [[ 5 7]
  [ 6 8]]]
```

The real printed value has a blank line (`\n\n`) between the blocks:
`[[[ 1 3]\n  [ 2 4]]\n\n [[ 5 7]\n  [ 6 8]]]`. Suggested replacement for the
comment block:

```text
// [[[ 1 3]
//   [ 2 4]]
//
//  [[ 5 7]
//   [ 6 8]]]
```

(The 2-D example already matches.)

## 4. `test_trace.rs` — ColMajor, `()`/integer offset, and `trace_with_dtype`

### 4.1 `doc_draft::linalg::test_trace::doc_trace::test_doc_col_major` — PASS (new, line 31)

ColMajor device, `a = [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]`:

- `println!("{t}")` for `rt::trace(&a, None)`: `[ 8 10]`
  - assertion: `assert_eq!(format!("{t}"), "[ 8 10]");`
- `println!("{t}")` for `rt::trace(&a, (0, -2, -1))`: `[ 5 13]`
  - assertion: `assert_eq!(format!("{t}"), "[ 5 13]");`

Both match the current docstring's ColMajor and explicit-axes examples.

### 4.2 `doc_draft::linalg::test_trace::doc_trace::test_doc_empty_and_offset` — PASS (new, line 52)

RowMajor device, `a = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]`:

- `println!("{t}")` for `rt::trace(&a, ())`: `15`
  - assertion: `assert_eq!(format!("{t}"), "15");`
- `println!("{t}")` for `rt::trace(&a, 1)`: `8`
  - assertion: `assert_eq!(format!("{t}"), "8");`

### 4.3 `doc_draft::linalg::test_trace::doc_trace_with_dtype::test_trace_with_dtype` — PASS (new module, line 78)

RowMajor device, `a = [[[1u8, 2], [3, 4]], [[5, 6], [7, 8]]]` (u8 input), call
`let t: Tensor<u32, _, _> = rt::trace_with_dtype::<_, u32, _, _>(&a, ());`:

- `println!("{t}")`: `[ 5 13]`
  - assertion: `assert_eq!(format!("{t}"), "[ 5 13]");`
- typed check: `let v: Vec<u32> = t.to_vec();` -> `println!("{v:?}")`: `[5, 13]`
  - assertion: `assert_eq!(v, vec![5u32, 13]);`
- The turbofish form `::<_, u32, _, _>` is accepted for the signature
  `trace_with_dtype<T, TOut, B, D>`. `trace_with_dtype` currently has no example
  in its docstring; this provides real output/dtype evidence for one.

## 5. `test_cross.rs` — rank-differing operands under both orders

### `doc_draft::linalg::test_cross::doc_cross::test_doc_rank_differing_order` — PASS (new, line 38)

RowMajor device, `a = [[1, 2, 3], [4, 5, 6]]`, `b = [4, 5, 6]`, `rt::cross(&a, &b, 1)`:

- `println!("{c}")`:
  ```
  [[ -3 6 -3]
   [ 0 0 0]]
  ```
- `println!("{:?}", c.shape())`: `[2, 3]`
- assertions: `"[[ -3 6 -3]\n [ 0 0 0]]"`, `"[2, 3]"`.

ColMajor device, the **same** call `rt::cross(&a_col, &b_col, 1)`:

- Infallible `rt::cross` panics; `let r = rt::cross_f(&a_col, &b_col, 1);` returns `Err`.
- `println!("{}", r.is_err())`: `true`
  - assertion: `assert!(r.is_err());`
- extra evidence print:
  `InvalidValue("rstsr-core/src/tensor/linalg/cross.rs:243: Error::InvalidValue : cross: the axis must be shared by both operands : axis >= 0 && (axis as usize) < ndim")`
- **ColMajor errors**: the rank-1 operand aligns to the leading axes, so `axis = 1`
  is not shared by both operands. This confirms the Row/Column Major Notice in
  `cross.rs`; the second docstring example (`2-D × 1-D`, `axis = 1`) is
  RowMajor-only.

Working ColMajor rank-differing example (also covered):

- `a_col = [[1, 4], [2, 5], [3, 6]]` (shape `[3, 2]`), `b_col = [4, 5, 6]` (shape `[3]`),
  `rt::cross(&a_col, &b_col, 0)`.
- `println!("{c}")`:
  ```
  [[ -3 0]
   [ 6 0]
   [ -3 0]]
  ```
- `println!("{:?}", c.shape())`: `[3, 2]`
- assertions: `"[[ -3 0]\n [ 6 0]\n [ -3 0]]"`, `"[3, 2]"`.

## 6. `test_tensordot.rs` — `()` and integer-pair axes

### `doc_draft::linalg::test_tensordot::doc_tensordot_overload::test_tensordot` — PASS (extended)

On `a = [[1, 2], [3, 4]]`, `b = [[5, 6], [7, 8]]`:

- `println!("{}", rt::tensordot(&a, &b, ()))`: `70`
  - assertion: `assert_eq!(format!("{}", rt::tensordot(&a, &b, ())), "70");`
- `println!("{}", rt::tensordot(&a, &b, (1, 0)))`:
  ```
  [[ 19 22]
   [ 43 50]]
  ```
  - assertion: `assert_eq!(format!("{}", rt::tensordot(&a, &b, (1, 0))), "[[ 19 22]\n [ 43 50]]");`
- Full printed sequence in the test (existing + new):
  `[[ 19 22]\n [ 43 50]]` (axes = 1), `70` (None), `70` (`()`), `69`
  (`([1, 0], [0, 1])`), `[[ 19 22]\n [ 43 50]]` (`(1, 0)`), `70` (`[0, 1]`).

## 7. `test_ext_linalg.rs` — typed dtype assertions

All four doc tests now declare the promoted result type and check typed values.
The `to_vec()` suggested in the task is only implemented for **1-D** tensors
(`TensorAny::to_vec_f` asserts `ndim == 1`), so it would compile but panic for the
2-D results of `ext_matmul`/`ext_tensordot`/`ext_outer` and the 0-D result of
`ext_vecdot`. Instead each test uses an explicit result type and a typed iterator
collect, e.g.:

```rust
let c: Tensor<u16, _, _> = rt::ext_matmul(&a, &b);
let v: Vec<u16> = c.view().iter().copied().collect();
assert_eq!(v, vec![19u16, 22, 43, 50]);
```

These compile and run for every function; no typed assertion failed to compile.
For `ext_vecdot` the `Tensor<u16, _, _>` annotation plus `Vec<u16>` collect works
on the 0-D tensor (the iterator yields one element).

### 7.1 `doc_draft::linalg::test_ext_linalg::doc_ext_matmul::test_doc` — PASS

- printed string `[[ 19 22]\n [ 43 50]]` (existing assertion).
- typed values: `println!("{v:?}")` -> `[19, 22, 43, 50]`;
  `assert_eq!(v, vec![19u16, 22, 43, 50]);`
- existing shape prints/assertions: `[2, 3, 5]` and `[3, 5, 2]`.

### 7.2 `doc_draft::linalg::test_ext_linalg::doc_ext_vecdot::test_doc` — PASS

- printed string `32` (existing assertion).
- typed values: `println!("{v:?}")` -> `[32]`; `assert_eq!(v, vec![32u16]);`

### 7.3 `doc_draft::linalg::test_ext_linalg::doc_ext_tensordot::test_doc` — PASS

- printed string `[[ 19 22]\n [ 43 50]]` (existing assertion).
- typed values: `[19, 22, 43, 50]`; `assert_eq!(v, vec![19u16, 22, 43, 50]);`

### 7.4 `doc_draft::linalg::test_ext_linalg::doc_ext_outer::test_doc` — PASS

- printed string `[[ 4 5]\n [ 8 10]\n [ 12 15]]` (existing assertion).
- typed values: `[4, 5, 8, 10, 12, 15]`; `assert_eq!(v, vec![4u16, 5, 8, 10, 12, 15]);`

## 8. `test_outer.rs` — no change needed

`outer.rs` has one displayed-output example (`[[ 4 5]\n [ 8 10]\n [ 12 15]]`),
which `doc_draft::linalg::test_outer::doc_outer::test_outer` already asserts with
`assert_eq!(format!("{c}"), "[[ 4 5]\n [ 8 10]\n [ 12 15]]")`. It passed unchanged
in the run above.

## Notes for the writer (test-backed facts)

1. **`matrix_transpose` 3-D printed output needs a blank line** between the two
   matrix blocks (see §3). The 2-D output matches.
2. **`vecdot` order claim:** for rank-differing free axes the result/broadcast is
   order-dependent (`a` free `[3]`, `b` free `[2, 3]` gives `[2, 3]` RowMajor but
   `Err` ColMajor). The existing "only can be broadcasted row-major" example is
   itself order-independent because its free axes are `[3]` and `[]`; rerun on
   ColMajor gives `[ 3 8 10]`.
3. **`cross` rank-differing examples are order-dependent:** `2-D × 1-D,
   axis = 1` works RowMajor and errors ColMajor; `[3, 2] × [3], axis = 0` works
   ColMajor (`[[ -3 0]\n [ 6 0]\n [ -3 0]]`, shape `[3, 2]`).
4. **`matmul` ColMajor example shapes:** `[2, 3, 4] @ [2, 4, 5]` is rejected
   under ColMajor; the working ColMajor stacked example is
   `[3, 4, 2] @ [4, 5, 2] -> [3, 5, 2]` with the output string in §2.2.
5. **`matmul_from` ColMajor:** accepted for 2-D `zeros(([3, 2], &col_device))`
   (`[[ 84 228]\n [ 96 272]\n [ 108 316]]`) and for stacked
   `[3, 4, 2] @ [4, 5, 2] -> [3, 5, 2]` with `ones`/`alpha = 2, beta = 1`
   (output in §2.3).
6. **`trace_with_dtype`** has no current docstring example; the accepted call is
   `rt::trace_with_dtype::<_, u32, _, _>(&a, ())` with output `[ 5 13]` and typed
   values `Vec<u32> = [5, 13]`.
7. Error messages printed above include a source `path:line` and are not
   asserted; assert only `is_err()` if error cases are tested.

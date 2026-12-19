# PHASE3-C1-DOCODE-D: per-order `ext_vecdot` / `ext_cross` / `matmul_with_output` / `concat` container evidence

Status: draft tests written and passing. This worker edited **only** its three
owned test files (no `src/`, Cargo, tracker, or other test file touched; nothing
committed).

- Repository / branch / HEAD: `rstsr` at `261217/docs-revamp`, HEAD `00492a46`,
  with other workers' concurrent uncommitted changes in `src/` and other
  `doc_draft` files (the test binary compiled the working tree as-is).
- Owned files:
  - `rstsr-core/tests/doc_draft/linalg/test_ext_linalg.rs`
  - `rstsr-core/tests/doc_draft/linalg/test_matmul_doc.rs`
  - `rstsr-core/tests/doc_draft/creation/test_creation_from_tensor.rs`
- Command run (exact, from `/home/a/rstsr_pack/rstsr`):
  `cargo test -p rstsr-core --test entry_row_cpu --features "backtrace row_major" --no-default-features -- doc_ --test-threads=1 --nocapture`
- Final result:
  `test result: ok. 201 passed; 0 failed; 0 ignored; 0 measured; 621 filtered out; finished in 0.02s`
  (`entry_row_cpu`, exit code 0; no compiler warnings from the owned files).
  The observed run count moved from 197 to 201 between my two invocations, with
  other workers' concurrent `doc_draft` edits landing in the working tree; all
  four new tests below are present and pass.
- Notation: escaped strings are the exact values passed to `assert_eq!`. Raw
  printed blocks are verbatim `--nocapture` output.

## Summary

| # | File | Test | Result |
| --- | --- | --- | --- |
| 1 | `test_ext_linalg.rs` | `doc_ext_vecdot::test_doc_rank_differing_order` (new, line 69) | pass |
| 2 | `test_ext_linalg.rs` | `doc_ext_cross::test_doc_rank_differing_order` (new, line 180) | pass |
| 3 | `test_matmul_doc.rs` | `doc_matmul_from::test_doc_with_output_col_major` (new, line 189); existing `test_doc` (line 132) and `test_doc_col_major` (line 161) reported below | pass |
| 4 | `test_creation_from_tensor.rs` | `doc_concat::test_doc_container_forms` (new, line 206) | pass |

## 1. `test_ext_linalg.rs` — `doc_ext_vecdot::test_doc_rank_differing_order` — PASS

Mixed dtypes (`u8` × `u16` -> `u16`), free axes of different ranks.

RowMajor device: `asarray((vec![0u8..=11], [3, 4], &device))` and
`asarray((vec![0u16..=23], [2, 3, 4], &device))`, call
`let result = rt::ext_vecdot(&a, &b, (1, 2));`.

| Print statement | Printed output (raw) | Rust-escaped | Assertion |
| --- | --- | --- | --- |
| `println!("{:?}", result.shape())` | `[2, 3]` | `"[2, 3]"` | `assert_eq!(format!("{:?}", result.shape()), "[2, 3]");` |
| `println!("{result}")` | see block below | `"[[ 14 126 366]\n [ 86 390 822]]"` | `assert_eq!(format!("{result}"), "[[ 14 126 366]\n [ 86 390 822]]");` |
| `println!("{v:?}")` (`v: Vec<u16>`) | `[14, 126, 366, 86, 390, 822]` | `"[14, 126, 366, 86, 390, 822]"` | `assert_eq!(v, vec![14u16, 126, 366, 86, 390, 822]);` |

Raw `println!("{result}")` block:

```text
[[ 14 126 366]
 [ 86 390 822]]
```

Element-type check: `let v: Vec<u16> = result.view().iter().copied().collect();`
compiles and runs (the result is `Tensor<u16, _, _>`).

ColMajor device: the same two tensors built on `col_device`
(`asarray((vec![0u8..=11], [3, 4], &col_device))`,
`asarray((vec![0u16..=23], [2, 3, 4], &col_device))`), then
`let r = rt::ext_vecdot_f(&a_col, &b_col, (1, 2));`:

| Print statement | Printed output | Rust-escaped | Assertion |
| --- | --- | --- | --- |
| `println!("{}", r.is_err())` | `true` | n/a (bool) | `assert!(r.is_err());` |

The ColMajor call is an `Err`: free axes are `[3]` and `[2, 3]`; ColMajor aligns
the leading free axes (`3` vs `2`), so broadcasting fails.

## 2. `test_ext_linalg.rs` — `doc_ext_cross::test_doc_rank_differing_order` — PASS

Mixed dtypes (`i8` × `i16` -> `i16`).

RowMajor device: `a = tensor_from_nested!([[1i8, 2, 3], [4, 5, 6]], &device)`,
`b = tensor_from_nested!([4i16, 5, 6], &device)`, `let c = rt::ext_cross(&a, &b, 1);`:

| Print statement | Printed output (raw) | Rust-escaped | Assertion |
| --- | --- | --- | --- |
| `println!("{c}")` | see block below | `"[[ -3 6 -3]\n [ 0 0 0]]"` | `assert_eq!(format!("{c}"), "[[ -3 6 -3]\n [ 0 0 0]]");` |
| `println!("{:?}", c.shape())` | `[2, 3]` | `"[2, 3]"` | `assert_eq!(format!("{:?}", c.shape()), "[2, 3]");` |

Raw `println!("{c}")` block:

```text
[[ -3 6 -3]
 [ 0 0 0]]
```

ColMajor device, same call shape through the fallible entry:
`let r = rt::ext_cross_f(&a_col, &b_col, 1);`:

| Print statement | Printed output | Assertion |
| --- | --- | --- |
| `println!("{}", r.is_err())` | `true` | `assert!(r.is_err());` |

Working ColMajor case:
`a = tensor_from_nested!([[1i8, 4], [2, 5], [3, 6]], &col_device)` (shape `[3, 2]`),
`b = tensor_from_nested!([4i16, 5, 6], &col_device)` (shape `[3]`),
`let c = rt::ext_cross(&a, &b, 0);`:

| Print statement | Printed output (raw) | Rust-escaped | Assertion |
| --- | --- | --- | --- |
| `println!("{c}")` | see block below | `"[[ -3 0]\n [ 6 0]\n [ -3 0]]"` | `assert_eq!(format!("{c}"), "[[ -3 0]\n [ 6 0]\n [ -3 0]]");` |
| `println!("{:?}", c.shape())` | `[3, 2]` | `"[3, 2]"` | `assert_eq!(format!("{:?}", c.shape()), "[3, 2]");` |
| `println!("{v_f:?}")` | `[-3, 6, -3, 0, 0, 0]` | `"[-3, 6, -3, 0, 0, 0]"` | `assert_eq!(v_f, vec![-3i16, 6, -3, 0, 0, 0]);` |
| `println!("{v:?}")` | `[-3, 0, 6, 0, -3, 0]` | `"[-3, 0, 6, 0, -3, 0]"` | `assert_eq!(v, vec![-3i16, 0, 6, 0, -3, 0]);` |

Raw `println!("{c}")` block:

```text
[[ -3 0]
 [ 6 0]
 [ -3 0]]
```

Typed checks:

```rust
// default iteration follows the device default order (ColMajor) here
let v_f: Vec<i16> = c.view().iter().copied().collect();
assert_eq!(v_f, vec![-3i16, 6, -3, 0, 0, 0]);
// logical row-major order, as displayed above
let v: Vec<i16> = c.view().iter_with_order(TensorIterOrder::C).copied().collect();
assert_eq!(v, vec![-3i16, 0, 6, 0, -3, 0]);
```

**Iteration-order finding:** `view().iter()` follows the **device default
order**, so on `col_device` it yields the column-major sequence
`[-3, 6, -3, 0, 0, 0]`, not the displayed row-major sequence. Logical values
require `iter_with_order(TensorIterOrder::C)` (or conversion to a RowMajor
device). This is consistent with `docs/test_order_semantics.rs::iteration_order`.

## 3. `test_matmul_doc.rs` — `doc_matmul_from` — PASS

### 3.1 Existing `doc_matmul_from::test_doc_col_major` (line 161) — exact body and asserted strings

```rust
    #[test]
    fn test_doc_col_major() {
        crate::specify_test!("test_doc_col_major");
        let mut col_device = TESTCFG.device.clone();
        col_device.set_default_order(ColMajor);

        // 2-D: the matrix dimensions coincide under either order; c is allocated in the
        // column-major default order
        let a = rt::linspace((0.0, 11.0, 12, &col_device)).into_shape([3, 4]);
        let b = rt::linspace((0.0, 7.0, 8, &col_device)).into_shape([4, 2]);
        let mut c: Tensor<f64, _> = rt::zeros(([3, 2], &col_device));
        rt::matmul_from(&mut c, &a, &b, 2.0, 0.0);
        println!("{c}");
        assert_eq!(format!("{c}"), "[[ 84 228]\n [ 96 272]\n [ 108 316]]");

        // stacked: under ColMajor the first two axes are the matrix dimensions and the
        // trailing axes are batch
        let a = rt::arange((24, &col_device)).into_shape([3, 4, 2]);
        let b = rt::arange((40, &col_device)).into_shape([4, 5, 2]);
        let mut c: Tensor<i32, _> = rt::ones(([3, 5, 2], &col_device));
        rt::matmul_from(&mut c, &a, &b, 2, 1);
        println!("{c}");
        assert_eq!(
            format!("{c}"),
            "[[[ 85 2869]\n  [ 229 3397]\n  [ 373 3925]\n  [ 517 4453]\n  [ 661 4981]]\n\n [[ 97 3041]\n  [ 273 3601]\n  [ 449 4161]\n  [ 625 4721]\n  [ 801 5281]]\n\n [[ 109 3213]\n  [ 317 3805]\n  [ 525 4397]\n  [ 733 4989]\n  [ 941 5581]]]"
        );
    }
```

Asserted strings (Rust-escaped):

- 2-D: `"[[ 84 228]\n [ 96 272]\n [ 108 316]]"`
- stacked:
  `"[[[ 85 2869]\n  [ 229 3397]\n  [ 373 3925]\n  [ 517 4453]\n  [ 661 4981]]\n\n [[ 97 3041]\n  [ 273 3601]\n  [ 449 4161]\n  [ 625 4721]\n  [ 801 5281]]\n\n [[ 109 3213]\n  [ 317 3805]\n  [ 525 4397]\n  [ 733 4989]\n  [ 941 5581]]]"`

Both printed and passed in the final run.

### 3.2 Existing `doc_matmul_from::test_doc` (RowMajor, line 132) — exact body and asserted strings

```rust
    #[test]
    fn test_doc() {
        crate::specify_test!("test_doc");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // c = beta * c + alpha * (a @ b)
        let a = rt::tensor_from_nested!([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], &device);
        let b = rt::tensor_from_nested!([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]], &device);
        let mut c: Tensor<f64, _> = rt::ones(([2, 2], &device));
        rt::matmul_from(&mut c, &a, &b, 2.0, 1.5);
        println!("{c}");
        // [[ 21.5 27.5]
        //  [ 57.5 81.5]]
        assert_eq!(format!("{c}"), "[[ 21.5 27.5]\n [ 57.5 81.5]]");

        let plain = a.matmul(&b);
        // a @ b = [[ 10 13], [ 28 40]]
        assert_eq!(format!("{plain}"), "[[ 10 13]\n [ 28 40]]");

        // matmul_with_output writes the plain product into d
        let mut d: Tensor<f64, _> = rt::zeros(([2, 2], &device));
        rt::matmul_with_output(&a, &b, &mut d);
        println!("{d}");
        // [[ 10 13]
        //  [ 28 40]]
        assert_eq!(format!("{d}"), "[[ 10 13]\n [ 28 40]]");
    }
```

Asserted strings (Rust-escaped): `"[[ 21.5 27.5]\n [ 57.5 81.5]]"` (`c`),
`"[[ 10 13]\n [ 28 40]]"` (`plain` and `d`). Printed strings in the run:
`"[[ 21.5 27.5]\n [ 57.5 81.5]]"` and `"[[ 10 13]\n [ 28 40]]"`.

### 3.3 New `doc_matmul_from::test_doc_with_output_col_major` (line 189) — PASS

Mirrors the ColMajor 2-D case of `test_doc_col_major` (same operands and
`c` allocated with `rt::zeros(([3, 2], &col_device))`), but calls
`rt::matmul_with_output(&a, &b, &mut c)`:

```rust
    #[test]
    fn test_doc_with_output_col_major() {
        crate::specify_test!("test_doc_with_output_col_major");
        let mut col_device = TESTCFG.device.clone();
        col_device.set_default_order(ColMajor);

        // 2-D: the same operands as `test_doc_col_major`, with `matmul_with_output`
        // writing the plain product a @ b
        let a = rt::linspace((0.0, 11.0, 12, &col_device)).into_shape([3, 4]);
        let b = rt::linspace((0.0, 7.0, 8, &col_device)).into_shape([4, 2]);
        let mut c: Tensor<f64, _> = rt::zeros(([3, 2], &col_device));
        rt::matmul_with_output(&a, &b, &mut c);
        println!("{c}");
        assert_eq!(format!("{c}"), "[[ 42 114]\n [ 48 136]\n [ 54 158]]");
    }
```

- `println!("{c}")` printed (raw):

  ```text
  [[ 42 114]
   [ 48 136]
   [ 54 158]]
  ```

- Rust-escaped: `"[[ 42 114]\n [ 48 136]\n [ 54 158]]"`
- Assertion: `assert_eq!(format!("{c}"), "[[ 42 114]\n [ 48 136]\n [ 54 158]]");`
- This is the plain product `a @ b`; `test_doc_col_major`'s 2-D `matmul_from`
  case with `alpha = 2.0, beta = 0.0` gave twice these values
  (`[[ 84 228]\n [ 96 272]\n [ 108 316]]`), as expected.

## 4. `test_creation_from_tensor.rs` — `doc_concat::test_doc_container_forms` — PASS

Covers the two previously untested container forms on 1-D inputs
(`rt::arange((3, &device))` twice), for both the bare (implicit `axis = 0`) and
explicit `(…, 0)` tuple spellings. The accepted impls live in
`rstsr-core/src/tensor/creation_from_tensor.rs`:
`ConcatAPI<()> for &Vec<TensorAny<..>>` / `&Vec<&TensorAny<..>>`, plus the
`(&Vec<..>, isize|usize|i32)` tuple impls. In the test, the tuple literal `0`
resolves to the `i32` impl by integer fallback.

Exact spellings used and printed strings:

| Form | Exact call | Printed output (Rust-escaped) | Assertion |
| --- | --- | --- | --- |
| `&Vec<TensorAny>`, implicit axis | `rt::concat(&owned)` where `owned = vec![rt::arange((3, &device)), rt::arange((3, &device))]` | `"[ 0 1 2 0 1 2]"` | `assert_eq!(format!("{}", rt::concat(&owned)), "[ 0 1 2 0 1 2]");` |
| `&Vec<TensorAny>`, explicit axis | `rt::concat((&owned, 0))` | `"[ 0 1 2 0 1 2]"` | `assert_eq!(format!("{}", rt::concat((&owned, 0))), "[ 0 1 2 0 1 2]");` |
| `&Vec<&TensorAny>`, implicit axis | `rt::concat(&refs)` where `refs = vec![&a, &b]`, `a`/`b = rt::arange((3, &device))` | `"[ 0 1 2 0 1 2]"` | `assert_eq!(format!("{}", rt::concat(&refs)), "[ 0 1 2 0 1 2]");` |
| `&Vec<&TensorAny>`, explicit axis | `rt::concat((&refs, 0))` | `"[ 0 1 2 0 1 2]"` | `assert_eq!(format!("{}", rt::concat((&refs, 0))), "[ 0 1 2 0 1 2]");` |

Raw printed lines (four consecutive lines, one per call):

```text
[ 0 1 2 0 1 2]
[ 0 1 2 0 1 2]
[ 0 1 2 0 1 2]
[ 0 1 2 0 1 2]
```

All four assertions passed; both container forms compile and concatenate as
expected (owned tensors are not consumed by `&Vec<TensorAny>`; references stay
usable).

## Notes for the writer (test-backed facts)

1. **`ext_vecdot` rank-differing example is order-dependent (mixed `u8`/`u16`
   -> `u16`):** RowMajor gives shape `[2, 3]`, printed
   `"[[ 14 126 366]\n [ 86 390 822]]"`, typed values
   `[14, 126, 366, 86, 390, 822]` (`Vec<u16>`); the same operands under ColMajor
   return `Err` (`ext_vecdot_f(...).is_err() == true`). This matches the earlier
   `vecdot` evidence in `PHASE3-C1-DOCODE-B.md`.
2. **`ext_cross` rank-differing examples are order-dependent (mixed `i8`/`i16`
   -> `i16`):** RowMajor `[[1, 2, 3], [4, 5, 6]] × [4, 5, 6]` along axis `1`
   gives shape `[2, 3]`, `"[[ -3 6 -3]\n [ 0 0 0]]"`; the same call under
   ColMajor is an `Err` (`axis` not shared). The working ColMajor example
   `[[1, 4], [2, 5], [3, 6]] × [4, 5, 6]` along axis `0` gives shape `[3, 2]`,
   `"[[ -3 0]\n [ 6 0]\n [ -3 0]]"`.
3. **ColMajor iteration order pitfall:** for the working ColMajor `ext_cross`
   result, `view().iter()` yields column-major order
   `[-3, 6, -3, 0, 0, 0]`; the displayed logical (row-major) values
   `[-3, 0, 6, 0, -3, 0]` are obtained with
   `view().iter_with_order(TensorIterOrder::C)`. Do not show a plain
   `view().iter()` typed list under ColMajor as if it were row-major.
4. **`matmul_with_output` under ColMajor (2-D):** same operands as the accepted
   `matmul_from` 2-D case (`linspace` -> `[3, 4]`, `[4, 2]`) with
   `zeros(([3, 2], &col_device))` print
   `"[[ 42 114]\n [ 48 136]\n [ 54 158]]"` (plain product; `matmul_from` with
   `alpha = 2` doubles it).
5. **`concat` container forms:** `&Vec<TensorAny>` and `&Vec<&TensorAny>` both
   accept the bare form and the `(…, 0)` tuple form; 1-D `arange((3))` twice
   yields `"[ 0 1 2 0 1 2]"` in all four spellings. Not covered by this test
   (still without a `doc_draft` case): bare `Vec<&TensorAny>`, bare
   `Vec<TensorAny>` / `[TensorAny; N]`, and the `&Vec<…>` forms with non-zero
   axes.
6. **Run count:** the final run reports `201 passed; 0 failed` across all
   `doc_` tests (4 of them are the new tests above); other workers were editing
   `doc_draft` files concurrently during the session, so `git status` shows more
   modified tests than this worker's three owned files.

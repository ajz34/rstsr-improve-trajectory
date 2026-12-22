# PHASE3-C1-DOCODE-A: `doc_draft` output evidence for manipulation functions

Status: draft tests written and passing. This worker edited **only** the seven
`rstsr-core/tests/doc_draft/manipulation/` test files listed below; no `src/`,
Cargo, tracker, or other test file was touched, and nothing was committed.

- Repository / branch / HEAD: `rstsr` at `261217/docs-revamp`, HEAD `0d6024fa`
  (with other workers' concurrent working-tree changes to `src/`; the last test
  run compiled the then-current working tree in 1.97 s).
- Scope files (under `rstsr/rstsr-core/tests/doc_draft/manipulation/`):
  `test_transpose.rs`, `test_expand_dims.rs`, `test_flip.rs`,
  `test_squeeze.rs`, `test_moveaxis.rs`, `test_to_contig.rs`,
  `test_to_layout.rs`.
- Command run (exact, from `/home/a/rstsr_pack/rstsr`):
  `cargo test -p rstsr-core --test entry_row_cpu --features "backtrace row_major" --no-default-features -- doc_ --test-threads=1 --nocapture`
- Final result:
  `test result: ok. 174 passed; 0 failed; 0 ignored; 0 measured; 621 filtered out; finished in 0.02s`
  (`entry_row_cpu`, exit code 0). The stderr panic for
  `doc_to_dim_panic` is the expected `#[should_panic]` output.
- A temporary probe test (`tmp_probe_to_layout_order`) was used once to check
  order semantics (§1.3); it has been removed from the tree and is not part of
  the 174-test result.
- Notation: strings below are shown as they appear in the `assert_eq!`
  (`\n` escapes for newlines).

## Summary

| # | File | Test(s) added / extended | Result |
| --- | --- | --- | --- |
| 1 | `test_to_layout.rs` | `test_doc_order_difference` (new); `test_doc_reshape_via_layout` (extended) | pass |
| 2 | `test_to_contig.rs` | `doc_to_prefer::test_doc_prefer_not_contig` (new) | pass |
| 3 | `test_flip.rs` | `doc_flip::test_doc_examples` (new) | pass |
| 4 | `test_squeeze.rs` | `doc_squeeze::test_doc_examples` (new) | pass |
| 5 | `test_transpose.rs` | `doc_transpose::test_doc_negative_axes` (new); `doc_transpose::test_doc`, `doc_swapaxes::test_doc`, `doc_reverse_axes::test_doc` (extended) | pass |
| 6 | `test_expand_dims.rs` | `doc_expand_dims::test_doc_examples` (extended) | pass |
| 7 | `test_moveaxis.rs` | `doc_moveaxis::test_doc_shapes` (new); `doc_moveaxis::test_doc` (extended) | pass |

All 6 new tests and all 6 extended tests pass. Total suite: **174 run, 174
passed, 0 failed**.

## 1. `test_to_layout.rs`

### 1.1 `doc_draft::manipulation::test_to_layout::doc_to_layout::test_doc_order_difference` — PASS (new)

RowMajor-default device:

- printed: `[ 0 1 2 ... 9 10 11]`
- assertion: `assert_eq!(row_out, "[ 0 1 2 ... 9 10 11]");`

ColMajor-default device (`col_device.set_default_order(ColMajor)`):

- printed: `[ 0 1 2 ... 9 10 11]`
- assertion: `assert_eq!(col_out, "[ 0 1 2 ... 9 10 11]");`

**Important deviation from the task's expectation: the two printed outputs do
NOT differ.** Both are `[ 0 1 2 ... 9 10 11]`.

Cause: under ColMajor, `rt::arange((12, &col_device)).into_shape([3, 4])`
already produces F-contiguous storage whose logical values are column-major
(`[[0, 3, 6, 9], [1, 4, 7, 10], [2, 5, 8, 11]]`, layout `Ff`, stride `[1, 3]`).
Its F-order traversal is the same `0..11` sequence as the memory order, so the
1-D `[12].c()` target receives the same sequence under both default orders.
The docstring's `a.to_layout([12].c())` example therefore does not demonstrate
order dependence. Note also that a 12-element 1-D Display print is truncated
by `MAX_PRINT = 8` / `MIN_PRINT = 3` to `[ 0 1 2 ... 9 10 11]`.

### 1.2 `doc_draft::manipulation::test_to_layout::doc_to_layout::test_doc_reshape_via_layout` — PASS (extended)

- Existing shape prints still asserted: `a shape: [3, 4]`,
  `b shape: [12]`, `c shape: [2, 6]`.
- Added display of the document's flattening line and its string assertion:
  - printed: `[ 0 1 2 ... 9 10 11]`
  - assertion: `assert_eq!(format!("{b}"), "[ 0 1 2 ... 9 10 11]");`
- Added value assertions:
  - `assert!(rt::allclose(&b, &rt::arange((12, &device)), None));`
  - `assert!(rt::allclose(&c, &rt::arange((12, &device)).into_shape([2, 6]), None));`

### 1.3 Probe for order dependence (temporary test, removed; not in final suite)

Same command, temporary `tmp_probe_to_layout_order` test:

- ColMajor `a = rt::arange((12, &col_device)).into_shape([3, 4])`:
  - printed: `[[ 0 3 6 9]\n [ 1 4 7 10]\n [ 2 5 8 11]]`
  - layout: `2-Dim (dyn), contiguous: Ff\nshape: [3, 4], stride: [1, 3], offset: 0`
- `a.to_layout([12].c())` (ColMajor): `[ 0 1 2 ... 9 10 11]` (same as RowMajor).
- `a.to_layout([2, 6].c())`:
  - RowMajor: `[[ 0 1 2 3 4 5]\n [ 6 7 8 9 10 11]]`
  - ColMajor: `[[ 0 2 4 6 8 10]\n [ 1 3 5 7 9 11]]`
    (layout `2-Dim, contiguous: Cc\nshape: [2, 6], stride: [6, 1], offset: 0`)
- `rt::tensor_from_nested!([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], &col_device).to_layout([12].c())`:
  printed `[ 0 4 8 ... 3 7 11]` (full sequence
  `[0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]`, truncated by the print limits).

So order dependence is real for shape-changing `to_layout` when the target's
C/F contiguity differs (e.g. `[2, 6].c()`), but the docstring's `[12].c()`
example is order-independent.

### 1.4 Docstring mismatch in `to_layout.rs`

- `src/tensor/manipulation/to_layout.rs` (flatten example, currently
  `// [ 0 1 2 3 4 5 6 7 8 9 10 11]`) does **not** match the real output
  `[ 0 1 2 ... 9 10 11]`. Suggested replacement:
  `// [ 0 1 2 ... 9 10 11]`.
- The Row/Column Major Notice and "reads the input in the device default order"
  prose remain true in general, but the `[12].c()` example does not show it; if
  an order-dependent example is desired, use `[2, 6].c()` (values in §1.3).

## 2. `test_to_contig.rs`

### `doc_draft::manipulation::test_to_contig::doc_to_prefer::test_doc_prefer_not_contig` — PASS (new)

- `println!("{:?}", rows.stride())`:
  - printed: `[6, 1]`
  - assertion: `assert_eq!(rows_stride, "[6, 1]");`
- `println!("{:?}", preferred.stride())`:
  - printed: `[6, 1]`
  - assertion: `assert_eq!(preferred_stride, "[6, 1]");`
- `println!("{:?}", contig.stride())`:
  - printed: `[3, 1]`
  - assertion: `assert_eq!(contig_stride, "[3, 1]");`
- Ownership assertions: `assert!(!preferred.is_owned());` and
  `assert!(contig.is_owned());` both pass.

Matches the current `to_prefer` docstring example exactly.

## 3. `test_flip.rs`

### `doc_draft::manipulation::test_flip::doc_flip::test_doc_examples` — PASS (new)

- (a) `a = rt::arange((8, &device)).into_shape([2, 2, 2]); b = a.flip(0);`
  - printed: `[[[ 4 5]\n  [ 6 7]]\n\n [[ 0 1]\n  [ 2 3]]]`
  - assertion:
    `assert_eq!(flip0_out, "[[[ 4 5]\n  [ 6 7]]\n\n [[ 0 1]\n  [ 2 3]]]");`
  - value: `assert!(rt::allclose(a.i(slice!(None, None, -1)), &b, None));`
- (b) `b = a.flip(None);` and `c = a.flip(());`
  - `flip(None)` printed: `[[[ 7 6]\n  [ 5 4]]\n\n [[ 3 2]\n  [ 1 0]]]`
    - assertion:
      `assert_eq!(flip_all_out, "[[[ 7 6]\n  [ 5 4]]\n\n [[ 3 2]\n  [ 1 0]]]");`
  - `flip(())` printed: `[[[ 0 1]\n  [ 2 3]]\n\n [[ 4 5]\n  [ 6 7]]]`
    - assertion:
      `assert_eq!(flip_empty_out, "[[[ 0 1]\n  [ 2 3]]\n\n [[ 4 5]\n  [ 6 7]]]");`
  - values:
    `assert!(rt::allclose(&b, &rt::tensor_from_nested!([[[7, 6], [5, 4]], [[3, 2], [1, 0]]], &device), None));`
    and `assert!(rt::allclose(&c, &a, None));`

All three printed strings match the current `flip` docstring comments.

## 4. `test_squeeze.rs`

### `doc_draft::manipulation::test_squeeze::doc_squeeze::test_doc_examples` — PASS (new)

- `a: Tensor<f64, _> = rt::zeros(([1, 3, 1, 4], &device));`
- `b = a.squeeze(0); println!("{:?}", b.shape());`
  - printed: `[3, 1, 4]`
  - assertion: `assert_eq!(b_shape, "[3, 1, 4]");`
- `c = a.squeeze(None); println!("{:?}", c.shape());`
  - printed: `[3, 4]`
  - assertion: `assert_eq!(c_shape, "[3, 4]");`
- `assert_eq!(a.squeeze([0, 2]).shape(), &[3, 4]);`
- `assert_eq!(a.squeeze(()).shape(), &[1, 3, 1, 4]);`

Matches the current `squeeze` docstring example exactly.

## 5. `test_transpose.rs`

### 5.1 `doc_draft::manipulation::test_transpose::doc_transpose::test_doc_negative_axes` — PASS (new)

- `let a: Tensor<i32, _> = rt::ones(([1, 2, 3], &device));`
  `let result = a.transpose([-1, 0, -2]);`
- printed: `[3, 1, 2]`
- assertions:
  `assert_eq!(shape_out, "[3, 1, 2]");` and
  `assert_eq!(result.shape(), &[3, 1, 2]);`

(Real run value; the shape is `[3, 1, 2]`, not assumed.)

### 5.2 `doc_draft::manipulation::test_transpose::doc_transpose::test_doc` — PASS (extended)

Added exact-string assertions for the displayed shape prints:

- `a.transpose(None)` on `[1, 2, 3]`: printed `[3, 2, 1]`,
  asserted `"[3, 2, 1]"`.
- `a.transpose([1, 0, 2])`: printed `[2, 1, 3]`, asserted `"[2, 1, 3]"`.
- Additional already-present prints now also string-asserted:
  - 4-D reverse: `[5, 4, 3, 2]` → `"[5, 4, 3, 2]"`;
  - negative axes on `[3, 4, 5]`: `[5, 3, 4]` → `"[5, 3, 4]"`;
  - 1-D `transpose(None)`: `[ 1 2 3 4]` → `"[ 1 2 3 4]"`.

### 5.3 `doc_draft::manipulation::test_transpose::doc_swapaxes::test_doc` — PASS (extended)

- 2-D `x = tensor_from_nested!([[1, 2, 3]], &device); result = x.swapaxes(0, 1);`
  - printed: `[[ 1]\n [ 2]\n [ 3]]`
  - assertion: `assert_eq!(format!("{result}"), "[[ 1]\n [ 2]\n [ 3]]");`
- 3-D `x = tensor_from_nested!([[[0, 1], [2, 3]], [[4, 5], [6, 7]]], &device); result = x.swapaxes(0, 2);`
  - printed: `[[[ 0 4]\n  [ 2 6]]\n\n [[ 1 5]\n  [ 3 7]]]`
  - assertion:
    `assert_eq!(format!("{result}"), "[[[ 0 4]\n  [ 2 6]]\n\n [[ 1 5]\n  [ 3 7]]]");`
- Both match the current `swapaxes` docstring comments.

### 5.4 `doc_draft::manipulation::test_transpose::doc_reverse_axes::test_doc` — PASS (extended)

- 2-D `a = tensor_from_nested!([[1, 2], [3, 4]], &device); result = a.reverse_axes();`
  - printed: `[[ 1 3]\n [ 2 4]]`
  - assertion: `assert_eq!(format!("{result}"), "[[ 1 3]\n [ 2 4]]");`
- 1-D `a = tensor_from_nested!([1, 2, 3, 4], &device)`:
  - printed: `[ 1 2 3 4]`
  - assertion: `assert_eq!(format!("{result}"), "[ 1 2 3 4]");`
- 4-D reverse shape (displayed in docs): printed `[5, 4, 3, 2]`,
  asserted `assert_eq!(format!("{:?}", result.shape()), "[5, 4, 3, 2]");`.
- Also fixed two stale double-space comments in the test file:
  `// [[ 1  3]` / `//  [ 2  4]]` → `// [[ 1 3]` / `//  [ 2 4]]`, and
  `// [ 1  2  3  4]` → `// [ 1 2 3 4]`. The docstring comments already used the
  correct single-space form.

All match the current `reverse_axes` docstring comments.

## 6. `test_expand_dims.rs`

### `doc_draft::manipulation::test_expand_dims::doc_expand_dims::test_doc_examples` — PASS (extended)

On `let x = rt::arange((2, &device));`:

- `x.expand_dims(0)`:
  - printed: `[[ 0 1]]`; assertion `"[[" 0 1]]"` (existing) — exact string
    `"[[ 0 1]]"`.
  - `println!("y shape: {:?}", y.shape())`: printed `y shape: [1, 2]`,
    assertion `assert_eq!(format!("y shape: {:?}", y.shape()), "y shape: [1, 2]");`
- `x.expand_dims([0, 2])`:
  - printed: `[[[ 0]\n  [ 1]]]`
  - assertion: `assert_eq!(format!("{y}"), "[[[ 0]\n  [ 1]]]");`
  - `y shape`: printed `y shape: [1, 2, 1]`,
    assertion `"y shape: [1, 2, 1]"`.
- Existing non-displayed blocks now also string-asserted:
  - `expand_dims(-1)`: printed `[[ 0]\n [ 1]]` → `"[[ 0]\n [ 1]]"`,
    `y shape: [2, 1]` → `"y shape: [2, 1]"`;
  - `expand_dims([0, 1])`: printed `[[[ 0 1]]]` → `"[[[ 0 1]]]"`,
    `y shape: [1, 1, 2]` → `"y shape: [1, 1, 2]"`.
- Shape assertions added:
  - `assert_eq!(x.expand_dims(0).shape(), &[1, 2]);`
  - `assert_eq!(x.expand_dims([0, 2]).shape(), &[1, 2, 1]);`
  - `assert_eq!(x.expand_dims(-1).shape(), &[2, 1]);`
  - `assert_eq!(x.expand_dims(()).shape(), &[2]);`

### Docstring mismatch in `expand_dims.rs`

- `src/tensor/manipulation/expand_dims.rs` (`[0, 2]` example) currently says:
  `// [[[ 0]]`
  `//  [[ 1]]]`
  Real output is:
  `// [[[ 0]`
  `//   [ 1]]]`
  i.e. `[[[ 0]\n  [ 1]]]`. Suggested replacement:
  `// [[[ 0]` / `//   [ 1]]]`.

## 7. `test_moveaxis.rs`

### 7.1 `doc_draft::manipulation::test_moveaxis::doc_moveaxis::test_doc_shapes` — PASS (new)

`let x: Tensor<f64, _> = rt::zeros(([3, 4, 5], &device));`

- `assert_eq!(x.moveaxis(0, -1).shape(), &[4, 5, 3]);`
- `assert_eq!(x.moveaxis([0, 1], [-1, -2]).shape(), &[5, 4, 3]);`
- `assert_eq!(x.moveaxis(-1, 0).shape(), &[5, 3, 4]);`

(These three slice assertions already existed in `test_doc`; the new test adds
them in the requested direct form. `test_doc` additionally now string-asserts
the printed shapes.)

### 7.2 `doc_draft::manipulation::test_moveaxis::doc_moveaxis::test_doc` — PASS (extended)

- `moveaxis(0, -1)`: printed `[4, 5, 3]`, assertion `"[4, 5, 3]"`.
- `moveaxis([0, 1], [-1, -2])`: printed `[5, 4, 3]`, assertion `"[5, 4, 3]"`.
- `moveaxis(-1, 0)` (doc-hidden): printed `[5, 3, 4]`, assertion `"[5, 3, 4]"`.

Matches the current `moveaxis` docstring comments.

## Docstring fixes needed in `src/` (writer-owned)

1. `rstsr-core/src/tensor/manipulation/to_layout.rs`: flatten example comment
   `// [ 0 1 2 3 4 5 6 7 8 9 10 11]` → `// [ 0 1 2 ... 9 10 11]`.
2. `rstsr-core/src/tensor/manipulation/expand_dims.rs`: `[0, 2]` example
   comment `// [[[ 0]]` / `//  [[ 1]]]` → `// [[[ 0]` / `//   [ 1]]]`
   (actual `"[[[ 0]\n  [ 1]]]"`).
3. `to_layout` order-dependence: `arange(12).into_shape([3,4]).to_layout([12].c())`
   prints `[ 0 1 2 ... 9 10 11]` under **both** RowMajor and ColMajor defaults, so
   it is not an order-difference example. `[2, 6].c()` does differ
   (RowMajor `[[ 0 1 2 3 4 5]\n [ 6 7 8 9 10 11]]`, ColMajor
   `[[ 0 2 4 6 8 10]\n [ 1 3 5 7 9 11]]`); a C-layout
   `tensor_from_nested!` input under ColMajor flattens to
   `[ 0 4 8 ... 3 7 11]` (full `[0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]`).

No other mismatch was found between the current comments of the seven
functions' displayed examples and the real printed outputs.

## Follow-up

Status: follow-up A, B, and D complete; C captured from a scratch project
under `/tmp/c1-compile-fail` (no repo file touched for C, nothing committed).
Only `test_to_layout.rs` was edited in this follow-up; the other six test
files are unchanged since the first report.

### A. Real order difference in `test_to_layout.rs` (`[2, 6].c()`)

`test_doc_order_difference` now uses a shape-changing `[2, 6].c()` target
under RowMajor-default and ColMajor-default devices, per the requested
snippet. The old `[12].c()` case is kept, renamed
`test_doc_flatten_same_sequence`.

- Test: `doc_draft::manipulation::test_to_layout::doc_to_layout::test_doc_order_difference` — PASS
  - RowMajor-default printed string (asserted):
    `"[[ 0 1 2 3 4 5]\n [ 6 7 8 9 10 11]]"`
  - ColMajor-default printed string (asserted):
    `"[[ 0 2 4 6 8 10]\n [ 1 3 5 7 9 11]]"`
  - Shapes: `assert_eq!(b_row.shape(), &[2, 6]);` and
    `assert_eq!(b_col.shape(), &[2, 6]);` both pass.
  - The two printed strings really differ, as expected.
- Test: `doc_draft::manipulation::test_to_layout::doc_to_layout::test_doc_flatten_same_sequence` — PASS
  - Both RowMajor-default and ColMajor-default `[12].c()` prints:
    `"[ 0 1 2 ... 9 10 11]"` (identical; unchanged finding from §1.1/§1.3).

### B. C-layout input under a ColMajor device

- Test: `doc_draft::manipulation::test_to_layout::doc_to_layout::test_doc_c_layout_flatten_col_major` — PASS
- Code:
  `let mut col_device = TESTCFG.device.clone(); col_device.set_default_order(ColMajor);`
  `let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &col_device);`
  `let b = a.to_layout([6].c()); println!("{b}");`
- Exact printed string (asserted verbatim):
  `"[ 0 3 1 4 2 5]"`
  (not truncated: 6 elements is within `MAX_PRINT = 8`)
- Shape assertion: `assert_eq!(b.shape(), &[6]);` passes.

This is the case where the flattened order differs from the row-major value
order: the C-layout `[[0, 1, 2], [3, 4, 5]]` is read in the ColMajor device's
F traversal, giving `0, 3, 1, 4, 2, 5`.

### C. Real `compile_fail` transcripts

Scratch project created at `/tmp/c1-compile-fail/` (no repo file edited):

- `Cargo.toml`: package `c1-compile-fail`, `rstsr = { path = "/home/a/rstsr_pack/rstsr/rstsr" }` (default features).
- `rust-toolchain.toml`: `channel = "nightly"` (scratch build used
  `rustc 1.102.0-nightly (852931e6d 2026-12-01)`, `cargo 1.102.0-nightly (39eba940b 2026-11-27)`).
- `src/bin/reshape_cow.rs` and `src/bin/broadcast_static.rs` contain exactly
  the requested snippets.
- Build commands (each separately):
  - `cd /tmp/c1-compile-fail && CARGO_TARGET_DIR=/tmp/c1-compile-fail/target cargo build --bin reshape_cow`
  - `cd /tmp/c1-compile-fail && CARGO_TARGET_DIR=/tmp/c1-compile-fail/target cargo build --bin broadcast_static`
- Both builds compiled all dependencies successfully and then failed on the
  bin with exit code 101, as expected for `compile_fail` documentation.
  No offline/registry blocker was hit: Cargo resolved and locked 166 packages
  from the configured `rsproxy-sparse` registry. Full stderr logs are at
  `/tmp/c1-compile-fail/reshape_cow.err` and
  `/tmp/c1-compile-fail/broadcast_static.err`; the relevant blocks are copied
  verbatim below.

#### C.1 `reshape_cow.rs` — exact relevant stderr

```text
error[E0716]: temporary value dropped while borrowed
 --> src/bin/reshape_cow.rs:5:13
  |
5 |     let a = rt::arange((6, &device)).reshape([2, 3]);
  |             ^^^^^^^^^^^^^^^^^^^^^^^^                - temporary value is freed at the end of this statement
  |             |
  |             creates a temporary value which is freed while still in use
6 |     println!("a: {:?}", a);
  |                         - borrow later used here
  |
help: consider using a `let` binding to create a longer lived value
  |
5 ~     let binding = rt::arange((6, &device));
6 ~     let a = binding.reshape([2, 3]);
  |

For more information about this error, try `rustc --explain E0716`.
error: could not compile `c1-compile-fail` (bin "reshape_cow") due to 1 previous error
```

#### C.2 `broadcast_static.rs` — exact relevant stderr

```text
error[E0271]: type mismatch resolving `<Vec<usize> as DimMaxAPI<[usize; 1]>>::Max == [usize; 1]`
   --> src/bin/broadcast_static.rs:6:35
    |
  6 |     let result = rt::broadcast_to(&input_array, [3]);
    |                  ---------------- ^^^^^^^^^^^^ expected `[usize; 1]`, found `Vec<usize>`
    |                  |
    |                  required by a bound introduced by this call
    |
    = note: expected array `[usize; 1]`
              found struct `std::vec::Vec<usize>`
note: required by a bound in `broadcast_to`
   --> /home/a/rstsr_pack/rstsr/rstsr-core/src/tensor/manipulation/broadcast.rs:610:31
    |
608 | pub fn to_broadcast<R, T, B, D, D2>(tensor: &TensorAny<R, T, B, D>, shape: D2) -> TensorView<'_, T, B, D2>
609 | where
610 |     D: DimAPI + DimMaxAPI<D2, Max = D2>,
    |                               ^^^^^^^^ required by this bound in `to_broadcast`

For more information about this error, try `rustc --explain E0271`.
error: could not compile `c1-compile-fail` (bin "broadcast_static") due to 1 previous error
```

### D. Re-run of the doc_ test suite

- Command (exact, from `/home/a/rstsr_pack/rstsr`, without `--nocapture`):
  `cargo test -p rstsr-core --test entry_row_cpu --features "backtrace row_major" --no-default-features -- doc_ --test-threads=1`
- Result:
  `test result: ok. 176 passed; 0 failed; 0 ignored; 0 measured; 621 filtered out; finished in 0.01s`
  (exit code 0; 2 more tests than the first report because the old
  `test_doc_order_difference` was replaced by `test_doc_order_difference`
  plus `test_doc_flatten_same_sequence`, and
  `test_doc_c_layout_flatten_col_major` was added).
- All three `test_to_layout` follow-up tests pass; all other 170 tests still
  pass. (`test_to_layout` now has 6 tests; the remaining 170 tests in the
  other doc modules are unchanged and pass.)

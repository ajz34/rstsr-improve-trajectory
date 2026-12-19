# PHASE3-C1-DOCODE-E: per-order doc_draft examples and output assertions (reshape / into_compatible_shape / roll / repeat)

Status: complete. All added tests pass. Only these four files were edited (plus
this report); no `src/`, other tests, Cargo files, or commits were touched.

- Repository / branch / HEAD: `rstsr` at `261217/docs-revamp`, HEAD `00492a46`
  (uncommitted C1 doc edits and other workers' changes present in the tree).
- Files edited (under `rstsr-core/tests/doc_draft/manipulation/`):
  - `test_reshape.rs` (+91 lines)
  - `test_into_compatible_shape.rs` (+38 lines)
  - `test_roll.rs` (+31 lines)
  - `test_repeat.rs` (+14 lines)
- Command run (exact, from `/home/a/rstsr_pack/rstsr`):
  `cargo test -p rstsr-core --test entry_row_cpu --features "backtrace row_major" --no-default-features -- doc_ --test-threads=1 --nocapture`
- Final result (`entry_row_cpu`, exit code 0):
  `test result: ok. 204 passed; 0 failed; 0 ignored; 0 measured; 621 filtered out; finished in 0.02s`
- New tests added: **7** (all pass):
  1. `doc_draft::manipulation::test_reshape::doc_reshape::test_doc_with_args_order`
  2. `doc_draft::manipulation::test_reshape::doc_reshape::test_doc_change_shape_col_major`
  3. `doc_draft::manipulation::test_reshape::doc_reshape::test_doc_into_shape_col_major`
  4. `doc_draft::manipulation::test_into_compatible_shape::doc_into_compatible_shape::test_doc_col_major`
  5. `doc_draft::manipulation::test_roll::doc_roll::test_doc_order_row_major`
  6. `doc_draft::manipulation::test_roll::doc_roll::test_doc_flattened_shape_preserved`
  7. `doc_draft::manipulation::test_repeat::doc_repeat::test_doc_order_row_major`
- Notation: all strings below are shown in Rust-escaped form exactly as used in
  the `assert_eq!` calls (`\n` for newline). Every printed line was produced by
  the final green run (`--nocapture`); the printed output is asserted verbatim.
- A temporary probe pass (same command) was used to read the real strings before
  writing the final assertions; all probes were removed. The probe run showed one
  unrelated failure outside this worker's scope
  (`doc_draft::linalg::test_ext_linalg::doc_ext_cross::test_doc_rank_differing_order`,
  in `test_ext_linalg.rs`, not edited by this worker); it was already fixed in
  the working tree by the time of the final run, which had 0 failures.

## Summary

| # | Case | Test | Result |
| --- | --- | --- | --- |
| 1 | `reshape_with_args` order/copy example | `doc_reshape::test_doc_with_args_order` | PASS |
| 2 | `change_shape` Row vs Col (result + layout) | `doc_reshape::test_doc_change_shape_col_major` | PASS |
| 3 | `into_shape` Row vs Col | `doc_reshape::test_doc_into_shape_col_major` | PASS |
| 4 | `to_compatible_shape_f` ColMajor tensor (Col/Row order) | `doc_into_compatible_shape::test_doc_col_major` | PASS |
| 5a | `roll` flattened RowMajor (nested input) | `doc_roll::test_doc_order_row_major` | PASS |
| 5b | `roll` flattened shape-preserving | `doc_roll::test_doc_flattened_shape_preserved` | PASS |
| 6 | `repeat` flattened RowMajor half | `doc_repeat::test_doc_order_row_major` | PASS |

## 1. `test_reshape.rs` — `doc_reshape::test_doc_with_args_order` — PASS

Code added (`test_reshape.rs:384-405`): RowMajor-default device; the exact
requested snippet:

```rust
let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
let r = a.reshape_with_args([3, 2], RowMajor);
println!("{r}");
let c = a.reshape_with_args([3, 2], (ColMajor, true));
println!("{c}");
assert!(c.is_owned());
```

Exact printed strings (each asserted):

- `r` (`RowMajor` read/write, view/copy-default):
  `"[[ 0 1]\n [ 2 3]\n [ 4 5]]"`
- `c` (`(ColMajor, true)`, copy forced, owned):
  `"[[ 0 4]\n [ 3 2]\n [ 1 5]]"`
- `c.is_owned()`: `true` (`assert!(c.is_owned())` passes; value also observed in
  the temporary probe as `PROBE with_args c.is_owned = true`).

Existing `overload_list` coverage and whether it matches:

- `c.reshape_with_args([3, 2], true)` asserts `"[[ 0 1]\n [ 2 3]\n [ 4 5]]"`
  (`test_reshape.rs:345`).
- `c.reshape_with_args([3, 2], (RowMajor, true))` asserts
  `"[[ 0 1]\n [ 2 3]\n [ 4 5]]"` (`test_reshape.rs:367`).
- `c.reshape_with_args([3, 2], ColMajor)` asserts
  `"[[ 0 4]\n [ 3 2]\n [ 1 5]]"` (`test_reshape.rs:359`).
- `c.reshape_with_args([6], (ColMajor, Some(true)))` asserts
  `"[ 0 3 1 4 2 5]"` (`test_reshape.rs:373`; different shape).

So both new strings match existing `overload_list` assertions for equivalent
calls. The exact `(ColMajor, true)` spelling on `[3, 2]` itself was not previously
tested, but yields the same output as `ColMajor` on `[3, 2]`.

## 2. `test_reshape.rs` — `doc_reshape::test_doc_change_shape_col_major` — PASS

Placed in existing module `doc_reshape` (no new module). Code added
(`test_reshape.rs:407-446`): builds `let a = rt::arange((6, &d)).into_shape([2, 3]);`
under a RowMajor-default device and a ColMajor-default device, then
`let b = a.change_shape([3, 2]); println!("{b}"); println!("{:?}", b.layout());`.

Exact printed strings (each asserted per device):

RowMajor-default device:

- `b`: `"[[ 0 1]\n [ 2 3]\n [ 4 5]]"`
- `b.layout()`:
  `"2-Dim (dyn), contiguous: Cc\nshape: [3, 2], stride: [2, 1], offset: 0"`

ColMajor-default device:

- `b`: `"[[ 0 3]\n [ 1 4]\n [ 2 5]]"`
- `b.layout()`:
  `"2-Dim (dyn), contiguous: Ff\nshape: [3, 2], stride: [1, 3], offset: 0"`

Note for the writer: the ColMajor input `a` is itself
`"[[ 0 2 4]\n [ 1 3 5]]"` (an F-contiguous `[2, 3]` tensor from
`arange(6).into_shape([2, 3])`), not `[[0, 1, 2], [3, 4, 5]]`. This differs from
the C-layout `tensor_from_nested!` input in the existing
`elaborated_diff_row_col` example, where ColMajor `reshape([3, 2])` gives
`[[0, 4], [3, 2], [1, 5]]`. Only `b` and `b.layout()` are printed/asserted in
the final test; `a`'s value above is a probe observation, not an asserted
display (add an assertion if the docstring displays `a`).

## 3. `test_reshape.rs` — `doc_reshape::test_doc_into_shape_col_major` — PASS

Placed in existing module `doc_reshape`. Code added (`test_reshape.rs:448-473`):
under RowMajor-default and ColMajor-default devices,
`let a = rt::arange((6, &d)).into_shape([2, 3]); let b = a.into_shape([3, 2]); println!("{b}");`.

Exact printed strings (each asserted):

- RowMajor-default device: `"[[ 0 1]\n [ 2 3]\n [ 4 5]]"`
- ColMajor-default device: `"[[ 0 3]\n [ 1 4]\n [ 2 5]]"`

Both are owned `Tensor` results (`into_shape` always returns an owned tensor).
These match the `change_shape` displays in §2 for the same construction. Again,
this differs from the existing `tensor_from_nested!` + ColMajor example in the
`reshape` docstring; the docstring should use the same
`arange(6, &d).into_shape([2, 3])` construction if it quotes these outputs.

## 4. `test_into_compatible_shape.rs` — `doc_into_compatible_shape::test_doc_col_major` — PASS

Code added (`test_into_compatible_shape.rs:61-98`): ColMajor-default device,
then the exact tensor from the existing RowMajor example:

```rust
let a = rt::arange((288, &col_device)).into_shape([4, 8, 9]).into_slice((.., 0..6, ..));
```

Its layout (`a.layout()`, from probe; not printed in the final test):
`"3-Dim (dyn), contiguous: f\nshape: [4, 6, 9], stride: [1, 4, 32], offset: 0"`.

Exact printed booleans (all asserted):

| Call | Printed |
| --- | --- |
| `a.to_compatible_shape_f([4, 6 * 9], ColMajor).is_ok()` | `false` |
| `a.to_compatible_shape_f([4 * 6, 9], ColMajor).is_err()` | `false` |
| `a.to_compatible_shape_f([4, 6 * 9], RowMajor).is_ok()` | `false` |
| `a.to_compatible_shape_f([4 * 6, 9], RowMajor).is_err()` | `true` |
| `a.to_compatible_shape_f([4, 6 * 9], ColMajor).is_err()` (complementary) | `true` |
| `a.to_compatible_shape_f([4 * 6, 9], ColMajor).is_ok()` (complementary) | `true` |

Interpretation for the docstring:

- With explicit `ColMajor` order, the roles swap relative to the existing RowMajor
  example: `[4, 6 * 9]` is layout-incompatible (`is_ok = false`, `is_err = true`),
  and `[4 * 6, 9]` is layout-compatible (`is_err = false`, `is_ok = true`).
- With explicit `RowMajor` order on the same ColMajor-device tensor, **both**
  merges are incompatible (`[4, 6 * 9]`: `is_ok = false`; `[4 * 6, 9]`:
  `is_err = true`).
- Because the order argument is explicit, the device default order is not used by
  these calls; `ColMajor` being the device default only affects the tensor
  construction (`arange(...).into_shape(...)` produces the F-preferred `[4, 6, 9]`
  slice above).
- The final print block outputs in order: `false`, `false`, `false`, `true`,
  `true`, `true` (the first `false` appears on the test-name line in cargo
  output). The first four are the requested calls; the last two are complementary
  checks added so a mirrored ColMajor example showing `true` values is directly
  asserted.

## 5. `test_roll.rs` — two tests — both PASS

### 5a. `doc_roll::test_doc_order_row_major` — PASS

Code added (`test_roll.rs:58-71`): RowMajor-default device,
`let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device); let b = rt::roll(&a, (1, None)); println!("{b}");`.

- Exact printed string (asserted): `"[[ 5 0 1]\n [ 2 3 4]]"`
- Matches the current docstring's RowMajor half
  (`src/tensor/manipulation/roll.rs:451-452`: `// [[ 5 0 1]` / `//  [ 2 3 4]]`).
- The ColMajor half of the docstring pair was not part of this task; no RowMajor/ColMajor
  pair test is added here beyond the RowMajor half.

### 5b. `doc_roll::test_doc_flattened_shape_preserved` — PASS

Code added (`test_roll.rs:73-87`): RowMajor-default device,
`let a = rt::arange((10, &device)).into_shape([2, 5]); let b = rt::roll(&a, (1, None)); println!("{b}");`.

- Exact printed string (asserted): `"[[ 9 0 1 2 3]\n [ 4 5 6 7 8]]"`
- Shape assertion: `assert_eq!(b.shape(), &[2, 5]);` passes.
- Matches the current docstring (`roll.rs:433-434`).

## 6. `test_repeat.rs` — `doc_repeat::test_doc_order_row_major` — PASS

Code added (`test_repeat.rs:56-68`): RowMajor-default device,
`let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device); let b = rt::repeat(&a, ([2, 1, 1, 1, 1, 1], None)); println!("{b}");`.

- Exact printed string (asserted): `"[ 0 0 1 2 3 4 5]"`
- 7 elements, so not truncated by the display limits; matches the current
  docstring's RowMajor half (`src/tensor/manipulation/repeat.rs:384-385`).
- Only the RowMajor half was requested; the ColMajor half of the docstring pair
  remains without a doc_draft twin from this task.

## Notes / leftovers

- No temporary probe tests remain (`grep -c tmp_probe` on the final log = 0).
- No docstring or `src/` files were edited; reported values above are the
  evidence for the doc writer to update docstring comments.
- Existing doc comment `elaborated_clone_occasion` saying a sliced `[4, 6, 9]`
  layout is `contiguous: c` matches the real output (the slice is c-preferred
  but not c-contiguous because backing storage is 288), while compact
  `[3, 2]` results in §2 print `Cc` / `Ff`.
- Total final test suite: **204 passed, 0 failed, 0 ignored, 621 filtered out**
  (exit code 0); **7 new tests** all pass.

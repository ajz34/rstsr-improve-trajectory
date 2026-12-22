# G3c-initial repair facts: `PinvRtol` order notice, redundant rustdoc links, Array API conformance intro

Date: 2026-12-18. Read-only code-comprehension scout report for authorized
G3c-initial.

- RSTSR repository: `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp`,
  HEAD `e3827d62`. Worktree clean before and after the scout.
- No source edits, commits, fetches, rebases, archived-branch inspection
  (`261216/docs-revamp`), historical implementation-commit inspection, or
  `pinv` family full-doc batch were performed. `cargo doc` wrote only under
  `target/doc`.
- Paths below are relative to the RSTSR repository unless prefixed with
  `rstsr-improve-trajectory/` or `rstsr-agents/` (the latter lives inside RSTSR).
- Rustdoc commands were run from `/home/a/rstsr_pack/rstsr` with the required
  preprocessor header flag.

## 1. Baseline rustdoc results (reproduction)

Commands (all exited 0):

```text
RUSTDOCFLAGS='--html-in-header katex-header.html' cargo doc --no-deps -p rstsr-linalg-traits --features faer
RUSTDOCFLAGS='--html-in-header katex-header.html' cargo doc --no-deps -p rstsr-core
RUSTDOCFLAGS='--html-in-header katex-header.html' cargo doc --no-deps -p rstsr --features 'default openblas linalg sci tblis dlpack'
```

Warnings observed at clean HEAD `e3827d62`:

| Crate | Warnings | Exact locations |
| --- | --- | --- |
| `rstsr-linalg-traits` (`--features faer`) | 1 | `src/traits_def.rs:521:37` |
| `rstsr-core` | 3 | `src/format/mod.rs:1:36`, `src/format/mod.rs:2:18`, `src/format/mod.rs:2:56` |
| `rstsr` facade (`default openblas linalg sci tblis dlpack`) | 0 | none |

All four are `rustdoc::redundant_explicit_links` warnings; no other warnings
were emitted. This matches the recorded baseline of three + one warnings in
`rstsr-improve-trajectory/2026-12-17-docs-revamp/G3A-API-POLICY.md:36-38`
(and the one pre-existing `pinv` warning recorded for G3b in
`rstsr-improve-trajectory/2026-12-17-docs-revamp/G3B-EIGH-EXEMPLAR.md:54`).
The G3a baseline cited `traits_def.rs:386`; after G3b inserted the Eigh
documentation above it, the same `PinvRtol` link is now at line 521.

Warning details (rustdoc output):

```text
warning: redundant explicit link target
   --> rstsr-linalg-traits/src/traits_def.rs:521:37
    |
521 | /// Relative tolerance for [`pinv`](crate::traits_def::pinv): singular values at
    |                             ------  ^^^^^^^^^^^^^^^^^^^^^^^ explicit target is redundant
    |                             |
    |                             because label contains path that resolves to same destination
help: remove explicit link target
```

```text
warning: redundant explicit link target
 --> rstsr-core/src/format/mod.rs:1:36
  |
1 | //! Tensor formatting: [`Display`](core::fmt::Display), [`Debug`],
  |                         ---------  ^^^^^^^^^^^^^^^^^^ explicit target is redundant
help: remove explicit link target

warning: redundant explicit link target
 --> rstsr-core/src/format/mod.rs:2:18
  |
2 | //! [`LowerExp`](core::fmt::LowerExp) and [`UpperExp`](core::fmt::UpperExp)
  |      ----------  ^^^^^^^^^^^^^^^^^^^ explicit target is redundant
help: remove explicit link target

warning: redundant explicit link target
 --> rstsr-core/src/format/mod.rs:2:56
  |
2 | //! [`LowerExp`](core::fmt::LowerExp) and [`UpperExp`](core::fmt::UpperExp)
  |                                            ----------  ^^^^^^^^^^^^^^^^^^^ explicit target is redundant
help: remove explicit link target
```

Each warning notes that the label itself resolves to the same destination as
the explicit target and that `#[warn(rustdoc::redundant_explicit_links)]` is
on by default.

---

## 2. A. `PinvRtol` matrix-axis / order / broadcast notice

### 2.1 Verdict

The Order notice at `rstsr-linalg-traits/src/traits_def.rs:528-534` (inside
the `PinvRtol` docs, current lines 521-540) is factually inverted on two
points:

1. It says the input's two matrix axes are **leading under a row-major
   device** and **trailing under a column-major device**. The source rule is
   the reverse: **last two under `RowMajor`, first two under `ColMajor`**.
2. It says that under a column-major device the matrix axes are **right-most**.
   They are **first two / left-most**.

The batch statement (“the batch is whatever remains”) and the general
“broadcast against the batch in that same device order” statement are correct
in direction, but should be made precise: the tolerance is broadcast **to the
batch shape** (not to the whole input shape), right-aligned under `RowMajor`
and left-aligned under `ColMajor`.

The parallel `MatrixRankRtol` notice at
`rstsr-linalg-traits/src/traits_def.rs:1323-1329` is already correct and is
the model to mirror.

The tracker records the known defect (with pre-G3b line numbers) at
`rstsr-linalg-traits/tests/tracking/doc_coverage.csv:75`.

### 2.2 Verified semantics

| Device default order | Matrix axes | Batch axes | `PinvRtol::Array` broadcast |
| --- | --- | --- | --- |
| `RowMajor` | last two: `shape(x)[-2:]` | leading: `shape(x)[:-2]` | broadcast **to the batch shape**, right/trailing-aligned (NumPy's rule) |
| `ColMajor` | first two: `shape(x)[:2]` | trailing: `shape(x)[2:]` | broadcast **to the batch shape**, left/leading-aligned |

Shape examples:

- RowMajor input shape `(B1, B2, M, N)`: matrix axes `(M, N)`, batch
  `(B1, B2)`. An rtol of shape `(B2,)` or `(B1, 1)` broadcasts to the batch;
  a 0-d rtol applies to every matrix.
- ColMajor input shape `(M, N, B1, B2)`: matrix axes `(M, N)`, batch
  `(B1, B2)`. An rtol of shape `(B1,)` or `(1, B2)` broadcasts to the batch;
  `(B2,)` aligns with `B1` (so it only fits when `B1 == 1` or `B1 == B2`), not
  with `B2`.
- A 0-d tolerance tensor (e.g. `rt::from_scalar`) behaves like the scalar
  form for every matrix; the scalar `PinvRtol::Float` is equivalent in result.

### 2.3 Source evidence

Order split (shared stack machinery):

- `rstsr-linalg-traits/src/stack.rs:3-5`: module doc: inner_ndim per-matrix
  axes are last under `RowMajor`, first under `ColMajor`; every other axis is
  batch.
- `rstsr-linalg-traits/src/stack.rs:17-26`: `stack_split_shape` —
  `RowMajor => (shape[..ndim-inner], shape[ndim-inner..])`,
  `ColMajor => (shape[inner..], shape[..inner])`.
- `rstsr-linalg-traits/src/stack.rs:28-34`: `stack_shape` — `RowMajor`
  concatenates `[batch, inner]`, `ColMajor` concatenates `[inner, batch]`.
- `rstsr-linalg-traits/src/faer_impl/batch.rs:1-6`: module doc repeats the
  matrix/batch convention.
- `rstsr-linalg-traits/src/faer_impl/batch.rs:10-22`: `stack_shape` and
  `batch_and_matrix_shape` —
  `RowMajor => (shape[..ndim-2], [shape[ndim-2], shape[ndim-1]])`,
  `ColMajor => (shape[2..], [shape[0], shape[1]])`.
- Tests: `rstsr-linalg-traits/src/stack.rs:387-417` (`row_major_stack_offsets`
  and `col_major_stack_offsets`) verify batch `[2]` + inner `[3,4]` for
  RowMajor `[2,3,4].c()` and ColMajor `[3,4,2].f()`.

`pinv` implementation:

- `rstsr-linalg-traits/src/faer_impl/pinv.rs:92-94`: `order =
  device.default_order()`; `(batch_shape, [m, n]) =
  batch_and_matrix_shape(a.shape(), order)`.
- `rstsr-linalg-traits/src/faer_impl/pinv.rs:98-101`: for
  `PinvRtol::Array(t)`, checks `t.device().same_device(&device)` and
  `broadcast_shapes_f(&[t.shape().to_vec(), batch_shape.clone()], order)`.
- `rstsr-linalg-traits/src/faer_impl/pinv.rs:114-133`: materializes the
  tolerance: `target = stack_shape(&batch_shape, &[1, 1], order)`,
  `src = into_broadcast_f(t.view(), batch_shape.clone())`,
  `batch_rtol.assign_f(src)`, `per_matrix = batch_rtol.into_shape_f(target)`,
  then `map_stack_slices2x1` pairs each matrix slice with the matching
  tolerance slice and reads `r_slice[[0, 0]]`.
- `rstsr-linalg-traits/src/faer_impl/pinv.rs:135-145`: `None`/`Float` branch
  (no per-matrix array).
- `rstsr-linalg-traits/src/faer_impl/pinv.rs:22-26`: `None` default
  `max(m, n) * eps`; `:45-46`: threshold `atol + rtol * maxs`, rank counts
  singular values `x > val`.
- `rstsr-linalg-traits/src/faer_impl/pinv.rs:106,112`: output shape follows
  the same order: `stack_shape(&batch_shape, &[n, m], order)`.
- `rstsr-linalg-traits/src/faer_impl/pinv.rs:56-57,110,130,142,150`: `rank`
  is the largest per-matrix rank across the batch (array API drops it).
- `rstsr-linalg-traits/src/faer_impl/pinv.rs:199-212`: only `DeviceFaer` has a
  `PinvAPI` impl accepting `(Tr, A: TryInto<PinvRtol<..., DeviceFaer>>)`.
  BLAS (`rstsr-linalg-traits/src/blas_impl/pinv.rs:56-125`) and CUDA
  (`crates-device/rstsr-cuda/src/linalg/func_impl/pinv.rs:68-127`) accept only
  scalar/`atol` forms. Current docs do not claim array tolerance for other
  devices; adding device availability would be scope expansion.

Broadcast alignment and device-order matching:

- `rstsr-common/src/layout/broadcast.rs:31-37`: `broadcast_shape` reverses both
  shapes for `ColMajor` before performing right-aligned broadcasting, then
  reverses back at `:84-89`. Therefore `RowMajor` aligns from the right
  (trailing) and `ColMajor` aligns from the left (leading).
- `rstsr-core/src/tensor/manipulation/broadcast.rs:111-127`:
  `broadcast_shapes_f` iterates `broadcast_shape(..., order)`.
- `rstsr-core/src/tensor/manipulation/broadcast.rs:439-456`:
  `into_broadcast_f` uses the tensor's device default order and asserts that
  the broadcast result equals the target shape, so the tolerance must broadcast
  to the batch shape (not add extra outer axes).
- `rstsr-common/src/flags.rs:58-66`: `FlagOrder::default()` is `RowMajor`
  unless the `col_major` feature is enabled.
- `rstsr-core/src/device_faer/device.rs:47-50`: `DeviceFaer::same_device`
  compares both `get_num_threads()` and `default_order()`, so a tolerance
  tensor on a different-order device is rejected and broadcast order is
  unambiguous.

### 2.4 Tests

- `rstsr-linalg-traits/tests/test_faer_func/func_f64.rs:174-204`
  `test_pinv_rtol`: RowMajor default. Stack `[2,2,2]` is treated as batch
  `[2]` + matrix `[2,2]`; rtol shape `[2]` supplies one tolerance per matrix
  (`:192-203`); scalar vs 0-d tensor agree (`:186-190`); default, `()`, and
  `None` agree (`:179-184`).
- `rstsr-linalg-traits/tests/test_faer_func/func_f64.rs:206-228`
  `test_pinv_rtol_empty_and_mismatch`: empty batch `[0,1,1]` with empty rtol
  `[0]` works; a RowMajor input with a ColMajor tolerance tensor errors
  (`:218-225`); scalar has no device (`:227`).
- `rstsr-linalg-traits/tests/test_faer_func/func_f64.rs:231-245`
  `test_pinv_empty`: zero-size matrix axes produce transposed zero pinv and
  rank 0.
- Closest analogous batch/rtol coverage for another family:
  `func_f64.rs:932-966` (`test_matrix_rank_nd` RowMajor rtol array;
  `test_matrix_rank_colmajor` ColMajor batch). The BLAS `matrix_rank` module
  doc (`rstsr-linalg-traits/src/blas_impl/matrix_rank.rs:25-30`) states the
  same convention explicitly, and its validation asserts broadcast shape ==
  batch shape (`:46-56`).

### 2.5 Test-gap note

**There is no `pinv` test covering `ColMajor` batch/rtol semantics.** The
ColMajor rule is established by the shared `stack`/`batch` source code and the
`stack.rs` unit tests, plus analogous `matrix_rank` tests; no test currently
executes `pinv` with a ColMajor stack or a ColMajor `PinvRtol::Array`. If the
G3c gate requires direct executable evidence, that needs a test addition, which
is outside this doc-only scout's scope.

### 2.6 Recommended replacement prose

Replace `rstsr-linalg-traits/src/traits_def.rs:528-534` (the entire
`**Order notice.**` paragraph) with:

```rust
/// **Order notice.** The input's two matrix axes are its *trailing* axes under a
/// row-major device but its *leading* axes under a column-major one; the batch
/// is whatever remains, and an [`Array`](PinvRtol::Array) tolerance is broadcast
/// to the batch shape in that same device order. On a row-major device the
/// matrix axes are the last two, so the batch is `shape(x)[:-2]` and the
/// tolerance is right-aligned against it (NumPy's rule); on a column-major
/// device the matrix axes are the first two, the batch is `shape(x)[2:]`, and
/// the tolerance is left-aligned against it.
```

Properties of this replacement:

- Fixes both inversions and makes the batch slices and alignment explicit.
- Uses no new links, so it cannot add a new `redundant_explicit_links` warning.
- Keeps the required `[`Array`](PinvRtol::Array)` link (it did not warn).
- Mirrors the correct `MatrixRankRtol` notice; the RowMajor “NumPy trailing
  alignment” statement is consistent with NumPy's rcond broadcasting
  (`rcond[..., newaxis] * amax(s, axis=-1, keepdims=True)` at
  `~/Git-Others/numpy/numpy/linalg/_linalg.py:2259`).

**Optional precision edit — `rstsr-linalg-traits/src/traits_def.rs:549`**
(currently “One tolerance per matrix, broadcast against the batch in device
order”). The code accepts a 0-d tensor and broadcasts it to every matrix; any
other shape must broadcast to the batch shape. Suggested:

```rust
/// A 0-d tolerance applies to every matrix; any other shape must broadcast to
/// the batch shape in device order.
```

This is optional and narrower than the mandatory notice repair.

---

## 3. B. Recorded redundant rustdoc links — exact links and minimal edits

### 3.1 Exact links and minimal source fixes

| Location | Current source link | Minimal edit |
| --- | --- | --- |
| `rstsr-linalg-traits/src/traits_def.rs:521:37` | `[`pinv`](crate::traits_def::pinv)` | `[`pinv`]` |
| `rstsr-core/src/format/mod.rs:1:36` | `[`Display`](core::fmt::Display)` | `[`Display`]` |
| `rstsr-core/src/format/mod.rs:2:18` | `[`LowerExp`](core::fmt::LowerExp)` | `[`LowerExp`]` |
| `rstsr-core/src/format/mod.rs:2:56` | `[`UpperExp`](core::fmt::UpperExp)` | `[`UpperExp`]` |

Exact minimal edits:

- `rstsr-linalg-traits/src/traits_def.rs:521`:
  ```rust
  /// Relative tolerance for [`pinv`]: singular values at
  ```
  (rest of the line unchanged; this line is also the start of the `PinvRtol`
  docs whose Order notice is repaired in section 2.6).

- `rstsr-core/src/format/mod.rs:1-2`:
  ```rust
  //! Tensor formatting: [`Display`], [`Debug`],
  //! [`LowerExp`] and [`UpperExp`]
  ```
  Lines 3 onward (“`//! implementations for tensor types.`” and the rest)
  remain unchanged.

### 3.2 Why navigation is preserved

- Rustdoc's warning states that the label path resolves to the same destination
  as the explicit target, and its suggested fix is to remove the explicit
  target. The rendered destinations therefore stay the same.
- Rendered current HTML for `rstsr-core/src/format/mod.rs`:
  - `Display` -> `../prelude_dev/trait.Display.html`
  - `Debug` (already a shortcut link, no warning) ->
    `../prelude_dev/trait.Debug.html`
  - `LowerExp` -> `https://doc.rust-lang.org/nightly/core/fmt/trait.LowerExp.html`
  - `UpperExp` -> `https://doc.rust-lang.org/nightly/core/fmt/trait.UpperExp.html`
- Scope of those names: `Display`/`Debug` come from
  `use crate::prelude_dev::*;` (`rstsr-core/src/format/mod.rs:36`) plus
  `pub use core::fmt::{Debug, Display, Write};`
  (`rstsr-core/src/prelude_dev.rs:13`); `LowerExp`/`UpperExp` come from
  `use core::fmt::{LowerExp, UpperExp};`
  (`rstsr-core/src/format/mod.rs:37`). Shortcut links resolve to the same
  items.
- For `pinv`: the rendered `PinvRtol` page links to `fn.pinv.html`; `pinv` is
  generated in the same `rstsr-linalg-traits/src/traits_def.rs` module (tables
  at lines 60, 115, 166), so `[`pinv`]` resolves to the same `fn pinv` page.

### 3.3 Lint allows and scope boundary

- The accepted G3b scoped allows at `rstsr-linalg-traits/src/traits_def.rs:382`
  (`EighResult`) and `:436` (`EighArgs_`) are unrelated to these four warnings.
  **Do not change them**, and do not add a new lint allow for the four redundant
  links; removing the explicit targets is sufficient and matches rustdoc's
  suggestion.

---

## 4. C. Array API conformance introduction

### 4.1 Current page state

- `rstsr-core/src/docs/array_api_standard.md:1-5`:
  - line 1: `# Array API standard Fulfillment`
  - line 3: “Array API compliance is testified by the
    [`rstsr-faer-py`](https://pypi.org/project/rstsr-faer-py/) package on PyPI,
    which exposes the faer backend as a Python `array_api` namespace and is run
    against the official
    [`array-api-tests`](https://github.com/data-apis/array-api-tests)
    conformance suite.”
  - No version statement at baseline.
- Link state in this file: **191** `data-apis.org/array-api/latest` links and
  **0** versioned Array API links (grep count). No mass rewrite is recommended;
  navigation links remain untouched (see policy
  `rstsr-agents/skills/api-doc-conventions/SKILL.md:408-433` and
  `rstsr-improve-trajectory/2026-12-17-docs-revamp/G3A-API-POLICY.md:46-51`).
- `rstsr/src/docs/array_api_standard.md` is a symlink to
  `rstsr-core/src/docs/array_api_standard.md` (target
  `../../../rstsr-core/src/docs/array_api_standard.md`). The page is included
  by `rstsr-core/src/lib.rs:51-52` and `rstsr/src/lib.rs:53-55`; edit only the
  core file.

### 4.2 Verified target and evidence owner

**Target = Python Array API standard 2025.12:**

- `rstsr-agents/skills/rstsr-faer-py-tests/SKILL.md:12-16`: the namespace is
  `rstsr_faer.api` and the standard is `2025.12`; grading uses the official
  data-apis `array-api-tests` suite pinned to `6c0b59f` (spec submodule
  `5f847a3`), the same pins as the NumPy 2.5.1 baseline.
- `crates-interop/rstsr-faer-py/binding/python/rstsr_faer/api.py:179`:
  `__array_api_version__ = "2025.12"`.
- `crates-interop/rstsr-faer-py/binding/python/rstsr_faer/api.py:232-234`:
  `__array_namespace__(api_version=...)` raises `ValueError` for any other
  version; `:299-304` validates the same in `__array_namespace_info__`.
- `api.py:241`: docstring “Result of `xp.__array_namespace_info__()`
  (standard 2025.12)”; `:258`: 2025.12 indexing-lift rule;
  `:2122`: `__array_api_version__` is in `__all__`.

**Evidence owner:**

- `rstsr-agents/skills/rstsr-faer-py-tests/SKILL.md` owns the suite/spec pins
  (`6c0b59f` / `5f847a3`) and the separate NumPy 2.5.1 baseline
  (`SKILL.md:12-15`, `:24-28`). The in-repo reference-owner table names
  `rstsr-agents/skills/rstsr-faer-py-tests/SKILL.md` and
  `crates-interop/rstsr-faer-py/binding/python/rstsr_faer/api.py` as owners
  for Array API conformance
  (`rstsr-improve-trajectory/2026-12-17-docs-revamp/G3A-API-POLICY.md:190-200`).
  The API index/conformance pages themselves are not version owners (same
  table).
- `crates-interop/rstsr-faer-py/binding/python/rstsr_faer/api.py:1` calls
  `rstsr_faer.api` “the array-API-standard namespace graded by
  array-api-tests”; `:3-17` describes it as a thin Python shim with no numeric
  algorithms and says names absent from the module are rstsr gaps recorded in
  the gap register.
- `crates-interop/rstsr-faer-py/binding/readme.md:1-14` and
  `SKILL.md:184` identify `rstsr-faer-py` as a validation instrument, not for
  general use.
- `rstsr-agents/skills/api-doc-conventions/SKILL.md:408-433`: navigation URLs
  (`/latest/`) are not semantic version pins; evidence owners, not URLs,
  establish the version; volatile pin values stay in owner files.

**Not full conformance:**

- Recorded reference numbers at the pins
  (`rstsr-agents/skills/rstsr-faer-py-tests/SKILL.md:24-28`):
  NumPy 2.5.1 baseline ~1335 passed / 42 failed / 5 skipped of 1382;
  `rstsr_faer.api` first red map (2026-10-04) 255 / 1040 / 87 of 1382.
- Skill §7 (`SKILL.md:171-176`) assigns the gap register ownership; `api.py:15-17`
  states absent names are gaps.
- These values are volatile and owned by the skill; they should **not** be
  copied into `array_api_standard.md`.

### 4.3 Recommended edit

Replace `rstsr-core/src/docs/array_api_standard.md:3` with the following
paragraph, keeping both existing external links and changing no table links
(keep the 191 `/latest/` URLs as navigation references):

```markdown
The conformance target is the Python Array API standard 2025.12, the version advertised by `rstsr_faer.api.__array_api_version__`. Conformance evidence is owned by the `rstsr_faer.api` namespace — the faer-backed Python `array_api` namespace in the [`rstsr-faer-py`](https://pypi.org/project/rstsr-faer-py/) package, a validation instrument rather than a general-use library — and recorded by RSTSR's `rstsr-faer-py-tests` test harness, which pins the official [`array-api-tests`](https://github.com/data-apis/array-api-tests) suite and spec. Conformance is partial: the status columns below map RSTSR's Rust surface to the standard, not a full-conformance verdict. The Python API links in the tables are navigation references (currently `/latest/`) and do not set the conformance target.
```

Why this wording:

- Names the **2025.12** target and a concrete version attribute
  (`rstsr_faer.api.__array_api_version__`).
- Names the **evidence source/owner**: the `rstsr_faer.api` namespace and the
  `rstsr-faer-py-tests` harness (which owns the suite/spec pins and recorded
  results); it avoids copying volatile pin values.
- Explicitly avoids claiming full conformance and explains that the status
  columns are a Rust-surface implementation map, while the Python namespace is
  the graded evidence surface.
- Separates navigation URLs (`/latest/`) from the target version without
  rewriting any existing link.
- Adds no intra-doc links, so it should not introduce rustdoc warnings.
- Keeping the `# Array API standard Fulfillment` heading unchanged is the
  minimal choice; no in-repo link references its anchor.

---

## 5. Minimal combined edit set for G3c-initial

All changes are documentation/rustdoc only; no runtime, export, or API changes.

1. `rstsr-linalg-traits/src/traits_def.rs:521`: remove the redundant explicit
   target on `pinv` (`[`pinv`](crate::traits_def::pinv)` -> `[`pinv`]`).
2. `rstsr-linalg-traits/src/traits_def.rs:528-534`: replace the Order notice
   with the block in section 2.6. Optionally refine the variant summary at
   `:549`.
3. `rstsr-core/src/format/mod.rs:1-2`: remove the explicit targets on
   `Display`, `LowerExp`, and `UpperExp` as shown in section 3.1.
4. `rstsr-core/src/docs/array_api_standard.md:3`: replace the conformance
   introduction sentence with the paragraph in section 4.3; leave all table
   links unchanged.
5. Do **not** change `rstsr-linalg-traits/src/traits_def.rs:382` or `:436`
   (accepted G3b lint allows), and do not add new lint allows for the four
   redundant-link fixes.

Expected post-edit rustdoc check: the four current warnings disappear (0
warnings from these crates in the baseline commands above), and no new warnings
should come from the touched docs.

## 6. Out-of-scope findings / follow-ups for the lead

- **Tracker staleness:** `rstsr-linalg-traits/tests/tracking/doc_coverage.csv:75`
  still describes the `PinvRtol` order notice as known wrong and references
  stale `traits_def.rs:393-399` line numbers. After the repair this note is
  stale; updating the tracker was not part of this read-only scout.
- **ColMajor `pinv` test gap:** see section 2.5. The semantics are
  source-backed by the shared stack/batch code and `stack.rs` tests, but no
  direct ColMajor `pinv`/`PinvRtol::Array` test exists.
- **Array tolerance device scope:** `PinvRtol` array tolerance is implemented
  only for `DeviceFaer`; BLAS/CUDA accept scalar tolerances only. The current
  doc does not claim otherwise; adding a device-support statement is out of
  G3c-initial's notice-repair scope unless separately authorized.
- **`ExpmAPI`/`PinvResult` export anomalies** remain separate API triage per
  `rstsr-improve-trajectory/2026-12-17-docs-revamp/ROADMAP.md` and were not
  touched or analyzed here.
- **Not inspected:** archived `261216/docs-revamp`, historical implementation
  commits, and any `pinv` family full-doc content. No commit was made.

# Cheatsheet integration review notes (internal)

Status: internal reviewer notes for the 2026-12-17 docs revamp. This file is not published, is not a maintainer decision
record, and does not replace the fragment drafts. It consolidates what the integrator changed, what the fragment writers
corrected against source, and what still needs a semantic check in the grouped review.

Scope: the English page `book/docs/numpy-cheatsheet.mdx`, integrated from the 17 fragment drafts in this directory, plus the
listing anchor change in `book/listings/features-default/tests/numpy_cheatsheet.rs`. The zh-hans page is not touched yet.

Every open item below is a code fact or a semantic check. None of them needs a maintainer decision.

## 1. Final row counts

| Group | Subgroups | Rows | Outline rows | Delta |
| --- | --- | --- | --- | --- |
| 1 Creation | 5 | 30 | 28 | +2 |
| 2 Indexing and assignment | 5 | 41 | 32 | +9 |
| 3 Shape, layout, and broadcasting | 6 | 49 | 42 | +7 |
| 4 Elementwise math, comparison, and selection | 8 | 110 | 76 | +34 |
| 5 Reductions and scans | 7 | 42 | 30 | +12 |
| 6 Sorting, searching, and set | 4 | 23 | 16 | +7 |
| 7 Iteration and mapping | 3 | 16 | 16 | +0 |
| 8 Ownership, views, and device conversion | 5 | 25 | 25 | +0 |
| 9 Dtype, inspection, and printing | 4 | 30 | 26 | +4 |
| 10 Core array-API linear algebra | 4 | 16 | 12 | +4 |
| 11 Einsum | 1 | 4 | 4 | +0 |
| 12 Dense linear algebra | 9 | 53 | 53 | +0 |
| 13 Miscellaneous and optional surfaces | 4 | 14 | 14 | +0 |
| Total | 65 | 453 | 374 | +79 |

The delta comes only from splitting rows that bundled genuinely distinct NumPy/SciPy functions; no row was added or removed
for coverage reasons. Aliases and argument variants of one function were not split.

### Rows by subgroup

| Group | Subgroup | Rows |
| --- | --- | --- |
| 1 | From Rust data and buffers | 8 |
| 1 | Special constructors | 8 |
| 1 | Sequences and grids | 3 |
| 1 | From existing tensors | 6 |
| 1 | Index grids and function or IO constructors | 5 |
| 2 | Element and slice indexing | 11 |
| 2 | Advanced and array indexing | 7 |
| 2 | Assignment and scatter | 8 |
| 2 | Diagonal views | 4 |
| 2 | Missing indexing helpers | 11 |
| 3 | Reshape and flatten | 10 |
| 3 | Axis moves | 8 |
| 3 | Layout and contiguity | 6 |
| 3 | Broadcasting | 5 |
| 3 | Joining and repeating | 12 |
| 3 | Missing shape helpers | 8 |
| 4 | Arithmetic | 19 |
| 4 | Mixed-dtype promotion | 10 |
| 4 | Unary math | 37 |
| 4 | Comparison and logical | 12 |
| 4 | Selection | 5 |
| 4 | Bitwise and shifts | 5 |
| 4 | Two-argument math | 5 |
| 4 | Missing elementwise | 17 |
| 5 | Basic reductions | 11 |
| 5 | Arg reductions | 6 |
| 5 | Boolean reductions | 3 |
| 5 | Cumulative scans | 2 |
| 5 | Custom folds | 3 |
| 5 | Missing reductions | 12 |
| 5 | Tensor comparison | 5 |
| 6 | Sorting | 6 |
| 6 | Searching | 3 |
| 6 | Unique and set | 5 |
| 6 | Missing sorting and set | 9 |
| 7 | Element iterators | 6 |
| 7 | Axis iterators | 3 |
| 7 | Mapping | 7 |
| 8 | View and owned types | 4 |
| 8 | Copy and ownership conversion | 4 |
| 8 | Raw buffers and host data | 7 |
| 8 | Device conversion and device types | 6 |
| 8 | Mutable and overwritable views | 4 |
| 9 | Dtype and casting | 5 |
| 9 | Shape and layout inspection | 12 |
| 9 | Printing | 5 |
| 9 | Missing dtype helpers | 8 |
| 10 | Matrix product and transpose | 4 |
| 10 | Contractions and trace | 9 |
| 10 | Norm boundary | 1 |
| 10 | Missing contractions | 2 |
| 11 | TBLIS einsum and tensordot | 4 |
| 12 | Hermitian eigen | 5 |
| 12 | General eigen | 6 |
| 12 | Cholesky, QR, SVD | 8 |
| 12 | Solvers, inverse, pseudoinverse | 7 |
| 12 | Determinant, rank, power, norms | 6 |
| 12 | LU, LDL, Schur, least squares | 6 |
| 12 | Matrix functions | 11 |
| 12 | Builders | 2 |
| 12 | Result structs | 2 |
| 13 | `rt::sci` | 4 |
| 13 | `rt::dlpack` | 3 |
| 13 | Core extensions without a NumPy counterpart | 4 |
| 13 | Device-specific extras | 3 |

## 2. Integration decisions

### 2.1 Rows split into one row per distinct function

| Group | Split | Rows added |
| --- | --- | --- |
| 1 | `np.fromiter` / `np.loadtxt`; `np.triu_indices` / `np.tril_indices` | +2 |
| 2 | `np.compress` / `np.extract` / `np.choose` / `np.select` / `np.place`; `np.ix_` / `np.indices` / `np.unravel_index` / `np.ravel_multi_index` / `np.argwhere` / `np.flatnonzero` | +9 |
| 3 | `a.reshape(-1)` / `np.ravel(a)`; `np.atleast_1d` / `np.atleast_2d` / `np.atleast_3d`; `np.split` / `np.array_split` / `np.hsplit` / `np.vsplit` / `np.dsplit` | +7 |
| 4 | `a + b` / `a - b` / `a * b` / `a / b`; `np.add` / `np.subtract` / `np.multiply` / `np.divide`; `a += b` / `a %= b`; `np.divmod` / `np.modf` / `np.frexp` / `np.ldexp`; mixed-dtype `ext_add` / `ext_sub` / `ext_mul` / `ext_div`; mixed-dtype `ext_bitand` / `ext_bitor` / `ext_bitxor` / `ext_shl` / `ext_shr`; `np.logical_and` / `np.logical_or` / `np.logical_xor` / `np.logical_not`; `np.array_equal` / `np.array_equiv`; the 13-function missing-elementwise bundle; `np.fmax` / `np.fmin` | +34 |
| 5 | `a.var` / `a.std`; `a.min` / `a.max`; the seven `nan*` reductions; `np.median` / `np.percentile` / `np.quantile` / `np.ptp` / `np.average` | +12 |
| 6 | `np.partition` / `np.argpartition` / `np.lexsort` / `np.msort`; `np.intersect1d` / `np.union1d` / `np.setdiff1d` / `np.setxor1d` / `np.in1d` | +7 |
| 9 | `np.result_type` / `np.promote_types` / `np.can_cast` / `np.issubdtype`; `np.finfo` / `np.iinfo` | +4 |
| 10 | `np.outer` / `np.linalg.outer`; `np.vdot` / `np.vecdot` / `np.inner`; `np.kron` / `np.dot` | +4 |

Splitting rules applied:

- A row was split when its NumPy/SciPy cell named two or more distinct functions that a reader could look up separately.
- Rows that bundle an operator with its function spelling, or two argument forms of one function, were not split.
- Where a split row had no RSTSR call, the row status is the bare `not available` and the draft's combined nearest-equivalent
  guidance moved to one subgroup note, so no per-function claim was invented.
- Call arguments added to split not-available cells (for example `np.compress(a, cond)`, `np.percentile(a, q)`) are standard
  NumPy signatures for readability, not RSTSR claims.
- The `atleast_*` rows now show the free function, the borrowing method, and the consuming `into_` form for each rank; the
  drafts showed one form each. Source check: `rstsr-core/src/tensor/creation_from_tensor.rs` defines `atleast_1d`, `atleast_2d`,
  `atleast_3d`, `into_atleast_1d`, `into_atleast_2d`, `into_atleast_3d` as free functions and as methods.

### 2.2 Rows deliberately kept bundled

- `np.array(l)`, `np.asarray(l)` (owned) in the creation group: one RSTSR call; the view and mutable forms are separate rows.
- `np.remainder(a, b)`, `np.mod(a, b)`: `np.mod` is an alias of `np.remainder`.
- `a.copy()`, `np.copy(a)`: method and function spelling of one operation.
- `a @ b`, `np.matmul(a, b)`; `np.invert(a)`, `~a`; `np.reciprocal(a)`, `1 / a`; `np.floor_divide(a, b)`, `a // b`;
  `a ** b`, `np.power(a, b)`: operator plus function spelling of one operation.
- `np.linalg.svd(a)`, `np.linalg.svd(a, full_matrices=False)`; `np.allclose(a, b)` and its tolerance form;
  `np.ravel(a, order="A")`, `order="K"`: one function, two argument forms.

### 2.3 Duplicate names resolved

- `np.inner`: the drafts mapped it both to `rt::vecdot` (contractions subgroup) and to a not-available row (missing
  contractions). The page keeps the contraction-side row with the status "no separate `inner` name" and the missing-contractions
  subgroup now lists only `np.kron` and `np.dot`. A reviewer should confirm the contraction-side reading.
- `np.unravel_index`: appears as a composition row in the arg-reduction subgroup (`np.unravel_index(np.argmin(a))` to
  `a.unraveled_argmin()`) and as a standalone not-available row in the missing indexing helpers. The scopes differ; a reviewer
  should confirm the wording does not read as a contradiction.
- `np.trace`, `np.unique`, `np.where`, `np.sort`, `np.einsum`, `np.tensordot` appear twice as argument variants of one function;
  both rows were kept.

### 2.4 Device notes

- Public forms: `Device coverage: some/mixed; details in API docs.` where a draft gave source-backed non-uniformity, and
  `Device coverage: not verified across backends; details in API docs.` where a draft said "verify before omitting".
- One group-level line (`Device coverage for this group varies by backend; details in API docs.`) was added for groups 1, 2, 4,
  5, 6, 8, and 9, because those groups contain subgroups whose coverage the drafts could not establish.
- Group 3 carries no device note: the drafts recorded layout-level operations that go through generic device APIs with entry-row
  tests in every device tree.
- Subgroups that only contain not-available rows carry no device note.
- The long parenthetical details from the drafts are preserved verbatim in the per-scope sections below.
- No global backend baseline, no per-row backend tags, no evidence badges, and no backend essay.
- Subgroups still marked "verify before omitting" in the drafts, by public subgroup title: Special constructors; Sequences and
  grids; From existing tensors; Index grids and function or IO constructors; Element and slice indexing; Advanced and array
  indexing; Assignment and scatter; Diagonal views; Unary math; Boolean reductions; Cumulative scans; Custom folds; Tensor
  comparison; Sorting; Searching; Unique and set; View and owned types; Copy and ownership conversion; Mutable and overwritable
  views; Dtype and casting; Shape and layout inspection. Confirm each against entry-row test sources before dropping the note.

### 2.5 Intro, links, and removed drafting notes

- The intro keeps the approved assumptions, the three NumPy surprises, the optional-status legend, and a linked table of
  contents for all 13 groups. `direct` was added to the legend because two rows use it.
- Link forms were resolved once, in a single "Where to read more" block: the docs.rs API specification, the Array API
  implementation-status page, the crate `cheatsheet` module, and five book pages (installation, structure and ownership,
  tensor and Rust type conversion, indexing, row/column major order).
- Per-subgroup `Links: rustdoc for ...` lines from the drafts were dropped as prose API references; their text is preserved
  per scope below. The draft `Group link` sections, `Links to resolve during integration`, and `Group link pattern` notes were
  dropped.
- Subgroup notes were kept only as one-line condensed notes; the verbatim draft text is preserved per scope below.
- The public page has no admonitions, no `CodeBlock` / `useBaseUrl` imports, no inline `rust` or `toml` fences, and only the
  three listing fences listed in 2.6.
- Two cell texts were reworded because the drafts pointed at internal numbering or at the trimmed device notes:
  "`ord` forms in 12.5" became "`ord` forms in the norm rows below", and "see the device note" became "details in API docs"
  in three dense-linear-algebra statuses.

### 2.6 Anchors and the listing file

- Retained on the page and in the listing file: `example_print_set_max_print` (printing subgroup),
  `example_asarray_nested_flatten` (nested-list note in the creation subgroup), `example_reshape_order_f_01` (reshape subgroup).
- Dropped from the page and removed from `numpy_cheatsheet.rs`: `example_asarray_nested` (unwanted 1-D nested-list behavior),
  `example_reshape_order_f_02` (second order-F approach), `example_blas_dgemm` (direct BLAS example).
- Only the `// ANCHOR:` and `// ANCHOR_END:` comment lines were removed. The test functions and their code are unchanged, so no
  runtime test content was lost. The now-anchorless code in `example_asarray_nested`, `example_reshape_order_f`, and
  `example_blas_dgemm` can be deleted in a later cleanup if the listing file should contain only anchored examples.
- Old page content dropped: the Operation Coverage and Current Capabilities section, the old prose and admonitions, the inline
  `rust` and `toml` fences, the Python `CodeN4` component, and the old footnote prose on stride units, pointer offset, and
  strided continuity. The old direct-BLAS/OpenBLAS baseline is not on the page, and no new global backend baseline was added.
- `tensor_from_nested!` is kept with restrained-use guidance in its status cell and in the nested-list note.

### 2.7 Intro fragment (`frag-00-intro.md`)

- Used on the page: the assumptions block, the three NumPy surprises, the optional-status legend, and the linked table of
  contents for all 13 groups.
- `direct` was added to the legend because two rows use that status.
- Dropped: the fragment preamble, `Links to resolve during integration` (resolved into the single "Where to read more" block),
  and the `Group link pattern` note.
- The legend table on the page has two columns (`Text | Meaning`); every mapping table has exactly three columns
  (`NumPy/SciPy | RSTSR | Status`).

### 2.8 Outline review tasks and where they are tracked

The twelve review tasks from `CHEATSHEET-OUTLINE.md` section 4, with their state after integration:

| # | Task | State |
| --- | --- | --- |
| 1 | `fromfunction` composition | open: compile check for the intended element type, and whether an index-based variant is worth showing (frag-01 review note 1) |
| 2 | `frombuffer` equivalent | open: typed-slice confirmation and the caller-side reinterpretation note (frag-01 review note 2) |
| 3 | Unary method spellings | partly done: per-name prelude check recorded in the frag-04b device note; backend uniformity still open (see 2.4) |
| 4 | `matmul_from` argument order | resolved by source: `(c, a, b, alpha, beta)` (frag-10 review note 1); confirm the cell before publication |
| 5 | `pinv` return field | open at the pinned baseline: `PinvResult` is not re-exported from `rt::linalg`, so the cell uses `.pinv` (frag-12b verify note 1) |
| 6 | Norm arguments | resolved against source and tests: accepted `ord` values, `NormOrd::Inf`, and the rejected string `"inf"` (frag-12b verify notes 3 and 4) |
| 7 | Builder forms | resolved: `EighArgs` / `SVDArgs` method names and the `full_matrices` requirement (frag-12c verify notes 4 to 6) |
| 8 | Device coverage notes | open for the subgroups listed in 2.4 |
| 9 | `tril` / `triu` ownership behavior | open: in-place masking for owned input versus copy for borrowed input (frag-01 review note 3) |
| 10 | Printing thresholds | source-backed, not executed: static path and `{a:8.3}` behavior (frag-09 verify notes 6 to 9) |
| 11 | `allclose` tolerance forms | open: no fragment verify note covers the accepted `IsCloseArgs` shapes and defaults; the page shows `None` and the `(rtol, atol, equal_nan)` tuple |
| 12 | `cdist` and `lebedev_rule` argument forms | resolved against source (frag-13 verify notes 1 to 4) |

`frag-04b-unary.md`, `frag-05-reductions.md`, and `frag-06-sorting-set.md` carry no verify section, so their rows rest on the
source spot checks recorded in their own cells and device notes. Task 11 above is the one outline item with no fragment
coverage at all.

## 3. Scope A: groups 1-3

### 3.1 Integrator notes

**Group 1 Creation**

- Split the `np.fromiter` / `np.loadtxt` and `np.triu_indices` / `np.tril_indices` rows; the combined nearest-equivalent text became one subgroup note.
- Kept the `np.array` / `np.asarray` owned row bundled (one RSTSR call).
- Added the nested-list note and the retained `example_asarray_nested_flatten` listing fence; the unwanted `example_asarray_nested` anchor is gone from both the page and the listing file.
- Shortened the 1.1 device note to the `DeviceCpu` binding clause; the full draft text is in 3.3.

**Group 2 Indexing and assignment**

- Split both missing-helper bundles into 11 single-function rows; the combined nearest-equivalent text became one subgroup note.
- Kept the 2.1 order caveat as a one-line subgroup note instead of a long device note.
- No subgroup here has source-backed coverage, so each carries the not-verified form and the group carries the group-level line.

**Group 3 Shape, layout, and broadcasting**

- Split `a.reshape(-1)` / `np.ravel(a)`, the three `atleast_*` rows, and the five split-family rows.
- Kept the `np.ravel(a, order="A")`, `order="K"` row bundled (one function, two order arguments).
- Added the retained `example_reshape_order_f_01` listing fence; `example_reshape_order_f_02` was dropped from the page and the listing file.
- No device note anywhere in this group, following the drafts.

### 3.2 Source corrections and verification items from the drafts

#### `frag-01-creation.md`

From the draft section "Focused semantic review for this fragment":

> 1. `fromfunction` row: confirm that `rt::arange((n, &device)).into_shape(shape).mapv(f)` compiles for the intended element type,
>    and decide whether an index-based variant is worth showing. Do not invent an index-based call.
> 2. `frombuffer` row: confirm `rt::asarray((&v, [n], &device))` for a typed slice, and keep the note that byte reinterpretation is
>    the caller's responsibility.
> 3. `tril`/`triu` rows: confirm in-place masking for owned input versus copy for borrowed input.
> 4. `tensor_from_nested!` row: keep the restrained-use wording; the macro is row-major only, supports at most 6 dimensions, and
>    builds on `DeviceCpu`.
> 5. Device notes: confirm each `verify before omitting` subgroup against entry-row test sources before dropping the note.

#### `frag-02-indexing.md`

From the draft section "Focused semantic review for this fragment":

> 1. `put_along_axis` row: confirm the method order `(indices, values, axis)` and the NumPy order `(arr, indices, values, axis)`
>    before publication.
> 2. `array_index` rows: confirm which indexer combinations are accepted and that grouped index tuples stay out of the cells.
> 3. `mask_select` row: confirm the flattening order statement, which follows device default order.
> 4. `a[2:] += b` row: confirm that `add_assign` resolves through `core::ops` rather than a prelude RSTSR trait.
> 5. `diagonal_mut` row: confirm that the mutable view exists for the tensor types shown.
> 6. Device notes: confirm each `verify before omitting` subgroup against entry-row test sources before dropping the note.

#### `frag-03-shape.md`

From the draft section "Verify notes (focused semantic review)":

> 1. **Source corrections against the outline.**
>    - `to_compatible_shape` takes a required `order` argument (`impl Into<Option<FlagOrder>>`); the outline cell omitted it. Doc example: `a.to_compatible_shape([2, 2, 6], RowMajor)`.
>    - `reshapeable_without_copy` takes a required `order: Option<TensorOrder>` argument and returns `Result<Option<Layout<IxD>>>` (`Ok(None)` means a copy is needed, `Err` means shape mismatch); the outline cell showed a one-argument predicate.
>    - `reshape_with_args` / `to_shape_with_args` take `(shape, args)`; the outline cell showed only the argument group.
>    - `a.to_layout([3, 4].f())` is not the general `order="F"` reshape. `to_layout` copies element-wise by logical index into the requested layout, so its values equal a default-order reshape; NumPy `reshape(order="F")` reads in F order and reorders. Checked with NumPy: `a = [[0, 1, 2], [3, 4, 5]]`, `a.reshape((3, 2), order="F")` is `[[0, 4], [3, 2], [1, 5]]`, which is what the `reshape.rs` doc example shows for `a.reshape_with_args([3, 2], (ColMajor, true))`, while a C-order reshape (same values as `to_layout([3, 2].f())`) is `[[0, 1], [2, 3], [4, 5]]`. The two agree only for F-contiguous input. The outline row, BC-10, and the inventory row all map `order="F"` to `to_layout` alone.
>    - `into_dim` needs a turbofish (`a.into_dim::<Ix2>()`); `D2` is otherwise unconstrained.
>    - `to_broadcast` / `broadcast_to` take the shape as a `Dim` type `D2` with `D: DimMaxAPI<D2, Max = D2>`; for a dynamic (`IxD`) tensor the shape must be `vec![2, 3]`, not `[2, 3]` (`DimMaxAPI<Ix<2>> for IxD` has `Max = IxD`). The outline and BC-11 cell used `[2, 3]`.
>    - `broadcast_arrays` accepts only dynamic-dim tensors in every overload; the outline status did not say so.
>    - `unstack` returns `Vec<TensorView<'_, T, B, D::SmallerOne>>` (views, no copy) and takes one argument: `rt::unstack(&a)` or `rt::unstack((&a, 1))`. The outline cell `rt::unstack(a, axis)` and the inventory note "owned tensors" are both stale; `numpy_differences.md` ("`unstack` returns `Vec`, not a tuple") agrees with the views.
>    - `a.flatten()` row: `into_shape` returns an owned tensor but may reuse the input buffer, so it is not an always-copy form; `a.to_owned().into_shape([-1])` is the independent copy. `a.to_owned().reshape(-1)` does not bind in a `let` (the temporary is dropped while borrowed, see the `compile_fail` example in `reshape.rs`).
> 2. **Device notes.** `omit` for 3.1 to 3.5 is based on entry-row test sources, not on preludes: `core_func/manipulation/test_{reshape,transpose,to_contig,to_layout,broadcast,broadcast_shapes,repeat,roll,tile,squeeze,expand_dims,flip,moveaxis}.rs` and `core_func/creation_from_tensor/test_{concat,stack,hstack,vstack,unstack,atleast}.rs` exist in `rstsr-core/tests` (CPU serial and faer entry rows) and in all eight `crates-device/*/tests` trees (six BLAS crates, CUDA, HIP). These operations are layout-level and go through generic device APIs; no device-specific kernel was found. Nothing was executed.
> 3. **Not compile-checked.** Every cell is read from rustdoc examples, signatures, or tests; none was compiled. Calls most worth a compile probe: `a.reshape_with_args([3, 4], (ColMajor, false))`, `a.reshapeable_without_copy([3, 4], None)`, `a.to_broadcast(vec![2, 3])`, `rt::broadcast_shapes(&[vec![2, 3], vec![3]], RowMajor)`, `a.to_owned().into_shape([-1])`, `rt::unstack((&a, 1))`.
> 4. **Folded rows kept as in the outline.** 3.5 row 10 folds `atleast_1d` / `atleast_2d` / `atleast_3d`, and 3.6 row 1 folds five `split` names. The outline's distinct-row rule would split them; the row count was kept and the decision is left to the integrator.
> 5. **`concatenate` alias row.** Kept as its own row to preserve the outline count; it has no distinct NumPy function behind it.

### 3.3 Device-note detail kept out of the public page

#### `frag-01-creation.md`

- Device coverage: some/mixed. Device-optional forms and `tensor_from_nested!` bind to `DeviceCpu`; details in API docs.
- Device coverage: verify before omitting. Prelude presence alone does not establish uniform support; entry-row sources exist for cpu/faer and device crates.
- Device coverage: verify before omitting.
- Device coverage: verify before omitting.
- Device coverage: verify before omitting.

#### `frag-02-indexing.md`

- Device coverage: verify before omitting. Gather order and duplicate-index winners follow device default order, which is an order caveat rather than a coverage claim.
- Device coverage: verify before omitting.
- Device coverage: verify before omitting.
- Device coverage: verify before omitting.
- Device coverage: not applicable, since these rows have no RSTSR call.

#### `frag-03-shape.md`

- Device note: omit.
- Device note: omit.
- Device note: omit.
- Device note: omit.
- Device note: omit.
- Device note: not applicable.

### 3.4 Drafting notes dropped or condensed on the public page

#### `frag-01-creation.md`

- fragment preamble (dropped):
  Status: draft fragment for the approved comprehensive cheatsheet, 2026-12-17. 28 rows across five subgroups. The Ref column is
  internal for reviewers and will be stripped before publication. Device notes follow the outline: no per-row backend tags and no
  global backend baseline.
- link prose (dropped):
  Links: rustdoc for `rt::asarray` and `rt::from_scalar`; call patterns in the `cheatsheet` module page; Array API coverage in
  `array_api_standard`.
- link prose (dropped):
  Links: rustdoc for the `rt::zeros`, `rt::ones`, `rt::full`, `rt::eye`, `rt::empty`, and `rt::uninit` families; unsafe requirements in
  API docs.
- link prose (dropped):
  Links: rustdoc for `rt::arange`, `rt::linspace`, and `rt::meshgrid`.
- link prose (dropped):
  Links: rustdoc for the `*_like`, `tril`, `triu`, and `diag` families.
- link prose (dropped):
  Links: rustdoc for `rt::arange`, `into_shape`, `mapv`, `rt::pack_tri`, and `rt::nonzero`.

#### `frag-02-indexing.md`

- fragment preamble (dropped):
  Status: draft fragment for the approved comprehensive cheatsheet, 2026-12-17. 32 rows across five subgroups. The Ref column is
  internal for reviewers and will be stripped before publication. Device notes follow the outline: no per-row backend tags and no
  global backend baseline.
- link prose (dropped):
  Links: rustdoc for `TensorAny::i`, `TensorAny::i_mut`, `rt::slice`, `rt::slice_mut`, `rt::into_slice`, the `slice!` macro, and
  `Ellipsis`.
- link prose (dropped):
  Links: rustdoc for `array_index`, `rt::take`, `index_select`, `take_along_axis`, `mask_select`, and `bool_select`; indexer rules in
  API docs.
- link prose (dropped):
  Links: rustdoc for `assign`, `fill`, `array_index_assign`, `put_along_axis`, `index_put`, `mask_assign`, and `mask_fill`.
- link prose (dropped):
  Links: rustdoc for `diagonal`, `diagonal_mut`, `into_diagonal`, and `DiagonalArgs`.
- link prose (dropped):
  Links: rustdoc for `nonzero`, `meshgrid`, `unraveled_argmin`, and `unraveled_argmax`.

#### `frag-03-shape.md`

- fragment preamble (dropped):
  Draft fragment for the NumPy/SciPy cheatsheet revamp. Columns follow the outline: `NumPy/SciPy | RSTSR | Status | Ref`.
  `Ref` is internal only and must be stripped before publication. Status is optional and stays blank when no caveat is needed.
  Spot checks were read against `rstsr` at `7e88c4fc`; no RSTSR build or test was run.
- link prose (dropped):
  Links: rustdoc for `rt::reshape`, `rt::reshape_with_args`, `rt::to_layout`, `rt::to_compatible_shape`, `rt::reshapeable_without_copy`; order semantics in API docs.
- link prose (dropped):
  Links: rustdoc for `rt::transpose`, `rt::reverse_axes`, `rt::swapaxes`, `rt::moveaxis`, `rt::squeeze`, `rt::expand_dims`, `rt::flip`.
- link prose (dropped):
  Links: rustdoc for `rt::to_contig`, `rt::to_prefer`, `rt::to_layout`, `rt::to_dim`, `rt::to_dyn`; contiguity and preferred-layout flags in API docs.
- link prose (dropped):
  Links: rustdoc for `rt::to_broadcast`, `rt::broadcast_arrays`, `rt::broadcast_shapes`; broadcasting rules and order semantics in API docs.
- link prose (dropped):
  Links: rustdoc for `rt::concat`, `rt::stack`, `rt::hstack`, `rt::vstack`, `rt::unstack`, `rt::repeat`, `rt::tile`, `rt::roll`, `rt::atleast_1d`.
- link prose (dropped):
  Links: none (no RSTSR rows).

## 4. Scope B: groups 4-6

### 4.1 Integrator notes

**Group 4 Elementwise math, comparison, and selection**

- Split the operator, ufunc, in-place, missing, mixed-dtype, logical, and missing-elementwise bundles as listed in 2.1.
- The mixed-dtype rows are keyed on the NumPy function with mixed dtypes, one `ext_*` call per row.
- The 13-function missing-elementwise bundle became 13 single-function rows with a bare `not available` status; the draft's combined nearest-equivalent text became one subgroup note.
- Kept `np.remainder` / `np.mod` bundled (alias).
- The unary-math subgroup keeps its `_f`-twin note; the draft's device note is in 4.3.

**Group 5 Reductions and scans**

- Split `a.var` / `a.std`, `a.min` / `a.max`, the seven `nan*` reductions, and the median/percentile/quantile/ptp/average bundle.
- The `a.std(ddof=1)` row shows only `a.std()`, because the drafts did not establish a `std_with_args` form.
- Kept the two `np.allclose` argument-form rows bundled.

**Group 6 Sorting, searching, and set**

- Split both missing-family bundles; the combined nearest-equivalent text became one subgroup note.
- No subgroup here has source-backed coverage, so each carries the not-verified form and the group carries the group-level line.

### 4.2 Source corrections and verification items from the drafts

#### `frag-04a-elementwise-arith.md`

From the draft section "Verify notes (focused semantic review)":

> 1. **`%` versus remainder (source-backed).**
>    - Tensor `%` tensor is matrix multiplication: `Rem` is implemented for tensor pairs only in `tensor/linalg/matmul.rs`, and the elementwise `rem` binding in the core-ops table of `op_binary_arithmetic.rs` is commented out. `a % b == a.matmul(&b)`; the test asserts `[[135, 187], [319, 440]]` for `a % b` and `[[1, 1], [3, 2]]` for `rt::rem(&a, &b)`.
>    - `%=` and `rt::rem_assign` are elementwise (`op_binary_assign.rs`).
>    - Fresh-output `rt::rem` routes (`(&a, &b)`, `(&a, scalar)`, `(scalar, &b)`) use `ExtReal::ext_rem` for `f32` / `f64` / `f16` / `bf16` on the CPU serial device, that is the floored, divisor-sign remainder with the array-API special cases; all other dtypes keep Rust `%`. So integer remainder keeps the dividend sign (`-7 % 3 == -1`, NumPy gives `2`).
>    - CPU consuming routes (`rt::rem(a, &b)` with an owned operand) and in-place routes (`rem_assign`, `%=`) use Rust `%` for floats as well (fmod, dividend sign).
>    - CUDA/HIP route every form through the same `exprs::rem` expression: floats floored, integers C `%` with zero and `MIN % -1` mapped to `0` (CPU panics there). Mixed integer/float operands have no CUDA/HIP kernel.
>    - A scalar integer on the left (`7i32 % &b`) is elementwise remainder (scalar-lhs `Rem` impls exist for integer scalar types only, not for bool or float scalars); there is no `Rem` impl for tensor `%` scalar, so that form does not compile.
>    - Method resolution: `a.rem(&b)` with tensor arguments resolves to `Rem::rem` (matmul), because the by-value trait method is probed before the inherent `a.rem(&self, ..)`; with a scalar argument (`a.rem(3)`) the inherent elementwise method is used. The free function `rt::rem(&a, &b)` calls `TensorRemAPI` directly and is always elementwise. Read from source, not compile-checked.
>    - The maintainer decision on CPU consuming / in-place float remainder is still open (inventory section 7.3, `numpy_differences.md`).
> 2. **Scalar promotion correction.** The outline status for `a + 1` says scalars are strong (`f32` + `0.5` promotes to `f64`). The native operators bind `T: From<TB> + Op<T, Output = T>`, so the scalar is typed into the tensor dtype and the result keeps the tensor dtype. Strong promotion applies to the binary-common family (`maximum`, `minimum`, `pow`, `floor_divide`, comparisons), `where`, `clip`, and the `ext_*` family, whose device ops return `B::TOut` from `DTypePromoteAPI`. Inferred from trait bounds, not compile-checked.
> 3. **Mixed-dtype native operators.** The ref-ref operator impl is generic over `TA`, `TB`, `TC` with `TA: Op<TB, Output = TC>`. Rust's primitive `Op` impls are same-type, so same-dtype in practice on CPU. CUDA/HIP bitwise kernels are generic over operand C types, so mixed-width integer operands may compile there and not on CPU; that is why 4.6 carries a some/mixed note.
> 4. **Device notes.**
>    - 4.1 some/mixed: see note 1 (CPU versus CUDA/HIP remainder routes and integer zero handling). `numpy_differences.md` records the same split.
>    - 4.2 omit: `OpExtAddAPI` / `OpExtSubAPI` / `OpExtMulAPI` / `OpExtDivAPI`, `OpExtBit{And,Or,Xor}API`, `OpExtShlAPI` / `OpExtShrAPI`, and `OpExtNegAPI` are implemented for `DeviceCpuSerial`, `DeviceRayonAutoImpl` (used by the BLAS crates), and `DeviceCuda` (the HIP crate mirrors the CUDA sources).
>    - 4.4 omit: all six comparison traits are implemented on CPU serial, rayon auto impl, and CUDA/HIP, and `core_func/operators/test_comparison.rs` exists in `rstsr-core/tests` and in all eight `crates-device/*/tests` trees.
>    - 4.5 omit: `OpWhereAPI`, `OpClipAPI`, `OpNonzeroAPI`, `OpMaximumAPI`, `OpMinimumAPI` are implemented on CPU and CUDA/HIP, with `DTypePromoteAPI` promotion on both for `where` and `clip`; `test_where.rs`, `test_clip.rs`, `test_comparison.rs` exist in every entry-row tree.
>    - 4.6 some/mixed: CUDA/HIP mask the shift count to the width (`ops_binary_extra.rs`: "NumPy masking; Rust release-mode x86 semantics"), while CPU follows Rust `<<` / `>>` (overflow panic in debug, masked in release); `ext_shl` / `ext_shr` use array-API rules on both (left yields `0`, right saturates to the sign, pinned by the in-source unit tests).
>    - 4.7 some/mixed: `OpLogAddExpAPI` is same-dtype on CUDA/HIP (`impl_promoting_binary!(OpLogAddExpAPI, CudaFloat, ...)`) and promoting on CPU; `atan2`, `copysign`, `hypot`, `nextafter` promote on both. No test was found for `log_add_exp` in `rstsr-core/tests` (inventory section 6.17).
>    - Nothing was executed; all of the above is source and test-source reading.
> 5. **Not compile-checked.** Calls most worth a compile probe: `&a + 1` on an `f32` tensor (expected to infer the literal as `f32` and keep `f32`), `a.i_mut(2..).add_assign(&b)`, `c.r#where(&x, &y)`, `a.hypot(&b)` / `a.atan2(&b)` / `a.copysign(&b)` / `a.log_add_exp(&b)` (methods resolve through prelude traits), `&a % &b` versus `7i32 % &b` versus `&a % 3`.
> 6. **Not-available rows.** The 4.8 list was checked against the `rstsr-core` prelude exports (free functions, traits, types); no `exp2`, `cbrt`, `deg2rad`, `rad2deg`, `gcd`, `lcm`, `heaviside`, `sinc`, `i0`, `spacing`, `angle`, `bitwise_count`, `nan_to_num`, `fmax`, `fmin`, `divmod`, `modf`, `frexp`, or `ldexp` name is exported. Module-path-only items were not searched exhaustively.
> 7. **Folded rows kept as in the outline.** 4.1 rows 1, 2, and 9, 4.2 rows 1 and 2, 4.4 row 7, 4.6 (one function per row already), and 4.8 rows 1 and 3 each cover several distinct NumPy functions. The outline's distinct-row rule would split them; the row count was kept and the decision is left to the integrator.

### 4.3 Device-note detail kept out of the public page

#### `frag-04a-elementwise-arith.md`

- Device coverage: some/mixed. Remainder routes and integer zero / `MIN % -1` handling differ between CPU and CUDA/HIP; details in API docs.
- Device note: omit.
- Device note: omit.
- Device note: omit.
- Device coverage: some/mixed. Shift counts beyond the bit width and mixed-width operands behave differently on CPU and CUDA/HIP; details in API docs.
- Device coverage: some/mixed. Mixed-dtype promotion is not uniform across this subgroup (`log_add_exp` promotes on CPU and is same-dtype on CUDA/HIP); details in API docs.
- Device note: not applicable for the three not-available rows; `pow` is covered by 4.1.

#### `frag-04b-unary.md`

- Device note: verify before omitting (method availability was checked per name against the core prelude trait list; per-device uniformity is not established; details in API docs).

#### `frag-05-reductions.md`

- Device note: `Device coverage: some/mixed.` (CUDA entry rows declare skips for NaN arg reductions on non-contiguous operands and gapped multi-axis reductions; details in API docs).
- Device note: `Device coverage: some/mixed.` (same declared CUDA skips as 5.1).
- Device note: verify before omitting.
- Device note: verify before omitting.
- Device note: verify before omitting.
- Device note: not applicable (no RSTSR rows).
- Device note: verify before omitting (`allclose` requires the same device; operands promote through the device `DTypePromoteAPI` path; details in API docs).

#### `frag-06-sorting-set.md`

- Device note: verify before omitting.
- Device note: verify before omitting.
- Device note: verify before omitting.
- Device note: not applicable (no RSTSR rows).

### 4.4 Drafting notes dropped or condensed on the public page

#### `frag-04a-elementwise-arith.md`

- fragment preamble (dropped):
  Draft fragment for the NumPy/SciPy cheatsheet revamp. Covers subgroups 4.1, 4.2, and 4.4 to 4.8; subgroup 4.3 (unary math) is in
  `frag-04b-unary.md`. Columns follow the outline: `NumPy/SciPy | RSTSR | Status | Ref`. `Ref` is internal only and must be stripped
  before publication. Status is optional and stays blank when no caveat is needed. Spot checks were read against `rstsr` at `7e88c4fc`;
  no RSTSR build or test was run.
- link prose (dropped):
  Links: rustdoc for the `rt::add` / `rt::sub` / `rt::mul` / `rt::div` / `rt::rem` / `rt::pow` / `rt::floor_divide` families with their `_f`, `_with_output`, and `_assign` variants; the `%`-is-matmul note in `rt::matmul`.
- link prose (dropped):
  Links: rustdoc for the `ext_add`, `ext_sub`, `ext_mul`, `ext_div`, `ext_bitand`, `ext_bitor`, `ext_bitxor`, `ext_shl`, `ext_shr`, and `ext_neg` families; dtype promotion rules in API docs.
- subgroup note (condensed onto the page):
  Aliases fold into the rows above: `greater_than`, `greater_equal_to`, `less_than`, `less_equal_to`, `equal_than`, `not_equal_to`; every name has an `_f` twin.
- link prose (dropped):
  Links: rustdoc for `rt::greater`, `rt::greater_equal`, `rt::less`, `rt::less_equal`, `rt::equal`, `rt::not_equal` and their aliases; `Tensor<bool>` results and promotion in API docs.
- link prose (dropped):
  Links: rustdoc for `rt::r#where`, `rt::nonzero`, `rt::clip`, `rt::maximum`, `rt::minimum`.
- link prose (dropped):
  Links: rustdoc for `rt::bitand`, `rt::bitor`, `rt::bitxor`, `rt::shl`, `rt::shr` and the `ext_*` counterparts.
- link prose (dropped):
  Links: rustdoc for `rt::hypot`, `rt::atan2`, `rt::copysign`, `rt::nextafter`, `rt::log_add_exp`.
- link prose (dropped):
  Links: rustdoc for `rt::pow` (the only RSTSR call in this subgroup).

#### `frag-04b-unary.md`

- fragment preamble (dropped):
  Source: [CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) §3.4, subgroup 4.3. Design: [CHEATSHEET-REDESIGN.md](../CHEATSHEET-REDESIGN.md).
  `Ref` is INTERNAL ONLY and must be stripped from public book tables. `src:` marks a spot check against current RSTSR source
  (`/home/a/rstsr_pack/rstsr`, workspace version 0.11.0-alpha.1). Unless a path is absolute, `src:` paths are relative to
  `rstsr-core/src/tensor/operators/` for `op_*.rs` files and to `rstsr-core/src/` otherwise.
- subgroup note (condensed onto the page):
  Note: every row also has a free-function twin `rt::f(&a)` and a fallible `rt::f_f(&a)`. On an owned `Tensor`, `a.f()` consumes the tensor and
  may reuse its storage; `(&a).f()` and `rt::f(&a)` borrow.

#### `frag-05-reductions.md`

- fragment preamble (dropped):
  Source: [CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) §3.5, subgroups 5.1 to 5.7. Design:
  [CHEATSHEET-REDESIGN.md](../CHEATSHEET-REDESIGN.md). `Ref` is INTERNAL ONLY and must be stripped from public book tables. `src:` marks a
  spot check against current RSTSR source (`/home/a/rstsr_pack/rstsr`, workspace version 0.11.0-alpha.1). Unless a path is absolute, `src:`
  paths are relative to `rstsr-core/src/`.

#### `frag-06-sorting-set.md`

- fragment preamble (dropped):
  Source: [CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) §3.6, subgroups 6.1 to 6.4. Design:
  [CHEATSHEET-REDESIGN.md](../CHEATSHEET-REDESIGN.md). `Ref` is INTERNAL ONLY and must be stripped from public book tables. `src:` marks a
  spot check against current RSTSR source (`/home/a/rstsr_pack/rstsr`, workspace version 0.11.0-alpha.1). Unless a path is absolute, `src:`
  paths are relative to `rstsr-core/src/`.

## 5. Scope C: groups 7-9

### 5.1 Integrator notes

**Group 7 Iteration and mapping**

- No row splits; the three subgroup notes were condensed to one line each and the device notes were shortened.
- The draft `Group link` section was dropped.

**Group 8 Ownership, views, and device conversion**

- No row splits; the five subgroup notes were condensed to one line each and the device notes were shortened.
- Kept `a.copy()` / `np.copy(a)` bundled (method and function spelling).
- The draft `Group link` section was dropped.

**Group 9 Dtype, inspection, and printing**

- Split the `np.result_type` / `np.promote_types` / `np.can_cast` / `np.issubdtype` bundle and `np.finfo` / `np.iinfo`.
- Added the retained `example_print_set_max_print` listing fence under the printing subgroup.
- The draft `Group link` section was dropped.

### 5.2 Source corrections and verification items from the drafts

#### `frag-07-iteration.md`

From the draft section "Group link":

> > Iteration and mapping: signatures and variants in rustdoc for `TensorAny::map*`, `TensorView::iter*`, and `TensorView::axes_iter*`; traversal order in `order_semantics`.

From the draft section "Verify notes":

> 1. `axes_iter` takes an `axes` argument: the outline's `a.axes_iter()` and `a.axes_iter_with_order(..)` were corrected to `a.axes_iter(0)` / `a.axes_iter([0, 1])` / `a.axes_iter_with_order(axes, order)`. Accepted forms are a single axis, a sequence of axes, or an empty sequence (`iterator_axes.rs:98`, `:206`, `:233`).
> 2. `indexed_iter_with_order`, `indexed_iter_mut_with_order`, and `indexed_axes_iter_with_order` reject every order except `TensorIterOrder::C` and `TensorIterOrder::F` (`iterator_elem.rs:431`, `:562`; `iterator_axes.rs:698`). Plain `iter_with_order` has no such restriction.
> 3. `mapi`/`mapvi` take `Fn(&mut T)` and `Fn(T) -> T` with `Send + Sync`, not `FnMut` (`map_elementwise.rs:415`, `:468`); the inventory note "in-place `FnMut(&mut T)`" is wrong for the non-`_fnmut` forms.
> 4. `map`/`mapv` require `Send + Sync` closures; `_fnmut` forms take `FnMut` and their docstrings say single-threaded devices only (`map_elementwise.rs:44`, `:72`).
> 5. `TensorIterOrder` has six variants `C`, `F`, `A`, `K`, `G`, `B` (`rstsr-common/src/flags.rs:75`); the outline's "C/F/A/K/B" omitted `G`, and `RowMajor`/`ColMajor` are `FlagOrder` constants (`flags.rs:53`), not `TensorIterOrder` aliases.
> 6. Device notes for 7.1, 7.2, and 7.3 were changed from "verify before omitting" to `Device coverage: some/mixed.` on source evidence: iterator impls require `B: DeviceAPI<T, Raw = Vec<T>>` (`iterator_elem.rs:65`, `:424`, `:555`; `iterator_axes.rs:96`, `:461`, `:684`), and no `Op_MutA_RefB_API` / `Op_MutC_RefA_RefB_API` / `Op_MutA_API` impl exists under `crates-device/` (closure kernels are implemented for `DeviceCpuSerial` and the rayon auto-impl devices). Nothing was executed; this is a source-bound reading, not a runtime check.
> 7. `np.apply_along_axis` has no counterpart in `rstsr-core` or the facade (searched `rstsr-core/src` and `rstsr/src`).

#### `frag-08-ownership-device.md`

From the draft section "Group link":

> > Ownership, views, and device conversion: signatures in rustdoc for `TensorAny::view`/`view_mut`/`into_cow`/`into_owned`/`to_vec`/`to_raw`/`to_scalar` and `TensorDeviceChangeAPI`; the ownership model in the book structure-and-ownership page.

From the draft section "Verify notes":

> 1. `overwritable_convert` and `overwritable_convert_with_order` return `rt::Result<TensorMutable>`, and their argument is a `TensorReference`, so the outline's `rt::overwritable_convert(a)` was corrected to `rt::overwritable_convert(TensorReference::from(a.view_mut()))` (`tensor_mutable.rs:212`, `:227`; `From` impls at `tensorbase.rs:268`, `:282`). There is no infallible twin.
> 2. `to_device` on host-to-host pairs returns a `TensorView` (`ReprTo = DataRef<'a, Vec<T>>`, `device_cpu_serial/conversion.rs:10`, `:31`; `device_faer/conversion.rs:203`, `:221`), while CPU-to-CUDA and CUDA-to-CPU copy (`rstsr-cuda/src/conversion.rs:26`, `:67`). The outline's flat "copies to the target" caveat was refined accordingly.
> 3. `to_vec`/`into_vec`/`to_raw`/`into_raw` are 1-D only (`ownership_conversion.rs:452`, `:519`, `:611`, `:626`); `to_device`/`into_device`/`change_device` carry no rank restriction (`device_conversion.rs:45`). The 1-D host gather versus any-rank device conversion distinction is stated in the 8.3 and 8.4 subgroup notes.
> 4. `to_scalar` requires `layout.size() == 1` at any rank and reads at the layout offset (`ownership_conversion.rs:734`, `:741`); it is not restricted to 0-d tensors.
> 5. `into_raw` is defined on owned `Tensor` only, while `into_vec` also exists on `TensorView` (`ownership_conversion.rs:509`, `:697`).
> 6. `as_ptr` includes the layout offset through `storage().as_ptr().wrapping_add(offset)` (`ownership_conversion.rs:833`); `raw()` returns the whole `&B::Raw` without the offset (`tensorbase.rs:226`).
> 7. `DeviceCuda` and `DeviceHip` live under the `rt::cuda` and `rt::hip` modules (`rstsr/src/prelude.rs:120`, `:125` in `rstsr_structs`; `:201`, `:226` at the top level), not at the top of `rt`; the outline listed them bare.
> 8. Device notes for 8.1, 8.2, and 8.5 stay "verify before omitting". Source evidence for 8.5: `OpAssignArbitaryAPI` is implemented for `DeviceCpuSerial`, the rayon auto-impl devices, and `DeviceCuda` (`device_cpu_serial/assignment.rs:3`, `feature_rayon/auto_impl/assignment.rs:3`, `rstsr-cuda/src/assignment.rs:117`); the HIP crate shares the CUDA sources through symlinks. Nothing was executed, so uniformity is not claimed.

#### `frag-09-dtype-inspect.md`

From the draft section "Group link":

> > Dtype, inspection, and printing: signatures in rustdoc for `TensorAny::astype`, `TensorBase::shape`/`stride`/`layout`, and the `Display`/`Debug` impls; the cast matrix and Array API deviations in `array_api_standard`.

From the draft section "Verify notes":

> 1. No `dtype` method or field exists on tensor types: a search for `fn dtype` under `rstsr-core/src`, `rstsr-common/src`, and `rstsr/src` returns nothing, and no `PartialEq` is implemented for tensor types, so no `a.dtype()` and no tensor `==` spelling is used in this fragment. The canonical rustdoc cheatsheet row `a.dtype` -> `a.dtype()` is invalid (BC-06) and should be fixed there separately.
> 2. The complex-to-real row was changed from `a.mapv(|z| z.real())` to `(&a).real()` / `rt::real(&a)`: `TensorRealAPI` is in the prelude (`op_unary_common.rs:127`, `rstsr-core/src/prelude.rs:40`), while `num::ComplexFloat` is not re-exported by any rstsr prelude, so an element closure calling `z.real()` needs an extra trait import. The device op returns `T::AbsOut` (`device_cpu_serial/operators/op_binary_common.rs:322`). The receiver must be borrowed for a dtype-changing unary op: the owned-`Tensor` impl requires `OpAPI<T, D, TOut = T>`, and the in-crate tests use `(&a).imag()` and `(&a).sign()` for complex input (`op_unary_common.rs:272`, `:289`, `:306`).
> 3. `astype` returns `TensorCow`, a view for a same-dtype call and a dense copy in the input memory order otherwise (`astype.rs:25`, `:36`, `:44`). The free form `rt::astype(&a)` carries the same generics as the method, so the target dtype must be inferred from the binding or turbofished (`astype.rs:107`); the fragment does not show an unverified turbofish spelling.
> 4. `ld_row`, `ld_col`, and `ld(order)` return `Option<usize>`, and `testify_ld(order, operand)` is the fallible form returning `rt::Result<usize>` (`tensor2_impl.rs:29`, `:57`, `:77`, `:90`); all four are defined on `TensorBase<S, Ix2>` only.
> 5. `c_prefer` and `f_prefer` test ordered strides with gaps allowed, while `c_contig` and `f_contig` test full contiguity (`layoutbase.rs:90`, `:120`, `:194`, `:203`).
> 6. `{a:8.3}` is source-backed, not executed: the device dispatch passes the outer `Formatter` down (`format/format_tensor.rs:24`) and each element is written with `fmt_elem(elem, fmt)` (`rstsr-native-impl/src/cpu_serial/format.rs:123`), so width and precision apply per element. The existing book row uses `{a:16.8}`; the inventory flagged this claim as untested.
> 7. Elision is device-side: the last axis is elided when its length exceeds `max(MAX_PRINT, 2 * MIN_PRINT + 1)` (`cpu_serial/format.rs:118`), other axes when the length reaches `MAX_PRINT` (`cpu_serial/format.rs:64`, `:171`).
> 8. `MIN_PRINT` and `MAX_PRINT` are re-exported at `rstsr_core::format` (`format/mod.rs:34`) as well as at `rstsr_core::format::format_tensor`; the fragment uses the shorter path. The book listing uses the longer one (`book/listings/features-default/tests/numpy_cheatsheet.rs:12`).
> 9. The `Debug` impl requires `B: DeviceFormatAPI<T, D> + Debug` (`format/format_tensor.rs:54`), and `Display`/`LowerExp`/`UpperExp` require `B: DeviceFormatAPI<T, D>` with a blanket impl for `Raw = Vec<T>` devices (`format/mod.rs:86`); CUDA and HIP ship their own `format.rs`, so the 9.3 note stays some/mixed.
> 10. Row-count tension for the integrator: the 9.4 row for `np.result_type`, `np.promote_types`, `np.can_cast`, and `np.issubdtype` bundles four distinct NumPy functions in one not-available row, which conflicts with the outline's distinct-row and no-shared-missing-row rules. The fragment keeps the outline's 26-row shape; splitting that row would make 29.

### 5.3 Device-note detail kept out of the public page

#### `frag-07-iteration.md`

- Device note: `Device coverage: some/mixed.` (element iterators are bounded on `B: DeviceAPI<T, Raw = Vec<T>>`, that is host-buffer devices; details in API docs).
- Device note: `Device coverage: some/mixed.` (axis iterators carry the same `Raw = Vec<T>` bound as element iterators; details in API docs).
- Device note: `Device coverage: some/mixed.` (closure-mapping kernels are implemented for host CPU devices; no GPU implementation was found; details in API docs).

#### `frag-08-ownership-device.md`

- Device note: verify before omitting.
- Device note: verify before omitting.
- Device note: `Device coverage: some/mixed.` (raw-buffer and host-data routes depend on the backend storage kind and on `DeviceToCpuAPI`; details in API docs).
- Device note: `Device coverage: some/mixed.` (conversion is implemented per device pair; details in API docs).
- Device note: verify before omitting.

#### `frag-09-dtype-inspect.md`

- Device note: verify before omitting.
- Device note: verify before omitting.
- Device note: `Device coverage: some/mixed.` (formatting is provided by the device through `DeviceFormatAPI`; details in API docs).
- Device note: not applicable for the not-available rows; the `{a:?}` row follows the 9.3 formatting coverage.

### 5.4 Drafting notes dropped or condensed on the public page

#### `frag-07-iteration.md`

- fragment preamble (dropped):
  Internal draft fragment for the comprehensive cheatsheet, drafted from [CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) 3.7.
  Columns: `NumPy/SciPy | RSTSR | Status | Ref`. `Ref` is internal only and must be stripped from the public page.
  Rows: 16 (7.1 six, 7.2 three, 7.3 seven).
- subgroup note (condensed onto the page):
  Subgroup note: owned, arc, and cow tensors expose direct `iter`/`indexed_iter`/`iter_mut` forms equal to the view route; the iterator borrows the data owner and cannot outlive it.
- subgroup note (condensed onto the page):
  Subgroup note: `a.indexed_axes_iter_mut(axes)` is also available; every form has an `_f` twin. `axes_iter*` is unsupported on ManuallyDrop-backed views, for example views from `asarray` over a raw slice.
- subgroup note (condensed onto the page):
  Subgroup note: `_fnmut` twins also exist for `mapi`, `mapvi`, `mapb`, and `mapvb`; every row has an `_f` twin.

#### `frag-08-ownership-device.md`

- fragment preamble (dropped):
  Internal draft fragment for the comprehensive cheatsheet, drafted from [CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) 3.8.
  Columns: `NumPy/SciPy | RSTSR | Status | Ref`. `Ref` is internal only and must be stripped from the public page.
  Rows: 25 (8.1 four, 8.2 four, 8.3 seven, 8.4 six, 8.5 four).
- subgroup note (condensed onto the page):
  Subgroup note: trait forms `TensorViewAPI::view` and `TensorViewMutAPI::view_mut` also accept `&a` and `&mut a`; `TensorArc` clones share the buffer and copy on write.
- subgroup note (condensed onto the page):
  Subgroup note: the gather path arranges elements in `TensorIterOrder::K`; `into_owned` and `into_shared` pick move or gather by comparing the layout bounds with the storage length.
- subgroup note (condensed onto the page):
  Subgroup note: `to_raw`, `into_raw`, `to_vec`, and `into_vec` panic outside 1-D; their `_f` twins return an error. This 1-D host gather is not the device-conversion route, which accepts any rank (see 8.4).
- subgroup note (condensed onto the page):
  Subgroup note: the three conversions come from `TensorDeviceChangeAPI` in the prelude, with fallible twins `to_device_f`, `into_device_f`, and `change_device_f`; the target device is a Rust type passed as `&dev`, not a runtime enum.
- subgroup note (condensed onto the page):
  Subgroup note: `TensorMutable1` and `TensorMutable2` are the 1-D and 2-D aliases; the functions are used by the BLAS/LAPACK wrappers, not by elementwise operations.

#### `frag-09-dtype-inspect.md`

- fragment preamble (dropped):
  Internal draft fragment for the comprehensive cheatsheet, drafted from [CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) 3.9.
  Columns: `NumPy/SciPy | RSTSR | Status | Ref`. `Ref` is internal only and must be stripped from the public page.
  Rows: 26 (9.1 five, 9.2 twelve, 9.3 five, 9.4 four).
- subgroup note (condensed onto the page):
  Subgroup note: the cast follows Rust `as` semantics, so float to int saturates and integer to integer wraps; there is deliberately no `to_astype` or `into_astype` form.
- subgroup note (condensed onto the page):
  Subgroup note: `shape()` and `stride()` return references to the dimension and stride types; `ndim()`, `size()`, and `offset()` return `usize`; the four contiguity predicates return `bool`.
- subgroup note (condensed onto the page):
  Subgroup note: the statics are changed with `MAX_PRINT.store(12, Ordering::Relaxed)`; the same names also resolve at `rstsr_core::format::format_tensor`.

## 6. Scope D: groups 10-13

### 6.1 Integrator notes

**Group 10 Core array-API linear algebra**

- Split `np.outer` / `np.linalg.outer` and `np.vdot` / `np.vecdot` / `np.inner`; removed `np.inner` from the missing-contractions row (see 2.3).
- Reworded the norm-boundary status to point at the norm rows instead of the draft's `12.5`.
- The 10.2 subgroup note about `ext_*` and `*_from` variants was kept as one line.

**Group 11 Einsum**

- No row splits; both subgroup notes were kept in condensed form and the device note was shortened.

**Group 12 Dense linear algebra**

- No row splits; every device note was shortened to the one-line form and the long backend details are preserved in 6.3.
- Three statuses that said "see the device note" now say "details in API docs", because the notes were trimmed.
- A group lead line records that these rows use `rt::linalg::*` and need the `linalg` feature.

**Group 13 Miscellaneous and optional surfaces**

- No row splits; all four device notes were shortened.
- `einsum` is not repeated here, as in the draft.

### 6.2 Source corrections and verification items from the drafts

#### `frag-10-core-linalg.md`

From the draft section "Focused semantic review for this fragment":

> 1. `matmul_from` row: the argument order is now source-verified as `(c, a, b, alpha, beta)` (`tensor/linalg/matmul.rs:228-243`, doc example
>    `:192`), which resolves outline §4 item 4. Confirm the cell before publication.
> 2. `trace` rows: plain `trace` returns `Tensor<B::TOut, B, IxD>`, the device accumulation type, not necessarily the input dtype
>    (`tensor/linalg/trace.rs:187-197`). Decide whether the accumulation-type clause stays in the `trace_with_dtype` cell or moves to API docs.
> 3. `trace_with_dtype` cell shows only the method turbofish form, which is the form exercised by the in-source test
>    (`tensor/linalg/trace.rs:439`); the free function needs `TOut` from context or `rt::trace_with_dtype::<_, T>(&a, ())`.
> 4. `tensordot` row: the source carries an efficiency notice that general axis pairs fall back to a naive kernel and that
>    `rt::tblis::einsum` is preferred when efficiency matters (`tensor/linalg/tensordot.rs:72-81`). Decide whether that belongs in this cell
>    or only in group 11.
> 5. `cross` row: for operands of different rank the broadcasting alignment, and therefore whether `axis` is shared at all, depends on the
>    device default order (`tensor/linalg/cross.rs:20-33`). The row states the equal-rank contract only; confirm the wording.
> 6. Device notes: 10.1 and 10.2 were rewritten from the outline wording after source checks. The outline's "cross fallback" phrase could not
>    be confirmed (CUDA `cross` is a device-generic expression over the elementwise kernels, `crates-device/rstsr-cuda/src/linalg/cross.rs`),
>    and it was replaced by the `ext_matmul` and `tensordot`-engine facts.
> 7. Source inconsistency to resolve outside this fragment: `crates-device/rstsr-cuda/src/matmul/doc.md:199` says `rt::tensordot` is a scheduler
>    over the matmul chain, while `crates-device/rstsr-cuda/src/einsum/tensordot.rs:1-27` says the cuTENSOR engine replaces the former view-GEMM
>    impl and that `DeviceTensordotAPI` lives there. The code follows the second; the device note follows the code.

#### `frag-11-einsum.md`

From the draft section "Focused semantic review for this fragment":

> 1. Device note correction: the outline says the TBLIS path is "not on `DeviceCpuSerial`, CUDA, or HIP". That is true for `rt::tblis`, but
>    CUDA/HIP ship einsum and tensordot entries with the same signatures (`crates-device/rstsr-cuda/src/einsum/mod.rs:10-11`, `src/einsum/doc.md`,
>    `src/einsum/hip-doc.md`). The note now says so; confirm whether group 13.4 should carry the same pointer.
> 2. Limitation note correction: the outline's "refused by the descriptor path ... entries normally return `UnImplemented`" describes the
>    CUDA/HIP cuTENSOR/hipTensor path, not TBLIS. The TBLIS conversion passes strides through and the binding marks negative strides untested.
>    Confirm the rewritten wording.
> 3. `einsum_with_output` cell: `output` is typed `TensorMut<T, B>` (`einsum_impl.rs:86`), so the outline's bare `c` does not typecheck; the cell
>    uses `c.view_mut()`, which needs an `IxD` output tensor.
> 4. `einsum` and `tensordot` bounds: both require `T: TblisFloatAPI` and `B: DeviceAPI<T, Raw = Vec<T>> + DeviceRayonAPI`
>    (`einsum_impl.rs:71-73`, `tensordot_impl.rs:13-14`), and all operands must be on the same device (`einsum_impl.rs:161-172`). Confirm the
>    short feature/library clause is enough for the page.
> 5. `optimize` and `memory_limit` arguments: `bool` implements `PathOptimizer` and `Option<SizeType>` converts into `SizeLimitType`
>    (`opt-einsum-path-0.2.0/src/paths/mod.rs:176`, `src/typing.rs:43`); the bare `true` and `None` spelling is the one used by the in-crate
>    doc example (`einsum_impl.rs:57-62`).

#### `frag-12a-linalg-eigen-svd.md`

From the draft section "Focused semantic review for this fragment":

> 1. Stale claim avoided: `blas_impl/eig.rs:17-19`, `blas_impl/eigvals.rs:13-15` and `rstsr/src/docs/cheatsheet_linalg.md:170-171` still say
>    NumPy and SciPy return real arrays for a real spectrum. The pinned references do not: NumPy casts `w` and `vt` to complex
>    (`numpy/linalg/_linalg.py:1508-1510`) and SciPy casts only the eigenvectors to real when the input is real and every eigenvalue has zero
>    imaginary part (`scipy/linalg/_decomp.py:292-300`). No row repeats the claim; the source docstrings are a separate fix.
> 2. Stale claim avoided: `cheatsheet_linalg.md:217` says the builder structs are BLAS-only. CUDA/HIP implement `EighArgs` and `SVDArgs`
>    (`crates-device/rstsr-cuda/src/linalg/func_impl/eigh.rs`, `svd.rs`); the notes say "CPU BLAS and CUDA/HIP, not faer".
> 3. The `np.linalg.eig(a)` row keeps "always complex, unsorted". Confirm whether the cell should also say that eigenvector columns are rescaled
>    to unit 2-norm on faer (`faer_impl/eig.rs:25-44`) and follow the GEEV convention on BLAS (`blas_impl/eig.rs:19-21`).
> 4. `eigvalsh` and `eigvals` return tensors, `eigh`/`eig`/`qr`/`svd`/`cho_factor` return structs that convert with `.into()`. The struct field
>    names used in the cells are `EighResult { eigenvalues, eigenvectors }`, `EigResult { eigenvalues, left, right }`,
>    `SVDResult { u, s, vt }`, `QrResult { q, r }` and `ChoFactorResult { c, uplo }` (`traits_def.rs:177-181,318-321,668-671,710-714,749-752`).
> 5. Generalized `eigvalsh` row: CPU BLAS accepts `(&a, &b)`, `(&a, &b, uplo)` and `(&a, &b, uplo, type)`
>    (`blas_impl/eigvalsh.rs:219,246,266`); the cell shows the 4-tuple. Confirm whether the shorter tuple plus `type` in the status reads better.
> 6. `eigh` `type` argument: the impl takes `i32`; the canonical test spells it `1_u8 as i32` (`rstsr/tests/cheatsheet_linalg.rs:95`) while the
>    canonical doc writes a bare `2`. The cell uses the bare literal form.
> 7. CUDA/HIP `eig`/`eigvals` need CUDA 12.6 Update 2 (cuSOLVER 11.7) or newer and refuse generalized and left/both forms
>    (`crates-device/rstsr-cuda/src/linalg/ref_impl_blas.rs:188-215`, `src/linalg/doc.md:585-600`); HIP adds its own refusals
>    (`src/linalg/hip-doc.md`). This is group-level material, not row material.
> 8. Complex SVD `vt` on faer is unverified: `faer_impl/svd.rs:36` maps faer's `V` with `into_reverse_axes()` only, so no row claims
>    `vt = Vᴴ` for complex input. A complex reconstruction test is still needed before any such claim.
> 9. Builders are deliberately not rows here: `EighArgs`/`SVDArgs` are 12.8 rows in another fragment. The 12.1 and 12.3 device notes only point
>    at their availability.

#### `frag-12b-linalg-solvers-norms.md`

From the draft section "verify":

> New verification items found while drafting this fragment. They are not maintainer design decisions.

From the draft section "verify":

> 1. **`PinvResult` is not re-exported from `rt::linalg`.** `rstsr-linalg-traits/src/prelude.rs` omits it from
>    `rstsr_structs` (verified at the pinned baseline `7e88c4fc`). The 12.4 cells therefore use field access
>    (`.pinv`) and the 12.9 cell lists the type only as a return type, never as a nameable path. Re-check before
>    publication: the maintainer decision recorded in `linalg-idiom.md` §8.1 may export it.
> 2. **`pinv` tolerance forms are backend-split.** The 3-tuple `(a, atol, rtol)` and the bare form exist on faer,
>    CPU BLAS, and CUDA/HIP; the 2-tuple `(a, rtol)` and the `PinvRtol::Array` form exist on faer only. The cell
>    marks the 2-tuple as faer-only.
> 3. **`vector_norm` axes forms need an explicit `AxesIndex`.** The impls are written for
>    `(ord, AxesIndex<isize>)` and `(ord, AxesIndex<isize>, bool)`, so a bare integer axis does not resolve;
>    `tests/test_faer_func/func_f64.rs:996` uses `AxesIndex::Val(0)`. Do not simplify the cell to `(2, 0)`.
> 4. **`matrix_norm` rejects `0`, `3`, and unknown strings.** Verified by
>    `tests/test_faer_func/func_f64.rs:734-736`; only `±1`, `±2`, `"fro"`, `"nuc"`, and numeric `±inf` resolve.
>    `NormOrd::try_from(&str)` accepts only `"fro"` and `"nuc"` (`traits_def.rs:978`), so the string `"inf"` is
>    rejected for both norms.
> 5. **`solve_triangular` default `uplo` is the device order, not a fixed `Lower`.** `TRSM` resolves `None` to
>    `Lower` on a row-major device and `Upper` on a column-major one (`rstsr-blas-traits/src/blas3/trsm.rs:54`).
>    The cell states the row-major reading because the page assumes a row-major device.
> 6. **`inv` and `matrix_power` in-place forms are not on faer.** `faer_impl/inv.rs` and
>    `faer_impl/matrix_power.rs` accept `&TensorAny`, `TensorView`, and `Tensor` and always return a fresh
>    tensor; only the BLAS impls add a `TensorMut`/owned in-place arm.
> 7. **Separate triage, not asserted in the table.** `linalg-idiom.md` §6.4 records that CPU BLAS and CUDA/HIP
>    `det`/`slogdet` error on a singular slice where NumPy, SciPy, and faer return `0` / `(0, -inf)`. This is a
>    candidate runtime/API item, so the 12.5 `det` and `slogdet` cells carry no singular-behavior claim.
> 8. **Separate triage, not asserted in the table.** `linalg-idiom.md` §6.1 item 4 records that `pinv`'s `rank`
>    is the maximum per-matrix rank of the stack rather than a per-matrix value. Not stated in the cells.
> 9. **Reference-version note for the integrator.** The pinned SciPy 2.0.0.dev0 removed `matrix_rank`,
>    `slogdet`, and `matrix_power` from `scipy.linalg`; the 12.5 rows therefore map the NumPy spellings only.

#### `frag-12c-linalg-lu-matrixfn.md`

From the draft section "verify":

> New verification items found while drafting this fragment. They are not maintainer design decisions.

From the draft section "verify":

> 1. **`lu_solve` accepts four argument shapes.** Verified against `blas_impl/lu_solve.rs`: the flat
>    `(lu, piv, b)` and `(lu, piv, b, FlagTrans)` forms, the SciPy-shaped `((lu, piv), b)` form (through the
>    2-tuple blanket impl at `:337`), `(LuResultRef, b)`, and `(&LuFactorResult, b)`. The cell shows three.
> 2. **`ldl` has a triangle selector, not only `hermitian`.** The core impl is
>    `(a, bool, Option<FlagUpLo>)` with convenience arms `(a, bool)`, `(a, FlagUpLo)`, and bare `a`
>    (`blas_impl/ldl.rs:130`). The outline's draft row showed only `ldl(&a)` and `ldl((&a, false))`; the
>    triangle form is added here because it is a distinct SciPy-visible argument.
> 3. **`funm`'s closure takes a reference.** The bound is
>    `Fn(&Complex<T::Real>) -> Complex<T::Real> + Send + Sync` (`blas_impl/funm.rs:76`), so a call site reads
>    `funm((&a, |z| z.exp()))`. The cell keeps the `f` placeholder to avoid a pipe character inside a table
>    cell; the integrator may substitute the closure form if the MDX table escapes it safely.
> 4. **Builder availability.** `faer_impl/` contains no `EighArgs` or `SVDArgs` impl (checked by grep over
>    `rstsr-linalg-traits/src/faer_impl/`), and `crates-device/rstsr-cuda/src/linalg/func_impl/` and the HIP
>    mirror do. The cells therefore say only that coverage is mixed and leave backend names to the API docs.
> 5. **Builder inputs are `Ix2` only.** `EighArgs_::a` and `SVDArgs_::a` are
>    `TensorReference<'a, T, B, Ix2>` (`traits_def.rs:343`, `traits_def.rs:735`), so a builder cannot express a
>    batched stack; the tuple overloads can. Stated in both 12.8 cells.
> 6. **Builder can be passed directly or built first.** `EighAPI`/`SVDAPI` are implemented for both the
>    `_Builder` alias and the built `_` struct, so `.build()` is optional. The CUDA entry test
>    (`crates-device/rstsr-cuda/tests/entry_develop/test_linalg_entries.rs:896`) uses `.build().unwrap()`.
> 7. **Stale claim to avoid.** `rstsr/src/docs/cheatsheet_linalg.md:217` says the builder structs are
>    "BLAS-only". CUDA and HIP implement them, so the fragment does not repeat that wording.
> 8. **12.6 and 12.7 availability.** `schur`, `lstsq`, and all eleven matrix functions have no faer and no
>    CUDA/HIP entry (`crates-device/rstsr-cuda/src/linalg/func_impl/` lists 24 entries and none of these);
>    `lu`, `lu_factor`, `lu_solve`, and `ldl` are CPU BLAS plus CUDA/HIP. Details stay in the API docs.
> 9. **Separate triage, not asserted in the table.** `linalg-idiom.md` §7 item 7 records that `lstsq`'s
>    `rcond <= 0` / `>= 1` clamping is LAPACK-build-dependent. The 12.6 cell states only the default `rcond`.

#### `frag-13-misc.md`

From the draft section "verify":

> New verification items found while drafting this fragment. They are not maintainer design decisions.

From the draft section "verify":

> 1. **`cdist` takes views, not references.** Every `CDistAPI` impl in
>    `rstsr-sci-traits/src/distance/{impl_cpu_serial,impl_faer}.rs` is written for
>    `TensorView<'_, T, Device, D>`, so the outline's draft `cdist((&xa, &xb, metric))` does not resolve.
>    The cells use `xa.view()` / `xb.view()`, matching the in-crate playground test.
> 2. **`cdist` device set.** The impls cover `DeviceCpuSerial` and `DeviceFaer` (the latter through
>    `DeviceRayonAutoImpl`, an alias declared in `rstsr-sci-traits/src/prelude_dev.rs`). No BLAS, CUDA, or
>    HIP impl exists, so the subgroup note says CPU devices only.
> 3. **`lebedev_rule` is not a tuple call.** The signature is `lebedev_rule(n: usize, device: &B)`
>    (`integrate/lebedev.rs:75`), while the doc comment at `integrate/lebedev.rs:22` still shows
>    `lebedev_rule::<SomeDevice>(n)`. The cell follows the signature.
> 4. **Lebedev order/degree.** `lebedev_order_to_degree` accepts 32 orders from 3 to 131, and order 131 maps
>    to degree 5810 (`integrate/lebedev.rs:184`). The doc table at `integrate/lebedev.rs:74` says 5802. The
>    cell states only the order range, not a degree value.
> 5. **`pack_tri` / `unpack_tri` are not tuple calls either.** They take separate arguments
>    (`op_tri.rs:209`, `op_tri.rs:595`), and the methods `a.pack_tri(uplo)` / `a.unpack_tri(uplo, symm)` mirror
>    them. `FlagSymm` variants are `Sy`, `He`, `Ay`, `Ah`, `N` (`rstsr-common/src/flags.rs:262`).
> 6. **13.3 device note.** The outline marked this subgroup `verify before omitting`. It is not uniform:
>    `OpPackTriAPI` is implemented for `DeviceCpuSerial`, the rayon auto-impl (faer), and CUDA, but not for
>    HIP; and `rstsr-core/src/tensor/reduction.rs:37` documents a CUDA/HIP caller-order gate for the
>    `unraveled_arg*` families. The fragment therefore writes `Device coverage: some/mixed.`
> 7. **`_with_output` scope.** In `rstsr-core` the family exists for the binary arithmetic and bitwise
>    operators (`op_binary_arithmetic.rs:687`), for `pack_tri` / `unpack_tri`, and for `matmul`. The cell
>    shows the arithmetic form only; the argument order is `(a, b, output)` with separate arguments.
> 8. **`force_mut` is a core method.** It is `pub unsafe fn force_mut(&self)` on the tensor base
>    (`rstsr-core/src/tensor/ownership_conversion.rs:429`), enabled by the core `DataForceMutAPI` trait, so
>    the 13.2 cell says it is not a `rt::dlpack` item.
> 9. **`poisoned` and the flags live in different namespaces.** `poisoned` / `poisoned_f` are under
>    `rt::cuda::linalg`, while `LinalgPoison`, `CudaRuntimeFlags`, `default_flags`, and `set_default_flags`
>    are under `rt::cuda` (`crates-device/rstsr-cuda/src/prelude.rs:61`, `:90`, `:96`). The HIP prelude
>    aliases `CudaRuntimeFlags` as `HipRuntimeFlags` but keeps the name `LinalgPoison`.
> 10. **Dead files noticed, not touched.** `rstsr-sci-traits/src/distance/auto_impl_rayon.rs` and
>     `rstsr-sci-traits/src/integrate/auto_impl_rayon.rs` are not declared in their `mod.rs` files, so they
>     are not compiled. This is an observation for separate triage, not a table claim.

### 6.3 Device-note detail kept out of the public page

#### `frag-10-core-linalg.md`

- Device note: `Device coverage: some/mixed.` (CUDA/HIP validate the dtype triple at run time with a fixed error precedence, have no batch-rank cap, do not implement `ext_matmul`, and print a one-time stderr notice when a mixed-dtype product runs on the naive kernel; details in API docs).
- Device note: `Device coverage: some/mixed.` (on CUDA/HIP `rt::tensordot` runs on the cuTENSOR/hipTensor engine, declines without a loadable library, and refuses negative-stride operands; `vecdot`, `outer`, `cross` and `trace` do not pass through the matmul chain; details in API docs).
- Device note: see 12.5.
- Device note: not applicable.

#### `frag-11-einsum.md`

- Device note: `Device coverage: some/mixed.` (the TBLIS plugin needs a rayon-capable CPU device with `Raw = Vec<T>`, so not `DeviceCpuSerial`; CUDA/HIP provide the same-signature entries `rt::cuda::einsum` and `rt::hip::einsum` on cuTENSOR/hipTensor, which decline without a loadable library and refuse negative-stride operands at the tensor descriptor; details in API docs).

#### `frag-12a-linalg-eigen-svd.md`

- Device note: `Device coverage: some/mixed.` (standard and generalized `eigh` are on faer, CPU BLAS and CUDA/HIP, and faer additionally accepts `(&a, None)`; generalized `eigvalsh` has no faer entry, so use `eigh((&a, &b, uplo, type))` there; the `EighArgs` builder is on CPU BLAS and CUDA/HIP only; details in API docs).
- Device note: `Device coverage: some/mixed.` (the bare standard forms are on faer, CPU BLAS and CUDA/HIP; the generalized and left/both forms are CPU BLAS only and CUDA/HIP refuse them; the standard `Homogeneous` form is on CPU BLAS and CUDA/HIP but not on faer; on the BLAS devices every input is scratch; details in API docs).
- Device note: `Device coverage: some/mixed.` (`cho_factor` and `cho_solve` have no faer entry; the `EighArgs`/`SVDArgs` builders of 12.8 are on CPU BLAS and CUDA/HIP only, and CUDA/HIP SVD serves `gesvd` while CPU BLAS defaults to `gesdd`; details in API docs).

#### `frag-12b-linalg-solvers-norms.md`

- Device note: `Device coverage: some/mixed.` (details in API docs).
- Device note: omit.
- Device note: not applicable.

#### `frag-12c-linalg-lu-matrixfn.md`

- Device note: `Device coverage: some/mixed.` (this subgroup is narrower than 12.1-12.5; details in API docs).
- Device note: `Device coverage: some/mixed.` (narrower than 12.1-12.5; details in API docs).
- Device note: `Device coverage: some/mixed.` (builders are not available on every backend; details in API docs).

#### `frag-13-misc.md`

- Device note: `Device coverage: some/mixed.` (CPU devices only; details in API docs).
- Device note: `Device coverage: some/mixed.` (CPU only; details in API docs).
- Device note: `Device coverage: some/mixed.` (details in API docs).
- Device note: `Device coverage: some/mixed.` (device-crate surfaces; details in API docs).

### 6.4 Drafting notes dropped or condensed on the public page

#### `frag-10-core-linalg.md`

- fragment preamble (dropped):
  Status: draft fragment for the approved comprehensive cheatsheet, 2026-12-17. 12 rows across four subgroups. `Ref` is INTERNAL ONLY and
  must be stripped from public book tables. Source: [CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) §3.10, subgroups 10.1 to 10.4. Design:
  [CHEATSHEET-REDESIGN.md](../CHEATSHEET-REDESIGN.md). `src:` marks a spot check against current RSTSR source
  (`/home/a/rstsr_pack/rstsr`, HEAD `7e88c4fc`, workspace version 0.11.0-alpha.1); `src:` paths are relative to `rstsr-core/src/` unless they
  name another crate.
- subgroup note (condensed onto the page):
  Subgroup note: `ext_matmul`, `ext_outer`, `ext_tensordot`, `ext_cross`, `ext_vecdot` and the remaining `*_from` forms (`outer_from`,
  `tensordot_from`, `vecdot_from`) fold into the rows above as variants; keep them out of separate rows.

#### `frag-11-einsum.md`

- fragment preamble (dropped):
  Status: draft fragment for the approved comprehensive cheatsheet, 2026-12-17. 4 rows in one subgroup, kept concise. `Ref` is INTERNAL ONLY
  and must be stripped from public book tables. Source: [CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) §3.11, subgroup 11.1. Design:
  [CHEATSHEET-REDESIGN.md](../CHEATSHEET-REDESIGN.md). `src:` marks a spot check against current RSTSR source
  (`/home/a/rstsr_pack/rstsr`, HEAD `7e88c4fc`, workspace version 0.11.0-alpha.1); `src:` paths are relative to
  `crates-plugin/rstsr-tblis/src/` unless they name another crate.
- subgroup note (condensed onto the page):
  Subgroup note (limitation): operand strides are handed to TBLIS unchanged, with no materialization, and the TBLIS binding documents negative
  strides as untested (`einsum_impl.rs:109-115`; `tblis-0.2.6/src/containers.rs:18-19`); subscripts may be non-ASCII, at most 128 characters
  with 52 recommended (`einsum_impl.rs:29-31`). Details in API docs.
- subgroup note (condensed onto the page):
  Subgroup note (surface): `tensordot_with_output`, `tensordot_with_output_f` and `from_tblis_tensor` are public but not in the `rt::tblis`
  prelude (`prelude.rs:6-7`), and the in-place `einsum_from` method needs `rt::tblis::TblisEinsumFromAPI` in scope (`einsum_impl.rs:235-263`).

#### `frag-12a-linalg-eigen-svd.md`

- fragment preamble (dropped):
  Status: draft fragment for the approved comprehensive cheatsheet, 2026-12-17. 19 rows across three subgroups (12.1 to 12.3). `Ref` is
  INTERNAL ONLY and must be stripped from public book tables. Source: [CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) §3.12, subgroups
  12.1 to 12.3. Design: [CHEATSHEET-REDESIGN.md](../CHEATSHEET-REDESIGN.md). `src:` marks a spot check against current RSTSR source
  (`/home/a/rstsr_pack/rstsr`, HEAD `7e88c4fc`, workspace version 0.11.0-alpha.1); `src:` paths are relative to `rstsr-linalg-traits/src/`
  unless they name another crate. Reference defaults were checked against NumPy `48fecee545` (2.5.2) and SciPy `791ccf2df0` (2.0.0.dev0).
- group note (dropped):
  Group note: one `Device coverage: some/mixed.` line at group level, with details linked to API docs; subgroups 12.1 to 12.3 below carry the
  same short line because their availability differs. Builders (`EighArgs`, `SVDArgs`) and result structs are rows in 12.8 and 12.9, not here.

#### `frag-12b-linalg-solvers-norms.md`

- fragment preamble (dropped):
  Draft fragment for the approved comprehensive cheatsheet revamp, 2026-12-17. Not a book page.
  Outline: [../CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) §3.12.4, §3.12.5, §3.12.9.
  Design brief: [../CHEATSHEET-REDESIGN.md](../CHEATSHEET-REDESIGN.md).
- fragment preamble (dropped):
  Scope: subgroups 12.4 (7 rows), 12.5 (6 rows), 12.9 (2 rows). Total 15 rows.
  Columns follow the outline: `NumPy/SciPy | RSTSR | Status | Ref`. `Ref` is internal only and must be stripped
  by the integrator. Status is optional and blank where the mapping needs no caveat.

#### `frag-12c-linalg-lu-matrixfn.md`

- fragment preamble (dropped):
  Draft fragment for the approved comprehensive cheatsheet revamp, 2026-12-17. Not a book page.
  Outline: [../CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) §3.12.6, §3.12.7, §3.12.8.
  Design brief: [../CHEATSHEET-REDESIGN.md](../CHEATSHEET-REDESIGN.md).
- fragment preamble (dropped):
  Scope: subgroups 12.6 (6 rows), 12.7 (11 rows), 12.8 (2 rows). Total 19 rows.
  Columns follow the outline: `NumPy/SciPy | RSTSR | Status | Ref`. `Ref` is internal only and must be stripped
  by the integrator. Status is optional and blank where the mapping needs no caveat.

#### `frag-13-misc.md`

- fragment preamble (dropped):
  Draft fragment for the approved comprehensive cheatsheet revamp, 2026-12-17. Not a book page.
  Outline: [../CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) §3.13.1 to §3.13.4.
  Design brief: [../CHEATSHEET-REDESIGN.md](../CHEATSHEET-REDESIGN.md).
- fragment preamble (dropped):
  Scope: subgroups 13.1 (4 rows), 13.2 (3 rows), 13.3 (4 rows), 13.4 (3 rows). Total 14 rows.
  Columns follow the outline: `NumPy/SciPy | RSTSR | Status | Ref`. `Ref` is internal only and must be stripped
  by the integrator. Status is optional and blank where the mapping needs no caveat.
  `einsum` is owned by `frag-11-einsum.md` and is not repeated here.

## 7. What is not in this file

- No maintainer decision is requested. The open items are code facts and semantic checks for the grouped review.
- No build, test, or book build was run for this integration; all source claims come from the fragment drafts and their
  spot checks.
- The zh-hans page is unchanged and still shows the old content; parity work is a later step.

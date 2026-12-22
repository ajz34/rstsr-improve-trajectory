# Phase 3 group C1: independent semantic review

Reviewer: `phase3-c1-glm` (GLM-5.4). Read-only review of `/home/a/rstsr_pack/rstsr`
at base `0d6024fa` plus the uncommitted C1 changes on `261217/docs-revamp`
(50 modified files + 1 untracked file, +1512/-1621). No source edit, commit,
fetch, cargo run or GPU run was performed; the writer's gates (doc_draft 193
passed, doctests 336 passed / 2 ignored, `cargo doc` clean, `cargo fmt --check`
clean) are quoted from `PHASE3-C1-NOTES.md` and were not re-run here. Every
module in the diff was read in full in its current state and compared with the
base diff, the source implementation, and the local references (NumPy `48fecee545`
= 2.5.2, Array API spec, both under `~/Git-Others`).

Mechanical check: the 34 changed files under `rstsr-core/src/` contain no
changed code line; the only non-comment lines in that diff are 14 added blank
lines, so the change is documentation-only as declared.

## 1. Verdict

**Commit-ready after four bounded Medium fixes; no Critical or Major finding.**
The semantic corrections are right against source on every item the lead
listed (details in §3). The four Medium items are: one stale false sentence left
in the `reshape` anchor (contradicting its own Panics), one over-claiming new
Panics bullet on `asarray`, one accepted container form that the `concat`
consolidation dropped, and the missing `vecdot` registry entry (U9). All are
one-paragraph fixes. Before committing, `git add` the untracked
`rstsr-core/tests/doc_draft/creation/test_asarray.rs`, otherwise
`creation/mod.rs` (`pub mod test_asarray;`) does not compile.

## 2. What was read

- Policy: `api-doc-conventions` skill (§4 order notices, §5 examples, §10 divs),
  `references/overload-patterns.md`; `rstsr-core/src/docs/order_semantics.md`
  (for U15).
- Inputs: `PHASE3-C1-NOTES.md`, `PHASE3-C1-SCOUT-A..D.md`,
  `PHASE3-C1-DOCODE-A..C.md`, `PHASE3-DECISIONS.md` (C1 disposition).
- Full current text of every changed source file: `manipulation/{transpose,
  expand_dims, flip, squeeze, moveaxis, into_dim, to_contig, to_layout,
  repeat, roll, tile, reshape, broadcast, into_compatible_shape, flip_trans,
  mod}.rs`, `asarray.rs`, `astype.rs`, `creation.rs`, `creation_from_tensor.rs`,
  `linalg/{vecdot, matmul, matrix_transpose, outer, trace, cross, tensordot,
  mod}.rs`, `ext_linalg/{matmul, vecdot, tensordot, outer, cross, mod}.rs`;
  the full base diff of each (to check for dropped forms); the changed
  `doc_draft` files and `doc_coverage.csv` (34 `P3-C1` rows = 30 + 4 new).
- Source checked against: `rstsr-common/src/axis_index.rs`,
  `axes_pair_index.rs` (as reported by SCOUT-D), `layout/{layoutbase, matmul}.rs`,
  `flags.rs` (all under `rstsr-common/src`), `format_layout.rs`;
  `rstsr-core/src/tensorbase.rs` (`new_f`), `ownership_conversion.rs`
  (`into_owned`), `rstsr-core/src/device_cpu_serial/creation.rs`;
  `rstsr-native-impl/src/cpu_serial/{creation, op_tri}.rs`;
  `rstsr-dtype-traits/src/promotion.rs`; `linalg/cross.rs` helpers.
- References: NumPy `_core/numeric.py` (`roll`), `_core/src/multiarray/
  multiarraymodule.c` (`ascontiguousarray` / `asfortranarray`), `_core/
  _add_newdocs.py`, `lib/tests/test_shape_base.py` (`gh4679`), `lib/
  _shape_base_impl.py`; Array API `data_type_functions.py` (`astype`).
- Not re-verified at runtime: U11 (tensordot GEMM path on other devices), U12
  (`beta = 0` non-read on faer/CUDA), U13 device cast kernels; their wording
  is source-derived and conservative.

## 3. Verified-correct corrections (lead's checklist)

| Item | Evidence | Result |
| --- | --- | --- |
| transpose axis meaning | `Layout::transpose`: `shape[i] = shape_old[axes[i]]` (`layoutbase.rs:499-501`); doc `transpose.rs:48` | Correct; old sentence was the inverse permutation |
| expand_dims `None` / `_f` / positions | `axes.as_ref()` before validation (`expand_dims.rs:21`), `AxesIndex::as_ref` panics on `None` (`axis_index.rs:12`); `normalize_axes_index(axes, ndim + len_axes)` (`:22`) | Correct: `None` panics in both forms (`:57-58`, `:111`), positions `0..=N+k-1` (`:53-55`, `:112-113`); `()` = empty list (`axis_index.rs:81-85`); sequential `dim_insert` reproduces NumPy (`[0, 2]` -> `[1, 2, 1]`) |
| repeat forms | `AxesIndex::Vec` -> runtime error; `()` -> empty list | Correct: every list-form axis rejected (`repeat.rs:311-313`, Panics `:405+`); old "`()` = flattened" claim gone |
| roll forms + NumPy difference | NumPy `roll`: `broadcasted = broadcast(shift, axis)`, `shifts[ax] += int(sh)` (`numeric.py:1307-1314`) | Correct: NumPy sums a shift list onto a one-element axis list, RSTSR rejects (`roll.rs:357-368`, Call forms) |
| tile forms | `Val(v) -> vec![v]` + rank padding (`tile.rs:26-47`); negative scalar/array -> `TryFromIntError`, tuple -> `.ok().unwrap()` panic (`axis_index.rs:103-230`) | Correct |
| to_prefer / to_layout orders | `c_prefer`/`f_prefer` weaker than contiguity (`layoutbase.rs:90-137`); view iff `Layout::eq` (`:603-621`); copy via `assign_arbitary_uninit` in device default order | Correct; (b) notice + per-order examples match DOCODE-A probes (`[[0 2 4 6 8 10],[1 3 5 7 9 11]]`, `[0 3 1 4 2 5]`) |
| vecdot / ext order and promotion | Free-axis broadcast via `broadcast_layout(..., default_order)` (`linalg/vecdot.rs:341-342`) | Correct: example values recomputed by hand (14/126/366, 86/390/822); same-free-count => order-independent; `ext_` admonition on all five pages; base <-> ext `## Variants` links present |
| tril / triu / diag | `tril_cpu_serial`/`triu_cpu_serial` always the last two axes (`dim_split_at(-2)`, `op_tri.rs:587-622`); `Layout::diagonal` offset sign (`layoutbase.rs:388-399`); borrowed -> `into_contig_f(default_order)` (`creation.rs:3087`, `:3373`) then in place | Correct ("above the k-th diagonal"); one qualifier missing on `triu` (L1) |
| creation / concat / stack / meshgrid ownership, layout | `new_contig(None, device.default_order())` (`creation_from_tensor.rs:822`); meshgrid `into_contig_f(device.default_order())` vs view / stride-0 (`:459-465`); Overloads Tables match the impl lists (`:766-893`, `:520-600`) | Correct, except the `concat` container list (M4) |
| asarray signatures / defaults | Every table row mapped to an impl (`asarray.rs:357-936`); `TensorIterOrder::default()` is the process-wide `K`, not a device order (`rstsr-common/src/flags.rs:149-153`) | Correct: raw -> `IxD`, tensor inputs keep `D`, 16 scalar types, owned-with-order moves without copy |
| astype pairs / casts | `promotion.rs:124-554`: complex->real absent, complex->bool = `self != zero`, `usize`<->`isize` absent, numeric = Rust `as` | Correct, two wording imprecisions (L8) |
| matmul / tensordot | Result layout `sc.c()` / `sc.f()` by order (`rstsr-common/src/layout/matmul.rs:104-107`); tensordot axis resolution consults no device order (`linalg/tensordot.rs:11-39`) | Correct; pair example 69 vs 70 recomputed; ColMajor example `[3, 4, 2] @ [4, 5, 2] -> [3, 5, 2]` consistent |

Consolidation check: no `# Overload List` remains in the C1 files; every
semantic form of the removed lists is still stated once (Parameters
`Overloads:` sub-bullets, `# Call forms`, or `# Overloads Table`), including
`stack` axis range `0..=ndim` (`creation_from_tensor.rs:1259`), `unstack`
negative axes (`:1493`), the five `ReshapeArgs` spellings
(`reshape.rs:296-313`), and all `tile`/`flip`/`squeeze` `None`/`()` forms. The
one exception is `concat` (M4).

## 4. Findings

### Medium

**M1. `rstsr-core/src/tensor/manipulation/reshape.rs:869`** - stale false
shape rule on the primary `reshape` anchor.

> "Negative values are supported and indicate counting dimensions from the back."

Contradicts the same docstring's Panics ("a negative value other than `-1`",
`:888-890`) and `reshape_substitute_negatives` ("Negative index must be -1.").
The diff fixed this sentence in `reshape_with_args` (`:284-285`), `change_shape`
(`:594-595`) and `into_shape`, but not here; `PHASE3-C1-NOTES.md` U8 says
"Documented in all four anchors".

Fix: replace line 869 with the two lines used at `:284-285`: "At most one entry
may be `-1`, which is inferred from the total number of elements. No other
negative value is accepted."

**M2. `rstsr-core/src/tensor/asarray.rs:317`** - new Panics bullet over-claims.

> "Panics if the length of the input does not match the given shape."

Every raw-data form builds through `Tensor::new_f` (`asarray.rs:493`, `:195-204`
of `tensorbase.rs`), which only checks `idx_max <= storage.len()`
(`bounds_index()`, `layoutbase.rs:238-263`). A too-short input panics
(`ValueOutOfRange`), but a longer input is accepted with the surplus elements
unreachable: `asarray((vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [2, 3]))` returns a
`[2, 3]` tensor.

Fix: "Panics if the input is shorter than the given shape or [`Layout`]
requires; a longer input is accepted and its surplus elements are unreachable."

**M3. `rstsr-core/tests/tracking/numpy_differences.md`** - missing `vecdot`
entry (U9).

The difference is real and runtime-confirmed by the writer
(`test_doc_rank_differing_order`): NumPy `vecdot` always aligns the free axes
from the last axis; RSTSR aligns from the first under `ColMajor`, so
`[3, 4]` vs `[2, 3, 4]` with axes `(1, 2)` gives `[2, 3]` on a row-major device
and `InvalidLayout` on a column-major one. The registry already carries the
analogous entries for `matmul` (`:772`) and `trace` (`:738`); `PHASE3-DECISIONS.md`
makes this entry a condition of coverage acceptance. Layer 2 is satisfied by the
docstring (the (b) notice and the per-order example are self-contained), so the
docstring side is fine; add a one-sentence NumPy contrast under `# Notes of API
accordance` (`linalg/vecdot.rs:187-191`, currently a bare triple), for example:
"NumPy always aligns the non-contracted axes from the last axis, which is the
[`RowMajor`] behavior; under [`ColMajor`] a rank-differing pair broadcasts
differently or fails, as shown above."

Suggested entry (modelled on the `matmul` section):

```
## `vecdot` free axes align by the device default order

- **numpy:** `numpy.vecdot` (always aligns the non-contracted axes from the last
  axis; NumPy is row-major only).
- **rstsr:** doc_draft::linalg::test_vecdot::doc_vecdot::test_doc_rank_differing_order
- **tag:** col-major-transfer
- **status:** open

`rt::vecdot` / `rt::ext_vecdot` broadcast the non-contracted axes like every
broadcasting operation: from the last axis under `RowMajor` (NumPy and the
array-API contract) and from the first axis under `ColMajor`. For operands whose
free parts differ in rank the conventions disagree: `vecdot(&a, &b, (1, 2))` with
`a: [3, 4]`, `b: [2, 3, 4]` gives shape `[2, 3]` on a row-major device and raises
`InvalidLayout` (3 vs 2) on a column-major one. For equal free ranks the values
coincide and only the result layout follows the order. Same class as the
`matmul` and `trace` entries.
```

**M4. `rstsr-core/src/tensor/creation_from_tensor.rs:670-671, 678-680`** -
`concat` consolidation dropped an accepted container form.

The base Overload List stated "`tensors` accepts owned (`Vec<TensorAny>` /
`[TensorAny; N]`) and reference (`Vec<&TensorAny>` / `&Vec<&TensorAny>` /
`[&TensorAny; N]`) forms". The consolidated page keeps only "also accepts owned
`Vec<TensorAny>` / `[TensorAny; N]` forms" (`:670-671`) and "the tensors to
join" (`:678`). The `&Vec<&TensorAny>` and `&Vec<TensorAny>` forms are accepted
(`:846-864`, `:884-890`) and are listed on the `hstack` / `vstack` / `stack`
pages (`:947-948`, `:1099`, `:1257-1258`); NOTES R7 says they "are now
documented" for all four functions. This fails the migration test "every
accepted semantic form still discoverable".

Fix: copy the sibling sentence into `concat` Parameters: "Owned (`Vec<TensorAny>`,
`&Vec<TensorAny>`, `[TensorAny; N]`) and reference (`Vec<&TensorAny>`,
`&Vec<&TensorAny>`, `[&TensorAny; N]`) containers behave the same."

### Low

**L1. `creation.rs:3249` (`triu`)** - "while the memory layout of the result
follows the device default order" lacks the qualifier `tril` has at `:2940`
("of a result produced from a borrowed input"). Owning and `TensorMut` inputs are
masked in place (the owning / `TensorMut` impls after `:3395`; only the
borrowed impl copies, `:3373`) and keep their layout. Use the `tril` wording.

**L2. `to_contig.rs:311, 436, 448, 466, 478, 503, 513, 523, 534, 545, 555`** -
the eleven `to_prefer` variant titles still read "Convert tensor to preferred
layout if not already contiguous.", the inaccuracy the anchor (`:330`)
corrected, and policy §2 requires the anchor's title verbatim.

**L3. `reshape.rs:326-400` (`reshape_with_args`)** - the removed Overload List
snippet was this page's only example of `order` / `copy = true`; the remaining
examples call only `reshape_with_args_f(.., false)` on `RowMajor`, so the (b)
page has no ColMajor example (policy §4). Restore a two-call example; its outputs
are already asserted in `test_reshape.rs:335-375` (`overload_list`):
`a.reshape_with_args([3, 2], RowMajor)` -> `[[ 0 1] [ 2 3] [ 4 5]]`,
`a.reshape_with_args([3, 2], (ColMajor, true))` -> `[[ 0 4] [ 3 2] [ 1 5]]`.

**L4. `into_compatible_shape.rs:140-153`** - this diff prefixed the two
`to_compatible_shape_f` calls with `#` (`:150`, `:152`), so the example titled
"will panic" now shows only the construction of `a` and no reshape call. Keep
the two `_f` calls visible (`is_ok()` / `is_err()` are asserted in
`test_into_compatible_shape.rs:35-37`).

**L5. `ext_linalg/vecdot.rs:35-47, 60-74`; `ext_linalg/cross.rs:35-47, 68-83`**
- (b) div without a per-order example (policy §4); `ext_matmul.rs:66-92` has
one. Cheapest fix: one sentence in `# Examples` pointing to the base page's
"## Difference between [`RowMajor`] and [`ColMajor`]" (the rules are stated to
be those of `vecdot` / `cross` already).

**L6. Non-verbatim (b) sentence.** `asarray.rs:32-33` and `linalg/cross.rs:24-29`
replace the template sentence with a qualified one. `trace.rs:41-44` and
`ext_cross.rs:39-45` show the compliant shape (template sentence, qualifier after
the colon / after the div). Align `asarray` and `cross`.

**L7. Accordance prose on newly added sections.**
- `to_contig.rs:136-138` (and optionally `:398-399`): NumPy `ascontiguousarray`
  and `asfortranarray` pass `ndmin=1` (`multiarraymodule.c:1898`, `:1940`; docs
  "ndim >= 1"), so a 0-D input becomes 1-D there while `to_contig` keeps the
  shape. Add one sentence.
- `linalg/vecdot.rs:187-191`: see M3; also the `axes` spelling differs from
  NumPy's gufunc form (`axes=[1, 2]` is a per-operand list in NumPy, the
  same-axes shorthand in RSTSR; `[[0, 1], [0, 1]]` does not compile). Parameters
  state the RSTSR side (`:74-82`); one clause in the accordance section closes
  the porting gap, as `tensordot` does.

**L8. `astype.rs:59-60, 63-64`** - (a) "cross-casts ... between the 128-bit
integers are not provided": `promotion.rs` has no `DTypeCastAPI` impl for
`i128` / `u128` at all, so no cast to or from them exists. (b) "out-of-range
values are implementation-defined by the Array API": the spec leaves NaN and
infinity to integral types implementation-dependent (`data_type_functions.py:22`);
RSTSR's saturating rule is defined. Optional: a registry entry for float->int
saturation (Rust `as`) versus NumPy's C cast.

**L9. `creation.rs:45-47` (`arange`)** - "generated by repeatedly adding `step`
to `start` ... same convention as NumPy" describes only the fallback
`arange_by_partial_ord_cpu_serial`
(`rstsr-native-impl/src/cpu_serial/creation.rs:7-30`). The CPU serial device
uses `start + i * step` (`rstsr-core/src/device_cpu_serial/creation.rs:115`,
native int path `:48`), and floats use NumPy's `delta` fill
(`rstsr-native-impl/src/cpu_serial/creation.rs:73-82`).
Reword as "`start + i * step`".

**L10. Merged-snippet artefacts.** Lead-in sentences introduced by this diff
repeat the first example's basic call and lack the blank `///` line before the
fence (renders, but drifts from every other block):
`creation.rs:344-352` (`empty`), `:576`, `:824`, `:1070-1078` (`full`),
`:1400`, `:1819`, `:2027`, `:2270`, `:2539`, `:2757`, `:2996`, `:3290`;
`creation_from_tensor.rs:306-330` (`meshgrid`), `:1281-1290` (`stack`),
`:1517-1527` (`unstack`). Drop the duplicated basic call and add the blank
line.

**L11. Display form (policy §5, first output line on the `println!` line).**
`to_contig.rs:90-92, 96-98, 111-113, 116-118` and `to_layout.rs:99-101, 106-108`
drop the printed prefix (`layout of sliced tensor: `, `a layout: `, ...).
`asarray.rs:241` is a dangling sentence with no example after it (pre-existing,
page touched); `asarray.rs:185` "but do not accept" -> "does not accept".

**L12. `linalg/matmul.rs:105-108`** - "so the same operand shapes give a
different result shape (here `[3, 5, 2]` for `[3, 4, 2] @ [4, 5, 2]`, instead of
`[2, 3, 5]` for `[2, 3, 4] @ [2, 4, 5]`)": the two shape pairs shown are
different. Reword: "the shapes are read with all axes reversed: the ColMajor
spelling `[3, 4, 2] @ [4, 5, 2]` of the `[2, 3, 4] @ [2, 4, 5]` case gives
`[3, 5, 2]` instead of `[2, 3, 5]`".

**L13. Pre-existing doc_draft gaps on touched pages (doctest-only or
unasserted).** `roll.rs:451` RowMajor output of the Row/Col pair (`[[ 5 0 1]
[ 2 3 4]]`) is asserted nowhere; `repeat.rs:385` RowMajor `[ 0 0 1 2 3 4 5]`
likewise; `roll.rs:432-436` flattened example has a doctest assert but no
doc_draft twin. One-line additions to `test_roll.rs` / `test_repeat.rs`.

**L14. U15 notice form - decision for main, not a correctness defect.**
The qualified sentence ("element values are identical ..., while the memory
layout of the result follows the device default order") at `creation.rs:2940`,
`:3249` and `creation_from_tensor.rs:35, 222, 665, 934, 1086, 1243` is
semantically accurate. It is, however, a third form beside the two the policy
sanctions, and C1 uses both other treatments for the same fact: `tensordot`
(`linalg/tensordot.rs:71`), `outer` and `ext_outer` keep the (a) one-liner and
put "contiguous in the device default order" in Returns;
`order_semantics.md:58-60` frames it as "unaffected in their results. Only the
memory arrangement of newly allocated results follows the default order".
Recommended: restore the (a) one-liner on the eight U15 pages (six already
carry the layout sentence in Returns/intro), which is policy-conformant and
uniform with `tensordot` / `outer`. Alternatives: promote them to (b) with a
layout-Debug example per mode (as the policy already does for `zeros`), or
amend the policy with the qualified form. No per-order value examples are
needed under any option.

**Nits.** `reshape.rs:882` "shape-not-compatible" -> "layout-not-compatible"
(the ownership table below says layout). `reshape.rs:295, 304` trailing
whitespace on `///   ` lines. `to_layout.rs:87-89` "non-singleton axes" ->
"axes of size other than 0 or 1" (`Layout::eq` doc). `linalg/tensordot.rs:78-79`
second sentence of the Efficiency Notice is not scoped to the CPU serial device
the first sentence names (U11).

## 5. U1-U18 / R1-R8 disposition

| ID | Disposition |
| --- | --- |
| U1 to_layout order dependence | Confirmed; (b) notice + per-order examples correct (DOCODE-A). Runtime question logged (R-list) |
| U2 to_prefer preference | Confirmed against `c_prefer` / `f_prefer`; L2 for the variant titles |
| U3 expand_dims(None) | Confirmed at `AxesIndex::as_ref`; documented for both forms |
| U4 moveaxis(None) | Confirmed (`normalize_axes_index` raises); documented |
| U5 repeat list axis | Confirmed; documented |
| U6 roll broadcast rule | Confirmed against NumPy source; documented as difference |
| U7 tile | Confirmed; documented |
| U8 reshape shape rules | **Not fully done**: `reshape.rs:869` (M1) |
| U9 vecdot order | Confirmed as a genuine NumPy difference; registry entry missing (M3) |
| U10 non-ext dtype rule | Docs claim only "mixed primitive dtypes do not compile"; consistent |
| U11 tensordot efficiency | CPU-serial scoping is conservative and correct; see nit |
| U12 matmul_from beta = 0 | Source-derived wording names the three devices; not runtime-verified here |
| U13 astype | Matrix confirmed in `promotion.rs`; wording L8 |
| U14 asarray | Confirmed against impls; `TensorIterOrder::default()` = process-wide `K` |
| U15 notice form | Semantically right; form decision for main (L14) |
| U16 broadcast_shapes | Confirmed: `order` argument only, no device consulted |
| U17 transcripts | `to_broadcast` line numbers 611-613 are in step with the current file; column comes from the scratch run (declared) |
| U18 trace_with_dtype | Minimal-tier; doc_draft twin added; acceptable |
| R1-R8 | Runtime-only; no runtime line changed (diff filter). No doc contract depends on them. R6 ("scalar not allowed") slightly over-broad for an explicit empty pair on 0-D; left undocumented as decided |

## 6. Module coverage

| Module | Read | Diff checked for dropped forms | Notes |
| --- | --- | --- | --- |
| manipulation/transpose.rs (+reverse_axes, swapaxes) | full | yes | correct; forms in Parameters |
| manipulation/expand_dims.rs | full | yes | correct |
| manipulation/flip.rs | full | yes | correct |
| manipulation/squeeze.rs | full | yes | correct |
| manipulation/moveaxis.rs | full | yes | correct |
| manipulation/into_dim.rs | full | yes | correct |
| manipulation/to_contig.rs (to_contig, to_prefer) | full | yes | L2, L7, L11 |
| manipulation/to_layout.rs | full | yes | correct; L11, nit |
| manipulation/repeat.rs | full | yes | correct; L13 |
| manipulation/roll.rs | full | yes | correct; L13 |
| manipulation/tile.rs | full | yes | correct |
| manipulation/reshape.rs (4 anchors + table) | full | yes | M1, L3, nits |
| manipulation/broadcast.rs (3 anchors) | full | yes | correct |
| manipulation/into_compatible_shape.rs (+deprecated) | full | yes | L4 |
| manipulation/flip_trans.rs | full | yes (new row) | correct (`FlagTrans::flip`, `CN` error) |
| manipulation/mod.rs | full | yes | header only |
| asarray.rs | full | yes | M2, L6, L11 |
| astype.rs | full | yes | L8 |
| creation.rs (15 anchors) | full | yes | L1, L9, L10 |
| creation_from_tensor.rs (diag, meshgrid, concat, hstack, vstack, stack, unstack, atleast_*) | full | yes | M4, L1, L10 |
| linalg/vecdot.rs | full | yes | M3, L7 |
| linalg/matmul.rs (+matmul_from, matmul_with_output) | full | yes | L12 |
| linalg/matrix_transpose.rs | full | yes | asserts only |
| linalg/outer.rs | full | yes | correct |
| linalg/trace.rs (+trace_with_dtype) | full | yes | correct |
| linalg/cross.rs | full | yes | L6 |
| linalg/tensordot.rs (+tensordot_from) | full | yes (new row) | correct |
| linalg/mod.rs, ext_linalg/mod.rs | full | yes | headers |
| ext_linalg/{matmul, vecdot, tensordot, outer, cross}.rs | full | yes | L5 |
| tests/doc_draft/{manipulation x7, creation x2, linalg x6} | diff + asserted strings | n/a | consistent with displayed outputs where changed |
| tests/tracking/doc_coverage.csv | diff | n/a | 34 rows, notes match the changes |

## 7. Commit checklist

1. Fix M1-M4 (one sentence or one registry section each).
2. Optionally batch L1-L12 (all one-line edits) in the same commit; L13/L14 at
   main's discretion.
3. `git add rstsr-core/tests/doc_draft/creation/test_asarray.rs` (untracked; the
   modified `creation/mod.rs` references it).
4. Re-run after edits (the writer's gate set): `cargo test -p rstsr-core
   --test entry_row_cpu --features "backtrace row_major" --no-default-features
   -- doc_ --test-threads=1`, `cargo test -p rstsr-core --doc --
   --test-threads=1`, `cargo doc -p rstsr-core --no-deps`, `cargo fmt --all --
   --check`, `git diff --check`.

## 8. Delta re-review (read-only, after `00492a46`, 2026-12-19 05:15)

Method: the tree reviewed above was reconstructed (`git archive 0d6024fa` +
`/tmp/c1_full.diff` in a scratch directory) and compared with the working
tree, so only this round's exact delta was read: 20 source files, 7
`doc_draft` files, `doc_coverage.csv`, `numpy_differences.md`. No cargo run by
me; artifact timestamps are consistent with the writer's gates having run
after the last source edit (`target/doc` regenerated 05:08:08, `entry_row_cpu`
rebuilt 05:11:57, last source edit `ext_linalg/cross.rs` 05:07:50).

Still true mechanically: no changed code line under `rstsr-core/src/` (only
blank and `///`/`//!` lines), `git diff --check` clean, no `# Overload List`
left, no local paths in tracked files.

### 8.1 Fixes verified present and correct

| Finding | Where it now lives | Check |
| --- | --- | --- |
| M1 | `reshape.rs:963-964` (all four anchors `:282`, `:619`, `:770`, `:963`) | `-1`-only rule, matches Panics and source |
| M2 | `asarray.rs:316-317` | shorter / longer wording; both Panics bullets are true (`bounds_index`: `max` vs length, `min < 0`) |
| M3 | `numpy_differences.md:818-833`; `linalg/vecdot.rs:195-203` | entry appended per the file's rule, tag `col-major-transfer`, cited test path exists (`test_vecdot.rs:7`, `:71`); `InvalidLayout (3 vs 2)` matches DOCODE-B; accordance prose on NumPy free axes and `axes` spelling is accurate (`axes_pair_index.rs:10-113`) |
| M4 | `creation_from_tensor.rs:675-676` | all six containers; `test_doc_container_forms` covers `&Vec<TensorAny>` and `&Vec<&TensorAny>` |
| L1, L2 | `creation.rs:2937-2938`, `:3240-3241`; `to_contig.rs` 11 titles | present |
| L3 | `reshape.rs:382-406`; `test_reshape.rs::test_doc_with_args_order` | outputs recomputed: `[[0 1],[2 3],[4 5]]` and `[[0 4],[3 2],[1 5]]` |
| L4 | `into_compatible_shape.rs:150`, `:152` visible | plus a ColMajor example (`:157-174`); layout derived by hand: strides `[1, 4, 32]`, `[24, 9]` compatible and `[4, 54]` not under ColMajor, neither under RowMajor; asserted in `test_doc_col_major` |
| L5, L6 | `ext_linalg/vecdot.rs:82-122`, `ext_linalg/cross.rs:85-134`; `asarray.rs:32`, `linalg/cross.rs:24` | own per-mode examples, values equal to the base pages; verbatim template sentence |
| L7, L8, L9, L12 | `to_contig.rs:138-140`; `astype.rs:56-66`; `creation.rs:45`; `matmul.rs:105-107` | present |
| L10, L11, nits | blank lines and duplicate basic calls removed in `creation.rs`, `creation_from_tensor.rs`; `println!` prefixes removed in `to_contig.rs`, `to_layout.rs`; `to_layout.rs:88`; both tensordot notices scoped | present (one pre-existing fence without blank line remains at `reshape.rs:992`) |
| L13 | `test_roll.rs::test_doc_order_row_major`, `::test_doc_flattened_shape_preserved`; `test_repeat.rs::test_doc_order_row_major` | outputs recomputed |
| L14 / Kimi M5 | `rstsr-agents` `00492a46` adds policy (c); 13 pages carry the canonical sentence verbatim (`creation.rs:2911`, `:3214`; `creation_from_tensor.rs:34`, `:222`, `:661`, `:932`, `:1078`, `:1224`; `linalg/tensordot.rs:73`, `linalg/outer.rs:17`, `ext_linalg/tensordot.rs:30`, `ext_linalg/outer.rs:32`, `manipulation/tile.rs:91`) | each is the last prose line before the first `#` section (tensordot: before the Efficiency Notice div); every one states the layout in Returns; semantics re-checked (`diag` uses explicit axes `(0, 1)`; `tril`/`triu` split at `-2`) |
| Kimi M2, M4 | `ext_linalg/vecdot.rs:54-60`, `ext_linalg/tensordot.rs:51-58`; `asarray.rs:322-341` | local `Overloads:` bullets match the `AxesPairIndex` conversions; accordance differences accurate |
| Kimi M3 | new ColMajor examples: `reshape.rs:671-710` (`change_shape`), `:819-847` (`into_shape`), `matmul.rs:227-245` (`matmul_from`), `:426-441` (`matmul_with_output`), `creation.rs:2260-2274` (`uninit`), `ext_*`, `into_compatible_shape` | `change_shape` values derived (`[[0 3],[1 4],[2 5]]`, `Ff` stride `[1, 3]`); matmul values recomputed from the F-layout operands: `a @ b = [[42 114],[48 136],[54 158]]`, doubled for `matmul_from`; all have `doc_draft` twins |
| Kimi N1-N6 | CSV header; `uninit` ColMajor block on its page; five `//!` headers; O3 tables removed from `hstack`, `vstack`, `atleast_*` with all forms kept in Returns; `ext_cross` shared-axis sentence; Netlib BLAS link | present; no accepted form lost |

### 8.2 New observations in this round (no blocker)

- **Low (wording vs example)** `linalg/matmul.rs:227-228`: "On a column-major
  device the same call writes the same values" - the ColMajor example is not
  the same call (other operands `[3, 4] @ [4, 2]` built with `linspace`, a
  zero `c`, `beta = 0.0`) and shows other values than the RowMajor example
  above it (`[[21.5 27.5],[57.5 81.5]]`). `:426-427` has the same "the same
  call" problem and states "`c` keeps its column-major layout" without
  printing it. Fix: build the ColMajor examples from the same
  `tensor_from_nested!` operands and `alpha` / `beta` as the RowMajor ones
  (the values are then identical, and `matmul_from` can print `Ff`, stride
  `[1, 2]`), and update `test_matmul_doc.rs:161-206`.
- **Low (readability)** `reshape.rs:834-836` (`into_shape`): the second fence
  follows the first with no lead-in, and the ColMajor device is only in
  hidden lines, so the visible block looks like the first one with another
  output. Add the sentence used at `:706-707`.
- **Low (optional consistency)** `astype.rs:68` keeps the (a) one-liner
  although Returns (`:80-82`) says a new tensor is allocated for another
  dtype; under the amended policy it is a (c) case like `tile`. Policy still
  allows (a); not required.
- **Nit** tracker rows for `hstack`, `vstack`, `atleast_1d/2d/3d` say
  "pattern O1" while the forms now live in Returns (O0: "Parameters and
  Returns suffice").
- `creation.rs:45` `arange`: "as `start + i * step` ... same convention as
  NumPy" - floats use NumPy's `delta` fill, equal up to rounding; acceptable.

### 8.3 Verdict of the delta re-review

All Medium and Low items of §4 and Kimi's M1-M5 / N1-N6 are fixed as claimed;
no regression found in the delta. **No Critical, Major or Medium blocker.**
Still required before commit: `git add
rstsr-core/tests/doc_draft/creation/test_asarray.rs` (untracked, referenced by
`creation/mod.rs`). The two `matmul_from` / `matmul_with_output` lead-ins are
the only wording worth a one-line correction before the commit.

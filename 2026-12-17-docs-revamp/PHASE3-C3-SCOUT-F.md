# Phase 3 C3 scout F report: final core documentation coverage audit

**Scope.** `rstsr-core` only: (1) C3 row audit, (2) missing rows, (3) module-floor
audit, (4) C3 `doc_draft` inventory, (5) tracker hygiene. Read-only audit: no
file inside `/home/a/rstsr_pack/rstsr` was edited, and no cargo build/test was
run (all findings are static).

**Snapshot.** Branch `261217/docs-revamp`, HEAD `1f5c49fc`; CSV
`tests/tracking/doc_coverage.csv` has 93 lines and was **not modified** in the
working tree (mtime `06:17:37`). C3 doc-code workers were editing concurrently:
the live snapshot below is the working tree at **2026-12-19 06:46:30 +0800**.
Files modified since HEAD at that time (C3 scope): `src/operators/sorting.rs`,
`src/tensor/{diff,map_elementwise,nonzero,searching,set,sorting}.rs`,
`tests/doc_draft/sorting/test_argsort.rs`, `tests/doc_draft/sorting/test_sort.rs`,
`tests/doc_draft/utility/test_map_doc.rs`. Still HEAD-identical: `src/tensor/reduction.rs`,
`src/tensor/operators/op_{clip,where,tri}.rs`, `src/tensor/operators/` (other
files), `tests/tracking/doc_coverage.csv`. Because the tree is moving, line
numbers for modified files are timestamped; re-check after the workers finish.

Paths below are relative to `/home/a/rstsr_pack/rstsr/rstsr-core/` unless noted.
"HEAD" means `git show HEAD:...`; "live" means the working-tree snapshot.

---

## 1. Row audit: the eight `tier=full` rows not owned by P3-C1/P3-C2

The only rows with `tier=full` outside P3-C1/P3-C2 are CSV lines 57-64. All
eight are still `full,done` with pre-Phase-3 batch labels (`6`, `na`, `na`,
`na`, `na`, `na`, `5`, `4`). No row has a `P3-C3` batch. Only row 63 carries an
explicit tier/shape rationale ("documented via module docs per policy §9
(macro-generated surface)"); for row 57 the module-doc treatment of generated
families is described but not recorded as a minimal/`na` exemption.

| CSV line | Module | CSV fields | C3 sub-batch | Verdict at snapshot |
| --- | --- | --- | --- | --- |
| 57 | `tensor/reduction.rs` | full, done, batch 6 | reduction | needs adaptive pass; generated-family exemption not recorded |
| 58 | `tensor/sorting.rs` | full, done, batch na | sorting-searching-set-nonzero-diff | in flight (migrated live at 06:45); CSV update + verify |
| 59 | `tensor/searching.rs` | full, done, batch na | same | in flight (migrated live at 06:45); CSV update + verify |
| 60 | `tensor/diff.rs` | full, done, batch na | same | in flight (migrated live at 06:45); CSV update + verify |
| 61 | `tensor/set.rs` | full, done, batch na | same | in flight (migrated live 06:46); Panics/per-order gaps + CSV |
| 62 | `tensor/nonzero.rs` | full, done, batch na | same | in flight (migrated live at 06:40); CSV update + verify |
| 63 | `tensor/operators/` | full, done, batch 5 | operators | hand-written anchors need adaptive pass; §9 rationale explicit for generated surface |
| 64 | `tensor/map_elementwise.rs` | full, done, batch 4 | map_elementwise | in flight (migrated live at 06:45); CSV update + verify |

### Row 57: `tensor/reduction.rs` (CSV line 57)

- **CSV notes (verbatim):** `module docs carry family table + order notice +
  examples; allclose anchor full; twins extended (argmax/allclose/count_nonzero);
  Overload Lists on allclose/cumulative_sum/cumulative_prod/var_with_args/std_with_args;
  module order notice fixed`
- **C3 sub-batch:** reduction.
- **Baseline (HEAD, unchanged live at 06:46):** module `//!` docs `1-155` carry
  the family table (`3-8`), a `Row/Column Major Notice` warning div (`65-73`),
  an explanation that output memory arrangement follows the input's axis
  arrangement (`75-85`; "C-contiguous under RowMajor, F-contiguous under
  ColMajor"), and examples (`86-155`).
  - Macro-generated families: `trait_reduction!` (`580`), invocations
    (`764-778`), `trait_reduction_dtype!` (`835`), `trait_reduction_arg!`
    (`2069`); generated functions/methods have **no per-item docstrings** and
    are covered only by the module docs.
  - Hand-written full anchors: `var_with_args` (`1092`), `std_with_args`
    (`1226`), `reduce_all` (`1397`), `cumulative_sum` (`1737`),
    `cumulative_prod` (`1903`), `allclose` (`2510`). All carry the order
    one-liner `(a)` at `988`, `1126`, `1313`, `1605`, `1772`, `2410`.
  - Duplicated enumerations: each of the five overloaded anchors has both
    parameter-level `Overloads:` bullets and a full `# Overload List`:
    `995`+`1021` (var_with_args), `1133`+`1159` (std_with_args),
    `1611`+`1655` (cumulative_sum), `1778`+`1822` (cumulative_prod),
    `2418`+`2442` (allclose). Examples in the Overload Lists duplicate the
    earlier `# Examples` blocks.
  - Undocumented public items inside the row: methods `var_with_args_f`
    (`1243`), `var_with_args` (`1250`), `std_with_args_f` (`1264`),
    `std_with_args` (`1271`), and the eight cumulative methods
    (`1999-2058`); trait `TensorSumBoolAPI` (`2271`, re-exported at
    `src/prelude.rs:45` and exported from the facade); macro `allclose!`
    (`src/tensor/reduction.rs:2524-2525`, re-exported at
    `src/prelude.rs:232`).
  - `# Device support` is absent from all anchors and from the module `//!`.
  - `# Panics` is present on the hand-written anchors (`1067`, `1201`, `1377`,
    `1710`, `1876`, `2485`).
- **Verdict:** **needs an adaptive pass.** No minimal/`na` rationale exists.
  Specifically:
  1. Consolidate the five duplicated overload presentations (keep one canonical
     form; preserve behavior-relevant examples, e.g. the allclose argument
     examples at `2442-2478`).
  2. Resolve the order-class inconsistency: the module prose says newly
     allocated outputs keep the input's arrangement (which differs between the
     two device orders when the same logical tensor is created under each), but
     `var_with_args`, `std_with_args`, `cumulative_sum`, `cumulative_prod`
     return newly allocated tensors and carry `(a)`. `allclose` (bool) and
     `reduce_all` (scalar) are safely `(a)`. Decide between `(c)` and a
     layout-qualified notice after checking the kernels; do not use the plain
     `(c)` sentence if output layout follows the input layout rather than the
     device default order.
  3. Either document the hand-written methods, `TensorSumBoolAPI`, and
     `allclose!`, or record why they stay minimal; in particular the two
     `var_with_args`/`std_with_args` method pairs and eight cumulative methods
     are zero-doc today.
  4. Decide and record the generated-family treatment explicitly: either keep
     module docs and rewrite the row as an explicit minimal/`na`-style
     rationale ("generated families documented at module level per §1.3/§9"),
     or add per-anchor docs. If kept, add `# Device support`/accordance at
     module level as appropriate.
- **CSV update needed:** batch `6` to `P3-C3`; notes must mention the unraveled
  arg families added by `bc55b5b4` (not in the row note), module docs, and the
  method/trait/macro gaps. Row 77 (`tensor/reduction.rs#mod`) says only `//!
  added (same file as reduction row above)` and is stale.

### Row 58: `tensor/sorting.rs` (CSV line 58)

- **CSV notes:** `sort/argsort/sort_custom/argsort_custom full + Overload List
  (SortArgs); sort_custom/argsort_custom Parameters fix + order notices; twins
  in doc_draft/sorting`
- **C3 sub-batch:** sorting-searching-set-nonzero-diff.
- **Baseline (HEAD):** anchors `argsort` `163`, `sort` `357`, `sort_custom`
  `517`, `argsort_custom` `629`; `(a)` at `59`, `243`, `433`, `562`; duplicated
  parameter forms plus `# Overload List` at `97`, `290`, `472`, `592`; no
  `# Device support`.
- **Live at 06:45:** anchors `argsort` `155`, `sort` `346`, `sort_custom` `499`,
  `argsort_custom` `611`. All four now use `(c)` (`62`, `235`, `422`, `544`),
  parameter-level `Overloads:` for the args-accepting anchors (`70`, `243`),
  `# Device support` (`84`, `257`, `437`, `559`), `# Notes of API accordance`
  with the NumPy `kind` deviation, `# Panics`, and no `# Overload List`.
  `sort_custom`/`argsort_custom` defer accepted `SortArgs` forms to
  `sort`/`argsort`; `src/operators/sorting.rs:9-13` (live) adds the same
  cross-reference on `SortArgs`. `tests/doc_draft/sorting/test_{sort,argsort}.rs`
  gained `test_doc_nan` tests at `test_sort.rs:57` and `test_argsort.rs:45`.
- **Verdict:** **was an adaptive pass at HEAD; migration is in flight and, at
  snapshot, structurally matches the adaptive exemplars.** Remaining: update
  CSV row 58 (batch `na` to `P3-C3`; drop "Overload List", record `(c)` +
  `Overloads:` + Device support + NaN twins); verify the migrated docs/tests
  after the worker finishes. `doc_sort`/`doc_argsort` still label sections
  `# Overload List` in comments (`test_sort.rs`, `test_argsort.rs`); cosmetic.

### Row 59: `tensor/searching.rs` (CSV line 59)

- **CSV notes:** `searchsorted full + Overload List (SearchSortedArgs); twin
  doc_searchsorted`
- **C3 sub-batch:** sorting-searching-set-nonzero-diff.
- **Baseline (HEAD):** anchor `searchsorted` `241`; custom sections
  `# Ordering and sortedness` (`65`), `# Sorter` (`88`), `# Validation and
  device behavior` (`101`) before `# Parameters`; `# Overload List` (`176`);
  hybrid order wording; no `# Device support`.
- **Live at 06:45:** anchor `searchsorted` `180`; `(c)` at `65`; Sections:
  Parameters (`67`), parameter-level `Overloads:` (`76`), Returns (`86`),
  Device support (`93`), Examples (`101`, three blocks including `"left"`/
  `"right"` and a sorter example), Notes of API accordance (`146`, including
  `Deviation from NumPy` at `151`), Panics (`155`), See also (`162`). The three
  old custom sections were removed/folded into Parameters/Notes; no `# Overload
  List`. `tests/doc_draft/sorting/test_searchsorted.rs` is unchanged and still
  covers the displayed examples (static check of example values; not run).
- **Verdict:** **was an adaptive pass at HEAD; in-flight migration observed.**
  Remaining: update CSV row 59 (batch `na` to `P3-C3`; note no Overload List;
  `(c)`; Device support; order/sorter/validation now in Parameters/Notes) and
  verify after worker completion that no sorter-validation content was lost.

### Row 60: `tensor/diff.rs` (CSV line 60)

- **CSV notes:** `diff full + Overload List (axis); twin doc_diff
  (doc_draft/manipulation)`
- **C3 sub-batch:** sorting-searching-set-nonzero-diff.
- **Baseline (HEAD):** anchor `diff` `231`; `(a)` at `139`; `# Overload List`
  `178`; duplicated axis forms in Parameters and Overload List; no
  `# Device support`.
- **Live at 06:42-06:45:** anchor `diff` `236`; `(c)` at `143`; Parameters
  (`145`), `Overloads:` (`151`), Device support (`167`), Examples (`172`, with
  a prepend example and `n = 0` clarification), Notes (`211`), Panics (`217`),
  See also (`223`); no `# Overload List`. `tests/doc_draft/manipulation/test_diff.rs`
  already contains the prepend example (`29-38`) and second-order append
  (`56-58`).
- **Verdict:** **was an adaptive pass at HEAD; in-flight migration observed.**
  Remaining: update CSV row 60 (batch `na` to `P3-C3`; `(c)`; Device support;
  prepend/n=0 notes) and verify.

### Row 61: `tensor/set.rs` (CSV line 61)

- **CSV notes:** `unique_values/counts/inverse/all + isin full (audit-only, no
  overload); isin # Panics added; twins in doc_draft/sorting`
- **C3 sub-batch:** sorting-searching-set-nonzero-diff.
- **HEAD state (as observed before the set worker started):** anchors
  `unique_values` `384`, `unique_counts` `532`, `unique_inverse` `684`,
  `unique_all` `871`, `isin` `1184`; custom warning-div prose in all four
  `unique_*` anchors (`259`, `464`, `619`, `796`) rather than the verbatim
  template; `# Shapes, dtypes and backends` (`271`) and `# Costs and
  synchronization` (`285`) before `# Parameters` (`306`) on `unique_values`;
  `# Fields and layout` (`765`) and `# Ordering and backends` (`780`) on
  `unique_all`; no `# Panics` on any `unique_*` anchor; per-order example only
  on `unique_values` (`## Difference...` `326`); no `# Device support` on
  `unique_counts`/`unique_inverse`/`unique_all`; `isin` already had `(a)` at
  `959`, `# Panics` `1157`, and deep-dive sections after Examples (`1004`,
  `1031`, `1050`, `1067`, `1107`).
- **Live at 06:46:28 (worker mid-flight):** anchors `unique_values` `369`,
  `unique_counts` `516`, `unique_inverse` `667`, `unique_all` `833`, `isin`
  `1146`. All four `unique_*` anchors now have the verbatim warning div
  (`259`, `442`, `596`, `749`), order explanation plus `order_semantics` link,
  and `# Device support` (`279`, `462`, `616`, `771`); the old pre-Parameters
  deep-dive sections on `unique_all` are gone. **Open at snapshot:** no
  `# Panics` on any of the four `unique_*` anchors (only `isin` has it at
  `1119`), and only `unique_values` has a per-order example
  (`set_default_order(ColMajor)` at `328`); `unique_counts`/`unique_inverse`/
  `unique_all` still show only the RowMajor example (`469`/`623`/`780`). The
  `unique_*` anchors call `_f(...).rstsr_unwrap()` and have fallible `_f`
  counterparts (`220`, `416`, `563`, `715`), so `# Panics` is expected; their
  order effect is real (`±0`, NaN tail, complex order, inverse slots, counts
  alignment), so §4(b) requires one example per order.
- **Verdict:** **in-flight adaptive migration.** Remaining: add `# Panics` to
  the four `unique_*` anchors, add per-order examples to `unique_counts`/
  `unique_inverse`/`unique_all` (and matching `doc_draft` ColMajor coverage),
  review warning/order wording and the `# Device support` text after the worker
  finishes, and update CSV row 61 (batch `na` to `P3-C3`; replace "audit-only"
  with the actual adaptive changes). `isin` needs no structural change beyond
  a consistency check (device-support info lives in its deep dives).
- **Note:** `set.rs` changed three times during this audit (`06:46:06`,
  `06:46:14`, `06:46:28`); re-audit before recording done.

### Row 62: `tensor/nonzero.rs` (CSV line 62)

- **CSV notes:** `nonzero full (audit-only, no overload); twin doc_nonzero`
- **C3 sub-batch:** sorting-searching-set-nonzero-diff.
- **Baseline (HEAD):** anchor `nonzero` `147`; custom warning-div prose
  (warning div lines `53-63`, not the verbatim template); no `# Device support`;
  no per-order example (only RowMajor); order-dependent coordinates.
- **Live at 06:40:** anchor `nonzero` `153`; verbatim warning div (`57-61`),
  order explanation and `order_semantics` link (`63-67`), Parameters (`69`),
  Device support (`78`), Examples (`83`) with `## Difference between RowMajor
  and ColMajor` (`99`, ColMajor block inside); Notes (`125`), Panics (`131`),
  See also (`137`). `tests/doc_draft/sorting/test_nonzero.rs` already exercises
  both orders.
- **Verdict:** **was an adaptive pass at HEAD; migration observed in flight and
  structurally complete at snapshot.** Remaining: update CSV row 62 (batch `na`
  to `P3-C3`; describe verbatim warning, `(b)`, per-order example, Device
  support; replace "audit-only") and verify.

### Row 63: `tensor/operators/` (CSV line 63)

- **CSV notes:** `documented via module docs per policy §9 (macro-generated
  surface); % -as-matmul warning; op_* module floors; twins extended`
- **C3 sub-batch:** operators.
- **Baseline = live at 06:46** for `op_*` files (`op_clip.rs` mtime Oct 14,
  `op_where.rs` Oct 14, `op_tri.rs` Nov 18; untouched). The only related live
  edit is `src/operators/sorting.rs:9-13` (SortArgs cross-reference, unrelated
  to docs under this row).
  - **Generated families (explicit §9 rationale):** module docs cover
    `op_binary_arithmetic`, `op_binary_assign`, `op_binary_common`,
    `op_unary_common`, `op_ternary_*`, etc. (`/%`-as-matmul warning is in
    `op_binary_assign.rs:12-24`). Their generated traits are excluded from
    per-item docs under §1.3; the row's explicit rationale is valid for this
    surface. `_with_output`/generated functions have no per-item docs and rely
    on module docs; `op_with_func.rs` is dev-only.
  - **Hand-written anchors (not macro-generated, so the §9 rationale does not
    cover them):**
    - `clip`: anchor `src/tensor/operators/op_clip.rs:463` (`clip_f`: `473`);
      `(b)` warning div `338-342` + `order_semantics` link `344`; Parameters
      `349`; **no `Overloads:` in Parameters**; `# Overload List` `391` with
      two duplicate examples and form bullets; no ColMajor example (none in
      the file); no `# Device support`; types documented (`ClipSide` `11`,
      `ClipSideArg` `31`, `ClipScalar` `79`, `ClipArgs` `147`,
      `TensorClipAPI` `166`).
    - `r#where`: anchor `src/tensor/operators/op_where.rs:385` (`where_f`:
      `396`); `(b)` warning `224-228` + `order_semantics` `230`; Parameters
      `235` with `Overloads:` at `241` and `246`, **plus** `# Overload List`
      `281`; `# Elaborated examples` `313` (has a ColMajor example at `333`);
      Notes `344`; Panics `359`; no `# Device support`; `TensorWhereAPI`
      documented (`47`).
    - `tri`: four full anchors `pack_tri` (`op_tri.rs:209`),
      `pack_tri_with_output` (`376`), `unpack_tri` (`595`),
      `unpack_tri_with_output` (`776`), plus `_f` variants; all have `(b)`
      warning divs and `order_semantics` links (`133`, `320`, `519`, `716`),
      Parameters/Returns/Examples/Panics/See also, and no Overload Lists.
      Only `pack_tri` has a ColMajor example (`183`); the other three have only
      RowMajor examples. No `# Device support`; `pack_tril`/`pack_triu`/
      `unpack_tril`/`unpack_triu` are documented variants (3 doc lines).
- **Verdict:** **partial: the generated macro surface already has an explicit
  §9/module-doc rationale; the hand-written `clip`/`where`/`tri` anchors need an
  adaptive pass.** Required:
  1. `clip`: move the call-form information into Parameters (`Overloads:`) or
     keep a single canonical presentation, remove/repurpose the Overload List,
     keep the unique behavior examples, add a ColMajor example (broadcast is
     order-dependent), add `# Device support`.
  2. `where`: remove the duplicated Overload List (or the Parameters
     `Overloads:`), keep the elaborated examples and ColMajor coverage, add
     `# Device support`.
  3. `tri`: add per-order examples to `pack_tri_with_output`, `unpack_tri`,
     `unpack_tri_with_output` (or an explicit per-mode statement plus example
     in one and see-also from the others, if policy permits), add `# Device
     support` where known; `pack_tri` itself is close to compliant.
  4. Update CSV row 63: batch `5` to `P3-C3`; separate "macro-generated surface
     documented at module level" from "hand-written `clip`/`where`/`tri`
     anchors"; "op_* module floors" held for the `src/tensor/operators/op_*.rs`
     files, but `src/operators/ops/*` children lack headers (section 3).
  5. Consider explicit per-file rows for `op_clip.rs`, `op_where.rs`,
     `op_tri.rs` so these adaptive fixes are tracked (section 2).

### Row 64: `tensor/map_elementwise.rs` (CSV line 64)

- **CSV notes:** `map anchor full; mapv/mapi minimal-plus; mapb/mapvi/mapvb
  and *_fnmut minimal with see-alsos`
- **C3 sub-batch:** map_elementwise.
- **Baseline (HEAD):** `map` at `365` was the only full anchor (order `(a)` at
  `323`; Parameters `325`, Examples `333`, Panics `347`, See also `353`);
  `mapv` (`404`), `mapi` (`458`) were "minimal-plus" (20 doc lines); `mapb`
  (`550`, 7 lines) and `mapvi` (`483`), `mapvb` (`590`) were minimal; and
  **four public methods had zero doc lines**: `mapb_fnmut_f` (`171`),
  `mapvb_fnmut_f` (`237`), `mapb_f` (`502`), `mapvb_f` (`566`). Thus the row
  note's "mapb/mapvi/mapvb and `*_fnmut` minimal with see-alsos" was inaccurate
  at HEAD.
- **Live at 06:45:** `map` (`388`, 75 doc lines), `mapi` (`503`, 54),
  `mapb` (`690`, 98) are now full anchors; every public method/function has a
  docstring (static doc-line scan: none zero). `map` and `mapi` use `(a)` at
  `320` and `454`; `mapb` uses `(b)` with warning div at `600`, explanatory
  prose and `order_semantics` link (`603-610`), Device support (`626`), and a
  `## Difference between RowMajor and ColMajor` example (`655`, ColMajor at
  `673`). `map`/`mapi`/`mapb` have Device support (`334`, `465`, `626`),
  Panics (`369`, `472`, `632`), and See also. `tests/doc_draft/utility/test_map_doc.rs`
  live additions: `doc_map::test_doc_dtype` (`55`), new module `doc_mapb` (`71`,
  `test_doc_orders` at `76`) covering RowMajor/ColMajor broadcast and the
  ColMajor error; `doc_map` now asserts the displayed outputs (existing lines
  `25-51`, `63-66`, `86-127`).
- **Verdict:** **was an adaptive pass at HEAD; in-flight migration observed and,
  at snapshot, structurally adaptive.** Remaining: update CSV row 64 (batch `4`
  to `P3-C3`; list `map`/`mapi`/`mapb` anchors, Device support/order classes,
  the `doc_mapb` twin, and the method docs) and verify. Note the row is
  currently the only row missing the `map` split into three anchors; row notes
  must not repeat the old "mapv/mapi minimal-plus" wording.

**Sub-batch summary:** reduction = row 57 (needs pass); sorting-searching-set-
nonzero-diff = rows 58-62 (58/59/60/62 in flight, 61 in flight with two
convention gaps); operators = row 63 (hand-written anchors need pass; generated
surface rationale explicit); map_elementwise = row 64 (in flight, structurally
adaptive). "Other" C3 work = missing rows and module floors below.

---

## 2. Missing rows

**Method.** I extracted all 180 public modules reachable from the crate root
(including inline `pub mod`s and feature-gated ones), cross-checked every
`pub use` in `src/prelude.rs`, `src/prelude_dev.rs`, `src/tensor/mod.rs`,
`src/tensor/*/mod.rs`, `src/operators/mod.rs` and `src/lib.rs` against the 93
CSV rows, and scanned source for public free functions/types. Of the 180
modules, 31 have no exact CSV row. Of those, 10 are docs/re-export/parent
modules already covered indirectly (3 `src/docs/*.md` rows, 5 `exports`
modules, `operators/mod.rs`, and `prelude` groups), and 12 are dev/device trait
modules excluded below.

### 2.1 User-facing items whose defining module has no CSV row at all

1. **`operators/sorting.rs`** (untracked; module header `//!` at line 1).
   - Items: `SortArgs` `src/operators/sorting.rs:15`; device traits
     `OpSortAPI` `108`, `OpArgSortAPI` `141`, `OpSortCustomAPI` `166`.
   - Export: `SortArgs` is in `prelude_structs` at `src/prelude.rs:76`
     (hence the `rstsr` prelude / `rt` surface); traits via `prelude_dev` and
     `operators::exports`.
   - Current docs: `SortArgs` has struct + field docs (`8-27`); traits have
     minimal docs; module `//!` present. It is referenced by the C3
     `tensor/sorting.rs` row but has no row of its own.
   - Proposed row:
     `operators/sorting.rs,sorting,minimal,done,P3-C3,"module //! + SortArgs
     docs (prelude_structs export); OpSortAPI/OpArgSortAPI/OpSortCustomAPI
     minimal trait docs; call-form contract owned by sort/argsort"`.
2. **`operators/searching.rs`** (untracked; module header `//!` line 1).
   - Items: `SearchSide` `src/operators/searching.rs:18`,
     `SearchSortedArgs` `48`; traits `OpSearchSortedAPI` `285`,
     `OpNonzeroAPI` `308`.
   - Export: `SearchSide` and `SearchSortedArgs` at `src/prelude.rs:75`.
   - Current docs: both types have full struct/field docs (`7-27`, `38-59`
     incl. sorter validation contract); traits minimal.
   - Proposed row:
     `operators/searching.rs,sorting,minimal,done,P3-C3,"module //! +
     SearchSide/SearchSortedArgs docs (prelude_structs exports); sorter
     contract and side semantics owned here; Op* traits minimal"`.
3. **`src/lib.rs` `DeviceCpu` type alias** (no row for `lib.rs`).
   - Items: `pub type DeviceCpu = device_faer::device::DeviceFaer;` at
     `src/lib.rs:46` (under `#[cfg(feature = "faer_as_default")]`, line 45)
     and `pub type DeviceCpu = device_cpu_serial::DeviceCpuSerial;` at
     `src/lib.rs:49` (under `#[cfg(not(feature = "faer_as_default"))]`, line 48).
     Neither has a docstring.
   - Export: `src/prelude.rs:57` (`prelude_structs`), so it is the default
     device type in every user example.
   - Related untracked item docs: `DeviceCpuSerial` `src/device_cpu_serial/device.rs:6`,
     `DeviceFaer` `src/device_faer/device.rs:6`, `DeviceRayonAPI`
     `src/feature_rayon/device.rs:6` have no type/trait docstring; their
     directory rows (CSV 87-89) exist and are marked `internals,minimal`, so
     this is a type-floor gap rather than a missing full-tier row.
   - Proposed row:
     `lib.rs,types,minimal,todo,P3-C3,"DeviceCpu alias docs for both
     faer_as_default cfgs (lib.rs:45-49); prelude_structs export; point to
     DeviceCpuSerial/DeviceFaer; add one-line type docs to those and
     DeviceRayonAPI under the existing device rows"`.
4. **`operators/mod.rs`** (parent module, no row; `//! Operations on tensors.`
   at line 1). Not a user-facing item, but every other module level has a
   module row (`tensor/operators/mod.rs` row 80, `operators/ops/mod.rs` row
   81). Proposed row:
   `operators/mod.rs,modules,na,done,P3-C3,"//! present; add one-line module
   row for operators root; exports header tracked with module-floor row"`.

### 2.2 User-facing items inside tracked modules but absent from the row note

These are not strictly rowless (the defining file has a row), but neither the
row nor the note accounts for them; add notes or `#macro`/`#item` rows as
appropriate.

5. **`allclose!` macro** (`src/tensor/reduction.rs:2524-2525`; `#[macro_export]`
   at 2524, `macro_rules! allclose` at 2525) has **no doc comment at all**.
   - Export: `src/prelude.rs:232` (`rstsr_macros`), so `rt::allclose!` and
     `rstsr::allclose!` are public.
   - Referenced from `allclose` docs (`2483`, `2509`), but its own rustdoc page
     is empty and there is no `doc_draft` test using `allclose!`.
   - Proposed row:
     `tensor/reduction.rs#macro,reduction,minimal,todo,P3-C3,"allclose! macro:
     two- and three-argument forms, forwards to allclose; prelude_macros
     export; link anchor"` (or extend row 57 notes).
6. **`tensor_from_nested!` macro** (`src/tensor/creation.rs:3571-3572`;
   `#[macro_export]` at 3571).
   - Export: `src/prelude.rs:232` (`rstsr_macros`).
   - Docs exist at `3509-3569` (`# Examples`, `# Notes on usage`, `# See also`),
     including the row-major-only note at `3556-3557` and the 6-dimension limit
     / 7+ `compile_error!` at `3574`; there is no `# Panics` and the macro is
     not mentioned in row 51 (`tensor/creation.rs,...P3-C1`). The Debug-output
     examples (`3529-3540`, `3549-3551`) have no `doc_draft` twin; they are
     ordinary doctests only.
   - Proposed row (or note on row 51):
     `tensor/creation.rs#macro,creation,full,done,P3-C3,"tensor_from_nested!
     docs (macro at 3571): row-major-only note; 6-dim limit; reject 7+;
     prelude_macros export; evaluate Debug examples against doc_draft rule"`.
7. **`tensorbase.rs` public methods** (`src/tensorbase.rs`; row 75 says
   `types,na,done,0` "type floor done"). 26 public methods have **zero doc
   lines**: `storage` `120`, `storage_mut` `125`, `layout` `129`, `shape` `134`,
   `stride` `139`, `offset` `144`, `ndim` `149`, `size` `154`, `into_data` `159`,
   `into_raw_parts` `164`, `c_contig` `169`, `f_contig` `174`, `c_prefer` `179`,
   `f_prefer` `184`, `new_f` `195`, `new` `206`, `device` `210`, `device_mut`
   `214`, `data` `218`, `data_mut` `222`, `raw` `226`, `raw_mut` `230`,
   `is_owned` `243`, `is_ref` `247` (`TensorCow`), `is_ref` `259` and `is_mut`
   `263` (`TensorReference`). These are the primary user accessors (used in
   ordinary code via `shape()`, `ndim()`, `device()`, `data()`, etc.); the type
   aliases/traits are documented (`14-113`). Row 75's "type floor done" is
   accurate for types only; it should say methods are uncovered or get a
   minimal-method row.
   - Proposed row/update:
     `tensorbase.rs,types,minimal,todo,P3-C3,"minimal docs for TensorBase/
     TensorAny accessors and constructors (storage/layout/shape/stride/
     offset/ndim/size/data/device/new/new_f/into_*); TensorCow/TensorReference
     is_owned/is_ref/is_mut"` (or amend row 75's note with the method scope).
8. **Creation API traits** (`src/tensor/creation.rs`; row 51 says `done`).
   Thirteen `prelude_traits`-exported traits have **no docstrings**:
   `ArangeAPI` `29`, `EmptyAPI` `246`, `EmptyLikeAPI` `493`, `EyeAPI` `697`,
   `FullAPI` `964`, `FullLikeAPI` `1313`, `LinspaceAPI` `1537`, `OnesAPI`
   `1712`, `OnesLikeAPI` `1939`, `ZerosAPI` `2432`, `ZerosLikeAPI` `2667`,
   `TrilAPI` `2892`, `TriuAPI` `3195`; `UninitAPI` `2161` is also undocumented
   (not exported in the user prelude). All 13 are exported in
   `src/prelude.rs:19-22`. (`FromNestedArrayAPI` `3476` is documented.)
   - Proposed row/update:
     `tensor/creation.rs#api-traits,creation,minimal,todo,P3-C3,"trait docs for
     13 prelude_traits API traits (and UninitAPI) backing creation functions;
     row 51 currently covers only functions/types"`.
9. **`TensorSumBoolAPI`** (`src/tensor/reduction.rs:2271`), exported at
   `src/prelude.rs:45`, has no trait doc; covered by row 57. Its methods
   (`sum_all`, `sum`, `sum_axes`, `sum_with_args`, ...) have no docs either.
   Proposed: either extend row 57 notes ("hand-written `TensorSumBoolAPI` trait
   and methods documented or intentionally minimal") or a small row.
10. **Hand-written operator anchors/types** are covered only by directory row
    63: `src/tensor/operators/op_clip.rs` (`ClipSide` `11`, `ClipSideArg` `31`,
    `ClipScalar` `79`, `ClipArgs` `147`, `TensorClipAPI` `166`, `clip` `463`,
    `clip_f` `473`), `op_where.rs` (`TensorWhereAPI` `49`, `r#where` `385`,
    `where_f` `396`), `op_tri.rs` (`pack_tri` `209`, `pack_tri_with_output`
    `376`, `unpack_tri` `595`, `unpack_tri_with_output` `776`, plus 12 `_f`/
    `pack_tril`-style variants). Proposed per-file rows:
    - `tensor/operators/op_clip.rs,operators,full,todo,P3-C3,"clip anchor
      (order (b), no ColMajor example, no Device support, Overload List 391
      duplicates examples; type docs present); clip_f variant"` (or
      `full,done` after the pass),
    - `tensor/operators/op_where.rs,operators,full,todo,P3-C3,"r#where anchor
      ((b); Parameters Overloads 241/246 plus Overload List 281; elaborated
      examples 313 have ColMajor; no Device support); where_f variant"`,
    - `tensor/operators/op_tri.rs,operators,full,todo,P3-C3,"4 full anchors +
      12 variants; pack_tri has ColMajor example 183; other three lack
      per-order examples; no Device support"`.
11. **`DeviceRayonAPI`/`DeviceCpuSerial`/`DeviceFaer` type docs:** see item 3;
    `feature_rayon/device.rs:6`, `device_cpu_serial/device.rs:6`,
    `device_faer/device.rs:6`. Their directory rows exist (87-89) and are
    `internals,minimal`; add one-line docs under those rows if the type floor
    is to cover prelude-exported device types.

### 2.3 Candidates checked and excluded (per policy/prompt)

- **Re-export modules:** `tensor::exports` (`src/tensor/mod.rs:36`),
  `tensor::operators::exports` (`src/tensor/operators/mod.rs:24`),
  `operators::exports` (`src/operators/mod.rs:15`), `storage::exports`
  (`src/storage/mod.rs:8`), the five `prelude::*` inline groups
  (`src/prelude.rs:11,51,82,231,243`), and the header-bearing
  `tensor::{linalg,manipulation,ext_linalg}::exports`. Pure re-exports; no
  item rows. Their missing headers are in section 3.
- **Macro-generated operator traits / generated families:** `Tensor*API` traits
  in `op_binary_common.rs` / `op_unary_common.rs` / `op_binary_arithmetic.rs`,
  etc., generated by `duplicate_item`/`trait_unary!`/`func_binary!`;
  `tensor/operators/` directory row + module docs per §1.3/§9. (Hand-written
  `TensorClipAPI`/`TensorWhereAPI` are documented, see item 10.)
- **Device/operator trait modules** under `src/operators/` other than
  `sorting.rs` and `searching.rs`: `adv_indexing`, `assignment`,
  `combined_trait`, `ext_linalg`, `linalg`, `matmul`, `reduction`, `set`,
  `ops::*` and `exports`; dev surface in `prelude_dev`, not user prelude.
  Section 3 covers their missing module headers; no full-tier rows proposed.
- **Device internals / storage / format:** `src/device_cpu_serial/*`,
  `src/device_faer/*`, `src/feature_rayon/*`, `src/storage/*`,
  `src/format/*`, `src/tensor/operators/op_with_func.rs` (dev-only) are under
  existing `internals,minimal` rows (86-90) or directory row 63; no expansion.
  Type-floor gaps for the prelude-visible device types are noted in 2.1/2.2.
- **Already covered:** `ReduceArgs`/`VarArgs`/`CumulativeArgs` (row 57),
  `ClipArgs`/`ClipSide` (row 63), `Unique*` (row 61), `FromNestedArrayAPI`
  (row 51), `ArrayIndexer`/`ArrayIndexArgs` (P3-C2), etc.

### 2.4 Quick check of untracked public modules (for completeness)

Beyond the user-facing gaps, these public modules have no exact row (all
handled in section 3 or excluded above): `operators/adv_indexing.rs`,
`assignment.rs`, `combined_trait.rs`, `ext_linalg.rs`, `linalg.rs`,
`matmul.rs`, `reduction.rs`, `set.rs`, `ops::op_*`, `exports`; `tensor::exports`,
`tensor::operators::exports`; `tensor::{linalg,manipulation,ext_linalg}::exports`;
`prelude` inline groups; `src/lib.rs` inline `api_specification`,
`array_api_standard`, `order_semantics` (the last three are covered by
`src/docs/*.md` rows 85, 91-92).

---

## 3. Module-floor audit

**Method.** Walked the `pub mod` graph from `src/lib.rs` (180 public modules;
includes inline modules and feature-gated `rayon`/`faer` modules). A module
passes if its first non-attribute line is `//!` or `#![doc = ...]`. Result:
**123 pass, 57 missing**. Every C3 full-tier module has a header:
`tensor/{reduction,sorting,searching,diff,set,nonzero,map_elementwise}.rs`,
`tensor/operators/{mod,op_clip,op_where,op_tri}.rs`,
`operators/{mod,sorting,searching}.rs`, plus `format/mod.rs`, `prelude.rs`,
`tensor/mod.rs`.

### 3.1 Missing by area (57)

**A. Re-export-only / prelude inline modules (9).** These are `pub mod` blocks
containing only `pub use`; no item docs needed, but §1.2 requires a header.
Three sibling `exports` modules (`tensor::linalg::exports`,
`tensor::manipulation::exports`, `tensor::ext_linalg::exports`) already have
headers, so the remaining four are inconsistent.

- `prelude::rstsr_traits` - `src/prelude.rs:11`
- `prelude::rstsr_structs` - `src/prelude.rs:51`
- `prelude::rstsr_funcs` - `src/prelude.rs:82`
- `prelude::rstsr_macros` - `src/prelude.rs:231`
- `prelude::rt` - `src/prelude.rs:243`
- `operators::exports` - `src/operators/mod.rs:15`
- `storage::exports` - `src/storage/mod.rs:8`
- `tensor::exports` - `src/tensor/mod.rs:36`
- `tensor::operators::exports` - `src/tensor/operators/mod.rs:24`

**B. Operator/device trait modules (9).** `operators::ops::op_quaternary_common`
is the only `ops::*` child with a header.

- `operators::combined_trait` - `src/operators/combined_trait.rs:1`
- `operators::linalg` - `src/operators/linalg.rs:1`
- `operators::reduction` - `src/operators/reduction.rs:1`
- `operators::ops::op_binary_arithmetic` - `src/operators/ops/op_binary_arithmetic.rs:1`
- `operators::ops::op_binary_common` - `src/operators/ops/op_binary_common.rs:1`
- `operators::ops::op_ternary_arithmetic` - `src/operators/ops/op_ternary_arithmetic.rs:1`
- `operators::ops::op_ternary_common` - `src/operators/ops/op_ternary_common.rs:1`
- `operators::ops::op_tri` - `src/operators/ops/op_tri.rs:1`
- `operators::ops::op_with_func` - `src/operators/ops/op_with_func.rs:1`

**C. Storage submodules (4).** `storage/mod.rs` itself passes.

- `storage::conversion` - `src/storage/conversion.rs:1`
- `storage::creation` - `src/storage/creation.rs:1`
- `storage::data` - `src/storage/data.rs:1`
- `storage::device` - `src/storage/device.rs:1`

**D. Device / format internals (35).**

- `format::format_tensor` - `src/format/format_tensor.rs:1`
- `feature_rayon::device` - `src/feature_rayon/device.rs:1`
- `device_faer::device` - `src/device_faer/device.rs:1`
- `device_faer::rayon_auto_impl` - `src/device_faer/rayon_auto_impl/mod.rs:1`
- `device_cpu_serial::adv_indexing` - `src/device_cpu_serial/adv_indexing.rs:1`
- `device_cpu_serial::assignment` - `src/device_cpu_serial/assignment.rs:1`
- `device_cpu_serial::conversion` - `src/device_cpu_serial/conversion.rs:1`
- `device_cpu_serial::creation` - `src/device_cpu_serial/creation.rs:1`
- `device_cpu_serial::device` - `src/device_cpu_serial/device.rs:1`
- `device_cpu_serial::linalg` - `src/device_cpu_serial/linalg/mod.rs:1`
- `device_cpu_serial::operators` - `src/device_cpu_serial/operators/mod.rs:1`
- `device_cpu_serial::reduction` - `src/device_cpu_serial/reduction.rs:1`
- `device_cpu_serial::linalg::cross` - `src/device_cpu_serial/linalg/cross.rs:1`
- `device_cpu_serial::linalg::outer` - `src/device_cpu_serial/linalg/outer.rs:1`
- `device_cpu_serial::linalg::tensordot` - `src/device_cpu_serial/linalg/tensordot.rs:1`
- `device_cpu_serial::linalg::vecdot` - `src/device_cpu_serial/linalg/vecdot.rs:1`
- `device_cpu_serial::operators::op_binary_arithmetic` - `src/device_cpu_serial/operators/op_binary_arithmetic.rs:1`
- `device_cpu_serial::operators::op_binary_common` - `src/device_cpu_serial/operators/op_binary_common.rs:1`
- `device_cpu_serial::operators::op_ternary_arithmetic` - `src/device_cpu_serial/operators/op_ternary_arithmetic.rs:1`
- `device_cpu_serial::operators::op_ternary_common` - `src/device_cpu_serial/operators/op_ternary_common.rs:1`
- `device_cpu_serial::operators::op_tri` - `src/device_cpu_serial/operators/op_tri.rs:1`
- `device_faer::rayon_auto_impl::adv_indexing` - `src/device_faer/rayon_auto_impl/adv_indexing.rs:1`
- `device_faer::rayon_auto_impl::assignment` - `src/device_faer/rayon_auto_impl/assignment.rs:1`
- `device_faer::rayon_auto_impl::creation` - `src/device_faer/rayon_auto_impl/creation.rs:1`
- `device_faer::rayon_auto_impl::cross` - `src/device_faer/rayon_auto_impl/cross.rs:1`
- `device_faer::rayon_auto_impl::op_binary_arithmetic` - `src/device_faer/rayon_auto_impl/op_binary_arithmetic.rs:1`
- `device_faer::rayon_auto_impl::op_binary_common` - `src/device_faer/rayon_auto_impl/op_binary_common.rs:1`
- `device_faer::rayon_auto_impl::op_ternary_arithmetic` - `src/device_faer/rayon_auto_impl/op_ternary_arithmetic.rs:1`
- `device_faer::rayon_auto_impl::op_ternary_common` - `src/device_faer/rayon_auto_impl/op_ternary_common.rs:1`
- `device_faer::rayon_auto_impl::op_tri` - `src/device_faer/rayon_auto_impl/op_tri.rs:1`
- `device_faer::rayon_auto_impl::op_with_func` - `src/device_faer/rayon_auto_impl/op_with_func.rs:1`
- `device_faer::rayon_auto_impl::outer` - `src/device_faer/rayon_auto_impl/outer.rs:1`
- `device_faer::rayon_auto_impl::reduction` - `src/device_faer/rayon_auto_impl/reduction.rs:1`
- `device_faer::rayon_auto_impl::tensordot` - `src/device_faer/rayon_auto_impl/tensordot.rs:1`
- `device_faer::rayon_auto_impl::vecdot` - `src/device_faer/rayon_auto_impl/vecdot.rs:1`

### 3.2 Row-note mismatch and proposed follow-up

- CSV rows 86-90 (`storage/`, `device_cpu_serial/`, `device_faer/`,
  `feature_rayon/`, `format/`) say "module `//!` present" / "`//!` added
  (format/mod.rs)"; that is true only for the parent module. Directory floors
  are incomplete (4 storage + 35 device/format submodules above). Row 81
  (`operators/ops/mod.rs`) and row 80 (`tensor/operators/mod.rs`) likewise claim
  module floors/generation-pattern docs while 6 of 7 `operators/ops/*` children
  are headerless. Either update these notes to "parent module header only;
  submodule floor pending" or add a module-floor row for each area.
- **User-facing priority within the 57:** the 9 re-export modules (A) and
  `format::format_tensor` (D), since these are directly in the public/rustdoc
  surface; device-internal modules (D) and operator trait modules (B) are
  minimal/out-of-scope per rows 86-90 and §1.3, but §1.2 still requires one
  `//!` line. `first-line` additions are low-risk; no item expansion needed.
- **Untracked `operators/mod.rs`:** header exists (line 1); propose module row
  as in 2.1 item 4.
- Full OK list (123 modules) can be regenerated with the `pub mod` walk; the
  audit script logic is "walk all `pub mod` declarations, skip private/cfg-
  external, check first non-attribute line for `//!` or `#![doc`".

---

## 4. C3 `doc_draft` inventory

**Wiring.** All C3 test files are declared in their category `mod.rs` and the
category modules are declared in `tests/doc_draft/mod.rs:1-11` (`reduction`: 9,
`sorting`: 10, `manipulation`: 6, `utility`: 11, `operators`: 8). Both entry
binaries include the tree (`tests/entry_row_cpu.rs:5`, `tests/entry_row_faer.rs:5`).
No `test_*.rs` file under the C3 categories is unwired; no C3 category is
missing from `tests/doc_draft/mod.rs`. (`tests/doc_draft/creation` has no
dedicated macro twin; see 4.3.)

**Files and `doc_*` modules (40 modules at HEAD; 41 with live `doc_mapb`).**

| File (category) | `doc_*` modules (line) | Wired at |
| --- | --- | --- |
| `tests/doc_draft/reduction/test_reduction.rs` | `doc_sum` 7, `doc_with_args` 41, `doc_reduce_args` 65, `doc_mean` 86, `doc_min_max` 103, `doc_std_var` 121, `doc_all_any` 143, `doc_count_nonzero` 163, `doc_argmax` 180, `doc_argmax_allclose` 198, `doc_allclose` 233, `doc_var_with_args` 277, `doc_std_with_args` 320, `doc_reduction_order` 347 | `reduction/mod.rs:4` |
| `tests/doc_draft/reduction/test_cumulative.rs` | `doc_cumulative_args` 7, `doc_cumulative_sum` 30, `doc_cumulative_prod` 66 | `reduction/mod.rs:2` |
| `tests/doc_draft/reduction/test_reduce_custom.rs` | `doc_reduce_all` 7 | `reduction/mod.rs:3` |
| `tests/doc_draft/sorting/test_argsort.rs` | `doc_argsort` 9 (live adds `test_doc_nan` at 45) | `sorting/mod.rs:1` |
| `tests/doc_draft/sorting/test_argsort_custom.rs` | `doc_argsort_custom` 9 | `sorting/mod.rs:2` |
| `tests/doc_draft/sorting/test_isin.rs` | `doc_isin` 9 | `sorting/mod.rs:3` |
| `tests/doc_draft/sorting/test_nonzero.rs` | `doc_nonzero` 9 | `sorting/mod.rs:4` |
| `tests/doc_draft/sorting/test_searchsorted.rs` | `doc_searchsorted` 9 | `sorting/mod.rs:5` |
| `tests/doc_draft/sorting/test_sort.rs` | `doc_sort` 9 (live adds `test_doc_nan` at 57) | `sorting/mod.rs:6` |
| `tests/doc_draft/sorting/test_sort_custom.rs` | `doc_sort_custom` 9 | `sorting/mod.rs:7` |
| `tests/doc_draft/sorting/test_unique_all.rs` | `doc_unique_all` 9 | `sorting/mod.rs:8` |
| `tests/doc_draft/sorting/test_unique_counts.rs` | `doc_unique_counts` 9 | `sorting/mod.rs:9` |
| `tests/doc_draft/sorting/test_unique_inverse.rs` | `doc_unique_inverse` 9 | `sorting/mod.rs:10` |
| `tests/doc_draft/sorting/test_unique_values.rs` | `doc_unique_values` 9 | `sorting/mod.rs:11` |
| `tests/doc_draft/manipulation/test_diff.rs` | `doc_diff` 9 | `manipulation/mod.rs:3` |
| `tests/doc_draft/utility/test_map_doc.rs` | `doc_map` 11 (live adds `test_doc_dtype` at 55), **live `doc_mapb` 71** (`test_doc_orders` 76) | `utility/mod.rs:3` |
| `tests/doc_draft/operators/test_operators.rs` | `doc_arithmetic` 7, `doc_comparison` 74, `doc_maximum_minimum` 95, `doc_unary` 116, `doc_assign_forms` 152, `doc_pow` 188, `doc_where` 206, `doc_clip` 276 | `operators/mod.rs:2` |
| `tests/doc_draft/operators/test_tri.rs` | `doc_tri` 13 | `operators/mod.rs:3` |

**Live doc_draft edits at snapshot:** only the three files shown as modified
(`sorting/test_argsort.rs`, `sorting/test_sort.rs`, `utility/test_map_doc.rs`).
All other C3 twins are HEAD-identical. The new tests are additive and
string-assert their printed output (`test_doc_nan` lines 49-62/61-74;
`test_doc_dtype` 55-67; `doc_mapb::test_doc_orders` 76-129, including error
text assertions at 105-107).

### 4.1 `doc_draft` modules targeting items with no per-item source docstring

These are the only C3 `doc_*` modules whose functions/methods are covered by
module-level docs + macro-generated items rather than per-item docstrings:

- **Reduction (10):** `doc_sum`, `doc_with_args`, `doc_mean`, `doc_min_max`,
  `doc_std_var`, `doc_all_any`, `doc_count_nonzero`, `doc_argmax`,
  `doc_argmax_allclose` (argmax part; allclose is documented),
  `doc_reduction_order`. Targets are generated by `trait_reduction!` (`580`,
  invocations `764-778`) and `trait_reduction_arg!` (`2069`); only module docs
  (`1-155`) describe them.
- **Operators (6):** `doc_arithmetic`, `doc_comparison`,
  `doc_maximum_minimum`, `doc_unary`, `doc_assign_forms`, `doc_pow`. Targets
  are macro-generated in `op_binary_arithmetic.rs`, `op_binary_common.rs`,
  `op_unary_common.rs` (`trait_unary!` at `61`), `op_binary_assign.rs`; only
  module `//!` docs describe them.

All other C3 `doc_*` modules target documented items: `doc_reduce_args`
(`ReduceArgs`), `doc_cumulative_args` (`CumulativeArgs`), `doc_cumulative_sum`/
`doc_cumulative_prod`, `doc_var_with_args`/`doc_std_with_args`, `doc_allclose`,
`doc_reduce_all`, `doc_argsort`/`doc_sort`/`doc_argsort_custom`/`doc_sort_custom`/
`doc_searchsorted`/`doc_nonzero`/`doc_isin`/`doc_unique_*`, `doc_diff`,
`doc_map`/`doc_mapb`, `doc_tri`, `doc_where`, `doc_clip`.

### 4.2 Printed output that is not string-asserted in existing twins

Relevant if the writer promotes existing test output into new docstring
examples (every displayed line must be asserted in `doc_draft`):

- `tests/doc_draft/reduction/test_reduction.rs`: `doc_mean` prints
  `mean_axes(0)` at `97` and only asserts `mean_all()` (`99`);
  `doc_min_max` prints `max_axes(1)` at `114` but value-asserts only (`116`);
  `doc_std_var` prints `s`/`v` at `134`/`136`, approximate scalar asserts at
  `138-139`; `doc_all_any` prints any/all at `154`/`157` with value asserts at
  `156`/`159`; `doc_count_nonzero` prints `174` with value assert `176`;
  `doc_argmax` prints `191` with scalar assert `193`;
  `doc_argmax_allclose` prints `argmax` at `211` with scalar assert `213`
  (allclose prints are string-asserted at `250`/`253`).
- `tests/doc_draft/operators/test_operators.rs`: `doc_comparison` prints
  `gt`/`eq` at `86`/`88` with value asserts only (`90-91`);
  `doc_maximum_minimum` prints at `107`/`109` with value asserts only
  (`111-112`); `doc_unary` prints `sin` at `141` and never asserts it (only
  `exp` at `143`, `abs`/`square`/`sign`/`neg` at `133-135`/`148`).
- New/updated examples in the in-flight files are string-asserted:
  `test_sort`/`test_argsort` NaN prints (`test_sort.rs:61-74`,
  `test_argsort.rs:49-62`), `doc_map`/`doc_mapb` (see above), `doc_diff`
  prepend (`test_diff.rs:33-36`), `doc_searchsorted` (existing file; static
  check), `doc_nonzero` (existing file, both orders).

### 4.3 Twin coverage gaps for C3 anchors

- **Reduction:** no twin for `prod`/`prod_with_dtype`, `l2_norm`, `nanargmin`/
  `nanargmax`, `unraveled_argmin`/`unraveled_argmax`, `argmin` (only scalar
  value in `doc_argmax`), `reduce_axes`/`reduce_with_args`, `allclose_all`,
  `all`/`any`/`count_nonzero` with-args forms, `mean_with_dtype`,
  `cumulative_*` `_f` forms, `TensorSumBoolAPI` methods, `allclose!` macro.
- **Sorting/searching/set/nonzero/diff:** free-function forms covered; no
  dedicated twins for method forms or `_f` variants (normal for this campaign);
  set twins are RowMajor-only (if `unique_counts`/`unique_inverse`/`unique_all`
  gain per-order examples, add ColMajor blocks there); `doc_isin` covers
  `isin` only (not `isin_f`).
- **Map:** `doc_map` covers `map`/`mapv`/`mapi`/`mapb`; live `doc_mapb` adds
  per-order mapb. No twins for `mapvi`/`mapvb`, `*_fnmut`, or `_f` variants
  (fine for minimal variants).
- **Operators:** `test_operators` covers one representative from each generated
  family (`add`/`sub`/`mul`/`div`/`rem`? need not enumerate all), `gt`/`eq`,
  `maximum`/`minimum`, `abs`/`square`/`sign`/`exp`/`sin`/`neg`, `add_assign`/
  `mul_assign`/`+=`, `pow`, `where`, `clip`; `test_tri` covers all four full
  tri anchors plus `pack_tril` order shapes. No twins for other unary math,
  `ext_*`, bitwise, comparisons, `_with_output`, or `*_f` forms.
- `tensor_from_nested!` doc examples are only doctests (no doc_draft twin);
  `allclose!` has neither docs nor a test.

---

## 5. Tracker hygiene

### 5.1 C3 rows are pre-Phase-3; all need batch/notes updates

CSV lines 57-64 are unchanged from before the C3 pass (CSV not modified in the
working tree; all 8 rows still have old batches and notes). Specific staleness:

| CSV line | Row | Stale/incorrect claim at snapshot | Should become |
| --- | --- | --- | --- |
| 57 | `tensor/reduction.rs` | "module docs carry family table + order notice + examples; allclose anchor full; twins extended (argmax/allclose/count_nonzero); Overload Lists ...; module order notice fixed" | Keep Overload Lists fact; add unraveled arg families (`bc55b5b4`), module-doc exemption for generated families, missing method/trait/macro docs, order-class decision; batch `P3-C3` |
| 58 | `tensor/sorting.rs` | "full + Overload List (SortArgs); sort_custom/argsort_custom Parameters fix + order notices" | Live: `(c)` + parameter `Overloads:` + Device support; no Overload List; NaN tests; batch `P3-C3` |
| 59 | `tensor/searching.rs` | "full + Overload List (SearchSortedArgs)" | Live: Overload List removed; `(c)` + Overloads + Device support; old custom sections folded; batch `P3-C3` |
| 60 | `tensor/diff.rs` | "full + Overload List (axis)" | Live: Overload List removed; `(c)` + Overloads + Device support; prepend/n=0; batch `P3-C3` |
| 61 | `tensor/set.rs` | "audit-only, no overload; isin # Panics added" | Live: all four `unique_*` migrated to warning/order/Device-support form; state Panics/per-order open items; batch `P3-C3` |
| 62 | `tensor/nonzero.rs` | "audit-only, no overload" | Live: `(b)` verbatim warning + order link + per-order example + Device support; batch `P3-C3` |
| 63 | `tensor/operators/` | "documented via module docs per policy §9 (macro-generated surface); ... op_* module floors; twins extended" | Split generated surface (explicit §9 rationale) from hand-written `clip`/`where`/`tri` anchors; note per-file rows; batch `P3-C3` |
| 64 | `tensor/map_elementwise.rs` | "map anchor full; mapv/mapi minimal-plus; mapb/mapvi/mapvb and *_fnmut minimal with see-alsos" | At HEAD wrong (4 zero-doc methods); live: `map`/`mapi`/`mapb` anchors, `doc_mapb`, all item docs; batch `P3-C3` |

Rows 58-62 batch `na`, row 57 batch `6`, row 63 batch `5`, row 64 batch `4`
should all become `P3-C3` (or `P3-C3` + sub-batch convention if the writer uses
one). Note that source docs for rows 58-62 already include post-HEAD additions
from `bc55b5b4` (unraveled reductions), `d1682374` (stable sort/argsort),
`b2d8e0b0` (searchsorted CUDA), `087eacf3` (isin CUDA), `34914659` (unique CUDA)
and `6e373434` (CUDA backend); the old notes predate those additions.

### 5.2 Module rows needing updates

- CSV 77 (`tensor/reduction.rs#mod`): "//! added (same file as reduction row
  above)" - module docs now carry the family table, order warning/examples
  (`1-155`); update note.
- CSV 75 (`tensorbase.rs`): "type floor done" - public `TensorBase`/`TensorAny`
  methods are undocumented (`120-263`); see 2.2 item 7.
- CSV 80 (`tensor/operators/mod.rs`): "anchors come in batch 5" - update to
  `P3-C3` state and hand-written anchors.
- CSV 81 (`operators/ops/mod.rs`): "generation-pattern doc" - six `ops::*`
  children lack headers (section 3).
- CSV 86-90 (`storage/`, `device_cpu_serial/`, `device_faer/`,
  `feature_rayon/`, `format/`): "module `//!` present" / "`//!` added
  (format/mod.rs)" - parent only; 39 submodule headers missing (4 storage + 35
  device/format).
- CSV 51 (`tensor/creation.rs`): `done` for functions/types; 13 prelude API
  traits and the `tensor_from_nested!` macro are not covered by its note (2.2
  items 6, 8).

### 5.3 Duplicates, dead paths, other tracker observations

- **Duplicate rows:** none exact. Intentional scope pairs: `tensor/reduction.rs`
  (57) + `tensor/reduction.rs#mod` (77); `tensor/operators/` (63) +
  `tensor/operators/mod.rs` (80); `format/mod.rs` (82) + `format/` (90);
  `prelude.rs` (83) / `prelude_dev.rs` (84). No semantic duplicate to remove.
- **Dead module paths:** none. Verified all explicit paths exist, including
  `src/docs/order_semantics.md`, `src/docs/api_specification.md`,
  `src/docs/array_api_standard.md`, `tensor/operators/` (dir), `operators/ops/`,
  `storage/`, `device_cpu_serial/`, `device_faer/`, `feature_rayon/`, `format/`.
  `#mod`/`#macro` labels are conventions, not dead paths.
- **Adjacent tracker (not part of this CSV audit):** C3 docs state NumPy
  deviations inline (e.g. `sorting.rs:124`/`314`, `searching.rs:151`,
  `set.rs:1145`, `diff.rs` prepend, `unique_*`/NaN); `numpy_differences.md`
  already has entries for sort/complex, `kind=`, diff `prepend`/`append`,
  `unique_*`, `where`, `clip`, cumulative scans. I did not find dedicated
  entries for the searchsorted scalar-`x2` deviation (`searching.rs:151`), the
  isin tensor-only-operand deviation (`set.rs:1145`), or a standalone
  `nonzero` order entry (nonzero appears only inside array-indexing sections
  such as lines 475, 530, 723-748). If the writer's inline deviations require
  a `numpy_differences.md` entry under the campaign rules, those need checking.
- **Process note:** C3 workers were still actively editing at snapshot
  (`set.rs` changed at 06:46:06, 06:46:14, 06:46:28; `map_elementwise.rs` and
  `sorting.rs` at 06:45); CSV and reduction/operators files were untouched.
  Re-run the row audit for rows 58-62 and 64 after the workers finish, and
  re-check row 57/63 if their workers land changes while this report is being
  integrated.

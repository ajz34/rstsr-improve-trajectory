# PHASE2-NON-GPU-SEMANTIC-REVIEW

Independent semantic review of the non-GPU Phase 2 package (2A-2D, 2G-2J).

- Reviewer: `phase2-nongpu-glm` (GLM-5.4 independent semantic review), 2026-12-19.
- Target: `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp`, base `3fcb06a4`
  plus the 28 uncommitted files (16 modified, 12 untracked), all under `book/`.
- Mode: read-only on tracked files. No commit, fetch, GPU, or nested writer. The
  evidence run used the already-built listing binaries
  (`cargo test --locked --offline`, tree unchanged: 28 status entries before and
  after).
- Inputs read in full: `PHASE2-TEACHING-GAPS.md`, `ROADMAP.md` 2A-2J and package
  rules, `PHASE2-NON-GPU-NOTES.md`, all seven scout reports (2A, 2BC, 2D, 2G,
  2H, 2I, 2J), the complete diff of the 16 tracked files, the 12 new files, and
  the cited HEAD source.

Path abbreviations: `EN` = `book/docs/`, `ZH` =
`book/i18n/zh-hans/docusaurus-plugin-content-docs/current/`, `L` =
`book/listings/features-default/tests/`, `CORE` = `rstsr-core/src/`. A line
number without a prefix is the same line in the EN and ZH file.

## 1. Verdict

**Commit after one small book-only fix round. No Critical finding.**

- No runtime, API, build, navigation, or hygiene defect. All 124 listing tests
  pass on the current tree, every new anchor is assertion-first, and the
  `// output:` blocks of every new anchor equal the executed stdout.
- One Major and six Medium findings are prose statements in new or in-scope
  text that contradict the source, the package's own listings, or its own page
  05. All are one-to-three-sentence edits in EN and ZH. No new listing is
  needed: the evidence (`device_conv_02/04`, `order_interop_04`,
  `bcast_explicit_01`) is already in the diff.
- **Open item (notes section 6.1):** the package can commit without touching
  `rstsr-core`. Fix `07-device_selection.mdx:87` in this package (it is a book
  path the package already edits). Leave
  `rstsr-core/src/docs/order_semantics.md:59-61` for a separate one-sentence
  rustdoc follow-up; it is pre-existing, untouched, and nothing in the new
  content relies on it. Details in section 4.

Because the plan is a single commit, fix Major M1 and Medium Me1-Me6 before
committing. Low items can go in the same round or a follow-up.

Severity key: **Critical** = false or broken content that must not ship;
**Major** = materially misleading contract statement in new content;
**Medium** = imprecise or internally inconsistent statement, fix in this
commit; **Low** = polish or optional.

## 2. Findings

### Major

**M1. Elementwise result layout is overstated in new prose (2C, 2H).**

- `EN/fundamentals/08-device_order_interoperability.mdx:103` (ZH same line):
  "the result follows the default order of that device value".
- `EN/order-issue.mdx:46` (ZH same line): "the result then follows the default
  order of that device value".
- Softer echoes: `08:18` ("the order used by later creations and results"),
  `08:60` ("new tensors and new results follow the row-major device value ...
  produces a row-major result").

Evidence. An elementwise binary result keeps the axes that are contiguous in
both operands and orders only the remaining axes by the device default order:
`CORE/tensor/operators/op_binary_arithmetic.rs:1592-1596` calls
`get_layout_for_binary_op` (`rstsr-common/src/layout/rearrangement.rs:384-473`,
rule at `:392-395`), and the HEAD rustdoc at
`CORE/tensor/operators/op_binary_arithmetic.rs:202` says so in one sentence.
Page 05 of this package states the correct rule
(`EN/fundamentals/05-arithmetics_and_broadcasting.mdx`, "Result layout of
elementwise operations"), and notes section 4.6 records that the writer chose
that wording "instead of the simpler 'results follow the default order'".
The package's own listing is a counterexample to the simpler wording:
`L/arithmetics_and_broadcasting.rs:417-418` asserts `explicit_col.stride()
== [2, 1]` (C-contiguous) on a `ColMajor` device. The listings behind 08:103
and order-issue:46 happen to satisfy the simpler wording only because no axis
is contiguous in both operands (`L/device_order_interop.rs:332-333`).

Fix (EN, ZH analogously):

1. After `08:23` insert one paragraph and treat it as the definition used on
   the page:
   "Throughout this page, "a result follows the device value" abbreviates two
   rules: creation functions, `stack`, and `concat` lay a new result out in the
   device default order, while an elementwise result keeps the axes that are
   contiguous in both operands and orders only the remaining axes by the device
   default order (see [Result layout of elementwise
   operations](./05-arithmetics_and_broadcasting.mdx#result-layout-of-elementwise-operations))."
   ZH: "本页中“结果遵循设备值”是两条规则的简写：创建函数、`stack` 与
   `concat` 把新结果按设备默认顺序排布；逐元素运算的结果则保留在两个操作数
   中都连续的轴，只把其余的轴按设备默认顺序排列 (见[逐元素运算的结果
   layout](./05-arithmetics_and_broadcasting.mdx#result-layout-of-elementwise-operations))。"
2. `08:103`: "...combine without complaint. Their result is laid out by the
   elementwise rule above; no axis is contiguous in both operands here, so the
   result takes the column-major default order:" ZH: "……可以直接组合。结果按上面
   的逐元素规则排布；这里没有哪根轴在两个操作数中都连续，因此结果采用列优先的
   默认顺序："
3. `order-issue.mdx:46`: "Two tensors with different layouts on one device
   value can be combined; the result layout keeps the axes contiguous in both
   operands and orders only the remaining axes by the device default order (see
   [Result layout of elementwise
   operations](./fundamentals/05-arithmetics_and_broadcasting.mdx#result-layout-of-elementwise-operations)),
   and broadcasting may still refuse the shapes with `InvalidLayout`:"
   ZH: "在同一个设备值上，layout 不同的两个张量是可以组合的；结果的 layout 保留在
   两个操作数中都连续的轴，只把其余的轴按设备默认顺序排列 (见[逐元素运算的结果
   layout](./fundamentals/05-arithmetics_and_broadcasting.mdx#result-layout-of-elementwise-operations))，
   而广播仍可能以 `InvalidLayout` 拒绝这些形状："
4. `08:60` ending: "...Inside the algorithm, new tensors are created in the
   row-major order and elementwise results follow the rule above, so with
   these operands the algorithm produces a row-major result." ZH: "……在算法内部，
   新张量按行优先顺序创建，逐元素结果遵循上面的规则；因此对这些操作数，算法产生
   一个行优先的结果。"

Check the new `#result-layout-of-elementwise-operations` link in the book
build (the heading `### Result layout of elementwise operations` carries no
explicit id; both locales rely on the same generated slug).

### Medium

**Me1. `into_contig` never returns a view (2C).** `08:80` (ZH same line): "Both
return a view when the tensor already has the requested layout, and copy
otherwise." The sentence covers `to_contig`/`into_contig` (line 77) and
`to_layout` (line 78). `into_contig` returns an owned `Tensor`:
`CORE/tensor/manipulation/to_contig.rs:192-205` (`into_contig_f` is
`change_contig_f(..).map(|v| v.into_owned())`), and the view branch is
`to_contig.rs:20-39`. The listing two lines below already shows the owned type
(`L/device_order_interop.rs:220`). Fix: "`to_contig` and `to_layout` return a
view when the tensor already has the requested layout, and copy otherwise.
`into_contig` returns an owned tensor instead: it moves the buffer of an owned
tensor that is already contiguous in the requested order, and copies otherwise
(a view input always copies)." ZH: "当张量已经具有所要求的 layout 时，`to_contig`
与 `to_layout` 返回视图，否则进行拷贝。`into_contig` 则返回拥有数据的张量：对已经
按所要求顺序连续的拥有数据的张量，它移动缓冲区而不拷贝；其他情况 (包括视图输入)
都会拷贝。"

**Me2. `into_device` can change the layout (2B, 2C).** `08:19` lists
`change_device` / `to_device` / `into_device` with "does not change: the layout
of the tensor", and `08:23` says "The first two change configuration, not
data." `into_device` gathers into a new buffer when the layout does not cover
the storage: `CORE/tensor/device_conversion.rs:36-38`, and this package's own
`L/structure_and_ownership.rs` anchors `device_conv_02` (3) and
`device_conv_04` show the layout changing from `[4, 1]` to `[2, 1]`. Page 02
states it correctly. Fix: give `into_device` its own table row ("always returns
an owned tensor; the layout is kept, or replaced by a contiguous gather when
the input layout does not cover its storage") and end `08:23` with "...
configuration, not logical values; `into_device` is the one form that may also
copy." ZH: table cell "总是返回拥有数据的张量；layout 保持不变，或在输入 layout 未覆盖
整个存储时被替换为连续的收集结果"; `08:23` "……改变的是配置，而不是逻辑取值；只有
`into_device` 可能额外发生拷贝。"

**Me3. Stale cross-reference (2C).** `08:98` (ZH same line): "An older wording
in [Row/Column Major Order Issues] said that operations between row-major and
column-major tensors are prohibited." This same commit rewrites
`order-issue.mdx:46`, so the "older wording" no longer exists in the published
book and the link leads to the corrected text. Fix: drop the reference:
"Operations between row-major and column-major tensors are not prohibited. The
guard in binary operations checks `same_device`, ..." ZH: "行优先与列优先张量之间的
运算并不被禁止。二元运算中的检查是 `same_device`，……"

**Me4. The notes' open item, book side (2B, 2C, 2G).**
`EN/fundamentals/07-device_selection.mdx:87` (ZH same line): "The default order
decides the memory arrangement of newly created results, ...". Pre-existing
sentence, but in a file this package edits, and it contradicts page 05 and the
source quoted under M1. Fix: "The default order decides the alignment rule of
broadcasting, the visit order of flattened sequences, and the memory
arrangement of newly created results: creation functions, `stack`, and
`concat` lay results out in that order, while an elementwise result keeps the
axes contiguous in both operands and orders only the remaining axes (see
[Result layout of elementwise
operations](./05-arithmetics_and_broadcasting.mdx#result-layout-of-elementwise-operations))."
ZH: "默认顺序决定广播的对齐规则、展平序列的访问顺序，以及新创建结果的内存排布：
创建函数、`stack` 与 `concat` 按该顺序排布结果；逐元素运算的结果保留在两个操作数
中都连续的轴，只把其余的轴按该顺序排列 (见[逐元素运算的结果
layout](./05-arithmetics_and_broadcasting.mdx#result-layout-of-elementwise-operations))。"

**Me5. `allclose` defaults exist for `f64` only (2D).**
`EN/fundamentals/09-ownership_and_signature_techniques.mdx:87` (ZH same line):
"`rt::allclose(&x, &approx, None)` uses the default tolerances for the element
type". `rstsr-dtype-traits/src/isclose.rs:33-53`: `default_rtol` and
`default_atol` are defined for `f64` (`1e-5`, `1e-8`) and return an error for
every other type, which `allclose` turns into a panic. Fix: "... uses the
default tolerances instead of spelling them out; the defaults (`rtol = 1e-5`,
`atol = 1e-8`) are defined for `f64` only, so other element types need explicit
tolerances." ZH: "……使用默认容差，而不必把它们写出来；默认容差 (`rtol = 1e-5`、
`atol = 1e-8`) 只对 `f64` 有定义，其他元素类型需要显式给出容差。"

**Me6. Gather result shape is misstated for its own example (2A).**
`EN/fundamentals/04-indexing.mdx:188` / `ZH/fundamentals/04-indexing.mdx:181`:
"The result is an owned tensor whose shape is the broadcast shape of the index
arrays". In `adv_index_gather_01` (`L/indexing.rs:271-285`) `a` is `[4, 3, 2]`
and only axes 0 and 1 carry index arrays; the result `[2, 2]` is the broadcast
extent `2` followed by the untouched last axis of `a` (also of extent `2`), so
the stated rule predicts `[2]`. The general shape is
`base[..consec] + bulk + base[consec..]`
(`CORE/tensor/array_indexing.rs:507-513`). Fix: "The result is an owned tensor
in which the indexed axes are replaced by the broadcast shape of the index
arrays and every axis without an indexer is carried over unchanged (below: the
broadcast extent `2`, then the untouched last axis of `a`, also of extent
`2`), and the source is left unchanged:" ZH: "结果是拥有数据的张量：被索引的轴被
替换为索引数组的广播形状，没有索引器的轴原样保留 (下面的示例中先是广播长度 `2`，
再是 `a` 未被索引的最后一轴，长度也是 `2`)，源张量保持不变："

### Low

- **L1 (2J).** `fundamentals/11-reusing_storage_and_organizing_operations.mdx:45`
  (ZH same line) sends the reader to `../order-issue.mdx` for the packed order
  of triangles; that page has no triangular-packing section (headings at
  `order-issue.mdx:58-207` cover reshape, broadcast, performance). Point to the
  rustdoc of `pack_tri` (`CORE/tensor/operators/op_tri.rs:139-141` states the
  column-major placement), e.g. a docs.rs `prelude/rt/fn.pack_tri.html` link of
  the kind the book already uses, or drop "see ...".
- **L2 (2D).** `09-...mdx:30` (ZH same line) "**Computing operations**
  allocate." contradicts `09:84` and `L/ownership_techniques.rs:336-338` (`a +
  &b` reuses `a`). Say "the borrowing forms allocate; an owned operand may have
  its buffer reused (see Call forms)".
- **L3 (2H).** `05-...mdx:226` / ZH `:210`: "A stacked tensor then broadcasts
  its leading axes in a matrix product" holds under `RowMajor` only (the
  listing at `L/arithmetics_and_broadcasting.rs:466` sets it). Add "under the
  row-major default".
- **L4 (2G).** `L/cpu_threading.rs:239` (`inner_threads == workers * inner`)
  and `:338` (`inside == 4`) assert an OpenBLAS read-back that an environment
  cap can lower (`OMP_THREAD_LIMIT`, `OMP_DYNAMIC`); `:176` assumes 4 rayon
  workers exist. Only `thread_measure_01` is marked host-specific (`10:87`).
  Guard these or state the condition in the comment.
- **L5 (2G).** `L/cpu_threading.rs:258-267`: "outer-parallel branch = ..." and
  "inner-parallel branch = ..." print the predicate evaluated on the shapes,
  not an observed width. Page `10:92` covers it; add "derived from the source
  rule" to the listing comment so the listing alone is not misread.
- **L6 (2D).** `L/ownership_techniques.rs:50-52, 55-56, 100-101, 142-143,
  147-148, 204-205`: continuation rows of `// output:` blocks are indented by
  nine spaces; stdout and every other listing use one space after `//`. Rendered
  rows are shifted right.
- **L7 (2D).** `L/ownership_techniques.rs:31`: `unsafe { base.add(2) }` in a
  teaching listing; `block.offset()` plus `as_ptr() == a.i((.., 2..4)).as_ptr()`
  would avoid `unsafe`.
- **L8 (2I).** `03-tensor_rust_conversion.mdx:191` / ZH `:189`: "Four routes"
  followed by three bullets (`[]` and iterators are the first bullet).
- **L9 (2I).** `03-tensor_rust_conversion.mdx:234` / ZH `:232`:
  `to_dlpack_shared` takes a `TensorDlpackShared`, obtained through
  `into_shared_dlpack_f` (`crates-interop/rstsr-cpu-dlpack/src/repr.rs`); name
  that step so the paragraph is actionable.
- **L10 (2D).** `09-...mdx:45` / ZH `:45`: "Creating one is free" / "没有成本":
  prefer "does not allocate or copy" (campaign rule on unqualified performance
  wording).
- **L11 (navigation).** `EN/fundamentals/index.mdx:10` still says "from
  installation to common functions"; `EN/reference/index.mdx:41-43` lists only
  02 and 07 as book lookup pages and could route to 08, 10, and 11 (ZH
  reference page likewise).

## 3. What was verified, topic by topic

Each item was checked against HEAD source and against the executed listing
(which pins 0.10.4).

- **2A advanced indexing.** Placement walk `CORE/tensor/array_indexing.rs:383-404`
  and `:505-511` (integer counts as advanced; displaced run goes to the front
  under `RowMajor`, to the back under `ColMajor`; together run keeps its
  place). Mask axis check `:354-367` (`== axis size || == 0`). Zero-dimensional
  integer tensor becomes a basic `Select` (`:281-284`); zero-dimensional boolean
  is declined (`:263-266`). Index arrays broadcast trailing-aligned whatever the
  device order (`:468-496`), so page 04:40 is right to separate that from
  operand broadcasting. `array_index_assign` `:936-1014`: same-device check,
  value must broadcast to exactly the selection, last write in device order
  wins. Helper return types at `CORE/tensor/adv_indexing.rs:151, 248, 403, 652,
  927, 1050, 1390, 1618, 1791` match the "One-axis helpers" paragraph. All five
  anchors are assertion-first with exact output.
- **2B conversion.** Trait contract `CORE/tensor/device_conversion.rs:13-40`
  (three forms, `Repr`/`ReprTo`, layout never follows the target default order,
  `same_device` compares default order). `device_conv_01`-`06` pointer and
  layout assertions are consistent with it; page 02's subsection is accurate.
- **2C order roundtrip.** The `order-issue.mdx` correction is right: the only
  guard is `same_device` (`CORE/tensor/operators/op_binary_arithmetic.rs:1586`).
  `to_contig` view/copy decision `CORE/tensor/manipulation/to_contig.rs:11-51`.
  Findings M1, Me1, Me2, Me3 are on this page.
- **2D ownership and signatures.** `into_owned` move-or-gather
  (`CORE/tensor/ownership_conversion.rs:285-291`); `to_vec`/`into_vec`
  (`:629-660`); `stack` result "contiguous in the device default order" with
  `axis = 0` default; `tensor.rem(other)` resolves to the `%` operator, not
  `rt::rem` (`CORE/docs/api_specification.md:316-318`, no inherent `rem`
  method). Findings Me5, L2, L6, L7, L10.
- **2G threading.** Pool ownership `CORE/feature_rayon/device.rs:7-33` and
  `:85-133`; `BlasThreadAPI` default wrapper saves, sets, runs, restores, and
  does not restore on panic (`rstsr-blas-traits/src/threading.rs:12-40`); width
  rule `crates-device/rstsr-openblas/src/matmul.rs:459-461`, 2-D wrapper
  `:494-502`, batch rule `!vec_inner && n_task >= 4 * nthreads` `:527-579`;
  linalg width `rstsr-linalg-traits/src/ref_impl_blas.rs:30` and `:1896-1898`;
  raw `GEMM` unwrapped (`rstsr-blas-traits/src/blas3/gemm.rs:103-175`). Identity
  includes thread count (`crates-device/rstsr-openblas/src/device.rs:38-43`).
  Scope and environment statements match
  `crates-device/rstsr-openblas/src/threading.md:30-70, 95-112`, `readme.md:63-77`,
  `rstsr-aocl/readme.md:7-30`, and
  `rstsr-accelerate/src/threading.md:45-70, 103-110`. The page makes no timing
  or speedup claim and says its widths are requested values. Findings L4, L5.
- **2H broadcasting.** Result-layout rule as under M1; `broadcast_to` /
  `broadcast_arrays` result kinds shown by pointer assertions; alignment side
  under both orders; fallible form returns the error. Findings M1 (page 05 is
  the correct statement), L3.
- **2I buffers, FFI, ManuallyDrop.** `to_raw_f`/`into_raw_f` move conditions
  (`CORE/tensor/ownership_conversion.rs:474-486, 541-553`); `as_ptr` includes
  the offset and is a device address on device backends (`:833-845`);
  `DataRef` variants and `as_slice_ref` (`CORE/storage/data.rs:18-20, 100-150`);
  the `asarray` slice path fabricates `Vec::from_raw_parts(ptr, len, len)` in
  `ManuallyDrop` (`CORE/tensor/asarray.rs:586-596`), which the page and the
  listing describe accurately, including the `capacity == len` precondition.
  DLPack: export flags and ownership (`crates-interop/rstsr-cpu-dlpack/src/export.rs:135-154,
  161-198, 202-247, 323-400`), import validation and exactly-once deleter
  (`src/import.rs:180-275`, `src/lib.rs:1-60`); the crate is on `origin/main`,
  so the GitHub link resolves. Findings L8, L9.
- **2J workflows.** `_with_output`: same-device check, output not broadcast,
  both inputs broadcast to the output layout, every element written
  (`CORE/tensor/operators/op_binary_arithmetic.rs:1981-2032`). `matmul_from`:
  `beta = 0` non-read convention documented for CPU serial, Faer, and CUDA, and
  the page scopes its claim that way (`CORE/tensor/linalg/matmul.rs:175-199`).
  `pack_tri` placement (`CORE/tensor/operators/op_tri.rs:139-141`), `diagonal`
  is a layout-level view (`CORE/tensor/indexing.rs:280-313`), `diag` accepts an
  offset (`CORE/tensor/creation_from_tensor.rs:56-90`). Finding L1.

## 4. The notes' open item: `order_semantics` and "newly created results"

- Source of truth: `get_layout_for_binary_op`
  (`rstsr-common/src/layout/rearrangement.rs:392-395`): contiguous parts of the
  operands stay, remaining axes are assigned strides by the device order.
- `rstsr-core/src/docs/order_semantics.md:59-61` says "Element-wise
  computations are unaffected in their results. Only the memory arrangement of
  newly allocated results follows the default order." That is an overstatement
  of the same kind as M1 and Me4.
- It is pre-existing, outside `book/`, and untouched. No new page quotes or
  depends on that sentence: page 05 states the precise rule, 07:87 links the
  rustdoc page only as "the reference for what each function does under the two
  orders", and no listing was derived from it. By the review rule for
  pre-existing untouched issues it is non-blocking.
- Decision: commit this package without it, after applying Me4 so the book is
  self-consistent. Track the rustdoc sentence as a separate one-line
  documentation change to `order_semantics.md` (suggested wording: "The
  element-wise result layout keeps the axes that are contiguous in both
  operands; only the remaining axes follow the default order."), done under the
  normal rstsr-core docstring policy with a `cargo doc` check. After Me4 the
  book will be more precise than that rustdoc paragraph until the follow-up
  lands; that is the better of the two inconsistent states, because the book
  sentence is the one readers of this package meet first.

## 5. Independent checks run

- Full listing suite from `book/` (stable, `RSTSR_DEV=1`,
  `RUSTFLAGS="-l openblas -l gomp -l lapack"`, `--test-threads=1`,
  `--locked --offline`): 16 binaries, **124 passed, 0 failed**, same split as
  notes section 5.
- Output comparison for all 83 output-bearing anchors in the eight listing
  files, run per test with `--exact --nocapture`: **every new or changed anchor
  equals the executed stdout**; the only differences are whitespace in four
  `ownership_techniques` anchors (L6).
- Assertion order: no new anchor has an assertion after its first `println!`.
- Hygiene: `git diff --check` clean; no trailing whitespace in the 12 new
  files; no em or en dash, CJK text in EN pages, local or trajectory path, or
  line over 120 columns in any changed or new file.
- EN/ZH parity: identical heading levels, explicit ids, listing references,
  `ferris=` marks, and relative link targets for nine of the ten pages; page 03
  differs only by a pre-existing double H1 in EN. The ZH text of every changed
  or new section was read against the EN and carries the same claims, so each
  fix above must be applied to both locales.
- Links: 78 relative links and fragments in the ten pages resolve; the two
  flagged ids are plugin-numbered headings that exist.
- Navigation: new pages 08-11 are picked up by the autogenerated sidebar and
  `DocCardList`; each is linked from at least two other pages.
- Build: `book/build` (both locales, 16:12) is newer than every source file
  (latest 15:49) and renders all twelve fundamentals pages; not rebuilt here.
- Version limits: prose that is HEAD-only relative to the 0.10.4 listing build
  is `to_raw` (02, 03), `TensorView::into_vec` (03), the device-address note
  for `as_ptr` (03), and the environment table (10, attributed to crate docs).
  No listing depends on them; pages declare `0.11.0-alpha.1`.

## 6. Pre-existing and non-blocking (untouched by this diff)

- `// output:` comments of 24 old anchors in `indexing.rs`,
  `structure_and_ownership.rs`, `arithmetics_and_broadcasting.rs`, and
  `tensor_rust_conversion.rs` do not equal the current stdout (partial output,
  older column padding, or format width such as `{:6.3}` at
  `L/arithmetics_and_broadcasting.rs` anchor `basic_arithmetics_01`). Notes
  section 6.2 lists three of them. Candidate for a separate legacy-output pass.
- Assertions after prints in `to_vec`, `to_scalar`, and three
  `example_into_vec_*` anchors (notes section 6.3).
- `04-indexing.mdx:49` (ZH `:45`) links to `order-issue` for boolean-array
  order, which that page does not discuss.
- `03-tensor_rust_conversion.mdx:8-12` has two H1s in EN, one in ZH.
- Nightly `rustfmt` with the repo config would rewrap several new listing
  comments; the book workspace is outside the root `cargo fmt --all` CI, and
  `wrap_comments` would damage `// output:` lines, so do not format blindly.

## 7. Residual uncertainty

- HEAD behavior was source-checked, not executed: the listing workspace pins
  0.10.4. The four HEAD-only prose items in section 5 were read in HEAD source
  only.
- `thread_measure_01`, `thread_env_01`, and `thread_oversubscribe_01` were
  executed on this host only (OpenBLAS 0.3.32 OpenMP build, 16 threads); no
  pthread-build, pinned-OpenBLAS, MKL, AOCL, or Accelerate behavior was run.
- No GPU statement in the package was executed or reviewed beyond confirming
  that the CPU pages make no GPU runtime claim.
- The DLPack subsection was checked against source only; the `dlpack` feature
  is not part of the listing build.

---

## 8. Delta re-review (round 2, 2026-12-19 16:46-17:00)

Scope: M1, Me1-Me6, the accepted lows, and regressions introduced by the fix
round. Read-only on `rstsr`; the evidence run used `cargo test --locked
--offline` (32 status entries before and after).

### Verdict

**No Critical, Major, or Medium blocker. Commit-ready.**

### Findings closed (each checked in EN and ZH)

| Finding | Where it is now | State |
| --- | --- | --- |
| M1 | `08:26` definition paragraph; `08:97`; `order-issue.mdx:46`; echo at `08:47` | Fixed; wording matches `rearrangement.rs:392-395` |
| Me1 | `08:74` | Fixed; `into_contig` described as owned, move-or-copy |
| Me2 | `08:19-20` (split rows), `08:24` | Fixed |
| Me3 | `08:92` | Fixed; stale reference removed |
| Me4 | `07-device_selection.mdx:87` | Fixed |
| Me5 | `09:87` | Fixed; defaults stated as `f64`-only |
| Me6 | `04-indexing.mdx:188` / ZH `:181` | Fixed; unindexed axis named |
| L1, L3, L8, L9, L10 | `11:45`; `05:226` / ZH `:210`; `03:159` / ZH; `03` DLPack bullets; `09:45` | Fixed |
| L2 | `09:30` | Fixed |
| L4, L5 | `cpu_threading.rs`: read-backs bounded by the request, iteration installed on the device pool with `n_tasks = 2 * pool_width`, branch lines labelled as source rule; `10:55` | Fixed |
| L6, L7 | `ownership_techniques.rs`: one-space output rows, no `unsafe` | Fixed |
| L11 | `fundamentals/index.mdx`, `reference/index.mdx`, both locales | Fixed; minimal and parallel |

### Checks run

- Listing suite: 16 binaries, **123 passed, 0 failed** (124 to 123 is the
  intentional merge of `order_interop_02` and `order_interop_03`).
- Output comparison over all 82 output-bearing anchors in the eight listing
  files: every new or changed anchor equals the executed stdout exactly (the
  four whitespace differences of round 1 are gone). Assertions after the first
  print remain only in the five pre-existing anchors.
- All 244 `file=`/`anchor=` references resolve; no unreferenced anchor is left
  in the new listing files. All 100 relative links resolve. The new fragment
  `#result-layout-of-elementwise-operations` exists in the built EN and ZH
  HTML (the heading number is injected into the text, not the id).
- EN/ZH parity for all 12 page pairs: same heading levels, explicit ids,
  listing references, `ferris=` marks, admonitions, and link targets.
- Hygiene unchanged and clean: `git diff --check`, new-file whitespace and
  final newlines, dashes, CJK in EN, local or trajectory paths.
- `book/build` (16:47) is newer than every source file (latest 16:43:47).
- Stable `rustfmt --check` is clean on the four new listing files.

### Structural changes to be aware of (not blockers)

1. Page 08 merges "Crossing the boundary" and "Returning to the caller" into
   "The journey" with one listing. The ids `#crossing` and `#returning` are
   gone; nothing links to them. The merged anchor `order_interop_02`
   (`L/device_order_interop.rs:64-144`) asserts every claim of its three
   bullets: pointer and layout kept at both crossings, row-major result
   inside, column-major result for the caller's next work.
2. Page 03 moves the `raw` warning and the Cholesky example into a new section
   "A worked FFI example {#raw-ffi-example}". The warning keeps its content
   and all four `example_raw_error_usage_*` anchors in both locales. The
   stray duplicate H1 is removed, so the page title and sidebar label change
   from "Type Conversion between Tensor and Other Rust Types" to "Tensor and
   Rust Type Conversions" (EN now matches ZH).
3. `L/tensor_rust_conversion.rs:184-185`: the pre-existing anchor
   `example_from_ref_by_scratch` is rewrapped; formatting only.

### Residual Low (optional; none is a regression)

- `08:19`: "on every route that keeps the same representation" is an
  unnecessary qualifier. The layout is the input layout on every
  `change_device`/`to_device` route (`CORE/tensor/device_conversion.rs:36-38`);
  the phrase suggests other routes may change it.
- `08:50`: "`change_device` consumes an owned tensor and returns an owned
  tensor" is true for the listing; a view input yields a view
  (`L/structure_and_ownership.rs`, `device_conv_02` part 4). "Returns the
  matching kind" would be exact.
- `10:55` (ZH `:55`) and `L/cpu_threading.rs:216-229`: the "four workers" are
  four tasks on the two-thread pool of `DeviceOpenBLAS::new(2)`, so at most
  two BLAS calls (four threads) run at once. The page already says the
  printed numbers are requested widths; "four tasks" would be exact. Do not
  widen the pool: part (4) of the anchor relies on width 2 for its batch
  thresholds.
- Seven listing lines exceed 120 columns (string literals and output
  comments in `cpu_threading.rs:198, 274, 278, 285, 286, 367`; the `// panics:`
  message at `arithmetics_and_broadcasting.rs:458`). They scroll in the
  rendered block; stable rustfmt does not wrap them.
- Unchanged pre-existing items from section 6, and
  `rstsr-core/src/docs/order_semantics.md:59-61`, which stays the separate
  follow-up.

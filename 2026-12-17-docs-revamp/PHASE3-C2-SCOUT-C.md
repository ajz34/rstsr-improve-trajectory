# PHASE3-C2-SCOUT-C: `array_index` / `array_index_assign` / array-indexer types

Read-only evidence scout for group C2, files:

- `rstsr-core/src/tensor/array_indexing.rs` (anchors `array_index`, `array_index_assign`, their `_f` variants and `TensorAny` methods)
- `rstsr-core/src/tensor/array_indexer.rs` (`ArrayIndexer`, `ArrayIndexArgs`, conversion surface)
- adjacent public boundary in `rstsr-core/src/operators/adv_indexing.rs` (`ArrayAuxIndexer`, `DeviceArrayIndexAPI`, `DeviceArrayIndexAssignAPI`) and `tensor/adv_indexing.rs` (`mask_assign` / `mask_assign_f`)

No file under `/home/a/rstsr_pack/rstsr` was modified and no cargo/build/test was run by this scout. This report only records evidence and recommendations; it does not review or edit the writer's in-progress rewrite.

## Snapshot and caveat

- Baseline is **HEAD `6bec0214`** on branch `261217/docs-revamp` (`array_indexing.rs` = 1609 lines, `adv_indexing.rs` = 2288 lines). Clean snapshots used for line verification: `/tmp/array_indexing_HEAD.rs`, `/tmp/adv_indexing_HEAD.rs`.
- **The checkout working tree was being modified concurrently while I read** (writer's C2 rework). At the start of scouting `git status` showed `tensor/array_indexing.rs`, `tensor/adv_indexing.rs`, `tensor/indexing.rs`, `device_conversion.rs`, `tensor_view_list.rs`, `docs/basic_indexing.md`; by the end it also showed `tensor/assignment.rs`, `tensor/device_conversion.rs`, `tensor/tensor_view_list.rs`, `tests/tracking/numpy_differences.md`. I verified the first batch's `array_indexing.rs`/`adv_indexing.rs` diffs were doc/comment-only; I did **not** inspect later in-progress diffs or review them. Semantics, kernels, tests, and `array_indexer.rs` were unchanged when inspected. All line citations below are **HEAD** lines; working-tree line numbers drift.
- Other files cited are unchanged from HEAD at inspection time (`array_indexer.rs` 575 lines; `operators/adv_indexing.rs` 289; `array_indexing.rs` tests; kernels). Registry citations are HEAD lines; the registry was being edited by the writer after I read it.
- Reference evidence: NumPy checkout `~/Git-Others/numpy` is **v2.5.2** (doc/source and `mapping.c`); runtime probes used installed **NumPy 2.5.4** (run from `/tmp`); Array API specification 2024.12 checkout `~/Git-Others/array-api`; `numpy_differences.md` pins repo parity v2.5.2 and notes wheel probes on 2.5.4 (`:515-516`).
- `HEAD` policy/context read: `api-doc-conventions` skill + `references/overload-patterns.md`, `rstsr-agents/CONTEXT.md`, `PHASE3-API-REVAMP.md`, `PHASE3-DECISIONS.md`, sibling `PHASE3-C1-SCOUT-C.md` (format exemplar).

---

## 1. Public item inventory

Legend for heading order: `OT` = Overloads Table, `OL` = Overload List, `P` = Parameters, `R` = Returns, `Ex` = Examples, `Elab` = Elaborated examples, `N` = Notes of API accordance, `Pan` = Panics, `See` = See also; H2 subheadings are shown after `»`.

### 1.1 `rstsr-core/src/tensor/array_indexing.rs` (HEAD)

| Item | Role | Exact signature | Headings in order | Visible `rust` blocks | `unsafe` / `# Safety` |
| --- | --- | --- | --- | --- | --- |
| module (1-6) | module doc | — (two-line module summary, no examples) | only the module doc text | 0 | none |
| `array_index` (doc 604-888; def 889) | **anchor**, gather, panicking | `pub fn array_index<'a, R, T, B, D, I>(tensor: &'a TensorAny<R, T, B, D>, indexer: I) -> TensorCow<'a, T, B, IxD>` | OT `» Output TensorCow<'a, T, B, IxD>` → P → R → Ex → OL → Elab (`» Mixing basic indexers with index arrays`, `» Boolean masks`, `» Placement of the broadcast dimensions`, `» Difference between [RowMajor] and [ColMajor]`) → N → Pan → See (`» Similar function from other crates/libraries`, `» Related functions in RSTSR`, `» Variants of this function`) | 7 (2 Ex, 1 OL, 4 Elab; no `should_panic`/`ignore`) | none |
| `array_index_f` (doc 534-537; def 538; bounds 542-556) | fallible variant | `pub fn array_index_f<'a, R, T, B, D, I>(tensor: &'a TensorAny<R, T, B, D>, indexer: I) -> Result<TensorCow<'a, T, B, IxD>>` | minimal: title 534 + `See also [array_index]` 536 | 0 | none |
| `TensorAny::array_index_f` (doc 925; def 928; where 928-933) | associated method form of `_f` | `pub fn array_index_f<I>(&'a self, indexer: I) -> Result<TensorCow<'a, T, B, IxD>> where I: TryInto<ArrayIndexArgs<B>, Error: Into<Error>>` | minimal: title + `See also [array_index]` | 0 | none |
| `TensorAny::array_index` (doc 935; def 938; where 938-943) | associated method form | `pub fn array_index<I>(&'a self, indexer: I) -> TensorCow<'a, T, B, IxD> where I: TryInto<ArrayIndexArgs<B>, Error: Into<Error>>` | minimal | 0 | none |
| `array_index_assign` (doc 1009-1279; def 1280) | **anchor**, in-place assignment, panicking | `pub fn array_index_assign<RA, T, B, D, I, U, V>(tensor: &mut TensorAny<RA, T, B, D>, indexer: I, value: V)` | OT `» Signature array_index_assign(tensor, indexer, value)` → P → R → Ex (`» Difference between [RowMajor] and [ColMajor]`) → OL → N → Pan → See (`» Similar function...`, `» Related functions in RSTSR`, `» Variants of this function`) | 6 (2 Ex, 3 under Difference, 1 OL; the rejection block has no output) | none |
| `array_index_assign_f` (doc 946-948; def 949; bounds 954-970) | fallible variant | `pub fn array_index_assign_f<RA, T, B, D, I, U, V>(tensor: &mut TensorAny<RA, T, B, D>, indexer: I, value: V) -> Result<()>` | minimal: title + `See also [array_index_assign]` | 0 | none |
| `TensorAny::array_index_assign_f` (doc 1309; def 1312; where 1312-1329) | associated method | `pub fn array_index_assign_f<I, U, V>(&mut self, indexer: I, value: V) -> Result<()> where V: TensorViewAPI<Type = U, Backend = B>, U: Clone + DTypeCastAPI<T>, I: TryInto<ArrayIndexArgs<B>, Error: Into<Error>>, B: ...` | minimal | 0 | none |
| `TensorAny::array_index_assign` (doc 1331; def 1334; where 1334-1351) | associated method | `pub fn array_index_assign<I, U, V>(&mut self, indexer: I, value: V) where V: TensorViewAPI<Type = U, Backend = B>, U: Clone + DTypeCastAPI<T>, I: TryInto<ArrayIndexArgs<B>, Error: Into<Error>>, B: ...` | minimal | 0 | none |

Exact where-bound summaries (verified against HEAD):

- `array_index_f` / `array_index`:
  `R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>`, `D: DimAPI`, `T: Clone`,
  `B: DeviceAPI<T> + DeviceAPI<isize> + DeviceAPI<bool> + DeviceAPI<usize> + DeviceRawAPI<MaybeUninit<T>> + DeviceRawAPI<MaybeUninit<usize>> + DeviceCreationAnyAPI<T> + DeviceCreationAnyAPI<usize> + DeviceArrayIndexAPI<T> + OpNonzeroAPI<bool, IxD>`,
  `I: TryInto<ArrayIndexArgs<B>, Error: Into<Error>>` (`array_index_f` 542-556; `array_index` 890-904).
  Method impl block adds the same `R`/`B` bounds at 909-923 and only `I` on the method.
- `array_index_assign_f` / `array_index_assign`:
  `RA: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>`, `D: DimAPI`, `T: Clone`, `V: TensorViewAPI<Type = U, Backend = B>`, `U: Clone + DTypeCastAPI<T>`,
  `B: DeviceAPI<T> + DeviceAPI<isize> + DeviceAPI<bool> + DeviceAPI<usize> + DeviceAPI<U> + DeviceRawAPI<MaybeUninit<usize>> + DeviceCreationAnyAPI<usize> + OpAssignAPI<T, IxD, U> + DeviceArrayIndexAssignAPI<T, U> + OpNonzeroAPI<bool, IxD>`,
  `I: TryInto<ArrayIndexArgs<B>, Error: Into<Error>>` (`_f` 954-970; anchor 1281-1297).
  Method impl block (1302-1307) only requires `RA: DataMutAPI<...>`, `D: DimAPI`, `T: Clone`, `B: DeviceRawAPI<T>`; the remaining bounds are on each method.
- Both anchors carry `#[allow(clippy::type_complexity)]` (888, 1279). Internal helpers (`RawIndex`, `Lowered`, `ResolvedArrayIndex`, `DebugShape`, `resolve_entries_into`, `resolve_host_index_buffer_into`, `resolve_array_index`) are private/`pub(crate)` and not in the public inventory. `resolve_host_index_buffer_into` (140-158) is used by `tensor/adv_indexing.rs` (505, 1143), **not** by these anchors — the array-index path resolves device index tensors element-by-element via `get_index` (79-84; see §3.11).

### 1.2 `rstsr-core/src/tensor/array_indexer.rs` (HEAD, unchanged)

| Item | Kind / role | Definition and key surface | Docs rendered | Visible examples | `unsafe` |
| --- | --- | --- | --- | --- | --- |
| module (1-13) | module doc | `ArrayIndexer`/`ArrayIndexArgs` family description | 13 lines, no headings | 0 | none |
| `ArrayIndexer<B>` (doc 17-26; def 27-47) | public indexer enum | `pub enum ArrayIndexer<B> { Basic(Indexer), ArrayIndex(Tensor<isize, B, IxD>), ArrayBool(Tensor<bool, B, IxD>), OneDimIndex(Vec<isize>), OneDimBool(Vec<bool>) }` (variants 31, 33, 35-40, 41, 44; `where B: DeviceRawAPI<isize> + DeviceRawAPI<bool>`) | type doc only; variant docs at 29-30, 32, 34-40, 42-43; **no headings, no examples** | 0 | none |
| `ArrayIndexArgs<B>` (doc 49-63; def 64-70) | public argument-container struct | `pub struct ArrayIndexArgs<B> { pub indexers: Vec<ArrayIndexer<B>> }` (field 69); `pub fn new(indexers: Vec<ArrayIndexer<B>>) -> Self` (77-79); `where B: DeviceRawAPI<isize> + DeviceRawAPI<bool>` | type doc + field/constructor docs; **no headings, no examples** | 0 | none |
| conversion impl surface | public trait impls | Slices/ranges 84-120; `Indexer` 122-138; `TryFrom<Option<usize>>` 140-169 (`None` → `Insert`, `Some(_)` → `InvalidValue`); integer scalars 171-195; host int lists 201-297; host bool lists 299-358; tensor conversions 364-495; `From<ArrayIndexer>` 501-508; `From<Vec<ArrayIndexer>>` 510-517; `From<()>` 519-526; `TryFrom<AxesIndex<ArrayIndexer<B>>>` 528-543 (`Val`/`Vec`, `None` → `InvalidValue`); tuple arity 1..6 macro 545-573 | No doc headings or examples on any impl; only the `Option<usize>` TryFrom (140-142) and the `ArrayIndexer::ArrayIndex` tensor conversion (364-368) carry doc comments. The tuple macro's doc comment (545-549) is on the **private macro definition**, so expanded public tuple impls render docless. | 0 | none |
| aliases / prelude | — | no type aliases; exported via `tensor/mod.rs:40-41`, `prelude.rs:71,88` | — | — | — |

### 1.3 Adjacent public API (out of the listed file set; coordinate with the `adv_indexing` owner)

- `rstsr-core/src/operators/adv_indexing.rs`:
  - module header 1-4 says "Currently, full support of advanced indexing is not available. However, it is still possible to index one axis by list." — **stale**, contradicted by the implemented `array_index`/`array_index_assign` device traits and supported `array_index` lowering. Flag to the `operators/adv_indexing.rs` owner; do not fold into the anchors unless that file is in C2's review batch.
  - `ArrayAuxIndexer<'a, B>` (doc 198-208; struct 209-219): device-boundary descriptor `{ src_axis: usize, indices: &'a Raw, layout: Layout<IxD> }`.
  - `DeviceArrayIndexAPI<T>` (doc 221-228; trait 228-250; method 239-249): gather trait; `order` is the device default order; gathered values do not depend on it, the output arrangement is in `lc`.
  - `DeviceArrayIndexAssignAPI<TC, TA = TC>` (doc 252-272; trait 273-289; method 278-288): scatter trait; "Duplicate index targets write the same destination position more than once; the visit order — the device default order — decides the winner (the last write wins)" (263-266); direct-call preconditions (268-272): destination must not share storage with `value` or any indexer buffer; per-base parallelism requires `base_layout` be the non-indexed subspace with integer selections folded into its offset.
  - These three items have no heading sections and no examples; they are minimal/`type-floor`-style public surfaces and should cross-link the anchors rather than repeat the form list.
- `rstsr-core/src/tensor/adv_indexing.rs`:
  - `mask_assign_f` (1671; docs 1667-1669) and `mask_assign` (1825; docs 1705-1824) are the array-valued mask setter. They **delegate to `array_index_assign_f`** (1702; 1851). They are owned by the `adv_indexing` documenter, but the anchor docs must coordinate: `array_index_assign`'s `See also` should link `mask_assign` (currently only `mask_fill`, `array_index_assign` Related 1270-1272), and the `mask_assign` "Repeated selected positions..." sentence (1733-1734) is vacuous (§3.9).

---

## 2. Duplication and drift (HEAD, before rewrite)

Policy reference: `overload-patterns.md` — an `O4` anchor keeps one `# Call forms` (outer containers), per-element kinds in `# Parameters`, behavior-driven examples; `Overloads Table`/`Overload List` + syntax-only snippets are legacy and must not survive the rewrite.

- **D1 (primary duplication).** Both anchors present the same call forms in `# Overloads Table`, again in `# Overload List`, again as `# Parameters` overloads, and again in the type docs:
  - `array_index`: OT 643-669, P overloads/type notes 671-678, OL 715-729.
  - `array_index_assign`: OT 1054-1067, P 1069-1078, OL 1186-1204.
  - `array_indexer.rs:49-63` (Args) and 1-13 (module) are a fourth/fifth enumeration.
  This directly conflicts with the campaign rule that "every semantic form remains discoverable exactly once".
- **D2 (signature drift in legacy tables).** OT first bullets show `indexer: impl Into<ArrayIndexer<B>>` (`array_index` 647; assign 1058) and P says `Into ArrayIndexArgs<B>` (674; 1073), but the real bound is `I: TryInto<ArrayIndexArgs<B>, Error: Into<Error>>` (`array_index` 902/907; assign 954-970, 1288/1292, 1297). `AxesIndex<ArrayIndexer<B>>` (654; 1064), `()` and `Some(n)` are fallible and do not implement `Into<ArrayIndexer>`. The table's own rows 2-4 conflict with row 1.
- **D3 (per-axis kinds are in the wrong place and inconsistent).** Per-axis kinds live in OT (657-669) and OL (719-729), not in P; OL omits `Ellipsis` (and generic `Indexer`), which OT includes (661-663, 719-729); OT calls tuple arity `(F1, .., F6)` while prose/ol use unnumbered tuples (minor consistency only). The `# Parameters` prose for `indexer` simply points back at the `array_index` overloads (674-675; 1073-1074) instead of owning the element kinds.
- **D4 (missing accepted forms).** `()` is accepted (`From<()> for ArrayIndexArgs` at `array_indexer.rs:519-526`; tests at `array_indexing.rs:462-474`; behavior = whole-tensor basic view / `assign_f`), but:
  - `array_index` OT only mentions `()` parenthetically in the `None` bullet (661-662), not as a form;
  - `array_index_assign` docs never mention `()` at all;
  - `ArrayIndexArgs` type doc (49-63) and module doc (`array_indexer.rs:1-13`) omit both `Vec<ArrayIndexer>` and `()`.
  Also `ArrayIndexArgs` doc omits that a host list is one array indexer, not a tuple.
- **D5 (syntax-only example blocks).** OL code blocks duplicate behavior examples and exist only to spell syntax: `array_index` 731-753 repeats 689-712 (new: `Vec` and `AxesIndex::Val` spellings); assign 1206-1227 repeats 1088-1117. Under O4 these should be removed; `Vec`/`AxesIndex`/`None`/`Some(n)` can remain in doc_draft.
- **D6 (prose repetition).** The order rule is stated in the warning (622-628), again in 614-620, again in 630-641, and again in the elaborations (816-822). The assignment value rule is repeated in the intro (1011-1019), order prose (1031-1052), P (1069-1078), OL (1200-1204), and N (1239-1249). `array_index_assign`'s N repeats the basic-frontier mechanism from D1 of the registry almost verbatim.
- **D7 (broken cross-reference).** `array_index` prose 619-620 says "the Row/Column Major Notice above gives the column-major placement"; the Notice above (622-628) is generic and only says "behaves differently". The actual ColMajor placement explanation is below at 630-641. Assign 1031-1032 sends readers to `array_index`'s "Notice" for the same missing detail.
- **D8 (mask exact-match omission).** Mask prose says axes "must match those axes exactly" (`array_index` 608, 777-779; assign 1026/Parameters) and `# Panics` says "axes do not match" (862), but the source allows a **zero-size mask axis** regardless of the indexed axis size: `mask_shape[j] == axis_size || mask_shape[j] == 0` (357-364), and NumPy 2.5.4 agrees (probes: x `(3,4)` mask `(0,4)` accepted → shape `(0,)`; x `(0,4)` mask `(1,4)` rejected; x `(3,4)` mask `(0,3)` rejected). Registry `numpy_differences.md:458-459` records it; the anchor docs do not.
- **D9 (incomplete `# Panics`).** The `array_index` Panics bullet (857-865) omits:
  - more than one ellipsis (`array_indexing.rs:312`, `IndexError`);
  - `Some(n)` rejection (`array_indexer.rs:152-155`, `InvalidValue`);
  - `AxesIndex::None` rejection (`array_indexer.rs:538-540`, `InvalidValue`);
  - error kinds generally (`IndexError` vs `InvalidValue` vs `DeviceMismatch` vs `UnImplemented` for 0-d bool), which the policy distinguishes;
  - zero-size mask exception (§D8).
  It also does not mention the **fallible variant** until the line after, which is fine, but assign's Panics (1251-1256) delegates to `array_index` and repeats the value rules instead of giving the full list.
- **D10 (claim about shape/order is overstrong).** `array_index` 635-637: "The result's *shape* therefore differs between the two orders exactly when the advanced indexers are apart". Placement differs, but the **shape vector can coincide** when the extents happen to match: e.g. `x` shape `(2,2,2)`, key `([0,1], .., [0,1])` → base shape `[2]`, bulk shape `[2]`; RowMajor `[2,2]`, ColMajor (displaced, `consec = base_ndim = 1`) also `[2,2]`, with different element placement (`[[0,2],[5,7]]` vs `[[0,5],[2,7]]` by direct derivation from 509-515). 1-D results are indeed identical. Registry `numpy_differences.md:666-672` and `docs/order_semantics.md:77-79` use the same shape wording; recommend "the placement (and hence the logical result) depends on order whenever the advanced indexers are apart; the shape vector differs whenever the moved block is not offset-identical".
- **D11 (missing broadcast example).** O4 explicitly lists broadcasting as behavior to teach; `array_index` has no visible example of index arrays with different shapes broadcasting (only prose 608-609), though core tests do (`test_array_index.rs:1411-1422`, 1488-1505) and doc_draft forms do not cover it. Likewise `array_index_assign` has no visible example of a broadcastable value that is not the selection shape (only a rejection at 1176-1184); core unit test 1546-1552 and doc_draft do not show it.
- **D12 (cross-link gap).** `array_index_assign` Related (1270-1272) lists `assign` and `mask_fill` but not `mask_assign` (the array-valued mask setter that delegates to it) or `index_put`/`put_along_axis` (adjacent setters). `array_index` Related (876-881) lists `slice`, `take`/`index_select`, `take_along_axis`, `mask_select` but not `mask_assign`.
- **D13 (`z[()] <- [1]` / 0-d `()` wording).** Assign N 1245-1248 says "A 0-d scalar element selection or 0-d `()` selection also accepts an all-unit RHS (for example `[1]` or `z[()] <- [1]`), where NumPy's scalar-element path rejects any non-0-d RHS." True when `z` is **0-d**, but `z` is undefined in the sentence; for positive-rank `z`, NumPy accepts `z[()] = [1]` as well. Registry item 2 (571-579) is more precise in listing `(0, 0) <- [1]` and `z[()] <- [1]` but calls them the "same 0-d assignment view", which is also loose for positive-rank `z`. Clarify to "a 0-d `z[()]` (and any scalar-element selection such as `a[0,0]`) ...".
- **D14 (module/type headers vs code).** `array_indexer.rs:1-13` says "a single indexer, a tuple, a host slice/vector, or AxesIndex"; missing `Vec<ArrayIndexer>`, `()`, explicit `ArrayIndexer`/`Indexer` values, and the distinction that host list = one 1-D array. `array_indexer.rs:49-63` likewise. `operators/adv_indexing.rs:1-4` is stale (§1.3).
- **D15 (heading placement).** `array_index`'s `# Overload List` sits between `# Examples` and `# Elaborated examples` (715), breaking the canonical behavior-first order; removing it fixes this. Assign's `## Difference between RowMajor and ColMajor` is nested inside `# Examples` (1119) — valid under 4(b) and should remain a behavior section, but it currently reads as an example subsection rather than a behavior section; the rewrite should make the order behavior section/callout explicit.

---

## 3. Semantics (evidence)

All line numbers are `rstsr-core/src/tensor/array_indexing.rs` HEAD unless stated.

### 3.1 Accepted outer containers ("Call forms" material)

Conversion surface in `array_indexer.rs` (all with `B: DeviceRawAPI<isize> + DeviceRawAPI<bool>` unless noted):

| Input form | How accepted | Source |
| --- | --- | --- |
| Single per-axis basic integer (`usize`, `isize`, `u32`, `i32`, `u64`, `i64`) | `From<T> for ArrayIndexer` → `Basic(Indexer::Select(value as isize))`; also `From<T> for ArrayIndexArgs` | 171-195 |
| Single slice/range (`SliceI`, `Range*<isize/usize/i32>`, `RangeFull`) | `Basic(Indexer::Slice(value.into()))`; slice macro list 108-120 | 84-120 |
| `Indexer` value (`Slice`/`Select`/`Insert`/`Ellipsis`) | `Basic(value)` | 122-138 |
| `None::<usize>` / `Some(n)` | `TryFrom<Option<usize>>`: `None` → `Insert`; `Some(_)` → `InvalidValue` error | 140-169 |
| Host one-dimensional integer list (`Vec<T>`, `&Vec<T>`, `&[T]`, `[T; N]`, `&[T; N]`; `T` ∈ `isize, usize, u32, i32, u64, i64`) | `OneDimIndex(Vec<isize>)`, cast `v as isize`; **one** 1-D index array on the first/next axis, not N selects | 201-297; lowering 246-249 |
| Host one-dimensional boolean list (`Vec<bool>`, `&Vec<bool>`, `&[bool]`, `[bool; N]`, `&[bool; N]`) | `OneDimBool(Vec<bool>)`; lowered to mask coords (count-axis length = true count) | 299-358; lowering 250-259 |
| Integer tensor or tensor view (`TensorAny<R, isize, B, IxD>` / `&TensorAny<...>`) | `ArrayIndex`; 0-d integer tensor → `Basic(Indexer::Select(scalar))` at parse time | 364-399; lowering 280-296 |
| Boolean tensor or tensor view (`TensorAny<R, bool, B, IxD>` / ref) | `ArrayBool`; mask coords via `nonzero_f`; 0-d bool declined (`UnImplemented`) | 401-431; lowering 260-279 |
| `ArrayIndexer<B>` (all five variants, including public `OneDimIndex`/`OneDimBool` carriers) | `From<ArrayIndexer> for ArrayIndexArgs`; direct `ArrayIndexArgs::new(vec![...])` | 501-508 |
| `Vec<ArrayIndexer<B>>` | `From<Vec<ArrayIndexer>>` | 510-517 |
| `()` | `From<()>` → empty `Vec<ArrayIndexer>`; **whole-tensor basic index** (view for gather; `assign_f` for assign) | 519-526; behavior 974-980 |
| Tuple arity 1..=6 `(F1, .., F6)` | tuple macro `TryFrom`; each `Fi: TryInto<ArrayIndexer<B>>` (1..=6 only; >6 is a compile error) | 545-573 |
| `AxesIndex<ArrayIndexer<B>>` | `TryFrom`: `Val` = one indexer, `Vec` = list; `AxesIndex::None` → `InvalidValue` | 528-543 |

Consequences for docs:

- A host list `[2, 0]` is **one** index array selecting axis 0; `([2, 0], [1, 3])` is a two-axis tuple. `(F1..F6)` notation should be explained as tuple arity, not an axis-count limit of six (the tensor rank can be larger only via `Vec`/`AxesIndex`/mask axes; a 6-tuple covers up to six entries).
- `()` is distinct from `None`/`AxesIndex::None`: `()` = zero indexers (identity/basic whole tensor), `None` = `Insert` (new axis); `AxesIndex::None` is rejected. Current `None` bullet (661-662) makes this distinction but the `()` form is not listed.
- Explicit `Indexer` values are accepted (e.g. `Ellipsis`, `NewAxis`, `slice`); docs should mention this or say "any `Indexer`".
- Unsigned integers are cast with `as isize` (array_indexer.rs:179, 209); values above `isize::MAX` wrap negative and are then resolved as negative indices (e.g. `u64::MAX` → `-1` selects the last element) instead of erroring. Same pre-existing conversion in `rstsr-common` `Indexer` (shared with basic indexing). Not documented; see §8 U1.
- Passing a borrowed index tensor clones it into an owned carrier (`into_owned()` at 381/413; `to_owned()` at 397/429). `mask_assign`'s docs already state "a borrowed mask is copied once" (adv_indexing.rs:1711-1713); `array_index` does not state this. Not a semantic rule; optional ownership note.

### 3.2 Per-axis kinds and axis effects

- **Integer/basic select** (`Select`): consumes one source axis, drops it; negative values count from the back; counts as "advanced" for placement grouping (`Lowered::Basic(Indexer::Select(_))` included in 393). Out-of-range → `IndexError` (`resolve_one_what` 105-108; `Indexer` resolution in `resolve_array_index`).
- **Slice/range** (`Slice`): consumes one axis; becomes a base (subspace) dimension; stride/step semantics from `SliceI`; non-advanced.
- **`None`/`NewAxis`** (`Insert`): consumes no axis, adds a size-1 base dimension (stride 0 in result view/base layout; in `array_index_assign` it is folded into `base_layout`, stride-0 allowed in direct-call preconditions 270-272). `Some(n)` rejected (152-155).
- **`Ellipsis`**: at most one (312); expands to `n_fill = ndim - consumed` full slices (320, 344-352) or to a zero-width `Noop` when `n_fill == 0` (345-346); always non-advanced, and a zero-width ellipsis still separates advanced runs (237-239, 370). More than one → `IndexError` (312).
- **Host 1-D integer list / integer tensor** (rank ≥ 1): consumes one axis; contributes `rank` broadcast dimensions (the tensor's own shape, trailing-aligned with the other index arrays); advanced. A **0-d integer tensor** is an integer select, not a 0-d broadcast block (286-291).
- **Host 1-D bool list / boolean tensor**: consumes `rank(mask)` axes (one per mask axis); contributes one count dimension (the `nonzero` sequence length, 1-D coords); advanced. Mask axis size rule: equal to the indexed axis size **or** 0 (357-364). 0-d bool → `UnImplemented` (`bool_scalar_declined`; 266-268). A 1-D bool list always consumes one axis and contributes `(count,)`.
- **`ArrayIndexer::OneDim*`** are the public carriers for host lists; they lower identically to host arrays (246-259). If a user constructs `OneDimIndex` directly, the entries are resolved as host data.

Backend/device rule: any tensor indexer must be on the same device as the indexed tensor (`DeviceMismatch`, 281-285 for integer, 261-265 for bool). Host lists need no device. Results and values: value must be on the same device for assign (983); `array_index` has no value.

### 3.3 Placement rule (verified algorithm)

The parser computes, for each non-ellipsis entry, a running `result_dim` and a `consec_status` (`-1` before any advanced entry, `0` in the first advanced run, `1` after a non-advanced, `2` displaced/separated) — lines 386-404:

- `advanced` = `Select` or `Array` (`Lowered::Array`, including expanded mask axes) (393); `Insert`, `Slice`, `Ellipsis`/`Noop` are non-advanced.
- First advanced entry records `consec = result_dim` (the number of result axes before it) and starts the run.
- If, after a run has started, a non-advanced entry occurs and then another advanced entry occurs, `consec_status = 2` (displaced/separated).
- RowMajor: advanced broadcast dims are inserted at `consec` (in place if consecutive, including before/after intervening non-advanced entries; at the front if `consec == 0`). This matches NumPy: "advanced indices are separated by a slice, Ellipsis or newaxis → result advanced dims come first; otherwise inserted at the same spot" (`basics.indexing.rst:646-665`; integer counts as advanced: "`x[arr1, :, 1]` since `1` is an advanced index in this regard", 651-665).
- ColMajor: if `consec_status == 2` (displaced), `consec = base_layout.ndim()` (509) — the broadcast block goes **behind all base axes**; otherwise it stays at its in-place position. Base axes keep their order. The advanced block remains the fastest-varying/most-strided block in the device order (630-633; registry 666-676).
- Shape is `base_shape` with `bulk_shape` inserted at `consec` (507-515); result layout is contiguous in `order` (566).
- Ranks: index arrays broadcast to the maximum rank (trailing-aligned under RowMajor, and, for ColMajor, alignment from the first axis via order reversal in `broadcast_shape`); mask coord arrays are 1-D and participate in the same trailing alignment, so a rank ≥2 mask's count dimension can pair with a trailing dimension of another index array.
- **Precision caveat:** see D10 — when advanced indexers are apart, placement differs, but the shape *vector* can coincide if the displaced block's extents equal the base extents it is moved past. The current "shape differs exactly when apart" wording should be narrowed.
- Consecutive runs keep their position in both orders; a together-run result has the same logical values and shape under both orders, but its memory arrangement (and `to_vec()`/iteration order) follows the device default order (`new_contig(order)` at 566; registry 671-673). That arrangement-only statement belongs in the notice/Notes as a qualified consequence, not as a value difference.
- `array_index` returns `TensorCow`: basic-only keys return a borrowed view (`into_slice_f(tensor.view(), ...)` 562-564; tests 1374-1377, 1430-1435); array-valued keys return an owned contiguous result (566-568). `()` is basic-only → view. A 0-d integer tensor index is basic → view.

### 3.4 Broadcasting

- Index arrays (host 1-D, integer tensors of any rank, bool mask coords) broadcast together; shapes align from the trailing axis under RowMajor (`broadcast_shape`, `rstsr-common/src/layout/broadcast.rs:31-37, 46-83`; lowering 468-497 uses `broadcast_layout`). Incompatible shapes → error before any allocation/read (`InvalidLayout`).
- Broadcasting applies to the **index arrays only** (the result bulk shape), and the index arrays are validated against each axis size before the bulk is computed (per-entry resolution; rank 0-d rules above).
- Empty broadcast: `bulk_size == 0` → no index entries are read and an empty output is allocated (499-503, 519-530). Empty index arrays are accepted (including out-of-range entries: they are never resolved; see §7.5); a zero-size mask axis also yields an empty result. This is a deterministic refinement of NumPy's "undefined" behavior for empty results with out-of-bounds entries (`basics.indexing.rst:890-892`).
- Index array layout: the tensor-level resolution reads entries in the device default order and stores resolved `usize` values into contiguous buffers laid out in the same order (buffer layout at 528, storage at 529); entries keep their logical mapping, and the kernel reads them via the provided layout (trailing alignment at index-array dims 392-398; CUDA kernel 424-427). Strided/offset/negative-stride index tensors are supported (they are read through their layout; tests e.g. `test_array_index_order_arrangement`); the trait doc states "any layout that represents the same index array yields the same result" (`operators/adv_indexing.rs:204-208`).
- For assignment, value broadcasting against the selection shape is order-specific (see §3.7).

### 3.5 Masks, ellipsis, `None`, empty

- A mask is expanded to its `nonzero` coordinates; **rank ≥ 2 masks** consume `rank(mask)` axes and contribute a single count dimension; the count-axis order is the device's `nonzero` visit order (`nonzero_f`, 272; `nonzero.rs:8-43`; in ColMajor that order is column-major, so values on the count axis differ, not just arrangement — 638-640; registry 673-676).
- Mask axes must equal the indexed axes **or be 0** (357-364); `# Panics` should state both conditions.
- 0-d bool is declined with `UnImplemented` (`bool_scalar_declined`; 266-268) — unlike NumPy, whose nonzero equivalence fails for 0-d bool (`basics.indexing.rst:888-889`). Registry item at `numpy_differences.md:631-646`.
- Ellipsis: at most one; expands to full slices; zero-width ellipsis separates runs (`Noop`, 237-239, 345-346); if absent, missing axes are appended as full slices at the end of the expanded entry list (377-381), which are non-advanced and therefore do not separate runs.
- `None`/`NewAxis` adds a base dimension; `Some(n)` invalid; `AxesIndex::None` invalid.
- Empty: empty index array / empty mask / zero-size index array rank → empty bulk (`0`), with base axes retained; e.g. `a` (3,4), index `[]` on axis 0 → `(0,4)`; `()` on any tensor → basic view; mask with count 0 → base shape.
- `()` and all-basic keys never allocate (view), even when broadcasting of no arrays is vacuous.

### 3.6 Assignment destination bound and basic route

- `array_index_assign` first rejects a broadcasted destination (`!tensor.layout().is_broadcasted()` → `InvalidLayout`, 974) and requires `value` on the same device (983). Destination is never resized, reinterpreted, or copied; its shape, strides, offset, storage unchanged (docs 1011-1015; `assign_f` and registry 527-543).
- The key is parsed by the same `resolve_array_index` (975). `Basic` (no array indexer; all basic ints/slices/NewAxis/`()`) → `slice_mut_f(tensor, AxesIndex::<Indexer>::Vec(basic))` then `assign_f(&mut view, value.view())` (977-980). Therefore basic assignment follows `assign_f`'s destination-bound rules, including order-frontier normalization of rank-adding unit sources (`assignment.rs:16-46, 208-237, 247-273`; registry 513-563): RowMajor strips leading unit source axes; ColMajor strips trailing unit axes and aligns lower-rank sources from the first axis; after normalization the broadcast result must equal the destination selection shape, else `InvalidLayout` before any write. This is why **`()` is a basic assignment** and why the order of acceptance differs from the array-valued path.
- `Array` path: selection shape = `out_shape`; `value` is broadcast against `out_shape` with `broadcast_layout_to_first(&out_layout, &lvalue0, order)` (984-988), then checked `lvalue.shape() == out_layout.shape()` (989-995). This enforces strict post-broadcast equality **without** frontier stripping, and it is order-specific: `broadcast_shape` aligns trailing under RowMajor and leading under ColMajor (`broadcast_layout.rs:31-37, 46-83`). Rank-adding unit sources accepted by NumPy fancy assignment (`a[[0,1]] = ones((1,2,3))`) are rejected by RSTSR; `(2,3) <- (2)`-style lower-rank values can be accepted under ColMajor and rejected under RowMajor (registry 501-503, 508-511, 580-584). Docs 1036-1041 state the strict rule, but not its order dependence; recommend one sentence in the order/Notes prose.
- Empty array-valued selection: if the selection shape has a zero dimension, any value that broadcasts to it (`(0, 4)` accepts `(1, 4)` and `(0, 4)`; `(2, 4)` rejected) is accepted and nothing is written (1040-1041; unit tests 1573-1582). "Any value broadcastable to it" includes shapes whose broadcast result equals the selection shape; a value that would enlarge is still rejected.
- `# Panics` for assignment should list: invalid index (as `array_index`); value cannot broadcast / does not match selection (both basic and array rules); device mismatch; broadcasted destination; plus index conditions. Current 1251-1256 covers most but delegates the index list by reference.

### 3.7 Assignment: value broadcast, order, and edge facts

- Value element type `U` is cast to destination `T` via `U: DTypeCastAPI<T>` (bounds); e.g. test 1546-1552 assigns `i32` rows into `f64`. Value can be any `TensorViewAPI` (owned/borrowed/0-d/view), including a stride-0 broadcasted source (valid source); destination must not be broadcasted.
- Scalar values: Rust API requires a tensor value (`V: TensorViewAPI`); there is no scalar overload. Python shim wraps scalars in `rt::from_scalar(...)` and routes to `array_index_assign` (crates-interop `rstsr-faer-py/index/src/indexing.rs:339-356`), so `x[[0,1]] = 5` works in Python while `rt::array_index_assign(&mut a, [0,1], 5)` is not expressible; docs can point to `from_scalar` (`creation.rs:1288`) if scalar ergonomics belong in Parameters/See also. Not a NumPy semantic difference; see §7.7.
- `array_index` gather is parallel on CPU rayon (each output element exactly once; `cpu_rayon/array_indexing.rs:1-159`); CPU rayon assignment deliberately keeps the serial scatter (`rstsr-core/src/feature_rayon/auto_impl/array_indexing.rs:34-52`, comment 43-46).
- `array_index_assign` duplicate-winner rule: see §3.8. It is deterministic and does **not** depend on thread scheduling.
- Assignment with masks is `mask_assign` (§3.9). For a mask key, the selected positions are the `nonzero` coordinates; a mask alone cannot select the same element twice, so the duplicate-winner rule is vacuous for `mask_assign` itself.

### 3.8 Duplicate-write rule (exact)

**Rule:** when a key selects the same destination element more than once, the winning value is the **last write in the traversal of the broadcast (bulk) index block in the device default order** — RowMajor visits the bulk block row-major (last axis fastest), ColMajor visits it column-major (first axis fastest). It is not an arbitrary "device/thread order". Base positions are disjoint and may be parallelized; duplicates occur within the bulk block (and across different base positions only if the base selection overlapped, which the lowering does not produce: base axes are all non-advanced, each consumed once by basic entries; `Insert` adds stride-0 base dims but does not create duplicate destination tuples).

Evidence:

- CPU serial scatter: `array_index_assign_promote_cpu_serial` (`rstsr-native-impl/src/cpu_serial/array_indexing.rs:123-227`): outer loop over `base_flat` (208), inner over `bulk_flat in 0..n_bulk` (220), assignment `a[dst_off] = value[val_off].clone().into_cast()` (223); `bulk_multi` unravels `bulk_flat` in device order (169-186); base positions disjoint by construction. Doc comment 123-130 says "the visit order (`order`) decides the winner — the last write wins".
- CPU rayon: gather parallel; scatter calls the serial function (`feature_rayon/auto_impl/array_indexing.rs:34-52`; `device_cpu_serial/array_indexing.rs:32-46`).
- CUDA: one thread per **base** position (`fancy_index.rs:389-390`), each thread loops `bf in 0..n_bulk` (410-431) and writes `a[dst]` (430); `bulk_factor` encodes the traversal order (`fancy_index.rs:184-211`, comment 24-26); dispatch in `adv_index_ops.rs:575-623`. HIP mirrors the same kernel/op structure (`crates-device/rstsr-hip/src/kernels/fancy_index.rs:375-432`; `adv_index_ops.rs:588-623`). Because duplicates occur inside one base thread's `bf` loop, the order is deterministic regardless of thread scheduling. (CPU/GPU tests: CUDA `tests/entry_develop/test_indexing.rs:1939-1974`; core `test_array_index.rs` device_order/assign tests; CPU unit test 1535-1538, 1585-1608.)
- Trait contract: `operators/adv_indexing.rs:263-266` states duplicate targets write the same position more than once, the device default order decides the winner (last write wins), and implementations may parallelize over disjoint destinations while preserving that order for duplicates.
- Independent of index-array memory layout: resolved buffers are indexed through their `layout` and kernels compute bulk offsets from logical `bulk_flat` (CUDA 413-428; CPU 187-202), so a strided/reversed index array yields the same logical order and winner.
- RowMajor/ColMajor example: `a[1, :] = ones((2, 2))` with `a` (2,2) and index `([1, 1], 1)` → RowMajor `[[4,3]]`, ColMajor `[[4,2]]` — doc `array_index_assign` 1124-1146. Explanation: under RowMajor the broadcast block visits (0,1) after (0,0), so the second value (2) overwrites; under ColMajor the value block is mapped/visited in the device order giving winner 3. This is a **bulk-order** difference, exactly matching the rule.
- A single mask cannot duplicate: `nonzero_f` produces strictly increasing distinct coordinates (`nonzero.rs:8-43`), so `mask_assign` has no duplicate-winner cases; its prose "Repeated selected positions also follow..." (adv_indexing.rs:1733-1734) is vacuous and should be removed. The existing registry prose about 2-D broadcast duplicate winners (503-506) refers to general indexed assignment, not a single mask.

### 3.9 `mask_assign` (adjacent, for coordination)

- `mask_assign_f` (tensor/adv_indexing.rs:1671-1703): checks same device (1700), materializes the mask as owned `IxD` tensor (1701), calls `array_index_assign_f(tensor, mask_owned, value)` (1702); `mask_assign` unwraps (1825-1852). The mask is a boolean `ArrayIndexer`; mask axes match leading axes (`dm <= x.ndim`) with zero-size exception; 0-d mask declined (`UnImplemented`, docs 1715-1718; registry 644-646).
- Docs 1705-1746: correct order notice, correct mask nonzero mapping for rank ≥2, correct value rule (strict broadcast to selection shape, no enlargement), correct "borrowed mask copied once" (matches `array_index` boolean mask clone at `array_indexer.rs:417-431` + `nonzero_f`). Remove the vacuous duplicate-winner sentence (1733-1734). The `# Panics` (1798-1804) should distinguish 0-d mask decline (`UnImplemented`) from other mask errors; currently it does not mention 0-d.
- `array_index_assign` docs should link `mask_assign` as the mask setter; `mask_assign` already links `array_index_assign` (1817).

### 3.10 Errors and fallible entry points

- `array_index`/`array_index_assign` are panicking wrappers (`rstsr_unwrap` on the `_f` result, 907; 1300); `_f` and method `_f` forms are fallible. Panics = all errors from `_f`.
- Error kinds seen in source: `IndexError` (out-of-range integer/array entry, too many indices, multiple ellipsis, mask shape mismatch); `InvalidValue` (`Some(n)`, `AxesIndex::None`); `InvalidLayout` (index-array broadcast mismatch, value broadcast/selection mismatch, broadcasted destination); `DeviceMismatch` (index tensor or value on another device); `UnImplemented` (0-d boolean mask); plus device/kernel errors propagated from `array_index`/`array_index_assign` device calls. `# Panics` should state the conditions and that the error kinds are as listed (or at least the `UnImplemented` one, which users need in order to avoid it).
- Empty selection out-of-bounds: with a zero-size bulk, index entries are never resolved (499-503, 519-530), so `array_index(&a, ([], [123]))`-style keys with an out-of-range entry in the empty broadcast succeed (a deterministic refinement of NumPy's documented "undefined", `basics.indexing.rst:890-892`; see §7.5). Not yet listed in `# Panics`; should be stated under the index rules/Notes rather than as a panic.

### 3.11 Device support and read-back (factual)

- CPU serial, CPU rayon, CUDA and HIP implement `DeviceArrayIndexAPI`/`DeviceArrayIndexAssignAPI` (`device_cpu_serial/array_indexing.rs`; `feature_rayon/auto_impl/array_indexing.rs`; `crates-device/rstsr-cuda/src/adv_index_ops.rs`; HIP twin). No `# Device support` section exists on either anchor; there is no capability gap, so absence is defensible, but if runtime guidance is wanted: device index tensors are resolved **element by element** via `device.storage().get_index(offset)` (array_indexing.rs:79-84); CUDA/HIP `get_index` is a single-element D2H + sync, explicitly marked "per-element sync is debug-grade" (`crates-device/rstsr-cuda/src/device.rs:735-746`; HIP twin). Host lists and host index arrays avoid this. The batched `resolve_host_index_buffer_into` helper (140-158) is not used here (only `adv_indexing.rs:505, 1143`). Docs should not claim "all devices" as "efficient on all"; no hidden runtime work is otherwise done.
- `array_index` output allocation is always device-contiguous in `order` (566); `array_index_assign` never allocates a destination (only scratch/resolved index buffers, which are device storage).

---

## 4. Order classification (`RowMajor` vs `ColMajor`)

| Surface | Classification | Evidence / existing per-mode artifacts | Recommendation |
| --- | --- | --- | --- |
| `array_index` anchor | **4(b)** (with 4(c)-like arrangement qualifier) | Notice 622-628; `order_semantics` link 641; displaced-run placement and mask count-axis values are logical differences 630-640; per-mode example 816-842; RowMajor/ColMajor core tests in `mod device_order` (`test_array_index.rs:720-1170`; arrangement 916, mask orders 1088); registry 648-686 | Keep notice + link + per-mode example. Add a per-mode example for rank ≥2 mask count-axis value permutation (or state it and rely on existing order example + doc_draft); narrow D10 shape wording; state together-run arrangement (allocation order) explicitly as a qualified consequence (U15-style), not a value difference. |
| `array_index` basic-only / `()` | not order-dependent (view) | 562-564; tests 1374-1377, 1430-1435 | State "no array indexer → view; order does not affect a basic view" if useful; no separate notice. |
| `array_index_assign` anchor | **4(b)** | Notice 1021-1027; `order_semantics` link 1029; duplicate-winner rule 1032-1034 + §3.8; basic frontier 1043-1052; array-valued broadcast order dependence (984-988; `broadcast_layout.rs:31-83`; registry 501-503); per-mode examples 1124-1146 (duplicates) and 1152-1172 (basic frontier); registry 470-511 | Keep notice + link + both per-mode examples. Add one explicit sentence that array-valued value broadcast also follows the order (leading vs trailing alignment) and, if space allows, a per-mode acceptance example or doc_draft pair. Clarify "last write wins" = last bulk entry in device order (not "unspecified"). |
| `array_index_f` / `array_index_assign_f` / methods | minimal variants | `See also` anchors | No order content; link anchor. |
| `ArrayIndexer`, `ArrayIndexArgs` | type floor | `array_indexer.rs` | No order content; types are order-neutral. Device traits (`operators/adv_indexing.rs`) carry the `order: FlagOrder` parameter and trait-level description; leave to their owner. |
| `mask_assign` (adjacent) | 4(b) per its own docs | notice 1720-1728; examples 1746-1790; order value-mapping sentence 1730-1734; registry 503-506 | Already 4(b); remove vacuous duplicate sentence; coordinate cross-links. |

No per-mode example is missing at the anchor level under the campaign rule (both anchors already have RowMajor and ColMajor examples). The only gaps are coverage of the array-valued broadcast order difference and rank ≥2 mask value order; those are semantic-completeness recommendations, not missing notices.

---

## 5. `doc_draft` coverage

Files (unchanged):

- `rstsr-core/tests/doc_draft/indexing/test_array_index_doc.rs` — `doc_array_index` (start 1; `CATEGORY` import 7; `test_doc` 16-17 with `specify_test!`; registered in `rstsr-core/tests/doc_draft/indexing/mod.rs` 2-5).
- `rstsr-core/tests/doc_draft/indexing/test_array_index_assign_doc.rs` — `doc_array_index_assign` (same layout; `test_doc` 16; `mod.rs` 3).
- Adjacent: `test_adv_indexing_doc.rs`: `doc_mask_assign` 348-387 (3 examples incl. ColMajor rank-2 mask mapping).

Mapping of visible doc blocks to doc_draft coverage (all visible `rust` blocks are covered; hidden assertions/println differ only in TESTCFG/device setup):

| Visible block (HEAD) | `doc_draft` coverage | Notes |
| --- | --- | --- |
| `array_index` Ex host list 689-701 | `doc_array_index` 21-28 | exact values |
| `array_index` Ex tuple 703-713 | 30-36 | exact values |
| `array_index` OL block 731-753 | 93-128 (four form groups) | doc_draft additionally prints `Vec`/`AxesIndex::Vec` results and has repeated `let` bindings at 108-111 and 122-126 that rustdoc hides |
| `array_index` Elab Mixing 763-773 | 38-45 | |
| `array_index` Elab Boolean masks 782-793 | 61-70 | 1-D mask only |
| `array_index` Elab Placement 800-814 | 47-59 | |
| `array_index` Elab Row/Col 824-842 | 72-91 | both orders |
| `array_index` extra: None/Some(n) (`doc_draft` 130-134) | not visible | `None` new-axis result and `Some(n)` `is_err`; good broader coverage; also core test 462-474 |
| `array_index_assign` Ex host list 1088-1100 | `doc_array_index_assign` 21-30 | |
| `array_index_assign` Ex mask 1105-1117 | 32-41 | |
| `array_index_assign` Difference duplicates 1124-1146 | 88-107 (two order blocks) | visible block combines both orders in one rust block; doc_draft splits |
| `array_index_assign` Difference basic frontier 1152-1172 | 109-128 | |
| `array_index_assign` Difference rejection 1176-1184 | 130-134 | no output |
| `array_index_assign` OL block 1206-1227 | 49-86 (four form groups) | doc_draft prints each; includes Vec/AxesIndex spellings |
| `array_index_assign` extra: 1-D duplicate 43-46 | not visible | good broader coverage |

Gaps in doc_draft for recommended new/elaborated material:

- index-array **broadcast** example (`array_index`): not covered in doc_draft; covered in core unit test `test_array_index.rs:1411-1422` and core_func `1488-1505`.
- **rank ≥2 mask count-axis order** (`array_index`): doc_draft has only 1-D masks; core_func `test_boolean_mask_orders` and registry cover it. `mask_assign` doc_draft has a rank-2 mask Row/Col pair (test_adv_indexing_doc.rs:368-385) that could serve as a style model.
- **`()` empty index** (`array_index` and assign): not in doc_draft; core unit tests 462-474 (`array_index((), None, Ellipsis)` shapes and views) and assign core tests cover; add to doc_draft if `()` becomes a visible Call form.
- **`array_index_assign` value broadcast accepted** (e.g. `(2,1)`→`(2,3)` selection) and order-specific acceptance: not visible, not in doc_draft; unit test 1546-1552 and core_func `test_basic_*` cover pieces.
- **error-kind checks** (`UnImplemented` for 0-d bool, multiple ellipsis, `Some(n)`, `AxesIndex::None`): only `Some(n)` is in `doc_array_index`; no `should_panic`/`is_err` for the rest. Core_func tests cover `is_err`/error kinds (e.g. `numpy_differences.md:631-646`). Any new visible error/Notes claim should get a doc_draft `is_err` or a referenced core test.
- No test/build was run here, so "matches" is by inspection of printed values and assertions, not execution. Each file has a short draft-mapping header comment (e.g. `test_array_index_assign_doc.rs:1`), uses `CATEGORY` + `specify_test!`, and is registered in `rstsr-core/tests/doc_draft/indexing/mod.rs:2-5`; preserve those conventions when editing or adding twins.

---

## 6. O4 rewrite proposal (recommendations)

### 6.1 Pattern assignment

| Item | Primary | Secondary / notes |
| --- | --- | --- |
| `array_index` | **O4** (behavior-heavy; matches `overload-patterns.md` core table) | Not O2: element kinds + placement/mask/order rules are behavior-heavy and nonlocal. Not O3: exact signature table adds no useful info beyond Call forms (generic bounds are noise; tuple arity is 1..6). Ownership O5-like split (view vs owned Cow) is real but should live in the Call forms/Returns, not split the anchor. |
| `array_index_assign` | **O4** | Secondary O5 (destination-bound mutation; `&mut`, value cast/ownership, no result). Same rationale against O2/O3. |
| `array_index_f`, `array_index_assign_f`, all four methods | minimal variants | No Overloads/Call forms; `See also` anchors. |
| `ArrayIndexer`, `ArrayIndexArgs` | type floor | `ArrayIndexer` owns the per-axis variant kinds; `ArrayIndexArgs` owns the container field and accepts forms once, linking the anchor. |
| `ArrayAuxIndexer`, `DeviceArrayIndexAPI`, `DeviceArrayIndexAssignAPI` | minimal / trait floor (adjacent file) | Link anchors; leave to `adv_indexing` owner. |

There is no separate ownership-heavy anchor for these functions; a secondary `ownership=O5` label in the tracker notes is sufficient for `array_index_assign` (and optionally `array_index`'s view/owned split). Do not create O5 anchors unless the writer decides the view/owned split needs its own canonical treatment — that would duplicate Call forms and violate "exactly once".

### 6.2 Canonical Call forms (outer containers; once per anchor)

Proposed bullets for both anchors (adapt wording to the writer's house style):

1. **Single per-axis indexer**: any value convertible to `ArrayIndexArgs`, including one integer, range/slice, `Indexer`, `None`, or a host list/vector/array (which is **one** index array on the first axis). State that `None` = new axis, `Some(n)` rejected, `AxesIndex::None` rejected.
2. **Tuple of 1..=6 per-axis indexers**: `(i1, .., i6)`, each per-axis indexer; preferred form for mixed keys. Note the arity limit and that a host list inside a tuple is one index array; tuple elements are not nested forms.
3. **Explicit list**: `Vec<ArrayIndexer<B>>` (unlimited length; equivalent to tuple elements).
4. **`AxesIndex<ArrayIndexer<B>>`**: `Val` = one indexer, `Vec` = list; `None` rejected.
5. **Empty `()`**: whole-tensor basic index (view for `array_index`; ordinary `assign_f` for `array_index_assign`). Mention its difference from `None` and from `AxesIndex::None`.
6. **Result/mutation kind per form** (one sentence or Call-forms sub-bullets): for `array_index`: basic-only keys → borrowed `TensorCow` view; any array/mask → owned contiguous result in device order. For `array_index_assign`: all basic (incl. `()`) → `assign_f` destination-bound with order-frontier normalization; any array/mask → scatter with strict value rule; no scalar value overload (tensor view; Python shim accepts scalars via 0-d tensor).
7. **Device rule**: index tensors must be on the tensor's device (host lists need none); index entries may be negative and are resolved from the axis end; out-of-range → `IndexError`.

`array_index_assign` should state the value parameter role here or in Parameters: `value: impl TensorViewAPI<Type = U, Backend = B>`, cast `U → T`, destination-bound, broadcast to selection shape (strict for array path; order-frontier for basic path).

### 6.3 Parameters (per-axis indexer kinds; once per anchor)

`indexer` parameter should own the per-axis kinds (not a second outer-form list):

- **integer** (`isize`/`usize`/`i32`/`i64`/`u32`/`u64`): selects one element on one axis, axis dropped (`Select`); negative counts from the back; counts as advanced for grouping.
- **range/slice** (`a..b`, `SliceI`, `slice!` result): narrows one axis (`Slice`); non-advanced; base dimension.
- **`None`/`NewAxis`**: inserts a size-1 axis (`Insert`); non-advanced; `Some(n)` rejected.
- **`Ellipsis`**: fills missing axes with full slices; at most one; non-advanced; still separates advanced runs (including zero-width); non-array examples only where relevant.
- **host integer list/vector/slice/array** (`Vec`/`&Vec`/`&[T]`/`[T; N]`/`&[T; N]`): one 1-D index array, one axis; element type list; values cast to `isize` (unsigned cast caveat, §8 U1); non-empty/empty; negative allowed; participates in broadcasting.
- **host boolean list/vector/slice/array**: one 1-D mask; one axis; count dim; exact-or-zero-size axis rule; 0-d bool declined (`UnImplemented`).
- **integer tensor or view** (any rank ≥1; same device; strided/offset allowed): one axis; rank-dimensional bulk; 0-d integer tensor is a `Select` (basic, view path); negative entries allowed.
- **boolean tensor or view** (any rank ≥1; same device): consumes `rank` axes; count dim from nonzero in device order; exact-or-zero-size rule; 0-d declined (`UnImplemented`).
- **`ArrayIndexer`/`Indexer` values**: accepted explicitly; links to type docs.
- **Broadcast rule**: all index arrays broadcast together (trailing-aligned under RowMajor; order-specific alignment under ColMajor); incompatible shapes → error before any work; result bulk inserted at `consec` per §3.3.
- **`array_index_assign` value parameter**: tensor value (not scalar), `TensorViewAPI<Type=U, Backend=B>` on same device; cast to `T`; basic path uses order-frontier normalization; array path strict post-broadcast equality; empty selection accepts any broadcastable value and writes nothing; destination must not be broadcasted.

Keep detailed mask/placement/order/duplicate-write rules in the prose sections and elaborate examples; type docs own the variants (`ArrayIndexer`) and link anchors (avoid a third full enumeration). `ArrayIndexArgs` should document its one field and accepted outer forms (or link Call forms); fix the two omissions (`Vec<ArrayIndexer>`, `()`), and clarify host list = one index array. `ArrayIndexer` docs should also state that `OneDimIndex`/`OneDimBool` are the host-list carriers and carry the same semantics; `ArrayIndex*` entries are owned (passed index tensors are copied once).

### 6.4 Behavior examples that must stay (and additions)

`array_index`:

- Keep: host list one-array on axis 0; tuple zipped on two axes; mixing basic indexers with index arrays; 1-D boolean mask; placement (consecutive vs separated); RowMajor/ColMajor displaced-run shape/values. Drop OL syntax block (doc_draft retains spellings).
- Add: **broadcast** of differently-shaped index arrays (e.g. rows `[2,1]` + cols `[1,4]` → result `[2,4]`; core test 1411-1422 has a ready pattern); **rank ≥2 mask** under both orders showing count-axis value permutation (could be one block with Row and Col results, matching the Row/Col order example style). If this makes examples too numerous, fold the mask example into the order section (4(b) explicitly asks for per-mode examples) and keep the broadcast example in Elaborated.
- Keep `()` only if it stays a Call form; add a short example (`rt::array_index(&a, ())` is a view; `(None, 1)` vs `()`) or leave to doc_draft.

`array_index_assign`:

- Keep: host-list row assignment; mask row assignment; duplicate-winner Row/Col pair; basic frontier Row/Col pair; rejection-without-writing; (1-D duplicate extra can stay doc_draft-only).
- Add: value-broadcast example (`(2,1)` value → `(2,3)` selection) and, if prose states array-valued order-dependent broadcast, a per-mode acceptance/rejection pair or doc_draft pair (e.g. selection `(2,3)` with value `(2,)`: RowMajor rejects, ColMajor accepts; verify against `broadcast_layout.rs` and add doc_draft before publishing).
- Link `mask_assign` and `index_put`/`put_along_axis` in Related; mention `mask_fill` as scalar form.

Both anchors: put `# Call forms` immediately before `# Parameters`; order behavior sections before/within `# Examples` per campaign exemplar; keep `# Notes of API accordance` with corrected links/counterparts; complete `# Panics`; keep `# See also` with Similar/Related/Variants.

### 6.5 Wording corrections to carry into prose

1. ColMajor placement: don't say "Notice above"; put the rule in the order prose or point to the order section; narrow D10.
2. Mask match: "each mask axis size must equal the indexed axis size or be 0"; 0-d bool declined (`UnImplemented`).
3. Panics: add multiple ellipsis, `Some(n)`, `AxesIndex::None`, 0-d bool, broadcast/destination, empty out-of-range refinement; mention error kinds or say `_f` reports them.
4. Assignment value rule: add "for array-valued keys the broadcast follows the device order (leading vs trailing alignment)" and scalar-value ergonomics (`from_scalar`; Python shim accepts scalar).
5. Duplicate winner: "the last bulk entry in the device default order wins; base positions are disjoint; deterministic even on parallel devices" (don't imply scheduling order).
6. `z[()] <- [1]`: qualify with 0-d `z`; align with registry item 2.
7. Do not claim RSTSR rejects "grouped (parenthesized) index tuples" as a NumPy difference: NumPy has no parenthesized grouping syntax; a nested tuple is coerced to a 2-D array-like, which RSTSR simply does not accept as a Rust key (and the Python shim rejects non-NumPy-array index items). See §7.3.
8. If `# Notes` mentions NumPy write order, use "under RowMajor matches NumPy's usual C-order result (NumPy documents no guarantee for advanced-assignment iteration order; see registry and §7.2)".

---

## 7. NumPy / Array API evidence and registry actions

Evidence sources: `~/Git-Others/numpy` v2.5.2 docs/source (`doc/source/user/basics.indexing.rst`, `numpy/_core/src/multiarray/mapping.c`, `numpy/lib/_function_base_impl.py` / `fromnumeric.py`, `item_selection.c`), Array API 2024.12 `indexing.rst`, and installed NumPy 2.5.4 probes.

### 7.1 Confirmed correspondences (no action beyond existing registry)

- Advanced indexing copies (`basics.indexing.rst:286`); OOB array entries raise `IndexError` (315-324); index arrays broadcast and result shape is broadcast shape (329-338); negative indices count from the back (documented in basic indexing; source) — all match RSTSR docs and code (614-615, 608-609, 105-108).
- Masks as `nonzero` coordinates (476-486, 505-511); mask axes exact match; NumPy's actual zero-size acceptance matches RSTSR's `== axis_size || == 0` rule (probes in §D8; source HAS_BOOL 470-500 + generic nonzero path 541-560). Docs should add the zero-size exception.
- Placement rule (646-665) matches RowMajor branch (386-404, 507-515); RSTSR's integer-counts-as-advanced matches NumPy's `x[arr1, :, 1]` note (651-665).
- 0-d bool nonzero exception (888-889) matches RSTSR's `UnImplemented` decline (array_indexing.rs:266-268).
- Empty tuple/0-d rules (879-881): NumPy `x[()]` returns scalar on 0-d and view on positive rank; RSTSR `()` on 0-d is a 0-d tensor view (not scalar) and on positive rank a view — a tensor-vs-scalar representation difference (existing RSTSR convention; registry 571-579); no new claim needed except avoid implying scalar return.
- Writer's `array_index` Notes claims on Array API (846-849): standard defines reduced integer-array form; mixing slices with index arrays is unspecified — confirmed (`indexing.rst:186-219`, with 0-d integer counted as integer, duplicate gather unspecified order at 208, duplicate assignment unspecified at 211). Note Array API *also* defines boolean indexing (221-245, row-major, dims equal or 0, 0-d bool allowed at 245); `array_index`'s Notes mentions only the integer form. Current wording is accurate ("accepts that form as a special case; mixing slices ... implementation-defined"); optionally mention the boolean form and RSTSR's 0-d-bool difference for completeness. RSTSR `array_index_assign` with masks is covered by Array API's `x[mask] = value` form (Array API allows 0-d bool here; RSTSR declines 0-d bool for array-valued mask assignment — registry 644-646).
- Duplicate gather order: Array API leaves gather duplicate order unspecified (208) and RSTSR deterministic; no claim in docs; okay.

### 7.2 Duplicate-write parity claim (registry; potentially docs)

- RSTSR code/docs rule (§3.8) is verified. Registry `numpy_differences.md:472-473, 479-482` says "the value written last wins, in C (row-major) order" and "exactly NumPy's C-order last-write-wins under RowMajor". NumPy's own indexing docs explicitly say: "For advanced assignments, there is in general no guarantee for the iteration order. This means that if an element is set more than once, the final result is not predictable" (`basics.indexing.rst:876-878`). My 2.5.4 probes observed C-order last-wins for 1-D and 2-D duplicate indices, but that is an implementation observation, not a documented NumPy guarantee.
- Recommend: registry numpy entry be reworded as observed behavior ("NumPy's current implementation visits in C order; documented as no guarantee"); RSTSR's rule remains intentional and deterministic. This matters because the campaign should not encode an unsupported NumPy contract. Registry line 584 already notes the write-order paragraph qualifies the earlier "matches NumPy" wording; tighten the entry header bullets too.
- `np.put`: NumPy's `np.put(a, ind, v)` is a **flat** take/put with `mode` and cyclic repetition of a shorter `v` (`fromnumeric.py:489-535`; `item_selection.c:384-500`: sequential, repeats `v`; last occurrence wins in `ind` order, but `mode` can clip/wrap and target is flattened). RSTSR has no `np.put` spelling; closest are `index_put` (flattened? — check its docs; not these anchors), `put_along_axis` (registered separately) and `array_index_assign` (NumPy `__setitem__` counterpart, not `np.put`). Current Notes correctly cite `__setitem__`/`__getitem__`, not `np.put`. If the writer adds `np.put` as a "similar function", state the differences (no `mode`, no cyclic repeat of `value`, target is not flattened, broadcast rule) or omit it. I found no `np.put` mention in these anchors (good).

### 7.3 Grouped ("parenthesized") index tuples — registry and Notes are unsupported

- Registry `numpy_differences.md:448-468` claims: "numpy: `x[1:3, ([0, 1, 2], [0, 2, 1])]` groups index arrays into one advanced indexer" and "rstsr: ... Grouped ('parenthesized') index tuples are still not supported and raise `UnImplemented`." Neither side is supported by the evidence:
  - NumPy 2.5.2 `basics.indexing.rst` contains no "parenthesized"/"grouped index tuple" concept (grep found none); in a probe, `x4[1:3, ([0,1,2],[0,2,1])]` (x4 shape (4,3,3,3)) returns shape **(2,2,3,3,3)** and is exactly equal to indexing with a 2-D integer array key `np.array([[0,1,2],[0,2,1]])` — i.e. the inner tuple is coerced to an array-like 2-D index array on one axis, not grouped into one advanced indexer. The zipped ungrouped form `x4[1:3, [0,1,2], [0,2,1], :]` has shape (2,3,3). So NumPy has no grouping syntax there; the example does not demonstrate grouping.
  - RSTSR's Rust key types do not accept nested tuples/arrays: tuple impls require each element `TryInto<ArrayIndexer<B>>` (`array_indexer.rs:545-573`), and no conversion exists for a nested tuple or nested array; this is a **compile-time** Rust type error, not an `UnImplemented` runtime error. There is no `UnImplemented` path for grouped tuples in `array_indexing.rs` (only 0-d bool, `bool_scalar_declined` 10-18). No test in `numpy_array_index`/`custom_array_index` mentions grouping (`grep` across `test_array_index.rs` found none); the registry's cited test rows do not cover it.
  - Python layer: `parse_key` accepts index elements only if they extract as `NativeArray`; a Python list/tuple element is rejected with `TypeError` ("invalid index element of type list/tuple") (`crates-interop/rstsr-faer-py/index/src/indexing.rs:71-96`), not a grouped-tuple path and not `UnImplemented`.
- Recommendation: remove the grouped-tuple clause from `array_index` Notes (852-854) and `array_index_assign` Notes (1234-1235). Revise or delete `numpy_differences.md:448-468` (and re-check tracker rows that reference it). If the writer wants to document multi-dimensional index arrays, say: "an integer tensor of rank k consumes one axis and contributes a k-dimensional broadcast block" (supported; examples/test 1411-1422, 1388-1390), and that a nested Python tuple in Rust is not accepted (if mentioned at all, as a Rust-ergonomics note, not a NumPy difference).

### 7.4 Links

- `https://numpy.org/doc/stable/reference/arrays.indexing.html#advanced-indexing` (used at `array_index` 850, 871; assign 1233, 1264; `mask_assign` 1810 has `#boolean-array-indexing`) returned **HTTP 404** in this environment (`web_fetch`, prior probe). The current NumPy docs page is `https://numpy.org/doc/stable/user/basics.indexing.html` (with `#advanced-indexing` / `#boolean-array-indexing` anchors on that page). Since these anchors are being reworked, update the links on touched lines; do not mass-rewrite other files. Note the stable URL can change; the local docs/source path is `doc/source/user/basics.indexing.rst` (there is no `doc/source/reference/arrays.indexing.rst` in 2.5.2).
- Array API link `https://data-apis.org/array-api/2024.12/API_specification/indexing.html` is the 2024.12 spec; local checkout `~/Git-Others/array-api/spec/2024.12/API_specification/indexing.rst` confirms line references (integer form 186-219; boolean 221-245).

### 7.5 Empty broadcast / out-of-bounds entries

- NumPy docs: when an empty index result has an out-of-range individual index, whether `IndexError` is raised is undefined (`basics.indexing.rst:890-892`; example `x[[], [123]]`). Probe 2.5.4 accepted `x[[], [123]]` (shape (0,)); RSTSR deterministically accepts and never resolves entries when `bulk_size == 0` (array_indexing.rs:499-530; unit tests for empty selection 1573-1582; core tests self-referential `test_empty_fancy_index` 93-115). RSTSR's deterministic refinement is an intentional strictness/behavior choice; consider adding a line to the existing "empty broadcast" registry entry (or extending the assignment-broadcast entry) if the writer states "empty keys accept out-of-range entries" in docs. Do not claim NumPy guarantees it.

### 7.6 Full-rank boolean-mask assignment and other derived-setter nuances

- NumPy has a special path for a **full-rank** boolean mask (`mask_assign` equivalent): RHS must be 0-D scalar or 1-D of broadcastable count (2-D RHS raises `TypeError: NumPy boolean array indexing assignment requires a 0 or 1-dimensional input`, `mapping.c:1125-1210`, 0/1-D check at 1142; C order at 1910). A partial-rank mask (`mask.ndim < x.ndim`) uses general broadcasting; rank-adding leading units accepted (probe `(1,6,2)` accepted for selection `(6,2)`).
- RSTSR's `mask_assign` routes all cases through `array_index_assign`'s strict array-valued rule: full-rank mask selection is `(count,)`, so a 2-D RHS is rejected (broadcast rank-shape mismatch) and `(1,)` broadcasts; partial-mask rank-adding units are **rejected** (strict, no frontier strip) where NumPy accepts. This is covered by registry item 3 (`numpy_differences.md:580-584`, mentions `mask_assign`) for the strict rule; the full-rank 0/1-D-only special case is not separately registered but yields rejection in both systems for 2-D RHS (error kind/mechanism differs). If `mask_assign` docs claim "NumPy `x[mask] = value`" without qualification, coordinate with the adv_indexing owner / registry owner; do not overclaim parity in `array_index_assign` Notes.
- `mask_assign` duplicate sentence: vacuous (§3.9), remove.
- `np.put` and `index_put` duplicate semantics: `put_along_axis` is already registered separately (`numpy_differences.md:597+`); leave.

### 7.7 Scalar RHS and `from_scalar`

- NumPy accepts Python/NumPy scalars for advanced and mask assignment (`a[[0,1]] = 5`; `x[mask] = 5`; probes). RSTSR Rust API takes a tensor view; Python shim handles scalars by wrapping in a 0-d tensor (`setitem_array_scalar`, shim 339-356). This is a Python/Rust API-shape difference, not a NumPy parity gap in the Python layer. Registry has no scalar entry; docs should say "`value` is a tensor view; use `from_scalar` for a scalar in Rust (the Python binding accepts Python scalars)" if helpful, or leave implicit. If a semantic review treats this as a divergence, register it in `PHASE3-C2-NOTES`/decision log rather than inventing a NumPy difference.

### 7.8 Array API notes

- `array_index` Notes (846-849) accurately says the standard defines the reduced integer-array form and leaves mixed slices implementation-defined. It omits that Array API 2024.12 also specifies boolean indexing: a single boolean mask is the sole index, dimensions must equal or be 0, 0-d bool selects 0 or 1 elements, row-major order, duplicate assignment order unspecified (`indexing.rst:221-245`). Since RSTSR supports masks and their 0-d behavior differs (declined), the Notes could mention it; not required for accuracy of the existing sentence.
- Array API 2024.12 `indexing.rst:186-219`: 0-d integer is an integer (201); duplicate gather order unspecified (208); duplicate assignment order unspecified (211). Matches the RSTSR/registry framing that NumPy/API don't guarantee duplicate order; RSTSR defines it.

### 7.9 Registry/doc action summary (report only; no edits by scout)

| Item | Location | Recommendation |
| --- | --- | --- |
| Grouped/parenthesized tuple entry | `numpy_differences.md:448-468`; Notes `array_indexing.rs:852-854, 1234-1235` | Remove/clarify claim; no NumPy grouping; RSTSR nested tuple is a type error, not `UnImplemented`; audit cited test rows |
| Duplicate-write "exactly NumPy C-order" | `numpy_differences.md:472-482` (and 584) | Reword NumPy side as observed/implementation-defined; keep RSTSR deterministic winner rule; reference `basics.indexing.rst:876-878` |
| Mask exact-match zero-size exception | `numpy_differences.md:458-459` (already right); anchors 608, 777-779, 862 | Add "equal or 0" to anchors' mask prose/Panics |
| Empty broadcast OOB | `numpy_differences.md:890-892` is NumPy docs; RSTSR behavior registry assignment-broadcast section 492-511 | Optionally register deterministic RSTSR acceptance; do not claim NumPy guarantee |
| Full-rank mask 0/1-D RHS | `numpy_differences.md` around boolean/assignment entries; `mask_assign` docs | Register/qualify if parity language expands; coordinate with adv_indexing owner |
| Scalar RHS | none | Optional Notes/Parameters sentence; not necessarily a NumPy-differences entry |
| `mask_assign` duplicate sentence | `tensor/adv_indexing.rs:1733-1734` | Remove (single mask cannot duplicate) |
| Stale operator module header | `operators/adv_indexing.rs:1-4` | Fix separately in adv_indexing batch |
| NumPy links 404 | `array_indexing.rs:850, 871, 1233, 1264` (and `mask_assign` 1810) | Update touched anchors to current `user/basics.indexing.html` anchors |
| `z[()] <- [1]` imprecision | `array_indexing.rs:1245-1248`; registry 571-579 | Clarify 0-d `z`; align both texts |
| "shape differs exactly when apart" | `array_indexing.rs:635-637`; `numpy_differences.md:666-672`; `order_semantics.md:77-79` | Narrow to placement/logical result; note coincident-shape corner |
| Array-valued broadcast order dependence | `array_indexing.rs:1031-1052`; registry 501-503 | Add sentence to order/Notes; doc_draft per-mode acceptance if claimed |

---

## 8. Open uncertainties and limitations

U1. **Unsigned index wrap.** Host integer scalars/lists and integer tensor entries are `isize`; unsigned Rust inputs are cast with `as isize` (`array_indexer.rs:179, 209`). `u64::MAX`/`usize` > `isize::MAX` wraps to negative and then resolves from the back. This is pre-existing across `Indexer` conversions; not documented and not tested. Confirm whether to document as a Rust conversion caveat or leave alone before adding any "out-of-range raises `IndexError`" absolute statement (an unsigned value in `(isize::MAX, u64::MAX]` may select a valid negative index instead of raising).

U2. **Shape-vector coincidence (D10).** My derivation from `out_shape` insertion (509-515) gives equal shape vectors for displaced runs when block extents match; no test covers such a case (`core_func` tests use distinct extents). Semantic reviewer should confirm before the writer narrows the shape claim; alternatively keep the wording "placement differs" and drop the "exactly when" clause.

U3. **Array-valued order-dependent broadcast examples.** `broadcast_layout.rs:31-83` implies `(2,3)` selection with value `(2,)` is rejected under RowMajor and accepted under ColMajor; registry 501-503 asserts this; I did not find a test that pins the exact pair for array-valued assignment (core tests cover the basic path and strict rejection). Verify with a doc_draft test before publishing a per-mode acceptance example; otherwise state the mechanism without an example.

U4. **Full-rank boolean-mask RHS parity.** NumPy's 0/1-D-only rule (`mapping.c:1125-1210`) is stricter than "strict post-broadcast equality"; RSTSR's general rule rejects most 2-D values too, but edge cases (e.g., a 2-D value that could broadcast to `(count,)` such as `(1, count)` or `(count, 1)`) differ in mechanism/acceptance. I did not run an RSTSR probe; verify before making any "matches NumPy" blanket statement for `mask_assign`/mask-valued `array_index_assign`. Registry item 3 already qualifies rank-adding units.

U5. **0-d bool in Array API vs RSTSR.** Array API allows 0-d bool (245); RSTSR declines for array indexing/array-valued mask assign (`UnImplemented`) but accepts for `mask_select`/`mask_fill`. Current `array_index` Notes says only "not a zero-dimensional boolean" without saying it's a NumPy/API divergence; registry 631-646 records it. Confirm whether Notes should explicitly name the divergence (recommended: yes, concise).

U6. **`np.put`/`np.put_along_axis`/`index_put` positioning.** I verified `np.put`'s flattened/cyclic/`mode` semantics only at the doc/source level; if the writer adds a "Similar function" row, verify `index_put`'s flattening behavior from its own docs first. Not part of these two anchors' current claims.

U7. **`raw_mut`/device preconditions not exposed in anchor docs.** `DeviceArrayIndexAssignAPI` has direct-call alias/layout preconditions (operators/adv_indexing.rs:268-272) that are irrelevant to safe anchor users (tensor level validates); anchor docs should not expose them. If the device trait docs are later authored, they own those preconditions. No action for `array_index`/`array_index_assign` prose.

U8. **Doc_draft execution.** All coverage findings are by inspection; I did not run `cargo test --doc` or the doc_draft harness (read-only scout). The writer/main validation must rerun doc_draft + doctests after the rewrite, especially if visible blocks are merged/split (the existing doc_draft asserts exact formatted output; split Row/Col blocks must match `format!` strings, e.g. `"[[ 4 3]]"` vs `"[[ 4 2]]"` for assign 1135/1145).

U9. **Working-tree concurrent edits.** I did not review the writer's partial edits to `array_indexing.rs` (working tree 1522 lines at last check, with the writer already moving per-axis kinds into Parameters and replacing Overloads Table/List with Call forms). This report intentionally pins HEAD; the writer should re-check line references against its own current file and treat D1-D15 as baseline findings, not a diff review.

U10. **HIP runtime.** I verified the HIP kernel source mirrors the CUDA scatter structure (`rstsr-hip/src/kernels/fancy_index.rs:375-432`, `adv_index_ops.rs:588-623`) but did not build/run HIP or CUDA. The duplicate-winner rule is established by CPU serial + CUDA/HIP source; runtime confirmation on GPU is a main/validation item, not a scout claim.

---

### One-line summary for the writer

Both anchors are behavior-heavy **O4** (assign also secondary ownership O5): keep one Call-forms section (single indexer incl. host list, tuple 1..6, `Vec<ArrayIndexer>`, `AxesIndex`, `()`), move per-axis kinds into Parameters, drop Overloads Table/List and syntax-only snippets, add broadcast and rank-2-mask examples, complete Panics, fix the mask zero-size exception, the shape/order overstatement, the `Some(n)`/`AxesIndex::None`/multiple-ellipsis gaps, and the grouped-tuple claim; duplicate winner = last bulk entry in device default order (deterministic, base-disjoint); `z[()] <- [1]` needs the 0-d `z` qualifier; update the broken NumPy links on touched anchors.

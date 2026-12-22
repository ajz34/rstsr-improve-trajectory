# PHASE3-C3-SCOUT-E — operators + map_elementwise

Scout report for C3 writer (`.agents` skill `api-doc-conventions`, brief
`PHASE3-C3-SCOUT-BRIEF.md`). Scope: `rstsr-core/src/tensor/operators/*` and
`rstsr-core/src/tensor/map_elementwise.rs`, including their `doc_draft`
coverage, `numpy_differences.md` / `doc_coverage.csv` rows, and the operator
sections of `src/docs/api_specification.md` only as cross-references.

**Snapshot (source-derived; no RSTSR build or test was run):**

- Repo `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp`, HEAD
  `1f5c49fc`; operator survey at 2026-12-18 ~22:45 UTC, map live-check and
  report finalized ~22:50 UTC.
- At snapshot time **no file under `tensor/operators/` was modified** by C3
  (`git status --short` clean for that directory). All operator line numbers
  below are HEAD `1f5c49fc` and are stable.
- `tensor/map_elementwise.rs` and `tests/doc_draft/utility/test_map_doc.rs`
  were **being edited concurrently by the writer** (`map_elementwise.rs` 873
  lines vs 730 at HEAD; diff +317 lines; `test_map_doc.rs` 129 lines vs 64 at
  HEAD). The map survey below reflects that live worktree state; **re-grep map
  line numbers before citing them**. The operator findings are unaffected.
- Reference checks: NumPy pinned checkout `~/Git-Others/numpy` at
  `48fecee545` ("REL: Prepare for the NumPy 2.5.2 release"); local probes used
  installed **NumPy 2.5.4** (`python3`); Array API 2024.12 stubs at
  `~/Git-Others/array-api/src/array_api_stubs/_2024_12/` (repo HEAD
  `ff497ed8`). A `rustc` release-mode probe confirmed primitive shift
  semantics (see §7). No GPU run was possible; GPU facts are read from
  `crates-device/rstsr-cuda` and `crates-device/rstsr-hip` (HIP `src/` is a
  symlink farm over CUDA for these op files), and are marked "source-derived".

---

## 0. Executive summary (for the writer)

1. **Tracker conflict.** `doc_coverage.csv:63` marks `tensor/operators/` `done`
   "via module docs per policy §9 (macro-generated surface)", and `:64` marks
   `map_elementwise.rs` `done`. In fact: only `clip`, `where`, and the
   `pack_tri`/`unpack_tri` family have item-level anchors; all `op_binary_*`,
   `op_unary_*` generated free functions have either only a shared generic
   docstring (arithmetic `op`/`op_f`) or **no docstring at all**
   (`op_binary_assign`, `op_binary_common`, `op_unary_common`,
   `op_unary_arithmetic`); none of the operator module docs have
   `# Notes of API accordance` or `# Device support`; only `clip`/`where` have
   any accordance notes. §9 requires the `rt::` free functions and methods to
   be anchors; §9's exemption is for the **trait files / generated traits**.
   C3 must either (a) strengthen module docs into family anchors + add
   item-level docs for the high-value anchors and record that decision in the
   tracker, or (b) generate per-item docs for all `rt::` functions (very large).
   Recommendation in §8.
2. **Must-fix factual defect:** `op_clip.rs:436–437` claims NumPy's
   bound-less `clip(a)` raises `ValueError`. **False for NumPy 2.5.2/2.5.4**:
   `np.clip(a)` and `np.clip(a, None, None)` return an identity copy (the C
   `PyArray_Clip` raises, but the ndarray method path in `_methods._clip`
   returns `um.positive(a)` before calling C). The same stale claim appears in
   `numpy_differences.md:769–770` and `test_clip.rs:12, 192`.
3. **Unregistered differences found (tracking gaps):** integer `rt::rem`
   keeps Rust **dividend** sign on every device (NumPy/Array API require
   divisor sign); integer `rt::div`/`ext_div` truncate and return integers
   (NumPy `divide`/Array API `divide` return floating for integer inputs);
   ordinary `shl`/`shr` follow Rust masking/overflow semantics (release masks,
   debug panics) while `ext_shl`/`ext_shr` and NumPy/Array API return 0 /
   saturate; CPU vs CUDA `log_add_exp` promotion differs (CPU promotes, CUDA
   supports same-dtype f32/f64 only); `%=`/consuming float remainder diverge
   on CPU vs GPU (already tracked) but the integer-sign part is not tracked;
   `where` rejects bool scalars (not tracked); `clip` is real-only (no
   complex/bool tensors) and has no fmax/fmin counterpart.
4. **Order classes:** `clip`, `where`, `mapb`/`mapvb`, `pack_tri`/`unpack_tri`
   (+ `_with_output`) are **(b)**. Unary maps (`map`/`mapi`/`mapv`/`mapvi`) are
   **(a)** — the writer already added the exact sentence; `mapb` likewise now
   has the warning and per-mode examples. `clip` still lacks a per-order
   example in `doc_draft`; `unpack_tri` and the `*_with_output` anchors lack
   per-order examples. Binary arithmetic/assign/common families are (b) when
   they broadcast, but currently only have module-level order prose.
5. **Map status (live):** the writer has already added full anchors for
   `map` (a), `mapi` (a) and `mapb` (b) with Parameters/Returns/Device
   support/Panics/Examples/See also, minimal-plus docs for `mapv`/`mapvi`/
   `mapvb` (with `T: Clone` notes; these were see-also-only at the 22:46
   snapshot and were expanded while this report was being written), plus
   `doc_map` dtype and `doc_mapb` per-order tests. Remaining map gaps are
   small: `*_fnmut` forms are one-liners, `mapi` broadcast-layout panic has no
   doc_draft twin, and the device list in `# Device support` omits the BLAS
   device crates. `doc_map`'s `mapv` example is executable coverage of a
   minimal-plus variant (allowed by the overload reference; decide whether to
   keep a visible micro-example).

---

## 1. Inventory

Legend: **anchor** = full item docstring; **minimal** = summary + See also;
**shared** = one generic docstring shared by macro-generated fns; **none** =
no `///` on the item (rustdoc shows no description); **module** = documented
only in the file's `//!`; **na** = internal/device helper.

### 1.1 `tensor/operators/mod.rs` (35 lines)

- `//!` 1–11: lists arithmetic/unary/comparisons/bitwise, names
  `duplicate_item` / `trait_unary!`, points at device traits in
  `crate::operators`, and states the `%`-is-matmul surprise (10–11).
- `pub mod` 13–21; `pub mod exports` 23–35 re-exports all free functions and
  traits (used by the prelude).
- Role: module header only (`doc_coverage.csv:80` says `na`/done, "anchors
  come in batch 5"). No change strictly required beyond linking new anchors.

### 1.2 `op_binary_arithmetic.rs` (1555 lines) — native arithmetic & bitwise

- Module `//!` 1–102: families and broadcast 1–8; call-form list 9–14 (see
  defect D-AR-1 about `%` in the list); generation note 16–17; `%` warning div
  19–28; remainder/division notes 30–36; `ext_*` pointer 38–43; examples
  45–102 (`rt::add/sub/mul/div/rem`, broadcast, `&b % &a` vs `rt::matmul`).
- Generated traits `TensorAddAPI` … `TensorShrAPI` (10 ops) at 109–131:
  **none**.
- Free functions `op_f`/`op` for 10 ops (20 fns) at 146–181: **shared**
  generic docstrings (146–151, 172–175) referring to the module.
- Inherent `TensorBase` methods `op`/`op_f` for 10 ops (20 methods) at
  183–213: **none**.
- Rust binary ops (`+ - * / & | ^ << >>`, **not** `%`) via `impl_core_ops`
  219–260 for `&TensorBase`, `TensorView`, `Tensor`, `TensorCow`: **none**.
  Note `rem` is deliberately commented out at 225.
- Borrowed/view tensor–tensor impls (`TensorOpAPI<&TensorAny>`) 266–356:
  broadcast at 309–310 against `default_order`; output layout at 312–316
  (process-wide C/F, else binary default-order rule).
- Consuming tensor–tensor impls 358–683 (left consume 358–422, right consume
  425–475, view combos 477–539, both owned 526+, scalar RHS via
  `TensorOpAPI<TB>` at 1004–1113); `rem` **is** in the scalar RHS
  `TensorOpAPI` table (1010) but **not** in `impl_core_ops` (225).
- `_with_output`/`_with_output_f` free fns for 10 ops (20 fns) 685–776:
  **none**; checks at 718–734 (same device, `!is_broadcasted`, both operands
  broadcast to the destination, destination shape equals the broadcast shape).
- Scalar LHS (`scalar op &tensor`, 21 scalar types) 782–995: **none**; full
  op table for ints (`impl_arithmetic_scalar_lhs_all`, 936–948; includes
  `rem`), bool bitwise only (950–955), floats/complex arithmetic only
  (957–975; includes `rem`); scalar list 972–995. `T: From<$ty> + Op<T>` at
  787.
- Scalar RHS `TensorOpAPI<TB>` for `&TensorAny`, `TensorView`, `Tensor`,
  `TensorCow` 1004–1113: **none**; `T: From<TB> + Op<T, Output = T>` and
  `TB: num::Num` (1021–1029).
- Internal tests 1119–1555.

### 1.3 `op_binary_assign.rs` (339 lines) — in-place

- Module `//!` 1–54: broadcast RHS against destination (6–8); `%=` warning div
  11–22 (float fmod on CPU; int `/=`/`%=` panic on zero and MIN/-1 debug and
  release); example 24–54.
- Traits 58–79 (10 ops + `_f`): **none**.
- Free fns `add_assign`…`shr_assign` (+ `_f`), 20 fns 81–119: **none**.
- Rust assign ops `+=` … `>>=` for `TensorAny` 121–144: **none**.
- Impls 146–235: `&mut TensorAny` ← `&TensorAny` (163–190; device 177;
  `!is_broadcasted` 179; RHS broadcastable to dest 182–185), owned RHS
  193–211, scalar RHS `TB: num::Num` 214–234 (`TA: Op<TB>` so scalar type
  must match the destination element type exactly).
- Tests 237–339.
- **No inherent/trait methods**: only free fns and Rust `+=`-family operators.

### 1.4 `op_binary_common.rs` (540 lines) — `ext_*`, math, comparisons

- Module `//!` 1–76: families 1–8; comparisons return bool and comparison
  operators are not overloaded 10–12; generation note 13–17; `pow` paragraph
  19–24; `ext_*` paragraph 25–36; examples 38–76.
- Traits 80–116 (24 families): **none**.
- Borrowed/view impls 148–209; scalar RHS 211–248; scalar LHS 250–287
  (`TA: num::Num`); **no owned-operand impls** and no `_with_output`.
  Tensor–tensor broadcast/layout 164–178: broadcast against `default_order`;
  output layout is the common `layout_for_array_copy` candidate if both agree,
  else C/F by default order. Scalar forms use `layout_for_array_copy(...,
  TensorIterOrder::default())` (K) and cannot broadcast-fail (225, 263).
- `func_binary!` 294–326 generates free fns with **no docstrings**;
  instantiations/aliases 328–355:
  - primary 24 ops (`atan2`, `copysign`, `equal`, `floor_divide`, `greater`,
    `greater_equal`, `hypot`, `less`, `less_equal`, `log_add_exp`, `maximum`,
    `minimum`, `not_equal`, `pow`, `nextafter`, `ext_add`, `ext_sub`,
    `ext_mul`, `ext_div`, `ext_bitand`, `ext_bitor`, `ext_bitxor`, `ext_shl`,
    `ext_shr`) × `_f` = 48 fns;
  - aliases 6 × 4 = 24 fns: `eq`/`equal_than`, `lt`/`less_than`,
    `gt`/`greater_than`, `le`/`less_equal_to`, `ge`/`greater_equal_to`,
    `ne`/`not_equal_to` (each with `_f`);
  - `pub use func_binary::*` at 357.
- Internal tests 361–540 (includes `ext` shift out-of-range cases ~510–539).

### 1.5 `op_unary_common.rs` (316 lines) — unary math/queries

- Module `//!` 1–40: op list 1–11; "Most functions require float or complex
  dtypes" 13–14 (imprecise, see D-UN-1); `signbit` IEEE note 16–18; examples
  20–40.
- `trait_unary!` 61–88 generates trait + free `op_f`/`op` (34 ops) with **no
  docstrings**; trait/op rows 90–130.
- Impls 139–246: borrowed `&TensorAny` 182–202 (layout K at 194), view
  205–215, owned `Tensor` 218–245 (in-place only when `TOut = T`, 222; owned
  broadcast falls back to fresh output 226–231).
- Ops (34): `acos, acosh, asin, asinh, atan, atanh, ceil, conj, cos, cosh,
  exp, expm1, floor, inv, log, log1p, log2, log10, reciprocal, round,
  signbit, sin, sinh, square, sqrt, tan, tanh, trunc, is_finite, is_inf,
  is_nan, abs, real, imag, sign, ext_neg` (rows 94–130).
- **No inherent methods**; no `_with_output`; no owned output-different forms
  (see §2.7). Tests 251–316.

### 1.6 `op_unary_arithmetic.rs` (302 lines) — `neg` / `not` / `positive`

- Module `//!` 1–19: `neg` (`-`), `not` (`!`, bool/int), `positive`
  (identity, no Rust operator); example 10–19.
- `duplicate_item` trace 23–38; free fns 40–64 (`neg`/`neg_f`, `not`/`not_f`,
  `positive`/`positive_f`): **none**; inherent methods 66–89 (only `neg` and
  `not`; `positive` has none): **none**.
- Rust ops `-`/`!` 91–124; impls 126–195 (`neg`/`not`: borrowed 138–156,
  view, owned in-place with broadcasted fallback 173–194); `positive` block
  197–254 (borrowed copies 206–226; view copies 229–239; owned returns
  `self` with no copy 242–253). Tests 256–302.

### 1.7 `op_clip.rs` (480 lines) — anchor present

- Module `//!` 1–3 (anchor pointer only).
- `ClipSide` 9–22; `ClipSideArg` 24–45; `Option<TA>` impl 47–64; `ClipScalar`
  trait + closed impl list 66–87 (`bool, i8, i16, i32, i64, u8, u16, u32,
  u64, f32, f64`); blanket scalar impl 89–104; `&TensorAny` impl 106–122;
  `TensorView` impl 124–139; `ClipArgs` 141–152 + `From<(LO,HI)>` 154–158;
  `TensorClipAPI` 166–179 (impl for `&TensorAny` 183–298); `ClipDim` 181;
  layout helper `layout_for_clip_output` 304–321; fallible `clip_f` 470–478
  (**minimal**); anchor `clip` 324–468:
  - title/intro 324–347; warning div 336–347; `# Parameters` 349–355;
    `# Returns` 356–359; `# Examples` 361–389; `# Overload List` 391–421
    (duplicates Parameters and repeats example); `# Notes of API accordance`
    423–437; `# Panics` 439–445; `# See also` 447–467 (`Similar function from
    other crates/libraries`, `Related functions in RSTSR`, `Variants of this
    function`). **No `# Device support`.**
- Concurrency/aliasing checks: device 220–226; broadcast 228–244; output
  layout via `layout_for_clip_output` 244; dispatch 253–294.

### 1.8 `op_where.rs` (403 lines) — anchor present

- Module `//!` 1–3.
- Layout helpers 12–41 (`layout_for_select_output` 12–31; `select_layouts`
  35–41: three-way broadcast); `TensorWhereAPI` 49–60; impl for
  `&TensorAny<bool>` × `&TensorAny` × `&TensorAny` 62–102; view delegations
  104–130; scalar `x` 132–168; scalar `y` 170–206; anchor `r#where` 212–384
  (warning 222–233; intro/order text 212–233; `# Parameters` 235–246 with
  nested `Overloads:` bullets; `# Returns` 248–252; `# Examples` 254–279;
  `# Overload List` 281–311 (repeats Parameters + snippet); `# Elaborated
  examples` 313–342; `# Notes of API accordance` 344–357; `# Panics` 359–365;
  `# See also` 367–379); `where_f` 392–401 (**minimal**). **No `# Device
  support`.**
- Device checks 80–81, 148, 186; cond dtype fixed bool at the impl boundary.

### 1.9 `op_tri.rs` (960 lines) — pack/unpack family

- Module `//!` 1–4. Shape helpers 13–86 (`pack_tri_output_shape` 13–48;
  `unpack_tri_size` 51–61; `unpack_tri_output_shape` 64–86).
- Free functions (16): `pack_tri_f` 95 (minimal), `pack_tri` 209 (anchor,
  docs 126–207), `pack_tril_f` 224 (minimal), `pack_tril` 238 (minimal),
  `pack_triu_f` 250 (minimal), `pack_triu` 264 (minimal),
  `pack_tri_with_output_f` 276 (minimal), `pack_tri_with_output` 376 (anchor,
  docs 316–375), `unpack_tri_f` 479 (minimal), `unpack_tri` 595 (anchor, docs
  511–594), `unpack_tril_f` 611 (minimal), `unpack_tril` 626 (minimal),
  `unpack_triu_f` 641 (minimal), `unpack_triu` 656 (minimal),
  `unpack_tri_with_output_f` 671 (minimal), `unpack_tri_with_output` 776
  (anchor, docs 713–775).
- Inherent `TensorAny` methods (16), all minimal: pack 398–475; unpack 799–875.
- Anchors have warning divs, order paragraphs, `# Parameters`, `# Returns`,
  `# Examples`, `# Panics`, `# See also`; `pack_tri` has a row/col elaborated
  example (166–183). **No `# Notes of API accordance` and no `# Device
  support` anywhere in the file**; unpack's `T: ComplexFloat` restriction is
  undocumented.
- Output allocation rule for `pack_tri_f`/`unpack_tri_f`: output layout is C
  if input is C-preferring, F if input is F-preferring, else C/F by device
  default order (95–123, 479–508).

### 1.10 `op_with_func.rs` (189 lines) — device-level closure drivers

- `op_mutc_refa_refb_func` 9, `op_refa_refb_func` 52, `op_muta_refb_func` 94,
  `op_muta_func` 131; **no item docs**; internal fast-path functions, not in
  the user prelude (`rt::` list does not include them). Device traits in
  `rstsr-core/src/operators/ops/op_with_func.rs` 7–131. Not a user anchor;
  keep module/internal (`na`), only mention in the map device-support story.

### 1.11 `tensor/map_elementwise.rs` (873 lines live; 730 at HEAD)

- Module `//!` 1–12: naming (`mapv`, `mapi`/`mapvi`, `mapb`/`mapvb`) and
  anchor list (`map`, `mapi`, `mapb`); writer added the anchor paragraph 10–12.
- Methods (24): `_fnmut` block 17–279 — `map_fnmut_f` 30, `map_fnmut` 55,
  `mapv_fnmut_f` 66, `mapv_fnmut` 81, `mapi_fnmut_f` 93, `mapi_fnmut` 122,
  `mapvi_fnmut_f` 133, `mapvi_fnmut` 148, `mapb_fnmut_f` 170, `mapb_fnmut`
  217, `mapvb_fnmut_f` 236, `mapvb_fnmut` 260 (all minimal with see-also);
  sync block 285–746 — `map_f` 294 (minimal), `map` 388 (**anchor** docs
  314–388), `mapv_f` 399 (minimal), `mapv` 414 (minimal-plus, live 396–418),
  `mapi_f` 426 (minimal), `mapi` 503 (**anchor** docs 454–503), `mapvi_f` 514
  (minimal), `mapvi` 529 (minimal-plus, live 511–535), `mapb_f` 551 (minimal),
  `mapb` 690 (**anchor** docs 584–690), `mapvb_f` 709 (minimal), `mapvb` 733
  (minimal-plus, live 706–740).
- Module tests 748–873 (fnmut, sync, broadcast/rejection).
- Live details: `map`/`mapv`/`mapb` output allocation uses
  `layout_for_array_copy(..., TensorIterOrder::default())` (K) at 301/36;
  `mapi` asserts non-broadcast (`cannot map in place on broadcasted tensor`)
  99/432 and passes `greedy_layout(self.layout(), false)` 100/433; `mapb`
  broadcast at 191/572 under device default order and output layout at
  574–579 (process-wide C/F override, else binary rule); dispatch
  `op_mutc_refa_refb_func` 204/585.

### 1.12 Cross-references (do not re-author here)

- `rstsr-core/src/docs/api_specification.md`: map rows 181–187; pack/unpack
  rows 250–251; operator prose 293–316; `where`/`clip` mention 388. Prose at
  306 already states the `ext_shl`/`ext_shr` boundary rule; 316 states the
  `%`/`rem` note (slightly inaccurate for scalar `%` and `tensor.rem`; see
  D-DOC-1). Keep anchors consistent with this page.
- `rstsr-core/tests/tracking/doc_coverage.csv:63` (`tensor/operators/`),
  `:64` (`map_elementwise.rs`), `:80` (`tensor/operators/mod.rs`).
- `numpy_differences.md`: operator section 232–341; clip 763–777; astype/mapv
  880–895.
- `rstsr-core/src/tensor/operators/op_tri.rs` vs `creation.rs` C1 `tril`/`triu`
  (2905–3025, 3180–3315; tracker row `creation.rs` C1-done): `tril`/`triu`
  are **not** in this C3 file scope; do not touch them in C3-operator work.

---

## 2. Semantics from source

### 2.1 Promotion and scalar rules (the most important distinction)

- **Native arithmetic / bitwise** (`add`, `sub`, `mul`, `div`, `rem`,
  `bitand`, `bitor`, `bitxor`, `shl`, `shr`, and Rust operators): tensor–tensor
  requires `TA: Op<TB, Output = TC>` (e.g. `op_binary_arithmetic.rs:283–327`,
  CPU impl `device_cpu_serial/operators/op_ternary_arithmetic.rs:20–27`).
  There is **no dtype promotion**: mixed-dtype tensor operands do not compile
  in practice (Rust primitive ops have same-type output). Scalar operands are
  converted to the tensor element type with `T: From<scalar>` (scalar LHS
  `op_binary_arithmetic.rs:787`; scalar RHS `:1023`), so e.g. an `f32` tensor
  + `f64` scalar does not compile (`f32: From<f64>` fails); scalar type must
  be convertible to `T`, and the result never widens.
- **`ext_*`, comparisons, `maximum`, `minimum`, `floor_divide`, `pow`,
  `atan2`, `copysign`, `hypot`, `nextafter`, `log_add_exp`, `clip`, `where`**:
  dtype promotion through `DTypePromoteAPI` (House "NumPy convention" tables
  in `rstsr-dtype-traits/src/promotion.rs`, e.g. i8+i16→i16, i8+u8→i16,
  i32+f32→f64, i64+u64→f64; bool promotes to numeric). Scalar operands are
  **strongly promoted** (not NEP 50 weak scalars), so a scalar may widen the
  result, e.g. `f32` tensor + `i64` scalar → `f64` (tests:
  `test_comparison.rs:130–164`, `test_clip.rs`; tracking
  `numpy_differences.md:302–321`).
- Promotion for three-operand funcs is left-associated: `a ⊔ b`, then `⊔ c`
  (CPU clip nested `<TA as DTypePromoteAPI<TB>>::Res as DTypePromoteAPI<TC>>`,
  `device_cpu_serial/operators/op_quaternary_common.rs:85–115`; CPU
  `pow`/special binaries via `promote_pair`, `op_ternary_common.rs:28–30`).
  Tests confirm `i32` base ** `f32` exponent → `f64` and `f32` ** `i32` →
  `f64`, while `f32` ** `i16` → `f32` (`test_arithmetic.rs:415–431`,
  `536–607`).
- `ext_*` counterpart names: `ext_add/sub/mul/div` and
  `ext_bitand/bitor/bitxor/shl/shr` (`op_binary_common.rs:329–355`); they map
  to Array API `add`/`subtract`/`multiply`/`divide`/`bitwise_*`; there is no
  `ext_rem`, `ext_maximum`, `ext_floor_divide` because those families already
  promote (`api_specification.md:300–310`).
- Native `rem` is the exception among native ops for dtype: scalar LHS `%` is
  allowed for float/complex and all integers; scalar RHS `rt::rem(&a, 2)`
  works; tensor–scalar `%` Rust operator does not exist (see §2.3).

### 2.2 Native arithmetic and `_with_output` call forms

- Free fn `rt::<op>(&a, &b)` + fallible `rt::<op>_f`; inherent method
  `a.<op>(&b)` / `a.<op>_f(&b)`; `_with_output`/`_with_output_f` free functions
  only (no method versions; `op_binary_arithmetic.rs:685–776`).
- Accepted operand forms for free fns/methods: `&TensorAny` × `&TensorAny`,
  `&TensorAny` × `TensorView`, `TensorView` × `&TensorAny`, `TensorView` ×
  `TensorView`; owned/consume forms (`Tensor`, `TensorCow`) in 358–683, 1072
  (scalar RHS), scalar LHS for tensor/view/owned/cow 782–931; scalar RHS for
  tensor/view/owned/cow 1021–1112. All Rust binary operators exist for
  `&TensorBase` and for owned/view/cow left operands (`impl_core_ops`
  219–260) when the RHS is a tensor or a supported scalar (for scalar RHS via
  the generic `impl<SA, DA, TrB> Op<TrB> for &TensorBase where Self:
  TensorOpAPI<TrB>`, which requires the scalar `TensorOpAPI`; **`Rem` is
  absent from `impl_core_ops`**, so `&a % scalar` does not exist).
- `_with_output` (`op_binary_arithmetic.rs:698–776`): free fns for all 10 ops;
  output must be on the same device (`718–720`), must **not** be broadcasted
  (`cannot write into broadcasted tensor`, 722), and each of `a` and `b` is
  broadcast to the destination
  (`broadcast_layout_to_first(lc, ..., default_order)`, 730–733), so the
  destination shape must equal the broadcast shape of `a` and `b`. No dtype
  promotion: same bounds as native.
- Output layout: tensor–tensor at `312–316`: if process-wide
  `TensorIterOrder::default()` is C or F use `c()`/`f()`; else
  `get_layout_for_binary_op(&la_b, &lb_b, default_order)` (contiguous axes of
  operands kept, rest by device default order). `_with_output` keeps the
  caller-supplied output layout (subject to shape checks). Scalar forms use
  `layout_for_array_copy(la, TensorIterOrder::default())` (K) — e.g. 797,
  1018, 1058.
- Panics (non-`_f` forms): device mismatch (`DeviceMismatch`), broadcast
  failure (`InvalidLayout`), `_with_output` shape/broadcast errors, and
  element-level panics (CPU integer `/`/`%` zero and MIN/-1; Rust debug
  overflow panics generally; see §7). None of this is in the module docs
  except the integer `/`/`%` note.
- `op_binary_assign.rs`: `rt::<op>_assign(&mut dest, rhs)` and Rust
  `+=`-family; RHS can be `&TensorAny` (163–190), owned `TensorAny`
  (193–211; consumed), or scalar `TB: num::Num` (214–234; **same dtype
  required**, `TA: Op<TB>`). Destination must be mutable and non-broadcasted
  (`179`), and RHS must broadcast to the destination shape under device
  default order (182–185). No `with_output`, no method forms.
- `rem_assign`/`%=`: elementwise remainder (not matmul); on CPU float paths
  use Rust `%` (fmod/dividend sign), integers keep Rust `%`; on CUDA/HIP all
  routes use divisor-sign float remainder (see §2.3).

### 2.3 `%` and remainder — exact behavior

- Tensor–tensor `%` is **matmul**: `linalg/matmul.rs:546–566` implements
  `Rem<TrB>` for 4 owned/ref combinations and calls `op_refa_refb_matmul`;
  `op_binary_arithmetic.rs:225` comments out the elementwise `Rem` binding.
- Scalar–tensor `%` (`7i32 % &b`, `7.0 % &b`) **is elementwise remainder**
  (scalar-LHS macro includes `rem`, 940; test `test_arithmetic.rs:236`).
- Tensor–scalar `%` (`&a % 2`) is **not implemented** (no `Rem` in
  `impl_core_ops`); but `rt::rem(&a, 2)` and `a.rem(2)` work (scalar-RHS
  `TensorOpAPI` row 1010; inherent method generated 183–213).
- `%=` is always elementwise.
- Remainder rule matrix (CPU = `DeviceCpuSerial`/rayon-BLAS/Faer reference
  paths; CUDA/HIP shared kernels):

  | Form | CPU float | CPU int | CUDA/HIP float | CUDA/HIP int |
  | --- | --- | --- | --- | --- |
  | borrowed `rt::rem(&a,&b)`, scalar lhs/rhs, `rem_with_output` | floored / sign-of-divisor + signed-zero/inf specials (`device_cpu_serial/operators/op_ternary_arithmetic.rs:61–178`) | Rust `%` dividend sign (`for_each_rem_float` guards only f32/f64/f16/bf16; same file 54–59, 115–117) | sign-of-divisor (`crates-device/rstsr-cuda/src/kernels/ops_binary_extra.rs:11–13`) | dividend sign with zero/MIN sentinels (`ops_binary_extra.rs:11–13`) |
  | owned lhs/rhs consume, `rem_assign`, `%=` | Rust `%` fmod / dividend sign (CPU `op_binary_arithmetic.rs:43–117`; tracking 249–266) | Rust `%` dividend sign | sign-of-divisor (tracking says shared divisor-sign route; HIP support) | dividend sign (with sentinels) |
  | complex | Gaussian `num::Complex %` (`ext_num.rs:53–61`) | n/a | Gaussian (CUDA comment 11–13) | n/a |

  Evidence: integer case `a=[-7,7,-8,9]`, `b=[3,-3,2,-4]` → `rt::rem` gives
  `[-1,1,0,1]` on **all** tested routes (borrowed/owned/scalar/`rem_assign`/
  `rem_with_output`; `test_arithmetic.rs:222–254`), whereas NumPy gives
  `[2,-2,0,-3]` (probe below). Float borrowed gives `[2,-2,-1,1]` and exact
  signed-zero/infinite cases (`test_arithmetic.rs:256–287`). The CPU float
  ownership split is documented in module docs (`op_binary_arithmetic.rs:30–36`
  and `op_binary_assign.rs:17–20`) and partly in tracking.
- Tracking inaccuracies: `numpy_differences.md:246–247` calls `rt::rem` "the
  NumPy-compatible elementwise remainder" without qualification; `:258–266`
  notes the float split and says integer routes "agree with CPU only for
  ordinary non-edge values", but does **not** state the negative-integer sign
  divergence. Array API 2024.12 `remainder` requires the result sign to match
  the divisor (`_2024_12/elementwise_functions.py` remainder stub), so
  integer `rem` is a conformance gap as well as a NumPy difference.
- API notes: `api_specification.md:314–318` says `rem` cannot be called as
  `Rem::rem` or `%`, and discourages `tensor.rem(&other)`. The inherent
  `tensor.rem(&other)` method **does** exist (arithmetic method table at
  183–213) and `7 % &tensor` **does** work; the note needs narrowing to
  "tensor–tensor `%` is matmul".

### 2.4 Shift and bitwise

- Ordinary `shl`/`shr`/`<<`/`>>`: CPU closure is `a << b` / `a >> b`
  (`device_cpu_serial/operators/op_ternary_arithmetic.rs:16–17`), i.e. Rust
  primitive semantics: debug builds panic when the shift count is negative or
  ≥ bit width; **release builds mask the count** (`1i8 << 8 == 1`,
  `-1i8 >> 8 == -1`, `1i8 << -1 == -128`; rustc release probe). CUDA/HIP
  explicitly mask the count (`crates-device/rstsr-cuda/src/kernels/
  ops_binary_extra.rs:122–124`; `lib.rs:38–40`). So expression results can
  differ between debug and release builds and between CPU and GPU at the
  boundary.
- `ext_shl`/`ext_shr`: Array API rule — left count ≥ bit width yields 0,
  right count ≥ width saturates to sign, negative count treated as large
  (`device_cpu_serial/operators/op_ternary_common.rs:297–360`; test
  `op_binary_common.rs:510–539`; `api_specification.md:306`). They promote the
  amount type (house strong promotion); bool stays bool for bitwise
  and/or/xor.
- `bitand`/`bitor`/`bitxor` and `ext_*`: bool stays bool, integers
  (incl. mixed promotion for ext) work; float/complex do not implement
  `BitOr` etc. Scalar lhs/rhs for bitwise: int/bool supported; floats not
  (scalar LHS table 936–955).
- `ext_neg` wraps unsigned two's-complement (`ext_num.rs:63–67`); ordinary
  `neg`/`-` requires `Neg` (signed ints, floats, complex; **not unsigned**).

### 2.5 `floor_divide`, `pow`, special functions, `maximum`/`minimum`, comparisons

- `floor_divide`: promotes through `DTypePromoteAPI`; CPU uses
  `ExtReal::ext_floor_divide` — integers `Integer::div_floor` (floor toward
  -∞), floats `floor(x/y)` (`ext_real.rs:80–84, 140–145`; CPU bound
  `op_ternary_common.rs:82`). Signed integer zero divisor and `MIN/-1` panic
  on CPU (via `num::Integer` `/`); CUDA/HIP return sentinels (`y==0` → 0,
  `MIN/-1` → dividend; `crates-device/rstsr-cuda/src/operators.rs:503–521`).
  Float special cases and signed zeros are tested in
  `test_arithmetic.rs:296–330` (e.g. `1/0 → +inf`, `0/0 → NaN`, `-1/inf → -0`).
  No complex/bool-only support (`ExtReal`); bool+numeric promotes.
- `pow`: promotes; accepts integer/float/complex, bool operands (bool base **
  float → float, bool exponent allowed), mixed integer widths; negative
  integer exponent with integer result is rejected by the fallible form
  (`InvalidValue`, "integer power requires a non-negative exponent") and
  panics in the panic form (`device_cpu_serial/operators/op_ternary_common.rs:
  ~149–240`; tests `test_arithmetic.rs:392–478`). Complex uses principal
  branch `exp(other * ln(base))`; GPU casts operands to the promoted type and
  rejects negative integer exponents by scalar check or gathered scan+sync
  (`operators.rs:584–625`). NumPy raises `ValueError` on integer negative
  exponents (probe), Array API leaves unspecified.
- `maximum`/`minimum`: promote; `ExtReal` bound → **real only** (no complex,
  no bool-only; bool+numeric promotes); NaN propagates from either operand
  and preserves the NaN operand payload; **ties return the second operand**
  (so `maximum(-0.0, +0.0)` is `+0.0` and `maximum(+0.0, -0.0)` is `-0.0`,
  matching NumPy; differs from IEEE 754-2019 `maximum`; Array API leaves
  signed-zero tie unspecified). `ExtReal::ext_max/ext_min` at
  `ext_real.rs:24–56`; tests `test_comparison.rs:67–129` (both devices
  comment), mixed promotion 130–185. CPU `op_ternary_common.rs:81–82`.
- Comparisons (`equal`, `not_equal`, `greater`, `greater_equal`, `less`,
  `less_equal`): promote operands first, then `PartialEq`/`PartialOrd`; return
  `Tensor<bool>`; NaN compares unequal and ordering comparisons are false
  (IEEE); complex ordering does not compile (no `PartialOrd`), while
  `equal`/`not_equal` do (complex `PartialEq`); bool tensors work for both
  equality and ordering (Rust `bool` implements `PartialOrd`). Python/Rust
  comparison operators are not
  overloaded (`op_binary_common.rs:10–12`); use functions. Aliases: `eq` =
  `equal_than`, `ne` = `not_equal_to`, `gt` = `greater_than`, `ge` =
  `greater_equal_to`, `lt` = `less_than`, `le` = `less_equal_to`
  (`op_binary_common.rs:333–355`). CPU impl `op_ternary_common.rs:83–88`.
- `atan2`/`copysign`/`hypot`/`nextafter`/`log_add_exp`: promote operands,
  output is the float type of the promoted result (`DTypeIntoFloatAPI`;
  `f32 × i32` → `f64`, `f32 × i16` → `f32`, integer×integer → `f64`,
  bool+numeric → float; `atan2` first argument is `y` and second `x`, matching
  NumPy/Array API; `op_ternary_common.rs:5–50`). `log_add_exp` has **no**
  NumPy-name match (`np.logaddexp`); CPU formula is `(exp(a)+exp(b)).ln()`
  over complex-capable types (so complex works on CPU), while CUDA supports
  only same-dtype `f32`/`f64` (`crates-device/rstsr-cuda/src/operators.rs:
  495–500` and `lib.rs:25–37`). This CPU/GPU dtype divergence is not
  documented anywhere.
- `ext_add/sub/mul/div`: promote and compute in `TA::Res` (`op_ternary_common.
  rs:95–101`). For integer/integer inputs `ext_div` performs integer division
  (truncating toward zero) and returns an integer tensor, because `TA::Res` is
  integer; Array API `divide` requires a floating result for integer inputs
  (implementation-dependent whether to error or return; if returned must be
  real floating). Native `rt::div`/`/` on integers likewise truncate toward
  zero (`test_arithmetic.rs:170–197`). NumPy `np.divide(int, int)` returns
  float64 (probe). **Neither integer division truncation nor the integer
  `ext_div` result kind is registered in `numpy_differences.md`.**
- `ext_*` scalar forms use strong promotion; bool scalar is excluded from the
  public scalar tier (`TB: num::Num`; `op_binary_common.rs:217, 254`), while
  bool tensor operands promote. `ext_*` has no owned-operand impls: pass
  references or views (`ext_add(&a, &b)`), and no `_with_output`.

### 2.6 Unary families

- Free functions `rt::<op>`/`_f` for 34 unary common ops and 3 unary
  arithmetic ops; no inherent methods for unary common/arithmetic (`neg`/`not`
  are free fns + Rust `-`/`!`; `positive` is free-fn only). `rt::positive(&a)`
  copies, `rt::positive(a_view)` copies, and `rt::positive(owned)` returns the
  same allocation without a copy (`op_unary_arithmetic.rs:206–253`; tests
  272–302).
- Trig/log/exp/sqrt/etc. (`op_unary_common.rs:32–42` rows; CPU
  `device_cpu_serial/operators/op_binary_common.rs:8–40`): input
  `T: DTypeIntoFloatAPI<FloatType: ComplexFloat/ExtComplexFloat>`, output
  `T::FloatType`. **Integer tensors of the `u8`..`u64`/`i8`..`i64`/`usize`/
  `isize` types are accepted and converted to `f64`** (e.g.
  `rt::sqrt(&i32_tensor)` → `Tensor<f64>`; `DTypeIntoFloatAPI` impls at
  `promotion.rs:66–116` exclude `bool`, `i128`/`u128`), and complex stays
  complex for most; `sqrt` uses `ExtComplexFloat`; `atan`/`cos`/`sin`/`log`
  etc. use `ComplexFloat`. `ceil/floor/trunc` preserve `T` via `ExtReal`
  (identity on
  integers); `round` preserves `T` via `ExtNum` (identity on integers,
  component-wise on complex); `sign` preserves `T` via `ExtNum` (NumPy-style
  rules documented in `ext_num.rs:27–37`); `ext_neg` preserves `T` and wraps
  unsigned (`ext_num.rs:63–67`); `abs`/`real`/`imag` output `T::AbsOut`
  (complex → its real type; real/integer unchanged); `is_finite`/`is_inf`/
  `is_nan` output `bool` from `ComplexFloat` (float/complex only; not
  ints/bool); `signbit` output `bool` from `ExtReal` (ints/floats, no
  complex) with IEEE sign-bit semantics (module docs 16–18); `square` uses
  `T: Mul` (debug overflow panic/release wrap for ints); `conj` is in the
  float-converting macro (`DTypeIntoFloatAPI`), so `conj` of an integer
  tensor returns `f64`, not integer (quirk worth documenting or at least not
  promising integer preservation); `inv`/`reciprocal` use float/complex.
- `op_unary_common.rs` module text (13–14) "Most functions require float or
  complex dtypes" is therefore inaccurate in both directions: many accept
  integers (converted to float or preserved), and the exact output dtype
  varies by family. Needs a dtype table/paragraph.
- **Owned in-place rule** (`op_unary_common.rs:218–245`): a `Tensor` by value
  is mapped in place only when `TOut = T` (same output type); an owned
  broadcasted tensor falls back to a fresh packed output (226–231). For
  output-changing unary functions (`sqrt`/`sin`/... on integers, `abs`/
  `real`/`imag` on complex, `conj` on integers) an owned argument does not
  satisfy the trait, so callers must pass `&a` or `a.view()`. This is not
  documented anywhere and matters for call-form docs.
- `neg`/`not` (`op_unary_arithmetic.rs`): borrowed/view consume via
  `TensorOpAPI`; owned is in-place unless broadcasted (fallback 182–187);
  `neg` requires `Neg<Output=T>`; `not` requires `Not<Output=T>`
  (bool/ints); `positive` accepts any `Clone` type. No `_with_output`.
- Output layout: borrowed unary common/output-different uses
  `layout_for_array_copy(lb, TensorIterOrder::K)` (`op_unary_common.rs:194`);
  scalar-lhs/rhs and unary arithmetic borrowed cases use
  `layout_for_array_copy(..., TensorIterOrder::default())` (K initial).
  `positive` borrowed uses K (218). Hence unary value/shape semantics are
  order-independent; only memory layout follows input layout and K.

### 2.7 `clip`

- `clip(&a, (lo, hi))` / `x.clip((lo, hi))`; `clip_f` fallible. `a` must be
  `&TensorAny` (`TensorClipAPI` implemented only for `&TensorAny`,
  `op_clip.rs:183`); owned `rt::clip(x, ...)` and `x.view()` do not implement
  the trait; method call auto-refs. Bounds each: scalar of `ClipScalar` (11
  types, 66–87), `&TensorAny`, `TensorView`, or `None`; `Some(v)` is
  `Option<TA>` with **v of the tensor's own element type** (no promotion of
  `Some`, 47–64); bare scalar bounds are strongly promoted. At least one
  bound can be absent; both absent = identity copy (result layout follows
  input via shared copy rule).
- Semantics `min(max(x, lo), hi)` (`device_cpu_serial/operators/
  op_quaternary_common.rs:85–128`): promotion left-associated over `(a, lo,
  hi)`; clamp applies `ext_max` then `ext_min` (so NaN in `a` or a bound
  propagates; `lo > hi` yields `hi`, matching NumPy and Array API's
  unspecified behavior; both absent = copy). Requires real-valued result:
  CPU bound `ClipRes: ExtReal` (`op_clip.rs:183–205`), so complex and
  bool-only tensors are compile-time excluded; GPU excludes half/complex and
  bool-only outputs (`crates-device/rstsr-cuda/src/lib.rs:25–27`). Scalar
  bounds exclude half/bf16/complex/i128/u128/isize/usize (list 66–87; comment
  says they are outside the promotion lattice), while tensor bounds may be
  those dtypes if the tensor is compatible.
- Output: new tensor, broadcast shape, promoted dtype; layout
  `layout_for_clip_output` = common copy candidate if all candidate layouts
  agree, else C/F by default order (`op_clip.rs:304–321`); broadcast and
  device checks 220–244. Out-of-place only (no `out=`); no in-place clip.
- Order class (b): warning 336–347, order paragraph 347–352; doc_draft has
  only RowMajor examples (no per-order pair).
- Doc issues: stale NumPy bound-less claim 436–437; Overload List duplication
  391–421; no device support; no dtype/ext-real limitation; no NaN/lo>hi
  sentence; no `Some(v)`-is-not-promoted nuance in the anchor; no per-order
  example.

### 2.8 `where`

- `rt::r#where(&cond, x, y)` / `cond.r#where(x, y)`, `where_f` fallible.
  Condition must be `&TensorAny<bool>` (`TensorWhereAPI` only for
  `&TensorAny<bool>`, 114/132/170); **no owned cond, no bool truthiness**.
  `x`/`y`: `&TensorAny`, `TensorView`, or scalar (`num::Num`), at least one
  tensor; both scalars are not accepted. Scalar operands strongly promote
  against the other tensor operand; **bool scalars are not accepted**
  (`num::Num` bound; `test_where.rs:241–242`). The condition dtype never
  participates in promotion (`# Returns` 248–252).
- Semantics: three-way broadcast under default order (`select_layouts`
  35–41); CPU promotion `TX: DTypePromoteAPI<TY>`, output `TX::Res`; only the
  selected branch is converted (`select_promote`, `device_cpu_serial/
  operators/op_quaternary_common.rs:10–20`). NaN in an unselected branch does
  not leak into the result. Output layout is the common copy candidate if all
  layouts agree, else C/F by default order (`op_where.rs:12–31`).
- Order class (b): warning 222–233 + elaborated RowMajor-error/ColMajor-accept
  example 315–342; `doc_where` has the matching error/success pair
  (`test_operators.rs:233–250`). CPU/rayon/BLAS/Faer and CUDA/HIP all
  implement `where` (CUDA `kernels/ops_ternary.rs:10–64`; HIP shares the CUDA
  sources); CUDA note says `where` retains its bool and half arms, while
  `clip`/`maximum`/`minimum`/`floor_divide` exclude half/complex and bool-only
  outputs and `pow` excludes half and bool-only (`lib.rs:25–27`). CUDA
  `where` promotion follows `DTypePromoteAPI` + `CudaDType`
  (`kernels/ops_ternary.rs:18–24`).
- API accordance already good (344–357): bool cond, strong scalar promotion,
  no one-arg form. Missing: device support, bool scalar rejection, both-scalar
  rejection, and `a`-by-reference call form.

### 2.9 `pack_tri` / `unpack_tri` (+ `*_with_output`)

- Pack: `pack_tri(a, uplo)` / `pack_tril(a)` / `pack_triu(a)` and
  `_with_output` + `_f` forms; methods on `TensorAny`. Input block is the
  **trailing** two axes under RowMajor, **leading** two under ColMajor; packed
  vector appended as last axis (RowMajor) or prepended as first axis
  (ColMajor) (`pack_tri_output_shape`, 13–48; tests `test_tri.rs:24–31`,
  `doc_tri`).
- Unpack: `unpack_tri(a, uplo, symm)` / `unpack_tril` / `unpack_triu` and
  `_with_output`/`_f`; packed vector must be a triangular number
  `n(n+1)/2` on the last axis (RowMajor) or first (ColMajor); restored `n×n`
  block inserted at back/front (51–86; error message "…should be triangular
  number for unpack_tri"). `symm`: `Sy` mirror, `He` conjugate mirror, `Ay`
  negate+zero diagonal, `Ah` negate-conjugate+zero diagonal, `N` zero-fill;
  diagonal of `He`/`Ah` is never conjugated (`test_tri.rs` regression).
- Dtypes: CPU pack `T: Clone` (allows ints/bool/complex/floats); unpack
  `T: ComplexFloat` (floats/complex only); CUDA pack `T: CudaDType`; unpack
  `T: CudaDType + ComplexFloat` (`crates-device/rstsr-cuda/src/kernels/
  tri.rs:480–507`; CPU `device_cpu_serial/operators/op_tri.rs:4–6, 29–30`);
  rayon/BLAS/Faer auto-impls share via `device_faer/rayon_auto_impl/op_tri.rs`
  and BLAS `rayon_auto_impl/op_tri.rs`. **Undocumented asymmetry.**
- Output layout: new allocation; C/F-by-input-preference else default order
  (95–123, 479–508). `*_with_output`: output must be same device,
  non-broadcasted, exact expected shape (`pack_tri`: 290–304; `unpack_tri`:
  686–700); errors otherwise. `_with_output_f` exists for fallible use.
- Panics/errors: pack non-square block; unpack non-triangular packed length;
  rank too small (pack needs ≥2 axes; unpack ≥1) fails in `dim_split_at`
  before the documented square/triangular checks; `*_with_output` shape /
  broadcasted / device errors.
- `tril`/`triu` are **not** here; they are masking ops in
  `creation.rs` (C1 done, order class (c)). No NumPy/Array API packed-triangle
  counterpart; `numpy-cheatsheet.mdx` row calls them RSTSR LAPACK-style extras.

### 2.10 `map` / `mapv` / `mapi` / `mapvi` / `mapb` / `mapvb` and `*_fnmut`

- All 24 are inherent methods on `TensorAny` (no free functions); pairs
  `_f` (Result) + panicking form; `_fnmut` pairs use `FnMut` closures and
  exist on `DeviceCpuSerial` only (see device support).
- Unary new-tensor: `map(|&T| -> TOut)` keeps shape; output dtype = closure
  return; fresh owned output; layout
  `layout_for_array_copy(la, TensorIterOrder::default())` (K initially);
  closure `Fn(&T) -> TOut + Send + Sync`; `mapv` passes `T` by value
  (`T: Clone`); `mapb`/`mapvb` take `other: &TensorAny<R2,T2,B,D2>` (can be a
  reference to a view), broadcast under device default order, output shape
  `D: DimMaxAPI<D2>`; closure dtype determines output. All non-`_f` forms
  panic on allocation/device/broadcast errors (`mapb` broadcast error; device
  mismatch) — `map`/`mapv` cannot fail except allocation/device op errors.
- In-place: `mapi(|&mut T|)` and `mapvi(|T| -> T)` (`T: Clone`) modify in
  place, same shape/dtype/layout, no allocation; reject broadcasted layout
  with `InvalidLayout` ("cannot map in place on broadcasted tensor");
  `greedy_layout(layout, false)` passed to device (`map_elementwise.rs:99–100,
  432–433`).
- Closures: non-fnmut maps require `Fn + Send + Sync` and may run in parallel
  (`DeviceRayonAutoImpl` paths; `PARALLEL_SWITCH = 4096` in
  `rstsr-native-impl/src/cpu_rayon/op_with_func.rs:7`); `FnMut` variants
  require only `FnMut` (may capture non-Send/mutable state) and are
  **compile-time unavailable on parallel devices** (only `DeviceCpuSerial`
  implements the `dyn FnMut` traits). No fallible closure: closure returns
  `TOut`, not `Result`.
- Visit order is **not part of the contract**: CPU serial uses
  layout-derived iteration including contiguous fast paths and blocked 2-D
  iteration for fully strided in-place (`rstsr-native-impl/src/cpu_serial/
  op_with_func.rs:376–413`, comment 400–402); rayon paths are parallel and
  tiled (`cpu_rayon/op_with_func.rs:87–89`, 703–770). Stateful `FnMut`
  closures therefore must not depend on call order/count (count = number of
  output elements; which element each call receives can vary with layout and
  device paths).
- `mapb` output layout nuance: if process-wide `TensorIterOrder::default()` is
  C/F it overrides to `c()`/`f()`; otherwise binary rule from device default
  order (`map_elementwise.rs:573–579`). The new `mapb` doc sentence says
  "follows the binary-operation rule" — accurate only under the initial
  process default K; add "unless the process-wide `TensorIterOrder` default
  is C/F" or simplify.
- Device support: `map`/`mapv`/`mapi`/`mapvi`/`mapb`/`mapvb` (and `*_fnmut`)
  are available on `DeviceCpuSerial`, `DeviceFaer` (via
  `DeviceRayonAutoImpl`), and the CPU BLAS devices (`DeviceOpenBLAS`,
  `DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`, `DeviceKML`, `DeviceAccelerate`),
  each with its own `rayon_auto_impl/op_with_func.rs`. The current anchor text
  lists only `DeviceCpuSerial` and `DeviceFaer`; expand or phrase as "CPU
  devices". CUDA/HIP do not implement the closure traits:
  `crates-device/rstsr-cuda/src/lib.rs:235–237` ("a host closure cannot cross
  into a kernel"); HIP `support.md:365–366` notes `mapv`-using tests stay
  CPU/Faer-only. `_fnmut` variants are additionally absent on every parallel
  CPU device (compile-time), so "single-threaded devices only" is accurate but
  should name `DeviceCpuSerial` and the reason (non-`Send` closure / `dyn
  FnMut` device impls absent).

### 2.11 Device support matrix (operators)

| Surface | CPU serial + rayon/BLAS/Faer | CUDA/HIP | Documented? |
| --- | --- | --- | --- |
| native arithmetic, assign, `_with_output` | yes (all Rust `Op` dtypes) | shared kernels; integer `/`/`%` zero and MIN/-1 return sentinels instead of panic; `rem` float divisor-sign on all routes | no |
| comparisons, `maximum`/`minimum`, `floor_divide`, `pow`, `where`, `clip` | yes (real/promotion limits above) | promote; GPU excludes some dtype outputs (`clip`/`maximum`/`minimum`/`floor_divide`: half/complex and bool-only; `pow`: half and bool-only; `where` retains bool and half); real special funcs exclude bool-only, half/bf16, complex, i128/u128, isize/usize pairs; `log_add_exp` CUDA same-dtype f32/f64 only (`crates-device/rstsr-cuda/src/lib.rs:25–40`) | only `clip`/`where` have partial notes; no `# Device support` |
| `atan2`/`copysign`/`hypot`/`nextafter` | promote to float of promoted result | same, dtype exclusions above; `atan2` ULP/hypot vendor notes in CUDA crate docs | no |
| ordinary `shl`/`shr` | Rust `<<`/`>>` (release masks, debug panic) | count masked | no |
| `ext_shl`/`ext_shr` | Array API boundary rule | same | only `api_specification.md:306`, not module docs |
| `ext_*`, `ext_neg` | promotion table | matches CPU promotion | no |
| `pack_tri` / `unpack_tri` | pack `Clone`; unpack `ComplexFloat` | pack `CudaDType`; unpack `CudaDType + ComplexFloat` | no |
| `neg`/`not`/`positive`/unary common | yes (bounds above) | CUDA/HIP implement the unary/neg/not/positive set (`crates-device/rstsr-cuda/src/operators.rs:180–230, 709–1110`), with the dtype exclusions in the crate notes | no |
| closure `map*` | serial + rayon-backed CPU devices only | compile-time absent | writer added for `map`/`mapi`/`mapb`; `mapv`/`mapvb`/`*_fnmut` no |

Other device notes from CUDA crate docs: `ext_add/sub/mul/div` and bitwise
follow the CPU promotion table; ordinary shift counts masked on GPU; GPU
`floor_divide` / `pow` / `rem` special sentinels as above. HIP reuses the CUDA
sources for these kernels (symlinked `src/operators.rs`, `src/kernels/`), with
divergences in `crates-device/rstsr-hip/support.md:100–135`.

---

## 3. Order class (policy §4) and current per-mode coverage

| Family / anchor | Class | Evidence in source | Existing order prose | Existing per-mode example / doc_draft | Needed |
| --- | --- | --- | --- | --- | --- |
| `map`, `mapv` (+ `_fnmut`, `_f`) | (a) | shape/output independent of default order; layout K from input; visit order may depend on input layout (not default order) | live `map` 320 ("behaves identically under RowMajor and ColMajor") | `doc_map` RowMajor only; no per-mode needed | keep sentence; clarify input-layout/visit-order caveat (already in Parameters "visit order not part of contract") |
| `mapi`, `mapvi` (+ `_fnmut`, `_f`) | (a) | in-place, layout unchanged; only broadcasted layout rejection | live `mapi` 454 | `doc_map` RowMajor `mapi` | same |
| `mapb`, `mapvb` (+ `_fnmut`, `_f`) | (b) | `broadcast_layout(..., default_order)` 191/572; output layout 193–198/573–579 | live `mapb` warning 598–610 + order paragraph | `doc_mapb` RowMajor broadcast, ColMajor rejection, `[1,3]` both orders; docstring example RowMajor + error pair | good; check output-layout/TensorIterOrder nuance |
| `clip` | (b) | broadcast 228–244; output layout candidate/default 304–321 | warning 336–347 + paragraph 347–352 | only RowMajor (`doc_clip`); no error pair | add non-broadcastable RowMajor-error / ColMajor-accept example (e.g. `x` [2,3], `lo` [2]) and matching `doc_clip` test |
| `where` | (b) | 3-way broadcast 35–41; layout 12–31 | warning 222–233 + 315–342 | elaborated RowMajor-error/ColMajor-accept; `doc_where` matches (233–250) | complete; add device support separately |
| `pack_tri` | (b) | shape helpers 13–48; order text 137–145 | warning 133–139 + text | elaborated rank-3 RowMajor/ColMajor shape pair 166–183; `doc_tri` asserts both shapes | good |
| `unpack_tri` | (b) | shape helpers 64–86; order text 523–530 | warning 519–525 + text | no rank≥3 per-order example; `doc_tri` covers unpack at 2-D only | add rank-3 packed `[2,3]` RowMajor → `[2,3,3]` vs ColMajor `[3,2]` → `[3,3,2]` example + doc_draft |
| `pack_tri_with_output`, `unpack_tri_with_output` | (b) | same helpers; output shape checks | warnings 320–326, 723–729 + text | none per-order | if kept as full anchors, add per-order example/test or state pointer to `pack_tri`/`unpack_tri` (the output shape depends on order) |
| binary arithmetic (`add`…`shr`, methods, `_with_output`), binary assign, binary common tensor–tensor | (b) | arithmetic 309–310; assign 182–185; common 167–178; layouts above | module-level: arithmetic 5–7; assign 6–8; common no order sentence but examples RowMajor | only RowMajor module examples; no per-mode examples | module-level order class + warning div is the minimum if no item anchors; if item anchors are added, the anchor needs the warning + a per-mode example (or §4's rule for (b)) |
| binary common scalar forms, unary common, unary arithmetic (`neg`/`not`/`positive`) | (a) | no shape change/broadcast; layout K or input | module docs: arithmetic assignment "broadcast" only for binary; unary none | none needed | add one sentence to module docs for (a) families |
| `tril` / `triu` (C1) | (c) | `creation.rs:2911–2912, 3206–3207` | sentence + Overloads Table | C1 done | out of C3 scope |

Notes:

- Policy §4 anchors' (b) rule: "behaves differently under RowMajor and
  ColMajor" plus warning div and at least one elaborated per-order example
  (or an explicit cross-reference for pure variants). The current binary
  family modules have the prose but no warning div and no per-order example;
  if the module becomes the family anchor, add the warning div + a compact
  per-order pair (e.g. `add(&a, &row)` under RowMajor vs ColMajor; policy
  expects the anchor itself to carry the example, a link to `where`/`mapb`
  is not sufficient on its own).
- `TensorIterOrder::default()` is process-wide and changeable
  (`rstsr-common/src/flags.rs:120–152`; initial K). Output layouts of binary
  ops are C/F if the process default is C/F, else from device default order
  (device default is independent: `FlagOrder::default()` C unless `col_major`
  feature, changeable per device via `set_default_order`). `mapb` follows the
  same process-default C/F override; `map`/`mapi` always K. This distinction
  should be captured in the order prose for anchors that mention output
  layout.
- Existing examples always set `device.set_default_order(RowMajor)` as the
  first line, so doc_draft RowMajor tests don't prove order independence of
  code; the ColMajor cases explicitly recreate tensors after
  `set_default_order(ColMajor)` (`doc_where`, `doc_mapb`), which is the right
  pattern.

---

## 4. Counterparts (Array API 2024.12, NumPy pinned 2.5.2 checked out; probes 2.5.4)

### 4.1 Array API mapping (URLs follow the current RSTSR docs pattern)

Base: `https://data-apis.org/array-api/2024.12/API_specification/generated/array_api.<name>.html`; stubs:
`~/Git-Others/array-api/src/array_api_stubs/_2024_12/elementwise_functions.py`.

| RSTSR | Array API 2024.12 | Notes |
| --- | --- | --- |
| `add/sub/mul/div` native, `+ - * /` | `add`, `subtract`, `multiply`, `divide` | native same-dtype; `ext_add`…`ext_div` are the promoted counterparts. Array API `divide` always returns floating for integer inputs; RSTSR integer `div`/`ext_div` returns integer (gap). |
| `rem`, `rt::rem` | `remainder` | Array API remainder sign = divisor; RSTSR int rem = dividend sign (gap); float borrowed matches. |
| `bitand/bitor/bitxor` (and the Rust bitwise operators) | `bitwise_and/or/xor` | native same-dtype; `ext_*` promote; bool stays bool. |
| `shl/shr`, `<< >>` | `bitwise_left_shift`, `bitwise_right_shift` | native Rust semantics; `ext_shl`/`ext_shr` follow Array API count rules. |
| `pow` | `pow` | promotes; int negative exponent rejected (Array API unspecified; NumPy raises). |
| `maximum`, `minimum` | `maximum`, `minimum` | NaN propagates; tie → second operand (Array API unspecified; NumPy matches). Real only. |
| `atan2`, `copysign`, `hypot`, `nextafter` | `atan2`, `copysign`, `hypot`, `nextafter` | promote to float; bool/integer tensor operands converted; GPU dtype exclusions. |
| `log_add_exp` | `logaddexp` | name differs; CPU promotes to float/complex; CUDA same-dtype f32/f64 only. |
| `floor_divide` | `floor_divide` | promotes; int division by zero unspecified in Array API (CPU panics; GPU 0). |
| `equal/not_equal/greater/greater_equal/less/less_equal` + aliases | `equal`, `not_equal`, `greater`, `greater_equal`, `less`, `less_equal` | result bool; NaN rules; complex ordering not supported. |
| unary list (`sin`…`trunc`, `abs`, `sign`, `is_finite`, `is_inf`, `is_nan`, `signbit`, `conj`, `real`, `imag`, `inv`, `reciprocal`, etc.) | corresponding Array API unary funcs | integer→float conversion for trig/etc.; `ext_neg` = Array API `negative`; `-` = `neg` (no unsigned) |
| `clip` | `clip(x, /, min=None, max=None)` | one `(lo, hi)` tuple; `None` wildcard; strong scalar promotion; out-of-place only; no complex/bool. |
| `where` | `where(condition, x1, x2, /)` | bool condition; no one-arg form; scalar x/y; bool scalar rejected. |
| `%` (tensor–tensor), `matmul`, `ext_matmul` | `matmul`, plus `@` / `matmul` | RSTSR `%` = matmul, not remainder; Array API has `matmul(x1,x2)` and no `%`; NumPy `%` = remainder, `@` = matmul. |
| `map`, `mapv`, `mapi`, `mapvi`, `mapb`, `mapvb` | **no counterpart** | NumPy closest: `np.vectorize` / `np.frompyfunc` / ufunc `__call__` / `np.apply_along_axis`; all are Python-callable wrappers with different dtype/performance contracts. State "RSTSR extension; no Array-API function; NumPy has no direct closure-map API (nearest `numpy.vectorize`)". |
| `pack_tri`/`unpack_tri` family | **no counterpart** | NumPy has no packed-triangular storage; closest `np.tril_indices`/`triu_indices` (index arrays) or `np.tril`/`triu` (masking, no packing). RSTSR LAPACK-style extra (`numpy-cheatsheet.mdx`). |
| `tril`/`triu` | `tril(x, /, *, k=0)`, `triu(...)` | C1-done in `creation.rs`; mapping consistent. |
| `ext_neg`, `positive` | `negative` / identity | `positive` has no Array API function (identity); NumPy `np.positive`. |

### 4.2 NumPy counterpart and probe results (installed 2.5.4; source pinned 2.5.2)

| Behavior | NumPy 2.5.4 probe | RSTSR source/test | Status |
| --- | --- | --- | --- |
| integer remainder `[-7,7,-8,9] % [3,-3,2,-4]` | `[2, -2, 0, -3]` (divisor sign) | `[-1, 1, 0, 1]` (dividend sign; `test_arithmetic.rs:222–254`) | **confirmed difference, unregistered** |
| float remainder `[-7,7,-7,7] % [3,-3,-3,3]` | `[2,-2,-1,1]` | borrowed `rt::rem` same; CPU owned/`%=` Rust `%`; GPU all divisor sign | tracked (249–266) for float; int part missing |
| `np.divide(int,int)` | float64 | native `rt::div` int trunc toward zero; `ext_div` int result | **confirmed difference, unregistered** (Array API `divide` requires floating result for ints) |
| `np.floor_divide` | floored; float/integer mixed promotes | `ext_floor_divide` same; CPU zero/MIN panic vs GPU sentinel | partly tracked/tested; document panics/device |
| `np.left_shift(int8(1), 8)` / `np.right_shift(int8(-1), 8)` | `0` / `-1` | `ext_shl`/`ext_shr` same; ordinary `<<`/`>>` mask in release, panic debug (rustc probe) | **confirmed difference for ordinary shifts, unregistered** |
| `np.power(int, negative int)` | raises `ValueError` | `pow_f` → Err InvalidValue; `pow` panics; float base fine | matches NumPy; Array API unspecified |
| `np.maximum` NaN | propagates NaN | propagates | matches |
| `np.maximum([-0.],[+0.])`, `maximum([+0.],[-0.])` | second operand (`+0`, `-0`) | second operand (`test_comparison.rs:93–129`) | matches NumPy; differs IEEE 754-2019 |
| `np.clip(a)` / `np.clip(a, None, None)` | identity copy, **no error** | copy, array-API aligned | RSTSR doc claim "NumPy raises" is **stale/wrong** |
| `np.clip([0,5,10], 5, 2)` | `[2,2,2]` (all `a_max`) | `min(max(x,lo),hi)` → `hi` | matches; Array API says unspecified |
| `np.clip(f32, 0, 2)` | float32 (NEP 50 weak) | f64 under strong promotion | tracked (scalar promotion, 302–321 & clip 763–777) |
| `np.where(nonbool cond, x, y)` | truthiness | compile-time bool only | tracked (297–327) |
| `np.where(cond, x, True)` (bool scalar) | works | compile error (`num::Num` excludes bool scalar) | **unregistered difference/limitation** |
| `np.where(cond)` 1-arg | indices | not provided | tracked (329–341) |
| `np.fmax`/`np.fmin` | NaN-ignoring max/min | absent (only NaN-propagating maximum/minimum) | not tracked; mention in accordance/limitations |
| `np.logaddexp` | name `logaddexp` | `log_add_exp` | name mapping; CPU/GPU dtype divergence |

NumPy source anchors: `numpy/_core/fromnumeric.py:2246–2338` (`np.clip`
wrapper/doc; `min`/`max` keywords added 2.1; equivalent to
`minimum(a_max, maximum(a, a_min))`), `numpy/_core/_methods.py:96–107`
(ndarray `clip` → `_clip`: both `None` returns `um.positive(a)` without
raising; u8 + out-of-range int bounds special-cased), C
`numpy/_core/src/multiarray/calculation.c:797–824` (`PyArray_Clip` raises
ValueError only when called with both NULL — the ndarray path avoids it),
`numpy/lib/_twodim_base_impl.py:482–536` (`tril`/`triu` masking on last two
axes). The NumPy `clip` doc says when `a_min > a_max` all values become
`a_max`; NaN propagates.

### 4.3 Tracking corrections/additions recommended (details in §8)

- Fix `numpy_differences.md:769–770` (clip bound-less), `test_clip.rs:12,
  192`, `op_clip.rs:436–437`. The bound-less case is not a NumPy/Array-API
  difference today (both return a copy); remove that sentence from the
  tracking entry or reframe it as a historical note, keeping the `(lo, hi)`
  group and scalar-promotion parts.
- Fix `numpy_differences.md:246–247` ("rt::rem provides the NumPy-compatible
  remainder") → qualify floats and non-negative integers; note integer
  dividend-sign difference and `7 % &tensor` scalar-LHS.
- Add integer remainder sign entry; integer division (`/`, `ext_div`) vs
  NumPy/Array API; ordinary shift masking/debug-panic vs NumPy/Array API/ext;
  CPU/GPU `log_add_exp` promotion; `where` bool-scalar rejection; `fmax`/`fmin`
  absence; update clip entry with dtype (ExtReal only, no complex/bool) and
  NaN/lo>hi semantics; note `map`/`pack`/`unpack` have no counterparts (not
  differences, just extensions).
- `api_specification.md:316`: narrow the `%`/`rem` note (`tensor.rem(&other)`
  method exists; scalar `%` is remainder; only tensor–tensor `%` is matmul);
  maybe add integer rem/div and shift caveats or link the new anchors.
- `doc_coverage.csv:63–64, 80`: update notes to the chosen C3 treatment (see
  §8); the current "done via module docs" is only defensible after the module
  docs actually carry the required family-level contract and according
  notes, and after recording which item anchors exist.

---

## 5. `doc_draft` status (what exists, format assertions, gaps)

Files: `tests/doc_draft/operators/test_operators.rs` (328 lines, unchanged),
`tests/doc_draft/operators/test_tri.rs` (84), `tests/doc_draft/utility/
test_map_doc.rs` (129, live). `entry_row_cpu.rs:4–7` includes `doc_draft`.

| Test module | Docstrings it mirrors | Assertions | Gaps for C3 |
| --- | --- | --- | --- |
| `doc_arithmetic` (7–72) | `op_binary_arithmetic.rs:45–102` | format asserts add/sub/div/rem, `&a+&b`, `&a*&b`, `&af/&bf`, broadcast, `%`-vs-matmul; `to_vec` asserts `rem` | no `ext_*`/shift/scalar-LHS `%`; if adding a `rem` anchor, add integer-negative + scalar-LHS + float consumption cases; `%` warning is already exercised |
| `doc_comparison` (74–93) | `op_binary_common.rs:47–66` (prints `gt`/`eq`) | only `to_vec` for `gt`/`eq` | **policy §5.1:** displayed outputs must be format-asserted; add `format!` asserts (or stop printing); no NaN/ordering tests |
| `doc_maximum_minimum` (95–114) | module example maximum/minimum | only `to_vec` | format asserts missing; add NaN/tie if anchor created |
| `doc_unary` (116–150) | `op_unary_common.rs:20–40` | format asserts abs/square/sign/exp; `sin` printed + to_vec only (see 137–141) | assert `sin` format; if adding anchors for `signbit`/`abs` etc., add dtype cases (int/float/complex) |
| `doc_assign_forms` (152–186) | `op_binary_assign.rs:24–54` | format asserts `rt::add_assign`, `d += &b`, `rt::mul_assign` | no `%=` elementwise-vs-`%`-matmul example (warned in module only); no scalar/owned RHS broadcast example; `div`/`rem` int panics not in doc_draft (leave to core tests) |
| `doc_pow` (188–204) | `op_binary_common.rs` pow example | format assert `rt::pow(&a, 2)` | good; maybe add mixed-promotion / negative int error in doc_draft (fallible) |
| `doc_where` (206–274) | `op_where.rs:254–279, 315–342, 292–311` | format asserts basic, scalar, ColMajor order; overload-snippet forms (tensor/refs, view by value, scalar x/y); RowMajor error (`where_f`) | good; bool-scalar rejection optional (compile-fail can't run); device support is prose only |
| `doc_clip` (276–328) | `op_clip.rs:361–389, 391–421`; tests `(None,None)` | format asserts scalar, tensor+None, both-None; duplicates Overload List snippet | **no per-order example**; no non-broadcastable error pair; no NaN/lo>hi; add `doc_clip` cases |
| `doc_tri` (test_tri.rs) | `op_tri.rs` examples | format asserts pack_tri, pack_tril Row/Col shapes [2,3]/[3,2], unpack Sy/N, both `_with_output` forms | no rank≥3 unpack per-order; no `*_with_output` ColMajor; errors only in core_func (`test_with_output`), not doc_draft |
| `doc_map` (test_map_doc.rs 11–69) | live `map`/`mapi`/`mapb` anchors; `mapv` example (variant minimal-plus for `mapv`/`mapvi`/`mapvb`) | format asserts map, mapv, mapi, mapb; writer added `test_doc_dtype` (map dtype change) | no `map_f`/`mapi_f` error paths; no `mapb` device mismatch; `mapvb`/`mapvi` absent; `*_fnmut` absent; `mapi` broadcasted-layout panic untested; decide whether a visible `mapv` micro-example is wanted (executable-only coverage is allowed by the overload reference) |
| `doc_mapb` (test_map_doc.rs 71–129, new) | live `mapb` anchor | RowMajor broadcast, ColMajor error (`mapb_f`, asserts error text), `[1,3]` RowMajor and ColMajor results with format asserts | good; matches new anchor (anchor asserts only `is_err`, test asserts message — acceptable but note message brittleness). **Comment/claim issue:** the `[1,3]` case says ColMajor "broadcasts on the leading axis instead", but a `[1,3]` operand broadcasts its size-1 axis under both orders; the differing result comes from `arange().into_shape([2,3])` using the device default order (`reshape.rs:10–21`), so the logical `a` itself differs. Fix the comment or replace the second case with `[2]` against `[2,3]` (RowMajor error, ColMajor success, `b[i]` per row). |

Notes:

- Policy §5.1: doc_draft is written first and visible docstring examples
  assert real output; displayed `println!` output with only `to_vec` checks
  (comparison, maximum/minimum) needs format assertions.
- Borrowed/owned call forms in doc_draft: `doc_arithmetic` uses `&a + &b`,
  `&a * &b`, `&af / &bf`; no owned/owned; fine for examples, keep executable
  coverage broader if desired.
- Map tests live in `utility` (tracker row `map_elementwise.rs` category
  `utility`, batch 4); new `doc_mapb` was added there, not `operators`.
- Core_func coverage (not doc_draft, for reference): `test_arithmetic.rs`
  (all arithmetic/rem/floor_divide/pow/ext_neg/atan2/copysign/hypot/nextafter),
  `test_comparison.rs`, `test_clip.rs`, `test_where.rs`, `test_tri.rs`.
  `test_clip.rs:9–14` header and `:186–192` comment repeat the stale NumPy
  claim; fix when touching docs/tests.

---

## 6. Doc defects (numbered; exact lines at snapshot)

### `op_clip.rs`

- **D-CL-1 (must):** 436–437 stale/false NumPy claim: "NumPy's bound-less
  `clip(a)` instead raises `ValueError`." False for NumPy 2.5.2/2.5.4:
  `_methods._clip` returns `um.positive(a)` when both bounds are None
  (`_methods.py:96–107`; probe `np.clip(a)` / `np.clip(a, None, None)` returns
  a copy). The Array API explicitly requires the same: "If both `min` and
  `max` are `None`, the elements of the returned array must equal the
  respective elements in `x`" (`_2024_12/elementwise_functions.py:860–862`).
  So array-API alignment and NumPy 2.1+ agree with RSTSR; only a direct C
  `PyArray_Clip` call with both NULL raises (`calculation.c:797–824`). Remove
  the claim and either delete or rewrite the corresponding
  `numpy_differences.md:769–770` entry (it is not a difference today);
  fix `test_clip.rs:12, 192` comments.
- **D-CL-2:** `# Overload List` 391–421 duplicates the `# Parameters`
  enumeration and repeats the same RowMajor example (tensor+scalar,
  scalar+None) already shown at 361–389; only the `(None, None)` case is new.
  Migrate to O1 (or O2): keep one forms section/parameter-level `Overloads:`,
  keep one example per distinct behavior (scalar; tensor+None; both None),
  delete duplicated snippet.
- **D-CL-3:** no `# Device support` section. CPU serial, rayon/BLAS/Faer,
  CUDA, HIP all implement clip; dtype limits (real only; GPU excludes
  half/complex and bool-only) and `ExtReal` bound should be stated.
- **D-CL-4:** dtype restrictions are undocumented: complex and bool-only
  tensors are compile-time unsupported (`ClipRes: ExtReal`); scalar bounds
  are limited to the 11 `ClipScalar` types (no half/bf16/complex/i128/u128/
  isize/usize), while tensor bounds may use other dtypes. `bool` is in
  `ClipScalar` (promotes against numeric tensors) but cannot bound a bool
  tensor. `Some(v)` in `(Some(v), ...)` is not promoted (must be tensor
  dtype); only bare scalar bounds promote strongly. State in Parameters.
- **D-CL-5:** no statement that NaN in input/bounds propagates and that
  `lo > hi` yields `hi`; Array API calls both unspecified, NumPy:
  NaN propagates, `lo > hi` → all `hi`. Add to Notes/Parameters.
- **D-CL-6:** order (b) has no per-order example and no doc_draft pair; add
  RowMajor-error / ColMajor-accept example (e.g. `x` shape `[2,3]`, `lo`
  shape `[2]`) to anchor + `doc_clip`.
- **D-CL-7:** `# Panics` 441 "bounds are on a different device than `a`" —
  scalar/None bounds cannot differ; tensor bounds can. Fine but clarify.
- **D-CL-8:** `# Returns` says "broadcast shape and promoted dtype of the
  operands" — with `(None, None)` there is only `a`; with `Some(v)` sides
  type `TA`; left-associated promotion order not stated. Clarify.
- **D-CL-9:** `clip_f` minimal see-also okay; method form is on trait
  `TensorClipAPI`, `a` must be `&TensorAny` (owned/view fail) — state the
  accepted call forms once canonically.
- **D-CL-10:** "similar function from other crates/libraries" and Notes both
  link NumPy/Array API; fine, keep one canonical accord section with links.

### `op_where.rs`

- **D-WH-1:** `# Overload List` 281–311 repeats the Forms enumeration already
  in `# Parameters` 235–246 (nested `Overloads:` sub-bullets) and its snippet
  repeats 254–268. Keep one canonical presentation (O1 with parameter-level
  `Overloads:` under `x`/`y`, including "at least one tensor"; drop Overload
  List + its duplicate snippet or convert to `# Call forms` and drop nested
  sub-bullets).
- **D-WH-2:** no `# Device support`. CPU/CUDA/HIP all implement `where`;
  condition is `&TensorAny<bool>` only; dtype promotion applies to x/y;
  GPU dtype limits per `crates-device/rstsr-cuda/src/lib.rs:25–27`.
- **D-WH-3:** bool scalars are rejected by the public scalar tier
  (`TY: num::Num`; `test_where.rs:241–242`), and both-scalar is rejected
  (trait impls only cover one tensor); Parameters says "scalar operand" and
  Overload List says "at least one of x and y must be a tensor", but the
  bool-scalar limitation is absent from the accord notes/tracking.
- **D-WH-4:** `# Returns` says "promoted dtype of the tensor operands" —
  mention left-first promotion (`x` then `y`, `TX::Res = TX ⊔ TY`), cond
  ignored; output layout rule (common copy layout candidates agree, else C/F
  by default order) is not stated.
- **D-WH-5:** `where_f` minimal; method form is on `TensorWhereAPI` for
  `&TensorAny<bool>` condition; state call forms (cond must be referenced;
  no owned cond) explicitly.
- **D-WH-6:** `# Notes` currently lists three differences (good); add
  bool-scalar/both-scalar notes or state in Parameters; verify Array API
  wording "condition should have boolean dtype" (stub) and NumPy
  truthiness/1-arg (already tracked).

### `op_tri.rs`

- **D-TR-1 (must):** no `# Notes of API accordance` anywhere. This family has
  **no** Array API/NumPy function; state that explicitly and identify the
  nearest NumPy tools (`np.tril`/`triu`, `np.tril_indices`/`triu_indices`);
  note it is an RSTSR LAPACK-style extra. Avoid claiming Array API
  conformance.
- **D-TR-2:** no `# Device support` (CPU serial/rayon-BLAS/Faer/CUDA/HIP all
  implement; CUDA/HIP constraints; CPU pack `Clone` vs unpack
  `ComplexFloat`; CUDA pack `CudaDType` vs unpack `CudaDType + ComplexFloat`).
  Also state the dtype asymmetry: pack accepts integers/bool/complex, unpack
  requires floating/complex (`ComplexFloat`).
- **D-TR-3:** `unpack_tri` has no per-order elaborated example (rank≥3), and
  `doc_tri` has no rank≥3 unpack case; `pack_tri` has one. Add packed
  `[2,3]`/`[3,2]` RowMajor/ColMajor example for unpack.
- **D-TR-4:** `pack_tri_with_output`/`unpack_tri_with_output` anchors have no
  per-order example; if full anchors are kept (O5 justified by distinct
  result/ownership contract), add a compact per-order note/example or point
  to `pack_tri`/`unpack_tri`'s elaborated example; their `# Examples` are
  RowMajor only.
- **D-TR-5:** `pack_tri` first paragraph (128–130) says the triangle is
  visited "in the device default order", which is ambiguous for a packed
  vector (the packing order is LAPACK lower/upper column-major order; the
  input block/axis placement depends on default order). Clarify: block
  placement by default order; packed entry order is lower/upper triangle by
  columns (LAPACK-style).
- **D-TR-6:** minimum rank/error conditions: `pack_tri` needs at least two
  axes, `unpack_tri` at least one; too-few-axes errors occur in
  `dim_split_at` before the documented square/triangular checks, and the
  error message is not described. `# Panics` only mentions square/triangular
  shape. Add rank requirement; mention `_f` error variants.
- **D-TR-7:** `pack_tri`/`unpack_tri` `# Parameters` do not state dtype limits
  or output allocation layout (C/F preference of input, else default order);
  `# Returns` says only "new owned tensor". Add layout/ownership sentence.
- **D-TR-8:** `unpack_tri` `FlagSymm` semantics are well described (530–541),
  but need a note that `He`/`Ah` conjugate only the mirrored off-diagonal
  (diagonal is used as-is) and that `Sy`/`He`/`Ay`/`Ah` require logically
  consistent packed data; state `He`/`Ah` complex relevance. Also
  `FlagSymm`/`FlagUpLo` link to external docs?
- **D-TR-9:** convenience variants (`pack_tril`, `pack_triu`, `unpack_tril`,
  `unpack_triu`, and methods) are minimal see-also; confirm tracker's
  "variants minimal" claim is acceptable; `pack_tri_f` minimal has no
  "fallible" note beyond "See also" (it is a variant; fine).
- **D-TR-10:** no mention that `pack_tri`/`unpack_tri` output shape/memory
  order is non-obvious for rank≥3 in `*_with_output` (output shape check uses
  input layout's block position).

### `op_binary_arithmetic.rs`

- **D-AR-1:** line 14 lists rust operators including `%` as a family operator,
  but tensor–tensor `%` is matmul; scalar-lhs `%` is remainder; tensor–scalar
  `%` does not exist. Remove `%` from the list or parenthesize "(except `%`,
  see below)" and mention scalar `%` in the warning/`rem` anchor.
- **D-AR-2 (must):** no `# Notes of API accordance` / inline differences.
  Needed mapping: `add/sub/mul/div` ↔ Array API `add/subtract/multiply/divide`
  (native same-dtype vs `ext_*`; integer division/conversion caveats);
  `rem` ↔ `remainder` (integer sign, float ownership split); bitwise/shift ↔
  `bitwise_*` and `ext_shl`/`ext_shr` boundary vs Rust masking; `%` ↔
  `matmul`/`@`; scalar conversion `From` (no promotion) vs NumPy; no `ext_rem`
  because rem native does not promote.
- **D-AR-3:** no order-class warning div/elaborated per-order example for the
  binary broadcast family; module has trailing/leading prose and link only.
- **D-AR-4:** scalar conversion rule and no-promotion rule are not stated in
  the module docs; this is the most likely user surprise after `%`
  (`f32` tensor + `f64` scalar fails; `i32` tensor + `i64` scalar fails while
  `ext_add`/`maximum` promote). State in module and `add` anchor.
- **D-AR-5:** no `# Panics`/device mismatch/broadcast error statements;
  CPU integer `/`/`%` panics are noted (35–36) but not broadcast/device
  errors or `_with_output` constraints; no `# Device support` (integer
  division/remainder and shift GPU divergence).
- **D-AR-6:** `_with_output`/`_with_output_f` have no item docs; inherent
  methods have none; 20+20 generated items rely on shared one-line docs.
  If only high-value anchors get item docs, ensure `_with_output` constraints
  and free-fn vs method forms are in the module/anchor call forms.
- **D-AR-7:** `rem` has no item anchor and no warning of its own; given the
  `%` surprise and the integer sign/consuming differences, it should be the
  first new full anchor in this module (or the warning must be expanded to a
  full mini-contract).
- **D-AR-8:** `ext`/shift boundary prose lives only in
  `api_specification.md:306`; repeat or link from `op_binary_common` module
  docs (and `shl`/`shr` context) so anchor pages are self-contained.
- **D-AR-9:** `add`/`sub`/... docs do not mention that `a + b` may take
  `TensorCow` / owned operands and reuse buffers (ownership/consumption
  side effects of in-place/consume forms and when allocation happens); add
  one ownership/call-form paragraph if `add` gets an anchor.

### `op_binary_assign.rs`

- **D-AS-1:** all 20 free fns + 10 traits have no docstrings; module docs are
  the only text. Add minimal item docs or a family-anchor module doc with
  clear canonical call forms.
- **D-AS-2:** no `# Notes of API accordance`/device support. `%=` elementwise
  vs `%` matmul is well warned (11–22); add that scalar RHS must match
  destination dtype; owned/&ref RHS forms; destination non-broadcasted;
  RHS broadcasts to dest; CPU float `%=` fmod vs borrowed `rem`;
  integer `%=` dividend sign vs NumPy remainder; GPU float divisor sign;
  CPU int zero/MIN panics vs GPU sentinels.
- **D-AS-3:** module docs (16–20) attribute the panic only to "CPU reference
  devices"; clarify GPU returns sentinels (from CUDA/HIP crate docs) under
  device support.
- **D-AS-4:** no per-order example for the RHS-broadcast-against-destination
  behavior; at minimum a `(b)` warning div in module docs (or anchor).
- **D-AS-5:** integer overflow of `+=`/`*=` debug vs release not stated
  (Rust primitive semantics; `wrapping` not used). Mention under device/language
  notes if space permits.

### `op_binary_common.rs`

- **D-BC-1:** all 72 free fns (24 primary + 6 aliases ×4) and 24 traits have
  **no item docstrings**. Module docs list only 24 names; aliases
  (`equal_than`, `less_than`, `greater_than`, `less_equal_to`,
  `greater_equal_to`, `not_equal_to`) are absent from the module text (only
  `eq`/`ne`/`gt`/`ge`/`lt`/`le` appear at 7–8).
- **D-BC-2 (must):** no `# Notes of API accordance`. Needed: Array API/NumPy
  mapping for all 24 + aliases; `ext_*` roles; `log_add_exp` ↔ `logaddexp`
  (name + CPU/GPU dtype divergence); `atan2(y, x)` argument order;
  `copysign`; comparisons return bool and operators are not overloaded;
  NaN/complex/bool restrictions for max/min/comparisons; `maximum`/`minimum`
  tied-second operand; `floor_divide` zero-divisor behavior; `pow` negative
  integer exponent.
- **D-BC-3:** module docs mention promotion only for `pow` and the `ext_*`
  paragraph; they do not state that `maximum`, `minimum`, `floor_divide`,
  `atan2`, `copysign`, `hypot`, `nextafter`, `log_add_exp` also promote
  (and convert integer/bool to float for the real special functions). This is
  a large accuracy gap; add a promotion table/paragraph.
- **D-BC-4:** no `# Device support`/panics/order class. GPU exclusions
  (half/complex/bool-only for max/min/floor_divide; half/bool-only for pow;
  special-func exclusions; same-dtype logaddexp) and CPU-vs-GPU sentinels for
  floor_divide/pow belong in device support. No warning div for broadcast
  order; no per-order example.
- **D-BC-5:** scalar forms in common strongly promote and have output layout
  K (not device-order); accepted scalar tier excludes bool; say so.
- **D-BC-6:** no owned-operand or `_with_output` forms; say "pass references
  or views" in Parameters/examples. Calls like `ext_add(a, &b)` with owned `a`
  do not compile.
- **D-BC-7:** `log_add_exp` formula/overflow/NaN behavior (CPU `(exp(a)+
  exp(b)).ln()` can overflow where `fmax`-stabilized `logaddexp` would not)
  not documented; if claiming NumPy parity, note this. NumPy's `np.logaddexp`
  uses a stabilized formulation; RSTSR CPU deliberately matches its simple
  formula (`crates-device/rstsr-cuda/src/operators.rs:484–489` comment "CPU
  parity rules"). Be conservative: state formula and that overflow behavior
  follows it.

### `op_unary_common.rs`

- **D-UN-1 (must):** 13–14 "Most functions require float or complex dtypes"
  is imprecise: trig/log/etc. accept integer tensors and convert to
  `f64` (via `DTypeIntoFloatAPI`); `ceil/floor/trunc/round/sign/abs/square/
  ext_neg` accept integers; `conj` on integers returns `f64` (quirk);
  `is_finite`/`is_inf`/`is_nan` exclude ints/bool; `signbit` accepts
  ints/floats; complex support varies. Replace with a dtype/output table or
  grouped bullets.
- **D-UN-2:** no `# Notes of API accordance`, no `# Device support`, no
  `# Panics`/order note; all 68 free fns + 34 traits have no item docs. If
  module-level family anchor is chosen, it needs accordance (Array API unary
  list, NumPy names, `ext_neg` ↔ `negative`, `sign` NumPy conventions,
  `signbit`, `round` ties-to-even, complex results, integer conversions),
  order (a) sentence, output layout K, owned-in-place rule, and panics/domain
  notes (NaN, `sqrt` of negative → NaN, `log` of zero → -inf, etc.).
- **D-UN-3:** output dtype changes (`abs`/`real`/`imag` complex → real;
  integer → float for trig/log; `is_*` → bool) are undocumented. State.
- **D-UN-4:** owned in-place limitation (TOut = T only; fallback for owned
  broadcasted) is undocumented; `sqrt(owned_i32)` / `abs(owned_c64)` fail to
  compile while `sqrt(&owned_i32)` works. Add call-form note.
- **D-UN-5:** `is_finite`/`is_inf`/`is_nan`/`signbit` return bool; their
  `_f` forms; no in-place; document that these are not tensor-bool masks but
  boolean tensors (and which inputs are accepted).
- **D-UN-6:** `conj` integer → f64 may surprise; either document explicitly
  or treat as a defect to decide (not fix in docs work); at least do not claim
  integer preservation for `conj`.
- **D-UN-7:** `positive` lives in `op_unary_arithmetic`; module docs there
  have no accordance/order/device/panic sections and no per-item docs for 6
  free fns + 6 methods + `-`/`!` operators. `positive` identity/no-copy
  ownership behavior is only in tests; document in an anchor or module group.
- **D-UN-8:** `square` integer overflow behavior (debug panic/release wrap) and
  `neg` unsigned exclusion (`ext_neg` covers it) are not in the unary module
  docs; `api_specification.md:295` covers `ext_neg`/`neg` at a high level.

### `map_elementwise.rs` (live; line numbers may shift)

- **D-MP-1:** The device-support paragraph in `map`/`mapi`/`mapb` (live 334,
  465, 626) names only `DeviceCpuSerial` and `DeviceFaer`; include the CPU
  BLAS devices (`DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`,
  `DeviceKML`, `DeviceAccelerate`), each implementing the closure ops in its
  own `rayon_auto_impl/op_with_func.rs`. `DeviceCpuRayon` is the shared base
  device; it is not one of the types for which the closure
  `rayon_auto_impl` impls are written (`DeviceRayonAutoImpl` aliases
  `DeviceFaer`; each BLAS crate aliases its own device).
- **D-MP-2:** `*_fnmut` docs (live 27–148, 169–260) still say "compile-time
  absent on the parallel devices"/"single-threaded"; make explicit that only
  `DeviceCpuSerial` implements the `dyn FnMut` closure traits, and that
  stateful closures must not depend on visit order/count. Consider one shared
  module paragraph rather than repeating in 12 minimal docs.
- **D-MP-3:** `mapb` `# Returns` (live 619–624) says layout follows binary
  rule; add the process-wide `TensorIterOrder::default()` C/F override
  (live 573–579) and note the initial default is K. Similarly `mapb`'s
  order paragraph is good; check it aligns with `doc_mapb`.
- **D-MP-4:** At the 22:46 snapshot `mapv`/`mapvi`/`mapvb` were see-also-only;
  the writer has since given all three minimal-plus summaries with `T: Clone`
  notes (live 396–418, 511–535, 706–740). `mapvb`/`mapvi` still have no
  docstring example, and `doc_map` exercises `mapv` with the old `/2.0`
  example (now executable-only coverage of a minimal-plus variant). Either
  keep a visible `mapv` micro-example or explicitly accept broader executable
  coverage per overload reference; tracker row 64 should match the final
  decision.
- **D-MP-5:** `mapb_fnmut`/`mapvb_fnmut` See also point to `mapb`/`mapvb`
  (not `map_fnmut`), and `mapvb` points to `mapb`; ensure the See-also graph
  lets a reader discover the in-place `mapi`/`mapvi` and fnmut anchors from
  every variant. Current `map` See also includes mapv/mapi/mapb/map_fnmut —
  good; `mapb` See also lists only `map` (live 680–689) and misses
  `mapv`/`mapvb`; add if useful.
- **D-MP-6:** `mapb` `# Panics` says device mismatch/broadcast only; `mapb_f`
  can also fail on device op errors/allocation; `map`/`mapi` panics wording
  is fine. For `mapb` the fallible forms and non-broadcast error should be
  tested in doc_draft (`doc_mapb` covers broadcast error; device mismatch is
  hard to test on one device).
- **D-MP-7:** `mapi`'s broadcasted-layout panic ("cannot map in place on
  broadcasted tensor") is documented but not tested in `doc_map`;
  add a `mapi_f` test on a broadcasted layout (construct via
  `Layout::new(..., [0,1], 0)` like `test_tri.rs:268–271`).
- **D-MP-8:** ordering of `map_f` relative to `map` (`map_f` minimal before
  the anchor) is fine (anchor order is a readability choice); the module
  `//!` anchor list already names `map`, `mapi`, `mapb` — good.
- **D-MP-9:** `map` "output layout is the copy layout of the process-wide
  `TensorIterOrder::default` order (initially `K`...)" — accurate; note
  `TensorIterOrder::default` is changeable at runtime through
  `ChangeableDefault`/`set_default` (initial K), and does not follow device
  default order. `mapi` says "layout unchanged" — accurate (except greedy
  traversal layout is internal only).
- **D-MP-10:** `T: Clone` requirement for `mapv`/`mapvi`/`mapvb` and `Send +
  Sync` closure bounds are not all in Parameters; ensure each minimal variant
  either links to anchor or states its extra bound (`mapv` needs `T: Clone`).
- **D-MP-11:** `doc_mapb::test_doc_orders` (`test_map_doc.rs` ~106–129) comments
  and the new per-order test claim ColMajor "broadcasts on the leading axis
  instead" for `[2,3]` with `[1,3]`. That is not a broadcast-axis difference
  (the size-1 axis broadcasts in both orders); the values differ because
  `arange().into_shape([2,3])` reshapes in the device default order, changing
  the logical `a`. Correct the comment or switch to a genuinely order-sensitive
  pair (`[2,3]` with `[2]`: RowMajor error, ColMajor success; or keep `[1,3]`
  but explain the reshape-order dependency). The `[2,3]` with `[3]` error case
  in the same test is a true order contrast.

### Cross-doc / tracking

- **D-DOC-1:** `api_specification.md:316` `%`/`rem` note says only usual
  function works and `tensor.rem(&other)` is not recommended; `tensor.rem`
  method exists and scalar `%` works. Reword to "tensor–tensor `%` is matmul;
  use `rt::rem` or `tensor.rem` for elementwise remainder; `7 % tensor` is
  elementwise, `tensor % 7` is unavailable." Keep "prefer free function".
- **D-DOC-2:** `numpy_differences.md` corrections listed in §4.3.
- **D-DOC-3:** `doc_coverage.csv` rows 63/64/80 must be rewritten to reflect
  what C3 actually did (family module anchors vs item anchors, `mapb` anchor,
  `mapv` variant status, device/order notes). Current wording overstates
  compliance.
- **D-DOC-4:** `test_clip.rs:9–14, 186–192` comments and
  `numpy_differences.md:769–770` repeat the stale NumPy claim.

---

## 7. Runtime findings, hazards, and conservative doc advice

These are the non-obvious behaviors the prose must not contradict. Source
evidence is cited; no RSTSR runtime was executed in this scout.

1. **`%` overload map:** tensor–tensor `%` = matmul; `7i32 % &tensor` and
   `7.0 % &tensor` = elementwise remainder; `&tensor % 2` does not compile
   (use `rt::rem(&a, 2)` or `a.rem(2)`); `%=` = elementwise remainder. Never
   write "`%` is remainder" or "`rt::rem` is the only spelling".
2. **Integer remainder sign:** `rt::rem` integer keeps dividend sign on all
   routes/devices; NumPy/Array API use divisor sign. Negative operands are
   the only divergence; positive operands match. Doc wording: "integer
   remainder follows Rust `%` (sign of dividend), which differs from NumPy /
   Array API `remainder` for negative operands." Do not stamp
   "NumPy-compatible" without this qualification.
3. **Float remainder ownership split:** borrowed `rt::rem`, scalar forms,
   `rem_with_output` are floored (sign of divisor) on CPU and GPU; consuming
   lhs/rhs (`rt::rem(a_owned, ...)`, `rt::rem(&a, b_owned)`) and
   `rem_assign`/`%=` are Rust `%` (fmod, dividend sign) on CPU, divisor-sign on
   GPU. Example: `-5.5 % 2.0` = `-1.5` on CPU `%=` vs NumPy `0.5`.
4. **Integer division:** `rt::div`/`/` truncates toward zero; `ext_div` on
   integer inputs stays integer (Array API requires floating result for
   integer inputs; NumPy returns float64). CPU integer `/` and `%` panic on
   zero and signed MIN/-1 in both debug and release; CUDA/HIP return
   `0`/sentinel values. `floor_divide` similar: integer `div_floor`; CPU zero
   and MIN/-1 panic, GPU returns sentinels. Docs must not promise "array-API
   `divide`/`remainder` conformance" for integer inputs; track these.
5. **Shifts:** ordinary `<<`/`>>`/`shl`/`shr` use Rust primitive semantics;
   release masks count (`1i8 << 8 == 1`, `-1i8 >> 8 == -1`, `1i8 << -1 ==
   -128`; rustc release probe), debug panics on out-of-range/negative counts.
   CUDA/HIP mask explicitly. `ext_shl`/`ext_shr` implement Array API boundary
   rules on every device (left 0, right saturate). Never suggest ordinary
   shift == `np.left_shift` at the boundary; point to `ext_shl`/`ext_shr`.
6. **Unary integer conversions:** trig/log/sqrt/etc. accept integer tensors
   but return floating (`i32` → `f64`); `ceil/floor/trunc/round/sign/abs/
   square/ext_neg` preserve integers; `conj` on integers returns `f64`;
   `is_finite`/`is_inf`/`is_nan` need floats/complex. `abs`/`real`/`imag`
   return real-valued output for complex inputs and cannot run in-place on
   owned complex tensors; pass `&a` when output dtype differs.
7. **Owned reuse:** unary `neg`/`not`/same-type math mutate owned tensors in
   place (broadcasted owned falls back to copy); owned `positive` is identity
   (same allocation); output-changing unary ops, `ext_*`, common-family
   functions and `where`/`clip` do not accept owned operands (use
   `&a`/`a.view()`). `rt::where` cond must be `&TensorAny<bool>`; bool scalars
   are rejected. `_with_output` is free-fn only, requires non-broadcasted
   output on the same device and exact broadcast shape.
8. **Order-dependent shapes/errors:** binary broadcast (`add`, `maximum`,
   `where`, `clip`, `floor_divide`, ...) aligns trailing axes under RowMajor
   and leading axes under ColMajor; the same shapes can be accepted under one
   order and fail under the other. `[2,3]` with `[3]`: accepted RowMajor,
   rejected ColMajor (`2` vs `3`). `[2,3]` with `[1,3]`: accepted under both
   with the *same* axis mapping (the size-1 axis broadcasts), so the same
   logical inputs give the same values; however, building the operands with
   order-sensitive constructors (`rt::arange(...).into_shape([2,3])`; reshape
   defaults to the device order, `reshape.rs:10–21`) yields different logical
   `a` values under the two orders, which is what the `doc_mapb` `[1,3]` case
   actually shows. A cleaner pure-broadcast contrast is `[2,3]` with `[2]`:
   rejected RowMajor, accepted ColMajor with `b[i]` per row. Output layout can
   be C/F by device default order when input copy layouts disagree;
   process-wide `TensorIterOrder::default` C/F can override for
   arithmetic/mapb; the initial default is K.
9. **`clip` hazards:** both bounds absent returns a copy (not an error);
   `lo > hi` returns `hi`; NaN propagates; result dtype is left-associated
   promotion of `(a, lo, hi)`; a differently-typed scalar bound can widen
   (`f32` tensor + `i64` bound → `f64`, unlike NumPy NEP 50), whereas
   `Some(v)` must already be the tensor's dtype; `(None, None)` is accepted.
   Complex/bool tensors are compile-time unsupported. `u8` tensor with
   out-of-range int bounds promotes instead of NumPy's casting/identity
   special path (coverage row 224 marks it partial).
10. **`where` hazards:** condition is strictly bool (no truthiness); no
    one-arg form; x/y promotion only; both scalar not accepted; bool scalar
    not accepted; unselected branch's conversion is skipped on CPU (so NaNs
    there are harmless, but the compile-time result dtype is still the
    promoted dtype).
11. **`pack_tri`/`unpack_tri` hazards:** no Array-API/NumPy counterpart; pack
    accepts integer/bool/complex on CPU (`Clone`), unpack requires
    `ComplexFloat` (float/complex); non-square block / non-triangular packed
    length are errors (panic or `_f` Err); too-few axes error in split; order
    changes which axes are the block and where the packed axis goes; output
    allocation layout follows input C/F preference else device default.
    `He`/`Ah` conjugate mirrored off-diagonals; diagonal untouched.
12. **Map hazards:** no GPU closure support (compile-time absent; a host
    closure can't cross into a kernel); `FnMut` variants only on
    `DeviceCpuSerial`; non-`FnMut` closures may run in parallel on rayon
    devices, so interior mutability races are user responsibility; visit
    order/count not a contract (blocked/parallel paths); `mapi` rejects
    stride-0/broadcasted layouts instead of falling back; no fallible
    closures (closure returns a value, not `Result`); `mapv`/`mapvi`/
    `mapvb` require `T: Clone`.
13. **Device-dependent numeric differences:** maximum/minimum tie and NaN
    payload rules (CPU/GPU consistent per tests, but Array API leaves tie
    unspecified); `hypot`/`atan2`/`copysign` numerics per CUDA crate docs
    (vendor libdevice vs glibc/libm; do not promise bit-identical results);
    `log_add_exp` CPU promotes/complex-capable vs GPU same-dtype f32/f64.
14. **Never run probe:** this report is source-derived; the only runtime
    probes were Python/NumPy 2.5.4 and a standalone `rustc` shift probe. No
    `cargo test`, no GPU execution. The writer should rely on the existing
    committed tests (they encode the CPU expectations cited above) and run
    the C3 doc_draft/doctests before finalizing.

---

## 8. Recommended O-labels, anchors vs variants, and consolidation

Policy refs: §9 (anchors = `rt::` free fns and `TensorAny` methods, full-tier;
trait files get module `//!` only; `%` surprise explicit), §1.3 / §1.4
(anchors/variants, minimal variants), §4 (order classes), §5 (doc_draft
first), overload reference `O0`–`O5` (one canonical call-form presentation;
visible examples only for distinct behavior; executable doc_draft coverage may
exceed visible examples).

### 8.1 `clip` — **O1 (parameter-level)**; keep one full anchor

- **Why O1:** one operation, one `(lo, hi)` tuple argument group; per-side
  bound kind (scalar / tensor / `None`) changes accepted inputs but not the
  result kind (always a new promoted tensor). If the writer prefers a
  canonical `# Call forms`, O2 is acceptable, but O1 avoids re-creating an
  overload section. (Do not keep `# Overload List`; it is duplication.)
- **Consolidation:** keep `# Parameters`; add a single `Overloads:` sub-bullet
  under the bound description with the three bound kinds and the "at least
  one side may be absent; `Some(v)` = tensor-dtype scalar; bare scalars
  promote strongly" rules. Move `(None, None)` identity and the tensor+None
  behavior into behavior notes; examples: scalar bounds; tensor bound + None;
  both None; add the new per-order example. Delete 391–421 and duplicate
  snippet.
- **Content fixes:** stale NumPy claim; dtype/`ExtReal`/`ClipScalar`
  limitations; NaN/lo>hi; device support; `Some(v)` nuance; order (b) example;
  left-associated promotion; `a` must be `&TensorAny`; call forms `rt::clip
  (&x, (lo, hi))`, `x.clip((lo, hi))`, `rt::clip_f`; panic notes; see also.
- **doc_draft:** extend `doc_clip` with per-order error/success pair; keep
  `(None, None)`; add NaN / lo>hi cases; add format asserts. Fix
  `test_clip.rs` comment.
- **Tracker:** row 63 note `clip` O1 + order (b) + per-mode doc_draft +
  device support; `numpy_differences` clip fix.

### 8.2 `where` — **O1 (parameter-level)**; keep one full anchor

- **Why O1:** single `(cond, x, y)` argument group; kind variation is
  per-operand (tensor/view/scalar), no tuple-group alternatives. `# Overload
  List` 281–311 is duplication of Parameters; remove it and its snippet, or
  if retaining a separate `# Call forms` (O2), delete the nested `Overloads:`
  bullets under `x`/`y` so the enumeration appears exactly once. Prefer O1:
  `Overloads:` under `x` (and "same forms as x" under `y`), plus the
  at-least-one-tensor rule, and a visible overload-snippet example (or keep
  the elaborated Row/Col example only; the existing overload snippet forms
  are already in `doc_where`).
- **Content fixes:** device support; bool scalar and both-scalar rules;
  output layout/promotion wording; `where_f`; call forms (`&cond` required,
  `cond.r#where(x, y)`); keep existing (b) example and Notes.
- **doc_draft:** already good; add a RowMajor/ColMajor note for scalar x/y?
  Not needed; optional bool-scalar compile-fail cannot be a doc test.
- **Tracker:** row 63 `where` O1 + device support; tracking: add bool-scalar
  and both-scalar notes (or mention in anchor only).

### 8.3 `op_binary_arithmetic`, `op_binary_assign`, `op_binary_common`, `op_unary_common`, `op_unary_arithmetic` — **family-anchor modules + selective full item anchors**

The pragmatic, policy-defensible treatment (given 10+24+34 generated op
families and §9's explicit exemption for generated trait files, not for free
functions) is:

1. **Make each module `//!` a family anchor** carrying the full contract:
   generation note; canonical call forms (free fn/method/operators/`_with_output`
   or assign); dtype/promotion/scalar rules; `%` surprise (arithmetic/assign);
   order class and warning div (for (b) families); output layout; ownership and
   in-place/consume rules; panics/fallible forms; device support with CPU/GPU
   divergences; `# Notes of API accordance` with the complete
   Array-API/NumPy mapping and inline differences; links to representative
   anchors. This is the only tractable way to make the tracker's "module docs
   per §9" status honest.
2. **Add/minimal item docs so `rt::` anchors are discoverable:** §9 says the
   `rt::` free functions and `TensorAny` methods are anchors. At minimum add
   full anchors for the high-surprise/first-contact functions:
   - **`rem`** (new full anchor; **O1** — one binary op with
     scalar/tensor/owned/`with_output` forms; parameter-level call forms;
     include `%` table, integer sign, float ownership split,
     `7 % &tensor`, no `&tensor % 7`, `%=` pointer, panics, accordance).
   - **`add`** (representative arithmetic anchor, **O1/O0**: free fn + method
     + operators + scalar + `with_output`; same-dtype scalar conversion;
     broadcast order; panics; accordance with Array API `add` vs `ext_add`).
   - **`maximum`** and **`minimum`** (new anchors or one shared anchor;
     **O1**: NaN propagation, tie→second operand, real-only, promotion,
     accordance, device notes).
   - **`pow`** (new anchor; **O1**: promotion, integer negative exponent,
     complex branch, scalar forms, accordance, device notes).
   - **`floor_divide`** (new anchor; **O1**: floor semantics, zero-divisor
     CPU panic/GPU sentinel, promotion, accordance).
   - **`log_add_exp`** (new anchor or a clear paragraph in the common module;
     **O1**: name mapping, formula, CPU/GPU dtype divergence).
   - **Unary representative anchors:** `sin` (or `sqrt`) for
     floating/conversion behavior; `abs` for dtype-changing output; `signbit`
     for bool output; `ext_neg` for NumPy unsigned wrap; `positive` for
     identity ownership. **O0** each (single semantic form; call forms +
     dtype/device/accordance notes); no overload sections needed.
   - **`shl`/`shr`** (or an explicit module-level subsection): Rust masking /
     debug panic vs `ext_shl`/`ext_shr`; link the shift rule.
   - **`add_assign`** (representative assign anchor; `%=` is the high-surprise
     one: either `rem_assign` anchor or a `%=` example in `doc_assign_forms`);
     **O1**: destination mutation, RHS forms, broadcast RHS, panic/device, `%`
     warning.
3. **Everything else (other 10+24+34 generated free fns and traits):** give
   **minimal** one-line docs (`/// ... \n /// See also [module/family anchor]`)
   only if the writer wants rustdoc item pages to have at least a summary;
   traits stay undocumented per §9. Do **not** generate parameter/examples for
   every op; the family module anchor plus representative anchors is the
   contract. Record this decision explicitly in `doc_coverage.csv` row 63 and
   in the C3 handoff so review does not read "module docs" as "all items have
   full docs".
   - Alternative strict §9 route (not recommended for one C3 commit): full
     docs for all 68 unary + 48 primary common + 24 alias + 40 arithmetic + 20
     assign free fns and 20+20 methods — enormous duplication and unlikely to
     get semantic review; the family-anchor + selective-anchor route matches
     the existing tracker intent and policy's anti-duplication stance.

**Specific notes for item docs:** keep macro output anchored to a concrete
free function; any item-level `rt::add` docs must be written outside the
macro or via per-row docstrings, which is why family-level + selected anchors
is cheaper. `rt::` free fns in `op_binary_common` currently have **zero**
docstrings; if the writer keeps the module-only treatment, add at least a
`#[doc = ...]` summary to `func_binary!` rows or accept that rustdoc item pages
are bare (flag in tracker). Traits and operator impls remain exempt.

### 8.4 `pack_tri`/`unpack_tri` family — already anchors; **O1** for parameters, keep `_with_output` anchors (secondary O5)

- `pack_tri`/`unpack_tri` are full anchors; `uplo` and `symm` have value-set
  explanations already; no tuple/argument-group forms → **O0/O1** (no
  `# Call forms` needed; keep Parameters; `FlagSymm` explanation belongs in
  Parameters or a `# Notes` sub-list; current Parameters covers all four
  modes well). `pack_tri_with_output`/`unpack_tri_with_output` have a distinct
  result/ownership contract (writes into caller output) → keep as secondary
  full anchors (`O5`-justified) or O1 variants with cross-links; if kept full,
  they need the same accordance/device/order additions.
- **Consolidation:** add `# Notes of API accordance` (no Array API/NumPy
  counterpart; nearest NumPy functions; RSTSR LAPACK-style extra); add
  `# Device support` (CPU/CUDA/HIP; pack `Clone`/`CudaDType`, unpack
  `ComplexFloat`; rayons); add per-order unpack example + doc_draft; add
  rank/min-shape/error and dtype/layout sentences; clarify packing order.
  Variants (`_tril`, `_triu`, methods, `_f`, `_with_output_f`) stay minimal;
  `pack_tri_f`/`unpack_tri_f` should say "fallible version" in summary.
- **`tril`/`triu`:** out of scope; leave C1 docs untouched.

### 8.5 `map_elementwise` — **anchors `map` (a), `mapi` (a), `mapb` (b)**; variants minimal-plus

- The writer's live split is right: 3 full anchors (`map` 388, `mapi` 503,
  `mapb` 690), everything else variant-minimal. Keep `map_f`/`mapi_f`/
  `mapb_f` as fallible variants; `mapv`/`mapvi`/`mapvb` are minimal-plus
  (writer already added `T: Clone` notes; broadcast for `mapvb`) with see-also
  to anchors; `*_fnmut` minimal see-also (with the `DeviceCpuSerial`-only +
  visit-order caveat; consider a shared module paragraph). **O-label:** O0
  for each anchor (there is a single semantic call
  form per anchor; `map`/`mapb` examples show distinct dtype/broadcast
  behavior, no overload section needed). `mapb` is (b) and carries warning +
  per-mode example; `map`/`mapi`/`mapv`/`mapvi` are (a).
- **Remaining edits:** expand `# Device support` to all CPU devices; fix
  `mapb` layout wording for process-wide C/F; add module `//!` closure/
  visit-order/GPU note; decide `mapv` example (keep a micro-example or accept
  executable-only coverage); add `mapi_f` broadcast test; optionally add
  `mapb` See also entries; `T: Clone` is now stated on `mapv`/`mapvi`/`mapvb`
  (keep it).
- **Tracker row 64:** update to "map (a), mapi (a), mapb (b) full anchors; mapv/
  mapvi/mapvb minimal-plus; *_fnmut minimal with DeviceCpuSerial caveat; device
  support expanded to all CPU devices; doc_map/doc_mapb twins".

### 8.6 `op_with_func` — **na** (internal)

- Keep as device/internal helper; no user anchor. It is not in `rt::`; the
  map anchors and device-support prose cover the user contract. Module docs
  may gain a one-line `//!` note that these are internal closure drivers (if
  desired); no tracker change beyond keeping `na`.

### 8.7 Tracking and cross-doc update list (single checklist for the writer)

1. `doc_coverage.csv:63`: rewrite note with chosen O-labels/anchors:
   `tensor/operators/` — `clip` O1 (b), `where` O1 (b), tri family O1/O5 (b,
   accordance+device), arithmetic/assign/common/unary family-module anchors
   + selected item anchors (`rem` O1, `add` O1, `maximum`/`minimum` O1,
   `pow` O1, `floor_divide` O1, `log_add_exp`, unary reps O0, `add_assign`/
   `rem_assign` O1), traits exempt per §9; record `%`/rem/i-rem/i-div/shift
   caveats.
2. `doc_coverage.csv:64`: update map as §8.5; `:80` remove "anchors come in
   batch 5" or update to the new anchors.
3. `numpy_differences.md`: fix clip claim (769–770); fix `%`/rem wording
   (243–247); add integer rem sign, integer divide (`/`/`ext_div`), shift
   boundary/panic, `log_add_exp` CPU/GPU dtype, `where` bool scalar, `clip`
   real-only + NaN/lo>hi, `fmax`/`fmin` absence; keep float remainder entry
   and expand with integer route; update `numpy_coverage.csv` rows 223–226 if
   comments change.
4. `test_clip.rs`: fix header/comment stale claim (9–14, 186–192); add
   per-order and NaN/lo>hi tests if desired.
5. `api_specification.md:316` (and possibly 293–316): narrow `%`/rem note;
   add `rem` anchor link if created; consider listing `log_add_exp` alias,
   integer rem/div caveats or link to anchors; keep `pack`/`map` rows as is.
6. `tests/doc_draft/operators/test_operators.rs`: add format asserts in
   `doc_comparison`/`doc_maximum_minimum`/`doc_unary`; add `doc_clip` per-order
   + NaN/lo>hi; add doc draft for new `rem` anchor (and others as created);
   add `%=` example if `rem_assign` anchor/example added.
7. `tests/doc_draft/operators/test_tri.rs`: add rank-3 unpack Row/Col example
   and doc draft; add `*_with_output` ColMajor example if keeping full
   anchors.
8. `tests/doc_draft/utility/test_map_doc.rs`: decide `mapv` example; add
   `mapi_f` broadcast panic; optionally `mapvb`/`mapvi` and fnmut smoke;
   keep `doc_mapb` order tests.
9. Do not touch `creation.rs` (`tril`/`triu`, C1 done) or device crates; do
   not edit `op_with_func` contract.

---

## 9. Quick citation index (operators; stable at HEAD `1f5c49fc`)

- `op_binary_arithmetic.rs`: module 1–102; `%` warning 19–28; rem/div notes
  30–36; traits 109–131; free fns 133–181; methods 183–213; `impl_core_ops`
  219–260 (`rem` commented 225); borrowed impl 266–356 (broadcast 309–310,
  layout 312–316); consumers 358–683; `_with_output` 685–776 (checks
  718–734); scalar LHS 782–995; scalar RHS 1004–1113 (`rem` row 1010).
- `op_binary_assign.rs`: module 1–54; traits 58–79; free fns 81–119; Rust
  assign 121–144; impls 146–235.
- `op_binary_common.rs`: module 1–76; traits 80–116; borrowed impl 148–188
  (layout 164–178); scalar impls 197–288; `func_binary!` 294–326; rows
  328–355; `pub use` 357; tests 361–540.
- `op_unary_common.rs`: module 1–40; `trait_unary!` 61–88; rows 90–130; impls
  139–246 (borrowed layout 194; owned in-place 218–245).
- `op_unary_arithmetic.rs`: module 1–19; traits/free fns 23–64; methods 66–89;
  Rust ops 91–124; `neg`/`not` impls 126–195; `positive` 197–254; tests
  256–302.
- `op_clip.rs`: module 1–3; types 9–158; trait/impl 166–298; layout helper
  304–321; anchor 324–468; `clip_f` 470–478.
- `op_where.rs`: module 1–3; layout helpers 12–41; trait 49–60; impls 62–206;
  anchor 212–384; `where_f` 392–401.
- `op_tri.rs`: module 1–4; shape helpers 13–86; free fns (§1.9); `pack_tri`
  docs 126–207; `pack_tri_with_output` docs 316–375; `unpack_tri` docs
  511–594; `unpack_tri_with_output` docs 713–775; methods 398–475, 799–875.
- `op_with_func.rs`: 9, 52, 94, 131.
- `map_elementwise.rs` (live snapshot, re-grep): module 1–12; map_f 294;
  map anchor 314–388; mapv 414; mapi_f 426; mapi anchor 454–503; mapvi 529;
  mapb_f 551; mapb anchor 584–690; mapvb 733; `_fnmut` 30–279; tests
  748–873.
- `rstsr-dtype-traits/src/ext_num.rs`: ExtNum docs 1–100 (abs 3–24, sign
  27–37, ext_neg 63–67, ext_rem 53–61, ext_pow 69–78, round 80–87,
  real/imag 92–95); `ext_real.rs`: ext_max/min 24–56, signbit 69–76,
  floor_divide 80–84, float impl 140–150.
- `rstsr-dtype-traits/src/promotion.rs`: trait 25–47; identity 50–64;
  bool rules 122–200; float/int tables.
- CPU impls: `device_cpu_serial/operators/op_ternary_arithmetic.rs` 1–185
  (generic table 1–50; rem fast paths 54–178); `op_ternary_common.rs` 1–250
  (special 5–50; promotion/compare/max/floor/ext 81–101; floor_divide/pow
  ~102–240); `op_binary_arithmetic.rs` 1–117; `op_unary_common` CPU is
  `op_binary_common.rs` 1–370; `op_quaternary_common.rs` 10–128 (where/clip);
  `op_tri.rs` 1–55.
- Device docs: `crates-device/rstsr-cuda/src/lib.rs:24–45, 235–237`;
  `kernels/ops_binary_extra.rs:11–13, 122–124`; `kernels/ops_ternary.rs:1–120`;
  `operators.rs:336–625`; `kernels/tri.rs:480–507`;
  `crates-device/rstsr-hip/support.md:100–135, 282, 300, 365–366`.
- Tests: `core_func/operators/test_arithmetic.rs` 170–197 (div), 204–287
  (rem), 288–390 (floor_divide), 392–491 (pow), 493–534 (`ext_neg`), 536–763
  (`atan2`), 765–1049 (`copysign`), 1051–1285 (`hypot`), 1287–end
  (`nextafter`); `test_comparison.rs` 60–188; `test_clip.rs` 9–214;
  `test_where.rs` 9–...; `test_tri.rs` 14–279; `test_map`.
- `contrib`: `op_binary_common.rs:510–539` (ext shift test);
  `op_binary_arithmetic.rs` internal tests 1119–1555;
  `op_unary_common.rs` tests 251–316; `op_unary_arithmetic.rs` tests 256–302.

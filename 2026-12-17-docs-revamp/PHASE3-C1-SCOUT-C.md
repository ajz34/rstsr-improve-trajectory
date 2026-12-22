# PHASE3-C1-SCOUT-C: creation / creation_from_tensor / asarray / astype

Read-only evidence scout for `/home/a/rstsr_pack/rstsr` (branch `261217/docs-revamp`). No file under `rstsr/` was modified, and no cargo/build/test was run. Line numbers are current source lines. Policy baseline read: `rstsr-agents/skills/api-doc-conventions/SKILL.md` (§3, §4, §5, §6, §10), its `references/overload-patterns.md` (O0–O5), `PHASE3-API-REVAMP.md`, and `PHASE3-DECISIONS.md`.

Scope files: `rstsr-core/src/tensor/{asarray.rs, astype.rs, creation.rs, creation_from_tensor.rs}`; tests `tests/doc_draft/creation/test_creation.rs`, `tests/doc_draft/creation/test_creation_from_tensor.rs`, `tests/doc_draft/dtype/test_astype.rs`.

## 1. Public anchor inventory

Abbreviations: `OT` = `# Overloads Table`; `OL` = `# Overload List`; `P` = `# Parameters`; `R` = `# Returns`; `Ex` = `# Examples`; `N` = `# Notes of API accordance`; `Pan` = `# Panics`; `S` = `# Safety`; `See` = `# See also`; `+Diff` = H2 ``## Difference between [`RowMajor`] and [`ColMajor`]`` at the end of `Ex`. "Visible examples" counts reader-visible fenced `rust` blocks only (hidden `#` setup lines not counted); `3 + 1` means 3 in `# Examples` plus 1 in the `# Overload List` snippet. "Order notice" = the exact policy one-liner or the warning div; "not last prose" means the one-liner is followed by more order prose before the first `#`.

### 1.1 `asarray.rs` and `astype.rs`

| Anchor | Doc start | Headings in order | Overloads | Visible examples | Order notice |
|--|--|--|--|--|--|
| `asarray` | 24 | `OT` (H2: owned / view / mutable view) > `Ex` (H2: vector / slice / scalar / tensor) > `See` (H2: Similar / Related / Variants) | `OT` only (no `OL`) | 9 + 0 (9 blocks; tensor block has 4 calls) | warning div (shape input only; no one-liner); `order_semantics` link at 38 |
| `astype` | 47 | `P` > `R` > `Ex` > `N` > `Pan` > `See` | none (O0) | 1 + 0 | one-liner (line 63; last prose before `P`) |

`asarray` H2 labels, exact: ``Output owned tensor [`Tensor`]``, ``Output tensor view [`TensorView`]``, ``Output mutable tensor view [`TensorMut`]``; `Vector as input`, `` `&[T]` or `&mut [T]` as input ``, `Scalar as input`, `Tensor or its view as input`; `Similar function from other crates/libraries`, `Related functions in RSTSR`, `Variants of this function`. `asarray` has no `P`, `R`, `N`, or `Pan` section and no `Device support` section.

### 1.2 `creation.rs` (15 full anchors)

| Anchor | Doc start | Headings in order | Overloads | Visible examples | Order notice |
|--|--|--|--|--|--|
| `arange` | 42 | `OT` > `P` > `R` > `Ex` > `OL` > `N` > `Pan` > `See` | both | 3 + 1 | one-liner (correct) |
| `empty` | 287 | `OT` > `P` > `R` > `Ex (+Diff)` > `OL` > `N` > `S` > `Pan` > `See` | both | 2 + 1 | warning div + link |
| `empty_like` | 546 | `OT` > `P` > `R` > `Ex` > `OL` > `N` > `S` > `Pan` > `See` | both | 1 + 1 | one-liner (not last prose) |
| `eye` | 750 | `OT` > `P` > `R` > `Ex (+Diff)` > `OL` > `N` > `Pan` > `See` | both | 3 + 1 | warning div + link |
| `full` | 1030 | `OT` > `P` > `R` > `Ex (+Diff)` > `OL` > `N` > `Pan` > `See` | both | 2 + 1 | warning div + link |
| `from_scalar` | 1261 | `P` > `R` > `Ex` > `N` > `Pan` > `See` | none (O0) | 3 + 0 | one-liner (correct) |
| `full_like` | 1391 | `OT` > `P` > `R` > `Ex` > `OL` > `N` > `Pan` > `See` | both | 1 + 1 | one-liner (not last prose) |
| `linspace` | 1621 | `OT` > `P` > `R` > `Ex` > `OL` > `N` > `Pan` > `See` | both | 2 + 1 | one-liner (correct) |
| `ones` | 1814 | `OT` > `P` > `R` > `Ex (+Diff)` > `OL` > `N` > `Pan` > `See` | both | 2 + 1 | warning div + link |
| `ones_like` | 2053 | `OT` > `P` > `R` > `Ex` > `OL` > `N` > `Pan` > `See` | both | 1 + 1 | one-liner (not last prose) |
| `uninit` | 2281 | `OT` > `P` > `R` > `Ex` > `OL` > `N` > `Pan` > `See` | both | 1 + 1 | warning div + link; **no `+Diff` per-order example** |
| `zeros` | 2550 | `OT` > `P` > `R` > `Ex (+Diff)` > `OL` > `N` > `Pan` > `See` | both | 2 + 1 | warning div + link |
| `zeros_like` | 2797 | `OT` > `P` > `R` > `Ex` > `OL` > `N` > `Pan` > `See` | both | 1 + 1 | one-liner (not last prose) |
| `tril` | 3033 | `OT` > `P` > `R` > `Ex` > `OL` > **`OS`** > `N` > `Pan` > `See` | both | 2 + 1 | one-liner (layout caveat; see §4) |
| `triu` | 3346 | `OT` > `P` > `R` > `Ex` > `OL` > `N` > `Pan` > `See` | both | 1 + 1 | one-liner (layout caveat; see §4) |

`OS` = custom H1 `# Ownership Semantics between tril / triu and the input tensor` (line 3122), placed after `OL`. Every `See` has the standard H2 trio in order (`Similar function from other crates/libraries`, `Related functions in RSTSR`, `Variants of this function`) except `uninit`, which lacks the `Similar` H2.

### 1.3 `creation_from_tensor.rs` (10 full anchors)

| Anchor | Doc start | Headings in order | Overloads | Visible examples | Order notice |
|--|--|--|--|--|--|
| `diag` | 28 | `OT` > `P` > `R` > `Ex` > `OL` > `N` > `Pan` > `See` | both | 2 + 1 | one-liner (layout caveat; see §4) |
| `meshgrid` | 229 | `OT` > `P` > `R` > `Ex` > `OL` > `N` > `Pan` > `See` | both | 2 + 1 | one-liner (layout caveat; see §4) |
| `concat` | 694 | `OT` > `P` > `R` > `Ex` > `OL` > `N` > `Pan` > `See` | both | 2 + 1 | one-liner (layout caveat; see §4) |
| `hstack` | 987 | `OT` > `P` > `R` > `Ex` > `OL` > `N` > `Pan` > `See` | both | 2 + 1 | one-liner (layout caveat; see §4) |
| `vstack` | 1156 | `OT` > `P` > `R` > `Ex` > `OL` > `N` > `Pan` > `See` | both | 1 + 1 | one-liner (layout caveat; see §4) |
| `stack` | 1313 | `OT` > `P` > `R` > `Ex` > `OL` > `N` > `Pan` > `See` | both | 1 + 1 | one-liner (layout caveat; see §4) |
| `unstack` | 1552 | `OT` > `P` > `R` > `Ex` > `OL` > `N` > `Pan` > `See` | both | 1 + 1 | one-liner (correct) |
| `atleast_1d` | 1840 | `OT` > `P` > `R` > `Ex` > `OL` > `N` > `Pan` > `See` | both | 1 + 1 | one-liner (correct) |
| `atleast_2d` | 1945 | `OT` > `P` > `R` > `Ex` > `OL` > `N` > `Pan` > `See` | both | 1 + 1 | one-liner (correct) |
| `atleast_3d` | 2056 | `OT` > `P` > `R` > `Ex` > `OL` > `N` > `Pan` > `See` | both | 1 + 1 | one-liner (correct) |

All ten `See` sections have the standard H2 trio.

**Excluded forms (not full anchors).**

- `assume_init` (`creation.rs:2515`, unsafe): only `# Safety` (plus prose "See also `uninit`"); no Parameters/Returns/Examples/Panics headings and no order notice; `assume_init_f` (2494) similar. Exercised indirectly by `doc_empty_uninit`.
- `into_atleast_1d/2d/3d` (`creation_from_tensor.rs:1798/1808/1818`) and `_f` (`1750/1764/1780`): one summary line + prose "See also `atleast_*`"; no headings, no order notice, no examples, no doc_draft test.
- All `_f` variants (`asarray_f`, `astype_f`, `arange_f`, …), associated methods (`TensorAny::astype`, `TensorAny::atleast_*`, `TensorAny::into_atleast_*`, `*_like` methods), and `concatenate`/`concatenate_f` aliases of `concat`: excluded per scope.
- `tensor_from_nested!` macro (`creation.rs:3659`): not a function; `# Examples` > `# Notes on usage` (3698, states always row-major regardless of device default order) > `# See also`; its examples have visible `use`/device setup.

## 2. `asarray` semantic forms

Source facts (all in `asarray.rs`; `asarray` at 302, `asarray_f` at 314):

| Group | Accepted input/tuple | Output | Source |
|--|--|--|--|
| Owned, `Vec` | `Vec<T>` | `Tensor<T, DeviceCpu, IxD>` | 481–490; `From<Vec<T>>` 506–513 |
| Owned, `Vec` | `(Vec<T>, D)` or `(Vec<T>, Layout<D>)` (CPU default) | `Tensor<T, DeviceCpu, IxD>` | 492–504 (`#[duplicate_item(L; [D]; [Layout<D>])]`) |
| Owned, `Vec` | `(Vec<T>, &B)` | `Tensor<T, B, IxD>` | 433–446 |
| Owned, `Vec` | `(Vec<T>, D, &B)` — shape converted with `device.default_order()` | `Tensor<T, B, IxD>` | 463–479 |
| Owned, `Vec` | `(Vec<T>, Layout<D>, &B)` — exact layout | `Tensor<T, B, IxD>` | 448–461 |
| Owned, scalar | `T` or `(T, &B)`; 0-D layout `[]`, stride `[]` | `Tensor<..., IxD>` | 871–902; macro 902 |
| Owned, tensor | `(&TensorAny<R,T,B,D>, TensorIterOrder)` — always allocates new storage | `Tensor<T,B,D>` (preserves `D`) | 323–346 |
| Owned, tensor | `&TensorAny<R,T,B,D>` — no order = `TensorIterOrder::default()` | `Tensor<T,B,D>` | 347–359 |
| Owned, tensor | `(Tensor<T,B,D>, TensorIterOrder)` — returns/moves input without copy iff `layout_c == layout_a`, else copies | `Tensor<T,B,D>` | 361–388 |
| Owned, tensor | `Tensor<T,B,D>` — no order = `TensorIterOrder::default()` | `Tensor<T,B,D>` | 389–400 |
| Owned, view | `(TensorView<'_,T,B,D>, TensorIterOrder)` — forwards to `&TensorAny`, allocates | `Tensor<T,B,D>` | 402–414 |
| Owned, view | `TensorView<'_,T,B,D>` — default order | `Tensor<T,B,D>` | 416–427 |
| View | `&'a [T]`: `(Layout<D>, &B)`; `(D, &B)` (shape → device default order); `(&B)` (1-D); `(D or Layout<D>)` CPU; `&'a [T]` CPU; `From<&[T]>` | `TensorView<'a,T,B,IxD>` or `TensorView<'a,T,DeviceCpu,IxD>` | 519–617, 671–679 |
| View | `&'a Vec<T>`: same five argument forms as `&[T]`; `From<&Vec<T>>` | same | 618–668, 680–689 |
| Mutable | `&'a mut [T]`: `(Layout<D>, &B)`; `(D, &B)`; `(&B)`; `(D or Layout<D>)` CPU; `&'a mut [T]` CPU; `From<&mut [T]>` | `TensorMut<'a,T,B,IxD>` / CPU | 693–794, 849–857 |
| Mutable | `&'a mut Vec<T>`: same five argument forms as `&mut [T]`; `From<&mut Vec<T>>` | `TensorMut<'a,T,B,IxD>` / CPU | 796–847, 858–865 |

Important facts for the docs:

- **Return dimensionality is not always `IxD`.** Raw-input forms (Vec, slice, scalar) return `IxD`; tensor/view inputs return `Tensor<T,B,D>` unchanged in type (`330, 354, 367, 395, 408, 422`). The doc prose "always returns a dynamic-dimensional (`IxD`) tensor" (line 39) contradicts the Overloads Table and source for tensor inputs.
- **Order defaults.** Shape forms resolve `[2, 3]` via `device.default_order()` (472–477, 556–561, 732–737); `Layout` forms pin the layout; tensor-order forms use the supplied `TensorIterOrder`, and no-order tensor forms use `TensorIterOrder::default()` (which is process-global and initially `K`, not the device default order). The Overloads Table does not annotate the no-order tensor default.
- **Ownership.** Borrowed tensor inputs always copy/allocate (323–346, 402–414); owned `Tensor` with an order may move without copy when the requested layout equals the current layout (361–388). The docs never state this no-copy/move behavior.
- **Scalar coverage.** The macro is closed over `i8,i16,i32,i64,i128,isize,u8,u16,u32,u64,u128,usize,f32,f64,Complex32,Complex64` (line 902). `bool` and half floats are not included; the table's generic `input: T` overstates this.
- **Host-backed constraints.** Device-carrying slice forms require `B: DeviceAPI<T, Raw = Vec<T>>` (e.g., 522–524, 698–700); only the CPU device default exists for the device-less forms. `&[T; N]` / `&mut [T; N]` are not accepted (docs correctly say to call `.as_ref()`); there are no `asarray` impls taking `&mut Tensor`, `TensorMut`, `TensorArc`, or `TensorCow`.
- **Fallibility.** Constructors call `Tensor::new_f` / `TensorView::new_f` / `TensorMut::new_f`, so layout bounds and shape-vs-length mismatches return errors; `asarray` unwraps them. No `# Panics` section documents this.

**Visible examples (lines 87–286; 9 blocks):**

- Vector H2 (4 blocks): Vec+shape+device RowMajor default; Vec+`[2,3].f()` layout+device; ColMajor default + shape; bare Vec CPU 1-D. Only the first block has visible `use`/device setup (98–100), violating the hidden-setup rule.
- Slice H2 (3 blocks): `&[T]`+shape+device; `&mut Vec<T>`+shape+device (prose says `&mut [T]`/`&mut Vec<T>`); `&Vec<T>`+`Layout`+device sub-view. The closing "you can also omit the device" sentence has no following example before the Scalar H2.
- Scalar H2 (1 block): `(42, &device)`; no bare `asarray(42)` example.
- Tensor/view H2 (1 block, 4 calls): strided 3-D view with K, C, F order.
- Not visibly demonstrated: owned `Tensor` (with/without order), `&TensorAny` without order, `TensorView` without order, scalar without device, `&mut [T]` directly, `&Vec<T>` without layout, CPU shape/layout forms beyond bare Vec, and all device-less slice forms.

**doc_draft coverage:** none dedicated (see §5). The visible examples are duplicated almost verbatim by in-crate unit tests `src/tensor/asarray.rs::tests::doc_asarray` (940) and `doc_asarray_from_tensor` (1028), which assert values/stride/input mutation but no output strings.

## 3. Overloads Table vs Overload List

All 24 full creation/creation_from_tensor anchors have **both** `OT` and `OL`; `asarray` is `OT`-only; `astype` and `from_scalar` have neither. In every case the `OT` is the signature set, while `OL` restates forms in prose, adds device/CPU or ownership bullets, and carries exactly one snippet. The table below says what each carries and what deleting `OL` would lose (assuming the `OT` and `Ex` are kept).

| Anchor | `OT` carries | `OL` carries / snippet | Lost if `OL` deleted |
|--|--|--|--|
| `arange` | all 6 device/CPU forms | same 3 groups + snippet repeating `arange(5)`, `(2,10)`, `(10,0,-3)` | nothing material (pure duplicate) |
| `linspace` | all 4 forms | same 2 groups + snippet repeating the two Examples calls | nothing material |
| `diag` | both forms | dim-dispatch/offset prose + snippet repeating both Examples (adds implicit `diag(&a)`) | nothing material (offset/default already in `OT`/`P`/`R`) |
| `empty` | all 6 forms | 3 groups + snippet: shape+device default, explicit `ColMajor`, CPU `Layout` | only visible explicit-`order` and `Layout` calls; Examples/Diff show only default-order layouts |
| `ones`, `zeros` | all 6 forms | same as `empty` | same as `empty` |
| `full` | all 6 forms | same as `empty` with fill value | only visible explicit `ColMajor` and `Layout` calls |
| `eye` | all 6 forms | 3 groups + snippet: `eye(3)`, `eye((3,5,1))`, `eye((3,5,0,ColMajor))` (CPU/device-less) | only visible device-less calls; CPU forms remain in `OT` |
| `empty_like`, `full_like`, `ones_like` | all 4 forms | 4 bullets + snippet showing K, F, device, C+device layouts | only visible layout/K-vs-F override demos; main Examples show content/shape only |
| `zeros_like` | all 4 forms | 4 bullets + snippet showing K, F, bare, device, C+device layouts | visible F/bare/device demos; main Example already shows K vs C |
| `uninit` | all 6 forms | 3 groups + snippet: shape+device default, explicit `ColMajor`, CPU `Layout` | the **only** layout/order demonstration at all (main Ex only writes + `assume_init`); also no `+Diff` |
| `tril` | 8 signatures (view/`&TensorAny` copy; mut/owned in place; implicit `k=0`) | borrow/own bullets + snippet with implicit `tril(&a)` and owned `tril((a,1))` | only visible owned-in-place call; ownership table (`OS`) still gives semantics |
| `triu` | 8 signatures | borrow/own bullets + snippet with implicit `triu(&a)` and owned `triu((a,1))` | only visible owned-in-place and implicit-`k` calls; `triu` has no ownership table of its own |
| `meshgrid` | 4 reference forms + 5 owned forms + `&Vec<TensorAny>` note | container enumeration + 4 forms + defaults; snippet shows owned inputs, implicit `"xy"`, and `copy=false` layouts | visible owned-input behavior and implicit-`"xy"` `copy=false` layout; container enumeration is partly in `OT` |
| `concat` | 2 signature patterns + "owned `Vec`/`[TensorAny; N]`" sentence | full container enumeration (still omits `&Vec<TensorAny>`) + 2 axis forms; snippet repeats both Examples | discoverability of `&Vec<TensorAny>` (also missing from `OT`) and of `&Vec<&TensorAny>`; container enumeration; behavior is already in Examples |
| `hstack` | 1 signature + owned sentence | container enumeration + 1-D/2-D rule; snippet repeats both Examples | container enumeration only (both behaviors already in Examples) |
| `vstack` | 1 signature + owned sentence | container enumeration + promotion rule; snippet adds 2-D case | visible 2-D behavior + container enumeration |
| `stack` | 2 patterns + owned sentence | container enumeration + axis range; snippet adds explicit `axis=1` | visible explicit-axis behavior + container enumeration |
| `unstack` | `&TensorAny`, axis, `TensorView` forms | 2 bullets + 2-tuple axis note + snippet with `axis=1` | visible axis-1 behavior (form is in `OT`) |
| `atleast_1d` | one view signature + `into_atleast_*` note | 0-D promotion rule + snippet 0-D→`(1,)`, 1-D unchanged | only visible 0-D promotion (main Ex only 1-D unchanged) |
| `atleast_2d` | same | 0-D/1-D/2-D rule + snippet 0-D→`(1,1)`, 1-D→`(1,N)`, 2-D unchanged | visible 0-D promotion and 2-D-unchanged behavior (main Ex only 1-D) |
| `atleast_3d` | same | 0-D/1-D/2-D rule + snippet 0-D→`(1,1,1)`, 1-D→`(1,N,1)`, 2-D→`(M,N,1)` | visible 0-D and 2-D promotions (main Ex only 1-D) |

Summary for the writer:

- **Safe to delete after moving nothing:** `arange`, `linspace`, `diag`; `hstack` except for its container enumeration.
- **Snippet/prose carries unique visible behavior and must move to Examples (or the List must stay):** `empty`, `ones`, `zeros`, `full`, `eye`, `empty_like`, `full_like`, `ones_like`, `zeros_like`, `uninit`, `tril`, `triu`, `meshgrid`, `vstack`, `stack`, `unstack`, `atleast_1d`, `atleast_2d`, `atleast_3d`; `concat` for container enumeration (though the behavior is already in Examples).
- **Table/List gap:** `concat`, `hstack`, `vstack`, `stack` accept `&Vec<TensorAny>` (source: `creation_from_tensor.rs:907, 910, 913, 946, 1106, 1266, 1472, 1475, 1478, 1511`) but neither `OT` nor `OL` names it. `OL` lists `Vec<TensorAny>`, `[TensorAny; N]`, `Vec<&TensorAny>`, `&Vec<&TensorAny>`, `[&TensorAny; N]`; adding `&Vec<TensorAny>` closes the gap.
- Per `overload-patterns.md`, `asarray` is O3/O5 with a canonical signature-heavy `OT` grouped by ownership; do **not** add an `OL` beside it (the "one canonical presentation" rule). `OT` alone is already the right shape; the table needs only the corrections in §2/§4.
- `triu` `OL` and `tril` `OL` both call `TensorMut` an "owning input" (`creation.rs:3101` and `3399`); `TensorMut` is a mutable view, and `tril`'s `OS` table correctly says "same mutable view". Reword to "owned `Tensor` or mutable-view `TensorMut`".
- `meshgrid` `OT` says consumed owned inputs' "storages are reused" without the `copy=false` qualification (see §4).

## 4. Claims vs source, order behavior, links/headings

### 4.1 Order behavior against source

The policy's one-liner is accurate for content order-independence but not for **result storage layout** whenever a shape/device-default construction is involved. The policy §4(b) known family includes "creation functions with shape input" for exactly this reason, so I treat a result layout that changes with the device default order as order-dependent for notice purposes.

| Function(s) | Source behavior (layout & values) | Result layout depends on device default order? | Current notice / verdict |
|--|--|--|--|
| `arange`, `linspace` | Always 1-D contiguous `[n]`, stride `[1]` (`creation.rs:188`, `1750`); no default-order lookup | No | one-liner correct |
| `from_scalar` | 0-D layout `[], [], 0` (`1353–1374`) | No | one-liner correct |
| `astype` | same dtype → view with input layout; conversion → `layout_for_array_copy(la, K)` (`astype.rs:24–39`); no device default order | No | one-liner correct |
| `zeros_like`, `ones_like`, `full_like`, `empty_like` | `layout_for_array_copy(tensor.layout(), order)`, default `TensorIterOrder::default()` (`creation.rs:681, 1524, 2183, 2936`); depends only on input layout | No (not device default order) | one-liner logically correct; see placement drift |
| `zeros`, `ones`, `full`, `empty`, `uninit`, `eye` | Shape forms → `new_contig(None, device.default_order())` (e.g., `creation.rs:493–494, 952–956, 1224, 2004, 2458, 2748`); explicit `FlagOrder` pins; `Layout` pins. Values identical | **Yes (layout)** | warning div + link correct; `uninit` lacks per-mode example |
| `asarray` | Shape forms → `device.default_order()` (`463–479, 546–564, 722–740`); `Layout` pins; tensor-order forms use supplied/default `TensorIterOrder` (not device default) | **Yes for shape forms only** | warning div + link correct; no one-liner (appropriate); missing default-order note for tensor forms |
| `tril`, `triu` | Borrowed `&TensorAny`/`TensorView` → `into_contig_f(device.default_order())` (`creation.rs:3193`, `3483`); owned `Tensor`/`TensorMut` keep input layout and are masked in place. Logical values identical | **Yes for borrowed forms' layout** | one-liner **overbroad**; prose does say "contiguous in the device default order" (3038, 3351) |
| `diag` | 1-D construct → `full_f(([n,n], T::default(), device))` shape form → default-order layout (`creation_from_tensor.rs:172`); 2-D extract → 1-D `[size]`, stride `[1]` (`184–190`) | **Yes for 1-D construct layout** | one-liner **overbroad**; no per-order example/link |
| `meshgrid` | `copy=true` → `into_contig_f(device.default_order())` for both reference and owned inputs (`497`, `558`); `copy=false` → views/strides from input only (order-independent) | **Yes for `copy=true` layout** | one-liner **overbroad**; prose notes default-order contiguity for `copy=true` |
| `concat` | Result `new_shape.new_contig(None, device.default_order())` (`881`) | **Yes (layout)** | one-liner **overbroad**; prose says result contiguous in device default order (697–698) |
| `hstack`, `vstack`, `stack` | Delegate to `concat` (`1132–1134`, `1292`, `1466`) → result layout follows device default order; values identical | **Yes (layout)** | one-liner **overbroad**; no layout sentence in these docs |
| `unstack` | Views via `dim_select` (`1675–1700`); layout from input | No | one-liner correct |
| `atleast_1d/2d/3d` | `into_atleast_*_f` / `expand_dims` views; input layout preserved; no default order | No | one-liner correct |
| `assume_init`, `into_atleast_*` (minimal) | Preserve input layout; no default order | No | no notice; exempt only if minimal tier |
| `tensor_from_nested!` (macro, non-anchor) | Always C-contiguous even under ColMajor default (`# Notes on usage`, `3698`) | No (always C) | explicitly stated in Notes; no one-liner |

Writer decision needed: for `tril`, `triu`, `diag`, `meshgrid` (`copy=true`), `concat`, `hstack`, `vstack`, `stack`, either (a) switch to the order warning div + at least one example per order (and add `order_semantics`), or (b) keep a one-liner but qualify it so it explicitly says logical elements are identical while result contiguity follows the device default order. `tril`/`triu`/`diag`/`meshgrid`/`concat` already say the layout rule in prose, but the one-liner still reads as "behaves identically" and conflicts with a layout-sensitive reader; policy §4(b) favors (a) or an explicit qualified sentence. `hstack`/`vstack`/`stack` do not state their result layout at all.

### 4.2 Contradictions / inaccurate or missing claims

| # | Location | Current claim | Source fact | Suggested handling |
|--|--|--|--|--|
| 1 | `asarray` line 39 | "always returns a dynamic-dimensional (`IxD`) tensor" | Tensor inputs return `Tensor<T,B,D>` (`330, 354, 367, 395, 408, 422`); only Vec/slice/scalar return `IxD` | qualify: raw inputs return `IxD`; tensor inputs preserve `D` |
| 2 | `asarray` table scalar row (`57–59`) + line 902 | scalar input generic `T` | closed 16-type macro `i8..i128,isize,u8..u128,usize,f32,f64,Complex32,Complex64`; no `bool`, no half | list supported types or refer to scalar trait |
| 3 | `asarray` absent `Pan`/`P`/`R` | no panic or parameter/return contract | layout bounds and shape-length errors from `new_f` etc. (`asarray_f` returns `Result`; free fn unwraps); no rule for mismatched shape/length or out-of-bounds layout; no no-order tensor default | add `P`/`R`/`Pan` (at least a panic note) and default-order note |
| 4 | `astype` lines 55–58 | "every real/bool/complex pair is implemented except complex-to-real, which the Array API forbids outright" | `DTypeCastAPI<bool>` for `c32`/`c64` **is implemented** (`rstsr-dtype-traits/src/promotion.rs:199–200`); `usize↔isize` has no `DTypeCastAPI` pair; `i128`/`u128` have no cross-casts; `half` is feature-gated in trait impls. Array API 2024.12 only forbids complex→real (`.../_2024_12/data_type_functions.py:25`) and explicitly requires complex→bool (`:37`) | enumerate supported dtype pairs or state exceptions precisely; say complex→bool is supported/required; do not say complex→real is the only exception |
| 5 | `astype` lines 59–61 | "follows Rust's `as` semantics: float-to-int saturates" | Rust `as` float→int truncates toward zero then saturates (tests in `tests/core_func/dtype/test_astype.rs` expect `-1.9→-1`, `2.5→2`); NaN→0; bool/complex conversions are truthiness/component-wise not literal `as` | state truncation, saturation, NaN behavior, and where semantics are not literal `as` |
| 6 | `tril` lines 3035–3036 | "Elements at or above the k-th diagonal are zeroed" | CPU kernel zeros `j >= i + k + 1`, i.e. **strictly above** the k-th diagonal; the diagonal is kept (`rstsr-native-impl/src/cpu_serial/op_tri.rs:610–612`); `Returns` (3063–3064) already says "above" | change to "above" (matching `triu` and `Returns`) |
| 7 | `uninit` line 2386 | "This function itself does not panic" | `uninit` unwraps `uninit_f` (`2277`); `uninit_f` can error on invalid/out-of-bounds layout or allocation; `empty` documents layout panic at `412`; `uninit` itself is safe but `uninit_f` is fallible | state layout/allocation panic condition or "no panic for valid shape/layout" |
| 8 | `eye` lines 882–883 | "Panics if ... invalid `order` argument" | `FlagOrder` is an enum (`RowMajor`/`ColMajor`), no invalid value; panics can come from allocation/overflow (`zeros_impl`) or diagonal construction, not an invalid order | reword panic cause |
| 9 | `meshgrid` lines 264–268 | consumed owned inputs' "storages are reused" | `copy=true` (default) calls `into_contig_f(default_order)` and allocates fresh storage (`557–558`); reuse/stride-0 alias happens only for `copy=false` (`560–563`) | qualify "with `copy=false`"; `copy=true` always allocates |
| 10 | `concat` `P` 709–714; `Pan` 782 | `concat` omits the `ndim > 0` rejection (source `844`: "All tensors must have ndim > 0 in concat") and the out-of-range-axis panic (`857`); its `P` gives no valid axis range (contrast `stack` 1332–1333) | add the missing panic causes and the valid axis range |
| 11 | `concat`/`hstack`/`vstack`/`stack` docs | accepted container forms omit `&Vec<TensorAny>` | source duplicate impls include `&Vec<TensorAny>` (`907, 910, 913, 946, 1106, 1266, 1472, 1475, 1478, 1511`) | add to enumeration or state incompleteness |
| 12 | `tril`/`triu` `OL` (`3101`/`3399`) | calls `TensorMut` an "owning input" | `TensorMut` is a mutable view (`OS` table at 3122 correctly says "same mutable view") | reword (also fixes the missing `triu` ownership table reference) |
| 13 | `arange` (`# Parameters` etc.) | "repeatedly adding `step`" | CPU fast paths compute `start + i*step` / `start + i*delta` with `delta = (start+step)-start` (`rstsr-native-impl/src/cpu_serial/creation.rs:48–85`); generic path adds repeatedly | minor wording; may leave, or say "advancing by `step`" |
| 14 | `linspace` line 1705 | "does not panic for any valid input" | `linspace_f` can error on allocation/`T::from(n-1)` unwrap in CPU kernel; free `linspace` unwraps | minor; qualify "apart from allocation/representation limits" or remove absolute |
| 15 | `uninit` (order notice) | warning div + no `+Diff` | policy §4(b) requires at least one example per affected order mode | add RowMajor + ColMajor layout example (the `OL` snippet already shows both; promote or add) |

Additional `asarray` doc-hygiene issues (not in the table above):

- First example's `println!("{a:?}")` comments show abbreviated content (`// [[1, 2, 3], ...` at 105–108) and `2-Dim (dyn), contiguous: Cc, ...`, but `Debug for TensorAny` prints `\n=== Debug Tensor Print ===`, device debug, layout debug, `Type: ...`, `==========================` (`src/format/format_tensor.rs:59–69`). All `asarray` Debug output comments are stale; other creation docs use Display `{}` for values and `{:?}` only for `.layout()`. Prefer Display in the rewritten examples.
- The first example's visible `use rstsr::prelude::*;` and device setup (98–100) violate §5; the other eight blocks hide setup with `#`.
- Example 4 has typo `rt::asarray(input);;` (line 158).
- The prose at 39–41 (always `IxD`; `.into_dim` for fixed dimensionality) should be narrowed to raw-input forms; tensor-input forms already preserve `D`.

### 4.3 Links, heading case, section order, missing notices

- **Bare intra-doc links:** none found in the four files outside inline code spans and fenced examples. `[T]` / `[&T]` occurrences are inside backticks (e.g., asarray table signatures) and are not links. Link labels and targets in scope otherwise appear well-formed; no broken-link pattern obvious from source (not link-checked with rustdoc).
- **Heading-case drift:** only `tril`'s custom H1 `# Ownership Semantics between tril / triu and the input tensor` (3122) is title-case and non-standard; it also comes after `OL`, before `N`. `tensor_from_nested!` has `# Notes on usage` (3698, non-anchor; sentence case but non-standard H1). All other H1/H2 in scope are sentence case; no `# Arguments` / `# See Also` drift.
- **Order-notice placement:** `empty_like` (548), `full_like` (1394), `ones_like` (2056), `zeros_like` (2800) put the one-liner before a follow-up "output layout follows `order`" paragraph, so the one-liner is **not** the last line of prose before the first `#` (policy §4). `from_scalar`, `linspace`, `arange`, `tril`, `triu`, and all `creation_from_tensor` one-liners are correctly placed. Warning divs are exact templates and all carry `order_semantics` links (`empty` 300, `eye` 764, `full` 1043, `ones` 1827, `uninit` 2295, `zeros` 2563; asarray 38). `asarray` has no one-liner by design (warning div covers shape input).
- **Section-order anomalies:** most full anchors use `P > R > Ex > OL > N > Pan > See`; `empty` and `empty_like` put `S` after `N` and before `Pan`; `astype` uses `P > R > Ex > N > Pan > See`; `tril` inserts `OS` after `OL`. Policy §3 order puts `Pan` before `Ex`; the legacy allowance only swaps `Ex`/`Pan`, not `N`/`S` between `Ex` and `Pan`. Flag for the writer if section order is being normalized; `from_scalar`/`astype` legitimately have no overload sections.
- **Missing order statements:** all 27 full anchors have one. The only public functions with none are the minimal forms (`assume_init`, `into_atleast_*`) and `_f`/method variants; `tensor_from_nested!` states row-major in Notes. If the campaign treats `assume_init`/`into_atleast_*` as full-tier, they would need order notices and the standard sections.
- **`uninit` See also:** lacks the `Similar function from other crates/libraries` H2 that every other full anchor has; if the standard trio is required, add it or record the exception.
- **`asarray` structure:** `OT`-only, no `P`/`R`/`Pan`; the canonical `OT` should remain the single overload presentation (no `OL`), per O3/O5. Section order should match the full-tier template once `P`/`R`/`Pan` are added.

## 5. doc_draft coverage

Test files are in `rstsr-core/tests/doc_draft/`. All modules below use `#[test] fn test_doc()` (or `test_doc_basic` for `astype`) and invoke `crate::specify_test!`; "output-string" means an `assert_eq!(format!(...), ...)` assertion on tensor display/layout/debug output (shape/value `assert_eq!` without formatting is not counted as output-string).

| Anchor(s) | doc_draft module::test (line) | Output-string assertions? | Coverage notes |
|--|--|--|--|
| `arange` | `doc_arange::test_doc` (`test_creation.rs:7`) | yes | device and CPU argument forms; content display assertions |
| `linspace` | `doc_linspace::test_doc` (`:44`) | yes | device/CPU forms |
| `zeros`, `ones`, `full` | `doc_zeros_ones_full::test_doc` (`:79`) | yes | all shape/order/layout and device-less forms, RowMajor/ColMajor layouts |
| `eye` | `doc_eye::test_doc` (`:232`) | yes | all forms incl. explicit order, CPU and device layouts |
| `tril`, `triu` | `doc_tril_triu::test_doc` (`:314`) | yes | every ownership form (view/&TensorAny/owned/mut), implicit/explicit k; ColMajor content checked, **not** result layout of borrowed forms under ColMajor |
| `empty`, `uninit` (+`assume_init` indirectly) | `doc_empty_uninit::test_doc` (`:437`) | yes | shape/order/layout; safe `empty`; `uninit` write + `assume_init`; no dedicated `assume_init`/`assume_init_f` test |
| `zeros_like`, `ones_like`, `full_like`, `empty_like` | `doc_like_family::test_doc` (`:519`) | yes | every Overloads Table form and the K/F/C/bare layouts; exercises both `OL` snippet and full table forms |
| `from_scalar` | `doc_from_scalar::test_doc` (`:659`) | **no tensor display-string assertion** | only `format!("{:?}", a.shape()) == "[]"`, `to_scalar`, `to_vec`, and a `where` broadcast; `a` is printed but not asserted |
| `diag` | `doc_diag::test_doc` (`test_creation_from_tensor.rs:11`) | yes | extract/construct, offset, implicit; asserts ColMajor construct result is `f_contig()` |
| `meshgrid` | `doc_meshgrid::test_doc` (`:62`) | yes | refs, owned, `Vec<&TensorAny>`, `&Vec<&TensorAny>`, copy/implicit defaults, three-tuple, stride-0 layouts |
| `concat` | `doc_concat::test_doc` (`:168`) | yes | refs, negative axis, owned `Vec`, `usize`/`i32` axis; **no `&Vec<TensorAny>` case** |
| `hstack` | `doc_hstack::test_doc` (`:207`) | yes | 1-D/2-D + owned `Vec` |
| `vstack` | `doc_vstack::test_doc` (`:238`) | yes | 1-D/2-D + owned `Vec` |
| `stack` | `doc_stack::test_doc` (`:272`) | yes | implicit/explicit axis, 0-D inputs, owned `Vec` |
| `unstack` | `doc_unstack::test_doc` (`:312`) | yes | axis 0/1, negative axis, view input |
| `atleast_1d` | `doc_atleast_1d::test_doc` (`:354`) | yes | 0-D and 1-D; no `into_atleast_*`/method test |
| `atleast_2d` | `doc_atleast_2d::test_doc` (`:379`) | yes | 0-D, 1-D, 2-D unchanged; no `into_atleast_*` |
| `atleast_3d` | `doc_atleast_3d::test_doc` (`:408`) | yes | 0-D, 1-D, 2-D; no `into_atleast_*` |
| `astype` | `doc_astype::test_doc_basic` (`dtype/test_astype.rs:7, 12`) | yes | view and owned dtype-change, allclose, basic formatting; other astype tests live in `tests/core_func/dtype/test_astype.rs` |
| `asarray` | **none** | n/a | see below |

**`asarray` doc_draft status.** No dedicated `tests/doc_draft` module exists for `asarray`. Its only direct tests are in-crate `src/tensor/asarray.rs::tests::doc_asarray` (940) and `doc_asarray_from_tensor` (1028): they match the visible examples, assert `allclose`/strides/input mutation, and do **not** assert output strings or Debug formatting. Incidental `rt::asarray` setup appears in other doc_draft tests: `docs/test_format.rs::doc_format::display_truncation_exp` (asserts `{:e}` on a 1-D asarray result), `manipulation/test_broadcast.rs::doc_broadcast::doc_broadcast_arrays_*` (5 tests), `indexing/test_adv_indexing_doc.rs::doc_mask_assign::test_doc`, `indexing/test_array_index_doc.rs::doc_array_index::test_doc`, `indexing/test_array_index_assign_doc.rs::doc_array_index_assign::test_doc`, `sorting/test_sort_custom.rs::doc_sort_custom::test_doc`, `sorting/test_unique_values.rs::doc_unique_values::test_doc`. None of these tests `asarray`'s own docstring contract; a doc_draft twin would need to be created for any asarray rewrite (or the campaign must record an explicit exemption). Note the visible asarray examples currently have doctests (hidden `allclose`/stride asserts only), so output comments are not covered anywhere.

**Not covered by doc_draft:** `assume_init` (only exercised inside `doc_empty_uninit`), `into_atleast_1d/2d/3d[_f]`, `concatenate`/`concatenate_f`, all `_f` variants and methods, `&Vec<TensorAny>` container forms for `concat`/`hstack`/`vstack`/`stack`, and `asarray` (see above).

## Uncertainties

- Static reading only; no cargo/doctest was run. Actual Debug output strings are inferred from `format_tensor.rs`; if a different formatter is selected for `TensorAny` at runtime, verify with a doctest.
- `assume_init` and `into_atleast_*` are treated here as minimal-tier public forms (no order notice/sections). If Phase 3 classifies them as full anchors, they are missing order notices, examples, and standard sections.
- `TensorIterOrder::default()` is process-global and changeable (`rstsr-common/src/flags.rs:75–153`); "defaults to `K`" in `*_like` docs and asarray's no-order tensor forms is true only for the initial default. Whether to mention the changeable default is a campaign-level wording choice.
- "Behaves identically under RowMajor and ColMajor" is logically true for tensor values; I classified layout-changing results (`tril`/`triu` borrowed, `diag` construct, `meshgrid` copy=true, `concat`/`hstack`/`vstack`/`stack`, shape creators) as order-dependent per policy §4(b)'s creation-functions precedent. If the writer interprets the one-liner as content-only, the affected functions still need a layout caveat because readers can observe different strides.
- `astype` dtype-pair gaps were checked against `rstsr-dtype-traits/src/promotion.rs` and the local Array API 2024.12 stubs at `~/Git-Others/array-api` (lines 25, 37 in `_2024_12/data_type_functions.py`); feature flags (e.g., `half`) or later dtype additions could change the exact pair list.
- `concat`/`hstack`/`vstack`/`stack` `&Vec<TensorAny>` support was verified in the duplicate impl lists; I did not verify prelude/alias exposure separately (all are in the same module and exported).
- Minor wording items (`arange` "repeatedly adding step", `linspace` "does not panic for any valid input") depend on whether the campaign wants to document allocation-failure exceptions; not treated as primary contradictions.
- `doc_draft` assertions were sampled by grep/rather than exhaustively line-by-line; the yes/no column is reliable, exact counts are indicative.
- The report does not audit the `TensorAny`/`TensorBase` associated methods' docs, `asarray_f`/`astype_f` variant docs, or the `tensor_from_nested!` macro's doctest (`&device` is used in its example while the note says `DeviceCpu` default; out of scope).

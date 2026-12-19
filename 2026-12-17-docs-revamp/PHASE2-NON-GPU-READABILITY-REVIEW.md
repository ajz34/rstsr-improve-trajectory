# Phase 2 non-GPU writing-style and translation review

Reviewer: fresh Kimi K3.1 Pro readability/translation pass
Scope: complete non-GPU Phase 2 worktree relative to `3fcb06a4`, including all ten changed/new English pages, all ten zh-hans counterparts, and all eight changed/new listing files. Roadmap packages 2A-D and 2G-J, `PHASE2-TEACHING-GAPS.md`, and `PHASE2-NON-GPU-NOTES.md` were read. GPU packages 2E/2F are not requested here.

## Verdict: CHANGES REQUESTED

No Critical finding. Five Major issues should be fixed before acceptance. The package otherwise has a useful sequence, strong executable examples, correct placement of the four new pages under Fundamentals, and substantive coverage of every assigned non-GPU package.

## Critical

None.

## Major

### M1. Do not recommend an uninitialized safe output buffer

- English: `book/docs/fundamentals/11-reusing_storage_and_organizing_operations.mdx:23`
- Chinese: `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/11-reusing_storage_and_organizing_operations.mdx:23`

Both pages say that an uninitialized buffer is fine for `_with_output`. The public call receives a mutable tensor, not an uninitialized-output abstraction. This wording can encourage construction of invalid Rust references even though overwrite semantics themselves are correct.

**Fix:** Remove the uninitialized-buffer clause in both languages. Say that any safely initialized scratch tensor of the required shape/layout may be reused because every visible output element is overwritten. Keep the demonstrated initialized `rt::full` buffer in `workflow_with_output_01`.

### M2. The opening tool table overgeneralizes all device moves as layout-preserving

- English: `book/docs/fundamentals/08-device_order_interoperability.mdx:16-23`
- Chinese: `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/08-device_order_interoperability.mdx:16-23`
- Contradicting qualification on the same pages: EN/ZH `:62`

Grouping `change_device`, `to_device`, and `into_device` into a row that never changes layout conflicts with the later, correct statement that `into_device` gathers a partial view. The next sentence, "Only the last two rows rearrange memory," reinforces the wrong first impression. This undermines the page's central tool-selection lesson.

**Fix:** Split the device-move row into `change_device`/`to_device` and `into_device`. State that the first pair preserves representation where the implemented route supports it, while `into_device` always returns an owned result and can gather and compact a partial layout. Change line 23 to "Only explicit layout conversion and gathering forms can rearrange element storage." Apply the same distinction in Chinese.

### M3. The cross-page result-layout rule remains internally inconsistent

- English device guide: `book/docs/fundamentals/07-device_selection.mdx:87`
- Chinese device guide: `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/07-device_selection.mdx:87`
- English order page: `book/docs/order-issue.mdx:46`
- Chinese order page: `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/order-issue.mdx:46`
- English interoperability page: `book/docs/fundamentals/08-device_order_interoperability.mdx:103`
- Chinese interoperability page: `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/08-device_order_interoperability.mdx:103`
- Correct detailed lesson to align with: EN `book/docs/fundamentals/05-arithmetics_and_broadcasting.mdx:142-144`, ZH counterpart `:131-133`

The first location says default order decides the memory arrangement of all newly created results. The other two say a mixed-layout operation's result follows device default order. Page 05 correctly explains the more nuanced elementwise rule: shared contiguous axes are retained and remaining axes follow default order. A reader following the new navigation receives contradictory rules.

**Fix:** At 07:87, distinguish creation/`stack`/`concat` results from elementwise results. At the other two locations, replace the blanket result-order sentence with a short version of the page-05 rule and link to that section. The notes already identify 07:87 as an open item; it should not remain in the accepted package.

### M4. The ownership lesson gives contradictory allocation advice and calls an avoidable copy unavoidable

- English allocation generalization: `book/docs/fundamentals/09-ownership_and_signature_techniques.mdx:30-35`
- Chinese allocation generalization: `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/09-ownership_and_signature_techniques.mdx:30-35`
- Contradicting borrowing/consumption guidance: EN/ZH `:84`
- English unavoidable-copy claim: `book/docs/fundamentals/09-ownership_and_signature_techniques.mdx:66-71`
- Chinese unavoidable-copy claim: `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/09-ownership_and_signature_techniques.mdx:66-71`
- Listing that demonstrates the avoidable route: `book/listings/features-default/tests/ownership_techniques.rs:272-289`

"Computing operations allocate" is too broad on a page that later teaches `a + &b` buffer reuse. More importantly, the page says a view-backed `TensorCow` that must outlive its source requires "one copy you cannot avoid." The listed source is an owned contiguous `sum`; consuming it with `into_shape([2, 6])`, as the next listing does at lines 377-385, moves the buffer without that copy. The example manufactures a borrow and then teaches the resulting copy as inevitable.

**Fix:** Qualify the classification as "Borrowed computing forms normally allocate; consuming forms may reuse a compatible owned buffer." In the no-redundant-copy example, prefer consuming `sum` with `into_shape` when ownership transfer is allowed. Reserve the copy case for a genuinely borrowed source or an API that specifically requires an owned `Tensor` while the owner must remain alive. Explain that distinction explicitly in both languages and adjust assertions/output accordingly.

### M5. zh-hans drops the raw-buffer route needed by the following paragraph

- Canonical English: `book/docs/fundamentals/03-tensor_rust_conversion.mdx:18-23`
- Chinese omission and resulting dangling reference: `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/03-tensor_rust_conversion.mdx:16-21`

English adds `to_raw`/`into_raw` to the second bullet and then contrasts "two routes." Chinese mentions only `into_vec`/`to_vec`, yet still says "这两条路径" and explains a distinction it never introduced. This is a semantic omission, not merely a stylistic difference.

**Fix:** Add the raw-buffer route to the Chinese second bullet, preserving the English meaning: it keeps the backend buffer, which is also `Vec<T>` on CPU. Then retain the following two-route explanation.

## Minor

### m1. Introduce the logical-versus-storage model before the long FFI warning, then remove repetition

- English: `book/docs/fundamentals/03-tensor_rust_conversion.mdx:137-209`
- Chinese: `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/03-tensor_rust_conversion.mdx:135-207`

The page gives raw-layout predicates and a four-stage Cholesky/FFI warning before the new "Backing Storage and the Logical Tensor" section explains the needed mental model. The later section then repeats raw/no-gather behavior and FFI checks. This weakens progressive disclosure and makes the revised page feel appended rather than integrated.

**Fix:** Move the short buffer-plus-layout explanation and `raw_storage_01` before the raw warning. Keep one route-selection summary and one FFI checklist. Leave the detailed Cholesky example as the advanced application after that model rather than duplicating the same rules on both sides.

### m2. "Four routes" introduces only three bullets

- English: `book/docs/fundamentals/03-tensor_rust_conversion.mdx:189-200`
- Chinese: `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/03-tensor_rust_conversion.mdx:187-198`

**Fix:** Either split element access and iterators into separate bullets or say "Three families of routes" / "三类路径" in both languages.

### m3. The two stacked-operation listings repeat the same matrix product without enough new teaching value

- English placement: `book/docs/fundamentals/05-arithmetics_and_broadcasting.mdx:224-235`
- Chinese placement: `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/05-arithmetics_and_broadcasting.mdx:208-219`
- Listings: `book/listings/features-default/tests/arithmetics_and_broadcasting.rs:462-545`

`bcast_stacked_01` and `bcast_dedicated_01` both broadcast one 2-D right-hand side over a two-item stack of 2-by-3 matrices. The second adds a scalar-element reference loop, but largely repeats the first example's setup and output.

**Fix:** Merge them into one example that constructs the stack, performs the broadcast matmul, and checks against per-block or loop references. If two examples are retained, make the second teach a distinct case such as broadcasting both operands or a stacked contraction with a different result shape.

### m4. Avoid "free" when describing view creation

- English: `book/docs/fundamentals/09-ownership_and_signature_techniques.mdx:45`
- Chinese: `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/09-ownership_and_signature_techniques.mdx:45`

The surrounding package correctly avoids universal zero-cost claims, but this sentence says creating a `TensorView` is free. Existing page 02 correctly notes that layout metadata is still cloned.

**Fix:** Say "Creating one does not copy tensor elements; it only handles layout metadata" and use equivalent Chinese wording. This preserves the useful ownership distinction without a performance overclaim.

### m5. The outbound-and-return journey can be demonstrated once rather than reconstructed twice

- English: `book/docs/fundamentals/08-device_order_interoperability.mdx:53-71`
- Chinese: `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/08-device_order_interoperability.mdx:53-71`
- Listings: `book/listings/features-default/tests/device_order_interop.rs:64-177`

`order_interop_03` repeats the complete setup and inbound computation from `order_interop_02` before adding the return. The required complete journey is present, but splitting it this way makes readers compare two near-duplicate listings to identify the new part.

**Fix:** Prefer one outbound-compute-return listing under the journey, or make the return listing explicitly start from a small named helper representing the algorithm. Keep assertions for pointer/layout preservation and the unchanged caller-side order, which are the useful parts.

## Coverage and parity assessment

- **2A advanced indexing:** Covered. Gather, mixed basic/advanced broadcasting, boolean masks, scatter, both order placements, and owned-result behavior have deterministic listings.
- **2B tensor/device conversion:** Covered. Three forms plus `_f`, ownership/copy distinctions, `same_device`, layout qualifications, host/raw/tensor routes, and CPU edge routing are present.
- **2C device/order interoperability:** Substantively covered with a coherent intended journey and inbound/outbound assertions, subject to M2/M3 and optional m5 consolidation.
- **2D ownership/signatures:** All requested topics are present, including reborrow-by-rebuilding, direct Cow flow, tuple/default call forms, and wasteful counterexamples, subject to M4.
- **2G CPU threading:** Covered in useful depth. Device and BLAS pools, nested calls, oversubscription choices, identity, environment, and measurement conditions are included without timing claims.
- **2H broadcasting/stacked operations:** Covered with paired orders, explicit axes, broadcast APIs, failure behavior, stacked matmul, and ownership navigation. m3 is a concision improvement, not missing scope.
- **2I buffers/logical views/interop:** All required techniques are present, including manual-view lifetimes and bounded DLPack discussion. M5, m1, and m2 affect translation and integration quality.
- **2J efficient workflows:** `_with_output`, `matmul_from`, batched triangle packing, explicit diagonal axes, Cow flow, and loop alternatives are present. M1 must be corrected.

Structural checks found identical ordered listing-anchor sequences and explicit heading-id sets in every EN/ZH pair. All new pages use current date/version metadata and no stale `ai_generated`/`translated` fields. The filename prefixes and existing autogenerated Fundamentals category place pages 08-11 in the intended order; cross-links from 02, 05, 07, and `order-issue` provide useful entry points. `git diff --check 3fcb06a4` passed. No em dash, en dash, RUAA reference, trajectory reference, or local absolute path appears in the changed/new package files. No GPU content is requested by these findings.

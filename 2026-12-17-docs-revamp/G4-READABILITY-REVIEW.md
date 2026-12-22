# G4 readability review

## Verdict

The information architecture is sound—function → forms → device matrix → audit—but the current rendering puts too much of the audit into every caller-facing cell. **No Critical findings; three Major presentation issues.** The 3-form versus 5-form decision need not change to fix them.

## Major

### 1. Device matrices are dominated by repeated conditions, not availability

The longest `eigh` HIP row is **799 characters**, with a **334-character Builder cell**; the CUDA Builder cell is 267 characters. Even an ordinary OpenBLAS Builder cell is 250 characters. The same text is repeated for all six CPU BLAS devices. See `rstsr-linalg-traits/src/docs/generated/eigh-device-support.md` lines 11-18 and `book/docs/reference/device-capabilities.mdx` lines 53-60.

On a narrow screen this becomes either extreme horizontal scrolling or many short wrapped lines; comparing statuses across rows is harder than reading the caveats. Rustdoc is especially affected because the large table arrives as one undifferentiated block.

**High-impact reduction:** keep matrix cells to status plus only genuinely device/form-specific availability exceptions, for example:

- `conditional — no mutable view`
- `conditional — 2-D tuple forms only`
- `conditional — evd/gvd only`
- otherwise simply `implemented` / `not implemented`

Move ownership/write-back/scratch, common failure behavior, diagonal handling, and driver details into short per-form notes below the matrix. Preserve every behavior-changing caveat, but state shared text once and exceptions next to the relevant device. For example, one shared `eigh` Builder note can cover 2-D views, `eigvals_only=false`, ownership/write-back, Cholesky mutation, subsets, and `InvalidValue`; the matrix then only distinguishes Faer/Serial absence and CUDA/HIP driver restrictions.

Also remove **CI context-gated**, **shared CUDA source tree**, and route-selection prose from rustdoc/public cells. These are audit/implementation facts, conflict with the intended projection that routes and verification live on the audit page, and are not availability caveats.

### 2. Form-level facts are immediately repeated in every applicable cell

The public Forms table already states that Builder operands are 2-D views and fixes `eigvals_only`, and that generalized tuple operands are read-only on every device (`book/docs/reference/device-capabilities.mdx` lines 41-45). Nevertheless those facts appear again in almost every Builder/Generalized cell.

This is the safest duplication to remove: it does not require changing the semantic model or dropping information. Keep the Forms table as the common contract, use the device matrix for differences, and add only behavior that is not already expressed there. The audit repeats the same Forms tables again at `book/docs/reference/capability-audit.mdx` lines 63-67 and 120-124, which strengthens the impression of a second API reference rather than an evidence page.

### 3. The audit’s eight-column tables are difficult to scan and mix evidence with API prose

Each of the six tables has ten device rows—**60 total** across the page—and eight columns: Device, Status, Route, Verification, Conditions, Evidence, Lifecycle, Gap reason. A representative CPU BLAS Builder row is **520 characters**, including **281 characters of condition IDs** and 110 characters of evidence IDs; HIP has a **341-character Conditions cell** (`book/docs/reference/capability-audit.mdx` lines 101-112). Lifecycle is `none` throughout.

**Minimal audit direction:**

- Main audit rows: **Device / Status / Route / Verification / Evidence** only.
- Omit Lifecycle until it has values; put gap reasons in a small notes/gaps section or an expandable row detail.
- Link condition IDs to the glossary, or show only short condition labels; do not reproduce full behavioral prose in both record rows and glossary.
- Keep the expanded evidence register—it is the audit’s distinct value—but render each long recipe as a headed block or `<details>` disclosure rather than one enormous bullet. The current evidence bullets at `book/docs/reference/capability-audit.mdx` lines 216-225 are hundreds to thousands of characters and are difficult to locate by workflow/job.
- Remove duplicated Forms tables and explicitly call the caller-facing page canonical for behavior. The audit should answer “what supports this status claim?”, not restate the calling contract.

## Minor

- **Public page ordering:** function-first lookup works, but the ten-row Devices register precedes both function matrices. A compact scope sentence and direct `eigh` / `eigvalsh` links would get users to the answer sooner; crate/feature registration can remain below or on the audit.
- **Rustdoc scope note:** `rstsr-linalg-traits/src/docs/generated/eigh-device-support.md` line 5 is one long three-sentence paragraph. Two sentences suffice: coverage/omission caveat, then “Common conditions follow; device-specific restrictions are shown in the matrix.”
- **Labels:** prefer visually distinct, short status labels over `implemented (...)`; status and caveat should not run together as one prose token.
- **README projection map:** `capability/README.md` lines 91-95 accurately describes current output, but after reduction it should distinguish common per-form conditions from device-specific cell caveats. This is a documentation alignment issue, not a schema change.

## EN/ZH concerns for the translation reviewer

- The zh-hans audit evidence notes remain entirely English, including environment explanations and every `note` at `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/reference/capability-audit.mdx` lines 216-225. Commands, paths, and test identifiers should stay verbatim, but explanatory prose needs translation.
- `有条件` is terse to the point of ambiguity; `有条件实现` is clearer if space permits.
- `CI 受上下文限制` does not convey the actionable condition. In audit prose prefer `仅在推送到 main 或 PR 带有 ci:full 标签时运行`; it should disappear from the public matrix.
- `拥有的输入` and `草稿空间` are literal/awkward. Consider `按值传入的张量` and `用作工作区，调用后内容未定义`; `scratch` should consistently emphasize the post-call contents caveat rather than merely name storage.
- Chinese cells use ASCII semicolons with spaces; Chinese punctuation and shorter bullet-like notes would improve scanning once content is moved out of tables.

## Recommended minimal presentation

Retain the current files, ledger granularity, and three semantic forms. Make the **rustdoc and public matrices status-first**, with a small number of common per-form notes plus device-specific exceptions. Make the **audit evidence-first**, with five-column records, linked condition/gap details, no empty lifecycle column, and expandable full CI recipes. This yields the largest readability gain without reducing availability information or behavior-changing caveats.

No RSTSR files were edited; this report is the only file written for the review.

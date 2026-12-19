# G2 zh-hans translation review

Reviewer: fresh GLM-5.4, high (`g2-glm-translation`).
Status: complete on the frozen 14-file G2 draft. Read-only.

## Verdict

No blocking correction. All five page pairs and navbar.json are structurally
one-to-one and semantically faithful. Three low-severity fidelity fixes are
recommended; optional style is separated below.

## Required low-severity corrections

### T1. Descriptive claim rendered as advice

EN `book/docs/index.mdx:31`: "The pages are written to be read in order."
ZH `.../current/index.mdx:31`: "这些页面建议按顺序阅读。" changes the property
of the pages into advice and drops "written".

Correction: `这些页面按顺序编写，供依次阅读。`

### T2. Translate "ranges" precisely

EN `book/docs/quickstart.mdx:44`: "build tensors from Rust data, ranges, and
other tensors."
ZH `.../current/quickstart.mdx:44` uses `序列`, which is not the Rust range
terminology used by existing pages.

Correction: `由 Rust 数据、range 与其他张量创建张量。`

### T3. Do not narrow all lookup pages to quick-reference pages

EN `book/docs/reference/index.mdx:41`: "Lookup pages in this book:" introduces
both quick-reference and explanatory pages.
ZH `.../current/reference/index.mdx:41`: `本书中的速查页面：` is too narrow.

Correction: `本书中可供查阅的页面：`

## Optional style

No optional item requires G2 action. The delta finalizer may accept a small
wording improvement only where it is already editing the same line; broader
terminology harmonization is deferred.

- The old landing commitment sentence's softer Chinese register disappears if
  readability R2 is applied; no separate translation fix is then needed.
- `RSTSR 是否适合您的项目` tracks "Is RSTSR a fit?" slightly more explicitly.
- `各 API 层面` is a natural alternative to `API 表面`.
- Fundamentals ZH `一个完整的第一份程序` can become `一个完整的入门程序`.
- Layout translated as `布局` versus retained `layout` is a later terminology
  pass, not G2.
- Array API status wording variants are acceptable; no change needed.
- Reference `crate 速查模块` can match existing `crate 速查表模块`.
- Reference `CUDA 与 HIP 设备库` can become `CUDA 与 HIP 设备 crate` for
  consistency with the page's other crate terminology.
- Quickstart `来自 NumPy？` can become `从 NumPy 转来？`.

## Verified without findings

- Identical page structures and heading order; matching frontmatter positions and
  `pagination_next`.
- Identical explicit anchors, including `#getting-started`.
- Identical relative link targets and external URLs.
- Identical `rust file=welcome anchor=quickstart` fence and shared English
  comments/output/assertions in the listing.
- Identical dependency and rstsr_meta version values.
- Existing terminology reused appropriately for installation, fundamentals,
  NumPy migration, order, ownership, and developer installation.
- All mapped ZH files exist with Chinese content; no hidden English fallback.
- Navbar.json covers all five new API labels with natural translations.

No unrelated legacy translation cleanup is authorized.

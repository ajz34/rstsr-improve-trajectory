# G2 IA / route fact pack

Status: read-only scout output, persisted 2026-12-18. No RSTSR edits, no
build, no commit by this scout.

- RSTSR branch `261217/docs-revamp`; current HEAD `ed90ff85` (the G3c commit
  landed after dispatch). Dispatch baseline was `e3827d62`.
- Book observations were made on the working tree before and after that
  commit; `git diff --stat -- book` was empty at `ed90ff85`, so the book tree
  is unchanged.
- All source citations below are relative to `/home/a/rstsr_pack/rstsr` unless
  marked `trajectory/`; `trajectory/` means
  `/home/a/rstsr_pack/rstsr-improve-trajectory/2026-12-17-docs-revamp/`.
  Generated build facts come from `book/build/` and
  `book/.docusaurus/` written by the baseline bilingual build at
  2026-12-18 17:48–17:49.
- Scope authority: `trajectory/ROADMAP.md:26-56`, `:118-142`;
  `trajectory/CHARTER.md:60-65`, `:190-195`. Book ownership boundary: book
  owns teaching, orientation, and migration; docs.rs owns exact per-item
  contracts; no second prose API reference; no capability matrix.

---

## 0. Current state (observed)

### 0.1 Current user-doc routes

Actual routes are numeric-prefix-stripped. The source-derived URL list in
`trajectory/G1-BASELINE.md:389-391` is wrong about the `00-`…`06-` prefixes.

EN user routes (relative to deployed base `/rstsr/`):

- `/docs/why-rstsr`
- `/docs/warning`
- `/docs/fundamentals` (category index doc)
- `/docs/fundamentals/installation` (from `00-installation.mdx`)
- `/docs/fundamentals/tensor_creation` (from `01-tensor_creation.mdx`)
- `/docs/fundamentals/structure_and_ownership` (from `02-structure_and_ownership.mdx`)
- `/docs/fundamentals/tensor_rust_conversion` (from `03-tensor_rust_conversion.mdx`)
- `/docs/fundamentals/indexing` (from `04-indexing.mdx`)
- `/docs/fundamentals/arithmetics_and_broadcasting` (from `05-arithmetics_and_broadcasting.mdx`)
- `/docs/fundamentals/common_functions` (from `06-common_functions.mdx`)
- `/docs/order-issue`
- `/docs/for-numpy`
- `/docs/numpy-cheatsheet`

Evidence: `book/build/docs/` contains `fundamentals.html`,
`fundamentals/installation.html`, etc.; sidebar hrefs in
`book/.docusaurus/docusaurus-plugin-content-docs/default/p/rstsr-docs-454.json`
are `/rstsr/docs/fundamentals/installation`, etc.; default number-prefix
stripping in `book/node_modules/@docusaurus/plugin-content-docs/lib/numberPrefix.js`.
`book/build/sitemap.xml` lists `/rstsr/docs/why-rstsr`,
`/rstsr/docs/fundamentals`, `/rstsr/docs/fundamentals/installation`, etc.

ZH user routes: same paths with `/zh-hans` prefix (for example
`/zh-hans/docs/fundamentals/installation`). Evidence:
`book/.docusaurus/docusaurus-plugin-content-docs/default/p/rstsr-zh-hans-docs-b2b.json`,
`book/build/zh-hans/docs/`, `book/.docusaurus/routes.js`.

### 0.2 Current non-user routes

- Home: `/` (`book/src/pages/index.js`); ZH `/zh-hans`.
- Empty MDX page route: `/main-markdown` (and `/zh-hans/main-markdown`),
  from `book/src/pages/main-markdown.mdx` (empty file); EN sitemap entry
  present. It is imported by `book/src/pages/index.js:9` for an empty home
  section (`:38-51`).
- Local search: `/search` (and localized).
- Blog: `/blog`, `/blog/archive`, `/blog/authors`,
  `/blog/rstsr-first-report`, `/blog/rstsr-second-report`,
  `/blog/rstsr-third-report` (and `/zh-hans/...`).
- Dev docs plugin (`routeBasePath: 'dev'`, `book/docusaurus.config.js:134-143`):
  `/dev/dev-install` (`sidebar_position: 1`), `/dev/agent-workflow` (`:2`),
  `/dev/doc-guide` (`:3`), `/dev/ffi-header-update` (`:5`), and ADR routes
  `/dev/adr/adr-0000-charter`, `adr-0001-symlink-to-rstsr-agents`,
  `adr-0003-three-artifact-faithfulness-model`,
  `adr-0004-creation-from-tensor-category`, `adr-0005-axis-index-errors`,
  `adr-0006-openmp-default-feature`, `adr-0007-doctest-verified-api-docs`,
  `adr-0008-uninitialized-allocation-contract`,
  `adr-0009-lapacke-translation-layer`, `adr-0010-lapack-interface-layer`,
  `adr-0011-zero-size-layout-policy`, `adr-0012-entry-binary-test-matrix`,
  `adr-0013-cuda-linalg-tier`, `adr-0014-unified-ffi-module-layout`,
  `adr-0015-cuda-nvrtc-cubin`, `adr-0016-cuda-gemm-compute-policy`,
  `adr-0017-cuda-linalg-cutensor-compute-policy`,
  `adr-0018-cuda-hip-shared-source`, and deprecated
  `/dev/adr/deprecated/adr-0002-entry-binary-test-matrix`
  (plus `/zh-hans/dev/...`).
- `book/build/` contains no `docs/index.html`, no `docs.html`, no `dev.html`,
  and no dev root page. There is no `/docs` landing and no `/dev` landing.

### 0.3 Current sidebar (EN / ZH)

From `p/rstsr-docs-454.json` and `p/rstsr-zh-hans-docs-b2b.json`:

| pos | EN label | ZH label | type | target |
| --- | --- | --- | --- | --- |
| 1 | Why RSTSR | 为何选择 RSTSR | link | `/docs/why-rstsr` |
| 2 | Think Before Using RSTSR | 为什么不使用 RSTSR | link | `/docs/warning` |
| 3 | Fundamentals | 基本使用文档 | category, collapsed | `/docs/fundamentals` |
| 5 | Row/Column Major Order Issues | 行/列优先问题 | link | `/docs/order-issue` |
| 6 | RSTSR for NumPy Users | 面向 NumPy 用户的 RSTSR | link | `/docs/for-numpy` |
| 7 | NumPy-RSTSR Cheatsheet | NumPy-RSTSR 速查表 | link | `/docs/numpy-cheatsheet` |

Position 4 is empty. Fundamentals children, in order:
`00-installation`, `01-tensor_creation`, `02-structure_and_ownership`,
`03-tensor_rust_conversion`, `04-indexing`, `05-arithmetics_and_broadcasting`,
`06-common_functions`, with ZH labels 安装与库导入, 张量创建, 张量结构与所有权,
张量与 Rust 类型相互转换, 基础索引与元素索引, 算术运算与广播, 常用函数.
The Fundamentals category is linked to `book/docs/fundamentals/index.mdx` and
is collapsed by default. Its current content has two H1s (`User Document`,
`Welcome to RSTSR`) and inline Rust from `:9-54`; ZH equivalent at
`book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/index.mdx:9-54`.

### 0.4 Current navigation and redirects

- Navbar (`book/docusaurus.config.js:157-188`): User Document (docSidebar
  userDocSidebar), Dev Document (docSidebar devDocSidebar, dev plugin), Blog,
  locale dropdown, GitHub. "User Document" currently renders `/docs/why-rstsr`
  (first sidebar doc); with a landing at sidebar position 0 it will target
  `/docs` automatically (`DocSidebarNavbarItem` uses the sidebar's first
  link, `book/node_modules/@docusaurus/theme-classic/lib/theme/NavbarItem/DocSidebarNavbarItem.js`).
- Footer (`book/docusaurus.config.js:219-241`): "API Document" has only
  `rstsr`, `rstsr-core`, `rstsr-openblas`.
- Redirects: only ADR-0002 (`book/docusaurus.config.js:121-133`), from
  `/dev/adr/adr-0002-entry-binary-test-matrix` to
  `/dev/adr/deprecated/adr-0002-entry-binary-test-matrix`. It is emitted per
  locale (`book/build/dev/adr/adr-0002-entry-binary-test-matrix/index.html`
  and `book/build/zh-hans/dev/...`). No user-page redirects exist.
- ZH theme translations: `book/i18n/zh-hans/docusaurus-theme-classic/navbar.json`,
  `footer.json`. Docs-plugin sidebar translations:
  `book/i18n/zh-hans/docusaurus-plugin-content-docs/current.json`.
- `book/i18n/zh-hans/` contains localized user docs, dev docs, and ADRs at
  `i18n/zh-hans/docusaurus-plugin-content-docs/current/` and
  `...-docs-dev/current/`.

### 0.5 Build/cache caveats observed

- `book/.docusaurus/docusaurus-plugin-content-docs/default/site-docs-reference-device-support-*.json`
  files exist with mtime 2026-12-17 12:42, but there is no
  `book/docs/reference/` source and no reference route in `book/build/` or
  `sitemap.xml`. These are stale cache artifacts; do not treat them as
  existing pages, and run `npm run clear` before final validation.
- Book config: `baseUrl` `/rstsr/` or `RSTSR_DOCS_BASE_URL`
  (`book/docusaurus.config.js:17-18`), `trailingSlash: false` (`:64`),
  `onBrokenLinks: 'throw'` (`:66`), markdown links set to `warn` (`:67-71`),
  i18n `en` + `zh-hans` (`:76-79`), docs plugin `path: 'docs'` and
  `sidebarPath: './sidebars.js'` with default `routeBasePath: 'docs'`
  (`:86-97`), autogenerated sidebars (`book/sidebars.js:17-19`;
  `book/sidebars-dev.js:18-19`), Docusaurus 3.10.2
  (`book/package.json`).

---

## 1. Recommended new pages, routes, frontmatter, positions, anchors

### 1.1 New pages and files

| Purpose | EN source → public route | ZH source → public route |
| --- | --- | --- |
| `/docs` landing ("Start here") | `book/docs/index.mdx` → `/docs` | `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/index.mdx` → `/zh-hans/docs` |
| Tested quickstart | `book/docs/quickstart.mdx` → `/docs/quickstart` | `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/quickstart.mdx` → `/zh-hans/docs/quickstart` |
| Reference / API-map landing | `book/docs/reference/index.mdx` → `/docs/reference` | `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/reference/index.mdx` → `/zh-hans/docs/reference` |
| Tested quickstart listing | `book/listings/features-default/tests/quickstart.rs` (or an anchored, asserted reuse of `welcome.rs`) | — |

`docs/index.mdx` becomes the docs version home doc: Docusaurus treats `index`
as a category-index filename and gives it slug `/` under `routeBasePath`,
so `trailingSlash: false` yields public route `/docs` and static output
`docs.html` (same pattern as current `fundamentals/index.mdx` →
`/docs/fundamentals`, `fundamentals.html`). Source-derived from
`book/node_modules/@docusaurus/plugin-content-docs/lib/docs.js` (`isCategoryIndex`),
`lib/slug.js`, `lib/versions/version.js`, and
`book/node_modules/@docusaurus/core/lib/server/plugins/routeConfig.js`
(`applyRouteTrailingSlash`).

`docs/reference/index.mdx` is the Reference category's index doc and owns
`/docs/reference`. With only one doc in `reference/`, Docusaurus
post-processing renders it as a plain top-level sidebar link, not a collapsible
category (`lib/sidebars/postProcessor.js`). Adding children under `reference/`
later would turn it into a category without moving the route.

### 1.2 Recommended frontmatter

No `ai_generated` / `translated` fields (D2,
`trajectory/G1-BASELINE.md:417-420`). `sidebar_label` and `sidebar_position`
are required by `book/dev/doc-guide.mdx:41-63`; `description` is optional.

`book/docs/index.mdx`:

```yaml
---
sidebar_label: Start here
sidebar_position: 0
rstsr_meta:
  date: 2026-12-18
  rstsr_version: "0.11.0-alpha.1"
---
# Start here
```

`book/i18n/zh-hans/docusaurus-plugin-content-docs/current/index.mdx`:

```yaml
---
sidebar_label: 开始使用
sidebar_position: 0
rstsr_meta:
  date: 2026-12-18
  rstsr_version: "0.11.0-alpha.1"
---
# 开始使用
```

`book/docs/quickstart.mdx`:

```yaml
---
sidebar_label: Quickstart
sidebar_position: 3
rstsr_meta:
  date: 2026-12-18
  rstsr_version: "0.11.0-alpha.1"
---
# Quickstart
```

ZH: `sidebar_label: 快速入门`, `sidebar_position: 3`, H1 `# 快速入门`.

`book/docs/reference/index.mdx`:

```yaml
---
sidebar_label: Reference
sidebar_position: 5
rstsr_meta:
  date: 2026-12-18
  rstsr_version: "0.11.0-alpha.1"
---
# Reference
```

ZH: `sidebar_label: 参考`, `sidebar_position: 5`, H1 `# 参考`.

Alternative label if the lead prefers: `sidebar_label: API map` (ZH
`API 导航`) with route unchanged; "Reference" matches the roadmap category
name and is recommended.

### 1.3 Recommended top-level sidebar order

Preserves the existing fit → limitations order and all existing page order;
inserts landing and Quickstart before Fundamentals; fills the old position-4
region with Reference.

| pos | EN sidebar item | ZH sidebar item | state |
| --- | --- | --- | --- |
| 0 | Start here | 开始使用 | new `docs/index.mdx` |
| 1 | Why RSTSR | 为何选择 RSTSR | unchanged |
| 2 | Think Before Using RSTSR | 为什么不使用 RSTSR | unchanged |
| 3 | Quickstart | 快速入门 | new `docs/quickstart.mdx` |
| 4 | Fundamentals (category) | 基本使用文档 | index position 3 → 4; children unchanged |
| 5 | Reference | 参考 | new `docs/reference/index.mdx` |
| 6 | Row/Column Major Order Issues | 行/列优先问题 | 5 → 6 |
| 7 | RSTSR for NumPy Users | 面向 NumPy 用户的 RSTSR | 6 → 7 |
| 8 | NumPy-RSTSR Cheatsheet | NumPy-RSTSR 速查表 | 7 → 8 |

Within Fundamentals, keep `00-installation` first and the existing `01`–`06`
order; do not rename or renumber Fundamentals files.

Note: with this order, the built-in docs "Next" pagination from `/docs` goes
to Why RSTSR, not Quickstart. The landing's explicit path links should carry
the new-user route, or set `pagination_next: quickstart` on the landing
frontmatter (source-derived, verify in build). Alternative if the lead wants
pagination landing→Quickstart: Quickstart at 1, Why at 2, Warning at 3,
Fundamentals at 4, Reference at 5, with two additional existing frontmatter
edits.

### 1.4 Stable anchors

Use explicit `{#...}` IDs on every heading that will be deep-linked, with the
same ID in both locales. The heading-numbering plugin injects numbers into
H2+ text and therefore into auto IDs (built examples:
`id="1-getting-started"`, `id="2-ownership-conversion"`), while explicit IDs
survive (`id="creation"` etc. in built `numpy-cheatsheet.html`). Evidence:
`book/src/remark-heading-numbering.js:24-44`,
`book/docs/numpy-cheatsheet.mdx:67`, `book/build/docs/numpy-cheatsheet.html`.
A leading numeric prefix on an existing auto anchor is not a stable contract.

Recommended anchors:

- `/docs` (`book/docs/index.mdx`):
  - `#quickstart` — the install → first-result → next-concept path.
  - `#fit` — fit / limitations pointers.
  - `#learn` — Fundamentals and next-concept entry.
  - `#reference` — Reference/API map, cheat sheet, NumPy migration.
  - `#development` — developer docs entry.
- `/docs/quickstart` (`book/docs/quickstart.mdx`):
  - `#install` — minimal setup needed to run the example.
  - `#first-result` — complete program and real expected output.
  - `#next-steps` — next concept links.
- `/docs/reference` (`book/docs/reference/index.mdx`):
  - `#api-map` — where each API surface lives.
  - `#full-api` — docs.rs full API links.
  - `#book-reference` — book lookup pages.
  - `#scope` — book vs rustdoc ownership.
- Existing pages: link at page root for installation, ownership, order,
  NumPy migration, and developer docs. Use the already-stable explicit
  anchors on `/docs/numpy-cheatsheet` (`#creation`,
  `#indexing-and-assignment`, `#ownership-views-and-device-conversion`,
  `#core-array-api-linear-algebra`, `#dense-linear-algebra`, etc. at
  `book/docs/numpy-cheatsheet.mdx:67,134,645,782,843`).
- Optional section-level anchors on existing pages, if the writer wants them:
  add `{#getting-started}` to `## Getting Started` at
  `book/docs/fundamentals/00-installation.mdx:10`, and
  `{#ownership-conversion}` to `## Ownership Conversion` at
  `book/docs/fundamentals/02-structure_and_ownership.mdx:62`, mirrored in
  ZH with the same IDs. Current auto IDs for those headings are
  `#1-getting-started` and `#2-ownership-conversion`; no current in-repo
  links target them. Do not change the `01-tensor_creation` heading targeted
  by `book/docs/fundamentals/02-structure_and_ownership.mdx:95`
  (`01-tensor_creation.mdx#2-converting-rust-slices-to-rstsr-tensorview` and
  its ZH counterpart).

### 1.5 Content ownership boundaries (not prose)

- `/docs`: orientation and routing only; no quickstart code block, no API
  tables, no capability matrix. Links to installation, quickstart,
  fit/limitations, Fundamentals, Reference, NumPy migration, developer docs.
- `/docs/quickstart`: the one complete tested first-run walkthrough,
  including minimal dependency/setup, code from a tested listing with real
  output/assertion, and "next concept" links. Detailed feature/build.rs
  configuration remains on the installation page.
- `/docs/reference`: API map and ownership statement only. Prominent docs.rs
  full-API links, existing book reference lookup links, and a short statement
  that exact contracts live in rustdoc. No signatures, no per-function
  contracts, no per-device capability table, no only-pilot links.

---

## 2. Handling `fundamentals/index.mdx`, route moves, redirects

### 2.1 Decision

Keep `book/docs/fundamentals/index.mdx` and its ZH counterpart in place; keep
`/docs/fundamentals` and the Fundamentals category. Change content only:

- Remove the inline welcome example and the duplicate H1
  (`book/docs/fundamentals/index.mdx:9-54`; ZH
  `.../fundamentals/index.mdx:9-54`).
- Leave one category heading (`# Fundamentals` / `# 基本使用文档`), a short
  category orientation, and `<DocCardList />` (currently line 13).
- Move the welcome/first-result example into `/docs/quickstart` as the single
  canonical, tested example. Do not keep the code in both places.
- Update the installation page's old link: `[Welcome Page](index.mdx)` at
  `book/docs/fundamentals/00-installation.mdx:27` and ZH line 26
  (`[欢迎页面](index.mdx)`) to the quickstart page (relative file link
  `../quickstart.mdx`).
- Update the home CTA from `/docs/fundamentals` to `/docs` at
  `book/src/pages/index.js:27-31`.
- Keep `sidebar_label: Fundamentals` / `基本使用文档` and update only the
  position (3 → 4 under the recommended order).

Deleting `fundamentals/index.mdx` would remove the linked category index doc
and `/docs/fundamentals`, and would require category metadata/redirects; do
not do that in G2. The doc is the category's link doc in
`p/rstsr-docs-454.json` (`href: /rstsr/docs/fundamentals/`).

### 2.2 Existing route moves and redirects

**No existing route moves in the recommended plan. No new redirects are
needed.** All existing routes in §0.1–§0.2 stay intact. Keep the existing
ADR-0002 redirect unchanged (`book/docusaurus.config.js:121-133`).

Redirects that are NOT justified (routes that never existed; do not add):

- `/docs/fundamentals/00-installation`, `/docs/fundamentals/01-tensor_creation`,
  etc. (number prefixes are stripped; actual routes have no prefix).
- `/docs/installation`, `/docs/quickstart-*`, `/docs/intro`, `/docs/api`,
  `/docs/cheatsheet`.
- `/docs/reference/device-support`, `/docs/reference/known-gaps` (stale
  `.docusaurus` cache only; not current source).
- `/dev` or `/rstsr-book/*` (external legacy host; maintainer-owned).

Only conditional redirect: if the empty `/main-markdown` page
(`book/src/pages/main-markdown.mdx`) is deleted, it is a real current route in
both locales, so add `/main-markdown` → `/docs` (or `/`) and remove the
`index.js` import/QuickStartSection. Since it is empty and harmless, **leave it
alone in G2**; do not repurpose it as the docs landing.

Redirect mechanics if ever needed: under `trailingSlash: false`, use
non-trailing-slash `from` and `to`; `to` must be an exact existing route path
or the plugin throws in post-build; redirects are emitted per locale
(`book/node_modules/@docusaurus/plugin-client-redirects/lib/collectRedirects.js`;
`book/node_modules/@docusaurus/core/lib/server/plugins/routeConfig.js`).

---

## 3. Navbar, config, sidebar, i18n changes

### 3.1 `sidebars.js`

No change. Keep `userDocSidebar: [{type: 'autogenerated', dirName: '.'}]`
(`book/sidebars.js:17-19`) and the dev sidebar autogeneration
(`book/sidebars-dev.js:18-19`). New pages and ordering come from paths and
frontmatter.

### 3.2 Navbar (`book/docusaurus.config.js:157-188`)

Add one left-side API dropdown, immediately after User Document (or after Dev
Document; pick one):

```js
{
  type: 'dropdown',
  label: 'API',
  position: 'left',
  items: [
    { label: 'API map', to: '/docs/reference' },
    { label: 'Full API (docs.rs)', href: 'https://docs.rs/rstsr' },
    { label: 'Core API (docs.rs)', href: 'https://docs.rs/rstsr-core' },
    { label: 'Linalg API (docs.rs)', href: 'https://docs.rs/rstsr-linalg-traits' },
  ],
}
```

This is the bounded "top-level API navigation" change: internal Reference map
first, then prominent docs.rs full-API roots. Reference (`#full-api`) owns the
full link set. Keep User Document, Dev Document, Blog, locale, GitHub unchanged.
The "User Document" target moves to `/docs` automatically when the landing is
the first sidebar item (verify in build). Docusaurus localizes plain `to:`
navbar links and applies `trailingSlash: false` (current built navbar `/blog`
renders `/rstsr/zh-hans/blog`; `book/build/zh-hans/index.html`).

Do not change `routeBasePath`, `trailingSlash`, `onBrokenLinks`, or i18n
locales.

### 3.3 Footer (`book/docusaurus.config.js:219-241`)

Optional but recommended: add `{ label: 'rstsr-linalg-traits', href:
'https://docs.rs/rstsr-linalg-traits' }` to the existing "API Document" column
(so footer covers facade, core, linalg, OpenBLAS). If added, add the
corresponding `footer.json` label. Do not restructure the footer or chase
pre-existing legacy keys in G2.

### 3.4 i18n JSON

- `book/i18n/zh-hans/docusaurus-theme-classic/navbar.json`: add entries for
  all new navbar labels (top-level and dropdown items both become
  `item.label.<label>` keys per
  `book/node_modules/@docusaurus/theme-classic/lib/translations.js`):
  - `item.label.API` → `API`
  - `item.label.API map` → `API 导航`
  - `item.label.Full API (docs.rs)` → `完整 API（docs.rs）`
  - `item.label.Core API (docs.rs)` → `核心 API（docs.rs）`
  - `item.label.Linalg API (docs.rs)` → `线性代数 API（docs.rs）`
  Missing keys silently fall back to English (no build error), so check the
  zh-hans navbar in the build.
- `book/i18n/zh-hans/docusaurus-theme-classic/footer.json`: only if footer
  labels are added (for example `link.item.label.rstsr-linalg-traits`).
- `book/i18n/zh-hans/docusaurus-plugin-content-docs/current.json`: **not
  required for the new pages**. The zh-hans build iterates the EN doc source
  list and resolves each source from the localized dir first, falling back to
  EN (`book/node_modules/@docusaurus/plugin-content-docs/lib/docs.js`
  `readVersionDocs`; `book/node_modules/@docusaurus/utils/lib/dataFileUtils.js`
  `getContentPathList`); localized doc frontmatter supplies sidebar labels.
  Only add category translation keys (for example
  `sidebar.userDocSidebar.category.Reference`) if Reference becomes a true
  multi-page category, or if `npm run write-translations -- --locale zh-hans`
  is deliberately run; inspect its diff because the file has legacy/duplicate
  keys (both `category.Fundamentals` and `category.基本使用文档`).
- ZH sidebar labels for the new pages come from localized frontmatter
  (`开始使用`, `快速入门`, `参考`); docs with missing ZH files silently render
  English, so file parity is mandatory even though the build will not fail.

### 3.5 Homepage

Change only the CTA target in `book/src/pages/index.js:27-31`:
`to="/docs/fundamentals"` → `to="/docs"`. Leave the empty `main-markdown`
import/section intact.

---

## 4. Current valid links and ambiguous targets

Routes below are current built routes (EN; prefix `/zh-hans` for ZH). Relative
`.mdx` links inside user docs resolve to localized clean routes (built
`book/build/zh-hans/docs/numpy-cheatsheet.html` proves
`./fundamentals/00-installation.mdx` → `/rstsr/zh-hans/docs/fundamentals/installation`).
Cross-plugin absolute links such as `/dev/dev-install` localize because the
zh-hans build uses localized base path (`/rstsr/zh-hans/assets/...` in
`book/build/zh-hans/index.html`); verify in the build.

| Topic | Valid target(s) | Notes / ambiguous or broken targets |
| --- | --- | --- |
| Installation | `/docs/fundamentals/installation` | Source `book/docs/fundamentals/00-installation.mdx`. H1 "Installation and Prelude Import"; first section "Getting Started". **Never** use `/docs/fundamentals/00-installation` (never existed). Existing "Welcome Page" link (`:27`, ZH `:26`) must change to quickstart. |
| Next concept | `/docs/fundamentals/tensor_creation`, then `/docs/fundamentals/structure_and_ownership` | "Next concept" is not a named page; these are the next two Fundamentals docs. Use from landing `#learn` and quickstart `#next-steps`. |
| NumPy migration | `/docs/for-numpy` and `/docs/numpy-cheatsheet` | Distinct roles: `for-numpy` is the conceptual comparison/migration guide (`book/docs/for-numpy.mdx:9-31`); `numpy-cheatsheet` is table-first lookup (`book/docs/numpy-cheatsheet.mdx:41-65`) with stable explicit section anchors. Do not conflate or swap them. |
| Order | `/docs/order-issue` | "Row/Column Major Order Issues" (`book/docs/order-issue.mdx:13`); already linked from `why-rstsr.mdx:91`, `05-arithmetics_and_broadcasting.mdx:20`, and ZH pages. |
| Ownership | `/docs/fundamentals/structure_and_ownership` | "Tensor Structure and Ownership"; section "Ownership Conversion" (`:62`). Use page root or add `{#ownership-conversion}`. |
| Fit / limitations | `/docs/why-rstsr`, `/docs/warning` | Warning title is "Think Before Using RSTSR" (`book/docs/warning.mdx:9`). Do not copy the mismatched link text "Why Not Use RSTSR" from `why-rstsr.mdx:105` (G1 C36; out of G2 scope). |
| Developer docs | `/dev/dev-install`, `/dev/doc-guide`, `/dev/agent-workflow`, `/dev/ffi-header-update`, `/dev/adr/adr-0000-charter` | `/dev` is **not** a route (no root page); link `/dev/dev-install` (first dev doc) or a specific page. Dev plugin `routeBasePath: 'dev'` (`docusaurus.config.js:134-143`). ADR guide is `/dev/adr/adr-0000-charter`; ADR-0002 is only at deprecated path/redirect. ZH dev routes exist under `/zh-hans/dev/...`. |
| Cheatsheet lookup | `/docs/numpy-cheatsheet#creation`, `#indexing-and-assignment`, `#ownership-views-and-device-conversion`, `#core-array-api-linear-algebra`, `#dense-linear-algebra`, `#miscellaneous-and-optional-surfaces`, etc. | IDs already explicit and built (`book/docs/numpy-cheatsheet.mdx:67,134,645,782,843,968`). Stable. |
| Array API status | docs.rs `https://docs.rs/rstsr/latest/rstsr/array_api_standard/index.html` | Rustdoc page, not a book page. Already linked from `numpy-cheatsheet.mdx:60`, `03-tensor_rust_conversion.mdx:48`, etc. |
| API specification | docs.rs `https://docs.rs/rstsr/latest/rstsr/api_specification/index.html` | Rustdoc page; already linked from `numpy-cheatsheet.mdx:59`, `03-tensor_rust_conversion.mdx:27`, etc. |
| Rustdoc cheatsheet | docs.rs `https://docs.rs/rstsr/latest/rstsr/cheatsheet/index.html` | Already linked from `numpy-cheatsheet.mdx:61`; `rstsr/src/lib.rs:22-40` defines `cheatsheet` and feature-gated `cheatsheet::linalg`. |
| Device support | Repository README `https://github.com/RESTGroup/rstsr#features` | No book device-support page in current source; README table is at `readme.md:45-59`. Do not link or create `/docs/reference/device-support` in G2. |
| Known gaps | `/docs/warning`, docs.rs API status pages | No dedicated known-gaps page in current source; do not create a capability/known-gaps matrix in G2. |
| Fit | `/docs/why-rstsr` | "Why RSTSR" (`book/docs/why-rstsr.mdx:9`). |
| Developer installation doc | `/dev/dev-install` | "Installation (dev)" (`book/dev/dev-install.mdx:11`); `/dev/doc-guide` is docs-build/translation/listing rules (`book/dev/doc-guide.mdx:17-63,105-143`). |
| ADR guidance | `/dev/adr/adr-0000-charter` | "0000 - What an ADR records"; actual ADRs 0001, 0003-0018; 0002 deprecated. |

### 4.1 Full-API docs.rs links for Reference and navbar

Current valid full-rustdoc roots (verified HTTP 302→200 on 2026-12-18):

- `https://docs.rs/rstsr` — facade API; docs.rs build enables
  `default`, `openblas`, `linalg`, `sci`, `tblis`, `dlpack`, with no CUDA/HIP
  (`rstsr/Cargo.toml:137-141`); covers `prelude`, `api_specification`,
  `array_api_standard`, `cheatsheet`, and `cheatsheet::linalg`
  (`rstsr/src/lib.rs:22-57`).
- `https://docs.rs/rstsr-core` — core tensor/device API.
- `https://docs.rs/rstsr-linalg-traits` — dense linalg API (G3b/G3c surface).
- Existing footer target `https://docs.rs/rstsr-openblas` (verified in G1
  baseline) may remain.

Do not link `https://docs.rs/rstsr-hip` on prominent pages: G1 recorded it as
404/unavailable (`trajectory/G1-BASELINE.md:143-159`). Device crate
docs.rs availability is uneven (pre-release vs stable split recorded in the
same table); keep the Reference page's device pointer to the repository README
table or verified crate pages, and do not turn this into a capability matrix.
Existing book links use `/latest/rstsr/...` module URLs; D5 allows unversioned
docs.rs links and temporarily stale targets
(`trajectory/G1-BASELINE.md:430-432`), so do not sweep existing links in G2.

---

## 5. Minimal file inventory and risks

### 5.1 Inventory

New files (7, plus listing choice):

1. `book/docs/index.mdx`
2. `book/docs/quickstart.mdx`
3. `book/docs/reference/index.mdx`
4. `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/index.mdx`
5. `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/quickstart.mdx`
6. `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/reference/index.mdx`
7. `book/listings/features-default/tests/quickstart.rs` (or anchored/asserted
   reuse of `book/listings/features-default/tests/welcome.rs`; quickstart
   scout decides).

Modified files for the recommended plan:

- `book/docusaurus.config.js` — API navbar dropdown; optional footer linalg
  link.
- `book/i18n/zh-hans/docusaurus-theme-classic/navbar.json` — new labels;
  `footer.json` only if footer changes.
- `book/docs/fundamentals/index.mdx` + ZH counterpart — slim to category
  index, remove welcome code/duplicate H1, position 3→4.
- `book/docs/fundamentals/00-installation.mdx` + ZH counterpart — Welcome
  Page link → quickstart; optional `{#getting-started}`.
- `book/src/pages/index.js` — home CTA `/docs/fundamentals` → `/docs`.
- `book/docs/order-issue.mdx`, `book/docs/for-numpy.mdx`,
  `book/docs/numpy-cheatsheet.mdx` + ZH counterparts — frontmatter
  `sidebar_position` 5→6, 6→7, 7→8 only (6 files).
- Optional: `book/docs/fundamentals/02-structure_and_ownership.mdx` + ZH
  counterpart if adding `{#ownership-conversion}`.
- Conditional: `book/i18n/zh-hans/docusaurus-plugin-content-docs/current.json`
  only if regenerated or Reference becomes a multi-page category.

No new redirects. No `_category_` files. No `sidebars.js` change. No listing
change to `book/Cargo.toml` unless the quickstart listing requires it (book
workspace pins released crates `>=0.7.9` at `book/Cargo.toml:12-20`).

### 5.2 Risks / Docusaurus mechanics

1. **Autogenerated sidebar.**
   - Root `docs/index.mdx` is a normal top-level doc item, not a category;
     `docs/reference/index.mdx` with no siblings is post-processed into a
     plain link. Sorting is by numeric `position` then `source`
     (`book/node_modules/@docusaurus/plugin-content-docs/lib/sidebars/generator.js`
     `sortItems`). Avoid position ties.
   - The Fundamentals category is collapsed by default; a top-level Quickstart
     is materially more discoverable than one inside Fundamentals.
   - NAV: `User Document` navbar target follows the first sidebar link.
2. **`routeBasePath`.**
   - User docs plugin uses the preset default `docs` (`docusaurus.config.js:86-97`);
     dev plugin sets `routeBasePath: 'dev'` (`:134-143`). Do not change them.
   - Do **not** create `src/pages/docs.js|mdx` for the landing: the docs plugin
     already owns the non-exact `/docs` wrapper; use `docs/index.mdx`. Do not
     repurpose `src/pages/main-markdown.mdx`.
3. **`trailingSlash: false`.**
   - Public links omit trailing slash; index docs become `docs.html`,
     `reference.html` alongside child directories (like current
     `fundamentals.html` + `fundamentals/`). Sidebar plugin data may show
     trailing-slash hrefs (`/rstsr/docs/fundamentals/`), but route paths are
     normalized by `applyRouteTrailingSlash` (`core/lib/server/plugins/routeConfig.js`).
   - Redirects require non-slash `from`/`to` and exact existing `to` paths, or
     post-build throws (`plugin-client-redirects/lib/collectRedirects.js`).
4. **zh-hans parity.**
   - ZH build uses EN source list with localized-file-first lookup; missing ZH
     files silently fall back to English. Every new EN page and touched EN page
     needs a matching ZH file with the same relative path, same positions, and
     same explicit anchor IDs. Navbar/footer labels need explicit JSON entries.
     `current.json` is not required for the new pages (localized frontmatter
     supplies labels).
   - `npm run build` builds all locales (`book/dev/doc-guide.mdx:17-31`); run
     `npm run clear` first to drop stale cache artifacts.
5. **Link/warning gate.**
   - `onBrokenLinks: 'throw'`; markdown link resolution only warns
     (`docusaurus.config.js:66-71`); broken anchors are not set to throw.
     "No broken links or warnings" requires checking the build log. Use
     explicit anchors and verify deep links. Relative `.mdx` links are
     build-resolved; plain route links without `.mdx` are not resolved by the
     markdown-link plugin.
6. **Tested quickstart dependency.**
   - Current welcome code on `fundamentals/index.mdx` is inline prose code;
     `listings/features-default/tests/welcome.rs` exists but is unreferenced
     by any page. Book listings compile against released crates
     (`book/Cargo.toml:12-20`); CI runs `cargo test` in `book`
     (`.github/workflows/book-listings.yml`, "Test documentation listings"
     step). Quickstart page must embed a tested listing with real output and
     ideally assertions (`book/dev/doc-guide.mdx:105-143`); quickstart scout
     evidence is a prerequisite.
7. **External/docs.rs links.**
   - docs.rs `/latest` resolves to older stable per G1, but D5 permits
     unversioned/temporarily broken docs.rs targets. Do not add capability
     claims or unverified crate roots; `docs.rs/rstsr-hip` is unavailable.
8. **Empty `/main-markdown` route.**
   - It is empty but live and sitemap-listed in both locales; leave it in G2.
     Removing it later requires a redirect and `index.js` cleanup.
9. **Unresolved until build:** see §7.

---

## 6. What NOT to change in G2

- Do not build the full Start here / Learn / How-to / Explanation / Reference /
  Development IA or move existing pages into it (G6). No route moves.
- Do not move `numpy-cheatsheet`, `for-numpy`, `order-issue`, or Fundamentals
  children; do not delete `fundamentals/index.mdx`; no `_category_.json` or
  generated-index pages for Fundamentals/Reference.
- Do not add Reference children (device-support, known-gaps, Array API status
  pages), capability matrices, ledger data, or per-device pages (G4/G5/G6).
- Do not write a second prose API reference, function-contract tables, or
  copy rustdoc contracts into the API map; do not advertise only the
  eigh/eigvalsh pilot as "the API".
- Do not change `routeBasePath`, `trailingSlash`, `onBrokenLinks`, i18n
  locales, `sidebars.js`, or the dev-docs plugin; do not add a pages-plugin
  `/docs` route.
- Do not add redirects for routes that never existed; keep the existing
  ADR-0002 redirect; do not delete `/main-markdown` without redirect/import
  cleanup.
- Do not modify the six accepted G3c files, G3a/G3b docs, rustdoc/API/export/
  runtime code, docs.rs metadata, README/CHANGELOG, or the book dependency
  policy.
- Do not mass-repair existing docs.rs `/latest` links, existing G1-deferred
  items (`why-rstsr.mdx:105` label mismatch, duplicate H1 in
  `03-tensor_rust_conversion.mdx:8-12`, stale provenance/version text), or
  developer docs.
- No G4, G5, G6, G7; no `llms.txt`/machine entry points; no commit, push,
  fetch, rebase, or historical-branch inspection (already instructed).

---

## 7. Build-verification questions (source-derived, not build-tested here)

Verify in the bilingual implementation build (`cd book && npm run clear &&
npm run build`, then inspect route/HTML output and warnings):

1. Does `book/docs/index.mdx` with `sidebar_position: 0` produce exact route
   `/docs` (`build/docs.html`), appear first in both sidebars, and make the
   "User Document" navbar href `/rstsr/docs` (EN) / `/rstsr/zh-hans/docs` (ZH)?
2. Does single-doc `book/docs/reference/index.mdx` render as a plain top-level
   sidebar link labeled "Reference" / "参考" (not a collapsible category), with
   route `/docs/reference` (`build/docs/reference.html`) and localized label
   without a `current.json` key?
3. Do the new API dropdown labels and subitems translate as intended, and do
   `to: '/docs/reference'` and the external docs.rs links render correctly in
   both locales?
4. Does the position table produce the intended order in both locales with no
   ties or duplicate docs, after clearing `.docusaurus` cache?
5. Are the build logs free of broken-link and broken-anchor warnings, and does
   the landing's pagination/`pagination_next` (if used) go to the intended
   target? Check `onBrokenAnchors` defaults and both locale builds.
6. Do cross-plugin developer-doc links from the landing render as
   `/rstsr/dev/dev-install` (EN) and `/rstsr/zh-hans/dev/dev-install` (ZH)?
7. Does the tested quickstart listing pass `cargo test` in `book/` and produce
   the exact output shown (and assertion), with the listing filename unique
   under `listings/` and the page using a `file=` anchor rather than inline
   code?
8. Do `/docs/fundamentals` and the installation page still resolve and show
   the category DocCardList and updated quickstart link in both locales, and
   does `/main-markdown` remain unchanged?
9. Does the sitemap contain the three new EN/ZH routes and no accidental
   reference/device-support routes from stale cache?

### Docusaurus source basis for the source-derived claims

- Index-doc slug/category conventions: `book/node_modules/@docusaurus/plugin-content-docs/lib/docs.js`
  (`isCategoryIndex`, `getMainDocId`), `lib/slug.js` (`getSlug`).
- Version path and trailing-slash route normalization:
  `lib/versions/version.js` (`getVersionPathPart`),
  `book/node_modules/@docusaurus/core/lib/server/plugins/routeConfig.js`
  (`applyRouteTrailingSlash`).
- Autogenerated sort: `lib/sidebars/generator.js` (`sortItems`, position then
  source).
- Single-doc category post-processing: `lib/sidebars/postProcessor.js`
  (empty category with linked doc becomes a normal link).
- Redirect validation and trailing-slash handling:
  `book/node_modules/@docusaurus/plugin-client-redirects/lib/collectRedirects.js`.
- Navbar/footer translation keys: `book/node_modules/@docusaurus/theme-classic/lib/translations.js`.
- Doc-sidebar navbar first-link target:
  `book/node_modules/@docusaurus/theme-classic/lib/theme/NavbarItem/DocSidebarNavbarItem.js`.
- ZH localized-file priority/fallback: `lib/docs.js` (`readVersionDocs`),
  `book/node_modules/@docusaurus/utils/lib/dataFileUtils.js`
  (`getContentPathList`, `getFolderContainingFile`).

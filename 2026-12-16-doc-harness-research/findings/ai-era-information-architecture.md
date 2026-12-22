# AI-era information architecture: documentation for humans and agents without a second source of truth

Findings file of agent `docs-ai`. Cross-cutting topic; the per-library evidence for NumPy, SciPy,
CuPy, PyTorch, xtensor, ndarray and NumSharp lives in the other findings files. This file covers
brief questions 7 and 12 and the agent-facing half of question 10.

Everything below was checked on **2026-12-16** unless another date is given. Verification levels:

- **[direct]** fetched over HTTP and the body was read, or read from a local file.
- **[meta]** existence, size or registry metadata only; content not evaluated.
- **[reported]** a secondary source says so and the primary source could not be reached from this
  host. Never rely on a `[reported]` line alone.

Commands, response bodies and logs are under `scratch/docs-ai/` (section 10).

## 1. Snapshot

| Item | Value |
| --- | --- |
| RSTSR reference checkout | `~/rstsr_pack/rstsr` at `ee3caaab` (brief); trajectory checkout `e728bb88` |
| Book | Docusaurus 3.10.2 (`book/package.json`), source `book/docs/*.mdx`, `book/dev/*.mdx`; live at `https://restgroup.github.io/rstsr/` |
| API docs | rustdoc on docs.rs; docstrings authored in the crates; published `rstsr` on docs.rs is **0.10.4** (fetched today) |
| Structured API data | `https://docs.rs/crate/rstsr/latest/json` → HTTP 200, `application/zstd` [direct] |
| Existing agent docs for maintainers | `rstsr/rstsr-agents/` (`AGENTS.md`, `CONTEXT.md`, `rules/`, `skills/`, `adr/`) |
| Existing agent docs for library users | none: `/rstsr/llms.txt` 404, `/rstsr/robots.txt` 404, `/rstsr/docs/numpy-cheatsheet.md` 404 [direct] |
| Sitemap | `/rstsr/sitemap.xml` 200, 45 `<loc>` entries [direct] |

Local checkouts used read-only: `~/Git-Others/numpy` `48fecee545`, `scipy` `791ccf2df0`, `cupy`
`8f7a35d16a`, `pytorch` `d3c95b8` (sparse; `docs/` not materialised), `xtensor` `eb899ea`,
`ndarray` `53df84a`, `array-api` `ff497ed8`. A case-insensitive grep for `llms.txt`, `llms-full`,
`llmstxt` over all seven found **no matching file**.

Network limits of this host, which decide the `[reported]` lines: Google hosts time out,
`developers.openai.com` and `platform.openai.com` answer 403, `docs.rs` HTML pages and
`raw.githubusercontent.com` reset intermittently (docs.rs JSON succeeded with retries).

## 2. Information architecture

### 2.1 What the llms.txt proposal now says (v2.1, November 2026) [direct]

Source: <https://llmstxt.org/> and <https://llmstxt.org/changes.html>.

- Scope: "a `/llms.txt` markdown file ... at the site root, **or at any path within it**, covering
  the pages under that path". v2 "lets a site that only controls a path, such as a GitHub Pages
  project site, participate fully." This is exactly RSTSR's situation (`/rstsr/` on
  `restgroup.github.io`; the origin root belongs to GitHub).
- Content: one required H1, a blockquote summary, optional `Base URL:`, then H2 sections whose
  lists are `[name](url): notes`. The `Optional` section convention of v1 "has been dropped".
- Consumption model, stated directly in v2: "Agents are expected to view or search llms.txt to
  find the information they need, then follow the relevant links. ... The file itself stays small
  enough to fit in context. The detail lives behind the links, and is fetched only when needed."
  The v1 context-expansion tool (`llms_txt2ctx`) "is no longer part of the proposal".
- Companion: pages "provide a clean markdown version of those pages at the same URL ... with `.md`
  appended ... or with the extension replaced by `.md`", discovered through
  `rel="alternate" type="text/markdown"` and `rel="describedby"` (`<link>` or HTTP `Link:`).
- Self-described status: "thousands of sites publish an llms.txt file, documentation platforms
  generate one automatically"; it "is designed to coexist with current web standards" and is
  "open for community input" in `AnswerDotAI/llms-txt`. It is a proposal, not a standard.

### 2.2 Limits of llms.txt

**It is a discovery convention with no consumer obligation.** An individual Internet-Draft,
`draft-arsentev-llm-context-discovery-01` (published 2026-10-05; "not endorsed by the IETF and has
no formal standing") [direct], makes the critique precisely:

- "There is still no media type, no statement of what a conforming consumer is required to do,
  and no size discipline."
- Its one-origin measurement: 46,155 crawler-token requests in 15 days, **zero** retrievals of
  `/llms.txt` or `/llms-full.txt`; in the 3 days after deployment, 698 of `robots.txt` and 282 of
  `sitemap.xml`. The author's own limits: three days, one publisher, self-asserted user agents,
  "establishes that the convention is not working on this deployment, not why".
- On size: an index "SHOULD NOT exceed 100,000 octets"; a detail resource should be divided above
  1,000,000 octets; "the cost of retrieving a 600-kilobyte detail resource is not the transfer
  but its persistence in the context window".
- On content: "A publisher SHOULD therefore write the index resource so that it is **useful
  alone**, rather than as a table of contents that is meaningless without its targets."
- On sitemaps: "SHOULD NOT generate one from the other mechanically, as a context file that is a
  transcription of a sitemap communicates nothing that the sitemap did not."
- On cross-origin links: "A consumer MUST NOT attribute the content of a cross-origin index
  resource to the advertising origin." This matters for a book whose API reference lives on
  docs.rs (section 9, layer 5).
- It proposes `/.well-known/llm-context`, a `Link: rel="llm-context"` and a robots.txt record as
  discovery. The well-known path is unavailable to a GitHub Pages project site; the draft says a
  path-scoped `/llms.txt` "remains discoverable through the link relation".

**No first-party statement was found that any lab's agent or crawler fetches `/llms.txt`
automatically.** OpenAI's and Google's own docs appear to publish one (below), but publishing is
not consuming. Google Search Central reportedly lists llms.txt among tactics not needed for its AI
search features while Chrome's Lighthouse has an experimental agentic-browsing audit for it
`[reported]` — both Google pages were unreachable from this host.

**Adoption in the compared ecosystem is thin** (section 2.3): none of NumPy, SciPy, CuPy, JAX,
xtensor, the Array API spec, Rust std or Python publishes one at the conventional path; PyTorch
and docs.rs do.

### 2.3 Verified adoption (HTTP status, 2026-12-16)

| Site | URL probed | Result | Note |
| --- | --- | --- | --- |
| NumPy | `numpy.org/llms.txt`, `/doc/stable/llms.txt`, `/doc/2.5/llms.txt`, `/llms-full.txt` | **404** all | no llms.txt |
| SciPy | `docs.scipy.org/llms.txt`, `/doc/scipy/llms.txt` | **404** | `objects.inv` 200, 124,567 B |
| CuPy | `docs.cupy.dev/en/stable/llms.txt`, `/en/latest/llms.txt` | **404** | |
| JAX | `docs.jax.dev/en/stable/llms.txt` (old RTD URL redirects there) | **404** | |
| Array API spec | `data-apis.org/array-api/latest/llms.txt` | **404** | `objects.inv` 200, 6,294 B |
| xtensor | `xtensor.readthedocs.io/en/latest/llms.txt` | **404** | `objects.inv` 200, 42,115 B |
| PyTorch docs | `docs.pytorch.org/docs/stable/llms.txt` | **200**, 394,090 B | 3,501 lines, 3,496 links, one `## Docs` section, alphabetical, no descriptions, several `[<no title>]` entries; links to `.md` renditions. Generator not inspected. |
| PyTorch | `/docs/stable/llms-full.txt`; `/llms.txt` | **404** | no full dump; not at site root |
| PyTorch tutorials | `docs.pytorch.org/tutorials/llms.txt` | **200**, 31,741 B | 285 lines, second flat index |
| Rust std / Cargo | `doc.rust-lang.org/stable/llms.txt`, `/cargo/llms.txt` | **404** | |
| **docs.rs** | `https://docs.rs/llms.txt` | **200**, 4,497 B | guidance-first; section 2.5 |
| Python | `docs.python.org/3/llms.txt` | **404** | |
| RSTSR book | `restgroup.github.io/rstsr/llms.txt`, `/robots.txt` | **404** | `sitemap.xml` 200 |
| Anthropic platform docs | `docs.anthropic.com/llms.txt` → `platform.claude.com/docs/llms.txt` | **200** | flat index of every page incl. API endpoints, `.md` links, ends "For more comprehensive documentation, see llms-full.txt" |
| Claude Code docs | `code.claude.com/docs/llms.txt` | **200**, 55,501 B | 241 links; nested by navigation; one-line description per link; `.md` links; `## Indexes` to per-locale full files labelled "(230 pages)" |
| OpenAI | `developers.openai.com/llms.txt` | **403** from both fetch paths | own homepage reportedly says "For the complete documentation index, see llms.txt ... appending .md" `[reported]` |
| Google | `ai.google.dev/gemini-api/docs/llms.txt` | connection timeout | `aistudio.google.com/llms.txt` named in a `.md` page `[reported]` |
| Microsoft Learn | `learn.microsoft.com/en-us/llms.txt` | **404** | first-party channel is the Learn MCP server (section 2.5) |
| GitHub Docs | `docs.github.com/llms.txt` | **200**, 28,642 B | points to JSON APIs as "the preferred way for LLMs" |
| Docusaurus, Sphinx, Read the Docs, MkDocs Material, Nextra, Starlight, MDN, VS Code docs | `/llms.txt` on each | **404** all | no first-party file on their own sites |
| Fumadocs, GitBook, NVIDIA CUDA, React, Vue, Vite, Deno | `/llms.txt` on each | **200** all | Deno has four named artefacts; NVIDIA uses task-triggered descriptions |
| Mintlify | `docs.mintlify.com/llms.txt` | 530 | listed by llmstxt.org as generating it automatically `[reported]` |

Community generators (npm registry, [meta]): `docusaurus-plugin-llms` 0.7.0 (MIT, created
2025-05-16, last modified 2026-12-09, `rachfop/docusaurus-plugin-llms`), `vitepress-plugin-llms`
1.15.0, `starlight-llms-txt` 0.12.0, `fumadocs-core` 17.0.1. Docusaurus itself has no built-in
support. None of the plugins' output was evaluated.

### 2.4 Four archetypes of agent entrypoint observed

1. **Exhaustive index** (PyTorch): every page, no selection, ~394 KB, about 100k tokens at a rough
   4 characters per token. Useful as a lookup table for a tool, not as something an agent reads
   first. This is the shape the IETF draft calls a transcribed sitemap.
2. **Curated map** (Claude Code docs, NVIDIA, React, Vite): mirrors the navigation, 30–240
   links, each with a one-sentence purpose, details behind `.md` links.
3. **API pointer** (GitHub Docs): the file explains endpoints (versions, page list, article body
   as markdown) and tells tools to use them rather than crawl.
4. **Guidance for a foreign site** (docs.rs): a site-level file that tells agents which
   machine-readable substrate exists per crate and what not to do (crawl HTML).

### 2.5 First-party guidance on making documentation usable by agents

**docs.rs** (`https://docs.rs/llms.txt`) [direct] — the most consequential source for RSTSR,
because RSTSR's API reference is hosted there:

> "Documentation is available as rustdoc HTML pages, as rustdoc JSON, and as ZIP archives. For
> programmatic access, prefer rustdoc JSON over the HTML pages."

> "Do not crawl the HTML pages to collect documentation in bulk. Download rustdoc JSON or the
> documentation archive instead."

> "The rustdoc JSON format is not stable and changes between Rust releases. Each file has a
> `format_version` field. ... its schema is the rustdoc-types crate"

Sources it names: `https://docs.rs/crate/{name}/{version}/json` (zstd by default, `.gz` for gzip;
`{version}` exact, `latest`, or a semver requirement such as `~4`; `/crate/{name}/{version}/{target}/json`
for another target), the ZIP archive at `/crate/{name}/{version}/download`, `all.html` in the
documentation root, `/crate/{name}/{version}/status.json`, the crates.io sparse index. It also asks
tool authors to "send a `User-Agent` header that names the tool and gives contact information".
The docs.rs about page adds: "We started building rustdoc JSON on 2025-05-23" [direct].

**Anthropic** [direct, fetched as the `.md` renditions of its own docs]:

- Context budget: "good context engineering means finding the smallest possible set of high-signal
  tokens that maximize the likelihood of some desired outcome"; "context rot: as the number of
  tokens in the context window increases, the model's ability to accurately recall information
  from that context decreases" (`anthropic.com/research/effective-context-engineering-for-ai-agents`).
- Just-in-time retrieval and "progressive disclosure — allows agents to incrementally discover
  relevant context through exploration"; the hybrid model: "CLAUDE.md files are naively dropped
  into context up front, while primitives like glob and grep allow it to navigate its environment
  and retrieve files just-in-time" (same post).
- Instruction files: "target under 200 lines per CLAUDE.md file. Longer files consume more context
  and reduce adherence"; "The more specific and concise your instructions, the more consistently
  Claude follows them"; imports "don't reduce its context cost"; "Claude treats CLAUDE.md files
  and auto memory as context. They aren't enforced configuration" (`code.claude.com/docs/en/memory`).
- Progressive loading of skills: "Keep `SKILL.md` under 500 lines. Move detailed reference
  material to separate files."; "skill descriptions are loaded into context so Claude knows
  what's available, but full skill content only loads when invoked"; descriptions are "truncated
  at 1,536 characters"; "Once a skill loads, its content stays in context across turns, so every
  line is a recurring token cost" (`code.claude.com/docs/en/skills`).
- Costs in its own example session: project instruction file 1,800 tokens, skill descriptions
  450, one 2,400-token file read (`code.claude.com/docs/en/context-window`). Each `.md` page
  starts with a two-line pointer back to `llms.txt`, and its front matter names a search endpoint
  for agents "instead of crawling individual pages" (Cloudflare "search for agents",
  `/.well-known/search?q=`).

**Microsoft** (`github.com/MicrosoftDocs/mcp`, README) [direct]: a remote MCP server at
`https://learn.microsoft.com/api/mcp` with `microsoft_docs_search` (semantic search) and
`microsoft_docs_fetch` ("Fetch and convert a Microsoft documentation page into markdown
format"), plus a `maxTokenBudget` parameter that "limits the token count in search tool responses
by truncating the content". Rationale given: "Stop relying on outdated training data or risky web
searches."

**OpenAI** (`github.com/openai/agents.md`, README) [direct]: "a simple, open format for guiding
coding agents. Think of AGENTS.md as a README for agents: a dedicated, predictable place to
provide context and instructions to help AI coding agents work on your project." Scope is agents
working **on** a repository. Anthropic reads `AGENTS.md` in place of `CLAUDE.md` "so a repository
already set up for other coding agents works" (`code.claude.com/docs/en/memory`) [direct].

**Hosting vendor measurement** (Vercel, "The rise of the AI crawler", 2024-12-17) [direct]:
"none of the major AI crawlers currently render JavaScript. This includes: OpenAI (OAI-SearchBot,
ChatGPT-User, GPTBot), Anthropic (ClaudeBot), ByteDance (Bytespider), Perplexity (PerplexityBot)";
Gemini uses Googlebot's renderer; "Common Crawl (CCBot) ... does not render pages". Advice:
"Prioritize server-side rendering for critical content ... documentation". Dated 2024 and not an
AI-lab source; treat as the best available measurement, not a rule.

## 3. Audience path and conceptual load

Two agent audiences must be kept apart; RSTSR already serves the first and not the second.

| Audience | Question it brings | Existing RSTSR answer | Needed entrypoint |
| --- | --- | --- | --- |
| Maintainer agent (works on rstsr) | conventions, tests, skills, ADRs | `rstsr-agents/` via `AGENTS.md`, skills, rules | none new; it is canonical and symlinked |
| User agent (writes code with rstsr) | which call, which feature, which device, which version | rustdoc on docs.rs, book | a small index; today it must guess |

An agent arriving with a NumPy mental model needs, in this order: (1) install line and the `rt::`
namespace; (2) the handful of semantic deviations (`%` is matmul, tuple argument groups, `_f`
fallible twins, row-major default); (3) the NumPy cheat sheet; (4) API reference and feature
flags; (5) device and dtype limits. Points 2 and 3 already exist as tested artefacts in the
crates (`rstsr/src/docs/cheatsheet.md`, `rstsr-core/src/docs/array_api_standard.md`); an
entrypoint only has to name them.

Load of the existing artefacts, by character count [direct from the JSON `docs` fields]; tokens
are a rough estimate at 3–4 characters each:

| Artefact | Characters | Rough tokens | Fits a first read? |
| --- | --- | --- | --- |
| `cheatsheet` module doc | 12,774 | 3–4k | yes |
| crate-root doc of `rstsr` | 8,697 | 2–3k | yes |
| `api_specification` module doc | 32,606 | 8–11k | as a second step |
| `array_api_standard` module doc | 64,822 | 16–22k | on demand |
| all docstrings of `rstsr-core` (997 items) | 720,184 | 180–240k | never preload |

The lesson from sections 2.2 and 2.5: nothing larger than the cheat sheet should be in an always
read entrypoint; everything else is a link.

## 4. Docstring / page anatomy

**Model entrypoint, Anthropic's Claude Code file** [direct], abbreviated:

```markdown
# Claude Code Docs

> Official documentation for Claude Code, Anthropic's agentic coding tool available in the
> terminal, IDE, desktop app, and browser. Covers installation, configuration, skills, ...

## Getting started

### Overview

#### Getting started

- [Overview](https://code.claude.com/docs/en/overview.md): Claude Code is an agentic coding tool that reads your codebase, edits files, runs commands, ...
- [Claude Code changelog](https://code.claude.com/docs/en/changelog.md): Release notes for Claude Code, including new features, improvements, and bug fixes by version.
```

And its closing section, which is how it discloses the size of full dumps:

```markdown
## Indexes

- [French (230 pages)](https://code.claude.com/docs/_llms/fr.txt): Premiers pas, Développer avec Claude Code, ...
```

**Model guidance file, docs.rs** [direct], the part that addresses RSTSR directly:

```markdown
### Which source to use

- Signatures, items, trait implementations or doc comments of a crate: rustdoc JSON
- A single item that a user asked about: its HTML page, or rustdoc JSON when you need more than a few items
- Documentation of many crates or versions: rustdoc JSON or the documentation archive, one download per crate version. Do not crawl the HTML pages.
```

**What a rustdoc page contributes.** RSTSR's table pages are attached with
`#![doc = include_str!(...)]`, so one markdown source produces the HTML page and the same text
inside rustdoc JSON (section 8.3). Anatomy of the cheat-sheet lead-in (`rstsr/src/docs/cheatsheet.md`,
lines 5–25): a one-paragraph statement of scope, the `use` line, then four bulleted standing
assumptions (row-major, tuple overloading, fallible twins, where functions live). That lead-in is
what makes the rows below it interpretable without the surrounding book, and it is the pattern to
keep.

Variation worth noting: the umbrella crate's JSON has no documented functions of its own — its 96
items are 69 `use` re-exports, 26 modules and one type alias. The signatures live in
`rstsr-core` (9,978 items, 3,785 functions, 2,813 impl blocks) and `rstsr-linalg-traits` (916
items) [direct].

## 5. Deviations from NumPy and how they are taught

For this topic the relevant deviation is infrastructural, not semantic.

- The Python stack is Sphinx-based and exposes a cross-reference inventory; none of the studied
  Sphinx projects publishes an llms.txt (section 2.3).
- The Rust stack exposes rustdoc JSON through docs.rs for every crate built since 2025-05-23, and
  docs.rs publishes its own agent guidance.
- So an agent that "knows NumPy docs" will look for `objects.inv` and HTML; for rstsr it should
  be sent to rustdoc JSON plus the HTML page of one item. An RSTSR entrypoint should say this in
  two lines rather than restate either convention.

How rstsr teaches the NumPy-to-RSTSR step today is the right shape for agents too: a status
column (`Y` / `C` / `P` / `D` / `T` / `Fixed` / blank) defined once at the top of
`rstsr-core/src/docs/array_api_standard.md` (lines 9–16), and a cheat sheet whose rows are
executed by `rstsr/tests/cheatsheet_core.rs` and `cheatsheet_linalg.rs` with reference values from
`rstsr/tests/cheatsheet/parity.py` (skill `api-cheatsheet-conventions`, section 1: "the Rust test
is the executable truth"). ADR file `adr-0003-three-artifact-faithfulness-model.md` exists in the
sitemap; its text was not read here.

## 6. Tables and context

Verified on the live cheat-sheet page [direct]:

- Docusaurus renders GFM tables as real `<table>` elements: 19 tables on
  `/rstsr/docs/numpy-cheatsheet`, first table with header cells `NumPy | RSTSR | Description`.
  A plain HTTP fetch returns the table text; no JavaScript is needed.
- The heading identifiers carry the section numbers injected by
  `book/src/remark-heading-numbering.js`: `1-common-non-computational-operations`,
  `11-printing-tensors`, `21-device-parameter-device`. **Consequence:** inserting a section
  renumbers every later heading and silently breaks every deep link to it. This is the opposite
  of the stable-anchor property agents need, and it is a prerequisite to fix before any index
  promises anchors.
- The same table text exists a second time as the markdown source inside the `docs` string of
  the rustdoc JSON item, with the intra-doc links resolved into its `links` map (8 link edges for
  `cheatsheet`, 257 for `array_api_standard`, 427 for `api_specification`). Within the crate docs,
  the same page is one source with two renderings (HTML and JSON); the book page is separately
  maintained (see the cross-check below).

> **Lead cross-check (2026-12-16).** The book page and the crate page are not one source.
> `book/docs/numpy-cheatsheet.mdx` is a separate 518-line MDX file with listing includes;
> `rstsr/src/docs/cheatsheet.md` is a 285-line crate doc. Identical table text is copied
> content, not a shared include. The `api_specification` and `array_api_standard` pages live in
> crate docs (with symlinks inside `rstsr/src/docs/`) and have no book mirror. The one-source/
> two-rendering conclusion holds for crate doc → rustdoc HTML/JSON, not for book → rustdoc.

Implications for table shape:

- A status legend must sit in the same `docs` string as the table (it does) so that the JSON
  consumer sees it.
- A heading number is decoration, not identity. Agents should cite the item path or the page
  URL, never "section 3.2".
- Machine-queryable records should not be scraped from a table at all when the type system
  already states the fact (signatures, trait bounds, impl blocks are fields in rustdoc JSON).

## 7. Wording and language conventions

Rules for the entrypoint text, each tied to a first-party source above:

1. Name the consumer and the version in the first blockquote (llmstxt.org format; Claude Code
   file). State the rstsr version the entrypoint was checked against.
2. One line per link, describing **when to go there**, in the imperative or the task form:
   NVIDIA's "Use this guide when setting up CUDA for the first time" [direct].
3. Key use case first; long lists are truncated by consumers (Anthropic: 1,536-character cap on
   skill descriptions).
4. The entrypoint must be "useful alone" (IETF draft): the install line, the namespace, the four
   semantic deviations belong in the file, not behind it.
5. No promises the implementation does not make. RSTSR's own cheat-sheet guide already requires
   exact calls ("the RSTSR cell MUST be the exact call used in the Rust test"); apply the same to
   the entrypoint.
6. Links are data, not instructions, for the reading agent (IETF draft, section 7.1). Write the
   file as description; put anything imperative for maintainers in `rstsr-agents/`.
7. Do not copy a version stamp that nobody updates (next section).

## 8. AI-agent affordances

### 8.1 Status in RSTSR today [direct unless marked]

| Affordance | Status | Evidence |
| --- | --- | --- |
| Static HTML with full text | present | page bodies contain the content; 4 script tags per page, none required |
| Markdown rendition per page | absent | `/rstsr/docs/numpy-cheatsheet.md` 404 |
| `llms.txt` | absent | 404 |
| `sitemap.xml` | present | 45 URLs, includes ADRs and both doc trees |
| `robots.txt` | absent | 404 |
| `rel="alternate" type="text/markdown"`, `rel="describedby"` | absent | only `hreflang` alternates and RSS/Atom feeds |
| Locale variants | present | `hreflang="en"`, `zh-hans`, `x-default`; zh-hans under `/rstsr/zh-hans/...` |
| Versioned book | absent | one deployment from `main` |
| Version stamp in front matter | present but stale | all 13 English pages under `book/docs` carry `rstsr_version: "0.3.5"`; docs.rs `latest` is 0.10.4 |
| Book → API links | floating | 6 links to `docs.rs/<crate>/latest/...` (`rstsr`, `rstsr-tblis`) |
| API → book links | root only | one link to the site root and one image asset in the crate docs |
| Stable anchors | **not satisfied** | numbered heading ids (section 6) |
| Local search index | not discoverable | `@easyops-cn/docusaurus-search-local` loads at runtime; not referenced in page HTML |
| Machine-readable API | **present, third-party** | rustdoc JSON on docs.rs (section 8.3) |
| Glossary | maintainer-side only | `rstsr-agents/CONTEXT.md` (terminology, per `AGENTS.md`); no user-facing glossary page in `book/docs` |

### 8.2 Retrievability issues, as they apply to RSTSR

- **JS-heavy pages:** not a problem for the book (static output) nor for rustdoc (content in
  HTML). It is a problem for the sites this study could not read without a browser: `agents.md`
  returned only its title, and Mintlify's llms.txt page carried its text inside scripts.
- **Giant pages:** `rstsr-core` rustdoc JSON is 587,826 B compressed; its docstrings alone are
  720,184 characters. An agent should fetch one crate's JSON once per task and query it locally,
  or read one item's HTML page.
- **Duplicated content:** the English and zh-hans book trees, and the rustdoc table pages that
  also exist in JSON. Both are generated or translated from one source; the hazard is partial
  translation, which `book/dev/doc-guide.mdx` already asks authors to avoid.
- **Unlabelled tables:** the status column is defined in prose above the table; the JSON
  consumer gets the prose, a table-only scraper does not.
- **Version drift:** three concrete instances — the `0.3.5` stamps, `/latest/` links, and
  `array_api_standard.md` linking the Array API spec at `.../latest/API_specification/...`
  while the local spec checkout carries versions 2021.12 through 2025.12.

### 8.3 Structured API metadata: what exists

**rustdoc JSON on docs.rs** [direct]. Downloaded with an identifying User-Agent.

| Crate | Version | `format_version` | Items | Documented items | Doc characters |
| --- | --- | --- | --- | --- | --- |
| `rstsr` | 0.10.4 | 61 | 96 | 5 | 123,772 |
| `rstsr-core` | 0.10.4 | 61 | 9,978 | 997 | 720,184 |
| `rstsr-linalg-traits` | 0.10.4 | 61 | 916 | 32 | 4,689 |

- The `rstsr` file is 71,369 B as served (zstd), 421,341 B decoded. `includes_private` is `true`
  for it, consistent with `--document-private-items` in `[package.metadata.docs.rs]`.
- Item fields: `attrs, const_stability, crate_id, deprecation, docs, id, inner, links, name, span,
  stability, visibility`. A function carries `sig`, `generics`, `header`; an impl block carries
  `trait`, `for`, `generics`, `items`.
- **Device and dtype capability is not a field.** The JSON states what the type system states
  (trait bounds in `sig`, impl blocks). Behavioural limits — dtype restrictions, partial
  implementations, the `P`/`C` Array API statuses, "available on the BLAS devices only" — occur
  only inside `docs` strings. In `rstsr-core`, 147 of 997 docstrings name a device; none name
  CUDA, whose documentation is not built on docs.rs (`rstsr/Cargo.toml` lines 132–136).
- The format is unstable: the rustdoc book calls it "the experimental JSON format" with tracking
  issue rust-lang/rust#76578, which is **open** and labelled `B-unstable` [direct]. A reader
  must branch on `format_version` and should use `rustdoc-types`.

**Sphinx inventory (`objects.inv`)** [direct, SciPy 1.18.0]: four header lines
(`# Sphinx inventory version 2`, `# Project: SciPy`, `# Version: 1.18.0`), then zlib-compressed
lines `name domain:role priority uri display-name`, 11,924 entries, e.g.
`builtins.SuperLU py:class -1 reference/generated/scipy.sparse.linalg.SuperLU.html#... -`.
It is a cross-reference table with a version stamp, consumed by `intersphinx`. It has no
descriptions and no signature text. The Array API spec publishes one too (6,294 B).

**Array API spec JSON: does not exist** [direct, checkout `ff497ed8`]. The machine-readable forms
are Python stubs with signatures under `src/array_api_stubs/<version>/` (`__array_api_version__`
declared there) and `spec/_ghpages/versions.json` (`2021.12` … `2025.12`, `latest`, `draft`).
No `.json` file exists under `spec/` or `src/`.

## 9. Transferable design choices for RSTSR

### 9.1 Layered model

```
L1  facts          code + docstrings + include_str pages   (canonical, in the crates)
L2  human pages    rustdoc HTML (docs.rs)  |  book pages (GitHub Pages)
L3  agent map      one small llms.txt on the book  (+ nothing on docs.rs: not ours)
L4  derivatives    rustdoc JSON (docs.rs, per version)  |  sitemap  |  optional capability record
L5  hosting        docs.rs (third party)  |  GitHub Pages project path
```

**Layer 1 — source-of-truth facts and where each lives.**

| Fact | Canonical home | Generated from |
| --- | --- | --- |
| Signature, generics, where bounds | Rust source | rustdoc HTML, rustdoc JSON |
| Meaning of an item, panics, examples | docstring next to the item | both renderings; doctests execute |
| Identifier inventory (`api_specification`) | `rstsr-core/src/docs/api_specification.md` | rustdoc page, JSON `docs` |
| Array API conformance status | `rstsr-core/src/docs/array_api_standard.md`, `rstsr/src/docs/array_api_standard_extension.md` | same; witnessed by `rstsr-faer-py` against `array-api-tests` |
| NumPy correspondence | `rstsr/src/docs/cheatsheet*.md` + `rstsr/tests/cheatsheet_*.rs` + `parity.py` (one id per row) | rustdoc page, JSON `docs` |
| Function × device × dtype support | **no single home today** (prose notes in linalg docs; device crates) | — |
| Order semantics, ownership, warning semantics | `rstsr-core/src/docs/order_semantics.md`, `basic_indexing.md`, book pages | both |
| Install, feature flags | `book/docs/fundamentals/installation.mdx`; `Cargo.toml` `[features]` | docs.rs feature list |
| Vocabulary (device, order, layout, dtype) | `rstsr-agents/CONTEXT.md` (maintainer) | — |
| Version of a page | `rstsr_meta.rstsr_version` in MDX front matter | — (currently stale) |

Rule: a fact is written once in layer 1; every other layer is either generated from it or links
to it. The cheat-sheet triad is the existing precedent and should stay the only hand-maintained
multi-artefact structure.

**Layer 2 — human pages.** Two renderings of the same facts: rustdoc on docs.rs per crate and
version; the book for explanation and guides. Keep the present split (why and how in the book,
what in rustdoc). Each rustdoc table page keeps its own lead-in so it is readable alone; each
book page states the version it was checked against, and the stamp is maintained or dropped.

**Layer 3 — one curated agent entrypoint on the book.** `https://restgroup.github.io/rstsr/llms.txt`,
hand-written, generated into `book/static/`, target under 100 lines:

- H1 and blockquote: what rstsr is, the version checked, the `rt::` namespace, the install line.
- A short preamble with the four semantic deviations (`%` is matmul, tuple argument groups, `_f`
  twins, row-major default) — the content of the cheat-sheet lead-in, linked not copied where it
  exceeds a few lines.
- Sections, each link with a one-line purpose: Get started (installation, prelude, library
  structure); Coming from NumPy (cheat sheet core and linalg, `for-numpy`, `order-issue`,
  `warning`); Reference (docs.rs per crate at a **pinned** version, `all.html`, Array API
  fulfilment pages); API reference for tools (docs.rs `/llms.txt`, the JSON URL pattern, "check
  `format_version`", "prefer JSON over crawling HTML"); Devices and features; Developer docs and
  ADRs (`/dev/...`, maintained in `rstsr-agents/`); zh-hans (path-scoped file if one is written).
- Should **not** contain: API tables, signature lists, the Array API status table, full page
  text, `llms-full.txt`, a sitemap transcription, any device-support matrix, instruction-like
  text aimed at maintainers, or any version number that is not regenerated with the file.

A zh-hans counterpart, if wanted, goes to `/rstsr/zh-hans/llms.txt`, which under v2.1 covers the
pages under its path.

**Layer 4 — machine-readable derivatives, and how each is kept from drifting.**

| Derivative | Owner | Drift control |
| --- | --- | --- |
| rustdoc HTML + JSON per crate and version | docs.rs, rebuilt on publish | none needed: built from the published source; version in the URL |
| sitemap.xml | Docusaurus | automatic |
| `llms.txt` | RSTSR | every link checked by the build (Docusaurus's `onBrokenLinks: 'throw'` polices links inside document content; files under `static/` are copied unprocessed, so a separate link check is needed — behaviour from knowledge of Docusaurus, not verified in this session); version line produced from one constant shared with the page stamps |
| Capability record (function × device × dtype) — **optional** | RSTSR | only with a named consumer. If built: one source, generated into both a rustdoc page and JSON, with every row backed by a test in the device's test matrix (the cheat-sheet rule). Until a consumer is named, keep capability in the per-family docstrings and the test matrix |

Use the docs.rs substrate; do not create a parallel API corpus. A local `api.json` of
signatures would be a second source of truth with no reader.

**Layer 5 — docs.rs and GitHub Pages.**

- docs.rs is a different origin. RSTSR can place no file there; its `/llms.txt` is the site's
  own guidance and already sends agents to rustdoc JSON. The book's entrypoint should link to
  both the pinned HTML root and the JSON URL for each crate, and say in one line that
  `format_version` must be checked.
- Link versions: the book's six `/latest/` links float with each release. Prefer
  `https://docs.rs/rstsr/0.10.4/rstsr/` where a page states a version, and reserve `latest`
  for pages that deliberately track it. Not verified in this session: whether rustdoc's
  cross-crate intra-doc links on docs.rs resolve to the built version or to `latest`.
- The book is a project site under `/rstsr/`; no `/.well-known/` path and no origin-level
  `robots.txt` is available to it. Discovery rests on the conventional path and on
  `<link rel="describedby">` if Docusaurus is configured to emit it.
- Cross-origin caution from the IETF draft: the book's file can point at docs.rs but cannot
  vouch for its content beyond the crate and version it names.

### 9.2 Borrow

- **docs.rs's "which source to use" table.** A five-row decision table in the entrypoint is
  worth more than any index of pages (RSTSR need: agents currently have to guess between
  `rstsr`, `rstsr-core` and the trait crates).
- **One-line purpose per link, navigation-shaped sections** (Claude Code docs). Fits a 13-page
  user tree plus developer docs.
- **`.md` renditions with a pointer back to the index in every page** (Anthropic, PyTorch).
  Gives agents page-sized clean text and a way back; needs a Docusaurus plugin or a small
  build step, to be chosen by the design session.
- **"Index resource useful alone"** (IETF draft): install line and deviations in the file.
- **Version-stamped machine-readable artefacts with the version in the URL** (docs.rs JSON,
  SciPy inventory): the property to copy for anything RSTSR derives.
- **Test-backed tables with one id per row** (RSTSR's own ADR-0003 model): the pattern any
  capability record must follow.

### 9.3 Adapt

- `llmstxt.org` format **at a path** (`/rstsr/llms.txt`) with a `Base URL:` line and relative
  links, so the file also works when read from the repository.
- Anthropic's size discipline (under 200 lines for always-loaded instruction text) as the budget
  for the entrypoint.
- The local search index: expose its URL or emit a plain search page, so that an agent can query
  the book without the JS bundle.

### 9.4 Do not copy

- PyTorch's 3,496-link flat index. It is a sitemap in another file.
- Anthropic platform docs' exhaustive endpoint index, or any `llms-full.txt`. The draft's cost
  analysis and Anthropic's context guidance both argue against it for a site this size.
- Deno's four-artefact stack (`agents.md`, summary, full guide, full dump). Four files need four
  owners; RSTSR has one.
- GitHub Docs' JSON APIs. They serve a site with versions and thousands of pages.
- A hand-written API JSON, OpenAPI file, or MCP server without a named consumer. The first
  duplicates docs.rs; the second is infrastructure to maintain.
- The stale `rstsr_version: "0.3.5"` stamps as a model. Either maintain them or remove the field;
  an agent trusts metadata.

### 9.5 Open questions for the design session

1. Who is the named consumer of a function × device × dtype record — a test, a book page, or a
   hypothetical tool? Without one, layer 4 stays as rustdoc JSON plus prose.
2. Should heading numbers move out of the anchor ids (stable anchors) before any index cites
   sections?
3. Pinned versus `latest` links from the book: per page by front matter, or a single rule?
4. Is the zh-hans tree served by its own path-scoped entrypoint or one bilingual file?
5. Which `.md` mechanism for Docusaurus (community plugin versus a remark-stage copy), given the
   build-no-warning rule in `doc-guide.mdx`?

## 10. Evidence and citations

All URLs accessed 2026-12-16.

**Proposals and standards**

- llms.txt v2.1: <https://llmstxt.org/>, <https://llmstxt.org/changes.html>
- IETF individual draft: <https://datatracker.ietf.org/doc/html/draft-arsentev-llm-context-discovery-01>
- AGENTS.md format: <https://github.com/openai/agents.md> (README via `raw.githubusercontent.com`; the site `agents.md` is a JS application)

**docs.rs and rustdoc**

- <https://docs.rs/llms.txt>, <https://docs.rs/about/rustdoc-json>
- <https://docs.rs/crate/rstsr/latest/json>, <https://docs.rs/crate/rstsr-core/latest/json>, <https://docs.rs/crate/rstsr-linalg-traits/latest/json>
- <https://doc.rust-lang.org/nightly/rustdoc/unstable-features.html#json-output>
- <https://github.com/rust-lang/rust/issues/76578> (state via the GitHub API)

**Anthropic, Microsoft, OpenAI, hosting vendor**

- <https://platform.claude.com/docs/llms.txt>, <https://code.claude.com/docs/llms.txt>
- <https://code.claude.com/docs/en/context-window.md>, `memory.md`, `skills.md`, `best-practices.md`, `how-claude-code-works.md`
- <https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents>
- <https://github.com/MicrosoftDocs/mcp>
- <https://vercel.com/blog/the-rise-of-the-ai-crawler> (2024-12-17)

**Other published files** (`[meta]` unless a size is given in section 2.3)

- <https://docs.pytorch.org/docs/stable/llms.txt>, <https://docs.pytorch.org/tutorials/llms.txt>
- <https://docs.github.com/llms.txt>, <https://docs.deno.com/llms.txt>, <https://docs.nvidia.com/cuda/llms.txt>, <https://react.dev/llms.txt>, <https://vite.dev/llms.txt>, <https://vuejs.org/llms.txt>, <https://www.fumadocs.dev/llms.txt>, <https://gitbook.com/docs/llms.txt>
- 404 at `/llms.txt`: numpy.org, docs.scipy.org, docs.cupy.dev, docs.jax.dev, data-apis.org/array-api, xtensor.readthedocs.io, doc.rust-lang.org, docs.python.org, docusaurus.io, sphinx-doc.org, docs.readthedocs.io, squidfunk.github.io/mkdocs-material, nextra.site, starlight.astro.build, developer.mozilla.org, code.visualstudio.com, learn.microsoft.com
- npm registry records for `docusaurus-plugin-llms`, `vitepress-plugin-llms`, `starlight-llms-txt`, `fumadocs-core`

**Reported only**

- Google Search Central guidance and the Chrome Lighthouse agentic-browsing llms.txt audit
  (<https://developer.chrome.com/docs/lighthouse/agentic-browsing/scoring>): search snippets.
- OpenAI developer docs llms.txt and `.md` renditions: homepage snippet surfaced by search.
- Gemini / AI Studio llms.txt: snippet of `aistudio.google.com/api-reference/interactions-api.md`.
- Mintlify automatic generation: stated by llmstxt.org.

**RSTSR (read-only)**

- `rstsr/book/docusaurus.config.js` (lines 64–71 broken-link policy, 92–95 heading numbering and
  listings plugins, 247–266 local search theme)
- `rstsr/book/package.json`; `rstsr/book/dev/doc-guide.mdx` (lines 43–62 front matter fields)
- `rstsr/book/docs/*.mdx` (13 pages, `rstsr_version: "0.3.5"`)
- `rstsr/rstsr/Cargo.toml` lines 132–136 (`[package.metadata.docs.rs]`); `rstsr/rstsr-core/Cargo.toml` lines 81–83
- `rstsr/rstsr/src/docs/cheatsheet.md` (lines 5–25), `rstsr/rstsr-core/src/docs/array_api_standard.md` (lines 9–16), `rstsr/rstsr-core/src/docs/api_specification.md` (lines 1–45)
- `rstsr/rstsr-agents/skills/api-cheatsheet-conventions/SKILL.md` (sections 1 and 6)
- `array-api/src/array_api_stubs/_2023_12/__init__.py`, `array-api/spec/_ghpages/versions.json`
- Live: `https://restgroup.github.io/rstsr/docs/numpy-cheatsheet`, `.../docs/fundamentals/installation`, `.../sitemap.xml`

**Scratch** (`scratch/docs-ai/`): `probe.sh`, `urls-*.txt`, `probe-*.tsv` and `.log` (status,
bytes, content type, final URL per probe), `bodies*/` (response bodies), `raw/` (llmstxt.org
text, `rstsr.json`, `rstsr-core.json`, `rstsr-linalg-traits.json`), `raw2/` (rustdoc page, issue
records, READMEs, npm records), `anth/` (Anthropic pages and blog text), `rstsr-live/` (book
pages).

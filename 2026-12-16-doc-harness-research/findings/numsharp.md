# NumSharp documentation — findings

**Agent:** `numsharp-docs-retry`. **Date examined:** 2026-12-16 (Asia/Shanghai).
**Scope:** NumSharp only. Evidence is primary: the repository at the recorded commit, its DocFX
configuration, its Markdown/XML sources, its generator scripts, and the published GitHub Pages site.

> **Access note and citation convention.** The read-only clone `~/Git-Others/NumSharp` was still
> completing its shallow clone when this study ran (only `.git` plus `shallow.lock` existed; no working
> tree). I therefore fetched every file at the exact commit below through the GitHub contents API and
> jsDelivr, and mirrored it under `scratch/numsharp-docs/repo/` in this task directory. Inline citations
> of the form `path:line` refer to that mirrored repository root, also addressable upstream as
> `https://github.com/SciSharp/NumSharp/blob/686d0e6da0feb6e5c47d588a3c8d3910129cd372/<path>`.
> Published pages were captured under `scratch/numsharp-docs/site/`. The live site does not stamp a
> build commit; it is deployed from `master` by CI, and its `llms.txt` includes the `microgpt` page
> first added in the commit below, so it reflects at least that commit. This is an inference, not a
> verified build SHA.

---

## 1. Snapshot

| Item | Value |
|---|---|
| Project | NumSharp, repository `SciSharp/NumSharp` (Apache-2.0), default branch `master` |
| Version | `VersionPrefix` **0.81.0** (`Directory.Build.props:123`); latest published NuGet version **0.81.0** (nuget.org flat-container query, 2026-12-16) |
| Commit examined | **`686d0e6da0feb6e5c47d588a3c8d3910129cd372`**, 2026-12-16T08:13:39Z (GitHub API `commits/master`; pushed 2026-12-16T08:22:31Z) |
| NumPy compatibility target | NumPy **2.x**, differential-test oracle pinned to **2.5.4** (`numpy-version.txt`; `docs/website-src/docs/compliance.md:1-7`; `AGENTS.md` mirrors the pin) |
| Official docs URL | <https://scisharp.github.io/NumSharp/> (inspected 2026-12-16); API root <https://scisharp.github.io/NumSharp/api/>; AI files at `/llms.txt`, `/llms-full.txt`, `/robots.txt` |
| Doc build system | **DocFX**. `docfx docs/website-src/docfx.json` (`.github/workflows/docs.yml:189-192`). Metadata is extracted from `src/NumSharp.Core/NumSharp.Core.csproj` (`docfx.json:1-22`), pages are Markdown, template is `default` + `modern` + custom `templates/numsharp`, search enabled, GitHub Pages deploy |
| Source of truth | Hand-written Markdown under `docs/website-src/`; XML doc comments in `src/NumSharp.Core/**/*.cs`; hand-written API landing/index `docs/website-src/api/index.md` and one namespace overwrite `api/overwrites/NumSharp.md`; CI-generated capability data from an orphan `data` branch (`refs/data`, not committed on `master`) |
| Generated vs hand-written | **Generated:** API member pages (`docs/website-src/api/` metadata output is gitignored; `api/.gitignore`), coverage/tests-oracle/benchmark dashboards and their JSON/CSV artefacts, `benchmark-matrix.md` and `benchmark-iterator.md` (written at docs-build time, `docs.yml:165-175`), `llms.txt` and `llms-full.txt` (post-build, `docs.yml:194-198`). **Hand-written:** 44 guide/reference Markdown pages (~1.62 MB) under `docs/website-src/docs/`, `docs/website-src/index.md` (HTML landing page), `api/index.md`, `api/overwrites/NumSharp.md` |
| Docs site scale | 60 navigation `href` entries in `docs/website-src/docs/toc.yml`; 532 UIDs in generated `api/toc.yml` (251 classes, 128 structs, 91 delegates, 31 enums, 18 interfaces, 14 namespaces); one class page, `api/NumSharp.NDArray.html`, is 401,550 bytes with 178 member headings and 186 C# code blocks |
| Positioning | "NumPy for .NET"; "Write NumPy in C#"; "native .NET array library with a NumPy-shaped API"; compatibility target NumPy 2.x, "When NumSharp behavior and NumPy behavior differ, NumPy is treated as the source of truth" (`README.md:29-30`) |

There is a real, curated user-guide site plus a generated API reference; the repository is **not**
README/wiki-only. GitHub reports the wiki feature enabled, but the wiki was not examined and the
documented site is the substantive one. The README remains a marketing/summary entry point with links
into the site (`README.md:1-210`).

**Evidence-access caveats.** (a) The `np` API-page anomaly described in §2 was observed on the live
site; its cause (DocFX metadata/partial-class handling vs. a stale API artefact) could not be
established. (b) Coverage dashboards load their generated data client-side, so the exact snapshot
revision they display was not present in the static HTML captured (the page says availability and the
snapshot revision are shown at the top, but that content is JS-injected). (c) `docs/website-src/api/toc.yml`
and generated `api/*.yml` are not in the repository (they exist only where DocFX runs), so the count of
API UIDs comes from the published site's JSON, not from source.

---

## 2. Information architecture

### 2.1 Top-level navigation

The site navigation (from the published site and `docs/website-src/docs/toc.yml`) is:

1. **Home** (custom landing page; `index.md` front matter `_layout: landing`, title "NumSharp, NumPy for .NET", description at `index.md:1-5`).
2. **The absolute basics for beginners** (`absolute-basics.md`).
3. **Quickstart** (`quickstart.md`).
4. **NDArray** (`NDArray.md`) — the central type tour.
5. **Fundamentals and usage** — array creation, indexing, getting & setting values, I/O,
   data types, broadcasting, buffering & memory, copies and views, strings/bytes/chararrays
   (with five anchor sub-items), structured arrays, ufunc basics, iterating & enumerating, exceptions.
6. **Advanced usage** — extending NumSharp, native code & backends, Python Array API Standard,
   NDIter, IL generation, NumSharp.Build compiler, under-the-hood internals.
7. **Interoperability** — Python & numpy (pythonnet), PyTorch, pandas, any library via
   `np.frombuffer`, Numpy.NET, OpenBLAS, ONNX Runtime, ML.NET, System.Numerics.Tensors,
   TorchSharp, System.Drawing (bitmap).
8. **Examples** — "microgpt.py and microgpt.cs".
9. **NumPy API Coverage & Support** — dashboard.
10. **Unit Tests & Oracle** — dashboard plus generated summary.
11. **Benchmarks** — dashboard plus raw reports (snapshot manifest, unified benchmark report,
    API-coverage ledger, cast/fusion/layout/NDIter/operand/OpenBLAS matrices).
12. **API reference** — a separate navigation entry to `api/index.md` (hand-written landing)
    plus generated per-type DocFX pages; the site also links "Source on GitHub" and "Package on NuGet".

This maps closely to a NumPy-user-guide shape (beginner tutorial → fundamentals → advanced →
interoperability → reference → evidence dashboards). There is **no "explanation" category** as a
separate top-level item; explanatory material is distributed into page intros and the "Under the
hood" page.

### 2.2 API reference structure

- `docs/website-src/api/index.md` is hand-written: "This API reference is organized by functionality,
  matching NumPy's documentation structure" (`api/index.md:7`). It has a **Core Types** table with
  `<xref>` targets (e.g. `@NumSharp.NDArray`, `api/index.md:11-25`) and then several
  "Function | Description" tables grouped by NumPy-like categories (creation, stacking, math,
  reductions, I/O, ...). Function rows are plain `np.xxx` code strings, not links (`api/index.md:45-...`).
- Generated pages are per **type**, in `memberLayout: samePage`, `namespaceLayout: flattened`
  (`docfx.json:16-17`), e.g. `api/NumSharp.NDArray.html`, `api/NumSharp.Shape.html`,
  `api/NumSharp.DType.html`. A generated table of contents with 532 type UIDs is emitted.
- One hand-written namespace overwrite supplies the `NumSharp` namespace summary/remarks and an
  example (`api/overwrites/NumSharp.md`), using `<xref href="...">` links; the DocFX overwrite
  directory is excluded from Markdown content and applied as overwrites (`docfx.json:29,48-50`).
- **Observed gap / uncertainty:** the generated `api/NumSharp.np.html` page (the `np` static facade
  that both the README and every guide use) contains only one field (`public static readonly DType
  @bool`) and no Methods section, even though `np.sum` and hundreds of other functions are public
  static members of the same partial class in source (e.g. `src/NumSharp.Core/Math/np.sum.cs:21`)
  and `np.cs` declares many fields (`src/NumSharp.Core/APIs/np.cs:41-100`). The generated
  `api/toc.yml` lists only the `np` type and its nested types, with no function entries. Thus the
  **function-level API documentation is effectively not reachable through the generated reference**;
  readers find function names only in the hand-written `api/index.md` tables. Cause not verified;
  either way this is a serious generated-reference hole. (Site files:
  `scratch/numsharp-docs/site/api_NumSharp.np.html`, `api-toc.yml`.)
- The generated NDArray page is exhaustive and noisy: 178 member headings including Python dunder
  names (`__getitem__`, `__setitem__`, `__array_finalize__`, ...), utility accessors (`GetInt32`,
  `GetUInt64`, `FetchIndices`, `_collapse`, ...), operators and fields. I could find no per-member
  pages; everything is one 400 KB class page. API filtering exists as an unused template
  (`docs/website-src/filterConfig.yml` says "To enable: add `filter`: ...", but `docfx.json` has no
  `filter` key and the file is excluded from content).
- **Versioning/search:** no version selector, versioned pages, or release-specific docs were found.
  The site is `master`-only. DocFX search is enabled (`_enableSearch: true`, `docfx.json:86`), the
  sitemap is configured (`docfx.json:96-100`, referenced by `robots.txt`), and a search-index
  post-processor is enabled (`docfx.json:103`). The generated search index is at site root
  (`index.json`; retrieval was partial under the flaky network here).

### 2.3 Generated vs. hand-written, and drift controls

| Layer | Owner | Build-time treatment |
|---|---|---|
| Beginner/fundamental/advanced/interop guides | Humans (Markdown) | DocFX content; code examples are tied to tests (see §4.4) |
| API member pages | DocFX metadata from XML comments | Generated each docs build; not committed |
| API index and namespace overwrite | Humans (`api/index.md`, `api/overwrites/NumSharp.md`) | Committed Markdown |
| Coverage / tests-oracle / benchmarks | CI scripts (`coverage/generate_coverage.py`, `test/inventory/generate_test_inventory.py`, benchmark scripts) → orphan `data` branch snapshots | Fetched fresh at docs build and mounted under `refs/data`; `docfx.json:24-46` consumes Markdown + JSON/CSV; `docs.yml:156` fetches the `data` branch |
| Benchmark matrices | CI writes `benchmark-matrix.md` / `benchmark-iterator.md` with "do not edit by hand" markers | `docs.yml:165-175` |
| `llms.txt` / `llms-full.txt` | Shell script post-build | `docs.yml:194-198`; source `docs/website-src/scripts/generate-llms-txt.sh` |

CI also enforces the data contracts (`docs.yml:35-38`: unit tests for inventory/dashboard scope,
`coverage/test_dashboard.cjs`; and a documentation-link audit). This means the dashboards' scope
definitions are tested, not just prose. There is no docs-warning-as-error gate in `docs.yml`
beyond DocFX's own exit status; the "no warning" check mentioned in NumPy's CI is not present here
for NumSharp docs.

---

## 3. Audience path and conceptual load

**The stated "first hour" path.** The landing page offers two buttons, "Start with the basics" and
"Quickstart", after a one-line install (`docs/website-src/index.md:15-25`), and the home page's
editor shows the same program in Python and C# side by side, run to identical output ("Same names,
same slicing, same output", `index.md:26-50`; generated by `tools/gen_home_examples.py`, with
begin/end markers in `index.md`). The README independently links "Click here to see code Getting
Started" to the NDArray page (`README.md:57`) and the nav order makes the intended sequence
absolute-basics → quickstart → NDArray → fundamentals.

**Audience sequencing (as implemented).**

- **Absolute beginner page** is written for a NumPy reader or a C# programmer new to NumPy:
  "If you know NumPy, this reads almost identically; if you don't, this page builds the mental
  model from scratch" (`, you page` `absolute-basics.md:3`); "This is the on-ramp. Each topic here
  has a deeper companion in Fundamentals and usage" (`absolute-basics.md:5`). It opens, before any
  code, with the largest C#/NumPy surface difference: slice strings (`absolute-basics.md:7`).
- **Quickstart** explicitly assumes C# competence: "A fast overview of NDArray for people who
  already program in C#"; "the NumSharp counterpart of NumPy's quickstart"; it defers the gentler
  page to beginners (`quickstart.md:3`). It states two syntax facts up front (`quickstart.md:5-8`)
  and gives a whole section to C# in-place compound-assignment semantics (`quickstart.md:163-193`).
- **NDArray** is the type-level conceptual page: anatomy (Storage/Shape/TensorEngine), creation,
  wrapping buffers, views vs copies, "the most important rule", core properties, indexing, operators,
  dtype conversion, scalars (0-d arrays), element read/write, iteration, common patterns, generic
  `NDArray<T>`, persistence, memory layout, "When Two Arrays Are 'The Same'", troubleshooting
  (`NDArray.md` headings at lines 7, 230, 520, 610, 624-648). This is the core page for the
  NumPy→.NET model shift.
- **Fundamentals** deepens one concept per page (creation, indexing, setting, I/O, dtypes,
  broadcasting, unmanaged memory/buffering, copies & views, strings, structured arrays, ufuncs,
  iteration, exceptions). **Advanced** is clearly deferred: extending, native backends, Array API
  Standard, NDIter, IL generation, NumSharp.Build, internals. **Interop** is a separate full
  section; **dashboards** and raw benchmark reports are evidence, not tutorial.
- **README-first readers** see capability claims (96% of NumPy 2.5.4's catalog, 538 of 559 APIs;
  `README.md:92`), performance dashboards, and "Related Projects" positioning NumSharp against
  Numpy.NET: NumSharp is a native .NET implementation; Numpy.NET bridges into Python
  (`README.md:198-201`). This is the main "how is this different from calling NumPy?" answer in
  prose.

**Conceptual load.** NumSharp deliberately teaches a **NumPy-shaped mental model** first (axes,
shape, dtype, views, broadcasting) and then layers the .NET-specific concepts:
`NPTypeCode`/`DType` descriptors, unmanaged storage and ownership, `NDArray<T>` generics, the
static `np` facade, IL generation, and interop memory sharing. The load is fronted in a single
"one thing to know up front" callout and is then distributed; it is not hidden. The presence of a
"Troubleshooting" section on NDArray and "Common Patterns" pages lowers the first-hour failure
cost. The notable gap is that the generated reference does not surface the function-level API (§2.2),
so a reader who jumps from a guide's `np.sum` call to the API reference lands on a nearly empty
`np` class page.

---

## 4. Docstring / page anatomy

### 4.1 The declared docstring policy (contributor source)

`CONTRIBUTING.md` is the only explicit documentation standard I found. It says, in
"Documentation Standards" (`CONTRIBUTING.md:466`):

- XML documentation example covering `<summary>`, `<param>` for every parameter, `<returns>`,
  `<exception>` per exception, and `<remarks>` with the NumPy reference URL (`CONTRIBUTING.md:468-492`).
- "The signature is NumPy's, parameter for parameter (`numpy.sum(a, axis=None, dtype=None,
  out=None, keepdims=<no value>, initial=<no value>, where=<no value>)`), and every parameter, the
  result and every exception get their tag." (`CONTRIBUTING.md:491-493`).
- "Always Include NumPy Reference Link": `<remarks>https://numpy.org/doc/stable/reference/generated/numpy.{function}.html</remarks>` (`CONTRIBUTING.md:494-499`).
- A 15-type support table; "All numeric operations must handle these 15 types, or document a type
  as unsupported" (`CONTRIBUTING.md:503-520`).

No separate wording/voice style guide was found (no `STYLE*`, no docs style rule under
`.claude/rules/`); the standards are about API docstring tags and NumPy links, not about prose voice.
The guide prose conventions are therefore implicit (§7).

### 4.2 XML docstring anatomy in source (representative)

`src/NumSharp.Core/Math/np.sum.cs` is a representative modern example:

- `<summary>` states NumPy's whole signature and derives it from `np.add.reduce` (`np.sum.cs:14-22`).
- One `<param>` per NumPy parameter, explaining NumPy semantics **and** the C# spelling/typing
  difference, including defaults and null meanings (`np.sum.cs:25-49`), e.g. `axis` accepts
  `null`, a scalar, or a tuple (`(0, 2)`); `dtype` accepts a C# `Type`, `NPTypeCode`, NumPy dtype
  string, or is `null` for the default; `out` is warnable as "Footgun: this is the FOURTH positional
  parameter ..."; `initial`/`where` describe NumPy's rules and how C# `null`/`true`/`false` map.
- `<returns>` explains when it returns the `out` argument itself, and NumPy's 0-d scalar behavior.
- Many `<exception>` tags name C# exception types and quote the matching NumPy error text
  (`ArgumentNullException`, `TypeError`, `ValueError`, `AxisError`, `IncorrectShapeException`,
  `OverflowError`, `AttributeError`) (`np.sum.cs:52-68`).
- `<remarks>` begins with a NumPy reference URL and then describes the implementation's
  numerical/ordering guarantees (`np.sum.cs:69-...`).

Docstrings are generally **contract documents**: they lead with NumPy's behavior, state every
C# spelling difference, and enumerate exceptions. There is a heavy use of inline `<c>` for NumPy
syntax and `<paramref>`/`<see cref>` for internal links. In this file there is no `<example>`
tag; examples are expected in the guide pages (which are test-linked), not in the XML comment.

### 4.3 Generated API page anatomy

DocFX renders the XML comments on per-type pages. Example from the published NDArray page
(`scratch/numsharp-docs/site/api_NumSharp.NDArray.html`):

- Header: `Class NDArray`, namespace `NumSharp`, assembly `NumSharp.dll`, inheritance and
  "Inherited Members".
- Group headings `Constructors`, `Fields`, `Properties`, `Methods`, `Operators`, then an `h3` per
  member with a C# signature block and the XML summary/parameters/returns (e.g. `astype` includes
  the NumPy signature `a.astype(dtype, order='K', casting='unsafe', subok=True, copy=True)` and
  per-parameter prose; the page has 186 C# code blocks).
- The class page has no tables (the guide's tables are hand-written Markdown), and no per-member
  anchors in the class page TOC beyond the generated member headings.
- The `NumSharp` namespace overwrite adds narrative remarks and a code example using xrefs
  (`api/overwrites/NumSharp.md`), demonstrating that overrides are reserved for narrative, while
  the per-type member docs come from source XML.

**Variation.** The hand-written `api/index.md` is functional-group tables; generated pages are
alphabetical-per-kind member lists; the 44 guide pages have a consistent but hand-shaped anatomy
(title → lead → callout → code → tables → sections → links). The guide pages vary with age:
`intro.md`, an old page, is a conversational question-and-answer walkthrough (e.g. "Ok - in this
sentence we got already some properties", `intro.md:13-20`) using the obsolete `NDStorage` name
(`intro.md:9`), and has typos ("tesor", "independend"). It is **not in the navigation**
(`docs/toc.yml` lists `absolute-basics.md` at line 4 and does not mention `intro.md`), but it is
still published at `/docs/intro.html` and is listed in `llms.txt:39`. This is the clearest stale
artefact.

### 4.4 Executable-example linkage

The absolute-basics guide carries an HTML comment linking every executable section on the page to
the test method that executes and asserts it:

> "Tests: NumSharp.Tests.Documentation.AbsoluteBasicsDocTests - every code example on this page is
> executed and asserted in test/NumSharp.Tests/Documentation/AbsoluteBasicsDocTests.cs. Section →
> method: ..." (`docs/website-src/docs/absolute-basics.md:9-32`).

The mapping is explicit section → test method, with non-code sections marked "no executable code".
This is stronger than a typical doctest claim: it ties the published page to named CI tests and
survives as a machine-greppable comment. (The same comment style is used for other pages; the
mechanism itself is source/test linkage, not rendered content.)

---

## 5. Deviations from NumPy and how they are taught

NumSharp's docs treat "NumPy compatibility" as the organizing promise and then teach **language and
runtime deltas** explicitly, in front-loaded boxes and dedicated sections. The evidence:

**C# syntax/semantics differences**

- Slice syntax: slices are **strings** (`a["1:5:2"]`); "C# has no `a[1:5]` slice syntax ... That's
  the biggest surface difference from NumPy; everything else is close"
  (`absolute-basics.md:7`; `quickstart.md:5`).
- Missing operators: table `NumPy` → `NumSharp` for `**`, `//`, `@`, `abs`, `divmod`
  (`NDArray.md:301-309`); a C# shift-operator table caveat: `2 << arr` is a compile error because
  C# needs the declaring type on the left (`NDArray.md:311-321`).
- Compound assignment: C# synthesizes `a += 1` as `a = a + 1`, so it is not in-place and aliases
  don't see the change; the doc names this "a C# language constraint - not a NumSharp choice"
  (`NDArray.md:323-335`; `quickstart.md:163-191` explains the equivalent slice/`@out:` route).
- No Python protocol/operator spellings: no `**`, `//`, `@`, no `__abs__`/`__divmod__`
  (`NDArray.md:301`); NumSharp exposes Python-like dunder methods in the API (visible on the
  NDArray page) but the guide points readers to function forms.

**Type system**

- `NDArray<T>` generic wrapper with `MakeGeneric<T>()`/`AsGeneric<T>()`/`AsOrMakeGeneric<T>()`
  behavior table ("Allocates?", "On dtype mismatch", "When to use") (`NDArray.md:520-543`);
  `NDArray<string>` is explicitly **not** the text array, and text uses untyped `NDArray` with an
  `S`/`U`/`StringDType` descriptor.
- Dtypes are `DType` **descriptors**, not Python scalar type objects: in NumSharp a C# `double` is
  the scalar; a dtype is a descriptor with `.name`, `.type`, `.itemsize`, and implicit conversion
  from `Type`/`NPTypeCode`/dtype string (`dtypes.md:42-78`; source comment in `np.cs:44-50`).
  `np.bool8` is kept with a docstring that states NumPy 2.0 removed it
  (`src/NumSharp.Core/APIs/np.cs:52-58`), i.e., the difference and its reason are documented.
- NumSharp-specific types: decimal, char; platform-dependent C long/ulong mapping; complex only
  128-bit; no `complex64`, datetime/timedelta, object/structured/void storage; unsupported types
  throw rather than silently approximating (`dtypes.md:213-276`; `compliance.md:566-578`).
- Python `None` is C# `null`; the compliance page spells out that `null` writes NumPy's None
  result in value positions (NaN etc.) and which cases are refused
  (`compliance.md:97-105`).

**Ownership, memory, interop**

- Unmanaged storage is introduced as a design choice borrowed from NumPy with tradeoffs
  (`buffering.md:3,21`); memory ownership gets its own section (`buffering.md:296`), covering
  managed-array pinning, borrowed native pointers, and ownership transfer via the `dispose`
  callback, with a "Rule of Thumb" (`buffering.md:240`) and lifetime rules.
- Views vs copies get their own fundamental page and "most important rule" section
  (`NDArray.md:230-250`; `fundamentals/copies-and-views.md`).
- Interop pages teach what crosses as a view vs. a copy and "who frees the memory" for each bridge
  (README: "what crosses as a view, what crosses as a copy, and who frees the memory",
  `README.md:118-119`), including `np.frombuffer` to/from Python buffers, PyTorch, ONNX, OpenBLAS,
  ML.NET, etc. The Numpy.NET distinction (native vs. embedding CPython) is explicit
  (`README.md:198-201`).
- Capacity boundaries are stated as gaps, not promised: no GPU device or DLPack import
  (`compliance.md:568-571`); no Native AOT support and the NDW021 warning with the workaround
  (`absolute-basics.md:57-63`); NumSharp.Build is an optional package for pooled/released buffers
  (`numsharp-build-compiler` page).

**Compatibility mechanics**

- The compliance page separates three questions that "used to be conflated": (1) API present,
  (2) behavior matches, (3) needs an optional backend (`compliance.md:9-17`), and says
  "NumSharp is not claiming that every NumPy API is implemented or that the existence of a method
  proves exact behavior" (`compliance.md:8-9`). It names "Known Gaps" and tells readers to use the
  coverage and test dashboards rather than infer support (`compliance.md:566-583`).
- Behavior differences are tagged in the test suite with `[Misaligned]` — "a documented NumSharp
  vs NumPy behavioral difference", which runs and passes (`.claude/CLAUDE.md:249-254`). This is the
  project's ledger for accepted divergence, though the public docs do not expose a consolidated
  Misaligned list page (a gap a reader would notice only by searching tests).
- NumPy behavioral parity is made concrete: NEP 50 type-promotion section with a NumPy 1.x example
  and C# code; `.npy`/`.npz` output "byte for byte identical" to `np.save`; OpenBLAS optional for
  linalg; FFT; execution engine/SIMD (`compliance.md` headings at 34, 180, 454, 495, 529, 552).
- Enhanced/extension API is distinguished: `np.evaluate` fused expressions is presented as a
  NumSharp addition on top of NumPy semantics (`README.md:104-106`; `il-generation`/`NDIter`
  pages). `np.ndarray.device` returns `"cpu"` and `to_device` accepts only CPU
  (`compliance.md:87-96`), which telegraphs the no-GPU boundary.

**How the teaching works.** The pattern is consistently:

1. State the NumPy behavior as the reference.
2. Give the C# spelling in the same code call, often in a comment (`// C# has no ...`).
3. If the difference is a language/runtime constraint, name it as such.
4. If a capability is absent, put it in "Known Gaps"/"NumPy Types NumSharp Doesn't Support".
5. Point to the API page or a dedicated guide for detail.

This is a strong model to adapt for RSTSR's row-major, static-dtype, device-trait differences.

---

## 6. Tables and context

**Where tables are used.** Numeric/compatibility tables are pervasive across audience levels:

- Attribute definitions (`quickstart.md:17`: `Attribute | Meaning`).
- NumPy→NumSharp operator mappings (`NDArray.md:301-309`: `NumPy | NumSharp`), plus broadcast
  operand tables (headings at `NDArray.md:257,271,282,295`).
- Generic-wrapper choice table (`NDArray.md:535`: `Method | Allocates? | On dtype mismatch | When to use`).
- Dtype support table (`dtypes.md:13`: `NPTypeCode | C# Type | NumPy Equivalent | Bytes | Kind | SIMD`)
  and unsupported-dtype sections.
- Compliance mappings: `NumPy 2.x API | NumSharp mapping` (`compliance.md:76-88`), plus
  type-promotion, layout, and .npy paragraphs.
- Array API standard: `Library | Status` (`array-api-standard.md:35`), function comparison tables
  (`Function | Description | NumSharp`).
- API index function tables (`api/index.md:49` onward).
- README feature/dashboard tables and the raw reports index in nav.

**Context rules (as observed).**

- Tables are introduced by a prose sentence that states the subject and the comparison; headers
  carry the axes of comparison; many rows carry a short cell note, and surrounding prose gives the
  rule behind the table (e.g. why compound assignment is not in-place). There are no formal
  numbered captions in Markdown; the heading immediately before is the context.
- **Best example of context design: the coverage dashboard.** The page defines its scope and every
  term in prose before/around the table: "Dashboard scope ... Availability is available ÷ NumPy
  APIs in that scope; supporting types, constants, modules, and NumSharp-only APIs do not enter
  this percentage." It states that "API presence is not a blanket edge-case, dtype, layout, or
  signature parity claim", defines **oracle-verified** and **NumPy-identical signature**, and
  publishes a legend of difference marks: "**M** a NumPy parameter no overload offers, **X** a
  parameter NumPy does not have, **O** more than one overload, **T** a dtype taken as NPTypeCode /
  Type or picked by a generic type argument, **B** a NumPy-style call that does not compile,
  **L** null refused where NumPy's default is None, **Q** an integer sequence refused where NumPy
  allows one, **N** credited through another name." It also explains excluded denominator rows
  (calls NumPy itself refuses, members of types NumSharp lacks) and notes "A NumPy scalar is a
  read-only 0-d NDArray in NumSharp, so the scalar types' members are credited against NDArray."
  (live page `docs/coverage-support-dashboard.html`, captured text; source data built by
  `coverage/generate_coverage.py`).
- The compliance page's "API coverage and versioned evidence" section explains that the headline
  and expanded views are different inventories and that "available" only means a public C# API
  exists; the oracle-verified state is reported separately (`compliance.md:24-30`).
- The dashboards name a **snapshot revision** and are generated from a CI-published artefact; the
  raw reports are linked in the nav. The test dashboard distinguishes "oracle-verified" from
  "tests exist"; the benchmark page distinguishes "Managed C#" and "OpenBLAS" measurement cells
  (llms.txt descriptions, `benchmarks-dashboard`/`benchmark-matrix` pages).

**Machine-readable companions.** Yes, but not as Markdown tables:

- `refs/data/inventory/latest/coverage.json` + `manifest.json` (copied into the site under
  `docs/data` by `docfx.json:41-44`);
- `refs/data/tests-oracle/latest/tests-oracle-report.json`, `.csv`, and a manifest
  (`docfx.json:37-40`);
- `refs/data/benchmark/latest/benchmark-report*.json` (and Markdown report + per-subsystem
  results) (`docfx.json:30-36`; `docs.yml` raw report nav);
- `data` branch snapshots are published as `<date>_<sha>` plus a refreshed `latest/`
  (`docs.yml:95-115`), so the JSON/CSV are the canonical machine records and the HTML dashboards
  are views over them. Note this means the **website tables are JS/HTML, not Markdown**; plain
  text extraction of `llms-full.txt` or the page HTML will not yield the table rows unless the
  data file is read. The guide Markdown tables do survive text extraction as pipe tables.
- There is a coverage test contract (`coverage/test_dashboard.cjs`, `coverage/test_*.py`) to keep
  scope/legends consistent with the data; a `numpy_documentation_inventory.json` is committed at
  `coverage/`.

**Weaknesses.** No per-row stable anchors in `api/index.md`; the hand function tables are not
linked to generated pages; no machine-readable docstring index (only generated DocFX data); the
dashboards' data is fetched from a separate branch at build time, so the published tables are tied
to an external branch rather than to the code review of the docs change.

---

## 7. Wording and language conventions

**Documented rules.** The only written rules are the XML-doc requirements in `CONTRIBUTING.md`
(§4.1): every parameter/return/exception gets a tag, the signature is NumPy's parameter for
parameter, and the NumPy reference URL is mandatory in `<remarks>`. No guide voice guide exists.

**Observed conventions (guide pages).**

- Direct second person and imperative: "Start with the basics"; "Read the example code"; "You
  rarely touch Storage or TensorEngine directly"; "That's the biggest surface difference from
  NumPy; everything else is close" (`NDArray.md:13-19`, `absolute-basics.md:7,36-46`).
- Short lead-in callouts as bold blockquotes are used for the highest-value deltas, e.g.
  "Two syntax facts up front, because C# lacks two Python operators" (`quickstart.md:5`), "The one
  thing to know up front" (`absolute-basics.md:7`), "Trap:", "Footgun:", "View / copy summary for
  indexing" (collected from the docs source; these are informal but functional).
- Contrastive structure: state NumPy baseline → show C# equivalent → explain what changed.
  Comments inside code carry the NumPy behavior (`// np.power...`) and result annotations use
  `// →`.
- Explicit ownership of facts: "This is a C# language constraint - not a NumSharp choice"
  (`NDArray.md:334-335`); "A NumSharp scalar is a read-only 0-d NDArray" (coverage page);
  "NumSharp does not implement ..." (known gaps pages).
- Confident but scoped claims: "tested against NumPy's own output", "byte-for-byte identical"
  for `.npy`/`.npz`, "96% of NumPy 2.x - 538 of the 559 APIs in NumPy 2.5.4's catalog"
  (`README.md:26,92`). These are testable claims, tied to the dashboard/test pages in the same
  sentence. But there is no "last verified" date in the docs pages; the snapshot date lives on the
  dashboard data.
- Headings are sentence case and often interrogative (`How do you know the shape...`,
  `Why use NumSharp?`), with page H1s sometimes expressive (`NumSharp's ndarray is NDArray!`).
  British/American spelling varies in older pages ("behaviour"/"behavior" — compliance uses
  "behavior").
- Guide-to-guide links are relative Markdown; NumPy references are absolute
  `numpy.org/doc/stable/...`; code identifiers are backticked; C# keywords requiring escape are
  shown `@`-prefixed (`@out:`, `@char`, `@base`), and the docs explain the `np.@char` spelling.
- API docstrings are more formal and repetitive than the guides: they name NumPy's parameter list
  and defaults, use "NumSharp's ..." and "NumPy's ...", and list exact exception types/messages.
  They avoid "we" and first person; they occasionally use warning words ("Footgun", "Trap") in
  parameter descriptions, which is less formal than the guide style.

**Inconsistencies observed.** `intro.md` uses old terminology (`NDStorage`) and casual grammar.
`array-api-standard.md` is older prose with dated statements ("As of 2024", "By 2020") and
analogies ("Think of it like USB"), and it says NumSharp "aims to join" the list — softer than the
current compliance page, which reports implemented Array API names and gaps
(`compliance.md:72-99`). `README.md:140` still says the latest checked-in benchmark compares
against **NumPy 2.4.2**, while the repository pin and compliance page say **2.5.4**
(`numpy-version.txt`; `compliance.md:4`). This is direct evidence of stale/synchronized-by-hand
prose. There is no docs style linter in CI that would catch this.

---

## 8. AI-agent affordances

**Present (user-facing):**

- `robots.txt` explicitly allows AI crawlers by name (GPTBot, ChatGPT-User, ClaudeBot,
  Anthropic-AI, PerplexityBot, Google-Extended, CCBot, ...) and points to the AI files.
- **`llms.txt`** (9.6 KB at access) at the site root: curated "NumSharp" title, blockquote summary
  from the landing `description`, hard-coded Install and Quick Start, a **Documentation** list of
  page titles + auto-extracted first-paragraph descriptions, an **API Reference** section limited
  to top-level type summaries (script loops generated API yml and takes up to 20; `head -20`,
  `generate-llms-txt.sh:162-180`), then hard-coded "Supported Data Types" and "Key Concepts", and
  Optional links. Generated by `scripts/generate-llms-txt.sh` after DocFX builds, in
  `docs.yml:194-198`.
- **`llms-full.txt`** (302 KB at access): "NumSharp - Complete Documentation", ToC and all page
  contents from source Markdown, auto-generated by the same script (`generate-llms-txt.sh:227-...`).
- DocFX emits structured xref UIDs; the API index uses `uid: api-index`; search and sitemap exist.
- Repo-side agent infrastructure: `AGENTS.md` is a 17-byte symlink/pointer to the 33 KB
  `.claude/CLAUDE.md` "NumSharp Project Instructions"; `.claude/rules/` holds 30+ domain rule
  files; `.claude/skills/` holds 5 skills with references; `.agents/skills/np-function/SKILL.md`
  exists (44 bytes); `.claude/commands/np-function.md`. These are developer-agent instructions
  (oracle policy, test categories `[Misaligned]`, release rules, benchmark recipes), not
  user-documentation AI guidance. They show an AI-heavy maintenance practice with explicit,
  machine-readable rules and a pinned oracle.
- The generated dashboards provide machine-readable JSON/CSV companions with documented scope and
  legends; a human or agent can join capability facts to API names.
- The build keeps human/data boundaries explicit: generated blocks have `begin/end` markers and
  "do not edit by hand" comments (`docs/website-src/index.md` "home-examples"; `docs.yml` writes
  benchmark pages with such a note).

**Absent or limited (do not assume these exist):**

- No `llms.txt` version/commit stamp; no per-API-member entries in `llms.txt`; no per-function
  links for the hand-written API tables; the docs API-page hole described in §2.2 affects agents
  too.
- No "guide for coding agents" page, no glossary, no MCP server, no JSON schema of docstrings, no
  stable public anchor convention for functions (DocFX UIDs exist for types but not in the hand
  index rows).
- `llms.txt` is generated from the filesystem glob of `docs/*.md` + `docs/fundamentals/*.md`, not
  from the nav (the comment at `generate-llms-txt.sh:91-92` says this); consequently the orphan
  `intro.md` is included and some generated dashboard pages have empty/HTML-derived titles and
  descriptions (e.g. the benchmark dashboard entry starts with a `<link>` tag in the live
  `llms.txt`). The API section fallback is hard-coded if no generated yml matches
  (`generate-llms-txt.sh:183-190`). `llms-full.txt` is a 302 KB concatenation with a TOC whose
  entry 7 is empty (the HTML-built dashboards).
- No external LLM-friendly search; no per-page "last updated"/version metadata in `llms.txt`;
  DocFX contributes a "last updated" git date on pages but this is not copied into the AI files.

The site's **search** and **sitemap** are the other machine-facing indexes; both are enabled but
the captured site HTML shows no specialized agent UI.

---

## 9. Transferable design choices for RSTSR

### Borrow (adapt the mechanism, keep the idea)

1. **A first-hour "Python-delta" callout and mapping table, at the top of the first user page.**
   NumSharp puts the single biggest C#/NumPy surface difference before any code (`absolute-basics.md:7`,
   `quickstart.md:5`) and the operator table in the core type page (`NDArray.md:301-321`). For
   RSTSR this maps directly to row/column-major order, slice syntax, ownership/views, dtype
   spelling, and the absence of Python operators/protocols. Add the same upfront box to
   `book/docs/for-numpy.mdx` and a mapping table (NumPy expression → RSTSR expression → note) next
   to it.
2. **The three-question compatibility contract: API present / behavior verified / backend required.**
   NumSharp's `compliance.md:9-17` separates questions "that used to be conflated" and tells
   readers not to infer support from existence. This maps exactly to RSTSR's device problem:
   a function can be in the API but not implemented by a device, or implemented but not
   oracle-tested. Make three orthogonal facts on both book and rustdoc pages (API presence,
   conformance evidence, device support), never a single "supported" badge.
3. **A dedicated Known Gaps page and a per-topic "does not implement" statement.** Follow
   `compliance.md:566-583` and `dtypes.md:250-275` (unsupported types throw rather than
   approximate). RSTSR needs this for missing dtypes/operations, missing devices, and layout
   restrictions; make each gap link to the dashboard/data record.
4. **Docstrings as contracts with a mandatory NumPy reference.** Adopt the `CONTRIBUTING.md`
   rule "every parameter, the result and every exception get their tag" and "always include the
   NumPy reference link" for RSTSR functions, translated to rustdoc (`# Arguments`, `# Returns`,
   `# Errors`, `# Panics`, `# Examples`). The `np.sum` docstring is a good template for explaining
   each parameter's NumPy meaning plus the Rust spelling/typing difference, defaults and `null`/
   `Option` mapping. Cite the exact NumPy reference URL in the docstring so an API page is
   self-contained when read on docs.rs without the book.
5. **Executable-example linkage in source.** The `Tests: NumSharp.Tests.Documentation.*` comment
   mapping sections to named tests (`absolute-basics.md:9-32`) is a cheap, durable convention.
   RSTSR's book already embeds tested code via `listings/`; add an explicit page→test mapping
   (or a generated manifest) so staleness is reviewable, and surface it in a machine-readable
   companion.
6. **Machine-readable capability data with explicit scope definitions and legends, generated by
   CI from one artefact.** NumSharp's coverage dashboard is instructive: one data artefact,
   defined denominators, explicit terms ("available", "oracle-verified", "NumPy-identical
   signature"), a difference-mark legend, exclusions, and a snapshot revision. RSTSR should generate
   a function × API-status × device × dtype × test-evidence ledger once and render both the book
   dashboard and (as capability facts) docs.rs-facing tables, with stable IDs and the commit/date.
7. **Side-by-side Python/Rust landing examples with real output.** The NumSharp home page's
   `example.py`/`Program.cs` panels (identical output shown) are a high-value orientation device.
   RSTSR can use the same layout for NumPy/Rust snippets, verified by tests.
8. **Page-level troubleshooting and "common patterns".** `NDArray.md`'s "Troubleshooting" and
   "Common Patterns" sections (headings at 476, 624) are practical first-hour material that maps to
   RSTSR's frequent layout/borrowing errors. Adopt the format (symptom → cause → fix) and link
   errors to API docs.
9. **Explicit naming of language/runtime constraints as constraints.** The "not a NumSharp choice"
   phrasing (`NDArray.md:334-335`) is a trust-building convention. RSTSR should say when a
   divergence is Rust's ownership/type system or a NumPy language feature, versus a RSTSR design
   decision.

### Adapt (needs RSTSR-specific redesign)

1. **Doc string voice and table context.** NumSharp has two voices and no formal guide. RSTSR
   already has a rustdoc policy; extend it with a user-guide voice section and a table contract:
   tables identify NumPy version, RSTSR commit, device set and dtype set; offer a stable table ID
   and adjacent machine record (JSON/YAML) so the same facts serve humans and agents. Distinguish
   a human-scan table from the generated, queryable ledger. (Brief q. 10.)
2. **API reference architecture.** Do not rely on hand-maintained function tables as the only
   function index; rustdoc gives per-item pages, but re-exported facade functions (`rstsr::np`-like
   `rt::*` surface) must be verified to render. Add a CI check that every function in the API
   ledger has a reachable rustdoc page and that the hand index links to it. NumSharp's `np` page
   failure is the cautionary case.
3. **Dashboards/HTML vs Markdown.** NumSharp's dashboards are HTML/JS over data from a separate
   branch, with some tables unreachable by text extraction. For RSTSR, generate static Markdown
   tables (for extraction, diffing and review) *and* optional interactive views from the same
   data; keep the capability ledger in the main repository and link snapshot metadata.
4. **`llms.txt` generation.** Use the accepted user-guide navigation and a canonical API ledger,
   not a filesystem glob; include version/commit/date, page-level descriptions, per-function
   entries or links, stable anchors; fix empty titles and pagination/caps. Treat `llms.txt` as an
   index, not a substitute for docs. Evaluate an `llms-full.txt` size strategy.
5. **Versioning.** NumSharp's site is master-only while its API reference is generated from
   master; this works for a fast-moving project but makes historical API facts unverifiable. RSTSR
   hosts API docs on docs.rs (versioned) and a book; decide whether the book needs versioning and
   state the NumPy pin and RSTSR version in the capability tables. Align the book's stated NumPy
   pin with the actual test fixture (avoid the 2.4.2 vs 2.5.4 mismatch).
6. **For RSTSR's device support, extend the NumSharp "availability vs oracle" model** with an
   explicit device matrix: per function, per device (`DeviceFaer`/OpenBLAS/MKL/…), per dtype,
   plus whether it is tested. Present as a table with device-scoped rows and a caveat note on the
   API page. The brief's q. 9 asks for a combination; NumSharp's coverage model provides the
   "presence ≠ evidence ≠ capability" separation but has no device dimension to copy.
7. **Maintainer-facing AI rules vs. user docs.** NumSharp's `.claude/rules/` and `[Misaligned]`
   ledger are effective for agents maintaining the library, but they are not user-facing. RSTSR
   could borrow the idea of machine-checked doc rules (CI checks for required tags, NumPy links,
   table scope) and a "Misaligned" divergence ledger page, while keeping agent instructions
   separate from the user guide.
8. **Cross-language credibility claims.** NumSharp backs "same output"/"byte for byte" with named
   tests, pinned NumPy and dashboards. If RSTSR makes cross-language parity claims, publish the
   claim, the pinned NumPy version, the test/oracle artifact and the snapshot date together; avoid
   free-standing percentages.

### Do not copy

1. **Stale/orphan pages and unpinned prose.** `intro.md` (old terminology, typos, not in nav)
   is still published and included in `llms.txt`; the README benchmark says NumPy 2.4.2 while the
   pin is 2.5.4. Do not let docs pages accumulate outside the nav, and do not hard-code version
   numbers that are also stored in a config without a CI check.
2. **The `np` API-page hole and the disconnected hand index.** Do not ship a generated reference
   whose primary facade type lists a single field while the hand-written landing is the only path
   to function names. Add a build-time coverage assertion.
3. **Exhaustive, ungrouped generated type pages.** 178 member headings (including internal-looking
   helpers and Python dunders) on a 400 KB page with no per-member page is hard to navigate and to
   cite. Rustdoc's per-item pages are better; keep the curated "Core types" index but make it
   generated from the same ledger and link every row.
4. **Hand-maintained API function tables as a second source of truth.** They can drift from the
   generated API and don't link to per-function docs. If retained, generate them.
5. **HTML/JS-only capability tables whose data lives on another branch.** They can't be reviewed
   with the doc change, aren't in the text extraction, and can silently change between builds.
   Use static, reviewable tables plus the ledger.
6. **Hard-coded sections and arbitrary limits in AI-index generation** (`llms.txt` hard-coded
   Quick Start/types/key concepts; `head -20` API selection; fallback placeholders; orphan pages;
   empty titles). Make the generator data-driven and test it.
7. **Inconsistent metrics or unsourced performance claims.** The README's benchmark-vs-NumPy
   version and "96%" headline should not be copied without the scope, snapshot and test link; in
   particular avoid unqualified percentage claims on the book landing.
8. **Loose tutorial analogies/dated claims in reference-adjacent pages** (the Array API page's
   "Think of it like USB", "As of 2024", "we aim"). Prefer current, testable statements; keep
   narrative for dedicated conceptual pages and keep them linked to the current spec version.
9. **Mixed guide/API voices and labels like "Footgun" in public docstrings** unless that tone is
   a deliberate editorial choice; RSTSR's scientific numerical audience wants precise, consistent
   caution text. Also don't use C#/NumSharp-specific escape conventions (`np.@char`) as model
   examples for Rust naming.

---

## 10. Evidence and citations

**Repository metadata and commit**

- GitHub API `repos/SciSharp/NumSharp` (accessed 2026-12-16): description "High Performance
  Computation for N-D Tensors in .NET, identical API to NumPy"; default branch `master`;
  `pushed_at` 2026-12-16T08:22:31Z; 1,487 stars; `has_pages` true; license Apache-2.0.
- `GET /repos/SciSharp/NumSharp/commits/master` (same day): SHA
  `686d0e6da0feb6e5c47d588a3c8d3910129cd372`, author/committer date 2026-12-16T08:13:39Z; the
  commit adds `docs/website-src/docs/microgpt.md`, the microgpt README picture, the Docs TOC
  "Examples" group, and `tools/gen_microgpt_side_by_side.py` (full commit message retrieved).
- NuGet v3 flat-container `numsharp/index.json` (2026-12-16): latest versions end
  `0.80.0`, `0.81.0`; `Directory.Build.props:123` sets `VersionPrefix` 0.81.0.
- NumPy pin: `numpy-version.txt` = `2.5.4`; `compliance.md:1-7`; `AGENTS.md`.

**Local mirrored sources (in this task's scratch dir; equivalent to the upstream paths above)**

- `scratch/numsharp-docs/repo/README.md` (upstream `README.md`, 10,942 bytes)
- `scratch/numsharp-docs/repo/CONTRIBUTING.md` (§"Documentation Standards", lines 466-509)
- `scratch/numsharp-docs/repo/Directory.Build.props` (version, line 123)
- `scratch/numsharp-docs/repo/docs/website-src/docfx.json`
- `scratch/numsharp-docs/repo/docs/website-src/docs/toc.yml`
- `scratch/numsharp-docs/repo/docs/website-src/index.md`
- `scratch/numsharp-docs/repo/docs/website-src/api/index.md`
- `scratch/numsharp-docs/repo/docs/website-src/api/overwrites/NumSharp.md`
- `scratch/numsharp-docs/repo/docs/website-src/docs/{compliance,quickstart,NDArray,absolute-basics,dtypes,buffering,array-api-standard,intro}.md`
- `scratch/numsharp-docs/repo/docs/website-src/scripts/generate-llms-txt.sh`
- `scratch/numsharp-docs/repo/.github/workflows/docs.yml` (DocFX build, data branch fetch, generated
  benchmark pages, llms generation, Pages deploy)
- `scratch/numsharp-docs/repo/.claude/CLAUDE.md` (agent instructions; `[Misaligned]` table at
  lines 249-254; "Where else to read" at 344+)
- `scratch/numsharp-docs/np.cs` (upstream `src/NumSharp.Core/APIs/np.cs`, partial `np` class)
- `scratch/numsharp-docs/np.sum.cs` (upstream `src/NumSharp.Core/Math/np.sum.cs`, XML docstring)
- `scratch/numsharp-docs/api-toc.yml` (published generated TOC, 532 UIDs)
- `scratch/numsharp-docs/CONTRIBUTING.md` (same as repo mirror; documentation standards)

**Published site pages captured (accessed 2026-12-16)**

- <https://scisharp.github.io/NumSharp/> (home; "Write NumPy in C#", side-by-side examples, install)
- <https://scisharp.github.io/NumSharp/docs/absolute-basics.html>
- <https://scisharp.github.io/NumSharp/docs/quickstart.html>
- <https://scisharp.github.io/NumSharp/docs/NDArray.html>
- <https://scisharp.github.io/NumSharp/docs/compliance.html>
- <https://scisharp.github.io/NumSharp/docs/coverage-support-dashboard.html> (JS dashboard; scope,
  definitions and mark legend quoted from captured text)
- <https://scisharp.github.io/NumSharp/docs/tests-oracle-dashboard.html>
- <https://scisharp.github.io/NumSharp/docs/benchmarks-dashboard.html>
- <https://scisharp.github.io/NumSharp/api/> (`api/index.html`)
- <https://scisharp.github.io/NumSharp/api/NumSharp.NDArray.html> (401,550 bytes; 178 h3 members;
  186 C# code blocks)
- <https://scisharp.github.io/NumSharp/api/NumSharp.np.html> (7,646 bytes; only one field shown —
  the §2.2 anomaly)
- <https://scisharp.github.io/NumSharp/api/NumSharp.Shape.html>,
  `.../api/NumSharp.DType.html` (comparison: these render members normally)
- <https://scisharp.github.io/NumSharp/llms.txt> (9,674 bytes; captured)
- <https://scisharp.github.io/NumSharp/llms-full.txt> (302,367 bytes; header and TOC captured)
- <https://scisharp.github.io/NumSharp/robots.txt> (714 bytes; AI crawler allow-list)
- Site HTML saved under `scratch/numsharp-docs/site/`.

**Other evidence**

- Repo file tree at the commit (`git/trees/...?recursive=1`): 5,130 entries (4,732 blobs),
  45 files under `docs/website-src/docs/` (44 Markdown + `toc.yml`), ~1.62 MB of docs source;
  1,491 C# files under `src/`; `.github/workflows/docs.yml`; `.claude/` rules/skills; `coverage/`
  generator and tests; `tools/dashboard_data/`, `tools/gen_home_examples.py`,
  `tools/gen_microgpt_side_by_side.py`; `refs/` reference/data mounts.
- `CONTRIBUTING.md` says the docs' API signatures must be NumPy's parameter-for-parameter and every
  parameter/return/exception tagged; this is the explicit docstring policy.
- GitHub API `has_wiki: true` (wiki not examined).

---

### Short summary for synthesis

NumSharp at `686d0e6` (package 0.81.0, NumPy 2.5.4 pin) has a substantial, freshly built **DocFX**
site: 44 hand-written guide/reference Markdown pages (~1.6 MB) plus a generated API reference from
source XML docstrings, CI-built coverage/tests-oracle/benchmark dashboards backed by JSON/CSV
snapshots on a separate `data` branch, a custom landing page with verified Python/C# side-by-side
examples, and generated `llms.txt`/`llms-full.txt`. The documentation is **not** sparse; its
notable problems are (1) the generated `NumSharp.np` class page surfaces only one field, so the
primary facade's function docs are effectively absent from the API reference; (2) generated type
pages are exhaustive/noisy with no per-member pages; (3) the hand-written API index duplicates
function lists without links/pages; (4) `intro.md` is stale/orphaned yet still in `llms.txt`; and
(5) README benchmark prose still cites NumPy 2.4.2 while the pin is 2.5.4. Its strongest transferable
patterns for RSTSR are the "three questions" (API present / behavior verified / backend required),
the explicit "Known Gaps" plus NumPy-parity reporting guidance, parameter-for-parameter docstring
contracts with mandatory NumPy reference links, source-level page→test linkage, a well-scoped
capability dashboard with defined denominators and legends, upfront "C#/Python delta" callouts and
mapping tables, and verified side-by-side examples. Do not copy the hand-maintained duplicate API
index, the JS-only capability tables, the hard-coded/orphan-prone `llms.txt` generation, or
unqualified version/performance claims.

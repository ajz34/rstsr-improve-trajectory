**Tables for RSTSR documentation — findings**

Scope note: this file is the table-specific study for the documentation harness.
It compares how table conventions work for human scanning and for machine/text
extraction in the inspected numerical libraries and in authoritative
accessibility/technical-writing guidance, then proposes table contracts and
templates for RSTSR. It does not replace the per-library findings files.

Citation prefixes: `R:` = `/home/a/rstsr_pack/rstsr`; `NP:` =
`/home/a/Git-Others/numpy`; `SP:` = `/home/a/Git-Others/scipy`; `CP:` =
`/home/a/Git-Others/cupy`; `PT:` = `/home/a/Git-Others/pytorch`; `XT:` =
`/home/a/Git-Others/xtensor`; `ND:` = `/home/a/Git-Others/ndarray`; `NS:` =
`SciSharp/NumSharp` at commit `686d0e6da0feb6e5c47d588a3c8d3910129cd372`
(docs source fetched from GitHub because the local checkout has no worktree;
latest release at access time was `v0.81.0`). Web sources accessed
2026-12-16. Recommendations are marked **[Rec]**; unlabelled statements are
observations from cited sources.

# 1. Snapshot

**Task context.** RSTSR checkout `R:` at commit
`ee3caaab5c7c8d9d8df8fe1d2a64ae7722bf437c`; workspace version
`0.11.0-alpha.1` (`R:Cargo.toml:41`). Book pages are Docusaurus MDX under
`R:book/`; API docs are rustdoc authored in crate docstrings, including
`R:rstsr-core/src/docs/*.md` and `R:rstsr/src/docs/*.md`. The research repo is
at `e728bb88`.

**Table surfaces inspected.**

| Library | Revision examined | Table surfaces |
| --- | --- | --- |
| RSTSR | `ee3caaab` | Book cheat sheet and `for-numpy` tables; API specification and Array API status tables; order-semantics table; rustdoc tables in `reshape`, `creation`, `matmul`, `reduction` |
| NumPy | `48fecee545` (v2.5.2) | RST `list-table`/`csv-table`/grid tables; docstring simple tables |
| SciPy | `791ccf2df0` | sparse-format docstrings; Array API capability tables generated from runtime metadata |
| CuPy | `8f7a35d16a` | generated NumPy/SciPy comparison tables; dtype/API tables; upgrade compatibility matrix |
| PyTorch | `d3c95b8263` | dtype, sparse-operation, distributed backend, XPU/CUDA tables; published Markdown page siblings |
| xtensor | `eb899eab6b` | hand-written NumPy↔xtensor equivalence tables in `docs/source/numpy.rst` |
| ndarray | `53df84ade3` | no Markdown/RST table found in `src/` or README; prose only |
| NumSharp | master `686d0e6d` (v0.81.0 latest release) | dtype and Array API tables; generated coverage dashboard; hand-written compliance page |

**Authoritative guidance used.** W3C WAI Tables Tutorial and WCAG 2.2
Understanding SC 1.3.1 and 1.4.1; WAI caption/summary and tips pages; GOV.UK
Design System table component and GOV.UK content-design guidance on tables;
Microsoft Writing Style Guide “Tables”; Google developer documentation style
guide “Tables” and “Write accessible documentation”; GitHub Flavored Markdown
spec §4.10; rustdoc book “How to write documentation” (Markdown, footnotes,
tables). URLs are in §10.

**Uncertainty/limits.** (a) Google style-guide pages were reachable only through
the `developers.google.cn` mirror from this host; direct
`developers.google.com` requests timed out. (b) NumSharp's local checkout
contains only `.git` with an invalid HEAD, so docs and source were read from the
pinned commit via GitHub API. (c) PyTorch's local checkout is sparse; I
inspected source with `git show` and verified the published `.md` pages live.
(d) No assistive-technology audit was performed; accessibility statements below
are derived from the cited normative/authoritative rules and from the source
markup. (e) RSTSR device-support values in the templates are illustrative, not
an audit of RSTSR capability; see §6.6.

The book's own `rstsr_meta` versions are older than the checkout (for example
`book/docs/numpy-cheatsheet.mdx` records `0.3.5`, the doc guide records `0.7.9`).
That is a live warning for tables that carry capability claims: a snapshot
must be attached to the table or its page, not inferred from the checkout.

# 2. Information architecture

**Observation: two table families with different maintenance models.**

1. **Explanatory/comparison tables** authored with the page (NumPy dtype/C
   type tables, xtensor equivalence tables, PyTorch dtype/sparse tables, RSTSR
   cheat sheet and API specification). They serve orientation and reference
   reading, are edited by hand, and usually rely on the nearest heading and
   lead-in for context.
2. **Generated capability/coverage tables** (SciPy Array API capability tables;
   NumSharp coverage dashboard; CuPy comparison include). These enumerate a
   matrix and are built from a registry or introspection.

| Library | Hand-written tables | Generated tables | Machine companion |
| --- | --- | --- | --- |
| NumPy | dtype/C-type, MATLAB differences, SIMD features, random timings | none found | none |
| SciPy | sparse format pages use prose/bullets; a few tutorial tables | per-function Array API tables (in docstrings) and developer coverage pages | runtime capability registry drives tests and docs |
| CuPy | install/upgrade matrices, kernel type table | comparison include generated at build from API introspection | generator script only |
| PyTorch | dtype, sparse supported operations, distributed backends, XPU vs CUDA | no published user-facing per-op/per-backend matrix found | runtime dispatcher exists but is not a published support table |
| xtensor | large NumPy↔xtensor equivalence tables | none | none |
| ndarray | none | none | none |
| NumSharp | dtype table, Array API status tables, compliance prose | coverage dashboard; CSV/JSON/summary/manifest artifacts | checked-in cohort artifact + manifest; generated outputs are published, not maintained by hand |
| RSTSR | cheat sheet, API specification, Array API status, order semantics, ownership/shape tables | none for capability/support | cheat-sheet triad (Markdown ↔ Rust test ↔ Python reference) and tracking registries |

Evidence: SciPy's `xp_capabilities` decorator adds capability metadata to
docstrings and also drives pytest markers
(`SP:scipy/_lib/_array_api.py:773-793, 858-949`); developer pages are generated
by the `array-api-support-per-module`/`-per-function` directives
(`SP:doc/source/array_api_capabilities_table.py:64-158`). NumSharp's dashboard
is generated from a CI-published artifact and the coverage page says it is
generated from that same artifact (`NS:docs/website-src/docs/coverage-support-dashboard.md:394`);
its manifest/CSV/JSON contract is described in `NS:coverage/README.md:114-121, 187`.
CuPy's comparison page is a two-line introduction plus an `include` of a file
written at Sphinx configuration time (`CP:docs/source/reference/comparison.rst:1-10`;
`CP:docs/source/conf.py:42`). RSTSR has no generated capability table: device
constraints live in an info box and footnotes in the cheat sheet/`for-numpy`
pages (`R:book/docs/numpy-cheatsheet.mdx:445-459`,
`R:book/docs/for-numpy.mdx:43`).

**[Rec]** Put exhaustive, volatile capability facts in a generated table or
generated page; keep explanatory tables hand-written. The one exception is a
table whose purpose is to teach a stable conceptual rule (for example
row-major versus column-major semantics): keep it hand-written, with a
regression test or registry check behind its facts.

**Observation: the coverage surface needs three table sizes, not one.**
SciPy has a per-function small table inserted into `Notes` (about 5 libraries ×
2 device columns), plus generated developer pages with module totals and
per-function rows; CuPy has one global API-comparison page; NumSharp has a
generated dashboard plus an explanatory compliance page. RSTSR's documentation
currently has only the hand-written comparison size. A docs.rs reader needs a
small in-page block; a book reader needs a browsable reverse index; a
maintainer/agent needs the complete machine record.

# 3. Audience path and conceptual load

- A first-time reader from NumPy meets RSTSR's cheat sheet early
  (`R:book/docs/numpy-cheatsheet.mdx`), where assumptions (row-major,
  tuple overloading, fallible twins) are stated once at the top of the page
  rather than at each table. This is efficient for a human reading the whole
  page but makes a single table uninterpretable when extracted without the
  preamble. The warning that a table “assumes row-major order” is placed
  immediately before the relevant table (`R:book/docs/numpy-cheatsheet.mdx:108-113`);
  that is a good local-context habit but is not repeated after every section.
- SciPy puts the capability table inside a collapsible “Array API Standard
  Support” block in each function's docstring. A reader looking for a single
  call sees it in context; the full coverage matrix is on developer pages.
  The developer guide supplies the symbol legend
  (`SP:doc/source/dev/api-dev/array_api.rst:93-124`), so the per-function table
  performs a decision-aid role but depends on another page for decoding.
- NumPy's API docstring tables are small, placed under `Notes`/`Parameters`
  after the lead-in, and require no tooling to read. PyTorch's dtype table is
  a reference lookup with grouped subheadings and footnotes; its sparse table
  is a decision aid with a notation legend in the lead-in.
- NumSharp's generated dashboard is addressed to a verifier: it names the
  pinned NumPy version, scope, and evidence model rather than the first-hour
  path. Its hand-written Array API tables are oriented to a learner, with
  check/cross glyphs and hand-written “Coverage: n%” summaries. Those two
  audiences are appropriately separated, but the hand-written percentages in
  `NS:docs/website-src/docs/array-api-standard.md:220,244,266,296,309` already
  disagree with the generated inventory and the dtype page (see §6.7).

**[Rec]** Define the audience for each table explicitly in the page map:
newcomer (differences/correspondence), API user (this form on this device),
migrator (what changed and why), maintainer/agent (complete evidence and gaps).
Do not put the maintainer matrix on the first-hour path. A newcomer table
should have no more than 3–4 columns, a local legend, and a link to the complete
matrix.

# 4. Docstring / page anatomy

Representative table anatomy observed:

- **NumPy `linalg.norm` (docstring, RST simple table).** One-line lead-in “The
  following norms can be calculated:”, columns `ord`, `norm for matrices`, `norm
  for vectors`, `--` for inapplicable cells, then a closing note that Frobenius
  and nuclear orders are only defined for matrices (`NP:numpy/linalg/_linalg.py:2638-2662`).
  A scope caveat follows the table; the table itself has no caption or ID.
- **NumPy `quantile` (docstring).** Lead-in “The method parameter:”/formula
  before the table and a post-table “The table above includes only …”
  (`NP:numpy/lib/_function_base_impl.py:4378-4410`). Scope after the table is
  effective for a human who reads the page; an isolated extract loses it.
- **PyTorch sparse linear-algebra table.** A lead-in defines every notation
  (`T[layout]`, `M`, `V`, `f`, `*`, `@`) and says “The following table summarizes
  supported Linear Algebra operations …”; the CSV table columns are operation,
  “Sparse grad?”, and layout signature (`PT:docs/source/sparse.md`, section
  “Supported operations”). The legend is in prose immediately before the table.
- **PyTorch dtype tables.** Two-column tables grouped under bold “Floating point
  dtypes”/“Integer dtypes” headings, with footnotes after the table. The
  `[^shell]` footnote says shell dtypes have “limited op and backend support”
  (`PT:docs/source/tensor_attributes.md:63`). Essential support limitations are
  therefore outside the cells and outside the table source.
- **SciPy per-function capability note.** A generated note titled “Array API
  Standard Support” with an introductory sentence and an ASCII library × device
  table (`SP:scipy/_lib/_array_api.py:858-900`); the status cells are generated
  as glyphs by `_XPSphinxCapability._render` (`SP:scipy/_lib/_array_api.py:773-793`).
  It is inserted into `Notes` by a decorator; the legend is on the developer
  page, not in the function page.
- **RSTSR `reshape` ownership table.** A titled rustdoc subsection (“Ownership
  Semantics between reshape, into_shape and change_shape”) with an explicit
  four-column GFM table (`R:rstsr-core/src/tensor/manipulation/reshape.rs:986-1001`).
  Good: title, headers. Weak: the function name is only in the first row of
  each group and later rows have blank first cells; cells contain `<br>` and
  multiple values. Extracting “Owned / Tensor / cloned (otherwise)” rows loses
  which function they belong to.
- **RSTSR `matmul` shape table.** Lead-in states the condition and notation
  (“The supported shape combinations (written for RowMajor); M, K, N are matrix
  dimensions and ... denotes broadcast batch axes)”) and the table's columns are
  A, B, C (`R:rstsr-core/src/tensor/linalg/matmul.rs:28-39`). This is a good
  local-context example despite having no caption.
- **RSTSR cheat sheet.** Section headings + 3-column tables (`NumPy | RSTSR |
  Description`) with footnotes carrying stride units, pointer semantics, and
  “No equivalent” reasons (`R:book/docs/numpy-cheatsheet.mdx:52-56, 68-80,
  114-125`).

Variation is in where the legend and scope live: local lead-in (PyTorch sparse),
page preamble (RSTSR cheat sheet, Array API status letters), another page
(SciPy function tables), or footnotes (PyTorch dtype, RSTSR cheat sheet).
Generated tables may be inserted below existing prose, so a small table needs
to carry its own title/scope/legend if it can be extracted from the page.

# 5. Deviations from NumPy and how they are taught

Tables are one of the main teaching devices for NumPy deviations, but they
currently teach API correspondence better than device/layout/ownership
deviations.

- NumPy→RSTSR mapping: the book cheat sheet uses `No equivalent` for
  NumPy-only operations and for missing RSTSR operations, and has footnotes for
  tuple overloading, row-major assumptions, stride units, and pointer offsets
  (`R:book/docs/numpy-cheatsheet.mdx:78-80, 110-125`; examples at
  `R:book/docs/for-numpy.mdx:33-43`). Device differences appear as prose
  warnings, not cells: “Not all backends implement linear algebra
  functionality…” and “The Faer backend … cannot yet handle generalized
  eigenvalue problems” (`R:book/docs/numpy-cheatsheet.mdx:445-459`), with the
  generalized diagonalization restriction also in a footnote
  (`R:book/docs/for-numpy.mdx:43`).
- NumPy vs xtensor: sections of two-column tables, each mapping one NumPy call
  to one xtensor call; cells are sometimes blank where no counterpart exists
  (`XT:docs/source/numpy.rst:635,678`), and large blocks are headed only by a
  section title and a sentence (`XT:docs/source/numpy.rst:258,402,522`).
- CuPy vs NumPy: a two-column generated table with `-` meaning “not provided
  yet”; reasons (deprecated in NumPy, GPU-incompatible dtypes, unsupported
  endianness) are attached as footnotes only where the generator supplies one
  (`CP:docs/source/reference/comparison.rst:1-10`;
  `CP:docs/source/_comparison_generator.py:127-144`).
- NumSharp Array API: hand-written tables with a `NumSharp` column containing
  check/cross glyphs (`NS:docs/website-src/docs/array-api-standard.md:144-150`).
  These show the audience the gap, but no backend dimension exists (NumSharp is
  CPU-only), so the gap state is just present/missing.

**[Rec]** RSTSR's most important deviation table is not a pure API crosswalk.
It must make device, layout order, and ownership explicit, because those are
exactly the facts a docs.rs reader cannot infer from a NumPy-shaped signature.
Use separate tables for (b) API correspondence and (a) backend support, and
link them rather than overloading cells.

Observation that supports this: the RSTSR book describes only CPU backends
(`R:book/docs/why-rstsr.mdx:62-64`), while `R:crates-device/rstsr-cuda` and
device structs such as `DeviceCuda` exist (`R:crates-device/rstsr-cuda/src/device.rs`).
This is a documentation-maintenance signal: current capability is not
represented by one canonical table.

# 6. Tables and context

## 6.1 What makes a table self-contextualizing

A table that can be lifted out of its page (search result, docs.rs anchor,
agent extraction) needs the following. Where a Markdown pipe table structurally
cannot carry a feature, the context must be an adjacent line or a generated
HTML wrapper.

| Element | Requirement | Evidence |
| --- | --- | --- |
| Title/caption | Short noun phrase naming the subject and scope; in Markdown use a bold caption line or the preceding heading, never only “Table”. A generated HTML table should use `<caption>`. | W3C caption/summary tutorial; GOV.UK Design System says use `<caption>` like a heading; Google requires an introductory sentence. |
| Lead-in sentence | Complete sentence stating the question the table answers; colon if the table follows immediately, otherwise period; refer to “the following table”, not “below/above”. | Google “Tables”; Microsoft “Tables” (introduction ending in a period, not a colon). |
| Explicit column subjects | Column headers name the data (e.g. `NumPy 2.5.2 call`, `Array API name`, `RSTSR call`), not `Name`. Name the row-label column too. | Microsoft: headers must be specific, not “Name”; NumPy's performance CSV leaves its row-label header empty (`NP:doc/source/reference/random/performance.rst:51-58`), making extraction ambiguous. |
| Explicit row subject | Leftmost column identifies each row. Avoid blank cells standing for “same as above”; repeat the key or use a stable ID. | GOV.UK: no empty cells; Microsoft: do not leave cells blank. RSTSR cheat sheet blanks the NumPy cell for variant calls (`R:book/docs/numpy-cheatsheet.mdx:55-56, 118-121`). |
| Scope and snapshot | State the version/commit, crate feature/dependency set, and semantic conditions (row-major default, dtype, shape/rank, reference pins) in the caption or immediately above. | RSTSR currently states row-major/device assumptions in prose before single tables (`R:book/docs/numpy-cheatsheet.mdx:108-113, 456`); capability values otherwise have no version anchor. |
| Units | Put units in the column header or in the caption/lead-in; never only in a footnote. | NumPy random-performance page defines “time in ns to produce 1 random value” in prose before two tables (`NP:doc/source/reference/random/performance.rst:35-85`); RSTSR stride units are in a footnote (`R:book/docs/numpy-cheatsheet.mdx:78`), which is fragile. |
| Legend | Define every status token, symbol, abbreviation, and notation before or immediately after the table. Do not rely on a page preamble that can be separated from the table. | Google says headers need clear labels; PyTorch sparse lead-in defines notation; SciPy's glyphs rely on a developer-page legend; W3C says captions and summaries help but do not fix unexplained cell symbols. |
| Ordering | Logical order; group rows by operation/category; keep device columns in one fixed canonical order. If no logical order, alphabetical. | Microsoft: parallel entries, leftmost column identifies rows; Google recommends logical or alphabetical order; GOV.UK: put most-sought information first. |
| Exhaustive or excerpt | Say whether the table is complete. If it is an excerpt, say what is omitted and link the complete list. | NumPy quantile explicitly says “The table above includes only …” (`NP:numpy/lib/_function_base_impl.py:4404-4408`); this should be standard for any hand-written excerpt of RSTSR capabilities. |
| Notes/footnotes | Essential limits belong in a cell or in a Notes column visible in the table extract, not only in footnotes. If footnotes are unavoidable, define them immediately after the table with meaningful labels. | Google: avoid footnotes, place immediately after the table; Microsoft: don't leave cells blank. PyTorch's generated Markdown keeps markers (`[4]`) but drops all definitions (verified live, §6.7). |
| Provenance | For generated facts, state the source registry/test set and link the machine record; for hand-written facts, state the review date/version. | NumSharp's compliance page names the pinned oracle and the generated inventory (`NS:docs/website-src/docs/compliance.md:8-30`); its manifest records schema/tool versions/scope (`NS:coverage/README.md:187`). |

**[Rec]** For the RSTSR book, put the caption and the legend/model line
immediately adjacent to every capability table, even if this means repeating a
short `RowMajor default; feature = "linalg"` line. For rustdoc, treat a table
under a heading such as `# Device support` as self-contained only if the
heading states scope; otherwise add one sentence and a legend before the table.

## 6.2 Status vocabulary: not applicable, not tested, not supported, partial, emulated, deprecated

The libraries inspected show that a single status column tends to acquire
multiple meanings. The clean model is to separate **support**, **evidence**,
**implementation path**, and **lifecycle**. For the human table, an explicit
text token per cell is preferable to a glyph.

### Recommended tokens and meanings

| Token | Meaning (capability) | Required detail | Must not be used for |
| --- | --- | --- | --- |
| `supported` | The named form works on this backend under the stated conditions, and evidence exists at the snapshot. | Link to test/evidence; conditions. | A capability merely believed to work; use `not tested` if there is no evidence. |
| `partial` | Some documented inputs/forms are supported and the rest have a stated limit. | The limit must be explicit; if only some overload forms work, split those forms into rows instead. | A whole row of mixed forms; a performance difference; an untested input. |
| `emulated` | Behaviour is obtained through a documented fallback/composition/host path rather than the backend's native kernel. | Mechanism and any performance/caveat information. If behavior is also incomplete, record `partial` plus this mechanism. | A synonym for “native but slow”; native support with a performance note. |
| `not supported` | The backend exists but this form is deliberately unavailable at this snapshot (or by design). | Reason code; issue/tracker or replacement where applicable. | “Not tested”; “concept does not apply”; “does not exist yet with a known plan” if you use the optional `planned` token. |
| `planned` (optional) | A known gap with a tracker, not yet implemented. | Tracking link and scope. | `not supported` or blank. The RSTSR Array API legend currently uses blank for “will be implemented in future” (`R:rstsr-core/src/docs/array_api_standard.md:3-15`), which is not extractable. |
| `not tested` | There is no conformance evidence at this snapshot; it may or may not work. | Evidence gap; snapshot. Never silently count it as unsupported in a percentage. | Blank; `supported`; a default value. |
| `not applicable` | The combination has no meaning in the defined scope of the table (concept-level exclusion). | The scope rule that makes it inapplicable. It is excluded from coverage denominators. | A euphemism for not implemented; `no analogue` in a correspondence table. |
| `deprecated` | Lifecycle state of an API/form, independent of whether a backend supports it. | Since-version and replacement/removal plan. Keep this in a separate `Lifecycle` column/field. | Any support cell. |

Notes on these choices:

- **Separate evidence from capability.** SciPy's capability model distinguishes
  `YES`, `NO`, `OUT_OF_SCOPE`, and `UNKNOWN`
  (`SP:scipy/_lib/_array_api_docs_tables.py:77-82`), renders the first three
  as glyphs, and represents missing declarations as blank/“not currently
  documented” (`SP:doc/source/array_api_capabilities_table.py:144-150`). Its
  helper notes that functions missing an `xp_capabilities` declaration are
  counted as unsupported in module percentages
  (`SP:scipy/_lib/_array_api_docs_tables.py:290-293`). That is exactly the
  conflation RSTSR should avoid: unknown evidence must not become a negative
  availability claim.
- **Separate availability, behavior, and optional backends.** NumSharp's
  compliance page explicitly separates three questions: is the public API
  present; does behavior match; does the operation need an optional backend
  (`NS:docs/website-src/docs/compliance.md:8-30`). Its coverage rows also carry
  an `available` claim and an `oracle-verified` evidence claim, and the page
  warns that “neither means every dtype or parameter combination is supported.”
  NumSharp's coverage schema also defines `verified-direct`, `verified-alias`,
  `unverified`, and `uncredited` evidence classes
  (`NS:coverage/README.md:107-112`), and `not applicable` rows are excluded
  from percentage counts (`NS:coverage/README.md:20`; dashboard text in
  `NS:docs/website-src/docs/coverage-support-dashboard.md`).
- **“Not applicable” has a legitimate use, but is rare in a function × backend
  matrix.** SciPy uses `OUT_OF_SCOPE` for APIs that are inherently outside the
  alternative-backend support target. NumSharp excludes “NumPy itself refuses”
  and unknown-class rows from percentages as not applicable. In RSTSR, use it
  only when a row's concept does not apply to a backend (for example a host-only
  runtime control on a device with no host pool); for a normal function form
  that simply isn't implemented, use `not supported`.
- **Use “no analogue” separately.** In a correspondence table, an RSTSR-only
  function has “no NumPy analogue” and a NumPy-only function has “no RSTSR
  counterpart”; these are not capability failures. “Not in the Array API
  standard” is a standard-scope statement, not `not applicable` or
  `not supported`. Avoid the vague `No equivalent` used in RSTSR's cheat sheet
  (`R:book/docs/numpy-cheatsheet.mdx:69-76`) without a legend distinguishing
  these cases.
- **“Partial” should be rare if rows are form-specific.** The RSTSR cheat sheet
  correctly notes that Faer lacks generalized eigenproblems and has fewer
  parameter overloads, but that currently appears only in an info box
  (`R:book/docs/numpy-cheatsheet.mdx:445-459`). Splitting `eigh(&a)` and
  `eigh((&a, &b))` into separate rows turns a vague partial into explicit
  `supported`/`not supported` facts. PyTorch's `[^shell]` footnote, which says
  shell dtypes have “limited op and backend support”
  (`PT:docs/source/tensor_attributes.md:63`), is an example of a limitation
  that cannot be resolved per operation.
- **“Emulated” is about implementation path; expose it as such.** PyTorch's
  `torch.backends.cuda.matmul.fp32_precision` documentation distinguishes
  BF16x9 emulation from native FP32 (`PT:docs/source/backends.md:56-62`).
  Emulation can give correct results with different performance or availability;
  that is different from incomplete behavior. A machine record can carry
  `support: partial` and `mechanism: emulated`; a human table can show
  `partial (emulated)` only if the legend defines the compound.
- **“Deprecated” is lifecycle, not support.** CuPy's comparison footnote “Not
  supported as it has been deprecated in NumPy”
  (`CP:docs/source/_comparison_generator.py:127`) shows the conflation. Keep a
  separate lifecycle column/field (`active`, `deprecated`, `removed`) with
  since-version and replacement; a deprecated function may still be supported
  on some backends.
- **No glyph-only/blank defaults.** The Array API page uses single-letter
  statuses (`Y`, `C`, `P`, `D`, `T`, `Fixed`, blank) defined only at the top of
  the long page (`R:rstsr-core/src/docs/array_api_standard.md:3-15`). The
  cheat-sheet tests use stable IDs, but the table rows do not expose those
  IDs. For extraction, single letters, glyphs, and blank cells are all
  lossy.

## 6.3 Accessible and extractable table rules

### Semantics and structure

| Rule | Requirement | Evidence / action for RSTSR |
| --- | --- | --- |
| One header row, one header column at most | The first row contains column headings. Use the first column as row headings after the header if the table is a matrix; do not add a second header row. | GOV.UK content design: one heading row and one heading column; Google: headings for first column and first row only; Microsoft: headers precise, no sentence-completing headers; W3C: use `<th>` and `scope` to associate multi-header cells. |
| Do not merge cells or use multi-level headers | No `colspan`/`rowspan`, no merged headers in HTML, no visual grouping that a reader must decode. Flatten by prefixing columns (`Faer (CPU)`) or split tables. | Google: don't merge cells and don't use colspan/rowspan; GOV.UK: no split or merged cells; GFM has no merge syntax. PyTorch's distributed table with two header rows collapses badly in Markdown (see §6.7). |
| Make headers programmatic | Use `<th scope="col">` for column headers and `<th scope="row">` for row headers. Markdown pipe tables only emit `<th>` for the header row; body cells (including the first column) are `<td>`. | W3C tutorials and Google/Microsoft guidance require header markup. GFM §4.10 defines only a header row plus data rows, with no caption/row-header/spans syntax. For RSTSR capability matrices, generate an HTML table (with `<caption>`) from the registry for published HTML pages, or accept that GFM falls short of full row-header semantics. |
| No empty cells | Use explicit `not applicable`, `not tested`, `not supported`, or repeat the value. Do not leave a cell blank, use an em dash, or leave a placeholder unexplained. | GOV.UK: use “no data” or “not applicable” instead of empty cells, only the top-left cell can be empty; Microsoft: do not leave a cell blank or use an em dash; use “Not applicable” or “None”. |
| One fact per cell | One status, one call, one link target per cell. Do not use `<br>` or HTML lists to pack multiple items into one cell. Split rows or use a separate detail table/page. | GOV.UK: only one item per cell, no line breaks; W3C table examples with multiple items recommend splitting; Google: multiple paragraphs in a cell use `<p>`, not `<br>`. GFM does not allow block elements in cells, and `<br>` remains an inline HTML hack. |
| Compact and local | Keep columns to about 4–5 and rows to a visible screenful; split tables or pages when larger. | GOV.UK content design says desktop users can usually see 4–5 columns and 10 rows without scrolling, with a minimum of 2 columns × 3 rows; GOV.UK Design System says split into multiple tables/pages if there is a lot of data; W3C recommends breaking complex tables into simpler ones. |
| Self-contained headings | Do not label a column “Value”; name the subject and unit. Use code for identifiers and types; use consistent exact names. | Microsoft: make headers specific; Google: clear labels; RSTSR's matmul table's lead-in defines `M`, `K`, `N` and `...` before using them (`R:rstsr-core/src/tensor/linalg/matmul.rs:28-31`). |

### Text, markup, and extraction mechanics

| Rule | Requirement | Evidence / action for RSTSR |
| --- | --- | --- |
| Code/type formatting | Put identifiers, types, paths, and call forms in code spans. Escape literal pipes inside code spans (`\|`) in GFM tables. Do not use bare type notation outside code. | RSTSR's reduction table already escapes pipes in closure forms (`R:rstsr-core/src/tensor/reduction.rs:1331-1340`); an unescaped pipe splits the cell. GFM §4.10 parses only inline content in cells. |
| Links in cells | Link the subject or the relevant identifier, not a repeated “here”. Use one primary link per row; put detailed evidence in a Notes/ID record. | Google recommends meaningful link text; W3C accessibility guidance treats link purpose. CuPy's generated cells link the NumPy/CuPy functions themselves; RSTSR's API specification links identifiers. |
| Avoid color-only and glyph-only meaning | Use words (`supported`, `not tested`), not just red/green badges, checkmarks, or symbols. If glyphs are used, provide a local legend with text labels. | WCAG 2.2 SC 1.4.1 (Use of Color); Google accessibility guidance. SciPy's `✅/⛔/n/a` rendering (`SP:scipy/_lib/_array_api.py:773-793`) relies on a legend elsewhere; NumSharp's Array API check/cross column has no local legend (`NS:docs/website-src/docs/array-api-standard.md:138-150`). |
| Stable row keys | Assign each row an ID independent of its display label and carry it through Markdown, CSV/JSON, tests, and anchors. Do not use the rendered cell text as the only key. | RSTSR's cheat-sheet triad already ties one stable ID to Markdown section, Rust test, and Python block (`R:rstsr-agents/skills/api-cheatsheet-conventions/SKILL.md:43-55`), but rows themselves don't show IDs. NumSharp keeps canonical IDs, signatures, implementation targets, and documentation links intact in its coverage inventory (`NS:coverage/README.md:24`). NumSharp's dtype table repeats `String` three times (`NS:docs/website-src/docs/dtypes.md:30-32`), so a first-column key is not unique. |
| Footnotes | Avoid essential footnotes. If used, use meaningful labels and place definitions immediately after the table; never rely on footnote markers surviving a generated Markdown sibling. | Google: avoid footnotes; place immediately after the table. PyTorch's live `tensor_attributes.md` retains `[4]`, `[2]` markers but no definitions; the HTML page has them. RSTSR's critical stride units and generalized-eigen caveat are footnote-only in places (`R:book/docs/numpy-cheatsheet.mdx:78-79`; `R:book/docs/for-numpy.mdx:43`). |
| Markdown structural limits | A GFM table requires a header row and delimiter row with the same number of cells; a mismatch means no table. Rows with too few cells get empty cells; excess cells are ignored. Block-level elements are not allowed. Use HTML/JSX only when necessary and generate it. | GFM spec §4.10. RSTSR's cheat-sheet “Assuming:” row has two cells under a three-cell header (`R:book/docs/numpy-cheatsheet.mdx:116`), so it becomes a data row with an implicit blank third cell; that is context-as-data. |
| Smart punctuation | Rustdoc applies smart punctuation (for example `--`→en dash, `---`→em dash, `...`→ellipsis); do not use dash glyphs as status tokens and keep status words plain or in code spans. | rustdoc book “How to write documentation” (Markdown section). Docusaurus/GFM does not make the same transformation, so rendered behavior differs by site. |
| Conditions and versions | State semantic conditions (order, dtype, rank, feature flag, reference versions) adjacent to the table; not every row should repeat a condition. Use multiple tables or a long-form table when conditions vary per row rather than multiplying columns. | RSTSR's order-semantics page says which operations consult `device.default_order()` in a lead-in (`R:rstsr-core/src/docs/order_semantics.md:30-34`); use the same scope sentence before any table generated from it. |
| Caption via HTML | GFM has no caption/table ID syntax. If the table must be referenced from elsewhere, give the preceding heading a stable anchor and a bold caption; or generate an HTML table with `<caption>`. | W3C caption tutorial; Google/Microsoft title guidance; GFM §4.10 has no caption construct. Docusaurus MDX allows raw HTML/JSX, rustdoc permits raw HTML; generated HTML is preferable to hand-authored HTML. |
| No promises | Do not write future promises in cells. State the current state and, for `planned`, link a tracker. | RSTSR's `blank = will be implemented in future version` is a promise-like status in a table (`R:rstsr-core/src/docs/array_api_standard.md:15`) with no scope or tracking. |

## 6.4 Very large matrices (function × device) and when to link

The inspected libraries agree that the complete matrix should not be a single
hand-read page, but they split the problem in different ways:

- **SciPy:** small per-function capability tables inserted into API docstrings;
  module-level generated coverage pages with counts/percentages; per-function
  coverage rows on developer pages. The per-function table is the right size
  for a docs reader; the generated page carries the exhaustive data.
- **NumSharp:** a generated dashboard of the whole catalog, fed by a CI-published
  artifact; the hand-written compliance page calls the generated dashboard the
  exhaustive API list and summarizes only notable capability gaps
  (`NS:docs/website-src/docs/compliance.md:566-571`).
- **CuPy:** one generated comparison page for the whole namespace, with the
  machine-generated include, not a per-function table.
- **PyTorch:** no published per-op/per-backend matrix; the dtype footnote and
  sparse “Layout signature” carry capability, and device-specific errors live
  outside the docs. Its distributed table is the cautionary large-matrix case:
  two header levels and nine columns flatten badly in Markdown and require
  reading the page to understand (see §6.7).

### Recommended presentation split

| View | Where it lives | Content | Size trigger |
| --- | --- | --- | --- |
| Per-function support block | API docstring (docs.rs), near the signature/Notes | A few forms × a few relevant device columns; legend + link to the full matrix | More than ~5 forms or >4 device columns: split by form family/device family or show a summary and link |
| Generated reverse index | Book page, one per operation family (linalg, manipulation, …) or per device family | Function form × devices, generated from the registry | If rows exceed a screenful, split by category/device and provide stable anchors; do not make one giant table |
| Long-form machine record | CSV/JSON | One row per (form, condition, backend) with status/evidence | Always; this is the source for every rendered view |
| Snapshot manifest | JSON/YAML beside generated page | Version, commit, feature set, enum, counts, generator | Always; page and docs.rs release link it |

**[Rec] When to split:** (a) too many device columns (more than about 4–5)
and CPU/GPU families are semantically different; (b) more than one header level
would be needed to express conditions; (c) the matrix mixes overload forms with
different behavior—split forms into rows rather than using `partial`; (d) the
table is version-dependent and generated; (e) a reader must scroll sideways to
see the row labels. GOV.UK's "split tables or pages" and WAI's "break complex
tables into simpler ones" are directly applicable.

**[Rec] When to link instead of embed:** exhaustive function × device or
API-inventory lists; generated coverage pages; matrices whose values derive
from tests/CI; per-release snapshots. In docs.rs, keep a small, self-contained
per-function table (so a docs.rs reader is not sent on a dead-end link) and
link to the book's full matrix and to the machine record. This is consistent
with RSTSR's own self-containment rule for NumPy differences
(`R:rstsr-agents/skills/api-doc-conventions/SKILL.md:397-415`).

**[Rec] Coverage summaries:** counts and percentages are allowed only if their
scope/denominator and evidence model are stated. Prefer “12 of 17 tested forms
on Faer” over “70%”; count `not tested` separately, and exclude `not
applicable` from the denominator. NumSharp's dashboard defines availability and
oracle-verified counts separately
(`NS:docs/website-src/docs/coverage-support-dashboard.md`); SciPy's coverage
notes show why hidden `UNKNOWN` rows must not be silently treated as failures.
Do not copy NumSharp's hand-written per-category percentages into prose when
the generated dashboard exists; they drifted.

**Do not publish a 500 × 8 table as a single Markdown table** in either the
book or a docstring. Generate a page with sectioned tables, filters, per-row
anchors, and a downloadable machine record. If Docusaurus supports collapsible
sections, put the long matrix behind disclosure only if the summary and a static
CSV/JSON link are also available.

## 6.5 Machine-readable companions and source-of-truth schema

### What the inspected libraries do

- **NumSharp** has the most complete model: a CI-published artifact generates
  `coverage.csv`, `coverage.json`, `manifest.json`, and `summary.md`
  (`NS:coverage/README.md:114-121`). The manifest records schema, tool versions,
  scope, and counting rules (`NS:coverage/README.md:187`). Rows have canonical
  ID, signatures, implementation targets, documentation links, and evidence
  (`oracle`) records; availability, oracle verification, and signature parity
  are separate dimensions. JSON covers the versioned snapshot; CSV appends
  oracle columns to historical columns; the dashboard reads the published
  snapshot and identifies its source revision
  (`NS:docs/website-src/docs/compliance.md:24-30`). Generator guarantees and
  the generator refuses to emit inconsistent artifacts (`NS:coverage/README.md:153`).
- **SciPy** uses runtime declarations as the source of truth, generated into
  docstring tables and developer pages; the same metadata also drives pytest
  markers (`SP:scipy/_lib/_array_api.py:858-949`). There is no separate
  hand-maintained capability table.
- **CuPy** generates comparison tables from imported NumPy/CuPy objects at
  build time; the data model is implicit in the generator, with footnotes as a
  hard-coded reason map (`CP:docs/source/_comparison_generator.py:54-95, 127-144`).
  No machine-readable output is exported.
- **PyTorch** hand-maintains its tables and has no published machine-readable
  support matrix. Its published Markdown siblings lose table semantics such as
  footnote definitions and merged headers, so the HTML page and the Markdown
  export disagree as sources for agents.
- **RSTSR** has the beginnings of a registry: `numpy_differences.md` with
  stable `##` anchors and `intentional`/`bug`/`col-major-transfer` tags
  (`R:rstsr-agents/skills/api-doc-conventions/SKILL.md:397-415`), a
  `numpy_coverage.csv` test-tracking schema, and the cheat-sheet triad
  (Markdown rows → Rust test → Python reference block,
  `R:rstsr-agents/skills/api-cheatsheet-conventions/SKILL.md:43-55`). There is
  no capability/support registry, no device dimension, and no row-level IDs in
  the rendered tables.

### Proposed registry schema for RSTSR

**[Rec]** Store capability/support facts in one checked-in source (YAML is the
best fit for nested evidence; CSV for the flat snapshot export). Generate the
book Markdown, the per-function rustdoc block, and the CSV/JSON from it. Keep
the schema versioned and the generated artifact tagged with a snapshot.

```yaml
schema_version: 1
snapshot:
  crate: rstsr
  version: 0.11.0-alpha.1
  commit: ee3caaab
  generated: 2026-12-16
  features: [row_major, linalg, openblas]
  references: {numpy: v2.5.2, array_api: "2024.12"}
manifest:
  generator: rstsr-capabilities/1
  support: [supported, partial, emulated, not_supported, not_tested, not_applicable]
  lifecycle: [active, deprecated, removed]
rows:
  - id: rstsr-core::tensor::linalg::eigh#standard
    api: rstsr_core::tensor::linalg::eigh
    label: "rt::linalg::eigh(&a)"
    form: standard
    lifecycle: active
    conditions: [feature:linalg, order:row_major]
    cells:
      DeviceFaer:
        support: supported
        evidence: [rust_test:rstsr-core/tests/entry_row_faer.rs::...]
      DeviceOpenBLAS:
        support: supported
        evidence: [rust_test:rstsr-core/tests/entry_row_openblas.rs::...]
      DeviceCuda:
        support: not_tested
  - id: rstsr-core::tensor::linalg::eigh#generalized
    api: rstsr_core::tensor::linalg::eigh
    label: "rt::linalg::eigh((&a, &b))"
    form: generalized
    lifecycle: active
    conditions: [feature:linalg, order:row_major]
    cells:
      DeviceFaer: {support: not_supported, reason: no-generalized-eigen-faer}
      DeviceOpenBLAS: {support: supported, evidence: [rust_test:...]}
      DeviceCuda: {support: not_tested}
```

The flat CSV export should be one row per (id, condition, backend), with no
pivot ambiguity:

```csv
id,label,condition,backend,support,evidence,reason,lifecycle
rstsr-core::tensor::linalg::eigh#standard,eigh(&a),feature=linalg;order=row_major,DeviceFaer,supported,rust_test:...,,active
rstsr-core::tensor::linalg::eigh#generalized,"eigh((&a, &b))",feature=linalg;order=row_major,DeviceFaer,not_supported,,no-generalized-eigen-faer,active
```

Manifest fields should include at least: `schema_version`, snapshot
version/commit/date, feature set, reference pins, the complete status enum
(with definitions), generator name/version, row/cell counts, and a checksum of
the exported JSON/CSV. JSON should carry the same record plus machine IDs and
evidence objects; do not make JSON a differently named copy with different
facts.

**Validation rules (CI):**

- Every row has a stable `id` and an `api` that resolves; display labels may
  change without changing IDs.
- Every cell has an explicit status token; no blanks, dashes, glyphs, or
  unknown enum values. `not tested`/`not applicable` are first-class values.
- `supported`/`partial`/`emulated` require evidence or an explicit reviewed
  exemption; `not supported` requires a reason; `deprecated` requires
  since/replacement. `not applicable` requires a documented scope rule.
- Every generated Markdown table has the same number of cells per row and a
  header row; the renderer refuses to emit a matrix that violates the schema.
- Every table rendered in the book/docs.rs is compared against the generated
  snapshot in CI; hand edits to generated blocks fail. This mirrors SciPy's
  single-source metadata and RSTSR's own triad principle.
- `not applicable` cells are not in coverage percentages; `not tested` is
  reported separately. Do not default missing metadata to unsupported.

**What to generate, without assuming an AI product requirement:** the value is
consistency, testability, and search/tooling. Useful companions are the
capability CSV/JSON, the difference-registry JSON export, and a generated
book index of rows with anchors. An `llms.txt`-style file is optional and not
required by this research. The one canonical home of a capability fact should
be the registry; prose pages may summarize and link, not duplicate.

## 6.6 RSTSR table templates

All examples below are illustrative **templates**, not a capability audit of
RSTSR; status values are placeholders unless a cited RSTSR page already states
the fact. Examples use GFM pipe tables; for published HTML, the renderer should
add `<caption>` and `scope` markup (see §6.3).

### (a) Function device/backend support

Use in the book's generated reverse index or as a per-function docs.rs block.
Rows are overload forms, columns are device families. Split columns by family
when more than about four devices are shown. Put limits in the linked form
record or a separate Notes table rather than cramming them into status cells.

```markdown
**Table A1. Backend support for `eigh`** — RSTSR 0.11.0-alpha.1 snapshot;
feature `linalg`; device default order row-major. Values are illustrative.

Legend: `supported` = implemented and evidenced; `partial` = see form record;
`not supported` = deliberately unavailable; `not tested` = no evidence yet.

| Form key | Call form | DeviceFaer | DeviceOpenBLAS | DeviceCuda |
| --- | --- | --- | --- | --- |
| `eigh.standard` | `eigh(&a)` | supported | supported | not tested |
| `eigh.generalized` | `eigh((&a, &b))` | not supported | supported | not tested |
```

Then: “Complete matrix: [Functions × devices](…generated page…). Machine
record: `capabilities.csv` (snapshot …). Evidence and limits: form records.”

Why this is better for a human scan: the device subject and each form are
named; the legend is local; no glyph decoding; a reader can see that the
generalized form is the constraint rather than a vague “linalg differs by
backend.” Why it is better for an agent: the row keys are stable, the status
tokens are explicit enums, there are no blank cells or merged headers, and the
table can be regenerated from the flat CSV. Compared with the current prose
info box and the cheat-sheet footnote
(`R:book/docs/numpy-cheatsheet.mdx:445-459`;
`R:book/docs/for-numpy.mdx:43`), it makes the fact queryable and versioned.

For a reverse index, the same data is generated as:

```markdown
| Function key | DeviceFaer | DeviceOpenBLAS | DeviceCuda |
| --- | --- | --- | --- |
| `tensor::linalg::eigh` | partial | supported | not tested |
```

where `partial` in that overview is a link to the forms table above, not a
substitute for it.

### (b) NumPy / Array API / RSTSR correspondence and intentional differences

Separate the correspondence from the support matrix. Pin the reference versions
in the caption/lead-in; put the exact calls in cells; put the classification in
a dedicated column; link detailed differences to the registry.

```markdown
**Table B. NumPy 2.5.2 / Array API 2024.12 / RSTSR 0.11.0-alpha.1 correspondence**
(illustrative excerpt)

| Row key | NumPy call | Array API name | RSTSR call | Parity |
| --- | --- | --- | --- | --- |
| `transpose` | `np.transpose(a, axes)` | `permute_dims(x, axes)` | `rt::transpose(&a, axes)` | aligned |
| `reshape` | `np.reshape(a, shape)` | `reshape(x, shape)` | `rt::reshape(&a, shape)` | changed: default order |
| `einsum` | `np.einsum(...)` | not in standard | not implemented in `rstsr-core` | missing |
```

Define the parity tokens outside the table: `aligned`, `alias`, `changed`
(link the difference record), `missing`, `extension`, and `not in standard`
(only for the Array API column). Use “no NumPy analogue”/“no RSTSR
counterpart” for absence in a correspondence column; never let `Not
applicable` stand for “missing”. Why better than the current
`NumPy | RSTSR | Description` shape: one call per cell, no blank reuse, no
mixing of description with difference classification, version pins in the
caption, and a stable key that joins to the difference registry. This makes
intentional differences first-class instead of burying them in prose or
footnotes.

### (c) Overload / parameter forms

Keep `# Overloads Table` as the exhaustive signature list unless the API policy
changes (`R:rstsr-agents/skills/api-doc-conventions/SKILL.md:350`); use this
table for the behavior slice that users compare. Group by output type in
headings, not merged cells. Collapse equivalent input spellings only when
behavior is identical, as the policy already requires.

```markdown
**Table C. `asarray` overloads that return an owned `Tensor`** (excerpt;
row-major default; see the API page for complete signatures)

| Form key | Call form | Result type | Input ownership / copy |
| --- | --- | --- | --- |
| `asarray.vec.device` | `asarray((Vec<T>, device))` | `Tensor<T, B, IxD>` | moves the vector; no copy |
| `asarray.vec.shape` | `asarray((Vec<T>, shape, device))` | `Tensor<T, B, D>` | moves the vector; shape decides layout |
| `asarray.vec.layout` | `asarray((Vec<T>, layout, device))` | `Tensor<T, B, D>` | moves the vector; explicit layout |
```

Why better: every distinct behavior is a row, so `partial` does not hide which
overload is missing; the accepted call form, result type, and copy behavior are
separate columns; the `Form key` can equal the cheat-sheet test ID, satisfying
RSTSR's stable-ID triad. For huge signature inventories, generate the full
bullet list and this behavior table from the same registry rather than hand
maintaining both. Avoid lists or `<br>` inside cells (the current
`reshape` ownership table has multi-fact cells and blank repeated labels;
`R:rstsr-core/src/tensor/manipulation/reshape.rs:986-1001`).

### (d) Row-major versus column-major behavior

This is a stable semantic rule, not a volatile capability matrix. Keep one
canonical home on the order-semantics page and link from function notices, as
the API policy already intends. Adapt the existing table with explicit row keys
and a scope sentence:

```markdown
**Table D. Effects of the device default order** — operations listed here
consult `device.default_order()` when the caller does not pin an order.

| Row key | Situation | RowMajor default | ColMajor default |
| --- | --- | --- | --- |
| `order.creation.shape` | Shape-driven creation (`zeros`, `ones`, `asarray` with shape) | C-contiguous result | F-contiguous result |
| `order.reshape.copy` | `reshape` family when a copy is required | copy into C-contiguous | copy into F-contiguous |
| `order.broadcast` | Broadcasting (element-wise ops, `assign`, `broadcast_to`) | aligns from the last axis | aligns from the first axis |
```

Keep the existing follow-up sentence that layout-only manipulations and
element-wise result values are unaffected
(`R:rstsr-core/src/docs/order_semantics.md:42-48`). Why better: the row keys
and explicit conditions make the table extractable; the single canonical home
prevents drift; the wording distinguishes “device default order” from C/F
contiguity. Use `not applicable` only if an exhaustive matrix includes rows
where order truly has no meaning; otherwise omit those rows and state the
exclusion in prose.

### (e) Audience / documentation/table map

Use this as a page in the book's contributor or documentation guide, not as a
user-facing table. It gives each fact one canonical home and points agents and
maintainers to the right artifact.

```markdown
**Table E. Where each table question is answered** (proposal)

| Question / audience | Human home | Machine home | Source of truth |
| --- | --- | --- | --- |
| Which NumPy call maps to which RSTSR call? (newcomer, migrator) | cheat-sheet table + difference report | `differences.json` | `numpy_differences.md` + correspondence registry |
| Does this form work on my device? (API user) | per-function `# Device support` block; generated function × device page | `capabilities.csv` | device-support registry |
| What does row-major/column-major change? (learner) | order-semantics page plus per-function one-liners | stable row IDs in the same registry or test claim | order-semantics contract |
| Which forms/parameters accept which inputs? (API user) | API docstring `# Overloads Table`; behavior table | overload/form records | source signatures + overload registry |
| Which capability is untested or missing? (maintainer, agent) | generated coverage page | `capabilities.csv` + `manifest.json` | CI/test evidence |
```

Why better: it prevents hand-written capability claims from multiplying across
pages, tells the agent which artifact to query, and makes explicit that
docs.rs pages carry the local answer while generated pages carry exhaustive
lists. It also maps to RSTSR's existing three-layer difference scheme
(`R:rstsr-agents/skills/api-doc-conventions/SKILL.md:397-415`) and triad.

## 6.7 Common failure modes in inspected docs

1. **Blank cells reused as “same as above”.** RSTSR's cheat sheet leaves the
   NumPy cell empty for variant calls (`R:book/docs/numpy-cheatsheet.mdx:55-56,
   118-121, 196-197, 285-290`), while the same file uses `No equivalent` for
   absence. GOV.UK and Microsoft say not to leave empty cells. An extractor
   cannot distinguish “same subject as previous row” from “no entry”, “not
   applicable”, or a spreadsheet blank. Fix: repeat the key or use a `Group`
   column with explicit values on every row; do not use blanks as grouping.
2. **Blank as a status value.** The RSTSR Array API legend says “blank: Will be
   implemented in future” (`R:rstsr-core/src/docs/array_api_standard.md:3-15`),
   and blank cells also occur in the `implementation` column of `D` rows
   (`R:rstsr-core/src/docs/array_api_standard.md:43-44`). The same character
   means “future work” in one column and “no implementation” in another. Fix:
   explicit `planned`/`not supported`/`not applicable` tokens; never blank.
3. **“Not tested” becomes unsupported by default.** SciPy's module percentages
   treat functions missing an `xp_capabilities` decorator as unsupported and
   notes the limitation in a comment
   (`SP:scipy/_lib/_array_api_docs_tables.py:290-293`); the per-function legend
   separately says blank = “not currently documented”
   (`SP:doc/source/array_api_capabilities_table.py:144-150`). The tables are
   honest only if both statuses are understood. Fix: explicit `not tested` and
   denominators that separate it.
4. **“Not yet” and “never” collapse into one marker.** CuPy's preamble defines
   `-` as “implementation is not provided yet”
   (`CP:docs/source/reference/comparison.rst:6-8`), while its generated
   footnotes include permanently unsupported cases (GPU-incompatible string
   dtypes, endianness, functions deprecated in NumPy) with no uniform
   distinction of planned vs permanent (`CP:docs/source/_comparison_generator.py:127-144`).
   Fix: explicit `planned` vs `not supported` and a reason; don't encode all
   absence as one dash.
5. **One cell carries multiple dimensions.** CuPy's “Not supported as it has
   been deprecated in NumPy” mixes lifecycle and capability; PyTorch's
   `[^shell]` footnote applies a blanket “limited op and backend support” to
   many dtypes instead of per-operation facts
   (`PT:docs/source/tensor_attributes.md:63`). Fix: separate capability,
   implementation path, evidence, and lifecycle (see §6.5).
6. **Footnote-only essential information.** RSTSR puts stride units and pointer
   offset semantics in cheat-sheet footnotes
   (`R:book/docs/numpy-cheatsheet.mdx:78-79`) and the generalized-eigen backend
   restriction in a footnote (`R:book/docs/for-numpy.mdx:43`). PyTorch's live
   Markdown `tensor_attributes.md` retains `[4]`/`[2]` markers but drops all
   footnote definitions from the page (verified 2026-12-16 at
   `https://docs.pytorch.org/docs/stable/tensor_attributes.md`). Fix: Notes
   column or visible parenthetical; footnotes only for non-essential
   provenance, defined immediately after the table.
7. **Merged/multi-level headers not representable in Markdown.** PyTorch's
   distributed backend table uses two header rows and nine columns in RST
   (`PT:docs/source/distributed.md:38-70`); its published Markdown sibling
   reduces the table to 5 columns and turns the second header row into a data
   row (`| Device | CPU | GPU | CPU | GPU |`), with an unexplained `?` glyph
   (`https://docs.pytorch.org/docs/stable/distributed.md`, verified live).
   This is both an accessibility and extraction failure; GFM has no
   col/rowspan. Fix: flatten headers or split the matrix by backend family.
8. **Giant hand-maintained matrices drift.** xtensor's NumPy table maps
   `np.nancumprod` to `xt::nancumsum` and links the wrong NumPy entry
   (`XT:docs/source/numpy.rst:554-557`), and has blank cells for absent
   counterparts (`XT:docs/source/numpy.rst:635,678`). The table is maintained by
   hand and has no tests. Fix: source the matrix from a registry with
   round-trip tests; at minimum lint row integrity and review it against
   introspection.
9. **Status glyphs/letters with page-level legends.** RSTSR's Y/C/P/D/T/Fixed/
   blank status codes are defined only at page top; SciPy's per-function table
   uses ✅/⛔/n/a with the legend on a different page; NumSharp uses ✅/❌ with
   no local legend (`NS:docs/website-src/docs/array-api-standard.md:144-150`).
   WCAG 1.4.1 forbids color as the only meaning, and symbols without a local
   legend are not self-contextualizing. Fix: words in cells or a legend
   directly attached to every table; machine values always words.
10. **Blank first header cell / unnamed row subject.** NumPy's random-timing
    CSV tables have an empty first header (`NP:doc/source/reference/random/performance.rst:51-58`),
    and the SIMD “Implies” column has a blank cell
    (`NP:doc/source/reference/simd/build-options.rst:118-124`). The numeric
    data is readable with the prose, but extraction cannot name the row
    dimension. Fix: name every header; explicit value for every cell.
11. **Tables used where lists or indented lists are clearer.** CuPy's dtype
    page uses headerless `csv-table` blocks for one-column-ish function lists
    with occasional two-cell descriptions
    (`CP:docs/source/reference/dtype.rst:17-57`); NumPy's MATLAB page has a
    table with no header row (`NP:doc/source/user/numpy-for-matlab-users.rst:20-60`).
    Google and Microsoft both say use lists when the data is not truly
    two-dimensional. Fix: reserve tables for rows with at least two attributes;
    otherwise use lists; never use an effectively headerless table for
    machine-extracted data.
12. **Merged-cell-like reuse inside a table.** The RSTSR `reshape` ownership
    table uses blank repeated labels and multiple facts/`<br>` in single cells
    (`R:rstsr-core/src/tensor/manipulation/reshape.rs:991-1001`). A human can
    track the blocks; an extractor loses the function/ownership association.
    Fix: one row per (function, input form, output form, clone condition), or
    add a `Group` column on every row; avoid `<br>` lists.
13. **Context stored as a data row.** The RSTSR cheat-sheet table has an
    “Assuming:” row with only two cells under a three-column header
    (`R:book/docs/numpy-cheatsheet.mdx:116`); GFM silently pads the missing
    cell. This is really a caption/lead-in, not a data row. Fix: move
    assumptions to the caption/lead-in or a scope line; never mix setup text
    into data rows.
14. **Volatile percentages and support facts duplicated across pages.**
    NumSharp's Array API page still says “Coverage: 81%”/“~75%” and “We support
    12 of 14 types. Missing: complex64 and complex128”
    (`NS:docs/website-src/docs/array-api-standard.md:118,220,244`), while its
    dtype page lists `Complex complex128` as supported
    (`NS:docs/website-src/docs/dtypes.md:28`) and its compliance page says the
    old hand-maintained “74% Array API coverage” claim was removed because it
    became stale (`NS:docs/website-src/docs/compliance.md:219-221`). The
    generated dashboard is described as the exhaustive inventory
    (`NS:docs/website-src/docs/compliance.md:568`). Fix: one generated source,
    one snapshot, no hand-written percentages; generated pages referenced by
    stable URL/revision.
15. **Table source and accessible HTML disagree.** GFM/rustdoc Markdown tables
    provide no `<caption>` and no row-header `<th scope="row">`; if the HTML is
    generated by a Markdown renderer only, the first column of a capability
    matrix will be `<td>` cells. RSTSR's GFM tables will not get row-header
    markup from the renderer. Fix: generated HTML
    for published matrices or a Docusaurus component that adds caption/scope;
    keep the CSV/JSON as the source and do not hand-write two versions.

# 7. Wording and language conventions

The authoritative guidance relevant to table wording:

- **Introduce every table with a complete sentence** describing its purpose;
  end with a colon if the table follows immediately, otherwise a period; don't
  put a table in the middle of a sentence; refer to “the following/preceding
  table,” not direction words (Google “Tables”; Microsoft: the introduction
  should be a complete sentence ending with a period, not a colon).
- **Headers:** sentence case, short, no final punctuation or ellipses; make
  them specific and parallel; don't write a header that forms a complete
  sentence with every cell; don't style a header only by font/color/background
  (Microsoft; Google; GOV.UK says headings must be accurate, unique, and
  capitalized).
- **Cell text:** concise and parallel; one item per cell, no line breaks (GOV.UK
  and Microsoft); sentence-case capitalization in cells; use end punctuation
  only for complete sentences; use code formatting for calls/types (Microsoft;
  Google).
- **Empty/absent:** use `Not applicable` or `None` (Microsoft) and “no data” or
  “not applicable” (GOV.UK), but define which is used. For RSTSR, prefer the
  more precise controlled vocabulary in §6.2.
- **Status wording must be literal:** `not supported`, `not tested`,
  `not applicable`, `partial`, `emulated`, `planned`, `deprecated` as defined
  in §6.2. Don't write “unavailable” or “unsupported” when you mean untested.
  Don't use “currently” as a substitute for a snapshot; include version/date.
  Avoid promises such as “will be implemented”; link a tracker if a plan is
  the point.
- **Footnotes:** Google says avoid footnotes; if needed, place them immediately
  after the table. Use a Notes column for load-bearing caveats. Don't use a
  bare `?`, `-`, `n/a`, or `No equivalent` without a legend.
- **Units:** state them in the header/caption, not only in prose far above or
  below. NumPy's random-timing lead-in is a model (“time in ns to produce 1
  random value”).
- **Links:** use meaningful link text, not bare “here”; link the identifier or
  the difference record. Avoid long URLs in cells; they hurt scanning and
  extraction. Google's general link guidance and W3C's link-purpose guidance
  apply inside tables too.
- **Provenance:** say where numbers come from and when they were measured. This
  is also a RSTSR documentation policy concern (`api-doc-conventions` states
  the difference registry is the source and the published report mirrors it).
- **Titles:** table titles are sentence case, not full sentences; use a noun
  phrase such as “Backend support for `eigh`”, not “This table shows…”.

# 8. AI-agent affordances

Observed agent-facing table behavior:

- **Machine-readable companions exist where tables are generated.** NumSharp's
  coverage CSV/JSON/manifest has stable ids, evidence, scope, and counting
  rules (`NS:coverage/README.md:114-121, 187`); SciPy's capability metadata is
  shared between pytest and documentation
  (`SP:scipy/_lib/_array_api.py:858-949`); CuPy's comparison table is generated
  but exports no data file. NumPy, PyTorch, xtensor, and ndarray have no
  machine-readable capability table.
- **Markdown sibling pages lose table semantics.** PyTorch's published
  `tensor_attributes.md` drops footnote definitions and its
  `distributed.md` flattens a two-level header into a data row (verified live
  2026-12-16). A Markdown sibling that agents prefer is therefore not a
  faithful table source unless the converter is tested.
- **Stable IDs and stable anchors are the main join mechanism.** RSTSR's
  cheat-sheet triad explicitly names the Markdown page section/anchor, the Rust
  test `fn <id>()`, and the Python reference block
  (`R:rstsr-agents/skills/api-cheatsheet-conventions/SKILL.md:43-55`). The
  rendered rows currently have no IDs, and the Markdown is prose not executed,
  so an agent cannot join a row to its test without a convention. Giving every
  row a stable `Row key` (or a hidden column/anchor plus a sidecar) is the
  single highest-value change for extraction.
- **RSTSR's docs.rs surface is the API-facing one.** It has stable rustdoc item
  anchors and doctests, but tables in docstrings are few (53 pipe-table lines
  across five rustdoc source files in `rstsr-core/src` at this revision). A
  generated per-function support table would be a new, highly valuable surface
  for an agent reading a docs.rs page without the book.
- **Absence of a capability/status export** is a gap; `numpy_coverage.csv` is a
  test-coverage registry with statuses `transferred|partial|todo|not-applicable`,
  not a user-facing device capability table, and `numpy_differences.md` is the
  difference registry. Both are good precedents but should not be duplicated
  ad hoc.

**[Rec]** Keep the canonical machine record as YAML/CSV/JSON in the repository
and generate (i) a compact per-function docs.rs block, (ii) a book reverse
index, and (iii) a row index with stable URLs. The primary motivation is
testability and consistency, not an AI product. If a future `llms` export is
desired, generate it from the same artifacts and test that table footnotes,
legends, and row IDs survive into Markdown.

# 9. Transferable design choices for RSTSR

### Borrow

- **Lead-in/legend practice:** PyTorch's sparse table lead-in defines every
  notation before use; NumPy's `norm`/`quantile` lead-ins and post-table scope
  sentences; Microsoft/GOV.UK/Google's complete-sentence introductions and
  caption/title rules. Use them for every RSTSR capability table and every
  table that has a risk of being extracted alone.
- **Per-function generated capability block plus aggregate page:** the SciPy
  pattern (metadata shared with tests; tiny per-function table; generated
  module pages). It directly fits RSTSR's docs.rs plus book split.
- **Separate availability/behavior/evidence dimensions:** NumSharp's compliance
  page and coverage README; its manifest and CSV/JSON/summary contract. Use this
  to keep `not tested` separate from `not supported` and to make snapshots
  explicit.
- **In-place local rules:** GOV.UK/Microsoft no blank cells/no merged cells; W3C
  caption and header scoping; Google don't merge cells, avoid footnotes; GFM
  constraints. These are cheap wins in existing RSTSR tables.
- **RSTSR's own strengths:** the stable-ID triad, `numpy_differences.md` anchors
  and tags, the self-containment rule for docs.rs, and the `doc_draft`-first
  test provenance. Extend rather than replace them.

### Adapt

- **Use words, not glyphs/dashes, in canonical cells.** Glyph or letter
  statuses may be rendered as a short human aid if a local legend exists, but
  the source and machine export use the tokens in §6.2. `blank` must never be a
  status.
- **Generate the accessible HTML and the machine record from the same
  registry.** Keep Markdown fragments for docs.rs/book prose, but for key
  matrices generate `<table>` with `<caption>` and `<th scope>` (Docusaurus
  MDX/rustdoc raw HTML) rather than relying on GFM defaults. Do not maintain
  two hand-authored versions.
- **Make conditions explicit in table scope, not columns.** RSTSR's default
  order is device-configurable; feature flags (`linalg`, `faer`, `openblas`,
  device crates) change availability. Keep a `conditions` field and split
  tables when conditions diverge, instead of adding “row-major?” and
  “col-major?” columns.
- **Put stable row IDs in rendered tables where the table is generated.** For
  hand-written small tables, use the fully qualified API name plus a short form
  suffix; for generated rows, use the schema ID. Ensure the same ID names the
  test and any machine row.
- **Treat `not tested` as a first-class result with an explicit evidence gap
  and separate count.** Do not let an unimplemented/undocumented cell count as
  unsupported. If showing percentages, report coverage scope and evidence
  explicitly; prefer counts.
- **Move RSTSR's device caveats out of prose and footnotes into a compact
  per-function block** while keeping the full matrix generated. Use the
  self-contained docs.rs rule: a docs.rs reader should not need the book to
  understand the current function's limits; the full matrix is an enrichment.
- **Version/snapshot the table.** Use the release/version at build time, not
  the page's stale metadata; put it in the caption/lead-in and manifest.
- **Split by audience:** API users get the local form × device table; book
  readers get the generated reverse index; maintainers/agents get CSV/JSON +
  evidence. This is the SciPy/NumSharp separation adapted to RSTSR.

### Do not copy

- Do not copy blank-cell reuse from the RSTSR cheat sheet or blank-as-future
  from `array_api_standard.md`; those are the clearest extraction failures in
  the current RSTSR pages.
- Do not copy the merged-cell-like ownership table or multi-fact cells; split
  rows and use Notes columns.
- Do not copy NumPy/CuPy/PyTorch/xtensor conventions that rely on
  parenthetical legends, glyphs, dashes, unexplained `?`, footnote-only
  caveats, or merged headers. In particular, do not reproduce a large
  two-header matrix in Markdown.
- Do not copy hand-written coverage percentages into prose or duplicate a
  generated inventory on several pages. NumSharp's stale Array API page and
  xtensor's drifted table are concrete warnings.
- Do not copy the "table-as-list" pattern (headerless csv-tables or tables with
  no header) for machine-read facts.
- Do not fill `N/A` for every absence. Use explicit `not applicable` only for
  conceptual exclusion; use “no analogue”/“not in standard” in correspondence
  contexts; use `not supported` for an expected but unavailable capability.
- Do not put the whole function × device matrix into docs.rs as one huge table;
  embed the small self-contained block and link the generated full matrix and
  CSV/JSON.

### Priority for RSTSR

1. Add a versioned capability registry and per-function/`# Device support`
   block generated from it; make the evidence/test link part of the record.
2. Replace blank-cell/status ambiguities in the existing cheat sheet and
   Array API status tables with explicit tokens and stable row keys; add local
   legends and version/snapshot lines.
3. Generate the book's function × device reverse index and its CSV/JSON
   companion; split by operation family and device family; make `not tested`
   explicit and separate from unsupported.
4. Fix the existing ownership/`Assuming:` rows and add a CI table lint for cell
   counts, header rows, empty cells, pipes/escaping, and generated-block drift.
5. Add the table rules in §6.1/§6.3 to `doc-guide.mdx` and the API policy so
   new tables are authored correctly; revisit whether RSTSR's `# Overloads
   Table` becomes a real table or remains the signature bullet list.

# 10. Evidence and citations

### Library sources

| Source | Revision | Paths / URLs |
| --- | --- | --- |
| RSTSR | `ee3caaab5c7c8d9d8df8fe1d2a64ae7722bf437c` | `R:book/docs/*.mdx`; `R:rstsr-core/src/docs/*.md`; `R:rstsr-core/src/tensor/**`; `R:rstsr-agents/skills/api-doc-conventions/SKILL.md`; `R:rstsr-agents/skills/api-cheatsheet-conventions/SKILL.md`; `R:rstsr-core/tests/tracking/` |
| NumPy | `48fecee5453aa1d31e6b79dcb3969dc1a6d1a891` (v2.5.2) | `NP:doc/source/...`; `NP:numpy/...` |
| SciPy | `791ccf2df0947f370849fb3fe567420fe06a8390` | `SP:scipy/_lib/_array_api.py`; `SP:scipy/_lib/_array_api_docs_tables.py`; `SP:doc/source/array_api_capabilities_table.py`; `SP:doc/source/dev/api-dev/array_api.rst` |
| CuPy | `8f7a35d1613d06cc1d885b92a80750d9bc817805` | `CP:docs/source/reference/comparison.rst`; `CP:docs/source/_comparison_generator.py`; `CP:docs/source/reference/dtype.rst` |
| PyTorch | `d3c95b826330be0e72f45328fe9a9453166763c2` | `PT:docs/source/tensor_attributes.md`; `PT:docs/source/sparse.md`; `PT:docs/source/distributed.md`; `PT:docs/source/notes/xpu.md`; `PT:docs/source/backends.md`; live Markdown at <https://docs.pytorch.org/docs/stable/tensor_attributes.md> and <https://docs.pytorch.org/docs/stable/distributed.md> (checked 2026-12-16) |
| xtensor | `eb899eab6b11cffb8bd3fd1efa4873ec3b4137c3` | `XT:docs/source/numpy.rst` |
| ndarray | `53df84ade302c5d4d49b91aa6e4a18d252d26cc2` | `ND:src/lib.rs`; `ND:README*`; no Markdown/RST table syntax found in `src/`/README by grep at this revision |
| NumSharp | master `686d0e6da0feb6e5c47d588a3c8d3910129cd372` (latest release v0.81.0) | <https://github.com/SciSharp/NumSharp> docs at `docs/website-src/docs/{dtypes,compliance,array-api-standard,coverage-support-dashboard}.md`; `coverage/README.md`; docs site <https://scisharp.github.io/NumSharp/docs/> |

### Guidance sources (accessed 2026-12-16)

- W3C WAI, “Tables Tutorial” and subpages “Caption & Summary” and “Tips and Tricks”: <https://www.w3.org/WAI/tutorials/tables/>, <https://www.w3.org/WAI/tutorials/tables/caption-summary/>, <https://www.w3.org/WAI/tutorials/tables/tips/>.
- W3C WCAG 2.2 Understanding, SC 1.3.1 Info and Relationships and SC 1.4.1 Use of Color: <https://www.w3.org/WAI/WCAG22/Understanding/info-and-relationships.html>, <https://www.w3.org/WAI/WCAG22/Understanding/use-of-color.html>.
- GOV.UK Design System, “Table”: <https://design-system.service.gov.uk/components/table/>; GOV.UK content design guidance, “Tables”: <https://www.gov.uk/guidance/content-design/tables>.
- Microsoft Writing Style Guide, “Tables”: <https://learn.microsoft.com/en-us/style-guide/scannable-content/tables>.
- Google developer documentation style guide, “Tables”: <https://developers.google.com/style/tables> (content verified via <https://developers.google.cn/style/tables> because the main host timed out); “Write accessible documentation”: <https://developers.google.cn/style/accessibility>.
- GitHub Flavored Markdown Spec §4.10, “Tables (extension)”: <https://github.github.com/gfm/#tables-extension->.
- The rustdoc book, “How to write documentation” (Markdown/tables/footnotes/smart punctuation): <https://doc.rust-lang.org/stable/rustdoc/how-to-write-documentation.html>.

### Evidence limitations

- I did not edit RSTSR or any reference checkout; no builds were run for this table study. Table counts (for example the 53 pipe-table lines in `rstsr-core/src` docstrings) are grep results from the revisions above.
- NumSharp's local checkout was unusable (`.git` only, invalid HEAD); its docs were fetched through the GitHub API at the pinned commit and the published docs site. Its generated dashboard content is read from the checked-in docs source at that commit.
- RSTSR's current actual device capability is **not** audited here; all status values in the templates are illustrative. The observation that `rstsr-cuda` exists while the book describes CPU backends is a source comparison, not a claim about which operations CUDA implements.
- Some style-guide text was quoted from the official pages as fetched; Google was reached through its China-domain mirror. The direct Google pages timed out from this host on the access date, so the exact wording should be rechecked if a normative quotation is needed.
- Accessibility conclusions are based on the cited WAI/WCAG requirements and on GFM/HTML semantics; no screen-reader or automated accessibility audit was performed.

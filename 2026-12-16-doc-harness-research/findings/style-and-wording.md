**Documentation wording and language standards for RSTSR — findings**

Scope note: this is the cross-cutting style study for the RSTSR documentation
harness, not one of the seven library profiles. It compares the primary
language authorities that should govern the two RSTSR publication surfaces
(the Docusaurus book and rustdoc on docs.rs). Recommendations are labelled as
such; local observation is separated from external rule. Nothing in any RSTSR
checkout was edited. Local citations use `RS:` for
`~/rstsr_pack/rstsr` at `ee3caaab5c7c8d9d8df8fe1d2a64ae7722bf437c`,
`NP:` for `~/Git-Others/numpy` at `48fecee545` (2.5.2 release prep), and
`SP:` for `~/Git-Others/scipy` at `791ccf2df0`. External web sources were
accessed 2026-12-16.

# 1. Snapshot

- **Task date and authority checkout.** 2026-12-16; RSTSR `ee3caaab`. Book
  source is `RS:book/` (Docusaurus MDX with English and zh-hans locales,
  per `RS:book/dev/doc-guide.mdx:33-38`); API docs are rustdoc docstrings
  in `RS:rstsr-core/src/` published on docs.rs (brief, and
  `RS:rstsr-agents/skills/api-doc-conventions/SKILL.md:8-11`).
- **The local policy that is in force.** `api-doc-conventions` is the
  single source of truth for `rstsr-core` docstrings. It mandates present
  tense and third person (`RS:.../SKILL.md:45-46`), fixes the full-tier
  section order (`:132-181`), requires an `# Overload List` for every
  overloaded anchor (`:324-356`), requires `# Notes of API accordance`
  when a NumPy/Array-API/PyTorch counterpart exists (`:372-395`), and says
  headings are sentence-case (`:436-438`). It is a rustdoc-only policy.
- **The book has no prose style guide.** `RS:book/dev/doc-guide.mdx`
  covers metadata, i18n, code-embedding, tested output, and the
  no-warning build rule (`:39-62`, `:64-143`, `:162-187`) but contains no
  rule for voice, person, tense, headings, or normative language. The
  user pages visibly work in an older, informal register
  (`RS:book/docs/warning.mdx:11-20`, `:39-49`;
  `RS:book/docs/why-rstsr.mdx:13`, `:58`;
  `RS:book/docs/for-numpy.mdx:16`).
- **Authority set for this study.**

| Authority | Version examined | What it governs here |
|---|---|---|
| NumPy contributor docs, "Documentation style" | local `48fecee545`; `NP:doc/source/dev/howto-docs.rst:159-216` | User Guide follows Google developer style; docstrings follow the numpydoc standard; four documentation types from Diátaxis (`:88-97`) |
| numpydoc style guide | manual v1.11.1.dev13+g7755948ba, <https://numpydoc.readthedocs.io/en/latest/format.html> | Docstring section vocabulary, summary line, Notes/See Also/Raises discipline |
| PEP 257 | active; last modified 2024-04-17, <https://peps.python.org/pep-0257/> | Python docstring one-line summary convention (imperative mood) |
| Python Developer's Guide, "Style guide" | last updated 2026-12-10, <https://devguide.python.org/documentation/style-guide/> | Language style for prose, type naming, Diátaxis roles, affirmative tone, links |
| SciPy doc contributor guide | local `791ccf2df0`; `SP:doc/source/dev/contributor/rendering_documentation.rst:109-130` | "Use 'must', not 'should'" for required parameter conditions |
| Rust RFC 1574, "More API documentation conventions" | <https://rust-lang.github.io/rfcs/1574-more-api-documentation-conventions.html> | Rust API summary sentence, type naming, module vs type docs, standard headings |
| Rust API Guidelines, "Documentation" | <https://rust-lang.github.io/api-guidelines/documentation.html> | Errors/Panics/Safety, examples, inter-item links (C-FAILURE, C-EXAMPLE, C-QUESTION-MARK, C-LINK) |
| The rustdoc book, "How to write documentation" | <https://doc.rust-lang.org/rustdoc/how-to-write-documentation.html> | First-line summary reuse, Panics, examples, warning block, type system vs prose |
| Microsoft Writing Style Guide | pages cited in §10 | Second person, indicative/imperative mood, present tense, procedures, sentence-case headings, reference-article anatomy, code examples, bias-free language |
| Google developer documentation style guide | pages cited in §10 | User-doc style: second person, active voice, present tense, headings, procedures, notices, tables, links, code font, API reference comments, future/timeless/inclusive language |
| Diátaxis | <https://diataxis.fr/> | The tutorial / how-to / reference / explanation split and the language of each |
| W3C WAI | pages cited in §10 | Plain language, headings, link text, tables, reading level |

- **Retrieval limitation.** `developers.google.com` could not be reached
  directly from this host (HTTP fetches timed out; `web.archive.org` was
  also unreachable). Google quotations below are from search-result
  extracts of the cited pages on 2026-12-16, with the page URLs cited.
  Microsoft, W3C, Diátaxis, rustdoc, Python, RFC, and numpydoc pages were
  fetched directly. Local NumPy, SciPy, and RSTSR files were read at the
  commits above.
- **Headline for the synthesis (interpretation).** For the two RSTSR
  surfaces the evidence supports a split, not one uniform voice:
  - API docstrings: keep the local **third-person singular present
    indicative** summary rule; it is explicit in Rust RFC 1574
    ("Returns" not "Return") and the Google API-reference-comment examples
    also use third person ("Adds…", "Returns…"). The contrary rule is
    specifically the Python/NumPy docstring convention (PEP 257, numpydoc),
    not a universal style rule.
  - Book narrative: **second person + imperative** for how-to procedures;
    "we" only as the tutorial's tutor/learner voice, which Diátaxis
    explicitly prescribes; **third person facts** for reference.
  - Across both: present tense, active voice, "must" over "should", no
    future promises, sentence-case headings, code font for identifiers and
    types, and meaningful link text.
  - The local policy needs clarification at three seams (§7.7): converting
    NumPy's imperative summaries when "reusing wording"; the non-idiomatic
    `# Notes of API accordance` title; and an internal sentence-case
    exception (`# Overloads Table`, `# Migration Guide`). These are policy
    decisions, not silent edits.

# 2. Information architecture

This is the style counterpart of the library findings' information
architecture: which genre each RSTSR surface is, and therefore which
wording rules apply to it.

- **Diátaxis assignment.** NumPy's contributor guide names Diátaxis for
  its four document types, including tutorials, how-to guides, explanation,
  and reference (`NP:doc/source/dev/howto-docs.rst:88-97`), and the
  Python Developer's Guide does the same and spells out the style
  consequence of each type (`devguide style guide`, "Diátaxis" section).
  The compass reduces it to two axes: action vs cognition, acquisition vs
  application (`<https://diataxis.fr/compass/>`).

| RSTSR surface | Genres it hosts | User need | Wording register (derived) |
|---|---|---|---|
| Docusaurus book, tutorial | `docs/fundamentals/` learning path | acquire skill and confidence | "we" + imperative steps; present; minimal explanation; tested visible output |
| Docusaurus book, how-to | goal-focused pages (e.g. NumPy migration recipes) | get a task done | imperative/conditional imperative; second person; no teaching |
| Docusaurus book, explanation | `why-rstsr`, `order-issue`, ownership concepts | understanding and context | discursive; present for rationale, past for history; may weigh alternatives |
| Docusaurus book, reference | cheatsheets, API indexes, compatibility tables | truth and certainty while working | austere facts; third person present; "must"/"must not"; standard tables |
| rustdoc API docstring | per-item docs on docs.rs | consult the contract of one item, often from a search result | third-person singular present indicative summary; descriptive body; Errors/Panics/Safety; tested Examples |

- **Authorities for the split.** Diátaxis defines reference as
  information-oriented, "austere", requiring "accuracy, precision,
  completeness and clarity", and explicitly separates it from
  explanation/instruction (`diataxis.fr/reference/`). The Python
  developer guide states the consequence for prose: the Language Reference
  "should be factual and succinct… describe rather than to explain";
  tutorials "should be explicit and avoid making assumptions";
  explanations are "naturally more discursive"
  (`devguide.python.org/documentation/style-guide/`, "Diátaxis").
  Python's guide also warns against over-writing reference material:
  "More documentation is not necessarily better documentation"
  (same page, "Economy of expression").
- **How RSTSR currently distributes rules.** The API policy exists for
  rustdoc only. The book's `doc-guide` is a tooling/contribution guide, not
  a prose guide. This mirrors NumPy's two-authority arrangement only
  halfway: NumPy explicitly says "User Guide → Google, with NumPy
  overrides" and "docstrings → numpydoc" (`NP:...howto-docs.rst:164-190`,
  `:195-216`); RSTSR has the docstring authority but not the user-doc
  authority. **Recommendation:** add a book prose-style section/page (or a
  separate user-doc style rule file) rather than stretching the rustdoc
  policy to cover narrative pages; keep the two authorities distinct, as
  NumPy does.
- **One canonical home (recommendation).** Treat item contracts, panics,
  errors, and parameter forms as canonical in rustdoc; treat task sequences
  as canonical in how-to pages; treat design rationale and terminology as
  canonical in explanation pages; treat volatile indexes/capability tables
  in book reference pages with an explicit version/date. This follows
  Diátaxis's "structure mirrors the machinery" and "link to how-to guides,
  explanation and introductory tutorials" (`diataxis.fr/reference/`) and
  the local policy's requirement that a docs.rs reader get a complete
  statement without following a book link (`RS:.../SKILL.md:399-415`). Do
  not duplicate a full per-function contract in the book; if a table
  copies a fact, generate it or stamp its version.
- **Stable headings are part of the IA.** Reference usefulness depends on
  standard patterns (`diataxis.fr/reference/`, "Adopt standard patterns");
  Microsoft requires "predictable headings and structure, and consistent
  wording" for reference documentation
  (`learn.microsoft.com/.../developer-content/reference-documentation`).
  Rustdoc auto-generates heading anchors, so renaming a local heading
  (e.g. `# Notes of API accordance`) changes a stable, linkable name; §9
  flags that cost.
- **Page titles in the book.** Google says headings should "reflect the
  type of content (task-based or conceptual) using bare infinitives for
  tasks and noun phrases for concepts" and be descriptive and unique
  (`developers.google.com/style/headings`); Microsoft asks for
  sentence-style capitalization (`.../scannable-content/headings`). The
  existing book mixes verb-phrase task headings and noun-phrase concept
  headings (e.g. `book/docs/order-issue.mdx:15`,
  `book/docs/for-numpy.mdx:7`), which is compatible if the pattern is
  made systematic.

# 3. Audience path and conceptual load

- **Four reader situations must be planned for.** (1) NumPy/Python users
  carrying a mental model that must be corrected on order, ownership, and
  overloading; (2) Rust programmers new to tensor APIs; (3) Rust
  beginners who do not yet know ownership, traits, and lifetimes as they
  appear in RSTSR types; (4) the docs.rs reader arriving at one item from
  search with no book context. Microsoft's developer-content guidance says
  it is acceptable to assume basic programming concepts and to
  "skip the basic knowledge and focus on technology-specific or
  product-specific information"
  (`learn.microsoft.com/.../developer-content/`). Python's guide requires
  the tutorial to be "explicit and avoid making assumptions about the
  reader's knowledge", while how-to guides "make more assumptions"
  (`devguide.python.org/documentation/style-guide/`, "Diátaxis"). RSTSR's
  audience is not a single "developer": it includes NumPy users and
  learners, so "assume basic programming" is not the same as "assume Rust
  ownership".
- **Path and sequencing observed.** The book already has a sensible
  learning path: installation, creation
  (`book/docs/fundamentals/00-installation.mdx`),
  `01-tensor_creation.mdx`, structure/ownership
  (`02-structure_and_ownership.mdx`), Rust conversion
  (`03-tensor_rust_conversion.mdx`), indexing, arithmetic/broadcasting,
  and common functions. This matches Diátaxis's tutorial obligations:
  show the destination at the start, deliver visible results early and
  often, keep a narrative of the expected, and "ruthlessly minimise
  explanation" (link explanation instead)
  (`diataxis.fr/tutorials/`).
- **One concrete sequencing issue (observation).** The welcome page
  (`book/docs/fundamentals/index.mdx:22-51`) leads with a sample that uses
  `%` as matmul and prints `.layout()` before the tutorial has introduced
  either. The tutorial is allowed to be concrete, but a tutorial should
  only depend on actions, concepts and tools it has exposed
  (`diataxis.fr/tutorials/`, "Obligations of the teacher"); otherwise the
  reader meets unexplained notation in the first hour. Recommended:
  either add a one-line "you will see this again after …" lead-in or move
  the `%`/layout sample after the operator and layout pages.
- **First-hour concept list (recommendation).** Introduce, in this order
  and with plain glosses: tensor; shape/dimension; dtype; storage and
  layout; stride; **view vs owning tensor** (`Tensor` / `TensorView` /
  `TensorMut` / `TensorCow` / `TensorArc`); **order** (row-major,
  column-major, device default order); axes and negative axes; indexing;
  broadcasting; **device** and backend; **overload**; `%` as matrix
  multiplication. Terms not specific to RSTSR (array, dtype, axis) can be
  used at once; terms specific to RSTSR need a definition or a link.
  W3C asks authors to expand acronyms on first use and to consider a
  glossary for terms readers may not know
  (`w3.org/WAI/tips/writing/`, "Keep content clear and concise"); Python's
  guide likewise says to spell out an acronym's first use on a page, and
  that a type name should be written exactly as it appears in source when
  it is meant as a type (general ideas such as "tuples" should not be
  styled as types) (`devguide...`, "Use simple language", "Type names").
- **Load-bearing terms already have good definitions in the code.** The
  type-level docs in `RS:rstsr-core/src/tensorbase.rs:35-98` are a useful
  register model: "Tensor that owns its raw data (default backend
  `DeviceCpu`, dynamic dimensionality `IxD`)"; `TensorView` is "Tensor
  that shares its raw data by immutable reference"; `TensorCow` "either
  shares its raw data by reference or owns it; `Cow` refers to copy-on-write".
  `TensorAny` explains `R` (storage representation), `T` (dtype), `B`
  (device), `D` (dimensionality) (`:96-98`). These are exactly the
  definitions a non-expert needs; the gap is that the user book does not
  consistently link to them and API docstrings show `TensorAny<R, T, B, D>`
  without a gloss. See §7.5 for the concrete rule.
- **Tone with the reader.** The Python guide's "Audience" section says
  docs must be "respectful of the reader's intelligence", not talk down,
  and should "lay out the relevant information, show motivating use cases,
  provide glossary links" (`devguide...`). This is the primary support for
  defining types rather than assuming them, and for avoiding "simply /
  just / obviously" (also a Google inclusive-language rule, below).
- **Where not to put explanations.** Diátaxis: tutorials and how-to guides
  should link to explanations rather than carrying them
  (`diataxis.fr/tutorials/` "Ruthlessly minimise explanation";
  `diataxis.fr/how-to-guides/` "no digression, explanation, teaching").
  Reference should describe, not explain (`diataxis.fr/reference/`).
  Therefore the "why row-major differs" paragraph belongs in an
  explanation page, while the per-function `# Notes`/warning states the
  fact the caller needs.

# 4. Docstring / page anatomy

- **Representative RSTSR API item.** The `transpose` anchor opens
  `RS:rstsr-core/src/tensor/manipulation/transpose.rs:5` with
  `/// Permutes the axes (dimensions) of an array.`; then prose behavior
  bullets, an order-independence sentence at `:17-18`, `# Parameters`,
  `# Returns`, `# Examples` (with tested output), `# Overload List`, and
  later `# Notes of API accordance` (`:152`), `# Panics`, and `# See also`
  (`:171`). The file also contains the minimal variant style
  (`/// Permutes the axes…` + `/// See also [\`transpose\`].`, `:1-4`).
- **Local section inventory (observation).** Across `rstsr-core/src`, the
  current heading counts are: `# See also` 106, `# Parameters` 103,
  `# Examples` 103, `# Returns` 92, `# Panics` 92, `# Notes of API
  accordance` 90, `# Overload List` 68, `# Overloads Table` 30,
  `# Safety` 6, `# Elaborated examples` 6, `# Errors` 1. The section
  system is a substantial machine-readable contract (for humans, docs.rs
  readers, and agents), so heading wording and order are not cosmetic.
- **Comparison with external docstring/reference templates.**

| Element | RSTSR full-tier policy (`RS:.../SKILL.md:132-181`) | numpydoc (`numpydoc format`) | Microsoft reference article | rustdoc / Rust conventions |
|---|---|---|---|---|
| Opening | one-line title; reuse NumPy/array-api wording | short summary; no variable/function names | title + "concise sentence or two… without repeating the element name" | "short sentence explaining what it is" (`rustdoc book`) |
| Behavior detail | prose explanation + order notice | Extended Summary (functionality, not implementation) | Remarks ("important details… not obvious from syntax") | more detailed explanation |
| Signature | rendered by rustdoc; policy adds type links in Parameters | introspection; Parameters section | Declaration/syntax | rustdoc renders types (`rustdoc book`: type system does this well) |
| Parameters | bullet per parameter; overload sub-bullets | `x : type, optional`; defaults; constraints | purpose/type/required/optional; "don't just repeat the words in the parameter name or the data type" | not a standard rustdoc section, but common |
| Returns | type + ownership notes | required type, description | describe value, type, boolean condition | not a standard rustdoc section |
| Errors/panics | Panics bullets + fallible pointer; `# Safety` | Raises (only non-obvious), Warns, Warnings | Exceptions/error codes table | `# Panics`, `# Errors`, `# Safety` (C-FAILURE) |
| External comparison | `# Notes of API accordance` | See Also (different functions) | "Requirements or Applies to", See also | no standard; local addition |
| Examples | tested doctests; Overload List after Examples | doctest examples; "illustrate usage" | code example; "Always compile and test your code" | `# Examples` (plural), C-EXAMPLE |
| Order of sections | fixed local order | fixed order; Notes/References/Examples last | typical order in table | no enforced order; standard headings |

- **Observations and recommendations.**
  - The local section order is compatible with reference-documentation
    practice: standard patterns and repeated structure are what make
    reference usable (`diataxis.fr/reference/`; Microsoft's
    "Consistency is essential"). There is no external requirement to
    reorder it; consistency matters more than the exact permutation.
  - The local policy's two extra "development" sections
    (`# Tips on common compilation errors`, `# Migration Guide`,
    `# Elaborated examples`) are more instructional than pure reference.
    They are allowed in rustdoc because examples can carry instruction,
    but they should not turn the whole item into a how-to; Diátaxis asks
    reference to link to how-to guides rather than absorb them. Keep them
    short and link out.
  - **Missing anatomy for current reality:** a `# Errors` section exists
    once in `rstsr-core/src`, while the policy makes fallible `_f`
    variants minimal-tier. Rust API Guidelines C-FAILURE says function
    docs include error conditions in an "Errors" section, applies that to
    trait methods too, and says "when in doubt, err on the side of
    documenting more panic cases" (`rust-lang.github.io/api-guidelines/documentation.html`,
    C-FAILURE). A docs.rs reader who lands on `transpose_f` currently gets
    a title and a see-also but no `# Errors`. This is a concrete gap to
    decide, not a reason to silently break the minimal-variant rule.
  - **Missing anatomy for device applicability:** Microsoft's reference
    template has a "Requirements or Applies to" row precisely for
    "language or platform requirements for using the element"; the local
    RSTSR template has no required section for which devices implement
    the item. Device facts are currently ad hoc. See §7.4.
  - The title line is also the rustdoc search result and module-overview
    line (rustdoc book: "Everything before the first empty line will be
    reused…"); keep it one sentence. It must not be a restatement of the
    signature or of parameter names (numpydoc; PEP 257).
  - The book page anatomy is a separate, tooling-driven one
    (`sidebar_label`, `sidebar_position`, `rstsr_meta`, tested code
    embeds). It has no prose slots or word-limit rules; the style guide to
    be built should add them without changing that metadata contract
    (`RS:book/dev/doc-guide.mdx:43-62`).

# 5. Deviations from NumPy and how they are taught

The library findings cover *which* differences exist; this section covers
*how to word and place* them.

| Difference | Current RSTSR teaching | Wording rule that should govern it | Evidence |
|---|---|---|---|
| Row/column-major dual order; compile-time `row_major`/`col_major` features; runtime `device.set_default_order` | Dedicated explanation page `book/docs/order-issue.mdx`; per-API warning divs (`RS:.../SKILL.md:190-246`); warning example pages | Explain the mechanism once in explanation; in each API item, state the local consequence in one sentence and link. Separate "compile-time" from "runtime" explicitly. Use "different results" (possible outcome) not "wrong results". | Diátaxis reference/explanation split; RSTSR `order-issue.mdx:29-46` already models the compile-vs-runtime contrast; Google "can" for possible outcomes (`/style/word-list`), present tense (`/style/tense`) |
| Ownership and views (`Tensor`/`TensorView`/`TensorMut`/`TensorCow`, aliases) | `for-numpy.mdx:35-37` table; `02-structure_and_ownership.mdx`; type docs | Always define "view" as shared data with no copy at first use; distinguish the prose common noun ("a view") from the type (`TensorView`). Show what you write and what is returned. | Python devguide "Type names"; Microsoft code style for types; RFC 1574 "use full type name"; RSTSR type docs `tensorbase.rs:35-98` |
| Overloading by traits and tuple arguments | `why-rstsr.mdx:41-58` explains double parentheses; per-anchor Overload Tables/Lists | Define "overload" once in a user-facing glossary; in API docs, list the call forms in ordinary call syntax, then link to the trait/type. Do not present `impl Into<...>` as the explanation. | Local policy §6; Microsoft Parameters guidance; Google API comment guidance; Rust has no function overloading |
| Backends/devices with uneven capability | `for-numpy.mdx:38` table; product warning page `warning.mdx`; per-function notes | State "implemented on" / "not implemented on", with device names in code font and as-of version. Do not say "all devices", "most", or "some" unless the set is verified. Do not promise future support. | Microsoft reference "Requirements or Applies to"; Diátaxis reference lists "limitations"; Google `/style/future` and `/style/timeless-documentation` |
| Unsupported design choices (no autodiff, no lazy evaluation) | `warning.mdx:34-39` states "does not support" factually, then gives reasons | State the fact in the reference/explanation, give the reason in explanation, avoid apology and aspiration. If a plan exists, keep it out of reference pages or put it on a dated roadmap page. | Python devguide "Affirmative tone"; Google future features; Diátaxis explanation |
| `%` as matrix multiplication | `why-rstsr.mdx:28-33`; needs to be in the operator/API item too | State the rule and the modulo caveat where the operator is documented, then link to the explanation. | Rustdoc book examples; Microsoft "title and description without repeating the name"; local `# Notes` |
| API parity and signature differences with NumPy | `# Notes of API accordance` sections (90 today) | State the external signature in the source's own notation, the RSTSR signature, and the difference in plain sentences. Avoid "same as NumPy" when only partially true. | numpydoc summary/Notes; local policy §7 |

- **Teach by contrast, not apology.** The Python developer guide's
  "Affirmative tone" asks documentation to focus on "affirmatively stating
  what the language does and how to use it effectively" and to avoid
  "feature x is dangerous" or "experts only" framings except for security
  or segfault risks. Existing RSTSR copy such as "While it has not yet
  achieved (but aspires to)…" (`book/docs/for-numpy.mdx:16`),
  "within about six months… (before 2026)" (`book/docs/warning.mdx:18`),
  and "We hope that true overloading in Rust can be achieved once
  rust#29625 stabilizes" (`book/docs/why-rstsr.mdx:58`) is
  aspirational/dated. **Recommendation:** move roadmap statements to a
  separate, dated status page and keep product reference pages in the
  present scope (Google: "Documentation should not include future features
  or products"; pre-announcements are prohibited unless approved). The
  dated promise in `warning.mdx:18` is now also factually stale, which is
  the concrete cost of the pattern.
- **Keep "we" out of the factual contrast.** Google and Microsoft both
  default to second person and ask writers to avoid first-person plural
  except where it helps avoid awkwardness (Google `/style/person`;
  Microsoft "Person": "Avoid plural first person (we, us)"). Tutorials are
  the explicit exception in Diátaxis (see §7.1). Thus "RSTSR returns a
  view" / "You can avoid the copy by…" rather than "We designed RSTSR
  so that…" in the reference and explanation surfaces.
- **Do not leave the difference implicit.** The row/col warning div
  exists precisely because identical code can produce different results
  under different default orders. That is the kind of fact Diátaxis calls
  a "limitation" that reference must list; the wording should be
  discoverable at the point of use, with the full story in one canonical
  explanation page (local policy's three-layer scheme already makes the
  docstring self-contained for docs.rs, `SKILL.md:397-415`).

# 6. Tables and context

- **Wording and context rules.**
  - **Introduce every table with a complete sentence that names its
    purpose**: Google requires this "because not all screen readers
    preannounce tables", and says not to put a table "in the middle of a
    sentence" (`developers.google.com/style/tables`). W3C's table tutorial
    says a caption "functions like a heading for a table" and should be a
    short heading for the content (`w3.org/WAI/tutorials/tables/caption-summary/`).
  - **Make a table a table, not a list of similar items.** A table earns
    its place when rows share attributes (comparisons, capability
    matrices, overload forms); a plain list of equivalent items is
    clearer as a bulleted list. This is a recommendation, not an
    external mandate. For tables, put the field that identifies the row
    in the leftmost column. The local
    cheatsheet and overload discussions are comparison/data tables, so
    tables are appropriate; a set of equivalent overloads may be clearer
    as a bulleted list.
  - **Keep cell text as data, not paragraph.** Cell content should be
    short noun phrases, code-font identifiers, and explicit values. If a
    cell needs several sentences, the context belongs in prose before the
    table or after it as a note. This is a recommendation derived from
    Google's table-introduction rule and W3C's caption/summary guidance;
    it is not a hard external rule.
  - **Use the leftmost column for the subject** (device name, function
    name, option value) and the column headers for the property. Then a
    cell value ("Yes", "partial", "panics") is interpretable without the
    surrounding page (a wording recommendation; W3C's table guidance
    stresses captions and headers).
  - **Do not encode meaning only in a symbol or color.** Spell capability
    states in words; W3C's accessibility guidance asks for content clear
    without relying on presentation, and its table guidance stresses
    captions and structure (`w3.org/WAI/tips/writing/`, tables tutorial).
    This is also what survives text extraction for coding agents (see §8).
  - **Use sentence case in headers; no terminal periods in headings**;
    format code identifiers in code font (Google "Capitalization" and
    "Code in text"; Microsoft "Headings" and "Formatting developer text
    elements"; Python devguide "Capitalization", "Type names").
- **Local observations.**
  - `book/docs/for-numpy.mdx:33-40` opens the comparison table without
    an introductory sentence (the nearest text is a heading), and embeds
    `<ul>/<li>` lists and long sentences inside cells. The table is
    informative, but it currently asks the reader to parse a paragraph per
    cell and gives screen-reader/agent extraction a worse artifact than a
    Markdown table of short cells. **Recommendation:** add a complete
    sentence before the table that says what is being compared, keep the
    NumPy/RSTSR column labels, and move the per-cell explanations to
    prose beneath the table or to dedicated comparison pages.
  - The `# Overloads Table` section in `rstsr-core/src/tensor/asarray.rs`
    is an
    exhaustive signature list (30 docstrings use it), while
    `# Overload List` is the behavior/example view (68 uses). Add a
    one-sentence lead-in to each (e.g. "Accepted call forms for `asarray`:")
    and a stable first column with the call form so that the table is
    self-describing (Google table intro; Microsoft Parameters).
  - Device/compatibility tables are volatile. If a book table states
    availability, attach a version or date and a caption that says what
    is enumerated; do not let the same fact live independently in a
    docstring, a book table, and a tracking file (local policy §8 one-way
    mirror). Google's "Timeless documentation" asks writers to avoid
    words that promise or project plans; a version stamp is the honest
    alternative to "currently".
- **Machine-readable companion (recommendation).** Since Markdown table
  cells survive text extraction better than nested HTML, prefer Markdown
  tables with plain text values and code-font identifiers; reserve HTML
  only for genuinely irregular cells. This is a design recommendation,
  motivated by the Google/W3C table-intro/caption rules, not a measured
  claim about a specific extractor. If a machine-readable companion is
  generated, it should be derived from the same source (the policy or the
  registry), not maintained as a third hand-written table.

# 7. Wording and language conventions

## 7.1 How the authorities agree and where they conflict

| Question | NumPy / Python | Rust | Google | Microsoft | Diátaxis | Resolution for RSTSR |
|---|---|---|---|---|---|---|
| API item summary voice | PEP 257: effect as a command, "Return that" not "Returns"; NumPy docstrings actually mix (e.g. `Add arguments element-wise.` at `NP:numpy/_core/code_generators/ufunc_docstrings.py:119`, `Returns an array with axes transposed.` at `NP:numpy/_core/fromnumeric.py:607`) | RFC 1574: "third person singular present indicative… write 'Returns' instead of 'Return'"; rustdoc book's example is "Returns the arguments…" | Google API reference comments use present tense, examples "Adds…", "Returns…" | Reference docs describe elements in third person ("Moves the entity…"); user docs use second person | Reference should state facts about machinery | **API docstrings: third person present indicative** (keep local policy). **Book user docs: second person** (procedures imperative). |
| Procedures | Tutorial language may use "we" | — | Numbered steps; first sentence of a step has an imperative verb | Steps start with imperative verb; don't use subjunctive | Tutorials: "First, do x. Now, do y."; how-to: "If you want x, do y." | How-to: imperative/conditional, second person. Tutorial: "we" as tutor/learner, otherwise imperative. |
| Tense | — | — | Present for general behavior; future only for genuinely later events; no future for upcoming product behavior | Present is "best choice for most content" | — | Present tense for current behavior; past only for history; no "will" for present capability. |
| Mood | — | — | Imperative for instructions | Indicative for statements/explanations, imperative for instructions/procedures; "most of the time use the indicative mood" | Reference: "State facts… You must use a. You must not apply b unless c." | Descriptive API/reference statements = indicative third person; action directives = imperative. |
| Required vs optional | SciPy: use "must", not "should", for required input | — | "must" required; "can" optional; "might" possible; generally avoid "should" | "Use might to express possibility. Don't use may…" | "You must use a. You must not apply b unless c. Never d." | "must"/"must not" for requirements; "can" for ability/optional; "might" for possibility; avoid "should"/"may"/"would". |
| "we" | NumPy user docs inherit Google | — | Avoid "we/our/us" in favor of "you/your" | Avoid plural first person | Tutorial language uses "we" | Allow "we" only in tutorial narrative; avoid in reference/how-to/API. |
| Tone | — | — | Precise, objective; avoid "simple/easy/quick/carefully" | Warm, relaxed, crisp, clear | Reference is austere; explanation may be discursive | Book tutorial/how-to may be warm; reference and API are neutral and concise; no hype. |
| Prose amount | — | "a code example is important"; type system supplies signature | API comments concise; tables need intro | Reference: consistency, detail per section | Reference: describe only; economy | Keep the local structure but cut duplicated prose; one fact once; test examples. |

Sources, in the column order above: PEP 257 (`peps.python.org/pep-0257/`),
numpydoc format, RFC 1574, Google API reference comments, Microsoft
reference docs, Diátaxis reference/tutorials; Google person/procedures/tense;
Microsoft person/verbs/step-by-step/can-may; SciPy rendering guide.

## 7.2 Rule set per surface (deliverable a)

### Tutorial (book)

1. Treat it as a lesson, not an article: learning-oriented, hands-on,
   end-to-end, with visible results early and often
   (`diataxis.fr/tutorials/`). Link to explanation instead of embedding
   it ("Ruthlessly minimise explanation").
2. Voice: first-person plural for the joint journey ("In this tutorial,
   we will…"), second person for the reader's actions, and imperative
   steps ("First, do x. Now, do y."). Diátaxis explicitly prescribes "we"
   here; do not say "In this tutorial you will learn…" (it calls that
   "presumptuous and a very poor pattern") (`diataxis.fr/tutorials/`,
   "The language of tutorials").
3. Steps: numbered where ordered; one action per step; complete sentences;
   start with an imperative verb, or with a brief location phrase before
   the verb; a sentence introducing a procedure must add information
   (Microsoft "Writing step-by-step instructions"; Google "Procedures").
4. Tense: present; future only for an event that genuinely happens later
   in the sequence (Google "Present tense").
5. Do not present alternatives or options; leave them to how-to/reference
   (Diátaxis "Ignore options and alternatives").
6. Define or avoid unexplained notation and terms at first use; use a
   glossary link; introduce `%`, layout output, and types only after the
   tutorial has shown them (W3C tips; Python devguide; Diátaxis
   "Obligations of the teacher").
7. Examples: tested, copy-friendly, with expected output visible;
   explain anything the code does not make clear; use realistic,
   motivating data (Microsoft code examples; Python devguide "Code
   examples"; RSTSR book rule that embedded code is compilable/tested and
   output is real, `RS:book/dev/doc-guide.mdx:68`, `:120`).
8. Title: task-oriented bare infinitive, sentence case, no final period
   (Google "Headings and titles", "Capitalization"; Microsoft headings).
9. Use "must" for prerequisites and "can"/"might" for possible outcomes;
   avoid "should" (SciPy; Google prescriptive).
10. No future-product promises in the tutorial; a version-specific note
    should name the version, not "soon" (Google "Future features",
    "Timeless documentation").

### How-to guide (book)

1. Goal-oriented; the title says what task it solves, preferably
   "How to…" or an imperative (Diátaxis "Pay attention to naming";
   Google bare-infinitive task headings).
2. Assume a competent reader who knows what they want; do not teach the
   underlying concepts (Diátaxis; Python devguide's how-to description).
3. Use conditional imperatives: "If you want x, do y. To achieve w, do
   z." (Diátaxis "The language of how-to guides").
4. Follow one workable path. Omit every option not needed for the goal;
   link to reference for the full list (Diátaxis "Omit the unnecessary").
5. Numbered steps, imperative verbs, one action per step; put location
   before action when the reader could be confused about where to act
   (Microsoft step-by-step; Google procedures).
6. Put prerequisites and requirements (versions, Cargo features, device
   or backend) up front, using "must" for hard requirements (Microsoft
   step-by-step; SciPy "must"; Microsoft reference "Requirements or
   Applies to").
7. Second person; avoid "we"; omit "you can" where the sentence works
   without it (Google "Person"; Microsoft "Person").
8. No teaching or explanation; link explanation pages (Diátaxis).
9. Show expected results; include error handling only when it is
   intrinsic to the task (Microsoft "Code examples").
10. Stamped timeliness: "For RSTSR 0.7, …" or a versioned page; never
    "currently" without scope when behavior may change (Google "Timeless
    documentation"; RSTSR `rstsr_meta` date/version fields in
    `doc-guide.mdx:43-54`).

### Explanation (book)

1. Understanding-oriented, answering "why"/"about"; admit history,
   constraints, alternatives, and opinion where useful (Diátaxis
   "Explanation").
2. Readable away from the keyboard: build context, make connections to
   other topics, and use analogies; this is the place for the row/column
   rationale or ownership rationale (Diátaxis "Writing good explanation").
3. Titles are concept noun phrases, often with an implicit "About…";
   sentence case (Diátaxis; Google "Headings and titles").
4. Voice: mostly third-person present for facts; use "we" for design
   decisions only if unavoidable, never as corporate or aspirational
   "we"; address the reader as "you" when drawing a consequence (Google
   "Person"/"Voice and tone"; Microsoft "Person"; Diátaxis allows a
   discursive register but does not require "we").
5. Past for history ("Before 0.6…"), present for the current design;
   do not write future commitments (Microsoft "Verbs"; Google "Future
   features").
6. Keep explanation bounded: no step-by-step instructions and no full API
   reference; link out (Diátaxis "Keep explanation closely bounded").
7. State design limitations affirmatively and give the reason; do not
   frame the library as dangerous or "experts only" except for genuine
   safety issues (Python devguide "Affirmative tone").
8. Use terms consistently and link a glossary once; code font for type
   and item names (Microsoft "Use one term consistently"; Google "Code in
   text").
9. Do not duplicate volatile capability tables; link to the versioned
   reference table so there is one source of truth (recommendation;
   Diátaxis "Make connections" and the brief's one-canonical-home
   requirement).
10. Avoid over-long caveat lists: Python's guide warns that "long
    descriptions full of corner cases and caveats can create the
    impression that a function is more complex or harder to use than it
    actually is" (Python devguide "Economy of expression"); keep the
    explanation proportionate.

### Book reference (cheatsheets, indexes, specification pages)

1. Information-oriented: describe, do not instruct or explain; it should
   be "austere" and "wholly authoritative" (Diátaxis reference; Python
   devguide "Diátaxis" reference description).
2. Facts in third person present: "`reshape` returns a view when…" not
   "you will…"; constraints as "must"/"must not"/"never" (Diátaxis
   "The language of reference guides"; SciPy "must"; Google
   "Prescriptive documentation").
3. Standard patterns: fixed templates, predictable headings, consistent
   wording; mirror the API's structure (Diátaxis reference; Microsoft
   reference docs).
4. Headings: sentence case, concise and unique; noun phrases for concepts
   (Google "Headings and titles" and "Capitalization"; Microsoft
   "Headings").
5. Tables: complete introducing sentence; caption/heading for the table;
   row identifier in the leftmost column; short, explicit cells (Google
   "Tables"; W3C caption/summary; Microsoft table guidance).
6. State scope: version/date, features, devices. Prefer "as of RSTSR X"
   or "in RSTSR X" to "currently"; keep roadmap out (Google "Timeless
   documentation", "Future features").
7. Code font for all programmatic identifiers and type names; expand
   acronyms on first use; link to explanations for concepts, not repeat
   them (Google "Code in text"; W3C tips; Python devguide "Type names").
8. Examples illustrate the description, they do not become a tutorial;
   keep them tested and short (Diátaxis reference "Provide examples";
   Microsoft code examples).
9. Do not duplicate the full rustdoc contract for each function; link to
   the rustdoc item and keep only comparison/index rows. This avoids
   drift between the two surfaces (recommendation; local policy §8 says
   the book report mirrors the registry, which is a one-way dependence).
10. Choose notice types deliberately: "Note" for context, "Caution" for
    "proceed carefully", "Warning" for a stronger risk or irreversible
    action (Google "Notes, cautions, warnings, and other notices").
    RSTSR book `:::warning` blocks should be reserved for real risk or
    silently surprising behavior, not general advice (see §7.7).

### rustdoc API docstring

1. **Summary line**: one line; third person singular present indicative
   ("Permutes…", "Returns…", "Creates…"); do not begin "This function
   returns…"; do not repeat the function name or parameter names; end
   with a period; keep it to one sentence (RFC 1574 "Summary sentence";
   rustdoc book; numpydoc "Short summary"; PEP 257 on no signatures and
   no function name; Microsoft reference "without repeating the element
   name"). This also serves the rustdoc search result and module
   overview (rustdoc book).
2. **Body**: descriptive, active, present tense; use "returns"/"panics"
   not "will return"/"will panic"; name the actor when "it" would be
   ambiguous (Google "Voice and tone", "Present tense"; Microsoft
   "Verbs"; Google reference-style present tense in API comments).
3. **Standard headings**: `# Examples`, `# Panics`, `# Errors`,
   `# Safety`, plus the local reference headings `# Parameters`,
   `# Returns`, `# Notes`, `# See also`. RFC 1574 lists the common Rust
   headings and says use the plural `Examples` even for one example;
   Rust API Guidelines C-FAILURE adds Errors/Panics/Safety. Keep
   sentence case and no terminal period on headings (Google/Microsoft
   heading rules; local policy §10).
4. **Parameters**: state purpose, accepted forms/values, units where
   relevant, required/optional, and default; do not merely repeat the
   name and type; for a boolean, say what `true` and `false` do; for
   options, enumerate accepted values (Google API reference comments;
   Microsoft reference docs; numpydoc "Parameters"; SciPy "must" for
   required constraints).
5. **Returns**: describe what the value means and its type; for
   ownership, say view vs copy vs Cow; for a boolean result, state the
   condition it represents; for shape/layout, state the contract
   (Microsoft reference "Return value"; Google API reference comments;
   RSTSR policy §3.6).
6. **Errors/Panics**: conditions as "Panics if …" / "Returns `Err(…)` if
   …"; document non-obvious panics and error conditions; do not omit
   panics reachable through supported calls ("when in doubt, err on the
   side of documenting more panic cases"); `# Safety` invariants on
   `unsafe fn` (Rust API Guidelines C-FAILURE; RFC 1574). Add a short
   `# Errors` to fallible `_f` variants, or at minimum state the error
   contract on the anchor — see the local-policy tension in §7.7.
7. **Examples**: real, tested doctests; start simple and build up;
   include expected output; introduce the scenario; use `?` rather than
   `unwrap` in fallible examples; hide setup but keep the example
   copy-paste runnable (Rust API Guidelines C-EXAMPLE and
   C-QUESTION-MARK; Microsoft "Code examples"; Rust RFC 1574; local
   policy §5).
8. **Links**: link related items and types explicitly
   (`[`transpose`]`); link all types mentioned at first use; use
   descriptive link text; do not cite repository-local paths that a
   docs.rs reader cannot resolve (Rust API Guidelines C-LINK; RFC 1574
   "Link all the things"; Google "Cross-references", "Write descriptive
   link text"; W3C link text; local policy §8).
9. **Device/runtime scope**: state compile-time feature gates and
   runtime device constraints explicitly; use "implemented on" /
   "requires" / "panics if" wording, not "should work"; do not promise
   future support (Microsoft reference "Requirements or Applies to";
   Diátaxis reference limitations; Google future/timeless; local policy
   §4).
10. **Type-level concepts**: at first use give the full type
    (`TensorView<'_, T, B, D>`, not `TensorView`) and a short plain
    gloss, then link the type page; do not assume the reader has the
    book (RFC 1574 "Referring to types"; Python devguide "Type names";
    Microsoft "Formatting developer text elements"; W3C glossary tip;
    local policy §8 no dead-end links).
11. **Module/type docs**: the crate front page is the "front-page
    documentation" with an example and links to the role of the crate;
    modules give a high-level summary, while each type must document
    itself fully (rustdoc book; RFC 1574 "Module-level vs type-level
    docs"; local policy §1.2). Do not put a type's only explanation in
    the module page.
12. **Notices**: rustdoc only styles `<div class="warning">`; reserve it
    for a genuine risk/surprise (e.g. results that change with default
    order) and phrase the consequence concretely. Google distinguishes
    Note/Caution/Warning; if a distinction is needed in prose, write the
    heading rather than using Warning for everything (Google "Notices";
    local policy §4, §10; see §7.7 for the local conflict).

## 7.3 Preferred vs avoided wording (deliverable b)

| Situation | Preferred | Avoid | Why / source |
|---|---|---|---|
| API summary | `Permutes the axes of an array.` | `Permute the axes…`; `This function will permute…`; `A function that permutes…` | RFC 1574 third person singular present indicative; no "this function"; rustdoc/Google API comments |
| API summary length | one sentence, one line | paragraph before the first blank line | Rustdoc uses the first line in search/overview |
| API summary content | what it does, not argument names | `transpose(a, axes=None): permutes…` | PEP 257/numpydoc: no signature/variable/function names |
| How-to step | `Create a tensor from a Vec<T>.` | `A tensor can be created from a Vec<T>.`; `You will need to create…` | Google procedures: imperative verb; Microsoft step-by-step |
| How-to prerequisite | `You must enable the row_major feature.` | `You should enable…`; `If possible, enable…` | SciPy "must" not "should"; Google prescriptive |
| Person in user docs | `You can select …` | `We can select …`; `The user can select …` | Google "Person"; Microsoft "Person" |
| Person in tutorial | `We will now transpose …` | `In this tutorial you will learn …` | Diátaxis tutorial language ("we"); calls "you will learn" a poor pattern |
| Current behavior | `Returns a view.` | `Will return a view.` | Google "Present tense"; Microsoft "Verbs" |
| History | `Before 0.6, this function copied the data.` | `This function will copy …` used for current behavior | Google "Present tense"; Google future features |
| Possibility | `Results might differ between RowMajor and ColMajor.` | `Results will always differ.`; `Results may differ.` | Microsoft "can, may": use "might" for possibility, don't use "may"; Google "can" for possible outcomes |
| Required condition | `axis must be in [0, ndim).` | `axis should be…`; `axis is required to…` (ambiguous) | SciPy "must"; Google prescriptive; Diátaxis reference language |
| Unsupported | `This function does not support order or copy.` | `This function does not yet support…`; `Support for … is coming.` | Google future/timeless; Python devguide affirmative tone |
| Capability | `Implemented on DeviceCpu and DeviceFaer.` | `All devices support…`; `Some devices may not support…` (unverified) | Microsoft reference "Requirements or Applies to"; Diátaxis reference limitations |
| Notice | `Caution: This call silently changes the layout.` | `Warning!` on every note; `Note: this is dangerous` | Google "Notices"; Python devguide affirmative tone |
| Link text | `See [`transpose`] for the general axis permutation.` | `See here.`; `Click here.`; `this document` | Google cross-references; W3C writing tips; Python devguide links |
| Link placement | link a term at first use in the unit, where it helps | repeated links in the same paragraph; links in section headings | Python devguide "Links" |
| Code elements | `` `TensorView` ``, `` `IxD` ``, `` `row_major` `` | `TensorView` plain in prose when it means the type | Google "Code in text"; Microsoft "Formatting developer text elements"; Python devguide "Type names" |
| Type name | `TensorView<'_, T, B, D>` at first mention | `TensorView` with no parameters where the parameters matter | RFC 1574 "Referring to types" |
| New term | *default order* (define it immediately) | unexplained `Cow`, `row-major default`, `backend` | Microsoft "New terms"; W3C expand acronyms/glossary; Python devguide "Type names" |
| Subjective filler | remove the word; describe the action | `simply`, `just`, `easily`, `obviously`, `of course` | Google inclusive language ("simple, simply"); Microsoft top tips ("avoid jargon") |
| Word choice | canonical term every time (`device`, `backend`, `row-major`, `view`) | synonyms (`device`/`backend`/`machine`; `view`/`ref`/`borrow`) | Microsoft "Use one term consistently to represent one concept" |
| Section name | `# See also`, `# Parameters`, `# Returns`, `# Panics`, `# Examples` | `# See Also`; `# Overloads Table`; `# Notes of API accordance` (title case/awkward) | Google/Microsoft/Python devguide sentence case; local policy itself says sentence case |
| Table introduction | `Device support as of RSTSR 0.7:` + table | table dropped into the middle of a sentence; table with no lead-in | Google "Tables" (complete intro sentence); W3C caption guidance |
| Error wording | `Panics if index is out of bounds.` | `Will throw…`; `May panic…` as the only statement | Rust RFC/API Guidelines; document the condition precisely |
| Fallible alternative | `For a fallible version, use [`transpose_f`].` | leaving the reader to discover `_f` only via the sidebar | Local policy §2; Rust API Guidelines C-FAILURE (errors should be documented) |
| Overloads | `axis: int / tuple / list / None` in call syntax, then one example per behavior | only `impl Into<AxesIndex<isize>>` | Local policy §6; Google API comments (expected values); Microsoft Parameters |
| Version note | `As of RSTSR 0.7, …` | `currently`; `soon`; `in a future release` | Google "Timeless documentation"; Google "Future features" |
| Apology/aspiration | state the limitation and the alternative | `unfortunately`; `we hope`; `will achieve…before 2026` | Python devguide "Affirmative tone"; Google future features |
| Table cells | short noun phrase / code value | paragraphs and nested HTML lists | Google "Tables"; W3C caption/summary (recommendation) |

## 7.4 Normative behavior, caveats, conditions, unsupported behavior, panics/errors, devices (deliverable c)

**Normative language.**
- Use `must` / `must not` (and `never` where apt) for hard constraints and
  preconditions: "`axis` must be in `[0, ndim)`." SciPy's contributing
  guide states the rule explicitly: for a required condition, "must" is
  preferable to "should" (`SP:.../rendering_documentation.rst:109-130`).
  Google's prescriptive-documentation page says to use *must* for required
  actions, *can* for optional, *might* for possible, and to "generally
  avoid" *should*; Diátaxis reference gives the canonical forms "You must
  use a. You must not apply b unless c. Never d."
- Reserve *can* for ability/permission or an outcome that is possible
  (Google word-list entry for "can"); use *might* for possibility and
  avoid *may* because it can read as permission (Microsoft "can, may").
  Do not use *should* in reference/API prose.
- Conditions go before the consequence: "If `axis` is negative, it counts
  from the end." For `Result`-returning functions: "Returns `Err(…`) if
  …". For panics: "Panics if …". Avoid "will" in all of these.

**Numerical caveats.**
- Put user-visible subtleties in `# Notes`/Remarks, not in the summary:
  numpydoc defines Extended Summary as functionality and Notes as
  additional information/algorithm discussion (`numpydoc format`,
  "Extended Summary", "Notes"); NumPy uses Notes for things that would
  surprise users (e.g. promotion rules, per the NumPy findings file).
- State the exact condition: dtype (`f32` vs `f64`), layout/order, device
  or backend, shape, and — only if verified — input magnitude. Attach the
  caveat to the function/option it qualifies, rather than a page-level
  blanket.
- Use "can"/"might" for a possibility, not "will always": results may
  depend on the device, and a promise of exactness is a claim that needs
  evidence (Google "can"/possible outcome; Microsoft "can, may").
- Do not claim accuracy, stability, or performance without a source.
  The book's unmeasured speed claim
  (`book/docs/why-rstsr.mdx:29`) and roadmap claims
  (`warning.mdx:18`) are examples of claims that need a measurement or
  should be moved out; Google's timeless/future pages prohibit
  promises/projections in reference documentation.
- Keep warnings about known bugs sparingly; numpydoc says use warning
  directives "sparingly" because they do not read well in text, and a
  known bug is a valid use. When a caveat is a true risk of silently
  different results, a Caution/Warning is appropriate (Google "Notices").
- Math: use equations sparingly, define variables, and keep formulas in
  Notes; numpydoc asks for minimal LaTeX and states that users must be
  able to comprehend the docstring as text (`numpydoc format`, "Notes" and
  "Other points"). For RSTSR, the local KaTeX support is a tool, not a
  requirement; the prose must carry the meaning.

**Runtime and compile-time conditions.**
- Name the phase: "requires the `row_major` Cargo feature at compile
  time" vs "panics at runtime if the device default is `ColMajor`". This
  is a wording distinction the current book already makes
  (`book/docs/order-issue.mdx:29-46`): features can be set by other
  crates and may produce compile errors, while `set_default_order` changes
  behavior at runtime. State the phase first; then the condition; then
  the behavior.
- The current page also says "will trigger runtime errors"
  (`book/docs/order-issue.mdx:46`) while its sample carries the
  `ferris=panics` marker (`:48`). If the observed behavior is a panic,
  write "panics at runtime"; reserve "runtime error" for a returned
  error. This is the concrete case for keeping the
  panic/error/compile-time vocabulary distinct.
- Do not say "compile-time error" when a type mismatch may be reported as
  a trait-bound error or a trait mismatch; say "does not compile" /
  "compilation fails" when that is the observed behavior. For a runtime
  problem that is not a panic, say "returns an error" rather than
  "panics".
- Version the condition if the feature/API is unstable: "As of RSTSR
  0.7…" (Google "Timeless documentation"; local `rstsr_meta`
  version metadata).

**Unsupported behavior.**
- State it as a fact, in the present tense, scoped to the item or
  version: "This function does not support `order` or `copy`." Diátaxis's
  reference language explicitly includes listing "limitations"; the
  Python guide's affirmative-tone rule says to state what the language
  does, while allowing warnings for genuine safety risks. Do not use
  "not yet"/"soon"/"will be supported" unless a dated roadmap is the
  point; Google's future-features page says documentation should not
  include future features or products, and timeless documentation warns
  against words that promise or project plans.
- Give the alternative or workaround: "Use [`x`] instead." The local
  policy already uses this form for fallible variants.
- If the limitation is a deliberate design choice, state the fact in the
  reference and the reason in explanation; explain like a discussion
  (Diátaxis explanation), not as an apology (Python devguide affirmative
  tone).

**Panics and errors.**
- Use Rust's standard headings: `# Panics` for panic conditions,
  `# Errors` for `Result`/error conditions, `# Safety` for `unsafe fn`
  invariants (RFC 1574 common headings; Rust API Guidelines C-FAILURE).
  Rust API Guidelines says to document error and panic considerations for
  functions, including trait methods, and "when in doubt, err on the side
  of documenting more panic cases."
- Wording: "Panics if `index` is out of bounds." / "Returns `Err(…)` if
  the shapes cannot be broadcast." / "The caller must ensure …" under
  Safety. Do not write "will panic" (present tense, no future) and do not
  leave the only error information in a see-also link.
- Local tension: the RSTSR policy keeps fallible `_f` variants
  minimal-tier (`RS:.../SKILL.md:126-130`, `:164-168`), so the anchor's
  `# Panics` ends with "For a fallible version, use …", but `_f` has no
  `# Errors`. A docs.rs user who lands on `_f` should still see the error
  contract; see §7.7 for a suggested change.

**Device/backend limitations.**
- State the device set explicitly, with code-font device names, and say
  what is not implemented: "Implemented on `DeviceCpu`, `DeviceFaer`, and
  `DeviceOpenBLAS`; not available on `DeviceCuda` as of RSTSR 0.7."
  Microsoft's reference-article template has a "Requirements or Applies
  to" section for exactly this kind of platform requirement; Diátaxis
  reference lists limitations as reference content.
- Distinguish capability from absence of an implementation: "not
  implemented" is more precise than "unsupported" when an API simply does
  not exist on that device; reserve "unsupported" for a documented design
  decision. Avoid "all devices", "most backends", or "some devices"
  unless the set is enumerated or maintained in a table.
- Do not promise future device support in the API docs. If the book needs
  a roadmap, put it on a separate dated status page and keep the
  capability table version-stamped (Google "Future features";
  "Timeless documentation").
- If the limitation is runtime-only or feature-dependent, say which:
  "requires the `DeviceOpenBLAS` feature at compile time" versus
  "panics at runtime if the tensor is on a different device". This
  follows the compile-time/runtime rule above and the local policy's
  expectation that panics are documented.
- Notice severity: use a Caution/Warning for a genuine risk of wrong
  results or a panic; use a Note for a "not available here" entry. Google
  defines Caution as "proceed carefully" and Warning as stronger, for
  potential risks or irreversible actions (`developers.google.com/style/notices`).

## 7.5 Overloads and type-level concepts for non-expert Rust readers (deliverable d)

- **Define "overload" in user-facing terms.** RSTSR uses "overload" for
  several call forms of one function name, implemented with traits and
  tuple arguments rather than Rust function overloading. The current
  explanation page explains the double-parenthesis consequence
  (`RS:book/docs/why-rstsr.mdx:41-58`), and the local policy's `# Overloads
  Table`/`# Overload List` enumerate forms. Put one sentence of definition
  near the first use: "RSTSR calls the forms of `asarray` *overloads*: one
  name accepts several argument shapes; extra arguments are passed in a
  tuple, so some calls have two sets of parentheses." This is a user term,
  not the internal "anchor" term from `RS:rstsr-agents/CONTEXT.md`; do
  not expose the internal taxonomy ("anchor", "variant", "tier") to
  readers unless it earns its place (recommendation; Microsoft "Avoid
  jargon"; Python devguide "Use simple language").
- **Show the call form, not only the type.** Google's API-reference
  guidance requires parameter descriptions to define "purpose and expected
  values, including behavior for booleans and defaults"; Microsoft says
  not to just repeat the parameter name and data type. For RSTSR, write
  `axis: int / tuple / list / None` and one tested call per distinct
  behavior (local policy §6 already requires one call per behavior), then
  a short note on which form is preferred (`None` over `()` when they are
  identical, per local policy `:357-363`). Do not let a trait signature
  such as `impl Into<AxesIndex<isize>>` be the only explanation of what
  is accepted; show it for precision after the plain-English list, with a
  link to the type.
- **Type-level concepts, in plain English first.**
  - Ownership forms: `Tensor` owns its data; `TensorView` is a borrowed
    read view; `TensorMut` (alias of `TensorViewMut`) is a borrowed
    mutable view; `TensorCow` owns or borrows (copy-on-write); `TensorArc`
    is shared ownership; `TensorAny<R, T, B, D>` is the generic alias
    over the storage representation `R`, dtype `T`, device `B`, and
    dimensionality `D` (`RS:rstsr-core/src/tensorbase.rs:35-98`). The
    existing type docs are the right model; link to them.
  - Dimensions: distinguish general "dimensions" from the marker types
    (`Ix2`, `IxD`); `IxD` is dynamic shape; static dimensions are a
    performance feature, not the default. Avoid explaining `Ix<const N>`
    until the reader needs it; point to the type page.
  - Devices: `DeviceCpu`, `DeviceFaer`, `DeviceOpenBLAS` etc. are device
    types passed in the `B` position; explain backend vs device in the
    glossary and keep the terminology stable ("Use one term consistently
    to represent one concept", Microsoft).
  - Orders: prose "row-major"/"column-major" (lowercase) vs types
    `RowMajor`/`ColMajor` (code font). "Default order" is a property of
    the device; define it once in the explanation page and link it.
  - Lifetimes: do not attempt to teach lifetimes in a docstring. State
    the practical consequence ("the view must not outlive the tensor")
    and link to the ownership explanation/type page. This is the
    docs.rs reader's minimum; the full lesson belongs to the
    explanation genre (Diátaxis; Python devguide "Type names").
- **Formatting rules that carry type concepts.** Use code font for type
  and item names; at first mention use the full type name where the
  parameters matter (`TensorView<'_, T, B, D>`, per RFC 1574
  "Referring to types"); style a general concept ("views", "tuples") as
  prose and the actual type as code (Python devguide "Type names");
  italicize a new term's first mention only when defining it immediately
  (Microsoft "Formatting developer text elements"); expand acronyms at
  first use on a page and consider a glossary (W3C tips; Python devguide
  "Use simple language"). In API docs, a one-line gloss plus an
  intra-doc link is usually enough; do not assume the book's glossary is
  available (local policy §8: docs.rs must be self-contained).
- **One canonical concept page.** Put the full ownership/type/order
  explanation in an explanation page, the type definitions in rustdoc
  type docs, and the per-function form list in the API item. Link all
  three directions; do not copy the full explanation into every
  docstring. This follows Diátaxis's genre separation and avoids drift;
  it also respects the reader who arrives at a single docs.rs page.
- **Concrete wording pattern.** For `reshape`, for example: "The `shape`
  argument accepts `None`, an integer, a tuple, or a list. It must contain
  at most one `-1`." Then a minimal tested example of each behavior.
  For `asarray`: "The single argument is an overloaded tuple; pass
  `(data, shape, &device)`." This is plain-English value description
  plus the accepted form, which is what Google API comments and Microsoft
  reference docs ask for.
- **Avoid rhetorical load for non-experts.** Avoid "simply", "just",
  "obviously", and "of course"; Google's inclusive-language guidance says
  these introduce an opinion that may not reflect the reader's experience
  and recommends eliminating them. Microsoft's top tips likewise say
  avoid jargon and overly complex technical language while assuming
  basic programming knowledge (`developer-content`).

## 7.6 First sentence, summary voice, tense, cross-references (deliverable e)

- **First sentence of an API item.** It is the rustdoc summary: text
  before the first blank line, reused in search and module overviews
  (`doc.rust-lang.org/rustdoc/how-to-write-documentation.html`). Rules:
  one line/sentence; third-person singular present indicative; no "This
  function"; no parameter/function-name echo; ends with a period; no
  markup that only works in a full paragraph. Authority: RFC 1574
  ("write 'Returns' instead of 'Return'"); rustdoc book; numpydoc (no
  variable/function names); PEP 257 (no signature restatement);
  Microsoft reference docs ("without repeating the element name").
  Examples: `Permutes the axes (dimensions) of an array.`,
  `Returns a view…` (not "Return a view…"), `Creates an owning tensor…`.
- **Summary voice: third person vs imperative.**
  - API docstrings: **third person present indicative** for functions
    and methods; noun-phrase summary is acceptable for types/modules
    (`TensorView` type docs already use "Tensor that shares…").
  - The imperative form belongs to procedures in the book (tutorial and
    how-to steps), and to short action directives inside reference prose
    ("Use [`transpose_f`] when …"). PEP 257's imperative summary rule is
    a Python-docstring convention; RFC 1574 is the direct Rust
    counter-rule, and Google's API-reference examples are also
    third-person present. Do not switch API summaries to imperative on
    NumPy's authority.
  - The local rule "reuse NumPy/array-api wording" must be read as
    semantic reuse, not mood reuse: if NumPy's summary is "Add arguments
    element-wise.", the RSTSR summary would be "Adds arguments
    element-wise." (or a better RSTSR-specific verb); if a NumPy summary
    is a noun phrase, do not force a verb if the noun phrase is clearer.
    This reconciliation is not currently written in the policy; see
    §7.7.
  - Imperative verbs in examples, "If you want…" in explanation, and
    "For a fallible version, use…" in `# Panics` are fine: they are
    actions, not summaries. Microsoft's mood table explicitly assigns
    imperative to instructions and indicative to statements.
- **Tense.** Present tense for current behavior; past for history and
  "before/after" context; future only for a genuinely later event in a
  sequence (Google "Present tense" allows future for events that will
  occur later but prohibits future for how a product will work after the
  next release). Microsoft: present is "the best choice for most
  content." Avoid "will" in API contracts and version notes; use "As of
  version X" for a changed fact.
- **Cross-reference wording.**
  - Make the link text carry the target: "See [`transpose`]" or "Use
    [`order_semantics`](crate::order_semantics)…". Avoid "see here",
    "click here", "this page", "this document" (Google
    "Cross-references"/"Accessibility"; W3C "Make link text meaningful";
    Python devguide "Links").
  - In rustdoc, link types and functions explicitly rather than relying
    on the reader to know them (Rust API Guidelines C-LINK; RFC 1574
    "Link all the things"). The local backticked intra-doc link rule
    (`RS:.../SKILL.md:430-435`) is consistent with this; apply it to
    every first mention that helps navigation.
  - Do not put links in section headings (Python devguide "Links"). Keep
    links at the first useful use in a unit, not every mention
    (Python devguide "Links"; links should be provided only if they help).
  - External comparison links: use the external project's own name and
    signature, with a full link label (the local policy's `# Notes of API
    accordance` triple); do not use a bare "NumPy" link for different
    functions (Google link-text rule). If a docs.rs reader cannot follow
    a repository-local path, state the fact instead (local policy §8).
  - Cross-surface links: a book page that discusses API behavior should
    link the rustdoc item; an API docstring should not depend on the
    book (local policy §8). Use stable, human-readable labels so the same
    link text works in book navigation and in rustdoc lists.

## 7.7 Conflict with the current `api-doc-conventions` policy — comparison, not override

The following are observations and suggested changes only. The policy in
`RS:.../SKILL.md` remains in force until the maintainer changes it; no
RSTSR file was edited for this study.

| Local rule | External evidence | Assessment | Suggested handling |
|---|---|---|---|
| "present tense, third person ('Returns a view…')" for all API docstrings (`SKILL.md:45-46`) | RFC 1574 explicitly requires third-person singular present indicative for Rust API summaries; Google API-reference examples are third-person present; Microsoft reference descriptions are third person; PEP 257/NumPy use imperative; Microsoft's mood table reserves imperative for instructions | **Keep the local rule.** It is the Rust/Google-API convention, not a mistake. The conflict is with Python docstring conventions only. | Add one sentence to the policy: "Reuse the *semantics* of NumPy/array-api wording; do not copy imperative mood. API summaries use third person present indicative." Also allow imperative in action sentences inside reference sections, and state that explicitly. |
| `# Notes of API accordance` (`SKILL.md:162`, `:374`; `CONTEXT.md:80`) | "Accordance" means compliance, not correspondence; the section contains a signature correspondence/comparison with NumPy/Array API/PyTorch. Google/Microsoft/Python devguide require concise, descriptive headings; local policy itself says sentence-case headings; the section name is sentence case but non-idiomatic and "accordance" has no grammatical object. | A naming defect, not a content defect; 90 headings use it, and `CONTEXT.md` defines it as terminology. Renaming changes rustdoc heading anchors and cross-references. | **Decision for maintainer.** Recommended name: `# API correspondence` or `# Notes on API correspondence` (both clear and idiomatic). If kept, define the term in `CONTEXT.md` as local jargon and do not translate it literally in the zh-hans book. Migrate in a campaign pass, not opportunistically (`SKILL.md:183-188`). |
| "Headings are sentence-case" (`SKILL.md:436-438`) but mandated headings `# Overloads Table`, `# Migration Guide`; "Elaborated examples" is awkward | Google/Microsoft/Python devguide: sentence case in headings/titles; Google: headings should be descriptive and unique; no final period | Internal inconsistency within the policy. `# Overloads Table` is the only clear title-case exception; `# Migration Guide` is also title case. "Elaborated examples" is not standard English; "Detailed examples" or "Expanded examples" is clearer. | **Decision for maintainer.** Normalize to `# Overloads table`, `# Migration guide`, and (optionally) `# Detailed examples`. Cost: heading anchors and tests that match headings; schedule with any rename of `# Notes of API accordance`. |
| `# Errors` is rarely used because `_f` variants are minimal (`SKILL.md:126-130`, `:164-168`); `# Errors` count is 1 and `# Panics` 92 in `rstsr-core/src` | Rust API Guidelines C-FAILURE requires errors in an "Errors" section for functions/trait methods; says document panics when in doubt; Rustdoc norm is Errors/Panics/Safety | The `_f` variants are the APIs where a user needs the error condition; the anchor's "For a fallible version…" pointer does not say what errors occur. | **Decision:** add a short `# Errors` to `_f` anchors (perhaps an explicit exception to minimal-tier) or state the error conditions once in the anchor's `# Panics` ("…; the `_f` form returns `Err` in the same cases"). Preserve the minimal-variant rule for truly trivial aliases. This is a page-anatomy decision for the design session. |
| Warning div for row/col notices and `ext_` type-promotion preference (`SKILL.md:190-213`, `:473-495`) | Google Notice taxonomy: Note = ordinary aside; Caution = proceed carefully; Warning = stronger, potential risks/irreversible actions. Microsoft's tone guidance also prefers calm, direct warnings. | The row/col difference can silently produce different results, so a warning is defensible; the `ext_` guidance is a preference/Note, not a risk. Rustdoc has only a warning-class block, so the markup cannot distinguish. | **Decision:** keep the mandated div for genuine behavior risk; for preference/extension guidance, use the div with a non-alarmist bold header or plain prose plus link; do not call every aside a Warning. If the div is retained, keep the local template unchanged (`SKILL.md` §10). |
| "Title — reuse NumPy/array-api wording" (`SKILL.md:138-139`) | PEP 257/numpydoc forbid variable/function names in the summary; NumPy's own summaries mix imperative and third person; RFC 1574 requires third-person present in Rust | The rule is under-specified: "reuse wording" can import imperative mood or names that violate other local rules. | **Decision:** state "reuse semantics, not grammar; adapt imperative NumPy summaries to third person present; do not include the function name or parameter names." Add a short example pair to the policy. |
| No prose-style rule for the book (`doc-guide.mdx` has only metadata/build/test rules) | NumPy explicitly separates user-guide style (Google) from docstring style (numpydoc); Python has a linguistic style guide separate from its docstring conventions; Diátaxis requires genre-specific registers | The book and rustdoc currently have different voices; without a book rule, future pages will drift further. The stale future promise at `warning.mdx:18` and the "we" copy at `warning.mdx:11` are symptoms. | **Decision:** add a compact book style section/page that adopts §7.2's four book surfaces and states the voice split, the "must" rule, the no-future-promise rule, and the glossary. Do not extend the rustdoc policy to the book. |
| Parameters/Returns do not have an explicit requirement for defaults, required/optional, or boolean behavior (`SKILL.md:145-149`) | Google API comments require purpose and expected values, boolean behavior, and defaults; Microsoft reference docs require type, required/optional, input/output, and bool condition; numpydoc requires default/optional | RSTSR's overload system encodes much of this, but the prose can still omit "what `None` does" or "default is the device order". | **Decision:** add to the local policy: for each parameter, state accepted values/forms, default (or "no default"), and the behavior of boolean/enum choices; for each return, state meaning and ownership/shape. |
| `# Notes of API accordance` is mandatory when a counterpart exists; local policy also says no dead-end links and docstring self-contained (`SKILL.md:374-415`) | Google/Microsoft/Python devguide: reference should describe and link, not duplicate tutorials; one canonical home is a design principle; docs.rs readers lack book context | The self-contained rule is right for docs.rs; the book currently mirrors the differences registry, creating a second prose surface | **Recommendation (architectural, for the document-model session):** keep the API fact in rustdoc (self-contained); make the book page a generated/versioned mirror of the registry or a short link hub, not a second hand-written contract. |

# 8. AI-agent affordances

- **The style system already has an agent-facing artifact.** The
  `api-doc-conventions` skill is a normative, RFC-2119-style policy with
  MUST/MUST NOT, reference exemplars, enforcement through
  `cargo test -p rstsr-core --doc`, and a tracking CSV
  (`RS:.../SKILL.md:23-46`, `:448-468`). The book's `doc-guide` also gives
  an explicit checklist (`RS:book/dev/doc-guide.mdx:162-187`). These are
  real machine-followable affordances, not speculative ones.
- **What helps both agents and people.** Consistent, sentence-case,
  stable headings make sections locatable by humans and extractable by
  scripts; Google's and W3C's heading guidance is explicitly about
  navigation, and the same structures serve search and extraction. Short
  declarative sentences, explicit conditions ("If …"), `must`/`must not`,
  one term per concept, and tables with a naming lead-in all reduce
  ambiguity for readers and for support tooling. Meaningful link text is
  required by W3C/Google for screen readers and also makes extracted
  links self-explanatory.
- **What helps specifically for code agents.** The tested-example rule
  (rustdoc doctests, book `listings/` with real pasted output) and the
  no-future-promise rule matter more for agents than for a one-time
  reader: an agent may copy a claim or a snippet without context. A
  future promise in prose becomes a stale fact an agent cannot detect.
  RSTSR's `doc_draft`-first workflow for examples
  (`RS:.../SKILL.md:301-323`) is a strong evidence-of-truth affordance.
- **Stable names as machine contracts.** Rustdoc heading anchors and the
  book's page slugs are stable identifiers in practice. Renaming
  `# Notes of API accordance` or `# Overloads Table` (see §7.7) changes
  those identifiers and any generated links; batch such a change with
  link migration rather than making it a side effect of a copy edit.
  The local terminology file (`RS:rstsr-agents/CONTEXT.md:40-84`) is the
  agent-facing glossary and should stay synchronized with any user-facing
  glossary; internal terms ("anchor", "variant", "tier") should not leak
  into the user book without definition.
- **Absence noted, not invented.** This study did not find a
  machine-readable style-rule file (for example, a structured checklist
  of approved headings or word substitutions) in the RSTSR book or
  policy beyond the Markdown policy skill itself. No claim is made about
  `llms.txt` or similar files; that is covered by the separate AI-era
  affordances study. If a machine-readable companion is later desired, it
  should be generated from one of the two canonical sources (the policy
  or the book style guide), not hand-maintained as a third copy.
- **Accessible structure is agent-usable structure.** The W3C tips on
  headings, link text, and clear instructions are also an argument for
  the machine-readable form of the docs: a page with meaningful headings,
  descriptive links, and explicit conditions is easier to chunk and
  retrieve without a bespoke AI artifact. This is an interpretation
  supported by the cited accessibility guidance, not a measured
  retrieval claim.

# 9. Transferable design choices for RSTSR

## Borrow

- **Two authority tracks:** user docs follow a user-doc style (Google,
  with RSTSR overrides), while API docstrings use the Rust docstring
  convention (RFC 1574 + rustdoc + the local policy). This is exactly
  NumPy's split (`NP:...howto-docs.rst:164-190`, `:195-216`) and avoids
  forcing one voice on both surfaces.
- **Genre-specific registers from Diátaxis:** tutorial ("we" + steps,
  minimal explanation), how-to (imperative/conditional, assume
  competence), explanation (context/why, may weigh alternatives),
  reference (austere facts, must/must not). Python's devguide already
  maps RSTSR's need onto these four; NumPy's contributor guide cites the
  same framework.
- **Third-person present API summaries** (RFC 1574) and **structural
  API-reference anatomy** (Microsoft's reference-article sections;
  rustdoc/Panics/Errors/Safety). The local policy's third-person rule is
  supported; do not trade it for PEP 257's imperative summary.
- **"must" over "should"** (SciPy) and Google's must/can/might
  vocabulary for requirements, optionality, and possibility.
- **Sentence-case headings with no final period** (Google, Microsoft,
  Python devguide) and **code font for programmatic elements** (Google
  "Code in text"; Microsoft "Formatting developer text elements").
- **Meaningful link text** (Google cross-references; W3C writing tips)
  and **table introduction/captions** (Google tables; W3C table
  tutorial).
- **Procedural discipline** (Microsoft step-by-step: numbered, one action
  per step, imperative verbs, location before action) for how-to pages.
- **Microsoft's reference-section prompt list** — parameters
  (required/optional, input/output, no name repetition), return values
  (boolean condition), remarks (important non-obvious details),
  requirements/applies-to, exceptions, see-also — is a useful checklist
  to audit the RSTSR full-tier template against.
- **Python's affirmative tone and audience guidance** — state what the
  library does, provide glossary links, do not talk down; avoid "danger"
  framing except for genuine safety issues.
- **Google's future/timeless rules** — describe existing functionality
  only; no pre-announcements; avoid promise words ("soon",
  "eventually", "will"). This is directly relevant to RSTSR's current
  `warning.mdx`.

## Adapt

- **Third-person present API summaries stay, but "reuse NumPy wording"
  must be defined as semantic reuse.** Add the reconciliation to the
  policy (see §7.7) rather than letting agents choose between two
  conflicting local rules.
- **The local section vocabulary is an extension of the Rust/numpydoc
  standards, not a replacement.** Keep `# Parameters`, `# Returns`,
  `# Examples`, `# Panics`, `# Safety`, `# See also`; reinterpret
  `# Notes of API accordance` as the local "external correspondence"
  section with a clear heading and a defined term. Do not import
  numpydoc's `Raises` heading into Rust; use `# Errors`/`# Panics`.
- **Overload documentation is RSTSR's own problem.** NumPy gets
  overloading from Python argument binding; RSTSR has traits and tuples.
  The local `# Overloads Table` + `# Overload List` pattern is the right
  adaptation; make the call forms explicit, define the term, and keep one
  example per behavior. This is supported by Google's expected-values
  guidance and Microsoft's parameter guidance, but the tuple/trait
  mechanics must be taught in the book's explanation/glossary.
- **Device/backend applicability needs a first-class slot.** Microsoft's
  "Requirements or Applies to" and Diátaxis's "limitations" give the
  precedent; the specific shape (prose line, table, badge, or generated
  feature matrix) is for the device-support study. The wording rules in
  §7.4 apply whatever shape is chosen.
- **Warning/Notice severity should be deliberate.** RSTSR uses rustdoc's
  warning div for several kinds of content. Adapt the message header and
  body to the actual risk; keep the local markup template. Reserve the
  strongest wording for silent behavior differences, not preference
  guidance.
- **Type-level concepts should be explained at the right granularity.**
  The Rust ecosystem can assume traits and lifetimes; RSTSR's book is
  read by NumPy users and non-experts. Use the one-line gloss + full type
  name + link pattern; do not copy rustdoc's terseness into the
  tutorial, and do not copy tutorial depth into every API item.
- **A book style guide, modeled on NumPy's separated authorities.** Give
  the book its own short prose-style section (voice/person/tense, genre
  rules, headings, tables, links, version claims); leave the rustdoc
  policy authoritative for docstrings. This is an adaptation of the
  existing two-surface publication design, not a new requirement.

## Do not copy

- **Do not copy PEP 257/NumPy's imperative API summary into RSTSR
  rustdoc.** It directly contradicts the local third-person rule and
  RFC 1574; adopt NumPy's semantic content and section discipline
  instead.
- **Do not copy NumPy's REPL/doctest presentation style or Sphinx roles
  into the Rust surfaces.** RSTSR uses rustdoc doctests and Markdown;
  and Docusaurus MDX for the book. The relevant transferable parts are
  the wording rules and content order, not Python syntax.
- **Do not copy NumPy's whole user-guide voice into API docs.** NumPy's
  user guide follows Google (second person), while its docstrings follow
  numpydoc (imperative); those are two different surfaces even within one
  project. RSTSR should likewise not collapse them.
- **Do not copy Microsoft's contractions/friendly marketing voice into
  reference/API prose.** Microsoft itself distinguishes developer
  reference documentation and says consistency and predictable structure
  are essential; Diátaxis calls for austere reference. Use the warm tone
  only in tutorial/how-to narrative, if at all.
- **Do not copy Google's "future features" allowance as a license for
  promises.** Google's page prohibits pre-announcements; RSTSR's current
  "within six months" claim and "we hope … once rust#29625 stabilizes"
  are stale/future assertions. Move them to a dated roadmap or remove.
- **Do not copy the current book's "we believe", "we plan", "we hope"
  register into reference pages.** It is not a style-guide recommendation;
  it conflicts with Google/Microsoft person guidance and with Diátaxis's
  reference register. Tutorial "we" is the only explicitly supported
  first-person plural.
- **Do not copy UK/US spelling mixing.** The user-facing book currently
  uses American spellings (`behavior` throughout `book/docs/*`), while
  some agent-facing ADRs and skills use "behaviour". The external
  authorities each choose one variety; Rust RFC 1574 says the standard
  library standardizes on American English. NumPy's own fallback for
  grammatical issues is the Chicago Manual of Style
  (`NP:...howto-docs.rst:180-190`). *Recommendation: record one variety
  explicitly in the book style guide (American matches the current user
  docs and Rust); do not silently normalize existing pages.*
- **Do not copy "Notes of API accordance" wording into any new
  surface.** Use a clear heading and define the concept; if the local
  term is retained, document it as jargon (see §7.7).

## Decision sheet for the later design session

| ID | Decision | Evidence-based recommendation | Cost / ripple |
|---|---|---|---|
| D1 | API summary voice | Keep third-person singular present; clarify "reuse NumPy wording" to mean semantics not mood; allow imperative for action directives inside reference sections | Low (policy text; no docstring rewrite needed if already compliant) |
| D2 | `# Notes of API accordance` heading | Rename to a clear heading such as `# API correspondence`; or keep the term and define it as jargon | 90 headings + CONTEXT.md + skills + any tests; stable-anchor migration |
| D3 | Heading capitalization | Normalize `# Overloads Table` and `# Migration Guide`; optionally `# Elaborated examples` → `# Detailed examples` | Docs only; anchors/test references |
| D4 | `_f` error documentation | Add short `# Errors` to `_f` variants or state error conditions on the anchor | Policy exception; docs.rs completeness improves |
| D5 | Book prose style guide | Add a compact book section covering the four Diátaxis surfaces, voice split, must/no-promises, glossary | New book page + review; no API changes |
| D6 | Warning/notice taxonomy | Reserve the warning div for genuine risk; label preference/extension guidance differently; keep local markup template | Policy text + a few ext_/order notices |
| D7 | Parameter/Returns completeness | Require defaults, optional/required, boolean behavior, ownership/shape meaning | Policy additions; future docstrings |
| D8 | Canonical home for volatile facts | API facts canonical in rustdoc; book capability tables version-stamped/generated; registry one-way mirror | Architectural; interacts with device-support study |

These are proposals for the design session. None has been applied.

# 10. Evidence and citations

## Local sources (read on 2026-12-16)

- RSTSR checkout `~/rstsr_pack/rstsr`, commit
  `ee3caaab5c7c8d9d8df8fe1d2a64ae7722bf437c`:
  - `book/dev/doc-guide.mdx:33-62` (translation paths, MDX metadata),
    `:64-143` (code embedding, real output), `:162-187` (checklist,
    no-warnings rule). No prose-style rules are present.
  - `book/docs/warning.mdx:11-20` (first-person voice, dated future
    promise), `:34-49` (design limitations and roadmap claims);
    `book/docs/why-rstsr.mdx:13`, `:28-33` (`%`), `:41-58`
    (overloading explanation and future `rust#29625` hope);
    `book/docs/for-numpy.mdx:16` (aspirational wording), `:33-40`
    (comparison table with nested HTML); `book/docs/order-issue.mdx:29-46`
    (compile-time feature vs runtime setting);
    `book/docs/fundamentals/index.mdx:22-51` (first sample uses `%` and
    layout output).
  - `rstsr-agents/skills/api-doc-conventions/SKILL.md`: `:23-46`
    (scope, language rule), `:54-73` (tiers), `:100-130` (anchor/variant),
    `:132-181` (canonical section order), `:183-188` (legacy drift),
    `:190-246` (row/col notices), `:248-300` (examples/doctests),
    `:301-323` (doc_draft workflow), `:324-370` (overloads), `:372-415`
    (API accordance, citation, self-containment), `:430-446` (micro-style,
    headings), `:448-468` (enforcement), `:470-498` (`ext_`).
  - `rstsr-agents/CONTEXT.md:40-44` (Overloads Table term), `:80-82`
    (API accordance term).
  - `rstsr-core/src/tensorbase.rs:35-98` (ownership type docs, `TensorAny`
    generic parameters); `rstsr-core/src/tensor/manipulation/transpose.rs:5`,
    `:17-18`, `:152`, `:171` (representative full-tier anatomy);
    `rstsr-core/src/tensor/asarray.rs:43` (`# Overloads Table`).
  - Heading counts from `rstsr-core/src` (grep on 2026-12-16):
    `# See also` 106, `# Parameters` 103, `# Examples` 103, `# Returns`
    92, `# Panics` 92, `# Notes of API accordance` 90, `# Overload List`
    68, `# Overloads Table` 30, `# Safety` 6, `# Elaborated examples` 6,
    `# Errors` 1.
- NumPy checkout `~/Git-Others/numpy`, commit `48fecee545`:
  - `doc/source/dev/howto-docs.rst:88-97` (Diátaxis categories),
    `:159-190` (Documentation style; User documentation follows Google,
    with `indices`/`matrices` overrides; Chicago Manual of Style for
    unresolved grammar), `:195-216` (docstrings use numpydoc; no `import
    numpy as np` required in examples).
  - `numpy/_core/code_generators/ufunc_docstrings.py:119` ("Add arguments
    element-wise."); `numpy/_core/fromnumeric.py:607` ("Returns an array
    with axes transposed.") — examples of mixed summary voice.
- SciPy checkout `~/Git-Others/scipy`, commit `791ccf2df0`:
  `doc/source/dev/contributor/rendering_documentation.rst:109-130`
  ("Use 'must', not 'should'" with good/bad examples), `:131-138`
  (`versionadded` placement), `:53-56` points to NumPy's howto-document.

## External sources (accessed 2026-12-16)

- **Python / NumPy conventions:** PEP 257, <https://peps.python.org/pep-0257/>
  ("One-line Docstrings": effect as a command, e.g. "Return that", not
  "Returns"; multi-line summary rules); numpydoc style guide v1.11.1.dev13,
  <https://numpydoc.readthedocs.io/en/latest/format.html> (sections and
  order, short summary without variable/function names, Extended
  Summary/Notes, Raises judiciously, warnings sparingly, examples
  illustrate usage, equations sparingly); Python Developer's Guide style
  guide, <https://devguide.python.org/documentation/style-guide/> (sentence
  case, simple language, type names, Diátaxis role-specific style, links
  at first use, affirmative tone, economy of expression, audience,
  function signatures).
- **Rust conventions:** Rust RFC 1574,
  <https://rust-lang.github.io/rfcs/1574-more-api-documentation-conventions.html>
  ("Summary sentence": third person singular present indicative; "English":
  American English; standard headings; "Referring to types": full type
  names; "Link all the things"; "Module-level vs type-level docs");
  Rust API Guidelines, <https://rust-lang.github.io/api-guidelines/documentation.html>
  (C-EXAMPLE, C-QUESTION-MARK, C-FAILURE, C-LINK, C-HIDDEN, C-METADATA,
  C-RELNOTES); The rustdoc book,
  <https://doc.rust-lang.org/rustdoc/how-to-write-documentation.html>
  (first line before the empty line reused in search/overview; example
  importance; Panics recommended; `<div class="warning">` markup).
- **Microsoft Writing Style Guide:** welcome/brand voice
  <https://learn.microsoft.com/en-us/style-guide/welcome/>; top ten tips
  <https://learn.microsoft.com/en-us/style-guide/top-10-tips-style-voice>;
  person <https://learn.microsoft.com/en-us/style-guide/grammar/person>;
  verbs (tense, mood, active/passive)
  <https://learn.microsoft.com/en-us/style-guide/grammar/verbs>;
  writing step-by-step instructions
  <https://learn.microsoft.com/en-us/style-guide/procedures-instructions/writing-step-by-step-instructions>;
  bias-free communication
  <https://learn.microsoft.com/en-us/style-guide/bias-free-communication>;
  headings (sentence-style capitalization)
  <https://learn.microsoft.com/en-us/style-guide/scannable-content/headings>;
  use simple words, concise sentences (one term per concept; precise verbs)
  <https://learn.microsoft.com/en-us/style-guide/word-choice/use-simple-words-concise-sentences>;
  can/may (use *might* for possibility)
  <https://learn.microsoft.com/en-us/style-guide/a-z-word-list-term-collections/c/can-may>;
  developer content
  <https://learn.microsoft.com/en-us/style-guide/developer-content/>;
  reference documentation
  <https://learn.microsoft.com/en-us/style-guide/developer-content/reference-documentation>;
  code examples
  <https://learn.microsoft.com/en-us/style-guide/developer-content/code-examples>;
  formatting developer text elements
  <https://learn.microsoft.com/en-us/style-guide/developer-content/formatting-developer-text-elements>.
  Page "last updated" dates include 2022-06-24 (person, developer
  content, code examples), 2022-10-13 (reference documentation),
  2024-04-18 (bias-free), 2026-04-02 (step-by-step), 2026-04-28
  (formatting developer text), 2026-07-06 (top ten tips), 2026-11-16
  (verbs).
- **Google developer documentation style guide** (pages fetched through
  search extracts; direct fetch timed out): Voice and tone
  <https://developers.google.com/style/voice>; second person
  <https://developers.google.com/style/person>; present tense
  <https://developers.google.com/style/tense> (last updated 2024-10-15);
  capitalization/sentence case
  <https://developers.google.com/style/capitalization>; headings and
  titles <https://developers.google.com/style/headings>; procedures
  <https://developers.google.com/style/procedures>; tables
  <https://developers.google.com/style/tables>; notices
  <https://developers.google.com/style/notices>; cross-references and
  linking <https://developers.google.com/style/cross-references>;
  accessibility <https://developers.google.com/style/accessibility>;
  code in text <https://developers.google.com/style/code-in-text>;
  word list <https://developers.google.com/style/word-list>;
  prescriptive documentation
  <https://developers.google.com/style/prescriptive-documentation>;
  future features <https://developers.google.com/style/future> (last
  updated 2026-05-19); timeless documentation
  <https://developers.google.com/style/timeless-documentation>;
  inclusive documentation
  <https://developers.google.com/style/inclusive-documentation>;
  API reference code comments
  <https://developers.google.com/style/api-reference-comments>;
  write for a global audience
  <https://developers.google.com/style/translation>.
- **Diátaxis:** Tutorials <https://diataxis.fr/tutorials/>; How-to guides
  <https://diataxis.fr/how-to-guides/>; Reference
  <https://diataxis.fr/reference/>; Explanation
  <https://diataxis.fr/explanation/>; The compass
  <https://diataxis.fr/compass/>.
- **W3C WAI:** Writing for Web Accessibility (updated 2024-07-16)
  <https://www.w3.org/WAI/tips/writing/>; Understanding WCAG 2.2 SC 3.1.5
  Reading Level (updated 2026-06-28)
  <https://www.w3.org/WAI/WCAG22/Understanding/reading-level.html>;
  Tables tutorial, Caption & Summary (updated 2019-07-27)
  <https://www.w3.org/WAI/tutorials/tables/caption-summary/>.

## Notes on evidence quality

- The Google pages could not be fetched directly; the quoted sentences are
  from search-result extracts of those exact pages. Their URLs are given
  above so the design session can re-verify when direct access is
  available. This limitation does not affect the local RSTSR/NumPy/SciPy
  citations, the PEP/numpydoc/devguide/rustdoc/RFC/Microsoft/W3C/Diátaxis
  material, which were fetched or read directly.
- No claim in this file was tested by editing RSTSR, NumPy, or SciPy.
  Recommendations are labelled; the comparison in §7.7 is presented for a
  maintainer decision and does not modify the local policy.

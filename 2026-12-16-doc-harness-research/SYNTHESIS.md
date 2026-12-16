# RSTSR documentation harness — research synthesis

Status: research and decision input, not a policy or an implementation. Prepared
2026-12-16 against RSTSR `ee3caaab` (workspace version `0.11.0-alpha.1`).

This file synthesises the ecosystem studies in [`findings/`](findings/) into
concrete implications for RSTSR. The detailed, cited evidence remains in those
files; this document does not repeat every citation. Labels used below:

- **Observed** — a fact found in a primary source.
- **Judgement** — the author's reading of the evidence.
- **Recommendation** — a proposed direction, not current RSTSR policy.

The report deliberately does not draft user pages or API docstrings. It is the
preparation for a later design and generation campaign.

## Contents

1. [Bottom line](#1-bottom-line)
2. [Evidence base and scope](#2-evidence-base-and-scope)
3. [How the studied projects organise documentation](#3-how-the-studied-projects-organise-documentation)
4. [A target model for RSTSR](#4-a-target-model-for-rstsr)
5. [Teaching the RSTSR mental model](#5-teaching-the-rstsr-mental-model)
6. [API docstrings and the docs.rs surface](#6-api-docstrings-and-the-docsrs-surface)
7. [Device support as a first-class documentation axis](#7-device-support-as-a-first-class-documentation-axis)
8. [Tables that carry their own context](#8-tables-that-carry-their-own-context)
9. [Language and wording](#9-language-and-wording)
10. [AI-era discovery and information architecture](#10-ai-era-discovery-and-information-architecture)
11. [What the harness should generate and verify](#11-what-the-harness-should-generate-and-verify)
12. [Decisions and recommended next steps](#12-decisions-and-recommended-next-steps)

## 1. Bottom line

1. **The book/docs.rs split is an advantage, not a problem.** A reader needs two
   different things: a path to understand and use RSTSR (book) and the exact
   contract of one item (rustdoc on docs.rs). The studied libraries that work
   best keep those jobs separate, even when both are served from one site.
   RSTSR should make each docs.rs item self-contained and make the book the
   home of learning, tasks, and cross-cutting concepts.
2. **Device support is the largest RSTSR-specific documentation gap, and there
   is no complete model to copy.** NumPy is CPU-only; SciPy has an excellent
   generated capability-table mechanism but for the Array API, not for a
   multi-device tensor library; CuPy, PyTorch, xtensor, and ndarray document
   device/backend differences mostly as scattered prose or separate packages.
   RSTSR's device is a compile-time Rust type, not a runtime string, and a
   device value also carries state that affects whether tensors can be combined.
   The docs need a deliberately designed contract, not an imitation.
3. **Separate at least five different facts that are in danger of being
   conflated:** whether an implementation exists and is callable; what runtime
   conditions and failure mode apply; which route (specialized, generic,
   fallback chain) is used; what evidence exists at what level (runtime CI,
   manual hardware, host tests, compile-only); and lifecycle/version. "Supported"
   should not carry all of these at once without a definition.
4. **One capability ledger, several views.** The same device-support record
   should drive the API docstring block, the book's function × device and
   per-device indexes, and a machine-readable record. This mirrors the existing
   three-layer NumPy differences scheme and SciPy's capability-registry pattern.
   Hand-maintained mirrors will drift; the RSTSR book, readme, and CUDA device
   docs already show that drift.
5. **AI-era documentation is mostly a source-of-truth and discoverability
   problem.** docs.rs already publishes `llms.txt` guidance and rustdoc JSON
   for RSTSR. Agents can consume that. RSTSR should add a small curated entry
   point and the facts that are not in rustdoc (device capability, version
   policy), instead of copying the API reference into a second corpus.
6. **Tables need a written contract.** Caption/title, lead-in sentence,
   explicit row/column subject, a closed status vocabulary, no merged or blank
   cells, no meaning carried only by color or glyphs, and a machine-readable
   source. Those requirements help humans and screen readers first; they also
   make the table usable by an agent.
7. **Language needs one rule set per page type, not one house voice.** Tutorials
   can use "we" as the tutor plus imperative steps; how-to pages use
   second-person imperative; explanation is descriptive; API summaries should
   stay consistent with RSTSR's current third-person present-tense policy. The
   studied projects demonstrate both that guidance exists and that mixed voice
   is the usual failure.
8. **Fix version and source-of-truth drift before expanding the structure.**
   At this snapshot the book labels every user page `0.3.5`, docs.rs is at
   `0.10.4`, the workspace is `0.11.0-alpha.1`, and the book still says CUDA is
   future work and advanced indexing/sorting are unimplemented. A generation
   harness cannot make stale facts trustworthy. Version policy, stale-claim
   repair, and the missing `rt::linalg` item documentation are prerequisites.

## 2. Evidence base and scope

The study covers seven external documentation sets and the current RSTSR
documentation itself. Each findings file states its snapshot, exact commit or
docs version, local path, official URLs, and access date.

| Subject | Findings | Important snapshot facts |
| -- | -- | -- |
| NumPy | [numpy.md](findings/numpy.md) | 2.5.2; Sphinx + numpydoc/autosummary |
| SciPy | [scipy.md](findings/scipy.md) | checkout 2.0.0.dev0; live stable 1.18.0; Sphinx + numpydoc |
| CuPy | [cupy.md](findings/cupy.md) | checkout 14.3.0.dev0; live stable 14.2.0 |
| PyTorch | [pytorch.md](findings/pytorch.md) | checkout main 2.17.0a0; live stable 2.15.0; Sphinx/MyST |
| xtensor | [xtensor.md](findings/xtensor.md) | 0.27.2; Doxygen/Breathe + Sphinx |
| Rust ndarray | [ndarray.md](findings/ndarray.md) | 0.17.2; rustdoc/docs.rs only |
| NumSharp | [numsharp.md](findings/numsharp.md) | C#/.NET, v0.81.0; DocFX docs and generated API |
| RSTSR current state | [rstsr-current-state.md](findings/rstsr-current-state.md) | `ee3caaab`; book 0.3.5, docs.rs 0.10.4 |
| Language and style | [style-and-wording.md](findings/style-and-wording.md) | primary style guides |
| AI-era architecture | [ai-era-information-architecture.md](findings/ai-era-information-architecture.md) | llms.txt, Markdown, rustdoc JSON |
| Tables | [tables.md](findings/tables.md) | accessibility, extraction, generation |
| Multi-device support | [multi-device-support.md](findings/multi-device-support.md) | RSTSR device model and external patterns |

Limitations:

- This is a documentation study, not a usability experiment or a benchmark.
- The repositories are snapshots. Some checkouts are ahead of or behind their
  published documentation; each findings file distinguishes them.
- The research sampled representative pages and source files rather than reading
  every page of every project. Counts and examples in the findings are evidence
  of patterns, not exhaustive inventories.
- No tracked RSTSR or reference-checkout files were changed. The user book's
  version and content problems are documented [as observed], not repaired.
- Cross-library claims about AI features were verified against live sites where
  possible. Absence is reported as absence at the access date, not as a stable
  property.

## 3. How the studied projects organise documentation

**Observed.** The mature NumPy-family projects divide the work in broadly the
same way: a learning surface (quickstart, user guide, tutorials), an API surface
generated from source or docstrings, and separate material for concepts and
constraints. The labels and completeness differ; the division of labour does
not. NumPy's first-hour pages are in its User Guide, while its API reference
explicitly assumes key concepts. SciPy has a quickstart/tutorial entry point
but its User Guide is largely a set of subpackage guides. CuPy separates
Overview, User Guide, API Reference, and Upgrade Guide. PyTorch separates the
top-level User Guide, API Reference and Notes from its tutorial site. xtensor
separates Usage, Quick Reference, API Reference and Miscellaneous.
Rust ndarray has no narrative book at all and compensates inside rustdoc with
docs-only modules (feature flags, a NumPy user guide) and a very large
main-type page. These are different shapes serving the same reader jobs:
learning, lookup, and understanding constraints.

**Observed.** The place where the studied documentation sets are weakest is
consistent: cross-cutting constraints do not travel into the API pages. SciPy
is a notable exception for Array API capabilities, where one capability
declaration drives both test markers and generated documentation. NumSharp
goes further in separating API presence, oracle verification, and
optional-backend need in its coverage/compliance pages, but those pages are not
per-device. CuPy, PyTorch, xtensor, and ndarray have device or feature facts
in prose, but often in a separate page, a release note, a per-crate document,
or an italic note on a few methods. A reader of one API page cannot always
answer "is this available on my device, under what conditions, and with what
numerical guarantee?" without leaving that page.

**Judgement.** RSTSR has the right overall split. The problem is not that the
book and docs.rs exist separately; it is that the book has not been treated as
a complete reader path (it has no root landing page and no API map in
navigation) and that pages whose subject is an individual API item cannot carry
the cross-cutting device contract. The target is therefore:

- the **book** is the guided path and the place for cross-cutting ideas and
  tasks;
- **docs.rs** is the exact per-item contract and must be self-contained at the
  item level (not necessarily at the whole-library level);
- **structured facts** (device support, NumPy differences, coverage, version)
  have one canonical home and are rendered, not retyped, into both surfaces.

What to borrow from each study is recorded in the relevant sections below. The
recurring "do not copy" items are worth stating here because they all create
the same failure:

- copying a huge beginner guide or a flat all-API list does not create a
  learning path (NumPy's largest tutorial, PyTorch's flat API list);
- separating a concept from the pages that need it hides it (xtensor places
  NumPy differences at the back; CuPy's difference page is not on the API
  path);
- generating tables from a single symbol or colour column produces a pretty
  table that cannot be read without the surrounding page (SciPy's older
  hand-made tutorial tables; xtensor's backend tint);
- putting critical backend information only in a build/installation page
  excludes the docs.rs reader (ndarray's BLAS setup; RSTSR's CUDA story).

### 3.1 One-table summary: borrow, adapt, do not copy

The per-library findings give the evidence and the detailed lists. The common
lesson can be compressed as follows.

| Library | Borrow | Adapt | Do not copy |
| -- | -- | -- | -- |
| NumPy | First-hour path; API reference explicitly assumes concepts; explicit user-guide vs docstring style split; versioned docs and Sphinx inventory | Use the same learning sequence logic for RSTSR; never copy the Python imperative API mood (RSTSR's third-person policy is correct) | Huge overlapping beginner pages; no device dimension; a reference that leaves all concepts to the narrative |
| SciPy | One capability declaration drives tests and generated tables; "must" rather than "should"; self-contained examples; version markup | Extend the capability model from Array API libraries to concrete RSTSR device types; keep the registry separate from display | Symbol-only tables without a local legend; a User Guide organized only by subpackage with no quickstart; no machine export of capability data |
| CuPy | A difference page, a host/device mental model, and a limitation taxonomy (permanent/planned/bug); generated API comparison | Adapt vocabulary to RSTSR's static device types and separate route/verification axes; do not use "CUDA" as a synonym for all accelerators | Difference material detached from the API path; backend facts that exist only in code; ambiguous "GPU/backend" terminology |
| PyTorch | Explicit stable/unstable status; precise device caveats; separate device notes; `torch.accelerator` as a device-agnostic layer; AI index idea | Keep API device facts local; use stable labels and separate notes; do not rely on generated HTML-to-Markdown conversion | Flat API list as the entry path; per-op support scattered across prose; lossy Markdown siblings; monolithic AI indices |
| xtensor | Concept-indexed API navigation, quick reference, and a NumPy-differences page | Keep differences visible from onboarding; use explicit IDs and legends for capability marks | Minimal API pages with no examples; differences at the back of the book; color-only marking; unverified doc examples |
| Rust ndarray | Docs-only rustdoc modules; a main-type page as the narrative home; tested examples; migration tables with a Notes column | Use docs-only pages for features/devices/migration while keeping the book as the guided path | docs.rs-only discovery (no install/quickstart there); three hand-maintained feature lists; stale version anchors |
| NumSharp | Separating API presence, behavioral evidence, and optional-backend need; generated coverage artifacts with a manifest; a known-gaps page; `llms.txt` routing; an anatomy page for the central type | Apply the separation to RSTSR's Rust type-level device model; do not assume presence equals behavior | Assuming API presence means parity; hand-written percentages when a generated dashboard exists; no per-device support model; a JavaScript-only dashboard whose data is on a separate branch; a monolithic generated type page with hundreds of member headings |

## 4. A target model for RSTSR

### 4.1 Surfaces and ownership

| Surface | Reader's job | Owns | Must not become the home of | Canonical input |
| -- | -- | -- | -- | -- |
| Book (Docusaurus) | Learn, choose, follow a task | Mental model, audience-specific paths, concept explanation, task recipes, migration guidance, curated indexes | Exhaustive per-item signatures and conditions; a second copy of rustdoc | Authored MDX; generated reference tables from registries; tested listings |
| API (docs.rs / rustdoc) | Look up one item and its exact contract | Signatures, bounds, parameters, returns, ownership, order behaviour, device support, examples, panics/errors, API-accordance notes | Tutorial progression, long background, marketing | Rust docstrings and docs-only rustdoc modules |
| Capability ledger and test/tracking sources | Supply facts to both | Device support, NumPy differences, API conformance, coverage, feature/version data | Prose that is never reviewed | Checked-in data (CSV, TOML/YAML, Markdown structured by fixed headings) |
| Derived agent views | Find and join facts quickly | A small entry index, version-pinned URLs, a capability overlay | A second prose documentation set or copied signatures | The three rows above |

**Recommendation.** Treat docs.rs and the book as two projections of the same
knowledge, with different audiences and thresholds for completeness. An API
page should not require the book to make a factual statement true; the book
should not list every public item. "Self-contained" means that a reader of an
item page can understand that item's contract and follow a link for deeper
concepts, not that every concept is re-explained on every page.

### 4.2 A book information architecture

The following is a target, not a request to rename all files immediately. The
existing page URLs should be preserved with redirects when pages move.

| Section | Reader question | Proposed contents | Existing material that belongs here |
| -- | -- | -- | -- |
| **Start here** | "Is RSTSR for me, and how do I get a first result?" | What RSTSR is; honest limitations/stability; installation; a complete quickstart with output and next step | `why-rstsr.mdx`, `warning.mdx`, `fundamentals/00-installation.mdx`; new quickstart |
| **Learn** | "Teach me the RSTSR model." | A short sequential tutorial, with explicit outcomes and prerequisites | `fundamentals/01`–`06` |
| **How-to** | "How do I do X?" | Task-oriented recipes: transition from NumPy, choosing/configuring a device, feature flags, reading device compile errors, handling fallible APIs, layout changes, interop | `for-numpy.mdx`; new device/error/interop tasks; some current sections split out |
| **Explanation** | "Why does RSTSR behave this way?" | Ownership/views, row and column major order, devices/backends/dispatch, device identity and state, numerical accuracy/reproducibility, type promotion | `order-issue.mdx`; new "Devices, backends, and dispatch" and "Numerical behaviour across devices" pages; concept sections extracted from the tutorial where appropriate |
| **Reference** | "What exists, and what exactly does it do?" | API map pointing to docs.rs; NumPy cheat sheet; generated function × device support index; generated per-device pages; generated known-gaps view (by operation, device, dtype, layout, with reasons); Array API status; glossary | `numpy-cheatsheet.mdx`; `api_specification.md`, `array_api_standard.md` (or clearly linked docs.rs equivalents); new device index, per-device pages, known-gaps view, and glossary |
| **Development** | "How do I contribute or add a backend?" | Existing developer book, ADRs, coding and test policies, backend-author guide | `book/dev/` |

**Recommendation.** Do not make the book a second API reference. Its reference
section should be a set of curated entry points and generated cross-cutting
tables. Conversely, docs.rs should not be the only place where the first-hour
path exists. Link the API surface from the top navigation and from an API map,
not only from footer and incidental page links.

**Recommendation.** Make the first-hour path a real product:

1. The landing page states what a reader will be able to do and what they need
   (Rust toolchain, Cargo; optionally NumPy familiarity).
2. A quickstart is complete in one page: dependency line, imports, a small
   array, one operation, expected output, and a link to the next concept. It
   must be backed by a test from `book/listings/`.
3. "Before you invest" material (the current warnings about stability, lazy
   evaluation, autodiff and performance) is visible but does not have to be the
   first stop in the learning path. Put it in Start here with a clear label.
4. The number of pages on the path is small and each page ends with a concrete
   next step. "Fundamentals" should be a sequence with a stated outcome, not a
   folder whose order is inferred from filename prefixes.

**Search.** Keep the existing client-side Docusaurus search for human use.
RSTSR does not have the scale, or the authority over docs.rs, to justify a
separate search service. For agents, expose the search index or a static page
index as an ordinary URL; do not make a JavaScript-only search the only way to
find a page. API search belongs on docs.rs (`all.html` and rustdoc JSON), not in
a reimplementation on the book.

**Observed (current state).** The book's entry point currently starts with
"Why RSTSR", then "Think Before Using RSTSR", then a Fundamentals welcome page
that uses imports before installation. The live `/docs/` path has no landing
page. The customer-visible `Get Started` target is the Fundamentals category
page, while the navbar "User Document" lands on "Why RSTSR". This is a
navigation problem separate from content quality. See
[rstsr-current-state.md](findings/rstsr-current-state.md) §2–3.

### 4.3 Page metadata and versioning

**Recommendation.** Give each page one explicit type and appropriate
cross-cutting facets. Keep the fields that explain provenance, but make them
truthful and cheap to verify. A suggested minimal schema:

| Field | Purpose | Source / rule |
| -- | -- | -- |
| `id` | Stable, URL-independent identity for an index or agent view | Explicit; do not derive from a mutable title |
| `doc_type` | `start`, `tutorial`, `how_to`, `explanation`, `reference`, `development` | One source only: either folder structure or metadata, not both |
| `audience` | `new_user`, `numpy_user`, `rust_developer`, `backend_author`, `contributor` | Use a small controlled vocabulary |
| `stability` | `stable`, `preview`, `experimental`, `deprecated` | Match project policy; do not use "stable" for alpha APIs without qualification |
| `rstsr_version` | The version this page describes | Generated or checked from Cargo/release; never hand-edited independently |
| `date` / `reviewed` | When the content was last changed/reviewed | ISO date; if generated, record the generation input |
| `ai_generated`, `translated` | Provenance that readers and maintainers need | Must reflect reality; currently these are inconsistent |
| `related_api` | Canonical docs.rs paths or a stable API index key | Validate that the item exists |
| `devices` (optional) | Backend/device scope for a task page | Controlled device names or "all" |

The current `rstsr_meta` fields (`date`, `rstsr_version`, `ai_generated`,
`translated`, `reviewed`) are a reasonable start but are incomplete and, in
the audited snapshot, all 13 user pages carry `rstsr_version: "0.3.5"` while
the workspace is `0.11.0-alpha.1` and docs.rs latest is `0.10.4`. The doc guide
itself is inconsistent about metadata requirements. The harness should not
invent yet another set of independently editable version fields.

**Recommendation.** Settle the version model before the harness is built:

- Choose one canonical publication host. The repository currently has GitHub
  Pages and Read the Docs builds; the README treats GitHub Pages as canonical.
  The harness needs one base URL and one definition of a valid deep link.
- If the book tracks a release, state that release in a single place and pin
  links to the exact docs.rs version. If it tracks `main`, label it as
  development documentation and make that fact visible.
- Add Docusaurus versioning if the project needs old and new books. If it does
  not, document that only one version is available and show the version in a
  banner. The absence of versioning is not itself a bug; an unlabelled mismatch
  is.
- Do not use `/latest/` in a version-specific or agent-facing link. The PyTorch
  and xtensor studies show how often such links silently move or rot.
- Comparison pages need the reference versions as well as RSTSR's: the NumPy
  version used for examples/correspondence and the Array API spec version. Keep
  them in one manifest and check them against the test fixtures. NumSharp's
  stale benchmark reference (NumPy 2.4.2 while its oracle was 2.5.4) is the
  cautionary example.

This is a prerequisite for generated content, not a later cleanup: the API
support tables and the generated docstrings must describe the same release the
book claims to describe.

## 5. Teaching the RSTSR mental model

RSTSR's documentation problem is wider than the NumPy API mapping. A user
coming from NumPy must learn several things that NumPy does not have, or treats
differently. Each studied project has a comparable "different model" story,
and each teaches it in a different place.

| Project | Model that differs from NumPy | Where it is taught | Transferable pattern |
| -- | -- | -- | -- |
| NumPy | (reference model) | User Guide, "NumPy fundamentals" | Put a first-hour path before the API; API pages assume concepts |
| SciPy | Sparse arrays, distributions, optimizer result objects | Subpackage User Guide and tutorials | Teach the object model next to the domain guide, not only in the API |
| CuPy | Host vs device memory, CUDA/HIP devices, streams, kernels | Difference page, device/memory/stream tutorials | Give the host/device mental model its own page; attach consequences to API notes |
| PyTorch | Autograd, eager execution, device placement, compilation | Learn the basics, Notes, separate device notes | Keep the execution model outside the API reference but link to it from affected pages |
| xtensor | Lazy expression templates, compile-time shapes, optional backends | Usage and expression pages; NumPy differences at the back | Explain the execution model early; a differences list at the back is too late |
| Rust ndarray | Ownership/lifetimes, views, `Arc`/`Cow`, fixed vs dynamic dimensions | Main type page, type docs, a docs-only NumPy-user guide | Use pointer-rich type docs and a dedicated migration page for language-level differences |
| NumSharp | .NET memory/storage layout, `Shape`/engine anatomy, C# syntax and generics, optional engines | NDArray anatomy page, quickstart, fundamentals, compliance page | A "what the type is made of" page is an efficient way to teach a language-level model |
| RSTSR | Ownership/views/COW, layout/order, devices/backends, static vs dynamic dimensions, trait overloading, no laziness/autograd, explicit fallibility | Currently split between Fundamentals, "Why RSTSR", "Think Before Using RSTSR", "Row/Column Order Issues", and API pages | Make each axis explicit, teach it once, and link the item-level consequence |

**Observed.** NumSharp's NDArray page is a useful example of teaching the
object model without starting with API details: it describes an `NDArray` as
storage plus `Shape` plus a `TensorEngine`, then shows creation, indexing and
comparison to NumPy. The page explicitly says where the two diverge because
C# is not Python. Its compliance page separates API presence, behavioural
match, and optional-backend need. RSTSR's equivalent "what is a tensor made
of?" page must account for device and layout in addition to storage and shape;
NumSharp's page is evidence for the pattern, not a template for RSTSR's type
system.

**Recommendation: one concept home per axis.** The RSTSR model should be
taught as a small, explicit set of concepts rather than a single "differences"
table:

| Axis | What the reader must understand | Proposed home | Consequence to surface at item level |
| -- | -- | -- | -- |
| Ownership and views | The difference between owning data, borrowing it, sharing it through `Arc`, and copy-on-write; lifetime errors have causes | Explanation: ownership/layout (and an early tutorial page) | Return value is a view/copy/Cow; mutation and alias behaviour; links to examples |
| Layout and order | Row-major vs column-major default orders, cargo features vs runtime default order, and the distinction from c/f-contiguity | Explanation: row/column order | The order notice on every full-tier API item |
| Devices and backends | Device types vs device families vs backend libraries; static dispatch; no process-global current device; feature gates vs runtime availability; aliases | How-to: use devices; Explanation: devices/backends/dispatch; Reference: device index | Device support block on every full-tier API item |
| Device identity and state | A device value carries runtime state; `same_device` depends on type-specific fields (threads/order for CPU; ordinal, flags-as-stored, order for CUDA; stream is not identity) | Explanation: devices/backends; device pages | "Same device" requirements on inputs; links from operations that require it |
| Dimensions and scalar types | Static vs dynamic dimensions, dtype generics, type promotion | Learn tutorial + Explanation/API | Parameter types, overload forms, and "same shape/type" requirements |
| Execution model | RSTSR is eager, non-lazy, and has no autograd | Start here limitations + Explanation | Item-level example output and any "no graph" caveat where relevant |
| Fallibility | Panicking convenience forms vs `_f` fallible forms | How-to: handle errors; API | `# Panics` on the convenience form; error conditions for `_f` |
| API shape | Trait-based overloading, argument groups, `%` as matmul | Learn/API index | Overload table and overload list |
| Interoperability | DLPack/Array API mapping is a bounded subset, with device and ownership rules | How-to: interop + device pages | Supported device subset, copy/ownership semantics, and rejection behavior where relevant |

**Recommendation: use a consistent teaching grammar.** For each axis, a useful
page has four moves:

1. **Same or different?** State the NumPy or Rust concept the reader already
   knows, then the exact RSTSR concept.
2. **Why?** Give the design reason, not a story about future plans.
3. **What it changes.** Show the concrete syntax, error, or result that
   differs.
4. **Where to go next.** Link the relevant API example, reference table, or
   advanced guide.

A migration page can then be short and task-oriented: "I do X in NumPy; how do
I do it in RSTSR?" The explanation pages carry the mechanism. The API pages
carry the per-item consequence. This avoids both extremes seen in the studies:
a single "differences" table that is too abstract (xtensor at the back of the
book) and per-item prose that hides the general rule (CuPy and PyTorch).

**Recommendation: use tested side-by-side examples.** The NumPy/ndarray and
RSTSR cheat sheets show the value of a table that states assumptions first
(dtype, order, feature set, imports). Any example that teaches a difference
should be runnable and should show real output. A compile-time failure
(ownership, dimension mismatch, missing feature) is also a useful example, but
it must be shown as a `compile_fail` example or explained as such; it should
not be presented as if it were a runnable success. RSTSR's existing `listings`
and `doc_draft` flows are the right basis.

**Recommendation: separate the entry audiences.** A Rust developer who has
never used NumPy should not be required to read a NumPy migration guide before
the first quickstart; a NumPy user who is new to Rust should be pointed to the
Rust prerequisite and then to the ownership/dimension pages. The following
paths should be visible:

- **First-time RSTSR user:** quickstart → creation/indexing/arithmetic →
  ownership/layout → first device example.
- **NumPy user:** "For NumPy users" → cheat sheet → order, ownership,
  dimensions, and device pages as needed → API notes.
- **Advanced Rust user:** API topics, type-level docs, API specification,
  `_f`/ownership pages, and examples.
- **Backend author:** device traits, feature/capability model,
  capability-ledger rules, and per-device implementation docs.
- **Contributor:** the development book and ADRs.

**Observed gap.** The current book does not contain a dedicated device page,
and its only device discussion is in installation/prelude and the introductory
"why" pages (which still describe GPU support as future work). The current
device facts live in separate device-crate documents and a prose section of the
linalg cheat sheet. That is exactly the knowledge that a NumPy user who wants
to choose a GPU will look for first.

## 6. API docstrings and the docs.rs surface

### 6.1 The contract of one API page

The local `api-doc-conventions` policy is already unusually strong for a
project of RSTSR's age: difficulty tiers, stable anchors, overload tables,
row/column notices, tested examples, API-correspondence notes, panics, and
"See also" sections. It should not be replaced by a generic vendor style. The
recommendation is to extend it at three points.

**1. Cover the whole documented API, not only `rstsr-core`.** The audit found
that generated `rt::linalg` entry points in `rstsr-linalg-traits` have no doc
comments, so their API pages are signature-only. Device crates and the facade
have their own conventions. A documentation harness must make "a public
documented API item" a cross-crate concept with one owner, one docstring, and
one rendering, or the generated device tables will have nothing reliable to
attach to. The linalg surface is large enough that this is not an edge case.

**2. Make device support a named section on every Full-tier anchor.** The
recommended placement is a new canonical section after the row/column-major
notice, before `# Overloads Table`/`# Parameters`. Device availability is
contract-level information, like order behaviour; a reader comparing devices
should meet both before detailed arguments. When an item is implemented for
every relevant device without additional conditions, the section is a single sentence. When it is
not, it contains a generated list or table. Minimal-tier variants link to the
anchor's section instead of repeating it; types and modules get a device
statement only if their own contract depends on devices. This is a small policy
change with a large discoverability payoff, but it is a decision the maintainer
should make explicitly.

**3. Keep the item page self-contained.** The docstring must state the
item-level facts even if the book or a device crate discusses them at length:
which device types implement it, whether the route is specialized or generic,
any feature/runtime requirements, and any constraints that change behaviour.
The page may then link to a device crate or the book for details. A docs.rs
reader must never need a repository-local path or a separate book tab to
understand an item's contract. This is also what lets the rustdoc JSON carry
the device facts to machine consumers.

A suitable order near the top is:

1. Summary.
2. Row/column-major notice.
3. **Device support**, mandatory for Full-tier anchors.
4. Overloads table (optional), parameters, returns.
5. Examples, overload list, elaborated examples.
6. Notes of API correspondence, panics/errors, see also.

The API-correspondence section (currently titled "# Notes of API accordance")
should carry the exact reference link and the version compared, not just a
function name. For a NumPy-backed operation, link the NumPy docs for the pinned
comparison version and the relevant Array API page where one exists. NumSharp's
contributor guide makes a NumPy reference link mandatory in each function's
docstring; RSTSR already has the correspondence section, so this is a rule and
a link-check rather than a new section. This also makes the docs.rs page
self-contained for a reader who only has the API page.

The precise order can be adjusted, but there should be one consistent place
where a reader looks. The current policy's "extra sections" slot (before the
API-correspondence section) puts device facts at the end of the page and should
be used only as a temporary fallback; the policy's own canonical order should
be amended. The important thing is not to bury the device statement in an
example or a paragraph of running prose.

The section's placement should also make form-specific limits visible: if
support differs by overload, cross-link from the Overloads Table/List rather
than leaving the difference only in prose. The full trigger rules for when a
one-line statement becomes a list or table are in
[multi-device-support.md](findings/multi-device-support.md) §4.3.

### 6.2 What belongs in the device section

The section should answer the question the reader has, in this order:

1. **Which device/form pairs have what implementation status?** Use exact
   public device types, not ambiguous labels such as "GPU" or "CPU BLAS".
2. **What route does each use?** Specialized, generic, fallback chain,
   composition, emulation, or a host-mediated path. If support differs by call
   form, show the form.
3. **What is the verification level?** Runtime CI, manual hardware run,
   host-only test, compile-only, or none. This is separate from "implemented".
4. **Under what conditions?** Cargo feature, optional crate, runtime library
   and version, hardware capability, dtype/shape/layout restriction.
5. **What differs in behavior or failure?** Numerical caveat, determinism,
   compile error vs returned error vs panic, or a link to a device crate for
   the longer story. Do not mix this into the status cell.

The full vocabulary is defined in §7.3. This API table should use the
implementation statuses from that definition (`implemented`, `conditional`,
`not implemented`, `not applicable`; prefer form-specific rows over a vague
`partial`) plus separate route and verification columns. Do not invent a
second local vocabulary in the device section, and do not use an unqualified
"supported" as a status unless the project has fixed its official-support
policy.

The evidence from NumSharp's compliance page and RSTSR's own CUDA audit
supports separating **API presence**, **behavioural verification**, and
**optional backend need**. See §7.3 for the recommended definition of
"officially supported". The item page should at least make it possible for a
reader to tell whether "implemented" was actually run on the device or only
compiled. This project has an existing CUDA numerical-guarantee vocabulary
(bit-identical, deterministic-reordered, different implementation) that can
serve for the behavioural axis; it should not be collapsed into the same
column as device availability.

An illustrative shape (values below are placeholders, not a current claim):

```markdown
# Device support

| Device | Form | Status | Route | Verification | Conditions |
| --- | --- | --- | --- | --- | --- |
| `DeviceFaer` | `op(&a)` | implemented | specialized | runtime-CI | Requires feature `faer`. |
| `DeviceOpenBLAS` | `op(&a)` | implemented | specialized | runtime-CI | Requires feature `openblas` and a BLAS library at runtime. |
| `DeviceCuda` | `op(&a)` | conditional | specialized | compile-only | Requires a working cuSOLVER; hardware tests are not run in CI; see `rstsr-cuda`. |

Status, route, verification, and conditions are generated from the capability
ledger. For numerical guarantees and longer limitations, see the device-crate
documentation linked above.
```

If a table of that width is impractical on the rendered page, use a short
per-device list or split the verification statement into a following note; do
not silently drop one of the facts.

Two generated views should be kept separate: the compact item-level table is
the API view; a **per-device** index in the book is the orientation view. A
function-by-all-devices grid, if generated, should be a secondary table or a
machine-readable artifact, not the primary human entry point. The latter grows
in both directions every time a function or device is added and becomes hard to
read long before it becomes hard to maintain. For an API page with many device
types and forms, prefer the long form above over a very wide matrix; if a
matrix is used, keep it to a few device columns and split by family.

### 6.3 Feature gates, docs.rs builds, and cross-crate links

`rstsr`'s docs.rs metadata builds the feature set default/openblas/linalg/sci/
tblis/dlpack (as observed at 0.10.4); it is not the full device matrix, and
the CUDA device has its own docs.rs build. This is a sensible
build choice, but it produces a documentation hazard: a docs.rs page should not
imply that the device list in its build is the device list of the crate. State
the full device list in the item-level device section (or link to a
self-contained docs-only page), and point to the separate device-crate docs
with absolute links, because the CUDA type is not in the facade docs.rs build.
Do not write "not implemented" merely because an optional device was not compiled
into the docs.rs build.

The facade also includes its readme via `#![doc = include_str!(...)]`, so the
readme's device table and roadmap statements appear on every API reader's crate
landing page. At the snapshot that readme lists CUDA while also saying CUDA is
future work (see the current-state and multi-device findings). Move the
canonical device table to generated content with a feature-scope note, or at
minimum keep the readme's statements consistent. It is not enough for the book
to be corrected.

Feature badges are not device-support statements. The 0.10.4 linalg pages do
show rustdoc feature badges for the `linalg` feature; a badge communicates only
that the item was gated in that build. Keep the badge, explain the feature in a
docs-only feature page, and keep the device contract separate from it.

Add feature documentation deliberately:

- Use rustdoc's cfg badges where the item is actually gated, and state the
  feature name in prose for dependencies that are not visible in the build.
- Add a docs-only feature page (ndarray's `doc::crate_feature_flags` is a good
  model) that explains what each feature changes semantically. Cargo metadata
  tells a reader that a feature exists; it does not say what it guarantees.
- Keep the feature list in one place. Multiple hand-maintained copies drift;
  ndarray's three lists and stale minimum-supported-Rust-version claim are the
  cautionary example.
- If docs.rs's build feature set is part of the public documentation contract,
  record it in the repository and validate it; do not rely on readers
  discovering it from a build-status page.

### 6.4 Examples and completeness

RSTSR already has the right example discipline: examples are deterministic,
tested from `doc_draft` or `listings`, and are not invented. Preserve that.
The harness may generate boilerplate and tables, but it should not generate an
untested example. For API pages:

- A full-tier item needs at least one runnable example, unless its section is
  defined as an index/list rather than a callable.
- Device-specific differences need either an example per affected mode or an
  explicit statement that the examples are order/device-neutral.
- A compile-fail example is acceptable and useful for ownership, dimension,
  and feature-gate errors, but it must be marked as intentionally failing.
- The example's prerequisites (features, imports, default order) must be
  visible. The book's NumPy cheat sheet already states its assumptions; API
  examples need the same clarity in smaller form.
- Each example needs a stable ID and a reviewable page → test manifest. RSTSR's
  listings already use anchors; expose or generate the mapping so a reviewer
  can see which test protects a displayed snippet. NumSharp uses explicit
  `Tests:` comments for the same purpose.
- "See also" links must be meaningful link text, not bare "here" links, and
  must not be the only place an essential fact is stated.

### 6.5 The docs-only module pattern

Rust ndarray shows that docs.rs can be made self-sufficient without a book by
placing documented modules under `#[cfg(any(doc, docsrs))]` (its feature-flags
page and NumPy-user guide are the examples). RSTSR already uses this pattern
for `api_specification`, `array_api_standard`, and `order_semantics`. The
harness should extend it with:

- a device/backend overview and official-device list;
- a feature-flag page;
- a device-status and verification semantics page (how to read the device blocks);
- migration material that should remain available to a docs.rs-only reader.

This is not a substitute for the book. It is the minimum set of conceptual
pages that keeps the item-level API contract from dead-ending on docs.rs.

## 7. Device support as a first-class documentation axis

### 7.1 What the external studies do, and what they leave open

| Source | Pattern | What it does not settle for RSTSR |
| -- | -- | -- |
| SciPy | `xp_capabilities` declarations drive both pytest markers and generated capability tables; module coverage summaries are generated | Array API capability, not a design where one API item runs on many concrete Rust device types |
| CuPy | A difference page, a frozen sampling of NumPy/SciPy APIs, and a limitation taxonomy; installation page states permanent, planned, and bug limitations | Differences are not repeated on most API pages; backend-specific (CUDA vs HIP) availability can be code-only; build-time introspection is not available to docs.rs |
| PyTorch | Long device notes, stable/unstable status, and precise per-op prose for selected operations; `torch.accelerator` gives a device-agnostic layer | No per-operation, per-device support registry; support is scattered; the generated `.md` view loses table/footnote semantics |
| NumSharp | Compliance page separates API presence, behavioral match, and optional-backend need; a generated coverage dashboard links inventory, oracle evidence, and signature parity | No per-device support; C#/.NET context differs from Rust's type-level devices |
| Rust ndarray | BLAS is an opt-in feature, explained in an italic note on a few methods and in README prose; docs.rs does not build BLAS | No per-function capability table, no bundled or separate device crates |
| xtensor | Optional backend package with its own documentation and a colour-tinted method list | Colour-only marking fails extraction and accessibility; backend support is not on the API item page |
| RSTSR itself | Device types and traits, per-device implementation trees, detailed per-device notes in some crates, handwritten linalg backend prose | No one formal model; the book and API docs do not consistently state target, implementation path, feature/runtime requirements, evidence, and numerical caveats |

**Observed consequence.** "Supported" is currently doing too much work. The
studied sets show at least five independent dimensions: public API /
implementation availability, execution path, verification/evidence, conditions,
and lifecycle/version. A single column cannot hold all of them. RSTSR needs a
model that makes them visible without turning every docstring into a wall of
conditions.

### 7.2 The RSTSR device model to document

RSTSR's type-level design is a strength for documentation: device support is
part of the type and trait system, not a hidden runtime switch. That means
implementation availability can be audited from trait impls and generated
public items. It does not mean the rest is automatic. The following terms
should be defined in a public glossary and used consistently:

- **Device type** — a concrete public type implementing the device traits, for
  example `DeviceFaer` or `DeviceCuda`. Use exact type names in support tables.
- **Device value** — an instance stored in a tensor. It carries state and
  identity; two values of the same type are not always interchangeable. The
  `same_device` relation differs by type (thread count and order for CPU
  devices; ordinal, flags-as-stored, and order for `DeviceCuda`, but not the
  stream). This must be taught, not left only in type docs.
- **Device family** — a navigation grouping such as CPU reference/CPU
  parallel/CPU BLAS/GPU. It is useful for a reader choosing a backend; it is
  not the canonical unit of a support claim. It is also not equivalent to a
  memory location (a CUDA-family transfer endpoint may own host memory).
- **Device default order** — the layout order that affects creation,
  broadcasting, and copies. It is distinct from c/f-contiguity and from a
  caller-provided `order` argument. This needs the same definition discipline
  as the existing order-semantics page.
- **Device crate** — the Cargo package that defines the device type and its
  features. It is not the same as the native library.
- **Backend library** — the native implementation selected by a device type and
  route (faer, OpenBLAS, cuBLAS/cuBLASLt/cuSOLVER/cuTENSOR, or generic Rust
  loops). A device type can use several libraries, and a library family can
  back several device types.
- **Dispatch / implementation path** — the route selected for a call: a
  specialized implementation (backend-specific), a generic path, a fallback
  chain (ordered routes), a composition of other operations, or emulation. A
  fallback chain is a routing policy, not a failure; a missing fallback must be
  documented separately.
- **Aliases** — `DeviceCpu` and `DeviceBLAS` are feature-dependent aliases, not
  concrete device types. Never use them as matrix rows without resolving them.
- **Transfer endpoint** — a device type with no operation traits, such as
  `DeviceCudaPinned`. For compute operations its status is not applicable, not
  not implemented.
- **Feature** — a Cargo feature controlling compilation. It is not runtime
  availability and not a device.
- **Requirement** — a compile-time feature/crate or a runtime condition
  (library availability/version, hardware capability). These have different
  failure modes and should not be merged into one "available" cell.
- **Numerical guarantee** — the category of result parity on the device. The
  CUDA docs already distinguish bit-identical, deterministic but reordered,
  and different-implementation categories. This is a separate axis from
  implementation and verification.

The device model also needs an **official device register** separate from the
operations matrix. The register answers "which devices exist, how do I enable
them, where are their docs, and how mature are they?" A function table must not
reference a device that is absent from the register. At the audited snapshot,
the code contains CPU serial/faer/rayon types, several CPU BLAS device crates,
`DeviceCuda`, and the host-memory transfer endpoint `DeviceCudaPinned`; the user
book mentions only CPU devices and calls GPU support future work. The readme
included on docs.rs is inconsistent in the same way. That gap is an IA and
accuracy problem, not just a missing table.

A static, form-unaware trait inventory from the multi-device study found 38
linalg trait APIs: `DeviceCpuSerial` 0/38, `DeviceFaer` 18/38, the CPU BLAS
types 38/38, and `DeviceCuda` 23/38. This is a seed for support work, not a
support table: it does not distinguish forms, dtypes, runtime conditions, or
verification. It does show that "the library has a device axis" is not a small
detail that can be described in one row of a compatibility table.

### 7.3 Implementation, verification, and the meaning of "official support"

The table, style, and multi-device studies converge on one point: the word
"support" hides several different questions. For RSTSR, the cleanest approach
is to make the factual axes visible first and treat "officially supported" as a
project policy built from them. Avoid unqualified "supported" in API prose and
tables; "implemented for ..." is usually the precise statement.

**Implementation / callability status** — the code-level fact:

| Token | Proposed meaning |
| -- | -- |
| `implemented` | A code path exists for this API form and device type and is reachable under the listed conditions. It does **not** imply runtime verification, numerical identity, or speed. |
| `conditional` | A code path exists, but a listed runtime condition (library, hardware, dtype, policy) may reject the call; the failure mode must be stated. |
| `not implemented` | No implementation exists for this device/form. For a statically dispatched call this normally fails to compile. |
| `not applicable` | The operation has no meaning for this device's role (for example, a compute operation on a transfer endpoint). |
| `partial` | Only use as a presentation summary for a form/dtype subset; prefer splitting forms into rows or making the subset a condition. |

**Verification** — the evidence-level fact, separate from callability:

| Token | Proposed meaning |
| -- | -- |
| `runtime-CI` | The test actually ran on matching hardware in CI. |
| `runtime-manual` | A recorded run on named hardware/toolkit, with date and scope. |
| `host-CI-only` | Host-side logic (gates, planning, mapping) was tested; device execution was not. |
| `compile-only` | The device test or example was compiled but not executed. |
| `not verified` | No recorded evidence at a stated level. |

`compile-only` and `host-CI-only` are not runtime verification. RSTSR's CUDA
workflow is explicit that hardware tests are compiled but no GPU runner executes
them, while CPU BLAS/Faer linalg tests do run on CPU CI. The per-device pages
should state this truthfully; API pages should mention it when it changes what
a "tested" claim means for that item. Do not describe a doctest, a docs build,
or a compile-only suite as hardware verification.

**Route** — specialized, generic, fallback chain, composed, or emulated. A
fallback chain is an ordered routing policy, not a failure; "no fallback" is an
important documented condition. Keep route out of the status cell.

**Requirements and lifecycle** — compile-time features/crates, runtime
libraries/hardware, then active/deprecated/removed with since-version and
replacement. Deprecation is lifecycle, not a device status.

**What "officially supported" should mean.** This is a product decision, but it
should be explicit. A defensible default is:

> An item is **officially supported** on a device when it is implemented for the
> documented forms, every condition and failure mode is documented, and there
> is evidence at a stated runtime level (CI or recorded manual verification).

Under that definition, a compile-only or host-only item is "implemented, not
officially verified"; a `not implemented` or `not applicable` item is not
supported. If the project does not want to make runtime evidence a condition of
"official support", it should say so and use "implemented" as the only factual
claim. The main risk is to let "supported" mean "the code compiles" without
telling the reader. The particular evidence threshold (whether a manual run
counts) must be decided by the maintainers.

**Display vocabulary.** The tables study proposes a compact
`supported`/`partial`/`not tested`/`not applicable` vocabulary. Such labels are
useful as a generated view, but for RSTSR the evidence term should be
`not verified`: once host-only and compile-only evidence exists, `not tested` is
ambiguous. All display labels should be defined in terms of the layers above;
they should not become a second source of truth. The machine record
should store callability, verification, route, conditions, and lifecycle as
separate fields. The API block can display `implemented`/`conditional`/
`not implemented`, a compact verification level, and a short conditions column;
the book reverse pages can expand the evidence and scope. This avoids the "does supported
mean implemented, tested, fast, or numerically identical?" problem.

### 7.4 The three-layer source-of-truth model

RSTSR already has an ADR for NumPy differences with three layers: a registry
under `rstsr-core/tests/tracking/numpy_differences.md`, a self-contained
docstring statement, and a published book mirror. Device support should follow
the same architecture, with one difference: because the data is
multi-dimensional, a structured ledger is more appropriate than Markdown
headings alone.

**Layer 1: Capability ledger (source of truth).** Store one record per
canonical API form and device (or device family only as a presentation grouping). The record
must include stable API/form keys, exact device names, implementation status,
route, verification/evidence, requirements, constraints, lifecycle, and a
reason for gaps or conditions. Use a versioned schema (`schema_version`) and a
snapshot with crate version, commit, date, feature set, reference pins, and
generator. The tables and multi-device studies propose concrete YAML/CSV/JSON
shapes; see [tables.md](findings/tables.md) §6.5 and
[multi-device-support.md](findings/multi-device-support.md) §8.3.

**Layer 2: API docstrings (self-contained view).** Generate the
`# Device support` block from Layer 1. Do not resolve support at docs.rs build
time from network metadata or from the test environment. The generated block
must be checked in (or generated into the package before release) so docs.rs
can render it. CI validates freshness. This is the same decision RSTSR made
for NumPy differences: the docstring gets the complete fact, not only a link
to a repository path.

**Layer 3: Book views (orientation and task views).** Generate:

- an **official device list** with crate/feature, requirements, maturity, and
  docs links;
- a **per-device page** (and, for simple devices, a group summary) covering
  identity, state/same-device rules, features/requirements, runtime queries,
  coverage, routes, numerical/failure behavior, verification, and exceptions;
- a **function × device-family index** for orientation, split by operation
  family if it becomes large;
- links from the API item to the device page and from the device page to the
  book's how-to/task pages.

The per-function API block and the per-device book pages are the same records
viewed in opposite directions. Neither should be hand-edited independently.
The book's primary device view should be by device, not a giant matrix; a
matrix is for comparison and should link to the detailed pages.

**Seeding and validation.** Trait impls and generated public items are the
best automated seed for "is there an implementation?", and the test inventory
is the best seed for evidence. Neither is a complete semantic source: a trait
impl may be blanket/generic, a test may cover only one form, and runtime
conditions live in code. The ledger therefore remains curated. CI should
check:

- every `api` value resolves to a public item/form;
- every device name resolves to the official device register;
- claimed implementations have code/dispatch evidence, and claimed runtime
  verification has test evidence at the stated level or a reviewed manual
  record; compile-only/host-only evidence must not be promoted;
- gaps/conditional rows have a reason and scope; `not applicable` has a scope
  rule;
- no ledger row is stale relative to a changed trait/feature/test inventory;
- every Full-tier anchor has a generated block;
- generated tables are fresh (`--check` mode).

The harness may report "candidate" rows where it finds a trait impl or test
but no ledger entry, but it should not silently turn those into public
claims. This is the main way to make a generated system trustworthy rather
than a very efficient way to publish stale guesses. The existing NumPy
precedent ("manual mirror first, scripted generation later only if drift
hurts") should not be copied for device tables: the form × device surface makes
drift likely immediately, and the data is structured enough to generate.

### 7.5 Book presentation: device-first, function-second

The primary book question is "I have or want this device; what can I do with
it?" Therefore the main reference page should be **by device**, with the
official device register at the top and per-device/per-family sections below.
Each section lists implemented operations (or operation families) with forms,
conditions, and verification level; not implemented/conditional operations are
explicit. Links go to the API item page and the device crate for detail. The
full data is generated from the same ledger as the API blocks.

A function-by-device matrix is still useful for maintainers and for a reader
who is comparing devices, but it should be a secondary generated page, split
by operation family and/or device family when it exceeds a screen or two. Do
not put a 500 × 8 table in the "how to choose a device" path. The current book's
handwritten `DeviceFaer backend notes` section in the linalg cheat sheet is a
useful source of limitations, but it should become a link to the generated
per-device page (with the rationale retained as a short prose note where it
matters).

The per-device page should not be a bare matrix. A practical content list is:
device identity and crate/feature, state and same-device rules, how to
construct/configure it, runtime queries and their limits, feature/build
requirements, API-family coverage summary, route/fallback policy, numerical and
failure behavior, verification level (including what CI does not run), known
exceptions, and links to the complete machine record. The CUDA and OpenBLAS
crate pages are the existing sources for most of this; the book page should
present the reader-facing summary and link to the detailed source rather than
copy it wholesale.

The API item page remains the place for exact per-item behavior. The book page
is the place to learn which devices exist and how to choose one. The device
crate documentation remains the place for long explanations of backend-specific
behavior and guarantees. Do not copy the whole CUDA "what is implemented" page
into every docstring; link it, and keep the item-level block concise.

### 7.6 Numerics and performance

Implementation is not the same as numerical equivalence. RSTSR's CUDA
documentation already has a useful starting point: it separates bit-identical
results, deterministic results with a different summation order, and results
that depend on a different implementation. That vocabulary should be made
public and consistent, at least for floating-point operations where users may
compare outputs across devices. The full CUDA "what is implemented" and
"Absent, and why" material is a good base for a device page; it should not be
replicated per item.

Recommended treatment:

- Define the numerical categories once, in the book's "accuracy and
  reproducibility" explanation and in a docs-only page.
- Put only the category and the relevant condition on a function page when it
  matters. Do not decorate every operation with a generic warning.
- Keep benchmark/performance claims out of reference tables unless they cite a
  measured environment, hardware, dtype, and date. "Faster" is not a support
  state.
- Document what a runtime query does and does not answer. RSTSR's compute
  capability report, for example, says whether a gate admits a call; it is not
  a promise that a vendor library engages the policy or that the call is fast.
  There is no single universal "is available" query across all device types at
  this snapshot.
- Do not treat a compile-time test, a docs build, a host-only test, or a
  hardware suite that CI compiles but does not run as runtime verification.
  Say which level the evidence reaches.
- Mark manual verification conditions honestly (hardware, toolkit version,
  date). A claim that is only true on one GPU is not a general support claim.

### 7.7 The device index as an adoption surface

A generated official-device list and per-device index would be one of the most
valuable outputs of this harness for a new user. It would answer, in one place:

- which devices are officially supported and where their docs are;
- how to enable each device (features/crates/toolkit);
- what each device implements and what it does not;
- which operations have specialized routes versus generic/fallback chains;
- which limitations are upstream, permanent, planned, or known bugs;
- which numerical guarantees apply, and at what verification level;
- where to go to implement or test a new backend.

The register and operation matrix should be versioned with the crate. A
consumer who asks "does RSTSR 0.11 on CUDA implement Cholesky, and is it
verified?" needs a version-pinned, machine-readable answer, not a paragraph in
a release note.

## 8. Tables that carry their own context

Tables are the main surface where RSTSR can lose a reader in two opposite ways:
a dense matrix that cannot be read without the surrounding page, and a
footnote-dependent layout that resists extraction. The tables study found both
failure modes in the inspected projects and in RSTSR's current pages. The
requirement is not "more tables"; it is "a table is a self-describing
artifact."

### 8.1 The table contract

Every table that makes a factual or capability claim should have:

1. **A title/caption and a complete lead-in sentence.** In the book use a bold
   caption or the preceding heading plus a sentence; in HTML use `<caption>`.
   The caption names the subject and scope (for example, "Device support for
   `eigh`: RSTSR 0.11.0-alpha.1, feature `linalg`, row-major default"). Do not
   write only "Table" or "Overview".
2. **Explicit subjects.** Column headers name the data, and the leftmost column
   identifies each row with a stable key or explicit label. Do not leave a
   cell blank to mean "same as above". If a row is a variant of the previous
   one, repeat the subject or use a form key.
3. **Scope and snapshot.** State the crate and reference versions, feature
   set, dtype, order, shape, hardware/library assumptions, and source snapshot. This is the most
   important context for RSTSR's version-dependent capability tables.
4. **A local legend.** Define every status token, symbol, abbreviation, and
   special term before or immediately after the table. Do not rely on a page
   preamble that a search snippet will not carry. The legend is especially
   important for any table with verification values such as `not verified`.
5. **One fact per cell.** Use short noun phrases or code values, not paragraphs
   or nested HTML lists. Put a limit in a Notes/Requirements column or in a
   linked form record; do not hide it in a footnote.
6. **No visual-only semantics.** No color, merged cells, glyphs or superscript
   letters that require the caption to decode. Avoid `<br>` inside cells and
   avoid blank cells for unknown. Use `not verified`/`not applicable` explicitly.
7. **A declared completeness state.** Say whether the table is exhaustive or
   an excerpt, and where the complete list is. A hand-written excerpt of a
   generated dataset must be labelled as an excerpt.
8. **Provenance.** For generated facts, name the registry/test source and link
   the machine record; for hand-written facts, give the reviewed version/date.
9. **Stable row IDs.** A `Form key` or `Row key` is more useful than a display
   label alone. If the table is generated, the ID can link to a form record or
   the test that validates it.

These requirements help a human scan, a screen reader, and an extractor at the
same time. W3C/WAI, GOV.UK, Google and Microsoft guidance agree on the basic
points; the detailed citations are in [tables.md](findings/tables.md) §6.1–6.3.

### 8.2 The status vocabulary needs its own legend

The status model in §7.3 distinguishes implementation/callability from
verification, route, requirements and lifecycle. A table should expose at
least `Status` and `Conditions`, with separate `Route` and `Verification`
columns where they change the reader's expectations. Keep `deprecated` in a
lifecycle column, not in the status column. Use text, not `✓`/`✗`/`?`; the
latter have no universal meaning and are easy to lose in conversion.

Two specific pitfalls from the evidence:

- **A blank/unknown state becomes a negative claim.** SciPy's Array API
  aggregation counts functions without a capability declaration as
  unsupported; NumSharp keeps availability and oracle-verified evidence as
  separate columns. RSTSR must not silently turn "no test" into "not
  implemented" in a coverage percentage. Report `not verified` separately and
  exclude `not applicable` from denominators.
- **`deprecated`, `no analogue`, and `not in the standard` are not support
  statuses.** A NumPy-only API, an RSTSR extension, an Array API omission, or a
  discontinued function each has a different meaning. Define a separate
  correspondence column/lifecycle field.

### 8.3 Human views and machine views

| Question | Human surface | Machine surface | Canonical source |
| -- | -- | -- | -- |
| Which NumPy call corresponds to which RSTSR call, and what differs? | cheat sheet + difference guide | differences JSON/CSV | NumPy differences registry + correspondence data |
| Does this form work on my device, and how? | per-function API block + generated per-device page | capability CSV/JSON | capability ledger |
| What does row-major/column-major change? | order-semantics explanation + per-function notice | stable form/rule IDs | order-semantics contract |
| Which argument forms exist and what do they return? | API `# Overloads Table` + behavior table | overload/form records | source signatures + overload registry |
| Which operation is missing or unverified? | generated coverage page | coverage JSON + manifest with counts/scope | CI/test evidence |
| Where is X documented? | documentation map | manifest | page/API metadata |

For every table, consider whether it is an **explanation**, a **view of a
registry**, or a **lookup index**. Only the first can be maintained by hand
without a strong reason. The others should be generated and checked. A table
that appears in both the book and an API page should be generated from one
record, not copied.

Use **long-form records** for the canonical data: one row per
(api/form, condition, device) with explicit fields. A wide human matrix is a
pivot of those records. The tables study proposes a versioned YAML registry and
flat CSV/JSON snapshots with a manifest; the essential schema fields are:

- `id` (stable), `api` (resolvable public path), `form`/label;
- `device` (exact type) and, if needed, `family`;
- `implementation` (closed enum), `route`/mechanism, `verification`;
- `conditions` (feature/crate/runtime/dtype/shape/layout);
- `evidence` (test/oracle/manual record/exemption), `reason` for gaps;
- `lifecycle` (active/deprecated/removed, since/replacement);
- snapshot metadata (crate version, commit, date, feature set, reference pins,
  generator/schema version, counts/checksum).

This record is also the natural artifact for an AI consumer or a future
framework integration: it can be queried for a specific
version/device/function/form and joined to docs.rs API paths.

### 8.4 Presentation limits

- **Do not publish a very wide matrix.** A function-by-device table with more
  than about four to five device columns, multiple header levels, or many
  overload forms should be split by device family or operation family, or
  represented as a long-form table. A reader should not have to scroll
  sideways to see row labels. SciPy's small per-function tables plus generated
  coverage pages, and NumSharp's generated whole-catalog dashboard plus a
  hand-written boundary page, are useful examples of the split.
- **Do not make one table carry two axes at once.** Device support and
  row/column order are different axes; a device × order matrix would explode
  combinatorially. The order rules have a canonical home in the order page and
  a per-function notice; the device table should reference an order-specific
  condition only where it genuinely changes support. The same applies to dtype
  and shape restrictions: list the constraint; do not add a dimension for every
  combination unless the data genuinely has a cross-product.
- **Do not use the cheat sheet as the device matrix.** The NumPy cheat sheet
  already has assumptions and footnotes; adding a device column would make it
  a different, unstable table. Keep API correspondence, device support, and
  order behavior in separate views.
- **Counts are not automatically meaningful.** If a generated page shows a
  count/percentage, define the denominator and evidence model. "12 of 17 tested
  forms on Faer" is more interpretable than a bare "70%". Keep untested and
  not-applicable rows out of the same denominator.
- **Use accessibility markup for generated HTML.** GitHub-Flavored Markdown
  tables have no caption or row-header semantics and render the first column as
  ordinary data cells. If a generated support matrix is an authoritative
  accessible table, emit HTML with `<caption>`, `<th scope="col">` and
  `<th scope="row">` (or an equivalent renderer component). Markdown pipe
  tables remain fine for small explanatory tables with an explicit row-key
  column and a caption line, but do not assume they provide accessible header
  semantics.
- **Do not let a JavaScript dashboard be the only readable view.** NumSharp's
  coverage dashboards load their data from a separate `data` branch; the static
  capture shows the table shell, not the data. RSTSR should check in the source
  records and render static, reviewable tables; an optional interactive view can
  use the same data. A JavaScript-only table is invisible to text extraction,
  diff review and agents that do not execute JavaScript.

### 8.5 What RSTSR currently does wrong

The audit found the following table-specific defects; they are useful test
cases for the harness rather than reasons to reject the existing style:

- The book's NumPy cheat sheet leaves the NumPy cell blank for some RSTSR
  variants, using blank cells to mean "same as above", and uses an "Assuming:"
  data row rather than table metadata.
- Its order and stride assumptions are stated in prose/footnotes far from some
  individual tables; footnotes can be lost in derived Markdown.
- The Array API page uses single-letter statuses (`Y`, `C`, `P`, `D`, `T`,
  `Fixed`, blank) defined only at the top of a long page. A reader who lands on
  a section or an extracted table cannot decode them.
- The reshape ownership table uses multi-fact cells and `<br>`-style content.
- The docs contain stale capability claims (advanced indexing/sorting/concat
  and `expm`/`logm` described as unimplemented in older pages), which no table
  or CI check currently prevents.
- The docs.rs cheat sheet has row-level tests, but the book copy of the same
  facts is not checked against them. The tests protect one view, not the whole
  documentation system.

The response should be to fix the table contract and generation, not to remove
the cheat sheet's useful lead-ins and assumption statements. The existing
RSTSR skill already says to state assumptions before tables; that instinct is
right. This research adds the missing caption, stable ID, local legend,
completeness state, version snapshot, and machine companion.

## 9. Language and wording

### 9.1 One voice per page type, not one voice for the whole site

The style study found no single authority that resolves the voice question for
all page types. The defensible rule set is per surface. In particular, RSTSR's
current API third-person present-tense summaries should **not** be changed:
Rust RFC 1574 explicitly requires summaries such as "Returns ..." rather than
"Return ...", and API-reference examples in the major vendor guides are also
third person. The contrary imperative rule belongs to Python docstring
conventions (PEP 257/numpydoc), not to Rust API docs. RSTSR's local rule is
correct.

| Surface | Person/mood | Rules |
| -- | -- | -- |
| Tutorial (book) | "we" as the tutor plus imperative steps; present tense | Sequence steps, minimal explanation, show real output. "In this tutorial you will learn..." is discouraged; state the goal instead. |
| How-to guide (book) | second-person imperative/conditional | Start with the goal and preconditions; give steps; no teaching detours. Use "you" for the user. |
| Explanation (book) | descriptive third person; "we" for project rationale; past tense for history | Explain why, compare alternatives, state consequences. No procedural steps unless linking to a how-to. |
| Book reference / tables | third-person facts; must/must not | Austere, precise, versioned. Avoid narrative and promotional language. |
| Rustdoc API docstring | third-person singular present indicative summary | "Returns a view."; "Permutes the axes." One-line first sentence. Standard Errors/Panics/Safety/Examples. Do not start with "This function ...". |

Also use:

- **Present tense for current behavior.** "Returns a view." not "Will return a
  view." Put real history in the past tense with a version.
- **No future promises** ("will support", "coming soon") unless there is a
  tracked, versioned plan in a project/roadmap page. A reference page should
  say what exists now.
- **`must` / `must not` for required conditions**, not `should`. SciPy's
  contributor guide makes this explicit. Reserve `can` for ability/possibility
  and avoid `may` where it could be read as permission. Use `might` for
  uncertain outcomes.
- **Conditions before consequences.** "If `axis` is negative, it counts from
  the end." "Panics if ...". "Returns `Err` if ...".
- **Avoid "currently"** where a versioned statement is possible. "As of RSTSR
  0.11, ..." is checkable; "currently" goes stale.
- **No marketing adjectives.** Remove "fast", "powerful", "simple", "just",
  "easy", and unmeasured comparisons. If a performance claim is necessary,
  state the CPU/GPU, threads, dtype, features, and link the measurement.
- **Affirmative tone.** State a limitation and an alternative, not an apology
  or an aspiration. "Not implemented for `DeviceX`; use `DeviceY`" is better
  than "unfortunately we hope to add X soon".
- **Code font** for types, identifiers, features, and devices, with the full
  type at first use where its parameters matter. Use sentence-case headings.
- **Descriptive link text.** Link the concept at first use; do not use "here"
  or "this document". Avoid relying on a link for an essential fact.
- **Explain overloads and type-level concepts.** Define "overload" in ordinary
  language; show accepted call forms and a tested example, then the trait
  signature. Define terms such as view, Cow, device, backend, default order,
  c/f-contiguous, and dispatch once in a glossary.

The detailed preferred/avoided wording table and the citation record are in
[style-and-wording.md](findings/style-and-wording.md) §7.

### 9.2 Terms that need definition before the API reference

RSTSR uses several terms with overlapping everyday meanings. A public glossary
should distinguish at least:

- **device** (a concrete type) vs **device family** vs **backend library**;
- **default order** vs **row-major/column-major** vs **c-contiguous /
  f-contiguous**;
- **owned tensor**, **view**, **Arc-shared data**, and **Cow**;
- **fallible form** (`_f`) vs panicking convenience form;
- **specialized**, **generic**, **fallback chain**, **composed**, and
  **emulated** implementation routes;
- **implemented**, **conditional**, **not implemented**, **not applicable**,
  and **verification levels** (runtime CI, manual, host-only, compile-only,
  not verified).

The current book has no published glossary. The internal `CONTEXT.md` defines
contributor terms but is not a user glossary; the book should have a short one,
and API pages should link it rather than redefining terms differently. The
glossary should be stable and versioned; a definition change is a docs change.

### 9.3 What the current policy should clarify (without silent rewrites)

These are decisions for the maintainer, not edits made by this research:

- **"Reuse NumPy/Array API wording"** should explicitly mean *semantics*, not
  grammar. Do not import NumPy's imperative mood into RSTSR's third-person
  API summaries. Add a small good/bad example to the policy.
- **`# Notes of API accordance`** is non-idiomatic English, but it is a
  long-standing local heading used in many docstrings and referenced from
  contributor docs. Renaming it to `# API correspondence` (or a similar
  phrase) would improve readability but changes anchors and many references;
  do it as a deliberate migration, not opportunistically.
- **`# Overloads Table` / `# Migration Guide`** conflict with the policy's own
  sentence-case rule. Normalize them if the anchors can be migrated.
- **`_f` error documentation.** Minimal-tier `_f` variants often lack an
  `# Errors` section. Rust API Guidelines C-FAILURE expects errors to be
  documented; either add a short `# Errors` section or state the error
  conditions on the anchor. This matters more once device-specific failures
  are in the support contract.
- **Notice taxonomy.** The warning div is appropriate for a potential
  correctness/aliasing problem (for example, an order-dependent result). It is
  not appropriate for a mere preference or extension note. The policy currently
  uses the same markup for both; define the distinction.
- **Parameters/Returns completeness.** Add a rule for defaults, optional vs
  required, boolean/enum behavior, and the meaning of ownership and shape in
  returns. The overload system does not make the prose self-explanatory.
- **A book prose style guide.** The book's doc guide currently covers
  metadata, code embedding, and translation but not voice, person, tense, or
  normative language. Add a compact style section using the table above. Do
  not extend the rustdoc-specific policy to the book.
- **Terminology for device claims.** Prefer the status tokens and definitions
  in §7.3 over "supports/does not support" in running prose. If "official
  support" is used, define whether it requires test evidence.

The style study also notes that the current book's absence of a voice guide is
visible in mixed first-person/second-person copy, future-dated statements, and
warnings that are not all warnings. These are symptoms of the missing rule,
not reasons to rewrite everything at once.


## 10. AI-era discovery and information architecture

### 10.1 The machine surface already exists at the API layer

The strongest AI-era finding is also the simplest: RSTSR does not need a
parallel API documentation corpus. docs.rs already publishes, at the platform
level, an `llms.txt` telling agents to prefer rustdoc JSON over scraping HTML,
and RSTSR's crates have rustdoc JSON endpoints (`.../crate/rstsr/latest/json`;
verified 2026-12-16). That JSON contains public items, signatures, trait
implementations and doc comments. It is the right machine substrate for the
API surface. The scale matters: at 0.10.4 the facade JSON has 96 items, the
core JSON 9,978 items and 720,184 characters of documentation, and the
`rstsr-linalg-traits` JSON 916 items. A consumer should fetch one crate or one
item, not preload a whole crate tree on a hunch.

Its limits are equally important:

- It contains only what is in the doc comments and the build's public items.
  device support, dtype/shape constraints, runtime requirements and
  verification levels will not appear unless the docstrings state them.
- The JSON is per crate and reflects the crate's docs.rs feature set. The
  facade build does not represent the full device/feature matrix (its 0.10.4
  docs.rs feature set is default/openblas/linalg/sci/tblis/dlpack, and CUDA has
  a separate docs.rs configuration), so its JSON cannot answer "is this
  operation implemented for `DeviceCuda`?".
- Rustdoc JSON has a `format_version` that is not stable across Rust releases.
  A consumer must check it before parsing and pin the producer version. The
  JSON is not a stable cross-release API contract; treat its shape as versioned.
- The linalg free functions currently have no doc comments: the 0.10.4
  `rstsr-linalg-traits` JSON had 916 items but only 32 with doc text. The JSON
  gives signatures and feature metadata, but not the device contract for that
  large surface.
- At 0.10.4, 147 of 997 documented `rstsr-core` items mention a device and none
  mentions CUDA; those mentions are prose inside docstrings, not structured
  fields. The device ledger remains necessary.

The conclusion is that the harness should feed docs.rs (via docstrings), not
duplicate it. It should add only facts that rustdoc cannot know: the
capability/verification ledger, the version/feature baseline, and curated
navigation.

### 10.2 What the AI-aware examples actually do

- **NumSharp** is the closest example of a documentation site built as a data
  product. Its `llms.txt` carries a short description, installation, a
  quickstart, links to the central `NDArray`/compliance/fundamentals material,
  API and package links, supported-dtype notes and key concepts. Its coverage
  dashboard is generated from an artifact published by CI, and the compliance
  page separates "is the public API present?", "does behavior match?", and
  "does the operation need an optional backend?" with a manifest recording the
  snapshot. This is the most complete model in the study for separating
  presence, evidence, and optional-backend requirements. It is not a polished
  AI index, though: its generator globs Markdown files rather than using the
  navigation, which is why an orphan page and some empty-title dashboard
  entries enter the index; it also ships a 302 KB auto-generated
  `llms-full.txt`. Borrow the data separation, not the full dump.
- **PyTorch** has a site-wide `llms.txt` and per-page Markdown siblings. It is
  a useful proof that the pattern exists at scale, but not a model to copy: its
  `llms.txt` is a flat index with thousands of links and little description or
  grouping, and its `.md` files are derived from rendered HTML. The tables
  study verified that footnote definitions disappear and two-level table
  headers flatten in those files. The HTML and the Markdown can therefore
  disagree about a table.
- **docs.rs** is the best example of platform-provided machine access for a
  Rust crate: the same source produces human HTML and rustdoc JSON, and the
  platform's own guidance says to use the JSON for programmatic access.

**Recommendation.** Do not create an "AI-only" documentation branch, an
AI-specific prose summary, or a separate capabilities narrative. Build the
canonical human docs and the canonical structured data first; the AI surface
is a small, tested index over them.

Adoption is thin outside those examples. None of NumPy, SciPy, CuPy, xtensor or
the Array API spec published an `llms.txt` at the conventional path on the
probe date; NumPy/SciPy/CuPy/xtensor remain Sphinx sites with their usual
inventories and search, and the Rust projects rely on docs.rs (which publishes
both the platform llms guidance and JSON). NumSharp and PyTorch are the
exceptions, not the norm. This argues for a small index investment, not a new
documentation product.

Keep the two agent audiences apart. RSTSR already serves a **maintainer agent**
through `rstsr-agents/` and its skills/rules; that is not library-user
documentation. The missing audience is a **user agent** writing code with
RSTSR, which needs the install line, the semantic deviations, the API and
device facts, and the version. The book's `llms.txt` is for the latter and
should not duplicate the former's internal conventions.

### 10.3 Categories for machine consumers

The useful categorization is not "human information" versus "AI information";
it is by **what kind of claim** the information makes and **which surface owns
it**. A practical content model for RSTSR:

| Category | Examples | Human home | Machine home | Canonical source |
| -- | -- | -- | -- | -- |
| Normative API contract | signature, bounds, ownership, order, errors, panics | docs.rs item page | rustdoc JSON + docstring text | Rust source/docstrings |
| Capability and verification | device × form status, route, conditions, evidence | per-function API block; per-device book pages | capability JSON/CSV with manifest | capability ledger |
| Correspondence and differences | NumPy/Array API mapping, intentional differences | cheat sheet and difference guide | differences JSON/CSV | NumPy difference registry + correspondence data |
| Procedures | install, choose a device, migrate, handle errors | book how-to pages | llms.txt links to pages | authored MDX + tested listings |
| Concepts | ownership, layout/order, device identity, numerical model | book explanation pages; docs-only modules for docs.rs | page IDs/links | authored MDX/rustdoc |
| Project status and provenance | version, stability, review/AI-use state, release policy | version banner/about page | manifest + signed-off metadata | release/Cargo metadata + review records |
| Discovery index | what exists, where to start, what is canonical | docs map / navbar | `llms.txt`, docs manifest | generated from the above |

This model produces three useful rules:

1. **A fact has one canonical home.** The book may explain a capability, but
   the ledger is the source of the table's statuses; the API docstring may
   state a fact, but it is generated/validated from the same record. A
   machine consumer should be able to join Book ↔ API ↔ ledger by stable IDs.
2. **Stable keys are more important than pretty output.** Use canonical Rust
   paths, form IDs tied to the overload list, exact device type names, and
   version/commit/feature metadata. A table display label can change; an ID
   should not.
3. **Machine facts must be typed.** Do not ask an agent to infer "does
   `DeviceFaer` support `eigh`?" from a paragraph and a trait list. Publish a
   record with implementation, route, verification, conditions, and evidence.
   This is the same separation NumSharp uses and the same one RSTSR's existing
   NumPy differences registry should extend.

RSTSR already has a one-source/two-rendering precedent in the API surface: the
cheat-sheet, API specification and Array API pages are included in the crate
docs, so the same markdown appears in rustdoc HTML and in the `docs` field of
rustdoc JSON (with intra-doc links resolved). That is the model to extend for
API facts. The book's NumPy cheat sheet (`book/docs/numpy-cheatsheet.mdx`) is a
separate hand-maintained page, not the same source as
`rstsr/src/docs/cheatsheet.md`; it is another mirror to reconcile. An AI-only
API corpus would add a further rendering.

The AI study also warns, correctly, not to build a capability record without a
named consumer. In this proposal the consumers are concrete: the generated API
`# Device support` block, the per-device book pages, and the CI checks that
compare both to the ledger. If those are not adopted, the project should not
publish an extra record merely because it might be useful to a hypothetical
agent. The capability data is justified by the human documentation, not by an
AI product requirement.

### 10.4 `llms.txt`, Markdown siblings, and versioning

**Recommendation: add a small curated `llms.txt` to the book site, not a
duplicate corpus.** It should read like a short routing document:

- one-paragraph description of RSTSR and its scope;
- installation and quickstart;
- "learn" path and key concepts (ownership, order, devices, fallibility);
- "migrate from NumPy" path (guide + cheat sheet);
- API reference: docs.rs pages and rustdoc JSON (version-pinned);
- device support: per-device pages and capability JSON/CSV;
- differences registry and release/version policy;
- source repository/contributing;
- the `rt::` namespace and the four commonly missed deviations (`%` is
  matmul, tuple argument groups, `_f` fallible twins, row-major default) in
  the file itself, not only behind a link.

Use stable, versioned links. Do not point agents at `/latest/` for a
reproducible task. Do not include an `llms-full.txt` by default: PyTorch's
instance is disabled because of its size, and a complete concatenation is a
second, unvalidated copy of the docs. Do not include API tables, signature
lists, a sitemap transcription, or maintainer instructions. The docs.rs
platform guidance and the book's `llms.txt` should be enough to navigate.

The `llms.txt` format is defined by proposal v2.1 (November 2026) and
explicitly allows a file at any path, which fits a GitHub Pages project site such as `/rstsr/llms.txt`; a
`Base URL:` line makes relative links usable from a repository copy. This is
still a proposal, not a standard. Docusaurus itself has no built-in support; a
community plugin exists, but its output was not evaluated.
`draft-arsentev-llm-context-discovery-01`, an individual IETF draft on context
discovery (not endorsed by the IETF and with no formal standing), argues that
the convention imposes no obligation on consumers, and one measured deployment
saw zero retrievals of the file; no first-party
statement was found that a lab's crawler fetches `llms.txt` automatically. The
file is therefore cheap discoverability infrastructure, not a guarantee, and
not a substitute for static HTML and docs.rs JSON.

The book also has a zh-hans tree under `/rstsr/zh-hans/`. A separate entrypoint
there is optional; if added, it is path-scoped and should link to the same
canonical API and capability facts. Translations localize labels and prose,
not independently retype facts.

**Markdown siblings are optional, and only if generated well.** The RSTSR book
is authored in MDX with code snippets injected from `listings/`; raw MDX source
does not contain the resolved examples. A Markdown export must therefore be
generated from the resolved build/inputs, not by copying MDX source or by
converting rendered HTML. If the output is offered, use `rel="alternate"
type="text/markdown"` discovery, add a pointer back to the index on each page,
and validate code blocks, footnotes, tables, math, and internal links against
the HTML. PyTorch's generated `.md` files are evidence that an
HTML-to-Markdown converter is not a faithful documentation source. The first
version of the RSTSR AI surface can skip per-page Markdown entirely; `llms.txt`
+ HTML + docs.rs JSON + capability JSON covers the main jobs.

**Link checking is not provided by the site build for these static files.**
Docusaurus's broken-link setting must be extended, or a custom link checker
added, for `llms.txt` and any Markdown siblings; otherwise those links can rot
without failing the build. Version lines and pinned docs.rs URLs in the file
should come from the same constants as the page metadata, so a release cannot
update one and leave the other stale.

**Version the machine artifacts.** Capability JSON/CSV should have a
version-pinned path and a manifest with crate version, commit, date, feature
baseline, schema version, and generator. Rustdoc JSON already has a producer
version and a format version; the consumer must check both. The book should
either be versioned or clearly declare which release it documents. An index
that mixes a 0.10.4 API page with a 0.3.5 capability claim is worse than no
index.

### 10.5 Page metadata, stable IDs, and discovery

The current book schema has fields for version, date, translation and AI use.
At the snapshot, the user pages populate only a subset (for example,
`rstsr_version` and `ai_generated`; no date on `why-rstsr`), and there is no
page type, audience, stable ID, or related-API field. The values that exist are
manual and, at the snapshot, stale. For a future agent and for human search:

- add `doc_type` (or make it implicit from one canonical section structure)
  and an audience/task vocabulary;
- add a stable `id` for pages and section links;
- link pages to canonical API paths and related device IDs;
- generate version and review fields rather than hand-editing them;
- expose the metadata as a docs manifest or in `llms.txt` links;
- expose the local search index (or a plain search/page index): the current
  Docusaurus search index is loaded at runtime and is not present in the page
  HTML, so an agent that does not execute JavaScript cannot query it.

Section anchors need attention before an index cites them. The book uses
`book/src/remark-heading-numbering.js`, which injects "1.2" numbers into the
Markdown headings; Docusaurus then generates ids such as `#1-...` and
`#11-...`. Inserting a section renumbers every later heading and silently
breaks deep links to it. Heading numbers are decoration, not identity: prefer
semantic, stable ids (or perform one planned migration), and cite an item path
or page URL rather than "section 3.2". Avoid renaming headings that form part
of the stable contract. If `# Device support` is adopted, treat its heading as
a documented anchor.

The book already has static HTML and an XML sitemap, which is useful; it has no
`llms.txt`, no `robots.txt`, and no Markdown siblings. The sitemap is for
crawlers, not a substitute for a curated index.

### 10.6 AI generation and provenance

The current book guide says that, except for translation, directly generating
documentation with AI is "not recommended"; the website displays an AI-usage
badge derived from per-page metadata. A harness that uses AI to draft prose
would conflict with that policy. This research does not require such a change:
tables, metadata, indexes, link checks and boilerplate can be generated
deterministically from source without an LLM, and AI drafting can be a
separate, human-reviewed workflow if the project chooses to allow it.

If the project does use AI to draft any user-facing text or table:

- keep the real provenance (`ai_generated`, `reviewed`, translator/reviewer,
  date) and validate it; do not let an "AI usage No" badge sit on a page that
  was AI-drafted;
- define whether generated tables from curated data count as AI-generated;
  the current binary badge does not capture that distinction;
- require tests/ledger evidence for support claims and human review for
  semantics, regardless of who wrote the sentence;
- keep generated prose out of canonical normative places unless it has passed
  the same review as hand-written prose.

Finally, the "For AI Code Agents" text that is currently included in the
crate docs describes an internal contributor workflow, not the product API.
It should not substitute for a user-facing `llms.txt` or an API contract. The
book's development section can document the AI workflow for contributors; the
API pages should stay about the library.

## 11. What the harness should generate and verify

The recommendation below is a pipeline, not a new documentation system. It
uses the existing Docusaurus and rustdoc builds, the existing test/listing
flows, and checked-in data. The harness's job is to keep the generated views
faithful to the sources and to fail loudly when they are not.

### 11.1 Inputs

| Input | Used for | Ownership |
| -- | -- | -- |
| RSTSR source/docstrings, including `rstsr-core`, `rstsr-linalg-traits`, the facade and device crates | API items/forms, summaries, rustdoc JSON | crate maintainers |
| Trait impls, generated public items, Cargo features, crate metadata | implementation inventory, device register, build conditions | crate maintainers / features |
| Capability ledger (YAML/TOML/CSV; format to choose) | device status, route, verification, requirements, evidence | docs lead + device owners |
| NumPy differences registry, coverage CSV, cheat-sheet test triad | correspondence tables, coverage, book mirrors | existing tracking owners |
| NumPy reference pin and Array API spec version | comparison version in tables/manifests, compatibility claims | tracking/test owners |
| Tests, test selection/skips, CI workflows, device test READMEs | evidence levels and verification claims | test/CI owners |
| `book/` MDX, front matter, `listings/`, Docusaurus config/sidebar | narrative docs, tutorials, metadata, generated inserts | book maintainers |
| Release/tag/Cargo version, docs.rs crate metadata | version pins, docs.rs links, release books | release owner |

The capability ledger is the canonical data source for device facts. Trait
impls and tests seed it; they do not replace it. The NumPy difference registry
is the canonical source for intentional incompatibilities; docstrings and the
book mirror it. The docs.rs JSON is a verification/consumption artifact for
API signatures and presence, not the source of device coverage.

### 11.2 Outputs

- **API:** generated or validated `# Device support` blocks; no hand-edited
  copies in device/linalg crates. The generated text must be in the package
  before docs.rs builds it, and must have a stable heading anchor.
- **Book:** official device pages, function × device indexes, a generated
  known-gaps view, correspondence tables, page metadata/version banners, and a
  generated docs map. Existing listings and MDX components remain the authored
  source for tutorials.
- **Machine:** the capability ledger exported as JSON/CSV with a manifest;
  optionally a docs manifest/page ID index; a curated `llms.txt`.
- **Verification:** an API inventory diff or coverage report used by CI; a
  release report that maps evidence tiers to generated claims.
- **No output:** a duplicate prose API reference, an unvalidated Markdown
  conversion of HTML, an `llms-full` dump, or a second set of hand-written
  capability tables.

### 11.3 Generation boundary: checked in, not resolved at docs.rs time

docs.rs does not have the book, the ledger, network access, optional libraries
or a build environment that can compile CUDA. Therefore the per-item device
block must be materialized into the docstrings (or a generated included file)
before the crate is published. The book may generate tables at build time or
check them in; either way, CI must verify that the output matches the ledger.
Docusaurus and rustdoc builds must not need to query the capability service.

The same applies to feature sets. The facade docs.rs build is a different build
from a CUDA user's build. Generate the block from the ledger with explicit
conditions, rather than using the current docs.rs implementor list as a proxy
for support. Cross-crate type links must use absolute URLs when the type is not
in the current docs.rs build.

### 11.4 Validation gates

The gates should be organized so that a failure identifies an owner.

**Ledger/schema:**

- schema validation, enum closure, required fields, unique IDs;
- every `api` resolves to a public item/form and matches an overload-list form
  when one exists;
- every device type resolves in the official register; aliases are resolved;
- every `DeviceCudaPinned`-style non-compute device is handled by role;
- conditions contain only known feature/crate/library/hardware tokens;
- gaps and `not applicable` rows have explicit reasons/scope rules.

**Reconciliation with code/tests:**

- implementation rows correspond to an impl/route in the intended feature set;
  a new impl without a ledger row is a candidate failure;
- every public API item (explicitly including re-exported facade functions) has
  a reachable rendered docs page and an inventory entry; a thin generated facade
  page that leaves functions only in a hand-maintained table fails. NumSharp's
  `np` facade-page anomaly is the cautionary case (its cause was not resolved);
- all declared forms are consistent with the source's overload table/list;
- test/oracle paths and allowed exemptions exist; test skips are represented as
  conditions/evidence, not silently dropped;
- aliases and signature variants follow an explicit inheritance rule;
- `not verified` is reported separately from `not implemented` in coverage.

**Evidence truthfulness:**

- a row may not claim `runtime-CI` unless the mapped CI target has a runner of
  the required kind (today CUDA's hardware suite does not);
- `compile-only` and `host-CI-only` are not promoted to runtime verification;
- manual-only device types (for example MKL/BLIS/AOCL/KML in the current CI
  tiers) must not be labelled runtime-CI;
- generated claims cannot cite doc tests alone as hardware evidence.

**Docs build and prose:**

- `cargo doc` for the facade docs.rs feature set, each device crate's docs.rs
  feature set, and at least one all-in-tree feature configuration; warnings
  denied; links checked;
- doctests and `doc_draft` examples run under their declared feature matrices;
- book listings tests and Docusaurus build succeed with no broken links;
  Docusaurus's broken-link check does not cover static `llms.txt`/Markdown
  files, so add an explicit link check for those;
- generated tables/blocks are fresh (`--check`), include version/commit/date,
  and have their legends and captions;
- the NumPy reference pin and Array API spec version shown in docs/manifests
  match the test fixtures and tracking data; NumSharp's stale benchmark
  reference (NumPy 2.4.2 vs a 2.5.4 oracle) is the cautionary case;
- page metadata passes its schema; version/date fields are current; `llms.txt`
  links resolve and point to the right version.

**Human review:**

- semantics, conditions, failure modes, numerical guarantees, and the
  "official support" policy need human review. Automation can flag missing or
  inconsistent data; it cannot decide that a claim is true.
- prose that states a capability without a ledger-looking source should be
  flagged, but not automatically rewritten.

### 11.5 Workflow for a change

- **Add an API item or form:** author the docstring and tests, add/update the
  ledger form, regenerate the API block, and review the conditions. If the
  form is intentionally unsupported on a device, record it rather than leaving
  a blank.
- **Add a device implementation:** add the trait impl and tests, add/update the
  device register, add the per-device page/conditions, regenerate the affected
  index and API blocks. The docs gate should fail if the device is missing from
  the register.
- **Change an existing behavior:** update the code/test, the ledger, the
  affected API notes, and the book page in the same change. The docs harness
  should treat the capability ledger as code, with the same review expectations.
- **Release:** choose the version baseline, regenerate all blocks/pages, run
  all build/doc/link checks, publish the capability JSON and book with the
  release, and ensure docs.rs resolves exact version URLs.
- **Translate:** translate from a stable English source; generated tables
  should be localized labels over the same data, not independently hand-edited
  facts. Do not let translations become the canonical source.

### 11.6 A vertical-slice pilot

Do not start by generating the whole API. A pilot with one nontrivial operation
family is enough to settle schema, grouping, and review:

1. Choose one linalg operation with different forms/device coverage (the
   multi-device study uses `eigh` as an illustrative case because it has
   standard and generalized forms, CPU/Faer/BLAS/CUDA coverage, and runtime
   policy conditions). Reconcile its forms with the existing overload list.
2. Seed the ledger for CPU serial, Faer, CPU BLAS (including at least one
   library-specific exception), CUDA, and the transfer endpoint role where
   relevant. Do not invent verification: record actual CI/manual evidence.
3. Generate the API block, the per-device sections, a small function × device
   index, and the JSON; check them against the CUDA/BLAS crate docs and tests.
4. Add the format/legend/style rules and one table; run the docs builds, links,
   and freshness checks. Use the result to decide whether the public status
   labels should be `implemented`/`conditional` or a policy-derived
   `supported` label.
5. Only then expand to the whole linalg family and the rest of the API.

This order catches the hard problems (forms, feature combinations, verification
levels, docs.rs feature-set limits) before a large table is generated and
before the book structure is committed to a presentation.

### 11.7 Non-goals

The harness should not replace docs.rs or Docusaurus, introduce a second
general-purpose documentation platform, require an LLM to render pages, or
publish a parallel "AI version" of the documentation. It should also not build
an MCP server, a hand-written API JSON, or an OpenAPI document without a named
consumer; for RSTSR's size, docs.rs's rustdoc JSON plus a small curated
`llms.txt` is enough. Its value is making the existing sources produce
trustworthy API/book/machine views and making drift visible.


## 12. Decisions and recommended next steps

The following are the decisions this research believes should be made before a
documentation harness is implemented. "Recommended default" is a proposal, not a
decision recorded on the maintainer's behalf.

| ID | Decision | Recommended default | Why it is blocking / ripple |
| -- | -- | -- | -- |
| D1 | Version and publication model | One canonical book host; state the RSTSR release and the NumPy/Array API reference versions the book documents; pin docs.rs links to that version; add versioning if old books must coexist | Every capability table, API link, and AI artifact needs a version; the current 0.3.5 / 0.7.9-listing / 0.10.4-docs.rs / 0.11-workspace split prevents trustworthy claims |
| D2 | Scope of the API-doc policy | Extend the policy conceptually to every published public API surface, including generated linalg functions and device-crate public docs; keep `rstsr-core` as the implemented starting point | `rt::linalg` functions are currently signature-only; device support cannot be attached if the item has no docstring |
| D3 | Meaning of "official support" | Define whether it requires runtime evidence; until defined, use "implemented" plus verification level and avoid the unqualified word in tables | Determines the support table, CI expectations, release claims and what "CUDA supported" means |
| D4 | Capability ledger granularity | Unit = semantic API form × concrete device type; groups (CPU BLAS) are presentation only; include route, verification, requirements, lifecycle, evidence | Avoids false generality; forms and per-library exceptions (for example KML) must be visible |
| D5 | API device-section placement | A canonical `# Device support` section after the row/column notice and before the overloads table/parameters, with one-line form for uniform support | Puts a cross-cutting contract where readers look; requires an explicit policy amendment |
| D6 | Book IA, anchors and navigation | Adopt the target sections in §4.2; add a docs landing page, a quickstart, a top-level API map/link, and the device pages; replace numeric heading ids with stable anchors; expose the local search index or a plain page index | Fixes the current first-hour path, missing `/docs/`, lack of a top-level API map/navigation, and the absence of device material; numbered heading ids (`1-...`) break on renumbering, and the Docusaurus search index is runtime-only |
| D7 | Device book views | Per-device pages primary; generated function × device index secondary; no device × order matrix | Gives users a task-relevant view and backend users a gap view without an unreadable matrix |
| D8 | Table contract | Require caption/lead-in, explicit subjects, scope/version, local legend, no blanks/merges/visual-only meaning, stable IDs, and a generated machine companion for capability tables | Prevents the current blank/footnote/ambiguous-status problems; enables accessibility and extraction |
| D9 | Style guide | Add a compact book style guide using the per-surface rules in §9; keep API third-person present; use "must", not "should"; remove future promises | The book currently has no prose authority and its voice/date claims drift |
| D10 | AI surface | Publish a small versioned `llms.txt` routing to the book, docs.rs, docs.rs JSON and capability JSON; no duplicate API prose; no `llms-full` by default; Markdown siblings only from resolved source | Gives agents a stable entry point without creating a second, lossy documentation corpus |
| D11 | AI/provenance policy | Keep the current "no direct AI generation of prose" default if desired; generate tables/metadata deterministically; if AI drafts prose, define review and truthful provenance first | The current guide and badges are not ready for an AI-generated prose harness; generated tables still need a provenance definition |
| D12 | Data and code ownership | Co-version the capability ledger and generators with the RSTSR code they annotate; trajectory stays research only; define the owner of each table/record | Docs.rs/CI need the data at release; keeping it outside the code repo recreates the isolation problem |

### Recommended order

1. **Repair trust first.** Resolve D1, fix the stale device/CUDA/generalized-eigh
   claims, fix the docs landing/API navigation, and remove/qualify the
   contradictory readme-on-docs.rs device statements. Do not build new
   structure on these facts.
2. **Fix the policy boundaries.** Decide D3 (support/evidence), D2 (scope) and
   D5 (device-section placement). These are small policy changes with large
   leverage; they should be recorded before generated content starts.
3. **Pilot the ledger.** Implement D4 for one linalg form family and the
   relevant device types, generate a per-function block, a per-device page and
   the JSON, and add schema/evidence checks. Use the pilot to choose the public
   display vocabulary.
4. **Restructure the book.** Apply D6–D9, preserving old URLs with redirects.
   Build the target IA incrementally; do not rewrite every page at once.
5. **Expand generation.** Cover the rest of the linalg surface and existing
   cheat-sheet/difference tables. Add the CI freshness and truthfulness gates.
6. **Publish the AI surface.** Add D10 only after the data and versioning are
   stable; add optional source-derived Markdown later if a real consumer needs
   it.

### Open questions for the maintainer to resolve

- Which release should the book document, and is a second "development" book
  needed? (D1)
- Does "officially supported" require CI runtime evidence, or may a recorded
  manual hardware verification count? What is a "preview" operation? (D3)
- Are CPU BLAS types separate official devices or one family for public
  claims? If grouped, how are per-library exceptions such as KML represented?
  (D4)
- Is the public display vocabulary `implemented`/`conditional`/`not
  implemented`, or a policy-derived `supported` label? (D3)
- Should device support include only linalg, or all operation families
  (elementwise, reductions, manipulation, interop)? The same architecture
  applies, but the initial scope determines the work. (D4)
- Is the canonical book host GitHub Pages or Read the Docs, and how are old
  links preserved? (D1)
- Does the project want an AI-generated prose workflow, and if so what
  provenance/review fields are required? (D11)
- Which artifacts are allowed to be generated and checked in? (D10/D11)
- Where should the ledger and generators live, and who owns an entry when an
  API or device changes? (D12)

The full gap list from the RSTSR audit, including questions not repeated here,
is in [rstsr-current-state.md](findings/rstsr-current-state.md) Appendix B.
The current findings are a snapshot; the next design session should re-check
factual claims against the then-current `rstsr` commit.

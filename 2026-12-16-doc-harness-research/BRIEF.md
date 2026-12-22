# Documentation harness research — brief

Date: 2026-12-16. Authoritative checkout for this task: `rstsr-improve-trajectory` at
`e728bb88`; reference RSTSR checkout at `ee3caaab`. No tracked RSTSR repository is
edited by this task.

## Goal

Prepare the research base for **RSTSR documentation generation**:

- **User documentation** published as the Docusaurus book
  (<https://restgroup.github.io/rstsr/>).
- **API documentation** published as rustdoc on docs.rs, with the docstrings
  authored in the RSTSR crates.

This task is research, not drafting. The output should let a later design session
choose a document model, page templates, docstring schema, table conventions,
device-support presentation, and an AI-agent-facing index.

The user asked for a comparative study of **NumPy, SciPy, CuPy, PyTorch,
xtensor, Rust ndarray, and NumSharp**. All seven are in scope. Comparisons must
name the exact version/commit examined.

## Questions to answer

### Across every library

1. **Organisation**: top-level navigation and categories; tutorial / how-to /
   reference / explanation split; versioned docs; generated vs hand-written
   pages; search; API index structure.
2. **Audience**: what is introduced to first-time users, what is deferred to
   advanced users, and how concepts / domain vocabulary are sequenced and
   cross-linked. Identify the "first hour" path.
3. **Docstring anatomy**: sections and order, parameter/return/error wording,
   examples and doctest policy, cross-references, version notes, tables, and
   how the page is generated (hand-written vs autodoc vs templates).
4. **Fundamental differences from NumPy** — because of language, design spirit,
   backend, ownership, layout, or type system — and how their docs teach those
   differences. This is not a feature checklist; it is a study of how a reader
   is taken from NumPy expectations to this library's model.
5. **Tables**: when tables are used (comparisons, compatibility, signatures,
   layouts, devices, dtypes); how a reader is given the table's context; cell
   content and formatting; captions/prose; any machine-readable companion.
6. **Wording**: the actual style rules and conventions the project follows, with
   links to the source. Note tutorials, reference, and API pages may differ.
7. **AI-era affordances**: any `llms.txt`, `llms-full.txt`, agent-oriented docs,
   machine-readable indexes, stable IDs, glossaries, structured API metadata,
   or explicit guidance on using docs with coding agents. Record absence too;
   do not invent features.
8. **What to borrow for RSTSR** and **what not to copy**.

### RSTSR-specific questions

9. **Device support in API pages**: RSTSR functions can be implemented by
   several device back ends with uneven capabilities. How do the studied
   libraries tell the reader which devices/backends implement an operation and
   which arguments or behaviours differ (PyTorch, CuPy, JAX where relevant)?
   Evaluate: prose caveat, badge/table, feature-specific note, separate overload
   or entry point, capability trait/query, or a combination. Consider that a
   docs.rs page is read without the book, and that a book page may need the
   reverse index (function × device).
10. **Table context for humans and agents**: propose table shapes that make the
    subject unambiguous without surrounding prose, and that survive text
    extraction. Distinguish a human scan target from a machine-queryable record.
11. **Language**: what wording rules are appropriate for user docs and API docs
    of a scientific numerical library: voice, tense, signposting, defining
    overloads and type-level concepts, caution/warning text, and avoiding
    promises the implementation does not make. Use authoritative style guides,
    not blog summaries.
12. **AI-era information architecture**: how to separate stable explanatory
    prose from volatile capability tables, how to give each fact one canonical
    home, and what machine-readable companion artifacts are worth generating
    (if any) without assuming an AI product requirement.

## Required shape of each findings file

Use these top-level headings so the synthesis can compare files easily:

1. **Snapshot** — version/commit/date, local path, official docs URL, doc build
   system, generated pages vs source of truth.
2. **Information architecture** — with navigation evidence.
3. **Audience path and conceptual load**.
4. **Docstring / page anatomy** — show one representative example and note
   variation. Quote short excerpts, not whole pages.
5. **Deviations from NumPy and how they are taught**.
6. **Tables and context**.
7. **Wording and language conventions**.
8. **AI-agent affordances**.
9. **Transferable design choices for RSTSR** — explicitly split "borrow",
   "adapt", and "do not copy". Tie each to a concrete RSTSR need.
10. **Evidence and citations** — local paths, URLs, commit hashes.

## Working rules

- Use primary sources: the project's own docs, source docstrings, documentation
  source files, style guides, and specs. A secondary article can lead to a
  primary source but is not the evidence itself.
- Cite every substantive claim. Prefer a local path (with file and line or
  function name) or a URL. Note the date accessed for web sources.
- Distinguish observation from interpretation. Label recommendations clearly.
- Local reference checkouts are read-only. Do not modify them. Cloning missing
  repositories into `~/Git-Others/` is allowed, using a path that does not
  collide with another agent's checkout.
- Do not edit any tracked RSTSR repository.
- Write only your assigned output file and scratch files under
  `scratch/<agent-name>/` in this task directory.
- Keep evidence proportional: thorough but not a dump of copied pages. Short
  quotations of the exact wording that matters are ideal.
- If a source cannot be reached, say so and state what was verified locally.

## Reference checkouts and source locations

- NumPy: `~/Git-Others/numpy` (2.5.2 release prep, `48fecee545`), docs under
  `doc/source`, docstrings in `numpy/`.
- SciPy: `~/Git-Others/scipy` (`791ccf2df0`), docs under `doc/source` and
  docstrings in `scipy/`.
- CuPy: `~/Git-Others/cupy` (`8f7a35d16a`), docs under `docs/source`.
- PyTorch: sparse checkout at `~/Git-Others/pytorch` (may still be cloning when
  you start); official docs at <https://docs.pytorch.org/docs/stable/>.
- xtensor: `~/Git-Others/xtensor`; docs under `docs/source`.
- Rust ndarray: `~/Git-Others/ndarray`; docs build via docs.rs and `cargo doc`.
- NumSharp: `~/Git-Others/NumSharp`; find its actual docs location before
  assuming the repo contains the published site.
- RSTSR: `~/rstsr_pack/rstsr`; book under `book/`; policy skill at
  `rstsr-agents/skills/api-doc-conventions/SKILL.md`; current online book
  <https://restgroup.github.io/rstsr/>.

## Related existing RSTSR material to read (read-only)

- `rstsr/book/dev/doc-guide.mdx` — current book conventions: MDX metadata,
  embedded tested code via `listings/`, Ferris icons, build-no-warning rule.
- `rstsr/rstsr-agents/skills/api-doc-conventions/SKILL.md` — current rustdoc
  policy (anchor/variant, Overloads Table, API accordance, examples, tiers).
- `rstsr/rstsr-agents/skills/api-cheatsheet-conventions/SKILL.md` — the table
  pages that already exist.
- `rstsr/book/docs/*.mdx` — current user-facing pages, including
  `numpy-cheatsheet.mdx`, `for-numpy.mdx`, `order-issue.mdx`, `warning.mdx`.
- `rstsr/rstsr-core/src/docs/` — API specification / Array API conformance
  pages.

The later synthesis will judge these against the external evidence; they are
not assumed correct.

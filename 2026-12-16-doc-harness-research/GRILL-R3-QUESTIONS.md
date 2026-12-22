# Grilling round 3 — BLAS detail, status displays, book surfaces, translation practice, closure

Date: 2026-12-16. Agent-authored. Answers go in `GRILL-R3-ANSWERS.md`
(user-owned; the agent never creates or edits that file). Answer `yes` to accept
a recommendation; edit inline for a different answer.

This is intended to be the last policy round. The remaining details after it
(schema and column layout, prose, test cases, workflow mechanics) are
implementation details to settle in the plan, not new product decisions.

## Round 2 answers, transcribed from screen

Received on 2026-12-16 after the round-2 commit. Verbatim:

> Q2: Emmm, I think that on BLAS devices, better to be categorized together,
> not separating them, so that the table will not be too large sized. If any
> device that has its own specific behavior, then record that behavior
> specifically.
> On HIP, okay.
>
> Q4: Emmm, I'm not sure if the rstsr-book part will be changed frequently or
> not. I think we should let some skill to notice that though english first,
> should simutaneously translate to chinese. chinese will just be a translated
> language in most cases, the wording not fully verified or the best, but will
> still on parity to english part and should not lag.
>
> Q5: Yes but I may think that "pitfall" wording emmm to pessmisive, and you
> can find some more neutral or positive wording on this.
> On other questions, or the unanswered parts of questions, follow your
> recommendation.

Read as:

- Round-2 Q1 and Q3 were accepted through the final line. The single
  always-main book, exact-version links, no archives, and generated version
  labels stand; so does the generated, feature-independent `rstsr` facade
  device-documentation entry.
- Q2 accepts the public CPU BLAS grouping and asks that only backend-specific
  behavior be recorded separately; HIP/ROCm is accepted. The unresolved part
  is how per-backend evidence and "officially supported" sit behind that
  grouped row.
- Q4 requires English to remain the source language while zh-hans is
  translated in the same change, with parity and no lag. The Chinese wording
  may be machine-produced and less polished; that does not excuse missing or
  stale translations. A skill is wanted to notice and enforce this.
- Q5 keeps the public page in scope, but its public wording must not be
  pessimistic ("pitfall"). The earlier recommendation not to create a separate
  general usage skill remains accepted through the final line.
- The moving-main refresh requirement from round 1 remains in force.

## State and facts

- No implementation has started. No RSTSR tracked file has been modified and
  `rstsr` `main` is still `78c4c311` (2026-12-16).
- The `rstsr-agents` skill tree has no book-documentation skill. The closest
  policy is the `rstsr-core`-scoped `api-doc-conventions` skill, plus
  `book/dev/doc-guide.mdx` for the book.
- `book/dev/doc-guide.mdx` already requires the corresponding translation file
  and a warning-free `npm run build`; its translation rule is one-to-one. The
  repository has `npm run write-translations` for Docusaurus i18n JSON, but no
  check that a changed English page received a matching zh-hans page change.
- The book builds for GitHub Pages and Read the Docs, and both hosts answered
  when the research audited them. The current README treats GitHub Pages as
  canonical. Old docs.rs pages (for example 0.10.4) still contain old book
  links and cannot be edited in place.
- The report's target IA (D6–D9), machine surface (D10), and data ownership
  (D12) were recommended but have not been implemented. The report's original
  D4 made CPU BLAS a presentation grouping over per-backend records; round 2
  keeps the grouping for public tables.
- The research report is [SYNTHESIS.md](SYNTHESIS.md). Its decision table is
  §12; the book IA is §4.2, the device model §7, and the vertical-slice pilot
  §11.6.

## Questions

❓ **Q1 — CPU BLAS evidence and the official-support unit**: The public tables
will show one CPU BLAS row, with backend-specific behavior recorded where it
actually differs. The remaining question is the evidence and support behind
that row. Should the ledger retain per-backend records (OpenBLAS, MKL, BLIS,
AOCL, KML, Accelerate) and a CPU BLAS detail page retain their evidence levels
and exceptions, while the default function/device tables show the single class
row and link to that detail? Should "officially supported" continue to be
evaluated per concrete backend, so a CPU BLAS class row never implies that all
backend libraries are officially supported when some are only implemented or
not runtime-verified? Function-specific backend behavior should be noted on
the affected function and class detail page.

➡️ Yes. Keep the per-backend facts in the ledger and the CPU BLAS detail page;
show one CPU BLAS row in normal tables, with a compact pointer to the evidence
when the class has varying verification. Official support is evaluated for a
concrete backend (OpenBLAS, MKL, BLIS, AOCL, KML, Accelerate) under the
round-1 definition; a class row must not promote a code-only backend into an
unqualified support claim. Record backend-specific behavior (for example any
KML-specific limitation) on the affected function and the class detail page,
not by splitting every table into six rows.

---

❓ **Q2 — Public status vocabulary, preview labels, and the API section**: Do
we use the factual vocabulary in public API/book tables—implementation status
(`implemented`/`conditional`/`not implemented`/`not applicable`) plus separate
route, verification (`runtime-CI`/`runtime-manual`/`host-CI-only`/
`compile-only`/`not verified`), and conditions—with no unqualified "supported"
token? Do we treat "officially supported" as a policy-derived view of those
facts, not an extra status that can hide the evidence? Should we avoid
inventing a new "preview" support state and use the development/version label
(and, where a page needs it, a separate stability facet) instead? Place the
canonical `# Device support` section after the row/column-major notice and
before the overloads table/parameters; use a one-line form for uniform
support and a compact table/list only when the facts vary.

➡️ Yes. Keep the factual layers primary; use "not verified", never "not
tested", for absent evidence. Reserve a derived "officially supported"
statement for concrete device/form claims that meet the accepted policy, and
do not put an unqualified "supported" status in the ordinary table path. Do
not add a `preview` support status: this is a pre-release/version and
stability question, not a device-support state. Use the repo's version banner
and, if needed, a separate stability facet. Put `# Device support` after the
order notice and before the overloads table/parameters; uniform support is
one line, with a compact table/list only for genuine variation.

---

❓ **Q3 — Book target, canonical host, and old URLs**: Should we adopt the
report's target book IA and contracts (Start here / Learn / How-to /
Explanation / Reference / Development, with a docs landing page, quickstart,
top-level API map, per-device pages, generated function × device index and
known-gaps view, stable anchors, and the table/style contracts) as the target,
implemented incrementally? Should GitHub Pages be the single current book
site, with Read the Docs no longer a parallel current site—redirected,
archived with a clear notice, or otherwise retired where project-controlled,
and flagged as a manual step where it is not? Should existing GitHub Pages
URLs be preserved with redirects when pages move? Historical docs.rs versions
remain as they are; current and future versions point to the canonical site.

➡️ Yes. Adopt the target IA and contracts as the target, not as a demand to
rename everything in one change; preserve old GitHub Pages URLs through the
Docusaurus redirects. Make GitHub Pages the sole current host. Treat Read the
Docs as non-canonical and remove/deprecate the parallel current copy where
the repository and project settings allow; if an RTD setting needs the
maintainer, record it as a manual release/cleanup step. Old docs.rs versions
(such as 0.10.4) cannot be rewritten; only current and future docs will link
to the canonical site.

---

❓ **Q4 — Machine surfaces, generation boundary, and ledger ownership**: Do we
adopt the report's machine surface—a small versioned `llms.txt` routing to the
book, docs.rs, rustdoc JSON, and capability JSON; no `llms-full` or second API
prose corpus; optional Markdown only from resolved source—as a later stage,
after the data and versioning are stable, and not as part of the first
vertical slice? Do we co-version the ledger, schema, generators, and checked-in
generated artifacts in `rstsr` (the trajectory stays research only), with
deterministic generation and freshness checks? Should the ledger entries be
maintained with the affected API/device families, with the docs harness and CI
checking freshness rather than a separate manual owner per table?

➡️ Yes. Adopt D10 as the later machine surface, not first-slice scope. Keep the
ledger, schema, generators, and checked-in generated artifacts co-versioned
with the RSTSR code; the trajectory remains research only. Generated API
blocks, book tables, and machine files must be deterministic and freshness-
checked. Ledger entries belong with the feature/device changes they describe,
with the docs harness/CI as the validation gate. Do not create a second prose
API corpus, `llms-full`, or hand-maintained duplicate tables.

---

❓ **Q5 — Coverage and the first vertical slice**: Is the eventual device-
support coverage all published public API families, staged by family, or only
linalg for now? Should the first vertical slice be the `eigh` form family
(standard and generalized), seeded for Serial, Faer, CPU BLAS as one class
with at least one backend-specific exception, CUDA, and HIP (with the transfer
endpoint role where relevant)? Should the first slice generate only that
family, its API block, book device view, capability JSON, and checks, then
pause for review before expanding?

➡️ Yes to all three. Treat all published API families as the eventual scope,
starting with linalg. Use `eigh` for the first slice: it has nontrivial forms
and current paths in the relevant backends, and it forces the CPU BLAS
grouping question to be resolved. Seed the five public classes, with a real
backend-specific exception if the evidence supports one, and produce the API
block, per-device book view, machine JSON, and validation gates for that family
only. Pause for review at that boundary; do not expand to the whole linalg
surface or the site in the first run.

---

❓ **Q6 — Translation parity skill and check**: Should we add a new
`book-doc-conventions` skill to `rstsr-agents/skills` for book editing, plus a
docs-harness check that detects an English book page changed without its
zh-hans counterpart being updated? The skill would make English the source,
require the zh-hans translation in the same change, accept best-effort machine
Chinese (wording may be less polished), require parity and no lag, and point to
the existing book guide and build checks. The check would catch presence/lag;
semantic translation review remains a review responsibility.

➡️ Yes. Add `book-doc-conventions` as the operational book-docs skill and wire
a parity check into the harness. English is authored first, then translated
in the same change/PR; Chinese can be machine-produced and less polished, but
must not be missing or stale. The skill is loaded when book pages are edited,
so it costs nothing when the book is not changing. The existing doc guide
remains the reference and is updated to point to the skill. The check detects
changed English sources with missing/unchanged zh-hans counterparts; semantic
correctness stays with review.

---

❓ **Q7 — Public page wording**: The public page is accepted, but "pitfalls"
is too pessimistic. Is **"Usage notes"** the right public title, with neutral
headings (for example "Matrix multiplication with `%`" and "Transpose reverses
all axes"), and with "pitfall/gotcha" kept out of public-facing titles and
prose? The alternative I considered is "Behavior notes".

➡️ Yes. Use **Usage notes** as the public title. Keep the page practical and
verified, with descriptive rather than warning-style headings. "Behavior
notes" is the fallback if you prefer it; avoid the pessimistic wording in the
public surface even though the research notes may use it internally.

---

## After these answers

If the recommendations are accepted, the policy frontier is empty. The next
step is a `GRILL-OUTCOME.md` recording the agreed decisions, then an
implementation plan. Nothing in this grilling starts the automated workflow.

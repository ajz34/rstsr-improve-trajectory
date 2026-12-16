# Grilling round 2 — version links, device evidence, facade entry, locales, pitfalls

Date: 2026-12-16. Agent-authored. Answers go in `GRILL-R2-ANSWERS.md`
(user-owned; the agent never creates or edits that file). Answer `yes` to accept
a recommendation; edit inline for a different answer.

The round-1 answers arrived on screen, so they are transcribed below as
agent-authored background rather than written into an answers file.

## Round 1 answers, transcribed from screen

They were received as two messages on 2026-12-16. Verbatim excerpts:

> The current book guide discourages direct AI generation.
> Now AI generation will be adopted and generally accepted.

> Q2: Be more specifically, target main branch, record as 0.11. But well, I
> think that if the automatic docs workflow or the docs skill works, and if we
> re-check docs before release, is that the numbering on version not that
> important? It will probably always match the latest version (main branch).
>
> Q3: We may probably have tests on ROCm/CUDA/Faer/OpenBLAS devices; the
> AOCL/MKL/Accelerate devices are of tier2 and usually also have hardware
> verification, BLIS/KML support on code but not ensured to pass test. When
> documenting, I think Serial / Faer / CPU BLAS / CUDA / HIP classification
> (unless special BLAS backend have its own behavior). On HIP, we currently
> support ROCm, but in future will verify if we can support DTK (Hygon).
>
> Q6: On API doc, yes. And we regard that crate `rstsr` is the entry point, so
> if device-specific docs to be introduced (especially cuda and hip), should
> let crate `rstsr` have its documentation entry.

> Q7: Yes. But just as a remainder, RSTSR may update its main branch during
> your work, and in some proper time you need to keep an eye out.
> Other questions follow your recommendation.

The first excerpt is the Q4 answer (the owner quoted the round-1 fact before
answering).

Read as: Q1, Q5, and the recommendations not explicitly modified above are
accepted. Q2's "main / 0.11" and Q3's classification and evidence notes are
refinements, not rejections; Q4 accepts direct AI generation generally; Q6
accepts the API-policy extension and adds the `rstsr`-as-entry requirement;
Q7 accepts documentation tooling/tests/CI and adds the moving-main constraint.
If any of this reading is wrong, correct it in the R2 answers.

## State and facts

- No implementation has started. RSTSR `main` is still the base recorded for
  these answers: `78c4c311` (2026-12-16), seven commits after the research
  snapshot `ee3caaab`.
- The public RSTSR book deploy is triggered from `main` (the
  `book-pages` workflow). The docs surface therefore moves independently of
  crates.io/docs.rs releases.
- Docs.rs was checked on 2026-12-16:
  - `https://docs.rs/crate/rstsr/latest` shows **0.10.4**.
  - `https://docs.rs/crate/rstsr/0.11.0-alpha.1` exists and was published
    2026-12-15. Its rendered readme still says CUDA/HIP are for the "near
    future" and its device table stops at CUDA, while current `main` readme
    documents CUDA and HIP as available. So even an exact 0.11 pre-release
    page currently lags current `main`.
- The `rstsr` crate's docs.rs feature set has no `cuda` or `hip` features (the
  CUDA toolkit/ROCm are absent from docs.rs). The device crates have separate
  docs builds with `docs` features (`rstsr-cuda` pins a CUDA ABI; `rstsr-hip`
  pins a ROCm ABI). The facade's current readme already links to CUDA/HIP
  backends, but there is no generated facade device-documentation entry.
- The book is fully translated for its user pages and partially translated
  for development pages. The book guide requires translations and an
  `ai_generated: translated`-style record; the existing policy is being
  amended to permit general AI generation.
- RUAA's `rstsr-usage` skill was reviewed as weak calibration. It is
  pointer-first, contains a "pitfalls not obvious from the tables" section
  and project-specific usage conventions, and is pinned to RSTSR 0.10. It
  explicitly describes itself as guidance for human-propose/agent-implement
  work, not agent-automatic work.

## Main-moving operating rule (from Q7)

The implementation base must be recorded before work. Before final review and
acceptance, the branch is reconciled with current `main`; if API or docs
sources have changed, the documentation facts and checks are re-run rather
than carrying the old snapshot. Semantic conflicts stop the run for a new
decision. This round's questions do not start that implementation.

---

❓ **Q1 — Version labels and pre-release API links**: The version label
itself should not be a hand-maintained issue; I agree it can be generated
from the workspace. But the link target still matters. The public book is
deployed from `main`, docs.rs `/latest` resolves to 0.10.4, and the published
0.11.0-alpha.1 docs currently predate current `main` (HIP is not in them).

Should the docs harness keep one always-main book (no version archives) with
generated exact-version/commit labels, use exact-version docs.rs links
derived from the workspace, mark targets that are not published yet as
"unreleased" rather than falling back to `/latest`, and verify all links at
release? Alternatively, publish the public book only from releases, or add
versioned book/preview-rustdoc infrastructure.

➡️ Yes. Keep one always-main book on GitHub Pages, with no versioned archives
for now. Derive the version and commit from the workspace; do not hand-edit
per-page version numbers. Point API links at the exact version rather than
`/latest`; if a target version is not yet published, label it "unreleased"
or omit the link rather than silently sending readers to another version.
Generate a short development/number notice while main is ahead of releases,
and make the release gate re-check version labels, docs.rs links, and the
targeted API content. The number is not the important part; the target of the
link is.

---

❓ **Q2 — CPU BLAS evidence and HIP runtime**: The five public classes are
adopted: Serial, Faer, CPU BLAS, CUDA, HIP. Within CPU BLAS, concrete
backends have different evidence (OpenBLAS has tests; MKL/AOCL/Accelerate are
tier2 and have hardware verification as you noted; BLIS/KML are code-only and
not known to pass tests). Should the canonical ledger still keep per-backend
facts, while the public default is a CPU BLAS class row with attached
per-backend evidence and exceptions, rather than one aggregate CPU BLAS
status? And should HIP be a class with `ROCm` as the current runtime, with
DTK/Hygon not advertised until it is verified?

➡️ Yes. Keep per-concrete-backend records (OpenBLAS/MKL/BLIS/AOCL/KML/
Accelerate) so evidence and backend-specific behavior are not lost; present
the five classes, with CPU BLAS expanding to the backend evidence/exception
view. Do not upgrade BLIS/KML because they compile. "Officially supported"
remains per concrete backend under the accepted definition; a class row may
summarize but must not hide an unverified or differing backend. For HIP, use
HIP as the class and record the current runtime/platform as ROCm; do not
publish DTK/Hygon as supported until it has been verified.

---

❓ **Q3 — Form of the `rstsr` device-documentation entry**: We accept that
`rstsr` must be the documentation entry for CUDA/HIP and the other device
classes. The facade's docs.rs build currently omits `cuda` and `hip` (docs.rs
has no device toolkits), and the device crates already build their own API
docs. Should the first facade entry
be a generated, feature-independent module/page in `rstsr` documenting the
five classes, their current capabilities/conditions, and links to the
device-crate API docs and the book? Or should we add docs-only facade
features that compile `rstsr::cuda` and `rstsr::hip` into the `rstsr` API
docs, in addition to the index?

➡️ Yes to the generated feature-independent entry first: a `rstsr` docs page
or module (for example under a docs namespace) listing the five classes,
current runtime/platform, capability links, and conditions, with links to
the separately built `rstsr-cuda`/`rstsr-hip` API docs. Detailed device API
docs remain owned by the device crates. Adding docs-only facade features to
compile the full device modules into `rstsr` docs is a later option, not part
of the first slice.

---

❓ **Q4 — Translation scope**: The user book is currently bilingual and the
guide requires translations; development pages are partially translated.
AI generation and translation are now accepted generally. Should every new
or materially edited user-facing page (and every page that already has a
zh-hans counterpart) be delivered in both locales in the same change, with
truthful translation metadata? Or should this campaign work English-first
and leave translations for a later pass?

➡️ Yes to paired locales. Treat English as the canonical source and have the
generated facts drive both locales; update zh-hans in the same change for
user-facing pages and for any page with an existing translation. A dev page
that has never had a translation may remain untranslated under the current
partial-coverage policy, but do not create new divergence. If you prefer
English-first, say so and accept that the Chinese site will lag.

---

❓ **Q5 — Public pitfalls and agent-facing usage**: The RUAA usage skill
records pitfalls that are not obvious from API tables (for example `%` as
matmul, `t()` reversing all axes, `raw()` ignoring layout offset, and
unnecessary `to_owned()` copies) and project-specific usage conventions. The
research report has a generated known-gaps view but no dedicated usage
pitfalls/agent guide. Should the RSTSR docs program add a compact public
"Common pitfalls" page, seeded by verified cases from that experience, with
links from quickstart and API pages, while keeping only the small
machine-readable entry point rather than creating a public RSTSR usage skill
for now?

➡️ Yes to a public "Common pitfalls" page. Keep it small, factual, and
verified against current main; use RUAA's list as candidate seeds, not as
authority. Do not copy RUAA-specific conventions (for example its
`TsrView`/ownership idioms) unless they are RSTSR's own recommendation. For
now, do not create a separate general usage skill; keep the report's small
`llms.txt`/index model. New agent-specific guidance can be reconsidered once
the public page exists and a consumer needs it.

---

## Parked for later rounds

- The exact `# Device support` API-section placement, display vocabulary,
  one-line vs table form, and generated known-gaps view.
- Book information architecture, navigation, stable anchors, host/URL move
  policy, and redirects.
- Machine/AI surface details (`llms.txt`, capability JSON, Markdown
  siblings), generation boundary, and which artifacts are checked in.
- The first linalg family, the definition of done for the vertical slice,
  and the CI/evidence gates.
- Ledger/generator ownership and repository location; docs-only feature
  plumbing if Q3 later wants full facade modules.

## Answering

Write answers in `GRILL-R2-ANSWERS.md`. "Yes" accepts a recommendation; write
the alternative or a modification where it differs. If you answer on screen
instead, the agent will transcribe that answer into the next round's
questions file as agent-authored background and will never create or edit an
answers file.

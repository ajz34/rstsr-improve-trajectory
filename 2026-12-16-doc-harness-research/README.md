# RSTSR documentation harness — preparation research

Research date: **2026-12-16**. RSTSR baseline: commit `ee3caaab` (workspace
`0.11.0-alpha.1`, tree clean), "latest" docs.rs `0.10.4`, user-book metadata
`0.3.5`.

This directory is the preparation research for a future RSTSR documentation
harness: a system that generates and validates parts of the Docusaurus user
book and the rustdoc/docs.rs API documentation. The research is **not** itself
a proposal draft or an implementation; the formal grilling that followed it
has produced an accepted decision record for the future implementation. No
tracked file in the `rstsr` repository was edited. Reference checkouts under
`~/Git-Others` were read-only.

## Start here

- **[SYNTHESIS.md](SYNTHESIS.md)** — the integrated findings and
  recommendations. This is the main deliverable.
- **[GRILL-OUTCOME.md](GRILL-OUTCOME.md)** — the accepted decisions from the
  formal grilling that followed the research.
- **[GRILL-R3-QUESTIONS.md](GRILL-R3-QUESTIONS.md)** — the closing question
  round, carrying the round-2 answer transcript.
- **[BRIEF.md](BRIEF.md)** — the research questions and required finding
  structure used to coordinate the studies.
- **`findings/`** — one cited study per library and cross-cutting topic.
- **`scratch/`** — local raw probes and downloaded pages. It is bulky and
  git-ignored; the findings cite it only where useful. The durable report is
  this README, the synthesis, and `findings/`.

## Grilling record

The formal grilling is complete. The decision record is
[GRILL-OUTCOME.md](GRILL-OUTCOME.md); its starting prompt is
[GRILL-INIT-PROMPT.md](GRILL-INIT-PROMPT.md). The question rounds are
[round 1](GRILL-R1-QUESTIONS.md), [round 2](GRILL-R2-QUESTIONS.md), and
[round 3](GRILL-R3-QUESTIONS.md). Answers were given on screen throughout, so
no `GRILL-R<N>-ANSWERS.md` exists. The next artifact is the implementation
plan; no implementation or automated workflow has started.

## Where each question is answered

| Question | Main location |
| -- | -- |
| How the studied projects organise user and API documentation | [SYNTHESIS.md](SYNTHESIS.md) §3; per-library findings |
| What to introduce to elementary vs advanced users; what differs from NumPy and how it is taught | [SYNTHESIS.md](SYNTHESIS.md) §4–5 |
| How API docstrings should be composed, and how docs.rs should present them | [SYNTHESIS.md](SYNTHESIS.md) §6 |
| How RSTSR should state official support for other devices, in API functions and in the book | [SYNTHESIS.md](SYNTHESIS.md) §7 |
| How to give tables context for human and machine readers | [SYNTHESIS.md](SYNTHESIS.md) §8 |
| Proper wording, voice, normative language, and terminology | [SYNTHESIS.md](SYNTHESIS.md) §9 |
| AI-era information architecture and machine-readable surfaces | [SYNTHESIS.md](SYNTHESIS.md) §10 |
| What the harness should generate and verify (and how to pilot it) | [SYNTHESIS.md](SYNTHESIS.md) §11 |
| Decisions to make before implementation | [SYNTHESIS.md](SYNTHESIS.md) §12 |
| Current RSTSR docs state and backlog | [findings/rstsr-current-state.md](findings/rstsr-current-state.md) |

## Evidence snapshots

| Subject | Source snapshot examined | Published docs checked | Findings |
| -- | -- | -- | -- |
| NumPy | local `~/Git-Others/numpy`, `48fecee545` (2.5.2 release prep) | numpy.org stable docs | [numpy.md](findings/numpy.md) |
| SciPy | local `791ccf2df0` (2.0.0.dev0) | stable docs 1.18.0 | [scipy.md](findings/scipy.md) |
| CuPy | local `8f7a35d16` (14.3.0.dev0) | stable docs 14.2.0 | [cupy.md](findings/cupy.md) |
| PyTorch | local `d3c95b8` (main, 2.17.0a0; sparse checkouts of docs and Python docstring sources) | stable 2.15.0 and main docs | [pytorch.md](findings/pytorch.md) |
| xtensor | local `eb899eab` (0.27.2) | Read the Docs / latest | [xtensor.md](findings/xtensor.md) |
| Rust ndarray | local `53df84a` (0.17.2-era) | docs.rs 0.17.2 | [ndarray.md](findings/ndarray.md) |
| NumSharp | GitHub docs/source at `686d0e6d` (v0.81.0; the local clone did not complete) | scisharp.github.io/NumSharp docs | [numsharp.md](findings/numsharp.md) |
| RSTSR | local `ee3caaab` (0.11.0-alpha.1) | book on GitHub Pages; docs.rs latest 0.10.4 | [rstsr-current-state.md](findings/rstsr-current-state.md) |
| Language and wording | primary sources plus RSTSR, NumPy, SciPy | — | [style-and-wording.md](findings/style-and-wording.md) |
| AI-era architecture | RSTSR, docs.rs, PyTorch, NumPy, SciPy and platform guidance (NumSharp's AI files are in its own finding) | live on 2026-12-16 | [ai-era-information-architecture.md](findings/ai-era-information-architecture.md) |
| Tables | RSTSR, the numerical libraries, accessibility/style guidance | live on 2026-12-16 | [tables.md](findings/tables.md) |
| Multi-device design | RSTSR at `ee3caaab`; PyTorch/CuPy/JAX/SciPy/NumPy/Array API/DLPack/xtensor/ndarray/NumSharp | live on 2026-12-16 | [multi-device-support.md](findings/multi-device-support.md) |

The source and published docs are not always the same version. Each finding
labels its snapshot and distinguishes local source from live documentation;
the synthesis does not merge the two silently.

## The studied projects and RSTSR at a glance

| Project | Documentation shape | API source | Device/backend treatment | AI/machine affordance |
| -- | -- | -- | -- | -- |
| NumPy | Sphinx; first-hour User Guide, API Reference, contributor guide | numpydoc + autosummary/autodoc | CPU-only; no device matrix | no `llms.txt`; Sphinx inventory/search; runtime introspection |
| SciPy | Sphinx; User Guide/tutorials, API Reference, building, developer guide | numpydoc + autosummary; capability metadata | Array-API capability metadata drives per-function tables, coverage pages and test markers | no `llms.txt`; generated capability tables |
| CuPy | Sphinx; Overview, installation, User Guide, API Reference, upgrade, contribution | autodoc + generated NumPy/SciPy comparison | difference page, installation limitations, device/memory/stream tutorials; backend-specific facts can be code-only | no `llms.txt` |
| PyTorch | Sphinx/MyST; top-level User Guide, API, Notes; separate tutorial site | autodoc/autosummary plus Python docstring definitions | device notes, selected per-op caveats, stable/unstable status; no per-op support registry | `llms.txt` + per-page Markdown siblings; generated from rendered HTML and lossy |
| xtensor | Doxygen XML → Breathe/Sphinx; install, usage, quick reference, API, developer, miscellaneous | Doxygen comments; per-header glue pages | optional `xtensor-blas` documented separately; colour-only backend marking | no `llms.txt`; static Doxygen tag file |
| Rust ndarray | docs.rs/rustdoc only; no narrative book | rustdoc from doc comments; docs-only modules | feature-flag page and prose BLAS notes; docs.rs does not build BLAS | no repo-specific `llms.txt`; docs.rs provides JSON platform-wide |
| NumSharp | DocFX-generated docs site; quickstart, fundamentals, compliance, coverage, oracle/benchmarks, API | DocFX API pages plus generated coverage dashboards | optional backends separated on compliance page; no per-device matrix found | `llms.txt` and `llms-full.txt`; generated coverage dashboard and test-oracle data |
| RSTSR (baseline) | Docusaurus user book + dev book; API on docs.rs separately | rustdoc from RSTSR docstrings; `rstsr-core` policy | device traits and device crates exist, but the book is stale and API pages carry no device-support section | no book `llms.txt`; docs.rs JSON exists; internal tracking data not published as docs |

## Main conclusions in one paragraph

RSTSR should keep its two documentation surfaces and connect them more
deliberately: the book for learning, concepts, tasks and migration; docs.rs for
the exact per-item contract. The largest missing piece is device support, which
is multi-dimensional (callability, route, verification, requirements,
lifecycle) and must be generated from a capability ledger into both the API
docstring and the book. The second-largest gap is trust in current content:
the book labels pages `0.3.5`, docs.rs is at `0.10.4`, the workspace is
`0.11.0-alpha.1`, and the book still omits CUDA/BLAS devices and makes stale
implementation claims. The recommended architecture is: one canonical ledger
(with a machine JSON view), generated API and book views, explicit support and
verification vocabulary, table and style contracts, and a small `llms.txt`
entry point that routes to docs.rs JSON and the ledger instead of duplicating
the API. The detailed proposals and open decisions are in
[SYNTHESIS.md](SYNTHESIS.md).

## Method and limitations

- The studies used primary sources: repository source at pinned commits,
  generated source/docstrings, official docs and style guidance, and live
  published pages where the version mattered. Each findings file carries its
  URLs and access date.
- Coverage is representative, not an exhaustive audit of every page. Counts in
  the findings are evidence of patterns and are labelled with their scope.
- Some sources were blocked or incomplete from this host (for example, direct
  Google style pages timed out, and the NumSharp clone did not finish); the
  affected files state the workaround and uncertainty.
- No RSTSR code build, test suite, GPU execution or screen-reader audit was
  run for this research. Device/verification statements are about source and
  CI definitions, not observed runtime evidence.
- The research is intentionally dated. Version-sensitive claims should be
  re-checked before an implementation session.

## Verification of non-modification

At the end of the research:

- `git -C /home/a/rstsr_pack/rstsr status --short` was empty and HEAD was
  `ee3caaab`;
- reference checkouts were read at the commits listed above and not edited;
- the NumSharp clone did not complete, so its docs were read from the pinned
  GitHub source at access time (see its findings for the limitation).

Scratch evidence is local and ignored because it includes large downloaded
HTML/JSON. The findings and synthesis are the self-contained record.

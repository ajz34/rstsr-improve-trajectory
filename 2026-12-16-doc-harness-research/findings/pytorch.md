# PyTorch documentation — findings for the RSTSR documentation harness

Scope: PyTorch only. Research date and access date for all web sources:
2026-12-16 (Asia/Shanghai). Local source is the sparse checkout
`~/Git-Others/pytorch` at commit `d3c95b826330be0e72f45328fe9a9453166763c2`
(branch `main`). `PT:path:line` means a path in that checkout at that commit;
paths not materialised by the sparse checkout were read with
`git show HEAD:<path>`. Scratch probes are under `scratch/pytorch-docs/`
relative to this task directory. Unprefixed paths such as `book/...` and
`rstsr-agents/...` are in the shared RSTSR checkout `~/rstsr_pack/rstsr` at
`ee3caaab5c7c8d9d8df8fe1d2a64ae7722bf437c`. The task repository source
snapshot is `e728bb88c2e1b127578d737690f4eee24ca3a07d`.

## 1. Snapshot

| Item | Value |
| --- | --- |
| Local source snapshot | `~/Git-Others/pytorch`, commit `d3c95b826330be0e72f45328fe9a9453166763c2` (2026-12-16), branch `main`, `version.txt` = `2.17.0a0` |
| Checkout kind | partial clone (`remote.origin.partialclonefilter=blob:none`) with sparse checkout of `docs/source/**`, `docs/README.md`, and selected `torch` Python files (`_tensor.py`, `_torch_docs.py`, `_tensor_docs.py`, `__init__.py`) |
| Published stable docs | <https://docs.pytorch.org/docs/stable/>; its HTML redirects to `/docs/2.15/`. Version switcher names **v2.15.0 (stable, preferred)** |
| Published main docs | <https://docs.pytorch.org/docs/main/>; switcher names **v2.16.0 (unstable)**. Its generated pages' source links point to commit `c1c617d`, not to the local `d3c95b8` |
| Doc build | Sphinx 7.2.6, `pytorch_sphinx_theme2==0.4.13`, `myst-parser==4.0.1`, `myst-nb==1.3.0` (`PT:.ci/docker/requirements-docs.txt:1,5,63,72`, read via `git show`); MyST Markdown sources with embedded RST via `{eval-rst}`; autodoc/autosummary; C++ docs separately via Doxygen/Breathe/Exhale |
| Source of truth | Python docstrings (`PT:torch/_torch_docs.py`, `PT:torch/_tensor_docs.py`, per-module Python files such as `PT:torch/linalg/__init__.py`) plus autosummary lists in `PT:docs/source/**`; hand-written pages for notes/guides |
| API page generation | `autosummary` with `:toctree: generated`; generated stubs are build products, not checked-in source; `autosummary_generate = True` (`PT:docs/source/conf.py:136`) |
| AI-facing outputs | site-wide `llms.txt` plus per-page Markdown siblings (`.md`), both present under `/docs/stable/` and `/docs/main/`; `llms-full.txt` is absent (404) and generation is disabled in `PT:docs/source/conf.py:195` |

The two snapshots must not be conflated: the local `main` source is newer than
the published `main` docs (2.17.0a0 vs. the switcher's 2.16.0 label), and the
stable site is 2.15.0. Source-level claims below are from the local commit; web
outputs are from the published stable/main sites. For example, the local
`torch/_torch_docs.py` wording for `torch.median` (CPU vs. GPU) differs from
the stable page's wording, though both make the same device-specific caveat.

An important terminology distinction: the docs *source* is MyST Markdown
(`.md` with RST islands; some legacy `.rst` remains), while the `.md` files
served under `https://docs.pytorch.org/docs/stable/...` are a **generated
representation** of the rendered HTML. The latter are not the authored files,
and their format defects are discussed in §8.

## 2. Information architecture

**Top level.** `PT:docs/source/index.md:22-31` is the root toctree:

```text
Install PyTorch <https://pytorch.org/get-started/locally/>
user_guide/index
pytorch-api
notes
community/index
```

The page also defines the two release-status classes used throughout the site:
**Stable (API-Stable)** and **Unstable (API-Unstable)** (`PT:docs/source/index.md:13-20`).
The top navigation adds external **Tutorials**
(<https://docs.pytorch.org/tutorials/>) via `html_theme_options.external_links`
(`PT:docs/source/conf.py:188-193`). The generated `index.md` includes the
expanded toctree, so its Markdown view exposes the whole site map (User
Guide, every API entry, Developer Notes, Community), not just the five
top-level entries (`scratch/pytorch-docs/index-published.md:15-25`).

**Reference API (`pytorch-api`).** One external toctree entry for C++, then a
single `:caption: Python API` toctree of 56 flat entries: `torch`, `nn`,
`nn.functional`, `tensors`, `tensor_attributes`, `tensor_view`, `torch.amp`,
`torch.autograd`, `torch.library`, `accelerator` (the `torch.accelerator`
module API page), `cpu`, `cuda`, `mps`, `xpu`, `mtia`, `meta`, `torch.backends`,
`torch.export`, `torch.distributed`, `torch.distributions`, `torch.compiler`,
`torch.linalg`, `torch.sparse`, `torch.testing`, environment variables, and so
on (`PT:docs/source/pytorch-api.md:1-71`). There are no sub-captions (no
"devices", "libraries", "compiler" groups): the Python API is one long list.
Module pages are mostly an `automodule`/`currentmodule` preamble followed by
one or more autosummary blocks; e.g. `torch.linalg` groups functions under
Matrix Properties, Decompositions, Solvers, Inverses, Matrix Functions, Matrix
Products, Tensor Operations, Misc, and Experimental Functions
(`PT:docs/source/linalg.md:17-131`).

**User Guide.** `PT:docs/source/user_guide/index.md` has four captioned
toctrees plus two more: Introduction (links out to the tutorials site and
installation), Core Concepts (`pytorch_main_components`), Torch Compile
(`torch.compiler`, `export`), **Beyond the Basics** (empty), Developer Notes
(links back into `../notes`), and Accelerator Integration. It opens with
"This guide is a work in progress." (`PT:docs/source/user_guide/index.md:8-53`).

**Developer Notes.** `notes.md` is a glob toctree over all `notes/*`
(`PT:docs/source/notes.md:1-8`), 26 files at the local commit. Despite the
label, this bucket contains user-facing device semantics and operations guides:
CUDA semantics, MPS backend, XPU guide, HIP semantics, meta/CUDA device
reproducibility, autograd mechanics, custom operators (now a redirect to the
tutorials site), etc. (file list in `PT:docs/source/notes/`).

**Tutorials and recipes are a separate site, not a top-level main-docs
section.** They live at <https://docs.pytorch.org/tutorials/> and are built
with Sphinx-Gallery from executable sources
(`PT:docs/source/community/contribution_guide.md:327-337`). That site has its
own `llms.txt`, its own Markdown siblings, and its own IA: a "Learn the
Basics" sequence plus "PyTorch Recipes" and beginner/intermediate/advanced
collections (the tutorials `llms.txt` lists 101 beginner, 62 intermediate, 29
advanced and 55 recipe entries). "Learn the Basics" is a linear sequence:
Quickstart, Tensors, Datasets & DataLoaders, Transforms, Build Model, Autograd,
Optimization, Save & Load Model (`scratch/pytorch-docs/probe-docs.pytorch.org_tutorials_beginner_basics_intro.md:1-10`).

**Generated vs. hand-written; quality gates.** Hand-written files are guides,
notes, module index pages and short docstrings. Function/class API pages are
generated by autosummary/autodoc into `generated/`. C++ API docs are a
separate Doxygen site. The repo also has a Sphinx coverage check with explicit
ignore lists (`PT:docs/source/conf.py:297`, `:1059`), PR docs previews, and
Sphinx doctests (`PT:CONTRIBUTING.md:867-879`). The AI-oriented contributor
skill `document-public-apis` keeps the coverage lists as the work queue and
forbids editing Python docstrings while documenting a public API
(`PT:.agents/skills/document-public-apis/SKILL.md`).

**Versioning and URL stability.** A version switcher reads
<https://docs.pytorch.org/docs/pytorch-versions.json>. Old URLs are kept
through an explicit redirect table (`PT:docs/source/redirects.py`, whose
docstring/guard requires nested redirects to be written relative to the docs
root; `PT:docs/source/conf.py:57-75`). The canonical URL is the stable URL
(`PT:docs/source/conf.py:181`), even when the reader is on `main`.

**Observation (interpretation).** PyTorch has no single "Devices" or
"Backends" top-level section. Device information is split among (a) Reference
API module pages (`torch.cuda`, `torch.cpu`, `torch.mps`, `torch.xpu`,
`torch.meta`, `torch.backends`), (b) "Developer Notes" pages (CUDA semantics,
MPS backend, XPU guide, HIP semantics), (c) User Guide's Accelerator
Integration, and (d) per-function docstring notes. The label "Developer Notes"
misleadingly covers long user-facing device guides. This split is the single
largest IA weakness for RSTSR's per-device support problem.

## 3. Audience path and conceptual load

**First hour.** The main docs do not own the beginner path: the landing page's
"Install PyTorch" is the external installer, and the User Guide's
"Introduction" simply links to the external 60-minute blitz, "Get Started",
and "Learn the Basics" (`PT:docs/source/user_guide/index.md:12-19`). The real
first-hour sequence is on the tutorials site (see §2), with recipes offered as
short, task-oriented follow-ups. The docs site is reference-first; its User
Guide covers Core Concepts and compilation rather than a beginner tutorial.

**Advanced concept separation.** PyTorch separates advanced concepts from API
reference to differing degrees:

- **Autograd:** `PT:docs/source/notes/autograd.md:1-8` is the explanation page
  ("Autograd mechanics") and explicitly says it is "not strictly necessary to
  understand all this". The `torch.autograd` reference page is mostly
  autosummary lists plus API-specific prose; its forward-mode section carries a
  beta warning and sends readers to a tutorial
  (`PT:docs/source/autograd.md:25-35`).
- **`torch.compile`:** a full User Guide sub-site separates overview, getting
  started, core concepts, programming model, dynamic shapes, `torch.export`,
  performance, troubleshooting/FAQ, and API reference. "Core Concepts" states
  its purpose in one sentence and links the programming model, Dynamo
  overview, NNModule, and backward pages
  (`PT:docs/source/user_guide/torch_compiler/core_concepts.md:1-13`); the
  API-reference page links back to the overview (`.../api_reference.md:1-12`).
  The API page's comment "% Rendered from the docstrings, so this reference
  cannot drift from the source." (`PT:docs/source/torch.compiler_api.md:118`)
  is a useful explicit rule: reference content is derived, not retyped.
- **Distributed:** the opposite pattern. `torch.distributed` is an API page
  that also carries a backend comparison table, "Which backend to use?",
  environment variables, and initialization prose
  (`PT:docs/source/distributed.md:21-70`), and points to a tutorial overview
  for the introduction. Reference and explanation are merged here.
- **Custom operators:** moved out of the docs site altogether;
  `PT:docs/source/notes/custom_operators.md:1-11` is a redirect page to the
  tutorials, and `torch.library` links there while also carrying an
  in-page operator taxonomy (`PT:docs/source/library.md:1-17`).

**Audience labels.** The Accelerator Integration guide is the clearest example
of explicit audience targeting: "This document is intended for: Accelerator
Developers ...; Advanced PyTorch Users ..." (`PT:docs/source/accelerator/index.md:17-22`).
Its voice, code level (C++/pybind11/literalinclude), and required-operator
tables are aimed at backend vendors, not users. This is a clean separation
between backend-implementer documentation and user API documentation.

**Concept definitions and load management used by PyTorch.**

- `torch.device` has a dedicated subsection in Tensor Attributes, defining
  device type, optional ordinal, and the "implicit index means current device"
  rule (`PT:docs/source/tensor_attributes.md:208-228`).
- `torch` defines "Accelerator" as a device used alongside a CPU, with
  asynchronous execution via Stream/Event, and states the assumption that only
  one accelerator is available on a host; it then lists CUDA, MTIA, XPU, MPS,
  HPU, and PrivateUse1 (`PT:docs/source/torch.md:196-213`).
- `torch.accelerator` is the device-agnostic API layer. Its module page
  explains lazy initialization/fork-safety and backend delegation, including
  where MPS differs (no `_lazy_call`)
  (`PT:docs/source/accelerator.md:3-28`). The XPU guide similarly recommends
  the device-agnostic `torch.accelerator` APIs when targeting multiple
  backends (`PT:docs/source/notes/xpu.md:494-502`).
- Device-specific modules mirror each other (`PT:docs/source/cuda.md`,
  `cpu.md`, `mps.md`, `xpu.md`) and expose availability/capability queries
  rather than pages of prose.

**Where load increases.** The device semantics page for CUDA is a large
single page covering TF32, reduced-precision reductions, asynchronous execution
and streams, allocators, CUDA graphs, and best practices
(`PT:docs/source/notes/cuda.md`, headings at lines 68, 344, 543, 1726, 1413).
There is no per-function "which devices/backends implement this" view to avoid
searching here, and the User Guide is incomplete ("Beyond the Basics" is
empty). For RSTSR, the transferable pattern is the *separation* (concept pages,
audience labels, API pages linking out) plus the device-agnostic abstraction,
not the size or the scattering of PyTorch's device pages.

## 4. Docstring / page anatomy

**How pages are produced.**

1. C-bound functions get their docstrings attached at import time from Python
   files: `PT:torch/__init__.py:2874-2877` imports `torch._torch_docs`,
   `torch._tensor_docs`, `_size_docs`, and `_storage_docs`;
   `PT:torch/_torch_docs.py:6-7` wraps `torch._C._add_docstr`. The two
   inspected files contain roughly 480 and 548 call sites respectively
   (`add_docstr(` / `add_docstr_all(`), so most operator documentation is
   authored in Python, not next to the C++ kernels. Python-defined modules
   (e.g. `torch.linalg`) use the same `_add_docstr` mechanism in their own
   `__init__.py`; regular Python functions use ordinary docstrings.
2. Doc source pages register functions with `automodule`, `currentmodule`, and
   `autosummary` + `:toctree: generated` + `:nosignatures:`
   (e.g. `PT:docs/source/torch.md:1-38`, `PT:docs/source/linalg.md:10-32`).
   `autosummary_generate = True` creates the per-object stubs; three
   autosummary templates exist for classes (`PT:docs/source/_templates/autosummary/`).
3. Sphinx configuration: no inherited docstrings
   (`PT:docs/source/conf.py:2167`), type hints moved into the description
   (`:2170-2171`), docstring first line allowed to override the signature
   (`:2199`, used throughout, e.g. `PT:torch/_tensor_docs.py:262`), Napoleon
   for Google-style docstrings (`:251`), `linkcode` to add `[source]` links to
   GitHub, and a `process_docstring` hook that strips xdoctest comments and
   `# docs: hide` lines from rendered output (`:2363-2405`).
4. Navigation/coverage: `genindex`/`py-modindex`, Sphinx search, coverage
   ignore lists and PR doc previews (`PT:docs/source/index.md:33-36`,
   `PT:docs/source/conf.py:297`, `PT:CONTRIBUTING.md:862-865`). Doctests use
   Sphinx's doctest extension and `make doctest`
   (`PT:CONTRIBUTING.md:867-879`).

**Representative API page: `torch.linalg.cholesky`.** Source docstring at
`PT:torch/linalg/__init__.py:71-126` (read via `git show`); published at
<https://docs.pytorch.org/docs/stable/generated/torch.linalg.cholesky.md>.

Source anatomy (order):

1. signature line: `linalg.cholesky(A, *, upper=False, out=None) -> Tensor`;
2. one-sentence description, then definition and LaTeX math;
3. capability statements ("Supports input of float, double, cfloat and cdouble
   dtypes... batches of matrices...");
4. a `.. note::` built from a shared note dictionary:
   "When inputs are on a CUDA device, this function synchronizes that device
   with the CPU. For a version of this function that does not synchronize, see
   :func:`torch.linalg.cholesky_ex`." (`PT:torch/linalg/__init__.py:8-16, 94-96`);
5. `.. seealso::` for `cholesky_ex` and `eigh`;
6. `Args:`, `Keyword args:`, `Raises:`, and `Examples::`.

Rendered anatomy: H1 title, signature with a `[source]` link, prose and math, a
plain "Note", "See also", "Parameters:", "Keyword Arguments:", "Raises:",
"Examples:"; parameter types are linked automatically by autodoc. Rendered
labels are the Sphinx/Napoleon forms ("Parameters", "Keyword Arguments"),
not the source keys. The Markdown sibling keeps the content but makes those
labels plain paragraphs, not headings (`scratch/pytorch-docs/probe-generated_torch.linalg.cholesky.md:35,40,47,54`).

**Device support in this page:** none beyond the CUDA synchronization caveat.
The page does not say which devices implement Cholesky. The alternative
non-synchronizing behavior is a **separate entry point**, `torch.linalg.cholesky_ex`,
not a flag; the anchor page links to it with "For a version of this function
that does not synchronize..." and a `See also`. This is a pattern RSTSR can
borrow for behavior variants: separate operations with the same conceptual
contract, linked via "See also", rather than silently different behavior under
one overload.

**Variation across page types.**

| Page kind | Example | Anatomy / prose strategy |
| --- | --- | --- |
| Function | `cholesky`, `addmm` | signature, description/math, note, see also, parameters, keywords, raises, examples |
| Attribute with a concept elsewhere | `torch.Tensor.device` | one-line docstring: "Is the :class:`torch.device` where this Tensor is." (`PT:torch/_tensor_docs.py:6849-6853`); the concept lives in `tensor_attributes.md` |
| Hand-written class stub | `torch.device` | `.. class:: device` stub plus hand-written definition, examples; not an autodoc page (`PT:docs/source/tensor_attributes.md:208-280`) |
| Minimal availability function | `torch.mps.is_available` | no prose description; only the generated return type in the rendered page (`scratch/pytorch-docs/md-generated_torch.mps.is_available.md`) |
| Overloaded function | `torch.addmm` | two signature blocks in one docstring (`PT:torch/_torch_docs.py:593-664`); rendered HTML has two signatures, the second with a repeated parameters section; no overload table (see `scratch/pytorch-docs/md-addmm.md:57-80`) |
| In-place / alias | `Tensor.abs_`, `Tensor.absolute` | one line "In-place version of..." / "Alias for...", with a cross-link (`PT:torch/_tensor_docs.py:259-285`); each still has its own generated page |
| Beta/experimental API | autograd forward mode; linalg experimental functions | warning admonition or shared "experimental" note; not a badge (`PT:docs/source/autograd.md:29-32`; `PT:torch/linalg/__init__.py:8-10`) |

**Shared/templated prose.** `torch/_torch_docs.py` parses reusable argument
descriptions and merges a `factory_common_args` dict with shared note dicts
(`parse_kwargs`, `common_args`, `merge_dicts`: `PT:torch/_torch_docs.py:10-157`),
then interpolates them by `.format(...)`: `{tf32_note}`,
`{rocm_fp16_note}`, and reproducibility notes such as "This operation may
behave nondeterministically when given tensors on a CUDA device"
(`PT:torch/_torch_docs.py:190-207`; interpolation examples at `:477-500` and
`:1642-1683`). This is the main "single source" mechanism found for repeated
caveats, and it is a Markdown/RST string dictionary, not structured metadata.

**Drift in prose.** Not all module/argument prose was updated for the
accelerator model: the `torch` module docstring still says "It has a CUDA
counterpart" (`PT:torch/__init__.py:1-9`), and the shared factory `device`
argument says the default is "the CPU for CPU tensor types and the current
CUDA device for CUDA tensor types" (`PT:torch/_torch_docs.py:127-130`), even
though `torch.device` and the Accelerators section now describe MPS, XPU,
MTIA, and PrivateUse1. This is direct evidence that hand-copied, prose-only
device facts drift.

## 5. Deviations from NumPy and how they are taught

PyTorch does not have a single "for NumPy users" page in the main docs at this
commit. It teaches the largest differences directly in device/attribute pages
and the tutorials, and makes a few explicit NumPy comparisons in place:

| Difference from NumPy | Where and how it is taught |
| --- | --- |
| Device placement and current-device semantics | `torch.device` definition; all factory functions take `device=`; `PT:docs/source/tensor_attributes.md:208-228`; `torch.Tensor.device`; CUDA semantics ("once a tensor is allocated, you can do operations on it irrespective of the selected device, and the results will always be placed on the same device as the tensor"; `PT:docs/source/notes/cuda.md:11-16`) |
| Device-agnostic code | Argument-parser + `torch.device("cuda" if ... else "cpu")` pattern, and a long warning that `torch.cuda.is_available()` can poison forks unless NVML-based checking is enabled (`PT:docs/source/notes/cuda.md:1415-1462`); `torch.accelerator` API and XPU guide repeat "prefer the device-agnostic APIs" (`PT:docs/source/notes/xpu.md:494-502`) |
| Availability and build state | Backend modules expose `is_available`, `device_count`, `is_built`; the MPS guide shows a first check that distinguishes "not built with MPS" from "no MPS device / macOS too old" (`PT:docs/source/notes/mps.md:14-25`); `torch.accelerator.is_available` documents its delegation and the CUDA fork caveat |
| Autograd | Core API and "Autograd mechanics" explanation; gradients, `requires_grad`, `grad_fn`; forward-mode API marked beta; tutorials for learning |
| dtype/layout/memory_format attributes | Tensor Attributes page with hand-written dtype tables and footnotes (`PT:docs/source/tensor_attributes.md:25-66`), layout/memory_format later in the page; layouts, sparse tensors, views each have API guides |
| dtype/type promotion rules | Explicit difference, in place: "A floating point scalar operand has dtype *torch.get_default_dtype()* and an integral non-boolean scalar operand has dtype *torch.int64*. Unlike numpy, we do not inspect values when determining the minimum *dtypes* of an operand. ... Promotion for shell dtypes is not defined." (`PT:docs/source/tensor_attributes.md:137-140`), followed by promotion and casting examples |
| Async execution, streams, graphs | CUDA semantics sections on asynchronous execution, stream semantics of backward, CUDA graphs; XPU's explicit "no default/null stream" difference (`PT:docs/source/notes/xpu.md:76-84`) |
| Nondeterminism and cross-device differences | A top-level "Completely reproducible results are not guaranteed ... between CPU and GPU executions" warning (`PT:docs/source/notes/randomness.md:1-10`), and per-op warnings such as median: "The exact implementation details are device-specific: CUDA returns the first occurrence, while other devices may return another one. Do not expect the same indices, or the same gradients, on CPU and GPU." (`PT:torch/_torch_docs.py:7435-7437`) |
| NumPy interoperability and copying | `torch.tensor` always copies, `torch.from_numpy` always shares memory, and `torch.as_tensor` shares when possible; device rules for NumPy/CuPy arrays are stated in the `as_tensor` docstring (`PT:torch/_torch_docs.py:1083-1114, 1437-1444`) |
| NumPy inside `torch.compile` | A dedicated FAQ branch, "Does NumPy work with `torch.compile`?", lists deviations (NumPy scalars as 0-D arrays, negative strides copy, NEP 50 type promotion, tuple-return changes) and unsupported features, with a stable label `(nonsupported-numpy-feats)=` (`PT:docs/source/user_guide/torch_compiler/torch.compiler_faq.md:384-425`) |
| PyTorch-specific machinery (no direct NumPy equivalent) | `torch.compile`, `torch.export`, distributed, sparse tensors: separate guides under User Guide/Reference/Developer Notes |

**How the teaching works.** Device placement is taught as a *universal argument
and property*, not as an isolated page: `device=` appears in factory argument
templates; every tensor has `.device`; moving tensors is via `.to`, `.cuda()`,
etc.; an entire best-practices section is devoted to writing device-agnostic
code. The API surface is partitioned so users can choose between a
device-agnostic layer (`torch.accelerator`, `torch.Stream`, `torch.Event`) and
backend-specific modules (`torch.cuda`, `torch.xpu`, `torch.mps`), with the
docs stating the compatibility relationship. Advanced differences (autograd,
compilation, async streams) are taught in tutorial/guide/notes pages and only
summarized in reference pages.

**Interpretation for RSTSR.** PyTorch's strongest teachable move is not a
comparison table but the ubiquity of the device concept plus a device-agnostic
API layer. Its weakest is that per-device *capability* differences are either
absent from API pages or only stated in ad hoc notes; a reader must know
which "CUDA semantics"/"XPU guide" page to search. RSTSR already has an
explicit NumPy-differences registry and a `for-numpy` book page; device
differences currently live in the "Backend Devices" row and footnote of
`book/docs/for-numpy.mdx:37,43` and in an info box at
`book/docs/fundamentals/06-common_functions.mdx:147-152` (generalized `eigh`
and mutable-`eigh` availability differ between `DeviceOpenBLAS` and
`DeviceFaer`). That is the same scattered-prose shape PyTorch has.

## 6. Tables and context

A grep for lines beginning with `|` finds 37 `docs/source/**/*.md` files
(474 lines) at the local commit; these are predominantly pipe tables.
Additional tables use RST grid tables, MyST `list-table`, and `csv-table`.
Tables are concentrated in guides, notes, environment-variable pages and
accelerator/packaging material, not in per-function API pages (which use
parameter bullet lists).

**Representative tables and what their context does.**

1. **dtype table** (`PT:docs/source/tensor_attributes.md:28-66`). Two
   hand-written Markdown tables under bold subheadings ("Floating point
   dtypes", "Integer dtypes"). Each row is dtype plus description; footnote
   markers `[^shell]`, `[^1]`, ... carry essential limitations ("a shell dtype
   is a specialized dtype with limited op and backend support") defined below
   the table. This works for a human reader but the generated Markdown sibling
   keeps only the numeric markers (`[4] [1]`) and **drops the definitions**
   (`scratch/pytorch-docs/probe-tensor_attributes.md:21-24`; searching the
   whole `.md` finds no footnote definitions). Essential device/backend
   limitations therefore do not survive the agent-facing conversion.

2. **distributed backend support table** (`PT:docs/source/distributed.md:38-70`).
   The prose before it sets the frame: "The table below shows which functions
   are available for use with a CPU or GPU for four of these backends. For
   NCCL, GPU refers to CUDA GPU while for XCCL to XPU GPU. MPI supports CUDA
   only if the implementation used to build PyTorch supports it." The table is
   a hand-written RST grid table with a two-row, spanned header (backend over
   CPU/GPU pairs) and glyph cells `✓`, `✘`, `?`. No legend for the glyphs is
   given on the page, and `?` is unexplained. The generated Markdown flattens
   the spanned header into five columns and leaves a second row "Device | CPU
   | GPU | CPU | GPU", losing which CPU/GPU belongs to which backend
   (`scratch/pytorch-docs/md-distributed.md:124-136`). This is both a
   context-encoding failure (association lives in cell spans) and a
   machine-extraction failure.

3. **XPU vs. CUDA table** (`PT:docs/source/notes/xpu.md:494-502`). A clean
   single-header Markdown table: `Aspect | CUDA | XPU | Device-agnostic`, with
   code links in cells and `N/A` where no equivalent exists. The preceding
   paragraph says when to use device-agnostic APIs and why. This is the best
   table shape in the sample: explicit columns, no spans, no footnotes, and
   the device-agnostic fallback is itself a column. It still has no caption,
   table ID, version label, or machine companion.

4. **accelerator implementation tables** (`PT:docs/source/accelerator/device.md:9-17`,
   `:operators.md:15-31`). Function/description/scenario and
   operator/dispatch-key/description tables aimed at backend developers. They
   use inline `<br>` bullets in cells for multiple scenarios; good human
   tables, but each cell mixes a list into a table cell. They are hand-written
   and duplicated nowhere machine-readable.

5. **generated autosummary "tables"** (`PT:docs/source/quantization-support.md:7-24`).
   `autosummary` with `:template: classtemplate.rst` renders a function/summary
   table. The generated Markdown places the first data row before the
   `| --- |` separator (`scratch/pytorch-docs/md-quantization-support.md:9-11`),
   producing an invalid Markdown table (the first data row becomes the
   header). The content is generated from docstring summaries, but the
   conversion does not preserve a header row.

**How context is supplied.** PyTorch relies on (a) a sentence immediately
before the table, (b) the section heading, (c) bold group labels and
(d) footnotes. There are no table captions or table numbers, no stable table
IDs, no per-row anchors, and no structured companion. Cells contain links,
code spans, `<br>`, glyphs, and footnotes; critical conditions can live in any
of those.

**Prose/notes vs. generated tables — what works and fails.**

- Works: a short note on a function page for an exceptional behavior that
  changes how the function behaves (e.g. a CUDA synchronization note, a
  deterministic-implementation warning). It is local, stays next to the
  description, and prevents a wrong expectation.
- Works: availability queries as API functions (`is_available`, `is_built`,
  `get_device_capability`, `torch.backends.*` flags), because they can answer
  a runtime/install-specific question without a table that may be stale.
- Fails as a support system: per-op device support is never presented as a
  structured list. It is either absent from the page, a prose Note, or an
  argument-description sentence. Examples: the CUDA sync note in `cholesky`;
  the "On CUDA and XPU, only `torch.float32` is supported given
  `torch.float16`/`torch.bfloat16` input dtypes. Other backends (including
  out-of-tree accelerators) may support additional input/output dtype
  combinations." caveat for `torch.addmm`'s `out_dtype`
  (`PT:torch/_torch_docs.py:654-658`); the median device-specific warning.
  The support facts are hard to compare across ops and not queryable.
- Fails for maintainability: hand-written across-backend tables (distributed)
  and hand-written prose device specifics (module docstring, factory `device`
  default) are not validated and drift.
- Fails for machine consumption: spans, glyphs without a legend, footnotes in
  the dtype table, and the HTML→Markdown table conversion all break text
  extraction. The only per-op, per-backend map found in the inspected
  documentation is the runtime dispatcher dump
  `torch._C._dispatch_dump_table`, documented only in the accelerator
  developer guide (`PT:docs/source/accelerator/operators.md:352-368`); it is
  not a published user-facing support table.

**Device-support techniques present/absent in PyTorch (Q9 evaluation).**

| Technique | PyTorch instance | Evaluation |
| --- | --- | --- |
| Per-op prose caveat | `cholesky` CUDA synchronization; `addmm` `out_dtype` CUDA/XPU restriction; `median` device-specific indices | Local and precise for exceptional behavior; not comprehensive, not comparable or queryable, no standard status vocabulary |
| Per-op support table or badge | None found in the inspected API pages | There is no per-op support view to check before use |
| Feature-specific note or long device guide | CUDA semantics; XPU vs. CUDA; MPS limitations; per-backend AMP op lists | Teaches behavior well; hard to discover per op; not a support declaration |
| Separate entry point or overload | `cholesky` vs. `cholesky_ex`; `addmm` `out_dtype` overload | Cleanly isolates a behavior variant; still does not state which devices implement it |
| Capability/availability query | `is_available`, `is_built`, `get_device_capability`, `torch.backends.*` flags | Right for runtime/install-specific availability; not per-op; reader must know which query applies |
| Device-agnostic API layer | `torch.accelerator`, `torch.Stream`, `torch.Event` | Gives a portable programming surface, not a guarantee that every method is implemented |
| Overview matrix | distributed backend table; XPU key-differences table | Human overviews for specific scopes; not per-op |
| Runtime dispatch query | `torch._C._dispatch_dump_table` | Backend-developer debugging tool; not part of the rendered user docs |

**Proposed table shapes for RSTSR (recommendation).**

Human scan target in rustdoc (and repeated in the book), for a function with
uneven backend support:

```text
| Device | Overload / form | Support | Notes |
| --- | --- | --- | --- |
| `DeviceFaer` | `eigh(&a)` | Supported | |
| `DeviceFaer` | `eigh((&a, &b))` | Unsupported | Repo test: raises; use `DeviceOpenBLAS` |
| `DeviceOpenBLAS` | `eigh((&a, &b))` | Supported | |
```

- one header row, no merged cells, no row spans, no footnotes for essential
  information;
- the subject (device and overload/form) is repeated on every row, so a row
  is readable without surrounding prose;
- availability is written as words (`Supported`, `Unsupported`, `Fallback`,
  `Runtime check`) and the vocabulary is defined once in a device concept
  page; avoid `✓`/`✘` and never leave `?` unexplained;
- include a `Fallback`/`Native` distinction if a function can fall back to a
  reference implementation, and include a column for a feature gate only when
  that changes support in the published docs build;
- the book reverse index uses the same rows grouped by function (or by
  device), with links to the canonical rustdoc anchors;
- the human table is generated from, and linked to, a machine-readable
  record: one row per `(item, overload/form, device, status, fallback, feature
  or version condition, note, test reference)`. That record, not the rendered
  table, is the canonical source of support facts; the rustdoc block, book
  matrix and any JSON/CSV are views of it. This matches the "three
  representations, one stable id" pattern RSTSR already uses for cheat-sheet
  rows (`rstsr-agents/skills/api-cheatsheet-conventions/SKILL.md` §1) and the
  three-layer NumPy-differences scheme in `api-doc-conventions` §8.

## 7. Wording and language conventions

**Formal, codified guidance.** `PT:docs/README.md` points authors to the
"Writing documentation" section of `PT:CONTRIBUTING.md`. That section:

- says PyTorch uses **Google style** for docstrings and limits each docstring
  line to **80 characters** "so that it fits into Jupyter documentation
  popups" (`PT:CONTRIBUTING.md:731-732`);
- gives type-formatting rules: capitalize `Callable`, `Any`, `Iterable`,
  `Iterator`, `Generator`; lowercase `list` and `tuple`; no plurals; only
  delimiters `or`, `of`, and `optional`; put `optional` after the types and
  list defaults after the description; use Python type names for Intersphinx;
  square brackets for `dict[...]`; `or` without a comma for two types and
  commas for three or more (`PT:CONTRIBUTING.md:735-769`);
- documents building with Sphinx, C++ docs with Doxygen/Breathe/Exhale,
  local/PR previews, and `.. testcode::` with `make doctest`
  (`PT:CONTRIBUTING.md:772-972`).

There is no separate prose style guide for guide/notes pages in the inspected
source; the rule set above is docstring formatting only. The contributor-facing
agent skill `PT:.agents/skills/docstring/SKILL.md` restates docstring structure
(raw strings, signature line, Sphinx/reST, Notes/Warnings, Args/Keyword
args/Returns/Examples, cross-reference roles) but says "Try to keep lines
under 100 characters when possible" (`:356`), which conflicts with the 80-char
rule in `CONTRIBUTING.md`. The agent guidance is useful but is not
authoritative over the human guide.

**Section wording in practice.** Docstrings begin with a signature line, then
a short description, then optionally math, notes/warnings, `See also`,
`Args:`, `Keyword args:`, `Raises:`, and `Examples::`. Napoleon/autodoc render
these as "Parameters:", "Keyword Arguments:", "Raises:", "Examples:", and
autodoc adds "Returns:"/"Return type:" for annotated APIs. In the Markdown
output these labels are plain paragraphs, not headings
(`scratch/pytorch-docs/probe-generated_torch.linalg.cholesky.md:35-54`), which
matters for chunking/extraction.

**Voice and tense.** There is no uniform house voice in the prose: the docs
mix second person ("you can", "you may need"), imperative ("Use `torch.no_grad`"),
first-person plural ("we recommend", "we define an Accelerator"), and future
("This note will present..."; "will help you..."). Examples:
`PT:docs/source/notes/autograd.md:5-8`, `PT:docs/source/torch.md:196-213`,
`PT:docs/source/notes/cuda.md:1415-1425`. This is not a model for RSTSR's
already-stricter policy ("present tense, third person" in
`rstsr-agents/skills/api-doc-conventions/SKILL.md` §0); adapt the structure
and specific cautionary phrasings, not the voice mix.

**Caution and promise wording worth borrowing.** PyTorch is precise where it
does document device differences:

- "When inputs are on a CUDA device, this function synchronizes that device
  with the CPU." (specific action, on a specific device);
- "The exact implementation details are device-specific: CUDA returns the
  first occurrence, while other devices may return another one. Do not expect
  the same indices, or the same gradients, on CPU and GPU." (states what may
  differ rather than promising parity);
- "On CUDA and XPU, only `torch.float32` is supported given ... Other backends
  (including out-of-tree accelerators) may support additional ..." (names the
  known restriction and explicitly does not overgeneralize);
- "This is a fundamental limitation of Metal Shading Language rather than an
  unimplemented PyTorch operator." (distinguishes a capability limit from a
  bug; `PT:docs/source/notes/mps.md:57-59`).

**Admonitions and release status.** `.. note::`/`:::{note}` is used for
non-obvious behavior; `.. warning::` for consequences and misuse. API stability
is expressed with beta/experimental warnings in pages and with the global
Stable/Unstable classification on the landing page
(`PT:docs/source/index.md:13-20`, `PT:docs/source/autograd.md:29-32`). Version
annotations are rare in the inspected source: no `versionadded` or
`versionchanged` occurrences were found; one `.. deprecated:: 2.6` exists in
`PT:docs/source/onnx.md:111`; "new in version" appears sporadically in prose
(e.g. `PT:docs/source/amp.md:56`). PyTorch relies on per-release doc versions
and the global stability labels rather than per-item version tags.

**Device naming.** Device families in prose are capitalized (CUDA, XPU, MPS);
device strings and literals are lowercase code (`'cuda'`, `'mps'`,
`device="xpu:0"`). "Accelerator" is a defined term (`PT:docs/source/torch.md:196-213`).
RSTSR's term "device" additionally names a concrete backend/order type
(`DeviceFaer`, `DeviceOpenBLAS`, `DeviceCpuSerial`); a glossary should
distinguish RSTSR's device/backend/order vocabulary before applying PyTorch's
sentence patterns.

**Authoritative style references for RSTSR (recommendation).** The Microsoft
Writing Style Guide is a suitable primary reference for general prose. Its
"Verbs" page says the present tense is "often easier to read and understand"
and "the best choice for most content," recommends active voice and the
indicative mood for statements, and reserves the imperative for instructions
(<https://learn.microsoft.com/en-us/style-guide/grammar/verbs>, accessed
2026-12-16). Its "Person" page says to use second person in general and to
avoid plural first person ("we") where possible
(<https://learn.microsoft.com/en-us/style-guide/grammar/person>, accessed
2026-12-16). Keep two registers: RSTSR's rustdoc policy already requires
present tense and third person; book/user pages can use second person and
imperative for tasks. PyTorch's mix of "you", "we", imperative, and future is a
reason to keep this split rather than imitate it. The project's
`api-doc-conventions` policy remains the authority for API-doc structure and
overrides general guides where they conflict. For caution text, state the
condition, consequence, and action; use "may" only for genuinely unspecified
implementation details; do not make universal device claims that are not backed
by the support registry. Define overloads and type-level concepts once, using
the project's `# Overloads Table` and a concept page or glossary, and refer to
that definition instead of re-explaining it in every function.

## 8. AI-agent affordances

**`llms.txt`.** The site serves <https://docs.pytorch.org/docs/stable/llms.txt>
(accessed 2026-12-16). It has the llmstxt.org skeleton: H1 `# PyTorch`, a
one-line blockquote `> PyTorch documentation.`, one `## Docs` heading, and
3,496 `- [Title](URL)` entries, in path order. By URL prefix: 3,236 under
`generated/`, 118 top-level, 66 under `user_guide/`, 26 under `notes/`,
23 elastic, 10 accelerator, 8 community, 7 higher_order_ops, 2 rpc. There are
no per-link descriptions, no API/group subsectioning, and no `## Optional`
section. Two entries have the title `<no title>`. `/docs/main/llms.txt` has
3,544 entries, **all linking to `/docs/stable/...`**, not to main; the `main`
version cannot be navigated from its own llms file. The tutorials site has a
parallel `llms.txt` with the same flat shape.

**Discovery metadata.** The HTML `<head>` carries
`<meta name="llm:navigation-file" content=".../llms.txt">`,
`llm:site-type`, `llm:framework`, `llm:description`, `llm:sitemap`,
`llm:version`, `llm:project`, `llm:page-type`; the page includes the comment
`<!-- LLM/AI Agent: See /llms.txt for comprehensive navigation guidance -->`
and `<link rel="alternate" type="text/plain" href=".../llms.txt" title="LLM Navigation Guide">`
(verified on `https://docs.pytorch.org/docs/2.15/notes/cuda.html`).
`robots.txt` ends with `Llms-txt: https://docs.pytorch.org/docs/stable/llms.txt`.
Sitemap and version-switcher JSON are also present. Page descriptions fall
back to generic text ("Reference API - Documentation for PyTorch, part of the
PyTorch ecosystem."); only four source pages set custom `myst.html_meta`
descriptions (CUDA, XPU, MKLDNN, TensorIterator: `PT:docs/source/notes/*.md`).
`llms.txt` does not use the descriptions.

**Markdown siblings.** Every inspected page has a sibling `.md` served at the
same path: generated API pages (`generated/torch.linalg.cholesky.md`,
`generated/torch.addmm.md`, `generated/torch.Tensor.device.md`), hand-written
notes (`notes/cuda.md`), API modules (`distributed.md`), and guides/indexes.
The `llms.txt` links point at them. The HTML page does not advertise its
Markdown sibling with a per-page alternate link; it links its MyST source as
`_sources/<path>.md.txt` and the site-level `llms.txt`. Markdown links in the
siblings point back to `.html` anchors (e.g. cholesky's `../tensors.html#torch.Tensor`),
so following links from the Markdown representation exits into HTML.

The sibling Markdown is **derived from rendered HTML**, not from the authored
MyST or docstrings. Its defects are the strongest evidence about treating it
as machine truth:

- KaTeX math is duplicated/garbled: cholesky's source formula renders in the
  `.md` as `Letting K\mathbb{K}K be R\mathbb{R}R or C\mathbb{C}C,`
  (`scratch/pytorch-docs/probe-generated_torch.linalg.cholesky.md:7-11`).
- footnote definitions disappear while markers remain (dtype table; §6).
- RST grid-table spans collapse into the wrong columns (distributed; §6);
  generated autosummary tables lose their header (`quantization-support.md`;
  §6).
- docstring section labels (`Parameters:`, `Keyword Arguments:`, etc.) are
  plain paragraphs, not headings (§7).

**Other AI-era surfaces.**

- Theme configuration enables a "PyTorch Assistant" RunLLM widget
  (`runllm_assistant_id: "834"`, `PT:docs/source/conf.py:225-229`); the HTML
  loads `runllm-widget.js` and `runllmConfig`.
- The repo has contributor-facing agent skills under `PT:.agents/skills/`
  (19 skills), including `docstring` (writing conventions) and
  `document-public-apis` (coverage-driven workflow; "NEVER modifying Python
  source code", use `automodule`/`currentmodule` + autosummary/short names,
  verify with `make coverage`). These are agent guidance for maintaining the
  docs, not user documentation; their existence shows the project treats
  agent-readable docs and agent-executable maintenance workflows as separate
  concerns.
- The site's `llms.txt` behavior is a property of the pinned theme; no
  in-repo generator was found. The only related in-repo knobs found are the
  theme option `"llm_generate_full": "false"` (`PT:docs/source/conf.py:195`)
  and the absence of `/llms-full.txt` (404). The theme update that introduced
  `llms.txt` generation is
  [pytorch/pytorch#174806](https://github.com/pytorch/pytorch/pull/174806);
  the project deliberately disabled full-text generation for size reasons in
  [pytorch/pytorch#181921](https://github.com/pytorch/pytorch/pull/181921).

**What is absent.** In the inspected sources and published site there is no
hand-written page explaining how agents should use the documentation, no
structured per-API JSON metadata, no device-support data file, and no
per-function device query URL. Standard Sphinx artifacts exist
(`objects.inv`, `searchindex.js`, `genindex`/`py-modindex`, sitemap), but none
carries device support. The nearest machine-readable support information is
the runtime dispatcher (`_dispatch_dump_table`) and backend availability
functions.

**Stable IDs and glossary.** Concept pages carry explicit MyST labels that
cross-references and agents can target: `(accelerators)=` in `torch.md:196`,
`(cuda-semantics)=` in `notes/cuda.md:8`, `(autograd-mechanics)=` in
`notes/autograd.md:1`, `(nonsupported-numpy-feats)=` in the compile FAQ, and
`(multiprocessing-poison-fork-note)=` in `notes/multiprocessing.md:24`.
Generated API anchors come from the Python qualified names. `llms.txt` links
only page-level `.md` paths and uses no `#` fragments. No site-wide glossary
was found in the main-docs source; terms such as "accelerator", "device",
"dispatch key" and "stream" are defined in context.

**Assessment.** PyTorch has made the docs crawlable and has a discoverable
single-entry navigation file, which is a real AI-era affordance. But its
agent-facing layer is a derived HTML rendering, not a source-level contract,
and the llms index is a flat list. An agent cannot answer "which ops are
implemented on MPS/XPU" from the llms index, and even HTML→Markdown table
content can lose the necessary qualifiers. RSTSR can do better at low cost
because its corpus is smaller and its book source already carries structured
metadata.

## 9. Transferable design choices for RSTSR

### Borrow

1. **Device as a first-class, ubiquitous concept, with a separate
   device-agnostic layer.** PyTorch defines `torch.device` in one concept page,
   puts `device=` on every factory, pairs backend modules with
   `torch.accelerator`, and writes a dedicated "Device-agnostic code" guide.
   For RSTSR: define the device/backend/order model once in the book, expose
   the device-agnostic `DeviceAPI` surface as the user-facing reference, and
   keep concrete devices' extra APIs in per-device pages. This maps directly
   to RSTSR's `tensor`/`Device` generics and its multiple device crates.
2. **Two-level availability vocabulary.** PyTorch distinguishes
   `torch.backends.mps.is_built()` (install capability) from
   `torch.backends.mps.is_available()` (runtime/device visibility) and models
   the same for CUDA. RSTSR's support is gated by cargo features, linked BLAS libraries,
   runtime libraries, and build configuration; docs.rs builds with a fixed
   feature set. Adopt the vocabulary and state it explicitly in a device
   concept page. Then a `# Device support` block can say "compiled in this
   crate; requires feature `openblas`" rather than implying universal
   availability.
3. **Separate behavior variants as separate entry points, linked by
   `See also`.** `cholesky` vs `cholesky_ex` cleanly isolates a synchronization
   difference without a boolean that silently changes device behavior.
   RSTSR's anchor/variant and fallible `_f` conventions already support this;
   use it when behavior differs by device rather than overloading one
   function beyond its signature contract.
4. **Explicit audience targeting and stability labels.** The accelerator
   integration guide's "Target Audience" paragraph and the landing page's
   Stable/Unstable definitions are cheap and clear. RSTSR's book has separate
   user and dev areas; add audience/stability labels to device and backend
   pages and keep implementer material out of the first-hour path.
5. **A backend-implementer guide with a required surface, fallback semantics
   and reference implementation.** PyTorch's Accelerator Integration guide
   lists required device-management functions, the minimum operator set,
   `TORCH_LIBRARY_IMPL` registration, and CPU fallback
   (`PT:docs/source/accelerator/operators.md:13-169`). It documents fallback as
   a first-class path, not "support". For RSTSR: document the minimal
   device-crate contract, reference/naive fallback functions, and how fallback
   is reported. Require a new device to fill the capability registry (below)
   as part of adding it.
6. **Coverage/doctest gates.** PyTorch's Sphinx coverage list plus ignore
   lists turns "undocumented public API" into a finite work queue; doctests
   and PR previews catch stale examples. RSTSR already has rustdoc doctests,
   `doc_draft`-first examples, and a doc-coverage tracker; extend the tracker
   with device-support rows and run the support-table generator in CI.
7. **Shared repeated caveats.** PyTorch's common argument/note dictionaries
   keep repeated caveats consistent (`PT:torch/_torch_docs.py:10-221`). For
   RSTSR, use this only as a prose mechanism for repeated *explanations*; the
   support *facts* should come from the registry in Adapt 1.
8. **Reference rendered from source.** The "Rendered from the docstrings, so
   this reference cannot drift from the source" comment
   (`PT:docs/source/torch.compiler_api.md:118`) is the right principle.
   RSTSR's rustdoc already does this; the same should hold for any generated
   down-stream artifact (book matrix, md/llms views).

### Adapt

1. **One versioned device-support registry as the canonical home.**
   PyTorch's lack of such a registry is why per-op support is scattered across
   docstrings and long device notes. RSTSR should store device/backend support
   as structured data (one row per item × overload/form × device, with
   status/fallback/feature/version/note and test reference), generated from or
   validated against the device crates. It becomes the single source for:
   the rustdoc `# Device support` block; the book's function×device reverse
   index; a machine-readable JSON/CSV; and the llms/markdown views. This is the
   direct analogue of RSTSR's already-existing NumPy-differences three-layer
   scheme (registry → self-contained docstring → book page; see
   `rstsr-agents/skills/api-doc-conventions/SKILL.md` §8). Keep the volatile
   support facts out of hand-written prose. This extends §8's scheme rather
   than replacing its "manual mirror first, scripted generation later only if
   drift hurts" default: the registry may start as curated data, but the
   device × form matrix makes generated views worthwhile earlier, and the
   registry must remain the single source.
2. **Keep docs.rs self-contained.** A docs.rs reader has no book. The
   PyTorch pattern of moving device caveats to `/notes/cuda` and linking out
   (or of leaving per-op support unstated) is not acceptable for RSTSR's
   device crates. Every full-tier anchor should state its complete device
   contract inline: supported devices/forms, fallback status, feature
   conditions, and any behavior caveat. The book link can add explanation and
   the reverse index, but must not be the only place a fact exists. This
   mirrors RSTSR's "no dead-end links" rule for NumPy differences.
3. **Compact `# Device support` section, placed with the API contract.**
   Proposed shape: a short table (shape in §6) plus optional one-line prose
   for anything a table cannot express. RSTSR's canonical order currently has
   no device-support slot; its cross-device order notice lives before the
   `# Overloads Table`/`# Parameters` (`rstsr-core/src/tensor/manipulation/transpose.rs:35-37`).
   Because availability is a precondition for using the function, the
   recommended slot is alongside that notice and before `# Overloads Table`;
   if the team wants the top matter to stay order-only, place it immediately
   after `# Returns` instead. Whichever slot is chosen, add it to the policy
   order explicitly. Link it from `# Overloads Table`/`# Overload List` where
   support depends on the overload or argument group. Use the existing
   argument-group vocabulary (`RepeatArgs`, `eigh(&a)` vs `eigh((&a, &b))`)
   rather than inventing a second notion of "form". Avoid a per-docstring
   device narrative; the concept page carries the semantics.
4. **Availability/capability API documentation.** Follow PyTorch's model of
   documenting `is_available`/`is_built`/capability queries, adapted to
   RSTSR's traits and cargo features. In the device concept page, state the
   compile-time versus runtime distinction and how it is reported. In the
   per-function table, use a status word plus a pointer to the relevant query
   when support is conditional.
5. **Multiple implementations vocabulary.** Borrow PyTorch's distinction
   between a native kernel and a generic/fallback implementation (its
   accelerator guide's "fallback" operator and required operator set). Use
   explicit status values such as `Native`, `Fallback`, `Unsupported`, and
   `Runtime check` rather than a bare yes/no. This lets a function be
   "supported on `DeviceFaer` via a reference implementation" without
   pretending it has a specialized kernel. Distinguish this from the historical
   NumPy-differences tags in RSTSR's registry.
6. **Terminology page.** PyTorch separates "device type/location"
   (`torch.device`), "backend implementation" (dispatch key/backend modules),
   and "backend flags" (`torch.backends`). RSTSR's device generic names an
   execution backend and carries the default order; its BLAS library choice
   (OpenBLAS/MKL/etc.) is a separate layer. Define `device`, `backend crate`,
   `BLAS library`, `default order`, and `fallback` once in the book (and link
   from the rustdoc device blocks). PyTorch's lack of a glossary is a gap, not
   a pattern to copy.
7. **Table extraction discipline.** Adopt PyTorch's best table shape (the
   XPU "Aspect/CUDA/XPU/Device-agnostic" table) but not its worst (the
   distributed spanned grid table): no merged cells, no glyph-only legends, no
   essential footnotes, repeat the subject in every row, define status words
   once. Avoid `<br>` lists inside cells in generated tables; use separate
   rows or a companion list. Give each table a stable label/anchor in the
   book and a clear title/lead-in, and ensure the source representation is
   what both the HTML and any Markdown view are generated from.
8. **Agent-facing artifacts as source-generated views.** If RSTSR emits
   `llms.txt`/Markdown (the book already has the metadata to do so): generate
   from the MDX source and structured registry, not from rendered HTML;
   validate that footnotes, tables, math and link targets survive; link
   Markdown to Markdown rather than HTML; include section grouping,
   descriptions, audience labels, version/date and stable anchors. Give
   `llms.txt` a real structure (e.g. user book / dev book / API / device
   matrix) and avoid the flat 3,496-link list. Do not disable full-text by
   default merely because PyTorch did; RSTSR's corpus is small enough to
   evaluate per-section full text, and the measurement should be made rather
   than assumed. These artifacts also serve grep/QA/search, so they need not
   be justified by an AI product requirement.
9. **Version-scoped capability tables.** PyTorch's docs are versioned, but
   its `main` llms.txt points at stable, and its static prose drifts. RSTSR
   book pages already carry `rstsr_version` and `date`; include the version
   and generation date in generated device matrices, and derive each
   docs.rs/book release's table from that release's registry. This is the
   "stable prose vs volatile table" separation: explanatory prose can be
   stable; the capability table is generated and version-tagged.
10. **Keep concept pages from becoming monoliths.** Split PyTorch's CUDA
    semantics page's topics into linked, audience-scoped pages in the book
    (semantics/streams/memory/availability) and let each API page state only
    its own caveat. This reduces the search cost PyTorch imposes when a user
    must consult a very long device note to answer a per-function question.
11. **Canonical-home map (Q12).** Decide one home per kind of fact:
    - explanatory prose (why the device model works this way, order/layout
      semantics, fallback policy): one book concept page with stable anchors;
    - per-item contract (signature, parameters, returns, errors, device
      support, behavior caveats): the source docstring, rendered by rustdoc,
      with complete statements on the docs.rs page;
    - volatile capability facts (backend × function × overload, feature gates,
      status, fallback): the versioned device-support registry, with generated
      rustdoc/book/agent-facing views;
    - discovery metadata (titles, descriptions, audience, stability):
      maintained with the book page front matter and item metadata, then
      consumed by generated navigation files.
    Do not hand-maintain a second copy of any of these facts. PyTorch has at
    least three hand-written homes (module docstring, device notes, device API
    pages) and they disagree. Machine-readable companions worth generating, if
    RSTSR chooses to expose agent-facing artifacts, are the capability record,
    source-derived per-page Markdown, a grouped and described `llms.txt`, and a
    sitemap; a separate "AI docs" corpus or duplicate hand-maintained API index
    is not worth it.

### Do not copy

1. **The flat, description-less `llms.txt`.** PyTorch's file is a complete
   path list (3,496 entries), but it has no descriptions, no grouping by
   API/guide/device, two `<no title>` entries, and links to stable URLs even
   from main. It is a crawler index, not an architecture or a support
   inventory. Do not treat its existence as satisfying an agent-facing docs
   requirement.
2. **Deriving agent-facing Markdown from rendered HTML.** The `.md` siblings
   lose footnote definitions, corrupt merged tables and generated summary
   tables, duplicate KaTeX text, and flatten section labels. Do not make such
   a view the canonical machine representation, and do not ship it without
   fidelity checks.
3. **Ad hoc, prose-only device support.** PyTorch's device facts are in
   docstring Notes, argument descriptions, module-level availability
   functions, and separate notes pages; there is no per-op support view, no
   legend, and no validation. RSTSR has uneven per-device implementations and
   a docs.rs audience; copying this would leave the central question of this
   study unanswered on the API pages.
4. **Hand-maintained cross-backend matrices with spans and glyphs.** The
   distributed table's merged CPU/GPU header has no legend for `?`, and its
   Markdown rendering loses the backend/device association. Avoid row spans,
   glyph-only statuses, essential footnotes and undefined symbols in any
   table RSTSR generates or writes.
5. **The "Developer Notes" bucket for user-facing device semantics.** Label
   device concepts by audience and topic; do not hide the device contract
   under a legacy developer label where a user will not look.
6. **Tolerating stale prose.** The stale "It has a CUDA counterpart" module
   docstring and the CPU/CUDA-only `device` argument template show that
   hand-copied device facts decay. Do not duplicate device facts in prose when
   they can be generated or linked from the registry; if a short explanatory
   phrase is repeated, make it a template that is reviewed with the registry.
7. **Python-specific docstring rules as RSTSR rules.** PyTorch's 80-character
   line limit (for Jupyter popups), `optional` type convention, and
   Google-style Python sections are shaped by Python tooling. RSTSR should
   keep its rustdoc/Markdown conventions and its own present-tense,
   third-person policy; borrow only structural ideas (signature/first-line
   summary, exceptions, examples, cross-references) and specific cautious
   wording for device differences.
8. **Splitting the device story across unrelated top-level blocks.** PyTorch's
   Reference API, Developer Notes, User Guide and separate tutorials site work
   at its scale, but for RSTSR the documentation has a single book and a
   docs.rs API. Prefer one coherent device section/index with links from API
   pages over PyTorch's four-way distribution; do not copy the "tutorials are
   a different site" split as a design goal.
9. **Agent skills as a substitute for enforceable policy.** PyTorch's
   `.agents/skills/docstring` conflicts with `CONTRIBUTING.md` on line length,
   and `document-public-apis` encodes workflow while explicitly forbidding
   docstring edits. RSTSR already has detailed skills; keep one authoritative
   style source and generate/check agent guidance against it.
10. **A chat widget / `llms-full` as requirements.** The RunLLM widget and the
    disabled `llms-full.txt` are product/build choices; neither is needed for
    RSTSR's documentation model. Decide them after measuring the corpus and
    the reader use cases. Conversely, a small machine-readable capability
    record is justified even without an AI product because it drives the
    rustdoc table and the book index.

**Where PyTorch's prose/notes vs. generated-table split works and fails
(summary):**

| Approach in PyTorch | Works for | Fails for |
| --- | --- | --- |
| Short per-op Note/Warning in API page | A behavior surprise on a specific op (sync, nondeterminism) | Answering "which devices support this op"; completeness; comparison |
| Long device-semantics pages | Teaching device interactions, streams, memory | Finding a per-op caveat; conceptual load; keeping API pages self-contained |
| Hand-written device matrix (distributed) | A human overview ("which backend for which collective") | Text extraction (spans), legend, staleness, machine queries |
| Availability functions / backend flags | Runtime/install-specific availability | Static overview or comparison across ops |
| Generated autosummary lists | API navigation and summaries | Per-op capability data; Markdown conversion of headerless tables |
| `llms.txt` + `.md` siblings | Crawlability and per-page full text | Structured metadata, version consistency, fidelity of tables/math/footnotes |
| Runtime dispatch dump (`_dispatch_dump_table`) | Backend developer debugging | User docs or published per-op support; discoverability |

## 10. Evidence and citations

**Version/access snapshot.** Local PyTorch checkout
`~/Git-Others/pytorch` at commit
`d3c95b826330be0e72f45328fe9a9453166763c2` (branch `main`, `version.txt`
`2.17.0a0`), read on 2026-12-16. Published stable docs accessed 2026-12-16 at
<https://docs.pytorch.org/docs/stable/> (redirect to `/docs/2.15/`, version
switcher v2.15.0); main docs at <https://docs.pytorch.org/docs/main/> (switcher
v2.16.0 unstable; source links commit `c1c617d`). Version JSON:
<https://docs.pytorch.org/docs/pytorch-versions.json>.

**Key local sources.** `PT:docs/source/index.md:13-36`; `PT:docs/source/pytorch-api.md:1-71`;
`PT:docs/source/user_guide/index.md:1-53`; `PT:docs/source/notes.md:1-8`;
`PT:docs/source/torch.md:196-213`; `PT:docs/source/tensor_attributes.md:25-66,137-140,208-228`;
`PT:docs/source/notes/cuda.md:11-16,68,344,543,1413-1494,1726`;
`PT:docs/source/notes/randomness.md:1-10`;
`PT:docs/source/notes/mps.md:14-59`; `PT:docs/source/notes/xpu.md:76-84,494-502`;
`PT:docs/source/notes/multiprocessing.md:24`; `PT:docs/source/meta.md:1-30`;
`PT:docs/source/accelerator.md:3-28`;
`PT:docs/source/accelerator/index.md:17-22`; `PT:docs/source/accelerator/device.md:9-17`;
`PT:docs/source/accelerator/operators.md:13-169,352-368`; `PT:docs/source/distributed.md:38-70`;
`PT:docs/source/amp.md:56,189-230,322-337,414-429`;
`PT:docs/source/quantization-support.md:7-24`; `PT:docs/source/onnx.md:111`;
`PT:docs/source/notes/autograd.md:1-12`; `PT:docs/source/autograd.md:25-35`;
`PT:docs/source/user_guide/torch_compiler/core_concepts.md:1-13`;
`PT:docs/source/user_guide/torch_compiler/torch.compiler_faq.md:384-425`;
`PT:docs/source/torch.compiler_api.md:118`; `PT:docs/source/library.md:1-17`;
`PT:docs/source/notes/custom_operators.md:1-11`;
`PT:docs/source/community/contribution_guide.md:303-337`;
`PT:docs/source/conf.py:57-75,136,181,188-193,195,225-229,251,297,1059,2167-2199,2363-2405`;
`PT:docs/source/_templates/autosummary/`; `PT:CONTRIBUTING.md:718-769,862-879`;
`PT:torch/__init__.py:1-9,2874-2877`; `PT:torch/_torch_docs.py:1-7,10-221,593-664,1083-1114,1437-1444,7435-7437`;
`PT:torch/_tensor_docs.py:1-35,259-285,6849-6853`;
`PT:torch/linalg/__init__.py:8-16,71-126` (read via `git show`);
`PT:.agents/skills/docstring/SKILL.md` and `PT:.agents/skills/document-public-apis/SKILL.md`;
`PT:.ci/docker/requirements-docs.txt:1,5,63,72` (read via `git show`).

**RSTSR sources used (read-only, at `ee3caaab`).**
`book/docs/for-numpy.mdx:37,43`;
`book/docs/fundamentals/06-common_functions.mdx:147-152`;
`book/dev/doc-guide.mdx` (front-matter metadata and tested-listing conventions);
`rstsr-agents/skills/api-doc-conventions/SKILL.md` (tiers, language policy,
§8 NumPy-differences layers);
`rstsr-agents/skills/api-cheatsheet-conventions/SKILL.md` §1;
`rstsr-core/tests/tracking/doc_coverage.csv`;
`rstsr-core/src/tensor/manipulation/transpose.rs` (canonical docstring exemplar,
used for the section-order comparison).

**Key web artifacts (accessed 2026-12-16).**

- <https://docs.pytorch.org/docs/stable/llms.txt> — flat 3,496-entry index;
- <https://docs.pytorch.org/docs/main/llms.txt> — 3,544 entries, all links to stable;
- <https://docs.pytorch.org/docs/stable/generated/torch.linalg.cholesky.md> — generated API Markdown; math duplication;
- <https://docs.pytorch.org/docs/stable/generated/torch.addmm.md> — overload example;
- <https://docs.pytorch.org/docs/stable/notes/cuda.md> — Markdown sibling of CUDA semantics;
- <https://docs.pytorch.org/docs/stable/distributed.md>, <https://docs.pytorch.org/docs/stable/quantization-support.md> — table conversion evidence;
- <https://docs.pytorch.org/docs/stable/notes/xpu.md> — 404 on stable at access time; the table is in the local main source (line 494-502);
- <https://docs.pytorch.org/docs/stable/robots.txt>, <https://docs.pytorch.org/docs/stable/sitemap.xml>, <https://docs.pytorch.org/docs/stable/objects.inv>, <https://docs.pytorch.org/docs/pytorch-versions.json>;
- <https://docs.pytorch.org/docs/2.15/notes/cuda.html> — HTML `<meta name="llm:*">`, alternate llms link, RunLLM widget, no per-page `.md` alternate;
- <https://docs.pytorch.org/tutorials/llms.txt>, <https://docs.pytorch.org/tutorials/index.md>, <https://docs.pytorch.org/tutorials/beginner/basics/intro.md>;
- contributor workflow/theme context: [pytorch/pytorch#174806](https://github.com/pytorch/pytorch/pull/174806), [pytorch/pytorch#181921](https://github.com/pytorch/pytorch/pull/181921).
- general prose style reference: Microsoft Writing Style Guide,
  <https://learn.microsoft.com/en-us/style-guide/grammar/verbs> and
  <https://learn.microsoft.com/en-us/style-guide/grammar/person> (accessed
  2026-12-16).

**Scratch probes and quoted excerpts.** `scratch/pytorch-docs/llms.txt`
(stable), `scratch/pytorch-docs/probe-docs.pytorch.org_docs_main_llms.txt`,
`scratch/pytorch-docs/probe-generated_torch.linalg.cholesky.md`,
`scratch/pytorch-docs/probe-tensor_attributes.md`,
`scratch/pytorch-docs/md-distributed.md`, `scratch/pytorch-docs/md-addmm.md`,
`scratch/pytorch-docs/md-generated_torch.median.md`,
`scratch/pytorch-docs/cuda-2.15.html`, `scratch/pytorch-docs/index-published.md`,
and `scratch/pytorch-docs/probe-docs.pytorch.org_tutorials_*`.

**Method note.** The local checkout is a sparse partial clone. Paths outside
the sparse set were read with `git show HEAD:<path>` at the same commit; line
numbers refer to that commit. Web `.md`/`llms.txt`/HTML artifacts were fetched
with `curl` and are preserved in scratch; none of the reference checkouts or
tracked RSTSR repositories were modified.

**Access limitation.** Google's developer documentation style guide
(`developers.google.com/style`) timed out from this environment; it was not
used as evidence. The style recommendation in §7 instead cites the Microsoft
Writing Style Guide, and PyTorch's own CONTRIBUTING links to Sphinx's Google
docstring example. The stable XPU `.md` page returned 404 at access time; the
XPU statements above come from the local `main` source. The local PyTorch
checkout was still materialising its sparse worktree at the start of the
session; all quoted local files were read successfully at the commit above.

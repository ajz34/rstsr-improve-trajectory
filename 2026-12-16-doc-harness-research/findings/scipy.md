# SciPy documentation harness — findings

Research date: 2026-12-16. Library: SciPy only. All paths below are relative to the
local checkout `/home/a/Git-Others/scipy` unless stated otherwise. Web sources were
accessed on 2026-12-16.

## 1. Snapshot

**Local source.** Checkout `/home/a/Git-Others/scipy` at commit
`791ccf2df0947f370849fb3fe567420fe06a8390` (commit date 2026-08-08 12:44:29 -0400).
`pyproject.toml:30` declares `version = "2.0.0.dev0"`; `doc/source/conf.py:78`
derives the Sphinx version from `scipy.__version__`, stripping `.dev*` to `.dev`.
I did not rebuild the docs; I read the source and sampled the published HTML.

**Published docs.**

| Surface | Version observed | URL |
| --- | --- | --- |
| Stable docs | **SciPy v1.18.0 Manual**, page date “June 19, 2026”; footer: Sphinx 8.1.3, PyData Sphinx Theme 0.19.0 | <https://docs.scipy.org/doc/scipy/> |
| Development docs | **SciPy v2.1.0.dev Manual** | <https://scipy.github.io/devdocs/> |
| Version archive | `development`, `1.18.0 (stable)` preferred, `1.17.0`, `1.16.2`, … | <https://scipy.github.io/devdocs/_static/version_switcher.json> |

The local checkout's 2.0.0.dev0 is therefore not byte-identical to either live
version; I distinguish source-based claims from live-page checks where it matters.
The docs version selector and archive are real: the switcher JSON lists the
development site and each archived release, with 1.18.0 marked `preferred`
(`doc/source/conf.py:227-237` configures the switcher).

**Build system and source of truth.** Sphinx, not a custom docs framework.
`doc/source/conf.py:40-54` enables `sphinx.ext.autodoc`,
`sphinx.ext.autosummary`, `numpydoc`, `sphinx-design`, `myst_nb`,
`jupyterlite_sphinx`, `doi_role`, the SciPy-specific `scipyoptdoc`, and a local
`array_api_capabilities_table` extension. `pyproject.toml:165-179` pins/requires
Sphinx, numpydoc, MyST-NB, JupyterLite, matplotlib and `tabulate`. The theme is
`pydata_sphinx_theme` (`doc/source/conf.py:203`), styled as a normal Sphinx
manual with a search box, version switcher, and top navigation. Local docs are
built with `spin docs` or `pixi run docs`; `make dist` is the release build
(`doc/README.md:20-35`).

The source of truth is mixed by layer:

- **API submodule pages** are generated from the subpackage `__init__.py`
  docstring through `automodule`. `doc/source/reference/sparse.rst`,
  `interpolate.rst`, `optimize.rst` and `special.rst` are only `automodule`
  stubs (`.. automodule:: scipy.<name>` with `:no-members:` etc.).
- **Function/class/method pages** are autosummary stubs generated at build time
  into `doc/source/reference/generated/`, which is git-ignored
  (`.gitignore:140`). Templates live in `doc/source/_templates/autosummary/`
  (`function.rst`, `class.rst`, `method.rst`, …). A class page hides members and
  creates hidden autosummary entries for its methods, so each method gets its
  own generated page.
- **Tutorials and guides** are hand-written ReST and MyST Markdown/Jupyter
  notebooks under `doc/source/tutorial/` (`doc/README.md:22-28`).
- **Capability tables** are generated from runtime metadata at doc build time
  (`doc/source/array_api_capabilities_table.py`); the per-function table is
  injected into docstrings by a decorator, not typed into the docstring.
- The custom `scipyoptdoc` extension generates method-specific `minimize` pages
  by substituting implementation defaults and re-labelling the implementation's
  `Options` section (`doc/source/scipyoptdoc.py:1-17`).

Machine artefacts served by the stable site that I verified: Sphinx search index
(`searchindex.js`, 200), general index (`genindex.html`, 200), intersphinx
inventory (`objects.inv`, 200), and the version-switcher JSON. `py-modindex.html`
returned 404; `doc/source/conf.py:266-268` sets `html_domain_indices = False`.
Official search is the theme's search button; there is no custom search layer.

## 2. Information architecture

**Top-level navigation.** The landing page presents four cards — User guide,
API reference, Building from source, Developer guide — and a hidden toctree with
six top-level entries: Installing (external to scipy.org), User Guide, API
reference, Building from source, Development, Release notes
(`doc/source/index.rst:33-111`). The cards define the intended split in their
own copy:

- User guide: “The user guide provides in-depth information on the key concepts
  of SciPy with useful background information and explanation.”
- API reference: “The reference guide contains a detailed description of the
  SciPy API. The reference describes how the methods work and which parameters
  can be used. It assumes that you have an understanding of the key concepts.”
  (`doc/source/index.rst:33-60`).

**Observation: there is no how-to / explanation / tutorial split in the
Diátaxis sense.** “User Guide” is the single narrative home, and each chapter is
organized by subpackage. The only separately named categories are the
additional user guides listed at the end of the tutorial TOC (ARPACK, csgraph,
parallel execution, security, thread safety; `doc/source/tutorial/index.rst:62-68`),
the developer guide, and release notes. “Explanation” is a description in the
landing card, not a navigable category.

**API reference organization.** `doc/source/reference/index.rst:10-30` is a
toctree of 17 subpackages (`scipy.cluster` … `scipy.stats`). The page then says:

> SciPy's functionality is organized into submodules, whereas the main namespace
> (`scipy`) only has a few utility functions. In SciPy, most functions and
> classes are self-contained and are straightforward to use.

The main namespace itself says only testing/build/version helpers and
`LowLevelCallable` live in `scipy` “by design” (`scipy/__init__.py:5-20`). The
reference index also contains a hand-written ASCII hierarchy table of public
submodules, preceded by “The public submodules have the following structure”
(`doc/source/reference/index.rst:53-…`).

The categories inside each subpackage come from its module docstring, not from
the toctree. The project states this as a design convention:

> The reference documentation should first give a categorized list of the
> contents of the module using `autosummary::` directives, and after that explain
> points essential for understanding the use of the module.

and:

> Tutorial-style documentation with extensive examples should be separate and
> put under `doc/source/tutorial/`.

(`doc/source/dev/api-dev/design_conventions_modules.rst:34-44`). The module
docstrings accordingly mix a categorized autosummary index and module-level
usage notes. Examples:

- `scipy/special/__init__.py:1-…` has an opening description of ufuncs and
  broadcasting, a note that non-ufunc functions are marked in section text,
  “Error handling” functions, and alphabetical/topical categories of functions
  with one-line descriptions.
- `scipy/sparse/__init__.py:1-25` has a migration warning, a “Submodules” section,
  “Sparse array classes”, construction/combining/manipulation sections, a
  “Usage information” section with seven formats, and examples.
- `scipy/stats/__init__.py:10-29` begins with a scope statement (“Statistics is a
  very large area, and there are topics that are out of scope for SciPy and are
  covered by other packages”) before the distribution categories.

**Observation: “advanced” material is separated by topic and by document type,
not by a single advanced section.** Examples:

- Sparse migration and the legacy matrix API are separate documents linked from
  the sparse module warning: `doc/source/reference/sparse.migration_to_sparray.rst`
  and `sparse.spmatrix_api.rst`.
- Statistics has an old and a new distribution infrastructure; the tutorial page
  for the old one explicitly points to the new transition guide
  (`doc/source/tutorial/stats/probability_distributions.rst:3-7`;
  `doc/source/tutorial/stats/rv_infrastructure.md`).
- Interpolation has a dedicated `interp2d` transition guide
  (`doc/source/tutorial/interpolate/interp_transition_guide.md`).
- Array API backend support is documented in the **developer** guide under
  “Design & Architecture” (`doc/source/dev/index.rst:20-28`;
  `doc/source/dev/api-dev/array_api.rst`), with per-function support tables
  inserted into API docstrings and module coverage tables in the developer guide.
- The special-functions chapter separates the Cython typed bindings from the
  ufunc API in a later section (`doc/source/tutorial/special.rst`,
  “Cython Bindings for Special Functions”).

**Search and versioning.** Search is the standard Sphinx/PyData search UI.
Documentation is versioned through the version switcher; stable and development
sites coexist, and archives are under `docs.scipy.org/doc/scipy-<version>/`.
The dev site labels itself 2.1.0.dev while the pinned local checkout is
2.0.0.dev0, a reminder that stable, development and checked-out source can be
three different versions.

## 3. Audience path and conceptual load

**Assumed background is explicit.** The user guide opens with SciPy as an
algorithm layer *on NumPy* (“SciPy is a collection of mathematical algorithms
and convenience functions built on NumPy … high-level commands and classes for
manipulating and visualizing data”, `doc/source/tutorial/index.rst:11-15`).
The API reference introduction assumes “an understanding of the key concepts”
(`doc/source/index.rst:52-57`). Docstring style is delegated to NumPy's guide
(`doc/source/dev/api-dev/design_conventions_modules.rst:31-32`), and the
documentation guide says writing docstrings is covered by NumPy's
“howto-document” rather than re-explaining it
(`doc/source/dev/contributor/rendering_documentation.rst:54-57`). SciPy
therefore does not teach array fundamentals as part of its first-hour material.

**Observation: there is no user-facing “Getting started” or quickstart page.**
The only user-facing “Getting started” section is inside the sparse tutorial
(`doc/source/tutorial/sparse.rst:15`); the other “Getting started” material is
developer-facing. The nearest first-hour navigation is:

1. the landing-page User Guide card,
2. the tutorial index table, which links each subpackage name to its API
   reference and its user-guide chapter (`doc/source/tutorial/index.rst:19-59`),
3. a per-subpackage narrative chapter, with API reference used for detail.

The reader chooses a subpackage rather than following a prescribed sequence.
There is no single “first hour” path of concepts; each chapter is an independent
on-ramp.

**How concepts are sequenced in those chapters (examples).**

- *Sparse* starts from “only a few locations have data”, shows a dense array
  beside a COO sparse array, then introduces formats/tradeoffs, implicit versus
  explicit zeros, duplicate entries and canonical formats
  (`doc/source/tutorial/sparse.rst:13-18`, `61-…`, `120-…`). It is a genuine
  data-model tutorial: it explains what is stored, what conversion does, and
  what algorithms may cost.
- *Interpolation* starts from `numpy.interp` for simple linear interpolation,
  then introduces `CubicSpline` objects and later more specialized class
  objects; the transition guide compares old and new call forms
  (`doc/source/tutorial/interpolate/1D.rst`; `interp_transition_guide.md`).
- *Optimization* starts with a concrete Rosenbrock objective and `minimize`,
  introduces `args`, method-specific options, and result objects; the chapter
  includes solver-comparison tables and long method notes
  (`doc/source/tutorial/optimize.rst:19-…`).
- *Linear algebra* starts by comparing `scipy.linalg` with `numpy.linalg` and
  then explains `numpy.matrix` versus 2-D ndarray
  (`doc/source/tutorial/linalg.rst:18-36`). A separate guide defines “batch” and
  “core shape” for N-D linear algebra and explicitly says SciPy prefers “batch”
  over “stack” (`doc/source/tutorial/linalg_batch.md:28-66`).
- *Statistics* starts by warning that there are two distribution
  infrastructures, that the tutorial page covers the older one, and that the
  newer one is documented separately (`probability_distributions.rst:3-7`).

**Deferred/advanced load.**

- The main API index is exhaustive; it is written as something to consult once
  you know which subpackage you need, not as a reading sequence.
- Specialized topics are separate pages: ARPACK, csgraph, parallel execution,
  thread-safety, security (tutorial index), the new stats infrastructure,
  sparse migration, `interp2d` migration, and the Array API developer guide.
- Scientific/mathematical depth lives in `Notes` and `References` of individual
  docstrings and in separate guide pages, not in the first paragraph of the
  API reference.
- Array API support is explicitly experimental and hidden behind an environment
  variable (`doc/source/dev/api-dev/array_api.rst:6-11`, `24-36`); its detailed
  explanation is developer-facing, while the user sees a per-function note and
  table.

**Observation about the first-hour framing.** The docs are written for a
numerical user who already knows NumPy and Python: they explain SciPy's
algorithms, data structures and caveats, but not ndarray creation, indexing or
dtype rules. The high-level “what is this library for” is in one sentence at the
top of the user guide; the rest is organized as a reference manual with
embedded tutorials.

## 4. Docstring / page anatomy

**Base conventions.** Docstrings are numpydoc-format. The project states that
user-visible functions follow the NumPy documentation style
(`doc/source/dev/api-dev/design_conventions_modules.rst:31-32`), and the
documentation guide treats numpydoc validation as part of contribution quality
(`doc/source/dev/contributor/development_workflow.rst:289-290`). A rough source
scan of `scipy/**/*.py` and `scipy/**/*.pyx` (869 files) finds the
`Parameters` header in 326 files, `Returns` 301, `Notes` 250, `Examples` 241,
`References` 207, `See Also` 139, `Raises` 64, `Attributes` 61, `Methods` 27.
These are indicative, not a census of every compiled API, but they show that
mathematical Notes and literature References are normal, not exceptional, and
that `Raises`/`Warns` are comparatively sparing.

**Representative section structures (observed).**

| Object | Sections in order | Teaching function |
| --- | --- | --- |
| `scipy.optimize.minimize` (function) | Summary; Parameters; Returns; See Also; Notes; Examples | `Returns` names `OptimizeResult`; `Notes` holds long method-by-method solver guidance; method-specific generated pages add per-method defaults/`Options`. |
| `scipy.optimize.OptimizeResult` (result class) | Summary; Attributes; Notes | Attributes list fields; Notes states not all attributes are present and that it is “essentially a subclass of dict with attribute accessors” (`scipy/optimize/_optimize.py:114-155`). |
| `scipy.stats` distributions | Module summary/scope; categorized autosummary; per-distribution class pages | The module docstring teaches “each univariate distribution is an instance of a subclass of `rv_continuous` (`rv_discrete` for discrete distributions)” before listing names (`scipy/stats/__init__.py:32-41`). |
| `scipy.special.gamma` (ufunc) | Summary + math; Parameters; Returns; Notes; References; Examples | Definition and domain in the summary; identity/caveats and a version-history note in Notes; DLMF/C99 references. |
| `scipy.sparse.csr_array` (class) | Summary; construction-mode list; Attributes; Notes (advantages/disadvantages/canonical format); Examples | Documents the storage model and operation costs; ends with `# numpydoc ignore=PR01` (`scipy/sparse/_csr.py:343-472`). |
| `scipy.interpolate.PPoly` / `BSpline` (classes) | Summary + math; Parameters; Attributes; Methods; See Also; Notes; Examples (BSpline) | Math definition and data representation; `PPoly` Notes warns “High-order polynomials in the power basis can be numerically unstable” (`scipy/interpolate/_interpolate.py:1337-1394`; `_bsplines.py:705-…`). |
| `scipy.spatial.transform.Rotation` (class) | Summary with bulleted representations/operations; Parameters; Attributes; Methods; See Also; Notes (`versionadded`); Examples | Lists the `from_*` constructors and says “`Rotation(...)` is not supposed to be instantiated directly” (`scipy/spatial/transform/_rotation.py:103-132`). |

**Representative excerpts.**

`minimize` describes its return object and delegates detail:

```
Returns
-------
res : OptimizeResult
    The optimization result represented as a ``OptimizeResult`` object.
    Important attributes are: ``x`` the solution array, ``success`` a
    Boolean flag indicating if the optimizer exited successfully and
    ``message`` which describes the cause of the termination. See
    `OptimizeResult` for a description of other attributes.
```
(`scipy/optimize/_minimize.py:234-241`).

`gamma` puts its history and numerical contract in Notes, not the summary:

> Prior to SciPy version 1.15, `scipy.special.gamma(z)` returned `+inf` at each
> pole. This was fixed in version 1.15, but with the following consequence …
> We recommend instead using the function `rgamma` for the reciprocal gamma
> function in such cases.

(`scipy/special/_special_ufuncs_docs.cpp:6366-6379`). It also has a real
`.. math::` definition and references to DLMF and ISO C 99
(`_special_ufuncs_docs.cpp:6327-6385`).

The sparse class page puts its operational limitations in a Notes section with
`Advantages of the CSR format` and `Disadvantages of the CSR format` subsections:
row slicing and matrix-vector products are fast; column slicing and changing
sparsity structure are expensive (`scipy/sparse/_csr.py:401-414`).

**Parameter and return wording.** Observed conventions in the examples:

- Type-first parameter lines with shape/default/optional markers, e.g.
  `fun : callable`, `x0 : ndarray, shape (n,)`, `jac : {callable, '2-point', '3-point', 'cs', bool}, optional`,
  `bounds : sequence or Bounds, optional`, `options : dict, optional`
  (`scipy/optimize/_minimize.py:61-…`, `194-…`).
- Mathematical objects document shapes next to the type, e.g.
  `c : ndarray, shape (k+1, m, ...)`, `x : ndarray, shape (m+1,)`
  (`scipy/interpolate/_interpolate.py:1347-1356`).
- Notes supplies algorithm/behavior detail and caveats; See Also connects
  related functions; References supplies literature; Examples supplies runnable
  doctests. `gamma` uses “scalar or ndarray” for its return type because it is
  a ufunc (`_special_ufuncs_docs.cpp:6343-6346`).
- Explicit constraints use the normative “must” style described below.
- Some class pages add a non-numpydoc construction list before `Attributes`;
  result objects may omit Examples; the structure varies with the object's
  teaching job rather than being mechanically identical.

**Generation.** Representative API page anatomy is therefore:

1. autosummary template header with a module-name prefix (`prename` HTML div in
   `_templates/autosummary/function.rst` and `class.rst`),
2. `autofunction`/`autoclass`/`automethod` rendering of the numpydoc docstring,
3. for classes, hidden autosummary generation of method pages,
4. for `minimize` method pages, `scipyoptdoc` rewrites the signature and moves
   the implementation's `Options` into a rendered `Options` section.

**Examples and doctests.** Examples are CI-executed and compared with the
documented output; the contributor guide says failures indicate the example or
API has drifted (`rendering_documentation.rst:244-250`). Examples must be
self-contained with explicit imports and data definition
(`rendering_documentation.rst:212-242`). Plotting is enabled for docstrings
(`conf.py:293-294`), so some Examples are visual rather than only textual.
Tutorial pages also use `.. plot::` directives. Documentation includes
“Try it in your browser!” JupyterLite buttons for notebook pages, with an
experimental warning and a note about large first-import downloads
(`conf.py:423-435`); the warning is itself a good example of hedging an
experimental feature.

**Versioning, citations and deprecation inside pages.**

- `.. versionadded::` / `.. versionchanged::` appear throughout; the contributor
  rules place `versionadded` for a new function in `Notes`, and for a new
  argument at the end of that argument's description
  (`rendering_documentation.rst:131-138`).
- References use `:doi:` and `:arxiv:` roles; contributor guidance recommends
  DOIs and permits Wikipedia citations only with article title, “Wikipedia” as
  the source name, and URL (`rendering_documentation.rst:140-167`). Examples in
  source: `scipy/spatial/transform/_rotation.py:1278`,
  `scipy/stats/qmc.py:175`.
- Deprecations use `.. deprecated:: 1.18.0` with a replacement message; there is
  also a custom `.. legacy::` directive whose default text says the object “is
  considered legacy and will no longer receive updates” and recommends modern
  alternatives (`conf.py:526-556`; `rendering_documentation.rst:285-331`).
  Examples of `.. deprecated::` in source include
  `scipy/spatial/_kdtree.py:27`.
- Sparse and statistics module warnings are prominent; the sparse warning is in
  the module docstring and repeated in `csr_matrix`
  (`scipy/sparse/__init__.py:18-25`; `scipy/sparse/_csr.py:477-484`).

## 5. Deviations from NumPy and how they are taught

**Positioning: SciPy is not an array library.** It documents itself as built on
NumPy (`doc/source/tutorial/index.rst:11-15`), assumes NumPy input/output
(`doc/source/dev/api-dev/design_conventions_modules.rst:18-19`), and adopts
NumPy's docstring style. The closest it comes to a front-door comparison is the
linear-algebra tutorial's section “scipy.linalg vs numpy.linalg”:

> `scipy.linalg` contains all the functions in `numpy.linalg` plus some other
> more advanced ones not contained in `numpy.linalg`.

> Another advantage of using `scipy.linalg` over `numpy.linalg` is that it is
> always compiled with BLAS/LAPACK support, while for NumPy this is optional.
> Therefore … use `scipy.linalg` instead of `numpy.linalg`.

(`doc/source/tutorial/linalg.rst:18-34`). The same chapter then contrasts
`numpy.matrix` with 2-D `numpy.ndarray`, showing matrix-multiplication syntax
and its confusions before showing the ndarray equivalents
(`linalg.rst:36-…`). These are explicit “what changes relative to NumPy”
sections, but they are localized to a tutorial, not a global migration guide.

**Sparse data model is the most detailed deviation.** The module docs say
sparse arrays “are similar to NumPy arrays” but:

> it is **strongly discouraged** to use NumPy functions directly on these
> arrays because NumPy typically treats them as generic Python objects rather
> than arrays, leading to unexpected (and incorrect) results.

and recommend checking for a SciPy implementation or converting to dense
(`scipy/sparse/__init__.py:143-151`). The tutorial explains why: storage is
compressed, so “no data” is an *implicit* zero, explicit zeros are distinct for
some algorithms, duplicate entries are possible, conversions may sum
duplicates, and formats have canonical forms and different operation costs
(`doc/source/tutorial/sparse.rst:13-18`, `61-…`, `120-…`, `198-…`). Class pages
repeat format-specific advantages/disadvantages. The docs also teach the
generational change from sparse matrices to sparse arrays with an overview of
operator and shape differences plus a step-by-step migration guide
(`doc/source/reference/sparse.migration_to_sparray.rst`).

**Distribution objects teach a family/instance model.** The new statistics
infrastructure is introduced as:

> distribution families are classes named according to `CamelCase` conventions.
> They must be instantiated before use, with parameters passed as keyword-only
> arguments. *Instances* of the distribution family classes can be thought of
> as random variables.

(`doc/source/tutorial/stats/rv_infrastructure.md:80-81`). The same guide
explains that old `loc`/`scale` parameters are no longer accepted and that
shifting/scaling is expressed with arithmetic operators
(`rv_infrastructure.md:182-186`), and it states that the old infrastructure is
not deprecated at that time (`rv_infrastructure.md:72`). This is an unusually
explicit object-model transition: it names the two models, what an instance
means, which methods changed names, and the migration path.

**Interpolation and optimization use object results.** Interpolation teaches
`CubicSpline` as an object constructed from data and called for evaluation
(`doc/source/tutorial/interpolate/1D.rst`), with class pages providing math,
attributes, methods and numerical caveats (`PPoly` / `BSpline`).
`minimize` returns an `OptimizeResult` object; the API explains its important
attributes and links to the class, and the class page warns that attributes are
solver-dependent and enumerable via `keys()`
(`scipy/optimize/_minimize.py:234-241`; `_optimize.py:114-155`). The tutorial
uses `res.x`/`res.fun` after optimization, so the object shape is learned by
example as well as by reference.

**Special functions are presented as ufuncs, with a separate typed layer.**
The module description says functions accept NumPy arrays and follow
broadcasting/automatic array-looping rules, and that non-ufunc functions are
marked in section text (`scipy/special/__init__.py:14-20`). The tutorial then
teaches the Cython `cython_special` layer as a separate typed API, explaining
differences such as pointer-based multiple returns
(`doc/source/tutorial/special.rst`, Cython bindings section). The user is thus
given the array contract first and the low-level scalar contract later.

**Array API support is a second, explicitly experimental dispatch model.**
The developer guide states the main principle as *“array type in equals array
type out”* and explains stricter validation, rejection of NumPy matrix/masked
arrays/object arrays, round-tripping through NumPy for compiled code, and why
silent device transfer is considered bad practice
(`doc/source/dev/api-dev/array_api.rst:14-18`, `24-36`, `205-250`). It shows a
capability matrix with CPU/GPU columns and caveats for JAX JIT/Dask, and says
“Additional caveats may be listed in the docstring of the function”
(`array_api.rst:93-121`). On an individual function page this becomes a Notes
table, e.g. `scipy.signal.firwin` on the stable site has an “Array API Standard
Support” block stating that support is experimental, that `SCIPY_ARRAY_API=1`
enables it, and a Library × CPU/GPU table.

The teaching is therefore a combination of:

- a named array-backend/device concept and an explicit contract (“array type in
  equals array type out”),
- a runtime dispatch mechanism (`array_namespace`) and explicit failure modes
  (e.g. compiled functions with GPU tensors raise `TypeError`,
  `array_api.rst:46-60`),
- generated per-function tables, plus optional caveats in Notes,
- a developer guide for internals and caveats,
- and an out-of-scope marker for functions that will never support it.

For the RSTSR evaluation menu, SciPy's approach is therefore a combination of
generated badge/table, prose caveat and developer-facing contract. SciPy does
not split the public API into per-backend overloads or entry points (dispatch is
on the input array type), and I found no documented public capability query
function; support is declared in documentation/tests and inferred by trying a
backend. This is the closest SciPy analogue to RSTSR's device-support problem,
but its detail lives mostly in developer docs plus per-function Notes.

**Other non-ndarray models.** `scipy.sparse.linalg.LinearOperator` is documented
as an abstract interface where iterative solvers only need matrix-vector
products; a subclass must implement `_matvec`/`_matmat`, optionally
`_rmatvec`/`_adjoint` (`scipy/sparse/linalg/_interface.py:72-100`). This teaches
a protocol/dyn trait-like object model rather than an array type. `Rotation`
teaches object construction through `from_*` class methods and warns against
calling the constructor directly (`_rotation.py:103-132`). In all these cases
the pattern is: explain the mathematical/operational object, give the entry
points, list attributes/methods, then state limitations and invariants.

## 6. Tables and context

**How often tables are used.** Most navigation is autosummary lists, not tables.
A scan of `doc/source` finds only four `.. list-table::` directives (tutorial
index, tutorial/optimize, tutorial/signal, reference/sparse.spmatrix_api) plus a
few large grid tables (`tutorial/interpolate.rst`, `tutorial/signal.rst`).
Tables are used when selection, correspondence or coverage is the task.

**Observed table patterns and context.**

1. **Subpackage/navigation table** — `doc/source/tutorial/index.rst:19-59`.
   Lead-in: “The following table lists the subpackages SciPy provides. The left
   column contains the names which link to their API reference whereas the
   right column provides a description and links to the corresponding chapter of
   this User Guide (if available).” Header cells are self-describing:
   “Subpackage (link to API reference)” and “Description (link to User Guide
   chapter)”. No table caption/ID. Cell content is a link (or literal text for
   chapters not yet written), and the two link destinations are distinguished.
   This is a human navigation table and duplicates information in the API
   toctree; a separate `refguide_check` tool exists to keep `__all__` and the
   reference guide aligned.

2. **Subpackage API hierarchy table** — `doc/source/reference/index.rst:53-…`.
   An ASCII grid with a tree of public modules and one-line descriptions. It is
   introduced as a structure overview, not as a data table. It duplicates the
   toctree and the `PUBLIC_MODULES` list used by tooling
   (`scipy/_lib/_public_api.py:1-42`). No caption/ID.

3. **Routine-selection tables** — `doc/source/tutorial/interpolate.rst:16-78`.
   Lead-in: “In short, routines recommended *for interpolation* can be
   summarized as follows”. Columns are `kind`, `routine`, `continuity`,
   `comment`; rows are grouped by 1-D, N-D curve, N-D regular grid, N-D
   scattered; blank cells in grouping columns; routine cells contain links; some
   comments contain code literals. A second grid table covers smoothing and
   approximation. Context comes from the section heading, lead-in and
   neighbouring explanatory prose, not from a caption. No table ID.

4. **Solver-capability tables** — `doc/source/tutorial/optimize.rst:795-…` and
   `1020-…`. Lead-in: “Find a solver that meets your requirements using the
   table below. If there are multiple candidates, try several and see which
   ones best meet your needs (e.g. execution time, objective function value).”
   Header: Solver / Bounds Constraints / Nonlinear Constraints / Uses Gradient /
   Uses Hessian / Utilizes Sparsity. Cells use `✓`, occasionally `(✓)`, and
   blank cells. The table has no legend in that section; the meaning of `(✓)`
   is not explained there. This is a scan aid, not a self-contained
   specification. The surrounding advice (“try several”) correctly limits what
   the table promises.

5. **Legacy-to-new parameter correspondence** — `doc/source/tutorial/signal.rst:2047-…`.
   A grid table under a paragraph ending “The following table shows those
   correspondences”; rows enumerate legacy `mode`/`scaling`/`return_onesided`
   combinations and columns give the modern `fft_mode`/`scaling`; `---` marks
   no counterpart. The context is explicit and the table is a translation aid.

6. **Two-function membership table with `:header-rows: 0`** —
   `doc/source/reference/sparse.spmatrix_api.rst:70-81`. A source comment says
   the list-table is used “to suppress a consistency check warning during build”
   because the functions are already referenced elsewhere. This is a table used
   as a build-system workaround rather than as a user-facing comparison.

7. **Generated Array API coverage tables** — the systematic table system.
   - The per-function docstring note uses prose plus a `Library | CPU | GPU`
     table, with symbols `✅`, `⛔`, `n/a`, and sometimes `⚠️ no JIT` or
     `⚠️ computes graph`. It is inserted into `Notes` by `xp_capabilities`; it
     is a drop-down in HTML (`scipy/_lib/_array_api.py:858-1000`).
   - Module coverage pages use tables generated by `tabulate` from the runtime
     capability registry (`doc/source/array_api_capabilities_table.py:64-158`;
     `doc/source/dev/api-dev/array_api.rst:1348-…`). Module rows show counts and
     percentages per CPU/GPU/JIT capability. Additional per-function coverage
     tables on those developer pages link function names to generated API pages
     and emit a legend:
     “✔️ = supported”, “✖ = unsupported”, “N/A = out-of-scope”, and, when
     relevant, “blank = not currently documented”
     (`array_api_capabilities_table.py:95-148`).
   - The tooling explicitly distinguishes `OUT_OF_SCOPE`, `YES`, `NO` and
     `UNKNOWN` in the data model
     (`scipy/_lib/_array_api_docs_tables.py:77-82`). Functions without a
     capability declaration are counted as unsupported in the module
     percentages, and the helper comments that this is a limitation; the
     coverage tables' per-function legend has the “blank = not currently
     documented” state for them.

**Machine-readable companions.** The hand-written manual tables have no
caption, stable ID, or machine-readable companion. The Array API tables do:
their source is the runtime capability declarations used simultaneously for
pytest markers, the docstring tables, and the module coverage tables. The
decorator's docstring says it has two effects — test tagging and injecting the
docstring table (`scipy/_lib/_array_api.py:932-949`); the developer guide says
the same (`doc/source/dev/api-dev/array_api.rst:505-521`). The public module
list is also a single source for build/test tooling
(`scipy/_lib/_public_api.py:1-6`).

**Interpretation (not observation).** SciPy's manual tables are optimized for a
human scanning a tutorial. They rely on a lead-in sentence for meaning and are
not designed to be extracted or linked independently. The generated capability
tables are the one place where the project enforces a data source and a legend;
even there, per-function tables use symbol-only cells and no version stamp.
For RSTSR's function × device tables, the generated capability model is the
better pattern to borrow, but the table contract should be stricter.

## 7. Wording and language conventions

The authoritative project rules are in
`doc/source/dev/contributor/rendering_documentation.rst` (SciPy-specific) and
the linked primary style references: the numpydoc format guide
(<https://numpydoc.readthedocs.io/en/latest/format.html>) and NumPy's
“howto-document” guide (linked from
`rendering_documentation.rst:54-56`). The SciPy guide's explicit rules:

- **Requirement wording.** Section “Use ‘must’, not ‘should’”: “When specifying
  a required condition on the input parameters, the word ‘must’ is preferable to
  ‘should’.” Example: ``x must be nonnegative``. (`rendering_documentation.rst:109-130`).
  This is a concrete, enforceable rule, though not used perfectly everywhere.
- **Version markup.** For a new function, `versionadded` goes in `Notes`, not
  in the opening description; for a new argument it goes at the end of the
  argument description (`rendering_documentation.rst:131-138`).
- **Citations.** Wikipedia is allowed when the article title, “Wikipedia”, and
  URL are given; DOIs are strongly recommended and use `:doi:`; arXiv has a
  special role (`rendering_documentation.rst:140-167`).
- **Formatting.** Bulleted lists must not be indented and need blank lines
  before/after; the prior line must not end with `::`
  (`rendering_documentation.rst:169-211`).
- **Examples.** Every Examples section in docstrings or general docs “must be
  self-contained”: all imports explicit, data defined, code should “just work”
  when pasted into a fresh interpreter; explanations can be interspersed but
  blank lines must separate code blocks from explanatory text
  (`rendering_documentation.rst:212-242`).
- **Randomness.** Examples must use `np.random.Generator` and the canonical
  `np.random.default_rng`. Seeds are optional; if used, avoid common values and
  use a `SeedSequence`-generated value. Doctests use a default hidden seed, the
  rendered docs hide it, and examples “should not refer to precise numerical
  values based on random data” (`rendering_documentation.rst:244-283`).
- **Legacy APIs.** Use the custom `legacy` directive; the default message says
  the object/function/submodule is “considered legacy and will no longer receive
  updates” and recommends modern alternatives; a custom replacement message is
  strongly recommended (`rendering_documentation.rst:285-331`;
  `conf.py:526-556`).

**Observed writing style.**

- API reference summaries are short declarative sentences (“Compute the gamma
  function.”, “Compressed Sparse Row array.”); Notes/Examples use explanatory
  or imperative prose. Tutorials use “we”/“you” and direct instructions
  (“Find a solver that meets your requirements…”). This is a voice split
  between reference and narrative pages, not a single house voice.
- Parameters are type-first and usually carry units, allowed values, shape,
  default or “optional”; the type line may enumerate literal choices, e.g.
  `{'2-point', '3-point', 'cs'}`. Constraints are often in the parameter
  description with “must”.
- Mathematical definitions use `.. math::` with LaTeX macros (the docs include
  `tutorial/_LaTeXMathMacros.rst`, used by the FFT tutorial and others);
  identities, approximation details and historical changes go into Notes.
  References are used for formulas, tables of functions and standards.
- API pages use Crossref roles (`:func:`, `:class:`, `:ref:`, `:doc:`) and the
  `default_role = "autolink"` setting, so backticked names resolve.
- Provisional and negative claims are marked: “experimental and hidden behind an
  environment variable”, “out of scope”, “not currently documented”, “N/A”, and
  “is not deprecated at this time”. This is good practice for
  capability/status statements, though SciPy still makes some future-facing
  statements (“In the next few releases we expect to deprecate…”,
  `scipy/sparse/__init__.py:20-22`).
- Scope is stated explicitly rather than implied. The statistics module lists
  out-of-scope areas and points to other packages
  (`scipy/stats/__init__.py:15-29`); the Array API guide marks out-of-scope
  functions and evolving policy (`array_api.rst:645-658`).

**Enforcement and waivers.** NumPyDoc validation is run over public API;
`tools/linting/numpydoc_lint.py` calls `numpydoc.validate.validate` and maintains
an explicit skip list of rules (GL01, GL02, GL03, GL09, SS05, SS06, ES01,
PR08, PR09, RT02, RT04, RT05, SA01-SA04, EX01) plus per-object exceptions.
Docstrings can opt out with comments such as
`# numpydoc ignore=PR01` (`scipy/sparse/_csr.py:472`). A separate
`tools/refguide/refguide_check.py` checks that objects in module `__all__` are
present in the reference guide (and vice versa), executes doctest examples, and
checks RST formatting. This is a documentation harness as much as a style guide:
coverage is verified mechanically, not assumed.

## 8. AI-agent affordances

**Absence (verified).** There is no `llms.txt`, `llms-full.txt`, AI-reader
guide, or machine-oriented docs landing page in the checkout. I also checked the
live sites on 2026-12-16: the stable root and docs root returned 404 for
`llms.txt`, and the development site's `llms.txt` returned 404. A repository
search for `llms.txt`, `llms-full`, “AI agent”, “coding agent”, etc. found only
the contributor AI policy, not reader documentation. There is no glossary page.
There is no published JSON API description or capability manifest; the Sphinx
inventory and search index are the conventional machine-readable artefacts.

**What does exist that is agent-relevant.**

- **Sphinx inventory** `objects.inv` on the stable site (200; about 125 kB). It
  is an intersphinx-compatible index of object names → URIs and is useful to
  documentation tools. `conf.py:283-286` uses intersphinx mappings to NumPy,
  Python, matplotlib, statsmodels, etc., which is how cross-project references
  are resolved.
- **Search index** `searchindex.js` (200; about 344 kB), `genindex.html`, and
  standard Sphinx anchors. Stable anchors are generated for every API object,
  and the docs also define explicit labels for capability sections and guides
  (e.g. `dev-arrayapi`, `array_api_support_signal_cpu`,
  `dev/api-dev/array_api.rst:1`, `array_api_modules_tables/signal.rst`).
- **Version switcher JSON** (200) listing development, stable and archived docs.
- **Source links** to GitHub. `conf.py:443-518` defines `linkcode_resolve` so
  rendered API pages link to the exact source location, at the release tag or
  main checkout.
- **Structured capability/test metadata in source**: decorators write both test
  markers and docstring tables, and `PUBLIC_MODULES` is shared by public-API
  tests and doc-table generation (`scipy/_lib/_array_api.py:932-949`;
  `scipy/_lib/_public_api.py:1-6`). This is structured data, but it is not
  exposed as a standalone public JSON file.
- Interactive JupyterLite examples (“Try it in your browser!”) are a
  human-facing feature with an experimental warning, not an agent feature.

**AI policy.** The only dedicated AI document is contributor governance:
`doc/source/dev/conduct/ai_policy.rst`. It requires disclosure of AI use,
makes the submitter responsible for understanding the code, forbids
autonomous AI-agent pull requests (“The use of an AI agent that writes code and
then submits a pull request autonomously is not permitted. A human must check
any generated code and submit a pull request”), and asks contributors not to use
AI to speak for them in project communication (`ai_policy.rst:11-72`). This is
about contributions, not about how agents should read the docs.

**Interpretation.** SciPy's docs are machine-accessible in the normal web sense
(inventory, anchors, search index, stable version URLs) but not deliberately
agent-oriented. The strongest agent-relevant documentation fact is the
consistency and source-of-truth discipline of its generated capability tables,
not any special AI artifact.

## 9. Transferable design choices for RSTSR

The following are **recommendations** (interpretation), tied to RSTSR's needs:
the book is Docusaurus, API docs are rustdoc on docs.rs, and a function may be
implemented by several device backends with uneven support. A docs.rs page can
be read without the book and without JavaScript.

### Borrow

1. **One capability registry, several renderings.** SciPy's `xp_capabilities`
   declaration is simultaneously the test-tagging source and the source of
   per-function and per-module documentation tables. RSTSR should define each
   public operation's device/backend support once — status per device, plus
   argument/behaviour caveats — and generate:
   - the “Device support” section of the function's rustdoc page,
   - the book's function × device reverse index,
   - the book's device explanation page summaries,
   - device-specific test/skip matrices if the harness needs them.
   SciPy's `BackendSupportStatus` enum (`YES`, `NO`, `OUT_OF_SCOPE`, `UNKNOWN`)
   and the explicit “blank = not currently documented” legend are especially
   relevant: separate *unsupported* from *out of scope* and *not yet verified*.
   (`scipy/_lib/_array_api_docs_tables.py:77-82`;
   `doc/source/array_api_capabilities_table.py:95-148`.)

2. **Teach data structures and domain objects with invariants and limits, not
   only signatures.** The strongest SciPy pages do this: sparse formats list
   advantages/disadvantages and explain implicit zeros/canonical form;
   `OptimizeResult` warns that fields are solver-dependent; `PPoly` warns about
   numerical instability; `Rotation` names its construction entry points and
   says not to instantiate directly. RSTSR types that represent storage,
   layout, devices, or operation results should document: what the object is,
   legal construction paths, invariants (e.g. order/layout/device ownership),
   cost and limitations, and what is *not* guaranteed. This is directly
   transferable to rustdoc type pages and book concept pages.

3. **Dedicated transition/comparison guides for API generations.** SciPy's
   sparse-matrix→sparse-array, old→new distribution infrastructure, and
   `interp2d`→class guides use side-by-side examples, mapping tables, exact
   equivalence checks and explicit “recommended for new code” guidance. RSTSR
   already has a NumPy-facing story; the style to borrow is the standalone
   transition page with runnable pairs and a mapping table, not a scattered
   list of caveats. This is especially useful for an eventual deprecation of a
   function or for a second-generation device API.

4. **Normative wording discipline.** Adopt SciPy's explicit rules where they
   map: use “must” for required conditions; put version-added notes in a
   consistent place (RSTSR should define its rustdoc equivalent, e.g. a
   “Since” note in a fixed section); make every example self-contained and
   executed; use deterministic RNG examples; cite literature with DOI/arXiv
   (or a stable reference key); and state out-of-scope/unsupported cases
   instead of leaving silence. For RSTSR's scientific/numerical pages, the
   parallel is stronger: required device/argument conditions, numerical
   precision caveats, and assumptions about input ordering should be written as
   testable constraints.

5. **Scope statements.** The statistics module's explicit “out of scope, use
   these other packages” list is a useful model for RSTSR pages: say which
   operations are intentionally not provided and where a user should go. This
   prevents the docs from implying capabilities that the implementation does
   not promise.

### Adapt

6. **Use module-level docs as the API index, but do not hand-list every item.**
   SciPy's module docstring is the reference landing page, which fits rustdoc's
   crate/module documentation. However, SciPy must run `refguide_check` to keep
   `__all__` and the hand-maintained autosummary lists aligned, and it
   duplicates module lists in a tutorial table. RSTSR should keep a concise
   curated category page, then generate function/type lists (or links to
   module item lists) from the public API metadata. One canonical list; pages
   for each category link to it rather than repeating it.

7. **Present device support as a combination, not one mechanism.** SciPy's
   actual pattern is: a single entry point, runtime dispatch on array type, a
   generated table in the API page's Notes, optional extra caveats, and a
   developer guide for the contract. RSTSR should combine:
   - a per-function “Device support” section (table plus short caveats),
   - a book explanation of the device model and backend limitations,
   - a reverse index in the book (function × device) generated from the same
     registry,
   - a runtime capability query/trait if RSTSR's Rust API can expose one, so a
     user does not have to trial-and-error.
   Use a separate entry point only when semantics or arguments genuinely differ
   per device; when they do, the per-function note should point to the
   alternative and why. SciPy's `out_of_scope` marker shows how to say
   “intentionally unsupported” without pretending a gap is a queue item.

8. **Table shape for humans and machines.** A concrete shape derived from this
   study:

   - **Human scan target (book reverse index):** one page per capability
     dimension (CPU/GPU/JIT/lazy or device classes), with a title that names
     the scope, fully qualified function/module names in rows and device
     columns. Use text labels (`supported`, `unsupported`, `not applicable`,
     `unknown`) plus a legend visible on the same page; never make empty cells
     mean “unsupported”. Include short notes for argument/behaviour
     differences, or link to a per-function “Device support” section. Place a
     version/commit and “generated from” line with the table. The subject is
     then unambiguous without surrounding prose.
   - **Per-function API section:** heading “Device support for
     `crate::module::function`”, a small table with one row per device and
     explicit status/notes columns, followed by a stable link to the book's
     device model. Static Markdown/rustdoc HTML only; docs.rs cannot run a
     JavaScript dropdown.
   - **Machine record:** generate a manifest keyed by stable IDs rather than
     parsing the table — e.g. `(crate::module::function, device/backend)` →
     status, caveat text, test/source anchor, last-verified version. The
     human table and book reverse index are renderings of that record. This
     gives agents and tooling a queryable artifact without creating a separate
     hand-maintained “AI docs” surface; the manifest is justified first as the
     source for the human tables and tests.
   - **Keep volatile facts separate from stable prose.** Device support,
     coverage percentages, and test status are volatile; the device model,
     memory/order semantics, and algorithm caveats are stable explanation. The
     canonical home for each should be distinct: stable prose in the book (or
     a numbered explanation page), volatile tables generated from the
     manifest, API pages linking to both. SciPy does this only partially: its
     stable Array API explanation is in the developer guide while its volatile
     tables are injected into user-facing API pages. RSTSR should invert that
     for device support: the explanation belongs in the user book, because
     device support is a first-class user question.

9. **AI-era information architecture without assuming an AI product.** SciPy
   demonstrates that standard web artifacts (Sphinx inventory, stable anchors,
   search index, versioned URLs) plus source-derived structured metadata are
   enough for machine discovery; it publishes no special agent file. For
   RSTSR, the useful generated companion is not `llms.txt` by default but the
   capability manifest and a stable anchor scheme for every “Device support”
   section and every book concept page. If an `llms`-style artefact is later
   desired, generate it from the same public docs/manifest rather than curating
   it separately. Stable headings and full qualified names are more durable
   than a fixed list of prompts or summaries.

### Do not copy

10. **Do not copy SciPy's scale of hand-maintained lists.** Huge module
    docstrings enumerate every public item and require a coverage checker
    (`tools/refguide/refguide_check.py`). This is expensive and easy to drift;
    RSTSR should generate or derive lists from public API metadata and keep
    prose curated. The same applies to manual tables duplicating toctrees.

11. **Do not copy symbol-only table cells and unstated semantics.** The
    per-function Array API tables use `✅`/`⛔`/`n/a`/`⚠️` cells without a legend
    on that page, and manual solver tables use `✓`/`(✓)`/blank with no legend.
    This is poor for accessibility, text extraction and precision. Use text
    statuses, an explicit legend, and a notes column.

12. **Do not import Sphinx/HTML-specific mechanisms into rustdoc.** Dropdowns
    inserted by a Python decorator, custom Jinja autosummary templates, raw
    HTML prefixes, and JupyterLite links are Sphinx/theme features. RSTSR's
    docs.rs must work as static rustdoc; the equivalent features are headings,
    Markdown tables, links, and generated text inserted at build time.

13. **Do not hide user-relevant capability explanations in the developer
    guide.** SciPy keeps the Array API contract in `dev/api-dev/` and only a
    table plus a short note on API pages. For RSTSR, a docs.rs reader must be
    able to learn what a device status means and where to find the device model
    from the page itself; the book should own that explanation. Conversely,
    do not over-promise a capability that is only “not currently documented”;
    SciPy's `UNKNOWN`/“blank” distinction is worth keeping, but the status
    vocabulary must be visible and consistent.

14. **Do not make vague future commitments.** Sparse says “In the next few
    releases we expect to deprecate the sparse matrix interface”
    (`scipy/sparse/__init__.py:20-22`). A docs harness for RSTSR should prefer a
    versioned deprecation or a clearly labelled proposal, and not let a
    “legacy” API live indefinitely without an explicit status. This connects to
    the broader “avoid promises the implementation does not make” rule.

## 10. Evidence and citations

**Versions and live checks (accessed 2026-12-16).**

- Local checkout: `/home/a/Git-Others/scipy`, commit `791ccf2df0947f370849fb3fe567420fe06a8390`,
  2026-08-08; `pyproject.toml:30` version `2.0.0.dev0`.
- Stable docs: <https://docs.scipy.org/doc/scipy/> — “SciPy v1.18.0 Manual”,
  page date June 19, 2026; footer Sphinx 8.1.3 / PyData Sphinx Theme 0.19.0.
  Specific pages checked: <https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.firwin.html>,
  <https://docs.scipy.org/doc/scipy/reference/sparse.html>,
  <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.OptimizeResult.html>
  (showing “Array API Standard Support” on the function page, and API version
  titles).
- Development docs: <https://scipy.github.io/devdocs/> — “SciPy v2.1.0.dev Manual”.
- Version archive: <https://scipy.github.io/devdocs/_static/version_switcher.json>.
- Machine-readable artefacts: <https://docs.scipy.org/doc/scipy/objects.inv> (200),
  <https://docs.scipy.org/doc/scipy/searchindex.js> (200),
  <https://docs.scipy.org/doc/scipy/genindex.html> (200),
  `py-modindex.html` (404).
- AI artefacts: <https://docs.scipy.org/doc/scipy/llms.txt> (404),
  <https://docs.scipy.org/llms.txt> (404),
  <https://scipy.github.io/devdocs/llms.txt> (404). No matching files in the
  checkout.

**Primary local sources.**

- Navigation/build/versioning: `doc/source/index.rst`, `doc/source/tutorial/index.rst`,
  `doc/source/reference/index.rst`, `doc/source/conf.py`, `doc/README.md`,
  `pyproject.toml:165-179`.
- API organization/generation: `doc/source/dev/api-dev/design_conventions_modules.rst`,
  `doc/source/_templates/autosummary/*`, `doc/source/scipyoptdoc.py`,
  `doc/source/array_api_capabilities_table.py`,
  `scipy/_lib/_public_api.py`, `scipy/_lib/_array_api_docs_tables.py`.
- Module/reference examples: `scipy/__init__.py`, `scipy/sparse/__init__.py`,
  `scipy/special/__init__.py`, `scipy/stats/__init__.py`,
  `scipy/special/_special_ufuncs_docs.cpp`.
- Object/data-model pages: `scipy/optimize/_minimize.py:54-…`,
  `scipy/optimize/_optimize.py:114-155`, `scipy/sparse/_csr.py:343-472`,
  `scipy/interpolate/_interpolate.py:1337-1394`,
  `scipy/interpolate/_bsplines.py:705-…`,
  `scipy/spatial/transform/_rotation.py:103-132`,
  `scipy/sparse/linalg/_interface.py:72-100`.
- Tutorials/guides: `doc/source/tutorial/index.rst`,
  `doc/source/tutorial/sparse.rst`,
  `doc/source/tutorial/linalg.rst`,
  `doc/source/tutorial/linalg_batch.md`,
  `doc/source/tutorial/optimize.rst`,
  `doc/source/tutorial/interpolate.rst`,
  `doc/source/tutorial/interpolate/1D.rst`,
  `doc/source/tutorial/interpolate/interp_transition_guide.md`,
  `doc/source/tutorial/stats/probability_distributions.rst`,
  `doc/source/tutorial/stats/rv_infrastructure.md`,
  `doc/source/tutorial/signal.rst`,
  `doc/source/tutorial/special.rst`,
  `doc/source/reference/sparse.migration_to_sparray.rst`.
- Style/validation: `doc/source/dev/contributor/rendering_documentation.rst`,
  `doc/source/dev/contributor/development_workflow.rst:289-290`,
  `doc/source/dev/core-dev/deprecations.rst.inc`,
  `tools/linting/numpydoc_lint.py`, `tools/refguide/refguide_check.py`.
- Array API/device analogue: `doc/source/dev/api-dev/array_api.rst`,
  `doc/source/dev/api-dev/array_api_modules_tables/*.rst`,
  `doc/source/array_api_capabilities_table.py`,
  `scipy/_lib/_array_api.py:760-1005`.
- AI policy: `doc/source/dev/conduct/ai_policy.rst`.

**Scratch copies.** Fetched stable pages and the version switcher JSON are under
`scratch/scipy-docs/` for verification of the live checks above.

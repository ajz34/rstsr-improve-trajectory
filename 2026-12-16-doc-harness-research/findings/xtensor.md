# xtensor — documentation findings

Agent: `xtensor-docs`. Date: 2026-12-16. Scope: xtensor only.

Labels used below: **[O]** observation (verified in source or on the live site),
**[I]** interpretation, **[R]** recommendation. Line numbers refer to the
checkout named in §1; web content was accessed 2026-12-16. Raw probe output
and counts are in `scratch/xtensor-docs/probe-log.md`.

---

## 1. Snapshot

| Item | Value | Evidence |
|--|--|--|
| Library version | xtensor **0.27.2** | `include/xtensor/core/xtensor_config.hpp:13-15` |
| Commit | `eb899eab6b11cffb8bd3fd1efa4873ec3b4137c3` (2026-11-11, "Forward port of 0.27.2 fixes (#2970)") | `git log -1` on shallow clone of `master` |
| Local path | `~/Git-Others/xtensor` (read-only; 406 tracked files, clean tree) | — |
| Language requirement | C++20 | `docs/source/index.rst:33-35`; `README.md:34-37` |
| Official docs | <https://xtensor.readthedocs.io/en/latest/> (Sphinx + Breathe, `sphinx_rtd_theme`, Read the Docs) | `readthedocs.yml`, `docs/source/conf.py:14` |
| Second published output | Doxygen-only HTML at <https://xtensor-stack.github.io/xtensor> | `.github/workflows/gh-pages.yml`; `README.md:7` badge |
| Doc build system | Doxygen → XML → Sphinx/Breathe. `make html` runs `doxygen` then `sphinx-build` | `docs/Makefile` (target `html`); `docs/Doxyfile` (23 lines; `GENERATE_XML = YES`, `INPUT = ../include`); `docs/source/conf.py:21-23` |
| Docs tool env | `breathe`, `sphinx_rtd_theme` (conda-forge) | `docs/rtd_environment.yml`; `docs/ghp_environment.yml` (doxygen) |
| Source of truth — narrative | Hand-written RST under `docs/source/` (`*.rst`, `quickref/`, `developer/`) | §2 |
| Source of truth — API | 100% generated from Doxygen comments in `include/xtensor/**/*.hpp`; `docs/source/api/*.rst` are thin "glue" files (36 `doxygenclass`, 106 `doxygenfunction`, 27 `doxygengroup`, 6 `doxygentypedef`) | §4 |
| Versioned docs | Only RTD `latest` (master) and `stable` (older line). Per-tag URLs 404 | probe table in `scratch/xtensor-docs/probe-log.md` |
| Size | Narrative pages: 335 code blocks, 33 tables (31 of them on the `numpy.rst` cheat sheet), 3 math directives; `changelog.rst` 2396 lines | counts in probe log |

---

## 2. Information architecture

### 2.1 Navigation [O]

The whole navigation is six captioned toctrees in `docs/source/index.rst:47-119`.
The rendered sidebar captions on the live `latest` page match exactly.

| Caption | Pages (in order) |
|--|--|
| INSTALLATION | `installation`, `changelog` |
| USAGE | `getting_started`, `expression`, `container`, `scalar`, `adaptor`, `operator`, `view`, `indices`, `builder`, `missing`, `histogram`, `random`, `rank`, `file_loading`, `build-options`, `pitfall` |
| QUICK REFERENCE | `quickref/basic`, `builder`, `operator`, `math`, `reducer`, `view` (duplicate of the USAGE page), `quickref/iterator`, `manipulation`, `chunked_arrays` |
| API REFERENCE | `api/expression_index`, `api/container_index`, `api/iterator_index`, `api/function_index`, `api/io_index`, `api/xmath`, `api/shape` |
| DEVELOPER ZONE | `compilers`, `dev-build-options`, `developer/xtensor_internals`, `external-structures`, `releasing` |
| MISCELLANEOUS | `numpy` (cheat sheet), `numpy-differences`, `closure-semantics`, `related`, `bindings` |

### 2.2 How the API reference is organised [O]

- **By concept, not alphabetically.** Five index pages, each with one to three
  framing sentences and a toctree of one-page-per-header files:
  - "Expressions and semantic" (`api/expression_index.rst:7-20`) — `xexpression`, `xsemantic_base`, `xcontainer_semantic`, `xview_semantic`, `xeval`.
  - "Containers and views" (`api/container_index.rst:7-35`) — framed with the inheritance fact: "The final container classes (`xt::xarray`, `xt::xtensor`) mainly implement constructors and value semantic, most of the xexpression API is actually implemented in `xstrided_container` and `xcontainer`." (lines 10-12).
  - "Iterators" (`api/iterator_index.rst`), "Functions and generators" (`api/function_index.rst`), "IO Operations" (`api/io_index.rst`).
- **Two "hot" pages are promoted** to the top-level API REFERENCE list beside the indexes: `api/xmath` (mathematical functions) and `api/shape` (`index.rst:98-99`).
- **Each per-header page is a glue file.** Pattern: a title, a `Defined in ``<header path>``` line (59 such lines across `api/`), then Breathe directives. Three directive styles coexist:
  1. `.. doxygenclass:: xt::xarray_container` + `:members:` — containers, views (`api/xarray.rst:6-7`).
  2. `.. doxygengroup:: basic_functions` + `:members:` — free functions collected by `@defgroup` in the header (`api/basic_functions.rst:14-15`; `core/xmath.hpp:431`); same for `xt_xeval`, `xt_xadapt`, `xt_xsort`, `xt_xshape`.
  3. Explicit per-overload `.. doxygenfunction:: xt::ones(const I (&)[L])` — the doc author chooses which overloads appear and in what order (`api/xbuilder.rst:6-52`, `api/xview.rst:8-28`).
- **Hand-written overload summary where the generator falls short.** `api/xreducer.rst:9-14` adds a section "Available overload families" listing three `xt::reduce(...)` forms as a bullet list, because Breathe does not collapse overloads into a family.

### 2.3 Generated vs hand-written; linkage [O]

- Narrative pages contain no autodoc at all; they link *into* the generated reference with 586 `:cpp:` roles (428 `:cpp:func:`, 133 `:cpp:type:`, 25 enum) and *out* to NumPy/SciPy with 204 `:any:` intersphinx roles (`conf.py:45-51` maps numpy, scipy, xtensor-blas, xtl). 42 explicit `.. _label:` targets provide stable deep links (e.g. `lazy-evaluation`, `closure-semantics-label`, `build-configuration`, `external-dependencies`, `header-migration`).
- The API pages link back to narrative pages only through the Doxygen `\ref`/`@sa` names, not to `.rst` pages — there is no "see the guide" path from a function entry (§4.4).
- Search: the RTD theme's client-side search (`searchindex.js`, 500 KB) and `genindex.html`. No filter-by-category, no symbol-type filter.

### 2.4 Placement of transition material [O]

`numpy` (cheat sheet), `numpy-differences` and `closure-semantics` sit under
MISCELLANEOUS, i.e. **after** the developer zone, not on the USAGE path. The
README compensates with deep links to the two key artifacts: the header
migration guide (`README.md:122-124`) and the cheat sheet (`README.md:205-209`).

### 2.5 Versioning and migration [O]

- `installation.rst:119-197` "Migrating from xtensor 0.25 or earlier" carries two
  list-tables: "Before 0.26 | Since 0.26" (16 header-path replacements) and
  "xtensor release | C++ standard | Minimum xtl version" (three rows, lines
  182-193), closing with "consult the changelog for other API and dependency
  changes" (line 195-196).
- The same release→dependency data exists a second time in `README.md:94-113`
  (16 rows, adds the optional `xsimd` column).
- The RTD `stable` build is two lines behind: its index only mentions C++14 and
  its installation page lacks the migration section. A reader who lands on
  `stable` sees 0.25-era instructions.

### 2.6 Duplication and drift observed [O]

- The same page `view` is in two toctrees (`index.rst:64`, `:84`).
- `build-options.rst` and `dev-build-options.rst` share the title "Build and
  configuration" and both list the configuration macros (`build-options.rst:20-41`
  vs `dev-build-options.rst:59-82`); the CMake option is spelled
  `XTENSOR_CHECK_DIMENSION` in one place (`dev-build-options.rst:19`) and the
  macro `XTENSOR_ENABLE_CHECK_DIMENSION` elsewhere.
- `random.rst:13-127` is a hybrid: each section heading *is* a `:cpp:func:`
  link, and 16 of 19 sections are empty (heading only); only `seed`, `gamma`
  and `weibull` have body text.

[I] The IA is a classic two-site-in-one: a hand-written guide and a generated
reference that are glued by cross-references in one direction only. Its
strength is the concept-indexed entry into the reference; its weakness is that
every fact that is not mechanically generated (option lists, cheat-sheet rows,
version tables) has more than one home and has drifted.

---

## 3. Audience path and conceptual load

### 3.1 The first hour [O]

`index` → `installation` → `getting_started` → `expression` → `container`.

- `getting_started.rst` is four **complete, compilable programs**, each with
  includes and its exact printed output: (1) `view(arr1, 1) + arr2` — slicing
  plus broadcasting (lines 16-63); (2) in-place `reshape` (137-165); (3) index
  access (182-212); (4) `xt::pow` broadcasting (214-249). The compile command is
  given immediately after example 1 (`g++ -I ...`, line 54) and then the CMake
  route (65-135).
- Optional build features are introduced **as CMake target-link names**, each
  with its own `.. note::` stating what it does and its cost:
  `xtensor::optimize` ("sets `-march=native` ... renders it hardware dependent",
  lines 96-107) and `xtensor::use_xsimd` ("an optional dependency ... enables
  simd acceleration ... renders it hardware dependent", lines 109-117).
- No concept is explained on this page beyond one sentence per example.

### 3.2 Concept sequence [O]

1. **Lazy model first.** The first concept page, `expression.rst`, states the
   thesis in one sentence: "the return type of an expression such as
   `x + y * sin(z)` is **not an array**" (line 20), adds a performance
   reassurance ("quite the same assembly as the following loop", line 36) and
   then the consequence: "if you use the same expression in two assign
   statements, the computation of the expression will be done twice" (line 61).
   Forcing evaluation (`xt::eval`, with the `auto&&` advice, lines 71-86) and
   broadcasting (88-122, with ASCII shape-alignment diagrams) follow on the same
   page.
2. **Memory model before container types.** `container.rst` opens with "a
   contiguous one-dimensional buffer combined with an indexing scheme" and
   defines row-major/column-major in terms of strides (lines 10-22); then the
   `layout_type` enum "can be used in two ways" — compile-time template argument
   vs runtime (lines 24-37); only then the three container kinds (76-87), a
   performance paragraph on heap- vs stack-allocated shapes (153-167), and
   aliasing with the `xt::noalias(b) = a + c;` opt-out (169-219).
3. **One concept per page thereafter:** `scalar`, `adaptor`, `operator`, `view`,
   `indices`, `builder`, `missing`, `histogram`, `random`, `rank`,
   `file_loading`, then `build-options`, then `pitfall` **last** in USAGE.
4. **Deferred to MISCELLANEOUS:** `closure-semantics` (lifetime rules,
   with the `closure_type` trait implementation shown as code, lines 37-70) and
   `numpy-differences`.
5. **Deferred to DEVELOPER ZONE:** internals with an explicit prerequisite
   sentence: "*xtensor* makes heavy use of the CRTP pattern, template
   meta-programming, universal references and perfect forwarding. One should be
   familiar with these notions before going any further."
   (`developer/xtensor_internals.rst:10-13`).

### 3.3 How the reader is told what a page covers [O]

`quickref/basic.rst:18-21` opens with a scope note: "Except if mentioned
otherwise, the methods described below are available for the three kinds of
containers, even if the examples show `xt::xarray` usage only." The same page
lists the four tensor kinds as one-line definitions (lines 11-16) and then gives
parallel initialization code for each kind (lines 25-60). The quick reference is
code-first: `quickref/basic.rst` has 20 code blocks and no table.

### 3.4 Vocabulary [O]

Terms are introduced in prose at first use ("closure types",
`closure-semantics.rst:18-20`; "aliasing", `container.rst:175`; "the temporary
variable rule", line 181) and reused verbatim later (`pitfall.rst:66-71` uses
"captured by reference"). There is **no glossary page**.

### 3.5 Conceptual load [I]

A newcomer must hold: lazy expressions; lvalue/rvalue capture; three container
kinds plus a layout enum with compile-time/runtime duality; four view families
with different capability and cost; and build macros. xtensor front-loads the
first and third, and defers the second — the one that produces the worst bugs
(`pitfall.rst:73-110`) — to the end of the navigation, mitigated only by the
pitfalls page.

---

## 4. Docstring / page anatomy

### 4.1 What a function page contains [O]

The source of truth is the C++ comment; Breathe renders it verbatim. Tag
frequency across `include/`: `@param` 1139, `@return` 314, `@tparam` 302,
`@warning` 40, `@see` 13, `@note` 10.

Representative simple function, `abs` (`core/xmath.hpp:434-442`):

```cpp
 * @ingroup basic_functions
 * @brief Absolute value function.
 *
 * Returns an \ref xfunction for the element-wise absolute value
 * of \em e.
 * @param e an \ref xexpression
 * @return an \ref xfunction
```

As rendered on the live page `api/basic_functions.html` (text-extracted):

```
template<class E> inline auto abs(E &&e) noexcept -> detail::xfunction_type_t<math::abs_fun, E>
Absolute value function.
Returns an xfunction for the element-wise absolute value of e.
Parameters:
  e – an xexpression
Returns:
  an xfunction
```

So a minimal entry is **signature → brief → description → Parameters (name –
text) → Returns**. There is no example, no NumPy counterpart, no since-version,
no exception/panic list, and no backend information.

### 4.2 Variation [O]

| Variant | Example | What is added |
|--|--|--|
| Constraint note | `fmod`, `core/xmath.hpp:464-474` | `@note e1 and e2 can't be both scalars.` |
| Accumulation type | `sum`, `core/xmath.hpp:1791-1804` (signature from the `XTENSOR_REDUCER_FUNCTION` macro) | `@param es evaluation strategy of the reducer`; `@tparam T ... You can pass big_promote_value_type_t<E> to avoid overflow in computation.` |
| Warning with a failing example | `unchecked`, `core/xfunction.hpp:642-661` | two `@warning` plus a `@code{.cpp}` block showing the undefined-behaviour call |
| Example, warning, return | `as_strided`, `core/xeval.hpp:120-149` | a `@code{.cpp}` block with six commented cases; `@warning This function should be used in a local context only. Returning the value returned by this function could lead to a dangling reference.` |
| Ownership parameter | `adapt(..., O ownership, ...)`, `containers/xadapt.hpp:141-153` (repeated at 170-184, 340-355) | `@param ownership indicates whether the adaptor takes ownership of the array. Possible values are ``no_ownership()`` or ``acquire_ownership()``` |
| Class | `xarray_container`, `containers/xarray.hpp:67-80`; `xtensor_container`, `containers/xtensor.hpp:68-81` | `@class` → `@brief` → description → one `@tparam` each (with defaults) → `@sa` |
| Class with usage rule | `xview`, `views/xview.hpp:342-355` | "xview is not meant to be used directly, but only with the \ref view helper functions." + `@sa view, range, all, newaxis, keep, drop` |
| Public alias | `xarray`, `core/xtensor_forward.hpp:57-82`; `xtensor`, 116-137 | `@typedef` → "Alias template on xarray_container with default parameters ..." → "This allows to write" (short form) "instead of the heavier syntax" (long form) → `@tparam` with defaults |
| Helper function | `view()`, `views/xview.hpp:~1802-1810` | "Users should not directly construct the slices but call helper functions instead." + "`view` accepts negative indices, in that case indexing is done in reverse order." |
| Member grouping in a class page | `xtensor.hpp:409` `@name Constructors`, `:554` `@name Extended copy semantic` with `//@{ ... //@}` | renders as titled member groups; member comments are written at the out-of-line definition (412-495), not at the declaration (110-116) |
| Enumerators | `layout_type`, `core/xlayout.hpp:22-33` | Qt-style `/*! ... */` one-liners: `dynamic = 0x00`, `any = 0xFF`, `row_major = 0x01`, `column_major = 0x02` |

### 4.3 Narrative page anatomy [O]

`view.rst` is representative. For each view kind: a definition; the helper to
use ("Objects of this type should not be instantiated directly, but though the
`xt::view` helper function", line 20); a code block with inline expected values
(`// => v1.shape() = { 2, 2, 2 }`); a capability or cost caveat with an
explicit counter-example (`// ILLEGAL:` at line 150; "this support has a cost and
the dynamic view is slower than the strided view, even when no keeping or
dropping of a slice is involved", line 244); and a repeated sentence that
teaches the implementation stack ("Like the strided view and the transposed
view, the reshape view is built upon the `xt::xstrided_view`", lines 191/215/237).
A recent constraint is stated as a plain rule with its limit: "The library does
not sort or check the order." (`view.rst:33-37`).

### 4.4 Narrative-reference hybrid [O]

`indices.rst:41-122` documents the access operators on one shared example array.
Each operator gets a `^^^^` heading whose text is the `:cpp:func:` link into the
API page, followed by a fixed micro-template:

```
*   Example: ``a.unchecked(1, 2) == 6``.
*   See also: :cpp:func:`xt::xcontainer::unchecked`.
<one paragraph: what it returns, how it differs from operator()>
<bullets: edge rules>
```

This lets a reader compare `operator()`, `at`, `unchecked`, `periodic`,
`in_bounds`, `operator[]` and `flat` side by side without leaving the page,
while each heading is a jump into the full signature.

### 4.5 What is absent [O]

- Examples inside function comments are rare (`@code` appears only in a few
  `@warning`s and in `as_strided`); there is no example gallery per function.
- No `@exception`/`@throws` documentation even though many functions throw
  (`transpose_error`, accumulator axis errors).
- The Doxyfile defines an `rst`/`endrst` alias for embedding RST in comments
  (`docs/Doxyfile:21-23`), but it is **used zero times** in the headers.
- None of the code in the `.rst` pages is compiled by the test suite (no test
  file references `docs/`), and no CI job builds the Sphinx site; stale code and
  typos survive (§7.4).
- Nothing in an API page points back to the narrative explanation.

---

## 5. Deviations from NumPy and how they are taught

xtensor's model differs from NumPy on: lazy evaluation; closure/lifetime
semantics; three container kinds and compile-time vs runtime layout/rank;
optional SIMD and other back ends; linear algebra living in a separate package.

### 5.1 Methods observed [O]

| # | Method | Where | Quoted wording (short) |
|--|--|--|--|
| a | One-sentence thesis, then its consequence | `expression.rst:20,49,61` | "is **not an array**"; "Values are only computed upon access or when the expression is assigned to a container"; "the computation ... will be done twice" |
| b | Explicit NumPy-similarity claim where it holds | `expression.rst:93`; `container.rst:82`; `numpy.rst:133` | "Broadcasting rules of *xtensor* are similar to those of NumPy and libdynd"; "the container that is the most similar to NumPy arrays"; "xtensor's `meshgrid` implementation corresponds to numpy's `'ij'` indexing order" |
| c | A dedicated differences page, scoped to behaviour | `numpy-differences.rst:14-18` | "xtensor and numpy are very different libraries in their internal semantics. While xtensor is a lazy expression system, numpy manipulates in-memory containers ... this page tracks the subtle differences of behavior" |
| d | Cheat sheet whose every section opens with a semantic sentence | `numpy.rst:106-108, 168-169, 322-324, 467-469` | "Lazy helper functions return tensor expressions. Return types don't hold any value and are evaluated upon access or assignment."; "Unlike numpy, no copy or temporary variables are created."; "Logical universal functions are truly lazy. `xt::where(condition, a, b)` does not evaluate `a` where `condition` is falsy"; "Reducers are lazy ..." |
| e | Pitfalls as failure → cause → fix, with the broken code in full | `pitfall.rst:39-110` | "may produce incorrect results or crash, especially in optimized builds"; "Element-wise lazy expressions ... are safe to leave as `auto`, but reducer results ... must be materialized" |
| f | Show the corrupt result, not just the rule | `adaptor.rst:98-113` | output comment: "prints e.g. 4.65504e-310 1 0 2 (data has been deleted and is now corrupted)" |
| g | Rule-of-thumb box above the long explanation | `closure-semantics.rst:141-147` | `.. note::` "The following rule of thumbs prevents dangling references ... returning `xt::eval(x + y / z)` ... Otherwise, the key is to *move* lvalues ..." |
| h | Design rationale by counter-example | `scalar.rst:33-70` | shows the alternative design, then why it "breaks consistency between scalars and 0-dimensional expressions" |
| i | Compile-time vs runtime taught as two uses of one enum | `container.rst:24-37` | "This enum can be used in two ways: - at compile time, as a template argument ... - at runtime if the previous template parameter was set to `dynamic`" |
| j | Evaluation strategy as an explicit API concept | `operator.rst:305-336` | `xt::evaluation_strategy::{immediate,lazy}`; "Note: for accumulators, only the `immediate` evaluation strategy is currently implemented." |
| k | Distribution formula + NumPy argument-order note + see-also | `random.rst:50-73` (`gamma`; `weibull` repeats the note at line 98) | `.. math::` PDF; `.. note::` "Different from NumPy, the first argument is the shape of the output array."; `.. seealso::` numpy, cppreference, MathWorld, Wikipedia |

### 5.2 What the differences page covers [O]

Six sections (`numpy-differences.rst`): 0-D arrays are not implicitly scalars
(and `cumsum(x, 0)` on 0-D throws, with the exception text shown, lines 30-45);
`meshgrid` = `'ij'` only; random functions re-draw on every access unless
assigned to a container (79-85); missing values as optionals vs masked arrays;
**strides**: "xtensor ... set the strides to `0` in dimensions of length `1`"
with the `xt::strides(a, xt::stride_type::bytes)` conversion tip (95-113); array
indices as `std::vector` of indices vs `ravel_multi_index` (115-118). NumPy
functions are cited with `:any:` intersphinx links.

### 5.3 Optional back end: `xtensor-blas` [O]

- The cheat sheet's "Linear algebra" section opens with prose: "Many functions
  found in the `numpy.linalg` module are implemented in xtensor-blas, a separate
  package ... Please note, however, that while we're trying to be as close to
  NumPy as possible, some features are not implemented yet. Most prominently that
  is broadcasting for all functions except for `xt::linalg::dot`."
  (`numpy.rst:775-782`).
- Every cell is namespaced `xt::linalg::...` and links to the separate
  xtensor-blas docs via intersphinx (`conf.py:49`).
- The only visual distinction of these tables is a pink row tint defined in
  page-local CSS `#linear-algebra ...` (`numpy.rst:66-80`). The tint carries no
  text and is lost in extraction.
- Capability is stated **once per package, in prose**, never per function.

### 5.4 Build-time options as the SIMD story [O]

`build-options.rst` sorts macros into three named groups: overridable defaults
(two of which carry "We *strongly* discourage using this macro, which is provided
for testing purpose", lines 30-37), debugging helpers, and "External
dependencies" (lines 44-56), each in the form "`XTENSOR_USE_XSIMD`: enables
SIMD acceleration in *xtensor*. This requires that you have xsimd installed on
your system." Portability is warned in one sentence: "this option prevents
building on a machine and distributing the resulting binary on another machine
with a different architecture" (119-120). Which functions actually benefit from
SIMD is not stated anywhere per function.

### 5.5 Drift in the transition material [O]

- Python 2 `print` statements in `numpy-differences.rst:63-64`.
- Every cheat-sheet table header reads "C++ 14 - xtensor" (e.g. `numpy.rst:93`)
  while the library requires C++20.
- Three `np.nancumprod` rows point at `xt::nancumsum` (`numpy.rst:554-557`);
  an xtensor-only `quantile` overload sits in a row with an empty NumPy cell
  (432-433).

[I] The teaching strategy is "state the model in one sentence, then show the
consequence as code, then collect the residual differences in one page". It
works because the model is small (lazy + closure). It is weak exactly where
RSTSR is strongest: per-function, per-backend capability and self-contained
reference entries.

---

## 6. Tables and context

### 6.1 Inventory [O]

33 tables in narrative pages (28 grid `.. table::`, 5 `list-table::`, 0
`csv-table`), plus the scan tables in `api/xmath.rst`. **31 of the 33 are on the
single cheat-sheet page `numpy.rst`**; the other two are the migration
list-tables in `installation.rst`. Every other narrative page (getting started,
expression, container, view, adaptor, pitfalls, ...) is prose and code only.
No table anywhere carries a `:caption:`, a number, or a machine-readable
companion file.

### 6.2 Table shapes [O]

| Shape | Where | Context given | Cell content |
|--|--|--|--|
| **Two-column NumPy↔xtensor equivalence** | `numpy.rst` (31 tables: 28 grid, 3 list-table) | 1-3 prose sentences before each table stating the execution semantics; header row repeated in every table: "Python 3 - NumPy \| C++ 14 - xtensor" | every cell is a live link: `:any:`np.linspace(...) <numpy.linspace>`` → numpy.org; `:cpp:func:`xt::linspace<double>(...) <xt::linspace>`` → Breathe page; optional args in `[...]`; several overloads in one cell with `` \|\| `` line blocks; `:widths: 50 50` |
| **Function → one-line meaning** | `api/xmath.rst:36-` and the per-category sub-pages | category heading; `:widths: 30 70` | `:cpp:func:`xt::operator+`` \| "addition"; acts as the human scan layer above the generated signature sub-pages linked by toctree |
| **Migration tables** | `installation.rst:126-197` | intro sentence; closing sentence deferring the rest to the changelog | `list-table` with `:header-rows: 1`: "Before 0.26 \| Since 0.26" (header paths); "xtensor release \| C++ standard \| Minimum xtl version" |
| **Dependency matrix** | `README.md:94-113` | none beyond the heading | `xtensor \| xtl \| xsimd (optional)`, one row per release |
| **Logical truth table as a code comment** | `core/xlayout.hpp:36-` | "Implementation of the following logical table:" | ASCII table of layout promotion |
| **Cheat-sheet-style tables in the reference** | `api/xreducer.rst:9-14` | heading "Available overload families" | bullet list, not a table, of the three `xt::reduce` forms |

### 6.3 What makes a row self-describing — and what does not [O]

- Self-describing: the header names both sides with language and version
  ("Python 3 - NumPy"), so an extracted row still says which library each cell
  belongs to; the `xt::linalg::` namespace says which package provides a
  function.
- Not self-describing: the pink tint for the optional package; the fact that a
  cell with an empty left side means "no NumPy equivalent"; which rows are lazy
  vs immediate (only the section preamble says); that "C++ 14" is stale.
- Hand-maintained tables have drifted (§5.5); nothing tests them.

---

## 7. Wording and language conventions

### 7.1 Written policy [O]

There is no documentation style guide and no `CONTRIBUTING.md` in the checkout.
The only written doc rule is the PR checklist line "API of new functions and
classes are documented." (`.github/PULL_REQUEST_TEMPLATE.md`). `releasing.rst`
is a release checklist. Everything below is de-facto convention.

### 7.2 API-comment conventions (observed) [O]

- `@brief` is a noun phrase with a full stop: "Absolute value function.",
  "Sum of elements over given axes.", "Remainder of the floating point division
  operation."
- `@param` is a lower-case article phrase naming the *kind*: "an \ref
  xexpression", "an \ref xexpression or a scalar", "the axes along which the sum
  is performed (optional)". Optionality is marked in words inside the
  description, not by bracket syntax.
- `@return` names the return by type, not by meaning: "an \ref xfunction", "an
  \ref xreducer".
- Hard constraints use `@note` ("can't be both scalars") or appear inside the
  `@param` text ("else the behavior is undefined", `xfunction.hpp:645-647`).
- Undefined behaviour and dangling references use `@warning`, with emphasis by
  capitals where needed: "This method is NOT compatible with broadcasting"
  (`xfunction.hpp:652`).
- `@tparam` is used on classes and on functions whose template parameter has a
  semantic (accumulation type), not on the ubiquitous `E` of math functions.
- A usage rule is attached to the type that needs it ("xview is not meant to be
  used directly, but only with the \ref view helper functions").

### 7.3 Narrative conventions (observed) [O]

- Second person and imperative, present tense: "you can use `xt::eval`", "Let's
  use `xt::xtensor` instead", "Note that ...". Code examples carry expected
  values as comments (`// => v1.shape() = { 2, 2, 2 }`, `// prints {{1.2, 1.2,
  1.2}, {1.2, 1.2, 1.2}}`).
- Performance claims are hedged: "quite the same assembly as the following
  loop" (`expression.rst:36`); "generally faster than using
  `xshared_expressions`" (`closure-semantics.rst:215-216`); "slow(ish)" (216).
- Limits are stated as plain facts about the library: "The library does not
  sort or check the order." (`view.rst:36`); "*xtensor* cannot detect such
  cases automatically and applies the 'temporary variable rule' by default."
  (`container.rst:181`).
- Admonitions are sparse: 14 `note`, 3 `warning`, 2 `tip`, 2 `seealso` across
  all narrative pages. `note` carries scope and rules of thumb; `warning`
  carries undefined behaviour and dangling references; `tip` carries printing
  and stride-conversion tricks; `seealso` carries distribution references.
- Cross-reference style: `\ref` inside Doxygen comments; `:cpp:func:` /
  `:cpp:type:` in RST; a method is shown with call syntax but linked to its
  class page via an explicit title, e.g.
  `:cpp:func:`reshape() <xt::xstrided_container::reshape>``.
- Every API page opens with `Defined in ``<header path>``` (59 pages).

### 7.4 Slippage that no process catches [O]

Typos ("substraction" `api/xmath.rst:46`, "contigous" `view.rst:168`, "hols"
`operator.rst:302`, "#inclde" `expression.rst:202`), a wrong include
(`#include <xtensor/xdynamic_view.hp`, `view.rst:250`), a stray brace
(`xt::dynamic_view(a, sv})`, `view.rst:259`), Python 2 `print`, and "C++ 14"
headers. None are caught because the Sphinx site is not built in CI and the code
is not compiled by tests.

---

## 8. AI-agent affordances

### 8.1 Present [O]

| Affordance | Evidence | Assessment |
|--|--|--|
| Doxygen **tag file** `share/xeus-cpp/tagfiles/xtensor.tag` — XML index of `xt::` symbols → doc URL + anchor | 1336 lines; 27 compounds, 306 members, 18 distinct HTML targets; base URL `https://xtensor.readthedocs.io/en/latest/`; config `etc/xeus-cpp/tags.d/xtensor.json` (`{"tagfile": "xtensor.tag", "url": ...}`); installed by CMake to `share/xeus-cpp` and `etc/xeus-cpp` (`CMakeLists.txt:15-23, 304-309`); changelog 0.27.1 "Add tagfiles to support fetching documentation with xeus-cpp-lite" (`changelog.rst:17-19`) | A concrete "let an LLM tool resolve a symbol to its page" artifact, built for the xeus-cpp Jupyter kernel. But it is a **committed static snapshot**, covers 18 of the 65 files under `api/`, labels every compound `kind="class"` (including `xt::any` and the layout enumerators), and pins `/en/latest/` rather than a version. |
| Intersphinx inventory `objects.inv` (42 KB) | live probe 200 | lets other Sphinx projects link into xtensor by symbol title |
| Stable anchors | Breathe emits Doxygen-style anchors (`_CPPv2N2xt...`); 42 RST labels; README deep links to `#migrating-from-xtensor-0-25-or-earlier` and `numpy.html` | usable for deep links, but anchor text is Doxygen-mangled C++ |
| JS search index, `genindex.html` | 500 KB / 122 KB | standard Sphinx |
| PR checklist gate for API docs | `.github/PULL_REQUEST_TEMPLATE.md` | soft, checkbox-only |
| Binder notebook | `notebooks/xtensor.ipynb`; `README.md:8` | interactive "try it", not agent-oriented |

### 8.2 Absent (verified 2026-12-16) [O]

`llms.txt`, `llms-full.txt`, `robots.txt` (404 on the live site); any
`AGENTS.md` / `CLAUDE.md` / editor-agent instruction file; a glossary; a
machine-readable NumPy-mapping (the cheat sheet exists only as RST grid
tables); per-function structured metadata (signature JSON/YAML, capability
flags); a function × back-end table; per-release doc builds; a CI build of the
Sphinx site. Page analytics (`_static/goatcounter.js`) is present but is not an
agent affordance.

[I] xtensor shows the cheapest useful agent affordance — a symbol→URL index
installed with the package — and also its failure mode: an ungenerated index
goes stale and partial. The lesson for RSTSR is to generate such an index, not
to hand-commit one.

---

## 9. Transferable design choices for RSTSR

RSTSR needs this section speaks to (from the read-only material listed in §10):

- **N1** docs.rs pages are read without the book → each full-tier docstring must
  be self-contained (policy §8, layer 2 of `api-doc-conventions`).
- **N2** RSTSR's non-NumPy model is the *inverse* of xtensor's: eager evaluation,
  but ownership types (`Tensor`/`TensorView`/`TensorMut`/`TensorCow`), a device
  generic parameter, dual default orders, tuple/trait overloading, panic vs `_f`.
- **N3** uneven device coverage (`DeviceFaer`, BLAS devices, CUDA/HIP) and
  optional feature crates (`linalg`, `sci`, `tblis`, `dlpack`).
- **N4** existing transition material: `for-numpy.mdx` (3-column difference
  table with device limits in footnotes, pinned at `rstsr_version: "0.3.5"`),
  `numpy-cheatsheet.mdx` (3-column `NumPy | RSTSR | Description`, hand-written
  MDX with code-span cells).
- **N5** two sites: Docusaurus book + docs.rs.
- **N6** tested examples: `listings/` anchors with real `// output:`, doctests.
- **N7** an agent-facing index is wanted but not yet designed.

### 9.1 Borrow

| # | xtensor pattern | RSTSR use |
|--|--|--|
| B1 | Concept-indexed reference landing pages with 1-3 framing sentences (`api/*_index.rst`) | Add a book page "API map" (creation / manipulation / indexing / reduction / linalg / device) and `//!` index pages on the corresponding rustdoc modules, each opening with one sentence on what the family shares (xtensor's `container_index.rst:10-12` is the model). Satisfies N1 (module floor) and gives agents an entry point (N7). |
| B2 | Scan table of `name → one-line meaning` grouped by category, above the full signatures (`api/xmath.rst`) | A per-family function index in the book whose rows link to docs.rs anchors; generate it (A2), do not hand-write it. Gives the human scan target the brief asks for, separate from the machine record. |
| B3 | Fixed per-function micro-template on a shared example array (`indices.rst`: Example / See also / description / edge rules) | One book page "Element access and bounds checking" comparing the access methods of `TensorAny` on one tensor, each heading linking to docs.rs. The same template fits a "panic vs `_f`" comparison page. |
| B4 | Scope note before a block of examples ("Except if mentioned otherwise, the methods described below are available for the three kinds of containers ...") | State once per book page which device and default order the examples assume, and that behaviour is the same elsewhere **only where true**; otherwise name the exceptions. Removes the per-device repetition the footnotes in `for-numpy.mdx` currently carry. |
| B5 | One-sentence model thesis + its immediate consequence at the top of the model page (`expression.rst:20,49,61`) | Open `fundamentals/02-structure_and_ownership.mdx` (or a new "Execution and ownership model" page) with: "Every operation returns a tensor or a view immediately; which one is decided by the argument types (`&TensorAny` → view, owned → owned), not by a flag." Then the consequence (no recomputation; lifetimes are checked by the borrow checker). This is how to teach a non-NumPy execution model without touching the API pages. |
| B6 | Failure → cause → fix with real output, including corrupt results (`pitfall.rst:73-110`, `adaptor.rst:98-113`) | RSTSR already has `compile_fail` + `text` fences and Ferris icons; add book blocks of the shape "rustc error (pasted) → why → fixed version", using the real `// output:` discipline for the error text. Target the ownership errors newcomers hit (returning a view of a local; mixing `TensorCow`). |
| B7 | Usage rule attached to the type itself ("xview is not meant to be used directly, but only with the `view` helper functions") | In the type-floor docs of `TensorView`, `TensorMut`, `TensorCow` and the API traits (`AsArrayAPI`, ...): "constructed through `rt::asarray` / `.view()` / `.view_mut()`; not constructed directly" where true. |
| B8 | Explicit migration tables "Before X \| Since X" and "release \| toolchain \| min dependency" (`installation.rst:126-197`) | A generated "Migrating between rstsr versions" book page. Today `for-numpy.mdx` and `warning.mdx` are pinned at `rstsr_version: "0.3.5"` while `doc-guide.mdx` says 0.7.9 — a version table would make that gap visible. |
| B9 | Optional-package section: prose caveat + namespaced names + cross-site links (`numpy.rst:775-782`) | Keep this for the `rstsr-tblis` / `rstsr-dlpack` / `linalg` sections of the cheat sheet, but move the capability statement into a text column (A3). |
| B10 | Tag-file idea: symbol → doc URL, installed with the package | Publish a generated `api-index.json` next to the book (A4). |
| B11 | PR checklist item "API of new functions and classes are documented." | Add one checklist line to the RSTSR PR template: "docstring follows `api-doc-conventions` (tier, Overload List, API accordance, device note)". Cheap, and the only doc gate xtensor has. |

### 9.2 Adapt

| # | xtensor pattern | Why it must change for RSTSR | RSTSR shape |
|--|--|--|--|
| A1 | Cheat-sheet cells are live cross-references on **both** sides | RSTSR's cheat sheet cells are code spans with no links; a reader cannot jump to numpy.org or to docs.rs | Keep the 3-column `NumPy \| RSTSR \| Description` (xtensor has no Description column — it is what makes a RSTSR row self-describing); make NumPy cells links to the pinned NumPy reference and RSTSR cells links to **version-pinned docs.rs** anchors. |
| A2 | Scan tables and cheat sheets are hand-maintained | xtensor's drifted (`nancumprod` → `nancumsum`, "C++ 14", Python 2) | Single source: the `rstsr::cheatsheet` module plus the parity script (skill `api-cheatsheet-conventions`). Render the book page and the scan table (B2) from it; a CI test asserts every RSTSR symbol resolves (rustdoc link check) and every NumPy name exists in the pinned NumPy inventory. |
| A3 | Optional back end is marked by a CSS tint and one prose caveat per package | A tint does not survive text extraction; RSTSR's devices differ **per function and per argument**, not per package | (i) In the cheat sheet, a `Devices` text column (or a `Device:` lead-in in the Description cell) naming the implementing devices and the differing argument, e.g. "`eigh((&a, &b))`: BLAS devices only". (ii) In each affected full-tier docstring, a `# Device support` section (MUST when uneven) that states devices and differences in plain language — self-contained for docs.rs (N1). (iii) A generated book page "Function × device" (the reverse index the brief asks for) from a capability manifest. Stable prose (what the function computes) stays separate from the volatile capability line, so the latter can be regenerated alone. |
| A4 | Tag file is a committed static snapshot with 18 pages covered and `/latest/` URLs | Ungenerated indexes go stale; `/latest/` breaks reproducibility | Generate in CI from rustdoc JSON (or a build script over the cheat-sheet/API-spec data) and publish `/api-index.json` with a small schema: `{symbol, kind, crate, docs_url (version-pinned), numpy, array_api, devices[], features[]}`. Version-pin URLs (`/rstsr/<version>/...`), and regenerate per release. |
| A5 | Narrative → API links only (586 one-way) | A docs.rs reader must not hit a dead end (policy §8 forbids repo-local paths) | Add to each full-tier `# See also` a `## In the book` line with the public book URL of the explaining page; book → docs.rs links are version-pinned deep links. One canonical home per fact, two doors. |
| A6 | Developer zone with an explicit prerequisites sentence | RSTSR `book/dev/` pages vary in assumed context | Open each dev page with "Prerequisites: ..." naming the concepts (as `developer/xtensor_internals.rst:10-13`); keep internals out of `docs/`. |
| A7 | Distribution entry = formula + "Different from NumPy, the first argument is ..." + see-also | RSTSR has KaTeX wired in rustdoc | For special functions with a NumPy namesake whose argument order or semantics differ, put the formula (KaTeX) and the accordance note in the same docstring rather than in two places. |

### 9.3 Do not copy

| # | xtensor choice | Reason |
|--|--|--|
| D1 | Lifetime/ownership model (`closure-semantics`) and the NumPy differences page filed under MISCELLANEOUS, after the developer zone | Ownership is the first thing a NumPy user trips over in Rust; it belongs on the first-hour path (`fundamentals/02` is right) and must be linked from the docstrings that depend on it. |
| D2 | Minimal function entries (no example, no NumPy counterpart, no panics, no since-version) | RSTSR's full-tier 13-section docstring is the asset that makes docs.rs self-contained; do not trade it for a bare signature list. The xtensor entry is what a *minimal tier* may look like. |
| D3 | Colour-only semantics, hand-maintained mapping tables, duplicated option lists, a page in two toctrees, stale version labels in headers | All observed to drift; replace with generation and one home per fact. |
| D4 | Unverified documentation code (nothing compiles the `.rst` examples; no CI build of the site) | Conflicts with the `listings/` + doctest + real-output rule; keep RSTSR's rule and its zero-warning build. |
| D5 | Static tag files with partial coverage; `/latest/` URLs; no per-release docs; a `stable` build two versions stale | Generate and version-pin (A4); if RSTSR ever publishes a "stable" doc, build it from the released tag. |
| D6 | Prose-only, package-level capability caveats ("some features are not implemented yet") | Insufficient for per-device, per-argument differences (A3). |
| D7 | Column headers that embed a language version ("C++ 14 - xtensor") in every table | Versions drift; pin the NumPy version once at the top of the page and keep headers version-neutral. |
| D8 | Two published API outputs (Doxygen HTML on GitHub Pages, Sphinx on RTD) with different content and different audiences | One canonical reference (docs.rs) and one canonical book; everything else links to them. |
| D9 | A page listing build options twice with two spellings of the same switch | Cargo features belong on one page (user) with the dev-only switches on the dev page, each listed once. |

### 9.4 Direct answers to the two questions in the task

- **Teaching a non-NumPy execution/ownership model without burying the API
  reference:** do what xtensor does on the guide side (B5: one-sentence thesis +
  consequence; B6: failure → cause → fix) and what it does not do on the
  reference side (A5: each docstring states the ownership outcome of *that*
  call — view or owned, when data is cloned — which RSTSR's `# Returns` already
  requires; plus a `# Device support` line). The cheat sheet then carries the
  NumPy→RSTSR mapping with a Description column (A1) and a text device marker
  (A3), generated from one source (A2).
- **Organising optional back-end features:** one page per group with the
  xtensor sentence shape ("`<feature>`: enables X. Requires Y. Portability
  note.") for *build-time* switches (Borrow from `build-options.rst:44-56`),
  but per-function capability in text inside the docstring and the cheat sheet
  (A3), never as colour.
- **Keeping docs.rs pages self-contained:** keep the current policy; xtensor
  is the counter-example (D2). Add the `## In the book` link (A5) so the book
  can hold the long explanation while the docstring holds the complete fact.

---

## 10. Evidence and citations

All paths are relative to `~/Git-Others/xtensor` at commit
`eb899eab6b11cffb8bd3fd1efa4873ec3b4137c3` (xtensor 0.27.2, 2026-11-11).

**Build and layout**

- `readthedocs.yml`; `docs/Makefile` (targets `html`, `xml`, ...);
  `docs/Doxyfile:1-23` (`INPUT = ../include`, `GENERATE_XML = YES`,
  `EXCLUDE_SYMBOLS = detail`, `SOURCE_BROWSER = YES`, ALIASES `rst`/`endrst`);
  `docs/source/conf.py:7-23, 45-51` (Breathe project `xtensor` → `../xml`,
  `sphinx_rtd_theme`, intersphinx to numpy/scipy/xtensor-blas/xtl);
  `docs/rtd_environment.yml`; `docs/ghp_environment.yml`.
- `.github/workflows/gh-pages.yml` (runs `doxygen`, deploys `docs/html`);
  `.github/PULL_REQUEST_TEMPLATE.md`.
- `include/xtensor/core/xtensor_config.hpp:13-15` (version).
- `README.md:6-8` (badges), `:22-37` (intro, C++ standard per line),
  `:86-90` (Documentation section), `:94-113` (dependency table),
  `:115-124` (Usage + header migration link), `:205-209` (cheat-sheet link).

**Navigation and pages**

- `docs/source/index.rst:10-35` (intro), `:47-119` (six toctrees).
- `docs/source/api/expression_index.rst:7-20`; `container_index.rst:7-35`;
  `iterator_index.rst:7-16`; `function_index.rst:7-22`; `io_index.rst:7-15`;
  `shape.rst:1-8`.
- `docs/source/api/xarray.rst`; `xtensor.rst`; `xview.rst`; `xbuilder.rst`;
  `xreducer.rst:9-14`; `xeval.rst`; `xadapt.rst`; `basic_functions.rst:7-15`;
  `operators.rst`; `reducing_functions.rst`; `xmath.rst:7-60` (CSS, scan table).
- `docs/source/getting_started.rst:13-249` (four examples; notes at 96-117).
- `docs/source/expression.rst:7-11, 20-21, 29-44, 46-69, 71-86, 88-122, 124-156`.
- `docs/source/container.rst:10-74` (memory model, layout enum, three kinds),
  `:76-119`, `:153-167`, `:169-219`.
- `docs/source/view.rst:10-37, 125-160, 184-191, 239-259`.
- `docs/source/adaptor.rst:13-42, 44-146, 178-232`.
- `docs/source/external-structures.rst:13-44, 99-121, 133-149, 151-200,
  202-237, 239-257, 259-512`.
- `docs/source/operator.rst:305-336, 338-366`.
- `docs/source/indices.rst:41-122`.
- `docs/source/random.rst:12-73`.
- `docs/source/scalar.rst:33-70`.
- `docs/source/rank.rst:10-62`.
- `docs/source/numpy.rst:14-81` (CSS incl. `#linear-algebra` 66-80), `:83-101`,
  `:103-133`, `:165-183`, `:319-355`, `:399-435`, `:516-569`, `:775-782`,
  `:785-878`.
- `docs/source/numpy-differences.rst:14-118`.
- `docs/source/closure-semantics.rst:12-35, 37-70, 126-147, 149-181, 184-257`.
- `docs/source/pitfall.rst:10-37, 39-110, 112-154`.
- `docs/source/build-options.rst:15-56, 73-120`; `dev-build-options.rst:7-82,
  84-92`; `compilers.rst:7-21`.
- `docs/source/installation.rst:106-197`; `changelog.rst:7-21`.
- `docs/source/quickref/basic.rst:7-60`.
- `docs/source/developer/xtensor_internals.rst:7-21`.
- `docs/source/related.rst:309-318` (xtensor-blas description).

**C++ doc comments**

- `include/xtensor/core/xmath.hpp:431-442` (`@defgroup`, `abs`), `:464-474`
  (`fmod`), `:498-509` (`fma`), `:1791-1804` (`sum`), `:2447`.
- `include/xtensor/core/xfunction.hpp:642-661` (`unchecked`).
- `include/xtensor/core/xeval.hpp:21, 120-149` (`as_strided`).
- `include/xtensor/containers/xadapt.hpp:141-153, 170-184, 340-355`.
- `include/xtensor/containers/xarray.hpp:67-80`;
  `containers/xtensor.hpp:68-81, 409-411, 412-495, 554`.
- `include/xtensor/views/xview.hpp:342-355`, `:~1802-1810`.
- `include/xtensor/core/xtensor_forward.hpp:57-82, 91-111, 116-137, 161-182,
  184-200`.
- `include/xtensor/core/xlayout.hpp:22-33`.

**Agent affordances**

- `share/xeus-cpp/tagfiles/xtensor.tag`; `etc/xeus-cpp/tags.d/xtensor.json`;
  `CMakeLists.txt:15-23, 304-309`; `docs/source/changelog.rst:17-19`;
  `docs/source/_static/goatcounter.js`; `notebooks/xtensor.ipynb`.

**Web (accessed 2026-12-16)**

- <https://xtensor.readthedocs.io/en/latest/> — 200; nav captions; "requires a
  C++ compiler supporting C++20".
- <https://xtensor.readthedocs.io/en/stable/> and
  <https://xtensor.readthedocs.io/en/stable/installation.html> — 200; C++14
  era; no migration section.
- <https://xtensor.readthedocs.io/en/latest/api/basic_functions.html> — rendered
  `abs` entry (quoted in §4.1).
- <https://xtensor.readthedocs.io/en/latest/llms.txt>,
  `.../llms-full.txt`, `.../robots.txt` — 404.
- <https://xtensor.readthedocs.io/en/latest/objects.inv> — 200 (42 115 B);
  `.../searchindex.js` — 200 (500 999 B); `.../genindex.html` — 200.
- <https://xtensor.readthedocs.io/en/0.27.0/> (and `0.26.0`, `0.25.0`,
  `0.24.6`, `master`) — 404.

**RSTSR material read (read-only, for §9)**

- `~/rstsr_pack/rstsr/book/dev/doc-guide.mdx` (commit `ee3caaab`).
- `~/rstsr_pack/rstsr/rstsr-agents/skills/api-doc-conventions/SKILL.md`.
- `~/rstsr_pack/rstsr/book/docs/for-numpy.mdx`, `warning.mdx`,
  `numpy-cheatsheet.mdx` (lines 12-110), `order-issue.mdx` (headings),
  `why-rstsr.mdx` (headings), `fundamentals/*.mdx` (headings).

**Scratch**

- `scratch/xtensor-docs/probe-log.md` — probe table and grep counts.
- `scratch/xtensor-docs/index_latest.html`,
  `scratch/xtensor-docs/basic_functions.html` — fetched pages.

**Not verified**

- I did not build the Sphinx site locally (no breathe/doxygen environment was
  installed for this task); claims about rendering rely on the live `latest`
  site and on reading the RST/conf.
- The Doxygen HTML on GitHub Pages was not inspected beyond confirming the
  workflow that produces it.

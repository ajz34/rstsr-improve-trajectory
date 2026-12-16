# CuPy — documentation harness research findings

Agent: `cupy-docs`. Date: 2026-12-16. Scope: CuPy only (NumPy/SciPy appear solely as
the reference point CuPy documents against). Counts were produced with `grep`/`ast`
over the local checkout; raw numbers are in `scratch/cupy-docs/evidence-counts.md`.

Labels: **Observation** = seen in the source or on the live site; **Interpretation** =
my reading of it; **Recommendation** = section 9 only.

---

## 1. Snapshot

| Item | Value |
|--|--|
| Library version | `cupy._version.__version__ == '14.3.0.dev0'` (`cupy/_version.py`) |
| Local path | `~/Git-Others/cupy` |
| Commit | `8f7a35d1613d06cc1d885b92a80750d9bc817805` (2026-10-19, "Merge pull request #10392 from seberg/numpy-nightly"); `git describe` → `v14.0.0rc1-1760-g8f7a35d16` |
| Live stable docs | CuPy **14.2.0** at <https://docs.cupy.dev/en/stable/> (fetched 2026-12-16). The checkout is main ~3 weeks past the 14.2.0 tag; the live sidebar matches `docs/source/index.rst` toctree for toctree. |
| Official URLs | latest <https://docs.cupy.dev/en/latest/>, stable <https://docs.cupy.dev/en/stable/>, tagged `/en/vX.Y.Z/`; PR previews as RTD "external" versions named by PR number (`.github/workflows/docs.yml:137-146`) |
| Doc build | Sphinx 5.3.0, `pydata_sphinx_theme` 0.11.0, `sphinx-copybutton` 0.5.1 (`docs/requirements.txt`); RST only (`conf.py:85`). Extensions: autodoc, autosummary, doctest, extlinks, intersphinx, mathjax, napoleon, linkcode, optional spelling (`conf.py:58-76`) |
| Generated vs source of truth | API pages are **generated from docstrings** in `cupy/` and `cupyx/` (`.py` and Cython `.pyx`) via `autosummary_generate = True` (`conf.py:365`); narrative pages are hand-written RST under `docs/source/`; the NumPy/SciPy **Comparison Table is generated at build time** by importing the installed module (`docs/source/_comparison_generator.py`, called from `conf.py:42-43`) |
| Gates | HTML build `-W --keep-going` (warnings are errors) in CI (`.github/workflows/docs.yml:262`); doctests via `SPHINXOPTS=-W make doctest` in the `cuda-example` CI job (`.pfnci/linux/tests/actions/example.sh:56`), accelerators off, minimum supported Python (`.pfnci/matrix.yaml:553-573`) |
| Deliberately undocumented | `cupy_backends` (raw CUDA/HIP library bindings): `conf.py:403` "cupy_backends is excluded as it is undocumented" |

Method limits: CuPy is not importable on this machine (`ModuleNotFoundError`), so the
generated comparison table was reproduced by running the generator's
`_generate_comparison_rst` against a stub module to capture its **shape**, not its
content. Everything else was read from source; two live checks (stable index; 404s for
`llms.txt` and `robots.txt`).

---

## 2. Information architecture

### 2.1 Top-level navigation (`docs/source/index.rst`)

Three toctrees: main (Overview, Installation, User Guide, API Reference; `:maxdepth: 2`),
caption "Development" (Contribution Guide), caption "Misc Notes" (Upgrade Guide, License).
The API Reference index also exposes `genindex` and `modindex` (`reference/index.rst:7-8`).

| Block | Size | Nature | Role |
|--|--|--|--|
| Overview | 1 page | hand-written | positioning ("NumPy/SciPy-compatible array library", "drop-in replacement"), inventory of coverage, one paragraph on ROCm, "Project Goal" |
| Installation | 525 lines | hand-written | requirements, pip/conda/source, Docker, FAQ, "Using CuPy on AMD GPU (experimental)" with **Limitations** |
| User Guide | 9 pages | hand-written, doctested | basic, kernel, cuda_api, fft, memory, performance, interoperability, **difference**, **compatibility** (in that toctree order) |
| API Reference | 54 pages | `autosummary` lists over docstrings; 8 carry notes | ndarray, ufunc, Routines (NumPy, 19 pages), Routines (SciPy, 14 pages), CuPy-specific (`cupyx`), Low-level CUDA, Custom kernels, Distributed, Environment variables, Comparison Table, Array API |
| Upgrade Guide | 891 lines | hand-written | per-major-version changes v2→v14 + **Compatibility Matrix** (rows v4–v15) |
| Contribution Guide | 462 lines | hand-written | contains the only documentation-writing rules (`contribution.rst:245-257`) |

**Observations**
- No tutorial/how-to/reference/explanation taxonomy. "User Guide" mixes tutorial
  (basic), how-to (kernel, memory, performance, interoperability), reference-like (fft)
  and explanation (difference, compatibility); order is by escalating conceptual load,
  with the two explanation pages last.
- Naming rule (`reference/index.rst:12-18`): "For NumPy/SciPy-compatible APIs ...
  omit the module name prefix in the API list, following the convention in
  NumPy/SciPy documentation. For CuPy-specific APIs, use fully-qualified names." The
  `cupyx` namespace is itself the marker for "not in NumPy" (`reference/ext.rst:1-4`).
- 34 of 54 reference pages carry a `.. Hint::` box linking the upstream NumPy/SciPy
  page (usually the first element after the title, e.g. `reference/scipy_linalg.rst:5`).
  The reference presents itself as a *companion* to the NumPy/SciPy reference.
- Reference pages for NumPy routines do **not** separate "CuPy-specific" entries, except
  `reference/fft.rst:59`, `reference/random.rst:120` ("Use the following CuPy-specific
  APIs instead") and `reference/testing.rst:23` ("CuPy-specific APIs"), which do.

### 2.2 Reference page anatomy

Typical routines page: title with module → Hint (upstream link) → optional
`.. seealso::` to a user-guide page → optional notes → category headings mirroring
NumPy's → `.. autosummary:: :toctree: generated/`. Source-only comments keep names out
of the page while staying visible in RST (`reference/linalg.rst:18-30`), and
`name (Array API compatible location)` annotates re-exports.

Class pages use a custom template (`docs/source/_templates/autosummary/class.rst`):
class docstring → rubric "Methods" (dunders `__call__`, `__enter__`, `__exit__`,
`__getitem__`, `__setitem__`, `__len__`, `__next__`, `__iter__`, `__copy__` first; then
ordinary methods except `__init__`; then comparison dunders) → rubric "Attributes".
Order inside each group is alphabetical, not semantic.

Orphan pages `reference/_deprecated.rst` and `reference/_private.rst` (`:orphan:`)
still generate pages for deprecated or private-but-returned objects that are removed
from the table of contents, so old URLs and `help()` text keep working.

Generated stubs live at `reference/generated/<dotted.name>.html` (not committed),
giving every object a path that is stable across versions by construction.

### 2.3 Where device, platform and backend availability is documented

CuPy has three distinct difference axes. **Interpretation of the vocabulary used:**
- **host vs device** (CPU/GPU): where data lives and what runs where;
- **CUDA vs HIP**: the vendor *platform* (NVIDIA CUDA or AMD ROCm/HIP) — CuPy keeps the
  `cupy.cuda` namespace and most "CUDA" wording on both;
- **library backend**: the vendor library that implements an operation (cuBLAS,
  cuSOLVER, cuSPARSE, cuFFT; optional cuTENSOR, NCCL, cuSPARSELt, cuVS, pylibcugraph;
  accelerators CUB / `cuda.compute`), and its version.

These are documented through different layers with very different precision:

| # | Layer | Example location | What is stated | Axis | Granularity |
|--|--|--|--|--|--|
| L1 | Docstring summary | `cupy/_creation/from_data.py:11` "Creates an array on the current device." | where the result lives | host vs device | per function, when it matters |
| L2 | Docstring — extra parameter | `from_data.py:35` `blocking`; `cupy/_core/core.pyx:2106-2118` `ndarray.get(stream, order, out, blocking)` | stream-order hazard and who is responsible | host vs device (async) | per parameter |
| L3 | Docstring — `.. note::` on algorithm path | `cupy/linalg/_decomposition.py:492-496` (svd): "On CUDA, when `a.ndim > 2` and the matrix dimensions <= 32, a fast code path based on Jacobian method (`gesvdj`) is taken... On ROCm, there is no such a fast code path" | algorithm choice per platform | CUDA vs HIP | per function — **3 docstrings library-wide** (svd; `Stream.begin_capture`/`end_capture`, `cupy/cuda/stream.pyx:384,413`) |
| L4 | Docstring — `.. warning::` on validation | `cupy/linalg/_eigenvalue.py:247-252` (eigh, svd, ...): cuSOLVER "may yield invalid results if input conditions are not met"; opt-in check via `cupyx.errstate` | backend does not validate; check costs a sync | library backend | per function family (linalg) |
| L5 | Docstring — unimplemented argument | `cupy/_binary/packing.py:42,46` "currently does not support the `axis` option" / "Not supported yet." | partial support | vs NumPy | per function |
| L6 | Module reference page — differences list | `reference/random.rst:6-12`; `reference/scipy_sparse.rst:25-37` | bullet list of deviations at the top of the page | vs NumPy/SciPy | per module |
| L7 | Module reference page — backend/platform note | `reference/scipy_spatial.rst:8-14`: "uses the `cuVS` library as a backend. You need to install..." + "Currently, the `spatial` module is not supported on AMD ROCm platforms." | backend dependency; platform absence | CUDA vs HIP; optional library | per module (3 ROCm notes: spatial, distance, csgraph; 8 pages with notes) |
| L8 | Module reference page — known limitations | `reference/scipy_sparse.rst:62-78`: "`spsolve` — the underlying `cusolverSp<t>csrlsvqr` routine has no int64 overload"; "`spsolve_triangular` on CUDA builds older than 12.0 ... On CUDA 12.0+ it uses `cusparseSpSM` (Generic API), which supports int64" | routine-level cause + version threshold + index width | library backend × version × dtype | per operation |
| L9 | Module reference page — method availability | `reference/ufunc.rst:27-35`: "These methods are only available for selected ufuncs." + per-method list | which objects support a method | library capability | per method |
| L10 | User guide — concept pages | `user_guide/basic.rst:57-119` (current device, current stream), `memory.rst`, `performance.rst:186-216` (which ops CUB/cuTENSOR/`cuda.compute` accelerate; "the CUB reduction only supports reduction over contiguous axes") | execution model; accelerators | host vs device; backends | per concept |
| L11 | Install page — platform section | `install.rst:420-525`: ROCm requirements, env vars, **Limitations** in three tiers (below) | what is absent on AMD | CUDA vs HIP | per module/feature |
| L12 | Install page — optional libraries | `install.rst:48-61`: "Part of the CUDA features in CuPy will be activated only when the corresponding libraries are installed." cuTENSOR, NCCL, cuSPARSELt each with a version range and one-line role | feature unlock per library | library backend | per library |
| L13 | Environment reference | `reference/environment.rst:92-97`: `CUPY_ACCELERATORS` default `"cub"` — "(In ROCm HIP environment, the default value is `""`. i.e., no accelerators are used.)" | default differs by platform | CUDA vs HIP; accelerators | per variable |
| L14 | Upgrade guide — Compatibility Matrix | `upgrade.rst:725-891`: rows v4–v15 × columns CC, CUDA, ROCm, cuTENSOR, NCCL, cuDNN, Python, NumPy, SciPy, Baseline API Spec., Docs | supported environment per major version | environment | per major version |
| L15 | Code only | `cupyx/cusparse.py:189-316`: `check_availability(name)` over `_available_cusparse_version` / `_available_hipsparse_version` tables `(version_added, version_removed[, per-OS])` | runtime capability query | CUDA vs HIP per library version | per routine — **not in docs** |

**Precision assessment (interpretation)**

- **host vs device — precise and consistent.** Fixed vocabulary "host" / "device" /
  "current device" / "current stream"; summary lines name the location where NumPy
  would not; CuPy-only parameters carry a one-sentence ordering contract; the
  device-agnostic idiom `xp = cp.get_array_module(x)` is taught in Basics
  (`user_guide/basic.rst:177-222`) and repeated in the reference
  (`reference/ndarray.rst:40-51`). This axis gets a dedicated page, a generated table,
  and a `.. seealso::` in 41% of public docstrings.
- **CUDA vs HIP — imprecise and centralised.** The platform is framed as
  "experimental support" whose systematic statement is the install page. Code namespace
  is `cupy.cuda` on both platforms and docstrings say "CUDA stream" / "CUDA device"
  regardless. `overview.rst:60` explains the model in one sentence ("Under AMD ROCm
  environment, CuPy automatically translates all CUDA API calls to ROCm HIP (hipBLAS,
  hipFFT, hipSPARSE, hipRAND, hipCUB, hipThrust, RCCL, etc.)"). Exactly 1 `.py`
  function docstring (`svd`) and 2 `.pyx` method docstrings name HIP/ROCm; the other
  95 HIP/ROCm mentions in `cupy/`+`cupyx/` are code comments or runtime error strings
  (e.g. `"geev is not implemented for HIP"`, `cupy/linalg/_eigenvalue.py:134`;
  `"cooperative group is not supported on HIP"`, `cupyx/jit/cg.py:303`). A reader of a
  single API page cannot tell whether a function works on AMD. Drift is visible:
  `install.rst:507` lists `cupy.linalg.eigh` under "not yet supported" on ROCm while the
  implementation routes `ndim > 2 or runtime.is_hip` to `cupyx.cusolver.syevj`
  (`cupy/linalg/_eigenvalue.py:267-269`) and the docstring carries no platform note.
  (I could not verify on ROCm hardware which statement is current; the point is that a
  hand-maintained platform list with no per-function echo has no drift check.)
- **library backend — most precise where written, but sparse.** Best example
  `reference/scipy_sparse.rst`: it separates *format* gaps, *dtype* gaps tied to the
  backend ("matching what cuSPARSE supports. SciPy additionally supports the integer
  dtypes", `:33-35`), and *operation* gaps naming the routine and the CUDA version
  (`:62-78`). Optional libraries are tied to features twice (L7, L12). `performance.rst`
  states which operations each accelerator covers and its restriction. But the
  authoritative per-routine version table (L15) is not exported, and `cupyx.cusparse` /
  `cupyx.cusolver` are absent from the reference (the upgrade guide calls them
  "undocumented API, deprecated in CuPy v12", `upgrade.rst:85-87`).

**Three-tier limitation vocabulary** (`install.rst:492-525`) — the single most
transferable pattern:
1. "not available due to the limitation of ROCm or because that they are specific to
   CUDA" — *permanent*: cuTENSOR, ~32-bit-size arrays, FP16 atomic add, multi-GPU FFT
   and callbacks, some RNG algorithms, Jitify / dynamic parallelism.
2. "not yet supported" — *planned*: sparse, `eigh`, polynomial roots, splines ("as they
   depend on sparse matrices" — the dependency chain is given).
3. "may not work in edge cases (e.g., some combinations of dtype)" — *known bugs under
   investigation*, each with an issue/PR link.

### 2.4 Build, versioning, search, source links

- Versions: `latest` (main), `stable` (promoted to the highest final `vX.Y.Z` tag),
  `vX.Y.Z`, PR previews — `.github/workflows/docs.yml:120-203`. No `.readthedocs.yaml`;
  HTML is built in GitHub Actions and uploaded with the `readthedocs-upload` CLI.
- `conf.py:27-36` pins `extlinks` (`:blob:`, `:tree:`) to the documented tag;
  `linkcode_resolve` (`conf.py:427-490`) adds `[source]` links with `#L<line>` anchors
  for anything defined in `cupy`/`cupyx`.
- Search: pydata theme default (live page shows a "Ctrl+K" entry); `genindex`,
  `modindex`. No search configuration in `conf.py`.
- `autodoc_typehints = 'description'` (`conf.py:495-496`) moves annotations into the
  parameter text to shorten signatures.
- `suppress_warnings = ['ref.python']` (`conf.py:145`): duplicate/unresolved Python
  cross-references do not fail `-W`. Consequence: `:func:`cupyx.errstate`` is referenced
  from 22 docstrings, never documented anywhere in `docs/source/`, and its own
  docstring is `TODO(hvy): Write docs.` (`cupyx/_ufunc_config.py:58,72,100`).
- `html_show_sourcelink = False`.

---

## 3. Audience path and conceptual load

**Stated audience**: Python users who know NumPy and want GPU acceleration "without the
in-depth knowledge of underlying GPU technologies" (`overview.rst:62-65`). NumPy is a
prerequisite: "We, therefore, recommend you familiarize yourself with the NumPy
documentation" (`user_guide/basic.rst:53-54`); "For the basic concept of `ndarray`s,
please refer to the NumPy documentation" (`reference/ndarray.rst:8`).

**First-hour path (reconstructed)**
1. **README** (`README.md:16-36`): one doctest (`cp.arange(6).reshape(2, 3).astype('f')`,
   `x.sum(axis=1)`), "acts as a drop-in replacement" (linked to the Comparison Table),
   an install table (CUDA 12.x / 13.x / ROCm 7.0 *experimental*), one sentence on
   "low-level CUDA features". Links: Install, Tutorial (= Basics), Examples (GitHub
   `examples/`, executed in CI by `example.sh`), Documentation, API Reference.
2. **Installation**: pick platform and package. The AMD section and its Limitations come
   *after* Docker and the FAQ (lines 420-525 of 525).
3. **Overview**: inventory of what is NumPy/SciPy-compatible and which CUDA libraries
   back it; what is CuPy-specific (four kernel kinds, distributed, stream/event, memory
   pool, profiler, host-API bindings); interop protocols.
4. **User Guide → Basics** (≈200 lines): `cp` convention; `cupy.ndarray` "allocated on
   the *current device*"; NumPy/CuPy side-by-side `linalg.norm`; **Current Device**
   (`with cp.cuda.Device(1)`, P2P note, `x.device`); **Current Stream** (per thread, per
   device; null stream); **Data Transfer** (`asarray`/`asnumpy`/`.get()`, no-copy rule);
   pointer to Memory; **How to write CPU/GPU agnostic code** (`xp = cp.get_array_module(x)`;
   a doctest showing `x_gpu + y_cpu` raising `TypeError`).
5. From there the reader is expected to use the API reference through NumPy knowledge.

**Deferred to advanced**: user-defined kernels (ElementwiseKernel, ReductionKernel,
RawKernel/RawModule, `cupy.fuse`, `cupyx.jit.rawkernel`), streams/events, FFT plans and
callbacks, memory-pool internals, performance, interop — one page each. The two pages
that explain *how CuPy differs from NumPy* and *what stability is promised* are last in
the user-guide toctree.

**Concept sequencing**: each GPU concept is introduced as an answer to a NumPy
expectation, in four beats — one-sentence definition, doctest, `.. note::` on the
failure mode (P2P topology, pool not freeing), pointer to the API page.

**Conceptual-load issues (observation)**
- The Differences page has **no inbound link** from any other user-guide page (only the
  toctree); the Comparison Table likewise (toctree + README link). Both are reachable
  only through the sidebar.
- Three "Under construction." sections shipped in `performance.rst:227,233,239`; one in
  `cuda_api.rst:91`.
- Pages mix doctested `>>>` blocks, untested `.. code:: python`, and `.. code-block::
  py` with hand-written `# =>` outputs; only the first kind is gated.

---

## 4. Docstring / page anatomy

### 4.1 Representative example — `cupy.array` (`cupy/_creation/from_data.py:9-52`)

```
"""Creates an array on the current device.

This function currently does not support the ``subok`` option.

Args:
    obj: :class:`cupy.ndarray` object or any other object that can be
        passed to :func:`numpy.array`.
    dtype: Data type specifier.
    copy (bool, optional): If ``True`` (default), ``obj`` is always copied. ...
    order ({'C', 'F', 'A', 'K'}): Row-major (C-style) or column-major ...
    subok (bool): ...
    ndmin (int): ...
    blocking (bool): Default is ``False``, meaning if a H2D copy is needed
        it would run asynchronously on the current stream, and users are
        responsible for ensuring the stream order. For example, writing to
        the source ``obj`` without proper ordering while copying would
        result in a race condition. If set to ``True``, the copy is
        synchronous (with respect to the host).

Returns:
    cupy.ndarray: An array on the current device.

.. note::
   This method currently does not support ``subok`` argument.

.. note::
   If ``obj`` is an `numpy.ndarray` instance that contains big-endian data,
   this function automatically swaps its byte order to little-endian,
   which is the NVIDIA and AMD GPU architecture's native use.

.. seealso:: :func:`numpy.array`
"""
```

Section order: summary (third person, names the device) → optional sentence on an
unsupported option → `Args:` (Google style `name (type): text`, defaults in
parentheses, sets written `{'C', 'F', ...}`) → `Returns:` (`type: text`) → `.. note::`
(0..n) → `.. warning::` (0..n) → `.. seealso::` (NumPy counterpart). Napoleon renders
Google sections; numpydoc `Parameters\n----------` sections appear verbatim in 26% of
docstrings (copied SciPy docstrings that keep SciPy's "See Also / Notes / References
[1]" blocks, e.g. `cupyx/scipy/interpolate/_cubic.py:72-125`). The two styles coexist.

GPU-specific content: the location in summary and Returns; one CuPy-only parameter whose
text is a *contract* (default, who is responsible, failure mode); one note whose reason
is hardware.

Section frequency over 1380 public `.py` function/class docstrings (non-test):

| Section | Share |
|--|--|
| Args / Parameters | 69% |
| Returns | 60% |
| `.. seealso::` | 41% (580 lines point at NumPy/SciPy objects, 73 at CuPy objects) |
| numpydoc underline style | 26% |
| `>>>` example | 9% |
| Example(s) heading | 8% |
| `.. note::` | 7% |
| `.. warning::` | 6% |
| Attributes | 1% |
| **Raises** | **1%** |
| `versionadded` / `versionchanged` / `.. deprecated::` | 10 / 0 / 4 occurrences in total |

### 4.2 Variant — the delegating stub (the majority pattern)

`cupy.sum` (`cupy/_math/sumprod.py:13-29`): "Returns the sum of an array along given
axes." + Args + Returns + `.. seealso:: :func:`numpy.sum``. Nothing on semantics, the
0-d return (a documented difference, `difference.rst:84-100`), or CUB.
`ndarray.sum` (`cupy/_core/core.pyx:1399-1407`): summary + `.. seealso:: :func:`cupy.sum`
for full documentation, :meth:`numpy.ndarray.sum``. Method docstrings are two-line
pointers to the module function.

This is the contribution rule "briefly explain ... and refer to the corresponding
function in NumPy" (`contribution.rst:248-254`) applied literally. The second rule —
"If a function in CuPy only implements a limited amount of features in the original one,
users should explicitly describe only what is implemented" (`:255-257`) — is applied
unevenly: `cupy.r_` lists what is "not implemented yet compared with NumPy"
(`cupy/_indexing/generate.py:129-133`), `packbits`/`unpackbits` state the unsupported
`axis` (`cupy/_binary/packing.py:42,46,94`), but `cupy.sum` omits the 0-d return and
`cupy.eigh` does not mention that float16 raises `TypeError('float16 is unsupported in
linalg')` (`cupy/linalg/_util.py:81`).

### 4.3 GPU-concern content actually present in docstrings

1. Location in summary/Returns ("on the current device", "on host memory").
2. CuPy-only parameters with an async contract: `stream`, `blocking`; `out` must be
   pinned for async copy (`core.pyx:2117-2118`).
3. `.. note::` for platform algorithm paths (svd), endianness, unsupported arguments,
   reserved kernel names, JIT limits.
4. `.. warning::` for a backend that does not validate inputs (linalg, 77 docstrings
   carry warnings; most are this one or texture/graph hazards).
5. `.. seealso::` to NumPy/SciPy (41%).
6. Experimental marker: `(experimental)` / `(Experimental)` summary prefix
   (`cupy/cuda/memory.pyx:247,258`; `cupyx/jit/_interface.py:137`) plus a runtime
   `FutureWarning` from `cupy._util.experimental('cupy.foo.bar')` (`cupy/_util.pyx:83-185`).
7. `Attributes:` with `~Class.attr` rendering (`napoleon_use_ivar = True`,
   `conf.py:151`), e.g. `~Stream.device_id (int): ... The value -1 is used for the
   singleton stream objects.` (`cupy/cuda/stream.pyx:484-486`).
8. **Absent**: Raises (1%), version markers, any device/backend availability marker,
   any per-function dtype table (dtypes are listed once in `overview.rst:13`; the
   runtime `ValueError('Unsupported dtype ...')`, `cupy/_core/_dtype.pyx:76`, is the
   real feedback).

### 4.4 Examples and doctest policy

- User-guide `.. doctest::` blocks are executed in CI; non-deterministic output is
  skipped inline (`# doctest: +SKIP`, `+ELLIPSIS`). `doctest_global_setup`
  (`conf.py:382-389`) pre-imports `numpy`, `cupy`, `cupyx`, `cp` and seeds NumPy.
- Docstring examples are plain `>>>` blocks (no `.. doctest::` inside docstrings; 0
  uses), NumPy-style "Examples" heading or napoleon "Example:"; 9% of public docstrings
  have any.
- Other snippets (`.. code:: python`, `.. code-block:: py|console`) with hand-written
  `# =>` outputs are untested.
- `sphinx_copybutton` strips prompts on copy (`conf.py:157-166`).
- The `examples/` directory is a third executable surface (`example.sh`).

---

## 5. Deviations from NumPy and how they are taught

### 5.1 Teaching stance: delegation plus a delta layer

The NumPy documentation is the semantic reference; CuPy documents the delta. Four
mechanisms, by coverage:
1. `.. seealso::` in the docstring (41% of public docstrings).
2. The generated **Comparison Table** — name-level coverage.
3. **Differences between CuPy and NumPy** — behaviour-level, 13 sections.
4. Module-level "differences" lists on a few reference pages.

### 5.2 The Differences page pattern (`user_guide/difference.rst`)

Each section = heading naming the difference → a short paragraph giving the **cause** →
a doctest pair showing NumPy's output then CuPy's. Causes as written:
- float→int cast: "not defined in C++ specification... The behavior of NumPy depends on
  your CPU architecture" (`:10-13`);
- random `dtype`: "because cuRAND ... supports both `float32` and `float64`" (`:29-30`);
- 0-d returns: "CuPy scalar values ... are aliases of NumPy scalar values and are
  allocated in CPU memory. If these types were returned, it would be required to
  synchronize between GPU and CPU" (`:92-95`);
- NaN in complex reductions: "internally the reduction is performed in a strided
  fashion, thus it does not ensure a proper comparison order ... Note that this
  difference does not apply when CUB is enabled (which is the default for CuPy v11 or
  later.)" (`:171-173`) — a difference that depends on an *accelerator backend*, stated
  with its scope;
- contiguity: "To provide the best performance, the contiguity of a resulting ndarray is
  not guaranteed to match" (`:178`).

The 13 differences: float→int cast; random `dtype`; out-of-bounds indices (wrap vs
error); duplicate indices in `__setitem__` (undefined vs last-wins); 0-d reduction
results; `numpy.matrix`; data types (non-numeric unsupported, structured minimal); ufuncs
accept only CuPy arrays/scalars; seed arrays hashed to scalars; NaN handling; contiguity
/ strides.

**Interpretation**: the transferable part is *cause → example*. Every difference is
explained by a mechanism the reader can generalise (C++ semantics, reduction order,
avoiding a sync, vendor-library capability, a performance choice), so the reader leaves
with a model — "CuPy differs when the execution model or the vendor library forces it,
or for performance" — rather than a list.

### 5.3 The generated Comparison Table (`reference/comparison.rst`, `_comparison_generator.py`)

`generate()` (345 lines) runs at doc-build time. For each (base module, CuPy module,
optional class) pair it takes `dir()` of both, drops modules/constants/exceptions/private
names, and emits a `.. csv-table::` with header `NumPy, CuPy` (or `SciPy, CuPy`), one row
per base name; cell = `:obj:` link, or `\-` if absent, plus `(*alias of* ...)` when the
CuPy object *is* the upstream object (true re-exports such as `numpy.dtype`), plus a
footnote marker for names with a known reason. Masked arrays get a prose paragraph
pointing to the third-party MArray instead of a table (`:238-243`). Per-class tables
exist for `coo_array`, `csc_array`, `csr_array`, `dia_array`. Each table ends with an RST
comment ("Number of NumPy functions: N; Number of functions covered by CuPy: M; CuPy
specific functions: ...") that is in the source but invisible in HTML.

Footnote reasons (`:127-144`) are a small taxonomy: deprecated in NumPy; `numpy.matrix`
discouraged ("no plan to add"); `poly1d` discouraged; "object and string dtypes are not
supported in GPU and thus left unimplemented"; `datetime64`/`timedelta64` "currently
unsupported"; structured/record arrays "currently unsupported"; "Floating point error
handling depends on CPU-specific features which is not available in GPU"; "Not supported
as GPUs only support little-endian byte-encoding."

Page context (`reference/comparison.rst:1-9`): three sentences — what the list is,
"`-` in CuPy column denotes that CuPy implementation is not provided yet", "We welcome
contributions".

**Observations**: derived from the imported module, so it cannot drift from the
implementation; its only axis is base-library-vs-CuPy (no CUDA/HIP or backend column);
name-level only (a name means "exists", with no partial-support information); footnote
reasons are hand-assigned in the generator dict.

### 5.4 Module-level differences lists

- `reference/random.rst:6-12`: `dtype` option exists; `default_rng` uses XORWOW by
  default; "Random states cannot be serialized"; "CuPy does not guarantee that the same
  number generator is used across major versions."
- `reference/fft.rst:77-85` "Code compatibility features": NumPy FFT always returns
  complex128/float64, CuPy preserves float32/complex64; plans and plan cache; multi-GPU.
- `reference/scipy_sparse.rst:25-37`: formats (COO/CSR/CSC/DIA only), dimensions, dtypes,
  missing `save_npz`/`load_npz`; `:39-60` index-dtype (int32/int64) rules; `:62-78`
  "Known limitations" with routine names; `:80` "not implicitly convertible".
- `reference/ndarray.rst:18-37`: "not implicitly convertible"; which functions convert;
  "incurs data transfer between the host (CPU) device and the GPU device, which is
  costly in terms of performance."

### 5.5 The stability contract page (`user_guide/compatibility.rst`)

A written policy: version classes and what each may break; the deprecation procedure
("it takes at least two minor versions to drop any APIs", `:47`); "Documented Interface"
is the compatibility boundary — "Behaviors of CuPy implementation not stated in the
documentation are undefined" (`:85`); a "Documentation Error" rule — docs may be fixed
to the implementation in any update, and "Developers MUST NOT fix the documentation and
implementation of the same functionality at the same time in revision updates"
(`:107`); installation compatibility. **Interpretation**: this makes the documentation
itself the contract, so "describe only what is implemented" is a correctness rule, not a
style preference — and the `cupy.sum` case in 4.2 is then a contract gap, not just a
terse docstring.

---

## 6. Tables and context

| Table | Location | Shape | How the subject is made explicit | Machine-readable companion |
|--|--|--|--|--|
| Comparison Table | `reference/comparison.rst` + generated include | ≈30 two-column csv-tables (one per module/class) | intro sentence defines `-`; section heading names the module; header row `NumPy, CuPy` | generator script (build time only); RST-comment counts; nothing exported |
| ROCm limitations | `install.rst:492-525` | three bulleted lists | each list opens with a sentence naming the tier; edge cases carry issue links | none |
| Compatibility Matrix | `upgrade.rst:725-891` | 12-column `list-table`, 12 rows (v4–v15); cells `n/a`, `(not specified)`, footnote marks | column headers; two footnotes (`[1] CUDA Compute Capability`, `[2] Highly experimental support with limited features.`); "Baseline API Spec." names the NumPy/SciPy version followed | none (hand-maintained) |
| PyPI wheels | `install.rst:77-86`; `README.md` | 2–3 column `list-table` (CUDA version → command; README adds architecture) | header row | none |
| Kernel argument types | `user_guide/kernel.rst` "Kernel arguments" | 3-column grid table: CuPy/NumPy type → kernel types → itemsize | lead-in sentence ("You can refer to this table to match CuPy/NumPy dtype and CUDA types"); following prose on platform-dependent `size_t`/`long` | none |
| ufunc methods | `reference/ufunc.rst:27-35` | bullets "method: ufuncs supporting it" | lead-in "These methods are only available for selected ufuncs." | none |
| Supported dtypes | `overview.rst:13` | inline parenthetical in a bullet | bullet label | none |
| Additional CUDA libraries | `install.rst:48-61` | bullets: library → version range → one-line role | lead-in "activated only when the corresponding libraries are installed" | none |
| FFT plan cache | `user_guide/fft.rst:94-161` | console dumps of `cache.show_info()` | the code that produced the dump precedes it | the runtime `show_info()` |

Practice observed:
- Tables carry *enumerable* facts (coverage, versions, type sizes); behaviour
  differences are prose + doctest, never tabulated.
- Context is a lead-in sentence directly above, not a caption or title; only the
  Compatibility Matrix has a rubric and footnotes.
- Cells are short (name, version range, `n/a`, `(not specified)`, footnote mark); missing
  values are explicit (`-`, `n/a`, `(not specified)`), never blank.
- The one machine-derived table exports nothing; the one hand-maintained matrix is the
  one most exposed to staleness.
- No table has a device or backend column; the nearest is the Compatibility Matrix's
  ROCm column (a version range, not a capability).

---

## 7. Wording and language conventions

- **No prose style guide.** The only documentation rules are two bullets in the
  Contribution Guide (`contribution.rst:245-257`): documents derive from NumPy's and
  should say so; prefer a short paragraph plus a NumPy reference, or a complete copy with
  a provenance remark; partial implementations describe only what is implemented. PEP8 +
  OpenStack coding guidelines and `pre-commit` cover code only.
- **Spelling gate**: `sphinxcontrib.spelling` + `spelling_wordlist.txt` when installed
  (`conf.py:74-78, 389-390`).
- **Voice**: third person, present tense, NumPy-style predominates, but imperative
  coexists. First words of 1259 public function summaries: Returns 198, Return 127,
  Compute 118, Computes 38, Construct 34, Converts 28, Find 25, Calculate 23. Nothing
  enforces either.
- **Parameter wording**: `name (type): ` + sentence or fragment; defaults "(default)" or
  "(bool, optional)"; sets as `{'C', 'F', 'A', 'K'}`; "Data type specifier." as a fixed
  phrase for `dtype`; type often omitted when a CuPy array is implied.
- **Limitation phrases** (≈185 occurrences of the family): "currently does not support
  ``X``", "Not supported yet.", "not implemented yet", "Only supports ...". "Currently"
  marks planned gaps; permanent gaps are not distinguished linguistically at function
  level (only in the install-page tiers).
- **Admonitions**: `.. note::` facts/tips; `.. warning::` correctness or performance
  hazards; `.. attention::` once (`memory.rst:12`); `.. Hint::` (ad-hoc capitalised
  admonition) for upstream links. Caution text gives consequence + remedy ("you may
  notice that memory not being freed even after the array instance become out of scope.
  This is an expected behavior, as the default memory pool 'caches' the allocated
  memory blocks.").
- **Admitting limits**: "Under construction."; "Note that this document may contain
  ambiguities on the level of supported compatibilities." (`compatibility.rst:10`);
  "This behavior is specific to ROCm builds" (`install.rst:490`).
- **Cross-references**: `:func:`/`:meth:`/`:class:`/`:attr:`/`:obj:`/`:envvar:`;
  module-scoped targets `:func:`cupy.fft::config.get_fft_plan``; external links via named
  targets at the page foot (`.. _cuFFT: https://...`).
- **Stability markers**: "*experimental*" italics in prose; "(experimental)" in
  summaries; "deprecated since vX" in prose; removal recorded in the Upgrade Guide or a
  stray placeholder ("has been removed since CuPy vX.X", `user_guide/kernel.rst:441`).
- Prose is informal in places and unlinted for typos ("ignoed" in `environment.rst`,
  "recommand" in `array_api.rst`, "framefork" in `interoperability.rst`).

---

## 8. AI-agent affordances

Recorded as found, absence included:
- **`llms.txt` / `llms-full.txt`**: absent. <https://docs.cupy.dev/en/latest/llms.txt> →
  HTTP 404 (2026-12-16); none in the repository.
- **`robots.txt`**: absent (404, 2026-12-16).
- **Agent instruction files** (`AGENTS.md`, `CLAUDE.md`, `.cursorrules`, `GEMINI.md`,
  copilot instructions): none in the repository.
- **Machine-readable indexes**: Sphinx defaults only — `objects.inv` (intersphinx
  inventory), `genindex.html`, `modindex.html`, `searchindex.js`. No JSON/YAML API
  export, no `html_extra_path`; the comparison data is computed but emitted only as RST.
- **Stable IDs**: autosummary page paths `reference/generated/<dotted.name>.html` are
  stable across versions by construction; Sphinx anchors per object. No explicit ID
  scheme, no glossary.
- **Source provenance**: `[source]` links to a pinned tag with line anchors
  (`conf.py:427-490`); `:blob:`/`:tree:` extlinks pinned to the documented version.
- **Runtime self-description** (helps an agent debugging, not a doc artefact):
  `cupy.show_config()` (`cupy/__init__.py:941-945`); `cupyx.get_runtime_info` reports
  platform "NVIDIA CUDA" / "AMD ROCm" (`cupyx/_runtime.py:316`);
  `cupyx.cusparse.check_availability(name)` answers per-routine availability from
  in-code tables (`cupyx/cusparse.py:289-316`).
- **Typing metadata**: no `py.typed`; one `.pyi` (`cupy/_util.pyi`); `tests/typing_tests/
  mypy.ini` says "CuPy is not a fully typed package". The Array API page recommends
  `array-api-compat` instead of shipping metadata (`reference/array_api.rst`).
- **Documentation issue template**: `.github/ISSUE_TEMPLATE/documentation.yml` with
  "Description" and "Idea or request for content" fields.
- **Explicit guidance on using the docs with coding agents**: none.
- Implicit agent-friendly properties: version in the URL; gated, copy-pasteable doctest
  blocks; one search box; per-object `[source]`.

---

## 9. Transferable design choices for RSTSR

RSTSR context used (read-only): `rstsr-agents/skills/api-doc-conventions/SKILL.md`
(Full/Minimal tiers, `# Notes of API accordance`, device default-order notices),
`api-cheatsheet-conventions` (page / Rust test / parity-script id triad),
`rstsr-core/src/docs/api_specification`, and the trajectory memory entry "CUDA
feature/shape/stride audit 2026-12-15" (44 real gaps across core/linalg; five
Schur-blocked). RSTSR's device axes differ from CuPy's: **device kind** (CPU via
faer/native, or a CPU BLAS backend OpenBLAS/MKL/BLIS/AOCL/KML; GPU), **platform** (CUDA
or HIP), **library backend and version** (cuBLAS/cuSOLVER/hipBLAS/hipSOLVER/OpenBLAS/…),
plus **crate features** (`linalg`, `tblis`) — four axes where CuPy has three and none
of them is a feature flag.

### 9.1 Borrow

| # | CuPy pattern | RSTSR need | How to apply |
|--|--|--|--|
| B1 | Reason-coded gap taxonomy, one sentence of cause (`_comparison_generator.py:127-144`; `scipy_sparse.rst:62-78` names the cuSOLVER routine and CUDA version) | The NumPy cheatsheet and `api_specification` must say *why* something is missing on a device | Closed reason set per gap: `upstream-removed`, `not-in-baseline`, `needs-blas`, `needs-lapack:<routine>`, `driver-absent:<backend>` (e.g. no `geev` on hipSOLVER), `dtype-unsupported:<backend>`, `layout-unsupported`, `unimplemented`, `bug:#N`. Put the routine name in the cell or footnote. |
| B2 | Three-tier limitation vocabulary: permanent / not yet / edge cases with issue links (`install.rst:492-525`) | HIP and CPU-BLAS backends have exactly these three kinds of gap (Hermitian `sytrf` on HIP; Schur-blocked `eig`; the unimplemented core gaps) | Make the tier a column (`permanent` / `planned` / `bug`) so a reader knows whether to wait, work around, or report. Never mix tiers in one list. |
| B3 | Summary line names the thing that differs ("Creates an array on the current device.") | docs.rs search results show only the summary line | State the device-relevant fact in the RSTSR summary when one exists: "requires a BLAS device", "result layout follows the device default order". |
| B4 | "Differences from <upstream>" bullets at the top of a module reference page (`random.rst:6-12`, `fft.rst:77`, `scipy_sparse.rst:25`) | Book module pages that a NumPy user lands on | Each book module page opens with a short "Differences from NumPy" list before the API list; each bullet links the anchor whose `# Notes of API accordance` holds the detail. |
| B5 | Mechanism-first difference teaching: heading → cause → side-by-side example (`difference.rst`) | `for-numpy.mdx` must move a reader from NumPy expectations to RSTSR's model | One heading per difference; one paragraph naming the mechanism (ownership/borrowing, device default order, column-major BLAS workspace, reduction order, dtype coverage, feature flag); one NumPy-vs-RSTSR example pair. |
| B6 | Device-only parameters documented as a contract (`blocking`: default, responsibility, failure mode) | Workspace policy, compute policy `[Performant]`/`[Pedantic]`, `RSTSR_CUDA_GATE` | Parameter text = default + who is responsible + failure mode, in ≤4 lines, with a link to the policy page. |
| B7 | Backend-does-not-validate warning with an opt-in check (linalg `.. warning::` + `errstate(linalg='raise')`) | RSTSR's `info`/poison contract differs per backend and is sometimes on device | Each linalg anchor states whether `info` is checked, what a non-zero `info` does (panic / `Err` / undefined output), and whether the check costs a sync on that backend. |
| B8 | Scoping a difference to the backend it depends on ("does not apply when CUB is enabled", `difference.rst:173`) | Several RSTSR differences are backend- or version-scoped, not device-scoped | Write the scope in the sentence: "on cuSOLVER ≥ 12.x", "with the `linalg` feature", "on HIP only". |

### 9.2 Adapt

| # | CuPy pattern | Why not as-is | Adaptation |
|--|--|--|--|
| A1 | Build-time generated comparison table from the imported module | Rust cannot reflect on docs.rs; RSTSR already has executable truth (cheatsheet tests, parity script, `api_specification`) | Generate the **data** (`function × device_kind × backend × feature × dtype × layout × status × reason`) from a Rust inventory test that walks trait impls per device crate (as the 2026-12-15 audit counted 272/208/166/81/14), into a committed, diffable file; the test fails when the file is stale. CuPy's "cannot drift" property, obtained differently. |
| A2 | Module-level "not supported on AMD ROCm" notes (3 pages), nothing per function | No reverse index; an API-page reader is stranded | Two views from A1: (a) a `# Device support` line/table in each Full-tier anchor (docs.rs must answer alone); (b) a reverse index in the book (device → functions; function → devices). |
| A3 | Named concepts "current device" / "current stream" with one home | RSTSR has no ambient device; device is an explicit type parameter/argument | Define the four-axis vocabulary once (device kind / platform / library backend / feature) in `CONTEXT.md` and use it verbatim in every `# Notes of API accordance`. CuPy's conflation of "CUDA" with "GPU" is the failure to avoid. |
| A4 | Runtime capability query over per-backend version tables (`cupyx/cusparse.py:189-316`), undocumented | RSTSR already has predicates (the cuSOLVER availability predicates under `RSTSR_CUDA_GATE`) | Document the predicates as public API and generate their routine × min-version table into the book, so docs and predicate share one source. |
| A5 | Compatibility Matrix (version × dependency ranges) | Hand-maintained; RSTSR's surface is feature flags + crate versions, not one toolkit | A small "Support matrix" book page (crate version × CUDA/ROCm/OpenBLAS/MKL/BLIS/AOCL/KML ranges × features) with `n/a` and "not verified" cells, derived from the CI matrix. |
| A6 | Orphan page for deprecated-but-still-documented APIs | rustdoc `#[deprecated]` already renders the marker | Use `#[deprecated(since, note)]`; record removals in the upgrade/changelog page; no orphan page needed. |
| A7 | Experimental = docstring marker + runtime `FutureWarning` | No runtime warning channel fits Rust | A typed marker rustdoc renders (`# Stability: experimental — signature or device coverage may change`) plus a book list of experimental entries. |
| A8 | Doctest-gated narrative with inline `+SKIP` | Book code is not executed on docs.rs | Keep the tested-listings rule; device-only examples get `ignore` with a stated reason and a sibling test in the device crate (the cheatsheet id triad already does this). |
| A9 | Stable per-object URL by construction | rustdoc URLs are path-based and already stable | No change; but add the function × device row's anchor so each row deep-links to the anchor doc. |

### 9.3 Do not copy

| # | CuPy practice | Observed cost | RSTSR rule instead |
|--|--|--|--|
| N1 | "CUDA" meaning "GPU"; 3 docstrings naming HIP/ROCm library-wide | AMD readers cannot tell from an API page what works; install list drifts (`eigh`) | Never write a vendor name when the device kind is meant; name CUDA/HIP only for platform-specific behaviour, and say what the other platform does in the same sentence. |
| N2 | Delegating stubs that omit partial support (`cupy.sum`, `cupy.eigh`) | The function page hides facts the differences page holds | `# Notes of API accordance` must list every known deviation; CuPy shows what happens without enforcement. |
| N3 | Differences/coverage pages with zero inbound links | Found only via the sidebar | Every "for NumPy users" entry point and every module page links the differences page and the function × device table. |
| N4 | Mixed voice, no prose lint | Unenforceable | Keep third-person present tense; lint wording with a short word list (`unsupported` vs `not implemented`, `device`, `platform`, `backend`). |
| N5 | Exceptions undocumented (1% Raises) | Failure modes learned by running code | `# Panics` and the `_f` pointer stay mandatory in Full tier; state which backends can fail for capability reasons. |
| N6 | "Under construction." shipped | Dead ends | Do not publish an empty section; track planned sections in a file. |
| N7 | Undocumented items referenced from docstrings (`cupyx.errstate`), hidden by `suppress_warnings` | Broken discovery | Every referenced item must resolve; no suppression for intra-doc refs. |
| N8 | Hand-maintained platform list with no per-function echo | Stale within a release | Single data source (A1) feeding both views; CI diff. |
| N9 | No version markers (`versionadded` ≈ 1%) | Cannot tell when an argument or a device appeared | "Since <crate version>" in `# Notes of API accordance` when a device gains support; `since` column in the data. |
| N10 | Capability tables in code, not exported | Docs and runtime predicates can disagree | Export the capability table as the artefact both read (A4). |
| N11 | Single comparison axis | No device coverage readable anywhere | The function × device table is first-class, not a footnote to the NumPy table. |
| N12 | Non-deterministic examples skipped silently (`+SKIP`) | Readers copy outputs that were never checked | `ignore` must carry a reason and a sibling test (A8). |

### 9.4 Table shapes for RSTSR Q10 (derived from the CuPy evidence)

Human scan target — one table per module group in the book; the header carries the
subject; a legend sits directly above (CuPy's lead-in-sentence practice):

| Function | NumPy | CPU (faer/native) | CPU BLAS | CUDA | HIP | Notes |
|--|--|--|--|--|--|--|
| `rt::eigh` | ✓ | ✓ | ✓ | ✓ | ✓ | Hermitian only; `geev` absent on HIP |
| `rt::eig` | ✓ | ✓ | ✓ | ✗ planned (Schur path) | ✗ permanent (no `geev`) | issue #N |

Rules that the CuPy evidence shows to matter: a closed status set (`✓`, `✓ partial`,
`✗ planned`, `✗ permanent`, `bug #N`); `Notes` names the routine or the reason; keep the
NumPy column because it is the reader's reference (CuPy's `NumPy, CuPy` header); no blank
cells (`n/a` / `—`); dtype and layout caveats in `Notes`, not as extra columns.

Machine-queryable record — one row per function × device × backend × feature × dtype ×
layout, emitted by the A1 test (CSV or JSON), aggregated into the human table:

```
function,device_kind,platform,backend,feature,dtype,layout,status,reason,routine,since,issue
eigh,gpu,cuda,cusolver,linalg,f64,any,supported,,cusolverDnXsyevd,0.3.0,
eig,gpu,cuda,cusolver,linalg,any,any,absent,driver-missing,geev,,
eigh,gpu,hip,hipsolver,linalg,c64,any,partial,untested,heevd,0.3.0,#189
```

The human table aggregates dtype/layout; the record does not. Both are views of the
same rows, which is the property CuPy's generator has and its Compatibility Matrix
lacks.

---

## 10. Evidence and citations

Local (all relative to `~/Git-Others/cupy` @ `8f7a35d16`, read 2026-12-16):

- Build: `docs/source/conf.py` (`:27-36` extlinks, `:42-43` generator call, `:58-76`
  extensions, `:85` RST only, `:145` suppress_warnings, `:151-152` napoleon,
  `:157-166` copybutton, `:174` theme, `:365` autosummary, `:367-378` intersphinx,
  `:382-389` doctest setup, `:403-404` undocumented modules, `:427-490` linkcode,
  `:495-496` typehints); `docs/requirements.txt`; `docs/Makefile`;
  `docs/source/_templates/autosummary/class.rst`;
  `.github/workflows/docs.yml` (`:120-203` routing, `:262` `-W`);
  `.pfnci/linux/tests/actions/example.sh:56`; `.pfnci/matrix.yaml:553-573`.
- Navigation: `docs/source/index.rst`; `docs/source/overview.rst` (`:13`, `:60`,
  `:62-65`); `docs/source/reference/index.rst` (`:7-8`, `:12-18`);
  `docs/source/reference/routines.rst`; `docs/source/reference/scipy.rst`;
  `docs/source/reference/ext.rst`; `docs/source/reference/_deprecated.rst`;
  `docs/source/reference/_private.rst`; `docs/source/reference/array_api.rst`.
- Install/upgrade: `docs/source/install.rst` (`:48-61`, `:77-86`, `:420-525`);
  `docs/source/upgrade.rst` (`:85-87`, `:725-891`).
- User guide: `user_guide/index.rst`; `user_guide/basic.rst` (`:53-54`, `:57-119`,
  `:177-222`); `user_guide/kernel.rst` ("Kernel arguments" table, `:441`);
  `user_guide/cuda_api.rst:79,91`; `user_guide/fft.rst:11-12,94-161`;
  `user_guide/memory.rst:12`; `user_guide/performance.rst:186-216,227-239`;
  `user_guide/interoperability.rst`; `user_guide/difference.rst` (13 sections, causes at
  `:11,31,92,171-173,178`); `user_guide/compatibility.rst` (`:10,47,85,107`).
- Reference pages: `reference/ndarray.rst` (`:8,18-37,40-51`); `reference/ufunc.rst:27-35`;
  `reference/fft.rst:59,77-85`; `reference/random.rst:6-12,120`;
  `reference/scipy_sparse.rst:25-37,39-60,62-78,80`; `reference/scipy_spatial.rst:8-14`;
  `reference/scipy_spatial_distance.rst:12`; `reference/scipy_sparse_csgraph.rst:12`;
  `reference/scipy_linalg.rst:5`; `reference/testing.rst:23`;
  `reference/environment.rst:92-97,172-177`; `reference/cuda.rst`; `reference/kernel.rst`;
  `reference/comparison.rst`; `_comparison_generator.py` (`:76` csv-table,
  `:127-144` footnotes, `:147` generate, `:238-243` masked arrays).
- Docstrings: `cupy/_creation/from_data.py:9-75`; `cupy/_math/sumprod.py:13-29`;
  `cupy/_core/core.pyx` (`:135-170` ndarray class, `:1399-1407` sum, `:2106-2118` get);
  `cupy/_core/_dtype.pyx:76`; `cupy/_binary/packing.py:42,46,94`;
  `cupy/_indexing/generate.py:129-133`; `cupy/linalg/_decomposition.py:485-496`;
  `cupy/linalg/_eigenvalue.py` (`:134`, `:247-252`, `:267-269`); `cupy/linalg/_util.py:81`;
  `cupy/cuda/device.pyx:125-149`; `cupy/cuda/stream.pyx` (`:384`, `:413`, `:458-488`);
  `cupy/cuda/memory.pyx:247,258`; `cupy/_util.pyx:83-185`; `cupyx/jit/_interface.py:137`;
  `cupyx/jit/cg.py:303`; `cupyx/scipy/interpolate/_cubic.py:72-125`;
  `cupyx/_ufunc_config.py:58,72,100`; `cupyx/cusparse.py:189-316`; `cupyx/_runtime.py:316`;
  `cupy/__init__.py:941-945`; `tests/typing_tests/mypy.ini`;
  `.github/ISSUE_TEMPLATE/documentation.yml`; `README.md:16-36`.
- Contribution guide: `docs/source/contribution.rst:201-257` (coding guidelines incl.
  the two documentation rules at `:245-257`), `:388-415` (building docs).

Web (accessed 2026-12-16):
- <https://docs.cupy.dev/en/stable/> — live index (14.2.0), sidebar compared with the checkout.
- <https://docs.cupy.dev/en/latest/llms.txt> — HTTP 404.
- <https://docs.cupy.dev/en/latest/robots.txt> — HTTP 404.

Scratch: `scratch/cupy-docs/evidence-counts.md` (raw counts and the commands' method).

Not verified: behaviour on ROCm hardware (the `eigh` doc/implementation discrepancy is
reported as observed in source, not resolved); the rendered HTML of the Comparison
Table (CuPy not importable here; shape reproduced with a stub).

# G4 ecosystem documentation-size comparison

Date: 2026-12-18
Scope: bounded, read-only research for the maintainer's concern that the G4 API
reference is becoming too large. No RSTSR file was edited, no repository was
cloned/fetched/rebased, and no archived branch was used. This report is the only
file written.

Local primary sources (paths below are relative to these roots unless absolute):

- `/home/a/Git-Others/numpy` — NumPy v2.5.2 (`48fecee545`, 2026-08-08)
- `/home/a/Git-Others/cupy` — CuPy v14.3.0-2-g3988a7ca3 (`3988a7ca3`, 2026-12-17)
- `/home/a/Git-Others/scipy` — SciPy main (`dcd143708c`, 2026-12-17)
- `/home/a/Git-Others/pytorch` — PyTorch trunk (`d3c95b8`, 2026-12-16), docs 2.16 page
- `/home/a/rstsr_pack/rstsr` — current RSTSR worktree with uncommitted G4

Official pages fetched on 2026-12-18 (HTTP 200) are cited as URLs. Rendered
"article" sizes are measured from the `<article>` container, stripping scripts,
navigation, and tags; whole-page HTML bytes are reported only to show why they
are not a fair article-size metric.

## Bottom line

1. **Indexes and per-function details are separate in every sampled project.**
   NumPy, CuPy, SciPy, and PyTorch all render topical API indexes through
   autosummary and generate per-function pages into `generated/` from docstrings.
   Indexes are modest (4.6 KB / 1.9 KB / 7.2 KB / 1.7 KB of source listing 46 / 33
   / 97 / grouped entries); per-function docstrings carry the parameters,
   algorithm caveats, and examples.
2. **Large compatibility/coverage matrices exist, but on separate pages with
   short cells.** The closest is CuPy's generated NumPy/SciPy comparison page:
   23 tables and 2,183 data rows in one separate Reference page, with two-column
   API-name mapping and shared footnotes for gaps — not condition prose per cell.
   SciPy has a separate Array API coverage page (24 module pages, per-function
   checkmark tables split by CPU/GPU/JIT) and, in current main, a compact
   generated backend-support table *inside* decorated function docstrings.
3. **The closest per-function support table precedent is compact, not
   long-cell.** SciPy's `@xp_capabilities` table is 5 library rows × 2 capability
   columns (CPU/GPU) inside a collapsed dropdown; cells are symbols or warnings
   capped at 20 characters, and the table is generated from the same declaration
   that drives tests. For `eigh` on current main that note is 929 bytes.
   NumPy, CuPy, and PyTorch carry backend/device caveats as prose in Notes or in
   separate device pages, not as per-function capability matrices.
4. **G4 as currently rendered has no close precedent in the sampled sources.**
   A 10-concrete-device × 3-semantic-form matrix with 100–334-character
   condition cells, embedded in both a function-first book page and each
   function's rustdoc, is not how NumPy, CuPy, SciPy, or PyTorch present
   per-function device support. Its *components* have precedent: a separate
   coverage/audit matrix (CuPy comparison, SciPy coverage tables) and a compact
   per-function support table (SciPy Array API decorator).
5. **The G4 size is mostly a projection problem, not a ledger problem.** The
   accepted G3b authored contract/examples already dominate the complete RSTSR
   article (visible authored bytes: 14,628 for `eigh`, 11,577 for `eigvalsh`).
   The G4 block adds 5,487 / 4,826 bytes (24.5% / 26.7% of raw complete bytes;
   27.3% / 29.4% of visible complete bytes). In the public book page, however,
   the two device matrices are 9,151 of 13,226 bytes (69%), and their rows are
   byte-identical to the two generated rustdoc blocks. The audit is 37,834 bytes,
   with 60 eight-column device rows plus a 12,468-byte conditions/evidence legend.
6. **Capability generation is a means, not an end.** The 2026-12-16
   `SYNTHESIS.md` already frames one ledger driving several views: a
   self-contained concise API block, device-first book views, and a machine
   record. The ecosystem evidence agrees: generated capability declarations are
   valuable when they drive tests and concise views (SciPy), or a separate
   comparison page (CuPy); they do not justify publishing the full ledger content
   in every caller-facing cell. The current G4 output lets the matrix become the
   main function-first content instead of a concise projection of the ledger.
7. **Recommended bounded G4 presentation:** keep the ledger, JSON, and audit;
   make the one function-first public page and the rustdoc block status-first
   with shared per-form conditions stated once; move route/verification/
   evidence, shared-condition prose, and long gap reasons to the audit/JSON; do
   not split into per-function or per-device pages within G4. A dense matrix is
   precedented as a *separate* matrix/coverage artifact, not as the body of a
   function-first page or rustdoc. No G5/G7 expansion is implied by this report.

## 1. API indexes and per-function details

### 1.1 How the sampled projects are organized

| Project | Consumer-facing API index | Per-function detail source | Generated pages | Backend/device facts on function pages |
| --- | --- | --- | --- | --- |
| NumPy | `numpy/doc/source/reference/routines.linalg.rst:1-158` (4,625 B; 46 autosummary entries, 7 sections, family backend paragraph at `:8-31`) | `numpy/numpy/linalg/_linalg.py` docstrings | `:toctree: generated/` (`routines.linalg.rst:53-138`); `autosummary_generate = True` at `doc/source/conf.py:449`; generated dir ignored at `.gitignore:108` | Generic family-level BLAS/LAPACK provider paragraph; per-function Notes name LAPACK routines (e.g. `_syevd`, `_heevd`) only |
| CuPy | `cupy/docs/source/reference/linalg.rst:1-103` (1,949 B; 33 autosummary entries; NumPy reference hint at `:6`, SciPy seealso at `:8`) | `cupy/cupy/linalg/_eigenvalue.py` docstrings | `:toctree: generated/` (`linalg.rst:22-103`) | Brief generic cuSOLVER warning (`_eigenvalue.py:247-254`, `335-342`); no device matrix |
| SciPy | `scipy/scipy/linalg/__init__.py:1-228` module docstring index (7,236 B; 97 autosummary entries, grouped) rendered by `scipy/doc/source/reference/linalg.rst:1-4` (95 B, `automodule`) | `scipy/scipy/linalg/_decomp.py` docstrings + generated capability note | `:toctree: generated/` (`__init__.py:32-33` etc.) | Driver choice and algorithm trade-offs as prose in `eigh` Notes (`_decomp.py:374-380`, `405-442`); current-main compact backend table appended by `@xp_capabilities` (`:307`) |
| PyTorch | `pytorch/docs/source/linalg.md:1-143` (1,739 B; autosummary groups; `eigh` at `:48`) | `torch.linalg.eigh` page/doc source | autosummary `generated` | Prose Note that CUDA input synchronizes the device, plus a Warning that eigenvectors differ across hardware/software; no table; device topics live in separate `docs/source/cuda.md` (19,847 B) and `mps.md` (1,380 B) |

Rendered checks on the stable pages agree with the source layout:

- NumPy `numpy.linalg` index: 7 tables, 6,653 article text chars; `numpy.linalg.eigh`: 3,818 article text chars, 0 tables.
- CuPy `cupy.linalg` index: 6 tables, 33 rows, 2,794 article text chars; `cupy.linalg.eigh`: 1,197 article text chars, 0 tables.
- SciPy `scipy.linalg.eigh`: 6,551 article text chars, 0 tables on the stable 1.18.0 page; `scipy.special.logsumexp` shows the compact capability table described below.
- PyTorch `torch.linalg.eigh` (2.16): 5,387 article text chars, 0 tables.

### 1.2 Per-function article sizes (primary-source docstrings)

| Function | NumPy | CuPy | SciPy | SciPy + current-main capability note | PyTorch |
| --- | --- | --- | --- | --- | --- |
| `eigh` | `numpy/linalg/_linalg.py:1514-1657`, docstring `1515-1636`: 122 lines / 4,582 B | `cupy/linalg/_eigenvalue.py:224-271`, docstring `225-255`: 31 lines / 1,453 B | `scipy/linalg/_decomp.py:308-647`, docstring `311-474`: 164 lines / 7,227 B | 7,227 B + 929 B generated note = 8,156 B | rendered 2.16 page: 5,387 chars |
| `eigvalsh` | `numpy/linalg/_linalg.py:1270-1365`, docstring `1271-1342`: 72 lines / 2,291 B | `cupy/linalg/_eigenvalue.py:318-357`, docstring `319-343`: 25 lines / 1,080 B | `scipy/linalg/_decomp.py:932-1052`, docstring `935-1046`: 112 lines / 4,789 B | 4,789 B + 933 B generated note = 5,722 B | not measured |

Scope notes for a fair reading:

- NumPy and CuPy per-function pages are short call-contract entries; NumPy's
  "Notes" adds a few algorithm and broadcasting paragraphs, while CuPy's adds a
  generic cuSOLVER input-condition warning. Neither carries a per-device table.
- SciPy's `eigh` page is the largest sampled per-function article because it
  documents five LAPACK drivers and their robustness/memory trade-offs, subset
  selection, and generalized-problem normalization rules in prose. Its Notes
  describe backend/algorithm behavior once, not as a matrix.
- PyTorch's page is also prose-driven: the CUDA synchronization caveat and the
  non-uniqueness warning are stated for all devices together.
- The rendered sizes are not directly comparable to source bytes; they are
  reported only to show that all four projects keep the function page at a few
  thousand characters of main text.

## 2. Large comparison/compatibility/audit matrices

### 2.1 CuPy NumPy/SciPy comparison matrix

- Location/purpose: a separate Reference page, `cupy/docs/source/reference/comparison.rst:1-9`
  (9 lines, 277 B), linked from `cupy/docs/source/reference/index.rst:32`. It maps
  NumPy/SciPy APIs to CuPy implementations and marks gaps.
- Source/generation: `cupy/docs/source/comparison.rst` includes
  `comparison_table.rst.inc`, written at Sphinx config time by
  `cupy/docs/source/_comparison_generator.py` (`conf.py:41-43`). The generator is
  346 lines / 11,778 B and walks 23 sections (`_comparison_generator.py:147-342`).
- Rendered size: **23 tables, 2,183 data rows**; article HTML ~1.09 MB and
  ~86,964 article text chars; full page 1,301,888 B. The Linear Algebra table has
  62 data rows and the Advanced Linear Algebra (SciPy/CuPy) table 97 data rows.
- Cell style: two columns only (`NumPy, CuPy` or `SciPy, CuPy`), emitted as
  `.. csv-table::` with `:header: {base_type}, CuPy` (`_comparison_generator.py:74-98`).
  A cell is an API link, `\-` for missing, an alias note, or a footnote marker.
  Gap reasons are shared footnotes (`_comparison_generator.py:127-145`,
  `333-340`), not prose in each cell.
- Separation: this is a separate compatibility artifact; it is not embedded in
  `cupy.linalg.eigh` or any other function page. The per-function pages stay
  short (e.g. `cupy.linalg.eigh` 1,453 B).

This is the closest thing in the sampled sources to a "big compatibility table":
large in row count and page size, but built from short cells on a dedicated page.

### 2.2 SciPy Array API coverage tables

- User-facing page: `scipy/doc/source/reference/array_api.rst:1-336` (14,236 B).
  Its "API Coverage" section (`:195-325`) says individual function/class
  docstrings also carry tables (`:206-207`) and links 24 hidden per-module pages
  (`:209-235`); it renders per-module summary matrices for CPU (`:237-265`), GPU
  (`:267-295`), and JIT (`:297-325`).
- Per-module pages: 24 small wrappers in
  `scipy/doc/source/reference/array_api_modules_tables/`; each is 496–632 B and
  invokes `.. array-api-support-per-function::` for CPU, GPU, and/or JIT (e.g.
  `linalg.rst` 520 B).
- Generation: `scipy/doc/source/array_api_capabilities_table.py` (163 lines,
  5,908 B) and `scipy/_lib/_array_api_docs_tables.py` (304 lines, 11,041 B) build
  tables from capability declarations. Rows are public functions/classes;
  columns are backends; cells are `✔️` / `✖` / `N/A` / blank (`array_api_capabilities_table.py:118-151`),
  with a local legend. Summary rows are percentages per module
  (`array_api_capabilities_table.py:64-92`).
- Per-function compact table: `@xp_capabilities` (`scipy/_lib/_array_api.py:875-999`)
  appends a note to the function's Notes (`:984-987`). `_make_capabilities_note`
  (`:819-872`) emits a `.. dropdown::` containing a **5-row × 2-column table**
  (NumPy, CuPy, PyTorch, JAX, Dask × CPU, GPU). Cell rendering is in
  `_XPSphinxCapability` (`:726-746`): `✅`, `⛔`, `n/a`, or a warning prefixed
  `⚠️`; warning cells are explicitly capped at 20 characters
  (`assert len(res) <= 20`, `:739`). The decorator is used 654 times in
  `scipy/` (`grep` count), and its docstring states the two effects: test
  markers and the docstring table (`:907-918`).
- For `eigh` on current main, the decorator is at
  `scipy/linalg/_decomp.py:307` (`cpu_only=True, jax_jit=False,
  allow_dask_compute=True`); applying `_make_capabilities_note` to those options
  yields a 929-byte, 25-line note (933 bytes for `eigvalsh`) with 5 data rows × 2 device columns (NumPy,
  CuPy, PyTorch, JAX, Dask × CPU/GPU). The stable 1.18.0 page fetched on
  2026-12-18 predates the linalg decorators (which landed on main 2026-12-07,
  commit `b9cdb72cc4`), so that page shows no table; `scipy.special.logsumexp`
  on stable shows the same compact table format.
- This is the closest per-function backend/device table precedent: small,
  generated from one declaration that also drives tests, symbol/short-warning
  cells, collapsed by default, and about one kilobyte — not a 30-cell
  long-condition matrix.

### 2.3 Other compatibility/device material

- CuPy: installation/compatibility lists are separate user-facing material, not
  function-page tables: `cupy/docs/source/install.rst:1-75` lists CUDA, Python,
  NumPy/SciPy, and CUDA-library version requirements as bullet lists; API
  compatibility policy is `cupy/docs/source/user_guide/compatibility.rst`
  (150 lines, 7,660 B); behavioral differences are
  `cupy/docs/source/user_guide/difference.rst` (189 lines, 6,690 B); the Array
  API statement is `cupy/docs/source/reference/array_api.rst` (13 lines, 853 B).
- SciPy: `scipy/linalg/eigh` documents driver options once in the function's
  parameter list and Notes, not in a per-device matrix (`_decomp.py:374-380`,
  `405-442`). SciPy's dev guide for Array API support is a separate large page
  (`doc/source/dev/api-dev/array_api.rst`, 1,402 lines, 66,527 B).
- PyTorch: device caveats are prose on the function page and separate
  `cuda.md`/`mps.md` pages; `cuda.md` is 667 lines / 19,847 B and is the
  `torch.cuda` API guide, not an op-by-device matrix.
- NumPy: no concrete-device concept. Backend variability is stated generically
  at the linalg-family level (`routines.linalg.rst:8-31`), and the Array API
  compatibility page (`doc/source/reference/array_api.rst`, 78 lines, 3,008 B) is
  a prose compatibility statement without a per-function matrix. NumPy does use
  large tables in release notes and user guides (e.g.
  `doc/source/user/numpy-for-matlab-users.rst`,
  `doc/source/reference/random/performance.rst`), but those are not function API
  pages.
- Audit/evidence: none of the sampled projects renders a per-function
  route/verification/evidence audit page. Verification lives in tests/CI; SciPy's
  capability declarations are shared between test markers and docs, and CuPy's
  comparison page uses shared footnotes for gap reasons. G4's split between
  caller-facing status and route/verification/evidence is therefore an
  RSTSR-specific contribution, not a copied pattern; the relevant question is
  where and how large its projection is.

## 3. Current RSTSR G4 baseline and layer attribution

State: `device-capabilities.mdx`, `capability-audit.mdx`, `capability/`, and
`rstsr-linalg-traits/src/docs/generated/` are untracked in the current worktree;
`book/docs/reference/index.mdx` is modified. The authored
`rstsr-linalg-traits/src/docs/eigh.md` and `eigvalsh.md` are not modified in the
working tree, so the accepted G3b layer is the baseline and the generated G4
block is the new addition.

### 3.1 Sizes

| Artifact | Lines | Bytes | Notes |
| --- | ---: | ---: | --- |
| `eigh.md` authored (G3b) | 361 | 16,903 raw; 14,628 visible | 50 hidden doctest-setup lines (2,275 B) not rendered |
| `generated/eigh-device-support.md` (G4) | 20 | 5,487 | 1 table, 10 device rows × 3 forms |
| `eigh` complete rustdoc | 381 | 22,390 raw; 20,115 visible | G4 = 24.5% raw / 27.3% visible |
| `eigvalsh.md` authored (G3b) | 290 | 13,225 raw; 11,577 visible | 34 hidden lines (1,648 B) |
| `generated/eigvalsh-device-support.md` (G4) | 20 | 4,826 | 1 table, 10 device rows × 3 forms |
| `eigvalsh` complete rustdoc | 310 | 18,051 raw; 16,403 visible | G4 = 26.7% raw / 29.4% visible |
| `book/docs/reference/device-capabilities.mdx` | 99 | 13,226 | two device matrices are 9,151 B = 69% |
| `book/docs/reference/capability-audit.mdx` | 231 | 37,834 | 60 eight-column device rows; forms + evidence |
| `capability/device-capability.json` | — | 60,766 | machine record |

Visible bytes remove doctest `# ` setup lines inside code fences; link/HTML
markup is still counted, so they approximate rendered article size rather than
exact HTML text.

### 3.2 Where the bytes are

Authored `eigh.md` (`rstsr-linalg-traits/src/docs/eigh.md`):

| Section | Lines | Bytes |
| --- | --- | ---: |
| Front matter + lead + row/column notice | 1–38 | ~2,037 |
| Parameters | 39–68 | 1,943 |
| Returns | 69–82 | 685 |
| Examples | 83–221 | 4,811 |
| Overload List | 222–259 | 1,946 |
| Numerical notes | 260–288 | 1,798 |
| Notes of API accordance | 289–322 | 2,118 |
| Panics | 323–343 | 895 |
| See also (3 subsections) | 344–361 | 670 |

Authored `eigvalsh.md` is similarly structured: Examples 2,647 B, Overload List
2,161 B, API accordance 1,714 B, Parameters 1,630 B, Panics 986 B, front matter
~2,171 B. The authored layer is not just prose: it contains the accepted
overload/ownership contract, order semantics, API-accordance notes, and many
worked examples. That layer, not the G4 table, is the largest part of the
complete article.

Public page `book/docs/reference/device-capabilities.mdx`:

| Section | Lines | Bytes | Share of page |
| --- | --- | ---: | ---: |
| Front matter + intro | 1–14 | 662 | 5% |
| Devices register | 16–31 | 897 | 7% |
| `eigh` forms | 33–45 | 1,038 | 8% |
| `eigh` device matrix | 47–60 | 4,904 | 37% |
| `eigvalsh` forms | 62–74 | 970 | 7% |
| `eigvalsh` device matrix | 76–89 | 4,247 | 32% |
| Snapshot + links | 91–99 | 501 | 4% |

The two device matrices are 69% of the page. Their data rows are byte-for-byte
identical to the rows in `generated/eigh-device-support.md` and
`generated/eigvalsh-device-support.md` (verified with `diff`). The public page
therefore already contains the same long-cell matrix as the rustdoc, in two
places, before the audit.

Cell statistics (data cells; headers are short):

- `eigh` matrix: 30 data cells; 21 exceed 100 chars, 10 exceed 200; widest 334
  chars; the Builder column max is 334, mean 214.9 (8 of 10 >200).
- `eigvalsh` matrix: 30 data cells; 20 exceed 100 chars, 5 exceed 200; widest
  271; Builder column mean 165.6.
- The audit's `eigh` Builder Conditions column: mean 233.3 chars, max 341,
  8 of 10 >200. Its rows are 8 columns wide, including Route, Verification,
  Conditions, Evidence, Lifecycle, and Gap reason; Lifecycle is `none`
  throughout.

Audit page (`book/docs/reference/capability-audit.mdx`):

| Section | Lines | Bytes | Share |
| --- | --- | ---: | ---: |
| Front matter, intro, snapshot, vocabulary, devices | 1–55 | ~2,900 | 8% |
| `eigh` forms + 3 tables | 57–112 | 11,428 | 30% |
| `eigvalsh` forms + 3 tables | 114–169 | 10,822 | 29% |
| Conditions legend | 171–212 | 4,290 | 11% |
| Evidence legend | 214–225 | 8,178 | 22% |
| Links | 227–231 | 232 | 1% |

The six 8-column tables have 10 device rows each (60 rows total). The Forms
tables are repeated from the public page (`63-67` and `120-124`), and the same
condition prose is repeated in matrix cells, the Conditions legend, and the
generated rustdoc block. The audit's distinct value — the route, verification,
evidence recipe, and test-name trail — is mostly in the two legend sections and
the Evidence column, not in the long-condition restatement.

### 3.3 Complete rustdoc vs ecosystem per-function entries

| Article | Visible source bytes | Raw source bytes | Notes |
| --- | ---: | ---: | --- |
| RSTSR `eigh` complete (G3b + G4) | 20,115 | 22,390 | accepted contract/examples 14,628 + G4 5,487 |
| RSTSR `eigvalsh` complete | 16,403 | 18,051 | accepted 11,577 + G4 4,826 |
| SciPy `eigh` (docstring + current-main note) | 8,156 | 8,156 | 7,227 docstring + 929 generated note |
| NumPy `eigh` | 4,582 | 4,582 | short call contract + algorithm notes |
| CuPy `eigh` | 1,453 | 1,453 | short call contract + cuSOLVER warning |
| PyTorch `eigh` | — | — | 5,387 rendered article chars |
| SciPy `eigvalsh` | 4,789 | 4,789 | — |
| NumPy `eigvalsh` | 2,291 | 2,291 | — |
| CuPy `eigvalsh` | 1,080 | 1,080 | — |

Even before G4, the authored RSTSR layer is larger than the sampled per-function
articles (visible `eigh` 14,628 B vs SciPy 7,227 B, NumPy 4,582 B, CuPy 1,453 B).
That is partly scope: RSTSR documents overload forms, ownership/write-back,
row/column semantics, API accordance, panics, and many doctests that the other
projects either omit or move elsewhere. With G4, the generated block adds about
a quarter to a third of the visible article, but it is the *only* part that is
a dense matrix, and it is the part duplicated on the book page.

## 4. Nuanced answer to the maintainer's question

**Large documentation exists in this ecosystem, but its form and location are
deliberate.**

- *Long per-function parameter/algorithm docs* are normal. SciPy's `eigh` page
  is 7.2 KB of source prose, including driver trade-offs and generalized-problem
  normalization; PyTorch's `eigh` page is ~5.4k rendered chars with warnings
  about hardware-dependent eigenvectors; NumPy's is 4.6 KB. These are narrative
  and example-heavy, not per-device cell matrices.
- *Generated API indexes* are normal. NumPy lists 46 linalg entries in a 4.6 KB
  index; CuPy lists 33 in 1.9 KB; SciPy lists 97 in 7.2 KB; PyTorch lists
  grouped entries in 1.7 KB. The index is a menu; detail pages are generated
  separately.
- *Large compatibility/coverage matrices* are normal, but they are separate
  artifacts with compact cells. CuPy's separate comparison page is by far the
  largest sampled matrix (23 tables, 2,183 data rows, ~87k chars of article
  text), and its cells are API links or short markers with shared footnotes.
  SciPy's separate Array API coverage page uses per-module summaries and
  per-function checkmark tables (`✔️`/`✖`/`N/A`) organized by CPU/GPU/JIT.
- *Per-function backend/device support tables* do have a precedent in SciPy
  current main. But it is a 5×2 checkmark table inside a collapsed dropdown,
  generated from a declaration that also drives tests, with warning cells capped
  at 20 chars. It answers "which library/device combinations are supported?",
  not "what long condition applies to each concrete device × semantic form?".
- *A dense semantic-form × concrete-device matrix with long condition cells in
  each function page* was not found in the sampled sources. This is a bounded
  statement about NumPy 2.5.2, CuPy v14.3, SciPy main, and PyTorch 2.16 docs, not
  a universal negative; other projects could do it, and RSTSR's 10 concrete
  Rust device types have no direct Python analogue. But the observed pattern is
  clear: when a table needs hundreds of characters per cell, the projects put
  it on a separate comparison page or in prose, not inside each function's
  caller-facing block. The current G4 output does both: it embeds the long-cell
  matrix in rustdoc and gives it 69% of the function-first book page.

## 5. Capability generation: means, not end

`rstsr-improve-trajectory/2026-12-16-doc-harness-research/SYNTHESIS.md` sets the
direction clearly:

- "One capability ledger, several views" (`§1`, lines 54–57): the same record
  drives the API docstring block, book views, and machine-readable record.
- "Layer 2: API docstrings (self-contained view)" (`§7.4`, lines 777–820):
  generate the `# Device support` block from the ledger; keep it checked in;
  CI validates freshness.
- "device-first, function-second" (`§7.5`, lines 823–847): the book's primary
  device view should be by device; a function × device matrix is secondary and
  should link to detailed pages. The synthesis explicitly warns not to place a
  500 × 8 table in the "how to choose a device" path and not to copy the whole
  CUDA "what is implemented" page into every docstring; the item-level block
  should be concise.
- The book surface must not become "a second copy of rustdoc" (`§4.1`, line
  ~215).

The ecosystem evidence matches that means/end split:

- SciPy's `xp_capabilities` is a **means**: one declaration drives both test
  markers and generated documentation (`_array_api.py:907-918`). Its reader-facing
  ends are compact per-function checkmark tables and separate coverage pages.
- CuPy's comparison generator is a **means** to keep one huge API-coverage page
  fresh from installed modules; the per-function pages do not inherit its rows.
- NumPy's autosummary is a **means** to generate function pages from docstrings;
  the index stays a menu.

So the answer to "is capability generation a means rather than an end?" is
**yes**. It is a sound way to keep device facts, tests, and views from drifting.
The maintainer's concern is better read as a concern about the *end state of the
projection*: the current G4 output makes the generated matrix/audit the most
prominent and voluminous public content, and duplicates it across rustdoc and
book. Keep the ledger and generator; bound and diversify the views. If the
projection cannot stay concise, the right response is to change the projection
or pause the presentation gate — not necessarily to discard the ledger, and
certainly not to make the ledger's every field a public cell.

## 6. Does current G4 output have close precedent?

Short answer: **partial precedent for its parts, no close precedent for the
current whole.**

| G4 element | Closest ecosystem precedent | Assessment |
| --- | --- | --- |
| One source of truth generating several views (ledger → rustdoc, book, JSON) | SciPy `xp_capabilities` declaration → tests + docstring table + coverage tables; CuPy generator → comparison page; NumPy autosummary → per-function pages | Precedented and sound as a maintenance mechanism |
| Separate evidence/audit page with route/verification/evidence | No direct rendering precedent; SciPy shares declarations with tests, CuPy footnotes gaps | RSTSR-specific and legitimate; keep it distinct and evidence-first |
| Dense compatibility/coverage matrix | CuPy comparison (2,183 data rows), SciPy coverage (24 module tables, per-function checkmark tables) | Precedented as a separate artifact with short cells |
| Per-function support table | SciPy current-main `@xp_capabilities` dropdown: 5 library rows × 2 device columns, symbol/short-warning cells | Precedented when compact and generated |
| 10 concrete devices × 3 semantic forms with 100–334-char condition cells in rustdoc and the function-first book page | None found in sampled sources | No close precedent; the long-cell content belongs in audit/prose |
| Byte-identical matrix duplicated in rustdoc and book | Not observed; projects separate per-function support from coverage matrices | Avoidable duplication and drift risk; a consequence of projecting every ledger field everywhere |

The current G4 output is therefore not "unprecedented in kind" — it is a
standard capability-registry pattern projected at too granular a level. The
close precedent is for the *generation* and for *separate* matrices; the
unprecedented part is the density and placement of the condition prose.

## 7. Recommendation: bounded G4 presentation

No RSTSR files were edited; this section is advisory and stays within G4's
one-function-first-page + one-audit-page + JSON structure. It does not propose
G5/G7 expansion.

1. **Keep the ledger, JSON, and generator.** The full records in
   `capability/device-capability.json` (60,766 B) and the audit page are the
   right home for route, verification, evidence, lifecycle, gap reason, and full
   condition semantics. Capability generation should reduce drift between
   rustdoc, book views, and tests; it should not be judged by how many bytes it
   can publish in a function page.
2. **Make the public function-first page status-first.** Keep one public page
   (`reference/device-capabilities.mdx`) with per-function anchors for `eigh` and
   `eigvalsh`; keep its Forms table as the canonical call contract. In each
   device matrix, each cell should be a status plus only a short device/form
   exception (for example `conditional — no mutable view`,
   `conditional — 2-D tuple forms only`, `conditional — evd/gvd only`).
   State shared ownership/write-back/scratch, failure, diagonal, and driver
   behavior once in compact per-form notes below the matrix rather than repeating
   them in every applicable cell. Move route-selection, CI context gating,
   "shared CUDA source tree", and long audit prose to the audit/JSON. This keeps
   every behavior-changing caveat while making availability comparable across
   rows and cutting the 69% matrix share of the page.
3. **Make the rustdoc block the same concise projection.** The generated
   `# Device support` block should use the same status-first matrix and a short
   shared-conditions paragraph, plus links to the audit and JSON. Do not embed
   route/verification prose or the full condition glossary there; if
   self-containment requires a fact, state the common per-form condition once
   rather than in 10 cells. The 5.5 KB / 30-cell block is the part most likely to
   be perceived as "API reference bloat", and it is also the part with a clear
   compact precedent (SciPy's per-function table is ~0.9 KB and uses symbols).
   The G4 generation facts should keep the block deterministic and fresh; the
   block should remain small enough to read before the function's authored
   contract.
4. **Make the audit evidence-first and stop duplicating the API contract.**
   Keep the expanded evidence register (it is the audit's distinct value), but
   drop the repeated Forms tables and give main rows only Device / Status / Route
   / Verification / Evidence. Move gap reasons into a notes/gaps section or
   expandable detail, link condition IDs to the glossary or show short labels,
   and render long CI recipes as headed blocks or disclosures rather than
   multi-hundred-character bullets. The six 8-column tables can remain dense
   here; this is the precedented place for a large matrix, and G4's audit page
   is already separate from the function-first page.
5. **Do not split pages within G4.** The one-public-page constraint is compatible
   with per-function anchors; there is no evidence that two functions need
   separate public pages, and per-device pages would be G5+ work (and are
   explicitly outside G4's scope). The audit is the sanctioned second page; a
   third dense-matrix page should not be added in G4. If the matrix later grows
   beyond a screen, the ecosystem-precedented options are a dedicated comparison
   page (like CuPy) or the per-device pages described in `SYNTHESIS.md §7.5`,
   both of which are later-phase decisions. In G4, section-level structure and
   the audit/JSON split are sufficient.
6. **Directional caution (not a G4 scope change).** `SYNTHESIS.md §7.5` wants
   the book's primary device view to be device-first and the function × device
   matrix secondary. G4's pilot is function-first because it covers only two
   functions; that is defensible for the pilot, but the current 69%-matrix public
   page and 37.8 KB audit should not be allowed to define the eventual Reference
   IA. A bounded projection keeps the ledger available for later device-first
   views without making the matrix the book's main API content.
7. **Dense device matrices have precedent only as separate artifacts.** If the
   maintainer wants to retain the full long-cell matrix, retain it in the audit
   (or a later dedicated matrix view), not in the rustdoc and not as the body of
   the function-first page. The evidence does not support claiming that dense
   per-function device matrices are an ecosystem norm; it supports the opposite:
   compact per-function support plus separate coverage/audit matrices.

## 8. Limitations

- The sampled set is four projects available locally; PyTorch was inspected only
  as a bounded comparison, and JAX was not present locally. The conclusion is
  "not found in the sampled primary sources", not a claim about all numerical
  projects.
- Stable online pages can lag current main: SciPy's stable `eigh` page (1.18.0)
  does not yet show the per-function Array API table that main's decorator adds;
  the mechanism and compact table format were verified from source and from
  stable `logsumexp`. NumPy 2.5.2 / CuPy v14.3 checkouts align with the stable
  pages fetched.
- Source bytes are a proxy for article size. Hidden doctest lines are removed
  for RSTSR visible sizes; link markup and HTML wrappers are not fully rendered
  away. Rendered "article text" chars reported for online pages exclude
  navigation and scripts but are not identical to source bytes.
- RSTSR G4 is uncommitted; `git status` in the allowed paths shows the new files
  and generated blocks. No RSTSR file was edited for this report.

## 9. Evidence index (primary-source paths and line ranges)

Paths are relative to `/home/a/Git-Others/` for the first four projects and
`/home/a/rstsr_pack/rstsr/` for RSTSR.

NumPy:

- `numpy/doc/source/reference/routines.linalg.rst:1-158` (index; backend
  paragraph `:8-31`; autosummary groups `:50-138`; 46 entries)
- `numpy/numpy/linalg/_linalg.py:1270-1365` (`eigvalsh`; docstring `1271-1342`;
  LAPACK note `:1314`), `:1514-1657` (`eigh`; docstring `1515-1636`; LAPACK
  note `:1567-1568`)
- `numpy/doc/source/conf.py:449`; `numpy/.gitignore:108` (generated pages)
- `numpy/doc/source/reference/array_api.rst:1-78`
- Official: <https://numpy.org/doc/stable/reference/routines.linalg.html>,
  <https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html>

CuPy:

- `cupy/docs/source/reference/linalg.rst:1-103` (33 entries; NumPy hint `:6`)
- `cupy/cupy/linalg/_eigenvalue.py:224-271` (`eigh`; docstring `225-255`;
  warning `247-254`), `:318-357` (`eigvalsh`; docstring `319-343`; warning
  `335-342`)
- `cupy/docs/source/reference/comparison.rst:1-9`;
  `cupy/docs/source/_comparison_generator.py:54-109,127-145,147-342`;
  `cupy/docs/source/conf.py:41-43`; `cupy/docs/source/reference/index.rst:32`
- `cupy/docs/source/install.rst:1-75`;
  `cupy/docs/source/user_guide/compatibility.rst:1-150`;
  `cupy/docs/source/user_guide/difference.rst:1-189`;
  `cupy/docs/source/reference/array_api.rst:1-13`
- Official: <https://docs.cupy.dev/en/stable/reference/linalg.html>,
  <https://docs.cupy.dev/en/stable/reference/generated/cupy.linalg.eigh.html>,
  <https://docs.cupy.dev/en/stable/reference/comparison.html>

SciPy:

- `scipy/scipy/linalg/__init__.py:1-228` (97 autosummary entries; eigenvalue
  section `:58-72`); `scipy/doc/source/reference/linalg.rst:1-4`
- `scipy/scipy/linalg/_decomp.py:307-647` (`eigh`; decorator `:307`; docstring
  `311-474`; driver `:374-380`; Notes `:405-442`), `:931-1052` (`eigvalsh`;
  decorator `:931`; docstring `935-1046`)
- `scipy/scipy/_lib/_array_api.py:726-746` (`_XPSphinxCapability`; 20-char
  warning cap `:739`), `:819-872` (`_make_capabilities_note`), `:875-999`
  (`xp_capabilities`; docstring effect `:907-918`; Notes append `:984-987`)
- `scipy/doc/source/reference/array_api.rst:1-336` (coverage `:195-325`)
- `scipy/doc/source/reference/array_api_modules_tables/linalg.rst` (520 B;
  CPU/GPU/JIT directives) and 23 sibling wrappers
- `scipy/doc/source/array_api_capabilities_table.py:64-151`;
  `scipy/scipy/_lib/_array_api_docs_tables.py:1-304`
- Official: <https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigh.html>,
  <https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.logsumexp.html>,
  <https://docs.scipy.org/doc/scipy/reference/linalg.html>

PyTorch:

- `pytorch/docs/source/linalg.md:1-143` (`eigh` at `:48`);
  `pytorch/docs/source/cuda.md` (19,847 B); `pytorch/docs/source/mps.md`
  (1,380 B)
- Official: <https://docs.pytorch.org/docs/2.16/generated/torch.linalg.eigh.html>

RSTSR:

- `rstsr-linalg-traits/src/docs/eigh.md:1-361` (sections `1-38`, `39-68`,
  `69-82`, `83-221`, `222-259`, `260-288`, `289-322`, `323-343`, `344-361`)
- `rstsr-linalg-traits/src/docs/eigvalsh.md:1-290` (sections `1-42`, `43-70`,
  `71-83`, `84-168`, `169-208`, `209-219`, `220-250`, `251-272`, `273-290`)
- `rstsr-linalg-traits/src/docs/generated/eigh-device-support.md:1-20`;
  `rstsr-linalg-traits/src/docs/generated/eigvalsh-device-support.md:1-20`
- `book/docs/reference/device-capabilities.mdx:1-99` (devices `16-31`; `eigh`
  `33-60`; `eigvalsh` `62-89`; snapshot/links `91-99`)
- `book/docs/reference/capability-audit.mdx:1-231` (eigh `57-112`; eigvalsh
  `114-169`; conditions `171-212`; evidence `214-225`)
- `capability/device-capability.json` (60,766 B)
- Context: `rstsr-improve-trajectory/2026-12-16-doc-harness-research/SYNTHESIS.md`
  (`§1` capability/views at lines 54–57; Layer 2 at 777–820; device-first at
  823–847; surface ownership around 210–230)
- Review context: `rstsr-improve-trajectory/2026-12-17-docs-revamp/G4-READABILITY-REVIEW.md`
  (same finding: matrices dominated by repeated conditions; audit mixes evidence
  with API prose)

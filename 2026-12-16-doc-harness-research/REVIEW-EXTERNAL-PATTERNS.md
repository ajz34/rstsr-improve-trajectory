# Review: external patterns for RSTSR's “Reference → Device support” pilot

**Access date:** 2026-12-17. **RSTSR reviewed:** `~/rstsr_pack/rstsr`, branch
`261216/docs-revamp`, HEAD `3db63496090091c176836ef975bc1e2845ac5f19`
(workspace `0.11.0-alpha.1`). No RSTSR or reference checkout was modified.

This report separates **observations** from **recommendations**. Its question is
whether a book section called *Reference → Device support* is a sound
information-architecture choice, how other libraries present per-API
device/backend facts and detailed API docstrings, and whether the
`eigh`/`eigvalsh` pilot justifies the detail now present on every page.

## Sources inspected

All local sources were read on 2026-12-17. Codes used in citations are defined
here; `PATH:LINE` citations are to those checkouts.

| Code | Source and snapshot | Primary material read |
| --- | --- | --- |
| `NUMPY:` | `~/Git-Others/numpy` @ `48fecee545` (2.5.2 release prep) | `doc/source/index.rst`, `reference/index.rst`, `reference/array_api.rst` |
| `SCIPY:` | `~/Git-Others/scipy` @ `791ccf2df0` | `doc/source/index.rst`, API and Array API docs, `scipy/_lib/_array_api.py`, table generator |
| `CUPY:` | `~/Git-Others/cupy` @ `8f7a35d16a` | `docs/source/index.rst`, `install.rst`, API reference, `cupy/linalg/_eigenvalue.py` |
| `PT:` | `~/Git-Others/pytorch` @ `d3c95b8` (sparse checkout), plus stable-docs captures under `scratch/pytorch-docs/` | `docs/source/index.md`, `linalg.md`, `torch/_torch_docs.py`, generated API captures |
| `XTENSOR:` | `~/Git-Others/xtensor` @ `eb899eab` | `docs/source/index.rst`, `numpy.rst`, `related.rst` |
| `NDARRAY:` | `~/Git-Others/ndarray` @ `53df84a` | `README.rst`, `src/lib.rs`, `src/linalg/impl_linalg.rs` |
| `NUMSHARP:` | `scratch/numsharp-docs/repo` (mirror of `686d0e6d`) | coverage/compliance pages, navigation |
| `NUMSHARP-SITE:` | `scratch/numsharp-docs/site` (published-page captures) | coverage dashboard |
| `RSTSR:` | `~/rstsr_pack/rstsr` @ `3db63496` | `book/docs/reference/device-support/`, generated API/device docs, policy files |

External web source: the PyTorch 2.15 `torch.linalg.eigh` page,
<https://docs.pytorch.org/docs/2.15/generated/torch.linalg.eigh.html>, accessed
2026-12-17. Local captures are marked as such where used.

## Observations

### 1. Reference, learning, and capability lookup are separate surfaces

In every examined project with a narrative site, the API Reference is a
full-API destination, while learning material and device/backend explanations
sit elsewhere.

- **NumPy** has top-level “User Guide” and “API reference” entries
  (`NUMPY:doc/source/index.rst:7-15`). The reference states, “This reference
  manual details functions, modules, and objects included in NumPy, describing
  what they are and what they do. For learning how to use NumPy, see the
  complete documentation” (`NUMPY:doc/source/reference/index.rst:12-14`).
  NumPy is CPU-only, and the Array API compatibility page is filed under
  “Other topics”, not as a device view
  (`NUMPY:doc/source/reference/index.rst:52-58`; `NUMPY:doc/source/reference/array_api.rst:1-14`).
- **SciPy** similarly separates the User Guide card (“background information
  and explanation”) from the API Reference card (“describes how the methods
  work and which parameters can be used”) (`SCIPY:doc/source/index.rst:31-54`).
  Its reference index opens with the complete submodule list
  (`SCIPY:doc/source/reference/index.rst:10-17`). Array API support is
  documented in the developer guide, with the explicit scope note “still
  experimental … Only a small part of the public API is covered right now”
  (`SCIPY:doc/source/dev/api-dev/array_api.rst:6-13`).
- **PyTorch** has top-level User Guide, Reference API, and Developer Notes
  (`PT:docs/source/index.md:22-30`). Device semantics are Notes; per-item device
  facts live in API entries.
- **CuPy** separates overview, installation, User Guide, and API Reference
  (`CUPY:docs/source/index.rst:7-13`). Runtime/platform limitations live in the
  installation docs, and an API parity comparison is one entry in the API
  reference (`CUPY:docs/source/reference/comparison.rst:1-9`).
- **xtensor** uses Installation / Usage / Quick Reference / API Reference /
  Developer Zone / Miscellaneous (`XTENSOR:docs/source/index.rst:47-110`). BLAS
  functionality belongs to a separate project, `xtensor-blas`, and is noted in
  the NumPy-comparison page rather than being a backend section of the API
  reference (`XTENSOR:docs/source/numpy.rst:775-782`;
  `XTENSOR:docs/source/related.rst:312-321`).
- **Rust ndarray** has no narrative site at all; rustdoc is the reference and
  the README carries the optional-BLAS setup (`NDARRAY:src/lib.rs:94-100`;
  `NDARRAY:README.rst:94-120`).
- **NumSharp** has separate top-level API reference, coverage dashboard, and
  test-oracle dashboard entries (`NUMSHARP:docs/website-src/docs/toc.yml:99-112`).

RSTSR's new `book/docs/reference/` directory contains only the
`device-support/` subtree, and the sidebar is filesystem-generated
(`RSTSR:book/docs/reference/_category_.json`; `RSTSR:book/sidebars.js:19`).
The index itself correctly opens with “the RSTSR `eigh`/`eigvalsh` capability
ledger” and states the scope and review state
(`RSTSR:book/docs/reference/device-support/index.mdx:16-31`). The API remains
separate on docs.rs. Thus the split between learning material and a generated
capability lookup is right, but the new *Reference* category is currently a
two-function capability slice with no Reference landing page or API map.

### 2. Per-API and cross-cutting device facts: function-first, not device-first

The examined sources put a function's backend support beside the function, and
put device-wide explanation in cross-cutting pages. I found no example of
per-device capability pages serving as the primary public lookup.

- **SciPy** generates per-function capability tables into the function's
  docstring Notes. The decorator stores capability metadata, injects a compact
  “Library × CPU/GPU” table, and links to the developer guide
  (`SCIPY:scipy/_lib/_array_api.py:858-907`, `991-1001`). I also found that the
  same metadata drives pytest skip/xfail marks via `make_xp_test_case`
  (`SCIPY:scipy/_lib/_array_api.py:1013-1023`) — one declaration, two consumers.
  The tables are inserted only for decorated functions; the scope page says
  only a small part of the API is covered and “Additional caveats may be listed
  in the docstring of the function”
  (`SCIPY:doc/source/dev/api-dev/array_api.rst:6-13`, `106-112`). At module
  level, generated tables are split by CPU, GPU, and JIT
  (`SCIPY:doc/source/dev/api-dev/array_api_modules_tables/linalg.rst:1-29`;
  `SCIPY:doc/source/array_api_capabilities_table.py:95-120`). The unit is
  function × backend/device, not device-first.
- **NumSharp** makes the same choice at dashboard scale. Its coverage dashboard
  is function- and catalog-oriented, has an explicit “Dashboard scope” switch,
  and says “API presence is not a blanket edge-case, dtype, layout, or signature
  parity claim”; “oracle-verified” is defined separately
  (`NUMSHARP-SITE:docs_coverage-support-dashboard.html.html:485`, `492-498`).
  The compliance page separates three questions—API present, behavior matches,
  optional backend needed—and lists the functions that require OpenBLAS,
  including `eigh` and `eigvalsh`
  (`NUMSHARP:docs/website-src/docs/compliance.md:8-16`, `495-525`).
- **PyTorch** has targeted per-operation device caveats, not a device-support
  registry. `cholesky_ex` says CUDA synchronizes only when `check_errors=True`
  and carries an experimental warning
  (`scratch/pytorch-docs/md-generated_torch.linalg.cholesky_ex.md:27-33`).
  `median` warns that the returned indices are device-specific
  (`PT:torch/_torch_docs.py:7432-7437`). The stable `eigh` page has CUDA
  synchronization and CUDA-version crash warnings, plus a note that different
  hardware/software may compute different eigenvectors; it never states which
  devices support the operation (<https://docs.pytorch.org/docs/2.15/generated/torch.linalg.eigh.html>,
  accessed 2026-12-17). Device semantics are in Notes such as CUDA semantics,
  and device modules are their own API references (`PT:docs/source/linalg.md`;
  `PT:docs/source/notes.md`).
- **CuPy** keeps platform limitations in `install.rst`, where the ROCm section
  lists “not yet supported” features including `cupy.linalg.eigh`
  (`CUPY:docs/source/install.rst:492-509`). Its `eigh` docstring warns only
  about cuSOLVER input-condition results and links to NumPy
  (`CUPY:cupy/linalg/_eigenvalue.py:247-254`), and is silent on HIP; the
  implementation routes batches and HIP through `cupyx.cusolver.syevj`
  (`CUPY:cupy/linalg/_eigenvalue.py:267-268`). The cross-cutting page, the API
  docstring, and the code therefore do not tell the same device story.
- **ndarray** documents optional BLAS as a feature-wide configuration and adds
  one conditional note to affected functions: “If enabled, uses blas `dot` …”
  and “If enabled, uses blas `gemm` …”
  (`NDARRAY:README.rst:94-120`; `NDARRAY:src/linalg/impl_linalg.rs:64-66`,
  `628-631`). It has no per-backend pages.
- RSTSR instead makes per-device pages primary and the function × device index a
  small secondary status table (`RSTSR:book/docs/reference/device-support/index.mdx:93-104`;
  policy at `RSTSR:rstsr-agents/skills/book-doc-conventions/SKILL.md:159-160`).
  The index is function-first and readable. The device pages, however, carry
  full per-form coverage, conditions, routes, evidence, and manual logs. Only
  CPU BLAS has a real within-class function variation (KML's stacked
  `eigvalsh` refusal), while Serial has no `eigh`/`eigvalsh` implementor at all
  (`RSTSR:book/docs/reference/device-support/index.mdx:116-123`).

### 3. Detail on API pages and in rustdoc

The external API pages are detailed about contract, but selective and local
about devices. None of the inspected API docstrings contained a per-form ×
per-backend support matrix or CI-level verification claims.

- SciPy's generated capability block is a small, collapsed dropdown inserted
  into function Notes (`SCIPY:scipy/_lib/_array_api.py:881-903`); the detailed
  explanation/coverage is elsewhere. No verification level is displayed.
- PyTorch's device statements are behavior-changing caveats: CUDA
  synchronization, a CUDA-version crash, eigenvector non-uniqueness across
  hardware/software. These sit next to the contract and are not a support
  declaration (<https://docs.pytorch.org/docs/2.15/generated/torch.linalg.eigh.html>).
- CuPy's local caveat is the cuSOLVER warning
  (`CUPY:cupy/linalg/_eigenvalue.py:247-252`).
- ndarray's note is one conditional sentence per affected function.
- The closest analogue to RSTSR's verification field is NumSharp's
  “oracle-verified” evidence label, which lives in the coverage dashboard and is
  explicitly distinguished from API availability
  (`NUMSHARP-SITE:docs_coverage-support-dashboard.html.html:498`).
  PyTorch's “Stable/Unstable” labels are release-stability labels, not runtime
  verification (`PT:docs/source/index.md:13-20`); SciPy's “experimental” is
  also a maturity scope label, not a CI tier.

RSTSR's generated API block is already summary-first: a 5-row table and four
notes, 18 lines in total (`RSTSR:rstsr-linalg-traits/src/docs/eigh.md:49-66`).
Its size is not the problem. Two details remain heavier than the external
pattern: the notes carry internal routing strings (`cusolverDnXsygvd`,
“typed `sygvd` path”) and CI-tier explanations (“host-CI-only and compile-only
CI are not runtime evidence”), and `runtime-CI`/`runtime-manual` tokens have no
legend on the docs.rs page. Conversely, a behavior-changing fact present on the
HIP book page—complex-diagonal canonicalization
  (`RSTSR:book/docs/reference/device-support/hip.mdx:81`)—is absent from both
  API documents. That is the kind of fact for which external pages provide a
  local warning; CI provenance is not.

### 4. The pilot's present detail load

For two public functions, the English device-support pages total 1,113 lines
(`RSTSR:book/docs/reference/device-support/*.mdx`): Serial 122, Faer 169, CUDA
198, HIP 199, CPU BLAS 294, index 131. The Serial page—whose only substantive
fact is that no `eigh`/`eigvalsh` implementation exists—still repeats all nine
form rows, nine per-form condition bullets, nine evidence-coverage bullets, and
the API-trait source register (`RSTSR:book/docs/reference/device-support/serial.mdx:16-32`,
`36-95`, `97-122`). Across the device pages, the universal shape, layout, dtype, and
  ownership sentences recur per device: “Shape: 2-D and stacked operands” appears
  on four pages, the layout/dtype bullets on all four implemented-device pages,
  and the `Ownership:` label appears seven times each on the CPU-BLAS, CUDA, and
  HIP pages (four times on Faer). The book evidence lists are repeated per page
  rather than centralized.

External patterns are scoped at the point of use and scaled by data:
SciPy's "only a small part" note, NumSharp's per-view “Dashboard scope” switch,
and CuPy's explicit per-platform “not yet supported” list. SciPy shows only a
compact capability table on a function page, not the evidence register;
NumSharp centralizes evidence in an analytical dashboard. CuPy also supplies a
  counterexample to hand-maintained cross-cutting device lists: its install page
  names `eigh` as unsupported on ROCm while the function's code routes HIP
  through `syevj` and its docstring mentions only cuSOLVER (citations above).

RSTSR mitigates drift by generating both pages and API blocks from one ledger,
which is stronger than these examples. But generation does not remove the
reader-facing duplication or the implication of completeness.

## Recommendations

**Assessment.** The split is sound in principle: the per-item contract belongs
on docs.rs, and generated device facts are a legitimate reference lookup. The
first-slice presentation is not yet a good IA: an unqualified *Reference*
category contains only a two-function, device-first subtree; the device pages
restate the API's universal contract and carry audit material; and the pilot
does not establish that this depth belongs on every future page. What is
externally supportable is (a) a scoped, function-first capability lookup and
(b) separate device explanation pages, not device-first capability pages as the
primary reference.

### Borrow

- The **reference/learning split and its assumption of concepts** explicitly
  stated by NumPy and SciPy (citations above). Do not ask the reference to teach
  the device model.
- **One capability declaration driving both documentation and tests**: SciPy's
  `xp_capabilities` metadata feeds its function tables and pytest marks
  (`SCIPY:scipy/_lib/_array_api.py:991-1001`, `1013-1023`). RSTSR's ledger is
  the analogous asset; keep the public projections strictly derived.
- **Separating API availability, behavioral evidence, and backend need**:
  NumSharp's three-question page is the closest model for RSTSR's status /
  verification / requirements split (`NUMSHARP:docs/website-src/docs/compliance.md:8-16`).
- **Targeted, behavior-level device caveats on API pages** (PyTorch's CUDA
  synchronization/crash warnings, CuPy's cuSOLVER warning, ndarray's optional
  BLAS note), including ownership/failure/result differences a caller must act
  on.
- **Scope statements at the point of use**: SciPy's experimental-scope note and
  NumSharp's dashboard-scope control are better placed than a scope statement
  only on an index page.

### Adapt

- **Fix the Reference frame before deepening the pilot.** Either add a minimal
  Reference landing page that points to the exact-version docs.rs API map /
  `api_specification`, the Array API page and the NumPy–RSTSR cheat sheet, or
  keep the device-support pages under a clearly scoped label until that landing
  exists. Put “`eigh`/`eigvalsh` pilot” in navigation, page titles, and the
  first paragraph, not only in the index's scope list.
- **Make function × device (and form where needed) the primary capability
  view.** The current index already has a compact status-only version; extend
  that into the generated lookup. Keep per-device pages as secondary
  device-semantics/requirements pages that link to the function facts. If the
  project retains device-first pages as primary, make them delta-only and name
  the covered API family in the heading; the external evidence does not show
  device-first capability indexes as a user-facing primary surface.
- **Make per-device content proportional to variation.** Serial's page can be a
  short statement plus a link to the index. Faer needs its missing-form deltas.
  CPU BLAS needs the KML exception and per-backend verification summary. CUDA
  and HIP need runtime/policy/result caveats. Do not repeat universal shapes,
  layouts, dtypes, and ownership per device; those belong once in the API
  overload/parameter/contract sections.
- **Move the evidence register and manual command logs to one generated
  evidence page (developer/audit area) or the JSON**, referenced from the user
  pages. This preserves the project's transparency without turning every
  device page into an audit report. The two-function pilot can validate the
  ledger schema and renderers without publishing the full audit detail in every
  user page.
- **Keep rustdoc summary-first, but adjust content**: retain the compact table
  and caller-facing exceptions; drop solver-route strings and CI-tier
  explanations from the API block into the book/JSON; keep or add
  behavior-changing facts such as HIP complex-diagonal canonicalization if they
  affect the contract; and define `runtime-CI`/`runtime-manual` etc. with a
  short legend or stable link rather than leaving the tokens bare.
- **Do not generalize the depth from the pilot.** SciPy's capability tables are
  selective and SciPy's scope page says the support is experimental and only a
  small part of the API; PyTorch attaches device caveats only where behavior
  differs. RSTSR should continue requiring the generated block only for APIs
  whose ledger records exist (the existing binding-on-touch rule is aligned),
  and should not infer that every full-tier anchor needs the same form-level
  detail. Use the pilot to prove the schema and scale properties.

### Avoid

- An unqualified top-level **Reference** section whose only content is a
  two-function capability slice and which lacks a landing page linking the full
  API.
- **Device-first capability pages as the sole primary user view**, and pages
  titled only “Serial”, “Faer”, etc. when their content covers one function
  family.
- **Restating the universal API contract on every device page** and carrying
  per-page evidence/audit payloads; this is where the pilot's 1,113 lines for
  two functions become a template that will not scale.
- **Putting CI/runtime provenance in API docstrings** by default. External
  projects display support and relevant caveats there, but not test-level or
  host/version provenance; NumSharp's evidence label belongs to its coverage
  dashboard.
- **Hand-maintained cross-cutting backend explanations** that can diverge from
  source and from the function page, as in CuPy's ROCm `eigh` discrepancy.
- Treating functions outside the ledger as “not implemented”. RSTSR's current
  scope statement says the opposite; the navigation and page framing must not
  undo that distinction.

**Bottom line for the pilot.** A `eigh`/`eigvalsh` pilot is enough to settle the
ledger schema, generation, and a function-first public lookup. It is not enough
to justify a device-first top-level Reference, 100-plus-line per-device pages,
repeated evidence registers, or exhaustive device sections on every API page.
Publish the smallest surface that answers “does this form work on this device,
and what evidence exists for that claim?”, and let the linked book/JSON carry
the audit detail.

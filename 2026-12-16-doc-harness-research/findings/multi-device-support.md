# Multi-device support in RSTSR documentation — findings and deliverable design

Scope: the device-support question for RSTSR user pages and API pages. This file
compares how PyTorch, CuPy, JAX (docs only), SciPy, NumPy, Array API/DLPack,
xtensor, ndarray, and (where reachable) NumSharp present device/backend
capabilities, and turns the comparison into concrete document models for RSTSR.
It complements the per-library findings in this directory: IA and general page
anatomy are covered there; this file concentrates on device facts and on the
function × backend / backend × function views RSTSR needs.

Method: static reading of the RSTSR checkout at commit
`ee3caaab5c7c8d9d8df8fe1d2a64ae7722bf437c` (version `0.11.0-alpha.1`,
2026-12-16) and of the reference checkouts listed in §10; web pages accessed
2026-12-16. **No build, test, or GPU command was run for this report.** All
runtime and CI statements are statements about source code and workflow
definitions, not observed executions. "Proposed" labels mark design proposals,
not current facts.

Citation shorthand: `RSTSR:<path>:<line>` is a path in the RSTSR checkout at the
commit above; `PT:` is the PyTorch checkout at `d3c95b8`; other library prefixes
are defined in §10. Line numbers are from those snapshots.

## Deliverable map

| Requested deliverable | Where answered |
| --- | --- |
| Device model and vocabulary (family, runtime device, backend library, dispatch, build feature, capability mode) | §3.2 (Table 3-A), identity semantics in §3.3 |
| Distinguish callable/fallback, specialized, verified | §3.4 (axes), §4.5 (doc wording), §6.3–§6.4 (reverse-page fields), §8.3 (ledger fields) |
| Function × backend index | §6.3, sample Table 6-B; static seed inventory in §6.2 |
| Reverse backend page | §6.3–§6.4, template Table 6-C and context list |
| Docs.rs constraint: the API page read alone | §4.2–§4.6 |
| `# Device support` API section: when/where/what | §4.1–§4.7, example E4-1 |
| Human-readable and machine-readable tables; table context | §6.1–§6.7 |
| Row/column-major order kept separate from device support | §3.5, §6.5 |
| Wording rules for support claims | §7 |
| Source of truth, CI/evidence model, anti-drift | §8.2, §8.5, §9.4–§9.6 |
| AI-agent affordances / capability record | §8.3–§8.7 |
| Borrow / adapt / do not copy | §9.1–§9.3 |

---

## 1. Snapshot

| Item | Value |
| --- | --- |
| RSTSR source | `/home/a/rstsr_pack/rstsr`, commit `ee3caaab5c7c8d9d8df8fe1d2a64ae7722bf437c`, version `0.11.0-alpha.1`, 2026-12-16; worktree clean |
| Published user docs | Docusaurus book at <https://restgroup.github.io/rstsr/>; sources in `RSTSR:book/docs/` |
| Published API docs | rustdoc on docs.rs; measured page snapshot is `rstsr 0.10.4` (`https://docs.rs/rstsr/latest/`), while the local source is `0.11.0-alpha.1` |
| Docs.rs build of the facade | `features = ["default", "openblas", "linalg", "sci", "tblis", "dlpack"]`, no CUDA features, because docs.rs has no CUDA toolkit and cudarc's build script needs `CUDARC_CUDA_VERSION` or nvcc (`RSTSR:rstsr/Cargo.toml:132-136`) |
| Docs.rs build of `rstsr-cuda` | separate crate page; `features = ["docs", "cutensor"]` (`RSTSR:crates-device/rstsr-cuda/Cargo.toml:123-124`), with `docs = ["cuda-12060"]` (`:49`) |
| Book versioning | no `versions.json` / `versioned_docs`; per-page `rstsr_meta.rstsr_version` is optional and manually maintained (`RSTSR:book/dev/doc-guide.mdx:38-59`) |
| Documentation policy | rustdoc policy binds `rstsr-core` only (`RSTSR:rstsr-agents/skills/api-doc-conventions/SKILL.md:36-37`); it has no device-support section and no guidance for device/`rstsr-linalg-traits` crates |
| CI policy | tier model in `RSTSR:rstsr-agents/rules/testing.md:70-88`; verification map in Table 6-D (§6.3) |
| Current capability facts | no public machine-readable device matrix; user-facing claims live in hand-written book pages, the readme table, crate-root docs, and device test READMEs |

### 1.1 Why this file exists

RSTSR has an unusual combination: a tensor's device is a Rust type parameter;
the same public function is implemented separately for each device family; and
runtime availability depends on Cargo features, linked/loaded libraries,
hardware, runtime flags, and thread/order state. The current docs contain both
accurate per-crate material (the CUDA crate's coverage table, absence list, and
numerical tiers; the OpenBLAS crate's runtime compatibility matrix) and
out-of-date summary prose in the book and readme. The example below is enough to
show why device facts need a single audited source, rather than another
hand-written table.

**Observed drift at the snapshot (static evidence; no runtime claim):**

1. `RSTSR:book/docs/for-numpy.mdx:37` lists only `DeviceFaer`,
   `DeviceOpenBLAS`, and `DeviceCpuSerial` as implemented devices. The readme
   table in the same repository lists OpenBLAS, MKL, BLIS, AOCL, KML, and CUDA
   (`RSTSR:readme.md:41-50`), and device crates exist for all of them.
2. The same book page has a footnote saying Faer generalized diagonalization is
   not available (`RSTSR:book/docs/for-numpy.mdx:43`). The checkout has Faer
   implementations for generalized `eigh` (`RSTSR:rstsr-linalg-traits/src/faer_impl/eigh.rs:74-126,
   302-350`) and Faer tests called in CI
   (`RSTSR:rstsr-linalg-traits/tests/test_faer_func/func_f64.rs:571`,
   `RSTSR:.github/workflows/tier1-linalg-traits.yml:38`). The cheat-sheet info
   box repeats the older claim (`RSTSR:book/docs/numpy-cheatsheet.mdx:451-453`).
3. `RSTSR:book/docs/why-rstsr.mdx:64` describes three CPU backends and says GPU
   backends are something to implement in the future; CUDA now exists
   (`RSTSR:crates-device/rstsr-cuda/src/lib.rs:1-11`). The same page's only
   device-scope claim is older than the current workspace.
4. `RSTSR:readme.md:31-32` still says "We will try to support CUDA and HIP in
   near future", while `RSTSR:readme.md:50` lists CUDA and
   `RSTSR:crates-device/rstsr-cuda/` exists. The table header says "Supported
   devices (backends)", collapsing device family, device type, and backend
   library into one label.
5. All four key legacy book pages carry `rstsr_version: "0.3.5"`
   (`RSTSR:book/docs/for-numpy.mdx:5`, `numpy-cheatsheet.mdx:5`,
   `order-issue.mdx:5`, `why-rstsr.mdx:5`). The metadata mechanism exists and is
   recommended (`RSTSR:book/dev/doc-guide.mdx:49-59`) but did not keep these
   pages current.
6. The CUDA einsum documentation says the `is_available` probe is wrapped in
   `catch_unwind` because `is_available` also panics when libcuda is missing
   (`RSTSR:crates-device/rstsr-cuda/src/einsum/doc.md:23,35`). In the same
   checkout, `registry::device_count` catches an unwind around
   `CudaContext::device_count` and returns 0, and `is_available` is
   `device_count() > 0` (`RSTSR:crates-device/rstsr-cuda/src/registry.rs:133-143`).
   The source-level behavior and the prose disagree; this is unresolved (see
   §10.3). Do not copy either sentence into a new concept page before checking
   on hardware.
7. The CUDA crate's `Absent, and why` section is introduced as "deliberate, not
   pending" but says the remaining linalg entries are "not translated yet"
   (`RSTSR:crates-device/rstsr-cuda/src/lib.rs:91-103`). Those are different
   statuses and should be different machine states.
8. The user-facing `rt::linalg::eigh` (and its siblings) has no docstring at
   this checkout: the free functions are macro-generated without documentation
   (`RSTSR:rstsr-linalg-traits/src/traits_def.rs:12-130`), and the policy does
   not bind this crate. The docs.rs 0.10.4 page confirms the outcome: signature,
   feature badge, and nothing else
   (<https://docs.rs/rstsr/latest/rstsr/prelude/rstsr_funcs/linalg/fn.eigh.html>,
   accessed 2026-12-16).

The first seven points are not a request to rewrite history; they are evidence
that a generated/validated support artifact is warranted, and that support
statements need an evidence/version tag. The eighth point means that the very
pages where device support is most necessary currently have no device contract
at all.

### 1.2 Existing good models in the repository

The CUDA crate-root documentation is the strongest existing device document:
it has a family coverage table (`RSTSR:crates-device/rstsr-cuda/src/lib.rs:77-89`),
a categorised absence list with reasons (`:91-111`), numerical guarantee tiers
(`:113-149`), failure-reporting semantics (`:155-171`), and sample commands to
run host tests and hardware tests (`:173-181`). It separates "what is
implemented" from "what is absent and why" and from "what numerics are
promised." It also calls out runtime conditions that a feature list cannot
express (cuTENSOR is dlopened; entries decline without it; no fallback engine).

The OpenBLAS crate readme is a strong model for the runtime/link side of a CPU
backend: it states that linkage is not automatic, walks through the OpenMP
runtime requirement, and gives a compatibility matrix scoped to OpenBLAS
0.3.34 on Linux/GNU
(`RSTSR:crates-device/rstsr-openblas/readme.md:33-75`). These two crate documents
are better sources of truth than the book's summary rows, but they are still
hand-written and can drift (the einsum `is_available` sentence is an example).

### 1.3 Constraints that shape the design

- **Compile-time type-level device.** RSTSR has no unified device-family abstraction or
  cross-device availability registry. Devices are concrete types implementing shared traits
  (`RSTSR:rstsr-core/src/storage/device.rs:3-9,217`);
  `RSTSR:rstsr-core/src/lib.rs:41-49` aliases `DeviceCpu` to `DeviceFaer` or
  `DeviceCpuSerial` depending on `faer_as_default`. A function's device support
  is therefore partly a trait-impl fact, which is only visible to rustdoc if the
  relevant feature set was built.
- **Docs.rs builds a subset of the workspace.** The facade page cannot contain
  CUDA types, MKL/BLIS/AOCL/KML/Accelerate types, or their impls. The
  feature badge on the linalg module ("Available on crate feature `linalg` only")
  observed on docs.rs explains only the facade feature gate. It does not say
  which device crates implement the function, nor whether the vendor library is
  loadable at runtime. Feature badges are useful but insufficient.
- **Runtime conditions are real and local.** CUDA linalg requires cuSOLVER;
  cuTENSOR contractions require `libcutensor` and have no fallback engine
  (`RSTSR:crates-device/rstsr-cuda/src/lib.rs:88,100-103`); BLAS drivers rely on
  linked native libraries, and OpenBLAS may require an OpenMP runtime
  (`RSTSR:crates-device/rstsr-openblas/readme.md:33-50`). A capability matrix
  that says only "CUDA: yes" would be false or misleading for many functions.
- **Order is a separate axis.** The device default order is part of the device
  value and affects creation, broadcasting, reshape copies, iteration, and
  flattened order (`RSTSR:rstsr-core/src/docs/order_semantics.md:1-45`;
  compile-time initial default in `RSTSR:rstsr-common/src/flags.rs:58-66`). It is
  not a backend capability. Device support tables must not multiply rows or
  columns by order.

---

## 2. Information architecture

### 2.1 Where the compared libraries put device information

| Library (snapshot) | Where device/backend facts live | Granularity | Teaching device-agnostic use? |
| --- | --- | --- | --- |
| PyTorch (`PT:`, docs 2.15 stable) | `torch.device` concept page, per-backend modules (`torch.cuda`, `torch.xpu`, `torch.mps`, `torch.mtia`), notes/UUID guides, `torch.accelerator` layer; per-op notes in generated pages | device type + ordinal; backend module; per-op caveat in prose | yes: "Device-agnostic code", `torch.accelerator` APIs, and device-specific API modules; availability split into `is_built()` / `is_available()` |
| CuPy (`CUPY:`) | overview/install limitations, device-management reference (`cupy.cuda.Device`, streams, memory), per-op notes, "Differences from NumPy", interoperability guide, `cupy.show_config()` | CUDA vs ROCm; per-routine capability/availability helper tables in code | implicitly via NumPy-compatible code; device-agnostic idiom assumes NumPy API but GPU backend |
| JAX (docs, web-only) | `jax.devices(backend)`, device objects, per-op notes ("CPU only", "CPU and GPU"), glossary, DLPack page | XLA backend platform (cpu/gpu/tpu) + concrete device; per operation | partially; backend selector and device list, but support caveats are local to operation pages |
| SciPy (`SCIPY:`) | Array API capability tables per module and function, plus per-function docstring notes; generated at doc build from `xp_capabilities` metadata; plus solver-capability tables | array library × CPU/GPU/JIT/lazy, not concrete device model | table says experimental support and advises setting the env; no unified "device-agnostic" guide |
| NumPy (`NPY:`) | Array API interop docs, `from_dlpack`/`to_device`/`device="cpu"`; no multi-device reference | only "cpu" | no |
| Array API (`ARRAYAPI:`) | design topic on device support: `device`, `to_device`, `devices`, three methods and device-object semantics; local control; no universal Device object; cross-library device identity out of scope | abstract device object / device types | standard-level semantics, implementation-defined mapping |
| DLPack (`DLPACK:`) | `DLDevice { device_type, device_id }` C enum (many device types), Python spec `from_dlpack`/`__dlpack__`/`__dlpack_device__`, cross-device copy semantics | protocol-level device descriptor | consumer must state supported subset and copy semantics |
| xtensor (`XTENSOR:`) | layout as a compile-time template parameter plus dynamic mode; build-time default layout macro; `xtensor-blas` documents linalg as a separate library | layout, not device | no device axis; layout is orthogonal and type-level |
| ndarray (`NDARRAY:`) | row-major-only docs; crate feature flags page, `blas` feature requiring external configuration | feature configuration, no device model | no device axis; feature flags are separately documented |
| NumSharp | public docs reachable in scratch contain no device/backend support table; source checkout was not usable in this research (see §10.3) | none seen | no device model relevant here |

Evidence details:

- PyTorch's `torch.device` includes a device type and optional ordinal; a
  missing ordinal means the current device even after `set_device`
  (`PT:docs/source/tensor_attributes.md:210-230`). `torch.accelerator` is the
  device-agnostic layer; it lists CUDA, MTIA, XPU, MPS, HPU, and PrivateUse1,
  distinguishes compile-time checks from runtime availability, and documents
  fork safety (`PT:docs/source/torch.md:196-216`; `PT:docs/source/accelerator.md`).
  The generated `torch.accelerator.is_available` page defines runtime
  availability as "built, required drivers available, at least one device
  visible" and delegates to the backend
  (<https://docs.pytorch.org/docs/2.15/generated/torch.accelerator.is_available.html>).
  MPS separates `is_built()` from availability (macOS 15+ and an MPS device) and
  calls missing float64/complex128 support fundamental
  (`PT:docs/source/notes/mps.md:14-30`). HIP reuses the `torch.cuda` API, a
  concrete example of "device type name ≠ backend library" (`PT:docs/source/notes/hip.rst`).
- CuPy's install page is the main per-backend limitations page: a "Limitations"
  section for ROCm and a "not yet supported"/"may not work" list, with issue
  links (`CUPY:docs/source/install.rst:423-515`). CuPy's NumPy-difference guide
  documents API-result differences rather than device capabilities
  (`CUPY:docs/source/user_guide/difference.rst`). Device management is reference
  namespace `cupy.cuda` (`CUPY:docs/source/reference/cuda.rst`); per-op notes
  such as cuSOLVER-only fast paths and HIP NotImplementedError live in module
  docstrings (`CUPY:cupy/linalg/_decomposition.py:484-501`,
  `CUPY:cupy/linalg/_eigenvalue.py:132-134`).
- JAX's `jax.devices(backend=None)` documents backend strings `'cpu'`, `'gpu'`,
  `'tpu'` and notes the API is experimental and may change; the default is
  GPU/TPU if available, else CPU
  (<https://docs.jax.dev/en/latest/_autosummary/jax.devices.html>). Per-op
  pages make limited backend coverage explicit: non-symmetric eigendecompositions on the CPU backend only
  (<https://docs.jax.dev/en/latest/_autosummary/jax.numpy.linalg.eigvals.html>),
  Hessenberg "Currently implemented on CPU only"
  (<https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.hessenberg.html>),
  and `eig` CPU/GPU with a host-LAPACK default and an experimental MAGMA route
  (<https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.eig.html>).
- SciPy's capability tables are a doc-build extension
  (`SCIPY:doc/source/array_api_capabilities_table.py`), fed by `xp_capabilities`
  metadata on functions (`SCIPY:scipy/_lib/_array_api.py:910-1010`), and the same
  metadata drives pytest skips/xfails. The table's legend distinguishes
  supported, unsupported, out-of-scope, and blank = "not currently documented"
  (`SCIPY:doc/source/array_api_capabilities_table.py:142-151`). The per-function
  dropdown explains the experimental status and backend/device combinations
  (`SCIPY:scipy/_lib/_array_api.py:858-905`). This is the closest existing
  "function × backend" solution, but its axis is array-library × CPU/GPU, not
  concrete device values or vendor libraries.
- NumPy is CPU-only: Array API `device` parameters accept only `"cpu"` and are
  no-ops, and there is no other device (`NPY:numpy/_core/_add_newdocs.py:4548-4565`;
  `NPY:numpy/_core/_add_newdocs.py:1057-1062`;
  `NPY:doc/source/user/basics.interoperability.rst`). The docs are a model for
  explaining an *absent* axis, not for capability tables.
- Array API's device-support design topic argues for local control and no
  universal Device object, and states that cross-library device identity is out
  of scope (`ARRAYAPI:spec/2024.12/design_topics/device_support.rst`). The data
  interchange topic says protocols must preserve the device concept, chooses
  DLPack for that, and notes the buffer protocol / `__cuda_array_interface__`
  alternatives for specific platforms (`ARRAYAPI:spec/2024.12/design_topics/data_interchange.rst`).
- DLPack's header defines many `DLDeviceType` values and a `device_id`; its
  Python spec has `from_dlpack`, `__dlpack__`, `__dlpack_device__`, and explicit
  cross-device-copy and stream rules (`DLPACK:include/dlpack/dlpack.h:1-80`;
  `DLPACK:docs/source/python_spec.rst`). RSTSR's CPU DLPack bridge supports only
  `kDLCPU`, maps all CPU devices with `Raw = Vec<T>` to it, and rejects others
  (`RSTSR:crates-interop/rstsr-cpu-dlpack/src/device.rs`; see §5).
- xtensor's layout is a type parameter (`row_major`, `column_major`, `dynamic`);
  a macro sets the default and is explicitly discouraged in favor of alias types
  (`XTENSOR:docs/source/container.rst:20-38`;
  `XTENSOR:docs/source/build-options.rst:28-34`). `xtensor`'s NumPy comparison
  and "missing" pages handle functionality gaps; linear algebra is a separate
  project (`xtensor-blas`) that powers `xt::linalg`
  (`XTENSOR:docs/source/related.rst:312-320`). This is the clearest precedent
  for keeping an orthogonal axis (layout) out of a backend capability table.
- ndarray documents feature flags at crate level and in
  `src/doc/crate_feature_flags.rs`; `blas` is a feature that requires external
  configuration, not a device selection (`NDARRAY:src/lib.rs:83-108`;
  `NDARRAY:src/doc/crate_feature_flags.rs:29-35`). docs.rs builds it with
  `approx`, `serde`, `rayon` but not `blas` (`NDARRAY:Cargo.toml` docs.rs
  metadata), a direct precedent for feature-subset rustdoc.

### 2.2 RSTSR's current placement

There is no concept page for devices/backends. Device information occurs in:

- the readme device table (`RSTSR:readme.md:41-55`), included into the facade
  crate docs;
- one row of the NumPy-differences table and two footnotes in
  `RSTSR:book/docs/for-numpy.mdx:37,43`;
- a device-specific info box in the cheat sheet
  (`RSTSR:book/docs/numpy-cheatsheet.mdx:451-453`);
- an older "Multi-Backend Device Support" section in the "why RSTSR" page
  (`RSTSR:book/docs/why-rstsr.mdx:64`);
- per-crate docs: the CUDA crate's coverage/numerics sections and the OpenBLAS
  readme's runtime/threading sections;
- per-function type docs in linalg types (for example `EigSide` documents the
  BLAS vs Faer form difference at `RSTSR:rstsr-linalg-traits/src/traits_def.rs:232-240`),
  but not the generated `rt::linalg` functions themselves.

The book's sidebar is autogenerated, so adding a concept page requires only the
file and appropriate position metadata (`RSTSR:book/sidebars.js:17-31`). The
current information architecture implies that a user must already know
RSTSR's device concepts to find device facts, and that the only consolidated
view is a stale readme table or stale book row. That is the central IA defect
this research addresses.

### 2.3 Representation patterns: strengths and failure modes

| Pattern | What it answers | Strengths | Failure modes (observed in the sample or natural to it) | RSTSR fit |
| --- | --- | --- | --- | --- |
| Prose caveat in an operation's page | one exceptional caveat for one operation | local, survives copy/paste; can state preconditions and failure semantics | missing for functions without a note; not comparable or queryable; drift | For exceptional behavior and runtime conditions; not the sole coverage source |
| Per-operation `# Device support` section/table | complete contract for that call | docs.rs-compatible; sets expectations; can carry form/dtype/condition text | duplicates the global matrix; can drift if not generated/validated | Required for RSTSR API pages, generated from one ledger or CI-validated |
| Per-backend guide/notes (PyTorch notes, CuPy install limitations, JAX backend caveats) | explanation, caveats, how-to | room for context, streams, linking, numerical semantics; supports teaching | readers must know which guide to search; per-op facts beside the reader are absent | Use for CUDA/OpenBLAS/Faer pages; link from concept and function pages |
| Backend module reference (PyTorch `torch.cuda`, CuPy `cupy.cuda`, RSTSR `rt::cuda`) | runtime management API | one home for queries/constructors; mirrors the implementation | says little about per-op coverage; optional modules are hidden in docs.rs feature subsets | Use `rt::cuda` / device crate references for queries; do not substitute for the index |
| Central capability table (SciPy generated tables) | aggregate comparison | human scan; generation from one metadata set; table context; test integration | table axis may not match device reality (SciPy has library×CPU/GPU, not concrete device); blank cells; generated docs may hide nuance | Use for the book's function × backend / reverse pages, generated from the RSTSR ledger |
| Capability trait/query | runtime-specific answer | can answer install/hardware/library state that a static table cannot | query scope can be narrower than expected (e.g., `resolvable` is not "will run" or "fast"); no unified query; tests may not cover | Document exact queries and their scope; never use as the only support statement |
| Compile-time trait bound / feature gate | whether a call type-checks in a build | exact, compiler-checked; catches unsupported combinations | errors are opaque to newcomers; docs.rs features hide optional impls; missing impls can be misread as absence of a device type | RSTSR's primary "implemented for" statement; needs feature-aware docs and a form-level ledger |
| Separate entry point / overload (e.g., `cholesky` vs `cholesky_ex`; `rt::cuda::*`) | behavior or API variant | isolates differences; avoids a boolean changing semantics | more entry points to discover; per-entry capability must be repeated | Prefer where behavior (e.g., failure mode) differs; document inheritance for `_f`/view variants |
| Test/CI evidence matrix | confidence and verified scope | makes "tested" concrete; exposes compile-only/hardware-only gaps | not a support substitute; test names/counts rot; CI tiers differ | Include in reverse pages and ledger; do not put the full evidence matrix in every docstring |
| Per-card performance table | performance by GPU | appears precise | vendor/toolkit/driver dependent; rots; measured guides become rules | Do not build; use vendor guidance and explicit capability gates |

The key separation: the *code-level contract* belongs on the API page and in the
ledger; *explanation and runtime procedures* belong on concept/backend pages;
*evidence* belongs in a verification table. No single surface should be the only
carrier of a fact that a reader needs while looking at docs.rs.

### 2.4 Proposed device IA (book and rustdoc)

**Book (hand-written concept pages):**

1. "Devices, backends, and dispatch" — the vocabulary, type-level design,
   identity/state, features, routes, runtime conditions, and pointers to the
   contract pages. (Replaces the readme device table as the main explanation.)
2. "Choose and configure a device" — how-to: enable features, construct device
   values, set threads/order, check availability, transfer tensors,
   package-specific linking (OpenBLAS/OpenMP; CUDA toolkit pin; cuTENSOR).
3. "Device support" (generated) — the function × device index, grouped by API
   family, with a version/commit/feature baseline and a link to the JSON.
4. "Device: `<type>`" (generated from the same data) — reverse pages, one per
   concrete device type or family with per-type pages for the CPU BLAS crates.
5. "Numerical behaviour across devices" — failure reporting, tolerance and
   reproducibility tiers; links to the CUDA crate's source statements but not
   copies that can drift.
6. "Row/column-major order" — existing order-semantics material, explicitly
   cross-referenced as a separate axis.

**Rustdoc (API):**

- every full-tier function gets a self-contained `# Device support` section
  (§4);
- a crate-level item for each device type points to its backend page and lists
  the queries and conditions that apply to that device;
- docs.rs pages should link out to device crate docs when the type is not in
  that docs.rs build, without requiring them for the call's contract.

**Machine surface:** the ledger and generated JSON described in §8; optional
`llms.txt` pointers to the concept page and the JSON, not a second prose source.

---

## 3. Audience path and conceptual load

### 3.1 First-hour path (proposed)

The current book's NumPy-user page is a fine first map of language/ownership
differences, but its device row is too little and partly stale. A proposed
device path for a RSTSR newcomer:

1. **Use the default device.** Show `DeviceCpu::default()` / `DeviceFaer::default()`
   and a simple operation. Explain that `DeviceCpu` resolves to `DeviceFaer` when
   `faer_as_default` is on and to `DeviceCpuSerial` otherwise
   (`RSTSR:rstsr-core/src/lib.rs:41-49`), so generic code can rely on the alias
   while docs/support tables should name concrete types when support differs.
2. **Recognise the device in the type.** `Tensor<T, B, D>` and the function
   traits: an operation's device support is a compile-time property. Demonstrate
   the compiler error for a device without an impl, rather than describing an
   abstract "unsupported" error.
3. **Separate three questions.** "Is it implemented for this device type?",
   "is it available with this feature/build/runtime?", and "is the result
   verified?" Introduce the vocabulary before any table.
4. **Choose a backend.** A small comparison: CPU serial (reference), Faer and
   CPU BLAS devices (performance libraries), CUDA (accelerator; toolkit/library
   requirements). Link to the reverse pages for conditions. This replaces the
   readme "supported devices (backends)" table.
5. **Handle runtime conditions.** cuSOLVER, cuTENSOR, BLAS linkage/OpenMP,
   device availability, compute policies; direct readers to "choose and
   configure" for procedures.
6. **Keep order separate.** Link to the row/column-major page and the
   device-default concept; state that device default order is not a capability,
   is a property of a device value, and is part of device equality for some
   device types.
7. **Where to go next.** Function-level `# Device support` sections; the
   generated index; the JSON; numerical notes for GPU.

Only after this should the reader be exposed to cuBLASLt/cublasGemmEx route
chains, `ComputePolicy` values, or the vendored gate thresholds. Those are
advanced reference detail, not the first-hour model. This matches the sibling
findings' conclusion from PyTorch: the strongest teachable device move is a
ubiquitous, well-defined concept plus an explicit device-agnostic layer, not a
comparison table alone (`findings/pytorch.md` §3, §9).

### 3.2 Deliverable: device model and vocabulary

There is no single RSTSR type called "device family", "backend", or
"capability". The terms below are the proposed documentation vocabulary, each
anchored in code. Use only these senses; the unqualified word "backend" is
ambiguous.

**Table 3-A. Terms, code anchors, and examples**

| Term | Meaning in RSTSR | Is it a Rust type/value/feature? | Code anchor / example |
| --- | --- | --- | --- |
| **Device family** | Editorial grouping: CPU-host devices vs CUDA accelerators (and transfer endpoints). Not a Rust trait or enum. | no type in RSTSR; a documentation classification | `rstsr-cuda` docs contrast "CPU devices" with accelerators; no `DeviceFamily` exists in the tree |
| **Device type** | A concrete public Rust type implementing the device traits; determines the storage raw type and available operation impls | type | `DeviceCpuSerial`, `DeviceFaer`, `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`, `DeviceKML`, `DeviceAccelerate`, `DeviceCuda`, `DeviceCudaPinned`; `DeviceCpu` and `DeviceBLAS` are feature-dependent aliases |
| **Device value (runtime device)** | An instance of a device type carried by each tensor; it has identity and mutable state (order, thread pool count, CUDA ordinal/stream/flags) | value | `DeviceFaer { base: DeviceCpuRayon { num_threads, pool, default_order } }`; `DeviceCuda { ordinal, stream, flags, default_order }` (`RSTSR:crates-device/rstsr-cuda/src/device.rs:38-42`) |
| **Device crate** | The crate that defines a device type and its features; not the same as the native library | Cargo package | `rstsr-openblas`; `rstsr-cuda` (wraps cuBLAS/cuBLASLt/cuSOLVER/cuTENSOR) |
| **Backend library** | The native implementation selected by a device type and route: faer, OpenBLAS, MKL, BLIS, AOCL, KML, Accelerate, cuBLAS/cuBLASLt/cuSOLVER/cuTENSOR, Rayon, or the generic Rust loops | library / implementation | `DeviceFaer` uses faer; `DeviceCuda` can use several vendor libraries; `DeviceCpuSerial` uses generic Rust by design |
| **Dispatch implementation / route** | The implementation selected for a call and form, potentially at compile time (trait impl) or at launch time (dtype/flags/library availability) | code path / trait impl | `impl EighAPI<DeviceFaer>`; BLAS `linalg_auto_impl` (symlinked shared body); CUDA `func_impl/eigh.rs`; CUDA matmul driver chain (`RSTSR:crates-device/rstsr-cuda/src/lib.rs:84`) |
| **Build feature** | Cargo feature controlling whether an API item/device crate/impl is compiled. A feature is not a device and not runtime availability. | Cargo feature | `rstsr/cuda`, `rstsr/openblas`, `rstsr/linalg`, `rstsr/faer`, per-device `linalg`, CUDA `cutensor`; order features `row_major`/`col_major` are a separate axis |
| **Capability / arithmetic mode** | Hardware/library capability facts and policy choices: compute capability, loaded library versions, dtype, workspace policy, compute policy/fallback rules, diagnostic flags; and whether a gate admits a triple | data + runtime flags | `DeviceCuda::compute_capability`/`compute_capabilities` (`:501-521`); `OutputType`, `ComputePolicy`, `ComputeMode`, `ComputeRule`, `WorkspacePolicy`; `CudaRuntimeFlags` |
| **Order (separate axis)** | The device default order (`RowMajor`/`ColMajor`) and the Cargo feature that sets the initial default; controls shape-driven defaults and iteration, and participates in `same_device` for CPU and CUDA devices | enum value + feature + device state | `FlagOrder::default` (`RSTSR:rstsr-common/src/flags.rs:58-66`); `DeviceBaseAPI::default_order` (`RSTSR:rstsr-core/src/storage/device.rs:3-7`); order semantics page |
| **Memory location / transfer endpoint** | Where the raw storage lives and whether the device type is a compute device | storage type + device type | `DeviceCudaPinned` is CUDA-family host memory with no operation traits (`RSTSR:crates-device/rstsr-cuda/src/pinned/device.rs:9-20`); CPU devices use `Vec<T>` raw storage |

Consequences for documentation:

1. **Do not use "backend" alone.** The readme's "Supported devices (backends)"
   table conflates at least five columns of information: device family, type,
   crate, feature, and native library. Split it into columns:
   `Device type | Device family | Device crate | Cargo feature | Native library
   (when relevant) | Runtime requirements`. CUDA may occupy several rows for
   native libraries or one row plus a per-device detail; device type is the key,
   not the library.
2. **Do not use "backend" as a synonym for "device type" in API docstrings.**
   A single device type can route through several libraries
   (`DeviceCuda`), and one native library family can back several device types
   (the CPU BLAS device types share symmetry in their operation bodies).
3. **CPU BLAS device types share a body, not necessarily all behavior.**
   The shared linalg bodies live in `rstsr-linalg-traits/src/blas_impl/` and are
   symlinked into each BLAS device crate as `src/linalg_auto_impl/` (e.g.
   `RSTSR:crates-device/rstsr-openblas/src/linalg_auto_impl/eigh.rs` is a
   symlink to `../../../../rstsr-linalg-traits/src/blas_impl/eigh.rs`).
   Device-specific exceptions exist. KML, for example, has a real (not
   symlinked) `driver_impl/f64/gesvd.rs` and documents that its batched
   generalized `eigvalsh` is not extended (`RSTSR:crates-device/rstsr-kml/tests/README.md:8-25`).
   The docs should group CPU BLAS only as a presentation convenience and keep
   per-library exceptions visible.
4. **DeviceCudaPinned is not a GPU compute device.** It has no operation
   traits; it is a transfer endpoint with page-locked host storage and CPU
   views (`RSTSR:crates-device/rstsr-cuda/src/pinned/device.rs:9-20`). For a
   compute operation its status is "not applicable", not "not implemented".
   This is the canonical RSTSR example for the not-applicable category.
5. **`DeviceCpu` and `DeviceBLAS` are aliases, not device types.** Show their
   resolution in the concept page and use concrete types in support tables.
   `DeviceCpu` resolves through `faer_as_default`; `DeviceBLAS` resolves through
   the selected BLAS feature in the facade prelude
   (`RSTSR:rstsr/src/prelude.rs:61-108`). "`DeviceCpu` supports `eigh`" is
   therefore feature-dependent.
6. **A "device family" is not a memory location.** `DeviceCudaPinned` is in the
   CUDA crate and CUDA family but its storage is page-locked host memory. Do not
   teach "CPU/GPU" as a complete taxonomy; teach device type, storage, and
   compute applicability.

### 3.3 Device identity and state: a required explanatory table

The fact that two values of the same device type may not be "the same device"
is undocumented as a user-facing concept. It affects whether operations accept
their inputs and should be taught in prose, not buried in type docs. Static
evidence:

| Device type | What its value carries | What `same_device` compares |
| --- | --- | --- |
| `DeviceCpuSerial` | default order | order only (`RSTSR:rstsr-core/src/device_cpu_serial/device.rs:11-21`) |
| `DeviceCpuRayon` (base, not a full `DeviceAPI`) | thread count, thread pool, default order | not a user-facing device; base for Faer/BLAS (`RSTSR:rstsr-core/src/feature_rayon/device.rs:37-46`) |
| `DeviceFaer` | base (threads/pool/order) | thread count and default order (`RSTSR:rstsr-core/src/device_faer/device.rs:46-51`) |
| CPU BLAS device types | base (threads/pool/order) | thread count and default order (same base implementation pattern; `RSTSR:crates-device/rstsr-openblas/src/device.rs:1-40`) |
| `DeviceCuda` | per-ordinal shared object, stream, optional flags override, default order; docs say every tensor's storage carries its own device value | ordinal (Arc pointer identity), flags as stored (`None` vs `Some(x)` differ), default order; **not stream** (`RSTSR:crates-device/rstsr-cuda/src/device.rs:17-40,678-682`) |
| `DeviceCudaPinned` | CUDA ordinal, CPU-serial base | ordinal and base (`RSTSR:crates-device/rstsr-cuda/src/pinned/device.rs:18-23,150-152`) |

This is not a volatile capability table; it is stable explanatory prose. It
belongs on the concept page, with links from per-function notes that use the
phrase "same device." In particular, "implemented for `DeviceCuda`" does not
mean "any two CUDA tensors may be combined": differing flags-as-stored or
default orders fail the same-device relation, while different streams on one
ordinal may interact with explicit ordering. Default order and thread count are
state, not backend capabilities.

### 3.4 Deliverable: support claim layers (callable, route, verified)

The word "support" hides at least four independent questions. A design that
answers only one will either overpromise or be unreadable. Proposed layers:

| Layer | Question | Values (proposed vocabulary) | Evidence in RSTSR |
| --- | --- | --- | --- |
| **Implementation / callability** | Does a code path exist for this API form and device type, and can it be reached? | `implemented`, `not implemented`, `not applicable`; optionally `conditional` when reachability requires a listed condition | trait impls; generated function surface; feature gates; an implementation that is only `unimplemented!()` should be treated as not usable and fixed, not advertised |
| **Call outcome** | Will a valid-looking call necessarily succeed once compiled? | `unconditional`; `conditional` with explicit conditions (hardware, library, toolkit pin, dtype/layout/form, compute policy); `known panic/unusable` | CUDA's failure-reporting policy, no-fallback cuTENSOR entries, compute gates; CUDA tests README exclusions |
| **Route** | Is the path a dedicated kernel/library path, or a generic/reference path, or a fallback chain? | `specialized`, `generic`, `fallback chain`; record the route detail separately | CUDA matmul's cuBLASLt → cublasGemmEx → classic cuBLAS → tiled → naive chain (`RSTSR:crates-device/rstsr-cuda/src/lib.rs:84`); CPU BLAS linalg drivers; DeviceCpuSerial's generic loops |
| **Verification** | Is there evidence that the path executed correctly, at what level? | `runtime-CI`, `runtime-manual`, `host-CI-only`, `compile-only`, `not verified` (with tier/test references) | CI tiers and workflows; device test entries/skips; no GPU runner in CUDA CI |
| **Capability query scope** | What can a user check at runtime before calling? | `device_available`, `library_available`, `capability_gate`, `compute_capability`, none | `registry::is_available`, cutensor handle availability, `compute_capabilities`, device-availability queries per platform |

**Callable is not verified.** A compile-time impl plus a function body does not
prove a path ran on hardware; CUDA makes this concrete: CI host tests and a
compile-only hardware suite exist, but the suite is deliberately not executed on
the runner (`RSTSR:.github/workflows/tier3-cuda.yml:1-21,58-65`). Conversely, an
`unimplemented!()` body can still type-check: CUDA documents
`allclose_axes` as `unimplemented!()` on CPU devices too
(`RSTSR:crates-device/rstsr-cuda/src/lib.rs:99`; `RSTSR:crates-device/rstsr-cuda/src/reduce_ops.rs:51`).
An implementation inventory is a seed, not a support proof.

**Fallback is not a failure.** "Fallback chain" means a designed route preference
(e.g. CUDA matmul tries vendor drivers before generic kernels). "Generic" means
the device intentionally uses the generic/reference implementation. "No
fallback" is important: CUDA cuTENSOR einsum/tensordot decline by name without
`libcutensor` rather than falling back (`RSTSR:crates-device/rstsr-cuda/src/lib.rs:88`,
and the cuTENSOR entries are dlopened at first use). The docs should name the
fallback policy where it is part of the user's expectation, and never say
"supported" when the only path can fail at runtime.

**Capability gates are not performance promises.** `ComputePolicy`/`ComputeMode`
and the gate report are arithmetic-policy and capability machinery, not a
"performance mode." ADR-0017 defines the report as a host-only snapshot and
`resolvable` as "the gate admits the call; it is not a promise of engagement or
speed"; vendor engagement is per routine and is not tabulated
(`RSTSR:rstsr-agents/adr/adr-0017-cuda-linalg-cutensor-compute-policy.md:60-101,115-119`;
the `resolvable` doc comment is at
`RSTSR:crates-device/rstsr-cuda/src/compute_mode.rs:220-227`). Do not turn
measured per-card behavior into rules; the ADR explicitly rejects that.

### 3.5 Order as a separate axis

The existing order material is a good foundation. The proposed device IA must
keep two independent statements on every relevant API page:

1. device support — which device types/forms are implemented, and under what
   conditions;
2. order behavior — the canonical one-liner or the **Row/Column Major Notice**
   required by `RSTSR:rstsr-agents/skills/api-doc-conventions/SKILL.md:190-211`,
   linking to the order-semantics page.

Do not multiply these into a function × device × order table. Order behavior is
usually a function-level property (with per-form exceptions such as explicit
axis forms versus flattened forms), while device support is a device/form
property. The order semantics page already states the default-order effects on
creation, reshape copies, broadcasting, `to_contig`/`to_prefer`, iteration, and
flattened visit order (`RSTSR:rstsr-core/src/docs/order_semantics.md:1-45`).
The compile-time default comes from `FlagOrder::default`
(`RSTSR:rstsr-common/src/flags.rs:58-66`), and `row_major`/`col_major` are
mutually exclusive crate-wide defaults per ADR-0012
(`RSTSR:rstsr-agents/adr/adr-0012-entry-binary-test-matrix.md:18-30`). None of
this is a device capability.

Implications:

- The function × backend index does not need an order column if the function
  row links to its order notice; if an order column is added for scanability, it
  should be a single function-level value (e.g. "order-independent" /
  "order-dependent; see notice"), never repeated per device. Do not claim it is
  device-independent without checking the per-function row; order-dependent
  results are already the reason for the separate testing bodies
  (`RSTSR:rstsr-agents/adr/adr-0012-entry-binary-test-matrix.md:18-24`).
- The reverse device page should state the device's default-order semantics and
  its statefulness (`set_default_order`), not list order as a feature row of
  each function.
- API docstrings should never fold order into the `# Device support` section.
- For operations that require `same_device`, note that default order
  participates in the equality relation (§3.3); this is a runtime precondition,
  not a capability cell.

### 3.6 Audience labels and teaching sequence

- **Newcomer**: only needs device type, feature choice, a default device, and
  "compile error vs conditional runtime error vs verified" distinctions. Keep
  cuBLAS/cuSOLVER/policy details behind "advanced" links.
- **Porting from NumPy**: needs the device-is-type-level difference, static
  dispatch/no automatic runtime fallback, dtype/device conditions, and the
  available CPU-only semantics of NumPy `device="cpu"`. See §5.
- **Backend chooser**: needs a compact device comparison table (family,
  threading, threading/linking/runtime conditions, relative specialization,
  verification level), then the reverse pages.
- **Backend implementer**: needs the minimal device-crate contract, fallback
  reporting, required trait surfaces, feature names, tests and the ledger update
  rule. Put this in dev docs or crate-internal docs, not the first-hour path.
- **AI agent / tool**: needs stable IDs, machine-readable facts, explicit
  conditions, and a marker for verification level rather than prose inference
  (§8).

All audience paths should reach the same canonical concept page and ledger;
avoid separate hand-curated "supported device" tables per tutorial.

---

## 4. Docstring / page anatomy

### 4.1 What exists now

`rstsr-core` full-tier functions follow a detailed structure: title, prose,
row/column-major notice, overloads table, parameters, returns, examples,
overload list, elaborated examples, notes of API accordance, panics, and see
also; extra sections are allowed under an escape hatch
(`RSTSR:rstsr-agents/skills/api-doc-conventions/SKILL.md:132-181`). The policy
applies only to `rstsr-core`
(`RSTSR:rstsr-agents/skills/api-doc-conventions/SKILL.md:36-37`). Device crates,
`rstsr-linalg-traits`, `rstsr-sci-traits`, and the table-based cheat sheet are
outside it.

At the snapshot:

- `rstsr-core` docs are rich and cover order behavior explicitly.
- The generated linalg free functions have no docstrings; their traits are
  generated and the only prose around them lives on auxiliary types
  (`RSTSR:rstsr-linalg-traits/src/traits_def.rs:12-130,232-240`). The resulting
  docs.rs page for `eigh` is signature + feature badge only (observed on
  0.10.4, accessed 2026-12-16).
- CUDA's crate docs are far more informative than other device docs, but they
  are crate-root docs, not per-function sections; there is no place on the
  `eigh` page to learn its device conditions.
- The feature badge "[item] is available on crate feature `linalg` only" is
  rendered by docs.rs (observed on the 0.10.4 linalg pages); it is not a
  device-support statement. The local facade sets up the docsrs attribute
  (`RSTSR:rstsr/src/lib.rs:7-8`), but the badge is generated from the item's
  feature gate, not from a hand-written support annotation.

### 4.2 Docs.rs constraints (a page read without the book)

1. **Fixed feature set.** The facade page is built with default + openblas +
   linalg + sci + tblis + dlpack and no CUDA
   (`RSTSR:rstsr/Cargo.toml:132-136`). A reader cannot see CUDA, MKL, BLIS,
   AOCL, KML, or Accelerate impls there, even though they exist. Absence from
   the rustdoc implementor list is not evidence of non-support.
2. **Separate device-crate pages.** CUDA has its own docs.rs page with its own
   feature set (`RSTSR:crates-device/rstsr-cuda/Cargo.toml:123-124`). Links to
   its types must be absolute URLs or plain code names when writing facade item
   docs; an intra-doc link to a type not in the facade build will fail or
   dangle.
3. **Feature gating is visible, device support is not.** The linalg module's
   feature badge tells the reader why the API might be absent in their build. It
   says nothing about which device types implement a form or which vendor
   library must be loaded.
4. **Examples run only under the build configuration.** RSTSR's testing policy
   verifies docstring examples twice under default features and treats a
   device- or order-dependent printed output as a docstring bug
   (`RSTSR:rstsr-agents/rules/testing.md:50-53`). CUDA doctests are compiled in
   CI, and examples skip without a device/libcutensor
   (`RSTSR:.github/workflows/tier3-cuda.yml:62`). A green doc-test badge does
   not establish hardware behavior for device-specific snippets. Prefer
   device-agnostic examples in API docs; put device-specific runnable snippets
   in the device page or a guarded example.
5. **The facade includes the readme.** `#![doc = include_str!("../readme.md")]`
   (`RSTSR:rstsr/src/lib.rs:2`) means the device table in the readme is shown on
   docs.rs. At this snapshot it lists CUDA (`RSTSR:readme.md:41-50`), but CUDA
   types are not in that build, and the same readme still says CUDA support is
   future work (`:31-32`). Either qualify the table for the docs.rs feature
   build or move the canonical device table out of the readme into generated
   content with feature-scope notes.
6. **No unified runtime query.** A docs.rs user cannot be told "check X" as a
   universal answer: CUDA has `registry::is_available` and capability reports;
   CPU BLAS has feature/linkage facts and `openblas_config()`; there is no
   `Device::is_available` for all types. If no query exists, say so or name the
   precise one available for that backend.

### 4.3 Where to put `# Device support` — proposed policy amendment

The current canonical structure has an escape hatch: extra sections may be added
before `# Notes of API accordance`
(`RSTSR:rstsr-agents/skills/api-doc-conventions/SKILL.md:177-186`). Device
support qualifies, but relying on an unsanctioned extra section would make
placement inconsistent. The recommendation is:

- **Add a new full-tier section after the row/column-major notice(s) and before
  the `# Overloads Table`/`# Parameters`.** It is contract-level information,
  like order behavior. A reader comparing two devices should meet both
  cross-cutting axes before detailed parameters. Renumbering the existing
  sections is a policy edit, not a content proposal for this report.
- **Allow a one-line form** for uniform support. Do not force a section/table
  for every trivial function.
- **Use the escape hatch only as a temporary fallback** until the policy is
  amended; do not place device facts in `# Notes of API accordance` (that
  section compares external APIs, not local device contracts).
- **Cross-link from the Overloads Table / Overload List** when support differs
  by form; the section must not hide a form-specific limitation in prose far
  from the form list.
- **Do not add a second "supported devices" table** to every API page; the
  book's global index is for scanning, and the docstring must carry enough to
  answer the item's contract alone.

**Triggers for a non-trivial section** (a section is required when any is true):

- some first-party device type does not implement the API at all;
- support differs by form/overload, argument group, dtype, layout, or shape;
- the item is feature-gated beyond the general API family gate, or a device
  needs additional features/toolkit pins;
- there are runtime preconditions (vendor library, hardware capability,
  workspace, compute-policy admission) or distinctive failure behavior;
- the route is generic/fallback in a way that affects the user's expectations,
  or the device page documents a behavioral/numerical difference;
- a known implementation is compile-present but unusable (e.g. an
  `unimplemented!()` body) — this should be stated as not usable, not hidden.

A one-line statement is sufficient only when the ledger says the function is
implemented for every in-tree first-party device type, with no conditions
beyond the family's own feature gate and no known route/verification
exception — and the semantic contract is device-independent. The phrase
"every in-tree device type" must be tied to a version/commit or to a generated
statement; it should not silently include future devices.

**Formats inside the section** (prefer in this order):

1. One sentence if truly uniform.
2. A short bulleted list when there are two status groups (e.g. implemented for
   A and B; not implemented for C with the compile-time consequence).
3. A compact table only when there are multiple devices with different
   conditions; use explicit text cells and a legend line. Do not rely on
   color, glyph-only cells, or superscript footnotes.
4. For runtime-heavy CUDA details, a list with the condition and the query/
   failure behavior, and a link to the CUDA device page. Never use the book as
   the only source.

### 4.4 Example E4-1: proposed `# Device support` for `rt::linalg::eigh`

This is **proposed wording**, grounded in static inspection at the snapshot. It
is deliberately not a ready-to-publish factual block: the form list, Faer
feature combination, and CUDA failure semantics must be reconciled with the
ledger and current tests before publishing. It illustrates tone, level of
detail, and placement. (Status itself: `DeviceFaer` and CPU BLAS support is
implied by `faer_impl/eigh.rs` and the shared `blas_impl/eigh.rs`; CUDA support
by `func_impl/eigh.rs`; `DeviceCpuSerial` has no `EighAPI`.)

> ```rust
> /// # Device support
> ///
> /// Implemented for the CPU BLAS device types (`DeviceOpenBLAS`,
> /// `DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`, `DeviceKML`,
> /// `DeviceAccelerate`) and for `DeviceFaer` when the `linalg` feature is
> /// enabled on the relevant crate. The overloads accepted by a given device
> /// are listed in the Overload List below.
> ///
> /// Not implemented for `DeviceCpuSerial`: a call with a serial CPU device
> /// does not satisfy the trait bound and fails to compile.
> ///
> /// `DeviceCuda` implements this entry for `f32`, `f64`, `Complex<f32>`,
> /// and `Complex<f64>`; the call requires a working cuSOLVER and satisfies
> /// the device's runtime compute-policy rules. `eigh_f` returns the error;
> /// the infallible `eigh` panics on it. For a numerical failure, cuSOLVER
> /// entries follow the CUDA failure policy: the failed matrix is NaN-filled
> /// and recorded, and no error is raised unless the `linalg_check_info` flag
> /// is set. See the `rstsr-cuda` device documentation for the policy and the
> /// numerical guarantee tiers.
> ///
> /// To inspect whether the device's gate admits a requested policy before
> /// calling, use `DeviceCuda::compute_capabilities()`. A resolvable entry
> /// means the gate admits the call; it does not promise that the vendor
> /// library engages the policy or that the call is faster.
> ```
>
> The final text should:
> - name features precisely for the user's facade (e.g. `linalg` + `faer`,
>   `linalg` + a CPU BLAS feature, `linalg` + `cuda`), rather than "when
>   enabled" without naming the feature;
> - state which forms exist for Faer/BLAS/CUDA, or point to the form rows, if
>   they differ (the current code has Faer and BLAS form differences, e.g. in
>   `eig`; see `RSTSR:rstsr-linalg-traits/src/traits_def.rs:232-240`);
> - link the CUDA-specific terms to the CUDA crate docs with absolute URLs
>   because the facade docs.rs build does not contain `DeviceCuda`;
> - avoid "currently"/"yet" unless the statement is version-scoped;
> - not imply that "implemented" means hardware-verified (§4.5).

The example demonstrates a useful structure: support set → obvious absence with
failure mode → one device's conditions and failure behavior → a named runtime
query with its limits → pointer to deeper device page. It does not include a
global table, because the page is about one function.

### 4.5 Self-contained contract vs verification

**Required in the item page** (cannot depend on the book):

- device types for which the item is implemented, not implemented, or not
  applicable, with exact feature conditions;
- form/dtype/layout restrictions that determine whether a call is valid;
- runtime conditions and how they fail (compile error vs returned error vs
  panic), using the `_f`/infallible convention;
- if the item is feature-gated, the feature and what the provider uses on
  docs.rs;
- known behavior differences that change the result or its contract (failure
  reporting, numerical guarantee reference, synchronization);
- pointers to canonical deeper pages (allowed, but not the only home of a fact).

**Not normally required in every item page:**

- the CI tier or test counts for every cell; put them on the backend page and in
  the ledger. An exception: if a specific item is known to be compile-only or
  host-only verified, or has an excluded runtime test, say so explicitly on the
  item page or link immediately to the device page;
- route detail unless it affects behavior/failure/performance expectations;
  if you state a fallback chain, make clear that it is a routing policy, not a
  performance claim;
- hardware model names or per-card timing tables (explicitly rejected by
  ADR-0017 for the gates; see §7).

**"Verified" wording** must name the level and, where relevant, the condition.
Do not write "verified on CUDA" when the evidence is "hardware test suite
compiled in CI, not executed" (`RSTSR:.github/workflows/tier3-cuda.yml:5-21`).
Use "CUDA hardware execution is not run in CI" on the device page, and restrict
"tested" claims to the tests that actually run. Doctests should not be described
as runtime verification of device-specific behavior.

**Failure-mode wording** should use Rust's actual mechanisms:

- "not implemented for X; the call fails to compile" (missing trait impl);
- "`<fn>_f` returns `<Error>`" (e.g. `UnImplemented`, `InvalidValue`);
- "`<fn>` panics" (infallible wrapper);
- "implemented code path currently calls `unimplemented!()`" is a bug/known
  unusable state, not a support status;
- "requires `<library>` at runtime; without it, the entry returns/declines ..."
  — name exactly what the source does, not "not supported."

### 4.6 Forms, variants, feature gates, and aliases

- **The ledger's unit is the semantic API form, not just the function anchor.**
  The free functions are macro-generated with generic bounds; a function may
  accept different forms (e.g. `eigh(a)` vs `eigh((a, b))`; generalized `eig`
  vs bare; standard vs generalized `eigvalsh`; forms with explicit `uplo`).
  Support can differ by form. Use the existing overload-list vocabulary or a
  stable semantic form ID; do not invent a second notion of "form" disconnected
  from the Overloads Table/List.
- **Signature variants inherit the anchor's support unless documented.** `_f`
  twins generally share implementation and differ in failure mode; view/owned
  variants and aliases generally share the same backend impl. State the
  inheritance rule once in the index and only list exceptions. The public
  function page must still state the failure-mode difference for `_f`.
- **Aliases:** `DeviceBLAS` and `DeviceCpu` are aliases; their support cannot be
  enumerated as if they were concrete device types. Feature badges on docs.rs
  are per item/feature gate, not per device impl.
- **The target device controls compilation, not runtime selection.** "Device
  type support" means a trait impl for that type. A function cannot switch to a
  different backend device type at runtime; CUDA's internal route chain is a
  selection among implementations inside the same device type. This distinction
  should appear in the concept page and in any "how to choose" guide.
- **Feature combinations are not implied by default features.** Faer's linalg
  impls require both `faer` and `linalg` in the relevant crates; CPU BLAS linalg
  requires the device feature plus `linalg`; CUDA linalg requires `cuda` and
  `linalg`. The generated support section should state the conditions for the
  user's build, not merely the docs.rs default build.

### 4.7 Proposed policy additions (for later adoption, not applied here)

1. Extend the scope of the API-doc policy from `rstsr-core` to all published
   public API crates whose functions are user-facing, or create a companion
   device/linalg policy. At minimum, the generated `rt::linalg` anchors cannot
   remain bare if docs.rs is the API reference.
2. Add a canonical `# Device support` section slot after the order notices; add
   it to the full-tier checklist and section-order list.
3. Add trigger rules, failure-mode phrasing, feature/version requirements, and
   the distinction between implementation and verification.
4. Require docs.rs-internal facts to be self-contained: no book-only
   explanations, absolute links for cross-crate types, feature-set scope.
5. Require device docs to use the vocabulary in Table 3-A; disallow
   unqualified "supported" in normative sections.
6. Add a validation step that checks generated or hand-written README/device
   table items against the capability ledger, and that runs docs builds with at
   least the facade docs.rs feature set and each device crate's docs.rs feature
   set. The check should fail on dangling links and stale generated text.

---

## 5. Deviations from NumPy and how they are taught

### 5.1 Device-related differences a NumPy reader must learn

| NumPy expectation | RSTSR reality | Teaching placement / how to teach |
| --- | --- | --- |
| Arrays are CPU arrays; `device="cpu"` is the only device value | Multiple device types; the device is part of the tensor's Rust type; CPU-only operations exist too | "Devices, backends, and dispatch" concept page; NumPy-differences table row; API sections |
| Device selection is a runtime string and operations are dispatched dynamically | Device type is compile-time; missing impls fail to compile; runtime routes exist inside a device type | Concept page with a minimal compile-error example; "reading trait-bound errors" how-to; API sections state absence explicitly |
| "Supported" means it runs | Need separate implementation/callability/route/verification; vendor libraries and hardware gate runtime paths | Device availability guide; reverse pages with verification tables; API `# Device support` conditions |
| A result on another device is usually just "slower" | Different failure policy and numerical behavior; CUDA linalg is NaN-fill/poison-record by default; reductions have a different summation order; cuSOLVER calls block differently | Numerical-behaviour page linked from API sections; explicit "not bit-identical"/"reproducible across runs" statements; reference CUDA crate tiers |
| Row-major is the default; memory order is not a prominent axis | Device default order is a runtime property plus a crate-wide compile-time default; row/column-major behavior is documented separately | Existing order-semantics page and notices; concept page keeps it separate; no device matrix column |
| A BLAS library is a NumPy build option | BLAS device types are distinct RSTSR device types; CPU BLAS crates share operation bodies but have runtime/linking and some behavior differences | Device comparison table split into type/crate/feature/library; per-library reverse pages (e.g. KML and OpenBLAS specifics) |
| `DeviceBLAS` / `DeviceCpu` name a backend | These are aliases; `DeviceCpu` depends on `faer_as_default`, and `DeviceBLAS` on selected features | Never use aliases in the support matrix without resolving them; show alias resolution in the concept page |
| Interop loses device/layout semantics? | DLPack's CPU-only bridge in RSTSR only accepts CPU devices and maps them to `kDLCPU`; DLPack supports many device types but RSTSR's implementation supports a subset | Interop page with explicit supported subset, device-mapping semantics, copy/ownership rules; do not imply full DLPack device support |

RSTSR's strongest contrast with NumPy is *not* just "more backends"; it is the
static, type-level device model plus independent runtime availability/route
axes. The docs must teach both. NumPy's own Array API device documentation is a
useful negative model: it says `device="cpu"` is a no-op and the parameter is for
interoperability (`NPY:doc/source/reference/array_api.rst`;
`NPY:numpy/_core/_add_newdocs.py:4548-4565`). RSTSR should explicitly say its
device model is not that model.

### 5.2 DLPack and Array API specifics

- RSTSR's CPU DLPack bridge defines `DeviceDlpackAPI<T>` with `to_dlpack_device`
  and a blanket implementation for devices with `Raw = Vec<T>` that maps to
  `DLDevice::CPU`; a non-CPU device is rejected with `UnImplemented`
  (`RSTSR:crates-interop/rstsr-cpu-dlpack/src/device.rs`). Its README documents
  the DLPack 1.0 subset and all-CPU mapping. This should be stated on the
  interop page as a bounded protocol implementation, not as "DLPack support" in
  general.
- DLPack's `DLDeviceType` has many values (`kDLCUDA`, `kDLROCM`,
  `kDLCUDAHost`, `kDLCUDAManaged`, etc.), and the Python spec imposes device
  and copy semantics including cross-device copies
  (`DLPACK:include/dlpack/dlpack.h:1-80`; `DLPACK:docs/source/python_spec.rst`).
  A future RSTSR CUDA DLPack bridge would need to document its supported
  `DLDevice` subset, how `device_id` maps to the CUDA ordinal, and whether copy
  is implicit or required. The Array API spec's warning that cross-library
  device identity is out of scope and that `device_id` mapping is not guaranteed
  is relevant (`ARRAYAPI:spec/2024.12/design_topics/device_support.rst`;
  `DLPACK:docs/source/python_spec.rst`). Do not describe DLPack as if it solved
  the identity problem.
- RSTSR's own crate-level device types are not Array API devices; the Array API
  mapping lives in the Python binding (`rstsr-faer-py`, outside this scope).
  The docs should not conflate the Rust device vocabulary with the Python
  binding's `devices()`/`to_device()` API.

### 5.3 How the compared libraries teach deviations

- **PyTorch** makes the device concept ubiquitous (`device=` on factories,
  `.device` on tensors, `.to()` moves, dedicated "Device-agnostic code" and
  backend notes). It teaches availability with two distinct predicates
  (`is_built` vs `is_available`) and explains fork side effects; this is a good
  model for RSTSR's "compiled in vs present now" separation, not for a single
  current accelerator.
- **CuPy** teaches the GPU backend as a NumPy drop-in and puts per-backend
  limitations in installation docs; per-op notes call out ROCm gaps. RSTSR
  should borrow the "limits are stated at the scope where they apply" habit
  (install/runtime page for linkage, operation page for form/behavior), but
  not impose a central support matrix only in an install page.
- **JAX** states "CPU only" per operation and uses a platform backend;
  RSTSR should borrow the directness ("not implemented for DeviceX; use ..."),
  but it must also address the many device types and library layers.
- **SciPy** decomposes capabilities into per-function metadata that generates
  docs and test marks. RSTSR should borrow the single metadata → docs + tests
  pipeline; not the "blank = not documented" ambiguity, and not its
  array-library/CPU/GPU axis as a substitute for RSTSR's concrete device types.
- **NumPy** has no multi-device API; its `device="cpu"` docs are a model for
  explaining a compatibility no-op, not for RSTSR's actual device model.
- **xtensor** separates layout (type parameter) from computation and puts
  linear algebra in a separate library; its documentation does not use a
  function×layout matrix. RSTSR should similarly avoid a device×order matrix
  and keep device-route detail out of layout documentation.

---

## 6. Tables and context

### 6.1 Table rules for RSTSR support data

Recommended conventions, in decreasing priority:

1. **One subject per table, defined in a lead-in/caption.** State what the rows
   are (API anchors or API forms), what the columns are (concrete device types
   or grouped device classes), the RSTSR version/commit, and the assumed feature
   set. Example: "Table D1. Device support for `rt::linalg` anchors at commit
   `ee3caaab`, with facade features `linalg` + default + `openblas`."
2. **Use text in cells, not unexplained glyphs or colors.** Words such as
   `Not implemented`, `Implemented — specialized`, `Not applicable`,
   `Conditional (see conditions)` survive Markdown/HTML→text conversion and
   are readable without a legend. If glyphs are used, pair them with words or a
   legend adjacent to the table. SciPy's generated table uses `✔️`/`✖` and a
   legend including `blank = not currently documented`
   (`SCIPY:doc/source/array_api_capabilities_table.py:142-151`); that is a
   useful precedent for legend completeness but not for glyph-only cells.
3. **No merged cells, no blank cells, no condition-only superscripts.** A blank
   "means unknown/unsupported" is ambiguous; write the status. Form- or
   dtype-specific exceptions get their own rows or an explicit conditions cell.
   A footnote reference is acceptable only with the definition in the same
   extracted table context; machine-facing records should carry the condition
   directly (§8).
4. **One fact per row or distinct cell.** If a cell contains two independent
   facts (e.g. "specialized on f32/f64, fallback on half"), split the row by
   form/dtype or move the detail to the reverse page and link it. Do not hide
   load-bearing conditions in a cell's tooltip/title.
5. **Keep conditions near the cell.** A `Conditions` column, or cells with a
   short qualified status, beats numbered notes. Long conditions belong on the
   API/device page; the index cell should still be understandable without
   opening the note. The table's context is part of the contract, not decoration.
6. **Version and feature scope are part of the table, not elsewhere.** Device
   facts change with features and releases. Generated pages must carry the
   commit/version and generated-at date; the docs.rs feature set must be named.
   For hand-written pages, the `rstsr_meta` fields are mandatory for support
   tables (and should be updated as part of the generation/review step), given
   what happened to the 0.3.5 pages.
7. **Stable IDs and anchors.** Give each generated table a stable ID and each
   row a stable anchor derived from the API ID/device ID (not row numbers).
   Docusaurus headings create anchors; generated MDX can add `id`/heading
   anchors. Rustdoc heading anchors exist for `# Device support`; deep links
   from the book to specific function sections are possible. A JSON companion
   provides the exact stable IDs.
8. **Links go outward from the table, not facts.** Column headers link to
   reverse device pages; function cells link to docs.rs anchors and/or API
   pages; conditions link to the API's device-support section. Avoid "see note
   below" when a direct link can be in the cell.
9. **Do not put order in the device table** unless it is a single function-wide
   column (§3.5). Do not make a function × device × order array.
10. **Never present a hand-curated matrix as exhaustive** without a generation
    marker. The current hand-written readme/book tables are already stale; a
    generated view should be labelled with its source and timestamp.
11. **Row granularity:**
    - *Machine ledger:* one record per semantic API form × concrete device
      type. Forms distinguish overloads/argument groups with real support
      differences; `_f`/view/alias inheritance is explicit.
    - *Human summary index:* one row per API anchor when support is uniform
      across forms; split to form rows only where support differs. The `Form`
      column must say "all listed forms" or list the forms; never conceal a
      form mismatch in a footnote.
    - *Reverse page:* function × (status, route, conditions, evidence). Show
      groups and exceptions first, with a complete list available in the JSON
      or an appendix.

### 6.2 Static seed inventory of `rt::linalg` (not a support proof)

The script `scratch/multi-device-docs/linalg_inventory.py` (output in
`scratch/multi-device-docs/linalg_inventory.out`) scans the 38 trait names in
`rstsr-linalg-traits/src/traits_def.rs` and counts impls. This is a
reproducible seed for coverage; it does not account for forms, dtypes, features,
runtime conditions, or tests. **No hand-written table should be derived from
this scan alone.**

| Implementation source | Trait names with at least one impl | Missing (static, form-agnostic) |
| --- | --- | --- |
| `DeviceCpuSerial` | 0/38 | all 38 |
| `DeviceFaer` (`faer_impl`, feature `faer`) | 18/38 | `cho_factor`, `cho_solve`, `cosm`, `coshm`, `expm`, `fractional_matrix_power`, `funm`, `ldl`, `logm`, `lstsq`, `lu`, `lu_factor`, `lu_solve`, `schur`, `sinhm`, `sinm`, `solve_symmetric`, `sqrtm`, `tanhm`, `tanm` |
| CPU BLAS device types (shared `blas_impl`, symlinked as `linalg_auto_impl`; requires per-crate `linalg`) | 38/38 | none |
| `DeviceCuda` (`linalg/func_impl`) | 23/38 | `cosm`, `coshm`, `eig`, `eigvals`, `expm`, `fractional_matrix_power`, `funm`, `logm`, `lstsq`, `schur`, `sinhm`, `sinm`, `sqrtm`, `tanhm`, `tanm` |

Notes on the seed:

- `DeviceCpuSerial` has no linalg impls. That is a legitimate not-implemented
  status for `rt::linalg`, not a bug in the scan.
- The CPU BLAS count reflects the shared implementation files; it does not
  establish that all six device crates have the same forms, dtypes, or behavior.
  KML-specific exceptions exist (`RSTSR:crates-device/rstsr-kml/tests/README.md:14-25`).
- CUDA's 23 trait names match the crate documentation's "twenty-three entries"
  list (`RSTSR:crates-device/rstsr-cuda/src/lib.rs:88,101`), but "entry present"
  is not the same as "all forms/dtypes/conditions" or "verified".
- `DeviceCudaPinned` has no operation traits
  (`RSTSR:crates-device/rstsr-cuda/src/pinned/device.rs:18-20`) and is outside
  this linalg inventory; for compute APIs it is not applicable.
- The scan is trait-name-based and may miss blanket impls, aliases, or forms.
  Treat a count as a direction indicator for the design, not as published data.

A full matrix, if generated, would use the actual API form as the row key. For
example, `eig` on Faer is documented as accepting only the bare form
(`RSTSR:rstsr-linalg-traits/src/traits_def.rs:232-240`) even though a bare
`EigAPI` impl exists; a function-level table would wrongly imply full form
support. The ledger must encode the form difference.

### 6.3 Deliverable: function × backend index (proposed shape)

**Purpose:** let a reader decide whether an operation is implemented for a
device type before reading the detailed page. It should not try to carry every
runtime fact.

**Columns (recommended):**

`API anchor / form` | `DeviceCpuSerial` | `DeviceFaer` | `CPU BLAS device types` | `DeviceCuda` | `Conditions`

Cell vocabulary and route encoding:

- `Implemented — specialized`, `Implemented — generic`,
  `Implemented — fallback chain`, `Not implemented`, `Not applicable`,
  `Conditional — see conditions` (only if the condition text is not already
  represented by the route/conditions fields).
- The words must map to the layer definitions in §3.4; "implemented" never
  implies "verified."
- If a CPU BLAS group differs by library, name the exception inside the cell or
  split the group for that row (e.g. `CPU BLAS except DeviceKML: ... (see
  page)`). The ledger stores per-library records; grouping is presentation
  only.
- The `Conditions` column names feature/runtime conditions in short form
  (e.g. "CUDA: cuSOLVER; f32/f64/c32/c64; `linalg_check_info` changes failure
  report"). Do not use bare footnote signs as the only conditions.

**Feature assumptions:** put them in the table lead-in and/or in column headers.
For an `rt::linalg` table, the devices' API support also requires the relevant
device features plus `linalg`. A cell's `Not implemented` status means "no trait
impl in the workspace for this device" (possibly because a feature is off for
that impl and its API family), not "the vendor library isn't loaded." Say which
kind of absence each row means.

**Sample Table 6-B (illustrative rows only; not the verified ledger).** Assumed
baseline in this sample: RSTSR `0.11.0-alpha.1`, facade features `linalg` +
default (Faer) + `openblas`; the CUDA column additionally assumes the facade is
built with `cuda`, which the facade docs.rs build is not. Exact features and
form lists must be checked against the ledger before publication.

| API / form | DeviceCpuSerial | DeviceFaer | CPU BLAS device types | DeviceCuda | Conditions |
| --- | --- | --- | --- | --- | --- |
| `rt::linalg::eigh` (standard, generalized) | Not implemented | Implemented — specialized (standard and generalized; `linalg` + `faer`) | Implemented — specialized (shared BLAS/LAPACK body; per-device `linalg`) | Conditional — specialized (cuSOLVER; f32/f64/c32/c64; runtime policy gates) | CUDA failure reporting: NaN-fill + poison record by default; `linalg_check_info` for CPU behaviour |
| `rt::linalg::eig` (bare form) | Not implemented | Implemented — specialized (bare form only) | Implemented — specialized | Not implemented | Faer accepts the bare `eig(a)` form only (`traits_def.rs:232-240`); generalized/full form coverage for each device needs form-level records |
| `rt::linalg::lstsq` | Not implemented | Not implemented | Implemented — specialized | Not implemented | CUDA's gap is stated in its "Absent, and why" section (`lib.rs:101-103`) |
| `rt::linalg::cholesky` | Not implemented | Implemented — specialized | Implemented — specialized | Conditional — specialized (cuSOLVER; f32/f64/c32/c64) | Same CUDA failure policy; non-positive-definite input behavior differs from the CPU default |
| `rt::matmul` (same-dtype) | Implemented — generic | Implemented — specialized (faer) | Implemented — specialized (BLAS) | Implemented — fallback chain (cuBLASLt → cublasGemmEx → classic cuBLAS → tiled → naive) | Route depends on dtype and device flags; the chain is described in the CUDA lib docs (`lib.rs:84`) |

Each row should have a stable ID in the generated output (e.g.
`rt::linalg::eigh@standard-generalized`, `rt::matmul@same-dtype`) that the JSON
uses. The labels in the sample are illustrative display forms, not approved
stable IDs.

**Table 6-C. Reverse backend page template** (to be generated per concrete
device type, with a family-level summary where it saves repetition):

1. **Identity.** Device type path, device crate, feature(s), docs.rs link,
   device family, raw storage; for aliases, show resolution.
2. **Construction and state.** Constructors/defaults, thread count, ordinal,
   stream, flags, order; which fields participate in `same_device`. State the
   applicable default-order semantics (link to order page).
3. **Features and build contract.** Required Cargo features and build
   requirements (toolkit pin, linking, OpenMP runtime), with a note that
   docs.rs feature set differs.
4. **Runtime requirements and availability queries.** Hardware/library/
   toolkit requirements; exact query paths and what they return; what they do
   *not* answer. Example: OpenBLAS readme's linking/OpenMP matrix for CPU
   library type; CUDA's `registry::is_available`, cutensor handle availability,
   `compute_capabilities`. Do not invent a unified query.
5. **Coverage summary.** Per API family: implemented / conditional / not
   implemented / not applicable; counts; links to the complete function table
   in the JSON or an appendix. The CUDA crate's "What is implemented" table and
   "Absent, and why" list are the model for content here. Avoid pulling a
   function's conditions away from its row.
6. **Route/fallback details.** Which functions use specialized vendor routes,
   generic paths, or fallback chains; no-fallback policies. Include library
   version/toolkit ranges only when supported by rules or cited code.
7. **Numerical and failure behaviour.** Reference the canonical statements
   (CUDA crate numerical tiers/failure policy; BLAS-specific notes). State
   reproducibility vs CPU identity, tolerance guidance, and whether failures
   raise or are recorded.
8. **Verification.** CI tier and what actually runs; compile-only hardware
   suites; manual-only devices; known test exclusions/skips and their reasons;
   link to the device tests README and CI workflow. Distinguish host tests,
   compile tests, runtime CI, and manual hardware runs.
9. **Known exceptions and links.** KML/gesvd/eigvalsh-style divergences for
   CPU BLAS; CUDA "Absent, and why"; no-operation transfer endpoints.
10. **Generated metadata.** RSTSR version, commit, generation date, schema
    version, feature baseline, JSON URL.

**Verification map (Table 6-D; facts from workflow/policy definitions):**

| Surface / device | CI tier/workflow | Runs on real device in CI? | Notes at this snapshot |
| --- | --- | --- | --- |
| `rstsr-core` / `DeviceCpuSerial` etc. | T1 `tier1-core` (core lib, col-major lib, entries, doctests) | yes (CPU) | Tier list in `RSTSR:rstsr-agents/rules/testing.md:74-76` |
| `DeviceFaer` linalg | T1 `tier1-linalg-traits` (faer tests + SciPy validator) | yes (CPU) | `RSTSR:.github/workflows/tier1-linalg-traits.yml:38`; linalg tests in the workflow |
| `DeviceOpenBLAS` | T1 `tier1-openblas` (conformance via `RSTSR_DEV` linkage) | yes (CPU) | `RSTSR:rstsr-agents/rules/testing.md:74-76`; device tests single-threaded (`:65-67`) |
| Accelerate | T2 macOS workflow exists | likely yes (CPU, macOS) | `RSTSR:.github/workflows/tier2-accelerate.yml`; the policy's T2 list in `testing.md:78-80` does not name Accelerate at this snapshot, so check policy alignment |
| `rstsr-cuda` | T3 `tier3-cuda.yml` (host lib tests; compile hardware suite; facade cuda feature wiring; alloc_trace; doctests compile) | **no** — intentionally no GPU runner | `RSTSR:.github/workflows/tier3-cuda.yml:1-21,58-70`; hardware suite requires a rented GPU |
| MKL / BLIS / AOCL / KML | T4 manual / big-version-change | no CI | `RSTSR:rstsr-agents/rules/testing.md:84-88`; per-crate tests READMEs |
| DLPack CPU bridge | T2 context-gated | n/a | `RSTSR:rstsr-agents/rules/testing.md:78-80` |
| docs.rs builds | not an execution surface | no | build feature sets differ; a successful docs build is not verification |

**CUDA evidence detail:** `entry_linalg_cuda` runs the shared linalg body
(206 tests at the snapshot) on hardware; the shared files are per-file
symlinks, and device hooks cover the NaN-fill/failure contract and solve-oracle
differences (`RSTSR:crates-device/rstsr-cuda/tests/README.md:61-89`). The core
entry has compile-time exclusions in a table with reasons (`:116-136`) and two
runtime skips due to a strided arg-reduction layout restriction (`:138-144`).
Those lists are the best current evidence for per-function conditions/gaps and
should feed the ledger. They should not be pasted wholesale into the book;
link/derive from them.

### 6.4 Reverse backend page context

The reverse page must make its scope explicit: "This page describes device type
`DeviceX` at RSTSR version/commit and feature set F." If several concrete types
share a page (e.g. CPU BLAS family), each function row that is library-specific
must identify the type or say "all except `<type>`", with a link. Grouping is a
presentation choice, never a substitute for per-type records.

A useful split of human information:

- **Top summary** (human scan): device identity, availability queries, linking
  requirements, high-level coverage by API family, biggest gaps, verification
  level. This is what most readers need.
- **Exceptions/conditions table** (human scan): function/form, status, route,
  conditions, evidence. Rows where the device's default status is "implemented,
  unconditional" are omitted here but remain in the complete data set.
- **Complete list** (appendix or JSON): all API forms, generated; link it from
  the summary and state the JSON is authoritative for completeness.

This avoids a giant hand-maintained table while keeping the reverse page useful.
The same data can generate a filtered function × device table with device
columns hidden/kept as needed.

### 6.5 Order and device support: separate presentation

- Use the canonical one-liner or warning notice on each API page and link to the
  order-semantics page (`RSTSR:rstsr-core/src/docs/order_semantics.md`).
- Do not add order columns/rows to the device support index. If an "Order"
  column helps scanning, populate it from the function's order notice, once per
  function, and label it clearly as independent of device support; never create
  a device × order×function table.
- The per-device page states default-order state and how to set it, not a
  per-function order matrix.
- Runtime same-device conditions (§3.3) belong in the API's conditions or a
  concept note, not in the order section's device matrix.

### 6.6 Human scan target vs machine-queryable record

| Property | Human book index | Machine ledger/JSON |
| --- | --- | --- |
| Shape | tall/wide table within a readable page, grouped by API family; limited columns; scannable | long-format records; one per API form × device; fully normalized |
| Keys | link text with stable id in HTML/heading; versioned display | stable ASCII IDs (`api_form`, `device`), schema version; no display-string joins |
| Status | words, with short conditions; may group uniform rows | enums, explicit booleans/conditions, route, failure mode, evidence |
| Completeness | may summarize uniform portions; exceptions always explicit | complete for the declared scope; explicit "not verified"/"unknown" instead of blank |
| Verification | per-device summary and links to evidence | per-record evidence refs/test IDs/tier; no promotion from presence to verified |
| Machine readability | Markdown table only; do not rely on spans/glyphs/HTML | JSON with schema; also emitted Markdown; stable URLs and generation metadata |
| Updates | regenerated from ledger, not hand-edited | generated from source and reviewed; CI checks drift |

If a table is hand-written, it must carry an explicit "manual, not generated"
status, or better, be removed in favor of a generated view. The evidence from
this study is that hand-maintained capability tables drift.

### 6.7 Table context checklist

Before publishing a support table, verify all of:

- [ ] Who/what rows are (API anchors vs semantic forms); grouping and aliases
      resolved; sort order and stable IDs.
- [ ] What columns are (concrete device types, grouped classes with caveats,
      features, order, etc.); columns clearly separated; no conflation.
- [ ] RSTSR version/commit and generated-at date; assumed feature baseline.
- [ ] Legend: every status word and any glyph; `implemented` vs `verified`;
      `not implemented` vs `not applicable`; conditions.
- [ ] Each cell is unambiguous by itself or through an immediately adjacent
      conditions column; no blank cells; no merged cells.
- [ ] Footnote definitions survive the table context; prefer no footnotes.
- [ ] Runtime conditions, failure mode, and verification evidence are either in
      the cell/section or linked at the point of use.
- [ ] A machine-readable companion URL and a statement that completeness
      belongs there; the human table identifies its scope honestly.
- [ ] The table renders correctly in the target output (book MDX and/or
      rustdoc), survives copy/paste/text extraction, and has no unexplained
      glyphs or HTML-only associations.
- [ ] A CI/manual check exists to catch drift against code/tests.

---

## 7. Wording and language conventions

### 7.1 Core support vocabulary

| Term/phrase (recommended) | Meaning | Avoid / use instead | Example |
| --- | --- | --- | --- |
| **device family** | Editorial grouping only | unqualified "backend" / "GPU" if pinned-host or CPU BLAS details matter | "CPU-host devices and CUDA accelerators" |
| **device type** | Concrete Rust type | "device" when the type/value distinction matters | "`DeviceFaer`" |
| **device value** | Runtime instance with state/identity | "device type" for a value | "the device value stored in the tensor" |
| **device crate** | Cargo package that defines the type | "backend" when referring to the package | "`rstsr-openblas`" |
| **backend library** | Native implementation selected by the device/route | "device backend" / "support" | "cuSOLVER", "faer", "OpenBLAS" |
| **compile-time implementation** | Trait impl/feature-gated surface exists | "supported" | "Implemented for `DeviceFaer` when `linalg` and `faer` are enabled" |
| **implemented for** | Code path exists for that type/form | "supported on" (unless qualified) | "Implemented for the CPU BLAS device types" |
| **not implemented** | No implementation exists for that type/form; typed calls fail to compile | "not supported" (without failure mode) | "Not implemented for `DeviceCpuSerial`; a direct call fails to compile" |
| **not applicable** | No meaningful operation in this device's role | "not implemented" when the device is a transfer endpoint | "`DeviceCudaPinned` is not applicable to compute operations" |
| **conditional** | A path exists but has listed runtime conditions | "supported, but ..." / "usually works" | "Conditional on a working cuSOLVER" |
| **not verified** | No evidence at the stated runtime level | "untested" without saying what is untested | "CUDA hardware execution is not verified in CI" |
| **verified** | Evidence at a named level for a named scope | "verified" alone | "Runtime-tested in tier3-cuda on a rented A100 (manual)" — only if true |
| **route: specialized / generic / fallback chain** | How the implementation is selected | "fast" / "supports" | "Implemented — fallback chain (see CUDA device page)" |
| **requires / conditioned on** | Precise precondition | "available on" (implies more) | "Requires a working cuSOLVER at runtime" |
| **capability gate** | Rule admission check | "support query"/"performance query" | "`compute_capabilities()` reports gate admission, not speed" |
| **feature** | Cargo feature | "option"/"mode" | "the `linalg` feature" |

"Support" is not forbidden in narrative prose, but avoid it as a normative
status without a qualifier in tables, headings, and API contracts. Prefer the
specific layer: implemented / implemented with conditions / verified / route.

### 7.2 Sentence patterns

- **Uniform**: "This function is implemented for every in-tree device type;
  its contract has no device-specific preconditions." Only use after ledger
  validation; consider naming the version/commit rather than "in-tree" if the
  list is not generated. For API docs, "Every device type in this crate's
  dependency closure implements this function" is usually not checkable by the
  reader; prefer listing the device types when the list is not trivially
  generated.
- **Absence**: "Not implemented for `DeviceCpuSerial`: a call with this device
  fails to satisfy the trait bound and fails to compile. Use `<alternative>` for
  a CPU serial implementation of `<related operation>`." Name alternatives only
  when they exist; do not imply unsupported functions are planned.
- **Runtime condition**: "For `DeviceCuda`, this entry requires a working
  cuSOLVER and a dtype in {f32, f64, c32, c64}. `eigh_f` returns the error if a
  runtime condition or policy is not met; `eigh` panics."
- **No fallback**: "The cuTENSOR path has no fallback engine: without
  `libcutensor`, both entries decline." Do not write "falls back to CPU" unless
  the code does.
- **Numerical difference**: "Reduction results are reproducible from run to run
  but are not guaranteed bit-identical to the CPU; compare floating-point
  results with a tolerance." Avoid promising a specific tolerance for all
  functions; use the documented test/contract tolerance only when it is part of
  the API contract.
- **Failure behavior**: name the mechanism (`UnImplemented`, `InvalidValue`, a
  panic, unverified) rather than "throws" or "errors"; Rust has no exceptions.
- **Unknown/unverified**: "The CUDA hardware test suite is compile-checked in
  CI but not executed there; runtime verification is manual." Avoid "verified
  green" and avoid treating doc tests as hardware tests.

### 7.3 Tense, voice, and versioning

- Present tense for current facts: "The call requires ...", "The entry returns
  ...". Avoid "will" and future roadmap language in support tables; roadmap
  items belong in a separately labelled "planned" section with issue links and
  must not be counted in the matrix. The stale "We will try to support CUDA ...
  in near future" sentence is an example of why.
- Avoid "currently" as the only version marker. If a limitation may change,
  scope it: "in RSTSR X.Y, not implemented"; the generated page carries the
  version/commit so "not implemented at this snapshot" is precise. For a
  design contract, phrase it without a version if it is stable.
- Use "the call/implementation" rather than "we"; avoid marketing or
  comparative performance claims. The docs are reference material.
- Define overload/type concepts before using them: "A device value carries the
  ordinal, stream, flags, and default order"; then later use "device value"
  consistently. Avoid switching between "device", "backend", and "library" for
  the same concept in a paragraph.
- Warnings are for misuse or a contract that can surprise (e.g. order-dependent
  results, mixing default orders, compile-time feature interactions). Routine
  device conditions are not warnings; put them in a note/section/list. Be
  explicit about consequences rather than using exclamation marks.

### 7.4 Runtime-query caveats and promise hygiene

- State exactly what a query means and what it does not mean:
  - `torch.accelerator.is_available` is a good comparator because it defines
    "built + drivers + at least one visible device" and delegates to the backend
    (web page cited in §2.1).
  - RSTSR's `DeviceCuda::compute_capabilities()` reports "the gate admits the
    call; not a promise of engagement or speed" and is host-only (ADR-0017;
    source docs). Documentation must carry that limitation rather than converting
    `resolvable` into "who supports it."
  - No runtime query should be described as proving correctness or
    bit-identity with another device.
- Do not turn a performance-derived observation into a support rule. ADR-0017
  explicitly rejects per-card tables and engagement tables as rules
  (`RSTSR:rstsr-agents/adr/adr-0017-cuda-linalg-cutensor-compute-policy.md:115-119`).
  If probe results are useful, publish them as labelled, dated illustrations,
  not as the support contract.
- Do not promise speed or parity from the presence of a specialized route. The
  route table answers "which path," not "how fast."
- Do not claim "same result on every device" unless the numerical-tier source
  supports it. CUDA's source explicitly promises different things (bit-identical
  elementwise, differently ordered deterministic reductions, implementation-
  different transcendentals) and states that identity with the CPU is not worth
  buying (`RSTSR:crates-device/rstsr-cuda/src/lib.rs:113-152`). Use that tiered
  language, or link to it; do not collapse it to "results may vary."
- Do not cite roadmap or human local notes as policy. Device support must trace
  to code, tests, ADRs, or the ledger.

### 7.5 Links and docs.rs language

- Use intra-doc links for types present in the current docs.rs build; use
  absolute URLs or plain code names for `DeviceCuda`, `DeviceMKL`, etc. in facade
  docs. Never require a book page to discover a compile-time limitation.
- A book link is an expansion, not the only source. Conversely, a docs.rs page
  need not reproduce the entire device explanation; it should state the item's
  contract and link for context.
- Mention feature gating precisely: "requires the `linalg` feature" vs
  "the `linalg` feature is enabled in this docs build." The latter describes
  docs.rs, not the user's project.
- Version labels and generated notices should say what was checked: "generated
  from the capability ledger at commit X" or "manually reviewed against
  commit X"; do not leave stale `rstsr_meta` values on a table that claims
  current support.

---

## 8. AI-agent affordances

### 8.1 Current state

At the snapshot there is no `llms.txt`, no `llms-full.txt`, no published
machine-readable device-support matrix, no public API ID index, and no
agent-oriented docs entry point in the book; these absences are recorded in
`findings/rstsr-current-state.md` §8. docs.rs exposes rustdoc JSON as an
external platform artifact, but that is per crate and reflects only the built
feature set; it cannot answer multi-device coverage or runtime conditions. The
existing machine-readable artifacts are repository-internal (coverage CSVs,
parity scripts, tests), not published support data.

### 8.2 Source-of-truth map and generation boundary

Use one capability ledger as the canonical home for volatile device facts. The
ledger is curated structured data, validated against code/tests; it is not
auto-derived from trait impls alone, because form/dtype/runtime/evidence facts
are not all present in a trait impl inventory. Suggested division:

| Fact | Current authority at snapshot | In the target design | Validation/evidence |
| --- | --- | --- | --- |
| Device type list, crate, feature names | Cargo manifests, device crate source | Device records in ledger; generated tables | `cargo metadata`/feature parsing; a missing device feature or crate is a failure |
| Which function/forms are implemented for a device | Trait impls; function bodies; feature gates | API form records + support records | Impl inventory from code/rustdoc JSON per feature set; compile checks; forms reconciled with overload list |
| Runtime conditions (libraries, hardware, dtype/layout/policy) | Gate functions/source; crate docs | Structured conditions with source refs | Host-side gate tests where available; hardware tests where possible; manual review for vendor-only facts |
| Call failure mode | Function/trait docs and source (`_f` wrappers, panic wrappers) | `failure_mode` + conditions | Source checks; compile-fail tests/doctests or focused tests |
| Route/fallback | Implementation code | `route` + detail | Code review/source references; CUDA route tests/manual; no guess |
| Verification level | Test selection, skips, CI workflows | Evidence references and tiers | Map test target/file to API form; CI configuration; hardware runner presence |
| Numerical contract | CUDA crate docs; numerical tests | Reference to canonical prose + tier identifiers | Numeric test classes; ADR/PR review; do not duplicate formulas |
| Order behavior | API policy/docstrings; order semantics page | Separate function-level metadata or separate registry | API policy checks; col-major test coverage |
| Device identity/state | Type docs/source | Concept page + device records | Unit/source tests; same_device tests where present |

**Stable prose vs volatile facts:**

- Hand-written concept pages, how-to pages, and ADRs carry the mental model,
  rationale, and procedures; they should avoid enumerating volatile per-function
  coverage. They may state stable design facts (e.g. static dispatch) and
  features (with version scoping where needed).
- The ledger and generated tables carry volatile facts; they are versioned,
  dated, and regenerated. Never duplicate the complete matrix in hand-written
  prose.
- The API page's `# Device support` text may be generated from the ledger, or
  hand-authored and validated. If hand-authored, a CI check should at least
  verify the device list/status against the ledger for each covered anchor;
  otherwise drift is guaranteed. The policy's existing "manual mirror first,
  scripted generation later" default for NumPy differences should not be
  applied blindly here: the device × form matrix makes drift likely sooner, and
  the table can be generated cheaply from structured data.

### 8.3 Proposed capability ledger schema

Use a long format with one support record per (semantic API form, concrete
device type); JSON as the published form, with a source YAML/TOML (choice left
to implementation). The mapping below is the important part; field names can be
adapted.

**Top-level metadata**

| Field | Purpose |
| --- | --- |
| `schema` | e.g. `rstsr-capability/1`; versioned so agents can depend on shape |
| `rstsr_version`, `git_commit`, `generated_at` | exact snapshot; no untagged facts |
| `feature_baseline` | which Cargo feature combinations the published view assumes (docs.rs and/or all in-tree features) |
| `scope` | which API families/crates are covered and which are excluded (avoid implying completeness) |
| `docs_root`, `json_url`, `book_url` | canonical links |

**Device records**

| Field | Purpose / example |
| --- | --- |
| `id` | stable ASCII ID (`cpu-serial`, `faer`, `cpu-blas-openblas`, `cuda`, ...) |
| `display_name`, `rust_type`, `crate`, `family` | identity and display; `family` is editorial and explicitly not a Rust type |
| `features` | required features to compile the device/crate (context-dependent on API family; model carefully) |
| `docs_url` / `book_anchor` | links |
| `availability_queries` | list of exact paths/semantics or `none`; e.g. CUDA registry query, cutensor availability, capability report |
| `identity` | human-readable summary of `same_device` semantics; source ref |
| `order` | default-order source and setter; concept link (not per-function support) |
| `runtime_requirements` | toolkit/library/linking/OS requirements; source refs |
| `verification` | tier, what runs in CI, hardware/manual status, test docs link |

**API form records**

| Field | Purpose |
| --- | --- |
| `id` | stable ID for the API form; e.g. anchor + semantic form (`rt::linalg::eigh@standard`) |
| `rust_path`, `anchor_url` | public path and link |
| `form` | semantic form label and/or signature key; maps to the Overload List; document the mapping |
| `family` / `feature` | API family and the feature that must exist for the item (e.g. `linalg`) |
| `order` / `order_notice_ref` | separate order behavior; never device-specific unless documented |
| `doc_ref` | source doc / generated section location |
| `aliases`/variants inheritance rule | optional, if not represented as separate rows |

**Support records**

| Field | Purpose / values |
| --- | --- |
| `api_form_id`, `device_id` | keys; no display-string joining |
| `status` | `implemented` / `not_implemented` / `not_applicable`; optional `conditional` only if it is a distinct status in your model (prefer conditions on implemented) |
| `route` | `specialized` / `generic` / `fallback_chain` / `none`; `route_detail` free text |
| `conditions` | structured list: `kind` (`feature`, `runtime_library`, `hardware`, `dtype`, `layout`, `form`, `compute_policy`, `workspace`, `os`, ...) + `text` + optional `query`/`source_ref`; no important conditions only in a free-text note |
| `failure_mode` | `compile_error`, `error_result`, `panic`, `unverified`, `not_applicable`, ...; name exact error/panic where applicable |
| `evidence` | `implementation_source`, `tests` (stable test IDs/paths), `ci_tier`, `runtime_ci` (bool), `hw_ci` (bool), `manual_verified` (bool), `notes`; absence is explicit (`unverified`) |
| `numerical_ref` | link to contract rather than copying; optional tier id |
| `doc_anchor` | link to the generated/hand-written API `# Device support` and its anchor |
| `source_ref` | code paths/lines or PR/ADR references used to derive the row |
| `last_reviewed` | optional; generated tables carry a global date, per-row dates only if curated |

**Illustrative record (not a complete/verified ledger):**

```yaml
# shape illustration only; values require ledger validation
- api_form_id: rt::linalg::eigh@standard
  device_id: cuda
  status: implemented
  route: specialized
  route_detail: cuSOLVER (syevd for standard, sygvd for generalized)
  conditions:
    - kind: runtime_library
      text: requires a working cuSOLVER
    - kind: feature
      text: rstsr facade built with `cuda` and `linalg`
    - kind: dtype
      text: f32, f64, Complex<f32>, Complex<f64>
    - kind: compute_policy
      text: requested policy must be admitted by the device's gate
      query: DeviceCuda::compute_capabilities
  failure_mode: error_result (eigh_f); panic (infallible eigh)
  evidence:
    runtime_ci: false        # no GPU runner
    hardware_ci: false
    compile_ci: true         # hardware suite compiled, not run
    tests: "shared linalg body; entry_linalg_cuda"
    manual_verified: unknown
  numerical_ref: rstsr-cuda crate docs, "Numerics" and "Linalg: failure reporting"
  doc_anchor: rstsr::prelude::rstsr_funcs::linalg::eigh#Device-support
```

Do not over-specify field values not yet audited: e.g. whether a particular
CUDA eigh test ran manually at this commit is unknown to this report (§10.3).
`manual_verified` must be `unknown`/absent until evidence exists.

### 8.4 Generated artifacts

1. **JSON** (`capability-ledger.json` or similar) published alongside the book
   and/or in the repository: complete, long-format, schema-versioned; the
   machine's authoritative query surface.
2. **Markdown/book views** generated from the JSON:
   - function × backend index (grouped, with links);
   - reverse device pages (summary + exceptions + links to complete list);
   - per-API `# Device support` blocks (or CI validation of hand-written
     blocks);
   - optionally per-page Markdown siblings for agents.
3. **Human concept pages** remain hand-written and link to generated data.
4. **Optional `llms.txt`** pointing to the concept page, the device index, and
   the JSON; do not duplicate the entire matrix as prose in it. If a
   Markdown representation is offered, generate it from the ledger rather than
   converting HTML: PyTorch's `.md` conversion demonstrably drops footnote
   definitions and breaks spanned headers/table headers
   (`findings/pytorch.md` §6; `scratch/pytorch-docs/`).
5. **Versioned URLs**: docs.rs deep links for items, book anchors, and a
   versioned JSON URL; generated pages display commit/date. Versioned data makes
   "not implemented at X" precise and avoids the current 0.3.5-page drift.

### 8.5 CI and validation

Proposed checks (some can be scripts, not necessarily a new crate):

- **Schema validation** of the ledger; unique keys; required fields; enum
  values; known device/API IDs; no blanks where "unknown" is needed.
- **Inventory reconciliation:**
  - every public API form in scope has at least one support record or an
    explicit exclusion rule;
  - every support record's device ID exists in the device list;
  - implemented rows correspond to a discoverable impl/route in the expected
    feature set (static scan/rustdoc JSON); code that adds an implementation
    without ledger rows fails the build;
  - form IDs map to the existing overload list; aliases/variants follow the
    declared inheritance rule.
- **Evidence truthfulness:**
  - a row cannot claim `runtime_ci: true` unless the mapped CI tier has a
    runner capable of that hardware (currently CUDA does not; see Table 6-D);
  - `compile_ci` requires a workflow step that compiles the test suite;
  - test IDs/paths resolve; known excluded tests/skips are represented as
    conditions/evidence, not omitted;
  - manual-only devices (MKL/BLIS/AOCL/KML) cannot be labelled runtime-CI;
  - doc tests alone are not hardware verification.
- **Documentation generation/consistency:**
  - generated tables/pages are current (diff check); generated notices include
    version/commit/date;
  - every docs.rs device page has the expected device record and links;
  - intra-doc and cross-page links resolve under their actual feature sets
    (facade docs.rs feature set and each device crate's docs.rs set);
  - book build succeeds; generated anchors/IDs stable;
  - hand-written claims in docs are checked against the ledger where
    possible; stale counts/test numbers are generated or removed.
- **No promotion from presence to verification:** the validation can enforce a
  shape, but a human/ledger review must supply verified evidence. Automation
  should flag missing evidence, not infer it.
- **Runtime conditions:** ideally derived from or tested by the same gate logic;
  at minimum, the source reference for each condition is reviewed. For CUDA,
  the host-only gate tests are the available automated evidence; do not treat
  them as GPU execution evidence.

### 8.6 Agent-facing guidance (minimal, non-prose duplicate)

- Give agents a stable discovery path: `llms.txt` → concept page → JSON/index
  → docs.rs anchors. A human-facing generated index and the machine JSON should
  share IDs.
- Include explicit glossary terms and what they exclude (device type vs value;
  implemented vs verified; backend library vs crate; order vs capability).
- Provide a concise "if unsupported" guide: compile error → check features and
  device type; runtime error → check vendor libraries and capability report;
  verification → see evidence table. This prevents agents from inferring
  support from a trait impl or docs.rs presence.
- Do not create an AI-only prose narrative that hardcodes capabilities; it will
  drift and is not needed. Prefer structured facts plus stable explanatory
  pages. This is consistent with the absence finding for RSTSR at the snapshot
  and avoids inventing an AI product requirement.

### 8.7 Do nots for the machine surface

- Do not publish a table as the only machine-readable artifact if its cells
  contain merged semantics; publish long-format records and generate tables.
- Do not use "blank" as "unknown" without an explicit `unknown`/`unverified`
  state; SciPy's legend documents its blank, but RSTSR can do better with an
  explicit evidence field.
- Do not allow a search/agent interface to treat docs.rs rustdoc JSON as the
  support source: it is feature-set-limited and omits device crates.
- Do not let generated docs claim tests/CI where the runner cannot execute them.
- Do not put roadmap statuses ("planned", "not translated yet") in the same
  enum as implemented/not implemented; keep them separately linked to issues, and
  do not count them as support.

---

## 9. Transferable design choices for RSTSR

### 9.1 Borrow

1. **PyTorch's three-part availability definition and compile-vs-runtime
   separation.** "Built, required drivers present, at least one device visible"
   is a strong definition to adapt; `is_built` vs `is_available` separates
   install capability from runtime device visibility
   (`PT:docs/source/notes/mps.md:14-25`;
   `https://docs.pytorch.org/docs/2.15/generated/torch.accelerator.is_available.html`).
   RSTSR's mapping: crate feature/target compiled in → linked/loaded vendor
   library → visible device/hardware. Also borrow `torch.accelerator`'s
   device-agnostic layer idea in a static-generics form: document a
   device-generic API style and show backend-specific modules for extra APIs.
2. **Per-operation caveats for exceptional behavior**, placed next to the
   operation. PyTorch's `median` warning and `linalg.cholesky_ex` CUDA
   synchronization note are models
   (`https://docs.pytorch.org/docs/2.15/generated/torch.median.html`;
   `https://docs.pytorch.org/docs/2.15/generated/torch.linalg.cholesky_ex.html`;
   also `PT:torch/_torch_docs.py` around the addmm `out_dtype` note,
   <https://docs.pytorch.org/docs/2.15/generated/torch.addmm.html>). RSTSR
   should keep these in the API contract, not only in a book note.
3. **CuPy's scope-local limitation lists.** ROCm-specific limitations belong
   on the install/runtime page; cuSOLVER/ROCm per-op gaps belong on operation
   pages (`CUPY:docs/source/install.rst:423-515`;
   `CUPY:cupy/linalg/_decomposition.py:484-501`). RSTSR's analog: device-level
   linkage/toolkit rules on device pages, form/dtype/failure rules on API
   pages.
4. **JAX's direct per-op "CPU only"/"backend" statements.** "Currently
   implemented on CPU only" is clearer than burying a gap in a guide
   (<https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.hessenberg.html>;
   <https://docs.jax.dev/en/latest/_autosummary/jax.numpy.linalg.eigvals.html>).
   RSTSR should borrow the directness and add its richer device/condition
   vocabulary.
5. **SciPy's metadata→docs+tests pipeline and legend discipline.** One
   capability declaration should generate the docs table and the test marks;
   the legend should distinguish supported, unsupported, out of scope, and
   undocumented
   (`SCIPY:scipy/_lib/_array_api.py:910-1010`;
   `SCIPY:doc/source/array_api_capabilities_table.py:142-151`). Borrow the
   pipeline, not the blank ambiguity or the library-vs-device axis.
6. **OpenBLAS's runtime compatibility matrix and context.** Its table is scoped
   "verified against OpenBLAS 0.3.34 ... Linux/GNU", and its prose explains why
   OpenMP is a default and what it costs. Borrow the discipline of tying
   runtime/linkage/toolchain conditions to a scope and a source/version. It is
   more useful to a RSTSR user than a bare "yes" cell.
7. **xtensor's orthogonal layout axis.** Keep order/default-layout as a
   separate documented axis; do not multiply capability tables by it
   (`XTENSOR:docs/source/container.rst:20-38`).
8. **The CUDA crate's "What is implemented" / "Absent, and why" / numerical
   tiers** as the content model for reverse device pages, and the OpenBLAS
   readme's linking/threading matrix as the content model for CPU runtime
   conditions. The material exists; it needs to be canonical, linked, and
   audited.
9. **Array API/DLPack's conceptual separation** of device support APIs, device
   objects, and cross-library identity/copy scope. Use it to bound claims:
   device identity across libraries, and DLPack device-id mapping, are
   protocol-specific (`ARRAYAPI:spec/2024.12/design_topics/device_support.rst`;
   `DLPACK:docs/source/python_spec.rst`).

### 9.2 Adapt

1. **One versioned capability ledger as the canonical source** (schema in
   §8.3), with the human book views and API sections generated/validated from
   it. The PyTorch finding that per-op support is scattered and the RSTSR
   observation that hand-written tables drift both point to this. This extends
   the existing NumPy-differences three-layer pattern rather than replacing it.
2. **Static-dispatch semantics as the first-class mental model.** The concept
   page and API docs must say that device support is a type-level trait-impl
   fact, with no runtime switch of device types; runtime variation happens
   inside a device via route/gates/flags. Map this to a "reading compile errors"
   how-to. PyTorch's runtime device objects cannot be copied directly.
3. **A feature- and form-aware `# Device support` section** placed with the
   API contract. Use the §4.4 example, not a per-page one-off narrative. Include
   exact failure mode and numerical/failure-policy references.
4. **Function × backend index plus reverse device pages generated from the same
   data.** Group CPU BLAS for presentation only; keep per-type exceptions.
   Reverse pages should summarize evidence/CI truthfully (Table 6-D).
5. **Docs.rs self-containment.** Use the CUDA crate's own docs for CUDA type
   details, but keep the call's complete contract on the facade function page
   with absolute links. Fix the facade readme table for the docs.rs feature set
   or move it; do not use the published readme as a support matrix.
6. **No alias-based claims.** Resolve `DeviceCpu`/`DeviceBLAS` in the explanation
   and in generated rows; never list them as if concrete types.
7. **Evidence tiers in the product.** Adopt the CUDA/CI distinction in RSTSR's
   support pages: supported-but-unverified is not the same as verified; host
   tests and compile-only tests are not hardware verification. This is a docs
   requirement, not an internal QA detail, because users cannot know a CUDA
   function's evidence status otherwise.
8. **Deliberate "not applicable" cases.** Include transfer endpoints and
   host-closure operations (`mapv`) as not-applicable, with the device's role
   stated. Do not turn every absent operation into the same "not implemented"
   bucket; the CUDA absence list already distinguishes "no caller," "not
   translated yet," and "unimplementable on accelerators"
   (`RSTSR:crates-device/rstsr-cuda/src/lib.rs:91-103`).
9. **The order page and device page cross-link** but remain separate. Use the
   canonical one-liners/warnings; no order multiplication.
10. **Generated agent-facing Markdown/JSON** from structured data. Do not
    scrape or convert rendered HTML; avoid the table/footnote degradation
    observed in PyTorch's generated Markdown (`findings/pytorch.md` §6).

### 9.3 Do not copy

1. **Do not adopt a single "current accelerator" or globally selected device**
   assumption. RSTSR tensors carry their device value and device types are
   static; design around per-tensor/per-type semantics, not a process-global
   current accelerator. (PyTorch's current-device semantics solve a different
   model; a global current device would conflict with RSTSR's device value
   identity included in `same_device`.)
2. **Do not make "supported" an unqualified status**, especially across
   implementation, route, runtime, and verification; it is the word this whole
   design exists to replace.
3. **Do not copy PyTorch's runtime exception/dispatch model** (dynamic device
   objects, fallback silently changing the device) into RSTSR. RSTSR has static
   device types and internal route selection; do not imply implicit CPU
   offload. An absent trait impl is a compile error; a missing vendor library is
   a runtime condition.
4. **Do not use implicit fallback as a universal safety net.** The CUDA
   cuTENSOR entries explicitly have no fallback engine and decline by name;
   document that. Do not copy a generic "falls back to CPU" expectation.
5. **Do not copy NumPy's CPU-only `device="cpu"` model.** It would mislead users
   into thinking supports/availability is a runtime string property; RSTSR's
   device is type-level and checks are static plus runtime conditions.
6. **Do not copy per-card or per-routine performance/engagement tables** from
   vendor probing. ADR-0017 rejects them as unstable and overfit; compute
   capability gates encode vendor-documented requirements only. Label probes
   as illustrations if used at all.
7. **Do not rely on hand-maintained matrices** (current readme/book tables and
   the existing stale claims). They already drift across devices and versions.
8. **Do not preserve SciPy's "blank means undocumented" ambiguity** as a model
   for a support matrix; RSTSR should have explicit `unknown`/`unverified`
   status/evidence. Also do not collapse SciPy's array-library/CPU/GPU axis into
   RSTSR's concrete device types; they are different granularities.
9. **Do not let the book be the only place device facts live, or let docs.rs
   link to absent types.** The book can explain the concept and index; the
   item page must answer its own device contract.
10. **Do not treat feature badges, compile-only tests, or docs builds as
    verification.** Feature badges are a start but not a support matrix; CUDA's
    no-GPU-runner policy is honest but means hardware support is not
    CI-verified. Copy the honesty, not a false assurance.
11. **Do not copy xtensor's layout-as-template-parameter machinery.** RSTSR
    already has its own order system; borrow only the orthogonality lesson.
12. **Do not create an AI-specific prose branch** of capability facts or infer
    support from docs.rs implementor lists; use the ledger, evidence fields, and
    stable links.

### 9.4 Recommended architecture

```text
authoritative sources:
  trait impls + generated API surface + feature gates
  runtime gate functions / library probes / compute-capability rules
  tests, test selection/skips, CI workflows, device tests READMEs
  order semantics + API policy (separate axis)
        |
        v
  capability ledger (curated, schema-versioned; YAML/TOML)
        |
        +--> validation in CI (inventory, features, test mapping,
        |                        evidence truthfulness, schema, links)
        |
        +--> machine JSON (stable IDs, one record per API form x device)
        |
        +--> generated human views:
        |      - full function x device index (book)
        |      - reverse device pages (book)
        |      - per-API '# Device support' blocks (rustdoc) or CI validation
        |      - optional Markdown siblings / llms.txt pointers
        |
        +--> hand-written concept/how-to/explanation pages
               (stable mental model; no volatile per-function matrix)
```

Do not make the ledger a second copy of implementation truth; derive what can
be derived and reference what cannot. Device identity/state and the order
concept stay in hand-written concept pages with code links and tests; numerical
guarantees remain in the canonical numerical prose (CUDA crate docs/ADRs) and
are referenced by the ledger. The ledger owns the *documented support claim* and
its evidence, not the contracts themselves.

### 9.5 Suggested first steps (low risk, high leverage)

1. Add the concept page and fix the stale readme/book facts with an explicit
   version banner; do not wait for full ledger automation to correct the
   CUDA/HIP-future and generalized-eigh statements.
2. Define the ledger schema and seed it for one API family (`rt::linalg`) and
   the known devices (CPU serial, Faer, CPU BLAS, CUDA, CUDA pinned), including
   the CPU BLAS shared-body/symlink exception and KML-specific divergences.
3. Generate the function × backend table for that family and the CUDA reverse
   page from the seed; compare against the CUDA crate docs and the tests
   README. Use that pilot to settle grouping and conditions display.
4. Add the `# Device support` section policy slot and draft the generated or
   validated blocks for the twelve-ish most-used anchors (e.g. `eigh`, `eig`,
   `lstsq`, `cholesky`, `solve_general`, `qr`, `svd`, `matmul`, `tensordot`,
   `einsum`, `to_device`, `allclose`). The linalg pages currently have no
   docstrings, so even a minimal correct block is an improvement.
5. Add validation for the cases that already bite: feature-set docs builds,
   absence of GPU verification claims, link resolution, stale generated tables.
6. Publish the JSON and a short agent/glossary entry point. Add `llms.txt` only
   if there is a maintained consumer path; it should point, not duplicate.

### 9.6 Evidence and uncertainty for the design

The design above deliberately separates "the code has this path" from "this path
is verified" and "this path is fast." Its main risks are maintenance (ledger
drift), overgeneralisation (groups that hide KML-like exceptions), and
false assurance (manual/compile-only evidence described as verified). The
strongest evidence for the maintenance concern is the current stale book/readme
claims and the static/code discrepancy on CUDA `is_available`; the strongest
evidence for the evidence concern is the CUDA workflow's explicit no-GPU-runner
policy. Both are in the snapshot, and both argue for generation plus scoped
honesty rather than a new hand-made table.

---

## 10. Evidence and citations

### 10.1 Snapshot table

| Artifact | Version/commit | Local path or URL | Notes |
| --- | --- | --- | --- |
| RSTSR | `0.11.0-alpha.1`, `ee3caaab5c7c8d9d8df8fe1d2a64ae7722bf437c`, 2026-12-16 | `/home/a/rstsr_pack/rstsr` | source of truth for this report; clean worktree |
| RSTSR book | unversioned Docusaurus | <https://restgroup.github.io/rstsr/>; `RSTSR:book/` | no versions.json; pages carry `rstsr_meta` |
| RSTSR docs.rs | observed `rstsr 0.10.4` | <https://docs.rs/rstsr/latest/> | used only to verify rendered-page mechanics and the current bare linalg page |
| PyTorch local | `d3c95b826330be0e72f45328fe9a9453166763c2`, version `2.17.0a0`, 2026-12-16 | `~/Git-Others/pytorch` | sparse checkout; published stable pages are 2.15.0 |
| PyTorch stable docs | 2.15.0 | <https://docs.pytorch.org/docs/2.15/> | generated `.md` siblings fetched for addmm/median/cholesky_ex/accelerator.is_available |
| CuPy | `8f7a35d1613d06cc1d885b92a80750d9bc817805`, `14.3.0.dev0`, 2026-10-19 | `~/Git-Others/cupy` | |
| NumPy | `48fecee5453aa1d31e6b79dcb3969dc1a6d1a891`, 2.5.2, 2026-08-08 | `~/Git-Others/numpy` | |
| SciPy | `791ccf2df0947f370849fb3fe567420fe06a8390` (git describe `v0.17pre-23678-g791ccf2df0`; metadata version `2.0.0.dev0`), 2026-08-08 | `~/Git-Others/scipy` | |
| Array API spec | `ff497ed83220372eb689a4fb0878c831470f93bc`, 2026-07-22 | `~/Git-Others/array-api` | spec dirs through 2025.12; device-support citations use `spec/2024.12` |
| DLPack | `94485e23519bc30e22a18397a9c8ff1ea6b2b81e` (git describe `v1.3-4-g94485e2`), 2026-08-12 | `~/Git-Others/dlpack` | |
| xtensor | `eb899eab6b11cffb8bd3fd1efa4873ec3b4137c3`, 2026-11-11 | `~/Git-Others/xtensor` | |
| ndarray | `53df84ade302c5d4d49b91aa6e4a18d252d26cc2`, 0.17.2, 2026-10-23 | `~/Git-Others/ndarray` | |
| JAX docs | web only, accessed 2026-12-16 | <https://docs.jax.dev/en/latest/> | no local checkout |
| NumSharp | not usable | scratch `scratch/numsharp-docs/` | no device-support table found in reachable docs; source not inspected |

### 10.2 RSTSR evidence index

Device model and storage:

- `RSTSR:rstsr-core/src/storage/device.rs:3-9,217` — `DeviceBaseAPI` (identity,
  default order), `DeviceRawAPI`, `DeviceAPI`;
- `RSTSR:rstsr-core/src/lib.rs:35-49` — feature gates and `DeviceCpu` alias;
- `RSTSR:rstsr-core/src/feature_rayon/device.rs:6-44,62-80` — rayon device base
  and thread semantics;
- `RSTSR:rstsr-core/src/device_faer/device.rs:6-59` — Faer constructor and
  `same_device`;
- `RSTSR:rstsr-core/src/device_cpu_serial/device.rs:9-21` — serial identity;
- `RSTSR:rstsr-core/src/docs/order_semantics.md:1-45` — device default order
  semantics;
- `RSTSR:rstsr-common/src/flags.rs:42-66` — `FlagOrder` and compile-time default.

Linalg surface and implementation sources:

- `RSTSR:rstsr-linalg-traits/src/traits_def.rs:6-130` — 38 trait/function
  families; generated functions have no docstrings;
- `RSTSR:rstsr-linalg-traits/src/traits_def.rs:232-240` — `EigSide` form
  difference (Faer bare form);
- `RSTSR:rstsr-linalg-traits/src/faer_impl/eigh.rs:74-126,248-350` — Faer
  standard/generalized eigh impls;
- `RSTSR:rstsr-linalg-traits/tests/test_faer_func/func_f64.rs:571` and
  `func_c64.rs:395` — generalized eigh tests;
- `RSTSR:rstsr-linalg-traits/src/blas_impl/` and the
  `.../linalg_auto_impl/eigh.rs` symlink — shared BLAS body;
- `RSTSR:crates-device/rstsr-cuda/src/linalg/func_impl/` — CUDA 23 linalg
  entries;
- `RSTSR:crates-device/rstsr-cuda/src/lib.rs:77-111` — implemented table,
  absence list;
- `RSTSR:crates-device/rstsr-cuda/src/lib.rs:113-171` — numerical tiers and
  linalg failure policy;
- `RSTSR:crates-device/rstsr-cuda/src/lib.rs:173-181` — test commands;
- `RSTSR:crates-device/rstsr-cuda/tests/README.md:1-155` — entries, 23-entry
  conformance body, compile-time exclusions, runtime skips;
- `RSTSR:crates-device/rstsr-kml/tests/README.md:8-25` — KML-specific
  divergences;
- `RSTSR:crates-device/rstsr-openblas/readme.md:33-75` — linkage/OpenMP
  compatibility matrix and version scope;
- `RSTSR:crates-device/rstsr-cuda/src/pinned/device.rs:9-33` — pinned host
  transfer endpoint, no operation traits;
- script/output: `scratch/multi-device-docs/linalg_inventory.py`,
  `linalg_inventory.out` (this research).

CUDA runtime, features, and capability state:

- `RSTSR:crates-device/rstsr-cuda/src/device.rs:17-42,48-59,678-682` —
  device docs/fields/constructors/identity;
- `RSTSR:crates-device/rstsr-cuda/src/device.rs:501-521` — compute capability
  queries;
- `RSTSR:crates-device/rstsr-cuda/src/compute_mode.rs:45-75,162-200,210-258,315`
  — output types, policies, capability entries/report/family (line numbers
  approximate endpoints; see exact anchors in text);
- `RSTSR:crates-device/rstsr-cuda/src/flags.rs:1-60` — runtime flags and
  failure flag;
- `RSTSR:crates-device/rstsr-cuda/src/registry.rs:133-143` — `device_count`/
  `is_available` (code) vs `einsum/doc.md:23,35` (prose);
- `RSTSR:crates-device/rstsr-cuda/src/einsum/doc.md:23,26,35` — the
  `catch_unwind` probe statement (apparent drift);
- `RSTSR:crates-device/rstsr-cuda/Cargo.toml:49,53,123-124` — docs pin,
  cuTENSOR feature, docs.rs features;
- `RSTSR:rstsr-agents/adr/adr-0017-cuda-linalg-cutensor-compute-policy.md:60-101,115-119`
  — gates, capability report, no per-card/per-routine tables as rules.

Docs, policy, and navigation:

- `RSTSR:rstsr-agents/skills/api-doc-conventions/SKILL.md:30-44,54-100,132-231`
  — scope, tiers, canonical structure, order rules, escape hatch;
- `RSTSR:rstsr-agents/rules/testing.md:50-67,70-88` — doctest verification,
  symlinks, runtime skips, tiers;
- `RSTSR:.github/workflows/tier3-cuda.yml:1-21,58-70` — no GPU runner, compile
  only hardware suite;
- `RSTSR:.github/workflows/tier1-linalg-traits.yml:1-38` — Faer tests in CI;
- `RSTSR:rstsr/src/lib.rs:1-8`, `RSTSR:rstsr/src/prelude.rs:61-108,120-146` —
  docs includes, feature-gated surfaces and aliases;
- `RSTSR:rstsr/Cargo.toml:37-114,132-136` — features and docs.rs build;
- `RSTSR:readme.md:25-56` — stale future statement and mixed device table;
- `RSTSR:book/docs/for-numpy.mdx:1-6,37,43`;
  `RSTSR:book/docs/numpy-cheatsheet.mdx:5,451-453`;
  `RSTSR:book/docs/why-rstsr.mdx:5,64`;
  `RSTSR:book/docs/order-issue.mdx:1-24`;
- `RSTSR:book/dev/doc-guide.mdx:38-59` — metadata conventions;
- `RSTSR:book/sidebars.js:17-31` — autogenerated sidebar;
- `RSTSR:rstsr-agents/adr/adr-0012-entry-binary-test-matrix.md:18-30` —
  order as device property, compile-time feature split;
- `RSTSR:crates-interop/rstsr-cpu-dlpack/src/device.rs` — DLPack CPU-only
  mapping/rejection (cited by path; no line numbers asserted).

Current-state and sibling research:

- `findings/rstsr-current-state.md` §§4, 6, 8 (doc/table/agent findings at
  `0.3.5`/current snapshot);
- `findings/pytorch.md` §§3, 6, 9 (device teaching, generated Markdown/table
  pitfalls, device-support registry proposal);
- `findings/scipy.md` §§2, 6 (capability tables, legends, generation);
- `findings/cupy.md` §§2, 6 (install limitations, per-op notes, compatibility
  matrix);
- `findings/xtensor.md`, `findings/ndarray.md`, `findings/numpy.md` (axes,
  layout, feature docs; NumPy device-only-cpu context).

### 10.3 External evidence index and URLs

PyTorch local-source citations (snapshot `PT:`, commit d3c95b8):

- `PT:docs/source/tensor_attributes.md:208-230` — `torch.device` is type +
  optional ordinal; missing ordinal means current device;
- `PT:docs/source/torch.md:196-216` — accelerator abstraction, list of
  accelerators, `current_accelerator` compile-time check;
- `PT:docs/source/notes/mps.md:14-30` — `is_built` vs availability; float64/
  complex128 unsupported;
- `PT:docs/source/notes/hip.rst` — HIP reuses the CUDA API; checking via
  `torch.version.hip`;
- `PT:docs/source/notes/cuda.md:1415-1462` — device-agnostic code and the
  `is_available()` fork/NVML warning;
- `PT:docs/source/notes/xpu.md:494-504` — Aspect/CUDA/XPU/Device-agnostic
  table and "prefer device-agnostic APIs";
- `PT:torch/_torch_docs.py` (around the `median` and `addmm` entries; exact
  line anchors in `findings/pytorch.md`).

PyTorch published pages accessed 2026-12-16 (2.15 docs; `.md` siblings where
available):

- <https://docs.pytorch.org/docs/2.15/generated/torch.addmm.html> /
  `.md`: per-dtype CUDA/XPU note for `out_dtype`;
- <https://docs.pytorch.org/docs/2.15/generated/torch.median.html> / `.md`:
  "exact implementation details are device-specific";
- <https://docs.pytorch.org/docs/2.15/generated/torch.linalg.cholesky_ex.html> /
  `.md`: CUDA synchronizes only when `check_errors=True`;
- <https://docs.pytorch.org/docs/2.15/generated/torch.accelerator.is_available.html> /
  `.md`: availability definition (built + drivers + visible device) and
  delegation;
- <https://docs.pytorch.org/docs/2.15/tensor_attributes.html> / `.md`:
  `torch.device`, dtype, layout, memory_format.

CuPy local-source citations (snapshot `CUPY:`):

- `CUPY:docs/source/overview.rst:7-9,60` — NumPy/SciPy-compatible GPU arrays;
- `CUPY:docs/source/install.rst:423-515` — ROCm/CUDA limitations;
- `CUPY:docs/source/reference/cuda.rst` — device management/streams/memory;
- `CUPY:docs/source/user_guide/difference.rst` — API/result differences;
- `CUPY:docs/source/user_guide/interoperability.rst` — `__cuda_array_interface__`,
  DLPack, `CUPY_DLPACK_EXPORT_VERSION`;
- `CUPY:cupy/linalg/_decomposition.py:484-501`,
  `CUPY:cupy/linalg/_eigenvalue.py:132-134`,
  `CUPY:cupy/linalg/_solve.py` — per-op cuSOLVER/HIP warnings (per summary).

JAX docs (web access 2026-12-16):

- <https://docs.jax.dev/en/latest/_autosummary/jax.devices.html> — devices/
  backend API and platform list;
- <https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.hessenberg.html> —
  CPU only;
- <https://docs.jax.dev/en/latest/_autosummary/jax.numpy.linalg.eigvals.html> —
  non-symmetric eigendecomposition CPU backend only;
- <https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.eig.html> —
  CPU/GPU, host LAPACK default and experimental MAGMA;
- <https://docs.jax.dev/en/latest/jax.dlpack.html> — DLPack functions;
- <https://docs.jax.dev/en/latest/glossary.html> — Device/backend definitions.

SciPy local-source citations (snapshot `SCIPY:`):

- `SCIPY:doc/source/array_api_capabilities_table.py:120-155` — generated table,
  compatibility legend including blank;
- `SCIPY:scipy/_lib/_array_api.py:790-910` — capabilities model and docstring
  note;
- `SCIPY:scipy/_lib/_array_api.py:910-1010` — `xp_capabilities` decorator
  feeding docs and test marks;
- `SCIPY:scipy/_lib/_array_api_docs_tables.py:140-180,215-260` — backend/table
  aggregation (exact line anchors in `findings/scipy.md`).

NumPy local-source citations (snapshot `NPY:`):

- `NPY:doc/source/reference/array_api.rst` — Array API status;
- `NPY:numpy/_core/_add_newdocs.py:4548-4565` — `to_device` CPU-only/no-op;
- `NPY:numpy/_core/_add_newdocs.py:1057-1062` — `asarray(device="cpu")`;
- `NPY:doc/source/user/basics.interoperability.rst` — DLPack device support and
  NumPy CPU-only behavior;
- `NPY:doc/source/release/2.0.0-notes.rst` (lines around 995-1010) — device
  keyword introduction.

Array API / DLPack:

- `ARRAYAPI:spec/2024.12/design_topics/device_support.rst` — device protocol,
  local control, no universal Device object, identity out of scope;
- `ARRAYAPI:spec/2024.12/design_topics/data_interchange.rst` — device in data
  interchange, DLPack choice;
- `DLPACK:include/dlpack/dlpack.h` — `DLDeviceType`, `DLDevice`;
- `DLPACK:docs/source/python_spec.rst` — protocols, cross-device copy, streams;
- DLPack official docs: <https://dmlc.github.io/dlpack/latest/>.

xtensor / ndarray:

- `XTENSOR:docs/source/container.rst:20-38` — layout parameter and dynamic mode;
- `XTENSOR:docs/source/build-options.rst:28-34` — default layout/traversal
  macros and discouragement;
- `XTENSOR:docs/source/related.rst:312-320` — xtensor-blas powers `xt::linalg`;
- `XTENSOR:docs/source/numpy.rst` — NumPy comparison; `missing.rst` — missing
  values (not a device page);
- `NDARRAY:src/lib.rs:83-108` — feature flags and BLAS configuration;
- `NDARRAY:src/doc/crate_feature_flags.rs:29-35` — BLAS feature description;
- `NDARRAY:Cargo.toml` docs.rs metadata — feature subset.

### 10.4 Limitations and unresolved uncertainties

1. **No execution.** No Rust build, test, doc build, GPU, BLAS run, or
   installation was performed. Runtime availability, performance, and actual
   hardware behavior are not verified by this report. Statements about CI are
   from workflow YAML, not observed CI logs.
2. **CUDA `is_available` prose/code discrepancy.** The docs say
   `is_available` panics without libcuda and wrap it in `catch_unwind`
   (`einsum/doc.md:23,35`); `registry::device_count` catches the panic and
   `is_available` returns `device_count() > 0` (`registry.rs:133-143`). One of
   these is stale or the panic source is elsewhere. Resolve on hardware/with a
   test before writing the canonical availability guide. This report does not
   assert which behavior is current.
3. **Docs.rs observations are from 0.10.4, not local 0.11.0-alpha.1.** The bare
   linalg page and feature-badge behavior were observed online at 0.10.4;
   local source inspection confirms the same structural gap (no docstrings,
   feature-gated re-exports), but generated docs at the local commit were not
   built. The statement "docs.rs feature badges" should be rechecked against
   the local build before being elevated to policy; what is certain is that
   the local facade's docs.rs build excludes CUDA and other device features.
4. **The linalg seed is not complete.** The inventory scans 38 trait names by
   name and does not account for blanket impls, every form, dtype, layout, or
   feature combination. It omitted forms and did not examine core/sci/tblis/
   dlpack surfaces. It should not be published as the support matrix.
5. **Generalized-eigh book claims.** The Faer generalized `eigh` impl/tests
   contradict the book footnote. The cheatsheet's broader phrase "generalized
   eigenvalue problems like A x = λ B x" may refer to a different problem class
   than generalized symmetric `eigh`; recheck its intended scope before
   rewriting. The for-numpy footnote is directly contradicted at this snapshot.
6. **KML divergence provenance.** The KML tests README documents the
   gesvd/eigvalsh differences at the snapshot; the exact public-doc wording and
   whether any new support has landed need checking before generation.
7. **NumSharp.** The local checkout was not usable/empty for the earlier
   research pass (`~/Git-Others/NumSharp` missing); the reachable docs/LLM index
   had no device/backend support table. It is not used for device conclusions.
8. **Docs.rs `rstsr-cuda` page retrieve failed** during this pass (network
   reset), so the CUDA crate's rendered docs.rs behavior was not independently
   inspected; local CUDA docs were read. Device support constants such as exact
   feature names/toolkit pins should be revalidated from source before
   publication.
9. **Device default-order and `same_device` interactions** were established by
   source reading; no tests were run to observe mixed-order behavior. The book
   says operations between row-major and column-major devices are prohibited
   (`RSTSR:book/docs/order-issue.mdx` around the runtime-change section), but
   this was not runtime-verified here.
10. **API policy adoption** is a proposal. No policy files, docs, code, or
    tracked RSTSR files were edited; the only written artifacts are this file
    and `scratch/multi-device-docs/` scripts/output.

---

*End of findings. All recommendations are marked as proposals; current-state
facts are from the stated commit and are not runtime-verified.*

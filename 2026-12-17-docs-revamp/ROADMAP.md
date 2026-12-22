# Documentation-revamp roadmap

Status: **current forward-looking roadmap**, reorganized on 2026-12-18 at the
maintainer's request. Accepted work is summarized for context. Future phases are
proposals until selected. Active package work does not itself authorize commits,
pushes, or PRs.

The former detailed roadmap is preserved in
[ROADMAP-HISTORICAL-2026-12-18.md](ROADMAP-HISTORICAL-2026-12-18.md). It retains
old pins, superseded sequencing, and the rejected capability design for
provenance only.

## 1. Objective and surface ownership

Build documentation that helps readers complete tasks and gives API callers
exact, maintainable contracts without publishing a second prose API reference.

| Surface | Owns | Does not own |
| --- | --- | --- |
| Book quickstart, concepts, and task guides | Reader journeys, device choices, ownership/order mental models, tested teaching examples | Exhaustive per-function contracts or generated coverage tables |
| Rustdoc function/anchor pages | Exact call forms, parameters, results, ownership, failures, and concise device availability | CI inventories or repeated builder/result details |
| Argument and result types | Builder fields/defaults, field-level result contracts, advanced usage | Repetition across every related function |
| Device-crate documentation | Backend-specific routes, requirements, and numerical behavior | A duplicate general tutorial |
| Machine/generated views, if justified | Stable routing or a named machine consumer | A second prose corpus or generation for its own sake |

The campaign does not change public API or runtime behavior. Runtime defects and
feature work remain separate tasks.

## 2. Accepted baseline

| Completed package | Result | Record |
| --- | --- | --- |
| Charter, audit, and G1 trust repair | Corrected prominent book, cheat-sheet, metadata, and canonical-reference claims | [CHARTER.md](CHARTER.md), [FINDINGS.md](FINDINGS.md), [G1-BASELINE.md](G1-BASELINE.md) |
| Initial API conventions and exemplars | Established order, overload, ownership, and linalg documentation conventions; repaired core/facade pages | [G3A-API-POLICY.md](G3A-API-POLICY.md), [G3B-EIGH-EXEMPLAR.md](G3B-EIGH-EXEMPLAR.md), [G3C-CORE-FACADE.md](G3C-CORE-FACADE.md) |
| G2 information architecture | Added the tested quickstart, ordered fundamentals, reference map, bilingual navigation, and listings | [G2-IA-SKELETON.md](G2-IA-SKELETON.md) |
| Direction reset and adaptive policy | Rejected the oversized capability prototype; adopted concise authored contracts and detail ownership | [DOCUMENTATION-DIRECTION-MAIN.md](DOCUMENTATION-DIRECTION-MAIN.md) |
| Concise eigen exemplar | Reworked `eigh`, `eigvalsh`, and `EighArgs`; current commit `b330cd72` | [G4B-CONCISE-EXEMPLAR.md](G4B-CONCISE-EXEMPLAR.md) |
| Main integration | Rebased onto `34914659`, resolved incoming `lstsq` conflicts, and committed required EN/ZH corrections | [MAIN-UPDATE-2026-12-18.md](MAIN-UPDATE-2026-12-18.md) |
| API policy maintenance | Added conditional public-API/device change routing and repaired policy/workflow drift; committed as `91cb48c8`; separate lightweight linalg prelude follow-up committed as `4b63928c` | [API-POLICY-MAINTENANCE.md](API-POLICY-MAINTENANCE.md) |

Current implementation state:

- RSTSR branch: `261217/docs-revamp`.
- `main`, `origin/main`, and documentation pin: `34914659`.
- Current HEAD: `4b63928c` (`rstsr-linalg-traits (fix): complete public prelude exports`).
- Thirty commits above the pin, including the API-policy package and the separate
  lightweight ExpmAPI/PinvResult prelude follow-up; no push or PR.

## 3. Proposed sequence

| Phase | Status | Intended result |
| --- | --- | --- |
| 1. Device-selection guide | **COMPLETE on 2026-12-19; `b9deb151` + linking follow-up `f9519031`** | Bilingual device choice/configuration and actionable BLAS/CUDA/HIP linking instructions |
| 2. Required book teaching gaps | **COMPLETE on 2026-12-19** | Non-GPU `527386d5`; CUDA/HIP execution and compute policy `be7710d8` |
| 3. Comprehensive API docstring revamp | **COMPLETE on 2026-12-19** | All 38 linalg families and all tracked user-facing core modules/anchors; six reviewed group commits |
| 4. Structured capability generation | **Conditional; not scheduled** | Reconsider only if a named consumer and demonstrated maintenance benefit justify it |
| 5. Routing and release verification | **PRE-PUBLICATION COMPLETE on 2026-12-19; post-publication checks pending** | `abb55132` + `27a22ae5` + `75c1dff1`; offline release candidate and CUDA/HIP evidence pass; curated future-facing `llms.txt` added by explicit maintainer decision |

Phases 1 and 2 both belong to the former G6 book work. Phase 3 is the former G5
scaling work. Phase 5 retains the useful G7 release gates without making a
capability ledger or JSON surface mandatory.

Execution-order amendment (2026-12-18): the maintainer selected Phase 3 before
Phases 1 and 2 so API docstrings are updated first and user documentation later.
The phase numbers are identities, not a required order. The maintainer also
clarified that Phase 3 is a comprehensive public linalg + core revamp, not a
permanent selection of only a few functions.

## 4. Phase 1: choose and configure a device

Create one bilingual, tested book guide. The exact path and bounded file list
will be established in its task record after maintainer approval.

Scope:

- distinguish device types from device values;
- explain Serial, Faer, CPU BLAS, CUDA, and HIP at selection level;
- link feature selection and runtime requirements to installation;
- explain the caller-visible consequences of default order and `same_device`;
- link to tensor/device conversion teaching when that subsection exists;
- link to revised API pages, such as `eigh`, for local availability contracts;
- link backend-specific detail to device-crate documentation.

Non-goals:

- no capability database, audit page, per-function matrix, or CI dashboard;
- no exhaustive runtime matrix or unverified GPU execution claim;
- no tensor-conversion duplication or linalg-family batch;
- no runtime or public API change.

Gate: source-checked claims, useful navigation, EN/ZH parity, relevant tested
listings, bilingual book build, Kimi writing-style/translation review, semantic
review where needed, and maintainer acceptance of the bounded diff.

## 5. Phase 2: required book teaching gaps

These are separate reader journeys and pages, not one large chapter rewrite.
The original 2A/2B scopes are retained. The maintainer added 2C-2J during
roadmap discussion on 2026-12-19; this update does not authorize implementation.

### 2A. Advanced indexing

Add a dedicated teaching section to the existing English and zh-hans
`fundamentals/04-indexing` pages, not a new reference page.

Required deterministic listings:

1. per-axis integer-index gather with `array_index`, including shape and owned
   result;
2. one mixed basic + advanced example showing broadcast/result placement;
3. one boolean-mask example;
4. one `array_index_assign` scatter example.

Test order-dependent teaching in each affected mode or leave that detail to API
docs. Additional helpers are optional only when they teach distinct behavior.

### 2B. Tensor and device conversion

Add a subsection to the existing English and zh-hans
`fundamentals/02-structure_and_ownership` pages. The device guide should link to
it rather than duplicate it.

Teach from current source:

- `to_device`/`into_device`/`change_device` and their `_f` forms as extension
  methods;
- target-dependent ownership and copying, without a universal clone/no-copy
  shortcut;
- why `same_device` is not the copy predicate;
- shape/dtype/logical-value preservation and layout/order qualifications;
- host `Vec` gathers versus tensor-to-tensor transfers and backend buffers;
- supported device edges and when a CPU route is required.

Prefer CPU-only executable examples. Do not claim GPU runtime verification
without device-gated evidence. Re-check every conversion statement against the
then-current source before writing.

### 2C. Device-order interoperability at algorithm boundaries

Add a distinct bilingual page, linked from `order-issue` and the device guide.
Do not fold this into the tensor/device-conversion subsection: it uses related
device techniques but answers a different reader problem.

The motivating journey is a column-major main program calling a row-major
algorithm, then returning to the column-major program. Teach:

- how `set_default_order` changes the behavior of subsequent operations on a
  device value, without changing existing tensors;
- how `change_device`/related forms make device handles compatible at the
  algorithm boundary, and what ownership/layout/logical values they preserve;
- why this is not a physical row-major/column-major conversion and does not
  reconstruct the values that another creation order would have produced;
- when an actual existing-tensor layout change needs `to_contig`/`into_contig`
  or `to_layout`, using a runtime `FlagOrder`;
- a complete outbound-and-return example with assertions for logical values,
  layout, ownership/copy behavior, and the restored caller-side configuration;
- the difference between device compatibility and a universal prohibition on
  operating on tensors with different layouts. Correct the broader wording in
  `order-issue` as part of this package.

Do not imply implicit layout conversion, a global device default, or a
universal zero-copy path. Use CPU-tested listings; backend-specific variations
link to their API contracts.

### 2D. Ownership, manipulation, and call-signature techniques

Add a bilingual techniques page, linked from `02-structure_and_ownership`,
rather than repeating individual API contracts. Teach readers to predict the
result kind and choose signatures correctly:

- classify manipulation by result semantics: layout-only views such as
  transpose/swapaxes/basic indexing; shape changes such as
  reshape/change_shape/into_shape that may reuse or copy depending on layout;
  operations such as stack/concat/arithmetic that produce new tensors;
- connect `Tensor`, `TensorView`, `TensorMut`, and `TensorCow` to ownership,
  borrowing, and allocation consequences;
- pass read-only views by value, mutable views for in-place work, and owned
  tensors only for ownership transfer; rebuild/reborrow a consumed view rather
  than defaulting to `&TensorView` or an owned copy;
- avoid redundant `to_owned`/`into_owned` after expressions or Cow results that
  already compute directly, while showing when an owned result is genuinely
  required;
- demonstrate operator borrowing/consumption, associated methods versus `rt::`
  calls, one-tuple argument forms, and meaningful defaults such as `None`
  without turning the page into an overload reference;
- include zero/low-copy chains and a deliberately wasteful counterexample,
  with assertions for pointers, layout, values, and result ownership.

Use current API documentation for exact signatures and keep the page focused on
the mental model and reusable techniques.

### 2E. CUDA and HIP streams, events, and pinned memory

Add one bilingual GPU-execution page linked from the device guide and both
device crates. Teach the shared execution model and the backend differences:

- explicit versus default stream behavior, asynchronous host/device operations,
  event waits and synchronization, stream lifetime, and why `same_device` does
  not compare streams;
- pinned allocation and ownership, non-blocking transfer preconditions,
  host-view access, and the safety/lifetime conditions of host access;
- the corresponding CUDA and HIP namespaces/types and construction patterns,
  with a similarity/difference table only where it helps callers translate a
  recipe;
- which behavior comes from their shared implementation and which is
  backend-specific, without inferring HIP support from CUDA or vice versa.

Link exact stream/event/pinned APIs and support conditions to each device crate.
Runtime statements require evidence on the named backend; a shared-source reading
is not a substitute for a hardware run.

### 2F. CUDA and HIP GEMM/linalg compute policy

Add a separate bilingual numerical-policy page for both GPU backends. Cover:

- how users select the supported compute/math policy, the relationship between
  input dtype, compute type, and output dtype, and which policies or driver
  combinations refuse explicitly;
- arithmetic policies versus procedure policies, library-default/effective
  execution, reduced/emulated modes, and no silent-host-fallback or
  accuracy/performance promise;
- output-type-keyed ordered fallbacks, exhaustion/errors, device defaults versus
  per-call replacement, capability reporting, and workspace/verification
  qualifications in enough detail for a caller to make a choice;
- similarities from the shared policy vocabulary and implementation, followed by
  CUDA-versus-HIP differences in vendor controls, capability gates, supported
  policies, numerical behavior, and explicit refusals.

Reuse the existing `compute_mode` module, `ComputePolicy`, `ComputeRule`, and
tensor-level policy-entry documentation as canonical vocabulary and exact
contracts. The book may repeat and expand a rule when that serves the reader
journey; strict book/API non-overlap is not a goal. Link driver-specific matrices
and exhaustive conditions to rustdoc rather than mechanically copying them.
Examples and capability claims must name CUDA or HIP and their evidence level.

Re-check the then-current CUDA source and tests before choosing names or
examples. Runtime statements require device-gated evidence; compile-only checks
must be labeled as such. Link detailed environment and support matrices to the
device crate instead of duplicating them.

### 2G. CPU threading and parallel BLAS calls

Add a distinct bilingual entry for users who call BLAS-related operations inside
parallel iteration. Teach:

- the device-owned rayon pool versus the external BLAS library's thread pool;
- what happens to BLAS-related calls made from parallel iterators/axis workers,
  including the current nested-parallelism policy and per-call thread scope;
- why independent parallel workers can oversubscribe a multi-threaded BLAS call,
  and how to choose outer-parallel versus inner-parallel execution;
- thread count as device identity, process/environment limits, and why a caller
  must not assume a library environment variable has only a defaulting effect;
- how to write a reproducible local measurement: record shapes/layouts, backend
  build, thread counts, relevant wait/placement variables, and repeated runs.

Use current source and CPU tests to establish behavior. Do not import RUAA's
process-global policy or quote its measured speedups as RSTSR guarantees. This is
a configuration and measurement guide, not a benchmark leaderboard.

### 2H. Broadcasting and stacked operations

Expand the existing bilingual `05-arithmetics_and_broadcasting` page rather than
creating a second broadcasting article. Its current examples assume row-major;
retain useful arithmetic material but make broadcasting a first-class lesson:

- shape compatibility, size-1 axes, new axes, and result-shape construction;
- explicit paired RowMajor and ColMajor examples showing where operands align,
  how result values/layout differ, and which logical operation is unchanged;
- `broadcast_to`/`broadcast_arrays` and explicit reshape/new-axis techniques,
  with panic/error cases and no implicit assumption that NumPy's row-major
  spelling carries over unchanged;
- stacked matmul/contractions, leading-axis broadcasting, and choosing dedicated
  operations over element loops;
- a concise ownership note linking to 2D rather than duplicating its signatures.

API docstrings remain the exact per-function contract, but useful broadcasting
rules may be explained fully in the book when necessary for understanding.

### 2I. Rust buffers, logical views, and interop

Revise the existing bilingual `03-tensor_rust_conversion` page. It already warns
about raw buffers and pointer offsets, so no separate raw-storage article is
needed. Review and strengthen its treatment of:

- backing storage versus the logical tensor defined by shape/strides/offset;
- why `raw`, `raw_mut`, `data().as_slice_ref`, and pointer access do not
  themselves perform a logical-order gather;
- safe selection among element access, iterators, `to_vec`/`into_vec`, and raw
  access, with contiguity/offset/length checks before FFI use;
- ownership and lifetime boundaries of manual construction and
  `ManuallyDrop`-based views, replacing stale or ambiguous claims rather than
  merely adding another warning;
- a bounded DLPack/interop subsection for zero-copy ownership handoff,
  read-only sharing, and keep-alive/lifetime responsibilities, linked to the
  interop crate for the complete safety contract.

Keep the existing useful Rust-type conversion examples and test every changed
listing. CPU-only examples must not imply that a device pointer is host-readable.

### 2J. Efficient tensor workflows

Merge the remaining generally useful techniques into one bilingual page with a
task-oriented title such as **Reusing Storage and Organizing Tensor Operations**.
Do not create an article per tip. Cover:

- `_with_output` and `matmul_from` for caller-provided output/scratch, including
  initialization/overwrite conditions and allocation tradeoffs;
- batched triangular packing/unpacking and explicit diagonal-axis selection as
  examples of dedicated layout-aware operations;
- recognizing when an owned result, Cow, or view can flow directly into the next
  operation without an intermediate copy, linking to 2D for the general rules;
- choosing reshape/broadcast/stacked operations instead of manual loops where
  they express the same mathematics.

Performance statements must describe allocations, copies, and asymptotic work
that can be established from source. Local timing claims need a reproducible
condition block and are otherwise omitted.

### Source-use note for downstream RUAA experience

The placements above draw on read-only review of
`~/ruaa_pack/ruaa/.agents/skills/rstsr-usage` and
`rules/{rstsr-tensor-style,performance-code}.md`, with current book/API pages
checked for existing coverage. These are downstream experience, not current
upstream contracts. Every implementation must revalidate behavior against
current RSTSR and omit RUAA-specific aliases, process policies, domain-specific
kernels, and machine-specific benchmark conclusions.

Common gate for every Phase 2 package: real output and assertions before visible
output in the adopted listing target, EN/ZH parity, bilingual build, independent
semantic review of shape/order/ownership/device behavior, writing/translation
review, and maintainer acceptance. Each page needs a bounded task record and
explicit navigation links before implementation.

## 6. Phase 3: comprehensive API docstring revamp

The end state is the full public, user-facing `rstsr-linalg-traits` and
`rstsr-core` documentation surface. Bounded family batches are an implementation
and review method, not a decision to leave the remaining functions unchanged.
Linalg comes first, beginning with SVD as the contrasting driver/builder/result
family; core batches follow the accepted linalg pattern and the existing core
coverage inventory.

Coverage includes full-tier anchors, their required argument/result types, and
minimal variants. Core macro-generated operator traits, re-export aliases, and
device internals retain the policy's explicit minimal/exempt treatment. Existing
`doc_coverage.csv` files track completion; do not create a parallel device or
prose-generation ledger.

The program record is [PHASE3-API-REVAMP.md](PHASE3-API-REVAMP.md). Its scope
inventory defines the remaining batch boundaries and distinguishes mechanical
normalization from semantics that need fresh source scouting.

For each family:

1. Scout current source, driver routes, ownership, failure behavior, and tests.
2. Write one canonical call-form presentation and concise device-support notes.
3. Delegate builder/result detail to the appropriate types.
4. Add only examples and numerical differences useful to callers.
5. Validate doctests and relevant integration tests; review semantics and style.
6. Stop for acceptance and reassess the template before another family.

After SVD validates the contrasting-family pattern, group repetitive core work
into reviewable mechanical batches. Do not turn comprehensive coverage into one
large diff or weaken source/example verification to increase throughput.

Redesign or stop scaling if the result duplicates references, grows without
reader benefit, or costs more to maintain than the problem it solves.

## 7. Phase 4: conditional generation reassessment

The rejected ledger is not a pending deliverable. Structured capability data or
generated views require all of the following:

- a named consumer that cannot be served adequately by canonical authored docs;
- demonstrated drift or maintenance burden in repeated facts;
- the smallest sufficient source data and output surface;
- deterministic generation, versioning, freshness checks, and review ownership;
- evidence that generation is cheaper or more reliable than authored notes.

Start with minimal availability data if this gate is ever met. Audit pages,
JSON, schema layers, and CI dashboards remain separate justified additions.

## 8. Phase 5: routing and release verification

After content and versions stabilize:

- add a small curated `llms.txt` only if it serves a real consumer;
- route to quickstart, concepts, docs.rs, device documentation, differences, and
  version policy rather than creating `llms-full` or another prose corpus;
- run the offline release candidate: listings, doctests, translations, rustdoc,
  bilingual builds, and any justified generation/freshness checks;
- restore external synchronization verification as a separately scoped gate;
- verify exact docs.rs targets and deployed book links after publication;
- keep publication settings and any push/PR under explicit maintainer control.

## 9. Standard package workflow and definition of done

Each implementation package receives a short task record with source pin, exact
files, non-goals, evidence, validation, and acceptance state. The normal flow is:

`maintainer selection -> source scout -> bounded writer -> main integration and
validation -> needed semantic/style review -> finalizer -> maintainer acceptance
-> explicitly authorized commit`

The maintainer may reduce or waive review for a small maintenance package.
Mapped Chinese translation and writing-style review belong to Kimi; independent
semantic review still owns source fidelity when required.

Every package must:

- stay within its authorized scope and avoid runtime/API changes;
- use current source/test evidence and identify the tested configuration;
- land English and mapped zh-hans together when a localized page changes;
- run relevant examples, listings, doctests, rustdoc, builds, and diff checks;
- avoid unqualified aggregate runtime-tested claims;
- remain proportional to its reader and maintenance benefit;
- update this roadmap and the campaign README with status and next action.

## 10. Immediate action

Phase 3 is complete at `16139361`. Phase 1 is complete at `b9deb151`, with the
Installation linking follow-up `f9519031`. Phase 2 is complete at `527386d5` and
`be7710d8`; the separate Fundamentals sidebar fix is `3fcb06a4`. Phase 5
pre-publication work is complete at `abb55132`, `27a22ae5`, and `75c1dff1`.
The API-policy and prelude follow-ups are complete at `91cb48c8` and `4b63928c`;
see [API-POLICY-MAINTENANCE.md](API-POLICY-MAINTENANCE.md).

Upstream `main` now contains the full branch and the maintainer's README
follow-up at `207b3954`, 31 commits above `34914659`. No documentation-branch PR
exists or is needed after that direct integration. The CI repair is complete in
[PR #226](https://github.com/RESTGroup/rstsr/pull/226), with 19/19 checks green
and no automatic merge. Publication evidence and the transport-limited live-route
sweep are recorded in [CI-REPAIR-2026-12-19.md](CI-REPAIR-2026-12-19.md).

Next is maintainer review and an explicit merge decision for PR #226. Actual
docs.rs/version checks remain gated on the corresponding crate release. Phase 4
remains conditional; no release or publication-setting change is authorized.

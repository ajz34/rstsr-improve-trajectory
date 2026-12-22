# G4 generation and capability architecture facts

Status: read-only architecture scout report for the authorized G4 compact
device-capability vertical slice. RSTSR at HEAD `a0002a4d`, clean. No RSTSR
file was edited, and no commit, push, fetch, or rebase was performed. No G5,
G6, or G7 work was performed. The archived implementation branch, historical
implementation commits, and stale `.docusaurus` cache were not used as sources.
There is no canonical ADR-0019 in the current `rstsr-agents/adr/` corpus.

The only scratch experiment was a throwaway crate under `/tmp/dup-doc-test`
against cached `duplicate 2.0.1` to verify the rustdoc attachment syntax. It
did not touch the repository.

## Verdict

Recommend a minimal co-versioned slice: a root-level `capability/` ledger in
TOML plus one Python 3.11+ stdlib generator (`tomllib`, `json` only), with
generated artifacts checked in and a byte-compare `--check` freshness mode.
Attach the generated rustdoc block by adding a **second
`#[doc = include_str!(...)]` attribute** to the existing `eigh`/`eigvalsh`
anchor rows in the `duplicate!` `docs` column; the authored
`src/docs/eigh.md` and `src/docs/eigvalsh.md` stay untouched. Generate two
bilingual child pages under the existing Reference route and one expanded JSON.
Keep all current-device facts out of policy, renderer expectations, templates,
schema, and tests; validate invariants on the real ledger and use a synthetic
fixture ledger for projection-response tests.

---

## 1. Baseline and binding constraints

- G4 scope and gate: [ROADMAP.md](ROADMAP.md) G4, lines 217-247. Hard pause after
  semantic review of every record, generation/docs checks, one-fact exercise,
  and maintainer acceptance.
- Capability model and projection map: [CHARTER.md](CHARTER.md) §4, §6, and the
  one-fact exercise (§8). The charter's first-diff boundary also treats tracked
  CI amendments as separately reviewed changes (§9).
- Prior failure modes to avoid: oversized ledger/JSON/validator; current facts
  duplicated in locale prose, tests, policy, ADR text, and renderer
  expectations; and unqualified class-level CPU BLAS verification claims. See
  [FINDINGS.md](FINDINGS.md) "Main findings" 1-3 and the retained decisions.
- Evidence classes at baseline: Faer, OpenBLAS, and Accelerate are `runtime-CI`
  (Accelerate context-gated); MKL/BLIS/AOCL/KML are `not verified` (T4 manual
  channel, no complete records); CUDA/HIP are `host-CI-only` with manual
  hardware runs not recorded; Serial has no linalg dispatch implementation. See
  [G1-BASELINE.md](G1-BASELINE.md) §7 and the manual-evidence paragraph.
- Current rustdoc attachment: authored docs are pulled in only for the anchor
  rows via the `docs` column in
  [traits_def.rs](../../rstsr/rstsr-linalg-traits/src/traits_def.rs) lines
  142-153; the attachment contract is described at lines 1-30. The `_f`
  variants and dispatch traits remain minimal inline docs.
- Current authored docs already contain device availability claims that overlap
  what the ledger will own: see
  [eigh.md](../../rstsr/rstsr-linalg-traits/src/docs/eigh.md) lines 17-19,
  47-54, and 65-67; and
  [eigvalsh.md](../../rstsr/rstsr-linalg-traits/src/docs/eigvalsh.md) lines
  10-18, 51-69, and 255-266. G3b deliberately deferred the generated block to G4
  while keeping concise caveats; see
  [G3B-EIGH-EXEMPLAR.md](G3B-EIGH-EXEMPLAR.md) line 91.
- Reference route: `book/docs/reference/index.mdx` is the category index doc at
  `/docs/reference`; adding children turns it into a category without moving
  the route. See [G2-IA-FACTS.md](G2-IA-FACTS.md) lines 160-177 and the
  Docusaurus source basis there. Avoid `/docs/reference/device-support`: stale
  cache artifacts existed for that path from a prior attempt (G2-IA-FACTS lines
  377 and 503).
- Book conventions: frontmatter `sidebar_label`/`sidebar_position` and
  `rstsr_meta`; English and zh-hans land together; generated pages must build in
  both locales without warnings. See
  [book/dev/doc-guide.mdx](../../rstsr/book/dev/doc-guide.mdx).

---

## 2. Recommended layout and generated artifacts

### New co-versioned ledger and tooling

```text
capability/
  README.md                 # commands, schema, projection map, one-fact procedure
  schema.toml               # schema_version, enums, required fields, evidence kinds
  snapshot.toml             # pinned source_commit/date/feature_set (+ optional reference_pins)
  devices.toml              # public classes + concrete device register
  evidence.toml             # shared CI/manual evidence records
  families/
    eigh.toml               # family metadata, forms, records
    eigvalsh.toml
  locales/
    en.toml                 # stable page/block templates, status labels, form/condition text
    zh-hans.toml            # same keys, reviewed Chinese text
  generate.py               # stdlib-only (tomllib/json) validator + renderer; --check
  tests/
    test_capability.py      # stdlib unittest; schema invariants + fixture projections
    fixtures/               # tiny synthetic ledgers for projection tests
```

Why root `capability/`: the facts cross `rstsr-linalg-traits`, all device
crates, and `book/`; it is not owned by one crate, and there is no root
`tools/` or `scripts/` precedent to reuse. Alternatives: `tools/capability/`
(same semantics, clearer "tool" naming) or crate-local
`rstsr-linalg-traits/docs/` (misleading ownership of book/device facts). No new
Cargo workspace member or dependency is needed; root workspace members are
explicit in [Cargo.toml](../../rstsr/Cargo.toml) lines 1-41.

### Hand-wired (not generated) files

- `rstsr-linalg-traits/src/traits_def.rs`: add the second generated doc
  attribute to the two anchor rows only, in the third table. `_f` and trait
  rows stay unchanged.
- `book/docs/reference/index.mdx` and its zh-hans counterpart: recommended short
  links to the two new child pages; no route move and no device facts.
- CI wiring: one job/step in an existing workflow (see §7).

### Generated artifacts (7 files)

| Artifact | Consumer |
|---|---|
| `rstsr-linalg-traits/src/docs/generated/eigh-device-support.md` | appended to `eigh` anchor rustdoc via `include_str!` |
| `rstsr-linalg-traits/src/docs/generated/eigvalsh-device-support.md` | appended to `eigvalsh` anchor rustdoc |
| `book/docs/reference/device-capabilities.mdx` | function-first public page, EN |
| `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/reference/device-capabilities.mdx` | function-first page, zh-hans |
| `book/docs/reference/capability-audit.mdx` | evidence/audit page, EN |
| `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/reference/capability-audit.mdx` | evidence/audit page, zh-hans |
| `capability/device-capability.json` | expanded machine records, G4 boundary; linked from audit page |

JSON location tradeoff: keeping it at `capability/device-capability.json`
preserves the G4-G7 boundary (G7 owns publishing versioned JSON and checksums).
If the maintainer wants a directly downloadable file in G4,
`book/static/data/device-capability.json` works (Docusaurus copies static
assets into both locale builds, so `useBaseUrl('/data/device-capability.json')`
resolves), at the cost of implying publication earlier; generate one or the
other, never both.

### Command entry points

```text
python3 capability/generate.py            # validate + write all generated artifacts
python3 capability/generate.py --check    # validate + byte-compare; nonzero on stale/missing
python3 -m unittest discover -s capability/tests -p 'test_*.py'
```

Invocation must work from any cwd, with root derived from
`Path(__file__).resolve()`; no network, no clock, no `git` call. For the
worktree exercise this is essential: running the worktree's script must write
the worktree's outputs, never the main tree's.

---

## 3. Ledger and compact schema

### Device register (`devices.toml`)

Model the five retained public classes as ordered class entries (`serial`,
`faer`, `cpu-blas`, `cuda`, `hip`) and list **10 concrete device entries**,
matching the public device table in [readme.md](../../rstsr/readme.md) lines
45-59:

- Serial: `DeviceCpuSerial` (`rstsr-core`, always built).
- Faer: `DeviceFaer` (`rstsr-core`, `rstsr/faer`).
- CPU BLAS: `DeviceOpenBLAS` (`rstsr-openblas`), `DeviceMKL` (`rstsr-mkl`),
  `DeviceBLIS` (`rstsr-blis`), `DeviceAOCL` (`rstsr-aocl`), `DeviceKML`
  (`rstsr-kml`), `DeviceAccelerate` (`rstsr-accelerate`), each with its facade
  feature.
- CUDA: `DeviceCuda` (`rstsr-cuda`, `rstsr/cuda`).
- HIP: `DeviceHip` (`rstsr-hip`, `rstsr/hip`); note `DeviceHip` is an alias of
  the shared `DeviceCuda` struct in the HIP crate
  ([lib.rs](../../rstsr/crates-device/rstsr-hip/src/lib.rs)), and the runtime is
  ROCm (no DTK/Hygon claim until verified; G1-BASELINE §11.2 and README GPU
  backend section).

Register fields: `id`, `class`, `type`, `crate`, `feature`, optional `runtime`,
`lifecycle`. Aliases (`DeviceCpu`, `DeviceBLAS`) are not concrete devices and
do not become register entries.

### Snapshot and evidence

- Snapshot fields: `schema_version`, `crate_version` (derived from
  `[workspace.package] version` in [Cargo.toml](../../rstsr/Cargo.toml) lines
  43-49), pinned `source_commit`, pinned `date`, `feature_set`, optional
  `reference_pins`, `generator`. Pin commit/date in data; do not derive from git
  or wall clock, or the detached-worktree baseline cannot be deterministic. For
  G4, `reference_pins` can be empty: these records rest on RSTSR source/tests,
  not an external-parity claim; do not invent pins.
- Evidence register: shared records keyed by stable IDs; record fields expanded
  only once. Kinds should align with the verification vocabulary:
  - `ci-runtime`: `workflow`, `job`, `environment`, `command`, `tests[]`.
  - `ci-host`: same fields plus an explicit note that the device suite is
    compiled/host-tested but not run.
  - `ci-compile`: compile-only evidence.
  - `manual`: requires complete `host`, `device`, `backend_version`, `date`,
    `commit`, `command`; incomplete prose is not promoted to `runtime-manual`.
- G4 evidence set is small: Faer (`tier1-linalg-traits.yml`), OpenBLAS
  (`tier1-openblas.yml`, plus arm64/macOS context-gated evidence from
  `tier2-openblas-arm.yml` if included), Accelerate (`tier2-accelerate.yml`),
  CUDA host (`tier3-cuda.yml`), HIP host (`tier3-hip.yml`). No complete manual
  records exist at baseline; leave MKL/BLIS/AOCL/KML at `not verified` and
  CUDA/HIP hardware at `host-CI-only` rather than inventing records.

### Families, forms, and records

Recommended forms — **3 per family**, matching the Overload List/operation-level
semantic forms rather than Rust argument spellings:

- `eigh`: `standard`, `generalized`, `builder`.
- `eigvalsh`: `standard`, `generalized`, `builder`.

Ownership variations (borrowed/view, mutable view, owned tensor) are not
separate forms; they are recorded as record conditions on `standard` where
availability differs. This keeps the ledger to 6 forms x 10 devices = 60 records,
consistent with the charter's "semantic form" unit and G3a's instruction to
enumerate operations rather than generated Rust argument types. See
[linalg-traits profile](../../rstsr/rstsr-agents/skills/api-doc-conventions/references/linalg-traits.md)
§2-§3. A 4- or 5-form ownership split is a viable alternative but roughly
doubles review volume and would re-open the G3b semantic-form presentation.

Record fields (kept separate, per charter §6): `form`, `device`, `status`
(`implemented` / `conditional` / `not implemented` / `not applicable`),
`route`, `verification` (`runtime-CI` / `runtime-manual` / `host-CI-only` /
`compile-only` / `not verified`), `evidence[]`, `conditions[]`, `lifecycle`,
`gap_reason`. Form entries carry `id`, localized label key, caller
spelling/spec, optional common conditions; record entries carry device-specific
conditions. Status/vocabulary must use exactly the retained vocabulary; never
"supported", and no new `preview` state.

Candidate record content for semantic review (sources: Faer
[eigh.rs](../../rstsr/rstsr-linalg-traits/src/faer_impl/eigh.rs) lines 248-356,
Faer [eigvalsh.rs](../../rstsr/rstsr-linalg-traits/src/faer_impl/eigvalsh.rs)
lines 61-112, BLAS
[eigh.rs](../../rstsr/rstsr-linalg-traits/src/blas_impl/eigh.rs) lines 132-321,
BLAS [eigvalsh.rs](../../rstsr/rstsr-linalg-traits/src/blas_impl/eigvalsh.rs)
lines 127-319, KML
[eigvalsh.rs](../../rstsr/crates-device/rstsr-kml/src/linalg_spec_impl/eigvalsh.rs)
lines 13-215 and
[tests/README.md](../../rstsr/crates-device/rstsr-kml/tests/README.md) lines
27-32, CUDA
[eigh.rs](../../rstsr/crates-device/rstsr-cuda/src/linalg/func_impl/eigh.rs)
lines 141-327, HIP
[support.md](../../rstsr/crates-device/rstsr-hip/support.md) lines 286-293):

| Family / form | Serial | Faer | CPU BLAS (6 backends) | CUDA | HIP |
|---|---|---|---|---|---|
| `eigh` standard | not implemented | implemented; owned tensor accepted/consumed, mutable view not implemented | implemented | implemented | implemented |
| `eigh` generalized | not implemented | implemented (`eig_type` 1-3) | implemented | implemented | implemented |
| `eigh` builder | not implemented | not implemented | implemented | implemented; driver `evd`/`gvd` only | implemented; driver `evd`/`gvd` only |
| `eigvalsh` standard | not implemented | implemented; owned accepted, mutable view not | implemented; **KML conditional: 2-D only** | implemented | implemented |
| `eigvalsh` generalized | not implemented | not implemented | implemented; **KML conditional: 2-D only**, invalid `eig_type` reports `InvalidLayout` | implemented | implemented |
| `eigvalsh` builder | not implemented | not implemented | implemented (builder is 2-D by contract; requires `eigvals_only(true)`) | implemented; requires `eigvals_only(true)`; driver `evd`/`gvd` only | implemented; requires `eigvals_only(true)`; driver `evd`/`gvd` only |

Evidence mapping for the matrix:

| Device(s) | Verification | Primary evidence |
|---|---|---|
| Faer | `runtime-CI` | `tier1-linalg-traits.yml` Faer test/doctest commands; [func_f64.rs](../../rstsr/rstsr-linalg-traits/tests/test_faer_func/func_f64.rs) lines 65-90 and 571-620, [func_c64.rs](../../rstsr/rstsr-linalg-traits/tests/test_faer_func/func_c64.rs) lines 48-83, `doc_draft/{eigh,eigvalsh}.rs` |
| OpenBLAS | `runtime-CI` | `tier1-openblas.yml` (OpenMP + pthread); shared bodies [func_f64/eigh.rs](../../rstsr/rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/eigh.rs), [eigvalsh.rs](../../rstsr/rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/eigvalsh.rs), c64 `eigh`/`generalized_eigh`; arm64/macOS context-gated `tier2-openblas-arm.yml` |
| Accelerate | `runtime-CI` (context-gated) | `tier2-accelerate.yml`; shared linalg body; note context gating in conditions |
| MKL, BLIS, AOCL, KML | `not verified` | no workflow; T4 manual channel; no complete manual record; source implementation and tests cited via route/notes |
| CUDA, HIP | `host-CI-only` | `tier3-cuda.yml` / `tier3-hip.yml` host tests + compile-only hardware suite; GPU runs manual and currently unrecorded (G1-BASELINE §7) |
| Serial | not implemented | no `EighAPI`/`EigvalshAPI` implementation for `DeviceCpuSerial`; linalg module has only basic operations ([mod.rs](../../rstsr/rstsr-core/src/device_cpu_serial/linalg/mod.rs)) |

Do not auto-derive support from trait impls or test inventories;
`tests/tracking/doc_coverage.csv` and test-manifest presence are review seeds
only, not semantic proof (FINDINGS §7).

### Schema validation (invariants, not current facts)

`schema.toml` holds stable enums/fields/evidence kinds; `generate.py` validates:

- unique class/device/form/evidence IDs; valid class and form references; every
  family form has exactly one record per registered device and no extra records;
- required fields per status: implemented/conditional require non-empty route
  and valid verification; conditional requires at least one condition; not
  implemented/not applicable require a gap reason and `not verified`;
- evidence compatibility: `runtime-CI` needs `ci-runtime`, `runtime-manual`
  needs complete `manual`, `host-CI-only` needs `ci-host`, `compile-only` needs
  `ci-compile`, `not verified` cannot claim runtime evidence;
- manual evidence completeness (host/device/backend version/date/commit/command);
  referenced workflow/test/source paths exist;
- condition keys exist in both locale catalogs; locale key sets are identical;
  every form/class has labels;
- snapshot consistency (schema version, crate version vs Cargo.toml, ISO date,
  commit format); generated artifacts contain no absolute host paths or
  timestamps.

These are structural/consistency checks. They never assert "OpenBLAS is
implemented" or any current route/evidence text.

---

## 4. Rustdoc `# Device support` attachment

Use the documented substitution mechanism, adding a second attribute in the
`docs` column of the **anchor** table only:

```rust
[EighAPI    ] [eigh    ] [eigh_f    ] [#[doc = include_str!("docs/eigh.md")] #[doc = include_str!("docs/generated/eigh-device-support.md")]];
[EigvalshAPI] [eigvalsh] [eigvalsh_f] [#[doc = include_str!("docs/eigvalsh.md")] #[doc = include_str!("docs/generated/eigvalsh-device-support.md")]];
```

Verified in the throwaway `/tmp/dup-doc-test` crate against `duplicate 2.0.1`:
`duplicate!` accepts two attributes in the substitution column and rustdoc
renders both blocks in order. The
`concat!(include_str!(...), ..., include_str!(...))` single-attribute
alternative also works. Prefer two attributes: no separator escaping, explicit
per-file ownership, and it matches the module comment that `docs` "holds whole
doc attributes" (traits_def.rs lines 1-30). `include_str!` resolves relative to
`traits_def.rs`, the generated files ship inside the crate package, and docs.rs
renders the checked-in text without running the generator.

Consequences and boundaries:

- The generated block appends **after** the authored file; since `eigh.md` ends
  with `# See also`, the block appears at the end of the rendered page and in
  the rustdoc TOC under `Device support`. Moving it before `# See also` would
  require splitting the authored files; not recommended in G4.
- No generated text is inserted into `eigh.md`/`eigvalsh.md`.
- **Duplication risk:** the authored docs already state Faer/KML/CUDA/HIP
  availability and driver limits. The ledger must be the canonical source for
  the capability table/verification; authored text should own the semantic
  contract, ownership, failure modes, and exact behavior. For G4, either (a)
  leave authored files untouched and accept that a few availability sentences
  remain contract narrative (minimal diff; the one-fact exercise must then
  choose a fact that is not restated there, e.g. a status/verification fact), or
  (b) include a bounded authored cleanup that replaces pure availability/route
  claims with links to the generated block. Option (b) best satisfies FINDINGS
  §2's single-source direction, but is an authored-prose edit requiring semantic
  review; this is a decision for the lead, not something the generator should do.
- Generated block content: heading, short scope note (full public device list,
  docs.rs omissions are not "not implemented"), devices-covered line from the
  register, form x class status matrix with per-backend exceptions,
  availability/behavior-changing conditions, and links to the book capability
  page and audit page. Omit routes, evidence, verification, snapshot, and
  lifecycle (record intentional omissions in the projection map). No aggregate
  "verified/supported" wording; implementation status only.

---

## 5. Book pages, EN+zh-hans, Reference route

- Add child pages `book/docs/reference/device-capabilities.mdx`
  (`/docs/reference/device-capabilities`) and
  `book/docs/reference/capability-audit.mdx`
  (`/docs/reference/capability-audit`), with mirrored zh-hans files under
  `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/reference/`. Do not
  reuse the stale `device-support` slug.
- `book/docs/reference/index.mdx` remains the Reference category index and keeps
  `/docs/reference`. Docusaurus's autogenerated sidebar uses the conventional
  category index doc as the category link and takes its position/label from the
  localized index doc
  ([generator.js](../../rstsr/book/node_modules/@docusaurus/plugin-content-docs/lib/sidebars/generator.js)
  lines 109-177; G2-IA-FACTS lines 160-177). Children get
  `sidebar_position: 1`/`2`. Verify the zh-hans category label in the build; if
  it falls back to English, add the category key to
  [current.json](../../rstsr/book/i18n/zh-hans/docusaurus-plugin-content-docs/current.json)
  (G2 recorded this as conditional when Reference becomes a category).
- Recommended discoverability update: add a short link section to the Reference
  landing (EN+zh-hans) pointing to the two child pages. This does not move a
  route and carries no device facts.
- Generated page content:
  - **Function-first page:** scope statement (adopted families only; absence of
    a record does not imply unimplemented), covered-device table from the
    register, per-family form x public-class tables with per-backend exceptions
    (e.g. CPU BLAS cell must show KML conditional rather than flattening to a
    single class status), compact conditions, snapshot line, links to audit page
    and docs.rs anchors, JSON link if applicable. Omit verification/evidence/
    routes (intentional omissions; link to audit). This resolves the old pilot's
    CPU-BLAS verification ambiguity (FINDINGS §3).
  - **Audit page:** snapshot metadata, vocabulary/ceilings, per-family
    per-backend rows with status, route, verification, full expanded evidence
    (workflow/job/environment/command/tests, or complete manual host/backend
    version/date/commit/command), conditions, lifecycle, gap reason. No CPU-BLAS
    grouping here. Link to function-first page and JSON.
  - **EN+zh-hans:** both locales generated from the same ledger and locale
    catalogs; stable explicit heading anchors (`{#eigh}`, `{#eigvalsh}`,
    `{#snapshot}`, etc.) shared across locales; localized `sidebar_label`,
    titles, headings, statuses, and condition labels; technical
    identifiers/routes/commands remain verbatim. Frontmatter: `sidebar_label`,
    `sidebar_position`, `rstsr_meta: {date, rstsr_version}` from snapshot; no
    `ai_generated`/`translated` per D2 (CHARTER §5.4). Do not dynamically
    translate: Chinese strings live in `locales/zh-hans.toml` and get the same
    translation/semantic review as any zh-hans page.
  - Heading numbering: `remark-heading-numbering` prefixes H2+ headings; explicit
    `{#...}` IDs keep anchors stable. Links: sibling `.mdx` relative links,
    docs.rs absolute anchor links (unversioned per D5), and `useBaseUrl` for any
    static JSON link.

### Projection map (record in `capability/README.md`)

| Fact | rustdoc block | Function-first page | Audit page | JSON |
|---|---|---|---|---|
| Device register | concrete device list + class columns | covered-devices table | full per-device table | full |
| Form definitions | rows + concise caveats | rows + conditions | full | full |
| Record status | yes, per class with explicit per-backend exceptions | yes | yes | yes |
| Record conditions | availability/behavior-changing caveats | yes (compact) | yes | yes |
| Route | intentionally omitted (link) | intentionally omitted (link) | yes | yes |
| Verification + evidence | intentionally omitted (no aggregate runtime claim) | intentionally omitted (link) | yes, per backend | yes, expanded |
| Snapshot | intentionally omitted (link) | version/date/commit scope line | yes | yes |
| Lifecycle / gap reason | omitted | omitted | yes | yes |

The map is stable maintenance documentation, not a copy of current facts.

---

## 6. Determinism, `--check`, and avoiding exact-current-fact renderer tests

**Determinism:** fixed order from register/form declarations (never filesystem
iteration); pinned snapshot commit/date/feature set; crate version read from
tracked `Cargo.toml`; no timestamps, hostnames, absolute paths, or git state in
outputs; LF newlines; fixed JSON key order and `indent=2`; one trailing newline;
write all outputs only after validation succeeds.

**`--check`:** always validates the ledger first, then renders every expected
artifact in memory and byte-compares against checked-in files; reports
stale/missing paths and a unified diff; writes nothing; nonzero exit on any
mismatch. It is the only exact comparison of current content, and it compares
generated artifacts to the ledger, not to hand-written test expectations.

**Tests that avoid exact-current-fact renderer expectations:**

- Real-ledger schema/invariant tests: completeness, enums, references, evidence
  compatibility, path existence, locale parity, snapshot consistency. No
  expected current status/route/evidence strings.
- Synthetic fixture ledgers in `capability/tests/`: tiny forms x devices; run
  renderers into a temp dir; assert output structure (headings, row/device
  coverage, generated marker, anchors, EN/ZH structural parity, JSON fields).
  Mutate one fixture record's status/condition and assert the designed
  projections change; mutate a route/evidence-only field and assert only
  audit/JSON change (projection-map omissions). This tests the maintenance
  contract without pinning current facts.
- Negative schema tests: missing record, duplicate pair, unknown
  device/evidence/condition, incomplete manual evidence, missing
  reason/conditions, locale key gap, etc.
- Existing checks remain for compilation/rendering, not capability facts:
  `cargo test -p rstsr-linalg-traits --doc --release --features faer --
  --test-threads=1` (generated block has no code fences; doctest count
  unchanged), `cargo doc -p rstsr-linalg-traits --no-deps --features faer`, and
  `doc_draft` tests. Book build validates MDX/links/anchors; generated pages
  contain no Rust listings, so `book-listings.yml` is unaffected.

---

## 7. CI integration

- **Recommended primary:** add a cheap `capability-docs` job or steps to the
  existing
  [tier1-linalg-traits.yml](../../rstsr/.github/workflows/tier1-linalg-traits.yml),
  which runs on every PR and push to `main` and already uses Python:
  `actions/checkout@v4`, `actions/setup-python@v5` with Python 3.12, then
  `python3 capability/generate.py --check` and the unittest discovery. No
  conda/OpenBLAS/network is needed. Alternative: append the check to an existing
  job; a separate job gives clearer failure reporting.
- **Optional deploy guard:** add a `--check` step before `npm run build` in
  [book-pages.yml](../../rstsr/.github/workflows/book-pages.yml), and add
  `capability/**` to its path filters. That workflow is push-to-main/deploy
  only, so it is defense-in-depth, not PR feedback. Note `book-pages` does not
  build the book on PRs (G1-BASELINE §7), so the bilingual book build must still
  be run locally/in scratch for Gate G4.
- **Do not** add a new workflow/tier or change `book-listings.yml`; generated
  pages carry no listings.
- **Unresolved authorization point:** CHARTER §9's split-CI-change rule may
  require explicit maintainer confirmation for editing a tracked workflow, even
  though G4 asks for suitable existing CI integration.

---

## 8. One-fact exercise mechanics (uncommitted G4 changes, detached scratch worktree)

This avoids touching the main working tree while exercising the exact
uncommitted G4 state:

1. **Verify main state.** Confirm HEAD is `a0002a4d` and the dirty paths are
   exactly the authorized G4 set; capture that list. Do not stash, `git add`,
   `git checkout`, or otherwise mutate the main index/worktree.
2. **Create detached worktree outside the main tree**, e.g. from the main repo:
   `git worktree add --detach ../rstsr-wt-g4 HEAD`. This registers only
   `.git/worktrees/...` metadata; no branch and no G4 commit.
3. **Copy the uncommitted G4 state into it.** Apply the tracked G4 diff
   (`git diff --binary HEAD -- <G4 paths> | git -C ../rstsr-wt-g4 apply`) and
   copy untracked G4 files (`capability/**`, new generated pages/blocks/tests)
   explicitly, preserving paths. A file manifest generated from the authorized
   G4 scope is safer than copying all untracked files. Verify the main tree's
   status/hashes are unchanged.
4. **Establish a clean generated baseline in the worktree.** Run
   `python3 capability/generate.py --check` (must pass); save hashes of all
   generated artifacts and the ledger to a scratch file outside the main tree
   (e.g. under `/tmp` or the worktree). Do not rely on `git diff` for untracked
   baseline files.
5. **Change one atomic record fact.** Prefer a status change whose
   condition/caveat stays identical to authored prose, e.g. `kml` x `eigvalsh` x
   `standard`: `conditional` -> `implemented` (condition `kml-2d-only` remains,
   so authored `eigvalsh.md`'s 2-D statement stays true), or a condition-list
   edit if conditions are included in the rustdoc block. This should affect all
   four generated surfaces. Also confirm `--check` **fails** before regeneration,
   proving freshness detection.
6. **Regenerate and prove propagation.** Run `generate.py`; diff against the
   baseline copy; verify the rustdoc blocks, both locale capability pages, both
   locale audit pages (as designed), and JSON changed in the expected cells, and
   that policy/renderer/template/schema/test files are byte-identical. Check
   rendered rustdoc (`cargo doc` or inspect
   `target/doc/rstsr_linalg_traits/traits_def/fn.eigvalsh.html`) to confirm the
   attachment renders; build the book in the worktree for both locales (use a
   separate `CARGO_TARGET_DIR`, and either `npm ci` or a borrowed `node_modules`
   - do not run builds from the main tree); inspect built EN/ZH pages and routes.
7. **Run checks in the worktree:** `python3 capability/generate.py --check`,
   Python unittests, `cargo test -p rstsr-linalg-traits --doc --release
   --features faer -- --test-threads=1` (and `doc_draft` if desired),
   `cargo doc -p rstsr-linalg-traits --no-deps --features faer`,
   `npm run clear && npm run build` in `book/` (EN+zh-hans). Record
   commands/results outside the main tree.
8. **Revert and regenerate clean.** Restore the ledger line from the baseline
   copy, regenerate, rerun `--check`; confirm all generated artifact hashes match
   the saved baseline byte-for-byte. Verify the main tree's status and hashes are
   untouched, then `git worktree remove --force ../rstsr-wt-g4` and
   `git worktree prune` (or leave the scratch worktree for inspection with its
   path logged). If `git add -N` is used in the scratch worktree for diff review,
   it is safe there; never in the main tree.

The generator's script-relative root is what makes this safe; an optional
`--root` must default from `__file__` and be used only for fixture tests.

---

## 9. Alternatives and tradeoffs

| Alternative | Assessment |
|---|---|
| **Python stdlib `tomllib` + small generator (recommended)** | No new dependencies; Python is already used by CI (`gen_rand_vec.py`, parity/validation scripts) and locally (3.13; CI 3.11+ available on Ubuntu 24.04). TOML is comment-friendly and reviewable for curated facts. Tradeoffs: custom schema validator, Python 3.11+ requirement, not type-checked. |
| JSON source + Python | Only marginal compatibility gain; loses comments and review ergonomics; reserved as output format. |
| Rust `xtask`/workspace tool | Fits Cargo, but requires a new non-published crate/binary; `toml`/`serde` are not in the current lockfile, adding third-party deps and build cost. Not warranted for G4. |
| `build.rs` in `rstsr-linalg-traits` | Rejected by charter: blocks must be checked in, freshness-checked, and never resolved at docs.rs build time; build scripts also cannot own book pages/JSON and are poor for review/reproducibility. |
| Docusaurus/Node plugin rendering from JSON at build time | Would work for book pages but cannot feed rustdoc; breaks checked-in generated artifacts and one-fact freshness guarantees; adds Node-side TOML/schema handling or another dependency. |
| Existing `rstsr/tests/cheatsheet/parity.py` pattern | Print-only reference helper, not a checked-in multi-surface generator; not a fit. |
| Ledger location: `capability/` vs `rstsr-linalg-traits/docs/` vs `book/dev/` | Root is cross-cutting and co-versioned with both crate and book; crate-local misstates ownership; book/dev hides it from Rustdoc/device authors. `tools/capability/` is an equivalent naming choice. |
| JSON at `capability/` vs `book/static/data/` | Root preserves G4/G7 publication boundary and single-copy review; book static gives an immediately downloadable URL but implies publication and adds static/path considerations for G7. |
| 3 forms (recommended) vs 5 ownership forms | 3 forms keep review at 60 records and match operation-level semantic forms; 5 forms make `mutable view`/`owned tensor` explicit but double review and reopen G3b's presentation. |
| Locale catalogs (recommended) vs bilingual values inline vs hand-written zh page | Catalogs separate stable vocabulary/templates from current facts and keep both locales generated; inline bilingual fields mix translation into the ledger; a hand-written zh page would violate "no hand projection change" on a fact edit. |
| CI: `tier1-linalg-traits.yml` (recommended) vs new workflow vs `book-pages` only | `tier1-linalg-traits` runs every PR, already uses Python, and owns the linalg crate; `book-pages` is deploy-only; a new workflow adds maintenance surface without benefit. |

---

## 10. Explicit non-goals

- No runtime, API, export, device-implementation, kernel, or feature-behavior
  changes; no new device classes/backends; no DTK/Hygon claim; no runtime claims
  inferred from CI compile/host evidence.
- No G5 scaling: other linalg families, per-device pages, known-gaps views, or
  expanded inventories.
- No G6 concepts/tasks; no G7 machine routing (`llms.txt`), versioned capability
  JSON publication, checksums, `llms-full`, or release gates.
- No per-device book pages and no exhaustive device-first table.
- No new third-party dependencies, large frameworks, JSON Schema validator
  dependency, or new Cargo tool crate.
- No generated text written into authored `src/docs/eigh.md`/`eigvalsh.md`; no
  change to `_f`/trait docs beyond existing policy; no rewrite of G3b
  examples/drafts.
- No current-device facts in policy, skills, renderer expectations, templates,
  schema, or exact-text tests; no aggregate runtime-verification claims.
- No new ADR (there is no canonical ADR-0019; do not resurrect stale cache
  material), no policy/skill amendment, no `CHANGELOG`, no release/version
  change.
- No commit, fetch, pull, rebase, push, PR, or archived-branch inspection; no
  edits outside the authorized G4 scope.
- No automated inference of support from trait/test inventories; no invented
  manual evidence.
- No new CI workflow or release-validation layer without a demonstrated
  consumer.

---

## 11. Unresolved questions for the lead / maintainer

1. **CI authorization:** whether adding the `--check` job to
   `.github/workflows/tier1-linalg-traits.yml` is within G4 or needs a
   separately reviewed CI change under CHARTER §9.
2. **Status rule for restrictions:** should `conditional` apply only to
   beyond-contract limits (recommended: KML `eigvalsh` standard/generalized 2-D
   only), or also to option/driver subsets and mutable-view absence (Faer
   standard, CUDA/HIP builder `evd`/`gvd`)? This determines several record
   statuses; conditions already capture the limits.
3. **KML `eigvalsh` builder:** confirm from the specialized implementation
   whether it is `implemented` for the 2-D builder contract (as inferred from
   `EighArgs`) and whether `eig_type` error mapping differs from tuple forms;
   semantic review should settle it.
4. **Authored-doc overlap:** whether G4 should also trim/retarget hand-written
   device availability claims in `eigh.md`/`eigvalsh.md` to make the ledger the
   single capability home, or leave them and accept contract-narrative
   repetition. This affects the one-fact fact choice.
5. **JSON placement/publication:** `capability/device-capability.json` (G4
   boundary; recommended) vs `book/static/data/device-capability.json`
   (downloadable now; G7 interaction).
6. **Reference landing links and zh category label:** whether adding index links
   is in G4 scope (recommended), and whether a `current.json` category entry is
   needed; verify in the bilingual build.
7. **Manual evidence:** whether maintainers will supply complete
   MKL/BLIS/AOCL/KML and CUDA/HIP hardware records before G4, or accept
   `not verified` / `host-CI-only` for this slice.
8. **Form granularity:** confirm the 3-form operation-level model
   (standard/generalized/builder) with ownership as conditions; otherwise the
   5-form alternative must be priced into review.
9. **Snapshot metadata:** confirm `source_commit` = `a0002a4d` baseline and an
   empty `reference_pins` table for G4 (capability facts grounded in
   source/tests; external-reference pins live in authored API docs).
10. **Exact route strings and conditions:** the matrix is source-backed but
    candidate content; every route/condition/status needs the gate's independent
    semantic review, especially KML routes, CUDA/HIP shared-source paths, and
    HIP complex-eigh canonicalization wording.

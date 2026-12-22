# G3a API documentation policy and inventory

Status: ACCEPTED by the maintainer and committed as `64458bd8`
(`rstsr-agents (docs): regulate core and linalg API docs`). G3b is authorized
and is now ACCEPTED and committed as `e3827d62`. G3c-initial was subsequently
authorized, implemented, and accepted; see `G3C-CORE-FACADE.md` and `ROADMAP.md`.

Date: 2026-12-18.

## 1. Pinned baseline and authorization

- RSTSR repository: branch `261217/docs-revamp`, pinned HEAD
  `39cecef01a61916a3d120e21faedaade8985f74c`. The tree was clean at the start.
  Local `origin/main...HEAD` was 3 behind and 4 ahead at the start. No fetch,
  pull, rebase, push, or PR occurred, and no newer `main` or archived
  `261216/docs-revamp` was inspected.
- Task-local repository: HEAD
  `133d35073de1d1aacd7b7bb6b47e722c3ac78672`. `SUBAGENT-POLICY.md` was already
  modified by the main session when this writer started; it was not edited
  here. No commit was made in either repository.
- The main session authorized G3a only: policy, terminology, a small family
  inventory, this audit, and the validation plan. G3b API docstrings, export
  fixes, runtime/API changes, Cargo or CI changes, G2, G4, commits, pushes, PRs,
  and rebases were not authorized.

## 2. Baseline rustdoc validation (recorded from the main session)

The main session ran these sequentially at the pinned HEAD:

```text
RUSTDOCFLAGS='--html-in-header katex-header.html' cargo doc --no-deps -p rstsr-core
cargo doc --no-deps -p rstsr-linalg-traits --features faer
cargo doc --no-deps -p rstsr --features 'default openblas linalg sci tblis dlpack'
```

All three exited 0. Pre-existing warnings were 3 redundant explicit links in
`rstsr-core/src/format/mod.rs:1-2` and 1 in
`rstsr-linalg-traits/src/traits_def.rs:386`. No content warning fixes were made
in G3a. G3a changes no Rust source, manifest, or CI file, so these baseline runs
remain unaffected; they were not rerun for this policy-only package.

## 3. Audited surface inventory

### 3.1 Core and facade

- **Stale baseline rule.** The pre-G3a skill §7 (old lines 381 and 388-391)
  prescribed Array API `2024.12` links and claimed they matched
  `array_api_standard.md`'s conformance target. That page has no version
  statement (`rstsr-core/src/docs/array_api_standard.md:1-5`) and contained 191
  `/latest/` links at baseline. The rule has been replaced by the navigation
  reference / semantic evidence pin distinction.
- **Actual evidence owners at baseline.**
  - Core NumPy: v2.5.2 (`rstsr-core/tests/tracking/numpy_coverage.csv:2`).
  - `rstsr-faer-py`: Array API standard 2025.12, suite `6c0b59f`, spec
    `5f847a3` (`rstsr-agents/skills/rstsr-faer-py-tests/SKILL.md:11-16`);
    `__array_api_version__ = "2025.12"`
    (`crates-interop/rstsr-faer-py/binding/python/rstsr_faer/api.py:179`).
  - The faer-py NumPy 2.5.1 baseline is a separate test baseline
    (`rstsr-faer-py-tests` skill:14), not the core NumPy pin.
  - SciPy has no global pin. The inspected rustdoc sources contain one
    per-source SciPy link, Lebedev at v1.15.3
    (`rstsr-sci-traits/src/integrate/lebedev.rs:5`).
- **Navigation link state at baseline.** In `rstsr-core/src`, NumPy links use
  `/stable/` (171 occurrences, no numeric-version links). Array API links are
  mixed: 240 `/latest/` and 93 `2024.12` occurrences. The in-tree `isin`
  precedent states `2025.12` while linking `/latest/`
  (`rstsr-core/src/tensor/set.rs:844`). Existing versioned links are retained;
  no mass rewrite was performed.
- **Tracker status.** `rstsr-core/tests/tracking/doc_coverage.csv` has 67
  `done` and 3 `na` data rows at baseline. `tensor/linalg/matmul.rs` is `done`
  (line 35), while the old skill still said `matmul` was pending (old line 67).
  The skill's inline statuses were removed; the tracker is unchanged.
- **Facade wiring.** `rstsr/src/prelude.rs` re-exports the linalg trait group
  (line 5), struct group (line 38), function group (line 134), and the top-level
  linalg module (lines 174-176). The facade's linalg cheatsheet is gated at
  `rstsr/src/lib.rs:31-32`. The wiring is sound; no facade content was edited.
- No core docstrings, core difference registry, API index, or cheatsheet table
  were changed.

### 3.2 `rstsr-linalg-traits`

- **Generated family surface.** Three `#[duplicate_item]` blocks
  (`src/traits_def.rs:9-155`) list 38 families and generate one public dispatch
  trait per family (`pub trait LinalgAPI<Inp>` template at lines 50-59), plus
  76 free functions: `func_f` (lines 61-107) and the panic anchor `func` (lines
  109-155). The generated `func` path unwraps through the trait default
  (`Self::func_f(self).rstsr_unwrap()` at lines 53-58). All three generated
  surfaces lack doc comments, and the generation tables have no per-family doc
  attachment token. The per-family attachment route is a G3b
  requirement defined by the new profile; G3a did not implement it.
- **Missing type docs.** `EighResult` (`src/traits_def.rs:318-321`),
  `PinvResult` (`369-371`), `SLogDetResult` (`689-691`), and `SVDResult`
  (`710-713`) are bare public structs. Their tuple conversions are public
  (`EighResult` conversions at 323-333; others nearby).
- **Argument builder naming.** `EighArgs_` (`src/traits_def.rs:335-361`) has only
  two field comments, on `subset_by_index` (line 354) and `subset_by_value`
  (line 357). `EighArgs` is the user-facing alias of the generated
  `EighArgs_Builder` (line 363); `EighArgs_` is the built argument record, so
  there are two underlying types and three names. `SVDArgs_` (`728-740`) has no
  field docs, and `SVDArgs` is the alias of its generated `SVDArgs_Builder`
  (line 742).
- **Pre-existing docs.** Seventeen public types/helpers already have docs that
  vary from a summary line to substantive bodies, including `EigResult`
  (`161-177`), `PinvRtol` (`386-406`), `LstsqResult` (`481-498`), `QrMode`
  (`766-780`), and `MatrixFunctionResult` (`851-877`). `QrResult` (`747-749`)
  is a summary line only. They are recorded `partial` in the new inventory, not
  `todo`. `PinvRtol`'s order notice is known wrong (§9).
- **Module and crate floors.** `src/lib.rs` declares only `prelude`,
  `prelude_dev`, `ref_impl_blas`, `stack`, `traits_def`, and the optional
  `faer_impl` (lines 4-11); it has no crate-level docs. `prelude.rs`,
  `prelude_dev.rs`, `traits_def.rs`, `ref_impl_blas.rs`, and
  `faer_impl/mod.rs` have no module `//!`. `stack.rs` has a substantial module
  header (lines 1-11). `src/blas_impl/*.rs` is not declared by `lib.rs`; it is
  shared symlink source for CPU device `linalg_auto_impl` (for example
  `crates-device/rstsr-blis/src/linalg_auto_impl/eigh.rs`).
- **Availability at baseline.** The shared BLAS source implements `EighArgs`
  and `EighArgs_` (`src/blas_impl/eigh.rs:297-322`); the Faer implementation
  exposes tuple forms (`src/faer_impl/eigh.rs:248-310`) and no `EighArgs` impl.
  These are device/implementation facts for G3b to reverify, not G3a policy.
- **Tests and CI.** `tests/mod.rs:1` contains only `mod test_faer_func`; the
  crate has no `tests/doc_draft` tree. The tier-1 workflow runs
  `cargo test -p rstsr-linalg-traits --test "*" --release --features="faer"`
  (`.github/workflows/tier1-linalg-traits.yml:43`) and has no `--doc` step.
  The dev-dependency `rstsr` enables only `linalg`
  (`rstsr-linalg-traits/Cargo.toml:24`); the crate's `faer` feature is at
  `rstsr-linalg-traits/Cargo.toml:28`. G3b must select and wire example
  devices/features and doctest validation.
- **Export anomalies.** `ExpmAPI` is generated (`traits_def.rs:21`) but absent
  from `rstsr_linalg_traits::prelude::rstsr_traits` (`prelude.rs:3-7`).
  `PinvResult` is public (`traits_def.rs:369`) but absent from
  `rstsr_linalg_traits::prelude::rstsr_structs` (`prelude.rs:25-29`). These are
  separate API-triage items, not fixed here.

## 4. Policy decisions implemented

1. **Scope and single source.** The core skill now covers `rstsr-core` plus the
   bounded user-facing `rstsr-linalg-traits` profile. Core rules remain
   single-sourced in `SKILL.md`; the new
   `references/linalg-traits.md` is loaded for linalg work and only refines
   them. The skill description and router were updated to invoke it for both
   scopes.
2. **Status belongs to the tracker.** Inline `done` and `matmul pending`
   statuses were removed from the core full-tier assignment. The core tracker
   is unchanged. Linalg status and batch assignment live in the new linalg
   checklist.
3. **Navigation references vs semantic evidence pins.** New/touched docs use
   NumPy `/stable/` and Array API `/latest/` for navigation. Existing versioned
   links remain valid and grandfathered. A URL-only change does not reopen a
   `done` row, and no mass rewrite is planned. When behavior depends on a
   version, the version is stated at the claim; evidence owners, not URLs,
   establish it. SciPy remains globally unpinned. The current values are kept
   in their owners and in this audit, not as policy defaults.
4. **Linalg dispatch family model.** One family is the dispatch trait, panic
   anchor, and `_f` variant. The panic anchor gets full docs; the `_f` variant
   and dispatch trait are minimal. Generated linalg dispatch traits are
   documented minimally, refining the core exemption for generated operator
   traits. Generation must gain a per-family doc attachment route in G3b; G3a
   defines the requirement only.
5. **Result types and tuple conversions.** Once a family is documented, its
   result type must document fields, conversions, panic conditions, optional
   fields, shapes/order, ownership, and numerical conventions, beyond the bare
   type floor. Shared result types are documented once and linked.
6. **Argument builders.** `EighArgs`/`SVDArgs` are the user-facing aliases of
   the generated `EighArgs_Builder`/`SVDArgs_Builder` types; `EighArgs_`/
   `SVDArgs_` are the built argument records. Document the builder under the
   alias, identify the generated type, and keep the built record separate. Docs
   cover required fields, defaults, build errors, accepted-but-refused fields,
   and lifetimes. Builder detail stays on the builder/argument types.
7. **Shapes, order, ownership, and numerics.** Matrix axes are the last two
   under `RowMajor` and the first two under `ColMajor`; batch axes and alignment
   follow the device order. Optional defaults such as `uplo` may resolve differently by
   order. Full anchors use the core order notice and must not present
   row-major-only indexing as universal. Ownership/scratch/in-place behavior
   must be stated per form. Numerical conventions are source-verified.
   Examples name their device/features, originate in `doc_draft`, and assert
   deterministic invariants for non-unique eigenvectors or ordering.
   `# Elaborated examples` and deep dives stay proportionate.
8. **API accordance and linalg differences.** Cite NumPy/Array API when
   applicable and SciPy/LAPACK when actually modeled. Linalg differences are
   fully inline; a crate-local registry may be created under
   `rstsr-linalg-traits/tests/tracking/` only when the first difference is
   recorded. It must not use the core registry and must not be created empty.
9. **Source scope.** `src/blas_impl/*.rs` is outside this crate's rendered
   user-facing anchors. `ref_impl_blas`, `stack`, and `faer_impl` are
   developer/device-facing and only keep the module/type floor on touch. No
   generated device-support matrix or capability ledger is added before G4.

## 5. Reference-owner table

| Reference or claim | Evidence owner | Value or rule at this record | Role |
| --- | --- | --- | --- |
| Core NumPy | `rstsr-core/tests/tracking/numpy_coverage.csv` | v2.5.2 (line 2) | semantic evidence pin for core NumPy parity |
| Array API standard and `rstsr-faer-py` conformance | `rstsr-agents/skills/rstsr-faer-py-tests/SKILL.md`; `crates-interop/rstsr-faer-py/binding/python/rstsr_faer/api.py` | standard 2025.12; suite `6c0b59f`; spec `5f847a3`; `api.py:179` | semantic evidence pin for Array API claims |
| `rstsr-faer-py` NumPy baseline | `rstsr-faer-py-tests` skill | NumPy 2.5.1 (skill line 14) | separate test baseline; not the core NumPy pin |
| SciPy | none globally; per modeled source | no global pin; Lebedev per-source v1.15.3 (`rstsr-sci-traits/src/integrate/lebedev.rs:5`) | cite only when modeled; name the source/version at a version-sensitive claim |
| LAPACK | driver/FFI binding provenance (sibling `rstsr-ffi` readmes and `rstsr-agents/skills/update-ffi-blas/` references) | e.g. Netlib LAPACK bindings v3.12.1; OpenBLAS v0.3.34 reports LAPACK 3.12.0 (`rstsr-agents/skills/update-ffi-blas/references/openblas.md:39-41`) | name the routine and driver/FFI version when version-sensitive |
| Documentation navigation URLs | none; URLs are navigation only | G3a canonical default for new/touched docs: NumPy `/stable/`, Array API `/latest/` | not a semantic version pin |
| Core NumPy differences | `rstsr-core/tests/tracking/numpy_differences.md` | exists | agent-facing source of truth; docs remain self-contained |
| Linalg differences | future crate-local file under `rstsr-linalg-traits/tests/tracking/` | not created | only when the first linalg difference is recorded |
| API index/conformance pages | `rstsr-core/src/docs/api_specification.md`; `array_api_standard.md` | API views; array page has no version statement and 191 `/latest/` links | maintained on API-surface changes; not version owners |
| Linalg behavior | pinned source and tests at `39cecef0` | baseline | semantics for linalg docs; device form availability reverified in G3b |

## 6. Stage boundaries and approved sequencing

The maintainer-approved order is:

1. **G3a (current; review/delta complete, pending main validation and
   maintainer acceptance).** This policy, terminology, linalg profile, family
   inventory, and audit. No API docstring content or export fixes.
2. **G3b (next after G3a acceptance; not yet authorized).** Its complete scope
   and gate are the single list in the task-local `ROADMAP.md` G3b section:
   the `eigh`/`eigvalsh` API-docstring exemplar. It does not include the other
   36 linalg families or a capability ledger.
3. **G3c-initial core/facade polish.** Runs after G3b and before G2. Its scope
   and acceptance gate are fixed at G3b acceptance; until then G2 stays blocked.
   It is not the later linalg-family batches and does not require finishing
   every remaining linalg family. No broad G3c-initial content package is
   defined here.
4. **G2 IA skeleton.** MUST NOT start before G3a, G3b, and G3c-initial are
   accepted; G2 is blocked until then. Later G3c linalg-family batches may
   continue after G2; G2 is not gated on documenting every remaining linalg
   family.
5. **G4 compact device-capability pilot.** Remains the `eigh`/`eigvalsh` slice
   after G2 unless the maintainer later changes the order. It is not the other
   36 linalg families. No ledger or generated device block is created now.
6. **G5 scaling.** Post-G2 G3c linalg-family batches form part of G5 scaling.
   Broader scaling remains G5.
7. **G6 after G2; G7 last.**

The task-local `ROADMAP.md` records this sequencing. Its old operational "G2
next" blocks are explicitly labelled superseded in place (historical facts
retained), and the Current sequencing amendment governs. Its G3b section is the
single complete G3b scope and gate list.

Non-goals for this package: no API/runtime/export fix, no Rust or docstring
content change, no Cargo or CI change, no doctest harness, no differences
registry, no generated device-support matrix or capability ledger, no
core/facade/book/cheatsheet edits, no core tracker edit, no G2/G3b/G4 work, and
no commit, push, PR, or rebase.

## 7. Tracking inventory created

`rstsr-linalg-traits/tests/tracking/doc_coverage.csv` has 69 data rows:

- 38 generated-family rows, all `todo`; they cover the dispatch trait, anchor,
  and `_f` variant. The row's `tier` is `full` for the anchor; `_f` and the
  dispatch trait are minimal members of the same family. `eigh` and `eigvalsh`
  are `G3b`; the other 36 are `G3c` (later linalg batches).
- 4 module-floor rows (`lib.rs`, `prelude.rs`, `prelude_dev.rs`,
  `traits_def.rs`), all `todo`; `traits_def.rs` is `G3b`.
- 3 developer-surface rows: `ref_impl_blas.rs` and `faer_impl/mod.rs` are
  `partial`, `stack.rs` is `done`, and all remain binding-on-touch.
- 1 excluded utility row for undeclared `src/blas_impl/`.
- 21 type rows: 4 bare result types `todo` and 17 pre-existing type/helper docs
  of varying depth `partial` (from summary-line to substantive).
- 2 builder rows: `EighArgs` is `partial` and `G3b`; `SVDArgs` is `todo` and
  `G3c`.

Overall status counts are 47 `todo`, 20 `partial`, 1 `done`, and 1 `na`; batch
counts are 5 `G3b`, 62 `G3c`, and 2 `na`. The inventory is a review seed, not
semantic proof; statuses stay in the CSV. No row is assigned `G3c-initial`;
that core/facade pass has no rows in this linalg checklist. The CSV header
records the review-seed warning, the folded `partial` status vocabulary, and
the linked-row completion rule.

## 8. Validation matrix

| Check | Action | Result |
| --- | --- | --- |
| Baseline rustdoc | Main-session commands in §2 at `39cecef0` | all exit 0; recorded pre-existing warnings |
| RSTSR whitespace | `git diff --check` in `rstsr` after G3a delta edits; new files also checked with `git diff --no-index --check` | pass; no whitespace warnings |
| Task-local whitespace | `git diff --check` in `rstsr-improve-trajectory` after G3a delta edits; new report also checked with `git diff --no-index --check` | pass; no whitespace warnings |
| CSV structure | Python `csv` parse; six fields per row; duplicate-surface check; status/batch vocabulary check | pass; 69 rows, 38 family rows, 38 unique family surfaces; no `postfix` or `G3c-initial` rows; no repeated "generated docs todo" |
| Family coverage | Count family surfaces against the 38 `#[duplicate_item]` entries in all three tables | pass; all 38 present; all family rows `todo`; only `eigh`/`eigvalsh` are `G3b`; completion rule currently vacuous (no family row is `done`) |
| Owner files | `git diff --name-only` and untracked listing in both repositories | only the G3a files listed in §11; `SUBAGENT-POLICY.md` was already dirty |
| No compiled changes | `git diff --name-only -- '*.rs' Cargo.toml .github book rstsr-core/tests/tracking` | no output |
| Full diff inspection | `git diff` plus direct reads of the changed rule/profile/CSV/report | performed after the delta edits |
| Rustdoc rerun | Not run for G3a | no Rust/rustdoc/manifest/CI file changed; baseline unaffected |
| Tests | Not run for G3a | policy-only; no compiled change |
| Independent review | Semantic GLM-5.4 at high; readability DeepSeek-V4.1-Flash at max; delta DeepSeek-V4.1-Flash at max | no Critical/Major semantic findings; M1a-M4 and R1-R6 triaged in §13; all accepted and resolved |
| Commit | Not run | no commit, push, PR, or rebase |
| Main validation | Repeated source-family/CSV comparison, scoped status/diff checks, and whitespace checks after delta | pass; 69 rows and 38 source-matched families; no implementation/core-content diff |
| Maintainer acceptance | Pending | G3a is ready for maintainer review; G3b remains unauthorized |

## 9. Open API-triage and content-repair items

1. `ExpmAPI` is generated (`rstsr-linalg-traits/src/traits_def.rs:21`) but
   missing from `rstsr_linalg_traits::prelude::rstsr_traits`
   (`src/prelude.rs:3-7`). `expm` and `expm_f` are present in `rstsr_funcs`.
   Not fixed.
2. `PinvResult` is public (`traits_def.rs:369`) but missing from
   `rstsr_linalg_traits::prelude::rstsr_structs`
   (`src/prelude.rs:25-29`). Not fixed.
3. **Content repair lead (not an export anomaly).** The `PinvRtol` order notice
   (`traits_def.rs:393-399`) reverses the row-major and column-major matrix
   axes relative to `stack.rs:3-5,17-25` and the linalg profile. It is marked
   known-wrong in the checklist so G3c never uses it as a template. Repair it
   in a later docstring content pass; G3a did not edit Rust.

No other export anomaly or content-repair lead was recorded in this bounded
audit. These are separate API triage and content work, not documentation-coverage
rows.

## 10. G3b content-verification obligations (not performed here)

These obligations refine the single G3b scope/gate list in the task-local
`ROADMAP.md`; they are not a second scope list.

- Reverify pinned source and tests for `eigh`/`eigvalsh`: matrix-axis/batch
  wording, order-neutral indexing, eigenvalue/eigenvector ordering and
  non-uniqueness, `eig_type` validation scope, resolved default `uplo`, driver
  defaults, complex-vector/diagonal conventions including any HIP
  canonicalization where relevant, SciPy's 2-D scope and different default
  standard driver, and any caller-facing availability limitation. Apply the
  relevant corrections from `FINDINGS.md`.
- Reverify the `EighArgs` builder alias (of `EighArgs_Builder`) and the
  `EighArgs_` built record for availability and accepted forms on the relevant
  device implementations; the baseline audit above is evidence only, not a
  policy matrix. Document form availability concisely.
- Add the authored per-family doc route, `EighResult` docs, and `EighArgs`
  builder (under the alias) and `EighArgs_` built-record docs. Add selected
  example devices/features and the `tests/doc_draft` and `--doc` CI wiring when
  examples land. No Cargo/CI change is authorized by G3a.
- Create a crate-local linalg differences record only if the exemplar
  establishes the first difference to record; do not create an empty file.
- Recheck the reference-owner values in §5 before using them; do not copy
  volatile values into permanent policy as global defaults.

## 11. Change manifest

RSTSR modified files:

- `rstsr-agents/skills/api-doc-conventions/SKILL.md`
- `rstsr-agents/CONTEXT.md`
- `rstsr-agents/rules/api-doc-conventions.md`
- `rstsr-agents/README.md` (skill scope pointer; main-session integration follow-up)
- `rstsr-agents/AGENTS.md` (rule scope pointer; main-session integration follow-up)

RSTSR new files:

- `rstsr-agents/skills/api-doc-conventions/references/linalg-traits.md`
- `rstsr-linalg-traits/tests/tracking/doc_coverage.csv`

Task-local new file:

- `G3A-API-POLICY.md`

Task-local modified files:

- `ROADMAP.md`
- `README.md` (main-session handoff and status log)
- `SUBAGENT-POLICY.md` (main-session, maintainer-approved long-lived
  delta/finalizer amendment)

Not changed by G3a: Rust source or API docs, `Cargo.toml`, CI workflows, the core
tracking files, the core difference registry, facade docs, the linalg crate
implementation, the book, and the cheat-sheet surfaces.

## 12. Residual uncertainty and follow-up

- G3b's generation mechanism, example device/features, and `--doc` CI command
  remain deliberate implementation choices to be made under the G3b
  authorization. G3a defines only the rules and the inventory.
- The linalg differences registry is intentionally not created; its location
  rule and non-empty condition are in the profile.
- The known-wrong `PinvRtol` order notice remains a later content-repair lead
  (§9); G3a does not edit the Rust docstring.
- No blocking uncertainty remains for the G3a package. Review/delta and main
  validation are complete; maintainer acceptance is pending. G3b is not
  authorized.

## 13. Review and delta record

Reviewed on 2026-12-18 against the pinned source and the current package.

Routes:

- Semantic review: GLM-5.4 at high. No Critical or Major findings; four Minor
  findings M1a-M4.
- Readability review: DeepSeek-V4.1-Flash at max. Findings R1-R6.
- Delta review/finalization: DeepSeek-V4.1-Flash at max.

| Finding | Disposition | Reason and delta |
| --- | --- | --- |
| M1a | Accepted | `QrResult` is documented by one summary line (`traits_def.rs:747-749`). The CSV note now says so, and the report characterizes pre-existing docs as varying from summary-line to substantive. `partial` is unchanged. |
| M1b | Accepted | The `PinvRtol` order notice (`traits_def.rs:393-399`) contradicts `stack.rs:3-5,17-25` and the profile. It is marked known-wrong in the CSV and recorded as a content-repair lead in §9; the Rust docstring is untouched. |
| M1c | Accepted | `Homogeneous` is documented for `eig` and `eigvals` (`traits_def.rs:300-312`); the `eigvals` family note now includes the marker. |
| M2 | Accepted | The core `postfix` status is folded into `partial` for the linalg checklist, stated in the CSV header and profile §10; CONTEXT notes the separate vocabularies. No rows were changed to `postfix`. |
| M3 | Accepted | The profile's first G4 use now glosses the device-capability pilot stage; no scratch roadmap policy was imported into tracked rules. |
| M4 | Accepted | The report now uses the fully qualified `rstsr-linalg-traits/Cargo.toml:28` reference; source confirms the feature is at line 28. |
| R1 | Accepted | The four stale G2 operational blocks in ROADMAP are explicitly labelled superseded in place, retaining historical facts; G2 remains blocked. G3A §6 records the labelling. |
| R2 | Accepted | ROADMAP's G3 section is retitled G3b and is the single complete scope/gate list, including `EighResult`, builder and built-record docs, per-family attachment, explicit device/features, wired `--doc` plus CI validation, accordance/differences records, independent semantic review, and maintainer acceptance. The gate requires the wired linalg `--doc` check to pass; the current sequence and G3A §6 point to it. |
| R3 | Accepted | The core/facade pass is labelled G3c-initial; G3c means later linalg rows/batches. G3c-initial scope and gate are fixed at G3b acceptance, G2 stays blocked until then, and post-G2 G3c batches are part of G5 scaling. CSV batch comments, ROADMAP, and G3A §6/§7 are consistent. No broad G3c-initial content package was invented. |
| R4 | Accepted | The family completion rule is added to profile §10 and the CSV header: a family is done only when its generated members and every associated required `type:`/`builder:` row are done or `na`; shared result types are documented once. |
| R5 | Accepted | The builder description is corrected in the profile, CONTEXT, G3A, and CSV: `EighArgs`/`SVDArgs` alias generated `EighArgs_Builder`/`SVDArgs_Builder`; `EighArgs_`/`SVDArgs_` are the built records. Builder documentation stays under the alias and identifies the generated type. |
| R6 | Accepted | The CSV header now states the review-seed warning, and the repeated "generated docs todo" phrase is removed from all 38 family notes while useful result/builder/exemplar annotations remain. |

I1/I2 were informational and required no edits. All reviewer findings are
resolved; no finding is deferred or rejected. Post-delta validation is recorded
in §8.

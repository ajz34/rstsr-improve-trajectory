# API policy and change-routing maintenance

Status: **policy package committed as `91cb48c8`; the separately authorized
ExpmAPI/PinvResult prelude follow-up is committed as `4b63928c`**.
Date: 2026-12-19.

## Scope and authorization

The maintainer asked for a check of the current API-doc skills/rules after the
revamp, with future devices, functions, and practices in mind. The objective is
consistent implementation and documentation routing, not another API rewrite.

- RSTSR branch: `261217/docs-revamp`.
- Starting HEAD: `75c1dff1` (28 commits above `34914659`).
- No runtime algorithm, public export, CI workflow, book page, release, push, or
  PR change is included.
- The maintainer subsequently authorized the policy-package commit, creating
  `91cb48c8`. The later lightweight linalg prelude change is a separate scope.
- Canonical policy remains in `rstsr-agents`; this record is not policy.

## Main design decisions

1. **One semantic policy, one conditional change router.**
   `api-doc-conventions/SKILL.md` remains canonical for core and the bounded
   linalg profile. New `references/api-change-routing.md` routes public API and
   device-support changes to implementation, testing, export, tracking, and
   curated documentation owners. It does not define a second template.

2. **Binding on touch after a completed retrofit.**
   The old absent local campaign plan is no longer a dependency. Existing batch
   labels are historical. A new wholesale rewrite needs explicit scope; ordinary
   changes update the relevant coverage row even if its status stays `done`.

3. **Tier consistency.**
   `pub use` aliases inherit docs and macro-generated operator traits are explicit
   exemptions, not minimal variants. Standalone internal items need an accurate
   summary but no invented anchor link. Type aliases use the type floor.

4. **Flexible anchor selection without inventing API.**
   A panicking free function is preferred, with no return-view restriction.
   Method-only, macro-only, and fallible-only surfaces anchor on their canonical
   item. Materially different ownership contracts may have separate full anchors.
   Each minimal variant points to the anchor that owns its contract.

5. **No cosmetic section-order campaign.**
   Existing Examples-before-Panics and Panics-before-Examples pages both remain
   compliant. The listed order is a recommendation for new or substantial
   rewrites, not a reason to reopen `done` rows. The retired Overload List and
   resolved legacy-drift instructions are removed from current policy.

6. **Authored device support with explicit evidence boundaries.**
   Reachable public implementations and source inspection establish
   implementation claims. Behavioral claims use tests; a claim of runtime
   verification needs an actual run on the named device. CI/docs.rs feature selection is not support
   evidence. Uniform classes are allowed; differing members need exact public
   device names. No generated device matrix or capability ledger is introduced.

7. **Example evidence matches the named device and order.**
   Core default doctests make `DeviceCpu` an alias of `DeviceFaer`, whereas
   `entry_row_cpu` uses `DeviceCpuSerial`. A default-Faer or device-dependent
   example also needs `entry_row_faer` evidence. Displayed output retains its
   output-string assertion. Per-order examples may legitimately show different
   output when each names its order.

8. **Other crates are not silently pulled into full tier.**
   Adoption requires a maintainer-approved bounded profile/scope, tracking, and
   applicable executable-doc validation. No empty registry is opened in advance.
   `missing_docs` remains disabled pending a separate maintainer-owned baseline
   and exception review; this package does not pretend that lint is active.

9. **CUDA/HIP sharing remains ADR-0018.**
   CUDA owns shared implementation; HIP reaches it through symlinks. Shared
   changes need the required dual-backend review/validation. A CUDA run alone is
   not HIP runtime evidence. The superseded fresh-HIP-translation sentence is
   removed.

## Implemented routing and consistency repairs

### Public API and core functions

- `rules/code-concepts.md` now points implementation-first authors to the API
  change router, applicable test skill, and prelude skill.
- `test-core` requires manual category `mod.rs` registration for new
  `core_func` and `doc_draft` files.
- CUDA/HIP `entry_row_*` selection is explicit: add supported shared tests and
  leave compile-incompatible unsupported tests out. A runtime skip cannot hide a
  missing compile-time implementation.
- The test-core example now demonstrates shape-aware value assertions and exact
  displayed-output assertions.
- API-index review covers `api_specification.md`, `array_api_standard.md`, and
  the facade extension page when surface/conformance changes, not prose-only
  edits.

### Linalg families

- The three aligned `duplicate!` tables in `traits_def.rs` are explicit: trait,
  `_f`, and anchor. The anchor has one `src/docs/<family>.md` source; trait and
  `_f` keep minimal pointers.
- The router covers doc_draft file plus `tests/doc_draft.rs` registration,
  coverage rows, prelude/facade, shared `blas_impl`, six CPU
  `linalg_auto_impl` lists or documented N/A/special implementation, CUDA-owned
  `func_impl` with HIP sharing, and real CUDA/HIP `func_f64`/`func_c64` test
  module lists.
- Both path and statement parity tests are named. The CUDA skill now includes
  both commands with the mandatory serial flag.
- The linalg profile names optional Numerical notes placement, allows local
  consequence bullets after the verbatim order-warning opening, uses the existing
  `linalg_differences.md` and its own vocabulary, and permits Faer or OpenBLAS
  examples according to the forms actually exercised by tier 1.
- Passing a target that skipped or never compiled a family's examples is not
  documentation coverage.

### Devices, testing, and facade

- `test-device` now covers all current device crates, scopes the shared entry
  table to CPU BLAS, and describes the separate CUDA/HIP entry shape.
- `rules/testing.md` adds the linalg doc_draft category/surface, the existing
  Accelerate tier 2 surface, the output-order doc_draft exemption, and the
  tier/full-surface-list maintenance owner.
- Device entry instructions reflect cargo auto-discovery; `[[test]]` is added
  only when an explicit target setting such as `required-features` needs it.
- `prelude-conventions` distinguishes flat CPU BLAS device types from grouped,
  namespaced CUDA/HIP preludes and their facade/`rt::` modules. The stale
  OpenBLAS book observation and stale no-doc-comments-on-exports statement are
  removed.
- Facade verification linked to a CPU BLAS/CUDA/HIP backend uses serial test
  execution.
- `cargo-inst` explains `RSTSR_DEV=1` for a non-device command whose
  dev-dependency tree links a device crate, as in the linalg doc tests.
- LAPACKE instructions resolve the reference checkout through `AGENTS.local.md`
  and show serial, backtrace-enabled OpenBLAS test commands.
- The CUDA source-tree sketch now names stable directories rather than stale
  routine filenames.
- The umbrella cheat-sheet policy fixes the Python reference path to
  `rstsr/tests/cheatsheet/parity.py`.
- `AGENTS.md` and `rstsr-agents/README.md` inventories include the current
  devices and all four rules files.

### Tracking integrity

A validation check exposed 23 pre-existing core `doc_coverage.csv` rows with
unquoted commas in notes. Those notes are now CSV-quoted without semantic edits.
The successful preservation check reconstructs every old row and compares every
field/note to the new file. Core has 96 data rows and linalg has 69; both parse
cleanly and contain only `done`/`na` statuses.

## Review and routing evidence

- DeepSeek-V4.1-Flash (`high`): implementation/workflow scout, including manual
  registration, device selection, facade surfaces, parity ratchets, and current
  anomalies.
- GLM-5.4 (`high`): initial independent semantic audit; resumed for the final
  current-diff semantic review.
- MiniMax-M4 (`high`): two disjoint authored-documentation scopes, canonical API
  policy/router and testing/prelude workflows.
- Kimi K3.1 Pro (`low`): agent-facing readability and organization review. No
  blocking issue. Its five findings were accepted and applied: overloaded-only
  call-form wording, a shape check in the canonical example, qualified
  core/linalg obligations in the prelude checklist, a narrower no-duplicate-
  contract completion rule, and the corrected cargo pointer. The nested-backtick
  label was also cleaned.
- Main session: integration, scoped mechanical corrections, validation, and
  anomaly disposition. Subsequent integration clarified runtime-verification
  wording, related-family implementation sharing, and removed the volatile
  38-row count from the generated-family module docs.

Final semantic review reported **no blocker**. Its missing-owner finding added
the shared CPU conformance body, registration, per-device symlinks, and linalg
differences registry to the new-family checklist. The other findings were also
applied: standalone accessors/constructors/predicates stay minimal; shared
anchors retain caller-visible numerical/failure differences while device crates
own implementation rationale; Call forms vocabulary covers all three canonical
presentations; batch legends are not overclaimed; output-dependence wording,
export-module headers, `RSTSR_DEV` build-script behavior, README provenance,
`tests/README.md`, and member-test wording were corrected. Kimi's final delta
review of these edits and the earlier readability fixes returned **delta clean**.

## Validation

Final validation:

- `git diff --check`: pass.
- `cargo fmt -p rstsr-core -- --check` and
  `cargo fmt -p rstsr-linalg-traits -- --check`: pass.
- `RUSTDOCFLAGS='-D warnings' cargo doc -p rstsr-linalg-traits --no-deps
  --features faer --release`: pass.
- Core/linalg CSV parse and row-count checks: 96 + 69 well-formed data rows,
  all `done`/`na`.
- Core CSV field-by-field preservation against HEAD: all 96 rows pass.
- API reference target existence checks: pass.
- `git diff --summary`: no file-mode or symlink change.
- Stale-phrase scan and touched device-test command scan: pass.
- No runtime/device tests were run because no runtime code changed. No book build
  is needed because no book page or listing changed.

## Authorized commit and scoped prelude follow-up

The maintainer authorized the policy commit and then separately requested a
lightweight export fix, delegated to DeepSeek-V4.1-Flash at `high`, with no
independent review cycle. The policy package is now `91cb48c8`
(`rstsr-agents (docs): route API and documentation maintenance`).

The scoped follow-up:

- adds the existing `ExpmAPI` to `rstsr-linalg-traits::prelude::rstsr_traits`;
- adds the existing `PinvResult` to `rstsr-linalg-traits::prelude::rstsr_structs`;
- relies on the facade's existing glob forwarding into
  `rstsr::prelude::linalg`, `rstsr_traits::linalg`,
  `rstsr_structs::linalg`, and `rt::linalg`, so `rstsr/src/prelude.rs` needs no
  direct edit;
- replaces the `pinv` doc_draft workaround import from
  `rstsr_linalg_traits::traits_def::PinvResult` with the public facade path and
  removes its stale missing-export note; and
- records both exports in the existing `family:expm` and `type:PinvResult`
  coverage rows without changing their `done` status.

No item definition, signature, generated family table, device implementation,
anchor example, API-index entry, cheat-sheet row, book page, or runtime behavior
changes. The existing anchors already link `ExpmAPI` and `PinvResult`; their
contracts need no rewrite for an export-only change.

Validation for this follow-up:

- `git diff --check` and `cargo fmt -p rstsr-linalg-traits -- --check`: pass.
- `RUST_BACKTRACE=1 cargo check -p rstsr --features "backtrace row_major linalg faer" --no-default-features`: pass.
- `RUST_BACKTRACE=1 RSTSR_DEV=1 cargo test -p rstsr-linalg-traits --test doc_draft --release --features faer 'pinv::' -- --test-threads=1`:
  13 passed, 0 failed; this exercises the public `PinvResult` import on Faer and
  OpenBLAS. The OpenBLAS development build script printed its nonfatal
  development-library-path warning, then built and ran successfully.
- Strict `cargo doc` with `RUSTDOCFLAGS='-D warnings'` for both
  `rstsr-linalg-traits --features faer` and facade `rstsr --features linalg`:
  pass.
- The linalg coverage tracker retains 69 well-formed data rows, all `done`/`na`.
- No book build is needed because no book source or listing changed.

The maintainer authorized the three-file prelude follow-up commit after validation;
it is now `4b63928c` (`rstsr-linalg-traits (fix): complete public prelude exports`).
No push or PR had occurred when this package was completed. Upstream `main` was
subsequently updated directly through `4b63928c` and then `207b3954`.

## Nonselected anomalies and follow-ups

These were discovered by the audit but are not silently included in this policy
package:

1. **Linalg prelude drift — resolved by the scoped follow-up above:** the audit
   found `ExpmAPI` and `PinvResult` absent from the linalg prelude. The maintainer
   subsequently authorized exactly that export change; the stale doc_draft
   workaround and coverage records are synchronized.
2. **KML `eigvalsh`:** source reading indicates all forms are 2-D-only, while the
   shared anchor currently limits that statement to tuple forms. Shared standard
   ND tests and the existing generalized-only skip need a KML-hardware check.
   Choose implementation expansion or documentation/test-gate correction in a
   separate device task.
3. **Possible intentional trait omission:** `TensorNextAfterAPI` is the lone
   generated binary-common tensor trait absent from the core prelude; the book
   documents its absence. Confirm intent rather than assuming drift.
4. **Cheat-sheet parity gaps:** the core `creation_from_existing` and
   `manipulation_reshape_and_layout` Rust tests lack corresponding Python parity
   blocks. Add the blocks or record a justified invariant-only exception under
   the cheat-sheet policy.
5. **Parity CI coverage:** the host-side path/statement parity tests are named in
   the local CUDA gates but are not currently selected by the CUDA CI workflow.
   The real CUDA/HIP linalg test-module lists have no automated completeness
   ratchet. CI changes remain separate.
6. **Serial-command drift outside this package:** the book developer install
   commands and book-listings workflow need review against the serial BLAS
   practice. Compile-only `cargo test --no-run` commands also need either the
   literal flag or an explicit maintainer-approved exception; this package does
   not invent that exception or edit CI.
7. **Historical local-reference cleanup:** older skills/rules still contain
   trajectory references. No new such references were added; a sweep is separate
   from this API-policy package.

## Remaining gates

- The policy-package gate is closed at `91cb48c8`.
- The lightweight prelude follow-up is committed as `4b63928c` and is now on
  upstream `main`; the later maintainer README commit is `207b3954`.
- Keep the remaining nonselected anomalies separate; each needs its own scope and evidence.
- The Phase 5 post-publication and actual-release-version checks are unchanged.

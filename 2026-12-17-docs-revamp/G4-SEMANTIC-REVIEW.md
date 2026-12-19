# G4 semantic review — capability ledger (`eigh` / `eigvalsh` × 10 devices)

Status: independent semantic review (GLM-5.4) on 2026-12-18. RSTSR working tree at
HEAD `a0002a4d` plus the uncommitted G4 changes under `/home/a/rstsr_pack/rstsr`.
Read-only: no RSTSR file was edited; no commit, fetch, rebase, or push; no build,
test, doctest, CI, or GPU command was run. The only executed commands were
`git rev-parse HEAD`, `python3 capability/generate.py --check` (write-free; passes:
"7 generated files are up to date"), a JSON read of
`capability/device-capability.json`, and read-only `nm`/`grep` of the installed
hipSOLVER headers/library on this host to settle one route question. Current
source is treated as authoritative over `G4-EVIDENCE-FACTS.md` and
`G4-GENERATION-FACTS.md`.

Scope: all 60 form × concrete-device records in `capability/families/{eigh,eigvalsh}.toml`,
the device register, evidence register, snapshot, locale catalogs, generator
(semantic validation blind spots and projection loss only), and the seven generated
artifacts, against `rstsr-linalg-traits/src/{faer_impl,blas_impl}/{eigh,eigvalsh}.rs`,
`rstsr-linalg-traits/src/ref_impl_blas.rs`, the KML specialized file, the CUDA/HIP
`func_impl`, builders and drivers, the tests, the checked-in workflows, the accepted
G3b authored docs (`src/docs/eigh.md`, `eigvalsh.md`) and `doc_draft` tests, the
CHARTER capability model, ROADMAP G4, and (for the maintainer's new question) the
2026-12-16 SYNTHESIS device-support and §7.3 sections.

## Verdict

- **60 of 60 records reviewed; 51 are acceptable as data, 9 need a data change, and
  6 more need a maintainer decision on status semantics** (details below; sets overlap).
- **No Critical finding.** No record claims a runtime result; no aggregate runtime
  claim appears on any surface; the docs.rs-omission statement is present on the
  rustdoc block and both book pages; the snapshot commit equals HEAD and the crate
  version is validated against `Cargo.toml`.
- **Five Major findings**: (1) the `conditional` status is used with a meaning the
  retained vocabulary does not define and no rule is written down; (2) the generated
  status cells are a wall of conditions that restates the authored contract and
  carries route/failure facts the projection map says are omitted; (3) three
  condition keys are not caller-facing conditions at all (a CI trigger, an
  unverified-test note, a source-tree identity fact); (4) the three KML `eigvalsh`
  records omit the failure kind every sibling record carries, and one of them shows
  a self-contradictory pair in caller-facing cells; (5) 30 evidence test names (and,
  by source inspection, the 36 `linalg_func::*` names) are abbreviated module paths.
- **Direct answer on the maintainer's question** (§A below): the ledger *structure*
  fits the synthesis and the charter. What does not fit is the *content density* of
  the generated cells, and it does not fit for one traceable reason: the 3-form model
  makes ownership, builder-option contract, route summaries and failure kinds
  per-record "conditions", so the cells restate the authored `# Parameters` /
  `# Panics` contract 7–8 times per form column. That is the synthesis's "wall of
  conditions" and "second copy" inside the same docstring. It is fixable without
  abandoning the ledger (data-only trims plus one renderer/schema option).

## A. Does the ledger fit the 2026-12-16 synthesis intent?

Relevant synthesis text (retained by the charter; `CHARTER.md` §5.1 keeps all grill
decisions not amended in §5.2):

- §"Device support" item 2: "If support differs by call form, show the form."
- item 4 (conditions): "Cargo feature, optional crate, runtime library and version,
  hardware capability, dtype/shape/layout restriction."
- item 5: "What differs in behavior or failure? … **Do not mix this into the status
  cell.**"
- §7.1: the model must make the axes visible "without turning every docstring into a
  wall of conditions."
- §7.3: `conditional` = "A code path exists, but a listed **runtime condition**
  (library, hardware, dtype, policy) **may reject the call**; the failure mode must
  be stated." For a form/dtype subset: "`partial` — only as a presentation summary;
  prefer **splitting forms into rows or making the subset a condition**."
- §7.3 route: "'no fallback' is an important documented condition. Keep route out of
  the status cell."
- §"One capability ledger, several views": ledger feeds rustdoc, book, machine record.

What fits:

1. One ledger, checked-in generated projections, freshness check, audit page for
   routes/evidence, JSON: this is the synthesis source-of-truth model and charter §4.
2. Function-first page as the primary public view supersedes the synthesis's
   per-device index by charter §5.2 — not a conflict.
3. Status and verification are separate; vocabulary strings match the charter
   (`implemented`, `conditional`, `not_implemented`; five verification values).
   `not applicable` is absent because no non-compute device is registered (charter
   §11.5 settles register contents at G4).
4. The rustdoc block states the full public device list, not docs.rs-built devices,
   and carries the "not thereby unimplemented" sentence (charter §4 rule).

What conflicts, with the generated evidence:

1. **Wall of conditions in the status cell.** `generate.py::_status_cell`
   (`capability/generate.py:576-578`) renders `status (cond; cond; …)`. The
   `eigvalsh` HIP builder cell carries 12 items; 16 of 60 records carry ≥ 8
   conditions. Most items are not device deltas: "2-D operands", "views only, no
   owned operand", "eigvals_only=true", "driver ev/evd, gv/gvd", "subsets refused",
   "eig_type via driver", "failure: InvalidValue" are the builder contract stated in
   `src/docs/eigh.md:54-67,230-232,323-340` and `eigvalsh.md:45-69,179-181,251-269`
   of the same rustdoc page; "read-only, fresh outputs; mutable view, write-back;
   owned input reused as output" is `eigh.md:43-51` repeated in 7 of the 10 standard
   cells. Failure kind is in every status cell, against synthesis item 5. The charter
   allows "behavior-changing caveats" in a "concise" block; it does not sanction
   restating the form contract per device.
2. **Route facts in the rustdoc block and public page.** The README projection map
   says Route is "intentionally omitted" from both, and the validator enforces only
   that the `route` path string is absent (`generate.py:865-868, 876-879`). Route
   summaries enter as condition labels: `cuda_standard_generic_xsyevd`,
   `cuda_generalized_route_gate`, `hip_generalized_typed_route`,
   `hip_shared_source_tree` (`locales/en.toml:114-127`). Of these, only "no typed
   fallback" is a synthesis-sanctioned caller condition; the others are route
   policy or source identity.
3. **`conditional` stretched.** Faer standard `eigh`/`eigvalsh` are `conditional`
   because a mutable view is not an impl. That is a compile-time form subset, which
   the synthesis handles as "split rows or make the subset a condition" on an
   `implemented` row — not as `conditional`, which is reserved for a runtime
   rejection. The evidence scout's 5-form model would have yielded clean
   `implemented`/`not implemented` rows here; the 3-form model forced the stretch.
   `G4-GENERATION-FACTS.md` §11 Q2 flagged exactly this and it was never answered.

Conclusion for the maintainer: the concept and surfaces are within the synthesis and
charter; the **3-form-with-everything-as-conditions** rendering is the part that
produces a second contract copy and long cells. The cheapest cure keeps the 3-form
ledger: classify conditions (form-common vs device delta), emit only device deltas
and genuine behavior/failure caveats in rustdoc/public cells, and write down the
status rule. If the maintainer prefers statuses that are self-explanatory without
reading conditions, the 5-form split is the alternative at 100 records.

## B. Findings

Severity: **Critical** = false runtime/verification claim or wrong status that
misleads a caller about availability; **Major** = semantic error or ambiguity in a
published fact, or a rule violation of the accepted model; **Minor** = imprecision,
redundancy, or validator blind spot with low caller impact.

### F1 — Major — `conditional` has no written rule and is used outside the retained definition

- Affected records (6): `eigh` standard × `device_faer` (`families/eigh.toml:46-59`);
  `eigvalsh` standard × `device_faer` (`families/eigvalsh.toml:46-59`); `eigh` builder
  × `device_cuda`/`device_hip` (`eigh.toml:470-510`); `eigvalsh` builder ×
  `device_cuda`/`device_hip` (`eigvalsh.toml:454-490`).
- Source: `faer_impl/eigh.rs:242-298` and `faer_impl/eigvalsh.rs:55-111` implement
  `(&TensorAny | TensorView | Tensor, Option<FlagUpLo>)` and no `TensorMut`. The
  missing mutable form fails to compile, it does not reject at run time. Every
  other condition on those two Faer records (diagonal not canonicalized — verified
  in faer 0.24.4 `linalg/evd/mod.rs:270-345`: only the lower triangle is read and
  `diag[i] = trid[(i,i)].real()` is taken after reduction, no pre-canonicalization;
  RSTSR adds none — and `failure: FaerError`, `faer_impl/eigh.rs:33,173,188`) is a
  numerical caveat or a failure mode, which the synthesis says not to fold into
  status.
- The CUDA/HIP builder `conditional` (driver `evd`/`gvd` only, `linalg/ref_impl_blas.rs:292-296,322-326`)
  **does** fit the retained definition: a runtime `InvalidValue` for a name the CPU
  builder accepts (`ref_impl_blas.rs:146-157`). So the ledger applies two different
  meanings of `conditional`.
- Neither `schema.toml` nor `README.md` states when to use `conditional` (README
  lines 62-74 list only validator rules). G5 families will be inconsistent.
- Proposed fix (data + docs, no code): maintainer picks one rule and it is written
  into `schema.toml` (comment) and `README.md`. Under the retained definition the
  data-only change is: the two Faer standard records become `implemented`, keeping
  all conditions (`no_mutable_form` still signals the device difference). If the
  maintainer instead wants `conditional` to mean "device differs from the family
  contract", keep the data and record that definition; it must then be stated that
  this is a campaign-local broadening of the synthesis term.

### F2 — Major — Generated cells restate the authored contract and carry route/failure facts the projection map omits

- Surfaces: `rstsr-linalg-traits/src/docs/generated/{eigh,eigvalsh}-device-support.md`
  lines 11-18; `book/docs/reference/device-capabilities.mdx` lines 53-60, 82-89 and
  zh-hans counterparts.
- Evidence and counts in §A.1-A.2. This is the concrete conflict with the synthesis
  goals and with `README.md:84-99` ("Route … intentionally omitted"; "the rustdoc
  block and the capability page stay caller-facing").
- Validator blind spot: `_check_rustdoc`/`_check_public` forbid only literal
  route paths, evidence ids, workflow/command/test strings; any fact can be
  smuggled in through a condition label.
- Proposed fixes:
  - Data-only: remove `hip_shared_source_tree` from all 8 HIP records and
    `cuda_generalized_route_gate` from the 2 CUDA generalized records if the
    maintainer agrees the `RSTSR_CUDA_GATE` knob is audit-level, not caller-level
    (keep `cuda_standard_generic_xsyevd`: "no typed fallback" is a synthesis
    condition). Shorten `_short` labels so a cell reads as deltas.
  - Renderer/schema option (stronger): add an optional common-condition list on
    `[[forms]]` (the generation scout proposed it; not implemented) and render
    only record-minus-form deltas in the rustdoc block and public page; the audit
    page keeps the full IDs. This alone takes the builder cells from 8-12 items to
    ≤ 4.

### F3 — Major — Three condition keys are not caller-facing conditions

- `ci_context_gated` (`locales/en.toml:128-129`), on all 6 Accelerate records
  (`eigh.toml:136-149,279-291,449-468`; `eigvalsh.toml:137-150,275-287,435-452`).
  "The CI job runs on push to main or on a pull request labelled ci:full" is a
  property of the evidence trigger, not "a caveat that changes what a caller
  sees" (`README.md:58-59`). It puts a CI fact into the status cell of the
  rustdoc block and the public page, which the charter reserves for the audit
  page, and it duplicates the note already carried by
  `accelerate_tier2_lp64`/`accelerate_tier2_ilp64` (`evidence.toml:125,145`).
  The trigger itself is correct (`tier2-accelerate.yml:12-14,41-43`: push to main
  or PR label `ci:full`). Proposed fix (data-only): drop the key from the six
  records and both locales.
- `kml_nd_standard_unverified` (`en.toml:106-107`), on `eigvalsh` standard ×
  `device_kml` (`eigvalsh.toml:122-135`). Rendered next to `kml_2d_only` the cell
  reads "2-D only; n-D standard unestablished", which is self-contradictory to a
  caller. Source is unambiguous: `linalg_spec_impl/eigvalsh.rs:23,70` assert
  `ndim == 2` with `InvalidLayout`, so n-D standard is **refused**, and the
  accepted doc says so (`eigvalsh.md:17-18`). What is actually unestablished is a
  test-suite fact (F4). Proposed fix (data-only): remove the key; the record's
  `not_verified` already says no KML run is recorded.
- `hip_shared_source_tree` (`en.toml:126-127`), on all 8 HIP records. "HIP compiles
  the shared CUDA source tree; DeviceHip is the public name…" is source identity,
  not behavior. The route `crates-device/rstsr-hip/src/linalg/func_impl/eigh.rs`
  resolves through the `src/linalg -> ../../rstsr-cuda/src/linalg` symlink to the
  CUDA file, so the fact is already visible on the audit page. Proposed fix
  (data-only): remove; keep the register comment in `devices.toml:3-8`.

### F4 — Major — KML `eigvalsh` records omit the failure kind; KML source/test mismatch stays unresolved

- Omission: the three KML `eigvalsh` records (`eigvalsh.toml:122-135,262-273,417-433`)
  carry no `failure_lapack_invalid_value`, while all three KML `eigh` records and
  every other CPU BLAS `eigvalsh` record do. Source: the specialized file delegates
  to `ref_impl_eigh_simple_f` (`linalg_spec_impl/eigvalsh.rs:26,73,129,194`), the
  same path with the same `map_lapack_info` → `InvalidValue` for a non-PD `b`,
  nonconvergence, or an illegal argument; `eigvalsh.md:261-262` states it for CPU
  BLAS including KML. A reader of the generated KML cells cannot tell what a
  non-PD `b` reports. Proposed fix (data-only): add the key to the three records.
- Verified as correct: `kml_2d_only` (2-D assert on all tuple forms, `:23,70,123-124`),
  `kml_bad_eig_type_invalid_layout` (generalized tuple `eig_type` → `InvalidLayout`,
  `:125`, not `InvalidValue`), `kml_builder_bypasses_tuple_layout_check` (builder
  is `Ix2` by type and forwards `eig_type` to the driver, `:185-211`; `eigvals_only`
  must be true, `:193,207`), and the builder status `implemented`.
- Unresolved and not ledger-fixable: the shared `test_eigvalsh_nd`
  (`rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/eigvalsh.rs:30-68`)
  and `test_eigvalsh_nd_col_major` (`:71-96`) exercise 3-D standard calls with no
  `GENERALIZED_ND_EIGVALSH` guard (only `test_eigvalsh_nd_generalized` has it,
  `:99-102`); on KML they reach the 2-D assert and would fail. No KML run exists
  to confirm. This is a test-suite defect to record for a separate change; it must
  not appear as a caller condition (F3).

### F5 — Major — Evidence test names are abbreviated module paths

- `linalg_traits_tier1_tests` (`evidence.toml:24-47`): the 16 `doc_draft::*` names
  omit two module segments. `tests/doc_draft.rs` declares `mod eigh;` and
  `mod eigvalsh;`, and each file wraps its tests in `mod doc_eigh` / `mod doc_eigvalsh`
  (`tests/doc_draft/eigh.rs:32`, `eigvalsh.rs`), so the real paths are
  `doc_draft::eigh::doc_eigh::doc_eigh_standard_default_faer`, … and
  `doc_draft::eigvalsh::doc_eigvalsh::doc_eigvalsh_standard_faer`, ….
- `cuda_tier3_hardware_suite_compile` (`:164-171`) and `hip_tier3_hardware_suite_compile`
  (`:191-200`): the 14 `entry_develop::*` names omit the file module.
  `crates-device/rstsr-cuda/tests/entry_develop/main.rs:91` declares
  `mod test_linalg_entries;` and `rstsr-hip/tests/entry_develop/main.rs:98`
  `mod test_eigh_manifest;`, so the paths are
  `entry_develop::test_linalg_entries::eigh_entries_stack_both_orders`, … and
  `entry_develop::test_eigh_manifest::c32_standard_manifest_eigvalsh`.
- By the same source inspection the 36 `linalg_func::func_f64::test_eigh`-style
  names omit the per-file module (`linalg_func/mod.rs` → `func_f64/mod.rs` declares
  `mod eigh;`, and the test fns are top-level in `eigh.rs`), i.e. the real path is
  `linalg_func::func_f64::eigh::test_eigh`. I did not run `--list` to confirm these;
  a one-off `cargo test -p rstsr-openblas --features linalg -- --list` in a scratch
  target settles it.
- All test functions exist and the set of names is otherwise exact and correct
  (every name checked against source). Impact: an audit reader or tool using
  `--exact` resolves nothing; substring filters still work. Proposed fix
  (data-only): replace with full paths. Validator blind spot: nothing checks the
  format or existence of `tests[]` entries (F9).

### F6 — Minor — HIP route wording and the authored-doc overlap on diagonal zeroing

- `hip_generalized_typed_route`: "the generic generalized entry is not built for
  HIP, so the generalized route is the typed one". The conclusion is true today on
  this host: `libhipsolver.so` exports `hipsolverDnXsyevd(_bufferSize)` and the
  typed `*sygvd` family but no `hipsolverDnXsygvd` (`nm -D`, read-only), so
  `sygvd_available()` (`cusolver_wrap/x_symbol.rs:290-298`) is false. The stated
  reason is imprecise: `rstsr-hip/build.rs` only declares the `cusolver_xsygvd`
  check-cfg and never sets it, but in the default fallback-loading mode that cfg
  gates only the `dynamic-linking` declarations (`x_symbol.rs:477-519`); the route
  is decided by probing the loaded library, as `support.md:292-296` says for `Xgeev`.
  "Not built" is accurate only for a `dynamic-linking` build. Proposed data-only
  rewording: "the loaded hipSOLVER does not export the generic generalized entry
  (and a `dynamic-linking` build does not link it), so the route is the typed one".
- `hip_diagonal_zeroing_typed_routes` is correctly scoped to "standard and typed
  generalized solves, never for b": zeroing exists in `xsyevd.rs:78-86` and
  `sygvd.rs:305-313` under `cfg(rstsr_hip)`, and `xsygvd.rs` has none. If a future
  hipSOLVER exports `hipsolverDnXsygvd`, the generic route would be taken without
  zeroing. The accepted `eigh.md:282-283` says HIP zeroes "before the standard and
  generalized solves" unqualified — less precise than the ledger. Not a G4 edit;
  record for the authored-doc owner.

### F7 — Minor — Accelerate `runtime_ci` rests on a workflow the testing policy does not list

- `rstsr-agents/rules/testing.md:81` lists T2 as `tier2-cpu-dlpack`, `tier2-openblas-arm`;
  `tier2-accelerate.yml` appears nowhere in the file. `verification = "runtime_ci"`
  with `ci_runtime` evidence is defensible (the workflow runs the linalg test crate
  on macOS arm64), and the context gating is in the evidence note. The policy gap is
  recorded in G1 and the evidence scout but in no G4 artifact. Maintainer decision:
  fix `testing.md` in its own change, or add one sentence to `README.md`
  "Evidence limitations". The ledger itself should not carry it as a condition (F3).

### F8 — Minor — Lifecycle reserved/empty is charter-compliant; presentation and validator notes

- Charter §6 lists lifecycle as a separate field; §5.1 forbids a new `preview`
  state; no lifecycle vocabulary has been accepted. Keeping the field in the
  model and recording nothing (`README.md:80-82`) is consistent. Rendering "none"
  is honest. Costs: the audit page shows a Lifecycle column that is `none` in all
  10 register rows and all 60 record rows; `schema.toml` has no lifecycle
  vocabulary, so a future value is unchecked except for a regex and renders raw
  when no label exists (`generate.py:522-524`). Renderer fix: drop the column on
  both audit tables when no device and no record carries a lifecycle.

### F9 — Minor — Generator semantic-validation blind spots (no projection loss found otherwise)

1. No classification of conditions: any fact (CI trigger, route, identity,
   verification note) passes as a "condition" and reaches caller-facing surfaces.
2. Evidence is not cross-checked against the workflow: `job` existence, the
   `command` string appearing under that job, and `tests[]` existence/format are
   unchecked; a `ci_runtime` entry satisfies `runtime_ci` for any record that
   cites it regardless of whether its tests exercise that form/device (today the
   mapping is right by review; the validator would not catch a wrong citation).
3. `route` existence is a path test only; it cannot tell the KML `eigh` symlink
   from a real per-device file (acceptable; the audit page shows the path).
4. The `--check` freshness gate and the omitted-fact checks work as documented;
   JSON, audit and rustdoc projections reproduce the ledger byte-exactly for the
   facts they carry (verified by reading all seven artifacts against the TOML).
5. Projection loss: there is no field for *why* a record is `not_verified`
   (F3/F4 show the writer routing such facts through conditions), and no
   form-level common-condition home (F2). Both are schema gaps, not renderer bugs.

### F10 — Minor — Duplicate facts between generated blocks and accepted authored docs

- The ledger now co-owns with `eigh.md`/`eigvalsh.md`: ownership forms, write-back
  vs scratch, builder option contract and refusals, KML 2-D and `InvalidLayout`,
  driver sets, failure kinds, diagonal rules. Changing one of these facts later
  requires two edits in two ownership models; the one-fact exercise deliberately
  changes KML `eigvalsh` standard status *because* it is not restated in prose
  (`G4-CAPABILITY-PILOT.md:74-77`), which hides the dual-home risk rather than
  testing it. No contradiction today except the HIP wording in F6. Recommend the
  README state explicitly that authored prose owns the contract and the ledger owns
  device deltas, and that the G4 gate record this accepted overlap.

### zh-hans

Key and placeholder parity is enforced and passes; I spot-checked a dozen labels
for meaning (e.g. "镜像三角，取实对角线", "可变 b：Cholesky 因子或保持不变") and found
them faithful. A full translation review was out of scope here and is separately
planned; the fixes in F3/F4 change keys and must be mirrored in `zh-hans.toml`.

## C. Coverage matrix — all 60 records

Verdict codes: **OK** = status, route, verification, evidence, conditions all match
current source/tests/workflows; **OK\*** = matches, affected only by the
cross-cutting findings F2 (cell density), F5 (evidence test paths), or F10
(duplication with authored docs); **D** = needs a data change; **S** = needs the
status decision (F1).

### `eigh` (`capability/families/eigh.toml`)

| Form | Serial | Faer | OpenBLAS | MKL | BLIS | AOCL | KML | Accelerate | CUDA | HIP |
|---|---|---|---|---|---|---|---|---|---|---|
| standard | OK | S, D (F1) | OK\* | OK\* | OK\* | OK\* | OK\* | D (F3) | OK\* (F2) | D (F3), OK\* (F6) |
| generalized | OK | OK\* | OK\* | OK\* | OK\* | OK\* | OK\* | D (F3) | OK\* (F2) | D (F3), OK\* (F6) |
| builder | OK | OK | OK\* | OK\* | OK\* | OK\* | OK\* | D (F3) | S, OK\* | S, D (F3), OK\* |

### `eigvalsh` (`capability/families/eigvalsh.toml`)

| Form | Serial | Faer | OpenBLAS | MKL | BLIS | AOCL | KML | Accelerate | CUDA | HIP |
|---|---|---|---|---|---|---|---|---|---|---|
| standard | OK | S, D (F1) | OK\* | OK\* | OK\* | OK\* | D (F3, F4) | D (F3) | OK\* (F2) | D (F3), OK\* (F6) |
| generalized | OK | OK | OK\* | OK\* | OK\* | OK\* | D (F4) | D (F3) | OK\* (F2) | D (F3), OK\* (F6) |
| builder | OK | OK | OK\* | OK\* | OK\* | OK\* | D (F4) | D (F3) | S, OK\* | S, D (F3), OK\* |

### What was verified per record group

- **Serial (6 records)**: `not_implemented`, `not_verified`, no route, gap key
  `gap_serial_no_linalg`. Verified: no `EighAPI`/`EigvalshAPI` impl outside the
  seven files named in the routes (workspace grep); `rstsr-core/Cargo.toml` has no
  `rstsr-linalg-traits` dependency; `device_cpu_serial/linalg/` holds exactly
  `cross, matmul, outer, tensordot, vecdot`. Gap text is exact.
- **Faer `eigh` generalized**: read-only `&TensorAny`/`TensorView` only
  (`faer_impl/eigh.rs:304-364`); `itype 1..=3` → `InvalidValue` (`:87`);
  `same_device` (`:86`); mirrors the selected triangle of a copy and takes the real
  diagonal (`:148-170`); Cholesky and eigensolver failures → `FaerError`
  (`:173,188,215`). Status `implemented`, conditions exact. Evidence: T1 workflow
  runs `--test "*"` and `--doc` with `faer` (`tier1-linalg-traits.yml`); all seven
  `test_faer_func::*` names exist.
- **Faer standard (both families)**: read-only and owned impls, no mutable; owned
  input is consumed but outputs are freshly allocated (`faer_impl/eigh.rs:57-58`,
  `eigvalsh.rs:47`); `doc_eigh_standard_default_faer` asserts the owned path. All
  conditions true; only the status is in question (F1).
- **Faer `eigvalsh` generalized/builder**: no impl; gap texts exact.
- **CPU BLAS (OpenBLAS, MKL, BLIS, AOCL, KML `eigh`, Accelerate; 24 records)**: all
  route through the shared `blas_impl/{eigh,eigvalsh}.rs` (KML `eigh` via the
  `linalg_auto_impl/eigh.rs` symlink, present only in KML's list without
  `eigvalsh`). Verified in source: read-only → fresh outputs; mutable/owned
  `eigh` → eigenvectors in the input (`blas_impl/eigh.rs:172-214`, `clone_to_mut`
  at the call site); mutable/owned `eigvalsh` → scratch (`blas_impl/eigvalsh.rs:6-17,164-206`);
  generalized tuples read-only, `eig_type` → `InvalidValue`; builder needs views
  (`TensorReference`), `eigvals_only` false/true → `InvalidValue`, drivers
  `ev|evd` / `gv|gvd` with defaults `evd`/`gvd`, unknown driver → `InvalidValue`,
  subsets → `UnImplemented` (`ref_impl_blas.rs:117-162`); mutable `b` in device
  order is overwritten in place, off-order `b` is copied and never written back
  (`tensor_mutable.rs:227-247`, no `clone_to_mut` on `b`); LAPACK `?SYGVD` leaves
  the Cholesky factor in `B` (netlib `dsygvd.f:113-115`); `map_lapack_info` →
  `InvalidValue`. Tests: `doc_eigh_builder_scratch_openblas` asserts the Cholesky
  write-back and the off-order no-write. Verification split is right: OpenBLAS
  T1 (both jobs run linalg: default features are `linalg, openmp`), Accelerate
  T2 context-gated, MKL/BLIS/AOCL/KML no workflow.
- **KML `eigvalsh` (3 records)**: see F4. Routes and every listed condition are
  correct; the failure kind is missing.
- **CUDA (6) and HIP (6)**: `func_impl/{eigh,eigvalsh}.rs` mirror the CPU entry
  (line diff), including `TensorMut`/owned impls and the builder; standard route
  is `SYEVD` → `cusolverDnXsyevd` only (`xsyevd.rs:88-107`; no `syevd.rs` exists);
  generalized route is `Xsygvd` when `sygvd_available()` else typed
  `?sygvd/?hegvd` (`sygvd.rs:397-455`), `RSTSR_CUDA_GATE` pins it
  (`route.rs:28-59`); builder accepts only `evd`/`gvd`
  (`ref_impl_blas.rs:292-296,322-326`); default failure is NaN-fill plus stream
  poison, `linalg_check_info` raises `InvalidValue` (module docs and
  `eigh.md:337-340`); no diagonal canonicalization on CUDA, HIP zeroing scoped as
  in F6; mutable `b` in the builder is written back only on `info == 0`
  (`layout.rs:127-157`), consistent with "Cholesky or untouched". HIP routes are
  symlinks that resolve to the CUDA files. Verification `host_ci_only` with
  `ci_host` + `ci_compile` evidence matches `tier3-cuda.yml:65,69` and
  `tier3-hip.yml:64,70`; no eigensolver runs there. All hardware test functions
  exist.

## D. Records with no issue (beyond cross-cutting F2/F5/F10)

`eigh`: standard × Serial, OpenBLAS, MKL, BLIS, AOCL, KML, CUDA; generalized ×
Serial, Faer, OpenBLAS, MKL, BLIS, AOCL, KML, CUDA; builder × Serial, Faer,
OpenBLAS, MKL, BLIS, AOCL, KML; CUDA builder (status correct).
`eigvalsh`: standard × Serial, OpenBLAS, MKL, BLIS, AOCL, CUDA; generalized ×
Serial, Faer, OpenBLAS, MKL, BLIS, AOCL, CUDA; builder × Serial, Faer, OpenBLAS,
MKL, BLIS, AOCL; CUDA builder (status correct).
HIP records are correct in status, route, verification and evidence; their only
data change is dropping the identity condition (F3).

## E. Unresolved facts requiring a maintainer decision

1. **Meaning of `conditional`** (F1): runtime-rejection only (synthesis) or
   "device differs from family contract". Decides 6 record statuses.
2. **Form granularity** (§A, F2): keep 3 forms with condition classification, or
   split ownership into 5 forms (100 records). The evidence scout recommended 5;
   the generation scout recommended 3; the pilot implemented 3 without recording
   the resolution of GENERATION-FACTS §11 Q2/Q8.
3. **Whether CI gating, route policy and verification notes may appear on
   caller-facing surfaces** (F2/F3): charter text says no for routes/evidence;
   the pilot's `ci_context_gated` and route-summary conditions say yes.
4. **Accelerate tier listing** (F7): fix `rules/testing.md` separately, or note
   the gap in the ledger README.
5. **KML `eigvalsh` shared n-D tests** (F4): accept a known-red T4 cell, add a
   skip flag like `GENERALIZED_ND_EIGVALSH`, or implement the batched path. Not G4.
6. **HIP generic `Xsygvd` and diagonal zeroing** (F6): qualify the authored
   `eigh.md` wording, or add zeroing to `xsygvd.rs` before any hipSOLVER exports
   the entry. Not G4.
7. **Lifecycle column** (F8): keep the all-`none` audit column or hide it while
   empty.
8. **Dual home with authored prose** (F10): accept the overlap, or authorize a
   later bounded authored-doc trim (GENERATION-FACTS §4 option b).

## F. Proposed changes, ordered

Data-only (ledger TOML and locales; regenerate; no code):

1. Add `failure_lapack_invalid_value` to the three KML `eigvalsh` records (F4).
2. Remove `ci_context_gated` (6 records), `kml_nd_standard_unverified` (1),
   `hip_shared_source_tree` (8) and their locale keys (F3).
3. Reword `hip_generalized_typed_route` to the loaded-library fact (F6).
4. Replace all evidence `tests[]` entries with full module paths; confirm with
   `-- --list` once (F5).
5. Apply the decided status rule to the two Faer standard records and write the
   rule into `schema.toml` and `README.md` (F1).
6. Optionally drop `cuda_generalized_route_gate` from the two CUDA generalized
   records (F2), pending decision 3.

Renderer/schema (needs the main session, not the record writer):

7. Form-level common conditions; rustdoc/public cells show only record deltas
   (F2).
8. Hide the Lifecycle column when empty (F8).
9. Validator: enforce dotted full-path format on `tests[]`; optionally check that
   `job` and `command` occur in the cited workflow file (F9).

Not G4, to record only: `rules/testing.md` T2 listing; KML shared n-D `eigvalsh`
tests; `eigh.md` HIP diagonal wording.

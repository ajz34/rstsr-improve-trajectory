# Phase 3: comprehensive API docstring revamp

Status: COMPLETE on 2026-12-19. Final HEAD `16139361` on `261217/docs-revamp`,
20 commits above the main pin. Implementation used the existing
`/home/a/rstsr_pack/rstsr` checkout directly, as the maintainer confirmed no
other session races this work.

## Authorization and delivery

The maintainer explicitly authorized an automatic, no-stop Phase-3 run and
automatic Git commits on the documentation branch. Main commits each reviewed
and validated group directly on `261217/docs-revamp`. No push, PR, rebase,
runtime change, or public API change is authorized.

Important non-confident decisions/findings are logged in
`PHASE3-DECISIONS.md` with conservative documentation treatment. They do not
stop the campaign. A failed semantic gate is fixed, narrowed, or omitted from
the public contract before the group commit.

## Comprehensive scope

The end state is the full public, user-facing `rstsr-linalg-traits` and
`rstsr-core` documentation surface under `api-doc-conventions`, the linalg
profile, and `references/overload-patterns.md`.

- Linalg: all 36 remaining families, required result/argument/builder types,
  minimal generated variants/traits, and module-floor gaps.
- Core: every full-tier tracked module plus missing tracker decisions for public
  surfaces such as `tensordot` and `flip_trans`.
- Existing coverage CSVs are the completion trackers. Batch labels are
  `P3-L1`..`P3-L3` and `P3-C1`..`P3-C3`; notes use overload labels `O0`-`O5`.
- Re-export aliases, macro-generated operator traits, private helpers, and
  device internals retain their explicit minimal/exempt treatment.
- Book/user-guide phases 1 and 2 remain deferred until API work.

No runtime, public API, export, driver, or numerical changes.

## Six review/commit groups

Execution may use smaller sub-batches inside a group, but each row has one
integrated semantic/style review and one group commit.

| Group | Scope | Organizational rationale |
| --- | --- | --- |
| L1 | `cholesky`, `cho_factor`, `cho_solve`, `det`, `slogdet`, `inv`, `matrix_power`, `solve_general`, `solve_triangular`, `solve_symmetric`, `lu`, `lu_factor`, `lu_solve`, `ldl`, `qr`, `matrix_norm`, `vector_norm`; associated types | Solvers, factor/reuse contracts, norms, and comparatively uniform dense operations |
| L2 | `eig`, `eigvals`, `svd`, `svdvals`, `lstsq`, `matrix_rank`, `pinv`, `schur`; associated types/builders | Spectral, rank/tolerance, driver-heavy, and non-unique numerical contracts |
| L3 | `expm`, `logm`, `sqrtm`, `funm`, `fractional_matrix_power`, `sinm`, `cosm`, `tanm`, `sinhm`, `coshm`, `tanhm`; `MatrixFunctionResult` | Shared matrix-function result and backend conventions |
| C1 | Manipulation, `asarray`, creation, creation-from-tensor, `astype`, core linalg and `ext_linalg`, including missing `tensordot` tracking | Mostly mechanical adaptive migration with signature/order/ownership exemplars |
| C2 | Basic/advanced/array indexing, ownership/device conversion, iterators, assignment, tensor utility types | Behavior-heavy indexing and target-dependent ownership/copy contracts |
| C3 | Reductions, sorting/searching/set/nonzero, operators, elementwise maps, remaining utility/module floors and tracker gaps | Numeric/order conventions and macro-generated/minimal surfaces |

L1-L3 run sequentially because they share `traits_def.rs` and the linalg CSV.
C1-C3 use the same single-checkout stream to prevent tracker and doctest
collisions. Main may overlap read-only review with the next group's scouting only
when file ownership is disjoint.

## Writer-owned scouting and documentation code

Main dispatches one MiniMax-M4 writer per group. The writer, not main, creates
and directs nested DeepSeek-Flash scouts and doc-code generators. The writer
must:

1. Read current policy, overload patterns, accepted exemplar, and group scope.
2. Plan internal sub-batches and delegate source/device/test scouting to nested
   DeepSeek agents with disjoint report scopes.
3. Delegate substantial doc_draft/example support code to nested DeepSeek agents
   while retaining ownership of authored prose.
4. Reference local NumPy/SciPy/PyTorch/other source checkouts when behavior is
   modeled or uncertain; do not imitate their prose blindly or invent parity.
5. Record exact files, real-output examples, tests, and unresolved concerns.
6. Continue through the whole group without waiting for per-function permission.

Writers do not commit, push, edit book/user guides, or modify runtime/public API.
They may propose a policy/tracker correction; main owns shared policy changes.

## Main review, validation, and commit loop

For each group:

1. Inspect the complete diff and exact file scope.
2. Run relevant doc_draft, integration, doctest, rustdoc, formatting, and diff
   gates serially where required.
3. Dispatch fresh GLM-5.4 semantic review and Kimi K3.1 Pro writing-style review.
4. Use reusable Kimi high finalization for accepted findings; substantial
   semantic repair returns to the group writer or its nested scout.
5. Re-run affected checks and inspect final diff.
6. Commit directly on `261217/docs-revamp` and verify the clean checkout and
   commit identity.
7. Update this record, decisions log, roadmap, and memory; start the next group
   without waiting for per-group maintainer approval.

No automatic commit with an unresolved Critical/Major documentation error.
Instead narrow or correct the claim, log the issue, and continue the remaining
group work.

## Overload-pattern policy

Commit `55147886` adds `references/overload-patterns.md` and links it from the
core skill and linalg profile. It defines:

- `O0` simple;
- `O1` parameter-level;
- `O2` semantic call forms;
- `O3` signature table;
- `O4` behavior-heavy;
- `O5` ownership-heavy family.

Every semantic form remains discoverable exactly once. Visible examples teach
distinct behavior; doc_draft tests may cover more forms than are displayed.

## Final result

All six groups are reviewed, validated, and committed. No push or PR was made.
The final checkout is clean.

Completed this run:

- `55147886` `rstsr-agents (docs): classify API overload patterns`.
- `0ae9b915` `rstsr-linalg-traits (docs): document solvers and factorizations`:
  17 L1 families + 10 associated types, 38 files. Main validation 172 doc_draft
  + 70 integration + 48 doctests, rustdoc/fmt/diff green. GLM semantic and Kimi
  readability review and delta re-review resolved, including paired-order
  examples and NumPy/SciPy corrections.
- `9b967262` `rstsr-linalg-traits (docs): document spectral and rank APIs`: 8
  families + 10 associated type/builder rows, 20 files. Main validation 294
  doc_draft + 70 integration + 75 doctests, rustdoc/fmt/diff green. GLM/Kimi
  review and delta re-review resolved all findings. Runtime anomalies are logged
  without code changes.
- `0d6024fa` `rstsr-linalg-traits (docs): document matrix functions`: 11
  families + shared result/module floors + bounded facade triad, 51 files. Main
  validation 402 doc_draft + 70 integration + 108 doctests, 14+12 facade tests,
  parity/rustdoc/fmt/diff green. GLM/Kimi delta reviews resolved. All 38 linalg
  families are now done. Doc_draft clippy style cleanup is deferred to final
  mechanical cleanup; runtime/export findings remain logged.
- `00492a46` `rstsr-agents (docs): clarify allocation order semantics`: canonical
  policy (c) for logical values independent of order with allocation layout
  following device order; Returns owns layout and no artificial per-order value
  example is required.
- `6bec0214` `rstsr-core (docs): adapt construction and manipulation contracts`:
  34 C1 coverage rows, 57 files. Main validation 204 doc_draft + 349 doctests
  (2 ignored), rustdoc/fmt/diff green. GLM/Kimi reviews and delta re-reviews
  resolved. Added tensordot/flip_trans tracking and vecdot difference registry.
- `1f5c49fc` `rstsr-core (docs): adapt indexing and conversion contracts`: 16 C2
  rows, 21 files. Main validation 207 doc_draft + 346 doctests (2 ignored),
  rustdoc/fmt/diff green. GLM/Kimi reviews and repeated delta reviews resolved,
  including mutable iterator guard/order/panic wording and conversion layouts.
- `7379bf99` `rstsr-agents (docs): clarify generated API documentation scope`:
  generated public free functions and associated methods are not covered by the
  macro-generated trait exemption.
- `16139361` `rstsr-core (docs): complete numeric and generated API contracts`:
  final C3 hand-written and generated public APIs, 119 files. Added full anchors
  for 23 reduction and 83 operator families, minimal variants/methods, remaining
  public module/type/field floors, 12 registry differences, and configuration-
  independent examples. Completed the 66-item linalg doc_draft clippy cleanup.

Final main/reviewer gates: core doc_draft 298 passed in each of four default/
explicit-feature entry configurations; 512 core doctests passed, 2 ignored;
linalg doc_draft 402, integration 70, doctests 108; linalg all-target clippy zero
warnings; core/facade/linalg rustdoc warnings denied; fmt/diff clean. Final GLM
semantic and Kimi readability reviews and delta re-reviews have no open
Critical/Major/Medium item.

Coverage: all 38 linalg families are done. Core CSV has 96 rows, 93 done and 3
na, with no todo/partial row. The supported claim is every tracked user-facing
module and anchor in rstsr-core and the user-facing linalg profile is documented
per policy; it is not a claim of zero missing docs on declared internal,
device-trait, and developer-tier surfaces. Runtime/build findings remain in the
group notes and `PHASE3-DECISIONS.md`.

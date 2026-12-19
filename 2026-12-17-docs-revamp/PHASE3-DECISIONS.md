# Phase 3 decisions and uncertainty log

Status: ACTIVE running log. Important uncertainty is recorded here without
stopping the automatic documentation campaign. Public docs use conservative
contracts until source/test evidence resolves an item.

## D1: Comprehensive coverage, bounded commits

- Decision: cover all public user-facing linalg and core APIs, not a subset.
- Organization: three linalg and three core review/commit groups, with internal
  execution sub-batches allowed.
- Rationale: consistent style and fewer review cycles without one campaign-sized
  commit.
- Confidence: high; explicitly directed by maintainer.

## D2: Writer owns scouts and doc-code generators

- Decision: main dispatches MiniMax writers; each writer creates and manages its
  nested DeepSeek scouts and documentation-code workers.
- Rationale: the writer owns the evidence needed for its prose and can partition
  work without root-level per-function scouting.
- Confidence: high; explicitly directed by maintainer.

## D3: Overload classification

- Decision: use `O0`-`O5` in `references/overload-patterns.md`; one canonical
  presentation, behavior-based visible examples, broader doc_draft coverage as
  useful.
- Rationale: removes duplicate table/list/example syntax while retaining every
  semantic form and useful ownership/order teaching.
- Confidence: high; maintainer accepted the separation.
- Reconsider when: a family cannot preserve all accepted forms under its chosen
  primary pattern.

## D4: Automatic commits and no push

- Decision: main commits each validated/reviewed group directly on
  `261217/docs-revamp` in the existing checkout.
- Rationale: explicit maintainer auto-commit authorization while preserving a
  single integration stream.
- Confidence: high. No push or PR is authorized.

## D5: Existing checkout

- Decision: use existing `/home/a/rstsr_pack/rstsr` directly. The clean
  `rstsr-wt-api-docs` worktree and empty task branch created moments earlier were
  removed after the maintainer said not to spawn a new worktree.
- Evidence: no writer had edited it; HEAD matched `55147886`; removal required a
  clean status. Other pre-existing worktrees remain untouched.
- Confidence: high; maintainer confirmed no other session races this work.

## Open uncertainty register

L1 writer-verified uncertainty and conservative treatment are recorded in
`PHASE3-L1-NOTES.md` U1-U9. Main accepts the non-stopping treatment for review:
source-derived CUDA/HIP and non-OpenBLAS claims are not described as locally
runtime-verified; untested NormOrd and zero-slice/pivot edges are omitted rather
than guessed. The empty-det/slogdet statements and SciPy >=1.18 cleaning claim
receive explicit semantic review before commit.

L1 out-of-scope follow-ups are assigned as follows:

- module-floor rows: L3 final linalg cleanup;
- facade QR mode and `ldl` Xhetrs wording: L3 facade synchronization with its
  documentation validation;
- two stale rstsr-blas-traits test comments: final documentation-only cleanup,
  without changing test logic or treating them as public rustdoc contracts.

The stopped preliminary SVD observations are not recorded as facts. Each future
entry should contain:

- ID and affected APIs/files;
- competing interpretations and current source/test evidence;
- conservative documentation treatment;
- confidence and missing evidence;
- condition for reconsideration and whether later runtime work is separate.

## L1 review disposition

Committed as `0ae9b915` after all findings were resolved. Semantic review fixed
NumPy matrix-power dtype wording, SciPy cho_solve singular-factor wording,
zero-size solve behavior, LDL triangle/permutation and unit-diagonal wording,
norm integer type, LU singularity qualifiers, and doc_draft/example identity.
Readability review added 12 compact paired-order examples, simplified the common
QR example, clarified string-order refusal, and delegated duplicate Returns
fields. Final gates: 172 doc_draft + 70 integration + 48 doctests, rustdoc/fmt/
diff clean. Remaining U1-U9 uncertainty stays recorded in PHASE3-L1-NOTES.md.

## L2 pre-review decisions and uncertainty

Writer evidence and conservative treatment are in `PHASE3-L2-NOTES.md` U1-U13.
The important non-runtime-stop item is U3: Faer complex SVD currently returns
`Vt = V^T`, so reconstruction uses `conj(vt)`, unlike CPU BLAS and CUDA/HIP
`V^H`. The public docs state the tested device-specific behavior. This is logged
as a probable runtime bug for separate maintainer triage; Phase 3 does not change
the numerical implementation or conceal the difference.

Other treatment: source-derived CUDA/HIP and non-OpenBLAS claims carry no local
runtime-tested assertion; zero-tolerance rank is not assigned a backend-independent
value; owned eig is documented as currently copied despite stale comments;
homogeneous NaN selection is documented per slice. L2 semantic review must check
the CPU wide-mutable lstsq rule, Faer zero-size tolerance-shape gap, and all
builder/driver claims before commit.

Out-of-scope assignment:

- stale eig/SVD source comments: L3 documentation-only cleanup where applicable;
- PinvResult prelude omission: separate public-API/export triage, no export edit;
- missing curated cheatsheet lstsq row: optional coverage, not a false contract;
  defer unless the final facade synchronization adds it with the required triad;
- Faer complex vt behavior: separate runtime issue, never fixed in this campaign;
- module floors: L3 final linalg cleanup.

## L2 review disposition

Committed as `9b967262`. GLM and Kimi findings were all fixed and delta reviews
passed. Corrections covered real Schur 2x2 blocks, SciPy pinv tolerances and exact
signatures, CuPy SVD driver wording, CUDA/HIP lstsq poison versus guard paths,
Homogeneous availability, O0/O1 presentation, accordance links, and Returns
detail ownership. Main gates 294 doc_draft + 70 integration + 75 doctests plus
rustdoc/fmt/diff. Runtime R1 Faer complex vt, R2 Faer pinv_f NaN panic, and R5
PinvResult export omission remain open and are not runtime/API changes here.

## L3 pre-review decisions and runtime findings

All 38 linalg family rows are now `done`; L3 review covers the final 11 matrix
functions, shared result type, module floors, and facade triad. Conservative
uncertainty is in `PHASE3-L3-NOTES.md` U1-U9. CPU-only availability and real/
complex result branches are documented from source/tests without GPU or
non-OpenBLAS runtime claims.

Important runtime-only findings, not changed by Phase 3:

- `rstsr-blas-traits/src/matfun/{sqrtm,sqrtm_triu}.rs`: possible `?TRSYL` scale
  direction defect for extreme scaling, matching SciPy 1.18.1 but fixed in SciPy
  main (`fb0a4b1e3d`).
- `rstsr-blas-traits/src/matfun/expm.rs`: degree estimator orientation differs
  from SciPy and lacks the reference overflow fallback; docs only state possible
  degree/squaring/rounding differences and make no extreme-input accuracy claim.

Export omissions `ExpmAPI` and `PinvResult` remain separate public-API triage.
The L3 review completed comment-only cleanup for stale undeclared
`src/blas_impl/*.rs` eig/SVD/Schur/matrix-function comments and corresponding
`ref_impl_blas.rs` comments. Main fixed the final sqrtm nilpotent, remainder
bound, and kernel-buffer leftovers. The two additional static runtime hazards
are now logged in `PHASE3-L3-NOTES.md`: possible inv_ssq nontermination on
inf/NaN loops and funm maybe_real NaN filtering. Empty book matrix-function
status cells belong to the deferred user-doc phase; the optional facade lstsq
row remains unadded.

## L3 review disposition and linalg completion

Committed as `0d6024fa`; all 38 linalg families are done. Review fixed Parlett
closure wording, fractional remainder bounds, registry drift, result dtype
qualification, prelude header export example, SciPy data-dependent result rules,
and stale shared-source comments. Runtime-only log now also includes inv_ssq
inf/NaN nontermination hazards and funm maybe_real NaN filtering. Main gates:
402 doc_draft + 70 integration + 108 doctests, 14+12 facade tests, parity,
rustdoc/fmt/diff. The 66 doc_draft clippy style errors across L1-L3 are assigned
to final mechanical cleanup before any PR-level all-target clippy gate; they do
not block the documentation group commits.

## C1 pre-review decisions and uncertainty

C1 migrated 34 tracker rows with a net reduction in duplicated prose. Writer
uncertainty and runtime findings are in `PHASE3-C1-NOTES.md` U1-U18/R1-R8.
Important source corrections include transpose axis direction, expand_dims None
panic behavior, repeat list-axis refusal, roll/tile broadcasting and repetition,
to_prefer/to_layout layout semantics, vecdot order dependence, and astype cast
rules. All changed examples are doc_draft-first.

U15 is an explicit policy question under review: values can be order-independent
while a newly allocated result's memory layout follows device order. Main will
either accept the qualified statement as policy-compatible or amend the policy/
pages consistently; it will not require artificial per-order value examples.
U9's vecdot NumPy-difference registry omission must be resolved before final
coverage acceptance if semantic review confirms the difference.

Runtime-only log: expand_dims_f(None) panic, roll source-comment/NumPy mismatch,
possible reshape zero+-1 divide by zero, unchecked tile/repeat products,
to_layout shape-change order behavior, scalar vecdot empty-axis ambiguity, and
untested Vec container forms. No runtime line is changed.

## C1 review disposition

Policy (c) was committed separately as `00492a46`; C1 was committed as
`6bec0214`. All semantic/readability findings and delta reviews resolved:
reshape -1 contract, asarray longer-input behavior and accordance, extension
local overloads, nine per-mode example groups, concat containers, tracker/module
floors, and allocation-order consistency. Main gates 204 doc_draft + 349
doctests (2 ignored), rustdoc/fmt/diff. Runtime R1-R8 remain in C1 notes. Final
low-risk polish clarified matmul/into_shape lead-ins, atleast ownership
duplication, astype allocation order, and tracker O0 labels.

## C2 pre-review decisions and uncertainty

C2 migrated the behavior-heavy indexing, ownership/device conversion, iterator,
and assignment rows. Writer evidence is in `PHASE3-C2-NOTES.md` U1-U8/R1-R6.
The docs preserve distinct duplicate-write rules for array_index_assign,
mask_assign, index_put, and put_along_axis; consolidate O4 containers/indexer
kinds; and state copy/move predicates by coverage rather than contiguity.
Device-pair conversion and same_device wording require explicit semantic review.

Runtime-only findings include stale reverse indexed-iterator indices,
unvalidated update_offset, partially fallible axes_iter, broadcast mutable-view
write-back panic, pack/unpack arithmetic hazards, and debug-grade device index
gathering. No runtime line changed. Stale book/api_specification ownership text
is deferred to final facade synchronization or the user-doc phase as appropriate.

## C2 review disposition

Committed as `1f5c49fc`. Reviews fixed zero-size mask wording, indexed-axis
iterator order and per-mode examples, CUDA cross-ordinal conversion, mutable
iterator Panics, index_put accordance/None, conversion order classifications,
ArrayIndexArgs duplication, mirror trait methods, API-index summaries, and the
unguarded mutable with_order constructor. Final wording records A/C/F order
preservation and K/G permuted positions; R7 logs the missing guard. Main gates
207 doc_draft + 346 doctests (2 ignored), rustdoc/fmt/diff. Other runtime U/R
items stay in C2 notes.

## C3 pre-review and final coverage decision

C3 primary gates and the linalg doc_draft clippy cleanup are green. However,
Phase 3 is not yet complete: the writer found public macro-generated free
functions with only module-level docs, three minimal-tier `todo` rows, and 57
public modules without the required one-line floor. Current policy §2 explicitly
selects panic-version free functions such as `sum` as full anchors; the §1.3
exemption covers macro-generated operator traits, not those public functions.

Decision: do not silently extend the trait exemption. Final C3 work must give
generated public free functions source-accurate per-item documentation or an
explicit maintainer-approved policy change, complete the DeviceCpu/TensorBase/
creation-trait minimal rows, and add the missing public module floors. These are
documentation-only macro attributes/comments, not runtime changes. The final
coverage audit must distinguish completed public surfaces from optional internal
module-floor scope.

C3 runtime/uncertainty details remain in `PHASE3-C3-NOTES.md` U1-U8/R1-R7.

## C3 final disposition and Phase 3 completion

Committed as `16139361`; final HEAD on `261217/docs-revamp`. Generated public
functions were implemented rather than exempted: 23 reduction and 83 operator
families have full anchors, with minimal generated variants/methods. All public
module floors and the DeviceCpu/TensorBase/creation-trait minimal rows are done.
Core CSV is 96 rows, 93 done and 3 na, no todo/partial; all 38 linalg families
are done.

Final reviews resolved generated example placement, per-mode operator examples,
ext promotion notices, local dtype call forms, count_nonzero bool restrictions,
CUDA/HIP arg-reduction contiguity, unary K layout, one-pass variance on all eight
anchors, 12 registry differences, and public documentation residue. The proposed
Array-API mean dtype change was correctly rejected: all pinned stubs through
2025.12 and draft omit dtype. Final GLM/Kimi delta verdicts have no open
Critical/Major/Medium item.

Main/reviewer gates: core doc_draft 298 in each of four feature configurations,
512 core doctests with 2 ignored, linalg 402 doc_draft + 70 integration + 108
doctests, linalg clippy zero warnings, core/facade/linalg rustdoc warnings denied,
fmt/diff clean. The linalg 66-item clippy style cleanup changed no test behavior.

Coverage wording is deliberately bounded: every tracked user-facing module and
anchor is documented per policy; remaining missing_docs are declared internal,
device-trait, and developer-tier surfaces (core 295, linalg 34), not silently
claimed as zero. GPU statements remain source-derived.

Maintainer follow-up outside Phase 3: the num-traits feature split gives
downstream default builds libm-only while workspace tests enable std. C3 examples
were moved to inputs verified identical under both configurations (129 blocks,
137 expectations, plus 24 generated order checks); no Cargo/runtime change was
made. Other linalg/core runtime and export anomalies remain in group notes and
are not fixed by this campaign. Book/user-guide phases remain deferred, not
completed by Phase 3.

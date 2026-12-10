# E — docs, corpus and spec conformance, round-2 review (double check), branch `261209/cuda-linalg-rest` @ `b5680199`

Scope: my round-1 findings R-2, R-10, R-13, R-14, R-17, R-18, R-19, R-28 re-checked at HEAD;
the five post-review commits' effects on the corpus, the user-facing docs, the commit messages
and the PR draft; and spec conformance against `PLAN.md` (§1 scope, §5 entry twins, §6 tests,
§13 the R7 route order, §14 the gate landing) and the owner rulings in
`GRILL-R7-QUESTIONS.md` / `GRILL-R10-QUESTIONS.md`. "Corpus" below means the files the round-2
README names: `rstsr-agents/adr/adr-0013-cuda-linalg-tier.md`, the three skills
(`cuda-linalg-translation`, `driver-translation-parity`, `lapacke-translation`), the rules
(`testing.md`, `code-style-general-guide.md`), the CI workflow files, the `rstsr-cuda` crate docs
(`lib.rs`, `linalg/doc.md`, `matmul/doc.md`, `cusolver_wrap/doc.md`, the module docs under
`driver_impl/`), the PR draft and the round-1 review records.

Read-only: the `rstsr` checkout was not modified. No cargo build or test was run by me; test
counts and build results are taken from the lead's round-2 gate log
(`review/round2/lead/gates-run.log`, all steps `rc=0` except the documented
`check_facade_nodefault` `rc=101`), which I read. Everything else is static reading of HEAD,
`git diff 9d01ef62...HEAD`, `git show` of the fix commits, and grep/python.

Dedup note: I read `a-driver-tier.md`, `b-entry-layer.md`, `d-tests-ratchets.md`,
`f-fresh-eyes.md` and `lead/lead-notes.md` before writing, and I do not re-report
A4 (`doc.md:18`/`x_symbol` probe policy), B2 (`getri` upload doc), F2 (matmul candidate table),
LEAD-3/U1 (host-workspace blocking claim) or LEAD-1/LEAD-2. Where one of my findings touches
theirs, I say so and attribute the substantive proof to them.

## Findings

### E1 — The cuda-linalg skill still presents the info rule and the per-slice report set as future work
- file:line (HEAD b5680199):
  `rstsr-agents/skills/cuda-linalg-translation/SKILL.md:231-235`, `:260-264`
- category: docs
- severity: low
- confidence: confirmed (read)
- prior: R-13 (FIXED_INCOMPLETE residual); the fix table claims R-13 brought "both skills and
  ADR-0013 ... to the settled surface and counts"
- evidence: the skill's §5 says
  `:231-235` "A nonzero `info` is a failure, as in the CPU's `map_lapack_info`. A routine whose
  positive `info` is a valid result — `getrf`, where it is the pivot at which the factor became
  exactly singular — needs a rule; add it with that routine, not before.";
  `:260-264` "In a stack, the four entries with a report (`cholesky`, `cho_factor`, `eigh`,
  `eigvalsh`) run each slice's call inside `poison::with_slice_index(i, ..)`".
  At HEAD the rule exists and `getrf` uses it: `src/linalg/info.rs:13` `pub enum InfoRule`,
  `src/driver_impl/cusolver/solve/getrf.rs:111` `self.run_with_rule(InfoRule::NegativeOnly)` and
  `:117` `run_with_rule(InfoRule::AnyNonzero)` (the `run()` / `run_with_info()` split);
  `with_slice_index` is called from 15 `func_impl/*.rs` files
  (`cho_factor cholesky det eigh eigvalsh inv ldl lu lu_factor pinv qr solve_general
  solve_symmetric svd svdvals`) plus `ref_impl_blas.rs:495` for `slogdet`'s nd body. The crate
  doc already lists the full set: `linalg/doc.md:269-279` "in every entry that can report a
  failure (`cholesky`, `cho_factor`, `eigh`, `eigvalsh`, the LU/det/slogdet/inv/qr/svd/pinv family
  and the two solves)". The skill paragraphs predate `5c5d56bb` and were not touched by
  `0735ccd4`.
- why wrong / impact: the skill is the operating manual for the next translation. As written it
  invites (a) a second info rule or `AnyNonzero` on `getrf` (a positive pivot would then be
  reported as a failure, contradicting the R6/D18 policy), and (b) dropping
  `with_slice_index` from nine of the fifteen reporting entries — exactly the R-6 defect (a
  stacked failure is reported as slice 0). Nothing crashes; the next translation regresses
  silently.
- fix (if warranted): rewrite :231-235 to state `InfoRule` and the `run()`/`run_with_info()`
  split of `getrf`; rewrite :260-264 to the list `doc.md:269-279` uses (or a pointer to that
  section), keeping the thread-local rationale. Same for any `det`-family sentence that repeats
  the "needs a rule" framing.
- verify: `grep -n "with_slice_index" crates-device/rstsr-cuda/src/linalg/func_impl/*.rs`,
  `grep -n "InfoRule" crates-device/rstsr-cuda/src/linalg/info.rs` and
  `crates-device/rstsr-cuda/src/driver_impl/cusolver/solve/getrf.rs`; the skill should then match
  `linalg/doc.md:226-279` and `driver_impl/cusolver/solve/sytrf.rs:13` (`NegativeOnly`, stated
  correctly there).

### E2 — ADR-0013 §5 does not record the owner's route order, and its one X-resolution sentence misdescribes `dynamic-linking`
- file:line (HEAD b5680199): `rstsr-agents/adr/adr-0013-cuda-linalg-tier.md:163-169`;
  corroboration `crates-device/rstsr-cuda/src/cusolver_wrap/x_symbol.rs:14-15`,
  `crates-device/rstsr-cuda/Cargo.toml:92-96`, `cusolver_wrap/doc.md:51-61`;
  the untracked source of the rule is `PLAN.md:322-336` (§13 R7 ruling, landed after
  the owner's R7 answers in `GRILL-R7-QUESTIONS.md:142-150`); the citation without the policy is
  `driver_impl/cusolver/qr/xgeqrf.rs:8-11`
- category: spec
- severity: low
- confidence: confirmed (read); the `dynamic-linking` half is also A4's proof, which I do not
  re-derive
- prior: R-13 (FIXED_INCOMPLETE residual — the fix added the gate/x_symbol mechanics but not the
  selection rule), R-10 docs half, R-18 (the plan reference below)
- evidence: ADR §5 says only
  ":164-169 A run-time route gate (`cusolver_wrap/route.rs`, `RSTSR_CUDA_GATE`) pins the legacy or
  the generic arm for diagnostics; the generic 64-bit entries cudarc does not declare are
  resolved from the loaded library by name (`cusolver_wrap/x_symbol.rs`), with the build-time
  version as the ceiling under `dynamic-linking`; neither route is an `rstsr-ffi` dependency."
  The owner's rule (`PLAN.md:322-327`, R7) is three-tier:
  "X when the entry is ungated; the legacy typed entry when the X entry is version-gated and the
  legacy one is not; a toolkit-version cfg branch only when both are gated (no such routine in
  the campaign) ... the X-eligible surface is exactly the ungated entries."
  Neither the ADR nor either skill states that order; the parity skill's R1 (`:39-47`) is about
  file naming only. The one tracked code comment that cites the rule is
  `xgeqrf.rs:8-11`: "The route is the 64-bit generic entry `cusolverDnXgeqrf`, per the route
  order (`X` when the entry is ungated): the typed `cusolverDn<t>geqrf` twins exist and are
  exported, but the plan's order prefers the generic entry."
  The same ADR sentence is wrong for the mode it names: under `dynamic-linking` there is no name
  resolution at all — `x_symbol.rs:14-15` "`dynamic-linking` links them instead (that mode's
  contract: the toolkit you build for must have them)", and `Cargo.toml:92-96` "Link against the
  installed toolkit ... in this mode the loader resolves the symbols and the build-time version
  is the whole gate" — so a 13.4 build cannot run on a 13.3 library and take the legacy arm, and
  the build version is a requirement there, not a "ceiling". `doc.md:51-61` states the two modes
  correctly; `doc.md:18` is the same falsehood A4 already reports.
- why wrong / impact: the ADR is the canonical "why" the round-2 README names, and the owner's
  rule says scratch decisions are not policy (AGENTS.local.md). A reviewer or translator reading only tracked files
  cannot decide (or check) a new route, and the only sentence about X resolution teaches the
  wrong contract. `xgeqrf.rs` then has to cite "the plan's order", which is both an untracked
  reference and an R-18 violation.
- fix (if warranted): in ADR §5, add the three-tier order verbatim in corpus words, name the
  gated family (`Xsytrf`/`Xhetrf`/`Xhetrs` at 13.4, `Xlarft` 12.4/12.5, `Xgeev` 12.6, `Xsygvd`
  13.2) and say the ungated surface always goes to X; record the reason when the legacy arm is
  chosen (a stack row / the existing declared-exception style), then replace the "ceiling"
  clause with the two modes' contracts (default `fallback-dynamic-loading`: the loaded library's
  export decides; `dynamic-linking`: the build must link it — ADR-owned now that A4 is open).
  Point `xgeqrf.rs` and the two skills at that paragraph.
- verify: `grep -rn "route order\|when the entry is ungated" rstsr-agents/` returns the ADR
  paragraph; `grep -rn "the plan's order" crates-device/ rstsr-agents/` returns nothing; the
  `CUDARC_CUDA_VERSION=12060`/`dynamic-linking` split is described in one place, consistently
  with `x_symbol.rs:14-15` and `Cargo.toml:92-96`.

### E3 — The retired typed `potrf` route is still described in two places, one of them a false claim
- file:line (HEAD b5680199): `crates-device/rstsr-cuda/src/driver_impl/cusolver/solve/xpotrf.rs:12-18`;
  `rstsr-agents/skills/driver-translation-parity/SKILL.md:42-44`
- category: docs
- severity: low
- confidence: confirmed (read)
- prior: R-17 (FIXED_CORRECT; the same falsehood was fixed in `xgeqrf.rs`, this instance was
  missed); R-13 residual (skill example)
- evidence: `xpotrf.rs:12-14` says
  "The route is the 64-bit generic entry `cusolverDnXpotrf`, available on every supported
  toolkit: there is no typed `cusolverDn<t>potrf` twin to prefer." and `:17-18`
  "The file name carries the route: `xpotrf` calls the generic entry, and a legacy fallback
  would be `potrf.rs`." Both halves are stale: cudarc 0.19.10 declares the typed entries
  (`cudarc-0.19.10/src/cusolver/sys/mod.rs:2637` `cusolverDnDpotrf`, neighbours for s/c/z), and
  `e69235ee` ("route potrf through the generic cuSOLVER entry") says they were *removed by
  choice*: "the typed `cusolverDn<t>potrf` entries no longer have a reason to exist here: one
  call serves the four dtypes and the per-routine scalar trait goes away." The parity skill still
  uses that pair as its R1 example: "(`xpotrf.rs` calls `cusolverDnXpotrf`, `potrf.rs` the legacy
  typed one; a routine with both routes keeps the CPU-named file as the one holding the seam impl
  and the dispatch)" — `driver_impl/cusolver/solve/potrf.rs` does not exist at HEAD; the live
  dual-route pair is `sytrf.rs` (seam impl + dispatch, typed legacy calls) + `xsytrf.rs` (X
  route).
- why wrong / impact: `xpotrf.rs` is the module a new translation is told to copy; it teaches a
  false rule ("X-only because no typed twin exists") where the real rule is the R7 route order
  (R7 put `potrf` on the X arm even though the typed twin exists, because the X entry is
  ungated). The skill example points at a file that no longer exists. Neither is a behaviour
  bug; both mislead the next translator into copying the wrong justification and into a wrong
  path test.
- fix: restate the reason in `xpotrf.rs` as the `xgeqrf.rs:8-11` correction does ("the typed
  twins exist; the generic entry is ungated, so the route order puts this routine on X; one call
  serves the four dtypes and the typed scalar trait is retired"), and use `sytrf.rs`/`xsytrf.rs`
  as the skill's R1 dual-route example.
- verify: `grep -rn "typed.*potrf\|potrf.rs" crates-device/rstsr-cuda/src rstsr-agents/skills/`
  should have no claim that the typed twin does not exist, and `test -e
  crates-device/rstsr-cuda/src/driver_impl/cusolver/solve/potrf.rs` is false.

### E4 — The path-parity test, the testing rule and the CI header still enumerate the pre-general-class surface
- file:line (HEAD b5680199):
  `crates-device/rstsr-cuda/tests/entry_develop/test_path_parity.rs:46` and `:56` (the `gesdd`
  rows), `rstsr-agents/rules/testing.md:103-109`, `.github/workflows/tier3-cuda.yml:7`,
  `rstsr-agents/skills/driver-translation-parity/SKILL.md:319`
- category: docs
- severity: low
- confidence: confirmed (read); the test-count part is confirmed against the lead's gate log
- prior: R-13 (FIXED_INCOMPLETE residual; the parity §9/§2 text was fixed, these enumerations
  were not)
- evidence:
  1. the `UNIMPLEMENTED` rows for `gesdd` say
     `:46 ("src/lapack_svd/gesdd.rs", "not translated (general-class gap notice)")` and
     `:56` the driver twin, with the same text. The neighbouring `syev`/`sygv` rows use the
     accurate form `"the device library has no plain syev; the driver-name check refuses it"`,
     and the skill itself only names `eig`, `schur`, `lstsq` as the gap-notice set
     (`parity SKILL.md:391-396`), while `parity SKILL.md:326-327` says `svd` refuses `"gesdd"`
     because only `"gesvd"` is bound. cuSOLVER has no `gesdd`; the row's reason is the wrong
     class (it is a library absence + a declared driver-name refusal, not a general-class
     "implementable, not translated" notice).
  2. `testing.md:103-109` (added by `0735ccd4`) says of `rstsr-cuda`: "Its entries are the
     auto-discovered `tests/entry_linalg_cuda.rs` (the conformance body) and
     `tests/entry_develop/` (the device contracts); it has no `[[test]]` section and no
     `tests_driver_impl` / `tests_linalg_func` target." The crate has four auto-discovered
     entries and its own `tests/README.md` lists them: "two conformance entries, `entry_row_cuda`
     and `entry_linalg_cuda`, one development entry, `entry_develop`, and one issue-regression
     entry, `tests_issues`". Omitting `entry_row_cuda` matters most: it is the core-conformance
     body the same rule requires every device crate to carry (rule 1, `testing.md:94-98`).
  3. `.github/workflows/tier3-cuda.yml:3-8` says the host-side `--lib` suite is "180 tests, no
     device required" (and "This job does three things" while listing five numbered items).
     At HEAD `cargo test -p rstsr-cuda --lib` is **214** (lead's `gates-run.log`:

     `cuda_lib rc=0`, `gates/cuda_lib.log` "test result: ok. 214 passed"); the branch added 26
     `#[test]` attributes (185 at `9d01ef62` → 211 at HEAD). This confirms LEAD-4 from the
     other direction: the number was already stale at the fixed point and the branch widened the
     gap.
  4. `parity SKILL.md:319` heads the section "The eigensolvers' driver names (the one refusal
     class)" while its own body now covers the `svd` `"gesdd"` refusal (`:326-327`); retitle to
     "The bound driver names".
- why wrong / impact: the path test is the ratchet that is supposed to be the readable state of
  the tree; a wrong reason class weakens it for the next gap (and the skill/path-test pair
  disagree). The testing rule tells a new device crate that two of the four rstsr-cuda entries
  do not exist and omits its core-conformance body. The CI header number is the first number a
  reader sees, already wrong before the branch and now 34 off.
- fix: give the `gesdd` rows the `syev`-style reason (and align `gelsd`/`schur` wording with
  `lib.rs:68-71` if the same review touches them); list all four entries in `testing.md`;
  update the tier3 header count to 214 (or drop the hard number and say "the host-side `--lib`
  suite, >200 tests"), and the "three things" phrase to "five".
- verify: `grep -rn "gesdd" crates-device/rstsr-cuda/tests/entry_develop/test_path_parity.rs`
  should not say "general-class gap notice"; the head of `tests/README.md` is the reference list
  for `testing.md`; `cargo test -p rstsr-cuda --lib 2>/dev/null | grep "test result"` (lead-run)
  should print the documented number.

### E5 — The PR draft is stale for the five post-review commits and contains claims the branch contradicts
- file:line: `pr-draft/PR-1.md:1-2`, `:30-33`, `:50-51`, `:67-69`, `:70-71`
- category: docs
- severity: low
- confidence: confirmed (read)
- prior: new (the draft was written at the round-1 head `c173480d`; it is the artifact the owner
  would open)
- evidence:
  1. `:1-2` "head: `261209/cuda-linalg-rest` at `c173480d` (29 commits)" — HEAD is `b5680199`,
     34 commits (the five fix commits are unpushed on the branch).
  2. `:30-33` "The cuSOLVER translations resolve the generic 64-bit `X` entries at run time where
     cudarc declares them (`potrf`, `getrf`, `geqrf`, `gesvd`, ...), and fall back to the typed
     legacy entry only where no `X` exists (`orgqr`)". At HEAD the cudarc-declared X entries are
     called through those declarations directly (`xpotrf.rs`, `xgetrf.rs`, `xgeqrf.rs`,
     `xgesvd.rs` use the buffers/params path; no `x_symbol` probe), and the run-time symbol
     resolution serves only the version-gated indefinite family (six symbols in `x_symbol.rs`:
     `Xsytrf`/`Xhetrf`/`Xhetrs` + their `_bufferSize`); the typed legacy arm is also the
     *fallback when the X symbols are unavailable*, not only "where no `X` exists"
     (`sytrf.rs:17-19`; `doc.md:51-61`).
  3. `:50-51` "`DeviceChangeAPI`'s storage bound is stated in projection form, so a device whose
     raw storage is not a host vector can implement it" repeats the rationale R-28 removed: the
     bound at HEAD says "the trait's `R: DataAPI<Data = Self::Raw>` already forces the buffer
     type, and the projection keeps the impl spelled against the trait rather than one concrete
     device's buffer" (`rstsr-core/src/storage/conversion.rs:3-9`) — i.e. the projection is about
     impl spelling, not about reachability of a non-host storage.
  4. `:67-69` "`var`/`std` ... a real-valued pair fold that takes a complex operand ...;
     `matrix_power` stays real because the inverse it builds on does." The first half is the
     pre-`0735ccd4` state; at HEAD the whole `rt::linalg` surface including `matrix_power` serves
     `f32/f64/c32/c64` (`lib.rs:53`, `linalg/doc.md:307-310` "It serves complex input like the
     other entries: the inverse is the complex `getri` path", and the `matrix_power` complex
     cells landed in `0735ccd4`). The draft thus contradicts itself (`:13` lists `matrix_power`
     among the new entries, `:68` says it stays real).
  5. `:70-71` "the shared `rstsr-blas-traits` linalg bodies run for both dtypes on hardware
     (202 cells, up from 159)" — the round-2 gate log has `entry_linalg_cuda` **206** cells
     ("test result: ok. 206 passed").
- why wrong / impact: the owner opens the PR from this file ("opened only on the owner's word").
  As it stands the body misstates the central X-route design, the device's dtype coverage
  (`matrix_power`), and the test count, and it omits the five post-review commits' user-visible
  changes (F-1 fixed-point emulation through `cublasGemmEx`; the R-1 batched `det`/`slogdet`
  order fix; the R-5/R-6 report and slice-index fixes; `getri`'s identity now built on the
  device; the R-25/R-26 pinned workspace). None of this is a code defect; it is the
  user-facing description of the branch.
- fix: re-draft against `b5680199`: head/commit count; 206 cells; replace the X-route bullet
  with the two-mode contract (see E2) and say the legacy fallback also serves
  "symbol unavailable"; rewrite the projection sentence as R-28's doc does; move
  `matrix_power` into the complex list; add the five post-review changes to
  Enhancement/Bug Fix as appropriate.
- verify: the final draft's head/commit count and cell count match `git rev-parse --short HEAD`
  and the gate log; `grep -n "matrix_power stays real\|202 cells\|c173480d" pr-draft/PR-1.md`
  returns nothing.

### E6 — The round-1 review records still describe the fix pass as an uncommitted worktree
- file:line: `../LEAD-AGGREGATE.md:4`, `:28-31`, `:38`, `:509`, `:549`, `:568`;
  `../NEXT-FIXTURES.md:3` (`:76-77` already asks for part of this)
- category: standards
- severity: low
- confidence: confirmed (read)
- prior: new (record-status cross-check; NEXT-FIXTURES itself flags the F-1 line)
- evidence: aggregate `:4` "Fix head: `f45a94ee`", `:28-31` "Review head `c173480d`; fix head
  `f45a94ee` (rstsr, not pushed) ... The F-1 fixed-point follow-up is implemented in the working
  tree, uncommitted", `:38` "F-1 | **fixed in the working tree**", `:509` "## Fix pass: R-4..R-33
  (working tree, uncommitted)", `:549` "`rstsr-cuda --lib`: 212 passed", `:568` "**Done in the
  working tree** (not committed)"; `NEXT-FIXTURES.md:3` "Head: `261209/cuda-linalg-rest` at
  `d079abcf` (ahead 2, not pushed, clean tree)". Actual branch state (checked): HEAD `b5680199`,
  clean tree, 34 ahead of `9d01ef62`, five post-review commits — `f45a94ee`, `d079abcf`,
  `0735ccd4`, `c47defa3`, `b5680199`; `cuda_lib` is 214 at HEAD (the two extra lib tests are
  `c47defa3`'s, per d-tests-ratchets' reconciliation), `entry_develop` 263 (record: 257),
  `entry_linalg_cuda` 206.
- why wrong / impact: this is a review-process record, not rstsr code; the round-1 aggregate is the input the round-2 README tells reviewers to
  re-verify, and the fix table's own claim is false in the other direction too (several R-items
  were only partly fixed — R-13/R-14/E1-E4). A reader who trusts `:509` "uncommitted" cannot
  reproduce the recorded gates (212/257 are a pre-commit snapshot) and may re-review the wrong
  tree. NEXT-FIXTURES already records the F-1 line missing from the aggregate; the header and
  the fix-pass section are the same class.
- fix (record only): update the aggregate's status block and fix-pass header to the five
  commits, mark the gate numbers as "at the fix-pass worktree" vs "HEAD per round-2 gates", and
  update `NEXT-FIXTURES.md:3`; or mark the round-1 record "superseded by `round2/README.md`".
  No change to `rstsr`.
- verify: the aggregate's head/commit list matches `git log --oneline 9d01ef62..HEAD`; the gate
  numbers it cites are explicitly labelled by tree.

## Prior findings re-evaluated

Dedup: where another reviewer already proved the same point I say so and do not re-derive it.

| ID | r1 sev | verdict | evidence at HEAD `b5680199` |
|---|---|---|---|
| R-2 | medium | **FIXED_CORRECT** | The facade default forwards the version source weakly and `cuda` is a plain dep: `rstsr/Cargo.toml:38` `default = ["std", ..., "rstsr-cuda?/cuda-version-from-build-system"]`, `:63` `cuda = ["dep:rstsr-cuda"]`; the explicit pins still win and their feature block says so (`:64-70`); the user-facing note is `readme.md:50-54` (the facade readme is a symlink to it); `rstsr-cuda/build.rs:57-120` resolves `CUDARC_CUDA_VERSION` → explicit `cuda-XXXXX` (the 19-row table, highest wins) → docs fallback → nvcc, matching cudarc 0.19.10's own precedence (f-fresh-eyes R-2 confirms the cudarc source; F3 there covers the parser's untested guard, a test gap, not this finding). Lead gates at HEAD: `check_facade_noenv` (plain `--features cuda`, no env) `rc=0`; `check_cuda_12060` `rc=0`; `check_facade_nodefault` `rc=101` is the documented `--no-default-features` behaviour ("choose one of `cuda-XXXXX` or `cuda-version-from-build-system` explicitly", `readme.md:53-54`, `rstsr/Cargo.toml:60-62`) and is listed as expected in `lead/lead-notes.md`. |
| R-10 | medium | **FIXED_INCOMPLETE** (build/link half fixed; docs/contract half open) | Fixed: the six 13.4 declarations are behind `#[cfg(all(feature = "dynamic-linking", cusolver_x_symbols))]` (`x_symbol.rs:170`, tests `:313`), and below 13.4 under `dynamic-linking` `resolve` returns `Err(())` (`:320-321`) so no undefined reference can be emitted; the feature comment states the mode's contract (`Cargo.toml:92-96`); lead gate `check_cuda_dyn13040` `rc=0`. Not fixed: the contract is recorded only in module/feature docs and the ADR restates the old "build-time version as the ceiling under `dynamic-linking`" metaphor (E2); `doc.md:18` restates it as a table row ("the build version is only a ceiling, so a binary built for 13.4 can still run on 13.3 and take the legacy arm"), already reported as A4. a-driver-tier's A4 owns the fix-induced default-mode short-circuit (their R-10 prior also reads FIXED_INCOMPLETE, "the replacement contract is not [fixed]"), which is consistent with this verdict; I do not re-report A4. No ≤13.3 `dynamic-linking` build was made (none installed); that half is static (the extern block is the only reference). |
| R-13 | low | **FIXED_INCOMPLETE** | The sites round 1 named are true at HEAD: the parity skill §9 list now says "`getrf`, `geqrf` and `gesvd` are translated" and keeps the gap set at `eig`/`schur`/`lstsq` (`driver-translation-parity:391-396`); the cuda-linalg skill's wave table lists the general-class routines and the `sytrf`/`sysv` fallback arms (`cuda-linalg:188-203`); ADR §2 has the `x`-prefix + ten-files rule (`adr-0013:58-61`); ADR §5 has the route gate and `x_symbol` mechanics (`:164-169`); ADR §6 has the 206/23 general-class paragraph (`:188-194`); the tests README's 206/23 and hooks are correct. But the same corpus still carries pre-fix statements the fix pass's "brought to the settled surface" claim covers: the info-rule and four-entries paragraphs (**E1**), the missing route order and the wrong X-resolution sentence (**E2**), the retired `potrf` route (**E3**), and the path-test/testing-rule/CI-header enumerations (**E4**). Verdict is incomplete, not open: every site round 1 cited is fixed. |
| R-14 | low | **FIXED_INCOMPLETE** | Fixed: `lib.rs:53` lists `matrix_power` under the entries with `f32/f64/c32/c64` (the real-only table claim is gone); `linalg/layout.rs:10-12` states the write-back rule correctly ("only a negative `info`" for `sytrf`/`hetrf`); `reduce_ops.rs:535-545` and `:360-366` describe the complex `var`/`std` and dtype-generic `sum`; the `solve_general` doc now says "raises (or fills NaN under the default policy)" (`doc.md:304-306`). Not fixed, same class: `func_impl/matrix_power.rs:15-21` "A singular base with `n < 0` **errors** (`InvalidValue` from the `GETRF` factorization behind `inv`) ... That error leaves an in-place input **unspecified**" — at HEAD the `getrf` path reports under the default policy (`Ok` + NaN-filled slot + poison record; `linalg/info.rs:71-98`) and only raises under `linalg_check_info`; `linalg/doc.md:307-309` "refuses a negative power of a singular slice" (same falsehood, in public module docs); `func_impl/det.rs:12-13` and `func_impl/slogdet.rs:13-14` "A singular slice fails with the factorization's `info`, as on the CPU" (the device returns `Ok` + NaN + record by default; the CPU returns `Err`); `doc.md`'s det-family sentence at `:276-278` uses "fails" for the rule class but the same paragraph explains the default policy, so I do not count it. B2's R-14 row is the same list from the entry side — I agree and do not re-derive the CPU/device comparison; f-fresh-eyes' R-14 "FIXED_CORRECT" is overstated (it checked the capability claims, not the failure-policy prose). User-facing impact: the modules are `pub` and `doc.md` is `#![doc = include_str!(...)]`, so these are rustdoc claims; the PR draft repeats the `matrix_power` one (E5). |
| R-17 | low | **FIXED_CORRECT** | `solve/sytrf.rs:200-207` "the CPU thunk's `-4` is a host check here" + "Fortran argument 4" (LAPACK `?sytrf(UPLO,N,A,LDA,...)`); `solve/orgqr.rs:198-205` "LAPACK's argument 5 is a host check here (the CPU thunk reports `-6`; the message follows the routine)"; `solve/sysv.rs:88-91` "the seam's pivots are the legacy pair's i32: narrowed from the generic entry's 64-bit signed pivots (negative for a 2x2 block)"; `qr/xgeqrf.rs:8-11` now acknowledges the typed twins instead of claiming they do not exist. (`xgeqrf.rs`'s replacement wording is a plan reference — see R-18/E2; `xpotrf.rs` has the same false claim, E3.) |
| R-18 | low | **STILL_OPEN** | Commit messages still carry plan ids: subjects `7882e62c rstsr-cuda: land qr (C7)`, `796ee409 ... (C8)`, `d585ea40 ... (C9)`; bodies `5c5d56bb` "Part one of the C2 groundwork", "... go away with its C3", and `41b58f31` "which C0 had to drop", "The `gesdd` row the plan expected". Tracked code is clean of `D19`/`C3`/`C5`/`C6`/`C9` (`git grep` over `rstsr-cuda/src`, `tests`, `rstsr-agents`), but the fix commit `0735ccd4` inserted a new campaign reference in tracked code: `qr/xgeqrf.rs:9` "but the plan's order prefers the generic entry" (`git log -S "the plan's order"` → `0735ccd4`). The fix table only claims "stale plan IDs (`D19`, `C3`) removed from `xgetrf`/kernels", which is true but narrower than the finding; commit messages were not touched (they were uncommitted at fix time, and the skill's "never amend automatically" makes a rewrite an owner decision, which is possible here because all 34 branch commits are unpushed). |
| R-19 | low | **FIXED_CORRECT** | `python -c`-style check by grep: the facade has **0** `cfg(feature = "col_major")` and **0** `cfg(feature = "row_major")` sites, so the "col_major is mutually exclusive" concern is void for facade code; `dlpack` was added to the facade clippy feature list (`.github/workflows/clippy.yml:39`) and the workflow records the decision for the remaining forwarding features and the `--all-features` duplicate-`CUDA_VERSION` reason (`:29-35`). Lead `ci_clippy_*` steps all `rc=0`. Residual, new and not counted: the `rstsr-cuda` clippy line (`:40`) names `alloc_trace,cutensor,docs,faer,launch_trace` but not `dynamic-linking`, so the `linked` module and the `dynamic-linking` `resolve` arms are the only cfg branches no clippy/build gate compiles; one word would cover them (no CI job uses the feature, and the lead's `check_cuda_dyn13040` is a `cargo check`, not clippy). |
| R-28 | low | **FIXED_CORRECT** | `rstsr-core/src/storage/conversion.rs:3-9`: "the trait's `R: DataAPI<Data = Self::Raw>` already forces the buffer type, and the projection keeps the impl spelled against the trait rather than one concrete device's buffer" — the removed claim that a non-host storage could not implement it is gone (`ce022957` set the projection form, `0735ccd4` corrected the rationale). The PR draft repeats the removed rationale (E5); the code/docs are fine. |

## New findings

| ID | severity | category | confidence | prior | summary |
|---|---|---|---|---|---|
| E1 | low | docs | confirmed | R-13 residual | the cuda-linalg skill still says the info rule "needs a rule; add it with that routine" and names "the four entries with a report"; HEAD has `InfoRule` (two rules, `getrf` uses both) and 15 `func_impl` files (plus `slogdet`'s nd body) calling `with_slice_index` |
| E2 | low | spec | confirmed | R-13 + R-10 docs half | ADR-0013 §5 has the gate/x_symbol mechanics but not the owner's three-tier R7 route order (only `PLAN.md:322-327` and `xgeqrf.rs`'s "the plan's order" have it), and its "build-time version as the ceiling under `dynamic-linking`" sentence is the wrong contract for that mode (also `doc.md:18`, A4) |
| E3 | low | docs | confirmed | R-17 (same class, different file) + R-13 residual | `xpotrf.rs:12-18` claims "there is no typed `cusolverDn<t>potrf` twin to prefer" — cudarc declares it and `e69235ee` says the typed route was retired by choice; the parity skill's R1 example still uses the deleted `potrf.rs` |
| E4 | low | docs | confirmed (counts: lead gate) | R-13 residual | the `gesdd` path-test rows say "general-class gap notice" while the `syev` rows and `svd`'s name refusal say the device library lacks it; `testing.md:103-109` omits `entry_row_cuda`/`tests_issues`; `tier3-cuda.yml:7` says "180 tests" vs 214 at HEAD (confirms LEAD-4); the parity §7 heading says "eigensolvers" while the section now covers `svd`'s refusal |
| E5 | low | docs | confirmed | new (post-review commits not in the draft) | `pr-draft/PR-1.md` is at `c173480d`/29 commits/202 cells; misdescribes the X-route (run-time resolution of cudarc-declared entries, legacy fallback "only where no X exists"), `matrix_power` ("stays real"), and the `DeviceChangeAPI` projection rationale (repeats R-28's removed reason) |
| E6 | low | standards | confirmed | new (record-status cross-check) | the round-1 aggregate still presents the fix pass as an uncommitted worktree at `f45a94ee` (212/257 gates, `:4`, `:28-31`, `:38`, `:509`, `:549`, `:568`) and `NEXT-FIXTURES.md:3` at `d079abcf`; HEAD is `b5680199` with five commits (214/263/206 gates) |

## Checked, no finding

- **Deduped with other reviewers (verified, not re-reported):** `cusolver_wrap/doc.md:18` and the
  default-mode probe policy — A4, whose evidence I read and agree with (my addition is the ADR
  sentence, E2); `linalg/doc.md:61,191,203-204` `getri` upload — B2, confirmed at HEAD
  (`driver_impl/cusolver/solve/getri.rs:31-35`, `fn identity` uses `eye_f`, and `h2d_full` is no
  longer imported there); `matmul/drivers/mod.rs:391` stale `EmulatedFixedPoint` candidate row
  (main's chain was `[cublas, tiled, naive]`, `d079abcf` changed it to `[cublas, cublasEx]` and
  updated the prose `:398-402`, `doc.md:228/:405` and the test `:577`, but not the doc table) —
  F2; the overbroad "the call blocks the host" in `cusolver_wrap/doc.md:62-64` vs
  `driver_impl/cusolver/svd/xgesvd.rs:19-21` — LEAD-3/U1; `gesv`'s hoisted `ldb` check —
  LEAD-1 (B1); the vacuous `NAME_ONLY` ratchet — LEAD-2 (D1).
- **Counts and inventories:** 23 `rt::linalg` entries in 22 `func_impl` files (`norm.rs` covers
  `vector_norm` + `matrix_norm`); the 17 new entries in 16 files of the R1 scope ruling
  (`PLAN.md:10-20`, `:174-200`); `ENTRY_UNIMPLEMENTED` 15, `UNIMPLEMENTED` 20, `DEVICE_ONLY` 4,
  `EXPRESSED_ELSEWHERE` 2 — all match the trees and the skill/ADR descriptions; ADR §6's "206
  tests over the twenty-three entries" matches the lead gate (`entry_linalg_cuda` 206) and the
  tests README; the "ten `x`-prefixed files" of ADR §2 matches (`solve/{xgetrf,xgetrs,xhetrf,
  xhetrs,xpotrf,xsytrf,xsytrs}`, `qr/xgeqrf`, `svd/xgesvd`, `eigh/xsyevd`).
- **Build/version docs:** `rstsr-cuda/build.rs:1-15,57-124` env → explicit feature (highest) →
  docs fallback → nvcc, with the direct-cudarc-feature caveat and the `cublas_math_mode`
  (12.9)/`cublas_fixedpoint_math` (13.0)/`cusolver_x_symbols` (13.4)/cutensor gates — matches
  the feature comments (`Cargo.toml:48-97`) and the readme note (`readme.md:50-54`); the
  workspace pins `rstsr-cuda` with `default-features = false` (`Cargo.toml:64`), which is what
  makes the weak facade default the only default (R-2). The `docs` feature pins `cuda-12060` so
  docs.rs does not call nvcc (`Cargo.toml:48-49`).
- **Commit conventions:** all 34 commits carry both `Co-authored-by` trailers (34 × "DeepSeek
  Harness", 34 × "deepseek-flash"); every subject names the main affected crate
  (`rstsr-cuda:`, `rstsr-blas-traits:`, `rstsr-core:`, `rstsr-agents (docs):`) or is `fix:`
  (`f45a94ee`, allowed by `git-commit-coauthor` when many crates are affected), and no
  branch-added line references `rstsr-improve-trajectory`, `local-notes/`, `local-runs/`,
  `claude-tmp/`, `archived/` or an absolute path (`git diff 9d01ef62...HEAD | grep '^+'` is
  clean). The pre-existing `rstsr-improve-trajectory` references in the corpus (CONTEXT.md,
  ADR-0013's References, `code-style-general-guide.md`, `testing.md`, the cuda-linalg and
  lapacke skills) predate the branch and are out of scope for this review.
- **Info policy docs (crate):** `linalg/info.rs:71-98`, `linalg/doc.md:226-251`,
  `lib.rs:116-126` (the failure-policy paragraph) match the code: `InfoRule`
  (`AnyNonzero`/`NegativeOnly`), NaN-fill + poison record by default, raise under
  `linalg_check_info`, per-stream slot, `with_slice_index` thread-local with a drop guard,
  `poisoned_f`/`poisoned` as the only sync. Only the skill's summary is stale (E1).
- **`lib.rs:68-71` "the matrix functions" absent:** the sentence is scoped by "beyond the
  twenty-three entries above", and `matrix_power` is above, so it reads correctly; the skill's
  "matrix functions other than `matrix_power`" (`cuda-linalg SKILL.md` §9) is clearer but this is
  not a finding. Same for ADR §6's earlier-wave sentence at `:185-187`, which is in the
  pre-general-class paragraph.
- **`cusolver_wrap/x_symbol.rs` `or_missing` message:** under `dynamic-linking` below 13.4 it
  says "this cuSOLVER library does not export ... (CUDA 13.4 or newer is required)" where the
  cause is the build pin, not the library; wording only, the code path is unreachable with a
  ≥13.4 build and the mode's contract is documented — not counted.
- **Other docs verified true at HEAD:** `crates-device/rstsr-cuda/tests/README.md` (four entries,
  206 tests, `--test-threads=1`, hooks, "no `tests_driver_impl`/`tests_linalg_func` target");
  `rstsr-agents/rules/testing.md:63-68` (the `--test-threads=1` rule) and `:79-83` (CUDA
  conformance under T3); `rstsr-agents/skills/{cargo-inst,test-device}/SKILL.md`'s
  `--test-threads=1` wording; `lapacke-translation/SKILL.md`'s new `operand_slice` rule against
  `rstsr-native-impl/src/cpu_serial/transpose.rs:20-36` (`(rows-1)*lda + cols`);
  `matmul/doc.md`'s fixed-point passages (CUBLAS_EX serves the 13.0 compute type, cuBLASLt
  declines, no reference fallback); `cusolver_wrap/doc.md:51-61` (the two-mode X resolution and
  the direct-link cfg; the pinned/word-aligned half of the `XWorkspace` sentence at `:62-64` is
  correct, its blocking half is LEAD-3's);
  `driver_impl/cusolver/solve/xgetrs.rs`/`xsytrs.rs`'s "no workspace" notes; the `DEVICE_ONLY`
  rows and the `expanded` paths in `test_path_parity.rs`'s `UNIMPLEMENTED`/`DEVICE_ONLY` lists.
- **Verified not a finding:** the skill's "`Xgesvd`'s host workspace makes its call block the
  host" (`cuda-linalg SKILL.md:296`) is only an instance of the LEAD-3/U1 claim, and it renders
  the `svd` entry as blocking while `lib.rs:118-120` says only the eigensolvers block — I did not
  count this separately because LEAD-3 owns the sentence and U1 owns the unverified premise.
- **Unbuilt combinations (static only, stated for honesty):** `dynamic-linking` with a <13.4
  pin; the `cuda-12060` device test suite under a 13.4 machine (f-fresh-eyes F3 covers the
  parser-test gap; A4 covers the probe policy). No cargo run by me.

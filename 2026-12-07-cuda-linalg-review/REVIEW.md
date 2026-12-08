# Review — CUDA linalg waves 1 + eigh, and the rstsr-agents record

Subject: `rstsr` `261203/cuda-linalg-w1` (39 commits, merge-base `678f4fdf`, HEAD
`9be5c755`) and `rstsr-agents` `261207/cuda-linalg-tier` (`dd9d2ad`, on `0b1fc32`).
Pack-root-relative paths: `rstsr/…`, `rstsr-agents/…`, `rstsr-improve-trajectory/…`.
This is the second pass: every point of the first pass was re-checked from scratch
against the tree, and the ones that did not survive are listed in
[Appendix A](#appendix-a--corrections-versus-the-first-pass).

## How to read this

Two axes, reported separately as the `code-review` skill requires. No cross-axis
ranking: a spec gap does not excuse a standards defect and vice versa.

- **Standards** (`P…` rows): does the code follow this repo's documented coding
  standards, and does it avoid the usual design smells?
- **Spec / record** (`R…` rows): does the tree match the documents that claim to
  describe it (ADR-0013, the two skills, `DECISIONS.md`, `PLAN.md`)?

**Confidence** is about the *point as a whole* — that the finding is real and that
the action beside it is the right one:

| `Conf.` | means | what it implies for you |
| --- | --- | --- |
| **H** | the fact is verified directly in the tree or by running it, and the fix is unambiguous | nothing needed from you; the action column is the fix |
| **M** | the fact is verified, but whether/how it should change is a judgement call | I recommend an option, you decide |
| **L** | I cannot settle it from the tree or from runs (a record/product decision, or a risk I cannot measure here) | **decision left to you** — see [§4](#4-decisions-resolved) |

Severity is my own: `high` blocks the PR, `med` will bite a user or a future agent,
`low` is a text/record nit.

## 1. Standards (`P` rows)

| # | Point (evidence) | Conf. | Sev. | Action / decision |
| --- | --- | --- | --- | --- |
| P01 | `sygvd` names the wrong Fortran arguments: the leading-dimension check reports `-5`/`-7` and messages "Fortran argument 7"/"9", but the CPU thunk writes `-6` (lda, `rstsr/rstsr-blas-traits/driver_impl/lapack/eigh/sygvd.rs:63`) and `-8` (ldb, `:67`). The doc at `rstsr/crates-device/rstsr-cuda/src/linalg/lapack_eigh/sygvd.rs:193-194` repeats `-5`/`-7` **and** says the value is "written to `info`", which this tier no longer does. `syevd`'s `-5` is correct; only `sygvd` is wrong. | H | med | Fix to `-6`/`-8` and "Fortran argument 6"/"8"; drop "(written to `info`, as the thunk writes it)" from both docs. |
| P02 | The same docstring tail — "(written to `info`, as the thunk writes it)" — is stale in `syevd.rs:170-173` as well: the `_work` tier returns `Result` and raises `InvalidLayout` (`syevd.rs:200-204`, `sygvd.rs:228-233`) instead of writing the slot. | H | low | Same fix as P01. |
| P03 | The CPU builders gained a 7-line `//` block "Deferred improvement, recorded not done: … view trick … wants parity evidence on every BLAS device first" (`rstsr-blas-traits/src/lapack_eigh/syevd.rs:65-72`, `sygvd.rs:77-84`), added by this branch. Placement is sanctioned (EIGH D5 rev.2: "recorded in the CPU source as a deferred improvement only"), but 7 lines breaks the ≤4-line non-docstring rule. | H | low | Trim to ≤4 lines (keep the pointer to the ADR row). I recommend trimming rather than moving: D5 rev.2 chose the source site. |
| P04 | `poisoned()` is `poisoned_f(device).ok().flatten()` (`rstsr/crates-device/rstsr-cuda/src/linalg/poison.rs:126-128`): a failed slot read is reported as "no failure". The crate's own doc calls the read error path silent (`doc.md:147`), and W1 D62 ruled only that the *infallible form* should exist — not that it should swallow. | H | med | Change to `poisoned_f(..).rstsr_unwrap()` (the house `func` = `func_f(..).rstsr_unwrap()` convention) and name it for linalg. If the swallow is deliberate, D62 must say so. |
| P05 | A stream whose poison slot failed to allocate gets `None` cached for the process lifetime (`src/stream.rs:108-111`) and `InfoSlot::report` then returns `Ok(())` with neither NaN fill nor record (`src/linalg/info.rs:65-77`). ADR-0013 §4 says "The NaN fill is a guarantee". | H | med | Either harden (fill without the record, and/or retry the allocation) or amend the ADR to "a guarantee when the slot exists". I'd harden; the fallback path is cheap. |
| P06 | `poisoned_f` does read-then-async-clear (`d2h_full` then `memset_zero`, `src/linalg/poison.rs:112-124`) on the per-ordinal stream that all host threads share. A marker written by another thread's kernel between the copy and the clear is lost; a marker after the clear is kept. | L | low | I do not know the threading contract (one host thread per ordinal? many?), so I cannot say whether this is reachable. **Decision left to you:** document as single-consumer, or make the clear conditional on what was read. |
| P07 | `eigvalsh` calls the builder with `eigvals_only(true)` (`func_impl/eigvalsh.rs`), and the builder reports on `a` **and** `w` (`ref_impl_blas.rs` → `syevd.rs:294-295`), so each slice costs 2 launches even though `a` is scratch. ADR-0013 §4 and SK-CUDA §5 say "`eigvalsh` the eigenvalues". | H | low | Either report only `w` under `jobz='N'`, or amend the two documents. I'd amend the documents: EIGH D6 decided "every output"; gating adds a special case for no benefit (the extra launch is a memset-width kernel). |
| P08 | `doc.md:172-173` and `poison.rs`'s `with_slice_index` doc say the guard is used by `cholesky`/`cho_factor` ("the builders add it to the slice index they pass the poison kernel"); `eigh.rs:60,128` and `eigvalsh.rs:58,125` use it too, and the builders do not add anything — the entry sets the thread-local and `info.rs` reads `slice_index()`. | H | low | Fix both sentences. |
| P09 | `rstsr/src/prelude.rs:59-61` puts the **functions** `overwritable_convert{,_with_order}` inside the globbed `pub mod rstsr_structs`, contrary to `prelude-conventions` §2 (functions go to the non-globbed `rstsr_funcs`). This was explicitly accepted by the owner (W1 D62: "(1) `overwritable_convert*` stay in `rstsr_structs` … accepted"), but `prelude-conventions` §5 (the deviations list) does not record it. | H | low | Add the accepted deviation to `prelude-conventions` §5 — that is what §5 is for. No code change. |
| P10 | `entry_linalg_cuda` (plus `tests/linalg_func/func_{f64,c64}/…` symlinks) does not follow ADR-0012's naming rule (`entry_<order>_<device>.rs`, `tests_driver_impl.rs` / `tests_linalg_func.rs`); `rules/testing.md` and ADR-0012 were not amended. | H | low | Either rename to `entry_<order>_cuda`-style or add the CUDA exception to ADR-0012. Decision: D08. |
| P11 | Three row-13 items from W1 D56/D62 are still open in `rstsr-agents`: `rules/testing.md:137-138` "CUDA (future)"; `skills/test-device/SKILL.md:86-87` "A non-BLAS device (e.g. CUDA) skips the conformance bodies"; `skills/lapacke-translation/SKILL.md:32` lists `util/{util_tensor,util_layout,util_eig}.rs` as the home of `overwritable_convert`/`get_output_order` (they are `rstsr-core` re-exports now). | H | med | Fix all three before the next agent reads them. |
| P12 | `.github/workflows/tier3-cuda.yml` has no `alloc_trace` job (O12), so `--features alloc_trace` code is compiled by no CI; its comment still says "--lib … 68 tests" while `--lib` now runs 178. | H | med | Add the job (and update the comment). O12 is open in the record — decision: D07. |
| P13 | `cargo fmt --all -- --check` is **red** on the branch and clean on `main`: two shared `func_{f64,c64}/mod.rs` re-export orders (`…:8`), introduced by `5cb15941`. CI runs fmt on every PR. | H | **high** | `cargo fmt --all`, commit. |
| P14 | `src/kernels/transpose.rs:19` says "(measured at the copy roof for both directions; see the trajectory's P8)" — a probe id and a repo reference in published code. | H | low | Drop the parenthetical. |
| P15 | The tree does not satisfy SK-PAR R1/R2/R3: no `driver_impl/cusolver/…`, no `linalg/trait_def.rs`, no seam trait; the `_work`+driver tiers live inside the builder files (`linalg/lapack_eigh/{syevd,sygvd}.rs`); `potrf` has no `_work` at all; the routine call has no "Call LAPACK function and adjust info" comment and the allocate/transpose comments are merged (`sygvd.rs:192-252`). SK-PAR's status note admits the first half. | H | **high** (structural) | This is the decision at the centre of the review: retrofit now, or record the tree as the wave-2 exception to R1/R2 and finish the retrofit with the next routine. Decision: D01. |
| P16 | `func_impl/` is not "the CPU crate's path and name" (SK-CUDA §1/§2): the CPU side is `rstsr_linalg_traits/src/blas_impl/`. W1 D49 ordered `func_impl/`, so the tree is right and the skill is stale. | H | low | Fix SK-CUDA §1/§2 to name `func_impl/` (or state the rename). |
| P17 | rstsr-core doc policy on the moved items: `output_order.rs`'s `get_output_order` doctest has no `doc_draft` twin (W1 D62 dropped it as "a device internal"), `tensor_mutable.rs:172-173`'s `TensorMutable1/2` aliases carry no doc summary, and `rstsr-core/tests/tracking/doc_coverage.csv` has no row for either new manipulation file. | L | low | **Decision left to you:** does D62's "device internal" exemption cover all three? If yes, record it in `api-doc-conventions`; if not, add the twin/doc/rows. I lean "record the exemption" — these are order-*selecting* helpers — but the policy's scope is yours to set. |
| P18 | Stale comments: `kernels/transpose.rs:99-102` ("the warp index takes the fast axis of each side…") now sits above pointer-taking lines; `cublas_wrap/error.rs:1` says "and availability", which the module does not provide; `tests/entry_develop/test_linalg_builders.rs:1-5` describes a file of "POTRF/TRSM only"; `syevd.rs:318-320`'s test comment says "the builder's own `testify_ld` would refuse it earlier" — true for `potrf`, false for `syevd` (its `internal_run` goes straight to the `_work` tier). | H | low | Fix the four sentences. |
| P19 | Trailer spelling: 31 commits say `Deepseek Harness`, 8 say the canonical `DeepSeek Harness` (`git-commit-coauthor` fixes the spelling; the registry email is the same). | H | low | Nothing to rewrite (history), but the next commits must use the canonical form. |
| P20 | Commit bodies cite `P3`, `P8`, `D7`, "wave 1" (trajectory-only ids). The house rule forbids decision/probe ids in *code*; commits are not code and the trajectory resolves the ids. | M | trivial | I would not change them. Decision: D09. |
| P21 | Duplicated logic / smells: `blas_impl_eigvalsh_generalized_f` repeats `blas_impl_eigh_generalized_f`'s 2-D→n-D + broadcast preamble (`rstsr-linalg-traits/src/blas_impl/eigvalsh.rs`); the subset refusal is pasted in both `ref_impl_blas.rs` twins; `relayout2d` takes nine positional arguments (`kernels/transpose.rs:63-73`, called with two `[buf, offset, strides]` clumps); `Packed<T>`'s `unsafe impl Send` (`linalg/layout.rs:33-35`) has no caller that sends it; `nan_words` keys the complex kind off the CNAME string. | H | trivial | Optional clean-ups; none blocks. I'd do the `relayout2d` clump (a `Side { buf, offset, strides }`) only if the bridge grows a third caller. |
| P22 | `InfoSlot`, `PoisonSlot`, `Packed`, `CublasHandle` are `pub` while their members are `pub(crate)` — a deliberately closed surface would be `pub(crate)` on the type. | H | trivial | Leave; the closure is not a real leak. |
| P23 | Module docs (10–21 lines) restate `linalg/doc.md` paragraphs — the poison policy appears in `syevd.rs`, `sygvd.rs`, `potrf.rs`, `info.rs`, `poison.rs`, and again in `doc.md`. | M | trivial | Acceptable as the doc that rustdoc users actually see; if the crate doc is the single source, keep the module docs to two lines. Decision: D09. |
| P24 | `rstsr-cuda/tests/README.md:7,14,71` says the two real `mod.rs` "list the six shared-body modules"; `func_c64/mod.rs` lists seven (it also has `generalized_eigh`). | H | trivial | Say "six in `f64`, the c64 set plus the shared `generalized_eigh`". |
| P25 | Version pins disagree: `src/lib.rs:124-129` tells the reader `CUDARC_CUDA_VERSION=12060`, `tests/README.md:144-147` uses `13020`. | H | low | Pick one pin (or say "the workspace pin") in both places. |
| P26 | The two `_work`-tier unit tests are `#[cfg(test)] mod tests` inside `syevd.rs`/`sygvd.rs`, while SK-CUDA §7 places linalg tests in `tests/entry_develop/test_linalg_builders.rs`. The `_work` fns are `pub(crate)`, so an integration test cannot reach them. | H | low | Either record the exception in SK-CUDA §7 or expose the tier under `#[cfg(test)]` and keep the test where the skill says. I'd amend the skill (the unit test is the right level for a `pub(crate)` seam). |
| P27 | Reviewed, no defect: `check_factor_triangle`'s `rt::allclose` has no shape assert (`rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/cho_factor.rs:72-84`) — every call site passes same-shape views of the same buffer, so a shape mismatch would be a caller bug caught by the reference impl's own asserts. `traits_def.rs`'s two new `subset_by_*` doc lines are correct. The `alloc_trace` `leak_ptr` +1 without −1 on the creation path (`creation.rs:64`, `buffer.rs:162`) is the counter's convention, not a leak. | H | — | None. |

## 2. Spec / record (`R` rows)

| # | Point (evidence) | Conf. | Sev. | Action / decision |
| --- | --- | --- | --- | --- |
| R01 | ADR-0013 §1: "`rstsr-cuda` depends on `rstsr-core` and `rstsr-linalg-traits` only", and W1 O3's closing line says the `rstsr-cuda → rstsr-blas-traits` edge "stays against D33". The tree has the edge (`rstsr/crates-device/rstsr-cuda/Cargo.toml:17-20`, comment "scalar marker `BlasFloat`"), added by `17b43e68` for `CudaBlasFloat: … + BlasFloat` (`dtype.rs:232`). | H | med | Either remove the edge (re-export the marker through `rstsr-linalg-traits`) or amend §1 and record why O3 was reversed. Decision: D03. |
| R02 | ADR-0013 §2 "No argument structs, derivation enums or separate driver tier" versus the tree's `_work`+driver tiers in the eigensolver twins (EIGH D5 rev.2, owner: "Implement the lapacke-like layer. Explicit code-level parity of CUDA to CPU BLAS"), and versus SK-PAR R1/R2 which *require* `driver_impl/`, `linalg/trait_def.rs` and seam traits. Three documents, three shapes. | H | **high** | Pick one shape and make the other two documents point at it. Decision: D01. |
| R03 | ADR-0013 §2's completion criterion — "`internal_run()` different in the driver line only" — is false in the tree: `potrf` differs in the workspace query, the workspace buffer, the `InfoSlot` and the report (`potrf.rs:147-208` vs the CPU builder), `syevd`/`sygvd` differ in the dropped `ptr`/`testify_ld` lines, the `InfoSlot` creation and two `report` calls. | H | med | Replace the criterion with the substitution-table test SK-PAR §2 actually uses (normalized diff + declared rows), or make the trees match it. |
| R04 | ADR-0013 §2's substitution table is not closed: rows exist for the driver signature, the scalar bound and the FFI, but not for tensor operands (`&mut TensorMutable`), the pack bridge/`Packed`, the workspace query entry, the per-output `InfoSlot::report`, the `_work`/driver tier split, or the output aliases (`SyevdOutput`). SK-PAR §5 is the closed version (rows T/F/J/R/D/S/P/P′/N/I′/I/K/A/Q/W/H/M/X/U/L, declared optional). | H | med | Replace §2's table with SK-PAR §5 and delete the duplicate. |
| R05 | ADR-0013 §4 is headed "Failure reporting — the one divergence"; since the eigensolvers there is a second one — the driver-name refusals (`"ev"`/`"gv"`/`"evj"`/`"gvj"` accepted by the CPU, refused by CUDA; SK-PAR §8 documents the class, and `test_linalg_entries.rs` tests it). | H | low | Amend the heading and add the refusal class. |
| R06 | ADR-0013 §4 and SK-CUDA §5 ("reads the `info` array back once per call") are wrong for the two-output case: the default is one kernel launch per output and the check-info path reads one slot, but `eigh` has two reports (`syevd.rs:294-295`, `sygvd.rs:359-361`), and `lib.rs:118-119` / `doc.md:134` already say "per output". SK-CUDA §5 contradicts itself two bullets later ("**One report per output**"). | H | low | Say "once per output (two for `eigh`)" in both, and fix the SK-CUDA self-contradiction. |
| R07 | ADR-0013 §4 "The NaN fill is a guarantee" versus P05's no-slot path. | H | med | Amend to match the code, or harden the code (D05). |
| R08 | ADR-0013 §6: "green at 47/47 `entry_linalg_cuda` and 228/228 OpenBLAS `entry_develop` at rstsr `9be5c755`". `rstsr-openblas` has no `entry_develop` target; 228/228 is the CUDA `entry_develop` count (47/47 is `entry_linalg_cuda`). The OpenBLAS suite is `tests_linalg_func` (405) + `tests_driver_impl` (132) on this branch. | H | low | Rewrite the sentence with the real targets/counts. |
| R09 | ADR-0013 §3: "a device-only route that the CPU bridge does not take is better than parity, not parity" — ambiguous (SK-CUDA:191 has the readable version: "a device-only route would have been better than parity, which is not this rule"). | L | trivial | **Decision left to you:** I cannot tell whether the sentence is a typo or an intended contrast. SK-CUDA:191 is readable; I would copy its phrasing here. |
| R10 | SK-CUDA has a garbled duplicated sentence at `:280-281` ("The CUDA implements, every test file a symlink as in the BLAS crates." twice). | H | trivial | Delete one. |
| R11 | SK-CUDA's §1 tree omits `linalg/lapack_eigh/`, `linalg/layout.rs`, `linalg/util.rs`, `kernels/transpose.rs`; §8's step list has no step for a `_work`/driver tier or the pack bridge; §9's deviation list does not mention the R1/R2 gap; the skill never mentions `driver-translation-parity` even though both were installed the same day. An agent following only SK-CUDA reproduces exactly the tree SK-PAR calls non-conformant. | H | med | Add the missing tree rows and one step ("if the CPU routine has a row-major bridge arm, twin it into a `_work` tier — see `driver-translation-parity`"), plus a §9 bullet for the current gap. |
| R12 | SK-PAR §7: `potrf` "still carries the full two-branch `_work` … Do not special-case it" (P11). EIGH D5 rev.2: "`potrf` … no `_work` tier, no layout branch … their CUDA twins are unchanged". Both are owner-sanctioned; they conflict. (The two statements are about different paths — D5's reverted bridge was the *builder-level* pack, P11's is the *thunk-level* row-major arm — but neither document says so.) | H | med | Keep SK-PAR (later) and add the "builder never packs `potrf`" qualification to it and to EIGH D5; or keep D5 and amend §7. Decision: D02. |
| R13 | EIGH D8 still promises tests of "the Jacobi drivers `"evj"`/`"gvj"`", which D3 removed; the `"ev"`/`"gv"` refusal it also lists **is** tested (`crates-device/rstsr-cuda/tests/entry_develop/test_linalg_entries.rs:649-660`). The first pass called the missing Jacobi cell a gap; that was wrong (Appendix A/X02). | H | trivial | Strike the Jacobi clause from D8. |
| R14 | The shared n-D generalized `eigvalsh` test (`e9c22d20`) will fail on `rstsr-kml` if it is ever wired: KML's `linalg_spec_impl/eigvalsh.rs:123-124` still asserts 2-D for the generalized call, and KML's `tests/README.md` records no such divergence. Only `cargo check` was run there, so it is latent. | H | med | Record the divergence in the KML README (and/or skip the test through the device `TestCfg` until KML is extended). Decision: D04. |
| R15 | `e9c22d20` (n-D generalized `eigvalsh`) is authorized only by one sentence of EIGH PLAN R6 ("you can try fix the generalized eigvalsh on its 2-D -> n-D dimensionality"); there is no EIGH D-number for it. It changes every BLAS device (new `blas_impl_eigvalsh_generalized_f`, `eigvalsh_f` now goes through it) and changes the `itype` error kind from `InvalidLayout` to `InvalidValue` for all devices. | H | med | Add a D-number (a revision of D7 or its own) saying the change is cross-device and why the error kind moved. |
| R16 | W1 D24 recorded the query path as `rt::cuda::linalg::poisoned`; the code exposes `rt::cuda::poisoned[_f]`, and D62 says "not settled". | H | low | Either settle the name/path in a decision, or accept the shorter path and amend D24. Decision: D06. |
| R17 | SK-PAR R1/R2 were installed (`dd9d2ad`) while the tree does not satisfy them and no retrofit is scheduled; the skill's own status note says so. That is honest, but it means the rule and the code disagree at HEAD, and the next translation will copy the code. | H | med | Decide whether the retrofit blocks this PR or lands with the next routine. Decision: D01. |

## 3. What survived unchanged from the first pass

The first pass's *shape* of conclusion survives: the code is careful and the runs
are green; the defects are (a) two text errors in error paths, (b) several places
where a published sentence about the failure policy is stronger or older than the
code, and (c) a record (`rstsr-agents`, `DECISIONS.md`) that describes a different
tree shape than the one that landed. The worst per axis:

- **Standards, worst:** P13 (fmt red — CI blocker) and P15 (R1/R2 structural gap;
  P15 closed by the retrofit, §3a).
- **Spec, worst:** R02 (three documents, three shapes; closed by `6685ef2`) and
  R01 (an edge both the ADR and a closed decision forbid; accepted, §4 D03).

Positives I re-verified as correct: the entry/ref-impl/builder twins' `run()` bodies
are identical to the CPU's in all four routines; the ref impls and entries differ
only where the substitution rows say; every cuBLAS handle use goes through
`with_math_mode` (O11 holds; `trsm` has no math mode at all); the workspace is
queried per call with the triangle flag and `.max(1)`, never cached; zero sizes
return before the library; the poison kernel records the first failure only
(`atomicExch`); `alloc_trace` counts `new_f`/`clone_f`/`Drop`; cuSOLVER handles are
per stream and lock-free (documented thread-safe); all CUDA linalg tests pass
locally; the OpenBLAS conformance suites pass; all 39 commits carry trailers and
conform to the subject convention.

## 3a. Closed by the retrofit (2026-12-07)

The tree was changed after this review, before the resolutions below. The rows
this closed:

- **P15 / R02 / R17 / D01 / D02** — the tree now satisfies SK-PAR R1/R2 (`rstsr`
  `961dd914`: translations under `src/driver_impl/{cublas,cusolver}/`, builders
  keep the struct and the seam trait) and the record describes it (`rstsr-agents`
  `6685ef2`). The retrofit's cost is measured in `BENCH.md`.
- **P01** — the moved `sygvd` translation reports "Fortran argument 6"/"8" for
  `lda`/`ldb`, the CPU thunk's `-6`/`-8`; HEAD's text said 7/9.

## 4. Decisions (resolved)

Rows marked **M**/*decision* and **L**. Each one was a real fork; the owner
decided them on 2026-12-07. The fork text stays for the record, with the
resolution below it.

- **D01 — the tier shape (R02, R17, P15).** Three candidates: (a) retrofit the tree
  to SK-PAR R1/R2 before this PR (`driver_impl/cusolver/…`, `trait_def.rs`, seam
  traits, `_work` for `potrf`); (b) amend ADR-0013 and SK-PAR to sanction the
  wave-1/wave-2 shape ("tiers in the builder file until a second device needs
  them") and schedule the retrofit; (c) retrofit only the parts that pay off (the
  pack bridge `_work` for `potrf`) and drop the seam-trait/`trait_def.rs` half.
  My read: the seam traits have one implementor and no generic consumer, so (b) with
  (c)'s `potrf` `_work` is the cheapest honest state; I cannot defend (a) on
  engineering grounds, only on "the rule says so".
  **Resolved: (a) with the `potrf` `_work` of (c).** The tree was retrofitted
  before the PR — translations under `src/driver_impl/{cublas,cusolver}/`, the
  builders keep the struct and the seam trait, `potrf` gained `potrf_work` (the
  `-4` check and the pack bridge). The seam traits stay (the builder names no
  library atom), but the driver *list* is dropped — no
  `CusolverLinalgDriverAPI`, no `linalg/trait_def.rs`: the one implementor is the
  bound. Landed as `961dd914` and `6685ef2`, with
  `tests/entry_develop/test_path_parity.rs` as the ratchet; the cost check says
  (a) is free (`BENCH.md`).
- **D02 — `potrf`'s `_work` (R12).** Keep SK-PAR §7 (write the tier) or keep EIGH
  D5 rev.2 (no tier). Whichever loses must gain a note saying why.
  **Resolved: SK-PAR §7 wins** — the tier exists (`potrf_work`); EIGH D5's "no
  `_work` tier, no layout branch" gained the superseding note (trajectory
  `f5fef45a`). The builder never enters the row-major arm (it passes `ColMajor`);
  `BENCH.md` records that with the cost check.
- **D03 — the `rstsr-blas-traits` edge (R01).** Remove it (the marker can be
  re-exported from `rstsr-linalg-traits`, which already depends on it) or accept it
  and amend §1/O3. Functionally it is harmless (a pure marker); the defect is that a
  recorded constraint was reversed by a commit.
  **Resolved: leave it in.** Keep the `rstsr-cuda → rstsr-blas-traits` edge (the
  marker) and amend ADR-0013 §1 and W1 O3 to record it as accepted, not
  forbidden. No code change.
- **D04 — KML and the n-D generalized test (R14).** Record the divergence, skip the
  test per device, or extend KML in this PR.
  **Resolved: do not extend KML now.** Record the divergence (KML's
  `linalg_spec_impl/eigvalsh.rs` still asserts 2-D) and skip the shared n-D
  generalized test per device; KML catches up separately.
- **D05 — the "guarantee" words (R07, P05, P06).** Either harden the no-slot and
  racing paths, or weaken ADR §4 to describe what the code does. The policy is
  user-visible API documentation; I would not leave the two disagreeing.
  **Resolved: weaken.** ADR-0013 §4's "guarantee" wording is replaced by what the
  code does — a failed factorization is silent unless the poison record is read
  or `linalg_check_info` is set, and the no-slot and racing paths are described
  as they are. The code does not change.
- **D06 — `poisoned`'s name, path and error handling (R16, P04).** `rt::cuda::poisoned`
  vs `rt::cuda::linalg::poisoned` vs `linalg_poisoned`; `Option`-swallow vs
  `rstsr_unwrap`.
  **Resolved: `rt::cuda::linalg::poisoned`.** The accessors move from
  `rt::cuda::poisoned[_f]` into the linalg module. P04 (a failed slot read read
  as "no failure") remains open; the move is the natural place to fix it.
- **D07 — O12/CI (`alloc_trace`, P12).** Land the job in this PR or keep it open with
  a date.
  **Resolved: in this PR.** The `alloc_trace` CI job lands with this branch:
  `--features alloc_trace --lib` and the `test_linalg` subset of `entry_develop`.
- **D08 — ADR-0012 naming (`entry_linalg_cuda`, P10).** Amend the ADR (one sentence)
  or rename the target and the symlink set.
  **Resolved: amend ADR-0012.** One sentence: `entry_linalg_cuda` (and the
  `tests/linalg_func` symlink set) is a cross-device conformance entry, outside
  the `entry_<order>_<device>.rs` rule; no rename.
- **D09 — house style in commit bodies and module docs (P20, P23).** Leave as-is or
  tighten the rules.
  **Resolved: tighten the rules.** `rstsr-agents/rules/code-style-general-guide.md:7`
  already forbids temporary decision ids in code; the tightening names what is
  forbidden — decision, plan, probe and wave numbers, and trajectory references —
  in code comments first, then in commit bodies and module docs (P20, P23). The
  tree still has instances: `src/dtype.rs:59,69` ("a later wave"),
  `src/kernels/transpose.rs:19` ("see the trajectory's P8"). The rule edit and
  the sweep are the follow-up.

### Resolved after D01–D09 (owner, 2026-12-08)

The four remaining rows were put to the owner with a recommendation each, and
all four recommendations were accepted: **P06** — many host threads share an
ordinal; keep the policy, document the read-and-clear contract; **P17** — the
device-internal exemption stands, but `TensorMutable1/2` get summaries and the
CSV gets its row; **R09** — adopt SK-CUDA's sentence; **P04** — `rstsr_unwrap`.
The fixes are in §5.

## 5. Fixes landed (2026-12-08)

Working tree of `rstsr` (branch `261203/cuda-linalg-w1`, on `961dd914`) and
`rstsr-agents` (`261207/cuda-linalg-tier`, on `6685ef2`); **uncommitted** — the
owner's word to commit is separate.

| id | what landed | where |
| --- | --- | --- |
| P01 | closed by the retrofit: the `-5`/`-7` doc it cited no longer exists | — |
| P02 | the row-major doc/test say the builder reaches the tier's check for a row-major operand | `driver_impl/cusolver/eigh/syevd.rs` |
| P03 | the 7-line deferred comments trimmed to 4, pointer to the SK-PAR row kept | `rstsr-blas-traits/src/lapack_eigh/{syevd,sygvd}.rs` |
| P04 | `poisoned` is `poisoned_f(..).rstsr_unwrap()` | `linalg/poison.rs` |
| P05/R07 | the no-slot path is stated and "guarantee" is gone (D05 = weaken) | ADR-0013 §4, SK-CUDA §5, `linalg/doc.md` |
| P06 | read-and-clear is one kernel launch plus one D2H (no `memset`); the slot is shared by the host threads and the first query wins | `kernels/poison.rs`, `linalg/poison.rs`, `linalg/doc.md`, SK-CUDA §5 |
| P07/R06 | "once per output (two for `eigh`)"; `eigvalsh` reports on its scratch `a` and `w`; SK-CUDA's self-contradiction removed | ADR-0013 §4, SK-CUDA §5, `linalg/doc.md` |
| P08 | the `with_slice_index` docs name the four reporting entries | `linalg/poison.rs`, `linalg/doc.md` |
| P09 | the accepted `rstsr_structs` deviation recorded as §5 item 8 | `prelude-conventions` |
| P10 | ADR-0012 rule 1 names `entry_linalg_<device>.rs` (D08) | ADR-0012 |
| P11 | CUDA's row is real; `test-device` names the shared linalg body; `lapacke-translation` says the helpers moved to core | `rules/testing.md`, `test-device`, `lapacke-translation` |
| P12 | the `alloc-trace` job exists and the header says 180 tests (D07) | `.github/workflows/tier3-cuda.yml` |
| P13 | `cargo fmt --all -- --check` clean (the two shared `mod.rs`) | `func_{f64,c64}/mod.rs` |
| P14/P18 | the four stale comments and the trajectory/probe references dropped | `kernels/transpose.rs`, `cublas_wrap/error.rs`, `test_linalg_builders.rs`, `syevd.rs`, `dtype.rs` |
| P16 | SK-CUDA and ADR-0013 §2 name `func_impl/<entry>.rs` as the entry twin's path (the CPU's `blas_impl/<entry>.rs`) | SK-CUDA §1/§2, ADR-0013 §2 |
| P17 | `TensorMutable1/2` summaries, the CSV row, the §1.3 exemption (P17 = keep the exemption, document it) | `tensor_mutable.rs`, `doc_coverage.csv`, `api-doc-conventions` §1.3 |
| P19/P20/P23 | the canonical trailer is used from here; the house rule now covers commit bodies and module docs (D09) | `rules/code-style-general-guide.md`, SK-CUDA §2 |
| P24/P25 | the module list and the `12060` pin fixed in both places | `tests/README.md` |
| P26 | SK-CUDA §7 records the `_work` unit-test exception | SK-CUDA §7 |
| R03 | the criterion points at the normalized diff and SK-PAR §5 (already in `6685ef2`) | ADR-0013 §2 |
| R04 | ADR-0013 §2's table replaced by the SK-PAR §5 pointer; only "no `LapackDriverAPI` bound" and `blas_int` → `usize` stay named | ADR-0013 §2 |
| R05 | the heading is "the divergences that remain"; the driver-name refusal class is declared there | ADR-0013 §4 |
| R08 | the real targets and counts: 47/47 `entry_linalg_cuda`; OpenBLAS `tests_linalg_func` 405 and `tests_driver_impl` 132; CUDA `entry_develop` 230 | ADR-0013 §6 |
| R09 | SK-CUDA's readable sentence adopted | ADR-0013 §3 |
| R10 | the duplicated sentence deleted | SK-CUDA §7 |
| R11 | tree rows for `lapack_eigh/`, `layout.rs`, `util.rs`, `kernels/transpose.rs`; §8 gains the pack-bridge step; §9's gap bullet is unnecessary (the gap is closed) | SK-CUDA §1/§8 |
| R12 | "the builder never packs `potrf`: it passes `ColMajor`" | SK-PAR §7 |
| R13 | the Jacobi clause struck from D8 | EIGH D8 |
| R14 | the KML divergence recorded (D04) | `rstsr-kml/tests/README.md`, `GENERALIZED_ND_EIGVALSH` |
| R15 | EIGH D17: the change is cross-device and the error kind follows the CPU's `InvalidValue` | EIGH DECISIONS |
| R16 | D06: `rt::cuda::linalg::poisoned[_f]` | `rstsr-cuda/src/prelude.rs`, `rstsr/src/prelude.rs`, entry tests |
| D03 | the `rstsr-blas-traits` edge is accepted (marker only) | ADR-0013 §1, W1 D65 |

Gates run on this tree (hardware, RTX 5070): `cargo fmt --all -- --check`
clean; `--lib` 180, also under `--features alloc_trace`; `entry_linalg_cuda`
47/47; `entry_develop` 230/230 and `--features alloc_trace` `test_linalg`
31/31; `test_path_parity` 2/2; clippy `--all-targets --all-features -D
warnings`; `cargo check --features docs`; `cargo doc -D warnings` for
`rstsr-cuda`; facade `cargo test -p rstsr --features "cuda backtrace
row_major" --no-default-features --lib` 2/2; OpenBLAS `test_eigvalsh` 5/5
(the n-D generalized cell included); `cargo check --tests` for
kml/blis/mkl/aocl/openblas.

Two caveats, both environmental: the hardware suites must run
`--test-threads=1` (SK-CUDA §7, `tests/README.md`) — in parallel, two poison
tests can lose their record to another test's query, the documented
single-consumer behavior, and the pre-existing race at HEAD; and `rstsr-kml`'s
runtime could not be linked here (missing `BlasGetNumThreads` symbols), so its
suite was compile-checked only. Separately, `cargo doc -p rstsr-core -D
warnings` fails on three pre-existing `format/mod.rs` links — outside this
review's diff and untouched.

## Appendix A — corrections versus the first pass

| # | First pass said | Re-check | Verdict |
| --- | --- | --- | --- |
| X01 | S4: "EIGH D5 keeps a claim its own later probe withdrew — the `potrf` bridge broke every row-major cell, P11 withdrawn." | D5's reverted bridge was the **builder-level** pack (`potrf` overwrites one triangle, a whole-matrix relayout corrupts it); P11 probes the **thunk-level** `RowMajor` arm, which works. The two statements are compatible and neither is withdrawn. | **withdrawn**; replaced by R12 (the real conflict is with SK-PAR §7). |
| X02 | S23: "no test pins the `evj`/`gvj` driver names" (as a gap). | D3 removed the Jacobi drivers; D8's sentence is stale. The `"ev"`/`"gv"` refusal *is* tested. | **withdrawn**; kept only as the D8 text nit (R13). |
| X03 | "None of the three moved items carries the row/column-major notice." | `get_output_order`/`flip_trans` are order-*selecting* helpers used by `prelude_dev`; the policy targets user-facing functions whose behavior differs by order. | **sub-claim withdrawn**; the doc-twin/coverage parts stand as P17. |
| X04 | "SK-PAR's description is ~1,050 chars." | 869. | corrected number. |
| X05 | "`doc_coverage.csv` rows are missing for the two new files." | The file's granularity is module-level and these are internal helpers. | downgraded to a question inside P17. |
| X06 | "The `sygvd` doc says `-5`/`-7` and the messages say 7/9." | Correct; but `syevd`'s `-5` is the *right* value — only `sygvd` is wrong, and both docs add the stale "(written to `info`)". | refined (P01/P02). |
| X07 | "ADR §4's 'one divergence' misses the driver-name refusal." | Correct, and the class is already documented in SK-PAR §8 — so the ADR is stale, not the code. | refined (R05). |
| X08 | "The twin `internal_run` differs only in the driver line (per ADR §2)." | False for `potrf` too (query, workspace, `InfoSlot`, report). | strengthened (R03). |
| X09 | "The 7-line deferred-improvement comments are a rule violation." | The branch added them, and D5 rev.2 chose the source as the site; the violation is the length, not the placement. | refined (P03). |
| X10 | "CUDA `tests/README.md` pins `13020` while `lib.rs` pins `12060`." | Confirmed (the re-check's first grep missed the file; an explicit grep found `tests/README.md:144-147`). | confirmed (P25). |
| X11 | "`e9c22d20` is authorized only by a PLAN sentence." | Confirmed; it also changes the `itype` error kind for every device, which no record mentions. | strengthened (R15). |

## Appendix B — gate, this round

Measured in this environment (RTX-class device, CUDA 12.6 pin, one session):

| gate | command | result |
| --- | --- | --- |
| fmt | `cargo fmt --all -- --check` | **red** (2 files; `main` clean) |
| clippy | `cargo clippy -p rstsr-cuda --all-targets --all-features -- -D warnings` | clean |
| CUDA lib | `cargo test -p rstsr-cuda --lib` | 178 passed |
| CUDA linalg conformance | `cargo test -p rstsr-cuda --test entry_linalg_cuda -- --test-threads=1` | 47 passed |
| CUDA entries | `cargo test -p rstsr-cuda --test entry_develop -- --test-threads=1` | 228 passed |
| alloc_trace | `cargo test -p rstsr-cuda --features alloc_trace --lib` | 178 passed (same set; the feature adds counters, not tests) |
| alloc_trace (entries) | `cargo test -p rstsr-cuda --features alloc_trace --test entry_develop test_linalg -- --test-threads=1` | 31 passed |
| OpenBLAS linalg | `RSTSR_DEV=1 cargo test -p rstsr-openblas --features "openmp linalg" --test tests_linalg_func -- --test-threads=1` | 405 passed |
| OpenBLAS drivers | `… --test tests_driver_impl` | 132 passed |
| CPU linalg traits | `cargo test -p rstsr-linalg-traits --test "*" --features faer` | 70 passed |

The OpenBLAS link failure of the first pass (`rust-lld: unable to find -lopenblas`)
is environmental: `LD_LIBRARY_PATH=/scratch/Software/OpenBLAS-0.3.28/lib`, plus a
`touch` of `crates-device/rstsr-openblas/build.rs` when the build script's probe is
cached from a differently-configured shell.

## Appendix C — method

- Both axes re-derived from the tree, not from the first pass's notes: every row
  was re-opened at the file:line it cites. Where the first pass's claim could not
  be reproduced, it moved to Appendix A.
- The decision record was re-read in full: `rstsr-agents/adr/adr-0013-cuda-linalg-tier.md`,
  the two skills, `2026-12-03-cuda-linalg/DECISIONS.md` (D1–D64, O1–O4),
  `2026-12-06-cuda-eigh/DECISIONS.md` (D1–D16), `PLAN.md`, `PROBES.md` (P8–P11).
- Every run above was executed on this tree, not quoted from the first pass.

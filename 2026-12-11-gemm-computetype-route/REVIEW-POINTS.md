# Review points — the compute-policy implementation

Reviewed change: `rstsr` commit `47586112` ("rstsr-cuda (feat): replace type-level GEMM compute modes
by a runtime policy") on branch `261213/gemm-compute-policy`, against fixed point `03c3af30` (the
merge-base with `origin/main`). 44 files, +7235 / -1864, one commit.

Method: main-session review (no subagents), two axes as the `code-review` skill defines them —
**Standards** (does the code follow the repo's documented conventions) and **Spec** (does it
implement `DECISIONS.md` D1–D15). Standards sources: `rstsr/AGENTS.md`, `rstsr-agents/rules/*`, the
skills `cuda-linalg-translation`, `driver-translation-parity`, `test-device`,
`api-doc-conventions`. Nothing in `rstsr` was edited by the review itself; two doc fixes found while
preparing the commit are already inside `47586112` (ADR-0016 §3's doubled sentence, and
`matmul/tensor.rs:18`'s claim that every per-call entry has an `_f` twin).

The points below were re-read against the tree after the first pass; **none was retracted**. Three of
them (R7, R8, R9) are wording problems rather than defects, and are labelled so.

## Points

| ID | Axis | Location | Finding | Priority | Severity | Fix-confidence | Re-review |
|---|---|---|---|---|---|---|---|
| R1 | Standards | `src/matmul/doc.md:217-220` | "They cannot emulate, so `Emulated` and `Performant` are served by the cuBLAS drivers only" — `candidates()` gives `Performant` the full chain incl. tiled/naive | P2 | Medium | High | confirmed |
| R2 | Standards | `src/lib.rs:153-158`; `src/matmul/doc.md:212-213`, `:734-735`, `:749-753`; `src/cublas_wrap/doc.md:28-33` | The docs still say the **build's** cuBLAS bindings decide whether the classic entries take a math mode / emulation; since `symbols.rs` the default build probes the **loaded** library | P2 | Medium | High | confirmed |
| R3 | Standards + Spec (D8) | `src/matmul/drivers/mod.rs:835-851` (and `walk_rules` `:775`, `:789`) | Trace lines are printed only after `walk_rules` returns; a hard driver error (`?`) drops the attempts, so `trace_matmul` prints nothing on a workspace OOM or a failed `verify_compute` | P2 | Medium | Medium | confirmed |
| R4 | Standards | `src/matmul/drivers/naive.rs:157-158` | `run`'s doc line is attached to the new `resolve`; `run` (`:167`) has no doc | P3 | Low | High | confirmed |
| R5 | Standards | `src/matmul/drivers/mod.rs:1347-1348` | `chain_bounds` carries a doubled doc comment with a stray `///` mid-line | P3 | Low | High | confirmed |
| R6 | Standards | `build.rs:11`, `:24`, `:36`; `src/cublas_wrap/doc.md:29` | `cublas_bf16x9_emulation` is emitted and documented as a gate, but no `#[cfg(cublas_bf16x9_emulation)]` exists anywhere | P3 | Low | High | confirmed |
| R7 | Standards | `src/cublas_wrap/handle.rs:49-53` vs `drivers/cublas.rs:793`, `:852`, `drivers/cublas_ex.rs:323`, `:390` | `raw_handle`'s second doc sentence ("a caller must hold the guard around every use") is contradicted by its own first sentence and by all four call sites, which probe the version unlocked | P3 | Low (wording; benign at run time) | High | confirmed |
| R8 | Standards | `src/cublas_wrap/symbols.rs:505-540` | `*_values_match_the_headers` assert the constants against the literals defined 20 lines above; the names and docstrings claim header verification | P3 | Low (values verified correct by hand) | Medium | confirmed |
| R9 | Standards | `src/matmul/doc.md:482-485` | The tolerance sentence omits that the matrix test holds half outputs to `2e-2` for `Effective`/`Pedantic` as well (it names the half case only for `Performant`) | P3 | Low (wording) | High | confirmed |
| R10 | Standards | `src/cublas_wrap/doc.md:9-19` | The API map still lists only handle / math / scalar / flags / error; the new `symbols` module is missing | P3 | Low | High | confirmed |
| R11 | Spec (D2) | `drivers/mod.rs:346-364` (`compute_16f` / `compute_bf16`, `plan`) | D2 says `Acc16F` covers "`f16`/`bf16` outputs"; the implementation declines `bf16` ("bf16 has no 16-bit accumulation"), and `doc.md` documents the narrower rule | P3 | Low | High | confirmed (deliberate, documented) |
| R12 | Spec (D4) | `drivers/mod.rs:305-343`; `cublas_lt.rs:354-374`; `cublas_ex.rs:219-243`; `cublas.rs:334-415` | D4 prescribes "emulated compute type + strategy `PERFORMANT`" for `Performant`; when the loaded library exports no strategy entry the code asks for plain arithmetic instead | P3 | Low | Medium | confirmed (defensible reading) |

Priority: P1 = fix before the next release, P2 = fix soon, P3 = nice to have. Nothing here is P1: no
correctness bug, no build break, no API break was found. Severity: impact if left as is.
Fix-confidence: how sure the proposed fix is right and complete.

## Evidence per point

**R1.** `candidates()` (`drivers/mod.rs:525-542`) returns `[CublasLt, CublasEx, Cublas]` only for
`ComputePolicy::Emulated`; every other policy, `Performant` included, gets the chain its triple
allows (`ACCELERATED` for `f32`/`f64`, which contains tiled and naive). The module's own doc table
(`:513-524`) and the page's later table (`doc.md:740`) both state the correct rule, so `:220`
contradicts the code and the rest of the same file. The unit test `candidates_performant`
(`:1176-1187`) pins the full chain.

**R2.** `symbols.rs:295-313`: in the default build (`cudarc` with `fallback-dynamic-loading`, whose
`build.rs` turns that into `cfg(feature = "dynamic-loading")` and so exposes `is_culib_present` /
`culib`) the lookup resolves against the **loaded** `libcublas` / `libcublasLt`; only
`rstsr-cuda`'s own `dynamic-linking` feature (`symbols.rs:315-322`, `linked::address`, gated by
`cublas_math_mode` / `cublas_fixedpoint_math`) makes the build pin the gate. No driver matches on
those cfgs. So "with the 12.6 bindings the classic entries take no math mode" (`lib.rs:155`) and
"every policy but `Effective` without the CUDA 12.9 bindings" (`doc.md:213`) are false for the
default build. `cublas_wrap/doc.md:31-33` additionally says `with_math_mode` "ignores its mode
argument" without `cublas_math_mode`; it now answers `CUBLAS_STATUS_NOT_SUPPORTED`
(`math.rs:262`). The tests gate on the cfg (`cfg!(cublas_math_mode)`, `cfg!(cublas_fixedpoint_math)`),
which is conservative, not wrong.

**R3.** `dispatch` calls `walk_rules(..)?` and only then loops `trace_attempt` over the attempts.
Inside `walk_rules` a driver error propagates through `attempt(route, plan)?`, so the `Vec<Attempt>`
is dropped untraced. The paths that reach it: `classic_workspace` / `acquire_gemm_workspace` OOM
under `WorkspaceOom::Fail`, and `verify_readback` failure after the product was enqueued
(`cublas.rs:717-739`, `cublas_lt.rs:1008-1011`) — the case the trace exists for. Fix options:
trace inside `walk_rules` as each attempt completes, or flush the attempts on the error path.

**R4 / R5.** Read verbatim at the cited lines; both are leftovers of the insertion.

**R6.** `grep -rn cublas_bf16x9_emulation` over the crate returns only `build.rs:11/24/36` and
`cublas_wrap/doc.md:29`. The `linked` module gates the BF16x9-relevant declarations on
`cublas_math_mode` (strategy entries, 12.9) and `cublas_fixedpoint_math` (mantissa and emulation
descriptors, 13.0); the BF16x9 math mode itself is a raw constant, so no symbol needs this cfg.

**R7.** `with_gemm_call`'s doc says `f` gets the handle unlocked; `cublas_version(blas.raw_handle())`
runs there before `with_compute_scope` takes the lock, and `resolve` calls it with no lock at all.
`cublasGetVersion_v2` reads no handle state and the result is cached after the first success, so
there is no run-time hazard — the second doc sentence is simply overbroad.

**R8.** `assert_eq!(CUBLAS_COMPUTE_16F, 64)` next to `pub(crate) const CUBLAS_COMPUTE_16F: u32 = 64;`
cannot detect a wrong value. Every constant was checked by hand against the installed headers
(`/usr/local/cuda/include/cublas_api.h`, `cublasLt.h`, `library_types.h`): compute types
64/65/68/69/70/71/74/75/77/78/79, math modes 0/1/2/3/4/8, strategies 0/1/2, mantissa control 0/1,
`CUBLAS_GEMM_DEFAULT = -1`, Lt attributes 3/4/38, emulation-desc attributes 0/2/3/5, algo cap 22 —
all correct, as are the probed symbol names and the two version thresholds (120900 / 130000). A
cross-check against `cudarc`'s enums would have to be cfg-gated per value (the bindings lack the
13.0 variants under older pins), so rewording the names is the cheaper fix.

**R9.** `expected_tolerance` (`tests/entry_develop/test_matmul_policy.rs:1146-1172`) returns `2e-2`
for `F16`/`BF16` under `Effective` and `Pedantic`; the doc sentence gives `1e-5` (`1e-13` for `f64`)
with no half exception, while it does name one for `Performant`.

**R10.** The table enumerates the module's items; `pub(crate) mod symbols` (`cublas_wrap/mod.rs:8`)
is now a sixth of them.

**R11.** `plan()` (`drivers/mod.rs:448`) admits `Acc16F` for `TripleKind::F16` only and
`compute_bf16` refuses it; `doc.md:462` and `:474` and `compute_mode.rs:101-110` document that.
D2's parenthetical ("`f16`/`bf16` outputs only") is the wider claim, so either the decision record
or the code has to move; the vendor has no 16-bit accumulation for `bf16`, so amending the record
is the right direction.

**R12.** `compute_32f` / `compute_64f` fall back to the plain compute type when
`has_emulation_strategy()` (and, for 64F, `has_fixedpoint_mantissa_control()`) is false; the Lt and
Ex `controls()` do the same. D4's rationale ("set explicitly so an environment variable cannot
override a per-device policy") argues for the fallback: asking for the emulated compute type with
the library's `DEFAULT` strategy would leave the decision to the environment. Amending D4's table
row is the cheaper resolution.

## Verified clean

- Raw-`u32` ABI prototypes and probed symbol names against the installed headers (see R8).
- Lock order readback → `lt_state` → workspace slot → cuBLAS handle, with no inversion
  (`stream.rs`, `cublas_lt.rs:834-841`, `cublas.rs:798-804`, `math.rs:286-310`).
- Call-scoped workspace: attached only when bytes > 0, reset with `cublasSetStream_v2` on every exit
  path including `apply_scope`'s early returns, `(NULL, 0)` never attached, release resets before
  the free (`math.rs:92-104`, `stream.rs:148-227`).
- The mantissa readback pointer is cleared from the cached emulation descriptor after every launch,
  including the declined-status path (`cublas_lt.rs:984-999`).
- `resolve_*` launches nothing and allocates no workspace (`drivers/mod.rs:926-972`); the unit test
  `resolution_reports_workspace_without_allocating` pins it under `alloc_trace`.
- Exhaustion message contents against D9; `same_device` with non-`Copy` flags; per-call entries and
  their `_f` twins; the deletion list of D11; the flag migration of D12; D13's "no per-op entries";
  D14's five test classes including the two-sided accuracy band; D15's ADR + book symlink + this
  directory's README + the `doc.md` configuration section.

## Fix status (2026-12-14)

All twelve points are fixed in `rstsr` on top of `47586112`, committed as `8d507b6b`
("rstsr-cuda (fix): report attempts as they complete; align docs and tests with the probed
library").

| ID | fix |
|---|---|
| R1 | `matmul/doc.md`: the sentence now says `Effective`, `Pedantic`, `Reduced(..)` and `Performant` can use the tiled/naive kernels and that only `Emulated` is limited to the cuBLAS drivers; the policy table's `Performant` cell reads "as the layout fallbacks (and the only route for half and mixed storage)" |
| R2 | `lib.rs`, `matmul/doc.md` (driver table, policy table, capability paragraph) and `cublas_wrap/doc.md` now say the default build probes the loaded library and the pin gates only under `dynamic-linking`; `with_math_mode`'s missing-entry answer is documented as `CUBLAS_STATUS_NOT_SUPPORTED`. The **tests** were part of the same defect — see below |
| R3 | `walk_rules` takes an `on_attempt` callback and reports each attempt as it completes; `dispatch` passes the trace formatter, `resolve_layouts` a no-op. New GPU-free regression test `a_hard_error_keeps_the_earlier_attempts_reported` (the failing route itself has no verdict, only the propagated error) |
| R4 | `naive.rs`: `run`'s doc line is back on `run`, `resolve` keeps its own |
| R5 | `mod.rs`: the doubled doc comment on `chain_bounds` is one line |
| R6 | `build.rs`: `cublas_bf16x9_emulation` (the cfg, its helper and its test) is gone; the module doc says the remaining cfgs gate only the `dynamic-linking` declarations and the tests |
| R7 | `handle.rs`: `raw_handle`'s doc says a version probe needs no guard, every other use does |
| R8 | `symbols.rs`: both test docstrings say the values are pinned, not cross-checked against the bindings' enums |
| R9 | `matmul/doc.md`: the tolerance sentence gives `2e-2` for the half outputs under `Effective`/`Pedantic` too |
| R10 | `cublas_wrap/doc.md`: the API map has a `symbols` row |
| R11 | recorded in `DECISIONS-ADDENDUM.md`, no code change |
| R12 | recorded in `DECISIONS-ADDENDUM.md`, no code change |

### R2 on the test side (found while validating)

The tests gated their expectations on the build's cfg (`cfg!(cublas_math_mode)`,
`cfg!(cublas_fixedpoint_math)`) while the drivers follow the loaded library, so under
`CUDARC_CUDA_VERSION=12060` — the pin the crate documentation itself prints for
`entry_develop::test_matmul_policy` — four hardware tests failed on `47586112` before any review
fix: `policies_32f`, `policies_64f`, `policies_complex` and `fixed_mantissa_count_is_applied`
asserted a refusal that the loaded 13.8 library does not give ("the matmul should have failed").
Verified by stashing the fixes and re-running on the committed tree.

They now ask the resolution instead: `classic_math_mode_served()` / `fixedpoint_served()` (and
`classic_fixedpoint_served()` in `test_matmul_capabilities.rs`) resolve a small `f32`/`f64` product
under the policy in question and read `is_ran()`. The same substitution was applied to the
conservative skips in `test_matmul_workspace.rs` and `test_matmul_capabilities.rs`, which under an
old pin silently dropped phases the library can serve.

### Validation after the fixes

`cargo fmt --all --check`; `cargo clippy -p rstsr-cuda --all-targets -- -D warnings`;
`cargo test -p rstsr-cuda --lib` (250, one more than before: the R3 regression test);
`cargo test -p rstsr-cuda --doc` (17); `entry_develop` 280 passed under both
`CUDARC_CUDA_VERSION=12060` and `13000` (276 + 4 failures before the test fix);
`entry_row_cuda` 249 passed.

### Post-PR CI round one (2026-12-14)

Four CI jobs failed on the PR's first run — `host-tests (12060)`, `host-tests (13000)`,
`alloc-trace`, all on the same three `--lib` tests: `emulated_64f_needs_sm80_and_13_0`,
`emulated_64f_sets_the_emulated_compute_type`, `emulation_controls_follow_the_policy`. The CI
runners have no CUDA toolkit at all, so the symbols probes find no emulation entries and every
Emulated plan refuses before the synthetic version argument the tests pass can matter. This is the
R2 class again, one tier up: the review converted the `entry_develop` hardware tests but these
`--lib` controls tests assert the Run case unconditionally, and locally the loaded 13.8 library
hides it (the pin env var only changes the build, not the probe).

Fixed on `de347849` by branching on the probed capability, the pattern the lt test's first arm
already used: with a capable library assert the exact controls, without one assert the refusal.
Verified locally by forcing both environments — the normal one, and the CI one via
`LD_PRELOAD` shim that fails every cublas `dlopen` plus `CUDA_VISIBLE_DEVICES=""` (250 passed in
each; the only other hidden-library failure, `batch_attributes_read_back`, guards on a visible
device and never reaches the library on CI).

The PR's second CI run then went fully green: all 16 checks, including both `host-tests` pins and
`alloc-trace`. The PR is left unmerged for the human.

### Audit of `de347849` (2026-12-14)

Checked against D1–D15 and the addendum: test-only (all hunks inside `#[cfg(test)] mod tests`), no
contract change, and each capability predicate is exact for its gate — `emulated()` carries no
precision, `verify_compute` defaults false, the default workspace is `Auto { cap: 512 MiB }` so
the workspace gate is inert, and `at_least(None, _) == false` makes a missing library "not ready".
Asserting the refusal on an incapable library is D13 plus D9, not a workaround: a policy no route
can honour must decline so the vector advances. Nothing was hollowed out — the cc gate, the version
gate and the refusal-on-incapability direction still run on CI, and the positive arm is unchanged
on a capable machine.

Two test-quality nits fixed on `12aba388`: the Ok arms asserted the predicate the gate already
implies (the R8 class, cannot fail), and the lt test had lost the only assertion pinning the
version-refusal wording `13.0` — D9's message contract stays covered at assembly level by
`drivers/mod.rs::configured_rules_that_do_not_fit_name_the_triple_and_output` and
`exhaustion_message_names_every_rule_and_reason`. The restored wording check is live precisely on
an incapable library, i.e. on the CI runner.

The third CI run, on `12aba388`, is green again: all 16 checks. The PR is open and mergeable,
left for the human to merge.

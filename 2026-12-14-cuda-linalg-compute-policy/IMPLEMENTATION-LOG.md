# Implementation Log — CUDA linalg & cuTENSOR compute policies

Branch: `261214/cuda-linalg-compute-policy` (branched from `main` at `3912c647`).
Implementation subagents: `zai-coding-cn/glm-5.3-flash`.
Main session (`lead`, `glm-5.4`): splits steps, writes self-contained step prompts, reviews each diff against `DECISIONS.md` and rules R-a..R-e, runs acceptance checks, and commits on the feature branch.

Baseline (at `3912c647`, `CARGO_TARGET_DIR=debug`):
- `cargo test -p rstsr-cuda --lib`: 250 passed
- `RSTSR_DEV=1 cargo test -p rstsr-cuda --test entry_develop -- --test-threads=1`: 280 passed
- `RSTSR_DEV=1 cargo test -p rstsr-cuda --test entry_linalg_cuda -- --test-threads=1`: 206 passed

## Step Table

| Step | Scope | Subagent | Review Verdict | Commit |
|---|---|---|---|---|
| 1 | `compute_mode.rs` docstrings & `ComputeOpFamily`, shared `cublas_wrap::gate`, `C32` `Reduced(Tf32)` in GEMM, `trsm.rs` wired | `step1-trsm-policy` (glm-5.3-flash) | Approved after lead fixes (caught `OUTPUT_TYPE` hardcoded to `F32` in `trsm.rs` duplicate block; tightened `C32+Fp16` in `classic_gemm_controls`, `test_matmul_policy` C32 TF32 driver loop, tautological test assertion) | `692efe3d` |
| 2 | `cusolver_wrap` handle `Mutex`, compute scope, symbol probes, uniform cuSOLVER gate | `step2-cusolver-wrap` (glm-5.3-flash) | Approved after lead fixes (added `#[cfg(cusolver_emulation_math)]` to `cusolverDnGet/SetMathMode` for CUDA 12.8 `dynamic-linking`; split `ApplyFailure::MissingSymbol` vs `CusolverStatus` in `math.rs`; included status code in `restore` error; strengthened hardware test to actually switch math mode away from default; fixed doc sentence in `gate.rs`) | `27aaee8f` |
| 3a | Wire all cuSOLVER drivers (X + legacy) + `trace_linalg` | `step3a-cusolver-drivers` (glm-5.3-flash) | Approved after lead fixes (diagnosed & fixed `cublasZtrsm_v2` -> `cublasLtZZZMatmul` `movdqa` SIGSEGV on `Complex<f64>` `alpha` via 16-byte `AlignedScale` in `trsm.rs`, bringing `entry_linalg_cuda` to 206/206; cleaned `trsm.rs` `trace_linalg` `rule=` formatting; replaced `workspace_policy` with `verify_compute` in cuSOLVER exhaustion error; guarded `*lwork` conversion on `SUCCESS` in `sytrf`/`orgqr`/`sygvd`) | `0c84a99b` |
| 3b | `xsygvd` route (symbol probe + `RSTSR_CUDA_GATE` + legacy fallback) | `step3b-xsygvd` (glm-5.3-flash) | Approved after lead fixes (removed redundant `use` under wrong cfg in `x_symbol.rs`; made `sygvd_available()` honor `Gate::Generic => true`; upgraded complex `sygvd` parity test to use genuinely complex Hermitian matrices with non-zero imaginary off-diagonals) | `0efed211` |
| 4a | cuTENSOR workspace unification (`workspace_policy`, grow-only slot, cache key, accessors) | `step4a-cutensor-workspace` (glm-5.3-flash) | Approved after lead fix (removed an orphaned docstring in `flags.rs` left above the struct after deleting the const) | `9da6d58d` |
| 4b | cuTENSOR compute-policy unification (`compute_fallback`, remove standalone knobs, `8XINT8` plan-workspace proof) | `step4b-cutensor-policy` (glm-5.3-flash) | Approved after lead fixes (added `flags: &CudaRuntimeFlags` to `cutensor_controls` so `verify_compute == true` and `WorkspacePolicy::None` refuse `Emulated`; moved `CUTENSOR_PLAN_REQUIRED_WORKSPACE > 0` check BEFORE `plan.contract(...)` in `cache::execute` and inside `WorkspaceOom::Shrink` so zero-workspace fallback declines without enqueuing or overwriting `d`) | `26e4014f` |
| 5a | `DeviceCuda::compute_capabilities()` / `_f` built from shared gate helpers | `step5a-capabilities` (glm-5.3-flash) | Approved after lead fixes (restored a doc comment the subagent's insert had orphaned from `syrk_applies` in `matmul/drivers/mod.rs`; cached `cutensor_raw_version()` in a `OnceLock`) | `6d410888` |
| 5b | Hardware policy tests (`trsm`, cuSOLVER, `pinv`/`matrix_power`, `C32` TF32, cuTENSOR, `xsygvd`) | `step5b-policy-tests` (glm-5.3-flash), finished by lead after a harness restart interrupted the subagent | Approved after lead fixes (the subagent's Cholesky reconstruction used the generic `A Bᴴ` product, which indexes the right factor by row, where `L Lᴴ` needs it by column — added a `gram` helper; two `assign_op_pattern` clippy errors). 16 tests; emulated `f64`/`c64` branch exercised for real on this GPU (residuals 1e-16) | `f0627a6c` |
| 5c | Update `linalg/doc.md`, `einsum/doc.md`, `cusolver_wrap/doc.md`, `matmul/doc.md`, `lib.rs` | lead (written directly; `einsum/doc.md` was already rewritten in 4b) | Done: a full compute-policy section in `linalg/doc.md` (families, per-policy table, verify_compute/workspace asymmetry, per-driver-call resolution, engagement caveat, exhaustion, trace, two trsm facts, `compute_capabilities` doctest); stale "trsm ignores math mode" and "sygvd stays legacy" claims replaced in `cublas_wrap`/`cusolver_wrap`/`linalg` docs; `matmul` matrix corrected (c32 Tf32) + `compute_capabilities` section; `lib.rs` row. Found with `RUSTDOCFLAGS=-D warnings` (not a house gate; 21 such errors exist on `main`) that this branch had added 3 private-item links and 3 column-overflow rows — all fixed; no branch-introduced rustdoc error remains | `e1e5ffa4` |
| 5e | Clear the 15 pre-existing rustdoc `-D warnings` errors on `main` (owner-approved follow-up) | lead | Done, fully mechanical: 14 private-item links → plain code spans (two `CutensorWorkspace` comments marked crate-visible), one `[GEQRF_]` → code span; 16 doc-comment lines in 9 files, zero code changes; `RUSTDOCFLAGS=-D warnings cargo doc --no-deps` now 0 errors / 0 link warnings; lib 304, doctests 19, clippy both feature sets clean | `79b5f071` |
| 5d | ADR-0017 + `book/dev/adr/` symlink, ADR-0013 update, `cuda-linalg-translation/SKILL.md` update, full verification | lead (ADR written directly) | Done: ADR-0017 (one vocabulary; arithmetic vs procedure policies; one gate per family, rule-based with the HIP backend as the stated reason; locked cuSOLVER scope; verify_compute/workspace asymmetry; plan-workspace proof; `compute_capabilities()`; engagement caveat; Considered incl. the rejected performance-derived policy and per-routine engagement table); book symlink (book build green, `adr-0017-*.html` generated); ADR-0013 forward note + corrected §5 machine-layer paragraph; skill §6 handle/math-mode paragraphs corrected | `d975c024` |

| 5f | Code-review pass over the 11 commits: a `glm-5.4` reviewer subagent on both axes (standards, spec); the lead re-verified every point against the code and fixed what survived | `reviewer` (glm-5.4), lead re-review and fixes | 17 points fixed (assertions on the three composite-entry failures whose messages were discarded; the misplaced `with_compute_scope` doc; a 5-line comment; the doc and rustdoc claims about `Performant` and `Pedantic` on the handle-mode families; the trace samples; `cusolver_emulation_math` cfg 13.1 -> 13.0, the entries being new in cuSOLVER 13.0 and declared by cudarc from `cuda-13000`; the cuSOLVER version refusals naming the toolkit, 12.0.7 being CUDA 13.1 and 12.2.0 CUDA 13.2; `gemm_capability` mirroring the cuBLAS handle mantissa pointer for a cuBLASLt candidate that wires its readback through the emulation descriptor; `cutensor_raw_version` never short-circuiting its `OnceLock`; `as usize` -> `try_from` in `one_shot`; a stale test name; ADR-0016/0017 and skill declarations). One reviewer point was reverted after this log showed it was the deliberate step-3b decision (`sygvd_available` honoring `Gate::Generic`). Three left for the owner (below) | `2d8c06a4` |

| 5g | Owner decision on D1 (`Performant`): the fallback belongs in the caller's rule vector; `[Performant]` alone failing a linalg driver call is intended | lead (owner-directed) | Done: `linalg/doc.md` gained "The rule vector names the fallback" (with a compiling example) and a "Common issues" block stating the doubt and its resolution; ADR-0017 "Considered" records the rejected native-answer alternative; `cusolver_performant_is_a_procedure` now pins the rescued spelling `[Performant, Effective]` for an f32 cholesky. Gate re-run: 304 / 299 / 206 / 20 doctests, clippy both feature sets, fmt, `--features docs`, `-D warnings` doc build, book build | `b05c7068` |

| 5h | Owner decision on D2 (`Pedantic` on BLAS-3): the exact policy — set `CUBLAS_PEDANTIC_MATH`, decline without `cublasSetMathMode` | lead (owner-directed) | Done: `blas3_controls` routes `Pedantic` through the shared `math_only` helper (which already refuses a missing math-mode entry, as the classic GEMM route does); the gate's unit test pins `Effective` untouched and `Pedantic` carrying the mode or refused by name; `linalg/doc.md` table and paragraph, `cublas_wrap/doc.md`, the `ComputePolicy::Pedantic` rustdoc and ADR-0017 §2 corrected. Gate re-run: 304 / 299 / 206 / 20, clippy both feature sets, fmt, `--features docs`, `-D warnings` doc build, book build | `aaabb7df` |

| 5i | Owner decisions on the last two review items: a pinned `RSTSR_CUDA_GATE` arm must not fall back; the duplicated gate facts get one home | lead (owner-directed) | Done: all three cuSOLVER availability predicates answer the pin before probing (`Generic` now fails by name where the entry is missing, `a_pinned_arm_answers_without_probing` pins both arms); `cc_serves_bf16x9` / `cc_serves_fixedpoint` in `compute_mode` replace the four copies of the compute-capability checks; `rule_label` and `trace_linalg_line` shared by the three rule walks and the matmul trace; one `AlignedScale` in `dtype` re-exported by the matmul drivers, cuTENSOR and `trsm`. Left alone on purpose: the three control flows, the differing exhaustion messages, the two delegations. Gate: 305 / 299 / 206 / 20, clippy both feature sets, fmt, `--features docs`, `-D warnings` doc build, book build | `37f99448` |

| 5j | Owner's follow-up after the PR opened: an exact-match capability list and a hardcoded pin list are both "a future upgrade should pass but breaks as not available" | lead (owner-directed) | Done: `build.rs` resolves any `cuda-XXXXX` pin from the environment (the list stopped at 13.4) and warns on an unreadable spelling instead of silently disabling every cfg; `cc_serves_bf16x9` keeps the vendor's enumeration (10.0 and 10.3, which PyTorch encodes identically) but quotes the vendor's wording, names the extension point, reads as a documentation fact, and is pinned by a unit test next to the fixed-point threshold; ADR-0017 records the extension rule. Audit of the rest: every library-version gate is `at_least`, the other capability gates are thresholds, and the NVRTC arch range is a runtime query | `9e4b967a` (local, not pushed) |

## Step Notes

(Appended after each step completes.)

## Final state (2026-12-14)

Branch `261214/cuda-linalg-compute-policy`, sixteen commits on `3912c647` (one not yet pushed), working tree clean, **nothing pushed**:

`692efe3d` → `27aaee8f` → `0c84a99b` → `0efed211` → `9da6d58d` → `26e4014f` → `6d410888` → `f0627a6c` → `e1e5ffa4` → `d975c024` → `79b5f071` → `2d8c06a4` → `b05c7068` → `aaabb7df` → `37f99448` → `9e4b967a`

Final gate (RTX 5070 Laptop, CC 12.0, CUDA 13.4, cuTENSOR 2.8.1, `CARGO_TARGET_DIR=debug`):
- `cargo test -p rstsr-cuda --lib`: **304 passed** (baseline 250)
- `RSTSR_DEV=1 cargo test -p rstsr-cuda --test entry_develop -- --test-threads=1`: **299 passed** (baseline 280; +3 capabilities, +16 policy, rest gate-unit tests moved/deduped)
- `RSTSR_DEV=1 cargo test -p rstsr-cuda --test entry_linalg_cuda -- --test-threads=1`: **206 passed** (unchanged)
- `cargo test -p rstsr-cuda --features docs --doc`: 19 passed (two new `compute_capabilities` examples run on hardware)
- clippy `-D warnings` under `alloc_trace,launch_trace,faer,cutensor` and under `dynamic-linking`: clean
- `cargo check -p rstsr-cuda --features docs`: clean; `cargo fmt --check`: clean
- `RUSTDOCFLAGS=-D warnings cargo doc`: **clean** (the 21 pre-existing errors were cleared in `79b5f071` after the owner approved the follow-up)
- book `npm run build`: green

Re-verified unchanged after the 5f review fixes (`2d8c06a4`): 304 / 299 / 206 / 19, clippy both feature sets, fmt, `--features docs`, and the `-D warnings` doc build.

Re-verified after the 5g documentation pass (`b05c7068`): 304 / 299 / 206 / **20** doctests (the new fallback example), clippy both feature sets, fmt, `--features docs`, the `-D warnings` doc build, and the book build.

Re-verified after the 5h `Pedantic` change (`aaabb7df`): 304 / 299 / 206 / 20, clippy both feature sets, fmt, `--features docs`, the `-D warnings` doc build, and the book build.

Re-verified after the 5i pin and duplication pass (`37f99448`): **305** / 299 / 206 / 20 (the new pin test), clippy both feature sets, fmt, `--features docs`, the `-D warnings` doc build, and the book build.

Re-verified after the 5j follow-up (`9e4b967a`): **307** / 299 / 206 / 20 (the new pin-resolution and enumeration tests), clippy both feature sets, fmt (workspace), `--features docs`, the `-D warnings` doc build, and the book build.

### What was deliberately not done
- No per-card or per-routine engagement table; no performance input to any gate (owner requirement; HIP portability).
- `eig`/`expm`/`lstsq`/`gemv`/`syhemm`/batched tier (out of scope), the `book/` user chapter (deferred by the owner).
- Open wording detail: whether `Xsytrs`/`Xgesvd` `EAGER` slowdowns get a labelled illustration in `linalg/doc.md` (currently only the cuBLAS `trsm` engagement facts are cited there).

### Open for the owner (from the 5f review)
- RESOLVED (owner, 2026-12-15): `Performant` keeps its two strengths and the fallback belongs in the caller's rule vector (`[Performant, Effective]` or `[Performant, Pedantic]`); `[Performant]` alone failing a linalg driver call is intended. Documented in `linalg/doc.md` ("The rule vector names the fallback", "Common issues") and ADR-0017 "Considered"; the rescued spelling is pinned by `cusolver_performant_is_a_procedure` (`b05c7068`).
- RESOLVED (owner, 2026-12-15): `Pedantic` must be the exact policy — BLAS-3 takes `CUBLAS_PEDANTIC_MATH` and declines without `cublasSetMathMode`, never a silent default (`aaabb7df`).
- RESOLVED (owner, 2026-12-15): a pinned `RSTSR_CUDA_GATE` arm must not fall back — all three availability predicates answer the pin before probing, so `generic` on a toolkit without the entry now fails by name (`37f99448`).
- RESOLVED (owner, 2026-12-15, `37f99448`): the duplicated gate facts now have one home — the two compute-capability thresholds (`cc_serves_bf16x9` / `cc_serves_fixedpoint`, four copies before), the rule label (`rule_label`, four copies) and the linalg trace line (`trace_linalg_line`, two copies), and one `AlignedScale` in `dtype`. Left alone on purpose: the three rule-walk control flows (their differences are verified contracts), the differing exhaustion messages, `blas3_controls` vs `classic_gemm_controls` as the same cascade with quiet divergences, and the two delegations (`xsygvd_available` matches the crate's `xhetrf_available` style; `verify_readback` supplies the `matmul` label).

### Review pattern that paid off
Every flash-model step needed a lead fix before commit; the recurring classes were (1) a behaviour change hidden under `[Effective]`, (2) a proof checked *after* the side effect instead of before, (3) an orphaned/misplaced doc comment after an insert, (4) a test oracle with its own arithmetic bug (the `L Lᴴ` Gram index). Verifying each step with the full `entry_develop` + `entry_linalg_cuda` + clippy-under-`dynamic-linking` set caught all but the rustdoc ones, which need the separate `-D warnings` doc build.

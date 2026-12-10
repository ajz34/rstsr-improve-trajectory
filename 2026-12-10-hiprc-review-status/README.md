# 2026-12-10 — hiprc review status

Living tracker for the hiprc whole-project code review. The review report as
delivered is kept in [REVIEW.md](REVIEW.md); the per-finding disposition is in
[STATUS.md](STATUS.md).

## Subject

| repo | branch | reviewed | fix commit | pushed |
| --- | --- | --- | --- | --- |
| `hiprc` (`RESTGroup/hiprc`) | `main` | `2790211` | `dcf8c8c`, `a2ae3be`, `c092a01` | no |

The review was read-only at `2790211`. Commit `dcf8c8c` contains the six P0
fixes, the arithmetic ABI-feature rename (`rocm-07020`, `rocm-10010`,
`rocm-10020`), and the test gating that made the CI matrix compile. Commit
`a2ae3be` contains the ten P1 fixes. Both are local only: `origin/main` is
behind and GitHub Actions has not run on them.

## Status

| Priority | Total | Fixed | Partial | Open |
| --- | --- | --- | --- | --- |
| P0 | 6 | 6 | 0 | 0 |
| P1 | 10 | 10 | 0 | 0 |
| P2 | 17 | 15 | 2 | 0 |
| P3 | 3 | 2 | 0 | 1 |
| **Total** | **36** | **33** | **2** | **1** |

P0 is in `dcf8c8c`, P1 in `a2ae3be`, and P2/P3 in `c092a01`. Partial rows are
#19 (host-NUMA prefetch has no HIP equivalent) and #20 (remaining query/legacy
hipSPARSELt wrappers). #30 and #33 were re-evaluated after the batch; their
remaining review claims are non-defects. #36 stays open pending a decision on
the `hipKernel_t` cast.

Severity: 2 S1, 17 S2, 14 S3, 3 S4. Axis: 23 Spec, 13 Standards.

The six P0s in `dcf8c8c`:

| # | Problem | Fix |
| --- | --- | --- |
| 1 | rocBLAS variadic symbols were emitted non-variadic (UB) | Blocked at bindgen; generator hard-errors on any variadic function reaching adapter generation |
| 2 | By-value `hipComplex`/`hipDoubleComplex` used the wrong x86-64 register class | Generator rewrites `float2`/`double2` to ABI-equivalent types; four hipSPARSE entry points fixed |
| 3 | CI red: 9 `check` legs plus the hiptensor 7.2 leg failed | Integration tests feature-gated; separate `check-hiptensor-72` module list; rejection test now isolates the hiptensor floor |
| 4 | Opt-in feature closure broken for hipsolver, hipsparse, rocprofiler | Added the missing feature dependencies and the rocprofiler 7.14 floor |
| 5 | ROCm 10.x detection selected the HIP node instead of the ROCm node | Detection reads the ROCm release from the installation root, with `hipconfig --version` only as fallback |
| 6 | `rocm-07200` could load a library but never launch a kernel | 7.2 now uses `hipModule*`; 7.14+ keeps `hipLibrary*`/`hipKernel*` |

## Verification

Local results at `dcf8c8c` (2026-12-10), updated through `c092a01`:

| Check | Result |
| --- | --- |
| `cargo test -p bindings_generator` | 10/10 pass |
| `cargo test --no-run` (default features) | exit 0 |
| `cargo check --all-targets` with `MODULES` at 06040, 07000, 07020, 07140, 10000, 10010, 10020 | exit 0 |
| same matrix with `f16` and with `dynamic-linking` | exit 0 |
| `check-hiptensor` at 07020, 07140, 10000, 10010, 10020 and `dynamic-linking` | exit 0 |
| `check-hiptensor-rejects-old` at 06040 | exit 101 with the hiptensor floor message (expected) |
| `no-default-features` | exit 0 |
| `cargo doc --no-deps ... RUSTDOCFLAGS=-D warnings` | exit 0 |
| `cargo fmt --all -- --check` and `git diff --check` | clean |
| `cargo test --all-targets` (full features) on gfx1201, `--test-threads=1` | all suites pass; hip_core 11/11 |
| `cargo clippy --all-targets ... -D warnings` (full features) | exit 0 |
| ABI-node compile matrix 06040, 07000, 07020, 07140, 10000, 10010, 10020 | exit 0 |
| generator tests; regeneration byte-identical | 10/10 pass; identical |
| explicit `rocm-*` + conflicting `HIPRC_ROCM_VERSION` | explicit feature wins |
| two `rocm-*` features | build fails with the single-node guard |
| no-ROCm bwrap check (default features) | exit 0 with newest-node warning |
| `cargo build --example streams` with `dynamic-linking` | exit 0 (linked) |
| `cargo publish --dry-run --registry crates-io -F rocm-10020` | exit 0 (with `--allow-dirty`) |
| GitHub Actions on `dcf8c8c` | no run; latest run is `64c8948` (2026-12-09, success) |

The CI replication used the workflow's own module lists. The `dynamic-linking`
path was also exercised with a real example link.

## Next

1. Decide #36 (`hipKernel_t` vs `hipFunction_t` as `hipLaunchKernelExC`'s
   `fPtr`); the current code passes the GPU launch tests on ROCm 10.2.
2. Decide the partial rows #19 (host prefetch) and #20 (remaining wrappers).
3. Push the fix commits and record the first live CI run; CI is still the
   only unverified gate.

## Environment

- Host workspace `rstsr_pack`; rustc/cargo 1.100.1.
- ROCm 10.2 (`/opt/rocm/core-10.2`), 2 × gfx1201.
- Review and fix verification used the ROCm header snapshots 6.4.4–10.2.0.

## Update log

- 2026-12-10: directory created; review report imported; P0 fixes recorded at
  `dcf8c8c`; local CI matrix replicated. 30 non-P0 findings remain open.

# Recheck and over-review log

The first pass produced more claims than were worth tracking. This file
records the recheck decision for each claim so the final eight are auditable.

## Summary

| Disposition | Count |
| --- | --- |
| Confirmed and tracked | 8 |
| Merged into a tracked point | 4 |
| Dropped as over-review | 9 |
| Passed (no finding) | 1 |

The final tracked points are in [STATUS.md](STATUS.md); details are in
[REVIEW.md](REVIEW.md).

## Recheck table

| Previous point | Recheck result | Disposition |
| --- | --- | --- |
| ADR process: feature closure reversal not recorded | Still true; `Cargo.toml` and two accepted ADRs contradict each other | Confirmed → #3 |
| ADR process: `hipblas_common` header source changed | Still true; wrapper uses `hipblas/hipblas.h`, ADR says `hipblas-common.h` | Merged → #3 |
| ADR: `abi-node` test description names removed constants | Still true; test now uses `nodes(family)` / `features_from` | Merged → #3 |
| Public docs: `src/lib.rs` ROCm-only | Still true; no DTK table, DTK detection, or DTK library path | Confirmed → #2 |
| Public docs: `AGENTS.md` ROCm-only | Still true; title and generator rule say ROCm only | Merged → #2 |
| Fetch docs: README “skipping compiler/CUDA/internal” | Still true and incomplete; public components are also skipped | Confirmed → #4 |
| Fetch docs: CHANGELOG “all public component include trees” | Still false; the allowlist is curated | Merged → #4 |
| ADR: “missing component is a real absence” | Still false; 26.10 has no `hipblas/include` component but binds `hipblas/hipblas.h` from the top level | Merged → #4 |
| ADR: 26.10 “looks older than ROCm 7.14” | Confirmed; 26.10 > 7.14, and the intended comparison is HIP 7.2 vs 7.14 | Confirmed → #8 |
| ADR/README: absent DTK modules “match ROCm floors” | Confirmed for hipTensor/hipFile/rocprofiler-sdk, false for hipSPARSELt | Confirmed → #6 |
| ADR: quoted `"no DTK header snapshot"` error | Actual message is at `build.rs:535` and conveys the same condition with different wording | Dropped: semantic match, not worth a point |
| ADR: mangled surface symbols only on 26.10 | False; `nm -D` finds mangled entries in 25.04.4 and 26.04.1 too, and generated gates cover all three | Confirmed → #5 |
| README: install snippet uses published 0.1 with `dtk-26100` | Still true; DTK is under `[Unreleased]` above `[0.1.0]` | Confirmed → #7 |
| README: code-object-library wrappers available | Module exists under `dtk-26100`; one optional method (`get_global`) is ROCm-only; raw FFI exists | Dropped: ambiguous coverage claim, not a spec violation |
| Minor stale docs: Cargo description, README platform, Cargo “newest node,” `releases.rs`/`merge.rs` comments, `CHANGELOG` 150 MiB prefix, test filename | True but cosmetic or historical; no behavior change | Dropped: nits |
| Baseline smells: `ALL_MODULES` repeated switch, dead `is_newest_node`, long docstring | Real smells, but code structure only; no defect | Dropped: future cleanup, not review-blocking |
| Core request satisfied | Verified: 13 modules, three nodes, absent modules rejected, full tarball, mixed-family rejection | Pass: no finding |
| `HIPRC_DTK_VERSION` root mismatch | Confirmed; explicit version can take an unvalidated installed root | Confirmed → #1 |
| Generator-wide changes (`unify_function_shapes`, first-enum status fallback) | The first is parameter-name only; the second is cosmetic status text, not ABI | Dropped: no functional finding |
| `--dtk-url` undocumented | True, but it is an advanced fetch flag; the default path is documented | Dropped: not required |
| `launch_kernel_ex` / `library::get_global` not available for DTK | Raw `sys` APIs exist for DTK; result-tier coverage is optional wrapper work | Dropped: out of spec |
| README/ADR “full DTK module set” without 25.04 FP8/hipRAND caveats | Module-set statement is true; CHANGELOG already records the two API gaps | Dropped: no false claim |
| README says DTK carries `rocprofiler/v2` headers | True of the tarball, but the allowlist excludes `rocprofiler`; wording is about DTK, not the snapshot | Dropped: too narrow to track |

## Why the remaining eight

The retained set is limited to claims that can cause a wrong build/runtime
choice, contradict a durable document or ADR, or send users to a
non-existent feature. Purely cosmetic comments, release-history wording, and
optional wrapper coverage were removed from the tracker.

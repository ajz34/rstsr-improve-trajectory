# hiprc DTK branch — rechecked review

Read-only review of `261210/dtk-hip-headers` at `d54ecd8`, base `ddd08c2`.
The findings were fixed on 2026-12-10 in `hiprc` `1470ec6`; see [STATUS.md](STATUS.md)
and the fix pass in [README.md](README.md). The over-review log is
[TRIAGE.md](TRIAGE.md).

## What passes

- All 13 DTK-supported modules carry `BINDINGS_DTK_VERSIONS` for 25.04.4,
  26.04.1, and 26.10.
- The four absent modules (`hiptensor`, `hipfile`, `hipsparselt`,
  `rocprofiler`) are rejected by `build.rs`.
- The fetch script downloads and caches the full DTK tarball and extracts the
  selected API trees plus the archive's top-level include.
- Mixed `rocm-*` / `dtk-*` ABI features are rejected.
- The documented device-property sizes are correct: 792-byte legacy
  `hipDeviceProp_t`, 1480-byte `_v2`, and 1472-byte ROCm `R0600`.
- Generated `src/*/sys/mod.rs` files match the generator; no hand-edit
  evidence.
- No DTK device was available, so this is compile/layout/symbol review, not
  runtime GPU testing.

## Findings

### 1. `HIPRC_DTK_VERSION` can select a mismatched installed root

**Priority:** P1 · **Severity:** S2 · **Fix confidence:** high · **Axis:** Spec/code

[`build.rs:168`](../../hiprc/build.rs:168) parses `HIPRC_DTK_VERSION`, then
falls back to `detect_dtk_installation()` for the root without checking that
the installed tree has the requested version. With
`HIPRC_DTK_VERSION=26.10` and only `/opt/dtk-25.04` installed, the build uses
26.10 generated bindings but records the 25.04 root for link/runtime lookup.
Because DTK releases share sonames, this can silently load the wrong ABI.

[`2026-12-10-dtk-abi-family.md:69`](../../hiprc/docs/decisions/2026-12-10-dtk-abi-family.md:69)
describes the root as used “when set,” which does not match this fallback.

**Fix:** when the version is explicit and the root is not, accept a detected
root only if its version matches; otherwise fail with a clear message. Add a
build test for the mismatch.

### 2. Crate and agent docs still present hiprc as ROCm-only

**Priority:** P2 · **Severity:** S3 · **Fix confidence:** high · **Axis:** Standards

- [`src/lib.rs:1`](../../hiprc/src/lib.rs:1) says “Safe HIP/ROCm wrappers”; the
  module table and supported-version section omit DTK.
- [`src/lib.rs:56`](../../hiprc/src/lib.rs:56) describes detection only
  through `HIPRC_ROCM_VERSION`/ROCm discovery. `build.rs` can select DTK with
  no ROCm feature.
- [`src/lib.rs:155`](../../hiprc/src/lib.rs:155) documents only
  `HIPRC_ROCM_LIB_PATH`; the function also consults `HIPRC_DTK_LIB_PATH`.
- [`AGENTS.md:1`](../../hiprc/AGENTS.md:1), [`AGENTS.md:3`](../../hiprc/AGENTS.md:3),
  and [`AGENTS.md:14`](../../hiprc/AGENTS.md:14) still say HIP/ROCm and
  “from the ROCm header snapshots.”

**Fix:** add the DTK family/features to the crate docs and update the
generator description in `AGENTS.md` to “ROCm and DTK header snapshots.”

### 3. ADR process is not followed for three changed decisions

**Priority:** P2 · **Severity:** S3 · **Fix confidence:** high · **Axis:** Standards

[`docs/decisions/README.md:3`](../../hiprc/docs/decisions/README.md:3) says a
changed decision gets a new dated record, linked from the record it
supersedes. This branch:

- reverses feature closure (`hipsparselt = ["hip", "hipsparse"]`,
  `hipsparse = ["hip"]`) while
  [`2026-12-09-hipsparselt-module.md:30`](../../hiprc/docs/decisions/2026-12-09-hipsparselt-module.md:30)
  says `hipsparselt = ["hip"]`, and
  [`2026-12-10-review-driven-ffi-fixes.md:37`](../../hiprc/docs/decisions/2026-12-10-review-driven-ffi-fixes.md:37)
  says the opposite dependency;
- changes `hipblas_common` to bind from `hipblas/hipblas.h`
  ([`wrapper.h:2`](../../hiprc/src/hipblas_common/sys/wrapper.h:2)) while
  [`2026-12-09-shared-sys-base-types.md:36`](../../hiprc/docs/decisions/2026-12-09-shared-sys-base-types.md:36)
  says it owns `hipblas-common/hipblas-common.h`;
- makes
  [`2026-12-10-abi-node-feature-names.md:31`](../../hiprc/docs/decisions/2026-12-10-abi-node-feature-names.md:31)
  describe removed `ABI_NODES` / `FEATURES_FROM` checks; the test now uses
  `nodes(family)` and `features_from`.

**Fix:** add a superseding record (or extend the DTK record with explicit
links) per the ADR process; do not silently rewrite the old rationale.
Update the obsolete test description.

### 4. Fetch/snapshot documentation misstates extraction and absence

**Priority:** P2 · **Severity:** S3 · **Fix confidence:** high · **Axis:** Standards

- [`README.md:239`](../../hiprc/README.md:239) implies only
  compiler/CUDA/internal trees are skipped. The allowlist at
  [`scripts/fetch-rocm-headers.sh:705`](../../hiprc/scripts/fetch-rocm-headers.sh:705)
  also skips public components such as `hipcub`, `hipdnn`, `rocprim`,
  `rocthrust`, `rocalution`, and `opencl`.
- [`CHANGELOG.md:35`](../../hiprc/CHANGELOG.md:35) says “all public component
  include trees”; that is not true.
- [`2026-12-10-dtk-abi-family.md:61`](../../hiprc/docs/decisions/2026-12-10-dtk-abi-family.md:61)
  says a missing component is a real absence. The 26.10 `SOURCE` has no
  `hipblas/include`, `hipfft/include`, or `hipsparse/include` component
  entries, yet those headers are bound from the archive's top-level
  `include/`; 26.04.1 similarly lacks an `hipfft` component.

**Fix:** describe a curated allowlist plus the top-level include as
authoritative; say “component absent from `SOURCE`” rather than “header
absent.”

### 5. DTK ADR attributes mangled surface symbols only to 26.10

**Priority:** P3 · **Severity:** S3 · **Fix confidence:** high · **Axis:** Standards

[`2026-12-10-dtk-abi-family.md:101`](../../hiprc/docs/decisions/2026-12-10-dtk-abi-family.md:101)
says DTK 26.10 exports the `hipCreateSurfaceObject` / `hipSurfObject*` family
with C++ mangled names. The generated entries are gated for all three DTK
nodes ([`src/hip/sys/mod.rs:9027`](../../hiprc/src/hip/sys/mod.rs:9027),
`:9588`, `:28290`), and `nm -D` on each release's
`libgalaxyhip.so.5.2.*` finds the mangled symbols in 25.04.4, 26.04.1, and
26.10 (no unmangled equivalents). The code is right; the version claim is
wrong.

**Fix:** say “DTK libraries export …” or list all three nodes.

### 6. “Matching ROCm floors” is wrong for hipSPARSELt

**Priority:** P3 · **Severity:** S3 · **Fix confidence:** high · **Axis:** Standards

[`2026-12-10-dtk-abi-family.md:45`](../../hiprc/docs/decisions/2026-12-10-dtk-abi-family.md:45)
and [`README.md:85`](../../hiprc/README.md:85) group hipSPARSELt with
hipTensor/hipFile/rocprofiler-sdk and say the DTK failures match early ROCm
nodes. hipSPARSELt has no ROCm ABI-node floor
([`2026-12-09-hipsparselt-module.md:30`](../../hiprc/docs/decisions/2026-12-09-hipsparselt-module.md:30));
it is absent from DTK, not version-floored on ROCm.

**Fix:** state the ROCm floors only for the three modules that have them;
list hipSPARSELt as a DTK-only absence.

### 7. DTK install example uses published 0.1 with an unreleased feature

**Priority:** P2 · **Severity:** S3 · **Fix confidence:** high · **Axis:** Standards

[`README.md:108`](../../hiprc/README.md:108) uses `hiprc = "0.1"` with
`dtk-26100`; [`README.md:129`](../../hiprc/README.md:129) says 0.1 is
published, while [`CHANGELOG.md:7`](../../hiprc/CHANGELOG.md:7) puts DTK under
`[Unreleased]` above `[0.1.0]`. A user following the snippet against the
published crate gets an unknown feature.

**Fix:** mark the DTK snippet unreleased/next-version, or use the version that
will actually ship it.

### 8. DTK ADR makes a reversed version comparison

**Priority:** P3 · **Severity:** S4 · **Fix confidence:** high · **Axis:** Standards

[`2026-12-10-dtk-abi-family.md:37`](../../hiprc/docs/decisions/2026-12-10-dtk-abi-family.md:37)
says DTK 26.10 “looks older than ROCm 7.14.” Numerically 26.10 > 7.14. The
intended point is that packaged HIP 7.2 is older than ROCm 7.14's HIP, even
though the DTK release number is larger.

**Fix:** compare HIP versions, not toolkit release numbers.

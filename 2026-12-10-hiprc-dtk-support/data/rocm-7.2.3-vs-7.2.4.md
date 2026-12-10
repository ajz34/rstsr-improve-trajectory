# ROCm 7.2.3 vs 7.2.4 header delta

Follow-up to the DTK 26.10 evaluation: determine whether the ROCm 7.2.3 base
that DTK's HIP fork claims (`dtk-26.04.2`) differs from ROCm 7.2.4 in the
headers hiprc consumes.

## Provenance and scope

No additional DTK package was downloaded. The already-extracted DTK 26.10 tree
identifies its HIP branch as `dtk-26.04.2`. The public Hygon mirror lists
`DTK-26.04/` (base 26.04) and `DTK-26.04.1/` (the current public 26.04 patch),
but no `DTK-26.04.2/`: requesting
`https://download.sourcefind.cn:65024/file/1/DTK-26.04.2/` returns
`stat .../DTK-26.04.2: no such file or directory`. The branch name in the
header is therefore not evidence of a downloadable 26.04.2 toolkit; an exact
26.04.2 package would require a vendor/gated artifact.

The ROCm side was fetched with the project script:

```sh
cd /home/a/rstsr_pack/hiprc
HIPRC_HEADERS_DIR=/home/a/rocm/downloads/hiprc-rocm-headers \
  bash scripts/fetch-rocm-headers.sh 7.2.3
```

This downloads the official `-dev` packages from `repo.radeon.com` and
extracts their includes; it does not install ROCm or download DTK. Output:
`/home/a/rocm/downloads/hiprc-rocm-headers/rocm-7.2.3/include` (17 MB). The
existing 7.2.4 snapshot at `rocm-7.2.4/include` is the project's reference.

The script keeps one snapshot per ROCm minor in `manifest.tsv`; fetching 7.2.3
replaces the `7.2.4` manifest entry (the directory remains). For the binding
comparison, two temporary one-line manifests were used:

```sh
printf '7.2.3\t%s\n' /home/a/rocm/downloads/hiprc-rocm-headers/rocm-7.2.3/include \
  > /home/a/rocm/headers-7.2.3/manifest.tsv
printf '7.2.4\t%s\n' /home/a/rocm/downloads/hiprc-rocm-headers/rocm-7.2.4/include \
  > /home/a/rocm/headers-7.2.4/manifest.tsv
```

## Header tree result

Excluding the generated `SHA256SUMS`, both snapshots contain **307 files**.
There are no added or removed header files, and only **three** files differ:

| file | difference | API/ABI impact |
| --- | --- | --- |
| `hip/hip_version.h` | `HIP_VERSION_GITHASH` `c2d9476115` → `97f5574fe2` | none; `HIP_VERSION_PATCH` is `53211` in both |
| `miopen/config.h` | compiler paths `/opt/rocm-7.2.3/...` → `/opt/rocm-7.2.4/...` | none for signatures/layout; build-time path constants only |
| `roctracer/hsa_prof_str.h` | union member order changed | none; same members, same union layout |

The full diff is [rocm-7.2.3-7.2.4-header.diff](rocm-7.2.3-7.2.4-header.diff).

## Generated binding result

The same generator and header configuration were run for the 13 hiprc
modules against each snapshot. The outputs are **byte-for-byte identical**:

| module | `fn` items 7.2.3 | `fn` items 7.2.4 | only 7.2.3 | only 7.2.4 | raw file |
| --- | ---: | ---: | ---: | ---: | --- |
| hip | 581 | 581 | 0 | 0 | identical |
| hiprtc | 18 | 18 | 0 | 0 | identical |
| hipblas | 1194 | 1194 | 0 | 0 | identical |
| hipblaslt | 24 | 24 | 0 | 0 | identical |
| hipfft | 53 | 53 | 0 | 0 | identical |
| hiprand | 30 | 30 | 0 | 0 | identical |
| hipsolver | 531 | 531 | 0 | 0 | identical |
| hipsparse | 549 | 549 | 0 | 0 | identical |
| rocblas | 1206 | 1206 | 0 | 0 | identical |
| rocsolver | 913 | 913 | 0 | 0 | identical |
| miopen | 222 | 222 | 0 | 0 | identical |
| rccl | 42 | 42 | 0 | 0 | identical |
| roctx | 7 | 7 | 0 | 0 | identical |

Conclusion: there is **no 7.2.3 → 7.2.4 header API/ABI delta** for hiprc's
modules. The existing `rocm-07020` feature is the correct gate for both
patch releases; a `rocm-07023` feature would add no information and should not
be introduced.

### Generator caveat

At `hiprc` `ddd08c2`, the current generator rejects both snapshots with:

```text
hipsolver: reuse table lists `hipblasDiagType_t` but the module does not declare it
```

because `hipsolver` imports that type through the allowlist rather than
declaring it. For this comparison, a throwaway copy relaxed that validation;
it does not change emitted declarations. The resulting 7.2.4 files match the
committed `target/bindings/*-7.2.4.rs` files, and the 7.2.3 files match them
exactly. This is a generator hygiene bug independent of the 7.2.3/7.2.4
question.

## What this means for DTK

DTK 26.10's HIP fork is not vanilla 7.2.3. Its version metadata does not
correspond to either official release:

| | DTK 26.10 | ROCm 7.2.3 | ROCm 7.2.4 |
| --- | ---: | ---: | ---: |
| HIP version | 7.2.26365 | 7.2.53211 | 7.2.53211 |
| `HIP_VERSION_GITHASH` | `0599bcb4` | `c2d9476115` | `97f5574fe2` |
| hash resolves to | no public ROCm commit found | `ROCm/rocm-systems` commit | `ROCm/rocm-systems` commit |
| HIP git branch | `dtk-26.04.2` | not in header | not in header |
| rocm-core | 7.2.3 (`ROCM_BUILD_INFO` hash `18d184d`) | 7.2.3 | 7.2.4 |

The official hashes are not commits in the standalone `ROCm/HIP` repository:
they resolve in `ROCm/rocm-systems` (the monorepo used to build the release
packages). `c2d9476115` is the commit recorded as 7.2.3's HIP githash (2026-04-20,
[c2d94761153e](https://github.com/ROCm/rocm-systems/commit/c2d94761153e1033a91744842dfc66eddd631fde));
`97f5574fe2` is the commit recorded as 7.2.4's HIP githash (2026-05-19,
[97f5574fe2fd](https://github.com/ROCm/rocm-systems/commit/97f5574fe2fdc7bef44fb01545347912ee9f1779)). DTK's `0599bcb4` does
not resolve there, and its `GITBRANCH` is a Hygon branch; the rocm-core build
hash `18d184d` is also not public. The package even contains a
`hip-config-version.cmake` that reports `5.2.26365`, another custom marker.
So `7.2.26365` cannot be treated as an official 7.2.3 build: it is a Hygon
fork. Its rocm-core says 7.2.3 and its branch is 26.04.2, which is consistent
with a 7.2.3 base line, but the exact base commit is not recoverable from the
package metadata.

Because the official 7.2.3 and 7.2.4 header APIs are identical, the DTK
deltas already recorded in [api-diff.md](api-diff.md) are **DTK-specific**
(Hygon fork, `_spt`, green-context/dev-resource APIs, legacy device
properties, hipFFT Xt layout, hipBLASLt FP8 shapes, etc.), not an upstream
7.2.3 → 7.2.4 change. Upgrading the assumed base from 7.2.3 to 7.2.4 would
not remove any of the DTK integration work. Conversely, calling DTK's HIP
"7.2.3" is only a statement about its presumed base line, not about its
actual API.

## Reproduction commands

```sh
# 1. Official 7.2.3 headers (project script; no DTK download)
cd /home/a/rstsr_pack/hiprc
HIPRC_HEADERS_DIR=/home/a/rocm/downloads/hiprc-rocm-headers \
  bash scripts/fetch-rocm-headers.sh 7.2.3

# 2. Header hashes and diff
python3 - <<'PY'
# compare sha256 maps of the two include trees; see the .diff artifact
PY
# or:
diff -ru --no-dereference \
  /home/a/rocm/downloads/hiprc-rocm-headers/rocm-7.2.3/include \
  /home/a/rocm/downloads/hiprc-rocm-headers/rocm-7.2.4/include \
  > /home/a/rocm/header-diff-7.2.3-7.2.4.txt

# 3. Generate and compare raw bindings
cd /home/a/rocm/hiprc-rocm-723-eval
for m in hip hiprtc hipblas hipblaslt hipfft hiprand hipsolver hipsparse \
         rocblas rocsolver miopen rccl roctx; do
  cargo run -q -p bindings_generator -- \
    --headers-dir /home/a/rocm/headers-7.2.3 --only "$m"
done
```

The generator copy is under `/home/a/rocm`, not the real hiprc checkout.

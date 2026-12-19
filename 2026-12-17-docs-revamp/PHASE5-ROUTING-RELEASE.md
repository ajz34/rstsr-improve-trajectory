# Phase 5: routing and release verification

Status: **PRE-PUBLICATION COMPLETE on 2026-12-19**. The maintainer authorized
split book/core commits after review. Post-publication checks remain open and
require maintainer-controlled publication first.

## 1. Source and authorization

- RSTSR branch: `261217/docs-revamp`.
- Starting HEAD: `be7710d8` (`book (docs): add CUDA and HIP technique guides`).
- Documentation pin: `34914659`; starting checkout clean and 25 commits ahead.
- Final book commit: `abb55132` (`book (docs): record CUDA and HIP listing
  verification`).
- Final core commit: `27a22ae5` (`rstsr-core (docs): repair faer matmul
  intra-doc link`).
- Final checkout: clean, 27 commits above the pin, no push or PR.
- Authority: `ROADMAP.md` section 8 and the accepted campaign charter's named
  machine/agent consumer.
- No push, PR, merge, release, publication-setting change, or automatic RSTSR
  commit is authorized by this package.

## 2. Consumer and routing decision

The technical route is established: Docusaurus would copy a new
`book/static/llms.txt` to `/rstsr/llms.txt` on canonical GitHub Pages and to
`/latest/llms.txt` in the Read the Docs build, with no plugin or configuration
change.

The independent Phase 5 scout initially found no tool, workflow, script, user,
or measured retrieval that already consumes an RSTSR `llms.txt`. The lead
therefore stopped the initial draft delegation and removed the untracked draft
before review or integration. That was a current-consumer judgment, not a
technical rejection of the route.

The maintainer subsequently clarified the product decision: the intended
potential consumers are the downstream RUAA and REST ecosystems, and
`llms.txt` is deliberately for **future** consumers rather than an immediate
one. This explicit future-facing purpose supersedes the earlier decision to
defer. The smallest one-file curated route map is therefore restored as a
Phase 5 follow-up. Its public content remains generic and names neither
downstream project nor any local checkout.

Still excluded: `llms-full`, Markdown siblings, copied API inventories or
contracts, capability JSON, schema/generation work, audit dashboards, and a new
release-validation platform. Phase 4 remains conditional and is not reopened.

## 3. Bounded tracked scope

Planned tracked changes:

1. English and zh-hans `fundamentals/12-gpu_streams_events_and_pinned_memory.mdx`:
   replace the CUDA compile-only evidence statement only if the remote run
   succeeds.
2. English and zh-hans `fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx`:
   the corresponding CUDA evidence statement and aggregate counts, only from
   observed results.
3. A GPU listing source only if CUDA exposes a concrete portability defect in
   the existing documentation test; any such correction remains documentation
   code, with no runtime/API change.
4. `rstsr-core/src/device_faer/ext_linalg/matmul.rs`: repair the broken link to
   the existing sibling `matmul_uninit_row_major_faer` item. The strict
   docs.rs-style `--document-private-items -D warnings` gate exposed this
   pre-existing documentation typo. No signature or behavior changes.
5. `book/static/llms.txt` (later maintainer clarification): one curated
   future-facing routing file, with repository-relative source comments. See
   `PHASE5-LLMS-ROUTING.md`.

No CI/workflow, manifest, changelog, publication setting, runtime source, or
other book page is in the initial scope.

## 4. Verification plan

### Remote CUDA evidence

Build an exact archive of the Phase 5 RSTSR source on `tailscale-revomech`
without changing its existing checkout. From `book/listings/gpu-current`, run
both listing targets separately with `RUSTUP_TOOLCHAIN=stable`, the appropriate
`CUDARC_CUDA_VERSION`, and `-- --test-threads=1`. Record host, GPU, driver,
toolchain, source commit, command, test counts, failures, and displayed-output
checks. Do not infer CUDA support from HIP evidence.

### Offline release candidate

Run the documentation-focused gates against the final tree:

- default book workspace listings under stable Rust, with OpenBLAS device tests
  serial;
- independent GPU workspace no-feature checks plus final HIP and CUDA evidence;
- core `doc_draft` on the four established entry/feature configurations and the
  core doctest suite;
- linalg `doc_draft`, integration tests, and doctests with the established Faer
  and serial OpenBLAS configuration;
- facade integration tests and NumPy/SciPy parity script;
- core, facade, and linalg rustdoc with warnings denied and the documented
  docs.rs feature/header configuration where supported;
- scoped formatting, clippy where established, diff, listing-anchor, route, and
  static-`llms.txt` checks;
- clean GitHub Pages and Read the Docs URL-base builds, both locales;
- offline mirror checks: root/crate/PyPI README synchronization and canonical
  ADR-to-book symlink completeness;
- a read-only live-publication baseline, without mistaking old deployed content
  for a failure of the unpublished branch.

### External synchronization and post-publication gates

The local GitHub Pages and Read the Docs builds establish that both deployment
configurations resolve the same source routes. Live synchronization is a
separate post-publication gate: after maintainer-controlled merge/deployment,
verify the canonical book, localized routes, the CUDA/HIP README destinations,
and the non-canonical Read the Docs mirror against the same published source.
After the corresponding crate release, verify exact docs.rs versions, features,
README rendering, and item targets. No such result is claimed before
publication. The live baseline on 2026-12-19 still has no deployed quickstart or
GPU guide and resolves docs.rs `/latest` to 0.10.4 while exact
0.11.0-alpha.1 documentation exists; these are expected pre-merge observations.

## 5. Review and acceptance

MiniMax-M4 owns any authored CUDA evidence prose. Those edits land in English
and natural zh-hans together. GLM-5.4 independently reviews source/evidence
fidelity; Kimi K3.1 Pro reviews writing/translation and performs bounded delta
finalization. The maintainer retains final acceptance and all publication
controls.

The phase cannot be called fully published until the live post-publication
checks pass. This package can complete all pre-publication work and leave an
explicit, bounded post-publication checklist.

## 6. Evidence log

### Completed on 2026-12-19

Unless stated otherwise, local commands ran on `MSI` with stable Rust and
`RUST_BACKTRACE=1`. Current-source Rust tests used the 0.11.0-alpha.1 working
tree; the default book workspace intentionally resolved published rstsr 0.10.4.

| Gate | Result |
| --- | --- |
| Default book listings | 16 binaries, 123 passed, 0 failed; stable, release, `RSTSR_DEV=1`, serial test threads |
| GPU workspace, no feature | Both listing targets built with `cargo test --no-run`; no backend required |
| Core `doc_draft` | 298 passed in each of four configurations: `entry_row_cpu` defaults; `entry_row_faer` defaults; `entry_row_cpu` with `--no-default-features --features "backtrace row_major"`; `entry_row_faer` with defaults plus `backtrace` |
| Core doctests | 512 passed, 0 failed, 2 ignored, stable release |
| Linalg documentation/integration | 402 `doc_draft` + 70 integration tests passed with `faer`, stable release, `RSTSR_DEV=1`, serial test threads |
| Linalg doctests | 108 passed, 0 failed, same configuration |
| Linalg fixture/oracle | `gen_rand_vec.py` and `func_validation_f64.py` completed successfully with the local NumPy/SciPy installation |
| Facade integration | 12 core cheatsheet tests passed alone; with `linalg`, 12 core + 14 linalg tests passed |
| Facade doctests | 1 passed, 0 failed, 2 ignored |
| Facade parity script | Completed with NumPy 2.5.4 and SciPy present; all documented checks, including `vector_norm_inf=4.0`, ran |
| Formatting/diff | Root `cargo fmt --all -- --check`, all default/GPU listing files under `rustfmt --edition 2021 --config wrap_comments=false --check`, and `git diff --check` passed |
| Linalg clippy | `cargo clippy -p rstsr-linalg-traits --all-targets --features faer -- -D warnings` passed |
| README mirrors | The PyPI body after its warning/rule exactly matches `rstsr/readme.md`; root README differs only by its trailing agent section |
| ADR mirrors | 19 canonical ADR Markdown files correspond to 19 existing, valid, correctly targeted book `.mdx` symlinks |

The linalg/OpenBLAS build emitted the known `RSTSR_DEV` search-path warning,
the intentional DSYGVD invalid-argument diagnostic, and the mixed-dtype naive
kernel notice. None was a test failure. No runtime or numerical result was
changed by Phase 5.

### GPU runtime evidence at be7710d8

HIP ran on local host `MSI`, stable Rust 1.100.1:

```text
cargo test --features hip --test gpu_streams_events -- --nocapture --test-threads=1
cargo test --features hip --test gpu_compute_policy -- --nocapture --test-threads=1
```

Results: 11 + 10 passed, 0 failed. All 21 displayed-output blocks matched the
captured stdout. The two-GPU test exercised AMD ordinals 0 and 1.

CUDA ran from an exact `git archive` of `be7710d8` on remote host
`a-Revomech` (`tailscale-revomech`), stable Rust 1.100.0, one NVIDIA GeForce RTX
5070 Laptop GPU, driver 595.112.07. The remote checkout remained untouched. The
transferred stream-listing SHA-256 matched the local file. Commands:

```text
CUDARC_CUDA_VERSION=12060 cargo test --features cuda --test gpu_streams_events -- --nocapture --test-threads=1
CUDARC_CUDA_VERSION=12060 cargo test --features cuda --test gpu_compute_policy -- --nocapture --test-threads=1
```

Results: 11 stream/event tests + 8 shared compute-policy tests passed, 0 failed.
The two HIP-only policy tests were not compiled into the CUDA run. In the stream
suite, `two_devices` returned early because exactly one GPU was visible; the
other ten tests exercised ordinal 0 and all ten corresponding output blocks
matched. CUDA policy capabilities reported `sm_12.0`, cuBLAS/cuBLASLt 120805,
and cuSOLVER 11703. These are host observations, not general capability or
performance claims. Backend-dependent HIP output comments remain HIP captures;
CUDA execution is supported by the assertions and its own captured output, not
by substituting one backend's text for the other's.

### Rustdoc blocker and correction

The first nightly docs.rs-style build used `-D warnings --cfg docsrs
--document-private-items --html-in-header katex-header.html` and found an
unresolved private-item link in `device_faer/ext_linalg/matmul.rs`. The target
exists in the sibling matmul module but was not linked in scope. The package
added an explicit path to `matmul_uninit_row_major_faer`, without changing code
behavior. The rerun then passed all four builds:

1. core with its default features and docs.rs arguments;
2. linalg with its default (docs.rs-equivalent) features;
3. linalg with `faer`;
4. facade with `default openblas linalg sci tblis dlpack` and docs.rs arguments.

Final bilingual book builds and review remain recorded below after integration.

## 7. External synchronization record and post-publication checklist

The roadmap phrase "external synchronization verification" has no canonical
script or workflow definition. The Phase 5 scout traced it to the earlier manual
live-host snapshot plus the README and ADR mirror checks. This package therefore
keeps it read-only and separately scoped rather than inventing network CI.

### Pre-publication baseline

- The canonical deployed book predates this branch: the new GPU guide and the
  conventional `/rstsr/llms.txt` returned 404, and the deployed site did not yet
  contain the new quickstart. These are expected unpublished-branch states.
- Read the Docs remained a non-canonical mirror with its known clean-URL issue:
  both `/latest/docs/quickstart` and `/latest/docs/quickstart.html` returned its
  404 page before this branch was published.
- docs.rs `/latest` for facade, core, and linalg resolved to 0.10.4. The exact
  `rstsr` 0.11.0-alpha.1 documentation was live. This confirms why routing and
  release verification must distinguish development-book text from `/latest`
  rustdoc.
- Offline mirror checks passed as recorded in section 6. The initial routing
  draft was removed before the maintainer's future-consumer clarification. The
  restored routing artifact is covered by the follow-up in section 11.

### After maintainer-controlled merge and book deployment

1. Confirm the `book-pages` run and Pages deployment identify the intended merge
   commit, then check the English and zh-hans roots and sitemap.
2. Verify all 23 English and 23 zh-hans user routes, especially `/docs`,
   `/docs/quickstart`, `/docs/reference`, all 14 fundamentals children, and the
   NumPy/order pages. Confirm the final CUDA evidence and two-device limitation
   appear in both locales. Fetch `/rstsr/llms.txt` and compare it byte-for-byte
   with the committed curated source, including its repository-relative comments.
3. Follow the two `Book guides` links in both the CUDA and HIP crate READMEs to
   their now-published canonical destinations. Check installation, reference,
   docs.rs, GitHub device-table, and GPU item links from the rendered pages.
4. Take the separate Read the Docs snapshot at the same source/version. Record
   actual clean-URL versus `.html` behavior rather than assuming the mirror's
   settings changed. Fetch `/latest/llms.txt` and check it against the same
   source. Any legacy-site retirement or external publication setting remains
   maintainer-only.
5. Recheck README/PyPI and ADR mirrors if the merge changed those inputs.

### Publication outcome (2026-12-19)

The branch was integrated by direct push to `main` at `207b3954`, rather than by
a documentation PR. GitHub Pages deployed that commit. Canonical and Read the
Docs `llms.txt` copies match the committed source byte-for-byte; Read the Docs
still needs `.html` for the tested user pages. The full live-route sweep was
transport-limited and is not claimed as passing. The resulting CI repair is PR
#226, green with 19/19 checks and intentionally unmerged. See
[CI-REPAIR-2026-12-19.md](CI-REPAIR-2026-12-19.md).

### After the corresponding crate release

Let `V` be the actual released version; do not assume that it is still
0.11.0-alpha.1.

1. Verify exact root and feature pages for `rstsr`, `rstsr-core`, and
   `rstsr-linalg-traits` at `https://docs.rs/<crate>/<V>/...`. Facade features
   should match `default openblas linalg sci tblis dlpack`; core uses defaults;
   linalg has no custom docs.rs metadata and therefore uses its defaults.
2. Verify facade API specification, Array API, cheatsheet, order-semantics, and
   `eigh` destinations. The facade root must render the crate-facing README and
   must not contain the repository-only agent section.
3. Verify the exact `rstsr-cuda/<V>` module/item pages linked by both GPU guides:
   compute policy, matmul and tensor policy types, linalg, streams, events,
   synchronization, device, flags, pinned module/device/buffer/host views.
4. Check `rstsr-hip/<V>` only if HIP is published; otherwise retain the current
   GitHub routing and record that docs.rs remains unavailable. Check the other
   backend/FFI crate links reached from installation and the reference map.
5. Reconcile every user-page `rstsr_version` and dependency example with `V`,
   and record resolved `/latest` versions rather than reusing this baseline.

## 8. Deliberately separate infrastructure follow-ups

The scout confirmed that PR-time Docusaurus builds, CI rustdoc, GPU listing CI,
and automated mirror/parity checks do not currently exist. The default book
workspace still tests released 0.10.4 rather than current source, and the GPU
listings remain manual. These are real coverage limits but require separately
authorized CI/manifest changes. Phase 5 does not smuggle them into this
documentation-only package.

## 9. Final build and full-core gates

The complete Tier 1 core matrix also passed on stable release:

- core row-major library: 204 passed, 3 ignored;
- common library: 45 passed;
- dtype-traits with `half`: 4 passed;
- core column-major library: 203 passed, 3 ignored;
- allocatable: 10 passed;
- full `entry_row_cpu`: 919 passed;
- full `entry_row_faer`: 919 passed.

The four documentation-only core `doc_draft` runs and 512 doctests listed in
section 6 are included in the broader release evidence, not added to these
counts as if they were independent runtime suites.

Both deployment configurations completed English and zh-hans production builds
with zero warning/error/broken-link lines:

- Read the Docs shape: origin `https://rstsr-book.readthedocs.io`, base
  `/latest/`;
- canonical GitHub Pages shape: origin `https://restgroup.github.io`, base
  `/rstsr/`.

Each build has 55 default-locale sitemap URLs. The checker resolved all 23
English user routes and directly resolved their 23 mapped zh-hans counterparts;
Docusaurus does not duplicate the localized routes in the default-locale
sitemap. It also verified the updated GPU evidence in generated HTML in both
locales, the absence of the stale CUDA compile-only claims, and `.nojekyll`.
The later routing follow-up repeated both builds and verified byte-for-byte
`llms.txt` deployment and every curated destination. The canonical build is the
final local `book/build` output.

All 23 English and 23 zh-hans user pages, plus both quickstart dependency
snippets, name 0.11.0-alpha.1. A release must still reconcile these with the
actual release version as stated in section 7.

Kimi K3.1 Pro's writing/translation review returned **no actionable findings**.
The independent GLM semantic review and bounded delta disposition are recorded
in section 10.

## 10. Review closure and package state

- [PHASE5-SEMANTIC-REVIEW.md](PHASE5-SEMANTIC-REVIEW.md): fresh GLM-5.4 high,
  no Critical/Major/Medium finding and no blocker. Two Minor findings concerned
  cross-backend evidence wording and absolute-link style.
- [PHASE5-READABILITY-REVIEW.md](PHASE5-READABILITY-REVIEW.md): fresh Kimi K3.1
  Pro low, no actionable writing or translation finding.
- [PHASE5-DELTA-FINALIZATION.md](PHASE5-DELTA-FINALIZATION.md): fresh Kimi K3.1
  Pro high applied only those two findings. No new review cycle occurred.

After delta, strict core rustdoc and both bilingual deployment builds passed
again. The final diff is exactly five files, 22 insertions and 14 deletions:
four GPU evidence pages and one core docstring-link repair. `git diff --check`
and the added-line policy checks pass. No listing or runtime/API source changed.

**The main pre-publication Phase 5 package is COMPLETE and committed as
`abb55132` and `27a22ae5`.** The maintainer accepted the reviewed scope by
selecting the split book/core commits. The later future-consumer routing
follow-up is validated but awaits its own one-file commit authorization. Phase
5 remains open only for the explicit post-publication gates in section 7. The
future-consumer routing follow-up was committed separately as `75c1dff1`. No
push, PR, release, or publication-setting change has been made. Phase 4 remains
conditional and unstarted.

## 11. Future-facing routing follow-up

The maintainer's future-consumer clarification and the resulting curated
`book/static/llms.txt` are recorded in
[PHASE5-LLMS-ROUTING.md](PHASE5-LLMS-ROUTING.md). It contains 25 entries with
repository-relative source comments. No docs.rs symlink is required or added;
docs.rs already provides versioned rustdoc JSON. Both final deployment builds
copy the file unchanged and resolve every curated book destination.

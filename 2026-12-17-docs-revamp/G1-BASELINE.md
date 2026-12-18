# G1 baseline and trust inventory — RSTSR documentation revamp

Status: **G1 formal gate CLOSED/ACCEPTED by the maintainer on 2026-12-18: `Accept G1. You are going to do the trust repair.`
Acceptance covers the audited trust baseline: initial package `bac97ba6` and K/metadata follow-up `7e88c4fc`
(`book: complete cheatsheet and metadata trust repairs`). It does not cover the entire documentation campaign, which remains open.
The lightweight bounded canonical documentation trust repair is COMPLETE and COMMITTED as `39cecef0` (`docs: repair canonical
reference claims`) after the maintainer said `Okay. You can commit that.` The commit contains exactly the reviewed 9 files, 21
insertions and 19 deletions, with validation recorded and scope accepted by the main session after inspecting the full diff. RSTSR is
clean on `261217/docs-revamp` at HEAD `39cecef0`, with four commits on top of pinned local baseline
`bc55b5b4e8efd75be1b99155d507ed85d8c31d7e` (`bac97ba6`, `7e88c4fc`, `64150070`, `39cecef0`), now ahead 4 and behind 3 of
`origin/main`; no rebase, pull, push, or PR occurred. The maintainer explicitly wants no current rebase or `main` integration because
CUDA behavior changes are ongoing; future `main` integration and affected doc updates are separate. G1 remains formally
CLOSED/ACCEPTED while the overall documentation campaign stays open. The next formal documentation package remains G2 (IA skeleton),
but no G2 implementation is authorized yet and G2 is not accepted or started. The maintainer is currently asking for clarification of
the full G2 specification versus a minimal first implementation slice; immediate next action is to explain the full G2 objective/scope
and proposed bounded first slice for maintainer adjustment/approval. Required G6 advanced-indexing demos follow G2, while
device-conversion/linalg/device-capability documentation waits for runtime integration as appropriate.** See §13 and §16 for the
acceptance and trust-repair record; §14 and §15 preserve the implementation/validation history and commits `bac97ba6` and `7e88c4fc`.

Evidence base: three read-only API/linalg, book/README, and infrastructure/publication scout briefs, consolidated here with their
material source citations and live-host evidence, plus the small verifications in §2.2. This report is self-contained and needs no
auxiliary working file for traceability. Recorded observations and evidence-derived verdicts are distinct from **Proposal** items,
proposed actions and plans, explicit unknowns, and maintainer decisions. The decisions in §11.1 are the maintainer's own, recorded on
2026-12-17; no RSTSR implementation follows from recording them here.

## 1. Executive summary

- **Source.** The audit snapshot was `HEAD == origin/main == 3be5e4e095237fb44b789d3ed0d3520e3e025f1b` (PR #217, merged
  2026-12-17), clean; the audited book, README, policy, and CI paths were unchanged since the earlier `1034c73e` audit, so the scouts'
  file-level findings stand (§2). The accepted initial package is `bac97ba6`, cleanly rebased onto local baseline `bc55b5b4`; the
  accepted K/metadata follow-up adds `7e88c4fc`. Formal G1 acceptance closed on 2026-12-18 (§13, §16). RSTSR HEAD is now `39cecef0`
  (`docs: repair canonical reference claims`; the separate cheatsheet rebuild is `64150070`), clean, pinned to `bc55b5b4`, with four
  commits on top of it, ahead 4 and behind 3 of `origin/main`; no rebase, pull, push, or PR (§14 and §16).
- **Trust (audit snapshot).** 31 of 37 inventoried claims were stale or unknown at audit time; decisions D1–D8 (§11.1) change
  dispositions, not that evidence count (§5). Load-bearing: README "Full support of Python array API standard" (C01); `v0.3.5`
  labels and `version = "0.3"` snippets, live on both hosts (C11); a cheatsheet "unimplemented" section contradicted by current
  source (C08/C09); device statements predating 0.11 (C18/C21/C24/C25); invalid linalg call shapes (C27).
- **Version and publication.** Workspace `0.11.0-alpha.1`; crates.io newest `0.11.0-alpha.1` (2026-12-15), stable `0.10.4`; `main`
  is ahead of both (HIP merge `ea675cc`; PR #217). `rstsr-hip` is unpublished on crates.io and docs.rs. Book listings resolve to
  released stable (`>=0.7.9`, unlocked), so they cannot establish current-`main` behavior. Pages is canonical and live with stale
  labels; RTD is non-canonical, live, and its extensionless URLs 404; `/rstsr-book/` serves an external "moved" notice (§4). D1 sets
  touched-page labels and install text to `0.11.0-alpha.1`; D5 allows unversioned docs.rs links and temporarily broken URLs.
- **Evidence.** `runtime-CI` for Serial, Faer, OpenBLAS (plus context-gated arm64/macOS OpenBLAS, Accelerate, CPU DLPack);
  `host-CI-only` for CUDA and HIP; `compile-only` for no_std; MKL/BLIS/AOCL/KML are **not verified** (T4 manual channel; no complete
  records). No complete manual-evidence record exists; PR #217's counts are PR-level manual evidence missing host, backend version,
  date, and command (§7, §8). D4's backend wording is a maintainer statement, not a CI evidence claim.
- **Metadata.** All 13 EN and 13 ZH user pages carried only `rstsr_version: "0.3.5"` and `ai_generated: false`, rendering "Version
  v0.3.5 · AI usage No", while `book/readme.md:20` says most English pages are AI-translated; per-page truth is not
  reconstructible from git history alone (§6). D2 assumes future documents are AI-generated and removes `ai_generated` and
  `translated` rather than mapping them.
- **Next.** Formal G1 is CLOSED/ACCEPTED for the audited trust baseline, while the overall documentation campaign stays open. The
  lightweight bounded canonical documentation trust repair is COMPLETE and COMMITTED as `39cecef0` (`docs: repair canonical reference
  claims`): exactly the reviewed 9 files, 21 insertions and 19 deletions, with validation recorded and scope accepted by the main
  session after full-diff inspection. RSTSR is clean at HEAD `39cecef0` on `261217/docs-revamp`, with four commits on top of pinned
  local baseline `bc55b5b4`, ahead 4 and behind 3 of `origin/main`; no rebase, pull, push, or PR occurred. The next formal
  documentation package remains G2 (IA skeleton), but no G2 implementation is authorized yet and G2 is not accepted or started. The
  maintainer is currently asking for clarification of the full G2 specification versus a minimal first implementation slice;
  immediate next action is to explain the full G2 objective/scope and proposed bounded first slice for maintainer adjustment/approval.
  Required G6 advanced-indexing demos follow G2, while device-conversion, linalg, and device-capability documentation waits for
  runtime integration as appropriate. The maintainer explicitly wants no current rebase or `main` integration because CUDA behavior
  changes are ongoing; future `main` integration and affected doc updates are separate ([ROADMAP.md](ROADMAP.md)).

## 2. Baseline, method, and boundary

### 2.1 Source snapshot

| Item | Value | Evidence |
| --- | --- | --- |
| Branch / state | `261217/docs-revamp`, clean at audit | `git status --short --branch` |
| HEAD / `origin/main` | `3be5e4e095237fb44b789d3ed0d3520e3e025f1b` (PR #217 squash) | `git rev-parse HEAD origin/main` |
| State at G1 acceptance (2026-12-18) | `64150070` on `261217/docs-revamp`, clean at acceptance, pinned to local baseline `bc55b5b4e8efd75be1b99155d507ed85d8c31d7e`, ahead 3 and behind 3 of `origin/main`; no push or PR | commit and acceptance records (§13, §16; README status log) |
| G1 formal acceptance | CLOSED/ACCEPTED on 2026-12-18: `Accept G1. You are going to do the trust repair.`; covers audited trust baseline (`bac97ba6`, `7e88c4fc`), not entire campaign | maintainer instruction (§13, §16) |
| Trust repair committed (2026-12-18) | `39cecef0` (`docs: repair canonical reference claims`) on `261217/docs-revamp`, clean, exactly the reviewed 9 files (21 insertions and 19 deletions); pinned to `bc55b5b4`, ahead 4 and behind 3 of `origin/main`; no rebase/pull/push/PR; validation passed | README status log; §16 |
| Earlier audit base | `1034c73e618f697f800379491b0f395e35d7ddcf` (book/API scouts) | task [README.md](README.md) |
| Movement `1034c73e..3be5e4e0` | 30 files: `crates-device/rstsr-cuda/**`, `crates-device/rstsr-hip/{support.md,tests/README.md}`, `rstsr-blas-traits/device_impl/matmul.rs` | `git diff --name-only` |
| Path-scope guard | empty for `book`, `readme.md`, `rstsr/readme.md`, `.github`, `rstsr-agents` | same |
| Access date | 2026-12-17 (Asia/Shanghai), source and live hosts | scout briefs |

### 2.2 Method, limits, and verifications

- Static read-only audit; link breakage, routes, and navigation are source-derived, **not build-verified**. Live-host facts were
  accessed 2026-12-17 and are external observations, not policy. Second-pass crates.io/docs.rs fetches after PR #217 hit
  `ECONNRESET`; PR #217 has no publish or manifest change, so the earlier availability facts stand.
- No builds, tests, doctests, or book builds were run. Workflow presence is not semantic support; trait and test inventories are
  review seeds. Nothing here edits RSTSR or amends tracked policy.
- Verified for this report: HEAD and `origin/main` both `3be5e4e0…`, clean; the `1034c73e..3be5e4e0` file list matches §2.1 and is
  empty for the audited path families; `diff readme.md rstsr/readme.md` is empty (byte-identical); 13 EN and 13 ZH user pages
  exist; spot-checked `readme.md:23,33,37,39`, `book/readme.md:5,7,14,20`, `book/docs/fundamentals/00-installation.mdx:1-6,15-16`,
  `Cargo.toml:41-44`, `book/Cargo.toml:13-17`. The byte-identity of the two READMEs is a snapshot fact of the audited tree; D3 lifts
  it as a constraint.

## 3. Scope

**Audited.** 13 EN user pages (`book/docs`: `why-rstsr`, `warning`, `for-numpy`, `order-issue`, `numpy-cheatsheet`,
`fundamentals/index`, `fundamentals/00-installation` … `06-common_functions`) and their 13 ZH counterparts under
`book/i18n/zh-hans/docusaurus-plugin-content-docs/current`; crate-facing `rstsr/readme.md` (included by `rstsr/src/lib.rs:2`) with
the byte-identical root `readme.md`; `book/readme.md`; landing/config context (`book/src/pages/index.js` with a single CTA to
`/docs/fundamentals` and an empty `HomepageFeatures`; empty `main-markdown.mdx`). D3 authorizes a distinct crate-facing
`rstsr/readme.md`, so the two READMEs may diverge from here on; the audited state above is the snapshot they start from.

**Context only, not first-diff targets.** `book/dev/doc-guide.mdx` (metadata schema and render semantics),
`book/docusaurus.config.js`, `book/sidebars*.js`, theme `DocMeta`, i18n JSON, workflows, listings tests.

**Unaudited / deferred.** All `book/dev/*` (agent-workflow, dev-install, doc-guide, ffi-header-update, ADR symlinks) and
`book/blog/*` EN+ZH; i18n JSON; Docusaurus components; other READMEs (`rstsr-core`, `rstsr-common`,
`rstsr-common/src/layout`, `rstsr-dtype-traits`, device crates, `rstsr-faer-py/binding/{readme.md,PYPI-README.md}`, the last read
only as evidence for C01/C15); rustdoc pages and docstrings (`rstsr/src/docs/*`, `rstsr-core/src/docs/*`,
`rstsr/notes_to_api_doc.md`); tracked policy, skills, ADRs, CI workflows, and Cargo manifests (read as evidence, no edits
proposed).

## 4. Source, version, docs.rs, and publication baseline

### 4.1 Versions and releases

| Item | Value | Evidence |
| --- | --- | --- |
| Workspace | `0.11.0-alpha.1`, edition 2021, MSRV 1.82.0 | `Cargo.toml:41-44` |
| Toolchain | `nightly`; CI overrides to `stable` | `rust-toolchain.toml:1-2`; `tier1-core.yml:16-17`; `book-listings.yml:15-17` |
| crates.io `rstsr` / `rstsr-core` | newest `0.11.0-alpha.1` (2026-12-15), max stable/default `0.10.4`; 50 versions for `rstsr` | `https://crates.io/api/v1/crates/rstsr`, `.../rstsr-core` |
| crates.io `rstsr-hip` | HTTP 404 — **unpublished** | `https://crates.io/api/v1/crates/rstsr-hip` |
| `main` vs releases | `main` is ahead of both published versions (HIP merge `ea675cc`, 2026-12-16; PR #217) | `CHANGELOG.md:3`; §8 |
| Book workspace | separate workspace, `version = "0.0.0"`, excluded from root | `Cargo.toml:37-39`; `book/Cargo.toml:1-17` |

### 4.2 Book and listings target

`book/Cargo.toml:13-17` pins `rstsr`, `rstsr-openblas`, `rstsr-linalg-traits`, `rstsr-blas-traits`, `rstsr-core` at `>=0.7.9` from
crates.io, with no path dependency and no tracked lockfile. Unlocked `>=0.7.9` resolves to the latest stable (`0.10.4`) and excludes
prereleases, including `0.11.0-alpha.1`; `book/readme.md:5,14` says listings compile against released crates. Listings are
therefore released-crate evidence, not current-`main` evidence. D1 sets touched-page labels and install text to `0.11.0-alpha.1`;
the listings target stays a later decision ([CHARTER.md](CHARTER.md) §11.3), so the book must not imply that its listings were run
against current `main`.

### 4.3 docs.rs build scope

`rstsr` docs.rs features are `default,openblas,linalg,sci,tblis,dlpack` with `--cfg docsrs`, private items, and a KaTeX header —
**no CUDA/HIP** (`rstsr/Cargo.toml:137-141`), so the docs.rs-built `rstsr` surface is OpenBLAS + Faer + Serial only.
`rstsr-core` uses `default` (`rstsr-core/Cargo.toml:81-83`); `rstsr-cuda` (`docs` = cuda-12060, `docs+cutensor`) and `rstsr-hip`
(`docs` = hiprc/rocm-07140, `docs+hiptensor`) carry metadata (`rstsr-cuda/Cargo.toml:47-49,123-124`;
`rstsr-hip/Cargo.toml:50-52,62-63`); CPU device crates have no docs.rs metadata and use defaults. Those defaults are
`linalg,openmp` for OpenBLAS (`rstsr-openblas/Cargo.toml:33-42`) and `linalg` for MKL/BLIS/AOCL/KML/Accelerate
(`rstsr-{mkl,blis,aocl,kml,accelerate}/Cargo.toml:30-35`). docs.rs lists only `x86_64-unknown-linux-gnu`.

### 4.4 Publication hosts and live facts (accessed 2026-12-17)

| Host / URL | Observed fact | Label |
| --- | --- | --- |
| `https://restgroup.github.io/rstsr/` | Live 200, en + zh-hans, clean URLs work; installation page renders "Version v0.3.5 · AI usage No" and `rstsr = { version = "0.3" }` | Canonical, live, stale label |
| `https://rstsr-book.readthedocs.io/` → `/latest/` | Live 200; renders "Version v0.3.5" | Non-canonical mirror, live |
| RTD clean URLs | `/latest/docs/fundamentals/installation`, `/latest/docs/why-rstsr`, `/latest/dev/dev-install`, `/latest/blog/` → 404; `.html` forms → 200; sitemap advertises clean URLs | Broken extensionless navigation |
| `https://restgroup.github.io/rstsr-book/` | Static "documentation has moved" notice; source repo `RESTGroup/rstsr-book` archived | Legacy external redirect, maintainer-owned |
| `https://docs.rs/crate/rstsr/latest` | Resolves to **0.10.4** (2026-11-17); published README links legacy `/rstsr-book/` and calls CUDA/HIP future work | `/latest` = stable, stale vs `main` |
| `https://docs.rs/rstsr/0.11.0-alpha.1/rstsr/` | 200 with pre-release banner; features include `cuda*`, `accelerate`, **no `hip`/`hiptensor`** | Exact 0.11 docs exist, pre-date HIP |
| `https://docs.rs/crate/rstsr-hip/latest`, `/0.11.0-alpha.1` | 404 "no such crate" | **HIP docs unavailable**; Cargo metadata inert |
| `docs.rs` `rstsr-cuda`, `rstsr-accelerate` | Only `0.11.0-alpha.1`; `/latest` points to the pre-release | Pre-release-only crates |
| CPU device crates on docs.rs | `openblas`/`mkl` `/latest` = 0.10.4; exact `0.11.0-alpha.1` pages exist for openblas, mkl, blis, aocl, kml | Same split |
| GitHub repo / Pages API | `has_pages: true`, `homepage: https://docs.rs/rstsr`, default branch `main`; Pages API 404 unauthenticated | Pages source/enforcement **unknown** |
| Pages deployment | `book-pages` latest run #8 at `ea675cc`, success 2026-12-16T07:49:45Z–07:52:10Z, 8 runs total; no book-tree change since | Deployed book matches pinned tree |
| RTD project API | public; `default_version: latest`; `stable` inactive; 56 versions; latest build at `3be5e4e0` (`36720593`, 2026-12-17T07:46:54–07:48:30Z, success) | Non-canonical; settings maintainer-only |
| Repo config | Pages env `RSTSR_DOCS_URL=https://restgroup.github.io`, base `/rstsr/` (`book-pages.yml:40-55`); RTD base `/latest/` (`readthedocs.yaml:1-17`); `trailingSlash:false`, `onBrokenLinks:'throw'`, markdown links **warn** (`docusaurus.config.js:62-70`) | Config facts |

### 4.5 Version and link mismatches carried into G1

The published alpha pre-dates HIP, so current README HIP claims are unreleased relative to both published versions. Source uses
`/latest` docs.rs links at `readme.md:23,37` and `rstsr-core/src/docs/lib.md:16-17`, which resolve to 0.10.4, and the published
0.10.4 README links legacy `https://restgroup.github.io/rstsr-book/` while `readme.md:13` and the 0.11.0-alpha.1 rustdoc link
`https://restgroup.github.io/rstsr/`. Under D5 the earlier exact-version / no-`/latest` rule is superseded for this campaign:
unversioned docs.rs links and temporarily broken URLs are allowed, so these are recorded rather than repaired. Book labels said
0.3.5/0.3 while listings resolve to ~0.10.4; D1 now sets touched-page labels to `0.11.0-alpha.1`.

## 5. Claim inventory (C01–C37)

IDs are the book scout's; locations are repo-relative, with `EN/` = `book/docs` and `ZH/` =
`book/i18n/zh-hans/docusaurus-plugin-content-docs/current`. Every stale or unknown claim keeps its exact location, proposed action,
and gate. Material source evidence is inline in each row or its cited section; the scout findings are consolidated here rather than
dependent on auxiliary working files. Dispositions incorporate D1–D8 (§11.1); the 31-of-37 stale/unknown count remains the audit
snapshot.

### 5.1 Verified true in current source (keep)

| ID | Location | Claim | Evidence | Note |
| --- | --- | --- | --- | --- |
| C03 | `EN/why-rstsr.mdx:22`; `EN/fundamentals/06-common_functions.mdx:14` | "most crucial features"; "most functions required by the Python Array API have been implemented" | `array_api_standard.md` mostly Y, elementwise covered (`:1-110`); linalg extension 25 Y (`array_api_standard_extension.md:1-30`) | Keep; optionally link the fulfillment page |
| C14 | `readme.md:32,53-56,60-87` | CUDA/HIP availability, feature pins, HIP Rust 1.88, ROCm 10.2 / HIP 7.17 config | match `rstsr-hip/readme.md`, `support.md:19`, `rstsr-cuda` docs | Keep; docs.rs facade build omits cuda/hip |
| C17 | `book/readme.md:5,14` | published at `restgroup.github.io/rstsr`; listings test released crates | `docusaurus.config.js:17-18`; `book-pages.yml:53-54`; `book/Cargo.toml:13-17`; RTD non-canonical (`readthedocs.yaml:14`) | True in source; live state in §4.4 |
| C23 | `EN/for-numpy.mdx:44` | in-place overwrite only on BLAS | Faer impls (`faer_impl/eigh.rs:248-300`) lack `TensorMut`; BLAS mutable impls `blas_impl/eigh.rs:174-215` | Keep; verify CUDA/HIP before broadening |
| C29 | `EN/numpy-cheatsheet.mdx:456-459` | default UPLO: row-major `Lower`, column-major `Upper` | `faer_impl/eigh.rs:21-24`; `blas_impl/eigh.rs:164-166` | Keep; do not force unconditional `L` |
| C34 | spot checks | tuple index up to 10; `MIN/MAX_PRINT`; openmp default since v0.8.0; no random init; OpenBLAS matrix | `axis_index.rs:180-383`; `format_tensor.rs:5-6`; `rstsr-openblas/Cargo.toml:34`; `CHANGELOG.md:711-716` | Keep |

### 5.2 Stale or unknown claims requiring action

| ID | Location | Verdict | Proposed action | Gate |
| --- | --- | --- | --- | --- |
| C01 | `readme.md:39` (= `rstsr/readme.md:39`) | stale, key | Qualify "Full support of Python array API standard" to the implemented subset (`array_api_standard.md:120,129,192,199-201`); link the fulfillment page — unversioned docs.rs links are allowed under D5, so no exact-version target is required; describe `rstsr-faer-py` as a conformance harness (`PYPI-README.md:5-22`: "Not for real use") | Initial package (A, in whichever README still carries it after the D3 split) |
| C02 | `readme.md:33` | stale | Drop "Full support" for fancy indexing; state limits (`array_api_standard.md:199-201`: 0-d bool rejected, grouped index tuples unsupported; `take` is P at `:192`) | First diff |
| C04 | `readme.md:147-149` | stale | Update or remove the near-future list (`rstsr-sci-traits/src/lib.rs:10-11` has only distance/integrate; linalg extension complete at `array_api_standard_extension.md:1-30`; plugins are tblis and cpu-dlpack; no FFT/HDF5 crate in `Cargo.toml:3-37`) | First diff, low priority |
| C05 | `EN/fundamentals/00-installation.mdx:93-107` | stale | Fix the library map using `Cargo.toml:3-37` (add `rstsr-sci-traits`, remove nonexistent `rstsr-hdf5`, drop "primary backend under development"); point to the README device table | First diff |
| C06 | `EN/fundamentals/00-installation.mdx:114-115` | stale | Remove or rephrase the prelude caveat (`rstsr/src/prelude.rs:47,57` re-exports Accelerate and OpenBLAS) | First diff |
| C07 | `EN/fundamentals/00-installation.mdx:123-133` | stale | State representative features from `rstsr/Cargo.toml:39-135` and link docs.rs/Cargo for the full set; do not duplicate the manifest | First diff |
| C08 | `EN/numpy-cheatsheet.mdx:510-518` | stale, key | Replace "Unimplemented Important Operations" with accurate current limitations and links; current evidence includes advanced indexing (`array_indexing.rs:1-6`), sorting (`sorting.rs:163,357`), concat/stack/repeat/roll (`creation_from_tensor.rs:805,1410`; `repeat.rs:472`; `roll.rs:530`), and BLAS-only `expm`/`logm` (`blas_impl/expm.rs`, `blas_impl/logm.rs`); note canonical spelling `concat` | Separate package K (D8) |
| C09 | `EN/numpy-cheatsheet.mdx:338-340` | stale | Update `stack`/`concat`/`repeat`/`roll` status (`creation_from_tensor.rs:805,1410`; `repeat.rs:472`; `roll.rs:530`) | Separate package K (D8) |
| C10 | `EN/numpy-cheatsheet.mdx:431` | stale | Update the reduction list (`nanargmin/max`, `count_nonzero`, `all`, `any`, cumulative families; `reduction.rs:3-6,25`) or link rustdoc | Separate package K (D8) |
| C11 | `book/readme.md:7`; all 13 pages' `rstsr_version: "0.3.5"`; `00-installation.mdx:15-16`; `numpy-cheatsheet.mdx:25`; `00-installation.mdx:163` | stale, key | Use `0.11.0-alpha.1` (D1) for touched-page `rstsr_version` and install/dependency text, with valid prerelease requirement text; update snippets and metadata together | Initial package (B, F, L) |
| C12 | `readme.md:184-187` | stale | Add `rstsr-cpu-dlpack` (Rust 1.88, `crates-interop/rstsr-cpu-dlpack/Cargo.toml:5-6`) to the MSRV list; keep faer 1.84.1 pending a toolchain check | First diff |
| C13 | `readme.md:41-51` | stale | Add an Apple Accelerate row to the device table (`rstsr/src/prelude.rs:47`; `rstsr/Cargo.toml:30,59`) | First diff |
| C15 | `readme.md:191-196` | stale / publication | Agent section renders in crate rustdoc (`rstsr/src/lib.rs:2`); relative `rstsr-agents/` links do not resolve on docs.rs; `PYPI-README.md:1-4` must be re-copied on any README change | Initial package (A): introduce a distinct crate-facing `rstsr/readme.md` so the agent-only section need not render on docs.rs (D3); coordinate the `PYPI-README.md` re-copy in the implementation plan |
| C16 | `readme.md:14,23,37`; `docusaurus.config.js:234-236`; `EN/fundamentals/00-installation.mdx:106,166`; `ZH/fundamentals/00-installation.mdx:105,163`; `rstsr-core/src/docs/lib.md:16-17` | stale vs the earlier rule; tolerated now | No repair: D5 allows unversioned docs.rs links and broken URLs on this issue, superseding the exact-version / no-`/latest` rule for this campaign | None — tolerated (D5) |
| C18 | `EN/why-rstsr.mdx:64` | stale | Rewrite to current public classes and backends (8 device crates; `rstsr/src/prelude.rs:24-57`); link the README device table | First diff |
| C19 | `EN/warning.mdx:18` | stale | Remove the dated commitment ("before 2026") and the GPU-future sentence; keep the opinion framing | First diff |
| C20 | `EN/warning.mdx:29` | decided (D4) | Rewrite to the maintainer's statement: BLAS backends share very similar code and are under active development; OpenBLAS is the most consistently CI-tested; Accelerate/MKL/AOCL are also well tested; BLIS/KML should work but are lower-tier maintenance. Label it maintainer-provided, not CI evidence | Initial package (D) |
| C21 | `EN/for-numpy.mdx:37` | stale | Replace the two-device list with current public classes; where concrete types are named, use the exact `readme.md:43-51` spellings `DeviceCpuSerial`, `DeviceFaer`, `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`, `DeviceKML`, `DeviceCuda`, `DeviceHip`, and add `DeviceAccelerate` consistently with C13; link the README table | First diff |
| C22 | `EN/for-numpy.mdx:43` | stale; wording accepted (D6) | Correct the footnote with the accepted wording: generalized `eigh` tuples exist on BLAS, Faer, and CUDA/shared HIP (`blas_impl/eigh.rs:227-289`; `faer_impl/eigh.rs:74-124,311-356`; `crates-device/rstsr-cuda/src/linalg/func_impl/eigh.rs:236-297`), and the `EighArgs` builder exists on BLAS and CUDA/shared HIP but not Faer; plan the G3 rustdoc sync of `array_api_standard_extension.md:37-40` and `cheatsheet_linalg.md:217` | Initial package (E); rustdoc sync G3 |
| C24 | `EN/fundamentals/02-structure_and_ownership.mdx:50-52,112-113` | stale | Update the device list; qualify CPU-only statements with 0.11 host-gather scope (1-D only, `ownership_conversion.rs:603-637,692-710`) and `to_raw` behavior | First diff |
| C25 | `EN/fundamentals/03-tensor_rust_conversion.mdx:18,24,40` | stale | Rescope the CPU-only statement; link existing API entry pages (`rstsr/src/lib.rs:22-70`), unversioned links allowed under D5; qualify host-gather and 1-D limits (`ownership_conversion.rs:603-637`) | Initial package (H) |
| C26 | `EN/fundamentals/05-arithmetics_and_broadcasting.mdx:16` | stale, low | Narrow to "examples assume row-major; broadcasting differs in column-major" (`EN/order-issue.mdx:88-120`) | Initial package (M), required before G1 closure unless the scope is amended |
| C27 | `EN/fundamentals/06-common_functions.mdx:148-149` | stale | Fix invalid call shapes to `eigh((&a, &b))` and `solve_triangular((&a, &b, Lower))` (`blas_impl/eigh.rs:227-289`; `blas_impl/solve_triangular.rs:43-121`); `:150` `eigh(a.view_mut())` is valid on BLAS | First diff (EN+ZH) |
| C28 | `EN/fundamentals/06-common_functions.mdx:147,152` | stale | Rewrite the backend caveat with the current device/capability split (BLAS-only matrix functions remain at `array_api_standard_extension.md:59-70`) | First diff |
| C30 | `EN/numpy-cheatsheet.mdx:453` | stale; wording accepted (D6) | Correct the generalized-eigenvalue claim with the accepted wording (BLAS, Faer, CUDA/shared HIP); keep the fewer-overloads sentence for Faer (no Faer `EighArgs` builder, no mutable eigh) | Separate package K (D8) |
| C31 | `EN/numpy-cheatsheet.mdx:251-252` | stale | Rewrite with supported advanced-indexing forms and documented limits (`array_indexing.rs:1-6`; `array_api_standard.md:199-201`); a rustdoc link may be unversioned under D5 | Separate package K (D8) |
| C32 | `EN/fundamentals/04-indexing.mdx:38-42` | stale | Replace the "not implemented" paragraph using the C31 evidence; retain the "advanced indexing may copy" caution where still true; a rustdoc link may be unversioned under D5 | Initial package (I) |
| C33 | `EN/numpy-cheatsheet.mdx:69`; `ZH/numpy-cheatsheet.mdx:69` | false | "Byte offset" → "element offset" (`layoutbase.rs:48-60`); ZH "位差" should say elements | Separate package K (D8) |
| C35 | `EN/fundamentals/02-structure_and_ownership.mdx:95` (+ZH `:80`); `EN/numpy-cheatsheet.mdx:84` (+ZH `:84`) | stale links | Retarget to `01-tensor_creation` and `03-tensor_rust_conversion` | `02` half: first diff (EN+ZH); cheatsheet half: group K (D8) |
| C36 | `EN/why-rstsr.mdx:89,91,105` | stale, low | Fix the forward sentence and stray `。`; title/label alignment is G2 (do not change the slug) | If touched; label G2 |
| C37 | `EN/why-rstsr.mdx:29`; `readme.md:34-37` | **unknown**; left in place (D7) | No change: the existing performance sentences stay, benchmarks come later and are outside this documentation revamp, and no new benchmark claim is added | None — left in place (D7) |

### 5.3 Dispositions after D1–D8, and historical re-check

- **Initial package (groups A–J, L, M):** C01, C02, C04, C05, C06, C07, C11, C12, C13, C15, C18, C19, C20, C21, C22, C24, C25,
  C26, C27, C28, C32, and C35's `02` half; C36 joins if its page is touched. No row in this set waits on a maintainer decision.
- **Separate follow-up package K (D8):** C08, C09, C10, C30, C31, C33, and C35's cheatsheet half — all in `numpy-cheatsheet`.
- **No repair row:** C16 (D5, unversioned and temporarily broken links tolerated) and C37 (D7, performance sentences left in
  place).
- **Later stages:** C22's rustdoc counterpart and the `cheatsheet_linalg.md:217` builder note (G3, planned under D6), and C36's
  label alignment (G2).
- **G1 closure across the split (D8):** accepting the K split does not close G1. K, C26, and every other in-scope row need
  accepted trust-repair change(s), or an explicit audited-scope amendment, before the gate can pass.
- **Charter §5.3 leads re-check.** C01 and C11 hold on current source. The book makes no claim about leading batch axis, order-neutral
  eigenvalue notation, complex-diagonal behavior, eigenvector non-uniqueness, or `eig_type` validation; those are G3/rustdoc
  content gaps. The NumPy `UPLO` lead is already correct for RSTSR (C29); no false SciPy scope or driver claim was found.

## 6. Metadata, provenance, and translation

**Schema and rendering (context).** `book/dev/doc-guide.mdx:43-55` defines optional `rstsr_meta` fields `date`, `rstsr_version`,
`ai_generated` (`true`/`false`/`partial`/`translated`), `translated` (`en`/`zh-hans`), `reviewed` (`true`/`false`/`partial`);
`:57-62` says `sidebar_label`/`sidebar_position` "must be included" and `date`/`rstsr_version` are recommended; `:166-168` repeats
the header requirement and a warning-free build. `book/src/theme/DocItem/Layout/DocMeta/index.js:114-173` reads `rstsr_meta` with
top-level fallbacks, renders the version as `v…`, shows an AI badge whenever set (`true`→Yes, `false`→No, `partial`→Partial,
`translated`→localized pill), and omits absent fields — so every current user page renders "Version v0.3.5 · AI usage No" with no
date or review state.

**Audited facts.** All 13 EN and 13 ZH user pages carry only `rstsr_version: "0.3.5"` and `ai_generated: false` (root EN pages
`:4-6`; `fundamentals/index.mdx:4-6`; `fundamentals/00`–`06:3-5`; same in ZH). `book/readme.md:7` states v0.3.5; `:20` says most
English documents and some Chinese ones are AI-translated with DeepSeek assistance and that some have not been double-checked.

**Inconsistencies and unknowns.** (1) Version 0.3.5 everywhere versus workspace `0.11.0-alpha.1`, stable 0.10.4, book deps
`>=0.7.9`. (2) AI provenance: all pages say `false` while `book/readme.md:20` says most English pages are AI-translated, and an
agent edit counts as an AI edit; per-page truth cannot be reconstructed from git history alone (the book was imported as a
subtree). (3) Translations: no ZH page records `translated`, which the guide requires alongside `ai_generated: translated` (or
`partial`); provenance is unrecorded, not proven human. (4) Guide compliance: no user page has `date`, and `fundamentals/00`–`06`
lack `sidebar_label`/`sidebar_position`; sidebar order must not change silently. (5) The audited pages contain no generated tables,
so no generated-table badge question arises here.

**Decision D2 — provenance metadata.** Future documents are assumed AI-generated. `ai_generated` and `translated` are removed from
touched pages rather than mapped per page, and no new provenance tracking system is built; an existing `reviewed` field may stay
only when truthful, and agent review is not human review. Removing the fields also removes the rendered "AI usage No" badge, since
the renderer omits absent fields. Translation parity itself stays mandatory; D2 removes only the provenance field. The tracked
`book/dev/doc-guide.mdx` amendment remains a separate later change.

**Metadata action on touched pages (D1, D2).** Set `date` and `rstsr_version: "0.11.0-alpha.1"`; remove `ai_generated` and
`translated`; keep `reviewed` only when truthful; add no per-page mapping and no new tracking. Untouched pages keep their current
values unless a separately reviewed sweep is approved.

**EN→zh-hans mapping.** 13/13 pages map 1:1 to `ZH/<same relative path>` with no missing counterpart; all `file=`/`anchor=`
listing anchors match (100 unique EN anchors matched by 100 anchors in `book/listings/features-default/tests`). Stale claims
mirror at `ZH/why-rstsr.mdx:65`; `ZH/warning.mdx:11,22`; `ZH/for-numpy.mdx:37,43-44`;
`ZH/fundamentals/00-installation.mdx:15,68,92-100,114`; `ZH/fundamentals/02-structure_and_ownership.mdx:43,95`; `03:16,22,38`;
`04:34`; `06:147-152`; `ZH/numpy-cheatsheet.mdx:25,69,255,341-343,434,453,516-521`. Minor drift exists (ZH `00:68` says the
library code "is only prelude.rs" while EN `:69` says "primarily"; ZH `02` has an extra `strong_count` sentence). Parity is
review-enforced; no automated parity check is wired ([CHARTER.md](CHARTER.md) §5.2).

**Deferred dev/blog/ADR evidence.** ZH dev has 3 pages (agent-workflow, dev-install, doc-guide) and no `ffi-header-update`; ZH
ADRs cover 0000, 0001, 0003, 0004, 0007 (+ deprecated 0002) against 18 EN ADRs; blogs map 3/3. Dev metadata varies
(`agent-workflow` 0.10.4/true/reviewed; `dev-install` 0.10.4; `doc-guide` 0.7.9; `ffi-header-update` 0.7.9, no ZH). The third blog
post disagrees with itself: EN frontmatter `date: 2026-10-17` versus `rstsr_meta.date: 2026-10-16`; ZH `date: 2026-10-15` versus
meta `2026-10-17`. User-page provenance must not be inferred from these.

## 7. CI and evidence matrix

| Surface / device | What runs | Evidence class | Gaps / unknowns |
| --- | --- | --- | --- |
| Book site build | `book-pages.yml:31-78`: ADR-symlink check, Node 22, `npm ci`, `npm run build`, deploy; push `main` + dispatch | Publication build | **PR CI does not build the book**; wiring deferred ([CHARTER.md](CHARTER.md) §11.4) |
| Book listings | `book-listings.yml:20-34`: Ubuntu, OpenBLAS, `RUSTUP_TOOLCHAIN=stable`, `RSTSR_DEV=1`, `cargo test` in `book/` on PR + push | Runtime test of released-crate listings | Resolved stable (~0.10.4), not `main` |
| Serial | `tier1-core.yml:20-74`: lib, col-major lib, integration entries, faer entry, core doctests | `runtime-CI` | Default/faer configurations only |
| Faer | `tier1-core.yml:20-30,56-64`; `tier1-linalg-traits.yml:43`; `tier1-facade.yml:29,34` | `runtime-CI` | Facade job is not proof of other backends |
| OpenBLAS | `tier1-openblas.yml:20-97` (Ubuntu 24.04, OpenMP and pthread); `tier2-openblas-arm.yml:21-124` (arm64 Linux, macOS 15 arm64) | `runtime-CI`; arm64/macOS context-gated | Gated on push `main` or `ci:full` |
| Accelerate | `tier2-accelerate.yml:1-87`: macOS 15 arm64, LP64/ILP64/dynamic loading | `runtime-CI`, context-gated | `rules/testing.md:81-94` does not list this workflow |
| MKL, BLIS, AOCL, KML | No workflow; T4 manual channel per `testing.md:92-94` | **not verified** (T4 manual channel; no records) | No dated/commit/command records; docs.rs builds are compile evidence |
| CUDA | `tier3-cuda.yml:1-83`: Ubuntu host, `--lib`, doctests (compile/skip), `--all-targets --no-run`, facade wiring, cfg pin checks; **no GPU runner** | `host-CI-only` | Hardware runs manual on a rented GPU (`testing.md:158-162`) |
| HIP | `tier3-hip.yml:1-118`: Ubuntu host, lib/linalg tests, doctests, all-target compile, facade `hip`/`cuda+hip`, cfg checks, `hiprc v0.2.1`, MSRV 1.88; **no GPU runner** | `host-CI-only` | Hardware evidence is prose (`hip/tests/README.md:27-52`; `support.md:381-390`) |
| no_std | `tier3-no-std.yml:17-41`: compile checks | `compile-only` | Not runtime |
| CPU DLPack | `tier2-cpu-dlpack.yml:20-37`: default, col-major, facade `dlpack` | `runtime-CI` for interop, context-gated | Runs on push `main` or `ci:full`; not a device class |

Triggers: tier-1 every PR + push `main`; tier-2 push `main` + PR with `ci:full`; tier-3 CUDA/HIP every PR + push `main`;
`tier3-no-std` push + dispatch; `tier3-faer-py-wheel` dispatch only; clippy/fmt every PR.

**Manual evidence.** No structured record exists in tracked files. Prose only: HIP "two AMD Radeon RX 9070 (`gfx1201`) on ROCm
core 10.2 / HIP 7.17.26434" (`hip/support.md:23-30`; `readme.md:75-76`) with no date, commit, or command; CUDA "hardware tests
run on a rented GPU, not in CI" (`testing.md:160`) with the `RSTSR_CUDA_TWO_GPU_PASS` marker (`rstsr-cuda/tests/README.md:99`).
Required fields are host/device, backend version, date, commit, and command ([CHARTER.md](CHARTER.md) §5.1); until recorded, these
stay incomplete `runtime-manual` or `not verified`, not publishable support facts.

**Reading rules.** Workflow presence is not semantic support; compile-only and host-CI-only evidence is not runtime verification;
a class row must never imply the strongest evidence for every backend; README GPU claims must not be presented as
runtime-verified. D4's backend statement (§11.1) is maintainer-provided wording for the book page; it does not change these evidence
classes, and no runtime records are inferred from it.

## 8. PR #217 delta

**Scope and verification.** PR [#217](https://github.com/RESTGroup/rstsr/pull/217) ("rstsr-cuda (feat): extend matmul and cross
layout coverage") merged 2026-12-17T07:46:52Z as squash `3be5e4e0…` from head `c9c4bfa5…`; 30 files, +3438/−208, confined to
`crates-device/rstsr-cuda/**`, `crates-device/rstsr-hip/{support.md,tests/README.md}` (plus HIP shared-source symlinks), and
`rstsr-blas-traits/device_impl/matmul.rs`. The scope guard over `book/`, readmes, `.github/`, `rstsr-agents/`, manifests, and
`CHANGELOG.md` is empty, and there is no release or publish. No code review is performed here and no book edit is required.

**Current-`main` contract and notice facts (device sources and docs, not book claims).**

| # | Fact | Where |
| --- | --- | --- |
| 1 | One-time per-backend stderr notice for mixed-dtype naive matmul, once per backend crate per process, only after a naive route succeeds; CUDA + HIP + all six CPU BLAS crates, not Serial/Faer/no_std | `matmul/doc.md:303-337`; `matmul/hip-doc.md:12-21`; `rstsr-blas-traits/device_impl/matmul.rs:17-123`; `matmul/notice.rs:26-81`; `hip/support.md:155-163` |
| 2 | CUDA/HIP matmul dtype validity and precedence: complex→non-complex `InvalidValue`, `bool` unsupported, validation before empty return/resolution/rules; order geometry → dtype → empty → rules → drivers | `matmul/doc.md:269-291`; `matmul/inner.rs`; `compute_mode.rs:734-741`; `device.rs:468-472` |
| 3 | No batch-rank cap for naive CUDA/HIP matmul: rank >16, extent > `i32::MAX`, or grid above block cap take a grid-stride fallback; only shape/count overflow is `InvalidLayout` | `matmul/doc.md:292-301`; `rstsr-cuda/src/lib.rs:166-180`; `device.rs:413-418` |
| 4 | `cross`/`cross_f` rank-generic fallback (negative strides, broadcasting, offsets); direct `DeviceCrossAPI::cross` assumes non-aliasing output with nonzero stride on the size-3 axis | `rstsr-cuda/src/lib.rs:122-128`; `linalg/cross.rs`; `cuda/tests/README.md:82-87` |
| 5 | Negative-stride `einsum`/`tensordot`: documentation clarification only — no dedicated materialization, descriptor refusal → rule decline, `cutensor_wrap` `InvalidValue`, entries normally `UnImplemented`; the false "Rust layouts never carry negative strides" claim is removed | `einsum/doc.md:170-174,335-354,406-427`; `einsum/tensor.rs:9-18,142-148`; `einsum/tensordot.rs:9-16,171-178`; `einsum/hip-doc.md:11-20` |
| 6 | `hypot`/`hypotf` use vendor libdevice/libm with no parity claim; measured differences at CUDA 13.4 / RTX 5070 Laptop vs NumPy 2.4.6 + glibc 2.43; complex `sign` follows CPU `ExtNum::ext_sign`, not NumPy's infinity/NaN branches | `rstsr-cuda/src/lib.rs:43-70`; `cuda/tests/README.md:324-347`; `hip/support.md:114`; `hip/tests/README.md:98-103` |
| 7 | `OpRem` guards: complex→non-complex and mixed integer/float refuse with named `InvalidValue`, including empty inputs and assign/consume forms; valid mixed complex widths and real/int→complex remain | `rstsr-cuda/src/lib.rs:104-109`; `kernels/exprs.rs:95-101`; `kernels_ops.rs:232`; `cuda/tests/README.md:292-301` |

**Evidence status.** Merged source docs and tests establish these as current-`main` behavior. Hardware validation exists only as
PR-level counts (CPU serial/Faer 733 each; OpenBLAS release 1172; CUDA 371 lib, 448 develop, 422 row, 244 linalg, 27 doc; AMD HIP
361 lib, 361 develop, 422 row, 14 doc; "all device tests ran serially") plus PR URL, exact head, merge commit, and merge timestamp.
Missing per the retained record fields: per-target host/device and backend versions, per-run dates, reproduction commands, and
committed logs; CUDA run commands use `CUDARC_CUDA_VERSION=12060` while the measured `hypot` note cites CUDA 13.4. No new
manual-evidence structure and no new CI tier were added. For G1: record these as device-behavior conditions, do not convert partial
evidence into `runtime-CI`, aggregate "supported", or parity claims.

## 9. G3 API/reference leads (outside the first diff)

**Starting state.** `rt::linalg::eigh`/`eigvalsh` are macro-generated in `rstsr-linalg-traits/src/traits_def.rs`
(`#[duplicate_item]` blocks at `:9-59`, `:61-107`, `:109-158`; template rows at `:18,20,70,72,118,120`) with **no authored
rustdoc** and no `include_str!` in that crate. `EighResult` (`:318-333`) and most of `EighArgs_` (`:335-360`) are undocumented.
`EighArgs` is a derived-builder alias (`:363`) and 2-D only; builder support exists on BLAS and CUDA/shared HIP, not Faer
(`blas_impl/eigh.rs:297-321`; `crates-device/rstsr-cuda/src/linalg/func_impl/eigh.rs:303-327`, shared by HIP). Thus the `EighArgs`
part of `rstsr/src/docs/cheatsheet_linalg.md:217` saying builders are "BLAS-only" is a **stale G3 sync lead**. Generalized `eigh`
tuples exist on BLAS, Faer, and CUDA/shared HIP (`blas_impl/eigh.rs:227-289`; `faer_impl/eigh.rs:311-356`; CUDA
`func_impl/eigh.rs:236-297`); generalized `eigvalsh` tuples exist on BLAS but not Faer. No `doc_draft` twin exists for these
operations. Device crates symlink
`blas_impl/eigh.rs` as `linalg_auto_impl/eigh.rs`, so helper docs surface in device-crate rustdoc, which current policy does not
bind. G3 must author against this surface; nothing is imported from the archived branch. D6 accepts the corrected generalized-eigh
/ `EighArgs` wording recorded in C22 and C30 and plans the G3 rustdoc sync of `array_api_standard_extension.md:37-40` and
`cheatsheet_linalg.md:217`; no maintainer decision remains for it.

| Lead | Verdict on current source | Where it belongs |
| --- | --- | --- |
| Leading (not trailing) batch axis | True **only under RowMajor**; ColMajor tests use `[n,n,3]` (`stack.rs:1-6`; `blas_impl/eigh.rs:6-9`; `func_f64/eigh.rs:73-79,104-123`) | G3: order-qualified wording |
| Order-neutral eigenvalue/eigenvector indexing | Verified order-dependent: `[batch, M]` / `[M, batch]` (`func_f64/eigh.rs:78-79,122-123`); cheatsheet assumes RowMajor (`cheatsheet_linalg.md:17`) | G3 |
| `eig_type` validation scope | Partly verified: ignored by standard calls; generalized tuple entries validate `1..=3`; the direct `EighArgs` path passes it to the driver without an RSTSR pre-check (`ref_impl_blas.rs:117-163`; `sygvd.rs:35,48-82`) | G3: qualify; flag the builder path for semantic review |
| NumPy `UPLO` default | Verified: NumPy 2.5.2 fixes `UPLO='L'` (`numpy/linalg/_linalg.py:1514`); RSTSR defaults by device order (`blas_impl/eigh.rs:164-166`; `faer_impl/eigh.rs:21-24`) | G3: defaults do not coincide |
| Eigenvector non-uniqueness | Numerical caution verified (sign/phase-invariant fingerprints); no cross-hardware measurement exists | G3: brief statement, no hardware claims |
| Complex diagonal / HIP canonicalization | HIP verified (`rstsr-cuda/src/kernels/eigh.rs:1-9`; `rstsr-hip/src/lib.rs:22-25`; `hip/support.md:264-273`); Faer c64 tests zero the diagonal because "faer does not ensure the diagonal is real" (`test_faer_func/func_c64.rs:52-55,73-76`) | G3: state HIP behavior; flag Faer for review/G4 |
| SciPy 2-D scope | **Not verified**: the current checkout is batch-capable (`scipy/linalg/_decomp.py:311-314`; `_util.py:1107-1225`; 1.16 notes `:39-40,74-76`); no RSTSR SciPy pin exists | G3 / pin decision |
| SciPy default standard driver | Verified difference: SciPy `"evr"` vs RSTSR BLAS `"evd"` (`_decomp.py:376-381,562-564`; `ref_impl_blas.rs:128-157`) | G3 |

**Do not carry forward.** The unqualified SciPy "2-D-only" claim; a blanket "generalized calls validate `eig_type`" claim; a
uniform "imaginary diagonal is ignored" guarantee across RSTSR devices.

**Reference-pin and policy decisions (G3, not first diff).** The conformance target is **2025.12** (skill pin
`array-api-tests@6c0b59f`, spec submodule `5f847a3`; `rstsr_faer/api.py:179`; suite default
`array-api-tests/__init__.py:88-91`), while `api-doc-conventions` prescribes pinned **2024.12** links ("matching
`src/docs/array_api_standard.md`'s conformance target", `SKILL.md:388-391`) and the tree holds 279 `/array-api/latest/` links, 94
`/array-api/2024.12/` links, and **no** 2025.12 links — the policy sentence is stale relative to the test target. NumPy pins
conflict: coverage `v2.5.2` (`numpy_coverage.csv:2`) versus a 2.5.1 baseline in the faer-py skill (`SKILL.md:14,27`), with 172
unversioned `numpy.org/doc/stable/` links. SciPy has no RSTSR tracking pin; the checkout (`2.0.0.dev0`, `791ccf2`) is a
per-developer note (`rstsr/CLAUDE.local.md:172-174`). `api-doc-conventions` is `rstsr-core`-only (`SKILL.md:23-44`), so extending
it to linalg needs its own reviewed change ([CHARTER.md](CHARTER.md) §11.6). D5 does not settle these: it covers docs.rs links,
while the Array API specification target, NumPy pinning, and the SciPy version stay G3 decisions.

## 10. URL, navigation, and redirect baseline

- **Base and locales.** Pages base `/rstsr/` (`docusaurus.config.js:17-18`; `book-pages.yml:53-54`); RTD base `/latest/`
  (`readthedocs.yaml:14`); `trailingSlash: false`; default locale EN with a `zh-hans` prefix (`:62-79`).
- **URL map (source-derived, build not run).** EN: `/`, `/docs/why-rstsr`, `/docs/warning`, `/docs/for-numpy`,
  `/docs/order-issue`, `/docs/numpy-cheatsheet`, `/docs/fundamentals`, `/docs/fundamentals/00-installation` …
  `/docs/fundamentals/06-common_functions`. ZH: `/zh-hans` + the same user paths. Dev: `/dev/agent-workflow`, `/dev/dev-install`,
  `/dev/doc-guide`, `/dev/ffi-header-update`, `/dev/adr/<slug>`, deprecated `/dev/adr/deprecated/adr-0002-…`. Blog: `/blog`,
  `/blog/rstsr-first-report`, `/blog/rstsr-second-report`, `/blog/rstsr-third-report`.
- **Redirects.** The only configured redirect is the ADR-0002 deprecated path (`docusaurus.config.js:121-133`); there are no
  user-page redirects and none are needed while no page moves. `book/static/.nojekyll` is the only redirect-adjacent static file;
  the legacy `/rstsr-book/` notice is external. A stale `/rstsr-book` link exists in
  `rstsr-agents/adr/adr-0001-symlink-to-rstsr-agents.md:48-49` (historical context; verify separately).
- **Navigation gaps (G2, not first diff).** No `/docs` landing (home CTA goes to `/docs/fundamentals`); no Reference category or
  API map (autogenerated sidebar, `sidebars.js:17-19`); user sidebar positions 1,2,3,5,6,7 with a gap at 4; footer API links cover
  only `rstsr`, `rstsr-core`, `rstsr-openblas` (`docusaurus.config.js:232-237`); duplicate H1s in
  `03-tensor_rust_conversion.mdx:8,12` and `fundamentals/index.mdx:9,15`; `why-rstsr.mdx:105` label mismatch; `03:24` promises
  future API docs without linking existing ones.
- **Book CI and link policy.** `book-listings.yml` runs `cargo test` on `book/**` PR/push; `book-pages.yml` builds and deploys
  only on push `main`. `onBrokenLinks: 'throw'` but `onBrokenMarkdownLinks: 'warn'`, while the guide requires a warning-free
  build. GPU tiers run device tests and doctests, not facade docs.

## 11. Unknowns and maintainer decisions

### 11.1 Resolved maintainer decisions (2026-12-17)

Recorded from the maintainer's decisions on this inventory. **Decision** states what was decided and **Affects** states what it
changes; none of these authorizes RSTSR implementation.

- **D1 — Version labels and install text.** **Decision:** use `0.11.0-alpha.1`. **Affects:** C11 and groups B, F, L; touched-page
  `rstsr_version` and install/dependency text must use valid prerelease requirement text (no RSTSR snippet is written here). The
  listings target ([CHARTER.md](CHARTER.md) §11.3) is unaffected and stays a later decision.
- **D2 — Provenance metadata.** **Decision:** future documents are assumed AI-generated; remove `ai_generated` and `translated`
  rather than introduce per-page mappings; an existing `reviewed` may be retained only when truthful; do not infer human review from
  agent review; build no new tracking system. **Affects:** §6, groups B and L, the CHARTER provenance and responsibility wording, and
  acceptance. The tracked `book/dev/doc-guide.mdx` amendment remains a separate later change.
- **D3 — Distinct crate-facing README.** **Decision:** the maintainer approved "introduce readme.md", recorded here as approval to
  introduce a **distinct** crate-facing `rstsr/readme.md` so agent-only material need not render on docs.rs; root `readme.md` and
  `rstsr/readme.md` are no longer required to be byte-identical, and `PYPI-README.md` synchronization is coordinated in the
  implementation plan. This is an interpretation of a short reply and may be corrected. **Affects:** C15, group A, the §12
  constraints, and the CHARTER §9 boundary. Final prose is not decided here.
- **D4 — Backend status wording (C20).** **Decision, in the maintainer's words:** BLAS backends share very similar code and are
  under active development; OpenBLAS is the most consistently CI-tested; Accelerate/MKL/AOCL are also well tested; BLIS/KML should
  work but are lower-tier maintenance. This is a maintainer-provided statement, not a new CI evidence claim; the §7 matrix stays
  factual and no runtime records are invented. **Affects:** C20, group D.
- **D5 — docs.rs links.** **Decision:** unversioned docs.rs links and broken URLs are allowed on this issue, explicitly superseding
  the earlier exact-version / no-`/latest` rule for this campaign. **Affects:** C01, C16, C25, C31, C32, §4.5, §9, §13 validation,
  and the CHARTER retained version wording. C16 needs no repair row.
- **D6 — Generalized-eigh / `EighArgs` wording.** **Decision:** "Correct." The corrected wording is accepted, including CUDA and
  shared HIP for generalized `eigh` with the `EighArgs` builder on BLAS and CUDA/shared HIP but not Faer, and the G3 rustdoc sync is
  planned. **Affects:** C22 (group E), C30 (group K), and the G3 plan. No maintainer decision remains.
- **D7 — Performance claims (C37).** **Decision:** leave the existing performance sentences in place; benchmarks come later and are
  outside this documentation revamp; add no new benchmark claims. **Affects:** C37, which is no longer a held row.
- **D8 — Cheatsheet packaging.** **Decision:** the separate follow-up for group K is confirmed, and G1 does not close until K and all
  other in-scope rows are accepted or the scope is amended. **Affects:** §5.3, §12, §13.2.

### 11.2 Later-stage decisions

These stay with their stage; D5 covers docs.rs links only and does not settle the Array API specification target or the NumPy/SciPy
pins. Array API documentation-link target (2024.12 policy vs 2025.12 test pin vs existing `/latest/`) — G3. NumPy link pinning
(`stable` vs `v2.5.2`) and the 2.5.1/2.5.2 conflict — G3. SciPy reference version to cite — G3. `api-doc-conventions` extension route
for linalg — [CHARTER.md](CHARTER.md) §11.6. PR book-build CI wiring — [CHARTER.md](CHARTER.md) §11.4. Book-listing test target —
[CHARTER.md](CHARTER.md) §11.3, before G2. Manual-evidence records for MKL/BLIS/AOCL/KML/CUDA/HIP — before any published verification
claim (G4). RTD clean-URL rewrite, GitHub Pages source/enforcement settings, legacy `rstsr-book` retirement — maintainer-only external
settings. `/docs` landing, Reference/API-map landing, sidebar and label alignment — G2.

**Advanced-indexing teaching demos:** maintainer-requested on 2026-12-17 and required in G6; see
[ROADMAP.md](ROADMAP.md) G6 for the concrete listings, output, review, and validation requirements. Advanced indexing is already
implemented, and the many basic-indexing examples in `04-indexing` do not replace real advanced-indexing demos. Consider pulling this
forward as a focused book-content follow-up after G1/K if the maintainer prioritizes indexing. This planning record does not authorize
implementation.

**Tensor and device conversion:** maintainer-requested on 2026-12-17 and required in G6; see [ROADMAP.md](ROADMAP.md) G6 for the
future-writer requirements. Add the subsection to `02-structure_and_ownership` in English and zh-hans, between the `Vec<T>` and scalar
conversion sections, with a cross-link from the existing non-CPU-utilities sentence. The plan distinguishes host gathers, backend
buffers, and pointers from any-rank tensor-to-tensor transfers; records target-dependent ownership/copy behavior, supported device
edges, and the `same_device` caveat; and requires tested examples without unverified GPU runtime claims. No standalone page or current
implementation is authorized by this record.

### 11.3 Unknowns recorded, not guessed

GitHub Pages branch/enforcement settings (API 404); whether the RTD clean-URL 404s can be fixed by maintainer settings; complete
manual evidence for MKL/BLIS/AOCL/KML and current CUDA/HIP hardware runs; behavior of current `main` beyond the checked-in
book/README (no builds run); `readthedocs_yaml_path: null` while the applied config matches the root YAML (API oddity,
unresolved); current-`main` ndarray coverage (C19); per-page AI provenance truth, which D2 makes unnecessary to reconstruct.

## 12. Bounded first-diff plan (decisions applied; implementation not authorized)

| Group | Files (EN + matching ZH unless noted) | Claims |
| --- | --- | --- |
| A | root `readme.md` (user-facing) plus a **distinct** crate-facing `rstsr/readme.md` (D3) | C01, C02, C04, C12, C13 in whichever README still carries them; C15 by keeping agent-only material out of `rstsr/readme.md`; C16 needs no repair (D5) |
| B | `book/readme.md` | C11 (D1); provenance wording aligned with D2 (no per-page provenance claim) |
| C | `why-rstsr.mdx` | C18, C36 (if touched); C37 unchanged (D7) |
| D | `warning.mdx` | C19, C20 (D4) |
| E | `for-numpy.mdx` | C21, C22 (D6 accepted wording); C23 optional clarity |
| F | `fundamentals/00-installation.mdx` | C05, C06, C07, C11 (D1) |
| G | `fundamentals/02-structure_and_ownership.mdx` | C24, C35 (`02` half) |
| H | `fundamentals/03-tensor_rust_conversion.mdx` | C25 |
| I | `fundamentals/04-indexing.mdx` | C32 |
| J | `fundamentals/06-common_functions.mdx` | C27, C28 |
| K | `numpy-cheatsheet.mdx` (confirmed separate follow-up, D8) | C08, C09, C10, C30 (D6 accepted wording), C31, C33, C35 (cheatsheet half); C29 keep |
| L | metadata on touched pages only | `date` + `rstsr_version: "0.11.0-alpha.1"` (D1); remove `ai_generated` / `translated`, keep `reviewed` only when truthful (D2) |
| M | `fundamentals/05-arithmetics_and_broadcasting.mdx` | C26 (required before G1 closure unless scope is amended) |

**Constraints.** Every touched English page updates its zh-hans counterpart in the same change, with parity review-enforced;
translation parity stays mandatory, and D2 removes only the `translated` provenance field. Root `readme.md` and crate-facing
`rstsr/readme.md` may diverge by design (D3); `rstsr/readme.md` remains the docs.rs-rendered source via `rstsr/src/lib.rs:2`, the
[CHARTER.md](CHARTER.md) §9 boundary is adjusted for the split, and the `PYPI-README.md` re-copy is coordinated in the implementation
plan rather than silently skipped. Metadata changes apply only to touched pages, with no sidebar, navigation, slug, or i18n-JSON
change, and version labels are hand-set to `0.11.0-alpha.1` pending the retained generated-label policy ([CHARTER.md](CHARTER.md) §9).
Unversioned docs.rs links and temporarily broken URLs are allowed (D5), with no exact-version enforcement in this campaign, and no
new benchmark claim is added (D7). Independent semantic review is required for factual changes, and `reviewed` is never `true` on the
basis of agent review alone.

**Explicit exclusions.** No new IA, pages, or page moves (hence no new redirects); no rustdoc or docstring edits beyond
crate-facing README text (linalg API corrections are G3); no tracked policy, guide, skill, or CI amendments; no `Cargo.toml`,
docs.rs metadata, or workflow changes; no runtime or public-API change; no ledger, harness, schema, JSON, generated tables, or
machine surface; no exact-version link enforcement (D5); no per-page provenance mapping or new provenance tracking (D2); no benchmark
work and no new performance claims (D7); `order-issue`, `01-tensor_creation`, and `05-arithmetics_and_broadcasting` stay untouched
except for the accepted C26 trust repair in group M or a separately approved metadata sweep.

**Confirmed split (D8).** The initial package is groups A–J, L, and M; group K, including C35's cheatsheet half, ships as a separate,
independently reviewable trust-repair change because it is by far the largest edit (six rows plus one half, EN+ZH, tabular content that
listings cover only partially), and folding it in would make the review surface disproportionate to the trust problem. No row in either
package waits on a maintainer decision. Accepting this split does not close G1: K, C26, and every other in-scope row still need
accepted trust-repair change(s), or an explicit audited-scope amendment.

## 13. Later validation and acceptance

**Commands for a later, separately authorized diff (none run now).**

- State and scope: `git -C rstsr status --short --branch && git -C rstsr rev-parse HEAD origin/main`; `git -C rstsr diff --check`;
  `git -C rstsr diff --stat`; `git -C rstsr diff --name-only` must stay within audited book pages, crate-facing READMEs, and
  mapped zh-hans (no `.github/`, `rstsr-agents/`, `book/dev/doc-guide.mdx`, manifests, harness).
- Bilingual book build: `cd rstsr/book && npm ci && npm run build` (Node ≥22; verify `build/` and `build/zh-hans/`;
  `onBrokenLinks: throw` must pass; the guide requires zero warnings).
- Listings: `cd rstsr/book && RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 cargo test` with OpenBLAS installed (mirrors
  `book-listings.yml:25-34`); this tests resolved released stable, not `main`.
- Crate-facing README rustdoc (only if READMEs are touched): `cargo doc --no-deps -p rstsr --features "default openblas linalg
  sci tblis dlpack"` with the docs.rs args from `rstsr/Cargo.toml:141`; OpenBLAS/MKL docs builds are compile-only.
- Content, version, and metadata audit: grep the touched scope for `rstsr_version`, `version = "0.3"`, and the README Array API
  wording; confirm `ai_generated` / `translated` are gone from touched pages and that any retained `reviewed` is truthful (D2); record
  `docs.rs/rstsr/latest` and `restgroup.github.io/rstsr-book` occurrences as informational only (D5).
- Live-host snapshot at G1 (record access date and URL): `https://docs.rs/crate/rstsr/latest`,
  `https://docs.rs/rstsr/0.11.0-alpha.1/rstsr/`, `https://docs.rs/crate/rstsr-hip/latest`,
  `https://restgroup.github.io/rstsr/docs/fundamentals/installation`,
  `https://rstsr-book.readthedocs.io/latest/docs/fundamentals/installation` (and `.html`),
  `https://api.github.com/repos/RESTGroup/rstsr`, `https://readthedocs.org/api/v3/projects/rstsr-book/builds/`.

**Acceptance criteria and outcome.**

- **This inventory** was accepted by the maintainer on 2026-12-17 with decisions D1–D8 (§11.1); the audited scope (§3), claim
  verdicts and dispositions (§5), and first-diff groups, constraints, and exclusions (§12) are settled on that basis.
- **Initial trust-repair package (A–J, L, M)** was explicitly requested, implemented, independently reviewed, delta-finalized, and
  validated (§14); the maintainer accepted it and authorized `git commit and proceed`. The final rebased commit is `bac97ba6`; no push
  or PR followed.
- **K and metadata follow-up** was implemented, independently reviewed, delta-finalized, validated, and committed as `7e88c4fc` (§15).
  The maintainer accepted this follow-up on 2026-12-18 as part of formal G1 acceptance.
- **Gate G1** ([CHARTER.md](CHARTER.md) §8): **CLOSED/ACCEPTED by the maintainer on 2026-12-18**, with the instruction
  `Accept G1. You are going to do the trust repair.` Implementation is complete for the audited scope: all 13 English and 13 zh-hans
  user pages carry `date: 2026-12-17` and `rstsr_version: "0.11.0-alpha.1"`, with no `ai_generated` or `translated` fields and no old
  `0.3.5` metadata. The bilingual book build and `git diff --check` passed. C16 (D5) and C37 (D7) need no repair row. The K, C26, and
  metadata requirements stated in §5.3, §11.1 D8, and §12 were satisfied before acceptance. This acceptance covers only the audited
  trust baseline (`bac97ba6` and `7e88c4fc`), not the entire documentation campaign, which remains open. RSTSR is clean at HEAD
  `39cecef0` (`docs: repair canonical reference claims`) on `261217/docs-revamp`, pinned to local baseline `bc55b5b4`, with four
  commits on top of it, ahead 4 and behind 3 of `origin/main`; the trust repair is committed as `39cecef0` (exactly the reviewed 9
  files, 21 insertions and 19 deletions). No rebase, pull, push, or PR occurred. The maintainer explicitly wants no current rebase or
  `main` integration because CUDA behavior changes are ongoing, and future `main` integration with affected doc updates is separate.
  See §16 for the trust-repair and next-task state.

## 14. Initial implementation, validation, commit, and rebase record (2026-12-17)

The maintainer explicitly authorized the initial package after resolving D1–D8. Three writers implemented disjoint scopes; fresh
GLM-5.4 semantic review and Kimi K3.1 Pro readability review were followed by fresh Kimi K3.1 Pro delta review limited to the
reviewers' findings. Delta applied all raised findings, including correction of the newly introduced C35 link regression, removal of
the incorrect `into_contig` flattening advice, qualification of ColMajor advanced-index placement, and progressive-disclosure edits.
No independent review cycle followed delta.

The final diff contains exactly 22 paths: root `readme.md`, the new regular-file `rstsr/readme.md` (the former symlink is replaced),
`book/readme.md`, synchronized `PYPI-README.md`, and nine English user pages with their nine zh-hans counterparts. It has 421
insertions and 132 deletions, including the README type change. `numpy-cheatsheet`, `01-tensor_creation`, `order-issue`,
`fundamentals/index`, runtime code, linalg/core sources, device crates, manifests, CI, and tracked policy are unchanged.
`git diff --check` passes and the out-of-scope diff guard is empty.

Validation completed successfully:

- `npm ci` in `book/`: success; deprecation warnings came from locked dependencies, not the edited content.
- `npm run build` in `book/`: English and zh-hans production builds both generated successfully with no content warnings.
- `RUST_BACKTRACE=1 RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 cargo test -- --test-threads=1` in `book/`: **67 passed, 0 failed**. As D1
  records, these listings resolve released `0.10.4` crates and are not evidence of current-`main` behavior.
- `RUSTDOCFLAGS="--cfg docsrs --html-in-header katex-header.html" cargo doc --no-deps -p rstsr --features "default openblas linalg
  sci tblis dlpack"`: success; generated `target/doc/rstsr/index.html` for workspace `0.11.0-alpha.1`.
- Metadata/scope audit: all 18 touched book pages have `date: 2026-12-17` and `rstsr_version: "0.11.0-alpha.1"`, with no
  `ai_generated`, `translated`, or newly inferred `reviewed` value. The installation page no longer has the old `0.3`/`0.8`
  dependency requirements.

A maintainer-directed presentation follow-up then used the existing review-implementator rather than another review cycle. The
README now states near-full Array API coverage/conformance, leaves minor indexing details to the API page, and presents capabilities
without amplifying minor weaknesses. Added em dashes were removed from the 22-path diff, and this rule was recorded for writers and
readability reviewers. Root and crate READMEs remain aligned except for the intentional agent section, and the PYPI body remains
synchronized. The bilingual book build and crate-facing rustdoc build both passed again after these edits; the 67-listing result was
unaffected because no example code changed.

A later maintainer-directed acknowledgment in the English/zh-hans `02-structure_and_ownership` info block now distinguishes
host-conversion/raw-buffer utilities from tensor-to-tensor device moves. The English lead is `The host-conversion and raw-buffer
utilities mentioned above are not restricted to CPU devices.` A new bullet names `to_device`, `into_device`, and `change_device` for
device-to-device moves, including host-to-device and device-to-host, and states that shape and element type are preserved while return
ownership and data copying depend on the source and target devices. Equivalent zh-hans wording was added, and the existing conversion
bullets remain unchanged. The full ownership/device-edge lesson stays deferred to G6. Bilingual `npm run build` passed afterward; no
listing-test rerun was needed because no example code changed. The final diff remains 22 paths, now 421 insertions and 132 deletions,
at that pre-commit point.

The maintainer then authorized `git commit and proceed`. The validated 22-path package was committed as `ecced772` (`book: repair user
documentation trust baseline`). Before that commit, `origin/main` advanced to
`bc55b5b4e8efd75be1b99155d507ed85d8c31d7e` (`rstsr-core (feat): add device-ready unraveled arg reductions`), with no overlap in the
22 documentation paths. The commit was rebased cleanly onto `bc55b5b4`; the final rebased initial commit is `bac97ba6`, with the same
documentation diff of 22 paths, 421 insertions, and 132 deletions. RSTSR is clean on `261217/docs-revamp`, ahead 1 of `origin/main`,
and has not been pushed.

As intentionally scoped, old metadata remains on `numpy-cheatsheet` (K), `order-issue`, `fundamentals/index`, and
`01-tensor_creation`, in English and zh-hans. K handles its own page when implemented. The other three pairs need a separately
approved metadata sweep or an explicit audited-scope amendment before G1 can close; this implementation did not silently expand to
them. The initial implementation's commit and rebase are recorded above; no push, PR, or merge followed.

At that initial-commit stage, the next sequence was the separate K `numpy-cheatsheet` repair followed by the separate small
metadata-only batch for `order-issue`, `fundamentals/index`, and `01-tensor_creation`. Their completion is recorded in §15. Formal G1
acceptance was still pending at that point; it was granted on 2026-12-18 (§13, §16).

## 15. K and metadata follow-up record (2026-12-17)

The K writer completed exactly the English and zh-hans `numpy-cheatsheet` files. Fresh GLM-5.4 semantic review found no blocking issue
and two minor wording inaccuracies: cumulative scans were incorrectly covered by `_axes`/`_with_args` for each family, and a link
promised nonexistent advanced-indexing examples. Kimi readability review suggested concise positive wording. Fresh Kimi delta applied
only the review findings, including concise indexing text, positive `EighArgs`/`expm` scopes, reduction-family qualification, and
clearer offset endpoints. C35 was verified as a false alarm and left unchanged; C29 remains unchanged.

The separate review-implementator metadata batch changed only `rstsr_meta` in `order-issue`, `fundamentals/index`, and
`01-tensor_creation`, in English and zh-hans. All content bytes outside that metadata were preserved.

The combined eight-file follow-up passed bilingual `npm run build` and `git diff --check`. Its exact diff is 8 paths, 48 insertions,
and 46 deletions. All 13 English and 13 zh-hans user pages now have `date: 2026-12-17`, `rstsr_version: "0.11.0-alpha.1"`, and no
`ai_generated`/`translated` fields; no old `0.3.5` metadata remains. No listing anchors changed, so the previous 67-test result remains
applicable without a rerun.

The follow-up was committed as `7e88c4fc` (`book: complete cheatsheet and metadata trust repairs`) on top of `bac97ba6`. RSTSR is clean
on `261217/docs-revamp`, ahead 2 of `origin/main` at `bc55b5b4`, and unpushed. G1 implementation is complete, but formal gate closure
remained pending maintainer acceptance at the time of this record; the gate was accepted on 2026-12-18 (§13, §16).

The maintainer acknowledged that the major NumPy-cheatsheet redesign is a separate dedicated work package. A design scout is researching
a full export/functionality inventory, NumPy/SciPy mapping, and a concise table format inspired by xtensor/NumSharp. This redesign is not
part of K, and the K commit authorizes no redesign implementation. See [ROADMAP.md](ROADMAP.md) for the separate workstream.

## 16. Formal G1 acceptance and trust-repair record (2026-12-18)

The maintainer formally accepted G1 on 2026-12-18: `Accept G1. You are going to do the trust repair.` The G1 gate is
CLOSED/ACCEPTED.

- **Acceptance scope:** the audited trust baseline, including the initial package `bac97ba6` and the K/metadata follow-up
  `7e88c4fc`. It does not mark the entire documentation campaign complete or accepted. The implementation and validation history in
  §14 and §15 and both commits are preserved.
- **Current RSTSR state:** HEAD `39cecef01a61916a3d120e21faedaade8985f74c` (`docs: repair canonical reference claims`) on
  `261217/docs-revamp`, clean, pinned to local baseline `bc55b5b4e8efd75be1b99155d507ed85d8c31d7e`, with four commits on top of it
  (`bac97ba6`, `7e88c4fc`, `64150070`, `39cecef0`), now ahead 4 and behind 3 of `origin/main`; no rebase, pull, push, or PR occurred.
  The separate cheatsheet commit is `64150070` and is recorded in the task README.
- **No current rebase or `main` integration:** the maintainer explicitly wants no current rebase or integration with `main` because
  CUDA behavior changes are ongoing. Future `main` integration and affected documentation updates are separate.
- **Canonical documentation trust repair (COMPLETE and COMMITTED; 2026-12-18):** maintainer authorization was
  `Okay. You can commit that.` The repair is committed as `39cecef0` (`docs: repair canonical reference claims`), exactly the
  reviewed 9 files with 21 insertions and 19 deletions, after a lightweight bounded repair delegated to one implementation
  subagent with no heavy review cycle. Validation remains as recorded: 13/13 debug and release canonical linalg tests, parity
  clean, targeted rustdoc and diff/format checks passed; the main session inspected the full 9-file diff and accepted scope without
  another review cycle. The trust-repair file list, fixes, triad detail, and detailed validation commands are recorded in the README
  status log.
- **Immediate next action:** the maintainer is asking for clarification of the full G2 specification versus a minimal first
  implementation slice. No G2 implementation is authorized yet, and G2 is not accepted or started. Explain the full G2
  objective/scope and proposed bounded first slice for maintainer adjustment/approval. Required G6 advanced-indexing demos follow G2,
  while device-conversion, linalg, and device-capability documentation waits for runtime integration as appropriate. G1 remains
  formally CLOSED/ACCEPTED while the overall documentation campaign stays open.

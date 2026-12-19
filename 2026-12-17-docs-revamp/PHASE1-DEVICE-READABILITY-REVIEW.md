# Phase 1 device guide: readability and translation review

Reviewer: Kimi K3.1 Pro (`phase1-device-kimi`), 2026-12-19.
Scope: RSTSR base `16139361` plus the seven uncommitted book/listing files.
Read-only review of RSTSR; no commits or nested agents.

## Verdict

**CHANGES REQUIRED: 0 Critical, 3 Major, 2 Minor.**

The guide has a sound teaching sequence and is genuinely selection-oriented. It
separates device types from configured values before discussing backends, keeps
feature/build detail subordinate to selection, and uses the order and
`same_device` listings to answer likely beginner mistakes. It does not introduce
a capability matrix or performance ranking. The English and Chinese pages have
matching sections, anchors, tables, links, and shared listings. Installation and
Reference navigation is reciprocal and sufficient.

Publication should wait for the three trust/pedagogy fixes below. In particular,
the current public `eigh` destination does not contain the section the prose
says it contains, and the listing suite does not exercise the version displayed
in the guide metadata and Installation instructions.

## Critical

None.

## Major

### M1. The public `eigh` link is described as containing unreleased content

- `book/docs/fundamentals/07-device_selection.mdx:56-57`
- `book/docs/fundamentals/07-device_selection.mdx:113`
- `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/07-device_selection.mdx:56-57`
- `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/07-device_selection.mdx:113`

The prose says that the linked page's device-support section states/lists the
per-device call forms. However, `https://docs.rs/rstsr/latest/...` currently
resolves to 0.10.4, whose `eigh` page has no such section. The section exists in
this branch's revised rustdoc, not at the reader-visible destination. This is a
trust problem even though the URL itself returns HTTP 200.

**Fix:** until revised rustdoc is published, keep the selection guidance but
remove the assertions that the current linked page has a device-support section.
For example, link `eigh` simply as its API reference and state the source-checked
forms directly, without attributing them to a nonexistent public section.
Alternatively, use a versioned public URL that actually contains that section.
Apply the same wording in both locales; do not add an unreleased anchor.

### M2. The executable listing validates 0.10.4 while the guide presents 0.11.0-alpha.1

- `book/docs/fundamentals/07-device_selection.mdx:5`
- `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/07-device_selection.mdx:5`
- `book/Cargo.toml:13-17`
- Reader-facing version instruction: `book/docs/fundamentals/00-installation.mdx:15-19`

The book listing workspace uses `rstsr = ">=0.7.9"`, which the writer notes
confirm resolved to released 0.10.4. The guide is labeled 0.11.0-alpha.1 and
Installation tells readers to request that pre-release explicitly. Thus the new
listing's successful run does not verify the version a reader is told to use.
The writer cross-checked the asserted behavior in both versions, which reduces
immediate semantic risk but does not make the executable evidence match the
reader-facing version.

**Fix:** make the relevant listing package resolve the same 0.11.0-alpha.1
`rstsr` and companion crate versions shown by the book, rerun the listing, and
refresh output if needed. A package-local dependency override is preferable if
changing the whole listing workspace is out of scope. If the displayed
pre-release cannot be used, explicitly mark the example as tested against the
older released version rather than leaving the mismatch silent.

### M3. Assertions follow displayed output despite the package requiring the opposite

- `book/listings/features-default/tests/device_selection.rs:20-37`
- `book/listings/features-default/tests/device_selection.rs:46-72`
- `book/listings/features-default/tests/device_selection.rs:130-140`

All three output-producing anchors show `println!` and `// output:` before their
assertions. The task requires assertions before visible output, and the writer
notes claim that ordering, so both the listing and the notes currently
misrepresent the intended evidence-first pedagogy.

**Fix:** construct all asserted values and place shape/value/stride/identity
assertions before the first `println!` in each anchor, retaining the existing
output comments beside their print statements. Update the writer-notes claim
only after the code actually has that order.

## Minor

### m1. Three Chinese phrases read as literal translations rather than natural technical prose

- `.../fundamentals/07-device_selection.mdx:54`: “只到选择层面” is awkward.
  Replace the sentence with “以下要点仅用于帮助选择后端：不比较速度，本书也不对任何后端作性能承诺。”
- `.../fundamentals/07-device_selection.mdx:95`: “按存储值比较的运行时 flags”
  is difficult to parse. Prefer “运行时标志的存储值” and translate `stream` as
  “流” or “执行流” consistently.
- `.../fundamentals/07-device_selection.mdx:100`: “两个配置相同的不同取值”
  drops the important noun and can sound like scalar values. Prefer
  “两个配置相同但相互独立的设备值”.

These are polish items; the Chinese is otherwise accurate, consistent in
terminology, and natural enough for a technical guide.

### m2. “Absent there” is ambiguous in the availability admonition

- `book/docs/fundamentals/07-device_selection.mdx:66`
- `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/07-device_selection.mdx:66`

In “A function that a device does not implement is absent there”, `there` can
refer to either the API page or the device. The Chinese “在该设备上要么不存在”
has the same conceptual awkwardness: the function exists, while an
implementation or call form may not.

**Fix:** say explicitly that the corresponding implementation/call form is
either unavailable for that device or refused at run time with a named error.
Mirror that distinction in Chinese.

## Checks that passed

- **Progressive disclosure:** concepts and first examples precede backend
  selection; Cargo details follow selection; order and conversion behavior come
  after the basic device model. No Phase 2 conversion lesson is duplicated.
- **Selection usefulness:** Serial, Faer, CPU BLAS, CUDA, and HIP guidance is
  framed around dependencies, desired functionality, and existing libraries,
  not unsupported speed claims.
- **Device model:** type annotations, reusable values, constructor arguments,
  and the `DeviceCpu` alias make the type/value distinction clear.
- **Order and `same_device`:** the explicit-order example and the two opposing
  copy examples are especially effective. They show both “different device,
  no copy” and “same device, copy” without turning the guide into a conversion
  tutorial.
- **Navigation:** Installation links to the new guide, Reference includes it,
  and the guide links back to Installation and Reference. Internal destinations
  are existing pages; no future Phase 2 subsection is linked.
- **Parity:** EN/ZH headings, explicit anchors, table rows, bullet ordering,
  links, and listing anchors match. Metadata in the two new pages matches.
  Leaving the navigation pages' existing dates unchanged is reasonable for
  minimal link-only edits.
- **Typography:** no em/en dash occurs in any of the seven reviewed files;
  `git diff --check 16139361` is clean.
- **Scope discipline:** no function-by-device database, exhaustive runtime
  matrix, performance table, or GPU execution claim was added.

## Targeted delta re-review (2026-12-19)

**Verdict: PASS. No Critical or Major blocker remains.**

All findings from the initial review are resolved or explicitly closed by the
accepted evidence-based disposition:

- **M1 resolved:** EN/ZH lines 56-57 now state Serial and Faer availability
  directly without citing an unpublished `eigh` section. EN/ZH line 113 is a
  plain API-reference link and contains no unreleased anchor.
- **M2 closed by accepted disposition:** dependencies and metadata remain
  unchanged, but writer notes section 7 records independent successful runs of
  the same post-fix listing against both 0.10.4 and published 0.11.0-alpha.1,
  with five tests passing and identical stdout in each. The HEAD source-read
  equivalence and the release caveat for HEAD-only HIP/API content are also
  explicit. This closes the executable-evidence concern without requiring a
  reader-facing version change in this package.
- **M3 resolved:** in all three printing anchors, construction and every
  assertion now precede the first `println!`. The added default-order and BLAS
  stride assertions strengthen the visible outputs.
- **m1 resolved:** all three Chinese phrases are natural and preserve the
  English meaning.
- **m2 resolved:** EN/ZH line 66 now distinguishes an unavailable call form
  from a run-time refusal and avoids the ambiguous pronoun.

Immediate regression checks also pass:

- The Serial bullet now correctly distinguishes `rt::linalg` entries from
  `rstsr-core` Array API `linalg` functions such as `matmul` and `vecdot`.
- BLAS threading is attributed to `BlasThreadAPI` on the device value, with
  backend scope delegated to the device crate's `threading` module.
- Installation is cited for CPU linking/runtime requirements only; GPU details
  are routed to device-crate documentation.
- Fully qualified GPU constructor paths and the qualified host CPU conversion
  sentence are mirrored in both locales.
- EN/ZH line and heading structure remains aligned, the shared listing anchors
  are unchanged, and no new navigation or progressive-disclosure regression is
  visible.

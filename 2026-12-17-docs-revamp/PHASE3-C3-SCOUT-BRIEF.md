# Phase 3 group C3: shared brief for nested scouts and doc-code workers

You are a nested agent of the Phase-3 C3 writer (`phase3-c3-writer`, MiniMax-M4).
The C3 group migrates the remaining full-tier `rstsr-core` API docstrings to the
adaptive structure of skill `api-doc-conventions` (the same treatment C1 and C2
already received).

## Repository and hard rules

- Checkout: `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp`, HEAD
  `1f5c49fc`. Work there directly; **no commit, push, rebase, fetch, worktree**.
- Scouts are **read-only** inside `/home/a/rstsr_pack/rstsr`: do not edit, create,
  or delete any file there. Write only your report file (path given in your
  prompt) under `/home/a/rstsr_pack/rstsr-improve-trajectory/2026-12-17-docs-revamp/`.
- Doc-code workers edit only the files named in their own prompt (disjoint scopes).
- No runtime code, signature, export, Cargo, CI, book, or facade change is
  authorized anywhere. Documentation comments, module headers, `doc_draft`
  tests, and tracking files only.
- Device tests must run with `--test-threads=1`. No GPU run is possible here.

## Policy to read first (mandatory)

1. `/home/a/rstsr_pack/.agents/skills/api-doc-conventions/SKILL.md` - the
   normative policy (tiers, anchor/variants, adaptive section order §3, order
   notices §4 (a)/(b)/(c), examples and the doc_draft-first procedure §5.1,
   call forms §6, API accordance §7, NumPy differences §8, operators §9,
   micro-style §10).
2. `/home/a/rstsr_pack/.agents/skills/api-doc-conventions/references/overload-patterns.md`
   - `O0`-`O5` classification and the consolidation procedure.
3. Accepted C1/C2 exemplars of the finished style (read for shape, do not copy
   prose): `rstsr-core/src/tensor/manipulation/transpose.rs`,
   `rstsr-core/src/tensor/linalg/trace.rs`,
   `rstsr-core/src/tensor/adv_indexing.rs`,
   `rstsr-core/src/tensor/iterator_elem.rs`.

## What "adaptive migration" means here

- One canonical call-form presentation per overloaded anchor (`# Call forms`,
  `# Overloads Table`, or parameter-level `Overloads:` bullets); remove the
  duplicated enumeration (Overload List + table + Parameters repeating forms).
- Every full-tier anchor states its order class explicitly: (a) the exact
  one-liner, (b) the verbatim warning div plus at least one example per affected
  mode and a link to `order_semantics`, or (c) the exact allocation sentence.
- Variants/aliases/associated methods stay minimal (title + `See also [anchor]`).
- Macro-generated operator traits keep their module `//!` exemption (§1.3, §9).
- Examples are real rustdoc doctests that compile and pass under default
  features; every displayed output line must come from a `doc_draft` run and be
  asserted there (doc_draft first, docstring second).
- `# Notes of API accordance` with the Array-API / NumPy / RSTSR signature
  triple and inline differences; confirmed differences also go to
  `rstsr-core/tests/tracking/numpy_differences.md` (tagged `intentional` /
  `bug` / `col-major-transfer`).
- No em/en dashes in new prose. No claim of runtime verification that was not
  performed; device claims are source-derived unless a CPU run is reported.

## Reference checkouts

`~/Git-Others/numpy` (pinned NumPy), `~/Git-Others/array-api`,
`~/Git-Others/scipy`, `~/Git-Others/cupy`. Use them to confirm behavior that is
modeled on them; cite the file/line or URL you used. Never invent parity.

## Scout report format

Write your report to the path in your prompt as Markdown with these sections:

1. **Inventory** - every public item in your scope: path, kind (anchor /
   variant / alias / associated method / type / module), exact signature line,
   current docstring sections (list headings present, note any
   `# Overload List` / `# Overloads Table` / parameter duplication).
2. **Semantics from source** - accepted argument forms (all `From`/`Into`
   impls, tuple groups, generics), axes/keepdims/correction/dtype rules,
   empty-input and NaN behavior, tie rules, panics/errors (with the exact
   condition and the `_f` variant if any), result shape/layout/dtype, device
   support (which devices implement which form; source file for each claim),
   and anything a caller could get wrong. Cite `file:line` for each claim.
3. **Order class** - per anchor: (a), (b), or (c) under policy §4, with the
   evidence (what exactly differs, which form), and whether a per-mode example
   already exists in `doc_draft`.
4. **Counterparts** - Array-API and NumPy (and SciPy/PyTorch only when actually
   modeled) signature and URL, plus every behavioral difference you can
   confirm from source or a probe. Mark each difference `confirmed` (source or
   run) or `suspected`.
5. **doc_draft status** - which `rstsr-core/tests/doc_draft/<category>/test_*.rs`
   file and `mod doc_<func>` tests cover each anchor today, whether displayed
   output is string-asserted, and which examples would need a new/extended twin
   for the adaptive version (name the test and what it should show).
6. **Doc defects** - statements in the current docstring that the source
   contradicts, stale wording, duplicated enumerations, dead links, missing
   `# Panics` / `# Device support` / accordance sections.
7. **Runtime findings** - possible bugs or hazards (not to be fixed), with
   static evidence and how the docs should stay conservative.
8. **Recommended O-label** per family and the consolidation you recommend.

Be exhaustive and precise; the writer will author prose directly from your
report without re-reading the whole file. Prefer exact `file:line` evidence over
paraphrase.

# A broader direction for RSTSR API and user documentation

Status: direction accepted by the maintainer on 2026-12-18 ("Good, seems
better"). Jobs 1-3 are authorized and are being performed directly by the main
session without per-step commits. Jobs 1-3 are now COMPLETE and ready for
maintainer review. They are committed as `6c9d958c` after the maintainer's
explicit "Okay and commit." Task 4, the concise `eigh`/`eigvalsh`/`EighArgs`
rework is accepted and committed as `919bf70e`. See `G4B-CONCISE-EXEMPLAR.md`.
The next proposed book job is only a proposal and has not started. No push,
rebase, pull, or PR is authorized.

## 1. Proposed direction

Stop treating the capability ledger as the next required deliverable. The G4
prototype is useful evidence, but its presentation and maintenance cost do not
justify adoption. Keep the accepted trust repairs, API work, and G2 navigation.
Replace the next step with concise, authored per-item device contracts and a
small number of reader-centered book pages.

The original synthesis remains directionally right: the book and docs.rs do
different jobs, device facts belong near the item contract, and structured facts
should not drift across handwritten mirrors. The mistake is to turn those
observations into a general capability platform before proving that RSTSR needs
one.

The G4 result adds 7,443 changed/new lines for two related functions, including
1,494 lines of generator/tests and 2,431 generated lines. Independent reviews
found dense matrices, a second contract copy, ambiguous status semantics, and
operational CI detail in caller-facing cells. The ecosystem comparison found
precedent for compact generated capability notes and separate coverage pages,
not for the current 10-device, three-form, long-cell matrix duplicated into the
book and rustdoc.

## 2. North star

A reader should be able to answer the following without learning a documentation
system:

- In the book: "How do I accomplish my task, and which concepts do I need?"
- On an API page: "How do I call this item correctly, and what changes on my
  device?"
- In a device guide: "Should I choose this device, and what must I install or
  expect?"
- In contributor/CI documentation: "What evidence supports this claim?"

Do not make one page answer all four questions. Do not make a structured record
the reader-facing abstraction merely because the facts can be structured.

## 3. Surface ownership

| Surface | Owns | Does not own |
| --- | --- | --- |
| Book tutorials and tasks | Mental model, complete workflows, migration, choices | Restating per-item signatures and contracts |
| Book concepts and device guides | Devices, dispatch, ownership, layout, numerical differences, requirements | Function-by-device coverage databases or CI logs |
| Rustdoc item pages | Exact local call contract, results, ownership, availability, exceptions, errors, one useful example | General tutorials, full backend guides, evidence registers |
| Rustdoc argument/result types | Builder fields, options, result ownership and detailed examples | Repetition of the function's whole contract |
| Contributor tests and CI | Test scope, backend evidence, environment and reproduction | Caller-facing capability prose |
| Machine surfaces | Existing docs.rs/rustdoc JSON and ordinary site indexes | A speculative capability JSON without a consumer |

"Self-contained API page" means that normal correct use does not require a
second tab. Advanced detail may live on the relevant argument/result type or
concept page. It does not mean copying every related fact into the item page.

## 4. Future API-docstring shape

Use an adaptive template, not mandatory empty sections:

1. Summary and, when useful, the operation the item is intended for.
2. One canonical `Call forms` presentation. Do not repeat the same overloads in
   an overload table, parameter prose, and another overload list.
3. Parameters and Returns, including ownership, mutation, shape, and local
   layout/default rules.
4. Device support, as a short statement plus exceptions.
5. Errors and panics, when applicable.
6. One common, tested example. Advanced forms belong on the relevant type or in
   one deliberately chosen elaborated example.
7. Numerical notes and API correspondence, limited to decisions a caller needs.
8. See also.

A long API page is not automatically bad. SciPy's `eigh` is substantial because
it explains several drivers and their numerical tradeoffs. The problem is
repetition and poorly delegated detail, not a byte count by itself.

### Device support style

Prefer prose or a short list. A compact table is appropriate only when its cells
remain short and it improves comparison. If cells need paragraphs, the table is
the wrong projection.

For example, an `eigh` section should be able to state, in roughly one short
paragraph plus a few bullets:

- Serial has no implementation.
- Faer has standard read-only/owned and generalized read-only forms, but no
  mutable or builder form.
- CPU BLAS and CUDA/HIP additionally implement mutable and builder forms.
- Device-specific restrictions are limited to the actual deltas, such as the
  CUDA/HIP driver subset.

The exact wording must be source-reviewed. `eigvalsh` states its different
availability and links to `eigh` for shared mathematical semantics. KML's 2-D
`eigvalsh` restriction belongs on `eigvalsh`, not in a global CPU BLAS claim.

Routine CI tier, workflow names, test identifiers, source-tree paths, and release
evidence do not belong in every status cell. They belong in contributor or
release documentation. An API page should not claim runtime verification merely
because it states availability.

## 5. Delegate detail to the right API item

Use `eigh`/`eigvalsh` as the example:

- `eigh` owns the common Hermitian standard/generalized mathematics and the
  primary example.
- `eigvalsh` owns eigenvalues-only differences, scratch behavior, and its own
  availability. It links to `eigh` for shared generalized semantics.
- `EighArgs` owns builder fields, defaults, driver names, subset refusal, and a
  builder example. Function anchors identify the builder form and link here.
- `EighResult` owns result-field and ownership details.
- Minimal `_f` and dispatch-trait variants link to their anchors.

This reduces both repeated prose and the incentive to generate a second contract
copy. G3b is accepted, but its visible page length should still be revisited
under this rule before it becomes the template for dozens of families.

## 6. Future book style

Organize the book around reader progress and tasks rather than around what can be
generated.

### Start

A short path: what RSTSR is, installation, one complete quickstart, and the next
concept. State material limitations honestly without turning the landing page
into a warning list.

### Learn

A small sequence with a running example. Each page has an outcome, prerequisites,
one new mental-model idea, tested code, and a next step. Core topics include
Tensors, devices, views/ownership, layout/order, broadcasting, and errors.

### Tasks

Each page answers one task: migrating a NumPy operation, choosing a device,
configuring features, using fallible APIs, changing layout, or interoperating.
Use complete examples and real output. End with the relevant concept and API
links rather than repeating their full contents.

### Concepts and device guides

Explain one cross-cutting idea per page. A device-selection guide can compare
Serial, Faer, CPU BLAS, CUDA, and HIP with short cells about purpose,
requirements, and important behavioral differences. It should not enumerate
every function. Backend-specific details remain in device-crate documentation
and are linked when needed.

### Reference

Keep the accepted API map, NumPy cheat sheet, and Array API correspondence.
Reference is a curated routing surface, not a duplicate docs.rs. A function's
own rustdoc page is the primary function-first lookup. No separate capability
audit page is needed for users.

## 7. Prose and translation style

- English remains canonical; zh-hans changes land with English.
- Tutorials and tasks may guide the reader directly. Concepts and API docs are
  descriptive and precise.
- Prefer short paragraphs, descriptive headings, and one idea per section.
- A limitation states its consequence and, when possible, the action to take.
- Tables map short values. Conditions and explanations use prose or lists.
- Examples are run before publication; displayed output is real and deterministic.
- Translate explanations as well as labels. Paths, commands, and identifiers stay
  verbatim. Do not generate a translation independently from a second fact copy.

## 8. Generation policy

Generate only when all of these are true:

1. the source fact is genuinely structured;
2. at least one named consumer needs it;
3. more than one surface needs the same fact, or drift has already been observed;
4. the generated view is simpler than the data machinery; and
5. a one-fact change is cheaper and safer than editing the authored location.

Good current candidates are existing workspace metadata, docs.rs feature
metadata, inventories, and link/freshness checks where a consumer already
exists. API prose, semantic device conditions, CI evidence, and translations are
poor candidates for a new bespoke registry.

Prefer validation before generation: doctests, listing tests, link checks,
metadata checks, and documentation builds give immediate value without creating
a parallel source of truth.

If a future capability registry is justified, start with the smallest
availability-only data and a SciPy-like compact note. Add audit pages, JSON,
schema layers, and CI dashboards only when named consumers arrive.

## 9. Suggested next sequence after maintainer approval

Operational sequencing is now maintained in the clean `ROADMAP.md` reorganized
on 2026-12-18. Items 1-3 below are complete. The maintainer has since selected
comprehensive API revamp before the book phases and clarified that bounded
batches cover the whole public linalg + core surface rather than a permanent
subset. This subsection retains the original decision sequence; the roadmap and
`PHASE3-API-REVAMP.md` own current status and gates.

1. Remove or archive the uncommitted G4 implementation without touching the
   committed G1-G3 work; record why the hard pause rejected it.
2. Amend the documentation policy with the adaptive item template, detail
   ownership, concise device-note style, and generation precondition above.
3. Rework `eigh`, `eigvalsh`, and `EighArgs` as a shorter authored exemplar.
   Review semantics, readability, and translation before generalizing.
4. Add the next high-value book concept/task pages, including a concise device
   selection guide, rather than a function-by-device database.
5. Expand API docs in small family batches. Reassess whether actual drift or a
   real machine consumer justifies structured capability generation later.

The immediate decision is therefore not "how do we repair the G4 renderer?" but
"does the proposed surface ownership and authoring style match the documentation
RSTSR wants?" Only after that decision should another implementation plan be
written.

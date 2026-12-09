# Grill round 5 — the two calls C1 left to me

Agent-authored 2026-12-09, after the C1 commit (`41b58f31`). C1 is in and
green; these are the two places where the shape of the ratchet was my
judgement, not the plan's, and I would rather have them ruled than drift.

## What C1 put in place

- `test_path_parity.rs`: the entry tier (`rstsr-linalg-traits/src/blas_impl/
  <name>.rs` ↔ `src/linalg/func_impl/<name>.rs`, 31 reasoned rows: 16 for
  this campaign, 15 declared absent/deferred), the orphan direction, and
  `no_declaration_is_listed_twice` over all three lists — the duplicate
  detection §9 promised and C0 had to drop from the sentence.
- `test_statement_parity.rs`: the public bodies of the six entries and four
  builders, after two substitutions (`DeviceCuda` → `DeviceBLAS`,
  `CudaBuffer<T>` → `Vec<T>`) plus the CPU-only driver bound line; 13
  exception rows, each naming its §5 row and the reason.
- Both mutation-checked: a statement added to a CPU body fails, an
  undeclared device entry file fails.
- Scope, recorded in the test, in skill §9 and in `PLAN.md` §6.

## Q1 — Accept the bodies-only scope, with exceptions checked in prose?

The translation files are out. At the seam the statements are *reshaped*,
not moved: `internal_run`'s `let ptr_a = …; … driver_potrf(…, ptr_a, lda)`
becomes an inlined `a.view().as_ptr()` inside the query half, `map_lapack_info`
becomes the `InfoSlot`'s `report` on each output, and `trsm`'s five-line
pointer block is handed to the driver whole. So a per-statement "it landed
there" check is not meaningful — it would only be satisfiable by keeping the
CPU's shapes in the device seam, which is the tail wagging the dog.

  (a) Accept: bodies are mechanically pinned, the translations stay §6's
      side-by-side review plus the `_work` unit tests, and an exception's
      `reason` is the record. (Recommended)
  (b) Add a coarser mechanical layer on the translations: a required
      inventory of §5's row markers per translation file (`_work`, the
      `InfoSlot`, the stream lookup, the `MAX(1, ·)` clamp). Cheap, but it
      only asserts vocabulary, not statements, and is easy to satisfy
      cosmetically.
  (c) Something else you have in mind for the translation tier.

## Q2 — Where does the normalization table live?

The test's `SUBSTITUTIONS`/`DROPPED_LINES` is a subset of §5's prose table,
and every new routine may add a spelling (the scalar bound, the handle). Two
copies drift; today nothing keeps §5's prose and the const in step.

  (a) The const becomes the canonical executable copy; §5's prose stops
      being normative about spellings and points at the test. (Recommended)
  (b) Keep both, and add a line to §5 naming the test const as its subset.

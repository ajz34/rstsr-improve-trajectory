# G4B concise exemplar readability review

## Scope

Independent readability and write-style review of the current uncommitted
`eigh`/`eigvalsh`/`EighArgs` exemplar:

- `rstsr-linalg-traits/src/docs/eigh.md`
- `rstsr-linalg-traits/src/docs/eigvalsh.md`
- `EighArgs_`, `EighArgs`, and related type-level documentation in
  `rstsr-linalg-traits/src/traits_def.rs`

Reviewed against the adaptive API documentation policy, its linalg profile, and
`G4B-CONCISE-EXEMPLAR.md`. This was not an independent semantic review. No source
files were edited, and validation was not rerun.

## Verdict

**Ready for maintainer acceptance from a readability perspective.**

No Critical or Major findings. The three Minor items below are optional polish;
none blocks acceptance.

## Findings

### Critical

None.

### Major

None.

### Minor

1. **Dense Returns paragraph in `eigvalsh`.**

   Location: `rstsr-linalg-traits/src/docs/eigvalsh.md`, lines 79-87.

   The paragraph combines values, dtype, allocation, single-matrix shape,
   stacked shape, and generalized broadcasting. It is the remaining paragraph
   that most noticeably interrupts the otherwise scanable
   Parameters/Returns/Device support flow.

   Minimal fix: split after the allocation statement. Keep values, dtype, and
   “The result is always newly allocated.” in the first paragraph; put
   single-matrix, stacked, and generalized shape rules in the second. No content
   needs to be removed.

2. **Builder feature wording can misidentify the demonstrated device.**

   Location: `rstsr-linalg-traits/src/traits_def.rs`, lines 487-488.

   “This example uses … `linalg` and `faer`; `DeviceOpenBLAS` additionally
   requires `openblas`” makes Faer sound like the demonstrated device, although
   the code constructs `DeviceOpenBLAS`.

   Minimal fix: begin directly with “This example uses `DeviceOpenBLAS` …” and
   state the complete required feature set without the Faer/OpenBLAS pivot.
   Preserve whichever features the example actually requires.

3. **General advice appears as a backend-specific nested bullet.**

   Location: `rstsr-linalg-traits/src/docs/eigh.md`, lines 207-221.

   The complex-diagonal note lists CPU BLAS, Faer, HIP, and CUDA behavior, then
   places “Pass exactly Hermitian input.” at the same nesting level. That advice
   applies generally, not to one additional backend.

   Minimal fix: unindent “Pass exactly Hermitian input.” into a standalone
   closing sentence after the backend list.

## Readability assessment

### Lists and Row/Column Major Notice

The nested ownership lists materially improve scanning of the three input
ownership cases. The four independent rules in each Row/Column Major Notice are
also easier to locate and compare as bullets. Their parallel structure keeps the
lists from becoming choppy, and the following shape summary provides a useful
synthesis.

### Structure and detail ownership

Each anchor has exactly one canonical `# Call forms` section and no competing
overload enumeration. The Parameters → Returns → Device support flow is clear.
Links to `EighResult`, `EighArgs`, and `EighArgs_` provide useful type-level
delegation without creating a second API contract. The builder alias and built
record are clearly distinguished, and the builder owns its field defaults,
accepted values, runtime refusals, and examples.

### Examples

The three `eigh` examples—common, both-order stack, and generalized—and two
`eigvalsh` examples—common and both-order stack—are proportionate. Delegating
the generalized and builder demonstrations to `eigh` and `EighArgs` avoids
unnecessary duplication. The combined standard/generalized example on
`EighArgs` is an appropriate home for builder usage.

### SciPy overwrite comparison and prose style

The SciPy overwrite comparison is understandable and bounded. It distinguishes
SciPy’s opt-in hints and silent-copy fallback from Rust ownership-selected
mutation and guaranteed write-back without becoming overlong. Wording is
generally concise and direct, em dashes are sparse, and remaining repetition
mostly serves self-contained API documentation rather than accidental
duplication.

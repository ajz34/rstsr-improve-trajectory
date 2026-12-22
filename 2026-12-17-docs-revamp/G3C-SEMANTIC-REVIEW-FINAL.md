# G3c-initial final semantic review

Reviewer: fresh GLM-5.4, high (`g3c-glm-semantic-final`).
Status: complete on the simplified six-file RSTSR diff. Read-only.

## Verdict

No Critical or Major issue. Every availability claim on the simplified cheat
sheet and extension page matches current source. Availability is source-level,
not runtime verification. One new Minor issue and the two queued Minor issues
remain for delta finalization.

## Findings

### N1, Minor: avoid implying deferred per-function docs already exist

`rstsr/src/docs/cheatsheet_linalg.md:96-97` says "This page does not duplicate
per-function ownership, numerical behavior, runtime requirements, or failure
behavior." "Duplicate" can presuppose that those docs already exist, while only
`eigh` and `eigvalsh` currently have accepted family docs.

Recommended correction: "This page states availability only; it does not cover
per-function ownership, numerical behavior, runtime requirements, or failure
behavior." "Backend scope" may replace "availability" if needed to include the
builder/form guidance.

### S1, Minor: KML 2-D limit covers standard and generalized eigvalsh

The extension page at lines 41-42 and the compact cheat sheet at lines 107-109
attach the KML 2-D limitation to generalized `eigvalsh` too narrowly. KML's
specialized standard forms also assert 2-D input.

Evidence: `crates-device/rstsr-kml/src/linalg_spec_impl/eigvalsh.rs:23,70,123-125`.

Recommended correction on both pages: DeviceKML's specialized `eigvalsh`
accepts 2-D inputs only, standard and generalized.

### S2, Minor: eigvals does not return right eigenvectors

`rstsr/src/docs/array_api_standard_extension.md:52-53` grammatically applies
"with right eigenvectors" to both `eig(a)` and `eigvals(a)`.

Evidence: `rstsr-linalg-traits/src/faer_impl/eigvals.rs:57-69` returns a bare
eigenvalue tensor; `faer_impl/eig.rs:107-123` returns the eigenvector result.

Recommended correction: "DeviceFaer provides only `eig(a)` (right eigenvectors)
and `eigvals(a)`."

## Verified current claims

The reviewer independently checked the following and found them correct:

- The intro's `linalg`/`faer` features and DeviceFaer gating.
- CPU BLAS, Faer, and identical CUDA/HIP module inventories; all simplified
  backend availability groups.
- Generalized `eigh`, `eigvalsh`, and `eig`/`eigvals` support/refusals.
- Builder 2-D records, backend availability, and required `eigvals_only(true)` /
  `full_matrices(None)` settings.
- The implementation-exists qualification, including HIP refusals and CUDA
  runtime gates.
- Extension-page `EigSide`, `Homogeneous` shapes/default beta, runtime
  requirements, `ldl`/`solve_symmetric` limitations, and feature names.
- Array API 2025.12 target, validation-only package role, harness ownership of
  suite/spec pins, partial status, and unchanged `/latest/` navigation links.
- `PinvRtol` matrix axes, batch alignment, 0-d behavior, tolerance threshold,
  and defaults. ColMajor remains source-backed without a direct pinv test.
- Shortcut-link destinations and tracker status. Rustdoc reruns for all three
  touched crates exited 0 with zero warnings.
- No public doc references the trajectory staging file.

## Observations, not findings

- The tracker header's statement that G3c-initial has no rows refers to batch
  assignment. `type:PinvRtol` remains `partial,G3c`; no status change is needed.
- `LstsqResult` in the pre-existing multi-output list is untouched by this
  package. Its CPU-only availability is stated in the backend notes.
- Stale wording in unrelated `EigSide`, `Homogeneous`, and `QrMode` docs remains
  deferred to their family batches.
- No direct ColMajor pinv array-tolerance test was added; no runtime/test change
  is authorized in this package.

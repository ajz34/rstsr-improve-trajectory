# G3c-initial semantic review before simplification

Reviewer: fresh GLM-5.4, high (`g3c-glm-semantic`).
Status: INTERRUPTED by the maintainer's cheat-sheet simplification request.
Read-only; no source edits and no additional review cycle.

This report records only findings confirmed before the stop request. It is not
final acceptance of the later simplified artifact.

## Confirmed findings

No Critical or Major issue was found in the reviewed availability, form,
failure, `PinvRtol`, Array API introduction, link, or tracker claims.

### S1, Minor: KML 2-D limitation is attached too narrowly

`rstsr/src/docs/array_api_standard_extension.md:41-42` attaches "(2-D only on
`DeviceKML`)" only to generalized `eigvalsh`. KML standard `eigvalsh(a)` and
`(a, uplo)` are also 2-D only.

Evidence:
`crates-device/rstsr-kml/src/linalg_spec_impl/eigvalsh.rs:23,70,123-125`.

Recommended correction: state that DeviceKML's specialized `eigvalsh` accepts
2-D inputs only for both standard and generalized forms.

### S2, Minor: eigvals does not return eigenvectors

`rstsr/src/docs/array_api_standard_extension.md:52-53` says DeviceFaer provides
only `eig(a)` / `eigvals(a)` "with right eigenvectors", grammatically covering
`eigvals`, which returns no eigenvectors.

Recommended correction: "`eig(a)` (right eigenvectors) and `eigvals(a)`".

## Verified substantive facts

The reviewer independently found the following current-diff claims correct by
source inspection, without claiming runtime verification:

- Faer lacks `solve_symmetric`, LU, LDL, `cho_*`, `lstsq`, `schur`, and the
  listed matrix functions. CPU BLAS implements these entries. CUDA/HIP lack
  `lstsq`, `schur`, and the matrix functions.
- `solve_symmetric` exists on CPU BLAS and CUDA/HIP, with the stated HIP solve
  refusals and CUDA complex Hermitian `Xhetrf`/`Xhetrs` requirement.
- Generalized `eigh` exists on all three families. Generalized `eigvalsh` and
  builder forms exist on CPU BLAS and CUDA/HIP, not Faer. Generalized
  `eig`/`eigvals` are CPU-BLAS-only; CUDA/HIP return `UnImplemented`.
- CUDA/HIP implement `EigSide::Right`/`None` and standard `Homogeneous` with
  beta = 1; standard forms require a runtime exporting `Xgeev`. Left/Both and
  generalized homogeneous forms are CPU-BLAS-only.
- `ldl`, LU, `cho_factor`, and `matrix_power` availability and the touched
  failure/ownership qualifications match source.
- SVD-based norms/rank use GESDD on CPU BLAS and GESVD on CUDA/HIP.
- `eig` scratch and normalization wording matches source. Generalized vectors
  are rescaled to unit 2-norm on CPU BLAS, as in SciPy at `dcd1437`.
- `lstsq` is CPU-BLAS-only. Reference LAPACK 3.12.1 clamps out-of-range `rcond`;
  oneMKL treats those values as a zero cutoff; SciPy rejects negatives; NaN is
  an error.
- `EighArgs`/`SVDArgs` exist on CPU BLAS and CUDA/HIP, not Faer, and are 2-D
  only. `eigvalsh` requires `eigvals_only(true)` and `svdvals` requires
  `full_matrices(None)`.
- `PinvRtol` matrix axes, batch shapes, right/left tolerance alignment, and 0-d
  behavior are exact. ColMajor is source-backed without a direct pinv test.
- The Array API 2025.12 target, evidence owner, partial status, and navigation
  versus semantic-pin distinction are correct; existing `/latest/` links remain.
- Link targets and tracker states are correct. The reviewer's forced rustdoc
  reruns for the three touched crates gave zero warnings.

These verified facts remain available for the simplification and later family
documentation, but each future family batch must reverify its own claims.

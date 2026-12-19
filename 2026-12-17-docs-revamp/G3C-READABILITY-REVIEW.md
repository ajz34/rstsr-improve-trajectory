# G3c-initial readability review

Reviewer: Kimi K3.1 Pro, low (`g3b-kimi-readability`, reused).
Status: complete on the frozen writer diff. Read-only; no source edits.

## Actionable findings

### R1. Split the Array API introduction into short paragraphs

`rstsr-core/src/docs/array_api_standard.md:3` combines the target, evidence
owner, package role, partial conformance, and link semantics in one dense
paragraph. Suggested replacement:

> RSTSR targets the Python Array API standard 2025.12, as reported by
> `rstsr_faer.api.__array_api_version__`.
>
> Conformance evidence comes from the faer-backed `rstsr_faer.api` namespace in
> [`rstsr-faer-py`](https://pypi.org/project/rstsr-faer-py/), validated with the
> official [`array-api-tests`](https://github.com/data-apis/array-api-tests)
> suite. RSTSR's `rstsr-faer-py-tests` harness owns the suite and specification
> pins. The Python package is a validation tool, not a general-use library.
>
> Conformance is partial. The status columns below map RSTSR's Rust surface to
> the standard; they are not a full-conformance verdict. The `/latest/` Python
> API links are navigation references and do not define the conformance target.

### R2. Split dense backend bullets into availability, behavior, and limitations

`rstsr/src/docs/cheatsheet_linalg.md:168-180` puts four operations, ownership,
three backend behaviors, and NumPy behavior into one paragraph. Lines 186-201
similarly combine generalized forms, side selection, homogeneous values,
ordering, ownership, and runtime requirements.

For `matrix_power`, keep shared availability and ownership together, then use:

- **CPU BLAS:** a singular base with a negative exponent returns `InvalidValue`;
  an in-place input is left unspecified.
- **CUDA/HIP:** the failed slice is NaN-filled and recorded in the poison slot
  by default; `linalg_check_info` enables `InvalidValue`.
- **`DeviceFaer`:** the result contains `inf`/`NaN` entries. NumPy raises an
  error.

For `eig`/`eigvals`, use separate short paragraphs or sub-bullets headed
**Generalized forms**, **Side and homogeneous options**, **Ownership**, and
**CUDA/HIP runtime requirement**. Apply corresponding separation to
`rstsr/src/docs/array_api_standard_extension.md:38-54`.

### R3. Remove repeated axis wording from the PinvRtol notice

`rstsr-linalg-traits/src/traits_def.rs:528-535` states trailing/leading axes and
then immediately restates them as last/first axes. Suggested replacement:

> **Order notice.** The matrix axes are the last two under `RowMajor` and the
> first two under `ColMajor`; all remaining axes form the batch. The batch shape
> is therefore `shape(x)[:-2]` under `RowMajor` and `shape(x)[2:]` under
> `ColMajor`. An [`Array`](PinvRtol::Array) tolerance broadcasts to that batch
> shape with right alignment under `RowMajor` (NumPy's rule) and left alignment
> under `ColMajor`.

## Optional taste

The opening fragment in `cheatsheet_linalg.md:3-9` could become "This page
illustrates the `rt::linalg` family on `DeviceFaer` using the `linalg` and `faer`
features." The current introduction is otherwise understandable.

No actionable wording issues were found in the format-link cleanup or PinvRtol
tracker note. The moved `lstsq` em dash is existing wording and needs no change.

## Follow-up after maintainer-requested simplification

Kimi K3.1 Pro low reviewed the compact `cheatsheet_linalg.md:91-114` replacement
and found no new actionable issue. The framing is clear, concise, appropriately
qualified, and does not imply that deferred per-function docstrings already
exist. The compact replacement resolves R2 by removing the dense multi-topic
paragraphs. R1 and R3 remain applicable to their separate surfaces.

# Phase 3 group L1: independent semantic review

Reviewer: `phase3-l1-glm` (GLM-5.4). Read-only review of
`/home/a/rstsr_pack/rstsr` at base `55147886` plus the uncommitted L1 changes
on `261217/docs-revamp`. No source edit, commit, fetch, cargo run or GPU run
was performed. All 17 families and the 10 associated types were reviewed in
full, not by sampling.

## 1. Verdict

**Commit-ready after two bounded Medium wording fixes.** No Critical or Major
finding. The RSTSR-side contracts (call forms, ownership/scratch/write-back,
shape/stack/order, defaults, drivers, device availability, panics, tuple
conversions) are correct against source on every family. The two Medium
findings are wrong statements about the *reference libraries* in
`# Notes of API accordance` (`matrix_power.md`, `cho_solve.md`); each is a
one-sentence fix and neither changes any RSTSR contract.

## 2. What was read

- Policy: `api-doc-conventions` skill, `references/linalg-traits.md`,
  `references/overload-patterns.md`.
- Inputs: `PHASE3-L1-NOTES.md`, `L1-SCOUT-A..D.md`, `L1-DOCODE-A..D.md`.
- Diff: `src/traits_def.rs` (docs column of the three `duplicate!` tables, the
  10 type docstrings), `tests/doc_draft.rs`, `doc_coverage.csv`,
  `linalg_differences.md`; the 17 new `src/docs/*.md` and the 17 new
  `tests/doc_draft/*.rs`.
- Source checked against: `blas_impl/{cholesky,cho_factor,cho_solve,ldl,
  solve_symmetric,det,slogdet,inv,matrix_power,lu,lu_factor,lu_solve,qr,
  solve_general,solve_triangular,norm}.rs`, `faer_impl/{batch,cholesky,det,
  slogdet,inv,matrix_power,qr,solve_general,solve_triangular,norm}.rs`,
  `ref_impl_blas.rs`, `stack.rs`; `rstsr-blas-traits` builders (`getrf`,
  `gesv`, `sysv`, `sytrf`, `potrf`, `trsm`), `map_lapack_info`,
  `overwritable_convert_with_order`, `normalize_axes_index`, `AxesIndex`
  `From` impls; CUDA/HIP `linalg/func_impl/` (HIP `linalg` is a symlink to the
  CUDA tree), `linalg/info.rs`, `linalg/doc.md`, `driver_impl/cusolver/solve/
  {sytrf,sysv,getri}.rs`, `cusolver_wrap/x_symbol.rs`, `flags.rs`.
- References: NumPy `48fecee545` (2.5.2), SciPy `dcd143708c` (2.1.0.dev0),
  LAPACK `6ec7f2bc4`, all under `~/Git-Others`; NumPy 2.5.4 / SciPy 1.18.1
  runtime for the two accordance checks in §3.

## 3. Findings

### Medium

**M1. `src/docs/matrix_power.md:133-134`** - wrong NumPy dtype statement.

> "NumPy promotes integer and boolean inputs to floating point."

False for `n >= 0`. `numpy/linalg/_linalg.py:750-753` returns the identity
with `dtype=a.dtype` for `n == 0` and uses plain `matmul` for `n > 0`; only
`n < 0` goes through `inv` and promotes. Runtime check (NumPy 2.5.4):
`matrix_power(int64, 2).dtype == int64`, `matrix_power(int64, 0).dtype ==
int64`, `matrix_power(bool, 2).dtype == bool`, `matrix_power(int64, -1).dtype
== float64`. The scout wrote only "(with promotion rules)"
(`L1-SCOUT-B.md:508`); the writer over-sharpened it.

Fix: "NumPy accepts integer and boolean inputs and keeps their dtype for
`n >= 0`; the inversion for `n < 0` promotes to floating point. RSTSR accepts
only `f32`, `f64` and their complex counterparts."

**M2. `src/docs/cho_solve.md:148-149`** - false singularity difference.

> "Singularity: SciPy calls LAPACK `?POTRS` and raises on its `info`, while
> RSTSR uses two triangular solves and does not detect a singular factor."

`?POTRS` has an argument-only `info` (`SRC/dpotrs.f:93-96`: `= 0` and `< 0`
only); SciPy's `_cho_solve` (`_decomp_cholesky.py:317-319`) raises only on
`info != 0`, which a singular factor never produces. Runtime check (SciPy
1.18.1): `cho_solve` on a factor with a zero pivot returns `[nan inf]`, no
error. So SciPy does not detect singularity either; the stated difference
does not exist. (The parallel sentence in `solve_triangular.md:170-171` is
correct: `?TRTRS` does report `info > 0` and SciPy raises `LinAlgError`.)

Fix: "SciPy calls LAPACK `?POTRS`, whose `info` reports argument errors only;
neither SciPy nor RSTSR detects a singular factor, and both return non-finite
entries."

### Low

**L1. `src/docs/solve_general.md:139-140`** - "A zero-size system and an
empty batch return empty results without a driver call." True for `M = 0`
(`gesv.rs:49-52`) but not for `M > 0, K = 0`: the driver is still called with
`nrhs = 0` (`gesv.rs:59-82`), so a singular `a` is still reported.
`solve_symmetric.md:156-157` states this correctly. Fix: "An `M = 0` system
and an empty batch return empty results without a driver call; a zero-width
right-hand side still runs the factorization, so a singular `a` is still
reported."

**L2. `src/traits_def.rs:685-687` (`LdlResult`)** - "`lu` ... is zero outside
the triangle that `perm` selects." `perm` is a row permutation; the triangle is
selected by `uplo` (`blas_impl/ldl.rs:65`, `ref_impl_ldl_into_f`). The phrase
is new in this diff (the base docstring had no such sentence). Fix: "zero
outside the `uplo` triangle".

**L3. `src/docs/solve_general.md:116-128`** - the stacked example's exact
output string (`[[[ 1.75 2]\n  [ 2.5 3]]\n\n [[ 0 0.5]\n  [ 0.5 0]]]`) is
asserted only by the doctest's hidden line 127. `tests/doc_draft/
solve_general.rs:261-264` asserts the 3-slice variant `[A, A2, A4] x
[B, B1, B2]`; the 2-slice `[A, A2] x [B, B1]` display is a prefix of it and is
not run as its own `doc_draft` assertion. Values are real; doc_draft-first
drift only. Fix (optional): add the 2-slice assertion to the test.

**L4. `src/docs/matrix_norm.md:39-42`, `src/docs/vector_norm.md:26-27`,
`NormOrd` docstring** - "an integer" for `ord`. Only `TryFrom<isize>` exists
(`traits_def.rs:1155-1160`); `2i32`/`2usize`/`2f32` do not compile, a bare
literal infers `isize`. Fix: "an `isize` (a bare integer literal infers
`isize`)".

**L5. `src/docs/lu.md:68-69`, `src/docs/lu_factor.md:62-63`** - "A singular
matrix is not an error: the factorization completes, and `u`/`lu` carries an
exactly zero pivot." True for exactly singular input; a numerically singular
matrix factors with a tiny pivot instead. `ldl.md:137-140` carries the right
qualifier and the LU pages do not. Fix: add the `ldl` qualifier, or write
"an exactly singular matrix".

### Not findings (checked, held)

- `inv.md:64-66` CUDA/HIP singular policy: `L1-DOCODE-B.md:711` advised
  caution, but the claim follows the general policy (`GETRF::run()` is
  `InfoRule::AnyNonzero`, `lapack_solve/getrf.rs:117`; `InfoSlot::report`
  poisons by default and raises under `linalg_check_info`, `info.rs:83-95`).
  Source-derived, consistent with `linalg/doc.md` §"Info and poison".
- `lu_ipiv_to_perm` applies swaps in reverse (`ref_impl_blas.rs:2071-2080`);
  `lu_solve.md:95-96` is correct.
- SciPy `qr` does have a `'raw'` mode at `dcd1437`
  (`_decomp_qr.py:62`); `qr.md:166` and the differences file are correct.
- Norm inputs: `TensorMut` is not an accepted by-value form, but `&mut_view`
  is accepted through `&TensorAny<DataMut<..>>` (`DataMut: DataAPI<Data = C>`,
  `storage/data.rs:390`); "including a mutable view" holds.

## 4. Per-family disposition (all checked against source)

| Family | Forms | Ownership / write-back | Shape / order / default | Drivers / errors | Devices | Example output asserted | Finding |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cholesky` | ok (O2: `a`, `(a, uplo)`, `Option`) | ok: ref fresh, mut/owned in place + write-back, Faer owned fresh; other triangle zeroed (`tril/triu`) | ok: Lower/Row, Upper/Col | ok: POTRF -> `InvalidValue` | ok: Faer no mut form | yes | - |
| `cho_factor` | ok (O2) | ok: `clean = a.is_ref()`; owned keeps other triangle | ok | ok | ok: no Faer | yes | - |
| `cho_solve` | ok (O2: `(c,uplo,b)`, `((c,uplo),b)`, `ChoFactorResult` by val/ref) | ok: `c` read-only even as `TensorMut`; `b` rules | ok: rank-relative rhs | ok: no singularity check | ok | yes | M2 |
| `ldl` | ok (O2: `a`, `(a,uplo)`, `(a,herm)`, `(a,herm,uplo)`) | ok: ref copied, owned/in-order overwritten (no write-back), off-order untouched; outputs fresh | ok: `Lower` under both orders; `perm` `(N,...)` Col | ok: info ignored, not an error | ok: CUDA 13.4 gate, HIP refusals + non-finite guard (`sytrf.rs:217-231,307-315`) | yes | L2 (type) |
| `solve_symmetric` | ok (O2: `(a,b)`, `+uplo`, `+hermi`, `+both`) | ok: `a` never written; mut `a` must fit batch | ok: Lower/Row, Upper/Col | ok: SYSV -> `InvalidValue`; K=0 still factors | ok: HIP `f32` only, `f64`/complex rhs refused, Hermitian refused entirely, non-finite guard (`sysv.rs:81-166,171`) | yes | - |
| `det` | ok (O0) | ok: ref fresh; mut in-order overwritten, off-order untouched, never written back; Faer owned fresh, no mut form | ok: 0-d / batch | ok: GETRF; Faer `-0`/`NaN` (runtime in test) | ok | yes | - |
| `slogdet` | ok (O0) | ok: all four kinds read-only | ok | ok | ok | yes | - |
| `inv` | ok (O0) | ok: in place + write-back; Faer SVD fresh, no mut form | ok | ok: GETRF+GETRI; CUDA = X=I solve (`getri.rs:72`) | ok | yes | - |
| `matrix_power` | ok (O0, `isize`) | ok; unspecified on error | ok: shape checked before `n = 0` | ok | ok | yes | M1 |
| `lu` | ok (O2: `a`, `(a, permute_l)`) | ok: ref fresh; owned/in-order overwritten, not returned; off-order untouched; outputs fresh | ok: `p (…,M)`, `l (…,M,K)`, `u (…,K,N)` | ok: `run_with_info`, singular not an error | ok: no Faer | yes | L5 |
| `lu_factor` | ok (O0) | ok: in place + write-back, shares storage | ok: `piv (…,K)` | ok | ok | yes | L5 |
| `lu_solve` | ok (O2: 5 forms, optional `trans`) | ok: factors read-only | ok | ok: `CN` refused, no GETRS, no singularity check, `permute_l` result refused | ok | yes | - |
| `qr` | ok (O2: `a`, `QrMode`, `&str`) | ok: owned consumed but factored from a view; in-order mut scratch; off-order untouched; outputs fresh | ok: reduced/complete shapes; zero-size identity | ok: GEQRF+ORGQR/UNGQR | ok: Faer no mut form | yes | - |
| `solve_general` | ok (O0) | ok: `a` read-only; Faer-only (mut `a`, ref `b`) confirmed (CPU/CUDA have 3 impls, Faer 4) | ok: rank-relative on BLAS/CUDA, 1-D-only on Faer (`batch.rs` solve_plan) | ok: GESV -> `InvalidValue` | ok | 2-slice only in doctest | L1, L3 |
| `solve_triangular` | ok (O2: `(a,b)`, `+uplo`, `Option`) | same as `solve_general` | ok: Lower/Row, Upper/Col (`trsm.rs:54-57`) | ok: TRTRS-free (TRSM), no singularity check | ok | yes | - |
| `matrix_norm` | ok (O2: 5 forms + `MatrixNormArgs`) | ok: read-only | ok: `keepdims` placement; GESDD failure kinds | ok: `resolve_matrix` before empty | ok | yes | L4 |
| `vector_norm` | ok (O2: 7 forms + `VectorNormArgs`) | ok | ok: `AxesIndex` rules, `AxisError`/`InvalidValue`, `()` empty list (tested `:165-180`) | ok: `resolve_vector` first | ok | yes | L4 |

Types: `ChoFactorResult`, `SLogDetResult`, `LuResult` (incl. the two
panicking `Option<P>` conversions, `traits_def.rs:795-825`), `LuFactorResult`,
`LdlResult`, `QrResult`, `QrMode` (`TryFrom<&str>` exact), `NormOrd`,
`MatrixNormArgs`, `VectorNormArgs` (every `TryFrom` row in
`traits_def.rs:1197-1335` matches the prose). `doc_coverage.csv`: all 17
`family:` and 10 `type:` rows are `done`/`P3-L1`; overload labels agree with
the presence/absence of `# Call forms`. `_f` and trait rows are title + `See
also` pointers, as the eigh exemplar.

Displayed-output check: every `// ` output line in the 17 docstrings appears
verbatim in its `doc_draft` file, except code comments and the L3 case.

## 5. Evidence classes

- **Runtime-verified (writer's `doc_draft` run, 159 + 70 passed; doctests 37
  passed - reported in `PHASE3-L1-NOTES.md` §6, not re-run here to avoid
  contending for the lead's target lock):** Faer and OpenBLAS examples,
  singular behavior on Faer (`-0`/`NaN`, `(0,-inf)`/`(NaN,NaN)`) and OpenBLAS
  (`InvalidValue`), ownership forms, order examples, norm spellings.
- **Source-derived (not run):** every CUDA/HIP statement (device availability,
  NaN-fill + poison vs `linalg_check_info`, CUDA 13.4 `Xhetrf/Xhetrs` gate,
  HIP `ldl`/`solve_symmetric` refusals and non-finite guard), and the five
  CPU BLAS devices other than OpenBLAS (same symlinked `blas_impl`; all six
  have `gesv/getrf/getri/potrf/sysv/sytrf(+hetrf)` in both the `lapack` and
  `lapacke` driver sets). The docstrings already mark these per device and
  make no "verified" claim.
- **Runtime-verified by this reviewer:** M1 (NumPy 2.5.4 dtype), M2 (SciPy
  1.18.1 `cho_solve`), and the `solve_triangular` contrast (SciPy raises).

## 6. Out of scope (unchanged from the writer's list)

The stale test comments, the `cheatsheet_linalg.md` SciPy `mode="complete"`,
and the `array_api_standard_extension.md` `Xhetrs` attribution remain as in
`PHASE3-L1-NOTES.md` §5.

## 7. Delta re-review (2026-12-19 01:05, after the writer's fix pass)

Scope: the exact current text at each round-1 finding, plus the files edited
after 00:53 (`cho_factor`, `cho_solve`, `inv`, `ldl`, `lu_solve`,
`matrix_power`, `lu_factor`, `det`, `slogdet`, `lu`, `qr`, `solve_general`,
`traits_def.rs`). Read-only; no cargo run.

| Finding | Status | Current text |
| --- | --- | --- |
| M1 | fixed | `matrix_power.md:159-162`: "NumPy accepts integer and boolean inputs and keeps their dtype for `n >= 0`; the inversion for `n < 0` promotes to floating point". |
| M2 | fixed | `cho_solve.md:171-173`: "`?POTRS`, whose `info` reports argument errors only; neither SciPy nor RSTSR detects a singular factor, and both return non-finite entries". |
| L1 | fixed | `solve_general.md:146-148`: `M = 0` / empty batch without a driver call; zero-width rhs still factorizes, singular `a` still reported. |
| L2 | **partly** | `traits_def.rs:685-689`: the "triangle that `perm` selects" phrase is gone and the new clause "`lu` ... can have nonzero entries outside that triangle" is correct. The retained clause "`lu` itself is dense with a unit diagonal" is false for a pivoted slice: the source applies partial-row interchanges after setting the diagonal (`ref_impl_blas.rs:2404-2455`), and the family's own asserted example shows `lu = [[1, 1], [1, 0]]` (`doc_draft/ldl.rs:148`, displayed at `ldl.md:114-116`). This clause pre-existed and was not flagged in round 1. |
| L3 | fixed | `solve_general.md` second example replaced by the asserted 3-system RowMajor/ColMajor form (`doc_draft/solve_general.rs:263`); F-order data checked to encode the same `A, A2, A4 x B, B1, B2`. |
| L4 | fixed | `matrix_norm.md:40`, `vector_norm.md:26-27`, `NormOrd` doc (`traits_def.rs:1241-1244`): "an `isize` (a bare integer literal infers `isize`)". |
| L5 | fixed | `lu.md:66-68`, `lu_factor.md:61-63`: "exactly singular ... A matrix that is singular only numerically factors with a tiny pivot instead". |

New visible examples (11 doctests): `cho_factor` order example, `cho_solve`
per-matrix vector rhs, `inv`/`det`/`slogdet`/`matrix_power` `[2,2,3]`
ColMajor-vs-RowMajor, `ldl` `perm` placement, `lu_factor`/`lu` `[2,2,3]`
pivot/permutation axis, `qr` `[2,2,3]` factor shapes, and the `qr`
sign-normalized example moved under `# Elaborated examples`. All values and
shapes verified by hand against the layout rules; no regression. The contract
sections (Parameters/Returns/Device support/Panics/Numerical notes) of the
other edited families are unchanged from round 1; the new `slogdet.md` and
`qr.md` Returns delegate to `SLogDetResult` (`traits_def.rs:940-942`, dtypes
present) and `QrResult` (`traits_def.rs:1028-1032`, both orders present).
Displayed-output check passes for all 17 docstrings.

**Remaining blocker: one Medium - the `LdlResult` "unit diagonal" clause.**
Fix: replace "`lu` itself is dense with a unit diagonal; before the row
permutation is applied it can have nonzero entries outside that triangle" with
"`lu` itself is dense; before the row permutation is applied it is in general
neither unit-diagonal nor triangular". No Critical or Major finding.

# RSTSR linalg and SciPy-adjacent API inventory — exports and idiom map

Read-only evidence artifact for the NumPy/SciPy cheatsheet redesign, 2026-12-17.
This is trajectory evidence, not public prose; do not copy it into the book.

- **RSTSR baseline:** HEAD `7e88c4fc3d8bef4d150ee8772d04df7e26bfd95f` (clean worktree).
- **Reference checkouts used:** NumPy `48fecee545` (`v2.5.2`); SciPy `791ccf2df0` (`2.0.0.dev0`). RSTSR does not pin a SciPy version.
- **Scope:** `rt::linalg` (feature `linalg`), the optional `rt::sci` (feature `sci`), `rt::tblis` (feature `tblis`), `rt::dlpack` (feature `dlpack`), and CUDA/HIP device extensions that change linalg behavior. Core tensor API is covered by the separate core inventory. Out of scope: matmul/tensor-core/stream/pinned APIs, archived branches/old plans, builds, and test execution.
- **Evidence in this pass:** source and rustdoc reading, canonical docs/book reading, static test-file mapping, and NumPy/SciPy reference source reading only. **No build, test, Python parity, or conformance run was performed.** See the evidence rubric below.

## 1. Evidence rubric

The redesign brief's levels are used verbatim; they identify *available evidence*, not automatic proof, and do not subsume one another.

| Level | Meaning in this artifact |
|--|--|
| E0 | Export or symbol presence at a public path (mechanical inventory). |
| E1 | Documented behavior (rustdoc/module docs, canonical cheatsheet/extension/API docs, book). Documentation may be stale; wrong E1 claims are flagged in §6. |
| E2 | RSTSR test evidence: an in-repo test artifact exercising the item exists. **Static presence only; not run.** |
| E3 | Python reference or conformance evidence: NumPy/SciPy reference source/docs and/or in-repo parity blocks. **Static only; no parity was executed.** |
| E4 | Backend-specific test evidence: CUDA/HIP linalg test suites, and the `EighArgs` CUDA/HIP tests. **Static only; not run and not generalized to other devices.** |

- E0 never proves semantic equivalence. Export presence is recorded separately from tests and documentation; a row can be E0-only.
- E2/E4 presence is not pass evidence and does not mean every overload is covered. E4 is recorded only for CUDA/HIP plus the `EighArgs` builder tests; no GPU execution happened.
- E3 includes NumPy/SciPy source/docs used to verify reference behavior and existing canonical parity blocks; it is not a claim that parity passed.
- Source inspection used to reconcile a doc claim outside the documented contract is recorded as `source-check` in notes. It is **not** promoted to E1; claims resting only on source inspection are listed in §7 as unverified/runtime-needed.
- Rows in `linalg-exports.csv` use `E0; E1; E2; E3` for all 38 linalg functions; the 25 CUDA/HIP entries add an `E4(...)` qualifier. Types/traits mostly carry `E0; E1`, with test evidence attributed to their paired function in notes.

## 2. Included files, schema, and how to filter

Exactly two files were written (no source files, no generator, no temp artifacts remain):

- `cheatsheet-inventory/linalg-exports.csv` — 388 data rows.
- `cheatsheet-inventory/linalg-idiom.md` — this report.

CSV columns:

`canonical_name, aliases, kind, module_surface, feature_backend, defining_export_source, user_facing, prelude_visible, evidence, suggested_status, book_candidate, notes`

- `kind`: `function`, `function_fallible`, `trait`, `struct`, `enum`, `type_alias`, `enum_variant`, `method`, `builder_method`, `trait_method`, `impl_helper`, `re_export`. (`force_mut` is a `method` enabled by a core trait; its alias column says so.)
- `module_surface` is the user-facing path; all prelude-visible `rt::linalg` rows are also at `rstsr::prelude::linalg`, the `rstsr_traits`/`rstsr_structs`/`rstsr_funcs` linalg groups, and `rstsr_linalg_traits::prelude`. For `rt::sci`/`rt::tblis`/`rt::dlpack`, module paths and preludes are noted in `notes`/`aliases` and in §3.
- `feature_backend` names the baseline plus optional backend/feature tags. `linalg; baseline faer + CPU BLAS + CUDA/HIP` means the ordinary form is present on all three; form-specific exceptions are in `notes`.
- `user_facing=no` marks crate-public implementation helpers (`ref_impl_blas`, `faer_impl`, `stack`, native cdist kernels) that are not user API. `user_facing=yes (module-only)` marks public helpers not forwarded by the prelude.
- `prelude_visible=no` is used for unresolved/prelude-gap names, module-only helpers, and developer helpers. It is **not** a statement that the item is not public.
- `suggested_status` uses the redesign brief's statuses: `direct`, `different`, `conditional`, `not available`, `RSTSR extra`; it is a recommendation for the redesigned page, not an API guarantee. No candidate is `not available`; non-baseline features are `conditional` with a backend/feature tag.
- `book_candidate`: `C01`–`C20` are the 20 primary candidate entries (§5); `secondary` marks `ldl`/`schur` as add-if-space (§5). `_f` twins have blank `book_candidate` and say they share the infallible row.
- `aliases`: true alternate type names (`EighArgs`↔`EighArgs_Builder`, `SVDArgs`↔`SVDArgs_Builder`); trait-method paths are generally in `notes`/`canonical_name`.
- Source/evidence notes are raw trajectory evidence; the "direct" statuses assume the brief's canonical baseline, **DeviceFaer + linalg + row-major** unless a tag says otherwise.

## 3. Counts and reconciliation

### 3.1 `rt::linalg` (`rstsr-linalg-traits`; feature `linalg`)

| Category | Prelude-visible (`rt::linalg`) | Additional public, not in prelude | Total |
|--|--:|--:|--:|
| Free functions | 76 (38 infallible + 38 `_f`) | 2 generic dispatchers (`traits_def::func`, `func_f`) | 78 |
| API traits | 37 | 1 (`ExpmAPI`) | 38 |
| Public types | 26 | 1 (`PinvResult`) | 27 |
| Enum variants | 20 | — | 20 |
| Methods (non-builder) | 6 + 2 derived `default` | — | 8 |
| Builder methods | 13 (`EighArgs`: 9; `SVDArgs`: 4) | — | 13 |
| Developer helpers | — | 91 | 91 |
| **Total** | **180** | **95** | **275** |

Reconciliation:

- 38 functions are `cho_factor, cho_solve, cholesky, coshm, cosm, det, eig, eigh, eigvals, eigvalsh, expm, fractional_matrix_power, funm, inv, ldl, logm, lstsq, lu, lu_factor, lu_solve, matrix_norm, matrix_power, matrix_rank, pinv, qr, schur, slogdet, sinhm, sinm, solve_general, solve_symmetric, solve_triangular, sqrtm, svd, svdvals, tanhm, tanm, vector_norm`; each has an `_f` twin. All 76 are prelude-exported.
- Traits: 38; 37 exported by `rstsr_traits`; **`ExpmAPI` is defined but omitted** (unresolved name; §6.1).
- Types: 27; 26 exported by `rstsr_structs`; **`PinvResult` is defined but omitted** (unresolved name; §6.1). 25 explicit structs/enums/type aliases (`EighArgs`/`SVDArgs` count as aliases) + 2 derive_builder builder types (`EighArgs_Builder`, `SVDArgs_Builder`) = 27.
- 91 developer helpers: `ref_impl_blas` 42 public functions; `faer_impl` 21 public functions + `NormReal` trait; `stack` 9 public functions + 3 public structs (`StackLayout`, `SolvePlan`, `LstsqPlan`) + 15 public methods = 27. These are separated with `user_facing=no`, `prelude_visible=no`; they must not be added to the prelude counts. `prelude_dev` is excluded as non-user API. Filtering the CSV for `kind=trait` in linalg scope therefore yields 39 rows: the 38 API traits plus the developer `NormReal` trait.
- The 180 prelude rows are 76 functions + 37 traits + 26 types + 20 variants + 6 methods + 2 defaults + 13 builder methods. Not all are "table rows": candidates are in §4–§5.
- `EighArgs`/`SVDArgs` are aliases of their `_Builder` types; `EighArgs_`/`SVDArgs_` are the built structs accepted directly by `eigh`/`svd`.
- `rt::linalg` re-exports all three prelude groups (`rstsr/src/prelude.rs:172-177`); `rt` alone does not glob linalg functions, so use `rt::linalg::*`. There is no `rstsr::linalg` root item; the `linalg` feature is required.

### 3.2 Optional SciPy-adjacent surfaces

| Surface | Prelude-visible | Additional public, not in prelude | Total CSV rows |
|--|--:|--:|--:|
| `rt::sci` (feature `sci`) | 40: 6 funcs, 4 traits, 18 structs, 4 constructors, 8 trait methods | 8: 4 Lebedev module helpers, 4 native cdist kernels | 48 |
| `rt::tblis` (feature `tblis`) | 11: 6 funcs, 2 traits, 3 trait methods | 5: `tensordot_with_output`, `tensordot_with_output_f`, `from_tblis_tensor`, 2 re-exports (`PathOptimizer`, `tblis::prelude`) | 16 |
| `rt::dlpack` (feature `dlpack`) | 35: 11 funcs, 3 traits, 5 types, 11 methods, 5 trait methods | 6: 4 dtype aliases (`Complex32`, `Complex64`, `f16`, `bf16`), `dlpark`/`rstsr_raise` re-exports | 41 |
| CUDA/HIP linalg-relevant extensions | 8: `DeviceCuda`, `DeviceHip`, `LinalgPoison`, `poisoned`, `poisoned_f`, `CudaRuntimeFlags`, `default_flags`, `set_default_flags` | — | 8 |

- `rt::sci` prelude exports: 6 functions (`cdist`, `cdist_f`, `lebedev_rule`, `lebedev_rule_f`, `lebedev_rule_from_degree`, `lebedev_rule_from_degree_f`), 4 traits, 17 metrics + `LebedevQuad`. Constructors: `MetricMinkowski::new`, `MetricCosine::new`, `MetricCorrelation::new`, `MetricJensenShannon::new`. Module paths include `rt::sci::distance::*` and `rt::sci::integrate::*`.
- `rt::tblis` prelude exports `einsum`, `einsum_f`, `einsum_with_output`, `einsum_with_output_f`, `tensordot`, `tensordot_f`, and the two traits. `tensordot_with_output*` and `from_tblis_tensor` are public but **not** in the prelude; `PathOptimizer` and raw `tblis::prelude` are module re-exports only. `rt::tblis::tensordot` is a TBLIS-backed conversion to einsum; core `rt::tensordot` is the native path.
- `rt::dlpack` prelude includes 11 functions, 3 traits, 5 types (`DlpackExport`, `DataDlpack`, `DlpackForeignOwner`, `TensorDlpack`, `TensorDlpackShared`). `force_mut` is enabled on imported tensors via core `DataForceMutAPI` (unsafe escape hatch). Dtype aliases and crate-root re-exports are module-only.
- Device rows cover only what changes linalg behavior; matmul/cuTENSOR/stream/event/pinned APIs are out of scope.

### 3.3 Coverage reconciliation

- **Extension page (`array_api_standard_extension.md`):** 17 linalg rows (table lines 5–29) out of 38 functions. 21 functions are not table rows: `cho_factor`, `cho_solve`, `cosm`, `coshm`, `expm`, `fractional_matrix_power`, `funm`, `ldl`, `logm`, `lstsq`, `lu`, `lu_factor`, `lu_solve`, `schur`, `sinhm`, `sinm`, `solve_symmetric`, `solve_triangular`, `sqrtm`, `tanhm`, `tanm`. Its backend notes cover them (with several stale "BLAS devices only" claims; §6.3).
- **Canonical tests (`rstsr/tests/cheatsheet_linalg.rs`):** 13 test functions, covering 17 base linalg functions: `eigh` (standard + generalized), `eigvalsh`, `eig`, `eigvals`, `cholesky`, `qr`, `svd`, `solve_general`, `solve_triangular`, `inv`, `pinv`, `det`, `slogdet`, `matrix_power`, `matrix_rank`, `matrix_norm`, `vector_norm`. Matching parity blocks exist in `rstsr/tests/cheatsheet_linalg.py`; no parity was run. The other 21 functions have no canonical cheatsheet test/parity block.
- **Other RSTSR tests:** all 38 functions have BLAS test-body coverage under `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/` (37 files; `norm.rs` covers both norms), and faer linalg-traits tests cover the baseline-supported subset (`rstsr-linalg-traits/tests/test_faer_func/func_f64.rs`, `func_c64.rs`). This is why all 38 functions carry E2.
- **Backend tests (E4):** CUDA tests under `crates-device/rstsr-cuda/tests/linalg_func/func_f64/` cover 25 entries in 24 files (`norm.rs` again covers both norms); HIP has the mirrored test tree and shares the CUDA linalg implementation; `crates-device/rstsr-cuda/tests/entry_develop/test_linalg_entries.rs` exercises `EighArgs` (including refusals and driver checks). None were run. No `SVDArgs`-specific test was found.
- **Book (`book/docs/numpy-cheatsheet.mdx`):** 25 linalg table rows (lines 463–510) covering 14 distinct functions; the canonical `cheatsheet_linalg.md` has 18 distinct full-path linalg names. Candidate map C01–C15 (+ secondary `ldl`, `schur`) covers all 38.
- **Sci/TBLIS/DLPack optional surfaces:** no canonical cheatsheet tests or parity blocks. In-crate tests exist (Sci cdist/lebedev unit tests in `rstsr-sci-traits/src/{distance,integrate}/...`; TBLIS tests in `einsum_impl.rs`/`tensordot_impl.rs`; DLPack integration tests in `crates-interop/rstsr-cpu-dlpack/tests/{dtype,export,import,force_mut}.rs`). Static E2 only.

## 4. Family map — all 38 linalg functions

The baseline is **DeviceFaer + linalg + row-major**. "Baseline" means the default call works on DeviceFaer with the feature enabled. Backend tags in the last column are optional definitions; form-specific exceptions are spelled out. Evidence for every row: E0, E1, E2, E3 (static); `E4*` marks the 25 entries with CUDA/HIP backend tests (static). NumPy/SciPy calls are idiomatic reference forms, not exhaustive.

### 4.1 Hermitian eigenvalue problems

| Function | NumPy/SciPy idiom | RSTSR idiom | Status | Baseline / caveat | E4* | Candidate |
|--|--|--|--|--|--|--|
| `eigh` | `np.linalg.eigh(a)`; `scipy.linalg.eigh(a, lower=True)`; generalized `scipy.linalg.eigh(a, b, lower=True, type=...)` | `eigh(&a)`, `eigh((&a, uplo))`, `eigh((&a, &b))`, `eigh((&a, &b, uplo, type))` | direct | Real ascending `w`; eigenvectors real `T::Real`; default uplo = device order (Lower row-major); generalized tuples work on baseline faer, CPU BLAS and CUDA/HIP; in-place `a.view_mut()` writeback is CPU BLAS+CUDA/HIP only; subsets unsupported; builder C16 | yes | C01 |
| `eigvalsh` | `np.linalg.eigvalsh(a)`; `scipy.linalg.eigh(a, eigvals_only=True)`; generalized `scipy.linalg.eigh(a, b, eigvals_only=True, type=...)` | `eigvalsh(&a)`, `eigvalsh((&a, uplo))`; generalized `((&a, &b, ...))` | direct | Standard on all; generalized exists on CPU BLAS+CUDA/HIP but **not baseline faer** (use `eigh` there); `EighArgs` needs `.eigvals_only(true)` | no | C01 |

### 4.2 General eigenvalue problems

| Function | NumPy/SciPy idiom | RSTSR idiom | Status | Baseline / caveat | E4* | Candidate |
|--|--|--|--|--|--|--|
| `eig` | `np.linalg.eig(a)`; `scipy.linalg.eig(a, left=False, right=True)`; generalized `scipy.linalg.eig(a, b)` | `eig(&a)`; `eig((&a, EigSide::Left))`; generalized `eig((&a, &b, side))`; homogeneous marker `Homogeneous` | different | Always complex, unsorted; right-only standard on faer+BLAS+CUDA/HIP (HIP capability/safety refusals); generalized/left/both/Homogeneous are BLAS-only; inputs are scratch; in-place writeback BLAS+CUDA/HIP only; SciPy/NumPy dtype behavior differs (§6.2) | yes, standard only | C02 |
| `eigvals` | `np.linalg.eigvals(a)`; `scipy.linalg.eigvals(a)`; generalized `scipy.linalg.eigvals(a, b)` | `eigvals(&a)`; generalized `eigvals((&a, &b))`; homogeneous `eigvals((&a, Homogeneous))` | different | Returns the tensor directly (always complex, unsorted); generalized and Homogeneous are BLAS-only; inputs are scratch; generalized `eigvalsh` is a different function | yes, standard only | C02 |

`Homogeneous`/`EigSide` are currently over-exported relative to their backend support: all three families export `EigSide` and `Homogeneous`, but `Left`/`Both`, generalized `eig`/`eigvals`, and homogeneous forms are BLAS-only; CUDA/HIP refuse them and faer has no builder/left forms.

### 4.3 Cholesky, QR, SVD

| Function | NumPy/SciPy idiom | RSTSR idiom | Status | Baseline / caveat | E4* | Candidate |
|--|--|--|--|--|--|--|
| `cholesky` | `np.linalg.cholesky(a)`; `scipy.linalg.cholesky(a, lower=True)` | `cholesky(&a)`; `cholesky((&a, Upper))` | direct | Returns the factor; default Lower row-major (SciPy defaults to upper; pass `lower=True`); non-PD raises on CPU BLAS/faer, CUDA/HIP default poison+NaN unless `linalg_check_info`; in-place writeback BLAS+CUDA/HIP only | yes | C03 |
| `cho_factor` | `scipy.linalg.cho_factor(a, lower=True)` | `cho_factor((&a, Lower))` -> `ChoFactorResult { c, uplo }` | conditional | **Not baseline faer**; CPU BLAS+CUDA/HIP only; read-only input zeroes the unused triangle; `ChoFactorResult` converts to/from `(c, uplo)` | yes | C04 |
| `cho_solve` | `scipy.linalg.cho_solve((c, lower), b)` | `cho_solve(((&c, Lower), &b))`; also `(&result, &b)` / flat `(&c, Lower, &b)` | conditional | Not baseline faer; CPU BLAS+CUDA/HIP; b may be solved in place | yes | C04 |
| `qr` | `np.linalg.qr(a)` (reduced); `scipy.linalg.qr(a, mode="economic")`; `scipy.linalg.qr(a, mode="full")` | `qr(&a)` (Reduced); `qr((&a, QrMode::Complete))` | different | RSTSR default is Reduced; SciPy default is full -> use Complete; no pivoting/raw mode; returned `QrResult` converts to `(q, r)`; mutable input may be scratch | yes | C05 |
| `svd` | `np.linalg.svd(a)`; `scipy.linalg.svd(a)`; `np.linalg.svd(a, full_matrices=False)` | `svd(&a)` (full); `svd((&a, false))` (reduced) | direct | `SVDResult` -> `(u, s, vt)`; full U differs by backend (non-unique factors); complex `vt` on faer unverified (§7); builder C16 | yes | C06 |
| `svdvals` | `np.linalg.svdvals(a)`; `scipy.linalg.svdvals(a)` | `svdvals(&a)` | direct | Singular values only; `SVDArgs` for svdvals requires `.full_matrices(None)`; all three families | yes | C06 |

### 4.4 Solvers, inverse, pseudoinverse

| Function | NumPy/SciPy idiom | RSTSR idiom | Status | Baseline / caveat | E4* | Candidate |
|--|--|--|--|--|--|--|
| `solve_general` | `np.linalg.solve(a, b)`; `scipy.linalg.solve(a, b, assume_a="gen")` | `solve_general((&a, &b))`; in-place `b.view_mut()` | direct | A is first; no auto structure detection and no `transposed`; singular CPU BLAS raises, CUDA/HIP default poison+NaN; faer baseline handles ordinary solves | yes | C07 |
| `solve_triangular` | `scipy.linalg.solve_triangular(a, b, lower=True)` | `solve_triangular((&a, &b, Lower))`; bare form uses device order | different | Default is Lower row-major, while SciPy defaults to `lower=False` (upper); no `trans`/`unit_diagonal`; b may be solved in place; all three families | yes | C07 |
| `solve_symmetric` | `scipy.linalg.solve(a, b, assume_a="sym")` / `"her"` | `solve_symmetric((&a, &b))`, `((&a, &b, hermi))`, `((&a, &b, uplo))`, `((&a, &b, hermi, uplo))` | conditional | **Not baseline faer**; CPU BLAS+CUDA/HIP only; SYSV/HESV-style indefinite symmetric factorization (not Cholesky); default hermi=true, uplo=device order; HIP refuses f64/c32/c64 symmetric solves with RHS | yes | C07 |
| `inv` | `np.linalg.inv(a)`; `scipy.linalg.inv(a, overwrite_a=True)` | `inv(&a)`; `inv(a.view_mut())` | direct | CPU BLAS errors on singular (as NumPy/SciPy); faer uses SVD-based inverse (new tensor; singular behavior unverified); CUDA/HIP default poison+NaN; in-place writeback BLAS+CUDA/HIP only | yes | C08 |
| `pinv` | `np.linalg.pinv(a)`; `scipy.linalg.pinv(a, *, atol=None, rtol=None)` | `let r = pinv(&a); r.pinv`; `pinv((&a, atol, rtol))` | different | Returns `PinvResult { pinv, rank }`, not a tensor; `PinvResult` is not prelude-exported; bare `pinv((a, atol, rtol))` on CPU BLAS+CUDA/HIP; faer also accepts 2-tuple/PinvRtol/array forms; default rtol = max(M,N)*eps (SciPy; NumPy default rcond=1e-15); no `hermitian`; rank is the max rank over the batch (§6.1, §7) | yes | C09 |

### 4.5 Determinant, rank, power, norms

| Function | NumPy/SciPy idiom | RSTSR idiom | Status | Baseline / caveat | E4* | Candidate |
|--|--|--|--|--|--|--|
| `det` | `np.linalg.det(a)`; `scipy.linalg.det(a)` | `det(&a)` | direct | Baseline faer returns 0 for singular (like NumPy/SciPy); CPU BLAS+CUDA/HIP compute via `slogdet`/`GETRF` and **error** on a singular slice (§6.4); batch shape | yes | C10 |
| `slogdet` | `np.linalg.slogdet(a)` (SciPy 2.0 removed `scipy.linalg.slogdet`) | `slogdet(&a)` -> `SLogDetResult { sign, logabsdet }` | direct | Baseline faer returns `(0, -inf)` on singular; CPU BLAS+CUDA/HIP error on singular; sign is input dtype, logabsdet real; batch shape; use NumPy for SciPy 2.0 | yes | C10 |
| `matrix_power` | `np.linalg.matrix_power(a, n)` (SciPy 2.0 removed `scipy.linalg.matrix_power`) | `matrix_power((&a, n))` | different | Negative n inverts; singular base with n<0: faer gives inf/NaN, CPU BLAS errors (GETRF), CUDA/HIP default poison+NaN (NumPy raises); in-place writeback CPU BLAS+CUDA/HIP only; all three families | yes | C11 |
| `matrix_rank` | `np.linalg.matrix_rank(a, rtol=...)` (SciPy 2.0 removed `scipy.linalg.matrix_rank`) | `matrix_rank(&a)`; `matrix_rank((&a, rtol))` | direct | Default rtol = max(M,N)*eps; scalar or per-matrix `MatrixRankRtol`; returns rank tensor; all three families; use NumPy for SciPy 2.0 | yes | C11 |
| `matrix_norm` | `np.linalg.matrix_norm(a, ord)`; `scipy.linalg.norm(a, ord)` | `matrix_norm(&a)`; `matrix_norm((&a, ord))` | different | Default Fro; accepts `'fro'`, `'nuc'`, ±1, ±2, ±inf (numeric), or `(ord, keepdims)`; only the last two axes (first two under col-major), no axis argument; string `"inf"` is rejected (§6.5); all three families | yes | C12 |
| `vector_norm` | `np.linalg.norm(a, ord)` (vector); `np.linalg.vector_norm(a, ord)` | `vector_norm(&a)`; `((a, ord))`; `((a, (ord, axes)))`; `((a, (ord, axes, keepdims)))` | different | Default 2; any real p, ±inf, NormOrd; string `"inf"` is rejected; use `f64::INFINITY` or `NormOrd::Inf` (§6.5); all three families | yes | C12 |

### 4.6 LU, LDL, Schur, least squares

| Function | NumPy/SciPy idiom | RSTSR idiom | Status | Baseline / caveat | E4* | Candidate |
|--|--|--|--|--|--|--|
| `lu` | `scipy.linalg.lu(a)` (SciPy default returns a permutation matrix) | `lu(&a)`; `lu((&a, true))` for `permute_l` | conditional | **Not baseline faer**; CPU BLAS+CUDA/HIP; `LuResult { p, l, u }`; p is 0-based row indices (SciPy `p_indices=True`); `permute_l=true` -> p=None, l=P L; input may be consumed | yes | C13 |
| `lu_factor` | `scipy.linalg.lu_factor(a)` | `lu_factor(&a)` -> `LuFactorResult { lu, piv }` | conditional | Not baseline faer; CPU BLAS+CUDA/HIP; packed factors + 0-based pivots; in-order owned/mutable input may be destroyed | yes | C13 |
| `lu_solve` | `scipy.linalg.lu_solve((lu, piv), b)` | `lu_solve(((&lu, &piv), &b))`; also `(&LuFactorResult, &b)` / `(&LuResult, &b)` / flat `(&lu, &piv, &b)`; optional `FlagTrans` | conditional | Not baseline faer; CPU BLAS+CUDA/HIP; singular U yields inf/NaN; a 2-D b next to a stacked factor is a batch of vectors | yes | C13 |
| `ldl` | `scipy.linalg.ldl(a)` | `ldl(&a)`; `ldl((&a, false))` for complex symmetric | conditional | **Secondary candidate**; not baseline faer; CPU BLAS+CUDA/HIP; defaults hermitian=true, Lower; `LdlResult { lu, d, perm }`; singular D is not an error on CPU BLAS; HIP refuses complex Hermitian LDL | yes | secondary |
| `schur` | `scipy.linalg.schur(a)` (default `output="real"`, `sort=None`) | `schur(&a)` -> `SchurResult { t, z, sdim }` | conditional | **Secondary candidate**; not baseline faer; CPU BLAS only; real input gives real quasi-triangular Schur form, complex input complex form; sdim always None; no `output="complex"`/sort; input is scratch | no | secondary |
| `lstsq` | `np.linalg.lstsq(a, b, rcond=...)`; `scipy.linalg.lstsq(a, b, cond=...)` | `lstsq((&a, &b))`; `lstsq((&a, &b, rcond))` | conditional | Not baseline faer; CPU BLAS only (GELSD); `LstsqResult` -> `(x, residuals, rank, s)` matching NumPy/SciPy order; default rcond = eps*max(M,N) (NumPy 2.x; SciPy default eps); SciPy residual convention; b untouched; owned/mutable a can be destroyed; rcond<=0/>=1 is LAPACK-build-dependent; no auto rcond heuristic | no | C14 |

### 4.7 Matrix functions, exponential, trigonometric/hyperbolic

| Function | NumPy/SciPy idiom | RSTSR idiom | Status | Baseline / caveat | E4* | Candidate |
|--|--|--|--|--|--|--|
| `sqrtm` | `scipy.linalg.sqrtm(a)` | `sqrtm(&a)` -> `MatrixFunctionResult` | conditional | Not baseline faer; CPU BLAS only; SciPy singular-PSD rule; use `.into_complex()`/`.into_real()` | no | C15 |
| `logm` | `scipy.linalg.logm(a)` | `logm(&a)` -> `MatrixFunctionResult` | conditional | Not baseline faer; CPU BLAS only; singular matrix errors | no | C15 |
| `funm` | `scipy.linalg.funm(a, func)` | `funm((&a, f))` -> `MatrixFunctionResult` | conditional | Not baseline faer; CPU BLAS only; closure is analytic on complex scalars | no | C15 |
| `fractional_matrix_power` | `scipy.linalg.fractional_matrix_power(a, p)` | `fractional_matrix_power((&a, p))` -> `MatrixFunctionResult` | conditional | Not baseline faer; CPU BLAS only; any real p; singular + negative power errors | no | C15 |
| `expm` | `scipy.linalg.expm(a)` | `expm(&a)` -> plain tensor | conditional | Not baseline faer; CPU BLAS only; `ExpmAPI` is missing from the prelude (§6.1); owned/mutable input may be scratch | no | C15 |
| `cosm` | `scipy.linalg.cosm(a)` | `cosm(&a)` -> plain tensor | conditional | Not baseline faer; CPU BLAS only; composed over `expm` | no | C15 |
| `sinm` | `scipy.linalg.sinm(a)` | `sinm(&a)` -> plain tensor | conditional | Not baseline faer; CPU BLAS only; composed over `expm` | no | C15 |
| `tanm` | `scipy.linalg.tanm(a)` | `tanm(&a)` -> plain tensor | conditional | Not baseline faer; CPU BLAS only; `solve(cosm, sinm)` | no | C15 |
| `coshm` | `scipy.linalg.coshm(a)` | `coshm(&a)` -> plain tensor | conditional | Not baseline faer; CPU BLAS only; composed over `expm` | no | C15 |
| `sinhm` | `scipy.linalg.sinhm(a)` | `sinhm(&a)` -> plain tensor | conditional | Not baseline faer; CPU BLAS only; composed over `expm` | no | C15 |
| `tanhm` | `scipy.linalg.tanhm(a)` | `tanhm(&a)` -> plain tensor | conditional | Not baseline faer; CPU BLAS only; `solve(coshm, sinhm)` | no | C15 |

`sqrtm/logm/funm/fractional_matrix_power` return `MatrixFunctionResult::{Real, Complex}`; `into_real()` errors on the Complex arm, `into_complex()` always yields complex. `expm` and the six trig/hyperbolic functions return a plain tensor of input dtype (the trig/hyperbolic note at `cheatsheet_linalg.md:212-213` describes the plain-tensor behavior).

### 4.8 Backend availability summary for the baseline decision

- **Baseline faer + CPU BLAS + CUDA/HIP (18 ordinary entries):** `cholesky`, `eigh` (standard/generalized), `eigvalsh` (standard), `eig`/`eigvals` (standard right), `solve_general`, `solve_triangular`, `inv`, `matrix_power`, `matrix_rank`, `matrix_norm`, `vector_norm`, `det`, `slogdet`, `qr`, `svd`, `svdvals`, `pinv`.
- **Not baseline faer; CPU BLAS + CUDA/HIP (7):** `cho_factor`, `cho_solve`, `solve_symmetric`, `lu`, `lu_factor`, `lu_solve`, `ldl`.
- **CPU BLAS only, not baseline faer/CUDA/HIP (13):** `expm`, `fractional_matrix_power`, `funm`, `logm`, `sqrtm`, `cosm`, `coshm`, `sinm`, `sinhm`, `tanm`, `tanhm`, `lstsq`, `schur`.
- **Form exceptions:** generalized `eig`/`eigvals`, `EigSide::Left/Both`, `Homogeneous` are BLAS-only; generalized `eigvalsh` exists on BLAS+CUDA/HIP, not faer; `EighArgs`/`SVDArgs` builders are BLAS+CUDA/HIP, not faer; in-place writeback forms (`eigh`, `cholesky`, `eig`, `inv`, `matrix_power`, and others) are backend-selective and not faer for the checked cases; CUDA/HIP drivers are limited (`eigh`: `evd`/`gvd`; `svd`: `gesvd` only). CUDA/HIP tests cover exactly the 25 entries in the first two bullets plus `eig`/`eigvals` standard forms and generalized `eigh`/`eigvalsh` where supported.

## 5. Book candidate entries (20 primary + secondaries)

Statuses are suggestions for the redesigned page; each row's "must-state caveat" is the minimum that prevents a misleading equivalence. Candidate rows may expand to 2–3 physical table rows on the page (e.g. standard vs generalized, or factor/solve pairs).

| ID | Reference -> RSTSR | Status | Must-state caveat | Evidence |
|--|--|--|--|--|
| C01 | `np.linalg.eigh(a)` / `scipy.linalg.eigh(a, lower=True)` -> `eigh(&a)`; generalized `scipy.linalg.eigh(a, b, lower=True, type=...)` -> `eigh((&a, &b, ...))`; `eigvalsh` -> `eigvalsh(&a)` | direct | Baseline faer supports standard + generalized `eigh`; generalized `eigvalsh` is not faer; in-place writeback not faer; subsets/drivers unsupported; `EighArgs` is C16 | E0–E3 (E4 static for CUDA/HIP) |
| C02 | `np.linalg.eig(a)` / `eigvals` -> `eig(&a)` / `eigvals(&a)`; generalized/left forms -> BLAS-only tuple forms | different (standard); conditional (extras) | Always complex and unsorted (SciPy/NumPy dtype behavior differs); generalized, left/both, Homogeneous are BLAS-only; inputs are scratch; eigenvector scaling differs; "always complex" needs correction in existing docs | E0–E3; E4 standard only |
| C03 | `np.linalg.cholesky(a)` / `scipy.linalg.cholesky(a, lower=True)` -> `cholesky(&a)`; explicit uplo -> `cholesky((&a, Upper))` | direct | SciPy default is upper; RSTSR default Lower; non-PD error vs CUDA/HIP poison+NaN; in-place writeback not faer | E0–E3; E4 |
| C04 | `scipy.linalg.cho_factor(a, lower=True)` / `cho_solve((c, lower), b)` -> `cho_factor((&a, Lower))` / `cho_solve(((&c, Lower), &b))` | conditional | Not baseline faer; CPU BLAS+CUDA/HIP only; read-only input zeroes unused triangle; result converts to/from `(c, uplo)` | E0–E3; E4 |
| C05 | `np.linalg.qr(a)` / `scipy.linalg.qr(a, mode="economic")` -> `qr(&a)` reduced; `scipy.linalg.qr(a, mode="full")` -> `qr((&a, QrMode::Complete))` | different | RSTSR default is reduced; SciPy default is full; no pivoting; output struct converts to `(q, r)` | E0–E3; E4 |
| C06 | `np.linalg.svd(a)` / `np.linalg.svdvals(a)` -> `svd(&a)` / `svdvals(&a)` | direct | Result struct -> `(u, s, vt)`; full U differs by backend; complex `vt` on faer unverified; builder C16 | E0–E3; E4 |
| C07 | `np.linalg.solve(a, b)` -> `solve_general((&a, &b))`; `scipy.linalg.solve_triangular(a, b, lower=True)` -> `solve_triangular((&a, &b, Lower))`; `scipy.linalg.solve(a, b, assume_a="sym"/"her")` -> `solve_symmetric(...)` | mixed: direct / different / conditional | `solve_triangular` defaults Lower (SciPy upper); no trans/unit_diagonal; `solve_symmetric` is not baseline faer (CPU BLAS+CUDA/HIP; HIP refusals); no structure auto-detection or transposed | E0–E3; E4 |
| C08 | `np.linalg.inv(a)` -> `inv(&a)`; `scipy.linalg.inv(a, overwrite_a=True)` -> `inv(a.view_mut())` | direct | In-place writeback only CPU BLAS+CUDA/HIP (not faer); BLAS errors on singular as NumPy/SciPy; faer SVD inverse/singular behavior unverified; CUDA/HIP poison | E0–E3; E4 |
| C09 | `np.linalg.pinv(a)` / `scipy.linalg.pinv(a, atol=..., rtol=...)` -> `pinv(&a).pinv` / `pinv((&a, atol, rtol))` | different | Returns `PinvResult { pinv, rank }`, not a tensor; `PinvResult` is not prelude-exported; bare `pinv(&a)` in existing cheatsheet line 79 is not drop-in; default rtol differs from NumPy rcond; `PinvRtol` forms are faer-only; rank is batch max; no `hermitian`; use `.pinv` in the table cell or add a tensor-returning API | E0–E3; E4 |
| C10 | `np.linalg.det(a)` / `np.linalg.slogdet(a)` -> `det(&a)` / `slogdet(&a)` | direct | Baseline faer matches NumPy/SciPy singular behavior; CPU BLAS+CUDA/HIP error on singular (`GETRF` AnyNonzero) — tag if non-faer; SciPy 2.0 removed `scipy.linalg.slogdet`; sign dtype/logabsdet real | E0–E3; E4 |
| C11 | `np.linalg.matrix_rank(a)` / `np.linalg.matrix_power(a, n)` -> `matrix_rank(&a)` / `matrix_power((&a, n))` | mixed: direct / different | SciPy 2.0 removed both from `scipy.linalg` (use NumPy); negative power of singular: faer inf/NaN vs CPU BLAS error vs NumPy raises; in-place writeback not faer; rank rtol default max(M,N)*eps, array rtol supported | E0–E3; E4 |
| C12 | `np.linalg.matrix_norm(a, ord)` / `np.linalg.norm(a, ord)` (vector) -> `matrix_norm((&a, ord))` / `vector_norm((&a, ord))` | different | RSTSR string orders parse only `"fro"`/`"nuc"`; `"inf"` is rejected — use `f64::INFINITY`/`NormOrd::Inf`; matrix_norm only last two axes and ±1/±2; vector_norm supports axes; SciPy `norm` is more general | E0–E3; E4 |
| C13 | `scipy.linalg.lu(a)` / `lu_factor` / `lu_solve` -> `lu(&a)` / `lu_factor(&a)` / `lu_solve(...)` | conditional | Not baseline faer; CPU BLAS+CUDA/HIP only; p is 0-based row indices (SciPy default is a permutation matrix; `p_indices=True` matches); `permute_l=true` gives p=None; singular U gives inf/NaN; stack/shape caveats | E0–E3; E4 |
| C14 | `np.linalg.lstsq(a, b, rcond=...)` / `scipy.linalg.lstsq(a, b, cond=...)` -> `lstsq((&a, &b))` | conditional | Not baseline faer; CPU BLAS only (GELSD); tuple order `(x, residuals, rank, s)`; rcond default eps*max(M,N) (NumPy 2.x; SciPy default eps); SciPy residual convention; b untouched; a can be destroyed; rcond clamp is LAPACK-build-dependent | E0–E3 |
| C15 | `scipy.linalg.sqrtm/logm/funm/fractional_matrix_power/expm/cosm/sinm/tanm/coshm/sinhm/tanhm` -> same-named `rt::linalg` functions | conditional | Not baseline faer (CPU BLAS only); four matrix functions return `MatrixFunctionResult`; `expm`/trig return plain tensors; `ExpmAPI` prelude gap; singular rules; in-place scratch; no SciPy parity tests | E0–E3 |
| C16 | — (no NumPy/SciPy builder equivalent; RSTSR builder feature) | conditional | `EighArgs`/`SVDArgs` are not baseline faer; CPU BLAS+CUDA/HIP only; `EighArgs` requires correct `eigvals_only` for `eigh` vs `eigvalsh`; `subset_by_*` always refused; drivers limited (`eigh`: BLAS ev/evd/gv/gvd, CUDA/HIP evd/gvd; `svd`: BLAS gesdd/gesvd, CUDA/HIP gesvd); `SVDArgs` for svdvals needs `.full_matrices(None)`; SVDArgs has no direct test | E0–E2 (EighArgs has E4) |
| C17 | `scipy.spatial.distance.cdist(xa, xb, metric=...)` -> `rt::sci::cdist((&xa, &xb, Metric...))` | conditional | Optional `sci` feature; CPU devices only; SciPy-only operation; 17 metrics subset; no `out=`; weights on 16 metrics (not JensenShannon); 2-D only; metric-dependent output dtype; no `pdist` | E0–E3 |
| C18 | `scipy.integrate.lebedev_rule(n)` -> `rt::sci::lebedev_rule(n, &device)` | different | Optional `sci` feature; CPU only; `n` is ORDER 3..131 (not degree); returns `LebedevQuad` `(m,3)`+`(m,)`, SciPy is `(3,m)`; invalid order error type differs; doc typo 5802 should be 5810; call signature doc omits device; `lebedev_rule_from_degree` is an RSTSR extra (`RSTSR extra`) | E0–E3 |
| C19 | `np.einsum(...)` / `np.tensordot(a, b, axes)` -> `rt::tblis::einsum(...)` / `rt::tblis::tensordot(...)` (or core `rt::tensordot`) | conditional | Optional `tblis` feature **plus user-built/installed TBLIS library**; not on `DeviceCpuSerial`/CUDA/HIP; operands passed as one list/tuple; `einsum` panics (use `_f`); `einsum_with_output` returns `Result<()>`; `tensordot_with_output*` not prelude; no SciPy analogue; docs link bug | E0–E3 |
| C20 | NumPy `__dlpack__`/`from_dlpack` analogue -> `rt::dlpack` raw export/import | conditional | Optional `dlpack` feature; CPU only; raw `DlpackExport`/`DLManagedTensor` handles — host must box `PyCapsule`/deleter itself; no Python bindings; imported tensors read-only zero-copy (`force_mut` is unsafe); import functions are unsafe; export subset DLPack 1.0; i128/u128 not consumable by stock NumPy; no SciPy analogue | E0–E3 |

**Secondary candidates (not in the 20):** `ldl` (conditional, CPU BLAS+CUDA/HIP) and `schur` (conditional, CPU BLAS only). Both are useful for SciPy migration completeness and are marked `secondary` in the CSV; include only if the page has room or as links to canonical detail. `lebedev_rule_from_degree` is the only pure `RSTSR extra` inside C18; optional-surface rows C17–C20 may be better as a separate "optional extras" section or page because they require features/dependencies outside the baseline.

## 6. Contradictions and stale claims

Each item gives the claim, what the repository/reference actually shows, and the consequence. Line numbers are from the baseline checkout or the pinned reference checkouts.

### 6.1 Prelude gaps and `pinv`

1. **`ExpmAPI` is missing from the linalg prelude.** `rstsr-linalg-traits/src/traits_def.rs:9-59` defines 38 traits, but `rstsr-linalg-traits/src/prelude.rs:1-9` exports 37 (no `ExpmAPI`). `expm`/`expm_f` are exported (`prelude.rs:11-22`), so `rt::linalg::expm` works but `rt::linalg::ExpmAPI` is an unresolved name; only `rstsr_linalg_traits::traits_def::ExpmAPI` (direct crate dependency) names it. **Unresolved name / prelude bug or undocumented internal.**
2. **`PinvResult` is missing from the prelude.** Defined at `traits_def.rs:369`; `rstsr_structs` exports 26 of 27 types and omits `PinvResult`; `rt::linalg::PinvResult` is unresolved. `cheatsheet_linalg.md:21` lists `PinvResult` among the structs that convert with `.into()`, but users cannot name it from `rt::linalg`; the canonical test uses inference (`rstsr/tests/cheatsheet_linalg.rs:151`: `let p: Tensor<...> = rt::linalg::pinv(&a).pinv;`).
3. **`pinv` is not a drop-in for `np.linalg.pinv`.** `pinv` returns `PinvResult { pinv, rank }` on all backends (`faer_impl/pinv.rs:52,150`; `blas_impl/pinv.rs:38,53`), while `cheatsheet_linalg.md:79` maps `np.linalg.pinv(a)` to `pinv(&a)` and describes the result as the pseudoinverse. The canonical test and book row should show `.pinv` or a tensor-returning overload. This also makes the Array API `pinv` status `Y` (`array_api_standard_extension.md:18`) questionable without a wrapper; return-shape conformance was not checked.
4. **`pinv` tolerance/forms/defaults differ by backend and reference.** CPU BLAS+CUDA/HIP accept bare `a` or scalar `(a, atol, rtol)` (`blas_impl/pinv.rs:56`); baseline faer additionally accepts 2-tuple `(a, rtol)` and `PinvRtol::Array/Float/None` forms plus the 3-tuple (`faer_impl/pinv.rs:159,199`). Default rtol is `max(M,N)*eps` (SciPy 2.0 default; `scipy/linalg/_basic.py:1587`), while NumPy 2.5.2's default `pinv(a)` uses rcond=1e-15 unless `rtol=None` is passed (`numpy/linalg/_linalg.py:2237-2241`). SciPy 2.0's `atol`/`rtol` are keyword-only (`_basic.py:1471`). There is no `hermitian` argument. For batched input, `rank` is the maximum per-matrix rank, not per-matrix (`faer_impl/pinv.rs:116-149`). No parity test compares pinv values/ranks with SciPy/NumPy; canonical `inv_and_pinv` only checks `.pinv`.

### 6.2 `eig`/`eigvals` dtype and behavior

5. **The "NumPy/SciPy return real arrays for a real spectrum" claim is false.** `rstsr-linalg-traits/src/blas_impl/eig.rs:17-19` says "SciPy and NumPy return real-typed eigenvalues and eigenvectors when a real input has a real spectrum"; `cheatsheet_linalg.md:170-171` repeats it. Actual pinned references: NumPy 2.5.2 always casts `w` and `vt` to complex (`numpy/linalg/_linalg.py:1508-1510`); SciPy 2.0 `eig` produces complex `w` and only casts eigenvectors to real when the input is real and every eigenvalue has zero imaginary part (`scipy/linalg/_decomp.py:292-300`). RSTSR returns complex throughout. The statement should be replaced with the exact reference behavior (and the stale NumPy docstring noted if needed). The RSTSR always-complex behavior itself is consistent; only the justification text is wrong.
6. **`EigSide`/`Homogeneous` are exported on all families but are not supported on all.** They are prelude-visible structs/enums, while left/both sides, generalized `eig`/`eigvals`, and homogeneous forms are BLAS-only (faer standard/right-only; CUDA/HIP standard right-only and refuse the rest; `hip-doc.md:12-15`). `EigSide::None` and `Right` are the only baseline-safe values in practice; document conditional/unsupported extras rather than presenting them as baseline.
7. **Eigenvector conventions differ.** SciPy leaves standard GGEV eigenvectors unnormalized and divides generalized right/left vectors by their 2-norms (`scipy/linalg/_decomp.py:286-291`). RSTSR's standard vectors follow GEEV's unit 2-norm/largest-component-real convention, and generalized vectors are rescaled to unit 2-norm on both sides (`blas_impl/eig.rs:19-21`). No runtime comparison was made; do not claim phase-for-phase numerical identity beyond these documented conventions.

### 6.3 Backend-support claims

8. **`cheatsheet_linalg.md:217` says the builder structs are BLAS-only.** CUDA/HIP implement `EighArgs`/`SVDArgs` (`crates-device/rstsr-cuda/src/linalg/func_impl/eigh.rs`, `svd.rs`; tests `crates-device/rstsr-cuda/tests/entry_develop/test_linalg_entries.rs:896-910` and `linalg_func/func_f64/eigh.rs:48-52`); faer has no builder. The statement is stale for CUDA/HIP; "not on faer; CPU BLAS+CUDA/HIP" is the accurate form.
9. **`array_api_standard_extension.md` stale "BLAS devices only" notes.** False as global claims for: `solve_symmetric` (`:36`; CUDA/HIP implement it); `lu`/`lu_factor`/`lu_solve` (`:49-52`; CUDA/HIP implement them); `ldl` (`:53-55`; CUDA/HIP implement with HIP refusals); `cho_factor`/`cho_solve` (`:71-74`; CUDA/HIP implement them). True BLAS/CPU-only notes: generalized non-Hermitian `eig`/`eigvals` (`:37-40`), `lstsq` (`:46-48`), `schur` (`:56-58`), matrix functions (`:59-62`), `expm` (`:63-65`), trig/hyperbolic (`:66-70`). The notes do not say generalized `eigh` works on Faer/CUDA/HIP (`:37-39` only says it is an extension), and omit that generalized `eigvalsh` is not on Faer.
10. **Current canonical pages use different baselines.** `cheatsheet_linalg.md:1-4` is explicitly faer-backed ("BLAS-backed devices implement the same functions with more overloads; out of scope for this page"), so its "BLAS-only" notes mean "not on faer"; the book page assumes `DeviceOpenBLAS` (`book/docs/numpy-cheatsheet.mdx:455`), and rows such as `eigh(a.view_mut())` (`:469`) and `inv(a.view_mut())` (`:502`) are BLAS writeback forms that do not work as written on the brief's canonical DeviceFaer baseline. The redesign brief fixes the baseline at DeviceFaer + linalg + row-major; new rows must be baseline-safe or explicitly conditional/omitted. This is a design/policy conflict to resolve, not just a typo.
11. **Book intro generalized-eigenvalue wording is overbroad.** `book/docs/numpy-cheatsheet.mdx:451` says generalized eigenvalue problems `A x = λ B x` are implemented for BLAS, Faer and CUDA/HIP, and that the `EighArgs` builder is on BLAS and CUDA/HIP. The builder part matches D6; the generalized claim is only true for Hermitian generalized `eigh`. Generalized `eig`/`eigvals` are BLAS-only; generalized `eigvalsh` is not on Faer; `EighArgs` is not on Faer. G3 should sync this with the accepted D6 wording.
12. **The `EighArgs`/`SVDArgs` option sets are narrower than SciPy's.** `subset_by_index`/`subset_by_value` are syntactically accepted but always refused (`ref_impl_blas.rs:117-122` and CUDA/HIP tests; faer has no builder); BLAS drivers are `ev`/`evd` (standard) and `gv`/`gvd` (generalized), CUDA/HIP `evd`/`gvd` only; CUDA/HIP SVD uses `gesvd` only (`doc.md:545-548`), BLAS `gesdd` (default)/`gesvd`; `SVDArgs` for `svd` requires `full_matrices.is_some()`, for `svdvals` requires `None`. `SVDArgs` itself has no direct test file in the inspected tree. Do not present the builder as equivalent to SciPy's full `eigh`/`svd` driver/subset options.

### 6.4 Singular `det`/`slogdet`

13. **CPU BLAS and CUDA/HIP `det`/`slogdet` error on a singular slice; NumPy/SciPy/faer return 0 / `(0, -inf)`.** BLAS `det` delegates to `ref_impl_slogdet_f` (`blas_impl/det.rs:40`), `slogdet` uses the same factorization (`blas_impl/slogdet.rs:23`), and the reference `slogdet` calls `GETRF::default()...run()?` (`ref_impl_blas.rs:1953`), so nonzero `info` is an error; CUDA docs `doc.md:501-502` say the family factors with GETRF's AnyNonzero rule and a singular slice fails. Baseline faer returns `(0, -inf)`/0 by construction (`faer_impl/slogdet.rs:33` and its `det` path). This breaks drop-in NumPy/SciPy semantics on non-faer backends; the current book/cheatsheet do not mention it. Needs either implementation alignment or an explicit conditional/backend caveat (and test).

### 6.5 Norm order strings

14. **The vector-norm `'inf'` example is false.** `cheatsheet_linalg.md:86` advertises `'inf'` in `vector_norm((&a, ord))`; `NormOrd::try_from(&str)` accepts only `"fro"` and `"nuc"` (`traits_def.rs:978-987`; `FromStr` follows the same parse). Numeric ±infinity requires `f64::INFINITY` / `f64::NEG_INFINITY` or `NormOrd::Inf`/`NegInf`; a string `"inf"` is rejected. `matrix_norm` has additional order restrictions (±1, ±2, fro, nuc, ±inf) and operates only on the last two axes; `vector_norm` supports axes/keepdims. Fix the example or add string support.

### 6.6 Least squares, SciPy defaults, Lebedev, TBLIS, docs

15. **SciPy 2.0 removed `matrix_rank`, `slogdet`, `matrix_power` from `scipy.linalg`.** The pinned SciPy checkout's `scipy/linalg/__init__.py` does not export them; NumPy still provides all three. RSTSR does not pin SciPy. The redesigned page must state its reference version and route these rows to NumPy (or a SciPy 1.x compatibility note) rather than mapping removed SciPy names; `scipy.linalg.det` remains.
16. **SciPy default traps to state in cells.** `scipy.linalg.cholesky` defaults `lower=False`; `scipy.linalg.qr` defaults `mode="full"`; `scipy.linalg.solve_triangular` defaults `lower=False` and supports `trans`/`unit_diagonal`; `scipy.linalg.lu` defaults `p_indices=False`; `scipy.linalg.schur` defaults `output="real"`, `sort=None` (RSTSR real input -> real form, sdim None); `scipy.linalg.lstsq` defaults `cond=None` (eps) vs RSTSR `eps*max(M,N)`; `scipy.linalg.eig` eigenvectors can be real; `scipy.linalg.eigh` supports `subset_by_*`/drivers that RSTSR builders refuse. Source refs: `_decomp_cholesky.py:58`, `_decomp_qr.py:33`, `_basic.py:282`, `_decomp_lu.py:219`, `_decomp_schur.py:23`, `_basic.py:1246`, `_decomp.py:312`.
17. **Lebedev doc typo and call-signature error.** `lebedev.rs:74` states order 131 -> degree `5802`; the code returns `5810` (`lebedev.rs:184`) and SciPy's table uses 5810. `lebedev.rs:22` documents `lebedev_rule::<SomeDevice>(n)` but the signature is `lebedev_rule(n, &device)` (`:75`). Output layout differs from SciPy by documented design (`lebedev.rs:30-37`): `(m,3)` vs `(3,m)`. Fix the typo and doc call; state order vs degree in the book.
18. **TBLIS setup/prelude gaps and docs.** `tensordot_with_output`, `tensordot_with_output_f`, and `from_tblis_tensor` are public but not prelude-exported; `einsum_with_output` is infallible-named but returns `Result<()>`. The book only mentions `rt::tblis::einsum` and feature `tblis`, while `api_specification.md:354` correctly says the user must build/install TBLIS; `array_api_standard.md:219` links `rt::tblis::tensordot` to `einsum_impl/fn.tensordot.html`, while the function is in `tensordot_impl` (source-check; link target should be verified). TBLIS is not on `DeviceCpuSerial` or CUDA/HIP and requires `DeviceRayonAPI` + `Raw=Vec<T>`.
19. **DLPack scope and return-value caveats are easy to overstate.** Export speaks the DLPack 1.0 subset (`lib.rs:31-35`), not a full 1.3 feature set; imports are read-only zero-copy and the `_f` import functions are unsafe; `PyCapsule` boxing is host-side (`lib.rs:1-6`); imported tensors are CPU-only; `i128`/`u128` are DLPack-valid but stock NumPy cannot consume them (`dtype.rs:21-22`); `force_mut` is an unsafe escape hatch. DLPack is not a NumPy `from_dlpack` replacement without host glue.
20. **CUDA/HIP failure policy changes the "errors" story.** With default `linalg_check_info=false`, failing linalg calls NaN-fill outputs and record poison; the error surfaces only through `rt::cuda::linalg::poisoned_f(&device)`/`poisoned` (first query clears), unless `CudaRuntimeFlags { linalg_check_info: true, .. }` is set via defaults or per-device flags (`crates-device/rstsr-cuda/src/linalg/poison.rs:89,107,127`; `flags.rs:21`; `doc.md:444-474`). HIP shares the tree and has explicit capability/safety refusals (`hip-doc.md:12-15`). The ordinary cheatsheet rules ("non-PD raises POTRF", singular solves raise, etc.) are true for CPU BLAS/faer but need a CUDA/HIP note if those backends are shown.

## 7. Unverified / needs runtime or reference work

Nothing below was run. These are the claims most likely to change after execution.

1. **Complex SVD `vt` on faer (highest-priority static suspicion).** Faer's `Svd::V()` returns V for `A = U S Vᴴ`; `faer_impl/svd.rs:22-34` maps it to RSTSR's `vt` with only `into_reverse_axes()` (transpose, no conjugation). BLAS LAPACK's `VT` is Vᴴ. The complex faer tests only compare `|vt|` fingerprints (`tests/test_faer_func/func_c64.rs:223-240`), so conjugation is not tested. Either `vt` on faer complex is Vᵀ (inconsistent with BLAS and docs) or faer's accessor convention supplies the needed conjugate; a complex reconstruction test is needed before documenting `V†` for the baseline. Do not state `vt = V†` on the faer page until checked.
2. **Faer singular `inv` / `matrix_power` behavior.** `faer_impl/inv.rs:21-29` takes an SVD-based inverse; `blas_impl/matrix_power.rs:9-13` documents faer giving inf/NaN for a singular base with negative power while CPU BLAS errors, but no fresh run confirms the exact faer result or error shape. C08/C11 baseline wording should be confirmed.
3. **`det`/`slogdet` singular behavior** (CPU BLAS and CUDA/HIP error; faer 0/(0,-inf)) is source/doc-verified, not runtime-verified; no canonical test covers singular matrices. CUDA/HIP poison vs `linalg_check_info` return detail also awaits a GPU run.
4. **CUDA/HIP coverage and refusals.** All 25 E4 entries, HIP capability refusals, `EighArgs` driver/subset behavior, and CUDA `SVDArgs` (`gesvd` only) are static/doc claims. The HIP tree shares the CUDA implementation; no HIP/CUDA test was executed. `SVDArgs` has no direct test file found; in particular its `full_matrices`/driver errors and defaults are untested here.
5. **`EighArgs`/`SVDArgs` complete matrix.** Builder availability is clear, but the interaction of `eigvals_only`, `b`, `eig_type`, driver names, empty/batched inputs, and in-place `a.view_mut()` on CPU BLAS vs CUDA/HIP was not exhaustively tested. The docs/tests show subsets always refused; confirm whether any future driver supports them.
6. **`pinv` numerical/rank edge behavior.** Batched max-rank, `PinvRtol::Array` broadcasting, empty inputs, `(a, rtol)` faer-only forms, and default tolerance differences from NumPy were source-read only; no NumPy/SciPy value comparison exists in the canonical tests.
7. **`lstsq` rcond clamping and residual shapes.** The `rcond<=0`/`>=1` clamp is described differently by implementation docs and some LAPACK builds; residual shape/NaN rules and ownership/consumption were read from docs, not compared against SciPy/NumPy.
8. **Sci/TBLIS/DLPack numerical/interoperability parity.** cdist metric outputs/weighted paths, Lebedev point/weight values and order mapping, TBLIS contraction results (requires the external library), and DLPack round trips with NumPy 2.5 were not exercised. DLPack's "NumPy 2.5 consumes the 1.0 subset" is a crate-doc claim; the tests are Rust/dlpark tests. There is no Python binding in scope.
9. **Array API conformance.** The extension page's `pinv` status `Y` and other wrapper-returning rows need verification against the array-api-tests harness; no conformance run was inspected. `pinv` is the clearest risk because it returns a result struct rather than a tensor.
10. **Eigenvector scaling/phase and generalized normalization.** Docs state RSTSR's normalization and SciPy's normalization; no elementwise comparison. Do not assert bit/numerical equivalence beyond the documented normalization.
11. **TBLIS/core `tensordot` choice and docs links.** The source says TBLIS `tensordot` converts to einsum; the book and `api_specification` recommend TBLIS for efficiency; link targets and behavior were not run. `tensordot_with_output*` prelude status is source-verified.
12. **`solve_symmetric` indefinite/dtype path and HIP refusal matrix.** Uses SYSV/HESV-style factorization rather than Cholesky; HIP refuses f64/c32/c64 symmetric solves with RHS and complex Hermitian LDL (`hip-doc.md:12-15`); no runtime confirmation.
13. **`NormOrd`/`matrix_norm`/`vector_norm` edge behavior.** String parsing is verified from source; no runtime check of all order combinations, empty inputs, or axis forms. `matrix_norm` axis restriction is source-audited.
14. **Lebedev values.** The 5810 correction is confirmed by code/tests/SciPy table; numerical point/weight parity and invalid-order error behavior were not run.

## 8. Maintainer decisions needed

1. **Fix or document the two prelude gaps.** Recommended: export `ExpmAPI` from `rstsr_traits` and `PinvResult` from `rstsr_structs`, then update the `cheatsheet_linalg.md:21` list (it already names `PinvResult`). If intentionally internal, remove/qualify the names in docs and keep the API map honest. This is an API change outside this read-only scout.
2. **Decide `pinv`'s user contract before writing the row.** Options: (a) keep `PinvResult` and document `.pinv` + rank everywhere, export `PinvResult`; (b) add a tensor-returning form/overload or adjust canonical tests so `pinv(&a)` is drop-in; (c) if `pinv` is intended to satisfy Array API, explain the wrapper or downgrade the extension status. Also decide whether to document NumPy's `rcond=1e-15` vs SciPy/RSTSR `max(M,N)*eps`, the batch-max rank behavior, and faer-only tolerance forms. This affects C09 and the "direct vs different" status.
3. **Resolve singular `det`/`slogdet` semantics.** Recommended: align CPU BLAS/CUDA/HIP with NumPy/SciPy/faer (return 0/(0,-inf) instead of erroring), or if not, make C10 explicitly conditional and add a test; do not leave the current silent backend divergence. Note `inv` legitimately raises on singular like NumPy; only `det`/`slogdet` mismatch is the surprise.
4. **Set the page's backend/baseline policy explicitly.** The redesign brief sets DeviceFaer + linalg + row-major, while the current book uses OpenBLAS and the canonical cheatsheet is faer-backed. Decide: (a) baseline-only rows with conditional tags/omitted optional backends; (b) optional CUDA/HIP columns or notes; (c) how much of the 25-entry CUDA/HIP extra to expose. Under the brief, non-faer functions (C04, C07's `solve_symmetric`, C13, C14, C15, secondary `ldl`/`schur`, and C16) are conditional; C02 extras and in-place writebacks (book `:469`, `:502`) require tags or replacing cells with read-only forms. Also decide whether to fix the stale "BLAS-only" lines in `cheatsheet_linalg.md:217` and `array_api_standard_extension.md` in G3 or in a separate docs pass.
5. **Choose and record the reference versions/policy for SciPy.** The pinned SciPy 2.0.0.dev0 has removed `matrix_rank`, `slogdet`, `matrix_power` from `scipy.linalg`; SciPy defaults and `pinv` keywords differ from NumPy. Decide whether the page maps NumPy calls, SciPy calls, or both with explicit version tags, and whether to state "SciPy 2.0: use NumPy for these". The brief's "choose and record exact reference versions" is still pending.
6. **Decide the scope of `EighArgs`/`SVDArgs` and in-place overloads in the page.** Recommended: include one C16 note (not a full builder reference), stating not-baseline, backend availability, subset refusal, driver limits, and `eigvals_only`/`full_matrices` consistency; replace in-place example cells with read-only forms on the baseline or tag them as BLAS/CUDA/HIP-only. Decide whether to add an `SVDArgs` test and whether to expose builder options at all in the book; if not, link to canonical rustdoc.
7. **Decide norm spelling and matrix-norm scope.** Add `"inf"`/`"-inf"` to `NormOrd::try_from(&str)` if the ergonomic table cell is wanted, or show `f64::INFINITY`/`NormOrd::Inf` and fix `cheatsheet_linalg.md:86`. Also decide whether to document `matrix_norm`'s last-two-axis restriction as a caveat or add an axis argument; current behavior differs from `scipy.linalg.norm`.
8. **Verify/fix complex SVD `vt` before publishing C06.** Recommend a complex reconstruction test (e.g. `A ≈ U diag(s) Vᴴ` with `vt = Vᴴ`) on faer and BLAS; if faer returns Vᵀ, apply conjugation or document the deviation. Also decide how to handle full-U non-uniqueness in the page (avoid factor comparison; use reconstruction/`s`).
9. **Decide whether C17–C20 (Sci, Lebedev, TBLIS, DLPack) belong in the NumPy/SciPy page.** They are outside DeviceFaer+linalg baseline and require `sci`/`tblis`/`dlpack` features/dependencies; TBLIS additionally needs a user-built library and DLPack needs host PyCapsule glue. Recommended: a clearly separated "optional extras" section/page with conditional tags; do not let them dilute the dense-linalg migration rows. For TBLIS, document installation/linkage, prelude gaps (`tensordot_with_output*`, `from_tblis_tensor`), `einsum_with_output`'s `Result<()>`, and core `rt::tensordot` vs `rt::tblis::tensordot`. For Lebedev, fix the 5802->5810 typo, the call-signature doc, and state order-vs-degree and `(m,3)` layout.
10. **Set an evidence gate before publishing the redesigned page.** This scout provides E0–E2/E4 static and E3 reference evidence only. Recommended before the page is final: run the Rust cheatsheet tests and Python parity for every linalg row; add canonical tests/parity for any newly added row among the 21 untested functions; run the CUDA/HIP linalg suites for any backend-specific claims (`--test-threads=1` per local rules); and record E3/E4 results. In particular, do not publish the CUDA/HIP error-policy note, SVD complex `vt` claim, or singular `det`/`slogdet` caveat as "verified" without those runs.
11. **Decide what to do about the stale-doc cluster.** Recommended cleanup list: `cheatsheet_linalg.md:79,86,170-171,217`; `book/docs/numpy-cheatsheet.mdx:451,469,502`; `array_api_standard_extension.md:36,49-55,71-74` (and add generalized-`eigh`/`eigvalsh` backend notes); `array_api_standard.md:219` TBLIS link; `lebedev.rs:22,74`; TBLIS setup/prelude notes; `cheatsheet_linalg.md:21` (`PinvResult`). Some are natural G3 sync items; the `pinv`/`det`/`slogdet`/`ExpmAPI`/`PinvResult` decisions are API changes and should not be hidden inside a book rewrite.

## 9. Files written and validation

- `/home/a/rstsr_pack/rstsr-improve-trajectory/2026-12-17-docs-revamp/cheatsheet-inventory/linalg-exports.csv` — 388 data rows; validated mechanically: 38 linalg base functions + 38 `_f` twins; 38 linalg traits (37 prelude + `ExpmAPI`); 27 linalg types (26 prelude + `PinvResult`); 25 CUDA/HIP E4 base entries; C01–C20 all present; `prelude_visible` 274 yes / 114 no; section totals 275 linalg + 48 sci + 16 tblis + 41 dlpack + 8 device = 388.
- `/home/a/rstsr_pack/rstsr-improve-trajectory/2026-12-17-docs-revamp/cheatsheet-inventory/linalg-idiom.md` — this report.

No other repository files, tests, branches, archived plans, or build outputs were touched. No commands that build or execute tests/Python parity/conformance were run. Export presence is E0 only; E2/E3/E4 are static file inspections; none of the unresolved items in §7 should be presented as verified behavior.

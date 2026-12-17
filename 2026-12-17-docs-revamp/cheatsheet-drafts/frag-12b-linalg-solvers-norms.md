# Fragment 12b: dense linear algebra, solvers, norms, and result structs

Draft fragment for the approved comprehensive cheatsheet revamp, 2026-12-17. Not a book page.
Outline: [../CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) §3.12.4, §3.12.5, §3.12.9.
Design brief: [../CHEATSHEET-REDESIGN.md](../CHEATSHEET-REDESIGN.md).

Scope: subgroups 12.4 (7 rows), 12.5 (6 rows), 12.9 (2 rows). Total 15 rows.
Columns follow the outline: `NumPy/SciPy | RSTSR | Status | Ref`. `Ref` is internal only and must be stripped
by the integrator. Status is optional and blank where the mapping needs no caveat.

## 12.4 Solvers, inverse, pseudoinverse (7)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.linalg.solve(a, b)` | `rt::linalg::solve_general((&a, &b))`<br/>`rt::linalg::solve_general((&a, b.view_mut()))` | different: `a` is first; no structure detection and no `transposed`; a mutable `b` is solved in place | linalg 4.4 / C07; src: `blas_impl/solve_general.rs:41`, `faer_impl/solve_general.rs:67` |
| `scipy.linalg.solve_triangular(a, b, lower=True)` | `rt::linalg::solve_triangular((&a, &b, Lower))`<br/>`rt::linalg::solve_triangular((&a, &b))` | different: the bare 2-tuple takes `uplo` from the device order (`Lower` on a row-major device), SciPy defaults to upper; no `trans` or `unit_diagonal` | linalg 4.4 / C07; src: `blas_impl/solve_triangular.rs:96`, `ref_impl_blas.rs:1936` |
| `scipy.linalg.solve(a, b, assume_a="sym")` | `rt::linalg::solve_symmetric((&a, &b))`<br/>`rt::linalg::solve_symmetric((&a, &b, hermi))`<br/>`rt::linalg::solve_symmetric((&a, &b, hermi, uplo))` | conditional: not on the faer device; default `hermi = true`, default `uplo` from the device order | linalg 4.4 / C07; src: `blas_impl/solve_symmetric.rs:174`, `ref_impl_blas.rs:1907` |
| `np.linalg.inv(a)` | `rt::linalg::inv(&a)` | | linalg 4.4 / C08; src: `faer_impl/inv.rs:48` |
| `scipy.linalg.inv(a, overwrite_a=True)` | `rt::linalg::inv(a.view_mut())` | conditional: in-place writeback is not on the faer device | linalg 4.4 / C08; src: `blas_impl/inv.rs:72` |
| `np.linalg.pinv(a)` | `rt::linalg::pinv(&a).pinv` | different: returns a result struct with `pinv` and `rank` fields, not a tensor | linalg 4.4 / C09; src: `traits_def.rs:369` |
| `scipy.linalg.pinv(a, atol=..., rtol=...)` | `rt::linalg::pinv((&a, atol, rtol))`<br/>`rt::linalg::pinv((&a, rtol))` | different: tolerances are positional, not keywords; default `atol = 0` and `rtol = max(M, N) * eps`; the 2-tuple form is faer-only | linalg 4.4 / C09; src: `blas_impl/pinv.rs:56`, `faer_impl/pinv.rs:159`, `faer_impl/pinv.rs:199` |

Device note: `Device coverage: some/mixed.` (details in API docs).

## 12.5 Determinant, rank, power, norms (6)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.linalg.det(a)` | `rt::linalg::det(&a)` | | linalg 4.5 / C10; src: `faer_impl/det.rs:43` |
| `np.linalg.slogdet(a)` | `rt::linalg::slogdet(&a)` | different: returns `SLogDetResult { sign, logabsdet }`, which converts to `(sign, logabsdet)` with `.into()`; `sign` keeps the input dtype and `logabsdet` is real | linalg 4.5 / C10; src: `traits_def.rs:689`, `faer_impl/slogdet.rs:96` |
| `np.linalg.matrix_power(a, n)` | `rt::linalg::matrix_power((&a, n))` | different: `n` is an `isize`; a negative `n` inverts | linalg 4.5 / C11; src: `blas_impl/matrix_power.rs:133`, `faer_impl/matrix_power.rs:83` |
| `np.linalg.matrix_rank(a, rtol=...)` | `rt::linalg::matrix_rank(&a)`<br/>`rt::linalg::matrix_rank((&a, rtol))` | different: default `rtol = max(M, N) * eps`; a scalar `rtol` must be the input's own real type, and a per-matrix `rtol` tensor is also accepted | linalg 4.5 / C11; src: `traits_def.rs:1202`, `tests/test_faer_func/func_f64.rs:946` |
| `np.linalg.matrix_norm(a, ord)` | `rt::linalg::matrix_norm((&a, ord))`<br/>`rt::linalg::matrix_norm((&a, (ord, keepdims)))` | different: no axis argument, only the last two axes (the first two on a column-major device); `ord` is `±1`, `±2`, `"fro"`, `"nuc"`, or a numeric `±inf`; other numbers and other strings are rejected | linalg 4.5 / C12; src: `traits_def.rs:943`, `traits_def.rs:978`, `tests/test_faer_func/func_f64.rs:713` |
| `np.linalg.norm(a, ord)` (vector) | `rt::linalg::vector_norm((&a, ord))`<br/>`rt::linalg::vector_norm((&a, (ord, AxesIndex::Val(0))))`<br/>`rt::linalg::vector_norm((&a, (ord, axes, keepdims)))` | different: any real `p` plus numeric `±inf`; the string `"inf"` is rejected, use `f64::INFINITY` or `rt::linalg::NormOrd::Inf`; the axes forms need an explicit `AxesIndex` value | linalg 4.5 / C12; src: `traits_def.rs:954`, `traits_def.rs:1132`, `tests/test_faer_func/func_f64.rs:969`, `tests/test_faer_func/func_f64.rs:996` |

Device note: omit.

## 12.9 Result structs (2)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| tuple returns | `EighResult`, `SVDResult`, `QrResult`, `LuResult`, `LuFactorResult`, `ChoFactorResult`, `LdlResult`, `SchurResult`, `LstsqResult`, `SLogDetResult`, `PinvResult` | different: named structs with public fields; each converts to a plain tuple with `.into()` | linalg 3.1; src: `traits_def.rs:318`, `:369`, `:498`, `:536`, `:574`, `:635`, `:668`, `:689`, `:710`, `:749`, `:817` |
| matrix-function result arms | `MatrixFunctionResult::into_real()`, `MatrixFunctionResult::into_complex()` | different: `into_real` returns `rt::Result` and errors on the complex arm; `into_complex` always succeeds | linalg 4.7; src: `traits_def.rs:888`, `traits_def.rs:903` |

Device note: not applicable.

## verify

New verification items found while drafting this fragment. They are not maintainer design decisions.

1. **`PinvResult` is not re-exported from `rt::linalg`.** `rstsr-linalg-traits/src/prelude.rs` omits it from
   `rstsr_structs` (verified at the pinned baseline `7e88c4fc`). The 12.4 cells therefore use field access
   (`.pinv`) and the 12.9 cell lists the type only as a return type, never as a nameable path. Re-check before
   publication: the maintainer decision recorded in `linalg-idiom.md` §8.1 may export it.
2. **`pinv` tolerance forms are backend-split.** The 3-tuple `(a, atol, rtol)` and the bare form exist on faer,
   CPU BLAS, and CUDA/HIP; the 2-tuple `(a, rtol)` and the `PinvRtol::Array` form exist on faer only. The cell
   marks the 2-tuple as faer-only.
3. **`vector_norm` axes forms need an explicit `AxesIndex`.** The impls are written for
   `(ord, AxesIndex<isize>)` and `(ord, AxesIndex<isize>, bool)`, so a bare integer axis does not resolve;
   `tests/test_faer_func/func_f64.rs:996` uses `AxesIndex::Val(0)`. Do not simplify the cell to `(2, 0)`.
4. **`matrix_norm` rejects `0`, `3`, and unknown strings.** Verified by
   `tests/test_faer_func/func_f64.rs:734-736`; only `±1`, `±2`, `"fro"`, `"nuc"`, and numeric `±inf` resolve.
   `NormOrd::try_from(&str)` accepts only `"fro"` and `"nuc"` (`traits_def.rs:978`), so the string `"inf"` is
   rejected for both norms.
5. **`solve_triangular` default `uplo` is the device order, not a fixed `Lower`.** `TRSM` resolves `None` to
   `Lower` on a row-major device and `Upper` on a column-major one (`rstsr-blas-traits/src/blas3/trsm.rs:54`).
   The cell states the row-major reading because the page assumes a row-major device.
6. **`inv` and `matrix_power` in-place forms are not on faer.** `faer_impl/inv.rs` and
   `faer_impl/matrix_power.rs` accept `&TensorAny`, `TensorView`, and `Tensor` and always return a fresh
   tensor; only the BLAS impls add a `TensorMut`/owned in-place arm.
7. **Separate triage, not asserted in the table.** `linalg-idiom.md` §6.4 records that CPU BLAS and CUDA/HIP
   `det`/`slogdet` error on a singular slice where NumPy, SciPy, and faer return `0` / `(0, -inf)`. This is a
   candidate runtime/API item, so the 12.5 `det` and `slogdet` cells carry no singular-behavior claim.
8. **Separate triage, not asserted in the table.** `linalg-idiom.md` §6.1 item 4 records that `pinv`'s `rank`
   is the maximum per-matrix rank of the stack rather than a per-matrix value. Not stated in the cells.
9. **Reference-version note for the integrator.** The pinned SciPy 2.0.0.dev0 removed `matrix_rank`,
   `slogdet`, and `matrix_power` from `scipy.linalg`; the 12.5 rows therefore map the NumPy spellings only.

# Fragment 12c: dense linear algebra, LU/LDL/Schur/least squares, matrix functions, and builders

Draft fragment for the approved comprehensive cheatsheet revamp, 2026-12-17. Not a book page.
Outline: [../CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) §3.12.6, §3.12.7, §3.12.8.
Design brief: [../CHEATSHEET-REDESIGN.md](../CHEATSHEET-REDESIGN.md).

Scope: subgroups 12.6 (6 rows), 12.7 (11 rows), 12.8 (2 rows). Total 19 rows.
Columns follow the outline: `NumPy/SciPy | RSTSR | Status | Ref`. `Ref` is internal only and must be stripped
by the integrator. Status is optional and blank where the mapping needs no caveat.

## 12.6 LU, LDL, Schur, least squares (6)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `scipy.linalg.lu(a)` | `rt::linalg::lu(&a)`<br/>`rt::linalg::lu((&a, true))` | conditional: `LuResult { p, l, u }` with `A = L[p] @ U`; `p` holds 0-based row indices (SciPy `p_indices=True`), and `permute_l = true` gives `p = None` with `l = P L` | linalg 4.6 / C13; src: `blas_impl/lu.rs:92`, `blas_impl/lu.rs:121` |
| `scipy.linalg.lu_factor(a)` | `rt::linalg::lu_factor(&a)` | conditional: `LuFactorResult { lu, piv }`, packed factors with 0-based pivots | linalg 4.6 / C13; src: `blas_impl/lu_factor.rs:79` |
| `scipy.linalg.lu_solve((lu, piv), b)` | `rt::linalg::lu_solve(((&lu, &piv), &b))`<br/>`rt::linalg::lu_solve((&lu, &piv, &b, FlagTrans::T))`<br/>`rt::linalg::lu_solve((&factors, &b))` | conditional: the nested pair, the flat form, and a `lu` or `lu_factor` result are all accepted; an optional last `FlagTrans` selects `op(A)` | linalg 4.6 / C13; src: `blas_impl/lu_solve.rs:280`, `blas_impl/lu_solve.rs:337`, `blas_impl/lu_solve.rs:352`, `blas_impl/lu_solve.rs:374` |
| `scipy.linalg.ldl(a)` | `rt::linalg::ldl(&a)`<br/>`rt::linalg::ldl((&a, Lower))`<br/>`rt::linalg::ldl((&a, false))` | conditional: `LdlResult { lu, d, perm }` with `A = lu @ d @ luᴴ`; the 2-tuple forms select the triangle or a complex symmetric input (`hermitian = false`) | linalg 4.6 / secondary; src: `blas_impl/ldl.rs:102`, `blas_impl/ldl.rs:130`, `traits_def.rs:536` |
| `scipy.linalg.schur(a)` | `rt::linalg::schur(&a)` | conditional: `SchurResult { t, z, sdim }` with `A = z t zᴴ`; `sdim` is always `None` and there is no `output` or `sort` | linalg 4.6 / secondary; src: `blas_impl/schur.rs:79`, `traits_def.rs:817` |
| `np.linalg.lstsq(a, b, rcond=...)` | `rt::linalg::lstsq((&a, &b))`<br/>`rt::linalg::lstsq((&a, &b, rcond))` | conditional: `LstsqResult { x, residuals, rank, s }`; default `rcond = eps * max(M, N)`; `b` is never modified | linalg 4.6 / C14; src: `blas_impl/lstsq.rs:147`, `blas_impl/lstsq.rs:187`, `traits_def.rs:498` |

Device note: `Device coverage: some/mixed.` (this subgroup is narrower than 12.1-12.5; details in API docs).

## 12.7 Matrix functions (11)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `scipy.linalg.sqrtm(a)` | `rt::linalg::sqrtm(&a)` | conditional: returns `MatrixFunctionResult` | linalg 4.7 / C15; src: `blas_impl/sqrtm.rs:63` |
| `scipy.linalg.logm(a)` | `rt::linalg::logm(&a)` | conditional: returns `MatrixFunctionResult` | linalg 4.7 / C15; src: `blas_impl/logm.rs:62` |
| `scipy.linalg.funm(a, f)` | `rt::linalg::funm((&a, f))` | conditional: `f: Fn(&Complex<T::Real>) -> Complex<T::Real>`; returns `MatrixFunctionResult` | linalg 4.7 / C15; src: `blas_impl/funm.rs:71`, `blas_impl/funm.rs:76` |
| `scipy.linalg.fractional_matrix_power(a, p)` | `rt::linalg::fractional_matrix_power((&a, p))` | conditional: `p` is the input's real type; returns `MatrixFunctionResult` | linalg 4.7 / C15; src: `blas_impl/fractional_matrix_power.rs:93` |
| `scipy.linalg.expm(a)` | `rt::linalg::expm(&a)` | conditional: plain tensor of the input dtype | linalg 4.7 / C15; src: `blas_impl/expm.rs:52` |
| `scipy.linalg.cosm(a)` | `rt::linalg::cosm(&a)` | conditional: plain tensor of the input dtype | linalg 4.7 / C15; src: `blas_impl/cosm.rs:47` |
| `scipy.linalg.sinm(a)` | `rt::linalg::sinm(&a)` | conditional: plain tensor of the input dtype | linalg 4.7 / C15; src: `blas_impl/sinm.rs:47` |
| `scipy.linalg.tanm(a)` | `rt::linalg::tanm(&a)` | conditional: plain tensor of the input dtype | linalg 4.7 / C15; src: `blas_impl/tanm.rs:49` |
| `scipy.linalg.coshm(a)` | `rt::linalg::coshm(&a)` | conditional: plain tensor of the input dtype | linalg 4.7 / C15; src: `blas_impl/coshm.rs:44` |
| `scipy.linalg.sinhm(a)` | `rt::linalg::sinhm(&a)` | conditional: plain tensor of the input dtype | linalg 4.7 / C15; src: `blas_impl/sinhm.rs:44` |
| `scipy.linalg.tanhm(a)` | `rt::linalg::tanhm(&a)` | conditional: plain tensor of the input dtype | linalg 4.7 / C15; src: `blas_impl/tanhm.rs:47` |

Device note: `Device coverage: some/mixed.` (narrower than 12.1-12.5; details in API docs).

## 12.8 Builders (2)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| (no NumPy/SciPy equivalent) | `rt::linalg::eigh(rt::linalg::EighArgs::default().a(a.view()))`<br/>`rt::linalg::eigvalsh(rt::linalg::EighArgs::default().a(a.view()).eigvals_only(true))` | conditional: `eigvals_only` must match the function; `subset_by_index` and `subset_by_value` are always refused; `a` is one 2-D matrix, not a stack | linalg 4.x / C16; src: `traits_def.rs:337`, `blas_impl/eigh.rs:297`, `blas_impl/eigvalsh.rs:288` |
| (no NumPy/SciPy equivalent) | `rt::linalg::svd(rt::linalg::SVDArgs::default().a(a.view()).full_matrices(false))`<br/>`rt::linalg::svdvals(rt::linalg::SVDArgs::default().a(a.view()).full_matrices(None))` | conditional: `svd` requires `full_matrices` to be `Some`, `svdvals` requires `None`; `a` is one 2-D matrix, not a stack | linalg 4.x / C16; src: `traits_def.rs:730`, `blas_impl/svd.rs:123`, `blas_impl/svdvals.rs:81` |

Device note: `Device coverage: some/mixed.` (builders are not available on every backend; details in API docs).

## verify

New verification items found while drafting this fragment. They are not maintainer design decisions.

1. **`lu_solve` accepts four argument shapes.** Verified against `blas_impl/lu_solve.rs`: the flat
   `(lu, piv, b)` and `(lu, piv, b, FlagTrans)` forms, the SciPy-shaped `((lu, piv), b)` form (through the
   2-tuple blanket impl at `:337`), `(LuResultRef, b)`, and `(&LuFactorResult, b)`. The cell shows three.
2. **`ldl` has a triangle selector, not only `hermitian`.** The core impl is
   `(a, bool, Option<FlagUpLo>)` with convenience arms `(a, bool)`, `(a, FlagUpLo)`, and bare `a`
   (`blas_impl/ldl.rs:130`). The outline's draft row showed only `ldl(&a)` and `ldl((&a, false))`; the
   triangle form is added here because it is a distinct SciPy-visible argument.
3. **`funm`'s closure takes a reference.** The bound is
   `Fn(&Complex<T::Real>) -> Complex<T::Real> + Send + Sync` (`blas_impl/funm.rs:76`), so a call site reads
   `funm((&a, |z| z.exp()))`. The cell keeps the `f` placeholder to avoid a pipe character inside a table
   cell; the integrator may substitute the closure form if the MDX table escapes it safely.
4. **Builder availability.** `faer_impl/` contains no `EighArgs` or `SVDArgs` impl (checked by grep over
   `rstsr-linalg-traits/src/faer_impl/`), and `crates-device/rstsr-cuda/src/linalg/func_impl/` and the HIP
   mirror do. The cells therefore say only that coverage is mixed and leave backend names to the API docs.
5. **Builder inputs are `Ix2` only.** `EighArgs_::a` and `SVDArgs_::a` are
   `TensorReference<'a, T, B, Ix2>` (`traits_def.rs:343`, `traits_def.rs:735`), so a builder cannot express a
   batched stack; the tuple overloads can. Stated in both 12.8 cells.
6. **Builder can be passed directly or built first.** `EighAPI`/`SVDAPI` are implemented for both the
   `_Builder` alias and the built `_` struct, so `.build()` is optional. The CUDA entry test
   (`crates-device/rstsr-cuda/tests/entry_develop/test_linalg_entries.rs:896`) uses `.build().unwrap()`.
7. **Stale claim to avoid.** `rstsr/src/docs/cheatsheet_linalg.md:217` says the builder structs are
   "BLAS-only". CUDA and HIP implement them, so the fragment does not repeat that wording.
8. **12.6 and 12.7 availability.** `schur`, `lstsq`, and all eleven matrix functions have no faer and no
   CUDA/HIP entry (`crates-device/rstsr-cuda/src/linalg/func_impl/` lists 24 entries and none of these);
   `lu`, `lu_factor`, `lu_solve`, and `ldl` are CPU BLAS plus CUDA/HIP. Details stay in the API docs.
9. **Separate triage, not asserted in the table.** `linalg-idiom.md` §7 item 7 records that `lstsq`'s
   `rcond <= 0` / `>= 1` clamping is LAPACK-build-dependent. The 12.6 cell states only the default `rcond`.

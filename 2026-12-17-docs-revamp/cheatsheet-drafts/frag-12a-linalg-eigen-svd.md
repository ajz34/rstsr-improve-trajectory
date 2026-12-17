# frag-12a: Dense linear algebra, eigen and SVD (19 rows)

Status: draft fragment for the approved comprehensive cheatsheet, 2026-12-17. 19 rows across three subgroups (12.1 to 12.3). `Ref` is
INTERNAL ONLY and must be stripped from public book tables. Source: [CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) §3.12, subgroups
12.1 to 12.3. Design: [CHEATSHEET-REDESIGN.md](../CHEATSHEET-REDESIGN.md). `src:` marks a spot check against current RSTSR source
(`/home/a/rstsr_pack/rstsr`, HEAD `7e88c4fc`, workspace version 0.11.0-alpha.1); `src:` paths are relative to `rstsr-linalg-traits/src/`
unless they name another crate. Reference defaults were checked against NumPy `48fecee545` (2.5.2) and SciPy `791ccf2df0` (2.0.0.dev0).

## 12. Dense linear algebra (`rt::linalg`)

Group note: one `Device coverage: some/mixed.` line at group level, with details linked to API docs; subgroups 12.1 to 12.3 below carry the
same short line because their availability differs. Builders (`EighArgs`, `SVDArgs`) and result structs are rows in 12.8 and 12.9, not here.

### 12.1 Hermitian eigen (5)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.linalg.eigh(a)` | `rt::linalg::eigh(&a)` | different: default `uplo` follows the device order (`Lower` under `RowMajor`); eigenvalues are real and ascending, eigenvectors keep the input dtype, `.into()` gives `(w, v)` | linalg 4.1 / C01; src: `blas_impl/eigh.rs:154-170`; `faer_impl/eigh.rs:21-24,287` |
| `scipy.linalg.eigh(a, lower=False)` | `rt::linalg::eigh((&a, Upper))` | different: explicit triangle | linalg 4.1 / C01; src: `blas_impl/eigh.rs:132`; `faer_impl/eigh.rs:248,268` |
| `scipy.linalg.eigh(a, b, type=...)` | `rt::linalg::eigh((&a, &b))`,<br/>`rt::linalg::eigh((&a, &b, uplo, type))` | conditional: generalized `a v = λ b v` with `type` in `1..=3`; the batch axes of `a` and `b` broadcast | linalg 4.1 / C01; src: `blas_impl/eigh.rs:227,255,275`; `faer_impl/eigh.rs:311,331,350` |
| `np.linalg.eigvalsh(a)` | `rt::linalg::eigvalsh(&a)`,<br/>`rt::linalg::eigvalsh((&a, uplo))` | different: returns the real eigenvalue tensor directly, not a result struct | linalg 4.1 / C01; src: `blas_impl/eigvalsh.rs:127,146`; `faer_impl/eigvalsh.rs:61,81,100` |
| `scipy.linalg.eigh(a, b, eigvals_only=True)` | `rt::linalg::eigvalsh((&a, &b, uplo, type))` | conditional: narrower than generalized `eigh`, see the device note | linalg 4.1 / C01; src: `blas_impl/eigvalsh.rs:219,246,266`; `faer_impl/eigvalsh.rs` has no generalized form |

Device note: `Device coverage: some/mixed.` (standard and generalized `eigh` are on faer, CPU BLAS and CUDA/HIP, and faer additionally accepts
`(&a, None)`; generalized `eigvalsh` has no faer entry, so use `eigh((&a, &b, uplo, type))` there; the `EighArgs` builder is on CPU BLAS and
CUDA/HIP only; details in API docs).

### 12.2 General eigen (6)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.linalg.eig(a)` | `rt::linalg::eig(&a)` | different: spectrum and eigenvectors are always complex and unsorted; `left` is `None`, so `.into()` gives `(w, vr)` | linalg 4.2 / C02; src: `blas_impl/eig.rs:10-22,147-158`; `faer_impl/eig.rs:1-20,107` |
| `scipy.linalg.eig(a, left=True)` | `rt::linalg::eig((&a, EigSide::Left))`,<br/>`rt::linalg::eig((&a, "left"))` | conditional: side selection; `EigSide::None`/`Left`/`Both` and the `"none"`/`"left"`/`"both"` strings are accepted | linalg 4.2 / C02; src: `blas_impl/eig.rs:82,166,185`; `traits_def.rs:245-289` |
| `scipy.linalg.eig(a, b)` | `rt::linalg::eig((&a, &b, side))` | conditional: generalized tuple; inputs are scratch | linalg 4.2 / C02; src: `blas_impl/eig.rs:277,369,401` |
| `np.linalg.eigvals(a)` | `rt::linalg::eigvals(&a)` | different: returns the complex spectrum tensor directly | linalg 4.2 / C02; src: `blas_impl/eigvals.rs:61-74`; `faer_impl/eigvals.rs:57` |
| `scipy.linalg.eigvals(a, b)` | `rt::linalg::eigvals((&a, &b))` | conditional: generalized tuple | linalg 4.2 / C02; src: `blas_impl/eigvals.rs:120-140` |
| homogeneous eigenproblem | `rt::linalg::eigvals((&a, Homogeneous))`,<br/>`rt::linalg::eig((&a, Homogeneous))` | conditional: `w` becomes the `(alpha, beta)` pair stacked on a new axis, so `lambda = alpha / beta` | linalg 4.2 / C02; src: `blas_impl/eigvals.rs:83-96`; `blas_impl/eig.rs:204-215`; `traits_def.rs:300-312` |

Device note: `Device coverage: some/mixed.` (the bare standard forms are on faer, CPU BLAS and CUDA/HIP; the generalized and left/both forms
are CPU BLAS only and CUDA/HIP refuse them; the standard `Homogeneous` form is on CPU BLAS and CUDA/HIP but not on faer; on the BLAS devices
every input is scratch; details in API docs).

### 12.3 Cholesky, QR, SVD (8)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.linalg.cholesky(a)` | `rt::linalg::cholesky(&a)` | different: default `Lower` under `RowMajor`; SciPy defaults to upper | linalg 4.3 / C03; src: `blas_impl/cholesky.rs:114-126`; `ref_impl_blas.rs:22-25`; `faer_impl/cholesky.rs:110` |
| `scipy.linalg.cholesky(a, lower=False)` | `rt::linalg::cholesky((&a, Upper))` | different: explicit triangle | linalg 4.3 / C03; src: `blas_impl/cholesky.rs:96-110`; `faer_impl/cholesky.rs:92` |
| `scipy.linalg.cho_factor(a)` | `rt::linalg::cho_factor(&a)`,<br/>`rt::linalg::cho_factor((&a, Lower))` | conditional: narrower backend support, see the device note; returns `ChoFactorResult { c, uplo }`; SciPy defaults to upper | linalg 4.3 / C04; src: `blas_impl/cho_factor.rs:92,140,158`; `traits_def.rs:668-683` |
| `scipy.linalg.cho_solve((c, lower), b)` | `rt::linalg::cho_solve(((&c, Lower), &b))`,<br/>`rt::linalg::cho_solve((&factors, &b))` | conditional: narrower backend support, see the device note; only the `uplo` triangle of `c` is read and `b` may be solved in place | linalg 4.3 / C04; src: `blas_impl/cho_solve.rs:98,151,173` |
| `np.linalg.qr(a)` (reduced) | `rt::linalg::qr(&a)` | different: default is `QrMode::Reduced`; `QrResult` converts to `(q, r)` | linalg 4.3 / C05; src: `blas_impl/qr.rs:123-134`; `faer_impl/qr.rs:141-153`; `traits_def.rs:749-764` |
| `scipy.linalg.qr(a, mode="full")` | `rt::linalg::qr((&a, QrMode::Complete))`,<br/>`rt::linalg::qr((&a, "complete"))` | different: SciPy defaults to full; no pivoting | linalg 4.3 / C05; src: `blas_impl/qr.rs:76,99`; `faer_impl/qr.rs:104,123`; `traits_def.rs:774-791` |
| `np.linalg.svd(a)`, `np.linalg.svd(a, full_matrices=False)` | `rt::linalg::svd(&a)`, `rt::linalg::svd((&a, false))` | different: `SVDResult { u, s, vt }` converts to `(u, s, vt)`, `s` is real; the bare form is full | linalg 4.3 / C06; src: `blas_impl/svd.rs:61,81,106`; `faer_impl/svd.rs:79,104`; `traits_def.rs:710-726` |
| `np.linalg.svdvals(a)` | `rt::linalg::svdvals(&a)` | | linalg 4.3 / C06; src: `blas_impl/svdvals.rs:46,63`; `faer_impl/svdvals.rs:44` |

Device note: `Device coverage: some/mixed.` (`cho_factor` and `cho_solve` have no faer entry; the `EighArgs`/`SVDArgs` builders of 12.8 are on
CPU BLAS and CUDA/HIP only, and CUDA/HIP SVD serves `gesvd` while CPU BLAS defaults to `gesdd`; details in API docs).

## Focused semantic review for this fragment

1. Stale claim avoided: `blas_impl/eig.rs:17-19`, `blas_impl/eigvals.rs:13-15` and `rstsr/src/docs/cheatsheet_linalg.md:170-171` still say
   NumPy and SciPy return real arrays for a real spectrum. The pinned references do not: NumPy casts `w` and `vt` to complex
   (`numpy/linalg/_linalg.py:1508-1510`) and SciPy casts only the eigenvectors to real when the input is real and every eigenvalue has zero
   imaginary part (`scipy/linalg/_decomp.py:292-300`). No row repeats the claim; the source docstrings are a separate fix.
2. Stale claim avoided: `cheatsheet_linalg.md:217` says the builder structs are BLAS-only. CUDA/HIP implement `EighArgs` and `SVDArgs`
   (`crates-device/rstsr-cuda/src/linalg/func_impl/eigh.rs`, `svd.rs`); the notes say "CPU BLAS and CUDA/HIP, not faer".
3. The `np.linalg.eig(a)` row keeps "always complex, unsorted". Confirm whether the cell should also say that eigenvector columns are rescaled
   to unit 2-norm on faer (`faer_impl/eig.rs:25-44`) and follow the GEEV convention on BLAS (`blas_impl/eig.rs:19-21`).
4. `eigvalsh` and `eigvals` return tensors, `eigh`/`eig`/`qr`/`svd`/`cho_factor` return structs that convert with `.into()`. The struct field
   names used in the cells are `EighResult { eigenvalues, eigenvectors }`, `EigResult { eigenvalues, left, right }`,
   `SVDResult { u, s, vt }`, `QrResult { q, r }` and `ChoFactorResult { c, uplo }` (`traits_def.rs:177-181,318-321,668-671,710-714,749-752`).
5. Generalized `eigvalsh` row: CPU BLAS accepts `(&a, &b)`, `(&a, &b, uplo)` and `(&a, &b, uplo, type)`
   (`blas_impl/eigvalsh.rs:219,246,266`); the cell shows the 4-tuple. Confirm whether the shorter tuple plus `type` in the status reads better.
6. `eigh` `type` argument: the impl takes `i32`; the canonical test spells it `1_u8 as i32` (`rstsr/tests/cheatsheet_linalg.rs:95`) while the
   canonical doc writes a bare `2`. The cell uses the bare literal form.
7. CUDA/HIP `eig`/`eigvals` need CUDA 12.6 Update 2 (cuSOLVER 11.7) or newer and refuse generalized and left/both forms
   (`crates-device/rstsr-cuda/src/linalg/ref_impl_blas.rs:188-215`, `src/linalg/doc.md:585-600`); HIP adds its own refusals
   (`src/linalg/hip-doc.md`). This is group-level material, not row material.
8. Complex SVD `vt` on faer is unverified: `faer_impl/svd.rs:36` maps faer's `V` with `into_reverse_axes()` only, so no row claims
   `vt = Vᴴ` for complex input. A complex reconstruction test is still needed before any such claim.
9. Builders are deliberately not rows here: `EighArgs`/`SVDArgs` are 12.8 rows in another fragment. The 12.1 and 12.3 device notes only point
   at their availability.

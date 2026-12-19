# G3c cheatsheet details (temporary staging)

**Status: temporary staging record, not policy.** This file preserves the
detailed backend notes that the G3c-initial draft carried in
`rstsr/src/docs/cheatsheet_linalg.md`, before the maintainer directed that the
public cheat-sheet section be reduced to caller-critical availability. It is
source-derived staging material for the later per-family linalg doc batches.

- It is **not** current RSTSR policy and **not** a published canonical
  reference. Nothing here has been accepted into `rstsr` documentation.
- It must **not** be referenced from public RSTSR docs, and it must not be
  treated as authoritative over the current source.
- The claims below come from the read-only scout fact pack
  `G3C-FACADE-FACTS.md` (same directory), which records the source citations
  per claim. **Re-verify against current source in each family batch** before
  any of this text is promoted into a docstring or a published page.
- Availability below is source-level (trait impls and callable overloads
  present in the tree), not runtime verification.

Provenance: RSTSR repository `/home/a/rstsr_pack/rstsr`, branch
`261217/docs-revamp`, baseline HEAD `e3827d62`; captured 2026-12-18 from the
G3c-initial draft of `rstsr/src/docs/cheatsheet_linalg.md` (the `## Backend
notes` section, lines 91-253 of that draft). The bullets are reproduced
verbatim, in their original order, so each fact stays attributable to the
family it was written for.

---

## Backend notes (verbatim from the G3c-initial draft)

- **`lstsq`** is **implemented by the CPU BLAS devices only** (LAPACK `GELSD`):
  there is no `DeviceFaer` or CUDA/HIP least-squares entry. `lstsq((&a, &b))`
  uses `rcond = eps·max(M, N)`; `lstsq((&a, &b, rcond))` sets it explicitly.
  Reference LAPACK clamps `rcond <= 0` or `>= 1` to machine epsilon, but some
  vendor builds (e.g. oneMKL) treat those values as a zero cutoff, so the rank is
  backend-dependent there; SciPy rejects negatives, and a NaN `rcond` is an error.
  The result is `LstsqResult { x, residuals, rank, s }` (destructurable as a
  4-tuple): `x` is `(..., N, K)` (or `(..., N)` for a vector `b`), `rank` holds
  one value per matrix slice, and `residuals` is real — `(..., K)` for a tall
  full-rank slice, `NaN` where `rank < N`, empty where `M <= N` (the SciPy
  convention). `b` is never modified; an owned or mutable `a` whose batch
  needs no broadcast and whose layout is the call order is consumed in place
  and destroyed by the factorization (use `a.view()` to keep it).
- **`solve_symmetric`** has **no `DeviceFaer` implementation**; it is provided by
  the CPU BLAS devices and CUDA/HIP (HIP refuses `f64`/`c64`/`c32` solves with a
  right-hand side; CUDA's complex Hermitian solve needs `Xhetrf`/`Xhetrs`). On
  `DeviceFaer`, use `solve_general`, or an eigensolver-based approach.
- **`lu` / `lu_factor` / `lu_solve`** (SciPy-style LU, LAPACK `GETRF`) are
  **implemented by the CPU BLAS devices and CUDA/HIP**: there are no
  `DeviceFaer` entries.
  - `lu(&a)` returns `LuResult { p, l, u }` (destructurable as a 3-tuple)
    with `A = L[P] @ U`: `p` holds the **0-based row indices** (SciPy's
    `p_indices=True`), `l` is `(..., M, K)` and `u` is `(..., K, N)` with
    `K = min(M, N)`. `lu((&a, true))` (SciPy's `permute_l=True`) returns
    `p = None` and `l = P @ L`, so that `A = L @ U`.
  - `lu_factor(&a)` returns `LuFactorResult { lu, piv }` (a 2-tuple): the
    packed factors (`L` strictly below the diagonal, `U` on and above it)
    and the 0-based pivot indices.
  - `lu_solve((&lu, &piv, &b))` solves `op(A) X = b` from them. SciPy's
    `lu_solve((lu, piv), b)` is `lu_solve(((&lu, &piv), &b))`, and the
    result of `lu_factor` may be passed as it is. An optional last
    [`FlagTrans`] (`N`, `T`, `C`) selects `op`. The explicit factors of `lu`
    work as well: `lu_solve((&factors, &b[, FlagTrans]))`.
  - A singular matrix is no error for `lu` / `lu_factor` (the factors are
    complete, with a zero on `U`'s diagonal); `lu_solve` then returns
    `inf` / `NaN`.
  - An in-order owned or mutable input of `lu_factor` is factored in place
    and destroyed, as is such an input of `lu`; an owned or mutable `b` of
    `lu_solve` receives the solution in place when its batch needs no
    broadcast. Pass `a.view()` / `&b` to keep the inputs.
- **`ldl`** (SciPy `ldl`, LAPACK `SYTRF` / `HETRF`) is **implemented by the CPU
  BLAS devices and CUDA/HIP**: there is no `DeviceFaer` entry. (HIP refuses the
  complex Hermitian form; CUDA's complex Hermitian form needs a toolkit
  exporting `Xhetrf`/`Xhetrs`.) `ldl(&a)` returns `LdlResult { lu, d, perm }`
  (destructurable as a 3-tuple) with `A = lu @ d @ luᴴ` and `lu[perm, :]`
  unit lower triangular; `d` is the dense block-diagonal matrix with 1×1 and
  2×2 blocks. `ldl((&a, Lower))` / `Upper` selects the triangle of `a` that
  is read and the outer factor (default `Lower`, on both device orders);
  `ldl((&a, false))` factorizes a complex **symmetric** matrix
  (`A = lu @ d @ luᵀ`). Only the selected triangle is read; a singular `d`
  (`info > 0`) is no error; an in-order owned or mutable input is consumed
  and destroyed (pass `a.view()` to keep it).
- **`cho_factor` / `cho_solve`** (SciPy `cho_factor` / `cho_solve`, LAPACK
  `POTRF` + two triangular solves) are **implemented by the CPU BLAS devices and
  CUDA/HIP**: there are no `DeviceFaer` entries.
  - `cho_factor(&a)` returns `ChoFactorResult { c, uplo }` (destructurable
    as a 2-tuple): the factor sits in the `uplo` triangle, and `uplo`
    defaults to the device order's own triangle (`Lower` row-major, `Upper`
    column-major), so `cho_factor(&a).c` and `cholesky(&a)` carry the same
    triangle. The other triangle is zero for a read-only input (the SciPy
    default) and keeps the input's values when an in-order owned or mutable
    input was factored in place and destroyed (pass `a.view()` to keep it).
    On the CPU BLAS devices, a non-positive-definite matrix raises the `POTRF`
    error (`info = i`); on CUDA/HIP the failed slice is NaN-filled and recorded
    in the poison slot by default, and the call raises the `POTRF` error only
    with `linalg_check_info`.
  - `cho_solve((&factors, &b))` solves `A x = b` from them. SciPy's
    `cho_solve((c, lower), b)` is `cho_solve(((c, Lower), b))` or
    `cho_solve(((c.view(), Lower), &b))`; the result of `cho_factor` may be
    passed as it is, as may the explicit factor of `cholesky`:
    `cho_solve(((l.view(), Lower), &b))`. Only the `uplo` triangle of the
    factor is read; a factor in either storage order is solved without
    copying it.
  - `b` is read-only (`&b`) for a fresh solution; an owned or mutable `b` is
    solved in place when its batch needs no broadcast.
- **`matrix_norm` / `vector_norm` / `matrix_rank` / `matrix_power`** are
  implemented on `DeviceFaer`, the CPU BLAS devices, and CUDA/HIP (same
  array-API semantics as the `DeviceFaer` entries above; the SVD-based orders and
  the rank run `GESDD` on the CPU BLAS devices and `GESVD` on CUDA/HIP, without
  `U`/`Vᵀ`). On the CPU BLAS devices and CUDA/HIP an owned or mutable
  `matrix_power` input is raised **in place** (pass `a.view()` to keep it), while
  `DeviceFaer` always returns a fresh output. A singular base with a negative
  exponent **errors** on the CPU BLAS devices (`InvalidValue` from the `GETRF`
  behind `inv`; an in-place input is then unspecified: earlier slices are already
  inverted, the singular one holds its `LU` factors), NaN-fills the failed slice
  and records it in the poison slot by default on CUDA/HIP (`InvalidValue` under
  `linalg_check_info`), and returns `inf`/`NaN` entries on `DeviceFaer`; NumPy
  raises.
- **`eigvalsh`** on `DeviceFaer` handles the **standard** problem only;
  generalized eigenvalues on `DeviceFaer` go through
  `eigh((&a, &b, uplo, type))`. Generalized `eigvalsh` tuple forms exist on the
  CPU BLAS devices and CUDA/HIP, not `DeviceFaer`; `DeviceKML`'s specialized
  `eigvalsh` handles 2-D inputs only.
- **`eig` / `eigvals`** on `DeviceFaer` handle the **standard** problem only
  (`eig(&a)`, `eigvals(&a)`; right eigenvectors, rescaled to unit 2-norm). The
  generalized form (`eig((&a, &b, side))`, `eigvals((&a, &b))`) is **implemented
  by the CPU BLAS devices only**: CUDA/HIP return `UnImplemented` for it, and
  `DeviceFaer` has no generalized form. The `EigSide` selections (`Left` /
  `Both` / `None`; the bare form is `Right`) and the `Homogeneous` `(α, β)`
  spectrum are available on the CPU BLAS devices; on CUDA/HIP only `Right` /
  `None` and the standard `Homogeneous` form (`β = 1`) are implemented, and
  left/both and generalized requests are refused. The eigenvalues are always
  complex and unsorted on all backends; generalized eigenvectors (CPU BLAS
  devices only) are rescaled to unit 2-norm, as SciPy does. On the CPU BLAS
  devices and CUDA/HIP the inputs are consumed as scratch: an in-order owned or
  mutable input is destroyed when its batch needs no broadcast (on HIP an
  in-order mutable `A` may be left intact, but it must still be treated as
  destroyed). The standard `eig` / `eigvals` forms on CUDA/HIP additionally
  require a vendor runtime that exports `Xgeev`.
- **`schur`** (SciPy `schur` with its default `output` and no `sort`, LAPACK
  `GEES`) is **implemented by the CPU BLAS devices only**: there is no
  `DeviceFaer` or CUDA/HIP entry. `schur(&a)` returns `SchurResult { t, z, sdim }`
  with `A = z t zᴴ` (real input: the real Schur form, `t` upper quasi-triangular
  with standardized 2×2 blocks and `z` orthogonal; complex input: `t` upper
  triangular and `z` unitary), and
  destructures as `(t, z)`; `sdim` is always `None` (sorting is not
  implemented). The eigenvalues are not returned — they sit on the diagonal
  of `t`. The Schur factors are build-dependent (not reproducible across
  LAPACK libraries, like eigenvectors). An in-order owned or mutable input is
  consumed and destroyed (SciPy `overwrite_a = true`); pass `a.view()` to
  keep it.
- **`sqrtm` / `logm` / `funm` / `fractional_matrix_power`** (SciPy
  `sqrtm`, `logm`, `funm`, `fractional_matrix_power`) are **implemented by the
  CPU BLAS devices only**: there is no `DeviceFaer` or CUDA/HIP entry.
  `sqrtm(&a)` and `logm(&a)` take the matrix; `funm((a, f))` takes an analytic
  closure on complex scalars
  (SciPy's `funm`); `fractional_matrix_power((a, p))` takes any float
  power. All four return `MatrixFunctionResult<R, C>` — `Real(x)` when
  the imaginary parts are everywhere negligible (SciPy's `_maybe_real`
  rule), `Complex(z)` otherwise — matched as `Real(x)` / `Complex(z)`;
  `into_real()` / `into_complex()` convert (dropping a non-negligible
  imaginary part is an error). A complex input also returns the enum,
  with the `Real` arm unreachable. The composition goes through the real or
  complex Schur form; the Schur factors are build-dependent, and so are
  these results (SciPy's own accuracy depends on the eigenvalue
  ordering). A singular matrix is an `InvalidValue` error for `logm` and
  for the negative powers of `fractional_matrix_power`; `sqrtm` follows
  the SciPy singular-PSD rule (a zero diagonal stays zero, a nilpotent
  block fills `inf`). An in-order owned or mutable input may be consumed
  as scratch.
- **`expm`** (SciPy `expm`) is **implemented by the CPU BLAS devices only**:
  there is no `DeviceFaer` or CUDA/HIP entry. `expm(&a)` returns a plain
  tensor of the input dtype (real in, real out; complex in, complex out) —
  SciPy's scaling-and-squaring Padé, with the exact diagonal refresh on a
  triangular input. An in-order owned or mutable input may be consumed as
  the stack-conversion scratch.
- **`cosm` / `sinm` / `tanm` / `coshm` / `sinhm` / `tanhm`** (SciPy
  `cosm`, `sinm`, `tanm`, `coshm`, `sinhm`, `tanhm`) are **implemented by the
  CPU BLAS devices only** (no `DeviceFaer` or CUDA/HIP entry) and
  compose over `expm` exactly as SciPy does (`tanm = solve(cosm, sinm)`
  and `tanhm = solve(coshm, sinhm)`). The result is a plain tensor of the
  input dtype, as in SciPy (real in, real out; complex in, complex out). A
  singular cosine raises (`InvalidValue`) where SciPy's `solve` raises. An
  in-order owned or mutable input may be consumed as the stack-conversion
  scratch.
- The builder structs (`EighArgs`, `SVDArgs`) are available on the CPU BLAS
  devices and CUDA/HIP, not on `DeviceFaer`, and take 2-D operands only.
  `EighArgs` serves `eigh` and `eigvalsh` (the latter requires
  `eigvals_only(true)`), and `SVDArgs` serves `svd` and `svdvals` (the latter
  requires `full_matrices(None)`). On `DeviceFaer`, use the tuple overloads
  shown above.

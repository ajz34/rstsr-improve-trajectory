# DECISIONS — `ldl` on the BLAS devices

Recorded 2026-11-26 (Asia/Shanghai). rstsr `261126/blas-lu` @ `287e78e` (7
commits over `main` `68f4891`), rstsr-ffi `83efe50`, clean trees. Grill: one
round, `GRILL-R1-QUESTIONS.md` (Q1–Q9), re-proposed for `ldl` alone after the
owner deferred `schur` (the amendment is recorded in `GRILL-INIT-PROMPT.md`;
the combined first version is kept byte for byte in
`BACKUP-GRILL-R1-QUESTIONS-schur-ldl.md`). The owner's answer, on screen:

> I feel no problem, all accepted. You are going to make a plan on this and
> write that in trajectory repo, but note not implement now.

So Q1–Q9 stand as recommended. Nothing is implemented; `PLAN.md` is the
hand-off.

## Scope

- **D1** One entry on the five BLAS devices, through the shared trees:
  `rt::linalg::ldl`, the SciPy `ldl` object — the Bunch–Kaufman factorization
  with row permutation (`?SYTRF` for real and complex-symmetric input,
  `?HETRF` for Hermitian), in SciPy's `(lu, d, perm)` form. No faer entry
  (faer 0.24.4's `ldlt` / `lblt` are unpivoted and of another shape).
  Only OpenBLAS (OpenMP) is run locally, under `lapack` and `lapacke`; MKL /
  AOCL run the `ldl` subsets; BLIS / KML are `cargo check`ed. No FFI change
  (`[sdcz]sytrf_`, `[cz]hetrf_` and the `LAPACKE_*` counterparts are bound
  in all six crates).
- **D2** Out of scope: banded forms, a solve from an `ldl` result (SciPy has
  none; `solve_symmetric` covers the use case), a packed-factor entry for the
  raw `?SYTRF` output (SciPy has none; it stays reachable through the
  `SYTRF_` builder), a compact `d`, an unpivoted `ldlt`, and
  `check_finite` / `overwrite_*` flags.
- **D3** `schur` is deferred, not rejected. Its findings (cross-build
  portability, output-marker and `sort` design, driver-tier sketch,
  fingerprint plan) wait in the backup file; none of it is decided.

## Options and result

- **D4** `SciPy ldl(a, lower=True, hermitian=True)` becomes argument tuples,
  the `solve_symmetric` shape. Core impls on `(Tr, bool, Option<FlagUpLo>)`
  for the four input kinds (`&TensorAny`, `TensorView`, `Tensor`,
  `TensorMut`); delegating forms:

  | form | meaning | delegates to |
  |--|--|--|
  | `ldl(a)` | lower, Hermitian | `(a, true, None)` |
  | `ldl((a, Lower))` / `ldl((a, Upper))` | triangle read and outer factor | `(a, true, Some(uplo))` |
  | `ldl((a, hermitian))` | plain `bool`; `false` = complex **symmetric** (`A = L D Lᵀ`, `?SYTRF`) | `(a, hermitian, None)` |
  | `ldl((a, hermitian, Lower))` | both | `(a, hermitian, Some(uplo))` |

  `hermitian` has no effect on real input.
- **D5** Default `Lower` under **both** device orders (SciPy parity). This
  differs from `cholesky` / `solve_symmetric`, whose default follows the
  device order: there the flag only picks which copy of a symmetric triangle
  is read, for `ldl` it selects the result (`L` or `U`). The `SYTRF_`
  builder keeps the house default (device order); the entry always passes an
  explicit flag.
- **D6** `pub struct LdlResult<LU, D, Perm> { pub lu: LU, pub d: D, pub perm:
  Perm }` with type-preserving `(LU, D, Perm)` conversions both ways (the
  `LuFactorResult` rule; no `Option` field, every form returns all three).
  `LdlAPI`, `ldl`, `ldl_f` in the three `duplicate_item` tables (after
  `InvAPI`, alphabetical), the trait in `rstsr_traits`, the functions in
  `rstsr_funcs`, the struct in `rstsr_structs`. `rt::linalg` globs the
  prelude, so the `rstsr` facade needs no edit.
- **D7** Every BLAS form returns
  `LdlResult<Tensor<T, B, D>, Tensor<T, B, D>, Tensor<usize, B,
  D::SmallerOne>>` — static dims typed by `a` for all four input kinds.

## Semantics (SciPy 1.18.1, source read and probed)

- **D8** Per slice `(..., N, N)` → `lu` `(…, N, N)`, `d` `(…, N, N)`, `perm`
  `(…, N)` of dtype `usize`, 0-based: `A = lu @ d @ luᴴ` (or `luᵀ` for
  `hermitian = false`) and `lu[perm, :]` is unit lower (or upper) triangular.
  `d` is the dense block-diagonal matrix with 1×1 and 2×2 blocks (Hermitian,
  or symmetric for `hermitian = false`), in factored order, input dtype; the
  cross-diagonal entry of a 2×2 block is zero in `lu`. SciPy's docstring
  example (`[[2, -1, 3], [0, 2, 0], [0, 0, 1]]`, upper) gives
  `lu = [[0, 0, 1], [0, 1, -0.5], [1, 1, 1.5]]`, `d = diag(-5, 1.5, 2)`,
  `perm = [2, 1, 0]`.
- **D9** `info > 0` (`D(i,i)` exactly zero, factorization completed) is a
  result, not an error (SciPy raises only for `info < 0`): the factors are
  returned with a visibly singular `d`. `ldl(zeros((3, 3)))` gives `lu = I`,
  `d = 0`, `perm = [0, 1, 2]`.
- **D10** Only the `uplo` triangle of `a` is read; the other triangle is
  never referenced, whatever it holds.
- **D11** Hermitian with a complex diagonal: the imaginary parts are ignored
  (LAPACK reads and stores the diagonal real; `zhetf2.f` writes
  `CMPLX(DBLE(A(J,J)), 0)`). SciPy emits a `ComplexWarning`; rstsr has no
  warning facility, so the rustdoc states it and nothing is emitted.
- **D12** Input consumed as scratch: one `overwritable_convert_with_order`
  for the stack; an in-order owned / `TensorMut` input is destroyed by the
  factorization; an immutable input is copied; an off-order mutable input is
  factored from a work buffer and **left untouched** (the `lu` rule — the
  outputs are fresh, nothing is written back).
- **D13** Zero size: `N == 0` makes no driver call (`lu`, `d` `(…, 0, 0)`,
  `perm` `(…, 0)`, all zeros); an empty batch gives empty outputs.
- **D14** Errors: `ndim < 2` or a non-square slice → `InvalidLayout`;
  `info < 0` → the internal-bug message; `-1010` / `-1011` → `MemoryError`;
  a malformed pivot array (a vendor bug) → `InvalidValue`.
- **D15** The per-slice loop runs under the device BLAS thread policy
  (`with_blas_num_threads`, the LU pattern). One call handles a whole stack;
  SciPy's batch equals its per-slice results (probed).

## Driver tier (`rstsr-blas-traits`)

- **D16** `pub trait SYTRFDriverAPI<T, const HERMI: bool>` — the
  `SYSVDriverAPI` twin:
  `unsafe fn driver_sytrf(order: FlagOrder, uplo: FlagUpLo, n: usize, a:
  *mut T, lda: usize, ipiv: *mut blas_int) -> blas_int`. Real and
  complex-symmetric map to `?sytrf`, Hermitian to `?hetrf`. Both `HERMI`
  values join `LapackDriverAPI<T>` (an accepted breaking change, as before).
- **D17** Builder `SYTRF_<'a, B, T, const HERMI: bool> { a, uplo:
  Option<FlagUpLo> }`, aliases `SSYTRF`, `DSYTRF`, `CSYTRF`, `ZSYTRF`
  (`HERMI = false`) and `CHETRF`, `ZHETRF` (`HERMI = true`); two methods, the
  `GETRF_` split:
  - `run_with_info() -> Result<(TensorMutable2<'a, T, B>, Tensor<blas_int, B,
    Ix1>, blas_int)>` — the compact factor, `ipiv` and LAPACK's raw `info`;
    `info > 0` is a complete factorization with an exactly-zero pivot.
  - `run()` (and `internal_run()`) — factor and `ipiv`, mapping `info > 0`
    to an error. The entry calls `run_with_info`.
- **D18** `ipiv` keeps **LAPACK's raw encoding** (signed, 1-based): the
  `SYSV` convention; the 0-based shift of `GETRF` does not fit a signed
  code.
- **D19** Thunks `driver_impl/lapack/solve/sytrf.rs` (shared into the five
  crates) and `driver_impl/lapacke/solve/sytrf.rs` (OpenBLAS and MKL):
  LAPACKE-literal with the house RowMajor bridge — `lda < n` → Fortran
  index `-4`; `lwork = -1` query passed through; one temp `a_t` of
  `n * lda_t`; full-matrix `orderchange_out_r2c_ix2_cpu_serial` in
  (LAPACKE's `?sy_trans` / `?he_trans` copy one triangle — skill §2b);
  back-transpose for `info >= 0` (the LU exception); `-1010` / `-1011` for
  allocation and bridge failures; the trait impl returns the thunk's value.
  Plain `lwork` query (`LQUERY` is in the source, the header omits it), no
  `rwork`.
- **D20** No `?SYCONV` / `?HECONV`: SciPy's three helpers
  (`_ldl_sanitize_ipiv`, `_ldl_get_d_and_l`, `_ldl_construct_tri_factor`)
  are ported into `ref_impl_blas.rs` (`#region ldl`) as device-free logic
  plus a per-slice writer. O(n²) element movement per slice against the
  O(n³/3) factorization. `checonv` / `zheconv` are not bound anyway.

## Tests, docs, delivery

- **D21** Driver `blas_tests_impl/driver_impl/f64/sytrf.rs` (new; symlink
  ×5; self-validating, no pinned fingerprints — the GETRF precedent): layout
  matrix (f-contig, f-padded, c-contig, c-padded, non-contiguous,
  transposed) × two device orders × n ∈ {1, 2, 3, 5, 6} × `Lower` / `Upper`:
  parity of the factored triangle and `ipiv` against the f-contig run,
  `det(A)` equals the product of the block determinants, in place exactly
  when the layout is in order (`c_prefer() || f_prefer()`), input untouched
  otherwise, padding integrity, singular (`info = i > 0`, valid factors,
  both orders), zero-size synthesis. The Hermitian / symmetric split is
  covered through the c64 linalg suite (there is no `driver_impl/c64`).
  `sytrf_empty` in the OpenBLAS `tests/zero_size/lapack.rs` harness.
- **D22** Linalg `linalg_func/func_f64/ldl.rs` and `func_c64/ldl.rs`
  (symlink ×5 each) and validator sections `# ### ldl` in both scripts.
  Fingerprints, one full-size factorization each, at `1e-8` (SciPy 1.18.1
  reference values; c64 fingerprints the element-wise modulus, the c64
  suite's convention):

  | case | `fp(lu)` | `fp(d)` | `fp(perm)` |
  |--|--|--|--|
  | f64 `a + aᵀ`, lower | `278.035031383` | `-1206.931902683` | `-868.556996` |
  | f64 `a + aᵀ`, upper | `-40.674750563` | `1613.307271288` | `-1842.922386` |
  | c64 Hermitian `a + aᴴ`, lower, `fp(abs ·)` | `-40.081477868` | `-755.721723672` | `-5295.552241` |
  | c64 Hermitian `a + aᴴ`, upper, `fp(abs ·)` | `51.808720927` | `-180.086817997` | `2583.421176` |
  | c64 symmetric `a + aᵀ`, lower, `hermitian = false`, `fp(abs ·)` | `33.914606804` | `184.865319971` | `1695.094481` |

  Measured against SciPy on system OpenBLAS 0.3.32, conda OpenBLAS 0.3.34,
  MKL 2026.1 and AOCL 5.3.0: `perm` identical everywhere; fingerprint deltas
  ≤ `1.3e-10` (f64), ≤ `5.6e-10` (c64 modulus). Self-validation on 3–5 size
  matrices, batches, layouts, in-place inputs, zero-size, singular `d`, the
  overload matrix and the errors — see `PLAN.md` B4.
- **D23** Docs: rustdoc on `LdlResult`; a `//!` module doc on
  `blas_impl/ldl.rs` in the eig / lstsq / lu wording; one "DeviceFaer
  backend notes" bullet in `cheatsheet_linalg.md` (no table row: the page's
  test is faer-backed); a note in `array_api_standard_extension.md`. No new
  page.
- **D24** Delivery: rstsr branch `261126/blas-ldl` **stacked on
  `261126/blas-lu`** (`287e78e`), rebased onto `main` once the LU PR merges;
  five commits, each building and passing on its own (driver → types,
  traits and composition → entry and device wiring → tests and validators →
  docs); one PR; no auto-commit (commits only on the owner's word); PR only
  on instruction; no push to `origin`.
- **D25** Skill gap notice (the skill is left untouched, the QR precedent):
  `lapacke-translation` §3a has no workspace row for `sytrf` / `hetrf`.
  Proposed row, ready to paste: *`sytrf` / `hetrf` — workspace `work` of the
  routine's dtype; `lwork = -1` query, optimum from `work[0]`, `MAX(1, ·)`
  clamp; no `iwork` / `rwork`. RowMajor: full-matrix bridge in and out;
  `info > 0` is a valid result (complete factorization, `D(i,i)` exactly
  zero), so the write-back runs for `info >= 0`.* The LU session's
  uncommitted edit to the skill stays the owner's to commit or drop.

## Carried over without a decision number

The QR / eig / lstsq / LU conventions of `GRILL-R1-QUESTIONS.md` §0 (layers,
stacking, input policy, tests, thunk policy, docstring titles, no decision
ids in rstsr code).

# DECISIONS — the Schur-family matrix functions (`sqrtm` / `logm` / `fractional_matrix_power` / `funm`) on the BLAS devices

Recorded 2026-11-28 (Asia/Shanghai). rstsr branch `261128/blas-matrix-functions`
@ `62292e5`, rstsr-ffi `main` @ `83efe50`; clean trees. Grill: two rounds —
`GRILL-R1-QUESTIONS.md` (Q1–Q13), `GRILL-R2-QUESTIONS.md` (Q14–Q15; the R1
answers transcribed there). The owner's closing words, on screen:

> Q14: I suggest the (B) way.
> Q15: Good. Try that.

and before that (R1): "Others: For your recommendation."

So the decisions below stand as recommended, with the R1 amendments (Q4
recorded, Q7 stride caution, Q11 → `funm` in this round). Nothing is
implemented; `PLAN.md` is the hand-off.

## Scope

- **D1** Four entries on the five BLAS devices (OpenBLAS, MKL, AOCL, BLIS,
  KML), through the shared trees: `rt::linalg::{sqrtm, logm,
  fractional_matrix_power, funm}` with SciPy's semantics (1.18.1). Campaign
  task 2 of `261128/blas-matrix-functions`, after `schur` (D1–D24 of
  `../schur/DECISIONS.md`). No faer entry. No FFI change (`[sdcz]trsyl_` and
  `LAPACKE_[sdcz]trsyl` are bound everywhere they are needed; `?LANV2` is
  not used, D17). No rstsr edit until the owner's word.
- **D2** Out of scope: `signm` (its own grill: the Newton fallback for
  defective matrices is a separate algorithm with its own failure modes);
  `expm` and its family (task 3); the complexify-first `schur(output =
  'complex')`; a public `rsf2csf` (D18); a `_with_errest` form (D12); a
  Hermitian / SPD shortcut (documented composition, not an entry); integer
  input (SciPy's int → float cast); `overwrite_*` / `check_finite` / `disp`
  flags; a NaN pre-check; Newton-type Schur-free alternatives.

## The result type (the central decision)

- **D3** A `#[non_exhaustive]` result enum for a **real** input —
  `MatrixFunctionResult<R, C>` with variants `Real(R)` and `Complex(C)` —
  in `traits_def.rs` (`#region matfun`, after the schur region). The owner's
  choice (R2/Q14): SciPy's data-dependent type, not the always-complex
  `eig` rule. Rustdoc title "Matrix function result: real or complex by the
  spectrum of the input"; the body states the rule per entry (D5).
  - Two convenience methods, implemented on the **tensor pair** (a generic
    "C is the complex counterpart of R" bound is not expressible):
    `impl<T, B, D> MatrixFunctionResult<Tensor<T, B, D>, Tensor<Complex<T::Real>, B, D>>`
    (where `T: BlasFloat`, `D: DimAPI`) gets
    `into_complex(self) -> Tensor<Complex<T::Real>, B, D>` (the `Real` arm
    writes `re = x, im = 0` into a fresh complex tensor of the same layout
    shape; the `Complex` arm returns the tensor) and `into_real(self) ->
    Result<Tensor<T, B, D>>` (the `Complex` arm → `InvalidValue` "the
    matrix function is complex for this input"; the `Real` arm returns the
    tensor). The enum itself stays generic over its two payloads.
  - Every form of the four entries, real or complex input, returns
    `MatrixFunctionResult<Tensor<T, DeviceBLAS, D>, Tensor<Complex<T::Real>,
    DeviceBLAS, D>>` through one generic impl per input kind
    (`T: BlasFloat`); for a complex input the `Real` arm is unreachable and
    `into_complex()` hands out the tensor. (Amended 2026-11-29 after the
    review: a dtype-dependent `Out` — the plain tensor for the complex
    dtypes, by dtype columns or a marker — needs the dtype known before the
    call, so `asarray((vec![1.0, ..], ..))` followed by `sqrtm(&a)` no
    longer infers; the single generic impl keeps the usual `{float}`
    fallback.)
    `eig`'s does by marker; the trait rows are shared (one impl per input
    kind, `T: BlasFloat`, the enum appearing through `Complex<T::Real>`).
  - `#[non_exhaustive]`: an `Integer`-style extra variant (if ever) is
    non-breaking. The two payloads are public fields of the variants; no
    `From<(R, C)>` (a value is one or the other, never both).
  - Batch rule: **one variant for the whole stack** — a batch where one
    slice needs the complex branch gives `Complex` for all slices (SciPy's
    behaviour, probed: `sqrtm` of `[2I, diag(-2, 3)]` is `complex128` as a
    whole); there is no per-slice enum.
- **D4** Why not always complex (the `eig` rule, my R1 recommendation):
  the owner prefers SciPy's honest type — the common real case stays real
  (no 2x result memory, no zero imaginary part downstream). Accepted cost:
  every consumer matches the enum, or calls `into_complex()` /
  `into_real()`. These four entries are the only `rt::linalg` functions
  returning a data-dependent enum; documented as such in each module doc.
- **D5** The real-vs-complex rule per entry (SciPy 1.18.1, probed), decided
  per matrix slice **before** the kernel and applied to the batch as a whole
  (D3):
  - `sqrtm`: real Schur form for a real input; **complex iff a real
    eigenvalue is negative** (`wi == 0 && wr < 0`, read from the `GEES_`
    builder's `w`); the complex-pair 2x2 blocks keep the **real** recursion.
  - `logm`: **complex iff** a real negative eigenvalue exists **or** the
    real Schur form has 2x2 blocks (`rsf2csf`); otherwise real
    (`_logm`'s `keep_it_real` = `isrealobj` and `min(diag) >= 0` after the
    shortcut).
  - `fractional_matrix_power` (fractional `t`): like `logm` (`rsf2csf`
    iff 2x2 blocks; real iff no 2x2 block and `min(diag) >= 0`).
  - `funm`: always `rsf2csf` for a real input (the function sees complex
    scalars), result **real iff** SciPy's `_maybe_real`: the imaginary part
    is everywhere `<= 1000 ε` in magnitude (`f64`: `1e6 ε = 2.2e-10`
    absolute, SciPy's `eps * 1e6` for double; `feps * 1e3` for single).
  - The decision thresholds are compared on the rounded LAPACK values, so a
    matrix with an eigenvalue *near* the negative real axis can fall on
    either side across builds — documented, not fingerprinted (D23).

## Semantics (SciPy 1.18.1, source read and probed)

- **D6** The four signatures, the four input kinds for `a` (`&TensorAny`,
  `TensorView`, `Tensor`, `TensorMut`), per matrix slice of an n-dim stack
  (matrix axes last under `RowMajor`, first under `ColMajor` — the
  `StackLayout` rule; batch shape kept by the output):
  - `sqrtm(a)`: the principal square root `X` with `X @ X = A`, if it
    exists.
  - `logm(a)`: the principal logarithm `L` with `expm(L) = A`.
  - `fractional_matrix_power((a, t))` with `t: T::Real` (a bare `2.0` with
    an `f32` input must be `2.0_f32`, the `matrix_rank` rtol rule):
    integer-valued `t` → `matrix_power(a, t as isize)` (SciPy's path; the
    input dtype, `Tensor<T>` — no enum, `t == 0` is the identity, `t < 0`
    inverts); a truly fractional `t` → the Schur–Padé remainder
    `A^⌊t⌋ · A^(t − ⌊t⌋)` or `A^⌈t⌉ · A^(t − ⌈t⌉)` (the `svdvals`
    condition estimate of SciPy chooses, so that `|b| ≤ 1` keeps the
    inverse scaling and squaring convergent), result typed by D5.
  - `funm((a, f))`: `f(A)` for the scalar function `f`. **The callable is
    applied to complex scalars for a real input** (`rsf2csf` always, then
    `_maybe_real`), so the real-input overload takes `F: Fn(&Complex<T::Real>)
    -> Complex<T::Real> + Send + Sync` and the complex-input overload `F:
    Fn(&T) -> T + Send + Sync` (the `map_f` closure rule; no `'static`, the
    closure is not stored). No real-input/real-function convenience
    overload: the function must see the complex eigenvalues SciPy sees.
  - Names: SciPy's throughout. `matrix_power(a, isize)` stays the integer
    power entry.
- **D7** SciPy's `overwrite_a` by ownership (the schur / lu rule): an owned
  or mutable input in the device order is consumed as the Schur scratch and
  destroyed; an immutable or off-order input is only read. The outputs are
  always fresh (a function value, not a factorization — nothing is written
  back into `a`). Module docs state the mapping.
- **D8** The triangular-input shortcuts (SciPy parity, owner's "for your
  recommendation"): each slice that is already `(quasi-)upper triangular`
  (an O(n²) scan: every entry below the first subdiagonal is exactly `0`;
  for the real form a non-zero first subdiagonal entry marks a 2x2 block)
  skips `?GEES` — `T = A`, `Z = None`, eigenvalues from the diagonal (real:
  1x1 blocks; standardized 2x2 blocks `[a b; c a]` by the closed form
  `a ± sqrt(-b·c) i`) — and the back-transform is skipped. `logm` of a
  triangular input takes its negative-diagonal branch this way (probed:
  `logm([[1, 1], [0, -1]])` is complex).
- **D9** Zero size: `N == 0` or an empty batch makes no driver call and
  returns empty outputs (`(..., 0, 0)`), for all four entries. SciPy's
  `logm((0, 0))` raises `ValueError` (an `argmax` of an empty sequence —
  its own accident); rstsr returns the empty result — a documented
  divergence. `fractional_matrix_power` of an empty slice with integer `t`
  follows `matrix_power` (the empty identity).
- **D10** Errors — **error where no value exists, the value where one
  exists; no fudge** (owner: recommendation):
  - `logm` of an exactly singular matrix (a zero on the diagonal of the
    triangular form): `InvalidValue` "logm: the matrix is singular; no
    logarithm exists". SciPy's `1e-20` replacement is not copied.
  - `sqrtm` with a zero eigenvalue: the value is returned — the root exists
    for a singular PSD matrix (SciPy warns, returns it) — and where no
    root exists (`[[0, 1], [0, 0]]`) the entries SciPy fills with `inf`
    are `inf` (the `lu_solve` "a singular `U` gives `inf`/`NaN`" rule);
    `?TRSYL` `info > 0` (a singular Sylvester equation) → `inf` in that
    block, no error. Documented in the module doc; `X @ X` vs `A` is the
    caller's check.
  - `fractional_matrix_power`, fractional `t`, singular matrix: `t < 0` →
    `InvalidValue` (no value; SciPy gives all-NaN); `t > 0` → the `funm`
    fallback `A^⌊t⌋ · funm(A, x^(t − ⌊t⌋))` (SciPy's path, D11) — a value
    exists (`0^t = 0` on the null space).
  - `funm`: no error for a defective matrix — the Parlett recurrence
    divides by `T[j, j] − T[i, i]`; when that is `0` the division is
    skipped and the entry keeps the pre-division value (SciPy's silent
    wrong value: `funm([[1, 1], [0, 1]], exp)` returns `[[e, 0], [0, e]]`,
    exact `[[e, e], [0, e]]`). Documented ("defective matrices: inaccurate
    result, no estimate"); not an error because `funm(I, exp)` is valid.
  - `ndim < 2` or a non-square slice → `InvalidLayout`; a NaN / `inf` input
    is not pre-checked (the skill §6 rule) and surfaces as LAPACK's own
    failure (`info > 0` → `InvalidValue` "Lapack GEES (info = i)") or as
    `inf`/`NaN` entries; `info < 0` → the `map_lapack_info` internal-bug
    message; `-1010`/`-1011` → `MemoryError`. One failing slice fails the
    call; an in-place input is left unspecified after an error (the
    `matrix_power` wording).
- **D11** `fractional_matrix_power`'s `funm` fallback exists from day one
  (`funm` is in this task): a singular matrix with `t > 0` takes
  `A^⌊t⌋ · funm(A, |x| x^b)`. The integer part `A^a` is `matrix_power`
  (which for `a < 0` inverts — fine, the matrix is non-singular on that
  path; a singular matrix never reaches `a < 0` because `t > 0` and the
  floor is `>= 0`).
- **D12** The accuracy channel is **silent** (owner: "Acknowledged"): no
  error-estimate output, no warning. `sqrtm`'s "ill-conditioned" is the
  `?TRSYL` `info > 0` → `inf` block; `logm`'s `errest` needs a second
  `expm` (not implemented yet) and is not computed; `funm`'s `minden` is
  not returned. Module docs tell the caller how to check (`X @ X` vs `A`,
  `expm(L)` vs `A` once `expm` exists, `is_finite`). **Carried to the
  `expm` grill**: re-check `logm` once `expm` exists — add the
  `expm(logm(A)) ≈ A` identity test, and decide there whether an `errest`
  form is wanted.
- **D13** `rsf2csf` is an **internal** kernel (owner: "Okay. Just be careful
  on matrix/tensor stride"): it converts the real quasi-triangular `T` and
  `Z` of `?GEES` to the complex Schur form in place (SciPy's bottom-up
  Givens loop over the 2x2 blocks; eigenvalues of a block by the closed
  form). It operates **only on the raw column-major buffers of the `GEES_`
  result in the call order** (`T` = the consumed input buffer, `Z` = the
  builder's fresh output — both allocated in one order by the builder),
  never on strided tensor views: the kernel contract says so, and the
  entry-level layout tests assert that an off-order or strided input gives
  the same values as an in-order one (the conversion to the call order
  happens once in `overwritable_convert_with_order`, before any kernel).

## Layering and the kernels

- **D14** Hybrid (the pre-grill's option (c), owner's recommendation):
  - **`rstsr-blas-traits/src/matfun/`** (new module, compiled once for the
    five devices — no symlinks): safe functions over column-major slices
    (`&mut [T]` with an explicit leading dimension), 1:1 ports of the SciPy
    kernels, calling the `?TRSYL` driver through its builder (D16) and pure
    scalar math (`num::Float` / `ComplexFloat`):
      `is_quasi_upper_triangular`, `spectrum_of_triangular` (1x1 / 2x2
      closed forms), `rsf2csf`, `sqrtm_recursion` (real and complex; the
      1x1 / 2x2 closed forms, the never-split 2x2 Schur block, `?TRSYL`
      for the off-diagonal blocks, `scale` applied to the solved block),
      `real_schur_to_complex` (SciPy's in-place rotation of the 2x2 blocks
      for the negative-eigenvalue case of `sqrtm`), `sqrtm_triu` (the
      blocked triangular square root of `_sqrtm_triu`, block size 64),
      `inverse_squaring_helper` (the `_inverse_squaring_helper` flow with
      the per-function `theta` table), `logm_pade` (the partial-fraction
      Padé over Gauss–Legendre nodes), `fractional_power_pade` (the
      continued fraction), `logm_superdiag_entry` /
      `fractional_power_superdiag_entry` / `briggs_helper` /
      `unwindk` (the scalar helpers), `gauss_legendre_nodes(m)` (the
      Newton-on-Legendre generator, `m ≤ 16`, agrees with
      `scipy.special.p_roots` to `5e-15`), `parlett_recurrence` (`funm`),
      `maybe_real` (the `_maybe_real` test).
    - Kernels are `pub` within the crate (reachable from
      `rstsr-linalg-traits`), **not** re-exported through any prelude
      (they are implementation, not API); unit tests on raw buffers live
      in the module (`#[cfg(test)]`, f64 / c64, checked against the SciPy
      values recorded in `PLAN.md`).
    - The 1-norm of a triangular buffer for the inverse scaling and
      squaring: the **exact** 1-norm (`_onenormest`'s block estimator is a
      speed device for SciPy's slow scalar loops; an `O(n²)` column-sum
      pass is negligible here). Documented as a divergence in values only
      where the estimate and the exact norm straddle a `theta` (the degree
      `m` / root count `s` may differ from SciPy's for the same matrix —
      both are valid; the fingerprints are taken on cases where SciPy's
      estimate equals the exact norm, verified in the plan).
  - **`rstsr-linalg-traits`**: the tensor plumbing only —
      `blas_impl/{sqrtm,logm,fractional_matrix_power,funm}.rs` (symlink ×5)
      and `ref_impl_matfun_*.rs` compositions in `ref_impl_blas.rs`:
      `StackLayout`, device order, the one `overwritable_convert_with_order`
      for the stack, per slice `GEES` (or the triangular shortcut) →
      the branch decision from `w` / the form → the kernel on the raw
      buffers → the back-transform `Z U Zᴴ` (`GEMM`) → the write into the
      output stack (real or complex, D3). Nothing numeric in this crate.
- **D15** The `matfun/` module is a new kind of content in
  `rstsr-blas-traits` (algorithms, not routine translations). Recorded as a
  skill gap (D26); `rules/code-concepts.md` needs no edit now (the module
  follows the crate's existing conventions: `pub` items documented, no
  `unsafe` outside the driver calls it makes through builders).
- **D16** `?TRSYL` driver in the `GEES` shape (owner's recommendation):
  `pub trait TRSYLDriverAPI<T>` in `src/lapack_eig/trsyl.rs`:
  `unsafe fn driver_trsyl(order, trana: char, tranb: char, isgn: blas_int,
  m, n, a: *const T, lda, b: *const T, ldb, c: *mut T, ldc, scale: *mut
  T::Real) -> blas_int`. Builder `TRSYL_<'a, 'b, 'c, B, T> { a:
  TensorView, b: TensorView, c: TensorReference, trana: FlagTrans, tranb:
  FlagTrans, isgn: blas_int }` (defaults `NoTrans`, `NoTrans`, `1`) →
  `(TensorMutable2<'c, T, B>` (the solution in `c`'s storage), `T::Real`
  (`scale`))`; the `GETRF_` shape with its `run_with_info()` / `run()` pair — **`info >
  0` is a valid result** (`?TRSYL`: "`(A, B)` had a singular pair; the
  equation is singular" — the caller decides: `inf` in that block), so
  `run_with_info()` maps only `info < 0` and `-1010`/`-1011` and returns
  `(c, scale, info)`; `run()` maps `info > 0` to `InvalidValue` "Lapack
  TRSYL (info = i)" like every other builder (the generic `map_lapack_info`
  path), for callers that want the error. The `matfun` kernels use
  `run_with_info()`. Aliases
  `TRSYL` / `STRSYL` / `DTRSYL` / `CTRSYL` / `ZTRSYL`. Zero size (`m == 0`
  or `n == 0`): `c` untouched, `scale = 1`, `info = 0`, no driver call.
  Thunk `driver_impl/lapack/eig/trsyl.rs` (the LAPACKE translation: no
  workspace, no query — the `getrf` shape; `RowMajor` → the three operands
  transposed in (`A`, `B` read-only) and `C` back, in the `xxx_work` two-tier
  form; the user-side RowMajor checks `lda < m`, `ldb < n`, `ldc < n` → indices
  `-7`, `-9`, `-11` (row-major strides: `lda >= m`, `ldb >= n`, `ldc >= n`;
  corrected 2026-11-28 during B1 — the drafted "ldc < m → -11, LAPACKE
  adds ldc < n → -12" was wrong: `ldc < m` has no RowMajor meaning, and
  LAPACKE's own `ldc < n` check is the -11 one here, reported in the
  Fortran numbering per house convention)) and passthrough `driver_impl/lapacke/eig/trsyl.rs`
  (high-level `LAPACKE_?trsyl`; OpenBLAS and MKL only). Registered `+
  TRSYLDriverAPI<T>` in the `LapackDriverAPI` bundle (`trait_def.rs`, the
  `// lapack_eig` group); `pub mod trsyl;` in `lapack_eig/mod.rs` and the
  two `driver_impl/*/eig/mod.rs`.
- **D17** No `?LANV2` (owner's recommendation): SciPy calls it only in the
  triangular-input shortcut, on standardized 2x2 blocks, where the closed
  form `a ± sqrt(-b·c) i` gives the same numbers (probed: `dlanv2` returns
  `0.3 ± 4.0i`, `cs = 1`, `sn = 0` on such a block, identically on all four
  libraries). `[sd]lanv2_` is bound only in the MKL and AOCL ffi crates
  (the netlib `lapack.h` is generated from the LAPACKE wrappers and has no
  `dlanv2`), so using it would need a generator patch of
  `rstsr-lapack-ffi`; not done.
- **D18** `rsf2csf` is not a public entry (D13): a public form needs its
  own four input kinds, layout tests and docs, and the complexify-first
  `schur` form was dropped in the schur grill (D2 there). Carried to the
  "later" list with the sorted `schur`.

## Tests

- **D19** Driver `blas_tests_impl/driver_impl/f64/trsyl.rs` (new; symlink
  ×5; validator section `# ### trsyl` in `driver_validation_f64.py`): the
  layout matrix of the three operands (f-contig, f-padded, c-contig,
  c-padded, non-contiguous) × two device orders × `(m, n) ∈ {(1, 1), (2,
  3), (3, 2), (5, 6)}`: parity of `C` and `scale` against the f-contig
  run; the Sylvester residual `A X + X B = scale · C₀` recomputed from
  the returned pieces (the ctypes probe's check, `1e-10`); `scale`
  read-back; zero-size (`m = 0` / `n = 0`: no call, `C` untouched);
  `info > 0` on a singular pair (`A = B = 0` of size `1`: `info = 1`,
  `run_with_info` returns it, `run` maps it to `InvalidValue`);
  `lda < m` → Fortran `-7` → the builder's `InvalidValue` internal-bug
  message. One `1024 × 1024` case with the residual only (the `?TRSYL`
  **result is not build-portable**, probed — no fingerprint).
- **D20** Linalg `linalg_func/func_{f64,c64}/{sqrtm,logm,fractional_matrix_power,funm}.rs`
  (symlink ×5 each; validator sections `# ### sqrtm`, `# ### logm`, `# ###
  fractional_matrix_power`, `# ### funm` in both scripts), SciPy 1.18.1 at
  full precision, tolerance `1e-8`:
  - **f64 fingerprints, 4 values** (the owner's 1–4 rule): the SciPy
    docstring 2x2 `A = [[1, 3], [1, 4]]`: `fp(sqrtm) = -0.659624506145561`,
    `fp(logm) = -1.217333263132545` (both `Real`); the 1024 `b-f64` manifest
    (SPD, the real branch): `fp(sqrtm) = -4.459635448230355`,
    `fp(logm) = -3.1371817220735885`.
  - **c64 fingerprints, 2 values**: the 1024 `a-c64` manifest: `fp(sqrtm)
    = 56.186398698750224 - 310.4350579856976i`, `fp(logm) =
    80.04527596449307 - 213.45771536075338i` (real and imaginary parts
    compared separately — the c64 convention).
  - **`fractional_matrix_power`** has no fingerprint of its own: asserted
    `fmp(b-f64, 0.5) ≈ sqrtm(b-f64)` (SciPy's two algorithms agree to
    `1e-14` there), `fmp(A, 0.5) ≈
    sqrtm(A)` on the docstring matrix, and the identities below.
  - **`funm`**: no fingerprint value: the docstring `x²` on `[[1, 3], [1, 4]]`
    → `[[4, 15], [5, 19]]` is asserted entry-wise (`1e-12`; SciPy's own
    output is `4.000000000000002, 15.000000000000007, …` — the Parlett
    recurrence's rounding — so a fingerprint of near-integers is
    noise-prone and not used), plus the identities below; the `exp`
    fingerprint waits for `expm`.
  - The complex-branch 1024 case (`a-f64`, 13 negative real eigenvalues) is
    **self-validated** for all four entries (`Complex` variant, finite,
    the identities), not fingerprinted: the complex branch carries the
    largest cross-build rounding spread.
  - **Portability gate before fixing the tolerances** (plan item): run the
    Rust kernels on the four libraries (system OpenBLAS 0.3.32, conda
    0.3.34, MKL 2026.1, AOCL 5.3.0) and compare the six fingerprint values;
    expected portable (an eig-based cross-check of `sqrtm(a-f64)` agrees
    to `2.8e-13 · |S|max`; the SPD case agrees with the `eigh` recipe to
    `2.4e-14`), but **measured, not assumed** — a value that does not port
    moves to self-validation, as `schur`'s factors did.
- **D21** Self-validation and the small-size cells:
  - Identities at 1024: `sqrtm`: `X @ X ≈ A` (both manifests, both
    dtypes; the library-independent oracle); `fractional_matrix_power`:
    `fmp(0.5) @ fmp(0.5) ≈ A`, `fmp(a, 2.5) ≈ A @ A @ fmp(a, 0.5)`
    (the floor path) and `fmp(a, 1.5) ≈ A @ sqrtm(a)`; `funm`:
    `funm(A, |x| x·x) ≈ A @ A`, `funm(A, |x| x) ≈ A`,
    `funm(A, |x| 1) ≈ I`; `logm`: no `expm`-free identity — finite,
    variant, and `logm(I) = 0` / `logm` of the docstring matrix
    fingerprint; `expm(logm(A)) ≈ A` is the carried item (D12).
  - Batch parity against per-slice 2-D calls, both device orders, layouts
    (c-, f-contiguous, strided), the four input kinds (consumed as the
    Schur scratch — an in-order owned / mutable input is destroyed, an
    off-order mutable input untouched), zero-size (`(0, 0)`, `(2, 0, 0)`,
    an empty batch), `ndim < 2`, non-square.
  - The branch cells: `diag(1, -2, 3)` → `Complex` for all four;
    `[[0, 1], [-1, 0]]` (rotation) → `sqrtm`/`logm` `Real`, `fmp`
    **`Complex`** (SciPy keeps the dtype of the branch taken), `funm(exp)`
    `Real` (SciPy's `_maybe_real`: `exp(J) = cos(1) I + sin(1) J`;
    corrected 2026-11-29 — the cell was listed as `Complex`); a
    positive-spectrum non-symmetric real matrix → `Real` for all; the
    batch `[2I, diag(-2, 3)]` → `Complex` as a whole.
  - The shortcut cells: the triangular `[[1, 1], [0, -1]]` → `logm`
    `Complex` with `fp ≈ -3.959i`; the rotation matrix (its own 2x2 block;
    the shortcut is exercised, its result checked through the values and
    `funm(R, |x| x·x) = R @ R`).
  - The 1x1 cells: `sqrtm([[-4]]) = 2i` (`Complex`), `logm([[-1]]) = iπ`,
    `sqrtm([[0]]) = 0` (`Real`, the singular-PSD rule), `logm([[0]])`
    errors, `fmp([[4]], 0.5) = 2`.
  - The error cells (D10): `logm(diag(1, 0, 2))` → `InvalidValue`;
    `fmp(diag(1, 0, 2), -0.5)` → `InvalidValue`; `fmp(diag(1, 0, 2), 0.5)`
    → the `funm` fallback → `diag(1, 0, sqrt(2))`; `fmp(diag(1, 0, 2),
    2.0)` → `matrix_power` → `diag(1, 0, 4)`; `sqrtm([[0, 1], [0, 0]])` →
    `[[0, inf], [0, 0]]`; `funm([[1, 1], [0, 1]], exp)` → `e I` (the
    documented wrong value); the `into_real()` of a `Complex` result →
    `InvalidValue`; `into_complex()` of a `Real` result → `im = 0`.
  - Verification matrix: OpenBLAS `lapack` (system 0.3.32) and `lapacke`
    (conda 0.3.34), MKL 2026.1 and AOCL 5.3.0 (the four entries'
    subsets), BLIS / KML `cargo check --all-targets`, ilp64 `cargo
    check`, clippy `-D warnings` (`--all-targets --all-features`, the CI
    command), `cargo fmt --check`, `cargo doc`, the cheat-sheet test.
- **D22** The kernel unit tests in `matfun/` (`rstsr-blas-traits`, no
  device needed): each kernel on the small SciPy values recorded in
  `PLAN.md` — the 2x2 closed forms (residual `1e-15`), `rsf2csf` of the
  SciPy docstring 3x3 (`T2`, `Z2` to `1e-15`), `sqrtm_recursion` on a
  6x6 Schur form (`X @ X ≈ T`), `sqrtm_triu` vs `_sqrtm_triu` values,
  `gauss_legendre_nodes` vs the SciPy nodes (`5e-15`), the scalar helpers
  (`unwindk`, `briggs`, the superdiagonal entries) on the SciPy formulas,
  `parlett_recurrence` on a 4x4 vs SciPy's `_funm_loops` values.

## Docs, delivery, skill

- **D23** Docs: rustdoc on `MatrixFunctionResult` (one-sentence title; the
  per-entry rule of D5; `into_complex` / `into_real`); the four module docs
  (one-sentence titles; Matrix slices; The inputs are consumed as scratch;
  Result type; Overloads; See also); a "DeviceFaer backend notes" bullet
  group in `cheatsheet_linalg.md` (no table row and no cheat-sheet test /
  parity row: that suite is faer-backed — the LU / ldl / schur precedent);
  a bullet in `array_api_standard_extension.md`. No new page.
- **D24** Delivery: on `261128/blas-matrix-functions`, commits in the ldl
  order — `?TRSYL` driver → `matfun/` kernels (+ unit tests) → types /
  trait rows / compositions → the four entries + device wiring → tests +
  validators → docs — each building and passing on its own. No commit in
  rstsr without the owner's word; no push to `origin`; **no PR** until the
  campaign's matrix functions are implemented.
- **D25** Carried over without a decision number: the QR / eig / lstsq /
  LU / ldl / schur conventions (layers, stacking, input policy, the test
  matrix, thunk policy, one-sentence docstring titles, no decision ids in
  rstsr code).
- **D26** Skill gap notices (the `lapacke-translation` gap-notice rule;
  the skill is left untouched — the QR / ldl / schur precedent). Four rows,
  ready to paste:
  1. §1 (where things live): *a multi-step matrix-function algorithm
     (Schur-based `sqrtm` / `logm` / `funm` …) is not a routine translation:
     its numerics live in `rstsr-blas-traits/src/matfun/` as safe functions
     over column-major buffers calling the drivers through their builders;
     the linalg tier does the tensor plumbing only.* (ADR-0010 §"Scope"
     gains one sentence; `rules/code-concepts.md` needs no change.)
  2. §3a (workspace table): *`trsyl` — no workspace, no query (the `getrf`
     shape); `info > 0` is a **valid result** ("the equation is
     singular"), returned to the caller, not mapped.*
  3. §3b (error mapping): *a routine whose `info > 0` is a valid result
     (`getrf` with a zero pivot, `trsyl` with a singular pair) returns it
     and lets the caller decide (`lu_factor` hands out the factors; the
     `sqrtm` recursion puts `inf`).*
  4. §3a / §1 (missing binding): *`[sd]lanv2_` is absent from the netlib
     `rstsr-lapack-ffi` because the netlib `lapack.h` is generated from the
     LAPACKE wrappers (no `LAPACKE_dlanv2`); it is bound in the MKL and
     AOCL crates only. A kernel needing 2x2 block eigenvalues uses the
     closed form `a ± sqrt(-bc) i` of the standardized block, or binds
     `lanv2` through a generator patch (its own rstsr-ffi change).*

## Carried to the later grills

- The `expm` family (task 3): the `expm(logm(A)) ≈ A` identity test, the
  optional `errest` form of `logm` (D12), the `funm(A, exp) ≈ expm(A)`
  cross-check, `expm`'s own triangular shortcuts (the same
  `is_quasi_upper_triangular` kernel).
- `signm`: `funm` + the Newton fallback; its own grill.
- A public `rsf2csf` and the sorted `schur` (D18).
- The Schur-family skill gaps (D26) when the owner edits the skill.

- **D27** (2026-11-28, from B1) `?TRSYL` write-back: the RowMajor bridge
  transposes `C` back for `info >= 0` (a singular pair, `info = 1`, is a
  valid result and `C` holds the scaled solution — the `getrf` exception
  rule); `info < 0` skips the write-back (LAPACKE diverges by writing back
  unconditionally; unobservable through the builder, which maps `info < 0`
  to an `Err` first).
- **D28** (2026-11-28, from B1) test-authoring: `blas_tests_impl`'s
  `make_case` padded variants ("f-padded", "c-padded", "non-contig") carry
  *different logical matrices* than the tight variants (the pool is filled
  with the padded stride), so a parity reference must be built per case
  from the case's own logical elements — the `gees.rs` pattern (extract,
  rebuild tight, run) — never from the tight variant's fixture. Residual
  tests on `?TRSYL` operands need quasi-triangular inputs (Schur forms or
  made triangular): the solver reads only the upper triangles, and `C`
  must be snapshotted before the in-place call.
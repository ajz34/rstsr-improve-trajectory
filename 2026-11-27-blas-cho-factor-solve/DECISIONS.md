# DECISIONS — `cho_factor` / `cho_solve` on the BLAS devices, zero-copy `?POTRF`

Recorded 2026-11-27 (Asia/Shanghai). rstsr `1c9ae54` (`main`: LU + LDL #173),
rstsr-ffi `83efe50`, clean trees. Grill: `GRILL-R1-QUESTIONS.md` (Q1–Q10),
`GRILL-R2-QUESTIONS.md` (Q11–Q15, the flips). All answers were given on
screen; R1's are transcribed at the top of R2, R2's below.

## Owner's answers to R2 (agent transcription; given on screen 2026-11-27)

- **Q11** — "Yes, but just note that the direct translation of potrf
  function from lapacke translation files should still be of same (that do
  ix2 c2r/r2c), just change how to call that in driver."
- **Q12** — "This is not of highest priority; or I mean that it is not
  enforced to be applied. But you can surely try that."
- **Q13–Q15** — "Others follow your recommendation."
- **"Please note if you are closing grill, please not proceed to
  implementation."**

So the grill is closed and **nothing is implemented**; `PLAN.md` is the
hand-off for when the owner gives the go.

## Scope

- **D1** Two entries on the five BLAS devices, through the shared trees:
  `rt::linalg::cho_factor` (SciPy `cho_factor`) and `rt::linalg::cho_solve`
  (SciPy `cho_solve`), composed over the existing `POTRF` and `TRSM`
  builders. No faer entry (the `lstsq` / `lu` / `ldl` precedent; faer's
  `llt` makes a faer pair a small follow-up). Only OpenBLAS (OpenMP) is run
  locally, under `lapack` and `lapacke`; MKL / AOCL run the cho subsets;
  BLIS / KML are `cargo check`ed. No FFI change, no new driver routine.
- **D2** Out of scope: banded forms, `check_finite` / `overwrite_*` flags
  (ownership is the signal), `trans` forms for `cho_solve` (SciPy has none),
  a `?POTRS` translation, the same uplo flip for `?SYTRF` / `?HETRF` /
  `?SYSV` / `?SYEV` (recorded as a follow-up: they share the triangle-only
  output that makes it possible).
- **D3** In scope by the owner's Q5 / Q11: the **`POTRF_` builder calls the
  driver without the row-major bridge** (D14), which also changes what
  `cholesky` costs (not what it returns).

## Shared types (`rstsr-linalg-traits/src/traits_def.rs`, `#region cholesky_factor`)

- **D4** `pub struct ChoFactorResult<C> { pub c: C, pub uplo: FlagUpLo }` with
  type-preserving `(C, FlagUpLo)` conversions both ways (the
  `LuFactorResult` shape). The flag is `FlagUpLo`, not SciPy's `bool`: the
  house triangle selector, read at the call site (the `ldl` decision).
  `ChoFactorAPI`, `ChoSolveAPI` and `cho_factor[_f]`, `cho_solve[_f]` in the
  three `duplicate_item` tables (ASCII order: before `CholeskyAPI`), the
  traits in `rstsr_traits`, the functions in `rstsr_funcs`, the struct in
  `rstsr_structs`. `rt::linalg` globs the prelude; the `rstsr` facade needs
  no code edit.

## `cho_factor`

- **D5** Forms: `cho_factor(&a)` and `cho_factor((&a, Lower))` /
  `cho_factor((&a, Upper))`, each with the four input kinds (`&TensorAny`,
  `TensorView`, `Tensor`, `TensorMut`). Read-only kinds return
  `ChoFactorResult<Tensor<T, B, D>>`; an owned / `TensorMut` input is
  factored in place and returned as `ChoFactorResult<Tr>` (the `lu_factor` /
  `cholesky` rule; an off-order mutable input is factored in a work buffer
  and written back). Static dims typed by `a`.
- **D6** Default triangle = the device order (the `cholesky` rule:
  `RowMajor => Lower`, `ColMajor => Upper`), so `cho_factor(&a).c` and
  `cholesky(&a)` hold the same triangle on one device; the result carries
  the flag. SciPy's `lower = False` default is not followed (the siblings
  would disagree on a row-major device for no gain).
- **D7** Shapes: `c` is `(..., N, N)` under a row-major device and
  `(N, N, ...)` under a column-major one; the factor sits in the `uplo`
  triangle; slices must be square.
- **D8** The other triangle (SciPy's `clean` rule through ownership):
  **cleaned exactly for an immutable input**.

  | input | buffer | other triangle of `c` |
  |--|--|--|
  | `&TensorAny` / `TensorView` | copied | zero (`c == cholesky(a, uplo)`; SciPy's default path) |
  | `Tensor` / `TensorMut`, in the device order | factored in place | the input's values, untouched (SciPy `overwrite_a = True`; the `n²/2` clean is what `cho_factor` saves) |
  | `TensorMut`, off-order | work buffer, written back | the input's values (copied), not cleaned |

- **D9** Errors: `ndim < 2` or a non-square slice → `InvalidLayout`; a slice
  that is not positive definite → the `POTRF` error (`"Lapack POTRF (info =
  i)"`, what `cholesky` raises today — see D16); `info < 0` → the
  internal-bug message; `-1010` / `-1011` → `MemoryError`. Zero size:
  `N == 0` → no driver call, `(…, 0, 0)` zeros; an empty batch likewise;
  the flag is returned either way.

## `cho_solve`

- **D10** Forms:

  | form | meaning |
  |--|--|
  | `cho_solve((c, uplo, b))` | core flat form |
  | `cho_solve(((c, uplo), b))` | the nested SciPy form (generic delegation) |
  | `cho_solve((&factors, b))` / `cho_solve((factors, b))` | the `ChoFactorResult` as it is |
  | `cho_solve(((&l, Lower), &b))` | any triangular matrix + flag, e.g. a `cholesky` result |

- **D11** Operand kinds and outputs (the `lu_solve` tables): `c` is
  `&TensorAny` / `TensorView` / `Tensor` with a read-only `b` (6 core rows);
  any of the four kinds with a consumed `b` (8 core rows). `b` read-only →
  a fresh `Tensor<T, B, IxD>` (dynamic rank: the broadcast may change it);
  `b` consumed (`TensorMut`, `Tensor`) → `TrB`, solved in place. The
  factor is only read.
- **D12** Shapes: `c` `(..., N, N)` (row-major device) / `(N, N, ...)`
  (column-major); `b` `(..., N, K)` or the vector form `(..., N)` under
  row-major, `(N, K, ...)` / `(N, ...)` under column-major; the batch dims
  of `c` and `b` broadcast (`SolvePlan`); the solution has the shape of `b`
  broadcast. Next to a stacked factor a 2-D `b` is the vector form (the
  LU rule; give it a size-1 batch axis to share a matrix).
- **D13** Composition = `?POTRS` = two `TRSM` calls per slice on the factor
  as it is (one triangle is read, so a cleaned or uncleaned factor, or one
  with garbage elsewhere, serves): `Lower` → `TRSM(c, Lower, NoTrans,
  NonUnit)` then `TRSM(c, Lower, ConjTrans, NonUnit)`; `Upper` → `TRSM(c,
  Upper, ConjTrans)` then `TRSM(c, Upper, NoTrans)`. Bit-identical to
  `?POTRS` on one library (probed). `b` goes through
  `overwritable_convert_with_order` once per stack; each step is
  `clone_to_mut`-ed before the next (the `lu_solve_in_place` pattern); the
  per-slice loop runs under `with_blas_num_threads`. The one-step helper
  `trsm_in_place(tri, uplo, transa, diag, y)` is extracted from
  `lu_solve_in_place` and shared by both entries (no behaviour change for
  `lu_solve`). Entry: `solve_plan(c.shape(), b.shape(), order, "cho_solve")`
  + `solve_stack_f`. No `?POTRS`, no trait change, no thunk.
- **D14** Contract: non-square `c` / `ndim < 2` / `b` breaking the shape or
  batch rules → `InvalidLayout`; devices differ → `DeviceMismatch`; `N == 0`
  or `K == 0` → empty solution without a driver call; an off-order mutable
  `b` is solved in a work buffer written back; no NaN pre-check (policy).
- **D15** The `ConjTrans` step on an **off-order** factor: the owner marked
  the rewrite **optional, not enforced** ("you can surely try that"). If
  applied, it lives in `trsm_in_place`: when `transa == ConjTrans` and the
  factor is off-order for the call, `Lᴴ x = y` runs as `x = conj((Lᵀ)⁻¹
  conj(y))` — conjugate `y` in place (`op_muta_func`), `TRSM(tri, uplo,
  Trans)`, conjugate back; bit-identical (conjugation is exact); `4 N K`
  bytes against the builder's `n²` copy of `conj(aᵀ)`, so no size gate. The
  call order follows `b` as the builder computes it
  (`get_output_order(&[None, Some((b.c_prefer(), b.f_prefer()))], &[], default)`),
  not the device: the vector form hands `TRSM` an `(N, 1)` slice that may be
  f-prefer on a row-major device. In-order factors keep the literal call.
  Without the rewrite an off-order factor costs one `n²` copy per slice (the
  `lu_solve` behaviour today). Decision rule for the implementer: apply it
  only if it lands small and the bit-equality tests (D21) pass; otherwise
  record it as a follow-up.

## Driver tier (`rstsr-blas-traits`) — one call-site change

- **D16** `POTRF_::internal_run` (`src/lapack_solve/potrf.rs`) keeps
  `overwritable_convert`, the square check, the zero-size synthesis and the
  error mapping, and calls the driver without the row-major bridge: after
  the layout order of the converted buffer is known,
  `f-prefer` → `driver_potrf(ColMajor, uplo, n, ptr, lda)` (as today);
  `c-prefer` → `driver_potrf(ColMajor, uplo.flip(), n, ptr, lda)` on the
  **same pointer** with the same leading dimension (the row stride of the
  C view is the column stride of its transposed view). The transposed view
  of a Hermitian buffer is the same matrix (conjugate for complex), and the
  flipped `uplo` places the factor in the requested triangle of the buffer —
  real and complex (probed 7×7 and 1024²; the 1024 fingerprints equal the
  `cholesky` constants within `2.8e-13`). Both thunk trees take their
  `ColMajor` branch, so `lapack` and `lapacke` make the same Fortran call.
  `cholesky` inherits the saving (two `n²` serial transposes per slice gone
  on a row-major device); the `POTRF` error text is unchanged.
- **D17** The thunks `driver_impl/{lapack,lapacke}/solve/potrf.rs` are
  **untouched**: their RowMajor branches (the ix2 r2c / c2r bridge, the
  LAPACKE pass-through) stay the direct LAPACKE translation for direct
  driver callers (owner, Q11).
- **D18** Skill `lapacke-translation` (rstsr-agents, no auto-commit; edit
  applied at implementation time): §2b gains one sentence — *"A Hermitian
  factorization whose output is one triangle (`potrf`) needs no bridge: a
  c-prefer buffer is factored through its transposed view with `uplo`
  flipped, which places the factor in the requested triangle of the buffer
  (real and complex)."* Edit on contradiction (§2 "c-prefer → bridge copy
  in", §2b "full-matrix copies for every bridged matrix"); the LU Q11
  precedent. Nothing is recorded for `trsm` (owner, Q8: BLAS, not LAPACKE;
  no cblas translation skill is planned).
- **D19** The flip tables (the "all situations" of Q5), kept in sync with
  the code:

  `?POTRF` (after D16):

  | device | converted buffer | driver call | copies |
  |--|--|--|--|
  | any | f-prefer | `ColMajor`, `uplo` | none |
  | any | c-prefer | `ColMajor`, `uplo.flip()` | none (was: two transposes / `?po_trans` in and out) |
  | any | non-contiguous | gathered by `overwritable_convert` | one (mandatory) |

  `TRSM` per step of `cho_solve` (`y` in the device order; after D15 when
  applied):

  | device | factor `c` | step | builder path | copies |
  |--|--|--|--|--|
  | RowMajor | c-prefer | `N`, `C` | row-major branch: `aᵀ`, `bᵀ`, side Right, uplo flip | none |
  | RowMajor | f-prefer | `N` | `flip_trans` → `(T, cᵀ)` | none |
  | RowMajor | f-prefer | `C` | `(N, conj(cᵀ))` materialized, or the D15 rewrite | `n²` / none |
  | ColMajor | f-prefer | `N`, `C` | column-major branch, in order | none |
  | ColMajor | c-prefer | `N` | `(T, cᵀ)` | none |
  | ColMajor | c-prefer | `C` | `(N, conj(cᵀ))`, or the D15 rewrite | `n²` / none |
  | any | non-contiguous | any | `change_prefer` gathers | `n²` (unavoidable) |

## Tests, docs, delivery

- **D20** Fingerprints (SciPy 1.18.1 reference, validator sections
  `# ### cho_factor` / `# ### cho_solve`, literals pasted into Rust at
  `1e-8`; one full-size call each; owner Q7: 2–5 cases per function and
  dtype). `A = b` of the manifests (SPD / Hermitian PD at 1024), rhs from
  `a`:

  | case | fingerprint |
  |--|--|
  | f64 `cho_factor` lower (the default on a row-major device) | `43.219044785561486` |
  | f64 `cho_factor` upper | `-25.92565512481678` |
  | f64 `cho_solve`, lower factor, `K = 1` | `19.90125411229037` |
  | f64 `cho_solve`, lower factor, `K = 3` | `-27.244637228833668` |
  | f64 `cho_solve`, upper factor, `K = 1` | `19.90125411229034` |
  | c64 `cho_factor` lower, `fp(c)` (the `cholesky` c64 convention) | `62.894940653939656 - 73.4705544337455j` |
  | c64 `cho_factor` upper | `13.720509103164034 - 1.8066465348487615j` |
  | c64 `cho_solve`, lower factor, `K = 1`, `fp(abs ·)` (the `lu_solve` c64 convention) | `5.093725636509232` |
  | c64 `cho_solve`, upper factor, `K = 1`, `fp(abs ·)` | `5.093725636509143` |

  Portability (ctypes, one library per process, SciPy as reference): `L`,
  `U` and the two-TRSM solutions agree within `4.4e-13` on system OpenBLAS
  0.3.32, conda OpenBLAS 0.3.34, MKL 2026.1 and AOCL 5.3.0.
- **D21** Self-validation at n ≤ 6: `L Lᴴ ≈ A` / `Uᴴ U ≈ A`; the other
  triangle zero (immutable) / the input's values (consumed, both device
  orders, padded buffer with NaN padding intact); the flag equals the
  request; `A x ≈ b` (vector and matrix `b`), agreement with
  `solve_general` and `solve_symmetric`; a solve from a `cholesky` result +
  manual flag; garbage in the other triangle changes nothing; **every
  situation of D19**: `cho_solve` over device order (2) × factor storage
  order (2) × `Lower` / `Upper` (2) × vector / matrix `b` (2) × f64 / c64 =
  32 cells, the off-order cells additionally bit-equal to the in-order call
  on the same library (the rewrite is exact); `cho_factor` over the same
  grid with the in-place / write-back / cleaned rules; batch parity against
  per-slice 2-D calls (both device orders × both storage orders), `c` vs
  `b` broadcast; layouts (f / c / strided / padded); in-place `b` (same
  buffer, off-order write-back); the overload tables on 4×4 blocks;
  zero-size (`(0, 0)`, `K = 0`, empty batch); errors (1-D `a`, non-square,
  non-PD, bad `b`, device mismatch); the SciPy docstring example (`A =
  [[9, 3, 1, 5], [3, 7, 5, 1], [1, 5, 9, 2], [5, 1, 2, 6]]`, upper →
  `c = [[3, 1, 1/3, 5/3], [0, 2.449489743, 1.905158689, -0.272165527],
  [0, 0, 2.293307491, 0.855952800], [0, 0, 0, 1.554185626]]`,
  `x = [-0.01749271, 0.11953353, 0.01166181, 0.1574344]` for `b = 1`).
- **D22** Driver `blas_tests_impl/driver_impl/f64/potrf.rs` grows from the
  fingerprint test to the `getrf.rs` layout matrix: six layouts (f-contig,
  f-padded, c-contig, c-padded, non-contiguous, transposed) × two device
  orders × `n ∈ {1, 2, 3, 5, 6}` × `Lower` / `Upper`: the factor equals the
  f-contig run's (values), in place exactly when `c_prefer() ||
  f_prefer()`, padding integrity, the untouched triangle, non-PD `info > 0`,
  zero size. `cholesky`'s linalg tests stay as they are.
- **D23** Docs: rustdoc on `ChoFactorResult`; `//!` module docs on
  `blas_impl/{cho_factor,cho_solve}.rs` in the LU wording (title one
  sentence; shapes under both device orders; the other-triangle rule; the
  read-one-triangle / no-copy policy); one "DeviceFaer backend notes" bullet
  in `cheatsheet_linalg.md` (BLAS-only, no table row: the page's test is
  faer-backed); a note in `array_api_standard_extension.md` that the pair is
  beyond the array API and NumPy. No new page.
- **D24** `README.md` records a before/after timing of `cholesky` at 1024²
  on the row-major device (release, best of 5; the two transposes are the
  visible saving) and of `cho_solve` with `K = 1` for an in-order and an
  off-order factor.
- **D25** Delivery: rstsr branch `261127/blas-cho-factor-solve` off `main`
  `1c9ae54`. Five commits, each building and passing on its own: POTRF call
  flip + driver layout test → types, traits, composition (incl. the
  `trsm_in_place` extraction) → entries + device wiring → tests + validators
  → docs. One PR; no auto-commit (commits only on the owner's word); PR only
  on instruction; no push to `origin`. **Implementation starts only on the
  owner's go** (owner, Q15).

## Carried over without a decision number

The QR / eig / lstsq / LU / LDL conventions of `GRILL-R1-QUESTIONS.md` §0
(layers, stacking, input policy, tests, thunk policy, docstring titles, no
decision ids in rstsr code).

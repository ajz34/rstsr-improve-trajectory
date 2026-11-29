---
name: rstsr-blas-matrix-functions-campaign
description: "2026-11-28 campaign: matrix functions on the BLAS devices on branch 261128/blas-matrix-functions (from main e1edfc8); tasks 1-4 ALL COMMITTED, PUSHED to ajz34 and opened as RESTGroup/rstsr#177 on 2026-11-29 (one PR, all 48 commits 5463541..67b70eb, no auto-merge): schur `5463541..62292e5`, Schur family `75448be..7f69dda`, expm `a597b1e..ae187d6`, trig/hyperbolic family `06800ee..1d43bf0` (2026-11-29); the branch carries the full SciPy matfun surface except signm / expm_frechet / expm_cond; portability: expm+trig cells identical tolerances on all four libraries (tanm/tanhm have NO 1024 cell: pole-ill-conditioned, ~100% fp shift under 1e-15 perturbation); records in 2026-11-28-blas-matrix-functions/{schur,schur-family,expm-family,trig-family}/. PR #177 awaits review and CI; signm / expm_frechet / expm_cond and sorted schur are follow-up branches."
metadata:
  type: project
---

Task directory `2026-11-28-blas-matrix-functions/`; one grill subfolder per
task (`schur/` done; `schur-family/` round 1 issued; `expm-family/` grill R1 issued 2026-11-29 — nine questions,
recommendations marked; `funm/` not opened). Pre-grill record: `DISCUSSION.md` (+ addendum). Owner rules: BLAS devices only, no
faer; **no PR until the matrix functions are implemented** (superseded
2026-11-29: PR #177 opened on the owner's word with the core surface, the
three open entries as follow-ups) — commits, pushes and PRs are the owner's
call at each step; no rstsr edit before the word.

## `schur` (unsorted) — COMMITTED 2026-11-28 on the owner's word (six commits `5463541..62292e5` on `261128/blas-matrix-functions`, not pushed, no PR)

- Batches B1–B5 per `schur/PLAN.md`; verification matrix green: OpenBLAS
  lapack 110+260+28, lapacke 110+260, MKL lapack 110+260 (lapacke gees 7),
  AOCL 110+260, BLIS/KML/ilp64 check, validators, clippy/fmt/doc/cheatsheet.
- **Reviewed 2026-11-28** (two-axis) and fixed where confident — see
  `schur/PLAN.md` § "Review follow-up" and memory
  `rstsr-schur-review-followup`: the "clippy clean" above did NOT cover the
  `lapacke` feature (6 CI-breaking errors, now fixed); driver tests 7 → 18
  (layout matrix), linalg D19/D20 gaps closed. Committed after the owner's
  word (fix commit first, then driver / types / entry / tests / docs). D17
  settled by the owner (`clone_to_mut()` is the rule; GEES, POTRF and
  TRSM's empty-B path fixed, D18 erratum recorded).
- Fingerprint gotcha: the validator sorts each quantity ascending
  independently (`np.sort`); sorting eigenvalues by (re, im) then taking
  `|im|` gives a different fingerprint. `w` is read from T: 2x2 blocks give
  `a ± sqrt(-b·c) i`.
- LAPACKE `?gees_work` checks `ldvs >= n` unconditionally (jobvs-independent,
  unlike GEEV): with `vectors = false` the lapacke passthrough hands a
  scratch VS of `n × n` and `ldvs = MAX(1, n)`. `LAPACKE_dgees` writes
  through `sdim` — never pass null.
- ~~`vec![]` inside a `duplicate_item` body breaks the macro~~ disproven:
  the real trigger was deferred init (`let mut x;` + branch assignment);
  `x.is_null().then(|| vec![..])` is fine.

- rstsr branch `261128/blas-matrix-functions` from `main` `e1edfc8` (#176,
  the bounds refactor — so builders use `BlasDriverBaseAPI<T> +
  XxxDriverAPI<T>` and entries `LapackDriverAPI<T>` alone). Not pushed.
- Name `schur` (not `schur_unsorted`): SciPy default `output` and no
  `sort`, returns `T`, `Z` only; real input → real quasi-triangular form,
  complex input → complex form. `SchurResult<T, Z, S>` with `S =
  Option<usize>` (`sdim` always `None`, slot for a sorted form);
  `From<(T, Z)>` / `Into<(T, Z)>`.
- Driver: `GEESDriverAPI<T>` + `GEES_` builder (`vectors: bool`, keeps `w`
  the complex spectrum in its result) in `lapack_eig/gees.rs`; thunk
  `driver_impl/lapack/eig/gees.rs` (LAPACKE-translation with the RowMajor
  bridge) and passthrough `driver_impl/lapacke/eig/gees.rs` (high-level
  `LAPACKE_?gees`). `SORT='N'`, `select = None` are constants inside.
- Records: `schur/DECISIONS.md` (D1–D24), `schur/PLAN.md`, grill R1/R2.

## Facts worth keeping (measured, ctypes one library per process)

- `?GEES` with `SORT='N'` and a **NULL `select`** is bitwise identical to a
  dummy callback on system OpenBLAS 0.3.32, conda 0.3.34, MKL 2026.1
  (`MKL_THREADING_LAYER=GNU` needed for ctypes in this python env) and AOCL
  5.3.0. `n = 0` needs `lda = ldvs = 1`.
- Schur factors do **not** fingerprint across builds: real `T`/`Z` agree
  with SciPy only up to `n ≈ 7`, complex `T`/`Z` differ already at `n = 3`.
  Portable: the sorted spectrum (`≤ 8e-12`), `A = Z T Zᴴ`, unitary `Z`, the
  SciPy docstring 3×3 example (`fp(T) = 5.344552916503`,
  `fp(Z) = -0.119518079348`). So the 1024 fingerprints of `schur` are the
  spectrum values read from `T` (owner: "usual fingerprints at 1024, 1–4
  values"), never `fp(T)`/`fp(Z)`.
- MKL's optimal `lwork` for `gees` is `3n` at small `n`, OpenBLAS `34n` —
  query, never a formula.

## Owner notes given in the grill (record in module docs)

- Slices are `(..., N, N)` under row-major and `(N, N, ...)` under
  column-major devices; SciPy's `overwrite_a=True` ↔ `Tensor`/`TensorMut`
  (consumed), `False` ↔ `&TensorAny`/`TensorView` (read-only).

## Schur family (`sqrtm` / `logm` / `fractional_matrix_power` / `funm`) — DECIDED 2026-11-28 (D1–D26), B1 `?TRSYL` driver, B2–B6 IMPLEMENTED AND COMMITTED 2026-11-28 (`75448be..004233f`; D16 corrected: RowMajor checks `lda>=m`, `ldb>=n`, `ldc>=n` → `-7/-9/-11`; D27 `C` written back for `info >= 0`; D28 make_case padded variants carry different logical matrices — per-case logical references; TRSYL tests need triangular operands + pre-call `C` snapshot). Gate green: OpenBLAS lapack/lapacke, MKL, AOCL (129 each), zero-size, BLIS/KML/ilp64 check, clippy/fmt/doc/validators.

Record: `2026-11-28-blas-matrix-functions/schur-family/DECISIONS.md`
(D1–D26), `PLAN.md` (six batches). Owner's calls: **(B) the
`#[non_exhaustive]` `MatrixFunctionResult<Real, Complex>` enum for a real
input** (plain tensor for a complex input; `into_complex()` /
`into_real()` convenience; one variant per batch); **`funm` in this round**
(four entries; `signm` deferred); errors where no value exists (`logm`
singular → `InvalidValue`, no SciPy `1e-20` fudge), the value where one
exists (`sqrtm` singular → `inf` as SciPy); silent accuracy channel
("re-check `logm` once `expm` exists"); `rsf2csf` internal, raw in-order
buffers only (owner: "be careful on matrix/tensor stride"). Kernels in a
new `rstsr-blas-traits/src/matfun/` + tensor plumbing in
`rstsr-linalg-traits`; `TRSYL` driver/builder with the `GETRF`
`run_with_info` / `run` pair (`info > 0` valid); no `?LANV2` (closed form
`a ± sqrt(-bc) i`); triangular-input shortcuts; exact 1-norm instead of
SciPy's estimator; fingerprints 4 (f64) + 2 (c64), the complex-branch 1024
case self-validated; portability of the six values to be **measured on the
kernels** across the four libraries before fixing tolerances.

- Bindings: `[sdcz]trsyl_` everywhere; `[sd]lanv2_` **only** in the MKL and
  AOCL ffi crates (netlib `lapack.h` is generated from LAPACKE wrappers, no
  `dlanv2`); exported by OpenBLAS 0.3.32 / MKL / AOCL libflame.
- Probes: `?TRSYL` residual `1.4–1.7e-13` on 4 libs but its result is not
  build-portable (fed by build-dependent Schur forms); `?LANV2` identical
  on 4 libs. SciPy dtype rule: negative real eigenvalue → complex for all
  three; 2x2 blocks alone → complex **only for `fractional_matrix_power`**
  (via `rsf2csf`); batch promotes as a whole. `logm((0,0))` raises in SciPy
  (its own argmax bug). Candidate fingerprints: f64 `b-f64` (SPD, real
  branch) `sqrtm -4.459635448230355`, `logm -3.1371817220735885`; docstring
  2x2 `sqrtm -0.659624506145561`, `logm -1.217333263132545`; c64 `a-c64`
  `sqrtm 56.186398698750224 - 310.4350579856976i`, `logm 80.04527596449307
  - 213.45771536075338i`.
- ctypes gotcha: declare `argtypes` (scalars as `POINTER(c_int)` / `c_void_p`
  for `select`), or the Fortran ABI is mis-called (SIGSEGV).
- `funm` facts: the callable sees **complex** scalars for a real input
  (`rsf2csf` always, then `_maybe_real` with tol `eps·1e6` for f64); the
  Parlett recurrence gives a silently **wrong** value on defective matrices
  (`funm([[1,1],[0,1]], exp)` → `e·I`); value agrees with `expm` to `6e-15`.
  `fractional_matrix_power`'s `funm` fallback (singular, `t > 0`) exists
  from day one.
- Driver test env etc. as for schur. `?TRSYL` Fortran ld checks: `lda < m`
  → `-7`, `ldb < n` → `-9`, `ldc < m` → `-11` (LAPACKE RowMajor also
  `ldc < n` → `-12`); no workspace, no query.

## B2–B6 delivery (2026-11-28, commits `cc51827` B2, `1febd1f` B3, `00a8d0f` B4, `ad3752c`/`f3a43ee`/`326fc24`/`c695dee` B5, `83cd2fe` D20, `004233f` B6)

- B2 kernels in `rstsr-blas-traits/src/matfun/` (rsf2csf, sqrtm recursion
  + triu, gauss_legendre, inv_ssq, logm, fracpow, funm/parlett,
  triangular helpers); B3 types (`MatrixFunctionResult`), B4 the four
  device entries + the third trait-table row set; B5 conformance
  `blas_tests_impl/linalg_func/func_{f64,c64}/{sqrtm,logm,fractional_matrix_power,funm}.rs`
  symlinked x5, validators `# ### sqrtm/logm/fractional_matrix_power/funm`
  in `func_validation_{f64,c64}.py` (all assert, pass).
- Five kernel bugs the first end-to-end run caught: the stack split used
  the wrong axis order after the device-order conversion; the GEES
  factors came back row-major (the shortcut scan and the back-transform
  read them transposed); the recursion wrote the Sylvester block into the
  lower quadrant (clobbered the diagonal); logm's quadrature had
  unmapped Gauss-Legendre nodes AND `I + beta R` scaled only the diagonal;
  the Pade continued fraction added I to EVERY entry instead of the
  diagonal (the whole fmp path was garbage until this).
- Shortcut rules (settled): the strict/quasi triangular shortcut applies
  only to sqrtm and logm (the kernels evaluate the form directly); funm
  and fractional_matrix_power always take GEES (the Parlett recurrence
  needs the similarity).
- funm gotchas: exp of a rotation is REAL (a real-coefficient function of
  a conjugate pair is real - the promotion cells must use genuinely
  complex-valued functions); the funm real-collapse must keep the layout
  of the kernel result (a col-major wrap of a C-order matmul output
  transposes); the fmp integer dispatch rebuilds the complex slot through
  the identity `From` cast.
- The CI-exact lint gate (`cargo clippy --all-targets --all-features -- -D
  warnings`) caught the shared test files: the fingerprint helper's
  argument needed a type alias (type_complexity) and two fixture literals
  trimmed (excessive_precision) — run the EXACT CI command, the default-
  feature clippy hides these (`46c54fd`).
- Portability (D20): MKL fp green on all four entries both dtypes; AOCL
  green except the c64 fmp 1024 identity cell - AOCL's GEES returns an
  ordering under which the Schur-Pade chain loses conditioning
  (scipy-verified bit-identical on our T; the fix is algorithm-level:
  block reordering before the Pade stage). Recorded in the test cell.
- Reference envs: OpenBLAS system (LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu),
  lapacke /tmp/rstsr-lapacke-conda, MKL 2026.1 (MKLROOT + GNU threading),
  AOCL 5.3.0 MT (AOCL_ROOT + lib_LP64), validator python
  ~/miniconda3/envs/torch/bin/python. Full suites must run with
  --test-threads=1.

2026-11-29: review fixes committed through `c65e199` (bounds fold, BlasFloat
absorb, `into_scalar_keep_real` free fn, redundant `BlasDriverBaseAPI`
dropped — it is the first supertrait of `LapackDriverAPI`). `expm` grill R1
written to `expm-family/GRILL-R1-QUESTIONS.md` (init record
`GRILL-INIT-PROMPT.md`); awaiting the owner's answers; no rstsr edit for expm.

2026-11-29 later: `expm` grill R1 answered "all recommended"; DECISIONS.md
D1–D17 + PLAN.md E2–E6 written in `expm-family/`. **NOT implemented — the
owner said "write the plan, not implement now".** Start = E2 kernel
`rstsr-blas-traits/src/matfun/expm.rs` when the owner gives the word.

2026-11-29 (later): `expm` IMPLEMENTED through E2–E6 on `261128/blas-matrix-functions`
(`a597b1e` kernel, `d2a54ca` plumbing, `7447edd` entries x5 symlinks,
`a5ae1f0` tests+validators, `e49b555` docs, `ae187d6` fmt fixup; not
pushed). Verification: OpenBLAS lapack/lapacke, MKL, AOCL all 350/350;
BLIS/KML/ilp64 check; workspace clippy `-D warnings` + fmt + doc green;
both validators assert-clean. Portability: the 1024 relative fingerprints
hold on all four libraries with NO per-library tolerance (same (m, s)).
Deviations from the plan worth remembering: (1) D14 kernel unit tests are
device-free only (no dev-deps in rstsr-blas-traits) — the degree arms and
pade_uv are validated through the E5 device cells; (2) the constant lifts
use `T: num::FromPrimitive` (`from_f64`), not `From<T::Real>`; (3) the
complex refresh division is Smith's algorithm (`sinch_div`), not num's
naive `/`. Gotchas hit: `T::Real::zero()` needs `Zero` imported (assoc-type
bound does not resolve unqualified); `.f()`-creation of row-major data is
the transpose, so a layout-parity fixture must feed the transposed memory
order; the workspace `cargo fmt --check` reflows what a `-p` fmt pass
missed (run the workspace one before committing).

## Trig / hyperbolic family (task 4) — IMPLEMENTED AND COMMITTED 2026-11-29 (`06800ee..1d43bf0`, TR2–TR5 + fmt)

- Owner: "tier 1 is okay, all wanted", "implement directly" — no grill;
  decisions T1–T9 written as a record in `trig-family/DECISIONS.md`.
- Composition over `expm_kernel` only, never funm/Schur: real input
  `cosm` = `Re expm(iA)`, `sinm` = `Im expm(iA)` (one complex kernel call,
  re/im extracted); complex input adds `expm(-iA)` and the half sums;
  `tanm`/`tanhm` = GESV(cos, sin). One shared parameterized stack walk
  (`ref_impl_matfun_trig_stack_f`) replaces six copies of the expm
  plumbing.
- The `Complex<T> -> T` collapse goes through `into_scalar_keep_real`
  (reads `re` for real dtypes, identity for complex); `sinm` real reads
  `im` via the reflexive `T: From<T::Real>` (holds for all four dtypes:
  num gives `Complex<U>: From<U>`).
- **tanm/tanhm 1024 cells do NOT exist**: `tan(A)` at the manifest norm is
  pole-ill-conditioned — scipy warns rcond ~ 1e-19 and a 1e-15 input
  perturbation moves the fingerprint by ~100% (measured 0.94 for tanm,
  0.32 for tanhm). cosm/sinm/coshm/sinhm 1024 fingerprints are portable
  and pass on all four libraries at the same tolerance.
- No singular-tanm error cell: cos(pi/2) = 6.1e-17, an exactly-singular
  cosine is unreachable; scipy's own solve succeeds with a huge value.
- Gotcha: `asarray((vec, [2,2]))` with 5 entries silently takes the first
  4 (no size check) — a 5-entry diagonal fixture masked `[1,1]` and the
  closed-form cell caught it.
- Result dtype is always the input dtype (`Tensor<T>` out, no enum), which
  is exactly SciPy 1.18.1's behaviour: `_maybe_real(A, B)` keys on
  `isrealobj(A)` and never collapses a complex input; for a real input the
  six are already real. (An earlier "divergence" claim was wrong and is
  corrected in the entries, cheat sheet, T5 and the c64 test headers.)
- **Gotcha (review find, fixed): `TensorView::raw()` is the whole parent
  storage, not offset-adjusted** (`as_ptr()` adds `layout().offset()`
  itself); `stack_slice_at` builds batch slice `i >= 1` at a nonzero
  offset, and size-1 layouts are trivially `f_prefer()`/`f_contig()`. A
  slice helper that hands `raw()` to a buffer kernel after only an
  `f_prefer()` check reads slice 0 for every `1 x 1` slice of a batch
  (n >= 2 slices are neither F- nor C-preferred and get copied by
  `to_contig_f`). Guard with `f_contig() && offset == 0`
  (`matfun_slice_is_tight_at_origin`). Batch test cells must check every
  slice, not just slice 0.
- Gotcha: in c64 test files, `asarray((vec![4.0, ...], ...))` builds an
  **f64** tensor (dtype comes from the Vec) — the c64 `batch_and_layout`
  cells silently tested f64 until the review; write `c64::new(re, im)`.

## PR — 2026-11-29 (evening)

On the owner's word the branch was pushed to `ajz34` and opened as
**RESTGroup/rstsr#177** (one PR for all 48 commits `5463541..67b70eb`, no
auto-merge, CI tracked). The owner chose one PR over a stack (the review
fix-ups are interleaved across the commit ranges); `signm`, `expm_frechet`,
`expm_cond` and the sorted `schur` are therefore follow-up branches (start
from `main` after #177 merges). The owner wants PR bodies terse: Changes
bullets one line each, nuance only under Details. PR footer format (as
#176; not written in the skill): `PR summarized by` / `- Agent: DeepSeek
Harness` / `- Model: glm-5.4`.

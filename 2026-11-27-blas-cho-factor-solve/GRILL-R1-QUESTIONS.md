# Grill R1 — `cho_factor` and `cho_solve` on the BLAS devices

rstsr `1c9ae54` (`main`), rstsr-ffi `83efe50`; clean trees; **no rstsr file
edited**. Facts verified 2026-11-27 (Asia/Shanghai) against the SciPy 1.18.1
source and runtime, the LAPACK 3.12.x source, the rstsr tree and the four
local LAPACK libraries called through ctypes.
Recommended answers are marked ➡️; "yes" accepts the recommendation.

---

## Factual baseline (agent-authored)

### 0. What the QR, eig, lstsq, LU and LDL sessions settle for this campaign

Read in full: `2026-11-24-blas-qr/`, `2026-11-24-blas-eig/`,
`2026-11-25-blas-lstsq/`, `2026-11-26-blas-lu/`,
`2026-11-26-blas-schur-ldl/` (init prompts, every round, answers, decisions,
plans, outcome READMEs). Carried over without re-asking:

- **Layers**: driver tier (`rstsr-blas-traits/src/lapack_*`, `blas3` + shared
  `driver_impl/{lapack,lapacke,cblas}`), composition `ref_impl_*` in
  `ref_impl_blas.rs`, entry `blas_impl/<fn>.rs` symlinked as
  `linalg_auto_impl/<fn>.rs` into the five device crates, tests in
  `blas_tests_impl/{driver_impl,linalg_func}` symlinked the same way.
- **Signature style**: SciPy-shaped; result struct with tuple `From`/`Into`
  (`LuFactorResult`); runtime options are tuple elements; the triangle
  selector is `FlagUpLo` (`cholesky((a, Upper))`, `solve_symmetric`, `ldl`).
- **Stacking**: n-dim via `StackLayout` / `solve_plan` / `solve_stack_f`,
  matrix axes last under `RowMajor` and first under `ColMajor`; outputs keep
  the batch shape; the batch dims of a factor and of `b` broadcast.
- **Input policy**: an in-order owned / `TensorMut` input is consumed (for a
  factorization whose packed buffer is the result — `lu_factor`,
  `cholesky` — it is returned in place; an off-order mutable one is factored
  in a work buffer and written back); an immutable input is copied; a solve
  writes into an owned / mutable `b` when its batch needs no broadcast; no
  `overwrite_*` / `check_finite` flags, no NaN pre-check.
- **Solves are compositions over `TRSM`, not LAPACK drivers** (the LU
  decision: no `?GETRS`); the factor is only read, `b` in place.
- **Tests**: Python validators generate the fingerprints (2–5 large 2-D
  cases per function and dtype, one full-size call each); overload /
  parameter / layout tests on 3–6 size matrices; OpenBLAS under `lapack` and
  `lapacke`, MKL / AOCL subsets, BLIS / KML `cargo check`.
- **Owner decisions on record**: thunks follow LAPACKE literally; a failed
  call skips the write-back (except `info > 0` valid results); separate
  commits, each building on its own; no decision ids in rstsr code;
  one-sentence docstring titles; skill edits only on a contradiction.
- **Scope precedent**: `lstsq`, `lu`, `ldl` are BLAS-only (no faer entry, no
  cheat-sheet row, a "DeviceFaer backend notes" bullet).

### 1. What exists today

- **No `cho_factor` / `cho_solve` anywhere** (source, tests, docs); the
  `2026-11-25-blas-linalg-gap` survey lists both as absent. NumPy and the
  array API have neither; SciPy is the only reference.
- `rt::linalg::cholesky` (faer + BLAS): `cholesky(&a)` → cleaned factor, the
  default triangle follows the device order (`RowMajor => Lower`,
  `ColMajor => Upper`), `cholesky((&a, Upper))`; on BLAS it is `POTRF` +
  `tril` / `triu` (`ref_impl_cholesky_f`). Its c64 / f64 fingerprints use the
  manifest `b` (SPD at 1024, both dtypes).
- `rt::linalg::solve_triangular` (faer + BLAS): one `TRSM` with `uplo`
  (no `transa` at the entry tier).
- `lu_factor` / `lu_solve` (BLAS, #173): the nearest templates —
  `blas_impl_lu_factor.rs` (stack walk, in-place rule, pivot output),
  `blas_impl_lu_solve.rs` (argument tables: factor read-only × `b`
  read-only → fresh / consumed → `TrB`; the nested SciPy form
  `((lu, piv), b)` and the result struct as generic delegations),
  `ref_impl_lu_solve_f` + `lu_solve_in_place` (per slice: contiguous `y`,
  `TRSM` steps each followed by `clone_to_mut`).
- Driver tier: `POTRF_` (`POTRFDriverAPI`, both thunk trees; `info > 0` →
  the generic `"Lapack POTRF (info = i)"` message, `n == 0` synthesized) and
  `TRSM_` (`TRSMDriverAPI` via `cblas_*trsm`; `uplo`, `transa`, `diag`,
  `side`, `alpha`; empty `b` synthesized; RowMajor through the builder's
  own flip). Nothing to add.

### 2. Reference semantics (SciPy 1.18.1, source read and probed)

| aspect | behaviour |
|--|--|
| `cho_factor(a, lower=False, overwrite_a=False, check_finite=True)` | `→ (c, lower)`; `c` `(..., N, N)`, the factor in the selected triangle; batched (`@_apply_over_batch`) |
| `c`, default path | the output is a zeroed buffer into which **only the selected triangle is copied**, then `?POTRF`: `c == cholesky(a, lower)` exactly (other triangle zero) — probed f64 / c128, lower / upper |
| `c`, `overwrite_a=True` | the input buffer itself, other triangle = the input's values (not zeroed; "random data" in the docstring = whatever the input held) |
| `lower` in the result | SciPy `bool`, broadcast to the batch shape for a stack (all equal) |
| `cho_solve((c, lower), b, overwrite_b=False, check_finite=True)` | `?POTRS(c, b, lower)`; `b` `(..., N)` / `(..., N, K)`; batch dims broadcast; only the `lower` triangle of `c` is read (garbage elsewhere is fine — probed) |
| `c` not from `cho_factor` | any triangular matrix + flag works (`cho_solve((cholesky(a), True), b)` — probed) |
| non-PD | `LinAlgError("Internal potrf return info = [i] ...")` |
| non-square / 1-D `a` | `ValueError` |
| `b` size 0 | empty solution, no driver call |
| integer input | promoted to float64; f32 stays f32 |
| `overwrite_b=True` | solved in place |

### 3. LAPACK / composition facts

- `?POTRS` = two `?TRSM` (`SRC/dpotrs.f`, `zpotrs.f`): `Upper` →
  `TRSM(Upper, Trans|ConjTrans, NonUnit)` then `TRSM(Upper, NoTrans)`;
  `Lower` → `TRSM(Lower, NoTrans)` then `TRSM(Lower, Trans|ConjTrans)`. Same
  arithmetic, `2 N² K` flops, `N²` traffic; nothing else to gain from a
  `?POTRS` translation.
- Probed (SciPy's BLAS, one library): two `trsm` calls = `cho_solve`
  **bit-identical** (`max|diff| = 0`, f64 and c128, lower and upper).
- `?TRSM` reads one triangle of `A` (`diag` is `NonUnit` here), so the
  factor buffer serves both steps as it is — cleaned or not.
- `ConjTrans` on a real `TRSM` is accepted by OpenBLAS / MKL cblas as
  `Trans` (`interface/trsm.c`: `CblasConjTrans → 1` for the real builds);
  `lu_solve` already passes `FlagTrans::C` generically.
- Portability across builds (ctypes, one library per process; SciPy 1.18.1
  as reference; manifest `b` 1024 SPD, rhs from manifest `a`):

  | quantity | system OpenBLAS 0.3.32 | conda OpenBLAS 0.3.34 | MKL 2026.1 | AOCL 5.3.0 |
  |--|--|--|--|--|
  | `L` (`lower`) | `4.3e-14` | `1.2e-13` | `1.3e-13` | `1.0e-13` |
  | `U` (`upper`) | `2.1e-14` | `3.6e-15` | `7.8e-14` | `5.3e-14` |
  | `x`, `K = 1` (two TRSM) | `5.7e-14` | `7.5e-14` | `2.2e-13` | `7.8e-14` |
  | `x`, `K = 3` (two TRSM) | `1.0e-13` | `8.5e-14` | `4.4e-13` | `1.2e-13` |

  Fingerprint values: `fp(L) = 43.219044786`, `fp(U) = -25.925655125`
  (the existing `cholesky` constants), `fp(x, K=1) = 19.901254112`,
  `fp(x, K=3) = -27.244637229`. The `1e-8` house tolerance has margin.

### 4. Policy that applies

- Skills `lapacke-translation` (§2 input policy, §2a zero size, §3b error
  mapping) and `test-device`.
- **Gap notice**: the skill has no row for a *composed* solve (two `TRSM` on
  one factor); the LU session established the pattern without adding one,
  and `potrf` is listed under "no workspace" while `trsm` (BLAS) has no row.
- **Pre-existing**: `POTRF_` maps `info > 0` to the generic message
  `"Lapack POTRF (info = i)"` although skill §3b asks for a semantic message
  ("not positive definite"); `cholesky` shows the same today.

---

## Round 1 — the frontier

❓ **Q1 - Scope: the five BLAS devices, SciPy semantics, two entries**:
`rt::linalg::cho_factor` and `rt::linalg::cho_solve` through the shared
trees (task directory `2026-11-27-blas-cho-factor-solve`). No faer entry
(the `lstsq` / `lu` / `ldl` precedent; faer's `llt` makes a faer pair a
small follow-up). Out of scope: banded forms, `check_finite` /
`overwrite_*` flags (ownership is the signal), `trans` forms for
`cho_solve` (SciPy has none; `Aᵀ x = b` of a Hermitian `A` is another
matrix), a `?POTRS` translation, any driver-tier / FFI change.

➡️ Yes.

---

❓ **Q2 - `cho_factor` forms and result**: `cho_factor(&a)` and
`cho_factor((&a, Lower))` / `cho_factor((&a, Upper))`, each with the four
input kinds (`&TensorAny`, `TensorView`, `Tensor`, `TensorMut`). Result:

```rust
pub struct ChoFactorResult<C> { pub c: C, pub uplo: FlagUpLo }   // ↔ (C, FlagUpLo) both ways
```

- `c` is `(..., N, N)`, the factor in the `uplo` triangle; `uplo` is the
  flag the call used (SciPy's `lower`).
- Static dims typed by `a` (`Tensor<T, B, D>` for the read-only kinds; `Tr`
  for a consumed input — the `lu_factor` rule, the factor is the input
  buffer).
- Default triangle = **the device order** (the `cholesky` rule:
  `RowMajor => Lower`, `ColMajor => Upper`), so on one device
  `cho_factor(&a).c` and `cholesky(&a)` hold the same triangle; the flag
  in the result tells `cho_solve` which one.

Alternative (rejected): SciPy's default `Upper` on both orders (the `ldl`
precedent) — `cho_factor` is "`cholesky` without the cleaning", and the two
siblings disagreeing on a row-major device is a trap the flag does not
need. The flag type alternative is a plain `bool` (SciPy-literal); `FlagUpLo`
is the house triangle selector (`ldl` R1 Q2) and reads at the call site.

➡️ Yes.

---

❓ **Q3 - The other triangle of the result** (the one behavioural
difference from `cholesky`): mirror SciPy's `clean` rule through the
ownership model — **cleaned exactly for an immutable input**:

| input | buffer | other triangle of `c` |
|--|--|--|
| `&TensorAny` / `TensorView` | copied | **zero** (`c == cholesky(a, uplo)`; SciPy's default path) |
| `Tensor` / `TensorMut`, in the device order | factored in place | **left as it is** = the input's values (SciPy `overwrite_a=True`; the O(n²) clean is the work `cho_factor` saves) |
| `TensorMut`, off-order | work buffer, written back | the input's values (copied), not cleaned |

Implementation: the immutable path is the standard `overwritable_convert`
copy followed by `tril` / `triu` on each slice (the `ref_impl_cholesky_f`
call); the consumed paths skip that call.

Alternative (rejected): never clean — one rule for every kind, but then
`cho_factor(&a)` differs from `cholesky(&a)` in the other triangle and from
SciPy's default output; the saving is `n²/2` writes against `n³/3` flops.

➡️ Yes.

---

❓ **Q4 - `cho_solve` forms** (`c` is only read; `b` is the `lu_solve`
operand):

| form | meaning |
|--|--|
| `cho_solve((c, uplo, b))` | core flat form, SciPy `cho_solve((c, lower), b)` |
| `cho_solve(((c, uplo), b))` | the nested SciPy form (generic delegation) |
| `cho_solve((&factors, b))` / `cho_solve((factors, b))` | the `ChoFactorResult` as it is |
| `cho_solve(((&l, Lower), &b))` | any triangular matrix + flag, e.g. a `cholesky` result |

- `c`: `&TensorAny`, `TensorView`, `Tensor` with a read-only `b`; any of the
  four kinds with a consumed `b` (the LU tables: 6 + 8 core rows).
- `b` read-only → fresh `Tensor<T, B, IxD>`; `b` consumed (`TensorMut`,
  `Tensor`) → `TrB`, solved in place (the `lu_solve` / `solve_triangular`
  rule; dynamic rank — the broadcast may change it).
- `b` is `(batch_b, N, K)` or the vector form `(batch_b, N)`; batch dims of
  `c` and `b` broadcast (`SolvePlan`); `c` must be square `(N, N)`.
- No `FlagTrans` (SciPy has no `trans`).

➡️ Yes. `ChoSolveAPI`, `cho_solve[_f]`; the flat form is the core only
because the nested one delegates with one generic `impl`.

---

❓ **Q5 - Composition: two `TRSM` calls per slice, no `?POTRS`**:
`ref_impl_cho_solve_f(c: TensorView<Ix2>, uplo: FlagUpLo, b:
TensorReference<Ix2>) -> Result<TensorMutable<Ix2>>` in `ref_impl_blas.rs`
(`#region cholesky_factor`), the `ref_impl_lu_solve_f` shape:

- `b` through `overwritable_convert_with_order(b, device order)` once
  (`N == 0 || K == 0` → return it, no driver call);
- `Lower`: `TRSM(c, Lower, NoTrans, NonUnit)` then `TRSM(c, Lower, ConjTrans,
  NonUnit)`; `Upper`: `TRSM(c, Upper, ConjTrans)` then `TRSM(c, Upper,
  NoTrans)` — `?POTRS` exactly; the factor buffer is used as it is (one
  triangle read); each step `clone_to_mut`-ed into `y` before the next
  (the `lu_solve_in_place` pattern), under `with_blas_num_threads`;
- the one-step helper (`TRSM` + `clone_to_mut`) is **extracted from
  `lu_solve_in_place`** into a shared private `trsm_in_place(tri, uplo,
  transa, diag, y)` called twice by `lu_solve` and twice by `cho_solve`
  (a small refactor of `#region lu`; no behaviour change).
- Entry `blas_impl_cho_solve_f(c: TensorView<IxD>, uplo, b)`:
  `solve_plan(c.shape(), b.shape(), order, "cho_solve")` +
  `solve_stack_f(c, b, &plan, order, |c_slice, b_slice| …)`.

No new trait, no thunk, no driver test; the driver tier is untouched.

➡️ Yes.

---

❓ **Q6 - Contract**:

- `cho_factor`: `ndim < 2` or a non-square slice → `InvalidLayout`; a slice
  that is not positive definite → the `POTRF` error (`"Lapack POTRF (info =
  i)"`, what `cholesky` raises today); `info < 0` → internal-bug message;
  `-1010` / `-1011` → `MemoryError`. Zero-size: `N == 0` → no driver call,
  `(…, 0, 0)` zeros (an empty batch likewise); the flag is returned.
- `cho_solve`: non-square `c` / `ndim < 2` / `b` breaking the shape or
  batch rules → `InvalidLayout`; devices differ → `DeviceMismatch`; an
  off-order mutable `b` is solved in a work buffer written back; `N == 0`
  or `K == 0` → empty solution without a driver call. No NaN pre-check
  (policy). Only the `uplo` triangle of `c` is read.
- Errors are per stack: the first failing slice aborts the call (as every
  stacked entry).

➡️ Yes.

---

❓ **Q7 - Tests and docs**:

- Linalg `linalg_func/func_f64/{cho_factor,cho_solve}.rs` and
  `func_c64/{cho_factor,cho_solve}.rs` (symlink ×5 each) + validator
  sections `# ### cho_factor`, `# ### cho_solve` in both scripts
  (`scipy.linalg.cho_factor` / `cho_solve`, `check_finite=False`); literals
  pasted into Rust at `1e-8`. Fingerprints, one full-size call each:
  - f64 `cho_factor`: lower (default on a row-major device) and upper of
    the manifest `b` 1024 — `43.219044786`, `-25.925655125`;
  - f64 `cho_solve`: `A = b`, rhs `a` for `K = 1` (`19.901254112`) and
    `K = 3` (`-27.244637229`), plus one solve from the upper factor;
  - c64: lower / upper factor and `K = 1` solve on the c64 manifests
    (Hermitian PD `b`), the c64 suite's fingerprint convention.
- Self-validation at n ≤ 6: `L Lᴴ ≈ A` / `Uᴴ U ≈ A`; the other triangle zero
  (immutable) / the input's values (consumed, both orders, padded buffer
  with NaN padding intact); the flag equals the request; `A x ≈ b`
  (vector and matrix `b`), agreement with `solve_general` and
  `solve_symmetric`; a solve from a `cholesky` result + manual flag;
  garbage in the other triangle changes nothing; batch parity against
  per-slice 2-D calls (both device orders × both storage orders), `c` vs
  `b` broadcast; layouts (f / c / strided / padded); in-place `b` (same
  buffer, off-order write-back); the overload tables on 4×4 blocks;
  zero-size (`(0, 0)`, `K = 0`, empty batch); errors (1-D `a`, non-square,
  non-PD, bad `b`, device mismatch); the SciPy docstring example
  (`A = [[9, 3, 1, 5], …]` upper → `c` and `x` for `b = 1`).
- No driver-tier test (no driver change).
- Docs: rustdoc on `ChoFactorResult`; `//!` module docs on
  `blas_impl/{cho_factor,cho_solve}.rs` in the LU wording (title one
  sentence); one "DeviceFaer backend notes" bullet in
  `cheatsheet_linalg.md` (BLAS-only, no table row: the page's test is
  faer-backed); a note in `array_api_standard_extension.md` that the pair is
  beyond the array API and NumPy. No new page.
- Runs: OpenBLAS `lapack` + `lapacke` (full `tests_linalg_func`, the cho
  subsets timed with `--report-time`), MKL and AOCL cho subsets, BLIS / KML
  `cargo check`, clippy `-D warnings` on the touched crates, `cargo doc`,
  `cargo test -p rstsr --features linalg --test cheatsheet_linalg`.

➡️ Yes.

---

❓ **Q8 - Gap notices (recorded here; nothing edited)**:

- Skill `lapacke-translation`: no row for `trsm` (BLAS, no workspace) and no
  rule for a composed factor-reuse solve (two `TRSM` on one factor — the LU
  and now the Cholesky pattern). Proposed wording kept in `DECISIONS.md`,
  ready to paste (the QR / LDL precedent: edit the skill only on your word).
- `POTRF_` maps `info > 0` to the generic `"Lapack POTRF (info = i)"`
  rather than the semantic message skill §3b asks for; `cho_factor`
  inherits it from `cholesky`. Left as it is (pre-existing, outside this
  campaign). Say "fix" and the builder gains a one-line semantic message
  (`"the leading minor of order i is not positive definite"`), which also
  changes `cholesky`'s error text.

➡️ Yes — record only; `POTRF` message unchanged.

---

❓ **Q9 - Delivery**: rstsr branch `261127/blas-cho-factor-solve` off
`main` `1c9ae54` (nothing unmerged underneath this time). Four commits,
each building and passing on its own: types / traits / composition (incl.
the `trsm_in_place` extraction) → entries + five device symlinks and
`mod.rs` lines → tests + validators → docs. One PR. No auto-commit: I
commit only on your word, as in the LU / LDL sessions. PR only on
instruction; no push to `origin`. Close-out: `DECISIONS.md`, `PLAN.md`,
`README.md` here and a memory file.

➡️ Yes.

---

❓ **Q10 - Close the grill**: with Q1–Q9 accepted the frontier is empty —
`cho_factor` / `cho_solve` have no decision that waits on another one.
Next: `DECISIONS.md` here, then `PLAN.md`, then implementation.

➡️ Yes — confirm we have a shared understanding and I may start.

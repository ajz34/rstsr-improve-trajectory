# Grill R1 — `ldl` on the BLAS devices (re-proposed: `schur` deferred)

rstsr `261126/blas-lu` @ `287e78e` (7 commits over `main` `68f4891`), rstsr-ffi
`83efe50`; clean trees; **no rstsr file edited**. Facts verified 2026-11-26
(Asia/Shanghai) against the SciPy 1.18.1 source and runtime, the LAPACK 3.12.x
and LAPACKE sources, the local faer 0.24.4 checkout, the rstsr / rstsr-ffi
trees, and the four local LAPACK libraries called through ctypes.
Recommended answers are marked ➡️; "yes" accepts the recommendation.

## Amendment before any answer (agent transcription; given on screen 2026-11-26)

- "Sorry that I find schur can be difficult. We at now defer schur. Only ldl
  at this time."
- "Note your finding on schur is good and should still leave in, so backup the
  R1 questions (which contains useful schur implementation suggestions). But
  re-propose R1 with only ldl to be implemented."

The first version of this round (both entries, 12 questions) is kept byte for
byte as `BACKUP-GRILL-R1-QUESTIONS-schur-ldl.md`. Nothing of its Schur half
is decided; it is the starting point when `schur` is picked up again. This
round re-proposes the `ldl` questions (Q6–Q10 of the backup, same substance)
under their own numbering, plus scope, delivery and skill gaps without the
Schur parts. One wording of the backup is corrected in Q4: the builder method
that hands out a valid `info > 0` follows `GETRF_::run_with_info`, not `GEEV`
(whose `internal_run` maps every nonzero `info` to an error).

---

## Factual baseline (agent-authored)

### 0. What the QR, eig, lstsq and LU sessions settle for this campaign

Read in full: `2026-11-24-blas-qr/`, `2026-11-24-blas-eig/`,
`2026-11-25-blas-lstsq/`, `2026-11-26-blas-lu/`. Carried over without re-asking:

- **Layers**: driver tier (`rstsr-blas-traits/src/lapack_*` + shared
  `driver_impl/{lapack,lapacke}`), composition `ref_impl_*` in
  `ref_impl_blas.rs`, entry `blas_impl/<fn>.rs` symlinked as
  `linalg_auto_impl/<fn>.rs` into the five device crates, tests in
  `blas_tests_impl/{driver_impl,linalg_func}` symlinked the same way.
- **Signature style**: SciPy-shaped; a result struct with tuple `From`/`Into`;
  runtime options are tuple elements.
- **Stacking**: n-dim via `StackLayout`, matrix axes last under `RowMajor` and
  first under `ColMajor`; outputs keep the batch shape.
- **Input policy**: an in-order owned / `TensorMut` input is consumed and
  destroyed; an immutable or off-order one is only read; no `overwrite_*` /
  `check_finite` flags, no NaN pre-check.
- **Tests**: Python validators generate the fingerprints (2–5 large 2-D cases
  per function and dtype, one full-size call each); overload / parameter /
  layout tests on 3–5 size matrices; driver layout matrix at n ∈ {1, 2, 3, 5,
  6}; OpenBLAS under `lapack` and `lapacke`, MKL / AOCL subsets, BLIS / KML
  `cargo check`.
- **Owner decisions on record**: thunks follow LAPACKE literally; plain
  `rows * ld` spans; a failed call skips the write-back, except that a routine
  whose `info > 0` is a valid result writes back for `info >= 0` (LU);
  separate commits, each building on its own; no decision ids in rstsr code;
  one-sentence docstring titles; skill edits only on a contradiction.
- **Scope and shape precedents**: `lstsq` and `lu` are BLAS-only (no faer
  entry, no cheat-sheet row, a "DeviceFaer backend notes" bullet); a result
  struct with type-preserving tuple conversions (`LuResult`); plain `bool`
  options where no type is needed (`permute_l`, the `hermi` of
  `solve_symmetric`); static dims typed by `a` when no broadcast is involved.

### 1. What exists today

- **No `ldl` anywhere**: no entry, no builder, no driver trait, no doc
  mention; not on the faer device. NumPy and the array API have no `ldl`
  either, so SciPy is the only reference.
- faer 0.24.4 has `MatRef::ldlt` and `lblt`, but they are other
  factorizations: an unpivoted `L D Lᴴ` (errors on a zero pivot) and a block
  `L B Lᴴ` **without row permutation**. Neither is SciPy's `ldl` object, so a
  faer entry would be a custom composition.
- rstsr pieces to reuse:
  - `SYSV` (`lapack_solve/sysv.rs`, thunks `solve/sysv.rs`): `SYTRF` is its
    factorization half — same `uplo`, `ipiv` and `lwork` query; the complex
    form splits into a symmetric / Hermitian twin (`HERMI` column).
  - `GETRF_::run_with_info`: a builder method that hands out the factors
    together with LAPACK's raw `info` when `info > 0` is a valid result.
  - `LuResult` / `LuFactorResult`: result structs and their tuple
    conversions; the per-slice stack walk of `blas_impl/lu_factor.rs`.
  - `solve_symmetric`'s `(a, b, hermi, uplo)` argument table.

### 2. Reference semantics (SciPy 1.18.1, source read and probed)

`scipy.linalg.ldl(a, lower=True, hermitian=True)` → `lu, d, perm`, batched
`(..., N, N)`; `A = lu @ d @ luᴴ` and `lu[perm, :]` is unit lower (or upper)
triangular.

| aspect | behaviour |
|--|--|
| routine | complex and `hermitian` → `?HETRF` (`A = U D Uᴴ` or `L D Lᴴ`); otherwise `?SYTRF` (complex **symmetric**: `A = L D Lᵀ`) |
| `lower` | selects the triangle of `a` that is read **and** the outer factor (`lu` is lower for `True`) |
| `lu` | the possibly permuted unit triangular outer factor; the cross-diagonal entry of a 2x2 block is zero |
| `d` | the dense `(N, N)` block-diagonal matrix with 1x1 and 2x2 blocks (Hermitian, or symmetric for `hermitian=False`), input dtype |
| `perm` | int64, 0-based; `lu[perm]` is triangular |
| batching | one call per slice; `lower` / `hermitian` apply to every slice (probed: batch equals per-slice results) |
| `info > 0` | **not raised** (LAPACK: factorization completed, `D(i,i)` exactly zero). Probe: `ldl(zeros((3, 3)))` → `lu = I`, `d = 0`, `perm = [0, 1, 2]` |
| `info < 0` | `ValueError` |
| only one triangle | the other triangle of `a` is never referenced (probed with garbage there) |
| complex diagonal, `hermitian` | imaginary parts ignored; SciPy emits a `ComplexWarning` |
| empty `(0, 0)` | `(empty_like(a), empty_like(a), array([], int))` |
| other | integer input → float64; non-square → `ValueError`; `overwrite_a`, `check_finite` |

Docstring example (`A = [[2, -1, 3], [0, 2, 0], [0, 0, 1]]`, `lower=0`):
`lu = [[0, 0, 1], [0, 1, -0.5], [1, 1, 1.5]]`, `d = diag(-5, 1.5, 2)`,
`perm = [2, 1, 0]`.

SciPy builds `d` and the permuted `lu` itself, in three O(n²) Python helpers
(`_ldl_sanitize_ipiv`, `_ldl_get_d_and_l`, `_ldl_construct_tri_factor`); it
does not call `?SYCONV`.

### 3. LAPACK / LAPACKE facts

- **`?SYTRF` / `?HETRF(UPLO, N, A, LDA, IPIV, WORK, LWORK, INFO)`**: plain
  `lwork` query (`LQUERY` confirmed in the source; the header omits it), no
  `rwork`. Only the `UPLO` triangle of `A` is read and written.
- `IPIV(k) > 0`: rows / columns `k` and `IPIV(k)` interchanged, 1x1 block. A
  negative entry repeated on both rows of a 2x2 block carries the
  interchanged row as `-IPIV(k)`.
- `INFO > 0`: `D(i,i)` exactly zero, factorization completed.
- LAPACKE `dsytrf_work` / `zhetrf_work` RowMajor: `lda < n` (LAPACKE `-5`,
  Fortran `-4`), **triangle-only** `dsy_trans` / `zhe_trans` bridges — which
  the rstsr policy replaces by full-matrix bridges (skill §2b). LAPACKE writes
  back unconditionally.
- FFI: `[sdcz]sytrf_`, `[cz]hetrf_` and `LAPACKE_[sdcz]sytrf` /
  `[cz]hetrf` are bound in all six crates; the system OpenBLAS 0.3.32 exports
  the Fortran names. `checonv_` / `zheconv_` are not bound (not needed, §2).

### 4. Portability across LAPACK builds — direct fingerprints work

ctypes into the four local libraries, SciPy 1.18.1 (scipy-openblas 0.3.34,
ILP64) as the reference, manifest data `a-f64` / `a-c64` at 1024, each with
`lower` and `upper`:

| data | routine | `perm` vs SciPy | fingerprint delta `lu` | fingerprint delta `d` |
|--|--|--|--|--|
| `a + aᵀ` (f64) | `dsytrf` | identical ×4 | `≤ 2e-11` | `≤ 1.3e-10` |
| `a + aᴴ` (Hermitian c64) | `zhetrf` | identical ×4 | `≤ 3e-11` | `≤ 4.8e-10` |
| `a + aᵀ` (symmetric c64) | `zsytrf` | identical ×4 | `≤ 8.8e-11` | `≤ 4.3e-10` |

(×4 = system OpenBLAS 0.3.32, conda OpenBLAS 0.3.34, MKL 2026.1, AOCL 5.3.0;
each bound is the largest observed value, real or imaginary part, over both
triangles; fingerprint magnitudes 35 … 5300; reconstruction `lu d luᴴ`
within `1.2e-12`. MKL's digits move slightly between runs with the threading
layer, the bounds do not.)
So `lu`, `d` and `perm` can be fingerprinted directly against SciPy, at the
house tolerance `1e-8`.

### 5. Skill coverage (`lapacke-translation`)

- §3a has **no workspace rows** for `sytrf` / `hetrf`.
- The skill file carries an uncommitted edit in rstsr-agents (LU's "`info > 0`
  valid result" exception), which is the rule this campaign relies on.

### 6. Repository state relevant to delivery

- The LU branch is unmerged: `ldl` edits the same shared files
  (`traits_def.rs` tables, preludes, `LapackDriverAPI`, the validator
  scripts, the shared test `mod.rs` lists, and the five per-device
  `src/linalg_auto_impl/mod.rs` lists, which are real files).

---

## Round 1 — the frontier

❓ **Q1 - Scope: `ldl` on the five BLAS devices, SciPy semantics, nothing
else in this campaign**: `rt::linalg::ldl`, the Bunch–Kaufman factorization
with row permutation (`?SYTRF` for real and complex-symmetric, `?HETRF` for
Hermitian), in SciPy's `(lu, d, perm)` form, through the shared trees.

- No faer entry (faer's `ldlt` / `lblt` are unpivoted and of another shape). A
  "DeviceFaer backend notes" bullet, no cheat-sheet row — the `lstsq` / `lu`
  precedent.
- `schur` is deferred, not rejected; its findings wait in the backup.
- Out of scope: banded forms, a solve from an `ldl` result (SciPy has none;
  `solve_symmetric` covers the use case), an `ldl_factor`-style entry for the
  packed `?SYTRF` output (SciPy has none; it stays reachable through the
  `SYTRF_` builder), a compact `d`, an unpivoted `ldlt`.

➡️ Yes. Name anything excluded that you want in.

---

❓ **Q2 - Option encoding: `FlagUpLo` and a plain `bool`**: SciPy's `lower`
and `hermitian` do not change `Out`, so they are tuple elements — the
`solve_symmetric` `(a, b, hermi, uplo)` shape.

| form | meaning |
|--|--|
| `ldl(a)` | lower, Hermitian (SciPy's defaults) |
| `ldl((a, Lower))` / `ldl((a, Upper))` | the triangle of `a` that is read and the outer factor |
| `ldl((a, hermitian))` | plain `bool`; `false` means complex **symmetric** (`A = L D Lᵀ`, `?SYTRF`); no effect on real input |
| `ldl((a, hermitian, Lower))` | both |

Each with the four input kinds (`&TensorAny`, `TensorView`, `Tensor`,
`TensorMut`).

- `FlagUpLo`, not a `lower: bool`: it is the rstsr triangle selector
  (`cholesky((a, Lower))`, `eigh`, `solve_symmetric`) and reads at the call
  site.
- Default `Lower` under **both** device orders (SciPy parity). This differs
  from `cholesky` / `solve_symmetric`, whose default follows the device order
  (`RowMajor => Lower`, `ColMajor => Upper` in the `POTRF` / `SYSV`
  builders): there the flag only picks which copy of a symmetric triangle is
  read, while for `ldl` it selects the result (`L` or `U`).
  Alternative: follow the sibling entries and let the default follow the
  device order.

➡️ Yes, with the SciPy default.

---

❓ **Q3 - Result: SciPy's three outputs in `LdlResult`**:
`pub struct LdlResult<LU, D, Perm> { pub lu: LU, pub d: D, pub perm: Perm }`
with type-preserving `(LU, D, Perm)` conversions both ways; `LdlAPI`, `ldl`,
`ldl_f` in the three `duplicate_item` tables and the preludes.

- `lu` `(…, N, N)`: the possibly permuted unit lower (or upper) triangular
  outer factor — unit diagonal, the cross-diagonal entry of a 2x2 block zero.
- `d` `(…, N, N)`: the dense block-diagonal matrix with 1x1 and 2x2 blocks
  (Hermitian, or symmetric for `hermitian = false`), input dtype. No compact
  form.
- `perm` `(…, N)`, dtype `usize` (0-based): `lu[perm, :]` is triangular and
  `A = lu @ d @ luᴴ` (or `luᵀ` for `hermitian = false`).
- Static dims typed by `a` for all four input kinds (the `lu` rule):
  `LdlResult<Tensor<T, B, D>, Tensor<T, B, D>, Tensor<usize, B,
  D::SmallerOne>>`.

➡️ Yes.

---

❓ **Q4 - Driver tier: `SYTRF` / `HETRF` in the `SYSV` shape**:

- `SYTRFDriverAPI<T, const HERMI: bool>` — the `SYSVDriverAPI` twin: real
  and complex-symmetric map to `?sytrf`, Hermitian to `?hetrf`. Both `HERMI`
  values join `LapackDriverAPI<T>`.
- Builder `SYTRF_<'a, B, T, const HERMI: bool> { a, uplo: Option<FlagUpLo> }`
  with two methods, the `GETRF_` split: `run_with_info` → the compact factor
  (`TensorMutable2`), `ipiv` and the raw `info`; `run` → factor and `ipiv`,
  mapping `info > 0` to an error ("`D(i,i)` is exactly zero"). The entry
  calls `run_with_info`, since for it `info > 0` is a result.
- `ipiv` keeps **LAPACK's raw encoding** (signed, 1-based): the `SYSV`
  convention; the 0-based shift of `GETRF` does not fit a signed code.
  Aliases `SSYTRF` … `ZHETRF`.
- The builder's own default `uplo` follows the house rule (device order); the
  entry always passes an explicit flag (Q2).
- Thunks `driver_impl/{lapack,lapacke}/solve/sytrf.rs`: both routines in one
  file through the `HERMI` column; RowMajor full-matrix bridge (house policy,
  not LAPACKE's triangle-only `?sy_trans` / `?he_trans`) with write-back for
  `info >= 0` (the LU exception); plain `lwork` query, no `rwork`.
- No `?SYCONV` / `?HECONV`: SciPy's three helpers are ported into
  `ref_impl_blas.rs` (O(n²) element movement per slice, negligible against
  the O(n³/3) factorization).

➡️ Yes.

---

❓ **Q5 - Entry contract**:

- Stacked n-dim input, square slices; the three outputs keep the batch shape.
- `info > 0` is a result, not an error (SciPy raises only for `info < 0`): a
  slice with an exactly-zero pivot returns its factors with a visibly
  singular `d`.
- Only the `uplo` triangle of `a` is read; the other one is never referenced.
- Hermitian with a complex diagonal: the imaginary parts are ignored. SciPy
  warns; rstsr has no warning facility, so this is stated in the rustdoc and
  nothing is emitted.
- Input consumed as scratch: an in-order owned / `TensorMut` input is
  destroyed; an off-order mutable input is only read (the `lu` rule — the
  outputs are fresh, nothing is written back).
- The per-slice loop runs under the device BLAS thread policy
  (`with_blas_num_threads`, the LU pattern).
- Zero size: `N == 0` makes no driver call (`lu`, `d`, `perm` empty); an
  empty batch likewise.
- Errors: `ndim < 2` or non-square → `InvalidLayout`; `info < 0` → the
  internal-bug message; `-1010` / `-1011` → `MemoryError`.

➡️ Yes.

---

❓ **Q6 - Tests and docs**: direct fingerprints (§4).

- Linalg `linalg_func/func_f64/ldl.rs`: fingerprints of `lu`, `d`, `perm` for
  `a + aᵀ` (1024) with `Lower` and with `Upper` — two large cases, one
  factorization each.
- `linalg_func/func_c64/ldl.rs`: Hermitian `a + aᴴ` with `Lower` and `Upper`,
  symmetric `a + aᵀ` with `hermitian = false` — three large cases.
  Validator sections `# ### ldl` in both scripts.
- Self-validation on 3–5 size matrices: `lu @ d @ luᴴ ≈ A` (and `luᵀ` for
  the symmetric form), `lu[perm]` triangular with unit diagonal, `d` block
  diagonal and Hermitian / symmetric as requested, 2x2 blocks really
  exercised, batch parity against per-slice 2-D calls, both device orders,
  layouts, consumed inputs, zero-size, a singular `d`, garbage in the
  unreferenced triangle changing nothing, a complex diagonal under
  `hermitian`, the overload matrix, `ndim < 2`, and the SciPy docstring
  example.
- Driver `driver_impl/f64/sytrf.rs`: layout matrix (six layouts × two device
  orders × n ∈ {1, 2, 3, 5, 6}), `ipiv` parity against the f-contig run,
  in-place identity and padding integrity, `info > 0` returned, zero-size.
  The Hermitian / symmetric split is covered through the c64 linalg suite
  (there is no `driver_impl/c64`).
- Docs: rustdoc on `LdlResult`; a `//!` module doc on `blas_impl/ldl.rs` in
  the eig / lstsq / lu wording; one "DeviceFaer backend notes" bullet in
  `cheatsheet_linalg.md` (no table row: the page's test is faer-backed); a
  note in `array_api_standard_extension.md` that `ldl` is beyond the
  standard. No new page.

➡️ Yes.

---

❓ **Q7 - Delivery: one branch stacked on the LU branch, five commits**:
`ldl` edits the same shared files as the unmerged LU work.

- One branch `261126/blas-ldl` **stacked on `261126/blas-lu`** (`287e78e`),
  rebased onto `main` once the LU PR merges (adjacent-line insertions).
  Alternative: branch off `main` — independent of LU's fate, but a textual
  conflict in every shared file.
- Five commits, each building and passing on its own (the LU shape): driver
  (trait, builder, thunks, `LapackDriverAPI`, driver test) → types, traits
  and composition → entry and device wiring → linalg tests and validators →
  docs.
- One PR. No auto-commit: I commit only on your word, as in the LU session.
  No FFI change.

➡️ Yes.

---

❓ **Q8 - Skill gap: recorded here, the skill left untouched**: §3a has no
workspace rows for `sytrf` / `hetrf` (§5). Proposal: a gap notice in
`DECISIONS.md` with the proposed row spelled out ready to paste — the QR
precedent ("prefer not edit unless contradiction occurs"). The LU session's
uncommitted skill edit stays yours to commit or drop.

➡️ Yes. Say "edit the skill" and I add the row in rstsr-agents instead.

---

❓ **Q9 - Close the grill**: with Q1–Q8 accepted the frontier is empty —
`ldl` has no decision that waits on another one. Next: `DECISIONS.md` here,
then `PLAN.md`, then implementation on `261126/blas-ldl`.

➡️ Yes — confirm we have a shared understanding and I may start.

# Grill R2 — `cho_factor` and `cho_solve` on the BLAS devices

## Answers to R1 (agent transcription; answers were given on screen 2026-11-27)

- **Q2** — amended: "Note that column-major `c` should be `(N, N, ...)`." →
  recorded; the shapes under a column-major device are spelled out in every
  doc (`c` `(N, N, ...)`, `b` `(N, [K,] ...)`, the solution `(N, [K,] ...)`).
  No design change → Q14.
- **Q5** — "Yes. Note that the reason is that, if we directly translate from
  LAPACKE, then POTRS may do explicit matrix data copy on row-major. So to
  use TRSM that in any case (as long as input tensor is c-prefer or
  f-prefer), the cholesky decompose can properly flip upper/lower and flip
  solve left/right to avoid explicit data copy but still correctly solve the
  problem. So for this feature, you may need to carefully think all
  situations and make correct use of flip." → fact check §A; Q11–Q13.
- **Q7** — "Note you should consider add 2-5 cases on python fingerprint file
  and rust test against the fingerprints." → recorded (Q14): f64
  `cho_factor` 2 + `cho_solve` 3 cases, c64 2 + 2.
- **Q8** — "TRSM not lapacke, no need to be added into lapacke translation.
  We currently do not have cblas translation, and probably will not have
  one. No need to record anything on trsm." → the `trsm` notice is dropped;
  the `POTRF` message stays as it is. Q11 below is about `potrf`, which is
  in the LAPACKE layer.
- **Q1, Q3, Q4, Q6, Q9** — "follow your recommendation."

## §A Fact check for Q5 (the flips)

**1. `?POTRF` copies on row-major today.** `driver_impl/lapack/solve/potrf.rs`
RowMajor branch: a full-matrix transpose into `a_t` (`orderchange_out_r2c`),
the Fortran call, a full-matrix transpose back (`c2r`) — two `n²` serial
copies per slice. Under `lapacke`, `LAPACKE_?potrf` RowMajor does
`lapacke_?po_trans` in and out. The `POTRF_` builder picks `RowMajor` for a
c-prefer input (`get_output_order` from the input's preference), so on a
row-major device every `cholesky` call pays them. The only consumer of the
builder is `cholesky` (plus the driver test and the zero-size harness).

**2. The uplo flip removes them.** A Hermitian matrix seen through its
transposed view is the same matrix (conjugate, for complex), and `?POTRF`
writes its factor into one triangle: calling `?POTRF(uplo.flip())` on the
column-major view of a row-major buffer writes the factor into the `uplo`
triangle of the row-major view — real and complex, because the
conjugation of the view cancels with the Hermitian relation. Probed
(`/tmp/cho_probe/flip.py`, OpenBLAS through ctypes, `n = 7` and `n = 1024`):

| buffer (C view) | call on its F view | C-view triangle filled | holds | other triangle |
|--|--|--|--|--|
| real | `potrf('U')` | lower | `L` | untouched |
| real | `potrf('L')` | upper | `U` | untouched |
| complex | `potrf('U')` | lower | `L` | untouched |
| complex | `potrf('L')` | upper | `U` | untouched |

At 1024 the flipped path reproduces the `cholesky` fingerprints:
`fp(L) = 43.219044786` (delta `2.8e-13`), `fp(U) = -25.925655125`
(`1.4e-13`). The transposed view has the same leading dimension (the row
stride of the C view is the column stride of the F view), so the call is
`driver_potrf(ColMajor, uplo.flip(), n, ptr, lda)` on the same pointer —
and both thunk trees take their `ColMajor` branch (direct Fortran call), so
`lapack` and `lapacke` make the *same* call on the same bytes. SciPy does the
same trick (`_linalg_cholesky.hh`: `uplo_f = lower ? 'U' : 'L'` on the
C-ordered buffer).

**3. `TRSM` already flips; one copy is left.** `TRSM_::run()` takes the call
order from `b`'s preference and adapts `a` by view: `flip_trans` returns
`(T, aᵀ)` for `NoTrans`, `(N, aᵀ)` for `Trans` (zero-copy reversed axes),
but `(N, conj(aᵀ))` for `ConjTrans` on an **off-order** `a` — the conjugate
is materialized (`n²` copy). The row-major branch then calls column-major on
`aᵀ`, `bᵀ` with `side` and `uplo` flipped (the "flip solve left / right").
Per slice of `cho_solve` (`y` in the device order, two steps):

| device | factor `c` | step | builder path | copies |
|--|--|--|--|--|
| RowMajor | c-prefer (in order) | `N`, `C` | row-major branch: `aᵀ`, `bᵀ`, side Right, uplo flip | none |
| RowMajor | f-prefer | `N` | `flip_trans` → `(T, cᵀ)` | none |
| RowMajor | f-prefer | `C` | `flip_trans` → `(N, conj(cᵀ))` | **`n²`** |
| ColMajor | f-prefer (in order) | `N`, `C` | column-major branch, in order | none |
| ColMajor | c-prefer | `N` | `(T, cᵀ)` | none |
| ColMajor | c-prefer | `C` | `(N, conj(cᵀ))` | **`n²`** |
| any | non-contiguous | any | `change_prefer` gathers | `n²` (unavoidable) |

`lu_solve` has the same table today. The copy is avoidable without touching
the builder: `Lᴴ x = y` ⟺ `x = conj((Lᵀ)⁻¹ conj(y))`, so an off-order factor
can take the `Trans` step (zero-copy flip) between two in-place conjugations
of `b` (`op_muta_func`, `O(N·K)` each). Same products and sums, conjugation
is exact → bit-identical to the `ConjTrans` call. Traffic: `4·N·K` bytes
against the copy's `2·N²` — a large win for `K ≪ N`, at most `2N²` extra
bytes against a `2N³`-flop solve at `K = N`; no size gate needed.

Two details the implementation must respect: (i) the call order follows `b`,
not the device — the vector form hands `TRSM` an `(N, 1)` slice, which may
be f-prefer on a row-major device and turn the column-major branch on; the
helper computes the call order exactly as the builder does
(`get_output_order(&[None, Some((b.c_prefer(), b.f_prefer()))], &[], default)`).
(ii) `ConjTrans` on a real `TRSM` is accepted as `Trans` by the cblas
implementations; `lu_solve` relies on it already.

---

## Round 2 — the frontier opened by Q5

❓ **Q11 - Zero-copy `?POTRF` through the uplo flip — in the builder**:
`POTRF_::internal_run` (`rstsr-blas-traits/src/lapack_solve/potrf.rs`) keeps
`overwritable_convert`, the square check, the zero-size synthesis and the
error mapping, and calls the driver as

```rust
// a Hermitian matrix needs no row-major bridge: the transposed view of a
// c-prefer buffer is the same matrix, and ?POTRF with the flipped uplo
// writes the factor into the requested triangle of the buffer
let (order, uplo_call) = if a.f_prefer() { (ColMajor, uplo) } else { (ColMajor, uplo.flip()) };
let lda = a.view().testify_ld(if a.f_prefer() { ColMajor } else { RowMajor }, "A")?;
B::driver_potrf(order, uplo_call, n, ptr_a, lda)
```

- Both thunk trees take their `ColMajor` branch; their `RowMajor` branches
  stay untouched (LAPACKE-literal, still there for direct driver callers).
- `cholesky` inherits the saving (two `n²` serial transposes per slice gone
  on a row-major device); `cho_factor` needs no flip of its own.
- **Skill contradiction** (the edit-on-contradiction rule, the LU Q11
  precedent): §2 says "c-prefer → clone into the call order (bridge copy
  in)" and §2b "full-matrix copies for every bridged matrix"; for `potrf`
  neither applies. Proposed sentence for §2b, applied only on your word:
  *"A Hermitian factorization whose output is one triangle (`potrf`) needs
  no bridge: a c-prefer buffer is factored through its transposed view with
  `uplo` flipped, which places the factor in the requested triangle of the
  buffer (real and complex)."*
- Tests: `driver_impl/f64/potrf.rs` grows from the fingerprint test to the
  `getrf.rs` layout matrix — six layouts (f-contig, f-padded, c-contig,
  c-padded, non-contiguous, transposed) × two device orders × `n ∈ {1, 2, 3,
  5, 6}` × `Lower` / `Upper`: the factor equals the f-contig run's, in
  place exactly when `c_prefer() || f_prefer()`, padding integrity, non-PD
  `info > 0`, zero size; `cholesky`'s linalg tests stay as they are.

Alternative (rejected): the flip only in `cho_factor`'s composition (hand
`POTRF` the reversed view with the flipped flag; builder untouched, no
skill edit) — `cholesky` would keep its copies and the two siblings would
cost differently for the same call. The same flip applies to `?SYTRF` /
`?HETRF` (and the factor half of `?SYSV` / `?SYEV`); recorded as a
follow-up, not in this campaign.

➡️ Yes — builder, with the skill sentence on your word.

---

❓ **Q12 - The `ConjTrans` step on an off-order factor: the conjugate
rewrite, in the shared helper**: `trsm_in_place(tri, uplo, transa, diag, y)`
(the one-step helper extracted from `lu_solve_in_place`, used by
`lu_solve` and `cho_solve`) gains one rule: when `transa == ConjTrans` and
`tri` is off-order for the call (not f-prefer for a column-major call, not
c-prefer for a row-major one; the call order computed as in §A.3), it
conjugates `y` in place, runs `TRSM(tri, uplo, Trans, diag)`, conjugates
`y` back; otherwise the plain `TRSM(tri, uplo, transa, diag)` as today.
In-order factors keep the literal `?POTRS` / `?GETRS` arithmetic and path;
off-order factors become copy-free (c-prefer or f-prefer). `lu_solve`'s
`T` / `C` forms benefit through the same helper (covered by its existing
layout tests).

Alternatives: leave the copy (the common case — a factor from `cho_factor`
on the same device — is in order; an off-order factor costs `n²` once per
slice); or teach the `TRSM_` builder the rewrite for every consumer (also
`solve_triangular`, which never uses `ConjTrans`; wider blast radius for the
same result).

➡️ Yes.

---

❓ **Q13 - Every situation written down and tested**: `DECISIONS.md` carries
the two tables of §A (the `POTRF` call per buffer layout and device; the
`TRSM` builder path and copies per device × factor layout × step after
Q12) and `blas_impl/cho_solve.rs`'s module doc states the policy ("a factor
in either storage order is solved without copying it"). Tests pin every
cell: `cho_solve` at `n ≤ 6` over device order (2) × factor storage order
(2) × `Lower` / `Upper` (2) × vector / matrix `b` (2) × f64 / c64 = 32
cells against `solve_general`, the off-order cells additionally asserting
bit-equality with the in-order call on the same library (the rewrite is
exact); `cho_factor` over device order × input storage order × triangle
with the in-place / write-back / cleaned rules. `README.md` records a
before/after timing of `cholesky` at 1024² on the row-major device
(release, best of 5) — the transposes are the visible saving — and of
`cho_solve` with `K = 1` for an in-order and an off-order factor.

➡️ Yes.

---

❓ **Q14 - R1 amendments recorded**: shapes under a column-major device
written as `(N, N, ...)` / `(N, [K,] ...)` in the rustdoc, the module docs
and `DECISIONS.md`; fingerprint cases — f64 `cho_factor` lower / upper
(the `cholesky` constants), `cho_solve` `K = 1`, `K = 3`, and one solve from
the upper factor; c64 lower / upper and `K = 1` lower / upper — one
full-size call each, generated by the `# ### cho_factor` / `# ### cho_solve`
validator sections and asserted by the Rust tests at `1e-8`; the `trsm`
skill notice dropped, the `POTRF` error message unchanged.

➡️ Yes — correct my reading if anything is off.

---

❓ **Q15 - Close the grill**: with Q11–Q14 answered the frontier is empty.
Next: `DECISIONS.md` (with the two flip tables), then `PLAN.md`, then
implementation on `261127/blas-cho-factor-solve`.

➡️ Yes — confirm we have a shared understanding and I may start.

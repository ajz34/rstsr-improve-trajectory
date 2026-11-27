# `cho_factor` / `cho_solve` on the BLAS devices, zero-copy `?POTRF`

Implemented 2026-11-27 (Asia/Shanghai). rstsr branch
`261127/blas-cho-factor-solve` off `main` @ `1c9ae54`; rstsr-ffi `83efe50`;
**nothing is committed in rstsr yet** (the owner gives the word; the plan
carries five commit messages). Decisions: `DECISIONS.md` (D1–D25), plan:
`PLAN.md` (B0–B5). rstsr-agents `skills/lapacke-translation/SKILL.md` §2b
gained the sanctioned sentence (edit only; the LU session's uncommitted §3
edit is untouched).

## What landed

| batch | content |
|--|--|
| B1 | `POTRF_::internal_run` (`rstsr-blas-traits/src/lapack_solve/potrf.rs`) calls the driver **column-major always**: a c-prefer buffer is factored through its transposed view with `uplo` flipped, same pointer, same leading dimension. The thunks (`driver_impl/{lapack,lapacke}/solve/potrf.rs`) are untouched. `test_dpotrf_layout` (six layouts × two device orders × n ∈ {1,2,3,5,6} × L/U), relations, non-PD (`info = 2`) and zero-size tests added to the driver suite. `cholesky` inherits the saving. |
| B2 | `ChoFactorResult { c, uplo }` ↔ `(C, FlagUpLo)`, `ChoFactorAPI` / `ChoSolveAPI` rows in the three `duplicate_item` tables, prelude wiring; `ref_impl_cho_factor_f` / `ref_impl_cho_solve_f`; the `step` closure of `lu_solve_in_place` extracted into the shared `trsm_in_place` (lu_solve unchanged in behaviour). **The D15 conj rewrite is applied**: an off-order factor with the `ConjTrans` step runs as the conjugated `Trans` solve inside `trsm_in_place` — bit-equal, and it saves the builder's `n²` conj-transposed copy. |
| B3 | `blas_impl/{cho_factor,cho_solve}.rs` entries (four input kinds, SciPy nested form, result-struct delegations) + 10 device symlinks + `mod.rs` lines ×5. The `rstsr` facade needs no code edit (`rt::linalg` globs the prelude). |
| B4 | 26 linalg tests (`func_{f64,c64}/{cho_factor,cho_solve}.rs`): fingerprints (SciPy 1.18.1 literals), D21 relations, the 32-cell situation grid with the **off-order bit-equality gate**, batch/broadcast parity, in-place/off-order/padded cells, overloads, errors, zero size. Validator sections `# ### cho_factor` / `# ### cho_solve` appended to `func_validation_{f64,c64}.py`. |
| B5 | `DeviceFaer` backend-notes bullet (cheatsheet_linalg.md), RSTSR-extension note (array_api_standard_extension.md), fmt/clippy/doc green, cheatsheet test green. |

## Verification matrix (all green)

| gate | result |
|--|--|
| OpenBLAS `lapack` (system 0.3.32) | full linalg suite **197/197** (171 + 26 new), driver potrf 5/5, zero-size 27/27 |
| OpenBLAS `lapacke` (conda 0.3.34) | cho 26/26, driver potrf 5/5 |
| MKL 2026.1 | cho 26/26 (situations bit-equality included) |
| AOCL 5.3.0 | cho 26/26 (situations bit-equality included) |
| BLIS / KML | `cargo check --all-targets` clean |
| OpenBLAS `ilp64` | `cargo check --all-targets` clean |
| Validators | `func_validation_{f64,c64}.py` exit 0 |
| fmt / clippy / doc / cheatsheet test | clean |

## D24 timings (1024×1024 f64, system OpenBLAS 0.3.32 OpenMP, release,
best of 5 across runs; harness `bench/`, `OMP_NUM_THREADS` as listed)

| timing | before | after |
|--|--|--|
| `cholesky` row-major, 8 threads | 7.18 ms | **2.19 ms** (3.3×) |
| `cholesky` row-major, 1 thread | 8.81 ms | **4.90 ms** (1.8×) |
| `cholesky` col-major (control), 8T / 1T | 5.53 / 8.41 ms | 5.46 / 8.55 ms (unchanged) |
| `cho_solve` row-major, K = 1024, in-order / off-order factor | — | 2.91–3.23 / 2.90–3.18 ms |
| `cho_solve` col-major, K = 1024, in-order / off-order factor | — | 4.01–4.06 / 4.01–4.07 ms |

Off-order ≈ in-order for `cho_solve` — the flip table's zero-copy promise,
now visible in the timings.

### Where the remaining row/col gap lives (piece-by-piece probe)

`cholesky` col-major (5.5 ms) vs row-major (2.2 ms) is **not** the factorization
and **not** the entry conversion (0.1 ms) — the `dpotrf('U')` driver call costs
the same on both device orders (raw call 1.9 ms both; on the col device the
native f-contig buffer is even *faster*, 1.89 vs 2.74 ms). The whole gap is the
result zeroing:

| `tril` / `triu` on 1024² | c-contig layout | f-contig layout |
|--|--|--|
| either function | **0.11 ms** | **3.2 ms** |

rstsr's triangular-zeroing fast path only handles c-contig layouts (contiguous
row runs); an f-prefer layout falls back to the generic per-element masked
path. The row device's result buffer is c-contig (fast), the col device's is
f-contig (slow) — a pure layout asymmetry in `tril` / `triu`, not anything
intrinsic to column-major. Follow-up: specialize the f-prefer zeroing
(per-column contiguous runs, or route through the parallel assign family);
after that col-major should match or beat row-major (its `dpotrf` is already
the faster one). `cho_solve`'s smaller gap (2.9 vs 4.0 ms) has no zeroing —
the TRSM kernel asymmetries ('L'/'U', flipped views) are the next thing to
look at there.

## Gotchas (for the next implementer)

- **ColMajor-order test fixtures must place slot data at the C-order
  positions of shape `stacked(batch, inner, order)`** (=`[inner, batch]`).
  Slot-major data (the RowMajor habit) builds transposed, non-Hermitian
  slots — `?POTRF` then fails with `info > 0` and it looks like a code bug.
  The `stack_data` helper in the cho test files does this; the LDL / LU tests
  never noticed because they only assert per-slot parity of self-consistent
  data. The existing `test_cholesky_nd` covers the RowMajor device only —
  the new cho nd tests cover both device orders × both storage orders.
- `rt::allclose(a, b, Some(x))` sets **rtol**, not atol (atol stays 1e-8) —
  write absolute assertions as `|a-b| <= tol + tol·|ref|` (the
  `check_factor_triangle` helper) or expect the rtol semantics.
- `TensorView::conj()` takes `self` by value — name the tensor first
  (`let lc = l.view().conj(); let lh = lc.t();`).
- A heterogeneous-device call does not type-check (the entries pin one
  backend per tuple), so "device mismatch" cannot be written as a Rust test;
  the `same_device` checks in the ref impls are defence in depth.
- The `cho_factor` bare call resolves `uplo` by device order; inside an
  explicit-uplo test loop, pin it (`cho_factor((owned, uplo))`) or the
  ColMajor iterations compare different triangles.
- A mutable input may only be consumed once: the second
  `cho_factor(a_m.view_mut(), Upper)` in the overloads test needed a fresh
  clone of `a`.
- `uninitialized_vec`-gathered work buffers are fine (POTRF overwrites the
  called triangle; the write-back restores the input's other triangle).

## Follow-ups recorded

- The same uplo-flip applies to `?SYTRF` / `?HETRF` / `?SYSV` / `?SYEV`
  (triangle-only outputs; D2 follow-up, unchanged by this campaign).
- `?POTRS` remains untranslated (the two-TRSM composition is bit-identical
  and now shared with `lu_solve` via `trsm_in_place`).
- The `bench/` crate points at `../../../rstsr/rstsr` and switches behaviour
  with `--features cho`; rerun it on the pre-flip commit for an independent
  before-timing.

## Delivery state

Committed 2026-11-27 on `261127/blas-cho-factor-solve` (off `1c9ae54`), five
commits, each boundary `cargo check`ed via a stash round-trip:

| commit | content |
|--|--|
| `9ee7906` | `rstsr-blas-traits (perf)`: POTRF transposed-view call + driver layout tests |
| `238ba6b` | `rstsr-linalg-traits`: ChoFactorResult, the two API tables, ref impls, `trsm_in_place` extraction (+ conj rewrite) |
| `d1916a7` | `rstsr-linalg-traits`: the two entries + ten device symlinks + `mod.rs` lines |
| `56e964c` | `rstsr-blas-traits`: 26 linalg tests + validator sections + 30 test symlinks |
| `4c7f305` | `rstsr`: the two doc notes |

Pushed 2026-11-27 to the fork `ajz34`; PR `RESTGroup/rstsr#174` opened
against `main` (8 commits: the five above + the three fix-up commits below).
rstsr-agents' `lapacke-translation` §2b sentence and the ADR-0009 Amendment
are committed there as `7b46224` on `main` (not pushed; `main` is also
ahead with the LU session's `664995f`).

### Review fix-up (2026-11-27, after a three-axis `/code-review`; committed as `29c4674` linalg-traits docs, `8966b0b` blas-traits tests, `3ebd2aa` rstsr docs)

The review found no bug; the fix-up applies the validated points:

- Docs: `ref_impl_cho_factor_f` docstring corrected (in place for any c- or
  f-prefer mutable input after the POTRF flip; a work buffer only for a
  strided one); the `cho_factor` module doc states the `(c, uplo)`
  `.into()`; cheatsheet: the non-PD sentence moved from the `cho_solve` `b`
  bullet to `cho_factor`.
- Tests: the relations tests build their owned / in-place / padded inputs in
  the device order (the former `.c()` buffer took the write-back path on a
  col-major device, so the in-place f-contig POTRF path was never exercised
  there); the dead `a_vec` loads and the duplicated `cho_factor(a.clone())`
  call (now the `(Tensor, None)` tuple form) are gone; every `rt::allclose`
  in the cho tests passes an explicit `(rtol, atol)` pair (the former
  `Some(t)` was rtol with atol fixed at 1e-8).
- Driver test: the "transposed" layout cell was the c-contig layout in
  disguise; it is now the matrix stored as its transpose in an **offset**
  window of a padded Fortran buffer, read through a reversed-axes view
  (c-prefer, `ld = n + 4`, non-zero offset).
- rstsr-agents ADR-0009: dated Amendment appended (the rejected "scipy
  Cholesky uplo-flip" is narrowed to an interface-layer POTRF decision; the
  driver tree keeps full-matrix bridges). Committed there as `7b46224`
  together with the §2b skill edit.

Verification after the fix-up: POTRF driver 5/5 (OpenBLAS lapack and
lapacke); cho linalg 31/31 on OpenBLAS lapack, lapacke, MKL and AOCL;
clippy `-D warnings` on blas-traits, linalg-traits and the five device
crates; SciPy validators exit 0.

New gotcha (cost one failing round): `rt::asarray((v, shape.f(), device))`
consumes `v` in **memory order** (rstsr doctest: `vec![1..6]` with
`[2, 3].f()` gives `[[1, 3, 5], [2, 4, 6]]`), so an `.f()` creation of
row-major data is the transpose — invisible for the real symmetric fixtures,
fatal for the Hermitian ones (the factor comes out conjugated). Build C-order
and `to_contig_f(order)` instead (`stack_tensor` already does).

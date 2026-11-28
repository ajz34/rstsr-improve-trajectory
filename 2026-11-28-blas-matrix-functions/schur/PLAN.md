# PLAN — `schur` (unsorted) on the BLAS devices

Executed 2026-11-28 on rstsr `261128/blas-matrix-functions` (from `main`
`e1edfc8`), following `DECISIONS.md` D1–D24. Five batches, matching the
commit plan; nothing committed in rstsr yet (owner's word pending).

## Batches as implemented

- **B1 driver** — `rstsr-blas-traits/src/lapack_eig/gees.rs` (trait +
  builder), `driver_impl/lapack/eig/gees.rs` (LAPACKE-translation thunk),
  `driver_impl/lapacke/eig/gees.rs` (passthrough); registered
  `+ GEESDriverAPI<T>` in the `LapackDriverAPI` bundle, `pub mod gees;` in
  the three `eig/mod.rs` files. All five devices pick the thunks up through
  the existing directory symlinks (OpenBLAS included — its `driver_impl`
  dirs are symlinks, not copies).
- **B2 builder** — folded into B1's `gees.rs`; `GEES_ { a, vectors: bool }`,
  `run()` = `internal_run()` → `(TensorMutable2` (`T`),
  `ComplexEigvals<B, T>` (`w`), `Option<Tensor<T, B, Ix2>>` (`Z`,
  dtype-preserving)`)`; zero-size synthesis; `map_lapack_info(info, "Lapack
  GEES")`.
- **B3 types / entry / wiring** — `SchurResult<T, Z, Sdim>` +
  conversions in `traits_def.rs` (`#region schur` after qr), `[SchurAPI]
  [schur] [schur_f]` in the three `duplicate_item` tables, prelude
  `rstsr_traits` / `rstsr_funcs` / `rstsr_structs`;
  `ref_impl_schur_simple_f` in `ref_impl_blas.rs` (the `qr_simple` shape,
  `with_blas_num_threads`); entry `blas_impl/schur.rs` (symlink ×5 + real
  `mod.rs` lines ×5).
- **B4 tests** — driver `blas_tests_impl/driver_impl/f64/gees.rs` (7 tests,
  symlink ×5, `# ### gees` in `driver_validation_f64.py`), linalg
  `linalg_func/func_{f64,c64}/schur.rs` (6 + 6 tests, symlink ×5,
  `# ### schur` in both validators), `gees_empty` in the OpenBLAS
  `tests/zero_size/lapack.rs` (28/28).
- **B5 docs** — `SchurResult` rustdoc, `blas_impl/schur.rs` module doc,
  "DeviceFaer backend notes" bullet in `cheatsheet_linalg.md`, bullet in
  `array_api_standard_extension.md`; no cheat-sheet table row / test (the
  LU / ldl precedent). `cargo doc` adds no new warnings; cheat-sheet test
  13/13.

## Verification matrix (all green)

| gate | result |
|--|--|
| OpenBLAS `lapack` (system 0.3.32) | driver 110/110, linalg 260/260, zero_size 28/28 |
| OpenBLAS `lapacke` (conda 0.3.34) | driver 110/110, linalg 260/260 |
| MKL 2026.1 `lapack` | driver 110/110, linalg 260/260 |
| MKL 2026.1 `lapacke` | driver gees 7/7 |
| AOCL 5.3.0 | driver 110/110, linalg 260/260 |
| BLIS / KML | `cargo check --all-targets` clean |
| ilp64 | `cargo check --all-targets` clean |
| validators | `func_validation_{f64,c64}.py`, `driver_validation_f64.py` assert at full precision (SciPy 1.18.1) |
| lint / docs | clippy `-D warnings` clean on all touched crates (`--all-targets`), `cargo fmt --check`, `cargo doc`, cheat-sheet test 13/13 |

## Fingerprints (SciPy 1.18.1, tolerance `1e-8`)

| case | value |
|--|--|
| f64 `a-f64` @1024 `fp(sort(re w))` | `-36.38065213199079` |
| f64 `a-f64` @1024 `fp(sort(\|im w\|))` | `-19.62391280169458` |
| f64 docstring 3×3 `fp(T)` / `fp(Z)` | `5.3445529165032655` / `-0.11951807934842779` |
| c64 `a-c64` @1024 `fp(sort(\|w\|))` | `-31.210756124388425` |
| c64 `a-c64` @1024 `fp(sort(re w))` / `fp(sort(im w))` | `-53.51484095090815` / `-50.617189909624344` |

(`w` is read from `T` in the test: 1×1 blocks and standardized 2×2 blocks
`a ± sqrt(-b·c) i`; c64 `w` is the diagonal of the triangular `T`.)

## Gotchas hit (worth a memory note)

1. ~~`vec![...]` inside a `duplicate_item` body breaks the macro~~ —
   **disproven in review**: the real culprit was the deferred-init pattern
   (`let mut vs_scratch;` + assignment in a branch) confusing the macro's
   table scanner; the committed code uses `vs.is_null().then(|| vec![..])`
   and compiles fine.
2. **`LAPACKE_dgees` writes through `sdim`** — the passthrough must pass a
   valid `&mut sdim`, never null (SIGSEGV otherwise).
3. **LAPACKE `?gees_work` checks `ldvs >= n` unconditionally**, even with
   `jobvs = 'N'` (GEEV's checks are conditional on the job). With
   `vectors = false` the lapacke passthrough hands a scratch `VS` of
   `n × n` and passes `ldvs = MAX(1, n)`. The Fortran `lapack` thunk is
   unaffected (its checks follow the Fortran indices `-6` / `-11` / `-10`
   and are conditional).
4. **The builder's `Z` slot is `Tensor<T, B, Ix2>` (dtype-preserving), not
   `ComplexEigvecs`** — the plan's `Option<ComplexEigvecs>` first draft
   misinterpreted a real `Z` (LAPACK writes `n·n` reals into a buffer the
   complex tensor reads as `n²/2` complex values). The `vs: *mut T` slot of
   the driver trait was already right.
5. Fingerprint conventions: the validator sorts each quantity ascending
   independently (`np.sort`), not "sort by (re, im) then take im" — the
   two orders give different fingerprints for `|im w|`.

## Delivery state

- **Committed 2026-11-28 on the owner's word** ("Okay. You can git
  commit."), branch `261128/blas-matrix-functions`, on top of `e1edfc8`;
  six commits, nothing pushed, no PR (campaign rule):

  | commit | content |
  |--|--|
  | `5463541` | `rstsr-blas-traits (fix)`: POTRF / TRSM `clone_to_mut` (the audit fix, first so the series is purely additive) |
  | `0535166` | `rstsr-blas-traits`: the GEES driver (`GEESDriverAPI`, `GEES_` builder, lapack thunk, lapacke passthrough, bundle registration) |
  | `92ed8b5` | `rstsr-linalg-traits`: `SchurAPI` / `SchurResult` / `schur[_f]` rows, preludes, `ref_impl_schur_simple_f` |
  | `81fec94` | `rstsr-linalg-traits`: the `schur` entry + five `linalg_auto_impl` symlinks and `mod.rs` lines |
  | `ee1d877` | `rstsr-blas-traits`: driver + linalg tests, validators, 15 test symlinks, `gees_empty` |
  | `62292e5` | `rstsr`: the two doc bullets |

  Each with the two co-author trailers (DeepSeek Harness / glm-5.4).
  Commit-message gotcha: a heredoc under `LC_ALL=C` turned `Zᴴ` into
  `Zá´`; commit 3 was redone (`git reset --soft` to commit 2, re-add in
  the same three groups — tree byte-identical), messages are ASCII now.
- No push, no PR (campaign rule).

## Review follow-up (2026-11-28, after a two-axis code review)

Owner: "fix code where you feel confident". Applied in the rstsr working
tree (still uncommitted; same file set, 21 + 27):

1. **CI-breaking clippy** (`cargo clippy --all-targets --all-features`,
   the CI command): the `lapacke` passthrough had 6 errors — deprecated
   `std::vec::from_elem` (Gotcha #1's workaround; **wrong premise**, lines
   29–30 of the same `duplicate_item` body already used `vec![..; n]`) and
   `unnecessary_cast` from a redundant `wr_t ≡ T` table column. Fixed:
   column dropped (`Vec<T>`, the `geev.rs` shape), `vec![..]`, no-op
   re-binding removed. Gotcha #1 is retracted.
2. **D18 / §4.2 layout matrix** was absent: added 10 driver tests
   (`test_{d,z}gees_layout_{f_contig,f_padded,c_contig,c_padded,non_contig}`)
   on `geev.rs`'s `make_case` / `assert_untouched` /
   `assert_destroyed_in_place`: immutable view untouched, mutable view
   destroyed in place iff in order (n ≥ 3), padding intact, relations, and
   **parity of `T`, `Z`, `w` against a direct-FFI reference** (same logical
   matrix, column-major device). "transposed" of a square matrix is a
   contiguous order — covered by the contiguous cases.
3. `test_zgees_vectors_off` ran **DGEES on f64** (misnamed): now a real
   ZGEES/c64 test; `test_dgees_vectors_off` added. The complex
   `jobvs = 'N'` path (the `vs_scratch` branch) is now exercised.
4. **D19**: c64 Rust tests assert all three fingerprints (`|w|`, `re w`,
   `im w`), linalg and driver; `driver_validation_f64.py` pins the two
   added values.
5. **D20**: f64 1024 relations; the owned-`Tensor` and `&TensorAny` input
   kinds (both dtypes); c64 empty batch + `z` batch parity.
6. Docs: "Overloads" paragraph in `blas_impl/schur.rs` (D9);
   `SchurResult` title "Schur decomposition result" (D7).

Verification (system OpenBLAS 0.3.32, `RSTSR_DEV=1`): driver 18/18,
linalg 12/12, zero_size gees; clippy `-D warnings` clean for OpenBLAS
default **and `+lapacke`**, `rstsr-blas-traits`, `rstsr-linalg-traits`;
`cargo fmt --check` clean; validators at full precision (SciPy 1.18.1).
MKL / AOCL / BLIS / KML not re-run (the edits are in the shared trees).

**Open for the owner (not touched):**

- §3b per-routine `info > 0` message (D6 chose the generic one), D7's
  third generic slot, D23's four skill gap notices (still to be pasted
  into `lapacke-translation` by the owner's word).

Test-design lessons (memory `rstsr-schur-review-followup`): `make_case`
gives every layout case a *different* logical matrix (no cross-case
parity); a row-major loop fed to `.f()` is the transpose; a reference made
under a switched default order fails `same_device` in `allclose`.

### D17 settled (2026-11-28, owner's word): `clone_to_mut()` is the rule

Shown to the owner on a strided `view_mut()` (strides `[24, 2]`, the only
driver-tier input that becomes `ToBeCloned` — contiguous inputs pick the
call order by preference and are always in order): GETRF writes the
factors back into the caller's block (30/36 changed, padding intact,
result *is* the caller's buffer); GEES left the block as raw `A` and
returned a `ToBeCloned` (`T` still readable from the copy — a different
contract, not corruption). Owner: *"Apply, and fix clone_to_mut if other
lapack functions also forget to clone_to_mut."*

Audit of every builder that converts a mutable input (census in the
memory note): all buffer-returning builders cloned **except**:

- `GEES` (both returns) — fixed; docstring in the GETRF wording.
- `POTRF` (both returns) — same omission; its driver test *encoded* it
  (`assert_eq!(is_buffer, inplace)` + a manual `c.clone_to_mut()` in the
  test) and the cholesky / cho_factor compositions patched around it with
  their own `clone_to_mut()` (lines 31 / 61, now no-ops, left in place).
  Builder fixed; test now asserts buffer identity unconditionally.
- `TRSM` empty-`B` early return returned the bare converted `b` while the
  main path cloned — variant inconsistency only; fixed with
  `.map(|b| b.clone_to_mut())`.

Not omissions (do not return the converted buffer): geev, ggev, gesvd,
gesdd, gelsd (fresh `b_work` / `x`). D18's "input untouched otherwise"
is an erratum (see DECISIONS.md); the GEES layout test now asserts
write-through for every layout + buffer identity. Entry level unchanged
(entries slice the converted stack's copy, so builders see in-order
`Mut` slices there).

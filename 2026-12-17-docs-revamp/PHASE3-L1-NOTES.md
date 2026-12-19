# Phase 3 group L1: writer notes

Writer: `phase3-l1-writer` (MiniMax-M4), branch `261217/docs-revamp`, base
`55147886`. No commit, push, rebase or fetch was performed. Nothing outside the
owned file set was edited in `rstsr` (see "Files").

## 1. Scope and sub-batches

L1 covers 17 families and 10 associated types:

- A: `cholesky`, `cho_factor`, `cho_solve`, `ldl`, `solve_symmetric`
  (types `ChoFactorResult`, `LdlResult`)
- B: `det`, `slogdet`, `inv`, `matrix_power` (type `SLogDetResult`)
- C: `lu`, `lu_factor`, `lu_solve`, `qr`
  (types `LuResult`, `LuFactorResult`, `QrResult`, `QrMode`)
- D: `solve_general`, `solve_triangular`, `matrix_norm`, `vector_norm`
  (types `NormOrd`, `MatrixNormArgs`, `VectorNormArgs`)

Each sub-batch had one read-only scout and one documentation-code worker, both
nested `deepseek-account/deepseek-flash`. Scouts ran at reasoning effort `high`
and doc-code workers at `max`; the maintainer's amendment to `high` for every
new DeepSeek agent arrived after all eight were spawned, so no agent was
restarted and no further agent was spawned.

| Agent | Role | Report |
| --- | --- | --- |
| `l1-scout-a` | source/device/test facts, batch A | `L1-SCOUT-A.md` |
| `l1-scout-b` | source/device/test facts, batch B | `L1-SCOUT-B.md` |
| `l1-scout-c` | source/device/test facts, batch C | `L1-SCOUT-C.md` |
| `l1-scout-d` | source/device/test facts, batch D | `L1-SCOUT-D.md` |
| `l1-docode-a` | `doc_draft` tests + real output, batch A (35 tests) | `L1-DOCODE-A.md` |
| `l1-docode-b` | `doc_draft` tests + real output, batch B (33 tests) | `L1-DOCODE-B.md` |
| `l1-docode-c` | `doc_draft` tests + real output, batch C (40 tests) | `L1-DOCODE-C.md` |
| `l1-docode-d` | `doc_draft` tests + real output, batch D (35 tests) | `L1-DOCODE-D.md` |

All eight completed. The writer authored every docstring; the workers produced
tests, asserted outputs and candidate example blocks only.

## 2. Files

In `rstsr-linalg-traits`:

- `src/docs/{cholesky,cho_factor,cho_solve,ldl,solve_symmetric,det,slogdet,inv,matrix_power,lu,lu_factor,lu_solve,qr,solve_general,solve_triangular,matrix_norm,vector_norm}.md` (new)
- `src/traits_def.rs`: the `docs` column of the three `duplicate!` tables for the 17 families (anchor `include_str!`, `_f` and trait minimal), and the doc comments of the 10 types
- `tests/doc_draft/<family>.rs` for the 17 families (new), `tests/doc_draft.rs` (wiring)
- `tests/tracking/doc_coverage.csv`, `tests/tracking/linalg_differences.md`

Four temporary test targets (`tests/tmp_l1{a,b,c,d}.rs`) isolated the workers'
builds from each other and were deleted before integration.

## 3. Decisions taken by the writer

- **Wiring**: one python script (kept outside the repository) replaced each
  family's row in all three tables, so the three tables stay in step. The
  `_f` and trait rows carry the anchor title plus a `See also` pointer, as the
  `eigh` exemplar does.
- **Overload labels** recorded in `doc_coverage.csv`: `O2` for families with
  more than one semantic spelling (`cholesky`, `cho_factor`, `cho_solve`,
  `ldl`, `solve_symmetric`, `solve_triangular`, `lu`, `lu_solve`, `qr`,
  `matrix_norm`, `vector_norm`) and `O0` for `det`, `slogdet`, `inv`,
  `matrix_power`, `lu_factor`, `solve_general`. Ownership is recorded as a
  secondary `O5` where forms differ in mutation or result ownership.
- **Order notices**: every matrix family takes the warning div. `vector_norm`
  takes the order-independent one-liner, because its axes are literal shape
  positions and the doc-code tests confirmed identical results under both
  orders.
- **Examples**: Faer for every family it implements; OpenBLAS (stated in
  prose and code) for the BLAS-only families `cho_factor`, `cho_solve`, `ldl`,
  `solve_symmetric`, `lu`, `lu_factor`, `lu_solve`. Every displayed line is
  asserted as a string in a `doc_draft` test.
- **Per-device failure policy** is stated inline (CPU BLAS raises, Faer returns
  non-finite values, CUDA/HIP poison by default and raise with
  `linalg_check_info`) instead of a uniform claim.

## 4. Uncertainties and conservative treatment

| ID | Item | Evidence | Treatment |
| --- | --- | --- | --- |
| U1 | CUDA/HIP behavior | source and existing CUDA/HIP tests only; no GPU run | Device-support and failure text for CUDA/HIP is source-derived; nothing was claimed as GPU-verified |
| U2 | CPU BLAS devices other than OpenBLAS | same symlinked `blas_impl` source | Listed together with OpenBLAS; only OpenBLAS was run |
| U3 | `det` of a 0x0 matrix is `1`; `slogdet` gives `(1, 0)` | source (`ref_impl_blas.rs`, CUDA explicit fill); not covered by `doc_draft` | Stated in `# Numerical notes`; not shown in an example |
| U4 | `NormOrd::P(f64::INFINITY)` as an enum value is not the same as `NormOrd::Inf`; `P(NaN)` is accepted by `vector_norm` | source-derived, untested | Left out of the public contract; the docs name `f64::INFINITY`, `f64::NEG_INFINITY`, `NormOrd::Inf`, `NormOrd::NegInf` |
| U5 | `FlagTrans::CN` may not be refused when a stack has zero slices | derived from control flow, untested | The doc says the conjugate-only variant is refused, which is what the non-empty tests observe |
| U6 | `lu_solve` does not range-check pivot values | source (no validation) | Not documented as a contract; only the pivot shape is stated |
| U7 | SciPy version for `cho_factor` cleaning | SciPy `v1.17.0` vs `v1.18.0` tags inspected by the scout | The docstring says "SciPy >= 1.18"; the earlier parenthetical "(the SciPy default)" was replaced |
| U8 | HIP refusals and non-finite guard for `ldl` and `solve_symmetric` | source and HIP tests, not run here | Stated in `# Device support` as refusals |
| U9 | ColMajor `perm` shape of `LdlResult` | code plus shared tests; the pre-existing type comment was wrong | Corrected in the type doc: `(N, ...)` under `ColMajor` |

## 5. Out-of-scope findings for main

- `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/solve_symmetric.rs:87`:
  the comment "a is destroyed" is stale; `a` is never written.
- `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/cho_solve.rs:537-538`:
  the comment says a `DeviceMismatch` cannot occur; two distinct same-type
  device instances can produce it.
- `rstsr/src/docs/cheatsheet_linalg.md:58`: `scipy.linalg.qr(a, mode="complete")`
  is not a SciPy mode (SciPy uses `mode="full"`).
- `rstsr/src/docs/array_api_standard_extension.md:65-69`: `ldl` needs
  `Xhetrf` only; `Xhetrs` is needed by `solve_symmetric`.
- Module-floor rows still `todo`/`partial` and outside the writer's file scope:
  `module:src/lib.rs`, `module:src/prelude.rs`, `module:src/prelude_dev.rs`,
  `module:src/ref_impl_blas.rs`, `module:src/faer_impl/mod.rs`.

## 6. Validation

- `RSTSR_DEV=1 RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --test "*" --release --features faer -- --test-threads=1`:
  `doc_draft` 172 passed, `mod` (faer function tests) 70 passed.
- `RSTSR_DEV=1 RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --doc --release --features faer -- --test-threads=1`:
  48 passed.
- `cargo doc -p rstsr-linalg-traits --no-deps --features faer`: built with no
  warning.
- `cargo fmt --all -- --check`: clean after `cargo fmt -p rstsr-linalg-traits`.
- `git diff --check`: clean.

## 7. Review-fix pass (2026-12-19)

Inputs: `PHASE3-L1-SEMANTIC-REVIEW.md` (GLM-5.4) and
`PHASE3-L1-READABILITY-REVIEW.md` (Kimi K3.1 Pro). All findings were fixed in
the same checkout; no new agent was spawned (the existing `doc_draft` reports
and tests were reused). The thirteen new `doc_draft` tests were written by the
writer.

### Semantic findings

| ID | Fix |
| --- | --- |
| M1 | `matrix_power.md`: NumPy keeps integer and boolean dtypes for `n >= 0`, and only the inversion for `n < 0` promotes (NumPy v2.5.2, `numpy/linalg/_linalg.py`) |
| M2 | `cho_solve.md`: SciPy calls `?POTRS`, whose `info` reports argument errors only; neither SciPy nor RSTSR detects a singular factor, and both return non-finite entries. The `solve_triangular` contrast is unchanged |
| L1 | `solve_general.md`: an `M = 0` system and an empty batch skip the driver; a zero-width right-hand side still runs the factorization, as `solve_symmetric.md` already said |
| L2 | `LdlResult`: `lu[perm, :]` is unit triangular in the `uplo` triangle; before the row permutation is applied, `lu` can have nonzero entries outside that triangle (checked against the `check_small_ldl` helper of `tests/doc_draft/ldl.rs`) |
| L3 | `solve_general.md`: the visible two-slice example (asserted only by the doctest) was replaced by the paired example below, whose displayed shapes are asserted in `doc_solve_general_paired_orders_faer` |
| L4 | `matrix_norm.md`, `vector_norm.md`, `NormOrd`, `MatrixNormArgs`, `VectorNormArgs`: a numeric order is an `isize` (a bare integer literal infers `isize`) or an `f64`; `TryFrom<isize>` is the only integer conversion |
| L5 | `lu.md`, `lu_factor.md`: "an exactly singular matrix" with the `ldl.md` qualifier that a numerically singular matrix factors with a tiny pivot |

### Readability findings

| ID | Fix |
| --- | --- |
| R1 | One compact paired `RowMajor`/`ColMajor` example added to `cho_factor`, `cho_solve`, `det`, `inv`, `ldl`, `lu`, `lu_factor`, `lu_solve`, `matrix_power`, `qr`, `slogdet` and `solve_general`. Each shows the resolved default or the changed result axes; each displayed line is asserted in a new `doc_*_paired_orders_*` test. In `lu_solve.md` the paired example replaces the former row-major-only stacked example, so no output is repeated |
| R2 | `qr.md`: the common example is now a short reduced QR that prints the shapes and checks `A = Q R` and `Qᵀ Q = I` (`doc_qr_common_faer`); the sign normalization moved to `# Elaborated examples > ## Sign-normalized factors`; the reduced-versus-complete example is unchanged |
| R3 | `vector_norm.md`: one direct panic bullet, "every string, including `"fro"` and `"nuc"`, returns `InvalidValue`" |
| R4 | `lu.md`, `lu_factor.md`, `qr.md`, `slogdet.md`: the `# Returns` sections keep the result kind and ownership and link the type, as `ldl.md` does; the repeated field shapes and dtypes moved out |

### Shape choice of the paired examples

For the families whose result keeps the input shape (`inv`, `matrix_power`,
`lu`, `lu_factor`, `qr`) the paired examples use one shape that means different
matrices under the two orders: `[2, 2, 3]` is two 2x3 matrices under `RowMajor`
and three 2x2 matrices under `ColMajor`. For `det` and `slogdet` the same shape
gives batch shapes `[2]` and `[3]`. For `lu_solve` and `cho_solve` the
right-hand side axes follow the order. No runtime behavior changed; a first
draft of the `lu`, `lu_factor` and `qr` tests passed a six-element vector for a
`[2, 2, 3]` row-major tensor, which `rt::asarray` rejects, and the tests were
corrected to twelve elements.

### Verification of the displayed output

A script compared every `// ` line inside the rustdoc blocks of the 17
docstrings with the string literals of the matching `doc_draft` file. The only
lines that do not appear there are six source comments inside examples
(`cho_solve.md`, `det.md`, `slogdet.md`, `inv.md`, `matrix_power.md`,
`qr.md`), which are not displayed output.

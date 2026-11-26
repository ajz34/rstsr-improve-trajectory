# LU for BLAS devices (2026-11-26)

`rt::linalg::lu`, `rt::linalg::lu_factor` and `rt::linalg::lu_solve` for the
five BLAS/LAPACK device crates (SciPy semantics, `p_indices=True`).

- rstsr: `68f4891` (`main`), branch `261126/blas-lu` — committed on the
  owner's go-ahead as five commits, `0ab8e69` (driver) → `4d47f71` (types,
  traits, composition) → `32aafe3` (entries + device wiring) → `67d59ea`
  (tests + validators) → `b5bf5dd` (docs); 18 files modified, 60 new (10
  sources + 50 tracked symlinks, 10 per device). Not pushed, no PR yet.
  Every commit builds and passes on its own (checked by checking each out).
- rstsr-agents: `skills/lapacke-translation/SKILL.md` §3 gained the
  "info > 0 valid result" exception (D14), also uncommitted.
- environment: `RSTSR_DEV=1`, `--test-threads=1`, BLAS at the pool's thread
  count; OpenBLAS 0.3.32 (system, `lapack`) and 0.3.34 (conda, `lapacke`);
  MKL 2026.1; AOCL 5.3.0; torch conda env for the validators (SciPy 1.18.1).

Files: `GRILL-INIT-PROMPT.md`, `GRILL-R1..R3-QUESTIONS.md` (agent),
`GRILL-R1-ANSWERS.md` (user-owned), `DECISIONS.md` (D1–D23), `PLAN.md`
(B0–B6), this README.

## What landed

| layer | change |
|--|--|
| types | `rstsr-linalg-traits/src/traits_def.rs` `#region lu`: `LuResult<P, L, U>`, `LuFactorResult<LU, Piv>`, tuple `From` both ways (the `(P, L, U)` / `(L, U)` pair from `LuResult<Option<P>, L, U>` panics on the other variant) |
| traits | `LuAPI`, `LuFactorAPI`, `LuSolveAPI` and `lu[_f]`, `lu_factor[_f]`, `lu_solve[_f]` in the three `duplicate_item` tables; prelude exports |
| composition | `rstsr-linalg-traits/src/ref_impl_blas.rs` `#region lu`: `lu_ipiv_to_perm` / `lu_perm_to_ipiv` (unit-tested inverses), per-slice `ref_impl_lu_factor_f` (`GETRF::run_with_info`), `ref_impl_lu_into_f`, `lu_swap_rows` (`?LASWP` by raw strides), `ref_impl_lu_solve_f` (swaps + two `TRSM`) |
| stack walk | `stack.rs`: `solve_stack_enumerated_f` (kernel also receives the batch index); `solve_stack_f` wraps it |
| driver | `rstsr-blas-traits/src/lapack_solve/getrf.rs`: new `GETRF_::run_with_info()` (factors, 0-based pivots, raw `info`); `driver_impl/lapack/solve/getrf.rs` skips the row-major back-transpose only for `info < 0` |
| entries | `rstsr-linalg-traits/src/blas_impl/{lu,lu_factor,lu_solve}.rs`, symlinked as `crates-device/*/src/linalg_auto_impl/<fn>.rs` × 5 |
| linalg tests | `blas_tests_impl/linalg_func/func_{f64,c64}/{lu,lu_factor,lu_solve}.rs` × 5: 32 tests (f64 9 + 8 + 8, c64 2 + 2 + 3) |
| driver test | `blas_tests_impl/driver_impl/f64/getrf.rs` × 5: layout matrix (6 layouts × 2 device orders × 6 shapes, `NaN` padding, in-place + padding integrity), singular, zero-size |
| validators | `func_validation_{f64,c64}.py`: `# ### lu`, `# ### lu_factor`, `# ### lu_solve` sections |
| docs | rustdoc on the two structs and the three entry files; one "DeviceFaer backend notes" bullet in `rstsr/src/docs/cheatsheet_linalg.md`; a note in `array_api_standard_extension.md` |

## Results (2026-11-26, 1-thread BLAS)

| suite | OpenBLAS `lapack` | OpenBLAS `lapacke` | MKL `lapack` | MKL `lapacke` | AOCL |
|--|--|--|--|--|--|
| `tests_driver_impl` | 94 ok, 24.2 s | 94 ok, 24.1 s | 4 LU ok | 4 LU ok | 4 LU ok |
| `tests_linalg_func` | 136 ok, 32.7 s | 136 ok, 31.8 s | 32 LU ok, 2.1 s | 32 LU ok, 2.1 s | 32 LU ok, 2.2 s |
| `tests_zero_size` | 26 ok | 26 ok | — | — | — |

The LU subset of `tests_linalg_func` takes about 2.2 s on every library (32
tests; the fingerprints are the only 1024-size calls). Before this work the suites had
91 / 104 / 26 tests.

- `cargo clippy --all-targets -- -D warnings`: clean for `rstsr-blas-traits`,
  `rstsr-linalg-traits`, `rstsr-openblas`, `rstsr-mkl` and `rstsr` (linalg).
- `cargo fmt --all -- --check`: clean.
- `cargo doc --no-deps`: `rstsr --features linalg` warning-free;
  `rstsr-linalg-traits` has one **pre-existing** warning (`pinv` doc link,
  `traits_def.rs:338`), untouched.
- `cargo test -p rstsr --features linalg`: all green (cheats-sheet 12 + 13).
- `cargo check --all-targets`: BLIS, KML, AOCL, and OpenBLAS `ilp64`.
- Python validators: both exit 0 (5.4 s / 9.3 s).
- Known pre-existing failure not touched: MKL `lapacke`
  `driver_impl::f64::gelsd::test_dgelsd_relations` (outside the LU filter).

AOCL now runs tests, not only `cargo check`: `AOCL_ROOT=~/aocl/5.3.0/gcc/MT`
plus `LD_LIBRARY_PATH=$AOCL_ROOT/lib_LP64` (the test binaries need
`libaoclutils.so` from there).

## Deviations from DECISIONS / PLAN

- **D16, nested SciPy form.** The first implementation offered only the flat
  `(lu, piv, b[, FlagTrans])` tuples and missed `((lu, piv), b[, FlagTrans])`
  found again while re-reading D16 at close-out. Added as generic delegation
  impls (nested tuple → flat tuple), together with the `lu_factor` result
  itself, by value `(lu_factor(a), b)` and by reference `(&factors, b)`.
- **D18, row counts.** Read-only-`b` table: 14 rows instead of 8 (the six
  combinations of owned `lu` / `piv` with a read-only `b`, so that
  `lu_solve((lu_factor(&a), &b))` compiles — the factors are only read).
  Consumed-`b` table: 32 rows. `lu` / `piv` as `TensorMut` with a read-only
  `b` is still not offered (the `solve_*` precedent).
- **D17, work buffer.** An off-order mutable `b` is solved in the contiguous
  buffer that `overwritable_convert_with_order` makes and written back by
  `clone_to_mut`; the first version ignored that buffer (matched the wrong
  field of `ToBeCloned`) and let `TRSM` convert again — correct, one copy
  more.
- **D20, driver test.** The in-place part (mutable view of every layout,
  factors land in the buffer, `NaN` padding untouched) was added at
  close-out; a reversed-axes mutable view covers the transposed case.
- **D13.** `GETRF_::run()` still reports a singular matrix as
  `InvalidValue` (`info = k`); the driver test asserts it, `lu` /
  `lu_factor` go through `run_with_info`.

## Gotchas

- `TensorView::raw()` / `TensorMut::raw_mut()` return the **parent** buffer;
  index 0 is not the view's first element. Fill sliced outputs through
  `IterLayout` offsets or `assign_f` (see
  `../.claude/memory/rstsr-tensor-view-raw-pitfalls.md`).
- `TensorMutable::ToBeCloned(view, buffer)`: `view()` exposes the *buffer*,
  `clone_to_mut()` copies it into the view.
- The same bytes with the other layout flag are another logical matrix (hit
  again in `test_lu_factor_batch`; use the flag of the reference).
- Next to a stacked factor, a 2-D `b` is the vector form; broadcasting needs
  explicit size-1 batch axes.
- `c64::Complex` has no `zero()` / `one()` / scalar `abs()` without
  `num::ComplexFloat` (not re-exported by `num`): use `Complex::new`,
  `.norm()`, the `.re` / `.im` fields.
- `clippy --all-targets` stops at the first failing test target; fix
  `tests_linalg_func` lints before those of `tests_driver_impl` show.
- rustfmt follows the device symlinks and reorders `mod` lines
  alphabetically (`lstsq` before `lu`); `duplicate_item` tables are not
  formatted — generate them.

## Open

- Push to the fork remote `ajz34` and open the PR against `RESTGroup/rstsr`:
  on instruction (D23).
- `det` / `slogdet` / `inv` error on a singular matrix (pre-existing NumPy
  divergence, out of scope here).
- faer `lu` (faer 0.24.4 `partial_piv_lu`) and the permutation-matrix form
  are possible follow-ups (D1, D2).

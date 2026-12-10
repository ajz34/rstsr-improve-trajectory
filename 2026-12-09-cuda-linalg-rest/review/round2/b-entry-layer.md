# Reviewer B — entry layer (`func_impl/`) round 2

Scope: `crates-device/rstsr-cuda/src/linalg/func_impl/**` (17 entries / 16 files),
`src/linalg/ref_impl_blas.rs`, the `lapack_{eigh,qr,solve,svd}/**` builders they call,
`src/linalg/{info,layout,poison,mod}.rs`, `src/linalg/doc.md` (behavior-describing parts),
and the CPU twins in `rstsr-linalg-traits/src/{blas_impl,ref_impl_blas.rs}` /
`rstsr-blas-traits/driver_impl/lapack/**`. Prior findings re-evaluated: R-1, R-5, R-6,
R-11, R-14, R-22 (entry-visible ordering), R-23 (entry-visible pivot write-back), R-33.
All line numbers are HEAD `b5680199`.

Method / honesty: static analysis only — the repo is read-only for this reviewer and
cargo/GPU runs belong to the lead. Verdicts below are "confirmed (read)" unless marked
otherwise; the only runtime evidence used is the lead's round-2 gate logs
(`lead/gates-run.log`, `lead/gates/*.log`), which are quoted where they carry a test.
Round 1's exhaustive 17-entry statement-by-statement twin comparison is not re-done here;
where the post-review commits touched an entry I re-read it and its callee.

---

### B1 — `gesv_work`'s hoisted `ldb >= nrhs` rejects valid column-major solves with a wide right-hand side
- file:line (HEAD b5680199): `crates-device/rstsr-cuda/src/driver_impl/cusolver/solve/gesv.rs:54-56`
- category: correctness
- severity: medium
- confidence: confirmed (read)
- prior: new (regression from the R-22 fix, `0735ccd4`)
- evidence: `0735ccd4` moved both leading-dimension checks out of the `RowMajor` arm and
  before `match order`:
  ```rust
  // the CPU thunk checks both leading dimensions before anything runs
  rstsr_assert!(lda >= n, InvalidLayout, "Lapack GESV: illegal leading dimension of A (Fortran argument 4)")?;
  rstsr_assert!(ldb >= nrhs, InvalidLayout, "Lapack GESV: illegal leading dimension of B (Fortran argument 7)")?;
  match order {
  ```
  Pre-fix (`0735ccd4^`) the `ldb >= nrhs` assert sat inside the `RowMajor` arm only, which
  matches the CPU thunk: `rstsr-blas-traits/driver_impl/lapack/solve/gesv.rs:33-44` checks
  `lda < n` → `-4` and `ldb < nrhs` → `-7` in its `RowMajor` arm only; its `ColMajor` arm
  (`:28-31`) passes the operands straight to `?gesv`. The Fortran contract for
  `DGESV`/`SGESV` is `LDA >= max(1,N)` and `LDB >= max(1,N)` in both orders — `LDB` is the
  column length, not the RHS count. The entry computes `ldb` as
  `b.view().testify_ld(order, "B")?` (`src/linalg/lapack_solve/gesv.rs:96-103`), and for a
  tight F-contiguous `[n, nrhs]` operand `ld_col` returns `n` (column stride = `nrow`;
  `rstsr-core/src/tensor/tensor2_impl.rs:57-73`). Concretely: `n = 2`, `nrhs = 3` F-contiguous
  `b` → `ldb = 2`, assert `2 >= 3` fails. The `RowMajor` half of the hoisted assert is
  redundant (`ld_row >= ncol = nrhs` by construction of `testify_ld`), so the hoist only ever
  changes the `ColMajor` behavior — it makes a check that can never fire fire.
  The builder takes its order from `b` (`src/linalg/lapack_solve/gesv.rs:78-80`:
  `let mut b = overwritable_convert(b)?; let order = get_output_order(&[], &[(b.c_prefer(),
  b.f_prefer())], device.default_order()); let mut a = overwritable_convert_with_order(a, order)?;`),
  and the entry hands it `b` in the device order: `solve_stack_enumerated_f` allocates the
  immutable-`b` solution with `zeros_f((plan.out_shape(order), device))` and converts a
  mutable `b` with `overwritable_convert_with_order(b, order)`, both under
  `order = device.default_order()` (`func_impl/solve_general.rs:50-52`). So on any
  ColMajor-default CUDA device `rt::linalg::solve_general((a, b))` with `nrhs > n` now errors
  although the system is well-formed; a direct `DGESV` builder call with an F-prefer `b` on a
  RowMajor device reaches the same arm.
- why wrong / impact: valid documented configurations are rejected with `InvalidLayout`
  ("Lapack GESV: illegal leading dimension of B (Fortran argument 7)"), where the CPU
  device solves the same system; this is a behavior regression introduced by the round-1
  fix pass, on the very code path (`RowMajor` bridge check placement) R-22 asked to repair.
  No silent wrong numbers, but a wide RHS (`nrhs > n`) is exactly the case the check was
  supposed to keep working. It is uncaught by the gates: no test in the corpus uses
  `nrhs > n` (shared `func_f64/solve_general.rs` uses 1024×512, 5×3; the faer-only
  `test_solve_general_nd_colmajor` uses 4×4 with 4×2), and the CUDA corpus has no
  `test_solve_general_nd_col_major` variant at all, so the ColMajor entry path is not
  exercised with any `nrhs`.
- fix (if warranted): make the `LDB` requirement order-dependent while keeping the hoist, e.g.
  `let ldb_min = match order { RowMajor => nrhs, ColMajor => n.max(1) };` and assert
  `ldb >= ldb_min`; `lda >= n` is valid in both orders (`ld_row >= ncol = n`,
  `ld_col >= nrow = n`) and can stay hoisted. Add a `n × k` with `k > n` case for both
  orders (and a CUDA `_nd` col-major twin) to `func_f64/solve_general.rs`.
- verify: on GPU (or by inspection after the patch): `dev.set_default_order(ColMajor);
  a = 2×2 F, b = 2×3 F; solve_general((a, b))` — currently `Err(InvalidLayout)`; after the
  fix it must equal `dev.set_default_order(RowMajor)` result and the CPU result.

### B2 — `doc.md` still says `getri` uploads the identity from the host
- file:line (HEAD b5680199): `crates-device/rstsr-cuda/src/linalg/doc.md:61, 191, 203-204`
- category: docs
- severity: low
- confidence: confirmed (read)
- prior: new (documentation claim invalidated by the R-11 fix, `0735ccd4`)
- evidence: the three passages describe the pre-fix transfer:
  `:61` "`getri` inverts by solving `A X = I` against an *uploaded* identity",
  `:191` "`getri` adds one H2D upload (the `n x n` identity) and one `relayout2d` launch",
  `:203-204` "the factor `?getrf` already produced, with its identity upload and `relayout2d`
  write-back". At HEAD the identity is built on the device:
  `fn identity<T>(device, n) -> Result<...> { Ok(eye_f((n, device))?.into_dim::<Ix2>()) }`
  (`src/driver_impl/cusolver/solve/getri.rs:31-35`, called at `:58`), `EyeAPI` is
  `zeros_impl` + a diagonal `fill` (`rstsr-core/src/tensor/creation.rs:925-938`,
  `crates-device/rstsr-cuda/src/creation.rs:76-80` — alloc + memset, no H2D), and
  `h2d_full` is no longer imported by `getri.rs` (it still exists in `transfer.rs` for
  `set_index` and tests). There is no host transfer and no host wait on this path; the
  identity, the factor, and the solve are all stream-ordered.
- why wrong / impact: `doc.md` is the entry layer's only account of the host-transfer
  policy and of per-call launch counts (the surrounding paragraph counts launches); it now
  claims a transfer that no longer exists and, read with R-11, misstates the cost that
  motivated removing it. Nothing crashes; users and the ADR/skill corpus are misled about
  the no-read-back policy.
- fix (if warranted): say "an `n × n` identity built on the device (no host upload)" in all
  three places, and adjust the launch count (the `memset`/`fill` pair is two device ops
  where one H2D used to be).
- verify: `grep -n "upload" src/linalg/doc.md` after the edit (the three getri mentions should
  be gone); compare with `getri.rs`'s imports (`h2d_full` absent).

---

## Prior findings re-evaluated

| prior | verdict | evidence at HEAD |
|---|---|---|
| R-1 (det/slogdet batch staging wrong on ColMajor) | **FIXED_CORRECT** | `func_impl/det.rs:50-64` now writes into a batch-shaped `IxD` output through `StackLayout::new(out.layout(), 0, order)` + `stack_slice_at_mut`; `src/linalg/ref_impl_blas.rs:485-520` is the same for `slogdet`'s `(sign, logabsdet)`. The pre-fix `out.i_mut(i)` flat staging + `into_shape_f(batch_shape)` reorder was the bug; both stacks now enumerate the same logical batch and `assign_f` places slot `i` logically. 0-d batch (`inner_ndim = 0`, `ColMajor`) and zero-size batch take the `dim_split_at(0)` path added in `796ee409`. Meaningful new test: `func_f64/det.rs::test_det_nd_batch_axes` builds a 2-D batch `[2,3]`, distinct determinants `1 + 10k`, both device orders, and asserts slot `(i,j)`; same for slogdet; both ran green on CUDA and OpenBLAS in `lead/gates/*.log`. |
| R-5 (per-output info reports) | **FIXED_CORRECT** | `lapack_svd/gesvd.rs:171-179` reports `s`, then `u`, then `vt`, and excludes `a` with the stated reason ("`a` is only the caller's scratch and is not returned"); `lapack_solve/gesv.rs:109-112` reports `a` then `b`; `lapack_solve/sysv.rs` already reported both; `lapack_qr/geqrf.rs:86-87` now documents the decision for `tau` ("`?geqrf` defines only `info < 0` ... so `tau` has no separate report"), which is correct LAPACK (a positive `info` is not a GEQRF failure class) — the one residual, an `info < 0` (argument) leaving `tau` uninitialized under the default policy, is unreachable through the entries' host checks (`lda`/`ldb`/`f` are asserted before the call). The write-back rules line up with the fills: RowMajor bridges cancel their write-back on failed `info`, so `report` is what makes the returned operand NaN; the wide-Xgesvd relay is unconditional but the builder's report fills `u`/`vt` afterwards. |
| R-6 (missing `with_slice_index` per slice) | **FIXED_CORRECT** | Every entry that can put a failure in an info-bearing callee wraps it: `det.rs:60`, `ref_impl_blas.rs:495` (slogdet n-D), `inv.rs:53`, `lu.rs:77`, `lu_factor.rs:64`, `ldl.rs:94`, `pinv.rs:60`, `qr.rs:58`, `svd.rs:54`, `svdvals.rs:43`, `solve_general.rs:53`, `solve_symmetric.rs:83` (+ the first-wave `cholesky/cho_factor/eigh/eigvalsh`). The remaining entries (`lu_solve`, `solve_triangular`, `cho_solve`, `norm`, `matrix_rank`) call no info-bearing builder themselves (`matrix_rank` inherits it from `svdvals`, `norm`'s 2/nuclear from `svdvals`) — the doc's claim `doc.md:267-277` is accurate. New tests `stacked_singular_getrf_reports_its_slot` (`test_linalg_entries.rs:1176`, asserts `slice == 2` for det/slogdet/inv), `stacked_singular_getrf_check_info_names_its_slot` (`:1230`, names "slice 2"), `stacked_singular_gesv_reports_its_slot` (`:1288`) and `stacked_singular_sysv_reports_its_slot` (`:1328`), all green in the lead's gates. `test_statement_parity`'s stripping of the wrapper now has a per-pair exception list that names each wrapped call, so an omission in a future twin is visible. |
| R-11 (getri host `vec!` + `h2d_full` blocking sync) | **FIXED_CORRECT** | `driver_impl/cusolver/solve/getri.rs:31-35` builds the `n × n` identity with `eye_f` (device alloc + fill), called at `:58`; the `h2d_full` import is gone from the file (`transfer.rs` keeps the helper for `set_index`/tests). The identity is symmetric, so a C-ordered `eye_f` read as a tight column-major operand is the same matrix — the `ColMajor` arm's `getrs_solve(..., b.as_mut_ptr(), ldb = n)` and the `relayout2d` back-copy remain correct for both device orders; `n == 0` returns before the identity in the entry (`lapack_solve/getri.rs:78`). No host wait remains anywhere in the inverse. See B2 for the now-stale doc. |
| R-14 (false advertised-vs-actual doc claims) | **FIXED_INCOMPLETE** | Fixed: `lib.rs` capability table now lists `matrix_power` for `f32/f64/c32/c64` (the "real-typed only" claim in both spots is gone); `linalg/layout.rs:9-12` now states the write-back rule correctly ("runs unless the slot's rule calls the value a failure (for `?sytrf`/`?hetrf`, only a negative `info`)"); `reduce_ops.rs:537-542` and `:362-366` now describe the complex `var`/`std` and dtype-generic `sum` (the `T: CudaDType + CudaReal` bounds are gone in `0735ccd4`, so the old doc/policy mismatch is closed); `doc.md:305-306` now says solve_general's singular slice "raises (or fills NaN under the default policy)". Still open, same class: `func_impl/matrix_power.rs:15-18` "A singular base with `n < 0` **errors** (`InvalidValue` from the `GETRF` factorization behind `inv`)" — at HEAD it returns `Ok` with a NaN-filled slot and a poison record under the default policy (the CPU twin's identical sentence is true there because the CPU propagates the error), `doc.md:307-308` "refuses a negative power of a singular slice" (same falsehood), and `func_impl/det.rs:12-13` / `func_impl/slogdet.rs:13-14` "A singular slice fails with the factorization's `info`, as on the CPU" (the device returns `Ok` + NaN + record by default; the CPU returns `Err`). The remaining sentences are the only `as on the CPU`-style claims in `func_impl/` that are not policy-aware (the cholesky/cho_factor/eigh entries all spell out raise-or-NaN). |
| R-22 (A-then-B write order, early ldb check, wide-Xgesvd declaration) | **FIXED_INCOMPLETE** | Both write orders now match the CPU thunk: `solve/gesv.rs:108-118` and `solve/sysv.rs:162-170` unpack `A` then `B`, with an `else` branch that still writes `A` back for `nrhs == 0` (new driver tests `zero_right_hand_sides_factor_only`); the wide path is now declared in `driver_impl/cusolver/svd/xgesvd.rs:336-340`. But the "move the ldb check before the factorization" part was implemented by hoisting it out of the `RowMajor` arm unconditionally, which is wrong for `ColMajor` — see B1. Verdict stays FIXED_INCOMPLETE because of that regression, not because the ordering work was wrong. |
| R-23 (pivots "written through" vs `*ipiv =` replacement) | **FIXED_CORRECT** | All four sites use `ipiv.assign_f(&narrowed)`: `solve/gesv.rs:146`, `solve/sysv.rs:93`, `solve/sytrf.rs:236`, `solve/xgetrf.rs:213`, each after `let narrowed = pivots.view().astype::<i32>().into_owned();`. The seam contract ("the caller's `ipiv` is written through") now holds even if the caller's tensor is a view; the cost is one extra copy kernel per call, negligible against the factorization. `xgetrf`/`sytrf`'s leading-dimension checks remain `RowMajor`-gated (`xgetrf.rs:162`, `sytrf.rs:203`), i.e. the `ldb`-style hoist was not repeated there. |
| R-33 (0×0 / zero-size cells) | **FIXED_CORRECT** | New `tests/entry_develop/test_linalg_entries.rs:1366` `empty_systems_take_the_early_returns` covers `0×0` det (`= 1`), slogdet (`sign = 1`, `log = 0`), inv/ldl/solve_general/solve_symmetric shapes, and empty batch shapes for det/slogdet/inv/solve, asserting no poison record (`poisoned_f(...).is_none()`); it is green in `lead/gates/cuda_entry_develop.log` (line 164). The code paths it exercises are real early returns, not incidental: `ref_impl_det_f` `n == 0` → `fill(T::one())` (`ref_impl_blas.rs:411-420`), `?getrf`/`?getri` `k/n == 0`, `?gesvd` `minmn == 0` → `eye_f((u0, u1, 0, order, device))` (`lapack_svd/gesvd.rs:114-124`), `?geqrf` `k == 0`, and the zero-RHS solves. The n-D empty batch only ever reaches `stack.len() == 0` loops. |

## New findings

| id | title | category | severity | confidence |
|---|---|---|---|---|
| B1 | `gesv_work`'s hoisted `ldb >= nrhs` rejects valid ColMajor solves with `nrhs > n` | correctness | medium | confirmed (read) |
| B2 | `doc.md` still claims `getri` uploads its identity from the host | docs | low | confirmed (read) |

## Checked, no finding

- **R-1 staging re-derivation** (both device orders): input buffer offsets under `ColMajor` are
  `n²·` the output-slot offsets (batch = leading axes) and identical under `RowMajor`
  (batch = trailing axes); `stack_slice_at_mut` and `stack_slice_at` enumerate the same
  `batch_shape` order, so slot `i` of the value and slot `i` of the output are the same
  logical matrix; 0-d and zero-size batches take the `inner_ndim == 0` guard; a 0-d
  `Output` is returned for 2-D input on both orders (`StackLayout::new(..., 0, ...)` with
  the `ColMajor` `dim_split_at(0)` path).
- **The two new shared batch tests are meaningful**, not tautological: distinct per-slot
  determinants and a 2-D batch catch a transposed slot mapping; both ran on CUDA and
  OpenBLAS in `lead/gates/*.log`.
- **`with_slice_index` mechanics**: the thread-local is read host-side by the report that
  builds the poison kernel's `slice` argument, so enclosing the *per-slice call* (not the
  loop) is correct; the `Restore` guard resets it on early `?`; the record stores the slice as a plain value, so the new assertions on `poison.slice` are sufficient. No entry that lacks the wrapper can report a
  failure (inventory above).
- **gesvd per-output report with cancelled write-backs**: for `RowMajor` the driver packs,
  and unpacks only on `info == 0`, so a failed `u`/`vt`/`s` slice is uninitialized when
  `report` fills it with NaN — this makes the policy true for SVD rather than merely
  documented; `compute_uv == false` (`svdvals`) passes `None` for `u`/`vt` and reports only
  `s`. `superb` stays zero-filled (cuSOLVER has no superb) — declared substitution, not a
  policy output and not exposed by the entry.
- **gesv/sysv A-then-B + zero-RHS**: both arms and both solve entries now write `A` before
  `B`; the `nrhs == 0` branches write `A` only; `ldb` is synthesized as `1` (RowMajor) /
  `n.max(1)` (ColMajor) for `nrhs == 0`, so the CPU's "factor-only, `B` untouched" rule is met without touching `B`; new driver tests cover it.
- **getri identity** details beyond R-11: `eye_f` uses `T::one()` (works for complex), the
  `ColMajor` `ldb = n` reading of a C-ordered identity is exact because the identity is
  symmetric, and there is no host wait left to reintroduce the `-4`/`-7` divergence.
- **matrix_power negative path**: `n < 0` converts once and calls `blas_impl_inv_f` on the
  per-slice view (so the inv poison record carries the right index), then `matmul_with_mode_f`
  with `n.unsigned_abs()`; `power_of` is identical to the CPU twin; `n == 0` uses a
  device `eye_f` per slice. Only the doc (R-14) is wrong, not the behavior.
- **`solve_stack_f` vs `solve_stack_enumerated_f`**: the former is a one-line wrapper over the
  latter with `|_, a, b|`, so the CPU twin and the device entry run the same enumeration and
  broadcast length; no semantic drift from using the enumerated form for the index.
- **svd wide relay re-derivation**: `Xgesvd` refuses `m < n`, so the driver conjugates-transposes
  to `[n, m]`, swaps jobs, and relays `U = (VT')ᴴ`, `VT = (U')ᴴ`; per-slice `m × m`/`m × k`
  and `n × n`/`k × n` shapes line up for both `full_matrices` values; the relay is
  `assign_f` (logical), so the `RowMajor` output layout is preserved; the builder's `s`/`u`/`vt`
  reports then fill any failed slice.
- **0×0 through SVD/QR paths** (not in R-33's new test but code-checked): `?gesvd` `minmn == 0`
  never calls the driver and produces the correct `m×0 / 0×n` factors; `?geqrf` `k == 0`;
  `pinv` `n × m` via a `k == 0` GEMM; `pinv`'s host rank take-while sees an empty `s`.
- **empty batch through the solves**: `solve_stack_enumerated_f` allocates
  `plan.out_shape(order)` (`[0, ...]`) and loops zero times; `broadcast` keeps the batch shape;
  `det/slogdet` likewise return empty tensors without a driver call.
- **matrix_rank host mask read**: offsets come from `s_stack.slice_layout(i).offset()` and the
  per-slice `k` axis has stride 1 under both device orders (C-order `s` for `RowMajor`,
  F-order `s` for `ColMajor`), so `mask_host[offset + j]` is in-bounds and slot-correct; this
  area is untouched by the fix commits.
- **lu/lu_factor/lu_solve/qr/svdvals/pinv/norm/cho_solve/solve_triangular entries**: re-read;
  the fixes only wrapped the per-slice calls (or touched the callee's reports), and the
  doc/policy statements there are raise-or-NaN aware. No new finding.
- **Not re-derived**: the full 17-entry statement twins (round 1 did it; the fix commits touch
  no algorithm), and no runtime repro (cargo/GPU held by the lead). B1's failure is derived
  from `ld`/`testify_ld` semantics and the entry's order selection, not from a run — the
  suggested test is the cheapest confirmation.

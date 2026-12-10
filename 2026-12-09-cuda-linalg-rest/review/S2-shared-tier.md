# S2 — shared tier review

Scope: the device-neutral shared layer of `261209/cuda-linalg-rest` — the CPU row-major bridge
(`driver_impl/lapack/**` + `driver_impl/lapacke/eig/{geev,ggev}.rs`, `native_impl/cpu_serial/transpose.rs`),
the `blas_tests_impl/linalg_func/**` refactor, the `DeviceChangeAPI` conversion files, `stack.rs`,
`rstsr-linalg-traits/src/ref_impl_blas.rs`, and the device `crates-device/rstsr-cuda/src/linalg/ref_impl_blas.rs`
twins (content side of lead `L-3`).

Method: diff hunks first, then the full HEAD file and its callers; before/after via
`git show 9d01ef62:<path>`. No `cargo` run in this sub-review (gates in `lead/gates/` are taken as
green); every verdict below is from reading. Spot-checked CPU sites against their
`Layout::new_unchecked([rows, cols], [ld, 1], 0)`, not all 80 (S1 cross-checked 80/80; I agree on
the ones I re-derived).

Verdicts: **S1-4** and **S1-5** confirmed; **L-3**'s mechanical claim confirmed but its content
implication not (no undeclared semantic divergence found); **L-5** confirmed. New findings are
all low; the shared tier is otherwise in good shape.

## Findings

### S2-1 — CUDA's solve oracles are still `None` after the branch implemented both solves
- `crates-device/rstsr-cuda/tests/linalg_func/func_f64/mod.rs:59-73` (`general_solve_oracle`,
  `symmetric_solve_oracle`), `crates-device/rstsr-cuda/tests/linalg_func/func_c64/mod.rs:73-80`
  (`general_solve_oracle`)
- category: tests · severity: low (coverage) · confidence: confirmed
- Evidence:
  ```rust
  /// CUDA has no general (or symmetric) solve: `None` leaves the residual as
  /// the check.
  pub(crate) fn general_solve_oracle(..) -> Option<Tensor<f64, DeviceBLAS, IxD>> { None }
  pub(crate) fn symmetric_solve_oracle(..) -> Option<Tensor<f64, DeviceBLAS, IxD>> { None }
  ```
  against `crates-device/rstsr-cuda/src/linalg/func_impl/{solve_general,solve_symmetric}.rs`,
  listed as compiled entries at `crates-device/rstsr-cuda/tests/linalg_func/func_f64/mod.rs:33-34`
  and promised by `PLAN.md` §5 ("the entries CUDA implements"). The shared bodies guard the
  cross-entry assertion with `if let Some(_)`: `func_f64/lu_solve.rs:106,176`,
  `func_f64/cho_solve.rs:142,145,183,217`, `func_c64/lu_solve.rs:66,101`,
  `func_c64/cho_solve.rs:117,154,189`.
- Why it matters: on the device the `lu_solve`/`cho_solve` tests only check residuals; the CPU
  additionally pins the result to `solve_general`/`solve_symmetric`. The comment's premise is
  false at HEAD, and a divergence between the newly landed `gesv`/`sysv` twins and their
  factorization+solve twins would not be caught by the shared body. This is lead **L-5** (stale
  hook), here confirmed with the line evidence and the extra `symmetric_solve_oracle`.
- Fix: return `Some(rt::linalg::solve_general((a, b)))` and
  `Some(rt::linalg::solve_symmetric((a, b)))` (f64; the c64 `general_solve_oracle` too), or delete
  the hooks and state the coverage decision. The f64 symmetric one is safe on every toolkit
  (real path is legacy `SYTRF`; D16 only gates the complex Hermitian arms).
- Verify: uncomment/implement and run the CUDA `lu_solve`/`cho_solve` suites (`RSTSR_DEV=1`,
  `--test-threads=1`); expect the same tolerances the CPU uses (`1e-12`).

### S2-2 — Two CPU assertions were relaxed by the device-neutral test refactor
- `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/matrix_power.rs:276-281` and
  `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_c64/ldl.rs:177-194`
- category: tests · severity: low · confidence: confirmed
- Evidence (both are main → HEAD):
  ```rust
  // main, matrix_power.rs
  assert_ne!(&b.raw()[4..8], &[1.0f64, 2.0, 2.0, 4.0][..], "the singular slice is overwritten");
  // HEAD: gone; the comment now reads "the failing slice is unspecified"
  ```
  ```rust
  // main, c64 ldl.rs: the factorization of the complex-diagonal input equalled the real-diagonal one
  assert!(rt::allclose(result.lu.view(), reference.lu.view(), Some(1e-14)), "lu, complex diagonal ignored");
  assert!(rt::allclose(result.d.view(), reference.d.view(), Some(1e-14)), "d, complex diagonal ignored");
  assert_eq!(result.perm.raw().to_vec(), reference.perm.raw().to_vec(), "perm, complex diagonal ignored");
  // HEAD: replaced by a reconstruction of `real_diag` plus check_ldl; pivot order no longer asserted
  ```
- Why it matters: neither is a behaviour change — `raising_device` is the identity on the CPU and
  the CPU still leaves LU factors in the failing slice — so both old assertions still pass at
  HEAD. They are silently lost CPU checks. The `ldl` one is defensible (a backend may read the
  dropped imaginary diagonal when choosing interchanges, and the reconstruction still proves the
  value is dropped); the `matrix_power` one only claims the failing slice is "unspecified" for a
  *memory* device's poison fill, which is a policy the shared body could pass as a flag instead.
- Fix: keep the CPU assertions behind a per-device constant (the `storage_id`/`raising_device`
  pattern) — e.g. a `const DESTRUCTIVE_FAIL_IS_NAN: bool` — or state in the test comment that the
  CPU check was dropped, so a future reader does not read it as covered.
- Verify: on OpenBLAS both old assertions pass at HEAD; adding the flag restores them.

### S2-3 — The new `DeviceChangeAPI` doc gives a reason the code does not support
- `rstsr-core/src/storage/conversion.rs:3-9`
- category: docs · severity: low · confidence: confirmed
- Evidence:
  ```rust
  /// An impl states its storage bound in projection form
  /// (`R: DataCloneAPI<Data = <Self as DeviceRawAPI<T>>::Raw>`): device-generic
  /// code can only discharge that spelling, so naming the concrete buffer type
  /// there makes the impl unreachable outside a concrete-device context.
  ```
  The trait itself already carries `R: DataAPI<Data = Self::Raw>` (line 14), so a valid impl's
  data type is *forced* to `Self::Raw` in either spelling; and an impl's where-clause is checked
  when the impl is selected, i.e. with `Self` already concrete. Every changed impl resolves the
  projection to exactly the old literal: `<DeviceCpuSerial|DeviceFaer|DeviceOpenBLAS …>::Raw =
  Vec<T>`, `<DeviceCuda>::Raw = CudaBuffer<T>`, `<DeviceCudaPinned>::Raw = PinnedBuffer<T>`
  (checked all 15 lines in `crates-device/rstsr-cuda/src/{conversion.rs,pinned/conversion.rs}`,
  `rstsr-core/src/device_{cpu_serial,faer}/conversion.rs`,
  `rstsr-blas-traits/device_impl/conversion.rs`; each is `<Self as …>::Raw`, none is `<BOut as
  …>::Raw`). S1 and S3 independently called the change a no-op.
- Why it matters: the bound change is fine (arguably clearer), but the note teaches a false rule;
  the real constraint is the supertrait, and the macro still hard-codes `ReprTo = DataRef<'a,
  Vec<T>>`, so it cannot support a non-`Vec` BOut anyway.
- Fix: "the trait's `R: DataAPI<Data = Self::Raw>` forces the buffer type; the projection keeps
  the impl spelled against the trait rather than one concrete device's buffer."
- Verify: none needed (type-level).

### S2-4 — The `inner_ndim == 0` fix was applied to `stack_split_layout` but not to its faer twin
- `rstsr-linalg-traits/src/stack.rs:46-56` (fixed; test `421-431`) vs
  `rstsr-linalg-traits/src/faer_impl/batch.rs:49-58` (`split_inner`, still `RowMajor =>
  layout.dim_split_at(-axis)`)
- category: correctness (latent) / standards · severity: low · confidence: confirmed
- Evidence: the two functions are copies of the same rule; the branch adds the
  `RowMajor if inner_ndim == 0 => dim_split_at(ndim)` guard and a unit test asserting the
  property only for the shared copy. `split_inner` still produces `inner = all axes, batch = []`
  for `inner_ndim == 0` under `RowMajor`.
- Why it matters: every current caller of `split_inner` passes `2` (or `inner_ndim` from the
  caller's `out` shape, which the faer entries pass as 1/2), so it is latent today; but the
  branch has now documented a contract that the twin violates, and the next caller with a
  0-inner output (the exact bug the shared fix repairs for CUDA `matrix_rank`, see below) will
  reproduce it on the faer entries only. (S3 noted the same duplicate as pre-existing.)
- Fix: delete `split_inner`/`batch_parts` in favour of `stack_split_layout`/`StackLayout`, or
  copy the guard; add the same test beside it.
- Verify: `StackLayout`-based `matrix_rank` on a `[3,4,4]` faer input exercises the 0-inner path
  (the shared body's `test_matrix_rank_nd`); a faer `out_stack` with inner 0 would fail today.

## Prior findings re-evaluated

- **S1-4 — converted `geev`/`ggev` slices trip `unpack_real_eigvecs`'s length assert.** Confirmed
  by reading: `operand_slice_mut(vl, n, n, ldvl)` gives `(n−1)·ldvl + n`, the callee asserts
  `out.len() >= n·ldvl` (`rstsr-blas-traits/src/util/util_eig.rs:36-38`); `n>0, ldvl>n` panics,
  `ldvl==n` (the safe builders' `[n,n]` fresh output, `lapack_eig/geev.rs:76-86`) and `n==0` are
  fine. Same at `lapack/eig/ggev.rs:324,327` and `lapacke/eig/{geev,ggev}.rs`; the callee
  only indexes up to `(n−1)·ldv + (n−1)`, so relaxing the assert (or passing the extent) is the
  right fix. Reachable only through the `pub` driver trait, not the builder → I would keep the
  severity at medium−/low+ rather than medium.
- **S1-5 — the row-major bridge refuses > 2 097 120 rows.** Confirmed, including the stale
  sentence ("every LAPACK operand of this tier is square") at
  `crates-device/rstsr-cuda/src/kernels/transpose.rs:57-59`: `getrf`/`geqrf`/`gesvd` now bridge
  `[m,n]` through `relayout2d`, whose `grid.y` cap (`65535 × 32`) refuses a taller row-major
  operand with `InvalidLayout`. It is a clean, explicit refusal (no truncation), so the impact is
  an out-of-memory-class edge (4 M rows × a few columns); severity medium is defensible but this
  is low for a dense-use branch.
- **L-3 (content side) — the statement-parity ratchet does not cover `ref_impl_blas.rs`.** The
  mechanical claim is confirmed: `crates-device/rstsr-cuda/tests/entry_develop/test_statement_parity.rs`
  has no `ref_impl_blas` pair (its `PAIRS` are `blas_impl/*` ↔ `func_impl/*`). The content risk
  does not materialize: I compared all 20 `pub fn`s of
  `crates-device/rstsr-cuda/src/linalg/ref_impl_blas.rs` with their CPU namesakes. Textually
  different, semantically identical: `cholesky_f`, `cho_factor_f`, `cho_solve_f`,
  `solve_triangular_f`, `solve_general_f`, `solve_symmetric_f`, `inv_f`, `lu_factor_f` (drops the
  third `info` return; every CPU caller discards it), `lu_into_f`, `lu_solve_f`,
  `slogdet_nd_f`, `qr_simple_f` (only the `_ => rstsr_invalid!(mode)` arm for the non-exhaustive
  enum). Declared device differences, all stated in the body doc or the plan: the `eigh` split
  into standard/generalized with the `"ev"`/`"gv"` forms refused (doc), `det_f` device-only with
  the same `sign·exp(logabs)` math as CPU `blas_impl_det_f:40-42`, `slogdet_f` returns device
  scalars, `ldl_into_f` returns `()` and clamps a malformed pivot (kit doc), `svd_simple_f`
  `gesvd`-only (D10). One difference is declared only indirectly: `pinv` uses GESVD where the CPU
  `ref_impl_pinv_f:1846` uses GESDD. The pinv *doc* does not say so, but `PLAN.md:191-193` lists
  `pinv | gesvd + gemm` and D10 documents the driver substitution; the mathematical result and
  rank count are driver-independent (both thin SVDs, `s` sorted descending), so I do not count it
  as material. Verdict: ratchet gap **confirmed**, content divergence **overstated**.
- **L-5 — stale solve oracles.** Confirmed; see S2-1 (f64 general + symmetric, c64 general).
- **S3 note — `stack_split_layout` inner-0 fix.** Confirmed correct for both orders
  (`RowMajor` `dim_split_at(ndim)`; `ColMajor` was already right because `+0` splits at the
  front and the swap yields (batch=all, inner=[])); and it is load-bearing, not just defensive:
  `crates-device/rstsr-cuda/src/linalg/func_impl/matrix_rank.rs:103` builds
  `StackLayout::new(out.view().layout(), 0, order)` and indexes it once per matrix, so without
  the fix the CUDA `matrix_rank` would have `batch = []`, `len = 1` and error on the second
  slice; `test_matrix_rank_nd` (`[3,4,4]`) covers it. The `lstsq.rs:86` caller (vector-RHS
  `res_stack`) creates the same 0-inner stack but never uses it (`is_vec` branch writes through
  `res_offsets`), so that path was only latent.

## Checked, no finding

- **CPU bridge triples.** Re-derived every changed site against its adjacent `Layout`: all the
  `[n,n]` (`gesv`+, `potrf`, `getri`, `sysv`, `sytrf`, `gees`, `ggev`, `syev*`, `sygv*`),
  `[m,n]` (`getrf`, `geqrf`, `orgqr`, `gesvd`, `gesdd`), and the non-square outputs
  `b: [n,nrhs]` (`gesv`, `sysv`), `u: [nrows_u,ncols_u]` / `vt: [nrows_vt,n]` (`gesvd`,
  `gesdd` — `nrows_*` and `n` are consistent in every `jobz`/`jobu`/`jobvt` arm that produces a
  buffer; the null operand of a job `'N'` never builds a slice), `b: [m.max(n),nrhs]`
  (`gelsd`; the caller's `b_work` is `[max(m,n), k.max(1)]` at
  `rstsr-blas-traits/src/lapack_lstsq/gelsd.rs:89-91`, so the extent is in-bounds), and
  `trsyl`'s immutable `a`/`b`. The thunks' Leading-dimension checks precede each slice, and they
  are exactly the `lda ≥ cols` that makes `(rows−1)·lda + cols` the true operand extent — S1's
  `lda = 0` unreachability argument holds.
- **`operand_slice`/`operand_slice_mut`** (`rstsr-native-impl/src/cpu_serial/transpose.rs:9-36`):
  extent formula, zero-size guards, both safety contracts and the two unit tests are right. The
  zero-length case still inherits `from_raw_parts`' non-null/alignment rule, but every caller
  passes a tensor pointer (dangling, non-null) and the pre-branch code had the same requirement.
  Task premise correction: this file has no `transpose_2d_*` functions — the new API is only
  `operand_slice`/`operand_slice_mut`; the `relayout2d` work is CUDA's (`kernels/transpose.rs`).
- **Shared test bodies.** Test counts are unchanged in every changed file (f64/c64 `lu`,
  `lu_factor`, `lu_solve`, `ldl`, `qr`, `norm`, `matrix_rank`, `matrix_power`, `cholesky`), no
  tolerance or fingerprint constant changed (only spelling), and the rewrites are faithful:
  `raw()`→`raw_vec` (`to_cpu_vec(storage)` is `storage.raw().clone()`, i.e. the same whole
  buffer), `[[i,j]]` reads→`host`/`host_row_major`, `map(|&v| v as f64)`→`astype`, `%`→
  `rt::matmul` (`Rem` is matmul by `%`, `tensor/linalg/matmul.rs:483-492`, same alpha=1),
  `.raw().as_ptr()`→`.storage().as_ptr()` (same base pointer; `raw()` is `storage.data().raw()`
  and never applies the layout offset), fixtures moved to owned `Vec`s. c64 `hermitize`/
  `symmetrize`/`conj_transpose_for` rewritten through `into_reverse_axes`/`rt::conj` are the same
  maps. `other_triangle` now materializes row-major explicitly. Checked `raw_vec` uses that index
  raw slots (`matrix_power` skipped-slot test, `lu_off` untouched test): they are owned
  row-major buffers on both current devices, so the slot arithmetic is unchanged.
- **`host()`'s destination order** (`rstsr-blas-traits/src/blas_tests_impl/linalg_func/mod.rs:8-27`):
  copying the source device's `default_order` into the destination `DeviceCpuSerial` is what
  `PLAN` §21b asks for; `host_row_major` re-contigs for fixtures, and the only raw-buffer
  comparisons between two `host()` results (`func_f64/cho_solve.rs:177,478`,
  `func_c64/cho_solve.rs:148,434`) compare two
  tensors normalised to the same order, so no wrong-order read. On both current devices the
  order is `RowMajor`, so `same_device` against a fresh `DeviceCpuSerial::default()` is
  unchanged; a col-major memory device would now produce a col-major CPU tensor on purpose.
- **Conversion files.** Every `Data = <…>::Raw` names the impl's `Self`, never `BOut` (all 15
  sites listed above); the CUDA/pinned→CPU paths pass the caller's `DeviceCpuSerial` into
  `cpu_tensor` and store it. `transfer.rs` is unchanged and contains no CPU-device construction.
  No other library path constructs `DeviceCpuSerial::default()` for a transfer (remaining hits
  are tests/benches).
- **`rstsr-linalg-traits/src/ref_impl_blas.rs:2165`** — the only behavioural edit,
  `for i in 0..k { l[[i,i]] = one }` → `l.diagonal_mut(None).fill(T::one())`: `l` is `(m,k)` with
  `k = min(m,n)`, so the diagonal has exactly `k` entries; identical, and the borrow ends before
  the following use.
- **Twin entry bodies** (sanity check outside `ref_impl_blas.rs`): CUDA `func_impl/det.rs` mirrors
  `blas_impl/det.rs` including the C-order staging, the singular-slice policy and the empty
  early path; CUDA `func_impl/matrix_rank.rs` differs only by the declared host mask count.
- **`pivots` kit vs CPU helpers** (read only; S3 simulated 10 400 cases): `to_perm`/
  `perm_to_ipiv`/`apply_row_perm`, `ldl_sanitize`'s scan, the 2×2 detection (`pivots[b]==2`,
  lower reads the block start in the column index, upper in the row index), `ldl_split`'s
  diagonal/triangle/conjugate-mirror writes and `ldl_interchange`'s per-column swap order all
  match `ldl_sanitize_ipiv`/`ref_impl_ldl_into_f`. The malformed-pivot clamp (`pivots = -1`) is
  unreachable from a conforming `?sytrf` and is declared in the kit doc.

## Open / not completed

- No `cargo` command was run in this sub-review (per the time-box); the S2-1/S2-2 "verify"
  commands are suggested, not executed. I relied on `lead/gates/` being green at this head.
- I did not audit the LAPACKE (`driver_impl/lapacke/{solve,qr,svd}`) tier beyond the four
  converted `eig` sites; S1 owns that tier.
- I did not finish the line-by-line kernel comparison of `ldl_interchange` against
  `_ldl_construct_tri_factor` (read-level only, above); S3's Python simulation is stronger
  evidence and its verdict stands.

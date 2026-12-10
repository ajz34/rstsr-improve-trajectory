# S4 - entry layer (`func_impl/**`, `ref_impl_blas.rs`, builders, `layout.rs`, docs)

Scope: `crates-device/rstsr-cuda/src/linalg/**` except `pivots.rs` (other reviewer).
Head `c173480d` vs fixed point `9d01ef62`. Method: diff hunks first, then the HEAD
file against its CPU twin (`rstsr-linalg-traits/src/blas_impl/*.rs`,
`rstsr-linalg-traits/src/ref_impl_blas.rs`, `rstsr-blas-traits/src/lapack_*`).
GPU probes: `review/probe-entry` (target dir reused), `lead/probe/dtype_probe`
(`sing`, `sing2`); logs inline below. Driver internals were traced only to confirm
entry-level claims.

## Findings

### S4-1 - `det`/`slogdet` put the per-slice scalars in the wrong batch slot on a column-major device
- file:line (HEAD)
  - `crates-device/rstsr-cuda/src/linalg/func_impl/det.rs:52-61`
  - `crates-device/rstsr-cuda/src/linalg/ref_impl_blas.rs:464-498` (slogdet body, line 498)
  - `crates-device/rstsr-cuda/src/linalg/doc.md:200-203`
  - `crates-device/rstsr-cuda/tests/entry_develop/test_statement_parity.rs:458-462`
- category: correctness
- severity: high
- confidence: confirmed (repro)
- evidence:
  ```
  // det.rs:52
  // the per-slice values are staged flat in the batch's C order
  let mut out: Tensor<T, DeviceCuda, Ix1> = zeros_f(([n], &device))?.into_dim::<Ix1>();
  for i in 0..n { ... out.i_mut(i).assign_f(value.view().into_dim::<IxD>())?; }
  out.into_shape_f(stack.batch_shape())            // det.rs:61
  ```
  `slogdet` is the same shape of code (`ref_impl_slogdet_nd_f` line 498, both outputs).
  `into_shape_f` resolves its order from `tensor.device().default_order()`:
  `rstsr-core/src/tensor/manipulation/reshape.rs:126` (`order.unwrap_or(tensor.device().default_order())`),
  and for a contiguous 1-D source `layout_reshapeable` returns the new shape with
  C strides under `RowMajor` and F strides under `ColMajor`
  (`rstsr-common/src/layout/reshape.rs:180-200`). So the flat buffer is *reinterpreted*
  in the device order, not reshaped in the order it was staged.
  Probe (`probe-entry`, batch `[2, 3]`, matrix `det = 1 + 10*index`, row-major input values):
  ```
  C: det (C order log.) [1.0, 11.0, 21.0, 31.0, 41.0, 51.0]  in batch order: true
  F: det (C order log.) [1.0, 21.0, 41.0, 11.0, 31.0, 51.0]  in batch order: false
  F: logabs ...                                           in batch order: false
  ```
  The values are silently transposed among batch positions (`(0,1)` gets the `(1,0)`
  value, etc.). `RowMajor` is correct; a 1-D batch is correct (C == F), which is why the
  suites miss it: `tests/linalg_func/func_f64/det.rs:46-95` (`test_det_nd_col_major`)
  uses batch `[3]`, and `tests/entry_develop/test_linalg_entries.rs:1143` uses a
  two-element 1-D batch; no CUDA linalg test uses a batch of more than one axis for
  `det`/`slogdet` (`grep -rn 'Ix4'` finds none).
- why wrong / impact: a supported configuration (device `set_default_order(ColMajor)`,
  any stack with two or more batch axes, e.g. shape `[2, 2, 2, 3]`) returns
  silently wrong determinants / sign-logabsdets with no error and no poison record.
  The doc line (`doc.md:202`) and the parity-test exception
  (`test_statement_parity.rs:462`, "a layout change, no copy") assert this is a
  pure relayout; it is an order reinterpretation. `PLAN.md:473` encodes the same
  false assumption.
- fix: stage into the batch-shaped output through the same offset accessor the CPU twin
  uses, i.e. mirror `matrix_rank`'s loop in this crate
  (`matrix_rank.rs:102-108`: `StackLayout::new(out.view().layout(), 0, order)` +
  `stack_slice_at_mut`), or reshape with an explicit C order (the CPU's
  `IterLayout::new(out.layout(), TensorIterOrder::C)` equivalent). Fix `slogdet`'s
  `ref_impl_slogdet_nd_f` the same way. Correct `doc.md:200-203`, the parity-test
  exception reason, and `PLAN.md:473`; add a `[2, 3]`-batch case for both entries in
  both device orders.
- verify: rerun `probe-entry` (det/slogdet section) - the F line must print
  `[1, 11, 21, 31, 41, 51]`, `in batch order: true`; and add the case to
  `func_f64/det.rs` and `func_f64/slogdet.rs`.

### S4-2 - `solve_general` returns the right-hand side as the "solution" on a singular slice (doc claims the failed slice is NaN-filled)
- file:line (HEAD)
  - `crates-device/rstsr-cuda/src/linalg/func_impl/solve_general.rs:16-18`
  - `crates-device/rstsr-cuda/src/linalg/ref_impl_blas.rs:558-569`
  - `crates-device/rstsr-cuda/src/linalg/lapack_solve/gesv.rs:106-109`
- category: correctness + docs
- severity: medium
- confidence: confirmed (repro)
- evidence: `solve_general.rs:17-18` says "a singular `a` fails the slice (NaN-filled
  and recorded, or raised under the `linalg_check_info` flag)", but `gesv.rs:109` reports
  only `a` (`info.report(&device, a.view())?`), and `ref_impl_solve_general_f` returns the
  `GESV` builder's `x` (the converted `b`). Probe, `a = [[1,2],[2,4]]`, `b = [[1],[2]]`:
  ```
  C: is_err=false x=Some([1.0, 2.0])   poison: ("Lapack GESV", 0, 2)
  F: is_err=false x=Some([NaN, NaN])   poison: ("Lapack GESV", 0, 2)
  ```
  Under `RowMajor` the returned "solution" is exactly the input RHS; under `ColMajor` it
  is library content. Neither is the NaN fill the doc promises, because the poisoned
  buffer is the *factored* `a`, which the entry discards.
- why wrong / impact: silent wrong result (RHS accepted as a solution) with only the
  out-of-band poison record; the doc tells the caller to expect NaN. This is the
  entry-level manifestation of S1-6 (`gesv`/`geqrf`/`gesvd` do not report every output).
- fix: report `b` in `gesv::internal_run` (S1-6's fix), so the returned solution is
  NaN-filled like `sysv`'s (`lapack_solve/sysv.rs:107-108` reports both `a` and `b`).
  Until then, correct `solve_general.rs:17-18` to say the returned solution is
  unspecified on a failed slice.
- verify: rerun `probe-entry`'s solve_general section after the fix - both orders must
  print `x = [NaN, NaN]`.

### S4-3 - `matrix_power` doc says a negative power of a singular base *errors*; it NaN-fills and records instead
- file:line (HEAD)
  - `crates-device/rstsr-cuda/src/linalg/func_impl/matrix_power.rs:14-21`
  - `crates-device/rstsr-cuda/src/linalg/doc.md:307-308`
- category: docs
- severity: medium
- confidence: confirmed (repro)
- evidence: `matrix_power.rs:15-17`: "A singular base with `n < 0` **errors**
  (`InvalidValue` from the `GETRF` factorization behind `inv`)". Probe
  (`probe-entry`, singular `[[1,2],[2,4]]`, default policy):
  ```
  matrix_power(-1): is_err=false values=Some([NaN, NaN, NaN, NaN])
  poison after matrix_power: Some(("Lapack GETRF", 0, 2))
  in place, owned base: is_err=false out=[NaN, NaN, NaN, NaN] (input before [1.0, 2.0, 2.0, 4.0])
  flag matrix_power(-1): is_err=true InvalidValue "Lapack GETRF failed at slice 0 (info = 2)"
  ```
  So the error exists only under `linalg_check_info`; the default policy is the device's
  NaN-fill + record. The follow-on sentence ("the singular one holds what the
  factorization left there (typically the original values)") is also false: the poison
  kernel fills the caller's in-place buffer with NaN. `doc.md:307` ("refuses a negative
  power of a singular slice") repeats the error claim.
- why wrong / impact: callers who trust the doc (and the `Result`) will treat NaN/poison
  output as a successful power; the CPU twin does raise here, so this is exactly the
  kind of twin divergence the device policy is supposed to declare. (The same paragraph
  is the CPU's wording copied verbatim; note `blas_impl/matrix_power.rs:10-14`.)
- fix: rewrite `matrix_power.rs:14-21` in the device policy's words ("NaN-filled and
  recorded, or raised under `linalg_check_info`; the in-place buffer becomes NaN"), and
  align `doc.md:307`. Declare the `inv`-inherited policy in `inv.rs` too (its doc is
  silent on singular input).
- verify: probe output above; doc read.

### S4-4 - `det`/`slogdet` docs say a singular slice "fails ... as on the CPU"
- file:line (HEAD)
  - `crates-device/rstsr-cuda/src/linalg/func_impl/det.rs:12-13`
  - `crates-device/rstsr-cuda/src/linalg/func_impl/slogdet.rs:13-14`
- category: docs
- severity: low
- confidence: confirmed (repro)
- evidence: "A singular slice fails with the factorization's `info`, as on the CPU."
  Probe: `det: is_err=false value=[NaN]`, `poison: ("Lapack GETRF", 0, 2)`;
  under `linalg_check_info` it raises. The CPU raises unconditionally
  (`map_lapack_info`), so "as on the CPU" is false under the default policy.
- why wrong / impact: the doc contradicts the device-wide policy it sits next to
  (`doc.md:226-253`) and hides that the *default* return is a value, not an error.
- fix: "A singular slice is NaN-filled and recorded (raised under the
  `linalg_check_info` flag), where the CPU raises"; same for `slogdet`.
- verify: doc read; probe output above.

### S4-5 - `doc.md`'s justification for the four `with_slice_index` entries is false, and it hides L-9
- file:line (HEAD)
  - `crates-device/rstsr-cuda/src/linalg/doc.md:269-277`
- category: docs / spec
- severity: low
- confidence: confirmed (read + repro of L-9)
- evidence: "each slice's call runs inside `with_slice_index(i, ..)` in **the four entries
  with a poison report** (`cholesky`, `cho_factor`, `eigh`, `eigvalsh`) ... **The solve
  entries carry no `info` and skip it**". At HEAD there are far more entries with a poison
  report: `det`, `slogdet`, `inv`, `ldl`, `solve_general` (`GESV`), `solve_symmetric`
  (`SYSV` reports both outputs), `qr`/`svd`/`svdvals`/`pinv`/`matrix_rank` (via
  `gesvd`/`geqrf`/`orgqr`), `matrix_power`. `grep -rn with_slice_index func_impl/` lists
  only `eigh.rs:61,129`, `eigvalsh.rs:59,126`, `cholesky.rs:55`, `cho_factor.rs:80`.
  The false "the solve entries carry no info" is contradicted by the same doc's own
  `sysv` description and by `lapack_solve/gesv.rs:109`.
- why wrong / impact: the only text that states the slice-index requirement narrows it to
  four first-wave entries, which rationalizes L-9 instead of exposing it (a failure in
  slice 1 of `det` is recorded and reported as slice 0). It also hides the policy gap
  for every later entry.
- fix: say "the first-wave entries carry `with_slice_index`; the entries added later do
  not yet, so their records name slice 0 (see L-9)", or drop the parenthetical entirely
  once the index is wired for every poison-reporting entry.
- verify: `grep`, `sing2` output (`det -> record ("Lapack GETRF", 0, 5)` for a failure in
  slice 1; under the flag the message says "failed at slice 0").

### S4-6 - `_dtype` reduce rows narrow the input bound to `CudaReal` (report only; kernels reviewer's item)
- file:line (HEAD)
  - `crates-device/rstsr-cuda/src/reduce_ops.rs:374,394,414,654`
- category: standards / API
- severity: low (compile-time break, no wrong numbers)
- confidence: confirmed (read)
- evidence: `T: CudaDType` became `T: CudaDType + CudaReal` for `sum_axes_dtype`,
  `prod_axes_dtype`, `mean_axes_dtype` and the `var`/`std` macro row. `CudaReal` is
  ints + floats only (`dtype.rs:143-152`), so a `bool`, `f16` or `bf16` input tensor no
  longer compiles, although it did at the fixed point (input bound was `CudaDType`, the
  kernel casts in, and `TOut` still had `ReduceAcc`). CPU `DeviceCpuSerial` accepts
  bool for these rows.
- why wrong / impact: a public-bound regression, not a numeric bug; cross-device parity
  for `rt::sum_dtype(bool_tensor, f64)` breaks. This duplicates the S3 note; entry-layer
  confirmation only.
- fix: keep `T: CudaDType` for the input and let the cast carry the input dtype (or
  document the narrowing as a declared backend divergence in `reduce_ops`'s table).
- verify: compile a `bool`/`f16` `sum_dtype` call on CUDA at HEAD vs the fixed point.

## Per-entry coverage

Verdict "matches" = body is the CPU twin modulo the substitution table, no defect found
by reading + the stated evidence. "Test" covers the entry's `func_f64` module; probes are
`probe-entry` unless marked.

| entry | CPU twin compared | edge cases exercised | verdict |
|---|---|---|---|
| `lu` | `blas_impl/lu.rs`, `ref_impl_blas.rs:313-340` + `kernels/pivots.rs` (`lu_pl_into`) | 0x0, singular, m>n/m<n, batch `[2,3]` both stored orders, `permute_l`, in-place, overloads; lead probe `l@u==a`, `l[p]@u==a` | matches |
| `lu_factor` | `blas_impl/lu_factor.rs` | singular, zero-size, batch `[2,3]`, layouts, `piv: usize`, in-place | matches |
| `lu_solve` | `blas_impl/lu_solve.rs`, `ref_impl_blas.rs:340-405` | packed/nested/`LuFactorResult`/`&LuResult`, `FlagTrans`, singular, zero-size, batch; lead probe vs host LU | matches |
| `det` | `blas_impl/det.rs` | 2-D, 0x0, 1-D batch, both orders; **2-D batch ColMajor** | **S4-1** |
| `slogdet` | `blas_impl/slogdet.rs`, `ref_impl_blas.rs:464-498` | 2-D, 0x0, 1-D batch, both orders; **2-D batch ColMajor** | **S4-1** |
| `inv` | `blas_impl/inv.rs`, `ref_impl_blas.rs:507-517` | 0x0, singular (NaN+record, probe), in-place/view, 1-D batch, both orders | matches (doc silent on singular, see S4-3) |
| `ldl` | `blas_impl/ldl.rs`, `ref_impl_blas.rs:530-550` | hermitian/symmetric, `uplo`, 2x2 blocks, singular, zero-size, batch `[2,3]`, in-place, unreferenced triangle, overloads | matches (split kit verified by S3) |
| `solve_general` | `blas_impl/solve_general.rs`, `ref_impl_blas.rs:558-569` | vec/mat RHS, nd, singular (probe: RHS returned) | **S4-2** |
| `solve_symmetric` | `blas_impl/solve_symmetric.rs`, `ref_impl_blas.rs:578-597` | nd, ColMajor, hermitian/symmetric, vec RHS, `a` never written through | matches |
| `matrix_power` | `blas_impl/matrix_power.rs` | n=0 identity, n=1, 2, -1, singular (probe), layouts, in-place, overloads | matches; docs **S4-3** |
| `qr` | `blas_impl/qr.rs`, `ref_impl_blas.rs:607-671` | Reduced/Complete, tall/square/wide, 0x0, owned inputs, n-dim error; lead probe `qr==a`, `q^H q==i` | matches |
| `svd` | `blas_impl/svd.rs`, `ref_impl_blas.rs:682-706` | full/non-full/no-UV, tall/wide/square, nd; `gesdd` refusal (declared D10); lead probe shapes/`usv^H`/orthonormality | matches |
| `svdvals` | `blas_impl/svdvals.rs` | equals `svd`'s `s`, nd, ColMajor | matches |
| `pinv` | `blas_impl/pinv.rs`, `ref_impl_blas.rs:713-752` | empty short-circuit, rank fold by `d2h_full` + `take_while`, complex `conj`, nd | matches |
| `matrix_rank` | `blas_impl/matrix_rank.rs` | empty, empty validates rtol, tolerance, nd, ColMajor, layouts, overloads, rtol shape/mismatch; probe: 2-D batch ranks correct both orders | matches |
| `vector_norm` | `blas_impl/norm.rs` | ord table, axis, layouts, empty, overloads | matches |
| `matrix_norm` | `blas_impl/norm.rs` | ord table incl. `±2` (gesvd), keepdims, nd, ColMajor, layouts, empty; probe: keepdims 2-D batch correct both orders | matches |

Also read: `layout.rs` (rectangular pack `lda_t = nrow.max(1)`, scratch `ld*t` sized by
`ncol.max(1)`, info-rule-aware write-back, round-trip test), `lapack_solve/{getrf,gesv,getri,sysv,sytrf,potrf}.rs`,
`lapack_qr/{geqrf,orgqr}.rs`, `lapack_svd/gesvd.rs`, `info.rs`, `poison.rs`, `doc.md`,
`lib.rs:40-80`.

## Prior findings re-evaluated

- **S1-6 (info not reported on every output): confirmed**, and stronger at the entry
  layer. `gesvd.rs:171-172` reports only `a` (the comment "one report per output" is
  false); `gesv.rs:109` reports only `a`; `geqrf.rs:86` only `a`. Probe: a singular
  `solve_general` returns `x = [1.0, 2.0]` (the RHS) under `RowMajor` and `[NaN, NaN]`
  under `ColMajor`, so the returned output is not the reported one (S4-2). Contrast
  `sysv.rs:107-108`, which reports both outputs.
- **S1-16 (`*ipiv` rebinding): confirmed, latent.** `sytrf.rs:235`, `sysv.rs:91`,
  `gesv.rs:145`, `xgetrf.rs:212` all do `*ipiv = pivots.view().astype::<i32>().into_owned();`
  while the seam docs say "`ipiv` and `info` are written on the device"
  (`lapack_solve/sytrf.rs:33-34`, `sysv.rs:28-29`). No runtime effect at HEAD: every
  caller passes a fresh tensor and returns it.
- **L-9 (only four entries use `with_slice_index`): confirmed.** `grep` finds only
  `eigh.rs:61,129`, `eigvalsh.rs:59,126`, `cholesky.rs:55`, `cho_factor.rs:80`.
  `sing2` at HEAD: a 3-slice stack with slice 1 singular records
  `("Lapack GETRF", 0, 5)` for `det`, `slogdet`, `inv` and `matrix_power`,
  `("Lapack GESV", 0, 5)` for `solve_general`, `("Lapack SYSV", 0, 2)` for
  `solve_symmetric`; under the flag the message says "failed at slice 0". The NaN cell
  itself is in the right place (`det` per slice `[232.55, NaN, 3112.36]`). The
  statement-parity harness strips the wrapper (`test_statement_parity.rs:774-777`), and
  the only index assertions cover `cho_factor`/`cholesky`
  (`test_linalg_entries.rs:68-121`), so nothing catches it.
- **L-10 (`matrix_power` documented real-only): confirmed.** False at
  `lib.rs:53`, `lib.rs:72`, `doc.md:308`, and in `pr-draft/PR-1.md`; the entry bound is
  `CudaBlasFloat + CudaMatMulMode + CusolverScalar` (complex-capable,
  `func_impl/matrix_power.rs:40,89,142,162`) and the nine c64 symlink tests pass
  (`lead/gates/probe_c64_matrix_power.log`).
- **L-3 (`ref_impl_blas.rs` absent from the statement-parity `PAIRS`): confirmed**
  (`grep -n ref_impl_blas test_statement_parity.rs` finds nothing; only the
  `blas_impl/*.rs` twins are paired).
- **L-4 (duplicate `slogdet` `Pair` row): confirmed** at
  `test_statement_parity.rs:466-467` (two identical rows).
- **S3's `reduce_ops` bound note: confirmed** (S4-6).
- **S3's `slogdet` real-NaN-diagonal difference: accepted as reported, not re-probed.**
  Entry-level consequence: `det` of a matrix with a NaN diagonal inherits
  `sign * exp(logabsdet)` (device sign 0 where the CPU yields NaN); neither `det` nor
  `slogdet` documents non-finite input, so this is a parity gap of the kernel, not of
  the entry.
- **L-6 (stale corpus "ldl, qr, svd, det/slogdet/inv, matfuns, norms absent on CUDA"):
  confirmed stale** (`cuda-linalg-translation/SKILL.md:414-418`); lead's file, noted
  only as the same falsified-claim class as S4-3/S4-4.

## Checked, no finding

- The 17 entries' overload sets are identical to the CPU twins (diff of the
  `impl ... API` signature sets per pair is empty; no missing mutable/immutable/owned
  arm).
- `lu`'s `l`/`u` extraction (kernel writes a superset, `triu`/zeros, diagonal ones),
  `lu_factor`'s 0-based `usize` `piv` vs the 1-based library `ipiv`, and
  `lu_solve`'s `perm_to_ipiv` inversion (`pivots.rs` used only to confirm the
  entry-level convention).
- `qr`'s `Complete` mode on a tall operand (rows 0..n copied into the zero buffer,
  `orgqr` with `k = min(m,n) < ncol` completes the remaining columns), `k == 0` branch
  shapes, wide/square operands.
- `svd`'s `gesvd`-only default and `gesdd` refusal (declared D10, `doc.md`); `svdvals`'
  `full_matrices.is_none()` assertion; the empty-batch/0x0 branches of `det`,
  `slogdet`, `inv`, `lu`, `lu_factor`, `solve_*`, `qr`, `pinv`.
- `pinv`'s host rank fold (`d2h_full`, `maxs`, `atol + rtol*maxs`, `take_while`), the
  empty `(m==0 || n==0 || empty stack)` short-circuit and the complex `conj`;
  `matrix_rank`'s mask/offset arithmetic (probe: 2-D batch, both orders, ranks correct)
  and its rtol-array reshape (only singletons inserted, order-neutral).
- `matrix_norm`/`vector_norm` keepdims `into_shape_f` (probe: 2-D batch, both orders,
  values correct - the target shape only inserts singleton axes, so the device-order
  reshape is safe there).
- `layout.rs`'s rectangular pack/write-back (`ld = nrow.max(1)`, scratch
  `ld * ncol.max(1)`, write-back gated by the slot's `InfoRule`), covered by its own
  round-trip test.
- `sytrf`'s `NegativeOnly` / positive-info-as-data contract vs the CPU
  `run_with_info` + `internal_run` split; `ldl`'s `Result<()>` and positive-info-as-data.
- `solve_symmetric` passes `a.view()` to `SYSV`, but the CPU twin does the same
  (`ref_impl_blas.rs:1911-1912`), so the "`a` is never written through" doc holds on
  both sides; the in-place-warning comment belongs to `ldl` (`ref_impl_blas.rs:543-544`)
  and is correct there.
- `inv` on a singular input under the default policy (Ok, NaN, `Lapack GETRF` record) is
  the documented device policy, not a defect.
- `det`/`slogdet` zero-size (det 1, sign 1/logabs 0) and empty-batch allocation
  (`zeros_f([0])` reshaped to a shape with a zero axis).

## Open (not finished when time was called)

- No GPU probe of `qr`/`svd`/`pinv`/`matrix_rank` beyond the lead's
  `gates/probe_dtype.log` and my 2-D-batch `matrix_rank`/`matrix_norm` checks; the
  per-entry suites were not re-run (lead's gates already green).
- `vector_norm`'s `ord` edge table and `pinv`'s `rtol`-array form were read, not
  probed.
- The `slogdet` NaN-diagonal parity (S3) was not re-probed at the entry.

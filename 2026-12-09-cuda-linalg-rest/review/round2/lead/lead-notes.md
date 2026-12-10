# Round 2 — lead verification notes

Fixed point `9d01ef62` (main), HEAD `b5680199`. Gates: `review/round2/lead/gates-run.log`
(all green; the only expected rc=101 is `check_facade_nodefault`, documented in
`rstsr/Cargo.toml` and both readmes: `--no-default-features` leaves the CUDA
version feature to the user).

## Lead findings (independently verified)

### LEAD-1 [correctness / regression, medium] hoisted `ldb >= nrhs` in gesv_work
`crates-device/rstsr-cuda/src/driver_impl/cusolver/solve/gesv.rs:56`.
The R-22 fix hoisted both leading-dimension checks above `match order`
(before: inside the `RowMajor` arm, `0735ccd4^` lines 81/89). LAPACK's
ColMajor `?gesv` requirement is `LDB >= max(1,N)`; `testify_ld(ColMajor)` on a
tight `[n,nrhs]` `b` returns `n`, so for `nrhs > n` the assert rejects a valid
call. Reproduced on hardware with probe
`review/probe-entry/src/bin/probe_gesv_wide.rs` (CUDARC_CUDA_VERSION=13040):

- `DeviceCuda::set_default_order(ColMajor)`: `solve_general((a[2,2], b[2,3]))`
  -> `InvalidLayout("Lapack GESV: illegal leading dimension of B ... ldb >= nrhs")`
  for all layout combinations. Default row-major device + entry: ok (the
  n-dim entry normalizes the slice order, so only the builder path hits it
  there).
- public `DGESV` builder (row-major device, f-contiguous `b`): same error
  (`get_output_order` votes ColMajor for an f-prefer operand).
- `solve_symmetric` same shape: ok (its seam carries no ldb).

Row-major half is redundant (`testify_ld(RowMajor)` already >= ncols); fix:
`RowMajor => nrhs.max(1)`, `ColMajor => n.max(1)` (or per-arm asserts).

### LEAD-2 [test ratchet, medium] `NAME_ONLY` pair checks nothing (R-7 incomplete)
`crates-device/rstsr-cuda/tests/entry_develop/test_statement_parity.rs:43-45`,
`:928`, `:936`. The comment says "the function set is the ratchet", but the
CPU-function existence loop is skipped exactly for `NAME_ONLY`
(`!NAME_ONLY.contains(...) && ...`) and then `continue` follows, so for
`src/linalg/ref_impl_blas.rs` the test only asserts that each file has at
least one `pub fn`. Function sets differ today (CPU has matfun/lstsq/schur
helpers; device has ref_impl_det_f etc.), so the claimed name coverage would
need `ABSENT_FUNCTIONS` rows; as written, drift in either body is invisible.
`0735ccd4` introduced this row as the R-7 fix for the empty ref_impl_blas
ratchet.

### LEAD-3 [docs, low] X host-workspace blocking claim is overbroad
`crates-device/rstsr-cuda/src/cusolver_wrap/doc.md:62-64`: "The host workspace
of an `X` call ... and the call blocks the host (the workspace pair is a host
output)". `driver_impl/cusolver/svd/xgesvd.rs:19-21` states the correct rule:
"`Xgesvd`'s host workspace makes the call block the host until the routine
returns; the X entries whose queried host size is zero do not." Same branch,
contradictory claims; `Xgetrf`/`Xpotrf`/`Xgeqrf` query zero host bytes.

### LEAD-4 [docs, low] tall-tests / CI stale counts? (open, low value)
`.github/workflows/tier3-cuda.yml:4` says "180 tests" for the host-side
`--lib` suite; HEAD's `cargo test -p rstsr-cuda --lib` is 214 (gates log).
File untouched by the branch; the branch's added tests make the count stale.
Record-only unless the docs agent finds the same.

## Verified fixed (lead spot checks)
- R-1 det/slogdet batch staging: `func_impl/det.rs`, `ref_impl_blas.rs`; tests
  `test_det_nd_batch_axes`/`test_slogdet_nd_batch_axes` (green on CUDA gate).
- R-11 getri identity: device-side `eye_f` (no upload) — code correct, doc
  stale (LEAD-3/B2).
- R-22 A-then-B report order: gesv/sysv drivers report a then b; zero-RHS
  write-back branches present — but see LEAD-1.
- R-23 ipiv `assign_f` at four sites; R-24 route gate unit tests; R-25/26
  pinned `XWorkspace` + pointer-independent query test; R-32 NaN sign
  expression in pivots kernel.
- Stacked/empty/check-info tests present (`test_linalg_entries.rs`), matching
  NEXT-FIXTURES N1-N3.

## Environment notes
- Gates: cuda lib 214; entry_develop 263; entry_linalg 206; entry_row 249;
  OpenBLAS linalg 409 / driver 132 / zero 29; core 201; CI clippy lines clean;
  cuda-12060 check clean; dynamic-linking+cuda-13040 check clean; facade
  no-env check clean.

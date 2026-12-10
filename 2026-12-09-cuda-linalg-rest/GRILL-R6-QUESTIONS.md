# Grill round 6 — the `sytrf`/`sytrs` pair is not available as planned

Agent-authored 2026-12-09, during C2. Everything else in C2 (`InfoRule`, the
rectangular bridge, the pivot kernels) is unaffected and underway; this one
finding changes a decision the plan made on a false premise, so it needs a
ruling.

## What I verified

- One cudarc in the registry: `cudarc-0.19.10` (pinned in `Cargo.lock`).
- `cuda-13040`-gated (so **not compiled here**, `nvcc` is 13.2.78 and the
  build's cfg comes from it): `cusolverDnXsytrf`,
  `cusolverDnXsytrf_bufferSize`, `cusolverDnXhetrf`, `Xhetrs`,
  `CUSOLVERDN_SYEVD`.
- Present: `cusolverDnXsytrs` / `Xsytrs_bufferSize` (ungated, `i64` dims and
  `*const i64` ipiv, device **and host** byte workspaces, no `params`),
  `cusolverDnXgetrf`/`Xgetrs`, `Xpotrf`, `Xgeqrf`, `Xgesvd`, `Xgeev`,
  and the legacy `?sytrf` (writes `i32` ipiv).
- **Absent**: legacy `?sytrs` entirely (all four dtypes), `Xgesv`.

So the plan's D9 route ("`Xsytrf` + `Xsytrs`", chosen exactly because the
legacy pair does not match: `i32` pivots vs `Xsytrs`' `i64`) cannot be built
on this toolchain: the X half that *produces* `i64` pivots is not compiled,
and the legacy `?sytrs` does not exist.

## Q1 — Which route for `sytrf`/`sysv`/`solve_symmetric`?

  (a) **Legacy `?sytrf` + widen the pivots + `Xsytrs`.** The factor comes
      from the legacy call (`i32` pivots, exactly what `ldl`'s split reads);
      one kernel widens the `n` pivots to `i64` (`+1` free: the values stay
      1-based); `Xsytrs` solves with them. Costs: one tiny kernel, one
      `Xsytrs` wrapper with byte-sized device+host workspaces, and the
      `driver_sysv` seam composes two calls where the CPU makes one.
      No `Params` plumbing is needed at all (`Xsytrs` takes none), so §3.4
      shrinks by the `Params` RAII. (Recommended: the solve stays a library
      call, so the translation stays a translation.)

  (b) **Compose the solve without `Xsytrs`**: `?sytrf` + the pivot kit + two
      `trsm`s against the block-diagonal `D` (a `?sytrs` written by hand from
      LAPACK's algorithm). No X API at all, but the 2×2-block solve is new
      code we would own, not a port — against the "translation, not
      invention" rule.

  (c) **Defer the symmetric-indefinite quarter**: `sytrf`, `sysv`,
      `solve_symmetric` and `ldl` come out of this campaign (13 names), with
      the reason recorded in `lib.rs`, and the rest (LU/eigh/QR/SVD) ships.
      Revisit when the toolkit has CUDA ≥ 13.4 or cudarc relaxes the gate.

## Consequences for C2 itself

- `InfoRule` (done): `?getrf`/`?sytrf` return a positive `info` as data (the
  CPU's `sytrf` builder guards `info < 0` only), so `NegativeOnly` is their
  rule; `getri` stays `AnyNonzero` (the plan's parenthetical listed `getri`
  with the others — that is wrong; `getri`'s positive `info` is a failure).
- Pivot kit: unchanged under (a)/(b); under (c) `slogdet_from_factors` and
  the permutation kernels still serve `lu`/`det`/`slogdet`, so they stay.
- `ldl`'s split kernel reads `i32` pivots under (a)/(b) (the plan said `i64`
  because it assumed `Xsytrf`).
- The rectangular bridge (done) is unaffected.

## Owner's lean (recorded 2026-12-09)

Preference stated for **(a)**: legacy `?sytrf` + widened pivots + `Xsytrs`.
Recorded as the route for C2/C5 unless a later round says otherwise; the
notes below are the evidence gathered after the question was written.

## What the two GPU references do (agent, 2026-12-09)

Checked the local PyTorch and CuPy checkouts (context only, no code copied).

- **PyTorch** has no symmetric-indefinite `solve`: `torch.linalg.solve` is
  general LU (`getrf`+`getrs`), SPD is `cholesky`+`cholesky_solve`. The pair
  we need is the experimental `torch.linalg.ldl_factor`/`ldl_solve`, and on
  CUDA it is exactly (a) —
  `aten/src/ATen/native/cuda/linalg/BatchLinearAlgebraLib.cpp`,
  `apply_ldl_factor_cusolver`/`apply_ldl_solve_cusolver`:
  - factor: `cusolverDn?sytrf_bufferSize` + `cusolverDn?sytrf` (legacy,
    `int` pivots);
  - solve: `auto pivots_ = pivots.to(kLong);` then
    `cusolverDnXsytrs_bufferSize` + `cusolverDnXsytrs`, with one
    device-byte workspace from the caching allocator and one host-byte
    workspace from the CPU allocator, and **no `params` argument** (the X
    solve takes none);
  - their `info` comment: "info from sytrs only reports if the i-th
    parameter is wrong so we don't need to check it all the time" (debug
    assert only) — so a singular matrix must be reported by the *factor*;
  - they call `c10::cuda::device_synchronize()` before `Xsytrs` for
    parallel-test stability (pytorch#82894): a host sync we do not want; our
    same-stream, per-call buffers should not need it, but it is a known
    cuSOLVER X quirk.
- **CuPy** only has general `solve` (`cublas.*getrfBatched`/`getriBatched` or
  cuSOLVER `getrf`/`getrs`) and SPD `cupyx.linalg.cho_solve` (`posv`).
  `?sytrf` exists only as a raw backend binding, `Xsytrs` has no binding,
  and nothing in `cupy.linalg` uses either.
- **Lineage**: NumPy has no symmetric solve; SciPy's
  `solve(assume_a='sym')` → `sysv` is the API rstsr mirrors, and neither GPU
  library ported that dispatch. So (a) is the only shipped CUDA
  construction of this pair.

## The widening is free: `astype` already works on the device (agent)

The owner asked whether `astype` is supported on `DeviceCuda` (it was
introduced after the device crate). Verified on this branch: **yes**.

- `astype` is device-generic (`rstsr-core/src/tensor/astype.rs`): allocate
  uninit storage and call `device.assign_arbitary_uninit`, bounded by
  `OpAssignArbitaryAPI<TOut, D, D, T>` plus `DTypeCastAPI`;
- `rstsr-cuda/src/assignment.rs` implements that for every
  `TC: CudaDType`, `TA: CudaDType + DTypeCastAPI<TC>`, dispatching to the
  `copy_cast` kernel (`src/kernels_ops.rs:253`);
- the crate's own `entry_row_cuda` `core_func::dtype::test_astype` suite
  passes on this machine (7/7: same-dtype view, dense materialization, cast
  semantics, column-major preservation, zero size, copy flag).

Consequences:

- (a) needs **no** widening kernel and no new trait: `ipiv.astype::<i64>()`
  is one `copy_cast` launch plus one allocation — the same thing PyTorch
  does as `pivots.to(kLong)`.
- §3.4 keeps only the `Xsytrs` wrapper and the byte-sized workspaces; §3.1
  keeps four kernels; `ldl`'s split reads `i32` pivots directly.
- Nothing has to be added to the device crate for this: `astype` is already
  part of the supported surface, and the linalg work may use it.

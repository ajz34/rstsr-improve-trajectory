# Grill R7 — the cuSOLVER route policy (legacy typed vs generic X)

Status: open, awaiting the owner. R6 Q1 (the `sytrf`/`sysv` route) is
folded in as Q2; the owner's lean there was (a). The background below is
agent-authored.

## What the probe established (committed as `51b5a661`)

- The `syevd` translation makes one `cusolverDnXsyevd` call through
  `cusolver_wrap/generic.rs` (`Params` RAII + a device/host byte workspace
  pair) and a three-fact scalar mapping: `CUDA_DATA_TYPE`, `CUDA_W_TYPE`
  (real eigenvalues), `CUDA_COMPUTE_TYPE` (the operand's own category,
  complex included). The typed `Ssyevd`/`Dsyevd`/`Cheevd`/`Zheevd` calls
  and the per-dtype scalar trait are gone.
- The seam trait and the builder twin are untouched; all eigh suites pass
  (the f64 and c64 corpus cells at the canonical 1024x1024 fingerprint,
  `linalg_func::func_f64::eigh` 5/5 and `func_c64::eigh` 1/1, the f32/c32
  entry pair, both orders, the driver unit test).
- The `computeType` convention was confirmed against PyTorch
  (`CUDASolver.cpp`, `xsyevd_bufferSize<c10::complex<float>>` passes
  `CUDA_C_32F`, `CUDA_R_32F`, `CUDA_C_32F`) and CuPy (`_eigenvalue.py`,
  `type_v, type_w, type_v`). The wrong mapping (real computeType for a
  complex operand) was the whole c32 failure.
- Both references also keep the typed entries as their fallback: torch
  selects X under `USE_CUSOLVER_64_BIT`, cupy unless HIP. Neither ships
  X-only.
- `Xsytrf`/`Xhetrf` are gated to CUDA >= 13.4; this toolkit is 13.2, so a
  symmetric-indefinite X pair is impossible today.

## Q1 — the policy

Which rule should the crate adopt for translations that have both a typed
legacy entry and a generic X entry?

(a) **X when available, legacy only where the X entry is gated.** The
    generic entry is used whenever the built toolkit has it; typed calls
    stay only for routines whose X form is not compiled (today
    `sytrf`/`sytrf`'s family). This is what the probe demonstrates and
    what torch/cupy do.
(b) **Legacy everywhere, defer the generic API.** Keeps the per-dtype
    scalar traits, no `Params`/byte workspaces; the X work is parked (the
    probe would revert).
(c) **X everywhere**, which needs a CUDA >= 13.4 floor (`Xsytrf`) — a
    build-time requirement change, out of scope today.

Measured costs of (a):

- the named per-routine scalar trait disappears; 20 bound sites in 3 files
  become `T: CudaBlasFloat<Real: CudaDType> + CusolverScalar` (a shorter
  carrier may be preferred);
- `_work` thunks narrow to `pub(crate)` (they name the plumbing types), or
  the plumbing types become public API;
- `Params` is created per call (both references do the same; caching is a
  later optimisation);
- the eigh family is momentarily mixed: `syevd` on X, `sygvd` still typed
  (no `Xsygvd` in this campaign).

## Q2 — the sytrf/sysv route (R6 Q1, re-proposed)

The plumbing is now proven and paid for; `Xsytrs` needs only its wrapper
plus the byte pair.

(a) legacy `?sytrf` (`i32` pivots) + `astype::<i64>` + `Xsytrs`
    [owner's lean at R6],
(b) hand-written block solve on cuBLAS,
(c) defer the symmetric-indefinite quarter.

Added evidence: torch's `ldl_solve` is exactly (a) (legacy `?sytrf`,
`pivots.to(kLong)`, `Xsytrs`, no `params`); `Xsytrf` is 13.4-gated, so (a)
is the only way to have any X pair today.

## Q3 — the file name

`cusolver_wrap/x.rs` was renamed to `generic.rs` in the commit (NVIDIA
calls the `X*` family the generic API). Alternatives: `xapi.rs`, or split
`params.rs` + `workspace.rs`. Keep `generic`, or another word?

## Q4 — separate, small

Should f32/c32 gain corpus cells? The corpus has `func_f64` and `func_c64`
only, so the f32/c32 cells exist only in the hand-written `entry_develop`
tests — exactly where the compute-type bug surfaced. Not blocking.

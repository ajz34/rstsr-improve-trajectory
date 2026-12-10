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

## Ruling (owner, recorded 2026-12-09)

Q1 = (a), refined to a three-tier order:

1. **X entry ungated** -> use the X entry.
2. **X entry gated (any minimum CUDA -- 12.4/12.5/12.6 count the same as
   13.2/13.4), legacy entry ungated** -> use the legacy entry, and record the
   reason (the X floor) in that routine's translation doc. The age of the gate
   is irrelevant: a 12.6 floor is as much a gate as a 13.4 one (owner, same
   round). E.g. `Xgeev` (12.6) -> legacy `?geev` when `eig` lands; `Xlarft`
   (12.4/12.5) -> legacy `?larft` if ever needed.
3. **Both gated** -> compile-time branch on the toolkit version. No routine in
   the current campaign hits this tier; it is a policy slot, not a task now.

Checked: the legacy typed entries are ungated in cudarc 0.19.10 (no `cfg`
on `cusolverDnDsygvd`, `Dsytrf`, `Dpotrf`, `Dgetrf`, `Dgeev`, `Dlarft`,
`Dorgqr`), so tier 2 always has a fallback today.

The X-eligible surface is therefore exactly the **ungated** entries:
`Xgetrf`, `Xgetrs`, `Xpotrf`, `Xpotrs`, `Xgeqrf`, `Xgesvd`, `Xsyevd`,
`Xsyevdx`, `Xsytrs`, `Xtrtri` (plus the `Xgesvdp`/`Xgesvdr` and
`Xgesvdj*`/`Xsyevj*` families). Everything with a floor -- `Xlarft` 12.4,
`Xgeev`/`XsyevBatched` 12.6, `Xsyevj`? no, `Xpolar`/`Xstedc`/`Xsygvd`/
`Xsygvdx` 13.2, `Xhetrf`/`Xhetrs`/`Xsytrf` 13.4 -- stays on the legacy
typed entry.

### Can rstsr-cuda gate on cudarc's features? No.

Cargo features of a dependency are not exposed to the dependent crate:
`#[cfg(feature = "cuda-13040")]` inside `rstsr-cuda` names one of *its own*
features. cudarc additionally auto-detects the toolkit in its `build.rs`
(`detect_version_from_env` -> `cargo:rustc-cfg=feature="cuda-13020"`), so the
correct version is decided in cudarc's build and is not readable from us.

Options, if tier 3 is ever needed:

- mirror the features (`cuda-13040 = ["cudarc/cuda-13040"]`): mechanically
  works, but a manually enabled feature can promise a symbol the installed
  toolkit does not have (link-time failure), and cargo feature unification
  makes it sticky across the workspace. Not recommended.
- own `build.rs` that repeats the same probe (nvcc `--version`, `CUDA_VERSION`)
  and emits a private cfg (`cargo:rustc-cfg=rstsr_cuda_at_least_13_4`, declared
  with `cargo:rustc-check-cfg`): robust, and the only clean route. Costs a
  build script and duplicated version logic; add it only when tier 3 appears.

### Consequence for the work list

- `syevd`: X, ungated -- already compliant.
- `potrf`: `Xpotrf` ungated -> move to X.
- `sygvd`: `Xsygvd` is **13.2-gated**, legacy `?sygvd`/`?hegvd` ungated ->
  tier 2, **stays legacy** unless the supported floor is raised to 13.2 (a
  separate decision; this reverses the earlier "sygvd can move now").
- `getrf`, `geqrf`, `gesvd`: ungated X -> born on X.
- `sytrf`/`sysv`: `Xsytrf` 13.4-gated, legacy `?sytrf` ungated -> legacy +
  `astype` + `Xsytrs` (R6 (a)); the ruling makes (a) the policy-consistent
  answer, not merely a tolerated one.
- `getri`, `orgqr`: no X entry -> legacy.

### Answers on the R7 questions (owner, 2026-12-09)

- **Q2**: (a) confirmed -- legacy `?sytrf` + `astype` + `Xsytrs` for the
  symmetric-indefinite pair.
- **Q3**: the module is `cusolver_wrap/x_routine.rs` (renamed from
  `generic.rs`; `generic` read like a placeholder).
- **Q4**: f32/c32 checked locally and passing (the seven `c32` tests in
  `entry_develop`, including `eigh_entries_serve_f32_and_c32`); corpus cells
  for f32/c32 are deferred to a future round.

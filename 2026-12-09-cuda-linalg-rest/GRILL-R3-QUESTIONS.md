# Grill round 3 — the rest of the CUDA linalg surface

Agent-authored 2026-12-09. Round 2 was answered on screen; the answers are
transcribed below as agent-authored background (answers files are user-owned,
so no `GRILL-R2-ANSWERS.md` was created by the agent).

## Round-2 answers (verbatim / transcribed)

> **Q1**: "Okay. Some code can introduce additional kernel. Note that also
> some code can be using existing tensor operations like
> `for i in 0..k { [[i, i]] = T::one(); }` — this may can be
> `l.diagonal_mut().fill(T::one())`, which may be probably better."

> **Q2**: "Okay."

> **Q3**: "I may prefer (b) but see if trsm can work. If my memory correct,
> trtri is only a subset of trsm. But I want to ask a problem that maybe I
> misunderstanded, but is there two additional matmuls? You can show me the
> math formula in latex."

> **Q6**: "Well this is a question I haven't thought of. You may need to tell
> me what's the current shape of cupy and pytorch. I may consider that should
> use new drivers, and allow emulations if emulation can be controlled by
> flags."

> **Q4, Q5, Q7, Q8**: "Other questions follow your recommendation."

### Settled by round 2

- **Pivot layer**: device kernels (Q1). Existing tensor ops are preferred
  wherever they express the same bulk operation.
- **`ldl`**: the device split kernel, `defer ldl` as fallback if the complex
  2×2 blocks disagree with the CPU split (Q2).
- **`svd` driver names**: CUDA defaults to `"gesvd"`; an explicit `"gesdd"`
  is refused with `InvalidValue` (Q4).
- **Info rule**: `InfoRule { AnyNonzero, NegativeOnly }` returns (Q5).
- **Statement-parity ratchet**: a Rust test over `internal_run` bodies, with
  a declared normalization table and opt-out list (Q7).
- **Corpus repair**: all seven false statements in one `rstsr-agents` commit
  before code (Q8).
- **`diagonal_mut` adoption**: `for i in 0..k { l[[i, i]] = T::one(); }`
  (`rstsr-linalg-traits/src/ref_impl_blas.rs:2165-2167`) becomes
  `l.diagonal_mut(None).fill(T::one())` — k launches → 1 per slice. The
  `permute_l` branch's anti-diagonal scatter (`l[[i, r]] = one`) is not a
  diagonal and cannot use this; it stays a per-element write and is flagged
  as an m-launch edge on the device.

## 1. The inverse math (what the two routes cost)

`getrf` records the interchanges in `ipiv`; `getrs` (TRANS='N') applies them
to `B` first, then solves with `L` (unit lower) and `U` (upper):

```tex
P A = L U,\qquad
A = P^{-1} L U = P^{\mathsf T} L U,\qquad
A^{-1} = U^{-1} L^{-1} P .
```

`getrs` with `B = I` therefore returns

```tex
A^{-1} = U^{-1} L^{-1} (P I)
```

in one call: the pivots are applied to the identity, then two triangular
solves with `n` right-hand sides. Cost ≈ `n³` flops (two × `n³/2`), plus an
`n²` identity fill.

The `getri` route forms the two triangular inverses explicitly:

```tex
L^{-1},\ U^{-1}
\quad\Longrightarrow\quad
M = U^{-1} L^{-1}
\quad\Longrightarrow\quad
A^{-1} = M P,
```

which is exactly reference LAPACK's body (`lapack/SRC/dgetri.f`):
`DTRTRI('U', 'Non-unit')` at line 180, the blocked `DGEMM` + `DTRSM('Right',
'Lower', 'Unit')` loop that forms `U^{-1}L^{-1}` in place (lines 239–245),
and finally **column** interchanges by `DSWAP` in reverse order (lines
252–256) — i.e. right-multiplication by `P`.

So, answering "is there two additional matmuls?":

- **One `gemm`, not two.** `A^{-1} = (U^{-1} L^{-1}) P` needs one `n×n`
  product; the permutation is a gather (`laswp`-style, or the pivot kit's
  permutation kernel reading the reverse order). A second matmul appears
  only if `P` is materialised as a dense `n×n` matrix, which costs another
  `2n³` and is what `laswp` exists to avoid.
- **`trtri` is indeed the triangle-restricted `trsm`** (`X = trsm(A, I)`),
  so route (a)'s `getrs(I)` *is* the trsm route — the library runs the
  triangular solves for you, with the pivots included.

| route | calls per slice | flops | notes |
|---|---|---|---|
| (a) `getrf` + `getrs(I)` | 2 | `n³` | the identity fill is `n²`; pivots stay in the library |
| (b) `getrf` + `trtri(L)` + `trtri(U)` + `gemm` + perm | 6 (2 workspace queries) | `2n³/3 + 2n³ ≈ 2.67 n³` | LAPACK `getri`'s own body; one `gemm` + one permutation |

At `n = 4096` on this card (f64 at ~0.3 TFLOP/s): (a) ≈ 0.23 s, (b) ≈ 0.6 s.
Neither is more accurate — (b) forms the two triangular inverses and squares
their error growth in the product, while (a) keeps the solve triangular.

## 2. API generation: the fact check

### PyTorch (current main)

- `aten/src/ATen/native/cuda/linalg/CUDASolver.h` **defines**
  `USE_CUSOLVER_64_BIT` unconditionally for cuSOLVER ≥ 11.0, and
  `USE_CUSOLVER_64_BIT_XSYEV_BATCHED` for ≥ 11.7.1.
- Under that macro, `BatchLinearAlgebraLib.cpp`'s LU path is the 64-bit API:
  the comment "only use 64-bit path on ROCm when dimensions exceed int32
  range. cuSOLVER does not have this bug, so always use 64-bit on CUDA"
  next to `#ifdef USE_CUSOLVER_64_BIT`; `lu_factor` runs
  `lu_factor_looped_cusolver` → `solver::getrf` (the `X` form).
- **SVD is the exception**: `svd_cusolver_gesvd` (legacy typed `gesvd`,
  with `svd_cusolver_gesvdj` as the non-converging fallback).
- `Xgeev` sits behind the same macro (the dev-discuss thread reuses the
  64-bit flag for the new interface).
- No cuSOLVER math-mode/emulation API is exposed (only the cuBLAS handle's
  math mode, per `COMPUTE-MODES.md`).

### CuPy 14.1.1 (installed here; read from the package source)

- `cupy/linalg/_eigenvalue.py:52-71`: **`eigh` uses the X API** —
  `cusolver.xsyevd_bufferSize` / `cusolver.xsyevd` with
  `cusolver.createParams()`, device **and host** workspaces; the legacy
  `ssyevd/dsyevd/...` path remains only for HIP.
- `cupy/linalg/_decomposition.py:559-580`: **`svd` uses the legacy typed
  `gesvd`** (`cusolver.dgesvd`, `rwork = NULL` on CUDA), with
  `_gesvdj_batched` for the small/batched path (`:441`).
- `cupy/linalg/_decomposition.py:380-390`: **`qr` uses legacy `orgqr`**.
- Batched LU: cuBLAS `getrfBatched` (`cupy/linalg/_solve.py:265-302`).
- No `cusolverDnSetMathMode` / emulation binding in the shipped cusolver
  module (checked 2026-12-03 in `COMPUTE-MODES.md`).

So neither framework is uniformly one generation: **PyTorch is X for
LU/solve, legacy for SVD; CuPy is X for eigh, legacy for SVD/QR**. Both
expose **no** cuSOLVER precision knob.

### What the X API would cost and buy here

- **Buy**: the only route where f64 emulation engages (P8: needs math mode
  **and** `EAGER` strategy; `potrf` n=4096 **+5 %**, `getrf` n=1024 **−25 %** —
  low value on this card); 64-bit dims (no real gain at our sizes);
  pivots uniformly `i64`, which removes the `sytrf` `i32` / `Xsytrs` `i64`
  mismatch outright.
- **Cost**: a second machine-layer shape — `cusolverDnParams_t` RAII,
  `cudaDataType`/`computeType` mapping, a **host** workspace buffer, buffer
  sizes returned as a `(device, host)` pair, and the workspace cache keyed
  by mode × strategy.
- **Gaps the X API cannot fill** (verified in cudarc 0.19.10's bindings):
  no `Xorgqr`/`Xungqr`, no `Xlaswp`, no `Xtrsm` — so `qr` needs legacy
  `orgqr`, and a laswp-style permutation stays legacy `laswp` (i32) or the
  campaign's own kernel.
- **`Xgesvd` has no `superb` output**, while the CPU's `gesvd` builder
  exposes it (`rstsr-blas-traits/src/lapack_svd/gesvd.rs:21`) and its driver
  test asserts `shape == [k-1]` on the economy path
  (`blas_tests_impl/driver_impl/f64/svd_layout.rs:236-240`). Adopting
  `Xgesvd` makes `superb` permanently empty — a visible driver-level
  difference.
- **`Xsytrs` is unavoidable**: there is no legacy `sytrs` at all, so
  `solve_symmetric` pays for the X machine layer (params + host workspace)
  regardless of the policy chosen.

## Round 3

❓ **Q1** — **Which routines take the X (64-bit) API?**

Given that the X layer is unavoidable for `Xsytrs`, the question is how far
to spread it:

- **(a) Minimal X**: legacy everywhere it exists; `Xsytrf`(or legacy
  `sytrf`) + `Xsytrs` only. No math-mode/emulation flag this campaign (it
  would be a no-op on legacy entries); pivots stay mixed (`i32` for getrf,
  `i64` for sytrf). Cheapest by ~300 lines of machine layer.
- **(b) X for the LU and SY families** (recommended): `Xgetrf`/`Xgetrs`,
  `Xsytrf`/`Xsytrs`; legacy `gesvd` (keeps `superb`), legacy
  `geqrf`+`orgqr`, legacy `gesv`. Build the math-mode/emulation plumbing as
  a **device-scoped** opt-in (`DeviceCuda` setter, default native/pedantic;
  the workspace cache keyed by mode × strategy) since the X layer exists
  anyway. Uniform `i64` pivots for LU and SY. This is PyTorch's own split
  (X for LU/solve, legacy for SVD).
- **(c) X everywhere it exists** (`Xgeqrf` too): qr still needs legacy
  `orgqr`, so it buys one extra `i64` dim and costs a substitution row;
  not recommended.

➡️ **(b)**, unless the ~300 lines of machine layer matter more than the
uniform `i64` pivots and a flag that can actually act. The flag's default
stays native either way (P8's −25 % on `getrf` under emulation).

---

❓ **Q2** — **`inv`: `getrs(I)` (a) or `trtri`+`gemm`+perm (b)?**

The math is in §1 above: (a) is one `getrs` call (~`n³` flops), (b) is
reference `getri`'s body (~`2.67 n³`, one `gemm` + one permutation, six
calls per slice). Both are declared compositions (cuSOLVER has no `getri`).

➡️ **(a)** — 2.7× fewer flops, 2 calls instead of 6, and the solve form is
at least as stable as forming the two triangular inverses. (b) is the right
answer only if you want the twin to mirror `getri`'s *body* rather than its
call, which costs performance and buys no parity (both are exceptions).

## Settled by derivation (no question needed)

- **`lu_solve`** twins the CPU body (`trsm` + the pivot kit's permutation
  kernel), not `getrs`: the public `piv` is a 0-based `usize` device tensor,
  while `getrs` wants the library's base-1 pivots — the twin needs no
  conversion, and it matches the CPU text.
- **`det`/`slogdet`** use one fused per-slice kernel over the factors and
  pivots (the parity walk is not expressible with existing ops) writing both
  scalars into the output slices.
- **`ldl`** keeps the split kernel (Q2 of round 2); it reads whichever
  pivot dtype the chosen `sytrf` produces.
- **`solve_symmetric`** is `sytrf` + `sytrs` (X pair — there is no legacy
  `sytrs`), no conversion kernel under Q1(b).
- **Non-square bridge**: generalise the existing square-only
  `pack_r2c`/`unpack_c2r` in place (`crates-device/rstsr-cuda/src/linalg/
  layout.rs:69-115`) — square callers (the eigensolver path) are unchanged,
  and one implementation beats a second wrapper.
- **`diagonal_mut(None).fill(T::one())`** replaces the shared
  `ref_impl_lu_into_f` loop (k launches → 1 per slice); the `permute_l`
  anti-diagonal scatter stays a per-element write.

## Held for the plan (not questions)

- The `PLAN.md` phase/commit split for one branch + one PR (Q7 of round 1).
- The `cusolver_wrap` shape: `Params` RAII, `(device, host)` workspace
  sizes, the mode × strategy cache key, and where the device-scoped opt-in
  lives.
- The corpus-repair commit (round-2 Q8: all seven) and the ratchet's
  normalization table (round-2 Q7).

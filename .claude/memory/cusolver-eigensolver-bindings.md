---
name: cusolver-eigensolver-bindings
description: cudarc 0.19.10 cuSOLVER eigensolver inventory (read 2026-12-06) - syevd/syevj/sygvd/sygvj + _bufferSize + the SyevjInfo API all bound for f32/f64/c32/c64 with the "he" stem for complex (no Csyevd names); no syev/sygv, no Xggev (not exported either), Xgeev bound; W is real for every dtype and must exist before the workspace query; B destroyed by sygvd; the row-major uplo-flip trick writes V^T/V^H into the buffer (eigh needs one conjugate-transpose, eigvalsh none)
metadata:
  type: reference
---

Source: `~/Git-Others/cudarc` 0.19.10 @ `ec1cac7`, `src/cusolver/sys/mod.rs`;
headers `/usr/local/cuda-13.2/include/cusolverDn.h` (cuSOLVER 12.2.0.1);
full sheet in `2026-12-06-cuda-eigh/FACTS-cudarc-cusolver-bindings.md`.

**Bound (ungated, all four dtypes, each + `_bufferSize`)**: `cusolverDn{S,D}syevd`,
`{S,D}syevj`, `{S,D}sygvd`, `{S,D}sygvj`; the complex forms are
`{C,Z}heevd`/`heevj`/`hegvd`/`hegvj` — there is no `Csyevd` anywhere (a
`duplicate_item` table must name the full routine per row, four rows, not a
stem). Also `syevjBatched`, `syevdx`/`heevdx`, `sygvdx`, `Xsyevd`,
`XsyevBatched` (12.6+), `Xsygvd` (`cuda-13020+`, satisfied by nvcc 13.2 →
`cuda-13020`), `Xgeev`/`Xgeev_bufferSize` (ungated). `SyevjInfo`: type alias
`syevjInfo_t`, `cusolverDnCreateSyevjInfo` (:1565), `DestroySyevjInfo`
(:2173), `XsyevjSet{Tolerance,MaxSweeps,SortEig}`, `XsyevjGet{Residual,Sweeps}`
— no RAII wrapper in cudarc. Enums `cusolverEigMode_t {NOVECTOR=0,
VECTOR=1}` (= `jobz`), `cusolverEigType_t {_1=1,_2=2,_3=3}` (= `itype`,
passed as the enum right after `handle`).

**Not bound / nonexistent**: plain `syev`/`sygv` (the CPU `"ev"`/`"gv"`
drivers); `Xggev` — neither bound nor exported by cuSOLVER 12.2 (`nm -D`
count 2 = `Xgeev` + `_bufferSize`), so the non-symmetric generalized
problem has no GPU routine; no Schur form (`gees`/`trsyl`).

**Signatures (D)**: `syevd(handle, jobz, uplo, n: i32, A: *mut T, lda, W:
*mut T::Real, work: *mut T, lwork, info: *mut i32)`; `syevj(.., info, params)`;
`sygvd(handle, itype, jobz, uplo, n, A, lda, B: *mut T, ldb, W, work, lwork,
info)`; `sygvj(.., info, params)`. Every `_bufferSize` takes `W` (alignment
only) — `w` must be allocated BEFORE the query; the Jacobi queries take
`params`. `work` counts `T` elements (as potrf). Runtime resolution:
`fallback-dynamic-loading` → a missing symbol panics at first call inside
cudarc's `load()`, never at compile time.

**Layout consequence (derived, to verify on hardware = probe P6)**: a
row-major buffer read column-major is `Ā` (complex) / `A` (real); with
`uplo.flip()` the eigenvalues are right and the caller's valid triangle is
read, but the library writes the eigenvectors of `Ā` (`v̄`) column-major, so
the row-major reading of the buffer is `Vᴴ` (complex) / `Vᵀ` (real). An
`eigh` twin therefore needs one in-place conjugate-transpose after the call
(`jobz='V'` only); `eigvalsh` is zero-copy in both orders. The CPU driver
instead packs (transpose in, transpose out: `driver_impl/lapack/eigh/syevd.rs:39-85`).

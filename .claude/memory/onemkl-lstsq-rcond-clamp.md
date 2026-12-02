---
name: onemkl-lstsq-rcond-clamp
description: 2026-12-02 oneMKL 2026.2 treats a degenerate rcond (<=0 or >=1) as a zero cutoff in ?GELSD (ranks every non-zero singular value) where reference LAPACK/OpenBLAS/MKL<=2026.1 clamp to eps per DLALSD; visible only when s_min is ~eps*s_max, so rstsr's rank-deficient lstsq case returns 512 vs 511; default rcond path agrees everywhere; not the ?lasd2 64-eps deflation fix (0.3.34 has it, still 511)
metadata:
  type: reference
---

Probed 2026-12-02 with `2026-12-02-onemkl-lstsq-rcond/probe_gelsd.py` (ctypes `dgelsd_` on
rstsr-test-manifest `a-f64.npy` reshaped 1024x512 with `a[:,2] = a[:,0] + a[:,1]`, exact rank 511,
`b = b-f64.npy[:1024]`). Libraries: OpenBLAS 0.3.32 (Ubuntu 24.04), OpenBLAS 0.3.34 (conda
`libopenblasp-r0.3.34.so`), oneMKL 2026.1 / 2026.2 (`libmkl_rt.so`, `MKL_THREADING_LAYER=GNU`).

## Facts

- Reference LAPACK `SRC/dlalsd.f:239` clamps `RCOND <= 0` and `RCOND >= 1` to `EPS`; netlib master
  still does. oneMKL 2026.2 behaves as if the clamp were `RCND = 0` instead: for those degenerate
  requests it counts every non-zero singular value (rank 512 here).
- Rank vs rcond (OBlas 0.3.32 / 0.3.34 / MKL 2026.1 / MKL 2026.2): `1024eps` 511/511/511/511,
  `eps` 511/511/511/511, `1e-16` 511/511/511/**512**, `1e-13` 511/511/511/511, `0.5` 224 for all,
  `0` 511/511/511/**512**, `1.0` or `2.0` 511/511/511/**512**, `1e-20` 512 everywhere.
- The only purely numeric row is `rcond = 1e-16` (cutoff 6.29e-15): `s[511]` is 7.3e-16 (2026.1),
  1.2e-15 (0.3.32), 3.1e-15 (0.3.34), 9.07e-15 (2026.2), so only 2026.2 crosses. `s[0]` ≈ 62.9079
  everywhere and `s[510]` ≈ 9.5756 everywhere.
- Not the ?lasd2 deflation tolerance (Reference-LAPACK #255, 8·eps -> 64·eps, in OpenBLAS 0.3.34):
  0.3.34 still reports 511 at the default rcond. PyTorch #202596/#203059 are about that DLASD2 bug
  in MKL 2024.2, unrelated to this clamp.
- rstsr response: `18b08e1` on `261202/device-rpath-dev-link` relaxes the explicit-rcond block to
  `511..=512`, adds f64/c64 `test_lstsq_well_conditioned` (cond ≈ 5) and documents the
  backend-dependent corner; the MKL tests README records it as a tolerated divergence.
- oneMKL 2026.2 release notes do not mention the change (not reported upstream).

# 2026-12-02 — oneMKL 2026.2 changes the degenerate `rcond` clamp in `?GELSD`

- **Date**: 2026-12-02 (Asia/Shanghai).
- **Task**: explain why rstsr's rank-deficient `lstsq` case reports rank 512 on
  oneMKL 2026.2 but 511 on MKL 2026.1, AOCL 6.0.1 and OpenBLAS, and decide
  whether it is a numerical-stability defect to fix or a test to relax.
- **Status**: diagnosis complete. The flip is not numerical drift — oneMKL 2026.2
  treats a degenerate `rcond` as a zero cutoff. rstsr relaxed that one assertion
  and added well-conditioned f64/c64 cases (commit `18b08e1`).

## Provenance

| item | value |
|--|--|
| rstsr | branch `261202/device-rpath-dev-link` @ `18b08e1`, base `main` @ `996d755` |
| failing test | `crates-device/rstsr-mkl/tests/linalg_func/func_f64/lstsq.rs::test_lstsq`, the `rcond = 1.0` block (symlink of `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/lstsq.rs`) |
| matrix | `rstsr-test-manifest` `a-f64.npy`, 1024×512 with `a[:, 2] = a[:, 0] + a[:, 1]` (exact rank 511); `b = b-f64.npy[:1024]`, `nrhs = 1` |
| libraries | OpenBLAS 0.3.32 (Ubuntu 24.04 `libopenblas0-openmp`), OpenBLAS 0.3.34 (conda `libopenblas-0.3.34-openmp_h156ec52_2`, `libopenblasp-r0.3.34.so`), oneMKL 2026.1 and 2026.2 (`libmkl_rt.so`, `MKL_THREADING_LAYER=GNU`) |
| reference source | netlib LAPACK master at `~/Git-Others/lapack`, `SRC/dlalsd.f` |
| CPU | Cooperlake (single machine, 2026-12-02) |
| reproducer | `python3 probe_gelsd.py <lib> [<fixtures-dir>]` with `RCOND_MODE=def\|eps\|e16\|e13\|half\|zero\|one\|two\|tiny` (ctypes only, no rstsr build) |

## The mechanism

`?gelsd` calls `?lalsd`, which sets the rank tolerance (`SRC/dlalsd.f:239`):

```fortran
IF( ( RCOND.LE.ZERO ) .OR. ( RCOND.GE.ONE ) ) THEN
   RCND = EPS
ELSE
   RCND = RCOND
END IF
```

Reference LAPACK therefore answers "machine precision" for `rcond <= 0` and
`rcond >= 1`. oneMKL 2026.2 answers "zero cutoff" for the same requests: every
non-zero computed singular value is counted. On this fixture the smallest
singular value is rounding noise around `ε·s_max` while the true value is 0, so
the two conventions differ (511 vs 512) where the default cutoff
(`1024·ε·s_max ≈ 1.4e-11`) does not.

## Evidence: rank vs `rcond`

| `rcond` | OpenBLAS 0.3.32 | OpenBLAS 0.3.34 | MKL 2026.1 | MKL 2026.2 |
|--|--|--|--|--|
| `1024·ε` (rstsr default) | 511 | 511 | 511 | 511 |
| `ε` | 511 | 511 | 511 | 511 |
| `1e-16` | 511 | 511 | 511 | **512** |
| `1e-13` | 511 | 511 | 511 | 511 |
| `0.5` | 224 | 224 | 224 | 224 |
| `0` (and `-1`) | 511 | 511 | 511 | **512** |
| `1.0` (and `2.0`) | 511 | 511 | 511 | **512** |
| `1e-20` | 512 | 512 | 512 | 512 |

The same numerical drift shows up in the singular values themselves
(default `rcond`; `s[510] ≈ 9.5756` in every build):

| library | `s[0]` | `s[511]` (true value 0) |
|--|--|--|
| OpenBLAS 0.3.32 | 62.9078536634286891 | 1.2095974531911e-15 |
| OpenBLAS 0.3.34 | 62.9078536634287175 | 3.1202288290088e-15 |
| MKL 2026.1 | 62.9078536634286891 | 7.3177970670290e-16 |
| MKL 2026.2 | 62.9078536634287246 | 9.0671993829103e-15 |

So `s[511]` alone spans 12× across builds, but stays three to four orders below
the default cutoff — only the hand-set `rcond = 1e-16` row (cutoff `6.29e-15`)
isolates that numeric drift, and only MKL 2026.2 crosses it there. Every other
divergence is the semantic clamp change above.

## Rejected hypothesis: the `?lasd2` deflation tolerance

Reference-LAPACK #255 raised the `?lasd2` deflation tolerance from `8·ε` to
`64·ε` to match `?lasd7` (merged 2026-06-11). OpenBLAS 0.3.34 vendors that line
(`lapack-netlib/SRC/dlasd2.f:400`), while OpenBLAS 0.3.32 and MKL 2026.1 still
carry `8·ε`; all three report rank 511, and MKL 2026.2's default-`rcond` rank is
511 as well. The deflation tolerance is therefore not the explaining variable —
the `rcond` sweep above is. (PyTorch #202596/#203059 discuss that DLASD2
deflation bug for MKL 2024.2; it is a different, unrelated defect.)

## rstsr response

- Not a stability defect and not a `?gelsd` regression: on the default path all
  four libraries agree (rank 511, `s` fingerprints within 1e-8).
- `18b08e1`: the explicit-`rcond` block now requires one of the two defensible
  ranks (`511..=512`); `test_lstsq_well_conditioned` added for f64 and c64
  (identity + `0.2 · fixture`, condition number ≈ 5) so an ordinary problem keeps
  strict fingerprint assertions; the docstring notes that degenerate `rcond`
  results are backend-dependent, and the MKL tests README records the tolerated
  divergence.
- A caller who wants the reference clamp on oneMKL 2026.2 can pass a positive
  `rcond < 1` (e.g. `eps`) explicitly.
- Vendor documentation: the oneMKL 2026.2 release notes do not mention the
  change; not reported upstream.

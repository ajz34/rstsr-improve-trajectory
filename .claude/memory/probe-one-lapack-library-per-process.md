---
name: probe-one-lapack-library-per-process
description: "ctypes portability probes across LAPACK builds: one library per process. With MKL loaded first, AOCL libflame's complex ?hetrf/?sytrf returned a different permutation and NaNs, while AOCL alone (or after the OpenBLAS builds) matched SciPy to 5.6e-10. Also: gfortran scalars must be passed byref (a by-value n/lwork segfaults)."
metadata:
  type: feedback
---

Observed 2026-11-26 while measuring `ldl` fingerprint portability for the
`schur` / `ldl` campaign (scratch probes in `/tmp/schur_ldl_probe/`).

## Symptom

One Python process loaded system OpenBLAS, conda OpenBLAS 0.3.34, MKL
2026.1 and AOCL 5.3.0 `libflame.so` through `ctypes.CDLL` and called each
library's `?sytrf` / `?hetrf` in turn (SciPy post-processing on the raw
factor, compared with `scipy.linalg.ldl`):

| libraries loaded before AOCL | AOCL real `dsytrf` | AOCL complex `zhetrf` / `zsytrf` |
|--|--|--|
| none | agrees with SciPy | agrees with SciPy (≤ 5e-10, same `perm`) |
| system + conda OpenBLAS | agrees | agrees |
| MKL (then AOCL) | agrees | **wrong `perm`, fingerprints off by 1e4, `nan` for `zsytrf`** |

`dladdr` confirmed each handle's symbols resolved to its own library, so it
is not a plain symbol-name clash; the mechanism was not investigated (MKL's
`dlopen`ed layers entering the global scope is the likely cause). The real
routines were never affected.

## Rule

- **One LAPACK library per probe process.** Loop the libraries in the
  shell (`for lib in ...; do python probe.py $lib; done`), never inside
  the script. A cross-library discrepancy seen in a mixed process is a
  probe artifact until reproduced in a clean one.
- `LD_LIBRARY_PATH` must contain `~/aocl/5.3.0/gcc/MT/lib_LP64` for
  `libblis-mt.so.5` even when only loading `libflame.so` by full path.
- gfortran-ABI routines take every scalar by reference: pass
  `ctypes.byref(c_int(n))`; a by-value `n` / `lwork` segfaults (exit 139)
  inside the first call.
- Symbol-resolution check: `dladdr1` on `handle.routine_` (see
  `/tmp/schur_ldl_probe/who.py` while it lasts).

The rstsr test suites are unaffected: each device crate links exactly one
LAPACK implementation.

## Measured `ldl` portability (clean processes, manifest data at 1024)

`perm` identical on all four libraries for f64 `a+aᵀ`, c64 Hermitian
`a+aᴴ` and c64 symmetric `a+aᵀ`, lower and upper. Fingerprint deltas
against SciPy 1.18.1: `lu` ≤ 9e-11, `d` ≤ 5.6e-10 (c64 element-wise
modulus, the test suite's quantity: ≤ 5.6e-10). House tolerance 1e-8.

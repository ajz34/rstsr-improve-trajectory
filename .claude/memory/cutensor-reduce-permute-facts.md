---
name: cutensor-reduce-permute-facts
description: 2026-11-27/29 cuTENSOR 2.7.0 probe 2 on the RTX 5070 - reduce/permute/contract correct with arbitrary input strides and into strided or column-major views (nothing written outside the view), rank-0 output accepted with nullptr arrays, identity permutation allowed, Hadamard/outer/A-only-label contractions ok, diagonal-by-view ok; C must be a valid pointer even at beta=0 (nullptr -> INVALID_VALUE at execute; NaN-filled C or C=D is fine, not read); extent mismatch in a contraction is NOT rejected at create (INTERNAL_ERROR at estimate and plan -> never executable; reduction/permute INVALID_VALUE only at plan); duplicate label [i,i] accepted silently as a sum-of-strides diagonal; output label absent from every input rejected only when extent > 1; probe binary NEEDED entry is the SONAME (libcutensor.so.2 must resolve at run time)
metadata:
  type: reference
---

Probed 2026-11-27, record completed 2026-11-29 (`2026-11-27-cuda-einsum-cutensor/probe2/`:
`probe2.cu`, `PROBE2-REPORT.md`, `results/{main,null,d7x,b6dbg}.log`; `bin/` and `lib/` are
gitignored). One process, one handle, groups A (reductions) A8 B (permutations) C (diagonal) D
(contraction semantics) X (alignment, accumulate forms); 42 ok / 1 FAIL / 1 ERR / 5 DIFFERS.

Correct, against host oracles (max abs err <= 3.6e-15, most exactly 0):

- reductions `ij->j`, `ij->i`, `ijk->k`, `ijk->ki` over stepped slices, into strided outputs
  (every 2nd element) and rank-0 outputs (`numModes = 0`, nullptr arrays); `opA = CONJ` in a
  reduction; in-place `D += sum` and a separate C at any beta;
- permutations `ij->ji`, `ijk->kij`, identity (a strided copy, allowed), `i->ij` broadcast by an
  omitted extent-1 mode, destinations that are strided views or column-major; neighbours of the
  destination view untouched (element dump in `b6dbg.log`);
- diagonal by view (`ii->i` extent 13 stride 14; `iij->j`, `iij->ij`, `iij,jk->ik`);
- contractions: Hadamard (zero contracted modes), outer (no shared label), A-only label
  contracted (`ij,jk->k`), output order free (`ij,jk->ki`), `beta = 0` with C a NaN buffer and
  with C = D (not read), in-place accumulate (`beta = 1`, C = D), complex alpha.

Differs from documented / expected:

- `C = nullptr` at `beta = 0` is `INVALID_VALUE` at `cutensorContract` and `cutensorReduce` (a
  NaN-filled C is fine): always pass a valid pointer, the wrapper's `c = None` (C is D) is right.
- An extent mismatch is not rejected at operation creation. Contractions: `INTERNAL_ERROR` at
  `cutensorEstimateWorkspaceSize` and at `cutensorCreatePlan` when called directly -> never
  executable. Reduction / permutation: `INVALID_VALUE` only at `cutensorCreatePlan`. The caller's
  own extent check is the gate (an einsum executor: the parser's).
- A duplicate label `[i, i]` in one operand is accepted through plan creation with no diagnostic
  and reads a sum-of-strides diagonal (strides (7,7) -> `A[14 i]`, the true diagonal). Use an
  explicit diagonal view; the wrapper refuses duplicates.
- An output mode present in no input is `INVALID_VALUE` at create only when its extent is > 1;
  an extent-1 mode kept explicitly in an input descriptor works with any positive stride.
- Numerics: GPU f64 sum of 1e6 uniform values is 5 ulp from a long-double reference (rel 9.5e-16);
  a sequential host double sum is 52 ulp off (9.5e-15).
- The handle stays usable after every error (valid calls after ERR / DIFFERS all passed).

Build gotcha: the probe binary's `NEEDED` entry is the SONAME `libcutensor.so.2`, so with only a
`libcutensor.so` symlink the link succeeds and the load fails; create both symlinks in the
`LD_LIBRARY_PATH` dir. `#include <cuComplex.h>` for `cuDoubleComplex`. Probe-harness lessons
(the sub-agent's own): a 3-D stepped slice needs a consistent stride triple, and a sentinel with
a nonzero imaginary part never bit-matches a real tensor.

# cuTENSOR probe 2 — reductions, permutations, contraction semantics (correctness only)

Fact-finding probe of NVIDIA cuTENSOR on this machine, second of two. No timing (the sibling `../probe/` does the
timing); every tensor is tiny (extents ≤ 64; the one exception is A8's 1e6-element sum, 8 MB, requested by the task).
Largest GPU allocation in the main run: 8 000 000 B (A8), otherwise ≤ 4 MiB workspace; total 12.3 MB per process.

Source: `probe2.cu` (single program, groups selected by argument). Raw logs: `results/main.log` (groups A A8 B C D X
in ONE process = one handle), `results/null.log` (C = nullptr, own process), `results/d7x.log` (extent-mismatched
contraction pushed to a plan, own process), `results/b6dbg.log` (dump of the B6 destination buffer).

## Environment

| item | value |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU, compute capability 12.0 (sm_120), 36 SMs, 8 GB |
| cuTENSOR | 2.7.0 pip wheel (`cutensor` in conda env `torch-gpu4pyscf`); `cutensorGetVersion()` = **20700** (decoded 2.7.0); compiled against cudart 13010; cudart at run time 13020 |
| library | `/home/a/miniconda3/envs/torch-gpu4pyscf/lib/python3.11/site-packages/cutensor/lib/libcutensor.so.2` (SONAME `libcutensor.so.2`, needs `libcublasLt.so.13` from `/usr/local/cuda/lib64`) |
| headers | `.../cutensor/include/cutensor.h`, `.../cutensor/include/cutensor/types.h` |
| CUDA | toolkit 13.2, `nvcc V13.2.78`, host compiler default of nvcc |

## Build and run (exact commands that worked)

```sh
cd /scratch/rstsr_pack/rstsr-improve-trajectory/2026-11-27-cuda-einsum-cutensor/probe2
L=/home/a/miniconda3/envs/torch-gpu4pyscf/lib/python3.11/site-packages/cutensor
mkdir -p lib bin results
ln -s $L/lib/libcutensor.so.2 lib/libcutensor.so      # for the linker
ln -s $L/lib/libcutensor.so.2 lib/libcutensor.so.2    # for the loader: the binary's NEEDED entry is the SONAME
./build.sh    # = nvcc -O2 -std=c++17 -arch=sm_120 -I$L/include probe2.cu -L$PWD/lib -L/usr/local/cuda/lib64 -lcutensor -o bin/probe2
./run.sh      # LD_LIBRARY_PATH=$PWD/lib:/usr/local/cuda/lib64
              #   bin/probe2 A A8 B C D X   | tee results/main.log
              #   bin/probe2 null           | tee results/null.log     (own process)
              #   bin/probe2 D7x            | tee results/d7x.log      (own process)
              #   bin/probe2 B6dbg          | tee results/b6dbg.log
```

Notes: with only `lib/libcutensor.so` the link succeeds but the binary records `NEEDED libcutensor.so.2` and fails to
start (`cannot open shared object file`) unless the SONAME name is also resolvable; hence the second symlink.
`#include <cuComplex.h>` is needed for `cuDoubleComplex`.

## Method

- Pipeline per check: `cutensorCreateTensorDescriptor` → op descriptor → `cutensorCreatePlanPreference(ALGO_DEFAULT,
  JIT_MODE_NONE)` → `cutensorEstimateWorkspaceSize(WORKSPACE_DEFAULT)` → `cutensorCreatePlan(limit = min(estimate,
  4 MiB))` → execute → `cudaStreamSynchronize` → `cudaGetLastError`. Every status is checked; the failing call is named
  in the ERR line. Nothing aborts on failure.
- Reference: host `std::complex<double>` loops over all index tuples of the involved modes (sums in double).
  Tolerance for `ok`: max abs error ≤ 1e-12 · max(1, max|ref|). Real data uniform in [-1, 1); complex data has
  independent random real and imaginary parts. Fixed seed (20261127); repeated runs of the same binary give
  bit-identical check lines.
- Scalars: reductions/permutations alpha = 1, beta = 0 as requested (extras X2/X3 use beta = 1 / alpha = 2, beta = 0.5);
  contractions alpha = 1.5 (c64: 1.5 − 0.5i), beta as stated. Scalar type: `double` for R_64F, `cuDoubleComplex`
  for C_64F, compute descriptor `CUTENSOR_COMPUTE_DESC_64F`.
- Input slices: "every 2nd row of a bigger buffer", base pointer at the allocation base (256 B alignment declared)
  except the X1 extras (base offset by one element, alignment 8 declared).
- `ws=a/b B` in a line = workspace limit / estimate in bytes (reductions estimate 131072 B; permutations and
  contractions of these sizes estimate 0). `untouched_ok=yes` = with the destination pre-filled by a sentinel, every
  element of the backing buffer outside the D view still holds the sentinel bit-for-bit.
- Verdicts: `ok`, `FAIL` (wrong numbers or: an invalid input was accepted all the way to a plan), `ERR` (status
  error where a result was expected), `DIFFERS` (invalid input rejected, but not with `INVALID_VALUE` at op creation),
  `info` (informational).

## A — reductions (`cutensorCreateReduction` / `cutensorReduce`, `opReduce = ADD`, beta = 0, C passed as D)

| id | tested | verdict / result | consequence for a Rust einsum executor on cuTENSOR |
|---|---|---|---|
| A1 | `ij->j`, A = 7×13 every-2nd-row slice (strides 26,1), D contiguous | ok, 8.9e-16 | leading-axis sums run directly on non-packed views with the strides passed as-is (no pre-copy) |
| A2 | `ij->i`, same A | ok, 8.9e-16 | same for the trailing axis |
| A3 | `ijk->k`, A = 5×7×13 slice (strides 182,13,1) | ok, 1.8e-15 | several axes are reduced in one call |
| A4 | `ijk->ki`, D contiguous as (13,5), modeD = [k,i] | ok, 0 | the einsum output order can be requested directly from the reduction (no final permute) |
| A5a | `ij->` full reduction, rank-0 D (numModes = 0, nullptr extent/stride/mode arrays) | ok, 3.6e-15 | scalar outputs need no extent-1 workaround (A5b/A5c therefore not run) |
| A6 | `ij->j`, c64, `opA = CONJ` | ok, 4.6e-16 | `conj` of a reduced operand is done by the reduction (D = Σ_i conj A[i,j]), no materialized conj |
| A7 | A allocated (1,13), described with modes [j] only; `j->j` | ok, 0 | dropping an extent-1 mode from the input is accepted (nothing reduced) |
| A8 | f64 sum of 1e6 values (`i->`, rank-0 D) vs host sums | info: GPU 5 ulp from the long-double sum (rel 9.5e-16); sequential host double sum 52 ulp off (rel 9.5e-15); normalized by Σ\|x\|: 6.0e-19 vs 5.9e-18 | cuTENSOR f64 reductions are more accurate than a sequential host double sum, but not bit-identical to it (≈1e-15 relative) |

An earlier run of A8 on different random data (log superseded) gave rel(gpu, long double) = 1.4e-16 and
rel(host sequential, long double) = 4.8e-15.

## B — permutations (`cutensorCreatePermutation` / `cutensorPermute`, alpha = 1)

| id | tested | verdict / result | consequence |
|---|---|---|---|
| B1 | `ij->ji`, A = 7×13 slice (strides 26,1), D contiguous (13,7) | ok, 0 | transposes read a strided view directly |
| B2 | `ijk->kij` (task text `kia`, read as the 3-way permute), A = 5×7×13 slice | ok, 0 | multi-axis permutes exact |
| B3 | `i->ij`, A one mode, D (7,13) | ok, 0 | broadcast = omit the mode in the input |
| B4 | `ij->ij` identity (A slice → D contiguous) | ok, 0 | identity permutations are accepted (strided copies can go through `cutensorPermute`) |
| B5 | `ij->ji`, c64, `opA = CONJ` | ok, 0 | conjugate transpose in one call |
| B6 | `ij->ji` into every 2nd row of a (14,13) buffer, modeD = [j,i], strides (1,26) | ok, 0, untouched_ok=yes | results can be written straight into a slice of a larger tensor; neighbours are not written |
| B7a | A allocated (1,13), modes [j] → D [j] | ok, 0 | trivial copy accepted |
| B7b | A allocated (7,1), modes [i] → D [i,j] (7,13) | ok, 0 | the real `i->ij` broadcast from an (m,1) allocation works |
| B6b (extra) | reduction `ij->i` into D with stride 2 | ok, 2.2e-16, untouched_ok=yes | reductions also honour a strided destination |
| B6c (extra) | contraction into D strides (10,1) (every 2nd row of (14,5)) | ok, 8.9e-16, untouched_ok=yes | contractions honour a sliced destination |
| B6d (extra) | contraction `ij,jk->ki` into D strides (1,10) in a (14,5) buffer | ok, 6.7e-16, untouched_ok=yes | transposed-and-sliced destination honoured |
| B6e (extra) | identity permutation into D strides (26,1) | ok, 0, untouched_ok=yes | — |
| B6f (extra) | `ij->ji` into a column-major (interleaved, gap-free) D, strides (7,1) | ok, 0, untouched_ok=yes | — |

`results/b6dbg.log` is the element dump behind B6 (pattern `A[i,j] = 1 + 10i + 100j`): the seven even rows hold the
transposed pattern, the seven odd rows still hold the sentinel.

## C — diagonal through a strided view (no special cuTENSOR feature used)

| id | tested | verdict / result | consequence |
|---|---|---|---|
| C1 | `ii->i`: A (13,13) row-major, view = 1 mode, extent 13, stride 14; copy to contiguous D | ok, 0 | `einsum('ii->i')` = a permutation of a rank-1 strided view |
| C2 | `iij->j`: view (13,5) strides (70,1) of a (13,13,5) tensor, reduce i | ok, 2.2e-16 | diagonal of two axes + reduction works on the view |
| C3 | `iij->ij`: same view copied to contiguous (13,5) | ok, 0 | — |
| C4 | `iij,jk->ik`: same view contracted with (5,11), alpha 1.5 | ok, 8.9e-16 | a diagonal view is accepted as a contraction operand |

## D — contraction semantics (`cutensorCreateContraction` / `cutensorContract`)

| id | tested | verdict / result | consequence |
|---|---|---|---|
| D1 | `ij,jk->ik`, beta = 0, C = separate NaN-filled buffer, D pre-filled NaN, alpha 1.5 | ok, 1.1e-15 | with beta = 0, C is not read and D is fully overwritten (C need not be initialised) |
| D1c (extra) | beta = 0 with C = D (same NaN-filled buffer) | ok, 1.1e-15 | passing the output pointer as C is safe when beta = 0 |
| D1b (own process) | beta = 0 with **C = nullptr** | ERR `CUTENSOR_STATUS_INVALID_VALUE @cutensorContract` | C must be a valid pointer even when beta = 0 (pass D) |
| R1null (extra, own process) | reduction, beta = 0, C = nullptr | ERR `CUTENSOR_STATUS_INVALID_VALUE @cutensorReduce` | same for reductions |
| D2 | in-place accumulate, D = C (same buffer), beta = 1 | ok, 8.9e-16 | `out += einsum(...)` is one call |
| D3 | `ij,jk->k` (mode i only in A) | ok, 1.8e-15 | a mode present in one input only is contracted in the same call |
| D4a | `ij,ij->ij` (zero contracted modes) | ok, 2.2e-16 | Hadamard products are accepted by `cutensorCreateContraction` |
| D4b | `ij,k->ikj` (outer, zero contracted modes) | ok, 1.1e-16 | outer products likewise |
| D5a | `ik,kn->in`, A allocated (1,5) described with modes [k] only, D modes [i,n] extent (1,11) | ERR `CUTENSOR_STATUS_INVALID_VALUE @cutensorCreateContraction` | an output mode absent from every input is rejected at creation: an extent-1 mode cannot be dropped from the input if it stays in the output |
| D5a1 (extra) | same, A described with the extent-1 mode: modes [i,k] extents (1,5), strides (5,1) | ok, 4.4e-16 | keeping the extent-1 mode explicitly works |
| D5a2 (extra) | as D5a1, strides (1,1) | ok, 1.1e-16 | the stride of an extent-1 mode may be any positive value |
| D5a3 (extra) | as D5a1, strides (3,1) | ok, 4.4e-16 | — |
| D5b | `mk,kn->mn`, A allocated (7,1) described with modes [i] only, D (7,11) | ok, 4.4e-16 | real broadcast by omitted mode works when the mode exists in an input |
| D6 | `ij,jk->ki`, D contiguous as (5,7), alpha 1.5, beta 0.3 (C = D) | ok, 8.9e-16 | einsum's explicit output order needs no final permute after a contraction |
| D7 | extent mismatch on contracted mode k (3 in A, 4 in B); never executed | DIFFERS: create `SUCCESS`, estimate `CUTENSOR_STATUS_INTERNAL_ERROR`, plan skipped (D7x: direct `cutensorCreatePlan` → `INTERNAL_ERROR`) | cuTENSOR does not validate extents at op creation; the executor must validate extents itself (the error code is INTERNAL_ERROR, not INVALID_VALUE) |
| D7c (extra) | batched mode j = 13 in A, 12 in B (`ij,ij->ij`) | DIFFERS: create `SUCCESS`, estimate `INTERNAL_ERROR` | same |
| D7d (extra) | batched mode i = 7 in A, 6 in D (`ij,jk->ik`) | DIFFERS: create `SUCCESS`, estimate `INTERNAL_ERROR` | same, also against the output |
| D7e (extra) | reduction `ij->i`, i = 7 in A, 6 in D | DIFFERS: create `SUCCESS`, estimate `SUCCESS`, plan `INVALID_VALUE` | reduction mismatches surface only at `cutensorCreatePlan` |
| D7f (extra) | permutation `ij->ji`, i = 7 in A, 6 in D | DIFFERS: create `SUCCESS`, estimate `SUCCESS`, plan `INVALID_VALUE` | permutation mismatches surface only at `cutensorCreatePlan` |
| D7g (extra) | A described with modes [i,i] (duplicate label) in a contraction; never executed | FAIL: create `SUCCESS`, estimate `SUCCESS`, plan `SUCCESS` | duplicate labels are accepted silently up to a plan; the executor must reject them itself |
| D7g-exec (own process) | executed permutation with A modes [i,i], extents (13,13), strides (7,7) → D [i] | info: equals `A[14·i]` exactly (the true diagonal), no diagnostic | with duplicate labels the kernel adds the strides of the shared index (undocumented; relies on undefined input) |
| D7x (own process) | the D7 contraction with `cutensorCreatePlan` called directly (limit 0) | DIFFERS: create `SUCCESS`, plan `CUTENSOR_STATUS_INTERNAL_ERROR` (not executable) | such a plan can never be executed |
| D7b | valid `ij,jk->ik` right after D7 on the same handle | ok, 1.3e-15 | handle usable after the failed estimate |
| D9 (extra) | c64 `ij,jk->ik`, `opA = CONJ`, complex alpha (1.5, −0.5) | ok, 1.8e-15 | conj on a contraction operand and complex scalars work |

## X — extras (alignment, reduction accumulate)

| id | tested | verdict / result | consequence |
|---|---|---|---|
| X1a | `ij->j`, A base offset by one element → alignmentRequirement 8 | ok, 4.4e-16 | views at arbitrary element offsets are accepted when the descriptor declares the true alignment (performance not measured) |
| X1b | `ij->ji`, A and D alignment 8 | ok, 0 | same |
| X1c | `ij,jk->ik`, A, B, D alignment 8 | ok, 8.9e-16 | same |
| X2 | reduction `ij->j` with beta = 1, C = D | ok, 2.2e-16 | in-place accumulation works for reductions |
| X3 | reduction D = 2·Σ_i A + 0.5·C, C a separate buffer | ok, 8.9e-16 | alpha/beta with a separate C work for reductions |

## E — robustness (same handle, same process)

`main.log`: after `ERR` at D5a the next valid case D5a1 → ok; after the D7 series (DIFFERS ×5, FAIL) the next valid
case D7b → ok; no later valid case failed. Own processes: after the two rejected null-C calls (D1b, R1null) the valid
cases D1b-after and R1null-after pass; after the rejected plan (D7x) the valid case D7x-after passes. Summary of
`main.log`: 42 ok, 1 FAIL (D7g), 1 ERR (D5a), 5 DIFFERS (D7, D7c–D7f), 1 info (A8).

## What differs from the documented / expected behaviour

1. **Extent mismatches are not rejected at op creation** (D7–D7f): `cutensorCreateContraction/Reduction/Permutation`
   return `SUCCESS`. Contractions fail later with `CUTENSOR_STATUS_INTERNAL_ERROR` (estimate and plan); reductions and
   permutations fail only at `cutensorCreatePlan` with `INVALID_VALUE`. Expected: `INVALID_VALUE` at creation.
2. **Duplicate mode labels are never rejected** (D7g): accepted through plan creation; an executed permutation with
   modes [i,i] reads `A[(s0+s1)·i]` without any diagnostic.
3. **C = nullptr is rejected with `INVALID_VALUE` even when beta = 0** (D1b, R1null); a NaN-filled C (separate or
   aliased to D) is fine (D1, D1c).
4. Accepted where a rejection was conceivable: rank-0 descriptor with nullptr arrays (A5a), identity permutation (B4),
   contractions with zero contracted modes (D4a/b), non-input output order for reductions and contractions (A4, D6),
   any positive stride for an extent-1 mode (D5a2/3).
5. Rejected where the task text assumed it might work: an output mode present in no input (D5a).

## Harness notes (for the record)

- The first build reported FAIL for A3/A4/B2 and "91 modified" for B6; both were harness defects, not cuTENSOR
  behaviour: an inconsistent stride triple for the 3-D slices (now caught by a bounds check in `fill`), and a sentinel
  with a non-zero imaginary part that can never bit-match a downloaded real tensor. The current logs are from the
  corrected build.
- `probeCreate` first printed `plan=CUTENSOR_STATUS_SUCCESS` for D7/D7c/D7d although the plan step had been skipped;
  it now prints `skipped`, and D7x establishes the real plan-creation status (`INTERNAL_ERROR`).

## Appendix — raw tables from the logs (verbatim)

### results/main.log (groups A A8 B C D X, one process)

| check | verdict | max abs error / status | note |
| A1 | ok | maxabs=8.882e-16 ws=131072/131072B | ij->j; A 7x13 every-2nd-row slice stride (26,1); D contig (13) |
| A2 | ok | maxabs=8.882e-16 ws=131072/131072B | ij->i (trailing mode reduced); A 7x13 slice stride (26,1); D contig (7) |
| A3 | ok | maxabs=1.776e-15 ws=131072/131072B | ijk->k (two modes reduced); A 5x7x13 slice stride (182,13,1); D contig (13) |
| A4 | ok | maxabs=0.000e+00 ws=131072/131072B | ijk->ki; D contiguous as (13,5), modeD=[k,i] |
| A5a | ok | maxabs=3.553e-15 ws=131072/131072B | ij-> full reduction; rank-0 D (numModes=0, nullptr extent/stride/mode arrays) |
| A6 | ok | maxabs=4.578e-16 ws=131072/131072B | ij->j c64 with opA=CONJ; D = sum_i conj(A[i,j]) |
| A7 | ok | maxabs=0.000e+00 ws=131072/131072B | A allocated (1,13) described with modes [j] only; reduction is trivial (nothing reduced) |
| A8 | info | rel(gpu,hostSeq)=8.529e-15 rel(gpu,hostLD)=9.506e-16 rel(hostSeq,hostLD)=9.480e-15 abs(gpu-hostLD)/sum/x/=5.957e-19 abs(hostSeq-hostLD)/sum/x/=5.940e-18 err_in_ulp(gpu,hostSeq)=5.000e+00,5.200e+01 | f64 sum of 1e6 uniform[-1,1) values; gpu=-313.2420952529672 hostSeq=-313.24209525296453 hostLD(long double)=-313.24209525296750134; rank-0 D=yes |
| B1 | ok | maxabs=0.000e+00 | ij->ji; A 7x13 slice stride (26,1); D contig (13,7) |
| B2 | ok | maxabs=0.000e+00 | ijk->kij (task wrote 'kia'; read as the 3-way permute); A 5x7x13 slice; D contig (13,5,7) |
| B3 | ok | maxabs=0.000e+00 | i->ij broadcast by omitted mode; D contig (7,13) |
| B4 | ok | maxabs=0.000e+00 | ij->ij identity permutation (strided copy); allowed? |
| B5 | ok | maxabs=0.000e+00 | ij->ji c64 with opA=CONJ; D contig (13,7) |
| B6 | ok | maxabs=0.000e+00 | ij->ji with D a strided view: every 2nd row of a (14,13) buffer, modeD=[j,i] strides (1,26) untouched_ok=yes |
| B7a | ok | maxabs=0.000e+00 | A allocated (1,13) described with modes [j]; D modes [j]: trivial copy |
| B7b | ok | maxabs=0.000e+00 | A allocated (7,1) described with modes [i]; D modes [i,j] (7,13): real broadcast |
| B6b | ok | maxabs=2.220e-16 ws=131072/131072B | (extra) reduction ij->i into D with stride 2 (every 2nd element of a 14-buffer) untouched_ok=yes |
| B6c | ok | maxabs=8.882e-16 | (extra) contraction into D strides (10,1): every 2nd row of a (14,5) buffer untouched_ok=yes |
| B6d | ok | maxabs=6.661e-16 | (extra) contraction ij,jk->ki into D modes [k,i] strides (1,10) in a (14,5) buffer untouched_ok=yes |
| B6e | ok | maxabs=0.000e+00 | (extra) identity permutation into D strides (26,1): every 2nd row of a (14,13) buffer untouched_ok=yes |
| B6f | ok | maxabs=0.000e+00 | (extra) permutation ij->ji into a column-major (interleaved, no gaps) D: strides (7,1) untouched_ok=yes |
| C1 | ok | maxabs=0.000e+00 | ii->i diagonal view: A (13,13) row-major, view extent 13 stride 14; D contig (13) |
| C2 | ok | maxabs=2.220e-16 ws=131072/131072B | iij->j: diagonal view (13,5) strides (70,1) of a (13,13,5) tensor, reduce i; D (5) |
| C3 | ok | maxabs=0.000e+00 | iij->ij: diagonal view (13,5) strides (70,1) copied into contig D (13,5) |
| C4 | ok | maxabs=8.882e-16 | iij,jk->ik: diag view (13,5) strides (70,1) x (5,11); D (13,11); alpha=1.5 beta=0 |
| D1 | ok | maxabs=1.110e-15 | ij,jk->ik beta=0; C = separate NaN-filled buffer, D pre-filled NaN: is C read? (alpha=1.5) untouched_ok=yes |
| D1c | ok | maxabs=1.110e-15 | beta=0 with C = D (same NaN-filled buffer): is D-as-C read? (extra) untouched_ok=yes |
| D2 | ok | maxabs=8.882e-16 | in-place accumulate D = C (same buffer), beta=1: D += 1.5*A@B |
| D3 | ok | maxabs=1.776e-15 ws=131072/131072B | ij,jk->k: mode i appears only in A (contracted); D (5); alpha=1.5 |
| D4a | ok | maxabs=2.220e-16 | ij,ij->ij Hadamard (zero contracted modes); alpha=1.5 |
| D4b | ok | maxabs=1.110e-16 | ij,k->ikj outer with a free mode (zero contracted modes); D (7,3,13); alpha=1.5 |
| D5a | ERR | CUTENSOR_STATUS_INVALID_VALUE @cutensorCreateContraction | ik,kn->in with A allocated (1,5) described with modes [k]; D modes [i,n] extent (1,11): mode i is in NO input (alpha=1.5) |
| D5a1 | ok | maxabs=4.441e-16 | (extra) ik,kn->in with A described with the extent-1 mode explicitly: modes [i,k] extents (1,5) strides (5,1) |
| D5a2 | ok | maxabs=1.110e-16 | (extra) as D5a1 but A strides (1,1) for the extent-1 mode |
| D5a3 | ok | maxabs=4.441e-16 | (extra) as D5a1 but A strides (3,1) for the extent-1 mode |
| D5b | ok | maxabs=4.441e-16 | mk,kn->mn with A allocated (7,1) described with modes [i]; D (7,11): real broadcast; alpha=1.5 |
| D6 | ok | maxabs=8.882e-16 | ij,jk->ki: D contiguous as (5,7), modeD=[k,i]; alpha=1.5 beta=0.3 (C=D) |
| D7 | DIFFERS | create=SUCCESS/SUCCESS estimate=CUTENSOR_STATUS_INTERNAL_ERROR plan=skipped | ij,jk->ik with extent(k)=3 in A and 4 in B (contracted mode); expect INVALID_VALUE at op creation |
| D7c | DIFFERS | create=SUCCESS/SUCCESS estimate=CUTENSOR_STATUS_INTERNAL_ERROR plan=skipped | (extra) ij,ij->ij with extent(j)=13 in A and 12 in B (batched mode); expect INVALID_VALUE |
| D7d | DIFFERS | create=SUCCESS/SUCCESS estimate=CUTENSOR_STATUS_INTERNAL_ERROR plan=skipped | (extra) ij,jk->ik with extent(i)=7 in A and 6 in D (batched mode vs output); expect INVALID_VALUE |
| D7e | DIFFERS | create=SUCCESS/SUCCESS estimate=SUCCESS plan=CUTENSOR_STATUS_INVALID_VALUE | (extra) reduction ij->i with extent(i)=7 in A and 6 in D; expect INVALID_VALUE |
| D7f | DIFFERS | create=SUCCESS/SUCCESS estimate=SUCCESS plan=CUTENSOR_STATUS_INVALID_VALUE | (extra) permutation ij->ji with extent(i)=7 in A and 6 in D; expect INVALID_VALUE |
| D7g | FAIL | create=SUCCESS/SUCCESS estimate=SUCCESS plan=SUCCESS | (extra) A described with modes [i,i] (duplicate label, both strides 14): rejected? expect INVALID_VALUE |
| D7b | ok | maxabs=1.332e-15 | valid ij,jk->ik on the same handle right after the mismatch |
| D9 | ok | maxabs=1.790e-15 | (extra) c64 ij,jk->ik with opA=CONJ, complex alpha=(1.5,-0.5) |
| X1a | ok | maxabs=4.441e-16 ws=131072/131072B | (extra) ij->j with alignmentRequirement=8 (A base offset by 1 element) |
| X1b | ok | maxabs=0.000e+00 | (extra) ij->ji with alignmentRequirement=8 for both A and D |
| X1c | ok | maxabs=8.882e-16 | (extra) ij,jk->ik with alignmentRequirement=8 for A, B and D; alpha=1.5 |
| X2 | ok | maxabs=2.220e-16 ws=131072/131072B | (extra) reduction ij->j with beta=1, C=D in place: D += sum_i A |
| X3 | ok | maxabs=8.882e-16 ws=131072/131072B | (extra) reduction D = 2*sum_i A + 0.5*C with C a separate buffer |

E block of `results/main.log`:

```
### E robustness
after ERR at D5a: next valid case D5a1 -> ok
after DIFFERS at D7: next case D7c -> DIFFERS (itself an error/invalid probe)
after DIFFERS at D7c: next case D7d -> DIFFERS (itself an error/invalid probe)
after DIFFERS at D7d: next case D7e -> DIFFERS (itself an error/invalid probe)
after DIFFERS at D7e: next case D7f -> DIFFERS (itself an error/invalid probe)
after DIFFERS at D7f: next case D7g -> FAIL (itself an error/invalid probe)
after FAIL at D7g: next valid case D7b -> ok
E result: every valid case that followed an error or an invalid probe passed on the same handle
summary: 42 ok, 1 FAIL, 1 ERR, 5 DIFFERS, 1 info
allocations: max single 8000000 B, total 12322648 B (incl. 4194304 B workspace)
```

### results/null.log (C = nullptr, own process)

| check | verdict | max abs error / status | note |
| D1b | ERR | CUTENSOR_STATUS_INVALID_VALUE @cutensorContract | ij,jk->ik beta=0 with C = nullptr (own process); alpha=1.5 |
| R1null | ERR | CUTENSOR_STATUS_INVALID_VALUE @cutensorReduce | (extra) ij->j reduction beta=0 with C = nullptr (own process) |
| D1b-after | ok | maxabs=6.661e-16 | valid contraction after the rejected null-C calls (same process) untouched_ok=yes |
| R1null-after | ok | maxabs=8.882e-16 ws=131072/131072B | valid reduction after the rejected null-C call (same process) untouched_ok=yes |

E block:

```
E result: every valid case that followed an error or an invalid probe passed on the same handle
```

### results/d7x.log (extent-mismatched contraction to a plan; duplicate-label execution; own process)

| check | verdict | max abs error / status | note |
| D7x | DIFFERS | create=SUCCESS plan=CUTENSOR_STATUS_INTERNAL_ERROR (not executable) | extent-mismatched contraction (k=3 in A, 4 in B) pushed as far as possible without validation (own process) |
| D7x-after | ok | maxabs=4.441e-16 | valid ij,jk->ij on the same handle after the rejected plan |
| D7g-exec | info | maxabs_vs_A[14i]=0.000e+00 maxabs_vs_A[7i]=1.261e+00 maxabs_vs_A[i]=9.176e-01 | executed permutation A modes [i,i] strides (7,7) -> D [i]: result equals A[14 i] (the true diagonal) (own process) |

E block:

```
E result: every valid case that followed an error or an invalid probe passed on the same handle
```

### results/b6dbg.log (destination buffer dump for B6)

```
[B6dbg] D buffer (14 rows x 13 cols); view = even rows; expected view value D[j,i] = A[i,j]; A[i,j] = 1 + 10 i + 100 j
  row 0 (view, i=0):         1       101       201       301       401       501       601       701       801       901      1001      1101      1201
  row 1 (OUTSIDE view)     :     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT
  row 2 (view, i=1):        11       111       211       311       411       511       611       711       811       911      1011      1111      1211
  row 3 (OUTSIDE view)     :     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT
  row 4 (view, i=2):        21       121       221       321       421       521       621       721       821       921      1021      1121      1221
  row 5 (OUTSIDE view)     :     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT
  row 6 (view, i=3):        31       131       231       331       431       531       631       731       831       931      1031      1131      1231
  row 7 (OUTSIDE view)     :     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT
  row 8 (view, i=4):        41       141       241       341       441       541       641       741       841       941      1041      1141      1241
  row 9 (OUTSIDE view)     :     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT
  row 10 (view, i=5):        51       151       251       351       451       551       651       751       851       951      1051      1151      1251
  row 11 (OUTSIDE view)     :     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT
  row 12 (view, i=6):        61       161       261       361       461       561       661       761       861       961      1061      1161      1261
  row 13 (OUTSIDE view)     :     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT     SENT
[B6dbg] info  dump printed  -- B6 destination buffer contents (pattern A[i,j] = 1 + 10 i + 100 j)
```

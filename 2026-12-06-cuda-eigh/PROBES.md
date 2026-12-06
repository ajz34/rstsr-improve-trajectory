# Probe results — CUDA `eigh`/`eigvalsh` (P1–P7)

Agent-authored 2026-12-06. Hardware probes for the planned CUDA translation of
the Hermitian eigensolver (`syevd`/`syevj`/`sygvd`/`sygvj`), run **before** any
implementation. Sources: `probes/src/bin/p{1..7}_*.rs`, `probes/src/lib.rs`
(raw cudarc calls, no rstsr dependency), `probes/python/ref_eigh.py` (NumPy/SciPy
reference bridge), `probes/python/p5_timing.py` (CuPy/PyTorch timings). Raw
outputs of the final run: `probes/outputs/p*.txt` (`p5_controls.txt` is the
stand-alone re-run of P5's async controls). Nothing under `rstsr/` was
modified; nothing committed.

Bounded: every run was capped (`timeout`), sizes n ≤ 4096, no sweeps. Total GPU
time of the whole assignment ≈ 6–7 min (P5 twice: the second run added the
async controls; P1 ≈ 10 s, P2–P4/P6/P7 ≈ 15 s together). Two `syevj` 4096
attempts were killed at a 10 s cap (see P5). No clock locking; timings are
min-of-3 host-synced wall time, valid for comparisons within one run.

**Every probe ran green (exit 0).** The only abnormal exits are the four
intentional `params = NULL` children of P4 (SIGSEGV inside cuSOLVER).

## Environment facts

- GPU: NVIDIA GeForce RTX 5070 Laptop GPU, 8151 MiB, CC 12.0 (sm_120),
  driver 595.99.02; idle 44 °C, 9 W; sm clock 727 MHz idle → 1567 MHz under
  the P5 load (no locking).
- Toolkit: CUDA 13.2 (`nvcc V13.2.78`, `/usr/local/cuda` = 13.2). A CUDA 13.5
  toolkit is in `ldconfig` but **not** the one loaded.
- cuSOLVER runtime: `cusolverGetVersion = 12200`; the loaded file (from
  `/proc/self/maps` after the first call) is
  `/usr/local/cuda-13.2/targets/x86_64-linux/lib/libcusolver.so.12.2.0.1`.
- cudarc 0.19.10 @ `ec1cac7` (`~/Git-Others/cudarc`), features
  `driver, cublas, cusolver, cuda-version-from-build-system`, default
  `fallback-dynamic-loading`: all 32 eigensolver symbols + the 7 `SyevjInfo`
  functions resolved at run time; no missing symbol, no hand binding needed.
- cudarc types used: `cusolver::sys::{double2, float2}` (`x`, `y` fields;
  16 / 8 bytes), `syevjInfo_t`, `cusolverEigMode_t`, `cusolverEigType_t`,
  `cublasFillMode_t`. `work` is in **elements of the matrix dtype**, `W` is
  real (`f32` for `S*`/`C*`, `f64` for `D*`/`Z*`).
- Host: 16 threads, 59 GB. Conda env `torch-gpu4pyscf`: Python 3.11.15,
  NumPy 2.4.6 (scipy-openblas 0.3.31, 64-bit ints), SciPy 1.17.1, CuPy 14.1.1,
  PyTorch 2.13.0+cu132. Rust 1.100.0 / cargo 1.100.0, `[profile.release]
  opt-level = 3`, local `probes/target`.
- Probe data: the manifest matrices are read directly from
  `rstsr/rstsr-test-manifest/resources/{a,b}-{f64,c64}.npy` with a minimal
  `.npy` reader (format v1.0/v2.0; `descr` `<f8`/`<c16`, C-ordered flat
  1048576-vectors) — reproducing `rstsr_test_manifest::get_vec` without a path
  dependency on the rstsr workspace. NumPy/SciPy references are computed by
  spawning the env's Python (`EIGH_PROBE_PY` overrides the path).

## P1 — link, run, conventions, workspace query

Link/init: `cuInit` → primary ctx → stream → `cusolverDnCreate` →
`cusolverDnSetStream` → `cusolverDnCreateSyevjInfo`: all status 0.

Accuracy vs NumPy/SciPy (random Hermitian A, SPD B = MᴴM/n + I, `jobz = V`,
`uplo = LOWER`; f32/c32 matrices are rounded to the GPU precision before the
f64 host checks; λerr = max|λ−λref| / max|λref|; residual = ‖AV−VΛ‖_F/‖A‖_F;
orth = ‖VᴴV−I‖_max; generalized residual per itype, normalization
‖VᴴBV−I‖_max (itype 1, 2) resp. ‖VVᴴ−B‖_max/‖B‖_max (itype 3) — the LAPACK
conventions, confirmed):

| dtype | n | syevd: λerr / residual / orth | syevd unit-norm dev | syevj: λerr / residual / orth | sygvd (itype 1,2,3): worst λerr / residual / normalization | sygvj itype 1: λerr / residual / normalization |
|---|---|---|---|---|---|---|
| f32 | 64 | 4.1e-7 / 6.7e-7 / 6.4e-7 | 3.2e-7 | 1.1e-5 / 1.1e-5 / 1.4e-5 | 3.9e-7 / 5.8e-7 / 1.1e-6 | 1.1e-5 / 8.3e-6 / 1.3e-5 |
| f32 | 1024 | 6.8e-7 / 1.5e-6 / 1.8e-6 | 5.9e-7 | 4.4e-4 / 4.7e-4 / 5.3e-4 | 1.5e-6 / 1.2e-6 / 2.2e-6 | 4.1e-4 / 3.6e-4 / 5.3e-4 |
| f64 | 64 | 9.4e-16 / 1.3e-15 / 1.8e-15 | 8.9e-16 | 1.3e-14 / 1.2e-14 / 1.6e-14 | 2.6e-15 / 1.1e-15 / 1.7e-15 | 2.0e-14 / 1.1e-14 / 2.1e-14 |
| f64 | 1024 | 1.5e-15 / 4.0e-15 / 3.4e-15 | 1.6e-15 | 6.4e-13 / 5.7e-13 / 6.6e-13 | 2.0e-15 / 3.4e-15 / 4.9e-15 | 6.2e-13 / 4.5e-13 / 6.4e-13 |
| c32 | 64 | 4.0e-7 / 8.1e-7 / 5.3e-7 | 1.9e-7 | 9.2e-6 / 9.1e-6 / 1.2e-5 | 1.9e-7 / 5.3e-7 / 6.7e-7 | 1.2e-5 / 6.3e-6 / 1.4e-5 |
| c32 | 1024 | 8.1e-7 / 1.8e-6 / 1.8e-6 | 6.9e-7 | 4.3e-4 / 4.6e-4 / 5.3e-4 | 1.2e-6 / 1.1e-6 / 1.8e-6 | 4.2e-4 / 2.8e-4 / 5.3e-4 |
| c64 | 64 | 1.2e-15 / 1.4e-15 / 1.1e-15 | 4.4e-16 | 1.4e-14 / 1.2e-14 / 2.0e-14 | 7.2e-16 / 9.7e-16 / 1.4e-15 | 1.6e-14 / 8.5e-15 / 2.0e-14 |
| c64 | 1024 | 2.1e-15 / 4.8e-15 / 4.3e-15 | 1.8e-15 | 6.0e-13 / 5.3e-13 / 6.2e-13 | 1.3e-15 / 3.3e-15 / 3.6e-15 | 6.2e-13 / 3.5e-13 / 6.6e-13 |

All 48 cases: `status 0, info 0`, w ascending (all drivers), unit-norm
columns (syevd max deviation 1.9e-7 single / 1.6e-15 double).
Jacobi is the less accurate driver: ≈ 1e-4 (f32/c32) and ≈ 6e-13 (f64/c64)
at n = 1024 — the residual grows ~40× from n = 64 to 1024 for syevj vs
~3× for syevd (see P4: not fixable by the tolerance setter).

Workspace query (`*_bufferSize`, real device pointers):

| item | result |
|---|---|
| cost, n=1024, 2000 queries + one sync | syevd 0.046 µs, syevj 0.017 µs, sygvd 0.057 µs, c64 syevd 0.044 µs per query; **sync after the loop 0 µs → host-only, no GPU work** |
| A = B = W = null | accepted by all 16 (dtype × routine) queries, status 0, **same `lwork` as with real pointers** (children of P1) |
| jobz / uplo dependence | **none**: N/V and L/U give identical `lwork` for every routine and dtype |
| itype dependence (sygvd/sygvj) | **none** |
| dtype dependence | syevd/sygvd: **none** (same element count for f32/f64/c32/c64 → 2× more bytes for c64 than f64); syevj/sygvj: f32 ≠ f64 = c32 ≠ c64 |

`lwork` in elements of the matrix dtype (P5 adds the n = 4096 points):

| routine | n=1 | 2 | 3 | 64 | 128 | 256 | 512 | 1024 | 4096 |
|---|---|---|---|---|---|---|---|---|---|
| syevd (all dtypes) | 66342 | 67147 | 67922 | 127043 | 213059 | 458819 | 1245251 | 4357315 | 67662019 |
| syevj f32 | 2105 | 2108 | 2113 | 7288 | 21736 | 75304 | 281136 | 1087552 | 41943056 |
| syevj f64 = c32 | 1565 | 1568 | 1573 | 6748 | 21172 | 74644 | 280088 | 1084960 | 50331664 |
| syevj c64 | 1295 | 1298 | 1305 | 6478 | 20890 | 74314 | 279564 | 1083664 | — |
| sygvd (all dtypes) | 2²¹ | 2²¹ | 2²¹ | 2²¹ | 2²¹ | 2²¹ | 2²¹ | 4357347 (f32) / 4357331 (f64, c32) / 4357323 (c64) | — |
| sygvj (all dtypes) | 2105 | 2108 | 2113 | 8192 | 32768 | 131072 | 524288 | 2097152 | — |

(2²¹ = 2097152.) syevd is ≈ 4.2 n² with an opaque n-dependent term (not a
LAPACK formula); sygvd has a **floor of 2²¹ elements** up to n = 512 — i.e.
8 MiB (f32), 16 MiB (f64/c32), **32 MiB (c64) of workspace even for n = 1**;
sygvj is exactly 2n² for n ≥ 64.

**Verdict P1: all four routines in all four dtypes link, run and agree with
NumPy/SciPy (syevd/sygvd to ~4e-15 relative in f64/c64, ~2e-6 in f32/c32);
ascending order, unit columns, LAPACK itype/normalization conventions hold;
the query is host-only (~50 ns), accepts null pointers, and does not depend on
jobz/uplo/itype — one query per (routine, dtype, n) suffices; `sygvd`'s 2²¹
floor is the only surprise.**

## P2 — failure behaviour

Pre-fill patterns A = 1000+i, W = −(100+i), B = 5000+i (f64, n = 64);
"unchanged" = bitwise equal to the pre-fill.

| case | status / info | A | W | B |
|---|---|---|---|---|
| sygvd itype 1, B = diag(1,…,1,0) (singular), V/N × L/U, f32 and f64 | 0 / **128 = n + n** | UNCHANGED | UNCHANGED | UNCHANGED |
| sygvd, B = diag(0,1,…,1) | 0 / **65 = n + 1** | UNCHANGED | UNCHANGED | UNCHANGED |
| sygvd itype 1, B = Q diag(1,…,−1,…,1) Qᵀ (dense indefinite) | 0 / **104 = n + 40** | UNCHANGED | UNCHANGED | partially written (lower triangle → factor, 16 NaN) |
| sygvj itype 1, B = diag(1,…,1,0) | 0 / **64 = n** | UNCHANGED | UNCHANGED | UNCHANGED |
| syevd, one NaN pair in A | 0 / **random > 0** | all NaN | **all NaN** | — |
| syevd, A all NaN | 0 / random > 0 | all NaN | all NaN | — |
| syevd, NaN/Inf **only in the unreferenced triangle** (uplo=LOWER) | 0 / 0 | V (correct) | correct | — |
| sygvd, B = diag(1,…,1,−1) (negative **last** pivot) | 0 / random > 0 | all NaN | all NaN | 1 NaN |

info map (diagonal B, one bad pivot at 1-based position k; cell = info; U/P/O =
unchanged / partially / overwritten-NaN for A, W, B):

| B pivot | k | sygvd V L | sygvd V U | sygvj V L | sygvd itype 3 V L |
|---|---|---|---|---|---|
| 0 | 1 | 65 U U/U | 65 U U/P | 1 U U/U | 65 U U/U |
| 0 | 32 | 96 U U/U | 96 U U/P | 32 U U/U | 96 U U/U |
| 0 | 64 | 128 U U/U | 128 U U/U | 64 U U/U | 128 U U/U |
| −1 | 1 | 65 U U/P | 65 U U/P | 1 U U/P | 65 U U/P |
| −1 | 32 | 96 U U/P | 96 U U/P | 32 U U/P | 96 U U/P |
| −1 | 64 | random; O O/P | 128 U U/P | random; O O/P | random; O O/P |

Repeatability (20 calls each): the NaN-path `info` of syevd/sygvd is
**non-deterministic bit garbage** — {1, 2, 14, 37, 38, 48} (NaN pair),
{1, 2, 13, 37, 38} (all NaN), {1, 2, 37, 38} (negative last pivot) — always
> 0 in 60/60 samples, W all-NaN in 60/60; syevj with NaN gives `info = 65`
(= n + 1) deterministically, W all NaN.

Hard matrix A = Q diag(1e-10 … 1) Qᵀ, n = 256 (exact spectrum known):

| driver | info | sweeps | max abs λ error | residual | orth |
|---|---|---|---|---|---|
| f64 syevd | 0 | — | 5.6e-16 | 2.2e-15 | 2.2e-15 |
| f64 syevj | 0 | 21 | 2.7e-13 | 2.6e-13 | 4.0e-13 |
| f32 syevd | 0 | — | 8.9e-7 | 2.4e-6 | 9.8e-7 |
| f32 syevj | 0 | 13 | 6.7e-5 | 7.6e-5 | 1.7e-4 |
| c64 syevd | 0 | — | 3.9e-16 | 2.8e-15 | 2.4e-15 |
| c64 syevj | 0 | — | 2.8e-13 | 2.6e-13 | 3.7e-13 |

**Verdict P2: `sygvd` follows LAPACK (`info = n + k` for a non-PD leading
minor of order k) but `sygvj` returns potrf's `info = k` **without** the n
offset; a *singular* B leaves A/W/B **untouched** (W keeps whatever was there —
uninitialized garbage in the planned driver), while an *indefinite* B that
fails at the last pivot and NaN input yield all-NaN A/W with a non-deterministic
`info` (always > 0). Both drivers converge (info 0) on the graded matrix. The
wrapper must: treat any `info ≠ 0` as an error, never interpret its value,
never rely on the library to poison outputs, and must not read the unreferenced
triangle.**

## P3 — accuracy and the shared-test fingerprints

(a) Residual / orthogonality, host f64 checks (NumPy rows: f64 computation on
the same — for f32, rounded — matrix, i.e. an exact reference):

| matrix | NumPy | cuSOLVER syevd | cuSOLVER syevj |
|---|---|---|---|
| f32 random n=1024 | 2.4e-15 / 3.8e-15 | 1.5e-6 / 2.0e-6 | 4.7e-4 / 5.3e-4 |
| f32 clustered n=256 | 1.4e-15 / 2.0e-15 (λ err 1.1e-6) | 7.4e-7 / 9.4e-7 (λ err 7.6e-5) | 9.0e-5 / 1.0e-4 (λ err 2.4e-2) |
| f64 random n=1024 | 2.4e-15 / 3.5e-15 | 4.0e-15 / 3.7e-15 | 5.6e-13 / 6.4e-13 |
| f64 clustered n=256 | 1.3e-15 / 2.2e-15 (λ err 2.8e-13) | 1.7e-15 / 2.0e-15 (λ err 2.6e-13) | 8.2e-14 / 1.1e-13 (λ err 2.7e-11) |
| c64 random n=1024 | 3.2e-15 / 4.7e-15 | 4.8e-15 / 3.1e-15 | 5.2e-13 / 6.2e-13 |
| c64 clustered n=256 | 1.6e-15 / 2.0e-15 (λ err 2.0e-13) | 2.1e-15 / 1.7e-15 (λ err 2.3e-13) | 7.5e-14 / 9.9e-14 (λ err 2.4e-11) |

Cells: residual / orthogonality. Clustered = U diag(1,1,1,1,2,…,n−3) Uᴴ
(U from modified Gram–Schmidt of a random matrix; complex for c64).

(b) Fingerprints. Manifest 'a'/'b' raw **row-major** bytes uploaded as is
(`rstsr_test_manifest::get_vec::<f64/c64>` data, logical A[i][j] =
vec[i·1024+j], NOT symmetric), `uplo` flipped (RowMajor `Lower` → cuSOLVER
`UPPER`), `syevd`/`sygvd` `jobz = V`; V read into the row-major tensor
(v[i][k] = Z[i][k]); `fingerprint(x) = Σ_k x[k]·cos(k)` exactly as
`rstsr-core/src/dev_utilities` (`linspace(0,N,N,endpoint=false).cos()`);
golden values from `blas_tests_impl/linalg_func/func_{f64,c64}/eigh.rs`:

| case | fp(w): GPU / golden / Δ | fp(\|V\|): GPU / golden / Δ | NumPy fp(w), fp(\|V\|) |
|---|---|---|---|
| f64 default (Lower) | −71.474720950 / −71.474720950 / **1.4e-14 PASS** | −9.903934930 / −9.903934930 / **2.8e-12 PASS** | −71.474720950, −9.903934930 |
| f64 Upper | −71.490245376 / −71.490245376 / **1.1e-13 PASS** | 6.973792269 / 6.973792269 / **3.9e-12 PASS** | −71.490245376, 6.973792269 |
| f64 (a, b) Lower, itype 1 | −89.604331201 / −89.604331201 / **9.9e-14 PASS** | −5.243112559 / −5.243112559 / **8.8e-13 PASS** | −89.604331201, −5.243112559 |
| f64 (a, b, Upper, 3) | −2503.841619317 / −2503.841619317 / **4.5e-13 PASS** | 152.177005206 / 152.177005206 / **1.8e-11 PASS** | −2503.841619317, 152.177005206 |
| c64 default (Lower) | −100.797933559 / −100.797933559 / **3.4e-13 PASS** | −7.450761196 / −7.450761196 / **1.3e-12 PASS** | −100.797933559, −7.450761196 |
| c64 Upper | −103.991035224 / −103.991035224 / **1.4e-14 PASS** | −12.184946930 / −12.184946930 / **1.6e-12 PASS** | −103.991035224, −12.184946930 |
| c64 (a, b) Lower, itype 1 | −97.433767633 / −97.433767633 / **1.9e-12 PASS** | −4.318117798 / −4.318117798 / **3.6e-13 PASS** | −97.433767633, −4.318117798 |
| c64 (a, b, Upper, 3) | −4656.824753078 / −4656.824753078 / **1.8e-11 PASS** | −0.158619036 / −0.158619036 / **4.8e-13 PASS** | −4656.824753078, −0.158619036 |

Supporting checks: the first/last eigenvalues GPU vs NumPy agree to the
printed 6 decimals in all 8 cases; the direct sum over the col-major buffer
vs conj-transpose-then-sum vs Kahan differ by ≤ 3.4e-13 (summation order is
irrelevant at 1e-8); the raw c64 'a' has |Im diag| up to 3.29 and cuSOLVER
returns **bitwise identical w** when the diagonal imaginary part is zeroed
(it is ignored, as LAPACK does); B (either triangle) has min eigenvalue 0.064
(f64) / 0.057 (c64) — PD.

**Verdict P3: all 16 shared-body fingerprints PASS on the GPU (max Δ
1.8e-11 ≪ 1e-8) through the zero-copy flipped-uplo route — the conformance
bodies can run on CUDA unchanged. cuSOLVER `syevd` shows **no** clustered-
spectrum weakness here: on the 4-fold-cluster matrix its orthogonality is
2.0e-15 (f64) / 1.7e-15 (c64) / 9.4e-7 (f32), same as on random matrices;
the weaker driver is `syevj` (1.1e-13 f64, 1.0e-4 f32 on the cluster, and
λ errors 2.4e-11 / 2.4e-2 absolute).**

## P4 — `syevj`/`sygvj` parameters (`syevjInfo_t`)

Created info, n = 1024 random Hermitian, one matrix per dtype (sweeps and
residual via `cusolverDnXsyevjGetSweeps/GetResidual` after the call):

| dtype | variant | info | sweeps | GetResidual | host residual | ‖VᴴV−I‖ | descents in w |
|---|---|---|---|---|---|---|---|
| f64 | default | 0 | 12 | 2.0e-15 | 5.8e-13 | 6.6e-13 | 0 |
| f64 | SetMaxSweeps(1) | **1025 = n + 1** | **1** | 6.9e-1 | 6.9e-1 | 1.2e-14 | 0 |
| f64 | SetSortEig(0) | 0 | 12 | 2.0e-15 | 5.8e-13 | 6.6e-13 | 0 |
| f64 | SetTolerance(1e-16) | 0 | 12 | 3.9e-17 | 5.8e-13 | 6.6e-13 | 0 |
| f64 | SetTolerance(1e-2) | 0 | 7 | 5.7e-3 | 5.7e-3 | 3.2e-14 | 0 |
| f32 | default | 0 | 10 | 2.9e-7 | 4.6e-4 | 5.2e-4 | 0 |
| f32 | SetMaxSweeps(1) | 1025 | 1 | 6.9e-1 | 6.9e-1 | 6.6e-5 | 0 |
| f32 | SetSortEig(0) | 0 | 10 | 2.9e-7 | 4.6e-4 | 5.2e-4 | 0 |
| f32 | SetTolerance(1e-7) | 0 | 10 | 2.5e-8 | 4.6e-4 | 5.2e-4 | 0 |
| f32 | SetTolerance(1e-2) | 0 | 7 | 7.2e-3 | 7.2e-3 | 4.5e-4 | 0 |
| f64 | sygvj n=256 default | 0 | 9 | 2.2e-15 | 6.9e-14 | 1.1e-13 | 0 |

| item | result |
|---|---|
| getters on a fresh info, before any call | GetSweeps 0, GetResidual 0 (status 0) |
| query with `params = NULL` (f64/c64 × syevj/sygvj, children) | **accepted**: status 0, same `lwork` as with a created info |
| **call** with `params = NULL` (f64/c64 × syevj/sygvj, children) | **SIGSEGV** in all four (core dumped; no output) |
| default sort order | ascending; `SetSortEig(0)` changes nothing (bit-identical results, 0 descents) |
| default max sweeps | not queryable (no getter; docs say 100); measured 10–12 sweeps at n = 1024, 21 on the graded matrix; capped at 1 → `info = n + 1` |
| GetResidual vs real residual | the reported residual underestimates the host residual ~300× (f64) / ~1600× (f32) |
| tolerance setter | loosening works (1e-2 → 7 sweeps, residual 6e-3); tightening below the default lowers GetResidual but **not** the achieved residual (f32 stays at 4.6e-4: the single-precision Jacobi floor of this build) |

**Verdict P4: NULL `syevjInfo_t` is usable for the workspace query but
deadly for the call (SIGSEGV) — an RAII create/destroy info is mandatory for
`syevj`/`sygvj`; `SetMaxSweeps`/`SetTolerance` work, `SetSortEig(0)` is a
no-op here; non-convergence is reported as `info = n + 1` with garbage-looking
(not NaN) results, so `info ≠ 0` must raise.**

## P5 — timings

Rust (raw cuSOLVER, min-of-3 call + stream sync in ms; A re-uploaded + synced
before each timed call; one warm-up each; n = 4096 syevj skipped after the
capped attempt):

| dtype | n | lwork syevd / syevj | syevd ms | syevj ms | syevj/syevd | NumPy OpenBLAS (CPU) | CuPy | PyTorch |
|---|---|---|---|---|---|---|---|---|
| f32 | 16 | 78627 / 2368 | 0.08 | 0.18 | 2.4× | 0.02 | 0.10 | 0.09 |
| f32 | 64 | 127043 / 7288 | 0.39 | 0.51 | 1.3× | 11.0 † | 0.40 | 0.40 |
| f32 | 256 | 458819 / 75304 | 1.38 | 3.37 | 2.4× | 2.9 | 1.39 | 1.42 |
| f32 | 1024 | 4357315 / 1087552 | 10.07 | 39.52 | 3.9× | 71.5 | 10.08 | 10.16 |
| f32 | 4096 | 67662019 / 41943056 | 274.6 | > 10 s (killed) | — | skipped | 279.6 | 279.9 |
| f64 | 16 | 78627 / 1832 | 0.34 | 0.84 | 2.5× | 0.02 | 0.33 | 0.33 |
| f64 | 64 | 127043 / 6748 | 1.32 | 4.65 | 3.5× | 0.16 | 1.40 | 1.49 |
| f64 | 256 | 458819 / 74644 | 6.31 | 37.72 | 6.0× | 2.8 | 6.23 | 6.23 |
| f64 | 1024 | 4357315 / 1084960 | 46.39 | 541.40 | 11.7× | 71.2 | 46.76 | 47.13 |
| f64 | 4096 | 67662019 / 50331664 | 1468.7 | > 10 s (killed; est. ≈ 35 s) | — | skipped | 1491.4 | 1492.6 |
| c64 | 1024 | 4357315 / 1083664 | 105.19 | 1953.98 | 18.6× | 152.9 | 106.10 | 105.96 |

† one-off outlier of the OpenBLAS column (first f32 case), not reproducible
in the neighbours. CuPy/PyTorch use the same cuSOLVER kernels (their numbers
match the raw calls within 1–2 %, including the host-blocking below), so they
are no faster than the planned raw path. syevd 1024 → 4096 scales ×27 (f32) –
×32 (f64), i.e. below the cubic ×64 (measured/cubic estimate 0.42–0.50).

syevj at 4096: the cubic estimate is 35 s (f64) / 3 s (f32) — but the f32
attempt did not finish within 10 s either (Jacobi's sweep count grows with
n); both children were killed at 10.1 s. Skipped as instructed.

Host cost of a small call (n = 16, f64, 200 enqueues, preallocated workspace):

| item | result |
|---|---|
| syevd: query + call, **no sync** | **308 µs per call**; call only 307 µs (the query itself is ~50 ns) |
| syevj: query + call, no sync | 837 µs per call |
| sync after the 200 syevd enqueues | **270 µs** — the queue was empty: every call had already finished |
| call + sync, 200× | min 271.5 µs, median 311.6 µs (= the "enqueue" cost) |
| control: 200 × `cuMemsetD8Async`(64 MiB), no sync | 8.5 µs/enqueue, sync after the loop 39 ms → the stream itself is asynchronous |
| **pitfall-proof control**: one legacy syevd n=16 enqueued behind an in-flight 512 MiB memset (`p5_timing --controls`, `outputs/p5_controls.txt`) | memset alone 1.43 ms on the GPU; host spent **14.68 ms inside the call** (f64) / **1.61 ms + 0.37 ms sync** (c64, ≈ memset + call) → the call waited for the GPU |
| `cusolverDnXsyevd` (64-bit API, f64) n=16 / n=1024 | 308 µs/call "enqueue", sync after 267 µs / 48.6 ms/call, sync after 15 ms → **also blocks**; w bitwise equal to the legacy call; workspace 614 KiB / 33 MiB device + 0 host; wall time 0.30 ms / 46.99 ms (= legacy) |
| `cusolverDnXsyevd` (c64) n=16 / n=1024 | 435 µs/call, sync after 392 µs / 107 ms/call, sync after 51 ms → blocks; wall 0.45 ms / 106.6 ms |

**Verdict P5: `syevd` is the driver to use — `syevj` is slower at every size
(1.3× at n = 64 f32 up to 18.6× at n = 1024 c64; > 10 s at 4096) *and* less
accurate; there is no size niche for it in this build. The cuSOLVER calls
are host-blocking (legacy and 64-bit API alike): the host returns only after
the GPU work is done, so the stack-path cost is ≈ 0.3 ms per matrix (f64,
n = 16; 0.08 ms f32; 0.45 ms c64) and **cannot be overlapped** through the
stream — ≈ 3300 matrices/s upper bound for a 16×16 f64 stack, whatever the
batch size.**

## P6 — the row-major view claim

Row-major Hermitian A (n = 64) and SPD B uploaded as is; `uplo = UPPER`
(the `uplo.flip()` of a RowMajor `Lower` request); buffer read row-major;
compared elementwise in |·| with NumPy/SciPy V:

| dtype | call | λerr vs NumPy | max‖\|buf\|−\|V.T\|‖ (real) / ‖\|buf\|−\|V.conj().T\|‖ (complex) | max‖\|buf\|−\|V\|‖ **without** transpose | after conj-transpose: max‖\|·\|−\|V\|‖ | checks of the restored V |
|---|---|---|---|---|---|---|
| f64 | syevd | 4.7e-16 | 8.9e-15 | 0.39 | 8.9e-15 | residual 1.2e-15, orth 1.3e-15 |
| f64 | sygvd itype 1 | 5.3e-16 | 1.3e-14 | 0.32 | 1.3e-14 | residual 1.1e-15, ‖VᴴBV−I‖ 2.2e-15 |
| c64 | syevd | 5.0e-16 | 7.9e-15 | 0.27 | 7.9e-15 | residual 1.4e-15, orth 1.3e-15 |
| c64 | sygvd itype 1 | 5.1e-16 | 1.9e-15 | 0.19 | 1.9e-15 | residual 1.0e-15, ‖VᴴBV−I‖ 1.3e-15 |
| f32 | syevd / sygvd | 1.9e-7 / 2.8e-7 | 2.9e-6 / 8.3e-6 | 0.39 / 0.32 | 2.9e-6 / 8.3e-6 | residual 6.5e-7 / 5.7e-7 |
| c32 | syevd / sygvd | 2.0e-7 / 3.3e-7 | 2.3e-6 / 1.0e-6 | 0.27 / 0.19 | 2.3e-6 / 1.0e-6 | residual 7.3e-7 / 5.0e-7 |

(All `status 0, info 0`; 8/8 ok.) The sign/phase freedom is excluded by the
|·| comparison; the "without transpose" column shows the raw buffer is not V
in any reading (differences O(0.3)).

**Verdict P6: confirmed for all four dtypes — the row-major buffer holds Vᵀ
(real) resp. Vᴴ (complex) after the flipped-uplo call; the eigenvalues are
identical to NumPy's; one in-place conjugate-transpose (plain transpose for
real dtypes) of the buffer restores V to 1e-15 / 3e-6 with correct residuals.
Zero-copy + one in-place pass is a valid route (and `eigvalsh` needs no pass).**
*(Superseded as a decision by D5 (revised): the route is valid but is not the
CPU's; the eigensolvers go through the pack bridge. P6's facts stand.)*

## P7 — destruction

n = 64, random Hermitian A / SPD B, the UPLO-opposite triangle of A
pre-filled with a recognizable pattern; "read" = the triangle the routine was
told to read; identical results for f64 and c64:

| routine | A, read triangle | A, opposite triangle | B |
|---|---|---|---|
| syevd V L / V U | all overwritten | **all overwritten** (the full buffer is V) | — |
| syevd N L | overwritten (tridiagonal) | **unchanged** | — |
| syevd N U | unchanged | overwritten | — |
| syevj V L | all overwritten | all overwritten | — |
| syevj N L | all overwritten | all overwritten | — |
| sygvd itype 1 V L | all overwritten | all overwritten | lower triangle (2080/4096) → Cholesky factor; upper intact |
| sygvd itype 1 N L | overwritten | unchanged | lower triangle overwritten |
| sygvj itype 1 V L / N L | all overwritten | all overwritten | lower triangle overwritten |

**Verdict P7: `sygvd`/`sygvj` destroy B (the read triangle holds the Cholesky
factor), `syevd`/`syevj` with `jobz = N` destroy the read triangle of A (so A
is destroyed in every mode — the `eigvalsh` input cannot be preserved), and
with `jobz = V` both triangles of A are overwritten by V. The opposite
triangle is never read (P2: NaN there does not affect the result). The
in-place `TensorMut` path is therefore semantically identical to the CPU
driver's behaviour on the raw buffer.**

## Consequences for the translation (settled facts)

1. **Bindings**: every routine needed (`Xsyevd`/`Xsyevj`/`Xsygvd`/`Xsygvj` +
   `_bufferSize`, the `SyevjInfo` API, the enums) is bound in cudarc 0.19.10
   and resolves at run time against `libcusolver.so.12.2.0.1` (CUDA 13.2
   runtime, version 12200). The loaded file is the 13.2 one, not the 13.5 in
   `ldconfig` — log `cusolverGetVersion` in `is_available()`.
2. **Conventions**: all four dtypes, both drivers: w ascending (syevj sorted
   by default), unit-norm columns, LAPACK itype semantics with
   `VᴴBV = I` (itype 1, 2) and `VVᴴ = B` (itype 3); the unreferenced triangle
   and the imaginary part of the diagonal are never read; complex data is
   interleaved `(re, im)` = cudarc `double2`/`float2`.
3. **Accuracy**: `syevd`/`sygvd` are LAPACK-grade (residual ≤ 4.8e-15
   f64/c64, ≤ 1.8e-6 f32/c32 at n = 1024; no clustered-spectrum loss on a
   4-fold cluster). `syevj`/`sygvj` are ~100× less accurate in f64 (6e-13)
   and ~250× in f32 (4.6e-4, not improvable by tolerance) — a `"evj"`/`"gvj"`
   driver option would be for experimentation only; the default stays `syevd`.
4. **Fingerprints**: all 16 golden values of `func_f64/eigh.rs` and
   `func_c64/eigh.rs` are reproduced on the GPU within 1.8e-11 (tolerance
   1e-8) via the flipped-uplo zero-copy route, so the shared conformance
   bodies run unchanged (including the c64 cases with a complex diagonal).
5. **Row-major route (Q4)**: `uplo.flip()` on the row-major buffer is
   correct; the buffer then holds Vᵀ/Vᴴ and **one in-place
   conjugate-transpose** (transpose for real) yields V; `eigvalsh` needs
   nothing. Confirmed numerically in the four dtypes, standard and
   generalized.
6. **Error contract**: `sygvd` reports `n + k` (LAPACK), `sygvj` reports `k`
   (no offset), non-converged Jacobi reports `n + 1`, and NaN paths report a
   non-deterministic value that is > 0 in 60/60 samples. Treat `info ≠ 0`
   uniformly as an error and never decode it; `status ≠ 0` is an argument /
   allocation error. **Do not rely on the library to poison outputs**: a
   singular B leaves W exactly as it was (uninitialized in the planned
   driver), while NaN paths leave NaN — the poison kernel (or the error
   path's equivalent) is necessary for W and V.
7. **Workspace**: query is host-only (~50 ns), accepts null pointers, is
   independent of jobz/uplo/itype → one query per (routine, dtype, n);
   syevd ≈ 4.2 n² elements, sygvj = 2n², syevj ≈ n² + O(n); **sygvd has a
   2²¹-element floor (up to n = 512)** → 32 MiB for c64 even at n = 1: cache
   or share the workspace, never allocate per call for small n.
8. **`syevjInfo`**: NULL is fine for the query but **crashes the process**
   on the call — an RAII guard (`CreateSyevjInfo`/`DestroySyevjInfo`) is
   mandatory for the Jacobi drivers; getters return 0 before any call;
   `SetSortEig(0)` is a no-op in this build.
9. **Host cost / stack path**: the cuSOLVER calls **block the host until the
   GPU finishes** (legacy and `Xsyevd` alike; the stream itself is
   asynchronous). Per-matrix cost ≈ 0.08 ms (f32) / 0.3 ms (f64) / 0.45 ms
   (c64) at n = 16 and it cannot be overlapped; a 16×16 stack is bounded at
   ≈ 3000 matrices/s regardless of batching; at n = 1024 syevd takes
   10 ms (f32) / 46 ms (f64) / 105 ms (c64), n = 4096: 0.27 s / 1.47 s.
   CuPy and PyTorch deliver exactly the same kernel times — no faster
   alternative exists behind them. (Not probed: `cusolverDn[SDCZ]syevjBatched`
   + `_bufferSize` are also bound in cudarc — the batched Jacobi entry,
   documented for n ≤ 32, is the candidate for a non-blocking small-matrix
   stack path; it is Jacobi, i.e. inherits the accuracy of fact 3.)
10. **Destruction**: `sygvd`/`sygvj` overwrite B's read triangle with the
    Cholesky factor; `syevd`/`syevj` destroy A in every mode (read triangle
    for `jobz = N`, full buffer for `jobz = V`). In-place `view_mut`
    semantics match the CPU driver's observable behaviour.
11. **Timing shape**: `syevd` 1024 → 4096 scales ×28–31 (not ×64); `syevj`
    is slower at every size (2.4–18.6×) and did not finish 4096 in 10 s.

## P8 — the in-place conjugate-transpose kernel (the row-major `eigh` fix-up)

Question (the owner's, 2026-12-06): can the crate's existing kernels do
`a ← aᴴ` in place, and if not, what does an efficient one look like?
Machine: RTX 5070 Laptop (sm_120, GDDR7), CUDA 13.2, clocks pegged at
2700 MHz SM / 12001 MHz memory during the runs (54–58 °C, round-to-round
variance < 1 % in the interleaved protocol below). Column-major `[n, n]`
strides (`sr = 1, sc = n`), f64 unless stated; µs per call, median of
3 × ~50 ms loops, **every candidate launched once per round in 4
interleaved rounds** (the first protocol — one candidate timed to
exhaustion, then the next — was discarded: see the artifact below).

**The existing kernels cannot do it.** `kernels/elementwise.rs`'s
tiled 2-D transpose (`transpose2d_plan` + `rstsr_copy_transpose`) is an
**out-of-place** copy of a pure axis-swapped view (`cast_expr ==
"a[ia]"`, strides exactly `[1, cols]`, so a padded `ld` is refused by
the plan), and the general copy path **refuses the aliased case outright**
(`copy source and destination alias with different layouts`). The
"compose it" route is a transposed gather into a fresh buffer plus a copy
back: measured **832 µs** for the gather alone at 4096² (≈ the 829 µs of
a same-size clone, i.e. the bandwidth roof of a full move), plus one
allocation and a second full pass.

| n | flat n² (one thread per element) | flat triangle, best grid cap | **tiled 32² (shipped)** | clone (roof) |
|---|---|---|---|---|
| 64 | **1.6** | 2.2 | 2.3 | 2.6 |
| 256 | **2.9** | 4.5 | 3.2 | 2.8 |
| 1024 | 35.5 | 41.8 | **31.4** | 9.0 |
| 2048 | 159.4 | 166.9 | **124.3** | 203.3 |
| 4096 | 2092.8 | 1555.0 | **834.0** | 829.2 |

c64: 64 → 1.7 / 2.6 / 3.5 / 2.8; 1024 → 57.2 / 62.2 / **53.5** / 24.5;
2048 → 795.6 / 755.2 / **417.9** / 410.0; 4096 → 3540.5 / 2875.2 /
**1653.8** / 1676.9.

**Verdicts**

1. **The tiled pair-swap is the kernel**: one block per *tile pair* `(i,
   j)`, `i ≤ j`; the block reads both 32 × 32 tiles coalesced into
   shared memory (the `+ 1` pad is conflict-free) and writes both back
   transposed, a diagonal block its own tile in place. Every global access
   is a full line on both sides, and at 4096² it **sits on the clone roof
   to within 1 %** (f64 834 vs 829; c64 1654 vs 1677 — the swap moves the
   same bytes as a clone: n² read + n² written). Half of the launched
   blocks (the lower pairs) return at once; a triangular grid (C2) saves
   nothing (834.0 vs 833.1), so the plain `tiles × tiles` grid ships.
2. **Why the flat forms lose**: a warp of consecutive `k` reads one row
   segment coalesced but writes 32 *different rows* — one DRAM line per
   lane, whose reuse is a row away. A grid-stride cap (≤ 1024 blocks)
   recovers some of it (2093 → 1555 at 4096²) by keeping the warp near the
   rows it is about to read, but it never reaches the roof, and the best
   cap is a function of the footprint (uncapped ≤ 16 MiB, ~32 elements per
   thread ≥ 128 MiB) — a tuning knob the tiled form does not need.
3. **Small sizes are launch-bound**: below ~64 the flat n² form is the
   cheapest thing that can be launched (1.6 vs 2.3 µs at 64; 1.4 µs at
   16). `TILED_FROM = 64` (one tile boundary) switches to the tiled entry.
4. **A register-tiled 64² variant** (32 × 32 threads staging 2 × 2 each)
   ties the 32² tile (842 vs 834 µs) and its c64 shared footprint (2 × 64
   × 65 × 16 B = 133 KiB) **exceeds the 48 KiB static limit** (`INVALID_PTX`
   at JIT) — not viable without dynamic shared memory, and pointless.
5. **Through the builder** (release, 4096² f64): row-major `SYEVD` with
   the fix-up 1349 ms vs column-major without 1251 ms — the fix-up is
   ≤ 8 % of an `eigh` call at the largest size measured, ~0.1 ms at 1024.

**Measurement artifact, recorded because it fooled me for an hour.** The
first candidate enumerated the upper triangle as `(i, j) = (k / n,
k % n)` for `k < n(n+1)/2` with `j ≤ i` — which never visits rows
`i ≥ n/2` (row `i` occupies `k ∈ [i·n, i·n + i]`, inside the bound only
for `i < n/2`), i.e. **a quarter of the work**, and "won" every cell at
313 µs. The in-crate test (`c64 n = 2 (1,1): 1+1.75i vs 1-1.75i`) caught
it on the first run; the corrected triangle formula
(`i = ⌊(√(8k+1) − 1)/2⌋`, with a rounding guard) is the "flat triangle"
column above. Two lessons: a kernel bench needs a correctness check on the
same buffer before its numbers mean anything, and a result *too good to be
true* (2.6× under the clone roof for a full-matrix pass) is a bug until
proven otherwise.

## P9 — the pack bridge: three traps between a verified kernel and a passing builder

Question: implement the CPU `lapack/` `RowMajor` arm on CUDA (D5 revised)
and get the eigensolver suites green. The investigation took far longer
than the kernel; what follows is what actually went wrong, kept because
each trap is generic.

**Trap 1 — "transpose" is the wrong primitive; the bridge is a relayout.**
The first bridge used a tiled *transpose* kernel (`out(c, r) ← in(r, c)`),
verified by a round-trip test (pack then unpack = identity) that passed on
every shape — and every builder through it failed with an orthonormal `V`
of the wrong matrix. The CPU `orderchange_out_{r2c,c2r}` steps are *layout
changes of the same logical matrix* (column-major `M` → row-major `M`), a
transposition in the strides and not in the element mapping; a transposing
kernel applied to the routine's output produces `Vᵀ`. The round-trip test
could not see it: `a → aᵀ → a` is the identity for the *same* transform
twice, so it verified self-consistency, not the semantics. **A relayout
test must use a non-symmetric fixture and check the stored matrix, not a
round trip.** The kernel is now `out(r, c) ← in(r, c)`.

**Trap 2 — the oracle was the CPU, and it settled the orientation in one
run.** After an hour of index algebra ("`V` or `Vᵀ`?") the question was
closed by running the *same 3 × 3* matrix through the CPU `DSYEVD` on a
row-major `DeviceBLAS` and the CUDA `SYEVD`, printing both: identical `w`,
identical orientation (columns = eigenvectors, `|AV − VΛ| = 7e-16`), up to
eigenvector sign (OpenBLAS and cuSOLVER choose differently for two of the
three columns). The CPU driver-level tests fingerprint `v.abs()`, which is
orientation-blind and could not have settled it.

**Trap 3 — `potrf` looked like the deviation and was not.** The LAPACKE
source (`lapacke_dpotrf_work.c`) packs with the triangle-aware
`LAPACKE_dpo_trans`; a full-matrix relayout of a `potrf` result corrupts
it (the untouched triangle gets transposed into the factored one), so a
bridge built for `syevd` broke all five row-major `potrf` cells. Reading
the CPU *builder* (not the driver) settled it: `potrf` passes
`(ColMajor, uplo.flip())` and never enters the driver's `RowMajor` arm —
the CUDA flip was already a strict twin, and the bridge was reverted for
it. **Parity is with the code path the CPU actually takes, which is the
builder's call, not the driver's most visible arm.**

**Kernel facts (RTX 5070 Laptop, 4096² f64, 20 reps after warm-up):**
`rstsr_relayout2d` pack (row-major → column-major) 801 µs, unpack 796 µs
= 670–680 GB/s, the clone roof (P8: 829 µs). A `swap` flag putting the
warp index on each side's fast axis in turn was tried and measured at
**no gain** (796 vs 792 µs): the tile makes both passes sector-sequential
either way, so it was removed rather than shipped as a knob. Row limit
`65535 · 32` (grid `y`), refused above.

**Gate log (rstsr @ 69c22785 + uncommitted phase 2 + bridge):**
`entry_develop` 225/225, `entry_linalg_cuda` 35/35 (LAPACK fingerprints
through the bridge), allocation witnesses 4/4 (row-major `eigh` owns one
more buffer than before: the scratch), lib unit tests 176/176 (3 kernel
tests: non-symmetric pack/unpack over 9 shapes incl. 2 × 3, 3 × 5, 5 × 3
and tile margins, c64 plain copy, tall-block refusal), clippy `-D
warnings` and rustfmt clean, `rstsr --features cuda,linalg` and
`rstsr-openblas --features lapacke` build.

## P10 — The translation shape, and the host-write trap

**Question:** restructure the bridge into the `lapacke-translation` recipe's
two tiers (D5 second revision). The restructure itself was mechanical once
the CPU file was read as the template; what follows is what it exposed.

**Trap 4 (after P9's three) — transcribing the CPU thunk's `info` writes.**
The CPU `RowMajor` arm writes `*info = -5` / `-1011` / `-1010` for its
own failures and `return *info`. Transcribed into the CUDA thunk, those
became `info.device_ptr().write(-5)` — a **host write to device memory**,
illegal (undefined behaviour at best, a corrupted context at worst). Four
such lines shipped through a green suite: none of them is reachable from
the builder's callers (`overwritable_convert` + `testify_ld` refuse a short
`lda` earlier; the pool allocation does not fail in the tests). **A green
suite did not cover them, and only a read of the tier against the skill's
"info origin" section caught it.** The lesson for the recipe: the CPU
thunk's control flow twins; its *mechanism* for reporting does not — a
device thunk that returns `Result` reports with `Err`, and the §3b mapping
arrives without the integer codes.

**Trap 5 — a witness that cannot fail.** The write-back rule needed a
builder-level witness; the first one (`sygvd` with an indefinite `b`,
checking `a` is untouched under the check-info flag) **passed with the
guard disabled** (mutation check): `sygvd` fails on `b` before touching
`a`'s scratch, so an unconditional unpack would reproduce the input
exactly. A pre-written nonzero slot at the tier boundary fared no better:
the routine overwrote it with 0 on its success (the operand came back
holding the eigenvectors of the sentinel matrix — the guard working
correctly on a *successful* call). The discriminating test is the
kernel's own (`relayout2d_write_back_only_on_zero_info`: a written `info`
of 3 leaves the destination untouched); the builder cell is kept for the
user-visible contract, with a comment saying it does not pin the guard.
**Lesson: mutation-check every witness (P8's lesson, again) — a witness
that passes with the fix removed is documentation, not a test.**

**Measurement:** unchanged from P9 (~800 µs, 4096² f64, both directions);
the device-side guard is one extra 4-byte read per block.

**Gate log (two-tier translation):** `entry_develop` 226/226 (the new
builder cell), `entry_linalg_cuda` 35/35, witnesses 4/4, lib 178/178
(the guard test, the short-`lda` tier test), clippy/fmt/rustdoc clean,
`rstsr --features cuda,linalg` builds.

## P11 — `potrf` through the pack bridge: P9's trap 3 corrected

**Question (the owner's parity challenge, second order):** P9 concluded
that a pack bridge *corrupts* `potrf` (only the `uplo` triangle is
overwritten; LAPACKE uses the triangle-aware `?po_trans`) and that the
`potrf` translation must therefore be left off the bridge. Writing the
mechanical rule exposed the doubt: P9's measurement ran against the
**transposing** kernel (P9 trap 1), which was replaced before `potrf` was
ever re-tested. Is the CPU `potrf` translation's `RowMajor` arm right, and
does the relayout bridge serve it?

**CPU side** — `driver_potrf(RowMajor, Lower, n, buf, n)` called directly
on an SPD row-major buffer (the builder never enters this arm; it flips
and passes `ColMajor`): `info = 0`, and `L Lᵀ` from the row-major
**lower** triangle reconstructs `A` to **8.9e-16**; the upper triangle
holds the untouched original `A`. The CPU arm is dead code and **correct**.

**CUDA side** — the builder temporarily rewired to the pack bridge with
`uplo` unchanged and the two-step relayout (no flip): all `potrf` cells
pass (`potrf_reconstructs_both_orders_and_triangles`,
`potrf_f32_and_complex`, `potrf_info_contract_poison_then_check`). Reverted
after the probe; the move is planned, not done.

**Why it works despite the untouched triangle.** The scratch holds `A`
column-major; `potrf` writes `L` into its column-major `uplo` triangle;
the other triangle keeps `A`'s mirror. The relayout writes the scratch's
*logical* `(r, c)` to the buffer's `(r, c)`, so `L` lands in the buffer's
`uplo` triangle and `A`'s mirror in the other — exactly the CPU's result
(the caller is told the other triangle is garbage). The full-matrix copy
is harmless because the caller never reads that triangle; the relayout
does not *move* entries between triangles the way a transpose would.

**Verdict P11: both traps of P9's conclusion are withdrawn.** (1) The
`potrf` translation carries the full two-branch `_work` under the rule,
like every routine — no exception. (2) "The bridge corrupts `potrf`" was
an artifact of the transposing kernel. **Lesson (the skill's §11.5):**
a conclusion measured with a known-broken instrument must be re-measured
when the instrument is fixed; P9 recorded the fix and the conclusion side
by side without reconciling them.

# Probe results (phase 0)

Agent-authored 2026-12-04. Probes P1, P4, P8 of [`PLAN.md`](PLAN.md) §3,
run on the RTX 5070 Laptop GPU (sm_120), CUDA 13.2 toolkit, cudarc 0.19.10
(`~/Git-Others/cudarc` @ `ec1cac7`, features `driver, cublas, cusolver,
cuda-version-from-build-system`). Sources: `probes/src/bin/p{1,4,8}_*.rs`
(depend on cudarc directly, not on rstsr). No clock locking; times are
min-of-3 host-synced wall time and are for mode *comparisons within a run*,
not acceptance gates.

**Gate G1: passed — all three probes ran to completion; the verdicts below
enter `DECISIONS.md` as facts, not new decisions.**

## Environment facts (matter beyond the probes)

- The runtime cuSOLVER reports `cusolverGetVersion = 12200` (product
  version 12.2) **inside CUDA 13.2**; its soname is `libcusolver.so.12`
  (the CUDA-13 soname is unchanged). The library actually loaded is picked
  by the normal `LD_LIBRARY_PATH`/ldconfig search — this machine also has
  a CUDA 13.5 toolkit registered in ldconfig (`/usr/local/cuda-13.5`).
  rstsr-cuda hardware tests should pin or at least log the loaded library
  (`cusolverGetVersion`) — D15's `is_available()` probe is the place.
- cudarc 0.19.10's build script enabled `dynamic-loading` (all library
  symbols resolved by `dlopen` at run time) — so rstsr-cuda's link-time
  assumptions do not apply to cudarc; absence of a symbol is a *run-time*
  failure.
- `cublasFillMode_t` conventions verified by P1: **UPPER ⇒ `A = Uᵀ·U`,
  LOWER ⇒ `A = L·Lᵀ`** (both were checked to 2.2e-16 on a 3×3).
- `cusolverDnDpotrf_bufferSize` costs 0.016–0.15 µs/call — genuinely
  host-only (D16's cache is a nicety, not a necessity).

## P1 — link and ABI (all items PASS)

| item | result |
|---|---|
| driver init + handles on one stream | ok (cuInit, primary ctx, cublas, cusolverDn) |
| cusolverGetVersion | 12200 (product version; CUDA 13.2 toolkit) |
| cusolverDnGetMathMode default | CUSOLVER_DEFAULT_MATH |
| SetMathMode(FP64_EMULATED_FIXEDPOINT) round trip | ok (4) |
| SetEmulationStrategy(EAGER) accepted | status 0 |
| Dpotrf_bufferSize n=4096, 2000 calls | 0.016 µs/call (host-only) |
| Dtrsm 3×3 lower solve, max \|Lx−b\| | 0 (PASS) |
| Dpotrf UPPER 3×3 SPD | info 0, max \|UᵀU−A\| = 2.2e-16 (PASS) |
| Dpotrf LOWER 3×3 SPD | info 0, max \|LLᵀ−A\| = 4.4e-16 (PASS) |

Verdict: cudarc's `cusolver` bindings are usable as-is on CUDA 13.2 /
sm_120; the `cusolver_wrap` shape (handle per stream, set-stream at
creation, status → `Error`) is confirmed workable.

## P4 — what potrf/trsm leave behind on non-PD input (D12, R1)

| case | info | buffer state after the failed call |
|---|---|---|
| indefinite `diag(1,1,−1)` (f64, n=3), Upper/Lower | 3 | failing pivot is **NaN** (already!), 1 element changed, untouched triangle intact |
| exactly singular `diag(1,1,0)` (f64, n=3), Upper/Lower | 3 | buffer **unchanged** — a plausible-looking partial factor, **no NaN anywhere** |
| exactly singular `diag(1,1,0)` (f32, n=3), Upper/Lower | 3 | same (unchanged) |
| Hilbert 64 (numerically indefinite), Upper | 14 | columns ≥ 14 partially factored: 1326 NaN/Inf (Upper) / 50 (Lower); untouched triangle intact |
| singular `trsm` (`L = diag(1,1,0)`, `b = [1,2,3]`) | — | **status 0**, `x = [1, 2, inf]` |

Verdict:

- **The poison kernel is necessary as a *guarantee*, not a repair** (R1
  resolved): cuSOLVER already NaN-marks the failing pivot for
  negative-diagonal inputs, but the exactly-singular case leaves a
  plausible-looking factor with no non-finite value at all — a silent
  hazard on its own. The fused NaN-fill + mark kernel stays as designed
  (D12/D24).
- The untouched triangle always survived → `cho_factor`'s "keep the other
  triangle" is safe even on failure; the poison kernel may overwrite the
  failed slice's *kept* triangle with NaN — acceptable (the slice failed),
  and it makes the failure uniformly visible.
- `trsm` has no singularity signal except Inf/NaN in the result (D14
  confirmed).

## P8 — f64 emulation through the X API on sm_120 (D26, R2)

`A = R·Rᵀ/N + 0.2·I`, N = 4096 f64 (deterministic RNG); baseline residual
`‖UᵀU−A‖/‖A‖ = 4.3e-16` (the timed rows include a uniform ~6 ms 128 MiB
upload per rep — comparisons are between rows, not absolutes).

| Xpotrf mode (strategy) | time (ms) | info | dev ws | host ws | ‖L−L_ref‖_U/‖L_ref‖_U | bit-eq |
|---|---|---|---|---|---|---|
| DEFAULT_MATH (default strat) | 96.65 | 0 | 384 | 0 | 0 | true |
| DEFAULT_MATH + EAGER | 96.75 | 0 | 384 | 0 | 0 | true |
| FP64_EMULATED_FIXEDPOINT (default strat) | 91.33 | 0 | 384 | 0 | 0 | true |
| **FP64_EMULATED_FIXEDPOINT + EAGER** | **91.76** | 0 | 384 | 0 | 1.18e-16 | **false** |
| FP32_EMULATED_BF16X9 + EAGER | 96.63 | 0 | 384 | 0 | 0 | true |

Xgetrf spot check (N = 1024, `A = random + 3I`; times include the upload):

| Xgetrf mode | time (ms) | info | bit-eq DEFAULT |
|---|---|---|---|
| DEFAULT_MATH | 5.89 | 0 | — baseline |
| FP64_EMULATED_FIXEDPOINT + EAGER | 7.39 | 0 | **false (engaged)** |
| FP32_EMULATED_BF16X9 + EAGER | 5.89 | 0 | true |

Also: legacy `Dpotrf` lwork for N = 4096 is only **48 f64 elements** on
this toolkit (the library manages its own panels); the X API asks for
**384 B device + 0 B host**. So the per-call workspace for `potrf` is
trivial — D16's cache matters for the *general* class, not for `potrf`.

Verdict:

- **The emulated modes engage only through the X API** (the legacy
  `cusolverDnDpotrf` run bit-matched the default in the earlier
  COMPUTE-MODES experiment) — P8 confirms this on the Rust path too.
- Engagement requires **math mode AND emulation strategy** (mode alone
  did not change results under the default strategy; EAGER did). Any
  future opt-in must expose the strategy, and the workspace cache key
  gains `math_mode × strategy` (D26 amended).
- Value on this card: `potrf` N = 4096 is ~5 % faster at 1.2e-16 relative
  deviation (well-conditioned input); `getrf` 1024 is **slower** (−25 %).
  No accuracy cliff for well-conditioned inputs, but the deviation is
  data-dependent. **Wave-2 opt-in, low priority** (R2 resolved).
- Benchmark pitfall discovered the hard way (P8's first run): `potrf` in
  place on its own output factors a non-SPD buffer → `info > 0` mid-bench
  — every timed rep must re-upload a fresh `A`. This applies to any
  future rstsr CUDA benchmark harness.

## P9 — host cost of one `POTRF` builder call (2026-12-04, phase 3b)

Question: the twin is per matrix (the CPU builder's shape), so a phase-5
entry calls it once per slice. What does one call cost on the host?

Harness (temporary, deleted; debug build, RTX 5070 Laptop, default
stream): a column-major SPD f64 matrix held mutable (the zero-copy cell),
`DPOTRF::default().a(a.view_mut()).uplo(Lower)…run()` looped 2000 times
after 100 warm-up calls. "enqueue-only" = wall time of the loop before
any sync; "incl. sync" = up to the final `synchronize`.

| n | enqueue-only | incl. final sync | reading |
|---|---|---|---|
| 16 | 54.7 µs | 58.8 µs | host-bound |
| 64 | 56.6 µs | 61.0 µs | host-bound |
| 256 | 517 µs | 558 µs | device-bound in this harness (the loop's input degrades after the first factorization — read as "≥ ~0.5 ms", not as a `potrf` timing) |

Per call the builder does: a workspace-size cache lookup (host); three
stream-ordered allocations and frees (`cuMemAllocAsync`/`cuMemFreeAsync`:
workspace, info slot, the poison kernel's offset scratch); one memset; one
8-byte H2D; the driver enqueue; the poison launch, whose key hashes the
assembled source every call. The breakdown of the 55 µs is not measured.
For scale: the `tri` kernel is launch-bound at ~6 µs (PLAN §6.1); the
cuBLAS GEMM bench gives f64 100³ ≈ 30 µs per call (PLAN §5.3).

Consequence: O2 (PLAN §13) — the owner's decision before phase 5.

## P9b — where a `POTRF` builder call's time goes (2026-12-04 night)

P9 read its 55 µs as host time. It is not. Two measurements (a temporary
in-crate test, deleted; release build; RTX 5070 Laptop, default stream):

1. *Tight loop* (P9's harness): 56 µs per iteration in release as well as
   in debug — although debug inflates host work about tenfold (the poison
   launch alone: 23.7 µs in debug, 7.1 in release).
2. *Enqueue with the GPU busy*: a ~1.1 ms device-to-device copy is put in
   flight on the same stream, then one call is enqueued and timed on the
   host (median of 200). A pure enqueue returns at once; anything that
   waits on the device returns after the copy.

| enqueued behind the busy GPU (n = 16, f64, zero-copy cell) | host µs |
|---|---|
| `POTRF::run`, the whole call | **19.4** (min 17.2; n = 64: 18.4) |
| — poison kernel launch (scratch alloc + argument upload + launch) | 8.8 |
| — cuSOLVER `cusolverDnDpotrf` enqueue | 6.7 |
| — `InfoSlots::new_f(1)` (alloc + memset + free) | 2.3 |
| — workspace alloc + free | 0.8 |
| — glue: convert, order vote, ld, handle, cache lookup, size query | 0.2 |

No call waited for the copy: nothing in the path blocks. The parts add up
(18.8). Device time (events around one call): one `potrf` **53.6 µs** at
n = 16 and **53.7 µs** at n = 64 — a fixed pipeline in the legacy cuSOLVER
entry at this size; one poison kernel 9.3 µs; one builder call, first to
last kernel, 61.7 µs.

Reading: the tight loop's 56 µs is **device** throughput (the host, at
19 µs, runs ahead until the launch queue fills), not a host floor. P9's
"host-bound at n ≤ 64" becomes *device-bound in cuSOLVER's legacy `potrf`*;
O2 is re-scoped in PLAN §13. Not measured — the sweep was stopped as too
slow: `trsm`'s profile and `potrf`'s device time for n ≥ 256.

## P9c — what the 54 µs of device time is (2026-12-04 night, nsys)

A temporary integration test (deleted), debug build, nsys 2025.6.3, n = 16
SPD f64; two regimes (calls repeated on one buffer; the matrix restored from
the host before every call). Untraced: 56 µs per call in the tight loop,
62 / 67 µs for an isolated call. Traced, per builder call (60.7 µs wall):

| GPU operation | µs |
|---|---|
| `kernel<getrf_wo_pivot_params<double, 0, 256, 1, 64, 64, …>>` — cuSOLVER's factorization kernel at n = 16 | **47.6** |
| 3 × memset, 1 × H2D, `xxtrf4_set_info_ker`, `rstsr_linalg_poison` | 3.7 |
| GPU busy / idle | 50.8 / 9.9 |

Host: 29.1 µs inside 58 CUDA calls per iteration under nsys. cuSOLVER's own:
2 `cudaLaunchKernel`, 2 `cudaMemsetAsync`, 6 `cuEventCreate`, 8
`cuEventRecord`, 18 `cuStreamWaitEvent` per call. Ours: 1 `cuLaunchKernel`,
1 H2D, 1 memset, 3 alloc + 3 free.

Reading: **the 54 µs is the execution time of one cuSOLVER kernel.** At
n = 6–8 (the builder test traced first) cuSOLVER picks its small
`potrf_alg2_{set_info,cta_upper,reset_info}` kernels — about 8 µs of work in
three launches, a whole call 22 µs; at n = 16 and 64 it picks a blocked
64 × 64-tile kernel that takes 47.6 µs for one tile, whatever n is. A trace
at another n therefore showed a different kernel; the first device-time
reading (P9b) was right for n = 16–64, and the "small kernels" retraction
drawn from the n = 6–8 trace was wrong.

The 6.7 µs enqueue of `cusolverDnDpotrf` is that list of internal calls:
two launches, two memsets and six events per call. First use adds about
0.25 ms once (five `cudaMalloc`, ~24 events, slow first launches).

## P10 — the shared conformance body on CUDA: what it found (2026-12-05)

Temporary integration tests (deleted), debug build, RTX 5070, CUDA 13.2. The
first full run of the shared `linalg_func` body on CUDA: 25 passed, 10 failed,
three causes.

**The workspace cache key lacked the triangle.** `test_cholesky` failed on its
second call (`cholesky((b.view(), Upper))` after `cholesky(b.view())`) with
`CUSOLVER_STATUS_INTERNAL_ERROR`; the same 1024 × 1024 matrix, factored alone
in a fresh process, was exact (`max |L Lᵀ − A| = 2.8e-14`, fingerprint
43.21904478556205 against the CPU's 43.21904478556176). Bisected with four
variants in one process:

| call on the 1024² `'b'` matrix, row-major device | result |
|---|---|
| `cholesky_f(m.view())` (triangle `Lower` → `uplo_call = Upper`) | ok |
| then `(m.view(), Some(Lower))` (→ `uplo_call = Upper`, a cache hit) | ok |
| then `(m.view(), Some(Upper))` (→ `uplo_call = Lower`, a cache hit with the `Upper` size) | `INTERNAL_ERROR` |

`cusolverDn<t>potrf_bufferSize` takes `uplo`, and the lower and the upper
blocked paths need different workspaces; the cache key was `(routine, dtype,
n, math mode)`. Fix: `WorkspaceKey.lower`. A regression assertion is in
`entry_develop::test_cusolver_wrap`.

**`[n, 1]` results could not be reduced.** `check_solution` of the shared
`cho_solve` tests does `(a % x - b).abs().max_f()`, and `x` of a single
right-hand side is `[n, 1]` with strides `[1, 1]` from the matmul: "cuda
reduce: contracted part is not one contiguous block". `block_run` compared the
stride of every axis, a size-1 axis included. Fix: size-1 axes are left out of
the walk and of the reported order (the matmul side already ignored them when
comparing its two operands).

**Not a defect, but a trap for the next probe:** the 1024 × 1024 `'b'`
manifest matrix is positive definite (NumPy: smallest eigenvalue 0.064), but
its first `n²` entries reshaped to `n × n` for `n < 1024` are not — a sweep
over sizes on that data reports `info = 2..5` and NaN-filled factors for
every `n` from 8 to 512 and success only at 1024. The lower triangle at
`n < 1024` is a different matrix.

Run of the adapted body after the fixes: 35 passed in 4.4 s
(`--test-threads=1`).

## P11 — cuSOLVER's `potrf`: the upper triangle is the slow one (2026-12-05, phase 7)

`bench/py/p11_triangle.py`: PyTorch's `torch.linalg.cholesky(A, upper=...)`
on the same f32/f64 matrix of n = 4096, median of 9 calls after a 1.5 s spin
(PyTorch 2.13.0+cu132; its cuSOLVER is 12.2.0, byte-identical in size to the
toolkit's, `cusolverGetVersion` 12200 for both). Two matrices — the
diagonally dominant fixture of the bench and a Gram matrix — gave the same
times; the values do not matter.

| triangle factored, n = 4096 | f32 | f64 |
|---|---|---|
| lower (`upper=False`) | **4.46 ms** | **74.1 ms** |
| upper (`upper=True`) | 7.57 ms | 93.1 ms |
| ratio | 1.70× | 1.26× |

This is the gap of the phase-7 table: the rstsr row-major device factors the
row-major lower triangle, which is the column-major *upper* one, so its
default takes the slow path (7.38 ms / 91.5 ms in place); CuPy, which also
computes the upper factor and transposes it, sits at the same numbers
(7.4 ms / 88.4 ms); PyTorch's default takes the quick one (4.48 / 70.4 ms
with its copy). The earlier "4.46 / 70.8 ms" baseline (COMPUTE-MODES.md) was
the lower-triangle call. The 3b finding that the two triangles need
different workspace sizes (P10) is the same fact seen from the size query.

Consequence for wave 2 (not decided): for a symmetric input the entry could
factor the quick triangle and transpose the factor into the requested one —
one triangular transpose (≈ 1 ms at n = 4096, f64) against 3.1 ms (f32) /
19 ms (f64) saved. `cho_factor` of a matrix whose other triangle is junk
must read the requested triangle, as the contract says.

## P12 — the entry loop over a stack: 16–22 µs of host per matrix (2026-12-05, phase 7)

From the bench (`cho_factor` in place on stacks, release build, medians):

| stack | call, per matrix | enqueue of a 16-matrix stack, per matrix | beyond the host | PyTorch batched, per matrix |
|---|---|---|---|---|
| 1000 × 16 × 16, f32 | 17.2 µs | 16.6 µs | 0.6 µs | 0.049 µs |
| 1000 × 16 × 16, f64 | 17.8 µs | 16.4 µs | 1.4 µs | 0.098 µs |
| 1000 × 64 × 64, f32 | 33.1 µs | 21.7 µs | 11.4 µs | 0.32 µs |
| 1000 × 64 × 64, f64 | 77.0 µs | 21.5 µs | 55.5 µs | 1.0 µs |

The enqueue time is the host cost of the entry per matrix: it is the same for
f32 and f64 and grows with the cuSOLVER call's own enqueue work (P9b: 19 µs
for the builder at these sizes). At 16 × 16 the loop is host-bound (the
device adds ≤ 1.4 µs); at 64 × 64 f32 a third of the time is device work;
at 64 × 64 f64 the blocked cuSOLVER kernel (47.6 µs, P9c) dominates. The
CPU OpenBLAS device needs 1.4 µs (16 × 16) to 9.4 µs (64 × 64 f64) per matrix
through the same entry; PyTorch's batched `cholesky` 0.05–1 µs.

Method note: the enqueue time of the *1000*-matrix stack equals its call time
(17–77 µs per matrix) — once the launch queue fills, the host blocks on it,
so the queue never filling (16 matrices) is what makes the enqueue time a
host measurement.

## Probe-by status

| probe | PLAN §3 acceptance | status |
|---|---|---|
| P1 | statuses 0, info 0, exact to 1e-14 | **passed** |
| P4 | record changed entries / NaN / info | **done** — poison stays necessary |
| P8 | does `Xpotrf` engage emulation; time; accuracy | **done** — engages via X API + EAGER; ~5 % on potrf 4096; wave-2 opt-in |
| P9 | µs per `POTRF` builder call (enqueue-only, incl. sync) | **done** — ≈ 55 µs per loop iteration; *reading corrected by P9b: device-bound*; feeds O2 |
| P9b | where the 55 µs go (host vs device) | **done** — host ≈ 19 µs, device ≈ 54 µs per legacy `potrf`; O2 re-scoped |
| P9c | what the 54 µs of device time is (nsys) | **done** — one cuSOLVER kernel, 47.6 µs at n = 16: a blocked 64 × 64-tile kernel on a 16 × 16 matrix |
| P-extra (loop vs batch) | not required for wave 1 | deferred |
| P10 | (unplanned) the shared body on CUDA: first-run failures | **done** — three causes, all fixed; `patches/0009`, committed `23884dc..5959ea7` |
| P11 | (phase 7) why `potrf` lags PyTorch | **done** — the upper triangle is the slow one (1.26× f64, 1.70× f32); wave-2 route noted |
| P12 | (phase 7) is the entry loop host-bound | **done** — 16–22 µs of host per matrix; host-bound at 16 × 16; batched is 76–350× quicker |

## Files

- `bench/` (phase 7): the criterion bench, `py/ref_gpu.py`, `py/p11_triangle.py`,
  `tools/run_all.sh`, `tools/summarize.py`, `results/run-2026-12-05/`
  (`bench/README.md`).
- `probes/Cargo.toml`, `probes/.gitignore` (`/target`), `probes/src/lib.rs`
  (shared `Gpu`/helpers), `probes/src/bin/{p1_link_abi,p4_nonpd,
  p8_xpotrf_emul}.rs`.
- Run recipe: `cargo build --release` then
  `LD_LIBRARY_PATH=/usr/local/cuda-13.2/targets/x86_64-linux/lib:$LD_LIBRARY_PATH ./target/release/p{1_link_abi,4_nonpd,8_xpotrf_emul}`
  (the explicit toolkit lib dir guards against another toolkit's
  `libcusolver.so.12` being first in the search path).

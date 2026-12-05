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

*Corrected by P13 (2026-12-05): the 47.6 µs was an idle-clocked reading;
at the linalg clock the same kernel takes 6.3 µs (f32) / 12.6 µs (f64) at
n = 16 and 25 / 67 µs at n = 64.*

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

## P13 — the lean host path of the `potrf` entries (2026-12-05, after phase 7)

Owner, on the phase-7 report: *"A leaner host path per slice, worth at most
16 of 17–33 µs per matrix. You can try this, note you are not auto commit
this."* Tried, then **dropped by the owner** (D50: *"I still feel keep CPU
shape at now is still important issue"*); rstsr is back at the clean
`5959ea7`, the diff is kept as
[`patches/0010-lean-host-path.diff`](patches/0010-lean-host-path.diff).
Tables: [`bench/results/run-2026-12-05-lean/summary.md`](bench/results/run-2026-12-05-lean/summary.md).

### The floor — the bare `cusolverDn<t>potrf` call (`probes/src/bin/p13_potrf_floor.rs`)

Release build, GPU at its linalg clock (3 s of `potrf` 4096² before each
dtype, a 4096² `potrf` in flight ahead of every device sample). Host
enqueue: 16 calls behind a sync, the queue never fills (median of 200).
Device: 200 calls enqueued behind the blocker, events around them (median
of 10).

| dtype | n | host enqueue, µs/call | device, µs/call | loop of 1000 bare calls, µs/matrix |
|---|---|---|---|---|
| f32 | 16 | 5.0 | 6.3 | 6.0 |
| f32 | 64 | 9.9 | 24.9 | 23.7 |
| f64 | 16 | 4.9 | 12.6 | 12.2 |
| f64 | 64 | 9.8 | 66.8 | 65.9 |

So the floor of *any* per-matrix loop is 6–67 µs of **device** time per
matrix: cuSOLVER's legacy `potrf` is one blocked kernel per call. This
corrects P9b/P9c in two points: their 47–54 µs per call was taken on an
idle-clocked GPU (the same kernel takes 12.6 µs for f64 n = 16, 6.3 µs
for f32, at the linalg clock), and the cost is not "whatever n is": n = 64
costs 2× (f32) to 5× (f64) of n = 16.

### Where the entry's 16.6 µs of host time went (`probes/src/bin/p13b_host_pieces.rs`)

Every piece enqueued behind the blocker (the stream busy, as in the entry
loop); 16 calls per sample, median of 300; f64, n = 16.

| the entry's per-slice model | µs per slice |
|---|---|
| A. bare `potrf` | 4.8 |
| B. A + workspace alloc + free | 5.2–7.6 |
| C. B + info slot (alloc + memset + free) | 6.8–9.4 |
| D. C + the poison launch (8 B scratch alloc + H2D + free, one kernel) | 10.1–12.6 |
| E. D + the `tril` launch (the same) | 13.4–15.7 |
| F. E with the buffers allocated once before the loop (the hoisted form) | 5.1 |

Two runs; the spread is the stream-ordered allocation pair, which costs
0.3 µs or 3 µs depending on the pool's state (7.3 µs on an idle stream).
Single pieces behind the busy stream: a launch 1.4 µs, an 8-byte H2D
1.3 µs, a 4-byte memset 1.0 µs, an event record 0.09 µs, cudarc's two
tracking events per allocation 0.12 µs. The model's 13.4–15.7 µs plus the
entry's own host work (the kernel source re-assembled and hashed per
launch, the locked lookups, the slice views) is the measured 16.6 µs.

### What the change was (`patches/0010`; not in rstsr)

- `cholesky` and `cho_factor` no longer call the per-slice twin:
  `potrf_stack` (in `lapack_solve/potrf.rs`) creates the builder's
  per-call resources once — handle, workspace, one info slot per slice —
  and enqueues one `potrf` per slice; the info policy runs once over the
  stack (one poison launch over every slice, or the flag's check).
- `tri_stack` (in `ref_impl_blas.rs`): the other triangle of the whole
  stack in one `tril`/`triu` (under a column-major device the matrix
  axes are moved to the end for the call).
- The per-slice twins `ref_impl_cholesky_f` / `ref_impl_cho_factor_f`
  are gone; the slice-index thread-local is gone (the index is the slot's).
- Poison kernel: one launch covers a whole stack, whose blocks race, so
  the first failed slice is now found by one thread scanning the infos
  in order (block 0); a multi-block launch could record slice 3 before
  slice 1 (caught by `entries_record_the_first_failed_slice`).
- New test `stack_forms_write_through_every_layout`: in place with a
  leading dimension and a stack offset, an off-order mutable stack, a
  failed slice of a strided stack, both device orders. All suites green
  (lib 170, `entry_linalg_cuda` 35, `entry_develop` 214, `alloc_trace`
  linalg 13, `entry_row_cuda` 249, clippy, both CUDA pins).

### Result (medians, µs per matrix; "host" = enqueue of a 16-matrix stack)

| | f32 16 × 16 | f32 64 × 64 | f64 16 × 16 | f64 64 × 64 |
|---|---|---|---|---|
| `cho_factor`, host | 16.6 → **5.7** | 21.8 → **10.6** | 16.4 → **5.6** | 21.4 → **10.4** |
| `cho_factor`, call | 17.2 → **6.2** (2.8×) | 33.2 → **25.6** (1.3×) | 17.7 → **12.7** (1.4×) | 77.0 → **69.2** (1.1×) |
| `cholesky`, host | 24.1 → **6.2** | 28.4 → **11.0** | 24.0 → **6.1** | 28.1 → **10.9** |
| `cholesky`, call | 24.7 → **6.3** (3.9×) | 35.3 → **25.4** (1.4×) | 24.8 → **12.7** (1.9×) | 79.9 → **69.1** (1.2×) |
| bare call (the floor) | 6.0 | 23.7 | 12.2 | 65.9 |
| PyTorch batched | 0.049 | 0.32 | 0.098 | 1.0 |
| loop / batched, before → after | 350× → 127× | 103× → 80× | 181× → 130× | 76× → 68× |

Reading:

- The loop now costs the bare call's **host** time (5–11 µs per matrix,
  cuSOLVER's own enqueue) and the call time is the bare call's **device**
  time: the loop is at its floor and device-bound at every size. What is
  left (68–130× to PyTorch's batched `cholesky`) is cuSOLVER's unbatched
  kernel — only a batched `potrf` entry removes it.
- `cholesky` gains most: its per-slice zeroing launch (7.7 µs of host)
  is one launch per stack now.
- **`solve_triangular` stacks are device-bound already**: 3.0 µs of host
  per slice against 5–68 µs of device (unchanged control in the table).
  No lean path for the `trsm` entries; this closes O2's open `trsm`
  question.
- Single matrices: unchanged (34 cases within ±6 %, the spread of two
  runs — the untouched `solve_triangular` cases move by the same amount).

### The shape cost (why it was dropped, D50)

The `potrf` entries' loop is no longer the CPU entry's loop: the
line-for-line part stops at `overwritable_convert`; the loop is two
calls. The builder twins (`POTRF_`, `TRSM_`) are untouched;
`potrf_stack` repeats the builder's 25 preparation lines. One behaviour
difference under `linalg_check_info`: every slice is enqueued, then one
check raises for the first failure (the CPU entry stops at the failure).

## P14 — the NaN fill on the f32 and c32 failure paths (2026-12-05 evening, review round 2)

**Question.** Does the poison kernel's NaN fill hold for every linalg
scalar? Only the f64 and c64 failure paths were ever exercised (P4, the
shared body, the entry tests); `entries_serve_f32_and_c32` takes a
positive-definite input.

**Found — a defect.** `rt::linalg::cho_factor` of the 4 × 4 f32 matrix
`diag(1, 1, -1, 1)` returned, in the factored triangle (row-major host
order), `[1.0, 0.0, 1.0, 0.0, 0.0, NaN, 0.0, 0.0, NaN, NaN]`: the first two
pivots factored, the rest the library's own NaNs — **no fill at all** (the
same matrix in f64 is NaN-filled). Two causes, both in how the kernel built
its fill value:

1. `nv` is a `@T@` local written as `*(rstsr_u64*)&nv = nan_a`: for `f32`
   an 8-byte store into a 4-byte `float` through a `u64` lvalue — undefined
   behaviour (size and strict aliasing) — and the typed store of `nv` that
   followed carried no NaN.
2. The pattern was keyed by `size_of::<T>()`: `Complex<f32>` (8 bytes) took
   the f64 arm, i.e. one f64 NaN in an 8-byte element (`re = 0.0`,
   `im = NaN`; by reading — the c32 assertion was not reached before the
   fix).

**Fix** — `patches/0013-nan-fill-f32-c32.diff`: the pattern follows the
real width (`0x7fc00000` per f32 for f32 and c32; one or two f64 NaNs), and
the kernel copies the two words into `nv` byte by byte (aligned at every
width, no punning). Test
`failed_f32_and_c32_slices_are_nan_in_both_components`
(`test_linalg_entries.rs`): red without the fix (the list above), green
with it; the record names slice 0 with `info = 3`. Through `cho_factor` and
`cholesky` only the factored triangle shows the fill (the entry zeroes the
other one afterwards); the builder test `potrf_info_contract_poison_then_check`
sees the whole buffer.

## P15 — is the `trsm` pedantic pin observable? (2026-12-05 night, before dropping O11)

**Question.** `trsm` pinned `MathMode::Pedantic` "so that its arithmetic
never depends on a handle-wide math mode". Before dropping the pin on the
owner's word: does the mode change a solve at all?

**Method.** A temporary integration test (deleted afterwards; not in the
tree): one lower 256 × 256 system with 32 right-hand sides, solved by the
public builders — `DTRSM` (f64), `STRSM` (f32, the same values rounded),
`CTRSM` (c32) and `ZTRSM` (c64, `ConjTrans` on the lower factor: `B = Aᴴ·X`)
— column-major, the results read back and folded into a 64-bit FNV hash;
for the real cases the relative error against an f64 forward substitution
on the host. The driver line was switched between three modes and the test
rebuilt each time. Machine: GeForce RTX 5070 Laptop, CUDA 13.2, the 12.9+
bindings (`cublas_math_mode` on), so the mode calls are real.

| case | hash, no mode | hash, `Pedantic` | hash, `TF32` | rel. error vs f64 |
|---|---|---|---|---|
| f64 | `de091226a9ac2d6c` | same | same | 5.3e-15 |
| f32 | `e59fa592493c5ab0` | same | same | 1.99e-6 |
| c32, left | `1dd689e126aeec9a` | same | same | — |
| c64, `ConjTrans` | `db2f25e1da865204` | same | same | — |

**Found.** The handle math mode does not reach `?trsm`: all three runs are
bit-identical, and f32 keeps full f32 accuracy under the TF32 mode (TF32
would show as ~1e-3). The pin protected nothing on this library — the same
as the `?syrk` measurement recorded in `matmul/drivers/syrk.rs`.

**Consequence.** The pin is dropped (O11, `patches/0015`): `trsm` goes
through `with_math_mode` with no mode, like `cublasGemmEx`. What the pin
still covered, on paper: a mode leaked onto the handle by a failed restore
in `with_math_mode` — an `Err` path no test reaches. Not covered by this
probe: another GPU or cuBLAS where `?trsm` honours the mode; the
conformance suite (`entry_linalg_cuda`, f32 and c32 included) is the guard
there.

**Also learned.** The first cut of O6 left a line of dead CUDA source
(`if (!bad) return;`) in the poison kernel. Rust cannot see a kernel's
body; the GPU suites caught it at the first launch (an NVRTC compile error,
31 of 35 conformance tests) — `cargo check`, clippy and the 172 unit tests
were all green on it. Never trust a green `--lib` for a kernel edit.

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
| P14 | (review round 2) does the NaN fill hold for f32 and c32 | **defect found, fixed** — no fill for f32, a wrong pattern for c32; `patches/0013` |
| P15 | (O11) is the `trsm` pedantic pin observable | **done** — the mode does not reach `?trsm`; bit-identical under default / pedantic / TF32 |
| P13 | (after phase 7) the lean host path of the `potrf` entries | **tried, dropped by the owner (D50)** — diff kept as `patches/0010` — host 16.6 → 5.7 µs and 24.1 → 6.2 µs per matrix (`cho_factor` / `cholesky`, 16 × 16); the loop is at the bare-call floor, device-bound: 6–69 µs per matrix; `trsm` stacks were device-bound already |

## Files

- `bench/` (phase 7): the criterion bench, `py/ref_gpu.py`, `py/p11_triangle.py`,
  `tools/run_all.sh`, `tools/summarize.py`, `results/run-2026-12-05/`
  (`bench/README.md`).
- `probes/Cargo.toml`, `probes/.gitignore` (`/target`), `probes/src/lib.rs`
  (shared `Gpu`/helpers), `probes/src/bin/{p1_link_abi,p4_nonpd,
  p8_xpotrf_emul,p13_potrf_floor,p13b_host_pieces}.rs`.
- `bench/` (after phase 7): the stack cases of `cholesky` and
  `solve_triangular`, `tools/stacks.py`, `tools/lean_summary.py`,
  `results/run-2026-12-05-lean/` (PROBES P13).
- Run recipe: `cargo build --release` then
  `LD_LIBRARY_PATH=/usr/local/cuda-13.2/targets/x86_64-linux/lib:$LD_LIBRARY_PATH ./target/release/p{1_link_abi,4_nonpd,8_xpotrf_emul}`
  (the explicit toolkit lib dir guards against another toolkit's
  `libcusolver.so.12` being first in the search path).

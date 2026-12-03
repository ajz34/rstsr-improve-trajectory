# Grill round 1 — CUDA linalg tier

Agent-authored 2026-12-03. Facts per question are inline so each is
answerable without the discussion; the detailed accounting is in
`DISCUSSION.md` §3.3 ("Memory accounting against the CPU tier"), §2.8
(PyTorch/CuPy evidence), §3.6 (info policy). Answer by editing
`GRILL-R1-ANSWERS.md` (create it; "yes" accepts the recommendation; a short
note overrides).

## A. The premise (re-asked — the discussion was read coarsely)

❓ **Q1** - **What is shared with the CPU BLAS devices**: `DeviceCuda`
implements **no** CPU `*DriverAPI` trait and reuses **no** CPU builder
(`TRSM_`/`POTRF_`/…). Shared = (a) the 38 device-generic `LinalgAPI<Inp>`
traits (`rt::cholesky`, `rt::solve_triangular`, `rt::cho_factor`,
`rt::cho_solve`, …) and (b) the device-generic `stack.rs` walker
(`StackLayout`, `stack_slice_at[_mut]`, `solve_plan`). `rstsr-cuda` gains a
dependency on `rstsr-linalg-traits`; the dtype bound of the entries is a
**local** trait `CudaLinalgScalar` (f32/f64/c32/c64, the `CudaMatMulMode`
precedent), not `BlasFloat`.

➡️ Yes.

---

❓ **Q2** - **The usage-parity contract** (what "similar to OpenBLAS" means,
concretely — DISCUSSION §3.5). For a CUDA tensor the entries offer: the
same argument tuples (`(Tr, Option<FlagUpLo>)`, `(Tr, FlagUpLo)`, bare
`Tr`; `cho_solve`'s nested forms); the same `Out` by ownership (read-only →
fresh `Tensor`, consumed → the same `Tr` written through); default triangle
by device order (`RowMajor ⇒ Lower`); matrix axes by device order; `a`/`b`
batch broadcast for solves; the in-place rule (immutable → fresh buffer;
mutable in-order → in place, strided allowed via `ld`; mutable off-order →
work buffer written back); **fresh outputs take the input's layout
preference** (the CPU linalg rule — note this differs from matmul's
"device order" rule); the other triangle zeroed by `cholesky`, kept for a
consumed input by `cho_factor`. The **only** divergence: failure reporting
(Q12–Q14).

➡️ Yes — including "fresh outputs follow the input's preference, not the
device order".

---

## B. Driver tier — the memory discipline (your emphasis)

The CPU tier's rules, recovered (skill `lapacke-translation` §2/§2a/§2b,
the builders, `TensorMutable`): f-prefer input = **zero-copy pointer with
`ld` from the stride** (padded/strided column-major is free; `ld` floors at
1); c-prefer input = one full-matrix transpose through the **blocked
serial** kernel (`orderchange_out_*_ix2_cpu_serial`, `BLOCK_SIZE` tiles);
overwriting routines **clone-or-consume regardless of contiguity** through
`overwritable_convert` → `TensorMutable::{Owned, Mut, ToBeCloned}` with
`clone_to_mut` = `view.assign(&work)`; the bridge temp is **one matrix per
slice**, inside the thunk; Hermitian factorizations need **no bridge** (the
transposed-view `uplo` flip, real and complex); offsets fold into the
pointer; zero-size never reaches the driver.

❓ **Q3** - **Order of preference per operand** (the CUDA driver's
derivation): (1) zero-copy `(ptr, ld)` whenever a unit stride exists and
the routine can address the buffer; (2) flag flips on the *same* buffer
(Hermitian `uplo.flip()`; `trsm` role-swap; `ConjTrans` by rewrite) before
any copy; (3) exactly one full-matrix pack (D2D transpose) only when the
library cannot address the buffer — and **never** an unconditional
PyTorch-style `cloneBatchedColumnMajor` clone.

➡️ Yes.

---

❓ **Q4** - **Hermitian class** (`potrf`, `potri`, `potrs`, `lauum`,
`sytrf`, `syevd`): f-prefer view/mut → 0 extra (pointer + `ld`);
c-prefer **mut** → 0 extra (`uplo.flip()` on the row-major buffer — the
same zero-copy the CPU `POTRF_` builder has); c-prefer view → 1·N (the
fresh result, nothing more); no-unit-stride mut → 1·N work buffer +
write-back, view → 1·N clone. This equals the CPU tier in every cell.

➡️ Yes.

---

❓ **Q5** - **`trsm`**: every unit-stride case is zero-copy for both
operands (`a`: `OP_N`/`OP_T` + `uplo.flip()`; `b`: in place, c-prefer via
the role-swap identity). For `ConjTrans` on a **row-major** factor the CPU
builder materializes `conj(Aᵀ)` (1·N) except in `cho_solve`, which uses the
D15 rewrite (conjugate `y`, solve `Trans`, conjugate `y`: 0 extra). The CUDA
driver takes the rewrite **always**, inside the driver (two elementwise
kernels on `b`, no copy of `a`; real dtypes skip it — `ConjTrans ≡ Trans`).
Hazard shared with the CPU D15 path: a device fault between the two
conjugations leaves `b` conjugated (a plain library *status* error
enqueues nothing, so that case is clean).

➡️ Yes — rewrite inside the driver, hazard documented.

---

❓ **Q6** - **General class** (`getrf`, `getrs`, `geqrf`, `orgqr`, `gesv`,
`gesvd`, …; no flag trick exists): f-prefer → 0; c-prefer **mut** → in place
+ **1·N work buffer** + two D2D transposes (pack, call, unpack) — exactly
the CPU thunk's `r2c → call → c2r` with a temp; no-unit-stride mut → work
buffer + write-back, view → clone.

➡️ Yes.

---

❓ **Q7** - **General class, c-prefer *view*** (the result is fresh):
(a) **CPU parity** — clone the input (N) + work buffer (N), peak 2·N, the
fresh result row-major like the input; (b) **cheaper** — pack straight into
a column-major fresh output: 1·N and one transpose, but the result's
strides are F-order where the CPU device returns C-order (values identical).
The divergence would be a stride-only difference for the general class only.

➡️ (a) parity in wave 1 — strides are part of "similar usage" and the
saving is one result-sized transpose; keep (b) as an opt-in idea only if a
user asks.

---

❓ **Q8** - **Per-slice pack buffer**: a stack is converted once by the
ownership rule (as the CPU entries do), and the pack buffer is **one slice,
reused by every slice of the stack** on the same stream (stream-ordered
reuse), mirroring the CPU thunk's per-slice temp. Never a whole-stack pack:
a 1000 × 1024² f64 batch would need 8 GB where the CPU tier peaks at 8 MB.

➡️ Yes.

---

❓ **Q9** - **The explicit transpose on CUDA** is the existing
format/transpose kernel family (memory-bound: a 1024² f64 matrix ≈ 8 MiB,
tens of µs at DRAM speed — against a factorization of hundreds of µs to
ms), blocked traversal like the CPU kernel. This is what "sufficiently
efficient" means here: the bridge is accepted for the general class, and
wave 1 writes **no** custom row-major factorization kernels.

➡️ Yes.

---

❓ **Q10** - **Ownership mechanics**: the CUDA ownership rule produces the
core type `TensorMutable::{Owned, Mut, ToBeCloned}` and uses `clone_to_mut`
for the write-back — the same type and the same three outcomes as the CPU
tier; only the classifier (the ~15-line `overwritable_convert` rule) is
CUDA-local (`linalg/convert.rs`), because the CPU one is pinned to
`Raw = Vec<T>`.

➡️ Yes.

---

❓ **Q11** - **"Never a copy for these" rules carry over**: `ld` floors at
one (an `ld`-padded view is zero-copy); offsets fold into the pointer;
zero-size results are synthesized in the entry and the library is never
called; 1-D arguments are made contiguous; dimensions/`ld`s over `i32`
are refused with `InvalidValue`, never clamped.

➡️ Yes.

---

## C. Failure reporting (the one divergence)

Facts: cuSOLVER reports `info` in **device memory**; BLAS-3 `trsm` reports
nothing (a singular factor gives Inf/NaN on every device, CPU included).
CuPy 14.1.1's `cholesky` checks `dev_info` **only** under
`cupyx.errstate(linalg='raise')` (default `'ignore'`); PyTorch always syncs
and raises.

❓ **Q12** - **Default = no read-back**: every CUDA linalg entry returns as
soon as its kernels are enqueued. For info-bearing routines one `poison`
kernel per call fills a slice whose `info` is bad with NaN, per routine:
any nonzero for `potrf`/`potri`/`syevd`/`gesvd`, negative-only for `getrf`
(`info > 0` is a valid factor with a zero pivot). Documented divergence:
the CPU devices raise `InvalidValue` (not positive definite); CUDA returns
NaN slices, visible to `is_finite().all()` and propagating into later ops.

➡️ Yes.

---

❓ **Q13** - **Opt-in check**: a `CudaRuntimeFlags` bit (`linalg_check_info`,
default **off**) makes the entry read the info array back once per call
after the stack loop (one D2H of `batch × 4` bytes + one stream wait) and
raise exactly what the CPU raises. It turns a check **on**, so it is not
an opt-out footgun; it costs a sync only for those who ask (tests,
debugging). Included in wave 1 (~30 lines once the info slots exist).

➡️ Yes.

---

❓ **Q14** - **`solve_triangular` and `cho_solve` are fully async with no
poison**: cuBLAS gives no singularity test; a singular factor yields
Inf/NaN as on every device.

➡️ Yes.

---

## D. Machine layer

❓ **Q15** - **FFI and handle**: cudarc's `cusolver` feature (plus the
`cublas` already in use) is the binding; no `rstsr-ffi` crate. A
`cusolver_wrap` module (shaped like `cutensor_wrap`) holds one
`cusolverDnHandle_t` per `CudaStreamObj`, created lazily, no lock around
calls (the header vouches for thread safety; a stream object already
serializes its users), library status → `Error` ("nothing was enqueued"),
plus an `is_available()` probe for the hardware tests.

➡️ Yes.

---

❓ **Q16** - **Workspace and info allocation**: cuSOLVER workspaces are
allocated **per call from the driver pool** (the `_bufferSize` query is a
pure host call, cached per `(routine, dtype, n)`; an allocation is ~0.6 µs
from the pool — CuPy's model), and the info array is a per-call
`CudaBuffer<i32>` of `batch` elements. Alternative: a grown per-stream
workspace (the cuBLASLt precedent, 32 MiB per stream).

➡️ Per call, cached size.

---

## E. Batching

Facts (DISCUSSION §2.8): PyTorch and CuPy keep **both** the library's
pointer-array batched entries and the loop, chosen per routine by measured
thresholds (PyTorch: triangular solve loops when `batch ≤ 8 && n ≥ 64`;
`geqrfBatched` only for `m ≤ 256`; LU by `n²` vs a dtype/batch threshold).

❓ **Q17** - **Wave 1 loops** over the slices with async library calls (no
sync). The batched entries (`trsmBatched`, `potrfBatched`, `getrfBatched`,
`getrsBatched`, …) come later behind a **measured driver bit** with
PyTorch-style thresholds, with two constraints stated in the docs:
`potrfBatched` only for `cholesky` (it clobbers the other triangle
`cho_factor` must keep), and batched entries of the **general class** cost
`batch·N` of column-major copies (a memory regression against the loop's
one-slice buffer) — so they are for the Hermitian/triangular families
first.

➡️ Yes.

---

## F. Scope, placement, tests

❓ **Q18** - **Wave 1 scope**: drivers `trsm`, `potrf`, `potri`; the
`tril`/`triu` mask kernel (`DeviceCreationTriAPI`, needed by `cholesky`);
the machine layer; `linalg/{args,pack,convert,info}.rs`; the entries
`solve_triangular`, `cholesky`, `cho_factor`, `cho_solve`; one branch off
`main` `678f4fd` (`261203/cuda-linalg-w1`); no PR until you say so.

➡️ Yes.

---

❓ **Q19** - **`potri`**: a new driver on **both** devices (CPU: a literal
LAPACKE translation — `POTRIDriverAPI` + `POTRI_` builder + ten thunks +
the driver test matrix; CUDA: one driver function in the `potrf` mould),
with **no public entry** yet (neither PyTorch nor CuPy exposes one;
`cho_solve((c, uplo), eye)` already inverts SPD matrices). It rides in
wave 1 as the template for "a routine new to both sides".

➡️ Yes.

---

❓ **Q20** - **Placement and naming** (the `matmul/` precedent):
`src/cusolver_wrap/{mod,handle,error}.rs`; `src/linalg/mod.rs` (import /
re-export only) with `outer.rs`, `cross.rs` moved from `linalg.rs`,
`args.rs`, `pack.rs`, `convert.rs`, `info.rs`, `drivers/{mod,trsm,potrf,
potri}.rs`, and one file per entry (`cholesky.rs`, `solve_triangular.rs`,
`cho_factor.rs`, `cho_solve.rs`); `kernels/tri.rs`. Alternative:
CPU-mirroring names (`driver_impl/`, `linalg_impl/`).

➡️ Yes (the `matmul/` precedent; a real `driver_impl/` directory in
`rstsr-cuda` would suggest the symlinked CPU tree).

---

❓ **Q21** - **Tests**: CUDA-native under `tests/entry_develop/` with the
CPU devices as oracles through the `faer` feature (the shared
`blas_tests_impl` bodies are not symlink-able — they name `DeviceBLAS` and
read host `raw()`): the driver layout matrix (f-contig, f-padded,
c-contig, c-padded, non-contig, transposed × n ∈ {1,2,3,5,6}); in-place
buffer identity (pointer equality through the call) and the observable
memory contract (no extra allocation where the table says 0); zero size;
non-PD → NaN (→ `Err` under the flag); a batch with one failing slice;
off-order mutable write-back; column-major device; SciPy fingerprints at
256 (f64 + c64) with explicit tolerances.

➡️ Yes.

---

❓ **Q22** - **Gaps and numerics**: `eig`, `eigvals`, `schur`, the
matrix-function family and `lstsq` are **declared absent** on CUDA in
`lib.rs` ("no non-symmetric eigensolver / Schur / GELSD in cuSOLVER"),
with no host hop; f32/f64 run under the libraries' default math mode (no
TF32 unless asked), tolerance-tested against SciPy.

➡️ Yes.

---

## Deferred to round 2 (depend on answers above)

The poison kernel's exact contract and the flag's name/placement (Q12–13);
the `inv` composition for wave 2 (Q17–18); the `potri` entry shape (Q19);
the probe results P1–P7 and the wave-1 acceptance numbers; where the CUDA
recipe lives (`lapacke-translation` skill section or an ADR); the
commit/PR plan.

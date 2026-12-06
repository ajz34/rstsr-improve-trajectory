# Grill round 1 — `eigh` / `eigvalsh` on CUDA (the Hermitian eigenproblem, standard + generalized)

Agent-authored 2026-12-06. The facts each question rests on are inline,
so each is answerable without the fact sheets; the evidence (file:line) is
in [`FACTS-cpu-eigh-surface.md`](FACTS-cpu-eigh-surface.md),
[`FACTS-cuda-tier-state.md`](FACTS-cuda-tier-state.md),
[`FACTS-cudarc-cusolver-bindings.md`](FACTS-cudarc-cusolver-bindings.md).
Answer by editing `GRILL-R1-ANSWERS.md` (create it; "yes" accepts the
recommendation; a short note overrides).

## Fact base (verified 2026-12-06)

- **Bindings.** cudarc 0.19.10 (`ec1cac7`) binds, for f32/f64/c32/c64 and
  without cfg gates: `cusolverDn{S,D}syevd` / `{C,Z}heevd`, `{S,D}syevj` /
  `{C,Z}heevj`, `{S,D}sygvd` / `{C,Z}hegvd`, `{S,D}sygvj` / `{C,Z}hegvj`,
  each with `_bufferSize`; the `SyevjInfo` API (`CreateSyevjInfo`,
  `DestroySyevjInfo`, `XsyevjSet{Tolerance,MaxSweeps,SortEig}`); the enums
  `cusolverEigMode_t` (`NOVECTOR`/`VECTOR` = `jobz`) and
  `cusolverEigType_t` (1/2/3 = `itype`). The loaded runtime
  (`libcusolver.so.12.2.0.1`, CUDA 13.2) exports all of them
  (`dlsym`-verified). **No hand-written binding is needed for `eigh`.**
- **Not bound, or nonexistent.** Plain `syev`/`sygv` (the CPU's `"ev"` /
  `"gv"` drivers — cuSOLVER has no such legacy routine); `Xggev` is
  neither bound nor exported (no non-symmetric generalized eigensolver on
  this cuSOLVER); `Xgeev` is bound (the 64-bit `X` API, a different shape:
  `cusolverDnParams_t`, a device **and** a host workspace).
- **Library signatures** (D precision; `W` is in the real type for every
  dtype; `B` is destroyed; every `_bufferSize` takes `W`, the Jacobi forms
  also `params`):
  `syevd(handle, jobz, uplo, n, A: *mut T, lda, W: *mut T::Real, work: *mut T, lwork, info: *mut i32)`;
  `syevj(…, info, params: syevjInfo_t)`;
  `sygvd(handle, itype, jobz, uplo, n, A, lda, B: *mut T, ldb, W, work, lwork, info)`;
  `sygvj(…, info, params)`.
- **CPU surface** (`rstsr-linalg-traits/src/ref_impl_blas.rs:110-157`,
  `blas_impl/{eigh,eigvalsh}.rs`,
  `rstsr-blas-traits/src/lapack_eigh/{syev,syevd,sygv,sygvd}.rs`): the
  driver is a `&'static str` — `"ev" | "evd"` (default `"evd"`) and
  `"gv" | "gvd"` (default `"gvd"`); any other string is `InvalidValue` at
  run time (`_ => rstsr_invalid!(driver)`). `EighArgs_` carries
  `subset_by_index` / `subset_by_value`, which the CPU **accepts and
  discards**. `SYEVD_`: `overwritable_convert(a)` by `a`'s preference,
  `get_output_order` voting on `a`, `w = empty_f` (**uninitialized**); the
  driver's RowMajor branch transposes `a` into a column-major temporary,
  calls, transposes the eigenvectors back (two full copies). `SYGVD_`
  consumes `b` as scratch and does not return it. Generalized `eigh` is
  n-dim with broadcast (read-only `a`, `b`; fresh `w`, `v` stacks);
  generalized `eigvalsh` is 2-D only.
- **CUDA tier** (`crates-device/rstsr-cuda`): `InfoSlot::report`
  NaN-fills **one 2-D view of dtype `T`** per call;
  `CudaBlasFloat: ComplexFloat` names `T::Real`; the device is
  dtype-agnostic (`impl<T: Copy> DeviceAPI<T> for DeviceCuda`), but
  `T::Real` projections must be spelled on the impls (the
  `reduce_ops.rs:71-75` precedent); `DeviceCuda`'s default order is
  RowMajor; the `potrf` twin serves a row-major slice by `uplo.flip()` on
  the column-major view of the same bytes.
- **Shared conformance body**:
  `blas_tests_impl/linalg_func/func_{f64,c64}/{eigh,eigvalsh}.rs` and
  `func_c64/generalized_eigh.rs` exist; no device hook is needed;
  the fingerprints are absolute (`fingerprint(&w)`, `fingerprint(&v.abs())`
  at 1024²). No eigh body tests a driver string, a zero size or a
  non-contiguous input.

---

## A. Scope

❓ **Q1** - **Scope: the Hermitian family only.** This wave = `eigh` +
`eigvalsh`, standard and generalized (`syevd`/`syevj`/`sygvd`/`sygvj`), on
branch `261203/cuda-linalg-w1`, trajectory directory `2026-12-06-cuda-eigh/`.
The non-symmetric `eig`/`eigvals` is **a separate wave with its own grill**,
because (a) it goes through the 64-bit `Xgeev` — a different API shape
(`cusolverDnParams_t`, a device **and a host** workspace, `cudaDataType`
per operand); (b) the CPU `ref_impl_eig_nd_f` is full of host reads
(`alpha.raw()[k]`, host spectrum writes, `BlasDriverBaseAPI` bounds) and
cannot be twinned as written; (c) its generalized form (`ggev`) has no GPU
routine at all (`Xggev` is neither bound nor exported by cuSOLVER 12.2).

➡️ Yes — the eigh family now; `eig`/`eigvals` later, with its own grill.

---

## B. The driver surface

❓ **Q2** - **Driver strings on CUDA, and how the Jacobi driver is
introduced.** (a) `"evd"`/`"gvd"` → `syevd`/`sygvd`. (b) `"ev"`/`"gv"` are
**refused** on CUDA: they fall into the CPU's own `_ => rstsr_invalid!(driver)`
arm (the `InvalidValue` the CPU already gives `"evr"`), not silently aliased
to `evd`/`gvd`; the defaults (`"evd"`/`"gvd"`) work unchanged. (c) **The
Jacobi drivers** enter as two new driver strings `"evj"`/`"gvj"` (LAPACK's
last-letter convention; cuSOLVER's `syevj`/`sygvj`), as **device-only
arms** of the CUDA `ref_impl_eigh_simple_f`
(`"evj" => SYEVJ …, "gvj" => SYGVJ …`) and two CUDA-only builder twins
`linalg/lapack_eigh/{syevj,sygvj}.rs` (twins of `syevd.rs`/`sygvd.rs` plus
the `params` argument). The CPU keeps refusing `"evj"`/`"gvj"` as unknown
strings. The twin rule gains one clause: *a driver the device's library
has and the CPU lacks is an extra match arm plus a builder file at the CPU
crate's path, declared in `linalg/doc.md` as device-only.* Rejected
alternatives: a CUDA runtime flag selecting Jacobi (a second, hidden
dispatch next to the per-call driver argument — against "no invented
argument types"); a CPU builder for `"evj"` (LAPACK has no such routine).

➡️ Yes.

---

❓ **Q3** - **Jacobi parameters: none exposed.** cuSOLVER's `syevj`/`sygvj`
take a `syevjInfo_t` (tolerance, max sweeps, sort). We expose no knob
(`EighArgs_` has none; the CPU has no counterpart) and use the library
defaults. Mechanism by probe: if `params = NULL` is accepted (P4), pass
null — no new code; otherwise an RAII `SyevjInfo` guard in
`cusolver_wrap` (`new()` → `CreateSyevjInfo`, `Drop` →
`DestroySyevjInfo`), created per call at defaults (a host call; the
setters stay unused). The Jacobi workspace query takes the same `params`.

➡️ Yes.

---

## C. Layout and memory

❓ **Q4** - **Row-major slices: the `potrf` view trick plus one in-place
conjugate-transpose of `V`.** For a row-major buffer (the CUDA default
order) the library reads the same bytes as the column-major matrix `Ā`
(complex) resp. `A` (real). With `uplo.flip()` it reads the caller's valid
triangle, and the eigenvalues are identical. But it writes the
eigenvectors of `Ā` (= `v̄`) column-major into the buffer, whose row-major
reading is `Vᴴ` (complex) resp. `Vᵀ` (real) — not `V`. So the CUDA builder
does: `overwritable_convert(a)` by preference (the CPU line); **c-prefer**
→ call with `uplo.flip()` (as `potrf`), then — **only when
`jobz = 'V'` — one in-place square conjugate-transpose kernel on the
buffer** (a small new kernel: swap `(i, j) ↔ (j, i)` with conjugation;
identity conjugation for real) → `V` row-major in the same buffer,
0 allocations; **f-prefer** → the call as is, no flip, no transpose.
`eigvalsh` (`jobz = 'N'`) is therefore zero-copy in both orders; `eigh`
costs one in-place pass in the row-major order. The alternative — the CPU
driver's literal route (`overwritable_convert_with_order(a, ColMajor)` →
a column-major pack, the call, the transposing write-back through
`clone_to_mut`) — costs 1 allocation + 2 transposing kernels for `eigh`
and a useless in-pack for `eigvalsh`; rejected under the memory
discipline (zero-copy → flag flips → one pack). The accounting table
(`linalg/doc.md`, skill §4) gains the eigh rows. The claim is verified on
hardware first (P6).

➡️ Yes.

---

❓ **Q5** - **The info contract covers every output.** Today
`InfoSlot::report` poisons one 2-D `T` view. `eigh` has `w` (1-D,
`T::Real`, allocated **uninitialized** on the CPU and on CUDA) and `v`; a
failed slice must leave NaN in both. Extension: `report` takes a view of
**any rank** (`D: DimAPI`; a 1-D view is one row) and the builder calls it
**once per output** (`info.report(&device, v.view())?;
info.report(&device, w.view())?;`) — two launches for `eigh`; the
kernel's existing first-failure-wins guard keeps the repeated reports
correct. Generalized form: the caller's `a`/`b` are never touched (fresh
per-slice copies), `b`'s copy is destroyed by the library and needs no
poison. Under `linalg_check_info` the raise precedes any read, as today.
A fused multi-tensor kernel (one launch for all outputs) is deferred until
a measurement shows the second launch on the stack path (P12-style host
cost).

➡️ Yes.

---

❓ **Q6** - **`subset_by_index` / `subset_by_value`: twin the CPU (accept
and discard).** cuSOLVER has `syevdx`/`heevdx` (bound) that could serve a
subset selection, but the CPU discards both fields silently and the twin
rule forbids a CUDA-only semantics. We keep the CPU behaviour and flag the
CPU's silent drop to you as a **separate issue** — it is a latent API bug:
a caller asking for a subset gets everything, without an error.

➡️ Yes — twin; the CPU drop is a separate ticket.

---

## D. Tests, probes, bench

❓ **Q7** - **Tests: the shared body as is, plus the CUDA contracts.**
(a) Symlink the shared `eigh.rs`/`eigvalsh.rs` (f64, c64) and
`generalized_eigh.rs` (c64) into `tests/linalg_func/`; **every fingerprint
stays the CPU's** (`fingerprint(&w)`, `fingerprint(&v.abs())` at 1024²).
If cuSOLVER's values miss the 1e-8 tolerance, that is **reported to you
before any tolerance or golden value is touched** (a clustered-spectrum
difference would show at P3 first). (b) CUDA-specific contracts in
`entry_develop/test_linalg_{builders,entries}.rs`: the layout cells
(f-contig, f-prefer `ld > n`, c-contig, c-prefer `ld > n`, fully
non-contiguous — values equal to the f-contig run), zero size (0×0 and an
empty batch never reach the library), the info contract on a non-PD `b`
(NaN in **both** `w` and `v`, both components for c64, the flag's
`InvalidValue` naming the slice, the first failed slice of a stack by
index), the ownership witness (`w` = 1 allocation; `v` 0 consumed / 1
read-only), the Jacobi drivers (`"evj"`, `"gvj"`) against
`"evd"`/`"gvd"` (residual `A V = V diag(w)`, orthogonality), and the
`"ev"`/`"gv"` refusal as `InvalidValue`.

➡️ Yes.

---

❓ **Q8** - **Probes first, bench after — both bounded.** Before any
implementation (skill §8 step 1): one probe crate in the task directory,
direct cudarc, bounded sizes (n ≤ 4096, few samples, a hard cap on wall
time). **P1** link + run `syevd`/`syevj`/`sygvd`/`sygvj` for the four
dtypes against NumPy; the workspace query — a pure host call? what does
its size depend on (`jobz`, `uplo`, `n`, dtype, `params`)? **P2** failure
behaviour: what a failed call leaves in `A`/`W`/`B` (the poison kernel's
necessity); which `info` a non-PD `b` yields. **P3** conventions and
accuracy: ascending order, unit 2-norm columns, the residual
`‖A V − V diag(w)‖` of `syevd` vs `syevj` vs NumPy at n = 1024, and the
shared-body fingerprints recomputed on the manifest matrices. **P4**
`syevj`/`sygvj` with `params = NULL` (Q3). **P5** `syevd` vs `syevj` time
at n = 16/64/256/1024/4096 (f32/f64; c64 at 1024) against
`cupy.linalg.eigh` and `torch.linalg.eigh` — the Jacobi driver's size
niche. **P6** the Q4 claim on hardware (the row-major buffer holds
`Vᵀ`/`Vᴴ` after the call; the conjugate-transpose restores `V`). **P7**
that `sygvd` destroys `B` and that `jobz = 'N'` destroys `A`. After the
implementation, the phase-7-style criterion bench (entries vs
PyTorch/CuPy/CPU OpenBLAS; n = 256/1024/4096; stacks 16×16 and 64×64 ×
1000), recorded in the README.

➡️ Yes.

---

## E. Docs and bookkeeping

❓ **Q9** - **Docs and bookkeeping.** (a) Fold this wave's clauses into the
**still-unlanded** skill `cuda-linalg-translation` and ADR-0013 drafts in
`2026-12-03-cuda-linalg/` — the `T::Real` projection rule, the
device-only-driver clause of Q2, the multi-output info contract of Q5,
the eigh rows of the accounting table (the general-class gap notice stays
for `getrf`/`geqrf`/`gesvd`) — so that they land once, on your go. (b) In
rstsr: `linalg/doc.md` rows, the `lib.rs` gap list (drop `eigh`), no
decision numbers in code. (c) Trajectory: this directory carries README,
DECISIONS, PLAN, PROBES, patches and the grill files; rstsr work stays on
`261203/cuda-linalg-w1`; commits in rstsr only on your word, as before.

➡️ Yes.

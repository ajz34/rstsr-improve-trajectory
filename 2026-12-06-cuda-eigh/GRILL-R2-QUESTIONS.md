# Grill round 2 — `eigh` on CUDA: the row-major route and the CPU subset bug

Agent-authored 2026-12-06. The owner's round-1 answers arrived on screen
and are transcribed here verbatim (agent-authored background, per the
convention):

> Q1: Yes. Only eigh, not eig.
> Q4: Approximately yes. Strictly follow how CPU do at now. See also
> potrf, that should also followed CPU closely, and if not, you can tell
> me on this grilling session.
> Q6: If I read correctly, CPU probably have bug on that. You can help me
> also see what CPU need to do, we can fix CPU bug in this branch.
> Others follow your suggestion.

**Settled by round 1** (to be written into `DECISIONS.md` when the grill
closes): scope = `eigh` + `eigvalsh`, standard and generalized, `eig`
deferred to its own wave; `"evd"`/`"gvd"` served, `"ev"`/`"gv"` refused,
`"evj"`/`"gvj"` as device-only arms + builder twins; no Jacobi knobs
(NULL if accepted, else an RAII guard — by probe P4); the info contract
reports every output, any rank; tests = the shared body as is + the CUDA
contracts; probes P1–P7 (running, [`PROBES.md`](PROBES.md) when done),
then the bench; docs folded into the unlanded skill/ADR drafts. **Open
now**: Q10 (the row-major route, with the `potrf` audit) and Q11 (the CPU
subset fix). Probe-dependent branches — the fingerprint policy if P3
fails, the NULL/guard choice by P4 — wait for `PROBES.md`.

## The `potrf` audit (requested in the Q4 answer)

**Result: the committed CUDA `potrf` twin follows the CPU closely — a
line-for-line twin; no deviation to report.**

- CPU `POTRF_::internal_run`
  (`rstsr-blas-traits/src/lapack_solve/potrf.rs:34-68`):
  `overwritable_convert(a)` by preference → `get_output_order` → the
  square check → `n == 0` → `uplo_call = match layout_order { ColMajor =>
  uplo, RowMajor => uplo.flip() }` (**lines 55-59, the CPU builder's own
  line**) → `testify_ld(layout_order, "A")` → `B::driver_potrf(ColMajor,
  uplo_call, n, ptr_a, lda)` (always ColMajor) → `map_lapack_info` →
  `a.clone_to_mut()`.
- CUDA `POTRF_::internal_run`
  (`crates-device/rstsr-cuda/src/linalg/lapack_solve/potrf.rs:147-208`):
  the same lines in the same order (`overwritable_convert(a)`,
  `get_output_order`, the square check, `n == 0`, the same `uplo_call`
  match, the same `testify_ld(layout_order, "A")`), then what the library
  call needs — the handle, the workspace query, the workspace buffer, the
  info slot, `T::potrf(handle, uplo_call, n, ptr_a, lda, ..)`,
  `info.report(&device, a.view())` — and `a.clone_to_mut()`.
- So the `uplo.flip()` of a row-major buffer is the CPU's own design for a
  one-triangle result (ADR-0010: "a c-prefer buffer is factored through
  its transposed view"), not a CUDA invention.

## Why `syevd` is different from `potrf` on the CPU (the fact Q10 turns on)

- CPU `SYEVD_::internal_run`
  (`rstsr-blas-traits/src/lapack_eigh/syevd.rs:40-70`):
  `overwritable_convert(a)` (line 48, by preference, **no order**) →
  `order = get_output_order(..)` (49) → the square check, `n == 0` →
  `testify_ld(order, "A")` (60) → `w = empty_f(([n].c(), &device))` (61,
  uninitialized) → `B::driver_syevd(order, jobz, uplo, n, ptr_a, lda,
  ptr_w)` (66; `uplo` is **not** flipped) → `map_lapack_info`.
- CPU driver `fn_work`, RowMajor branch
  (`rstsr-blas-traits/driver_impl/lapack/eigh/syevd.rs:39-85`): allocate
  `a_t` (n × n) → transpose `a` into `a_t` (line 60, **regardless of
  `jobz`**) → LAPACK on `a_t` → `if *info != 0 { return }` (77) → transpose
  `a_t` back into `a` (line 81, **regardless of `jobz`**). So on the CPU a
  row-major slice costs 1 allocation + 2 full transposes for `eigh` **and**
  for `eigvalsh`, where `potrf` costs nothing. The CPU builder delegates
  the row-major case to its driver; the CUDA tier has no driver tier, so
  "the driver line and what it needs" has to carry it.

---

❓ **Q10** - **The row-major route of the `SYEVD_`/`SYEVJ_`/`SYGVD_`/`SYGVJ_`
twins — two ways to follow the CPU.**

(A) *The CPU driver, literally — the pack.* In the twin,
`overwritable_convert(a)` becomes `overwritable_convert_with_order(a,
ColMajor)` (one changed line): a c-prefer input gets a column-major work
buffer (`ToBeCloned`/`Owned`), the library is called on it with the user's
`uplo` and no flip, and the existing final `a.clone_to_mut()` performs the
CPU's out-transpose for `eigh` (for `eigvalsh` the reference impl drops `v`
without write-back, as on the CPU). No new kernel. Cost per row-major
slice: 1 allocation (n²) + 2 transposing kernels for `eigh`, 1 allocation
+ 1 transposing kernel for `eigvalsh` — on the stack path one allocation
and one or two launches on top of the 16–22 µs of host per slice (P12).

(B) *The CPU builder, line for line* (the round-1 recommendation). Every
line up to the driver call stays the CPU's (`overwritable_convert(a)`,
`get_output_order`, `testify_ld(order)`, `empty_f`); the driver line
becomes the library call "and what it needs": the `potrf` `uplo_call` flip,
and — **only when `order == RowMajor && jobz == 'V'`** — one in-place
conjugate-transpose kernel on the buffer after the call (a new small
kernel in `kernels/`: for `i < k` swap `a[i][k] ↔ conj(a[k][i])`,
conjugate the diagonal, stride-aware for `ld > n`; identity conjugation
for real). Cost per row-major slice: 0 allocations, 1 launch for `eigh`,
nothing for `eigvalsh`. It is a **recorded deviation** from the CPU
driver's internals, entered in the twin rule's substitution table and in
the accounting table (the `potrf` row's "through the transposed view",
extended to the full-matrix output); P6 verifies the claim on hardware
before any code.

Both give the same values and the same ownership. (B) is the memory
discipline's order (zero-copy → flag flips → one pack) and the closer twin
at the builder level; (A) is the closer twin of the driver's internals and
needs no new kernel.

➡️ (B) — with the deviation recorded in the skill/ADR drafts and the
accounting table; fall back to (A) if P6 does not confirm the
`Vᵀ`/`Vᴴ` reading.

---

## Q6 follow-up — what the CPU should do with `subset_by_index` / `subset_by_value`

Facts (SciPy 1.18.1 `scipy/linalg/_decomp.py:317-328, 495-522`; LAPACK
`~/Git-Others/lapack/SRC/dsyevr.f`; cudarc 0.19.10 `sys/mod.rs:2781`):

- **SciPy**: `subset_by_index = [lo, hi]` is **0-indexed and inclusive**
  (`0 <= lo <= hi < n`, else `ValueError`), passed as `range='I',
  il=lo+1, iu=hi+1`; `subset_by_value = [lo, hi]` is the **half-open
  `(lo, hi]`** (`-inf <= lo < hi <= inf`), `range='V'`; both only with the
  `evr`/`evx` (standard) resp. `gvx` (generalized) drivers — `ev`, `evd`,
  `gv`, `gvd` raise `'"evd" cannot compute subsets of eigenvalues'`. The
  result has `m` eigenvalues and `m` eigenvector columns (`m = hi − lo + 1`
  for the index form; `m` is data-dependent for the value form).
- **LAPACK**: `?SYEVR` / `?HEEVR` (RRR; `jobz`, `range='A'|'V'|'I'`,
  `vl/vu`, `il/iu` 1-based, `abstol`; outputs `m`, `w[0..m]`, `z[:, 0..m]`,
  `isuppz`; workspace `lwork` + `liwork` (+ `lrwork` complex) by query).
  rstsr has **no** `SYEVR` builder; `rstsr-aocl-ffi` and `rstsr-mkl-ffi`
  bind `dsyevr`/`zheevr` (the other FFI crates not checked). The
  `lapacke-translation` skill's workspace table has no `syevr` row — a gap
  notice by its own rule.
- **cuSOLVER**: `syevdx`/`heevdx` (bound) take `range`, `vl/vu`, `il/iu`
  and a **host** `meig: *mut c_int` output — a host-memory write inside an
  enqueued call, a sync hazard for the no-sync contract (a probe of its
  own).
- **rstsr today**: `EighArgs_` accepts both fields and
  `ref_impl_eigh_simple_f` discards them (`rstsr-linalg-traits/src/
  ref_impl_blas.rs:117`) on every BLAS device; only the 2-D `EighArgs`
  form exposes them (the n-dim tuple overloads have no subset argument);
  nobody in the workspace sets them.

❓ **Q11** - **The CPU fix in this branch: stop the silent drop now;
implement subsets as a separate campaign.**

(F1) *Now, in this branch*, one small commit on the CPU side:
`ref_impl_eigh_simple_f` refuses a set subset with `UnImplemented`
("eigh: `subset_by_index`/`subset_by_value` are not implemented") before
touching the builders — shared code, so every BLAS device stops returning
a full spectrum under a subset request, and the CUDA twin carries the same
line; a regression test in the OpenBLAS linalg body (`eigh` with
`.subset_by_index(Some((0, 1)))` → `UnImplemented`); the `EighArgs_`
docstring says so.

(F3) *Later, its own grill*: `?SYEVR`/`?HEEVR` translated on the CPU (a
new builder, five vendors, the `lapacke` variant, the SciPy semantics
above, `m`-shaped outputs for the 2-D form only) and `syevdx` on CUDA
(its `meig` host write probed first).

(F2) *Rejected*: deleting the two fields — a breaking change to a public
builder for a doc-level bug.

(F4) *Rejected for now*: implementing `subset_by_index` inside this wave —
it doubles the wave for a feature with no caller in the workspace.

➡️ (F1) now, as its own commit (CPU side, this branch, on your word);
(F3) later.

---

## Probe status

P1–P7 are running in the background (the `eigh-probes` agent; sources will
be under `probes/`, results in [`PROBES.md`](PROBES.md)). The decisions
that wait on them: the fingerprint policy if P3 misses the shared body's
golden values; NULL vs the RAII `SyevjInfo` guard (P4); (B) vs (A) of Q10
(P6). They come back in round 3.

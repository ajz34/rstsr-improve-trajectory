# Plan — `eigh` / `eigvalsh` on CUDA

Agent-authored 2026-12-06 after the grill closed (D1–D11 in
[`DECISIONS.md`](DECISIONS.md), probes in [`PROBES.md`](PROBES.md)).
Status: **awaiting gate G0 (the owner's approval of this plan); nothing
implemented.** rstsr branch `261203/cuda-linalg-w1` @ `c513d2eb` (the
wave-1 CUDA linalg tier + the D7 CPU fix), tree clean, nothing pushed.

## 0. What this wave delivers

`rt::linalg::eigh` and `rt::linalg::eigvalsh` on `DeviceCuda` — standard
and generalized, every overload of the CPU surface (views, `TensorMut`,
`Tensor`, the `(a, b)` forms with `itype` 1/2/3, the `EighArgs` form), for
f32/f64/c32/c64, in both device orders — as line-for-line twins of the CPU
`eigh`/`eigvalsh` code over cuSOLVER `syevd`/`sygvd`. Drivers: `"evd"`
(default) and `"gvd"` (default); `"ev"`, `"gv"` and everything else
refused by the CPU's own unknown-string arm. No Jacobi driver (D3
reversed). Failure policy: the tier's contract (NaN poison of every
output by default, `poisoned()`, the `linalg_check_info` opt-in raise).

The owner's test rule (round 4, Q14 item 7): **the shared fingerprint
tests run on CUDA** — by symlinking the shared body; if a symlinked file
cannot run on the device, a subset of its fingerprint cells is carried by
a CUDA-side file with **the BLAS devices' golden values** (parity, never
a CUDA-only oracle).

## 1. Inputs

- Decisions D1–D11 ([`DECISIONS.md`](DECISIONS.md)); the probe verdicts
  P1–P7 ([`PROBES.md`](PROBES.md)); the three fact sheets
  ([`FACTS-cpu-eigh-surface.md`](FACTS-cpu-eigh-surface.md),
  [`FACTS-cuda-tier-state.md`](FACTS-cuda-tier-state.md),
  [`FACTS-cudarc-cusolver-bindings.md`](FACTS-cudarc-cusolver-bindings.md)).
- The skill draft `2026-12-03-cuda-linalg/skill-draft/cuda-linalg-translation/SKILL.md`
  (the twin rule, the substitution table, the accounting table, the
  "probe first" rule) and the ADR draft
  `2026-12-03-cuda-linalg/adr-draft/adr-0013-cuda-linalg-tier.md`.
- CPU sources to twin: `rstsr-blas-traits/src/lapack_eigh/{syevd,sygvd}.rs`
  (builders), `rstsr-linalg-traits/src/ref_impl_blas.rs:110-163`
  (`ref_impl_eigh_simple_f`, with the D7 refusal),
  `rstsr-linalg-traits/src/blas_impl/{eigh,eigvalsh}.rs` (entries).
- CUDA precedent: `crates-device/rstsr-cuda/src/linalg/lapack_solve/potrf.rs`
  (the twin shape, the scalar trait, the `duplicate_item` table, the
  workspace/info flow), `linalg/info.rs`, `linalg/poison.rs`,
  `kernels/poison.rs`, `linalg/func_impl/cholesky.rs`,
  `linalg/ref_impl_blas.rs`.
- Bindings (cudarc 0.19.10, all ungated): `cusolverDn{S,D}syevd` /
  `{C,Z}heevd`, `{S,D}sygvd` / `{C,Z}hegvd`, each + `_bufferSize`;
  `cusolverEigMode_t`, `cusolverEigType_t`; flags as `cublasFillMode_t`.

## 2. Phases at a glance

| phase | what | gate |
|---|---|---|
| 0 | probes P1–P7 | **done** (G1 passed 2026-12-06) |
| 1a | the conjugate-transpose kernel; the per-output info contract | unit tests green |
| 1b | `cusolver_wrap` flag conversions; the `SYEVD_`/`SYGVD_` builder twins | builder contracts green (G2) |
| 2 | `ref_impl_eigh_simple_f` twin; the `eigh`/`eigvalsh` entry twins | entry contracts green (G3) |
| 3 | the shared body on CUDA (symlinks); the fallback rule of §0 | `entry_linalg_cuda` green (G4) |
| 4 | docs in rstsr; the skill/ADR drafts amended | docs build clean (G5) |
| 5 | bench (`bench/` here) | **done 2026-12-07** (numbers in README) |
| 6 | review rounds; commits on the owner's word | DoD (§9) — checklist status below |

## 3. Phase 1a — the kernel and the info contract (`rstsr-cuda/src/`)

**`kernels/transpose.rs` (new)** — one kernel,
`rstsr_linalg_conj_transpose_inplace`: for `i < j` swap
`a[i][j] ↔ conj(a[j][i])` (both elements conjugated), conjugate the
diagonal; real dtypes conjugate by identity (the `@T@` substitution of the
existing kernels, `rstsr_complex.cuh` for c32/c64); stride-aware
(`(stride_row, stride_col)`, so an `ld > n` buffer is served in place);
one thread per `(i, j)`, `i < j`, plus the diagonal. Launcher
`transpose_conj_in_place(device, a: TensorView<'_, T, DeviceCuda, Ix2>)`
in the same file (as `kernels::poison::poison_and_mark`). Unit test in
`tests/entry_develop/test_kernels.rs`: a random `n × n` (n ∈ {1, 2, 3, 17})
for the four dtypes, `ld = n` and `ld = n + 3`, compared with a host
conjugate-transpose (`to 1e-15` f64/c64, `1e-6` f32/c32), red without the
kernel (it does not exist yet).

**`linalg/info.rs`** — `InfoSlot::report` becomes rank-generic:
`report<T: CudaDType, D: DimAPI>(&self, device, a: TensorView<'_, T,
DeviceCuda, D>)`. A contiguous view of any rank is one row (`rows = 1`,
`cols = len`, strides `(0, 1)`); a 2-D view keeps its strides as today
(`poison_and_mark` takes `(rows, cols, stride_row, stride_col)` — the
`v` buffer with `ld > n`); a non-contiguous view of another rank is an
internal error (it cannot occur: `w` is fresh, `v` is the builder's
buffer). The existing `potrf` call site (`report(&device, a.view())`,
`Ix2`) is unchanged. Behaviour under the flag and the first-failure-wins
guard are unchanged. Doc line in `linalg/doc.md` ("Info and poison": one
report per output).

Why the kernel is needed (D5): a row-major buffer served through the
`potrf` `uplo.flip()` makes the library write the eigenvectors of `Ā`
column-major, which the buffer reads as `Vᵀ` (real) / `Vᴴ` (complex) —
P6 confirmed it in four dtypes and that the conjugate-transpose restores
`V` to 1.2e-15.

## 4. Phase 1b — the builders

**`cusolver_wrap/flags.rs`** — two more free conversions beside `uplo`:
`jobz(c: char) -> Result<cusolverEigMode_t>` (`'N'` → `NOVECTOR`, `'V'` →
`VECTOR`, anything else `InvalidValue` — the builder's `jobz: char` is the
CPU field) and `itype(i: i32) -> Result<cusolverEigType_t>` (1/2/3, else
`InvalidValue`; the entry already validates 1..=3). `cusolver_wrap/doc.md`
lists them.

**`linalg/lapack_eigh/mod.rs`, `syevd.rs`, `sygvd.rs` (new)** — twins of
the CPU files at the CPU crate's path, in the `potrf` shape:

- `CusolverSyevdScalar: CudaBlasFloat + CusolverScalar` with
  `syevd_buffer_size(handle, jobz, uplo, n, a: *const Self, lda, w: *const Self::Real, lwork: &mut usize)`
  and `syevd(handle, jobz, uplo, n, a: *mut Self, lda, w: *mut Self::Real, work: *mut Self::Atom, lwork, info: *mut i32)`;
  one `#[duplicate_item]` table of **four rows naming the full routine**
  (`cusolverDnSsyevd`, `Dsyevd`, `Cheevd`, `Zheevd` + `_bufferSize`) —
  the complex stem is `he`, there is no `Csyevd`. `CusolverSygvdScalar`
  likewise (`sygvd`, `sygvd_buffer_size`, with `itype` first after the
  handle and `b: *mut Self, ldb`). `usize` in the Rust signatures,
  `i32::try_from(..)?` at the FFI boundary (refused, never clamped), as
  `potrf`.
- `SYEVD_<'a, T>` (fields `a`, `jobz: char = 'V'`, `uplo: Option<FlagUpLo>`)
  and `SYGVD_<'a, 'b, T>` (`a`, `b`, `itype: i32 = 1`, `jobz`, `uplo`),
  `#[derive(Builder)]`, `#[allow(non_camel_case_types)]`, the aliases
  `SYEVD`/`SSYEVD`/… as the CPU's. `run()` = `internal_run()`.
- `SYEVD_::internal_run` — the CPU's lines in the CPU's order:
  `uplo` default by device order → `overwritable_convert(a)` → `order =
  get_output_order(..)` → square assert → `n == 0` shortcut (`w =
  zeros_f([0])`, `Ok((w, a.clone_to_mut()))`) → `lda =
  testify_ld(order, "A")` → `w = empty_f(([n].c(), &device))` → the
  pointers. Then the driver line and what it needs: `uplo_call = match
  order { ColMajor => uplo, RowMajor => uplo.flip() }`; the handle
  (`device.stream().cusolver()`); `w` exists before the query (P1: the
  query takes `W`, accepts null, 17–57 ns); the workspace query → the
  `CudaBuffer::<T>` workspace (`lwork.max(1)`); `InfoSlot::new_f(.., "Lapack
  SYEVD")`; the call; **if `order == RowMajor && jobz == 'V'`,
  `transpose_conj_in_place(&device, a.view())?`** (the recorded deviation:
  the CPU driver packs instead — `driver_impl/lapack/eigh/syevd.rs:60,81`);
  `info.report(&device, a.view())?` and `info.report(&device, w.view())?`
  (two launches; transposing a failed buffer is harmless — the NaN fill
  follows, and under the flag the raise precedes any read);
  `Ok((w, a.clone_to_mut()))`.
- `SYGVD_::internal_run` — the CPU's lines: `same_device(a, b)`; the uplo
  default; `order` voting on `a` only; `overwritable_convert_with_order(a,
  order)` and `(b, order)` (both consumed as scratch; `b` is never written
  back — dropped as on the CPU); the square asserts; `n == 0`; `testify_ld`
  for `A` and `B`; `w = empty_f`. Then: `uplo_call` flip; the handle; the
  query with `itype`; the workspace (P1: `sygvd` has a 2²¹-element floor —
  32 MiB for c64 at any small n; allocated per call as the tier's policy);
  the info slot `"Lapack SYGVD"`; the call; the conjugate-transpose of `a`
  for `RowMajor && 'V'`; `report` on `a` and `w` (never on `b`); `Ok((w,
  a.clone_to_mut()))`.

**`T::Real` bounds** (the owner's first-round remark): `T::Real` is named
by `CudaBlasFloat: ComplexFloat`; the entry/builder impls spell the
projections — `DeviceRawAPI<T::Real, Raw = CudaBuffer<T::Real>>`,
`DeviceRawAPI<MaybeUninit<T::Real>, ..>`, `DeviceCreationAnyAPI<T::Real>`,
`DeviceCreationNumAPI<T::Real>`, `T::Real: CudaDType` (the `nan_words` of
the poison kernel) — on the impls, not on the scalar traits (the
`reduce_axes_impl` precedent, `reduce_ops.rs:71-75`). **Gap notice:** if
the compiler forces a supertrait change on `CudaBlasFloat` for this, stop
and report — no silent reshaping of the scalar traits.

**Tests** (`tests/entry_develop/test_linalg_builders.rs`, the
"validated by construction" model): `syevd/sygvd` on `spd`/random
symmetric inputs for the four dtypes × both orders × `Lower`/`Upper` ×
`'N'`/`'V'`: residual `A V = V diag(w)` (and `A V = B V diag(w)`,
`Vᴴ B V = I` for itype 1/2, `V Vᴴ = B` for itype 3 — P1's normalization
facts), orthogonality, `w` ascending; the layout cells (f-contig, f-prefer
`ld > n`, c-contig, c-prefer `ld > n`, fully non-contiguous input →
values equal to the f-contig run); zero size (0×0 → `w` shape `[0]`, no
library call — asserted through the `alloc_trace` witness or the
`InfoSlot` count); mutable inputs written through (`builders_write_back_
mutable_inputs` extended); the info contract on a non-PD `b` (`indefinite_
f64`, a singular `b`): default → NaN in **both** `w` and `a`, `poisoned()`
= `("Lapack SYGVD", 0)`, `info > 0`; the flag → `InvalidValue`, slot clean;
the ownership witness (`builders_own_what_the_cpu_result_owns`: `w` = 1
allocation for a consumed input, `a`'s copy + 1 for a read-only one; the
workspace and the info slot are transient). `InfoSlot::report` on a 1-D
view gets a direct unit test (NaN in every element of a `w`-like buffer).

## 5. Phase 2 — the reference impl and the entries

**`linalg/ref_impl_blas.rs`** — `ref_impl_eigh_simple_f<'a, T>(eigh_args:
EighArgs_<'a, '_, DeviceCuda, T>) -> Result<(Tensor<T::Real, DeviceCuda,
Ix1>, Option<TensorMutable<'a, T, DeviceCuda, Ix2>>)> where T:
CudaBlasFloat + CusolverSyevdScalar + CusolverSygvdScalar`: the CPU's
lines — the D7 refusal (`rstsr_assert!(subset_by_index.is_none() &&
subset_by_value.is_none(), UnImplemented, ..)`), `jobz`, the driver match
(`"gvd" => SYGVD`, `"evd" => SYEVD`, `_ => rstsr_invalid!(driver)?` —
`"gv"`/`"ev"` fall into the refusal arm, D2), `task()` called directly
(no `with_blas_num_threads`), the `eigvals_only` split with
`v.clone_to_mut()`.

**Landing note (2026-12-07).** The single function became three: the CUDA
drivers are bound per routine, so `ref_impl_eigh_simple_f` (the `syevd`
scalar; a `b` is refused), `ref_impl_eigh_generalized_f` (the `sygvd` scalar;
a missing `b` is refused) and the `ref_impl_eigh_f` dispatcher on `b` — the
entry paths below are unchanged. The 2-D assert of generalized `eigvalsh`
left the CPU template in R6 (`e9c22d20`), so its absence is parity, not a
gap. The `f32`/`c32` entry cells are
`eigh_entries_serve_f32_and_c32` and
`failed_c32_pencil_is_nan_in_both_components`; the generalized D7 refusal is
exercised through `EighArgs` with a `b`.

**`linalg/func_impl/eigh.rs`, `eigvalsh.rs` (new)** — twins of
`rstsr-linalg-traits/src/blas_impl/{eigh,eigvalsh}.rs`: every impl
(`(Tr, FlagUpLo)`, `Tr`, the `TensorMut`/`Tensor` in-place forms, the
generalized `(TrA, TrB, FlagUpLo, i32)` / `(TrA, TrB, FlagUpLo)` /
`(TrA, TrB)` forms with `broadcast_shapes_f` and fresh `w`/`v` stacks, the
`EighArgs`/`EighArgs_` forms with their `eigvals_only` asserts and the 2-D
assert of generalized `eigvalsh`), `R: DataAPI<Data = CudaBuffer<T>>`, no
driver bound, the scalar bound on the reference impl. The `w` stack:
`zeros_f((stack_shape(..), &device))` typed `Tensor<T::Real, DeviceCuda,
IxD>` (the CPU's line; works because `DeviceCuda` is dtype-agnostic). The
per-slice `with_slice_index(i, ..)` wrapper as `cholesky` does, so the
first failed slice is reported by index. Both entries keep the CPU's
`itype`/2-D asymmetries untouched (flagged, §8).

**Tests** (`test_linalg_entries.rs`): `eigh`/`eigvalsh` through the stack
entries — first failed slice by index (`eigenvalues.shape()`, the residual
per slot, the in-place `eigh(a.view_mut())` overwriting `a` with `V`),
`linalg_check_info` raising through the entries naming the slice, f32/c32
served and failed slices NaN in both components, the generalized form with
a broadcast `b` (batch `(1)`), the ownership witness (`entries_own_what_
the_cpu_result_owns`: 1 for `w`, +0 consumed / +1 read-only for `v`),
`"ev"`/`"gv"` → `InvalidValue` (the `_` arm), a set subset → `UnImplemented`
(the D7 line, twinned).

## 6. Phase 3 — the shared body on CUDA

Wire `tests/linalg_func/func_f64/{eigh,eigvalsh}.rs` and
`func_c64/{eigh,eigvalsh,generalized_eigh}.rs` as per-file symlinks to
`rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_*/` (the existing
mechanism), add the `mod` lines to the two real `mod.rs` files, and run
`entry_linalg_cuda`. Expected: **every cell green unchanged** — P3
verified the 16 fingerprint cells of `eigh.rs`/`eigvalsh.rs` (f64, c64)
on the manifest matrices; the nd / col-major / generalized-stack cells
are residual checks at 1e-8/1e-10 on 5×5 matrices (cuSOLVER's
orthogonality is 2e-15 at n = 1024, P1). Not verified by P3: the six
`generalized_eigh.rs` cells (c64, Lower/Upper × itype 1/2/3 at 1024²);
P1 verified `sygvd` itype 2/3 correctness, not those fingerprints.

The owner's rule (round 4): the fingerprint tests **are** introduced on
CUDA. If a symlinked cell cannot run on the device (a missing device op),
the order is: (1) make it run when the gap is a small device op;
(2) otherwise the **dedicated-file exception** of the `test-device` skill —
the symlinked file is replaced by a real file carrying a **subset of the
same cells with the same golden values** (never a CUDA-only oracle), and
the exception is recorded in `crates-device/rstsr-cuda/tests/README.md`
with the reason. A missed **value** is never answered by a changed
tolerance or golden value (D8): it is reported to the owner first.

`tests/README.md` and `lib.rs` (the test command paragraph) list the new
bodies; `entry_linalg_cuda` grows by the eigh/eigvalsh/generalized tests.

## 7. Phase 4 — docs

In rstsr: `linalg/doc.md` (the path table rows `lapack_eigh/syevd.rs`,
`sygvd.rs`, `kernels/transpose.rs`; the substitution-table row "the CPU
driver's RowMajor pack ↔ the pack bridge `linalg::layout` (D5 revised;
the `uplo.flip()` + in-place conjugate-transpose of the first draft is
not what landed)"; the accounting-table rows — `syevd`: 3 allocations
(`w`, workspace, info slot), 1 memset (info), 1 poison launch per output,
+1 in-place pass for `RowMajor && 'V'`; `sygvd`: +1 for `b`'s copy, the
2²¹-element workspace floor; "Info and poison": one report per output;
"Entries": `eigh`, `eigvalsh`; the driver table with the refusals);
`lib.rs` (the coverage row, the gap list drops `eigh`, the host-blocking
note in the failure-policy section — the flag's read-back is free for the
eigensolvers); `cusolver_wrap/doc.md`; the kernel doc. No decision numbers
in code.

In this repository: the skill draft gains the `T::Real` projection rule,
the rank-generic report, the eigh rows, the device-only-driver clause is
**not** added (no driver uses it — D3 reversed), the general-class gap
notice stays for `getrf`/`geqrf`/`gesvd`; the ADR draft gains the
full-matrix-output row of the memory discipline. Landing in
`rstsr-agents` on the owner's go, together with the wave-1 text (D10).

## 8. Phase 5 — bench

`bench/` here (criterion, the phase-7 harness): `eigh`/`eigvalsh` entries
vs `cupy.linalg.eigh`, `torch.linalg.eigh`, CPU OpenBLAS (16 threads) at
n = 256/1024/4096 (f32, f64; c64 at 1024), stacks 16×16 and 64×64 × 1000
(the host-blocking fact of P5 says the stack figure is ≈ 0.3 ms per matrix
for the library alone; the bench separates entry overhead from it);
generalized `eigh((a, b))` at 1024. Expectations from P5: the GPU ahead
at n ≥ 1024 (f64 1024: 46 vs 71 ms), behind on small stacks. The numbers
and the conclusion go into [`README.md`](README.md).

## 9. Commit plan and gates

Commits in rstsr **only on the owner's explicit go**; until then each
phase's diff is kept under `patches/` here. Branch: `261203/cuda-linalg-w1`
(stacked on the wave-1 commits and `c513d2eb`).

| # | repo · scope | subject |
|---|---|---|
| 0 | linalg-traits | `rstsr-linalg-traits (fix): refuse a subset request in eigh instead of discarding it` — *committed 2026-12-06 `c513d2eb` (D7)* |
| 1a | cuda | `rstsr-cuda: add the in-place conjugate-transpose kernel and the per-output info report` (landed as 69c22785; the kernel is superseded by D5 revised — the relayout kernel `rstsr_relayout2d` + the pack bridge replace it, uncommitted) |
| 1b | cuda | `rstsr-cuda: add the syevd and sygvd linalg builders` |
| 1a+1b | — | landed together: 1a alone leaves the launcher dead until 1b calls it |
| 2 | cuda | `rstsr-cuda: add the eigh and eigvalsh entries` |
| 3 | cuda | `rstsr-cuda: run the shared eigh conformance body on CUDA and add the eigensolver contracts` |
| 4 | cuda | `rstsr-cuda: document the eigensolver surface` |
| 5 | rstsr-agents | `skills: add cuda-linalg-translation` + `adr: 0013 …` (wave 1 + this wave) — *owner's go* |
| — | rstsr-blas-traits | the two unformatted shared test `mod.rs` files (`5cb15941`) — a separate trivial formatting commit, *owner's word pending* |

Gates: **G0** the owner approves this plan → **G1** phase-1a unit tests
green → **G2** the builder contracts green (CUDA pins 12.6 and 13.2
`cargo check --all-targets`, clippy `-D warnings`) → **G3** the entry
contracts green → **G4** `entry_linalg_cuda` green with the bodies wired
(the fallback rule only on a device gap) → **G5** docs build (`--features
docs`, rustdoc without warnings), fmt, clippy over the CUDA crate; the
OpenBLAS linalg body unchanged → bench → **DoD**. Every gate's result is
appended below (§10).

## 10. Open points and risks

- **R1 — a shared fingerprint cell misses on CUDA.** *(Closed by phase 3: all 16 + 6 cells pass unchanged, §12.)* Not seen in P3
  (16/16), but `generalized_eigh.rs` (c64, six cells) was not
  fingerprinted by the probe. Policy D8: report before touching any
  tolerance; the fallback is the parity subset (§6), never a new oracle.
- **R2 — `T::Real` bounds.** Spelled on the impls; if a supertrait change
  on `CudaBlasFloat` is forced, a gap notice to the owner (§4).
- **R3 — the new kernel.** Diagonal conjugation and `ld > n` strides are
  the two traps; both are unit-tested before the builders use it (§3);
  the builder layout cells are the second net.
- **R4 — the host-blocking calls.** Not a risk to correctness; it caps the
  stack path at ≈ 0.3 ms per matrix (f64 n = 16) regardless of the entry,
  so the bench must attribute it to the library (P5's 308 µs figure), and
  the D6 deferral of a fused poison kernel is permanent for this routine.
  The lever is the later batched wave (`syevjBatched`).
- **R5 — workspace memory.** `syevd`/`sygvd` need ≈ 4.2 n² elements in the
  matrix dtype (c64 n = 4096: ≈ 1.1 GB beside the 256 MB matrix) — inside
  the 8 GB card; the c64 4096 bench cell may be skipped with a note. The
  2²¹-element floor of `sygvd` makes a 32 MiB workspace for any small
  generalized problem — harmless with the stream pool, noted in the table.
- **R6 — fixed first, on the owner's instruction ("you can try fix the
  generalized eigvalsh on its 2-D -> n-D dimensionality", 2026-12-06).**
  The generalized `eigvalsh` is now n-dim with broadcasting and the
  `itype` kind is `InvalidValue` (as in `eigh`) on every device that
  symlinks the template; `rstsr-kml` stays as the owner left it (its own
  spec copy, 2-D-only) — a KML-revisit item, not this wave. See the gate
  log (§12).
- **R7 — the `sygvj` info convention** (`k`, not `n + k`) is moot — no
  Jacobi driver. The NaN-path garbage `info` is never decoded (P2).
- **O1 — the two unformatted shared test files** (`func_f64/mod.rs`,
  `func_c64/mod.rs`) wait for the owner's word (a trivial separate commit).
- **O2 — the skill/ADR landing** waits for the owner's go (row 5).

## 11. Definition of done

- [ ] `rt::linalg::eigh` / `eigvalsh` on `DeviceCuda`, standard and
      generalized, every CPU overload, f32/f64/c32/c64, both orders (§5).
- [ ] The shared bodies `eigh.rs`, `eigvalsh.rs` (f64, c64) and
      `generalized_eigh.rs` (c64) run on CUDA through symlinks, every
      fingerprint the BLAS devices' (§6; the fallback only on a device gap,
      recorded in `tests/README.md`).
- [ ] The CUDA contracts of §4/§5 green: layout cells, zero size, the
      non-PD `b` info contract with NaN in both outputs (both components
      for c64), the flag's raise naming the slice, the ownership witness,
      `"ev"`/`"gv"` → `InvalidValue`, a subset → `UnImplemented`.
- [ ] clippy `--all-targets --all-features -D warnings`, fmt, rustdoc
      clean on the CUDA crate; `cargo check --all-targets` on both CUDA
      pins; the OpenBLAS linalg body still green (no CPU code touched).
- [ ] `linalg/doc.md`, `lib.rs`, `cusolver_wrap/doc.md`, `tests/README.md`
      updated; the skill and ADR drafts amended (landing on the owner's go).
- [ ] Bench recorded in [`README.md`](README.md) with the P5 attribution.
- [ ] No commit in rstsr without the owner's word; nothing pushed.
- [ ] Roadmap noted: the batched small-matrix wave (`syevjBatched`), the
      subset campaign (D7), `eig`/`eigvals` (its own grill).

## 12. Gate log

- **G1** — *passed 2026-12-06*: probes P1–P7 ([`PROBES.md`](PROBES.md)).
- **G0** — *passed 2026-12-06*: the owner approved ("You can proceed to
  implementation"), and asked that R6 be fixed first.
- **R6 fix** — *done 2026-12-06 in the rstsr working tree; the commit is
  pending the owner's word (no auto-commit).* File set:
  `rstsr-linalg-traits/src/blas_impl/eigvalsh.rs` (the template every
  device crate symlinks) gains `blas_impl_eigvalsh_generalized_f` —
  `itype` validated (`InvalidValue`), device and square/shape checks, the
  batch dims of `a`/`b` broadcast, one reference-impl call per slice with
  `eigvals_only(true)` — and the `(TrA, TrB, FlagUpLo, i32)` impl is
  rewired to it (the two 2-D asserts are gone), exactly mirroring
  `blas_impl_eigh_generalized_f`. **`rstsr-kml` is left untouched on the
  owner's word ("KML is different"):** its `linalg_spec_impl/eigvalsh.rs`
  stays its own copy, 2-D-only in the simple and the generalized forms —
  KML's eigvalsh does not gain n-D here, and its symlinked shared body
  (which already carried the n-D `test_eigvalsh_nd` and now the
  generalized cell too) cannot pass at runtime until KML adopts the
  shared template; KML is `check`-only on this machine, this is
  pre-existing, and the revisit is a KML item until the owner says
  otherwise. The shared body gains
  `test_eigvalsh_nd_generalized` (f64): per-slot parity with the 2-D
  entry and with `eigh`'s eigenvalues, the broadcast `b`, and itype 3.
  Gates: red without the fix (the old 2-D assert panics); OpenBLAS and
  MKL 12/12 eigh-family tests green (the 7 `eigh`/`generalized_eigh`
  cells and the 5 `eigvalsh` cells, the new one included); KML/BLIS/AOCL
  `cargo check --all-targets --features linalg`; clippy
  `-D warnings` on openblas/mkl/kml/blis; rustfmt clean on the touched
  files. Nothing committed, nothing pushed.
- **Phase 1a** — *done 2026-12-06 in the rstsr working tree; uncommitted;
  re-done the same evening on the owner's efficiency question (probe P8,
  [`PROBES.md`](PROBES.md)).* `rstsr-cuda/src/kernels/transpose.rs`: the
  in-place conjugate-transpose (`a ← aᴴ`, stride-aware, the diagonal
  conjugated too, the real dtypes taking the identity path through the
  `@CONJ@` substitution) — the row-major `jobz = 'V'` fix-up (probe P6)
  — as **two entries**: a flat one-thread-per-element form below `n = 64`
  (launch-bound) and a **tiled 32 × 32 pair-swap through shared memory**
  from there, one block per tile pair reading both tiles coalesced and
  writing both back transposed. The existing kernels were ruled out
  first: the crate's tiled transpose is an out-of-place copy of a pure
  swapped view and the general copy refuses the aliased case; the tiled
  form sits on the clone roof at 4096² (834 vs 829 µs f64, 1654 vs 1677
  c64) where the flat forms lose 2.5×. Both entries interned through
  `planned_function` (no per-call source hashing). Unit tests in the
  module (an in-crate numeric test, not `tests/entry_develop`, because
  the launcher is `pub(crate)`): `n ∈ {1, 2, 3, 17, 63, 64, 65, 96, 257,
  2048}` × {`RowMajor`, `ColMajor`} × {f64, c64} — both entries, the
  tile margins off the 32 grid, a large matrix — compared with the host
  `aᴴ` in logical order; a padded `ld > n` slot per entry; the
  host-only rendered-source checks. `linalg/info.rs` /
  `kernels/poison.rs`: `report` and the poison kernel are rank-generic —
  a strided 2-D output keeps its strides, a fresh 1-D (or any-rank
  contiguous) output is one row — so the eigenvalue outputs of phase 2
  can be poisoned on failure; `potrf`'s builder suite is the regression
  (6/6 green, the poison contract cell included). rustfmt clean. The
  launcher is called from phase 1b, so the crate carries four dead-code
  warnings until then: **1a and 1b land as one commit** (row 1a+1b
  below), keeping every commit warning-clean.
- **Phase 1b** — *done 2026-12-06 in the rstsr working tree; uncommitted;
  lands as one commit with 1a (row 1a+1b).* `cusolver_wrap/flags.rs` gains
  `jobz` and `itype` (the CPU's two conversions, an
  `InvalidValue` on anything else, with a host-only rejection test);
  `linalg/lapack_eigh/{mod,syevd,sygvd}.rs` are the two builder twins —
  same fields, same `run()`, `internal_run()` differing only in the
  driver line (the handle, the workspace query, the info slot, the
  call): the standard problem binds `cusolverDn{S,D}syevd` /
  `{C,Z}heevd`, the generalized one `{S,D}sygvd` / `{C,Z}hegvd` with
  `itype` and `b`, and the general branch is potrf's: `get_output_order`
  votes, `overwritable_convert(_with_order)` serves, `testify_ld` reads
  the leading dimension back, the workspace is queried per call (the
  eigensolvers' `lwork` is independent of `jobz`/`uplo`/`itype`, probe
  P1, so one query per call is exact) and `InfoSlot::new_f` carries
  `"Lapack SYEVD"` / `"Lapack SYGVD"`. ~~D5 (B) is the one recorded
  deviation from the CPU's *packing* …~~ **Superseded (D5 revised):** the
  CUDA eigensolvers now go through the pack bridge
  (`linalg/layout.rs`), the code-level twin of the CPU `lapack/` driver's
  `RowMajor` arm — no deviation from the CPU's packing remains. `potrf`
  and `trsm` keep the flip, which *is* their CPU builders' line.
  `report` runs twice per eigensolver call (`a` and `w`; never `b`).
  Tests: seven new cells in `tests/entry_develop/test_linalg_builders.rs`
  — both orders × both triangles (`A V = V Λ`, `VᴴV = I`, ascending `w`),
  f32 and c64 (the complex cell is the conj-transpose's own test), the
  layout cells (c/f-contig, the padded `ld = n + 3` branches served in
  place through a mutable view, a doubly-strided view, all agreeing on
  `w`), `0 × 0`, generalized itypes 1/2/3 × orders × triangles (the
  per-itype residual and the LAPACK normalization `VᴴBV = I` for 1/2,
  `VVᴴ = B` for 3) including the complex pair, the non-PD `b` contract
  (both outputs NaN, `("Lapack SYGVD", 0)`, `info > 0`, the query clears;
  under the flag `InvalidValue` and a clean slot), write-back into a
  mutable input, and the allocation witness (with `alloc_trace`: 1 for a
  consumed input, 2 for a read-only one — after the warm-up call that
  creates the stream's poison slot). Gates: 221/221 `entry_develop`,
  35/35 `entry_linalg_cuda` (the shared conformance target — no
  regression from the 1a kernel and info changes), clippy
  `--all-targets --features alloc_trace -D warnings` clean, rustfmt
  clean. Docs: `linalg/doc.md` (the file map, the two-output report, the
  poison note), `cusolver_wrap/doc.md` (`jobz`/`itype`, the host-blocking
  calls, the workspace facts), `src/lib.rs` (the builders are landed, the
  entries are not).

- **Parity challenge → the pack bridge** — *done 2026-12-06 in the rstsr
  working tree; commit pending the owner's word.* The owner rejected D5
  (B) as a parity deviation and asked for the LAPACKE-like layer (D5
  revised, PROBES.md P9): `linalg/layout.rs` (`pack_r2c`/`unpack_c2r`),
  the relayout kernel `rstsr_relayout2d` replacing the in-place
  conjugate-transpose, `syevd`/`sygvd` rewired (`potrf`/`trsm` untouched
  — strict twins already). The CPU-side flip is recorded as a deferred
  comment at the two CPU eigh driver calls. Phase 2 (the `eigh`/`eigvalsh`
  entries on CUDA, generated from the CPU templates) is in the tree too.
  Gates: 225/225 `entry_develop`, 35/35 `entry_linalg_cuda` (the shared
  fingerprints through the bridge), 4/4 witnesses, 176/176 lib tests,
  clippy/fmt clean, `rstsr --features cuda,linalg` and
  `rstsr-openblas --features lapacke` build.
- **Explicit parity → the two-tier translation** — *done 2026-12-06 night,
  uncommitted with the above.* The owner asked for the `lapacke-translation`
  recipe's shape (D5 second revision, PROBES.md P10): `syevd`/`sygvd` carry
  the `_work` tier (layout branch, pack, call, write-back on `info == 0`
  read on device) and the driver tier (query, workspace, compute as two
  statements); the builder is the CPU's verbatim. The CPU thunk's host
  `info` writes became `Result` errors (a host write to the device slot is
  illegal). Gates: 226/226 `entry_develop`, 35/35 `entry_linalg_cuda`, 4/4
  witnesses, 178/178 lib, clippy/fmt/rustdoc clean. Two gap notices for the
  skill reported to the owner (device `info` mechanism; operand types of a
  device thunk). Next: phase 3 (the shared bodies via symlinks), then docs
  and bench.
- **Committed (2026-12-07, on the owner's word: "Okay. You can git commit
  this.")** — three commits on `261203/cuda-linalg-w1`, nothing pushed:
  `17b43e68` rstsr-cuda: translate syevd and sygvd through the
  LAPACKE-style pack bridge (the relayout kernel, `linalg/layout.rs`, the
  two-tier `syevd`/`sygvd`, the `BlasFloat` supertrait); `08f0d470`
  rstsr-cuda: add the eigh and eigvalsh linalg entries (phase 2);
  `9c3b5c09` rstsr-blas-traits: record the deferred flip for the
  eigensolver pack (comment only). Each commit verified to build and gate
  in isolation (scratch worktree) and the assembled HEAD: 226/226
  `entry_develop`, 35/35 `entry_linalg_cuda`, 4/4 witnesses, 178/178 lib,
  clippy/fmt clean, `rstsr --features cuda,linalg` builds. **The tree
  shape is still the pre-rule one** (tiers inside the builder files, no
  `driver_impl/`, no seam): the mechanical-translation plan
  (`skill-draft/PLAN-driver-translation-parity.md`) moves it, pending the
  owner's go and his call on OP-1.
- **Phase 3 — *done 2026-12-07 in the rstsr working tree; uncommitted;
  G4 passed*.** Five per-file symlinks (`func_f64/{eigh,eigvalsh}.rs`,
  `func_c64/{eigh,eigvalsh,generalized_eigh}.rs`) and the `mod` lines in the
  two real `mod.rs` files; `entry_linalg_cuda` 35 → 47, all green. No device
  gap: the bodies compile and run as-is — no dedicated-file exception, no
  tolerance and no golden value touched. The f64 fingerprint cells (5
  `eigh`, 4 `eigvalsh`), the c64 `eigh`/`eigvalsh` cells and — outside the
  probe's coverage — all six c64 `generalized_eigh` cells pass at the BLAS
  devices' values: the CUDA fingerprints land within ~1e-12 of the goldens
  (e.g. itype 1 Lower: `w` -97.43376763322796 vs -97.43376763322635,
  `v.abs()` -4.318117798357661 vs -4.3181177983574255), so **R1 is
  closed**. The nd / col-major / generalized-stack residual cells
  (1e-8/1e-10) green. Docs: `tests/README.md` (47 tests, the six entries,
  the eigensolver files are hookless, the entry-only contracts stay in
  `entry_develop`), the `lib.rs` test paragraph. Gates: fmt clean; clippy
  `--all-targets --features alloc_trace -D warnings` clean; rustdoc
  `--features docs` with `RUSTDOCFLAGS=-D warnings` clean; `cargo check
  --all-targets` clean under both pins (12.6, 13.2); 228/228
  `entry_develop`; no CPU code touched (the shared files are only read
  through the symlinks). The diff is kept at
  [`phase-3-shared-body.patch`](phase-3-shared-body.patch) (task-dir local, as
  in the other directories). Next: phase 4 (docs).
- **Phase 4 — *done 2026-12-07 in both working trees; uncommitted; the
  G5 docs half passed*.** In rstsr: `linalg/doc.md` — the path-table row
  for the relayout kernel; the Layout section and the Memory-contract
  intro scoped (the one-triangle builders flip, the eigensolvers pack; the
  reversed first draft's `uplo.flip()` + in-place conjugate-transpose is
  recorded as not landed, in the Layout bullet and in the substitution
  row's note); four accounting rows (`syevd`/`sygvd` × column/row-major:
  3 allocations — `w`, workspace, info slot —, 1 memset, 2 poison launches,
  +1 pack and +1 write-back per row-major operand) with the host-side
  workspace query, the ≈4.2 n² size and the `sygvd` 2²¹ floor, and the
  `jobz = 'N'` note; the driver table (`"evd"`/`"gvd"` accept the branch's
  routine, `"ev"`/`"gv"`/anything else `InvalidValue`, plus the
  problem-form, subset (`UnImplemented`) and `itype` refusals). `lib.rs`:
  the host-blocking note in the failure-policy section (the flag's
  read-back adds no wait for the eigensolvers; one read-back per output).
  `cusolver_wrap/doc.md`: `syevj`/`sygvj` bound-but-unused and their
  `params = NULL` segfault. The kernel doc (`kernels/transpose.rs`) was
  already complete. No decision numbers in code. In this repository: the
  wave-1 skill (`2026-12-03-cuda-linalg/skill-draft/cuda-linalg-translation/
  SKILL.md`) gains the `T::Real` projection rule (§2 row, §3 note: the
  `BlasFloat::Real` projection through `CudaBlasFloat`, the two spellings,
  the `Real: CudaDType` pin), the rank-generic per-output report (§5), the
  eigensolver memory rows (§4 full-matrix-output row + scoping fixes), and
  in §9 `eigh` leaves the absent list, gaining the driver-name refusal and
  the reference-impl split; the general-class gap notice stays for
  `getrf`/`geqrf`/`gesvd`. The new rule draft
  (`skill-draft/driver-translation-parity.md`) gains rows **J** (flags →
  enums at the FFI) and **R** (the real-type projection), extends row **M**
  (rank-generic, two outputs), adds the two §7 eigensolver notes — the
  driver-name refusal with **no device-only driver clause**, and the
  function-level ref-impl split — and keeps the general-class gap notice
  explicit in §9. The ADR draft (`2026-12-03-cuda-linalg/adr-draft/
  adr-0013-cuda-linalg-tier.md`) gains the **full-matrix-output row** in §3
  and the per-output poison kernel in §4. Gates: fmt clean; clippy
  `--all-targets --features alloc_trace -D warnings` clean; rustdoc
  `--features docs` with `RUSTDOCFLAGS=-D warnings` clean; 47/47
  `entry_linalg_cuda` re-run after the doc edits; no code changed (docs
  only), so the other gates are as in phase 3. The rstsr diff is at
  [`phase-4-docs.patch`](phase-4-docs.patch). Next: phase 5 (bench).

- **Phase 5 — *done 2026-12-07; the chain was cut short on the owner's
  note that the time is long*.** The harness is [`bench/`](bench/) (criterion
  0.8, adapted from the phase-7 harness of `2026-12-03-cuda-linalg/bench`;
  the sample count is scaled to the call — 100/30/15/10 samples below 5 ms /
  50 ms / 500 ms / above — since `eigh` at n = 4096 costs 1.5 s on the GPU
  and 2.2 s on the CPU). The **Rust column is complete** (68 cases): the
  entries from a view for f32/f64 at n = 256/1024/4096, c64 at 1024, both
  entries; 1000-matrix stacks of 16 × 16 and 64 × 64 with the 16-stack
  `_enqueue` control; the generalized pair at 1024 (itype 1) for f32/f64; on
  the CPU OpenBLAS device (16 threads) as well. References: PyTorch complete
  (22 cases), CuPy partial (15), SciPy (generalized; run separately after
  the kill). **Numbers** (medians; full tables in
  [`bench/results/run-2026-12-07/summary.md`](bench/results/run-2026-12-07/summary.md),
  the reading in [`README.md`](README.md#numbers-phase-5-2026-12-07-the-entries-criterion-medians)):
  the single-matrix entries are at parity with PyTorch/CuPy (same `syevd`
  kernels; torch/CUDA 0.96–1.01×) and ahead of the 16-thread CPU from
  n = 1024 — f32 `eigh` 10.8 / 281 ms against 62 / 1410 ms (5.0–5.8×), f64
  `eigh` 46.8 / 1490 ms against 67.2 / 2190 ms (1.44–1.48×), c64 `eigh` 106
  vs 152 ms (1.44×); at n = 256 the host-blocking call puts the GPU behind
  (f64 `eigh` 0.46×, `eigvalsh` 0.29×) and f64 `eigvalsh` only leads at 4096
  (1.06×); `eigvalsh` is 1.3–2× cheaper than `eigh` on both sides. The
  generalized form wins 2.0–4.5× at 1024 over the CPU over the same packing
  bridge (f32 12.2 vs 54.6 ms, f64 63.3 vs 128 ms; SciPy 75.1 / 109 ms). The
  **stacks are host-bound at the library's own call**: per matrix 78 µs
  (f32) / 324 µs (f64) at 16 × 16 and 402 µs / 1.31 ms at 64 × 64, within
  6–8 % of the 16-stack `_enqueue` control — the entry's overhead is invisible
  — so the CPU is 2.6–19× faster and the batched PyTorch/CuPy entries
  (`syevjBatched` at small n) 60–1800× faster. This confirms the plan's
  expectation ("behind on small stacks") and the wave-1 decision D50; the
  batched entry was then put out of scope by the owner (D14, 2026-12-07),
  so the entry loop stays. Deviations of the run: the chain
  was stopped after the Rust column and three references, so the CuPy column
  is partial (f64 `eigvalsh` 4096, the f64 stacks, c64 cut) and the
  `cupy --err ignore` column was skipped; the SciPy pass ran separately; the
  adapted sample counts are the protocol's one deviation from phase 7. The
  harness, protocol and files are documented in
  [`bench/README.md`](bench/README.md); the criterion JSON, logs, clock log
  and markers are in the run directory.
- **Phase 6 — DoD status.** All the rstsr-side items are green as of
  `9be5c755` (phase 4): the two entries with every CPU overload for
  f32/f64/c32/c64 and both orders (phase 2), the five symlinked shared bodies
  (phase 3; 47/47 `entry_linalg_cuda`, 228/228 `entry_develop`), the §4/§5
  contracts (builder and entry tests green through phases 1–3), fmt, clippy
  `--all-targets --features alloc_trace -D warnings`, rustdoc
  `--features docs` and the two `CUDARC_CUDA_VERSION` pins (phase 3/4; the
  crate's `--all-features` of the DoD sketch is impossible — cudarc's two
  version features conflict, recorded in §9), the docs (phase 4), and the
  bench with its P5 attribution (phase 5). The OpenBLAS linalg body was last
  run green in phase 1–2; no CPU code has been touched since (`git diff`
  against `d29232be` is the CUDA crate's five symlinks and docs). The road
  map is noted (§11). Remaining, on the owner's word: the skill/ADR landing
  in `rstsr-agents` and the PRs; nothing is pushed. The batched
  small-matrix wave is not proposed (D14).

- **Phase 6 — the skills landing (2026-12-07, on the owner's "You can
  proceed on skills").** D10's landing executed in `rstsr-agents`:
  `skills/cuda-linalg-translation/SKILL.md` (the wave-1 recipe with this
  wave's phase-4 rows J and R, the extended row M, and §7's driver-name
  refusal / function-level ref-impl split) and
  `adr/adr-0013-cuda-linalg-tier.md`, with the eigensolver wave **merged
  into the body rather than appended as an amendment** — the record was
  never accepted, so it lands as one coherent decision (the owner's note,
  2026-12-07): §2 names the eigensolver builders and the function-level
  reference-impl split, §4 the two outputs' per-component fill and the
  uniform info policy kept from D12, §6 the scope of both waves,
  §Considered the batched-entry and lean-loop rulings, §Consequences the
  phase-5 measurements and the owner's small-matrix-stack scope decision
  (D14), and §Prior state / §References the eigensolver wave's starting
  point and fact base; the `rstsr_meta.date` is the record's completion date
  (2026-12-07), and the wave-1 `adr-draft/` copy is synced to the landed
  text; the README skills index gains its one-line entries. The two new files have no internal markdown links (no
  broken-target risk) and the index row matches the tree's style. **The
  landing is in the `rstsr-agents` working tree only** — that repository is
  not auto-committed (the repo rule), so the commit waits on the owner's
  word; nothing is pushed and no PR is opened. The stricter
  **`driver-translation-parity`** draft stays unlanded deliberately: its own
  status gate required §10's open points settled with the owner and a tree
  that satisfies R1/R2 (today the CUDA builders sit under `linalg/` with no
  `driver_impl/` seam — the CPU tree parity the rule demands). **The owner
  settled OP-2 … OP-5 on 2026-12-07 (D15: mechanical twin first and it must
  work, improvements/device-only additions as named exception commits, the
  bridge cost paid, shared test bodies preferred, CUDA-first scope);
  OP-1 (the seam's operand type) was explained and ruled on 2026-12-07:
  **shape A**, the tensor operand (D16), with shape B rejected and shape C
  rejected on the cuSOLVER `syevd`/`heevd`-vs-LAPACK drift — mechanical in
  text, point-to-point in functionality.** The rule is therefore
  **installed** as `skills/driver-translation-parity` too (with the status
  line that the tree is not yet R1/R2-conformant): it governs new
  translations and the retrofit of the committed routines, whose gate is
  §9's path-parity test (to be written with the first retrofit). The skill is live: the session's skill catalog now
  lists `cuda-linalg-translation` with its description.

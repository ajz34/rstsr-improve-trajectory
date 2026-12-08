# Decisions — `eigh` / `eigvalsh` on CUDA

Agent-authored 2026-12-06 from the grill rounds ([`GRILL-R1-QUESTIONS.md`](GRILL-R1-QUESTIONS.md)
… [`GRILL-R4-QUESTIONS.md`](GRILL-R4-QUESTIONS.md); the owner's answers
are transcribed in the round files). The grill is **closed** (D13). "Settled" = the owner's word in the
grill; "pending" = waits on a probe or on the owner's go.

## Settled

**D1 — Scope: the Hermitian family only.** `eigh` + `eigvalsh`, standard
and generalized (`syevd`/`syevj`/`sygvd`/`sygvj`), on rstsr branch
`261203/cuda-linalg-w1`; trajectory directory `2026-12-06-cuda-eigh/`.
`eig`/`eigvals` (non-symmetric) is a separate wave with its own grill:
it would go through the 64-bit `Xgeev` (a different API shape), the CPU
`ref_impl_eig_nd_f` is not twinnable as written (host reads,
`BlasDriverBaseAPI` bounds), and its generalized form has no GPU routine.
*(R1 Q1: "Yes. Only eigh, not eig.")*

**D2 — Driver strings.** `"evd"` → `syevd`, `"gvd"` → `sygvd`; `"ev"` and
`"gv"` are **refused** on CUDA (the CPU's own `_ => rstsr_invalid!(driver)`
arm — `InvalidValue`, the answer the CPU already gives `"evr"`), not
aliased to `evd`/`gvd`. The defaults (`"evd"`/`"gvd"`) work unchanged.
*(R1 Q2, as recommended.)*

**D3 — No Jacobi driver in this wave (reversed on the probe).** Round 1
had settled two device-only driver strings `"evj"`/`"gvj"` — extra arms of
the CUDA `ref_impl_eigh_simple_f` and CUDA-only builder twins
`linalg/lapack_eigh/{syevj,sygvj}.rs`. Probe P5 then showed the unbatched
`syevj` slower than `syevd` at every size (2.4×–18.6×; > 10 s at 4096)
and less accurate on a clustered spectrum (orthogonality 1.1e-13 f64 /
1.0e-4 f32 against 2.0e-15 / 9.4e-7). **The owner reversed it: "Okay. No
jacobi driver now."** (`"evj"`/`"gvj"` stay refused as unknown strings.)
The Jacobi driver belongs to the later **batched small-matrix wave**
(`syevjBatched`, n ≤ 32 — the lever against the host-blocking stack
path), where it has a purpose; the twin-rule clause for device-only
drivers is deferred with it. The round-1 alternatives stay rejected: a
CUDA runtime flag (a second, hidden dispatch); a CPU builder for a
routine LAPACK lacks. *(R1 Q2 as recommended → R4 Q12 (a).)*

**D4 — Jacobi parameters: none exposed.** Library defaults only.
`params = NULL` if the library accepts it (probe P4), otherwise an RAII
`SyevjInfo` guard in `cusolver_wrap` created per call at defaults; the
setters stay unused. *(R1 Q3, as recommended; the NULL/guard choice is a
probe verdict, not a decision.)* **Probe P4: the query accepts NULL, the
call segfaults (4/4) — the RAII guard would have been mandatory.** Moot
since D3 was reversed: no `SyevjInfo` code in this wave.

**D5 — Row-major slices: (B) the `potrf` view trick plus one in-place
conjugate-transpose of `V`.** Every line of the `SYEVD_` twin up to the
driver call stays the CPU's; the driver line becomes the library call and
what it needs: `uplo_call = uplo.flip()` for a c-prefer buffer (as
`potrf`), then — only when `order == RowMajor && jobz == 'V'` — one
in-place conjugate-transpose kernel on the buffer (swap
`a[i][k] ↔ conj(a[k][i])` for `i < k`, conjugate the diagonal,
stride-aware; identity conjugation for real). `eigvalsh` is zero-copy in
both orders; `eigh` costs one in-place pass in the row-major order. This
is a **recorded deviation** from the CPU driver's internals (the CPU
driver packs: two transposes regardless of `jobz`,
`driver_impl/lapack/eigh/syevd.rs:60,81`), entered in the twin rule's
substitution table and the accounting table. Fallback (A) — the literal
pack via `overwritable_convert_with_order(a, ColMajor)` — if probe P6 does
not confirm the `Vᵀ`/`Vᴴ` reading on hardware. **Probe P6 confirmed it in
all four dtypes (`syevd` and `sygvd`): (B) stands.** *(R1 Q4 "approximately
yes", R2 Q10 "Okay.")*

**D5 (revised, 2026-12-06 evening) — Row-major eigensolver slices: a
LAPACKE-like pack bridge, not the view trick. (B) above is reversed by the
owner** after the parity challenge: *"for CPU BLAS devices, we need the
lapacke layer for Fortran → row-major translation; while here we do not
introduce that. That does not show good parity to CPU BLAS
implementation. … Implement the lapacke-like layer. Explicit code-level
parity of CUDA to CPU BLAS."* The CPU-side view trick is **recorded in the
CPU source as a deferred improvement only** (comment at the `syevd`/`sygvd`
driver calls in `rstsr-blas-traits/src/lapack_eigh/`), not done.

- **The bridge** (`crates-device/rstsr-cuda/src/linalg/layout.rs`):
  `pack_r2c` / `unpack_c2r`, the twin of the `lapack/` `RowMajor` arm —
  `lda_t = n.max(1)`, ld checked with `testify_ld`, a tight column-major
  scratch, the routine called with `uplo`/`itype`/`jobz` **unchanged**, the
  output written back. `syevd` packs `a`; `sygvd` packs `a` **and `b`** and
  writes both back (the CPU unpacks both). One recorded difference: the
  CPU skips the write-back on `info != 0`; CUDA always writes back, since
  reading `info` would be a synchronization and the info policy overwrites
  (poison) or abandons (raise) the buffer anyway.
- **`potrf` is not on the bridge, and was never the deviation.** The CPU
  `potrf` *builder* calls `driver_potrf(ColMajor, uplo.flip(), …)` on the
  real buffer — the `RowMajor` arm of its driver is dead code from the
  builder. The CUDA `potrf` flip was therefore already a strict twin; a
  bridge for it was tried and reverted (it broke every row-major cell:
  `potrf` overwrites only the `uplo` triangle, and a full-matrix relayout
  of the result corrupts it — the reason LAPACKE uses the triangle-aware
  `?po_trans` there, which the CPU bridge does not need because it never
  packs for `potrf`). `trsm` likewise stays (the CPU flips too).
- **The kernel** (`kernels/transpose.rs`, `rstsr_relayout2d`): a *relayout*,
  not a transpose — `out(r, c) ← in(r, c)` through each side's strides; the
  transposition lives in the strides. Tiled 32² with the `+1` pad (P8's
  structure), out-of-place, offsets threaded (stack slices), 4096² f64 at
  ~800 µs = the clone roof, both directions. The in-place conjugate-
  transpose kernel of P8 is superseded (removed).
- Owner, on the shape: *"if you feel potrf shape not correct (not a strict
  CPU parity), you can also fix potrf"* — not taken up: it is a strict
  parity as it stands. *(See PROBES.md P9 for the investigation.)*

**D5 (second revision, 2026-12-06 night) — The bridge is a translation, in
the CPU's two tiers.** The owner, after the first bridge landed: *"I feel
that you should also introduce explicit lapacke translation routine, just
like what CPU's /lapacke-translation skill tells. I need explicit parity."*
The inline pack in the builder was a bridge, not a translation. Now each
eigensolver file carries the CPU vendor file's tiers, in the CPU file's
order: the typed FFI entry (`CusolverXxxScalar` = `lapack_ffi::lapack::func_`),
the `_work` tier (`syevd_work`/`sygvd_work`: the leading-dimension check,
the scratch, the pack, the call with the flags as given, the write-back on
`info == 0` only), and the driver tier (`driver_syevd`/`driver_sygvd`: the
query, the workspace, the compute call as two statements). The builder is
the CPU builder verbatim down to `driver_xxx(..)` and the info mapping.
- **The `info`-before-write-back rule (skill §3, "do not fix this") is
  kept exactly**, decided on the device: the write-back kernel reads the
  slot and returns early on a nonzero `info` — no host wait. (Owner's
  choice among three options; the host read would sync every row-major
  call by default.)
- **The CPU thunk's `*info = -5` / `-1010` cannot be transcribed**: `info`
  is device memory and a host write to it is an illegal access (I wrote
  four such lines before catching it in review). They are host checks and
  raise through `Result` instead: `InvalidLayout` for a short leading
  dimension (what the builder's `testify_ld` raises), `MemoryError` for a
  failed workspace allocation — the skill §3b mapping reached directly.
- `potrf`/`trsm`: no `_work` tier, no layout branch — their CPU builders
  call the driver with `ColMajor` and a flipped flag (skill §2b says so
  for `potrf` explicitly). Their CUDA twins are unchanged.
  *(2026-12-07, review retrofit — superseded for `potrf`: its translation
  now carries the `_work` tier (`potrf_work`: the `-4` check and the pack
  bridge), reached only by a direct call, as skill `driver-translation-parity`
  §7 requires. `trsm` stays one-branch: its CPU file has no `_work`. The
  eigensolvers' tiers move from the builder file into
  `driver_impl/cusolver/eigh/`; the builders keep the struct and the seam
  trait. The "CPU's two tiers" sentence above is the CPU file's shape, not
  the device file's location.)*
- The operands pass as `TensorMutable`/`TensorViewMut` rather than
  pointers: the stream-order guards of the bridge copies need the buffer's
  allocation stream, which a raw pointer does not carry. The CPU thunk is
  pointer-level because host memory has no streams.
- **Gap notices for the skill** (reported to the owner; the recipe covers
  host BLAS only): (1) a device backend's `info` is device memory — the
  recipe's `*info` writes and the `if *info != 0` read need a device
  mechanism, here a kernel-read slot; (2) the operands of a device thunk
  cannot be raw pointers (stream ownership), so "keep the Fortran argument
  order inside the thunk signature" has a type substitution the recipe
  does not name.

**D6 — The info contract covers every output.** `InfoSlot::report` takes a
view of any rank (`D: DimAPI`; a 1-D view is one row) and the builder
calls it once per output (`v`, then `w`) — two launches for `eigh`; the
kernel's first-failure-wins guard keeps repeated reports correct. The
generalized form never poisons the caller's `a`/`b` (fresh per-slice
copies; `b`'s copy is destroyed by the library). Under `linalg_check_info`
the raise precedes any read. A fused multi-tensor kernel is deferred until
a measurement shows the second launch on the stack path. *(R1 Q5, as
recommended.)* **Probe P2: a failed call leaves `A`/`W`/`B` entirely
unchanged — without the NaN fill, `w` would surface its uninitialized
`empty_f` content; a NaN input gives a garbage `info` (never decoded).
The contract is necessary. Probe P5: the calls block the host, so the
second launch is noise (Q13 keeps the contract uniform).**

**D7 — The subset fields: refuse now; implement later.** `EighArgs_`'s
`subset_by_index`/`subset_by_value` were accepted and **silently
discarded** by `ref_impl_eigh_simple_f` on every BLAS device (no
`SYEVR`/`SYEVX` builder exists). **Fixed in this branch as one small CPU
commit, `c513d2eb` on `261203/cuda-linalg-w1` (2026-12-06, on the owner's
word):** the reference impl raises `UnImplemented` when either field is
set; a regression test (`test_eigh_subset_refused`, both fields, `eigh`
and `eigvalsh`, red without the fix) in the shared `func_f64/eigh.rs`
body; the `EighArgs_` docstring says so. Gates: OpenBLAS linalg `eigh`
7/7, MKL green, BLIS/KML/AOCL test targets check (AOCL's libraries are
no longer installed on this machine), clippy `-D warnings` on the touched
crates, `cargo fmt --check` clean. The CUDA twin carries the same line.
The implementation is a **future campaign, not this round**, shaped by the
owner's rule — *one working overload is enough*:
subsets only through the 2-D `EighArgs` form (SciPy semantics: 0-indexed
inclusive `[lo, hi]` → `range='I'`; half-open `(lo, hi]` → `range='V'`;
`m`-shaped outputs), CPU `?SYEVR`/`?HEEVR` and CUDA `syevdx` (its `m` is
written to a **host** pointer — a sync hazard to probe) together.
*(R1 Q6, R2 Q11, R3 Q11′: "Okay. Refuse now. A small CPU commit. We fix
this in future, but not in this round.")*

**D8 — Tests.** The shared conformance body as is (`eigh.rs`,
`eigvalsh.rs` for f64/c64, `generalized_eigh.rs` for c64; **every
fingerprint stays the CPU's**); a missed tolerance is reported to the
owner before any tolerance or golden value is touched. CUDA-specific
contracts in `entry_develop/test_linalg_{builders,entries}.rs`: the five
layout cells, zero size, the info contract on a non-PD `b` (NaN in both
outputs, both components for c64, the flag's error naming the slice, the
first failed slice by index), the ownership witness (`w` = 1; `v` 0
consumed / 1 read-only), the `"ev"`/`"gv"` refusal. *(R1 Q7, as
recommended; the Jacobi clause struck 2026-12-07 — D3 removed those
drivers, so there is nothing to test.)*

**D9 — Probes before, bench after, both bounded.** P1–P7
([`PROBES.md`](PROBES.md)) before any implementation; the phase-7-style
criterion bench (entries vs PyTorch/CuPy/CPU OpenBLAS; n = 256/1024/4096;
stacks 16×16 and 64×64 × 1000) after. *(R1 Q8, as recommended.)*

**D10 — Docs and bookkeeping.** Fold this wave's clauses (the `T::Real`
projection rule, the device-only-driver clause, the multi-output info
contract, the eigh rows of the accounting table) into the **still-unlanded**
skill `cuda-linalg-translation` and ADR-0013 drafts in
`2026-12-03-cuda-linalg/`; `linalg/doc.md` rows and the `lib.rs` gap list
(drop `eigh`) in rstsr; no decision numbers in code; commits in rstsr only
on the owner's word. *(R1 Q9, as recommended.)*

**D11 — The `potrf` audit.** The owner asked whether the committed CUDA
`potrf` twin follows the CPU closely. It does, line for line: the
`uplo.flip()` of a row-major buffer is the CPU builder's own line
(`rstsr-blas-traits/src/lapack_solve/potrf.rs:55-59`) and the CPU driver is
always called `ColMajor`; the twin differs only by the substitution table
rows. No change. *(R2.)*

**D12 — The info policy stays uniform for the eigensolvers.** Probe P5
showed the cuSOLVER eigensolver calls block the host themselves (legacy
and `X` API), so a read-back would be nearly free for `eigh`; the owner
kept the wave-1 contract unchanged ("Okay."): no read-back by default,
the poison kernel over every output, `poisoned()`, the
`linalg_check_info` opt-in raise — one policy for every routine of the
tier. The crate doc notes that the flag's read-back is free here. *(R4
Q13 (a).)*

**D13 — The grill closed 2026-12-06** on the owner's "Okay." to the
complete design (R4 Q14), with one addition to the tests item: *"the
fingerprint test should also be introduced. If symlink do not work
anyway, a subset of fingerprint test can also be performed, just make
sure parity to BLAS devices."* — the shared fingerprint bodies run on
CUDA through symlinks; a device gap is answered by a parity subset with
the BLAS devices' golden values, never by a CUDA-only oracle or a changed
tolerance. The plan is [`PLAN.md`](PLAN.md); **gate G0 (the owner's
approval of the plan) is pending.**

**D14 — Small-matrix stacks are out of scope for now.** The owner
(2026-12-07): *"We do not consider stack small tensors at this time."* The
phase-5 bench confirmed what the wave-1 decision D50 accepted: the per-slice
loop costs the host the library's own call per matrix (78 µs f32 / 324 µs
f64 at 16 × 16; the library alone, the entry's overhead invisible), while
the CPU is 2.6–19× faster and the batched references 60–1800×. The batched
entry (`syevjBatched`/`sygvjBatched`, and the same for `potrf`/`trsm`) is
therefore **not planned now** — the per-slice loop stands, and the bench
records the price rather than a promise. Revisit only on a new owner ask.

**D15 — The mechanical-translation rule's open points are settled (owner,
2026-12-07).** The stricter `driver-translation-parity` draft (the rule
that the device twin's *text* follows the CPU's, not only its results) had
five open points; four are ruled: **OP-2** — the mechanical twin comes
first and must work, and improvements / device-only additions land as
*separate exception commits*, named explicitly (candidates: the
`potrf`/`trsm` builder flip — `trsm` already twins the CPU's flip, so it
needs none — and the batched/Jacobi special drivers the GPU has and the
CPU does not, which are additions, not translation rows); **OP-3** — the
row-major bridge's `n²` scratch and two launches are paid, and removing
the pay is a named exception; **OP-4** — shared test bodies are preferred,
and a problem with one goes to the maintainer rather than to a per-device
fork; **OP-5** — the scope stays CUDA-first and is widened when a HIP
backend lands. **OP-1** (the operand type of the seam: tensor operands as
in the draft vs the CPU's raw `*mut T, lda` vs a `Raw`-generic CPU seam
campaign) was explained to the owner for the call; the draft's §10
records the rulings and the three shapes. The draft stays unlanded until
OP-1 is ruled; then it installs as the policy, with the path-parity test
as the conformance gate and the committed routines' retrofit as its first
application.

**D16 — OP-1: the seam takes tensor operands; option C is rejected (owner,
2026-12-07).** The `driver-translation-parity` draft's last open point is
ruled: **shape A** — the device seam takes
`a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>` (the `lda` derived and
checked inside; 1-D outputs like `w` stay raw pointers), as the committed
`driver_syevd`/`driver_sygvd` already do. Shape B (the CPU's
`*mut T, lda: usize`) is rejected (the ordering guard would move to every
call site — the §11 trap-1 shape), and **shape C (a `Raw`-generic CPU seam)
is rejected**: it would force the seam signatures to agree across two
libraries whose eigensolver APIs genuinely differ — cuSOLVER's
`syevd`/`heevd`, the complex variants' extra real workspaces, the `X` API
against LAPACK's `dsyevd`/`zheevd` — buying text parity by hiding the
drift. The owner's principle, now in the rule: *"this mechanical
translation does not mean everything to be mechanical, but should be
functionality point-to-point"* — mechanical in text where the two
libraries' calls correspond, with the drift absorbed at the seam and every
real divergence declared (an exception patch per D15 or a new table row).
A HIP backend will be a **new translation file pair**, not a symlinked
twin, and option C is not applied for it. With OP-1 ruled, the rule is
installed in `rstsr-agents` (`skills/driver-translation-parity`); the
current CUDA tree is not yet R1/R2-conformant, so the rule governs new
translations and the retrofit of the committed routines, gated by the
path-parity test (§9). The retrofit landed 2026-12-07 (`rstsr` `961dd914`,
`rstsr-agents` `6685ef2`): the test exists and the tree is conformant.

**D17 — The n-D generalized `eigvalsh` fix is a cross-device change (owner,
2026-12-07).** The change (`e9c22d20`) is recorded as a decision of its own,
not only as a plan sentence: `blas_impl_eigvalsh_generalized_f` gains a
stacked `(a, b)` path, `eigvalsh_f` goes through it, and the built-in
generalized call gets the same n-D broadcast rule as `eigh`. It is
deliberately cross-device — every BLAS device runs the shared body, so the
fingerprint and per-slot parity cells move at once, not just CUDA's.
The `itype` error kind moves from `InvalidLayout` to `InvalidValue`, because
the CPU's generalized path already refuses an unsupported `itype` with
`InvalidValue` (`rstsr-linalg-traits/src/blas_impl/eigvalsh.rs:70`); the fix
makes the front door agree with the path it now calls. KML's generalized
`eigvalsh` is still 2-D only and skips the new cell (its
`tests/README.md`).

## Probe verdicts (2026-12-06, [`PROBES.md`](PROBES.md))

- P1: all four dtypes × {`syevd`, `syevj`, `sygvd` 1/2/3, `sygvj`} correct
  against NumPy; `w` ascending, unit columns; `lwork` independent of
  `jobz`/`uplo`/`itype`, ≈ 4.2 n² elements for `syevd`/`sygvd`, a 2²¹
  floor for `sygvd`; the query is a 17–57 ns host call that accepts null
  pointers.
- P2: failure states (above, D6).
- P3: **16/16 shared golden fingerprints pass** (max Δ 1.8e-11 vs 1e-8) —
  D8 stands, the shared body runs on CUDA unchanged. `syevd` accurate on a
  clustered spectrum; `syevj` not.
- P4: NULL guard verdict (above, D4).
- P5: `syevj` slower at every size (2.4×–18.6×; > 10 s at 4096); the calls
  block the host (308 µs per call at n = 16; a call behind a 1.4 ms memset
  holds the host 14.7 ms; the `X` API too); `syevd` f64 1024 = 46 ms vs
  71 ms on the 16-thread OpenBLAS CPU; f64 4096 = 1.47 s.
- P6: the row-major claim confirmed — D5 (B) stands.
- P7: `sygvd` overwrites `B`'s read triangle (the Cholesky factor);
  `jobz = 'V'` overwrites both triangles of `A` with `V`; `jobz = 'N'`
  destroys the read triangle (`syevj`: both).

## Pending

- **G0**: the owner's approval of [`PLAN.md`](PLAN.md); then implementation
  phase 1a. Commits in rstsr only on the owner's word (the plan's §9).
- The two shared test `mod.rs` files that `5cb15941` left unformatted
  (`func_f64/mod.rs`, `func_c64/mod.rs`: the `stack_tensor`/`stacked`
  re-export order) — fixed 2026-12-07; `cargo fmt --all -- --check` is
  clean over the workspace, symlinked bodies included.
- The shared-understanding confirmation that closes the grill, then
  `PLAN.md`.

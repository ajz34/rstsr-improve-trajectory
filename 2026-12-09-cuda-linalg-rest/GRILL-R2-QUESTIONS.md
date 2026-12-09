# Grill round 2 — the rest of the CUDA linalg surface

Agent-authored 2026-12-09. Round 1 was answered on screen; the answers are
transcribed below as agent-authored background (answers files are
user-owned, so no `GRILL-R1-ANSWERS.md` was created by the agent).

## Round-1 answers (verbatim / transcribed)

> **Q1**: "Okay, (a). In this round, only the strightforward ones.
> eig/eigvals is actually important, but deferred to future, not discuss
> anymore in this round."

> **Q7**: "I think since these tasks are mostly mechnical and similar way, I
> may prefer one long branch and PR; but can have multiple separated
> commits. So more in (b) shape."

> **Q2–Q6, Q8**: "All other decisions follow your recommendations."

### Settled by round 1

- **Scope.** The 16 reachable entry files / 17 API names, in this campaign:
  `lu`, `lu_factor`, `lu_solve`, `ldl`, `solve_general`, `solve_symmetric`,
  `inv`, `det`, `slogdet`, `matrix_power`, `qr`, `svd`, `svdvals`, `pinv`,
  `matrix_rank`, `matrix_norm`, `vector_norm`. `eig`/`eigvals` are deferred
  to a future round or campaign and are **not discussed further here**; the
  remaining 13 (`schur`, `lstsq`, the 11 matrix functions) stay declared
  absent.
- **Architecture.** Per-entry / per-routine twins stay. One addition: the
  normalized diff becomes a checked ratchet (design: R2 Q7).
- **BLAS wrappers.** `gemv`/`syhemm` stay absent with a reworded reason;
  `gemm` stays the matmul tier's.
- **Batched tier.** Out; the batched pointer-array entries are the named
  next campaign.
- **Absent entries.** Compile-time absence (no trait impl), `lib.rs`'s
  "Absent, and why" list is the declaration; no runtime stubs.
- **Acceptance bar.** Waves-1/eigh bar unchanged, plus a declared exception
  row + probe for every composition where the CPU has one library call.
- **Delivery.** **One long branch and one PR, with separated commits** (the
  W2/W3 grouping survives only as commit groups, not as separate PRs).
- **Record.** Repair the already-false corpus statements up front, fold the
  rest into the falsifying commit; extend the ratchet. `PLAN.md` next, and
  **G0 (owner's approval) before any code**.

Facts established since round 1 (verified in the tree):

- `lu_factor`'s **ref impl returns a host `Vec<usize>`**, but the *entry*
  result is already a device tensor (`LuFactorResult { piv: Tensor<usize> }`,
  `blas_impl/lu_factor.rs:87-112`) — so the CUDA twin's ref impl returns a
  device pivot tensor and the entry loses one `.into_dim()` conversion.
  A substitution row, not an API change.
- `getrf`/`sytrf` report `info > 0` for a **valid factor** with a zero pivot
  (singular but factorable); the CPU's `map_lapack_info` rule for them is
  "negative only" (`driver_impl/lapack/solve/getrf.rs:52-55`), while the
  device `InfoSlot::report` fails any nonzero (`linalg/info.rs:55-77`).
- `cusolverDnXsytrs` takes **`int64` pivots** while the legacy
  `cusolverDn{S,D,C,Z}sytrf` writes `int32` — the pair does not match.
- The CPU's `svd` default driver is `"gesdd"`; cuSOLVER has `gesvd`,
  `gesvdj`, `gesvdp`, `gesvdr` and no `gesdd`.

## Round 2

❓ **Q1** — **The pivot layer: device kernels, host round-trips, or per-entry
mixes?**

`getrf` writes its pivot array (`devIpiv`, base-1) on the device; the CPU's
pivot work is all host code — `lu_ipiv_to_perm` builds the 0-based
permutation (`ref_impl_blas.rs:2073`), `lu_solve` swaps rows with
`raw.swap` (`:2190`), `det`/`slogdet` read the parity (`:1954-1968`). Seven
entries touch it (`lu`, `lu_factor`, `lu_solve`, `det`, `slogdet`, `inv`,
`ldl`; `inv` only through the library's own use of the pivots).

Options: **(a)** a small device kernel family — `ipiv` → 0-based permutation,
apply a row permutation to a matrix, per-slice sign + `log|det|` from the
factors and pivots (~3–4 kernels, one launch per slice, no sync), declared as
device-only additions; **(b)** copy the `n`-int pivot array to the host per
slice and reuse the CPU's host code verbatim (one **sync per slice** — 1000
slices become 1000 serialized waits); **(c)** per-entry mixtures.

➡️ **(a).** (b) is the one thing the tier's async contract exists to avoid, and
its cost lands on exactly the batched-stack case the CPU device serves well.
The kernels are ports of host loops, not new algorithms.

---

❓ **Q2** — **`ldl`'s packed-factor split: device kernel, host round-trip, or
defer the entry?**

The CPU's `ldl` runs `sytrf` in place, then reads `ipiv` **on the host** and
splits the packed factor into a unit lower triangle, a block diagonal `d`
(1×1 and 2×2 blocks, complex/Hermitian included) and a permutation rebuilt
in reversed block order (`ref_impl_blas.rs:2402-2452`) — the largest host
post-processing of any entry in the campaign.

Options: **(a)** a device kernel reproducing the split (one thread per slice;
the hardest kernel of the campaign, but a port of the CPU code and covered by
`ldl`'s 11 shared tests); **(b)** D2H `ipiv` per slice, host split, upload the
three outputs (correct, but a sync and three copies per slice); **(c)** defer
`ldl` out of this campaign (15 entry files instead of 16) and handle it with
`solve_symmetric`/`sytrf` in a later round.

➡️ **(a), with (c) as the pre-agreed fallback**: if the probe against the CPU
split disagrees on the complex 2×2 blocks, `ldl` comes out of the campaign
and the reason is recorded. (b) contradicts the tier's contract for one entry.

---

❓ **Q3** — **`inv` without `getri`: which composition?**

The CPU's `inv` is `getrf` + `getri`; cuSOLVER has no `getri` (not in cudarc,
not exported). Options: **(a)** `getrf` + `getrs` with an identity right-hand
side (PyTorch's route; the identity is one `eye` on the device; the pivots
stay in the library's format); **(b)** `getrf` + `Xtrtri` on `L` and on `U`
plus two `matmul`s; **(c)** `getrf` + `n` triangular solves.

➡️ **(a).** Fewest calls, no new kernel, and the result is the same
`X = A⁻¹` the CPU's `getri` writes into the factor's buffer.

---

❓ **Q4** — **`svd`'s driver names: the CPU default `"gesdd"` does not exist on
the GPU.**

The CPU accepts `"gesvd"`/`"gesdd"` and defaults to `"gesdd"`
(`ref_impl_blas.rs:2029`). cuSOLVER has `gesvd` (legacy + `Xgesvd`),
`gesvdj`, `gesvdp`, `gesvdr`, and no `gesdd`. Options: **(a)** the CUDA twin's
default becomes `"gesvd"` when `driver` is `None`, and an explicit
`"gesdd"` is refused with `InvalidValue` (the `eigh` `"ev"`/`"gv"` policy:
no silent algorithm substitution); **(b)** map `"gesdd"` → `"gesvd"` silently
and keep the default name; **(c)** also accept `"gesvdj"`/`"gesvdp"` as
device-only driver names this campaign.

➡️ **(a).** `rt::svd(a)` still works out of the box; only an explicit
`"gesdd"` fails, loudly and in the CPU's own `InvalidValue` shape. (c) is the
Jacobi-class addition the eigh round deferred to the batched campaign.

---

❓ **Q5** — **The info rule for `getrf`/`sytrf`: reintroduce `InfoRule`?**

A zero pivot is a **valid factor** with `info > 0`; the CPU maps it with a
"negative only" rule, the device reports any nonzero as a failure — so `lu`
of a singular matrix would be poisoned (NaN-filled) even though LAPACK
returned usable factors. `InfoRule` was dropped in O6/D54 when it had no
producer, with the note "the rule comes back with `getrf`, if ever".
Options: **(a)** reintroduce `InfoRule { AnyNonzero, NegativeOnly }` as an
argument of `InfoSlot::new_f`/`report`; **(b)** a per-routine `bool`;
**(c)** keep any-nonzero and accept that `lu` fails on singular matrices.

➡️ **(a).** It is the CPU's `map_lapack_info` rule in one enum, and it replaces
a comment that already predicts its own return.

---

❓ **Q6** — **Legacy API or the 64-bit `X` API as the default route?**

Both are bound for the new routines (`getrf`/`getrs`, `sytrf`, `geqrf`,
`orgqr`, `gesvd` legacy; `Xgetrf`/`Xgetrs`/`Xsytrf`/`Xsytrs`/`Xgeqrf`/
`Xgesvd`/`Xgesvdp`/`Xgesv` in 64-bit form). The CPU's translations are of the
Fortran calls — `blas_int`, `i32` dims, raw pointers, `rwork`/`superb` — i.e.
the legacy shape. The `X` API brings `i64` dims, `cudaDataType`/
`computeType`, and host **and** device workspaces; the wave-1 probe found
f64 emulation engages only through `X`.
Options: **(a)** legacy wherever it is bound, `X` only where the legacy form
is absent (`Xgeev` later, `Xsytrs` in the `sysv` composition); **(b)** `X`
for all new routines (one machine-layer shape, 64-bit, emulation-capable,
but the twin stops being a line-for-line Fortran translation); **(c)** per
routine.

➡️ **(a).** The twin's contract is text parity with the Fortran thunk; `X`
adds a second shape (params, datatypes, host workspace) to every translation
for no behavior change. The emulation opt-in stays deferred, as the wave-1
probe recorded.

---

❓ **Q7** — **The statement-parity ratchet: how is "differs only in the declared
rows" checked?**

Today `test_path_parity.rs` checks **file existence only**; the statement
parity is a manual normalized diff. With 15 entries and ~8 translations
landing, the manual diff is the review bottleneck and the rule can drift
silently. Options: **(a)** a Rust integration test that reads the CPU source
and the device twin, applies a declared normalization table (the executable
form of the skill's §5 rows), and fails on an unlisted difference — the same
relative-path pattern the existing path test already uses; **(b)** a Python
script under `crates-device/rstsr-cuda/scripts/` run by hand/CI; **(c)** keep
it manual.

➡️ **(a), scoped to the `internal_run` body per routine**, with an opt-out list
that starts empty and grows only by a declared reason. The comparison must be
on statement sequences after erasing the declared rows (the twins legitimately
differ in types and bounds), not raw text; a coarse first cut that catches
dropped/added statements is worth more than a perfect one that lands next
year.

---

❓ **Q8** — **Repair the already-false corpus statements now?**

Seven statements are false at HEAD, independent of this campaign:

1. PAR §5 row N: "`pack_r2c`/`unpack_c2r` over `[nrow, ncol]` … the kernel is
   already general; the bridge wrapper takes the shape" — both are
   **square-only** (`linalg/layout.rs:69-115`).
2. PAR §5 row I′: "`Guard::Zero` / `Guard::NonNegative` passed with the
   slot" — no `Guard` type exists (this campaign's Q5 creates the concept).
3. PAR:374-388: "a path listed twice fails the test" — nothing checks
   duplicates.
4. PAR:107-108: draws `rstsr-blas-traits/driver_impl/mod.rs` "(symlinked)" —
   no such file.
5. ADR §4: attributes `"ev"`/`"evj"` to `eig` and `"gv"`/`"gvj"` to
   `eigvals` — only `eigh` has driver arms; `svd` has its own set.
6. CU §7: "the `_work` tiers are `pub(crate)`, an integration test cannot
   reach them" — they are `pub`.
7. `rules/testing.md`: "CUDA conformance will land here" plus the BLAS-device
   symlink/`tests_driver_impl` requirement the non-BLAS device does not
   follow — the CUDA shape is not written down.

Options: **(a)** all seven in one `rstsr-agents` commit before any code;
**(b)** only the ones a reader would act on (1–3), fold the rest; **(c)** fold
all into the campaign.

➡️ **(a).** They mislead the next agent before this campaign reaches them, and
the repair is small.

## Held for round 3

- **`solve_symmetric`'s route** (`sysv`): legacy `sytrf` + `int32`→`int64`
  conversion + `Xsytrs`, versus the `X` pair — depends on Q6.
- **`lu_solve`'s route**: the CPU's twin (`trsm` + a row-permutation kernel)
  versus the library's `getrs` — depends on Q1.
- **`det`/`slogdet`'s per-slice value production** — depends on Q1.
- **The non-square bridge**: generalize the existing square-only
  `pack_r2c`/`unpack_c2r` (touching the eigensolver path) or add a second
  general wrapper (a new file with two callers).

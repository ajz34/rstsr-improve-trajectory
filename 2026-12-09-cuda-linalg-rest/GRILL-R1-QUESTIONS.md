# Grill round 1 — the rest of the CUDA linalg surface

Agent-authored 2026-12-09. Facts inline; the full context is in
[`GRILL-INIT-PROMPT.md`](GRILL-INIT-PROMPT.md). Answers are the owner's:
either on screen (transcribed into the next round's file) or by editing a
`GRILL-R1-ANSWERS.md` the owner creates. "yes" accepts the recommendation.

## Round 1 — the top of the tree

❓ **Q1** — **The campaign's target set: what is "the rest"?**

31 of the 37 CPU linalg entry files are absent on CUDA. Of them:

- **16 files / 17 API names are reachable** by translation or composition:
  `lu`, `lu_factor`, `lu_solve`, `ldl`, `solve_general`, `solve_symmetric`,
  `inv`, `det`, `slogdet`, `matrix_power` (getrf / gesv / sytrf group) and
  `qr`, `svd`, `svdvals`, `pinv`, `matrix_rank`, `matrix_norm`,
  `vector_norm` (geqrf / gesvd group).
- **2 more are reachable through the 64-bit API**: `eig`, `eigvals` via
  `cusolverDnXgeev` — bound in cudarc 0.19.10, standard problem only (the
  generalized `ggev` is not exported by cuSOLVER, and the CPU's `eig` body
  needs a rewrite for the dtype-branching and host complex assembly).
- **13 have no GPU route**: `schur`, `lstsq` (`gelsd` absent; `gels` is a
  different contract), and the 11 matrix functions (`expm`, `logm`, `sqrtm`,
  `funm`, `fractional_matrix_power`, `sinm`, `cosm`, `tanm`, `sinhm`,
  `coshm`, `tanhm` — six of them need Schur + `trsyl`, and even `expm`'s CPU
  route is a host Padé kernel with `gesv`, not a translation).

Options: **(a)** the reachable 16, with eig deferred to a wave behind its own
grill and everything else declared absent; **(b)** the reachable 16 plus
`eig`/`eigvals` via `Xgeev` in the same campaign; **(c)** all 31 with a
device-only route invented for `lstsq`/`schur`/matrix functions.

➡️ **(a).** It is the set where the CPU implementation is the reference and the
GPU library has the routine; (b) is a real need but a different API shape
(64-bit, `dataType`/`computeType`, no generalized form) and deserves its own
grill; (c) would replace "translation" with "new algorithm" for 13 entries
and break the parity rule this corpus is built on.

---

❓ **Q2** — **Architecture: per-entry twins as now, or device-generic entries?**

Today the CUDA tier duplicates the CPU text: builder + `_work`/driver
translation + ref impl + entry, each a twin of the CPU's, gated by two
skills. For 16 entries that is ~6–8k lines to write and review. The
alternative is to make `rstsr-linalg-traits/src/blas_impl/*` generic over the
device (`B: <driver traits>`), so one body serves every device. It was
rejected in wave 1 (D1/D38: `BlasDriverBaseAPI` pins `Raw = Vec<T>` and the
rayon device; D16 then ruled the driver seam takes *tensor* operands, which a
CPU raw-pointer trait cannot express), and it would mean touching all six CPU
device crates and re-running their 405 shared tests. It would not remove the
per-routine CUDA translation — only the entry/ref-impl duplication.

Options: **(a)** keep the twin rule for this campaign; **(b)** reopen (a
cross-device entry layer, CPU retrofit included); **(c)** hybrid: twins for
driver-bound entries, a shared device-generic body for the pure compositions
(`vector_norm`, `matrix_norm` without the SVD orders, `matrix_power` for
n ≥ 0).

➡️ **(a), with one edit that makes the rule checkable.** The twin text is
mechanical; the cost is in the translation and the tests, which (b) does not
remove. (b) risks the six CPU conformance suites and reverses two rulings
made a week ago for a saving this campaign does not need. The edit: replace
the prose "normalized diff against the CPU file" with a checked
`scripts/twin_check.py` (strip the declared substitution rows, diff, fail on
an unlisted difference) so the rule is a ratchet instead of a promise. (c) is
worth revisiting only if a fourth backend appears.

---

❓ **Q3** — **The BLAS wrappers: `gemv` and `syhemm`?**

`test_path_parity.rs` lists `src/blas2/gemv.rs` and `src/blas3/syhemm.rs` as
declared gaps, and `gemm` as "expressed elsewhere" (the matmul tier). cuBLAS
bindings exist for all three. No in-tree caller uses the `GEMV_` /
`SYHEMM_` builders on any device — they are public API surface with no consumer.

Options: **(a)** keep them absent, reworded ("no caller; the matmul tier
serves GEMM"); **(b)** translate them for completeness (2 builders + 2
driver files + conformance bodies, ~2 days, no rstsr function uses them);
**(c)** translate only when a caller appears.

➡️ **(a)** (equivalently (c) in effect). "The rest of the BLAS wrappers" that
matters is `gemm`, and it is already there. If you want the BLAS-2/3 builder
surface complete for API symmetry, (b) is cheap but must be stated as
completeness, not function.

---

❓ **Q4** — **The batched small-matrix tier: in or out?**

D14 (2026-12-07) settled "small-matrix stacks are out of scope"; the per-slice
loop stands (16–22 µs of host per matrix; batched references 68–1800×
faster). "The rest of the wrappers" could also mean the pointer-array
entries (`potrfBatched`, `getrfBatched`/`getrsBatched`, `trsmBatched`,
`syevjBatched`, `gesvdjBatched`, `gesvdaStridedBatched`) — device-only routes
with no CPU counterpart.

Options: **(a)** out of this campaign (D14 stands), recorded as the next
campaign; **(b)** in, as its own wave behind its own grill; **(c)** in, now.

➡️ **(a)** now, **(b)** as the named next campaign. It changes entry semantics
(a device-only dispatch inside an entry the CPU implements as a loop) and
needs its own measurements; mixing it here would blur the parity bar.

---

❓ **Q5** — **How does an absent entry fail?**

Today `rt::linalg::lu(a)` on CUDA is a **compile error**: `LuAPI<DeviceCuda>`
is not implemented, and `lib.rs`'s "Absent, and why" list declares it. The
alternative is to implement the trait and raise `UnImplemented` at runtime,
so platform-generic code compiles everywhere and fails only when called.

Options: **(a)** keep compile-time absence; **(b)** implement the trait with a
runtime refusal for every blocked entry; **(c)** mixed (runtime refusal only
for the entries that are implemented-but-partially-unavailable, as the CPU
already does for `eigh` subsets).

➡️ **(a).** A missing trait impl is the honest signal and the one the crate
already documents; (b) turns a compile-time certainty into a runtime surprise
and adds 13 stub impls to keep in sync. (c) is already the policy for the
implemented-but-limited cases.

---

❓ **Q6** — **The acceptance bar per routine and per entry**

Proposed, unchanged from waves 1 and eigh: (i) the mechanical twin with a
normalized diff; (ii) the shared conformance bodies symlinked for f64 and c64
(plus a hook where a body needs a device-specific oracle), no tolerance or
fingerprint change without your word; (iii) CUDA-specific contracts in
`tests/entry_develop/test_linalg_{builders,entries}.rs` (layout cells, zero
size, the info contract, the failing-slice index, the ownership witness under
`--features alloc_trace`); (iv) probes before the first call of a new library
routine; (v) a criterion bench for each wave's headline entries against
PyTorch/CuPy/CPU; (vi) the docs and the ratchet updated in the same commit.

➡️ **Yes, unchanged.** The only addition I propose is that a routine whose GPU
route is a *composition* where the CPU has one call (`inv` = getrf+getrs(I),
`solve_symmetric` = sytrf+Xsytrs, `svd` default naming) carries a declared
exception row and a probe, rather than being shoehorned into the
substitution table.

---

❓ **Q7** — **Waves, branches and PRs**

Two dependency groups: **W2** = getrf/gesv/sytrf + the solve/LU/det/inv
family (10 entry files), **W3** = geqrf/orgqr/gesvd + QR/SVD/norm family
(6 entry files, and the `pack_r2c`/`unpack_c2r` bridge must go non-square and
multi-output). They share `lib.rs`, `linalg/doc.md`, `test_path_parity.rs`
and `linalg/info.rs`, so parallel branches would conflict.

Options: **(a)** two branches off `main`, W3 stacked on W2, one PR each,
reviewed/merged in order; **(b)** one long branch, one PR for all 16;
**(c)** W2 and W3 as independent PRs off `main`, conflicts resolved at merge.

➡️ **(a).** Each PR is reviewable (10 and 6 entries), W3 inherits W2's
infrastructure, and the stacked branch keeps the shared files linear.

---

❓ **Q8** — **Record, corpus repair and the plan gate**

The decision corpus must move with the code: the ADR's completed-criteria
sentence, the two skills' closed lists (output count, reporting entries,
substitution rows for `ipiv`, `tau`, `rwork`, `superb`, multi-write-back),
the coverage counts, and `rules/testing.md`'s CUDA rows. Some statements are
**already false** today (PAR says `pack_r2c` already takes `[nrow, ncol]` —
it is square-only; ADR attributes `"ev"`/`"gv"` driver names to `eig`;
CU says the `_work` tiers are `pub(crate)` — they are `pub`; PAR says
duplicate `UNIMPLEMENTED` rows fail a test — nothing checks duplicates).

Options: **(a)** repair the already-false statements in one commit up front,
fold the rest into the wave that falsifies them, and extend the ratchet to
entry twins + duplicates as part of this campaign; **(b)** one big corpus
rewrite at the end of the campaign; **(c)** leave the corpus alone until
after the PRs.

➡️ **(a).** Prose that is wrong at HEAD misleads the next agent before it is
falsified by this campaign. And per the wave-1 protocol: after these rounds
the agent writes `PLAN.md` (phases, gates, commit plan) and **waits for G0
(your approval) before writing code**.

---
name: cuda-eigh-prediscussion
description: 2026-12-06 grill for eigh/eigvalsh on CUDA in 2026-12-06-cuda-eigh/ - D1-D11 settled (eigh family only, eig deferred; "ev"/"gv" refused + "evj"/"gvj" as device-only Jacobi arms and builder twins, no Jacobi knobs, uplo flip + one in-place conjugate-transpose of V for row-major slices, info contract over every output, subset fields twinned, CPU fingerprints kept, bounded probes P1-P7 then bench, docs folded into the unlanded skill/ADR drafts); CPU subset-refusal fix committed as c513d2eb on 261203/cuda-linalg-w1; grill CLOSED; PLAN.md written; gate G0 (plan approval) pending
metadata:
  type: project
---

Owner's prompt (verbatim in `GRILL-INIT-PROMPT.md`): plan the next linalg
function eig/eigh on the same rstsr branch, new trajectory directory; it has
a `T::Real` output; drop `syev` if CUDA lacks it but introduce the Jacobi
driver CUDA has and the CPU lacks; also do the generalized problem, write a
binding if none exists.

Facts settled by three surveys (`FACTS-*.md` in the task dir, commit
`9f09be4`): every eigh routine is already bound in cudarc (see
`cusolver-eigensolver-bindings`) — no hand-written binding; the CPU driver
is a `&'static str` (`"ev"|"evd"`, `"gv"|"gvd"`, defaults `"evd"`/`"gvd"`,
unknown → `InvalidValue` via `_ => rstsr_invalid!(driver)`), dispatched in
`rstsr-linalg-traits/src/ref_impl_blas.rs:110-157`; `EighArgs_` accepts and
silently discards `subset_by_index`/`subset_by_value` (latent CPU API bug,
flagged as a separate ticket in Q6); generalized `eigvalsh` is 2-D only,
generalized `eigh` n-dim with broadcast and fresh `w`/`v` stacks; `w` is
`empty_f` (uninitialized) in every builder; the CUDA poison kernel fills
ONE 2-D `T` view (`InfoSlot::report`) — eigh has `w` (1-D real) + `v`;
shared bodies `func_{f64,c64}/{eigh,eigvalsh}.rs` + c64 `generalized_eigh.rs`
exist and need no hook, fingerprints absolute (`v.abs()`), no driver/zero/
non-contiguous cells; the CPU `eig` path is full of host reads and bound on
`BlasDriverBaseAPI` — not twinnable, hence deferred (Q1).

Rounds 2-3 (2026-12-06, on screen): Q10 = (B) the `potrf`-style uplo flip
+ one in-place conjugate-transpose of V on a row-major buffer (recorded
deviation; fallback (A) pack if probe P6 fails); `potrf` audit: the
committed twin is line-for-line the CPU builder (the flip is the CPU's own
line) — no change. Q11: the owner first thought the 2-D EighArgs overload
already served subsets; the source says the fields are only defined and
then discarded (ref_impl_blas.rs:117) — owner: "Okay. Refuse now. A small
CPU commit. We fix this in future, but not in this round." → COMMITTED in
rstsr as `c513d2eb` on `261203/cuda-linalg-w1` (UnImplemented refusal in
the shared ref impl + `test_eigh_subset_refused` + docstring; OpenBLAS
eigh 7/7, MKL green, BLIS/KML/AOCL check, clippy clean). Probes (PROBES.md): 16/16 shared fingerprints PASS; row-major V^T/V^H
claim confirmed (D5 B stands); params=NULL segfaults on the call (RAII
SyevjInfo would be mandatory); unbatched syevj dominated by syevd (2.4-
18.6x slower, less accurate) -> D3 REVERSED by the owner ("No jacobi
driver now"; Jacobi belongs to the later batched wave, syevjBatched);
cuSOLVER eigensolver calls BLOCK THE HOST (308 us per call at n=16, X API
too) -> D12: keep the uniform info contract anyway. GRILL CLOSED 2026-12-06
(D13): PLAN.md written, gate G0 (owner's approval) pending; the owner's
test rule: shared fingerprint bodies on CUDA via symlinks, else a parity
subset with the BLAS golden values. Decisions D1-D13 in `DECISIONS.md`.
Found, not fixed: two shared test mod.rs files unformatted since 5cb15941
(see cargo-fmt-shared-test-bodies).

Execution (2026-12-06): R6 fixed in the rstsr tree (n-dim generalized
`eigvalsh` in the shared template, `c513d2eb`'s sibling; KML deliberately
left on its own 2-D copy) and COMMITTED as `e9c22d20` on the owner's word
("Commit and proceed"). Phases 1a+1b are in the working tree, uncommitted:
`kernels/transpose.rs` (`transpose_conj_in_place`, in-crate numeric test),
rank-generic `info::report` + poison geometry, `cusolver_wrap/flags.rs`
(`jobz`, `itype`), `linalg/lapack_eigh/{syevd,sygvd}.rs`. Phase-1b tests
in `tests/entry_develop/test_linalg_builders.rs`: 7 new cells, all green;
221/221 entry_develop, 35/35 the shared `entry_linalg_cuda`, clippy
`--all-targets --features alloc_trace -D warnings`, rustfmt. 1a+1b land as
one commit (1a alone leaves 4 dead-code warnings). Wait for the owner's
word before the rstsr commit.

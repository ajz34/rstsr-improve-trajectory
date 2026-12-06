---
name: cuda-eigh-prediscussion
description: 2026-12-06 pre-grill state for eigh/eigvalsh on CUDA in 2026-12-06-cuda-eigh/ - round 1 issued (9 questions: eigh family only with eig deferred, "ev"/"gv" refused + "evj"/"gvj" as device-only Jacobi arms and builder twins, no Jacobi knobs, uplo flip + one in-place conjugate-transpose of V for row-major slices, info contract over every output, subset fields twinned, CPU fingerprints kept, bounded probes P1-P7 then bench, docs folded into the unlanded skill/ADR drafts); nothing decided, rstsr untouched at 4131f5c5 on 261203/cuda-linalg-w1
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

Open after round 1: everything (the owner answers in
`GRILL-R1-ANSWERS.md`). Round 2 will likely need: the probe results
(P3 fingerprint parity, P4 `params = NULL`, P6 the V^T claim), the
`syevjInfo` guard vs NULL, and the fused multi-output poison kernel.

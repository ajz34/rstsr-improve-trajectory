---
name: translate-from-source-not-notes
description: When asked for a mechanical/line-for-line translation, diff the translation against the SOURCE, never against a summary of it — two defects in the CUDA TRSM_/POTRF_ twins came from lines my own context summary had "simplified" (a dropped conditional uplo flip; a get_output_order argument moved to another parameter). One-minute check — a normalized diff of both bodies per function; and a construction oracle beats a hand-indexed residual.
metadata:
  type: feedback
---

Owner's standing direction for CUDA linalg (D35): *"mechanical
translation from openblas implementation … Current code seems to need
great motivation from yourself, not mechanical."*

What went wrong (2026-12-04, phase 3b): after a context compaction I
translated `TRSM_`/`POTRF_` from my own summary of the CPU code. The
summary was wrong twice: it omitted the row arm's conditional
`let uplo = if transa_new != transa { uplo.flip() } else { uplo };`
(8 of 16 layout cells silently wrong, the other 8 right), and it recorded
`get_output_order(&[Some(..)], &[], ..)` where the source has
`get_output_order(&[], &[..], ..)` (equivalent for one tuple, but not
the translation). A third slip, an inverted assert message, was in the
same class.

The check that catches this class in under a minute — diff the two bodies
with the noise normalized away:

    norm() { grep -v '^\s*$' | grep -v '^\s*//' | sed -E 's/DeviceCuda/B/g; s/CudaBlasFloat/BlasFloat/g; s/^[[:space:]]+//; s/[[:space:]]+/ /g'; }
    diff <(awk '/^pub fn flip_trans/,/^}/' CPU_FILE | norm) \
         <(awk '/^pub\(crate\) fn flip_trans/,/^}/' TWIN_FILE | norm)

Do it per function (`run`, `internal_run`, each helper) **before** writing
any test: a failing test then means the test, not the translation. In the
same session the hand-written oracle was wrong four times first
(storage-order-unaware upload of `.f()` data; a reference reading the
triangle `trsm` ignores; `a / r * c` operator precedence). The form that
ended the loop: a construction oracle — pick a lower well-conditioned
`A` and the solution `X`, form `B = op(A)·X` (or `X·op(A)`) on the host,
upload storage-order-aware, compare `X`; `potrf` by reconstruction.

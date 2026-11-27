---
name: rstsr-tril-triu-fcontig-slowpath
description: "rstsr tril/triu fast path only covers c-contig layouts (0.11 ms/1024²); f-prefer layouts take the generic masked path (3.2 ms) — the whole col-major-vs-row-major cholesky gap; dpotrf itself is symmetric (raw 'U' 1.9 ms both, f-contig native even faster)"
metadata:
  type: reference
---

# tril/triu f-contig slow path (found 2026-11-27, cho campaign)

Timing cholesky 1024² per device order showed col-major 5.5 ms vs row-major
2.2 ms AFTER the POTRF zero-copy flip. Piece-by-piece probe
(`2026-11-27-blas-cho-factor-solve/bench`, "piece-by-piece probe" commit):

- `dpotrf('U')` driver call: 1.9 ms raw, ~2 ms via the builder — **identical
  on both device orders**; on the col device the native f-contig buffer is
  *faster* (1.89 vs 2.74 ms for the same 'U' call).
- entry `into_contig_f` conversion: 0.1 ms — irrelevant.
- **`tril` / `triu` on the result: c-contig 0.11 ms, f-contig 3.2 ms** —
  the entire gap. The fast path requires c-contig (contiguous row runs);
  f-prefer layouts take the generic per-element masked path. Layout-keyed,
  not function-keyed (triu/c is as fast as tril/c).

Consequence: `cholesky` / `cho_factor(clean=true)` on col-major devices (and
every `tril`/`triu` user holding f-contig data) pays ~3 ms per 1024² call.
Follow-up candidate: per-column contiguous runs for f-prefer layouts, or
routing the zeroing through the parallel assign family. Also worth checking
`cho_solve`'s smaller row/col gap (2.9 vs 4.0 ms, no zeroing involved — TRSM
kernel asymmetries).

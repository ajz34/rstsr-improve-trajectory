# 2026-12-06 — `eigh` / `eigvalsh` on CUDA: pre-grill

**Status (2026-12-07, 14:40): phase 5 (bench) done and committed (`fb8a6ee`) — the single-matrix entries at parity with PyTorch/CuPy and 1.4–5.8× ahead of the 16-thread CPU from n = 1024, behind at 256; the stacks host-bound at the library call (CPU 2.6–19× faster, batched references 60–1800×) — the owner then put small-matrix stacks out of scope for now (D14, recorded in `DECISIONS.md`). The skills landed in `rstsr-agents` on the owner's go — `skills/cuda-linalg-translation/`, `skills/driver-translation-parity/` + `adr/adr-0013-cuda-linalg-tier.md` (the eigensolver wave merged into the record's body, not an amendment) + the README index — committed as `dd9d2ad` on the new branch `261207/cuda-linalg-tier`, nothing pushed. The parity rule's OP-1…OP-5 are ruled (D15/D16: OP-1 shape A, tensor operands; mechanical in text, point-to-point in functionality); the committed routines' retrofit is its first application. Next: the owner's commit word for `rstsr-agents`, the PRs, and nothing else. The rstsr tree is clean at `9be5c755`.** *(Earlier, 13:25: phase 3 (the shared bodies via per-file symlinks) done in the rstsr working tree, uncommitted — `entry_linalg_cuda` 35 → 47, G4 passed, the six previously unverified c64 `generalized_eigh` fingerprint cells pass at the BLAS devices' goldens (R1 closed); docs updated. Next: phase 4 (docs).)* *(Earlier, 2026-12-06, 21:30: D5 (B) reversed by the owner's parity challenge → the LAPACKE-like pack bridge landed in the rstsr working tree ([`DECISIONS.md`](DECISIONS.md) D5 revised, [`PROBES.md`](PROBES.md) P9); phases 1a+1b committed as `69c22785`; the bridge + phase 2 + the CPU notes COMMITTED 2026-12-07 as `17b43e68`, `08f0d470`, `9c3b5c09` (nothing pushed). The mechanical-translation rule (stricter than parity) is drafted, not implemented: `skill-draft/`.)* *(Earlier: 2026-12-06, 18:30: grill CLOSED (round 4 confirmed); [`PLAN.md`](PLAN.md) written — awaiting gate G0 (the owner's approval).)* Decisions D1–D13 in [`DECISIONS.md`](DECISIONS.md) (D3 reversed on the probe: no Jacobi driver in this wave; D7 committed in rstsr as `c513d2eb`); probe verdicts in [`PROBES.md`](PROBES.md): 16/16 shared fingerprints pass on cuSOLVER, the row-major claim of D5 confirmed, `params = NULL` segfaults, the unbatched `syevj` dominated by `syevd`, the cuSOLVER eigensolver calls block the host. Decisions D1–D11 in [`DECISIONS.md`](DECISIONS.md) (D7 committed in rstsr as `c513d2eb`); probe verdicts in [`PROBES.md`](PROBES.md): 16/16 shared fingerprints pass on cuSOLVER, the row-major claim of D5 is confirmed, `params = NULL` segfaults (RAII guard), the unbatched `syevj` is dominated by `syevd`, and the cuSOLVER eigensolver calls block the host. All grill questions are settled ([`DECISIONS.md`](DECISIONS.md), D1–D11); what remains is the probe verdicts (P3 fingerprints, P4 `params = NULL`, P6 the `Vᵀ` claim behind D5) and the shared-understanding confirmation that closes the grill, then `PLAN.md`. Round 1
settled the scope (`eigh`/`eigvalsh` only, `eig` deferred), the driver
surface (`"ev"`/`"gv"` refused, `"evj"`/`"gvj"` as device-only Jacobi
arms), no Jacobi knobs, the per-output info contract, tests, bounded
probes + bench, docs. Round 2 ([`GRILL-R2-QUESTIONS.md`](GRILL-R2-QUESTIONS.md))
carries the `potrf` audit the owner asked for (a line-for-line twin, no
deviation) and two open questions: the row-major route of the `syevd`
twins (Q10) and the CPU fix for the discarded subset fields (Q11). Probes
P1–P7 are running ([`PROBES.md`](PROBES.md) when done). Nothing
implemented, rstsr untouched. The purpose of this
directory is to reach a shared understanding of the next CUDA linalg
function — the Hermitian eigenproblem, standard and generalized — and then
plan its implementation as a twin of the CPU `eigh`/`eigvalsh` code.

| file | what it is |
|---|---|
| [`GRILL-INIT-PROMPT.md`](GRILL-INIT-PROMPT.md) | the owner's prompt that started the grill, verbatim |
| [`GRILL-R1-QUESTIONS.md`](GRILL-R1-QUESTIONS.md) | round 1: the fact base inline + 9 questions with recommendations — answered 2026-12-06 (Q1, Q4, Q6 with remarks; the rest as recommended) |
| [`GRILL-R2-QUESTIONS.md`](GRILL-R2-QUESTIONS.md) | round 2: the `potrf` audit, the row-major route (Q10 = B, settled), the CPU subset fix (Q11) — answered 2026-12-06 |
| [`GRILL-R3-QUESTIONS.md`](GRILL-R3-QUESTIONS.md) | round 3: Q11 re-asked with the source checked — no overload serves a subset today; F1 refuse now vs F3 implement in the 2-D form |
| [`GRILL-R4-QUESTIONS.md`](GRILL-R4-QUESTIONS.md) | round 4: the probe verdicts; Q12 the Jacobi drivers (reverse D3?), Q13 the info policy, Q14 the closing confirmation |
| [`DECISIONS.md`](DECISIONS.md) | what the grill settled (D1–D11) with the owner's words, the probe verdicts, what is pending |
| [`PLAN.md`](PLAN.md) | the plan: phases 1a–6, the builder/entry design, the shared-body rule, the commit plan, gates, risks, definition of done, the gate log |
| [`PROBES.md`](PROBES.md) / [`probes/`](probes/) | probes P1–P7: the report, the crate (direct cudarc), the raw outputs (`probes/outputs/`) |
| [`phase-3-shared-body.patch`](phase-3-shared-body.patch) | the phase-3 diff against `d29232be` (five symlinks, the two `mod.rs` hook lists, `tests/README.md`, `lib.rs`), kept here while uncommitted in rstsr |
| [`phase-4-docs.patch`](phase-4-docs.patch) | the phase-4 diff against `c9288b1d` (the rstsr docs: `linalg/doc.md`, `lib.rs`, `cusolver_wrap/doc.md`), kept here while uncommitted in rstsr |
| [`FACTS-cpu-eigh-surface.md`](FACTS-cpu-eigh-surface.md) | the CPU `eigh`/`eigvalsh`/`eig`/`eigvals` surface: traits, `EighArgs_`, the string drivers, the `SYEVD_`/`SYGVD_` builders, the shared conformance bodies, faer |
| [`FACTS-cuda-tier-state.md`](FACTS-cuda-tier-state.md) | the CUDA linalg tier as it stands: the `potrf` twin, `cusolver_wrap`, `T::Real` on the device, the entries, the info contract, the tests, the declared gaps |
| [`FACTS-cudarc-cusolver-bindings.md`](FACTS-cudarc-cusolver-bindings.md) | the cudarc 0.19.10 cuSOLVER eigensolver bindings (bound/not bound, exact signatures, the `SyevjInfo` API), the installed toolkit headers, the runtime symbols, the symbol-resolution mechanics |

## Headline facts (2026-12-06)

- Every routine `eigh` needs is **already bound** in cudarc 0.19.10:
  `syevd`/`syevj`/`sygvd`/`sygvj` (+`_bufferSize`) for f32/f64/c32/c64 —
  the complex names carry the `he` stem (`Cheevd`, `Zhegvj`, …) — plus
  the `SyevjInfo` create/destroy/setters and the `jobz`/`itype` enums;
  the loaded runtime (cuSOLVER 12.2.0.1, CUDA 13.2) exports them all. No
  hand-written binding is required.
- Not available: plain `syev`/`sygv` (the CPU's `"ev"`/`"gv"` drivers),
  and any non-symmetric generalized eigensolver (`Xggev` is neither bound
  nor exported). `Xgeev` (non-symmetric standard) is bound — a different
  API shape, deferred to its own wave.
- The CPU driver option is a `&'static str` (`"ev"|"evd"`, `"gv"|"gvd"`;
  defaults `"evd"`/`"gvd"`), dispatched in `ref_impl_eigh_simple_f`; the
  Jacobi driver would be two new device-only arms (`"evj"`, `"gvj"`).
- Two things the wave-1 contract does not cover yet, both raised in
  round 1: `eigh` has an output in `T::Real` (`w`, 1-D, allocated
  uninitialized) and a second output `v` — the poison kernel NaN-fills one
  2-D `T` view today; and a row-major slice served by `uplo.flip()` makes
  the library write `Vᵀ`/`Vᴴ` into the buffer, so `eigh` needs one
  in-place conjugate-transpose that `potrf` never needed (`eigvalsh`
  stays zero-copy).

## Numbers (probe P5, 2026-12-06; min-of-3 host-synced wall time)

| case | cuSOLVER `syevd` | cuSOLVER `syevj` | CuPy / PyTorch `eigh` | CPU OpenBLAS (16 threads) |
|---|---|---|---|---|
| f64 n = 16 / 64 / 256 / 1024 / 4096 | 0.34 / 1.32 / 6.31 / 46.4 ms / 1.47 s | 0.84 / 4.65 / 37.7 / 541 ms / > 10 s | 46.8 / 47.1 ms at 1024; 1491 / 1493 ms at 4096 | 71 ms at 1024 |
| f32 n = 16 / 1024 / 4096 | 0.08 / 10.1 ms / 275 ms | 0.18 / 39.5 ms / > 10 s | — | — |
| c64 n = 1024 | 105 ms | 1954 ms | — | — |

The calls block the host (legacy and `X` API): 308 µs per call at n = 16
whatever the queue holds, so a stack of small matrices is library-bound at
≈ 0.3 ms per matrix (f64) — the entry's own cost is invisible there.

## Numbers (phase 5, 2026-12-07; the entries, criterion medians)

Full tables: [`bench/results/run-2026-12-07/summary.md`](bench/results/run-2026-12-07/summary.md);
the harness and its protocol are in [`bench/README.md`](bench/README.md).

| case (view input) | CUDA | CPU OpenBLAS 16t | PyTorch | CPU/CUDA |
|---|---|---|---|---|
| `eigh` f32 n = 256 / 1024 / 4096 | 1.39 / 10.8 / 281 ms | 1.75 / 62 / 1410 ms | 1.4 / 10.3 / 283 ms | 1.25× / 5.75× / 5.04× |
| `eigh` f64 n = 256 / 1024 / 4096 | 6.29 / 46.8 / 1490 ms | 2.89 / 67.2 / 2190 ms | 6.24 / 45.8 / 1450 ms | 0.46× / 1.44× / 1.48× |
| `eigvalsh` f32 n = 256 / 1024 / 4096 | 1.3 / 9.98 / 262 ms | 0.99 / 26.1 / 514 ms | 1.3 / 9.57 / 265 ms | 0.77× / 2.61× / 1.96× |
| `eigvalsh` f64 n = 256 / 1024 / 4096 | 5.6 / 31.9 / 853 ms | 1.63 / 28.9 / 905 ms | 5.56 / 31 / 832 ms | 0.29× / 0.91× / 1.06× |
| `eigh` / `eigvalsh` c64 n = 1024 | 106 / 55.8 ms | 152 / 66.5 ms | 104 / 54.3 ms | 1.44× / 1.19× |
| generalized `eigh` / `eigvalsh`, f32 1024 | 12.2 / 11.1 ms | 54.6 / 48.5 ms | SciPy 75.1 / 56.5 | 4.47× / 4.38× |
| generalized `eigh` / `eigvalsh`, f64 1024 | 63.3 / 43.9 ms | 128 / 113 ms | SciPy 109 / 72 | 2.02× / 2.57× |
| 1000 × 16 `eigh` (per matrix) | 78 µs f32 / 324 µs f64 | 14.9 / 16.8 µs | 0.18 / 4.1 µs (batched) | CPU 5–19× ahead |
| 1000 × 64 `eigh` (per matrix) | 402 µs / 1.31 ms | 157 / 259 µs | 6.3 / 62 µs (batched) | CPU 2.6–5× ahead |

**Conclusion.** The single-matrix entries are at parity with PyTorch and CuPy
(same cuSOLVER `syevd` kernels, 0.96–1.01×) and beat the 16-thread CPU from
n = 1024 (f32 5×, f64 1.4–1.5×, c64 1.4×; at 256 the host-blocking call puts
the GPU behind, and f64 `eigvalsh` only leads at 4096). The generalized form
wins 2.0–4.5× at 1024 over the CPU's same packing bridge. The stack path is
the CPU shape's price (wave-1 decision D50): the per-matrix cost equals the library's
host-blocking call (the entry's own overhead is invisible in a 1000-stack vs
a 16-stack), so the CPU wins small stacks and batched `syevjBatched` wins
them by 60–1800×. The owner has since put small-matrix stacks out of
scope for now (D14): the per-slice loop stands, and the bench records the
price rather than a promise. The run's CuPy column is partial (f64 `eigvalsh` 4096, the
f64 stacks and c64 were cut; see the bench README's deviations).

## Baseline

- rstsr `261203/cuda-linalg-w1` @ `4131f5c5` (clean tree; the wave-1 CUDA
  linalg tier: `trsm`/`potrf`, four entries; nothing pushed), plus the CPU
  fix `c513d2eb` on top (D7; tree clean at `c513d2eb`).
- cudarc 0.19.10 @ `ec1cac7` (`~/Git-Others/cudarc`).
- Machine: RTX 5070 Laptop 8 GB (sm_120), CUDA toolkit 13.2, cuSOLVER
  runtime 12.2.0.1 (`libcusolver.so.12.2.0.1`; a 13.5 toolkit with
  cuSOLVER 12.4.1.2 is installed but not on the loader path).

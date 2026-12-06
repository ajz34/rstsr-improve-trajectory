# 2026-12-06 — `eigh` / `eigvalsh` on CUDA: pre-grill

**Status (2026-12-06, 18:05): round 3 answered — Q11′ = refuse now; the CPU fix is committed in rstsr as `c513d2eb`.** All grill questions are settled ([`DECISIONS.md`](DECISIONS.md), D1–D11); what remains is the probe verdicts (P3 fingerprints, P4 `params = NULL`, P6 the `Vᵀ` claim behind D5) and the shared-understanding confirmation that closes the grill, then `PLAN.md`. Round 1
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

## Baseline

- rstsr `261203/cuda-linalg-w1` @ `4131f5c5` (clean tree; the wave-1 CUDA
  linalg tier: `trsm`/`potrf`, four entries; nothing pushed), plus the CPU
  fix `c513d2eb` on top (D7; tree clean at `c513d2eb`).
- cudarc 0.19.10 @ `ec1cac7` (`~/Git-Others/cudarc`).
- Machine: RTX 5070 Laptop 8 GB (sm_120), CUDA toolkit 13.2, cuSOLVER
  runtime 12.2.0.1 (`libcusolver.so.12.2.0.1`; a 13.5 toolkit with
  cuSOLVER 12.4.1.2 is installed but not on the loader path).

# Grill round 4 — `eigh` on CUDA: the probe verdicts and what they change

Agent-authored 2026-12-06. The owner's round-3 answer arrived on screen
and is transcribed here verbatim (agent-authored background, per the
convention):

> Q11′: Okay. Refuse now. A small CPU commit. We fix this in future, but
> not in this round.

→ done: `c513d2eb` on `261203/cuda-linalg-w1` (D7).

**Settled by the probes** ([`PROBES.md`](PROBES.md); raw outputs in
`probes/outputs/`; every claim below was re-read from the raw output by
the grill agent):

- **P3 → D8 stands.** All **16** shared-body golden fingerprints pass on
  cuSOLVER (f64 and c64 × default / Upper / (a, b) / (a, b, Upper, 3);
  `fingerprint(w)` and `fingerprint(|V|)`), max Δ 1.8e-11 against the 1e-8
  tolerance — computed from the raw row-major manifest bytes with the
  flipped `uplo`, i.e. exactly the route of D5. The shared body runs on
  CUDA unchanged; no tolerance is touched.
- **P6 → D5 (B) stands.** In all four dtypes (`syevd` and `sygvd`), the
  row-major buffer served with the flipped `uplo` reads as `|Vᵀ|` /
  `|Vᴴ|` (max diff 8.9e-15 f64, 2.9e-6 f32) while the untransposed reading
  differs by O(0.3); an in-place conjugate-transpose restores `V`
  (residual 1.2e-15). No fallback to (A).
- **P4 → D4 takes its fallback.** The Jacobi workspace query accepts
  `params = NULL` (same `lwork`), but **the call segfaults with NULL**
  (f64 and c64 × `syevj`/`sygvj`, 4/4 children, signal 11). The RAII
  `SyevjInfo` guard is mandatory. (`SetSortEig(0)` is a no-op —
  eigenvalues are always ascending; the default is 12 sweeps at n = 1024.)
- **P2 → D6 is necessary, not optional.** A singular `B` makes `sygvd`
  return `info = n + k` (`sygvj`: `k`) with `A`, `W`, `B` **entirely
  unchanged** — `w` would surface as its uninitialized `empty_f` content
  without the NaN fill. A NaN input leaves NaN in `A`/`W` and a
  **non-deterministic garbage `info`** (always > 0; never decoded). The
  `syevd` cluster case shows no weakness on this library (orthogonality
  2.0e-15 at a 4-fold eigenvalue).
- **P1 — workspace facts.** `lwork` is independent of `jobz`, `uplo`,
  `itype`; `syevd`/`sygvd` need ≈ 4.2 n² **elements** in the matrix dtype
  (dtype-independent in elements: 67 MB for c64 at n = 1024, ≈ 1.1 GB at
  4096); `sygvd` has a 2²¹-element floor up to n = 512 (32 MiB for c64 at
  any small n). The query is a 17–57 ns host call and accepts null `A`/
  `B`/`W`. The tier's policy stands: query every call, allocate per call
  from the stream pool, no cache (the `potrf` review's decision); with
  host-blocking calls the allocation is invisible.

**Two findings that reopen decisions** (both P5):

- **The unbatched Jacobi driver has no niche.** `syevj` is slower than
  `syevd` at every size — f64: 0.84 vs 0.34 ms (n = 16), 4.65 vs 1.32
  (64), 37.7 vs 6.31 (256), 541 vs 46.4 ms (1024, 11.7×); c64 1024: 1954
  vs 105 ms (18.6×); f32 1024: 39.5 vs 10.1 ms; at 4096 a single `syevj`
  call exceeded a 10 s cap. And it is the **less accurate** driver on a
  clustered spectrum (orthogonality 1.1e-13 f64 / 1.0e-4 f32, eigenvalue
  error 2.4e-2 f32, against `syevd`'s 2.0e-15 / 9.4e-7). Jacobi's
  documented niche in cuSOLVER is the **batched** form (`syevjBatched`,
  n ≤ 32, bound in cudarc, not probed).
- **The cuSOLVER eigensolver calls block the host** — the legacy and the
  `X` API alike: 200 enqueues at n = 16 cost 308 µs each on the host with
  an empty queue afterwards; a call enqueued behind a 1.4 ms memset kept
  the host 14.7 ms inside. The wave-1 info contract's premise — "one sync
  per slice forfeits the enqueue-ahead" — does not hold for these
  routines: the library itself waits. A stack of small matrices is
  library-bound at ≈ 0.3 ms per matrix (f64 n = 16; 0.08 f32; 0.45 c64),
  whatever the entry does; the second poison launch of D6 is noise.

Performance facts for the plan (min-of-3; CuPy and PyTorch match the raw
calls within 1–2 %): `syevd` f64 1024 = 46 ms on the GPU against 71 ms on
the 16-thread OpenBLAS CPU (the GPU wins 1.5× at 1024 f64, 4.4× at 1024
f32 if the CPU f64 figure stands in for f32); f64 4096 = 1.47 s.

---

❓ **Q12** - **The Jacobi drivers: reverse D3?** The round-1 decision
(D3) introduced `"evj"`/`"gvj"` as device-only arms because cuSOLVER has
the driver and the CPU does not. The measurement says the unbatched
Jacobi is dominated by `syevd` in both time and accuracy on this library,
so the option would offer users a worse choice.

(a) **No Jacobi drivers in this wave.** The wave is a pure twin of the
CPU: `"evd"`/`"gvd"` served, `"ev"`/`"gv"` refused, and `"evj"`/`"gvj"`
stay refused as unknown strings. The Jacobi driver arrives with the
**batched small-matrix wave** (`syevjBatched`, the measured route for
stacks of n ≤ 32 — the only lever against the host-blocking stack path),
where it has a purpose; the twin-rule clause for device-only drivers is
deferred with it (the skill draft carries no unused clause).

(b) **Keep D3** — add `"evj"`/`"gvj"` now as device-only arms, with the
docstring and `linalg/doc.md` stating the measured trade-off (slower at
every size, less accurate on clustered spectra than `evd`); the surface
mirrors cuSOLVER's whether or not the option is ever the right pick.

➡️ (a). The probe removed the driver's reason; "translation, not
invention" — a dominated option is surface without value, and the batched
wave is where Jacobi earns its place.

---

❓ **Q13** - **The info policy for `eigh`: keep the uniform tier contract.**
Since the calls block the host anyway, reading `info` back right after the
call would cost almost nothing for these routines — the CPU behaviour
(raise on failure) would be free.

(a) **Keep D6 / the wave-1 contract unchanged**: no read-back by default,
the poison kernel NaN-fills `w` and `v` and records the first failure,
`poisoned()` reports it, and `linalg_check_info` opts into the raise. One
policy for every routine of the tier; `poisoned()` keeps one meaning; the
`map_lapack_info` → info-contract substitution stays the same row for
every builder. The crate doc notes that for the eigensolvers the flag's
read-back is free.

(b) **Default read-back for `eigh`** (raise on failure, as the CPU):
the CPU behaviour for free, but the tier would have two policies —
`cholesky` silent, `eigh` raising — and every entry docstring a
per-function failure paragraph.

➡️ (a).

---

❓ **Q14** - **Shared understanding — confirm to close the grill.** With
Q12 (a) and Q13 (a), the complete design is:

1. **Scope** (D1): `eigh` + `eigvalsh` on `DeviceCuda`, standard and
   generalized; `eig`/`eigvals` deferred; work on
   `261203/cuda-linalg-w1` (now at `c513d2eb`), record in
   `2026-12-06-cuda-eigh/`.
2. **Drivers** (D2, D3 reversed): `"evd"` → `syevd`/`heevd`, `"gvd"` →
   `sygvd`/`hegvd`; `"ev"`, `"gv"`, `"evj"`, `"gvj"` and anything else
   refused by the CPU's own unknown-string arm; defaults unchanged.
   Builders `linalg/lapack_eigh/{syevd,sygvd}.rs` — twins of the CPU
   files; one `#[duplicate_item]` table of four rows naming the full
   routine per dtype (`Ssyevd`, `Dsyevd`, `Cheevd`, `Zheevd`).
3. **Layout** (D5): the CPU builder line for line; a c-prefer buffer is
   served by `uplo.flip()` and, for `jobz = 'V'` only, one in-place
   conjugate-transpose kernel after the call; `eigvalsh` zero-copy in
   both orders; recorded as a deviation in the substitution and
   accounting tables.
4. **`T::Real` output**: `w` allocated in the builder as on the CPU
   (`empty_f`, 1-D), the projections (`DeviceRawAPI`/`DeviceCreation*`
   for `T::Real`, `T::Real: CudaDType`) spelled on the impls; the entry
   allocates the `w` stack with `zeros_f` as the CPU does.
5. **Info contract** (D6, Q13): `InfoSlot::report` takes a view of any
   rank and is called once per output (`v`, `w`); the caller's `a`/`b`
   are never poisoned in the generalized form; the flag's raise precedes
   any read.
6. **Workspace** (P1): query every call, allocate from the stream pool,
   no cache; `syevjInfo` does not come into this wave (Q12 a).
7. **Tests** (D8): the shared body symlinked and unchanged (16/16
   fingerprints verified); the CUDA contracts (layout cells, zero size,
   non-PD `b` → NaN in both outputs / the flag's error / the first failed
   slice, the ownership witness, `"ev"`/`"gv"` refusal, f32/c32 in both
   components).
8. **Docs** (D10): the skill/ADR drafts (the `T::Real` rule, the
   multi-output contract, the eigh rows, the host-blocking note), the
   `linalg/doc.md` rows, the `lib.rs` gap list; no decision numbers.
9. **Bench** (D9): the phase-7-style criterion bench after the
   implementation; expectations from P5 (GPU wins at n ≥ 1024, stacks
   library-bound at ≈ 0.3 ms per matrix).
10. **Commits in rstsr only on your word**; the two unformatted shared
    test `mod.rs` files wait for a separate word.
11. **Later, not now**: the batched small-matrix wave (`syevjBatched`,
    the lever for stacks), the subset campaign (D7), `eig`/`eigvals`.

➡️ Confirm — and I write `PLAN.md` (phases, commit plan, gates, risks,
definition of done) and close the grill.

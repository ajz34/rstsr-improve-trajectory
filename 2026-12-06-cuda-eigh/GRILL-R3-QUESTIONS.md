# Grill round 3 — `eigh` on CUDA: the subset fields, with the source checked

Agent-authored 2026-12-06. The owner's round-2 answers arrived on screen
and are transcribed here verbatim (agent-authored background, per the
convention):

> Q10: Okay.
> Q11: Well I want to know, that maybe, 2-D EighArgs actually recovers
> the usage of subset_by_index? I think if we have one kind of overload
> that works, that should be good. We do not seek higher-than-2-dim case
> still require subset_by_index. If my read correct, I think there is no
> need fix CPU.

**Settled by round 2:** Q10 = (B), the `potrf`-style `uplo` flip plus one
in-place conjugate-transpose of `V` on a row-major buffer, recorded as a
deviation in the substitution and accounting tables; fall back to (A), the
CPU driver's pack, if probe P6 does not confirm the `Vᵀ`/`Vᴴ` reading.

## Q11, checked against the source

The owner's reading was: the 2-D `EighArgs` overload serves
`subset_by_index`, so one working overload exists and nothing needs a
fix. **The source says otherwise** (grep over the whole workspace,
2026-12-06): `subset_by_index` / `subset_by_value` occur in exactly three
places —

1. `rstsr-linalg-traits/src/traits_def.rs:354-356` — the two field
   definitions of `EighArgs_`;
2. `rstsr-linalg-traits/src/ref_impl_blas.rs:117` — the destructure
   `let EighArgs_ { a, b, uplo, eigvals_only, eig_type, subset_by_index:
   _, subset_by_value: _, driver } = eigh_args;` that **discards** them.

Nothing else references them: there is no `SYEVR`/`SYEVX`/`HEEVR` builder
(`rstsr-blas-traits/src/lapack_eigh/` holds `syev`, `syevd`, `sygv`,
`sygvd` only), and the 2-D `EighArgs` impl
(`rstsr-linalg-traits/src/blas_impl/eigh.rs:297-323`) passes `args`
straight to `ref_impl_eigh_simple_f`, which runs `SYEVD`/`SYGVD` and
returns the **full** spectrum. So today, on every BLAS device,
`EighArgs::default().a(a).subset_by_index(Some((0, 1))).build()?` returns
`n` eigenvalues and an `n × n` eigenvector block — the subset is
silently ignored. (faer has no `EighArgs` impl at all.) The owner's
principle — *one working overload (the 2-D `EighArgs` form) is enough;
n-dim need not serve subsets* — is the right shape for a later
implementation; it is not what the code does now.

❓ **Q11′** - **Given that no overload serves a subset today, what does
this branch do?**

(F1) *Refuse honestly, now* — one small CPU commit in this branch:
`ref_impl_eigh_simple_f` raises `UnImplemented` ("eigh:
`subset_by_index`/`subset_by_value` are not implemented") when either
field is set, before touching any builder; a regression test in the
OpenBLAS linalg body; the `EighArgs_` docstring states it. Shared code,
so every BLAS device stops returning a wrong-sized full spectrum, and the
CUDA twin carries the same line. The owner's principle is recorded as the
design of the later campaign: subsets only through the 2-D `EighArgs`
form.

(F3-now) *Make the 2-D `EighArgs` form work, in this branch* — a `SYEVR_`/
`HEEVR` builder (SciPy semantics: 0-indexed inclusive `[lo, hi]` →
`range='I', il=lo+1, iu=hi+1`; `(lo, hi]` → `range='V'`; `m`-shaped
`w` and `v`), driver files in the five vendor crates plus the `lapacke`
variants, FFI coverage checks, tests — a LAPACK-translation campaign of
its own (the `lapacke-translation` skill has no `syevr` row: gap notice);
and on CUDA either `syevdx` (its `m` is written to a **host** pointer — a
sync per call, to probe) or a device-only refusal that breaks the twin.

(F0) *Leave it* — a silent wrong result stays; not recommended.

➡️ (F1) now, as its own commit on your word; (F3) as a separate
campaign later, shaped by your "one overload" rule (2-D `EighArgs` only,
CPU `?SYEVR` and CUDA `syevdx` together).

---

## Probe status

P1–P7 are still running (the `eigh-probes` agent; `probes/` and
[`PROBES.md`](PROBES.md) when done). The decisions that wait on them —
the fingerprint policy if P3 misses the shared golden values, NULL vs the
RAII `SyevjInfo` guard (P4), (B) vs (A) of Q10 (P6) — come back in round 4.

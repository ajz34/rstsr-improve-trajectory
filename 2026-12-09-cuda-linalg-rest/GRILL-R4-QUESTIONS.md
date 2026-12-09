# Grill round 4 — closing the grill (plan gate)

Agent-authored 2026-12-09. Round 3 was answered on screen; the answers are
transcribed below as agent-authored background (answers files are user-owned).

## Round-3 answers (verbatim / transcribed)

> **Q1**: "I may think if (a) is able. But on pivots, I may consider that on
> user input/output all to be i64; and when calling underlying cusolver
> function, convert to i32 (and anyway, converting pivots array dtype should
> not be memory and efficiency bottleneck). So we leave the room for future X
> routines. I may plan that in future, X routines to be optional "driver"
> argument for cuda driver; but now we defer them."

> **Q2**: "Okay."

### Settled by round 3

- **API generation**: minimal X (§Q1 of round 3, option (a)). Legacy for
  every routine the legacy API covers; the 64-bit generic API only for the
  symmetric-indefinite pair, where no legacy `sytrs` exists. The
  math-mode/emulation flag is **not** built this campaign.
- **Pivots**: 64-bit at the device tier ("user input/output"), converted to
  `i32` at each legacy cuSOLVER call; conversion cost is accepted. The point
  is to leave room for the future X drivers.
- **Future direction, recorded and deferred**: the X routines become an
  optional `driver` argument on the CUDA driver (the same shape as the
  `svd`/`eigh` driver strings), so a user can pick the generic API without a
  second entry surface.
- **`inv`**: `getrf` + `getrs(I)`.

## One clarification, then the gate

❓ **Q1** — **Does the i64-pivot rule reach the public entry dtype?**

Read as the device tier's type, it changes nothing above `rstsr-cuda`: the
public `piv` result stays `Tensor<usize>` (CPU parity — `lu_factor` returns
`Vec<usize>` and the shared conformance body asserts the dtype), the CUDA
tier's driver/ref-impl boundary uses `i64`, and the entry boundary is a
reinterpret/one-line cast (pivot indices are non-negative and fit, so no
kernel is needed either way).

The alternative reading — the *public* pivot dtype becomes `i64` on every
device — is a cross-device API change (CPU `Vec<usize>`, the shared tests,
the SciPy-parity note) and does not fit "leave room for future X routines".

➡️ **(a) tier-internal i64, public dtype unchanged** (what `PLAN.md` assumes);
**(b)** public dtype becomes i64 everywhere (a separate, cross-device change
that would join this campaign as its own commit group).

---

❓ **Q2** — **G0: approve `PLAN.md`?**

The plan commits to: the 16 entry files / 17 names; 8 new routine twins
(`gesv`, `getrf`, `getri`, `sysv`, `sytrf`, `geqrf`, `orgqr`, `gesvd`); the
device additions (pivot kit, `InfoRule`, rectangular bridge, `Params`/host
workspace for the `sytrf`/`sytrs` pair, the `ldl` split kernel); the corpus
repair first; the two ratchets; one branch `261209/cuda-linalg-rest`, ten
separated commits, one PR; and the deferred list (`eig`/`eigvals`, the
batched tier, the 13 absent entries, the X-as-driver-arg direction, the
emulation flag).

➡️ **(a) approve and start at C0**; **(b) approve with the noted edits**;
**(c) not yet — the plan needs work** (say which section).

## Round-4 answers (transcribed 2026-12-09)

**Q1 — (a), with the owner's correction.** "Oh well I mis-considered. piv
for outside should be `usize`. Public dtype should not change. Internally,
maybe should be explicitly converting to what cusolver's function shape (so
probably hybrid i32/i64). The public interface stability is more important,
and internally is only detail." So the device tier does not force one pivot
width: each call uses the width the library takes (`i32` for the legacy
calls, `i64` for the `sytrf`/`sytrs` pair), conversions are explicit, and
the public `piv` stays `usize`.

**Q2 — (a) approve; start at C0 and wait on C1.** "Okay. Start C0. Wait on
C1." G0 granted for `PLAN.md`; the grill is closed. Branch
`261209/cuda-linalg-rest` created from `main` (`9d01ef62`).

# Grilling init prompt — `schur` and `ldl` on the BLAS devices

Recorded 2026-11-26 (Asia/Shanghai). Human prompt (verbatim):

> You are going to review full grilling session log in blas-qr / blas-eig /
> blas-lstsq in rstsr-improve-trajectory. Then you are going to implement schur and ldl.
> You are going to plan or discuss with me on this implementation. If
> necessary, can grill me.

Session constraints: none stated (subagents allowed). All facts were looked
up in the main session (no sub-agent).

## State at the start of the grill

- rstsr: `261126/blas-lu` @ `287e78e`, 7 commits over `main` `68f4891`
  (= `origin/main`: stacked linalg #168, gemv #167, QR #169, eig #170,
  thunk-return fix #171, lstsq #172). The LU branch is **unmerged and not
  pushed**; two of its commits (`7d15a2b`, `287e78e`) are newer than the LU
  README's record. Clean tree, workspace version 0.10.4.
- rstsr-ffi: `83efe50` (`main`), clean.
- rstsr-agents: `6375962` (`main`) plus one **uncommitted** edit
  (`skills/lapacke-translation/SKILL.md`, the LU session's "`info > 0` valid
  result" exception).
- rstsr-improve-trajectory: local `main` @ `e2ddb83`, clean, but **diverged
  from `origin/main`**: 2 ahead (the two LU commits), 40 behind (CUDA matmul
  sessions and memory files pushed from elsewhere). Left untouched.
- **No rstsr file has been edited.** This is a planning session.

## Amendment before any answer (2026-11-26, on screen; verbatim)

> Sorry that I find schur can be difficult. We at now defer schur. Only ldl
> at this time.

> Note your finding on schur is good and should still leave in, so backup the
> R1 questions (which contains useful schur implementation suggestions). But
> re-propose R1 with only ldl to be implemented.

- **Scope now: `ldl` only.** `schur` is deferred, not rejected.
- The first version of round 1 (both entries, 12 questions) is kept byte for
  byte as `BACKUP-GRILL-R1-QUESTIONS-schur-ldl.md`. Its Schur half — the
  cross-build portability measurements, the output-marker and `sort` design,
  the driver-tier sketch, the fingerprint plan — is the starting point when
  `schur` is picked up again. None of it is decided or implemented.
- `GRILL-R1-QUESTIONS.md` is re-proposed for `ldl` alone.

## What the prompt already settles

1. The three earlier grill directories were read in full first (`blas-qr`,
   `blas-eig`, `blas-lstsq`: init prompts, every round, answers, decisions,
   plans, outcome write-ups), plus today's `blas-lu` session as the nearest
   precedent.
2. Two entries, `schur` and `ldl`, in the line of the earlier campaigns: the
   shared trees of `rstsr-blas-traits` / `rstsr-linalg-traits`, reached by
   all five device crates through the symlinks.
3. The process is the established one: grill → `DECISIONS.md` → `PLAN.md` →
   implementation, with no auto-commit in rstsr.

## Facts checked before round 1 (no user questions asked for these)

- Neither `schur` nor `ldl` exists anywhere in rstsr (source or docs), not
  on the faer device either.
- SciPy 1.18.1 is the reference for both; NumPy and the array API have
  neither. Both are batched in SciPy (`@_apply_over_batch`).
- FFI: `[sdcz]gees_`, `[sdcz]sytrf_`, `[cz]hetrf_` and their `LAPACKE_*`
  counterparts are bound in all six FFI crates; the system OpenBLAS exports
  them. No FFI change is needed.
- Portability probe (ctypes into system OpenBLAS 0.3.32, conda OpenBLAS
  0.3.34, MKL 2026.1 and AOCL 5.3.0, against SciPy as the reference): the
  `ldl` outputs port (identical permutation, fingerprints within `5e-10`);
  the `schur` factors `T` and `Z` do **not** port (eigenvalue order and the
  orientation of the 2x2 blocks depend on the build), while the sorted
  spectrum, `sdim`, the sorted leading eigenvalues and the projector of the
  selected invariant subspace do (within `1e-11`).
- Probe scripts: `/tmp/schur_ldl_probe/{semantics,schur_portability,
  portability2,small,who,who2,who3}.py` (scratch).

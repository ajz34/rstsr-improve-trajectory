# Grill — round 4 (closing record, no questions)

Task: changing rstsr-ffi to the current cudarc binding style.
Folder: `2026-12-06-ffi-binding-style/`. Date: 2026-12-06 (Asia/Shanghai).

Round 3 was answered on screen; the answers are transcribed below by the
agent (the answers files are user-owned; none was created). Two of them
carried a steer that needed a fact check before the grill could close; the
facts and their resolution follow. There are no further questions: the
decisions are in `DECISIONS.md`, the implementation steps in `PLAN.md`.
Per the owner's note, nothing is implemented before those two files exist,
and implementation does not start with this record.

## Round 3 answers, verbatim (on screen, 2026-12-06)

> Q14: Okay. But try first consider symlink, and separate crate-dependent
> (no symlink) and crate-independent (use symlink).
>
> Q18: Emmm well we say that we pin bindgen in CI job, but bindgen can be
> updated by my manual instruction. And for this task, we use updated version
> of bindgen.
>
> Q19: Follow your suggestion.
>
> Q20: Okay.
>
> Q21: Okay.
>
> Q22: Okay. On (b), try follow current rule.
>
> Q23-26: Okay.
>
> Note if you are closing grill, first write decisions and plan. Do not
> implement immediately.

## Resolution of the two steers

**Q14 — symlinks.** The steer is already the repository's convention, and
round 2 / round 3 wording of the agent ("copies", "copied by the other
crates' scripts") was wrong — erratum:

- 35 symlinks exist: the five generated files of seven shared module
  directories point to `../../../rstsr-lapack-ffi/...` —
  `rstsr-openblas-ffi/src/{lapack,lapacke}`,
  `rstsr-blis-ffi/src/lapack`, `rstsr-aocl-ffi/src/{lapack,lapacke}`,
  `rstsr-kml-ffi/src/{blas,lapack}`.
- Only `mod.rs` (the hand-instantiated template: library names, candidates,
  probe, panic text) is a real file in every module directory — the
  crate-dependent part. The equality of checksums reported in round 3,
  Fact A, was observed *through* the links.
- Publishing copes with it: the published `rstsr-openblas-ffi 0.6.1` in the
  local registry has all five files materialized as regular files, and
  `cargo package -p rstsr-openblas-ffi --list` (nightly, as pinned) lists
  them. CI runs on ubuntu and macOS only (`.github/workflows/clippy.yml`);
  no Windows job.

Consequence for the new layout: the one generated file per module must be
**crate-independent** — no embedded candidates or library names — so it can
stay a symlink for the seven shared module directories (35 links become 7).
That is what Q22 (a) provides: everything crate-dependent moves to a
hand-written `src/dyload.rs` per crate, and the generated file refers to it
by a fixed path (`crate::dyload::<module>`; the module names are the same in
every crate that shares a module). → `DECISIONS.md` D4, D13, D14.

**Q22 (b) — "try follow current rule".** Read as: do not unify the candidate
rule in this migration. Each crate keeps its present behaviour (generic
template: every candidate that loads is kept and a symbol resolves in the
first library defining it; openblas and mkl: the first candidate that loads
wins), followed by today's probe check and panic messages. Because the rule
is crate-dependent, it lives in the hand-written `dyload.rs`. → `DECISIONS.md`
D5.

**Q18 — CI pin.** Read as: the drift job pins bindgen in the workflow file;
the pin moves only on the owner's instruction; this migration regenerates
with an updated bindgen. → `DECISIONS.md` D11.

## Status of every question

| round 1 | round 2 | round 3 |
|---|---|---|
| Q1–Q6 settled (R1-1, R1-2) | Q7–Q17 settled (R2-7 … R2-17) | Q14 settled with the symlink steer; Q18 settled (CI pin, updated bindgen); Q19–Q21, Q23–Q26 settled as recommended; Q22 (a) settled, (b) = follow the current rule |

Open at close: none. Implementation details deliberately left to the pilot
batch are listed in `PLAN.md` ("left to B0"), each with a default.

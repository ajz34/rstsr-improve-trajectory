# 2026-12-07 — CUDA linalg review (second pass)

Second, from-scratch review of the two CUDA linalg branches and of the
`rstsr-agents` record that describes them. The first pass produced two
sub-agent reports; this pass re-opened every point at its file:line, added a
**confidence** column (a low-confidence point is a decision, not a
recommendation), and lists what did not survive re-checking.

## Subject

| repo | branch | commits | fixed point |
| --- | --- | --- | --- |
| `rstsr` | `261203/cuda-linalg-w1` | 39 | merge-base `678f4fdf` (`main`) → HEAD `9be5c755` |
| `rstsr-agents` | `261207/cuda-linalg-tier` | 1 (`dd9d2ad`) | on `0b1fc32` |

`rstsr-agents/dd9d2ad` adds ADR-0013 (250 lines), the skills
`cuda-linalg-translation` and `driver-translation-parity`, and two README rows.
`rstsr` carries wave 1 (solve builders and the tier scaffolding) and wave 2
(the eigensolvers, from `08f0d470` on), plus the CPU-side fixes the waves
required (`c513d2eb`, `e9c22d20`, `fb4cdedf`, `0026992c`).

## Environment

- Host: the pack at `/scratch/rstsr_pack`; NVIDIA GeForce RTX 5070 Laptop GPU
  (driver 595.99.02), CUDA 12.6 bindings pin (`CUDARC_CUDA_VERSION=12060`),
  rustc/cargo 1.100.0.
- OpenBLAS 0.3.28 at `/scratch/Software/OpenBLAS-0.3.28/lib`; the dev tests need
  it on `LD_LIBRARY_PATH` and a `touch crates-device/rstsr-openblas/build.rs`
  when the build script's probe is cached.
- Runs are single-machine; the GPU tests use the device registry's default
  device and `--test-threads=1` where the shared stream matters.

## Gate (measured this round)

| gate | command | result |
| --- | --- | --- |
| fmt | `cargo fmt --all -- --check` | **red**, 2 files; clean on `main` |
| clippy | `cargo clippy -p rstsr-cuda --all-targets --all-features -- -D warnings` | clean |
| CUDA lib | `cargo test -p rstsr-cuda --lib` | 178 passed |
| CUDA conformance | `cargo test -p rstsr-cuda --test entry_linalg_cuda -- --test-threads=1` | 47 passed |
| CUDA entries | `cargo test -p rstsr-cuda --test entry_develop -- --test-threads=1` | 228 passed |
| alloc_trace | `cargo test -p rstsr-cuda --features alloc_trace --lib` | 178 passed |
| alloc_trace (entries) | `… --features alloc_trace --test entry_develop test_linalg -- --test-threads=1` | 31 passed |
| OpenBLAS linalg | `RSTSR_DEV=1 cargo test -p rstsr-openblas --features "openmp linalg" --test tests_linalg_func -- --test-threads=1` | 405 passed |
| OpenBLAS drivers | `… --test tests_driver_impl` | 132 passed |
| CPU traits | `cargo test -p rstsr-linalg-traits --test "*" --features faer` | 70 passed |

The fmt red is the only red: the re-export order in the two shared
`func_{f64,c64}/mod.rs` (`5cb15941`), not in CUDA code.

## Result

`REVIEW.md` carries the two tables. Counts:

- **Standards**: 27 points — confidence 23 high, 2 medium, 2 low; severity 2 high
  (fmt, the R1/R2 structural gap), 5 med, 14 low, 5 trivial, 1 none.
- **Record**: 17 points — confidence 16 high, 1 low; severity 1 high (R02, three
  documents three shapes), 9 med, 4 low, 3 trivial.
- The three **low-confidence** rows (P06 threading contract, P17 doc-policy scope,
  R09 ADR-0013 §3's wording) are marked "decision left to you" in the table. The
  medium rows carry a recommendation and point at the D item that owns the call.
- **Corrections against the first pass**: 11 rows in `REVIEW.md` Appendix A —
  3 withdrawn (one sub-claim), 4 refined, 1 corrected number, 1 re-confirmed after
  a failed refutation, 1 strengthened.

Worst per axis:

- **Standards**: `cargo fmt` red (CI blocker) and the SK-PAR R1/R2 structural gap
  (no `driver_impl/`, no seam trait, `potrf` without a `_work` tier) — the latter
  is the tree's shape versus its own rule.
- **Spec**: ADR-0013 §1/§2/§4 describe a different tree than the one that landed
  (a forbidden dependency edge; "no separate driver tier" against two tiers;
  "driver line only" against `potrf`/`syevd`/`sygvd`; "once per call" and "the
  NaN fill is a guarantee" against the code).

## Decisions — resolved (2026-12-07)

The nine forks are decided by the owner; the detailed resolutions are in
`REVIEW.md` §4, the fork text stays below for the record. In short: D01 = (a)
with `potrf`'s `_work`, D02 = SK-PAR §7, D03 = keep the `rstsr-blas-traits`
edge, D04 = KML not extended, D05 = weaken the words, D06 =
`rt::cuda::linalg::poisoned`, D07 = CI in this PR, D08 = amend ADR-0012, D09 =
tighten the rules. D01/D02 were landed by the retrofit (`961dd914`,
`6685ef2`; cost in `BENCH.md`).

1. **D01** — retrofit R1/R2 now, record the current shape as the transitional
   exception, or only add `potrf`'s `_work`. (Seam traits have one implementor
   and no generic consumer; I would record, not retrofit.)
2. **D02** — SK-PAR §7 (`potrf` carries a `_work`) versus EIGH D5 rev.2 (it does
   not).
3. **D03** — keep or remove the `rstsr-cuda → rstsr-blas-traits` edge that ADR §1
   and O3 forbid.
4. **D04** — KML cannot pass the new n-D generalized `eigvalsh` test; record the
   divergence, skip per device, or extend KML.
5. **D05** — harden the no-slot / racing poison paths, or weaken the ADR's
   "guarantee" sentence to match the code.
6. **D06** — `poisoned`'s name, path, and `Option`-swallow versus `rstsr_unwrap`.
7. **D07** — land the `alloc_trace` CI job (O12) in this PR or keep it open.
8. **D08** — `entry_linalg_cuda` versus ADR-0012's naming: amend or rename.
9. **D09** — house style in commit bodies (probe/decision ids) and module docs
   (duplicating `doc.md`).

## Conclusion

The implementation is careful and the runs are green; the merge blockers are one
mechanical fmt failure, a handful of published sentences that are older or
stronger than the code, and the record edits the decisions imply. Fix the text
errors (P02, P03, P08, P18, P24, P25; P01 closed by the retrofit) and fmt (P13),
close the three row-13 items (P11), and carry the decided edits (D03, D04, D05,
D06, D08, D09) with the branch: those are what remains between the tree and a
PR.

## Status

- The review itself did not modify the tree. The follow-up to P15/R02 did and
  is committed: `rstsr` `961dd914` (`261203/cuda-linalg-w1` — tiers under
  `src/driver_impl/{cublas,cusolver}/`, builders keep the struct and the seam
  trait, `tests/entry_develop/test_path_parity.rs` as the R1/R2 ratchet) and
  `rstsr-agents` `6685ef2` (ADR-0013 §2, skills `driver-translation-parity` and
  `cuda-linalg-translation`). `BENCH.md` measures the retrofit's cost: time
  within the run-to-run noise, no new allocation on any entry path.
- The decisions D01–D09 are recorded as resolved in `REVIEW.md` §4 (owner,
  2026-12-07); the four last open rows (P06, P17, R09, P04) were decided on
  2026-12-08, and every fix they and the rest of the tables imply landed in
  the two working trees — uncommitted, awaiting the owner's commit word.
  `REVIEW.md` §5 is the id-by-id mapping and the gate log.
- No `GRILL-*` files: this pass asked nothing interactively.
- `REVIEW.md` Appendix C lists the method and the reproduction commands.

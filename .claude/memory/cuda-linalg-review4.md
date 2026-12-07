---
name: cuda-linalg-review4
description: 2026-12-07 from-scratch re-review of the CUDA linalg branches at 9be5c755 — where the record and the tree disagree, the gate numbers, and what is left to the owner
metadata:
  type: project
---

# CUDA linalg re-review (2026-12-07, from scratch)

Branch state reviewed: `rstsr` `261203/cuda-linalg-w1` HEAD `9be5c755`
(39 commits over `678f4fdf`), `rstsr-agents` `261207/cuda-linalg-tier` `dd9d2ad`.
The full record with a per-point confidence column lives in
`2026-12-07-cuda-linalg-review/README.md` + `REVIEW.md`; this memory is the
short version.

Gate on this machine (RTX 5070 Laptop, rustc 1.100.0, CUDA 12.6 pin):
`cargo fmt --all -- --check` RED (the two shared `func_{f64,c64}/mod.rs`, since
`5cb15941`); clippy clean; CUDA lib 178; `entry_linalg_cuda` 47;
`entry_develop` 228; `--features alloc_trace` lib 178 and `entry_develop
test_linalg` 31; OpenBLAS `tests_linalg_func` 405 + `tests_driver_impl` 132;
`rstsr-linalg-traits --features faer` 70. Only fmt is red. The OpenBLAS dev
suites need `LD_LIBRARY_PATH` and a `touch crates-device/rstsr-openblas/build.rs`
when the build-script probe is cached.

The structural disagreement (ADR-0013, the two skills and the tree describe
three different shapes): ADR-0013 §2 says "no separate driver tier" and an
`internal_run` that "differs in the driver line only", but the eigensolver twins
carry `_work`+driver tiers (EIGH D5 rev.2) and `potrf`'s twin differs in the
query, workspace, `InfoSlot` and report lines too; SK-PAR R1/R2 require
`driver_impl/cusolver/…`, `linalg/trait_def.rs` and seam traits the tree does
not have (the skill's status note says so); SK-PAR §7 wants `potrf` to carry the
full two-branch `_work` while EIGH D5 rev.2 says it must not; and
`rstsr-cuda → rstsr-blas-traits` is in `Cargo.toml` although ADR §1 says "only"
and W1 O3 closed against the edge.

Smaller but real: `sygvd`'s ld errors use LAPACKE numbering (`-5`/`-7`, "7"/"9")
instead of the CPU thunk's `-6`/`-8` (Fortran 6/8); "`eigvalsh` NaN-fills the
eigenvalues" understates the two reports (it reports `a` too); ADR §4 "once per
call" is two for `eigh`; the NaN fill is not a guarantee when the poison slot
failed to allocate (`stream.rs` caches `None`, `report` returns `Ok(())`);
`poisoned()` swallows a slot-read error as "clean"; and the n-D generalized
`eigvalsh` commit `e9c22d20` has no D-number and changes every BLAS device
(including the `itype` error kind `InvalidLayout` → `InvalidValue`).

Corrected on this pass (do not repeat): EIGH D5's reverted `potrf` bridge is the
*builder-level* pack, not P11's thunk-level `_work` arm — P11 is not withdrawn;
the `evj`/`gvj` test cell is moot after D3 (and the `ev`/`gv` refusal *is*
tested); the moved `get_output_order`/`flip_trans` carry no row/column notice
only in the sense that they are order-*selecting* helpers, which the doc policy
does not cover.

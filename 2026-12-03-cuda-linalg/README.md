# 2026-12-03 — CUDA linalg: pre-grill discussion

**Status: discussion only.** Nothing was edited in `rstsr`, `rstsr-ffi` or
`rstsr-agents`; no grill round has been opened. The purpose of this directory
is to reach a shared understanding of the *shape* (FFI wrapper, driver tier,
high-level API) before a grilling session turns it into decisions.

| file | what it is |
|---|---|
| [`DISCUSSION.md`](DISCUSSION.md) | the main document: how the CPU side is shaped today, what cuBLAS/cuSOLVER offer, the three-layer shape I would build, worked examples for `dtrsm` / `dpotrf` / `dpotri`, the questions the grill should settle, probes to run first |
| [`COVERAGE.md`](COVERAGE.md) | the rstsr linalg surface mapped onto cuSOLVER/cuBLAS entries: what maps, what composes, what is a gap |

## Baseline

- rstsr `main` @ `678f4fd` (clean tree; `rstsr-cuda` is on `main`).
- rstsr-ffi `main` @ `83efe50` (read only, for the FFI-crate pattern).
- cudarc 0.19.10 @ `ec1cac7` (local checkout `~/Git-Others/cudarc`; the
  binding facts in DISCUSSION §2 were read from its `src/cublas/sys` and
  `src/cusolver/sys`).
- Machine: RTX 5070 Laptop 8 GB (sm_120), CUDA toolkit 13.2
  (`libcusolver.so.12.2.0.1` present).

## Numbers

None yet — no code was written. DISCUSSION §7 lists the probes whose numbers
the grill needs (workspace sizes, `devInfo` read-back cost, per-slice loop
vs. batched entries).

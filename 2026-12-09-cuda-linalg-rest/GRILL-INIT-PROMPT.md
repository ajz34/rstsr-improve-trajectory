# Grilling: the rest of the CUDA linalg surface

Initiating prompt from the owner, 2026-12-09 (verbatim, screen message):

> /grill-me You are going to try implement the rest lapack/blas wrappers and
> linalg functions for rstsr-cuda.
> We have already the decision notes; please note that these decision
> notes/rules/skills are not fixed, and if you find better ways, you can
> propose edits in this grilling session.
> Note if branch subsessions, you should let all subagents converged before
> grilling questions. Check trajectory repo also.

## Context established before the grill (facts, no decisions)

Three read-only surveys were dispatched and converged before round 1; every
statement below was re-checked against the tree by the lead.

### Where the code stands

- rstsr `main` @ `9d01ef62`, clean tree. The CUDA linalg tier landed as `#191`
  (`61dd154c`, waves 1 + eigh), then the CUBIN default (`#194`).
- `DeviceCuda` implements **6 of the 37 CPU linalg entry files**:
  `cholesky`, `cho_factor`, `cho_solve`, `solve_triangular`, `eigh`,
  `eigvalsh` (+ the c64-only generalized `eigh` path).
- Four routines are translated: `trsm` (cuBLAS), `potrf`, `syevd`, `sygvd`
  (cuSOLVER). Translations live under `src/driver_impl/{cublas,cusolver}/`,
  builders under `src/linalg/`, entries under `src/linalg/func_impl/`.
- The `test_path_parity.rs` ratchet tracks 20 CPU driver files: **7 have a
  bound cuSOLVER/cuBLAS call** (`getrf`, `gesv`, `sytrf`, `geqrf`, `orgqr`,
  `gesvd`; `trsm` already done), **3 are reachable only by composition**
  (`getri` — absent from cudarc; `sysv` — absent but `Xsytrs` is bound;
  `gesdd` — absent, CPU's *default* SVD driver), **6 have no GPU routine at
  all** (`gees`, `trsyl`, `gelsd`, `ggev`, `syev`, `sygv`), and 2 are BLAS
  with no caller (`gemv`, `syhemm`; `gemm` is the matmul tier).
- `cusolverDnXgeev` **is** bound (cudarc 0.19.10) — the 64-bit API; the
  generalized `Xggev` is not exported by the library. `Xpolar`, `Xtrtri`,
  `potri`, `laswp`, `heevd`/`hegvd` families, the Jacobi and `*Batched`
  entries are bound too.
- The CPU's `svd` **default driver is `"gesdd"`** (`ref_impl_blas.rs:2029`),
  accepting only `"gesvd"` and `"gesdd"`.
- Reachable by translation or composition: **16 entry files / 17 API names** —
  `lu`, `lu_factor`, `lu_solve`, `ldl`, `solve_general`, `solve_symmetric`,
  `inv`, `det`, `slogdet`, `matrix_power` (getrf/gesv/sytrf group) and `qr`,
  `svd`, `svdvals`, `pinv`, `matrix_rank`, `matrix_norm`, `vector_norm`
  (geqrf/gesvd group). Beyond them: `eig`/`eigvals` via `Xgeev` (standard
  problem only), and 13 entries with no route (`schur`, `lstsq`, and the 11
  matrix functions; `expm` is Padé-based on the CPU, not Schur-based).
- All 31 absent entries already have **shared conformance bodies** for f64 and
  c64 in `rstsr-blas-traits/src/blas_tests_impl/linalg_func/` (405 tests in
  total on the CPU devices) plus PySci-validated fingerprints.

### Costs measured in the record

- Per-entry twin: ~150–330 lines entry + 50–200 lines ref impl; per-routine
  translation: ~250–290 lines + a ~120-line builder. Six entries cost 1,805
  lines of CUDA in waves 1 + eigh (~4 agent-days including review).
- The six landed entries' cost 2 hook functions in `tests/linalg_func/
  func_{f64,c64}/mod.rs`; the shared bodies had to be made device-neutral
  (one shared file edited, −23 lines, rippling to 6 CPU crates).
- Host-only idioms in the CPU entry bodies that a twin must replace:
  `Vec`-typed returns and host `raw()` walks in `lu`, `lu_factor`, `ldl`,
  `det`, `slogdet`, `pinv`; `with_blas_num_threads` everywhere on the CPU.
- Stack performance is out of scope by D14 (per-slice loop, 16–22 µs of host
  per matrix; batched libraries 68–1800× faster).

### The record's state

- ADR-0013, skills `cuda-linalg-translation` and `driver-translation-parity`,
  and `rules/testing.md` carry **28 statements that will go false** as the
  routines land (the builder list, the closed substitution-row list, "two
  outputs", "four reporting entries", the coverage counts, the `sytrf` "later"
  row, the `gesvd` gap notice, …), and **7 that are already false today**
  (e.g. PAR's "`pack_r2c` takes `[nrow, ncol]`" — it is square-only; ADR's
  `eig` driver-name attribution; CU's "`_work` tiers are `pub(crate)`";
  PAR's "duplicate `UNIMPLEMENTED` rows fail the test").
- `test_path_parity.rs` checks **file existence only**: the entry twins
  (`src/linalg/func_impl/`), the `ref_impl_blas.rs` twins and all
  statement-level parity are manual.

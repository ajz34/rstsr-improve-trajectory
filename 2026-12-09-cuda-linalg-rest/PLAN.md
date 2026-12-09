# Plan: the rest of the CUDA linalg surface

Agent-authored 2026-12-09, for the grill closed by
[`GRILL-R4-QUESTIONS.md`](GRILL-R4-QUESTIONS.md). **No code before G0.**

Branch (after G0): `261209/cuda-linalg-rest` in `rstsr`, one PR. Ten separated
commits (C0–C9 below). `rstsr-ffi` untouched. Trajectory commits are
autonomous under this repo's rules.

## 1. Scope

**In** — the 16 shared linalg conformance bodies / 17 API names below, with
their per-slice reference impls, `DeviceCuda` entries, routine builders and
cuSOLVER translations:

`lu`, `lu_factor`, `lu_solve`, `ldl`, `solve_general`, `solve_symmetric`,
`inv`, `det`, `slogdet`, `matrix_power`, `qr`, `svd`, `svdvals`, `pinv`,
`matrix_rank`, `matrix_norm`, `vector_norm` (`norm.rs` covers both norms).

**Out** (declared, not silently missing):

- `eig`, `eigvals` — deferred; not discussed in this round.
- `schur`, `lstsq` and the 11 matrix functions — stay declared absent in
  `lib.rs` with their reasons.
- The batched pointer-array tier (`getrfBatched`, `gesvdjBatched`, …) — the
  next campaign.
- `gemv`, `syhemm` — declared gaps, unchanged.
- The X drivers as a `driver` argument, the cuSOLVER math-mode/emulation
  flag, mixed precision, HIP — deferred, reasons recorded (§10).

## 2. Decisions this plan implements

| id | decision | source |
|---|---|---|
| D1 | 17 names, one PR, separated commits | grill R1 Q1/Q7 |
| D2 | per-entry / per-routine twins; no device-generic entry refactor | grill R1 Q2 |
| D3 | **pivots keep the called library's width** at the device tier (`i32` for the legacy calls, `i64` for the `sytrf`/`sytrs` pair), converted explicitly and only where a call needs it; the public `piv` tensor stays `usize` (CPU parity, interface stability) | grill R3 Q1, R4 Q1 |
| D4 | **minimal X**: legacy API wherever it exists; the 64-bit generic API only for the `sytrf`/`sytrs` pair (no legacy `sytrs`) | grill R3 Q1 |
| D5 | `inv` = `getrf` + `getrs(I)` | grill R3 Q2 |
| D6 | `lu_solve` = the CPU body (`trsm` + permutation kernel), no `getrs` | derived (R3 §Settled) |
| D7 | `det`/`slogdet` = one fused per-slice kernel over factors + pivots | derived |
| D8 | `ldl` = split kernel; **fallback: defer `ldl`** if the complex 2×2 blocks disagree with the CPU split | grill R2 Q2 |
| D9 | `solve_symmetric` = legacy `?sytrf` + `astype`-widened pivots + `Xsytrs` (R6: `Xsytrf` is `cuda-13040`-gated, not built here; PyTorch's `ldl_factor`/`ldl_solve` use the same construction) | grill R2/R3, R6 |
| D10 | `svd`: legacy `gesvd`; CUDA default `"gesvd"`, explicit `"gesdd"` refused | grill R2 Q4 |
| D11 | `InfoRule { AnyNonzero, NegativeOnly }` returns | grill R2 Q5 |
| D12 | the non-square bridge generalises `pack_r2c`/`unpack_c2r` in place | derived |
| D13 | statement-parity ratchet as a Rust test, `internal_run` scope | grill R2 Q7 |
| D14 | the seven false corpus statements repaired first | grill R2 Q8 |
| D15 | `diagonal_mut(None).fill(..)` replaces the shared diagonal loop | grill R2 Q1 |
| D16 | **the complex Hermitian form is the generic `Xhetrf` + `Xhetrs` pair (13.4), or a refusal**: the legacy complex `?sytrf` factors `P A Pᵀ = L D Lᵀ` (no conjugation), measured on the device, and there is no legacy `?hetrf` — so on a library without `Xhetrf` the HM-complex arms are refused as `UnImplemented` rather than answered with the transpose system's solution (D8's fallback condition), and on 13.4 they answer (measured: `ZHESV` returns `(0.75, -0.25+0.25i)` for the 2x2 Hermitian system, det 4) | measured, R7 13.2 gate, revised R10 |
| D17 | **the file name is the route** (owner Q5(a)): `x<routine>.rs` calls the generic `cusolverDnX<routine>` entry, `<routine>.rs` the legacy typed one; a routine with both keeps the CPU-named file for the seam impl and the dispatch. The path-parity ratchet accepts either name forward and strips the prefix when walking back, the skill's R1 and §9 record it | grill R10 Q5 |
| D18 | **the route gate**: features declare intent (never `cfg`'d on in code), the loaded library is asked for the symbol (cached per symbol, `cusolver_wrap/version.rs`), `dynamic-linking` falls back to the build const as the ceiling, `RSTSR_CUDA_GATE=x\|legacy` pins an arm for tests and diagnostics only. Consequence: the build const is *not* a ceiling in the default mode (measured: a 13.2 build called a 13.4 entry) | measured, R10 §What landed |
| D19 | the seam keeps the CPU builder's `ipiv: Tensor<i32>`: the generic arms narrow `i64 -> i32` (the values are indices into `1..=n`), the legacy arm widens for `Xsytrs`. D3's "the called library's width" applies at the call site, not at the seam | derived, R10 Q2 |

## 3. Device additions (C2)

All of these are device-only additions; each gets a row in the
`driver-translation-parity` substitution table in the commit that needs it.

### 3.1 Pivot kit — `src/kernels/pivots.rs` + `src/linalg/pivots.rs`

The kernels carry the called library's pivot width — `i32`, the only width
the calls in scope produce (`Xsytrf` is gated to CUDA >= 13.4 and is not
built here); a call that wants `i64` pivots (`Xsytrs`) gets them from
`astype`, which the device already supports (R6), so no widening kernel
exists. The public pivot output is `usize` (D3). Four kernels, each one
launch for the whole stack where the stack is contiguous:

- `ipiv_to_zero_based` — `ipiv[i] - 1`, in place, in the library's width.
- `ipiv_to_perm` — the SciPy `p_indices` permutation the CPU builds with
  `lu_ipiv_to_perm`, written out as `usize` (the public dtype).
- `apply_row_perm` — the `lu_swap_rows` twin (forward/backward, the same
  order the CPU uses), reading the library's width.
- `slogdet_from_factors` — per slice: `sum log|d_ii|` and the sign from the
  pivot parity, both written into the output slices (D7).

Host-reference unit tests compare every kernel against the CPU helpers on
both orders, on a stack, and in both pivot widths (the kit is width-generic
even though only `i32` is produced today).

### 3.2 Info rule — `src/linalg/info.rs`

`InfoRule { AnyNonzero, NegativeOnly }` as an argument of
`InfoSlot::new_f`/`report`; `getrf`/`sytrf` pass `NegativeOnly` (their
positive `info` is a pivot index the CPU keeps as data; `sytrf.rs:66` guards
`info < 0` only), everything else `AnyNonzero` — `getri`'s included, though on
the device that slot only sees the solve's argument errors: a singular `U` is
the factorization's `info` there, not the inversion's. `getrf` carries both
rules (`run_with_info` against `run`), the device's substitute for the CPU's
collected `info` value. The stale comment at `linalg/info.rs:3` is replaced
by the rule.

### 3.3 Rectangular bridge — `src/linalg/layout.rs`

`pack_r2c`/`unpack_c2r` take `[nrow, ncol]` with `ld_t = nrow.max(1)`; the
square callers (the eigensolver path) are untouched. New test: a
rectangular round-trip under both orders.

### 3.4 The `Xsytrs` plumbing — `src/cusolver_wrap/` (R6, shrunk)

- **No `Params` RAII**: `Xsytrs` takes no `params` argument, and nothing else
  in scope calls a params-taking X routine. A `Params` wrapper would be dead
  code (PyTorch's `ldl_solve` passes none either).
- `Xsytrs` (`i64` dims, `i32` `info`, `dataTypeA`/`dataTypeB`, `i64` pivots,
  no `computeType`) + `Xsytrs_bufferSize`.
- buffer sizes as a `(device, host)` byte pair; the device side is a
  `CudaBuffer<u8>`, the host side a `Vec<u8>` held for the call (the CuPy
  shape). Null when the queried size is zero.
- no widening kernel: `ipiv.astype::<i64>()` is one `copy_cast` launch (R6).
- the sytrf/sytrs `info` division: a singular matrix is reported by the
  *factor* step — `Xsytrs`' `info` is an argument check only (PyTorch's
  comment in `BatchLinearAlgebraLib.cpp`).

**Landed** (`src/driver_impl/cusolver/solve/sytrs.rs`, `sytrs_solve`), with
the `sysv` composition in `.../solve/sysv.rs`: `Xsytrs_bufferSize` → the
`XWorkspace` pair (reused, floor 1 byte) → `cusolverDnXsytrs`, no `Params`;
the pivots are widened by `astype::<i64>` in the composition. Declared as a
device-only translation in the path-parity test (there is no CPU `?sytrs`
twin to line up with).

### 3.5 The `ldl` split kernel — `src/kernels/pivots.rs`

Ports `ref_impl_blas.rs:2402-2452` (`sytrf` factors → unit-L, block-D,
reversed block-order permutation), reading `i32` pivots. Tested against the
CPU split on real symmetric (1×1 + 2×2 blocks) and complex Hermitian
matrices.

**Landed** as four launches behind `linalg::pivots::ldl_split` (the CPU's
`ldl_sanitize_ipiv` scan and block-order swap sequence in `ldl_sanitize`, the
diagonal/strict-triangle/2×2 expansion in `ldl_split`, the row interchanges in
`ldl_interchange`, the `argsort` in `ldl_perm_invert`), no host read. The
tests check the exact 1×1 expansion, `A = lu d luᵀ` with `lu[perm, :]` unit
triangular for a factor carrying a 2×2 block, and the conjugated mirror of a
Hermitian 2×2 block. The CPU's malformed-pivot `InvalidValue` is clamped
instead (a kernel cannot raise; a successful factorization never produces
one).

### 3.6 The shared diagonal fill

`rstsr-linalg-traits/src/ref_impl_blas.rs:2165-2167` →
`l.diagonal_mut(None).fill(T::one())` (D15). CPU-side effect: identical;
the CUDA twin copies the same line. The `permute_l` anti-diagonal scatter
stays per-element (documented as an m-launch edge).

### 3.7 `svd` driver names

The CUDA `svd` builder accepts `"gesvd"`; `None` → `"gesvd"`; `"gesdd"` and
anything else → `InvalidValue` (D10). `src/linalg/lapack_svd/gesdd.rs` is
added to the translation tree's `UNIMPLEMENTED` list with the reason, next to
the `syev`/`sygv` rows.

## 4. Routine twins (8)

| CPU | CUDA | route |
|---|---|---|
| `driver_impl/lapack/solve/gesv.rs` + `src/lapack_solve/gesv.rs` | `driver_impl/cusolver/solve/gesv.rs` + `src/linalg/lapack_solve/gesv.rs` | **composition**: `Xgetrf` + `Xgetrs` (no `?gesv` exists); the factorization's `info` is the caller's slot, the solve's argument-only `info` its own; `nrhs == 0` factorizes only |
| `…/solve/getrf.rs` | `…/cusolver/solve/xgetrf.rs` | `Xgetrf` (ungated): `XWorkspace` pair, `i64` pivots narrowed by `astype` to the seam's `i32`; `NegativeOnly` in `run_with_info`, `AnyNonzero` in `run` |
| `…/solve/getri.rs` | `…/cusolver/solve/getri.rs` | **no `?getri`**: identity uploaded + `Xgetrs(A, I)`, the solution relayed into `A` by `relayout2d` (the CPU in-place contract); the solve's `info` is argument-only, so a singular `U` is the factorization's to report |
| — (no CPU twin) | `…/cusolver/solve/xgetrs.rs` | the `Xgetrs` atom the two compositions share; no workspace, `i64` pivots, `cublasOperation_t` |
| `…/solve/sytrf.rs` | `…/cusolver/solve/sytrf.rs` | legacy `?sytrf` (`i32` pivots) |
| `…/solve/sysv.rs` | `…/cusolver/solve/sysv.rs` | `?sytrf` + `astype` + `Xsytrs` |
| `…/qr/geqrf.rs` | `…/cusolver/qr/geqrf.rs` | legacy `geqrf` + workspace |
| `…/qr/orgqr.rs` | `…/cusolver/qr/orgqr.rs` | legacy `orgqr` |
| `…/svd/gesvd.rs` | `…/cusolver/svd/gesvd.rs` | legacy `gesvd` (`rwork`, `superb`); the entry-level driver check refuses `"gesdd"` |

Corrected at R10 against the 13.4 headers and `libcusolver.so`: cuSOLVER has
neither `?gesv` nor `?gesv_bufferSize` (nor `?getrs_bufferSize`), and
`Xgetrf`/`Xgetrs` are *ungated*, so the route policy takes the generic pair
rather than the legacy typed one — the seam still keeps the CPU's `i32`
pivots (R10 Q2), and the crossing is one `astype` kernel. `getrf` and `gesv`
share the `i64`-pivot factorization; `getri`'s inversion is the solve against
an uploaded identity. `gesdd` has no twin (D10).

## 5. Entry twins (17 names)

Each entry file `src/linalg/func_impl/<name>.rs` twins
`rstsr-linalg-traits/src/blas_impl/<name>.rs`, plus its per-slice body in
`src/linalg/ref_impl_blas.rs`.

| entry | composition |
|---|---|
| `lu`, `lu_factor` | `getrf` → `ipiv_to_zero_based` / `ipiv_to_perm` (output `usize` tensor) |
| `lu_solve` | `trsm` ×2 + `apply_row_perm` (D6) |
| `ldl` | `?sytrf` + split kernel over `i32` pivots (D8) |
| `solve_general` | `gesv` |
| `solve_symmetric` | `sysv` = `?sytrf` + `astype` + `Xsytrs` (D9 as amended at R6) |
| `inv` | `getrf` + `getri` = `getrs(I)` (D5) |
| `det`, `slogdet` | `getrf` + `slogdet_from_factors` (D7) |
| `matrix_power` | `matmul` chain; `inv` for negative powers |
| `qr` | `geqrf` + `orgqr` |
| `svd` | `gesvd` (driver names per §3.7) |
| `svdvals` | `gesvd` without vectors |
| `pinv` | `gesvd` + `gemm` |
| `matrix_rank` | `svdvals` + count |
| `matrix_norm`, `vector_norm` | reductions; `ord = 2 / -2 / "nuc"` via `svdvals` |

The shared bodies are wired by symlink + the real `func_{f64,c64}/mod.rs`
(one `mod` line per entry). Expected inventory: ~97 f64 test functions plus
the complex twins.

## 6. Tests and ratchets

- **Path parity** (`tests/entry_develop/test_path_parity.rs`): add the entry
  twins (each `src/linalg/func_impl/<name>.rs` must exist for every listed
  `blas_impl/<name>.rs`, or be listed with a reason), the duplicate detection
  (C0 dropped §9's promise of it; this commit restores the sentence with the
  check), and the `gesdd` row. Every removed `UNIMPLEMENTED` row
  must gain its twin in the same commit.
- **Statement parity** (new `tests/entry_develop/test_statement_parity.rs`,
  D13): per entry and per builder, compare the public functions' bodies after
  the declared normalization (the executable §5 rows), failing on an
  unlisted difference and on a stale exception row. **Scope, as built:** the
  bodies, not the API boilerplate; the translation files are out — the CPU
  carries one arm per dtype where the device carries one generic body (rows
  F/R2), so a line diff there would only re-state those rows as giant
  exceptions, and §6's side-by-side review stays their check. The `gesdd`
  row of the path-parity list already existed; nothing to add.
- **Hardware suites**: `entry_develop` (entry-level contracts: poison/NaN,
  the `linalg_check_info` raise, argument refusals, allocation witness) and
  `entry_linalg_cuda` (the symlinked conformance bodies, `--test-threads=1`).

## 7. Commits

Each commit compiles and passes its gate before the next; the skill's table
rows land in the commit that introduces the substitution.

- **C0 — `rstsr-agents (docs): repair the false statements against HEAD`**
  (D14): the seven items of round-2 Q8. No code. Done: `e2c4589f`.
- **C1 — `rstsr-cuda: check the entry twins, the twin bodies and duplicate
  rows`**: the two ratchets, seeded with the current six entries / four
  routines; 31 `ENTRY_UNIMPLEMENTED` rows and 13 statement exceptions.
  Gate: the six parity tests (file-based, no GPU), clippy `-D warnings`,
  rustfmt, and the full `entry_develop` suite on the GPU (235 passed).
  Done: `41b58f31`.
- **C2 — `rstsr-cuda: add the pivot kit, info rule and rectangular bridge`**:
  §3.1–§3.5, §3.6 (the shared `diagonal_mut` change), with their unit tests.
  Gate: the new unit tests + `cargo test -p rstsr-blas-traits` + one CPU
  device's linalg suite for the shared edit.
- **C3 — `rstsr-cuda: translate getrf and land lu, lu_factor, lu_solve`**.
- **C4 — `rstsr-cuda: land det, slogdet and inv`** (`getrs` + the fused
  kernel).
- **C5 — `rstsr-cuda: translate sytrf and sysv and land ldl, solve_symmetric`**
  (the X pair; the `ldl` fallback decision is recorded here if taken).
- **C6 — `rstsr-cuda: land solve_general, matrix_power and vector_norm`**.
- **C7 — `rstsr-cuda: translate geqrf and orgqr and land qr`**.
- **C8 — `rstsr-cuda: translate gesvd and land svd, svdvals, pinv,
  matrix_rank`** (plus the `gesdd` refusal and its `UNIMPLEMENTED` row).
- **C9 — `rstsr-cuda: land matrix_norm and close the linalg surface`**:
  `matrix_norm` (the `svdvals` order-2 paths), the `lib.rs` absent list, the
  docs, the full-suite run, the PR body's numbers.

## 8. Verification commands

```sh
cd rstsr
cargo fmt --all -- --check
cargo clippy -p rstsr-cuda --all-targets
cargo test -p rstsr-cuda --test entry_develop            # hardware
cargo test -p rstsr-cuda --test entry_linalg_cuda -- --test-threads=1  # hardware
cargo test -p rstsr-blas-traits                          # shared bodies
cargo test -p rstsr-openblas --test entry_linalg         # the shared diagonal edit
```

Benchmarks (in the PR body only): `n = 1024/4096`, f64, fresh input per rep
(the P8 pitfall), median of 3, one row per entry.

## 9. Risks and fallbacks

| risk | fallback |
|---|---|
| the `ldl` split kernel disagrees on complex 2×2 blocks | defer `ldl` (D8's pre-agreed fallback), record the reason; 16 names instead of 17 |
| `Xsytrs` / `Xsytrf` host-workspace programming error | probe on one matrix before the entry work (C5's first step); if unusable, `solve_symmetric` defers and `ldl` falls back to legacy `sytrf` + conversion |
| the bridge generalisation perturbs the eigensolver path | the square path is unchanged by construction; the eigh suite runs in C2's gate |
| the statement-parity table cannot express a twin | add the row (preferred) or list the routine with a reason; the ratchet never lands red |
| the `getri` in-place contract costs two `n²` copies inside `inv` | accepted; it is the CPU contract |

## 10. Deferred, with reasons

- **X drivers as a `driver` argument** (the owner's direction): the machinery
  (params, types, host workspace) lands in C2 for the `sytrf`/`sytrs` pair;
  exposing `driver = "x"` on the LU/SVD builders is a follow-up once the
  first X calls are proven.
- **cuSOLVER math-mode/emulation flag**: only X entries engage it (P8), and
  this campaign is minimal-X; the workspace cache is keyed so the flag is a
  small addition later.
- **`eig`/`eigvals`**, the batched tier, the 13 absent entries, `gemv`,
  `syhemm`.

## 11. G0

Approve §1 (scope), §2 (decisions), and §7 (the ten commits). On approval I
start at C0; nothing is written into `rstsr` before that word.

Granted on 2026-12-09 (R4 Q2). C0 landed as `e2c4589f`; C1 was granted on
2026-12-09 (R5) with automatic commit for this task, and landed as
`41b58f31`. C2 was granted on 2026-12-09 (R6), with the round-5 answers:
the bodies-only statement scope stands as built (no mechanical layer on the
translations), and the test's normalization const becomes the canonical
executable copy of §5's vocabulary (skill `driver-translation-parity` §5
points at it).

## 12. C2 part one landed; Xsyevd shape probe next

- `5c5d56bb` (rstsr branch `261209/cuda-linalg-rest`): `InfoRule`, the
  rectangular bridge, the pivot kit and the shared diagonal fill — i.e. C2
  §3.1–§3.3 + §3.6. Gates: statement parity, the kit's host-reference test,
  the bridge test, clippy/fmt clean; `--lib` and `entry_row_cuda` dtype
  suites green. **Not** covered: a CPU device suite for the §3.6 edit (the
  OpenBLAS test binaries need `REST_EXT_DIR`/`LD_LIBRARY_PATH`, unset in the
  shell that made the commit); the CUDA `ldl` conformance test at C3 covers
  that path.
- C2 §3.4 (`Xsytrs` plumbing) and §3.5 (`ldl` split) are held for the R6
  ruling; the owner leans (a).
- Paused the entry campaign at the owner's request: the next commit is the
  `Xsyevd` shape probe (generic `Params` + `(device, host)` byte
  workspaces + `cudaDataType`/`computeType` mapping + one Xspelling of the
  syevd call), re-routing the existing `syevd` translation with its seam and
  builder untouched. CUDA 13.2 gotcha: `CUSOLVERDN_SYEVD` is gated to 13.4,
  so `SetAdvOptions` cannot name the syevd function here; the probe uses a
  fresh default `Params`.

## 13. R7 ruling: the route order

X when the entry is ungated; the legacy typed entry when the X entry is
version-gated and the legacy one is not; a toolkit-version cfg branch only
when both are gated (no such routine in the campaign). Concretely: `potrf`
moves to X; `sygvd` stays legacy (its X entry needs 13.2); `getrf`/`geqrf`/
`gesvd` are born on X; `sytrf`/`sysv` take the R6 (a) mixed route; `getri`/
`orgqr` have no X entry. Gating on cudarc's own features is impossible from
this crate; tier 3 would need a private `build.rs` probe.

The tier-2 wording now counts **every** gate, not only 13.x: `Xgeev` (12.6)
and `Xlarft` (12.4/12.5) also fall to the legacy entry, so the X-eligible
surface is exactly the ungated entries.

Q2/Q3/Q4 answered (owner): sytrf/sysv = (a); the module is
`cusolver_wrap/x_routine.rs`; f32/c32 verified locally, corpus cells deferred.

## 14. Q5(a) and the route gate landed (`2771b0ba`, `b130d153`)

The naming split (D17) moved three files: `solve/xpotrf.rs`,
`solve/xsytrs.rs`, `eigh/xsyevd.rs`; the ratchet gained
`with_route_prefix`/`without_route_prefix`, and `DEVICE_ONLY` grew the two
new device-only routes (`xhetrf.rs`, `xhetrs.rs`) beside the existing
`xsytrs.rs`. The skill's R1 now states the convention and §9 the mapping; the
`test_statement_parity` rows are untouched (the translation files are out of
its scope, the builders keep their names).

The gate (D18) is `cusolver_wrap/version.rs`: `parse_gate` (pure, tested),
`gate()` (env once per process, `#[cfg(test)]` thread-local pin),
`generic_entry_available(min, symbol)`, and the probe with its per-symbol
cache. `dynamic-linking` keeps the build const as the ceiling; everything else
asks `is_culib_present()` + `culib().get(..)`.

The two consumers are `sytrf` and `sysv`, which now carry both routes:

- the generic factorizations share `x_routine::factorize_indefinite<T,
  const HERMITIAN: bool>` (query, workspace pair, call) and split into
  `xsytrf_factor` / `xhetrf_factor` for the two entries and their floors;
- `sysv` composes `factorize::<T, HERMI>` with `Xsytrs` or `Xhetrs`, and the
  `astype` widening is now the legacy arm's alone;
- the seam narrows the generic pivots back to the CPU's `i32` (D19).

Tests: the two arm pins (`the_legacy_arm_is_the_typed_entry`,
`the_two_arms_agree_and_the_legacy_one_refuses_the_hermitian_form`), the
13.4 Hermitian factorization and solve, and the `version` unit tests. Full
suite after: lib 201, `entry_develop` 235, `entry_linalg_cuda` 47, clippy
`-D warnings` clean.

## 15. The general LU solve family landed (`90d940eb`)

R10 is answered: all seven recommendations accepted (owner, 2026-12-09), so
this round implemented the first four routine twins of §4 instead of asking
again. One of them is not what §4 predicted, and the prediction was wrong on
two counts, both measured this round against the 13.4 headers and the
exported symbols of `libcusolver.so`:

- **cuSOLVER has no `?gesv`** (no `cusolverDn?gesv`, no `?gesv_bufferSize`),
  and no `?getri` either. `gesv` and `getri` are therefore compositions in
  the CPU routine's file: `Xgetrf` + `Xgetrs`, and `Xgetrs(A, I)` with the
  solution relayed into the caller's buffer. They carry no `x` prefix
  (the file name is the CPU routine; §9's mapping is for one entry per file).
- **`Xgetrf`/`Xgetrs` are ungated**, so R7's policy takes the generic pair,
  not the legacy typed one §4 listed. The seam still keeps the CPU's `i32`
  pivots (R10 Q2): one `astype` kernel narrows the generic `i64`, and the
  builder's 0-based shift is the device kernel
  (`ipiv_to_zero_based`/`ipiv_to_one_based`; the pivot kernel gained a signed
  delta, so `?getri`'s `ipiv += 1` reuses the launch shape).

What the four files are:

| file | content |
|---|---|
| `solve/xgetrf.rs` | `Xgetrf` FFI, the workspace query, the `_work` tier (the CPU thunk's `-4` check and c2r write-back), the driver tier, the seam impl |
| `solve/xgetrs.rs` | the `Xgetrs` atom: no workspace, `i64` pivots, `flags::trans` → `cublasOperation_t`; device-only (the CPU translates no `?getrs`) |
| `solve/gesv.rs` | `_work` + forward driver tier; the factorization's `info` is the caller's slot, the solve's argument-only `info` its own; `nrhs == 0` factorizes only |
| `solve/getri.rs` | `_work` + forward driver tier; identity upload, `Xgetrs`, `relayout2d` into the caller's buffer |

`getrf` carries both info rules (the CPU's value-based split): `run_with_info`
keeps a zero pivot as data (`NegativeOnly`), `run` fails on it (`AnyNonzero`).
`gesv`/`getri` document their one-call-becomes-two (and in-place-becomes-copy)
deviations in the translation and builder docs.

Tests: a row-major and a column-major factor (the bridge), the singular
matrix under both rules (the poison slot records `Lapack GETRF`), the two
orders of a solve against `A^-1 b` (f64 and a complex system), the
`nrhs == 0` factorization, the transpose operation, and `A^-1 A = I` for the
two orders. Ratchets: the six `UNIMPLEMENTED` rows for the three routines on
both trees are gone, `xgetrs.rs` joined `DEVICE_ONLY`, and the three builders
carry statement-parity rows. Suite after: lib 207, `entry_develop` 235,
`entry_linalg_cuda` 47, clippy `-D warnings` clean, `docs`/`cuda-13020`/
`dynamic-linking` compile, rustdoc warnings back to the five pre-existing
private-item links.

Next: the seven entry twins this family unlocks (`lu`, `lu_factor`,
`lu_solve`, `solve_general`, `inv`, `det`, `slogdet`) with their
`ref_impl_blas` bodies and symlinked conformance tests.

## 16. The LU family's entries landed (C3)

Three entry twins: `lu`, `lu_factor`, `lu_solve`, each a twin of
`rstsr_linalg_traits::blas_impl::<name>` after the established table
(`super::`, `CudaBuffer`, the scalar bound, no `with_blas_num_threads`).

The device additions were the pivots' last mile, not the drivers:

| addition | why |
|---|---|
| `PivotWidth for usize` | the CPU's public pivots are `usize` (`lu_solve`'s API), and the kit's kernels are written over `PivotWidth` |
| `perm_to_ipiv` kernel (`kernels/pivots.rs` + kit) | `lu_solve`'s factor form needs the CPU's `lu_perm_to_ipiv` (row indices → swap sequence) with the pivots on the device; a one-thread scan over two scratch arrays, like `to_perm` |
| `lu_pl_into` kernel | `lu`'s `permute_l`: the CPU gathers `l`'s rows by the permutation on the host; on the device the unit-lower write is one masked gather kernel from the LU buffer |
| `ref_impl_lu_factor_f` / `ref_impl_lu_into_f` / `ref_impl_lu_solve_f` | the per-slice bodies, incl. the private `lu_solve_in_place` (swap then two `trsm`) |

One deviation, recorded in the file: `ref_impl_lu_factor_f` returns the
pivots as `usize` and **no `info`** — the CPU's third value is
`?getrf`'s record, which on the device is the builder's rule
(`run_with_info` = `NegativeOnly`), so nothing reads it back. The CPU's
`lu_solve` keeps its stack walk; the device's replaces the host
`to_vec`/`lu_perm_to_ipiv` pair with `perm_to_ipiv` into a scratch tensor.

Tests: the LAPACK reference factors (`p`, `L`, `U`, the packed form and the
0-based pivots) against values derived with SciPy, `permute_l`, both factor
forms of `lu_solve` with `NoTrans`/`Trans` plus the `A x = b` residual, and
a stacked factor whose every slice equals its 2-D result. Ratchets: the
three `UNIMPLEMENTED` rows gone, three statement-parity rows added with
seven declared exceptions (the thread-pool pair, the `info`-free tuple, the
host offset walk for the pivots).

**Gap notice (new, measured):** the shared conformance bodies of the LU
family (`rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_{f64,c64}/
{lu,lu_factor,lu_solve}.rs`) are **not device neutral**: they read the raw
buffers on the host (`raw()`, `to_vec()`, `iter()`; ~123 sites in these six
files alone, and the same shape for `det`/`slogdet`/`inv`). Symlinking them
into `tests/linalg_func/` fails to compile with 166 errors, so the device
coverage lives in `tests/entry_develop/test_linalg_entries.rs` for now and
the symlink comment in `tests/linalg_func/func_*/mod.rs` says so. Converting
those bodies to the `host(..)` helper is a separate campaign step (proposed
C10), not part of this task's commit series.

A test-helper bug surfaced on the way: `tests/entry_develop/main.rs`'s
`host_nd` dropped the window of a contiguous *view* (it copied the whole
storage), so a sliced `piv` slot read back six values instead of three. It
now slices by the layout's offset and size.

## 17. det, slogdet and inv landed (C4)

Three entries, four reference impls, no driver work: `getrf` (C2) and
`getri` (`90d940eb`) already existed, and the `slogdet_from_factors` kernel
(the `ldl` wave's kit) turned out to be exactly what these entries need.

| entry | device shape |
|---|---|
| `det` | per slice `?getrf` + the kernel's `det` bucket (`sign * exp(logabsdet)`, the CPU's arithmetic in one launch); the entry stages the values flat in the batch's C order and shapes them, since a host `raw_mut()[offset]` write has no twin |
| `slogdet` | the CPU body verbatim: `ref_impl_slogdet_nd_f` loops the slices and writes each slice's two device scalars into the flat staging tensors; **no statement-parity exception** |
| `inv` | `?getrf` + `?getri` on the same factor, the CPU's `overwritable_convert` and in-place/off-order policy |

Deviations recorded in the code: `ref_impl_slogdet_f` returns device
scalars (`Tensor<_, Ix0>`) where the CPU returns the host tuple
`(T, T::Real)` — the device has no reason to sync, and the stacking entry
consumes them; `det`'s per-slice value is the kernel's fused bucket.
`det`/`slogdet` factor with `GETRF::run()` (`AnyNonzero`), so a singular
slice is a failure as on the CPU — but under the default policy that
failure lands in the poison slot (`Lapack GETRF`, `info = 2`), not in a
returned error; only `linalg_check_info` reads it back. The test asserts
the record, not an `Err`.

Edge case handled: a 0x0 slice is `det = 1`, `slogdet = (1, 0)` (the CPU's
empty product) — the kernel returns early, so the sign scalar is filled with
one on the host-side call (`fill`, one kernel; no read-back).

Tests: `det`/`slogdet`/`inv` of the reference matrix, the complex sign and
determinant, `A A^-1 = I`, the in-place and read-only `inv` overloads, the
singular factor through the poison slot, the non-square refusal, and a
stacked pair against its 2-D slices in both orders. **Corrected after
measuring (`fb1d79a3`)**: the det family's *shared* conformance bodies are
device neutral after all — they read through `to_scalar` (a D2H served by
`DeviceStorageAPI::get_index`) and `fingerprint`/`allclose` (device ops), and
upload inputs with the owned-`Vec` `asarray` form — so their six symlinks are
back in `tests/linalg_func/func_{f64,c64}/` and the conformance binary went
47 -> 59 tests. The gap notice shrinks to the LU family only: its bodies use
`raw()`, `raw().iter()` and buffer indexing, which a device buffer does not
have. `to_vec`/`to_scalar` are device-neutral, so the conversion of those six
files is a read-side edit, not a redesign. Ratchet rows: three
`UNIMPLEMENTED` removed, three pairs added (five exceptions: two per
`det`/`inv` for the thread pool, three for `det`'s host offset write and
the fused bucket). Suite after: lib 207, `entry_develop` 241,
`entry_linalg_cuda` 47, clippy `-D warnings` clean, `docs`/
`dynamic-linking`/`cuda-13020` compile, rustdoc back to the five
pre-existing private-item links.

Next (C5): `ldl` and `solve_symmetric` — the kit's `ldl_split`/`ldl_sanitize`
launches are already written and unit-tested, the entries are the twin work.

## 18. The LU conformance bodies are device neutral (gap closed)

Owner ruling on 17's correction: bespoke `entry_develop` coverage is not an
acceptable substitute for the shared body ("Some contents can be adapted").
The six LU bodies (`func_{f64,c64}/{lu,lu_factor,lu_solve}.rs`) were
converted; every host-only construct became one of these forms:

| CPU text | converted form | where |
|---|---|---|
| `t.raw().to_vec()` | `raw_vec(&t)`: `DeviceToCpuAPI::to_cpu_vec`, one D2H | the new shared helper |
| `t.raw().iter()` / `t.raw()[i]` | `raw_vec(&t).iter()`, or an indexed `Vec` bound once | the pivots, the padding |
| `t[[i, j]]` | `host(&t)[[i, j]]`, one row-major copy per tensor per loop | the structure and factor checks |
| `asarray((&v[..], .., &device))` | `asarray((v[..].to_vec(), .., &device))` | inputs (a slice view needs `Raw = Vec<T>`) |
| `t.raw().as_ptr()` | `t.storage().as_ptr()` | the aliasing checks |
| `p.map(\|&v\| v as f64)` | `p.astype::<f64>()` | the pivot fingerprints |
| `rt::linalg::solve_general(..)` | `general_solve_oracle(..)`, plus a residual | the `lu_solve` parity checks |

`raw_vec` copies the whole backend buffer, so on a host device it is the
storage clone `raw().to_vec()` gave; it lives in the shared
`linalg_func/mod.rs` and each device crate's `func_*/mod.rs` re-exports it
(two shared files reach all seven devices through their symlinks).
`solve_general` was the only cross-entry oracle in these files; the hook
`general_solve_oracle` already existed for `cho_solve` and answers `None` on
CUDA, where the residual is the check (the shape `cho_solve` uses).

**The restored body found a real bug.** `getrf`'s workspace query in
`driver_impl/cusolver/solve/xgetrf.rs` sized the workspace with the caller's
leading dimension, while the row-major arm factors the tight packed scratch
(`lda_t = m`): a tall row-major matrix (`m > n`) failed
`CUSOLVER_STATUS_INVALID_VALUE` in the query itself. The square and wide
cells of the entry tests had hidden it. The query now uses `m.max(1)` on
that arm, and the shapes `(6, 4)` and `(4, 1)` pass. The builder tier pins
it (`tall_row_major_operand_sizes_the_workspace_for_the_packed_scratch` in
the translation's test module): reverting the query to `lda` makes that test
fail with the status above.

Six symlinks are back in `tests/linalg_func/func_{f64,c64}/` and
`entry_linalg_cuda` went 59 -> 104 tests. Suite: lib 207, `entry_develop`
241, `entry_linalg_cuda` 104, `entry_row_cuda` 249, issues 1, doc-tests 15;
clippy `-D warnings` clean, fmt clean, rustdoc unchanged. The CPU side is
verified by running the same shared body on OpenBLAS
(`cargo test -p rstsr-openblas --test tests_linalg_func --features linalg`):
405 tests, 0 failed. `tests/README.md` and the two `func_*/mod.rs` gap
comments are updated; the LU cells of `entry_develop` stay, since they
assert the device contracts the shared body cannot (the poison policy,
`f32`/`c32`, the stacking and aliasing details).

Next (C5): `ldl` and `solve_symmetric`.

`host`/`raw_vec` are the read side the shared body now goes through; both are
shims over `DeviceToCpuAPI` until `DeviceChangeAPI<'a, DeviceCpuSerial, ..>
for DeviceCuda` (and its reverse) lands, at which point `host` becomes
`change_device(&cpu)` and the `entry_develop` `host_nd` twin can shrink to
it. That conversion is the head of the deferred C10.

## 19. Workspace-query audit (after the getrf bug)

Asked whether the CPU has the same problem, and whether the translation is
missing something. Audit of every cuSOLVER workspace query in the crate:

| routine | query site | ld of the paired call | query ld | verdict |
|---|---|---|---|---|
| `syevd` | `driver_syevd` | packed `n.max(1)` | `n.max(1)` (row-major) | correct — the settled pattern |
| `sygvd` | `driver_sygvd` | packed `n.max(1)` | `n.max(1)` (both operands) | correct |
| `getrf` | `driver_getrf` | packed `m.max(1)` | the caller's `lda` | **wrong**, `CUSOLVER_STATUS_INVALID_VALUE` for tall row-major; fixed |
| `potrf` | `driver_potrf` | packed `n.max(1)` | the caller's `lda` | same omission; benign (square: the query's ld is never the smaller one), fixed for the rule |
| `sytrf`/`hetrf` | `factorize_indefinite` | same function | same value | query and call in one statement group |
| `sytrs`/`hetrs` | `*rs_solve` | same function | same value | safe |
| `getrs` | `getrs_solve` | same function | same value | safe |
| `getri` | — (no query) | — | — | uses `getrs` |
| `sygvd`/`sytrf` legacy `*_bufferSize` | — | — | `n` only | no ld argument |

So the answer to "is the translation missing something": yes — the
**query-ld guard** that `syevd` and `sygvd` already carried was missing in
the two solve routines. That is an omission against a settled convention,
not a design gap. Both are fixed; the rule is now a row of the parity
skill's table (Q) and step 3 of the translation skill's walk-through.

The CPU has no analogous bug: it has **no workspace tier at all** (LAPACK's
`?getrf`/`?potrf` size their own, the `lapacke` tier delegates to LAPACKE),
and its row-major arm passes `lda_t = m.max(1)`/`n.max(1)` to the routine —
the same value the query would have had to use.

Found on the way, a *different* CPU-side issue (not this branch's):
`driver_impl/lapack/**`'s row-major arms fabricate the operand slice
`from_raw_parts_mut(a, rows * lda)` (36 sites). The operand's extent is
`(rows - 1) * lda + cols`, so for a padded row-major sub-view with a column
offset the fabricated slice is longer than the allocation — UB by the
`from_raw_parts` contract, though the layout-driven read stays in bounds
(today's cells all use a zero column offset, so nothing has failed).
LAPACKE never materialises this slice: it hands the raw pointer to
`LAPACKE_dge_trans` (`LAPACKE/src/lapacke_dgetrf_work.c:61`). Candidate fix,
one line per site: `(rows - 1) * lda + cols`, or a shared
`operand_len(rows, cols, lda)` helper in the same tree. Deferred to its own
branch (it touches every CPU backend's LAPACK bridge); not applied here.

## 20. The CPU operand slice is settled: `operand_slice`/`operand_slice_mut`

§19's CPU finding is fixed in this branch (owner: "we need to settle
this"): one utility instead of the 36 (in fact 82) hand-written
`from_raw_parts*` calls.

- `rstsr_native_impl::cpu_serial::transpose::{operand_slice_mut, operand_slice}`:
  `(a, rows, cols, lda)` → the slice of the operand's extent,
  `(rows - 1) * lda + cols` (zero when either dimension is), with the
  `from_raw_parts` contract in the safety section. They sit beside the
  `orderchange_out_*_ix2_cpu_serial` bridges they feed, so the shape comes
  from the layout handed to the same bridge.
- Converted: 74 mutable sites in `driver_impl/lapack/**` (19 files), 4
  immutable ones (`trsyl`'s `A`/`B`), and 4 in
  `driver_impl/lapacke/eig/{geev,ggev}.rs`. The 1-D sites (`w`, `alpha`,
  `beta` of the real-eigenvalue packing) keep `from_raw_parts_mut(.., n)`:
  their length is exact.
- The `m.max(1) * lda` spelling in `gelsd` became `m` — the helper's zero
  guard covers the empty operand, which the `MAX(1, ·)` was standing in for.
- Two unit tests pin the extent (a `[2, 3]` operand through `lda = 4` at the
  tail of a 3x4 buffer is 7 elements) and the empty cases.
- Rule recorded in the `lapacke-translation` skill §2b, so a new routine
  takes the slice from the helper.

Verified: OpenBLAS full suite (17/504/1/132/10/405/29/1/2/1 cells, 0
failed), `--features lapacke` typecheck, clippy and fmt clean, CUDA
untouched.

## 21. C10 head: the host read in the shared bodies (owner corrections)

The C10 head is the host-read path between `DeviceCuda` and
`DeviceCpuSerial` inside `rstsr-blas-traits`' shared conformance bodies,
so that `lu`, `lu_factor` and `lu_solve` run on CUDA through the real
suite. Three owner corrections shaped the final form.

- **The order is the operand's own device order, never `RowMajor`.** A
  first cut did `to_contig(tensor, RowMajor)`, forcing every device into
  the row-major convention; the owner rejected it: a tensor pairs with
  its own device's default contiguity. The read therefore asks the
  operand's device, and under the `row_major` feature (all current
  devices) nothing changes.
- **The mechanism stays `DeviceChangeAPI`.** Asked directly ("does
  `DeviceChangeAPI` apply to `DeviceCuda`?"), the answer is yes: the
  CUDA pair landed with the transfers, and both directions plus the
  pinned device exist. A device-generic body calls
  `DeviceChangeAPI::to_device(&DeviceCpuSerial::default())` and gathers
  on the host.
- **No new trait method.** An intermediate version added
  `DeviceToCpuAPI::to_cpu_tensor` as a default method (the generic body
  could not name the impl's requirements); the owner asked for its
  removal, and it is gone. `DeviceToCpuAPI` keeps `to_cpu_vec` /
  `into_cpu_vec` as the flat-buffer form; the host read is the transfer
  API, with the bound restated where the read happens.

### 21a. The bound wall and the projection form

`host()` is device-generic, so its bound is
`DeviceBLAS: DeviceChangeAPI<'a, DeviceCpuSerial, R, T, D>` with
`R: DataCloneAPI<Data = <DeviceBLAS as DeviceRawAPI<T>>::Raw>`. Against
an impl whose where-clause names the concrete buffer (`Data = Vec<T>`,
`Data = CudaBuffer<T>`) this is `E0271` — rustc does not normalize the
device's `Raw` projection to unify `found associated type`. Stating the
impl's bound in the same projection form
(`Data = <Self as DeviceRawAPI<T>>::Raw`) makes the two match
syntactically, and the call site compiles with no extra bounds.

Every `DeviceChangeAPI` impl in the workspace now uses that form (14
sites, semantically identical): `DeviceCpuSerial` identity, the
`DeviceFaer` triple, the shared vendor macro (six CPU crates), the five
CUDA pairs and the six pinned pairs. A mixed convention is exactly what
made the hook fail, so the convention is uniform; the trait doc in
`rstsr-core/src/storage/conversion.rs` records why.

`host()` also needs `DeviceBLAS: DeviceStorageAPI<T>`: the order comes
from `t.storage().device()`, and `DeviceChangeAPI` alone does not imply
the storage bounds a device-generic body needs to ask for it. The
resulting body is four lines:

```rust
let mut cpu = DeviceCpuSerial::default();
cpu.set_default_order(t.storage().device().default_order());
let host = DeviceChangeAPI::to_device(t, &cpu).rstsr_unwrap();
host.into_contig(cpu.default_order())
```

### 21b. The destination device carries the order

Owner suggestion: set the CPU device's default order from the operand's
instead of passing an order beside the device. That only works if the
transfers honour the device they are given — and they did not: the
CUDA and pinned CPU transfers built `cpu_tensor(vec, layout)` on a fresh
`DeviceCpuSerial::default()`, discarding the `_device` argument. Both
now pass it through (`cpu_tensor(vec, layout, device)`), so the host
tensor's device carries the operand's order. `set_default_order` is
otherwise a no-op for a default row-major build, which is why the
omission had gone unnoticed.

### 21c. The column-major caution (owner)

The dangerous direction is a column-major GPU operand on a row-major
device read to a row-major CPU device: the transfer keeps the operand's
layout, so only the host-side gather makes the values row-major. New
developer test `entry_develop/test_host_read.rs` pins three cases:
a column-major-contiguous 2x3 operand read into a row-major host
(stride `[3, 1]`, raw `1 2 3 4 5 6`), the same operand into a
column-major host (stride `[1, 2]`, raw `1 4 2 5 3 6`, same logical
matrix), and a padded 3x4 storage sliced to 2x3 (only the visible six
elements are read). The index assertions use elements whose flat
position differs between the two orders (`h[[1, 0]]`, `c[[0, 1]]`); the
last flat element (`[[1, 2]]`) reads 6.0 in both orders and cannot catch
a buffer read that ignores the layout.

Recorded smell, not fixed: the shared body's flat-value helpers
(`leading_block`, `other_triangle`'s "row-major host values") assume
row-major host data, which holds because every device's default order is
row-major today; a col-major build of a device crate would have to
thread the order through those helpers. The corpus's operand creation
already asks the device (`stack_tensor(.., order, stored, device)`).

### 21d. Verification

- CUDA: `entry_linalg_cuda` 104, `entry_develop` 243 (2 new), lib 208.
- `rstsr-blas-traits` 29; `rstsr-core` lib 201.
- OpenBLAS full suite with `-- --test-threads=1` (the device rule): 17 /
  504 / 1 / 132 / 10 / 405 / 29 / 1 / 2 / 1 cells, 0 failed. Two earlier
  runs without the flag also passed but took 1660 s on the 405-cell
  binary (parallel tests each driving a threaded OpenBLAS); with the flag
  the whole workspace run takes 1m14s.
- clippy (`rstsr-core`, `rstsr-cuda`, `rstsr-openblas`, all targets) and
  `cargo fmt --all --check` clean.
- Docs updated: the `cuda-linalg-translation` skill's host-read
  paragraph, `crates-device/rstsr-cuda/tests/README.md`, and the
  `DeviceChangeAPI` trait doc.

### 21e. The flat-value order rule (owner: "you are going to fix it")

The C10 head's remaining hazard was that the shared body's flat helpers
hand out host values in the device order while some consumers read them
as row-major. Audited all of them:

- `other_triangle` was the only helper whose doc promised row-major
  ("as row-major host values") without providing it. All twelve call
  sites compare either zeros or another `other_triangle` from the same
  device, so no test was wrong, but the contract was unusable. It now
  relayouts (`host_row_major` plus `into_contig(RowMajor)` after the
  triangle op), so the doc holds for every device order.
- `cholesky`'s sub-matrix-in-place body indexed `host(&l)` flat as
  `l[i * 3 + j]` and compared `host(&a).raw()` against a row-major
  fixture. It is correct today only because the test pins
  `set_default_order(RowMajor)` at its start — the requirement was
  invisible. It now uses `host_row_major(&l)` with `l[[i, j]]` and
  `host_row_major(&a)`.
- Everything else is order-free: two-host comparisons (`cho_solve`),
  zeros, `[[i, j]]` indexing (`lu`, `lu_factor`, `cho_factor` paddings),
  or `leading_block`, which is only ever fed `get_vec` fixture data.
- New `host_row_major` in the shared `mod.rs` states the convention in
  its signature; the other dtypes import it where used.

Coverage, which also answers the CI question: the linalg bodies exercise
both device orders *at runtime* — 95 `set_default_order` sites, with
`for order in [RowMajor, ColMajor]` loops in `cho_factor`, `lu_solve`,
`schur` and others — and column-major tensors through 222 `ColMajor`
stored-operand cells. What no CI job does is build a device crate with
the `col_major` feature: that job exists only for `rstsr-core --lib`
(tier1-core) and `rstsr-cpu-dlpack`, and the device crates do not even
expose the feature today.

`entry_develop/test_host_read.rs` gains a third case: a CUDA device set
to col-major (operand created in that order), read to a col-major host,
then relayouted to row-major for fixture comparison.


## 22. C5 + C6 landed in one campaign (`f2017c07`, `992f44b0`, `57cdb36b`)

Owner ruling (round 46): land `ldl`, `solve_symmetric` (C5) and
`solve_general`, `matrix_power`, `vector_norm` (C6) as one campaign.

**What landed.** Five entries, each the statement-for-statement twin of
its `rstsr_linalg_traits::blas_impl` body (the dev test's parity harness
now carries the five pairs; the only declared rows are the thread-pool
lines), plus their `ref_impl_blas` halves:

| entry | driver | note |
|---|---|---|
| `ldl` | `sytrf` (`Xsytrf`+`Xhetrf` by the gate, legacy typed fallback) | pivot kit expands the compact factor; CPU's `Result<usize>` becomes `Result<()>` (a positive `info` is data) |
| `solve_symmetric` | `sysv` (`Xsysv`+`Xhesv`) | same kit behind it |
| `solve_general` | `Xgetrf` + `Xgetrs` | the CPU's `?gesv` composition, argument-only `info` in its own slot |
| `matrix_power` | device `inv` + generic `matmul` | integer powers by squaring; real-typed only |
| `vector_norm` | `sum`/`max`/`min`/`pow` + fused L2 | real-typed only (`ReduceAcc` is real) |

Corpus: `ldl`, `solve_general`, `solve_symmetric`, `matrix_power` wired
for both dtypes against the *shared* bodies (now device neutral: fixtures
built by tensor expressions, results read through `host_row_major`,
`storage_id` for the in-place identity check, and two new helpers
`perm_vec`/`perm_vec_f64`). CUDA corpus 153 tests, dev 245, OpenBLAS 504
+ 405, `rstsr-core --lib` 201, fmt/clippy clean.

**The bug this found.** `ldl_split`'s sanitize scan built the permutation
with the transpositions in block order (ascending under `Lower`) while
the CPU applies them in factor order (descending) — transpositions do not
commute, so with any 1x1 interchange the device `perm` did not make
`lu[perm, :]` triangular (1024x1024: CPU `perm[1] = 209`, device `884`,
with identical `lu`/`d`). Fixed in `f2017c07`; the kit's unit-test
fixtures were all interchange-free, which is why `ldl`'s own test never
saw it, and the regression case now pins an interchange.

**Two assertions pinned LAPACK, not the contract.** `matrix_power`'s
failing in-place slice is unspecified (LAPACK leaves LU factors, the
device leaves the originals) and is no longer asserted; `ldl`'s
complex-diagonal case asserts that the factors reconstruct the
real-diagonal matrix, because cuSOLVER drops the imaginary diagonal from
the values but may still use it to choose pivots (identical values, a
different — also valid — permutation). Both docstrings updated.

**Declared gaps, carried forward.** `matrix_power` and `vector_norm` are
real-typed only; complex `vector_norm` needs a complex L2 fold in
`ReduceAcc`/the reduce table, `matrix_norm` needs `svdvals` (C9), and
`matrix_power` on `c32`/`c64` needs a complex inverse. (The norm half of
this closed in §24, `var`/`std` in §25; `matrix_power` still stands.)

**Smells recorded.** (1) CUDA's `tests/linalg_func/func_{f64,c64}/mod.rs`
are hand-written while the other six device crates symlink the shared
file, so every shared-hook addition is edited twice and the symmetry can
drift — worth symlinking after the campaign. (2) The statement-parity
harness needed a `pub(crate)` twin (the `ReduceAcc` bound cannot be
public) and a declared-absent function row (`blas_impl_matrix_norm_f`)
before `norm.rs` could pair. (3) `vector_norm` has no shared corpus
coverage until `matrix_norm` lands, so its coverage is one dev test.

Next: C7 `qr` (`geqrf` + `orgqr`), C8 `svd`/`svdvals`/`pinv`/`matrix_rank`,
C9 `matrix_norm` + docs + the full-suite run + PR body.

## 23. C7–C9 landed (qr, the SVD family, matrix_norm)

**C7 `7882e62c`.** `geqrf` takes the generic `Xgeqrf` (unconditional in
cudarc, exported by every supported toolkit: no gate); `orgqr` the legacy
typed `?orgqr`/`?ungqr` pair (cuSOLVER has no generic `orgqr`). Both follow
the CPU thunk's layout branch. Shared `qr` body was already neutral except
two host reads (`canonical_r`'s diagonal and the matmuls); neutralized, both
dtypes wired: 6 cells including the 1024x512 fingerprints. Four builder
tests, one entry test, two alloc_trace cells (QR writes nothing back).

**C8 `796ee409`.** One `gesvd` seam on `Xgesvd`; `svd`/`svdvals`/`pinv`/
`matrix_rank` as twins. Two device facts forced declared deviations:

- No `superb`: the generic entry keeps the bidiagonal data in its workspace,
  so the builder returns the CPU's shape zero-filled (`minmn - 1`).
- `Xgesvd` refuses `m < n` (probed with the in-crate `_bufferSize` call:
  (8,4) ok, (4,8) `INVALID_VALUE`, (4,4) ok, all job pairs), so the driver
  factors `A^H` and relays `U = (VT')^H`, `VT = (U')^H`; the caller's `a` is
  untouched on that arm.
- Shared `stack_split_layout` bug the rank output found: `inner_ndim == 0`
  under `RowMajor` split at `-0` = the front, so a batch-only stack had
  `len() == 1`; fixed with a unit test in `rstsr-linalg-traits`.
- `pinv` keeps the CPU `take_while` rank rule; `matrix_rank` folds the mask
  on the host (no `bool` reduce) — one `d2h_full` for the stack.
- Corpus 185 cells; three builder tests (tall/wide/square x both orders with
  orthonormality oracles, the c64 conjugate pair, values-only), one entry
  test (a wide stack), two alloc_trace cells (4 buffers with factors, 2
  without).

**C9 `d585ea40`.** `matrix_norm` (the `norm.rs` twin completed): `'nuc'`/`±2`
ask the device's `svdvals`; `'fro'` the fused L2; `±1`/`±inf` abs->sum->
max/min. Two declared deviations: real-typed only (`Real = T`, the vector
half's reason; closed in §24) and a strided operand is materialized first — the reduce
kernel contracts one contiguous block (`reduce_plan::classify_reduce_k`),
where the CPU reduces in place. Corpus `norm.rs` wired for f64 (11 cells,
both halves, the NumPy golden fingerprints and the layout cells included).
Docs: `lib.rs` twenty-three entries / absent list, `doc.md` entries +
C7–C9 deviations + the new builders' launch structure.

**Gate.** fmt clean, clippy clean, corpus 196, entry_develop 254 (261 with
`alloc_trace`), `--lib` 208, `rstsr-core --lib` 201, `rstsr-linalg-traits
--lib` 7, OpenBLAS 405 + 132 + 504 + 29.

**Smells and facts recorded.**

1. **`c_prefer` is not contiguity.** The first materialization guard used
   `c_prefer()/f_prefer()`, which only require monotone strides: a sliced
   `[3,4]` with strides `[8,1]` passes, so the guard never fired and the
   reduce plan still refused. The NumPy-style `c_contig()`/`f_contig()`
   (what `to_contig_f` itself tests) is the right predicate.
2. **One flake, unreproduced — with a measured sweep behind it.** One corpus
   run reported 195/1 failed; that run was piped through `tail -3`, which cut
   the harness's `failures:` block, so the failing test's name and panic text
   are unknown. Reproduction attempts: ten consecutive full runs (196/196
   each, 21.6-24.2 s), one under `CUDA_LAUNCH_BLOCKING=1` with
   `RUST_BACKTRACE=1` (196/196, 23.7 s), plus the three gate runs — fourteen
   clean runs, no recurrence. Per-test timings (`-Z unstable-options
   --report-time`) put the slowest cell at 1.66 s (c64 `ldl`) and everything
   else under 1 s, so the failing run's ~4 s of extra wall time was cold-start
   noise (a clean first run measured 24.2 s against 21.9 s steady state); the
   "heavy SVD cell" reading is retracted. Since the corpus is deterministic
   and sequential in one process, a deterministic assertion failure would have
   recurred; what remains possible is an environment effect (a transient
   cuSOLVER status or pool allocation) or a latent race needing a specific
   interleaving. Open, not dismissed: the gate now keeps full logs so a
   recurrence is diagnosable.
3. ~~**`norm.rs` for c64 is unwired.**~~ Resolved by the complex-reduction
   campaign (§24): the entries take `T::Real` as the accumulator, the shared
   body compiles for both dtypes, and the six `c64` cells run.
4. **`rt::diag` takes `&Tensor`, not a device view.** `DiagAPI` is not
   implemented for `TensorView`, so tests write `rt::diag(&s)`; the `pinv`
   reference impl avoids it with `i((None, ..))` broadcasting.
5. **Borrow fact.** `to_dyn(&self)` returns a view borrowed from the
   receiver, so on a temporary it cannot outlive the statement;
   `into_dyn(self)` consumes and is the one to use when the receiver is a
   local (`owned.view().into_dyn()`).
6. **Parity exceptions match the normalized text.** The `gesvd` info
   exception first listed the trailing `if compute_uv { .. }` block; rustfmt
   collapses the device side to one line, so the exception must carry only
   the pair that actually differs (the test reports the minimal diff).
7. **`tests/linalg_func/func_*/mod.rs` asymmetry** (from §22) now bites
   more often: the new `svd`/`svdvals`/`pinv`/`matrix_rank`/`norm` lines are
   hand-edited in both dtypes while the shared `mod` file is symlinked by
   the other six device crates. Still worth symlinking after the campaign.

**Follow-up identified: complex reductions.** The norms are real-typed because
the device's fold table has only `f32`/`f64` accumulator rows
(`kernels/reduce_unary.rs`: `@TACC@` is a scalar in the generated source, and a
complex accumulator would need a struct), so `sum_f` on `Complex<f64>` fails to
compile as well — the norms are one visible consumer, not the whole gap.
Probed on the branch: `vector_norm` and `matrix_norm` (any order, `'nuc'`
included) fail at the norm entries' `Real = T` bound (`E0271` ×3), `sum_f`
fails at `ReduceAcc` (`E0277` ×2). What already works for complex on the
device: `abs_f` (`TOut = T::AbsOut`, `OpAbsAPI` is bounded on `ExtNum`),
`svdvals` (so `'nuc'`/±2 need only a bound relaxation), and every other linalg
entry. Two ways out: (A) a complex-reduction campaign — complex rows in the
fold table plus a real-accumulator L2 fold (`TOut = T::Real`, which
`reduce_axes_impl<TIn, TOut>` already supports structurally), then relax the
norm bounds and wire `func_c64/norm.rs` (the CPU body already exists and passes
on OpenBLAS); (B) a norms-only shim inside `OpL2NormAPI` for complex
(abs -> square -> sum -> sqrt, three launches, no new kernel) — cheaper but
leaves `sum`/`mean` complex-dead and adds a departure to a twin body.
Recommendation: (A), as its own campaign. Nothing changes in this PR, where the
gap is declared in `lib.rs`, `doc.md`, `func_c64/mod.rs` and the entry's doc.
Owner chose (A) in turn 48; it landed as `6a37562d` (§24).

## 24. The complex-reduction campaign, route (A) (`6a37562d`)

Owner picked (A) in turn 48 ("Okay. Try (A)."). The fold table's struct rows
are the whole of it, plus one bound relaxation and one corpus line.

**The kernel.** `AccSpec` carries five more strings than the accumulator's
C name: the shuffle, `mean`'s post-step, and the two identities. The tree is
untouched — the accumulator is still one `@TACC@` value — but three pieces of
the generated source had to become spec-driven. `__shfl_down_sync` has no
struct overload (the first NVRTC failure a complex run produces is
`no suitable constructor exists to convert from "int" to "rstsr_complex<float>"`
at the `RSTSR_INIT` line, which is the *identity*, not the shuffle), so the
macro pair `RSTSR_SHFL_SCALAR`/`RSTSR_SHFL_COMPLEX` moves a pair as two real
halves. The identities are constructed, and that is a C++ trap worth recording:
a C-style cast cannot take two arguments, so `(rstsr_c64)(0.0, 0.0)` is a cast
of the comma expression `0.0, 0.0` and the compiler reports "no suitable
constructor exists to convert from double" — the spelling has to be the
function-style `rstsr_c64(0.0, 0.0)`. `mean`'s divisor is the same trap once
removed: `(@TACC@)n_contract` cannot build a pair, so `rstsr_cdiv_count`
divides by the real count, which is the CPU's `acc / T::from_usize(size)`
evaluated (complex ÷ complex-with-zero-imag, Smith's algorithm, same result).

**The L2 fold.** `A + X*X` became `A + abs2(X)`, with `rstsr_abs2` overloaded
by the complex header (`re² + im²`, the CPU's `(x * x.conj()).re`). One kernel
text for both operand kinds, which is why `OpL2NormAPI` is a single impl over
`T: CudaDType + ComplexFloat` with `TOut = T::Real`: two impls keyed on `Float`
and `ComplexFloat` are `E0119` (the compiler cannot rule out a type
implementing both), and a marker trait carrying `type Acc` was dropped because
the projection `T::Acc = T::Real` is not expressible as an equality bound — the
entry's `Tensor<T::Real, ..>` return type would not see it. `ComplexFloat` is
also what covers `mean`'s empty-input fill (`0/0`, NaN for both kinds), so
`OpMeanAPI` widened from `num::Float` to it.

**One hole opened and closed.** A complex `ReduceAcc` row makes the explicit
output-dtype rows (`OpSumDtypeAPI`, `OpProdDtypeAPI`) admissible with a complex
accumulator, whose fold casts the element into it — a struct has no cast. Both
now bound `T: CudaReal`/`TOut: CudaReal` (the mean row already did via `Float`),
so the mistake is a compile error rather than an NVRTC one. The device has no
dtype-cast coverage at all (`test_reduce_dtype` is not in the CUDA selection),
which is why a runtime probe rather than a test found this.

**The norms.** `T: CudaBlasFloat<Real = T> + ReduceAcc + num::Float` became
`T: CudaBlasFloat` plus `T::Real: CudaBlasFloat + ReduceAcc + num::Float` — the
real bound is the bundle that satisfies `abs_f`/`sign_f`/`pow_f`, not a BLAS
fact about the operand. Six places (two entry fns, four impl blocks) of pure
signature text; the statement-parity test did not object, and the six `c64`
corpus cells pass (the NumPy golden fingerprints included).

**Coverage.** `tests/linalg_func/func_c64/norm.rs` symlink + `mod norm;` (the
exclusion comment in `func_c64/mod.rs` is gone), and a new
`tests/entry_develop/test_reduce_complex.rs` compares the folds against the CPU
on one fixture: full and axes reductions, a transposed operand, the empty-input
mean (NaN on both), and the `c32` pair. Device vector results read through
`DeviceToCpuAPI::to_cpu_vec(storage)` (the `raw_vec` pattern), not
`to_cpu_tensor`.

**Gates.** corpus 202 (196 + six c64 norm cells), `entry_develop` 256 / 263
with `alloc_trace`, `entry_row_cuda` 249, `--lib` 208, `rstsr-core --lib` 201,
`rstsr-linalg-traits --lib` 7, OpenBLAS 11 targets clean, `clippy --all-targets`
and `fmt --check` clean.

Docs moved with it: `lib.rs`'s capability row and gap list, `linalg/doc.md`'s
norm bullet, and the kernel module docs (the new rows, the three-type note, the
`abs2` fold).

## 25. `var`/`std` take a complex operand too (`c173480d`)

The owner asked whether the pair fold was now cheap as well; it was. The CPU's
pair is mixed, `(T, T::Real)`, but the device does not need to be: the second
slot can hold `(|x|², 0)` in the accumulator's own type, and an exactly zero
imaginary part survives every fold and combine, so `rstsr_re` drops it at the
writer. One accumulator type, one template, one partial buffer — and the
result is still `T::Real`, which is what `OpVarAPI`/`OpStdAPI` promise
(`Σx²/n − |Σx/n|²`; the CPU writes `acc_2/size_2 − (mean * mean.conj()).re`).

Both slot bodies then name no type: `rstsr_cabs2`, `rstsr_re` and
`rstsr_cdiv_count` are overloaded by the complex header, and the prelude gained
their scalar halves (`x*x`, the identity, and a divide in the value's own
type). That last one removed `AccSpec::mean_post` as well — `mean` and the pair
post-step now share one spelling.

Two things did need the type, both predicted by the campaign's first round:

- The split path's scratch buffer must be accumulator-typed, so
  `reduce_pair_launch` takes `TAcc` as a type parameter rather than an
  `AccSpec` value: `CudaBuffer<TAcc>` instead of `CudaBuffer<TOut>`. For a real
  operand the two coincide and the generated text is unchanged.
- The accumulator's shuffle. The pair tree reproduces the unary kernel's first
  complex failure — `no instance of overloaded function
  "__shfl_down_sync" matches (unsigned int, rstsr_c64, int)` — so the entry and
  the warp-combine templates now carry the same `RSTSR_SHFL_SCALAR`/
  `RSTSR_SHFL_COMPLEX` pair.

`impl_var_std!` is `T: CudaDType + ReduceAcc + ComplexFloat` with `T::Real` as
the output, the empty-input fill and the correction factor (the correction is a
real scale on the host, as before); the explicit-dtype rows narrowed to
`CudaReal` for the same cast reason as `sum_dtype`. Coverage: full, axis,
transposed, correction and empty-input cases against the CPU in the same
`entry_develop` module; the f64 path keeps the shared `test_var`/`test_std`
cells. Gates: corpus 202, `entry_develop` 257 / 264 with `alloc_trace`,
`entry_row_cuda` 249, `--lib` 209, core 201, linalg-traits 7, OpenBLAS 11
targets clean, clippy and fmt clean.

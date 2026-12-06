# Plan — the mechanical translation of the rstsr-cuda linalg tier

**Status: PLAN ONLY (2026-12-06 night). Nothing under this plan is
implemented.** The rule it executes is the skill draft
[`driver-translation-parity.md`](driver-translation-parity.md) (R1–R4, the
closed table of §5). The rstsr working tree at the time of writing: HEAD
`69c22785` on `261203/cuda-linalg-w1`, carrying the uncommitted phase 2
(entries) + the two-tier translation *inside the builder files* (the state
this plan moves into the tree shape). Gates on that state: 226/226
`entry_develop`, 35/35 `entry_linalg_cuda`, 4/4 witnesses, 178/178 lib.

## 0. What "done" means here

After the last step, for each of `trsm`, `potrf`, `syevd`, `sygvd`:

- a reader who knows the CPU tree finds every piece by the same relative
  path under `rstsr-cuda/src/` (R1);
- each translation file holds FFI entry → `_work` → driver tier in the
  CPU's order; each builder file holds the seam trait + the builder and
  nothing else (R2);
- the `_work` arms pair statement for statement with the CPU's, every
  unpaired token naming its §5 row (R3, R4);
- the path-parity test (§9 of the skill) passes and the gates above stay
  green with the same counts (plus the parity test).

Explicitly **not** in this plan: translating new routines (`gesvd`,
`geqrf`, `getrf`, …) — they follow under the installed skill; sharing the
builder with the CPU (OP-1, a `Raw`-generic `BlasDriverBaseAPI`); the
CPU-side deferred flip (OP-2); phase 3–5 of [`PLAN.md`](PLAN.md) (the
shared test bodies, docs, bench) — which **wait for this plan**, since
symlinked test bodies should land on the final tree.

## 1. Target tree (R1)

```
rstsr-cuda/src/
├── driver_impl/                         NEW — the device's translation tree
│   ├── mod.rs                              pub mod cublas; pub mod cusolver;  (no lapacke arm, row L)
│   │                                       impl CusolverLinalgDriverAPI / CublasBlasDriverAPI for DeviceCuda
│   ├── cublas/blas3/{mod.rs, trsm.rs}      ← from linalg/blas3/trsm.rs lines 22–93 (the FFI trait)
│   └── cusolver/
│       ├── mod.rs                          pub mod eigh; pub mod solve;
│       ├── eigh/{mod.rs, syevd.rs, sygvd.rs}    ← from linalg/lapack_eigh/*.rs (FFI trait, _work, driver)
│       └── solve/{mod.rs, potrf.rs}              ← from linalg/lapack_solve/potrf.rs (+ a _work tier it lacks today)
└── linalg/                              the builders, as the CPU's src/
    ├── trait_def.rs                     NEW — CusolverLinalgDriverAPI, CublasBlasDriverAPI (row S)
    ├── blas3/trsm.rs                    builder + seam trait only
    ├── lapack_solve/potrf.rs            builder + seam trait only
    ├── lapack_eigh/{syevd.rs, sygvd.rs} builder + seam trait only
    ├── layout.rs → REMOVED              pack_r2c/unpack_c2r become the _work tier's lines (row K);
    │                                    Packed + the two fns move to driver_impl/cusolver/bridge.rs
    └── (info.rs, poison.rs, util.rs, func_impl/, ref_impl_blas.rs — unchanged)
```

Naming: `driver_impl/cublas/` and `driver_impl/cusolver/` (row T). The
`{cublas,cusolver}_wrap/` directories are the **machine layer** (handles,
flags, error codes, the `Scalar` atom trait) and stay; `driver_impl/` is
the **translation layer**, as on the CPU where `lapack_ffi` (machine) and
`driver_impl/lapack` (translation) are separate.

## 2. Steps, in dependency order

Each step is one commit-sized change with its own gate; steps 1–3 are pure
moves (no line of logic changes), 4–7 add the seam and the missing tier.

### Step 1 — `driver_impl/` tree, the eigensolvers move (pure move)

- Create `driver_impl/{mod.rs, cusolver/mod.rs, cusolver/eigh/mod.rs}`.
- From `linalg/lapack_eigh/syevd.rs` cut lines 41–250 (`CusolverSyevdScalar`,
  its `duplicate_item` impl, `syevd_work`, `driver_syevd`) into
  `driver_impl/cusolver/eigh/syevd.rs`; same for `sygvd.rs` (lines 41–313).
- The builder files keep the module doc's first paragraph, the output alias,
  `SYEVD_`/`SYGVD_` and their impls. Visibility: the moved items become
  `pub` (cross-module), the thunks `pub` too — "internal-purpose, never
  re-exported through a prelude", as the CPU's `driver_impl` does.
- `linalg/mod.rs` and `lib.rs`: `mod driver_impl;` wired beside `mod linalg;`.
- **Gate:** `cargo check`, the four suites unchanged (counts identical).

### Step 2 — `potrf` and `trsm` move, and `potrf` gains its `_work` tier

- `potrf.rs`: the `CusolverPotrfScalar` trait + impl (lines 26–123) →
  `driver_impl/cusolver/solve/potrf.rs`. The builder's `internal_run`
  currently inlines the query, the workspace, the call (it has no `_work`
  tier because the flip route needed none). Under R2 it gets **the CPU
  file's shape**: `potrf_work(device, order, uplo, n, a, workspace, lwork,
  info)` with the full two-branch arm — `ColMajor`: the call on `a` as is;
  `RowMajor`: the ld check, `pack_r2c`, the call with `uplo` **as given**,
  `unpack_c2r` on `info == 0` — and `driver_potrf(device, order, uplo, n, a,
  info)`: query → workspace → `potrf_work`. The **builder keeps its flip**
  (`uplo_call = match layout_order { ColMajor => uplo, RowMajor =>
  uplo.flip() }`) and calls `driver_potrf(&device, ColMajor, uplo_call, n,
  &mut a, &info)` — the CPU builder's exact lines (skill §7). The
  `RowMajor` arm is reachable only by direct call; P11 proved it correct
  on both sides.
- `trsm.rs`: `CublasTrsmScalar` + impl (lines 22–93) →
  `driver_impl/cublas/blas3/trsm.rs`. No `_work` tier (the CPU's cblas
  file has none: cblas takes row-major natively). The builder keeps its
  flip lines verbatim.
- **Gate:** the four suites; the `potrf` `RowMajor` arm gets one cell in
  `entry_develop` calling `potrf_work(RowMajor, ..)` directly with
  `uplo = Lower` and asserting `L` in the lower triangle (the twin of
  the P11 probe).

### Step 3 — `layout.rs` folds into the `_work` tier (pure move)

- `Packed` and `pack_r2c`/`unpack_c2r` move to `driver_impl/cusolver/bridge.rs`
  (one file for all routines, the twin of the `orderchange_out_*` calls
  being free functions on the CPU). `linalg/layout.rs` is deleted;
  `linalg/mod.rs` drops `pub(crate) mod layout;`.
- The kernel stays `kernels/transpose.rs` (`relayout2d`) — it is the
  `cpu_serial/transpose.rs` twin, not a translation-layer item.
- **Gate:** unchanged counts.

### Step 4 — the seam traits (row S) and the driver lists

- `linalg/trait_def.rs`: `pub trait CublasBlasDriverAPI<T>: CublasTrsmDriverAPI<T>`
  and `pub trait CusolverLinalgDriverAPI<T>: CusolverPotrfDriverAPI<T> +
  CusolverSyevdDriverAPI<T> + CusolverSygvdDriverAPI<T>`, in the CPU
  list's order (`trait_def.rs:92, 106, 108, 118`), with the CPU's
  doc comments.
- Each builder file gains its seam trait above the builder —
  `pub trait CusolverSyevdDriverAPI<T>` with the §5-row-P/I signature and
  the CPU trait's doc — and the builder's `where` bound changes from
  `T: CusolverSyevdScalar` to `T: CusolverSyevdScalar + DeviceCuda:
  CusolverSyevdDriverAPI<T>` (the CPU's `B: DeviceAPI<T> + SYEVDDriverAPI<T>`).
- `driver_impl/mod.rs`: `impl<T: CusolverSyevdScalar> CusolverSyevdDriverAPI<T>
  for DeviceCuda { .. }` delegating to the moved `driver_syevd` — the
  CPU's `impl SYEVDDriverAPI<T> for DeviceBLAS`.
- **Gate:** the four suites; clippy.

### Step 5 — the side-by-side review (R3/R4), the audit

For each `_work` arm: extract the CPU `RowMajor =>` arm and the device arm,
pair the statements, and write the pairing into the translation file's
module doc (the table of §6 of the skill, for that routine). Any unpaired
token without a row is a defect: fix or gap-notice. This is the step that
makes the parity *checkable by a reader*; it produces no code change
unless a defect is found.

### Step 6 — the path-parity test (skill §9)

- `tests/entry_develop/test_driver_tree_parity.rs`: walk
  `../rstsr-blas-traits/src/{blas2,blas3,lapack_eig,lapack_eigh,lapack_lstsq,lapack_qr,lapack_solve,lapack_svd}/`
  and `../rstsr-blas-traits/driver_impl/{cblas,lapack}/`; for each `*.rs`
  assert the §2-mapped path exists under `src/` or is in the explicit
  `unimplemented!` list with a reason (every routine not yet on CUDA:
  "cuSOLVER provides no `geev`"; "`syevj`: D3, not this wave"; …).
  The list is reviewed in the PR; adding a CPU routine without a twin
  fails this test.
- **Gate:** the test passes against the Step-1–4 tree.

### Step 7 — docs and the records

- `linalg/doc.md`: the file map gets the `driver_impl/` rows; the
  substitution table becomes the skill's §5 (rows named).
- `lib.rs` feature table; `tests/README.md` (the new cells).
- Trajectory: DECISIONS.md (D5 third revision: the tree), PROBES.md (P11:
  the `potrf` re-probe), PLAN.md (§12 gate log), memory notes.
- **Gate:** rustdoc clean; the full gate set.

## 3. Commit plan (on the owner's word; no auto-commit)

| # | subject | content |
|---|---|---|
| 1 | `rstsr-cuda: move the cuSOLVER translations into driver_impl/` | steps 1–3, pure moves |
| 2 | `rstsr-cuda: the driver seam traits and the potrf _work tier` | steps 4 (+ the step-2 tier if split out) |
| 3 | `rstsr-cuda: the driver-tree parity test` | step 6 |
| 4 | `rstsr-cuda: the eigh and eigvalsh entries` | phase 2 (already in the tree) |
| 5 | `rstsr-blas-traits: record the deferred flip for the eigensolver pack` | the two CPU comments |

(Commit 1 could carry the phase-2 entries first if the owner prefers the
tree settled before the entries land on it; either order is sound. The
entries are generated from the CPU templates and do not touch the
translation files.)

## 4. Risks

- **R-a — visibility churn.** Moving `pub(crate)` items across modules
  makes them `pub` in a crate whose public surface is deliberately small.
  Mitigation: the CPU's precedent (`driver_impl` is `pub` for symlink
  reachability, "never re-exported through a prelude"); the prelude is
  untouched.
- **R-b — The `potrf` `_work` arm is new code.** It is a twin of a CPU arm
  the CPU builder never enters; its only exercise is the direct-call cell
  of step 2. That cell is the guard against the arm rotting wrong.
- **R-c — Phase 3 symlinks land on a moving tree.** Sequenced: phase 3
  waits for this plan (§0).
- **R-d — The parity test and vendor symlinks.** The CPU `driver_impl`
  files are shared by symlink; the test reads the canonical tree in
  `rstsr-blas-traits/`, not a vendor crate's, so a vendor override (KML's
  local `gesvd.rs`) does not register as a missing twin.

## 5. Cost (restated from the skill's OP-3)

None of the steps change what runs on the device. The cost of the rule
itself — one `n²` scratch and two launches per row-major bridged call —
was already paid by the two-tier translation in the tree; the flip route
for `potrf`/`trsm` is kept because the CPU builder keeps it. No
performance work is in this plan; the bench (phase 5) measures after.

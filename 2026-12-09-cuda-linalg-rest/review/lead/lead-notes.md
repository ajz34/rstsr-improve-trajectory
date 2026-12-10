# Lead's own review notes (branch `261209/cuda-linalg-rest`, head `c173480d`)

> **Post-review status (`f45a94ee`):** L-1 is resolved by the weak facade default
> (`rstsr-cuda?/cuda-version-from-build-system`) and L-2 is fixed by `build.rs` reading the
> crate's own `cuda-XXXXX` features. The gate table below is the review-head snapshot.

> **F-1 correction (working tree, not committed):** `cublasGemmEx` *does* emulate the 13.x
> compute type on this GPU (7.5–7.6 ms at 2048³, about 2.3 TF/s, against about 50 ms native);
> cuBLASLt does not (B4: 0.34 TF/s, exact). The first F-1 record overgeneralized the Lt result
> to Ex. The code now returns the Ex compute type under `cfg(cublas_fixedpoint_math)`, keeps
> cuBLASLt out with a decline guard, checks the mantissa width before dispatch, and has no
> Tiled/Naive fallback.

Scope taken by the lead: ratchets (`test_statement_parity.rs`, `test_path_parity.rs`),
`rstsr-agents/**` docs, build/CI (`Cargo.toml`s, `build.rs`, workflows), commit hygiene,
`lib.rs`/`doc.md`/`tests/README.md` claims, spec overview, and the test gates.

## Gates run on this machine (RTX 5070 Laptop, CUDA 13.4 toolkit, nightly 1.102)

See `gates/*.log`. All green unless noted:

| gate | result |
|---|---|
| `cargo fmt --all -- --check` | clean |
| `rstsr-linalg-traits --lib` / `rstsr-native-impl --lib` / `rstsr-core --lib` / `rstsr-blas-traits` | 7 / 3 / 201 (+3 ignored) / 29 |
| `rstsr-cuda --lib`, `entry_develop`, `entry_linalg_cuda`, `entry_row_cuda` (`--test-threads=1`) | 209 / 257 / 202 / 249 |
| OpenBLAS `tests_linalg_func` (lapack tier, dlopen build) / same with `lapacke` / `tests_driver_impl` / `entry_row_openblas` / `tests_zero_size` | 405 / 405 / 132 / 504 / 29 |
| clippy, the three CI lines with `CUDARC_CUDA_VERSION=12060` | clean |
| `cargo clippy -p rstsr --features cuda,cutensor,linalg,sci,faer` **without** the env var | **FAILS** (L-1) |
| `cargo check -p rstsr-cuda --features cuda-12060` (nvcc 13.4 present) | **FAILS** (L-2) |

The counts match the claims in PLAN.md §21–§25.

## Findings

### L-1 (build, high, confirmed by repro) — the facade's `cuda` feature no longer builds without `CUDARC_CUDA_VERSION`

`cecdea3b` moved `cudarc/cuda-version-from-build-system` from a hard-wired dependency feature of
`rstsr-cuda` into its `default`. The facade pulls the crate with `default-features = false`
(`Cargo.toml:64` workspace dependency; `rstsr/Cargo.toml:25,61`), so `rstsr`'s `cuda`/`cutensor`
features enable `rstsr-cuda` without any cudarc version source. cudarc's build script then panics:
`Must specify one of the following features: [cuda-version-from-build-system, cuda-13040, ...]`.

Repro: `cd rstsr && cargo clippy -p rstsr --all-targets --features "cuda,cutensor,linalg,sci,faer"`
→ `gates/clippy_facade.log`. `cargo tree -p rstsr --features cuda -e features -i cudarc` shows no
`cuda-version-from-build-system`. Every CI job sets `CUDARC_CUDA_VERSION`, which short-circuits
cudarc's build script and hides it. On `main` the feature was hard-wired, so this is a regression
for every downstream `rstsr = { features = ["cuda"] }` user.

Fix: `cuda = ["dep:rstsr-cuda", "rstsr-cuda/cuda-version-from-build-system"]` (an explicit
`cuda-XXXXX` feature still wins in cudarc's build script), or keep the version source out of
`default-features` reach by making the facade forward it.

### L-2 (build, medium-high, confirmed by repro) — the crate's own `cuda-XXXXX` features are not mirrored by `build.rs`

`rstsr-cuda/Cargo.toml` claims "the version also selects the cuBLAS bindings: ... (build.rs
mirrors the choice)". `build.rs::cudarc_cuda_version` reads only `CARGO_FEATURE_DOCS`,
`CUDARC_CUDA_VERSION`, then `nvcc --version`; it never looks at the crate's own `cuda-1xxxx0`
features. With nvcc 13.4 installed, `cargo check -p rstsr-cuda --features cuda-12060` fails:
`cublas_wrap/math.rs:31` `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH` not found (cudarc built for 12.6,
the cfg derived from 13.4). Reverse direction is silent: a pin above the nvcc version (or no nvcc)
drops `cublas_math_mode`/`cutensor_bindings` although cudarc compiled them in.

Fix: in `build.rs`, before the nvcc fallback, scan `CARGO_FEATURE_CUDA_<MAJOR>0<MINOR>0` for the
supported versions and return that pair.

### L-3 (tests, medium, confirmed) — the statement-parity ratchet does not cover `ref_impl_blas.rs`

PLAN §5 defines an entry twin as the `func_impl` file *plus its per-slice body in
`ref_impl_blas.rs`*. `PAIRS` has no row for `src/linalg/ref_impl_blas.rs`, and
`every_device_entry_and_builder_has_a_parity_row` only walks `func_impl/`, `blas3/`, `lapack_*`.
Measured with the test's own normalization: of 20 device reference bodies with a CPU namesake,
17 differ (`ref_impl_ldl_into_f` 62 lines removed, `ref_impl_eigh_simple_f` 31,
`ref_impl_lu_into_f` 29, `ref_impl_slogdet_f` 18/18, `ref_impl_pinv_f` 17/13) and none of the
differences is declared in a reviewed list. The `func_impl` files are thin overload shims
(`slogdet.rs` has no `pub fn` at all: its row compares nothing).

### L-4 (tests, low, confirmed) — duplicate row in `PAIRS`

`test_statement_parity.rs:466-467`: the `slogdet` `Pair` is listed twice (the path-parity
ratchet checks duplicates in its lists; this table has no such check).

### L-5 (tests, medium-low, confirmed) — stale oracle hooks on CUDA

`tests/linalg_func/func_{f64,c64}/mod.rs`: `general_solve_oracle` returns `None` with the comment
"CUDA has no general (or symmetric) solve", and `func_f64/mod.rs` stubs `symmetric_solve_oracle`
the same way. Both entries landed on CUDA in this branch (C5/C6). The shared `lu_solve.rs` (2
sites per dtype) and `cho_solve.rs` bodies use these as cross-entry oracles; on CUDA those
checks are skipped and only the residual is asserted.

### L-6 (docs, medium-low, confirmed) — statements false at HEAD in the corpus the branch was to keep true

- `skills/cuda-linalg-translation/SKILL.md:414-418`: "`ldl`, `qr`, `svd`, ..., `det`/`slogdet`/`inv`,
  the matrix functions and the norms are absent on CUDA" — contradicts lines 423-435 of the same
  list and HEAD.
- same file `:198`: "`getrf`/`getri` ... landed; the rest not translated yet"; `:187` "later
  `potrs`, `lauum`, `sytrf`"; `:26-44` tree lists two builders and three translations.
- `skills/driver-translation-parity/SKILL.md:202` row N: "The wrapper is square-only today";
  `:203` row I': "`InfoRule` ... **not built yet**" — both written by C0 and falsified by C2 of the
  same branch; `:384-387` "`getrf`, `geqrf`, `gesvd` and the rest carry the general-class gap
  notice"; `:313` "the one refusal class" (the `svd` `"gesdd"` refusal is not described);
  `:201` row P: "Exception: `potrf`'s seam also carries `lda`" while 8 of 12 seams carry
  `lda`/`ldb` at HEAD (getrf, getri, gesv, sytrf, sysv, geqrf, orgqr).
- `adr/adr-0013`: §2 "a translation keeps the CPU tree's path and name" (5 files are `x`-prefixed
  now); §4 records only the eigensolver driver names (CUDA `svd` refuses `"gesdd"`); §5 and
  "Considered" do not record the run-time route gate / symbol resolution (`x_symbol.rs`), which
  qualifies "reached through cudarc, not through rstsr-ffi"; §6 scope stops at the eigensolver wave.
- `crates-device/rstsr-cuda/tests/README.md`: "104 tests ... for the twelve entries" (202 tests,
  23 entries at HEAD).

### L-7 (standards, low, confirmed) — plan ids in tracked files and commit messages

Owner rule (AGENTS.local.md, `rules/code-style-general-guide.md`): no decision/plan/probe/wave or
task ids in code, tests, docs, attribute reasons, commit messages.

- `src/driver_impl/cusolver/solve/xgetrf.rs:11,211` "(D19)".
- `src/kernels/mod.rs:17` and `src/linalg/mod.rs:12` "the kit's callers land in C3; the allow goes
  with them" — and the `#[allow(dead_code)]` under both comments is stale: the callers landed in
  `7acb7be1`.
- `src/linalg/doc.md` "The C5/C6 entries carry the deviations their routines force".
- Commit messages: `5c5d56bb` ("C2 groundwork", "R6 ruling", "the owner leans to (a)", "C3
  callers"), `41b58f31` ("C0 had to drop"), `804acde7` ("The owner's name").

### L-8 (build/CI, low, confirmed) — facade clippy coverage narrowed

`clippy.yml` now lints `rstsr` with `--features cuda,cutensor,linalg,sci,faer` instead of
`--all-features`; the facade's own feature-gated code behind `col_major`, `dlpack`, `tblis`,
`mkl`/`blis`/`aocl`/`kml`/`accelerate`, `dynamic_loading` is no longer under `-D warnings`
(430 lines of facade code, 39 `cfg(feature)` sites). Documented in the workflow comment; the
trade-off was forced by the 20 forwarding features.

## Checked, no finding

- Path-parity ratchet: lists, duplicate check, reverse walk with the `x` prefix, entry ratchet.
- Commit trailers: every commit ends with the standard two-line block; subjects follow
  `<crate>: <summary>`.
- `rules/testing.md` CUDA wiring paragraph matches the tree (symlinks, real `func_*/mod.rs`,
  auto-discovered `entry_linalg_cuda.rs`, no `[[test]]`).
- `lapacke-translation` skill: the `operand_slice` rule matches the helper.
- ADR-0013 eigh driver-name statement matches code (`"evd"`/`"gvd"` only on CUDA).
- `lib.rs` / `doc.md`: 23 entries and the absent list match `ENTRY_UNIMPLEMENTED`.

### L-9 (correctness, medium, confirmed by probe) — the new entries never report the failing slice index

`linalg/poison.rs::with_slice_index` documents "The entries set it and the poison report reads it";
`InfoSlot::report` (`linalg/info.rs:85-100`) puts `slice_index()` into the raised message and into
the poison record. Only the four first-wave entries call the wrapper (`func_impl/{cho_factor,
cholesky,eigh,eigvalsh}.rs`); none of the 17 new entries does (`grep -c with_slice_index
func_impl/*.rs`). Probe `lead/probe/dtype_probe` (`src/bin/sing.rs`, `sing2.rs`), stack of three
5×5 slices with slice 1 exactly singular:

| entry | record (`routine`, `slice`, `info`) | truth |
|---|---|---|
| `det`, `slogdet`, `inv`, `matrix_power(-1)` | (`Lapack GETRF`, **0**, 5) | slice 1 |
| `solve_general` | (`Lapack GESV`, **0**, 5) | slice 1 |
| `solve_symmetric` | (`Lapack SYSV`, **0**, 2) | slice 1 |

Under `linalg_check_info = true`: "cuda linalg: Lapack GETRF failed at **slice 0** (info = 5)".
The NaN fill itself is right (`det` → `[232.55, NaN, 3112.36]`).

Why nothing caught it: `test_statement_parity.rs::unwrap_poison` rewrites
`with_slice_index(i, || f(..))?;` to `f(..)?;`, so the ratchet cannot see a missing wrapper, and
`entries_record_the_first_failed_slice` / `check_info_flag_raises_through_the_entries` assert the
index only for `cho_factor`/`cholesky`. PLAN §3.2 requires the wrapper.

### L-10 (docs, medium-low, confirmed by probe) — "`matrix_power` is real-typed only" is false

`lib.rs` (capability table and the gap list), `linalg/doc.md` and the PR draft say `matrix_power` is
real-typed only "because the inverse it builds on is". The entry is bounded
`T: CudaBlasFloat + CudaMatMulMode + CusolverScalar` (`func_impl/matrix_power.rs:39-40`), `inv`
serves complex, `func_c64/matrix_power.rs` is symlinked, and the nine c64 cells pass on the GPU
(`gates/probe_c64_matrix_power.log`), as do the probe's `matrix_power(h, {3, -1, 0})` checks on
c32/c64.

## Dtype probe (lead/probe/dtype_probe; `gates/probe_dtype.log`)

17 entries on f32/f64/c32/c64 against host references: 109 checks per dtype, 436 total; the only
failures are the L-9 record-index checks (one per dtype). No dtype-plumbing defect found: the
lib.rs claim "`f32`/`f64`/`c32`/`c64`" holds for every entry the repo itself does not test in the
narrow dtypes (the shared corpus is f64/c64 only; `entries_serve_f32_and_c32` predates the branch
and covers only `cho_solve`/`cholesky`/`solve_triangular`).
